# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Swing (modelswing.py, op swing; Exemplar Tools > Move into density > Swing): a fragment whose C-terminal helix is turned
90 - 120 deg about its anchor's C-alpha in the model but not in the map comes back within 1.5 A C-alpha rmsd; a
Flexible fit of the same residues from the turned start does not. The segment rules (a chain end, the anchor, the
hinge search's anchors), candidates cycled by index, reject / accept as the other tools. CPU.

    CELERIS_DEVICE=cpu pytest -q tests/test_modelswing.py
"""
import os
import sys
import time

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from celeris import modelflex as mf  # noqa: E402
from celeris import modelswing as ms  # noqa: E402
from celeris import modelval as mv  # noqa: E402
from celeris import modelzone as mz  # noqa: E402
from test_modelrefine import APIX, RES, SILENT, frag, synth  # noqa: E402

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def case():
    m = frag("bpti")                                   # 58 residues; a helix 47 - 55 at the C-terminal end
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    return m, v, o


def engine(case):
    m, v, o = case
    return mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)


# (the timeout is a hang guard: it returns once settled; GitHub's 4-core runners took longer than 180 s)
def settle(eng, timeout=900.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        f = eng.live_frame(0)
        assert f["phase"] != "failed", f.get("error")
        if f["phase"] == "settled" and f.get("numbers") is not None and (f.get("stage") or {}).get("what", "refine") == "refine":
            return f
        time.sleep(0.02)
    raise AssertionError(f"not settled in {timeout} s")


def turned(eng, first, deg):
    """Residues first .. end turned by deg about the anchor's CA, about the axis that makes the fewest new contacts."""
    from scipy.spatial import cKDTree
    seg = ms.segment(eng, first)
    a = seg["anchor"]
    piv = eng.x[eng.T.res_atoms[a]["CA"]]
    mov = ms._moving(eng, seg["residues"], a, seg["side"])
    tree = cKDTree(eng.x[np.setdiff1d(np.arange(eng.T.n), mov)])
    best = None
    for u in mf._fib(60):
        R = mf._rotmat(u, deg)
        Y = (eng.x[mov] - piv) @ R.T + piv
        n = int((tree.query(Y)[0] < 3.0).sum())
        if best is None or n < best[0]:
            best = (n, Y)
    x = eng.x.copy()
    x[mov] = best[1]
    return x, seg


def ca_rmsd(eng, x, truth, residues):
    ca = [eng.T.res_atoms[r]["CA"] for r in residues]
    return float(np.sqrt(((x[ca] - truth[ca]) ** 2).sum(1).mean()))


def test_segment_rules(case):
    eng = engine(case)
    n = eng.nres
    s = ms.segment(eng, 50)                            # nearer the C end: 50 .. the last, anchor 49
    assert s["side"] == "C" and s["residues"][0] == 50 and s["residues"][-1] == n - 1 and s["anchor"] == 49
    s = ms.segment(eng, 4, hinge=2)                    # nearer the N end: 0 .. 4, anchors 5, 6, 7
    assert s["side"] == "N" and s["residues"] == [0, 1, 2, 3, 4] and s["anchors"] == [5, 6, 7]
    s = ms.segment(eng, None, list(range(0, 8)))       # a range at the chain's start
    assert s["side"] == "N" and s["anchor"] == 8
    with pytest.raises(ValueError, match="chain end"):
        ms.segment(eng, None, [20, 25])                # inside the chain: no free end
    with pytest.raises(ValueError, match="whole chain"):
        ms.segment(eng, None, [0, n - 1])
    with pytest.raises(ValueError, match="leaves one residue"):   # (no anchor left - it raised IndexError later)
        ms.segment(eng, None, list(range(0, n - 1)))
    mov = ms._moving(eng, [0, 1, 2], 3, "N")           # the anchor's N turns with an N-side segment
    assert eng.T.res_atoms[3]["N"] in mov and eng.T.res_atoms[3]["CA"] not in mov
    R = ms.so3_grid(12.0)
    assert len(R) > 3000 and torch.allclose(R[0], torch.eye(3))
    assert torch.allclose(R @ R.transpose(1, 2), torch.eye(3).expand_as(R), atol=1e-5)


@pytest.mark.parametrize("deg", [90.0, 120.0])
def test_turned_helix_comes_back(case, deg):
    eng = engine(case)
    truth = eng.x.copy()
    x, seg = turned(eng, 45, deg)                      # indices 45 - 57 (residues 46 - 58: the helix, the tail), anchor 44
    res = seg["residues"]
    d0 = ca_rmsd(eng, x, truth, res)
    assert d0 > 5.0
    eng.x = x.copy()
    # Flexible fit of the same residues and the hinge, from the turned start: stays out
    zone = sorted(set(res) | {seg["anchor"], seg["anchor"] - 1, seg["anchor"] - 2})
    mz._handle(None, None, eng, "flex_start", dict(scope="residues", residues=zone))
    settle(eng)
    eng.accept()
    d_flex = ca_rmsd(eng, eng.x, truth, res)
    assert d_flex > 1.5, d_flex
    eng.undo()
    assert np.array_equal(eng.x, x)
    # Swing: the best candidate mended by a flexible fit
    out = mz._handle(None, None, eng, "swing", dict(residue=int(res[0])))
    n = out["note"]
    assert out["live"] and n["side"] == "C" and n["anchor"] == seg["anchor"] and n["candidate"] == 0
    assert n["score"] > n["present"] + 0.5 and n["candidates"] >= 1
    f = settle(eng)
    assert f["numbers"]["after"]["q"] > f["numbers"]["before"]["q"] + 0.1
    acc = eng.accept()
    assert acc["edits"] == 1 and eng.history[-1]["what"] == "swing"
    d_swing = ca_rmsd(eng, eng.x, truth, res)
    assert d_swing < 1.5, (d0, d_flex, d_swing)
    eng.undo()
    assert np.array_equal(eng.x, x)


def test_candidates_cycle_and_proposal(case):
    eng = engine(case)
    truth = eng.x.copy()
    x, seg = turned(eng, 45, 90.0)
    eng.x = x.copy()
    r = int(seg["residues"][0])
    out = mz._handle(None, None, eng, "swing", dict(residue=r, mend="none", hinge=1))    # the placement as a proposal
    assert eng.pending is not None and eng.live is None and out["note"]["candidate"] == 0
    assert [q["anchor"] for q in out["note"]["runs"]] == [44, 43]                          # the hinge search's anchors
    best = out["note"]["score"]
    eng.reject()
    assert np.array_equal(eng.x, x)
    n = out["note"]["candidates"]
    t0 = time.perf_counter()
    out2 = mz._handle(None, None, eng, "swing", dict(residue=r, mend="none", hinge=1, index=n))   # wraps round: cached
    assert time.perf_counter() - t0 < 2.0 and out2["note"]["candidate"] == 0 and out2["note"]["score"] == best
    eng.reject()
    if n > 1:
        o3 = mz._handle(None, None, eng, "swing", dict(residue=r, mend="none", hinge=1, index=1))
        assert o3["note"]["candidate"] == 1 and o3["note"]["score"] <= best
        eng.reject()
    mz._handle(None, None, eng, "swing", dict(residue=r, mend="none"))
    eng.accept()
    assert ca_rmsd(eng, eng.x, truth, seg["residues"]) < 1.5                              # the placement alone already close
    with pytest.raises(ValueError):
        mz._handle(None, None, eng, "swing", dict(residues=[20, 25]))
