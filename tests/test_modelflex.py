# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Edit tab's flexible fit (modelflex.FlexFit, op flex_start) on a small real fragment in its synthetic map, on the
CPU: a stretch moved ~4 A out of its density comes back through the blurred levels and the live refinement at the
resolution; accept is one undoable edit, undo / redo exact, replayed from the saved state; the rigid stage runs and reject
puts the start back.

    CELERIS_DEVICE=cpu pytest -q tests/test_modelflex.py
"""
import time

import numpy as np
import pytest
import torch

from celeris import modelflex as mf
from celeris import modelval as mv
from celeris import modelzone as mz

from test_modelrefine import APIX, RES, SILENT, frag, synth

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def case():
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    return m, v, o


# (the timeout is a hang guard: it returns once settled; GitHub's 4-core runners took longer than 180 s)
def settle(eng, timeout=900.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        f = eng.live_frame(0)
        assert f["phase"] != "failed", f.get("error")
        if f["phase"] == "settled" and f.get("numbers") is not None and (f.get("stage") or {}).get("what", "refine") == "refine":
            return f
        time.sleep(0.02)
    raise AssertionError(f"not settled in {timeout} s: {f}")


def moved(eng, lo, hi, shift, flank=3):
    """Residues lo..hi moved by shift (A), flank residues either side by a ramp: (coordinates, the zone's residues)."""
    x = eng.x.copy()
    for r in range(lo - flank, hi + flank + 1):
        f = 1.0 if lo <= r <= hi else 1 - (lo - r) / (flank + 1) if r < lo else 1 - (r - hi) / (flank + 1)
        x[eng.residue_atoms(r)] += f * np.asarray(shift)
    return x, np.arange(lo - flank, hi + flank + 1)


def rmsd(eng, x, truth, res):
    a = np.flatnonzero(np.isin(eng.T.atom_res, res))
    return float(np.sqrt(((x[a] - truth[a]) ** 2).sum(1).mean()))


def test_displaced_segment_comes_back(case):
    m, v, o = case
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    truth = eng.x.copy()
    x, res = moved(eng, 11, 17, [3.0, -2.0, 1.5])            # the helix and its ends, 3.9 A off
    d0 = rmsd(eng, x, truth, res)
    eng.x = x.copy()
    out = mz._handle(None, None, eng, "flex_start", dict(scope="residues", residues=res.tolist()))
    assert out["live"] and len(out["stages"]) == len(mf.levels(RES)) + 1 and out["stages"][-1] == pytest.approx(RES)
    with pytest.raises(ValueError):                          # one edit at a time
        mz._handle(None, None, eng, "flex_start", dict(scope="residues", residues=res.tolist()))
    f = settle(eng)
    assert f["flex"]["elastic_pairs"] > 0 and len(f["flex"]["stages"]) == len(mf.levels(RES)) and f["flex"]["search"]
    assert np.array_equal(eng.x, x)                          # nothing applied until accepted
    n = f["numbers"]
    assert n["after"]["q"] > n["before"]["q"] + 0.1
    acc = eng.accept()
    assert acc["edits"] == 1 and eng.history[-1]["what"] == "flexible fit"
    d1 = rmsd(eng, eng.x, truth, res)
    assert d1 < 0.35 * d0, (d0, d1)
    after = eng.x.copy()
    eng.undo()
    assert np.array_equal(eng.x, x)                          # undo is exact
    eng.redo()
    assert np.array_equal(eng.x, after)
    again = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    again.restore(eng.state())                               # state.json's replay: the same model on a page opened again
    assert np.allclose(again.x, after)


def test_rigid_stage_and_reject(case):
    m, v, o = case
    eng = mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)
    truth = eng.x.copy()
    x, res = moved(eng, 8, 22, [2.5, 1.0, -1.0], flank=2)
    eng.x = x.copy()
    mf.start(eng, eng.zone_of(res), rigid=True)
    f = settle(eng)
    rig = f["flex"]["rigid"]
    assert rig is not None and rig["bodies"] and "gain" in rig
    lv = eng.live
    out = eng.reject()
    assert out["live"] is False and lv.thread is not None and not lv.thread.is_alive()
    assert np.array_equal(eng.x, x)                          # rejected: as before
    assert rmsd(eng, x, truth, res) > 2.0
