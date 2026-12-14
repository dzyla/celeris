# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fix all (celeris/fixall.py): every listed problem's best fix tried on a copy of the model in the background, kept as a
review list; Accept applies an item as one edit (Undo takes it back), stale items are refused, "keep as is" marks leave
residues out, an outlier the map supports is flagged likely genuine. Synthetic fragments of tests/test_modelrefine.py, CPU."""
import json
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from celeris import fixall
from celeris import fixqueue as fq
from celeris import modelval as mv
from celeris import modelzone as mz
from test_modelrefine import APIX, RES, SILENT, frag, synth

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def model():
    m = frag("protein")
    return mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))


def _rotate(x, o, axis, ang):
    u = axis / np.linalg.norm(axis)
    p = x - o
    c, s = math.cos(ang), math.sin(ang)
    return o + p * c + np.cross(u, p) * s + np.outer(p @ u, u) * (1 - c)


def _chi_turned(eng, r, deg=60.0):
    """Residue r's side chain beyond CB turned about CA - CB (an eclipsed chi1: a rotamer outlier)."""
    at = eng.T.res_atoms[r]
    side = [k for a, k in at.items() if a not in ("N", "CA", "C", "O", "CB")]
    x = eng.x.copy()
    x[side] = _rotate(x[side], x[at["CB"]], x[at["CB"]] - x[at["CA"]], math.radians(deg))
    return x


def _side_residue(eng):
    """A residue in the middle with a side chain of >= 3 atoms past CB that has a rotamer (no Pro)."""
    for r in range(eng.nres // 3, eng.nres):
        at = eng.T.res_atoms[r]
        if str(eng.T.res_name[r]) in ("LEU", "PHE", "TYR", "MET", "LYS", "ARG", "GLU", "GLN", "ILE", "TRP") and "CB" in at:
            return r
    raise AssertionError("no side chain")


def _engine(m, v, o):
    return mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)


def _wait(eng, timeout=600):
    t0 = time.time()
    while fixall.running(eng):
        assert time.time() - t0 < timeout, "fix all did not end"
        time.sleep(0.2)
    return eng.fixall.status()["fixall"]


def _perturbed_case(model):
    """The deposited fragment's map; the model with one side chain turned out of its density."""
    v, o = synth(model)
    eng = _engine(model, v, o)
    r = _side_residue(eng)
    m2 = mv.subset(model, np.arange(len(model)))
    m2.xyz = _chi_turned(eng, r).astype(m2.xyz.dtype)
    return _engine(m2, v, o), r


def test_fix_all_item_accept_undo(model):
    eng, r = _perturbed_case(model)
    q = fq.queue(eng)
    on = [e for e in q["to_fix"] if e["r"] == r]
    assert on and {"rotamer", "q", "clash"} & set(on[0]["kinds"]), on
    fixall.start(eng, dict(residues=[r], device="cpu"))
    st = _wait(eng)
    assert st["state"] == "done" and st["n"] == 1
    it = st["items"][0]
    assert it["r"] == r and it["state"] == "improved", it
    assert it["fixed"] and not it["new"] and it["dq"] > 0
    assert it["before"]["q"] < it["after"]["q"]
    x0 = eng.x.copy()
    assert not eng.history                                  # nothing applied by the run
    pv = fixall.preview(eng, it["id"])
    assert pv["atoms"] and len(pv["xyz"]) == 3 * len(pv["atoms"])
    out = mz._checked(eng, fixall.accept_items(eng, [it["id"]]), "accept")
    assert out["applied"] == [it["id"]] and len(eng.history) == 1
    assert eng.history[-1]["what"].startswith("fix all:")
    assert not [e for e in fq.queue(eng)["to_fix"] if e["r"] == r]      # fixed in the editing model
    again = fixall.accept_items(eng, [it["id"]])              # (an accepted item is not applied twice)
    assert again["applied"] == [] and len(eng.history) == 1
    mz._checked(eng, eng.undo(), "undo")
    assert np.abs(eng.x - x0).max() < 1e-9


def test_accept_while_the_run_goes_on(model):
    """Items are accepted as they come while the run goes on (Accept is not greyed out until the end) -
    the run works on its own copy, so only before that copy exists is an accept refused; a not-improved item is
    accepted the same way (the user judges it right)."""
    eng, r = _perturbed_case(model)
    fixall.start(eng, dict(residues=[r], device="cpu"))
    it = _wait(eng)["items"][0]
    R = eng.fixall
    R.state, R.copied = "running", False                    # (as before the thread's copy: refused)
    with pytest.raises(ValueError, match="copying the model"):
        fixall.accept_items(eng, [it["id"]])
    R.copied = True                                         # (the copy made, the run still going: applied)
    assert R.status()["fixall"]["copied"] is True
    eng.fixall.item(it["id"])["state"] = "not_improved"     # (not improved: accepted all the same)
    out = fixall.accept_items(eng, [it["id"]])
    assert out["applied"] == [it["id"]] and len(eng.history) == 1
    R.state = "done"


def test_stale_item_refused_and_dependencies(model):
    eng, r = _perturbed_case(model)
    fixall.start(eng, dict(residues=[r], device="cpu"))
    it = _wait(eng)["items"][0]
    a = eng.T.res_atoms[r]["CB"]                           # an atom the fix moved, moved by hand meanwhile
    eng.x[a] += 0.3
    out = fixall.accept_items(eng, [it["id"]])
    assert out["applied"] == [] and out["stale"] and "stale" in out["stale"][0]["why"]
    assert eng.fixall.item(it["id"])["state"] == "stale" and not eng.history


def test_keep_as_is_left_out_and_saved(model, tmp_path):
    eng, r = _perturbed_case(model)
    fq.queue(eng)
    marks = fixall.set_keep(eng, [r], True, "density supports it")["keep_as_is"]
    assert [k["r"] for k in marks] == [r] and marks[0]["note"] == "density supports it" and marks[0]["kinds"]
    q = fq.queue(eng)
    assert [e for e in q["to_fix"] if e["r"] == r][0]["kept"]["note"] == "density supports it"
    assert q["keep_as_is"][0]["key"] == fixall.residue_key(eng, r)
    fixall.start(eng, dict(residues=[r], device="cpu"))
    st = _wait(eng)
    assert st["n"] == 0 and st["kept"] == 1 and not st["items"]
    job = SimpleNamespace(data_path=str(tmp_path), name="001_refinemodel")   # (save_state writes model_edit/state.json)
    mz.save_state(job, eng)
    with open(tmp_path / "model_edit" / "state.json", encoding="utf-8") as f:
        assert list(json.load(f)["keep_as_is"]) == [fixall.residue_key(eng, r)]
    assert not fixall.set_keep(eng, [r], False)["keep_as_is"]


def test_outlier_the_map_supports_is_likely_genuine(model):
    """The map made from the model with the turned side chain: the rotamer outlier sits in its density; the library
    rotamer that removes it leaves the density - flagged likely genuine, not improved."""
    v0, o = synth(model)
    eng0 = _engine(model, v0, o)
    r = 19                                                 # (B:80:TYR: chi1 + 60 degrees is a rotamer outlier, no clash)
    assert str(eng0.T.res_name[r]) == "TYR"
    m2 = mv.subset(model, np.arange(len(model)))
    m2.xyz = _chi_turned(eng0, r, 60.0).astype(m2.xyz.dtype)
    v, o2 = synth(m2)
    eng = _engine(m2, v, o2)
    on = [e for e in fq.queue(eng)["to_fix"] if e["r"] == r]
    assert on and "rotamer" in on[0]["kinds"], on
    fixall.start(eng, dict(residues=[r], kinds=["rotamer"], device="cpu"))
    st = _wait(eng)
    it = st["items"][0]
    assert it["state"] == "genuine", it
    assert "likely genuine" in it["note"]
    assert it["q_before"] >= st["q_expected"]


def test_cancel_stops_the_run(model):
    v, o = synth(model)
    from test_modelrefine import perturbed
    eng = _engine(perturbed(model, 0.6), v, o)
    st = fixall.start(eng, dict(device="cpu"))["fixall"]
    assert st["n"] > 3
    time.sleep(1.0)
    out = fixall.cancel(eng)["fixall"]
    assert out["state"] == "cancelled" and out["done"] < out["n"]
    assert not fixall.running(eng) and not eng.history
    fixall.start(eng, dict(device="cpu"))
    with pytest.raises(ValueError, match="going on"):       # (a run going on refuses a second one)
        fixall.start(eng, dict(device="cpu"))
    fixall.cancel(eng)


def test_worker_ops(model):
    """The ops through modelzone._handle: start, status (a reading op), accept, keep_as_is."""
    eng, r = _perturbed_case(model)
    assert {"fixall_status", "fixall_preview"} <= mz.CONCURRENT_READS
    assert mz._handle(None, None, eng, "fixall_status", {}) == dict(fixall=None)
    mz._handle(None, None, eng, "fixall_start", dict(residues=[r], device="cpu"))
    _wait(eng)
    st = mz._handle(None, None, eng, "fixall_status", dict(since=0))["fixall"]
    assert st["counts"]["improved"] == 1
    k = mz._handle(None, None, eng, "keep_as_is", {})
    assert k == dict(keep_as_is=[])


def test_keep_as_is_kinds_per_residue(model):
    """Several residues marked at once: each keeps its own open kinds (not the first one's)."""
    eng, r = _perturbed_case(model)
    fq.queue(eng)
    open_ = [e for e in fq.queue(eng)["to_fix"]]
    kinds = {e["r"]: sorted(x["kind"] for x in e["items"] if x.get("status") != "fixed") for e in open_}
    pair = [a for a in kinds if kinds[a]][:2]
    other = [b for b in kinds if kinds[b] and kinds[b] != kinds[pair[0]]]
    if other:
        pair = [pair[0], other[0]]
    marks = {k["r"]: k["kinds"] for k in fixall.set_keep(eng, pair, True)["keep_as_is"]}
    assert all(marks[a] == kinds[a] for a in pair), (marks, kinds)
