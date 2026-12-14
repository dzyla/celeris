# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The editor's problems list re-checked on a thread of its own (modelrecheck.Rechecker): an Accept / Undo / Redo answers
at once and the re-check gives the same entries as the old check inside the edit; an edit that comes while a check runs
never waits for it and supersedes it (one check of the union follows); a zone's numbers measure residues near an
unchecked edit afresh; the first list and the model map are made off the editing lock with edits meanwhile.

    CELERIS_DEVICE=cpu pytest -q tests/test_modelrecheck.py
"""
import threading
import time

import numpy as np
import pytest
import torch

from celeris import modelh
from celeris import modelstats as ms
from celeris import modeltools as mt
from celeris import modelval as mv
from celeris import modelzone as mz
from celeris.modelrecheck import Rechecker, checkpoint

from test_modelrefine import APIX, RES, SILENT, frag, synth

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def case():
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    return m, v, o


def engine(case):
    m, v, o = case
    return mz.ZoneEngine(m, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)


def worker(case):
    """An engine as the editing worker holds it: its lock, its re-check thread, its first list."""
    eng = engine(case)
    rw = mz._RWLock()
    eng.rechecks = Rechecker(eng, rw)
    eng.rechecks.build()
    return eng, rw


def propose(eng, r: int, shift, what="test edit"):
    """A proposal moving residue r's atoms by shift (A), as a refinement leaves one (pending)."""
    a = np.flatnonzero(eng.T.atom_res == r)
    eng.pending = dict(atoms=a, before=eng.x[a].copy(), after=eng.x[a] + np.asarray(shift, float), what=what,
                       zone=eng.zone_of([r]), b_before=None, b_after=None, map=eng.map_tag())


def entries(eng):
    c = eng.checks
    return c.now, c.qnow, c.mnow


def moves(eng):
    return [{k: v for k, v in m.items() if k != "t"} for m in getattr(eng, "queue_log", [])]


def edit(eng, rw, op, *args):
    """One edit as serve runs it (alone under the write lock): its answer (with `checking` when on the thread)."""
    with rw.write() if rw is not None else _null():
        if op == "accept":
            propose(eng, *args)
        return mz._checked(eng, getattr(eng, op)(), op)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_the_thread_gives_the_entries_the_edit_gave(case):
    """Accept, undo, redo: the re-check thread's list, its answer and the fix queue's moves equal the check inside the
    edit (the same residues measured by the same code at the same coordinates)."""
    A = engine(case)
    ms.ensure(A, cc=False)
    B, rw = worker(case)
    assert entries(A) == entries(B)
    r = A.nres // 2
    steps = [("accept", r, (1.6, 0.0, 0.0)), ("accept", r + 3, (0.0, -1.2, 0.4)), ("undo",), ("redo",), ("undo",),
             ("accept", r - 2, (0.3, 0.9, -1.4))]
    for st in steps:
        oa = edit(A, None, st[0], *st[1:])
        ob = edit(B, rw, st[0], *st[1:])
        assert "problems" in oa and "problems" not in ob and ob["checking"] > 0
        assert B.rechecks.wait(ob["checking"], 120)
        assert entries(A) == entries(B), st
        res = B.rechecks.result()
        assert not res["checking"] and res["gen"] == ob["checking"]
        assert res["problems"]["items"] == oa["problems"]["items"]
        assert res["problems"]["counts"] == oa["problems"]["counts"]
        assert res["queue"]["moves"] == oa["queue"]["moves"] or [
            {k: v for k, v in m.items() if k != "t"} for m in res["queue"]["moves"]] == [
            {k: v for k, v in m.items() if k != "t"} for m in oa["queue"]["moves"]]
        assert res["queue"]["counts"] == oa["queue"]["counts"]
    assert moves(A) == moves(B) and moves(A)
    B.rechecks.close()


def _gate(monkeypatch):
    """Checks._compute on the re-check thread waits at a gate (the test opens it); counts calls by thread."""
    orig = mt.Checks._compute
    gate, entered = threading.Event(), threading.Event()
    calls = {"main": 0, "thread": 0}

    def slow(self, *a, **k):
        if threading.current_thread().name == "zone-recheck":
            calls["thread"] += 1
            entered.set()
            gate.wait(60)
            checkpoint()                       # (a superseded check stops here)
        else:
            calls["main"] += 1
        return orig(self, *a, **k)
    monkeypatch.setattr(mt.Checks, "_compute", slow)
    return gate, entered, calls


def test_an_edit_never_waits_for_a_check_and_supersedes_it(case, monkeypatch):
    B, rw = worker(case)
    r = B.nres // 2
    gate, entered, calls = _gate(monkeypatch)
    h_calls = []
    orig_h = modelh.add_hydrogens
    monkeypatch.setattr(modelh, "add_hydrogens", lambda *a, **k: h_calls.append(threading.current_thread().name) or orig_h(*a, **k))
    o1 = edit(B, rw, "accept", r, (1.5, 0.0, 0.0))
    assert entered.wait(30)                   # the first check is running (held at the gate)
    t0 = time.perf_counter()
    o2 = edit(B, rw, "accept", r + 4, (0.0, 1.3, 0.0))        # never waits for the running check
    o3 = edit(B, rw, "undo")
    assert time.perf_counter() - t0 < 2.0
    assert calls["main"] == 0 and not [n for n in h_calls if n != "zone-recheck"]   # nothing checked inside an edit
    assert o3["checking"] > o2["checking"] > o1["checking"]
    assert B.rechecks.busy() and B.rechecks.done < o1["checking"]
    gate.set()
    assert B.rechecks.wait(o3["checking"], 120)
    R = B.rechecks
    assert R.superseded >= 1 and R.done == o3["checking"] and not R.busy()
    # the union of the three edits' places checked at the coordinates after the last: the entries a fresh measure gives
    P = np.concatenate([B.x[np.flatnonzero(B.T.atom_res == k)] for k in (r, r + 4)])
    rr = B.checks.near(P, B.x, B.T)
    now, q, met = mt.Checks._compute(B.checks, rr, B.x)
    for k in rr.tolist():
        assert B.checks.now.get(k) == now.get(k) and B.checks.qnow.get(k) == q.get(k) and B.checks.mnow.get(k) == met.get(k)
    assert set(R.last["keys"]) >= {str(B.checks.rkey[k]) for k in rr}
    R.close()


def test_zone_numbers_near_an_unchecked_edit_are_measured_now(case, monkeypatch):
    B, rw = worker(case)
    r = B.nres // 2
    gate, entered, _ = _gate(monkeypatch)
    before = dict(B.checks.mnow)
    edit(B, rw, "accept", r, (1.8, 0.0, 0.0))
    assert entered.wait(30)
    near = sorted(B.rechecks.stale(range(B.nres)))
    assert r in near and len(near) < B.nres
    far = [k for k in range(B.nres) if k not in near][:3]
    with rw.read():
        pr, met = ms._metrics(B, near + far, None)
    _p, _q, fresh = mt.Checks._compute(B.checks, np.asarray(near), B.x)
    assert all(met[k] == fresh[k] for k in near)                 # measured at the edit's coordinates
    assert any(met[k] != before[k] for k in near)                 # (not the entries from before it)
    assert all(met[k] == before[k] for k in far if k in before)  # the others read from the list
    assert ms.checking(B)
    gate.set()
    B.rechecks.wait(None, 120)
    assert not ms.checking(B) and not B.rechecks.stale(range(B.nres))
    B.rechecks.close()


def test_first_list_and_model_map_made_off_the_lock_with_edits_meanwhile(case, monkeypatch):
    """The first problems list (the job's model's, measured) and the model map are made from copies taken under the read
    lock; an edit accepted meanwhile is checked once the list is in, and its model-map change applied in order."""
    eng = engine(case)
    rw = mz._RWLock()
    eng.rechecks = R = Rechecker(eng, rw)
    gate, entered = threading.Event(), threading.Event()
    orig = mt.Checks._compute
    first = {"n": 0}

    def held(self, *a, **k):
        if threading.current_thread().name == "builder" and not first["n"]:
            first["n"] += 1
            entered.set()
            gate.wait(60)
        return orig(self, *a, **k)
    monkeypatch.setattr(mt.Checks, "_compute", held)
    orig_cc = ms.ModelCC.__init__
    cc_gate, cc_in = threading.Event(), threading.Event()

    def cc_held(self, *a, **k):
        orig_cc(self, *a, **k)
        if threading.current_thread().name == "builder":
            cc_in.set()
            cc_gate.wait(60)
    monkeypatch.setattr(ms.ModelCC, "__init__", cc_held)
    th = threading.Thread(target=mz._warm_up, args=(eng, rw), name="builder", daemon=True)
    th.start()
    assert entered.wait(30)
    r = eng.nres // 2
    with ms.no_waiting():
        o = edit(eng, rw, "accept", r, (1.4, 0.2, 0.0))            # accepted while the list is being made
        with pytest.raises(ms.NotReady):
            ms.ensure(eng, cc=False)
    assert o["checking"] and eng.checks is None
    gate.set()
    assert cc_in.wait(60)                                         # the model map being made: another edit meanwhile
    o2 = edit(eng, rw, "accept", r - 3, (0.0, 0.0, 1.1))
    cc_gate.set()
    th.join(60)
    assert R.wait(o2["checking"], 120) and eng.checks is not None and eng.cc is not None
    # the model map equals one made from the edited model now
    # the model map is the one the old order made (made after the first edit, the second applied to it as an update) -
    # bit for bit - and its CC_mask that of a model map made from the edited model now (the incremental update's box)
    A = engine(case)
    monkeypatch.setattr(ms.ModelCC, "__init__", orig_cc)
    edit(A, None, "accept", r, (1.4, 0.2, 0.0))
    A.cc = ms.ModelCC(A)
    edit(A, None, "accept", r - 3, (0.0, 0.0, 1.1))
    assert torch.equal(eng.cc.MM, A.cc.MM) and torch.equal(eng.cc.C, A.cc.C) and eng.cc.cc() == A.cc.cc()
    assert abs(eng.cc.cc() - ms.ModelCC(eng).cc()) < 1e-6
    # the residues near both edits: what a check at the present coordinates gives
    P = np.concatenate([eng.x[np.flatnonzero(eng.T.atom_res == k)] for k in (r, r - 3)])
    rr = eng.checks.near(P, eng.x, eng.T)
    now, q, met = mt.Checks._compute(eng.checks, rr, eng.x)
    assert all(eng.checks.mnow.get(k) == met.get(k) and eng.checks.now.get(k) == now.get(k) for k in rr.tolist())
    R.close()


def test_a_topology_change_during_a_check_is_checked_on_the_new_residues(case, monkeypatch):
    """A residue deleted while a check of an earlier edit runs: the check is dropped (its indices are the old
    topology's), the places of both are checked on the new one."""
    B, rw = worker(case)
    r = B.nres // 2
    gate, entered, _ = _gate(monkeypatch)
    o1 = edit(B, rw, "accept", r, (1.2, 0.0, 0.0))
    assert entered.wait(30)
    with rw.write():
        out = mz._build(None, None, B, "delete_residue", dict(residue=r + 5))
    assert out.get("checking") and B.nres == len(B.checks.rkey)
    gate.set()
    assert B.rechecks.wait(out["checking"], 120) and B.rechecks.done >= o1["checking"]
    P = B.x[np.flatnonzero(B.T.atom_res == r)]
    rr = B.checks.near(P, B.x, B.T)
    now, q, met = mt.Checks._compute(B.checks, rr, B.x)
    assert all(B.checks.mnow.get(k) == met.get(k) for k in rr.tolist())
    B.rechecks.close()


def test_a_background_check_gives_way_while_an_edit_is_answered():
    """checkpoint() in a background check waits while an edit runs (foreground) and goes on after it; a thread not marked
    background (an edit's own check) never waits."""
    from celeris import modelrecheck as mrc
    seen = []

    def bg(go):
        with mrc.background():
            go.wait(5)
            t0 = time.perf_counter()
            mrc.checkpoint()
            seen.append(time.perf_counter() - t0)

    go = threading.Event()
    th = threading.Thread(target=bg, args=(go,))
    th.start()
    with mrc.foreground():
        go.set()
        time.sleep(0.4)
        t0 = time.perf_counter()
        mrc.checkpoint()                          # (this thread: no wait)
        assert time.perf_counter() - t0 < 0.05
        assert not seen                           # (the background check is waiting)
    th.join(5)
    assert len(seen) == 1 and seen[0] >= 0.3


def restore(eng, rw, vid):
    """A version restored as serve's op does it (the fix queue's lists as they were first)."""
    from celeris import fixqueue
    with rw.write() if rw is not None else _null():
        if eng.checks is not None:
            fixqueue.snapshot(eng)
        return mz._checked(eng, mz.restore_version(eng, vid), "restore")


def test_a_restored_version_is_checked_whole_on_the_thread(case, monkeypatch, tmp_path):
    """A version restored, the restore undone and redone: each answers without a list (checking = its number); the
    thread makes the list again from the whole model - the entries, the whole-list answer and the fix queue's moves of
    a restore that checks inside the edit. An edit while that list is made does not wait; a second restore stops it."""
    A = engine(case)
    ms.ensure(A, cc=False)
    B, rw = worker(case)
    r = A.nres // 2
    for E, w, d in ((A, None, tmp_path / "a"), (B, rw, tmp_path / "b")):
        E.edit_path = str(d)
        v0 = mz.save_version(E, "start")["id"]
        for k, sh in ((r, (1.6, 0.0, 0.0)), (r + 3, (0.0, -1.2, 0.4))):
            edit(E, w, "accept", k, sh)
            if w is not None:
                assert E.rechecks.wait(None, 120)
        E._v0 = v0
    for step in ("restore", "undo", "redo"):
        oa = restore(A, None, A._v0) if step == "restore" else edit(A, None, step)
        ob = restore(B, rw, B._v0) if step == "restore" else edit(B, rw, step)
        assert "problems" not in ob and ob["checking"] > 0
        assert B.rechecks.wait(ob["checking"], 120)
        assert entries(A) == entries(B), step
        res = B.rechecks.result(since=ob["checking"] - 1)
        assert res["full"] and len(res["problems"]["items"]) == B.nres
        want = oa.get("problems") or dict(items=[A.checks.entry(k) for k in range(A.nres)])
        assert [it for it in res["problems"]["items"] if it["items"]] == [it for it in want["items"] if it["items"]]
    assert moves(A) == moves(B), (moves(A), moves(B))
    # an edit while the list is made again: answered at once; a second restore stops the first list and makes its own
    gate, entered = threading.Event(), threading.Event()
    orig = mt.Checks._compute
    n = {"held": 0}

    def held(self, *a, **k):
        if threading.current_thread().name == "zone-rebuild" and not n["held"]:
            n["held"] += 1
            entered.set()
            gate.wait(60)
            checkpoint()                          # (stopped here: a newer restore)
        return orig(self, *a, **k)
    monkeypatch.setattr(mt.Checks, "_compute", held)
    o1 = restore(B, rw, B._v0)
    assert entered.wait(30) and B.checks is None and ms.checking(B)
    t0 = time.perf_counter()
    o2 = edit(B, rw, "accept", r - 2, (0.3, 0.9, -1.4))
    o3 = edit(B, rw, "undo")
    o4 = restore(B, rw, B._v0)
    assert time.perf_counter() - t0 < 2.0 and o4["checking"] > o3["checking"] > o2["checking"] > o1["checking"]
    gate.set()
    assert B.rechecks.wait(o4["checking"], 120) and B.checks is not None
    C = engine(case)                              # the list of the restored model, made from scratch
    C.x = B.x.copy()
    ms.ensure(C, cc=False)
    assert all(B.checks.now.get(k) == C.checks.now.get(k) and B.checks.mnow.get(k) == C.checks.mnow.get(k)
               for k in range(B.nres))
    B.rechecks.close()


def _until(cond, timeout=60.0):
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        time.sleep(0.02)
    return cond()


def test_the_state_is_saved_under_the_editing_lock(case, tmp_path):
    """After an edit's check and after a restored version's whole list the state is saved holding the worker's read
    lock: an edit (which saves under the write lock) never runs between the state taken and written - a restore's
    thread saving outside it could put an older state.json back over the edit's (its undo entry lost on reopening)."""
    B, rw = worker(case)
    B.edit_path = str(tmp_path)
    seen = []
    B.rechecks.save = lambda: seen.append((threading.current_thread().name, rw.readers, rw.writer))
    v0 = mz.save_version(B, "start")["id"]
    o = edit(B, rw, "accept", B.nres // 2, (1.6, 0.0, 0.0))
    assert B.rechecks.wait(o["checking"], 120) and _until(lambda: len(seen) >= 1)
    o = restore(B, rw, v0)
    assert B.rechecks.wait(o["checking"], 120) and _until(lambda: len(seen) >= 2)
    assert [s[0] for s in seen] == ["zone-recheck", "zone-rebuild"], seen
    assert all(n >= 1 and not w for _, n, w in seen), seen
    B.rechecks.close()


def test_a_restore_while_the_model_map_is_made_gives_the_restored_models(case, monkeypatch, tmp_path):
    """The model map made off the lock from a copy of the model (modelstats.build_cc) while a version is restored: the
    restore is not an edit of its backlog, so the map of the model before it is not put in - it is made again from the
    restored model (CC_mask and every change after it measured on the right map)."""
    B, rw = worker(case)
    B.edit_path = str(tmp_path)
    v0 = mz.save_version(B, "start")["id"]
    o = edit(B, rw, "accept", B.nres // 2, (1.6, 0.0, 0.0))
    assert B.rechecks.wait(o["checking"], 120)
    orig = ms.ModelCC.__init__
    gate, inside, made = threading.Event(), threading.Event(), []

    def held(self, *a, **k):
        orig(self, *a, **k)
        if threading.current_thread().name == "cc-builder":
            made.append(1)
            if not inside.is_set():
                inside.set()
                gate.wait(60)
    monkeypatch.setattr(ms.ModelCC, "__init__", held)
    with rw.write():
        B.cc = None                                                # (made again: as a worker's first)
    th = threading.Thread(target=ms.build_cc, args=(B, rw), name="cc-builder", daemon=True)
    th.start()
    assert inside.wait(60) and B.cc is None
    o = restore(B, rw, v0)                                         # the model back as it was opened
    gate.set()
    th.join(120)
    assert B.rechecks.wait(o["checking"], 120)
    monkeypatch.setattr(ms.ModelCC, "__init__", orig)
    fresh = ms.ModelCC(B)
    assert len(made) == 2 and B.cc is not None
    assert torch.allclose(B.cc.MM, fresh.MM, atol=1e-6) and abs(B.cc.cc() - fresh.cc()) < 1e-6
    B.rechecks.close()


def test_checks_put_in_before_the_page_asks_all_come(case, monkeypatch):
    """Two edits far apart, each checked before the page reads either: op "checked" with since = the page's last brings
    the residues (and the fix queue's moves) of both checks, not only the newest; older than the checks kept, the whole
    list (full)."""
    from celeris import modelrecheck as mr
    B, rw = worker(case)
    g0 = B.rechecks.done
    o1 = edit(B, rw, "accept", 2, (1.6, 0.0, 0.0))
    assert B.rechecks.wait(o1["checking"], 120)
    o2 = edit(B, rw, "accept", B.nres - 3, (0.0, 1.4, 0.0))
    assert B.rechecks.wait(o2["checking"], 120)
    k1, k2 = (set(b[1]) for b in B.rechecks.batches[-2:])
    assert k1 - k2, "the two edits' checks overlap: not far apart"
    res = B.rechecks.result(since=g0)
    got = {str(B.checks.rkey[it["r"]]) for it in res["problems"]["items"]}
    assert not res["full"] and got == k1 | k2
    assert res["queue"]["moves"] == [m for b in B.rechecks.batches[-2:] for m in (b[2] or [])]
    assert {str(B.checks.rkey[it["r"]]) for it in B.rechecks.result(since=o1["checking"])["problems"]["items"]} == k2
    monkeypatch.setattr(mr, "BATCHES", 1)
    o3 = edit(B, rw, "accept", 2, (-1.6, 0.0, 0.0))
    assert B.rechecks.wait(o3["checking"], 120)
    res = B.rechecks.result(since=g0)
    assert res["full"] and len(res["problems"]["items"]) == B.nres
    B.rechecks.close()
