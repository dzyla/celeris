# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What keeps the model editor quick on a large model (CPU): the voxels near atoms found chunk by chunk with a separable
cube equal a brute-force search bit for bit (also per group); the separable model map equals the direct sum of
Gaussians; the whole-model CC is kept until the model map changes; the per-residue CC is kept in the edit folder for
the next process and equals a fresh pass; the numbers answer at once without CC while the model map is being made;
the worker answers reading requests on threads (a readers-writer lock) and the dashboard matches answers that come
back in another order to their requests by id.

    CELERIS_DEVICE=cpu pytest -q tests/test_editor_speed.py
"""
import io
import json
import math
import os
import threading
import time

import numpy as np
import pytest
import torch

from celeris import modelstats as ms
from celeris import modelval as mv
from celeris import modelzone as mz
from celeris import seqview

from test_modelrefine import APIX, RES, SILENT, frag, perturbed, synth

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def case():
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    return m, v, o


def engine(case, rmsd=0.6):
    m, v, o = case
    start = perturbed(m, rmsd) if rmsd else m
    return mz.ZoneEngine(start, v, APIX, o, RES, 10.0, device=torch.device("cpu"), log=SILENT)


def _brute_near(x, n, r, groups=None):
    """The full cube of offsets per atom, distances from the voxel to the atom (the search before the separable one)."""
    h = int(math.ceil(r))
    o = torch.arange(-h, h + 1)
    oz, oy, ox = torch.meshgrid(o, o, o, indexing="ij")
    offs = torch.stack([ox, oy, oz], -1).reshape(-1, 3)
    base = torch.round(x).long()
    idx = base[:, None] + offs[None]
    ok = ((idx.float() - x[:, None]) ** 2).sum(-1) <= r ** 2
    ok &= ((idx >= 0) & (idx < n)).all(-1)
    lin = (idx[..., 2] * n + idx[..., 1]) * n + idx[..., 0]
    if groups is None:
        return torch.unique(lin[ok])
    g = groups[:, None].expand_as(lin)
    k = torch.unique(g[ok] * n ** 3 + lin[ok])
    return k // n ** 3, k % n ** 3


@pytest.mark.parametrize("N,n,r", [(1500, 40, 3.3), (800, 30, 2.0), (600, 36, 5.6)])
def test_near_atoms_equal_a_brute_force_search(N, n, r):
    rng = np.random.default_rng(N)
    x = torch.as_tensor(rng.uniform(-3, n + 3, (N, 3)), dtype=torch.float32)     # (some outside the box)
    x[:100] = torch.round(x[:100])                                                # on voxels
    x[100:200] = torch.round(x[100:200]) + 0.5                                    # half-way between voxels
    g = torch.as_tensor(rng.integers(0, N // 4, N))
    assert torch.equal(mv._near_atoms(x, n, r), _brute_near(x, n, r))
    a, b = mv._near_atoms(x, n, r, g), _brute_near(x, n, r, g)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    C = torch.zeros(n ** 3, dtype=torch.int32)                                    # (the mask's count: ModelCC._count)
    for vx in mv._near_chunks(x, n, r):
        C.index_add_(0, vx, torch.ones(len(vx), dtype=torch.int32))
    ref = torch.zeros(n ** 3, dtype=torch.int32)
    for p in x:                                                                   # (atom by atom)
        vx = _brute_near(p[None], n, r)
        ref.index_add_(0, vx, torch.ones(len(vx), dtype=torch.int32))
    assert torch.equal(C, ref)


def test_model_map_equals_the_direct_sum(case):
    """The separable splat (per-axis Gaussian factors) against each voxel's sum over atoms within the same sphere."""
    m = case[0]
    apix = 1.1
    o = m.xyz.min(0) - 6
    n = int(np.ceil((m.xyz.max(0) - o + 6).max() / apix))
    got = mv.model_map(m, n, apix, o, dev=torch.device("cpu")).reshape(-1).double()
    xyz = torch.as_tensor((m.xyz - o) / apix, dtype=torch.float64)
    a, bb = mv._coeffs(m.element)
    B = torch.as_tensor(np.clip(m.b, 0, None)[:, None] + bb + 10.0 * apix * apix, dtype=torch.float64)
    A = torch.as_tensor(a * m.occ[:, None], dtype=torch.float64) * (4 * math.pi / B) ** 1.5
    K = 4 * math.pi ** 2 / B
    hs = torch.ceil(torch.sqrt(math.log(1e3) / K.min(1).values) / apix).long().clamp_(min=1)
    ref = torch.zeros(n ** 3, dtype=torch.float64)
    for i in range(len(xyz)):
        h = int(hs[i])
        o3 = torch.arange(-h, h + 1)
        oz, oy, ox = torch.meshgrid(o3, o3, o3, indexing="ij")
        offs = torch.stack([ox, oy, oz], -1).reshape(-1, 3)
        offs = offs[(offs.double() ** 2).sum(1) <= (h + 1) ** 2]
        idx = torch.round(xyz[i]).long() + offs
        d2 = ((idx.double() - xyz[i]) * apix).pow(2).sum(-1)
        val = (A[i] * torch.exp(-K[i] * d2[:, None])).sum(-1)
        ok = ((idx >= 0) & (idx < n)).all(-1)
        ref.index_add_(0, ((idx[:, 2] * n + idx[:, 1]) * n + idx[:, 0])[ok], val[ok])
    assert float((got - ref).abs().max() / ref.abs().max()) < 1e-5


def test_whole_model_cc_is_kept_until_the_map_changes(case):
    eng = engine(case)
    ms.ensure(eng)
    v0 = eng.cc.cc()
    assert eng.cc.cc() == v0 and eng.cc._cc[0] == eng.cc.ver
    a = np.flatnonzero(eng.T.atom_res == eng.nres // 2)
    old = (eng.x[a].copy(), eng.model.element[a], eng.b[a].copy(), eng.model.occ[a])
    eng.x[a] += np.array([0.5, -0.3, 0.2], np.float32)
    eng.on_change(old, (eng.x[a].copy(), eng.model.element[a], eng.b[a].copy(), eng.model.occ[a]))
    v1 = eng.cc.cc()
    assert v1 != v0
    fresh = ms.ModelCC(eng).cc()                         # (the model map made again from the coordinates)
    assert abs(v1 - fresh) < 1e-5
    with eng.cc.trial([(old, (eng.x[a] + 1.0, eng.model.element[a], eng.b[a], eng.model.occ[a]))]):
        assert eng.cc.cc() != v1                         # (inside a trial: the trial's map)
    assert eng.cc.cc() == pytest.approx(v1, abs=1e-7)    # (put back exactly, measured again)


def test_residue_cc_kept_for_the_next_process(case, tmp_path, monkeypatch):
    eng = engine(case)
    eng.edit_path = str(tmp_path)
    S = seqview.live(eng)
    assert (tmp_path / seqview.CC_FILE).exists()
    cc = [r["cc"] for ch in S["chains"] for r in ch["residues"]]
    eng2 = engine(case)                                  # the same model in a new process: read, not measured
    eng2.edit_path = str(tmp_path)
    ms.ensure(eng2)
    monkeypatch.setattr(ms.ModelCC, "cc_groups", lambda *a, **k: (_ for _ in ()).throw(AssertionError("measured")))
    S2 = seqview.live(eng2)
    assert [r["cc"] for ch in S2["chains"] for r in ch["residues"]] == cc
    monkeypatch.undo()
    eng3 = engine(case, rmsd=0.3)                        # another model: measured again, equal to one call per residue
    eng3.edit_path = str(tmp_path)
    S3 = seqview.live(eng3)
    got = [r["cc"] for ch in S3["chains"] for r in ch["residues"]]
    ref = [eng3.cc.cc_near(eng3.x[eng3.T.atom_res == r]) for r in range(eng3.nres)]
    assert all((b is None and a is None) or abs(a - b) < 1e-4 for a, b in zip(got, ref))


def test_numbers_without_cc_while_the_model_map_is_made(case):
    eng = engine(case)
    L = ms.live(eng, [3], wait=False)
    assert L["cc_pending"] and L["model"]["cc_mask"] is None and L["model"].get("q") is not None
    assert getattr(eng, "cc", None) is None              # (nothing waited for)
    S = seqview.live(eng, wait=False)
    assert S["cc_pending"] and all(r["cc"] is None for ch in S["chains"] for r in ch["residues"])
    L2 = ms.live(eng, [3])
    assert "cc_pending" not in L2 and L2["model"]["cc_mask"] is not None
    assert {k: v for k, v in L2["model"].items() if k != "cc_mask"} == {k: v for k, v in L["model"].items() if k != "cc_mask"}


def test_readers_together_writer_alone():
    rw = mz._RWLock()
    inside, most, log = [0], [0], []
    lk = threading.Lock()

    def reader():
        with rw.read():
            with lk:
                inside[0] += 1
                most[0] = max(most[0], inside[0])
            time.sleep(0.1)
            with lk:
                inside[0] -= 1

    def writer():
        with rw.write():
            log.append(inside[0])
            time.sleep(0.05)

    ths = [threading.Thread(target=reader) for _ in range(3)]
    for t in ths:
        t.start()
    time.sleep(0.02)
    w = threading.Thread(target=writer)
    w.start()
    for t in ths + [w]:
        t.join()
    assert most[0] == 3 and log == [0]                   # readers at once; the writer alone


class _Pipe:
    """A file-like pair: what the dashboard writes, what the fake worker answers."""

    def __init__(self):
        r, w = os.pipe()
        self.r, self.w = os.fdopen(r, "rb", buffering=0), os.fdopen(w, "wb", buffering=0)


def test_worker_matches_answers_by_id(tmp_path):
    """The dashboard's Worker: answers that come back in another order reach their own requests; a request after the
    worker ended fails with its log."""
    from celeris import modelzone_api as mza
    to_w, from_w = _Pipe(), _Pipe()

    class P:
        stdin, stdout = to_w.w, from_w.r

        def poll(self):
            return None

    w = mza.Worker.__new__(mza.Worker)
    w.p, w.lock, w.info, w.started = P(), threading.Lock(), None, time.time()
    w.log_path = str(tmp_path / "worker.log")
    w._opened, w._waiting, w._wlock, w._next, w._ended = threading.Event(), {}, threading.Lock(), 0, None
    threading.Thread(target=w._pump, daemon=True).start()

    def fake_worker():                                   # opens, then answers the slow request last
        from_w.w.write(b'{"atoms": 10}\n')
        lines = io.BufferedReader(to_w.r)
        got = [json.loads(lines.readline()) for _ in range(2)]
        for q in reversed(got):
            from_w.w.write((json.dumps(dict(ok=True, op=q["op"], _id=q["_id"])) + "\n").encode())
        from_w.w.close()

    threading.Thread(target=fake_worker, daemon=True).start()
    out = {}
    ths = [threading.Thread(target=lambda op=op: out.__setitem__(op, w.call(dict(op=op), timeout=10)))
           for op in ("stats", "rotamers")]
    for t in ths:
        t.start()
        time.sleep(0.05)
    for t in ths:
        t.join(10)
    assert w.info == {"atoms": 10}
    assert out["stats"]["op"] == "stats" and out["rotamers"]["op"] == "rotamers"
    for _ in range(100):
        if w._ended:
            break
        time.sleep(0.02)
    with pytest.raises(RuntimeError, match="ended"):
        w.call(dict(op="stats"), timeout=5)


def test_worker_delivers_build_missing_reply_after_the_deadline(tmp_path):
    from types import SimpleNamespace
    from celeris import modelzone_api as mza

    to_w, from_w = _Pipe(), _Pipe()
    w = mza.Worker.__new__(mza.Worker)
    w.p = SimpleNamespace(stdin=to_w.w, stdout=from_w.r)
    w.lock, w.info, w.log_path = threading.Lock(), {"ok": True}, str(tmp_path / "worker.log")
    w._opened, w._waiting, w._wlock, w._next, w._ended = threading.Event(), {}, threading.Lock(), 0, None
    w._opened.set()
    pump = threading.Thread(target=w._pump, daemon=True)
    pump.start()
    reply = {"ok": True, "timed_out": True, "trace": {"serial": 2}, "state": {"edits": 1}}
    received = []

    def finish_current_gap():
        with io.BufferedReader(to_w.r) as requests, from_w.w as answers:
            request = json.loads(requests.readline())
            received.append(request)
            time.sleep(0.05)
            answers.write((json.dumps(dict(reply, _id=request["_id"])) + "\n").encode())

    worker = threading.Thread(target=finish_current_gap, daemon=True)
    worker.start()
    try:
        sent = time.monotonic()
        assert w.call({"op": "build_missing"}, timeout=0) == reply
        assert sent <= received[0]["_build_deadline"] <= time.monotonic()
    finally:
        worker.join(5)
        pump.join(5)
        to_w.w.close()
        from_w.r.close()


def test_open_time_reads_answer_while_the_warm_up_runs(case, monkeypatch, tmp_path):
    """The worker (serve) answers the reads the page sends as the editor opens - its open (coords), links, the ligand
    dictionaries, atom names - while the warm-up's first whole-model step is still running: ligand_restraints was
    answered as a writer, which waited for that step and held every read sent after it."""
    import queue
    import sys
    from types import SimpleNamespace
    eng = engine(case, rmsd=0)
    gate, started = threading.Event(), threading.Event()
    real = ms.ensure

    def slow(e, cc=True):                                # (the problems list of a model measured the first time)
        started.set()
        gate.wait(30)
        return real(e, cc)

    class Prj:
        def __init__(self, root):
            pass

        def job(self, name):
            return SimpleNamespace(name=name, data_path=str(tmp_path))
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")
    monkeypatch.setattr(ms, "ensure", slow)
    monkeypatch.setattr(mz, "open_engine", lambda prj, j, device=None, log=print: eng)
    monkeypatch.setattr("celeris.project.Project", Prj)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    r_in, w_in = os.pipe()
    r_out, w_out = os.pipe()
    worker_out = os.fdopen(w_out, "w")
    monkeypatch.setattr(sys, "stdin", os.fdopen(r_in, "r"))
    monkeypatch.setattr(sys, "stdout", worker_out)
    send, answers, got = os.fdopen(w_in, "w"), os.fdopen(r_out, "r"), queue.Queue()

    def pump():                                          # (answers read here: the test waits with a time-out)
        for line in answers:                             # (to EOF, whatever a line holds: the pipe never fills)
            try:
                got.put(json.loads(line))
            except ValueError:
                got.put(dict(ok=False, _id=-1, line=line))
    threading.Thread(target=pump, daemon=True).start()
    th = threading.Thread(target=mz.serve, args=("root", "job", "cpu", 60.0), daemon=True)
    th.start()
    try:
        assert got.get(timeout=30)["ok"]                 # (opened)
        assert started.wait(20)
        ops = ("ligand_restraints", "coords", "links", "atom_info")
        for i, op in enumerate(ops):
            send.write(json.dumps(dict(op=op, _id=i)) + "\n")
            send.flush()
        out = [got.get(timeout=15) for _ in ops]
        assert sorted(d["_id"] for d in out) == list(range(len(ops))) and all(d["ok"] for d in out)
        assert not gate.is_set()                         # (all of them while the warm-up's step waited)
    finally:
        gate.set()
        try:
            send.write('{"op": "close", "_id": 99}\n')
            send.flush()
            send.close()                                 # (EOF: the worker's request reader ends too)
        except OSError:
            pass
        th.join(30)
        worker_out.close()                               # (EOF: the answers' pump ends)
    assert not th.is_alive()


def test_open_line_takes_the_gpu_question_asked_ahead(case):
    """serve asks where a big zone would run while the engine opens (_Ahead): the open line's keys are route_info's."""
    eng = engine(case, rmsd=0)
    ahead = mz._Ahead(lambda: mz.route_choice(mz.GPU_MIN_ATOMS, eng.dev))
    assert mz.route_info(eng, ahead.result()) == mz.route_info(eng)
    bad = mz._Ahead(lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        bad.result()
