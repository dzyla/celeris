# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RefineModel's morph stage (morphfit.py) on a small synthetic case with a known answer (CPU: CELERIS_DEVICE=cpu).

Two copies of the protein fragment of test_modelrefine side by side; the map is the true model's at 4 A. The second
copy is moved 6 A and turned 12 degrees out of its density: the stage brings it back (C-alpha rmsd to the truth), the
first copy stays where it is, the test says the model is displaced; on the true model the test says it is not and
auto leaves it alone; the per-chain CC at the morph resolution rises for the moved chain.

    CELERIS_DEVICE=cpu pytest -q tests/test_morphfit.py
"""
import math
import os
import re

import numpy as np
import torch

from celeris import gpu
from celeris import modelrefine as mr
from celeris import modelval as mv
from celeris import morphfit as mf

DATA = os.path.join(os.path.dirname(__file__), "data")
APIX, RES, N = 1.0, 4.0, 80


def rotation(u, deg):
    u = np.asarray(u, float) / np.linalg.norm(u)
    th = math.radians(deg)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def _case():
    from celeris.modelfit import lowpass
    m = mr.input_model(mv.read_model(os.path.join(DATA, "frag_protein.pdb")))
    x = m.xyz - m.xyz.mean(0)
    ev = np.linalg.eigh(np.cov(x.T))[1]
    thin = ev[:, 0]
    w = float(np.ptp(x @ thin))
    a, b = mv.subset(m, np.arange(len(m))), mv.subset(m, np.arange(len(m)))
    a.xyz = x - thin * (w / 2 + 1.5) + N * APIX / 2
    b.xyz = x + thin * (w / 2 + 1.5) + N * APIX / 2
    a.chain = np.array(["A"] * len(a))
    b.chain = np.array(["B"] * len(b))
    truth = mv.subset(a, np.arange(len(a)))
    for n in mv.atom_fields(truth):     # (the model-level ss / links are not per atom)
        setattr(truth, n, np.concatenate([getattr(a, n), getattr(b, n)]))
    v = lowpass(mv.model_map(truth, N, APIX, (0, 0, 0)), APIX, RES).cpu().numpy()
    move = truth.chain.astype(str) == "B"
    start = mv.subset(truth, np.arange(len(truth)))
    c = truth.xyz[move].mean(0)
    start.xyz = truth.xyz.copy()
    start.xyz[move] = (truth.xyz[move] - c) @ rotation(ev[:, 2], 12.0).T + c + 6.0 * thin / np.linalg.norm(thin)
    return truth, start, v, move


def _run(model, v, mode):
    from celeris import restraints as rs
    dev = mv._dev()
    T = rs.build(model)
    energy = mr.Energy(T, dev)
    x = torch.as_tensor(T.x0, device=dev)
    y, rec = mf.morph_model(energy, x, v, APIX, (0.0, 0.0, 0.0), RES, 0.0, "auto", mode, T=T, log=lambda *a: None)
    return T, x, y, rec


def _ca_rmsd(T, y, truth, sel):
    ca = np.flatnonzero((T.model.name.astype(str) == "CA") & sel[T.keep])
    yt = truth.xyz[T.keep][ca]
    return float(np.sqrt(((np.asarray(y)[ca] - yt) ** 2).sum(1).mean()))


def test_moved_chain_comes_back():
    truth, start, v, move = _case()
    T, x, y, rec = _run(start, v, "auto")
    y = y.cpu().numpy()
    assert rec["test"]["run"] and rec["ran"] and not rec.get("undone")
    before = _ca_rmsd(T, x.cpu().numpy(), truth, move)
    after = _ca_rmsd(T, y, truth, move)
    still = _ca_rmsd(T, y, truth, ~move)
    assert before > 5.0
    assert after < 1.5, (before, after)
    assert still < 0.8, still
    ri = mf.residues_of(T)
    tab = mf.chain_table(T, ri, [x, torch.as_tensor(y)], ["before", "morph"], v, APIX, (0, 0, 0), rec["resolution_a"], mv._dev())
    b = {r["chain"]: r for r in tab}["B"]
    assert b["cc_morph"] > b["cc_before"] + 0.2


def test_fitted_model_left_alone():
    truth, _start, v, _move = _case()
    T, x, y, rec = _run(truth, v, "auto")
    assert not rec["test"]["run"] and not rec["ran"]
    assert torch.equal(x, y)


def test_fitmodel_morph_cross_validated(tmp_path):
    """FitModel's morph on a map job with half maps (independent noise each): the morph fits half map 1 alone and the
    summary holds CC_mask / Q / FSC on the work and the free half before and after (the moved chain's return gains on
    both: signal, not the work half's noise); the report grades FSC work vs free. Without half maps: "not
    cross-validated". morph_final_full refits the full map and the report then tests nothing."""
    from celeris import abinitio as ab
    from celeris import jobs
    from celeris.project import Project
    truth, start, v, _move = _case()
    p = Project(str(tmp_path / "prj"))
    g = np.random.default_rng(3)
    sd = float(np.std(v))
    h1 = v + 0.6 * sd * g.normal(size=v.shape).astype(np.float32)
    h2 = v + 0.6 * sd * g.normal(size=v.shape).astype(np.float32)
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "halves")
    for nm, x in (("map.mrc", 0.5 * (h1 + h2)), ("map_nomask.mrc", 0.5 * (h1 + h2)), ("half1_unfil.mrc", h1),
                  ("half2_unfil.mrc", h2)):
        ab._save_mrc(rj.out(nm), torch.as_tensor(x), APIX)
    p.set_status(rj, "finished", dict(resolution_a=RES, box=N, apix=APIX))
    mv.write_pdb(p.abs("start.pdb"), start)
    quiet = (lambda *a: None)
    j = jobs.new_job(p, "FitModel", {"map": rj.id}, dict(model="start.pdb", search="local", morph="morph",
                                                          morph_final_full=False, check_hand=False, q_scores=False))
    s = jobs.registry()["FitModel"].run(p, j, log=quiet)
    cv = s["morph"]["cross_validation"]
    print("\n[fit] cross-validated morph:", {k: cv[k] for k in cv if k != "note"})
    assert cv["tested"] and s["morph"]["fitted_against"] == "half map 1" and cv["free"] == "half map 2"
    assert cv["written_model"] and not os.path.exists(j.out("fitted_half1.cif"))
    assert cv["gain_work"] > 0.05 and cv["gain_free"] > 0.05            # the moved chain's return: in both halves
    assert s["work_free_test"] == "tested" and s["work_half"] == 1
    assert "half map 1" in s["report_map"]
    # refit against the full map at the end (the default): the numbers stay the half fit's, the report tests nothing
    j2 = jobs.new_job(p, "FitModel", {"map": rj.id}, dict(model="start.pdb", search="local", morph="morph",
                                                           check_hand=False, q_scores=False))
    s2 = jobs.registry()["FitModel"].run(p, j2, log=quiet)
    cv2 = s2["morph"]["cross_validation"]
    assert s2["morph"]["fitted_against"] == "the full map" and cv2["tested"]
    assert s2["work_free_test"] == "not tested"
    # ... and say they are a test fit's, not the written model's: the test fit is on disk
    assert cv2["written_model"] is False and "not the written model" in cv2["of"]
    assert os.path.isfile(j2.out("fitted_half1.cif"))
    tf = mv.read_model(j2.out("fitted_half1.cif"))
    fm = mv.read_model(j2.out("fitted.cif"))
    assert len(tf) == len(fm) and np.abs(tf.xyz - fm.xyz).max() > 1e-3        # another fit: the half map's


def test_fitmodel_reads_a_prediction_plddt_as_b(tmp_path):
    """A predicted model (pLDDT in the B column, an ALPHAFOLD header): FitModel turns it into B as RefineModel does
    (modelval.plddt_as_b) before its model maps and writes that B (not pLDDT 90 read as B 90)."""
    from celeris import abinitio as ab
    from celeris import jobs
    from celeris.fragments import plddt_to_b
    from celeris.project import Project
    truth, _start, v, _move = _case()
    p = Project(str(tmp_path / "prj"))
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "map")
    ab._save_mrc(rj.out("map.mrc"), torch.as_tensor(v), APIX)
    p.set_status(rj, "finished", dict(resolution_a=RES, box=N, apix=APIX))
    pred = mv.subset(truth, np.arange(len(truth)))
    pred.b = np.full(len(pred), 90.0, np.float32)
    mv.write_pdb(p.abs("pred.pdb"), pred)
    with open(p.abs("pred.pdb"), encoding="utf-8") as fh:
        text = fh.read()
    with open(p.abs("pred.pdb"), "w", encoding="utf-8") as fh:
        fh.write("HEADER    ALPHAFOLD PREDICTION\n" + text)
    j = jobs.new_job(p, "FitModel", {"map": rj.id}, dict(model="pred.pdb", search="local", morph="off",
                                                          check_hand=False, q_scores=False))
    s = jobs.registry()["FitModel"].run(p, j, log=lambda *a: None)
    assert s["plddt_as_b"]["source"] == "AlphaFold header record"
    b = mv.read_model(j.out("fitted.cif")).b
    assert np.allclose(b, float(plddt_to_b(np.array([90.0]))[0]), atol=0.01), b[:5]


def _field_one_pass(mom, x, zs, atom_res, pts, res_a, step=mf.SHIFT_STEP_A):
    """The shift field with every (residue, shift) score of the grid held at once (the code before the scores were
    made a chunk of planes at a time): the reference the chunked field must reproduce."""
    dev = x.device
    nres = len(pts)
    search = max(2.0 * step, mf.SEARCH_FRAC * res_a)
    shifts, m = mf.shift_grid(search, step, dev)
    s = mf.score_table(mom, x, zs, atom_res, nres, shifts)
    cnt = torch.zeros(nres, device=dev).index_add_(0, atom_res, zs)
    sw = mf.WINDOW_FRAC * res_a
    W = mf._gaussian_matrix(pts, sw, 2 * sw, dev)
    T_ = len(shifts)
    S = torch.sparse.mm(W, s.reshape(nres, T_ * 3)).view(nres, T_, 3) / torch.sparse.mm(W, cnt[:, None]).clamp_min(1e-6)[:, :, None]
    S = mf.contrast(S)
    pen = S - mf.LAMBDA * (shifts ** 2).sum(1)[None]
    k = pen.argmax(1)
    n = 2 * m + 1
    rows = torch.arange(nres, device=dev)
    t = []
    for idx, stride in ((k % n, 1), ((k // n) % n, n), (k // (n * n), n * n)):
        inside = (idx > 0) & (idx < n - 1)
        a, b, c = S[rows, torch.where(inside, k - stride, k)], S[rows, k], S[rows, torch.where(inside, k + stride, k)]
        t.append(mf._parabola(idx, a, b, c, n, m, step))
    t = torch.stack(t, 1)
    g = pen[rows, k] - S[:, (T_ - 1) // 2]
    return dict(t=t, gain=g, best=k)


def _field_inputs(model):
    from celeris import restraints as rs
    dev = mv._dev()
    T = rs.build(model)
    energy = mr.Energy(T, dev)
    x = torch.as_tensor(T.x0, device=dev)
    ri = mf.residues_of(T)
    return T, energy, x, ri, torch.as_tensor(ri["atom_res"], device=dev), x[torch.as_tensor(ri["idx"], device=dev)].cpu().numpy().astype(np.float64)


def test_shift_field_in_chunks_is_the_one_pass_field():
    """The shift field made a chunk of z-planes of the shift grid at a time (1, 2, 5 planes, or as many as memory
    allows) finds every residue's best shift, its parabolic refinement (neighbours across a chunk's edge too) and gain
    as the field with the whole grid at once."""
    _truth, start, v, _move = _case()
    T, energy, x, ri, atom_res, pts = _field_inputs(start)
    rm = mf.morph_resolution(RES)
    level = mr.MapLevel(v, APIX, (0.0, 0.0, 0.0), rm, x, x.device, pad_a=14.0 + mf.RIGID_SEARCH_A)
    mom = mf.moments(level, rm)
    ref = _field_one_pass(mom, x, energy.zs, atom_res, pts, rm)
    n = 2 * int(max(2.0 * mf.SHIFT_STEP_A, mf.SEARCH_FRAC * rm) // mf.SHIFT_STEP_A) + 1
    edge = 0
    for planes in (1, 2, 5, 0):
        f = mf.shift_field(mom, x, energy.zs, atom_res, pts, rm, planes=planes)
        assert torch.allclose(f["t"], ref["t"], atol=1e-4), (planes, (f["t"] - ref["t"]).abs().max())
        assert torch.allclose(f["gain"], ref["gain"], atol=1e-5), planes
        if planes == 2:                         # bests on a chunk's first / last plane: neighbours read across the edge
            iz = ref["best"] // (n * n)
            edge = int(((iz % 2 == 0) & (iz > 0)).sum() + ((iz % 2 == 1) & (iz < n - 1)).sum())
    assert edge > 0
    assert float(f["u"].norm(dim=1).max()) > 2.0                 # (the moved chain: a field that moves something)


def test_morph_under_a_small_memory_budget(monkeypatch):
    """A card too small for the shift field's chunk: score tables over a budget raise out of memory (as a full card
    would); the field halves its chunk until it fits, says so once per halving, and the morph ends where it ends with
    memory to spare."""
    truth, start, v, move = _case()
    T, x, y0, rec0 = _run(start, v, "on")
    ri = mf.residues_of(T)
    nres = len(ri["idx"])
    rm = mf.morph_resolution(RES)
    n = 2 * int(max(2.0 * mf.SHIFT_STEP_A, mf.SEARCH_FRAC * rm) // mf.SHIFT_STEP_A) + 1
    limit = 2 * n * n * nres                    # floats per score table: 2 planes of the field (the rigid stage's
    real = mf.score_table                        # per-body tables, 17^3 x bodies, stay under it)

    def small_card(mom, x_, w, owner, n_own, shifts, max_points=1e7):
        if n_own * len(shifts) > limit:
            raise gpu.OutOfMemoryError("CUDA out of memory (test: a small card)")
        return real(mom, x_, w, owner, n_own, shifts, max_points)
    monkeypatch.setattr(mf, "score_table", small_card)
    monkeypatch.setattr(mf, "_field_planes", lambda dev, nres_, plane, n_: n_)     # (planned from a card that has room)
    from celeris import restraints as rs
    dev = mv._dev()
    T2 = rs.build(start)
    energy = mr.Energy(T2, dev)
    lines = []
    y, rec = mf.morph_model(energy, torch.as_tensor(T2.x0, device=dev), v, APIX, (0.0, 0.0, 0.0), RES, 0.0, "auto",
                            "on", T=T2, log=lines.append)
    halved = [ln for ln in lines if "out of GPU memory" in ln]
    assert halved, lines
    for ln in halved:                           # "... with P of N planes of trial shifts per pass, continued with k"
        p_, n_, k_ = map(int, re.search(r"with (\d+) of (\d+) planes .* continued with (\d+)$", ln).groups())
        assert k_ < p_ and k_ * n_ * n_ * nres <= limit, ln
    assert rec["test"] == rec0["test"]
    # the same morph: exact on the CPU to 1e-3 A; on a GPU its sums' order (and the halved chunks') moves atoms by
    # up to ~0.004 A on one RTX 4500 node, 0.011 A on another
    assert float((y - y0).norm(dim=1).max()) < (1e-3 if not gpu.is_gpu(dev) else 5e-2)
    assert _ca_rmsd(T2, y.cpu().numpy(), truth, move) < 1.5


def test_batches_halve_on_any_gpu_out_of_memory():
    """gpu.in_batches: the allocator's error and a library's failed work area (cuFFT ALLOC_FAILED, a RuntimeError)
    both halve the batch; every item is consumed once, in order; any other error is raised."""
    errs = iter([gpu.OutOfMemoryError("CUDA out of memory"), RuntimeError("cuFFT error: CUFFT_ALLOC_FAILED")])
    seen = []

    def compute(i, b):
        if b > 2:
            raise next(errs, gpu.OutOfMemoryError("CUDA out of memory"))
        return list(range(i, i + b))
    assert gpu.in_batches(compute, lambda i, b, out: seen.extend(out), 11, 8) == 2
    assert seen == list(range(11))

    def broken(i, b):
        raise RuntimeError("not memory")
    try:
        gpu.in_batches(broken, lambda *a: None, 4, 4)
        raise AssertionError("raised nothing")
    except RuntimeError as e:
        assert str(e) == "not memory"
