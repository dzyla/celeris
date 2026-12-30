# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor (celeris/structor.py): the plumbing on a small synthetic map, on the CPU, with the detector's candidates given
(the C-alphas, N, C and residue types of a known fragment) and a tiny random weight file: links, register, pruning,
names (sequence / guessed / ALA), the backbone, the weight file's format checks and its download; the job (three stage
models, its tables, the summary, Model from sequence's source structor) and Exemplar's side (Build model queued from
the editor, the stages as the job goes, the stage models loaded into Versions, shown as ghosts, restored as one
undoable edit; a C-alpha trace refused as the working model).

    CELERIS_DEVICE=cpu pytest -q tests/test_structor.py
"""
import json
import time
import os

import numpy as np
import pytest
import torch

from celeris import modelval as mv
from celeris import structor as so
from celeris import structor_nets as sn
from celeris import structor_trace as tr

from test_modelrefine import APIX, RES, SILENT, frag, synth

torch.set_num_threads(2)
THREE1 = {v: k for k, v in tr.THREE.items()}


def _truth():
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    return m


def _residues(m):
    nm = np.char.strip(m.name.astype(str))
    ca = np.flatnonzero(nm == "CA")
    keys = [(str(m.chain[i]), str(m.resseq[i]).strip()) for i in ca]
    at = {}
    for i in range(len(m)):
        at.setdefault((str(m.chain[i]), str(m.resseq[i]).strip()), {})[nm[i]] = np.asarray(m.xyz[i], float)
    return ca, keys, at


def candidates_of(m, shift=np.zeros(3), stray=True):
    """The detector's output for model m as it should be (A, voxel 0 at 0 = m's frame minus shift): one candidate per
    residue (score 0.9, its type at probability 0.8) and, with stray, two candidates far away (a fragment to prune)."""
    ca, keys, at = _residues(m)
    pos = np.array([at[k]["CA"] for k in keys]) - shift
    n = np.array([at[k]["N"] for k in keys]) - shift
    c = np.array([at[k]["C"] for k in keys]) - shift
    prob = np.full((len(keys), 21), 0.2 / 20, np.float32)
    for i, k in enumerate(keys):
        prob[i, tr.AA1_INDEX[THREE1.get(str(m.resname[ca[i]]).strip(), "A")]] = 0.8
    score = np.full(len(keys), 0.9)
    if stray:
        far = pos.max(0) + 12.0
        pos = np.vstack([pos, far, far + [3.8, 0, 0]])
        n = np.vstack([n, far - [1.2, 0.5, 0], far + [2.6, 0.5, 0]])
        c = np.vstack([c, far + [1.2, 0.5, 0], far + [5.0, 0.5, 0]])
        prob = np.vstack([prob, np.full((2, 21), 1 / 21, np.float32)])
        score = np.concatenate([score, [0.5, 0.5]])
    return dict(ca=pos, n=n, c=c, nxt=pos, prv=pos, score=score, aa_prob=prob.astype(np.float32),
                feat=np.zeros((len(pos), 8), np.float16), vox=np.zeros((len(pos), 3), np.int16))


def truth_links(c, W, st, log=print):
    """A builder for the tests: each candidate linked to the next one in order when within 4.2 A."""
    ix = np.flatnonzero(c["score"] >= st["det_cut"])
    P = c["ca"][ix]
    succ = -np.ones(len(ix), int)
    for k in range(len(ix) - 1):
        if np.linalg.norm(P[k + 1] - P[k]) < 4.2:
            succ[k] = k + 1
    return ix, succ, c["score"][ix]


so.register_builder("test_truth", truth_links)


def tiny_weights(path, builder="test_truth", fmt=1, sfmt=1):
    torch.manual_seed(0)
    det = sn.UNet3D(widths=(8, 16), blocks=(1, 1))
    lk = sn.Linker(dn=24, de=44, d=16, de_h=8, layers=1, heads=2)
    torch.save(dict(format=fmt, name="test", detector=dict(config=det.config(), state=det.state_dict()),
                    linker=dict(cfg=lk.cfg, state=lk.state_dict()), stage2=None,
                    settings=dict(format=sfmt, builder=builder, hand_builder=builder, det_cut=0.1, u=2.0, thr=0.05, halo=8, register={},
                                  prune=dict(min_len=3, min_score=0.0)),
                    provenance=dict(trained_on="nothing: a test")), path)
    return str(path)


@pytest.fixture(scope="module")
def wfile(tmp_path_factory):
    return tiny_weights(tmp_path_factory.mktemp("w") / "w.pt")


def _seq(m):
    ca, keys, at = _residues(m)
    return "".join(THREE1.get(str(m.resname[i]).strip(), "A") for i in ca)


# ------------------------------------------------------------------------------------------------- the pipeline
def test_threaded_trace_on_the_truth(wfile):
    m = _truth()
    c = candidates_of(m)
    W = so.load_weights(wfile, "cpu", log=SILENT)
    seq = _seq(m)
    got = []
    r = so.trace_map(None, APIX, {"P": seq}, W, "cpu", candidates=c, chain_ids_of=lambda e, k: "Q",
                     on_stage=lambda k, mm, pr: got.append((k, len(mm), None if pr is None else len(pr))), log=SILENT)
    n = len(seq)
    st = r["stats"]
    assert st["residues"] == n and st["residues_placed"] == n and st["fragments_pruned"] == 1 and st["residues_pruned"] == 2
    assert [g[0] for g in got] == ["trace", "built"] and got[0][2] == 2              # the pruned candidates beside the trace
    t = r["trace"]
    assert set(np.char.strip(t.name.astype(str))) == {"CA"} and set(t.chain.astype(str)) == {"Q"}
    assert [int(x) for x in t.resseq] == list(range(1, n + 1))                          # numbered by the sequence
    assert "".join(THREE1[str(x)] for x in t.resname) == seq
    # the backbone from ideal geometry through the true C-alphas lands on the true N and C
    b = r["built"]
    bn = np.char.strip(b.name.astype(str))
    ca, keys, at = _residues(m)
    for name in ("N", "C"):
        X = np.asarray(b.xyz)[bn == name]
        T = np.array([at[k][name] for k in keys])
        assert np.sqrt(((X - T) ** 2).sum(1).mean()) < 0.6, name
    assert all(row["named_by"] == "sequence" for row in r["rows"])


def test_sequences_as_typed_are_threaded(wfile):
    # build / trace_map called with a sequence in lower case or with line breaks (as pasted): threaded as the same
    # sequence in upper case, not left unplaced without a word (the register knows upper-case letters only)
    m = _truth()
    seq = _seq(m)
    W = so.load_weights(wfile, "cpu", log=SILENT)
    c = candidates_of(m)
    up = so.trace_map(None, APIX, {"P": seq}, W, "cpu", candidates=c, log=SILENT)
    assert up["stats"]["residues_placed"] == len(seq)
    typed = seq[:5].lower() + "\n " + seq[5:].lower() + "\n"
    lo = so.trace_map(None, APIX, {"P": typed}, W, "cpu", candidates=c, log=SILENT)
    assert lo["stats"]["residues_placed"] == len(seq)
    assert list(lo["trace"].resname) == list(up["trace"].resname) and list(lo["trace"].resseq) == list(up["trace"].resseq)
    assert so.clean_sequences(None) is None and so.clean_sequences({}) == {}


def test_composition_budget_and_order():
    """The stated composition bounds the model: placed pieces first, then unplaced pieces nearest the placed model while
    they fit (a piece too large is left out, a smaller one further away may still fit); copies = the larger of the
    stated copies and those the placed residues fill (not the copies holding any placed residue)."""
    pos = np.zeros((26, 3))
    pos[:10, 0] = np.arange(10) * 3.8                   # placed, entity P copy 0
    pos[10:15] = [0, 4.0, 0] + np.arange(5)[:, None] * [3.8, 0, 0]       # unplaced, 4 A away
    pos[15:23] = [0, 30.0, 0] + np.arange(8)[:, None] * [3.8, 0, 0]      # unplaced, 30 A away, 8 residues
    pos[23:26] = [0, 60.0, 0] + np.arange(3)[:, None] * [3.8, 0, 0]      # unplaced, 60 A away, 3 residues
    lab = np.zeros(26, int)
    lab[:10] = np.arange(1, 11)
    ent = np.array(["P"] * 10 + [""] * 16, dtype=object)
    pieces = [list(range(10)), list(range(15, 23)), list(range(10, 15)), list(range(23, 26))]   # not in distance order
    seqs = {"P": "A" * 18}
    assert tr.composition_budget(seqs, {"P": 1}, ent, lab) == 18
    assert tr.composition_budget(seqs, None, ent, lab) == 18
    assert tr.composition_budget(seqs, {"P": 3}, ent, lab) == 54
    assert tr.composition_budget({"P": "A" * 4}, {"P": 1}, ent, lab) == 12      # 10 placed fill 3 copies of 4
    score = np.full(26, 0.5)
    assert tr.beyond_composition(pieces, pos, lab, score, 18) == [1]          # 10 + 5 (4 A) + 3 (60 A) kept, the 8 (30 A) out
    assert tr.beyond_composition(pieces, pos, lab, score, 20) == [1]          # the 8 does not fit after the 5, the 3 does
    assert tr.beyond_composition(pieces, pos, lab, score, 100) == []
    assert tr.beyond_composition(pieces, pos, lab, score, 10) == [1, 2, 3]
    score2 = score.copy()
    score2[23:26] = 0.9                                 # nothing placed: higher mean score first
    assert tr.beyond_composition(pieces[1:], pos, lab, score2, 4) == [0, 1]
    assert tr.beyond_composition(pieces[:1], pos, lab, score, 1) == []        # placed pieces are never left out


def test_unplaced_composition_is_opt_in():
    """The composition rule was chosen after the sealed test's results (post hoc): until a held-out check passes, the job
    builds every traced chain by default and the rule is an opt-in choice (owner 12-22)."""
    import inspect
    from celeris import uimeta
    assert so.StructorSettings().unplaced == "keep"
    assert inspect.signature(so.build).parameters["unplaced"].default == "keep"
    assert inspect.signature(so.trace_map).parameters["unplaced"].default == "keep"
    f = uimeta.TYPES["Structor"]["fields"]["unplaced"]
    assert [c[0] for c in f["choices"]] == list(so.UNPLACED) and so.UNPLACED[0] == "keep"
    assert "composition" in so.UNPLACED


def test_unplaced_chains_past_the_composition(wfile):
    """A traced chain in density the stated components cannot hold (no place in the sequence) is left out of the model
    by unplaced composition and drop, kept by keep; it joins the pruned candidates and is counted."""
    m = _truth()
    seq = _seq(m)
    c = candidates_of(m)
    k = 6                                               # a 6-residue chain far away, residue types uninformative
    far = {f: c[f][:k] + [0.0, 0.0, 45.0] for f in ("ca", "n", "c")}
    c2 = dict(c, ca=np.vstack([c["ca"], far["ca"]]), n=np.vstack([c["n"], far["n"]]), c=np.vstack([c["c"], far["c"]]),
              score=np.concatenate([c["score"], np.full(k, 0.9)]),
              aa_prob=np.vstack([c["aa_prob"], np.full((k, 21), 1 / 21, np.float32)]))
    c2["nxt"], c2["prv"] = c2["ca"], c2["ca"]
    c2["feat"] = np.zeros((len(c2["ca"]), 8), np.float16)
    c2["vox"] = np.zeros((len(c2["ca"]), 3), np.int16)
    W = so.load_weights(wfile, "cpu", log=SILENT)
    n = len(seq)
    keep = so.trace_map(None, APIX, {"P": seq}, W, "cpu", candidates=c2, log=SILENT, unplaced="keep", copies={"P": 1})
    assert keep["stats"]["residues"] == n + k and keep["stats"]["residues_placed"] == n
    assert sum(r["named_by"] == "poly-Ala" for r in keep["rows"]) == k
    assert keep["stats"]["residues_beyond_composition"] == 0
    f0, p0 = keep["stats"]["fragments_kept"], keep["stats"]["fragments_pruned"]
    for how in ("composition", "drop"):
        lines = []
        r = so.trace_map(None, APIX, {"P": seq}, W, "cpu", candidates=c2, log=lines.append, unplaced=how, copies={"P": 1})
        st = r["stats"]
        assert st["residues"] == n and st["residues_placed"] == n and st["residues_beyond_composition"] == k, how
        assert len(r["pruned"]) == k + 2 and all(row["named_by"] == "sequence" for row in r["rows"])
        assert set(r["trace"].chain.astype(str)) == {"A"}                      # chain ids stay consecutive
        assert any("left out of the model" in x for x in lines)
        assert (st["fragments_kept"], st["fragments_pruned"]) == (f0 - 1, p0 + 1), how    # the far chain moved over
    # the stated copies make room for it: composition keeps it, drop does not
    r = so.trace_map(None, APIX, {"P": seq}, W, "cpu", candidates=c2, log=SILENT, unplaced="composition", copies={"P": 2})
    assert r["stats"]["residues"] == n + k and r["stats"]["residues_beyond_composition"] == 0
    with pytest.raises(ValueError, match="unplaced"):
        so.trace_map(None, APIX, {"P": seq}, W, "cpu", candidates=c2, log=SILENT, unplaced="all")


def test_sequence_free_names(wfile):
    m = _truth()
    c = candidates_of(m, stray=False)
    W = so.load_weights(wfile, "cpu", log=SILENT)
    r = so.trace_map(None, APIX, None, W, "cpu", seqfree_types="predicted", candidates=c, log=SILENT, mpnn=False)
    assert "".join(THREE1[str(x)] for x in r["trace"].resname) == _seq(m)              # the detector's most likely types
    assert all(row["named_by"] == "network guess" for row in r["rows"]) and r["stats"]["residues_guessed"] == len(r["rows"])
    r = so.trace_map(None, APIX, None, W, "cpu", seqfree_types="ala", candidates=c, log=SILENT)
    assert set(r["trace"].resname.astype(str)) == {"ALA"} and r["stats"]["residues_guessed"] == 0


@pytest.fixture
def profile_weights(tmp_path):
    """A profile weight file with random tensors (structor_mpnn.random_state; no weights are installed), its output
    layer scaled down so that the map evidence stays the stronger term."""
    import torch
    from celeris import structor_mpnn as smp
    ck = smp.random_state(seed=1)
    ck["model_state_dict"]["W_out.weight"] *= 0.1
    f = tmp_path / "profile.pt"
    torch.save(ck, f)
    return str(f)


def test_mpnn_profile(profile_weights):
    """The residue-type profile (structor_mpnn): log-probabilities over 20 types per residue, the same by any block
    size (the blocked neighbour search and layers are the whole structure's), log-odds 0 on fragments shorter than the
    register's minimum; no weights given or installed: not available."""
    from celeris import structor_mpnn as smp
    assert smp.available(profile_weights) and not smp.available(profile_weights + ".missing")
    m = _truth()
    ca, keys, at = _residues(m)
    pos = np.array([at[k]["CA"] for k in keys])
    half = len(pos) // 2
    lp = smp.profiles([pos[:half], pos[half:]], "cpu", weights=profile_weights)
    assert [len(x) for x in lp] == [half, len(pos) - half]
    allp = np.vstack(lp)
    assert np.isfinite(allp).all() and np.allclose(np.exp(allp).sum(1), 1.0, atol=1e-5)
    old = smp.BLOCK
    try:
        smp.BLOCK = 5
        lp5 = np.vstack(smp.profiles([pos[:half], pos[half:]], "cpu", weights=profile_weights))
    finally:
        smp.BLOCK = old
    assert np.abs(lp5 - allp).max() < 1e-4
    frags = [list(range(half)), [half, half + 1]]                       # the second fragment is too short
    lo = smp.node_logodds(pos, frags, 3, "cpu", weights=profile_weights)
    assert lo.shape == (len(pos), 20) and not lo[half:].any() and lo[:half].any()


def test_mpnn_in_the_register(wfile, profile_weights, monkeypatch):
    """Asked for without weights (none installed) the job runs without the profile and says so; with weights the
    register still threads the true sequence (strong map evidence) and the summary records the weight; off, no
    profile is computed."""
    monkeypatch.delenv("CELERIS_STRUCTOR_MPNN", raising=False)
    m = _truth()
    c = candidates_of(m)
    W = so.load_weights(wfile, "cpu", log=SILENT)
    seq = _seq(m)
    lines = []
    none = so.trace_map(None, APIX, {"P": seq}, W, "cpu", candidates=c, log=lines.append, mpnn=True)
    assert none["stats"]["mpnn_weight"] == 0.0 and "mpnn" not in none["stats"]["seconds"]
    assert any("no weights for the residue profile" in x for x in lines)
    monkeypatch.setenv("CELERIS_STRUCTOR_MPNN", profile_weights)
    on = so.trace_map(None, APIX, {"P": seq}, W, "cpu", candidates=c, log=SILENT, mpnn=True)
    off = so.trace_map(None, APIX, {"P": seq}, W, "cpu", candidates=c, log=SILENT, mpnn=False)
    assert on["stats"]["mpnn_weight"] == so.MPNN_W > 0 and off["stats"]["mpnn_weight"] == 0.0
    assert "mpnn" in on["stats"]["seconds"] and "mpnn" not in off["stats"]["seconds"]
    for r in (none, on, off):
        assert r["stats"]["residues_placed"] == len(seq)
        assert "".join(THREE1[str(x)] for x in r["trace"].resname) == seq


def test_link_matching_and_prune():
    # three candidates in a row, the matching links 0 -> 1 -> 2 when the links are cheaper than the ends
    e = np.array([[0, 1], [1, 2], [0, 2]])
    succ = tr.link(3, e, np.array([0.1, 0.1, 5.0]), np.full(3, 2.0), np.full(3, 2.0))
    assert succ.tolist() == [1, 2, -1]
    assert tr.fragments(succ) == [[0, 1, 2]]
    kept, dropped = tr.prune([[0, 1, 2], [3, 4]], np.array([0, 0, 0, 0, 1]), np.ones(5), 3, 0.0)
    assert kept == [[0, 1, 2], [3, 4]] and dropped == []                                 # a placed residue keeps a short one
    kept, dropped = tr.prune([[0, 1, 2], [3, 4]], np.zeros(5, int), np.ones(5), 3, 0.0)
    assert dropped == [[3, 4]]
    # a chain id the user gave goes to its sequence's copy even when an unplaced piece comes first
    pos = np.arange(15, dtype=float).reshape(5, 3) * 3.8 / np.sqrt(3)
    ent = np.array(["", "", "x", "x", "x"], dtype=object)
    _, _, ch, _, _, _ = tr.layout([[0, 1], [2, 3, 4]], pos, ent, np.zeros(5, int), np.array([0, 0, 1, 2, 3]),
                                  {"x": "GLY"}, chain_ids_of=lambda e, c: "A")
    assert list(ch) == ["B", "B", "A", "A", "A"]


def _peptide_by_turns(ca_i, ca_j, c_pred, n_pred):
    # the definition of tr.peptide: every 5 degree turn about the CA - CA axis tried in turn, the first best one kept
    x = tr._unit(ca_j - ca_i)
    ref = c_pred - ca_i
    ref = ref - (ref @ x) * x
    if np.linalg.norm(ref) < 1e-3:
        ref = np.cross(x, [0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.cross(x, [0.0, 1.0, 0.0])
    y0 = tr._unit(ref)
    z0 = np.cross(x, y0)
    best = None
    for th in np.radians(np.arange(0, 360, 5)):
        y = np.cos(th) * y0 + np.sin(th) * z0
        cc = ca_i + tr.C_LOC[0] * x + tr.C_LOC[1] * y
        nn = ca_j + (tr.N_LOC[0] - tr.D_IDEAL) * x + tr.N_LOC[1] * y
        e = np.sum((cc - c_pred) ** 2) + np.sum((nn - n_pred) ** 2)
        if best is None or e < best[0]:
            best = (e, cc, nn)
    _, cc, nn = best
    return cc, nn, cc - tr.B_C_O * tr._unit(tr._unit(ca_i - cc) + tr._unit(nn - cc))


def test_peptide_is_the_turn_by_turn_search():
    # the backbone's peptides are placed with all turns evaluated at once: the same atoms to the last bit as the search
    # turn by turn (float32 predictions as the networks give them, a predicted C on the CA - CA axis, a tie of turns)
    rng = np.random.default_rng(5)
    for k in range(400):
        a = rng.normal(size=3) * 30
        d = rng.normal(size=3)
        b = a + d / np.linalg.norm(d) * rng.uniform(2.8, 4.5)
        cp, npd = a + rng.normal(size=3), b + rng.normal(size=3)
        if k % 50 == 0:
            cp = a + 0.4 * (b - a)
        if k % 3 == 0:
            cp, npd = cp.astype(np.float32), npd.astype(np.float32)
        if k % 70 == 0:
            cp, npd = a.copy(), b.copy()                # every turn equally far: the first one
        for got, want in zip(tr.peptide(a, b, cp, npd), _peptide_by_turns(a, b, cp, npd)):
            assert got.dtype == want.dtype and np.array_equal(got, want)


def _viterbi_move_by_move(lo, ca, seq_idx, P, em=None):
    # the definition of tr.viterbi's table: each (dk, skip) move tried in turn, taken where strictly better
    L, M = len(lo), len(seq_idx)
    if em is None:
        em = np.where(seq_idx[None, :] >= 0, lo[:, np.maximum(seq_idx, 0)], 0.0)
    V = np.full((L, M), tr.NEG)
    bp = np.full((L, M), -1, np.int64)
    V[0] = em[0]
    ar = np.arange(M)
    for k in range(1, L):
        cand = np.full(M, -P.ins * k)
        arg = np.full(M, -1, np.int64)
        for dk in range(1, min(tr.MAX_INS + 1, k) + 1):
            prev = V[k - dk] - P.ins * (dk - 1)
            dd = float(np.linalg.norm(ca[k] - ca[k - dk]))
            for sk in range(max(0, int(np.ceil((dd - 1.0) / 3.8)) - 1), P.max_skip + 1):
                if 1 + sk >= M:
                    break
                sh = np.full(M, tr.NEG)
                sh[1 + sk:] = prev[: M - 1 - sk] - (0.0 if sk == 0 else P.dele_open + P.dele * sk)
                bt = sh > cand
                cand = np.where(bt, sh, cand)
                arg = np.where(bt, (k - dk) * M + ar - 1 - sk, arg)
        V[k] = cand + em[k]
        bp[k] = arg
    W = V - P.ins * (L - 1 - np.arange(L))[:, None]
    endk = W.argmax(0)
    paths = []
    for j in range(M):
        path, cur = -np.ones(L, np.int64), int(endk[j]) * M + j
        while cur >= 0:
            kk, jj = divmod(int(cur), M)
            path[kk] = jj
            cur = int(bp[kk, jj])
        paths.append(path)
    return W[endk, ar], paths


def test_viterbi_is_the_move_by_move_table():
    # the register's table is filled a row at a time over all moves: scores and every traceback equal to the last bit
    # to the move-by-move definition - short sequences (a skip needs room), exact ties (rounded emissions), unknown
    # letters, long C-alpha steps (skips forced), no skips, costs of zero
    rng = np.random.default_rng(11)
    for it in range(150):
        L = int(rng.choice([1, 2, 3, 4, 5, 8, 20, 60]))
        M = int(rng.choice([1, 2, 3, 4, 7, 8, 9, 30, 120]))
        P = tr.RegisterParams(max_skip=int(rng.choice([0, 1, 6, 6, 10])), ins=float(rng.choice([3.0, 0.0, 1.5])),
                              dele=float(rng.choice([1.0, 0.0])), dele_open=float(rng.choice([2.0, 0.0])))
        prob = rng.dirichlet(np.full(21, rng.choice([0.2, 1.0])), size=L).astype(np.float32)
        if it % 5 == 0:
            prob = np.round(prob, 1) + 1e-3
        step = rng.choice([3.8, 3.8, 3.8, 5.5, 7.6, 11.0, 30.0, 0.0], size=L)
        d = rng.normal(size=(L, 3))
        ca = np.cumsum(d / np.linalg.norm(d, axis=1, keepdims=True) * step[:, None], 0)
        if it % 2:
            ca = ca.astype(np.float32)
        seq = rng.integers(-1 if it % 3 == 0 else 0, 20 if it % 4 else 2, size=M)
        em = None if it % 6 else rng.integers(-2, 3, size=(L, M)).astype(float)
        endv, trace = tr.viterbi(tr.logodds(prob, P), ca, seq, P, em)
        want, paths = _viterbi_move_by_move(tr.logodds(prob, P), ca, seq, P, em)
        assert endv.dtype == want.dtype and np.array_equal(endv, want), (it, L, M)
        assert all(np.array_equal(trace(j), paths[j]) for j in range(M)), (it, L, M)


def _line(n, start, step=(3.8, 0.0, 0.0)):
    return np.asarray(start, float)[None] + np.arange(n)[:, None] * np.asarray(step, float)[None]


def _two_chain_model(n, crossed=True):
    # two copies of entity x (2n residues): physical copy A along y = 0, copy B along y = 100 A; crossed: the register
    # wrote A's first half with B's second half as chain A and B's first half with A's second half as chain B
    pos = [_line(n, (0, 0, 0)), _line(n, (n * 3.8, 100 if crossed else 0, 0)), _line(n, (0, 100, 0)),
           _line(n, (n * 3.8, 0 if crossed else 100, 0))]
    chains = ["A", "A", "B", "B"]
    num = np.concatenate([np.arange(1, n + 1), np.arange(n + 1, 2 * n + 1)] * 2)
    return tr.backbone([list(range(k * n, (k + 1) * n)) for k in range(4)], np.vstack(pos),
                       np.vstack(pos) + [0.0, 1.0, 0.0], np.vstack(pos) + [0.0, -1.0, 0.0],
                       np.full(4 * n, "GLY", dtype=object), np.repeat(chains, n).astype(object), num)


def test_regroup_chains_crossed_pair():
    # regroup_chains puts each copy's halves together again (end to start 3.8 A, sequence gap 1) by renaming: no atom
    # moves, chain A holds the y = 0 copy and B the y = 100 copy, numbers unchanged
    n = 30
    m = _two_chain_model(n)
    moves = tr.regroup_chains(m, {"A": "x", "B": "x"})
    assert len(moves) == 2 * n
    out = tr.rename_chains(m, moves)
    assert len(out) == len(m) and sorted(map(tuple, np.round(out.xyz, 6))) == sorted(map(tuple, np.round(m.xyz, 6)))
    ca = np.asarray(out.name) == "CA"
    for c in ("A", "B"):
        y = out.xyz[ca & (np.asarray(out.chain) == c), 1]
        assert np.ptp(y) < 1e-6 and len(y) == 2 * n
        nums = np.asarray(out.resseq)[ca & (np.asarray(out.chain) == c)].astype(int)
        assert list(nums) == list(range(1, 2 * n + 1))
    # the register's grouping stays where it is right ...
    assert tr.regroup_chains(_two_chain_model(n, crossed=False), {"A": "x", "B": "x"}) == {}
    # ... one copy in the model (no residue placed twice) keeps its chains, and short fragments are not joined anew
    one = mv.subset(m, np.asarray(m.chain) == "A")
    assert tr.regroup_chains(one, {"A": "x"}) == {}
    assert tr.regroup_chains(_two_chain_model(10), {"A": "x", "B": "x"}) == {}
    # chains without an entity (unplaced) are left alone
    assert tr.regroup_chains(m, {}) == {}


def test_place_junction_test():
    # place: fragment a (labels 0-9) goes first (higher score); fragment b continues the sequence after a gap of g labels
    # with its first C-alpha d A from a's last. b joins a's copy when d <= 3.8 g + copy_slack, else it opens a copy;
    # a b sharing <= copy_overlap labels with a's end joins it with those residues left unplaced
    def run(g, d, P, first=None):
        lo = 9 + g if first is None else first
        pa = _line(10, (0, 0, 0))
        pb = _line(10, pa[-1] + [d, 0.0, 0.0])
        regs = [dict(score=50.0, margin=20.0, ent="x", path=np.arange(10)),
                dict(score=40.0, margin=20.0, ent="x", path=np.arange(lo, lo + 10))]
        return tr.place([list(range(10)), list(range(10, 20))], np.vstack([pa, pb]), regs, P)

    P = tr.RegisterParams()
    assert (P.copy_slack, P.copy_overlap) == (3.0, 2)
    g = 40
    _, cop, lab = run(g, 3.8 * g + 2.0, P)                      # within 3.8 g + 3 A: same copy
    assert set(cop[10:]) == {0} and lab[10] == 10 + g
    _, cop, _ = run(g, 3.8 * g + 2.0, tr.RegisterParams(copy_slack=1.0, copy_overlap=0))
    assert set(cop[10:]) == {1}                                 # beyond 3.8 g + 1 A: a copy of its own
    _, cop, _ = run(g, 3.8 * g + 4.0, P)                        # beyond 3.8 g + 3 A
    assert set(cop[10:]) == {1}
    # b's first label repeats a's last (label 9: one residue traced in both, its first C-alpha 0.5 A from a's last)
    ent, cop, lab = run(0, 0.5, P, first=9)
    assert set(cop[11:]) == {0} and lab[10] == 0 and lab[11] == 11 and ent[10] == ""
    _, cop, lab = run(0, 0.5, tr.RegisterParams(copy_overlap=0), first=9)
    assert set(cop[10:]) == {1} and lab[10] == 10
    _, cop, _ = run(0, 0.5, P, first=7)                         # 3 labels shared: more than copy_overlap
    assert set(cop[10:]) == {1}


def _place(frs, P=None):
    # frs: (path, C-alphas) per fragment, placed in this order (scores falling); one entity "x"
    pos = np.vstack([np.asarray(p, float) for _, p in frs])
    ix = np.cumsum([0] + [len(p) for _, p in frs])
    frags = [list(range(ix[k], ix[k + 1])) for k in range(len(frs))]
    regs = [dict(score=100.0 - k, margin=20.0, ent="x", path=np.asarray(pth)) for k, (pth, _) in enumerate(frs)]
    return tr.place(frags, pos, regs, P or tr.RegisterParams()), ix


def test_place_junction_exact_overlap():
    # exactly copy_overlap (2) shared labels: 0-9 and 8-17, the shared residues traced twice, label 10 3.8 A on
    a = _line(10, (0, 0, 0))
    b = np.vstack([a[8:] + [0, 0.5, 0], _line(8, a[-1] + [3.8, 0, 0])])
    (ent, cop, lab), ix = _place([(np.arange(10), a), (np.arange(8, 18), b)])
    assert set(cop[ix[1] + 2:ix[2]]) == {0} and list(lab[ix[1]:ix[1] + 3]) == [0, 0, 11]


def test_place_junction_rejects_distant_shared_labels():
    a = _line(10, (0, 0, 0))
    b = _line(10, a[8] + [-5.7, 3.8, 0.0])
    assert np.linalg.norm(a[9] - b[2]) == pytest.approx(4.25, abs=0.01)
    assert np.linalg.norm(a[8:] - b[:2], axis=1) == pytest.approx([6.85, 6.85], abs=0.01)
    (_, cop, lab), ix = _place([(np.arange(10), a), (np.arange(8, 18), b)])
    assert set(cop[ix[1]:]) == {1} and list(lab[ix[1]:]) == list(range(9, 19))


def test_place_junction_untrimmed_copy_first():
    # two copies to choose from: A holds 0-9, B 0-7; the fragment 8-13 continues B (4.6 A from B's last) without
    # sharing a label, or A after its two shared labels are left out (label 10 4.0 A from A's last): B, all six placed
    x = _line(6, (0, 0, 0))
    bb = _line(8, x[0] - [4.6 + 7 * 3.8, 0, 0])
    aa = _line(10, x[2] + [-9 * 3.8, 4.0, 0])
    (ent, cop, lab), ix = _place([(np.arange(10), aa), (np.arange(8), bb), (np.arange(8, 14), x)])
    assert set(cop[ix[1]:ix[2]]) == {1}
    assert set(cop[ix[2]:]) == {1} and list(lab[ix[2]:]) == list(range(9, 15))


def test_place_junction_skipped_position():
    # a skipped position is not held: 0-7, 9 then 8, 10, 11 shares no label; every C-alpha 3.8 A from its sequence
    # neighbours (7 -> 8 -> 9 -> 10), so it joins the same copy (a monomer stays one chain) with every label placed
    p1 = np.r_[np.arange(8), 9]
    a = np.vstack([_line(8, (0, 0, 0)), [[9 * 3.8, 0, 0]]])
    nxt = [(8 * 3.8, 0, 0), (10 * 3.8, 0, 0), (11 * 3.8, 0, 0)]
    (ent, cop, lab), ix = _place([(p1, a), (np.array([8, 10, 11]), nxt)])
    assert set(cop[ix[1]:]) == {0} and list(lab[ix[1]:]) == [9, 11, 12]
    # ... and not when one of those junctions is too long (label 8 20 A off): a copy of its own, labels kept
    nxt = [(8 * 3.8, 20, 0), (10 * 3.8, 0, 0), (11 * 3.8, 0, 0)]
    (ent, cop, lab), ix = _place([(p1, a), (np.array([8, 10, 11]), nxt)])
    assert set(cop[ix[1]:]) == {1} and list(lab[ix[1]:]) == [9, 11, 12]


def test_place_junction_nearest_trimmed_copy():
    # both copies need labels left out (A holds 0-9: two, B 0-8: one); the nearer junction wins: A at 3.8 A, B at 6.5 A
    x = _line(6, (0, 0, 0))                                         # labels 8-13
    aa = _line(10, x[2] + [-9 * 3.8, 3.8, 0])                       # A's label 9 3.8 A from label 10
    bb = _line(9, x[0] + [-8 * 3.8, -np.sqrt(6.5 ** 2 - 3.8 ** 2), 0])  # B's label 8 6.5 A from label 9
    (ent, cop, lab), ix = _place([(np.arange(10), aa), (np.arange(9), bb), (np.arange(8, 14), x)])
    assert set(cop[ix[1]:ix[2]]) == {1}
    assert set(cop[ix[2] + 2:]) == {0} and list(lab[ix[2]:]) == [0, 0, 11, 12, 13, 14]


def test_place_junction_short_alignment():
    # at least two labels stay after the shared ones are left out (the orientation of a piece comes from its labels):
    # [-, 9, 10] and the reverse [10, 9, -] beside 0-9 keep both labels, in a copy of their own
    a = _line(10, (0, 0, 0))
    s = np.vstack([a[8] + [0, 3, 0], a[9] + [0, 0.5, 0], a[9] + [3.83, 0, 0]])
    (ent, cop, lab), ix = _place([(np.arange(10), a), (np.array([-1, 9, 10]), s)])
    assert set(cop[ix[1] + 1:]) == {1} and list(lab[ix[1]:]) == [0, 10, 11]
    (ent, cop, lab), ix = _place([(np.arange(10), a), (np.array([10, 9, -1]), s[::-1])])
    assert set(cop[ix[1]:ix[1] + 2]) == {1} and list(lab[ix[1]:]) == [11, 10, 0]
    pieces, flipped = tr.split_pieces([list(range(ix[1], ix[2]))], ent, cop, lab)
    assert flipped[0]
    # three labels, one shared: two stay, it joins
    s3 = np.vstack([a[9] + [0, 0.5, 0], a[9] + [3.8, 0, 0], a[9] + [7.6, 0, 0]])
    (ent, cop, lab), ix = _place([(np.arange(10), a), (np.array([9, 10, 11]), s3)])
    assert set(cop[ix[1] + 1:]) == {0} and list(lab[ix[1]:]) == [0, 11, 12]
    # the shared labels must be the fragment's own end: the copy holds 0-7 and 9, the fragment 8-11 shares 9 but not 8
    p1 = np.r_[np.arange(8), 9]
    s2 = np.vstack([a[8] + [0, 0.5, 0], a[9] + [0, 0.5, 0], a[9] + [3.8, 0, 0], a[9] + [7.6, 0, 0]])
    (ent, cop, lab), ix = _place([(p1, np.vstack([a[:8], a[9:]])), (np.arange(8, 12), s2)])
    assert set(cop[ix[1]:]) == {1} and list(lab[ix[1]:]) == [9, 10, 11, 12]


def test_register_params_checked():
    # the copy settings are checked, at construction and when place reads them; a negative slack (stricter) is allowed
    for bad in (dict(copy_slack=float("nan")), dict(copy_slack=float("inf")), dict(copy_overlap=-1),
                dict(copy_overlap=1.5)):
        with pytest.raises(ValueError):
            tr.RegisterParams(**bad)
    P = tr.RegisterParams(copy_slack=-0.1)
    a = _line(10, (0, 0, 0))
    nxt = _line(5, a[-1] + [3.75, 0, 0])                            # 3.75 A > 3.8 x 1 - 0.1
    (ent, cop, lab), ix = _place([(np.arange(10), a), (np.arange(10, 15), nxt)], P)
    assert set(cop[ix[1]:]) == {1}
    P.copy_slack = float("nan")
    with pytest.raises(ValueError):
        _place([(np.arange(10), a), (np.arange(10, 15), nxt)], P)


def _stage2_weights(path, wfile):
    from celeris import structor_stage2 as ss2
    torch.manual_seed(1)
    cfg = dict(d=16, de=8, layers=1, heads=2, dens=True, feat=True, passes=2, nfeat=8, edens=True, ipa=True, pts=2)
    net = ss2._modules()(**cfg)
    ck = torch.load(wfile, weights_only=False)
    ck.update(format=2, stage2=dict(format=1, kind="graph", cfg=cfg, state=net.state_dict(), floor=0.05),
              settings=dict(format=2, builder="stage2", cut=0.0, u=0.75, thr=0.05, halo=8, register={},
                            prune=dict(min_len=3, min_score=0.0), regroup=True))
    torch.save(ck, path)
    return str(path)


def test_stage2_builder(tmp_path, wfile):
    # a random stage-2 network (the shipped one's architecture, small) through the pipeline: it reads the map, keeps
    # (cut 0), moves and links the candidates; the trace and the backbone are built from its moved candidates
    from celeris import structor_stage2 as ss2
    m = _truth()
    vol, o = synth(m)
    c = candidates_of(m, shift=o)
    W = so.load_weights(_stage2_weights(tmp_path / "s2.pt", wfile), "cpu", log=SILENT)
    assert W.stage2 is not None and ss2.needs_map(W.stage2) and W.stage2.floor == 0.05
    r = so.trace_map(vol, APIX, {"P": _seq(m)}, W, "cpu", candidates=c, log=SILENT)
    st = r["stats"]
    assert 0 < st["candidates_used"] <= len(c["ca"]) and st["residues"] + st["residues_pruned"] <= st["candidates_used"]
    assert "residues_regrouped" in st
    # the decode on the network's outputs: deterministic, one successor / predecessor each
    v, sp = sn.prepare(np.asarray(vol, np.float32), (APIX,) * 3, "cpu")
    out = ss2.infer(W.stage2, c, "cpu", vol=v, sp=sp)
    ix = out["order"]
    s1, s2_ = ss2.links(out, ix, 0.75), ss2.links(out, ix, 0.75)
    assert (s1 == s2_).all() and len(set(s1[s1 >= 0])) == int((s1 >= 0).sum())
    assert out["pos"].shape == (len(c["ca"]), 3) and np.allclose(out["aa"].sum(1), 1, atol=1e-5)
    with pytest.raises(ValueError, match="no map"):
        ss2.infer(W.stage2, c, "cpu")


def test_the_detectors_input_map_is_prepared_once(tmp_path, wfile, monkeypatch):
    # a builder that reads the map (stage 2) takes the detector's input map: the map is resampled and normalised once
    # per search, not again for the builder - through trace_map's own detector pass and through the hand test's
    # candidates (the job's route), with the same trace as when the builder prepares the map itself
    m = _truth()
    vol, o = synth(m)
    W = so.load_weights(_stage2_weights(tmp_path / "s2.pt", wfile), "cpu", log=SILENT)
    c = candidates_of(m, shift=o)
    monkeypatch.setattr(sn, "candidates", lambda *a, **k: c)
    calls = []
    real = sn.prepare
    monkeypatch.setattr(sn, "prepare", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    own = so.trace_map(vol, APIX, None, W, "cpu", log=SILENT)
    assert len(calls) == 1
    hc = so.choose_hand(vol, APIX, W, "cpu", log=SILENT)
    assert hc["hand"] != "mirrored" and set(hc["prepared"]) == {"v", "sp"}
    n = len(calls)
    given = so.trace_map(vol, APIX, None, W, "cpu", candidates=hc["candidates"], prepared=hc["prepared"], log=SILENT)
    assert len(calls) == n
    again = so.trace_map(vol, APIX, None, W, "cpu", candidates=hc["candidates"], log=SILENT)    # (prepares it itself)
    assert len(calls) == n + 1
    for r in (given, again):
        assert np.array_equal(r["built"].xyz, own["built"].xyz) and list(r["built"].resname) == list(own["built"].resname)
    W1 = so.load_weights(wfile, "cpu", log=SILENT)              # a builder that reads no map: nothing is kept
    assert so.choose_hand(vol, APIX, W1, "cpu", log=SILENT)["prepared"] is None


def test_identical_components_are_one_entity(tmp_path):
    comps = [dict(name="a", sequence="WCDK", chains="A", copies=1), dict(name="b", sequence="wcd k", chains="B"),
             dict(name="c", sequence="MKV", chains="C")]
    seqs, chains, info = so.sample_sequences(None, comps=comps)
    assert seqs == {"a": "WCDK", "c": "MKV"} and chains["a"] == ["A", "B"]
    assert info[0]["copies"] == 2 and info[0]["merged"] == ["a", "b"]


def test_weight_file_formats(tmp_path, wfile):
    with pytest.raises(ValueError, match="newer"):
        so.load_weights(tiny_weights(tmp_path / "f2.pt", fmt=so.WEIGHTS_FORMAT + 1), "cpu", log=SILENT)
    with pytest.raises(ValueError, match="newer"):
        so.load_weights(tiny_weights(tmp_path / "s2.pt", sfmt=so.SETTINGS_FORMAT + 1), "cpu", log=SILENT)
    W = so.load_weights(tiny_weights(tmp_path / "b.pt", builder="no_such"), "cpu", log=SILENT)
    with pytest.raises(ValueError, match="builder"):
        so.trace_map(None, APIX, None, W, "cpu", candidates=candidates_of(_truth()), log=SILENT)
    # bfloat16 tensors in the file are read as float32
    ck = torch.load(wfile, weights_only=False)
    ck["detector"]["state"] = {k: v.to(torch.bfloat16) if v.ndim > 1 else v for k, v in ck["detector"]["state"].items()}
    torch.save(ck, tmp_path / "bf.pt")
    W = so.load_weights(str(tmp_path / "bf.pt"), "cpu", log=SILENT)
    assert all(p.dtype == torch.float32 for p in W.detector.parameters())


def test_weights_found_and_downloaded(tmp_path, monkeypatch, wfile):
    from pathlib import Path
    from celeris import siteconfig
    monkeypatch.setattr(siteconfig, "_TEST_PATH", str(tmp_path / "none" / "celeris.yaml"))   # (no policy file)
    siteconfig._CACHE.clear()
    monkeypatch.setenv("CELERIS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CELERIS_STRUCTOR_WEIGHTS", raising=False)
    monkeypatch.setitem(so.WEIGHTS, "file", "w-test.pt")
    with pytest.raises(ValueError, match="not installed"):
        so.weights_path(download=False)
    monkeypatch.setenv("CELERIS_STRUCTOR_WEIGHTS", wfile)
    assert so.weights_path(download=False) == wfile
    monkeypatch.delenv("CELERIS_STRUCTOR_WEIGHTS")
    monkeypatch.setenv("CELERIS_STRUCTOR_URL", Path(wfile).resolve().as_uri())
    monkeypatch.setitem(so.WEIGHTS, "bytes", os.path.getsize(wfile) + 1)      # the pinned size is checked too
    with pytest.raises(ValueError, match="bytes"):
        so.weights_path()
    assert os.listdir(so.cache_dir()) == []                                  # (no partial file either)
    monkeypatch.setitem(so.WEIGHTS, "bytes", os.path.getsize(wfile))
    monkeypatch.setitem(so.WEIGHTS, "sha256", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        so.weights_path()
    assert os.listdir(so.cache_dir()) == []
    monkeypatch.setenv("CELERIS_STRUCTOR_URL", (tmp_path / "missing.pt").as_uri())
    with pytest.raises(ValueError, match="could not be downloaded"):
        so.weights_path()
    assert os.listdir(so.cache_dir()) == []
    monkeypatch.setenv("CELERIS_STRUCTOR_URL", Path(wfile).resolve().as_uri())
    monkeypatch.setitem(so.WEIGHTS, "sha256", so._sha256(wfile))
    p = so.weights_path()
    assert p == os.path.join(so.cache_dir(), "w-test.pt") and so._sha256(p) == so._sha256(wfile)


# ------------------------------------------------------------------------------------------------- the map's hand
def _helix_candidates(n=30, mirrored=False, start=(20.0, 20.0, 20.0)):
    """An ideal alpha helix's C-alphas (radius 2.3 A, rise 1.5 A, 100 deg a residue: right-handed) as the detector's
    candidates; mirrored: z mirrored (a left-handed helix, as in a map of the other hand)."""
    k = np.arange(n)
    a = np.radians(100.0 * k)
    ca = np.c_[2.3 * np.cos(a), 2.3 * np.sin(a), 1.5 * k] * (np.array([1, 1, -1]) if mirrored else 1) + start
    t = np.gradient(ca, axis=0)
    return dict(ca=ca, n=ca - 0.5 * t, c=ca + 0.5 * t, nxt=ca, prv=ca, score=np.full(n, 0.9),
                aa_prob=np.full((n, 21), 1 / 21, np.float32), feat=np.zeros((n, 8), np.float16),
                vox=np.zeros((n, 3), np.int16))


def test_pseudo_torsion_sign_is_the_hand():
    c = _helix_candidates()
    t = so.pseudo_torsions(c["ca"])
    assert np.allclose(t, 50.0, atol=0.5)                       # (an alpha helix: +50 deg)
    assert so.hand_votes(c["ca"], [list(range(30))]) == (30, 0)
    assert so.hand_votes(_helix_candidates(mirrored=True)["ca"], [list(range(30))]) == (0, 30)
    k = np.arange(12)                                           # a strand votes for neither hand
    assert so.hand_votes(np.c_[3.3 * k, 1.0 * (k % 2), 0 * k], [list(range(12))]) == (0, 0)


def _hand_map(monkeypatch, left_handed_as_given):
    """A map whose detector pass gives a helix: left-handed as given when left_handed_as_given (a map deposited with the
    other hand), right-handed in its mirror image (voltools.flip_hand: the marker voxel at z 1 moves to z n - 1)."""
    v = np.zeros((16, 16, 16), np.float32)
    v[1, 0, 0] = 1.0

    def detect(vol, *a, **k):
        given = float(np.asarray(vol)[1, 0, 0]) == 1.0
        return _helix_candidates(mirrored=given == left_handed_as_given)
    monkeypatch.setattr(so, "detect", detect)
    return v


def test_hand_from_helices(monkeypatch, wfile):
    W = so.load_weights(wfile, "cpu")
    r = so.choose_hand(_hand_map(monkeypatch, False), 1.0, W, "cpu", log=SILENT)
    assert r["hand"] == "as given" and "mirrored" not in r["evidence"]          # (one search)
    assert r["evidence"]["as given"]["right"] == 30
    r = so.choose_hand(_hand_map(monkeypatch, True), 1.0, W, "cpu", log=SILENT)
    assert r["hand"] == "mirrored" and r["evidence"]["as given"]["left"] == 30
    assert so.hand_votes(r["candidates"]["ca"], [list(range(30))]) == (30, 0)   # (the mirror image's candidates)
    # too few helical residues on either side, the same detector scores: not determined, built as given
    monkeypatch.setattr(so, "detect", lambda vol, *a, **k: _helix_candidates(n=8))
    monkeypatch.setattr(so, "HAND_MIN", 100)
    r = so.choose_hand(np.zeros((8, 8, 8), np.float32), 1.0, W, "cpu", log=SILENT)
    assert r["hand"] == "not determined" and set(r["evidence"]) == {"as given", "mirrored"}


# ------------------------------------------------------------------------------------------------- the job, Exemplar
@pytest.fixture(scope="module")
def session(tmp_path_factory, wfile):
    """An Exemplar session of the fragment (its map job, its edit job), the sample holding the fragment's sequence, and
    the detector's pass replaced by the fragment's candidates (structor_nets.candidates)."""
    from celeris import exemplar
    from celeris import sample as sm
    from celeris.maputil import write_mrc
    from celeris.project import Project
    m = _truth()
    v, o = synth(m)
    d = tmp_path_factory.mktemp("structor")
    write_mrc(str(d / "map.mrc"), v, APIX)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    mv.write_cif(str(d / "frag.cif"), y)
    cwd = os.getcwd()
    os.chdir(d)
    try:
        s = exemplar.start(str(d / "map.mrc"), str(d / "frag.cif"), resolution=RES, place="none", log=SILENT)
    finally:
        os.chdir(cwd)
    p = Project(s["root"])
    smp = sm.read(p)
    smp["components"] = [dict(name="frag", sequence=_seq(m), chains="A", copies=1, kind="protein")]
    sm.save(p, smp)
    mp = pytest.MonkeyPatch()
    mp.setattr(sn, "candidates", lambda *a, **k: candidates_of(y))
    yield dict(p=p, j=p.job(s["jobs"]["edit"]), model=y, w=wfile)
    mp.undo()


def _run(p, job):
    from celeris.scheduler import run_job
    run_job(p, job.id, log=SILENT)
    nj = p.job(job.id)
    assert nj.status == "finished", nj.status
    return nj


def _structor(session, **kw):
    from celeris import jobs
    p, j = session["p"], session["j"]
    sett = dict(weights=session["w"], iters=3, side_chains=False, q_scores=False)
    sett.update(kw)
    return _run(p, jobs.new_job(p, "Structor", {"map": j.params["map"]}, sett))


def test_job_writes_three_stage_models(session):
    from celeris import jobs
    p = session["p"]
    nj = _structor(session)
    S = p.summary_of(nj)
    n = len(_seq(session["model"]))
    assert S["mode"] == "sample sequences" and S["residues_built"] == n and S["sequence_coverage"] == 1.0
    assert S["residues_pruned"] == 2 and S["chains"] == 1 and S["cc_mask"] is not None
    assert any("must be checked" in w for w in S["warnings"]) and S["weights"]["sha256"] == so._sha256(session["w"])
    assert "residues in 1 chains" in jobs.registry()["Structor"].key(S)
    st = json.load(open(nj.find(so.STAGES_FILE), encoding="utf-8"))
    assert st["done"] and [x["key"] for x in st["stages"]] == ["trace", "pruned", "built", "refined"]
    tr_ = mv.read_model(nj.find("structor_trace.cif"))
    assert set(np.char.strip(tr_.name.astype(str))) == {"CA"} and len(tr_) == n
    built, ref = mv.read_model(nj.find("structor_built.cif")), mv.read_model(nj.find("fitted.cif"))
    assert len(built) == len(ref)                                    # (no side chains asked for)
    # the models are in the map's frame: the refined C-alphas on the fragment's
    ca = lambda q: np.asarray(q.xyz)[np.char.strip(q.name.astype(str)) == "CA"]       # noqa: E731
    assert np.sqrt(((ca(ref) - ca(session["model"])) ** 2).sum(1).mean()) < 1.0
    assert nj.find(so.RESIDUES_FILE) and nj.find("model_trace.json") and nj.find("map_fitted_into.mrc")
    assert json.load(open(nj.find(so.LIVE_FILE), encoding="utf-8"))["n"] >= 1          # refinement levels streamed
    assert mv.model_file(nj) == nj.find("fitted.cif")
    # sequence-free
    nf = _structor(session, sequences="none", refine=False, validate=False)
    S = p.summary_of(nf)
    assert S["mode"] == "sequence-free" and S["sequence_coverage"] is None and S["residues_guessed"] == n
    assert any("guesses" in w for w in S["warnings"])


def test_job_stage_files_follow_the_regrouped_chains(session, tmp_path, monkeypatch):
    # the copies are assembled again on the finished model (weight setting regroup): residues change chain after the
    # trace and the built model were written. Every file of the job then names them alike - the stage models, the
    # refined model, structor_residues.csv and finalize's table
    ck = torch.load(session["w"], weights_only=False)
    ck["settings"] = dict(ck["settings"], regroup=True)
    w = str(tmp_path / "regroup.pt")
    torch.save(ck, w)
    n = len(_seq(session["model"]))
    moved = list(range(n - 5, n + 1))
    monkeypatch.setattr(tr, "regroup_chains", lambda m, ce: {("A", k): "B" for k in moved})
    nj = _structor(session, weights=w)
    assert session["p"].summary_of(nj)["chains"] == 2               # (counted on the regrouped trace)

    def chain_of(path):
        q = mv.read_model(path)
        ca = np.char.strip(q.name.astype(str)) == "CA"
        return {int(x): str(c) for x, c in zip(q.resseq[ca], q.chain[ca])}
    want = {k: ("B" if k in moved else "A") for k in range(1, n + 1)}
    for f in ("fitted.cif", "structor_built.cif", "structor_trace.cif"):
        assert chain_of(nj.find(f)) == want, f
    import csv
    with open(nj.find(so.RESIDUES_FILE), encoding="utf-8") as fh:
        assert {int(x["number"]): x["chain"] for x in csv.DictReader(fh)} == want
    r = dict(refined=mv.read_model(nj.find("structor_built.cif")), built=None, trace=None, stats={},
             rows=[dict(chain="A", number=k, entity="frag") for k in range(1, n + 1)],
             finalize_table=[dict(chain="A", num=str(moved[0]), action="renamed"), dict(chain="A", num=1, action="kept")])
    monkeypatch.setattr(tr, "regroup_chains", lambda m, ce: {("A", moved[0]): "C"})
    so.regroup(r)
    assert [x["chain"] for x in r["finalize_table"]] == ["C", "A"]


def test_job_writes_its_live_view(session):
    """The page's stage view (structor_view.py): every stage of the job in view.json with its time, the traced chains, the
    peaks and the numbers, kept after the job ends (the finished page's Build tab reads the same files)."""
    import zlib
    p = session["p"]
    nj = _structor(session)
    d = os.path.join(nj.path, "structor_view")
    v = json.load(open(os.path.join(d, "view.json"), encoding="utf-8"))
    assert not v["running"] and not v["failed"] and v["job"] == nj.name
    assert [s["key"] for s in v["stages"]] == [x[0] for x in so.RUN_STAGES]
    states = {s["key"]: s["state"] for s in v["stages"]}
    assert states["load"] == states["detect"] == states["trace"] == states["backbone"] == states["refine"] == "done"
    assert states["side_chains"] == "not run"                               # (the job ran without side chains)
    assert all(s["seconds"] is not None for s in v["stages"] if s["state"] == "done")
    n = len(_seq(session["model"]))
    assert v["chains"]["residues"] == n and v["chains"]["pruned"] == 1 and v["cloud"]["n"] == v["cloud"]["n_total"] > n
    assert dict(v["facts"]["trace"])["Residues traced"] == f"{n:,}"
    assert "Sequence register" in dict(v["facts"]["trace"]) and dict(v["facts"]["load"])["Mode"] == "sample sequences"
    assert dict(v["facts"]["refine"])["Residues"] == f"{n:,}" and "Bond RMSD" in dict(v["facts"]["refine"])
    for f in ("map.u8z", "cloud.f32z", "chains.f32z"):
        assert zlib.decompress(open(os.path.join(d, f), "rb").read())
    assert p.job(nj.id).status == "finished"


def test_job_symmetry_setting_and_sample(session):
    """symmetry: the setting wins over the sample's; a group the sample's copies or the trace cannot use is refused with
    a warning and the copies are made by the junction test (the single-copy fragment: placed as without a group)."""
    from celeris import jobs
    from celeris import sample as sm
    p, j = session["p"], session["j"]
    n = len(_seq(session["model"]))
    S = p.summary_of(_structor(session, refine=False, validate=False))
    assert S["symmetry"]["group"] == "C1" and S["symmetry"]["source"] == "none"
    assert not any("symmetry" in w for w in S["warnings"])
    S = p.summary_of(_structor(session, symmetry="c2", refine=False, validate=False))
    sy = S["symmetry"]
    assert sy["group"] == "C2" and sy["source"] == "setting" and not sy["used"] and "multiple of 2" in sy["why"]
    assert any(w.startswith("symmetry C2 not used") for w in S["warnings"]) and S["residues_in_sequence"] == n
    old = sm.read(p)
    try:
        smp = dict(old, symmetry="C3")
        smp["components"] = [dict(c, copies=3) for c in old["components"]]
        sm.save(p, smp)
        S = p.summary_of(_structor(session, refine=False, validate=False))
        sy = S["symmetry"]
        assert sy["group"] == "C3" and sy["source"] == "sample" and not sy["used"] and sy["mate_share"] < 0.5
        assert S["residues_in_sequence"] == n
        S = p.summary_of(_structor(session, symmetry="C1", refine=False, validate=False))
        assert S["symmetry"]["group"] == "C1" and S["symmetry"]["source"] == "setting"
    finally:
        sm.save(p, old)
    with pytest.raises(ValueError, match="symmetry"):
        jobs.new_job(p, "Structor", {"map": j.params["map"]}, dict(symmetry="C4h"))


def test_job_built_in_the_mirror_image(session):
    """A build in the map's mirror image (hand mirrored: what auto chooses for left-handed helices) says so, writes the
    mirrored map beside the model, and is a fit in the mirrored map for every model job after it; an editor of another
    job refuses its models."""
    from celeris import modelzone as mz
    from celeris.maputil import read_mrc
    from celeris.voltools import flip_hand, job_maps
    p, j = session["p"], session["j"]
    nj = _structor(session, hand="mirrored", refine=False, validate=False)
    S = p.summary_of(nj)
    assert S["hand"] == "mirrored" and S["hand_flipped"] and any("mirror image" in w for w in S["warnings"])
    v, _ = read_mrc(nj.find("map_fitted_into.mrc"))
    assert np.allclose(v, np.asarray(flip_hand(job_maps(p, j.params["map"])["map"])), atol=1e-5)
    assert mv.mirrored_fit(p, nj) is not None
    from celeris import exemplarjobs as xj
    from celeris import jobs
    eng = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    with pytest.MonkeyPatch.context() as mp:                    # (as if the editor had launched it)
        mp.setattr(xj, "structor_job_of", lambda *a, **k: nj)
        with pytest.raises(ValueError, match="mirror image"):
            xj.load_structor_stages(p, j, eng, launched="x")
    with pytest.raises(ValueError, match="hand"):
        jobs.new_job(p, "Structor", {"map": j.params["map"]}, dict(hand="left"))


def test_model_from_sequence_source_structor(session):
    from celeris import jobs
    p, j = session["p"], session["j"]
    nj = _run(p, jobs.new_job(p, "ModelFromSequence", {"map": j.params["map"]},
                              dict(source="structor", refine=False, validate=False)))
    # (the weight file: the session's, by the environment)
    S = p.summary_of(nj)
    assert S["residues_built"] == len(_seq(session["model"])) and "residues in" in jobs.registry()["ModelFromSequence"].key(S)
    assert nj.find("structor_built.cif")
    with pytest.raises(ValueError, match="source"):
        jobs.new_job(p, "ModelFromSequence", {"map": j.params["map"]}, dict(source="nope"))


def test_python_api(session):
    import celeris as cel
    p, j = session["p"], session["j"]
    prj = cel.open(p.root)
    assert "sequences" in prj.structor.__doc__
    r = prj.structor(map=j.params["map"], weights=session["w"], iters=3, side_chains=False, validate=False,
                     inline=True, log=False)
    assert r.status == "finished" and r.summary["residues_built"] == len(_seq(session["model"]))
    assert r.summary["mode"] == "sample sequences"


@pytest.fixture(autouse=True)
def _weights_env(monkeypatch, wfile):
    monkeypatch.setenv("CELERIS_STRUCTOR_WEIGHTS", wfile)


def test_exemplar_build_into_versions(session):
    from celeris import modelzone as mz
    p, j = session["p"], session["j"]
    eng = mz.open_engine(p, j, device=torch.device("cpu"), log=SILENT)
    n0 = eng.T.n
    opt = mz._handle(p, j, eng, "structor_options", {})
    assert opt["components"][0]["name"] == "frag" and opt["resolution_a"] == pytest.approx(eng.res)
    with pytest.raises(ValueError):                                      # a setting the editor does not pass
        mz._handle(p, j, eng, "launch_job", dict(kind="structor", settings=dict(iters=3)))
    e = mz._handle(p, j, eng, "launch_job", dict(kind="structor", settings=dict(sequences="sample", side_chains=False,
                                                                                 resolution_a=eng.res, gpus="auto")))["launched"]
    nj = p.job(e["id"])
    assert nj.type == "Structor" and nj.params["map"] == j.params["map"] and nj.params["sequences"] == "sample"
    assert e["model"] is None and mz._handle(p, j, eng, "structor_stages", dict(launched=e["job"]))["stages"] == []
    p.update_params(nj, iters=3)                                  # (fast: the weights come from the environment)
    nj = _run(p, nj)
    S = mz._handle(p, j, eng, "structor_stages", dict(launched=e["job"], ghosts=True))
    assert S["status"] == "finished" and [x["key"] for x in S["stages"]] == ["trace", "pruned", "built", "refined"]
    assert all(x["ghost"]["xyz"] for x in S["stages"]) and S["stages"][0]["version"] is None
    out = mz._handle(p, j, eng, "structor_load", dict(launched=e["job"]))
    assert {v["stage"] for v in out["added"]} == {"trace", "pruned", "built", "refined"} and eng.T.n == n0
    assert mz._handle(p, j, eng, "structor_load", dict(launched=e["job"]))["added"] == []           # once
    V = {v["stage"]: v for v in out["versions"] if v.get("stage")}
    g = mz._handle(p, j, eng, "version_ghost", dict(id=V["trace"]["id"]))["ghost"]
    assert len(g["xyz"]) == 3 * V["trace"]["atoms"] and g["pairs"] and V["trace"]["ca_only"]
    with pytest.raises(ValueError, match="C-alphas only"):
        mz._handle(p, j, eng, "restore_version", dict(id=V["trace"]["id"]))
    from celeris.modelrestr import atom_keys
    ca = int(np.flatnonzero(np.char.strip(eng.model.name.astype(str)) == "CA")[3])
    mz._handle(p, j, eng, "pin", dict(atom=ca, on=True))
    key = str(atom_keys(eng.model)[ca])
    r = mz._handle(p, j, eng, "restore_version", dict(id=V["built"]["id"]))          # one undoable edit
    assert eng.T.n == V["built"]["atoms"] and r["restored"]["stage"] == "built"
    assert [str(x) for x in atom_keys(eng.model)[sorted(eng.pins)]] in ([key], [])     # pins follow their atoms
    mz._handle(p, j, eng, "undo", {})
    assert eng.T.n == n0
    # an editor opened on the build itself has its stages as versions from the start
    eng2 = mz.open_engine(p, nj, device=torch.device("cpu"), log=SILENT)
    vs = mz._handle(p, nj, eng2, "versions", {})["versions"]
    assert {v.get("stage") for v in vs} >= {"trace", "built", "refined"}


def test_registered_everywhere():
    from celeris import citations, jobs, mdpage, modelzone, uimeta, wiki
    from celeris.jobinputs_core import HOLDS
    assert "Structor" in jobs.registry() and HOLDS["Structor"] == ("model",)
    assert "Structor" in mv.MODEL_JOBS and "Structor" in mv.FIT_JOBS and "Structor" in modelzone.EDIT_JOBS
    assert uimeta.TYPES["Structor"]["name"] == uimeta.STRUCTOR_NAME and "Structor" in mdpage.GUIDE_FOR
    assert wiki.WIKI_FOR["Structor"] == "structor" and "Structor" in citations.JOB_REFS
    src = open(os.path.join(os.path.dirname(modelzone.__file__), "web", "exjobs.js"), encoding="utf-8").read()
    for op in ("structor_stages", "structor_load", "structor_options"):
        assert f"'{op}'" in src and op in modelzone.JOB_OPS
    assert {"structor_stages", "version_ghost", "structor_options"} <= modelzone.CONCURRENT_READS


def test_the_detector_input_of_a_map_too_large_for_the_gpu_is_resampled_on_the_host(monkeypatch):
    """prepare's Fourier resampling peaks at RESIZE_BYTES per voxel: a 1024 px map asked a 32 GB card for more than it
    has and the job ended in the driver's out-of-memory error. The device is chosen from its free memory, the host
    takes a map the GPU cannot, and a map neither holds is refused with what to do. The values are those of the
    resampling written out in full (as it ran before)."""
    from celeris import engine, gpu
    g = np.random.default_rng(0)
    vol = g.normal(size=(40, 36, 38)).astype(np.float32)
    shape = (33, 30, 31)
    t = torch.from_numpy(vol)
    Fq = torch.fft.fftshift(torch.fft.fftn(t))
    for ax, m in enumerate(shape):
        Fq = sn._resize_axis(Fq, ax, m)
    ref = (torch.fft.ifftn(torch.fft.ifftshift(Fq)).real * (np.prod(shape) / np.prod(vol.shape))).float().numpy()
    assert np.array_equal(sn.fourier_resize(vol, shape), ref)

    need = sn.RESIZE_BYTES * vol.size
    monkeypatch.setattr(gpu, "is_gpu", lambda d: d == "card")
    monkeypatch.setattr(engine, "_host_available", lambda: 10 * need)
    monkeypatch.setattr(engine, "gpu_free", lambda d: need)
    assert sn.resize_device(vol.size, int(np.prod(shape)), "card") == "card"
    monkeypatch.setattr(engine, "gpu_free", lambda d: need - 1)
    assert sn.resize_device(vol.size, int(np.prod(shape)), "card") is None          # the host
    seen = []
    monkeypatch.setattr(sn, "fourier_resize", lambda v, s, dev=None: seen.append(dev) or ref)
    sn.prepare(vol, (0.8, 0.8, 0.8), "card")
    assert seen == [None]
    monkeypatch.setattr(engine, "_host_available", lambda: need - 1)
    with pytest.raises(ValueError, match="crop the map"):
        sn.resize_device(vol.size, int(np.prod(shape)), "card")


def test_stage_rows_count_residues_of_multi_character_chains_apart(tmp_path):
    """structor_stages.json's residue count joined chain and number without a separator: chain A residue 11 and chain
    A1 residue 1 were one residue ("A11")."""
    from types import SimpleNamespace
    m = mv._model([((float(k), 0.0, 0.0), "C", 30.0, 1.0, "CA", "ALA", c, r, False, "")
                   for k, (c, r) in enumerate([("A", "11"), ("A1", "1"), ("A", "12")])])
    job = SimpleNamespace(out=lambda name: str(tmp_path / name), name="job")
    prj = SimpleNamespace(rel=lambda p: os.path.basename(p))
    st = so._Stages(prj, job, (0.0, 0.0, 0.0), 1.0, "test", {}, SILENT)
    st.model(next(iter(so.STAGE_FILES)), m)
    row = st.d["stages"][-1]
    assert row["residues"] == 3 and row["chains"] == 2


def test_an_unknown_sequence_letter_is_said_in_the_residue_table(wfile):
    """A sequence letter with no amino acid (X, U, B, Z) is built as ALA; the residue table said "named by sequence"
    for it, as for a residue that is the sequence's amino acid."""
    m = _truth()
    seq = _seq(m)
    W = so.load_weights(wfile, "cpu", log=SILENT)
    c = candidates_of(m)
    k = len(seq) // 2
    r = so.trace_map(None, APIX, {"P": seq[:k] + "X" + seq[k + 1:]}, W, "cpu", candidates=c, log=SILENT)
    by = [row["named_by"] for row in r["rows"]]
    odd = [row for row in r["rows"] if row["named_by"] != "sequence"]
    assert len(odd) == 1 and odd[0]["residue"] == "ALA" and "X" in odd[0]["named_by"], by


def test_the_detectors_progress_reaches_the_last_tile_when_trailing_tiles_are_not_run(wfile):
    """Tiles.run reported each tile it ran as (k + 1, n); with the trailing tiles outside a mask (or below the skip
    level) the last report was short of n, so the tile count stopped there and the stage view's last forced write of
    the pass's probabilities was never asked for."""
    W = so.load_weights(wfile, "cpu", log=SILENT)
    vol = np.random.default_rng(0).normal(size=(120, 120, 120)).astype(np.float32)
    keep = np.zeros(vol.shape, bool)
    keep[:20, :20, :20] = True                        # only the first tile's central part
    seen = []
    sn.dense(vol, W.detector, W.settings["thr"], "cpu", W.settings["halo"], skip=None, keep=keep,
             on_tile=lambda i, n: seen.append((i, n)))
    assert seen and seen[-1][0] == seen[-1][1] and len({n for _, n in seen}) == 1
    assert len(seen) <= 2                             # (the tile run, then the end of the pass)


def test_the_detect_stage_is_not_restarted_by_the_trace_it_runs(tmp_path, wfile, monkeypatch):
    """The job enters stage "detect" before its hand choice (a start model's fit, no detector pass) and trace_map
    entered it again before its own detector pass: the stage's start was reset, so its recorded seconds (and the stage
    view's) held only the second part."""
    from celeris import progress
    m = _truth()
    W = so.load_weights(wfile, "cpu", log=SILENT)
    c = candidates_of(m)
    monkeypatch.setattr(so, "detect", lambda *a, **k: c)
    progress.begin(str(tmp_path / "progress.json"))
    try:
        progress.stages(so.RUN_STAGES)
        progress.stage("detect")
        t0 = progress._st["t_stage"]
        time.sleep(0.05)
        so.trace_map(np.zeros((8, 8, 8), np.float32), APIX, None, W, "cpu", log=SILENT)
        assert progress.current() != "detect" or progress._st["t_stage"] == t0
        assert "detect" not in progress._st["done"] or progress._st["done"]["detect"] >= 0.05
    finally:
        progress.end()
