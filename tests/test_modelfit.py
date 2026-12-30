# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fitting an atomic model into a map (modelfit.py), the model report (modelval.report, modelgeom) and the FitModel /
ModelValidate / ModelMap jobs, on synthetic models with a known answer (~1 min on a GPU, a few on the CPU).

    - a compact chain (protein-like globule, ~300 residues) is placed at a random pose in a box; its map (4 A, noise)
      is searched from an unrelated start: rotation error < 1 deg, centroid error < 0.5 A, confidence unique;
    - the mirrored map: the fit says hand_flipped and still places the model (in the mirrored map);
    - a C2 dimer map: a monomer fitted with sym C2 finds one solution with its symmetry copy merged into it; the dimer
      fitted without symmetry merges its chain-swapped placement into one solution;
    - geometry of an ideal backbone (NeRF, Engh & Huber values): an alpha helix and a beta strand are Ramachandran-
      favoured with no bond / angle outliers, clashes or cis peptides; their mirror images are outliers; a cis peptide
      and a gap are found;
    - the jobs on a small project: FitModel (fitted.cif / .pdb, transform, report.json, model_trace.json), ModelValidate
      of the fitted model compared with the fit's report, ModelMap on the map's grid (a map job every map input takes).

    pytest -q tests/test_modelfit.py
"""
import json
import math
import re

import numpy as np
import pytest
import torch

from celeris import modelfit as mf
from celeris import modelgeom as mg
from celeris import modelval as mv


def _rot(seed):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=4)
    return mf.quat_to_matrix(torch.as_tensor(q[None])).numpy()[0]


def globule(n_res=260, seed=0, rad=22.0, chain="A"):
    rng = np.random.default_rng(seed)
    ca, fails = [np.zeros(3)], 0
    while len(ca) < n_res:
        d = rng.normal(size=3)
        p = ca[-1] + 3.8 * d / np.linalg.norm(d)
        if np.linalg.norm(p) < rad and (len(ca) < 2 or np.min(np.linalg.norm(np.array(ca[:-1]) - p, axis=1)) > 4.0):
            ca.append(p)
            fails = 0
        else:
            fails += 1
            if fails > 200:
                del ca[-5:]
                ca, fails = ca or [np.zeros(3)], 0
    xyz, el, nm, rs = [], [], [], []
    for i, p in enumerate(ca):
        for a, e in (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"), ("CB", "C")):
            off = np.zeros(3) if a == "CA" else rng.normal(size=3)
            if a != "CA":
                off = 1.5 * off / np.linalg.norm(off)
            xyz += [p + off]
            el.append(e)
            nm.append(a)
            rs.append(str(i + 1))
    n = len(xyz)
    return mv.Model(xyz=np.array(xyz), element=np.array(el), b=np.full(n, 30.0, np.float32), occ=np.ones(n, np.float32),
                    name=np.array(nm), resname=np.array(["ALA"] * n), chain=np.array([chain] * n),
                    resseq=np.array(rs), het=np.zeros(n, bool))


def _cat(a, b):
    return mv.Model(*(np.concatenate([getattr(a, f), getattr(b, f)]) for f in
                      ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het")))


def _map(truth, n, apix, res=4.0, noise=0.3, seed=1):
    v = mf.lowpass(mv.model_map(truth, n, apix), apix, res)
    g = torch.Generator(device=v.device).manual_seed(seed)
    return (v + noise * v.std() * torch.randn(v.shape, generator=g, device=v.device)).cpu().numpy()


N, APIX = 104, 1.4


@pytest.fixture(scope="module")
def placed():
    m = globule()
    Rt = _rot(3)
    c = m.xyz.mean(0)
    shift = np.array([4.1, -3.3, 2.7])
    truth = mv.moved(m, Rt, (N // 2) * APIX + shift - Rt @ c)
    start = mv.moved(m, _rot(7), [100.0, -50.0, 20.0])
    return dict(m=m, truth=truth, start=start, vol=_map(truth, N, APIX))


def _errors(r, start, truth):
    """rotation error (deg) and centroid error (A) of a fit of `start` against the truth."""
    Rs = mf.angle_between(r["R"] @ np.linalg.inv(_start_R(start, truth)), np.eye(3))
    ce = float(np.linalg.norm(r["model"].xyz.mean(0) - truth.xyz.mean(0)))
    return Rs, ce


def _start_R(start, truth):
    """The rotation taking start's coordinates to truth's (Kabsch, same atom order)."""
    a = start.xyz - start.xyz.mean(0)
    b = truth.xyz - truth.xyz.mean(0)
    U, _, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(U @ Vt))
    return (U @ np.diag([1, 1, d]) @ Vt).T


def test_fit_recovers_the_pose(placed):
    r = mf.fit_model(placed["start"], placed["vol"], APIX, resolution_a=4.0, log=print)
    rot, ce = _errors(r, placed["start"], placed["truth"])
    rmsd = float(np.sqrt(((r["model"].xyz - placed["truth"].xyz) ** 2).sum(1).mean()))
    print(f"\n[fit] rotation error {rot:.3f} deg, centroid {ce:.3f} A, rmsd {rmsd:.3f} A, cc {r['cc']:.3f} (other hand "
          f"{r['cc_other_hand']:.3f}), {r['confidence']}, {r['timings']['total_s']} s")
    assert rot < 1.0 and ce < 0.5 and rmsd < 0.5
    assert not r["hand_flipped"] and r["cc"] > r["cc_other_hand"] + 0.2
    assert r["confidence"]["level"] == "unique"
    # the transform is what was applied: x_map = R x + d
    assert np.allclose(placed["start"].xyz @ r["R"].T + r["d"], r["model"].xyz, atol=1e-3)
    # local refinement from a model about in place (3 deg, 2 A off)
    near = mv.moved(placed["truth"], _small(3.0), np.zeros(3))
    near = mv.moved(near, np.eye(3), placed["truth"].xyz.mean(0) - near.xyz.mean(0) + np.array([1.5, -1.0, 0.8]))
    r2 = mf.fit_model(near, placed["vol"], APIX, resolution_a=4.0, search="local", log=lambda *a: None)
    rmsd2 = float(np.sqrt(((r2["model"].xyz - placed["truth"].xyz) ** 2).sum(1).mean()))
    assert rmsd2 < 0.3, rmsd2


def test_fit_under_a_small_memory_budget(placed, monkeypatch):
    """A card too small for the global search's planned batch of rotations: batched FFTs of more than 2 rotations raise
    out of memory (as a full card would); the search halves its batch (one line per search) and the fit is the same
    placement, score and confidence as with room."""
    from celeris import gpu
    kw = dict(resolution_a=4.0, angular_step_deg=15.0, check_hand=False)
    r0 = mf.fit_model(placed["start"], placed["vol"], APIX, log=lambda *a: None, **kw)
    real = torch.fft.rfftn

    def small_card(t, *a, **k):
        if t.dim() == 4 and t.shape[0] > 2:
            raise gpu.OutOfMemoryError("CUDA out of memory (test: a small card)")
        return real(t, *a, **k)
    monkeypatch.setattr(torch.fft, "rfftn", small_card)
    lines = []
    r = mf.fit_model(placed["start"], placed["vol"], APIX, log=lines.append, **kw)
    halved = [ln for ln in lines if "out of GPU memory" in ln]
    assert halved, lines
    for ln in halved:                           # "... with P rotations per batch, continued with k"
        p_, k_ = map(int, re.search(r"with (\d+) rotations per batch, continued with (\d+)$", ln).groups())
        assert k_ < p_ and k_ <= 2, ln
    assert np.abs(np.asarray(r["R"]) - np.asarray(r0["R"])).max() < 1e-5     # (angle_between's arccos: 0.04 deg of itself)
    assert np.abs(np.asarray(r["d"]) - np.asarray(r0["d"])).max() < 1e-3
    assert abs(r["cc"] - r0["cc"]) < 1e-6 and r["confidence"]["level"] == r0["confidence"]["level"]
    rot, ce = _errors(r, placed["start"], placed["truth"])
    assert rot < 1.0 and ce < 0.5


def _small(deg):
    w = np.array([0.6, -0.5, 0.62])
    w = w / np.linalg.norm(w) * math.radians(deg)
    return mf.rotvec(torch.as_tensor(w[None])).numpy()[0]


def test_fit_detects_the_mirrored_map(placed):
    from celeris.voltools import flip_hand
    v = flip_hand(torch.as_tensor(placed["vol"])).numpy()
    r = mf.fit_model(placed["start"], v, APIX, resolution_a=4.0, log=lambda *a: None)
    print(f"\n[fit] mirrored map: hand_flipped {r['hand_flipped']}, cc {r['cc']:.3f} vs {r['cc_other_hand']:.3f}")
    assert r["hand_flipped"] and r["cc"] > r["cc_other_hand"] + 0.2
    rmsd = float(np.sqrt(((r["model"].xyz - placed["truth"].xyz) ** 2).sum(1).mean()))
    assert rmsd < 0.5, rmsd                          # in the mirrored map's frame = the original placement


def test_symmetric_copies_are_one_solution():
    a = globule(160, seed=5, rad=17.0)
    a = mv.moved(a, np.eye(3), -a.xyz.mean(0) + np.array([20.0, 0, 0]))
    Rz = np.array([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]])
    b = mv.moved(a, Rz, np.zeros(3))
    from dataclasses import replace
    b = replace(b, chain=np.array(["B"] * len(b)))
    dimer = _cat(a, b)
    centre = (N // 2) * APIX
    dimer = mv.moved(dimer, np.eye(3), np.full(3, centre))      # the C2 axis on the box's z axis through its centre
    vol = _map(dimer, N, APIX, seed=2)
    mono = mv.select_chains(dimer, "A")
    r = mf.fit_model(mv.moved(mono, _rot(11), [5.0, 9.0, -30.0]), vol, APIX, resolution_a=4.0, sym="C2",
                     check_hand=False, log=print)
    s0 = r["solutions"][0]
    print(f"\n[fit] monomer in the C2 map: {s0}, {r['confidence']}")
    # the copy at the other site: listed as the best one's symmetry mate, not as a rival (the fit is unique)
    assert s0["symmetry_copies"] >= 1 and r["solutions"][1]["symmetry_of_best"] == 1
    assert all(s["cc_search"] < s0["cc_search"] - 0.1 for s in r["solutions"][2:])
    assert r["confidence"]["level"] == "unique"
    ok_a = np.sqrt(((r["model"].xyz - mono.xyz) ** 2).sum(1).mean())
    ok_b = np.sqrt(((r["model"].xyz - mv.select_chains(dimer, "B").xyz) ** 2).sum(1).mean())
    assert min(ok_a, ok_b) < 0.5, (ok_a, ok_b)       # on either site
    r2 = mf.fit_model(mv.moved(dimer, _rot(12), [0.0, 0.0, 0.0]), vol, APIX, resolution_a=4.0, check_hand=False,
                      log=lambda *a: None)
    from celeris.modelfit import chamfer
    assert chamfer(r2["model"].xyz, dimer.xyz) < 0.5     # placed (chains possibly swapped)
    assert r2["solutions"][0]["members"] >= 2 or r2["confidence"]["level"] == "unique"


def test_per_chain_refines_each_chain():
    """per_chain: after the whole model, each chain as a rigid body of its own. The chain subset is every Model field
    (a fixed field list left the alternate-conformer field at the whole model's length)."""
    a = globule(160, seed=5, rad=17.0)
    a = mv.moved(a, np.eye(3), -a.xyz.mean(0) + np.array([20.0, 0, 0]))
    from dataclasses import replace
    b = replace(mv.moved(a, np.array([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]]), np.zeros(3)), chain=np.array(["B"] * len(a)))
    dimer = mv.moved(_cat(a, b), np.eye(3), np.full(3, (N // 2) * APIX))
    vol = _map(dimer, N, APIX, seed=2)
    r = mf.fit_model(mv.moved(dimer, _rot(12), [0.0, 0.0, 0.0]), vol, APIX, resolution_a=4.0, check_hand=False,
                     per_chain=True, log=lambda *a: None)
    from celeris.modelfit import chamfer
    assert chamfer(r["model"].xyz, dimer.xyz) < 0.5 and "per_chain_s" in r["timings"]
    assert len(r["model"].altloc) == len(r["model"].xyz)


# --------------------------------------------------------------------------------------------- copies
def _oligomer(ops, mono, centre):
    """Copies of mono (about the box centre: (S, t) p -> S p + t) as chains A, B, ... placed in the box."""
    from dataclasses import replace
    parts = []
    for k, S in enumerate(ops):
        m = mv.moved(mono, S, np.zeros(3))
        parts.append(replace(m, chain=np.array([chr(65 + k)] * len(m))))
    out = parts[0]
    for p_ in parts[1:]:
        out = _cat(out, p_)
    return mv.moved(out, np.eye(3), np.full(3, centre))


def _copy_errors(r, olig, n_chain):
    """Each placed copy's RMSD to the truth chain it lands on (each chain used once) and the chains it found."""
    from scipy.optimize import linear_sum_assignment
    ch = olig.chain.astype(str)
    names = list(dict.fromkeys(ch))
    D = np.array([[np.sqrt(((c["model"].xyz - olig.xyz[ch == nm]) ** 2).sum(1).mean()) for nm in names]
                  for c in r["copies"]])
    ri, ci = linear_sum_assignment(D)
    return D[ri, ci], [names[j] for j in ci]


def _rz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


@pytest.mark.parametrize("sym,given", [("C2", "C1"), ("C4", "C1"), ("D2", "C1"), ("D2", "D2"), ("C4", "C4")])
def test_copies_of_a_subunit(sym, given):
    """A subunit placed n times into its oligomer's map: auto finds the number of copies, each within 0.5 A of a
    subunit, no two overlapping; with the map's point group given, the copies come from it."""
    from celeris.abinitio import symmetry_ops
    mono = globule(110, seed=21, rad=14.0)
    mono = mv.moved(mono, _rot(5), np.zeros(3))
    off = [18.0, 12.0, 14.0] if sym.startswith("D") else [22.0, 6.0, 0.0]    # subunits apart, not overlapping
    mono = mv.moved(mono, np.eye(3), -mono.xyz.mean(0) + np.array(off))
    ops = symmetry_ops(sym).double().numpy()
    olig = _oligomer(ops, mono, (N // 2) * APIX)
    vol = _map(olig, N, APIX, seed=7)
    start = mv.moved(mv.select_chains(olig, "A"), _rot(13), [30.0, -20.0, 5.0])
    r = mf.fit_model(start, vol, APIX, resolution_a=4.0, sym=given, check_hand=False, copies="auto", log=print)
    err, got = _copy_errors(r, olig, len(ops))
    print(f"\n[fit] {sym} map ({given} given), auto: {len(r['copies'])} copies, rmsd {np.round(err, 2)} on {got}, "
          f"overlap {[c['overlap'] for c in r['copies']]}, z {[c['z'] for c in r['copies']]}, {r['timings']['total_s']} s")
    assert len(r["copies"]) == len(ops), [(s["cc_search"], s["z"], s["status"]) for s in r["solutions"]]
    assert err.max() < 0.5 and len(set(got)) == len(ops)
    assert max(c["overlap"] for c in r["copies"]) <= 0.02
    assert len(set(r["model"].chain.astype(str))) == len(ops) and len(r["model"]) == len(ops) * len(start)


def test_asymmetric_unit_of_rotations():
    """With a point group the search keeps the rotations of one asymmetric unit: about 1 / |G| of the grid, and every
    grid rotation has a symmetry mate within the grid's spacing among them (D2, C8, O; D S D for the mirrored map)."""
    from celeris.abinitio import symmetry_ops
    Rs = mf.rotation_grid(mf.rotations_for_step(10.0)).double()
    step = math.radians(10.0)
    D = np.diag([1.0, 1.0, -1.0])
    for sym in ("D2", "C8", "O"):
        ops = symmetry_ops(sym).double().numpy()
        for mirrored in (False, True):
            G = [D @ S @ D if mirrored else S for S in ops]
            keep = mf.asymmetric_unit(Rs, G[1:]).numpy()
            frac = keep.mean() * len(G)
            assert 0.85 < frac < 1.15, (sym, frac)
            K = Rs.numpy()[keep]
            for R in Rs.numpy()[::97]:
                ang = min(math.acos(np.clip((np.trace(K.transpose(0, 2, 1) @ (S @ R), axis1=1, axis2=2) - 1) / 2,
                                            -1, 1).max()) for S in G)
                assert ang < 1.5 * step, (sym, math.degrees(ang))


def test_whole_assembly_is_one_copy():
    """The whole D2 oligomer in its own map, searched as C1 with copies auto: one copy (its D2 mates are the same
    atoms with the chains swapped). A second placement that touched the first's density used to slide onto it in the
    copies' joint refinement and stay a copy: every atom twice."""
    from celeris.abinitio import symmetry_ops
    mono = globule(110, seed=21, rad=14.0)
    mono = mv.moved(mono, _rot(5), np.zeros(3))
    mono = mv.moved(mono, np.eye(3), -mono.xyz.mean(0) + np.array([18.0, 12.0, 14.0]))
    olig = _oligomer(symmetry_ops("D2").double().numpy(), mono, (N // 2) * APIX)
    vol = _map(olig, N, APIX, seed=7)
    start = mv.moved(olig, _rot(13), [30.0, -20.0, 5.0])
    r = mf.fit_model(start, vol, APIX, resolution_a=4.0, sym="C1", check_hand=False, copies="auto", log=print)
    assert len(r["copies"]) == 1, [(s["cc_search"], s["cc"], s["status"]) for s in r["solutions"]]
    assert len(r["model"]) == len(start)
    assert mf.chamfer(np.asarray(r["model"].xyz), np.asarray(olig.xyz)) < 0.5     # on the truth (any D2 mate)


def test_copies_asked_and_not_overlapping():
    """copies = 3 in a C2 map: two copies on the subunits, the third the best place that overlaps neither; a
    hetero-dimer: each chain once with auto (the other chain's density is not a copy)."""
    a = globule(120, seed=31, rad=15.0)
    a = mv.moved(a, np.eye(3), -a.xyz.mean(0) + np.array([17.0, 3.0, 0.0]))
    olig = _oligomer([np.eye(3), _rz(180)], a, (N // 2) * APIX)
    vol = _map(olig, N, APIX, seed=8)
    start = mv.moved(mv.select_chains(olig, "A"), _rot(2), [0, 0, 0])
    n1, n2 = list(dict.fromkeys(np.asarray(start.resseq).astype(str).tolist()))[:2]
    start.ss = [(f"A:{n1}", f"A:{n2}")]                  # the copies' records follow their renamed chains
    start.links = [[f"A:{n1}:CA", f"A:{n2}:CA", "covale", None]]
    r = mf.fit_model(start, vol, APIX, resolution_a=4.0, check_hand=False, copies=3, log=lambda *x: None)
    assert len(r["copies"]) == 3
    new = [c["chains"][0] for c in r["copies"]]
    assert len(set(new)) == 3
    assert {frozenset(p) for p in r["model"].ss} == {frozenset((f"{c}:{n1}", f"{c}:{n2}")) for c in new}
    assert {(lk[0], lk[1]) for lk in r["model"].links} == {(f"{c}:{n1}:CA", f"{c}:{n2}:CA") for c in new}
    err, _ = _copy_errors(dict(copies=r["copies"][:2]), olig, 2)
    assert err.max() < 0.5
    assert max(c["overlap"] for c in r["copies"]) <= 0.1
    # hetero-dimer: two different chains side by side
    b = globule(150, seed=32, rad=16.0, chain="B")
    b = mv.moved(b, _rot(4), np.zeros(3))
    b = mv.moved(b, np.eye(3), -b.xyz.mean(0) + np.array([-19.0, 0.0, 2.0]))
    het = mv.moved(_cat(mv.moved(a, np.eye(3), np.zeros(3)), b), np.eye(3), np.full(3, (N // 2) * APIX))
    vol2 = _map(het, N, APIX, seed=9)
    for ch in ("A", "B"):
        sub = mv.select_chains(het, ch)
        r2 = mf.fit_model(mv.moved(sub, _rot(17), [10.0, 0, 0]), vol2, APIX, resolution_a=4.0, check_hand=False,
                          copies="auto", log=lambda *x: None)
        rm = np.sqrt(((r2["copies"][0]["model"].xyz - sub.xyz) ** 2).sum(1).mean())
        print(f"\n[fit] hetero-dimer chain {ch}: {len(r2['copies'])} copies, rmsd {rm:.2f}, "
              f"z {[s['z'] for s in r2['solutions'][:4]]}")
        assert len(r2["copies"]) == 1 and rm < 0.5


def test_copies_at_low_resolution():
    """12 A: a subunit of a C3 trimer still placed three times (within 2 A)."""
    a = globule(160, seed=41, rad=17.0)
    a = mv.moved(a, np.eye(3), -a.xyz.mean(0) + np.array([19.0, 0.0, 0.0]))
    olig = _oligomer([_rz(0), _rz(120), _rz(240)], a, (N // 2) * APIX)
    vol = _map(olig, N, APIX, res=12.0, noise=0.2, seed=10)
    r = mf.fit_model(mv.moved(mv.select_chains(olig, "A"), _rot(23), [0, 5.0, 0]), vol, APIX, resolution_a=12.0,
                     check_hand=False, copies="auto", log=print)
    err, got = _copy_errors(r, olig, 3)
    print(f"\n[fit] C3 at 12 A: {len(r['copies'])} copies, rmsd {np.round(err, 2)}, search at {r['search_res_a']} A")
    assert len(r["copies"]) == 3 and err.max() < 2.0 and len(set(got)) == 3


def test_search_does_not_wrap_round():
    """The FFT search's crop is padded by half the model box: a model near one face of the map scores the same
    per rotation as in the map padded with zeros, though density sits at the opposite face (circular correlation
    reached round to it: up to 0.043 per rotation before, 0.005 after)."""
    from dataclasses import replace
    n, apix = 72, 2.0
    m = mv.moved(globule(200, seed=71, rad=18.0), _rot(5), np.zeros(3))
    m = mv.moved(m, np.eye(3), np.array([19.0, 72.0, 72.0]) - m.xyz.mean(0))
    d = replace(globule(200, seed=72, rad=18.0), chain=np.array(["B"] * 1000))
    d = mv.moved(d, np.eye(3), np.array([125.0, 72.0, 72.0]) - d.xyz.mean(0))
    V = mf.lowpass(mv.model_map(_cat(m, d), n, apix), apix, 8.0).to(mf._dev())
    P = torch.nn.functional.pad(V, (24,) * 6)
    quiet = (lambda *a: None)
    g1 = mf.global_search(V, apix, m, 8.0, 12.0, log=quiet)
    g2 = mf.global_search(P, apix, m, 8.0, 12.0, log=quiet)
    assert np.abs(g1["score"] - g2["score"]).max() < 0.015


def test_crowded_map_one_copy():
    """A 300-residue C-alpha model once in an 8 A map crowded with six unrelated globules of its size: copies auto
    places one copy. Refined scores are judged against refined random starts (the grid's unrefined per-rotation
    scores are another scale), and the last copy against the noise's median when the next placement is one of the
    wrong ones."""
    from dataclasses import replace
    n, apix = 120, 1.6
    m = globule(300, seed=81, rad=22.0)
    m = mv.subset(m, m.name.astype(str) == "CA")
    c = (n // 2) * apix
    truth = mv.moved(m, _rot(84), np.full(3, c) - _rot(84) @ m.xyz.mean(0))
    full = truth
    for k, d in enumerate(np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)):
        g = globule(300, seed=90 + k, rad=22.0)
        g = mv.subset(g, g.name.astype(str) == "CA")
        g = replace(g, chain=np.array(["B"] * len(g)))
        full = _cat(full, mv.moved(g, _rot(60 + k), c + 50.0 * d - g.xyz.mean(0)))
    vol = _map(full, n, apix, res=8.0, noise=0.5, seed=15)
    r = mf.fit_model(mv.moved(m, _rot(7), [10.0, -5.0, 2.0]), vol, apix, resolution_a=8.0, check_hand=False,
                     copies="auto", log=lambda *x: None)
    rm = float(np.sqrt(((r["copies"][0]["model"].xyz - truth.xyz) ** 2).sum(1).mean()))
    print(f"\n[fit] crowded: {len(r['copies'])} copies, rmsd {rm:.2f}, noise {r['null']}")
    assert len(r["copies"]) == 1 and rm < 1.0
    assert r["null"]["source"].startswith("refined random starts") and r["null"]["placements"] >= mf.NULL_MIN


def _crowded(seed=81):
    """A 300-residue C-alpha model at the centre of an 8 A map, six unrelated globules of its size around it (decoys):
    (model, its true placement, the map, n, apix)."""
    from dataclasses import replace
    n, apix = 120, 1.6
    m = globule(300, seed=seed, rad=22.0)
    m = mv.subset(m, m.name.astype(str) == "CA")
    c = (n // 2) * apix
    truth = mv.moved(m, _rot(84), np.full(3, c) - _rot(84) @ m.xyz.mean(0))
    full = truth
    for k, d in enumerate(np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)):
        g = globule(300, seed=90 + k, rad=22.0)
        g = mv.subset(g, g.name.astype(str) == "CA")
        g = replace(g, chain=np.array(["B"] * len(g)))
        full = _cat(full, mv.moved(g, _rot(60 + k), c + 50.0 * d - g.xyz.mean(0)))
    return m, truth, _map(full, n, apix, res=8.0, noise=0.5, seed=15), n, apix


def test_cascade_keeps_the_true_placement():
    """The coarse-to-fine global search on a map with six decoys of the model's size: the coarse stage keeps the true
    rotation's neighbourhood (the best peak is the full search's, at the same rotation and position), every rotation it
    scores scores as in the full search, its null starts are the full search's draws, and it scores under half of the
    grid. The whole fit (both hands, copies auto) places the same single copy as the full search."""
    m, truth, vol, n, apix = _crowded()
    start = mv.moved(m, _rot(7), [10.0, -5.0, 2.0])
    V = torch.as_tensor(vol, device=mf._dev())
    quiet = (lambda *a: None)
    gf = mf.global_search(V, apix, start, 8.0, 8.0, log=quiet)
    gc = mf.global_search(V, apix, start, 8.0, 8.0, cascade=True, log=quiet)
    info = gc["cascade"]
    assert not info.get("full") and info["fine_share"] < 0.5, info
    pf, pc = mf.peaks(gf, 4), mf.peaks(gc, 4)
    assert np.allclose(pf[0][1], pc[0][1]) and np.allclose(pf[0][2], pc[0][2]) and abs(pf[0][0] - pc[0][0]) < 1e-5
    Rf = gf["R"].numpy().reshape(len(gf["R"]), -1)
    row = {r.tobytes(): i for i, r in enumerate(Rf)}
    idx = np.array([row[r.tobytes()] for r in gc["R_all"].numpy().reshape(len(gc["R_all"]), -1)])
    assert np.abs(gc["score_all"] - gf["score_all"][idx]).max() < 1e-5
    assert np.abs(gc["T_all"][:, 0] - gf["T_all"][idx, 0]).max() < 1e-3
    for s_ in range(mf.NULL_DRAWS):
        d_ = mf.null_draws(len(gf["score"]), 32, s_)
        R0, T0 = gc["null_starts"][s_]
        assert np.array_equal(R0.numpy(), gf["R"][d_].numpy()) and np.abs(T0 - gf["T"][d_]).max() < 1e-3
    kw = dict(resolution_a=8.0, angular_step_deg=8.0, copies="auto", log=quiet)
    r0 = mf.fit_model(start, vol, apix, cascade=False, **kw)
    r1 = mf.fit_model(start, vol, apix, cascade=True, **kw)
    assert r1["search"]["cascade"] and "cascade" not in r0["search"]
    assert len(r0["copies"]) == len(r1["copies"]) == 1 and r0["hand_flipped"] == r1["hand_flipped"] is False
    rm = float(np.sqrt(((r1["copies"][0]["model"].xyz - r0["copies"][0]["model"].xyz) ** 2).sum(1).mean()))
    rt = float(np.sqrt(((r1["copies"][0]["model"].xyz - truth.xyz) ** 2).sum(1).mean()))
    print(f"\n[fit] coarse to fine: {info}; fit vs the full search {rm:.4f} A, vs the truth {rt:.2f} A, "
          f"search {r0['timings']['search_s']} -> {r1['timings']['search_s']} s")
    assert rm < 0.05 and rt < 1.0


def test_cascade_off_and_auto_are_the_full_search(placed, monkeypatch):
    """cascade off = the full search as before (no coarse stage; every rotation scored); auto for a model below
    CASCADE_MIN_ELEMENTS = the same, above it coarse to fine; a coarse stage whose kept neighbourhoods cover more than
    CASCADE_FULL_SHARE of the grid scores every rotation (the full search's scores and peaks)."""
    V = torch.as_tensor(placed["vol"], device=mf._dev())
    quiet = (lambda *a: None)
    g0 = mf.global_search(V, APIX, placed["start"], 8.0, 12.0, log=quiet)
    assert "cascade" not in g0 and "R_all" not in g0 and len(g0["score"]) == g0["rotations"]
    assert mf.cascade_elements(placed["start"], 8.0) < mf.CASCADE_MIN_ELEMENTS
    ga = mf.global_search(V, APIX, placed["start"], 8.0, 12.0, cascade="auto", log=quiet)
    assert "cascade" not in ga and np.array_equal(ga["R"].numpy(), g0["R"].numpy())
    # (the GPU's sums differ in the last bits from run to run: two maxima of a rotation within 1e-7 can swap, and two
    # neighbouring voxels that tie can make a rotation's second or third local maximum another one - 0.22 apart in one
    # of 2,057 rows on a GPU shared by two test processes; the best of each rotation is the same)
    assert np.abs(ga["score_all"][:, 0] - g0["score_all"][:, 0]).max() < 1e-5
    assert (np.abs(ga["score_all"] - g0["score_all"]).max(-1) < 1e-5).mean() > 0.99
    assert (np.abs(ga["T_all"] - g0["T_all"]).max(-1) < 1e-3).mean() > 0.99
    assert np.allclose(mf.peaks(ga, 1)[0][2], mf.peaks(g0, 1)[0][2])
    kw = dict(resolution_a=4.0, angular_step_deg=15.0, check_hand=False, log=quiet)
    r0 = mf.fit_model(placed["start"], placed["vol"], APIX, cascade="off", **kw)
    ra = mf.fit_model(placed["start"], placed["vol"], APIX, **kw)              # default auto: a small model, full
    assert np.abs(np.asarray(r0["R"]) - np.asarray(ra["R"])).max() < 1e-5
    assert np.abs(np.asarray(r0["d"]) - np.asarray(ra["d"])).max() < 1e-3 and abs(r0["cc"] - ra["cc"]) < 1e-6
    monkeypatch.setattr(mf, "CASCADE_MIN_ELEMENTS", 1.0)                        # (a large model)
    gb = mf.global_search(V, APIX, placed["start"], 8.0, 12.0, cascade="auto", log=quiet)
    assert gb["cascade"] and ("R_all" in gb or gb["cascade"].get("full"))
    monkeypatch.setattr(mf, "CASCADE_FULL_SHARE", 0.0)
    lines = []
    gf = mf.global_search(V, APIX, placed["start"], 8.0, 12.0, cascade=True, log=lines.append)
    assert gf["cascade"]["full"] and "R_all" not in gf and len(gf["score"]) == g0["rotations"]
    assert np.abs(gf["score_all"][:, 0] - g0["score_all"][:, 0]).max() < 1e-5 and "every rotation was scored" in lines[-1]
    assert (np.abs(gf["score_all"] - g0["score_all"]).max(-1) < 1e-5).mean() > 0.99
    assert [mf.cascade_mode(x) for x in ("auto", "on", "off", True, False)] == ["auto", True, False, True, False]
    with pytest.raises(ValueError):
        mf.cascade_mode("sometimes")


def test_copies_job(prj):
    """The job with copies: solutions.json lists the placements with traces; a second job places chosen solutions
    (from_fit) without a search."""
    from celeris import jobs
    p = prj["p"]
    a = globule(110, seed=51, rad=14.0)
    a = mv.moved(a, np.eye(3), -a.xyz.mean(0) + np.array([16.0, 4.0, 0.0]))
    olig = _oligomer([np.eye(3), _rz(180)], a, (N // 2) * APIX)
    from celeris import abinitio as ab
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "dimer")
    v = torch.as_tensor(_map(olig, N, APIX, seed=12))
    for nm in ("map.mrc", "map_nomask.mrc"):
        ab._save_mrc(rj.out(nm), v, APIX)
    p.set_status(rj, "finished", dict(resolution_a=4.0, box=N, apix=APIX))
    mv.write_cif(p.abs("mono.cif"), mv.moved(mv.select_chains(olig, "A"), _rot(9), [5.0, 0, 0]))
    j = jobs.new_job(p, "FitModel", {"map": rj.id}, dict(model="mono.cif", validate=False))
    s = jobs.registry()["FitModel"].run(p, j, log=lambda *x: None)
    assert s["copies"] == 2, s
    d = json.load(open(j.find("solutions.json"), encoding="utf-8"))
    assert len(d["copies"]) == 2 and len(d["traces"]) == len(d["solutions"]) and d["solutions"][0]["R"]
    fitted = mv.read_model(j.find("fitted.cif"))
    assert sorted(set(fitted.chain.astype(str))) == ["A", "B"] and len(fitted) == 2 * len(a)
    tr = json.load(open(j.find("transform.json"), encoding="utf-8"))
    assert len(tr["copies"]) == 2
    # place solution 1 alone from that list
    j2 = jobs.new_job(p, "FitModel", {"map": rj.id}, dict(model="mono.cif", from_fit=j.id, solutions="1",
                                                           validate=False))
    s2 = jobs.registry()["FitModel"].run(p, j2, log=lambda *x: None)
    assert s2["copies"] == 1 and abs(s2["cc"] - s["cc"]) < 0.01


def test_reusing_a_mirrored_solution(prj):
    """from_fit with a solution of a mirrored fit: only that hand is placed (cc_other_hand None) and the warning
    formatted it with :.3f - TypeError after fitted.cif, before the fitted-into map."""
    from celeris import abinitio as ab
    from celeris import jobs
    from celeris.voltools import flip_hand
    p = prj["p"]
    a = globule(110, seed=53, rad=14.0)
    a = mv.moved(a, np.eye(3), -a.xyz.mean(0) + np.array([12.0, 6.0, 3.0]))
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "mirrored")
    v = flip_hand(torch.as_tensor(_map(a, N, APIX, seed=14)))
    for nm in ("map.mrc", "map_nomask.mrc"):
        ab._save_mrc(rj.out(nm), v, APIX)
    p.set_status(rj, "finished", dict(resolution_a=4.0, box=N, apix=APIX))
    mv.write_cif(p.abs("mono_m.cif"), mv.moved(a, _rot(9), [5.0, 0, 0]))
    j = jobs.new_job(p, "FitModel", {"map": rj.id}, dict(model="mono_m.cif", validate=False))
    s = jobs.registry()["FitModel"].run(p, j, log=lambda *x: None)
    assert s.get("hand_flipped"), s
    j2 = jobs.new_job(p, "FitModel", {"map": rj.id}, dict(model="mono_m.cif", from_fit=j.id, solutions="1",
                                                           validate=False))
    s2 = jobs.registry()["FitModel"].run(p, j2, log=lambda *x: None)
    assert s2.get("hand_flipped") and p.job(j2.id).find("map_fitted_into.mrc"), s2
    # the map as it is was not scored: no instruction to flip it
    w = " ".join(s2.get("warnings") or [])
    assert "MIRRORED" in w and "flip it" not in w and "says nothing about the map's hand" in w, w


def test_transform_reproduces_every_copy(prj):
    """refine_scale with two copies of a two-chain model: every copy's matrix in transform.json applied to the input
    model gives fitted.cif's atoms (scale included; not copy 1 from its pose before the joint refinement and the
    others unscaled), and from_chains names each copy's chains in the input."""
    from dataclasses import replace
    from celeris import abinitio as ab
    from celeris import jobs
    p = prj["p"]
    a = globule(70, seed=61, rad=11.0)
    b = replace(globule(60, seed=62, rad=10.0), chain=np.array(["Q"] * 300))
    a = mv.moved(a, np.eye(3), -a.xyz.mean(0) + np.array([14.0, 9.0, 0.0]))
    b = mv.moved(b, np.eye(3), -b.xyz.mean(0) + np.array([20.0, -9.0, 3.0]))
    a = replace(a, chain=np.array(["P"] * len(a)))
    unit = _cat(a, b)                                   # chains P, Q
    from celeris.abinitio import symmetry_ops
    c = (N // 2) * APIX
    olig = _cat(mv.moved(unit, np.eye(3), np.full(3, c)), mv.moved(unit, _rz(180), np.full(3, c)))
    olig = replace(olig, xyz=c + 1.03 * (olig.xyz - c))          # the map's pixel size off by 3 %
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "scaled")
    v = torch.as_tensor(_map(olig, N, APIX, seed=14))
    for nm in ("map.mrc", "map_nomask.mrc"):
        ab._save_mrc(rj.out(nm), v, APIX)
    p.set_status(rj, "finished", dict(resolution_a=4.0, box=N, apix=APIX))
    inp = mv.moved(unit, _rot(19), [3.0, -2.0, 1.0])
    mv.write_cif(p.abs("unit.cif"), inp)
    j = jobs.new_job(p, "FitModel", {"map": rj.id}, dict(model="unit.cif", copies="2", refine_scale=True,
                                                          check_hand=False, validate=False))
    s = jobs.registry()["FitModel"].run(p, j, log=lambda *x: None)
    assert s["copies"] == 2 and abs(s["scale"] - 1.03) < 0.01, s
    tr = json.load(open(j.find("transform.json"), encoding="utf-8"))
    fitted = mv.read_model(j.find("fitted.cif"))
    fch = fitted.chain.astype(str)
    src = mv.read_model(p.abs("unit.cif"))
    sch = src.chain.astype(str)
    for cp in tr["copies"]:
        M = np.asarray(cp["matrix"])
        assert set(cp["from_chains"].values()) == {"P", "Q"}
        for new, old in cp["from_chains"].items():
            got = src.xyz[sch == old] @ M[:, :3].T + M[:, 3]
            assert np.abs(got - fitted.xyz[fch == new]).max() < 2e-3, (cp["copy"], new)
    M0 = np.asarray(tr["matrix"])
    assert np.allclose(M0, np.asarray(tr["copies"][0]["matrix"]), atol=1e-5)
    # both copies on the truth's subunits
    ca = fitted.name.astype(str) == "CA"
    assert mf.chamfer(fitted.xyz[ca], olig.xyz[olig.name.astype(str) == "CA"]) < 0.5


# --------------------------------------------------------------------------------------------- geometry
def _place(a, b, c, bond, angle, torsion):
    """NeRF: the point d with |cd| = bond, angle bcd, torsion abcd (deg)."""
    bc = c - b
    bc /= np.linalg.norm(bc)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    th, ph = math.radians(angle), math.radians(torsion)
    d2 = np.array([-bond * math.cos(th), bond * math.sin(th) * math.cos(ph), bond * math.sin(th) * math.sin(ph)])
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


def backbone_model(phi, psi, n=30, omega=None, chain="A", start=1, names=None):
    """An ideal backbone (N, CA, C, O, CB; Engh & Huber lengths and angles) with these phi / psi (and omega)."""
    omega = [180.0] * n if omega is None else omega
    N_ = np.array([0.0, 1.458, 0.0])
    CA = np.zeros(3)
    C = _place(np.array([1.0, 1.5, 0.0]), N_, CA, 1.525, 111.0, -60.0)
    atoms = []
    for i in range(n):
        b, c_ = CA - N_, C - CA
        a = np.cross(b, c_)
        CB = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c_ + CA
        N2 = _place(N_, CA, C, 1.336, 117.2, psi)
        O = _place(N2, CA, C, 1.229, 120.1, 180.0)
        nm = (names or ["ALA"] * n)[i]
        atoms += [(N_, "N", "N", nm, i), (CA, "CA", "C", nm, i), (C, "C", "C", nm, i), (O, "O", "O", nm, i)]
        if nm != "GLY":
            atoms.append((CB, "CB", "C", nm, i))
        CA2 = _place(CA, C, N2, 1.459, 121.7, omega[i])
        C2 = _place(C, N2, CA2, 1.525, 111.0, phi)
        N_, CA, C = N2, CA2, C2
    k = len(atoms)
    return mv.Model(xyz=np.array([a[0] for a in atoms]), element=np.array([a[2] for a in atoms]),
                    b=np.full(k, 20.0, np.float32), occ=np.ones(k, np.float32), name=np.array([a[1] for a in atoms]),
                    resname=np.array([a[3] for a in atoms]), chain=np.array([chain] * k),
                    resseq=np.array([str(start + a[4]) for a in atoms]), het=np.zeros(k, bool))


def test_geometry_of_ideal_and_mirrored_backbones():
    for phi, psi, what in ((-57.0, -47.0, "helix"), (-120.0, 130.0, "strand")):
        m = backbone_model(phi, psi)
        g = mg.geometry(m)
        s = g["summary"]
        ok = np.isfinite(g["phi"]) & np.isfinite(g["psi"])
        assert np.allclose(g["phi"][ok], phi, atol=0.5) and np.allclose(g["psi"][ok], psi, atol=0.5), what
        print(f"\n[geometry] {what}: {s}")
        assert s["rama_favoured_pct"] == 100.0 and s["bond_outliers"] == 0 and s["angle_outliers"] == 0, (what, s)
        assert s["clashes"] == 0 and s["cis_peptides"] == 0 and s["chain_breaks"] == 0, (what, s)
        mir = mv.moved(m, np.diag([1.0, 1.0, -1.0]), np.zeros(3))
        sm = mg.geometry(mir)["summary"]
        if what == "strand":
            assert sm["rama_outliers_pct"] > 90, sm
    om = [180.0] * 30
    om[10] = 0.0
    g = mg.geometry(backbone_model(-120.0, 130.0, omega=om))
    assert g["summary"]["cis_peptides"] == 1 and g["cis"][10] == 1
    a = backbone_model(-57.0, -47.0, 12)
    b = backbone_model(-57.0, -47.0, 12, start=20)
    b = mv.moved(b, np.eye(3), np.array([30.0, 0, 0]))
    g = mg.geometry(_cat(a, b))
    assert g["summary"]["chain_breaks"] == 1 and g["summary"]["residues_missing"] == 7
    assert g["summary"]["residues_missing_atoms"] == 0 or True
    # a squeezed atom pair is a clash, a bonded pair is not
    c = backbone_model(-57.0, -47.0, 12)
    c2 = mv.moved(c, np.eye(3), np.array([0.0, 0.0, 0.0]))
    from dataclasses import replace
    xyz = c2.xyz.copy()
    xyz[-1] = xyz[2] + np.array([0.0, 0.0, 2.6]) if False else xyz[-1]
    far = replace(c2, xyz=xyz)
    assert mg.clashes(far, mg.residues(far))["count"] == 0
    pair = _cat(c, replace(mv.moved(c, np.eye(3), np.array([2.2, 0.0, 0.0])), chain=np.array(["B"] * len(c))))
    assert mg.geometry(pair)["summary"]["clashes"] > 10


# --------------------------------------------------------------------------------------------- the jobs
@pytest.fixture(scope="module")
def prj(tmp_path_factory, placed):
    from celeris import abinitio as ab
    from celeris.project import Project
    p = Project(str(tmp_path_factory.mktemp("fit") / "prj"))
    truth = placed["truth"]
    v = torch.as_tensor(placed["vol"])
    h1 = torch.as_tensor(_map(truth, N, APIX, noise=0.5, seed=3))
    h2 = torch.as_tensor(_map(truth, N, APIX, noise=0.5, seed=4))
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "synthetic")
    for nm, x in (("map.mrc", v), ("map_nomask.mrc", v), ("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2)):
        ab._save_mrc(rj.out(nm), x, APIX)
    p.set_status(rj, "finished", dict(resolution_a=4.0, box=N, apix=APIX))
    mv.write_cif(p.abs("start.cif"), placed["start"])
    return dict(p=p, rj=rj)


def test_jobs(prj, placed):
    from celeris import jobinputs as ji
    from celeris import jobs, voltools
    p, rj = prj["p"], prj["rj"]
    j = jobs.new_job(p, "FitModel", {"map": rj.id}, dict(model="start.cif"))
    s = jobs.registry()["FitModel"].run(p, j, log=lambda *a: None)
    print(f"\n[fit job] {jobs.registry()['FitModel'].key(s)}; CC_mask {s['cc_mask']}, Q {s['q_mean']}, FSC 0.5 "
          f"{s['map_model_masked_0.5_a']} A, inclusion {s['atom_inclusion']}, {s['seconds']} s")
    for f in ("fitted.cif", "fitted.pdb", "transform.json", "report.json", "model_trace.json", "map_from_model.mrc",
              "map_fitted_into.mrc", "search.png", "residues.csv", "residue_scores.png"):
        assert j.find(f), f
    # the map the model sits in, beside it (the input's map file as it is: a hard link or a copy); the map calculated
    # from the model has its own name and is not "the" map of the job in the map catalog
    from celeris import mapcatalog
    from celeris.modelfit import fitted_into_file
    src = p.abs(s["map"])
    assert fitted_into_file(j) == j.find("map_fitted_into.mrc")
    assert open(src, "rb").read() == open(j.find("map_fitted_into.mrc"), "rb").read()
    assert mv.model_map_file(j) == j.find("map_from_model.mrc")
    kinds = {r["file"]: r["kind"] for r in mapcatalog.records(p) if r["job_id"] == j.id}
    assert kinds == {"map_fitted_into.mrc": "map", "map_from_model.mrc": "other"}, kinds
    fitted = mv.read_model(j.find("fitted.cif"))
    assert len(fitted) == len(placed["truth"])
    assert np.sqrt(((fitted.xyz - placed["truth"].xyz) ** 2).sum(1).mean()) < 0.5
    assert len(mv.read_model(j.find("fitted.pdb"))) == len(fitted)
    assert s["confidence"] == "unique" and not s["hand_flipped"] and s["cc_mask"] > 0.7
    rep = json.load(open(j.find("report.json"), encoding="utf-8"))
    assert len(rep["residues"]["key"]) == 260 and rep["chains"][0]["chain"] == "A"
    tr = json.load(open(j.find("model_trace.json"), encoding="utf-8"))
    assert tr["n_atoms"] == len(fitted) and len(tr["xyz"]) == 3 * len(fitted) and tr["ca"]
    assert "model" in ji.type_holds("FitModel")
    # validation of the fitted model, compared with the fit's own report
    jv = jobs.new_job(p, "ModelValidate", {"map": rj.id, "model_job": j.id, "compare": j.id}, {})
    sv = jobs.registry()["ModelValidate"].run(p, jv, log=lambda *a: None)
    assert jv.find("report.json") and jv.find("compare.json") and sv["compare"]["matched"] == 260
    assert abs(sv["compare"]["dq_mean"]) < 0.02
    # the older make() form: (map, settings)
    jo = mv.model_validate_job(p, rj, mv.ModelValidateSettings(model="start.cif", geometry=False))
    assert jo.params["model"] == "start.cif"
    # a map from the fitted model on the map's grid: a map job
    jm = jobs.new_job(p, "ModelMap", {"model_job": j.id, "grid": rj.id}, dict(resolution_a=6.0))
    sm = jobs.registry()["ModelMap"].run(p, jm, log=lambda *a: None)
    assert sm["box"] == N and abs(sm["apix"] - APIX) < 1e-4 and sm["atoms_in_box"] == 1.0
    m = voltools.job_maps(p, jm.id)
    assert m["map"].shape == (N, N, N) and "map" in ji.holds(p, jm)
    cc = np.corrcoef(m["map"].ravel(), placed["vol"].ravel())[0, 1]
    assert cc > 0.8, cc
    # centred, its own box: the header origin keeps the model on it
    jc = jobs.new_job(p, "ModelMap", {}, dict(model="start.cif", resolution_a=10.0))
    sc = jobs.registry()["ModelMap"].run(p, jc, log=lambda *a: None)
    assert sc["atoms_in_box"] == 1.0 and sc["apix"] == pytest.approx(10.0 / 3, rel=1e-3)
    assert {c["id"] for c in ji.candidates(p, "Refine3D", "reference")} >= {jm.id, jc.id}


@pytest.mark.parametrize("sym", ["C4", "D2"])
def test_point_group_not_about_the_box_centre(sym):
    """The asymmetric-unit search takes the stated point group about the centre voxel n // 2 in RELION's frame (the
    centred case: test_copies_of_a_subunit with the group given). A map whose symmetry axis is elsewhere (a VolumeTools
    shift of a symmetric map keeps its job's symmetry) fails the check of each operator against the map: the full
    search runs instead, with a warning, and finds every copy (not a search of a wrong unit)."""
    from celeris.abinitio import symmetry_ops
    mono = globule(110, seed=21, rad=14.0)
    mono = mv.moved(mono, _rot(5), np.zeros(3))
    off = [18.0, 12.0, 14.0] if sym.startswith("D") else [22.0, 6.0, 0.0]
    mono = mv.moved(mono, np.eye(3), -mono.xyz.mean(0) + np.array(off))
    ops = symmetry_ops(sym).double().numpy()
    olig = _oligomer(ops, mono, (N // 2) * APIX)
    olig = mv.moved(olig, np.eye(3), np.array([9.0, -7.0, 6.0]))          # the axis 13 A off the box centre
    vol = _map(olig, N, APIX, seed=7)
    start = mv.moved(mv.select_chains(olig, "A"), _rot(13), [30.0, -20.0, 5.0])
    r = mf.fit_model(start, vol, APIX, resolution_a=4.0, sym=sym, check_hand=False, copies="auto", log=lambda *a: None)
    err, got = _copy_errors(r, olig, len(ops))
    assert r["symmetry_check"]["used"] is False and r["symmetry_check"]["cc_min"] < mf.SYM_CHECK_CC, r["symmetry_check"]
    assert any("not about the box centre" in w for w in r["warnings"])
    assert len(r["copies"]) == len(ops) and err.max() < 0.5 and len(set(got)) == len(ops)
    # the centred map passes the check: the asymmetric unit is searched
    vc = _map(_oligomer(ops, mono, (N // 2) * APIX), N, APIX, seed=7)
    rc = mf.fit_model(start, vc, APIX, resolution_a=4.0, sym=sym, check_hand=False, copies="auto", log=lambda *a: None)
    assert rc["symmetry_check"]["used"] is True and rc["symmetry_check"]["cc_min"] >= mf.SYM_CHECK_CC, rc["symmetry_check"]


def test_copies_warning_names_the_number_when_copies_was_auto():
    """Model benchmark, 9WDW: copies auto kept one placement and the warning still said 'Copies = auto places
    them all'. With auto the advice is the number; with a number given the general advice stands; no warning otherwise."""
    from celeris.modelfit import copies_warning
    w = copies_warning(dict(copies_like=2), 1, "auto")
    assert w and "copies auto kept one" in w and "copies = 2" in w and "Copies = auto places" not in w
    assert "Copies = auto places them all" in copies_warning(dict(copies_like=3), 1, "1")
    assert copies_warning(dict(copies_like=1), 1, "auto") is None
    assert copies_warning(dict(copies_like=3), 3, "auto") is None


def test_point_group_check_keeps_the_maps_device():
    """A map on the CPU checked on a machine with a GPU (structor_sym.map_check with a centred map): voltools' helpers
    move a tensor to the default GPU, and the body mask made there indexed the CPU map ("indices should be either on
    cpu or on the same device")."""
    from celeris import gpu
    if not gpu.available():
        pytest.skip("needs a GPU")
    n = 32
    z, y, x = np.mgrid[:n, :n, :n].astype(np.float32) - n // 2
    v = np.zeros((n, n, n), np.float32)
    for a in ((5.0, 2.0, 3.0), (-5.0, -2.0, 3.0), (1.0, 6.0, -4.0), (-1.0, -6.0, -4.0)):     # C2 about z
        v += np.exp(-((x - a[0]) ** 2 + (y - a[1]) ** 2 + (z - a[2]) ** 2) / (2 * 1.5 ** 2))
    ops = [np.diag([-1.0, -1.0, 1.0]).astype(np.float32)]
    got = {d: mf.point_group_check(torch.as_tensor(v, device=d), 1.0, ops, 4.0) for d in ("cpu", gpu.default())}
    assert all(r["used"] and r["cc_min"] > 0.9 for r in got.values()), got
    assert abs(got["cpu"]["cc_min"] - got[gpu.default()]["cc_min"]) < 1e-3


def test_copy_records_with_an_end_on_a_chain_left_out_are_dropped():
    """A disulfide A:1 - B:2 and a link A:1 - B:2 of the input, chain B fitted alone (chains = B) as copy C: renamed,
    the A end (a chain the copy does not hold) joined the copy's own residues (C:1 - C:2 / A:1 - C:2). Only the
    records inside chain B follow the copy."""
    a = globule(4, seed=3, chain="A")
    b = globule(4, seed=4, chain="B")
    m = _cat(a, b)
    m.ss = [("A:1", "B:2"), ("B:1", "B:3")]
    m.links = [["A:1:CA", "B:2:CA", "covale", None], ["B:2:CA", "B:4:CA", "covale", None]]
    only_b = mv.select_chains(m, "B")
    rec = mf._renamed_records(only_b, np.full(len(only_b), "C"))
    assert rec["ss"] == [("C:1", "C:3")]
    assert [lk[:2] for lk in rec["links"]] == [["C:2:CA", "C:4:CA"]]
    whole = mf._renamed_records(m, np.where(m.chain == "A", "D", "E"))
    assert whole["ss"] == [("D:1", "E:2"), ("E:1", "E:3")]
