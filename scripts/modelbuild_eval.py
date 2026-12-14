# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Building on a model in the Refine model page's Edit tab (modelbuild.py through modelzone._handle, the page's own requests,
each building edit refined live until it settles and accepted) against deposited models: the deposited part taken away
or changed, built again, compared with what was deposited.

    python scripts/modelbuild_eval.py mutate   --data DATA [--sites 20]     # side chains cut to ALA, mutated back
    python scripts/modelbuild_eval.py terminal --data DATA [--sites 10]     # 3 residues deleted, one added at each new end
    python scripts/modelbuild_eval.py waters   --data DATA [--levels 2 3 4 5]
    python scripts/modelbuild_eval.py ions     --data DATA                  # MG / NA taken out, placed again 0.8 A off
    python scripts/modelbuild_eval.py glycans  --data DATA [--sites 8]      # spike: NAG-NAG on Asn taken out, built again
    python scripts/modelbuild_eval.py links    --data CIFS [--pdbs 4BYH ...]  # every glycosidic link: one sugar out, added again
    python scripts/modelbuild_eval.py trees    --data CIFS [--pdbs 4BYH ...]  # a whole glycan out, Next sugar until it stops
    python scripts/modelbuild_eval.py spiketrees --data DATA                # the same on the spike's real map (6VXX chain A)
    python scripts/modelbuild_eval.py cistrans --data DATA
    python scripts/modelbuild_eval.py speed    --data DATA                  # Refine all / chain: rounds per second, stats

links / trees: CIFS holds PDB entries as <id>.cif (lower case); each glycan (the --most largest per entry) and the residues
within 9 A of it are made into a model map at --res A with the model's B factors (molmap.model_to_map, 1 A voxels), the
sugars taken out and built again as the page does (each build's residue and the residues within 4 A refined, accepted).
Reported per link: ring RMSD (C1-C5, O5; SIA C2-C6, O6) to the deposited sugar after the rigid fit and after refinement,
the glycosidic bond and C-O-C / C-N-C angle, the sugar the tools choose at that atom by themselves; per tree: sugars
built, within 1 A of a deposited sugar of the same name, and the reason Next sugar stopped.

DATA holds scripts/modelrefine_vs_phenix.py's files: 6cvm.cif + emd_7770.map (beta-gal, 1.9 A), 6vxx.cif + emd_21452.map
(spike, 2.8 A). beta-gal cases use chain A (protein, with its waters / ions only where the case says), the spike case
chain A with its glycans. Reported: RMSD to the deposited atoms, the new atoms' bond / angle rmsd against the restraints,
clashes (heavy atoms < 2.2 A apart, not bonded), seconds per tool (CPU, --threads).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import modelrefine_vs_phenix as mvp  # noqa: E402
from celeris import glycans as gl  # noqa: E402
from celeris import modelbuild as mb  # noqa: E402
from celeris import modelstats as ms  # noqa: E402
from celeris import modelval as mv  # noqa: E402
from celeris import modelzone as mz  # noqa: E402

SUGARS = tuple(gl.SUGARS)
SIDE = ("LEU", "ILE", "MET", "LYS", "ARG", "GLN", "GLU", "PHE", "TYR", "TRP", "HIS", "ASN", "ASP", "THR", "VAL", "SER")


def heavy(m):
    return mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))


def chain_model(data, pdb, chain, keep=("protein",)):
    """The deposited chain: protein, + "water" (HOH), + "ion" (MG, NA, ...), + "sugar" (NAG, BMA, MAN, FUC, GAL)."""
    full = heavy(mv.read_model(f"{data}/{pdb}.cif"))
    own = full.chain.astype(str) == chain
    if "sugar" in keep:                       # glycans are often chains of their own: those linked to this chain's atoms
        from scipy.spatial import cKDTree
        isug = np.isin(full.resname.astype(str), list(SUGARS))
        nm = full.name.astype(str)
        key = np.char.add(np.char.add(full.chain.astype(str), ":"), full.resseq.astype(str))
        tree = cKDTree(full.xyz)
        for _ in range(12):                   # a sugar whose C1 is within 1.7 A of an atom kept so far, residue by residue
            grow = False
            for k in np.flatnonzero(isug & ~own & (nm == "C1")):
                nb = tree.query_ball_point(full.xyz[k], 1.7)
                if any(own[q] for q in nb if key[q] != key[k]):
                    own |= key == key[k]
                    grow = True
            if not grow:
                break
    m = mv.subset(full, np.flatnonzero(own))
    rn = m.resname.astype(str)
    ok = np.isin(rn, mvp.STANDARD)
    if "water" in keep:
        ok |= rn == "HOH"
    if "ion" in keep:
        ok |= np.isin(rn, list(mb.IONS))
    if "sugar" in keep:
        ok |= np.isin(rn, list(SUGARS))
    return mv.subset(m, np.flatnonzero(ok))


def engine(data, emd, res, model, weight=20.0, tmp=None):
    v, ap, o = mvp.load_map(data, emd)
    eng = mz.ZoneEngine(model, v, ap, o, res, weight, device=torch.device("cpu"), log=lambda *a, **k: None)
    eng.edit_path = tmp
    eng.on_change = lambda old, new: eng.cc.update(old, new) if eng.cc is not None else None
    return eng


def handler(eng, tmp):
    j = SimpleNamespace(data_path=tmp)

    def h(op, **q):
        t0 = time.perf_counter()
        out = mz._handle(None, j, eng, op, q)
        out["_s"] = time.perf_counter() - t0
        return out
    return h


def settle(eng, timeout=120.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        f = eng.live_frame(0)
        if f["phase"] in ("settled", "failed"):
            return time.perf_counter() - t0
        time.sleep(0.05)
    return time.perf_counter() - t0


def built(h, eng, op, **q):
    """A building request, its live refinement until it settles, Accept: (build s, settle s, accept s)."""
    out = h(op, **q)
    s = settle(eng) if out.get("live") else 0.0
    try:
        a = h("accept") if out.get("live") else {"_s": 0.0}
    except ValueError as e:                    # (a cis / trans edit that reached neither isomer: taken back, said so)
        out["refused"] = str(e)[:80]
        a = {"_s": 0.0}
    return out, (out["_s"], s, a["_s"])


def res_index(eng, chain, num):
    for i in range(eng.nres):
        a = eng.T.res_atoms[i]
        k = next(iter(a.values()))
        if str(eng.model.chain[k]) == chain and str(eng.model.resseq[k]) == str(num):
            return i
    return -1


def truth_atoms(m):
    return {(str(c), str(n), str(a)): x for c, n, a, x in zip(m.chain, m.resseq, m.name, m.xyz)}


def geometry(eng, residues):
    atoms = np.flatnonzero(np.isin(eng.T.atom_res, list(residues)))
    return ms.geometry_rmsd(eng, atoms)


def clashes(eng, residues, limit=2.2):
    from scipy.spatial import cKDTree
    atoms = np.flatnonzero(np.isin(eng.T.atom_res, list(residues)))
    tree = cKDTree(eng.x)
    bonded = set()
    for a, b in np.asarray(eng.T.bonds).reshape(-1, 2):
        bonded.add((int(a), int(b)))
        bonded.add((int(b), int(a)))
    n = 0
    for a in atoms:
        for b in tree.query_ball_point(eng.x[a], limit):
            if b != a and (a, b) not in bonded and eng.T.atom_res[b] != eng.T.atom_res[a]:
                n += 1
    return n


def sites(eng, names, k, seed=3, apart=12):
    g = np.random.default_rng(seed)
    cand = [i for i in g.permutation(eng.nres) if str(eng.T.res_name[i]) in names and 3 < i < eng.nres - 4]
    out = []
    for i in cand:
        if all(abs(i - j) >= apart for j in out):
            out.append(int(i))
        if len(out) == k:
            break
    return out


def summary(rows, keys):
    return {k: round(float(np.median([r[k] for r in rows if r.get(k) is not None])), 3) for k in keys if any(r.get(k) is not None for r in rows)}


# --------------------------------------------------------------------------------------------------------------- cases
def case_mutate(a):
    pdb, emd, res, chain = (a.entry.split(":") + ["A"])[:4] if a.entry else ("6cvm", "7770", "1.9", "A")
    m = chain_model(a.data, pdb, chain)
    eng = engine(a.data, int(emd), float(res), m, tmp=a.tmp)
    from celeris import modeltools as mt
    print(f"{pdb} chain {chain} in EMD-{emd} at {res} A, rotamer ranking {mt.rotamer_rank(eng)}", flush=True)
    h = handler(eng, a.tmp)
    T = truth_atoms(m)
    rows = []
    for r in sites(eng, SIDE, a.sites):
        name = str(eng.T.res_name[r])
        at = eng.T.res_atoms[r]
        k = next(iter(at.values()))
        ch, num = str(eng.model.chain[k]), str(eng.model.resseq[k])
        built(h, eng, "mutate", residue=r, to="ALA")
        out, (tb, ts, ta) = built(h, eng, "mutate", residue=r, to=name)
        at = eng.T.res_atoms[r]
        sc = [q for q in at if q not in ("N", "CA", "C", "O", "CB", "OXT")]
        d = [np.linalg.norm(eng.x[at[q]] - T[(ch, num, q)]) for q in sc if (ch, num, q) in T]
        # chi1 against the deposited one
        g4 = {"ILE": "CG1", "THR": "OG1", "VAL": "CG1", "SER": "OG"}.get(name, "CG")
        chi = lambda P: float(mb.dihedral(P["N"], P["CA"], P["CB"], P[g4]))   # noqa: E731
        c_now = chi({q: eng.x[at[q]] for q in ("N", "CA", "CB", g4)})
        c_dep = chi({q: T[(ch, num, q)] for q in ("N", "CA", "CB", g4)})
        dchi = abs((c_now - c_dep + 180) % 360 - 180)
        if name in ("VAL", "THR") or name in ("PHE", "TYR", "ASP"):
            pass                                  # (CG1 / CG2, ring and carboxylate symmetry: chi1 as is)
        geo = geometry(eng, [r])
        rows.append(dict(residue=f"{ch}{num} {name}", sc_rmsd=float(np.sqrt(np.mean(np.square(d)))), chi1_err=dchi,
                         bond_rmsd=geo["bond_rmsd"], angle_rmsd=geo["angle_rmsd"], clashes=clashes(eng, [r]),
                         build_s=tb, settle_s=ts, accept_s=ta))
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}), flush=True)
    ok = sum(r["chi1_err"] < 40 for r in rows)
    print("median", json.dumps(summary(rows, ["sc_rmsd", "chi1_err", "bond_rmsd", "angle_rmsd", "clashes", "build_s", "settle_s", "accept_s"])),
          f"chi1 within 40 deg {ok}/{len(rows)}, side chain within 1 A {sum(r['sc_rmsd'] < 1.0 for r in rows)}/{len(rows)}")


def case_terminal(a):
    m = chain_model(a.data, "6cvm", "A")
    eng = engine(a.data, 7770, 1.9, m, tmp=a.tmp)
    h = handler(eng, a.tmp)
    T = truth_atoms(m)
    rows = []
    for r0 in sites(eng, mvp.STANDARD, a.sites, seed=5, apart=40):
        keys = []
        for q in (1, 2, 3):
            at = eng.T.res_atoms[r0 + q]
            k = next(iter(at.values()))
            keys.append((str(eng.model.chain[k]), str(eng.model.resseq[k]), str(eng.T.res_name[r0 + q])))
        k0 = next(iter(eng.T.res_atoms[r0].values()))
        ch, n_r0 = str(eng.model.chain[k0]), str(eng.model.resseq[k0])
        for _ in range(3):
            h("delete_residue", residue=r0 + 1)
        for side, at_num, want in ((+1, n_r0, keys[0]), (-1, str(int(keys[2][1]) + 1), keys[2])):
            r = res_index(eng, ch, at_num)
            out, (tb, ts, ta) = built(h, eng, "add_residue", residue=r, side=side)
            rn = res_index(eng, ch, want[1])
            at = eng.T.res_atoms[rn]
            bb = [q for q in ("N", "CA", "C", "O", "CB") if q in at and (ch, want[1], q) in T]
            d = [np.linalg.norm(eng.x[at[q]] - T[(ch, want[1], q)]) for q in bb]
            geo = geometry(eng, [rn])
            pep = [x for x in (rn - 1, rn) if 0 <= x and mb._bonded(eng, x, +1)]
            rows.append(dict(site=f"{ch}{want[1]} ({want[2]}) {'C' if side > 0 else 'N'}-term", bb_rmsd=float(np.sqrt(np.mean(np.square(d)))),
                             bond_rmsd=geo["bond_rmsd"], angle_rmsd=geo["angle_rmsd"], clashes=clashes(eng, [rn]), linked=len(pep) > 0,
                             poses=out.get("search", {}).get("poses"), build_s=tb, settle_s=ts, accept_s=ta))
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}), flush=True)
    ok = sum(r["bb_rmsd"] < 1.0 for r in rows)
    print("median", json.dumps(summary(rows, ["bb_rmsd", "bond_rmsd", "angle_rmsd", "clashes", "build_s", "settle_s", "accept_s"])),
          f"backbone within 1 A {ok}/{len(rows)}")


def case_waters(a):
    from scipy.spatial import cKDTree
    full = heavy(mv.read_model(f"{a.data}/6cvm.cif"))
    rn = full.resname.astype(str)
    prot = mv.subset(full, np.flatnonzero(np.isin(rn, mvp.STANDARD) | np.isin(rn, list(mb.IONS))))
    wat = full.xyz[rn == "HOH"]
    eng = engine(a.data, 7770, 1.9, prot, tmp=a.tmp)
    el = np.asarray(eng.T.el).astype(str)
    pol = eng.x[np.isin(el, ("N", "O"))]
    dpol = cKDTree(pol).query(wat)[0]
    first = (dpol >= mb.WATER_MIN_A) & (dpol <= mb.WATER_MAX_A)
    tw = cKDTree(wat)
    print(f"deposited waters {len(wat)}, of them first shell (an N / O of the protein 2.4-3.4 A away) {int(first.sum())}")
    for lv in a.levels:
        out = mb.find_waters(eng, level=lv)
        P = np.array(out["points"]).reshape(-1, 3)
        d, idx = tw.query(P) if len(P) else (np.zeros(0), np.zeros(0, int))
        hit = d <= 1.0
        found = np.zeros(len(wat), bool)
        found[idx[hit]] = True
        print(json.dumps(dict(level=lv, found=len(P), precision=round(float(hit.mean()), 3) if len(P) else None,
                              recall_first_shell=round(float(found[first].mean()), 3), recall_all=round(float(found.mean()), 3),
                              median_err=round(float(np.median(d[hit])), 3) if hit.any() else None, seconds=out["seconds"])), flush=True)


def case_ions(a):
    from scipy.spatial import cKDTree
    m = chain_model(a.data, "6cvm", "A", ("protein", "water", "ion"))
    rn = m.resname.astype(str)
    ions = np.flatnonzero(np.isin(rn, list(mb.IONS)))
    keep = np.setdiff1d(np.arange(len(m)), ions)
    eng = engine(a.data, 7770, 1.9, mv.subset(m, keep), tmp=a.tmp)
    h = handler(eng, a.tmp)
    g = np.random.default_rng(2)
    for k in ions:
        u = g.normal(size=3)
        p0 = m.xyz[k] + 0.8 * u / np.linalg.norm(u)
        out = h("place_atom", kind=str(rn[k]), point=p0.tolist(), vox=False)
        x = eng.x[-1]
        el = np.asarray(eng.T.el).astype(str)
        lig = np.flatnonzero(np.isin(el, ("O", "N")))
        lig = lig[lig != eng.T.n - 1]
        d = np.sort(cKDTree(eng.x[lig]).query(x, k=6)[0])
        dep = np.sort(cKDTree(eng.x[lig]).query(m.xyz[k], k=6)[0])
        print(json.dumps(dict(ion=f"{rn[k]} {m.chain[k]}{m.resseq[k]}", start_off=0.8, error=round(float(np.linalg.norm(x - m.xyz[k])), 3),
                              ligands_A=d[d < 3.0].round(2).tolist(), deposited_ligands_A=dep[dep < 3.0].round(2).tolist(),
                              seconds=round(out["_s"], 3))), flush=True)


def case_glycans(a):
    m = chain_model(a.data, "6vxx", "A", ("protein", "sugar"))
    v, ap, o = mvp.load_map(a.data, 21452)
    rn = m.resname.astype(str)
    # glycan trees: NAG on Asn ND2 (C1 within 1.6 A), the second NAG on it (O4)
    asn_nd2 = {(str(c), str(n)): x for c, n, nm, r_, x in zip(m.chain, m.resseq, m.name, rn, m.xyz) if r_ == "ASN" and nm == "ND2"}
    sug = {}
    for c, n, nm, r_, x in zip(m.chain, m.resseq, m.name, rn, m.xyz):
        if r_ == "NAG":
            sug.setdefault((str(c), str(n)), {})[str(nm)] = x
    trees = []
    for key, at in sug.items():
        if "C1" not in at:
            continue
        for ak, nd in asn_nd2.items():
            if np.linalg.norm(at["C1"] - nd) < 1.7:
                second = next((k2 for k2, b in sug.items() if k2 != key and "C1" in b and "O4" in at and np.linalg.norm(b["C1"] - at["O4"]) < 1.7), None)
                trees.append((ak, key, second))
    # density at the deposited NAG: only trees whose first NAG is in the map (mean > 1 rmsd at its ring)
    trees = trees[:a.sites * 3]
    drop = set()
    for _ak, k1, k2 in trees:
        drop.add(k1)
        if k2:
            drop.add(k2)
    keep = [i for i in range(len(m)) if not (rn[i] in ("NAG", "BMA", "MAN", "FUC", "GAL"))]
    eng = engine(a.data, 21452, 2.8, mv.subset(m, np.array(keep)), tmp=a.tmp)
    h = handler(eng, a.tmp)
    ring = ("C1", "C2", "C3", "C4", "C5", "O5")
    rows = []
    for ak, k1, k2 in trees:
        z = (mb._density(eng, np.array([sug[k1][q] for q in ring])).mean())
        if z < 1.0:
            continue
        r = res_index(eng, *ak)
        out, (tb, ts, ta) = built(h, eng, "add_sugar", residue=r, sugar="NAG")
        rn1 = eng.nres - 1                     # (a sugar is appended at the model's end)
        at = eng.T.res_atoms[rn1]
        e1 = float(np.sqrt(np.mean([np.sum((eng.x[at[q]] - sug[k1][q]) ** 2) for q in ring])))
        link = float(np.linalg.norm(eng.x[at["C1"]] - eng.x[eng.T.res_atoms[r]["ND2"]]))
        geo = geometry(eng, [rn1])
        row = dict(site=f"ASN {ak[0]}{ak[1]}", nag1_ring_rmsd=e1, c1_nd2=link, bond_rmsd=geo["bond_rmsd"], angle_rmsd=geo["angle_rmsd"],
                   clashes=clashes(eng, [rn1]), build_s=tb, settle_s=ts, density=float(z))
        if k2 and "C1" in sug[k2]:
            out2, (tb2, ts2, _) = built(h, eng, "add_sugar", residue=rn1, sugar="NAG")
            rn2 = eng.nres - 1
            at2 = eng.T.res_atoms[rn2]
            row["nag2_ring_rmsd"] = float(np.sqrt(np.mean([np.sum((eng.x[at2[q]] - sug[k2][q]) ** 2) for q in ring if q in sug[k2]])))
            row["c1_o4"] = float(np.linalg.norm(eng.x[at2["C1"]] - eng.x[eng.T.res_atoms[rn1]["O4"]]))
            row["build2_s"] = tb2
        rows.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        if len(rows) >= a.sites:
            break
    # the second NAG alone: built on the deposited first one (all second NAGs of the trees taken out)
    k2s = [(k1, k2) for _ak, k1, k2 in trees if k2 and "C1" in sug[k2]]
    sec = set(k2 for _k1, k2 in k2s)
    keep2 = [i for i in range(len(m)) if (str(m.chain[i]), str(m.resseq[i])) not in sec]
    e2 = engine(a.data, 21452, 2.8, mv.subset(m, np.array(keep2)), tmp=a.tmp + "_2")
    h2 = handler(e2, a.tmp + "_2")
    on_dep = []
    for k1, k2 in k2s:
        r1 = res_index(e2, *k1)
        if r1 < 0:
            continue
        z = mb._density(e2, np.array([sug[k2][q] for q in ring if q in sug[k2]])).mean()
        if z < 1.0:
            continue
        built(h2, e2, "add_sugar", residue=r1, sugar="NAG")
        at2 = e2.T.res_atoms[e2.nres - 1]
        on_dep.append(float(np.sqrt(np.mean([np.sum((e2.x[at2[q]] - sug[k2][q]) ** 2) for q in ring if q in sug[k2]]))))
        print(json.dumps(dict(nag2_on_deposited_nag1=f"{k1[0]}{k1[1]}", ring_rmsd=round(on_dep[-1], 3), density=round(float(z), 2))), flush=True)
    if on_dep:
        print(f"NAG2 on the deposited NAG1: median ring rmsd {np.median(on_dep):.3f}, within 1 A {sum(x < 1 for x in on_dep)}/{len(on_dep)}")
    links = sorted(k for k in eng.T.links)[:3]
    print("median", json.dumps(summary(rows, ["nag1_ring_rmsd", "nag2_ring_rmsd", "c1_nd2", "c1_o4", "bond_rmsd", "angle_rmsd", "clashes", "build_s", "settle_s"])),
          f"ring within 1 A: NAG1 {sum(r['nag1_ring_rmsd'] < 1 for r in rows)}/{len(rows)}, NAG2 {sum(r.get('nag2_ring_rmsd', 9) < 1 for r in rows)}/{sum('nag2_ring_rmsd' in r for r in rows)}",
          "links e.g.", links)


def case_cistrans(a):
    m = chain_model(a.data, "6cvm", "A")
    eng = engine(a.data, 7770, 1.9, m, tmp=a.tmp)
    h = handler(eng, a.tmp)
    cis = [int(eng.T.atom_res[q[1]]) for q, c in zip(eng.T.omega, eng.T.omega_cis) if c]
    trans = sites(eng, mvp.STANDARD, 4, seed=9, apart=60)
    om = lambda r: float(mb.dihedral(*(eng.x[eng.T.res_atoms[x][q]] for x, q in ((r, "CA"), (r, "C"), (r + 1, "N"), (r + 1, "CA")))))   # noqa: E731
    for r in cis[:4] + trans:
        x0 = eng.x.copy()
        o0 = om(r)
        out, (tb, ts, ta) = built(h, eng, "cis_trans", residue=r)
        o1 = om(r)
        geo = geometry(eng, [r, r + 1])
        if not out.get("refused"):
            h("undo")
        print(json.dumps(dict(residue=f"{eng.T.res_name[r]} {r}", refused=bool(out.get("refused")), omega_before=round(o0, 1), omega_after=round(o1, 1),
                              bond_rmsd=round(geo["bond_rmsd"], 4), angle_rmsd=round(geo["angle_rmsd"], 2),
                              build_s=round(tb, 3), settle_s=round(ts, 2), undo_exact=bool(np.array_equal(eng.x, x0)))), flush=True)
    # the repair: each deposited cis peptide made trans (accepted), then turned back: omega and the backbone vs deposited
    T = truth_atoms(m)
    for r in cis[:4]:
        built(h, eng, "cis_trans", residue=r)
        o_wrong = om(r)
        out, (tb, ts, ta) = built(h, eng, "cis_trans", residue=r)
        bb = []
        for x in (r, r + 1):
            at = eng.T.res_atoms[x]
            k = next(iter(at.values()))
            key = (str(eng.model.chain[k]), str(eng.model.resseq[k]))
            bb += [np.sum((eng.x[at[q]] - T[key + (q,)]) ** 2) for q in ("N", "CA", "C", "O") if key + (q,) in T]
        geo = geometry(eng, [r, r + 1])
        print(json.dumps(dict(repair=f"{eng.T.res_name[r]} {r}", omega_made_wrong=round(o_wrong, 1), omega_repaired=round(om(r), 1),
                              backbone_rmsd=round(float(np.sqrt(np.mean(bb))), 3), bond_rmsd=round(geo["bond_rmsd"], 4),
                              angle_rmsd=round(geo["angle_rmsd"], 2), build_s=round(tb, 3), settle_s=round(ts, 2))), flush=True)


def case_speed(a):
    full = heavy(mv.read_model(f"{a.data}/6cvm.cif"))
    rn = full.resname.astype(str)
    for label, m in (("chain A", mv.subset(full, np.flatnonzero((full.chain.astype(str) == "A") & np.isin(rn, mvp.STANDARD)))),
                     ("4 chains", mv.subset(full, np.flatnonzero(np.isin(rn, mvp.STANDARD))))):
        t0 = time.perf_counter()
        eng = engine(a.data, 7770, 1.9, m, tmp=a.tmp)
        t_open = time.perf_counter() - t0
        h = handler(eng, a.tmp)
        s0 = h("stats")
        s1 = h("stats", residues=[100], diameter_a=10.0)
        out = h("live_start", scope="all", residues=[])
        time.sleep(a.seconds)
        lv = eng.live
        rps = lv.rounds / max(lv.active, 1e-6)
        rj = h("reject")
        print(json.dumps(dict(model=label, atoms=eng.T.n, open_s=round(t_open, 2), stats_first_s=round(s0["_s"], 2), stats_zone_s=round(s1["_s"], 3),
                              refine_all_moving=out.get("moving_atoms"), start_s=round(out["_s"], 2),
                              rounds_per_s=round(rps, 2), reject_s=round(rj["_s"], 2))), flush=True)


# ------------------------------------------------------------------------------------------- glycans in model maps
def _key(m):
    return np.char.add(np.char.add(m.chain.astype(str), ":"), m.resseq.astype(str))


def _load_cif(path):
    m = heavy(mv.read_model(path))
    alts = sorted(set(m.alternate_ids()) - {"", "."})
    return mv.select_conformer(m, alts[0]) if alts else m


def _glycans(m):
    from celeris import restraints as rs
    T = rs.build(m)
    _par, ch = gl.graph(T)
    out = [(T, gl.glycan(T, r)) for r in range(len(T.res_name))
           if T.res_kind[r] != "sugar" and r in ch and any(str(T.res_name[r]) in v for v in gl.PROTEIN_ROOT.values())]
    out = [(T, g) for T, g in out if len(g["residues"]) >= 2]
    return sorted(out, key=lambda t: -len(t[1]["residues"]))


def _around(m, T, g, pad=9.0):
    from scipy.spatial import cKDTree
    rows = np.flatnonzero(np.isin(T.atom_res, g["residues"]))
    near = cKDTree(m.xyz).query_ball_point(m.xyz[rows], pad)
    near = np.unique(np.concatenate([np.asarray(q, np.int64) for q in near]))
    keys = set(_key(m)[near].tolist())
    return mv.subset(m, np.flatnonzero(np.isin(_key(m), list(keys))))


def _ring(name):
    return ("C2", "C3", "C4", "C5", "C6", "O6") if gl.anomeric(name)["c"] == "C2" else ("C1", "C2", "C3", "C4", "C5", "O5")


def _ring_rmsd(eng, r, ref):
    at = eng.T.res_atoms[r]
    q = [a for a in _ring(str(eng.T.res_name[r])) if a in at and a in ref]
    return float(np.sqrt(np.mean([np.sum((eng.x[at[a]] - ref[a]) ** 2) for a in q])))


def _rindex(eng, key):
    rows = np.flatnonzero(_key(eng.model) == key)
    return int(eng.T.atom_res[rows[0]]) if len(rows) else None


def _splice(eng, d):
    eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"])
    for k, pos in (d.get("start_moves") or {}).items():
        eng.x[int(k)] = pos
    return d["residue"]


def _place(eng, d):
    """A build as the page's: spliced in, the parent's moved atoms set, the new residue and those within 4 A refined, accepted."""
    rn = _splice(eng, d)
    zone = {rn, int(d["sugar"]["parent"])}
    zone |= set(np.unique(eng.T.atom_res[eng._near_points(eng.x[np.flatnonzero(eng.T.atom_res == rn)], 4.0)]).tolist())
    eng.refine(sorted(zone), None, 0.0)
    eng.accept()
    return rn


def _link_geometry(eng, rn, pe, atom):
    at, pa = eng.T.res_atoms[rn], eng.T.res_atoms[pe]
    c, k = eng.x[at[gl.anomeric(str(eng.T.res_name[rn]))["c"]]], eng.x[pa[atom]]
    b = eng.x[pa[mb._neighbours(eng, pe, atom)[0]]]
    u, w = b - k, c - k
    return float(np.linalg.norm(c - k)), float(np.degrees(np.arccos(u @ w / np.linalg.norm(u) / np.linalg.norm(w))))


def _model_map_engine(sm, res):
    from celeris.molmap import model_to_map
    v, apix, o = model_to_map(sm, res, apix=1.0)
    return lambda model: mz.ZoneEngine(model, v, apix, o, res, 10.0, device=torch.device("cpu"), log=lambda *q, **k: None)


def case_links(a):
    rows = []
    for pid in a.pdbs:
        m = _load_cif(os.path.join(a.data, pid.lower() + ".cif"))
        for T, g in _glycans(m)[:a.most]:
            sm = _around(m, T, g)
            make = _model_map_engine(sm, a.res)
            ks, mk = _key(sm), _key(T.model)
            rkey = {r: mk[np.flatnonzero(T.atom_res == r)[0]] for r in g["residues"]}
            for r in g["residues"][1:]:
                p, atom = g["parent"][r]
                name = str(T.res_name[r])
                sub, i = [r], 0
                while i < len(sub):                  # the sugar and every sugar beyond it taken out
                    sub += [c for _a, c in g["children"].get(sub[i], [])]
                    i += 1
                keep = np.flatnonzero(~np.isin(ks, [rkey[x] for x in sub]))
                sel = ks == rkey[r]
                ref = dict(zip(sm.name[sel].astype(str), sm.xyz[sel]))
                eng = make(mv.subset(sm, keep))
                pe = _rindex(eng, rkey[p])
                row = dict(pdb=pid, link=gl.short_name(name, atom, str(T.res_name[p])), site=rkey[r])
                try:
                    t0 = time.perf_counter()
                    d = mb.add_sugar(eng, pe, sugar=name, atom=atom)
                    row["fit_s"] = time.perf_counter() - t0
                    rn = _splice(eng, d)
                    row["rigid"] = _ring_rmsd(eng, rn, ref)
                    eng.refine(sorted({rn, pe} | set(np.unique(eng.T.atom_res[eng._near_points(
                        eng.x[np.flatnonzero(eng.T.atom_res == rn)], 4.0)]).tolist())), None, 0.0)
                    eng.accept()
                    row["refined"] = _ring_rmsd(eng, rn, ref)
                    row["bond"], row["angle"] = _link_geometry(eng, rn, pe, atom)
                    e2 = make(mv.subset(sm, keep))           # the tools' own choice at this atom
                    row["auto"] = mb.add_sugar(e2, _rindex(e2, rkey[p]), atom=atom)["sugar"]["name"]
                except ValueError as e:
                    row["error"] = str(e)[:120]
                rows.append(row)
                print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, ensure_ascii=False), flush=True)
    ok = [r for r in rows if "refined" in r]
    by = {}
    for r in ok:
        by.setdefault(r["link"], []).append(r["refined"])
    print("per link (n, median refined ring RMSD A, within 1 A):")
    for k in sorted(by):
        v = np.array(by[k])
        print(f"  {k:16s} {len(v):3d} {np.median(v):.2f} {int((v < 1).sum())}")
    print("all:", dict(n=len(rows), errors=len(rows) - len(ok), within_1A=sum(r["refined"] < 1 for r in ok),
                       auto_right=sum(r.get("auto") == r["link"].split()[0] for r in ok)),
          summary(ok, ["rigid", "refined", "bond", "angle", "fit_s"]))


def _follow(eng, root, refs, most=24):
    built, stop = [], None
    t0 = time.perf_counter()
    for _ in range(most):
        try:
            d = mb.next_sugar(eng, root, whole=True)
        except ValueError as e:
            stop = str(e)
            break
        rn = _place(eng, d)
        best = min((_ring_rmsd(eng, rn, ref) for nm, ref in refs if nm == d["sugar"]["name"]), default=9.0)
        built.append(dict(link=d["sugar"]["link"], density=round(d["search"]["density"], 2), ring=round(best, 2)))
    return built, stop, time.perf_counter() - t0


def _tree_row(name, deposited, built, stop, sec):
    row = dict(glycan=name, deposited=deposited, built=len(built), within_1A=sum(b["ring"] < 1 for b in built),
               seconds=round(sec, 1), stop=stop, steps=[f"{b['link']} {b['ring']}" for b in built])
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


def _tree_total(rows):
    print("all:", dict(glycans=len(rows), deposited=sum(r["deposited"] for r in rows), built=sum(r["built"] for r in rows),
                       within_1A=sum(r["within_1A"] for r in rows)))


def case_trees(a):
    rows = []
    for pid in a.pdbs:
        m = _load_cif(os.path.join(a.data, pid.lower() + ".cif"))
        for T, g in _glycans(m)[:a.most]:
            sm = _around(m, T, g)
            ks, mk = _key(sm), _key(T.model)
            sug = [mk[np.flatnonzero(T.atom_res == r)[0]] for r in g["residues"][1:]]
            refs = []
            for k in sug:
                sel = ks == k
                refs.append((str(sm.resname[sel][0]), dict(zip(sm.name[sel].astype(str), sm.xyz[sel]))))
            eng = _model_map_engine(sm, a.res)(mv.subset(sm, np.flatnonzero(~np.isin(ks, sug))))
            rk = mk[np.flatnonzero(T.atom_res == g["root"])[0]]
            built, stop, sec = _follow(eng, _rindex(eng, rk), refs)
            rows.append(_tree_row(f"{pid} {T.res_name[g['root']]} {rk}", len(sug), built, stop, sec))
    _tree_total(rows)


def case_spiketrees(a):
    """6VXX chain A in EMD-21452 (2.8 A): every glycan taken out at once, then followed from each root in turn."""
    m = chain_model(a.data, "6vxx", "A", ("protein", "sugar"))
    rn = m.resname.astype(str)
    sugar = np.isin(rn, list(SUGARS))
    ks = _key(m)
    refs = []
    for k in sorted(set(ks[sugar].tolist())):
        sel = ks == k
        refs.append((str(rn[sel][0]), dict(zip(m.name[sel].astype(str), m.xyz[sel]))))
    eng = engine(a.data, 21452, 2.8, mv.subset(m, np.flatnonzero(~sugar)), tmp=a.tmp)
    print("map levels (model median, solvent sd):", mb.map_levels(eng), "support", round(mb.support_level(eng), 2), flush=True)
    rows = []
    for T, g in _glycans(m):
        rk = _key(T.model)[np.flatnonzero(T.atom_res == g["root"])[0]]
        built, stop, sec = _follow(eng, _rindex(eng, rk), refs)
        rows.append(_tree_row(f"{T.res_name[g['root']]} {rk}", len(g["residues"]) - 1, built, stop, sec))
    _tree_total(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("case", choices=["mutate", "terminal", "waters", "ions", "glycans", "links", "trees",
                                        "spiketrees", "cistrans", "speed"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--sites", type=int, default=10)
    ap.add_argument("--entry", default="", help="mutate: pdb:emd:resolution[:chain] of --data (default 6cvm:7770:1.9:A)")
    ap.add_argument("--levels", nargs="*", type=float, default=[2.0, 3.0, 4.0, 5.0])
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--pdbs", nargs="*", default=["4BYH", "4BH4", "1E4M", "5AOG", "6IDN", "3QVP", "9EJW", "7YX8", "6Q05"])
    ap.add_argument("--most", type=int, default=3, help="links / trees: the largest glycans per entry")
    ap.add_argument("--res", type=float, default=3.0, help="links / trees: the model map's resolution (A)")
    ap.add_argument("--tmp", default="", help="folder for the engine's saved state (default: a new one under --data's parent)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if not a.tmp:
        import tempfile
        a.tmp = tempfile.mkdtemp(prefix="modelbuild_eval_", dir=os.path.dirname(os.path.abspath(a.data)))
    globals()["case_" + a.case](a)


if __name__ == "__main__":
    main()
