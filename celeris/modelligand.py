# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Ligands and other molecules in Exemplar: any chemical by its PDB Chemical Component
Dictionary code, or from a file (.cif chem_comp, .sdf / .mol, .pdb of one residue), placed into density and refined.

    T = template(prj, "ATP")                      # {name, atoms, el, xyz (ideal, heavy atoms), bonds, rot, source}
    d = place(eng, T, point)                      # a splice: the best pose (conformers x rotations x shifts, polished)
    d = place(eng, T, point, index=1)             # the next distinct pose of the same search

Sources, first found: Celeris's restraint library (its entry's geometry, ideal coordinates made from it by modelbuild.ideal)
when the code is there and no file is given; the CCD entry (the project's models/ccd/<CODE>.cif, fetched from RCSB once:
ligandreport.ccd_file); a file. Hydrogens are left out. A molecule the restraint library does not have is refined
restrained to its own placed geometry (restraints._self_restrain: bonds, angles, its hands and flat rings), so the
ideal coordinates carry its chemistry.

The search: the density near the point that the model does not hold (modelstretch.blob) gives a centre; conformers
(the ideal one and torsion samples of the rotatable bonds - single, not in a ring, not an amide, both atoms with another
heavy neighbour; no internal clash) x random rotations x shifts are scored by the map at the atoms (z, by atomic number)
minus clashes with the model, the best few polished by small rotations / shifts / torsion turns; distinct poses (heavy
atom rmsd >= POSE_DISTINCT_A) kept best first.
"""
from __future__ import annotations

import os
import re

import numpy as np

from . import modelbuild as mb
from . import pathmap

N_CONF, N_ROT, POLISH_TOP, POLISH_ITERS = 40, 400, 12, 250
POSE_DISTINCT_A = 1.5
KEEP_POSES = 5
SHIFT_A, SHIFT_STEP = 1.5, 0.75
Z_OF = {"C": 6, "N": 7, "O": 8, "S": 16, "P": 15, "SE": 34, "F": 9, "CL": 17, "BR": 35, "I": 53, "FE": 26, "MG": 12, "ZN": 30,
        "B": 5, "CU": 29, "MN": 25, "CO": 27, "NI": 28}
CODE_RE = re.compile(r"[A-Za-z0-9]{1,5}")


# ------------------------------------------------------------------------------------------------- templates
def _graph(n: int, bonds) -> list:
    nb = [[] for _ in range(n)]
    for i, j, _o in bonds:
        nb[i].append(j)
        nb[j].append(i)
    return nb


def _in_ring(n: int, bonds) -> set:
    """Bonds (as frozensets) in a ring: removing them leaves their atoms connected."""
    nb = _graph(n, bonds)
    ring = set()
    for i, j, _o in bonds:
        seen, stack = {i}, [i]
        while stack:
            a = stack.pop()
            for b in nb[a]:
                if (a == i and b == j) or b in seen:
                    continue
                seen.add(b)
                stack.append(b)
        if j in seen:
            ring.add(frozenset((i, j)))
    return ring


def rotatable(n: int, el, bonds) -> list:
    """(i, j, moving atoms) per rotatable bond: single, not in a ring, both atoms with another heavy neighbour, not the
    C-N of an amide; the moving side the smaller one."""
    nb = _graph(n, bonds)
    ring = _in_ring(n, bonds)
    order = {frozenset((i, j)): o for i, j, o in bonds}
    out = []
    for i, j, o in bonds:
        if o not in (1, None) or frozenset((i, j)) in ring or len(nb[i]) < 2 or len(nb[j]) < 2:
            continue
        amide = False
        for a, b in ((i, j), (j, i)):
            if el[a] == "C" and el[b] == "N" and any(el[k] == "O" and order.get(frozenset((a, k))) == 2 for k in nb[a]):
                amide = True
        if amide:
            continue
        side, stack = {j}, [j]                       # atoms on j's side
        while stack:
            a = stack.pop()
            for b in nb[a]:
                if b not in side and not (a == j and b == i):
                    side.add(b)
                    stack.append(b)
        if i in side:
            continue
        if len(side) <= n - len(side):                # turn the smaller side about the bond
            out.append((i, j, np.asarray(sorted(side), int)))
        else:
            out.append((j, i, np.asarray(sorted(set(range(n)) - side), int)))
    return out


def _ccd_parse(path: str, name: str | None = None) -> dict:
    from .ligandreport import _cif_categories
    c = _cif_categories(path, ("chem_comp", "chem_comp_atom", "chem_comp_bond"))
    comp = (c.get("chem_comp") or [{}])[0]
    atoms, el, xyz = [], [], []
    leaving, hyd = set(), set()                           # (leaving atoms: OXT, the N-terminal H2 - the polymer link's)
    for a in c["chem_comp_atom"]:
        if name and a.get("comp_id") and a["comp_id"].upper() != name.upper():
            continue
        e = str(a.get("type_symbol", "")).upper()
        nm_ = a.get("atom_id", "").strip('"')
        if str(a.get("pdbx_leaving_atom_flag", "N")).upper() == "Y":
            leaving.add(nm_)
        if e in ("H", "D"):
            hyd.add(nm_)
            continue
        x = None
        for kx, ky, kz in (("pdbx_model_cartn_x_ideal", "pdbx_model_cartn_y_ideal", "pdbx_model_cartn_z_ideal"),
                           ("model_cartn_x", "model_cartn_y", "model_cartn_z"), ("x", "y", "z")):
            try:
                x = [float(a[kx]), float(a[ky]), float(a[kz])]
                break
            except (KeyError, ValueError):
                continue
        if x is None:
            continue
        atoms.append(a.get("atom_id", "").strip('"'))
        el.append(e)
        xyz.append(x)
    ix = {a: k for k, a in enumerate(atoms)}
    ordmap = {"SING": 1, "DOUB": 2, "TRIP": 3, "AROM": 4, "DELO": 4}
    bonds = []
    nterm = cterm = None
    for b in c["chem_comp_bond"]:
        a1, a2 = b.get("atom_id_1", "").strip('"'), b.get("atom_id_2", "").strip('"')
        for u, v in ((a1, a2), (a2, a1)):             # the link atoms: an N bonded to a leaving H, a C to a leaving O
            if v in leaving and v in hyd and u in ix and el[ix[u]] == "N" and nterm is None:
                nterm = u
            if v in leaving and v not in hyd and u in ix and el[ix[u]] == "C" and v in ix and el[ix[v]] == "O":
                cterm = u
        if a1 in ix and a2 in ix:
            o = ordmap.get(str(b.get("value_order", "SING")).upper()[:4], 1)
            if str(b.get("pdbx_aromatic_flag", "N")).upper() == "Y":
                o = 4
            bonds.append((ix[a1], ix[a2], o))
    code = str(comp.get("id") or name or "LIG").strip('"').upper()
    return dict(name=code, atoms=atoms, el=el, xyz=np.asarray(xyz, float), bonds=bonds,
                type=str(comp.get("type", "")).strip('"').upper(), title=str(comp.get("name", "")).strip('"'),
                leaving=sorted(a for a in leaving if a in ix), nterm=nterm, cterm=cterm)


def _sdf_parse(path: str, name: str = "LIG") -> dict:
    """The first molecule of a V2000 .mol / .sdf: heavy atoms named element + count, bonds with their orders."""
    with open(path, encoding="utf-8", errors="replace") as f:
        L = f.read().splitlines()
    na, nbnd = int(L[3][0:3]), int(L[3][3:6])
    atoms, el, xyz, keep = [], [], [], {}
    count = {}
    for k in range(na):
        s = L[4 + k]
        e = s[31:34].strip().upper()
        if e in ("H", "D"):
            continue
        count[e] = count.get(e, 0) + 1
        keep[k] = len(atoms)
        atoms.append(f"{e}{count[e]}")
        el.append(e)
        xyz.append([float(s[0:10]), float(s[10:20]), float(s[20:30])])
    bonds = []
    for k in range(nbnd):
        s = L[4 + na + k]
        i, j, o = int(s[0:3]) - 1, int(s[3:6]) - 1, int(s[6:9])
        if i in keep and j in keep:
            bonds.append((keep[i], keep[j], 4 if o == 4 else o))
    return dict(name=name.upper(), atoms=atoms, el=el, xyz=np.asarray(xyz, float), bonds=bonds, type="NON-POLYMER", title="")


def _smiles(smiles: str, name: str = "LIG", seed: int = 0) -> dict:
    """A molecule from a SMILES string: 3D coordinates by RDKit (installed with Celeris: ETKDG embedding, MMFF
    optimisation, hydrogens then removed), bonds with their orders, atoms named element + count."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError:
        raise ValueError("a SMILES needs RDKit for its 3D coordinates, which is missing from this installation (pip "
                         "install rdkit): give a CCD code or a .sdf / .mol file instead") from None
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        raise ValueError(f"not a SMILES RDKit can read: {smiles}")
    mh = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mh, randomSeed=int(seed)) != 0:
        raise ValueError("RDKit could not make 3D coordinates for this SMILES")
    try:
        AllChem.MMFFOptimizeMolecule(mh, maxIters=500)
    except Exception:                                  # noqa: BLE001 - an embedded geometry is still usable
        pass
    mol = Chem.RemoveHs(mh)
    conf = mol.GetConformer()
    atoms, el, xyz, count = [], [], [], {}
    for a in mol.GetAtoms():
        e = a.GetSymbol().upper()
        count[e] = count.get(e, 0) + 1
        atoms.append(f"{e}{count[e]}")
        el.append(e)
        q = conf.GetAtomPosition(a.GetIdx())
        xyz.append([q.x, q.y, q.z])
    bonds = []
    for b in mol.GetBonds():
        o = b.GetBondTypeAsDouble()
        bonds.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx(), 4 if b.GetIsAromatic() or o == 1.5 else int(o)))
    return dict(name=(name or "LIG").upper(), atoms=atoms, el=el, xyz=np.asarray(xyz, float), bonds=bonds,
                type="NON-POLYMER", title=str(smiles))


def _distance_bonds(el, xyz) -> list:
    from .restraints import COV
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
    cov = np.array([COV.get(e, 1.0) for e in el])
    A = (d < cov[:, None] + cov[None] + 0.45) & (d > 0.4)
    return [(int(i), int(j), None) for i, j in zip(*np.nonzero(np.triu(A, 1)))]


def _library(name: str) -> dict | None:
    from .restraints import monomer_of
    mon = monomer_of(name)
    if mon is None:
        return None
    idl = mb.ideal(name)
    atoms = [a for a, e in zip(mon["atoms"], mon["el"]) if str(e).upper() not in ("H", "D") and a in idl]
    el = [str(e).upper() for a, e in zip(mon["atoms"], mon["el"]) if str(e).upper() not in ("H", "D") and a in idl]
    ix = {a: k for k, a in enumerate(atoms)}
    bonds = [(ix[mon["atoms"][i]], ix[mon["atoms"][j]], None) for i, j, *_ in mon["bonds"]
             if mon["atoms"][i] in ix and mon["atoms"][j] in ix]
    pep = all(a in ix for a in ("N", "CA", "C"))
    return dict(name=name.upper(), atoms=atoms, el=el, xyz=np.asarray([idl[a] for a in atoms], float), bonds=bonds,
                type="L-PEPTIDE LINKING" if pep else "", title="", leaving=[a for a in ("OXT",) if a in ix],
                nterm="N" if pep else None, cterm="C" if pep else None)


def template(prj, code: str = "", path: str = "", name: str = "", fetch: bool = True, log=lambda *a: None,
             smiles: str = "") -> dict:
    """A molecule to place: from a SMILES (RDKit), a file (path: .cif chem_comp / .sdf / .mol / .pdb of one
    residue; name: its residue name, else the file's or LIG), else by its code from the restraint library, else from
    the CCD (fetched once)."""
    from . import ligandreport as lr
    if smiles:
        T = _smiles(smiles, name or "LIG")
        T["source"] = "SMILES (RDKit)"
    elif path:
        p = pathmap.join(prj.root, path)
        if not os.path.isfile(p):
            raise ValueError(f"no file {path}")
        low = p.lower()
        if low.endswith((".sdf", ".mol")):
            T = _sdf_parse(p, name or "LIG")
        elif low.endswith(".cif"):
            T = _ccd_parse(p, None)
            if name:
                T["name"] = name.upper()
        else:
            from . import modelval as mv
            m = mv.read_model(p)
            keep = np.flatnonzero(~np.isin(np.char.upper(np.asarray(m.element).astype(str)), ["H", "D"]))
            el = [str(e).upper() for e in np.asarray(m.element).astype(str)[keep]]
            xyz = np.asarray(m.xyz, float)[keep]
            T = dict(name=(name or str(m.resname[keep[0]])).upper(), atoms=[str(a).strip() for a in np.asarray(m.name)[keep]],
                     el=el, xyz=xyz, bonds=_distance_bonds(el, xyz), type="NON-POLYMER", title="")
        T["source"] = f"file {os.path.basename(p)}"
    else:
        code = str(code or "").strip().upper()
        if not CODE_RE.fullmatch(code):
            raise ValueError("a chemical component code is 1-5 letters / digits (ATP, HEM, STI) or give a file")
        T = _library(code)
        if T is not None:
            from .restraints import user_monomers
            u = (user_monomers().get(code) or {}).get("user")
            T["source"] = f"restraint dictionary {u.get('source') or code}" if u else "Celeris restraint library"
        else:
            p = lr.ccd_file(prj, code, fetch=fetch, log=log) if prj is not None else None
            if not p:
                raise ValueError(f"{code}: not in the restraint library and no Chemical Component Dictionary entry "
                                 "(network, or a wrong code): give a .cif / .sdf file instead")
            T = _ccd_parse(p, code)
            T["source"] = "PDB Chemical Component Dictionary"
    if len(T["atoms"]) < 1:
        raise ValueError("no heavy atoms in the molecule")
    if len(set(T["atoms"])) != len(T["atoms"]):
        raise ValueError("atom names repeat in the molecule")
    T["rot"] = rotatable(len(T["atoms"]), T["el"], T["bonds"])
    T["xyz"] = T["xyz"] - T["xyz"].mean(0)
    return T


# ------------------------------------------------------------------------------------------------- conformers, search
def _turn(X, a, b, mov, ang):
    from .modeltools import _rot
    X = X.copy()
    X[mov] = _rot(X[mov], X[a], X[b] - X[a], ang)
    return X


def _bad_contacts(X, bonds) -> bool:
    n = len(X)
    close = set()
    nb = _graph(n, bonds)
    for i in range(n):
        close.add((i, i))
        for j in nb[i]:
            close.add((i, j))
            for k in nb[j]:
                close.add((i, k))
    d = np.linalg.norm(X[:, None] - X[None], axis=2)
    ii, jj = np.nonzero(d < 2.6)
    return any(i < j and (i, j) not in close for i, j in zip(ii, jj))


def conformers(T: dict, n: int = N_CONF, seed: int = 0) -> list:
    """The ideal coordinates and up to n - 1 torsion samples (30 degree steps) without internal clashes."""
    X0 = T["xyz"]
    out = [X0]
    rot = T["rot"]
    if not rot:
        return out
    g = np.random.default_rng(seed)
    tries = 0
    while len(out) < n and tries < 20 * n:
        tries += 1
        X = X0
        for a, b, mov in rot:
            X = _turn(X, a, b, mov, np.radians(30.0 * g.integers(0, 12)))
        if not _bad_contacts(X, T["bonds"]):
            out.append(X - X.mean(0))
    return out


def _rand_rots(n: int, seed: int = 1) -> np.ndarray:
    g = np.random.default_rng(seed)
    q = g.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def _axes(P: np.ndarray, w=None) -> np.ndarray:
    """Principal axes (columns, largest spread first) of points (weighted)."""
    w = np.ones(len(P)) if w is None else np.asarray(w, float)
    c = (P * w[:, None]).sum(0) / w.sum()
    C = ((P - c) * w[:, None]).T @ (P - c) / w.sum()
    ev, V = np.linalg.eigh(C)
    return V[:, ::-1]


def _aligned_rots(Vb: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Rotations putting the molecule's principal axes on the blob's, the 4 proper sign choices, each also turned about
    the long axis in 30 degree steps (a flat ring system's plane is less sure than its long axis)."""
    from .modelstretch import _rot_axis
    Vc = _axes(X)
    out = []
    for s in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        R = Vb @ np.diag(s) @ Vc.T
        if np.linalg.det(R) < 0:
            R = Vb @ np.diag((s[0], s[1], -s[2])) @ Vc.T
        for a in np.radians(np.arange(0, 180, 30)):
            out.append(_rot_axis(Vb[:, 0], a) @ R)
    return np.asarray(out)


def _score(eng, X: np.ndarray, w: np.ndarray, excl=()) -> np.ndarray:
    """X (poses, n, 3) -> the map z at the atoms weighted by atomic number minus clashes with the model (per atom)."""
    dens = (mb._density(eng, X) * w).sum(-1) / w.sum()
    clash = mb._clash(eng, X, excl).sum(-1) / X.shape[1]
    return dens - 4.0 * clash


def search(eng, T: dict, point, seed: int = 0, link: dict | None = None) -> dict:
    """Distinct poses of the molecule in the density near `point` (A), best first: {poses: [(score, X)], centre}. link
    {anchor (xyz), atom (the molecule's atom index), d0, excl (model rows)}: that atom held d0 from the anchor (a
    covalent bond: a penalty in every score, and starts with it at the anchor pointing into the density)."""
    from . import modelstretch as mst
    w = np.array([Z_OF.get(e, 6) for e in T["el"]], float)
    rad = float(np.max(np.linalg.norm(T["xyz"], axis=1))) if len(T["xyz"]) > 1 else 1.0
    Vb = None
    try:
        B = mst.blob(eng, point, max(6.0, rad + 3.0))
        c = B["centre"]
        if np.linalg.norm(c - np.asarray(point, float)) > max(4.0, rad):
            c = np.asarray(point, float)
        else:
            Vb = _axes(B["points"], B["values"])
    except ValueError:
        c = np.asarray(point, float)
    C = conformers(T, seed=seed)
    excl = list(link["excl"]) if link else []

    def sc_fn(Y):                                                     # (poses, n, 3) -> score
        s_ = _score(eng, Y, w, excl)
        if link:
            s_ = s_ - LINK_W * (np.linalg.norm(Y[:, link["atom"]] - link["anchor"], axis=-1) - link["d0"]) ** 2
        return s_
    R = _rand_rots(N_ROT if len(T["atoms"]) > 1 else 1, seed + 1)
    g1 = np.arange(-SHIFT_A, SHIFT_A + 1e-6, SHIFT_STEP)
    S = np.stack(np.meshgrid(g1, g1, g1, indexing="ij"), -1).reshape(-1, 3)
    S = S[np.linalg.norm(S, axis=1) <= SHIFT_A + 1e-6]
    cand = []
    RC = []                                                           # rotations per conformer: random + blob-aligned
    for ci, X in enumerate(C):
        Rc = R if Vb is None or len(X) < 3 else np.concatenate([R, _aligned_rots(Vb, X)])
        RC.append(Rc)
        Y = np.einsum("rij,nj->rni", Rc, X) + c                       # (rots, n, 3)
        sc = sc_fn(Y)
        best_r = np.argsort(-sc)[:8]
        for rI in best_r:                                             # shifts for the best rotations of each conformer
            Z = Y[rI][None] + S[:, None]
            s2 = sc_fn(Z)
            k = int(np.argmax(s2))
            cand.append((float(s2[k]), ci, int(rI), S[k]))
        if link:                                                      # rooted at the anchor, pointing into the density
            u0 = c - link["anchor"]
            u0 = u0 / (np.linalg.norm(u0) or 1.0)
            dirs = [u0] + [u / np.linalg.norm(u) for u in (u0 + 0.6 * _rand_rots(12, seed + 7)[:, 0])]
            Xr = np.einsum("rij,nj->rni", Rc, X)
            for u in dirs:
                t_abs = link["anchor"] + link["d0"] * u - Xr[:, link["atom"]]          # (rots, 3)
                Z = Xr + t_abs[:, None]
                s3 = sc_fn(Z)
                for rI in np.argsort(-s3)[:3]:
                    cand.append((float(s3[rI]), ci, int(rI), t_abs[rI] - c))
    cand.sort(key=lambda t: -t[0])
    rng = np.random.default_rng(seed + 2)
    polished = []
    for s0, ci, rI, sh in cand[:POLISH_TOP]:
        X = C[ci]
        Rm, t = RC[ci][rI], c + sh
        cur = X @ Rm.T + t
        best = float(sc_fn(cur[None])[0])
        Xin = X.copy()
        for it in range(POLISH_ITERS):
            step = 1.0 if it < POLISH_ITERS // 2 else 0.4
            Xn = Xin
            if T["rot"] and rng.random() < 0.4:
                a, b, mov = T["rot"][rng.integers(len(T["rot"]))]
                Xn = _turn(Xin, a, b, mov, np.radians(rng.normal() * 20 * step))
                if _bad_contacts(Xn, T["bonds"]):
                    continue
            from .modelstretch import _rot_axis
            dR = _rot_axis(rng.normal(size=3), np.radians(rng.normal() * 6 * step))
            Rn, tn = dR @ Rm, t + rng.normal(size=3) * 0.3 * step
            mu = Xn.mean(0)
            Y = (Xn - mu) @ Rn.T + tn
            s = float(sc_fn(Y[None])[0])
            if s > best:
                best, Xin, Rm, t = s, Xn - mu, Rn, tn
        polished.append((best, Xin @ Rm.T + t))
    polished.sort(key=lambda p: -p[0])
    keep = []
    for s, Y in polished:
        if all(np.sqrt(((Y - Z) ** 2).sum(1).mean()) >= POSE_DISTINCT_A for _, Z in keep):
            keep.append((s, Y))
        if len(keep) >= KEEP_POSES:
            break
    return dict(poses=keep, centre=c, conformers=len(C), rotations=len(R), rotatable=len(T["rot"]))


# ------------------------------------------------------------------------------------------------- the splice
def _chain_for(eng, xyz: np.ndarray) -> str:
    """The chain of the polymer atom nearest the molecule (ligands are numbered after it), else the next free ID."""
    from scipy.spatial import cKDTree
    from . import modelstretch as mst
    names = np.asarray(eng.T.res_name).astype(str)
    poly = np.flatnonzero(np.isin(names[np.asarray(eng.T.atom_res)], mb.AMINO))
    if len(poly):
        d, i = cKDTree(eng.x[poly]).query(xyz.mean(0))
        if d < 12.0:
            return str(eng.model.chain[poly[i]])
    return mst._free_chain(eng)


def without_leaving(T: dict, atom: str) -> dict:
    """The template without its leaving atoms bonded to `atom` (a covalent bond replaces them: PMS's O3S at its S)."""
    ix = {a: k for k, a in enumerate(T["atoms"])}
    k0 = ix[atom]
    drop = {j if i == k0 else i for i, j, _o in T["bonds"] if k0 in (i, j)} & {ix[a] for a in T.get("leaving", []) if a in ix}
    keep = [k for k in range(len(T["atoms"])) if k not in drop]
    re_ = {k: n for n, k in enumerate(keep)}
    U = dict(T, atoms=[T["atoms"][k] for k in keep], el=[T["el"][k] for k in keep], xyz=T["xyz"][keep] - T["xyz"][keep].mean(0),
             bonds=[(re_[i], re_[j], o) for i, j, o in T["bonds"] if i in re_ and j in re_],
             leaving=[a for a in T.get("leaving", []) if ix.get(a) not in drop])
    U["rot"] = rotatable(len(U["atoms"]), U["el"], U["bonds"])
    return U


def place(eng, T: dict, point, index: int = 0, chain: str | None = None, link=None) -> dict:
    """A splice (appended residue) of the molecule at the index-th distinct pose near `point` (A); the search is kept
    on the engine for the next index. link (residue, its atom, the molecule's atom): bonded there - the molecule's
    leaving atoms on that atom dropped, the bond (restraints' covalent link length) held in the search, then restrained."""
    from .restraints import link_length
    L = None
    if link:
        r_, a_name, l_name = int(link[0]), str(link[1]).strip(), str(link[2]).strip()
        at = eng.T.res_atoms[r_]
        if a_name not in at:
            raise ValueError(f"{eng.T.res_name[r_]} has no atom {a_name}")
        if l_name not in T["atoms"]:
            raise ValueError(f"{T['name']} has no atom {l_name} (its atoms: {', '.join(T['atoms'][:20])})")
        T = without_leaving(T, l_name)
        k_ = T["atoms"].index(l_name)
        anchor = eng.x[at[a_name]]
        # (the length the refinement then restrains: restraints.link_length - P / S to O / N, a carbonyl carbon)
        d0 = link_length(list(T["el"]) + [str(eng.T.el[at[a_name]])], k_, len(T["atoms"]), np.vstack([T["xyz"], anchor[None]]),
                         {(int(b[0]), int(b[1])) for b in T["bonds"]})
        # (clashes counted with every other atom, the residue's own too: only the anchor is exempt - with its bonded
        #  neighbours exempt the molecule settled on the residue's own density, 1.9 - 4.5 A off)
        L = dict(anchor=anchor, atom=k_, d0=float(d0), excl=[int(at[a_name])])
        chain = chain or str(eng.model.chain[at[a_name]])
        if point is None:
            point = anchor
    key = (T["name"], len(T["atoms"]), tuple(np.round(np.asarray(point, float), 1)), int(eng.T.n), tuple(link or ()))
    c = getattr(eng, "_ligand_search", None)
    if c is None or c[0] != key:
        c = (key, search(eng, T, point, link=L))
        eng._ligand_search = c
    S = c[1]
    if not S["poses"]:
        raise ValueError("no pose of the molecule fits here")
    k = int(index) % len(S["poses"])
    score, Y = S["poses"][k]
    ch = chain or _chain_for(eng, Y)
    num = mb._next_number(eng, ch)
    new = mb._make(T["atoms"], T["el"], Y, T["name"], ch, num, 30.0, het=True)
    r0 = eng.nres
    lk = "" if not L else f", bonded to {eng.T.res_name[int(link[0])]} {link[1]} by {link[2]} " \
        f"({np.linalg.norm(Y[L['atom']] - L['anchor']):.2f} A)"
    return dict(a0=int(eng.T.n), n_old=0, new=new, residue=r0, residues=[r0], neighbours=[int(link[0])] if L else [],
                what=f"place {T['name']} ({len(T['atoms'])} atoms, {T.get('source', '')}) as {ch} {num}{lk}",
                search=dict(pose=k + 1, poses=len(S["poses"]), score=round(score, 3),
                            scores=[round(p[0], 3) for p in S["poses"]], conformers=S["conformers"],
                            rotatable=S["rotatable"], density=round(score, 2)))


# ------------------------------------------------------------------------------------------------- residues replaced
LINK_W = 4.0                      # replace_residues: weight of the links' (C - N 1.33 A) deviation in the fit


def _ca_of(T: dict, end: str) -> int | None:
    """The carbon bonded to a link atom that is not a carbonyl / the other link: the end's alpha carbon."""
    ix = {a: k for k, a in enumerate(T["atoms"])}
    k = ix.get(T.get(end))
    if k is None:
        return None
    for i, j, _o in T["bonds"]:
        o_ = j if i == k else i if j == k else None
        if o_ is not None and T["el"][o_] == "C" and T["atoms"][o_] not in (T.get("nterm"), T.get("cterm")):
            return o_
    return None


def replace_residues(eng, r1: int, r2: int, T: dict) -> dict:
    """Residues r1 .. r2 of one chain replaced by one polymer-linking molecule (a modified amino acid for one residue, a
    chromophore such as GFP's CRO for three): the template's N-terminal N / alpha carbon and C-terminal C / alpha carbon
    superposed on r1's N, CA and r2's CA, C (one residue: N, CA, C), then fitted to the map with its links to the
    neighbours held (C - N 1.33 A), leaving atoms dropped (OXT kept at the chain's end); numbered as the middle residue."""
    from . import superpose as sp
    from .modelstretch import _rot_axis
    r1, r2 = int(min(r1, r2)), int(max(r1, r2))
    ch = np.asarray(eng.model.chain).astype(str)[eng.res_start]
    if len(set(ch[r1:r2 + 1])) != 1:
        raise ValueError("the residues to replace are of one chain")
    if not (T.get("nterm") and T.get("cterm")):
        raise ValueError(f"{T['name']} is not a polymer-linking residue (no N- and C-terminal link atoms in its entry): "
                         "place it as a ligand instead")
    ix = {a: k for k, a in enumerate(T["atoms"])}
    last = r2 + 1 >= eng.nres or ch[r2 + 1] != ch[r2] or not mb._bonded(eng, r2, +1)
    keep = [k for k, a in enumerate(T["atoms"]) if not (a in T.get("leaving", []) and not (last and a == "OXT"))]
    at1, at2 = eng.T.res_atoms[r1], eng.T.res_atoms[r2]
    if r1 == r2 and all(a in ix for a in ("N", "CA", "C")):
        src = [ix["N"], ix["CA"], ix["C"]] + ([ix["CB"]] if "CB" in ix and "CB" in at1 else [])
        dst = [at1["N"], at1["CA"], at1["C"]] + ([at1["CB"]] if "CB" in ix and "CB" in at1 else [])
    else:
        ca_n, ca_c = _ca_of(T, "nterm"), _ca_of(T, "cterm")
        if ca_n is None or ca_c is None or not {"N", "CA"} <= set(at1) or not {"CA", "C"} <= set(at2):
            raise ValueError(f"cannot line {T['name']} up on the residues' backbone")
        src = [ix[T["nterm"]], ca_n, ca_c, ix[T["cterm"]]]
        dst = [at1["N"], at1["CA"], at2["CA"], at2["C"]]
    R, t, _ = sp.kabsch(eng.x[dst], T["xyz"][src])
    X0 = T["xyz"][keep] @ R.T + t
    K = {T["atoms"][k]: i for i, k in enumerate(keep)}
    nt, ct = K[T["nterm"]], K[T["cterm"]]
    prev_c = eng.x[eng.T.res_atoms[r1 - 1]["C"]] if r1 > 0 and mb._bonded(eng, r1, -1) and "C" in eng.T.res_atoms[r1 - 1] else None
    next_n = eng.x[eng.T.res_atoms[r2 + 1]["N"]] if not last and "N" in eng.T.res_atoms[r2 + 1] else None
    old_rows = np.concatenate([mb._res_rows(eng, r) for r in range(r1, r2 + 1)])
    excl = list(old_rows) + ([eng.T.res_atoms[r1 - 1]["C"]] if prev_c is not None else []) + \
        ([eng.T.res_atoms[r2 + 1]["N"]] if next_n is not None else [])
    el = [T["el"][k] for k in keep]
    w = np.array([Z_OF.get(e, 6) for e in el], float)
    sub = dict(atoms=[T["atoms"][k] for k in keep], el=el, bonds=[(K[T["atoms"][i]], K[T["atoms"][j]], o)
                                                                 for i, j, o in T["bonds"] if i in keep and j in keep])
    rot = rotatable(len(keep), el, sub["bonds"])

    def score(X):
        s = float(_score(eng, X[None], w, excl)[0])
        pen = 0.0
        if prev_c is not None:
            pen += (np.linalg.norm(X[nt] - prev_c) - 1.33) ** 2
        if next_n is not None:
            pen += (np.linalg.norm(X[ct] - next_n) - 1.33) ** 2
        return s - LINK_W * pen
    rng = np.random.default_rng(0)
    best, cur = score(X0), X0
    for it in range(400):                              # small rigid moves and torsion turns, kept when better
        step = 1.0 if it < 200 else 0.4
        Xn = cur
        if rot and rng.random() < 0.5:
            a, b, mov = rot[rng.integers(len(rot))]
            Xn = _turn(Xn, a, b, mov, np.radians(rng.normal() * 25 * step))
            if _bad_contacts(Xn, sub["bonds"]):
                continue
        mu = Xn.mean(0)
        Xn = (Xn - mu) @ _rot_axis(rng.normal(size=3), np.radians(rng.normal() * 4 * step)).T + mu + rng.normal(size=3) * 0.2 * step
        sc = score(Xn)
        if sc > best:
            best, cur = sc, Xn
    nums = [str(eng.model.resseq[eng.res_start[r]]).strip() for r in range(r1, r2 + 1)]
    num = nums[len(nums) // 2]
    new = mb._make(sub["atoms"], el, cur, T["name"], str(ch[r1]), num, float(np.mean(eng.b[old_rows])), het=True)
    a0 = int(mb._res_rows(eng, r1)[0])
    a1 = int(mb._res_rows(eng, r2)[-1]) + 1
    names = np.asarray(eng.T.res_name).astype(str)
    was = " ".join(f"{names[r]}{n_}" for r, n_ in zip(range(r1, r2 + 1), nums))
    return dict(a0=a0, n_old=a1 - a0, new=new, residue=r1, residues=[r1], neighbours=[x for x in (r1 - 1, r1 + 1) if 0 <= x < eng.nres],
                what=f"replace {was} by {T['name']} {ch[r1]}{num}",
                search=dict(score=round(best, 3), link_n=None if prev_c is None else round(float(np.linalg.norm(cur[nt] - prev_c)), 2),
                            link_c=None if next_n is None else round(float(np.linalg.norm(cur[ct] - next_n)), 2)))
