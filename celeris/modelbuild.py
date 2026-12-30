# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Building on a model being edited (the Refine model page's Edit tab, modelzone.ZoneEngine): tools that add, remove or
rename atoms. Each makes the new rows of the model (a "splice": atoms a0 .. a0 + n_old replaced), the engine rebuilds its
restraints (restraints.build), and the change is open until Accept (Reject takes it back); most then refine the place in a
live refinement, which Accept keeps together with the change (one undo).

    mutate(eng, r, "TRP")          the residue becomes another amino acid: backbone kept, the side chain from the library's
                                   geometry, its best rotamer by the density (modeltools.rotamer_options), then refined
    add_terminal(eng, r)           an alanine after a C terminus / before an N terminus: psi / phi / psi on a grid scored by
                                   the density, the Top8000 Ramachandran probability and clashes, then refined (after
                                   the terminal-residue building of Emsley et al. 2010; here a grid, clashes scored too)
    delete_residue / delete_side_chain / cis_trans(eng, r)
    add_sugar(eng, r)              NAG on an Asn ND2, or the next sugar on a sugar (NAG / BMA / MAN with the standard links:
                                   NAG-ASN, beta 1-4, alpha 1-3 / 1-6), two link torsions on a grid scored by the density
    find_waters(eng)               peaks of the map above a level, 2.4-3.4 A from an N / O, no atom closer than 2.4 A
    add_atoms(eng, kind, points)   waters or ions (MG NA CA ZN CL) at points, tethered by the restraints

`ideal` uses pre-minimised coordinates for the standard amino acids. Other library residues are minimised from
seeded random starts and cached.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
from . import pathmap

AMINO = ("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
         "THR", "TRP", "TYR", "VAL")
IONS = {"MG": "MG", "NA": "NA", "CA": "CA", "ZN": "ZN", "CL": "CL", "K": "K", "MN": "MN", "FE": "FE", "FE2": "FE",
        "CU": "CU", "CU1": "CU", "NI": "NI", "CO": "CO", "CD": "CD", "HG": "HG", "BR": "BR", "IOD": "I"}
# (residue name: element, the PDB's single-atom ion codes - those with electron scattering factors in modelval.SCATTERING)
BACKBONE = ("N", "CA", "C", "O", "OXT")
CLASH_A = 2.9                    # building searches: heavy atoms closer than this to another one are penalised
WATER_MIN_A, WATER_MAX_A = 2.4, 3.4
SITE_ANY_MIN, SITE_POLAR_MAX, SITE_MAX = 2.0, 4.0, 3000      # find_waters' candidate list for the page's sliders
NOT_WATER_A = 1.0                 # a site within this of a point the user dismissed (eng.not_water, op not_water) is not a water


# ------------------------------------------------------------------------------------------------- geometry helpers
def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def place(a, b, c, bond: float, angle_deg: float, torsion_deg) -> np.ndarray:
    """NeRF: the atom d with |cd| = bond, angle b-c-d, torsion a-b-c-d (torsion may be an array: one d per value)."""
    a, b, c = (np.asarray(p, np.float64) for p in (a, b, c))
    t = np.radians(np.asarray(torsion_deg, np.float64))
    th = math.radians(angle_deg)
    bc = _unit(c - b)
    n = _unit(np.cross(b - a, bc))
    m = np.cross(n, bc)
    d2 = np.stack([-bond * math.cos(th) * np.ones_like(t), bond * math.sin(th) * np.cos(t), bond * math.sin(th) * np.sin(t)], -1)
    return c + d2[..., :1] * bc + d2[..., 1:2] * m + d2[..., 2:3] * n


def dihedral(p0, p1, p2, p3) -> np.ndarray:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - (b0 * b1n).sum(-1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdims=True) * b1n
    return np.degrees(np.arctan2((np.cross(b1n, v) * w).sum(-1), (v * w).sum(-1)))


def kabsch(P, Q):
    """R, t with R @ P_i + t ~ Q_i (least squares)."""
    P, Q = np.asarray(P, np.float64), np.asarray(Q, np.float64)
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


# ------------------------------------------------------------------------------------------------- ideal residues
def _lib_atoms(name: str):
    from . import restraints as rs
    mon = rs.library()["monomers"].get(name)
    if mon is None:
        raise ValueError(f"{name} is not in the restraint library")
    keep = [k for k, e in enumerate(mon["el"]) if e not in ("H", "D")]
    return mon, [mon["atoms"][k] for k in keep], [mon["el"][k] for k in keep]


@lru_cache(maxsize=1)
def _amino_ideals():
    # The restraints alone allow either hand for the LEU and VAL methyl labels.
    # Freeze the CPU minima with IUPAC branch numbering, independent of the optimiser.
    import json
    from pathlib import Path
    from . import restraints as rs
    return json.loads((Path(rs._DATA) / "aa_templates.json").read_text(encoding="utf-8"))


# a nucleotide's phosphate (P, O5', OP1, OP2): (O5' - P) . (OP1 - P) x (OP2 - P) < 0 in the PDB's naming of
# chain-internal phosphates (1EHZ 75 of 76, 1BNA 22 of 22), > 0 for a 5'-terminal phosphate that carries OP3 (14 of 15
# RNA 5' ends in 1EHZ, 4TNA, 5JUP, 6UGG, 1FIR, 1GID, 3D0U, 3L0U, 1EVV - 1EVV's the exception; no DNA 5' end checked)
PHOSPHATE_NAMES = ("P", "O5'", "OP1", "OP2")


def _pdb_names(names, x) -> np.ndarray:
    """A minimised ideal residue's coordinates with OP1 / OP2 under the PDB's names (the terminal convention when the
    residue has OP3). The restraints hold either way round, so a minimisation from random starts ends in one or the
    other, not the same one on every machine (the standard amino acids are frozen in aa_templates.json)."""
    x = np.array(x, np.float64)
    at = {a: k for k, a in enumerate(names)}
    if all(a in at for a in PHOSPHATE_NAMES):
        p, o5, a, b = (at[k] for k in PHOSPHATE_NAMES)
        sign = -1.0 if "OP3" in at else 1.0
        if sign * np.dot(x[o5] - x[p], np.cross(x[a] - x[p], x[b] - x[p])) > 0:
            x[[a, b]] = x[[b, a]]
    return x


# (centre, neighbour, first, second): (neighbour - centre) . (first - centre) x (second - centre) < 0 in the PDB's naming
PAIR_NAMES = {"LEU": ("CG", "CB", "CD1", "CD2"), "VAL": ("CB", "CA", "CG1", "CG2")}


def pdb_pair_names(model, skip=()):
    """(model, [residues changed]): a model's Leu, Val, Arg and phosphates with their like atoms under the PDB's names
    (_pdb_names), by exchanging the two atoms' positions, B and occupancy; the model itself when nothing is to be
    changed. Only a clear case (a volume above 1 A^3 of ~2.6; NH2 0.4 A nearer to CD than NH1); residues with alternate
    conformers, with a user's bond (model.links: it names the atom) and those in skip ((chain, number) pairs) are left
    as they are."""
    import copy
    from . import restraints
    nm, rn = (np.char.strip(np.asarray(a).astype(str)) for a in (model.name, model.resname))
    ch, rs = np.asarray(model.chain).astype(str), np.asarray(model.resseq).astype(str)
    alt = np.char.strip(np.asarray(model.altloc).astype(str))
    # Match the restraint builder's spelling without changing the input labels.
    for k in np.flatnonzero(np.isin(nm, ("O1P", "O2P", "O3P", "O5*"))):
        nm[k] = restraints.atom_name(nm[k], restraints.monomer_of(rn[k]))
    used = {a for q in (*PAIR_NAMES.values(), PHOSPHATE_NAMES) for a in q} | {"OP3", "CD", "NH1", "NH2"}
    skip, res, dropped = {(str(a), str(b)) for a, b in skip}, {}, set()
    skip |= {tuple(str(k).rsplit(":", 2)[:2]) for link in getattr(model, "links", None) or () for k in link[:2]}
    skip.update((ch[k], rs[k]) for k in np.flatnonzero(alt != ""))
    for k in np.flatnonzero(np.isin(nm, sorted(used))):
        key = (ch[k], rs[k], rn[k])
        if key[:2] in skip:
            continue
        at = res.setdefault(key, {})
        if nm[k] in at:
            dropped.add(key)
        at[nm[k]] = k
    x, swap, changed = np.asarray(model.xyz, np.float64), [], []
    for key, at in res.items():
        if key in dropped:
            continue
        n0 = len(swap)
        for q in (PAIR_NAMES.get(key[2]), PHOSPHATE_NAMES):
            if q and all(a in at for a in q):
                c, n, a, b = (at[k] for k in q)
                sign = -1.0 if q == PHOSPHATE_NAMES and "OP3" in at else 1.0
                if sign * np.dot(x[n] - x[c], np.cross(x[a] - x[c], x[b] - x[c])) > 1.0:
                    swap.append((a, b))
        if key[2] == "ARG" and all(a in at for a in ("CD", "NH1", "NH2")):
            d, a, b = (at[k] for k in ("CD", "NH1", "NH2"))
            if np.linalg.norm(x[d] - x[a]) > np.linalg.norm(x[d] - x[b]) + 0.4:
                swap.append((a, b))
        if len(swap) > n0:
            changed.append(f"{key[0]}:{key[1]} {key[2]}")
    if not swap:
        return model, []
    a, b = np.array(swap).T
    out = copy.copy(model)
    for f in ("xyz", "b", "occ"):
        v = np.array(getattr(model, f))
        v[np.r_[a, b]] = v[np.r_[b, a]]
        setattr(out, f, v)
    return out, changed


@lru_cache(maxsize=64)
def _ideal(name: str, starts: int, seed: int, sigma_scale: float = 1.0):
    from . import modelrefine as mr
    from . import modelval as mv
    from . import restraints as rs
    mon, names, els = _lib_atoms(name)
    if name in AMINO and name not in rs.user_monomers():
        d = _amino_ideals()[name]
        # Keep the original minimum's coordinate order (LEU has CD2 before CD1).
        names = [row[0] for row in d["atoms"]]
        els = [mon["el"][mon["ix"][a]] for a in names]
        x = np.array([row[1:] for row in d["atoms"]], np.float32)
        e = d["energy"]
        if sigma_scale != 1.0:  # only the energy metadata depends on the job's sigmas
            with rs.using_sigma_scale(sigma_scale):
                en = mr.Energy(rs.build(_make(names, els, x, name, "Z", 1, 30)), torch.device("cpu"))
                xr = torch.from_numpy(x)
                en.refresh(xr)
                e = float(en.geom(xr))
        return names, els, x.astype(np.float64), e
    n = len(names)
    g = np.random.default_rng(seed)
    best = None
    for s in range(starts):
        x = g.normal(size=(n, 3)) * 2.0
        m = mv.Model(xyz=x, element=np.array(els, str), b=np.full(n, 30.0), occ=np.ones(n), name=np.array(names, str),
                     resname=np.array([name] * n, str), chain=np.array(["Z"] * n, str), resseq=np.array(["1"] * n, str),
                     het=np.zeros(n, bool))
        T = rs.build(m)
        en = mr.Energy(T, torch.device("cpu"))
        xr = mr.lbfgs(en, x.astype(np.float32), None, 0.0, 200)
        with torch.no_grad():
            en.refresh(xr)
            e = float(en.geom(xr))
        if best is None or e < best[0]:
            best = (e, xr.numpy().astype(np.float64))
        if s >= 1 and best[0] < 0.5 * n:      # two starts agree on a low energy: good enough
            break
    return names, els, _pdb_names(names, best[1]), best[0]


def _cache_path() -> str | None:
    """The ideal residues' disk cache: CELERIS_CACHE_DIR, else XDG_CACHE_HOME / ~/.cache, celeris/ideal_v2_<library>.json,
    the library's size and mtime in the name (a new library makes a new file). None: no cache folder can be made."""
    import os
    from . import restraints as rs
    lib = os.path.join(rs._DATA, "monomers.json.gz")
    try:
        st = os.stat(lib)
        d = os.environ.get("CELERIS_CACHE_DIR") or os.path.join(
            os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "celeris")
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, f"ideal_v2_{st.st_size}_{int(st.st_mtime)}.json")
    except OSError:
        return None


_DISK: dict | None = None


def _ideal_cached(name: str):
    """_ideal(name, 6, 7) through a disk cache: minimising a residue from random starts takes 1 - 4 s on the CPU per
    residue type (20 amino acids ~75 s on a 32-thread workstation), the same result every time (fixed seed)."""
    import json
    import os
    global _DISK
    if name in AMINO:  # never read a machine-local minimum for a standard residue
        from . import restraints as rs
        names, els, x, e = _ideal(name, 6, 7, rs.SIGMA_SCALE)
        return names, els, x.copy(), e
    path = _cache_path()
    if _DISK is None:
        _DISK = {}
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    _DISK = json.load(f)
            except (OSError, ValueError):
                _DISK = {}
    if name in _DISK:
        d = _DISK[name]
        return d["names"], d["els"], _pdb_names(d["names"], d["x"]), float(d["e"])      # (files written before)
    names, els, x, e = _ideal(name, 6, 7)
    _DISK[name] = dict(names=list(names), els=list(els), x=np.asarray(x).tolist(), e=float(e))
    if path:
        try:
            if os.path.exists(path):                  # another process's residues kept
                with open(path, encoding="utf-8") as f:
                    _DISK = {**json.load(f), **_DISK}
        except (OSError, ValueError):
            pass
        try:
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(_DISK, f)
            pathmap.replace(tmp, path)
        except OSError:
            pass
    return names, els, x, e


def _ideal_user(name: str, mon: dict):
    """A user dictionary's ideal residue (restraints.register_monomers): its file's coordinates when it has them for every
    heavy atom, else minimised from its restraints (kept with the entry, never in the disk cache: a code's user entry
    is not the library's)."""
    if mon.get("_ideal_x") is None:
        names = list(mon["atoms"])
        els = list(mon["el"])
        if mon.get("ideal"):
            x = np.asarray([mon["ideal"][a] for a in names], np.float64)
            e = 0.0
        else:
            names, els, x, e = _ideal.__wrapped__(name, 6, 7)
        mon["_ideal_x"] = (list(names), list(els), np.asarray(x, np.float64), float(e))
    return mon["_ideal_x"]


def ideal(name: str) -> dict:
    """{atom name: coordinates} of one residue from the library's restraints (heavy atoms, OXT left out; sugars keep O1),
    with "_elements" and "_energy". A user dictionary of that code (ligandcif.py) gives its own."""
    from . import restraints as rs
    u = rs.user_monomers().get(name)
    names, els, x, e = _ideal_user(name, u) if u is not None else _ideal_cached(name)
    out = {a: x[k] for k, a in enumerate(names) if a != "OXT"}
    out["_elements"] = {a: el for a, el in zip(names, els)}
    out["_energy"] = e
    return out


# ------------------------------------------------------------------------------------------------- the engine's model
def _res_rows(eng, r: int) -> np.ndarray:
    return np.flatnonzero(eng.T.atom_res == r)


def _rows_model(eng, idx):
    from . import modelval as mv
    from .modelzone import cat_models  # noqa: F401 - the same field handling
    m = eng.edited_model(np.float64)
    return mv.subset(m, np.asarray(idx, np.int64))


def _make(names, els, xyz, resname, chain, resseq, b, het=False):
    from . import modelval as mv
    n = len(names)
    return mv.Model(xyz=np.asarray(xyz, np.float64).reshape(-1, 3), element=np.array(els, str), b=np.full(n, float(b)),
                    occ=np.ones(n), name=np.array(names, str), resname=np.array([resname] * n, str),
                    chain=np.array([chain] * n, str), resseq=np.array([str(resseq)] * n, str), het=np.full(n, bool(het)))


def _density(eng, P) -> np.ndarray:
    """The map (z-scored as the refinement sees it) at points (..., 3) A."""
    P = np.asarray(P, np.float64)
    sh = P.shape[:-1]
    if hasattr(eng, "cover"):                    # (points past the map level's box: the level built again over them)
        from .modelzone import LEVEL_POINT_A
        eng.cover(P, LEVEL_POINT_A)
    with torch.no_grad():
        v = eng.level.rho(torch.as_tensor(P.reshape(-1, 3), dtype=torch.float32, device=eng.dev))
    return v.cpu().numpy().reshape(sh).astype(np.float64)


def _clash(eng, P, exclude_atoms=(), limit: float = CLASH_A) -> np.ndarray:
    """sum over the points of (limit - distance to the nearest model atom)^2 where closer (..., 3) -> (...)."""
    from scipy.spatial import cKDTree
    keep = np.ones(eng.T.n, bool)
    keep[np.asarray(list(exclude_atoms), np.int64)] = False
    tree = cKDTree(eng.x[keep])
    P = np.asarray(P, np.float64)
    d, _ = tree.query(P.reshape(-1, 3))
    d = d.reshape(P.shape[:-1])
    return np.clip(limit - d, 0, None) ** 2


def _rama_logp(phi, psi, cls="general") -> np.ndarray:
    from . import restraints as rs
    g = rs.grids()[f"rama_{cls}"][2]
    v = rs._interp_periodic(torch.as_tensor(np.asarray(g), dtype=torch.float32), np.array([-180.0, -180.0]), np.array([180.0, 180.0]),
                            torch.as_tensor(np.stack([np.ravel(phi), np.ravel(psi)], 1), dtype=torch.float32))
    return np.log(np.clip(v.numpy().astype(np.float64), 1e-4, None)).reshape(np.shape(phi))


def chain_numbers(eng, chain: str) -> set:
    m = eng.model
    return set(m.resseq[m.chain.astype(str) == chain].astype(str).tolist())


def _next_number(eng, chain: str, start: int | None = None) -> str:
    used = chain_numbers(eng, chain)
    ints = [int(s) for s in used if s.lstrip("-").isdigit()]
    k = (max(ints) + 1 if ints else 1) if start is None else start
    while str(k) in used:
        k += 1
    return str(k)


def _residue_info(eng, r: int) -> dict:
    a = _res_rows(eng, r)
    m = eng.model
    return dict(rows=a, a0=int(a[0]), n=len(a), name=str(eng.T.res_name[r]), chain=str(m.chain[a[0]]), num=str(m.resseq[a[0]]),
                at=eng.T.res_atoms[r], b=float(np.mean(eng.b[a])) if len(a) else 30.0, het=bool(m.het[a[0]]))


# ------------------------------------------------------------------------------------------------- mutate, side chains
def mutate(eng, r: int, to: str) -> dict:
    """Residue r as `to`: N, CA, C, O (OXT) kept, the side chain from the ideal residue superposed on N, CA, C (and CB);
    then (the caller) its best rotamer and a refinement. Returns {a0, n_old, new, residue, what}."""
    to = to.upper()
    if to not in AMINO:
        raise ValueError(f"{to}: one of {', '.join(AMINO)}")
    R = _residue_info(eng, r)
    at = R["at"]
    if not {"N", "CA", "C"} <= set(at):
        raise ValueError(f"{R['name']} {R['num']} has no N, CA, C: not an amino acid")
    idl = ideal(to)
    keys = [k for k in ("N", "CA", "C", "CB") if k in idl and k in at and (k != "CB" or R["name"] != "GLY")]
    P = np.array([idl[k] for k in keys])
    Q = np.array([eng.x[at[k]] for k in keys])
    Rm, t = kabsch(P, Q)
    names, els, xyz = [], [], []
    for a in [a for a in idl if not a.startswith("_")]:
        names.append(a)
        els.append(idl["_elements"][a])
        xyz.append(eng.x[at[a]] if a in BACKBONE and a in at else Rm @ idl[a] + t)
    if "OXT" in at:
        names.append("OXT")
        els.append("O")
        xyz.append(eng.x[at["OXT"]])
    new = _make(names, els, xyz, to, R["chain"], R["num"], R["b"], R["het"])
    bb = {a: k for k, a in enumerate(names)}
    for a in BACKBONE:                         # the backbone keeps its B
        if a in at and a in bb:
            new.b[bb[a]] = eng.b[at[a]]
    return dict(a0=R["a0"], n_old=R["n"], new=new, residue=r, what=f"mutate {R['name']} {R['chain']}{R['num']} to {to}")


# ------------------------------------------------------------------------------------------------- register (align and mutate)
REG_RADII = (2.5, 3.5, 4.5, 5.5, 6.5)            # A from the C-alpha: the side-chain profile's shells
REG_CONE_DEG = 35.0                               # its cone about C-alpha -> C-beta (side chains bend)
REG_SHIFTS = 4                                    # offsets scanned: -4 .. +4
REG_NULL = 200                                    # shuffled sequences for the scan's z


@__import__("functools").lru_cache(maxsize=None)
def _reach(name: str) -> float:
    """How far the residue type's side chain reaches from its C-alpha (A; the library's ideal geometry): 0 for Gly."""
    if name == "GLY":
        return 0.0
    try:
        idl = ideal(name)
    except Exception:                                # noqa: BLE001 - not in the library: a medium side chain
        return 3.5
    ca = np.asarray(idl["CA"], np.float64)
    d = [float(np.linalg.norm(np.asarray(idl[a], np.float64) - ca)) for a in idl if not a.startswith("_") and a not in BACKBONE and a != "CA"]
    return max(d) if d else 1.5


def _cone_dirs(n: int = 16, deg: float = REG_CONE_DEG) -> np.ndarray:
    """n unit vectors about +z within deg (one on the axis), as a fixed pattern."""
    out = [np.array([0.0, 0.0, 1.0])]
    for k in range(n - 1):
        t, f = np.radians(deg) * (0.5 + 0.5 * (k % 2)), 2 * np.pi * k / (n - 1)
        out.append(np.array([np.sin(t) * np.cos(f), np.sin(t) * np.sin(f), np.cos(t)]))
    return np.array(out)


def _register_profiles(eng, rr: np.ndarray) -> np.ndarray:
    """Per residue the map (z, as the refinement reads it) in shells about its C-alpha along C-alpha -> ideal C-beta: the
    largest value over a cone at each of REG_RADII (L, len(REG_RADII)); NaN for a residue without N, CA, C."""
    D = _cone_dirs()
    out = np.full((len(rr), len(REG_RADII)), np.nan)
    pts, ok = [], []
    for k, r in enumerate(rr):
        at = eng.T.res_atoms[int(r)]
        if not {"N", "CA", "C"} <= set(at):
            continue
        n_, ca, c_ = (np.asarray(eng.x[at[a]], np.float64) for a in ("N", "CA", "C"))
        b, c = ca - n_, c_ - ca
        cb = -0.58273431 * np.cross(b, c) + 0.56802827 * b - 0.54067466 * c + ca      # (the ideal C-beta)
        u = _unit(cb - ca)
        a_ = _unit(np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0]))
        Rm = np.stack([a_, np.cross(u, a_), u], 1)                                     # +z -> u
        dirs = D @ Rm.T
        pts.append(ca[None, None] + np.asarray(REG_RADII)[:, None, None] * dirs[None])
        ok.append(k)
    if ok:
        v = _density(eng, np.stack(pts))                                             # (L, shells, dirs)
        out[ok] = v.max(-1)
    return out


def _register_score(prof: np.ndarray, names) -> np.ndarray:
    """Per residue: the profile against the type's reach - density where its side chain reaches counts for it, density
    where it does not counts against it (shells within 0.5 A of the reach weigh half)."""
    R = np.asarray(REG_RADII)
    reach = np.array([_reach(str(n)) for n in names])
    w = np.clip((reach[:, None] - R[None] + 0.5), -0.5, 0.5) * 2.0                  # +1 inside, -1 beyond, soft at the edge
    z = np.clip(np.nan_to_num(prof, nan=0.0), -2.0, 4.0)
    return (z * w).sum(1) / len(R)


def register_scan(eng, residues=None, chain: str | None = None, method: str = "rotamer") -> dict:
    """Is the chain's sequence threaded where the map says? The residues (a range, else the chosen chain's protein
    residues) keep their backbone; the chain's own sequence is slid along it by -REG_SHIFTS .. +REG_SHIFTS and each
    threading scored by the side-chain profiles (_register_score). Returns {shifts: [{shift, score, n}], best, margin
    (best - 0, per residue), z (of the best against the best threading of each of REG_NULL shuffles of the chain's
    sequence, scanned over the same shifts and positions), z0 (the present threading against the shuffles at shift 0),
    verdict, residues}. method "rotamer": each residue scored by the best library rotamer of the type a threading puts
    there (modelstretch.side_fit: no density of a neighbour's side chain counts for it) - the default
    (ROT_* below); "profile": the density reach in a cone about C-alpha -> C-beta (REG_*)."""
    ar = np.asarray(eng.T.atom_res)
    ch_all = np.asarray(eng.model.chain).astype(str)
    names_all = np.asarray(eng.T.res_name).astype(str)
    if residues:
        rr = np.unique(np.asarray(list(residues), np.int64))
        chain = str(ch_all[eng.res_start[rr[0]]])
    elif chain is None:
        raise ValueError("choose a range or a chain to scan")
    chain_res = np.array([r for r in range(eng.nres) if ch_all[eng.res_start[r]] == chain and names_all[r] in AMINO])
    if not residues:
        rr = chain_res
    rr = np.array([r for r in rr if r in set(chain_res.tolist())])
    if len(rr) < 5:
        raise ValueError("a register scan needs at least 5 amino acids of one chain")
    pos = {int(r): k for k, r in enumerate(chain_res)}
    seq = names_all[chain_res]
    ci = np.array([pos[int(r)] for r in rr])
    if method == "rotamer":                       # (L, 20) per residue and type; a threading's score = mean over residues
        from . import modelstretch as mst
        Fr = mst.side_fit(eng, rr)
        F = np.nan_to_num(Fr, nan=0.0)
        col = {n: k for k, n in enumerate(AMINO)}
        prof = np.where(np.isfinite(Fr).all(1, keepdims=True), np.zeros((len(rr), len(REG_RADII))), np.nan)

        def _sc(_p, names, _F=F, _col=col, _ok=None):
            idx = np.array([_col.get(str(n), _col["ALA"]) for n in names])
            rows = np.flatnonzero(_ok) if _ok is not None else np.arange(len(idx))
            return _F[rows, idx] / 4.0
        score_of = _sc
    else:
        prof = _register_profiles(eng, rr)
        score_of = None
    okp = np.isfinite(prof).all(1)
    n_min = max(5, 0.6 * len(rr))

    def _threadings(sq):
        """(shift, mean score or None, n) per shift of the sequence sq along the residues: the rules for a valid position
        and a valid shift are the same for the chain's own sequence and for every shuffle of it."""
        out = []
        for sft in range(-REG_SHIFTS, REG_SHIFTS + 1):
            j = ci + sft
            ok = (j >= 0) & (j < len(sq)) & okp
            sc = ((score_of(None, sq[j[ok]], _ok=ok) if score_of else _register_score(prof[ok], sq[j[ok]])) if ok.any()
                  else np.zeros(0))
            out.append((sft, float(sc.mean()) if len(sc) else None, int(ok.sum())))
        return out

    def _best(th):
        valid = [t for t in th if t[1] is not None and t[2] >= n_min]
        return max(valid, key=lambda t: t[1]) if valid else next(t for t in th if t[0] == 0)
    # statistics on the unrounded scores (an observation rounded to 4 decimals against an
    # unrounded null made z 43300 on a uniform chain); rounded for the output only
    th0 = _threadings(seq)
    shifts = [dict(shift=sft, score=None if sc is None else round(sc, 4), n=n) for sft, sc, n in th0]
    valid = [t for t in th0 if t[1] is not None and t[2] >= n_min]
    s0 = next(t for t in th0 if t[0] == 0)
    n_ok = int(okp.sum())
    if not valid:
        # no threading with enough usable positions (side-chain fits all missing: no backbone to place them on, outside
        # the map): not decided, no statistics, nothing to apply
        return dict(shifts=shifts, best=0, margin=None, z=None, z0=None, null=None, level="none",
                    verdict=f"not decided: too few residues with usable side-chain scores ({n_ok} of {len(rr)}; "
                            f"at least {int(np.ceil(n_min))} needed)",
                    residues=[int(r) for r in rr], chain=chain)
    best = max(valid, key=lambda t: t[1])
    best = dict(shift=best[0], score=best[1], n=best[2])
    s0 = dict(shift=0, score=s0[1], n=s0[2])
    # The nulls: each shuffle goes through the same search over shifts as the chain's own
    # sequence, so the best threading's z is against the best of each shuffle's threadings (not against each
    # shuffle scored once, at shift 0 - a z inflated by the selection over 2 REG_SHIFTS + 1 shifts); z0 (the present
    # threading, no selection) stays against each shuffle at shift 0.
    g = np.random.default_rng(0)
    null, null0 = [], []
    for _ in range(REG_NULL):
        th = _threadings(g.permutation(seq))
        null.append(_best(th)[1] or 0.0)
        null0.append(next(t for t in th if t[0] == 0)[1] or 0.0)
    mu, sd = float(np.mean(null)), float(np.std(null))
    mu0, sd0 = float(np.mean(null0)), float(np.std(null0))
    # a null without spread (a uniform stretch: every shuffle is the same sequence) says nothing: no z, never a
    # significance made from dividing by ~0
    tiny = lambda s, m: s <= NULL_SD_MIN * max(1.0, abs(m))                     # noqa: E731
    z = None if tiny(sd, mu) else (best["score"] - mu) / sd
    z0 = None if s0["score"] is None or tiny(sd0, mu0) else (s0["score"] - mu0) / sd0
    margin = best["score"] - (s0["score"] or 0.0)
    zz = -np.inf if z is None else z
    how = f"{abs(best['shift'])} residue{'s' if abs(best['shift']) > 1 else ''} {'on' if best['shift'] > 0 else 'back'}"
    level = "none"
    if method == "rotamer":
        if z is None and z0 is None:
            verdict = ("not decided: the shuffled sequences all score alike (a uniform stretch), so the side chains "
                       "cannot tell the threadings apart")
        elif best["shift"] != 0 and margin >= ROT_MARGIN and zz >= ROT_Z:
            level, verdict = "shifted", f"shifted by {best['shift']:+d}: the sequence fits the map better {how}"
        elif best["shift"] != 0 and margin >= ROT_MARGIN_POSSIBLE:
            level, verdict = "possible", f"possibly shifted by {best['shift']:+d} ({how}): look at the side chains in the map before applying it"
        elif best["shift"] == 0:
            level, verdict = "in register", "in register: the present threading fits the map best"
        else:
            verdict = "not decided: the side chains do not tell the threadings apart here (low resolution, a short or uniform stretch)"
    elif z is None and z0 is None:
        verdict = ("not decided: the shuffled sequences all score alike (a uniform stretch), so the side chains cannot "
                   "tell the threadings apart")
    elif best["shift"] != 0 and margin >= REG_MARGIN and zz >= REG_Z:
        level, verdict = "shifted", f"shifted by {best['shift']:+d}: the sequence fits the map better {how}"
    elif best["shift"] != 0 and margin >= REG_MARGIN and zz >= REG_Z_POSSIBLE and n_ok >= REG_MIN_POSSIBLE:
        level, verdict = "possible", f"possibly shifted by {best['shift']:+d} ({how}): look at the side chains in the map before applying it"
    elif z0 is not None and z0 >= REG_Z:
        verdict = "in register: the present threading fits the map best"
    else:
        verdict = "not decided: the side chains do not tell the threadings apart here (low resolution, a short or uniform stretch)"
    if method != "rotamer" and level == "none" and z0 is not None and z0 >= REG_Z:
        level = "in register"
    return dict(shifts=shifts, best=best["shift"], margin=round(margin, 4), z=None if z is None else round(z, 2),
                z0=None if z0 is None else round(z0, 2), null=dict(mean=mu, sd=sd, mean0=mu0, sd0=sd0, n=REG_NULL),
                verdict=verdict, level=level, residues=[int(r) for r in rr], chain=chain)


# A shift is proposed past REG_MARGIN (score per residue over the present threading) and REG_Z (the best threading's z
# among REG_NULL shuffles of the chain's sequence); "possible" past REG_Z_POSSIBLE on >= REG_MIN_POSSIBLE residues.
# Calibrated on a synthetic 45-residue chain (its model map at 3 A; tests/test_modelbuild.py): the true threading
# z 5.9; the whole chain threaded +1 / +2 / -3 off: the inverse found, z 5.6 - 6.1; 16-residue stretches threaded off:
# the inverse found, z 1.8 - 2.6; windows of the true model: 12 residues 1 of 12 at z >= 2 (2.14), 16 residues 0 of 10.
# Not yet calibrated on deposited models. These z were measured with the shift-0
# null (each shuffle at shift 0 only; z0 is the same under both nulls, z of a shifted best is not): not re-measured.
REG_MARGIN, REG_Z, REG_Z_POSSIBLE, REG_MIN_POSSIBLE = 0.15, 3.0, 2.0, 16
NULL_SD_MIN = 1e-6      # a shuffle null whose spread is below this (relative to its mean, at least 1) has none: no z
# method "rotamer" (the default): EMDB maps with deposited models at 2.2 / 3.0 A (scripts/register_eval.py, 8 stretches of
# 16 residues each, retyped +1 / +2 / -3): the best shift the inverse one in
# 22 / 24 and 24 / 24 (profile 12 / 24 both), the stretches as deposited always best at 0 (16 / 16); the found shifts'
# margins 0.14 - 2.5. Shifted at margin >= ROT_MARGIN and z >= ROT_Z (18 / 24, 15 / 24), possible at margin >=
# ROT_MARGIN_POSSIBLE (23 / 24, 24 / 24); none of the deposited stretches flagged. ROT_* were chosen on these same 48
# stretches (development values, not a held-out calibration), with the shift-0 null. With the null maximised over shifts,
# thresholds kept, same 48: best and margin
# identical, found shifts' z median 2.10 -> 2.90 (range -2.4 .. 6.1), deposited 2.45 -> 3.88; shifted 33 -> 34, possible
# 13 -> 12 of the 46 found, deposited flagged 0 -> 0 (profile: possible 7 -> 1). On side-chain fits with no information
# (tests/test_register_null.py) z >= ROT_Z in 1 / 30 (old null 18 / 30): ROT_Z was nearly no bar before.
ROT_MARGIN, ROT_Z, ROT_MARGIN_POSSIBLE = 0.25, 1.5, 0.12


def shift_register(eng, residues, shift: int) -> dict:
    """The residues (one chain's) given the types of the chain's sequence `shift` places on (residue i becomes the type
    of residue i + shift; ends without one keep theirs): side chains from the library's ideal geometry on the kept
    backbone (as mutate), ONE splice (one edit); refine the range after. Returns {a0, n_old, new, residue: None, what}."""
    from . import modelval as mv
    from .modelzone import cat_models
    shift = int(shift)
    if not shift:
        raise ValueError("a shift of 0 changes nothing")
    rr = np.unique(np.asarray(list(residues), np.int64))
    ch_all = np.asarray(eng.model.chain).astype(str)
    names_all = np.asarray(eng.T.res_name).astype(str)
    chain = str(ch_all[eng.res_start[rr[0]]])
    chain_res = [r for r in range(eng.nres) if ch_all[eng.res_start[r]] == chain and names_all[r] in AMINO]
    pos = {r: k for k, r in enumerate(chain_res)}
    rr = [int(r) for r in rr if int(r) in pos]
    if not rr:
        raise ValueError("no amino acids of one chain chosen")
    m = eng.edited_model(np.float64)
    a0 = int(_res_rows(eng, rr[0])[0])
    a1 = int(_res_rows(eng, rr[-1])[-1]) + 1
    parts, k_prev, changed = [], a0, 0
    for r in rr:
        j = pos[r] + shift
        to = names_all[chain_res[j]] if 0 <= j < len(chain_res) else names_all[r]
        rows = _res_rows(eng, r)
        if rows[0] > k_prev:
            parts.append(mv.subset(m, np.arange(k_prev, rows[0])))
        if to != names_all[r]:
            parts.append(mutate(eng, r, to)["new"])
            changed += 1
        else:
            parts.append(mv.subset(m, rows))
        k_prev = int(rows[-1]) + 1
    if k_prev < a1:
        parts.append(mv.subset(m, np.arange(k_prev, a1)))
    new = cat_models(parts)
    return dict(a0=a0, n_old=a1 - a0, new=new, residue=None,
                what=f"register {shift:+d} on {_runs_text(eng, rr)} ({changed} residues retyped; refine the range next)")


def delete_side_chain(eng, r: int) -> dict:
    R = _residue_info(eng, r)
    keep = [k for k in R["rows"] if str(eng.model.name[k]) in BACKBONE + ("CB",)]
    if len(keep) == R["n"]:
        raise ValueError("no side chain beyond CB")
    new = _rows_model(eng, keep)
    return dict(a0=R["a0"], n_old=R["n"], new=new, residue=r, what=f"delete side chain {R['name']} {R['chain']}{R['num']}")


def delete_residue(eng, r: int) -> dict:
    from . import modelval as mv
    R = _residue_info(eng, r)
    new = mv.subset(eng.edited_model(np.float64), np.zeros(0, np.int64))
    return dict(a0=R["a0"], n_old=R["n"], new=new, residue=None, what=f"delete {R['name']} {R['chain']}{R['num']}")


def _runs_text(eng, residues) -> str:
    """Residues as runs per chain ("A 10-20, B 5")."""
    m = eng.model
    out, cur = [], None
    for r in sorted(residues):
        a = int(eng.res_start[r])
        ch, num = str(m.chain[a]), str(m.resseq[a])
        if cur is not None and cur[0] == ch and cur[3] == r - 1:
            cur[2], cur[3] = num, r
        else:
            if cur is not None:
                out.append(cur)
            cur = [ch, num, num, r]
    if cur is not None:
        out.append(cur)
    txt = ", ".join(f"{c} {a}" if a == b else f"{c} {a}-{b}" for c, a, b, _ in out[:6])
    return txt + (f" (+{len(out) - 6} more runs)" if len(out) > 6 else "")


def delete_residues(eng, residues, what: str | None = None) -> dict:
    """Any set of residues removed (a range, the page's selection, a whole chain): ONE splice over the atoms from the first
    to the last of them - the rows between that are not removed stay as they were - so it is one edit (one undo) of the
    history, replayed exactly from state.json. The cut ends get no bond across the gap (restraints.build links a
    peptide only between consecutive residue numbers or C - N < 2.5 A). Returns {a0, n_old, new, residue: None, what,
    deleted: {residues, atoms}}."""
    from . import modelval as mv
    rr = np.unique(np.asarray(list(residues), np.int64))
    rr = rr[(rr >= 0) & (rr < eng.nres)]
    if not len(rr):
        raise ValueError("choose residues to delete first")
    rows = np.flatnonzero(np.isin(eng.T.atom_res, rr))
    if len(rows) >= eng.T.n:
        raise ValueError("that would delete every atom of the model: keep at least one residue")
    a0, a1 = int(rows[0]), int(rows[-1]) + 1
    keep = np.setdiff1d(np.arange(a0, a1), rows)
    new = mv.subset(eng.edited_model(np.float64), keep)
    n = len(rr)
    txt = what or f"delete {_runs_text(eng, rr)}"
    return dict(a0=a0, n_old=a1 - a0, new=new, residue=None, what=f"{txt} ({n} residue{'s' if n != 1 else ''}, {len(rows)} atoms)",
                deleted=dict(residues=n, atoms=int(len(rows))))


def _num_split(v) -> tuple:
    """A residue number with its insertion code: "123A" -> (123, "A")."""
    import re as _re
    m = _re.fullmatch(r"\s*(-?\d+)\s*([A-Za-z]?)\s*", str(v))
    if not m:
        raise ValueError(f"a residue number without a number: {v!r}")
    return int(m.group(1)), m.group(2)


def relabel(eng, residues=None, chains=None, chain: str | None = None, offset: int | None = None, start: int | None = None,
            occ: float | None = None, b: float | None = None) -> dict:
    """Residues relabelled in place, the atoms where they are: a new chain ID (chain), the numbers shifted (offset) or
    restarted (start: the first residue gets it, the others keep their spacing; insertion codes kept), occupancy (occ,
    0 - 1) or B (b, A^2) of every atom. residues (indices) or chains (IDs; all their residues, waters and ligands too).
    Refused when a new (chain, number, insertion code) is held by another residue. ONE splice over the atoms from the
    first to the last of them (one edit, one undo). Returns {a0, n_old, new, residue: None, what, relabelled}."""
    from dataclasses import replace
    from . import modelval as mv
    m = eng.edited_model(np.float64)
    ch_all = np.asarray(m.chain).astype(str)
    ar = np.asarray(eng.T.atom_res)
    if chains:
        cs = {str(c) for c in chains}
        rr = np.unique(ar[np.isin(ch_all, list(cs))])
    else:
        rr = np.unique(np.asarray(list(residues or []), np.int64))
    rr = rr[(rr >= 0) & (rr < eng.nres)]
    if not len(rr):
        raise ValueError("choose residues (a range, the selection) or a chain first")
    if chain is None and offset is None and start is None and occ is None and b is None:
        raise ValueError("nothing to change: a chain ID, a number offset or start, an occupancy or a B")
    rows = np.flatnonzero(np.isin(ar, rr))
    a0, a1 = int(rows[0]), int(rows[-1]) + 1
    sub = mv.subset(m, np.arange(a0, a1))
    loc = rows - a0
    fields = {}
    if chain is not None:
        c = str(chain).strip()
        if not c or len(c) > 4 or not c.isalnum():
            raise ValueError(f"a chain ID is 1 - 4 letters or digits, not {chain!r}")
        newch = np.asarray(sub.chain).astype(object).copy()
        newch[loc] = c
        fields["chain"] = newch.astype(str)
    if offset is not None or start is not None:
        seq = np.asarray(sub.resseq).astype(object).copy()
        first = _num_split(seq[loc[0]])[0]
        d = int(offset) if offset is not None else int(start) - first
        for i in loc:
            n_, ic = _num_split(seq[i])
            seq[i] = f"{n_ + d}{ic}"
        fields["resseq"] = seq.astype(str)
    if occ is not None:
        if not 0.0 <= float(occ) <= 1.0:
            raise ValueError("an occupancy is from 0 to 1")
        o_ = np.asarray(sub.occ, np.float64).copy(); o_[loc] = float(occ); fields["occ"] = o_
    if b is not None:
        if not 0.0 <= float(b) <= 999.0:
            raise ValueError("a B-factor is from 0 to 999 A^2")
        b_ = np.asarray(sub.b, np.float64).copy(); b_[loc] = float(b); fields["b"] = b_
    new = replace(sub, **fields)
    if "chain" in fields or "resseq" in fields:          # no (chain, number) twice: the residues outside the change
        key = lambda c_, n_: (str(c_), str(n_).strip())
        moved = {key(new.chain[i], new.resseq[i]) for i in loc}
        others = np.setdiff1d(np.arange(len(m)), rows)
        clash = moved & {key(c_, n_) for c_, n_ in zip(ch_all[others], np.asarray(m.resseq).astype(str)[others])}
        was = {}                                         # ... nor among the changed ones (A 1 and B 1 both to C 1)
        for i in loc:
            was.setdefault(key(new.chain[i], new.resseq[i]), set()).add(key(sub.chain[i], sub.resseq[i]))
        clash |= {k for k, v in was.items() if len(v) > 1}
        if clash:
            c_, n_ = sorted(clash)[0]
            raise ValueError(f"{c_} {n_} is already in the model: renumber or rename so that no residue number is used twice"
                             + (f" ({len(clash)} clashes)" if len(clash) > 1 else ""))
        if m.ss:                                         # the disulfide records follow their residues
            ren = {}
            for i in loc:
                ren[f"{sub.chain[i]}:{str(sub.resseq[i]).strip()}"] = f"{new.chain[i]}:{str(new.resseq[i]).strip()}"
            new = replace(new, ss=[tuple(ren.get(k, k) for k in pair) for pair in m.ss])
    parts = [f"chain {fields['chain'][loc[0]]}" if "chain" in fields else "",
             (f"numbers {'+' if (offset or 0) >= 0 else ''}{offset}" if offset is not None else f"numbered from {start}") if "resseq" in fields else "",
             f"occupancy {float(occ):.2f}" if occ is not None else "", f"B {float(b):.1f}" if b is not None else ""]
    txt = f"{_runs_text(eng, rr)}: " + ", ".join(x for x in parts if x)
    return dict(a0=a0, n_old=a1 - a0, new=new, residue=None, what=txt, relabelled=dict(residues=int(len(rr)), atoms=int(len(rows))))


def range_residues(eng, r1: int, r2: int) -> np.ndarray:
    """The residues from r1 to r2 (either order) of r1's chain (residue indices of the present topology)."""
    r1, r2 = int(r1), int(r2)
    if not (0 <= r1 < eng.nres and 0 <= r2 < eng.nres):
        raise ValueError("a residue outside the model")
    ch = np.asarray(eng.model.chain).astype(str)[eng.res_start]
    if ch[r1] != ch[r2]:
        raise ValueError(f"a range is on one chain: {ch[r1]} and {ch[r2]} differ")
    lo, hi = min(r1, r2), max(r1, r2)
    idx = np.arange(lo, hi + 1)
    return idx[ch[idx] == ch[r1]]


def chain_rows(eng, chain: str) -> np.ndarray:
    """Every residue with this chain id (its waters, ions and ligands too: they go with it)."""
    ch = np.asarray(eng.model.chain).astype(str)[eng.res_start]
    out = np.flatnonzero(ch == str(chain))
    if not len(out):
        raise ValueError(f"no chain {chain} in the model (it has {', '.join(dict.fromkeys(ch.tolist()))})")
    return out


def delete_chains(eng, chains) -> dict:
    """Whole chains removed (with their waters / ligands), one edit."""
    chains = [c for c in (chains.replace(",", " ").split() if isinstance(chains, str) else chains) if str(c)]
    if not chains:
        raise ValueError("choose a chain to delete")
    rr = np.concatenate([chain_rows(eng, c) for c in chains])
    return delete_residues(eng, rr, f"delete chain{'s' if len(chains) > 1 else ''} {', '.join(map(str, chains))}")


# ------------------------------------------------------------------------------------------------- add a terminal residue
def _bonded(eng, r: int, s: int) -> bool:
    """Residue r has a peptide-bonded neighbour in its chain on side s (+1: C, -1: N)."""
    q = r + s
    if q < 0 or q >= eng.nres:
        return False
    if eng.model.chain[eng.res_start[r]] != eng.model.chain[eng.res_start[q]]:
        return False
    a, b = (eng.T.res_atoms[r], eng.T.res_atoms[q]) if s > 0 else (eng.T.res_atoms[q], eng.T.res_atoms[r])
    if "C" not in a or "N" not in b:
        return False
    return float(np.linalg.norm(eng.x[a["C"]] - eng.x[b["N"]])) < 2.0


def terminus(eng, r: int) -> int:
    """+1 when r is a C terminus, -1 an N terminus (C preferred), 0 neither."""
    at = eng.T.res_atoms[r]
    if not {"N", "CA", "C"} <= set(at) or str(eng.T.res_name[r]) not in AMINO:
        return 0
    if not _bonded(eng, r, +1):
        return 1
    if not _bonded(eng, r, -1):
        return -1
    return 0


PRIOR_W = 0.15                   # add_terminal's prior: weight of -(d angle / sd)^2 / 2 summed over the searched angles
PRIOR_STRICT = 12.0              # ... sd at or below this: only torsions within 2 sd of the prior are searched


def _dang(a, b) -> np.ndarray:
    return (np.asarray(a, np.float64) - b + 180.0) % 360.0 - 180.0


SIDE_TOP, SIDE_W = 40, 0.5        # add_terminal side_type: the best poses re-scored with that type's best rotamer, weight


def _side_scores(eng, frames: np.ndarray, name: str, excl) -> np.ndarray:
    """Per pose (frames (P, 3, 3): N, CA, C) the best library rotamer of `name`: mean over its atoms beyond CB of
    clip(z - 0.5, -1.5, 2.5) minus clashes (modelstretch.side_fit's measure, per atom); 0 for Ala / Gly."""
    from . import modelstretch as mst
    from . import superpose as sp
    from .modeltools import _build
    if name in ("ALA", "GLY") or name not in AMINO:
        return np.zeros(len(frames))
    P, chis, mus, ns = mst._side_template(name)
    if not ns:
        return np.zeros(len(frames))
    out = np.zeros(len(frames))
    for i, fr in enumerate(frames):
        R, t, _ = sp.kabsch(fr, P[[0, 1, -1]])
        P0 = P[:-1] @ R.T + t
        c = np.stack([_build(P0, chis, m)[3:] for m in mus]) if chis else P0[None, 3:]
        z = np.clip(_density(eng, c) - 0.5, -1.5, 2.5).mean(1)
        cl = _clash(eng, c, excl).sum(1) / c.shape[1]
        out[i] = float((z - 4.0 * cl).max())
    return out


LOOK_TOP, LOOK_W, LOOK_STEP = 60, 0.5, 30.0   # add_terminal ahead=True: the best poses re-scored with the best next residue


def _look_ahead(eng, pts: np.ndarray, ps_n: np.ndarray, excl, prior=None) -> np.ndarray:
    """Per C-end pose (pts: N, CA, C of the new residue first; ps_n its psi) the map at the best NEXT residue (N, CA, C,
    O, CB over a phi / psi grid, LOOK_STEP; within 2 sd of a strict prior) minus clashes: a pose that leads the chain
    out of the density scores low even when its own atoms sit in density (a helix drifting into side-chain density)."""
    idl = ideal("ALA")
    g = np.arange(-180.0, 180.0, LOOK_STEP)
    PH, PS = np.meshgrid(g, g, indexing="ij")
    PH, PS = PH.ravel(), PS.ravel()
    if prior is not None and float(prior[2]) <= PRIOR_STRICT:
        f0, s0, sd = (float(v) for v in prior)
        k = (np.abs(_dang(PH, f0)) <= 2 * sd) & (np.abs(_dang(PS, s0)) <= 2 * sd)
        PH, PS = (np.array([f0]), np.array([s0])) if not k.any() else (PH[k], PS[k])
    z = np.array([7, 6, 6, 8, 6], np.float64)
    out = np.zeros(len(pts))
    for i, P in enumerate(pts):
        N0, CA0, C0 = P[0], P[1], P[2]
        N1 = place(N0, CA0, C0, 1.329, 116.2, ps_n[i])
        CA1 = place(CA0, C0, N1, 1.458, 121.7, 180.0)
        C1 = place(C0, N1, CA1, 1.525, 111.0, PH).reshape(-1, 3)
        O1 = _place_v(N1, CA1, C1, 1.231, 120.1, PS + 180.0)
        CB1 = _cb(np.broadcast_to(N1, C1.shape), np.broadcast_to(CA1, C1.shape), C1, idl)
        Q = np.stack([np.broadcast_to(N1, C1.shape), np.broadcast_to(CA1, C1.shape), C1, O1, CB1], 1)
        d = (_density(eng, Q) * z).sum(1) / z.sum() - 2.0 * _clash(eng, Q, excl).sum(1)
        out[i] = float(d.max())
    return out


def add_terminal(eng, r: int, side: int = 0, step: float = 10.0, prior=None, side_type: str | None = None,
                 ahead: bool = False, to: str | None = None) -> dict:
    """An alanine bonded to residue r's free C (side +1) or N (-1) end: psi(r) / phi(new) / psi(new) (C end) or phi(r) /
    psi(new) (N end) on a grid, each pose scored by the density at the new atoms (and r's O at the C end), log P of the
    Top8000 Ramachandran grids of r and the new residue, clashes, and the density one atom further on (the next N, or the
    previous C at its best phi: without it an N terminus's N and CB swap places in round density); the best kept.
    prior (phi, psi, sd): the searched torsions also pulled towards these (the chain's secondary structure going on:
    extend's choice when the residues before are a helix or a strand), PRIOR_W x -(d / sd)^2 / 2 per torsion. side_type:
    the residue it will become (extend: the sequence's) - the SIDE_TOP best poses re-scored with its best rotamer's map
    (SIDE_W x _side_scores), so a large side chain has to find its density. With
    sd <= PRIOR_STRICT the search keeps only torsions within 2 sd of it (a helix goes on as a helix, the density placing
    it within that). to: the new residue made this type (its ideal side chain on the pose's N, CA, C, CB, as mutate
    builds one; the caller refines it from its best rotamer), else alanine. A prior with a fourth value (phi, psi, sd,
    gap): the best pose with the prior and the best without one are both found, and the free one is kept when its map
    score (search density) is more than gap higher (search: prior "kept" / "overruled", gap)."""
    if prior is not None and len(prior) > 3:
        held = add_terminal(eng, r, side, step, tuple(prior[:3]), side_type, ahead, to)
        free = add_terminal(eng, r, side, step, None, side_type, ahead, to)
        gap = float(free["search"]["density"]) - float(held["search"]["density"])
        out = free if gap > float(prior[3]) else held
        out["search"] = dict(out["search"], prior="overruled" if out is free else "kept", gap=round(gap, 2))
        return out
    side = side or terminus(eng, r)
    if side == 0:
        raise ValueError("the residue has neighbours on both sides: not a terminus")
    R = _residue_info(eng, r)
    at = R["at"]
    x = eng.x
    N, CA, C = x[at["N"]], x[at["CA"]], x[at["C"]]
    idl = ideal("ALA")
    grid = np.arange(-180.0, 180.0, step)
    excl = list(R["rows"])
    if side > 0:
        if _bonded(eng, r, -1):
            pa = eng.T.res_atoms[r - 1]
            phi_r = float(dihedral(x[pa["C"]], N, CA, C))
        else:
            phi_r = -65.0
        ps_r, ph_n, ps_n = np.meshgrid(grid, grid, grid, indexing="ij")
        ps_r, ph_n, ps_n = ps_r.ravel(), ph_n.ravel(), ps_n.ravel()
        if prior is not None and float(prior[2]) <= PRIOR_STRICT:
            f0, s0, sd = (float(v) for v in prior)
            keep = (np.abs(_dang(ps_r, s0)) <= 2 * sd) & (np.abs(_dang(ph_n, f0)) <= 2 * sd) & (np.abs(_dang(ps_n, s0)) <= 2 * sd)
            ps_r, ph_n, ps_n = ps_r[keep], ph_n[keep], ps_n[keep]
        Nn = place(N, CA, C, 1.329, 116.2, ps_r)
        Or = place(N, CA, C, 1.231, 120.1, ps_r + 180.0)
        CAn = _place_v(CA, C, Nn, 1.458, 121.7, 180.0)
        Cn = _place_v(C, Nn, CAn, 1.525, 111.0, ph_n)
        On = _place_v(Nn, CAn, Cn, 1.231, 120.1, ps_n + 180.0)
        CBn = _cb(Nn, CAn, Cn, idl)
        pts = np.stack([Nn, CAn, Cn, On, CBn, Or], 1)
        rama = _rama_logp(np.full(len(ps_r), phi_r), ps_r) + _rama_logp(ph_n, ps_n)
        if prior is not None:
            f0, s0, sd = (float(v) for v in prior)
            rama = rama + PRIOR_W / 0.15 * -0.5 * ((_dang(ps_r, s0) / sd) ** 2 + (_dang(ph_n, f0) / sd) ** 2 + (_dang(ps_n, s0) / sd) ** 2)
        z = np.array([7, 6, 6, 8, 6, 8], np.float64)
        look = _place_v(Nn, CAn, Cn, 1.329, 116.2, ps_n)[:, None, :]         # the chain going on: the next N
    else:
        if _bonded(eng, r, +1):
            psi_r = float(dihedral(N, CA, C, x[eng.T.res_atoms[r + 1]["N"]]))
        else:
            psi_r = 140.0
        ph_r, ps_p = np.meshgrid(grid, grid, indexing="ij")
        ph_r, ps_p = ph_r.ravel(), ps_p.ravel()
        if prior is not None and float(prior[2]) <= PRIOR_STRICT:
            f0, s0, sd = (float(v) for v in prior)
            keep = (np.abs(_dang(ph_r, f0)) <= 2 * sd) & (np.abs(_dang(ps_p, s0)) <= 2 * sd)
            ph_r, ps_p = ph_r[keep], ps_p[keep]
        Cp = place(C, CA, N, 1.329, 121.7, ph_r)
        CAp = _place_v(CA, N, Cp, 1.525, 116.2, 180.0)
        Op = _place_v(CA, N, Cp, 1.231, 123.0, 0.0)
        Np = _place_v(N, Cp, CAp, 1.458, 111.0, ps_p)
        CBp = _cb(Np, CAp, Cp, idl)
        pts = np.stack([Np, CAp, Cp, Op, CBp], 1)
        rama = _rama_logp(ph_r, np.full(len(ph_r), psi_r)) + _rama_logp(np.full(len(ph_r), -65.0), ps_p) * 0.5
        if prior is not None:
            f0, s0, sd = (float(v) for v in prior)
            rama = rama + PRIOR_W / 0.15 * -0.5 * ((_dang(ph_r, f0) / sd) ** 2 + (_dang(ps_p, s0) / sd) ** 2)
        z = np.array([7, 6, 6, 8, 6], np.float64)
        look = np.stack([_place_v(Cp, CAp, Np, 1.329, 121.7, ph) for ph in np.arange(-180.0, 180.0, 30.0)], 1)   # the previous C
    # the density at the new atoms and, best over its torsion, at the next atom of the chain (it tells N from CB apart)
    dens = ((_density(eng, pts) * z).sum(1) + 6.0 * _density(eng, look).max(1)) / (z.sum() + 6.0)
    clash = _clash(eng, pts, excl).sum(1)
    score = dens + 0.15 * rama - 2.0 * clash
    k = int(np.argmax(score))
    if ahead and side > 0:                      # (plan N3b: the next residue's best place counts too)
        top = np.argsort(-score)[:LOOK_TOP]
        sc2 = score[top] + LOOK_W * _look_ahead(eng, pts[top], ps_n[top], excl, prior)
        score = score.copy()
        score[top] = sc2
        score[np.setdiff1d(np.arange(len(score)), top)] = -np.inf
        k = int(np.argmax(score))
    if side_type and str(side_type).upper() not in ("ALA", "GLY"):
        top = np.argsort(-score)[:SIDE_TOP]
        sc2 = score[top] + SIDE_W * _side_scores(eng, pts[top][:, :3], str(side_type).upper(), excl)
        k = int(top[int(np.argmax(sc2))])
    p = pts[k]
    num = R["num"]
    try:
        nn = int(num) + side
    except ValueError:
        raise ValueError(f"residue number {num}: cannot number the next one") from None
    if str(nn) in chain_numbers(eng, R["chain"]):
        raise ValueError(f"{R['chain']} {nn} exists already")
    to = str(to or "ALA").upper()
    newres = _typed(to, p[:5], R["chain"], nn, R["b"])
    old = _rows_model(eng, R["rows"])
    if side > 0:                               # r loses OXT, its O follows psi
        keep = [k_ for k_, a in enumerate(old.name.astype(str)) if a != "OXT"]
        from . import modelval as mv
        old2 = mv.subset(old, np.asarray(keep, np.int64))
        o = list(old2.name.astype(str))
        if "O" in o:
            old2.xyz[o.index("O")] = p[5]
        from .modelzone import cat_models
        new = cat_models([old2, newres])
        rnew = r + 1
    else:
        from .modelzone import cat_models
        new = cat_models([newres, old])
        rnew = r
    return dict(a0=R["a0"], n_old=R["n"], new=new, residue=rnew, neighbours=[r, rnew] if side > 0 else [rnew, r + 1],
                what=f"add {to} {R['chain']}{nn} at the {'C' if side > 0 else 'N'} terminus",
                search=dict(poses=int(len(score)), density=round(float(dens[k]), 2), rama=round(float(rama[k]), 2),
                            clash=round(float(clash[k]), 3)))


def _typed(to: str, p, chain, num, b):
    """A new residue of type `to` on the backbone p (N, CA, C, O, CB): ALA as it is, else the ideal residue superposed on
    N, CA, C (and CB; Gly has none), as mutate builds a side chain."""
    if to == "ALA":
        return _make(["N", "CA", "C", "O", "CB"], ["N", "C", "C", "O", "C"], p, "ALA", chain, num, b)
    if to not in AMINO:
        raise ValueError(f"{to}: one of {', '.join(AMINO)}")
    idl = ideal(to)
    bb = dict(zip(("N", "CA", "C", "O", "CB"), np.asarray(p, np.float64)))
    keys = [k for k in ("N", "CA", "C", "CB") if k in idl]
    Rm, t = kabsch(np.array([idl[k] for k in keys]), np.array([bb[k] for k in keys]))
    names = [a for a in idl if not a.startswith("_")]
    return _make(names, [idl["_elements"][a] for a in names], [bb[a] if a in bb else Rm @ idl[a] + t for a in names], to, chain, num, b)


def _place_v(a, b, c, bond, angle, torsion):
    """place() with a, b, c given per pose ((n, 3) or one point)."""
    c = np.asarray(c, np.float64)
    n = c.shape[0] if c.ndim == 2 else 1
    A = np.broadcast_to(np.asarray(a, np.float64), (n, 3))
    B = np.broadcast_to(np.asarray(b, np.float64), (n, 3))
    C = np.broadcast_to(c, (n, 3))
    t = np.broadcast_to(np.radians(np.asarray(torsion, np.float64)), (n,))
    th = math.radians(angle)
    bc = _unit(C - B)
    nn = _unit(np.cross(B - A, bc))
    m = np.cross(nn, bc)
    return C - bond * math.cos(th) * bc + (bond * math.sin(th) * np.cos(t))[:, None] * m + (bond * math.sin(th) * np.sin(t))[:, None] * nn


def _cb(N, CA, C, idl):
    """CB of L-alanine on (N, CA, C) per pose: the ideal residue's CB in the frame of its N, CA, C."""
    P = np.array([idl["N"], idl["CA"], idl["C"]])
    o = P[1]
    e1 = _unit(P[0] - o)
    e2 = _unit(np.cross(e1, P[2] - o))
    e3 = np.cross(e1, e2)
    v = idl["CB"] - o
    c = np.array([v @ e1, v @ e2, v @ e3])
    f1 = _unit(N - CA)
    f2 = _unit(np.cross(f1, C - CA))
    f3 = np.cross(f1, f2)
    return CA + c[0] * f1 + c[1] * f2 + c[2] * f3


# ------------------------------------------------------------------------------------------------- cis / trans
def cis_trans(eng, r: int) -> dict:
    """The peptide r -> r + 1 turned to the other isomer: residue r + 1 rotated about the C-N bond to omega 0 / 180, then about its
    own N-CA bond so that its C is back as near as it gets to where it was (the refinement closes the rest); the omega
    target forced."""
    if not _bonded(eng, r, +1):
        raise ValueError("no peptide bond after this residue")
    a, b = eng.T.res_atoms[r], eng.T.res_atoms[r + 1]
    x = eng.x
    w = float(dihedral(x[a["CA"]], x[a["C"]], x[b["N"]], x[b["CA"]]))
    to_cis = abs(w) > 90
    R2 = _residue_info(eng, r + 1)
    m = _rows_model(eng, R2["rows"])
    o, u = x[a["C"]], _unit(x[b["N"]] - x[a["C"]])
    target = 0.0 if to_cis else 180.0
    v = m.xyz - o
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    ica = int(np.flatnonzero(m.name.astype(str) == "CA")[0])
    best = None
    for th in (math.radians(target - w), -math.radians(target - w)):      # turned by what the omega lacks (not always 180)
        Rm = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
        xy = (v @ Rm.T) + o
        e = abs((float(dihedral(x[a["CA"]], x[a["C"]], x[b["N"]], xy[ica])) - target + 180.0) % 360.0 - 180.0)
        if best is None or e < best[0]:
            best = (e, xy)
    m.xyz = best[1]
    # then about its N-CA bond (its phi) to bring its C back near where it was: the peptide to r + 2 stays within bonding
    # reach (the 180 deg turn alone moved C up to ~5 A, past where the restraints see a peptide link: no bond to refine back)
    nm = m.name.astype(str)
    iN, iCA, iC = (int(np.flatnonzero(nm == q)[0]) for q in ("N", "CA", "C"))
    move = ~np.isin(nm, ("N", "CA", "H"))
    c_old = x[b["C"]]
    p0, u2 = m.xyz[iCA], _unit(m.xyz[iCA] - m.xyz[iN])
    best, Rb = None, np.eye(3)
    for t in np.radians(np.arange(0.0, 360.0, 5.0)):
        K2 = np.array([[0, -u2[2], u2[1]], [u2[2], 0, -u2[0]], [-u2[1], u2[0], 0]])
        R2m = np.eye(3) + math.sin(t) * K2 + (1 - math.cos(t)) * K2 @ K2
        d = float(np.linalg.norm((m.xyz[iC] - p0) @ R2m.T + p0 - c_old))
        if best is None or d < best:
            best, Rb = d, R2m
    m.xyz[move] = (m.xyz[move] - p0) @ Rb.T + p0
    key = f"{_residue_info(eng, r)['chain']}:{_residue_info(eng, r)['num']}"
    return dict(a0=R2["a0"], n_old=R2["n"], new=m, residue=r + 1, omega={key: bool(to_cis)},
                neighbours=[q for q in range(r - 1, r + 3) if 0 <= q < eng.nres],
                what=f"{'cis' if to_cis else 'trans'} peptide {eng.T.res_name[r]} {key.replace(':', '')}")


# ------------------------------------------------------------------------------------------------- sugars
# A sugar is placed on its parent atom k (an O of a sugar, Asn ND2, Ser OG, Thr OG1): its anomeric carbon at the link bond
# and the parent's link angle (glycans.LINK_BOND / LINK_ANGLE, as restrained), the two link torsions (b-k-C1 and k-C1-O5
# about the new bond) on a grid, and, where k hangs on a CH2 (sugar O6, Ser OG, sialic acid O9), the torsion that turns k
# (gg / gt / tg and where it is now). Each pose is the ideal sugar (`ideal`) in the frame of its anomeric O, C and ring O,
# scored by the map (Z-weighted mean at its atoms) less 2 x the clash sum and an exo-anomeric prior on phi (glycans.exo_phi:
# a ring turned about the link reads nearly the same density).
OMEGA_STEP = 30.0                # fit_sugar: the parent CH2-O turn (O6, Ser OG) searched in these steps (gg / gt / tg alone missed
                                 # deposited 6Q05 / 4BYH alpha1-6 arms at -105 deg)
LINK_ANGLE_SPREAD = (-12.0, 0.0, 12.0)   # fit_sugar: the link angle searched about its target (a parent built a little off
                                 # cannot reach the deposited pose at the exact angle: 6Q05 alpha1-6 arm)
# Tried and left out (scratch ablation, 10 deposited glycans of 4BYH / 9EJW / 6Q05 / 1E4M / 3QVP, 61 sugars, 3 A model maps):
# a psi prior (C5-C6-O6-C1 / CB-OG-C1 near 180 deg, weight 0.5: deposited MAN alpha1-6 170 deg, sd 24, n 24) and a
# rigid-body polish of the 12 best distinct grid poses (Adam on map + link restraints): tree following 47 sugars within
# 1 A without either, 45 with the prior alone, 44 with the polish alone, 44 with both; MAN alpha1-6 rebuilt alone (one
# sugar out) 5 / 6 within 1 A -> 2 / 6 with the polish (it slides the arm into its children's density as often as out of
# it); letting the parent atom move in the polish too: 4BYH's alpha1-6 arm 1.63 -> 2.51 A.
TG_W = 0.5                       # fit_sugar: a gluco / manno parent's O6 turned tg (O5-C5-C6-O6 near 180 deg, rare there)
                                 # costs up to this (map z units): 6Q05's alpha1-6 arm fitted tg into its children's density
TG_SUGARS = ("NAG", "NDG", "BMA", "MAN", "GLC", "BGC")
PHI_W = 0.5                      # fit_sugar: the exo-anomeric prior's weight (map z units; 1 at 90 deg from its value)
SUPPORT_MODEL = 0.35             # next_sugar: a candidate reading less than this x the map at the model's atoms is not built
SUPPORT_NOISE = 1.0              # ... nor one below this x the map's sd in the solvent next to the model


def map_levels(eng) -> dict:
    """{model, noise}: the map (as the refinement reads it) at the model's atoms (median) and its spread in the solvent
    next to the model (sd at 4000 points 3.5 - 10 A from every atom); cached per map and atom count."""
    key = (id(eng.level), eng.T.n)
    c = getattr(eng, "_map_levels", None)
    if c is not None and c[0] == key:
        return c[1]
    from scipy.spatial import cKDTree
    g = np.random.default_rng(5)
    x = eng.x
    tree = cKDTree(x)
    pts = []
    for _ in range(20):
        p = x[g.integers(0, len(x), 4000)] + g.normal(size=(4000, 3)) * 6.0
        d, _i = tree.query(p)
        pts.append(p[(d > 3.5) & (d < 10.0)])
        if sum(len(q) for q in pts) >= 4000:
            break
    p = np.concatenate(pts)[:4000]
    out = dict(model=float(np.median(_density(eng, x))), noise=float(np.std(_density(eng, p))) if len(p) > 50 else 0.0)
    eng._map_levels = (key, out)
    return out


def support_level(eng) -> float:
    """next_sugar's threshold: SUPPORT_MODEL x the map at the model's atoms, at least SUPPORT_NOISE x the solvent's sd."""
    lv = map_levels(eng)
    return max(SUPPORT_MODEL * lv["model"], SUPPORT_NOISE * lv["noise"])


def _neighbours(eng, r: int, atom: str) -> list:
    """Heavy atoms of residue r bonded to its `atom` (names): the library's bonds, else by distance."""
    from . import glycans
    at = eng.T.res_atoms[r]
    nb = glycans.heavy_neighbours(str(eng.T.res_name[r]))
    if atom in nb:
        return [a for a in nb[atom] if a in at]
    k = at[atom]
    el = np.asarray(eng.T.el).astype(str)
    from .restraints import COV
    return [a for a, i in at.items() if i != k and np.linalg.norm(eng.x[i] - eng.x[k]) < COV.get(el[i], 0.76) + COV.get(el[k], 0.66) + 0.45]


def _link_frame(eng, r: int, atom: str):
    """(a, b, turn): b the parent atom's one heavy neighbour, a one of b's (for the torsion's zero); turn = (a0, a) when b
    has no other neighbour than a (a CH2: k can turn about a-b), else None."""
    nb = _neighbours(eng, r, atom)
    if len(nb) != 1:
        raise ValueError(f"{eng.T.res_name[r]} {atom} is not a hydroxyl / amide that can carry a sugar")
    b = nb[0]
    nb2 = [a for a in _neighbours(eng, r, b) if a != atom]
    if not nb2:
        raise ValueError(f"{eng.T.res_name[r]} {atom}: no atom to place a sugar from")
    a = sorted(nb2, key=lambda q: (q[0] != "C", q))[0]
    turn = None
    if len(nb2) == 1:
        a0 = [q for q in _neighbours(eng, r, a) if q != b]
        if a0:
            turn = (sorted(a0, key=lambda q: (q[0] == "C", q))[0], a)      # (O5 before C4 for C5: the usual omega)
    return a, b, turn


def _anomeric_atoms(eng) -> np.ndarray:
    from . import glycans
    out = []
    for r, name in enumerate(eng.T.res_name):
        if eng.T.res_kind[r] == "sugar":
            a = glycans.anomeric(str(name))
            if a and a["c"] in eng.T.res_atoms[r]:
                out.append(eng.T.res_atoms[r][a["c"]])
    return np.asarray(out, np.int64)


def _free(eng, r: int, atom: str) -> bool:
    """No other sugar's anomeric carbon within 2.4 A of this atom."""
    c = eng.x[eng.T.res_atoms[r][atom]]
    an = _anomeric_atoms(eng)
    an = an[eng.T.atom_res[an] != r]
    return not len(an) or float(np.linalg.norm(eng.x[an] - c, axis=1).min()) > 2.4


def _hydroxyls(eng, r: int) -> list:
    """The free O / N of residue r that could carry a sugar (one heavy neighbour; not its own anomeric O)."""
    from . import glycans
    at = eng.T.res_atoms[r]
    name = str(eng.T.res_name[r])
    if name in ("ASN", "SER", "THR"):
        cand = [{"ASN": "ND2", "SER": "OG", "THR": "OG1"}[name]]
    else:
        a = glycans.anomeric(name)
        cand = [k for k in at if k[0] == "O" and (a is None or k != a["leave"])]
    out = []
    for k in cand:
        if k in at and _free(eng, r, k):
            try:
                _link_frame(eng, r, k)
            except ValueError:
                continue
            out.append(k)
    return out


def _frame(p0, p1, p2):
    """Orthonormal rows (..., 3, 3): e1 along p0 -> p1, e2 toward p2 in the plane, e3 = e1 x e2."""
    e1 = _unit(p1 - p0)
    v = p2 - p1
    e2 = _unit(v - (v * e1).sum(-1, keepdims=True) * e1)
    return np.stack([e1, e2, np.cross(e1, e2)], -2)


def _pose_frame(name: str, atom: str):
    """(a, b, turn) of a sugar pose's atom from the library's bonds alone (as _link_frame), None when it cannot carry one."""
    from . import glycans
    nb = glycans.heavy_neighbours(name)
    if len(nb.get(atom, ())) != 1:
        return None
    b = nb[atom][0]
    nb2 = [q for q in nb.get(b, ()) if q != atom]
    if not nb2:
        return None
    a = sorted(nb2, key=lambda q: (q[0] != "C", q))[0]
    turn = None
    if len(nb2) == 1:
        a0 = [q for q in nb.get(a, ()) if q != b]
        if a0:
            turn = (sorted(a0, key=lambda q: (q[0] == "C", q))[0], a)
    return a, b, turn


def _fit_core(eng, pa, pb, k0, a0, el_k: str, sugar: str, excl: list, step: float = 10.0, top: int = 1,
              others: np.ndarray | None = None, tg: bool = False) -> list:
    """Poses of `sugar` on the parent atom at k0 (bonded to pb, pb to pa; a0: pa's other neighbour when k0 may turn about
    pa-pb, else None): the `top` best distinct ones (dicts as fit_sugar's), best first. others: atoms not in the model
    that count as clashes too; tg: the turn a0-pa-pb-k near 180 deg costs TG_W."""
    from . import glycans
    A = glycans.anomeric(sugar)
    if A is None:
        raise ValueError(f"{sugar}: not a sugar of the restraint library")
    idl = ideal(sugar)
    if A["leave"] not in idl:
        raise ValueError(f"{sugar} has no {A['leave']} in the library")
    ks = [np.asarray(k0, np.float64)]
    if a0 is not None:                     # where the parent atom may sit: as it is, and turned about pa-pb (every OMEGA_STEP)
        bond0 = float(np.linalg.norm(k0 - pb))
        ang0 = float(np.degrees(np.arccos(np.clip(_unit(pa - pb) @ _unit(k0 - pb), -1, 1))))
        ks += list(place(a0, pa, pb, bond0, ang0, np.arange(-180.0, 180.0, OMEGA_STEP)))
    om = [0.0] * len(ks)
    if a0 is not None and tg:
        om = [TG_W * max(0.0, -math.cos(math.radians(float(dihedral(a0, pa, pb, kp))))) ** 2 for kp in ks]
    names = [q for q in idl if not q.startswith("_") and q != A["leave"]]
    els = [idl["_elements"][q] for q in names]
    ref = np.array([idl[q] for q in names])
    F0 = _frame(idl[A["leave"]], idl[A["c"]], idl[A["ring"]])
    local = (ref - idl[A["c"]]) @ F0.T                             # the ideal sugar in its anomeric frame
    ang_c = float(np.degrees(np.arccos(np.clip(_unit(idl[A["leave"]] - idl[A["c"]]) @ _unit(idl[A["ring"]] - idl[A["c"]]), -1, 1))))
    d_ring = float(np.linalg.norm(idl[A["ring"]] - idl[A["c"]]))
    g = np.arange(-180.0, 180.0, step)
    t1, t2 = (q.ravel() for q in np.meshgrid(g, g, indexing="ij"))
    bond, ang_k = glycans.LINK_BOND[el_k][0], glycans.LINK_ANGLE[el_k][0]
    z = np.array([{"C": 6, "N": 7, "O": 8}.get(e, 6) for e in els], np.float64)
    phi = glycans.exo_phi(sugar)
    prior = 0.0 if phi is None else PHI_W * (1.0 - np.cos(np.radians(t2 - phi)))   # the exo-anomeric torsion
    if el_k == "N":                                                   # the amide's plane: C1 anti to CB
        prior = prior + 4 * PHI_W * (1.0 - np.cos(np.radians(t1 - 180.0)))
    cand = []
    for kk, kp in enumerate(ks):
        for dang in LINK_ANGLE_SPREAD:                                        # the link angle a little open / closed too
            C = place(pa, pb, kp, bond, ang_k + dang, t1)                     # (P, 3) anomeric C
            Rg = _place_v(pb, kp, C, d_ring, ang_c, t2)                       # (P, 3) ring O
            F = _frame(np.broadcast_to(kp, C.shape), C, Rg)                   # (P, 3, 3)
            poses = C[:, None, :] + np.einsum("na,pab->pnb", local, F)
            dens = (_density(eng, poses) * z).sum(1) / z.sum()
            clash = _clash(eng, poses, excl, 2.8).sum(1)
            if others is not None and len(others):
                dd = np.linalg.norm(poses[:, :, None, :] - others[None, None], axis=-1).min(-1)
                clash = clash + (np.clip(2.8 - dd, 0, None) ** 2).sum(1)
            extra = -0.1 * (dang / 12.0) ** 2 - om[kk]
            if kk:                                                            # the parent atom moved: its density and clashes count
                extra += (8.0 * (_density(eng, kp[None])[0] - _density(eng, ks[0][None])[0]) / z.sum()) - 2.0 * float(_clash(eng, kp[None], excl, 2.6).sum())
            score = dens - 2.0 * clash + extra - prior
            for k in np.argsort(-score)[: max(4, 4 * top)]:
                cand.append(dict(names=names, els=els, xyz=poses[k], density=float(dens[k]), clash=float(clash[k]), score=float(score[k]),
                                 moved=None if kk == 0 else kp.copy(), torsions=(float(t1[k]), float(t2[k])), kp=kp, base=extra))
    cand.sort(key=lambda c: -c["score"])
    pool = []
    for c in cand:                                                            # distinct: atoms > 1 A apart on average
        if all(np.sqrt(((c["xyz"] - o["xyz"]) ** 2).sum(1).mean()) > 1.0 for o in pool):
            pool.append(c)
        if len(pool) >= top:
            break
    out = pool
    for c in out:
        c["poses"] = int(len(t1) * len(ks) * len(LINK_ANGLE_SPREAD))
        c.pop("kp", None)
        c.pop("base", None)
    return out[:top]


def fit_sugar(eng, r: int, atom: str, sugar: str, step: float = 10.0, top: int = 1):
    """The best pose of `sugar` on residue r's `atom` (see above): {names, els, xyz, density, clash, score, poses, moved:
    (parent atom index, new xyz) or None}; top > 1: a list of that many distinct poses, best first."""
    sugar = sugar.upper()
    at = eng.T.res_atoms[r]
    if atom not in at:
        raise ValueError(f"{eng.T.res_name[r]} has no {atom}")
    a, b, turn = _link_frame(eng, r, atom)
    x = eng.x
    el_k = "N" if atom.startswith("N") else "O"
    excl = [at[atom], at[b]]                                          # bonded to the new sugar (1-2, 1-3): not clashes
    if turn is not None:
        excl = excl + [at[a]]
    out = _fit_core(eng, x[at[a]], x[at[b]], x[at[atom]], None if turn is None else x[at[turn[0]]], el_k, sugar, excl,
                    step, top, tg=str(eng.T.res_name[r]) in TG_SUGARS and atom == "O6")
    for c in out:
        c["moved"] = None if c["moved"] is None else (int(at[atom]), c["moved"])
    return out if top > 1 else out[0]


def _sugar_build(eng, r: int, atom: str, fit: dict, sugar: str, extra: dict | None = None) -> dict:
    """The build dict (modelzone.apply_build) of a fitted sugar: appended at the model's end, numbered after its chain's last."""
    from . import glycans
    R = _residue_info(eng, r)
    num = _next_number(eng, R["chain"])
    new = _make(fit["names"], fit["els"], fit["xyz"], sugar, R["chain"], num, R["b"], het=True)
    link = glycans.short_name(sugar, atom, R["name"])
    out = dict(a0=eng.T.n, n_old=0, new=new, residue=eng.nres, neighbours=[r],
               what=f"add {link} {R['chain']}{num} on {R['name']} {R['chain']}{R['num']} {atom}",
               search=dict(poses=fit["poses"], density=round(fit["density"], 2), clash=round(fit["clash"], 3)),
               sugar=dict(name=sugar, atom=atom, parent=int(r), link=link))
    if fit.get("moved") is not None:
        out["start_moves"] = {fit["moved"][0]: fit["moved"][1]}
    if extra:
        out.update(extra)
    return out


def add_sugar(eng, r: int, sugar: str = "", atom: str = "", step: float = 10.0, tree: str = "auto") -> dict:
    """A sugar on residue r: an Asn ND2, a Ser OG / Thr OG1 or a free O of a sugar. sugar / atom empty: chosen from the
    glycan trees that fit what is built (glycans.TREES: the expected sugars on r), else from the standard linkages
    (glycans.LINKS), else (a sugar given) any free O of r; the candidates fitted (fit_sugar) and the best kept. Unlike
    next_sugar it builds even where the map reads little: the user asked for it."""
    from . import glycans
    name = str(eng.T.res_name[r])
    if name not in ("ASN", "SER", "THR") and eng.T.res_kind[r] != "sugar":
        raise ValueError("choose an Asn, Ser, Thr or a sugar")
    sugar, atom = (sugar or "").upper(), (atom or "").upper()
    if sugar and sugar not in glycans.SUGARS:
        raise ValueError(f"{sugar}: one of {', '.join(glycans.SUGARS)}")
    free = _hydroxyls(eng, r)
    if atom:
        if atom not in eng.T.res_atoms[r]:
            raise ValueError(f"{name} has no {atom}")
        if atom not in free:
            raise ValueError(f"{name} {atom} carries a sugar already (or cannot carry one)")
        free = [atom]
    if not free:
        raise ValueError(f"{name}: no free O / N to link a sugar to")
    cand = []
    try:
        for c in _tree_candidates(eng, r, tree, only_on=r):
            if c[1] in free and (not sugar or c[2] == sugar):
                cand.append(c[1:3])
    except ValueError:
        pass
    if not cand:
        cand = [(a, c) for p, a, c in glycans.LINKS if p == name and a in free and (not sugar or c == sugar)]
    if not cand and sugar:
        cand = [(a, sugar) for a in free]
    if not cand:
        raise ValueError(f"no standard sugar on {name} {'/'.join(free)}: choose one")
    cand = list(dict.fromkeys(cand))
    fits = [(fit_sugar(eng, r, a, s, step), a, s) for a, s in cand]
    f, a, s = max(fits, key=lambda t: t[0]["score"])
    return _sugar_build(eng, r, a, f, s, dict(candidates=[_cand_row(eng, r, a_, s_, f_) for f_, a_, s_ in fits]))


def _cand_row(eng, r, atom, sugar, f, supported=None) -> dict:
    from . import glycans
    out = dict(sugar=sugar, atom=atom, parent=int(r), link=glycans.short_name(sugar, atom, str(eng.T.res_name[r])),
               density=round(f["density"], 2), clash=round(f["clash"], 3))
    if supported is not None:
        out["supported"] = bool(supported)
    return out


def _tree_candidates(eng, r: int, tree: str = "auto", whole: bool = False, only_on: int | None = None) -> list:
    """[(parent residue, atom, sugar, [tree:node], order)]: what the trees expect next on r's glycan: on r's own subtree (r
    and the sugars beyond it), or the whole glycan (whole, or when r's subtree is complete); only_on: on that residue
    alone. order = the node's place in its tree's list (core first, then each branch from its root out)."""
    from . import glycans
    g = glycans.glycan(eng.T, r)
    if g is None:
        raise ValueError("choose an Asn, Ser, Thr or a sugar")
    names = glycans.trees_for(eng.T, g, tree)
    if not names:
        raise ValueError("the built glycan lies on none of the trees: choose the sugar by hand")
    out: dict = {}
    order: dict = {}
    for t in names:
        ids = [n["id"] for n in glycans.nodes(t)]
        for n, pr in glycans.place_on_tree(t, eng.T, g)["frontier"]:
            for a in n["atoms"]:
                if a not in eng.T.res_atoms[pr] or not _free(eng, pr, a):
                    continue
                for s in n["sugars"]:
                    out.setdefault((int(pr), a, s), []).append(f"{t}:{n['id']}")
                    order[(int(pr), a, s)] = min(order.get((int(pr), a, s), 99), ids.index(n["id"]))
    rows = sorted(((k[0], k[1], k[2], v, order[k]) for k, v in out.items()), key=lambda c: c[4])
    if only_on is not None:
        return [c for c in rows if c[0] == only_on]
    if whole:
        return rows
    sub, k = [r], 0                                   # r's subtree
    while k < len(sub):
        sub += [c for _a, c in g["children"].get(sub[k], [])]
        k += 1
    mine = [c for c in rows if c[0] in sub]
    return mine or rows


def next_sugar(eng, r: int, tree: str = "auto", whole: bool = False, support: float | None = None, step: float = 10.0) -> dict:
    """The next sugar of the glycan tree at residue r (a step of the N-linked glycan building of Emsley & Crispin 2018): the sugars the trees expect
    next (on r's subtree; past its end, anywhere on the glycan; whole: anywhere), each fitted (fit_sugar); built: the
    first in tree order (core before branches and decorations: a core fucose fitted first would take the next GlcNAc's
    density) that the map supports (density >= support, no clash), the best fit among the sugars at that place. Refused
    with the best candidate's numbers when none is supported."""
    cand = _tree_candidates(eng, r, tree, whole=whole)
    if not cand:
        raise ValueError("the tree is complete here: every sugar it expects is built")
    if support is None:
        support = support_level(eng)
    rows, best = [], None
    for pr, a, s, where, order in cand:
        f = fit_sugar(eng, pr, a, s, step)
        ok = f["density"] >= support and f["clash"] < 1.0
        rows.append(dict(_cand_row(eng, pr, a, s, f, ok), trees=where, order=order))
        if ok and (best is None or (order, -f["score"]) < (best[5], -best[0]["score"])):
            best = (f, pr, a, s, where, order)
    rows.sort(key=lambda q: -q["density"])
    if best is None:
        b = rows[0]
        raise ValueError(f"the map supports none of the {len(rows)} sugars expected next: best {b['link']} on residue "
                         f"{_label(eng, b['parent'])} {b['atom']} reads {b['density']:.2f} (needs {support:.2f})"
                         + (f", clash {b['clash']:.2f}" if b["clash"] >= 1.0 else ""))
    f, pr, a, s, where, _o = best
    return _sugar_build(eng, pr, a, f, s, dict(candidates=rows, trees=sorted({w.split(":")[0] for w in where}), support=support))


def _label(eng, r: int) -> str:
    R = _residue_info(eng, r)
    return f"{R['name']} {R['chain']}{R['num']}"


# ------------------------------------------------------------------------------------------------- waters and ions
def _map_stats(eng, v=None, lo=None, hi=None) -> tuple:
    """The map's mean / rmsd around the job's model (6 A beyond its atoms, solvent included), once per worker."""
    st = getattr(eng, "_map_stats", None)
    if st is None:
        if v is None:
            v = getattr(eng, "tvol", eng.vol).detach().cpu().numpy()
        if lo is None:
            n0 = np.asarray(v.shape[::-1], int)
            lo = np.clip(np.floor((eng.x.min(0) - 6.0 - eng.origin) / eng.apix).astype(int), 1, n0 - 2)
            hi = np.clip(np.ceil((eng.x.max(0) + 6.0 - eng.origin) / eng.apix).astype(int), 1, n0 - 2)
        whole = v[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
        st = eng._map_stats = (float(np.mean(whole)), float(np.std(whole))) if whole.size else (float(v.mean()), float(v.std()))
    return st


def map_peaks(eng, level: float, box=None):
    """Local maxima of the map (3 x 3 x 3) above `level` map rmsd, within the model's box: points (A), heights (rmsd).
    The rmsd is the map's around the job's model (6 A beyond its atoms, solvent included); box (centre, radius): only there.
    The map is the one the edits refine against (eng.tvol: the page's chosen map and B; the job's map by default)."""
    from scipy import ndimage
    v = getattr(eng, "tvol", eng.vol).detach().cpu().numpy()
    n0 = np.asarray(v.shape[::-1], int)                # x, y, z sizes (any box)
    x = eng.x
    lo = np.clip(np.floor((x.min(0) - 6.0 - eng.origin) / eng.apix).astype(int), 1, n0 - 2)
    hi = np.clip(np.ceil((x.max(0) + 6.0 - eng.origin) / eng.apix).astype(int), 1, n0 - 2)
    mu, sd = _map_stats(eng, v, lo, hi)
    if box is not None:
        c, rad = box
        lo = np.maximum(lo, np.floor((np.asarray(c) - rad - eng.origin) / eng.apix).astype(int))
        hi = np.minimum(hi, np.ceil((np.asarray(c) + rad - eng.origin) / eng.apix).astype(int))
    sub = v[lo[2] - 1:hi[2] + 2, lo[1] - 1:hi[1] + 2, lo[0] - 1:hi[0] + 2].astype(np.float64)
    s = (sub - mu) / max(sd, 1e-12)
    mx = ndimage.maximum_filter(s, size=3, mode="nearest")
    pk = np.argwhere((s == mx) & (s > level))
    pk = pk[(pk > 0).all(1) & (pk < np.array(s.shape) - 1).all(1)]
    if not len(pk):
        return np.zeros((0, 3)), np.zeros(0)
    # sub-voxel: a parabola per axis
    off = np.zeros((len(pk), 3))
    for ax in range(3):
        e = np.zeros(3, int)
        e[ax] = 1
        f0 = s[tuple(pk.T)]
        fm = s[tuple((pk - e).T)]
        fp = s[tuple((pk + e).T)]
        den = fm - 2 * f0 + fp
        off[:, ax] = np.where(den < 0, 0.5 * (fm - fp) / np.where(den == 0, -1, den), 0.0).clip(-0.5, 0.5)
    zyx = pk + off + (np.array([lo[2], lo[1], lo[0]]) - 1)
    pts = zyx[:, ::-1] * eng.apix + eng.origin
    return pts, s[tuple(pk.T)]


def find_waters(eng, level: float = 1.0, near=None, radius: float = 0.0, d_min: float = WATER_MIN_A, d_max: float = WATER_MAX_A,
                carbon_min: float = 3.0, spacing: float = 2.5) -> dict:
    """Water sites: map peaks above `level` rmsd with an N or O of the model (waters too) d_min - d_max away, no atom
    closer than d_min (no carbon closer than carbon_min), and >= spacing from each other and from the model's waters
    (higher peaks first; a site nearer a water already there is what Check placed would flag - its d_water). near +
    radius: only around a point. Sites the user dismissed (eng.not_water, NOT_WATER_A) are left out of points and
    marked not_water in sites."""
    from scipy.spatial import cKDTree
    t0 = __import__("time").perf_counter()
    pts, h = map_peaks(eng, level, (near, radius) if near is not None and radius > 0 else None)
    nw = np.asarray(getattr(eng, "not_water", None) or np.zeros((0, 3)), np.float64).reshape(-1, 3)
    out = dict(points=[], heights=[], partners=[], sites=[], seconds=0.0, level=level, not_water=nw.round(3).tolist())
    if len(pts):
        gone = cKDTree(nw).query(pts)[0] <= NOT_WATER_A if len(nw) else np.zeros(len(pts), bool)
        el = eng.T.el.astype(str) if hasattr(eng.T.el, "astype") else np.asarray(eng.T.el, str)
        tree = cKDTree(eng.x)
        d, _ = tree.query(pts)
        pol = np.flatnonzero(np.isin(el, ("N", "O")))
        dp, ip = cKDTree(eng.x[pol]).query(pts)
        car = np.flatnonzero(el == "C")
        dc = cKDTree(eng.x[car]).query(pts)[0] if len(car) else np.full(len(pts), 99.0)
        from . import modelgeom as mg
        wo = np.flatnonzero((el == "O") & np.isin(np.asarray(eng.T.res_name).astype(str)[np.asarray(eng.T.atom_res)], mg.WATER))
        dw = cKDTree(eng.x[wo]).query(pts)[0] if len(wo) else np.full(len(pts), 99.0)
        ok = (d >= d_min) & (dp <= d_max) & (dp >= d_min) & (dc >= carbon_min) & (dw >= spacing) & ~gone
        order = np.argsort(-h)
        kept = []
        for k in order:
            if not ok[k]:
                continue
            if kept and np.min(np.linalg.norm(pts[kept] - pts[k], axis=1)) < spacing:
                continue
            kept.append(int(k))
        out["points"] = pts[kept].round(3).tolist()
        out["heights"] = h[kept].round(2).tolist()
        out["partners"] = [int(pol[ip[k]]) for k in kept]
        out["xyz"] = eng._vox(pts[kept]) if kept else []
        # every candidate for the page's list and sliders (it filters them itself): peaks with an N / O within
        # SITE_POLAR_MAX and no atom nearer than SITE_ANY_MIN - their height, distances, H-bond partners, the partner
        cand = np.flatnonzero((d >= SITE_ANY_MIN) & (dp <= SITE_POLAR_MAX))
        cand = cand[np.argsort(-h[cand])][:SITE_MAX]
        if len(cand):
            ptree = cKDTree(eng.x[pol])
            hb = []                                  # N / O within SITE_POLAR_MAX (>= SITE_ANY_MIN), nearest first
            for k in cand:
                ii = [int(pol[i]) for i in ptree.query_ball_point(pts[k], SITE_POLAR_MAX)]
                dd = [float(np.linalg.norm(eng.x[a] - pts[k])) for a in ii]
                o_ = np.argsort(dd)[:8]
                hb.append([(ii[j], dd[j]) for j in o_ if dd[j] >= SITE_ANY_MIN])
            m = eng.model
            ch, num, rn, nm = (np.asarray(getattr(m, f)).astype(str) for f in ("chain", "resseq", "resname", "name"))
            lab = lambda a: f"{ch[a]} {num[a].strip()} {rn[a]} {nm[a].strip()}"          # noqa: E731
            vox = eng._vox(pts[cand])
            out["sites"] = [dict(xyz=list(vox[3 * i:3 * i + 3]) if isinstance(vox, list) else vox[i].tolist(),
                                 point=pts[k].round(3).tolist(), height=round(float(h[k]), 2),
                                 d_polar=round(float(dp[k]), 2), d_any=round(float(d[k]), 2), d_carbon=round(float(dc[k]), 2),
                                 d_water=round(float(min(dw[k], 99.0)), 2),
                                 hbonds=sum(1 for _, dd in hb[i] if d_min <= dd <= d_max), partner=lab(int(pol[ip[k]])),
                                 partners=[lab(a) for a, _ in hb[i]], partner_d=[round(dd, 2) for _, dd in hb[i]],
                                 not_water=bool(gone[k]))
                            for i, k in enumerate(cand)]
        else:
            out["sites"] = []
    out["seconds"] = round(__import__("time").perf_counter() - t0, 2)
    return out


def check_waters(eng, level: float = 1.0, numbers: bool = False) -> dict:
    """The model's waters that are not where a water can be: nearer than a hydrogen bond to another residue
    (modelgeom.water_contacts: < 2.2 A from an N / O, < 2.8 A from a C / S), or on a map value below `level` rmsd at
    their oxygen (the map the edits refine against, its rmsd around the model as map_peaks reads it). Returns
    {waters (count), bad: [{residue, key, why, d, sigma}], level}; numbers: + placed, every water's numbers as a
    find_waters site's (water_numbers: the page's Find waters sliders test them)."""
    from . import modelgeom as mg
    m = eng.edited_model(np.float64)
    r = mg.residues(m)
    wat = np.flatnonzero(np.isin(np.asarray(r["name"]).astype(str), mg.WATER))
    out = dict(waters=int(len(wat)), bad=[], level=float(level))
    if numbers:
        out["placed"] = []
    if not len(wat):
        return out
    wc = mg.water_contacts(m, r)
    oxy, sig = _water_sigma(eng, m, r, wat)
    for i, k in enumerate(wat):
        why = []
        d = wc["dist"][k]
        if np.isfinite(d):
            why.append(f"{d:.2f} A from {wc['what'][k]}")
        if sig[i] < level:
            why.append(f"map {sig[i]:.1f} rmsd at its oxygen (below {level:g})")
        if why:
            out["bad"].append(dict(residue=int(k), key=str(r["key"][k]), why="; ".join(why),
                                   d=None if not np.isfinite(d) else round(float(d), 2), sigma=round(float(sig[i]), 2)))
    if numbers:
        out["placed"] = water_numbers(eng, m, r, wat, oxy, sig)
    return out


def _water_sigma(eng, m, r, wat) -> tuple:
    """Per water its oxygen (atom row; else its first atom) and the map there (trilinear) in the map's rmsd around the
    model (map_peaks' units)."""
    from scipy import ndimage
    el = np.asarray(m.element).astype(str)
    oxy = []
    for k in wat:
        rows = np.arange(r["start"][k], r["end"][k])
        o = rows[el[rows] == "O"]
        oxy.append(int(o[0]) if len(o) else int(rows[0]))
    oxy = np.asarray(oxy, int)
    v = getattr(eng, "tvol", eng.vol).detach().cpu().numpy()
    mu, sd = _map_stats(eng, v)
    zyx = ((m.xyz[oxy] - eng.origin) / eng.apix)[:, ::-1]
    val = ndimage.map_coordinates(v, zyx.T, order=1, mode="nearest")
    return oxy, (val - mu) / max(sd, 1e-12)


def water_numbers(eng, m, r, wat, oxy, sig) -> list:
    """The model's waters with find_waters' numbers for a candidate site, so the page's sliders test a placed water as
    they test a site: height (the map at its oxygen, rmsd), d_polar / partner (nearest N / O), d_any, d_carbon, partners /
    partner_d (N / O within SITE_POLAR_MAX, >= SITE_ANY_MIN, nearest 8) - the water's own atoms left out, d_any over
    heavy atoms (an H-bond donor's H sits ~1.9 A from a good water) - and near_w [[j, d]]: the other waters' oxygens
    within SITE_POLAR_MAX (j: their index in this list)."""
    from scipy.spatial import cKDTree
    el = np.asarray(m.element).astype(str)
    x = np.asarray(m.xyz, np.float64)
    ar = np.asarray(r["atom_res"])
    ch, num, rn, nm = (np.asarray(getattr(m, f)).astype(str) for f in ("chain", "resseq", "resname", "name"))
    lab = lambda a: f"{ch[a]} {num[a].strip()} {rn[a]} {nm[a].strip()}"          # noqa: E731
    sets = {k: np.flatnonzero(f) for k, f in (("pol", np.isin(el, ("N", "O"))), ("heavy", ~np.isin(el, ("H", "D"))), ("c", el == "C"))}
    trees = {k: cKDTree(x[a]) if len(a) else None for k, a in sets.items()}
    otree, wpos = cKDTree(x[oxy]), {int(a): j for j, a in enumerate(oxy)}

    def nearest(kind, p, res, rad=None):              # [(atom, d)] of a kind not in residue res, nearest first
        a, t = sets[kind], trees[kind]
        if t is None:
            return []
        if rad is None:
            d, i = t.query(p, k=min(len(a), 8))
            hits = zip(np.atleast_1d(i), np.atleast_1d(d))
        else:
            ii = t.query_ball_point(p, rad)
            hits = [(i, float(np.linalg.norm(x[a[i]] - p))) for i in ii]
        return sorted(((int(a[i]), float(d)) for i, d in hits if ar[a[i]] != res), key=lambda q: q[1])

    out = []
    vox = eng._vox(x[oxy])
    for j, (k, a) in enumerate(zip(wat, oxy)):
        p = x[a]
        pol, hv, cc = nearest("pol", p, k), nearest("heavy", p, k), nearest("c", p, k)
        hb = [q for q in nearest("pol", p, k, SITE_POLAR_MAX)[:8] if q[1] >= SITE_ANY_MIN]
        near_w = [[wpos[int(oxy[i])], round(float(np.linalg.norm(x[oxy[i]] - p)), 2)]
                  for i in otree.query_ball_point(p, SITE_POLAR_MAX) if int(oxy[i]) != a]
        out.append(dict(residue=int(k), key=str(r["key"][k]), point=p.round(3).tolist(), xyz=vox[3 * j:3 * j + 3],
                        height=round(float(sig[j]), 2), d_polar=round(pol[0][1], 2) if pol else 99.0,
                        partner=lab(pol[0][0]) if pol else "", d_any=round(hv[0][1], 2) if hv else 99.0,
                        d_carbon=round(cc[0][1], 2) if cc else 99.0, partners=[lab(b) for b, _ in hb],
                        partner_d=[round(dd, 2) for _, dd in hb], near_w=sorted(near_w, key=lambda q: q[1])))
    return out


def snap(eng, point, radius: float = 1.5, level: float = 1.0):
    """The highest map peak within radius of the point (else the point)."""
    pts, h = map_peaks(eng, level, (np.asarray(point, np.float64), radius + 1.0))
    if len(pts):
        d = np.linalg.norm(pts - np.asarray(point), axis=1)
        k = np.flatnonzero(d <= radius)
        if len(k):
            return pts[k[np.argmax(h[k])]]
    return np.asarray(point, np.float64)


ION_MIN_A, ION_CARBON_MIN_A = 1.9, 2.6       # an ion's ligands (O / N) sit ~2.0 - 2.4 A away


def place_site(eng, point, kind: str = "HOH", radius: float = 1.5, level: float = 1.0) -> np.ndarray:
    """Where a water (or an ion) placed near the point goes: the highest map peak within radius (else the point itself)
    that keeps find_waters' distances to the model's heavy atoms - no N / O nearer than WATER_MIN_A, no C / S nearer
    than 3.0 A (ions: 1.9 / 2.6 A). A peak inside a residue's own density (its atom) is not taken: snap() alone put a
    water 1.5 A from a glutamine's oxygen, drawn bonded to it. ValueError naming the nearest atom when nowhere fits."""
    from scipy.spatial import cKDTree
    ion = kind.upper() not in ("HOH", "WATER")
    d_no, d_c = (ION_MIN_A, ION_CARBON_MIN_A) if ion else (WATER_MIN_A, 3.0)
    p0 = np.asarray(point, np.float64)
    pts, h = map_peaks(eng, level, (p0, radius + 1.0))
    if len(pts):
        k = np.flatnonzero(np.linalg.norm(pts - p0, axis=1) <= radius)
        pts, h = pts[k], h[k]
    cand = [pts[i] for i in np.argsort(-h)] + [p0] if len(pts) else [p0]
    el = eng.T.el.astype(str) if hasattr(eng.T.el, "astype") else np.asarray(eng.T.el, str)
    heavy = np.flatnonzero(~np.isin(el, ("H", "D")))
    if not len(heavy):
        return cand[0]
    tree = cKDTree(eng.x[heavy])
    worst = None
    for c in cand:
        bad = None
        for j in tree.query_ball_point(c, max(d_no, d_c)):
            a = heavy[j]
            d = float(np.linalg.norm(eng.x[a] - c))
            if d < (d_no if el[a] in ("N", "O") else d_c) and (bad is None or d < bad[0]):
                bad = (d, a)
        if bad is None:
            return np.asarray(c, np.float64)
        if worst is None or bad[0] < worst[0]:
            worst = bad
    d, a = worst
    who = f"{_label(eng, int(eng.T.atom_res[a]))} "
    raise ValueError(f"no place for {'an ion' if ion else 'a water'} here: {d:.2f} A from {who}{str(eng.model.name[a]).strip()} "
                     f"(a {'ion keeps' if ion else 'water keeps'} {d_no:g} A from an N / O and {d_c:g} A from a C; "
                     f"{'' if ion else 'Find waters places them 2.4 - 3.4 A from an N or O; '}this density may be the residue's own)")


def add_atoms(eng, kind: str, points, chain: str = "") -> dict:
    """Waters (kind HOH) or ions (IONS: MG, NA, CA, ZN, CL, K, MN, FE, ...) at these points, numbered after the chain's last number; the chain
    is the nearest atom's. Appended at the end of the model."""
    from scipy.spatial import cKDTree
    kind = kind.upper()
    if kind in ("WATER", "HOH"):
        kind, el, an = "HOH", "O", "O"
    elif kind in IONS:
        el = an = IONS[kind]
    else:
        raise ValueError(f"{kind}: a water (HOH) or an ion ({', '.join(IONS)})")
    P = np.asarray(points, np.float64).reshape(-1, 3)
    if not len(P):
        raise ValueError("no points")
    from .modelzone import cat_models
    tree = cKDTree(eng.x)
    d, near = tree.query(P)
    parts = []
    used: dict = {}
    for k, p in enumerate(P):
        ch = chain or str(eng.model.chain[near[k]])
        if ch not in used:
            used[ch] = int(_next_number(eng, ch))
        num = used[ch]
        used[ch] += 1
        b = float(np.mean(eng.b[tree.query_ball_point(p, 6.0)])) if len(tree.query_ball_point(p, 6.0)) else 30.0
        parts.append(_make([an], [el], p[None], kind, ch, num, b, het=True))
    new = cat_models(parts)
    return dict(a0=eng.T.n, n_old=0, new=new, residue=None, what=f"add {len(P)} {'water' if kind == 'HOH' else kind}{'s' if len(P) > 1 else ''}")
