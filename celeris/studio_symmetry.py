# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Copies of a model in the Studio (docs/studio.md "Assemblies and symmetry"): the deposited biological assemblies
(mmCIF pdbx_struct_assembly / _gen / pdbx_struct_oper_list, PDB REMARK 350), crystal symmetry mates within a distance
(the cell and space group) and a point-group or helical expansion of an asymmetric unit about a centre
(RELION's axis conventions: abinitio.symmetry_ops through modelstretch.symmetry_operators).

A model object of the scene (viewspec version 15) holds at most one of
  assembly: "1"                                  the assembly's copies, generated here from the file's operators
  symmetry: {group, center [x, y, z] | "map", rise, twist, copies}
  mates: {within, select}                        the symmetry mates of the model (an object made by symexp)
and cell: true (the unit cell's edges drawn). Copy k of chain A is named A-<suffix> (RCSB's assembly files: the
operator's id; symmetry and mates: the copy's number), the identity keeps A. studio.resolve draws an expanded object from
its source model's trace copied per copy (bonds and per-residue values included: the asymmetric unit is traced once) and
uses the expanded model (written once into the Studio's cache) for surfaces, interfaces and attributes."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading

import numpy as np
from . import pathmap

MAX_COPIES = 1000               # copies of one model (an icosahedral T = 16 capsid: 960 chains in 60 copies)
MAX_MATES = 500                 # symmetry mates found at most (> 500 is a mistake)
MAX_WITHIN = 30.0               # A: symexp's distance at most
CLASH_A = 2.2                   # heavy atoms of two copies closer than this: a clash
OVERLAP_A = 1.0                 # a copy whose C-alphas (P) mostly lie this close to another copy's duplicates it
OVERLAP_SHARE = 0.5
UNIT_CELL_MIN = 2.0             # A: a cell edge below this is no crystal (cryo-EM entries carry a 1 A cell)
GROUPS = re.compile(r"^(C\d{1,3}|D\d{1,3}|T|O|I|I1|I2)$")
SUFFIX = re.compile(r"^[A-Za-z0-9]{1,10}$")

_lock = threading.Lock()
_meta: dict = {}                # (path stamp) -> parsed metadata (assemblies, crystal, label asym ids)


# ---------------------------------------------------------------------------------------------- reading the file
def _stamp(path: str) -> tuple:
    st = os.stat(path)
    return (os.path.abspath(path), st.st_mtime_ns, st.st_size)


def _is_cif(path: str) -> bool:
    p = path.lower()
    return p.endswith((".cif", ".mmcif", ".cif.gz", ".mmcif.gz"))


def _have_gemmi() -> bool:
    try:
        import gemmi  # noqa: F401
        return True
    except ImportError:
        return False


class _Block:
    """The part of gemmi's cif.Block the assembly code uses (find_values / find_value / find over one category), on
    deposition.read_cif's items - so assemblies are read where gemmi is not installed (without it: 'its assemblies
    could not be read (No module named gemmi)'). Values come unquoted; '?' and '.' as written."""

    def __init__(self, items: dict):
        self.items = items

    def find_values(self, tag: str) -> list:
        return list(self.items.get(tag, []))

    def find_value(self, tag: str):
        v = self.items.get(tag)
        return v[0] if v else None


def _cif_block(path: str):
    if _have_gemmi():
        import gemmi
        doc = gemmi.cif.read(path)
        return doc.sole_block() if len(doc) == 1 else doc[0]
    import gzip
    from .deposition import read_cif
    op = gzip.open if path.lower().endswith(".gz") else open
    with op(path, "rt", encoding="utf-8", errors="replace") as fh:
        return _Block(read_cif(fh.read())["items"])


def _num(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _unquote(v):
    if isinstance(v, str) and len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
        return v[1:-1]
    return v


def _cif_value(block, *names):
    for n in names:
        v = block.find_value(n)
        if v is not None and v not in ("?", "."):
            if isinstance(block, _Block):
                return _unquote(v)
            import gemmi
            return gemmi.cif.as_string(v)
    return None


def _loop(block, cat: str, cols: list) -> list:
    """Rows of a category as dicts ('?' optional columns); [] when absent."""
    names = [c.lstrip("?") for c in cols]
    if isinstance(block, _Block):                       # (without gemmi: the category's columns, row by row)
        need = [c for c in cols if not c.startswith("?")]
        if any(cat + c not in block.items for c in need):
            return []
        n = max(len(block.items.get(cat + c, [])) for c in names)
        out = []
        for i in range(n):
            d = {}
            for c in names:
                v = block.items.get(cat + c)
                x = v[i] if v is not None and i < len(v) else None
                d[c] = None if x in (None, "?", ".") else _unquote(x)
            out.append(d)
        return out
    import gemmi
    t = block.find(cat, cols)
    if not len(t):
        return []
    out = []
    for row in t:
        d = {}
        for k, n in enumerate(names):
            if row.has(k):
                v = row[k]
                d[n] = None if v in ("?", ".") else gemmi.cif.as_string(v)
            else:
                d[n] = None
        out.append(d)
    return out


def expand_expression(expr: str) -> list:
    """An oper_expression -> the operator id lists it names, in order: '1', '1,2,5', '(1-60)', '(1-5)(6-10)' (a product:
    each of the first group times each of the second, the second applied first - mmCIF), 'P', '(X0)(1-60)'."""
    s = str(expr or "").replace(" ", "").strip("'\"")
    if not s:
        raise ValueError("an empty operator expression")
    groups = re.findall(r"\(([^()]*)\)", s) if "(" in s else [s]
    if "(" in s and re.sub(r"\([^()]*\)", "", s):
        raise ValueError(f"operator expression {expr!r}: text outside parentheses")
    lists = []
    for g in groups:
        ids = []
        for item in g.split(","):
            if not item:
                continue
            m = re.fullmatch(r"(-?\d+)-(-?\d+)", item)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if abs(b - a) > 10000:
                    raise ValueError(f"operator range {item} is too long")
                ids += [str(k) for k in range(a, b + 1)] if a <= b else [str(k) for k in range(a, b - 1, -1)]
            else:
                ids.append(item)
        if not ids:
            raise ValueError(f"operator expression {expr!r}: an empty group")
        lists.append(ids)
    out = [[x] for x in lists[0]]
    for L in lists[1:]:
        out = [a + [b] for a in out for b in L]
    return out


def _cif_meta(path: str) -> dict:
    block = _cif_block(path)
    # (the first model's atoms, in file order: modelval.read_cif's rows)
    col = lambda n: block.find_values("_atom_site." + n)          # noqa: E731 - (a column: C++ speed, no row objects)
    asym = auth = None
    la = col("label_asym_id")
    if len(la):
        la = np.asarray(list(la), dtype=str)
        mdl = col("pdbx_PDB_model_num")
        keep = (np.asarray(list(mdl), dtype=str) == str(mdl[0])) if len(mdl) == len(la) else np.ones(len(la), bool)
        asym = np.char.strip(la[keep], "'\"")
        au = col("auth_asym_id")
        if len(au) == len(keep):
            auth = np.asarray(list(au), dtype=str)[keep]
    opers = {}
    cols = ["id", "?type", "?name", "?symmetry_operation"] + [f"?matrix[{i}][{j}]" for i in (1, 2, 3) for j in (1, 2, 3)] \
        + [f"?vector[{i}]" for i in (1, 2, 3)]
    for r in _loop(block, "_pdbx_struct_oper_list.", cols):
        R = np.array([[_num(r[f"matrix[{i}][{j}]"], float(i == j)) for j in (1, 2, 3)] for i in (1, 2, 3)])
        t3 = np.array([_num(r[f"vector[{i}]"]) for i in (1, 2, 3)])
        opers[str(r["id"])] = dict(R=R, t=t3, type=r.get("type") or "", name=r.get("name") or "",
                                   symop=r.get("symmetry_operation") or "")
    asm = {}
    for r in _loop(block, "_pdbx_struct_assembly.", ["id", "?details", "?method_details", "?oligomeric_details",
                                                     "?oligomeric_count"]):
        asm[str(r["id"])] = dict(id=str(r["id"]), details=r.get("details") or "", method=r.get("method_details") or "",
                                 oligomeric=r.get("oligomeric_details") or "", count=r.get("oligomeric_count"), gens=[])
    for r in _loop(block, "_pdbx_struct_assembly_gen.", ["assembly_id", "oper_expression", "asym_id_list"]):
        a = asm.setdefault(str(r["assembly_id"]), dict(id=str(r["assembly_id"]), details="", method="", oligomeric="",
                                                        count=None, gens=[]))
        asyms = [x.strip() for x in str(r["asym_id_list"] or "").split(",") if x.strip()]
        a["gens"].append(dict(expr=str(r["oper_expression"]), asyms=asyms, chains=None))
    cell = None
    vals = [_cif_value(block, f"_cell.{k}") for k in ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta",
                                                     "angle_gamma")]
    sg = _cif_value(block, "_symmetry.space_group_name_H-M", "_space_group.name_H-M_alt", "_space_group.name_hm_alt")
    if all(v is not None for v in vals[:3]):
        cell = dict(cell=[_num(v, 90.0 if k >= 3 else 0.0) for k, v in enumerate(vals)], group=sg or "")
    return dict(asym=asym, auth=auth, opers=opers, assemblies=list(asm.values()), cell=cell)


def _pdb_meta(path: str) -> dict:
    _need_gemmi("the assemblies of a PDB-format file (mmCIF is read without it)")
    import gemmi
    st = gemmi.read_structure(path)
    opers, asms = {}, []
    for a in st.assemblies:
        e = dict(id=str(a.name), details="", method="", oligomeric=str(a.oligomeric_details or ""), count=None, gens=[])
        for g in a.generators:
            names = []
            for op in g.operators:
                nm0 = nm = str(op.name) or str(len(opers) + 1)
                tr = op.transform
                R, t = np.array(tr.mat.tolist()), np.array(tr.vec.tolist())
                k = 2                               # (BIOMT serials restart in each biomolecule: a number already
                while nm in opers and not (np.allclose(opers[nm]["R"], R) and np.allclose(opers[nm]["t"], t)):
                    nm, k = f"{nm0}_{k}", k + 1     # taken by another matrix gets a name of its own)
                opers[nm] = dict(R=R, t=t, type=str(op.type or ""), name="", symop="")
                names.append(nm)
            e["gens"].append(dict(expr=",".join(names), asyms=None, chains=[str(c) for c in g.chains]))
        asms.append(e)
    cell = None
    if st.cell.a > 0:
        c = st.cell
        cell = dict(cell=[c.a, c.b, c.c, c.alpha, c.beta, c.gamma], group=str(st.spacegroup_hm or ""))
    return dict(asym=None, auth=None, opers=opers, assemblies=asms, cell=cell)


def meta(path: str) -> dict:
    """The file's assemblies, operators, crystal cell and per-atom label asym ids (cached per file)."""
    key = _stamp(path)
    with _lock:
        if key in _meta:
            return _meta[key]
    d = _cif_meta(path) if _is_cif(path) else _pdb_meta(path)
    with _lock:
        if len(_meta) > 16:
            _meta.clear()
        _meta[key] = d
    return d


# ---------------------------------------------------------------------------------------------- assemblies
def _compose(opers: dict, ids: list) -> tuple:
    """Operators applied right to left (mmCIF '(X0)(1-60)': 1 - 60 first, then X0) -> (R, t, name)."""
    R, t = np.eye(3), np.zeros(3)
    for i in reversed(ids):
        if i not in opers:
            raise ValueError(f"operator {i} is not in the file's pdbx_struct_oper_list")
        o = opers[i]
        R, t = o["R"] @ R, o["R"] @ t + o["t"]
    return R, t, "x".join(ids)


def _is_identity(R, t) -> bool:
    return bool(np.allclose(R, np.eye(3), atol=1e-5) and np.allclose(t, 0, atol=1e-4))


def list_assemblies(path: str, m=None) -> list:
    """The file's biological assemblies: [{id, details, oligomeric, copies (operators), chains (polymer chains drawn),
    atoms}] (m: the model, for the counts)."""
    d = meta(path)
    out = []
    for a in d["assemblies"]:
        try:
            plan = _assembly_plan(d, a["id"], m) if m is not None else None
        except ValueError:
            plan = None
        ops = set()
        for g in a["gens"]:
            try:
                ops |= {"x".join(x) for x in expand_expression(g["expr"])}
            except ValueError:
                pass
        e = dict(id=a["id"], details=a["details"], oligomeric=a["oligomeric"], copies=len(ops))
        if a.get("count") not in (None, ""):
            try:
                e["count"] = int(a["count"])
            except ValueError:
                pass
        if plan is not None:
            e["atoms"] = int(sum(len(c["atoms"]) for c in plan))
            e["chains"] = int(sum(len(set(np.asarray(m.chain)[c["atoms"]].astype(str))) for c in plan))
        out.append(e)
    return out


def _assembly_plan(d: dict, aid: str, m) -> list:
    """Copies of assembly aid: [{n, name (operator id), R, t, atoms (indices into m), suffix, tag}] in the file's order."""
    a = next((x for x in d["assemblies"] if x["id"] == str(aid)), None)
    if a is None:
        have = ", ".join(x["id"] for x in d["assemblies"]) or "none"
        raise ValueError(f"no assembly {aid} in the file (its assemblies: {have})")
    n = len(m)
    chains = np.asarray(m.chain).astype(str)
    if d["asym"] is not None and len(d["asym"]) != n:
        raise ValueError(f"the file's atoms ({len(d['asym'])}) and the model's ({n}) differ: cannot map the assembly's chains")
    copies, by_name = [], {}
    for g in a["gens"]:
        if g["asyms"] is not None and d["asym"] is not None:
            sel = np.isin(d["asym"], g["asyms"])
        elif g["chains"] is not None:
            sel = np.isin(chains, g["chains"])
        else:                                               # (a cif without label_asym_id: the asym ids as chains)
            sel = np.isin(chains, g["asyms"] or [])
        idx = np.flatnonzero(sel)
        if not len(idx):
            continue
        for ids in expand_expression(g["expr"]):
            R, t, name = _compose(d["opers"], ids)
            if name in by_name:                             # (the same operator on more chains: one copy)
                c = by_name[name]
                c["atoms"] = np.union1d(c["atoms"], idx)
                continue
            if len(copies) >= MAX_COPIES:
                raise ValueError(f"assembly {aid} has more than {MAX_COPIES} copies")
            o = d["opers"].get(ids[0], {})
            tag = dict(op=name, type=" x ".join(d["opers"][i]["type"] for i in ids if d["opers"][i]["type"]))
            if len(ids) == 1 and o.get("symop"):
                tag["symop"] = o["symop"]
            c = dict(n=len(copies) + 1, name=name, R=R, t=t, atoms=idx, suffix="" if _is_identity(R, t) else name, tag=tag)
            copies.append(c)
            by_name[name] = c
    if not copies:
        raise ValueError(f"assembly {aid} names no atoms of the model")
    return copies


# ---------------------------------------------------------------------------------------------- crystal symmetry
def crystal(path: str) -> dict | None:
    """The model's crystal: {cell [a, b, c, alpha, beta, gamma], group (H-M), ops (count)} or None when the file has no
    cell, or the 1 A cell of a cryo-EM entry (refused by name in mates())."""
    c = meta(path)["cell"]
    if not c:
        return None
    return dict(c, crystal=bool(min(c["cell"][:3]) >= UNIT_CELL_MIN and c["group"]))


def _need_gemmi(what: str):
    if not _have_gemmi():
        raise ValueError(f"{what} needs gemmi (the space group's operators and the cell): pip install gemmi")


def _cell_ops(c: dict):
    """(gemmi UnitCell, [(Rf, tf, triplet)] fractional operators of the space group)."""
    _need_gemmi("symmetry mates")
    import gemmi
    cell = gemmi.UnitCell(*c["cell"])
    sg = gemmi.find_spacegroup_by_name(c["group"])
    if sg is None:
        raise ValueError(f"space group {c['group']!r} is not one gemmi knows")
    ops = []
    for op in sg.operations():
        Rf = np.array(op.rot, float) / op.DEN
        tf = np.array(op.tran, float) / op.DEN
        ops.append((Rf, tf, op.triplet()))
    return cell, ops


def cell_corners(path: str) -> list | None:
    """The unit cell's 8 corners (A, the model's frame: fractional 0 / 1 orthogonalized) or None."""
    c = crystal(path)
    if not c or not c["crystal"]:
        return None
    _need_gemmi("the unit cell")
    import gemmi
    cell = gemmi.UnitCell(*c["cell"])
    out = []
    for f in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)):
        p = cell.orthogonalize(gemmi.Fractional(*f))
        out.append([round(p.x, 3), round(p.y, 3), round(p.z, 3)])
    return out


def _no_crystal(path: str) -> str:
    c = crystal(path)
    if not c:
        return "the model has no unit cell (no CRYST1 / _cell): no crystal symmetry to expand"
    if min(c["cell"][:3]) < UNIT_CELL_MIN:
        return (f"the model's cell is {c['cell'][0]:g} x {c['cell'][1]:g} x {c['cell'][2]:g} A - a cryo-EM entry's "
                "placeholder, not a crystal: use symmetry #N <group> (the map's point group) instead")
    return f"the model's space group {c['group']!r} is not known"


def mates_plan(path: str, m, within: float, select_mask=None) -> list:
    """The symmetry mates of model m with any atom within `within` A of the model (or of the atoms in select_mask):
    every space-group operator x every cell shift but the identity -> copies [{n, R, t, atoms,
    suffix, tag {op (x,y,z triplet), cell [i, j, k]}}] numbered 2, 3, ... (copy 1: the model itself)."""
    from scipy.spatial import cKDTree
    c = crystal(path)
    if not c or not c["crystal"]:
        raise ValueError(_no_crystal(path))
    if not (0 < within <= MAX_WITHIN):
        raise ValueError(f"symexp: within 0 .. {MAX_WITHIN:g} A")
    cell, ops = _cell_ops(c)
    X = np.asarray(m.xyz, np.float64)
    heavy = ~np.isin(np.asarray(m.element).astype(str), ("H", "D"))
    ref = heavy if select_mask is None else (heavy & np.asarray(select_mask, bool))
    if not ref.any():
        raise ValueError("symexp: the selection names no atoms of the model")
    Xr, Xh = X[ref], X[heavy]
    O = np.array(cell.orth.mat.tolist())
    Fm = np.array(cell.frac.mat.tolist())
    fv = np.array(cell.frac.vec.tolist())
    tree = cKDTree(Xr)
    cr, rr = Xr.mean(0), float(np.sqrt(((Xr - Xr.mean(0)) ** 2).sum(1).max()))
    cm, rm = Xh.mean(0), float(np.sqrt(((Xh - Xh.mean(0)) ** 2).sum(1).max()))
    hmin = min(cell.volume / (cell.a * cell.b * math.sin(math.radians(cell.gamma))),
               cell.volume / (cell.b * cell.c * math.sin(math.radians(cell.alpha))),
               cell.volume / (cell.a * cell.c * math.sin(math.radians(cell.beta))))
    reach = rr + rm + within
    span = int(math.ceil(reach / hmin)) + 1
    out = []
    for k, (Rf, tf, trip) in enumerate(ops):
        # x' = O (Rf (F x + fv) + tf + s) = (O Rf F) x + O (Rf fv + tf + s)
        R = O @ Rf @ Fm
        t0 = O @ (Rf @ fv + tf)
        c0 = R @ cm + t0
        s0 = np.round(Fm @ (cr - c0)).astype(int)            # (the cell shift that brings the mate's centre nearest)
        for i in range(-span, span + 1):
            for j in range(-span, span + 1):
                for l in range(-span, span + 1):
                    s = s0 + np.array([i, j, l])
                    t = t0 + O @ s
                    if _is_identity(R, t):
                        continue
                    if np.linalg.norm(c0 + O @ s - cr) > reach:
                        continue
                    Y = Xh @ R.T + t
                    d, _ = tree.query(Y, distance_upper_bound=within)
                    if not np.isfinite(d).any():
                        continue
                    if len(out) >= MAX_MATES:
                        raise ValueError(f"symexp: more than {MAX_MATES} mates within {within:g} A")
                    out.append(dict(R=R, t=t, d=float(d.min()), tag=dict(op=trip, cell=[int(x) for x in s], opn=k + 1)))
    out.sort(key=lambda e: (e["tag"]["opn"], e["tag"]["cell"]))
    allidx = np.arange(len(m))
    return [dict(n=k + 2, name=f"{e['tag']['op']} {tuple(e['tag']['cell'])}", R=e["R"], t=e["t"], atoms=allidx,
                 suffix=str(k + 2), tag=dict(e["tag"], closest=round(e["d"], 2))) for k, e in enumerate(out)]


# ---------------------------------------------------------------------------------------------- point groups
def symmetry_plan(m, group: str, centre, rise: float = 0.0, twist: float = 0.0, copies: int = 0, frame=None) -> list:
    """The model's copies by a point group (Cn about z, the Dn 2-fold about x, T / O / I as RELION's) about centre (A),
    times a helical screw (twist deg, rise A along z) for k in -copies .. copies: p -> S (p - c) + c + t; the identity
    is copy 1 (the model itself). The axes and the centre are the scene's (the map's); frame = the object's transform
    (M, u: scene = M file + u), so the copies are made in the file's coordinates such that, moved by the transform, they
    are the scene's copies: R' = M^T S M, t' = M^T (S u - S c + c + t - u)."""
    from .modelstretch import symmetry_operators
    g = str(group or "C1").upper()
    if not GROUPS.match(g):
        raise ValueError(f"symmetry: {group!r} is not a point group (C1 - Cn, D2 - Dn, T, O, I)")
    if g[0] in "CD" and not (1 <= int(g[1:]) <= 120):
        raise ValueError("symmetry: Cn / Dn with n from 1 to 120")
    ops = symmetry_operators(g, rise, twist, int(copies))
    if len(ops) > MAX_COPIES:
        raise ValueError(f"symmetry: {len(ops)} copies, more than {MAX_COPIES}")
    c = np.asarray(centre, np.float64).reshape(3)
    M, u = (np.eye(3), np.zeros(3)) if frame is None else (np.asarray(frame[0], np.float64), np.asarray(frame[1], np.float64).reshape(3))
    allidx = np.arange(len(m))
    out = []
    for k, (S, t) in enumerate(ops):
        Sx = np.asarray(S, np.float64)
        R = M.T @ Sx @ M
        tt = M.T @ (Sx @ u - Sx @ c + c + np.asarray(t, np.float64) - u)
        out.append(dict(n=k + 1, name=str(k + 1), R=R, t=tt, atoms=allidx, suffix="" if k == 0 else str(k + 1),
                        tag=dict(op=f"{g} operator {k + 1}" if not rise else f"{g} x screw operator {k + 1}")))
    if len(out) == 1:
        raise ValueError("symmetry: C1 without helical copies makes no copy (give a group such as C3 or D2, or rise / "
                         "twist / copies)")
    return out


# ---------------------------------------------------------------------------------------------- building
def _renamed(chains: np.ndarray, suffix: str) -> np.ndarray:
    return chains if not suffix else np.char.add(np.char.add(chains.astype(str), "-"), suffix)


def planned_atoms(plan: list) -> int:
    """The atoms an expansion's plan makes (before it is built)."""
    n = 0
    for c in plan:
        a = np.asarray(c["atoms"])
        n += int(np.count_nonzero(a)) if a.dtype == bool else int(a.size)
    return n


def build(m, plan: list):
    """The expanded model (copies one after another, chains renamed) and the per-atom copy number."""
    from dataclasses import replace
    from . import modelval as mv
    from .modelzone import cat_models
    parts, owner = [], []
    for c in plan:
        sub = mv.subset(m, c["atoms"])
        X = np.asarray(sub.xyz, np.float64) @ c["R"].T + c["t"]
        ch = _renamed(np.asarray(sub.chain).astype(str), c["suffix"])
        parts.append(replace(sub, xyz=X, chain=ch, ss=None, links=None))
        owner.append(np.full(len(sub), c["n"], np.int32))
    x = cat_models(parts)
    ss = []
    if m.ss:                                                # (disulfides: each copy's, renamed; keys 'A:22')
        for c in plan:
            have = set(np.asarray(m.chain)[c["atoms"]].astype(str))
            for a, b in m.ss:
                ca, cb = str(a).split(":", 1)[0], str(b).split(":", 1)[0]
                if ca in have and cb in have:
                    rn = (lambda k: k if not c["suffix"] else k.split(":", 1)[0] + "-" + c["suffix"] + ":" + k.split(":", 1)[1])
                    ss.append((rn(str(a)), rn(str(b))))
    x.ss = ss or None
    return x, np.concatenate(owner) if owner else np.zeros(0, np.int32)


def check_copies(x, owner: np.ndarray, first: int | None = None) -> dict:
    """How the copies meet: the closest approach of heavy atoms of copy `first` (default the lowest number) to any
    other copy (A, the two atoms), the atom pairs closer than CLASH_A and the copies that duplicate another (most of
    their C-alphas within OVERLAP_A: a wrong centre or a group applied to a model that has it already). For a point group
    or a symmetric assembly every pair of copies is like a pair with copy 1."""
    from scipy.spatial import cKDTree
    el = np.asarray(x.element).astype(str)
    # (heavy atoms; waters and ions left out: one on a symmetry axis meets its own copies)
    rn = np.asarray(x.resname).astype(str)
    heavy = ~np.isin(el, ("H", "D")) & ~np.isin(rn, ("HOH", "WAT", "DOD", "H2O")) & ~(np.asarray(x.het, bool) & (np.char.str_len(rn) <= 2))
    if first is None:
        first = int(owner.min()) if len(owner) else 1
    a = np.flatnonzero(heavy & (owner == first))
    b = np.flatnonzero(heavy & (owner != first))
    out = dict(copies=int(len(np.unique(owner))), closest=None, pair=None, clashes=0, overlapping=[])
    if not len(a) or not len(b):
        return out
    X = np.asarray(x.xyz, np.float64)
    lo, hi = X[a].min(0) - 8.0, X[a].max(0) + 8.0
    near = b[np.all((X[b] >= lo) & (X[b] <= hi), axis=1)]
    if not len(near):
        return out
    tb = cKDTree(X[near])
    d, j = tb.query(X[a], distance_upper_bound=8.0)
    ok = np.isfinite(d)
    if ok.any():
        i = int(np.argmin(np.where(ok, d, np.inf)))
        key = lambda q: f"{x.chain[q]}:{str(x.resseq[q]).strip()}:{x.name[q]}"     # noqa: E731
        out["closest"] = round(float(d[i]), 2)
        out["pair"] = [key(a[i]), key(near[j[i]])]
        out["clashes"] = int((d < CLASH_A).sum())
    nm = np.asarray(x.name).astype(str)
    key_atoms = (nm == "CA") | (nm == "P")
    ta = cKDTree(X[a])
    for k in np.unique(owner):
        if k == first:
            continue
        q = np.flatnonzero((owner == k) & key_atoms)
        if not len(q):
            continue
        dq, _ = ta.query(X[q], distance_upper_bound=OVERLAP_A)
        if (dq < OVERLAP_A).mean() >= OVERLAP_SHARE:
            out["overlapping"].append(int(k))
    return out


# ---------------------------------------------------------------------------------------------- an object's expansion
def expansion_of(o: dict) -> dict | None:
    """The object's expansion (one of assembly, symmetry, mates) as a dict of its own, or None."""
    for k in ("assembly", "symmetry", "mates"):
        if o.get(k) not in (None, "", {}):
            return {k: o[k]}
    return None


def key_of(path: str, how: dict) -> str:
    st = _stamp(path)
    h = hashlib.sha1(json.dumps([st[1], st[2], os.path.basename(path), how], sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def plan_for(path: str, m, how: dict, centre=None, select_mask=None, frame=None) -> list:
    """The copies an expansion makes of model m (read from path); frame: the object's transform (symmetry_plan)."""
    if "assembly" in how:
        return _assembly_plan(meta(path), str(how["assembly"]), m)
    if "symmetry" in how:
        s = how["symmetry"]
        if centre is None:
            raise ValueError("symmetry: the centre is not known (center map needs a map in the scene; or center x,y,z) - "
                             "for a deposited entry its own assemblies hold the deposited operators: assembly #1 list")
        return symmetry_plan(m, s.get("group", "C1"), centre, s.get("rise") or 0.0, s.get("twist") or 0.0,
                             int(s.get("copies") or 0), frame=frame)
    if "mates" in how:
        s = how["mates"]
        return mates_plan(path, m, float(s.get("within", 6.0)), select_mask)
    raise ValueError(f"not an expansion: {how!r}")


def select_mask(m, text: str):
    """The Studio's selection forms the server reads for symexp: 'A', 'A:10-50', 'A, B:5' (chains and residue ranges)."""
    if not text:
        return None
    ch = np.asarray(m.chain).astype(str)
    num = np.asarray([int(re.sub(r"[^\d-]", "", str(s)) or 0) for s in m.resseq])
    out = np.zeros(len(m), bool)
    for item in str(text).split(","):
        item = item.strip().lstrip("/")
        if not item:
            continue
        mm = re.fullmatch(r"([A-Za-z0-9]{1,4}(?:-[A-Za-z0-9]{1,10})?|\*)(?::(-?\d+)(?:-(-?\d+))?)?", item)
        if not mm:
            raise ValueError(f"symexp: select {item!r} - chains and residue ranges ('A', 'A:10-50') only")
        c, a, b = mm.group(1), mm.group(2), mm.group(3)
        sel = np.ones(len(m), bool) if c == "*" else ch == c
        if a is not None:
            lo, hi = sorted((int(a), int(b if b is not None else a)))
            sel &= (num >= lo) & (num <= hi)
        out |= sel
    if not out.any():
        raise ValueError(f"symexp: select {text!r} names no atoms")
    return out


def describe(plan: list, check: dict | None, how: dict) -> dict:
    """What resolve tells the page about an expanded object: its copies (number, name, chains' suffix, tag) and the
    copies' check."""
    return dict(kind=next(iter(how)), copies=[dict(n=c["n"], name=c["name"], suffix=c["suffix"], **c["tag"]) for c in plan],
                check=check)


def write_expanded(path: str, x) -> None:
    """The expanded model as mmCIF (temp + replace); gz never (studio.read_model reads it back by its stamp)."""
    from . import modelval as mv
    tmp = path + ".part"
    mv.write_cif(tmp, x, name="expanded")
    pathmap.replace(tmp, path)


# ---------------------------------------------------------------------------------------------- the spec's keys
OBJECT_KEYS = ("assembly", "symmetry", "mates", "cell")


def check_object(v: dict, o: dict, where: str, errs: list) -> None:
    """A model object's copies (viewspec version 15) into o: assembly "1" (an id of the file's pdbx_struct_assembly /
    REMARK 350), symmetry {group Cn | Dn | T | O | I, center "map" | [x, y, z] (A), rise A, twist deg, copies n (the
    helical copies on each side)}, mates {within A, select: chains / residue ranges}, cell true (the unit cell's
    edges). At most one of assembly, symmetry and mates."""
    given = [k for k in ("assembly", "symmetry", "mates") if v.get(k) not in (None, "", {})]
    if len(given) > 1:
        errs.append(f"{where}: one of assembly, symmetry and mates (got {', '.join(given)})")
        return
    a = v.get("assembly")
    if a not in (None, ""):
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,16}", str(a)):
            errs.append(f"{where}.assembly: an assembly's id ('1', '2' ...), got {a!r}")
        else:
            o["assembly"] = str(a)
    s = v.get("symmetry")
    if s not in (None, {}):
        if not isinstance(s, dict) or set(s) - {"group", "center", "rise", "twist", "copies"}:
            errs.append(f"{where}.symmetry: {{group, center, rise, twist, copies}} expected, got {s!r:.120}")
        else:
            d = {}
            g = str(s.get("group") or "C1").upper()
            if not GROUPS.match(g) or (g[0] in "CD" and not 1 <= int(g[1:]) <= 120):
                errs.append(f"{where}.symmetry.group: C1 - C120, D2 - D120, T, O, I (or I1, I2), got {s.get('group')!r}")
            else:
                d["group"] = g
            c = s.get("center", "map")
            if c == "map":
                d["center"] = "map"
            elif isinstance(c, (list, tuple)) and len(c) == 3 and all(isinstance(x, (int, float)) and math.isfinite(x)
                                                                     and abs(x) < 1e6 for x in c):
                d["center"] = [float(x) for x in c]
            else:
                errs.append(f"{where}.symmetry.center: 'map' or [x, y, z] (A), got {c!r}")
            for k, lo, hi in (("rise", -1000.0, 1000.0), ("twist", -360.0, 360.0)):
                if s.get(k) not in (None, 0, 0.0):
                    x = s[k]
                    if not isinstance(x, (int, float)) or not math.isfinite(x) or not lo <= x <= hi:
                        errs.append(f"{where}.symmetry.{k}: {lo:g} .. {hi:g}, got {x!r}")
                    else:
                        d[k] = float(x)
            if s.get("copies") not in (None, 0):
                n = s["copies"]
                if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 500:
                    errs.append(f"{where}.symmetry.copies: 1 .. 500 helical copies on each side, got {n!r}")
                else:
                    d["copies"] = n
            if any(s.get(k) is not None for k in ("rise", "twist", "copies")) and not ("rise" in d and "copies" in d):
                errs.append(f"{where}.symmetry: helical copies need a rise (not 0: a stack without rise is a point "
                            "group, Cn) and copies, and twist")
            if "group" in d and "center" in d:
                o["symmetry"] = d
    mt = v.get("mates")
    if mt not in (None, {}):
        if not isinstance(mt, dict) or set(mt) - {"within", "select"}:
            errs.append(f"{where}.mates: {{within (A), select}} expected, got {mt!r:.120}")
        else:
            w = mt.get("within", 6.0)
            if not isinstance(w, (int, float)) or isinstance(w, bool) or not 0 < w <= MAX_WITHIN:
                errs.append(f"{where}.mates.within: 0 .. {MAX_WITHIN:g} A, got {w!r}")
            else:
                d = {"within": float(w)}
                sel = mt.get("select")
                if sel:
                    if not re.fullmatch(r"[\w\s,:*/-]{1,400}", str(sel)):
                        errs.append(f"{where}.mates.select: chains and residue ranges ('A', 'A:10-50'), got {sel!r}")
                    else:
                        d["select"] = str(sel)
                o["mates"] = d
    if v.get("cell") is not None:
        if not isinstance(v["cell"], bool):
            errs.append(f"{where}.cell: true or false, got {v['cell']!r}")
        elif v["cell"]:
            o["cell"] = True


# ---------------------------------------------------------------------------------------------- built copies, cached
_built: dict = {}               # key -> {model, owner, plan, check, src, how, centre, select, file}
MAX_BUILT_ATOMS = 6_000_000     # expanded models kept in memory at most (atoms)


def expanded(cache: str, path: str, m0, how: dict, centre=None, select: str = "", frame=None) -> dict:
    """The expansion `how` of model m0 (read from path) about centre: {key, model, owner (per atom: its copy), plan,
    check, file (where the expanded mmCIF is or will be: ensure_file)}. Built once per file, expansion, centre and frame
    (a point group's: the object's transform, symmetry_plan)."""
    c = None if centre is None else [round(float(v), 4) for v in np.asarray(centre, float).reshape(3)]
    if frame is not None and "symmetry" not in how:
        frame = None                                       # (assemblies and mates are the file's own operators)
    fr = None if frame is None else np.round(np.hstack([np.asarray(frame[0], float), np.asarray(frame[1], float).reshape(3, 1)]), 6).ravel().tolist()
    key = key_of(path, dict(how=how, centre=c, select=select or "") | ({"frame": fr} if fr else {}))
    with _lock:
        e = _built.get(key)
        if e is not None:
            _built[key] = _built.pop(key)                  # (most recent last)
            return e
    mask = select_mask(m0, select) if select else None
    plan = plan_for(path, m0, how, c, mask, frame=frame)
    n = planned_atoms(plan)
    from .studio import MAX_ATOMS
    if n > MAX_ATOMS:               # (refused before the copies are made: an I expansion of a large model is ~60 x its atoms)
        raise ValueError(f"{len(plan)} copies of {n // max(len(plan), 1):,} atoms make {n:,} atoms, more than the {MAX_ATOMS:,} a scene draws")
    x, owner = build(m0, plan)
    e = dict(key=key, model=x, owner=owner, plan=plan, check=check_copies(x, owner), src=path, how=how, centre=c,
             select=select or "", file=os.path.join(cache, "expanded", key + ".cif"))
    with _lock:
        _built[key] = e
        while len(_built) > 1 and sum(len(v["model"]) for v in _built.values()) > MAX_BUILT_ATOMS:
            _built.pop(next(iter(_built)))
    return e


def ensure_file(e: dict) -> str:
    """The expanded model written as mmCIF into the Studio's cache (once) and known to studio.read_model by its stamp
    (no parse of the file it just wrote) -> its path."""
    from . import studio
    p = e["file"]
    if not os.path.isfile(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        write_expanded(p, e["model"])
    studio._models.get(studio._stamp(p), lambda: (e["model"], None))
    return p


def by_key(key: str) -> dict | None:
    with _lock:
        return _built.get(str(key or ""))


def map_centre(path: str) -> list:
    """A map's centre (A, the model's frame): its origin + (n // 2) x the voxel size per axis - the point its
    reconstruction's symmetry axes pass through (RELION's convention; modelstretch.map_centre)."""
    import mrcfile
    from .maputil import mrc_axes, mrc_origin
    with mrcfile.open(path, header_only=True, permissive=True) as fh:
        h = fh.header
        nf, axes = (int(h.nx), int(h.ny), int(h.nz)), mrc_axes(h)     # (the file's axes: MAPC / MAPR / MAPS)
        n = np.array([nf[axes.index(k)] for k in (1, 2, 3)], float)
        vs = np.array([float(fh.voxel_size.x), float(fh.voxel_size.y), float(fh.voxel_size.z)])
    o = np.asarray(mrc_origin(path, float(vs[0])), float)
    if not np.any([float(h.origin.x), float(h.origin.y), float(h.origin.z)]):     # (n?start: each axis by its own voxel)
        st = (float(h.nxstart), float(h.nystart), float(h.nzstart))
        o = np.array([st[axes.index(k)] for k in (1, 2, 3)]) * vs
    return [round(float(v), 4) for v in o + (n // 2) * vs]
