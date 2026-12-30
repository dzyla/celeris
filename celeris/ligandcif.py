# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Restraint dictionaries for ligands the restraint library lacks or that a user changed: the monomer-library mmCIF that
AceDRG, eLBOW (Phenix), Grade and Celeris itself write (_chem_comp, _chem_comp_atom, _chem_comp_bond, _chem_comp_angle,
_chem_comp_tor, _chem_comp_plane_atom, _chem_comp_chir), read, checked and used by refinement (restraints.build through
restraints.register_monomers), or made here from RDKit (a default dependency, imported only when a restraint is made).

    E = parse(text)["LIG"]                     # one entry: atoms (names, elements, energy types, ideal xyz), bonds,
                                               # angles, torsions, chiral centres, planes - by atom name
    v = validate(E, model_atoms=names)          # {ok, errors, warnings, counts}: every term's atoms defined, units, esds
    mon = to_monomer(E)                         # restraints.py's compact entry (heavy atoms + riding H lengths)
    text = write(E)                             # the same format back (what a job keeps beside its model)
    E = from_rdkit(rdkit_mol(smiles="..."), "LIG")   # ETKDG conformer + MMFF94 (UFF where MMFF has no parameters)

Units: distances in A, angles in degrees (a dictionary in nm, pm or radians is refused with the reason). Bond lengths:
`value_dist` (the monomer library's X-ray / electron-cloud distance, which refinement in a map uses) else
`value_dist_nucleus`. Hydrogens are kept in the file and ride on their heavy atoms in refinement (their bond lengths
only, as for the library's own entries).

From RDKit (Riniker & Landrum 2015 ETKDG embedding; Halgren 1996 MMFF94 optimisation; Rappe et al. 1992 UFF where MMFF
has no parameters, e.g. iron): bonds and angles = the optimised conformer's values (esd 0.02 A; 1.5 deg in rings, 2.0
between heavy atoms, 3.0 with a hydrogen), one torsion per rotatable bond (the conformer's value, esd 20 deg, period 3
sp3-sp3 / 6 sp2-sp3 / 2 sp2-sp2), a plane per aromatic ring and per conjugated sp2 group (its atoms and their direct
neighbours, esd 0.02 A), chiral centres (assigned: the conformer's hand; unassigned: "both"). Measured against the CCD's
ideal coordinates and geostd's entries for ATP, NAG and HEM: scripts/ligand_restraints_eval.py.

Storage: a dictionary registered in the editor is kept in the project's models/restraints/<CODE>.cif and listed in the
edit folder's ligand_restraints.json; a RefineModel job (setting `ligand_restraints`, and the dictionaries of the job it
starts from) copies its files into its own folder (ligand_restraints/ + ligand_restraints.json) and refines with them.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re

import numpy as np
from . import pathmap

DIR = os.path.join("models", "restraints")          # the project's dictionaries (beside models/ccd)
LIST = "ligand_restraints.json"                     # the edit folder's / a job's list of them
ELEMENTS = set(("H D HE LI BE B C N O F NE NA MG AL SI P S CL AR K CA SC TI V CR MN FE CO NI CU ZN GA GE AS SE BR KR RB SR "
                "Y ZR NB MO TC RU RH PD AG CD IN SN SB TE I XE CS BA LA CE PR ND SM EU GD TB DY HO ER TM YB LU HF TA W RE OS "
                "IR PT AU HG TL PB BI U X").split())
METALS = set("LI BE NA MG AL K CA SC TI V CR MN FE CO NI CU ZN GA RB SR Y ZR MO RU RH PD AG CD IN SN CS BA LA W RE OS IR PT "
             "AU HG TL PB".split())
CODE_RE = re.compile(r"[A-Za-z0-9]{1,5}")
BOND_MIN_A, BOND_MAX_A = 0.6, 3.2                   # a bond outside this is not in A (or not a bond)
BOND_ESD, METAL_ESD, H_ANGLE_ESD, RING_ANGLE_ESD, ANGLE_ESD = 0.02, 0.05, 3.0, 1.5, 2.0
TOR_ESD, PLANE_ESD = 20.0, 0.02
CIS_TRANS_ESD = 10.0            # the dihedral of a double bond's stated E / Z, of a secondary amide (degrees)
EMBED_TRIES, EMBED_TIMEOUT_S = 200, 20           # ETKDG's attempts and time per embedding
IDEAL_BOND_TOL_A = 0.10                             # ideal coordinates and bond targets disagree beyond this rms: a warning
# electron-cloud X-H lengths (the monomer library's value_dist; refinement's riding hydrogens), A
X_H = {"C": 0.97, "C_AR": 0.93, "N": 0.86, "O": 0.82, "S": 1.20, "P": 1.40, "B": 1.10, "SE": 1.30}


# ------------------------------------------------------------------------------------------------- reading
def _tokens(text: str) -> list:
    """mmCIF tokens: quoted strings, ;text fields (one token), comments dropped."""
    out, buf = [], None
    for ln in text.splitlines():
        if buf is not None:
            if ln.startswith(";"):
                out.append("\n".join(buf))
                buf = None
            else:
                buf.append(ln)
            continue
        if ln.startswith(";"):
            buf = [ln[1:]]
            continue
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        for m in re.finditer(r"'(?:[^']|'(?=\S))*'|\"(?:[^\"]|\"(?=\S))*\"|\S+", s):
            t = m.group(0)
            if t.startswith("#"):
                break
            out.append(t[1:-1] if t[0] in "'\"" and len(t) > 1 else t)
    return out


def _blocks(text: str) -> dict:
    """{data block name: {category: [row dicts]}}: loops and single key - value items alike."""
    toks = _tokens(text)
    res, name, i = {}, "", 0
    while i < len(toks):
        t = toks[i]
        if t.lower().startswith("data_"):
            name = t[5:]
            res.setdefault(name, {})
            i += 1
        elif t.lower() == "loop_":
            i += 1
            cols = []
            while i < len(toks) and toks[i].startswith("_"):
                cols.append(toks[i])
                i += 1
            vals = []
            while i < len(toks) and not toks[i].startswith("_") and toks[i].lower() != "loop_" \
                    and not toks[i].lower().startswith("data_"):
                vals.append(toks[i])
                i += 1
            if cols and "." in cols[0]:
                cat = cols[0].split(".")[0].lower()
                names = [c.split(".", 1)[1].lower() for c in cols]
                rows = [dict(zip(names, vals[k:k + len(names)])) for k in range(0, len(vals) - len(names) + 1, len(names))]
                res.setdefault(name, {}).setdefault(cat, []).extend(rows)
        elif t.startswith("_") and "." in t and i + 1 < len(toks):
            cat, key = t.split(".", 1)
            rows = res.setdefault(name, {}).setdefault(cat.lower(), [])
            if not rows:
                rows.append({})
            rows[0][key.lower()] = toks[i + 1]
            i += 2
        else:
            i += 1
    return res


def _f(x, default=None):
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _nm(s) -> str:
    s = str(s or "").strip()
    return "" if s in (".", "?") else s           # (quotes are the tokenizer's: a prime in O5' is the name's)


def is_restraint_cif(text: str) -> bool:
    """A monomer-library dictionary (bond targets), not a CCD entry (coordinates and bond orders only)."""
    low = text.lower()
    return "_chem_comp_bond." in low and ("value_dist" in low or "_chem_comp_angle." in low)


def parse(text: str, source: str = "") -> dict:
    """{code: entry} of every compound a dictionary file holds (a data_comp_list block names them; each data_comp_<CODE>
    block holds its atoms and restraints; a file of one block without comp_list is read too)."""
    B = _blocks(text)
    listed = {}
    for k, cats in B.items():
        for r in cats.get("_chem_comp", []):
            cid = _nm(r.get("id") or r.get("three_letter_code"))
            if cid:
                listed[cid.upper()] = r
    out = {}
    for bname, cats in B.items():
        if "_chem_comp_atom" not in cats:
            continue
        atoms = cats["_chem_comp_atom"]
        codes = list(dict.fromkeys(_nm(a.get("comp_id")).upper() for a in atoms if _nm(a.get("comp_id")))) or \
            [(bname[5:] if bname.lower().startswith("comp_") else bname).upper() or "LIG"]
        for code in codes:
            def mine(rows):
                return [r for r in rows if not _nm(r.get("comp_id")) or _nm(r.get("comp_id")).upper() == code]
            info = listed.get(code) or (cats.get("_chem_comp") or [{}])[0]
            out[code] = _entry(code, info, {c: mine(v) for c, v in cats.items()}, source)
    if not out:
        raise ValueError("no _chem_comp_atom loop: not a restraint dictionary (monomer-library mmCIF)")
    return out


def _entry(code: str, info: dict, cats: dict, source: str) -> dict:
    names, el, et, chg, xyz = [], [], [], [], []
    for a in cats.get("_chem_comp_atom", []):
        n = _nm(a.get("atom_id"))
        names.append(n)
        el.append(_nm(a.get("type_symbol")).upper())
        et.append(_nm(a.get("type_energy")) or _nm(a.get("type_symbol")).upper())
        chg.append(_f(a.get("charge"), _f(a.get("partial_charge"), 0.0)) or 0.0)
        p = None
        for kx in (("x", "y", "z"), ("pdbx_model_cartn_x_ideal", "pdbx_model_cartn_y_ideal", "pdbx_model_cartn_z_ideal"),
                   ("model_cartn_x", "model_cartn_y", "model_cartn_z")):
            v = [_f(a.get(k)) for k in kx]
            if None not in v:
                p = v
                break
        xyz.append(p if p is not None else [np.nan] * 3)
    bonds = []
    for r in cats.get("_chem_comp_bond", []):
        d = _f(r.get("value_dist"), _f(r.get("value_dist_nucleus")))
        s = _f(r.get("value_dist_esd"), _f(r.get("value_dist_nucleus_esd"), BOND_ESD))
        bonds.append((_nm(r.get("atom_id_1")), _nm(r.get("atom_id_2")), d, s,
                      _nm(r.get("type") or r.get("value_order") or "single").lower(),
                      _f(r.get("value_dist_nucleus"), d)))
    angles = [(_nm(r.get("atom_id_1")), _nm(r.get("atom_id_2")), _nm(r.get("atom_id_3")), _f(r.get("value_angle")),
               _f(r.get("value_angle_esd"), 3.0)) for r in cats.get("_chem_comp_angle", [])]
    tors = [(_nm(r.get("id")) or f"var_{k + 1}", _nm(r.get("atom_id_1")), _nm(r.get("atom_id_2")), _nm(r.get("atom_id_3")),
             _nm(r.get("atom_id_4")), _f(r.get("value_angle"), 0.0), _f(r.get("value_angle_esd"), 0.0),
             int(_f(r.get("period"), 0) or 0)) for k, r in enumerate(cats.get("_chem_comp_tor", []))]
    chir = [(_nm(r.get("id")) or f"chir_{k + 1}", _nm(r.get("atom_id_centre")), _nm(r.get("atom_id_1")),
             _nm(r.get("atom_id_2")), _nm(r.get("atom_id_3")), _nm(r.get("volume_sign")).lower())
            for k, r in enumerate(cats.get("_chem_comp_chir", []))]
    planes = {}
    for r in cats.get("_chem_comp_plane_atom", []):
        planes.setdefault(_nm(r.get("plane_id")) or "plan-1", []).append((_nm(r.get("atom_id")), _f(r.get("dist_esd"), PLANE_ESD)))
    return dict(code=code, title=_nm(info.get("name")), group=_nm(info.get("group")) or "non-polymer", atoms=names, el=el,
                et=et, charge=chg, xyz=np.asarray(xyz, float).reshape(-1, 3), bonds=bonds, angles=angles, tors=tors,
                chir=chir, planes=planes, source=source, notes=[])


def read(path: str) -> dict:
    with open(path, encoding="utf-8", errors="replace") as f:
        return parse(f.read(), source=os.path.basename(path))


# ------------------------------------------------------------------------------------------------- checking
def _heavy(E) -> list:
    return [a for a, e in zip(E["atoms"], E["el"]) if e not in ("H", "D")]


def validate(E: dict, model_atoms=None) -> dict:
    """The dictionary checked before refinement uses it: errors (refused) and warnings (kept, said). model_atoms: the
    heavy-atom names of a residue of this code in the model (every one must be in the dictionary; dictionary atoms the
    residue lacks are listed)."""
    err, warn = [], []
    names = E["atoms"]
    known = set(names)
    if not names:
        err.append("no atoms")
    if len(known) != len(names):
        dup = sorted({a for a in names if names.count(a) > 1})
        err.append(f"atom names repeat: {', '.join(dup[:8])}")
    bad_el = sorted({e for e in E["el"] if e not in ELEMENTS})
    if bad_el:
        err.append(f"unknown element symbols: {', '.join(bad_el)}")
    if not CODE_RE.fullmatch(E["code"] or ""):
        err.append(f"compound code {E['code']!r}: 1-5 letters / digits")

    def undefined(kind, rows, idx):
        miss = sorted({r[i] for r in rows for i in idx if r[i] not in known})
        if miss:
            err.append(f"{kind} name atoms the dictionary does not define: {', '.join(miss[:8])}")
    undefined("bonds", E["bonds"], (0, 1))
    undefined("angles", E["angles"], (0, 1, 2))
    undefined("torsions", E["tors"], (1, 2, 3, 4))
    undefined("chiral centres", E["chir"], (1, 2, 3, 4))
    undefined("planes", [(a,) for p in E["planes"].values() for a, _ in p], (0,))
    d = np.array([b[2] for b in E["bonds"] if b[2] is not None], float)
    if any(b[2] is None for b in E["bonds"]):
        err.append("bonds without a length (value_dist / value_dist_nucleus)")
    if len(d):
        if d.max() < 0.4:
            err.append(f"bond lengths {d.min():.3f} - {d.max():.3f}: nm, not A (x 10)")
        elif d.min() > 50:
            err.append(f"bond lengths {d.min():.0f} - {d.max():.0f}: pm, not A (/ 100)")
        else:
            off = [f"{b[0]}-{b[1]} {b[2]:.2f}" for b in E["bonds"] if b[2] is not None and not BOND_MIN_A <= b[2] <= BOND_MAX_A
                   and not ({_el(E, b[0]), _el(E, b[1])} & METALS)]
            if off:
                err.append(f"bond lengths outside {BOND_MIN_A}-{BOND_MAX_A} A: {', '.join(off[:6])}")
    if any(b[3] is not None and b[3] <= 0 for b in E["bonds"]):
        err.append("bond esds must be > 0")
    a = np.array([x[3] for x in E["angles"] if x[3] is not None], float)
    if any(x[3] is None for x in E["angles"]):
        err.append("angles without a value")
    if len(a):
        if a.max() <= math.pi + 1e-6:
            err.append(f"angles {a.min():.3f} - {a.max():.3f}: radians, not degrees")
        elif a.min() <= 0 or a.max() > 180.0:
            err.append(f"angles outside (0, 180] degrees: {a.min():.1f} - {a.max():.1f}")
    if any(x[4] is not None and x[4] <= 0 for x in E["angles"]):
        err.append("angle esds must be > 0")
    odd = [f"{c[1]} {c[5]!r}" for c in E["chir"] if c[5][:3] not in ("pos", "neg", "bot")]
    if odd:                                      # (left unrestrained in hand: kept as "both")
        warn.append(f"chiral centres with a volume_sign other than positive / negative / both, held as both: "
                    f"{', '.join(odd[:6])}")
    for pid, p in E["planes"].items():
        if len(p) < 3:
            err.append(f"plane {pid}: {len(p)} atoms (3 or more)")
    heavy = _heavy(E)
    nb = {x: set() for x in names}
    for b in E["bonds"]:
        if b[0] in nb and b[1] in nb:
            nb[b[0]].add(b[1])
            nb[b[1]].add(b[0])
    if len(heavy) > 1:                           # (a heavy atom bonded to hydrogens alone floats free in refinement)
        hs_ = set(heavy)
        lone = [x for x in heavy if not (nb.get(x, set()) & hs_)]
        if lone:
            err.append(f"heavy atoms without a bond to another heavy atom: {', '.join(lone[:8])}")
    hs = [x for x, e in zip(names, E["el"]) if e in ("H", "D")]
    loose_h = [x for x in hs if len(nb.get(x, ())) != 1]
    if loose_h:
        warn.append(f"hydrogens not bonded to exactly one atom (left out of riding): {', '.join(loose_h[:6])}")
    # angles: every pair of bonds at a heavy atom should have one (else that geometry is held by nothing)
    have = {(x[0], x[1], x[2]) for x in E["angles"]} | {(x[2], x[1], x[0]) for x in E["angles"]}
    need = [(p, c, q) for c in heavy for p in nb[c] for q in nb[c] if p < q and _el(E, p) not in ("H", "D")
            and _el(E, q) not in ("H", "D") and not ({_el(E, p), _el(E, q), _el(E, c)} & METALS)]
    missing = [t for t in need if t not in have]
    if need and len(missing) > 0.1 * len(need):
        warn.append(f"{len(missing)} of {len(need)} heavy-atom angles have no restraint (e.g. {'-'.join(missing[0])})")
    # ideal coordinates against the bond targets
    X = {x: p for x, p in zip(names, np.asarray(E["xyz"], float))}
    dev = [np.linalg.norm(X[b[0]] - X[b[1]]) - (b[5] if b[5] is not None else b[2]) for b in E["bonds"]
           if b[0] in X and b[1] in X and np.isfinite(X[b[0]]).all() and np.isfinite(X[b[1]]).all() and b[2] is not None]
    has_xyz = bool(len(names)) and np.isfinite(np.asarray(E["xyz"], float)).all()
    if dev:
        rms = float(np.sqrt(np.mean(np.square(dev))))
        if rms > IDEAL_BOND_TOL_A:
            warn.append(f"the file's coordinates and its bond targets differ by {rms:.2f} A rms (coordinates are only a "
                        "start; the targets are used)")
    if not has_xyz:
        warn.append("no coordinates for every atom: ideal ones made from the restraints when placed")
    miss_model, extra_model = [], []
    if model_atoms is not None:
        hset = set(heavy)
        extra_model = sorted({x for x in model_atoms if x not in hset})
        miss_model = sorted(hset - set(model_atoms))
        if extra_model:
            err.append(f"the model's residue has atoms the dictionary lacks: {', '.join(extra_model[:8])}")
        if miss_model:
            warn.append(f"the dictionary's atoms missing from the model's residue: {', '.join(miss_model[:8])}")
    counts = dict(atoms=len(names), heavy=len(heavy), hydrogens=len(hs), bonds=len(E["bonds"]), angles=len(E["angles"]),
                  torsions=len(E["tors"]), chiral=len(E["chir"]), planes=len(E["planes"]))
    return dict(ok=not err, errors=err, warnings=warn, counts=counts, coordinates=bool(has_xyz),
                model_missing=miss_model, model_extra=extra_model)


def _el(E, a):
    try:
        return E["el"][E["atoms"].index(a)]
    except ValueError:
        return ""


# ------------------------------------------------------------------------------------------------- restraints.py's form
def to_monomer(E: dict) -> dict:
    """The entry in restraints.py's library form: heavy atoms by index, each hydrogen as its parent's riding length;
    `ideal` = the file's heavy-atom coordinates (when every one has them), `user` = where it came from."""
    heavy = _heavy(E)
    ix = {a: i for i, a in enumerate(heavy)}
    el = {a: e for a, e in zip(E["atoms"], E["el"])}
    et = {a: t for a, t in zip(E["atoms"], E["et"])}
    bonds, h = [], {}
    for a, b, d, s, _t, _dn in E["bonds"]:
        if a in ix and b in ix:
            bonds.append([ix[a], ix[b], float(d), float(s or BOND_ESD)])
        elif a in ix and el.get(b) in ("H", "D"):
            h.setdefault(a, []).append([b, float(d)])
        elif b in ix and el.get(a) in ("H", "D"):
            h.setdefault(b, []).append([a, float(d)])
    angles = [[ix[a], ix[b], ix[c], float(v), float(s or 3.0)] for a, b, c, v, s in E["angles"]
              if a in ix and b in ix and c in ix]
    tors = [[ix[a], ix[b], ix[c], ix[d], float(v), float(s), int(p), tid] for tid, a, b, c, d, v, s, p in E["tors"]
            if a in ix and b in ix and c in ix and d in ix and s and s > 0 and p < 72]
    chir = []
    nbh = {}
    for a_, b_, *_r in E["bonds"]:
        nbh.setdefault(a_, []).append(b_)
        nbh.setdefault(b_, []).append(a_)
    Xall = {a_: p_ for a_, p_ in zip(E["atoms"], np.asarray(E["xyz"], float))}
    for _id, c, a, b, d, sg in E["chir"]:
        sign = 1 if sg.startswith("pos") else -1 if sg.startswith("neg") else 0
        q = [a, b, d]
        hs_ = [k for k, x in enumerate(q) if x not in ix]
        if c not in ix or len(hs_) > 1:
            continue
        if hs_:                                  # a hydrogen named (AceDRG does on CH centres): the centre's other heavy
            k = hs_[0]                           # neighbour in its place, the hand turned (the two sit on opposite
            other = [x for x in nbh.get(c, []) if x in ix and x not in q]   # sides of the other two's plane) - or as
            if len(other) != 1:                  # the file's coordinates say
                continue
            q2 = list(q)
            q2[k] = other[0]
            if sign:
                P = [Xall.get(x) for x in [c] + q + [other[0]]]
                if all(x is not None and np.isfinite(x).all() for x in P):
                    v0 = float((P[1] - P[0]) @ np.cross(P[2] - P[0], P[3] - P[0]))
                    Pq = [Xall[x] for x in [c] + q2]
                    v1 = float((Pq[1] - Pq[0]) @ np.cross(Pq[2] - Pq[0], Pq[3] - Pq[0]))
                    sign = sign if v0 * v1 > 0 else -sign
                else:
                    sign = -sign
            q = q2
        chir.append([ix[c], ix[q[0]], ix[q[1]], ix[q[2]], sign])
    planes = []
    for p in E["planes"].values():
        q = [ix[a] for a, _ in p if a in ix]
        if len(q) >= 4:
            planes.append([q, float(min(s for _, s in p) or PLANE_ESD)])
    X = {a: p for a, p in zip(E["atoms"], np.asarray(E["xyz"], float))}
    ideal = {a: [float(v) for v in X[a]] for a in heavy} if heavy and all(np.isfinite(X[a]).all() for a in heavy) else None
    return dict(group=E.get("group") or "non-polymer", atoms=heavy, el=[el[a] for a in heavy], et=[et[a] for a in heavy],
                bonds=bonds, angles=angles, tors=tors, chir=chir, planes=planes, h=h, ideal=ideal,
                alt={k: v for k, v in (E.get("alt") or {}).items() if v in ix},
                prot={c: g for c, g in (E.get("prot") or {}).items() if c in ix},
                user=dict(code=E["code"], source=E.get("source", ""), title=E.get("title", "")))


# ------------------------------------------------------------------------------------------------- writing
def _q(s) -> str:
    s = str(s)
    if not s:
        return "."
    if re.search(r"[\s'\"]", s) or s[0] in "_#$;[]" or s.lower().startswith(("data_", "loop_")):
        return f'"{s}"' if '"' not in s else f"'{s}'"
    return s


def write(E: dict) -> str:
    """The entry as a monomer-library dictionary (the format AceDRG / eLBOW / Grade write; Refmac, Phenix and Coot read)."""
    c = E["code"]
    heavy = _heavy(E)
    L = ["# restraint dictionary written by Celeris (celeris/ligandcif.py)" + (f": {E['source']}" if E.get("source") else ""),
         "global_", "_lib_name celeris", "_lib_version 1", "#", "data_comp_list", "loop_", "_chem_comp.id",
         "_chem_comp.three_letter_code", "_chem_comp.name", "_chem_comp.group", "_chem_comp.number_atoms_all",
         "_chem_comp.number_atoms_nh", "_chem_comp.desc_level",
         f"{_q(c)} {_q(c[:3])} {_q(E.get('title') or c)} {_q(E.get('group') or 'non-polymer')} {len(E['atoms'])} {len(heavy)} .",
         "#", f"data_comp_{c}", "loop_"]
    L += [f"_chem_comp_atom.{k}" for k in ("comp_id", "atom_id", "type_symbol", "type_energy", "charge", "x", "y", "z")]
    X = np.asarray(E["xyz"], float)
    for k, a in enumerate(E["atoms"]):
        p = X[k] if k < len(X) else [np.nan] * 3
        xs = " ".join(f"{v:.4f}" if np.isfinite(v) else "?" for v in p)
        L.append(f"{_q(c)} {_q(a)} {E['el'][k]} {_q(E['et'][k])} {int(round(E['charge'][k] or 0))} {xs}")
    if E["bonds"]:
        L += ["#", "loop_"] + [f"_chem_comp_bond.{k}" for k in ("comp_id", "atom_id_1", "atom_id_2", "type", "value_dist",
                                                                  "value_dist_esd", "value_dist_nucleus",
                                                                  "value_dist_nucleus_esd")]
        for a, b, d, s, t, dn in E["bonds"]:
            L.append(f"{_q(c)} {_q(a)} {_q(b)} {t or 'single'} {d:.3f} {s or BOND_ESD:.3f} {dn if dn is not None else d:.3f} "
                     f"{s or BOND_ESD:.3f}")
    if E["angles"]:
        L += ["#", "loop_"] + [f"_chem_comp_angle.{k}" for k in ("comp_id", "atom_id_1", "atom_id_2", "atom_id_3",
                                                                   "value_angle", "value_angle_esd")]
        L += [f"{_q(c)} {_q(a)} {_q(b)} {_q(x)} {v:.2f} {s:.2f}" for a, b, x, v, s in E["angles"]]
    if E["tors"]:
        L += ["#", "loop_"] + [f"_chem_comp_tor.{k}" for k in ("comp_id", "id", "atom_id_1", "atom_id_2", "atom_id_3",
                                                                 "atom_id_4", "value_angle", "value_angle_esd", "period")]
        L += [f"{_q(c)} {_q(t)} {_q(a)} {_q(b)} {_q(x)} {_q(d)} {v:.2f} {s:.2f} {p}" for t, a, b, x, d, v, s, p in E["tors"]]
    if E["chir"]:
        L += ["#", "loop_"] + [f"_chem_comp_chir.{k}" for k in ("comp_id", "id", "atom_id_centre", "atom_id_1", "atom_id_2",
                                                                  "atom_id_3", "volume_sign")]
        L += [f"{_q(c)} {_q(i)} {_q(x)} {_q(a)} {_q(b)} {_q(d)} {sg or 'both'}" for i, x, a, b, d, sg in E["chir"]]
    if E["planes"]:
        L += ["#", "loop_"] + [f"_chem_comp_plane_atom.{k}" for k in ("comp_id", "plane_id", "atom_id", "dist_esd")]
        L += [f"{_q(c)} {_q(pid)} {_q(a)} {s:.3f}" for pid, p in E["planes"].items() for a, s in p]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------- RDKit
def have_rdkit() -> bool:
    import importlib.util
    return importlib.util.find_spec("rdkit") is not None


def _rdkit():
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem
        RDLogger.DisableLog("rdApp.*")
    except ImportError:
        raise ValueError("restraints from a SMILES / SDF / MOL2 need RDKit, which is missing from this installation (pip install rdkit); "
                         "or give a restraint dictionary made elsewhere (AceDRG, eLBOW, Grade)") from None
    return Chem, AllChem


def rdkit_mol(smiles: str = "", block: str = "", fmt: str = "", ccd_text: str = ""):
    """An RDKit molecule from a SMILES, an SDF / MOL block (2D or 3D; fmt 'sdf' / 'mol'), a MOL2 block (fmt 'mol2') or a
    CCD / chem_comp entry's text (atoms with their names, charges and bond orders: a CCD ligand to modify)."""
    Chem, _ = _rdkit()
    if smiles:
        m = Chem.MolFromSmiles(str(smiles).strip())
        if m is None:
            raise ValueError(f"not a SMILES RDKit can read: {smiles}")
        return m
    if ccd_text:
        return _mol_from_ccd(ccd_text)
    if not block:
        raise ValueError("give a SMILES, an SDF / MOL / MOL2 file, or a CCD entry")
    f = (fmt or "").lower().lstrip(".")
    if f == "mol2" or "@<TRIPOS>" in block:
        m = Chem.MolFromMol2Block(block, removeHs=False)
    else:
        m = Chem.MolFromMolBlock(block.split("$$$$")[0], removeHs=False)
    if m is None:
        raise ValueError(f"RDKit could not read the {f or 'molecule'} file (valences, or not a V2000 / V3000 / MOL2 block)")
    return m


def _mol_from_ccd(text: str):
    """A CCD entry (or a dictionary with bond orders) as an RDKit molecule: atom names kept (atom property 'name'),
    formal charges, bond orders, the ideal coordinates as its conformer. Bonds to a metal become dative (from the
    ligand atom), so the metal does not break the organic atoms' valences."""
    Chem, _ = _rdkit()
    B = _blocks(text)
    cats = next((v for v in B.values() if "_chem_comp_atom" in v), None)
    if cats is None:
        raise ValueError("no _chem_comp_atom loop in the CCD entry")
    rw = Chem.RWMol()
    ix, X = {}, []
    rows = cats["_chem_comp_atom"]
    sets = (("pdbx_model_cartn_x_ideal", "pdbx_model_cartn_y_ideal", "pdbx_model_cartn_z_ideal"),
            ("model_cartn_x", "model_cartn_y", "model_cartn_z"), ("x", "y", "z"))

    def xyz(a, kx):
        v = [_f(a.get(k)) for k in kx]
        return None if None in v else v
    # one coordinate set for the whole molecule (the ideal one, else the model's): mixing them put HEM's H2A 12 A away;
    # hydrogens the chosen set lacks are left out and added again by RDKit on their parents
    best = max(sets, key=lambda kx: sum(xyz(a, kx) is not None for a in rows))
    for a in rows:
        e = _nm(a.get("type_symbol")).capitalize()
        p = xyz(a, best)
        if p is None and e in ("H", "D"):
            continue
        at = Chem.Atom(e if e != "D" else "H")
        at.SetFormalCharge(int(round(_f(a.get("charge"), 0.0) or 0)))
        at.SetNoImplicit(False)               # (a hydrogen left out comes back as implicit, then explicit)
        at.SetProp("name", _nm(a.get("atom_id")))
        ix[_nm(a.get("atom_id"))] = rw.AddAtom(at)
        X.append(p)
    order = {"sing": Chem.BondType.SINGLE, "doub": Chem.BondType.DOUBLE, "trip": Chem.BondType.TRIPLE,
             "arom": Chem.BondType.AROMATIC, "single": Chem.BondType.SINGLE, "double": Chem.BondType.DOUBLE,
             "triple": Chem.BondType.TRIPLE, "aromatic": Chem.BondType.AROMATIC, "delo": Chem.BondType.SINGLE,
             "deloc": Chem.BondType.SINGLE}
    for b in cats.get("_chem_comp_bond", []):
        i, j = ix.get(_nm(b.get("atom_id_1"))), ix.get(_nm(b.get("atom_id_2")))
        if i is None or j is None:
            continue
        t = order.get(_nm(b.get("value_order") or b.get("type") or "sing").lower()[:5].rstrip("."),
                      order.get(_nm(b.get("value_order") or b.get("type") or "sing").lower()[:4], Chem.BondType.SINGLE))
        ei, ej = rw.GetAtomWithIdx(i).GetSymbol().upper(), rw.GetAtomWithIdx(j).GetSymbol().upper()
        if ei in METALS or ej in METALS:
            a_, m_ = (j, i) if ei in METALS else (i, j)
            rw.AddBond(a_, m_, Chem.BondType.DATIVE)
        else:
            rw.AddBond(i, j, t)
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m)
    except Exception:                           # noqa: BLE001 - RDKit raises its own types
        m = _charges_from_valence(rw)           # (a file's charges that disagree with its own bonds: HEM's O2A -1 with H2A)
        try:
            Chem.SanitizeMol(m)
        except Exception as e:                  # noqa: BLE001
            raise ValueError(f"RDKit could not read the CCD entry's chemistry: {e}") from None
        m.SetProp("_charges_note", "formal charges set from the bonds (the file's disagreed with them)")
    if all(p is not None for p in X):
        conf = Chem.Conformer(m.GetNumAtoms())
        for k, p in enumerate(X):
            conf.SetAtomPosition(k, p)
        conf.Set3D(True)
        m.AddConformer(conf, assignId=True)
    return m


def _charges_from_valence(rw):
    """N / O formal charges set from their bonds (N 3, O 2 neutral; dative bonds to a metal not counted)."""
    Chem, _ = _rdkit()
    m = Chem.RWMol(rw)
    for a in m.GetAtoms():
        e = a.GetSymbol()
        if e not in ("N", "O"):
            continue
        v = sum(b.GetBondTypeAsDouble() for b in a.GetBonds() if b.GetBondType() != Chem.BondType.DATIVE)
        a.SetFormalCharge(int(round(v)) - (3 if e == "N" else 2))
    return m.GetMol()


def _names(mol) -> list:
    """Atom names: the molecule's own ('name' / '_TriposAtomName' / 'molAtomName'), else element + count (C1, N2, H1)."""
    out, count, used = [], {}, set()
    for a in mol.GetAtoms():
        n = ""
        for p in ("name", "_TriposAtomName", "molAtomName"):
            if a.HasProp(p) and a.GetProp(p).strip():
                n = a.GetProp(p).strip()[:4]
                break
        if not n or n in used:
            e = a.GetSymbol().upper()
            while True:
                count[e] = count.get(e, 0) + 1
                n = f"{e}{count[e]}"
                if n not in used:
                    break
        used.add(n)
        out.append(n)
    return out


def _etype(a) -> str:
    """Energy types of the CCP4 monomer-library format (the riding hydrogens' aromatic flag and the sp2 carbons' contact radius read them)."""
    from rdkit.Chem import HybridizationType as H
    e, nh, hyb = a.GetSymbol().upper(), a.GetTotalNumHs(includeNeighbors=True), a.GetHybridization()
    ring5 = a.IsInRingSize(5)
    if e == "H":
        return "H"
    if e == "C":
        if a.GetIsAromatic():
            return ("CR15" if nh else "CR5") if ring5 else ("CR16" if nh else "CR6")
        if hyb == H.SP2:
            return {0: "C", 1: "C1", 2: "C2"}.get(nh, "C2")
        if hyb == H.SP:
            return "CSP"
        return {0: "CT", 1: "CH1", 2: "CH2"}.get(nh, "CH3")
    if e == "N":
        if a.GetIsAromatic():
            return ("NR15" if nh else "NRD5") if ring5 else ("NR16" if nh else "NRD6")
        if hyb == H.SP2:
            return {0: "N", 1: "NH1", 2: "NH2"}.get(nh, "NH2")
        return {0: "NT", 1: "NT1", 2: "NT2"}.get(nh, "NT3")
    if e == "O":
        if any(b.GetBondTypeAsDouble() >= 2 for b in a.GetBonds()) or a.GetDegree() == 1 and nh == 0:
            return "O"
        return "OH1" if nh else "O2"
    if e == "S":
        return "SH1" if nh else "S2" if a.GetDegree() <= 2 else "S"
    return e


def _rehydrogenate(mh):
    Chem, _ = _rdkit()
    X = mh.GetConformer().GetPositions()
    far = [a.GetIdx() for a in mh.GetAtoms() if a.GetSymbol() == "H" and a.GetDegree() == 1
           and np.linalg.norm(X[a.GetIdx()] - X[a.GetNeighbors()[0].GetIdx()]) > 1.4]
    bad = any(np.linalg.norm(X[b.GetBeginAtomIdx()] - X[b.GetEndAtomIdx()]) > 2.6 for b in mh.GetBonds()
              if "H" not in (b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol())
              and b.GetBondType() != Chem.BondType.DATIVE)
    if bad:
        mh.RemoveAllConformers()                 # (the heavy atoms too: ETKDG)
        return mh
    if not far:
        return mh
    rw = Chem.RWMol(mh)
    for k in sorted(far, reverse=True):
        p = rw.GetAtomWithIdx(k).GetNeighbors()[0]
        p.SetNoImplicit(False)
        rw.RemoveAtom(k)
    m = rw.GetMol()
    Chem.SanitizeMol(m)
    return Chem.AddHs(m, addCoords=True)


def _embed_without_metals(mh, p) -> bool:
    """ETKDG of the organic atoms alone (a metal porphyrin from a SMILES does not embed whole), each metal then put at the
    centre of its ligating atoms. False: no metal, or that failed too."""
    Chem, AllChem = _rdkit()
    metal = [a.GetIdx() for a in mh.GetAtoms() if a.GetSymbol().upper() in METALS]
    if not metal:
        return False
    rw = Chem.RWMol(mh)
    for k in sorted(metal, reverse=True):
        rw.RemoveAtom(k)
    org = rw.GetMol()
    try:
        Chem.SanitizeMol(org)
    except Exception:                           # noqa: BLE001
        return False
    if AllChem.EmbedMolecule(org, p) != 0:
        return False
    keep = [a.GetIdx() for a in mh.GetAtoms() if a.GetIdx() not in metal]
    Y = org.GetConformer().GetPositions()
    conf = Chem.Conformer(mh.GetNumAtoms())
    for n, o in enumerate(keep):
        conf.SetAtomPosition(o, Y[n].tolist())
    pos = {o: n for n, o in enumerate(keep)}
    for k in metal:
        lig = [q.GetIdx() for q in mh.GetAtomWithIdx(k).GetNeighbors() if q.GetIdx() in pos]
        c = np.mean([Y[pos[q]] for q in lig], 0) if lig else Y.mean(0)
        conf.SetAtomPosition(k, (c + 1e-3).tolist())
    conf.Set3D(True)
    mh.RemoveAllConformers()
    mh.AddConformer(conf, assignId=True)
    return True


def _optimise(mh, seed: int, conformers: int = 1) -> str:
    """Coordinates for every atom (hydrogens too): the molecule's own 3D ones when it has them, else an ETKDG embedding;
    then MMFF94 minimisation; with a metal (no MMFF parameters) UFF on the organic atoms, the metal placed on its
    ligating atoms; UFF on the whole where neither applies. Returns what was used."""
    Chem, AllChem = _rdkit()
    has3d = mh.GetNumConformers() and mh.GetConformer().Is3D() and \
        np.ptp(mh.GetConformer().GetPositions()[:, 2]) > 1e-3
    if not has3d:
        p = AllChem.ETKDGv3()
        p.randomSeed = int(seed)
        p.maxIterations = EMBED_TRIES            # (a porphyrin from its SMILES kept ETKDG busy for minutes)
        if hasattr(p, "timeout"):
            p.timeout = EMBED_TIMEOUT_S
        if AllChem.EmbedMolecule(mh, p) != 0:
            p.useRandomCoords = True
            if AllChem.EmbedMolecule(mh, p) != 0 and not _embed_without_metals(mh, p):
                raise ValueError("RDKit could not make 3D coordinates for this molecule (ETKDG)")
        elif conformers > 1 and AllChem.MMFFHasAllMoleculeParams(mh):   # the lowest MMFF94 energy of several embeddings
            ids = list(AllChem.EmbedMultipleConfs(mh, int(conformers), p))
            if not ids:
                raise ValueError("RDKit could not make 3D coordinates for this molecule (ETKDG)")
            if len(ids) > 1:
                en = [r[1] for r in AllChem.MMFFOptimizeMoleculeConfs(mh, maxIters=2000)]
                keep = Chem.Conformer(mh.GetConformer(ids[int(np.argmin(en))]))
                mh.RemoveAllConformers()
                mh.AddConformer(keep, assignId=True)
                mh.SetIntProp(_EMBEDDINGS, len(ids))     # (what the entry's note says was compared)
    if AllChem.MMFFHasAllMoleculeParams(mh):
        AllChem.MMFFOptimizeMolecule(mh, maxIters=2000)
        return "MMFF94"
    metal = [a.GetIdx() for a in mh.GetAtoms() if a.GetSymbol().upper() in METALS]
    if metal:                                    # MMFF on the organic part, each metal then placed on its ligating atoms
        rw = Chem.RWMol(mh)
        for k in sorted(metal, reverse=True):
            rw.RemoveAtom(k)
        org = rw.GetMol()
        try:                                     # UFF: MMFF types a porphyrin dianion's meso carbons as vinylic and
            Chem.SanitizeMol(org)                # its N- as an anion (HEM: C-C 1.58 A, N - N across 6.9 A)
            ok = AllChem.UFFHasAllMoleculeParams(org)
        except Exception:                       # noqa: BLE001
            ok = False
        if ok:
            keep = [a.GetIdx() for a in mh.GetAtoms() if a.GetIdx() not in metal]
            X0 = mh.GetConformer().GetPositions()
            ff = AllChem.UFFGetMoleculeForceField(org)
            pos0 = {o: n for n, o in enumerate(keep)}
            for k in metal:                      # the ligating atoms keep their distances (the metal holds them)
                lig = [pos0[q.GetIdx()] for q in mh.GetAtomWithIdx(k).GetNeighbors() if q.GetIdx() in pos0]
                for x in range(len(lig)):
                    for y in range(x + 1, len(lig)):
                        d0 = float(np.linalg.norm(X0[keep[lig[x]]] - X0[keep[lig[y]]]))
                        ff.UFFAddDistanceConstraint(lig[x], lig[y], False, d0, d0, 500.0)
            ff.Minimize(maxIts=4000)
            Y = org.GetConformer().GetPositions()
            conf = mh.GetConformer()
            for new_i, old_i in enumerate(keep):
                conf.SetAtomPosition(old_i, Y[new_i].tolist())
            pos = {o: n for n, o in enumerate(keep)}
            from .superpose import kabsch
            for k in metal:
                lig = [q.GetIdx() for q in mh.GetAtomWithIdx(k).GetNeighbors() if q.GetIdx() in pos]
                if len(lig) >= 3:
                    R, t, _ = kabsch(np.array([Y[pos[q]] for q in lig]), X0[lig])
                    conf.SetAtomPosition(k, (R @ X0[k] + t).tolist())
                elif lig:
                    conf.SetAtomPosition(k, (X0[k] + np.mean([Y[pos[q]] - X0[q] for q in lig], 0)).tolist())
            return "UFF (the organic atoms, ligating atoms held at their distances; each metal placed on them)"
    if AllChem.UFFHasAllMoleculeParams(mh):
        AllChem.UFFOptimizeMolecule(mh, maxIters=2000)
        return "UFF"
    return "none (no force-field parameters: the embedded / given geometry)"


def _dist(X, i, j):
    return float(np.linalg.norm(X[i] - X[j]))


def _angle(X, i, j, k):
    u, v = X[i] - X[j], X[k] - X[j]
    return float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))


def _dihedral(X, i, j, k, l):
    from .restraints import _dih1
    return float(_dih1(X[i], X[j], X[k], X[l]))


def signed_volume(X, c, a, b, d) -> float:
    """(a - c) . ((b - c) x (d - c)): restraints' and modelrefine's chiral volume (positiv > 0)."""
    return float((X[a] - X[c]) @ np.cross(X[b] - X[c], X[d] - X[c]))


def from_rdkit(mol, code: str = "LIG", title: str = "", seed: int = 0, source: str = "RDKit", conformers: int = 1,
               cis_trans: bool = True) -> dict:
    """A restraint entry (this module's form) from an RDKit molecule: hydrogens added (with coordinates when the molecule
    has them), a 3D conformer (ETKDG unless given in 3D), MMFF94-optimised (UFF / none where MMFF lacks parameters),
    then bonds, angles, rotatable-bond torsions, planes and chiral centres from it (module docstring). cis_trans: also a
    dihedral restraint for each double bond whose E / Z the molecule states (0 or 180 deg, from the molecule, not from the
    conformer) and for each secondary acyclic amide (the conformer's cis / trans, esd CIS_TRANS_ESD)."""
    Chem, AllChem = _rdkit()
    from rdkit.Chem import HybridizationType as H
    code = str(code or "LIG").strip().upper()
    if not CODE_RE.fullmatch(code):
        raise ValueError("a compound code is 1-5 letters / digits (LIG, DRG1)")
    names0 = any(a.HasProp("name") for a in mol.GetAtoms())
    stated = stated_double_bonds(Chem, mol) if cis_trans else []     # (before the conformer: it never decides these)
    mol = Chem.Mol(mol)
    for a in mol.GetAtoms():                     # (each atom's own index: _rehydrogenate renumbers the atoms after a
        a.SetIntProp(_ORIG, a.GetIdx())          # hydrogen it puts back)
    mh = Chem.AddHs(mol, addCoords=bool(mol.GetNumConformers()))
    if mh.GetNumConformers():                    # given coordinates: a hydrogen far from its parent (the CCD's own HEM
        mh = _rehydrogenate(mh)                  # H2A is 12 A from O2A) put back on it; a bad heavy-atom start re-embedded
    stated = _renumbered(mh, stated)
    if names0:                                   # added hydrogens named after their parent (H + the parent's suffix)
        for a in mh.GetAtoms():
            if a.GetSymbol() == "H" and not a.HasProp("name"):
                p = a.GetNeighbors()[0]
                base = "H" + (p.GetProp("name")[1:] if p.HasProp("name") else "")
                a.SetProp("name", base[:4])
    given3d = bool(mh.GetNumConformers()) and mh.GetConformer().Is3D() and \
        np.ptp(mh.GetConformer().GetPositions()[:, 2]) > 1e-3           # (_optimise's test: else it embeds)
    open_ = set() if given3d else {c for c, lab in _centres(Chem, mh) if lab == "?"}   # (before the conformer
    ff = _optimise(mh, seed, conformers)         # assigns them: an embedding's hand is arbitrary, so they stay "both")
    try:
        Chem.AssignStereochemistryFrom3D(mh)
    except Exception:                           # noqa: BLE001
        pass
    X = mh.GetConformer().GetPositions().astype(float)
    names = _names(mh)
    el = [a.GetSymbol().upper() for a in mh.GetAtoms()]
    et = [_etype(a) for a in mh.GetAtoms()]
    chg = [float(a.GetFormalCharge()) for a in mh.GetAtoms()]
    ring = mh.GetRingInfo()
    btype = {Chem.BondType.SINGLE: "single", Chem.BondType.DOUBLE: "double", Chem.BondType.TRIPLE: "triple",
             Chem.BondType.AROMATIC: "aromatic", Chem.BondType.DATIVE: "metal"}
    bonds = []
    nb = [[] for _ in range(mh.GetNumAtoms())]
    for b in mh.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        nb[i].append(j)
        nb[j].append(i)
        dn = _dist(X, i, j)
        d = dn
        hi = i if el[i] == "H" else j if el[j] == "H" else None
        if hi is not None:                       # the electron-cloud X-H length (the library's value_dist)
            pa = j if hi == i else i
            pe = el[pa]
            d = X_H.get("C_AR" if pe == "C" and mh.GetAtomWithIdx(pa).GetHybridization() in (H.SP2, H.SP) else pe, dn)
        t = "aromatic" if b.GetIsAromatic() else btype.get(b.GetBondType(), "single")
        bonds.append((names[i], names[j], round(d, 3), METAL_ESD if {el[i], el[j]} & METALS else BOND_ESD, t, round(dn, 3)))
    angles = []
    for c in range(mh.GetNumAtoms()):
        L = nb[c]
        for x in range(len(L)):
            for y in range(x + 1, len(L)):
                a, b = L[x], L[y]
                if {el[a], el[b], el[c]} & METALS:
                    continue
                if "H" in (el[a], el[b]):
                    s = H_ANGLE_ESD
                elif _same_ring(ring, (a, c, b)):
                    s = RING_ANGLE_ESD
                else:
                    s = ANGLE_ESD
                angles.append((names[a], names[c], names[b], round(_angle(X, a, c, b), 2), s))
    tors = []
    rot = Chem.MolFromSmarts("[!$([NH])&!$([NH2])&!$(C(=O)N)&!D1&!$(*#*)]-&!@[!D1&!$(*#*)]")
    seen = set()
    for i, j in mh.GetSubstructMatches(rot):
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        hi_ = [k for k in nb[i] if k != j and el[k] != "H"]
        hj_ = [k for k in nb[j] if k != i and el[k] != "H"]
        if not hi_ or not hj_:                   # (an OH / NH2 / methyl turn: its hydrogens ride, nothing to restrain)
            continue
        a, d = sorted(hi_, key=lambda k: names[k])[0], sorted(hj_, key=lambda k: names[k])[0]
        hyb = (mh.GetAtomWithIdx(i).GetHybridization(), mh.GetAtomWithIdx(j).GetHybridization())
        sp2 = sum(h_ in (H.SP2, H.SP) for h_ in hyb)
        p = 3 if sp2 == 0 else 6 if sp2 == 1 else 2
        tors.append((f"var_{len(tors) + 1}", names[a], names[i], names[j], names[d], round(_dihedral(X, a, i, j, d), 1),
                     TOR_ESD, p))
    n_db = n_am = 0
    if cis_trans:
        for a, i, j, d, v in stated:
            tors.append((f"var_{len(tors) + 1}", names[a], names[i], names[j], names[d], v, CIS_TRANS_ESD, 1))
            n_db += 1
        for a, i, j, d in secondary_amides(Chem, mh):
            w = _dihedral(X, a, i, j, d)
            tors.append((f"var_{len(tors) + 1}", names[a], names[i], names[j], names[d],
                         180.0 if abs(w) > 90.0 else 0.0, CIS_TRANS_ESD, 1))
            n_am += 1
    planes = {}
    for k, r in enumerate(ring.AtomRings()):
        if all(mh.GetAtomWithIdx(i).GetIsAromatic() for i in r):
            g = list(dict.fromkeys(list(r) + [q for i in r for q in nb[i] if not {el[q]} & METALS]))
            planes[f"plan-{len(planes) + 1}"] = [(names[i], PLANE_ESD) for i in g]
    groups = []                                  # conjugated sp2 centres outside aromatic rings, joined along conjugated bonds
    sp2 = [a.GetIdx() for a in mh.GetAtoms() if a.GetHybridization() == H.SP2 and not a.GetIsAromatic() and el[a.GetIdx()] != "H"
           and len(nb[a.GetIdx()]) >= 2]
    gid = {i: k for k, i in enumerate(sp2)}
    parent = list(range(len(sp2)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for b in mh.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in gid and j in gid and b.GetIsConjugated() and (min(i, j), max(i, j)) not in seen:   # (not a rotatable bond)
            parent[root(gid[i])] = root(gid[j])
    by = {}
    for i in sp2:
        by.setdefault(root(gid[i]), []).append(i)
    for members in by.values():
        g = list(dict.fromkeys(members + [q for i in members for q in nb[i] if not {el[q]} & METALS]))
        if len(g) >= 4:
            groups.append(g)
    for g in groups:
        planes[f"plan-{len(planes) + 1}"] = [(names[i], PLANE_ESD) for i in g]
    chir = []
    for c, lab in _centres(Chem, mh):
        L = sorted(nb[c], key=lambda k: (el[k] == "H", names[k]))
        if len(L) < 3:
            continue
        a, b, d = L[:3]
        if lab == "?" or c in open_:
            sg = "both"
        else:
            sg = "positiv" if signed_volume(X, c, a, b, d) > 0 else "negativ"
        chir.append((f"chir_{len(chir) + 1}", names[c], names[a], names[b], names[d], sg))
    E = dict(code=code, title=title or code, group="non-polymer", atoms=names, el=el, et=et, charge=chg, xyz=X, bonds=bonds,
             angles=angles, tors=tors, chir=chir, planes=planes, source=source,
             notes=[])
    if mol.HasProp("_charges_note"):
        E["notes"].append(mol.GetProp("_charges_note"))
    n_emb = mh.GetIntProp(_EMBEDDINGS) if mh.HasProp(_EMBEDDINGS) else 1    # (one where MMFF94 cannot rank them: a metal,
    start = "given 3D coordinates" if mol.GetNumConformers() and mol.GetConformer().Is3D() else \
        ("ETKDGv3 embedding" if n_emb <= 1 else f"lowest MMFF94 energy of {n_emb} ETKDGv3 embeddings")   # boron, selenium)
    E["notes"].append(f"RDKit {_rdkit_version()}: {start}, {ff} optimisation")
    if n_db or n_am:
        E["notes"].append(f"cis / trans restrained: {n_db} double bond(s) as the molecule states them, {n_am} secondary amide(s)")
    return E


_ORIG = "_celeris_input_idx"
_EMBEDDINGS = "_celeris_embeddings"          # _optimise: the embeddings whose MMFF94 energies were compared


def is_cis_trans(t) -> bool:
    """A torsion row (name, a, b, c, d, value, esd, period) that from_rdkit made for a stated double bond or a secondary
    amide (period 1, esd CIS_TRANS_ESD), not for a rotatable bond."""
    return float(t[6]) == CIS_TRANS_ESD and int(t[7]) == 1


def _renumbered(mh, stated: list) -> list:
    """stated_double_bonds' atom indices (of the molecule as given) as mh's: a hydrogen _rehydrogenate put back is the
    one new hydrogen on its parent; a bond whose atoms cannot be found is left out."""
    new = {a.GetIntProp(_ORIG): a.GetIdx() for a in mh.GetAtoms() if a.HasProp(_ORIG)}

    def put_back(parent):
        hs = [q.GetIdx() for q in mh.GetAtomWithIdx(parent).GetNeighbors()
              if q.GetSymbol() == "H" and not q.HasProp(_ORIG)] if parent is not None else []
        return hs[0] if len(hs) == 1 else None
    out = []
    for a, i, j, d, v in stated:
        ii, jj = new.get(i), new.get(j)
        aa = new[a] if a in new else put_back(ii)
        dd = new[d] if d in new else put_back(jj)
        if None not in (aa, ii, jj, dd):
            out.append((aa, ii, jj, dd, v))
    return out


def stated_double_bonds(Chem, mol) -> list:
    """[(a, i, j, d, value)]: atom indices of each double bond outside a ring whose E / Z (or cis / trans) the molecule
    states, with the dihedral a-i=j-d it means (0 deg for Z / cis, 180 deg for E / trans). Read from the molecule itself:
    an SMILES' / and \\ marks or an SDF's coordinates, never from a model."""
    out = []
    ST = Chem.BondStereo
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE or b.IsInRing():
            continue
        st = b.GetStereo()
        if st not in (ST.STEREOE, ST.STEREOZ, ST.STEREOCIS, ST.STEREOTRANS):
            continue
        sa = list(b.GetStereoAtoms())
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if len(sa) != 2:
            continue
        a, d = sa
        if mol.GetBondBetweenAtoms(a, i) is None:         # the stereo atoms may be listed end first
            a, d = d, a
        if mol.GetBondBetweenAtoms(a, i) is None or mol.GetBondBetweenAtoms(d, j) is None:
            continue
        out.append((a, i, j, d, 0.0 if st in (ST.STEREOZ, ST.STEREOCIS) else 180.0))
    return out


def secondary_amides(Chem, mh) -> list:
    """[(a, c, n, x)]: R-C(=O)-N(H)-X of each acyclic secondary amide (R and X heavy atoms; a lactam's ring and a tertiary
    amide, whose cis / trans the SMILES cannot tell, are left out)."""
    out = []
    for b in mh.GetBonds():
        if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
            continue
        for c, n in ((b.GetBeginAtom(), b.GetEndAtom()), (b.GetEndAtom(), b.GetBeginAtom())):
            if c.GetSymbol() != "C" or n.GetSymbol() != "N" or n.GetFormalCharge() or n.GetIsAromatic():
                continue
            nbc = [q for q in c.GetNeighbors() if q.GetIdx() != n.GetIdx()]
            carbonyl = [q for q in nbc if q.GetSymbol() == "O" and
                        mh.GetBondBetweenAtoms(c.GetIdx(), q.GetIdx()).GetBondType() == Chem.BondType.DOUBLE]
            r_ = [q for q in nbc if q.GetSymbol() not in ("O", "H")]
            nn = [q for q in n.GetNeighbors() if q.GetIdx() != c.GetIdx()]
            xs = [q for q in nn if q.GetSymbol() != "H"]
            if carbonyl and len(r_) == 1 and len(xs) == 1 and len(nn) == 2 and any(q.GetSymbol() == "H" for q in nn):
                out.append((r_[0].GetIdx(), c.GetIdx(), n.GetIdx(), xs[0].GetIdx()))
    return out


def resonance_centre(atom) -> bool:
    """A tetrahedral centre with two terminal O (or two terminal S) neighbours - a phosphate's =O and O- or OH: one atom by
    resonance or protonation, so no stereocentre (RDKit's perception counts it; a phosphorothioate's terminal S and O
    keep it a centre)."""
    seen = set()
    for q in atom.GetNeighbors():
        if q.GetSymbol() not in ("O", "S") or sum(1 for r in q.GetNeighbors() if r.GetAtomicNum() != 1) != 1:
            continue
        if q.GetSymbol() in seen:
            return True
        seen.add(q.GetSymbol())
    return False


def _centres(Chem, mh) -> list:
    try:
        cen = Chem.FindMolChiralCenters(mh, includeUnassigned=True, useLegacyImplementation=False)
    except TypeError:
        cen = Chem.FindMolChiralCenters(mh, includeUnassigned=True)
    return [(c, lab) for c, lab in cen if not resonance_centre(mh.GetAtomWithIdx(c))]


def _same_ring(ring, trip) -> bool:
    return any(all(x in r for x in trip) for r in ring.AtomRings())


def _rdkit_version() -> str:
    try:
        import rdkit
        return rdkit.__version__
    except ImportError:
        return ""


# ------------------------------------------------------------------------------------------------- geometry comparison
def geometry_vs(E: dict, bonds_ref: dict, angles_ref: dict) -> dict:
    """Bond / angle rmsd of an entry's heavy-atom targets against reference values by atom names: bonds_ref
    {frozenset(a, b): d}, angles_ref {(a, centre, c) sorted ends: v}. {bond_rmsd, angle_rmsd, n_bonds, n_angles, worst}."""
    el = dict(zip(E["atoms"], E["el"]))
    db, da = [], []
    worst = []
    for a, b, d, *_ in E["bonds"]:
        if "H" in (el.get(a), el.get(b)):
            continue
        r = bonds_ref.get(frozenset((a, b)))
        if r is not None:
            db.append(d - r)
            worst.append((abs(d - r), f"{a}-{b} {d:.3f} vs {r:.3f}"))
    for a, b, c, v, _s in E["angles"]:
        if "H" in (el.get(a), el.get(b), el.get(c)):
            continue
        r = angles_ref.get((min(a, c), b, max(a, c)))
        if r is not None:
            da.append(v - r)
    worst.sort(reverse=True)
    rms = lambda x: round(float(np.sqrt(np.mean(np.square(x)))), 4) if x else None    # noqa: E731
    return dict(bond_rmsd=rms(db), angle_rmsd=rms(da), n_bonds=len(db), n_angles=len(da), worst_bonds=[w for _, w in worst[:3]])


def reference_from_coordinates(names, el, X, bonds) -> tuple:
    """Bond lengths / angles of coordinates X over the given bonds (heavy atoms): the dicts geometry_vs takes."""
    X = np.asarray(X, float)
    ix = {a: k for k, a in enumerate(names)}
    nb = {a: set() for a in names}
    br = {}
    for a, b in bonds:
        if a in ix and b in ix and "H" not in (el[ix[a]], el[ix[b]]):
            br[frozenset((a, b))] = _dist(X, ix[a], ix[b])
            nb[a].add(b)
            nb[b].add(a)
    ar = {}
    for c in names:
        L = sorted(nb[c])
        for x in range(len(L)):
            for y in range(x + 1, len(L)):
                ar[(L[x], c, L[y])] = _angle(X, ix[L[x]], ix[c], ix[L[y]])
    return br, ar


def reference_from_monomer(mon: dict) -> tuple:
    """geometry_vs's dicts from a restraints.py library entry (geostd)."""
    A = mon["atoms"]
    br = {frozenset((A[i], A[j])): d for i, j, d, _s in mon["bonds"]}
    ar = {(min(A[i], A[k]), A[j], max(A[i], A[k])): v for i, j, k, v, _s in mon["angles"]}
    return br, ar


# ------------------------------------------------------------------------------------------------- the PDB's CCD
CCD_PLANAR_A = 0.05             # an aromatic ring or a double bond's group flatter than this (rms, A) in the CCD's
                                # ideal coordinates becomes a plane
CCD_ANGLE_ESD = ANGLE_ESD     # heavy-atom angles outside rings (deg). 1.5 instead changed nothing on 32qb (OneDep Mogul
                              # angle outliers 22 either way): the residual outliers are where the CCD's ideal
                              # coordinates differ from Mogul's means (ERG C3-C4-C5 107.5 vs 112.1 deg), not slack


CCD_PEPTIDE = re.compile(r"peptide (linking|nh3|cooh)")       # _chem_comp.type of a modified amino acid
CCD_NUCLEIC = re.compile(r"\b(rna|dna) (linking|oh)")           # ... of a modified nucleotide


def ccd_polymer_group(kind: str) -> str | None:
    """The entry group a polymer-linking CCD type takes in restraints.build ("L-peptide linking" -> protein, "RNA linking" ->
    rna, ...), or None for any other type (non-polymer, saccharide, peptide-like, other: restrained as a ligand)."""
    k = str(kind or "").strip().lower()
    if CCD_PEPTIDE.search(k):
        return k
    m = CCD_NUCLEIC.search(k)
    return f"{m.group(1).upper()} linking" if m else None


def from_ccd(text: str, code: str, polymer: bool = False) -> dict | None:
    """A restraint entry from a PDB Chemical Component Dictionary entry's ideal coordinates (pdbx_model_Cartn_*_ideal,
    else its model coordinates - one set for every atom, never a mix), for a compound the library lacks: its bond list, each bond and every angle of
    the bond graph at the ideal coordinates' values (esd: bonds BOND_ESD 0.02 A, angles RING_ANGLE_ESD 1.5 deg in rings
    of <= 6, ANGLE_ESD 2.0 between heavy atoms, H_ANGLE_ESD 3.0 with a hydrogen - as from_rdkit), chirality of the centres
    the CCD marks R / S (the ideal coordinates' hand), a plane per aromatic ring and per double bond's group with their
    direct heavy neighbours (when flat in the ideal coordinates), no torsions; hydrogens ride at the monomer library's
    electron-cloud lengths (X_H). polymer False: None for a polymer-linking compound (a modified residue: _chem_comp.type
    not NON-POLYMER); True (refinement's CCD lookup, ccd_monomer): a modified amino acid or nucleotide too - its leaving
    atoms (pdbx_leaving_atom_flag Y: OXT, the second amino H, OP3) dropped, as a residue inside a chain lacks them, the
    group its type (ccd_polymer_group: restraints.build then links it as a residue of its chain), and a saccharide or
    any other type as a non-polymer. None for an entry without coordinates for every heavy atom, or one that is not this
    code."""
    B = _blocks(text)
    cats = next((c for c in B.values() if "_chem_comp_atom" in c), None)
    if cats is None:
        return None
    info = (cats.get("_chem_comp") or [{}])[0]
    group = "non-polymer"
    if "non-polymer" not in _nm(info.get("type")).lower():
        if not polymer:
            return None
        group = ccd_polymer_group(_nm(info.get("type"))) or "non-polymer"
    code = str(code).upper()
    rows = [a for a in cats["_chem_comp_atom"] if not _nm(a.get("comp_id")) or _nm(a.get("comp_id")).upper() == code]
    if group != "non-polymer":                  # (a residue inside its chain: the free monomer's leaving atoms gone)
        rows = [a for a in rows if _nm(a.get("pdbx_leaving_atom_flag")).upper() != "Y"]
    names, el, sets = [], [], ([], [])
    for a in rows:
        names.append(_nm(a.get("atom_id")))
        el.append(_nm(a.get("type_symbol")).upper())
        for out, kx in zip(sets, (("pdbx_model_cartn_x_ideal", "pdbx_model_cartn_y_ideal", "pdbx_model_cartn_z_ideal"),
                                  ("model_cartn_x", "model_cartn_y", "model_cartn_z"))):
            v = [_f(a.get(k)) for k in kx]
            out.append(v if None not in v else [np.nan] * 3)
    if not names:
        return None
    ix = {a: k for k, a in enumerate(names)}
    heavy = [k for k, e in enumerate(el) if e not in ("H", "D")]
    if not heavy:
        return None
    X = None                                    # one coordinate set for every atom (the ideal one when it is complete,
    for xyz in sets:                            # else the model one): never a mix of the two frames
        Y = np.asarray(xyz, float).reshape(-1, 3)
        if np.isfinite(Y[heavy]).all():
            X = Y
            break
    if X is None:
        return None
    elm = dict(zip(names, el))
    stereo = {_nm(a.get("atom_id")): _nm(a.get("pdbx_stereo_config")).upper() for a in rows}
    nb = {a: [] for a in names}
    order, arom = {}, set()
    for r in cats.get("_chem_comp_bond", []):
        if _nm(r.get("comp_id")) and _nm(r.get("comp_id")).upper() != code:
            continue
        a, b = _nm(r.get("atom_id_1")), _nm(r.get("atom_id_2"))
        if a not in ix or b not in ix or a == b:
            continue
        nb[a].append(b)
        nb[b].append(a)
        order[frozenset((a, b))] = _nm(r.get("value_order")).upper()
        if _nm(r.get("pdbx_aromatic_flag")).upper() == "Y":
            arom |= {a, b}
    hv = {a for a in names if elm[a] not in ("H", "D")}
    rings = [r for r in _small_rings({a: [b for b in nb[a] if b in hv] for a in hv}) if len(r) <= 6]
    in_ring = {}                                 # (centre, end, end) inside one ring: the ring's esd
    for r in rings:
        s = set(r)
        for c in r:
            ns = [b for b in nb[c] if b in s]
            if len(ns) == 2:
                in_ring[(min(ns), c, max(ns))] = True
    # groups whose protonation a model may not say (a phosphate, sulfate, sulfonate, carboxylate: a centre with two or
    # more terminal oxygens): the CCD draws one state (P=O 1.50 vs P-OH 1.57 A). The entry keeps the CCD's distinct
    # targets and lists the groups (E["prot"]: centre -> {terminal O: its hydrogens' names}); restraints.build uses them
    # only when the model holds exactly the CCD's hydrogens on those oxygens, else restrains them to the model's own
    # geometry (prot_unresolved) - as for a compound without an entry
    term_o = {a for a in hv if elm[a] == "O" and sum(b in hv for b in nb[a]) == 1}
    prot = {}
    for c in hv:
        t_ = [b for b in nb[c] if b in term_o]
        if (elm[c] in ("P", "S", "AS", "SE") and len(t_) >= 2) or (elm[c] == "C" and len(t_) == 2):
            prot[c] = {o: sorted(h for h in nb[o] if elm[h] in ("H", "D")) for o in t_}
    bonds = []
    for k_, od in order.items():
        a, b = sorted(k_)
        if a in hv and b in hv:
            if not (np.isfinite(X[ix[a]]).all() and np.isfinite(X[ix[b]]).all()):
                continue
            d = float(np.linalg.norm(X[ix[a]] - X[ix[b]]))
        else:                                    # a hydrogen: its parent's electron-cloud X-H length
            parent = a if a in hv else b
            if parent not in hv:
                continue
            key = "C_AR" if elm[parent] == "C" and parent in arom else elm[parent]
            d = X_H.get(key, X_H.get(elm[parent], 1.0))
        bonds.append((a, b, d, BOND_ESD, {"DOUB": "double", "TRIP": "triple"}.get(od, "single"), d))
    angles = []
    for c in names:
        L = sorted(nb[c])
        for i in range(len(L)):
            for j in range(i + 1, len(L)):
                a, b = L[i], L[j]
                if not all(np.isfinite(X[ix[q]]).all() for q in (a, b, c)):
                    continue
                v = _angle(X, ix[a], ix[c], ix[b])
                h = "H" in (elm[a], elm[b], elm[c]) or "D" in (elm[a], elm[b], elm[c])
                s = H_ANGLE_ESD if h else RING_ANGLE_ESD if in_ring.get((min(a, b), c, max(a, b))) else CCD_ANGLE_ESD
                angles.append((a, c, b, v, s))
    chir = []
    for c in names:
        if stereo.get(c) not in ("R", "S") or c not in hv:
            continue
        ns = sorted(b for b in nb[c] if b in hv)[:3]
        if len(ns) < 3:
            continue
        vol = signed_volume(X, ix[c], ix[ns[0]], ix[ns[1]], ix[ns[2]])
        if abs(vol) > 0.1:
            chir.append((f"chir_{len(chir) + 1}", c, ns[0], ns[1], ns[2], "positive" if vol > 0 else "negative"))
    planes, seen = {}, set()

    def flat(group):
        P = X[[ix[q] for q in group]]
        c_ = P - P.mean(0)
        return float(np.sqrt(max(np.linalg.eigvalsh(c_.T @ c_)[0], 0.0) / len(P))) < CCD_PLANAR_A

    def add_plane(group):
        g = tuple(sorted(group))
        if len(g) >= 4 and g not in seen and flat(g):
            seen.add(g)
            planes[f"plan-{len(planes) + 1}"] = [(q, PLANE_ESD) for q in g]
    for r in rings:
        if set(r) <= arom:
            add_plane(set(r) | {b for q in r for b in nb[q] if b in hv})
    for k_, od in order.items():
        a, b = sorted(k_)
        if od == "DOUB" and a in hv and b in hv:
            add_plane({a, b} | {q for q in nb[a] + nb[b] if q in hv})
    alt, seen_alt = {}, {}
    for a in rows:                               # (the CCD's alternate atom names, where one maps to one atom)
        nm_, al_ = _nm(a.get("atom_id")), _nm(a.get("alt_atom_id"))
        if al_ and al_ != nm_ and al_ not in ix:
            seen_alt[al_] = seen_alt.get(al_, 0) + 1
            alt[al_] = nm_
    alt = {k: v for k, v in alt.items() if seen_alt[k] == 1}
    title = _nm(info.get("name"))
    E = dict(code=code, title=title, group=group, atoms=names, el=el, et=list(el),
             charge=[_f(a.get("charge"), 0.0) or 0.0 for a in rows], xyz=X, bonds=bonds, angles=angles, tors=[],
             chir=chir, planes=planes, source="PDB Chemical Component Dictionary (ideal coordinates)", notes=[], alt=alt,
             prot=prot)
    return E


def _small_rings(nb: dict, max_size: int = 8) -> list:
    """Rings of the bond graph up to max_size atoms (each as a list of names), by a breadth-first search from every bond."""
    out = set()
    for a in nb:
        for b in nb[a]:
            if b <= a:
                continue
            prev, frontier = {b: None}, [b]          # paths from b to a not using the bond a-b
            found = None
            for _ in range(max_size - 1):
                nxt = []
                for u in frontier:
                    for w in nb[u]:
                        if (u == b and w == a) or w in prev:
                            continue
                        prev[w] = u
                        if w == a:
                            found = w
                            break
                        nxt.append(w)
                    if found:
                        break
                if found:
                    break
                frontier = nxt
            if found:
                ring, u = [], prev[a]
                ring.append(a)
                while u is not None:
                    ring.append(u)
                    u = prev[u]
                if len(ring) <= max_size:
                    out.add(tuple(sorted(ring)))
    return [list(r) for r in out]


_CCD_MON: dict = {}
_CCD_MISS: dict = {}            # (root, name) -> when a lookup found no entry: not asked again for CCD_MISS_S (one job / one
CCD_MISS_S = 900.0              # editor session; offline, two copies of a ligand and a report pass made 4 requests)


def ccd_monomer(project, name: str, fetch: bool = True, log=lambda *a: None) -> dict | None:
    """restraints.build's entry for a residue the library lacks, from the PDB CCD (ligandreport.ccd_file: the project's
    models/ccd/<NAME>.cif - without a project this account's cache folder -, fetched from RCSB once); None when there is no entry (offline, unknown code). A polymer-linking compound
    (a modified amino acid or nucleotide) comes without its leaving atoms, grouped by its type (from_ccd polymer=True). Cached per process by (root, name, file mtime). Marked `ccd` (restraints.build keeps its
    distance-found covalent links to other residues, as for a self-restrained ligand)."""
    from .ligandreport import ccd_file
    nm = str(name).strip().upper()
    if not nm:
        return None
    if project is None:                          # (no project: this account's cache folder, <cache>/models/ccd/)
        from .access import user_cache_base

        class _Cache:
            root = user_cache_base()
        project = _Cache()
    import time as _time
    mk = (str(project.root), nm)
    if fetch and _time.monotonic() - _CCD_MISS.get(mk, -1e18) < CCD_MISS_S:
        fetch = False                            # (asked lately and missing: only a file that appeared since is read)
    p = ccd_file(project, nm, fetch=fetch, log=log)
    if not p:
        if fetch:                                # (a miss is remembered only after a fetch was tried)
            _CCD_MISS[mk] = _time.monotonic()
        return None
    _CCD_MISS.pop(mk, None)
    try:
        key = (str(project.root), nm, os.path.getmtime(p))
    except OSError:
        return None
    if key in _CCD_MON:
        return _CCD_MON[key]
    mon = None
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            E = from_ccd(f.read(), nm, polymer=True)
        if E is not None and validate(E)["ok"]:
            from .restraints import _prepare
            mon = _prepare(to_monomer(E))
            mon["ccd"] = True
            mon["user"].update(path=os.path.abspath(p))
    except (OSError, ValueError) as e:
        log(f"[restraints] {nm}: the CCD entry was not read ({e})")
    _CCD_MON[key] = mon
    return mon


# ------------------------------------------------------------------------------------------------- storage, registration
def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save(root: str, E: dict, text: str | None = None) -> str:
    """The dictionary written to the project's models/restraints/<CODE>.cif (a changed one replaces it): its path."""
    d = os.path.join(root, DIR)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{E['code']}.cif")
    tmp = f"{p}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text if text is not None else write(E))
    pathmap.replace(tmp, p)
    return p


def load(paths, log=lambda *a: None) -> tuple[dict, list]:
    """{code: restraints entry} of these dictionary files (validated; a file that fails is skipped with its reason) and
    the records [{code, file, sha256, counts, warnings}]."""
    mons, recs = {}, []
    for p in paths:
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                text = f.read()
            for code, E in parse(text, os.path.basename(p)).items():
                v = validate(E)
                if not v["ok"]:
                    log(f"[restraints] {os.path.basename(p)} {code} not used: {'; '.join(v['errors'])}")
                    continue
                if code in mons:                      # (the first of a code wins: the lists put the user's own files first)
                    continue
                mons[code] = to_monomer(E)
                mons[code]["user"].update(path=os.path.abspath(p), source=os.path.basename(p))   # (a reopened session
                recs.append(dict(code=code, file=os.path.basename(p), sha256=sha256_text(text), counts=v["counts"],
                                 warnings=v["warnings"]))
        except (OSError, ValueError) as e:
            log(f"[restraints] {os.path.basename(str(p))} not read: {e}")
    return mons, recs


def listed(folder: str) -> list:
    """Absolute paths of the dictionaries a folder's ligand_restraints.json lists (files missing are skipped)."""
    f = os.path.join(folder, LIST)
    try:
        with open(f, encoding="utf-8") as fh:
            L = json.load(fh) or []
    except (OSError, ValueError):
        return []
    out = []
    for r in L:
        p = r.get("path") or r.get("file") or ""
        q = p if os.path.isabs(p) else os.path.normpath(os.path.join(folder, p))
        if os.path.exists(q):
            out.append(q)
    return out


def write_list(folder: str, recs: list):
    os.makedirs(folder, exist_ok=True)
    f = os.path.join(folder, LIST)
    tmp = f"{f}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(recs, fh, indent=1)
    pathmap.replace(tmp, f)


def job_files(project, job, setting: str = "") -> list:
    """The dictionaries a RefineModel job refines with: its `ligand_restraints` setting's files (project paths,
    comma-separated) and those of the job it starts from (its ligand_restraints.json, followed up the model_job chain)."""
    from . import pathmap
    out = []
    for s in [x.strip() for x in str(setting or "").split(",") if x.strip()]:
        p = pathmap.native(s)
        p = p if os.path.isabs(p) else pathmap.join(project.root, s)
        if not os.path.isfile(p):
            raise ValueError(f"ligand_restraints: no file {s}")
        out.append(p)
    for ref in (getattr(job, "params", None) or {}).get("ligand_job") or []:     # Ligand restraints jobs (their lists)
        try:
            lj = project.job(ref)
        except Exception as e:                   # noqa: BLE001
            raise ValueError(f"ligand_job: job {ref} is gone") from e
        f = lj.find(LIST) if hasattr(lj, "find") else None
        if not f:
            raise ValueError(f"ligand_job: {getattr(lj, 'name', ref)} has no dictionaries (not finished?)")
        out += listed(os.path.dirname(f))
    seen, j = set(), job
    for _ in range(20):
        mj = (getattr(j, "params", None) or {}).get("model_job")
        if mj in (None, "", 0) or str(mj) in seen:
            break
        seen.add(str(mj))
        try:
            j = project.job(mj)
        except Exception:                        # noqa: BLE001 - a deleted job: nothing more up the chain
            break
        f = j.find(LIST) if hasattr(j, "find") else None
        if f:
            out += listed(os.path.dirname(f))
    byname = {}
    for p in out:                                # (the job's own setting wins over an inherited file of the same name)
        byname.setdefault(os.path.basename(p).upper(), p)
    return list(byname.values())


def keep_with_job(job, paths, log=lambda *a: None) -> tuple[dict, list]:
    """The dictionaries copied into the job's folder (ligand_restraints/<CODE>.cif + ligand_restraints.json), loaded:
    ({code: restraints entry}, records)."""
    import shutil
    if not paths:
        return {}, []
    d = job.out("ligand_restraints")
    os.makedirs(d, exist_ok=True)
    kept = []
    for p in paths:
        q = os.path.join(d, os.path.basename(p))
        if os.path.abspath(p) != os.path.abspath(q):
            shutil.copyfile(p, q)
        kept.append(q)
    mons, recs = load(kept, log)
    for r in recs:
        r["path"] = os.path.join("ligand_restraints", r["file"])
    write_list(os.path.dirname(d), recs)
    if recs:
        log(f"[restraints] ligand dictionaries: {', '.join(r['code'] + ' (' + r['file'] + ')' for r in recs)}")
    return mons, recs


def check_setting(project, setting: str):
    """RefineModel's `ligand_restraints` checked at make: every file there, read and valid (else ValueError naming it)."""
    for p in job_files(SimpleProject(project.root), None, setting):
        for code, E in read(p).items():
            v = validate(E)
            if not v["ok"]:
                raise ValueError(f"ligand_restraints: {os.path.basename(p)} {code}: {'; '.join(v['errors'])}")


class SimpleProject:                             # (job_files without a model_job chain: a root is all it needs)
    def __init__(self, root):
        self.root = root


# ------------------------------------------------------------------------------------------------- the editor's session
def _rel(root: str, p: str) -> str:
    r = pathmap.rel(p, root)
    return p if r.startswith("..") or os.path.isabs(r) else r


def session_files(project, job, edit_path: str) -> list:
    """The dictionaries an editing session of `job` uses: the edit folder's list, the job's own (a RefineModel that
    refined or scored with some: its ligand_restraints.json) and those up its model_job chain."""
    out = list(listed(edit_path)) if edit_path else []
    f = job.find(LIST) if hasattr(job, "find") else None
    if f:
        out += listed(os.path.dirname(f))
    try:
        out += job_files(project, job, "")
    except ValueError:
        pass
    out += project_defaults(project)             # (last: the dictionaries above, which the user chose, win a code)
    byname = {}
    for p in out:
        byname.setdefault(os.path.basename(p).upper(), p)
    return list(byname.values())


def project_defaults(project) -> list:
    """The dictionaries of the project's finished Ligand restraints jobs, newest first (a code made twice: the newer
    one): what the editor offers for a ligand of that code when nothing else names a dictionary."""
    try:
        df = project.jobs("LigandRestraints")
    except Exception:                            # noqa: BLE001 - a project without a catalog (SimpleProject): none
        return []
    out = []
    for r in sorted(df.itertuples(), key=lambda r: -int(r.id)) if len(df) else []:
        if str(r.status) != "finished":
            continue
        try:
            j = project.job(int(r.id))
        except Exception:                        # noqa: BLE001
            continue
        f = j.find(LIST)
        if f:
            out += listed(os.path.dirname(f))
    return out


def open_session(project, job, edit_path: str, log=lambda *a: None) -> list:
    """Registered in this (the editor's worker) process before the engine builds its topology: the records."""
    from . import restraints as rs
    mons, recs = load(session_files(project, job, edit_path), log)
    if mons:
        rs.register_monomers(mons)
        log(f"[restraints] ligand dictionaries: {', '.join(sorted(mons))}")
    return recs


def _session_list(eng) -> list:
    try:
        with open(os.path.join(eng.edit_path, LIST), encoding="utf-8") as fh:
            return list(json.load(fh) or [])
    except (OSError, ValueError, AttributeError, TypeError):
        return []


def records(eng) -> list:
    """The session's dictionaries: every user entry registered (code, title, source file, counts, residues of that code
    in the model)."""
    from . import restraints as rs
    names = [str(x) for x in eng.T.res_name]
    out = []
    for code, m in sorted(rs.user_monomers().items()):
        u = m.get("user") or {}
        out.append(dict(code=code, title=u.get("title", ""), file=u.get("source", ""), path=u.get("path", ""),
                        atoms=len(m["atoms"]), hydrogens=sum(len(v) for v in m["h"].values()), bonds=len(m["bonds"]),
                        angles=len(m["angles"]), torsions=len(m["tors"]), chiral=len(m["chir"]), planes=len(m["planes"]),
                        in_model=names.count(code), replaces_library=code in rs._REPLACED))
    return out


def model_atoms(eng, code: str):
    """Heavy-atom names of the first residue of this code in the model (None: none there)."""
    for r, n in enumerate(eng.T.res_name):
        if str(n) == code:
            return list(eng.T.res_atoms[r].keys())
    return None


def session_paths(eng) -> list:
    """Project paths of the session's dictionaries (what Save as job / Launch hand RefineModel's ligand_restraints)."""
    from . import restraints as rs
    root = getattr(eng, "root", "") or ""
    out = []
    for m in rs.user_monomers().values():
        p = (m.get("user") or {}).get("path") or ""
        if p and os.path.exists(p):
            out.append(_rel(root, p) if root else p)
    return sorted(set(out))


def add(prj, eng, text: str, code: str = "", source: str = "", replace_model: bool = True) -> dict:
    """A dictionary given to the editor (its text): parsed, validated (against the model's residue of that code when
    there is one), kept in the project (models/restraints/<CODE>.cif) and the edit folder's list, registered, and the
    model's restraints built again when it holds that residue (atoms unchanged). {ok, code, validation, restraints}; a
    dictionary with errors is not kept (ok False, the reasons)."""
    from . import restraints as rs
    ents = parse(text, source)
    want = str(code or "").strip().upper()
    if want and want in ents:
        E = ents[want]
    elif want and len(ents) == 1:
        E = next(iter(ents.values()))
        E["code"] = want
    elif len(ents) == 1:
        E = next(iter(ents.values()))
    else:
        raise ValueError(f"the file holds {len(ents)} compounds ({', '.join(sorted(ents))}): name the one to use")
    held = model_atoms(eng, E["code"])
    v = validate(E, held)
    if not v["ok"]:
        return dict(used=False, code=E["code"], validation=v, restraints=records(eng))
    if held is not None and (eng.live is not None or eng.pending is not None or eng.build_open is not None):
        raise ValueError(f"the model holds {E['code']}: accept or reject the open edit first (its restraints change)")
    root = getattr(prj, "root", None) or getattr(eng, "root", None) or eng.edit_path
    renamed = bool(want) and want not in ents     # (a file kept as given - AceDRG's own text - unless its code changed)
    path = save(root, E, None if renamed or len(ents) > 1 else text)
    mon = to_monomer(E)
    mon["user"]["path"] = path
    mon["user"]["source"] = source or os.path.basename(path)
    rs.register_monomers({E["code"]: mon})
    L = [r for r in _session_list(eng) if r.get("code") != E["code"]]
    rel = os.path.relpath(path, eng.edit_path) if eng.edit_path and os.path.isabs(path) else path
    L.append(dict(code=E["code"], path=rel, root_rel=_rel(root, path), sha256=sha256_text(text), counts=v["counts"],
                  source=source))                # (path relative to the edit folder: a moved project still finds it)
    if eng.edit_path:
        write_list(eng.edit_path, L)
    retopo = False
    if held is not None and replace_model:
        eng._retopo(eng.edited_model(np.float64))
        retopo = True
    return dict(used=True, code=E["code"], validation=v, restraints=records(eng), retopo=retopo, notes=E.get("notes", []),
                path=_rel(root, path))


def remove(eng, code: str) -> dict:
    from . import restraints as rs
    code = str(code or "").strip().upper()
    if code not in rs.user_monomers():
        raise ValueError(f"{code}: no dictionary of this session")
    held = model_atoms(eng, code) is not None
    if held and (eng.live is not None or eng.pending is not None or eng.build_open is not None):
        raise ValueError(f"the model holds {code}: accept or reject the open edit first")
    rs.unregister_monomers([code])
    if eng.edit_path:
        write_list(eng.edit_path, [r for r in _session_list(eng) if r.get("code") != code])
    if held:
        eng._retopo(eng.edited_model(np.float64))
    return dict(used=False, removed=True, code=code, restraints=records(eng), retopo=held)


def editor_op(prj, j, eng, op: str, q: dict) -> dict:
    """The worker's ops (modelzone._handle): ligand_restraints (the list, RDKit present), restraints_add {text | path,
    code, name}, restraints_rdkit {smiles | block + fmt | ccd (a CCD code to modify), code, title}, restraints_remove
    {code}, restraints_text {code} (the dictionary file's text, to download)."""
    from . import pathmap
    if op == "ligand_restraints":
        return dict(restraints=records(eng), rdkit=have_rdkit())
    if op == "restraints_add":
        text, src = q.get("text") or "", q.get("name") or ""
        if not text and q.get("path"):
            p = pathmap.native(q["path"])
            p = p if os.path.isabs(p) or prj is None else pathmap.join(prj.root, q["path"])
            if not os.path.isfile(p):
                raise ValueError(f"no file {q['path']}")
            with open(p, encoding="utf-8", errors="replace") as f:
                text = f.read()
            src = src or os.path.basename(p)
        if not text.strip():
            raise ValueError("give the restraint dictionary (a .cif from AceDRG, eLBOW / Phenix or Grade)")
        if not is_restraint_cif(text):
            raise ValueError("not a restraint dictionary: no _chem_comp_bond rows with value_dist (a CCD entry has "
                             "coordinates and bond orders only - make restraints from it with RDKit, or with AceDRG / eLBOW)")
        return add(prj, eng, text, q.get("code") or "", src)
    if op == "restraints_rdkit":
        code = str(q.get("code") or "LIG").strip().upper()
        if q.get("ccd"):
            from .ligandreport import ccd_file
            p = ccd_file(prj, str(q["ccd"]).strip().upper(), fetch=True, log=eng.log) if prj is not None else None
            if not p:
                raise ValueError(f"{q['ccd']}: no Chemical Component Dictionary entry (network, or a wrong code)")
            with open(p, encoding="utf-8", errors="replace") as f:
                mol = rdkit_mol(ccd_text=f.read())
            src = f"RDKit from CCD {str(q['ccd']).upper()}"
        elif q.get("smiles"):
            mol = rdkit_mol(smiles=q["smiles"])
            src = "RDKit from SMILES"
        else:
            mol = rdkit_mol(block=q.get("block") or "", fmt=q.get("fmt") or "")
            src = f"RDKit from {(q.get('fmt') or 'mol').upper()}"
        E = from_rdkit(mol, code, q.get("title") or "", int(q.get("seed") or 0), source=src)
        text = write(E)
        out = add(prj, eng, text, code, f"{code}.cif ({src})")
        out["notes"] = E.get("notes", [])
        return out
    if op == "restraints_remove":
        return remove(eng, q.get("code") or "")
    if op == "restraints_text":
        from . import restraints as rs
        m = rs.user_monomers().get(str(q.get("code") or "").upper())
        if m is None:
            raise ValueError("no such dictionary in this session")
        with open((m.get("user") or {}).get("path") or "", encoding="utf-8") as f:
            return dict(code=q["code"].upper(), text=f.read())
    raise ValueError(f"unknown op {op}")
