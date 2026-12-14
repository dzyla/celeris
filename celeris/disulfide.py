# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Disulfides: which cysteine pairs a model bonds, which it could bond, and their geometry.

A pair is named by its two residues' keys "chain:number" (`pair_key`: sorted), so it survives edits that add or remove
atoms elsewhere. Three sources decide what restraints.build bonds (its `disulfides` setting):

    declared   the file's records (mmCIF _struct_conn conn_type_id disulf, PDB SSBOND; modelval.Model.ss), kept when
               the pair's geometry can reach a disulfide (`reach`)
    distance   SG - SG below DETECT_A in the coordinates as read (the rule restraints.build used alone before)
    the editor's own list (modelzone: Form / Break disulfide): the model's `ss` is then the whole list, nothing detected

`survey` reads a model's cysteines the same way for the report, the editor's problems list and the fix queue: per residue
its state (formed / broken / open), partner, SG - SG, both CB - SG - SG angles and chi3 (CB - SG - SG - CB).

    formed  bonded (the topology's pair, or without one SG - SG <= FORMED_A)
    broken  declared in the file but not formed (SG - SG > FORMED_A)
    open    a free pair that can reach a disulfide (`reach`) with SG - SG <= OPEN_SG_A and CB - CB <= OPEN_CB_A now: a
            candidate to form (22 deposited models, 222 pairs, records removed: 0 false; one SG turned 60 / 90 deg
            about CA - CB: 217 / 217 of 225 found, 9 turned SGs paired with another cysteine instead)

Geometry: SG - SG 2.050 +- 0.02 A, CB - SG - SG 103.5 +- 1.8 deg, chi3 two-fold at -85 / +95 deg (restraints.SS_*,
measured in PDB entries). An outlier: SG - SG more than OUT_D_A off, an angle more than OUT_ANGLE off, or |chi3| < CHI3_MIN.
`reach` turns both chi1 (N - CA - CB - SG) over a 5 deg grid with CA and CB fixed and asks for an SG pair within REACH_D_A of
2.050 with both angles within REACH_ANGLE of 103.5; it never proposes a pair the backbone cannot carry.
Density (`evidence`): the map at both SG atoms and at their midpoint, in map rmsd units (trilinear).
"""
from __future__ import annotations

import math

import numpy as np

from .restraints import SS_ANGLE, SS_BOND

FORMED_A = 2.5                  # SG - SG at or below: a disulfide in the coordinates (free thiols in contact sit >= 3.3 A)
DETECT_A = 3.0                  # restraints.build "auto": an undeclared pair this close is bonded
OPEN_SG_A = 4.5                 # a free pair listed as "not formed" only this close now (and reachable): measured below
OPEN_CB_A = 5.0                 # ... and CB - CB at or below this (deposited disulfides 3.4 - 4.3 A; reach decides). 4.6 lost
                                # BPTI 14 - 38 refined without its bond (CB - CB 4.62, reachable); scripts/disulfide_eval.py
                                # calib at 4.6 / 5.0 / 5.5: 0 false open pairs on the 22 deposited models at each, recall with
                                # one SG turned 90 deg 216 / 217 / 217 of 225
DECLARED_CB_A = 6.0             # a declared pair restrained only with CB - CB at or below this (a record the model has left)
REACH_D_A = 0.25                # reach: an SG pair within this of SS_BOND ...
REACH_ANGLE = 15.0              # ... with both CB - SG - SG within this of SS_ANGLE
OUT_D_A = 0.1                   # a geometry outlier: SG - SG this far from SS_BOND (5 sd),
OUT_ANGLE = 16.0                # a CB - SG - SG this far from SS_ANGLE (6 sd),
CHI3_MIN = 40.0                 # |chi3| below this (eclipsed). Limits from 222 deposited disulfides of 22 models (crystal
                                # and cryo-EM, scripts/disulfide_eval.py calib): the bond / angle kinds' 4 sd flagged 33 (15 at
                                # |chi3| 140 - 180, which real disulfides take; 14 angles 115 - 118 deg in crystal structures)
CB_SG, CA_CB_SG = 1.810, 113.9  # the library's CYS (measured, make_monomer_restraints.py): CB - SG, CA - CB - SG


def rkey(chain, num) -> str:
    return f"{chain}:{num}"


def pair_key(a: str, b: str) -> tuple:
    a, b = str(a), str(b)
    return (a, b) if a <= b else (b, a)


def pairs_of(items) -> list:
    """A list of pairs (any [a, b] sequences) as sorted unique pair keys."""
    out = set()
    if items is None or (hasattr(items, "size") and not items.size):     # (None; an empty array from a field-wise concatenation)
        return []
    for p in items:
        if p is None or len(p) != 2 or str(p[0]) == str(p[1]):
            continue
        out.add(pair_key(p[0], p[1]))
    return sorted(out)


def cysteines(model) -> dict:
    """{residue key: {N, CA, CB, SG atom indices (missing: absent), i: the residue's index}} of every residue with an SG
    (CYS and its variants) in residue order."""
    from . import modelgeom as mg
    r = mg.residues(model)
    nm = model.name.astype(str)
    out = {}
    for i, (s, e) in enumerate(zip(r["start"], r["end"])):
        at = {str(nm[k]): int(k) for k in range(s, e)}
        if "SG" not in at or "CB" not in at:
            continue
        if str(model.element[at["SG"]]).upper() != "S":
            continue
        at["i"] = i
        out[rkey(r["chain"][i], r["num"][i])] = at
    return out


def _dih(a, b, c, d) -> float:
    b0, b1, b2 = a - b, c - b, d - c
    b1 = b1 / (np.linalg.norm(b1) or 1.0)
    v = b0 - (b0 @ b1) * b1
    w = b2 - (b2 @ b1) * b1
    return float(math.degrees(math.atan2(np.cross(b1, v) @ w, v @ w)))


def _ang(a, b, c) -> float:
    u, v = a - b, c - b
    cs = (u @ v) / ((np.linalg.norm(u) * np.linalg.norm(v)) or 1.0)
    return float(math.degrees(math.acos(max(-1.0, min(1.0, cs)))))


def geometry(x, ca: dict, cb: dict) -> dict:
    """SG - SG (A), the two CB - SG - SG angles (deg: a's, b's) and chi3 CB - SG - SG - CB of residues ca, cb (cysteines()
    entries) at coordinates x."""
    sa, sb, ba, bb = x[ca["SG"]], x[cb["SG"]], x[ca["CB"]], x[cb["CB"]]
    return dict(d=float(np.linalg.norm(sa - sb)), a1=_ang(ba, sa, sb), a2=_ang(bb, sb, sa), chi3=_dih(ba, sa, sb, bb),
                cb=float(np.linalg.norm(ba - bb)))


def outliers(g: dict) -> list:
    """What is out of range in a formed disulfide's geometry (texts; [] = none)."""
    out = []
    if abs(g["d"] - SS_BOND[0]) > OUT_D_A:
        out.append("SG-SG")
    if max(abs(g["a1"] - SS_ANGLE[0]), abs(g["a2"] - SS_ANGLE[0])) > OUT_ANGLE:
        out.append("CB-SG-SG")
    if abs(g["chi3"]) < CHI3_MIN:
        out.append("chi3")
    return out


def _sg_circle(n, ca, cb, steps: int) -> np.ndarray:
    """SG positions over chi1 (steps around the circle) for fixed N, CA, CB."""
    u = cb - ca
    u = u / np.linalg.norm(u)
    ref = n - ca
    ref = ref - (ref @ u) * u
    if np.linalg.norm(ref) < 1e-6:
        ref = np.cross(u, [1.0, 0, 0]) if abs(u[0]) < 0.9 else np.cross(u, [0, 1.0, 0])
    ref = ref / np.linalg.norm(ref)
    w = np.cross(u, ref)
    th = math.radians(180.0 - CA_CB_SG)
    t = np.radians(np.arange(steps) * 360.0 / steps)
    r = CB_SG * math.sin(th)
    return cb + CB_SG * math.cos(th) * u + r * (np.cos(t)[:, None] * ref + np.sin(t)[:, None] * w)


def reach(x, ca: dict, cb: dict, steps: int = 72) -> dict:
    """Whether the two cysteines can make a disulfide with their CA and CB where they are (both chi1 turned on a grid):
    {ok, d (best SG - SG), a1, a2, sg_a, sg_b (the SG positions of the best pair, A), cb (CB - CB)}."""
    cbcb = float(np.linalg.norm(x[ca["CB"]] - x[cb["CB"]]))
    out = dict(ok=False, d=None, a1=None, a2=None, sg_a=None, sg_b=None, cb=cbcb)
    if cbcb > OPEN_CB_A + 0.5 or "CA" not in ca or "CA" not in cb:
        return out
    def circle(c):
        nn = x[c["N"]] if "N" in c else x[c["CA"]] + np.array([1.0, 0.0, 0.0])
        return _sg_circle(nn, x[c["CA"]], x[c["CB"]], steps)
    A, B = circle(ca), circle(cb)
    ba, bb = x[ca["CB"]], x[cb["CB"]]
    D = B[None] - A[:, None]                         # (i, j, 3): SG_b - SG_a
    d = np.linalg.norm(D, axis=2)
    ua = ba[None] - A                                # SG_a -> CB_a
    ub = bb[None] - B
    cos1 = np.einsum("ik,ijk->ij", ua, D) / (np.linalg.norm(ua, axis=1)[:, None] * np.maximum(d, 1e-9))
    cos2 = np.einsum("jk,ijk->ij", ub, -D) / (np.linalg.norm(ub, axis=1)[None, :] * np.maximum(d, 1e-9))
    a1 = np.degrees(np.arccos(np.clip(cos1, -1, 1)))
    a2 = np.degrees(np.arccos(np.clip(cos2, -1, 1)))
    cost = (np.abs(d - SS_BOND[0]) / REACH_D_A) ** 2 + ((a1 - SS_ANGLE[0]) / REACH_ANGLE) ** 2 + ((a2 - SS_ANGLE[0]) / REACH_ANGLE) ** 2
    i, j = np.unravel_index(int(np.argmin(cost)), cost.shape)
    ok = abs(d[i, j] - SS_BOND[0]) <= REACH_D_A and abs(a1[i, j] - SS_ANGLE[0]) <= REACH_ANGLE and abs(a2[i, j] - SS_ANGLE[0]) <= REACH_ANGLE
    out.update(ok=bool(ok), d=float(d[i, j]), a1=float(a1[i, j]), a2=float(a2[i, j]), sg_a=A[i], sg_b=B[j])
    return out


def bonded_pairs(model, x=None, declared=(), mode: str = "auto", log=None) -> tuple[list, dict]:
    """The pairs restraints.build bonds, and what decided (counts): mode auto = declared pairs (CB - CB <= DECLARED_CB_A)
    + undeclared ones with SG - SG < DETECT_A; keep = declared only; list = declared exactly as given (the editor's own
    list: no distance rule, no CB limit); off = none."""
    x = np.asarray(model.xyz if x is None else x, np.float64)
    C = cysteines(model)
    info = dict(declared=0, distance=0, declared_dropped=[], declared_missing=[])
    mode = (mode or "auto").lower()
    if mode == "off" or len(C) < 2:
        return [], info
    out = set()
    for a, b in pairs_of(declared):
        if a not in C or b not in C:
            info["declared_missing"].append([a, b])
            continue
        g = geometry(x, C[a], C[b])
        if mode != "list" and g["cb"] > DECLARED_CB_A:
            info["declared_dropped"].append([a, b, round(g["cb"], 2)])
            continue
        out.add((a, b))
        info["declared"] += 1
    if mode == "auto":
        keys = list(C)
        sg = np.stack([x[C[k]["SG"]] for k in keys])
        used = {k for p in out for k in p}
        D = np.linalg.norm(sg[:, None] - sg[None], axis=2)
        for u, v in zip(*np.nonzero((D < DETECT_A) & (D > 0))):
            if u < v and keys[u] not in used and keys[v] not in used:
                out.add(pair_key(keys[u], keys[v]))
                used |= {keys[u], keys[v]}
                info["distance"] += 1
    if log is not None and (info["declared_dropped"] or info["declared_missing"]):
        log(f"[restraints] disulfides not restrained: {len(info['declared_dropped'])} declared pairs too far apart "
            f"(CB-CB > {DECLARED_CB_A:g} A), {len(info['declared_missing'])} naming no cysteine SG")
    return sorted(out), info


COLUMNS = ("ss_state", "ss_partner", "ss_d", "ss_a1", "ss_a2", "ss_chi3")


def survey(model, x=None, bonded=None, declared=(), ignore=(), C: dict | None = None) -> dict:
    """Every cysteine's disulfide state (module docstring): {pairs: [{a, b, state, d, a1, a2, chi3, cb, outliers, reach}],
    residues: {key: {state, partner, d, a1 (its own CB-SG-SG), a2 (the partner's), chi3}}, counts}. bonded: the
    topology's pairs (None: judged from the coordinates, SG - SG <= FORMED_A); declared: the file's pairs (`broken` when
    not formed); ignore: pairs never listed as open (the editor's breaks); C: cysteines(model), when the caller keeps it."""
    x = np.asarray(model.xyz if x is None else x, np.float64)
    C = cysteines(model) if C is None else C
    keys = list(C)
    declared = set(pairs_of(declared))
    ignore = set(pairs_of(ignore))
    formed = set()
    if bonded is not None:
        formed = {p for p in pairs_of(bonded) if p[0] in C and p[1] in C}
    elif len(keys) > 1:
        sg = np.stack([x[C[k]["SG"]] for k in keys])
        D = np.linalg.norm(sg[:, None] - sg[None], axis=2)
        for u, v in zip(*np.nonzero((D <= FORMED_A) & (D > 0))):
            if u < v:
                formed.add(pair_key(keys[u], keys[v]))
    rows, used = [], {k for p in formed for k in p}
    for a, b in sorted(formed):
        g = geometry(x, C[a], C[b])
        rows.append(dict(a=a, b=b, state="formed", outliers=outliers(g), **g))
    for a, b in sorted(declared - formed):
        if a in C and b in C and a not in used and b not in used:
            g = geometry(x, C[a], C[b])
            rows.append(dict(a=a, b=b, state="broken", outliers=[], **g))
            used |= {a, b}
    free = [k for k in keys if k not in used]
    if len(free) > 1:
        sg = np.stack([x[C[k]["SG"]] for k in free])
        cbx = np.stack([x[C[k]["CB"]] for k in free])
        D = np.linalg.norm(sg[:, None] - sg[None], axis=2)
        Dc = np.linalg.norm(cbx[:, None] - cbx[None], axis=2)
        cand = []
        for u, v in zip(*np.nonzero((D <= OPEN_SG_A) & (Dc <= OPEN_CB_A))):
            if u < v and pair_key(free[u], free[v]) not in ignore:
                rc = reach(x, C[free[u]], C[free[v]])
                if rc["ok"]:
                    cand.append((float(D[u, v]), free[u], free[v], rc))
        for _d, a, b, rc in sorted(cand, key=lambda q: (q[3]["cb"], q[0])):   # each cysteine in one pair: CB - CB nearest first
            if a in used or b in used:
                continue
            a, b = pair_key(a, b)
            g = geometry(x, C[a], C[b])
            rows.append(dict(a=a, b=b, state="open", outliers=[], reach=round(rc["d"], 3), **g))
            used |= {a, b}
    res = {}
    for p in rows:
        for me, other, mine, theirs in ((p["a"], p["b"], p["a1"], p["a2"]), (p["b"], p["a"], p["a2"], p["a1"])):
            res[me] = dict(state=p["state"], partner=other, d=p["d"], a1=mine, a2=theirs, chi3=p["chi3"], outliers=p["outliers"])
    counts = dict(cysteines=len(keys), formed=sum(p["state"] == "formed" for p in rows),
                  broken=sum(p["state"] == "broken" for p in rows), open=sum(p["state"] == "open" for p in rows),
                  outliers=sum(bool(p["outliers"]) for p in rows if p["state"] == "formed"))
    return dict(pairs=rows, residues=res, counts=counts)


def columns(S: dict, keys) -> dict:
    """The residue table's columns (COLUMNS) for residues named by keys ("chain:number", in table order) from a survey."""
    out = {c: [] for c in COLUMNS}
    R = S["residues"]
    for k in keys:
        e = R.get(str(k))
        out["ss_state"].append(e["state"] if e else "")
        out["ss_partner"].append(e["partner"] if e else "")
        for c, f in (("ss_d", "d"), ("ss_a1", "a1"), ("ss_a2", "a2"), ("ss_chi3", "chi3")):
            out[c].append(round(float(e[f]), 3) if e else None)
    return out


def evidence(vol, apix: float, origin_a, points, rmsd: float | None = None) -> list:
    """The map at points (A, (k, 3)) in rmsd units of the map (trilinear; vol (z, y, x))."""
    from scipy.ndimage import map_coordinates
    v = np.asarray(vol, np.float32)
    s = float(rmsd) if rmsd else float(v.std()) or 1.0
    m = float(v.mean())
    P = (np.asarray(points, np.float64).reshape(-1, 3) - np.asarray(origin_a, np.float64)) / float(apix)
    val = map_coordinates(v, [P[:, 2], P[:, 1], P[:, 0]], order=1, mode="constant", cval=m)
    return [round((float(t) - m) / s, 2) for t in val]
