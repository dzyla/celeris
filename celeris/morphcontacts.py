# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What changes along a Model along a motion (modelmorph.py): the residues that move most, the hydrogen bonds, salt bridges
and residue contacts gained or lost between two frames, and the interfaces between the model's bodies and chains frame
by frame - every bond by the package's own rules, every change against what the data can tell apart.

All frames are the same atoms in the same order (frames/frame_NN.pdb of a ModelMorph job). Heavy atoms only.

Measurements (nothing here defines chemistry of its own):
- Hydrogen bonds and salt bridges: studio_analysis.hbonds over the whole model = interfaces.py's rules (fastPISA's, which
  reproduce PISA): donor / acceptor heavy atoms <= 3.89 A, every covalent antecedent of either end at >= 90 deg, neither
  end coordinating a metal, donors and acceptors capped (closest first, over the whole model); salt bridges Arg / Lys /
  His vs Asp / Glu <= 4.0 A. Within a chain, within a body and between them alike. H-bonds are atom pairs; salt bridges
  are counted per residue pair (the closest such atom pair: a bridge moving from OD1 to OD2 is no change).
- Contacts: studio_analysis.contacts (ChimeraX's: overlap = r1 + r2 - d - 0.4 A for a donor-acceptor pair >= -0.4 A on
  the surfaces' united-atom radii; pairs in one residue or four or fewer bonds apart left out), counted per residue
  pair; its measure is the gap -overlap (A) of the residue pair's closest atom pair (a contact: gap <= 0.4 A).
- Interfaces per frame: interfaces.analyze (PISA's buried area, solvation dG, interface H-bonds and salt bridges) twice
  - with the motion's rigid bodies as molecules (`parts`: body-body interfaces, also inside one chain) and by chains
  (ligands merged into their chain). The H-bond counts there are PISA's per interface (capacities within the
  interface); the bond list compared between frames caps them over the whole model, so the two may differ by a bond
  that the whole model gives to another partner.

A change: a bond / contact listed in one frame and not in the other, with its measure (distance, or a contact's gap) in
both frames. Its size is the change of that measure, Delta.
- With a noise floor (frames with half maps: ModeMaps bins, fitted to one half each - ModelMorph fits the frame nearest
  the mean also to its other half map): the same comparison between the two half fits of that one map gives the spread
  of every measure when only the map's noise differs - FLOOR_PCT percentile of |Delta| over the pairs listed in either
  half fit, backbone pairs and side-chain pairs apart; C-alpha distances of residue pairs; each residue's C-alpha; each
  interface's area. A change whose |Delta| is not above the floor of its class is `within_noise`, never a finding; every
  change carries |Delta| / floor (`vs_floor`). The floor replaces the margin below.
- Without halves (a series or path: the full set's mean and modes): not cross-validated, no noise floor. A change must
  cross its cutoff by MARGIN_A (3.9 -> 4.0 A is `borderline`), and only changes carried by the backbone are findings.
Support: `backbone` when both atoms are backbone or the residues' C-alpha atoms move closer (gained) / apart (lost) by
at least the floor's C-alpha pair spread (else MARGIN_A); otherwise `side chain`. A map coarser than SIDE_CHAIN_RES_A
does not place side chains (ModelMorph makes no rotamer search), so side-chain changes there are `model_only`: hidden by
default on the page, never findings.

Top movers: residues ranked by the displacement of their C-alpha (modelmorph.residue_atoms' point), with the largest per
chain and per body, each residue's body / hinge flag and, with a floor, its own C-alpha difference between the half fits.

New ModelMorph jobs write data/jNNN_contacts.json (the overview: per-frame interface curves, the floor, the comparisons
made) and data/jNNN_contacts_fAA_fBB.json / .csv for frame 1 vs the last and each end vs the anchor; finished jobs get
any pair (and the per-step table) on request (GET /api/project/latent/morph/contacts[/steps] -> `request` /
`request_steps`): what is not in a file yet is computed on the CPU in a process of its own (`start`: python -m
celeris.morphcontacts ROOT JOB --what A-B | steps, one per job at a time, progress in data/NNN/contacts/progress.json,
never in a request thread - an older job of 16k atoms and 10 frames takes ~100 s) and kept in data/NNN/contacts/; the
page polls. Jobs made before the floor have none (it needs a second fit of the anchor).
"""
from __future__ import annotations

import csv
import contextlib
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
from . import pathmap

VERSION = 2
MARGIN_A = 1.0                  # without a floor: a change crosses its cutoff by this much (and C-alpha support moves this much)
SIDE_CHAIN_RES_A = 4.0          # side chains are not placed by a map coarser than this
FLOOR_PCT = 95                  # the noise floor: this percentile of |Delta| between the two half fits of one map
TOP_MOVERS = 40
MAX_ROWS = 4000                 # changes kept per kind and direction in the JSON (the CSV has every one)
ANALYZE_MAX_ATOMS = 200000      # interface curves (two analyze runs a frame) only up to this many heavy atoms
PROTEIN_BACKBONE = frozenset(("N", "CA", "C", "O", "OXT"))
NUCLEIC_BACKBONE = frozenset(("P", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
                              "C2'", "O2'", "C1'"))
KINDS = ("hbond", "salt_bridge", "contact")
KIND_LABEL = {"hbond": "hydrogen bond", "salt_bridge": "salt bridge", "contact": "contact"}
CLASSES = ("backbone", "side_chain")


def _cut(kind: str) -> float:
    """The cutoff of each measure: PISA's H-bond / salt-bridge distances, ChimeraX's contact gap."""
    from . import interfaces as ifc
    from . import studio_analysis as sa
    return {"hbond": ifc.HBOND_MAX_A, "salt_bridge": ifc.SALT_MAX_A, "contact": -sa.CONTACT_OVERLAP}[kind]


# ============================================================================================ one frame
def _heavy(model):
    from . import modelval as mv
    el = np.char.upper(np.char.strip(np.asarray(model.element).astype(str)))
    keep = np.flatnonzero(~np.isin(el, ("H", "D")))
    return model if len(keep) == len(model) else mv.subset(model, keep)


class Frame:
    """One frame's model measured: heavy atoms (index h, file order), residues, PISA's H-bonds and salt bridges and
    ChimeraX's contacts over the whole model (studio_analysis)."""

    def __init__(self, model):
        from . import interfaces as ifc
        from . import modelgeom
        from . import studio_analysis as sa
        from .modelmorph import residue_atoms
        m = _heavy(model)
        self.model = m
        self.x = np.asarray(m.xyz, np.float64)
        res = residue_atoms(m)
        nm = np.char.upper(np.char.strip(np.asarray(m.name).astype(str)))
        rn = np.char.upper(np.char.strip(np.asarray(m.resname).astype(str)))
        ri = np.asarray(res["atom_res"], np.int64)
        kind = modelgeom.residues(m)["kind"].astype(str)
        prot, nuc = kind[ri] == "protein", kind[ri] == "nucleic"
        self.n, self.res, self.name = len(nm), ri, nm
        self.bb = (prot & np.isin(nm, list(PROTEIN_BACKBONE))) | (nuc & np.isin(nm, list(NUCLEIC_BACKBONE)))
        self.charge = np.array([ifc.SALT_CHARGES.get((r, a), 0) for r, a in zip(rn, nm)], np.int8)
        self.rchain, self.rnum, self.rname = res["chain"], res["num"], res["name"]
        self.rpoint = np.asarray(res["idx"], np.int64)
        self.nres = len(self.rchain)
        self.rkey = np.char.add(np.char.add(self.rchain.astype(str), ":"), self.rnum.astype(str))
        self.S = S = sa.SceneAtoms([(0, m)])
        self.A = S.A
        self.inv = S.inv                                   # h -> Atoms index (-1: a dropped alternate)
        allm = np.ones(S.A.n, bool)
        hb = sa.hbonds(S, allm, None, salt=True, limit=None)["pairs"]
        self.hb, self.salt = {}, {}
        for p in hb:
            i, j = int(p["a1"]), int(p["a2"])
            if p["kind"] == "hbond":
                self.hb[(min(i, j), max(i, j))] = (float(p["d"]), i)          # (distance, donor)
            elif p["kind"] == "salt_bridge":
                k = self._rkey(i, j)
                if k[0] != k[1] and (k not in self.salt or p["d"] < self.salt[k][0]):
                    self.salt[k] = (float(p["d"]),) + self._ordered(i, j)
        self.con = {}
        for p in sa.contacts(S, allm, None, clash=False, limit=None)["pairs"]:
            i, j = int(p["a1"]), int(p["a2"])
            k = self._rkey(i, j)
            g = -float(p["overlap"])
            if k[0] != k[1] and (k not in self.con or g < self.con[k][0]):
                self.con[k] = (g,) + self._ordered(i, j)

    def _rkey(self, i, j):
        a, b = int(self.res[i]), int(self.res[j])
        return (a, b) if a <= b else (b, a)

    def _ordered(self, i, j):
        return (i, j) if self.res[i] <= self.res[j] else (j, i)

    def dist(self, i, j) -> float:
        return float(np.linalg.norm(self.x[i] - self.x[j]))

    def _atoms_of(self, r):
        return np.flatnonzero(self.res == r)

    def salt_d(self, r1, r2) -> tuple:
        """The closest opposite-charge atom pair of two residues: (d, i, j); (inf, -1, -1) without one."""
        ia = self._atoms_of(r1)
        ib = self._atoms_of(r2)
        ia, ib = ia[self.charge[ia] != 0], ib[self.charge[ib] != 0]
        if not len(ia) or not len(ib):
            return (np.inf, -1, -1)
        D = np.sqrt(((self.x[ia][:, None] - self.x[ib][None]) ** 2).sum(-1))
        D[self.charge[ia][:, None] * self.charge[ib][None] >= 0] = np.inf
        k = int(D.argmin())
        return (float(D.flat[k]), int(ia[k // len(ib)]), int(ib[k % len(ib)]))

    def gap(self, r1, r2) -> tuple:
        """ChimeraX's contact measure of two residues: the smallest gap d - r1 - r2 (+ 0.4 A for a donor-acceptor pair)
        over their atom pairs not within four bonds: (gap, i, j)."""
        from . import studio_analysis as sa
        ia, ib = self._atoms_of(r1), self._atoms_of(r2)
        A, S = self.A, self.S
        ka, kb = self.inv[ia], self.inv[ib]
        ok_a, ok_b = ka >= 0, kb >= 0
        ia, ib, ka, kb = ia[ok_a], ib[ok_b], ka[ok_a], kb[ok_b]
        if not len(ia) or not len(ib):
            return (np.inf, -1, -1)
        D = np.sqrt(((self.x[ia][:, None] - self.x[ib][None]) ** 2).sum(-1))
        hb = (S.donor[ka][:, None] & S.acceptor[kb][None]) | (S.acceptor[ka][:, None] & S.donor[kb][None])
        G = D - A.radius[ka][:, None] - A.radius[kb][None] + np.where(hb, sa.CONTACT_ALLOWANCE, 0.0)
        near = S.near_bonds()[ka][:, kb].toarray() > 0
        G[near] = np.inf
        k = int(G.argmin())
        return (float(G.flat[k]), int(ia[k // len(ib)]), int(ib[k % len(ib)]))


# ============================================================================================ interfaces per frame
def body_parts(model, meta: dict) -> np.ndarray:
    """Per atom of model its body label ("1", "2", ...; None: a residue without a body) from meta {chain:number: {body}}."""
    from .modelmorph import residue_atoms
    res = residue_atoms(model)
    lab = []
    for c, n in zip(res["chain"].tolist(), res["num"].tolist()):
        b = (meta.get(f"{c}:{n}") or {}).get("body")
        lab.append(None if b is None else str(int(b)))
    return np.asarray(lab, object)[np.asarray(res["atom_res"], np.int64)]


def interfaces_of(model, meta: dict | None = None, dev=None) -> dict:
    """PISA's interfaces of one frame: between the bodies (meta's) and between the chains. Per grouping a list of
    {pair, a, b, area, dg, hbonds, salt_bridges}."""
    from . import interfaces as ifc
    t0 = time.perf_counter()
    m = _heavy(model)
    out = {}
    runs = [("chains", dict(ligands="merge"))]
    if meta and any((v or {}).get("body") is not None for v in meta.values()):
        parts = body_parts(m, meta)
        if len({x for x in parts.tolist() if x is not None}) > 1:
            runs.insert(0, ("bodies", dict(ligands="none", parts=parts)))
    for g, kw in runs:
        r = ifc.analyze(m, dev=dev, **kw)
        rows = []
        for f in r["interfaces"]:
            a, b = f["labels"]
            a, b = (a, b) if _order(a) <= _order(b) else (b, a)
            rows.append(dict(pair=f"{a}|{b}", a=a, b=b, area=round(float(f["area"]), 1), dg=round(float(f["dg"]), 2),
                             hbonds=int(f["n_hbonds"]), salt_bridges=int(f["n_salt_bridges"])))
        out[g] = rows
    out["seconds"] = round(time.perf_counter() - t0, 2)
    return out


def _order(label: str):
    return (0, int(label), "") if str(label).isdigit() else (1, 0, str(label))


def curves(per_frame: list) -> dict:
    """Per-frame interfaces (interfaces_of of each frame) -> per grouping, per pair the series over frames (0 where the
    pair buries nothing in a frame)."""
    out = {}
    F = len(per_frame)
    for g in ("bodies", "chains"):
        if not any(g in x for x in per_frame):
            continue
        pairs = {}
        for f, x in enumerate(per_frame):
            for r in x.get(g) or []:
                e = pairs.setdefault(r["pair"], dict(pair=r["pair"], a=r["a"], b=r["b"],
                                                     **{k: [0.0 if k in ("area", "dg") else 0] * F
                                                        for k in ("area", "dg", "hbonds", "salt_bridges")}))
                for k in ("area", "dg", "hbonds", "salt_bridges"):
                    e[k][f] = r[k]
        rows = list(pairs.values())
        for e in rows:
            e["max_area"] = max(e["area"])
            e["range_area"] = round(max(e["area"]) - min(e["area"]), 1)
        rows.sort(key=lambda e: (-e["max_area"], e["pair"]))
        out[g] = rows
    return out


# ============================================================================================ compare two frames
def _meta_arrays(Fr: Frame, meta: dict | None):
    meta = meta or {}
    body = np.array([(meta.get(k) or {}).get("body") for k in Fr.rkey.tolist()], object)
    hinge = np.array([bool((meta.get(k) or {}).get("hinge")) for k in Fr.rkey.tolist()], bool)
    return body, hinge


def _cls(Fr: Frame, i: int, j: int) -> str:
    return "backbone" if Fr.bb[i] and Fr.bb[j] else "side_chain"


def _atoms_label(Fr: Frame, i: int, j: int) -> str:
    a, b = bool(Fr.bb[i]), bool(Fr.bb[j])
    return "backbone-backbone" if a and b else "side chain-side chain" if not (a or b) else "backbone-side chain"


def compare(FA: Frame, FB: Frame, meta: dict | None = None, res_a: float | None = None, notes=(), frames=(1, 2),
            floor: dict | None = None, curve: dict | None = None, log=lambda *a: None) -> dict:
    """What changes from frame FA to FB (Frames of the same atoms). meta: "chain:number" -> {"body", "hinge"}; res_a: the
    frames' resolution; notes: the job's caveats; frames: their 1-based numbers; floor: the half fits' spread (floor_of)
    or None; curve: the interface curves (curves()) to read both frames' interfaces from."""
    t0 = time.time()
    if FA.n != FB.n:
        raise ValueError(f"the two frames hold different atoms ({FA.n} vs {FB.n})")
    body, hinge = _meta_arrays(FA, meta)
    pa, pb = FA.x[FA.rpoint], FB.x[FB.rpoint]
    sc_ok = res_a is not None and res_a <= SIDE_CHAIN_RES_A
    fl = (floor or {}).get("delta_a") if floor else None
    ca_sup = float((floor or {}).get("ca_pair_a") or MARGIN_A) if floor else MARGIN_A
    spread = {c: [] for c in CLASSES}
    ca_spread = []
    rows, counts = [], {}

    def row(kind, i, j, da, db, inA, donor=-1):
        r1, r2 = int(FA.res[i]), int(FA.res[j])
        if r1 > r2:
            i, j, r1, r2 = j, i, r2, r1
        change = "lost" if inA else "gained"
        c1, c2 = float(np.linalg.norm(pa[r1] - pa[r2])), float(np.linalg.norm(pb[r1] - pb[r2]))
        cls = _cls(FA, i, j)
        moved = (c1 - c2 >= ca_sup) if change == "gained" else (c2 - c1 >= ca_sup)
        support = "backbone" if cls == "backbone" or moved else "side chain"
        delta = (db - da) if np.isfinite(da) and np.isfinite(db) else np.inf
        if fl:                                     # (a class with no pairs in the half fits: the other class's floor)
            f_ = fl.get(cls)
            f_ = float(f_ if f_ is not None else max([v for v in fl.values() if v is not None] or [0.0]))
            ratio = abs(delta) / f_ if f_ > 0 else np.inf
            status = "change" if ratio > 1.0 else "within_noise"
        else:
            ratio = None
            other = da if change == "gained" else db
            status = "change" if other > _cut(kind) + MARGIN_A else "borderline"
        model_only = support != "backbone" and not sc_ok
        finding = status == "change" and not model_only and (bool(fl) or support == "backbone")
        b1, b2 = body[r1], body[r2]
        out = dict(kind=kind, change=change, status=status, chain1=str(FA.rchain[r1]), res1=str(FA.rnum[r1]),
                   name1=str(FA.rname[r1]), atom1=str(FA.name[i]), chain2=str(FA.rchain[r2]), res2=str(FA.rnum[r2]),
                   name2=str(FA.rname[r2]), atom2=str(FA.name[j]),
                   d_a=None if not np.isfinite(da) else round(float(da), 2),
                   d_b=None if not np.isfinite(db) else round(float(db), 2),
                   d_change=None if not np.isfinite(delta) else round(float(delta), 2),
                   vs_floor=None if ratio is None else (None if not np.isfinite(ratio) else round(float(ratio), 2)),
                   ca_a=round(c1, 2), ca_b=round(c2, 2), ca_change=round(c2 - c1, 2), atoms=_atoms_label(FA, i, j),
                   support=support, model_only=bool(model_only), finding=bool(finding),
                   interface=bool(FA.rchain[r1] != FA.rchain[r2]),
                   body1=None if b1 is None else int(b1), body2=None if b2 is None else int(b2),
                   inter_body=bool(b1 is not None and b2 is not None and b1 != b2),
                   hinge=bool(hinge[r1] or hinge[r2]), r1=r1, r2=r2, i=int(i), j=int(j))
        if kind == "hbond":
            out["donor"] = 1 if donor == i else 2 if donor == j else 0
        return out

    for kind in KINDS:
        DA, DB = (FA.hb, FB.hb) if kind == "hbond" else (FA.salt, FB.salt) if kind == "salt_bridge" else (FA.con, FB.con)
        n = dict(first=len(DA), second=len(DB), kept=0)
        for key in set(DA) | set(DB):
            inA, inB = key in DA, key in DB
            if kind == "hbond":
                i, j = key
                da = DA[key][0] if inA else FA.dist(i, j)
                db = DB[key][0] if inB else FB.dist(i, j)
                donor = (DA if inA else DB)[key][1]
            else:
                r1, r2 = key
                measure = (lambda Fr, a, b: Fr.salt_d(a, b)) if kind == "salt_bridge" else (lambda Fr, a, b: Fr.gap(a, b))
                ga = DA[key] if inA else measure(FA, r1, r2)
                gb = DB[key] if inB else measure(FB, r1, r2)
                da, db = ga[0], gb[0]
                i, j = (ga if inA else gb)[1:]
                donor = -1
            if inA and inB:
                n["kept"] += 1
                if np.isfinite(da) and np.isfinite(db):
                    spread[_cls(FA, i, j)].append(abs(db - da))
                    r1_, r2_ = int(FA.res[i]), int(FA.res[j])
                    ca_spread.append(abs(float(np.linalg.norm(pb[r1_] - pb[r2_]) - np.linalg.norm(pa[r1_] - pa[r2_]))))
                continue
            if i < 0:
                continue
            rows.append(row(kind, i, j, da, db, inA, donor))
            if np.isfinite(da) and np.isfinite(db):
                spread[_cls(FA, i, j)].append(abs(db - da))
        counts[kind] = n
    for kind in KINDS:
        sel = [r for r in rows if r["kind"] == kind]
        x = counts[kind]
        x["within_noise"] = sum(r["status"] == "within_noise" for r in sel)
        x["borderline"] = sum(r["status"] == "borderline" for r in sel)
        for ch in ("gained", "lost"):
            s = [r for r in sel if r["change"] == ch and r["status"] == "change"]
            x[ch] = len(s)
            x[ch + "_backbone"] = sum(r["support"] == "backbone" for r in s)
            x[ch + "_findings"] = sum(r["finding"] for r in s)
            x[ch + "_model_only"] = sum(r["model_only"] for r in s)
            x[ch + "_interface"] = sum(r["interface"] for r in s)
            x[ch + "_inter_body"] = sum(r["inter_body"] for r in s)
    rows.sort(key=lambda r: (KINDS.index(r["kind"]), r["status"] != "change", r["change"],
                             -abs(r["d_change"] if r["d_change"] is not None else 99.0)))
    groups = dict(chains=_group(rows, lambda r: str(FA.rchain[r]), FA, "chain"))
    if any(b is not None for b in body):
        groups["bodies"] = _group(rows, lambda r: None if body[r] is None else str(int(body[r])), FA, "body")
    ifs = _interfaces_at(curve, frames, floor, groups)
    movers = top_movers(FA, FB, body, hinge, floor)
    out = dict(version=VERSION, frames=[int(frames[0]), int(frames[1])],
               frames_res_a=None if res_a is None else round(float(res_a), 2),
               criteria=criteria(floor), side_chains_resolved=bool(sc_ok), floor=_floor_short(floor),
               counts=counts, movers=movers, interfaces=ifs,
               atoms=int(FA.n), residues=int(FA.nres), heavy_index="heavy")
    out["caveats"] = caveats(res_a, counts, floor, list(notes))
    out["changes"] = rows
    out["_spread"] = dict(delta={c: np.asarray(v, float) for c, v in spread.items()}, ca_pair=np.asarray(ca_spread, float),
                          ca=np.linalg.norm(pb - pa, axis=1))
    out["seconds"] = round(time.time() - t0, 2)
    return out


def criteria(floor: dict | None) -> dict:
    from . import interfaces as ifc
    from . import studio_analysis as sa
    return dict(hbond="PISA (interfaces.py): donor-acceptor <= %.2f A, antecedents >= %g deg, capacities" % (
                    ifc.HBOND_MAX_A, ifc.HBOND_MIN_DEG),
                salt_bridge=f"PISA: Arg / Lys / His vs Asp / Glu <= {ifc.SALT_MAX_A:g} A, per residue pair",
                contact=f"ChimeraX: overlap >= {sa.CONTACT_OVERLAP:g} A (gap <= {-sa.CONTACT_OVERLAP:g} A), per residue pair",
                change=(f"|Delta| above the noise floor ({FLOOR_PCT}th percentile between two half fits)" if floor else
                        f"crosses its cutoff by {MARGIN_A:g} A (no noise floor)"),
                side_chain_res_a=SIDE_CHAIN_RES_A, margin_a=None if floor else MARGIN_A)


def _group(rows, key_of, Fr, what) -> list:
    """Changes per pair of chains (or bodies), the same chain / body included: gained / lost per kind above the floor or
    margin, findings among them, and those within noise."""
    G = {}
    for r in rows:
        a, b = key_of(r["r1"]), key_of(r["r2"])
        if a is None or b is None:
            continue
        a, b = (a, b) if _order(a) <= _order(b) else (b, a)
        x = G.setdefault((a, b), dict(pair=f"{a}|{b}", a=a, b=b, same=a == b, changes=0, findings=0, small=0,
                                      **{f"{k}_{c}": 0 for k in KINDS for c in ("gained", "lost")}))
        if r["status"] != "change":
            x["small"] += 1
            continue
        x[f"{r['kind']}_{r['change']}"] += 1
        x["changes"] += 1
        x["findings"] += r["finding"]
    out = list(G.values())
    out.sort(key=lambda x: (-x["findings"], -x["changes"], x["pair"]))
    return out


def _interfaces_at(curve, frames, floor, groups) -> dict:
    """Per grouping (bodies first, then chains) the interfaces at both frames (from the curves) with the bond changes
    between them; with a floor each area's change against the half fits' difference of that interface."""
    out = {}
    fa, fb = int(frames[0]) - 1, int(frames[1]) - 1
    for g in ("bodies", "chains"):
        ch = {x["pair"]: x for x in groups.get(g, [])}
        cur = {x["pair"]: x for x in (curve or {}).get(g, [])} if curve else {}
        fl = {x["pair"]: x for x in ((floor or {}).get("interfaces") or {}).get(g, [])}
        rows = []
        for p in list(dict.fromkeys(list(cur) + [k for k, v in ch.items() if not v["same"]])):
            c, x = cur.get(p), ch.get(p)
            e = dict(pair=p, a=(c or x)["a"], b=(c or x)["b"])
            if c is not None and fa < len(c["area"]) and fb < len(c["area"]):
                e.update(area_a=c["area"][fa], area_b=c["area"][fb], d_area=round(c["area"][fb] - c["area"][fa], 1),
                         dg_a=c["dg"][fa], dg_b=c["dg"][fb], d_dg=round(c["dg"][fb] - c["dg"][fa], 2),
                         hbonds_a=c["hbonds"][fa], hbonds_b=c["hbonds"][fb], salt_a=c["salt_bridges"][fa],
                         salt_b=c["salt_bridges"][fb])
                if floor:
                    f_ = fl.get(p)
                    fa_ = float(f_["d_area"]) if f_ else 0.0
                    e["floor_area"] = round(abs(fa_), 1)
                    e["area_within_noise"] = bool(abs(e["d_area"]) <= abs(fa_))
            if x is not None:
                e.update({k: x[k] for k in x if k.endswith(("_gained", "_lost")) or k in ("changes", "findings", "small")})
            rows.append(e)
        rows.sort(key=lambda e: (-max(e.get("area_a", 0), e.get("area_b", 0)), e["pair"]))
        within = [dict(x) for x in ch.values() if x["same"]]
        if rows or within:
            out[g] = dict(pairs=rows, within=within)
    return out


def top_movers(FA: Frame, FB: Frame, body, hinge, floor: dict | None = None, n: int = TOP_MOVERS) -> dict:
    """Residues ranked by their C-alpha's displacement between the frames; the largest per chain and per body; with a
    floor each one's own C-alpha difference between the half fits and whether its move is within it."""
    d = np.linalg.norm(FB.x[FB.rpoint] - FA.x[FA.rpoint], axis=1)
    da = np.linalg.norm(FB.x - FA.x, axis=1)
    amax = np.zeros(FA.nres)
    np.maximum.at(amax, FA.res, da)
    own = None
    if floor and floor.get("ca_per_residue") is not None and len(floor["ca_per_residue"]) == FA.nres:
        own = np.asarray(floor["ca_per_residue"], float)
    p95 = float(floor["ca_a"]) if floor and floor.get("ca_a") is not None else None

    def one(r):
        e = dict(chain=str(FA.rchain[r]), res=str(FA.rnum[r]), name=str(FA.rname[r]), r=int(r), i=int(FA.rpoint[r]),
                 moved_a=round(float(d[r]), 2), atom_max_a=round(float(amax[r]), 2),
                 body=None if body[r] is None else int(body[r]), hinge=bool(hinge[r]))
        if p95 is not None:
            lim = max(p95, float(own[r]) if own is not None else 0.0)
            e.update(half_diff_a=None if own is None else round(float(own[r]), 2), within_noise=bool(d[r] <= lim))
        return e
    order = np.argsort(-d, kind="stable")
    chains = []
    for c in dict.fromkeys(FA.rchain.tolist()):
        ix = np.flatnonzero(FA.rchain == c)
        chains.append(dict(chain=str(c), residues=int(len(ix)), median_a=round(float(np.median(d[ix])), 2),
                           top=one(ix[int(np.argmax(d[ix]))])))
    chains.sort(key=lambda x: -x["top"]["moved_a"])
    bodies = []
    for b in sorted({x for x in body.tolist() if x is not None}):
        ix = np.flatnonzero(np.array([x == b for x in body.tolist()]))
        bodies.append(dict(body=int(b), residues=int(len(ix)), median_a=round(float(np.median(d[ix])), 2),
                           top=one(ix[int(np.argmax(d[ix]))])))
    return dict(top=[one(r) for r in order[:n]], per_chain=chains, per_body=bodies,
                median_a=round(float(np.median(d)), 2) if len(d) else 0.0,
                max_a=round(float(d.max()), 2) if len(d) else 0.0, floor_a=None if p95 is None else round(p95, 2),
                above_floor=None if p95 is None else int((d > (np.maximum(p95, own) if own is not None else p95)).sum()))


# ============================================================================================ the noise floor
def floor_of(F1: Frame, F2: Frame, meta: dict | None, frame: int, half: int, interfaces=None, res_a=None) -> dict:
    """The noise floor: the comparison of two fits of one frame, to its half map `half` (the job's) and to the other -
    the same start, settings and map weight, only the map's noise differs. interfaces: interfaces_of for both fits."""
    c = compare(F1, F2, meta, res_a, frames=(frame, frame))
    sp = c["_spread"]
    delta = {k: (round(float(np.percentile(v, FLOOR_PCT)), 3) if len(v) else None) for k, v in sp["delta"].items()}
    ca = sp["ca"]
    out = dict(frame=int(frame), half_fitted=int(half), other_half=3 - int(half), pct=FLOOR_PCT,
               delta_a=delta, n_pairs={k: int(len(v)) for k, v in sp["delta"].items()},
               ca_pair_a=round(float(np.percentile(sp["ca_pair"], FLOOR_PCT)), 3) if len(sp["ca_pair"]) else None,
               ca_a=round(float(np.percentile(ca, FLOOR_PCT)), 3) if len(ca) else None,
               ca_median_a=round(float(np.median(ca)), 3) if len(ca) else None,
               ca_max_a=round(float(ca.max()), 3) if len(ca) else None,
               ca_per_residue=np.round(ca, 3).tolist(),
               differing={k: int(c["counts"][k]["first"] + c["counts"][k]["second"] - 2 * c["counts"][k]["kept"])
                          for k in KINDS},
               listed={k: int(max(c["counts"][k]["first"], c["counts"][k]["second"])) for k in KINDS})
    if interfaces is not None:
        ifs = {}
        for g in ("bodies", "chains"):
            a = {x["pair"]: x for x in interfaces[0].get(g) or []}
            b = {x["pair"]: x for x in interfaces[1].get(g) or []}
            ifs[g] = [dict(pair=p, d_area=round(float((b.get(p) or {}).get("area", 0.0) - (a.get(p) or {}).get("area", 0.0)), 1),
                           d_hbonds=int((b.get(p) or {}).get("hbonds", 0) - (a.get(p) or {}).get("hbonds", 0)))
                      for p in dict.fromkeys(list(a) + list(b))]
        out["interfaces"] = ifs
    return out


def _floor_short(floor):
    if not floor:
        return None
    return {k: v for k, v in floor.items() if k not in ("ca_per_residue", "interfaces")}


# ============================================================================================ words
def caveats(res_a, counts, floor, notes: list) -> list:
    """What the result can and cannot say, in the order the page shows it."""
    out = []
    mo = {k: counts.get(k, {}).get("gained_model_only", 0) + counts.get(k, {}).get("lost_model_only", 0) for k in KINDS}
    if res_a is None:
        out.append("The frames' resolution is not known: side-chain changes are listed as model only.")
    elif res_a > SIDE_CHAIN_RES_A:
        out.append(f"The frames were fitted at {res_a:.1f} Å. A map at this resolution does not place side chains; the fit "
                   f"made no rotamer search, so side chains follow their backbone under the restraints. Side-chain changes "
                   f"({mo['hbond']} hydrogen bonds, {mo['salt_bridge']} salt bridges, {mo['contact']} contacts here) are "
                   f"properties of the fitted model, not observations: they are marked model only and hidden unless asked "
                   f"for.")
    else:
        out.append(f"The frames were fitted at {res_a:.1f} Å, where side chains can be placed; the fit made no rotamer "
                   f"search, so a side chain that changes rotamer between states is not followed.")
    if floor:
        d = floor.get("delta_a") or {}
        out.append(f"Noise floor: frame {floor['frame']} was fitted to both of its half maps from the same start. Between "
                   f"those two fits {FLOOR_PCT} % of the backbone pairs' distances differ by at most "
                   f"{_f(d.get('backbone'))} Å, of the side-chain pairs' by {_f(d.get('side_chain'))} Å, and C-alpha atoms "
                   f"by {_f(floor.get('ca_a'))} Å ({sum((floor.get('differing') or {}).values())} bonds or contacts listed in "
                   f"one fit only). A change not larger than the floor of its kind is marked within noise. The floor is "
                   f"measured in one frame; frames at another resolution may be noisier.")
    else:
        out.append(f"Not cross-validated, no noise floor: the frames are not reconstructions with half maps (a series or a "
                   f"path along the modes, or the job was made before the floor). Changes must cross their cutoff by "
                   f"{MARGIN_A:g} Å, and only changes carried by the backbone count as findings. Reconstructed frames "
                   f"(ModeMaps bins) give a noise floor.")
    out.extend(notes)
    return out


def _f(x):
    return "–" if x is None else f"{x:.2f}"


def notes_of(summary: dict) -> list:
    """The ModelMorph job's own caveats that bear on the changes: its warnings about the motion's reproducibility, jumps
    and poor fits, its cross-validation, truncation."""
    out = []
    for w in summary.get("warnings") or []:
        lw = w.lower()
        if "reproduce" in lw or "noise" in lw or "jumps" in lw or "worse than the others" in lw:
            out.append("The job warns: " + w[0].upper() + w[1:] + ("" if w.endswith(".") else "."))
    cv = summary.get("cross_validation") or {}
    if cv and not cv.get("tested"):
        why = str(cv.get("note") or "").removeprefix("not cross-validated: ").removeprefix("not cross-validated ").strip(" ()")
        out.append("The fit was not cross-validated against independent half maps" + (f" ({why})." if why else "."))
    tr = summary.get("truncation")
    if tr:
        out.append(f"The frames were written truncated to {str(tr.get('level', '')).upper()}: side-chain atoms beyond it "
                   "are absent, so their contacts are not counted.")
    return out


def short(ov: dict, c: dict | None) -> dict:
    """The job summary's `contacts` key: the first-vs-last counts, the floor, the top movers in a line each."""
    out = dict(version=VERSION, frames_kind=ov.get("frames_kind"), floor=bool(ov.get("floor")),
               seconds=ov.get("seconds"))
    if c:
        out.update(frames=c["frames"], side_chains_resolved=c["side_chains_resolved"])
        for k in KINDS:
            x = c["counts"].get(k, {})
            out[k] = {f: x.get(f, 0) for f in ("gained", "lost", "kept", "gained_findings", "lost_findings",
                                                "gained_backbone", "lost_backbone", "within_noise", "borderline")}
        out["top_movers"] = [f"{m['chain']}:{m['res']} {m['name']} {m['moved_a']:.1f} Å" for m in c["movers"]["top"][:5]]
    return out


# ============================================================================================ files
CSV_COLS = ("kind", "change", "status", "finding", "model_only", "support", "atoms", "chain1", "res1", "name1", "atom1",
            "chain2", "res2", "name2", "atom2", "d_a", "d_b", "d_change", "vs_floor", "ca_a", "ca_b", "ca_change",
            "interface", "body1", "body2", "inter_body", "hinge", "donor")


def _dump(d, path):
    tmp = f"{path}.tmp{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, separators=(",", ":"))
    pathmap.replace(tmp, path)


def write(c: dict, json_path: str, csv_path: str | None = None):
    """A comparison as JSON (changes capped at MAX_ROWS per kind and direction) and every change as CSV; atomic."""
    rows = c["changes"]
    if csv_path:
        tmp = f"{csv_path}.tmp{os.getpid()}.{threading.get_ident()}"
        a, b = c["frames"]
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([x.replace("_a", f"_f{a}").replace("_b", f"_f{b}") if x in ("d_a", "d_b", "ca_a", "ca_b") else x
                        for x in CSV_COLS])
            for r in rows:
                w.writerow(["" if r.get(k) is None else int(r[k]) if isinstance(r.get(k), bool) else r.get(k) for k in CSV_COLS])
        pathmap.replace(tmp, csv_path)
    keep, n = [], {}
    for r in rows:
        k = (r["kind"], r["change"])
        n[k] = n.get(k, 0) + 1
        if n[k] <= MAX_ROWS:
            keep.append(r)
    _dump({k: v for k, v in dict(c, changes=keep, truncated=any(v > MAX_ROWS for v in n.values())).items()
           if not k.startswith("_")}, json_path)


def meta_from_csv(path: str | None) -> dict:
    """Per residue "chain:number" -> {"body", "hinge"} from a ModelMorph job's displacement.csv."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            b = (r.get("domain") or "").strip()
            out[f"{r['chain']}:{r['residue']}"] = dict(body=int(b) if b.lstrip("-").isdigit() else None,
                                                     hinge=(r.get("hinge") or "0").strip() == "1")
    return out


def meta_from_analysis(res: dict, ana: dict) -> dict:
    """The same from a run's motion_analysis (bodies 1-based, hinge flags)."""
    lab = np.asarray(ana["labels"])
    return {f"{c}:{n}": dict(body=int(lab[i]) + 1 if lab[i] >= 0 else None, hinge=bool(ana["hinge"][i]))
            for i, (c, n) in enumerate(zip(res["chain"].tolist(), res["num"].tolist()))}


def end_pairs(F: int, anchor: int) -> list:
    """The comparisons a job writes (1-based): first vs last, and each end vs the anchor (the frame nearest the mean)."""
    out = [(1, F)]
    for p in ((1, anchor), (anchor, F)):
        if p[0] != p[1] and p not in out:
            out.append(p)
    return out


def overview(models: list, meta: dict, res_a, notes, anchor: int, frames_kind: str, floor: dict | None = None,
             dev=None, log=lambda *a: None, progress=None) -> tuple[dict, list]:
    """Every frame measured once: the per-frame interfaces (curves) and the Frames. Returns (overview, Frames).
    progress(done, total): called after each frame."""
    t0 = time.time()
    Fr, per = [], []
    big = int(sum(1 for e in np.asarray(models[0].element).astype(str) if e.strip().upper() not in ("H", "D")))
    for f, m in enumerate(models):
        Fr.append(Frame(m))
        if big <= ANALYZE_MAX_ATOMS:
            per.append(interfaces_of(m, meta, dev))
        if progress:
            progress(f + 1, len(models))
    if big > ANALYZE_MAX_ATOMS:
        log(f"[contacts] interface curves not computed: {big:,} heavy atoms (more than {ANALYZE_MAX_ATOMS:,})")
    sec = [x["seconds"] for x in per]
    ov = dict(version=VERSION, n_frames=len(models), anchor=int(anchor), frames_kind=frames_kind,
              frames_res_a=None if res_a is None else round(float(res_a), 2), criteria=criteria(floor), floor=floor,
              curves=curves(per) if per else {}, interface_seconds_per_frame=round(float(np.mean(sec)), 2) if sec else None,
              notes=list(notes), comparisons=[])
    ov["seconds"] = round(time.time() - t0, 2)
    return ov, Fr


def write_job(job, models: list, meta: dict, res_a, summary: dict, anchor: int, frames_kind: str, half=None, dev=None,
              log=lambda *a: None) -> dict:
    """A ModelMorph run's files: the overview (contacts.json) and the end comparisons (contacts_fAA_fBB.json / .csv).
    half: (model fitted to the anchor's half map, model fitted to its other half, half number) for the floor."""
    t0 = time.time()
    notes = notes_of(summary)
    floor = None
    if half is not None:
        F1, F2 = Frame(half[0]), Frame(half[1])
        ifs = None
        if F1.n <= ANALYZE_MAX_ATOMS:
            ifs = (interfaces_of(half[0], meta, dev), interfaces_of(half[1], meta, dev))
        floor = floor_of(F1, F2, meta, anchor, half[2], ifs, res_a)
        log(f"[contacts] noise floor (frame {anchor}, half fits): |Delta| {FLOOR_PCT}th percentile backbone "
            f"{_f(floor['delta_a'].get('backbone'))} A, side chain {_f(floor['delta_a'].get('side_chain'))} A, C-alpha "
            f"{_f(floor['ca_a'])} A")
    ov, Fr = overview(models, meta, res_a, notes, anchor, frames_kind, floor, dev, log)
    first = None
    for a, b in end_pairs(len(models), anchor):
        c = compare(Fr[a - 1], Fr[b - 1], meta, res_a, notes, (a, b), floor, ov["curves"], log)
        c["transition"] = transition(summary, a, b)
        write(c, job.out(f"contacts_f{a:02d}_f{b:02d}.json"), job.out(f"contacts_f{a:02d}_f{b:02d}.csv"))
        ov["comparisons"].append(dict(frames=[a, b], counts=c["counts"], transition=c["transition"]))
        first = first or c
    ov["seconds"] = round(time.time() - t0, 2)
    _dump(ov, job.out("contacts.json"))
    return dict(overview=ov, first=first)


def transition(summary: dict, a: int, b: int) -> str | None:
    """Frames a -> b (1-based) of a ModelMorph job on a StatePathway's states: 'state i (p %) -> state j (p %), dG ±
    err' (summary `states`: modelmorph.state_frames' rows); None for other frames."""
    st = summary.get("states") or []
    if not (1 <= a <= len(st) and 1 <= b <= len(st)):
        return None
    from .modelmorph import transition_label
    return transition_label(st[a - 1], st[b - 1])


# ============================================================================================ a finished job
_LOCKS: dict = {}
_LOCKS_LOCK = threading.Lock()


def _lock(key: str) -> threading.Lock:
    with _LOCKS_LOCK:
        return _LOCKS.setdefault(key, threading.Lock())


def frame_files(job) -> list:
    d = os.path.join(job.path, "frames")
    if not os.path.isdir(d):
        return []
    names = [f for f in os.listdir(d) if f.startswith("frame_") and f.endswith(".pdb") and f[6:-4].isdigit()]
    return [os.path.join(d, f) for f in sorted(names, key=lambda f: int(f[6:-4]))]    # (frame_100 after frame_99)


def _sig(paths) -> list:
    out = []
    for p in paths:
        try:
            s = os.stat(p)
            out.append([os.path.basename(p), s.st_size, s.st_mtime_ns])
        except OSError:
            out.append([os.path.basename(p), 0, 0])
    return out


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _job_context(project, job):
    from . import modelval as mv  # noqa: F401  (models are read lazily below)
    j = project.job(job)
    if j.type != "ModelMorph":
        raise ValueError(f"{j.name} is not a Model along a motion job")
    files = frame_files(j)
    if len(files) < 2:
        raise FileNotFoundError(f"{j.name} has no frames/frame_NN.pdb to compare")
    S = project.summary_of(j) or {}
    disp = j.find("displacement.csv")
    return j, files, S, meta_from_csv(disp), disp


def _cdir(j) -> str:
    return os.path.join(j.data_path, "contacts")


def _ov_key(files, disp) -> dict:
    return dict(version=VERSION, frames=_sig(files), displacement=_sig([disp]) if disp else None)


def _pair_key(files, disp, a: int, b: int, ov: dict) -> dict:
    return dict(version=VERSION, frames=_sig([files[a - 1], files[b - 1]]), displacement=_sig([disp]) if disp else None,
                floor=bool(ov.get("floor")))


def _steps_key(files, disp, ov: dict) -> dict:
    return dict(version=VERSION, frames=_sig(files), displacement=_sig([disp]) if disp else None, floor=bool(ov.get("floor")))


def _overview_ready(j, files, disp) -> dict | None:
    """The overview if it is in a file already (the job's own contacts.json, version 2, or data/NNN/contacts/
    overview.json made for these frames), else None. Reads only."""
    own = j.find("contacts.json")
    got = _read(own) if own else None
    if got and got.get("version") == VERSION and got.get("n_frames") == len(files):
        return dict(got, source="job")
    path = os.path.join(_cdir(j), "overview.json")
    got = _read(path) if os.path.exists(path) else None
    if got and got.get("key") == _ov_key(files, disp):
        return dict(got, source="request")
    return None


def _own_pair(j, ov: dict, a: int, b: int) -> dict | None:
    own = j.find(f"contacts_f{a:02d}_f{b:02d}.json")
    if own and ov.get("source") == "job":
        got = _read(own)
        if got and got.get("version") == VERSION and got.get("frames") == [a, b]:
            return got
    return None


def _is_ready(j, files, disp, what) -> bool:
    """Whether `what` ((a, b) or "steps") can be answered from files alone (nothing computed)."""
    ov = _overview_ready(j, files, disp)
    if ov is None:
        return False
    if what == "steps":
        got = _read(os.path.join(_cdir(j), "steps.json"))
        return bool(got and got.get("key") == _steps_key(files, disp, ov))
    a, b = what
    if _own_pair(j, ov, a, b):
        return True
    got = _read(os.path.join(_cdir(j), f"f{a:02d}_f{b:02d}.json"))
    return bool(got and got.get("key") == _pair_key(files, disp, a, b, ov))


def get_overview(project, job, log=lambda *a: None, progress=None) -> tuple[dict, list | None]:
    """The job's overview (its own contacts.json, version 2) or one made now from its frames and kept in
    data/NNN/contacts/overview.json. Returns (overview, Frames made now or None)."""
    from . import modelval as mv
    j, files, S, meta, disp = _job_context(project, job)
    got = _overview_ready(j, files, disp)
    if got:
        return got, None
    d = _cdir(j)
    path = os.path.join(d, "overview.json")
    key = _ov_key(files, disp)
    with _lock(path):
        got = _read(path) if os.path.exists(path) else None
        if got and got.get("key") == key:
            return dict(got, source="request"), None
        anchor = int(S.get("anchor_frame") or 1)
        ov, Fr = overview([mv.read_model(p) for p in files], meta, S.get("frames_res_a") or S.get("resolution_a"),
                          notes_of(S), anchor, S.get("kind") or "", None, "cpu", log, progress)
        ov["key"] = key
        os.makedirs(d, exist_ok=True)
        _dump(ov, path)
    return dict(ov, source="request"), Fr


def _frames_ab(a, b, F: int) -> tuple[int, int]:
    a = 1 if a in (None, "", 0) else int(a)
    b = F if b in (None, "", 0) else int(b)
    if not (1 <= a <= F and 1 <= b <= F) or a == b:
        raise ValueError(f"frames {a} and {b}: two different frames of 1 - {F}")
    return a, b


def cached(project, job, a: int | None = None, b: int | None = None, log=lambda *a: None, progress=None) -> dict:
    """The changes between frames a and b (1-based; default the first and the last) of a finished ModelMorph job, with
    its overview (curves, floor): the job's own files for its end comparisons, else computed now on the CPU from
    frames/frame_NN.pdb and kept in data/NNN/contacts/ (keyed by the frames' files and VERSION)."""
    from . import modelval as mv
    j, files, S, meta, disp = _job_context(project, job)
    F = len(files)
    a, b = _frames_ab(a, b, F)
    ov, Fr = get_overview(project, j, log, progress)
    ov_out = {k: v for k, v in ov.items() if k not in ("key",)}
    if ov_out.get("floor"):
        ov_out["floor"] = _floor_short(ov_out["floor"])
    got = _own_pair(j, ov, a, b)
    if got:
        csv_ = j.find(f"contacts_f{a:02d}_f{b:02d}.csv")
        return dict(got, source="job", n_frames=F, csv=project.rel(csv_) if csv_ else None, overview=ov_out,
                    transition=transition(S, a, b))
    d = _cdir(j)
    path = os.path.join(d, f"f{a:02d}_f{b:02d}.json")
    key = _pair_key(files, disp, a, b, ov)
    with _lock(path):
        got = _read(path) if os.path.exists(path) else None
        if not (got and got.get("key") == key):
            FA = Fr[a - 1] if Fr else Frame(mv.read_model(files[a - 1]))
            FB = Fr[b - 1] if Fr else Frame(mv.read_model(files[b - 1]))
            c = compare(FA, FB, meta, ov.get("frames_res_a"), ov.get("notes") or notes_of(S), (a, b), ov.get("floor"),
                        ov.get("curves"), log)
            c["key"] = key
            os.makedirs(d, exist_ok=True)
            write(c, path, os.path.join(d, f"f{a:02d}_f{b:02d}.csv"))
            got = _read(path)
    return dict(got, source="request", n_frames=F, csv=project.rel(path[:-5] + ".csv"), overview=ov_out,
                transition=transition(S, a, b))


def steps(project, job, log=lambda *a: None, progress=None) -> dict:
    """The per-step table on request: each frame against the next - changes above the floor (or margin), findings,
    within noise, the C-alpha rms step; kept in data/NNN/contacts/steps.json."""
    from . import modelval as mv
    j, files, S, meta, disp = _job_context(project, job)
    ov, Fr = get_overview(project, j, log, progress)
    d = _cdir(j)
    path = os.path.join(d, "steps.json")
    key = _steps_key(files, disp, ov)
    with _lock(path):
        got = _read(path) if os.path.exists(path) else None
        if got and got.get("key") == key:
            return got
        t0 = time.time()
        Fr = Fr or [Frame(mv.read_model(p)) for p in files]
        rows = []
        for f in range(len(Fr) - 1):
            c = compare(Fr[f], Fr[f + 1], meta, ov.get("frames_res_a"), (), (f + 1, f + 2), ov.get("floor"), ov.get("curves"))
            cn = c["counts"]
            ca = c["_spread"]["ca"]
            rows.append(dict(frames=[f + 1, f + 2], ca_rms_a=round(float(np.sqrt((ca ** 2).mean())), 3),
                             transition=transition(S, f + 1, f + 2),
                             **{k: dict(gained=cn[k]["gained"], lost=cn[k]["lost"],
                                        findings=cn[k]["gained_findings"] + cn[k]["lost_findings"],
                                        small=cn[k]["within_noise"] + cn[k]["borderline"]) for k in KINDS}))
        out = dict(version=VERSION, key=key, steps=rows, floor=bool(ov.get("floor")), seconds=round(time.time() - t0, 2))
        os.makedirs(d, exist_ok=True)
        _dump(out, path)
    return out


# ============================================ on request: in a process of its own (never in the dashboard's request threads)
EST_S_PER_ATOM_FRAME = 6.2e-4   # the overview, one CPU thread: an older job of 15,930 atoms and 10 frames took ~98 s
EST_S_PER_ATOM_PAIR = 1.0e-4    # a comparison from the frames' files (two Frames read and measured)
EST_START_S = 8.0               # the worker's imports


def estimate_s(j, files, what: str) -> float:
    """Seconds the worker will take for `what` ("A-B" or "steps"): atoms from the first frame's size (~81 bytes a line)."""
    try:
        atoms = os.path.getsize(files[0]) / 81.0
    except OSError:
        atoms = 0.0
    F = len(files)
    t = EST_START_S
    if _overview_ready(j, files, j.find("displacement.csv")) is None:
        t += EST_S_PER_ATOM_FRAME * atoms * F
    t += EST_S_PER_ATOM_PAIR * atoms * (F if what == "steps" else 2)
    return round(t, 1)


def _progress_path(j) -> str:
    return os.path.join(_cdir(j), "progress.json")


def progress_of(job) -> dict | None:
    """The job's on-request computation: {state running | done | failed, what, pid, started, estimate_s, done, total,
    error}; a running record whose process is gone reads as failed, and one far past its estimate (_overdue) as failed
    with overdue=True (start stops that process before it starts another)."""
    p = _read(_progress_path(job))
    if not p:
        return None
    if p.get("state") == "running" and not _alive(p.get("pid")):
        p.update(state="failed", error=p.get("error") or "the computation stopped")
    elif p.get("state") == "running" and _overdue(p):
        p.update(state="failed", overdue=True, error=f"the computation has run for {time.time() - float(p['started']):.0f} s, "
                                                    "far past its estimate: Try again stops it and starts it again")
    return p


STALL_FACTOR, STALL_MIN_S = 10.0, 600.0   # a running worker past max(10 x its estimate, 10 min) reads as failed (a hung
                                          # read of a frame on a network disk: alive, never done), so the page can retry


def _overdue(p: dict) -> bool:
    try:
        started = float(p.get("started"))
    except (TypeError, ValueError):
        return False
    return time.time() - started > max(STALL_FACTOR * float(p.get("estimate_s") or 0.0), STALL_MIN_S)


def _stop(pid):
    """Stop an overdue worker (its own session: start_new_session) before another starts."""
    import signal
    try:
        pid = int(pid)
        if hasattr(os, "killpg"):
            os.killpg(pid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except (OSError, TypeError, ValueError):
        pass


def _alive(pid) -> bool:
    from .project import is_process_alive
    try:
        return is_process_alive(int(pid))
    except (OSError, TypeError, ValueError):
        return False


@contextlib.contextmanager
def _job_flock(j):
    """The flock on data/NNN/contacts/start.lock (another dashboard process; skipped where there is no flock)."""
    fd = None
    try:
        from . import flocks as fcntl
        fd = os.open(os.path.join(_cdir(j), "start.lock"), os.O_CREAT | os.O_RDWR, 0o666)
        fcntl.flock(fd, fcntl.LOCK_EX)
    except OSError:
        pass
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)


def _write_progress(j, _flock: bool = True, **kw):
    """progress.json, atomically. The worker writes under the job's flock, so its records follow the launcher's (which
    start writes while holding it): the worker's state is never overwritten by its launcher."""
    p = _progress_path(j)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.tmp{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(kw, fh)
    with (_job_flock(j) if _flock else contextlib.nullcontext()):
        pathmap.replace(tmp, p)


_START = threading.Lock()


def start(project, job, what: str, estimate: float | None = None) -> dict:
    """Start the worker for `what` ("A-B" or "steps") unless one runs for this job (then its progress is returned:
    one computation per job at a time; the next request after it starts the next)."""
    j = project.job(job)
    os.makedirs(_cdir(j), exist_ok=True)
    with _START, _job_flock(j):
        p = progress_of(j)
        if p and p.get("state") == "running":
            return p
        if p and p.get("overdue"):              # (alive but far past its estimate: stopped, so one runs per job)
            _stop(p.get("pid"))
        env = dict(os.environ)
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = here + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env.setdefault("CELERIS_DEVICE", "cpu")
        with open(os.path.join(_cdir(j), "compute.log"), "ab") as log:
            from .oomguard import child_env    # (the kernel's first choice when memory runs out, not the dashboard)
            pr = subprocess.Popen([sys.executable, "-m", "celeris.morphcontacts", project.root, j.name, "--what", what],
                                  stdout=log, stderr=subprocess.STDOUT, env=child_env(env), start_new_session=True)
        _write_progress(j, False, state="running", what=what, pid=pr.pid, started=time.time(), estimate_s=estimate)
        if callable(getattr(pr, "wait", None)):  # (reaped when it ends: a zombie child reads as alive and blocks a retry)
            threading.Thread(target=pr.wait, daemon=True, name=f"morphcontacts-reap-{pr.pid}").start()
    return progress_of(j) or {}


def start_refusal() -> str | None:
    """Why the request's user may not start a computation (a CPU process writing under data/NNN/contacts/): in a project
    with users only a role that may edit starts one; every role reads what is computed. None: allowed (a project
    without users, or not a dashboard request)."""
    from . import access, users
    u = access.current_user()
    if u is None or users.can(u, "edit"):
        return None
    return (access.refusal_text(u, "edit", "compute these contacts")
            + "; they are shown here once a user who may edit has opened this page")


def _pending(project, j, files, what: str, retry: bool, **extra) -> dict:
    """The answer while `what` is not in a file: {state computing, estimate_s, elapsed_s, done, total} (started now or
    already running) or {state failed, error} (its last run failed; retry starts it again)."""
    p = progress_of(j)
    if p and p.get("what") == what and p.get("state") in ("failed", "done") and not retry:
        err = p.get("error") if p.get("state") == "failed" else "computed, but the result could not be read"
        return dict(state="failed", what=what, error=err, **extra)
    if not (p and p.get("state") == "running"):
        why = start_refusal()
        if why:
            return dict(state="failed", what=what, error=why, refused=True, **extra)
        p = start(project, j, what, estimate_s(j, files, what))
    now = time.time()
    return dict(state="computing" if p.get("state") == "running" else p.get("state") or "computing", what=what,
                running=p.get("what"), estimate_s=p.get("estimate_s"),
                elapsed_s=round(now - float(p.get("started") or now), 1), done=p.get("done"), total=p.get("total"),
                error=p.get("error"), **extra)


def request(project, job, a: int | None = None, b: int | None = None, retry: bool = False, gate=None) -> dict:
    """The page's request: `cached`'s answer when it is in files already, else the worker is started (or found
    running) and {state computing, ...} is returned at once. gate(): called before the worker is started (a request's
    right to write: webapp.guard_write_branch)."""
    j, files, S, meta, disp = _job_context(project, job)
    a, b = _frames_ab(a, b, len(files))
    if _is_ready(j, files, disp, (a, b)):
        return cached(project, j, a, b)
    if gate is not None:
        gate()
    return _pending(project, j, files, f"{a}-{b}", retry, frames=[a, b], n_frames=len(files))


def request_steps(project, job, retry: bool = False, gate=None) -> dict:
    """The per-step table if it is in a file already, else as `request`."""
    j, files, S, meta, disp = _job_context(project, job)
    if _is_ready(j, files, disp, "steps"):
        return steps(project, j)
    if gate is not None:
        gate()
    return _pending(project, j, files, "steps", retry, n_frames=len(files))


def _main(argv=None):
    import argparse
    from .project import Project
    ap = argparse.ArgumentParser(description="what changes along a Model along a motion job (its frames' contacts)")
    ap.add_argument("root")
    ap.add_argument("job")
    ap.add_argument("--what", default="", help="A-B: frames A and B (1-based; empty: the first and the last); steps: "
                                                "each frame against the next")
    a = ap.parse_args(argv)
    prj = Project(a.root)
    j = prj.job(a.job)
    p0 = progress_of(j) or {}
    base = dict(what=a.what, pid=os.getpid(), started=p0.get("started") or time.time(), estimate_s=p0.get("estimate_s"))
    last = [0.0]

    def prog(done, total):
        if time.time() - last[0] > 1.0 or done >= total:
            last[0] = time.time()
            _write_progress(j, state="running", done=int(done), total=int(total), **base)
    try:
        if a.what == "steps":
            steps(prj, j, print, prog)
        else:
            x, y = (a.what.split("-") + [""])[:2] if a.what else ("", "")
            cached(prj, j, int(x) if x else None, int(y) if y else None, print, prog)
        _write_progress(j, state="done", finished=time.time(), **base)
    except Exception as e:                       # noqa: BLE001 - reported to the page
        _write_progress(j, state="failed", error=f"{type(e).__name__}: {e}", **base)
        raise


if __name__ == "__main__":
    from celeris.oomguard import apply
    apply()
    _main()
