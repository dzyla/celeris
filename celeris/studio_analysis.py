# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's analysis tools on a scene's models (web/studioanalysis.js asks, studio_api serves; spec `analysis`):
hydrogen bonds and salt bridges, contacts and clashes between atom sets, solvent-accessible and buried surface area,
and molecular volume. Nothing here defines chemistry of its own:

- Hydrogen bonds and salt bridges: interfaces.py's rules (fastPISA's, which reproduce PISA): donor / acceptor heavy
  atoms <= 3.89 A, every covalent antecedent of either end at >= 90 deg, neither end coordinating a metal, donors and
  acceptors capped (closest first), explicit hydrogens pointing at the acceptor; salt bridges Arg / Lys / His vs Asp /
  Glu <= 4.0 A. Waters take part (their oxygen donates and accepts; interfaces leave waters out).
- Contacts and clashes: ChimeraX's definitions (Pettersen et al. 2021) - overlap = r1 + r2 - d - allowance, the
  allowance (0.4 A) subtracted for a donor-acceptor pair; clashes: overlap >= 0.6 A; contacts: overlap >= -0.4 A;
  pairs in one residue or four or fewer bonds apart left out (covalent bonds by distance, and a protein's backbone
  bonds by name, so a stretched peptide bond still counts). Radii: the united-atom radii
  the surfaces use (interfaces.surface_radius: NACCESS / Chothia, sp2 C 1.76, sp3 C 1.87, N 1.65, O 1.40, S 1.85 A),
  as the models carry no hydrogens.
- Surface areas: interfaces.surfaces (Shrake-Rupley, 480 points, probe 1.4 A, the same radii; the burial colouring in
  web/studiocolour.js is the same method with fewer points and van der Waals radii). The SASA of a selection is of its
  atoms alone (what is not selected neither covers nor counts); buried area of two selections = (SASA1 + SASA2 -
  SASA12) / 2, PISA's interface area (the Interfaces tab's number for two chains).
- Volume: on a grid (0.2 - 0.5 A): the van der Waals volume (the union of the atoms' spheres) and the solvent-excluded
  (molecular) volume - inside the surface a probe of 1.4 A rolled over the atoms leaves; a cavity the probe fits in is
  solvent.
Waters are left out of areas and volumes; hidden models are never sent (the page leaves their atoms out).

Atom sets come from the page as runs of trace atom indices ([[start, end], ...]): the trace is every model's heavy atoms
in file order, the models in the scene's order (studio.join_traces); the scene's atoms are rebuilt here the same way
(each model moved by its transform) and cached.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import threading
import time
from collections import OrderedDict

import numpy as np

KINDS = ("hbonds", "contacts", "clashes", "sasa", "buried", "volume")
PAIR_KINDS = ("hbonds", "contacts", "clashes")
AREA_KINDS = ("sasa", "buried", "volume")
CLASH_OVERLAP, CLASH_ALLOWANCE = 0.6, 0.4          # ChimeraX clashes' defaults
CONTACT_OVERLAP, CONTACT_ALLOWANCE = -0.4, 0.4     # ChimeraX contacts' (1.11 subtracts the 0.4 A allowance from
                                                   # donor-acceptor pairs here too: its pairs on PDB 1BRS)
BOND_SEPARATION = 4                                # pairs this many bonds apart or fewer are no contact (ChimeraX's default)
MAX_PAIRS = 20_000                                 # pairs returned (counts cover all)
MAX_ENTRIES = 64
MAX_VOXELS = 16_000_000
ID = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,15}$")
HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
# the analysis' own keys per kind (besides id, kind, a, b, color, visible)
LABEL_KEYS = {"label_style", "label_atoms"}        # (the residue labels' form and the bonded atoms' names: interface labels')
OWN = {"hbonds": {"salt", "waters", "lengths", "labels", "reveal"} | LABEL_KEYS,
       "contacts": {"overlap", "allowance", "waters", "lengths", "labels", "reveal"} | LABEL_KEYS,
       "clashes": {"overlap", "allowance", "waters", "lengths", "labels", "reveal"} | LABEL_KEYS,
       "sasa": {"probe", "points", "sum"}, "buried": {"probe", "points"}, "volume": {"probe", "spacing"}}
BOOLS = {"visible", "salt", "waters", "lengths", "labels", "reveal", "label_atoms"}
NUMS = {"overlap": (-3.0, 3.0), "allowance": (0.0, 2.0), "probe": (0.0, 3.0), "points": (12, 2000), "spacing": (0.1, 2.0)}


# ---------------------------------------------------------------------------------------------- the spec's recipes
def check_analysis(v, n_objects: int, errs: list) -> list:
    """viewspec: the scene's `analysis` list checked - [{id, kind (KINDS), a (a selection's text; '' = every atom), b
    (another selection, 'rest' = everything not in a, absent / null = within a; buried: required), color, visible, and
    per kind: hbonds salt (salt bridges too, default true); contacts / clashes overlap, allowance; these three: waters
    (default true; false: waters left out), lengths, labels, reveal (the residues' atoms drawn, default true); sasa probe, points, sum (the part of a whose area is
    reported); buried probe, points; volume probe, spacing}]."""
    if v in (None, []):
        return []
    if not isinstance(v, list):
        errs.append(f"analysis: a list expected, got {v!r}")
        return []
    if len(v) > MAX_ENTRIES:
        errs.append(f"analysis: at most {MAX_ENTRIES}, got {len(v)}")
        return []
    out, seen = [], set()
    for i, e in enumerate(v):
        where = f"analysis[{i}]"
        if not isinstance(e, dict):
            errs.append(f"{where}: an object expected, got {e!r}")
            continue
        k = e.get("kind")
        if k not in KINDS:
            errs.append(f"{where}.kind: one of {', '.join(KINDS)}, got {k!r}")
            continue
        extra = set(e) - {"id", "kind", "a", "b", "color", "visible"} - OWN[k]
        if extra:
            errs.append(f"{where}: {', '.join(sorted(extra))} not known for {k}")
            continue
        nm = e.get("id")
        if not isinstance(nm, str) or not ID.match(nm):
            errs.append(f"{where}.id: a letter, then letters, digits or _ (at most 16), got {nm!r}")
            continue
        if nm in seen:
            errs.append(f"{where}.id: {nm} is used twice")
            continue
        o = dict(id=nm, kind=k)
        bad = False
        for s in ("a", "b", "sum"):
            if s in e and e[s] is not None:
                if not isinstance(e[s], str) or len(e[s]) > 2000:
                    errs.append(f"{where}.{s}: a selection's text expected, got {e[s]!r}")
                    bad = True
                else:
                    o[s] = e[s].strip()
        if bad:
            continue
        o.setdefault("a", "")
        if k == "buried" and not o.get("b"):
            errs.append(f"{where}: buried area needs two selections (a and b)")
            continue
        if k in ("sasa", "volume") and o.get("b"):
            errs.append(f"{where}: {k} takes one selection (a)")
            continue
        if e.get("label_style") is not None:
            from .viewspec import IFACE_LABEL_FORMATS
            if e["label_style"] not in IFACE_LABEL_FORMATS:
                errs.append(f"{where}.label_style: one of {', '.join(IFACE_LABEL_FORMATS)}, got {e['label_style']!r}")
                continue
            o["label_style"] = e["label_style"]
        if e.get("color") is not None:
            if not HEX.match(str(e["color"])):
                errs.append(f"{where}.color: {e['color']!r} is not '#rrggbb'")
                continue
            o["color"] = str(e["color"]).lower()
        for b in BOOLS & set(e):
            if not isinstance(e[b], bool):
                errs.append(f"{where}.{b}: true or false, got {e[b]!r}")
                bad = True
            elif not (b in ("visible", "salt", "waters", "reveal") and e[b]):
                o[b] = e[b]                     # (the defaults - visible, salt, waters, reveal true - dropped)
        for n, (lo, hi) in NUMS.items():
            if n in e and e[n] is not None:
                x = e[n]
                if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not lo <= x <= hi:
                    errs.append(f"{where}.{n}: a number in {lo} .. {hi}, got {x!r}")
                    bad = True
                else:
                    o[n] = int(x) if n == "points" else float(x)
        if bad:
            continue
        seen.add(nm)
        out.append(o)
    return out


# ---------------------------------------------------------------------------------------------- the scene's atoms
class SceneAtoms:
    """Every model of a scene (moved by its transform), heavy atoms in the trace's order joined into one model with
    interfaces.Atoms over it; per atom its trace index, object and trace residue; covalent bonds per model."""

    def __init__(self, models: list):
        from dataclasses import replace
        from . import interfaces as ifc
        from . import modelgeom
        from . import modelval as mv
        parts, bonds, ranges = [], [], []
        res_lab, res_chain, res_obj, res_name = [], [], [], []
        a0 = r0 = 0
        for k, m in models:
            keep = ~np.isin(np.asarray(m.element).astype(str), ("H", "D"))
            sub = mv.subset(m, keep)
            rr = modelgeom.residues(sub)
            sub = replace(sub, chain=np.char.add(sub.chain.astype(str), f"\x1f{k}"), ss=None, links=None)
            parts.append((sub, rr["atom_res"] + r0, np.full(len(sub), k)))
            b = modelgeom.bonds_by_distance(sub) if len(sub) > 1 else np.zeros((0, 2), int)
            bonds.append(np.asarray(b, int).reshape(-1, 2) + a0)
            bonds.append(_backbone_bonds(sub, rr) + a0)
            for c, n, nm in zip(rr["chain"], rr["num"], rr["name"]):
                res_lab.append(f"#{k + 1}/{c}:{n}")
                res_chain.append(f"#{k + 1}/{c}")
                res_name.append(str(nm))
                res_obj.append(k)
            ranges.append(dict(object=k, atom0=a0, n_atoms=len(sub), res0=r0, n_res=len(rr["key"])))
            a0 += len(sub)
            r0 += len(rr["key"])
        self.ranges = ranges
        self.n = a0
        self.res_label, self.res_chain, self.res_name = res_lab, res_chain, res_name
        self.res_obj = np.asarray(res_obj, int)
        if not parts:
            raise ValueError("the scene has no model")
        fields = mv.atom_fields(parts[0][0])
        cat = {f: np.concatenate([getattr(p[0], f) for p in parts]) for f in fields}
        self.model = replace(parts[0][0], **cat)
        self.res = np.concatenate([p[1] for p in parts])          # trace residue per trace atom
        self.obj = np.concatenate([p[2] for p in parts])
        self.A = ifc.Atoms(self.model, ligands="separate")
        A = self.A
        self.inv = np.full(self.n, -1, int)                        # trace atom -> Atoms index (-1: a dropped altloc)
        self.inv[A.src] = np.arange(A.n)
        self.res_A = self.res[A.src]                               # trace residue per Atoms atom
        roles = [ifc.hb_roles(r, a, e) for r, a, e in zip(A.res, A.name, A.el)]
        self.donor = np.array(["donor" in x for x in roles], bool)
        self.acceptor = np.array(["acceptor" in x for x in roles], bool)
        self._bonds = np.concatenate(bonds) if bonds else np.zeros((0, 2), int)
        self._near = None
        self.lock = threading.Lock()

    def near_bonds(self):
        """Atom pairs (Atoms indices) at most BOND_SEPARATION bonds apart: a sparse boolean matrix."""
        if self._near is None:
            from scipy import sparse
            n = self.A.n
            b = self.inv[self._bonds] if len(self._bonds) else np.zeros((0, 2), int)
            b = b[(b >= 0).all(1)]
            adj = sparse.csr_matrix((np.ones(2 * len(b), np.int8), (np.r_[b[:, 0], b[:, 1]], np.r_[b[:, 1], b[:, 0]])),
                                    shape=(n, n))
            adj.data[:] = 1
            reach, step = adj.copy(), adj.copy()
            for _ in range(BOND_SEPARATION - 1):                  # (1 .. 4 bonds apart)
                step = (step @ adj).astype(bool).astype(np.int8)
                reach = (reach + step).astype(bool).astype(np.int8)
            self._near = reach.tocsr()
        return self._near

    def mask(self, runs, what: str) -> np.ndarray:
        """Runs [[start, end], ...] of trace atoms -> a boolean mask over the Atoms."""
        m = np.zeros(self.n, bool)
        if not isinstance(runs, list):
            raise ValueError(f"{what}: atom runs [[start, end], ...] expected")
        for x in runs:
            if not isinstance(x, (list, tuple)) or len(x) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) for v in x):
                raise ValueError(f"{what}: atom runs [[start, end], ...] expected, got {x!r}")
            s, e = x
            if not 0 <= s <= e <= self.n:
                raise ValueError(f"{what}: atoms {s} .. {e} outside the scene's {self.n:,}")
            m[s:e] = True
        return m[self.A.src]


def _backbone_bonds(m, rr) -> np.ndarray:
    """A protein's backbone bonds by atom name (N-CA, CA-C, C-O, CA-CB in a residue; C-N to the next residue of the
    chain within 4 A when its number follows on - a gap in the numbering is a chain break, bonded only within 2 A):
    bonds_by_distance misses them where a model's geometry is stretched."""
    nm = m.name.astype(str)
    out = []
    prev_c, prev_chain, prev_num = None, None, None
    for s, e, k, c, num in zip(rr["start"], rr["end"], rr["kind"], rr["chain"], rr["num"]):
        if k != "protein":
            prev_c = None
            continue
        at = {nm[i].strip(): i for i in range(s, e)}
        for a, b in (("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB")):
            if a in at and b in at:
                out.append((at[a], at[b]))
        if prev_c is not None and prev_chain == c and "N" in at:
            d = np.linalg.norm(m.xyz[prev_c] - m.xyz[at["N"]])
            n0, n1 = re.match(r"\s*-?\d+", str(prev_num)), re.match(r"\s*-?\d+", str(num))
            follows = not (n0 and n1) or int(n1.group()) - int(n0.group()) in (0, 1)     # (0: an insertion code)
            if d < (4.0 if follows else 2.0):
                out.append((prev_c, at["N"]))
        prev_c, prev_chain, prev_num = at.get("C"), c, num
    return np.asarray(out, int).reshape(-1, 2)


_scenes: OrderedDict = OrderedDict()
_results: OrderedDict = OrderedDict()
_lock = threading.Lock()


def _stamp(p):
    import os
    st = os.stat(p)
    return (p, st.st_mtime_ns, st.st_size)


def scene_atoms(prj, spec) -> tuple:
    """(SceneAtoms, its key) of a scene's models (the objects' sources and transforms; cached, 3 kept)."""
    from . import studio, studio_align
    objs = (spec or {}).get("objects") if isinstance(spec, dict) else None
    if not isinstance(objs, list) or not objs:
        raise ValueError("a scene with objects is needed")
    from . import viewspec
    sp = viewspec.normalize({"objects": objs}, strict=False)
    from . import studio_symmetry as ssym
    paths = []
    for i, o in enumerate(sp["objects"]):
        if o["type"] == "model":
            p, _ = studio.model_path(prj, o["source"])
            k = studio.state_of(o, studio.n_states(p))
            if k == "all" and (o.get("assembly") or o.get("symmetry") or o.get("mates")):
                k = 1                                   # (resolve's rule: copies are drawn of one state)
            paths.append((i, p, o.get("transform"), k, ssym.expansion_of(o)))
    if not paths:
        raise ValueError("the scene has no model")
    key = json.dumps([(i, _stamp(p), T, k, how) for i, p, T, k, how in paths], default=str)
    with _lock:
        if key in _scenes:
            _scenes.move_to_end(key)
            return _scenes[key], key
    at = lambda p, k: studio.all_states(p)[0] if k == "all" else studio.model_at(p, k)    # noqa: E731 (the shown state)

    def drawn(i, p, T, k, how):
        # (a model drawn with copies - assembly, symmetry, mates: the page's trace holds them all, so the analysis does)
        if not how:
            return at(p, k)
        centre = None
        if "symmetry" in how:
            c = how["symmetry"].get("center", "map")
            if isinstance(c, (list, tuple)):
                centre = [float(v) for v in c]
            else:
                mp = next((o for o in sp["objects"] if o["type"] == "map"), None)
                if mp is None:
                    raise ValueError("symmetry: center map needs a map in the scene")
                centre = ssym.map_centre(studio._in(prj, studio.map_entry(prj, mp["source"])["path"]))
        from .studio_align import as_matrix, is_identity
        x = ssym.expanded(os.path.join(prj.root, studio.CACHE), p, studio.read_model(p), how, centre,
                          select=str((how.get("mates") or {}).get("select") or ""), frame=None if is_identity(T) else as_matrix(T))
        return x["model"]
    S = SceneAtoms([(i, studio_align.moved(drawn(i, p, T, k, how), T)) for i, p, T, k, how in paths])
    with _lock:
        _scenes[key] = S
        while len(_scenes) > 3:
            _scenes.popitem(last=False)
    return S, key


# ---------------------------------------------------------------------------------------------- pairs
def _pairs(A, ia, ib, reach: float, within: bool):
    """Atom pairs (Atoms indices) within reach between ia and ib (within: inside ia, each pair once), the same atom
    and pairs in one residue left out; sorted by distance."""
    from scipy.spatial import cKDTree
    if not len(ia) or not len(ib):
        z = np.zeros(0, int)
        return z, z, np.zeros(0)
    ta = cKDTree(A.xyz[ia])
    tb = ta if within else cKDTree(A.xyz[ib])
    d = ta.sparse_distance_matrix(tb, reach, output_type="ndarray")
    I, J, D = ia[d["i"]], ib[d["j"]], d["v"]
    ok = (I != J) & (A.res_of[I] != A.res_of[J])
    if within:
        ok &= I < J
    I, J, D = I[ok], J[ok], D[ok]
    if not within and len(I):                       # (sets that share atoms: a pair met both ways counted once)
        lo, hi = np.minimum(I, J), np.maximum(I, J)
        _, first = np.unique(lo * (A.n + 1) + hi, return_index=True)
        I, J, D = I[first], J[first], D[first]
    o = np.argsort(D, kind="stable")
    return I[o], J[o], D[o]


def hbonds(S: SceneAtoms, ma: np.ndarray, mb: np.ndarray | None, salt: bool = True, disulfides: bool = False,
           limit: int | None = MAX_PAIRS) -> dict:
    """Hydrogen bonds (and salt bridges; disulfides on request - the bonds an interface lists) within ma (mb None) or
    between ma and mb, by interfaces.py's rules."""
    from . import interfaces as ifc
    A = S.A
    ia = np.flatnonzero(ma)
    ib = ia if mb is None else np.flatnonzero(mb)
    I, J, D = _pairs(A, ia, ib, max(ifc.HBOND_MAX_A, ifc.SALT_MAX_A), mb is None)
    donors: dict = {}
    fl = ifc._Bonds(A).flags(I.tolist(), J.tolist(), D.tolist(), donors)
    rows = []
    for p, f in enumerate(fl):
        if "hbond" in f:
            dn = donors[p]
            ac = int(J[p]) if dn == I[p] else int(I[p])
            rows.append(("hbond", int(dn), ac, float(D[p])))
        if salt and "salt_bridge" in f:
            rows.append(("salt_bridge", int(I[p]), int(J[p]), float(D[p])))
        if disulfides and "disulfide" in f:
            rows.append(("disulfide", int(I[p]), int(J[p]), float(D[p])))
    return _pair_result(S, rows, dict(n_hbonds=sum(r[0] == "hbond" for r in rows),
                                      n_salt_bridges=sum(r[0] == "salt_bridge" for r in rows),
                                      n_disulfides=sum(r[0] == "disulfide" for r in rows)), limit)


def contacts(S: SceneAtoms, ma: np.ndarray, mb: np.ndarray | None, clash: bool, overlap: float | None = None,
             allowance: float | None = None, limit: int | None = MAX_PAIRS) -> dict:
    """Contacts (overlap >= -0.4 A) or clashes (overlap >= 0.6 A), donor-acceptor pairs 0.4 A allowed, ChimeraX's
    definitions on the surfaces' united-atom radii; pairs in one residue or four or fewer bonds apart left out."""
    A = S.A
    cut = (CLASH_OVERLAP if clash else CONTACT_OVERLAP) if overlap is None else float(overlap)
    allow = (CLASH_ALLOWANCE if clash else CONTACT_ALLOWANCE) if allowance is None else float(allowance)
    ia = np.flatnonzero(ma)
    ib = ia if mb is None else np.flatnonzero(mb)
    R = A.radius
    reach = 2 * float(R[np.r_[ia, ib]].max() if len(ia) and len(ib) else 0) - cut
    I, J, D = _pairs(A, ia, ib, max(reach, 0.0), mb is None)
    hb = (S.donor[I] & S.acceptor[J]) | (S.donor[J] & S.acceptor[I])
    ov = R[I] + R[J] - D - np.where(hb, allow, 0.0)
    ok = ov >= cut - 1e-9
    I, J, D, ov = I[ok], J[ok], D[ok], ov[ok]
    if len(I):
        near = np.asarray(S.near_bonds()[I, J]).ravel() > 0
        I, J, D, ov = I[~near], J[~near], D[~near], ov[~near]
    o = np.argsort(-ov, kind="stable")
    rows = [("clash" if clash else "contact", int(I[k]), int(J[k]), float(D[k]), float(ov[k])) for k in o]
    return _pair_result(S, rows, dict(overlap=cut, allowance=allow, **({"n_clashes": len(rows)} if clash else {"n_contacts": len(rows)})),
                        limit)


def _pair_result(S, rows, counts, limit: int | None = MAX_PAIRS) -> dict:
    """Rows (kind, Atoms i, Atoms j, d[, overlap]) -> the page's form: trace atoms, distances, residues touched (limit:
    pairs returned, None every one: ModelMorph's comparison of frames)."""
    A = S.A
    out = []
    for r in (rows if limit is None else rows[:limit]):
        e = dict(kind=r[0], a1=int(A.src[r[1]]), a2=int(A.src[r[2]]), d=round(r[3], 3))
        if len(r) > 4:
            e["overlap"] = round(r[4], 3)
        out.append(e)
    res = sorted({int(S.res_A[r[k]]) for r in rows for k in (1, 2)})
    return dict(counts, n=len(rows), pairs=out, truncated=limit is not None and len(rows) > limit, residues=len(res))


# ---------------------------------------------------------------------------------------------- areas and volume
def _surfaces(S: SceneAtoms, mols: np.ndarray, probe: float, points: int) -> dict:
    from . import interfaces as ifc
    B = copy.copy(S.A)                               # (the cached atoms' molecules left as they are)
    B.mol = mols
    return ifc.surfaces(B, probe, int(points), dev="cpu")


def _per(S, ids, values, nd=2) -> tuple:
    """Per trace residue and per chain sums of per-atom values (Atoms indices ids)."""
    r = S.res_A[ids]
    tot = np.bincount(r, weights=values, minlength=len(S.res_label))
    keep = np.flatnonzero(tot > 0.005)
    per_res = [[int(k), round(float(tot[k]), nd)] for k in keep]
    ch = OrderedDict()
    for k in keep:
        ch[S.res_chain[k]] = ch.get(S.res_chain[k], 0.0) + float(tot[k])
    return per_res, [[c, round(v, nd)] for c, v in ch.items()]


def sasa(S: SceneAtoms, ma: np.ndarray, msum: np.ndarray | None = None, probe: float = 1.4, points: int = 480) -> dict:
    """The solvent-accessible surface area of ma's atoms alone (waters out); msum: the part of it reported."""
    A = S.A
    sel = ma & ~A.water
    if not sel.any():
        raise ValueError("no atoms (waters are left out of areas)")
    s = _surfaces(S, np.where(sel, 0, -1), probe, points)
    area = s["asa_alone"]
    rep = sel if msum is None else sel & msum
    if not rep.any():
        raise ValueError("sum: none of its atoms is in the selection measured")
    ids = np.flatnonzero(rep)
    per_res, per_chain = _per(S, ids, area[ids])
    tot = float(area[ids].sum())
    apolar = float(area[ids][A.apolar[ids]].sum())
    return dict(area=round(tot, 2), apolar=round(apolar, 2), polar=round(tot - apolar, 2), atoms=int(sel.sum()),
                reported_atoms=len(ids), probe=probe, points=int(points), per_residue=per_res, per_chain=per_chain,
                text=f"{tot:,.1f} Å² ({apolar:,.0f} apolar, {tot - apolar:,.0f} polar)")


def buried(S: SceneAtoms, m1: np.ndarray, m2: np.ndarray, probe: float = 1.4, points: int = 480) -> dict:
    """Buried surface area between two selections: (SASA1 + SASA2 - SASA12) / 2 (PISA's interface area), each side's
    buried area and per residue."""
    A = S.A
    s1, s2 = m1 & ~A.water, m2 & ~A.water
    if (s1 & s2).any():
        raise ValueError(f"the two selections share {int((s1 & s2).sum()):,} atoms: buried area is between two parts")
    if not s1.any() or not s2.any():
        raise ValueError("buried area: both selections need atoms (waters are left out)")
    s = _surfaces(S, np.where(s1, 0, np.where(s2, 1, -1)), probe, points)
    b = s["asa_alone"] - s["asa_all"]
    a1, a2 = float(s["asa_alone"][s1].sum()), float(s["asa_alone"][s2].sum())
    a12 = float(s["asa_all"][s1 | s2].sum())
    b1, b2 = float(b[s1].sum()), float(b[s2].sum())
    ids = np.flatnonzero(s1 | s2)
    per_res, per_chain = _per(S, ids, b[ids])
    area = (b1 + b2) / 2
    return dict(area=round(area, 2), buried_a=round(b1, 2), buried_b=round(b2, 2), sasa_a=round(a1, 2),
                sasa_b=round(a2, 2), sasa_ab=round(a12, 2), probe=probe, points=int(points), per_residue=per_res,
                per_chain=per_chain, text=f"{area:,.1f} Å² (buried {b1:,.0f} + {b2:,.0f} Å², halved)")


def volume(S: SceneAtoms, ma: np.ndarray, probe: float = 1.4, spacing: float | None = None) -> dict:
    """Van der Waals and solvent-excluded volume (A^3) of ma's atoms (waters out) on a grid: the union of the
    atoms' spheres, and what a probe of `probe` A rolled over them leaves inside (scipy's exact distance transform of
    the probe-accessible region)."""
    from scipy import ndimage
    A = S.A
    sel = ma & ~A.water
    ids = np.flatnonzero(sel)
    if not len(ids):
        raise ValueError("no atoms (waters are left out of volumes)")
    X, R = A.xyz[ids], A.radius[ids]
    pad = float(R.max()) + probe + 1.0
    lo, hi = X.min(0) - pad, X.max(0) + pad
    sp = float(spacing) if spacing else 0.2
    while np.prod(np.ceil((hi - lo) / sp) + 1) > MAX_VOXELS:
        sp *= 1.15
    shape = tuple(int(v) for v in np.ceil((hi - lo) / sp) + 1)
    if np.prod(shape) > MAX_VOXELS:
        raise ValueError(f"spacing {sp:.2f} Å: {int(np.prod(shape)):,} voxels, more than {MAX_VOXELS:,} (a coarser spacing)")
    vdw = np.zeros(shape, bool)
    sas = np.zeros(shape, bool)
    g = [lo[k] + sp * np.arange(shape[k]) for k in range(3)]
    for x, r in zip(X, R):
        for grid, rad in ((vdw, r), (sas, r + probe)):
            i0 = np.maximum(np.floor((x - rad - lo) / sp).astype(int), 0)
            i1 = np.minimum(np.ceil((x + rad - lo) / sp).astype(int) + 1, shape)
            dx = (g[0][i0[0]:i1[0]] - x[0]) ** 2
            dy = (g[1][i0[1]:i1[1]] - x[1]) ** 2
            dz = (g[2][i0[2]:i1[2]] - x[2]) ** 2
            inside = dx[:, None, None] + dy[None, :, None] + dz[None, None, :] <= rad * rad
            grid[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] |= inside
    v_vdw = float(vdw.sum()) * sp ** 3
    if probe > 0:
        # a voxel is in the solvent-excluded region when no probe centre (a point outside every r + probe sphere)
        # lies within probe of it. Measured to the nearest accessible voxel centre the distance is too long by half a
        # voxel on average (the accessible region's boundary lies between that centre and the last voxel inside)
        dist = ndimage.distance_transform_edt(sas, sampling=sp)
        ses = vdw | (dist >= probe + 0.5 * sp)
        del dist
    else:
        ses = vdw
    v_ses = float(ses.sum()) * sp ** 3
    return dict(vdw=round(v_vdw, 1), ses=round(v_ses, 1), atoms=len(ids), probe=probe, spacing=round(sp, 3),
                grid=list(shape), text=f"{v_ses:,.0f} Å³ solvent-excluded, {v_vdw:,.0f} Å³ van der Waals")


# ---------------------------------------------------------------------------------------------- one request
def run(prj, body: dict) -> dict:
    """POST /api/project/studio/analysis: {spec (the scene: its objects), n_atoms (the page's trace), kind, a, b (atom
    runs), rest (b = everything not in a, within scope: the shown models' atoms), sum (runs), options {salt, overlap, allowance, probe, points, spacing}} ->
    the result (cached by the scene's files, the sets and the options)."""
    if not isinstance(body, dict):
        raise ValueError("a request object expected")
    kind = body.get("kind")
    if kind not in KINDS:
        raise ValueError(f"kind: one of {', '.join(KINDS)}, got {kind!r}")
    S, skey = scene_atoms(prj, body.get("spec"))
    n_page = body.get("n_atoms")
    if n_page is not None and n_page != S.n:
        raise ValueError(f"the page's trace has {n_page:,} atoms, the scene's models {S.n:,}: draw the scene again")
    opts = body.get("options") or {}
    if not isinstance(opts, dict):
        raise ValueError("options: an object expected")
    key = hashlib.sha1(json.dumps([skey, kind, body.get("a"), body.get("b"), body.get("rest"), body.get("scope"),
                                   body.get("sum"), opts],     # (scope: the rest's atoms - the models shown)
                                  sort_keys=True, default=str).encode()).hexdigest()
    with _lock:
        if key in _results:
            _results.move_to_end(key)
            return _results[key]
    t0 = time.perf_counter()
    ma = S.mask(body.get("a") or [], "a")
    if not ma.any():
        raise ValueError("the selection has no atoms (hidden models are left out)")
    mb = None
    if body.get("rest"):                              # (everything else of the models shown: scope, else all)
        mb = ~ma & (S.mask(body["scope"], "scope") if body.get("scope") is not None else True)
        if not mb.any():
            raise ValueError("nothing else: the selection holds every atom shown")
    elif body.get("b") is not None:
        mb = S.mask(body["b"], "b")
        if not mb.any():
            raise ValueError("the second selection has no atoms (hidden models are left out)")
    if kind in PAIR_KINDS and opts.get("waters") is False:          # (waters left out of both sides)
        ma = ma & ~S.A.water
        if mb is not None:
            mb = mb & ~S.A.water
        if not ma.any():
            raise ValueError("the selection has no atoms but waters")
    def num(k, d, lo, hi):
        if opts.get(k) is None:
            return d
        x = float(opts[k])
        if not math.isfinite(x):
            raise ValueError(f"{k}: a number, got {opts[k]!r}")
        return min(hi, max(lo, x))
    with S.lock:
        if kind == "hbonds":
            out = hbonds(S, ma, mb, salt=opts.get("salt", True) is not False, disulfides=opts.get("disulfides") is True)
        elif kind in ("contacts", "clashes"):
            out = contacts(S, ma, mb, kind == "clashes", opts.get("overlap"), opts.get("allowance"))
        elif kind == "sasa":
            ms = S.mask(body["sum"], "sum") if body.get("sum") is not None else None
            out = sasa(S, ma, ms, num("probe", 1.4, 0, 3), int(num("points", 480, 12, 2000)))
        elif kind == "buried":
            if mb is None:
                raise ValueError("buried area: two selections")
            out = buried(S, ma, mb, num("probe", 1.4, 0, 3), int(num("points", 480, 12, 2000)))
        else:
            out = volume(S, ma, num("probe", 1.4, 0, 3), num("spacing", None, 0.1, 2.0) if opts.get("spacing") is not None else None)
    out = dict(out, kind=kind, seconds=round(time.perf_counter() - t0, 2))
    with _lock:
        _results[key] = out
        while len(_results) > 32:
            _results.popitem(last=False)
    return out


def add_routes(r, task, bad, gz) -> None:
    """studio_api.router's analysis route (read-only: nothing is written into the project)."""
    from fastapi import Body

    @r.post("/api/project/studio/analysis")
    async def studio_analysis(body: dict = Body(...)):
        """Hydrogen bonds, contacts, clashes, surface areas or volume of atom sets of a scene (see studio_analysis.run)."""
        what = {"hbonds": "finding hydrogen bonds", "contacts": "finding contacts", "clashes": "finding clashes",
                "sasa": "measuring the surface area", "buried": "measuring the buried area",
                "volume": "measuring the volume"}.get(body.get("kind"), "analysing")
        return await task("analysis", body, what, bad(lambda prj: gz(run(prj, body))))
