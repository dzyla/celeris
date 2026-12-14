# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Nucleic acids in Exemplar: a nucleotide added at a chain end, and a single strand or a
duplex of a sequence placed into density.

    d = add_nucleotide(eng, r, "G")             # after the 3' end (side +1) or before the 5' end (-1) of residue r's chain
    d = place_na(eng, point, "GGAUCC", kind="rna", duplex=True)   # an ideal A-RNA (B-DNA) helix into the blob at point

Geometry: restraint_data/na_templates.json - per helix form the average of the middle steps and base pairs of two
deposited structures (B-DNA: PDB 1BNA, Drew et al. 1981; A-RNA: PDB 1RNA, Dock-Bregeon et al. 1989), in the frame of a
nucleotide's sugar (C1', C2', C3', C4', O4', O3', C5'): the next nucleotide's backbone and its base frame (the
glycosidic N and two ring atoms: N9 / C4 / C8 of a purine, N1 / C2 / C6 of a pyrimidine), and the paired nucleotide's
in the frame of the base (C1' + those three). A nucleotide of any type is built as the template's backbone with the
library's ideal base (modelbuild.ideal) superposed on the base frame; fitted by small rigid moves and turns about its
glycosidic bond with its O3' - P link held (1.6 A), then refined with the library's restraints (its links by name).
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import modelbuild as mb

PURINES = {"A", "G", "DA", "DG", "I", "DI"}
RNA = ("A", "C", "G", "U")
DNA = ("DA", "DC", "DG", "DT")
COMPLEMENT = {"A": "U", "U": "A", "G": "C", "C": "G", "DA": "DT", "DT": "DA", "DG": "DC", "DC": "DG"}
FRAME = ["C1'", "C2'", "C3'", "C4'", "O4'", "O3'", "C5'"]
BACKBONE = ["P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'", "O2'"]
LINK_A, LINK_W = 1.6, 4.0
SPIN_STEP, AXIAL_A, AXIAL_STEP = 10.0, 4.0, 0.5   # place_na's search about and along the helix axis
Z_OF = {"C": 6, "N": 7, "O": 8, "P": 15}


@__import__("functools").lru_cache(maxsize=1)
def templates() -> dict:
    p = os.path.join(os.path.dirname(__file__), "restraint_data", "na_templates.json")
    with open(p, encoding="utf-8") as f:
        T = json.load(f)
    return {k: {kk: ({a: np.asarray(x, float) for a, x in vv.items()} if isinstance(vv, dict) else vv) for kk, vv in v.items()}
            for k, v in T.items()}


def base3(name: str) -> tuple:
    return ("N9", "C4", "C8") if name in PURINES else ("N1", "C2", "C6")


def one_to_names(seq: str, kind: str) -> list:
    s = "".join(c for c in str(seq).upper() if c.isalpha())
    if kind == "dna":
        s = s.replace("U", "T")
        bad = sorted(set(s) - set("ACGT"))
        names = ["D" + c for c in s]
    else:
        s = s.replace("T", "U")
        bad = sorted(set(s) - set("ACGU"))
        names = list(s)
    if bad:
        raise ValueError(f"letters that are not nucleotides: {''.join(bad)}")
    return names


def _ideal(name: str) -> dict:
    idl = mb.ideal(name)
    return {a: np.asarray(v, float) for a, v in idl.items() if not a.startswith("_") and a != "OP3"}


def build(name: str, placed: dict) -> tuple:
    """(atom names, coordinates) of nucleotide `name` on placed template atoms (backbone + GN / GA / GB): the template's
    backbone atoms the type has, the ideal base superposed on C1' + the base frame."""
    from . import superpose as sp
    idl = _ideal(name)
    gn, ga, gb = base3(name)
    src = np.array([idl["C1'"], idl[gn], idl[ga], idl[gb]])
    dst = np.array([placed["C1'"], placed["GN"], placed["GA"], placed["GB"]])
    R, t, _ = sp.kabsch(dst, src)
    rna = "O2'" in idl
    names, X = [], []
    for a in idl:
        if a in BACKBONE and a in placed and (a != "O2'" or rna):
            names.append(a)
            X.append(placed[a])
        elif a not in BACKBONE:
            names.append(a)
            X.append(idl[a] @ R.T + t)
        elif a == "O2'" and rna:                       # (an RNA type on a DNA template: O2' from the ideal sugar)
            names.append(a)
            X.append(idl[a] @ R.T + t)
    return names, np.asarray(X, float)


def _frame_of(eng, r: int) -> np.ndarray:
    at = eng.T.res_atoms[int(r)]
    if not all(a in at for a in FRAME):
        raise ValueError("the end nucleotide lacks sugar atoms (C1' .. C5', O3')")
    return np.array([eng.x[at[a]] for a in FRAME])


def _form(eng, r: int) -> str:
    kind = str(eng.T.res_kind[int(r)]) if hasattr(eng.T, "res_kind") else ""
    return "B" if kind == "dna" or str(eng.T.res_name[int(r)]) in DNA else "A"


def _polish(eng, names, el, X, link_pairs, excl, iters: int = 250, seed: int = 0):
    """Small rigid moves and turns about the glycosidic bond, scored by the map at the atoms minus clashes and the links'
    deviation from LINK_A (link_pairs: [(row in X, fixed partner xyz)])."""
    from .modelstretch import _rot_axis
    from .modeltools import _rot
    w = np.array([Z_OF.get(e, 6) for e in el], float)
    ix = {a: k for k, a in enumerate(names)}
    base = [k for k, a in enumerate(names) if a not in BACKBONE]
    gn = next((ix[a] for a in ("N9", "N1") if a in ix and a in names and names[ix[a]] in ("N9", "N1")), None)

    def score(Y):
        d = (mb._density(eng, Y) * w).sum() / w.sum() - 4.0 * mb._clash(eng, Y, excl).sum() / len(Y)
        return d - LINK_W * sum((np.linalg.norm(Y[k] - p) - LINK_A) ** 2 for k, p in link_pairs)
    rng = np.random.default_rng(seed)
    best, cur = score(X), X
    for it in range(iters):
        step = 1.0 if it < iters // 2 else 0.4
        Y = cur.copy()
        if base and gn is not None and rng.random() < 0.4:
            Y[base] = _rot(Y[base], Y[ix["C1'"]], Y[gn] - Y[ix["C1'"]], np.radians(rng.normal() * 15 * step))
        mu = Y.mean(0)
        Y = (Y - mu) @ _rot_axis(rng.normal(size=3), np.radians(rng.normal() * 3 * step)).T + mu + rng.normal(size=3) * 0.15 * step
        s = score(Y)
        if s > best:
            best, cur = s, Y
    return cur, best


def add_nucleotide(eng, r: int, name: str, side: int = 0) -> dict:
    """A nucleotide of type `name` (A C G U / DA DC DG DT; a letter is read for the chain's kind) after residue r's 3'
    end (side +1) or before its 5' end (-1): placed by the helix form's step (A-RNA / B-DNA) on r's sugar, fitted, a
    splice numbered r +- 1."""
    from . import superpose as sp
    r = int(r)
    form = _form(eng, r)
    name = str(name).upper()
    if len(name) == 1:
        name = ("D" + ("T" if name == "U" else name)) if form == "B" else ("U" if name == "T" else name)
    if name not in RNA + DNA:
        raise ValueError(f"{name}: a nucleotide is A C G U (RNA) or DA DC DG DT (DNA)")
    at = eng.T.res_atoms[r]
    ch = str(eng.model.chain[at["C1'"]]) if "C1'" in at else str(eng.model.chain[mb._res_rows(eng, r)[0]])
    if side == 0:
        nxt = r + 1 < eng.nres and "P" in eng.T.res_atoms[r + 1] and "O3'" in at and \
            np.linalg.norm(eng.x[at["O3'"]] - eng.x[eng.T.res_atoms[r + 1]["P"]]) < 2.6
        side = -1 if nxt else 1
    Tm = templates()[form]
    F = _frame_of(eng, r)
    if side > 0:
        R, t, _ = sp.kabsch(F, np.array([Tm["frame"][a] for a in FRAME]))
        placed = {a: v @ R.T + t for a, v in Tm["next"].items()}
    else:
        R, t, _ = sp.kabsch(F, np.array([Tm["next"][a] for a in FRAME]))
        placed = {a: v @ R.T + t for a, v in Tm["cur"].items()}
    names, X = build(name, placed)
    idl = _ideal(name)
    el = [a[0] for a in names]
    del idl
    if side > 0 and "O3'" in at and "P" in names:
        links = [(names.index("P"), eng.x[at["O3'"]])]
    elif side < 0 and "P" in at and "O3'" in names:
        links = [(names.index("O3'"), eng.x[at["P"]])]
    else:
        links = []
    excl = list(mb._res_rows(eng, r))
    Y, sc = _polish(eng, names, el, X, links, excl)
    num, ic = mb._num_split(str(eng.model.resseq[mb._res_rows(eng, r)[0]]).strip())
    nn = num + (1 if side > 0 else -1)
    if str(nn) in mb.chain_numbers(eng, ch):
        raise ValueError(f"{ch} {nn} exists already")
    new = mb._make(names, el, Y, name, ch, nn, float(np.mean(eng.b[mb._res_rows(eng, r)])))
    rows = mb._res_rows(eng, r)
    a0 = int(rows[-1]) + 1 if side > 0 else int(rows[0])
    rnew = r + 1 if side > 0 else r
    return dict(a0=a0, n_old=0, new=new, residue=rnew, residues=[rnew], neighbours=[r] if side > 0 else [r + 1],
                what=f"add {name} {ch}{nn} at the {'3' if side > 0 else '5'}' end ({'A-RNA' if form == 'A' else 'B-DNA'} step)",
                search=dict(score=round(float(sc), 3), link=None if not links else round(float(np.linalg.norm(Y[links[0][0]] - links[0][1])), 2)))


def strand(names: list, form: str) -> list:
    """[(name, atom names, xyz)] of an ideal single strand 5' -> 3' (the form's steps from a fixed start)."""
    from . import superpose as sp
    Tm = templates()[form]
    out = []
    placed = dict(Tm["cur"])
    for k, nm in enumerate(names):
        a, X = build(nm, placed)
        out.append((nm, a, X))
        F = np.array([X[a.index(q)] if q in a else placed[q] for q in FRAME])
        R, t, _ = sp.kabsch(F, np.array([Tm["frame"][q] for q in FRAME]))
        placed = {q: v @ R.T + t for q, v in Tm["next"].items()}
    return out


def partner(res: list, form: str) -> list:
    """The complementary strand (5' -> 3') of an ideal strand: per nucleotide the pair template on its base frame."""
    from . import superpose as sp
    Tm = templates()[form]
    out = []
    for nm, a, X in res:
        gn, ga, gb = base3(nm)
        F = np.array([X[a.index(q)] for q in ("C1'", gn, ga, gb)])
        R, t, _ = sp.kabsch(F, np.array([Tm["base_frame"][q] for q in ("C1'", "GN", "GA", "GB")]))
        placed = {q: v @ R.T + t for q, v in Tm["pair"].items()}
        c = COMPLEMENT[nm]
        b, Y = build(c, placed)
        out.append((c, b, Y))
    return out[::-1]


def place_na(eng, point, sequence: str, kind: str = "rna", duplex: bool = False, chain: str | None = None,
             seed: int = 0) -> dict:
    """An ideal A-RNA / B-DNA strand of `sequence` (duplex: with its complement as a second chain) into the unexplained
    density at `point` (A): its helix axis on the blob's, both directions, spin and shifts scored by the map at its atoms
    and clashes, the best polished; new chain(s) numbered 1.. (a splice appended to the model)."""
    from . import modelstretch as mst
    from .modelzone import cat_models
    kind = "dna" if str(kind).lower().startswith("d") else "rna"
    form = "B" if kind == "dna" else "A"
    names = one_to_names(sequence, kind)
    if len(names) < 2:
        raise ValueError("a strand of at least 2 nucleotides")
    if chain and chain in set(np.asarray(eng.model.chain).astype(str).tolist()):     # (numbered 1..: residue ids twice)
        raise ValueError(f"chain {chain} is already in the model: give a new chain id")
    s1 = strand(names, form)
    parts = [s1] + ([partner(s1, form)] if duplex else [])
    allX = np.concatenate([X for p in parts for _, _, X in p])
    el = [a[0] for p in parts for _, A, _ in p for a in A]
    w = np.array([Z_OF.get(e, 6) for e in el], float)
    mu = allX.mean(0)
    X0 = allX - mu
    P_ = np.array([X[A.index("P")] for p in parts for _, A, X in p if "P" in A]) - mu
    _c, fax, _ev = mst._axis(P_ if len(P_) >= 3 else X0)
    rad = float(np.max(np.linalg.norm(X0, axis=1)))
    # the search of a rigid molecule (modelligand.search: random rotations + the density blob's axes on the helix's, a
    # shift grid, the best polished): the blob axis alone (a 24 deg cone about it) missed a better pose near protein -
    # 1.09 against 1.26 for the deposited duplex's own place (an EMDB case at 2.6 A)
    from . import modelligand as ml
    T = dict(name="NA", atoms=[f"A{k}" for k in range(len(X0))], el=el, xyz=X0, bonds=[], rot=[])
    S = ml.search(eng, T, np.asarray(point, float), seed=seed)
    free = True
    try:
        mst.blob(eng, np.asarray(point, float), max(8.0, rad + 2.0))
    except ValueError:
        free = False
    s0, Y = S["poses"][0]
    R, t, _ = __import__("celeris.superpose", fromlist=["kabsch"]).kabsch(Y, X0)
    best = (s0, R, t)
    s0, R, t = best
    chains, models, k0 = [], [], 0
    used = set(np.asarray(eng.model.chain).astype(str).tolist())
    import string
    free = [ch for ch in string.ascii_uppercase + string.ascii_lowercase + string.digits if ch not in used and ch != chain]
    for pi, p in enumerate(parts):
        ch = (chain if pi == 0 and chain else free.pop(0))
        chains.append(ch)
        for n_, (nm, A, X) in enumerate(p):
            Z = (X - mu) @ R.T + t
            models.append(mb._make(A, [a[0] for a in A], Z, nm, ch, n_ + 1, 30.0))
            k0 += 1
    new = cat_models(models)
    r0 = eng.nres
    return dict(a0=int(eng.T.n), n_old=0, new=new, residue=r0, residues=list(range(r0, r0 + k0)), neighbours=[],
                what=f"place {'a duplex' if duplex else 'a strand'} of {len(names)} {'B-DNA' if form == 'B' else 'A-RNA'} "
                     f"nucleotides as chain{'s' if len(chains) > 1 else ''} {' / '.join(chains)}"
                     + ("" if free else " (no free density near the point: placed there)"),
                search=dict(score=round(s0, 3), poses=len(S["poses"]), rotations=S["rotations"], nucleotides=k0, chains=chains))
