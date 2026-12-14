# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Glycans as data: the sugars, their linkages, the usual glycan trees and the restraints of a glycosidic link.

    SUGARS     residue name -> (anomer, D / L series, common name). The anomeric carbon, the ring oxygen and the anomeric
               oxygen that leaves on linking are read from the restraint library's bonds (`anomeric`): C1 / O5 / O1 for
               the aldoses, C2 / O6 / O2 for sialic acid.
    LINKS      the linkages offered when a sugar is added by hand: (parent residue, parent atom, child sugar), named
               from the child's anomer and the two atom numbers (`link_name`: FUC on NAG O6 = alpha1-6).
    TREES      N-linked complex, high-mannose (oligomannose), hybrid, plant and paucimannose trees and the O-linked
               mucin-type tree, as nodes (id, sugars, parent node, parent atoms, parent residues): what the Edit tab's
               "next sugar" follows (modelbuild.next_sugar), as in the N-linked glycan building of Emsley & Crispin 2018.

Glycosidic link restraints (`link_restraints`, called by restraints.build for every sugar whose anomeric carbon is within
2.4 A of an O / N of another residue that is bonded to one heavy atom of its own residue - a hydroxyl, Asn ND2, Ser OG):
    bond     anomeric C - parent O / N          O 1.406 A, sigma 0.029 (283 sugar-sugar C1 - O links, used for every O
                                                 link: the glycan set holds 2 Ser / Thr O-links and 1 sialic-acid C2 - O,
                                                 too few for targets of their own); N 1.432 A, sigma 0.010 (69 Asn
                                                 links): measured in the glycan set of scripts/make_monomer_restraints.py
    angle    parent C - O - anomeric C           113 deg, sigma 3: the median of 278 O-glycosidic links in 19 deposited
             (O-linked)                          structures (link types 110.8-119.2; geostd's blocks 108.7 lie below all)
    angle    CG - ND2 - C1 (N-linked)            122 deg, sigma 3: the median of 104 Asn links (geostd's 108.7 is a
                                                 tetrahedral angle at the planar amide N)
    angles   at the anomeric C                   the sugar's own angles about its anomeric O, that O replaced by the parent
                                                 atom (O1-C1-O5 -> O4'-C1-O5)
    chirality at the anomeric C                  the sugar's own chiral centre with the same replacement, so alpha / beta and
                                                 D / L come from the monomer entry
    torsion  ring O - anomeric C - parent atom - parent C   the exo-anomeric phi (`exo_phi`): +80 deg alpha-D / beta-L,
                                                 -80 deg beta-D / alpha-L, sigma 30
    torsion  CB - CG - ND2 - C1 (N-linked)       180 deg, sigma 10: the amide's plane (deposited 178 deg, sd 6, n 110)
geostd's own glycosidic link torsions are left out: they are placeholders (0 deg, sigma 20, period 1; deposited links sit
a median 138-167 deg from them). geostd's blocks put alpha-D's chirality on alpha-L-fucose's C1 (FUC on NAG O6 / O3 then
read with C1 inverted) and give sialic acid links (C2 to the parent O) no bond: both replaced by the rules above.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

# residue name -> (anomer, series, common name)
SUGARS = {
    "NAG": ("beta", "D", "GlcNAc"), "NDG": ("alpha", "D", "GlcNAc"),
    "BMA": ("beta", "D", "Man"), "MAN": ("alpha", "D", "Man"),
    "GAL": ("beta", "D", "Gal"), "GLA": ("alpha", "D", "Gal"),
    "BGC": ("beta", "D", "Glc"), "GLC": ("alpha", "D", "Glc"),
    "FUC": ("alpha", "L", "Fuc"), "FUL": ("beta", "L", "Fuc"),
    "SIA": ("alpha", "D", "Neu5Ac"), "SLB": ("beta", "D", "Neu5Ac"),
    "XYP": ("beta", "D", "Xyl"), "XYS": ("alpha", "D", "Xyl"),
    "NGA": ("beta", "D", "GalNAc"), "A2G": ("alpha", "D", "GalNAc"),
}
GREEK = {"alpha": "α", "beta": "β"}
# the standard linkages a sugar is added by hand with (parent, parent atom, child); the trees below hold where they occur
LINKS = (
    ("ASN", "ND2", "NAG"),                                    # N-glycan: GlcNAc beta1-N Asn
    ("SER", "OG", "A2G"), ("THR", "OG1", "A2G"),              # mucin type: GalNAc alpha1-O Ser / Thr
    ("SER", "OG", "NAG"), ("THR", "OG1", "NAG"),              # O-GlcNAc (beta)
    ("SER", "OG", "MAN"), ("THR", "OG1", "MAN"),              # O-mannose (alpha)
    ("SER", "OG", "FUC"), ("THR", "OG1", "FUC"),              # O-fucose (alpha, EGF repeats)
    ("SER", "OG", "BGC"), ("SER", "OG", "XYP"),               # O-glucose (beta, EGF repeats), xylose (proteoglycans)
    ("NAG", "O4", "NAG"), ("NAG", "O4", "BMA"),               # chitobiose core
    ("NAG", "O6", "FUC"), ("NAG", "O3", "FUC"),               # core fucose alpha1-6 (vertebrates), alpha1-3 (plants, insects)
    ("BMA", "O3", "MAN"), ("BMA", "O6", "MAN"),               # trimannosyl core
    ("BMA", "O4", "NAG"),                                     # bisecting GlcNAc
    ("BMA", "O2", "XYP"),                                     # plant beta1-2 xylose
    ("MAN", "O2", "MAN"), ("MAN", "O3", "MAN"), ("MAN", "O6", "MAN"),   # oligomannose arms
    ("MAN", "O2", "NAG"), ("MAN", "O4", "NAG"), ("MAN", "O6", "NAG"),   # antennae beta1-2 / 4 / 6
    ("NAG", "O4", "GAL"), ("NAG", "O3", "GAL"),               # type 2 (beta1-4) / type 1 (beta1-3) LacNAc
    ("NAG", "O3", "FUC"), ("NAG", "O4", "FUC"),               # Lewis x / a fucose on an antenna
    ("GAL", "O3", "SIA"), ("GAL", "O6", "SIA"),               # sialic acid alpha2-3 / alpha2-6
    ("GAL", "O2", "FUC"),                                     # H antigen fucose alpha1-2
    ("GAL", "O3", "GLA"), ("GAL", "O3", "A2G"),               # blood group B / A
    ("SIA", "O8", "SIA"), ("SIA", "O9", "SIA"),               # polysialic acid alpha2-8 / 2-9
    ("A2G", "O3", "GAL"), ("A2G", "O6", "NAG"), ("A2G", "O3", "NAG"), ("A2G", "O6", "SIA"),   # mucin cores 1 / 2 / 3, sialyl-Tn
    ("MAN", "O3", "GLC"), ("GLC", "O3", "GLC"), ("GLC", "O2", "GLC"),   # Glc3 cap of the ER precursor
    ("GLC", "O4", "GLC"), ("GLC", "O6", "GLC"), ("BGC", "O4", "BGC"),   # glycogen / starch, cellulose
)
PROTEIN_ROOT = {"ND2": ("ASN",), "OG": ("SER",), "OG1": ("THR",)}

# glycan trees: (id, sugars, parent node, parent atoms[, parent residue names]); "root" is the protein residue. A node with
# several sugars or atoms takes any of them (the density chooses). No two children of a node share a parent atom.
_CORE = (("1", "NAG", "root", "ND2", ("ASN",)), ("2", "NAG", "1", "O4"), ("3", "BMA", "2", "O4"),
         ("4", "MAN", "3", "O3"), ("4'", "MAN", "3", "O6"))
_ANTENNA = lambda k, man, atom: ((f"A{k}", "NAG", man, atom), (f"G{k}", "GAL", f"A{k}", "O4"),   # noqa: E731
                                 (f"S{k}", "SIA", f"G{k}", ("O6", "O3")))
TREES = {
    "complex": dict(label="complex (core fucose, bisecting GlcNAc, up to four LacNAc antennae with sialic acid)",
                    nodes=_CORE + (("F6", "FUC", "1", "O6"), ("B", "NAG", "3", "O4")) + _ANTENNA(1, "4", "O2")
                    + _ANTENNA(2, "4'", "O2") + _ANTENNA(3, "4", "O4") + _ANTENNA(4, "4'", "O6")),
    "high_mannose": dict(label="high-mannose (Man5-9GlcNAc2, Glc3 cap)",
                         nodes=_CORE + (("D1", "MAN", "4", "O2"), ("D1'", "MAN", "D1", "O2"),
                                        ("D2", "MAN", "4'", "O3"), ("D2'", "MAN", "D2", "O2"),
                                        ("D3", "MAN", "4'", "O6"), ("D3'", "MAN", "D3", "O2"),
                                        ("C1", "GLC", "D1'", "O3"), ("C2", "GLC", "C1", "O3"), ("C3", "GLC", "C2", "O2"))),
    "hybrid": dict(label="hybrid (alpha1-3 arm complex, alpha1-6 arm mannose)",
                   nodes=_CORE + (("F6", "FUC", "1", "O6"), ("B", "NAG", "3", "O4")) + _ANTENNA(1, "4", "O2")
                   + (("D2", "MAN", "4'", "O3"), ("D3", "MAN", "4'", "O6"))),
    "plant": dict(label="plant complex (core alpha1-3 fucose, beta1-2 xylose, Lewis a antennae)",
                  nodes=_CORE + (("F3", "FUC", "1", "O3"), ("X", "XYP", "3", "O2"),
                                 ("A1", "NAG", "4", "O2"), ("A2", "NAG", "4'", "O2"),
                                 ("G1", "GAL", "A1", "O3"), ("G2", "GAL", "A2", "O3"),
                                 ("L1", "FUC", "A1", "O4"), ("L2", "FUC", "A2", "O4"))),
    "paucimannose": dict(label="paucimannose (plants, invertebrates: Man3GlcNAc2 with core fucoses and xylose)",
                         nodes=_CORE + (("F6", "FUC", "1", "O6"), ("F3", "FUC", "1", "O3"), ("X", "XYP", "3", "O2"))),
    "mucin": dict(label="O-linked mucin type (GalNAc on Ser / Thr, cores 1-3, sialic acids)",
                  nodes=(("1", "A2G", "root", ("OG", "OG1"), ("SER", "THR")),
                         ("C13", ("GAL", "NAG"), "1", "O3"),            # core 1 (Gal beta1-3) / core 3 (GlcNAc beta1-3)
                         ("C2", ("NAG", "SIA"), "1", "O6"),             # core 2 (GlcNAc beta1-6) / sialyl-Tn (Sia alpha2-6)
                         ("S", "SIA", "C13", "O3", ("GAL",)),           # Sia alpha2-3 Gal
                         ("G3", "GAL", "C13", "O4", ("NAG",)),          # core 3 extended: Gal beta1-4
                         ("G2", "GAL", "C2", "O4", ("NAG",)),           # core 2 extended
                         ("S2", "SIA", "G2", ("O3", "O6")))),
}
TREE_ORDER = ("complex", "high_mannose", "hybrid", "plant", "paucimannose", "mucin")


def _tup(v) -> tuple:
    return (v,) if isinstance(v, str) else tuple(v)


def nodes(tree: str) -> list[dict]:
    """A tree's nodes as dicts {id, sugars, parent, atoms, on} (on: the parent residue's names it needs, () any)."""
    out = []
    for n in TREES[tree]["nodes"]:
        out.append(dict(id=n[0], sugars=_tup(n[1]), parent=n[2], atoms=_tup(n[3]), on=_tup(n[4]) if len(n) > 4 else ()))
    return out


# ------------------------------------------------------------------------------------------------- the chemistry
@lru_cache(maxsize=None)
def heavy_neighbours(name: str) -> dict:
    """{atom: (heavy atoms bonded to it)} of a monomer of the restraint library ({} when it has no entry)."""
    from . import restraints as rs
    mon = rs.library()["monomers"].get(name)
    if mon is None:
        return {}
    atoms, el = mon["atoms"], mon["el"]
    nb = {a: [] for a, e in zip(atoms, el) if e not in ("H", "D")}
    for b in mon["bonds"]:
        i, j = int(b[0]), int(b[1])
        if atoms[i] in nb and atoms[j] in nb:
            nb[atoms[i]].append(atoms[j])
            nb[atoms[j]].append(atoms[i])
    return {a: tuple(v) for a, v in nb.items()}


@lru_cache(maxsize=None)
def anomeric(name: str) -> dict | None:
    """{c, ring, leave}: the anomeric carbon (bonded to the ring oxygen and to an exocyclic OH), the ring oxygen and that
    OH (the oxygen that leaves when the sugar links), from the library's bonds; None for a residue without them."""
    from . import restraints as rs
    nb = heavy_neighbours(name)
    if not nb:
        return None
    mon = rs.library()["monomers"][name]
    el = dict(zip(mon["atoms"], mon["el"]))
    for c in nb:
        if el[c] != "C":
            continue
        oxy = [o for o in nb[c] if el[o] == "O"]
        ring = [o for o in oxy if sum(el[q] == "C" for q in nb[o]) == 2]
        leave = [o for o in oxy if nb[o] == (c,)]
        if len(ring) == 1 and len(leave) == 1:
            return dict(c=c, ring=ring[0], leave=leave[0])
    return None


def _num(atom: str) -> str:
    return "".join(ch for ch in atom if ch.isdigit()) or atom


def link_name(child: str, atom: str, parent: str = "") -> str:
    """alpha1-6, beta1-4, alpha2-3 (sialic acid), beta1-N (Asn), alpha1-O (Ser / Thr)."""
    a = anomeric(child)
    an = SUGARS.get(child, ("?",))[0]
    c = _num(a["c"]) if a else "1"
    if parent in ("ASN",) or atom == "ND2":
        return f"{an}{c}-N"
    if parent in ("SER", "THR") or atom in ("OG", "OG1"):
        return f"{an}{c}-O"
    return f"{an}{c}-{_num(atom)}"


def short_name(child: str, atom: str, parent: str = "") -> str:
    """'FUC α1-6' for labels."""
    ln = link_name(child, atom, parent)
    for k, g in GREEK.items():
        ln = ln.replace(k, g)
    return f"{child} {ln}"


# glycosidic link restraints (see the module's docstring)
LINK_BOND = {"O": (1.406, 0.029), "N": (1.432, 0.010)}   # measured (scripts/make_monomer_restraints.py, glycan set)
LINK_ANGLE = {"O": (113.0, 3.0), "N": (122.0, 3.0)}
LINK_A = 2.4                     # an anomeric carbon this close to another residue's O / N is linked to it
PHI_SIGMA = 30.0                 # the exo-anomeric torsion's restraint (deg; period 1)
AMIDE_SIGMA = 10.0               # N-links: CB - CG - ND2 - C1 at 180 deg (deposited 178 deg, sd 6, n 110)


def exo_phi(name: str) -> float | None:
    """The exo-anomeric torsion phi = ring O - anomeric C - parent atom - parent's carbon of a sugar's link: +80 deg for
    alpha-D (and beta-L), -80 for beta-D (and alpha-L). Deposited (25 structures, our grid's definition): beta-D -87
    (n 241), alpha-D +81 (84), alpha-L -67 (20); NAG beta1-N -98, MAN alpha1-3 +80, NAG beta1-4 -79."""
    s = SUGARS.get(name)
    if s is None:
        return None
    return 80.0 if (s[0] == "alpha") == (s[1] == "D") else -80.0


def _neighbours_in(q: dict, k_name: str, x: np.ndarray, el: np.ndarray) -> list:
    """Heavy atoms of residue q bonded to its atom k_name: from the library's bonds, else by distance."""
    at = q["at"]
    nb = heavy_neighbours(q["name"]) if q.get("mon") is not None else {}
    if k_name in nb:
        return [at[a] for a in nb[k_name] if a in at]
    from .restraints import COV
    k = at[k_name]
    out = []
    for a, i in at.items():
        if i != k and el[i] not in ("H", "D"):
            if np.linalg.norm(x[i] - x[k]) < COV.get(str(el[i]), 0.76) + COV.get(str(el[k]), 0.66) + 0.45:
                out.append(i)
    return out


def link_restraints(t, rs: list, x: np.ndarray, el: np.ndarray, nm: np.ndarray, atom_res: np.ndarray, links: dict):
    """The glycosidic links of a model (restraints.build's residues `rs`, terms `t`; counts into `links`): every sugar's
    anomeric carbon within LINK_A of an O / N of another residue that has exactly one heavy neighbour in its own residue
    (a hydroxyl O, Asn ND2, Ser OG - not a ring or ether O, not a water)."""
    if not any(q["kind"] == "sugar" for q in rs):
        return
    hetero = np.flatnonzero(np.isin(el, ("O", "N")))
    for q in rs:
        if q["kind"] != "sugar" or q["mon"] is None:
            continue
        a = anomeric(q["name"])
        if a is None or a["c"] not in q["at"]:
            continue
        c = q["at"][a["c"]]
        d = np.linalg.norm(x[hetero] - x[c], axis=1)
        near = (d < LINK_A) & (atom_res[hetero] != q["i"])
        for k in hetero[near][np.argsort(d[near])]:      # the nearest O / N that can carry it (one link per sugar)
            k = int(k)
            other = rs[int(atom_res[k])]
            kn = str(nm[k])
            prev = _neighbours_in(other, kn, x, el)
            if len(prev) != 1:
                continue
            kind = "N" if str(el[k]) == "N" else "O"
            t.bond(c, k, *LINK_BOND[kind])
            t.angle(prev[0], k, c, *LINK_ANGLE[kind])
            phi = exo_phi(q["name"])
            if phi is not None and a["ring"] in q["at"]:
                t.tor(q["at"][a["ring"]], c, k, prev[0], phi, PHI_SIGMA, 1)
            if kind == "N":                               # the amide stays planar: C1 anti to CB about CG-ND2
                pp = [i for i in _neighbours_in(other, str(nm[prev[0]]), x, el) if i != k and str(el[i]) == "C"]
                if pp:
                    t.tor(pp[0], prev[0], k, c, 180.0, AMIDE_SIGMA, 1)
            if a["leave"] not in q["at"]:                 # the anomeric O replaced by the parent atom in angles, chirality
                mon, at = q["mon"], q["at"]
                names = mon["atoms"]
                for i, j, l, v, s in mon["angles"]:
                    if names[j] != a["c"] or a["leave"] not in (names[i], names[l]):
                        continue
                    o = names[l] if names[i] == a["leave"] else names[i]
                    if o in at:
                        t.angle(k, c, at[o], v, s)
                for cc, i, j, l, sg in mon["chir"]:
                    if names[cc] != a["c"] or a["leave"] not in (names[i], names[j], names[l]):
                        continue
                    ids = [k if names[p] == a["leave"] else at.get(names[p]) for p in (i, j, l)]
                    if None not in ids:
                        t.chir.append((c, ids[0], ids[1], ids[2], sg))
            if other["kind"] == "protein":
                key = f"{q['name']}-{other['name']}"
            elif other["kind"] == "sugar":
                key = link_name(q["name"], kn).upper()
            else:
                key = "sugar_other"
            links[key] = links.get(key, 0) + 1
            break


# ------------------------------------------------------------------------------------------------- glycans in a model
def graph(T) -> tuple[dict, dict]:
    """The glycans of a topology (restraints.build): parent {sugar residue: (parent residue, parent atom)} for every
    linked anomeric carbon, children {residue: [(atom, child residue)]} in the order of the parent atom's number."""
    anom = {}
    for r, name in enumerate(T.res_name):
        if T.res_kind[r] == "sugar":
            a = anomeric(str(name))
            if a and a["c"] in T.res_atoms[r]:
                anom[int(T.res_atoms[r][a["c"]])] = r
    parent, children = {}, {}
    B = np.asarray(T.bonds).reshape(-1, 2)
    if not anom or not len(B):
        return parent, children
    keys = np.fromiter(anom, np.int64)
    ar = np.asarray(T.atom_res)
    for i, j in B[np.isin(B[:, 0], keys) | np.isin(B[:, 1], keys)]:
        for c, k in ((int(i), int(j)), (int(j), int(i))):
            if c in anom and ar[k] != ar[c] and anom[c] not in parent:
                r, p = anom[c], int(ar[k])
                parent[r] = (p, str(T.names[k]))
                children.setdefault(p, []).append((str(T.names[k]), r))
    for p in children:
        children[p].sort(key=lambda t: (int(_num(t[0])) if _num(t[0]).isdigit() else 99, t[0]))
    return parent, children


def glycan(T, r: int) -> dict | None:
    """The glycan residue r belongs to (r: a sugar, or the protein residue carrying one): {root, protein (bool),
    residues (root first, breadth first), parent, children}; None when r is neither."""
    parent, children = graph(T)
    r = int(r)
    if T.res_kind[r] != "sugar" and r not in children and str(T.res_name[r]) not in ("ASN", "SER", "THR"):
        return None
    if T.res_kind[r] != "sugar" and r not in children:       # an Asn / Ser / Thr with nothing on it yet
        return dict(root=r, protein=True, residues=[r], parent=parent, children=children)
    if T.res_kind[r] != "sugar":
        root = r
    else:
        root, seen = r, {r}
        while root in parent and parent[root][0] not in seen:
            root = parent[root][0]
            seen.add(root)
            if T.res_kind[root] != "sugar":
                break
    order, k = [root], 0
    while k < len(order):
        order += [c for _a, c in children.get(order[k], []) if c not in order]
        k += 1
    return dict(root=root, protein=T.res_kind[root] != "sugar", residues=order, parent=parent, children=children)


def place_on_tree(tree: str, T, g: dict) -> dict:
    """The glycan g's residues matched to a tree's nodes from its root: {assign {residue: node id}, off [residues on no
    node], frontier [(node, parent residue)]: nodes not built whose parent is}."""
    ns = nodes(tree)
    kids: dict = {}
    for n in ns:
        kids.setdefault(n["parent"], []).append(n)
    names = [str(s) for s in T.res_name]
    assign, off = {}, []
    root = g["root"]
    # the root: a protein residue (its children on root nodes), or a sugar standing for the first node
    if g["protein"]:
        stack = [("root", root)]
    else:
        first = [n for n in kids.get("root", []) if names[root] in n["sugars"]]
        if not first:
            return dict(assign={}, off=list(g["residues"]), frontier=[])
        assign[root] = first[0]["id"]
        stack = [(first[0]["id"], root)]
    while stack:
        nid, res = stack.pop(0)
        for atom, ch in g["children"].get(res, []):
            hit = [n for n in kids.get(nid, []) if atom in n["atoms"] and names[ch] in n["sugars"]
                   and (not n["on"] or names[res] in n["on"])]
            if hit:
                assign[ch] = hit[0]["id"]
                stack.append((hit[0]["id"], ch))
    off = [x for x in g["residues"] if x != root and x not in assign] if g["protein"] else [x for x in g["residues"] if x not in assign]
    node_res = {v: k for k, v in assign.items()}
    if g["protein"]:
        node_res["root"] = root
    frontier = []
    for n in ns:
        if n["id"] in node_res:
            continue
        pr = node_res.get(n["parent"])
        if pr is None or (n["on"] and names[pr] not in n["on"]):
            continue
        frontier.append((n, pr))
    return dict(assign=assign, off=off, frontier=frontier)


def trees_for(T, g: dict, tree: str = "auto") -> list[str]:
    """The trees to follow: the one named, or (auto) every tree the built glycan lies on wholly, else those it fits
    best (fewest residues on no node). The root's kind decides N- or O-linked."""
    if tree and tree != "auto":
        if tree not in TREES:
            raise ValueError(f"{tree}: one of {', '.join(TREE_ORDER)}")
        return [tree]
    out = []
    for name in TREE_ORDER:
        p = place_on_tree(name, T, g)
        if not p["assign"] and len(g["residues"]) > 1 + (0 if g["protein"] else -1):
            continue
        out.append((len(p["off"]), name, p))
    if not out:
        return []
    best = min(o[0] for o in out)
    return [name for k, name, p in out if k == best and (p["assign"] or p["frontier"])]


def describe(T, g: dict) -> list[dict]:
    """The glycan's residues for the page: [{residue, name, parent, atom, link, depth}] root first."""
    out = []
    depth = {g["root"]: 0}
    for r in g["residues"]:
        p = g["parent"].get(r)
        if p is not None and p[0] in depth:
            depth[r] = depth[p[0]] + 1
        name = str(T.res_name[r])
        out.append(dict(residue=int(r), name=name, parent=None if p is None else int(p[0]), atom=None if p is None else p[1],
                        link=None if p is None else link_name(name, p[1], str(T.res_name[p[0]])), depth=depth.get(r, 0)))
    return out


def navigate(T, r: int, way: str) -> int:
    """From sugar r along its glycan: "parent" (toward the protein), "child" (the first child), "next" (the next
    branch: the next child of the same parent, else of the parent's parent ...; wraps to the first)."""
    g = glycan(T, r)
    if g is None:
        raise ValueError("not a sugar (or the residue carrying one)")
    par, ch = g["parent"], g["children"]
    if way == "parent":
        if r not in par:
            raise ValueError("the root of its glycan: no parent")
        return int(par[r][0])
    if way == "child":
        if not ch.get(r):
            raise ValueError("a leaf: no sugar on it")
        return int(ch[r][0][1])
    if way == "next":
        x = r
        while x in par:
            sib = [c for _a, c in ch.get(par[x][0], [])]
            k = sib.index(x)
            if k + 1 < len(sib):
                return int(sib[k + 1])
            x = par[x][0]
        res = g["residues"]                  # the last branch: back to the glycan's first sugar
        return int(res[1] if g["protein"] and len(res) > 1 else res[0])
    raise ValueError(f"{way}: parent, child or next")
