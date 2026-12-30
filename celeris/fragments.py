# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Rigid, confident fragments of a predicted structure (Model from sequence, seqmodel.py): the model put on the
sequence it is for, its low-confidence parts removed and the rest split into domains that move as rigid bodies.

    m, info = to_query(model, query_seq)            # renumbered to the query (1-based), mismatches mutated
    frs = make_fragments(m, pae=pae, plddt_min=70)  # [{residues, model, plddt_mean, pae_mean, ...}], dropped parts

1. The sequence (`to_query`): the model's chain aligned to the query (seqfind.align); residues outside the alignment
   (insertions of the predicted protein, other termini) removed, each kept residue numbered by its query position, a
   residue whose type differs from the query's mutated to it - backbone kept, the side chain the ideal residue's
   (modelbuild.ideal: the restraint library's geometry) superposed on N, CA, C (and CB), as the model editor's Mutate
   does; RefineModel's rotamer search then fits its rotamer. The changed residues are listed.
2. Confidence (`confident`): residues with pLDDT below plddt_min (default 70: AlphaFold's "confident" level;
   Jumper et al. 2021) removed - disordered termini and loops - and confident runs shorter than MIN_RUN residues
   with them (an isolated turn has no rigid relation to anything).
3. Domains (`pae_domains`): the published approach of PAE-based domain parsing (Oeffner et al. 2022,
   phenix.process_predicted_model; the clustering T. Croll wrote for ChimeraX / ISOLDE): a graph of the confident
   residues with an edge between residues whose predicted aligned error is below pae_cutoff (5 A; both ways: the larger
   of PAE(i, j) and PAE(j, i)), weighted 1 / PAE^pae_power, cut into communities by greedy modularity maximisation
   (Clauset, Newman & Moore 2004; modularity of Newman & Girvan 2004, resolution RESOLUTION 0.5: at 1 a 7-helix
   membrane subunit split in three). Done here on blocks of BLOCK consecutive residues (a domain boundary is then
   placed to within 3 residues), then each residue at a boundary moved to the neighbouring domain when that raises the
   modularity (Louvain's move gain, Blondel et al. 2008), and pieces of a domain shorter than MIN_PIECE residues
   inside another domain's run joined to the domain they link to best. Without a PAE matrix (a deposited structure, a file): the model's
   own structural domains (modelmorph.structural_domains: spectral clustering of the C-alpha contact graph), at the
   granularity closest to one domain per DOMAIN_RES residues.
4. Fragments: each domain of at least min_residues residues; smaller ones are listed as left out (too small to place
   on their own). A fragment carries its residues (query numbering), its atoms, its mean pLDDT and mean PAE within, and
   B factors from the pLDDT (Oeffner et al. 2022: rmsd = 1.5 exp(4 (0.7 - pLDDT / 100)), B = 8 pi^2 rmsd^2 / 3).
"""
from __future__ import annotations

import json
import math
import numpy as np

from . import sample as sm

BLOCK = 4               # residues per starting community of the greedy modularity clustering
MIN_RUN = 6             # confident runs shorter than this (residues) are removed
MIN_PIECE = 8           # a domain's pieces shorter than this inside another's run are joined to the one they link to best
RESOLUTION = 0.5        # the modularity's resolution: below 1 fewer, larger domains
DOMAIN_RES = 180        # without PAE: about one structural domain per this many residues
B_MAX = 300.0
THREE = {v: k for k, v in sm.RESIDUE_1.items() if len(k) == 3 and k in (
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR",
    "TRP", "TYR", "VAL")}
BACKBONE = ("N", "CA", "C", "O", "OXT")


# ------------------------------------------------------------------------------------------------- residues
def residues(m) -> list:
    """The polymer residues of a model in file order: [{chain, num, name, letter, rows (atom indices), ca (index or
    None)}] (amino acids and nucleotides; ligands and water left out)."""
    out, cur, key = [], None, None
    ch, num, nm = (np.asarray(x).astype(str) for x in (m.chain, m.resseq, m.resname))
    an = np.asarray(m.name).astype(str)
    for i in range(len(m)):
        k = (ch[i], num[i])
        if k != key:
            key = k
            r = nm[i].strip().upper()
            letter = sm.RESIDUE_1.get(r) or sm.NUCLEOTIDE_1.get(r)
            cur = None
            if letter:
                cur = dict(chain=ch[i], num=num[i], name=r, letter=letter, rows=[], ca=None)
                out.append(cur)
        if cur is not None:
            cur["rows"].append(i)
            if an[i] in ("CA", "P") and cur["ca"] is None:
                cur["ca"] = i
    return [r for r in out if r["ca"] is not None]


def plddt_to_b(p) -> np.ndarray:
    """B factors (A^2) from pLDDT (0-100) as phenix.process_predicted_model converts them (Oeffner et al. 2022)."""
    x = np.clip(np.asarray(p, np.float64), 0, 100) / 100.0
    rmsd = 1.5 * np.exp(4.0 * (0.7 - x))
    return np.minimum(8 * math.pi ** 2 * rmsd ** 2 / 3.0, B_MAX)


# ------------------------------------------------------------------------------------------------- the sequence
def _mutated(rows_xyz: dict, to: str):
    """Atoms of a residue mutated to `to` (3-letter): backbone kept, the ideal side chain superposed on N, CA, C (+ CB).
    (names, elements, xyz); None when the restraint library has no ideal residue."""
    from . import modelbuild as mb
    keep = {a: x for a, x in rows_xyz.items() if a in BACKBONE}
    if to == "GLY":
        names = [a for a in ("N", "CA", "C", "O", "OXT") if a in keep]
        return names, [a[0] for a in names], np.array([keep[a] for a in names])
    try:
        idl = mb.ideal(to)
    except Exception:                                   # noqa: BLE001 - no library: the side chain truncated to CB
        idl = None
    if idl is None:
        return None
    keys = [k for k in ("N", "CA", "C", "CB") if k in idl and k in rows_xyz]
    if len(keys) < 3:
        return None
    Rm, t = mb.kabsch(np.array([idl[k] for k in keys]), np.array([rows_xyz[k] for k in keys]))
    names, els, xyz = [], [], []
    for a in [a for a in idl if not a.startswith("_")]:
        names.append(a)
        els.append(idl["_elements"][a])
        xyz.append(keep[a] if a in keep else Rm @ idl[a] + t)
    if "OXT" in keep:
        names.append("OXT")
        els.append("O")
        xyz.append(keep["OXT"])
    return names, els, np.array(xyz)


def to_query(m, query: str, chain: str = "", mutate: bool = True) -> tuple:
    """The model (one chain: `chain`, else the chain whose sequence aligns best - a predicted complex holds every
    component) on the query sequence: aligned, unaligned residues removed, kept residues numbered by their query
    position (1-based), mismatches mutated (module docstring). Returns (model, info: identity, coverage, aligned, changed
    [(position, model residue, query residue)], removed (model residues not in the alignment), plddt (per kept residue:
    the input's CA B factor), positions, chain, rows (each kept residue's place among all the model's polymer residues
    in file order: its row of a PAE matrix over the whole prediction))."""
    from . import modelval as mv
    from .seqfind import align
    allres = residues(m)
    q = sm.clean_sequence(query)
    best = None                     # (residue indices into allres, alignment): the chain named, else the best aligned
    for ch in ([chain] if chain else list(dict.fromkeys(r["chain"] for r in allres))):
        ix = [k for k, r in enumerate(allres) if r["chain"] == ch]
        if ix:
            a = align(q, "".join(allres[k]["letter"] for k in ix))
            if best is None or a["score"] > best[1]["score"]:
                best = (ix, a)
    if best is None:
        raise ValueError(f"the model has no polymer residues{' in chain ' + chain if chain else ''}")
    ix, a = best
    res = [allres[k] for k in ix]
    if a["aligned"] < 10:
        raise ValueError(f"the model's sequence does not align to the query ({a['aligned']} residues)")
    rows, changed = [], []
    parts = []
    plddt, pos = [], []
    for qi, ti in zip(a["qi"], a["ti"]):
        r = res[int(ti)]
        want = THREE.get(q[qi], r["name"])
        sub = mv.subset(m, np.asarray(r["rows"], np.int64))
        if want != r["name"] and mutate and r["name"] in THREE.values():
            xyz = {str(n): sub.xyz[k] for k, n in enumerate(sub.name)}
            got = _mutated(xyz, want)
            if got is not None:
                names, els, X = got
                nn = len(names)
                b0 = float(np.mean(sub.b))
                sub = mv.Model(xyz=np.asarray(X, np.float64), element=np.array(els, str), b=np.full(nn, b0, np.float32),
                               occ=np.ones(nn, np.float32), name=np.array(names, str), resname=np.array([want] * nn, str),
                               chain=np.array([r["chain"]] * nn, str), resseq=np.array([r["num"]] * nn, str),
                               het=np.zeros(nn, bool))
                changed.append((int(qi) + 1, r["name"], want))
        sub.resseq = np.array([str(int(qi) + 1)] * len(sub), dtype=object).astype(str)
        sub.het = np.zeros(len(sub), bool)
        parts.append(sub)
        plddt.append(float(m.b[r["ca"]]))
        pos.append(int(qi) + 1)
        rows.append(r)
    from .modelfit import _concat
    out = _concat(parts)
    used = {int(t) for t in a["ti"]}
    removed = [f"{r['name']}{r['num']}" for k, r in enumerate(res) if k not in used]
    return out, dict(identity=a["identity"], coverage=a["coverage"], aligned=a["aligned"], changed=changed,
                     removed=removed, plddt=np.array(plddt), positions=np.array(pos, int),
                     model_numbers=[r["num"] for r in rows], chain=res[0]["chain"],
                     rows=np.asarray(ix, int)[np.asarray(a["ti"], int)])


# ------------------------------------------------------------------------------------------------- confidence, PAE
def read_pae(path: str) -> np.ndarray:
    """A PAE matrix (A) from an AlphaFold DB / AlphaFold JSON: [{"predicted_aligned_error": [[...]]}] or the older
    [{"residue1": [...], "residue2": [...], "distance": [...]}]."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    d = d[0] if isinstance(d, list) else d
    if "predicted_aligned_error" in d:
        return np.asarray(d["predicted_aligned_error"], np.float32)
    if "pae" in d:
        return np.asarray(d["pae"], np.float32)
    r1, r2, v = (np.asarray(d[k]) for k in ("residue1", "residue2", "distance"))
    n = int(max(r1.max(), r2.max()))
    out = np.zeros((n, n), np.float32)
    out[r1 - 1, r2 - 1] = v
    return out


def pae_tokens(path: str | None) -> list | None:
    """A PAE file's own row labels ["chain:number", ...] (AlphaFold 3's token_chain_ids / token_res_ids, one per row),
    or None (AlphaFold DB, AlphaFold 2, ColabFold, Boltz's .npz: rows unlabelled)."""
    if not path or not str(path).lower().endswith(".json"):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    d = d[0] if isinstance(d, list) and d else d
    if not isinstance(d, dict) or "token_chain_ids" not in d or "token_res_ids" not in d:
        return None
    ch, num = d["token_chain_ids"], d["token_res_ids"]
    if len(ch) != len(num):
        return None
    return [f"{str(c).strip()}:{str(n).strip()}" for c, n in zip(ch, num)]


# AlphaFold 3 and Boltz put a standard amino acid or nucleotide of a polymer chain on one row of the PAE matrix and a
# ligand, ion or glycan on one row per heavy atom, in the order of the prediction's file (Abramson et al. 2024). A
# modified residue of a polymer chain differs between them: one row per heavy atom in AlphaFold 3 and Boltz-1, except
# AlphaFold 3's MSE (read as MET: one row); one row in Boltz-2 (TOKEN_SCHEMES: each is tried, a count that only one
# fits decides). AlphaFold 2 / ColabFold / AlphaFold DB matrices hold the polymer residues only.
TOKEN_ONE = frozenset(("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE",
                       "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK", "A", "C", "G", "U", "N", "DA", "DC", "DG", "DT",
                       "DN"))
TOKEN_SCHEMES = ({"modified": "atoms", "one": ("MSE",)},     # AlphaFold 3
                 {"modified": "atoms", "one": ()},           # Boltz-1
                 {"modified": "one", "one": ()})             # Boltz-2
BACKBONE_ATOMS = ("CA", "P", "C1'")
AMINO = frozenset(("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO",
                   "SER", "THR", "TRP", "TYR", "VAL", "UNK"))                          # a residue with one of these is part of a polymer chain


def _residue_groups(m) -> list:
    """The model's residues in file order: [(key "chain:number", name, kind, heavy atoms)], kind "standard" (a
    TOKEN_ONE residue of a polymer chain), "modified" (another residue with a backbone atom in a chain that has
    standard ones), "water" or "other" (a ligand, ion, glycan - a standard name alone in its chain included)."""
    from .modelgeom import WATER
    ch, num, nm = (np.asarray(x).astype(str) for x in (m.chain, m.resseq, m.resname))
    el = np.char.upper(np.char.strip(np.asarray(getattr(m, "element", np.full(len(ch), "")), dtype=str)))
    an = np.char.upper(np.char.strip(np.asarray(m.name).astype(str)))
    heavy = np.where(el != "", ~np.isin(el, ("H", "D")), ~np.char.startswith(an, "H"))
    groups = []                                       # [key, chain, name, heavy, backbone]
    for i in range(len(ch)):
        key = f"{ch[i].strip()}:{num[i].strip()}"
        if not groups or key != groups[-1][0] or nm[i] != nm[i - 1]:
            groups.append([key, ch[i].strip(), nm[i].strip().upper(), 0, False])
        groups[-1][3] += int(heavy[i])
        groups[-1][4] |= an[i] in BACKBONE_ATOMS
    std = {}
    for g in groups:                                  # standard residues per chain: a chain of them is a polymer
        std[g[1]] = std.get(g[1], 0) + (g[2] in TOKEN_ONE and g[4])
    out = []
    for key, c, r, h, bb in groups:
        kind = ("water" if r in WATER else
                "standard" if r in TOKEN_ONE and bb and std[c] > 1 else
                "modified" if bb and std[c] > 1 and r not in TOKEN_ONE else "other")
        out.append((key, r, kind, h))
    return out


def token_rows(m) -> dict:
    """The rows a whole prediction's PAE matrix may have, from the prediction's own file m (in file order): polymer
    {"chain:number": row} and n_polymer - its amino acids and nucleotides one row each (AlphaFold 2, ColabFold,
    AlphaFold DB) -; schemes [{tokens {"chain:number": first row of a polymer residue}, n_tokens}] - AlphaFold 3 /
    Boltz rows by each of TOKEN_SCHEMES -; others: residues that are no amino acid of a polymer chain (ligands, ions,
    glycans, nucleotides; water not counted)."""
    g = _residue_groups(m)
    poly = [(k, r) for k, r, kind, _h in g if kind in ("standard", "modified")]
    polymer, seen = {}, 0
    for k, _r in poly:
        if k not in polymer:
            polymer[k] = seen
        seen += 1
    schemes = []
    for sc in TOKEN_SCHEMES:
        tokens, row = {}, 0
        for k, r, kind, h in g:
            n = (0 if kind == "water" else 1 if kind == "standard" else
                 (1 if sc["modified"] == "one" or r in sc["one"] else max(1, h)) if kind == "modified" else h)
            if kind in ("standard", "modified"):
                tokens.setdefault(k, row)
            row += n
        schemes.append(dict(tokens=tokens, n_tokens=row))
    others = sum(1 for _k, r, kind, _h in g if kind == "other" or (kind == "standard" and r not in AMINO))
    return dict(polymer=polymer, n_polymer=len(poly), schemes=schemes, others=others)


def token_index(t: dict, n_pae: int) -> dict | None:
    """token_rows' {"chain:number": row} of the polymer residues for a matrix of n_pae rows: the polymer residues one
    row each when they are the matrix's rows, else the token scheme(s) whose count is n_pae when they agree; None when
    none fits or two that fit disagree (which rows are whose is not known)."""
    if t["n_polymer"] == n_pae:
        return dict(t["polymer"])
    fit = [sc["tokens"] for sc in t["schemes"] if sc["n_tokens"] == n_pae]
    if not fit or any(f != fit[0] for f in fit[1:]):
        return None
    return dict(fit[0])


def label_index(labels: list | None, n_pae: int, keys) -> dict | None:
    """The matrix's own row labels (pae_tokens: AlphaFold 3's token_chain_ids / token_res_ids) as {"chain:number":
    first row}, when they label every row and name at least one of keys (the residues to place: labels of another
    numbering or other chain ids place nothing and are not used)."""
    if labels is None or len(labels) != n_pae:
        return None
    out = {}
    for k, key in enumerate(labels):
        out.setdefault(key, k)
    return out if any(k in out for k in keys) else None


def prediction_index(m, n_pae: int, labels: list | None = None) -> dict | None:
    """Each polymer residue's row of a whole prediction's PAE matrix of n_pae rows, {"chain:number": row}: the
    matrix's own labels (label_index) when they fit, else from the prediction's own file m (token_rows /
    token_index). None when neither fits."""
    t = token_rows(m)
    lab = label_index(labels, n_pae, t["polymer"])
    return lab if lab is not None else token_index(t, n_pae)


def confident(plddt, plddt_min: float = 70.0, min_run: int = MIN_RUN) -> np.ndarray:
    """Which residues stay: pLDDT >= plddt_min, in runs of at least min_run consecutive residues (bool per residue)."""
    p = np.asarray(plddt, np.float64)
    ok = p >= plddt_min
    out = ok.copy()
    i = 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j < len(ok) and ok[j]:
                j += 1
            if j - i < min_run:
                out[i:j] = False
            i = j
        else:
            i += 1
    return out


def greedy_modularity(W: np.ndarray, resolution: float = 1.0, groups=None) -> np.ndarray:
    """Communities of a weighted graph (symmetric W, zero diagonal) by greedy agglomeration of the pair whose merge
    raises the modularity most (Clauset, Newman & Moore 2004), until no merge raises it; groups: a starting partition
    (labels). Returns 0-based labels."""
    W = np.asarray(W, np.float64)
    n = len(W)
    if n == 0:
        return np.zeros(0, int)
    lab = np.arange(n) if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1]
    c = int(lab.max()) + 1
    A = np.zeros((n, c))
    A[np.arange(n), lab] = 1.0
    two_m = W.sum()
    if two_m <= 0:
        return lab
    e = A.T @ W @ A / two_m                          # (c, c): weight fractions between communities, each edge twice
    a = e.sum(1)
    members = [[k] for k in range(c)]
    while len(e) > 1:
        dq = 2.0 * (e - resolution * np.outer(a, a))
        np.fill_diagonal(dq, -np.inf)
        dq[e <= 0] = -np.inf                         # only connected communities merge
        k = int(np.argmax(dq))
        i, j = divmod(k, len(e))
        if not dq[i, j] > 1e-12:
            break
        if j < i:
            i, j = j, i
        e[i] += e[j]
        e[:, i] += e[:, j]
        a[i] += a[j]
        members[i] += members[j]
        e = np.delete(np.delete(e, j, 0), j, 1)
        a = np.delete(a, j)
        del members[j]
    out = np.zeros(n, int)
    for k, mem in enumerate(members):
        for g in mem:
            out[lab == g] = k
    return out


def _boundaries(lab: np.ndarray, keep: np.ndarray, W: np.ndarray, resolution: float, passes: int = BLOCK) -> np.ndarray:
    """Domain boundaries along the sequence moved residue by residue: a residue next to (in sequence) a residue of
    another domain joins it when that raises the modularity (the move gain of the Louvain method: links to the new
    domain less those to its own, against the degrees they carry; the blocks of the clustering put a boundary to
    within BLOCK - 1 residues)."""
    lab = lab.copy()
    n = len(lab)
    k = W.sum(1)
    two_m = float(k.sum())
    if two_m <= 0:
        return lab
    d = np.bincount(lab, weights=k, minlength=int(lab.max()) + 1).astype(np.float64)
    for _ in range(passes):
        moved = False
        for t in range(n):
            a = lab[t]
            for u in (t - 1, t + 1):
                if not (0 <= u < n) or lab[u] == a or abs(int(keep[u]) - int(keep[t])) != 1:
                    continue
                b = lab[u]
                if np.sum(lab == a) <= 1:
                    continue
                own = lab == a
                own[t] = False
                k_a, k_b = float(W[t, own].sum()), float(W[t, lab == b].sum())
                gain = (k_b - k_a) / (two_m / 2) - resolution * k[t] * (d[b] - (d[a] - k[t])) / (two_m ** 2 / 2)
                if gain > 1e-12:
                    lab[t] = b
                    d[a] -= k[t]
                    d[b] += k[t]
                    moved = True
                    break
        if not moved:
            break
    return lab


def _smooth_runs(lab: np.ndarray, keep: np.ndarray, W: np.ndarray, min_piece: int = MIN_PIECE) -> np.ndarray:
    """Pieces of a domain shorter than min_piece consecutive residues (a few residues of one community inside another's
    run: a loop the clustering put elsewhere) joined to the community their residues are most strongly linked to on
    average (mean 1 / PAE), shortest first, until none is left."""
    lab = lab.copy()
    done = set()
    for _ in range(len(lab)):
        runs, s = [], 0
        for t in range(1, len(lab) + 1):
            if t == len(lab) or lab[t] != lab[s] or keep[t] != keep[t - 1] + 1:
                runs.append((s, t))
                s = t
        short = sorted([r for r in runs if r[1] - r[0] < min_piece and r not in done
                        and np.sum(lab == lab[r[0]]) > r[1] - r[0]], key=lambda r: r[1] - r[0])
        if not short:
            break
        a, b = short[0]
        own = lab[a]
        best, val = None, 0.0
        for c in np.unique(lab):
            if c != own:
                v = float(W[a:b][:, lab == c].mean())
                if v > val:
                    best, val = c, v
        rest = lab == own
        rest[a:b] = False
        if best is None or float(W[a:b][:, rest].mean()) >= val:    # linked best to its own community: it stays
            done.add((a, b))
            continue
        lab[a:b] = best
    return lab


def pae_domains(pae: np.ndarray, keep, cutoff: float = 5.0, power: float = 1.0, resolution: float | None = None) -> np.ndarray:
    """Domains of the kept residues (index array or bool mask into the PAE matrix's rows) from the PAE (module
    docstring): a label per kept residue, 0-based, ordered by their first residue."""
    keep = np.flatnonzero(keep) if np.asarray(keep).dtype == bool else np.asarray(keep, int)
    if len(keep) == 0:
        return np.zeros(0, int)
    P = np.asarray(pae, np.float64)[np.ix_(keep, keep)]
    P = np.maximum(P, P.T)
    W = np.where(P < cutoff, 1.0 / np.maximum(P, 0.1) ** power, 0.0)
    np.fill_diagonal(W, 0.0)
    # starting blocks: BLOCK consecutive kept residues of one contiguous run
    blk, b, prev, cnt = np.zeros(len(keep), int), -1, None, 0
    for t, r in enumerate(keep):
        if prev is None or r != prev + 1 or cnt >= BLOCK:
            b += 1
            cnt = 0
        blk[t] = b
        cnt += 1
        prev = r
    res = RESOLUTION if resolution is None else resolution
    lab = greedy_modularity(W, res, blk)
    lab = _boundaries(lab, keep, W, res)
    lab = _smooth_runs(lab, keep, W)
    u, first = np.unique(lab, return_index=True)              # labels by first residue (some may have emptied)
    rank = dict(zip(u.tolist(), np.argsort(np.argsort(first)).tolist()))
    return np.array([rank[x] for x in lab.tolist()], int)


def structural_split(ca: np.ndarray, min_res: int = 30) -> np.ndarray:
    """Without PAE: the model's own structural domains (modelmorph.structural_domains), the level closest to one domain
    per DOMAIN_RES residues (one domain for a small chain)."""
    from .modelmorph import structural_domains
    n = len(ca)
    want = max(1, int(round(n / DOMAIN_RES)))
    if want == 1 or n < 2 * min_res:
        return np.zeros(n, int)
    levels = structural_domains(np.asarray(ca, np.float64), np.zeros(n, int), ks=(2, 3, 4, 6, 8), min_res=min_res)
    if not levels:
        return np.zeros(n, int)
    return min(levels, key=lambda lab: abs(int(lab.max()) + 1 - want))


def _ranges(pos) -> str:
    return sm._ranges(sorted(int(x) for x in pos))


def make_fragments(m, info: dict | None = None, pae: np.ndarray | None = None, pae_index=None, plddt=...,
                   plddt_min: float = 70.0, pae_cutoff: float = 5.0, pae_power: float = 1.0, resolution: float | None = None,
                   min_residues: int = 25, name: str = "") -> dict:
    """Fragments of a model already on its query (to_query): {fragments, dropped, removed_low, method}. pae: the
    prediction's PAE matrix, pae_index: its row for each residue of m (default: the residue's place in the original
    chain, info["rows"] - AlphaFold DB's matrices are in that order); plddt per residue (not given: info's, the input's
    CA B factors; None: no pLDDT - a deposited structure's B factors are not one - no trimming)."""
    res = residues(m)
    n = len(res)
    if plddt is ...:                                    # not given: info's (an AlphaFold model's CA B factors)
        plddt = (info or {}).get("plddt")
    pl = np.asarray(plddt, np.float64) if plddt is not None else None
    if pl is not None and len(pl) and 0 < pl.max() <= 1.0:   # pLDDT as 0 - 1 (ESMFold): on AlphaFold's 0 - 100
        pl = pl * 100.0
    keep = confident(pl, plddt_min) if pl is not None else np.ones(n, bool)
    removed_low = [int(r["num"]) for r, k in zip(res, keep) if not k]
    idx = np.flatnonzero(keep)
    method = "pae"
    if pae is not None and len(idx):
        rows = np.asarray(pae_index if pae_index is not None else (info or {}).get("rows", []), int)
        if len(rows) != n or rows.min() < 0 or rows.max() >= len(pae):
            raise ValueError(f"the PAE matrix ({len(pae)} residues) does not match the model ({n} residues)")
        lab = pae_domains(pae, rows[idx], pae_cutoff, pae_power, resolution)
    else:
        method = "structure"
        ca = np.asarray(m.xyz)[[r["ca"] for r in res]][idx]
        lab = structural_split(ca) if len(idx) else np.zeros(0, int)
    frags, dropped = [], []
    from . import modelval as mv
    for k in range(int(lab.max()) + 1 if len(lab) else 0):
        sel = idx[lab == k]
        pos = [int(res[i]["num"]) for i in sel]
        if len(sel) < min_residues:
            dropped.append(dict(residues=len(sel), ranges=_ranges(pos), why=f"fewer than {min_residues} residues"))
            continue
        rows_ = np.concatenate([res[i]["rows"] for i in sel])
        fm = mv.subset(m, np.sort(rows_))
        if pl is not None:
            per = {res[i]["num"]: pl[i] for i in sel}
            fm.b = plddt_to_b([per[x] for x in np.asarray(fm.resseq).astype(str)]).astype(np.float32)
        pm = None
        if pae is not None and len(sel) > 1:
            rr = rows[sel]
            pm = float(np.asarray(pae)[np.ix_(rr, rr)].mean())
        frags.append(dict(name=f"{name}{'/' if name else ''}{len(frags) + 1}", residues=np.array(pos, int),
                          ranges=_ranges(pos), n_res=int(len(sel)), model=fm,
                          plddt_mean=None if pl is None else round(float(pl[sel].mean()), 1),
                          pae_mean=None if pm is None else round(pm, 2)))
    return dict(fragments=frags, dropped=dropped, removed_low=_ranges(removed_low), n_removed_low=len(removed_low),
                method=method)
