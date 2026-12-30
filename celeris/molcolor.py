# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Colour schemes of atomic models computed on the server (the Studio, studio.py): hydropathy, electrostatic potential at
the molecular surface and sequence conservation from a multiple sequence alignment. Pure numpy; nothing is sent
anywhere.

- Hydrophobicity: the Kyte-Doolittle hydropathy scale (Kyte & Doolittle 1982), -4.5 (Arg) .. 4.5 (Ile).
- Coulombic potential: phi(p) = sum_i 332.0636 q_i / (eps(r_i) r_i) kcal/(mol e) with the distance-dependent
  dielectric eps(r) = 4 r (r in A), reported in kT/e at 298.15 K (1 kT/e = 0.5925 kcal/(mol e)). Charges: formal
  charges of the ionisable groups (`formal_charges`): Asp / Glu -1 shared by the carboxyl oxygens, Lys +1 on NZ, Arg
  +1 shared by NH1 / NH2, His 0 (or +0.5 with his=0.5), chain termini +1 / -1 only where evidently free (an N-terminus
  with H1-H3 or numbered 1 or lower, a C-terminus with OXT, neither bonded to a cap), nucleic acid phosphates -1, common ions their charge (FE: Fe3+, FE2: Fe2+); other ligands
  none. The potential is evaluated at points 1.4 A outside the molecular surface.
- Conservation: Shannon entropy of each alignment column (Shannon 1948) with position-based sequence weights (Henikoff
  & Henikoff 1994), the entropy-based measure of AL2CO (Pei & Grishin 2001) with position-based weights rather than its
  independent counts: conservation = 1 - H / ln(K), K = 20 amino acids (4 nucleotides), in 0 (every residue type
  equally often) .. 1 (one residue type); unknown residues (X, B, Z, N ...) count as gaps, and columns with more than
  half of the weight in gaps get none. The model chain's sequence is aligned to the alignment's reference row (the first
  sequence unless another is named) by a global alignment (Needleman & Wunsch 1970; BLOSUM62, a gap 4).
"""
from __future__ import annotations

import math
import re

import numpy as np

# ---------------------------------------------------------------------------------------------- hydropathy
KYTE_DOOLITTLE = {"ILE": 4.5, "VAL": 4.2, "LEU": 3.8, "PHE": 2.8, "CYS": 2.5, "MET": 1.9, "ALA": 1.8, "GLY": -0.4,
                  "THR": -0.7, "SER": -0.8, "TRP": -0.9, "TYR": -1.3, "PRO": -1.6, "HIS": -3.2, "GLU": -3.5,
                  "GLN": -3.5, "ASP": -3.5, "ASN": -3.5, "LYS": -3.9, "ARG": -4.5}
HYDRO_RANGE = (-4.5, 4.5)

# ---------------------------------------------------------------------------------------------- charges, potential
COULOMB = 332.0636                 # kcal A / (mol e^2)
KT_KCAL = 0.0019872043 * 298.15    # kT at 298.15 K, kcal/mol (0.5925)
SURFACE_OFFSET = 1.4               # A outside the surface where the potential is evaluated
COULOMBIC_RANGE = (-10.0, 10.0)    # kT/e: red at -10, white at 0, blue at +10 (the default key)
ION_CHARGES = {"MG": 2, "CA": 2, "ZN": 2, "MN": 2, "FE2": 2, "FE": 3, "CO": 2, "NI": 2, "CU": 2, "CD": 2, "SR": 2,
               "BA": 2, "NA": 1, "K": 1, "LI": 1, "RB": 1, "CS": 1, "CL": -1, "BR": -1, "IOD": -1, "F": -1}
SIDE_CHARGES = {("ASP", "OD1"): -0.5, ("ASP", "OD2"): -0.5, ("GLU", "OE1"): -0.5, ("GLU", "OE2"): -0.5,
                ("LYS", "NZ"): 1.0, ("ARG", "NH1"): 0.5, ("ARG", "NH2"): 0.5}
PHOSPHATE = ("OP1", "OP2", "O1P", "O2P")
AMINO = set(KYTE_DOOLITTLE) | {"MSE", "SEC", "PYL"}
NUCLEIC = {"A", "C", "G", "U", "T", "DA", "DC", "DG", "DT", "DU", "I", "DI"}


CAPS = {"ACE", "FOR", "NH2", "NME", "NMA", "NHE"}   # terminal caps: the terminus they close is not charged
PEPTIDE_BOND = 1.75                                  # A: C - N closer than this are bonded (a cap, a preceding residue)


def formal_charges(resname, name, chain, resseq, his: float = 0.0, xyz=None) -> np.ndarray:
    """A formal charge per atom (e) from residue and atom names (see the module's text). Termini of each protein chain
    (in file order): the first residue's N +1 only when it is evidently the chain's own start - it has its amine
    hydrogens (H1 / H2 / H3) or is numbered 1 or lower - and nothing is bonded to it (C - N under 1.75 A, with xyz: a
    cap such as ACE, named or not; without xyz: the residue just before it is a cap); the last residue's carboxylate -1
    (O and OXT -0.5 each) only when the model has its OXT atom and nothing is bonded to its C (NME, NH2). A chain
    that starts later or ends without OXT is taken as cut short (a truncated model, a missing tail) and left neutral.
    Ligands other than the ions in ION_CHARGES carry no charge."""
    import pandas as pd

    def factor(v, upper=False):                     # (codes, distinct values: a hash table, not a sort of strings)
        codes, u = pd.factorize(np.asarray(v).astype(str), sort=True)
        u = np.asarray(u).astype(str)
        return codes.astype(np.int64), (np.char.upper(np.char.strip(u)) if upper else u)
    rc, ru = factor(resname, True)
    ac, au = factor(name, True)
    rn, an = ru[rc], au[ac]
    cinv, cnames = factor(chain)
    sc, su = factor(resseq)
    rs = su[sc]
    X = None if xyz is None else np.asarray(xyz, np.float64)
    n = len(rn)
    q = np.zeros(n, np.float64)
    if not n:
        return q
    # side chains and phosphates: per distinct (residue, atom) name pair, then spread to the atoms (a Python loop over
    # every atom took seconds on a 2.4-million-atom capsid)
    pk, inv = np.unique(rc * len(au) + ac, return_inverse=True)
    per = np.zeros(len(pk), np.float64)
    for k, code in enumerate(pk.tolist()):
        r, a = str(ru[code // len(au)]), str(au[code % len(au)])
        v = SIDE_CHARGES.get((r, a))
        if v is not None:
            per[k] = v
        elif r == "HIS" and a in ("ND1", "NE2"):
            per[k] = his / 2.0
        elif r in NUCLEIC and a in PHOSPHATE:
            per[k] = -0.5
    q[:] = per[inv.reshape(-1)]
    # single-atom ion residues
    _, first, kinv, counts = np.unique(cinv * len(su) + sc, return_index=True, return_inverse=True, return_counts=True)
    kid = kinv.reshape(-1)                            # (each atom's residue as a number: comparisons by integer)
    for f in first[counts == 1]:
        if rn[f] in ION_CHARGES:
            q[f] = ION_CHARGES[rn[f]]
    # protein termini, per chain in file order
    prot = np.isin(ru, list(AMINO))[rc]
    caps = np.isin(ru, list(CAPS))[rc]
    trees = {}                                       # atom name -> (its atoms, a k-d tree of their places)

    def closed(i, names, neighbour):
        """Atom i (a terminal N or C) bonded to another residue: with coordinates, an atom of that name in another
        residue within a peptide bond's length (a cap, named or not, or a preceding / following residue); without
        them, the residue next to it in the file (neighbour: its atoms) is a cap."""
        if X is None:
            return bool(len(neighbour)) and bool(caps[neighbour].all())
        nm = tuple(names)
        if nm not in trees:
            from scipy.spatial import cKDTree
            w = np.flatnonzero(np.isin(au, list(names))[ac] & np.isfinite(X).all(1))     # (a NaN place bonds nothing)
            trees[nm] = (w, cKDTree(X[w]) if len(w) else None)
        w, t = trees[nm]
        if t is None or not np.isfinite(X[i]).all():
            return False
        near = w[np.asarray(t.query_ball_point(X[i], PEPTIDE_BOND), int)]
        near = near[kid[near] != kid[i]]
        return bool(len(near)) and bool((((X[near] - X[i]) ** 2).sum(-1) < PEPTIDE_BOND ** 2).any())

    def number(s):
        m = re.match(r"\s*(-?\d+)", s)
        return int(m.group(1)) if m else None
    # each chain's atoms in file order (one stable sort; a pass over every atom per chain was minutes on 1,356 chains)
    order = np.argsort(cinv, kind="stable")
    bounds = np.searchsorted(cinv[order], np.arange(len(cnames) + 1))
    for c in pd.unique(cinv[prot]).tolist():        # (the chains in file order of their first amino acid)
        inchain = order[bounds[c]:bounds[c + 1]]
        idx = inchain[prot[inchain]]
        if not len(idx):
            continue
        r0, r1 = kid[idx[0]], kid[idx[-1]]
        at0, at1 = idx[kid[idx] == r0], idx[kid[idx] == r1]
        before = inchain[inchain < at0[0]]
        after = inchain[inchain > at1[-1]]
        prev = before[kid[before] == kid[before[-1]]] if len(before) else before       # (the residue just before)
        nxt = after[kid[after] == kid[after[0]]] if len(after) else after
        # N-terminus: evidently the chain's own start (its amine hydrogens H1 / H2 / H3, or numbered 1 or lower: a
        # construct's own numbering from 1, a tag before it), and not closed; a chain whose model starts later is
        # taken as cut short and left neutral
        nn = at0[an[at0] == "N"]
        start = bool(np.isin(an[at0], ("H1", "H2", "H3")).any()) or (number(rs[at0[0]]) is not None and number(rs[at0[0]]) <= 1)
        if len(nn) and start and not closed(nn[0], ("C",), prev):
            q[nn[0]] += 1.0
        # C-terminus: the model has its terminal oxygen OXT, and no cap or residue is bonded to its C
        oxt, o, cc = at1[an[at1] == "OXT"], at1[an[at1] == "O"], at1[an[at1] == "C"]
        if len(oxt) and len(o) and not (len(cc) and closed(cc[0], ("N",), nxt)):
            q[oxt[0]] += -0.5
            q[o[0]] += -0.5
    return q


def coulombic(points, xyz, q, chunk: int = 4096) -> np.ndarray:
    """The potential (kT/e) at points (m, 3) A of charges q (e) at xyz (n, 3) A: Coulomb's law with eps = 4 r, i.e.
    332.0636 q / (4 r^2) kcal/(mol e) per charge (r at least 0.5 A), / kT at 298.15 K."""
    P = np.asarray(points, np.float64).reshape(-1, 3)
    keep = np.abs(np.asarray(q, float)) > 0
    X = np.asarray(xyz, np.float64)[keep]
    Q = np.asarray(q, np.float64)[keep]
    out = np.zeros(len(P), np.float64)
    if not len(Q):
        return out
    # both sets about the charges' centroid (|p|^2 + |x|^2 - 2 p.x loses digits far from the origin), then squared
    # distances as that sum (one (k, n) array a chunk, ~2 M pairs: 16 MB; no (k, n, 3) temporary)
    c0 = X.mean(0)
    X = X - c0
    P = P - c0
    step = max(1, int(chunk * 500 // max(len(Q), 1)))
    X2 = (X ** 2).sum(-1)
    for a in range(0, len(P), step):
        p = P[a:a + step]
        d2 = p @ (-2.0 * X.T)
        d2 += (p ** 2).sum(-1)[:, None]
        d2 += X2[None]
        np.maximum(d2, 0.25, out=d2)
        out[a:a + step] = (Q[None] / d2).sum(-1)
    return out * COULOMB / 4.0 / KT_KCAL


def surface_points(vol: np.ndarray, level: float, apix: float, origin, cells: int = 128, chunk: int = 50_000):
    """Where the potential is evaluated for a surface map (n, n, n z y x; origin x y z A): a grid of at most `cells`
    across over the map's box; for each cell next to the level surface, the surface itself is found along the
    density's gradient through the cell's centre (the crossing from inside to outside nearest the centre, sampled over
    two cells each way and refined by bisection on the trilinear map), its normal there, and the point SURFACE_OFFSET A
    outside it. Cells with no crossing (or no gradient: a flat or stationary spot) are left out. Returns (the cells
    kept (m, m, m), points (k, 3) x y z A)."""
    from scipy import ndimage
    vol = np.asarray(vol, np.float32)
    n = np.array(vol.shape[::-1])                       # (x, y, z)
    m = np.minimum(n, int(cells))
    # cell centres in file voxels (x, y, z): j -> (j + 0.5) n / m - 0.5 (the cells cover the map's box exactly); the
    # map sampled there a z-plane of cells at a time (no coordinate array of every cell)
    axes = [((np.arange(m[d]) + 0.5) * n[d] / m[d] - 0.5).astype(np.float32) for d in range(3)]
    yy, xx = np.meshgrid(axes[1], axes[0], indexing="ij")
    v = np.empty((m[2], m[1], m[0]), np.float32)
    for kz, z in enumerate(axes[2]):
        v[kz] = ndimage.map_coordinates(vol, np.stack([np.full_like(yy, z), yy, xx]), order=1, mode="nearest")
    above = v >= level
    del v
    cube = np.ones((3, 3, 3), bool)                     # (26 neighbours: cells on a diagonal of the surface too)
    shell = ndimage.binary_dilation(above, cube) & ~ndimage.binary_erosion(above, cube)
    del above

    def f_at(p):                                         # p (k, 3) x y z voxels -> the trilinear map
        return ndimage.map_coordinates(vol, np.stack([p[:, 2], p[:, 1], p[:, 0]]), order=1, mode="nearest")

    def grad_at(p):                                      # central differences of the trilinear map (no gradient volumes)
        out = np.empty_like(p)
        for d in range(3):
            e = np.zeros(3, np.float32)
            e[d] = 0.5
            out[:, d] = f_at(p + e) - f_at(p - e)
        return out
    cell = float(n.max()) / float(m.max())               # a cell in voxels
    ts = np.linspace(-2 * cell, 2 * cell, 17).astype(np.float32)
    mid = 0.5 * (ts[:-1] + ts[1:])
    tiny = 1e-6 * max(1.0, abs(float(vol.max())), abs(float(vol.min())))    # (no full-volume temporary)
    idx = np.flatnonzero(shell.ravel())
    keep = np.zeros(shell.size, bool)
    pts = []
    for a in range(0, len(idx), chunk):                  # (memory: a chunk of cells at a time, float32)
        ci = idx[a:a + chunk]
        kz, rem = np.divmod(ci, m[1] * m[0])
        ky, kx = np.divmod(rem, m[0])
        p0 = np.stack([axes[0][kx], axes[1][ky], axes[2][kz]], -1)
        g = grad_at(p0)
        gn = np.sqrt((g ** 2).sum(-1))
        ok = gn > tiny
        out_dir = np.zeros_like(g)
        out_dir[ok] = -g[ok] / gn[ok, None]             # (density falls outward)
        F = np.empty((len(ci), len(ts)), bool)           # inside along the line, one sample of the line at a time
        for j, t in enumerate(ts):
            F[:, j] = f_at(p0 + t * out_dir) >= level
        cross = F[:, :-1] & ~F[:, 1:]                    # inside -> outside between ts[i] and ts[i + 1]
        dist = np.where(cross, np.abs(mid)[None, :], np.inf)
        k = np.argmin(dist, 1)
        ok &= np.isfinite(dist[np.arange(len(k)), k])
        lo, hi = ts[k].copy(), ts[k + 1].copy()
        for _ in range(12):                              # bisection: f(lo) >= level > f(hi)
            t = 0.5 * (lo + hi)
            inside = f_at(p0 + t[:, None] * out_dir) >= level
            lo, hi = np.where(inside, t, lo), np.where(inside, hi, t)
        ps = p0 + (0.5 * (lo + hi))[:, None] * out_dir   # on the surface (voxels)
        g2 = grad_at(ps)
        g2n = np.sqrt((g2 ** 2).sum(-1))
        normal = np.where((g2n > 1e-9)[:, None], -g2 / np.maximum(g2n, 1e-12)[:, None], out_dir)
        keep[ci[ok]] = True
        pts.append(np.asarray(origin, float) + apix * ps[ok].astype(np.float64) + SURFACE_OFFSET * normal[ok].astype(np.float64))
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    return keep.reshape(shell.shape), pts


def fill_nearest(shell: np.ndarray, values: np.ndarray) -> np.ndarray:
    """A grid with the shell's values and every other cell the value of its nearest shell cell."""
    from scipy import ndimage
    grid = np.zeros(shell.shape, np.float64)
    grid[shell] = values
    if shell.all() or not shell.any():
        return grid
    idx = ndimage.distance_transform_edt(~shell, return_distances=False, return_indices=True)
    return grid[tuple(idx)]


# ---------------------------------------------------------------------------------------------- alignments
GAPS = set("-.")
ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
       "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O",
       "A": "A", "C": "C", "G": "G", "U": "U", "T": "T", "DA": "A", "DC": "C", "DG": "G", "DT": "T", "DU": "U"}
MAX_ALIGNMENT_BYTES = 50_000_000
MAX_SEQUENCES = 200_000
MAX_CELLS = 50_000_000             # rows x columns of an alignment (one byte each in the conservation's matrix)
MAX_REFERENCE = 50_000             # residues of the first sequence (the row the model's chains are aligned to)
MAX_DP = 25_000_000                # chain x reference residues of one chain's alignment (int32 matrices: ~200 MB at most)
PROTEIN = "ACDEFGHIKLMNPQRSTVWY"   # the residue types of an amino acid column; anything else (X, B, Z, J, U, O): unknown
NUCLEOTIDES = "ACGTU"              # of a nucleic acid column (T and U one type); N and other codes: unknown
FORMATS = {".a3m": "a3m", ".fasta": "fasta", ".fa": "fasta", ".faa": "fasta", ".fas": "fasta", ".aln": "fasta",
           ".sto": "stockholm", ".stockholm": "stockholm", ".stk": "stockholm", ".clustal": "clustal", ".clw": "clustal"}
CLUSTAL_HEADS = ("CLUSTAL", "MUSCLE", "PROBCONS", "T-COFFEE", "KALIGN")   # (a Clustal file's first word; .aln files are
                                                                          # read as Clustal when they start so)


def format_of(filename: str) -> str | None:
    """An alignment file's format from its extension (None: say it, or let the text decide)."""
    import os
    return FORMATS.get(os.path.splitext(str(filename or "").lower())[1])


def parse_alignment(text: str, fmt: str | None = None) -> tuple:
    """FASTA (aligned), A3M, Stockholm or Clustal text -> (format, [(name, aligned sequence)]): every row the same
    length, upper case, gaps '-'. fmt: 'fasta' (lower-case letters are residues), 'a3m' (lower-case letters are
    insertions relative to the first row and are dropped), 'stockholm' or 'clustal' (blocks of 'name sequence [count]'
    lines after a CLUSTAL header; the conservation lines left out); None: Stockholm and Clustal by their header, else
    aligned FASTA when every row has the same length, else A3M when the rows agree without their lower-case letters.
    Every row is read."""
    if len(text) > MAX_ALIGNMENT_BYTES:
        raise ValueError(f"the alignment is larger than {MAX_ALIGNMENT_BYTES // 1_000_000} MB")
    if fmt not in (None, "fasta", "a3m", "stockholm", "clustal"):
        raise ValueError(f"alignment format {fmt!r}: fasta, a3m, stockholm or clustal")
    lines = text.replace("\r", "").split("\n")
    head = next((x for x in lines if x.strip()), "")
    rows: list = []
    if head.split()[:1] and head.split()[0].upper().startswith(CLUSTAL_HEADS) and fmt != "stockholm" or fmt == "clustal":
        if not (head.split()[:1] and head.split()[0].upper().startswith(CLUSTAL_HEADS)):
            raise ValueError("not a Clustal file: it starts with a 'CLUSTAL' header line")
        fmt, seqs = "clustal", {}
        for x in lines[lines.index(head) + 1:]:
            if not x.strip() or x[0] in " \t*:.":        # (blank lines, the conservation line under each block)
                continue
            parts = x.split()
            if len(parts) not in (2, 3) or (len(parts) == 3 and not parts[2].isdigit()):
                raise ValueError(f"Clustal line not 'name sequence [count]': {x.strip()[:60]!r}")
            seqs[parts[0]] = seqs.get(parts[0], "") + parts[1]
        rows = list(seqs.items())
    elif head.startswith("# STOCKHOLM") or fmt == "stockholm":
        if not head.startswith("# STOCKHOLM"):
            raise ValueError("not a Stockholm file: it starts with '# STOCKHOLM 1.0'")
        fmt, seqs = "stockholm", {}
        for k, x in enumerate(lines):
            s = x.strip()
            if s == "//":                                # the record's end: one alignment a file
                if any(y.strip() for y in lines[k + 1:]):
                    raise ValueError("the Stockholm file holds more than one alignment (records ended by '//'): give "
                                     "one alignment")
                break
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) != 2:
                raise ValueError(f"Stockholm line not 'name sequence': {s[:60]!r}")
            seqs[parts[0]] = seqs.get(parts[0], "") + parts[1]
        rows = list(seqs.items())
    elif head.startswith(">"):
        name, buf = None, []
        for x in lines:
            if x.startswith(">"):
                if name is not None:
                    rows.append((name, "".join(buf)))
                name, buf = x[1:].strip() or f"seq{len(rows) + 1}", []
            elif x.strip() and not x.startswith("#"):
                buf.append(x.strip())
        if name is not None:
            rows.append((name, "".join(buf)))
        rows = [(nm, re.sub(r"\s+", "", s)) for nm, s in rows]
        if fmt is None:
            fmt = "fasta" if len({len(s) for _, s in rows}) <= 1 else "a3m"
    else:
        raise ValueError("not an alignment: FASTA / A3M rows start with '>', Stockholm with '# STOCKHOLM 1.0', "
                         "Clustal with a 'CLUSTAL' line")
    if not rows:
        raise ValueError("the alignment has no sequences")
    if len(rows) > MAX_SEQUENCES:
        raise ValueError(f"the alignment has {len(rows):,} sequences, more than {MAX_SEQUENCES:,}")
    out = []
    for nm, s in rows:
        s = re.sub(r"\s+", "", s)
        if fmt == "a3m":
            s = "".join(c for c in s if not c.islower() and c != ".")
        s = s.upper().replace(".", "-").replace("*", "")
        if not re.fullmatch(r"[A-Z\-]*", s):
            bad = sorted(set(re.sub(r"[A-Z\-]", "", s)))[:5]
            raise ValueError(f"sequence {nm!r}: characters that are not residues or gaps ({''.join(bad)!r})")
        out.append((nm[:80], s))
    L = {len(s) for _, s in out}
    if len(L) != 1:
        raise ValueError(f"the rows have different lengths ({min(L)} .. {max(L)}): not an alignment "
                         "(A3M insertions are lower case; FASTA rows must be aligned with '-')")
    cols = L.pop()
    if not cols:
        raise ValueError("the alignment's rows are empty")
    if cols * len(out) > MAX_CELLS:
        raise ValueError(f"the alignment has {len(out):,} sequences x {cols:,} columns, more than "
                         f"{MAX_CELLS // 1_000_000} million residues and gaps")
    ref = len(out[0][1].replace("-", ""))
    if ref > MAX_REFERENCE:
        raise ValueError(f"the first sequence has {ref:,} residues, more than {MAX_REFERENCE:,}")
    return fmt, out


def _codes(rows, nucleic: bool | None = None) -> tuple:
    """The rows as a uint8 matrix (n, L) of residue types (0: gap or unknown, 1..K) and K."""
    A = np.frombuffer("".join(s for _, s in rows).encode("ascii"), np.uint8).reshape(len(rows), -1)
    nuc = is_nucleic(rows) if nucleic is None else nucleic
    alpha = NUCLEOTIDES if nuc else PROTEIN
    lut = np.zeros(256, np.uint8)
    for k, c in enumerate(alpha, 1):
        lut[ord(c)] = k
    if nuc:
        lut[ord("U")] = lut[ord("T")]                    # (T and U: one type)
    return lut[A], (4 if nuc else 20)


def is_nucleic(rows) -> bool:
    """A nucleic acid alignment: at least 90 % of its letters (gaps left out) are A, C, G, T, U or N (so IUPAC codes
    such as R and Y in a nucleotide alignment do not make it a protein one)."""
    counts = np.bincount(np.frombuffer("".join(s for _, s in rows).encode("ascii"), np.uint8), minlength=256)
    letters = counts.sum() - counts[ord("-")]
    nuc = sum(int(counts[ord(c)]) for c in "ACGTUN")
    return bool(letters) and nuc >= 0.9 * letters


IUPAC_NUCLEOTIDES = set("ACGTUNRYKMSWBDHV")


def alphabet_of(rows, chain_nucleic: bool | None = None) -> bool:
    """Whether to read an alignment as nucleic acids: by its letters (is_nucleic), or - when every letter is a
    nucleotide or an IUPAC ambiguity code (so a short alignment rich in N, R, Y ... is not taken for a protein one) -
    by the model chain it is matched to."""
    if is_nucleic(rows):
        return True
    if chain_nucleic:
        seen = set().union(*(set(s) for _, s in rows)) - {"-"}
        return bool(seen) and seen <= IUPAC_NUCLEOTIDES
    return False


def known_letters(nucleic: bool) -> set:
    """The residue types of an alphabet: anything else (X, B, Z, J, O, U in proteins; N, R, Y ... in nucleic acids) is
    unknown - a gap in the conservation, never an identity."""
    return set(NUCLEOTIDES) if nucleic else set(PROTEIN)


def henikoff_weights(rows, codes=None) -> np.ndarray:
    """Position-based sequence weights (Henikoff & Henikoff 1994): per column 1 / (types in the column x sequences
    of this type), summed over columns, normalised to sum 1. Gaps and unknown residues count as one type."""
    A = _codes(rows)[0] if codes is None else codes
    n, L = A.shape
    w = np.zeros(n)
    for j in range(L):
        col = A[:, j]
        cnt = np.bincount(col, minlength=256)
        w += 1.0 / (np.count_nonzero(cnt) * cnt[col])
    s = w.sum()
    return w / s if s > 0 else np.full(n, 1.0 / n)


def column_conservation(rows, max_gap: float = 0.5, nucleic: bool | None = None) -> np.ndarray:
    """Per column: 1 - H / ln(K) of the weighted residue frequencies, K = 20 amino acids (4 nucleotides). Gaps and
    unknown residues (X, B, Z, N ...) are left out of H and count as gaps; NaN where they hold more than max_gap of
    the weight."""
    A, K = _codes(rows, nucleic)
    w = henikoff_weights(rows, A)
    out = np.full(A.shape[1], np.nan)
    for j in range(A.shape[1]):
        col = A[:, j]
        known = col > 0
        if w[~known].sum() > max_gap:
            continue
        p = np.bincount(col[known], weights=w[known], minlength=K + 1)[1:]
        p = p[p > 0] / p.sum()
        H = float(-(p * np.log(p)).sum())
        out[j] = max(0.0, 1.0 - H / math.log(K))
    return out


# BLOSUM62 (Henikoff & Henikoff 1992), the 20 amino acids
_B62_ORDER = "ARNDCQEGHILKMFPSTWYV"
_B62 = """4 -1 -2 -2 0 -1 -1 0 -2 -1 -1 -1 -1 -2 -1 1 0 -3 -2 0
-1 5 0 -2 -3 1 0 -2 0 -3 -2 2 -1 -3 -2 -1 -1 -3 -2 -3
-2 0 6 1 -3 0 0 0 1 -3 -3 0 -2 -3 -2 1 0 -4 -2 -3
-2 -2 1 6 -3 0 2 -1 -1 -3 -4 -1 -3 -3 -1 0 -1 -4 -3 -3
0 -3 -3 -3 9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1 1 0 0 -3 5 2 -2 0 -3 -2 1 0 -3 -1 0 -1 -2 -1 -2
-1 0 0 2 -4 2 5 -2 0 -3 -3 1 -2 -3 -1 0 -1 -3 -2 -2
0 -2 0 -1 -3 -2 -2 6 -2 -4 -4 -2 -3 -3 -2 0 -2 -2 -3 -3
-2 0 1 -1 -3 0 0 -2 8 -3 -3 -1 -2 -1 -2 -1 -2 -2 2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3 4 2 -3 1 0 -3 -2 -1 -3 -1 3
-1 -2 -3 -4 -1 -2 -3 -4 -3 2 4 -2 2 0 -3 -2 -1 -2 -1 1
-1 2 0 -1 -3 1 1 -2 -1 -3 -2 5 -1 -3 -1 0 -1 -3 -2 -2
-1 -1 -2 -3 -1 0 -2 -3 -2 1 2 -1 5 0 -2 -1 -1 -1 -1 1
-2 -3 -3 -3 -2 -3 -3 -3 -1 0 0 -3 0 6 -4 -2 -2 1 3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4 7 -1 -1 -4 -3 -2
1 -1 1 0 -1 0 0 0 -1 -2 -2 0 -1 -2 -1 4 1 -3 -2 -2
0 -1 0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1 1 5 -2 -2 0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1 1 -4 -3 -2 11 2 -3
-2 -2 -2 -3 -2 -1 -2 -3 2 -1 -1 -2 -1 3 -3 -2 -2 2 7 -1
0 -3 -3 -3 -1 -2 -2 -3 -3 3 1 -2 1 -1 -2 -2 0 -3 -1 4"""
_B62M = np.array([[int(x) for x in r.split()] for r in _B62.split("\n")], np.int32)


def _score_row(c: str, ib: np.ndarray, b_arr: np.ndarray, nucleic: bool = False) -> np.ndarray:
    """The scores of one residue c of the first sequence against every residue of the second (int32). Amino acids:
    BLOSUM62 (-1 against or for an unknown letter: X, B, Z ...). Nucleotides: +5 for the same base (T and U one),
    -1 otherwise and for unknown letters (N, R, Y ...)."""
    if nucleic:
        cu = "T" if c == "U" else c
        bb = np.where(b_arr == ord("U"), ord("T"), b_arr)
        return np.where((bb == ord(cu)) & (cu in "ACGT"), 5, -1).astype(np.int32)
    ia = _B62_ORDER.find(c)
    if ia < 0:
        return np.full(len(ib), -1, np.int32)
    return np.where(ib >= 0, _B62M[ia][np.maximum(ib, 0)], -1).astype(np.int32)


def global_align(a: str, b: str, gap: int = 4, nucleic: bool = False) -> np.ndarray:
    """Needleman-Wunsch (linear gap penalty, free end gaps): for each position of a, the position of b it is aligned to
    (-1: none). Score: BLOSUM62 for amino acids, +5 / -1 identity otherwise. The score matrix is int32 and built a
    row at a time; at most MAX_DP cells (len(a) x len(b))."""
    n, m = len(a), len(b)
    if not n or not m:
        return np.full(n, -1)
    if n * m > MAX_DP:
        raise ValueError(f"a chain of {n:,} residues against a first sequence of {m:,}: more than "
                         f"{MAX_DP // 1_000_000} million alignment cells")
    ib = np.array([_B62_ORDER.find(c) for c in b])
    b_arr = np.frombuffer(b.encode("ascii", "replace"), np.uint8)
    H = np.zeros((n + 1, m + 1), np.int32)               # (row 0 and column 0 zero: leading gaps free)
    j = np.arange(m + 1, dtype=np.int32)
    T = np.empty(m + 1, np.int32)
    rows = []
    for i in range(1, n + 1):
        S = _score_row(a[i - 1], ib, b_arr, nucleic)
        rows.append(S)
        T[0] = 0
        T[1:] = np.maximum(H[i - 1, :-1] + S, H[i - 1, 1:] - gap)
        H[i] = np.maximum.accumulate(T + gap * j) - gap * j     # max over k <= j of T[k] - gap (j - k)
        H[i, 0] = 0
    i, jj = n, int(np.argmax(H[n]))              # trailing gaps free: the best end on the last row or column
    if H[:, m].max() > H[n, jj]:
        i, jj = int(np.argmax(H[:, m])), m
    out = np.full(n, -1)
    while i > 0 and jj > 0:
        h = H[i, jj]
        if h == H[i - 1, jj - 1] + rows[i - 1][jj - 1]:
            out[i - 1] = jj - 1
            i, jj = i - 1, jj - 1
        elif h == H[i - 1, jj] - gap:
            i -= 1
        else:
            jj -= 1
    return out


def residue_conservation(chain_seq: str, rows, reference: int = 0, cons: np.ndarray | None = None,
                         nucleic: bool | None = None) -> tuple:
    """Per residue of a model chain's sequence (one-letter): the conservation of the alignment column its reference-row
    residue is in (NaN: not aligned, or a gappy column), and the identity over the aligned residues (unknown letters
    never identical)."""
    ref = rows[reference][1]
    cols = np.array([j for j, c in enumerate(ref) if c != "-"])
    refseq = "".join(c for c in ref if c != "-")
    nucleic = is_nucleic(rows) if nucleic is None else nucleic
    cons = column_conservation(rows, nucleic=nucleic) if cons is None else cons
    pos = global_align(chain_seq, refseq, nucleic=nucleic)
    out = np.full(len(chain_seq), np.nan)
    ok = pos >= 0
    out[ok] = cons[cols[pos[ok]]]
    known = known_letters(nucleic)                       # (the alignment's alphabet: an unknown letter never counts)
    tu = (lambda x: "T" if x == "U" else x) if nucleic else (lambda x: x)   # noqa: E731
    same = sum(1 for i in np.nonzero(ok)[0] if tu(chain_seq[i]) == tu(refseq[pos[i]]) and chain_seq[i] in known)
    ident = same / max(int(ok.sum()), 1)
    return out, ident, int(ok.sum())
