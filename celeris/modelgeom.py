# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Model geometry that needs no external library: residues and chains, backbone dihedrals, Ramachandran regions,
backbone bond lengths and angles against ideal values, clashes, cis peptides, missing atoms and residues.

    g = geometry(model)            # dict: summary numbers + per-residue arrays (phi, psi, rama class, outliers ...)

Ramachandran: six Top8000 classes and periodic percentile interpolation, shared with restraints.py's validation.

Bonds and angles: the backbone and C-beta (N-CA, CA-C, C-O, C-N peptide, CA-CB; N-CA-C, CA-C-O, CA-C-N, O-C-N,
C-N-CA, N-CA-CB, C-CA-CB) against Engh & Huber (2006; International Tables Vol. F, 18.3), Gly and Pro with their own
values where the table above has them (a proline after a cis peptide: its own C-N-CA); an outlier deviates by more than 4 sigma (MolProbity's threshold). Side-chain bonds beyond C-beta are not
checked.

Clashes: MolProbity's all-atom clashscore (`clashes`: hydrogens placed as Reduce places them, contacts by Probe's
rules, both in modelh.py; a clash = two atoms overlapping by >= 0.4 A that are not bonded neighbours and not a
hydrogen bond; clashscore = clashes per 1000 atoms, hydrogens counted, waters not). On 26 deposited entries (0.48 -
4.2 A, X-ray and cryo-EM, every conformer) it reads the wwPDB validation report's clashscore with r 0.992 (Spearman
0.997), median difference 0.00, median absolute difference 0.06, 23 of 26 within 1.0 (scripts/clashscore_vs_wwpdb.py:
MEASURED, with the three that differ and why); the heavy-atom count reported before read r 0.946, Spearman 0.65,
median absolute difference 4.5, 7 of 26 within 1.0. `heavy_contacts` is the quick rule for
coordinates that change every frame (the editor's "too close" lines, web/modelgeom.js environment): heavy-atom pairs
overlapping by >= 0.4 A with Probe's radii (O 1.40, carbonyl C 1.65), not within three bonds, N / O pairs only below
2.2 A (hydrogen bonds). It is not a clashscore: most of MolProbity's clashes involve a hydrogen, so it finds a part of
them (and is never called a clash score); with Bondi radii (O 1.52) it had counted the backbone O(i) ... C(i+1)
contact of ordinary tight turns, which MolProbity does not (1EJG at 0.54 A: 5 "clashes", score 15.3, all of that
pair, against MolProbity's 0 - 1).

cis peptides: omega = CA(i)-C(i)-N(i+1)-CA(i+1) within 30 deg of 0 (cis), 30-150 deg twisted; cis before a Pro is
common, elsewhere rare (~0.03 %). Missing atoms: the heavy atoms of the 20 standard amino acids, a truncated residue (CA
alone, or the backbone with or without CB and nothing past it) counted apart (`residues_truncated`, `ca_only`); missing
residues: chain breaks (C-N > 2 A) with the residue numbers skipped.
"""
from __future__ import annotations

import math
import re

import numpy as np

AA = ("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
      "THR", "TRP", "TYR", "VAL")
AA_EXTRA = {"MSE": "MET", "SEP": "SER", "TPO": "THR", "PTR": "TYR", "HYP": "PRO", "CSO": "CYS", "MLY": "LYS",
            "HIE": "HIS", "HID": "HIS", "HIP": "HIS", "CYX": "CYS", "ASH": "ASP", "GLH": "GLU", "CME": "CYS",
            "KCX": "LYS", "ALY": "LYS", "M3L": "LYS"}
NUCLEIC = ("A", "C", "G", "U", "DA", "DC", "DG", "DT", "DU", "I", "DI")
ONE = dict(zip(AA, "ARNDCQEGHILKMFPSTWYV"))
# heavy atoms of the standard amino acids (OXT left out: only at a C terminus)
_SC = {"ALA": "CB", "ARG": "CB CG CD NE CZ NH1 NH2", "ASN": "CB CG OD1 ND2", "ASP": "CB CG OD1 OD2", "CYS": "CB SG",
       "GLN": "CB CG CD OE1 NE2", "GLU": "CB CG CD OE1 OE2", "GLY": "", "HIS": "CB CG ND1 CD2 CE1 NE2",
       "ILE": "CB CG1 CG2 CD1", "LEU": "CB CG CD1 CD2", "LYS": "CB CG CD CE NZ", "MET": "CB CG SD CE",
       "PHE": "CB CG CD1 CD2 CE1 CE2 CZ", "PRO": "CB CG CD", "SER": "CB OG", "THR": "CB OG1 CG2",
       "TRP": "CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2", "TYR": "CB CG CD1 CD2 CE1 CE2 CZ OH", "VAL": "CB CG1 CG2"}
HEAVY = {k: ("N", "CA", "C", "O") + tuple(v.split()) for k, v in _SC.items()}

# Engh & Huber 2006 (International Tables Vol. F, 18.3): (ideal, sigma); per residue class where they differ
BONDS = {"N-CA": (1.459, 0.020), "CA-C": (1.525, 0.026), "C-O": (1.229, 0.019), "C-N": (1.336, 0.023),
         "CA-CB": (1.530, 0.020)}
BONDS_GLY = {"N-CA": (1.456, 0.015), "CA-C": (1.514, 0.016)}
BONDS_PRO = {"N-CA": (1.468, 0.017)}
ANGLES = {"N-CA-C": (111.0, 2.7), "CA-C-O": (120.1, 2.1), "CA-C-N": (117.2, 2.2), "O-C-N": (122.7, 1.6),
          "C-N-CA": (121.7, 2.5), "N-CA-CB": (110.6, 1.8), "C-CA-CB": (110.1, 1.9)}
ANGLES_GLY = {"N-CA-C": (113.1, 2.5)}
ANGLES_PRO = {"C-N-CA": (119.3, 1.5), "N-CA-C": (112.1, 2.6), "N-CA-CB": (103.3, 1.2)}
# C-N-CA of a proline after a cis peptide (Engh & Huber's cis-proline value; |omega| < 90 deg, rama_class's rule): the
# trans value above read 35 of 39 cis-prolines of X-ray entries at <= 1.6 A as angle outliers (their mean 127.4 deg)
ANGLE_CIS_PRO = (127.0, 2.4)
OUTLIER_SIGMA = 4.0

VDW = {"H": 1.10, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "SE": 1.90, "F": 1.47, "CL": 1.75}
COV = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05, "P": 1.07, "SE": 1.20, "F": 0.57, "CL": 1.02}
CLASH_OVERLAP = 0.4
HBOND_MIN = 2.2
# heavy_contacts' radii: Probe's (modelh._PROBE), a C=O carbon R_CARBONYL (a residue's main-chain C, Asp / Asn CG,
# Glu / Gln CD); web/modelgeom.js HEAVY_R / heavyRadius are the same
HEAVY_R = {"C": 1.70, "N": 1.55, "O": 1.40, "S": 1.80, "P": 1.80, "SE": 1.90, "F": 1.30, "CL": 1.77}
R_CARBONYL = 1.65
CARBONYL_SIDE = {"ASP": "CG", "ASN": "CG", "GLU": "CD", "GLN": "CD"}
WATER = ("HOH", "WAT", "DOD", "H2O", "SOL")


# --------------------------------------------------------------------------------------------- residues
def residues(m) -> dict:
    """Residues in file order: start / end atom index, chain, number (str), name, polymer kind ("protein" /
    "nucleic" / "other") and a key "chain:number:name" (modelval.Model.residues)."""
    n = len(m)
    if n == 0:
        return dict(start=np.zeros(0, int), end=np.zeros(0, int), chain=np.zeros(0, str), num=np.zeros(0, str),
                    name=np.zeros(0, str), kind=np.zeros(0, str), key=np.zeros(0, str), atom_res=np.zeros(0, int))
    ch, num, nm = m.chain.astype(str), m.resseq.astype(str), m.resname.astype(str)
    new = np.ones(n, bool)
    new[1:] = (ch[1:] != ch[:-1]) | (num[1:] != num[:-1]) | (nm[1:] != nm[:-1])
    start = np.flatnonzero(new)
    end = np.append(start[1:], n)
    names = nm[start]
    kind = np.where(np.isin(names, AA) | np.isin(names, list(AA_EXTRA)), "protein",
                    np.where(np.isin(names, NUCLEIC), "nucleic", "other"))
    atom_res = np.repeat(np.arange(len(start)), end - start)
    key = np.char.add(np.char.add(np.char.add(ch[start], ":"), num[start]), np.char.add(":", names))
    return dict(start=start, end=end, chain=ch[start], num=num[start], name=names, kind=kind, key=key,
                atom_res=atom_res)


def resnum_int(num) -> np.ndarray:
    """Residue numbers as integers (insertion codes dropped)."""
    out = []
    for s in np.asarray(num).astype(str):
        d = "".join(c for c in s if c.isdigit() or c == "-")
        try:
            out.append(int(d))
        except ValueError:
            out.append(0)
    return np.asarray(out, int)


def _atoms(m, r, names=("N", "CA", "C", "O", "CB")) -> dict:
    """Per residue, the index of each named atom (-1 where missing)."""
    out = {a: np.full(len(r["start"]), -1, int) for a in names}
    nm = m.name.astype(str)
    for a in names:
        idx = np.flatnonzero(nm == a)
        ri = r["atom_res"][idx]
        out[a][ri[::-1]] = idx[::-1]                # the first atom of the name in each residue
    return out


def dihedral(p0, p1, p2, p3) -> np.ndarray:
    """Dihedral angles (deg) of point quadruples (..., 3)."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.maximum(np.linalg.norm(b1, axis=-1, keepdims=True), 1e-12)
    v = b0 - (b0 * b1n).sum(-1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdims=True) * b1n
    x = (v * w).sum(-1)
    y = (np.cross(b1n, v) * w).sum(-1)
    return np.degrees(np.arctan2(y, x))


def _angle(a, b, c) -> np.ndarray:
    u, v = a - b, c - b
    cs = (u * v).sum(-1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-12)
    return np.degrees(np.arccos(np.clip(cs, -1, 1)))


def backbone(m, r=None) -> dict:
    """phi, psi, omega (deg, NaN where undefined) per residue, and whether each residue is bonded to the next."""
    r = r or residues(m)
    A = _atoms(m, r)
    nres = len(r["start"])
    X = m.xyz
    have = lambda *k: np.all([A[x] >= 0 for x in k], 0)   # noqa: E731
    same = np.zeros(nres, bool)
    same[:-1] = r["chain"][1:] == r["chain"][:-1]
    nxt = np.zeros(nres, bool)                             # residue i bonded to i + 1 (C(i) - N(i+1) < 2 A)
    ok = same.copy()
    ok[:-1] &= (A["C"][:-1] >= 0) & (A["N"][1:] >= 0)
    ii = np.flatnonzero(ok[:-1])
    if len(ii):
        d = np.linalg.norm(X[A["C"][ii]] - X[A["N"][ii + 1]], axis=1)
        nxt[ii[d < 2.0]] = True
    prev = np.zeros(nres, bool)
    prev[1:] = nxt[:-1]
    phi = np.full(nres, np.nan)
    psi = np.full(nres, np.nan)
    omega = np.full(nres, np.nan)                          # omega of the peptide bond i -> i + 1
    i = np.flatnonzero(prev & have("N", "CA", "C"))
    if len(i):
        phi[i] = dihedral(X[A["C"][i - 1]], X[A["N"][i]], X[A["CA"][i]], X[A["C"][i]])
    i = np.flatnonzero(nxt & have("N", "CA", "C"))
    if len(i):
        psi[i] = dihedral(X[A["N"][i]], X[A["CA"][i]], X[A["C"][i]], X[A["N"][i + 1]])
    i = np.flatnonzero(nxt & have("CA", "C"))
    i = i[A["CA"][i + 1] >= 0]
    if len(i):
        omega[i] = dihedral(X[A["CA"][i]], X[A["C"][i]], X[A["N"][i + 1]], X[A["CA"][i + 1]])
    return dict(phi=phi, psi=psi, omega=omega, next_bonded=nxt, atoms=A)


# --------------------------------------------------------------------------------------------- Ramachandran
RAMA_CLASSES = ("general", "ileval", "gly", "prepro", "transpro", "cispro")


def rama_class(names: np.ndarray, next_names: np.ndarray, previous_omega=None) -> np.ndarray:
    nm = np.array([AA_EXTRA.get(x, x) for x in names.astype(str)])
    nx = np.array([AA_EXTRA.get(x, x) for x in next_names.astype(str)])
    # cis-Pro for the Ramachandran class: |omega| < 90 deg, as MolProbity's ramalyze (cctbx mmtbx/validation/
    # ramalyze.py: is_cislike_peptide, -90 < omega < 90 - a twisted peptide goes to the class nearest its angle; the
    # +-30 deg is_cis_peptide there is deprecated and not used for the class). The cis / twisted peptide COUNT
    # (geometry_report: < 30 cis, 30-150 twisted) is omegalyze's and a separate rule.
    cis = np.zeros(nm.shape, bool) if previous_omega is None else np.abs(previous_omega) < 90
    return np.where(nm == "GLY", "gly", np.where(nm == "PRO", np.where(cis, "cispro", "transpro"),
                    np.where(nx == "PRO", "prepro", np.where(np.isin(nm, ("ILE", "VAL")), "ileval", "general"))))


def rama_values(cls: np.ndarray, phi: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """The Top8000 percentile of each (phi, psi) in its class (the share of reference residues in less populated
    regions: uniform over the reference set), NaN where phi or psi is undefined."""
    from .restraints import _interp_periodic, grids
    import torch
    out = np.full(len(phi), np.nan)
    ok = np.isfinite(phi) & np.isfinite(psi)
    cls = np.where(np.asarray(cls) == "pro", "transpro", cls)  # older reports
    for c in RAMA_CLASSES:
        sel = ok & (cls == c)
        if not sel.any():
            continue
        lo, hi, g = grids()[f"rama_{c}"]
        out[sel] = _interp_periodic(torch.as_tensor(g), lo, hi,
                                    torch.as_tensor(np.stack([phi[sel], psi[sel]], 1), dtype=torch.float32)).numpy()
    return out


def rama_lookup(cls: np.ndarray, phi: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """2 favoured, 1 allowed, 0 outlier, -1 undefined (no phi or psi)."""
    from .restraints import RAMA_ALLOWED, RAMA_FAVOURED
    cls = np.where(np.asarray(cls) == "pro", "transpro", cls)
    val = rama_values(cls, phi, psi)
    allowed = np.array([RAMA_ALLOWED.get(c, RAMA_ALLOWED["general"]) for c in cls.astype(str)]) if len(cls) else np.zeros(0)
    return np.where(~np.isfinite(val), -1, np.where(val >= RAMA_FAVOURED, 2, np.where(val >= allowed, 1, 0)))


def rama_grid(cls):
    """The shared Top8000 classification grid, at its cell centres, for plots."""
    from .restraints import RAMA_ALLOWED, RAMA_FAVOURED, grids
    cls = "transpro" if cls == "pro" else cls
    g = grids()[f"rama_{cls}"][2]
    return np.where(g >= RAMA_FAVOURED, 2, np.where(g >= RAMA_ALLOWED[cls], 1, 0)), 360.0 / g.shape[0]


# --------------------------------------------------------------------------------------------- Rama-Z
# Rama-Z reference (scripts/rama_z_reference.py on 697 X-ray chains, 168,886 residues: <= 1.6 A, R-free <= 0.21, 100-600 residues, one
# per 30 % sequence-identity cluster; RCSB, 2026-11-07). RAMA_Z_RES: per secondary structure the mean and sd of the
# reference residues' Top8000 percentiles (each residue's score = (percentile - mean) / sd, as Sobolev et al. normalise
# per table); RAMA_Z_CAL: per part (H helix, S strand, L the rest, W all) the mean and sd over the chains of their mean
# score. Not Phenix's tables: Phenix's are per residue type and secondary structure, ours per Top8000 class.
RAMA_Z_RES = {"H": (0.7069, 0.2559), "S": (0.3648, 0.1911), "L": (0.3758, 0.2473)}
RAMA_Z_CAL = {"H": (-0.0831, 0.3136), "S": (0.0107, 0.1722), "L": (0.0130, 0.1530), "W": (0.0092, 0.1036)}
RAMA_Z_MIN_RUN = 4                          # helices / strands shorter than this count as loop (as Sobolev et al.)


def rama_z_terms(m, r=None, bb=None) -> dict:
    """Per residue: the Top8000 percentile of its (phi, psi) in its class (NaN: not a protein residue with both) and
    its secondary structure, "H" / "S" / "L" (C-alpha distances, `modelrestr.secondary`; runs shorter than
    RAMA_Z_MIN_RUN residues are loop)."""
    from .modelrestr import secondary
    r = r or residues(m)
    bb = bb or backbone(m, r)
    nxt_name = np.where(bb["next_bonded"], np.append(r["name"][1:], ""), "")
    rc = rama_class(r["name"], nxt_name, np.r_[np.nan, bb["omega"][:-1]])
    v = rama_values(rc, bb["phi"], bb["psi"])
    v[r["kind"] != "protein"] = np.nan
    ss = np.asarray(secondary(m.xyz, m), int)
    ch = r["chain"]
    i = 0
    while i < len(ss):                      # short runs -> loop
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i] and ch[j + 1] == ch[i]:
            j += 1
        if ss[i] and j - i + 1 < RAMA_Z_MIN_RUN:
            ss[i:j + 1] = 0
        i = j + 1
    code = np.array(["L", "H", "S"])[np.clip(ss, 0, 2)]
    code[rc == "cispro"] = "L"              # cis-Pro scored as loop (Sobolev et al.)
    return dict(value=v, ss=code, rama_class=rc)


def rama_z_scores(t: dict) -> np.ndarray:
    """Per residue (percentile - mean) / sd of the reference residues of its secondary structure (RAMA_Z_RES)."""
    mu = np.array([RAMA_Z_RES.get(k, (0.0, 1.0))[0] for k in t["ss"]]) if len(t["ss"]) else np.zeros(0)
    sd = np.array([RAMA_Z_RES.get(k, (0.0, 1.0))[1] for k in t["ss"]]) if len(t["ss"]) else np.ones(0)
    return (t["value"] - mu) / sd


def rama_z(model, terms: dict | None = None) -> dict:
    """Rama-Z (Sobolev et al. 2020, Structure 28:1249): how likely the model's whole Ramachandran distribution is,
    against reference structures. Per residue its (phi, psi)'s Top8000 percentile in its class, less the reference
    residues' mean in its secondary structure, over their sd (RAMA_Z_RES); per part (whole, helix, sheet, loop) Z = (mean - mu) / sigma with mu, sigma the mean and sd of
    that part's mean over reference chains (RAMA_Z_CAL: our own reference, not Phenix's tables); its sd by jackknife
    over residues (sd of the leave-one-out Z x sqrt(n - 1), as phenix.rama_z). |Z| < 2 usual, > 3 unlikely; Z < 0:
    too many residues in sparse regions, Z > 0: too many at the most populated points (a model held there by
    Ramachandran restraints). {part: {z, sd, n}} with z / sd None for fewer than 2 residues.
    Against phenix.rama_z (dev-3758) on 52 models (37 cryo-EM 2.5-4.5 A, 15 X-ray <= 1.6 A not in the reference): whole r
    0.945, ours = 1.25 x Phenix's + 0.01, median |difference| 0.55, the same side of |Z| = 2 for 96 % (helix r 0.91,
    sheet 0.85, loop 0.80): the same verdicts, ours on a somewhat wider scale (our reference chains are tighter)."""
    t = terms or rama_z_terms(model)
    v, ss = rama_z_scores(t), t["ss"]
    ok = np.isfinite(v)
    out = {}
    for part, key in (("whole", "W"), ("helix", "H"), ("sheet", "S"), ("loop", "L")):
        x = v[ok] if key == "W" else v[ok & (ss == key)]
        n = len(x)
        mu, sig = RAMA_Z_CAL[key]
        if n < 2:
            out[part] = dict(z=None, sd=None, n=int(n))
            continue
        z = (x.mean() - mu) / sig
        loo = ((x.sum() - x) / (n - 1) - mu) / sig
        out[part] = dict(z=round(float(z), 2), sd=round(float(loo.std() * math.sqrt(n - 1)), 2), n=int(n))
    return out


# --------------------------------------------------------------------------------------------- side chains
CBETA_OUTLIER_A = 0.25                      # MolProbity's C-beta deviation outlier (Lovell et al. 2003)
# Lovell et al. 2003's ideal C-beta, per residue class: (CA-CB in A, C-CA-CB, dihedral N-C-CA-CB, N-CA-CB, dihedral
# C-N-CA-CB, in deg) - the values MolProbity's cbetadev builds from
CB_IDEAL = {"ALA": (1.536, 110.1, 122.9, 110.6, -122.6), "PRO": (1.530, 112.2, 115.1, 103.0, -120.7),
            "VAL": (1.540, 109.1, 123.4, 111.5, -122.0), "THR": (1.540, 109.1, 123.4, 111.5, -122.0),
            "ILE": (1.540, 109.1, 123.4, 111.5, -122.0)}
CB_IDEAL_GENERAL = (1.530, 110.1, 122.8, 110.5, -122.6)


def _placed(a, b, c, bond, angle, torsion) -> np.ndarray:
    """The points d (k x 3) with |c d| = bond, angle b-c-d and dihedral a-b-c-d (per-row values, deg)."""
    bc = c - b
    bc = bc / np.linalg.norm(bc, axis=1, keepdims=True)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    m = np.cross(n, bc)
    th, t = np.radians(angle)[:, None], np.radians(torsion)[:, None]
    return c + bond[:, None] * (-np.cos(th) * bc + np.sin(th) * np.cos(t) * m + np.sin(th) * np.sin(t) * n)


def cbeta_ideal(n, ca, c, names) -> np.ndarray:
    """The ideal C-beta of L-amino acids from N, CA, C (k x 3) as Lovell et al. 2003 build it, and MolProbity with them:
    the mean of the position built from C (angle C-CA-CB, dihedral N-C-CA-CB) and the one built from N (angle N-CA-CB,
    dihedral C-N-CA-CB) with the class's ideal values (CB_IDEAL: Ala, Pro, the beta-branched Val / Thr / Ile, the
    rest), put at the ideal CA-CB distance. A distorted N-CA-C angle or a CB on the wrong side moves the modelled CB
    off it. On 15,699 residues of five deposited models the deviations are phenix.cbetadev's to 0.0005 A (its printed
    precision), the outlier counts the same."""
    ide = np.array([CB_IDEAL.get(str(x), CB_IDEAL_GENERAL) for x in names], float).reshape(-1, 5)
    d = ide[:, 0]
    mid = (_placed(n, c, ca, d, ide[:, 1], ide[:, 2]) + _placed(c, n, ca, d, ide[:, 3], ide[:, 4])) / 2
    v = mid - ca
    return ca + v * (d / np.maximum(np.linalg.norm(v, axis=1), 1e-9))[:, None]


def cbeta_deviations(T, x) -> tuple[np.ndarray, np.ndarray]:
    """The C-beta deviation (A) of every residue of a restraints.build topology T with a C-beta, at coordinates x (T's
    atom order): (the C-alpha atom index of each, its deviation from cbeta_ideal). The report (side_chains) and the
    editor's problems list (modeltools.Checks) both measure it here."""
    if T.cbeta is None or not len(T.cbeta):
        return np.zeros(0, int), np.zeros(0)
    cb = np.asarray(T.cbeta, int)
    x = np.asarray(x, float)
    names = [AA_EXTRA.get(nm, nm) for nm in T.model.resname.astype(str)[cb[:, 1]]]
    dev = np.linalg.norm(x[cb[:, 3]] - cbeta_ideal(x[cb[:, 0]], x[cb[:, 1]], x[cb[:, 2]], names), axis=1)
    return cb[:, 1], dev


# how Leu / Val rotamers are rated (a report's summary rotamer_definition; modelval.compare_reports does not difference
# reports of two definitions): by the methyl that IUPAC numbering makes the first, whatever its name in the file
ROTAMER_DEFINITION = "iupac-methyl-v1"


def validation_tensors(tt, xyz):
    """A copy of restraints.Tensors `tt` (any device) whose Leu chi2 / Val chi1 end at the IUPAC first methyl at
    coordinates xyz (numpy): the rotamer rating every report shows (ModelValidate, the editor's Checks and rotamer
    options, markers, RefineModel's geometry summaries). The topology and `tt` (the refinement's restraints) are not
    changed."""
    import copy
    import torch
    from . import restraints as rs
    T = tt.T
    tt = copy.copy(tt)
    tt.chi = tt.chi.copy()
    # IUPAC branch 1 gives a negative signed volume (parent, methyl 1, methyl 2
    # about the branch point). The CPU indices can share storage with the topology, so work on a copy.
    for name, other in (("LEU", "CD2"), ("VAL", "CG2")):
        if name not in tt.chi or name in rs.user_monomers():
            continue
        res, rows = T.chi[name]
        parent, center, first = rows[:, -1, 1:].T
        second = np.array([T.res_atoms[i].get(other, j) for i, j in zip(res, first)])
        a, b, c = (xyz[idx] - xyz[center] for idx in (parent, first, second))
        flip = ((np.cross(a, b) * c).sum(1) > 0) & (T.el[first] == "C") & (T.el[second] == "C")
        indices = rows.copy()
        indices[flip, -1, -1] = second[flip]
        tt.chi[name] = (torch.from_numpy(indices).to(tt.chi[name][0].device), *tt.chi[name][1:])
    return tt


def side_chains(m, r=None) -> dict:
    """Rotamers and C-beta positions of the protein residues: per residue the Top8000 rotamer percentile of its chi
    angles (restraints.rotamer_values: the grids RefineModel restrains against; NaN without one) and the C-beta's
    distance from its ideal position (cbeta_ideal; NaN without N, CA, C, CB or for Gly); summary counts with
    MolProbity's cut-offs (rotamer outlier below 0.3 %, C-beta deviation >= 0.25 A)."""
    import torch
    from . import restraints as rs
    r = r or residues(m)
    nres = len(r["start"])
    rot = np.full(nres, np.nan)
    cbd = np.full(nres, np.nan)
    pos = {k: i for i, k in enumerate(r["key"].astype(str))}
    from . import modelval as mv
    T = rs.build(mv.one_conformer(m))      # (restraints take one position per atom: alternates scored on one, as validation)
    tm = T.model
    key_of = lambda a: f"{tm.chain[a]}:{tm.resseq[a]}:{tm.resname[a]}"    # noqa: E731
    if T.chi:
        tt = validation_tensors(rs.Tensors(T, torch.device("cpu")), T.x0)
        x = torch.from_numpy(T.x0)
        for name, (res, val) in rs.rotamer_values(tt, x).items():
            for i, v in zip(np.asarray(res.cpu() if torch.is_tensor(res) else res), val.cpu().numpy()):
                at = T.res_atoms[int(i)]
                j = pos.get(key_of(at.get("CA", next(iter(at.values())))))
                if j is not None:
                    rot[j] = float(v)
    ca, dev = cbeta_deviations(T, T.x0)
    for a, d in zip(ca, dev):
        j = pos.get(key_of(a))
        if j is not None:
            cbd[j] = float(d)
    nr, nc = int(np.isfinite(rot).sum()), int(np.isfinite(cbd).sum())
    out_r = int((rot < rs.ROT_OUTLIER).sum())
    out_c = int((cbd >= CBETA_OUTLIER_A).sum())
    summ = dict(rotamer_definition=ROTAMER_DEFINITION, rotamer_residues=nr, rotamer_outliers=out_r,
                rotamer_outliers_pct=round(100.0 * out_r / nr, 2) if nr else None,
                cbeta_residues=nc, cbeta_outliers=out_c,
                cbeta_deviation_median_a=round(float(np.nanmedian(cbd)), 3) if nc else None)
    return dict(summary=summ, rotamer=rot, cbeta=cbd)


# --------------------------------------------------------------------------------------------- bonds and angles
def _ideal(table, gly, pro, names, key):
    v = np.full((len(names), 2), table[key], float)
    nm = np.array([AA_EXTRA.get(x, x) for x in names.astype(str)])
    if key in gly:
        v[nm == "GLY"] = gly[key]
    if key in pro:
        v[nm == "PRO"] = pro[key]
    return v


def bond_geometry(m, r, bb) -> dict:
    """Backbone and C-beta bond lengths / angles vs Engh & Huber: per residue the largest |z| and what it was, totals."""
    A, X = bb["atoms"], m.xyz
    nres = len(r["start"])
    prot = r["kind"] == "protein"
    worst = np.zeros(nres)
    what = np.array([""] * nres, dtype=object)
    # per residue, bonds and angles apart: outliers (> OUTLIER_SIGMA) and the worst |z| with what it was; each bond /
    # angle belongs to one residue (the peptide's C-N, CA-C-N, O-C-N and C-N-CA to the residue before it), so the
    # per-residue counts add up to the totals
    n_out = {"bond": np.zeros(nres, int), "angle": np.zeros(nres, int)}
    w_z = {"bond": np.zeros(nres), "angle": np.zeros(nres)}
    w_what = {"bond": np.array([""] * nres, dtype=object), "angle": np.array([""] * nres, dtype=object)}
    nb = na = 0
    nb_out = na_out = 0
    zb, za, db, da = [], [], [], []      # z-scores and deviations (A / deg)
    nxt = np.flatnonzero(bb["next_bonded"])

    def note(res, z, label):             # (res: each residue once per call)
        nonlocal worst
        z = np.abs(z)
        upd = z > worst[res]
        worst[res[upd]] = z[upd]
        what[res[upd]] = label
        kind = label.split()[0]
        n_out[kind][res[z > OUTLIER_SIGMA]] += 1
        upd = z > w_z[kind][res]
        w_z[kind][res[upd]] = z[upd]
        w_what[kind][res[upd]] = label

    for key, (a1, a2) in {"N-CA": ("N", "CA"), "CA-C": ("CA", "C"), "C-O": ("C", "O"), "CA-CB": ("CA", "CB")}.items():
        i = np.flatnonzero(prot & (A[a1] >= 0) & (A[a2] >= 0))
        if key == "CA-CB":
            i = i[np.array([AA_EXTRA.get(x, x) for x in r["name"][i].astype(str)]) != "GLY"] if len(i) else i
        if not len(i):
            continue
        d = np.linalg.norm(X[A[a1][i]] - X[A[a2][i]], axis=1)
        ide = _ideal(BONDS, BONDS_GLY, BONDS_PRO, r["name"][i], key)
        z = (d - ide[:, 0]) / ide[:, 1]
        nb += len(i)
        nb_out += int((np.abs(z) > OUTLIER_SIGMA).sum())
        zb.append(z); db.append(z * ide[:, 1])
        note(i, z, f"bond {key}")
    i = nxt[prot[nxt] & prot[np.minimum(nxt + 1, nres - 1)]]
    if len(i):
        d = np.linalg.norm(X[A["C"][i]] - X[A["N"][i + 1]], axis=1)
        z = (d - BONDS["C-N"][0]) / BONDS["C-N"][1]
        nb += len(i)
        nb_out += int((np.abs(z) > OUTLIER_SIGMA).sum())
        zb.append(z); db.append(z * BONDS["C-N"][1])
        note(i, z, "bond C-N")
    trip = {"N-CA-C": ("N", "CA", "C", 0), "CA-C-O": ("CA", "C", "O", 0), "N-CA-CB": ("N", "CA", "CB", 0),
            "C-CA-CB": ("C", "CA", "CB", 0)}
    for key, (a1, a2, a3, _) in trip.items():
        i = np.flatnonzero(prot & (A[a1] >= 0) & (A[a2] >= 0) & (A[a3] >= 0))
        if not len(i):
            continue
        ang = _angle(X[A[a1][i]], X[A[a2][i]], X[A[a3][i]])
        ide = _ideal(ANGLES, ANGLES_GLY, ANGLES_PRO, r["name"][i], key)
        z = (ang - ide[:, 0]) / ide[:, 1]
        na += len(i)
        na_out += int((np.abs(z) > OUTLIER_SIGMA).sum())
        za.append(z); da.append(z * ide[:, 1])
        note(i, z, f"angle {key}")
    if len(i := nxt[prot[nxt] & prot[np.minimum(nxt + 1, nres - 1)]]):
        for key, pts in {"CA-C-N": (("CA", 0), ("C", 0), ("N", 1)), "O-C-N": (("O", 0), ("C", 0), ("N", 1)),
                         "C-N-CA": (("C", 0), ("N", 1), ("CA", 1))}.items():
            idx = [A[a][i + o] for a, o in pts]
            ok = np.all([x >= 0 for x in idx], 0)
            j = i[ok]
            if not len(j):
                continue
            ang = _angle(*(X[A[a][j + o]] for a, o in pts))
            names = r["name"][j + 1] if key == "C-N-CA" else r["name"][j]
            ide = _ideal(ANGLES, {}, ANGLES_PRO if key == "C-N-CA" else {}, names, key)
            if key == "C-N-CA":
                cis_pro = (np.abs(bb["omega"][j]) < 90) & (np.array([AA_EXTRA.get(x, x) for x in names.astype(str)]) == "PRO")
                ide[cis_pro] = ANGLE_CIS_PRO
            z = (ang - ide[:, 0]) / ide[:, 1]
            na += len(j)
            na_out += int((np.abs(z) > OUTLIER_SIGMA).sum())
            za.append(z); da.append(z * ide[:, 1])
            note(j, z, f"angle {key}")
    zb = np.concatenate(zb) if zb else np.zeros(0)
    za = np.concatenate(za) if za else np.zeros(0)
    db = np.concatenate(db) if db else np.zeros(0)
    da = np.concatenate(da) if da else np.zeros(0)
    return dict(bonds=nb, bond_outliers=nb_out, angles=na, angle_outliers=na_out,
                bond_rmsz=float(np.sqrt(np.mean(zb ** 2))) if len(zb) else None,
                angle_rmsz=float(np.sqrt(np.mean(za ** 2))) if len(za) else None,
                bond_rmsd=float(np.sqrt(np.mean(db ** 2))) if len(db) else None,     # Engh & Huber backbone + CB only
                angle_rmsd=float(np.sqrt(np.mean(da ** 2))) if len(da) else None,
                worst_z=worst, worst_what=what, bond_out=n_out["bond"], angle_out=n_out["angle"],
                bond_wz=w_z["bond"], bond_ww=w_what["bond"], angle_wz=w_z["angle"], angle_ww=w_what["angle"])


# --------------------------------------------------------------------------------------------- clashes
def _el(m) -> np.ndarray:
    return np.array([e if e in VDW else ("C" if e not in ("D",) else "H") for e in m.element.astype(str)])


def bonds_by_distance(m, el=None) -> np.ndarray:
    """Covalent bonds (i, j) by distance: d < r_cov(i) + r_cov(j) + 0.45 A (pairs of hydrogens left out; a water bonds to
    nothing - one placed into a residue's density was drawn bonded to it, water_contacts names it)."""
    from scipy.spatial import cKDTree
    el = _el(m) if el is None else el
    if len(m) < 2:
        return np.zeros((0, 2), int)
    rc = np.array([COV[e] for e in el])
    pairs = cKDTree(m.xyz).query_pairs(2.4, output_type="ndarray").reshape(-1, 2)
    d = np.linalg.norm(m.xyz[pairs[:, 0]] - m.xyz[pairs[:, 1]], axis=1)
    keep = (d < rc[pairs[:, 0]] + rc[pairs[:, 1]] + 0.45) & (d > 0.4) & ~((el[pairs[:, 0]] == "H") & (el[pairs[:, 1]] == "H"))
    rn = getattr(m, "resname", None)
    if rn is not None and len(pairs):
        wat = np.isin(np.asarray(rn).astype(str), WATER)
        keep &= ~(wat[pairs[:, 0]] ^ wat[pairs[:, 1]])           # (a water's own O - H bonds stay)
    return pairs[keep]


WATER_CLOSE_NO, WATER_CLOSE_C = 2.2, 2.8   # a water this near an N / O, or a C / S, of another residue is not a water


def water_contacts(m, r) -> dict:
    """Waters too close to another residue's atom (an N / O nearer than WATER_CLOSE_NO, a C / S nearer than WATER_CLOSE_C;
    ions left out - their waters sit ~2.1 A away): per residue the distance (nan: not a water, or fine) and the atom
    ("C:383:GLN OE1"). A water placed into a residue's own density - drawn bonded to it."""
    from scipy.spatial import cKDTree
    nres = len(r["start"])
    dist, what = np.full(nres, np.nan), np.full(nres, "", dtype=object)
    wat = np.flatnonzero(np.isin(np.asarray(r["name"]).astype(str), WATER))
    if not len(wat) or len(m) < 2:
        return dict(dist=dist, what=what)
    el = np.char.upper(np.char.strip(np.asarray(m.element).astype(str)))   # (not _el: it makes MG / ZN ... carbons)
    ar = r["atom_res"]
    other = np.flatnonzero(np.isin(el, ("N", "O", "C", "S")))
    if not len(other):
        return dict(dist=dist, what=what)
    tree = cKDTree(m.xyz[other])
    ws = np.flatnonzero(np.isin(ar, wat) & (el == "O"))
    for a in ws:
        best = None
        for k in tree.query_ball_point(m.xyz[a], WATER_CLOSE_C):
            b = other[k]
            if ar[b] == ar[a]:
                continue
            d = float(np.linalg.norm(m.xyz[a] - m.xyz[b]))
            lim = WATER_CLOSE_NO if el[b] in ("N", "O") else WATER_CLOSE_C
            if d < lim and (best is None or d - lim < best[0] - best[2]):
                best = (d, b, lim)
        if best is not None:
            d, b, _ = best
            dist[ar[a]] = round(d, 2)
            what[ar[a]] = f"{r['key'][ar[b]]} {str(m.name[b]).strip()}"
    return dict(dist=dist, what=what)


def heavy_radii(m) -> np.ndarray:
    """heavy_contacts' radius per atom (nan: not counted - hydrogens, elements outside HEAVY_R, waters)."""
    el = np.char.upper(np.char.strip(np.asarray(m.element).astype(str)))
    rn = np.char.strip(np.asarray(m.resname).astype(str))
    nm = np.char.strip(np.asarray(m.name).astype(str))
    rad = np.array([HEAVY_R.get(e, np.nan) for e in el], float)
    std = np.array([AA_EXTRA.get(x, x) for x in rn])
    co = (el == "C") & np.isin(std, AA) & ((nm == "C") | (np.array([CARBONYL_SIDE.get(x, "") for x in std]) == nm))
    rad[co] = R_CARBONYL
    rad[np.isin(rn, WATER)] = np.nan
    return rad


def heavy_contacts(m, r) -> dict:
    """The quick heavy-atom rule (not a clashscore: see the module doc): heavy-atom pairs overlapping by >= 0.4 A with
    Probe's radii (heavy_radii), not within 3 bonds, N / O pairs only below 2.2 A (hydrogen bonds); hydrogens, waters
    and elements outside HEAVY_R left out. Returns pairs (i, j, overlap) in the model's atom numbering, per-residue
    counts, count, score per 1000 heavy atoms, kind "heavy"."""
    import scipy.sparse as sp
    from scipy.spatial import cKDTree
    nres = len(r["start"])
    rad_all = heavy_radii(m)
    use = np.isfinite(rad_all)
    idx_all = np.flatnonzero(use)
    from .modelval import subset
    full_res = r["atom_res"]
    none = dict(pairs=np.zeros((0, 3)), per_residue=np.zeros(nres, int), score=0.0, count=0, kind="heavy",
                atoms=int(use.sum()), atoms_per_residue=np.bincount(full_res[use], minlength=nres))
    m = subset(m, use)
    el = _el(m)
    n = len(m)
    if n < 2:
        return none
    vdw = rad_all[use]
    cand = cKDTree(m.xyz).query_pairs(2 * max(vdw) - CLASH_OVERLAP, output_type="ndarray").reshape(-1, 2)
    if not len(cand):
        return none
    d = np.linalg.norm(m.xyz[cand[:, 0]] - m.xyz[cand[:, 1]], axis=1)
    ov = vdw[cand[:, 0]] + vdw[cand[:, 1]] - d
    polar = np.isin(el[cand[:, 0]], ("N", "O")) & np.isin(el[cand[:, 1]], ("N", "O"))
    hit = np.where(polar, d < HBOND_MIN, ov >= CLASH_OVERLAP)
    cand, d, ov = cand[hit], d[hit], ov[hit]
    if len(cand):
        b = bonds_by_distance(m, el)
        G = sp.coo_matrix((np.ones(len(b)), (b[:, 0], b[:, 1])), shape=(n, n)).tocsr()
        G = ((G + G.T) > 0).astype(np.int8)
        G2 = ((G @ G) > 0)
        G3 = ((G2 @ G) > 0)
        near = (G + G2 + G3).tocsr()
        excl = np.asarray(near[cand[:, 0], cand[:, 1]]).ravel() > 0
        cand, d, ov = cand[~excl], d[~excl], ov[~excl]
    if not len(cand):
        return none
    cand = idx_all[cand]
    return dict(none, pairs=np.column_stack([cand, ov]), per_residue=_per_residue(full_res, cand, nres),
                count=int(len(cand)), score=round(1000.0 * len(cand) / max(n, 1), 2))


def _per_residue(atom_res, pairs, nres: int) -> np.ndarray:
    """Clashes per residue: each pair once for each residue it touches (a pair inside one residue once)."""
    if not len(pairs):
        return np.zeros(nres, int)
    ri, rj = atom_res[pairs[:, 0].astype(int)], atom_res[pairs[:, 1].astype(int)]
    return np.bincount(ri, minlength=nres) + np.bincount(rj[rj != ri], minlength=nres)


def clashes(m, r, ccd=None, kind: str = "all-atom") -> dict:
    """MolProbity's clashes of the model (kind "all-atom", the module doc; modelh.for_report: the model's hydrogens are
    replaced by Reduce's placement; ccd: residue name -> its CCD file, for ligand hydrogens). Returns pairs (i, j,
    overlap) - i, j in the model's atom numbering, a hydrogen as the heavy atom carrying it, one row per clashing atom
    pair -, names (the two atoms' own names per row: "HB2", "O"), per_residue (clashes touching each residue), count,
    score (MolProbity's clashscore: per 1000 atoms with occupancy > 0.1, hydrogens counted, waters not), atoms (that
    count), atoms_per_residue, hydrogens (placed), kind. kind "heavy", or a model whose hydrogens cannot be placed
    (`note` says why): heavy_contacts' result, kind "heavy" - never to be shown as a clashscore."""
    if kind == "heavy":
        return heavy_contacts(m, r)
    nres = len(r["start"])
    try:
        from . import modelh
        a = modelh.for_report(m, ccd=ccd, log=lambda *_: None, top=10 ** 9)
        mh, c, src = a["model"], a["contacts"], a["source"]
        cl = np.asarray(c["clashes"], float).reshape(-1, 3)
        ij = src[cl[:, :2].astype(int)] if len(cl) else np.zeros((0, 2), int)
        nm = np.char.strip(np.asarray(mh.name).astype(str))
        names = [(str(nm[int(i)]), str(nm[int(j)])) for i, j, _ in cl]
        counted = (np.asarray(mh.occ, float) > modelh.OCC_MIN) & ~np.isin(np.char.strip(np.asarray(mh.resname).astype(str)),
                                                                          list(modelh.WATER))
        ar = r["atom_res"]
        return dict(pairs=np.column_stack([ij, cl[:, 2]]) if len(cl) else np.zeros((0, 3)), names=names,
                    per_residue=_per_residue(ar, ij, nres), count=int(len(cl)), score=round(float(c["clashscore"]), 2),
                    atoms=int(c["n_atoms"]), atoms_per_residue=np.bincount(ar[src[counted]], minlength=nres),
                    hydrogens=int(a["summary"]["hydrogens_placed"]), kind="all-atom", report=a,
                    hydrogens_missing=list(a["summary"].get("hydrogens_missing") or ()))
    except Exception as ex:                      # noqa: BLE001 - a model the hydrogens cannot be placed on: the quick rule, said so
        h = heavy_contacts(m, r)
        h["note"] = f"hydrogens could not be placed ({type(ex).__name__}: {ex}): heavy-atom contacts only, not a clashscore"
        return h


def clash_label(kind) -> tuple:
    """(label, note) of a clash number of that kind (clash_number), the wording of every report."""
    if kind == "heavy":
        return ("Heavy-atom contacts per 1000 atoms", "heavy-atom pairs overlapping by 0.4 Å or more; no hydrogens placed, "
                "so not a clashscore (which counts more pairs)")
    return ("Clashscore", "MolProbity's definition (all atoms; hydrogens placed and contacts counted by Celeris as Reduce "
            "and Probe do)")


def clash_number(S: dict) -> tuple:
    """(value, kind) of a summary's clash number: kind "all-atom" = MolProbity's clashscore (clash_kind "all-atom", or
    the `clashscore` key of reports written before clash_kind existed), "heavy" = heavy-atom contacts per 1000 heavy
    atoms (a quick report; an older summary's clash_score), (None, None) without one. web/modelgeom.js clashNumber."""
    def fin(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) else None
    if S.get("clash_kind") == "all-atom" and fin(S.get("clash_score")) is not None:
        return fin(S.get("clash_score")), "all-atom"
    if fin(S.get("clashscore")) is not None:
        return fin(S.get("clashscore")), "all-atom"
    v = fin(S.get("clash_score"))
    return (v, "heavy") if v is not None else (None, None)


# --------------------------------------------------------------------------------------------- completeness
TRUNCATED_ATOMS = {"N", "CA", "C", "O", "OXT", "CB"}


def completeness(m, r, bb) -> dict:
    """Missing heavy atoms of standard residues, chain breaks and the residues missing in them. A residue truncated on
    purpose - its CA alone (a CA trace), or its backbone with or without CB and no side-chain atom beyond (a stub, as
    deposited models and RefineModel's `truncate` leave residues without side-chain density) - is counted as such
    (ca_only, truncated), not as missing atoms."""
    nm = m.name.astype(str)
    heavy = ~np.isin(np.asarray(m.element).astype(str), ("H", "D"))
    missing = np.zeros(len(r["start"]), int)
    missing_names = np.array([""] * len(r["start"]), dtype=object)
    truncated = np.zeros(len(r["start"]), bool)
    ca_only = 0
    for k in range(len(r["start"])):
        rn = AA_EXTRA.get(str(r["name"][k]), str(r["name"][k]))
        if rn not in HEAVY:
            continue
        sl = slice(r["start"][k], r["end"][k])
        have = set(nm[sl][heavy[sl]])
        if have == {"CA"}:
            ca_only += 1
            truncated[k] = True
            continue
        side = set(HEAVY[rn]) - {"N", "CA", "C", "O"}
        if {"N", "CA", "C"} <= have and have <= TRUNCATED_ATOMS and side and not side <= have:
            truncated[k] = True                 # a stub: backbone (+ CB), nothing past it
            miss = [a for a in ("N", "CA", "C", "O") if a not in have]
            missing[k] = len(miss)
            missing_names[k] = " ".join(miss)
            continue
        miss = [a for a in HEAVY[rn] if a not in have and not (rn == "MET" and a == "SD" and "SE" in have)]
        missing[k] = len(miss)
        missing_names[k] = " ".join(miss)
    num = resnum_int(r["num"])
    breaks, gap_res = [], 0
    nres = len(r["start"])
    for i in range(nres - 1):
        if r["chain"][i] != r["chain"][i + 1] or r["kind"][i] != "protein" or r["kind"][i + 1] != "protein":
            continue
        if bb["next_bonded"][i]:
            continue
        gap = max(0, int(num[i + 1] - num[i] - 1))
        breaks.append(dict(chain=str(r["chain"][i]), after=str(r["num"][i]), before=str(r["num"][i + 1]),
                           missing=gap))
        gap_res += gap
    return dict(missing_atoms=missing, missing_names=missing_names, residues_missing_atoms=int((missing > 0).sum()),
                atoms_missing=int(missing.sum()), chain_breaks=breaks, residues_missing=gap_res, ca_only=ca_only,
                truncated=truncated, residues_truncated=int(truncated.sum()) - ca_only)


# --------------------------------------------------------------------------------------------- all of it
# --------------------------------------------------------------------------------------------- nucleic acids: sugar pucker
PURINES = ("A", "G", "DA", "DG", "I", "DI")
PPERP_A = 2.9                               # the 3' P's distance from the glycosidic bond's line: >= C3'-endo, < C2'-endo
DELTA_C3 = (60.0, 105.0)                    # delta (C5'-C4'-C3'-O3') of a C3'-endo / C2'-endo sugar (MolProbity's ranges)
DELTA_C2 = (125.0, 165.0)


def sugar_pucker(m, r=None) -> dict:
    """Per RNA nucleotide with a bonded 3' phosphate: delta, P-perp (the next P's perpendicular distance from the line
    C1' - N9 / N1) and whether they disagree - MolProbity's ribose-pucker test (Chen et al. 2010; Richardson et al. 2008):
    P-perp >= 2.9 A means C3'-endo, below it C2'-endo; delta says which the model has (60-105 / 125-165 deg). out 1 where
    they disagree or delta is in neither range; what: the reason."""
    r = r or residues(m)
    nres = len(r["start"])
    A = _atoms(m, r, ("C5'", "C4'", "C3'", "O3'", "C1'", "N9", "N1", "P"))
    X = np.asarray(m.xyz, np.float64)
    delta = np.full(nres, np.nan)
    pperp = np.full(nres, np.nan)
    out = np.zeros(nres, int)
    what = np.full(nres, "", dtype=object)
    nuc = (r["kind"] == "nucleic") & ~np.char.startswith(np.asarray(r["name"]).astype(str), "D")   # RNA (MolProbity's
    for i in np.flatnonzero(nuc[:-1] & (r["chain"][:-1] == r["chain"][1:])):                     # test: B-DNA's delta ~120-145)
        ok = all(A[k][i] >= 0 for k in ("C5'", "C4'", "C3'", "O3'", "C1'")) and A["P"][i + 1] >= 0
        gly = A["N9"][i] if str(r["name"][i]) in PURINES else A["N1"][i]
        if not ok or gly < 0 or np.linalg.norm(X[A["O3'"][i]] - X[A["P"][i + 1]]) > 2.6:   # (restraints' link rule)
            continue
        delta[i] = float(dihedral(X[A["C5'"][i]], X[A["C4'"][i]], X[A["C3'"][i]], X[A["O3'"][i]]))
        u = X[gly] - X[A["C1'"][i]]
        u = u / max(np.linalg.norm(u), 1e-9)
        v = X[A["P"][i + 1]] - X[A["C1'"][i]]
        pperp[i] = float(np.linalg.norm(v - (v @ u) * u))
        d, pp = delta[i], pperp[i]
        has = "C3'" if DELTA_C3[0] <= d <= DELTA_C3[1] else "C2'" if DELTA_C2[0] <= d <= DELTA_C2[1] else ""
        want = "C3'" if pp >= PPERP_A else "C2'"
        if has != want:
            out[i] = 1
            what[i] = (f"δ {d:.0f}° ({has + '-endo' if has else 'neither pucker'}); the base - 3′ P distance "
                       f"{pp:.1f} Å says {want}-endo")
    return dict(delta=delta, pperp=pperp, out=out, what=what.astype(str))


def geometry(m, clash: str = "all-atom", ccd=None) -> dict:
    """Every check above: dict(summary, per-residue arrays: key, chain, num, name, phi, psi, rama (2/1/0/-1),
    rama_class, omega, cis (1 cis / 2 twisted / 0), bond_z (worst |z|), bond_what, clashes, missing_atoms). clash:
    "all-atom" = MolProbity's clashscore (clashes; ~0.3 ms per atom: the hydrogens' placement), "heavy" = the quick
    heavy-atom contacts (summary clash_kind says which the numbers are), "none" = no contacts (a caller that reads
    only the backbone's numbers)."""
    r = residues(m)
    bb = backbone(m, r)
    nres = len(r["start"])
    nxt_name = np.append(r["name"][1:], "")
    nxt_name = np.where(bb["next_bonded"], nxt_name, "")
    prot = r["kind"] == "protein"
    rc = rama_class(r["name"], nxt_name, np.r_[np.nan, bb["omega"][:-1]])
    rama = rama_lookup(rc, bb["phi"], bb["psi"])
    rama[~prot] = -1
    om = bb["omega"]
    a = np.abs(om)
    cis = np.where(np.isfinite(om) & (a < 30), 1, np.where(np.isfinite(om) & (a < 150), 2, 0))
    nxt_pro = np.array([AA_EXTRA.get(x, x) == "PRO" for x in nxt_name.astype(str)])
    bg = bond_geometry(m, r, bb)
    cl = clashes(m, r, ccd=ccd, kind=clash) if clash != "none" else dict(
        pairs=np.zeros((0, 3)), per_residue=np.zeros(nres, int), score=None, count=None, kind=None)
    wc = water_contacts(m, r)
    cp = completeness(m, r, bb)
    pk = sugar_pucker(m, r)
    rated = rama >= 0
    nr = int(rated.sum())
    summ = dict(residues=int(nres), protein_residues=int(prot.sum()), chains=int(len(np.unique(r["chain"]))),
                rama_residues=nr,
                rama_favoured_pct=round(100.0 * float((rama == 2).sum()) / nr, 2) if nr else None,
                rama_allowed_pct=round(100.0 * float((rama == 1).sum()) / nr, 2) if nr else None,
                rama_outliers_pct=round(100.0 * float((rama == 0).sum()) / nr, 2) if nr else None,
                rama_outliers=int((rama == 0).sum()), rama_allowed=int((rama == 1).sum()),
                bonds=bg["bonds"], bond_outliers=bg["bond_outliers"], angles=bg["angles"],
                angle_outliers=bg["angle_outliers"],
                bond_rmsz=None if bg["bond_rmsz"] is None else round(bg["bond_rmsz"], 3),
                angle_rmsz=None if bg["angle_rmsz"] is None else round(bg["angle_rmsz"], 3),
                bond_rmsd_bb=None if bg["bond_rmsd"] is None else round(bg["bond_rmsd"], 4),
                angle_rmsd_bb=None if bg["angle_rmsd"] is None else round(bg["angle_rmsd"], 2),
                clashes=cl["count"], clash_score=cl["score"], clash_kind=cl["kind"],
                **({"clash_atoms": cl["atoms"]} if cl.get("atoms") is not None else {}),
                **({"hydrogens_placed": cl["hydrogens"]} if cl.get("hydrogens") is not None else {}),
                # residues that got no hydrogens (no library or CCD entry): their hydrogens' clashes are not counted
                **({"hydrogens_missing": cl["hydrogens_missing"]} if cl.get("hydrogens_missing") else {}),
                **({"clash_note": cl["note"]} if cl.get("note") else {}),
                cis_peptides=int(((cis == 1) & ~nxt_pro).sum()), cis_pro=int(((cis == 1) & nxt_pro).sum()),
                twisted_peptides=int((cis == 2).sum()),
                residues_missing_atoms=cp["residues_missing_atoms"], atoms_missing=cp["atoms_missing"],
                chain_breaks=len(cp["chain_breaks"]), residues_missing=cp["residues_missing"], ca_only=cp["ca_only"],
                residues_truncated=cp["residues_truncated"],
                pucker_checked=int(np.isfinite(pk["pperp"]).sum()), pucker_outliers=int(pk["out"].sum()))
    return dict(summary=summ, key=r["key"], chain=r["chain"], num=r["num"], name=r["name"], kind=r["kind"],
                phi=bb["phi"], psi=bb["psi"], omega=om, rama=rama, rama_class=rc, cis=cis, cis_pro=nxt_pro,
                bond_z=bg["worst_z"], bond_what=bg["worst_what"], bond_out=bg["bond_out"], angle_out=bg["angle_out"],
                bond_wz=bg["bond_wz"], bond_ww=bg["bond_ww"], angle_wz=bg["angle_wz"], angle_ww=bg["angle_ww"],
                clashes=cl["per_residue"], clash_pairs=cl["pairs"], clash=cl, water_close=wc["dist"], water_partner=wc["what"],
                missing_atoms=cp["missing_atoms"], missing_names=cp["missing_names"], truncated=cp["truncated"],
                breaks=cp["chain_breaks"], pucker=pk["out"], pucker_what=pk["what"],
                residues=r)


# --------------------------------------------------------------------------------------------- problems per residue
# Every per-residue outlier the report counts, one definition each: the report's worst residues (modelval.worst_residues),
# the editor's problems list (modeltools.Checks -> the Exemplar fix queue, fixqueue.py) and the page's To check list
# (web/modelgeom.js residueProblems: the same rules on report.json's residue table; tests/test_problem_kinds.py runs both)
# call residue_problems. [kind, chip label, one-line help, minor]: a minor kind is listed and counted but is not a problem
# (never in All, never in the fix queue's To fix list unless its filter is chosen).
PROBLEMS = (
    ("rama", "Rama", "Ramachandran outliers: φ / ψ outside the allowed contours of their Top8000 class (Lovell et al. 2003)", False),
    ("ramaa", "Rama allowed", "allowed, not favoured φ / ψ: the residues that lower \"Ramachandran favoured\"", True),
    ("rotamer", "Rotamer", "side chains below the 0.3rd percentile of the Top8000 rotamers", False),
    ("cablam", "CaBLAM", "CaBLAM outliers: carbonyl directions unusual for the Cα trace (below 1 % of the reference; Williams et al. 2018)", False),
    ("cageom", "Cα geometry", "Cα geometry outliers: the Cα trace itself unusual (below 0.5 % of the reference; CaBLAM)", False),
    ("cbeta", "Cβ", "Cβ ≥ 0.25 Å from its ideal position from N, Cα, C (Lovell et al. 2003): a strained backbone or a wrong side chain; ≥ 1 Å: the Cα hand may be inverted", False),
    ("cis", "cis", "cis peptides not before a proline (rare in proteins: ~0.03 %)", False),
    ("cispro", "cis-Pro", "cis peptides before a proline (~5 % of prolines): check the density", True),
    ("twisted", "Twisted", "peptides with ω 30 - 150° from cis: neither cis nor trans", False),
    ("bond", "Bond", "bond lengths more than 4 σ from Engh & Huber (backbone, Cβ); counted bond by bond", False),
    ("angle", "Angle", "bond angles more than 4 σ from Engh & Huber (backbone, Cβ); counted angle by angle", False),
    ("disulfide", "Disulfide", "cysteine pairs that can close a disulfide but are not bonded (SG-SG ≤ 4.5 Å, Cβ-Cβ ≤ 5 Å, both χ1 able to reach it), or recorded as one and now apart", False),
    ("ssgeom", "SS geometry", "disulfides with SG-SG more than 0.1 Å from 2.05 Å, a Cβ-SG-SG angle more than 16° from 103.5°, or |χ3| below 40°", False),
    ("pucker", "Pucker", "RNA nucleotides whose sugar pucker (δ) disagrees with the distance of the 3′ phosphate from the glycosidic bond (≥ 2.9 Å: C3′-endo, below: C2′-endo; MolProbity, Chen et al. 2010)", False),
    ("clash", "Clash", "residues with a clash: two atoms overlapping by 0.4 Å or more (MolProbity's all-atom rule, hydrogens placed)", False),
    ("water", "Water", "waters nearer than 2.2 Å to an N / O or 2.8 Å to a C / S of another residue: inside that residue's density, not a water there", False),
    ("q", "Density", "Q-score more than 0.3 below the expected Q at the map's resolution (Pintilie et al. 2020)", False),
    ("missing", "Missing", "residues lacking heavy atoms of their amino acid", False),
)
PROBLEM_KINDS = tuple(p[0] for p in PROBLEMS)
MINOR_KINDS = tuple(p[0] for p in PROBLEMS if p[3])
Q_BELOW = 0.3                               # low Q: this far below the expected Q at the resolution
# disulfide geometry (disulfide.py: SS_BOND / SS_ANGLE, OUT_D_A, OUT_ANGLE, CHI3_MIN; tests/test_disulfide.py ties them)
SS_D, SS_A, SS_OUT_D, SS_OUT_ANGLE, SS_CHI3_MIN = 2.050, 103.5, 0.1, 16.0, 40.0
CBETA_HAND_A = 1.0                          # a C-beta this far off: said to be on the wrong side (the C-alpha's hand)


def _num(t: dict, k: str, i: int):
    """t[k][i] as a float, None when the column, the value or a finite number is not there."""
    c = t.get(k)
    if c is None or i >= len(c):
        return None
    try:
        v = float(c[i])
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _col(t: dict, k: str, i: int, default=""):
    c = t.get(k)
    return c[i] if c is not None and i < len(c) and c[i] is not None else default


def residue_problems(t: dict, i: int, q_expected: float | None = None) -> dict:
    """Residue i's problems {kind: text} in PROBLEM_KINDS order, from a per-residue table t (columns as the report's
    residue table: name, rama, rama_class, phi, psi, rotamer, cablam, cablam_ca, cbeta_dev, cis, cis_pro, omega, bond_out,
    bond_wz, bond_ww, angle_out, angle_wz, angle_ww, ss_state, ss_partner, ss_d, ss_a1, ss_a2, ss_chi3 (disulfide.columns),
    pucker, pucker_what (sugar_pucker), clashes, q, missing, missing_names; a column it lacks is not
    judged). Thresholds: the report's (MolProbity's where one exists)."""
    from . import cablam as cb
    from .restraints import ROT_OUTLIER
    if str(_col(t, "name", i)) in WATER:            # a water: only whether it sits where it cannot be
        d = _num(t, "water_close", i)
        return {"water": f"{d:.2f} Å from {_col(t, 'water_partner', i) or 'an atom'}"} if d is not None else {}
    f = {}
    rama = _num(t, "rama", i)
    if rama in (0.0, 1.0):
        phi, psi = _num(t, "phi", i), _num(t, "psi", i)
        where = f" ({_col(t, 'rama_class', i)}: φ {phi:.0f}°, ψ {psi:.0f}°)" if phi is not None and psi is not None else ""
        f["rama" if rama == 0 else "ramaa"] = ("Ramachandran outlier" if rama == 0 else "Ramachandran allowed") + where
    p = _num(t, "rotamer", i)
    if p is not None and p < ROT_OUTLIER:
        f["rotamer"] = f"rotamer outlier ({100 * p:.2f} % of Top8000)"
    c = _num(t, "cablam", i)
    if c is not None and c < cb.OUTLIER:
        f["cablam"] = f"CaBLAM outlier ({100 * c:.2f} %)"
    c = _num(t, "cablam_ca", i)
    if c is not None and c < cb.CA_OUTLIER:
        f["cageom"] = f"Cα geometry outlier ({100 * c:.2f} %)"
    d = _num(t, "cbeta_dev", i)
    if d is not None and d >= CBETA_OUTLIER_A:
        f["cbeta"] = f"Cβ {d:.2f} Å off" + (" (the Cα hand inverted?)" if d >= CBETA_HAND_A else "")
    cis = _num(t, "cis", i)
    if cis in (1.0, 2.0):
        om = _num(t, "omega", i)
        w = f" (ω {om:.0f}°)" if om is not None else ""
        if cis == 2:
            f["twisted"] = f"twisted peptide{w}"
        else:
            pro = bool(_col(t, "cis_pro", i, None)) if "cis_pro" in t else \
                AA_EXTRA.get(str(_col(t, "name", i + 1)), str(_col(t, "name", i + 1))) == "PRO"
            f["cispro" if pro else "cis"] = ("cis-Pro peptide" if pro else "cis peptide") + w
    if "bond_out" in t:
        for kind in ("bond", "angle"):
            n = int(_num(t, f"{kind}_out", i) or 0)
            if n:
                z = _num(t, f"{kind}_wz", i) or 0.0
                f[kind] = f"{_col(t, f'{kind}_ww', i) or kind} {z:.1f} σ" + (f" (+{n - 1} more)" if n > 1 else "")
    else:                                   # (an older report: the residue's worst bond or angle alone)
        z = _num(t, "bond_z", i)
        if z is not None and z > OUTLIER_SIGMA:
            what = str(_col(t, "bond_what", i) or "bond")
            f["angle" if what.startswith("angle") else "bond"] = f"{what} {z:.1f} σ"
    st = str(_col(t, "ss_state", i) or "")
    if st:
        p, d = str(_col(t, "ss_partner", i) or "?"), _num(t, "ss_d", i)
        dd = f"SG-SG {d:.2f} Å" if d is not None else "SG-SG ?"
        if st == "open":
            f["disulfide"] = f"disulfide not formed with {p} ({dd})"
        elif st == "broken":
            f["disulfide"] = f"disulfide broken: recorded with {p}, {dd}"
        elif st == "formed":
            a1, a2, c3 = _num(t, "ss_a1", i), _num(t, "ss_a2", i), _num(t, "ss_chi3", i)
            if None not in (d, a1, a2, c3) and (abs(d - SS_D) > SS_OUT_D or max(abs(a1 - SS_A), abs(a2 - SS_A)) > SS_OUT_ANGLE
                                                 or abs(c3) < SS_CHI3_MIN):
                f["ssgeom"] = f"disulfide with {p}: {dd}, Cβ-SG-SG {a1:.0f}° / {a2:.0f}°, χ3 {c3:.0f}°"
    if int(_num(t, "pucker", i) or 0):
        f["pucker"] = str(_col(t, "pucker_what", i) or "sugar pucker against the base - phosphate distance")
    n = int(_num(t, "clashes", i) or 0)
    if n > 0:
        f["clash"] = f"{n} clash{'es' if n > 1 else ''}"
    q = _num(t, "q", i)
    if q_expected is not None and q is not None and q < q_expected - Q_BELOW:
        f["q"] = f"low Q {q:.2f} (expected {q_expected:.2f})"
    n = int(_num(t, "missing", i) or 0)
    if n > 0:
        nm = _col(t, "missing_names", i)
        f["missing"] = f"{n} atom{'s' if n > 1 else ''} missing" + (f" ({nm})" if nm else "")
    return {k: f[k] for k in PROBLEM_KINDS if k in f}


def problem_weight(kind: str, text: str) -> int:
    """How many the report counts for one residue's problem: bond / angle outliers one by one (as its bond_outliers /
    angle_outliers; residue_problems writes "(+n more)"), every other kind one per residue."""
    if kind in ("bond", "angle"):
        m = re.search(r"\(\+(\d+) more\)", str(text))
        return 1 + int(m.group(1)) if m else 1
    return 1


def problem_counts(t: dict, q_expected: float | None = None) -> dict:
    """{kind: count} over a residue table (problem_weight per residue)."""
    out = dict.fromkeys(PROBLEM_KINDS, 0)
    for i in range(len(t.get("name", t.get("key", [])))):
        for k, text in residue_problems(t, i, q_expected).items():
            out[k] += problem_weight(k, text)
    return out


# --------------------------------------------------------------------------------------------- problems of the whole model
RAMA_Z_LIMIT = 2.0                          # |Rama-Z| beyond this: unusual (Sobolev et al. 2020)
RMSZ_LIMIT = 1.0                            # bond / angle rmsZ above this: wider than the library's own spread
CLASHSCORE_LIMIT = 10.0                     # MolProbity's all-atom clashscore above this: a problem. One limit at every
# resolution, chosen against the wwPDB validation reports' clashscore of the deposited cryo-EM models
# (scripts/clashscore_wwpdb_percentiles.py, 37,344 entries): 10 is their 75th percentile at 3.0 - 3.5 A, where most maps
# are (9.9; 17 % of the models at 2.5 - 3.0 A read 10 or more, 24 % at 3.0 - 3.5 A, 35 % at 3.5 - 4.0 A, 10 % at
# 2.0 - 2.5 A), RefineModel's outputs read a median 2.3 (21 held-out maps, phenix.molprobity) and the report warns
# above 20 (the worst 2 - 7 % at 2.5 - 4.0 A). A limit at a percentile of the models of similar resolution would rise
# to 12 at 3.5 - 4 A and 15 at 4 - 5 A, where deposited models are worse, not where clashes are harder to remove (they
# are a restraint's matter at any resolution): not taken. The problem's text states the percentile instead
# (clash_percentile).
# The deposited cryo-EM models' clashscore by resolution: (upper resolution edge in A, clashscore at CLASH_POINTS)
CLASH_POINTS = (10, 25, 50, 75, 90, 95, 99)
CLASHSCORE_PEERS = ((2.0, (0.8, 1.8, 3.2, 5.4, 7.4, 8.9, 16.8)), (2.5, (1.4, 2.8, 4.6, 6.9, 9.9, 13.0, 19.8)),
                    (3.0, (2.2, 3.8, 5.9, 8.6, 12.0, 14.9, 24.9)), (3.5, (2.6, 4.5, 6.8, 9.9, 14.1, 18.0, 35.6)),
                    (4.0, (2.9, 5.0, 7.9, 12.1, 17.7, 23.2, 44.2)), (5.0, (2.6, 5.4, 8.9, 14.8, 24.6, 33.7, 70.9)),
                    (10.0, (1.0, 3.9, 9.4, 19.6, 37.6, 59.4, 144.7)))
CLASH_PEERS_FROM = 1.5                      # no bin below this resolution (too few cryo-EM models), none from 10 A
HEAVY_CONTACTS_LIMIT = 5.0                  # the same for a summary that has heavy-atom contacts only (clash_number)
RAMA_Z_SHOW = 8                             # residues named for a negative Rama-Z


def clash_percentile(score, resolution_a) -> dict | None:
    """Where an all-atom clashscore stands among the cryo-EM models deposited at a similar resolution (the wwPDB
    validation reports' clashscore, CLASHSCORE_PEERS): {pct: the share (%) of them with a lower clashscore, whole
    number, linear between the table's percentiles, "< 10" / "> 99" outside them as 10 / 99 with `open` "below" /
    "above"; lo, hi: the resolution bin in A}. None without a resolution inside 1.5 - 10 A. web/modelgeom.js
    clashPercentile is the same."""
    try:
        v, r = float(score), float(resolution_a)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(v) and math.isfinite(r)) or r < CLASH_PEERS_FROM or r >= CLASHSCORE_PEERS[-1][0]:
        return None
    lo = CLASH_PEERS_FROM
    for hi, pts in CLASHSCORE_PEERS:
        if r < hi:
            break
        lo = hi
    if v < pts[0]:
        return dict(pct=CLASH_POINTS[0], open="below", lo=lo, hi=hi)
    if v >= pts[-1]:
        return dict(pct=CLASH_POINTS[-1], open="above", lo=lo, hi=hi)
    for i in range(len(pts) - 1):
        if v < pts[i + 1]:
            f = (v - pts[i]) / (pts[i + 1] - pts[i])
            return dict(pct=int(math.floor(CLASH_POINTS[i] + f * (CLASH_POINTS[i + 1] - CLASH_POINTS[i]) + 0.5)), open="", lo=lo, hi=hi)
    return None


def clash_percentile_text(score, resolution_a) -> str:
    """'higher than that of 83 % of the cryo-EM models deposited at 2.5 - 3.0 Å' ('' without a resolution)."""
    c = clash_percentile(score, resolution_a)
    if c is None:
        return ""
    much = {"below": "fewer than ", "above": "more than "}.get(c["open"], "")
    return f"higher than that of {much}{c['pct']} % of the cryo-EM models deposited at {c['lo']:.1f} - {c['hi']:.1f} Å"


def model_problems(S: dict, restrained: bool = False, residues: dict | None = None) -> list:
    """The whole model's numbers outside their accepted range, each {kind, label, value, text, fix, residues}: Rama-Z
    (whole, helix, sheet, loop) |z| > 2, bond / angle rmsZ > 1, clashscore > 10 (CLASHSCORE_LIMIT, at every resolution;
    with the summary's resolution_a the text says where the score stands among deposited cryo-EM models of similar
    resolution; web/modelgeom.js modelProblems is the same). residues: {key, rama_z, ss} per residue (the report's table) names the residues that pull a negative Rama-Z
    down most (the lowest per-residue scores of that part). restrained: refined under the same Top8000 tables."""
    def fin(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) else None
    out = []
    for part, code in (("whole", "W"), ("helix", "H"), ("sheet", "S"), ("loop", "L")):
        z = fin(S.get(f"rama_z_{part}"))
        if z is None or abs(z) <= RAMA_Z_LIMIT:
            continue
        n, sd = S.get(f"rama_z_{part}_n"), fin(S.get(f"rama_z_{part}_sd"))
        head = f"Rama-Z ({part}) {z:+.2f}" + (f" ± {sd:.2f}" if sd is not None else "") + (f", {n} residues" if n else "")
        keys = []
        if z < 0:
            text = (f"{head}: more residues in sparse regions of the Ramachandran plot than reference structures have "
                    "(negative: an unusual φ / ψ distribution; Sobolev et al. 2020)")
            fix = "review the residues listed, least likely φ / ψ first: a peptide flip or backrub where the density allows, then refine"
            if residues and residues.get("rama_z") is not None:
                ss = residues.get("ss") or [None] * len(residues["key"])
                sc = sorted((fin(v), str(k)) for k, v, s in zip(residues["key"], residues["rama_z"], ss)
                            if fin(v) is not None and (code == "W" or s == code))
                keys = [k for _v, k in sc[:RAMA_Z_SHOW]]
        else:
            text = (f"{head}: φ / ψ crowd the most populated regions more than reference structures do (positive: "
                    "suspiciously ideal, as a model held there by Ramachandran restraints)")
            fix = "re-refine with a lower Ramachandran restraint weight (or none) and judge it by the map; no residue is wrong on its own"
        if restrained:
            text += "; refined under the same Top8000 tables, so it mostly reports the restraints"
        out.append(dict(kind=f"rama_z_{part}", label=f"Rama-Z ({part})", value=round(z, 2), text=text, fix=fix, residues=keys))
    for k, label, what, chip in (("bond_rmsz", "Bond rmsZ", "bond lengths", "Bond"), ("angle_rmsz", "Angle rmsZ", "bond angles", "Angle")):
        v = fin(S.get(k))
        if v is not None and v > RMSZ_LIMIT:
            out.append(dict(kind=k, label=label, value=round(v, 2),
                            text=f"{label} {v:.2f}: the {what} spread wider than the Engh & Huber library's own sd (rmsZ 1)",
                            fix=f"regularize or refine the residues of the {chip} filter; with many, refine the whole model at a lower map weight",
                            residues=[]))
    v, kind = clash_number(S)
    if kind == "all-atom" and v > CLASHSCORE_LIMIT:
        peers = clash_percentile_text(v, S.get("resolution_a"))
        out.append(dict(kind="clash_score", label="Clashscore", value=round(v, 1),
                        text=f"Clashscore {v:.1f}: above {CLASHSCORE_LIMIT:g} clashes per 1000 atoms (MolProbity's all-atom clashscore: hydrogens placed, overlaps of 0.4 Å or more)"
                             + (f"; {peers}" if peers else ""),
                        fix="the Clash filter lists the residues: rotamer auto-fit for side chains, refine here for the rest",
                        residues=[]))
    elif kind == "heavy" and v > HEAVY_CONTACTS_LIMIT:
        out.append(dict(kind="clash_score", label="Heavy-atom contacts", value=round(v, 1),
                        text=f"Heavy-atom contacts {v:.1f} per 1000 atoms: above {HEAVY_CONTACTS_LIMIT:g} (no hydrogens placed: not a clashscore, which counts more pairs)",
                        fix="the Clash filter lists the residues: rotamer auto-fit for side chains, refine here for the rest",
                        residues=[]))
    return out
