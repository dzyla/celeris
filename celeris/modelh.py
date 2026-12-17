# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Dawid Zyla
#
# This file is licensed under the Apache License, Version 2.0 (celeris/licenses/Apache-2.0.txt), not under the Celeris
# licence, so that anyone may use, change and share it free of charge. It is written anew in Python / NumPy and
# follows the hydrogen placement and scoring rules and parameters of Reduce 4.16 and the contact rules of Probe 2.26
# (Richardson Laboratory, Duke University; Apache License 2.0). Their notices: celeris/licenses/NOTICE.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
# the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0. Unless required by
# applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language
# governing permissions and limitations under the License.
"""Hydrogens and all-atom contacts: MolProbity's clashscore (Reduce places the hydrogens, Probe counts the contacts;
Word et al. 1999a, 1999b), reproduced rule by rule against phenix.molprobity 2.1 (scripts/hydrogen_check.py).

`add_hydrogens(m)`: the hydrogens of every residue the restraint library knows (geostd's atoms; electron-cloud X-H
lengths C-H 0.97 A, aromatic C-H 0.93, N-H 0.86, NH3+ 0.89, O-H 0.84, S-H 1.2), with the wwPDB's names (WWPDB_H); a
ligand the library lacks gets its CCD entry's hydrogens (ccd=). As Reduce: CH / CH2 / CH3 / aromatic CH / NH2 ride on
their heavy atoms by Reduce's own plan arithmetic (types 2, 3 and 5: CH2 at +-126.5 deg, staggered cones, the peptide H
at 0.48 of the C-N-CA exterior angle), methyls staggered (an acetyl methyl syn to its C=O, a base methyl or one on a flat
ligand ring one of two sets by contacts); OH / SH / NH3+ turned by Reduce's search and score
(reduce 4.16 source: probe radius 0, so only hydrogen bonds and bumps count and a group touching nothing keeps 180 deg;
contacts within 3 bonds of each scoring atom dropped; OH tried toward each acceptor in reach and at its angle of least
bump, NH3+ at 180 / 210 / 150 / 240, then 1-deg steps; rotors whose parents lie within 5 A placed together over every
combination; waters with occupancy < 0.66 or B >= 40 ignored, the others given Reduce's phantom donor hydrogens); His
protonated on NE2 or ND1 by Reduce's score of its ring (FlipMemo: the nine ring atoms, both N accepting while one
carries the H), NE2 where nothing decides, the N away from a bound metal; both N only with his_both (Write with H:
Reduce's default orientation penalty 0.05; MolProbity's clashscore runs Reduce with -pen9999, which never takes it);
Asn / Gln / His not flipped (MolProbity's clashscore penalises flips away); no hydrogen on an atom whose library neighbour is
missing (a truncated side chain), on a water, or on an N without a peptide link unless it is a chain's residue 1
(NH3+). Input hydrogens are replaced. rotor_clearance (Write with H): no OH / SH / NH3+ hydrogen nearer a heavy atom
than ROTOR_CLEARANCE.

`contacts(m)`: Probe's rules on a model with hydrogens. Radii: Probe's electron-cloud set (aliphatic H 1.22 A, polar
and aromatic H 1.05, C 1.70, aromatic C 1.75, carbonyl C 1.65, N 1.55, O 1.40, S 1.80, metals as ions). Bonds by
distance (covalent radii + 0.2 A; a hydrogen only within its residue). A pair joined by <= 3 bonds, or 4 when an end is
a hydrogen, along atoms that all touch the source, never touches. A dot on an atom's surface (Probe's dot pattern, 16
per A^2; none inside the atoms bonded to it) belongs to the atom it lies deepest in among those its probe sphere
reaches; a pair clashes when such a dot is >= 0.4 A deep. Only polar hydrogens donate (a Pro N, an unprotonated His N or
a ligand's N / O does not); a donor / acceptor pair not charged alike is a hydrogen bond, never a clash; a water without
hydrogens gets Probe's phantom hydrogens toward its acceptors. Clashscore = clashes x 1000 / atoms with occupancy > 0.1
(hydrogens counted, waters not). On 28 deposited cryo-EM models (1.5-7 A) the contacts on Reduce's own hydrogens give
phenix.molprobity's clash list pair for pair (8,441 of 8,441); on 1,050 further cryo-EM models all but 56 of 474,224
pairs, and with the hydrogens placed here the clashscore differs by +0.004 +- 0.125 (r 0.9999); 98 % of the Ser / Thr /
Tyr hydroxyl H within 30 deg of Reduce's, 98 % of the His states Reduce's (on 262 neutron structures 670 of 687)
(records/data/hydrogen-check-em.json for the cryo-EM models). Against phenix.clashscore (Phenix
2.1-6048: Reduce 4.16.250520, Probe 2.26.021123) on 160 further cryo-EM entries (1.5 - 4.5 A; scripts/hydrogen_check.py
strata) the clashscore at 2 decimals is the same within 0.01 for 115 and within 0.1 for 155, largest difference 0.54
(a glycan residue whose CCD entry differs from Reduce's dictionary); of Reduce's 2,778,349 hydrogens 41 are not placed,
and those of all but 3,986 parent atoms lie within 0.02 A of ours. What is left is mostly the choice of OH / NH3+ rotor orientations and His tautomers, where
Reduce's search over groups of rotors differs from this one in its details (Reduce also turns a rotor step by step from
its last angle, so its orientations drift by up to ~0.1 deg).
"""
from __future__ import annotations

import math

import numpy as np

from . import pathmap
from .modelrecheck import checkpoint as _checkpoint

try:
    from . import _mapstats as _contacts
except ImportError:
    _contacts = None

# --------------------------------------------------------------------------------------------- Probe's atom table
# radii (electron cloud) and covalent radii from Probe's atomprops.h; "M" metal (charged +), "I" halide ion (charged -)
_PROBE = {
    "C": (1.70, 0.77, ""), "N": (1.55, 0.70, ""), "O": (1.40, 0.66, ""), "P": (1.80, 1.10, ""), "S": (1.80, 1.04, ""),
    "AS": (2.00, 1.21, ""), "SE": (1.90, 1.17, ""), "F": (1.30, 0.58, "I"), "CL": (1.77, 0.99, "I"),
    "BR": (1.95, 1.14, "I"), "I": (2.10, 1.33, "I"), "LI": (0.60, 1.34, "M"), "NA": (0.95, 1.69, "M"),
    "AL": (0.50, 1.24, "M"), "K": (1.33, 2.07, "M"), "MG": (0.65, 1.39, "M"), "CA": (0.99, 1.73, "M"),
    "MN": (0.80, 1.54, "M"), "FE": (0.74, 1.48, "M"), "CO": (0.70, 1.44, "M"), "NI": (0.66, 1.40, "M"),
    "CU": (0.72, 1.46, "M"), "ZN": (0.71, 1.45, "M"), "RB": (1.48, 2.22, "M"), "SR": (1.10, 1.84, "M"),
    "MO": (0.93, 1.67, "M"), "AG": (1.26, 2.00, "M"), "CD": (0.91, 1.65, "M"), "IN": (0.81, 1.55, "M"),
    "CS": (1.69, 2.43, "M"), "BA": (1.29, 2.03, "M"), "AU": (1.10, 1.84, "M"), "HG": (1.00, 1.74, "M"),
    "TL": (1.44, 2.18, "M"), "PB": (0.84, 1.58, "M"), "V": (0.79, 1.53, "M"), "CR": (0.73, 1.47, "M"),
    "TE": (0.97, 1.71, "M"), "SM": (1.08, 1.82, "M"), "GD": (1.05, 1.79, "M"), "YB": (1.14, 1.88, "M"),
    "W": (0.66, 1.40, "M"), "PT": (0.63, 1.37, "M"), "U": (1.03, 1.77, "M"), "B": (0.20, 0.86, ""),
    "SI": (2.10, 1.17, "M"), "SC": (0.68, 0.44, "M"), "TI": (0.75, 1.49, "M"), "GA": (0.53, 1.27, "M"),
    "Y": (0.90, 1.64, "M"), "ZR": (0.77, 1.51, "M"), "SN": (0.71, 1.45, "M"), "LA": (1.03, 1.77, "M"),
    "CE": (0.87, 1.61, "M"), "EU": (1.31, 1.85, "M"), "TB": (1.05, 1.59, "M"), "PD": (1.05, 1.59, "M"),
    "RU": (0.82, 1.36, "M"), "RH": (0.76, 1.30, "M"), "OS": (0.78, 1.32, "M"), "IR": (0.80, 1.34, "M"),
    "RE": (0.77, 1.31, "M"), "BI": (1.17, 1.71, "M"), "HE": (1.60, 0.00, ""), "BE": (0.31, 0.90, "M"),
    "NE": (1.60, 0.00, ""), "AR": (1.89, 0.00, ""), "GE": (0.60, 1.34, "M"), "KR": (2.01, 1.15, ""),
    "SB": (2.20, 1.41, "M"), "XE": (2.18, 1.28, ""), "FR": (1.94, 2.68, "M"), "RA": (1.62, 2.36, "M"),
    "TH": (1.08, 1.82, "M"), "NB": (0.86, 1.40, "M"), "TC": (0.71, 1.25, "M"), "PR": (1.11, 1.65, "M"),
    "ND": (1.10, 1.64, "M"), "PM": (1.15, 1.89, "M"), "DY": (1.05, 1.59, "M"), "HO": (1.04, 1.58, "M"),
    "ER": (1.03, 1.57, "M"), "TM": (1.02, 1.56, "M"), "LU": (1.02, 1.56, "M"), "HF": (0.85, 1.46, "M"),
    "TA": (0.86, 1.40, "M"), "PO": (0.99, 1.53, "M"), "AT": (0.91, 1.45, "M"), "RN": (2.50, 1.25, ""),
    "AC": (1.30, 2.00, "M"), "PA": (1.10, 1.85, "M"), "NP": (1.00, 1.72, "M"), "PU": (1.00, 1.67, "M"),
    "AM": (1.00, 1.63, "M"), "CM": (1.00, 1.60, "M"), "BK": (1.00, 1.58, "M"), "CF": (1.00, 1.57, "M"),
    "ES": (1.00, 1.56, "M"), "FM": (1.00, 1.55, "M"), "MD": (1.00, 1.55, "M"), "NO": (1.00, 1.55, "M"),
}
R_UNKNOWN, COV_UNKNOWN = 1.05, 0.77
_PROBE_GUESS = {"H": "H", "D": "H", "C": "C", "N": "N", "O": "O", "P": "P", "S": "S", "I": "I", "K": "K", "V": "V",
                "W": "W", "U": "U"}         # Probe's identifyAtom fallback: element by the atom name's second letter
R_H, R_H_POLAR, R_C_AROM, R_C_CO = 1.22, 1.05, 1.75, 1.65     # aliphatic H; polar / aromatic H; aromatic C; C=O carbon
COV_H, BOND_SLACK = 0.30, 0.20
CLASH = 0.4                     # a serious clash: >= 0.4 A overlap (MolProbity)
DOT_DENSITY = 16.0              # dots per A^2 (Probe's default)
OCC_MIN = 0.1                   # phenix.molprobity's Probe selection "ogt10"
PROBE_R = 0.25                  # Probe's probe radius: a dot interacts with atoms its probe sphere reaches

WATER = {"HOH", "WAT", "DOD", "H2O", "TIP", "SOL", "MTO"}
AA = set("GLY ALA VAL PHE PRO MET ILE LEU ASP GLU LYS ARG SER THR TYR HIS CYS ASN GLN TRP ASX GLX ACE FOR NH2 NME "
         "MSE AIB ABU PCA".split())
NA = set("C G A T U CYT GUA ADE THY URA CTP CDP CMP GTP GDP GMP ATP ADP AMP TTP TDP TMP UTP UDP UMP GSP H2U PSU 1MG "
         "2MG M2G 7MG 5MC 5MU T6A 1MA RIA OMC OMG YG I DA DT DC DG DI AR UR TR GR CR".split())


def _table(spec: str) -> dict:
    """"RES RES: ATOM ATOM; ..." -> {res: {atoms}} (one residue may appear in several clauses)."""
    out: dict = {}
    for clause in spec.split(";"):
        if ":" not in clause:
            continue
        rr, aa = clause.split(":")
        for r in rr.split():
            out.setdefault(r, set()).update(aa.split())
    return out


_U, _T = "U URA UTP UDP UMP UR", "T THY TTP TDP TMP 5MU DT TR"
_A, _C = "A ADE ATP ADP AMP 1MA RIA T6A DA AR", "C CYT CTP CDP CMP 5MC OMC DC CR"
_G = "G GUA GTP GDP GMP GSP 2MG M2G 7MG OMG DG GR"
# Probe's aromatic atoms (radius: aromatic H / C); ring atoms marked * also accept hydrogen bonds on their face
AROMATIC = _table(f"PHE: HD1 HD2 HE1 HE2 HZ CG CD1 CD2 CE1 CE2 CZ; HIS: HD1 HD2 HE1 HE2 ND1 CD2 CE1 NE2 CG; "
                  f"TYR: HD1 HD2 HE1 HE2 CG CD1 CD2 CE1 CE2 CZ; TRP: HD1 HE1 HE3 HZ2 HZ3 HH2 CG CD1 NE1 CD2 CE2 CE3 CZ2 "
                  f"CZ3 CH2; {_U}: H3 HN3 H5 H6; {_T}: H3 HN3 H6; {_A}: H8 H2; {_C}: H5 H6; {_G}: H8 H1 HN1; "
                  f"YG 1MG: H8; PSU: H6 H1 HN1 H3 HN3; I DI: H8 H2 H1 HN1; {_U} PSU: N1 C2 N3 C4 C5 C6; "
                  f"{_T}: N1 C2 N3 C4 C5 C6; {_A} I DI: N1 C2 N3 C4 C5 C6 N7 C8 N9; {_C}: N1 C2 N3 C4 C5 C6; "
                  f"{_G} 1MG: N1 C2 N3 C4 C5 C6 N7 C8 N9; HEM: NA C1A C2A C3A C4A NB C1B C2B C3B C4B NC C1C C2C C3C "
                  f"C4C ND C1D C2D C3D C4D")
FACE = _table(f"PHE TYR: CG CD1 CD2 CE1 CE2 CZ; TRP: CD2 CE2 CE3 CZ2 CZ3 CH2; {_U} PSU {_T} {_C}: N1 C2 N3 C4 C5 C6; "
              f"{_A} I DI {_G} 1MG: N1 C2 N3 C4 C5 C6 N7 C8 N9; YG: N1 C2 N3 C4 C5 C6 N7 C8 N9 N2 C11 C12; "
              f"HEM: NA C1A C2A C3A C4A NB C1B C2B C3B C4B NC C1C C2C C3C C4C ND C1D C2D C3D C4D")
_AA_ALL = " ".join(sorted(AA))
_NA_ALL = " ".join(sorted(NA))
# Probe's donor / acceptor table: an atom it names a donor is no default acceptor (with hydrogens written out the
# donor role itself goes to the polar hydrogens alone: atom_types)
DONOR = _table(f"{_AA_ALL}: N NT; ASN: ND2; GLN: NE2; LYS: NZ; ARG: NE NH1 NH2; HIS: ND1 NE2; SER: OG; THR: OG1; "
               f"TYR: OH; TRP: NE1; {_NA_ALL}: O2' O2*; {_U} H2U PSU DU: N3; PSU: N1; {_T}: N3; {_A}: N6; "
               f"{_C}: N4; G GUA GTP GDP GMP GSP OMG 7MG DG GR 2MG: N1 N2; 1MG: N2; M2G: N1; T6A: N6 N11")
ACCEPTOR = _table(f"{_AA_ALL}: O OXT; ASN: OD1; GLN: OE1; ASP: OD1 OD2; GLU: OE1 OE2; HIS: ND1 NE2; SER: OG; "
                  f"THR: OG1; TYR: OH; CYS: SG; MET: SD; MSE: SE; {_NA_ALL}: O2' O2* OP1 OP2 O1P O2P O3' O5' O3* O5*; "
                  f"{_U} H2U PSU DU {_T}: O2 O4; {_A}: N1 N3 N7; 1MA I DI: N3 N7; {_C}: O2 N3; "
                  f"{_G} 1MG: O6 N3 N7; 7MG: O6 N3")
NEGATIVE = _table("ASP: OD1 OD2; GLU: OE1 OE2; HEM: O1A O2A O1D O2D")
POSITIVE = _table("LYS: NZ HZ1 HZ2 HZ3; ARG: NE NH1 NH2 HE HH11 HH12 HH21 HH22")
_NA_CHARGED = {"P", "O1P", "O2P", "PA", "PB", "PG", "O1A", "O2A", "O3A", "O1B", "O2B", "O3B", "O1G", "O2G", "O3G", "S1G"}
_CARBONYL = {"ASP": "CG", "ASN": "CG", "ASX": "CG", "GLU": "CD", "GLN": "CD", "GLX": "CD"}


def _el(m) -> np.ndarray:
    e = np.char.upper(np.char.strip(np.asarray(m.element).astype(str)))
    return np.where(e == "D", "H", e)


def _res_index(m) -> np.ndarray:
    """A residue number per atom: chain, number (with insertion code) and name."""
    ch, num, nm = (np.asarray(a).astype(str) for a in (m.chain, m.resseq, m.resname))
    n = len(ch)
    new = np.ones(n, bool)
    if n > 1:
        new[1:] = (ch[1:] != ch[:-1]) | (num[1:] != num[:-1]) | (nm[1:] != nm[:-1])
    return np.cumsum(new) - 1


def _compatible(alt_a, alt_b) -> np.ndarray:
    return (alt_a == "") | (alt_b == "") | (alt_a == alt_b)


# --------------------------------------------------------------------------------------------- atom types
def _h_parent(h: str, names: list, dist: list):
    """Which of these heavy atoms (names, distances) is hydrogen h's parent by name, as Probe's connection table has
    it: HOx -> Ox, else the longest name whose part after the element letter starts h's part after its H (HD21 -> ND2,
    H1' -> C1', HA -> CA; H / H1-H3 of an amino acid -> N), ties by distance. None: no name fits."""
    if h.startswith("HO") and ("O" + h[2:]) in names:
        return names.index("O" + h[2:])
    best, blen = None, -1
    for k, nm in enumerate(names):
        tail = nm[1:]
        if tail and h[1:].startswith(tail) and (len(tail) > blen or (len(tail) == blen and dist[k] < dist[best])):
            best, blen = k, len(tail)
    if best is None and "N" in names and h in ("H", "H1", "H2", "H3", "HN"):
        best = names.index("N")
    return best


def atom_types(m) -> dict:
    """Probe's typing of a model with hydrogens: radius, covalent radius, donor / acceptor, charge (+1 / -1 / 0), water,
    hydrogen, residue index, bonds (i < j) and the parent of each hydrogen (-1: none or not a hydrogen)."""
    from scipy.spatial import cKDTree
    el = _el(m)
    n = len(el)
    rn = np.char.strip(np.asarray(m.resname).astype(str))
    an = np.char.strip(np.asarray(m.name).astype(str))
    an = np.char.replace(an, "*", "'")
    alt = np.char.strip(np.asarray(m.alternate_ids()).astype(str))
    ri = _res_index(m)
    is_h = el == "H"
    water = np.isin(rn, list(WATER))
    tab = [_PROBE.get(e) for e in el]
    for k in np.flatnonzero([t is None for t in tab]):    # an unknown element (UNX: "X"): Probe's guess from the name's
        if not is_h[k]:                                    # second letter (UNK -> N), for its radius and bonds
            tab[k] = _PROBE.get(_PROBE_GUESS.get(an[k][1:2], "C"))
    rad = np.array([R_H if h else (t[0] if t else R_UNKNOWN) for h, t in zip(is_h, tab)], float)
    cov = np.array([COV_H if h else (t[1] if t else COV_UNKNOWN) for h, t in zip(is_h, tab)], float)
    kind = np.array([t[2] if t else "" for t in tab])
    # bonds by distance: covalent radii + 0.2 A, not closer than their sum - 0.6 A; a hydrogen only within its residue
    bonds = np.zeros((0, 2), int)
    if n > 1:
        pairs = cKDTree(np.asarray(m.xyz, float)).query_pairs(2 * max(cov.max(), 1.0) + BOND_SLACK, output_type="ndarray")
        if len(pairs):
            i, j = pairs[:, 0], pairs[:, 1]
            d = np.linalg.norm(m.xyz[i] - m.xyz[j], axis=1)
            s = cov[i] + cov[j]
            ok = (d < s + BOND_SLACK) & (d > s - 0.6) & _compatible(alt[i], alt[j])
            ok &= ~(is_h[i] & is_h[j])
            ok &= ~((is_h[i] | is_h[j]) & (ri[i] != ri[j]))
            # Probe bonds a hydrogen of a residue in its connection table only to its named parent (an amino acid's
            # or nucleotide's H with more than one heavy atom of its residue in reach: the one _h_parent names)
            std_ = np.isin(rn, list(AA)) | np.isin(rn, list(NA))
            hx = np.where(is_h[i], i, j)
            ox = np.where(is_h[i], j, i)
            onlyh = ok & (is_h[i] ^ is_h[j]) & std_[hx]
            if onlyh.any():
                cnt = np.bincount(hx[onlyh], minlength=n)
                for k in np.flatnonzero(onlyh & (cnt[hx] > 1)):
                    cands = [int(q) for q in ox[onlyh & (hx == hx[k])]]
                    want = _h_parent(an[hx[k]], [an[q] for q in cands],
                                     [float(np.linalg.norm(m.xyz[q] - m.xyz[hx[k]])) for q in cands])
                    if want is not None and cands[want] != ox[k]:
                        ok[k] = False
            bonds = np.sort(pairs[ok], axis=1)
    parent = np.full(n, -1)
    if len(bonds):
        hb = bonds[is_h[bonds[:, 0]] ^ is_h[bonds[:, 1]]]
        hh = np.where(is_h[hb[:, 0]], hb[:, 0], hb[:, 1])
        hp = np.where(is_h[hb[:, 0]], hb[:, 1], hb[:, 0])
        dd = np.linalg.norm(m.xyz[hh] - m.xyz[hp], axis=1)
        order = np.argsort(-dd)                 # the nearest parent written last wins
        parent[hh[order]] = hp[order]
    pel = np.where(parent >= 0, el[np.maximum(parent, 0)], "")
    polar_h = is_h & np.isin(pel, ("N", "O", "S"))
    aa, na = np.isin(rn, list(AA)), np.isin(rn, list(NA))
    arom = np.array([a in AROMATIC.get(r, ()) for r, a in zip(rn, an)], bool) & (aa | na | (rn == "HEM"))
    rad[is_h & (polar_h | arom)] = R_H_POLAR
    rad[(el == "C") & arom] = R_C_AROM
    co = (el == "C") & ((aa & (an == "C")) | np.array([_CARBONYL.get(r) == a for r, a in zip(rn, an)], bool))
    rad[co] = R_C_CO
    # donors / acceptors
    don, acc = np.zeros(n, bool), np.zeros(n, bool)
    nos = np.isin(el, ("N", "O", "S"))
    std = aa | na
    don[std] = [a in DONOR.get(r, ()) for r, a in zip(rn[std], an[std])]
    acc[std] = [a in ACCEPTOR.get(r, ()) for r, a in zip(rn[std], an[std])]
    acc |= np.array([a in FACE.get(r, ()) for r, a in zip(rn, an)], bool)       # (aromatic faces: also heme's)
    acc |= std & nos & ~don & ~acc               # Probe's default for N / O / S of a standard residue
    het = ~std & ~water & nos
    acc |= het
    acc |= water & (el == "O")
    acc |= (kind == "I")
    # with hydrogens written out, only polar hydrogens donate (phenix.molprobity's Probe 2.26: a Pro N, an unprotonated
    # His N or a ligand's N / O is no donor - measured on its clash lists)
    don[:] = False
    don[polar_h] = True
    # charges
    chg = np.zeros(n, int)
    chg[[a in NEGATIVE.get(r, ()) for r, a in zip(rn, an)]] = -1
    chg[[a in POSITIVE.get(r, ()) for r, a in zip(rn, an)]] = 1
    chg[aa & (an == "OXT")] = -1
    chg[na & np.isin(an, list(_NA_CHARGED))] = -1
    chg[kind == "M"] = 1
    chg[kind == "I"] = -1
    return dict(el=el, radius=rad, cov=cov, donor=don, acceptor=acc, charge=chg, water=water, is_h=is_h, res=ri,
                alt=alt, bonds=bonds, parent=parent, polar_h=polar_h, names=an, resnames=rn)


def _phantoms(x, t, use):
    """Probe's phantom hydrogens of waters without hydrogens: one toward each acceptor touching the water O (one per
    aromatic ring, the nearest), 1.0 A out shortened by the overlap past a 0.6 A hydrogen bond. They only take part in
    hydrogen bonds. Returns positions and their water's conformer."""
    from scipy.spatial import cKDTree
    el, rad = t["el"], t["radius"]
    w = np.flatnonzero(t["water"] & (el == "O") & use)
    has_h = np.zeros(len(x), bool)
    has_h[t["parent"][t["parent"] >= 0]] = True
    w = w[~has_h[w]]
    accs = np.flatnonzero(t["acceptor"] & use)
    if not len(w) or not len(accs):
        return np.zeros((0, 3)), np.zeros(0, str)
    tree = cKDTree(x[accs])
    pos, alts = [], []
    arom_names = np.array([a in AROMATIC.get(r, ()) for r, a in zip(t["resnames"], t["names"])], bool)
    for o in w:
        cand = accs[tree.query_ball_point(x[o], rad[o] + rad.max() + 2 * PROBE_R)]
        cand = cand[(cand != o) & _compatible(t["alt"][o], t["alt"][cand])]
        if not len(cand):
            continue
        d = np.linalg.norm(x[cand] - x[o], axis=1)
        cand, d = cand[d < rad[o] + rad[cand] + 2 * PROBE_R], d[d < rad[o] + rad[cand] + 2 * PROBE_R]
        gap = d - (rad[cand] + 2.0)
        keep, ring = [], {}
        for k, (a, g) in enumerate(zip(cand, gap)):
            if arom_names[a]:
                r_ = t["res"][a]
                if r_ in ring:
                    if g < gap[ring[r_]]:
                        keep[keep.index(ring[r_])] = k
                        ring[r_] = k
                    continue
                ring[r_] = k
            keep.append(k)
        for k in keep:
            ln = 1.0 + min(0.0, max(-1.0, gap[k] + 0.6))
            pos.append(x[o] + (x[cand[k]] - x[o]) / max(d[k], 1e-6) * ln)
            alts.append(t["alt"][o])
    return np.asarray(pos, float).reshape(-1, 3), np.asarray(alts)


def _adjacency(n: int, bonds: np.ndarray):
    import scipy.sparse as sp
    if not len(bonds):
        return sp.csr_matrix((n, n), dtype=np.int8)
    A = sp.csr_matrix((np.ones(len(bonds), np.int8), (bonds[:, 0], bonds[:, 1])), shape=(n, n))
    return ((A + A.T) > 0).astype(np.int8).tocsr()


def _excluded(x, t, A):
    """Probe's bonded exclusion as a sparse boolean matrix: atoms joined to the source by <= 3 bonds, or 4 when either end
    is a hydrogen, along a chain whose atoms all touch the source (within both radii + 0.5 A: Probe walks bonds only
    through the source's touching neighbours, so a Zn 3.3 A from a Cys CB does not join it to the other Cys)."""
    import scipy.sparse as sp
    from scipy.spatial import cKDTree
    n = len(x)
    rad = t["radius"]
    pr = cKDTree(x).query_pairs(2 * rad.max() + 2 * PROBE_R, output_type="ndarray").reshape(-1, 2)
    if len(pr):
        d = np.linalg.norm(x[pr[:, 0]] - x[pr[:, 1]], axis=1)
        pr = pr[d <= rad[pr[:, 0]] + rad[pr[:, 1]] + 2 * PROBE_R]
    T = sp.csr_matrix((np.ones(len(pr), bool), (pr[:, 0], pr[:, 1])), shape=(n, n))
    T = (T + T.T).astype(bool).tocsr()
    Ab = A.astype(bool)
    E2 = (Ab @ Ab).multiply(T).astype(bool).tocsr()
    E3 = (E2 @ Ab).multiply(T).astype(bool).tocsr()
    E4 = (E3 @ Ab).multiply(T).astype(bool).tocsr()
    h = sp.diags(t["is_h"].astype(np.int8), dtype=np.int8).tocsr().astype(bool)
    E4h = (h @ E4 + E4 @ h).astype(bool)
    X = (Ab + E2 + E3 + E4h).astype(bool).tocsr()
    X.setdiag(False)
    X.eliminate_zeros()
    return X


def _dots(r: float) -> np.ndarray:
    """Points on a sphere of radius r as Probe lays them (dots.c makeDots: latitude rings, alternate rings offset by
    0.2 rad, the whole set tilted 2.5 deg about x), so that a dot-decided overlap matches Probe's dot for dot."""
    pi = 3.14159265359
    maxpnts = int(math.floor(4.0 * pi * DOT_DENSITY * r * r))
    neq = int(math.floor(math.sqrt(maxpnts * pi)))
    nvert = max(1, neq // 2)
    ca, sa = math.cos(5.0 * pi / 360.0), math.sin(5.0 * pi / 360.0)
    pts, odd = [], True
    for j in range(nvert + 1):
        phi = pi * j / nvert
        z0, xy0 = math.cos(phi) * r, math.sin(phi) * r
        nh = max(1, int(math.floor(neq * math.sin(phi))))
        for k in range(nh):
            th = (2.0 * pi * k + (0.2 if odd else 0.0)) / nh
            x0, y0 = math.cos(th) * xy0, math.sin(th) * xy0
            if len(pts) >= maxpnts:
                return np.asarray(pts)
            pts.append((x0, y0 * ca - z0 * sa, y0 * sa + z0 * ca))
        odd = not odd
    return np.asarray(pts)


_DOT_CACHE: dict = {}


def _dots_of(r: float) -> np.ndarray:
    key = round(float(r), 3)
    if key not in _DOT_CACHE:
        _DOT_CACHE[key] = _dots(key)
    return _DOT_CACHE[key]


# --------------------------------------------------------------------------------------------- contacts
def contacts(m, types: dict | None = None, hbonds: bool = False) -> dict:
    """Probe's serious clashes of a model with hydrogens (see the module doc). Returns clashes (k, 3): atom i, atom j,
    overlap (A, the deepest dot), clashscore, n_atoms (the count it is per 1000 of), and with hbonds=True the
    hydrogen-bonded pairs (donor / acceptor pairs overlapping)."""
    from scipy.spatial import cKDTree
    if len(m) == 0:
        return dict(clashes=np.zeros((0, 3)), clashscore=0.0, n_atoms=0, hbonds=np.zeros((0, 3)))
    t = atom_types(m) if types is None else types
    x = np.asarray(m.xyz, float)
    n = len(x)
    occ = np.asarray(m.occ, float)
    use = occ > OCC_MIN
    src = use & ~t["water"]
    n_atoms = int(src.sum())
    out = dict(clashes=np.zeros((0, 3)), clashscore=0.0, n_atoms=n_atoms, hbonds=np.zeros((0, 3)))
    if n < 2 or not use.any():
        return out
    rad = t["radius"]
    idx = np.flatnonzero(use)
    tree = cKDTree(x[idx])
    pairs = tree.query_pairs(2 * rad.max() - CLASH, output_type="ndarray")
    if not len(pairs):
        return out
    pairs = idx[pairs]
    i, j = pairs[:, 0], pairs[:, 1]
    d = np.linalg.norm(x[i] - x[j], axis=1)
    ov = rad[i] + rad[j] - d
    alt = t["alt"]
    keep = (ov > 0) & _compatible(alt[i], alt[j]) & (src[i] | src[j])
    pairs, ov = pairs[keep], ov[keep]
    A = _adjacency(n, t["bonds"])
    X = _excluded(x, t, A)
    # (Probe marks bonded atoms per source, along atoms touching it: the exclusion is not symmetric - a pair is out only
    # when excluded from both ends, and each end's dots skip it when excluded from that end)
    near = (np.asarray(X[pairs[:, 0], pairs[:, 1]]).ravel() & np.asarray(X[pairs[:, 1], pairs[:, 0]]).ravel()) \
        if len(pairs) else np.zeros(0, bool)
    pairs, ov = pairs[~near], ov[~near]
    i, j = pairs[:, 0], pairs[:, 1]
    don, acc, chg = t["donor"], t["acceptor"], t["charge"]
    hbc = ((don[i] & acc[j]) | (acc[i] & don[j])) & ~((chg[i] * chg[j]) > 0)
    if hbonds:
        out["hbonds"] = np.stack([i[hbc], j[hbc], ov[hbc]], 1)
    cand = ~hbc & (ov >= CLASH)
    if not cand.any():
        return out
    ph_x, ph_alt = _phantoms(x, t, use)
    ph_tree = cKDTree(ph_x) if len(ph_x) else None
    # dot test, from each end that is a source atom: a dot of s >= 0.4 A inside q, outside the atoms bonded to s, and
    # nearer (by gap) to q than to any other atom whose probe sphere it reaches; a water's phantom hydrogen nearer to a
    # dot of an acceptor takes it as a hydrogen bond
    res = []
    for (a, b), o in zip(pairs[cand], ov[cand]):
        best = None
        for s, q in ((a, b), (b, a)):
            if not src[s] or X[s, q]:
                continue
            unit = _dots_of(rad[s]) / rad[s]
            dots = x[s] + unit * rad[s]
            gq = np.linalg.norm(dots - x[q], axis=1) - rad[q]
            sel = gq <= -CLASH
            if not sel.any():
                continue
            dots, gq, exploc = dots[sel], gq[sel], x[s] + unit[sel] * (rad[s] + PROBE_R)
            nb = idx[tree.query_ball_point(x[s], rad[s] + rad.max() + 2 * PROBE_R)]
            nb = nb[(nb != s) & (nb != q) & _compatible(alt[s], alt[nb])]
            ok = np.ones(len(dots), bool)
            if len(nb):
                excl = np.asarray(X[s, nb].todense()).ravel()
                dn = np.linalg.norm(dots[:, None, :] - x[nb][None], axis=2) - rad[nb][None]
                if excl.any():
                    ok &= ~(dn[:, excl] < 0).any(1)
                if (~excl).any():
                    reach = np.linalg.norm(exploc[:, None, :] - x[nb[~excl]][None], axis=2) <= rad[nb[~excl]][None] + PROBE_R
                    other = np.where(reach, dn[:, ~excl], np.inf).min(1)
                    ok &= gq <= other
            if ph_tree is not None and acc[s]:
                ph = np.asarray(ph_tree.query_ball_point(x[s], rad[s] + R_H_POLAR + 2 * PROBE_R), int)
                ph = ph[_compatible(alt[s], ph_alt[ph])] if len(ph) else ph
                if len(ph):
                    dp = np.linalg.norm(dots[:, None, :] - ph_x[ph][None], axis=2) - R_H_POLAR
                    reach = np.linalg.norm(exploc[:, None, :] - ph_x[ph][None], axis=2) <= R_H_POLAR + PROBE_R
                    ok &= gq <= np.where(reach, dp, np.inf).min(1)
            if not ok.any():
                continue
            g = float(gq[ok].min())
            best = g if best is None else min(best, g)
        if best is not None:
            res.append((a, b, -best))
    if res:
        out["clashes"] = np.asarray(res, float)
    out["clashscore"] = 1000.0 * len(res) / max(1, n_atoms)
    return out


# --------------------------------------------------------------------------------------------- placing hydrogens
ECLOUD = {"C": 0.97, "N": 0.86, "O": 0.84, "S": 1.2, "SE": 1.2}   # electron-cloud X-H (aromatic / sp2 C-H 0.93 A)
ECLOUD_SP2_C = 0.93
HB_W, BUMP_W = 4.0, 10.0   # Probe's score weights: hydrogen bond, bump (per A of overlap)
HB_MAX = 0.6            # Probe's regular hydrogen-bond overlap limit
REDUCE_HET_XH = {"N": 0.86, "O": 0.84, "S": 1.2}   # Reduce's het dictionary hydrogens: X-H by parent, C (and the rest) 0.97
# Reduce's sp2 NH2 plans (StdResH): (residue, N) -> (the atom fixing the plane, the H _nh2 puts first, the other)
REDUCE_NH2 = {("ASN", "ND2"): ("OD1", "HD21", "HD22"), ("GLN", "NE2"): ("OE1", "HE22", "HE21"),
              ("ARG", "NH1"): ("NE", "HH11", "HH12"), ("ARG", "NH2"): ("NE", "HH21", "HH22"),
              **{(r, "N6"): ("C5", "H61", "H62") for r in ("A", "ADE", "DA")},
              **{(r, "N4"): ("N3", "H41", "H42") for r in ("C", "CYT", "DC")},
              **{(r, "N2"): ("N1", "H21", "H22") for r in ("GUA", "DG")}, ("G", "N2"): ("N1", "H22", "H21")}
# Reduce's plans (StdResH): the atom a rotor's or methyl's dihedral is measured from, by (residue, parent); the N
# terminus from C, the ribose's OH (residues of its NucleicAcid list) from C3' / C4'
REDUCE_REF = {("LYS", "NZ"): "CD", ("THR", "CG2"): "CA", ("THR", "OG1"): "CA", ("ALA", "CB"): "N", ("MET", "CE"): "CG",
              ("SER", "OG"): "CA", ("TYR", "OH"): "CE1", ("CYS", "SG"): "CA", ("LEU", "CD1"): "CB",
              ("LEU", "CD2"): "CB", ("VAL", "CG1"): "CA", ("VAL", "CG2"): "CA", ("ILE", "CD1"): "CB",
              ("ILE", "CG2"): "CA", ("AIB", "CB1"): "N", ("AIB", "CB2"): "N", ("ABU", "CG"): "CA", ("ACE", "CH3"): "O",
              ("MSE", "CE"): "CG", ("HEM", "CMA"): "C4A", ("HEM", "CMB"): "C1B", ("HEM", "CMC"): "C1C",
              ("HEM", "CMD"): "C1D", **{(r, "C7"): "C4" for r in ("T", "THY", "DT")}}
# Reduce's residue attributes (StdResH ResXtraInfo, as built with AROMATICS_ACCEPT_HBONDS and LEFT_JUSTIFY_NUC_RES_OK)
REDUCE_AMINO = set("ABU AIB ALA ARG ASN ASP ASX CYS GLN GLU GLX GLY HIS ILE LEU LYS MET MSE PCA PHE PRO SER THR TRP TYR "
                   "VAL".split())
REDUCE_NUCLEIC_STD = set("A ADE C CYT DA DC DG DT G GUA T THY U URA".split())
REDUCE_ACCEPTOR_N = _table("HIS: ND1 NE2; A ADE DA DG G GUA: N1 N3 N7 N9; C CYT DC DT T THY U URA: N1 N3; "
                           "HEM: NA NB NC ND")
REDUCE_AROMATIC_HEAVY = _table("A ADE DA DG G GUA: C2 C4 C5 C6 C8; C CYT DC DT T THY U URA: C2 C4 C5 C6; "
                               "HEM: C1A C1B C1C C1D C2A C2B C2C C2D C3A C3B C3C C3D C4A C4B C4C C4D; "
                               "PHE TYR: CD1 CD2 CE1 CE2 CG CZ; TRP: CD1 CD2 CE2 CE3 CG CH2 CZ2 CZ3")
BONDBUMP_H = _table("ARG: HH11 HH12 HH21 HH22; HIS: HD1 HE2; ASN: HD21 HD22; GLN: HE21 HE22; U URA T THY DT: H3; "
                    "A ADE DA: H61 H62; C CYT DC: H41 H42; G GUA DG: H21 H22 H1")   # Reduce's BONDBUMPFLAG plans
REDUCE_RIBOSE_REF = {"O2'": "C3'", "O3'": "C4'", "O5'": "C4'"}
REDUCE_NUCLEIC = set("U URA T THY A ADE C CYT G GUA CTP CDP CMP GDP GMP ATP ADP AMP TTP TDP TMP UTP UDP UMP GSP DA DT DC "
                     "DG".split())
# Reduce's own residue tables (StdResH): their aromatic hydrogens (Har / Ha+p, radius 1.05 A in its scores); a residue
# outside them takes its hydrogens from the het dictionary, where an H on an atom with two heavy neighbours and no
# other H ("type 4") is aromatic (CTab::planHplacement)
REDUCE_STD = set("LYS GLY GLU THR ALA PHE ARG HIS MET ASP SER ASN TYR CYS GLN LEU PRO VAL ILE TRP U URA T THY A ADE C "
                 "CYT G GUA DT DA DC DG AIB ABU ACE ASX GLX MSE PCA NH2 NME FOR HEM HOH".split())
REDUCE_AROMATIC_H = _table("PHE: HD1 HD2 HE1 HE2 HZ; TYR: HD1 HD2 HE1 HE2; TRP: HD1 HE1 HE3 HZ2 HZ3 HH2; "
                           "HIS: HD1 HD2 HE1 HE2; U URA: H3 H5 H6; T THY DT: H3 H6; A ADE DA: H2 H8; C CYT DC: H5 H6; "
                           "G GUA DG: H1 H8; HEM: HHA HHB HHC HHD")


def _unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def _tetra_one(c, nb):
    return c - _unit(sum(_unit(p - c) for p in nb))


def _planar_one(c, nb):
    return c - _unit(_unit(nb[0] - c) + _unit(nb[1] - c))


def _amide_h(n_, c_prev, ca):
    """The peptide H: Reduce's type-5 plan (StdResH "amide": N, CA, the previous C, a fraction 0.48 of the angle the
    C-N-CA angle leaves; its arithmetic), unit length from N."""
    v12, v13 = _unit(ca - n_), _unit(c_prev - n_)
    pos4 = np.cross(v12, v13) + n_
    cos_ = float(np.dot(ca - n_, c_prev - n_) / (np.linalg.norm(ca - n_) * np.linalg.norm(c_prev - n_)))
    return _r_rotate(n_ + v12, 0.48 * (360.0 - math.acos(max(-1.0, min(1.0, cos_))) * 57.29578), pos4, n_)


def _ch2(c, a, b):
    """A CH2's two hydrogens (unit length from c): Reduce's type-2 plan, +126.5 / -126.5 deg."""
    loc = np.array([c, a, b])
    return [_r_place(2, loc, 1.0, 126.5, 0.0), _r_place(2, loc, 1.0, -126.5, 0.0)]


def _rotor(c, nb, ref, angles, bond_angle=109.5):
    """Unit-length positions on the cone about nb -> c at the bond angle, at these torsions (deg) from ref (Reduce's
    type-3 plan, its arithmetic)."""
    return [_r_type3(c, nb, ref, 1.0, bond_angle, a) for a in angles]


def _nh2(c, nb, ref):
    """Two planar hydrogens on an sp2 N (or C) with one heavy neighbour: cis and trans to ref."""
    return _rotor(c, nb, ref, (0.0, 180.0), bond_angle=120.0)


ROTOR_CLEARANCE = 1.5   # A: Write with H keeps OH / SH / NH3+ hydrogens this far from heavy atoms other than their parent
SET_EXHAUSTIVE = 1_000_000   # a set with up to this many combinations is searched through all of them (Reduce: always)
HIS_BOTH_PENALTY = 0.05  # Reduce's orientation penalty of a His with both ring H (FlipMemo "+bothHN", at -pen1, its default)
#                         and the atom behind it. Reduce's score lets a hydrogen aimed at a too-close acceptor win (the
#                         hydrogen's sphere hides the parent's bump, the short H-bond is softened), so MolProbity's
#                         clashscore keeps 0 (the same flaw in Reduce2 is reduce3's fix 29). 27 deposited cryo-EM models:
#                         124 of 18,251 Ser / Thr / Tyr / Cys / Lys rotor H within 1.5 A with 0 (Reduce's: 132), 0 with it.


def _water_dummies(x, rn, an, el, alt, t, ignored) -> tuple:
    """Reduce's phantom hydrogens of waters (AtomPositions::generateWaterPhantomHs): one toward each acceptor within
    reach of the water O (d < 1.05 + its radius + 1.0 A; of an aromatic ring only its closest atom), 1.0 A out, less
    by as much as the H-bond would overlap past 0.6 A. Returns (xyz, water O index) - donors that score only as
    hydrogen-bond partners."""
    from scipy.spatial import cKDTree
    wat = np.flatnonzero(np.isin(rn, list(WATER)) & (el == "O") & ~ignored)
    if not len(wat):
        return np.zeros((0, 3)), np.zeros(0, int)
    acc = t["acceptor"]
    arom = np.array([a in AROMATIC.get(r, ()) for r, a in zip(rn, an)], bool)
    ri = t["res"]
    tree = cKDTree(x)
    hx, hp = [], []
    for w in wat:
        best: dict = {}
        for q in tree.query_ball_point(x[w], 4.0):
            if q == w or not acc[q] or ignored[q] or not _compatible(alt[w], alt[q:q + 1])[0]:
                continue
            gap = float(np.linalg.norm(x[q] - x[w])) - (R_H_POLAR + t["radius"][q] + 1.0)
            if gap >= -0.01:
                continue
            key = ("ring", ri[q], alt[q]) if arom[q] else ("atom", q)     # (one per ring and conformer, as Reduce)
            if key not in best or gap < best[key][1]:
                best[key] = (q, gap)
        for q, gap in best.values():
            hx.append(x[w] + _unit(x[q] - x[w]) * (1.0 + max(-1.0, min(0.0, gap + 0.6))))
            hp.append(w)
    return np.asarray(hx, float).reshape(-1, 3), np.asarray(hp, int)


def _clear_mask(p, nb, ref, d, kind, x, alt, heavy_tree, clearance):
    """Per 1-deg rotor start angle (0 .. 359, NH3+: 0 .. 119): whether its hydrogens keep `clearance` from every heavy
    atom but the parent p and nb (atoms of another conformer aside); None when all or none are clear (a rotor with no
    clear turn, such as an ammonia on a metal, is placed by the score alone, as reduce3 does)."""
    span = 120.0 if kind == "nh3" else 360.0
    fine = np.arange(0.0, span, 1.0)
    near = [q for q in heavy_tree.query_ball_point(x[p], d + clearance) if q not in (p, nb)]
    near = np.asarray([q for q in near if _compatible(alt[p], alt[q:q + 1])[0]], int)
    if not len(near):
        return None
    k = 3 if kind == "nh3" else 1
    hs = np.asarray(_rotor(x[p], x[nb], x[ref], [a + 120.0 * q for a in fine for q in range(k)]))
    hs = x[p] + (hs - x[p]) / np.linalg.norm(hs - x[p], axis=1, keepdims=True) * d
    dmin = np.linalg.norm(hs[:, None] - x[near][None], axis=2).min(1).reshape(len(fine), k).min(1)
    clear = dmin >= clearance
    return None if (clear.all() or not clear.any()) else clear


def _snap_clear(angles, clear):
    """Angles (deg) with a blocked one replaced by the nearest clear 1-deg grid angle on each side (order kept, repeats
    dropped); an angle between grid points is clear when both are; unchanged without a mask."""
    if clear is None:
        return list(angles)
    span, out = len(clear), []
    for a0 in angles:
        lo = int(np.floor(a0))
        if clear[lo % span] and (a0 == lo or clear[(lo + 1) % span]):
            got = [a0]
        else:
            got = []
            for j, step in ((int(np.ceil(a0)), 1), (lo, -1)):     # (each side of the angle)
                while not clear[j % span]:
                    j += step
                got.append(float(j))
        out += [g for g in got if all(abs(_clamp(g - o)) > 1e-6 for o in out)]
    return out


def _clamp(a: float) -> float:
    """An angle in (-180, 180]."""
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def _dihedral(a, b, c, d) -> float:
    b0, b1, b2 = a - b, c - b, d - c
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - (b0 @ b1) * b1, b2 - (b2 @ b1) * b1
    return float(np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w)))


_REDUCE_HET: set = set()


def reduce_het_codes() -> set:
    """The residue codes MolProbity's Reduce knows (its wwPDB het dictionary in Phenix 2.1, 39,488 codes): a ligand
    outside it gets no hydrogens there (a code newer than the dictionary, a 5-character code)."""
    if not _REDUCE_HET:
        import gzip
        import os
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "restraint_data", "reduce_het_codes.txt.gz")
        with gzip.open(p, "rt") as f:
            _REDUCE_HET.update(w for ln in f if not ln.startswith("#") for w in ln.split())
    return _REDUCE_HET


def add_hydrogens(m, keep_input: bool = False, ccd=None, index: bool = False, rotor_clearance: float = 0.0,
                  all_ligands: bool = False, his_both: bool = False):
    """The model with hydrogens (see the module doc). keep_input: a model that already has hydrogens is returned as it is.
    ccd: residue name -> the path of its Chemical Component Dictionary entry (or None), for residues the restraint
    library lacks (ligands): their hydrogens are the entry's, fitted on each parent's bonded atoms. index: also return,
    per atom of the result, the input atom it is (a hydrogen: its parent's). rotor_clearance (A, 0 = MolProbity's
    placement): OH / SH / NH3+ hydrogens only where they keep this distance from heavy atoms (ROTOR_CLEARANCE).
    all_ligands: every ligand with a CCD entry gets its hydrogens; otherwise (MolProbity's clashscore) only those
    Reduce's dictionary has (reduce_het_codes) - the wwPDB's validation reports count the same hydrogens. his_both:
    a His may carry both ring H (Reduce's default penalty, HIS_BOTH_PENALTY); otherwise never (MolProbity's -pen9999)."""
    from scipy.spatial import cKDTree

    from . import restraints as rs
    from .modelval import subset
    el = _el(m)
    if keep_input and (el == "H").any():
        return (m, np.arange(len(m))) if index else m
    heavy_ix = np.flatnonzero(el != "H")
    m0 = subset(m, heavy_ix)
    x = np.asarray(m0.xyz, float)
    n = len(x)
    if n == 0:
        return (m0, heavy_ix) if index else m0
    rn = np.char.strip(np.asarray(m0.resname).astype(str))
    an = np.char.replace(np.char.strip(np.asarray(m0.name).astype(str)), "*", "'")
    alt = np.char.strip(np.asarray(m0.alternate_ids()).astype(str))
    ri = _res_index(m0)
    starts = np.flatnonzero(np.r_[True, ri[1:] != ri[:-1]])
    ends = np.r_[starts[1:], n]
    t0 = atom_types(m0)
    el0 = t0["el"]
    adj = [[] for _ in range(n)]
    for a, b in t0["bonds"]:
        adj[a].append(int(b))
        adj[b].append(int(a))
    lib = rs.library()["monomers"]
    heavy_tree0 = cKDTree(x)
    water0 = np.isin(rn, list(WATER))
    metal0 = np.array([_PROBE.get(e_, (0, 0, ""))[2] == "M" for e_ in el0])
    ch0 = np.char.strip(np.asarray(m0.chain).astype(str))
    prev_c = {}                 # residue start -> the previous residue's C atoms when Reduce calls the two connected
    for i_, s_ in enumerate(starts[1:], 1):   # (isConnected: same chain, first conformers' C - N in (1.1, 1.7) A)
        ps_, pe_ = starts[i_ - 1], s_
        cs_ = [q for q in range(ps_, pe_) if an[q] == "C"]
        ns_ = [q for q in range(s_, ends[i_]) if an[q] == "N"]
        if cs_ and ns_ and ch0[cs_[0]] == ch0[ns_[0]] and 1.1 < np.linalg.norm(x[cs_[0]] - x[ns_[0]]) < 1.7:
            prev_c[s_] = cs_

    def bonded_to(p):
        """Reduce's bonded atoms of a rotatable plan's parent (okToPlaceHydHere): heavy atoms, no water, at covalent
        radii - 0.55 to + 0.25 A (and beyond its own radius + 0.1 A)."""
        out_ = []
        for q in heavy_tree0.query_ball_point(x[p], t0["cov"][p] + 2.68 + 0.25):
            dq = np.linalg.norm(x[q] - x[p])
            ex = t0["cov"][p] + t0["cov"][q]
            if (q != p and not water0[q] and el0[q] != "H" and dq >= t0["cov"][p] + 0.1
                    and ex - 0.55 <= dq <= ex + 0.25 and _compatible(alt[p], alt[q:q + 1])[0]):
                out_.append(q)
        return out_

    def n_bonded(p):
        return len(bonded_to(p))

    def nh3(p, nb_, ref_, names_, d_):
        """An NH3+ rotor; with a second bond (a cross-link) Reduce's plan positions instead, those closer to a bonded
        atom than its radius + 0.125 A left out (okToPlaceHydHere, NH2R)."""
        bt = bonded_to(p)
        if len(bt) < 2:
            rotors.append((p, nb_, ref_, names_, d_, "nh3"))
            return
        for nm_, u_ in zip(names_, _rotor(x[p], x[nb_], x[ref_], (180.0, -60.0, 60.0))):
            hpos = x[p] + _unit(u_ - x[p]) * d_
            if all(np.linalg.norm(hpos - x[q]) >= t0["radius"][q] + 0.125 for q in bt):
                fixed.append((p, nm_, hpos))
    fixed = []                  # (parent, name, xyz)
    ccd_seen: dict = {}
    rotors = []                 # (parent, neighbour, reference, names, X-H, kind "oh" / "nh3" / "me2")
    his = []                    # (ND1, NE2, N-H)
    for i_res, (s, e) in enumerate(zip(starts, ends)):
        if not i_res % 64:
            _checkpoint()                     # (a check a newer edit superseded stops here: modelrecheck)
        mon = lib.get(rn[s])
        if rn[s] in WATER:
            continue
        if mon is None or (ccd is not None and rn[s] not in REDUCE_STD):
            # a het residue (outside Reduce's own tables): Reduce's plans from its CCD entry; one the library knows
            # falls back to the library's atoms when no entry is at hand
            if rn[s] not in ccd_seen:              # (one lookup per name: a failed download is not retried per residue)
                single = e - s == 1 or rn[s] in _PROBE_IONS
                known = all_ligands or rn[s] in reduce_het_codes()
                ccd_seen[rn[s]] = ccd(rn[s]) if ccd is not None and not single and known else None
            path = ccd_seen[rn[s]]
            if path and _ccd_entry(path, rn[s]) is not None:
                hs_, rot_ = _ccd_hydrogens(path, rn[s], s, e, an, alt, x, n_bonded)
                fixed += hs_
                rotors += rot_
                continue
            if mon is None:
                continue
        order = mon["ix"]

        def lib_order(q):
            return (ri[q] != ri[s], order.get(rs._name(an[q]), 999), q)

        def bonded(q, c_):
            """q's neighbours: within the residue the library's bonds, whatever their length (Reduce's plans name
            their atoms), to other residues those by distance - none for a carbon, and no metal for a nitrogen
            (Reduce's plans take their atoms by name: a metal near a CB or a peptide N changes no plan; an N-H on a
            metal is left to the bond-bump test)."""
            if ri[q] != ri[s]:
                return sorted((r_ for r_ in adj[q] if alt[r_] in ("", c_)), key=lib_order)
            own = {at[a] for a in lib_nb.get(rs._name(an[q]), ()) if at.get(a) is not None}
            if el0[q] == "C":
                return sorted(own, key=lib_order)
            if el0[q] == "N" and protein and an[q] == "N":      # the peptide C by Reduce's isConnected rule
                pc = [r_ for r_ in prev_c.get(s, ()) if alt[r_] in ("", c_)]
                return sorted(own | set(pc[:1]), key=lib_order)
            if el0[q] == "N" and rn[s] not in ("ASN", "GLN"):   # a side-chain N's link (Arg NH2 - O, Lys NZ - N,
                return sorted(own, key=lib_order)               # Trp NE1 - O): the bond-bump / NH3 tests decide
            return sorted(own | {r_ for r_ in adj[q] if ri[r_] != ri[s] and alt[r_] in ("", c_)
                                 and not (el0[q] == "N" and metal0[r_])}, key=lib_order)
        protein = "peptide" in mon["group"].lower()
        heavy_lib = [a for a, e_ in zip(mon["atoms"], mon["el"]) if e_ != "H"]
        lib_nb = {a: set() for a in heavy_lib}
        for b_ in mon["bonds"]:
            u, v = mon["atoms"][b_[0]], mon["atoms"][b_[1]]
            if u in lib_nb and v in lib_nb:
                lib_nb[u].add(v)
                lib_nb[v].add(u)
        confs = sorted(set(alt[s:e]) - {""}) or [""]
        for ci, conf in enumerate(confs):
            at = {}
            for k in range(s, e):
                if alt[k] in ("", conf):
                    at.setdefault(rs._name(an[k]), k)
            if rn[s] in REDUCE_NUCLEIC or rn[s] in ("PSU", "2MG"):   # a chain end's HO5' / HO3' (Reduce IFNOPO4: no
                # P bonded to the O; the chain-form entries of PSU and 2MG have neither, as U's)
                for o_, c1_, c2_, h_ in (("O5'", "C5'", "C4'", "HO5'"), ("O3'", "C3'", "C4'", "HO3'")):
                    o = at.get(o_)
                    if o is None or at.get(c1_) is None or at.get(c2_) is None or o_ in mon["h"] \
                            or (alt[o] == "" and ci > 0):
                        continue
                    near_p = [q for q in heavy_tree0.query_ball_point(x[o], 2.01) if el0[q] == "P"
                              and np.linalg.norm(x[q] - x[o]) >= 1.51 and _compatible(alt[o], alt[q:q + 1])[0]]
                    if not near_p:
                        rotors.append((o, at[c1_], at[c2_], [h_], 0.84, "oh"))
            h_plan = mon["h"]
            if protein and "N" not in h_plan and "N" in lib_nb:     # Pro's chain-form entry has no N-H: a free
                h_plan = {"N": [["H", ECLOUD["N"]]], **h_plan}      # N-terminal Pro still gets its NH2+ below
            for pa, hs in h_plan.items():
                p = at.get(rs._name(pa))
                if p is None:
                    continue
                if any(a not in at for a in lib_nb.get(rs._name(pa), ()) if a != "OXT"):
                    continue                          # a heavy neighbour missing (a truncated side chain): as Reduce, none
                c_nb = conf or min((alt[q] for q in adj[p] if alt[q]), default="")   # (no alternates here: the
                nb = bonded(p, c_nb)              # neighbours' first conformer)
                k, d, names = len(hs), hs[0][1], [h[0] for h in hs]
                d = min(d, ECLOUD.get(el0[p], d))   # a few library entries carry nuclear lengths (C-H 1.09 A)
                if rn[s] not in REDUCE_STD:         # (Reduce's het dictionary: one length per parent element)
                    d = REDUCE_HET_XH.get(el0[p], 0.97)
                c, e_p = x[p], el0[p]
                refs = [q for q in bonded(nb[0], c_nb) if q != p] if nb else []
                pa_ = rs._name(pa)
                want = ("C" if protein and pa_ == "N" else REDUCE_RIBOSE_REF.get(pa_) if rn[s] in REDUCE_NUCLEIC
                        else None) or REDUCE_REF.get((rn[s], pa_))
                if want is not None:            # Reduce's plan atom for the dihedral first (else the library's order)
                    refs.sort(key=lambda q: rs._name(an[q]) != want)
                h_alt = ()                      # a parent without alternates whose plan atoms have them: one H per
                if alt[p] == "":                # conformer, with its label and occupancy (Reduce; a CB on an SG in
                    plan_alt = [q for q in (nb if len(nb) >= 2 else nb + refs[:1]) if alt[q] and ri[q] == ri[s]]
                    if ci > 0 and not plan_alt:                                  # alternates, a peptide N on a CA)
                        continue
                    h_alt = ((alt[plan_alt[0]], float(m0.occ[plan_alt[0]])),) if plan_alt else ()
                n_rot, n_his = len(rotors), len(his)
                put = []
                if protein and pa == "N" and not any(an[q] == "C" and ri[q] != ri[p] for q in nb):
                    # an N without a peptide link: NH3+ only at residue number <= 1 (Reduce's NTERM, MinNTermResNo;
                    # any other start, at a chain's beginning or after a gap, is a fragment: no H on N)
                    r_num = _resnum(m0.resseq[s])
                    if r_num is None or r_num > 1:
                        continue
                    if len(nb) == 1 and refs:         # a free N-terminus: NH3+
                        nh3(p, nb[0], refs[0], ["H1", "H2", "H3"], 0.89)
                    elif len(nb) == 2:                # a free proline N: NH2+
                        put = list(zip(["H2", "H3"], _ch2(c, x[nb[0]], x[nb[1]])))
                        d = 0.89
                elif rn[s] == "HIS" and pa in ("ND1", "NE2"):
                    if pa == "ND1" and at.get("NE2") is not None:       # (an N bound to a metal: the other one)
                        his.append((p, at["NE2"], d, [at[a] for a in ("CG", "CD2", "CE1") if a in at]))
                    continue
                elif (e_p in ("O", "S") and len(nb) >= 2) or (e_p == "N" and len(nb) >= 3) or not nb:
                    continue
                elif len(nb) == 3:
                    put = [(names[0], _tetra_one(c, x[nb]))]
                elif len(nb) == 2 and k == 2 and e_p == "C":
                    put = list(zip(names, _ch2(c, x[nb[0]], x[nb[1]])))
                elif len(nb) == 2 and REDUCE_NH2.get((rn[s], rs._name(pa))):
                    # an NH2 of Reduce's plans with one more bond (a glycosylated Asn ND2): Reduce places the plan's two
                    # hydrogens and drops the one at the extra atom (BONDBUMPFLAG); the other stays at 120 deg
                    plan = REDUCE_NH2[(rn[s], rs._name(pa))]
                    own = [q for q in nb if ri[q] == ri[p]]
                    extra = [q for q in nb if ri[q] != ri[p]]
                    if len(own) == 1 and len(extra) == 1 and at.get(plan[0]) is not None:
                        two = list(zip(plan[1:], _nh2(c, x[own[0]], x[at[plan[0]]])))
                        put = [max(two, key=lambda t_: np.linalg.norm(t_[1] - x[extra[0]]))]
                    else:
                        put = [(names[0], _planar_one(c, x[nb]))]
                elif len(nb) == 2 and protein and pa == "N":     # the peptide NH (Reduce's type 5)
                    cp_, ca_ = (nb[0], nb[1]) if an[nb[0]] == "C" else (nb[1], nb[0])
                    alts_c = [q for q in prev_c.get(s, ()) if alt[q]] if alt[p] == "" and alt[ca_] == "" else []
                    if len(alts_c) > 1:               # the previous C in alternates, this N not: one H per
                        for q in alts_c:              # conformer of that C, with its label and occupancy (Reduce)
                            fixed.append((p, names[0], c + _unit(_amide_h(c, x[q], x[ca_]) - c) * d,
                                          (alt[q], float(m0.occ[q]))))
                        continue
                    put = [(names[0], _amide_h(c, x[cp_], x[ca_]))]
                elif len(nb) == 2:                    # sp2 CH / NH; an amide N with a link keeps one H
                    put = [(names[0], _planar_one(c, x[nb]))]
                elif refs:
                    ref = x[refs[0]]
                    if k == 3 and e_p == "C":       # a methyl: staggered; on an sp2 atom one H across the plane (Reduce, thymine C7: 174 of 283)
                        sp2 = len(adj[nb[0]]) == 3 and not lib_h(rn[s], an[nb[0]], mon)
                        oxo = [q for q in refs if el0[q] == "O" and len(adj[q]) == 1]
                        if sp2 and rn[s] in NA:       # a base methyl: Reduce picks one of two sets (thymine C7)
                            rotors.append((p, nb[0], refs[0], names, d, "me2"))
                        elif sp2 and oxo:             # an acetyl methyl: one H syn to the C=O oxygen (NAG C8)
                            put = list(zip(names, _rotor(c, x[nb[0]], x[oxo[0]], (0.0, 120.0, -120.0))))
                        else:
                            put = list(zip(names, _rotor(c, x[nb[0]], ref, (180.0, 60.0, -60.0))))
                    elif k == 3:                    # NH3+: Reduce's 0.89 A on Lys NZ (its only other NH3+ is
                        nh3(p, nb[0], refs[0], names, 0.89 if rn[s] == "LYS" else d)                   # the N terminus)
                    elif k == 2 and e_p == "N":
                        plan = REDUCE_NH2.get((rn[s], rs._name(pa)))   # (Reduce's plane atom and names)
                        if plan and at.get(plan[0]) is not None and set(plan[1:]) == set(names):
                            put = list(zip(plan[1:], _nh2(c, x[nb[0]], x[at[plan[0]]])))
                        else:
                            put = list(zip(names, _nh2(c, x[nb[0]], ref)))
                    elif e_p in ("O", "S"):
                        rotors.append((p, nb[0], refs[0], names, d, "oh"))
                    else:
                        put = [(names[0], _nh2(c, x[nb[0]], ref)[1])]
                if alt[p] == "" and ci > 0:     # (rotors and His of such a parent: once)
                    del rotors[n_rot:], his[n_his:]
                for nm, pos in put:
                    fixed.append((p, nm, c + _unit(pos - c) * d, *h_alt))
    # OH / SH / NH3+ rotors and His tautomers, by Reduce's score against the heavy atoms, riding hydrogens and the
    # waters' phantom donors; a His with both N free is one more member of Reduce's sets (FlipMemo, flips penalised
    # away: states 0 "no HD1" (HE2), 1 "no HE2" (HD1), 2 "+bothHN" (his_both only))
    his_h: dict = {}                    # mover index -> {state: [(N, H position)]}
    _, rotors = _bond_bump([], x, rn, an, alt, el0, t0, rotors)
    for nd1, ne2, d, ring in his:
        hd1 = (nd1, x[nd1] + _unit(_planar_one(x[nd1], x[adj[nd1]]) - x[nd1]) * d) if len(adj[nd1]) == 2 else None
        he2 = (ne2, x[ne2] + _unit(_planar_one(x[ne2], x[adj[ne2]]) - x[ne2]) * d) if len(adj[ne2]) == 2 else None
        if hd1 is None or he2 is None:  # an N bound to a metal: the other one (Reduce; neutron entries 101 of 104)
            for p_, h_ in [o for o in (hd1, he2) if o is not None]:
                fixed.append((p_, "HD1" if p_ == nd1 else "HE2", h_))
            continue
        his_h[len(rotors)] = {0.0: [he2], 1.0: [hd1], 2.0: [hd1, he2]}
        rotors.append((nd1, ne2, ring, ("HD1", "HE2"), d, "his"))
    fixed, _ = _bond_bump(fixed, x, rn, an, alt, el0, t0)
    hp = np.asarray([h[0] for h in fixed], int)
    ring_h: dict = {}                   # the His rings' riding H (HD2, HE1), scored with the ring
    ring_of = {a for h_ in his for a in h_[3]}
    for p, _, h, *_ in fixed:
        if p in ring_of:
            ring_h.setdefault(p, []).append(h)
    # Reduce leaves out waters with occupancy < 0.66 or B >= 40 (noteWaterInfo: element "ignore") while it places
    ign_w = np.isin(rn, list(WATER)) & ((np.abs(np.asarray(m0.occ, float)) < 0.66) | (np.asarray(m0.b, float) >= 40.0))
    wx, wp = _water_dummies(x, rn, an, el0, alt, t0, ign_w) if rotors else (np.zeros((0, 3)), np.zeros(0, int))
    env_x = np.concatenate([x, np.asarray([h[2] for h in fixed], float).reshape(-1, 3), wx])
    env_p = np.concatenate([np.full(n, -1), hp, wp])
    polar_fixed = np.isin(el0[hp], ("N", "O", "S")) if len(hp) else np.zeros(0, bool)
    arom_fixed = _reduce_aromatic_h(fixed, rn, adj, el0)
    r_rad, r_acc = _reduce_typing(rn, an, el0, t0, adj, ri, m0.resseq, lib, ccd_seen)
    env = dict(n=n, radius=np.concatenate([r_rad, np.where(polar_fixed | arom_fixed, R_H_POLAR, R_H),
                                           np.full(len(wp), R_H_POLAR)]),
               acceptor=r_acc, polar=np.concatenate([np.zeros(n, bool), polar_fixed, np.ones(len(wp), bool)]),
               dummy=np.concatenate([np.zeros(n + len(hp), bool), np.ones(len(wp), bool)]), alt=alt, ignored=ign_w)
    env["rmax"] = float(env["radius"].max())
    hop_cache: dict = {}

    def hops(p_):
        if p_ not in hop_cache:
            hop_cache[p_] = _hops(p_, adj, REDUCE_NBOND)
        return hop_cache[p_]
    rot_pos, his_pos = {}, {}
    heavy_tree = cKDTree(x) if rotors else None
    # Reduce's sets: movers whose parents (a His: either N) lie within 5 A (transitively) are placed together
    movable = [k for k, r_ in enumerate(rotors) if r_[5] != "me2"]
    is_his = {k: rotors[k][5] == "his" for k in movable}
    anchors = [(k, rotors[k][0]) for k in movable] + [(k, rotors[k][1]) for k in movable if is_his[k]]
    root = {k: k for k in movable}

    def find(k):
        while root[k] != k:
            root[k] = root[root[k]]
            k = root[k]
        return k
    nbrs: dict = {k: [] for k in movable}
    if len(anchors) > 1:
        for i, j in sorted(cKDTree(x[[a_ for _, a_ in anchors]]).query_pairs(5.0)):
            ki, kj = anchors[i][0], anchors[j][0]
            if ki == kj or kj in nbrs[ki]:
                continue
            nbrs[ki].append(kj)
            nbrs[kj].append(ki)
            root[find(ki)] = find(kj)
    sets: dict = {}
    for k in movable:
        sets.setdefault(find(k), []).append(k)
    clear_of: dict = {}
    start_of: dict = {}

    def rotor_confs(k, angles):
        """(len(angles), nH, 3) hydrogen positions of rotor k at these start angles (deg); a His: at these states."""
        if rotors[k][5] == "his":
            return np.asarray([[h_ for _, h_ in his_h[k][float(a_)]] for a_ in angles], float)
        p_, nb_, ref_, names_, d_, kind_ = rotors[k]
        nh = len(names_) if kind_ in ("nh3", "me2") else 1
        if k not in start_of:           # Reduce: the plan's positions (180, then -60 / 60), turned together from
            st = np.array([_r_type3(x[p_], x[nb_], x[ref_], d_, 109.5, (180.0, -60.0, 60.0)[q]) for q in range(nh)])
            start_of[k] = (st, _r_dihedral(st[0], x[p_], x[nb_], x[ref_]))   # the first one's measured dihedral
        st, dang = start_of[k]
        th = (np.asarray(angles, float) - dang) * _R_DEG2RAD
        kx = _unit(x[p_] - x[nb_])
        v = st - x[p_]                  # (nh, 3)
        cos_, sin_ = np.cos(th)[:, None, None], np.sin(th)[:, None, None]
        out = (v[None] * cos_ + np.cross(kx, v)[None] * sin_ + (v @ kx)[None, :, None] * kx * (1.0 - cos_))
        return x[p_] + out

    def clear(k):
        if rotor_clearance <= 0 or rotors[k][5] == "his":
            return None
        if k not in clear_of:
            p_, nb_, ref_, _, d_, kind_ = rotors[k]
            clear_of[k] = _clear_mask(p_, nb_, ref_, d_, kind_, x, alt, heavy_tree, rotor_clearance)
        return clear_of[k]

    def h_of(k, a0):
        if rotors[k][5] == "his":
            o = his_h[k][float(a0)]
            return np.asarray([h_ for _, h_ in o], float), np.asarray([p_ for p_, _ in o], int)
        hs = rotor_confs(k, [a0])[0]
        return hs, np.full(len(hs), rotors[k][0])
    ex, ep = env_x, env_p
    tree = cKDTree(ex)

    def his_score(k, st, ignore, add, env_):
        """Reduce's score of a His state: its ring atoms' (ND1 CD2 CE1 NE2 CG and their H), with one ring H both N
        accepting (AROMATICS_ACCEPT_HBONDS), with two neither (and Reduce's penalty)."""
        nd1_, ne2_, ring_ = rotors[k][:3]
        opt = his_h[k][float(st)]
        on = dict(opt)
        sc = -HIS_BOTH_PENALTY if len(opt) == 2 else 0.0
        for a in (nd1_, ne2_, *ring_):
            hs = [on[a]] if a in on else ring_h.get(a, [])
            oth = [(p_, h_) for p_, h_ in opt if p_ != a]
            ax_ = np.asarray([h_ for _, h_ in oth], float).reshape(-1, 3)
            ap_ = np.asarray([p_ for p_, _ in oth], int)
            if add is not None and len(add[0]):
                ax_, ap_ = np.concatenate([ax_, add[0]]), np.concatenate([ap_, add[1]])
            sc += float(_group_scores(a, [hs], a in (nd1_, ne2_), ex, ep, tree, env_, hops(a),
                                      parent_acceptor=(len(opt) == 1) if a in (nd1_, ne2_) else False,
                                      ignore=ignore, extra=(ax_, ap_), r_h=R_H_POLAR)[0])   # (ring H: Har / Ha+p)
        return sc

    def score(k, angles, ignore, bumps_only=False, add=None, env_=None):
        if rotors[k][5] == "his":
            return np.asarray([his_score(k, a_, ignore, add, env_ or env) for a_ in angles])
        p_ = rotors[k][0]
        return _group_scores(p_, rotor_confs(k, angles), True, ex, ep, tree, env_ or env, hops(p_),
                             bumps_only=bumps_only, ignore=ignore, extra=add)

    def low_res(k, ignore):
        """Reduce's coarse orientations: NH3+ (Rot3Fold) 180, 210, 150, 240; OH / SH (RotDonor) toward each acceptor
        in reach (+-15 / +-30 deg for a deep one) and the angle of least bump from 180 in 10-deg steps; His: HE2, HD1."""
        if rotors[k][5] == "his":
            return [0.0, 1.0]
        p_, nb_, ref_, _, _, kind_ = rotors[k]
        if kind_ == "nh3":
            return _snap_clear([180.0, 210.0, 150.0, 240.0], clear(k))
        cands = []
        xh_len = 1.3 if el0[p_] == "S" else 1.0
        for q in heavy_tree.query_ball_point(x[p_], 4.0):
            if q == p_ or not env["acceptor"][q] or ign_w[q] or not _compatible(alt[p_], alt[q:q + 1])[0]:
                continue
            ov = float(np.linalg.norm(x[q] - x[p_])) - (R_H_POLAR + env["radius"][q] + xh_len)
            if ov < -0.001:             # (the bonded neighbour itself, Tyr CZ: Reduce's dihedral is 0 there)
                a0 = 180.0 if q == nb_ else _dihedral(x[ref_], x[nb_], x[p_], x[q])
                cands += [a0] + ([a0 - 15.0, a0 + 15.0] if ov < -0.7 else []) + (
                    [a0 - 30.0, a0 + 30.0] if ov < -0.9 else [])
        cands = [_clamp(c_) for c_ in cands]
        scan = [180.0 + ((i + 1) >> 1) * (1.0 if i & 1 else -1.0) * 10.0 for i in range(36)]
        scan = _snap_clear([t for t in scan if all(abs(_clamp(_clamp(t) - c_)) >= 10.0 for c_ in cands)], clear(k))
        least = scan[int(np.argmax(score(k, scan, ignore, bumps_only=True)))] if scan else 180.0
        cands = sorted(cands + [_clamp(least)], reverse=True)
        ori = [cands[0]]
        for c_ in cands[1:]:
            if abs(ori[-1] - c_) > 5.0 and c_ >= -175.0:
                ori.append(c_)
        return _snap_clear(ori, clear(k))

    def fine_of(k, a0):
        """Reduce's fine orientations around the chosen coarse one, 1-deg steps (the first of equal scores wins)."""
        if rotors[k][5] == "nh3":
            oi = [180.0, 210.0, 150.0, 240.0].index(a0) if a0 in (180.0, 210.0, 150.0, 240.0) else 0
            fine = ([a0 + ((o + 1) >> 1) * (1.0 if o & 1 else -1.0) for o in range(60)] if oi == 0 else
                    [a0 + o - 30.0 for o in range(60)] if oi & 1 else [a0 + 30.0 - o for o in range(60)])
        else:
            fine = [a0 + ((o + 1) >> 1) * (1.0 if o & 1 else -1.0) for o in range(20)]
        return _snap_clear(fine, clear(k))
    for k, (p, nb, ref, names, d, kind) in enumerate(rotors):
        if kind == "me2":               # a base methyl: one of two sets, Probe-scored (thymine C7, fitted)
            starts = np.array([150.0, -30.0])
            sc = _rotor_scores(p, rotor_confs(k, starts), False, ex, ep, tree, env, _bonded_within(p, adj, 3))
            sc -= 0.01 * (starts != 150.0)    # ties: Reduce's more frequent set (thymine C7: 174 of 283)
            rot_pos[k] = (p, list(rotor_confs(k, starts)[int(np.argmax(sc))]))
    for C in sets.values():
        _checkpoint()
        ign = frozenset(a_ for k in C for a_ in (rotors[k][:2] if is_his[k] else rotors[k][:1]))
        low = {k: low_res(k, ign) for k in C}
        S = {k: score(k, low[k], ign) for k in C}

        def others_h(k, chosen_, skip=()):
            hs = [h_of(j, chosen_[j]) for j in nbrs[k] if j not in skip]
            return (np.concatenate([h_[0] for h_ in hs]), np.concatenate([h_[1] for h_ in hs])) if hs else None

        def exact(chosen_, env_=None):  # the set's score with every member where chosen_ puts it
            return sum(float(score(k, [chosen_[k]], ign, add=others_h(k, chosen_), env_=env_)[0]) for k in C)
        if len(C) == 1:
            pick = {C[0]: int(np.argmax(S[C[0]]))}
        else:                           # every combination by own scores plus each pair's effect (Reduce: exhaustive);
            #                             the best few rescored exactly (a dot two partners reach is not additive)
            D = {(k, j): np.stack([score(k, low[k], ign, add=h_of(j, b_)) - S[k] for b_ in low[j]], axis=1)
                 for k in C for j in nbrs[k]}
            sizes = [len(low[k]) for k in C]
            pos_ = {k: i for i, k in enumerate(C)}

            def approx(g):              # own scores plus pair effects of combinations g (rows: state per member)
                return (sum(S[k][g[:, pos_[k]]] for k in C)
                        + sum(Dkj[g[:, pos_[k]], g[:, pos_[j]]] for (k, j), Dkj in D.items()))
            total = math.prod(sizes)    # (Python ints: a set of 35 overflows int64)

            def decode(idx):            # combination numbers -> states, the last member fastest (itertools.product's
                g = np.empty((len(idx), len(C)), np.int64)      # order; no array dimension per member)
                rem = np.array(idx, np.int64)
                for i in range(len(C) - 1, -1, -1):
                    g[:, i], rem = rem % sizes[i], rem // sizes[i]
                return g
            if total <= SET_EXHAUSTIVE:   # every combination, in chunks (the first of equal scores first)
                best_t, best_i = np.zeros(0), np.zeros(0, np.int64)
                for st in range(0, total, 1 << 17):
                    idx = np.arange(st, min(total, st + (1 << 17)), dtype=np.int64)
                    bt = np.concatenate([best_t, approx(decode(idx))])
                    bi = np.concatenate([best_i, idx])
                    o = np.argsort(-bt, kind="stable")[:12]
                    best_t, best_i = bt[o], bi[o]
                cands_ = [{k: int(v) for k, v in zip(C, row)} for row in decode(best_i)]
            else:                       # too many: coordinate ascent from each one's own best, and from there with
                #                         each member put in each of its states (a His pair's other tautomers)
                base0 = {k: int(np.argmax(S[k])) for k in C}
                found = {}
                for start in [base0] + [{**base0, k: b} for k in C for b in range(sizes[pos_[k]]) if b != base0[k]]:
                    pick = dict(start)
                    for _ in range(10):
                        moved = False
                        for k in C:
                            v = S[k] + sum(D[(k, j)][:, pick[j]] + D[(j, k)][pick[j], :] for j in nbrs[k])
                            if int(np.argmax(v)) != pick[k]:
                                pick[k], moved = int(np.argmax(v)), True
                        if not moved:
                            break
                    key_ = tuple(pick[k] for k in C)
                    found.setdefault(key_, float(approx(np.asarray([key_]))[0]))
                cands_ = [dict(zip(C, k_)) for k_ in sorted(found, key=lambda k_: -found[k_])[:12]]
            ex_sc = [exact({k: low[k][c_[k]] for k in C}) for c_ in cands_]
            pick = cands_[int(np.argmax(ex_sc))]
        chosen = {k: low[k][pick[k]] for k in C}
        for k in C:                     # 1-deg refinement by the set's score: the others where they are
            if is_his[k]:
                continue
            f = fine_of(k, chosen[k])
            sc = score(k, f, ign, add=others_h(k, chosen))
            hk = rotor_confs(k, f)
            for j in nbrs[k]:           # (a neighbour whose atoms the trial hydrogens come near)
                xj = np.vstack([x[[*rotors[j][:2], *rotors[j][2]]] if is_his[j] else x[rotors[j][0]][None],
                                rotor_confs(j, [chosen[j]])[0]])     # (a His: its ring atoms, which it scores)
                if np.linalg.norm(hk.reshape(-1, 3)[:, None] - xj[None], axis=2).min() > 3.5:
                    continue
                base = others_h(j, chosen, skip=(k,))
                sj = []
                for t in range(len(f)):
                    add = (hk[t], np.full(len(hk[t]), rotors[k][0]))
                    if base is not None:
                        add = (np.concatenate([base[0], add[0]]), np.concatenate([base[1], add[1]]))
                    sj.append(float(score(j, [chosen[j]], ign, add=add)[0]))
                sc = sc + np.asarray(sj)
            chosen[k] = f[int(np.argmax(sc))]
        env_cur = env                   # his_both: a His takes both ring H where the set scores higher so (its N
        for k in C:                     # then accept no hydrogen bond, from the others either; each comparison
            if his_both and is_his[k]:  # with the upgrades already taken)
                env2 = dict(env_cur, acceptor=env_cur["acceptor"].copy())
                env2["acceptor"][list(rotors[k][:2])] = False
                if exact({**chosen, k: 2.0}, env2) > exact(chosen, env_cur):
                    chosen[k], env_cur = 2.0, env2
        for k in C:
            if is_his[k]:
                his_pos[k] = list(his_h[k][float(chosen[k])])
            else:
                rot_pos[k] = (rotors[k][0], list(rotor_confs(k, [chosen[k]])[0]))
    for rk, (p, pos) in rot_pos.items():
        for nm, h in zip(rotors[rk][3], pos):
            fixed.append((p, nm, h))
    for v in his_pos.values():
        for p, h in v:
            fixed.append((p, "HD1" if an[p] == "ND1" else "HE2", h))
    out, src = _with_h(m0, fixed, an, rn)
    return (out, heavy_ix[src]) if index else out


def _reduce_typing(rn, an, el, t, adj, ri, resseq, lib, ccd_paths) -> tuple:
    """Reduce's own typing of the heavy atoms, which its placement scores with (fixupHeavyAtomElementType): radius
    (C 1.70, aromatic C 1.75, carbonyl C 1.65, the rest Probe's) and acceptor (every O, S and halogen, the aromatic C
    and acceptor N of its tables, a het N with one or two connections in its dictionary, an amino acid's N at a chain
    fragment's start). Its charge rule (two charged atoms: a hydrogen bond only between opposite charges, up to 0.8 A)
    changes nothing here: the hydrogens it adds carry no charge (PDBrec::clone clears them) and no charged heavy atom
    it scores is a donor or an acceptor."""
    from . import restraints as rs
    rad = np.asarray(t["radius"], float).copy()
    acc = np.isin(el, ("O", "S", "F", "CL", "BR", "I"))
    aa, na = np.isin(rn, list(REDUCE_AMINO)), np.isin(rn, list(REDUCE_NUCLEIC_STD))
    arom_c = np.array([a in REDUCE_AROMATIC_HEAVY.get(r, ()) for r, a in zip(rn, an)], bool) & (el == "C")
    co = (el == "C") & ((aa & (an == "C")) | np.array([_CARBONYL.get(r) == a for r, a in zip(rn, an)], bool))
    rad[el == "C"] = _PROBE["C"][0]
    rad[arom_c] = R_C_AROM
    rad[co & ~arom_c] = R_C_CO
    acc |= arom_c
    is_n = el == "N"
    acc |= is_n & np.array([a in REDUCE_ACCEPTOR_N.get(r, ()) for r, a in zip(rn, an)], bool)
    conn: dict = {}                                 # (residue name, atom) -> connections in its dictionary (H too)
    het = set(reduce_het_codes())
    for i in np.flatnonzero(is_n & ~acc & ~aa & ~na & ~np.isin(rn, list(WATER))):
        key = (rn[i], an[i])
        if key not in conn:
            c_ = 0
            mon = lib.get(rn[i])
            if mon is not None and rn[i] in het:
                c_ = sum(rs._name(an[i]) in (rs._name(mon["atoms"][b[0]]), rs._name(mon["atoms"][b[1]]))
                         for b in mon["bonds"])
            elif ccd_paths.get(rn[i]):
                ent = _ccd_entry(ccd_paths[rn[i]], rn[i])
                c_ = sum(an[i] in (u, v) for u, v, _ in ent["bonds"]) if ent else 0
            conn[key] = c_
        acc[i] = conn[key] in (1, 2)
    for i in np.flatnonzero(aa & (an == "N")):     # a fragment's first N (no peptide link, number above 1)
        if not any(an[q] == "C" and ri[q] != ri[i] for q in adj[i]) and (_resnum(resseq[i]) or 0) > 1:
            acc[i] = True
    return rad, acc


def _bond_bump(fixed, x, rn, an, alt, el, t, rotors=None) -> tuple:
    """Reduce's BONDBUMP test (okToPlaceHydHere) on the hydrogens of the plans that carry it - the N-H of its residue
    tables (peptide H, N-terminal Pro, Arg, His, Asn / Gln amides, base N-H) and every hydrogen of its het dictionary
    (a rotor's at its start): one is left out when an atom bonded to its parent (covalent radii - 0.65 to + 0.25 A;
    not of the same amino acid, no hydrogen, no water) lies closer to it than that atom's radius + 0.125 A (+ 0.865 A
    for a metal) - a compressed bond, an N on a metal. An Asn / Gln whose O is on a metal keeps its amide H. Returns
    the hydrogens kept and the rotors kept (OH / SH of het residues tested at their start position)."""
    from scipy.spatial import cKDTree
    if not fixed and not rotors:
        return fixed, rotors or []
    tree = cKDTree(x)
    metal = np.array([_PROBE.get(e, (0, 0, ""))[2] == "M" for e in el])
    water = np.isin(rn, list(WATER))

    def bumps(p, h):
        r = rn[p]
        for q in tree.query_ball_point(x[p], t["cov"][p] + 2.68 + 0.25):
            if q == p or water[q] or (r in REDUCE_AMINO and t["res"][q] == t["res"][p]) \
                    or not _compatible(alt[p], alt[q:q + 1])[0]:
                continue
            dq = np.linalg.norm(x[q] - x[p])
            ex = t["cov"][p] + t["cov"][q]
            if dq < t["cov"][p] + 0.1 or not ex - 0.65 <= dq <= ex + 0.25:
                continue
            if np.linalg.norm(h - x[q]) < t["radius"][q] + (0.865 if metal[q] else 0.125):
                return True
        return False
    keep = []
    for f_ in fixed:
        p, nm, h = f_[:3]
        r = rn[p]
        het = r not in REDUCE_STD and r not in WATER
        if not (het or (nm == "H" and an[p] == "N" and r in AA) or (r == "PRO" and nm in ("H2", "H3"))
                or nm in BONDBUMP_H.get(r, ())):
            keep.append(f_)
            continue
        if r in ("ASN", "GLN"):
            o = [q for q in tree.query_ball_point(x[p], 2.6) if t["res"][q] == t["res"][p]
                 and an[q] == ("OD1" if r == "ASN" else "OE1")]
            if any(metal[q] and _compatible(alt[o[0]], alt[q:q + 1])[0]
                   and t["cov"][o[0]] + t["cov"][q] - 0.65 <= np.linalg.norm(x[q] - x[o[0]])
                   <= t["cov"][o[0]] + t["cov"][q] + 0.25 for q in tree.query_ball_point(x[o[0]], 3.2)) if o else False:
                keep.append(f_)
                continue
        if not bumps(p, h):
            keep.append(f_)
    kept_rot = []
    for rot in rotors or []:
        p, nb_, ref_, names, d, kind = rot
        if kind == "oh" and rn[p] not in REDUCE_STD and rn[p] not in WATER:
            if bumps(p, x[p] + (_rotor(x[p], x[nb_], x[ref_], (180.0,))[0] - x[p]) * d):
                continue
        kept_rot.append(rot)
    return keep, kept_rot


def _reduce_aromatic_h(fixed, rn, adj, el) -> np.ndarray:
    """Per placed hydrogen (parent, name, xyz): whether Reduce types it aromatic (Har / Ha+p): by name in its own
    residue tables, else by the het dictionary's rule (the parent has two heavy neighbours and this one H)."""
    if not fixed:
        return np.zeros(0, bool)
    per_parent: dict = {}
    for p, nm, *_ in fixed:
        per_parent.setdefault(p, set()).add(nm)
    out = np.zeros(len(fixed), bool)
    for k, (p, nm, *_) in enumerate(fixed):
        r = rn[p]
        if r in REDUCE_STD:
            out[k] = nm in REDUCE_AROMATIC_H.get(r, ())
        else:
            out[k] = len(per_parent[p]) == 1 and sum(el[q] != "H" for q in adj[p]) == 2
    return out


_CCD_CACHE: dict = {}


def _ccd_entry(path: str, name: str) -> dict | None:
    """A CCD entry's atoms (name -> element, ideal xyz), bonds (name pairs, order), leaving atoms."""
    import os
    try:
        st = os.stat(path)
        key = (path, name, st.st_mtime_ns, st.st_size)       # (a file written again is read again)
    except OSError:
        key = (path, name)
    if key in _CCD_CACHE:
        return _CCD_CACHE[key]
    from .ligandreport import _cif_categories
    try:
        c = _cif_categories(path, ("chem_comp_atom", "chem_comp_bond"))
    except OSError:
        return None
    atoms, leaving = {}, set()
    for a in c["chem_comp_atom"]:
        if a.get("comp_id") and a["comp_id"].strip('"').upper() != name.upper():
            continue
        nm = a.get("atom_id", "").strip('"')
        xyz = None
        for kx in ("pdbx_model_cartn_{}_ideal", "model_cartn_{}"):
            try:
                xyz = np.array([float(a[kx.format(q)]) for q in "xyz"])
                break
            except (KeyError, ValueError):
                continue
        if xyz is None:
            continue
        atoms[nm] = (str(a.get("type_symbol", "")).upper(), xyz)
        if str(a.get("pdbx_leaving_atom_flag", "N")).upper() == "Y":
            leaving.add(nm)
    bonds = []
    for b in c["chem_comp_bond"]:
        u, v = b.get("atom_id_1", "").strip('"'), b.get("atom_id_2", "").strip('"')
        if u in atoms and v in atoms:
            arom = str(b.get("pdbx_aromatic_flag", "N")).upper() == "Y"
            bonds.append((u, v, "AROM" if arom else str(b.get("value_order", "SING")).upper()[:4]))
    out = dict(atoms=atoms, bonds=bonds, leaving=leaving) if atoms else None
    _CCD_CACHE[key] = out
    return out


def _kabsch(P, Q):
    """R, t with R P + t ~ Q (rows are points)."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    dd = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, dd]) @ U.T
    return R, qc - R @ pc


_PLAN_CACHE: dict = {}
_R_DEG2RAD = 0.017453     # Reduce's own degree (toolclasses), for its positions to 0.0001 A


def _r_rotate(p, theta, a, b):
    """Reduce's Point3d::rotate: p turned by theta deg (right-handed) about the axis from a to b, through b."""
    k = _unit(b - a)
    th = theta * _R_DEG2RAD
    v = p - b
    return b + v * math.cos(th) + np.cross(k, v) * math.sin(th) + k * np.dot(k, v) * (1.0 - math.cos(th))


def _r_dihedral(p1, p2, p3, p4) -> float:
    """Reduce's dihedral (deg; Point3d.cpp, its arc-cosine and constants)."""
    d = np.cross(p1 - p2, p3 - p2)
    b = p2 - p3
    e = np.cross(b, p4 - p3)
    dm, em = np.linalg.norm(d), np.linalg.norm(e)
    theta = math.acos(max(-1.0, min(1.0, float(np.dot(d, e) / (dm * em))))) if dm * em >= 0.0001 else 0.0
    f = np.cross(d, b)
    fm = np.linalg.norm(f)
    phi = math.acos(max(-1.0, min(1.0, float(np.dot(f, e) / (fm * em))))) if fm * em >= 0.0001 else 0.0
    return (-theta if phi * 57.29578 > 90.0 else theta) * 57.29578


def _r_type3(a1, a2, a3, d, theta, phi):
    """Reduce's type-3 position (H3XR): at d from a1, theta deg from a2, dihedral phi about a2-a1 from a3."""
    nrm = _unit(np.cross(_unit(a1 - a2), _unit(a3 - a2))) * d
    pos4 = _r_rotate(a1 + nrm, phi - 90.0, a2, a1)
    pos5 = np.cross(_unit(pos4 - a1), _unit(a2 - a1)) + a1
    return _r_rotate(pos4, 90.0 - theta, a1, pos5)


def _r_place(typ, loc, d, ang1, ang2):
    """Reduce's atomPlacementPlan::placeH for plan types 1-4 and 6 (loc: the plan's atoms, parent first)."""
    a1 = loc[0]
    if typ == 1:
        return a1 - _unit(_unit(loc[1] - a1) + _unit(loc[2] - a1) + _unit(loc[3] - a1)) * d
    if typ == 2:
        between = a1 + (_unit(loc[1] - a1) + _unit(loc[2] - a1)) * 0.5
        return _r_type3(a1, between, loc[1], d, ang1, 90.0)
    if typ == 3:
        return _r_type3(a1, loc[1], loc[2], d, ang1, ang2)
    if typ == 4:
        return a1 - _unit((_unit(loc[1] - a1) + _unit(loc[2] - a1)) * 0.5) * d
    return a1 + _unit(a1 - loc[1]) * d


def _reduce_plans(ent) -> list:
    """Reduce's placement plan (CTab's planHplacement, from its het dictionary) for each hydrogen of a CCD entry, from
    the entry's bonds in file order (130 of 157 entries tried list them in the order of Reduce's dictionary; the others
    were revised since): (H, type, plan atoms - the parent first, X-H, angle, dihedral, kind fixed / oh / nh3, the
    position of the H among its parent's hydrogens). No hydrogen on a phosphate's O, as Reduce's dictionary. Type 1: three heavy neighbours; 2: two, parent with four bonds
    (+-126.5 deg); 4: two, parent with three (planar); 3: one, dihedral from the neighbour's first other heavy
    atom - 180 / 60 / -60 on a parent with four bonds, 0 / 180 with three, 180 with two; 6: linear (C with two)."""
    A = ent["atoms"]
    conn = {a: [] for a in A}
    for u, v, _ in ent["bonds"]:
        conn[u].append(v)
        conn[v].append(u)

    def is_h(a):
        return A[a][0] in ("H", "D")
    out = []
    for h in A:
        if not is_h(h) or not conn[h]:
            continue
        x1 = conn[h][0]
        names, nh, which = [x1], 0, 0
        for q in conn[x1]:
            if is_h(q):
                nh += 1
                which = nh if q == h else which
            else:
                names.append(q)
        nn, nc, e1 = len(names) - 1, len(conn[x1]), A[x1][0]
        if e1 == "O" and any(A[q][0] == "P" for q in names[1:]):
            continue                        # (a phosphate's OH: left out of Reduce's dictionary, 9,431 of 9,600)
        d = {"N": 0.86, "O": 0.84, "S": 1.2}.get(e1, 0.97)
        typ, ang1, ang2, kind = 0, 0.0, 0.0, "fixed"
        if nn == 3:
            typ = 1
        elif nn == 2 and nc == 4:
            typ, ang1 = 2, (126.5 if which == 1 else -126.5)
        elif nn == 2 and nc == 3:
            typ = 4
        elif nn == 1:
            x3 = next((q for q in conn[names[1]] if q != x1 and not is_h(q)), None)
            if x3 is not None:
                if nc == 4:
                    typ, ang1, ang2 = 3, 109.5, (180.0, 60.0, -60.0)[min(which, 3) - 1]
                    kind = "nh3" if e1 == "N" and A[names[1]][0] != "S" else "fixed"
                elif nc == 3:
                    typ, ang1, ang2 = 3, 120.0, (0.0 if which == 1 else 180.0)
                elif nc == 2 and e1 == "C":
                    typ = 6
                elif nc == 2:
                    typ, ang1, ang2 = 3, 109.5, 180.0
                    kind = "oh" if e1 in ("O", "S") else "fixed"
                names.append(x3)
        if typ == 3 and nc == 4 and e1 == "C" and nh == 3 and kind == "fixed" and A[names[1]][0] != "S":
            ring = _methyl_ring(x1, conn, is_h)
            if ring:                        # (an aromatic methyl when the ring is flat: Reduce's RotAromMethyl)
                kind = ("arom",) + tuple(ring)
        if typ:
            out.append((h, typ, names[:{1: 4, 6: 2}.get(typ, 3)], d, ang1, ang2, kind, which))
    return out


def _methyl_ring(c, conn, is_h) -> list:
    """Reduce's findRingBondedToMethyl: the 5- or 6-membered ring its depth-first search finds through the atom a
    methyl carbon is bonded to (connections taken last to first, as its stack), or []."""
    xc = next((q for q in conn[c] if not is_h(q)), None)
    if xc is None:
        return []
    visited, L = {c}, []
    stack = [(xc, 1)]
    while stack:
        a, depth = stack.pop()
        if len(conn[a]) > 1 and depth < 7:
            visited.add(a)
            del L[depth - 1:]
            parent = L[-1] if L else None
            L.append(a)
            for q in reversed(conn[a]):
                if q != parent:
                    if q == xc and depth > 4:
                        return list(L)
                    if q not in visited:
                        stack.append((q, depth + 1))
    return []


def _flat_ring(xyz) -> bool:
    """Reduce's planarity test of an aromatic ring: every dihedral of four consecutive atoms within 10 deg of 0 / 180."""
    n = len(xyz)
    for i in range(n):
        d = _r_dihedral(xyz[i], xyz[(i + 1) % n], xyz[(i + 2) % n], xyz[(i + 3) % n]) % 180.0
        if 10.0 < d < 170.0:
            return False
    return True


def _ccd_hydrogens(path, name, s, e, an, alt, x, n_bonded) -> tuple:
    """The hydrogens of a residue from its CCD entry by Reduce's plans (_reduce_plans): ([(parent, name, xyz)], rotors
    [(parent, neighbour, reference, names, X-H, kind)]). A plan needs all its atoms; an OH / SH or NH3 whose parent
    has another bond (n_bonded(parent) >= 2: an ester, a phosphate's link) gets none, as Reduce's rotatable plans."""
    ent = _ccd_entry(path, name)
    if ent is None:
        return [], []
    if (path, name) not in _PLAN_CACHE:
        _PLAN_CACHE[(path, name)] = _reduce_plans(ent)
    plans = _PLAN_CACHE[(path, name)]
    confs = sorted(set(alt[s:e]) - {""}) or [""]
    fixed, rotors = [], []
    for ci, conf in enumerate(confs):
        at = {}
        for k in range(s, e):
            if alt[k] in ("", conf):
                at.setdefault(an[k], k)
        groups: dict = {}
        for h, typ, names, d, ang1, ang2, kind, which in plans:
            if any(q not in at for q in names):
                continue
            p = at[names[0]]
            if alt[p] == "" and ci > 0 and all(alt[at[q]] == "" for q in names):
                continue
            if isinstance(kind, tuple):         # an aromatic methyl: two staggered sets when its ring is flat
                ring = [at.get(q) for q in kind[1:]]
                kind = "me2" if None not in ring and _flat_ring(x[ring]) else "fixed"
            elif kind != "fixed" and n_bonded(p) >= 2:
                continue
            if kind == "fixed":
                fixed.append((p, h, _r_place(typ, x[[at[q] for q in names]], d, ang1, ang2)))
            else:
                groups.setdefault((p, at[names[1]], at[names[2]], d, kind), []).append((which, h))
        for (p, nb, ref, d, kind), hs in groups.items():
            hs.sort()
            names = [hs[0][1]] if kind == "oh" else [n_ for _, n_ in (hs[0], hs[2], hs[1])] if len(hs) == 3 else None
            if names is None:                   # (an NH3 plan with a hydrogen less: placed where the plans put them)
                fixed += [(p, n_, _r_place(3, x[[p, nb, ref]], d, 109.5, (180.0, 60.0, -60.0)[min(w_, 3) - 1]))
                          for w_, n_ in hs]
                continue
            rotors.append((p, nb, ref, names, d, kind))
    return fixed, rotors


def _resnum(v) -> int | None:
    t = "".join(c for c in str(v) if c.isdigit() or c == "-")
    try:
        return int(t)
    except ValueError:
        return None


def lib_h(res: str, atom: str, mon: dict) -> bool:
    from . import restraints as rs
    return bool(mon["h"].get(rs._name(atom)) or mon["h"].get(atom))


def _bonded_within(p: int, adj: list, k: int) -> set:
    out, front = {p}, {p}
    for _ in range(k):
        front = {q for a in front for q in adj[a]} - out
        out |= front
    return out


GAP_SCALE = 0.25    # Probe's contact score: exp(-(gap / 0.25)^2) per dot


REDUCE_NBOND = 3     # Reduce (NBondCutoff): atoms within 3 bonds of a scoring atom neither score nor keep its dots


def _hops(p: int, adj: list, k: int) -> dict:
    """Atom -> bonds from p, up to k."""
    d, front = {p: 0}, [p]
    for s_ in range(1, k + 1):
        nxt = []
        for a in front:
            for q in adj[a]:
                if q not in d:
                    d[q] = s_
                    nxt.append(q)
        front = nxt
    return d


def _group_scores(parent, confs, polar, ex, ep, tree, env, hops, parent_acceptor=None, bumps_only=False,
                  ignore=frozenset(), extra=None, r_h=None) -> np.ndarray:
    """Reduce's score (reduce 4.16, AtomPositions::atomScore; probe radius 0) of a group - the parent atom and its
    hydrogens - per conformation in confs (lists of hydrogen positions): a dot inside an atom more than 3 bonds from
    the dot's own atom (a hydrogen: 2 from its parent) is a hydrogen bond (+4 x overlap; past 0.6 A a bump) or a bump
    (-10 x overlap), overlap = half the dot's depth in the deepest such atom; contact dots do not score (no probe); a
    dot inside a bonded atom is dropped. bumps_only: hydrogen bonds count as bumps (Reduce's least-bump scan).
    ignore: parents whose hydrogens in ex are left out (a set's previous positions); extra: (xyz, parents) of further
    polar hydrogens (another rotor of the set where it is tried). r_h: the group's hydrogen radius (default: polar or
    not)."""
    from scipy.spatial.distance import cdist
    n = env["n"]
    rad, pol = env["radius"], env["polar"]
    r_h = (R_H_POLAR if polar else R_H) if r_h is None else r_h
    xp = ex[parent]
    r_p = rad[parent]
    near = np.asarray(tree.query_ball_point(xp, max(r_p, 1.3 + r_h) + env["rmax"]), int)
    near = near[near != parent]
    own = np.where(near < n, near, ep[near])
    stale = (near >= n) & ((own == parent) | np.isin(own, list(ignore)))
    stale |= (near < n) & env["ignored"][np.minimum(near, n - 1)]       # (waters Reduce ignores)
    keep = _compatible(env["alt"][parent], env["alt"][own]) & ~stale
    near, own = near[keep], own[keep]       # (another conformer: no; the group's own hydrogens of a previous pass: no)
    is_h = near >= n
    rk = np.where(near < len(rad), rad[np.minimum(near, len(rad) - 1)], R_H_POLAR)
    xk = ex[near]
    acc_k = ~is_h & env["acceptor"][np.minimum(near, n - 1)]
    don_k = is_h & np.where(near < len(pol), pol[np.minimum(near, len(pol) - 1)], True)
    dum = env["dummy"]
    dum_k = np.where(near < len(dum), dum[np.minimum(near, len(dum) - 1)], False)
    if extra is not None and len(extra[0]):
        ax, ap = np.asarray(extra[0], float).reshape(-1, 3), np.asarray(extra[1], int)
        ok = _compatible(env["alt"][parent], env["alt"][ap])
        ax, ap = ax[ok], ap[ok]
        xk, own = np.concatenate([xk, ax]), np.concatenate([own, ap])
        rk = np.concatenate([rk, np.full(len(ap), R_H_POLAR)])
        is_h = np.concatenate([is_h, np.ones(len(ap), bool)])
        acc_k = np.concatenate([acc_k, np.zeros(len(ap), bool)])
        don_k = np.concatenate([don_k, np.ones(len(ap), bool)])
        dum_k = np.concatenate([dum_k, np.zeros(len(ap), bool)])
    hop = np.asarray([hops.get(int(o), 99) for o in own], int) + is_h
    p_acc = env["acceptor"][parent] if parent_acceptor is None else parent_acceptor

    def dot_scores(D, max_hop, donor, acceptor):
        """Per-dot scores against the atoms more than max_hop bonds away; NaN where a dot lies inside a bonded one."""
        if _contacts is not None:
            # Stream neighbours in tree order. The native result owns its
            # storage, and the remaining reductions still use numpy.
            hb = (donor & acc_k) | (acceptor & don_k)
            raw = _contacts.scores(np.require(D, np.float64, ["C", "A"]),
                                   np.require(xk, np.float64, ["C", "A"]),
                                   np.require(rk, np.float64, ["C", "A"]),
                                   hop <= max_hop, hb, dum_k, acceptor, HB_MAX,
                                   -BUMP_W if bumps_only else HB_W, BUMP_W)
            return np.frombuffer(raw, dtype=np.float64)
        out = np.zeros(len(D))
        inter = hop > max_hop
        if not acceptor:
            inter = inter & ~dum_k             # (a water's dummy hydrogen only donates a hydrogen bond)
        if inter.any():
            gap = cdist(D, xk[inter]) - rk[inter][None]
            gap[gap > 0] = np.inf
            j = gap.argmin(1)
            g = gap[np.arange(len(D)), j]
            hb = (donor & acc_k[inter][j]) | (acceptor & don_k[inter][j])
            close = hb & (g < -HB_MAX)
            ov = 0.5 * -np.where(close, g + HB_MAX, g)
            s_ = np.where(hb & ~close, (-BUMP_W if bumps_only else HB_W) * ov, -BUMP_W * ov)
            out = np.where(np.isfinite(g), s_, 0.0)
        bonded = (hop <= max_hop) & ~dum_k
        if bonded.any():
            out[(cdist(D, xk[bonded]) < rk[bonded][None]).any(1)] = np.nan
        return out
    up = _dots_of(r_p) / r_p
    dots_p = xp + up * r_p
    per_p = dot_scores(dots_p, REDUCE_NBOND, False, p_acc)
    H = np.asarray(confs, float).reshape(len(confs), -1, 3)            # (C, nH, 3)
    if not H.shape[1]:
        return np.full(len(confs), np.nansum(per_p) / DOT_DENSITY)
    inside = (cdist(dots_p, H.reshape(-1, 3)) < r_h).reshape(len(dots_p), H.shape[0], H.shape[1]).any(2).T
    out = np.where(inside | np.isnan(per_p)[None], 0.0, np.nan_to_num(per_p)[None]).sum(1)
    uh = _dots_of(r_h) / r_h
    dots_h = H[:, :, None, :] + uh[None, None] * r_h                     # (C, nH, Dh, 3)
    per_h = dot_scores(dots_h.reshape(-1, 3), REDUCE_NBOND - 1, polar, False).reshape(dots_h.shape[:-1])
    drop = np.isnan(per_h) | (np.linalg.norm(dots_h - xp, axis=3) < r_p)
    for k in range(H.shape[1]):
        for q in range(H.shape[1]):
            if q != k:
                drop[:, k] |= np.linalg.norm(dots_h[:, k] - H[:, q, None, :], axis=2) < r_h
    out += np.where(drop, 0.0, per_h).sum((1, 2))
    return out / DOT_DENSITY


def _rotor_scores(parent, confs, polar, ex, ep, tree, env, excl, parent_acceptor=None) -> np.ndarray:
    """Probe's dot score (per A^2) of a group - the parent atom and its hydrogens - for each conformation in confs
    (a list of hydrogen position lists): a contact dot gains exp(-(gap / 0.25)^2), a hydrogen-bond dot HB_W x overlap
    (to HB_MAX, past it a bump), a bump dot loses BUMP_W x overlap (overlap = half the dot's depth, as Probe). Atoms
    within 3 bonds of the parent and hydrogens on them neither score nor take dots; the parent's dots inside its own
    hydrogens are dropped (a hydrogen pointed at a too-close acceptor takes the parent's bump as a hydrogen bond)."""
    n = env["n"]
    r_h = R_H_POLAR if polar else R_H
    xp = ex[parent]
    r_p = env["radius"][parent]
    reach_h = 1.0 + r_h + 2 * PROBE_R           # a hydrogen's dots lie within 1.0 + r_h of the parent
    near = np.asarray(tree.query_ball_point(xp, max(reach_h, r_p + 2 * PROBE_R) + 2.1), int)
    own = np.where(near < n, near, ep[near])
    keep = ~np.isin(own, list(excl)) & _compatible(env["alt"][parent], env["alt"][own])   # (another conformer: no)
    keep &= ~np.where(near < len(env["dummy"]), env["dummy"][np.minimum(near, len(env["dummy"]) - 1)], False)
    near = near[keep]
    rk = np.where(near < len(env["radius"]), env["radius"][np.minimum(near, len(env["radius"]) - 1)], R_H_POLAR)
    dk = np.linalg.norm(ex[near] - xp, axis=1)
    keep = dk <= np.maximum(reach_h, r_p + 2 * PROBE_R) + rk
    near, rk = near[keep], rk[keep]
    xk = ex[near]
    acc_k = (near < n) & env["acceptor"][np.minimum(near, n - 1)]
    don_k = (near >= n) & np.where(near < len(env["polar"]), env["polar"][np.minimum(near, len(env["polar"]) - 1)], True)
    p_acc = env["acceptor"][parent] if parent_acceptor is None else parent_acceptor

    def score_dots(dots, exploc, donor, acceptor):
        """Per-dot scores against the interacting atoms (dots (..., D, 3))."""
        shp = dots.shape[:-1]
        if not len(near):
            return np.zeros(shp)
        d2 = dots.reshape(-1, 3)
        dist = cdist(d2, xk)
        reach = cdist(exploc.reshape(-1, 3), xk) <= rk[None] + PROBE_R
        gap = np.where(reach, dist - rk[None], np.inf)
        j = gap.argmin(1)
        g = gap[np.arange(len(d2)), j]
        hb = (donor & acc_k[j]) | (acceptor & don_k[j])
        per = np.zeros(len(d2))
        ok = np.isfinite(g)
        con = ok & (g > 0)
        per[con] = np.exp(-(g[con] / GAP_SCALE) ** 2)
        ov = ok & (g <= 0)
        hbo = ov & hb & (g >= -HB_MAX)
        per[hbo] = HB_W * 0.5 * -g[hbo]
        bad = ov & ~hbo
        g_bad = np.where(hb[bad], g[bad] + HB_MAX, g[bad])
        per[bad] = -BUMP_W * 0.5 * -np.minimum(g_bad, 0.0)
        return per.reshape(shp)
    from scipy.spatial.distance import cdist
    up = _dots_of(r_p) / r_p
    dots_p = xp + up * r_p
    per_p = score_dots(dots_p, xp + up * (r_p + PROBE_R), False, p_acc)
    H = np.asarray(confs, float).reshape(len(confs), -1, 3)          # (C, nH, 3)
    out = np.zeros(len(confs))
    if H.shape[1]:
        inside = (cdist(dots_p, H.reshape(-1, 3)) < r_h).reshape(len(dots_p), H.shape[0], H.shape[1]).any(2).T
        out += np.where(inside, 0.0, per_p[None]).sum(1)
        uh = _dots_of(r_h) / r_h
        dots_h = H[:, :, None, :] + uh[None, None] * r_h                 # (C, nH, Dh, 3)
        ins = np.linalg.norm(dots_h - xp, axis=3) < r_p
        for k in range(H.shape[1]):
            for q in range(H.shape[1]):
                if q != k:
                    ins[:, k] |= np.linalg.norm(dots_h[:, k] - H[:, q, None, :], axis=2) < r_h
        per_h = score_dots(dots_h, H[:, :, None, :] + uh[None, None] * (r_h + PROBE_R), polar, False)
        out += np.where(ins, 0.0, per_h).sum((1, 2))
    else:
        out += per_p.sum()
    return out / DOT_DENSITY


def _with_h(m0, new: list, an, rn):
    """m0 with the hydrogens (parent, name, xyz) inserted after their residue's heavy atoms; names in the wwPDB's form."""
    from dataclasses import fields, replace
    if not new:
        return m0, np.arange(len(m0))
    par = np.asarray([h[0] for h in new], int)
    names = np.asarray([wwpdb_name(rn[p], an[p], nm) for p, nm, *_ in new])
    over = [(k, h[3]) for k, h in enumerate(new) if len(h) > 3]     # (alternate label, occupancy) of its own
    xyz = np.asarray([h[2] for h in new], float)
    ri = _res_index(m0)
    order_key = np.concatenate([ri.astype(float), ri[par] + 0.5])
    allx = np.concatenate([np.asarray(m0.xyz, float), xyz])
    src = np.concatenate([np.arange(len(m0)), par])
    o = np.argsort(order_key, kind="stable")
    vals = {}
    for f in fields(m0):
        if f.name in ("ss", "links"):
            continue
        v = getattr(m0, f.name)
        if f.name == "xyz":
            vals[f.name] = allx[o]
        elif f.name == "element":
            vals[f.name] = np.concatenate([np.asarray(v).astype("U2"), np.full(len(new), "H", "U2")])[o]
        elif f.name == "name":
            w = max(np.asarray(v).dtype.itemsize // 4 if np.asarray(v).dtype.kind == "U" else 4, 4)
            vals[f.name] = np.concatenate([np.asarray(v).astype(f"U{w}"), names.astype(f"U{w}")])[o]
        else:
            a = np.asarray(v)
            b = a[par].copy()
            for k, (al, oc) in over:
                if f.name in ("altloc", "alt", "alt_id", "label_alt_id"):
                    b[k] = al
                elif f.name in ("occ", "occupancy"):
                    b[k] = oc
            vals[f.name] = np.concatenate([a, b])[o]
    return replace(m0, **vals), src[o]


# geostd's hydrogen names -> the wwPDB's, where they differ (the prochiral pairs follow from the placement: e.g. our
# H2' lands where Reduce writes H2''): matched to Reduce's within 0.8 A on the 28 calibration models
# (scripts/hydrogen_check.py). The amino acids, MSE, SEP and PSU carry the wwPDB's names in the library already
# (scripts/make_monomer_restraints.py REDUCE_H_NAMES).
WWPDB_H = {
    ("A", "H61"): "H62", ("A", "H62"): "H61", ("C", "H41"): "H42", ("C", "H42"): "H41", ("DA", "H2'"): "H2''",
    ("DA", "H2''"): "H2'", ("DA", "H61"): "H62", ("DA", "H62"): "H61", ("DC", "H2'"): "H2''", ("DC", "H2''"): "H2'",
    ("DC", "H41"): "H42", ("DC", "H42"): "H41", ("DG", "H2'"): "H2''", ("DG", "H2''"): "H2'", ("DG", "H21"): "H22",
    ("DG", "H22"): "H21", ("DT", "H2'"): "H2''", ("DT", "H2''"): "H2'", ("DT", "H72"): "H73", ("DT", "H73"): "H72",
}


def wwpdb_name(res: str, parent: str, name: str) -> str:
    return WWPDB_H.get((res, name), name)


# --------------------------------------------------------------------------------------------- report / editor
def pdb_precision(m):
    """m with its coordinates as a PDB file holds them (3 decimals, rounded as printf's %8.3f): MolProbity hands Reduce
    and Probe a PDB file, so the hydrogens are placed from, and the contacts measured on, these coordinates."""
    from dataclasses import replace
    x = np.asarray(m.xyz, float)
    r = np.char.mod("%.3f", x).astype(float) if x.size else x.copy()
    return replace(m, xyz=r.reshape(x.shape))


H_CACHE_KEEP = 48                       # models' placements kept (each ~1-3 MB)
H_CACHE_FORMAT = 1


def _ccd_names(m) -> list:
    """The residue names add_hydrogens may look up in the CCD (its rule, a superset: outside Reduce's standard set or
    not in the library, not water, in Reduce's het dictionary, some residue of the name with more than one heavy atom
    and not a lone ion) - asked once each here, so the placement can be keyed by the entries' bytes."""
    from . import restraints as rs
    rn = np.char.strip(np.asarray(m.resname).astype(str))
    if not len(rn):
        return []
    heavy = ~np.isin(np.char.strip(np.asarray(m.element).astype(str)).astype(str), ("H", "D"))
    ri = _res_index(m)
    lib = rs.library()["monomers"]
    het = reduce_het_codes()
    out = set()
    for name in set(rn.tolist()):
        if name in WATER or name in _PROBE_IONS or name not in het or (name in lib and name in REDUCE_STD):
            continue
        sel = (rn == name) & heavy
        if sel.any() and np.bincount(ri[sel]).max() > 1:
            out.add(name)
    return sorted(out)


def _h_key(m, ccd_paths: dict) -> str:
    """What add_hydrogens(m, ccd, index=True) depends on, hashed: every field of the model, the CCD entries it may use
    (their bytes), the restraint library (its files, the user's registered monomers: restraints.user_key), Reduce's het
    dictionary and the source of the code that places hydrogens (this module, restraints, modelval's Model and
    helpers, ligandreport's CIF reader). The other measuring modules are not in it: their updates keep a placement."""
    import dataclasses
    import hashlib
    import json
    import os
    from . import restraints as rs
    h = hashlib.blake2b(digest_size=20)
    h.update(f"format{H_CACHE_FORMAT}".encode())
    here = os.path.dirname(os.path.abspath(__file__))
    for f in ("modelh.py", "restraints.py", "modelval.py", "ligandreport.py"):
        with open(os.path.join(here, f), "rb") as fh:
            h.update(fh.read())
    for f in ("monomers.json.gz", "SOURCES.json", "reduce_het_codes.txt.gz"):
        p = os.path.join(rs._DATA, f)
        if os.path.isfile(p):
            with open(p, "rb") as fh:
                h.update(hashlib.blake2b(fh.read(), digest_size=16).digest())
        else:
            h.update(f"no {f}".encode())
    h.update(rs.user_key().encode())
    for name in sorted(ccd_paths):
        h.update(f"ccd {name}:".encode())
        path = ccd_paths[name]
        if path:
            with open(path, "rb") as fh:
                h.update(fh.read())
    for fd in dataclasses.fields(m):
        v = getattr(m, fd.name)
        h.update(fd.name.encode())
        if isinstance(v, np.ndarray):
            if v.dtype == object:
                raise TypeError(f"{fd.name}: object array")
            h.update(str((v.dtype.str, v.shape)).encode())
            h.update(np.ascontiguousarray(v).tobytes())
        else:
            h.update(json.dumps(v, sort_keys=True).encode())        # (ss, links: plain lists; anything else refuses)
    return h.hexdigest()


def _h_write(fn: str, mh, src) -> None:
    """The placement as arrays (.npz, no pickle) and its list fields as JSON; a temporary file per writer, replaced."""
    import dataclasses
    import json
    import os
    import uuid
    arrays, lists = {"_src": np.asarray(src)}, {}
    for fd in dataclasses.fields(mh):
        v = getattr(mh, fd.name)
        if isinstance(v, np.ndarray):
            if v.dtype == object:
                return
            arrays[fd.name] = v
        else:
            lists[fd.name] = v
    arrays["_lists"] = np.asarray(json.dumps(lists))
    tmp = f"{fn}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        pathmap.replace(tmp, fn)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _h_read(fn: str, m):
    """(model with hydrogens, source index) from _h_write's file, checked (fields, lengths, index range), or None."""
    import dataclasses
    import json
    from . import modelval as mv
    with np.load(fn, allow_pickle=False) as z:
        src = np.asarray(z["_src"])
        lists = json.loads(str(z["_lists"]))
        kw = {}
        for fd in dataclasses.fields(mv.Model):
            if fd.name in z.files:
                kw[fd.name] = np.asarray(z[fd.name])
            elif fd.name in lists:
                v = lists[fd.name]
                if fd.name == "ss" and v is not None:
                    v = [tuple(p) for p in v]
                kw[fd.name] = v
    mh = mv.Model(**kw)
    n = len(np.asarray(mh.xyz))
    if src.ndim != 1 or len(src) != n or src.dtype.kind not in "iu" or (n and (src.min() < 0 or src.max() >= len(m.xyz))):
        return None
    return mh, src


def placed_cached(m, ccd=None):
    """add_hydrogens(m, ccd=ccd, index=True), kept on disk (the user's Celeris folder, cache/hydrogens) by _h_key: the
    placement is ~85 % of a model's first opening in the editor (6-11 s for 11-17k atoms) and was made again after
    every update of any measuring module (the editor's numbers key holds them all). ccd (a function name -> path, or a
    dict) is asked once per name here and the same answers are used for the placement."""
    import os
    paths = {}
    if ccd is not None:
        ask = ccd.get if isinstance(ccd, dict) else ccd
        paths = {name: ask(name) for name in _ccd_names(m)}
        fixed = dict(paths)
        ccd = lambda name: fixed[name] if name in fixed else ask(name)      # noqa: E731
    try:
        from .userprojects import config_dir
        d = os.path.join(config_dir(), "cache", "hydrogens")
        fn = os.path.join(d, _h_key(m, paths) + ".npz")
    except (OSError, TypeError, ValueError):     # (a field that is not plain data, a CCD file unreadable): placed as before
        return add_hydrogens(m, ccd=ccd, index=True)
    try:
        got = _h_read(fn, m)
        if got is not None:
            os.utime(fn)
            return got
    except (OSError, ValueError, KeyError, TypeError):
        pass
    got = add_hydrogens(m, ccd=ccd, index=True)
    try:
        os.makedirs(d, mode=0o700, exist_ok=True)
        _h_write(fn, *got)
        kept = sorted((os.path.join(d, f) for f in os.listdir(d) if f.endswith(".npz")), key=os.path.getmtime)
        for old in kept[:-H_CACHE_KEEP]:
            os.remove(old)
    except OSError:
        pass
    return got


def for_report(m, ccd=None, log=print, top: int = 200) -> dict:
    """MolProbity's all-atom contacts of a model (one conformer, no hydrogens needed): hydrogens placed, clashes counted.
    Returns summary (clashscore, clashscore_clashes, clashscore_atoms, hydrogens_placed, hydrogens_missing: residues
    that got none - no library or CCD entry), per_residue {residue key "chain:number:name": clashes} and the worst
    clashes [(atom label, atom label, overlap)], deepest first; model (m with the hydrogens), contacts (contacts'
    dict on it) and source (per atom of that model the atom of m it is, a hydrogen its parent's)."""
    import time
    t0 = time.perf_counter()
    mh, src = placed_cached(pdb_precision(m), ccd)
    mh = pdb_precision(mh)                  # (Reduce writes its hydrogens at that precision too)
    c = contacts(mh)
    keys = np.char.add(np.char.add(np.char.add(np.char.strip(np.asarray(mh.chain).astype(str)), ":"),
                                   np.char.strip(np.asarray(mh.resseq).astype(str))),
                       np.char.add(":", np.char.strip(np.asarray(mh.resname).astype(str))))
    names = np.char.strip(np.asarray(mh.name).astype(str))
    per: dict = {}
    pairs = []
    for i, j, o in c["clashes"]:
        i, j = int(i), int(j)
        for k in {keys[i], keys[j]}:
            per[str(k)] = per.get(str(k), 0) + 1
        pairs.append((f"{keys[i]} {names[i]}", f"{keys[j]} {names[j]}", round(float(o), 3)))
    pairs.sort(key=lambda p: -p[2])
    is_h = _el(mh) == "H"
    rn = np.char.strip(np.asarray(m.resname).astype(str))
    from . import restraints as rs
    lib = rs.library()["monomers"]
    have_h = set(keys[is_h].tolist())
    rk = np.char.add(np.char.add(np.char.add(np.char.strip(np.asarray(m.chain).astype(str)), ":"),
                                 np.char.strip(np.asarray(m.resseq).astype(str))), np.char.add(":", rn))
    missing = sorted({str(k) for k, r in zip(rk, rn) if r not in WATER and r not in _PROBE_IONS and k not in have_h
                      and lib.get(r) is None})
    summ = dict(clashscore=round(c["clashscore"], 2), clashscore_clashes=int(len(c["clashes"])),
                clashscore_atoms=int(c["n_atoms"]), hydrogens_placed=int(is_h.sum()))
    if missing:
        summ["hydrogens_missing"] = missing[:50]
    log(f"[modelval] all-atom contacts: clashscore {c['clashscore']:.2f} ({len(c['clashes'])} clashes, "
        f"{int(is_h.sum())} hydrogens placed{f', none on {len(missing)} residues without a dictionary' if missing else ''}; "
        f"{time.perf_counter() - t0:.1f} s)")
    return dict(summary=summ, per_residue=per, pairs=pairs[:top], model=mh, contacts=c, source=np.asarray(src, int))


_PROBE_IONS = {k for k, v in _PROBE.items() if v[2] in ("M", "I")} | {"IOD", "FE2", "CU1"}


def _labels(m) -> np.ndarray:
    return np.char.add(np.char.add(np.char.add(np.char.add(np.char.strip(np.asarray(m.chain).astype(str)), ":"),
                                               np.char.strip(np.asarray(m.resseq).astype(str))),
                                   np.char.add(" ", np.char.strip(np.asarray(m.resname).astype(str)))),
                       np.char.add(" ", np.char.strip(np.asarray(m.name).astype(str))))


def editor_near(eng, centre_vox, radius_a: float = 10.0, ccd=None) -> dict:
    """The editor's all-atom view around the page's centre (modelzone.ZoneEngine): hydrogens of the residues within
    radius_a placed (the residues 6 A further give their surroundings), MolProbity's clashes and hydrogen bonds with an
    atom inside the radius. Returns h [[parent trace atom, x, y, z (voxels)]], clashes / hbonds [[xyz a, xyz b (voxels),
    overlap A, label a, label b]]."""
    from dataclasses import replace

    from .modelval import subset
    from .modelzone import current_x
    m = replace(eng.edited_model(), xyz=current_x(eng))      # (a running refinement's atoms where they are now)
    c = eng._from_vox(centre_vox)
    x = np.asarray(m.xyz, float)
    ri = _res_index(m)
    near_res = np.unique(ri[np.linalg.norm(x - c, axis=1) <= radius_a + 6.0])
    sel = np.flatnonzero(np.isin(ri, near_res))
    if not len(sel):
        return dict(h=[], clashes=[], hbonds=[], radius_a=radius_a)
    mh, src = add_hydrogens(pdb_precision(subset(m, sel)), ccd=ccd, index=True)
    mh = pdb_precision(mh)
    t = atom_types(mh)
    ct = contacts(mh, types=t, hbonds=True)
    xh = np.asarray(mh.xyz, float)
    inside = np.linalg.norm(xh - c, axis=1) <= radius_a
    lab = _labels(mh)
    hs = np.flatnonzero(t["is_h"] & inside)
    vox = np.asarray(eng._vox(xh)).reshape(-1, 3)
    out = dict(h=[[int(sel[src[k]])] + vox[k].tolist() for k in hs], radius_a=radius_a)
    for key, rows in (("clashes", ct["clashes"]), ("hbonds", ct["hbonds"])):
        out[key] = [[vox[int(i)].tolist(), vox[int(j)].tolist(), round(float(o), 2), str(lab[int(i)]), str(lab[int(j)])]
                    for i, j, o in rows if inside[int(i)] or inside[int(j)]]
    return out


def editor_clashscore(eng, ccd=None, top: int = 60) -> dict:
    """The whole edited model's all-atom clashscore and its worst clashes (labels, overlap, midpoint in voxels)."""
    m = eng.edited_model()
    r = for_report(m, ccd=ccd, log=lambda *_: None, top=10 ** 9)
    mh, c = r["model"], r["contacts"]
    lab = _labels(mh)
    xh = np.asarray(mh.xyz, float)
    rows = sorted(c["clashes"].tolist(), key=lambda q: -q[2])[:top]
    worst = [dict(a=str(lab[int(i)]), b=str(lab[int(j)]), overlap=round(float(o), 2),
                  at=eng._vox((xh[int(i)] + xh[int(j)]) / 2)) for i, j, o in rows]
    return dict(r["summary"], worst=worst)


def write_with_hydrogens(m, path: str, ccd=None, rotor_clearance: float = ROTOR_CLEARANCE):
    """m with hydrogens (add_hydrogens) written as mmCIF (or PDB for a .pdb path). Unlike the clashscore's placement,
    OH / SH / NH3+ hydrogens keep rotor_clearance from heavy atoms (ROTOR_CLEARANCE), and every ligand with a CCD entry
    gets its hydrogens."""
    from . import modelval as mv
    mh = add_hydrogens(m, ccd=ccd, rotor_clearance=rotor_clearance, all_ligands=True, his_both=True)
    mh.ss, mh.links = getattr(m, "ss", None), getattr(m, "links", None)
    (mv.write_pdb if path.lower().endswith(".pdb") else mv.write_cif)(path, mh)
    return mh
