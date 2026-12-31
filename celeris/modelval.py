# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Map-vs-model validation: an atomic model (.pdb / .cif) against a map and its half maps (map-model FSC, measured
against phenix.mtriage; Q-scores), and the ModelValidate job.

    m = read_model("model.cif")                          # xyz (A), element, B, residue labels (first model only)
    v = model_map(m, n, apix)                            # electron scattering density on the map's grid
    r = validate(map_, m, apix, half1=h1, half2=h2)      # FSC map / half maps vs model, Q-scores per atom / residue

Model map: every atom as the sum of five Gaussians of its electron scattering factor (International Tables Vol. C
Table 4.3.2.2, Peng et al. 1996: f(s) = sum a_i exp(-b_i s^2), s = sin(theta)/lambda), times its Debye-Waller factor
exp(-B s^2) (B / 4 in the s = 1/d convention below), plus a small uniform blur (b_add) so the narrowest Gaussians are
sampled on the grid; in real space each term is a_i (4 pi / (b_i + B'))^(3/2) exp(-4 pi^2 r^2 / (b_i + B')),
B' = B + b_add. A uniform blur multiplies every shell of the spectrum by one factor and does not change an FSC.
Coordinates: x (A) along the map's last array axis, voxel (x - origin) / apix, origin from the MRC header (0 for maps
Celeris writes; RELION's too).

FSC: map vs model unmasked and in a soft mask around the atoms (mask_radius_a, the mtriage "model mask"), crossings at
0.5 (the usual map-vs-model threshold) and 0.143. With half maps: FSC_work (the half the model was refined against
alone, `work_half`) and FSC_free (the other half); a model overfitted to the work half correlates with its noise and
FSC_work stays above FSC_free past the resolution. Without work_half (a model refined against the full map, or not
known) the test is not made (`work_free_test` "not tested": such a model fits both halves' noise alike) and the half
maps are compared with the model as half1 / half2. Expected map-vs-model FSC from the half maps: sqrt(2 FSC_half /
(1 + FSC_half)) (the full map vs a perfect model; FSC_half the half maps' corrected FSC in the model mask).

Q-score (Pintilie et al. 2020): per atom, the map sampled on spheres of radius 0 .. 2 A about it (points closer to
another atom within 0.9 r left out, as MapQ), its correlation (about the mean) with a Gaussian of sigma 0.4 A (the
wwPDB's setting) at the same radii; per residue the mean of its atoms. Expected for a correct model (expected_q):
~0.52 at 3 A, ~0.31 at 4.5 A; a misplaced residue scores low. Against the wwPDB validation reports' MapQ Q-scores (deposited model in its EMDB
map): mean 0.709 vs 0.700 (6CVM / EMD-7770, 1.9 A), 0.796 vs 0.792 (6SAE / EMD-10129), 0.493 vs 0.484 (6KFH / EMD-9973,
3.6 A); per-residue Pearson r 0.985 / 0.997 / 0.975 (scripts/modelval_vs_wwpdb.py; sigma 0.6 read
0.10-0.12 higher).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
import csv
import json
import math
import os
import re
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import netssl
from . import gpu, splat
from .jobspec import params_of, settings_of, warn_mark
from .maputil import resolution_from_fsc, write_mrc
from .project import Job, Project, logged
from . import pathmap

# International Tables for Crystallography Vol. C, Table 4.3.2.2 (Peng, Ren, Dudarev & Whelan 1996): electron
# scattering factors, f(s) = sum_i a_i exp(-b_i s^2) (A; s = sin(theta) / lambda, 1/A)
SCATTERING = {
    "H": ((0.0349, 0.1201, 0.197, 0.0573, 0.1195), (0.5347, 3.5867, 12.3471, 18.9525, 38.6269)),
    "C": ((0.0893, 0.2563, 0.757, 1.0487, 0.3575), (0.2465, 1.71, 6.4094, 18.6113, 50.2523)),
    "N": ((0.1022, 0.3219, 0.7982, 0.8197, 0.1715), (0.2451, 1.7481, 6.1925, 17.3894, 48.1431)),
    "O": ((0.0974, 0.2921, 0.691, 0.699, 0.2039), (0.2067, 1.3815, 4.6943, 12.7105, 32.4726)),
    "S": ((0.2497, 0.5628, 1.3899, 2.1865, 0.7715), (0.2681, 1.6711, 7.0267, 19.5377, 50.3888)),
    "P": ((0.2548, 0.6106, 1.4541, 2.3204, 0.8477), (0.2908, 1.874, 8.5176, 24.3434, 63.2996)),
    "F": ((0.1083, 0.3175, 0.6487, 0.5846, 0.1421), (0.2057, 1.3439, 4.2788, 11.3932, 28.7881)),
    "NA": ((0.2142, 0.6853, 0.7692, 1.6589, 1.4482), (0.3334, 2.3446, 10.083, 48.3037, 138.27)),
    "MG": ((0.2314, 0.6866, 0.9677, 2.1882, 1.1339), (0.3278, 2.272, 10.9241, 39.2898, 101.9748)),
    "CL": ((0.2443, 0.5397, 1.3919, 2.0197, 0.6621), (0.2468, 1.5242, 6.1537, 16.6687, 42.3086)),
    "K": ((0.4115, 1.4031, 2.2784, 2.6742, 2.2162), (0.3703, 3.3874, 13.1029, 68.9592, 194.4329)),
    "CA": ((0.4054, 1.388, 2.1602, 3.7532, 2.2063), (0.3499, 3.0991, 11.9608, 53.9353, 142.3892)),
    "MN": ((0.3796, 1.2094, 1.7815, 2.542, 1.5937), (0.2699, 2.0455, 7.4726, 31.0604, 91.5622)),
    "FE": ((0.3946, 1.2725, 1.7031, 2.314, 1.4795), (0.2717, 2.0443, 7.6007, 29.9714, 86.2265)),
    "CO": ((0.4118, 1.3161, 1.6493, 2.193, 1.283), (0.2742, 2.0372, 7.7205, 29.968, 84.9383)),
    "NI": ((0.386, 1.1765, 1.5451, 2.073, 1.3814), (0.2478, 1.766, 6.3107, 25.2204, 74.3146)),
    "CU": ((0.4314, 1.3208, 1.5236, 1.4671, 0.8562), (0.2694, 1.9223, 7.3474, 28.9892, 90.6246)),
    "ZN": ((0.4288, 1.2646, 1.4472, 1.8294, 1.0934), (0.2593, 1.7998, 6.75, 25.586, 73.5284)),
    "SE": ((0.4477, 1.1678, 1.5843, 2.8087, 1.1956), (0.2405, 1.5442, 6.3231, 19.461, 52.0233)),
    "BR": ((0.4798, 1.1948, 1.8695, 2.6953, 0.8203), (0.2504, 1.5963, 6.9653, 19.8492, 50.3233)),
    "CD": ((0.6364, 1.4247, 2.7802, 2.5973, 1.7886), (0.2407, 1.6823, 5.6588, 20.7219, 69.1109)),
    "I": ((0.7047, 1.9484, 2.594, 4.1526, 1.5057), (0.2455, 1.8638, 6.7639, 21.8007, 56.4395)),
    "HG": ((1.0033, 1.9469, 3.4396, 3.1548, 1.418), (0.2413, 1.5298, 5.8009, 19.452, 60.5753)),
}


def _dev():
    return gpu.default() if gpu.available() else torch.device("cpu")


# --------------------------------------------------------------------------------------------- reading models
@dataclass
class Model:
    xyz: np.ndarray                 # (n, 3) A
    element: np.ndarray             # (n,) upper case
    b: np.ndarray                   # (n,) isotropic B (A^2)
    occ: np.ndarray                 # (n,)
    name: np.ndarray                # atom names
    resname: np.ndarray
    chain: np.ndarray
    resseq: np.ndarray              # residue numbers (str: insertion codes kept)
    het: np.ndarray                 # bool: HETATM
    altloc: np.ndarray | None = None  # alternate-conformer identifiers, preserved on import/export
    # disulfides as residue-key pairs [("A:22", "A:96"), ...] (disulfide.py): the file's records (mmCIF _struct_conn
    # disulf, PDB SSBOND) as read, or the bonded pairs a refinement / the editor writes; not per atom (subset keeps it)
    ss: list | None = None
    # bonds the user made between any two atoms (the editor's Bond: an isopeptide, a covalent group, a metal site):
    # [[atom key "chain:number:atom", atom key, "covale" / "metalc", target A]]; written as _struct_conn / LINK rows with
    # ids "celeris_link<n>" and read back from those only (a deposited file's links are left to the distance rules)
    links: list | None = None

    def __post_init__(self):
        if self.altloc is None:
            self.altloc = np.full(len(self.xyz), "", dtype="U1")

    def __len__(self):
        return len(self.xyz)

    def alternate_ids(self):
        """Keep legacy callers that resize the original atom arrays compatible.

        Blank metadata can be extended safely; real alternate identifiers must
        never be discarded when a caller forgets to carry them through an edit.
        """
        if len(self.altloc) != len(self):
            if np.any(self.altloc != ""):
                raise ValueError("alternate-conformer metadata must follow atom-count changes")
            self.altloc = np.full(len(self), "", dtype="U1")
        return self.altloc

    def residues(self) -> np.ndarray:
        """Residue id per atom (chain:number:name)."""
        return np.char.add(np.char.add(np.char.add(self.chain.astype(str), ":"), self.resseq.astype(str)),
                           np.char.add(":", self.resname.astype(str)))


# single-atom ion residues whose element is the residue name (HETATM " CA   CA": calcium, not a C-alpha)
ION_RESIDUES = frozenset({"CA", "MG", "ZN", "FE", "FE2", "NA", "CL", "K", "MN", "CU", "CU1", "NI", "CO", "CD", "BR",
                          "IOD", "LI", "SR", "BA", "CS", "RB", "HG", "PT", "AU", "AG", "PB", "AL", "GA", "YB"})
_ION_ELEMENT = {"FE2": "FE", "CU1": "CU", "IOD": "I"}
# two-letter elements read from atom-name columns 13-14 of a residue that is not protein / nucleic acid (hydrogen
# names such as "HG1 " also start in column 13, so H* pairs are not read as elements)
_TWO_LETTER = frozenset({"FE", "ZN", "MG", "MN", "CA", "CL", "BR", "NA", "CU", "NI", "CO", "CD", "SE", "LI", "SR", "BA",
                         "CS", "RB", "PT", "AU", "AG", "PB", "AL", "GA", "YB", "AS", "SI"})


def _polymer(resname: str) -> bool:
    from .modelgeom import AA, AA_EXTRA, NUCLEIC
    r = resname.strip().upper()
    return r in AA or r in AA_EXTRA or r in NUCLEIC


def _element(el: str, name: str, resname: str = "", raw_name: str | None = None) -> str:
    """An atom's element: the element column when it has one, else the PDB convention - a single-atom ion residue's
    element is its name (CA, MG, ZN, ...); otherwise the element is right-justified in atom-name columns 13-14 (raw_name =
    columns 13-16 as written): a letter in column 13 starts a two-letter element (FE, CL ...) outside protein / nucleic
    residues, a blank or digit there puts a one-letter element in column 14. Protein / nucleic names: first letter."""
    e = (el or "").strip().upper()
    if e and e[0].isalpha():
        return "".join(c for c in e if c.isalpha())
    n = name.strip().upper()
    r = (resname or "").strip().upper()
    if r in ION_RESIDUES and n.rstrip("0123456789+-") == r.rstrip("0123456789"):
        return _ION_ELEMENT.get(r, r)
    if raw_name is not None and len(raw_name) >= 2 and r and not _polymer(r):
        c13, c14 = raw_name[0].upper(), raw_name[1].upper()
        if c13.isalpha() and c14.isalpha() and c13 + c14 in _TWO_LETTER:
            return c13 + c14
    n = n.lstrip("0123456789")                         # protein / nucleic, or one-letter: first letter of the name
    return n[:1] or "C"


def _elements(els, names, comps) -> list:
    """_element of each atom (columns of equal length), once per distinct (element, name, residue)."""
    seen = {}
    out = []
    add = out.append
    for k in zip(els, names, comps):
        e = seen.get(k)
        if e is None:
            e = seen[k] = _element(*k)
        add(e)
    return out


def _model(rows: list) -> Model:
    if not rows:
        raise ValueError("no atoms in the model")
    cols = list(zip(*rows))
    return Model(xyz=np.asarray(cols[0], np.float64), element=np.asarray(cols[1]), b=np.asarray(cols[2], np.float32),
                 occ=np.asarray(cols[3], np.float32), name=np.asarray(cols[4]), resname=np.asarray(cols[5]),
                 chain=np.asarray(cols[6]), resseq=np.asarray(cols[7]), het=np.asarray(cols[8], bool),
                 altloc=np.asarray(cols[9]) if len(cols) > 9 else None)


def read_pdb(path: str, _others: dict | None = None) -> Model:
    """A PDB file's first model (_others: a dict that gets the first model's number ("first") and each later MODEL's
    atoms as (number, keys, xyz) in "models" - read_model_states)."""
    rows, ss = [], []
    later, num, first_num, n_models = None, "", None, 0
    seg = False                                         # write_pdb's chain-id remark: the segment id is the chain id
    names = {}                                          # write_pdb's long chain ids: (columns 21-22, segment id) -> id
    by_seg, by_rec = {}, {}                             # ... by the segment id alone, by the id of SSBOND / LINK records
    letters = {}                                        # (its files) column 22 -> the chain ids written under it

    def chain_of(ln):
        c = ln[20:22].strip()
        if seg or names:
            s_ = ln[72:76].strip() if len(ln) > 72 else ""
            full = names.get((c, s_)) or (by_seg.get(s_) if s_ else None) or (s_ or c if seg else c)
            letters.setdefault(c, set()).add(full)
            return full
        return c
    with open(path, encoding="utf-8") as f:
        for ln in f:
            rec = ln[:6]
            if rec == "REMARK" and ln.startswith(PDB_SEGID_REMARK):
                seg = True
                continue
            if rec == "REMARK" and ln.startswith(PDB_CHAIN_ID_REMARK):
                k0 = len(PDB_CHAIN_ID_REMARK)
                full = ln[k0 + 8:].strip()
                if full and ln[k0 + 2:k0 + 3] == " " and ln[k0 + 7:k0 + 8] == " ":
                    rc, sg = ln[k0:k0 + 2].strip(), ln[k0 + 3:k0 + 7].strip()
                    names[(rc, sg)] = by_rec[rc] = full
                    if sg:
                        by_seg[sg] = full
                continue
            if rec.startswith("MODEL"):
                n_models += 1                           # (MODEL without a number: its place in the file)
                if first_num is None and rows:          # (atoms before the first MODEL record: they were model 1)
                    first_num, n_models = "1", 2
                num = ln[6:].strip() or str(n_models)
                if first_num is None:
                    first_num = num
                continue
            if rec.startswith("ENDMDL"):
                if _others is None:
                    n_models += sum(1 for l2 in f if l2.startswith("MODEL"))   # (the others: counted, not read)
                    break                               # the first model only
                if later is not None and later[1]:
                    _others.setdefault("models", []).append((later[0], later[1], np.asarray(later[2], np.float64)))
                later = None
                continue
            if later is None and first_num is not None and num != first_num and _others is not None and \
                    (rec.startswith("ATOM") or rec.startswith("HETATM")):
                later = (num, [], [])
            if later is not None:
                if not (rec.startswith("ATOM") or rec.startswith("HETATM")):
                    continue
                try:
                    later[2].append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
                except ValueError:
                    continue
                later[1].append(f"{chain_of(ln)}|{_pdb_resseq(ln)}|{ln[12:16].strip()}|{ln[16:17].strip()}")
                continue
            if rec == "SSBOND":                         # chain 16 (15-16: a two-character id, as write_pdb's ATOM
                # records), number 18-21, insertion 22; the partner's at 30 (29-30), 32-35, 36
                ss.append((f"{ln[14:16].strip()}:{_pdb_num(ln[17:21])}{ln[21:22].strip()}",
                           f"{ln[28:30].strip()}:{_pdb_num(ln[31:35])}{ln[35:36].strip()}"))
                continue
            if not (rec.startswith("ATOM") or rec.startswith("HETATM")):
                continue
            alt = ln[16:17]
            name = ln[12:16].strip()
            try:
                x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
            except ValueError:
                continue
            occ = float(ln[54:60]) if ln[54:60].strip() else 1.0
            b = float(ln[60:66]) if ln[60:66].strip() else 30.0
            el = _element(ln[76:78] if len(ln) > 76 else "", name, ln[17:20], ln[12:16])
            # chain: columns 21-22 (older write_pdb files put two-character ids of models with > 62 chains there, as
            # ChimeraX does; column 21 is blank in a one-character file), or the segment id in write_pdb's files
            rows.append(((x, y, z), el, b, occ, name, ln[17:20].strip(), chain_of(ln),
                         _pdb_resseq(ln), rec.startswith("HETATM"), alt.strip()))
    if later is not None and later[1] and _others is not None:   # (a last model without ENDMDL)
        _others.setdefault("models", []).append((later[0], later[1], np.asarray(later[2], np.float64)))
    m = _model(rows)
    if seg or names:                                    # SSBOND chains: a column-22 id that stands for one chain is
        one = {c: next(iter(v)) for c, v in letters.items() if len(v) == 1}     # that chain; else the id as written
        ch_ = lambda c: by_rec.get(c) or one.get(c, c)                                  # noqa: E731
        fix = lambda k: f"{ch_(k.split(':', 1)[0])}:{k.split(':', 1)[1]}"              # noqa: E731
        ss = [(fix(a), fix(b)) for a, b in ss]
    m.ss = _ss_pairs(ss)
    m.n_models = max(1, n_models)
    if _others is not None:
        _others["first"] = first_num or "1"
    return m


_HY36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def hy36_encode(value: int, width: int = 4) -> str:
    """An integer in `width` columns as hybrid-36 (cctbx's convention, read by Phenix, ChimeraX, Coot and gemmi): plain
    decimal while it fits, then base 36 starting with an upper-case letter (width 4: 10000 = A000 ... 1,223,055 = ZZZZ),
    then lower case. A PDB file's residue numbers past 9999 and atom serials past 99999."""
    v = int(value)
    if -(10 ** (width - 1)) < v < 10 ** width:
        return f"{v:>{width}d}"
    if v < 0:
        raise ValueError(f"{v} does not fit {width} columns of a PDB file")
    v -= 10 ** width
    for digits in (_HY36, _HY36.lower()):
        if v < 26 * 36 ** (width - 1):
            v += 10 * 36 ** (width - 1)
            out = ""
            for _ in range(width):
                v, r = divmod(v, 36)
                out = digits[r] + out
            return out
        v -= 26 * 36 ** (width - 1)
    raise ValueError(f"{value} does not fit {width} columns of a PDB file")


def hy36_decode(field: str) -> int:
    """hy36_encode's inverse (a plain decimal field too)."""
    f = field.strip()
    w = len(field)
    if not f or not f[0].isalpha():
        return int(f)
    v = int(f, 36) - 10 * 36 ** (w - 1) + 10 ** w
    return v if f[0].isupper() else v + 26 * 36 ** (w - 1)


def _pdb_num(field: str) -> str:
    """A PDB residue-number field as the model keeps it (a string): hybrid-36 numbers (write_pdb's, Phenix's past
    9999) decoded, anything else as written."""
    f = field.strip()
    if len(field) == 4 and len(f) == 4 and f[0].isalpha() and f.isalnum():
        try:
            return str(hy36_decode(field))
        except ValueError:
            return f
    return f


def _pdb_resseq(ln: str) -> str:
    """Residue number + insertion code of an ATOM / HETATM line (columns 23-26, 27)."""
    return _pdb_num(ln[22:26]) + ln[26:27].strip()


def _ss_pairs(pairs) -> list:
    from .disulfide import pairs_of
    return pairs_of(pairs)


def link_key(m, i: int) -> str:
    """An atom's key for Model.links: chain:number(+insertion):atom name."""
    return f"{str(m.chain[i]).strip()}:{str(m.resseq[i]).strip()}:{str(m.name[i]).strip()}"


def _links_written(m) -> list:
    """The model's user links (m.links) whose two atoms it has: [(i, j, kind, d)] with the distance now."""
    L = getattr(m, "links", None) or []
    if not L:
        return []
    idx = {link_key(m, i): i for i in range(len(m))}
    out = []
    for lk in L:
        i, j = idx.get(str(lk[0])), idx.get(str(lk[1]))
        if i is not None and j is not None:
            out.append((i, j, str(lk[2]) if len(lk) > 2 else "covale", float(np.linalg.norm(np.asarray(m.xyz[i], float) - np.asarray(m.xyz[j], float)))))
    return out


def struct_conn_links(path: str) -> list:
    """The user links Celeris wrote (_struct_conn ids celeris_link<n>, covale / metalc) as Model.links rows."""
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    if "celeris_link" not in text:
        return []
    lines = text.split("\n")
    out = []
    for r in cif_category(lines, "struct_conn"):
        if not str(r.get("id", "")).startswith("celeris_link"):
            continue
        k = []
        val = lambda v: "" if v in (None, "?", ".") else str(v).strip()       # noqa: E731 - (CIF's missing values)
        for q in ("1", "2"):
            ch = val(r.get(f"ptnr{q}_auth_asym_id")) or val(r.get(f"ptnr{q}_label_asym_id"))
            num = val(r.get(f"ptnr{q}_auth_seq_id")) or val(r.get(f"ptnr{q}_label_seq_id"))
            k.append(f"{ch}:{num}{val(r.get(f'pdbx_ptnr{q}_PDB_ins_code'))}:{val(r.get(f'ptnr{q}_label_atom_id'))}")
        kind = str(r.get("conn_type_id") or "covale").lower()
        try:                                       # a metal site's target: its distance (it was made at it); a covalent
            d0 = float(r.get("pdbx_dist_value")) if kind == "metalc" else None    # bond's: the radii's sum again
        except (TypeError, ValueError):
            d0 = None
        out.append([k[0], k[1], kind, d0])
    return out


def struct_conn_disulfides(path: str) -> list:
    """The mmCIF file's _struct_conn rows of conn_type_id disulf as residue-key pairs (auth chain and number + insertion
    code; label ids where auth ones are absent). Symmetry-related partners (ptnr2_symmetry other than 1_555) left out."""
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    if "_struct_conn." not in text:
        return []
    lines = text.split("\n")
    if not any(ln.startswith("_struct_conn.") for ln in lines):
        return []
    miss = ("?", ".", "")

    def get(r, *ks):
        for k in ks:
            v = r.get(k)
            if v not in miss and v is not None:
                return v
        return ""
    for r in cif_category(lines, "struct_conn"):
        if str(r.get("conn_type_id", "")).lower() != "disulf":
            continue
        if get(r, "ptnr2_symmetry") not in ("", "1_555") or get(r, "ptnr1_symmetry") not in ("", "1_555"):
            continue
        keys = []
        for k in ("1", "2"):
            ch = get(r, f"ptnr{k}_auth_asym_id", f"ptnr{k}_label_asym_id")
            num = get(r, f"ptnr{k}_auth_seq_id", f"ptnr{k}_label_seq_id")
            ins = get(r, f"pdbx_ptnr{k}_PDB_ins_code")
            keys.append(f"{ch}:{num}{ins}")
        out.append(tuple(keys))
    return _ss_pairs(out)


# a CIF token on a line: '...' or "..." closed by a quote followed by white space or the line's end (so O5' or
# "it's" stay whole), else a run of non-blank characters
_CIF_TOKEN = re.compile(r"""'(.*?)'(?=\s|$)|"(.*?)"(?=\s|$)|(\S+)""")


def _cif_token_lines(f, back=None):
    """The tokens of an mmCIF file line by line: (the line stripped, its tokens) - quotes and ;-delimited text fields
    kept as one token (a text field: one line of its one token). back: lines handed back by a reader that took them
    from the same iterator (read_cif's plain values), read first."""
    text = None
    it = iter(f)
    while True:
        if back:
            ln = back.pop()
        else:
            ln = next(it, None)
            if ln is None:
                break
        if text is not None:
            if ln.startswith(";"):
                t = "\n".join(text)
                yield t, [t]
                text = None
            else:
                text.append(ln.rstrip("\n"))
            continue
        if ln.startswith(";"):
            text = [ln[1:].rstrip("\n")]
            continue
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if "'" not in s and '"' not in s:                # most lines: no quotes (shlex was 6 of 10 s on 6YWE)
            yield s, s.split()
            continue
        # quoted names without spaces (a nucleotide's "O5'"): the split words with their quotes taken off; a quote
        # that does not close its word (a value with spaces, 'a b') goes the slow way
        ws = s.split()
        if all(w[0] not in "'\"" or (len(w) > 1 and w[-1] == w[0]) for w in ws):
            yield s, [w[1:-1] if w[0] in "'\"" else w for w in ws]
            continue
        yield s, [q1 or q2 or w for q1, q2, w in _CIF_TOKEN.findall(s)]


def _cif_tokens(f):
    """The tokens of an mmCIF file (quotes and ;-delimited text fields kept as one token)."""
    for _, toks in _cif_token_lines(f):
        yield from toks


READ_CIF_GEMMI_BYTES = 16 << 20     # a larger mmCIF file's atom_site loop is read by gemmi's parser (C++; 3J3Q,
                                    # 2.44 M atoms: the Python tokenizer below took 25-30 s of the Studio's open), the
                                    # same columns; smaller files, a gemmi failure or a value the two would read
                                    # differently (_GemmiDiffers): the tokenizer


def read_cif(path: str, _others: dict | None = None, engine: str | None = None) -> Model:
    """The _atom_site loop of an mmCIF file (first model; all alternate locations kept). _others: a dict that gets the
    first model's number ("first") and the later models' atoms (pdbx_PDB_model_num) as (number, keys, xyz) in
    "models" (read_model_states). engine: "text" (the tokenizer), "gemmi", or None (gemmi from READ_CIF_GEMMI_BYTES)."""
    import gc
    on = gc.isenabled()
    gc.disable()                                    # (tens of millions of strings in lists: no cycles to find, and
    try:                                            # the collector's passes over them were seconds of a capsid's read)
        return _read_cif(path, _others, engine)
    finally:
        if on:
            gc.enable()


class _GemmiDiffers(ValueError):
    """A value gemmi and the tokenizer would read differently (a text field, a carriage return, a quoted tag or
    keyword): the tokenizer reads the file."""


def _cif_columns_gemmi(path: str):
    """gemmi's parse of the file: (column names, column(i) -> its values as the tokenizer gives them, rows), or None
    (no atom_site loop - pairs of tag and value are the tokenizer's, which skips them). column raises _GemmiDiffers
    where the two would differ."""
    import gemmi
    doc = gemmi.cif.read(path)
    tab = None
    for blk in doc:
        t = blk.find_mmcif_category("_atom_site.")
        if t.width() and len(t):
            tab = t
            break
    if tab is None or tab.loop is None:
        return None
    cols = [tg[len("_atom_site."):].lower() for tg in tab.tags]
    flat, nc, nr = tab.loop.values, tab.loop.width(), len(tab)     # (the loop's values in one list; the document
    del doc, tab, t                                                 # is let go here)
    q = ("'", '"')

    def column(i):                                  # (quotes off, as the tokenizer's)
        v = flat[i::nc]
        j = "\x00".join(v)                          # (most columns hold no quote: one search in C)
        if ";" in j or "\r" in j:
            raise _GemmiDiffers(path)
        if "'" not in j and '"' not in j:
            return v
        out = [x[1:-1] if x[:1] in q else x for x in v]
        if any(x[:1] in q and (x[1:2] == "_" or x[1:6] in ("loop_", "data_")) for x in v):
            raise _GemmiDiffers(path)               # (a quoted tag or keyword ended the tokenizer's loop)
        return out
    return cols, column, nr


def _read_cif(path: str, _others: dict | None = None, engine: str | None = None) -> Model:
    if engine == "gemmi" or (engine is None and os.path.getsize(path) >= READ_CIF_GEMMI_BYTES):
        tmp = None if _others is None else {}
        try:
            got = _cif_columns_gemmi(path)
            if got is None:
                raise ValueError(f"{path}: no _atom_site loop for gemmi's engine")
            m = _cif_model(path, *got, tmp)
        except Exception:
            if engine == "gemmi":
                raise
        else:
            if _others is not None:
                _others.update(tmp)
            return m
    return _cif_model(path, *_cif_columns_text(path), _others)


def _cif_columns_text(path: str):
    """The tokenizer's atom_site loop: (column names, column(i), rows)."""
    cols, vals, in_atoms = [], [], False
    header = False                                    # a loop's column names: a VALUE may read '_atom_site.Cartn_x' too
    add, more = vals.append, vals.extend
    stop = False
    with open(path, encoding="utf-8") as fh:
        it, back = iter(fh), []
        for s, line in _cif_token_lines(it, back):
            # the atom_site values: a whole line at once when none of its tokens can end the loop (each of those
            # starts with _, or is loop_ / data_: a line without '_' has none) - a token at a time took 2 of a
            # capsid's 3 minutes to open; then the next plain lines (no _, quote, comment or text field) split
            # straight from the file, the first other one handed back
            if in_atoms and not header and vals and "_" not in s:
                more(line)
                for ln in it:
                    if "_" in ln or "'" in ln or '"' in ln or "#" in ln or ln[:1] == ";":
                        back.append(ln)
                        break
                    more(ln.split())
                continue
            for t in line:
                if in_atoms and not header and vals:  # the atom_site values: one test per token
                    c = t[:1]
                    if c == "_" or (c == "l" and t == "loop_") or (c == "d" and t[:5] == "data_"):
                        stop = True
                        break
                    add(t)
                    continue
                if t == "loop_":
                    if in_atoms and vals:
                        stop = True
                        break
                    cols, in_atoms, header = [], False, True
                    continue
                header = header and t.startswith("_")
                if header and t[:11].lower() == "_atom_site.":     # CIF names are case-insensitive (Coot / gemmi: cartn_x)
                    cols.append(t[len("_atom_site."):].lower())
                    in_atoms = True
                    continue
                header = False
                if in_atoms:
                    if t.startswith("_") or t.startswith("data_"):
                        stop = True
                        break
                    add(t)
            if stop:
                break
    if not cols:
        raise ValueError(f"{path}: no _atom_site loop")
    nc = len(cols)
    nr = len(vals) // nc
    return cols, (lambda i: vals[i::nc][:nr]), nr


def _cif_model(path: str, cols: list, column, nr: int, _others: dict | None) -> Model:
    """The Model of an atom_site loop's columns (read_cif): the first model's atoms."""
    ci = {c: i for i, c in enumerate(cols)}
    miss = ("?", ".")
    memo = {}

    def values(i):
        if i not in memo:
            memo[i] = column(i)
        return memo[i]

    def g(*names, default=""):                        # per row: the first of these columns with a value
        ls = [values(ci[n.lower()]) for n in names if n.lower() in ci]
        if not ls:
            return [default] * nr
        if "?" not in ls[0] and "." not in ls[0]:     # (the first column has every value: it, as it is)
            return ls[0]
        out = [default if v in miss else v for v in ls[-1]]
        for col in ls[-2::-1]:
            out = [o if v in miss else v for v, o in zip(col, out)]
        return out
    mdl = g("pdbx_PDB_model_num", default="1")
    keep = np.flatnonzero(np.asarray(mdl) == mdl[0]) if nr else np.zeros(0, int)
    if not len(keep):
        raise ValueError("no atoms in the model")
    pick = (lambda xs: [xs[i] for i in keep]) if len(keep) < nr else (lambda xs: xs)
    f64 = lambda xs: np.asarray(pick(xs), np.float64)  # noqa: E731
    if _others is not None:
        _others["first"] = mdl[0] if nr else "1"
        if len(keep) < nr:                            # (the other models: their atoms by chain | number | name | alt)
            allm = np.asarray(mdl)
            X = np.stack([np.asarray(g(c), np.float64) for c in ("Cartn_x", "Cartn_y", "Cartn_z")], 1)
            ins_all = g("pdbx_PDB_ins_code")
            keys = np.asarray([f"{c}|{n}{i}|{a}|{al}" for c, n, i, a, al in zip(
                g("auth_asym_id", "label_asym_id"), g("auth_seq_id", "label_seq_id"), ins_all,
                g("auth_atom_id", "label_atom_id"), g("label_alt_id"))])
            order = list(dict.fromkeys(mdl))
            for num in order[1:]:
                w = np.flatnonzero(allm == num)
                _others.setdefault("models", []).append((num, keys[w].tolist(), X[w]))
    names = pick(g("auth_atom_id", "label_atom_id"))
    ins = pick(g("pdbx_PDB_ins_code"))
    comps = pick(g("auth_comp_id", "label_comp_id"))
    m = Model(xyz=np.stack([f64(g("Cartn_x")), f64(g("Cartn_y")), f64(g("Cartn_z"))], 1),
                 element=np.asarray(_elements(pick(g("type_symbol")), names, comps)),
                 b=f64(g("B_iso_or_equiv", default="30")).astype(np.float32),
                 occ=f64(g("occupancy", default="1")).astype(np.float32), name=np.asarray(names),
                 resname=np.asarray(comps),
                 chain=np.asarray(pick(g("auth_asym_id", "label_asym_id"))),
                 resseq=np.asarray([a + b for a, b in zip(pick(g("auth_seq_id", "label_seq_id")), ins)]),
                 het=np.asarray(pick(g("group_PDB"))) == "HETATM", altloc=np.asarray(pick(g("label_alt_id"))))
    m.n_models = len(set(mdl)) if len(keep) < nr else 1
    return m


def models_note(m, name: str = "the file") -> str | None:
    """What to tell the user when a model came from a file of several models (read_model keeps the first), else None."""
    k = int(getattr(m, "n_models", 1) or 1)
    return f"{name} holds {k} models: the first is used, the other {k - 1} are not read" if k > 1 else None


MODEL_GZ_MAX = 1 << 30      # bytes a gzipped model file may inflate to (read_model, read_model_states, entity_names);
                            # more is refused (a small upload must not fill the reader's memory or disk). The model
                            # upload takes 500 MB as it is; deposited mmCIF files of the largest PDB entries are under
                            # 1 GB


def _gunzipped(path: str) -> str:
    """A gzipped model file inflated into a temporary file of its inner name (the caller removes it), streamed and
    refused (ValueError) past MODEL_GZ_MAX bytes."""
    import gzip
    import tempfile
    fd, out = tempfile.mkstemp(suffix=os.path.basename(path.lower()[:-3]))
    n = 0
    try:
        with os.fdopen(fd, "wb") as fo, gzip.open(path, "rb") as fi:
            while True:
                b = fi.read(1 << 20)
                if not b:
                    break
                n += len(b)
                if n > MODEL_GZ_MAX:
                    raise ValueError(f"{os.path.basename(path)}: inflates to more than {MODEL_GZ_MAX / 1e9:.2g} GB: "
                                     "not read as a model file")
                fo.write(b)
    except BaseException:
        os.remove(out)
        raise
    return out


def read_model(path: str) -> Model:
    """.pdb / .ent or .cif / .mmcif (gzip-compressed too, up to MODEL_GZ_MAX inflated); disulfide records in `ss`."""
    path = pathmap.native(path)  # (recorded on WSL or Windows: pathmap)
    p = path.lower()
    if p.endswith(".gz"):
        tmp = _gunzipped(path)
        try:
            return read_model(tmp)
        finally:
            os.remove(tmp)
    if p.endswith((".cif", ".mmcif")):
        m = read_cif(path)
        m.ss = struct_conn_disulfides(path)
        m.links = struct_conn_links(path) or None
        return m
    return read_pdb(path)


MAX_STATE_COORDS = 60_000_000          # states x atoms kept of a multi-model file (720 MB as float32 x 3: refused past it)


@dataclass
class States:
    """The models of a multi-model file (an NMR ensemble, several conformations: MODEL / ENDMDL, mmCIF
    pdbx_PDB_model_num) on the first model's atoms: xyz (S, n, 3) float32, state 1 = the first model; ids: each model's
    number as written; missing: atoms of the first model absent from a later one (kept at the first model's place),
    extra: atoms of later models with no atom of the first (left out)."""
    xyz: np.ndarray
    ids: list
    missing: int = 0
    extra: int = 0

    def __len__(self):
        return len(self.xyz)


def atom_keys(m: Model) -> list:
    """chain | number | name | alternate location per atom (the key a later model's atoms are matched by)."""
    alt = m.alternate_ids()
    return [f"{c}|{r}|{n}|{a}" for c, r, n, a in zip(m.chain.astype(str), m.resseq.astype(str), m.name.astype(str),
                                                    alt.astype(str))]


def states_on(m: Model, models: list, ids: list | None = None) -> States:
    """States from coordinate sets on one topology: models = [(keys, xyz), ...] (each later model's atoms) or plain
    (n, 3) arrays in m's atom order. State 1 is m itself."""
    n = len(m)
    out = [np.asarray(m.xyz, np.float32)]
    missing = extra = 0
    index = None
    for x in models:
        if isinstance(x, np.ndarray) or (isinstance(x, (list, tuple)) and len(x) == n and not isinstance(x[0], str)
                                         and np.ndim(x) == 2):
            a = np.asarray(x, np.float32)
            if a.shape != (n, 3):
                raise ValueError(f"a state's coordinates: ({n}, 3) expected, got {a.shape}")
            out.append(a)
            continue
        keys, X = x
        if index is None:
            index = {}
            for i, k in enumerate(atom_keys(m)):
                index.setdefault(k, i)
        idx = np.fromiter((index.get(k, -1) for k in keys), np.int64, len(keys))
        ok = idx >= 0
        a = out[0].copy()
        a[idx[ok]] = np.asarray(X, np.float32)[ok]
        got = np.zeros(n, bool)
        got[idx[ok]] = True
        missing += int(n - got.sum())
        extra += int((~ok).sum())
        out.append(a)
        if len(out) * n > MAX_STATE_COORDS:
            raise ValueError(f"{len(out)} models of {n:,} atoms: more than the {MAX_STATE_COORDS:,} atom places kept")
    ids = [str(v) for v in ids] if ids is not None else [str(k + 1) for k in range(len(out))]
    return States(xyz=np.stack(out), ids=ids, missing=missing, extra=extra)


def read_model_states(path: str) -> tuple:
    """(the first model, its States or None for a file of one model): read_model plus every later model of the file
    matched to the first model's atoms."""
    path = pathmap.native(path)
    p = path.lower()
    if p.endswith(".gz"):
        tmp = _gunzipped(path)
        try:
            return read_model_states(tmp)
        finally:
            os.remove(tmp)
    o: dict = {}
    if p.endswith((".cif", ".mmcif")):
        m = read_cif(path, o)
        m.ss = struct_conn_disulfides(path)
        m.links = struct_conn_links(path) or None
    else:
        m = read_pdb(path, o)
    later = o.get("models") or []
    if not later:
        return m, None
    if (len(later) + 1) * len(m) > MAX_STATE_COORDS:
        raise ValueError(f"{len(later) + 1} models of {len(m):,} atoms: more than the {MAX_STATE_COORDS:,} atom places "
                         "a file's states keep")
    return m, states_on(m, [(k, X) for _, k, X in later], [o.get("first", "1")] + [num for num, _, _ in later])


def write_states(path: str, m: Model, coords, name: str = "states", names: dict | None = None):
    """A multi-model mmCIF of the coordinate sets `coords` ((S, n, 3) or a list of (n, 3) arrays in m's atom order,
    A) on m's topology: model k (pdbx_PDB_model_num k) = coords[k - 1]. The Studio opens it as one object with S states
    (several candidate models of one sequence, a trajectory's frames)."""
    from dataclasses import replace
    C = [np.asarray(c, np.float64) for c in coords]
    if not C:
        raise ValueError("write_states: no coordinate sets")
    for c in C:
        if c.shape != (len(m), 3):
            raise ValueError(f"write_states: ({len(m)}, 3) per state expected, got {c.shape}")
    block = cif_block_name(name)
    lines = [f"data_{block}", "#", f"_entry.id {block}", "#"]
    sch = label_scheme(m, names)
    for k, c in enumerate(C, 1):
        lines += atom_site_lines(replace(m, xyz=c), sch, ATOM_SITE_KEYS, model_num=k, first_id=1 + (k - 1) * len(m),
                                 header=k == 1, close=k == len(C))
    lines += struct_conn_lines(m, sch)
    lines += entity_lines(m, names, sch)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


PDB_CHAINS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"   # the one-character chain ids
# write_pdb's remark when segment ids (columns 73-76) carry chain ids that one column cannot hold; read_pdb then takes
# the segment id as the chain
PDB_SEGID_REMARK = "REMARK   1 CHAIN IDS: THE SEGMENT ID (COLUMNS 73-76) WHERE GIVEN, ELSE COLUMN 22"
# a chain id longer than the segment id's four columns (an assembly's A-12-60), in write_pdb's own marker:
# "<marker><columns 21-22> <segment id> <id>"
PDB_CHAIN_ID_REMARK = "REMARK 999 CELERIS CHAIN ID "


def _pdb_chains(chains: np.ndarray) -> dict:
    """{chain: (id in column 22, segment id, id of SSBOND / LINK records)}. Up to 62 chains: one-character ids in column
    22 (an id that does not fit gets a letter / digit not used yet and, when it fits four columns, keeps itself as the
    segment id). More than 62: the PDB format has one chain character, so a one-character id keeps itself and the others
    take the characters not used yet, then each in turn again; every chain keeps its full id as its segment id (a number
    when the id is longer than four characters, named by a remark) - read_pdb and PyMOL tell chains apart by the segment
    id, readers of column 22 alone by the TER that closes each chain. Column 21 stays blank: PyMOL reads columns 18-21 as
    the residue name. SSBOND / LINK records name a chain by an id of at most two characters (its own, else a pair not
    used as a chain id, named by a remark)."""
    uniq = list(dict.fromkeys(str(c) for c in chains))
    if len(uniq) <= len(PDB_CHAINS):
        free = [c for c in PDB_CHAINS if c not in uniq]
        out = {}
        for c in uniq:
            l_ = c if len(c) <= 1 else free.pop(0)       # (a blank chain id stays blank)
            out[c] = (l_, c if l_ != c and len(c) <= 4 else "", l_)
        return out
    taken = set(uniq)
    pairs = (a + b for a in PDB_CHAINS for b in PDB_CHAINS)
    used = {c for c in uniq if len(c) <= 4}
    letters = [c for c in PDB_CHAINS if c not in taken] + list(PDB_CHAINS)
    out, n, j = {}, 0, 0
    for c in uniq:
        if len(c) <= 1:
            l_ = c
        else:
            l_ = letters[j % len(letters)]
            j += 1
        rec = c
        if len(c) > 2:
            rec = next(p for p in pairs if p not in taken)
            taken.add(rec)
        sg = c
        if len(c) > 4:
            while str(n) in used:
                n += 1
            sg = str(n)
            used.add(sg)
        out[c] = (l_, sg, rec)
    return out


def _pdb_seq(rs: str) -> str:
    """A residue number + insertion code in the five columns 23-27 of a PDB line: numbers past 9999 as hybrid-36
    (hy36_encode), one below -999 in all five columns when it has no insertion code (read_pdb reads both back)."""
    num, ins = _num_ins(str(rs).strip())
    try:
        v = int(num)
    except ValueError:
        return f"{num[-4:]:>4s}{ins[:1]}"
    if -1000 < v:
        return f"{hy36_encode(v, 4)}{ins[:1]}"
    if not ins.strip() and v > -10000:
        return f"{v:5d}"
    raise ValueError(f"residue number {rs} does not fit a PDB file (write the mmCIF)")


def _pdb_float(x: float, width: int, decimals: int) -> str:
    """A number in a fixed-width PDB field: with fewer decimals when it is too long (a coordinate below -999.999 or a
    B of 1000 would push every later column one to the right - read_pdb then reads other numbers or drops the atom)."""
    for d in range(decimals, -1, -1):
        t = f"{x:{width}.{d}f}"
        if len(t) <= width:
            return t
    raise ValueError(f"{x} does not fit {width} columns of a PDB file (write the mmCIF)")


def _remark3_restraints(restraints: str) -> list:
    """REMARK 3 lines of the restraints record (at most 80 columns, the wwPDB layout): the library's name without its
    parenthesised file, upper case as Phenix writes it ("GEOSTD + MONOMER LIBRARY + CDL V1.2"); continuation lines when
    longer."""
    if not restraints:
        return []
    text = re.sub(r"\s*\([^)]*\)", "", str(restraints)).upper().strip()
    head, cont = "REMARK   3   GEOMETRY RESTRAINTS LIBRARY: ", "REMARK   3   "
    out, line = [], head
    for word in text.split():
        if len(line) + len(word) + (0 if line in (head, cont) else 1) > 80:
            out.append(line.rstrip())
            line = cont
        line += ("" if line in (head, cont) else " ") + word
    out.append(line.rstrip())
    return out


def _pdb_polymer_ends(m: Model) -> set:
    """The atoms a TER follows: the last atom of each chain's polymer - its last ATOM residue and the modified residues
    written as HETATM bonded on after it (an MSE that ends the chain: backbone names, numbered next, its N within 2.5 A
    of the C before - or P of the O3' - in one conformer), not the ligands and waters that follow. A position is the
    chain and number (two residue names at one number, microheterogeneity, are one)."""
    from .modelgeom import resnum_int
    ch = np.char.strip(np.asarray(m.chain).astype(str))
    rs_ = np.char.strip(np.asarray(m.resseq).astype(str))
    rn = np.char.strip(np.asarray(m.resname).astype(str))
    nm = np.char.strip(np.asarray(m.name).astype(str))
    het = np.asarray(m.het, bool)
    xyz = np.asarray(m.xyz, np.float64)
    n = len(m)
    if not n:
        return set()
    new = np.ones(n, bool)
    new[1:] = (ch[1:] != ch[:-1]) | (rs_[1:] != rs_[:-1])
    starts = np.flatnonzero(new)
    ends = np.append(starts[1:], n)
    try:
        num = resnum_int(rs_[starts])
    except (ValueError, TypeError):
        num = np.arange(len(starts))

    def atoms(q, names):
        return [k for k in range(starts[q], ends[q]) if nm[k] in names]

    def polymer_like(q):
        names = set(nm[starts[q]:ends[q]])
        return rn[starts[q]] not in WATERS and ({"N", "CA", "C"} <= names or (
            "P" in names and names & {"O3'", "O3*"} and names & {"C1'", "C1*"}))

    alt = np.char.strip(np.asarray(m.altloc).astype(str))

    def linked(p, q):                                    # q's backbone bonded to p's (as the restraints take it:
        if not 0 <= num[q] - num[p] <= 1:                # numbered next, under 2.5 A, in one conformer: the same
            return False                                 # alternate id, or a blank one shared by all)
        for a_, b_ in (({"C"}, {"N"}), ({"O3'", "O3*"}, {"P"})):
            i_, j_ = atoms(p, a_), atoms(q, b_)
            if not (i_ and j_):
                continue
            d = np.linalg.norm(xyz[i_][:, None] - xyz[j_][None], axis=2)
            ai, aj = alt[i_][:, None], alt[j_][None]
            ok = (ai == aj) | (ai == "") | (aj == "")
            if ok.any() and float(d[ok].min()) < 2.5:
                return True
        return False
    out = set()
    k = 0
    while k < len(starts):                               # each run of one chain
        j = k
        while j + 1 < len(starts) and ch[starts[j + 1]] == ch[starts[k]]:
            j += 1
        last = None
        for q in range(k, j + 1):
            if not het[starts[q]:ends[q]].all():         # a position with an ATOM record
                last = q
        if last is None:                                 # a chain of modified residues only: from its first two
            last = next((q for q in range(k, j) if polymer_like(q) and polymer_like(q + 1) and linked(q, q + 1)),
                        None)                            # bonded residues
        if last is not None:
            while last + 1 <= j and polymer_like(last + 1) and linked(last, last + 1):
                last += 1
            out.add(int(ends[last] - 1))
        k = j + 1
    return out


def write_pdb(path: str, m: Model, restraints: str = "", log=None) -> dict:
    """A minimal PDB (ATOM / HETATM, TER after each chain's polymer) of a model; what the fixed columns cannot hold is
    fitted to them, never written past them (a shifted line is read as other numbers, or not at all): chain ids in
    column 22 (_pdb_chains: ids that do not fit are renamed, their own id kept as the segment id; more than 62 chains:
    one character per chain, used again, and the full id as each chain's segment id; a remark tells read_pdb to take the
    segment id as the chain), residue names cut to their first three characters (the mmCIF keeps both), atom serials past 99999 and
    residue numbers past 9999 hybrid-36 (hy36_encode; read_pdb decodes them), coordinates and B that are too long lose
    decimals. restraints: the geometry restraints the model was refined with (RESTRAINTS_CDL ...), written as REMARK 3
    "GEOMETRY RESTRAINTS LIBRARY" - the record validators read to measure a model against the targets it was refined
    to (phenix.molprobity takes the conformation-dependent library only for a model whose record names "CDL").
    log: told when chain ids had to be renamed, a model has more than 62 chains, or a number is written as hybrid-36.
    Returns {chains, renamed, many, hybrid36}."""
    cmap = _pdb_chains(m.chain)
    altloc = m.alternate_ids()
    seg = any(sg for _l, sg, _r in cmap.values())
    renamed = sum(1 for c, (l_, _s, _r) in cmap.items() if l_ != c)
    many = len(cmap) > len(PDB_CHAINS)
    rec_chain = lambda c: cmap.get(c, (c[-1:], "", c[-2:]))[2]   # noqa: E731 - SSBOND / LINK: the id of columns 21-22
    ch = np.char.strip(np.asarray(m.chain).astype(str))
    het = np.asarray(m.het, bool)
    ter_after = _pdb_polymer_ends(m)
    with open(path, "w", encoding="utf-8") as f:
        for ln in _remark3_restraints(restraints):
            f.write(ln + "\n")
        if seg:
            f.write(PDB_SEGID_REMARK + "\n")
        for c, (l_, sg, rc) in cmap.items():            # ids the columns cannot hold, kept by name: the record id
            if (len(c) > 4 or rc != c and many) and len(c) <= 80 - len(PDB_CHAIN_ID_REMARK) - 8 \
                    and not any(x.isspace() for x in c):    # (SSBOND / LINK) and the segment id
                f.write(f"{PDB_CHAIN_ID_REMARK}{rc:>2s} {sg[:4]:<4s} {c}\n")
        for k, (a, b, d) in enumerate(_ss_written(m), 1):
            (c1, n1), (c2, n2) = a.rsplit(":", 1), b.rsplit(":", 1)
            r1, r2 = rec_chain(c1), rec_chain(c2)
            f.write(f"SSBOND {k % 1000:3d} CYS{r1:>2s} {_pdb_seq(n1)}   CYS{r2:>2s} "
                    f"{_pdb_seq(n2)}{'':23s}  1555   1555 {d:5.2f}\n")
        for i, j, _kind, d in _links_written(m):             # LINK (wwPDB format 3.3: name 13-16, altLoc 17, resName
            rc = [rec_chain(str(m.chain[a]).strip()) for a in (i, j)]   # 18-20, chain 22 (21-22: a two-character id),
            ln = [" "] * 78                                  # resSeq 23-26, iCode 27; the second at 43-57; symmetry
                                                             # 60-65 / 67-72; length 74-78)
            ln[0:6] = "LINK  "
            for a, c0, r_ in ((i, 12, rc[0]), (j, 42, rc[1])):
                nm_ = str(m.name[a]).strip()
                nm_ = f" {nm_:<3s}" if len(nm_) < 4 and len(str(m.element[a]).strip()) == 1 else f"{nm_:<4s}"
                ln[c0:c0 + 4] = nm_[:4]
                ln[c0 + 5:c0 + 8] = f"{str(m.resname[a]).strip()[:3]:>3s}"
                ln[c0 + 8:c0 + 10] = f"{r_:>2s}"
                ln[c0 + 10:c0 + 15] = _pdb_seq(str(m.resseq[a]))
            ln[59:65] = f"{'1555':>6s}"
            ln[66:72] = f"{'1555':>6s}"
            ln[73:78] = f"{d:5.2f}"[:5]
            f.write("".join(ln) + "\n")
        serial, hy36 = 0, False                          # hy36: a serial or residue number written as hybrid-36
        n = len(m)
        for i in range(n):
            rec = "HETATM" if het[i] else "ATOM  "
            nm = str(m.name[i]).strip()
            nm = (f" {nm:<3s}" if len(nm) < 4 and len(str(m.element[i]).strip()) == 1 else f"{nm:<4s}")[:4]
            x, y, z = m.xyz[i]
            l_, sg, _r = cmap.get(str(m.chain[i]), (str(m.chain[i])[-1:], "", ""))
            rn = f"{str(m.resname[i]).strip()[:3]:>3s}"
            seq = _pdb_seq(str(m.resseq[i]))
            serial += 1
            hy36 = hy36 or serial > 99999 or seq[:1].isalpha()
            f.write(f"{rec}{hy36_encode(serial, 5)} {nm}{(str(altloc[i]) or ' ')[:1]}{rn} {l_[:1]:1s}"
                    f"{seq}   {_pdb_float(x, 8, 3)}{_pdb_float(y, 8, 3)}{_pdb_float(z, 8, 3)}"
                    f"{_pdb_float(float(m.occ[i]), 6, 2)}{_pdb_float(float(m.b[i]), 6, 2)}      {sg[:4]:<4s}"
                    f"{str(m.element[i]).strip()[:2]:>2s}\n")
            if i in ter_after:                                   # the chain's polymer ends here
                serial += 1
                hy36 = hy36 or serial > 99999
                f.write(f"TER   {hy36_encode(serial, 5)}      {rn} {l_[:1]:1s}{seq}{'':53s}\n")
        f.write("END\n")
    if log is not None and (renamed or many):
        log(f"[model] {os.path.basename(str(path))}: " + (
            "the model has more chains than the PDB format's one-character chain ids can tell apart, so each chain's "
            "full id is written as its segment id; the mmCIF keeps the chain ids exactly" if many else
            f"the PDB holds {len(cmap)} chains under one-character ids"
            + (" with the original ids as segment ids" if seg else "") + "; the mmCIF keeps the original ids"))
    if log is not None and hy36:                     # (PyMOL 3.1 reads such serials and numbers as other values)
        log(f"[model] {os.path.basename(str(path))}: atom serials or residue numbers too large for the PDB columns are "
            "written as hybrid-36, which PyMOL does not read; the mmCIF keeps them as plain numbers")
    return dict(chains=len(cmap), renamed=renamed, many=many, hybrid36=hy36)


def _num_ins(rs: str) -> tuple:
    rs = str(rs)
    return (rs[:-1], rs[-1]) if rs and rs[-1].isalpha() else (rs, " ")


def _ss_written(m: Model) -> list:
    """The model's disulfides (m.ss) that it has both SG atoms of, with their SG - SG distance: [(a, b, d)]."""
    from . import disulfide as ds
    if not ds.pairs_of(m.ss):
        return []
    C = ds.cysteines(m)
    x = np.asarray(m.xyz, np.float64)
    return [(a, b, float(np.linalg.norm(x[C[a]["SG"]] - x[C[b]["SG"]]))) for a, b in ds.pairs_of(m.ss) if a in C and b in C]


def struct_conn_lines(m: Model, scheme: dict | None = None) -> list:
    """The _struct_conn loop of the model's disulfides (conn_type_id disulf) and links, read back by
    struct_conn_disulfides, ChimeraX, Coot and Phenix; label ids as write_cif writes them (label_scheme), author ids
    the model's own."""
    rows = _ss_written(m)
    lrows = _links_written(m)
    if not rows and not lrows:
        return []
    s = scheme or label_scheme(m)
    keys = ("id", "conn_type_id", "ptnr1_label_asym_id", "ptnr1_label_comp_id", "ptnr1_label_seq_id", "ptnr1_label_atom_id",
            "ptnr2_label_asym_id", "ptnr2_label_comp_id", "ptnr2_label_seq_id", "ptnr2_label_atom_id", "ptnr1_auth_asym_id",
            "ptnr1_auth_seq_id", "pdbx_ptnr1_PDB_ins_code", "ptnr2_auth_asym_id", "ptnr2_auth_seq_id", "pdbx_ptnr2_PDB_ins_code",
            "ptnr1_symmetry", "ptnr2_symmetry", "pdbx_dist_value")
    out = ["loop_"] + [f"_struct_conn.{k}" for k in keys]
    for k, (a, b, d) in enumerate(rows):
        (c1, r1), (c2, r2) = a.rsplit(":", 1), b.rsplit(":", 1)
        (n1, i1), (n2, i2) = _num_ins(r1), _num_ins(r2)
        i1, i2 = i1.strip() or "?", i2.strip() or "?"
        (a1, l1), (a2, l2) = (s["res_label"].get((c, r.strip()), (c, ".")) for c, r in ((c1, r1), (c2, r2)))
        out.append(" ".join(str(v) for v in (f"disulf{k + 1}", "disulf", _cif_value(a1), "CYS", l1, "SG", _cif_value(a2), "CYS", l2,
                                              "SG", _cif_value(c1), n1 or "?", i1, _cif_value(c2), n2 or "?", i2, "1_555", "1_555",
                                              f"{d:.3f}")))
    for k, (i, j, kind, d) in enumerate(lrows):           # the user's links (Model.links): read back by struct_conn_links
        vals = []
        for a in (i, j):
            n_, i_ = _num_ins(str(m.resseq[a]).strip())
            vals.append((_cif_value(s["asym"][a]), _cif_value(str(m.resname[a]).strip()), s["seq"][a], _cif_value(m.name[a]),
                         _cif_value(m.chain[a]), n_ or "?", i_.strip() or "?"))
        (la1, r1, l1, a1, c1, n1, i1), (la2, r2, l2, a2, c2, n2, i2) = vals
        out.append(" ".join(str(v) for v in (f"celeris_link{k + 1}", kind, la1, r1, l1, a1, la2, r2, l2, a2, c1, n1, i1, c2, n2,
                                              i2, "1_555", "1_555", f"{d:.3f}")))
    kinds = list(dict.fromkeys(["disulf"] * bool(rows) + [str(r[2]) for r in lrows]))
    return out + ["#"] + _cif_loop("struct_conn_type", ("id",), [(_cif_value(k),) for k in kinds])


_CIF_RESERVED = re.compile(r"^(data_|loop_|save_|global_|stop_)", re.I)


def _cif_value(v) -> str:
    s = " ".join(str(v).split()) if any(c in str(v) for c in "\n\r") else str(v)    # (a value on one line)
    if s == "":
        return "."
    if any(c in s for c in " \t'\"") or s[0] in "_#$;[]" or _CIF_RESERVED.match(s):
        return f'"{s}"' if '"' not in s else "'" + s.replace("'", "") + "'"   # (O5' atom names: double quotes)
    return s


WATERS = frozenset({"HOH", "WAT", "DOD", "H2O"})
_DNA = frozenset({"DA", "DC", "DG", "DT", "DU", "DI"})
_RNA = frozenset({"A", "C", "G", "U", "I"})
_AA1 = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K",
            MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V", SEC="U", PYL="O", UNK="X")


def label_scheme(m: Model, names: dict | None = None) -> dict:
    """PDBx/mmCIF's label ids of a model and the records that define them (the dictionary's parent / child keys of
    _atom_site): per atom label_asym_id, label_entity_id, label_seq_id; the _entity, _entity_poly, _entity_poly_seq,
    _struct_asym, _pdbx_poly_seq_scheme, _pdbx_nonpoly_scheme, _chem_comp and _atom_type rows.

    A chain's ATOM residues are one polymer entity (one per chain, numbered in chain order; label_asym_id = the chain;
    label_seq_id 1, 2, ... in file order, the author's numbers stay in auth_seq_id). Its HETATM residues are
    non-polymers: one entity per residue name (waters: one entity), an asym per ligand residue and one for a chain's
    waters (new ids, unused as chain names; a chain of HETATM residues only keeps its name for its first). names:
    {chain: description} for the entities (a chain without polymer: its non-polymer entity)."""
    names = names or {}
    n = len(m)
    ch = np.asarray(m.chain).astype(str)
    rs = np.char.strip(np.asarray(m.resseq).astype(str))
    rn = np.char.strip(np.asarray(m.resname).astype(str))
    het = _linked_het(m, ch, rs, rn, np.asarray(m.het, bool))
    chains = list(dict.fromkeys(ch.tolist()))
    poly_chains = [c for c in chains if (~het[ch == c]).any()]
    used = set(chains)

    nxt = [1]

    def fresh():
        for k in range(nxt[0], 1 << 24):            # (the next unused id: one pass over all ids, not one per call)
            s, x = "", k
            while x:                                     # A..Z, AA.. (spreadsheet columns)
                x, r = divmod(x - 1, 26)
                s = chr(65 + r) + s
            if s not in used:
                used.add(s)
                nxt[0] = k + 1
                return s
        raise ValueError("no free asym id")

    ent: list[dict] = []                                  # {id, type, desc, poly: {...}}
    ent_poly = {}                                         # chain -> entity id
    for c in poly_chains:
        ent.append(dict(id=len(ent) + 1, type="polymer", desc=names.get(c) or "", chain=c, seq=[], comps=set()))
        ent_poly[c] = len(ent)
    np_ent = {}                                           # (resname, description) -> entity id
    asym = np.empty(n, object)
    entity = np.zeros(n, np.int64)
    seq = np.empty(n, object)
    res_seq = {}                                          # (chain, number) of a polymer residue -> seq id
    het_asym = {}                                         # (chain, number, resname) / (chain, "HOH") -> asym id
    nonpoly, seen = [], set()                             # scheme rows of non-polymer residues
    res_label = {}                                        # (chain, number) -> (label_asym_id, label_seq_id)
    het_only_first = {c for c in chains if c not in ent_poly}
    for i in range(n):
        c, num, comp = ch[i], rs[i], rn[i]
        if not het[i] and c in ent_poly:
            e = ent[ent_poly[c] - 1]
            key = (c, num)
            if key not in res_seq:
                res_seq[key] = len(e["seq"]) + 1
                e["seq"].append([comp, num])
            elif comp not in e["seq"][res_seq[key] - 1][0].split("|"):
                e["seq"][res_seq[key] - 1][0] += f"|{comp}"            # (microheterogeneity: hetero rows)
            e["comps"].add(comp)
            asym[i], entity[i], seq[i] = c, e["id"], str(res_seq[key])
            res_label.setdefault((c, num), (c, seq[i]))
            continue
        water = comp in WATERS
        ek = ("HOH" if water else comp, "" if (water or c in ent_poly) else names.get(c) or "")
        if ek not in np_ent:
            ent.append(dict(id=len(ent) + 1, type="water" if water else "non-polymer",
                            desc="water" if water else ek[1], comp=ek[0]))
            np_ent[ek] = len(ent)
        ak = (c, "HOH") if water else (c, num, comp)
        if ak not in het_asym:
            if c in het_only_first:
                het_only_first.discard(c)
                het_asym[ak] = c
            else:
                het_asym[ak] = fresh()
        a = het_asym[ak]
        rk = (a, c, num, comp)
        if rk not in seen:
            seen.add(rk)
            nonpoly.append((rk, np_ent[ek]))
        asym[i], entity[i], seq[i] = a, np_ent[ek], "."
        res_label.setdefault((c, num), (a, "."))
    # polymer types and chemical component types
    comps_poly = {}
    for e in ent:
        if e["type"] != "polymer":
            continue
        kinds = [("aa" if x.split("|")[0] in _AA1 or x.split("|")[0] in ("MSE",) else "dna" if x.split("|")[0] in _DNA
                  else "rna" if x.split("|")[0] in _RNA else "other") for x, _ in e["seq"]]
        na, nd, nr = kinds.count("aa"), kinds.count("dna"), kinds.count("rna")
        e["poly_type"] = ("polypeptide(L)" if na and na >= nd + nr else
                          "polydeoxyribonucleotide/polyribonucleotide hybrid" if nd and nr else
                          "polydeoxyribonucleotide" if nd else "polyribonucleotide" if nr else "other")
        one = {"polypeptide(L)": lambda x: _AA1.get(x, "(%s)" % x)}.get(
            e["poly_type"], lambda x: (x[1] if x in _DNA else x) if x in _DNA | _RNA else "(%s)" % x)
        e["one"] = "".join(one(x.split("|")[0]) for x, _ in e["seq"])
        std = set(_AA1) if e["poly_type"] == "polypeptide(L)" else (_DNA | _RNA)
        e["nstd"] = any(x.split("|")[0] not in std for x, _ in e["seq"])
        for x in e["comps"]:
            comps_poly.setdefault(x, "peptide linking" if x == "GLY" else "L-peptide linking"
                                  if e["poly_type"] == "polypeptide(L)" else "DNA linking" if x in _DNA
                                  else "RNA linking" if x in _RNA else "other")
    chem = {x: comps_poly.get(x, "non-polymer") for x in dict.fromkeys(rn.tolist())}
    elements = sorted({str(x).strip() for x in np.asarray(m.element).astype(str) if str(x).strip()})
    return dict(asym=asym, entity=entity, seq=seq, entities=ent, nonpoly=nonpoly, chem=chem, elements=elements,
                res_seq=res_seq, het_asym=het_asym, res_label=res_label)


def _linked_het(m: Model, ch, rs, rn, het):
    """The HETATM flags with the modified residues of a chain counted as polymer: a HETATM residue (not water) bonded
    into its chain - its N within 2 A of an ATOM residue's C or its C of one's N (peptide), or its P within 2 A of one's
    O3' or its O3' of one's P (nucleotide) - is part of the polymer (MSE, SEP, PSU ...), as wwPDB files have it."""
    if not het.any() or het.all():
        return het
    name = np.char.strip(np.asarray(m.name).astype(str))
    xyz = np.asarray(m.xyz, np.float64)
    link = {"N": "C", "C": "N", "P": "O3'", "O3'": "P"}
    poly_chains = set(ch[~het].tolist())
    ends = {}                                             # (chain, atom name) -> the ATOM residues' coordinates
    for i in np.flatnonzero(~het & np.isin(name, list(link))):
        ends.setdefault((ch[i], name[i]), []).append(xyz[i])
    ends = {k: np.asarray(v) for k, v in ends.items()}
    groups = {}                                           # a HETATM residue -> its atoms
    for i in np.flatnonzero(het):
        if ch[i] in poly_chains and rn[i] not in WATERS:
            groups.setdefault((ch[i], rs[i], rn[i]), []).append(i)
    out = het.copy()
    for (c, _, _), idx in groups.items():
        for i in idx:
            other = ends.get((c, link.get(name[i], "")))
            if other is not None and float(np.min(np.linalg.norm(other - xyz[i], axis=1))) < 2.0:
                out[idx] = False
                break
    return out


def _cif_loop(cat: str, keys, rows) -> list:
    """A loop_ of rows (values already CIF tokens); nothing for no rows (CIF has no empty loop)."""
    rows = list(rows)
    if not rows:
        return []
    return ["loop_"] + [f"_{cat}.{k}" for k in keys] + [" ".join(str(v) for v in r) for r in rows] + ["#"]


def entity_lines(m: Model, names: dict | None, scheme: dict | None = None) -> list:
    """The records that define write_cif's label ids (label_scheme): _entity (with the chains' descriptions from names,
    '?' without), _entity_poly, _entity_poly_seq, _struct_asym, _pdbx_poly_seq_scheme, _pdbx_nonpoly_scheme,
    _chem_comp, _atom_type - so a model written by Celeris satisfies the dictionary's parent / child keys and keeps
    what its chains are (entity_names reads them back)."""
    s = scheme or label_scheme(m, names)
    ents = s["entities"]
    out = _cif_loop("entity", ("id", "type", "pdbx_description"),
                    [(e["id"], e["type"], _cif_value(e["desc"]) if e["desc"] else "?") for e in ents])
    poly = [e for e in ents if e["type"] == "polymer"]
    if poly:
        out += ["loop_"] + [f"_entity_poly.{k}" for k in ("entity_id", "type", "nstd_linkage", "nstd_monomer",
                                                          "pdbx_strand_id", "pdbx_seq_one_letter_code")]
        for e in poly:
            code = e["one"] or "?"
            wrapped = "\n".join(code[k:k + 80] for k in range(0, len(code), 80))
            out += [f"{e['id']} {_cif_value(e['poly_type'])} no {'yes' if e['nstd'] else 'no'} {_cif_value(e['chain'])}",
                    f";{wrapped}", ";"]
        out.append("#")
        rows = []
        for e in poly:
            for k, (comp, _num) in enumerate(e["seq"], 1):
                alts = comp.split("|")
                rows += [(e["id"], k, _cif_value(x), "yes" if len(alts) > 1 else "no") for x in alts]
        out += _cif_loop("entity_poly_seq", ("entity_id", "num", "mon_id", "hetero"), rows)
    asyms = [(e["chain"], e["id"]) for e in poly] + list(dict.fromkeys((rk[0], eid) for rk, eid in s["nonpoly"]))
    out += _cif_loop("struct_asym", ("id", "entity_id"), [(_cif_value(a), eid) for a, eid in asyms])
    if poly:
        rows = []
        for e in poly:
            for k, (comp, num) in enumerate(e["seq"], 1):
                n_, i_ = _num_ins(num)
                alts = comp.split("|")
                rows += [(_cif_value(e["chain"]), e["id"], k, _cif_value(x), k, n_ or "?", n_ or "?", _cif_value(x),
                          _cif_value(x), _cif_value(e["chain"]), i_.strip() or ".", "y" if len(alts) > 1 else "n")
                         for x in alts]
        out += _cif_loop("pdbx_poly_seq_scheme", ("asym_id", "entity_id", "seq_id", "mon_id", "ndb_seq_num", "pdb_seq_num",
                                                  "auth_seq_num", "pdb_mon_id", "auth_mon_id", "pdb_strand_id",
                                                  "pdb_ins_code", "hetero"), rows)
    if s["nonpoly"]:
        rows = []
        for k, ((a, c, num, comp), eid) in enumerate(s["nonpoly"], 1):
            n_, i_ = _num_ins(num)
            rows.append((_cif_value(a), eid, _cif_value(comp), k, n_ or "?", n_ or "?", _cif_value(comp), _cif_value(comp),
                         _cif_value(c), i_.strip() or "."))
        out += _cif_loop("pdbx_nonpoly_scheme", ("asym_id", "entity_id", "mon_id", "ndb_seq_num", "pdb_seq_num",
                                                 "auth_seq_num", "pdb_mon_id", "auth_mon_id", "pdb_strand_id",
                                                 "pdb_ins_code"), rows)
    out += _cif_loop("chem_comp", ("id", "type"), [(_cif_value(k), _cif_value(v)) for k, v in s["chem"].items()])
    out += _cif_loop("atom_type", ("symbol",), [(e,) for e in s["elements"]])
    return out


def _cif_line_tokens(ln):                                 # CIF's rule (read_cif's): a quote closes only before white space,
    return [q1 or q2 or w for q1, q2, w in _CIF_TOKEN.findall(ln)]   # so 'Fab's heavy chain' stays one value


def cif_category(lines: list, cat: str) -> list:
    """Rows of a loop_ (or the single item block) of category cat of an mmCIF file's lines, as dicts."""
    pre = f"_{cat}."
    for i, ln in enumerate(lines):
        if ln.startswith(pre):
            break
    else:
        return []
    is_loop = i > 0 and lines[i - 1].strip() == "loop_"
    keys, k = [], i
    single = {}
    while k < len(lines) and lines[k].startswith(pre):
        t = lines[k].split(None, 1)
        keys.append(t[0][len(pre):])
        if not is_loop:
            if len(t) > 1:
                single[keys[-1]] = (_cif_line_tokens(t[1]) or [""])[0]
            elif k + 1 < len(lines) and lines[k + 1].startswith(";"):
                k += 1
                acc = [lines[k][1:]]
                while k + 1 < len(lines) and not lines[k + 1].startswith(";"):
                    k += 1
                    acc.append(lines[k])
                k += 1
                single[keys[-1]] = " ".join(acc).strip()
        k += 1
    if not is_loop:
        return [single]
    toks = []
    while k < len(lines) and not lines[k].startswith(("loop_", "#", "_", "data_")):
        ln = lines[k]
        if ln.startswith(";"):
            acc = [ln[1:]]
            k += 1
            while k < len(lines) and not lines[k].startswith(";"):
                acc.append(lines[k])
                k += 1
            toks.append(" ".join(acc).strip())
        else:
            toks += _cif_line_tokens(ln)
        k += 1
    n = len(keys)
    return [dict(zip(keys, toks[r:r + n])) for r in range(0, len(toks) - n + 1, n)]


def entity_names(path: str) -> dict:
    """Chain (auth_asym_id) -> its entity's description, from an mmCIF file ({} for PDB files or when none is given): the
    pdbx_poly_seq_scheme / pdbx_nonpoly_scheme of a deposited entry, else _struct_asym (Celeris' own files, whose
    label_asym_id is the chain)."""
    p = str(path)
    if not p.lower().endswith((".cif", ".mmcif", ".cif.gz")):
        return {}
    tmp = None
    try:
        if p.lower().endswith(".gz"):
            tmp = _gunzipped(p)
        with open(tmp or p, "rt", encoding="utf-8", errors="replace") as f:
            lines = f.read().split("\n")
    except (OSError, EOFError, ValueError):
        return {}
    finally:
        if tmp is not None:
            os.remove(tmp)

    try:
        ents = {e.get("id"): e.get("pdbx_description", "") for e in cif_category(lines, "entity")}
        ents = {k: ("" if v in ("?", ".") else v) for k, v in ents.items()}
        out = {}
        for cat in ("pdbx_poly_seq_scheme", "pdbx_nonpoly_scheme"):
            for r in cif_category(lines, cat):
                if r.get("pdb_strand_id") and r.get("entity_id"):
                    out.setdefault(r["pdb_strand_id"], ents.get(r["entity_id"], ""))
        if not out:
            for r in cif_category(lines, "struct_asym"):
                if r.get("id") and r.get("entity_id"):
                    out.setdefault(r["id"], ents.get(r["entity_id"], ""))
        return out if any(out.values()) else {}            # (entity records without a description: no names)
    except Exception:                                       # noqa: BLE001 - the names are a convenience
        return {}


def source_entity_names(project, path: str, chains=None, depth: int = 6) -> dict:
    """What each chain of a model is, from its file or - when the file does not say (a fit or refinement written
    before Celeris kept the entity records) - from the file it was made from: the job whose folder holds the file,
    its `model` setting (a PDB id's entry in the project's models/ folder, or another job's file), and so on up to
    depth steps. Nothing is downloaded. chains: the model's chains; names from a source are used only when every one
    of them is in that source (a fit that renamed copies A, B ... is left unnamed). {chain: description}"""
    want = None if chains is None else set(str(c) for c in chains)
    p = str(path)
    for _ in range(max(1, depth)):
        names = entity_names(p)
        if any(names.values()) and (want is None or want <= set(names)):
            return {c: names.get(c, "") for c in (want or names)}
        root = getattr(project, "root", None)
        if root is None:
            return {}
        rel = os.path.relpath(os.path.abspath(p), root)
        parts = rel.split(os.sep)
        if len(parts) < 2 or parts[0] != "jobs":
            return {}
        try:
            jid = int(parts[1].split("_")[0])
            job = project.job(jid)
        except (ValueError, KeyError):
            return {}
        spec = str((job.params or {}).get("model") or "").strip()
        nxt = None
        if spec:
            if is_pdb_id(spec) or is_alphafold_id(spec):
                q = os.path.join(root, "models", f"{spec.lower()}.cif")
                nxt = q if os.path.exists(q) else None
            else:
                q = pathmap.join(root, spec)
                nxt = q if os.path.isfile(q) else None
        if nxt is None:
            mj = (job.params or {}).get("model_job")
            if mj not in (None, "", 0):
                try:
                    nxt = model_file(project.job(mj))
                except (KeyError, ValueError):
                    nxt = None
        if not nxt or os.path.abspath(nxt) == os.path.abspath(p):
            return {}
        p = nxt
    return {}


def write_cif(path: str, m: Model, name: str = "model", names: dict | None = None, restraints: str = "",
              resolution: float | None = None):
    """An mmCIF of a model: _entry, the _atom_site loop (what ChimeraX, Coot, Phenix and ISOLDE read; Phenix (iotbx,
    1.21.2) refuses one without label_entity_id) and the records its label ids refer to (label_scheme / entity_lines:
    entities, polymer sequences, asyms, chemical components, atom types), so the file satisfies the PDBx/mmCIF
    dictionary's parent / child keys. names: {chain: description} of the entities. Readers take the author's chain
    and residue numbers (auth_*), which are the model's own. restraints: as write_pdb's, written as
    _refine.pdbx_stereochemistry_target_values with the refinement's resolution (_refine.ls_d_res_high, the row's
    required item; resolution) - a _refine row only when both are given."""
    keys = ("group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id",
            "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv",
            "auth_seq_id", "auth_comp_id", "auth_asym_id", "auth_atom_id", "pdbx_PDB_model_num")
    block = cif_block_name(name)
    lines = [f"data_{block}", "#", f"_entry.id {block}", "#"]
    if restraints and resolution:
        lines += [f"_refine.entry_id {block}", "_refine.pdbx_refine_id 'ELECTRON MICROSCOPY'",
                  f"_refine.ls_d_res_high {float(resolution):.2f}",
                  f"_refine.pdbx_stereochemistry_target_values {_cif_value(restraints)}", "#"]
    sch = label_scheme(m, names)
    lines += atom_site_lines(m, sch, keys)
    lines += struct_conn_lines(m, sch)
    lines += entity_lines(m, names, sch)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def cif_block_name(name: str) -> str:
    """A data block name / entry id: no white space or quotes (CIF), not empty."""
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", str(name or "")).strip("_") or "model"


ATOM_SITE_KEYS = ("group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id",
                  "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy",
                  "B_iso_or_equiv", "auth_seq_id", "auth_comp_id", "auth_asym_id", "auth_atom_id", "pdbx_PDB_model_num")


def atom_site_lines(m: Model, s: dict, keys=ATOM_SITE_KEYS, model_num: int = 1, first_id: int = 1,
                    header: bool = True, close: bool = True) -> list:
    """The _atom_site loop of a model with the label ids of label_scheme s (model_num: pdbx_PDB_model_num; first_id:
    the first atom's id; header / close False: without the loop's header / closing '#', for the models of one loop)."""
    out = (["loop_"] + [f"_atom_site.{k}" for k in keys]) if header else []
    altloc = m.alternate_ids()
    memo = {}                                  # (a value's quoted form once: names, chains and elements repeat - the editor's

    def cv(v):                                 # autosave of a 148k-atom model spent 1.7 of its 3.2 s quoting them)
        r = memo.get(v)
        if r is None:
            r = memo[v] = _cif_value(v)
        return r
    rn = [cv(x) for x in np.char.strip(np.asarray(m.resname).astype(str))]
    for i in range(len(m)):
        rs = str(m.resseq[i]).strip()
        num, ins = (rs[:-1], rs[-1]) if rs and rs[-1].isalpha() else (rs, "?")
        x, y, z = m.xyz[i]
        nm = cv(m.name[i])
        row = ("HETATM" if m.het[i] else "ATOM", first_id + i, cv(m.element[i]), nm, cv(altloc[i]),
               rn[i], cv(s["asym"][i]), s["entity"][i], s["seq"][i], ins, f"{x:.3f}", f"{y:.3f}", f"{z:.3f}",
               f"{m.occ[i]:.2f}", f"{m.b[i]:.2f}", num or ".", rn[i], cv(m.chain[i]), nm, model_num)
        out.append(" ".join(str(v) for v in row))
    return out + (["#"] if close else [])


# Model fields of the whole model, not one entry per atom (lists or None): subset / concatenation keep them as they are
MODEL_FIELDS = ("ss", "links")


def atom_fields(m) -> list:
    """The names of a Model's per-atom fields (every field but MODEL_FIELDS)."""
    from dataclasses import fields
    return [f.name for f in fields(m) if f.name not in MODEL_FIELDS]


def subset(m: Model, keep) -> Model:
    """The atoms where keep (bool mask or indices)."""
    from dataclasses import replace
    m.alternate_ids()
    k = np.asarray(keep)
    return replace(m, **{n: getattr(m, n)[k] for n in atom_fields(m)})


def moved(m: Model, R, d) -> Model:
    """The model with every atom at R x + d (R 3x3, d in A)."""
    from dataclasses import replace
    return replace(m, xyz=np.asarray(m.xyz, np.float64) @ np.asarray(R, np.float64).T + np.asarray(d, np.float64))


def select_chains(m: Model, chains: str) -> Model:
    """Only these chains ("A, C" or "A C"); empty: all."""
    want = [c for c in chains.replace(",", " ").split() if c]
    if not want:
        return m
    keep = np.isin(m.chain.astype(str), want)
    if not keep.any():
        raise ValueError(f"chains {', '.join(want)} not in the model (it has {', '.join(np.unique(m.chain.astype(str)))})")
    return subset(m, keep)


def select_conformer(m: Model, label: str) -> Model:
    """Explicitly select a conformer plus shared atoms, retaining its identifiers.

    Refinement currently requires one position per named atom. Readers preserve
    all alternatives rather than silently deleting the user's coordinates.
    """
    altloc = m.alternate_ids()
    if not label or not np.any(altloc == label):
        raise ValueError(f"no alternate conformer {label!r}")
    return subset(m, (altloc == "") | (altloc == label))


def one_conformer_keep(m: Model):
    """one_conformer's atoms as a bool mask over m (None: m has no alternates)."""
    from . import modelgeom
    alt = np.char.strip(np.asarray(m.alternate_ids()).astype(str))
    if not np.any(alt != ""):
        return None
    occ = np.asarray(m.occ, np.float64)
    r = modelgeom.residues(m)
    keep = np.ones(len(m), bool)
    # one position of the chain = the consecutive residues of one chain and number: two residue names there are the
    # alternates of a point of microheterogeneity (PRO A / SER B at one number; modelgeom.residues starts a residue
    # at each name) and are chosen between as one - taken apart, each kept its single label and both stayed
    pos = np.ones(len(r["start"]), bool)
    pos[1:] = (r["chain"][1:] != r["chain"][:-1]) | (r["num"][1:] != r["num"][:-1])
    first = np.flatnonzero(pos)
    for a, b in zip(r["start"][first], np.append(r["start"][first[1:]], len(m))):
        al = alt[a:b]
        labels = sorted({x for x in al if x})
        if not labels:
            continue
        best = max(labels, key=lambda x: (round(float(occ[a:b][al == x].mean()), 4), -labels.index(x)))
        keep[a:b] = (al == "") | (al == best)
    return keep


def one_conformer(m: Model) -> Model:
    """The model with one position per atom, as validation reads it: in each residue the alternate conformer with the
    highest mean occupancy (ties: the first label, A before B) and the atoms shared by all. Per residue, so a residue
    whose atoms are all conformer B keeps B. With every conformer kept, the conformers clash with each other and take
    each other's Q-score points (a 6CVM chain A with 87 second side-chain conformers: 1 -> 315 clashes). Returns m
    itself when it has no alternates."""
    keep = one_conformer_keep(m)
    return m if keep is None else subset(m, keep)


def has_alternates(m: Model) -> bool:
    """Whether some residue has two or more alternate conformers among its heavy atoms - the models restraints.build
    refuses as they are (several positions for one atom). Hydrogens are left out (the restraints drop them), and a
    residue with a single label (all of it conformer A, say) is one conformer."""
    from . import modelgeom
    alt = np.char.strip(np.asarray(m.alternate_ids()).astype(str))
    heavy = ~np.isin(np.char.strip(np.asarray(m.element).astype(str)), ("H", "D"))
    if not np.any((alt != "") & heavy):
        return False
    r = modelgeom.residues(m)
    pos = np.ones(len(r["start"]), bool)                 # (a chain position: one_conformer_keep's - two residue names
    pos[1:] = (r["chain"][1:] != r["chain"][:-1]) | (r["num"][1:] != r["num"][:-1])   # at one number are alternates)
    first = np.flatnonzero(pos)
    for a, b in zip(r["start"][first], np.append(r["start"][first[1:]], len(m))):
        al = alt[a:b][heavy[a:b]]
        if len({x for x in al if x}) > 1:
            return True
    return False


def park_for_refinement(m: Model):
    """park_alternates for a refinement of the heavy atoms (modelrefine.refine_model, FitModel's morph / refine): (main,
    parked) with parked None unless has_alternates(m); the parked conformers' hydrogens are left out (a refinement
    writes no hydrogens). unpark(refined main, parked) puts the other conformers back, moved with their residues."""
    if not has_alternates(m):
        return m, None
    main, parked = park_alternates(m)
    if parked is not None:
        P = parked["model"]
        parked = dict(parked, model=subset(P, np.flatnonzero(~np.isin(np.char.strip(np.asarray(P.element).astype(str)),
                                                                      ("H", "D")))))
    return main, parked


def parked_note(parked, report: dict | None = None) -> str:
    """The log line's words for park_for_refinement's / park_alternates' parked set; with unpark's report, what came
    back: atoms written back (input B and occupancy, moved with their residues) and atoms dropped, with why."""
    if report is None:
        return (f"alternate conformers: each residue's highest-occupancy one refined, {len(parked['model'])} atoms of "
                "the others kept aside to be written back with their residues")
    t = f"alternate conformers: {report.get('written', 0)} atoms of the others written back with their residues"
    if report.get("moved_by_neighbour"):
        t += f" ({report['moved_by_neighbour']} moved as the nearest residue)"
    if report.get("dropped"):
        why = "; ".join(f"{d['residue']} {d['why']}" for d in report["dropped_residues"][:8])
        more = len(report["dropped_residues"]) - 8
        t += f", {report['dropped']} dropped ({why}{f'; {more} more' if more > 0 else ''})"
    if report.get("truncated"):
        t += f", {report['truncated']} truncated with their residues"
    return t


def park_alternates(m: Model):
    """(main, parked): the model refined and edited - per residue its highest-occupancy conformer and the shared atoms
    (one_conformer) - and the other conformers kept aside for writing back (unpark), never discarded: parked is None
    without alternates, else {model (their atoms), frames: {(chain, number, residue): the main conformer's N, CA, C, CB
    at the start}}."""
    main = one_conformer(m)
    if main is m:
        return m, None
    other = subset(m, ~one_conformer_keep(m))             # every atom the main conformer leaves out
    # a parked residue of another name than the main one at its chain position (microheterogeneity: SER B parked where
    # PRO A is refined) has no residue of its own in main: `alias` names the main residue it moves with (unpark)
    at = {(k[0], k[1]): k for k in _res_keys(main)}
    alias = {k: at[(k[0], k[1])] for k in set(_res_keys(other)) if (k[0], k[1]) in at and at[(k[0], k[1])] != k}
    return main, dict(model=other, frames=_frames(main, full=_res_keys(other)), alias=alias)


BACKBONE_FRAME = ("N", "CA", "C", "CB")


def _res_keys(m: Model) -> list:
    ch, num, rn = (np.asarray(getattr(m, f)).astype(str) for f in ("chain", "resseq", "resname"))
    return [(ch[i], num[i].strip(), rn[i].strip()) for i in range(len(m))]


def _frames(m: Model, full=()) -> dict:
    """{(chain, number, residue): {atom name: position}}: N, CA, C and CB of every residue, every atom of the residues in
    full (those with conformers parked: a water, an ion or a ligand moves with its own atoms)."""
    out = {}
    full = set(full)
    nm = np.asarray(m.name).astype(str)
    for i, k in enumerate(_res_keys(m)):
        a = nm[i].strip()
        if a in BACKBONE_FRAME or k in full:
            out.setdefault(k, {})[a] = np.asarray(m.xyz[i], np.float64)
    return out


def _motion(f0: dict, f1: dict):
    """The residue's move from f0 to f1 (frames of _frames): (R, t) by least squares on N, CA, C, CB when >= 3 are in
    both, else on all its atoms in both (>= 3), else the mean shift of the 1 - 2 atoms in both (a water or an ion: its
    main atom's translation); None without an atom in both."""
    from . import superpose as sp
    names = [a for a in BACKBONE_FRAME if a in f0 and a in f1]
    if len(names) < 3:
        names = [a for a in f0 if a in f1]
    if not names:
        return None
    P0, P1 = np.array([f0[a] for a in names]), np.array([f1[a] for a in names])
    if len(names) < 3:
        return np.eye(3), (P1 - P0).mean(0)
    R, t, _ = sp.kabsch(P1, P0)
    return R, t


def unpark(main_now: Model, parked, report: dict | None = None) -> Model:
    """main_now with the parked conformers back after their residues' atoms, each residue's moved with its main
    conformer (_motion: N, CA, C, CB by least squares; a residue without them - water, ion, ligand, sugar, nucleotide -
    by its own main atoms); a residue whose main atoms give no motion takes the nearest moved residue's. A residue
    removed or retyped since drops its parked conformers (they no longer belong to it). The written-back atoms keep
    their input B and occupancy. report (a dict): filled with written, moved_by_neighbour, dropped (atoms) and
    dropped_residues [{residue, why}]."""
    rep = report if report is not None else {}
    rep.update(written=0, moved_by_neighbour=0, dropped=0, dropped_residues=[])
    if not parked:
        return main_now
    from .modelzone import cat_models
    P = parked["model"]
    pkey = _res_keys(P)
    keys = set(pkey)
    now = _frames(main_now, full=keys)
    xyz = np.asarray(P.xyz, np.float64).copy()
    ok = np.zeros(len(P), bool)
    there = {(k[0], k[1]): k[2] for k in _res_keys(main_now)}
    near = None                                   # (keys, start centroids) of the residues with a backbone motion

    def neighbour(c):
        nonlocal near
        if near is None:
            ks = [k for k, f in parked["frames"].items()
                  if k in now and sum(a in f and a in now[k] for a in BACKBONE_FRAME) >= 3]
            near = (ks, np.array([np.mean([f for a, f in parked["frames"][k].items() if a in BACKBONE_FRAME], 0)
                                  for k in ks]).reshape(-1, 3))
        if not near[0]:
            return None
        j = int(np.argmin(np.linalg.norm(near[1] - c, axis=1)))
        return _motion(parked["frames"][near[0][j]], now[near[0][j]])

    alias = parked.get("alias") or {}
    for k in sorted(keys):
        rows = np.array([i for i, q in enumerate(pkey) if q == k])
        km = k if k in now else alias.get(k)        # (another residue name at its position: it moves with the main one)
        if km not in now:
            why = (f"retyped to {there[(k[0], k[1])]}" if (k[0], k[1]) in there else "removed")
            rep["dropped"] += len(rows)
            rep["dropped_residues"].append(dict(residue=f"{k[0]}:{k[1]}:{k[2]}", atoms=int(len(rows)), why=why))
            continue
        mo = _motion(parked["frames"].get(km, {}), now[km])
        if mo is None:
            mo = neighbour(xyz[rows].mean(0))
            if mo is not None:
                rep["moved_by_neighbour"] += len(rows)
        if mo is not None:
            R, t = mo
            xyz[rows] = xyz[rows] @ R.T + t
        ok[rows] = True                             # (no motion found anywhere: written where it was)
    rep["written"] = int(ok.sum())
    from dataclasses import replace
    P = subset(replace(P, xyz=xyz.astype(np.asarray(P.xyz).dtype)), np.flatnonzero(ok))
    if not len(P):
        return main_now
    mch, mnum = np.asarray(main_now.chain).astype(str), np.char.strip(np.asarray(main_now.resseq).astype(str))
    last = {}
    for i in range(len(main_now)):
        last[(mch[i], mnum[i])] = i
    pch, pnum = np.asarray(P.chain).astype(str), np.char.strip(np.asarray(P.resseq).astype(str))
    after = np.array([last.get((pch[i], pnum[i]), len(main_now) - 1) for i in range(len(P))])
    order = np.argsort(np.r_[np.arange(len(main_now)) * 2.0, after * 2.0 + 1.0], kind="stable")
    both = cat_models([main_now, P])
    out = subset(both, order)
    out.ss = getattr(main_now, "ss", None)
    out.links = getattr(main_now, "links", None)
    return out


def trim_parked(parked, before: Model, after: Model):
    """The parked conformers of residues whose main conformer lost atoms between before and after (a truncation to CB /
    CA) cut the same way: only atom names the main residue still has. (parked, atoms removed)."""
    if not parked or not len(parked["model"]):
        return parked, 0
    def names(m):
        out = {}
        for k, a in zip(_res_keys(m), np.asarray(m.name).astype(str)):
            out.setdefault(k, set()).add(a.strip())
        return out
    n0, n1 = names(before), names(after)
    P = parked["model"]
    keep = np.ones(len(P), bool)
    for i, (k, a) in enumerate(zip(_res_keys(P), np.asarray(P.name).astype(str))):
        if k in n1 and n0.get(k, set()) - n1[k] and a.strip() not in n1[k]:
            keep[i] = False
    if keep.all():
        return parked, 0
    return dict(parked, model=subset(P, np.flatnonzero(keep))), int((~keep).sum())


def alternate_residues(m: Model) -> int:
    """Residues with more than one conformer: per chain position, as one_conformer_keep (PRO A / SER B at one number,
    two residues of modelgeom.residues, are one position with two conformers)."""
    from . import modelgeom
    alt = np.char.strip(np.asarray(m.alternate_ids()).astype(str))
    if not np.any(alt != ""):
        return 0
    r = modelgeom.residues(m)
    pos = np.ones(len(r["start"]), bool)
    pos[1:] = (r["chain"][1:] != r["chain"][:-1]) | (r["num"][1:] != r["num"][:-1])
    first = np.flatnonzero(pos)
    ends = np.append(r["start"][first[1:]], len(m))
    return int(sum(len({x for x in alt[a:b] if x}) > 1 for a, b in zip(r["start"][first], ends)))


# --------------------------------------------------------------------------------------------- fetching
PDB_URLS = ("https://files.rcsb.org/download/{id}{asm}.cif.gz", "https://www.ebi.ac.uk/pdbe/entry-files/download/{lid}.cif")
# PDBe's biological assemblies live elsewhere (entry-files/download/<id>-assembly-<n>.cif answers 404, so the second
# mirror never served one): chains of the copies there are AA, AB, ... (RCSB: A-2, A-3, ...)
PDBE_ASSEMBLY_URL = "https://www.ebi.ac.uk/pdbe/static/entry/download/{lid}-assembly-{a}.cif.gz"


def pdb_urls(pdb_id: str, assembly: str = "") -> list:
    """Where fetch_model looks for a PDB entry's mmCIF, in order: RCSB, then PDBe (assembly: that biological assembly)."""
    pid, a = str(pdb_id).strip().upper(), str(assembly or "").strip()
    out = [PDB_URLS[0].format(id=pid, asm=f"-assembly{a}" if a else "")]
    out.append(PDBE_ASSEMBLY_URL.format(lid=pid.lower(), a=a) if a else PDB_URLS[1].format(lid=pid.lower()))
    return out


def is_pdb_id(s: str) -> bool:
    """A PDB entry id: 4 characters, a digit first (7A4M), or the extended pdb_ + 8 letters / digits (viewspec.PDB_ID,
    the one rule of fetch, the view spec and the CLI)."""
    from .viewspec import PDB_ID
    return bool(PDB_ID.fullmatch(str(s).strip()))


MAX_MODEL_BYTES = 2 << 30          # a downloaded model, compressed and unpacked (the largest PDB mmCIF files: ~0.3 GB)


def _read_limited(r, limit: int, what: str) -> bytes:
    """A response read in chunks, refused beyond `limit` bytes (nothing is kept)."""
    parts, n = [], 0
    while True:
        b = r.read(1 << 20)
        if not b:
            return b"".join(parts)
        n += len(b)
        if n > limit:
            raise ValueError(f"{what}: more than the limit of {limit / 1e6:.0f} MB")
        parts.append(b)


def _gunzip_limited(data: bytes, limit: int, what: str) -> bytes:
    import zlib
    d, out, n = zlib.decompressobj(16 + zlib.MAX_WBITS), [], 0
    buf = data
    while buf:
        chunk = d.decompress(buf, 1 << 20)
        n += len(chunk)
        if n > limit:
            raise ValueError(f"{what}: more than the limit of {limit / 1e6:.0f} MB unpacked")
        out.append(chunk)
        buf = d.unconsumed_tail
    out.append(d.flush())
    if n + len(out[-1]) > limit:
        raise ValueError(f"{what}: more than the limit of {limit / 1e6:.0f} MB unpacked")
    return b"".join(out)


def fetch_model(pdb_id: str, out_dir: str, assembly: str = "", timeout: float = 60.0, log=print) -> str:
    """Download a PDB entry's mmCIF (RCSB, then PDBe) into out_dir: the deposited model, or biological assembly
    `assembly` (1, 2, ...; RCSB names the copies' chains A-2, ...). Returns the path."""
    import gzip
    import urllib.request
    pid = str(pdb_id).strip().upper()
    if not is_pdb_id(pid):
        raise ValueError(f"{pdb_id!r} is not a PDB id (e.g. 6CVM)")
    os.makedirs(out_dir, exist_ok=True)
    a = str(assembly or "").strip()
    dst = os.path.join(out_dir, f"{pid.lower()}{'-assembly' + a if a else ''}.cif")
    errs = []
    for u in pdb_urls(pid, a):
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "celeris"})
            with netssl.urlopen(req, timeout=timeout) as r:
                data = _read_limited(r, MAX_MODEL_BYTES, u)
            if u.endswith(".gz"):
                data = _gunzip_limited(data, MAX_MODEL_BYTES, u)
            if b"_atom_site." not in data:
                raise ValueError("no _atom_site loop")
            with open(dst + ".part", "wb") as f:
                f.write(data)
            pathmap.replace(dst + ".part", dst)
            log(f"[model] {pid}{' assembly ' + a if a else ''}: {u} ({len(data) / 1e6:.1f} MB)")
            return dst
        except Exception as e:                     # noqa: BLE001 - the next mirror
            errs.append(f"{u}: {e}")
    raise ValueError(f"{pid}: could not download the model ({'; '.join(errs)})")


def is_alphafold_id(s: str) -> bool:
    """AF-<UniProt accession>-F<n> (an AlphaFold DB prediction, e.g. AF-P00722-F1)."""
    import re
    return bool(re.fullmatch(r"AF-[A-Z0-9]{6,10}-F\d+", str(s).strip().upper()))


def fetch_alphafold_model(af_id: str, out_dir: str, timeout: float = 60.0, log=print) -> str:
    """Download an AlphaFold DB prediction's mmCIF (its latest version, from the DB's API) into out_dir."""
    import urllib.request
    from .sample import ALPHAFOLD_API, USER_AGENT, get_json
    af = str(af_id).strip().upper()
    if not is_alphafold_id(af):
        raise ValueError(f"{af_id!r} is not an AlphaFold DB id (e.g. AF-P00722-F1)")
    d = get_json(ALPHAFOLD_API.format(acc=af.split("-")[1]), timeout=timeout)
    hit = next((x for x in (d if isinstance(d, list) else [d]) if str(x.get("entryId", "")).upper() == af), None)
    if not hit or not hit.get("cifUrl"):
        raise ValueError(f"{af}: no such prediction in the AlphaFold DB")
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, f"{af.lower()}.cif")
    req = urllib.request.Request(hit["cifUrl"], headers={"User-Agent": USER_AGENT})
    with netssl.urlopen(req, timeout=timeout) as r:
        data = _read_limited(r, MAX_MODEL_BYTES, hit["cifUrl"])
    if data[:2] == b"\x1f\x8b":                        # gzip without Content-Encoding (newer entries)
        data = _gunzip_limited(data, MAX_MODEL_BYTES, hit["cifUrl"])
    if b"_atom_site." not in data:
        raise ValueError(f"{af}: {hit['cifUrl']} holds no atoms")
    with open(dst + ".part", "wb") as f:
        f.write(data)
    pathmap.replace(dst + ".part", dst)
    log(f"[model] {af}: {hit['cifUrl']} ({len(data) / 1e6:.1f} MB)")
    from .modelprior import fetch_pae                  # its PAE beside it (RefineModel prior; public data, best effort)
    fetch_pae(hit, os.path.join(out_dir, f"{af.lower()}-pae.json"), timeout=timeout, log=log)
    return dst


def model_source(project_or_dir, spec: str, assembly: str = "", log=print) -> str:
    """A model setting as a file: a PDB id or an AlphaFold DB id (AF-P00722-F1; downloaded into the project's models/
    folder once), else a path (absolute, or relative to the project)."""
    root = getattr(project_or_dir, "root", project_or_dir)
    s = str(spec or "").strip()
    if not s:
        raise ValueError("no model given: a PDB id (e.g. 6CVM) or a .pdb / .cif file")
    if is_alphafold_id(s) and not os.path.exists(os.path.join(str(root), s)):
        d = os.path.join(str(root), "models")
        p = os.path.join(d, f"{s.lower()}.cif")
        return p if os.path.exists(p) else fetch_alphafold_model(s, d, log=log)
    if is_pdb_id(s) and not os.path.exists(os.path.join(str(root), s)):
        d = os.path.join(str(root), "models")
        p = os.path.join(d, f"{s.lower()}{'-assembly' + str(assembly) if assembly else ''}.cif")
        return p if os.path.exists(p) else fetch_model(s, d, assembly, log=log)
    p = os.path.expanduser(s)
    p = pathmap.join(str(root), p)
    if not os.path.isfile(p):
        raise ValueError(f"model {s}: no such file")
    return p


# --------------------------------------------------------------------------------------------- model map
_WARNED = set()


def unknown_elements(elements) -> list:
    """Elements of a model that SCATTERING does not hold (deuterium counts as H): they are given carbon's factors, so
    their density, CCs, fits and B are wrong in scale (e.g. SR, RB, CS, LI, BA of restraints.IONS, AU, PT,
    W, GD, MO, AL - not in the 23-element subset of ITC 4.3.2.2 copied here)."""
    u = {str(e).strip().upper() for e in np.unique(np.asarray(elements).astype(str))}
    return sorted(e for e in u if e and e not in SCATTERING and e != "D")


def _coeffs(elements: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.zeros((len(elements), 5), np.float32)
    b = np.zeros((len(elements), 5), np.float32)
    new = [e for e in unknown_elements(elements) if e not in _WARNED]
    if new:
        import warnings
        _WARNED.update(new)
        warnings.warn(f"no electron scattering factors for {', '.join(new)}: carbon's used (their density is wrong in "
                      f"scale)", stacklevel=2)
    for e in np.unique(elements):
        k = SCATTERING.get(str(e).upper(), SCATTERING["C"] if str(e).upper() not in ("D",) else SCATTERING["H"])
        sel = elements == e
        a[sel], b[sel] = k[0], k[1]
    return a, b


def _add_density(
    vol: torch.Tensor, xyz: torch.Tensor, hs: torch.Tensor, A: torch.Tensor, K: torch.Tensor, apix: float, n: int,
    h: float,
) -> bool:
    """Use a shared offset table for ordinary radii. Large outliers use the grouped path."""
    if (not gpu.uses_cuda(vol.device) or vol.dtype != torch.float32 or n**3 >= 2**31
            or torch.are_deterministic_algorithms_enabled() or not splat.enabled(vol, scatter=True)):
        return False
    if h > 12:
        return False
    o = torch.arange(-h, h + 1, dtype=torch.float32, device=vol.device)
    # Bound temporary per-axis factors even for large assemblies.
    chunk = 16384
    for start in range(0, len(xyz), chunk):
        sl = slice(start, start + chunk)
        p = xyz[sl]
        base = torch.round(p)
        d2 = ((o[None, :, None] + (base - p)[:, None, :]) * apix) ** 2
        e = torch.exp(-K[sl, :, None, None] * d2[:, None])
        splat.add_density(vol, base.long().contiguous(), hs[sl], e.contiguous(), A[sl].contiguous(), n)
        del e
    return True


def model_map(m: Model, n: int, apix: float, origin_a=(0.0, 0.0, 0.0), b_add: float | None = None,
              hydrogens: bool = True, dev=None) -> torch.Tensor:
    """The model's electron scattering density on an n^3 grid at apix (arrays z, y, x; voxel = (x - origin) / apix).
    b_add: uniform blur (A^2; None: 10 apix^2 so the narrowest Gaussians are sampled)."""
    return prepare_model_map(m, n, apix, b_add, hydrogens, dev)(m.xyz, origin_a)


def prepare_model_map(
    m: Model, n: int, apix: float, b_add: float | None = None, hydrogens: bool = True,
    dev: torch.device | str | None = None,
) -> Callable:
    """Return a density function of coordinates and origin for repeated rigid fits.
    Coordinates must follow the original atom order. Rebuild after changing elements, B factors or occupancy.
    """
    dev = dev or _dev()
    keep = slice(None) if hydrogens else ~np.isin(m.element, ("H", "D"))
    a, bb = _coeffs(m.element[keep])
    b_add = 10.0 * apix * apix if b_add is None else b_add
    B = torch.as_tensor(np.clip(m.b[keep], 0, None)[:, None] + bb + b_add, dtype=torch.float32, device=dev)  # (n, 5)
    A = torch.as_tensor(a * m.occ[keep][:, None], dtype=torch.float32, device=dev) * (4 * math.pi / B) ** 1.5
    K = 4 * math.pi ** 2 / B                                                # exp(-K r^2), r in A
    # each atom's neighbourhood: where its widest term falls to 1e-3 of its peak; atoms grouped by that radius in
    # voxels, so one atom at B 500 does not widen every other atom's cube (20k atoms at B 30 + one at 500 on the CPU:
    # 4.2 s with one radius for all, 0.4 s grouped)
    hs = torch.ceil(torch.sqrt(math.log(1e3) / K.min(1).values) / apix).long().clamp_(min=1)
    h = int(hs.max()) if len(hs) and gpu.uses_cuda(hs.device) else 0
    count = len(m)

    def density(
        coordinates: np.ndarray, origin_a: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    ) -> torch.Tensor:
        if coordinates.shape != (count, 3):
            raise ValueError("expected one xyz coordinate per input atom")
        p = (coordinates[keep] - np.asarray(origin_a)[None]) / apix
        xyz = torch.as_tensor(p, dtype=torch.float32, device=dev)
        return _scatter_density(xyz, hs, A, K, apix, n, h)

    return density


def _scatter_density(
    xyz: torch.Tensor, hs: torch.Tensor, A: torch.Tensor, K: torch.Tensor, apix: float, n: int, max_radius: float,
) -> torch.Tensor:
    dev = xyz.device
    vol = torch.zeros(n ** 3, device=dev)
    if not len(K):
        return vol.reshape(n, n, n)
    try:
        if _add_density(vol, xyz, hs, A, K, apix, n, max_radius):
            return vol.reshape(n, n, n)
    except Exception as exc:
        gpu.kernel_fallback("model density", exc)
        vol.zero_()  # discard any completed chunks before retrying
    for h in torch.unique(hs).tolist():
        sel = torch.nonzero(hs == h).flatten()
        o = torch.arange(-h, h + 1, device=dev)
        L = len(o)
        sph = ((o[:, None, None] ** 2 + o[None, :, None] ** 2 + o[None, None, :] ** 2) <= (h + 1) ** 2)    # (z, y, x)
        per = max(1, int(5e6 // int(sph.sum())))                       # (~100 MB of temporaries per chunk)
        for i in range(0, len(sel), per):
            j = sel[i:i + per]
            p = xyz[j]
            base = torch.round(p).long()
            ia = base[:, None, :] + o[None, :, None]                    # (m, L, 3) voxel per axis
            d2 = ((o.float()[None, :, None] + (base.float() - p)[:, None, :]) * apix) ** 2   # (m, L, 3) A^2 per axis
            # exp(-K r^2) = the product of its three axes' factors: per atom and term 3 L exponentials, not L^3
            e = torch.exp(-K[j][:, :, None, None] * d2[:, None])         # (m, 5, L, 3)
            val = torch.einsum("mtz,mty,mtx->mzyx", e[..., 2] * A[j][:, :, None], e[..., 1], e[..., 0])
            ib = (ia >= 0) & (ia < n)
            ok = sph[None] & ib[:, :, None, None, 2] & ib[:, None, :, None, 1] & ib[:, None, None, :, 0]
            lin = (ia[:, :, None, None, 2] * n + ia[:, None, :, None, 1]) * n + ia[:, None, None, :, 0]
            vol.index_add_(0, lin[ok], val[ok])
    return vol.reshape(n, n, n)


def model_crossing(f, box_a: float, thr: float) -> float:
    """The resolution (A) where a map-vs-model FSC curve falls below thr: resolution_from_fsc's shell rule applied
    after the longest run of shells (from shell 1 on) at or above thr, i.e. box_a / the last shell of that run. A dip
    below thr at low resolution that the curve rises above again for longer is not where the model's agreement with
    the map ends: such dips come from density in the box that the model lacks (a micelle, unmodelled parts or
    neighbours) and from the few coefficients of the first shells, and without a mask they put the 0.5 crossing at the
    box size (EMD-10418 / 6T9N unmasked: 0.94, 0.35, 0.55, 0.44, 0.27 at shells 1 - 5, above 0.5 from shell 6 to 56,
    read 180.8 A; phenix.mtriage 1.21.2, whose curve is a running mean over 100 coefficients smoothed by a
    Savitzky-Golay filter, 3.30 A). A curve that falls once is read as before; one that never reaches thr gives what
    resolution_from_fsc gives (the box size)."""
    c = np.asarray(f.detach().cpu().numpy() if hasattr(f, "detach") else f, dtype=float).reshape(-1)
    best, start, run = None, None, 0
    for i in range(1, len(c)):
        if np.isfinite(c[i]) and c[i] >= thr:
            start = i if run == 0 else start
            run += 1
            if best is None or run > best[1]:
                best = (start, run)
        else:
            if np.isnan(c[i]):
                break               # (past the content: resolution_from_fsc ends the curve there too)
            run = 0
    if best is None or best[0] == 1:
        return resolution_from_fsc(c, box_a, thr)
    c = c.copy()
    c[1:best[0]] = c[best[0]]       # the shells before that run read as its first: only the fall after it counts
    return resolution_from_fsc(c, box_a, thr)


def model_mask(m: Model, n: int, apix: float, origin_a=(0.0, 0.0, 0.0), radius_a: float = 3.0,
               soft_a: float = 3.0, dev=None) -> torch.Tensor:
    """1 within radius_a of an atom, a cosine edge soft_a wide beyond (the model mask), on dev (n^3 float32). The
    distance is to the nearest atom's voxel (atoms rounded to the grid, those outside the box left out), as a distance
    transform of the atom voxels gives it, but found on the GPU in the cube of radius_a + soft_a about each atom (the
    mask is 0 farther out): the same mask as scipy's distance_transform_edt to float rounding (2e-7; 5A1A, 34k atoms:
    292^3 0.1 vs 1.6-2.4 s, 512^3 0.1 vs 12.5-13.5 s on the CPU)."""
    dev = dev or _dev()
    p = np.round((m.xyz - np.asarray(origin_a)[None]) / apix).astype(int)
    p = np.unique(p[((p >= 0) & (p < n)).all(1)], axis=0)
    cut = (radius_a + max(soft_a, 1e-3)) / apix                            # voxels
    h = int(math.ceil(cut))
    o = torch.arange(-h, h + 1, device=dev)
    oz, oy, ox = torch.meshgrid(o, o, o, indexing="ij")
    offs = torch.stack([ox, oy, oz], -1).reshape(-1, 3)                    # x, y, z
    o2 = (offs ** 2).sum(1)
    keep = o2 <= cut * cut
    offs, o2 = offs[keep], o2[keep].int()
    # (beyond the cube: farther than any offset. o2.max() + 1 was not - with radius 8, soft 0 and 0.9 A / px it read
    # 79 voxels^2 = 7.999 A, inside the radius, and the whole box became the mask: unexplained.analyse's "8 A from the
    # model" solvent was empty)
    far = int(3 * (h + 1) ** 2) + 1
    d2 = torch.full((n ** 3,), far, dtype=torch.int32, device=dev)         # squared distance (voxels^2) to an atom
    pt = torch.as_tensor(p, dtype=torch.long, device=dev)
    per = max(1, int(2e7 // len(offs)))
    for i in range(0, len(pt), per):
        idx = pt[i:i + per, None] + offs[None]                             # (k, P, 3)
        ok = ((idx >= 0) & (idx < n)).all(-1)
        lin = (idx[..., 2] * n + idx[..., 1]) * n + idx[..., 0]
        d2.scatter_reduce_(0, lin[ok], o2[None].expand(len(idx), -1)[ok], "amin")
        del idx, ok, lin
    d = d2.float().sqrt_().mul_(apix)
    del d2
    edge = d.sub_(radius_a).div_(max(soft_a, 1e-3)).clamp_(0, 1)           # 0 inside radius_a, 1 from cut on
    return edge.mul_(math.pi).cos_().mul_(0.5).add_(0.5).reshape(n, n, n)


# --------------------------------------------------------------------------------------------- scores
def _cubic(vol: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """vol (n^3, z y x) at voxel coordinates p (..., 3: x, y, z) by separable Catmull-Rom tricubic interpolation
    (4^3 neighbours; 0 outside the box, as grid_sample's zeros)."""
    if gpu.uses_cuda(vol.device) and not torch.are_deterministic_algorithms_enabled():
        with gpu.optional_kernel("cubic interpolation"):
            samples = splat.cubic_samples(vol, p)
            if samples is not None:
                return samples
    n = vol.shape[0]
    shape = p.shape[:-1]
    p = p.reshape(-1, 3).to(vol.dtype)
    i0 = torch.floor(p)
    t = p - i0
    i0 = i0.long()
    t2, t3 = t * t, t * t * t
    w = [(-t3 + 2 * t2 - t) / 2, (3 * t3 - 5 * t2 + 2) / 2, (-3 * t3 + 4 * t2 + t) / 2, (t3 - t2) / 2]   # (M, 3) each
    f = vol.reshape(-1)
    out = torch.zeros(len(p), dtype=vol.dtype, device=vol.device)
    for a in range(4):
        iz = i0[:, 2] + a - 1
        for b in range(4):
            iy = i0[:, 1] + b - 1
            wzy = w[a][:, 2] * w[b][:, 1]
            ok_zy = (iz >= 0) & (iz < n) & (iy >= 0) & (iy < n)
            for c in range(4):
                ix = i0[:, 0] + c - 1
                ok = ok_zy & (ix >= 0) & (ix < n)
                lin = ((iz.clamp(0, n - 1) * n + iy.clamp(0, n - 1)) * n + ix.clamp(0, n - 1))
                out += torch.where(ok, wzy * w[c][:, 0] * f[lin], 0.0)
    return out.reshape(shape)


def q_scores(vol: torch.Tensor, m: Model, apix: float, origin_a=(0.0, 0.0, 0.0), sigma_a: float = 0.4,
             r_max: float = 2.0, n_r: int = 21, n_pts: int = 8, n_dir: int = 32, interp: str = "linear") -> np.ndarray:
    """Q-score per atom (Pintilie et al. 2020): correlation about the mean of the map on shells 0, 0.1 .. r_max A
    about the atom with a Gaussian of sigma_a (the atom's own value n_pts times for the centre); sphere points with
    another atom within 0.9 r are left out, as MapQ does. The sampling is NOT MapQ's: here every shell has
    the same n_dir Fibonacci directions, and the valid ones of a partly blocked shell are kept, weighted to at most n_pts
    in all (fewer than 6 points over all shells: NaN). MapQ (qscores.py Qscore) takes a Saff-Kuijlaars spiral of n_pts,
    n_pts + 2, ... up to n_pts + 98 points per shell until at least n_pts are valid, keeps all the valid ones of that
    spiral, and drops a shell where 50 tries never reach n_pts. Means agree within 0.01, per atom r ~0.9
    (per residue against the wwPDB reports: module docstring). sigma 0.4 A as the
    wwPDB runs MapQ. All on vol's device: a point at radius r from its atom can only be closer to another atom less
    than 2 r away, so each atom's points are tested against its neighbours within 2 r_max (scipy's query_pairs) instead
    of a nearest-atom query per point; the correlations are masked sums over the points (no loop over atoms). Same
    scores as the per-atom loop to 1e-5 (5A1A in EMD-2984, 34k atoms: 0.14 vs 2.35 s).
    interp: how the map is read on the shells - "linear" (trilinear, as MapQ: Chimera's interpolated_values) or
    "cubic" (Catmull-Rom tricubic: per-atom Q 25-50 % steadier under sub-voxel shifts of the model, every Q ~0.02
    higher than MapQ's).
    Hydrogens (H, D) are neither scored (NaN) nor in the exclusion set, as MapQ: with riding H the heavy atoms' shells
    lost points near their H and every H's own Q pulled q_mean down (-0.052 on a test model)."""
    from scipy.spatial import cKDTree
    import torch.nn.functional as F
    el = np.char.upper(np.char.strip(np.asarray(m.element).astype(str)))
    heavy = ~np.isin(el, ("H", "D"))
    if not heavy.all():
        out = np.full(len(el), np.nan, np.float32)
        if heavy.any():
            out[heavy] = q_scores(vol, subset(m, heavy), apix, origin_a, sigma_a, r_max, n_r, n_pts, n_dir, interp)
        return out
    dev = vol.device
    _require_cube(vol, "q_scores")
    n = vol.shape[0]
    xyz = np.asarray(m.xyz, np.float64) - np.asarray(origin_a)[None]
    rs = np.linspace(0, r_max, n_r)
    i = np.arange(n_dir) + 0.5                                             # Fibonacci sphere directions
    z = 1 - 2 * i / n_dir
    rr = np.sqrt(1 - z * z)
    ph = np.pi * (1 + 5 ** 0.5) * i
    dirs = np.stack([rr * np.cos(ph), rr * np.sin(ph), z], 1)
    off = np.concatenate([np.zeros((1, 3))] + [r * dirs for r in rs[1:]])  # (P, 3): the centre, then the shells
    rad = np.concatenate([[0.0]] + [np.full(n_dir, r) for r in rs[1:]])
    na, P = len(xyz), len(off)
    if na == 0:
        return np.zeros(0, np.float32)
    # neighbours within 2 r_max, per atom (padded with the atom itself, which never counts: its distance is the radius)
    pairs = cKDTree(xyz).query_pairs(2 * r_max, output_type="ndarray").astype(np.int64).reshape(-1, 2)
    src = np.concatenate([pairs[:, 0], pairs[:, 1]])
    dst = np.concatenate([pairs[:, 1], pairs[:, 0]])
    o = np.argsort(src, kind="stable")
    src, dst = src[o], dst[o]
    cnt = np.bincount(src, minlength=na)
    nn = max(1, int(cnt.max()) if len(cnt) else 1)
    slot = np.arange(len(src)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    nbr = np.repeat(np.arange(na)[:, None], nn, 1)
    nbr[src, slot] = dst
    wd = gpu.wide(dev)                                                     # (float32 on MPS)
    X = torch.as_tensor(xyz, dtype=wd, device=dev)
    nbr_t = torch.as_tensor(nbr, device=dev)
    off_t = torch.as_tensor(off, dtype=wd, device=dev)          # (P, 3)
    r2 = (off_t * off_t).sum(1)                                            # (P,) squared distance to the own atom
    off32, lim32 = off_t.float(), (-0.19 * r2).float()
    centre = torch.as_tensor(rad == 0, device=dev)
    ref = torch.exp(-torch.as_tensor(rad, dtype=wd, device=dev) ** 2 / (2 * sigma_a ** 2))   # (P,)
    out = torch.full((na,), float("nan"), dtype=wd, device=dev)
    per = max(1, min(int(4e6 // P), int(2e7 // (P * nn))))
    v5 = vol[None, None].float()
    for a0 in range(0, na, per):
        a = torch.arange(a0, min(na, a0 + per), device=dev)
        # (k, P): no other atom within 0.9 r (MapQ): |p - y|^2 = r^2 + (|rel|^2 - 2 off.rel) >= 0.81 r^2, in float32 (the
        # largest array here, k x P x nn; float64 took 3/4 of the time on a CPU: 4.8 -> s at 4 threads, 33k atoms). A padding
        # slot (the atom itself, rel 0) gives 0 >= -0.19 r^2: never blocks, as before
        rel = (X[nbr_t[a]] - X[a][:, None]).float()                        # (k, nn, 3) neighbours from the atom
        e = torch.baddbmm((rel * rel).sum(-1)[:, None], off32.expand(len(a), -1, -1), rel.transpose(1, 2), alpha=-2)
        own = (e.amin(-1) >= lim32[None]) | centre[None]
        del rel, e
        p = X[a][:, None] + off_t[None]                                    # (k, P, 3) A
        if interp == "cubic":
            u = _cubic(vol.float(), p / apix).to(wd)
        else:
            g = ((p / apix + 0.5) / n * 2 - 1).float().reshape(1, 1, 1, -1, 3)   # voxel centres at index + 0.5
            u = F.grid_sample(v5, g, align_corners=False).reshape(len(a), P).to(wd)
        o = own.to(wd)
        sh = o[:, 1:].reshape(len(a), n_r - 1, n_dir)
        cs = sh.sum(2, keepdim=True)
        w = torch.cat([torch.full((len(a), 1), float(n_pts), dtype=wd, device=dev),
                       (sh * (cs.clamp(max=n_pts) / cs.clamp_min(1))).reshape(len(a), -1)], 1)
        c = w.sum(1)
        x = u - (u * w).sum(1, keepdim=True) / c.clamp_min(1e-12)[:, None]
        y = ref[None] - (ref[None] * w).sum(1, keepdim=True) / c.clamp_min(1e-12)[:, None]
        den = torch.sqrt((w * x * x).sum(1)) * torch.sqrt((w * y * y).sum(1))
        q = (w * x * y).sum(1) / den.clamp_min(1e-300)
        out[a] = torch.where((o.sum(1) >= 6) & (den > 0), q, float("nan"))
    return out.float().cpu().numpy()


def _solvent_level(x: torch.Tensor, mask: torch.Tensor) -> float:
    """The map's solvent level: the median of its voxels outside the model mask (mask 0). A masked FSC of a map with a
    solvent offset c carries c x the mask's own transform, which correlates with the model map's envelope at low
    frequency; subtracted, the solvent goes to 0 as in the model map. A model of one subunit in a map of many: the
    other subunits' density lies outside too, but solvent is most of the box and the median follows it."""
    out = x.reshape(-1)[mask.reshape(-1) <= 0]
    if out.numel() < 1000:
        return 0.0
    return float(out[::max(1, out.numel() // 4_000_000)].float().median())


def _cc_in(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> float:
    """Pearson correlation of x and y weighted by w (the soft model mask), about the weighted means: the correlation
    inside the mask - not over the whole box of masked maps, whose zeros outside inflate it, and not Phenix's
    CC_mask (report(): the model's structure factors cut at the resolution, voxels in its molecular mask)."""
    # Select in storage precision before promoting. The mask is usually
    # sparse and the weighted reductions still see the same FP64 values.
    if w.device.type == "mps":
        x, y, w = x.cpu(), y.cpu(), w.cpu()
    selected = torch.nonzero(w.reshape(-1) > 0).flatten()
    x, y, w = (gpu.exact(t.reshape(-1).index_select(0, selected)) for t in (x, y, w))
    del selected
    sw = w.sum()
    x = x - (w * x).sum() / sw
    y = y - (w * y).sum() / sw
    d = torch.sqrt((w * x * x).sum()) * torch.sqrt((w * y * y).sum())
    return float((w * x * y).sum() / d) if float(d) > 0 else float("nan")


def _on(x, dev) -> torch.Tensor:
    """A map (array or tensor) as float32 on dev; a tensor already there is not copied."""
    if torch.is_tensor(x):
        return x.to(device=dev, dtype=torch.float32)
    return torch.as_tensor(np.asarray(x, np.float32), device=dev)


def _require_cube(v, what: str) -> None:
    """The map arrays here are cubes (one n for every axis): the jobs' maps are (refinements; ImportMap and FitModel's
    map_path pad others with importmap._cube, moving the origin). A non-cubic array is refused, not misread."""
    if len(set(tuple(v.shape))) != 1:
        raise ValueError(f"modelval.{what}: the map is {tuple(v.shape)} (z, y, x), not a cube: pad it to one first "
                         "(importmap._cube keeps its origin right)")


def validate(vol, m: Model, apix: float, half1=None, half2=None, origin_a=(0.0, 0.0, 0.0), mask_radius_a: float = 3.0,
             work_half: int = 0, q: bool = True, log=print, q_interp: str = "linear", *,
             overwrite_halves: bool = False) -> dict:
    """Map (and half maps) vs model: FSC curves and crossings, FSC_work / FSC_free, Q-scores per atom and residue.
    work_half: the half map (1 / 2) the model was refined against, alone; 0: it was not (refined against the full map,
    or not known) - then FSC_work - FSC_free tests nothing (a model fitted to the full map's noise reads the same on
    both halves, checked with a model refined into the full map) and the summary says work_free_test "not tested"; the half maps
    are still compared with the model (curves half1_masked / half2_masked).
    Set overwrite_halves only for disposable tensor inputs. Validation can then
    subtract solvent levels in place. The full map is always preserved."""
    from .abinitio import fsc_maps
    t0 = time.perf_counter()
    n_alt = alternate_residues(m)
    m = one_conformer(m)                         # one position per atom (highest occupancy, then A)
    dev = _dev()
    v = _on(vol, dev)
    _require_cube(v, "validate")
    n = v.shape[0]
    box_a = n * apix
    mm = model_map(m, n, apix, origin_a, dev=dev)
    mask = model_mask(m, n, apix, origin_a, mask_radius_a, dev=dev)
    inside = ((m.xyz - np.asarray(origin_a)[None]) / apix)
    frac_in = float((((inside >= 0) & (inside < n)).all(1)).mean())
    solvent = _solvent_level(v, mask)
    vs = v - solvent                              # masked FSCs from the solvent level 0 (as the model map's)
    curves = dict(map_model=fsc_maps(v, mm).cpu().numpy(), map_model_masked=fsc_maps(vs * mask, mm * mask).cpu().numpy())
    del vs
    if half1 is not None and half2 is not None:
        hs = [_on(h, dev) for h in (half1, half2)]
        if overwrite_halves:
            # Separate tensors wrapping slices of one NumPy array can have
            # different storage pointers but still cover overlapping bytes.
            storage = [t.untyped_storage() for t in (v, *hs)]
            spans = sorted((s.data_ptr(), s.data_ptr() + s.nbytes()) for s in storage)
            if (not all(torch.is_tensor(h) and not h.requires_grad and h.is_contiguous() for h in (half1, half2))
                    or any(a[1] > b[0] for a, b in zip(spans, spans[1:]))):
                raise ValueError("overwrite_halves requires distinct, contiguous scratch tensors without gradients")
            for h in hs:
                h.sub_(_solvent_level(h, mask))
        else:
            hs = [h - _solvent_level(h, mask) for h in hs]
        if work_half in (1, 2):
            w, f_ = (hs[0], hs[1]) if work_half == 1 else (hs[1], hs[0])
            curves["work_masked"] = fsc_maps(w * mask, mm * mask).cpu().numpy()
            curves["free_masked"] = fsc_maps(f_ * mask, mm * mask).cpu().numpy()
            del w, f_
        else:
            curves["half1_masked"] = fsc_maps(hs[0] * mask, mm * mask).cpu().numpy()
            curves["half2_masked"] = fsc_maps(hs[1] * mask, mm * mask).cpu().numpy()
        fh = fsc_maps(hs[0] * mask, hs[1] * mask).cpu().numpy()
        curves["half_maps_masked"] = fh
        # the half maps' own resolution, independent of the model's fit: masked FSC corrected for the mask
        # (phase randomisation, as every refinement reports it), in the model mask
        from .abinitio import corrected_masked_fsc
        curves["half_maps_corrected"] = np.asarray(corrected_masked_fsc(hs[0], hs[1], mask).cpu().numpy())
        # the full map's expected correlation with the truth from the half maps' FSC (Rosenthal & Henderson 2003) -
        # the corrected curve: the uncorrected FSC in the tight model mask carries the mask's own correlation (halves
        # band-limited at 6 A under noise: 0.95 - 0.66 past 6 A, an expected curve of 0.99 - 0.89 there; EMD-7041 / 6B3Q:
        # its 0.5 crossing 3.61 A uncorrected, 4.35 A corrected, the deposited model's 4.04 A between them)
        fcor = np.nan_to_num(curves["half_maps_corrected"], nan=0.0)
        curves["expected_map_model"] = np.sqrt(np.clip(2 * fcor / (1 + fcor), 0, 1))
    heavy = int((~np.isin(np.char.upper(np.asarray(m.element).astype(str)), ("H", "D"))).sum())
    summ = dict(atoms=int(len(m)), heavy_atoms=heavy, atoms_in_box=round(frac_in, 4), box=n, apix=round(apix, 4),
                mask_radius_a=mask_radius_a, mask_fraction=round(float(mask.mean()), 4))
    if n_alt:
        summ["alternate_conformers"] = n_alt        # residues with several: validated in one (one_conformer)
    unk = unknown_elements(m.element)
    if unk:
        summ["unknown_elements"] = unk
    for k, c in curves.items():
        if k in ("expected_map_model", "half_maps_corrected"):
            continue
        cross = resolution_from_fsc if k == "half_maps_masked" else model_crossing
        summ[f"{k}_0.5_a"] = round(cross(c, box_a, 0.5), 2)
        summ[f"{k}_0.143_a"] = round(cross(c, box_a, 0.143), 2)
    if "half_maps_corrected" in curves:
        summ["half_maps_corrected_0.143_a"] = round(resolution_from_fsc(curves["half_maps_corrected"], box_a, 0.143), 2)
    cc = _cc_in(v, mm, mask)
    summ.update(cc_model_mask=round(cc, 4), solvent_level=round(solvent, 6))
    if "work_masked" in curves:
        # the band ends at the half maps' corrected resolution: the uncorrected masked FSC of a tight model mask stays
        # high to Nyquist (mask correlation), and averaging work - free over shells without signal shrinks it by an
        # amount that depends on each case's box and pixel size
        # (from the unrounded value: resolution_from_fsc gives box_a / shell, so the shell comes back exactly)
        band_a = resolution_from_fsc(curves.get("half_maps_corrected", curves["half_maps_masked"]), box_a, 0.143)
        k_hi = max(1, min(int(round(box_a / band_a)), int(box_a / (2 * apix))))
        d = curves["work_masked"][1:k_hi + 1] - curves["free_masked"][1:k_hi + 1]
        summ["work_minus_free_mean"] = round(float(d.mean()), 4)
        summ["work_free_band_a"] = round(float(box_a / k_hi), 2)
        summ["work_minus_free_limit"] = round(work_free_limit(summ["work_free_band_a"]), 4)
        summ.update(work_free_test="tested", work_half=int(work_half))
    elif half1 is not None and half2 is not None:
        summ["work_free_test"] = "not tested"
        summ["work_free_note"] = ("FSC_work - FSC_free not tested: the model was not refined against one half map "
                                  "alone (a model refined against the full map reads the same on both halves)")
    per_atom = per_res = None
    if q:
        qa = q_scores(v, m, apix, origin_a, interp=q_interp)
        res_id = m.residues()
        uniq, inv = np.unique(res_id, return_inverse=True)
        ok = np.isfinite(qa)
        qs = np.bincount(inv[ok], weights=qa[ok], minlength=len(uniq))
        cnt = np.bincount(inv[ok], minlength=len(uniq))
        qr = np.where(cnt > 0, qs / np.maximum(cnt, 1), np.nan)
        per_atom, per_res = qa, (uniq, qr)
        summ.update(q_mean=round(float(np.nanmean(qa)), 4), q_residue_median=round(float(np.nanmedian(qr)), 4),
                    residues=int(len(uniq)), residues_q_below_0_3=int(np.sum(qr < 0.3)))
    summ["seconds"] = round(time.perf_counter() - t0, 1)
    log(f"[modelval] {len(m):,} atoms: map vs model FSC 0.5 at {summ['map_model_masked_0.5_a']} A (masked), "
        f"CC in the soft model mask (unfiltered model map) {cc:.3f}" + (f", Q mean {summ['q_mean']:.3f}" if q else "")
        + (f"; work - free {summ['work_minus_free_mean']:+.3f}" if "work_minus_free_mean" in summ else ""))
    return dict(summary=summ, curves=curves, model_map=mm, mask=mask, q_atom=per_atom, q_residue=per_res, box_a=box_a)


# ------------------------------------------------------------------------------------- map-model CC (Afonine et al. 2018)
# phenix.map_model_cc's CC_mask / volume / peaks / box definitions (molecular_mask, model_box) on this module's model
# map with its blur taken out and its structure factors cut hard at the resolution (cc_model_map) - the model's own
# five-Gaussian electron factors, not Phenix's, so the numbers are close to Phenix's and not identical. Before the
# molecular mask and the hard cut, the CCs used the atom-radius region and a raised-cosine low-pass (reports without
# cc_mask_atom_radius: cc_definition; those were measured against Phenix's).
# the resolutions the expected Q-score is known over: Pintilie et al. 2020 fitted Q against resolution on 55 protein
# maps of 1.54 - 5 A (their Table 1; Q "drops toward 0 at ~6-7 A"); MapQ's sigma-0.4 cubic gives no range, and past
# 5 A it flattens (0.15 at 8 A, 0.14 at 10 A) and turns negative past 13.6 A - a model graded on it there reads "as
# expected" whatever it is.
EXPECTED_Q_RANGE = (1.5, 5.0)


def expected_q(res_a: float) -> float:
    """Q-score expected of a well-fitted model at this resolution, at the sigma q_scores uses (0.4 A, as the wwPDB
    reports): MapQ's ExpectedQScore "Q_peak" for sigma 0.4 (qscores.py, Pintilie et al.; -0.0016 res^3 + 0.0434 res^2
    - 0.3956 res + 1.3366 + 0.024). Pintilie 2020's sigma-0.6 line (1.1192 - 0.1775 res) lies 0.02 - 0.06 above
    this at 2.5 - 3.5 A and would grade a model at the EMDB peak as below expectation. One line for every residue kind (MapQ
    writes Q_peak per chain whatever its kind). The resolution is clamped to EXPECTED_Q_RANGE (1.5 - 5 A: 0.268 at
    5 A and coarser); grade with it only inside that range (q_expected_graded)."""
    x = min(max(float(res_a), EXPECTED_Q_RANGE[0]), EXPECTED_Q_RANGE[1])
    return round(-0.0016 * x ** 3 + 0.0434 * x ** 2 - 0.3956 * x + 1.3366 + 0.024, 3)


def q_expected_graded(res_a) -> float | None:
    """expected_q where a model can be graded on it (res_a within EXPECTED_Q_RANGE), else None."""
    if res_a is None or not np.isfinite(res_a) or not (EXPECTED_Q_RANGE[0] <= float(res_a) <= EXPECTED_Q_RANGE[1]):
        return None
    return expected_q(res_a)


def atom_radius(res_a: float, b_mean: float) -> float:
    """The mask radius around atoms for CC_mask, as phenix.map_model_cc picks it when none is given (Afonine et al.
    2018): the larger of the resolution and the radius of a carbon atom's image at that resolution and the model's mean
    B (its first minimum), within 3 .. 10 A."""
    a, b = SCATTERING["C"]
    s = np.linspace(1e-4, 1.0 / res_a, 400)                    # 1/A (s = 1/d)
    f = sum(ai * np.exp(-bi * (s / 2) ** 2) for ai, bi in zip(a, b)) * np.exp(-max(b_mean, 0) * s * s / 4)
    r = np.linspace(0.05, max(15.0, res_a), 600)
    img = getattr(np, "trapezoid", None) or np.trapz
    img = img(4 * np.pi * s[None] ** 2 * f[None] * np.sinc(2 * s[None] * r[:, None]), s, axis=1)
    d = np.diff(img)
    k = int(np.argmax(d >= 0)) if np.any(d >= 0) else len(r) - 1
    return float(np.clip(max(res_a, r[k]), 3.0, 10.0))


NEAR_PAIRS = int(2e7)           # (atom, cube voxel) pairs per chunk of _near_chunks when memory allows
NEAR_PAIR_BYTES = 32            # device bytes per pair at a chunk's peak (distances, flags, int64 indices, the keys and
                                # their sort with groups); a chunk takes at most half of the free memory


def _near_pairs(dev) -> int:
    """(atom, cube voxel) pairs per chunk of _near_chunks on dev: NEAR_PAIRS, fewer when half the memory free there
    (engine.gpu_free; the host's on the CPU) holds fewer (a 0.385 A/px map at an atom radius of 10 A: 149k voxels per
    atom's cube)."""
    from . import engine
    free = engine.gpu_free(dev) if gpu.is_gpu(dev) else engine._host_available()
    return int(max(1, min(NEAR_PAIRS, 0.5 * free / NEAR_PAIR_BYTES)))


def _near_cube(p: torch.Tensor, o: torch.Tensor, n: int, r2: float):
    """The cube about each atom p (m x 3 voxel coordinates): (lin, ok) - each cube voxel's linear index and whether it is
    in the grid within sqrt(r2) of the atom, (m, z, y, x) each."""
    base = torch.round(p).long()
    f = base.float() - p                                            # (exact: |round(p) - p| <= 0.5)
    ia = base[:, None, :] + o[None, :, None]                        # (m, L, 3) voxel per axis
    d2 = (o.float()[None, :, None] + f[:, None, :]) ** 2            # (m, L, 3)
    ib = (ia >= 0) & (ia < n)
    dd = (d2[:, None, None, :, 0] + d2[:, None, :, None, 1]) + d2[:, :, None, None, 2]   # (m, z, y, x)
    ok = dd <= r2
    del dd
    ok &= ib[:, :, None, None, 2] & ib[:, None, :, None, 1] & ib[:, None, None, :, 0]
    lin = (ia[:, :, None, None, 2] * n + ia[:, None, :, None, 1]) * n + ia[:, None, None, :, 0]
    return lin, ok


def _near_chunks(xyz_vox: torch.Tensor, n: int, radius_vox: float, groups: torch.Tensor | None = None):
    """The work of _near_atoms chunk by chunk (memory bounded by the chunk, not the model: a 122k-atom model at an atom
    radius of 8 A has 360M (atom, voxel) pairs; a chunk's (atom, cube voxel) pairs: _near_pairs, from the free memory).
    Without groups: per chunk the linear indices of the voxels within radius of its atoms, each atom's own once (an
    atom's voxels are distinct; two atoms' may coincide). With groups (one id per atom): the atoms taken in group order,
    a chunk never splitting a group smaller than a chunk, and per chunk its unique keys group * n^3 + voxel in increasing
    order - disjoint, and the chunks follow each other in key order. A group larger than a chunk is made in pieces, its
    voxels marked in an n^3 grid of flags and read back in slices of the grid (several chunks of that one group), so
    that the keys are the same whatever the chunk size.
    The cube about each atom is separable: per axis the offset from the atom (offset + (round(p) - p): the same float32
    value as (round(p) + offset) - p, both one rounding of one real), squared, summed x + y + z as before, so the voxels
    are exactly the ones an (atom, offset, axis) array gave, at a fraction of its time and memory."""
    dev = xyz_vox.device
    h = int(math.ceil(radius_vox))
    o = torch.arange(-h, h + 1, device=dev)
    L = len(o)
    N = len(xyz_vox)
    per = max(1, _near_pairs(dev) // L ** 3) if N else 1
    r2 = radius_vox ** 2
    if groups is not None:
        groups = groups.long()                  # (keys group * n^3 + voxel: int64)
        order = torch.argsort(groups, stable=True)
        gs = groups[order]
        starts = torch.cat([torch.zeros(1, dtype=torch.long, device=dev),
                            torch.nonzero(gs[1:] != gs[:-1]).flatten() + 1]).cpu().numpy() if N else np.zeros(0, np.int64)
    i = 0
    while i < N:
        if groups is None:
            j = min(N, i + per)
            lin, ok = _near_cube(xyz_vox[i:j], o, n, r2)
            yield lin[ok]
            i = j
            continue
        j = i + per
        big = False
        if j >= N:
            j = N
        else:                                   # back to the start of the group at j; a group longer than a chunk: whole
            k = int(np.searchsorted(starts, j, side="right")) - 1
            big = not starts[k] > i
            j = int(starts[k]) if not big else (int(starts[k + 1]) if k + 1 < len(starts) else N)
        sel = order[i:j]
        if big:                                 # (one group: its pieces' voxels marked, read back in increasing order
            mark = torch.zeros(n ** 3, dtype=torch.bool, device=dev)    # in slices of the grid of a chunk's size)
            for a in range(0, len(sel), per):
                lin, ok = _near_cube(xyz_vox[sel[a:a + per]], o, n, r2)
                mark[lin[ok]] = True
                del lin, ok
            g0, step = groups[sel[0]] * (n ** 3), per * L ** 3
            for a in range(0, n ** 3, step):
                vx = torch.nonzero(mark[a:a + step]).flatten()
                if len(vx):
                    yield g0 + a + vx
            del mark
        else:
            lin, ok = _near_cube(xyz_vox[sel], o, n, r2)
            g = groups[sel][:, None, None, None].expand_as(lin)
            yield torch.unique(g[ok] * (n ** 3) + lin[ok])
        i = j


def _near_atoms(xyz_vox: torch.Tensor, n: int, radius_vox: float, groups: torch.Tensor | None = None):
    """Voxels within radius of the atoms (voxel coordinates x, y, z on vol's device): unique linear indices, and with
    groups (one id per atom) the (group, voxel) pairs, each pair once (sorted by group, then voxel)."""
    dev = xyz_vox.device
    if groups is None:
        out, held, mark = [], 0, None           # (the chunks' voxels, marked in an n^3 grid of flags once they would
        for v in _near_chunks(xyz_vox, n, radius_vox):      # take more memory than it)
            if mark is None:
                out.append(torch.unique(v))
                held += len(out[-1])
                if 8 * held <= n ** 3:
                    continue
                mark = torch.zeros(n ** 3, dtype=torch.bool, device=dev)
                for u in out:
                    mark[u] = True
                out = []
            else:
                mark[v] = True
        if mark is not None:
            return torch.nonzero(mark).flatten()
        return torch.unique(torch.cat(out)) if out else torch.zeros(0, dtype=torch.long, device=dev)
    out = list(_near_chunks(xyz_vox, n, radius_vox, groups))   # (disjoint and in key order: no unique of the whole)
    allv = torch.cat(out) if out else torch.zeros(0, dtype=torch.long, device=dev)
    return allv // (n ** 3), allv % (n ** 3)


def _near_group_cc(vf: torch.Tensor, mf: torch.Tensor, xyz_vox: torch.Tensor, n: int, radius_vox: float,
                   groups, n_groups: int) -> np.ndarray:
    """Pearson correlation of the flat maps vf, mf within each group's voxels (the (group, voxel) pairs of
    _near_atoms(xyz_vox, n, radius_vox, groups)), its sums taken chunk by chunk (_near_chunks): the pairs are never all
    held (a chain's at a fine sampling: billions of bytes). NaN for a group of fewer than 3 voxels."""
    g = torch.as_tensor(groups, device=vf.device).long()
    acc = None
    for key in _near_chunks(xyz_vox, n, radius_vox, g):
        gr, vx = key // (n ** 3), key % (n ** 3)
        acc = _group_sums(gr, vf[vx], mf[vx], int(n_groups), acc)
    if acc is None:
        acc = _group_sums(torch.zeros(0, dtype=torch.long, device=vf.device), vf[:0], mf[:0], int(n_groups))
    return _cc_of_sums(acc)


def _pearson(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = gpu.exact(x), gpu.exact(y)                 # (float64; on the CPU for MPS)
    x = x - x.mean()
    y = y - y.mean()
    d = torch.sqrt((x * x).sum()) * torch.sqrt((y * y).sum())
    return float((x * y).sum() / d) if float(d) > 0 else float("nan")


def _group_sums(g: torch.Tensor, x: torch.Tensor, y: torch.Tensor, n_groups: int, acc: list | None = None) -> list:
    """Per group count, sum x, y, x^2, y^2, xy (float64) of the samples (group ids g), added to acc when given."""
    xd = gpu.exact_device(x)                          # (float64 sums: on the CPU for MPS)
    x, y, g = x.to(xd), y.to(xd), g.to(xd)
    if acc is None:
        acc = [torch.zeros(n_groups, dtype=torch.float64, device=xd) for _ in range(6)]
    for a, v in zip(acc, (torch.ones_like(x), x, y, x * x, y * y, x * y)):    # (products in x's precision, as before)
        a.index_add_(0, g, v.double())
    return acc


def _cc_of_sums(acc: list) -> np.ndarray:
    c, sx, sy, sxx, syy, sxy = acc
    cov = sxy - sx * sy / c.clamp_min(1)
    vx, vy = sxx - sx * sx / c.clamp_min(1), syy - sy * sy / c.clamp_min(1)
    cc = cov / (torch.sqrt(vx.clamp_min(0)) * torch.sqrt(vy.clamp_min(0))).clamp_min(1e-150)
    return torch.where(c >= 3, cc, torch.full_like(cc, float("nan"))).cpu().numpy()


# van der Waals radii (A) of the molecular mask behind CC_mask: the values of the cctbx element table that
# phenix.map_model_cc's mask reads (mostly Bondi 1964); other elements 1.8
MASK_VDW = {"H": 1.20, "D": 1.20, "C": 1.775, "N": 1.50, "O": 1.45, "F": 1.47, "NA": 2.27, "MG": 1.73, "P": 1.90,
            "S": 1.80, "CL": 1.75, "K": 2.75, "CA": 1.95, "MN": 1.19, "FE": 1.26, "CO": 1.13, "NI": 1.63, "CU": 1.40,
            "ZN": 1.39, "SE": 1.90, "BR": 1.85, "I": 1.98, "B": 1.75}
MASK_SOLVENT_A = 1.1            # probe radius added to every van der Waals radius
MASK_SHRINK_A = 0.9             # then voxels within this distance of a voxel outside are taken out
BOX_CUSHION_A = 5.0             # CC_box / CC_volume / CC_peaks: the model's bounding box widened by this


def molecular_mask(xyz_vox: torch.Tensor, element, n: int, apix: float, solvent_a: float = MASK_SOLVENT_A,
                   shrink_a: float = MASK_SHRINK_A) -> torch.Tensor:
    """The molecular (bulk-solvent) mask of a model on an n^3 grid as the overall CC_mask uses it (Jiang & Brunger
    1994; Afonine et al. 2018): voxels within r_vdW + solvent_a of an atom's centre, then shrunk - a voxel stays when
    no voxel outside lies within shrink_a of it. Linear indices (x fastest), on xyz_vox's device."""
    dev = xyz_vox.device
    if not len(xyz_vox):
        return torch.zeros(0, dtype=torch.long, device=dev)
    el = np.char.upper(np.asarray(element).astype(str))
    rad = np.array([MASK_VDW.get(e, 1.8) for e in el]) + solvent_a
    marg = int(math.ceil((rad.max() + shrink_a) / apix)) + 2
    lo = torch.clamp(torch.floor(xyz_vox.min(0).values).long() - marg, 0, n - 1)
    hi = torch.clamp(torch.ceil(xyz_vox.max(0).values).long() + marg + 1, 1, n)
    sub = (hi - lo).tolist()                                     # x, y, z
    nb = int(max(sub))
    p = xyz_vox - lo[None].float()
    ex = torch.zeros(sub[2], sub[1], sub[0], dtype=torch.bool, device=dev)
    for r in np.unique(rad):
        sel = torch.as_tensor(np.flatnonzero(rad == r), device=dev)
        lin = _near_atoms(p[sel], nb, float(r) / apix)           # (indices into an nb^3 cube)
        z, rem = lin // (nb * nb), lin % (nb * nb)
        y, x = rem // nb, rem % nb
        ok = (x < sub[0]) & (y < sub[1]) & (z < sub[2])
        ex[z[ok], y[ok], x[ok]] = True
    # shrink: a voxel with an outside voxel at offset o, |o| apix <= shrink_a, goes (the array's own edge is not outside)
    h = int(math.floor(shrink_a / apix))
    out = ~ex
    near_out = torch.zeros_like(ex)
    for dz in range(-h, h + 1):
        for dy in range(-h, h + 1):
            for dx in range(-h, h + 1):
                if (dx * dx + dy * dy + dz * dz) * apix * apix > shrink_a * shrink_a or (dx, dy, dz) == (0, 0, 0):
                    continue
                src = out[max(dz, 0):sub[2] + min(dz, 0), max(dy, 0):sub[1] + min(dy, 0), max(dx, 0):sub[0] + min(dx, 0)]
                near_out[max(-dz, 0):sub[2] + min(-dz, 0), max(-dy, 0):sub[1] + min(-dy, 0),
                         max(-dx, 0):sub[0] + min(-dx, 0)] |= src
    z, y, x = torch.nonzero(ex & ~near_out, as_tuple=True)
    return ((z + lo[2]) * n + (y + lo[1])) * n + (x + lo[0])


def model_box(xyz_vox: torch.Tensor, n: int, apix: float, cushion_a: float = BOX_CUSHION_A) -> torch.Tensor:
    """Linear indices of the voxels in the model's bounding box widened by cushion_a, within the n^3 grid: the region
    of CC_box, CC_volume and CC_peaks (phenix.map_model_cc boxes the map around the model first)."""
    dev = xyz_vox.device
    if not len(xyz_vox):
        return torch.arange(n ** 3, device=dev)
    c = cushion_a / apix
    lo = torch.clamp(torch.floor(xyz_vox.min(0).values - c).long(), 0, n - 1).tolist()
    hi = torch.clamp(torch.ceil(xyz_vox.max(0).values + c).long() + 1, 1, n).tolist()
    ax = [torch.arange(a, b, device=dev) for a, b in zip(lo, hi)]  # x, y, z
    return ((ax[2][:, None, None] * n + ax[1][None, :, None]) * n + ax[0][None, None, :]).reshape(-1)


def cc_model_map(mm: torch.Tensor, apix: float, res_a: float, b_add: float | None = None) -> torch.Tensor:
    """The model map the CCs compare with the map: model_map's (blurred by b_add, None = model_map's default) with the
    blur taken out and every structure factor beyond 1 / res_a set to zero - the model's own structure factors cut
    sharply at the resolution (Afonine et al. 2018)."""
    from .maputil import kgrid3
    n = mm.shape[0]
    b0 = 10.0 * apix * apix if b_add is None else b_add
    k = kgrid3(n, mm.device) / (n * apix)                         # 1/A
    w = torch.where(k < 1.0 / res_a, torch.exp(b0 * k * k / 4), torch.zeros_like(k))
    return torch.fft.irfftn(torch.fft.rfftn(mm) * w, s=mm.shape)


def map_model_cc(v: torch.Tensor, mm: torch.Tensor, xyz_vox: torch.Tensor, apix: float, res_a: float, b_mean: float,
                 res_of_atom: np.ndarray, chain_of_atom: np.ndarray, n_res: int, n_chain: int,
                 element=None) -> dict:
    """The map-model correlations of Afonine et al. 2018 (phenix.map_model_cc), mm = the model map at the map's
    resolution (cc_model_map). With element (one per atom): CC_mask in the model's molecular mask (molecular_mask:
    van der Waals radii + 1.1 A, shrunk by 0.9 A), CC_volume (the N voxels where the model map is highest, N = the
    mask's count), CC_peaks (the union of the N highest voxels of each map) and CC_box (every voxel) in the model's box
    with a 5 A cushion (model_box). cc_mask_atom_radius: the CC in the voxels within the atom radius (atom_radius,
    3 - 10 A) of an atom - the region per residue and per chain (residue_cc, chain_cc) and, without element, of
    CC_mask itself, with CC_volume / CC_peaks / CC_box over the whole grid."""
    n = v.shape[0]
    r = atom_radius(res_a, b_mean)
    rv = r / apix
    vf, mf = v.reshape(-1), mm.reshape(-1)
    near = _near_atoms(xyz_vox, n, rv)
    out = dict(atom_radius_a=round(r, 2), cc_mask_atom_radius=_pearson(vf[near], mf[near]))
    if element is not None:
        inside = molecular_mask(xyz_vox, element, n, apix)
        region = model_box(xyz_vox, n, apix)
        out["mask_voxels"] = int(len(inside))
        out["cc_mask"] = _pearson(vf[inside], mf[inside])
    else:
        inside, region = near, None
        out["cc_mask"] = out["cc_mask_atom_radius"]
    vb, mb = (vf, mf) if region is None else (vf[region], mf[region])
    N = int(min(len(inside), len(vb)))
    if N > 3:
        top_m = torch.topk(mb, N).indices
        out["cc_volume"] = _pearson(vb[top_m], mb[top_m])
        top_v = torch.topk(vb, N).indices
        u = torch.unique(torch.cat([top_m, top_v]))
        out["cc_peaks"] = _pearson(vb[u], mb[u])
    out["cc_box"] = _pearson(vb, mb)
    out["residue_cc"] = _near_group_cc(vf, mf, xyz_vox, n, rv, res_of_atom, n_res)
    out["chain_cc"] = _near_group_cc(vf, mf, xyz_vox, n, rv, chain_of_atom, n_chain)
    return out


def volume_contour(v: torch.Tensor, m: Model, apix: float, xyz_vox: torch.Tensor | None = None) -> float:
    """The level at which the map encloses the model's volume (protein 1.23 A^3 per Da, its heavy atoms' mass) in the
    model's neighbourhood (voxels within 8 A of an atom): the 'recommended contour' when none is known. Local, so that
    a model of one subunit in a map of many gets the level of its own density."""
    mass = {"C": 12.0, "N": 14.0, "O": 16.0, "S": 32.1, "P": 31.0, "SE": 79.0}
    el = np.asarray(m.element).astype(str)
    da = float(sum(mass.get(e, 12.0) for e in el if e not in ("H", "D")) + 1.0 * np.sum(~np.isin(el, ("H", "D"))))
    nv = max(1, round(1.23 * da / apix ** 3))
    vals = v.reshape(-1)
    if xyz_vox is not None:
        step = max(1, len(xyz_vox) // 6000)              # (an 8 A neighbourhood: every k-th atom is enough)
        near = _near_atoms(xyz_vox[::step], v.shape[0], 8.0 / apix)
        if len(near) > nv:
            vals = vals[near]
    return float(torch.topk(vals, int(min(vals.numel() - 1, nv))).values[-1])


def sample_at(vol: torch.Tensor, xyz_vox: torch.Tensor) -> np.ndarray:
    """Trilinear values of vol at voxel coordinates (x, y, z; voxel i at i)."""
    n = vol.shape[0]
    g = ((xyz_vox.float() + 0.5) / n * 2 - 1).reshape(1, 1, 1, -1, 3)
    return F.grid_sample(vol[None, None].float(), g, align_corners=False).reshape(-1).cpu().numpy()


class _Skip(Exception):
    pass


def report(vol, m: Model, apix: float, origin_a=(0.0, 0.0, 0.0), half1=None, half2=None, res_a: float = 0.0,
           work_half: int = 0, mask_radius_a: float = 3.0, q: bool = True, localres=None, contour: float | None = None,
           geometry: bool = True, log=print, q_interp: str = "linear", stated_res_a: float = 0.0, ccd=None,
           plddt=None, all_atom: bool = True) -> dict:
    """validate() plus map-model CCs by Phenix's definitions (CC_mask, volume, peaks, box; overall, per chain, per residue), atom inclusion at the contour,
    B-factor vs local resolution and the model's own geometry (modelgeom). The map's resolution (model map, CC atom
    radius, expected Q) is res_a when given (> 0), else stated_res_a (the map job's own: its half maps' FSC 0.143 in
    its solvent mask), else the half maps' corrected FSC 0.143 in the model mask (an imported map with halves and no
    resolution; 6CVM / EMD-7770 1.94 A vs EMDB 1.9, 6YWE in a Refine3D map 4.81 A vs its own 4.44: the tight model
    mask reads coarser), else none: then nothing is graded against a resolution (summary
    `resolution_source` "none", `grading`), and the CCs are computed at the masked map-model FSC 0.5 crossing
    (`cc_resolution_a`) - never that crossing as the map's resolution, which would grade the model by its own fit.
    With geometry, MolProbity's all-atom clashscore too (modelh: hydrogens placed as Reduce, contacts as
    Probe; ccd: residue name -> its CCD file, for ligand hydrogens). Returns validate()'s dict + summary keys, residues (a
    table: one list per column), chains, worst (the worst residues), per-atom values for the viewer, contacts (the
    worst all-atom clashes). Low-density stretches (lowdensity.py: backbone density under 0.2 of the model's
    median above the solvent level, runs of >= 5 residues; nothing removed): r["low_density"] = stretches with mean
    density, Q and pLDDT (plddt: {"chain:number": pLDDT} of a predicted model), per-chain shares and the possible-
    misplacement flag; residue columns dens_rel / low_density; summary counts."""
    from . import modelgeom
    t0 = time.perf_counter()
    n_alt = alternate_residues(m)
    m_all = m                                    # (every conformer: MolProbity's clashscore counts them all)
    m = one_conformer(m)                         # per-atom outputs follow the conformer validated
    dev = _dev()
    v = _on(vol, dev)                            # once: validate() takes the tensor as it is
    r = validate(v, m, apix, half1, half2, origin_a, mask_radius_a, work_half, q, log=log, q_interp=q_interp)
    if n_alt:
        r["summary"]["alternate_conformers"] = n_alt
    summ = r["summary"]
    n = v.shape[0]
    hres = summ.get("half_maps_corrected_0.143_a")
    if res_a and res_a > 0:
        res, src_ = float(res_a), "given"
    elif stated_res_a and stated_res_a > 0:          # the map job's own half-map FSC 0.143 (its solvent mask)
        res, src_ = float(stated_res_a), "map job"
    elif hres is not None and np.isfinite(hres) and hres > 0:
        res, src_ = float(hres), "half maps (corrected FSC 0.143, model mask)"
    else:
        res, src_ = None, "none"
    if res is not None:
        res = max(res, 2 * apix)
        summ["resolution_a"] = round(res, 2)
        cres = res
    else:
        summ["resolution_a"] = None
        cres = max(float(summ.get("map_model_masked_0.5_a") or 4.0), 2 * apix)
        summ["grading"] = ("not graded: no resolution (none given, no half maps, none stated by the map job); the "
                           f"CCs are at the map-model FSC 0.5 crossing {cres:.2f} A, which measures the model's own fit")
    summ.update(resolution_source=src_, cc_resolution_a=round(cres, 2))
    xyz_vox = torch.as_tensor((m.xyz - np.asarray(origin_a)[None]) / apix, dtype=torch.float32, device=dev)
    rr = modelgeom.residues(m)
    nres = len(rr["start"])
    chains = list(dict.fromkeys(rr["chain"].astype(str)))
    ch_id = {c: i for i, c in enumerate(chains)}
    chain_of_atom = np.array([ch_id[str(c)] for c in m.chain.astype(str)], np.int64)
    mm_res = cc_model_map(r["model_map"], apix, cres)          # (validate's model map: model_map's default blur)
    b_mean = float(np.mean(m.b)) if len(m) else 30.0
    # a chain's CC: its residues' atoms without its waters (phenix.map_model_cc lists a chain's waters as a chain of
    # their own; the row's residue count, Q and inclusion leave them out too) - the waters are one more group
    wat_atom = np.isin(m.resname.astype(str), modelgeom.WATER)
    cc = map_model_cc(v, mm_res, xyz_vox, apix, cres, b_mean, rr["atom_res"],
                      np.where(wat_atom, len(chains), chain_of_atom), nres, len(chains) + 1, element=m.element)
    cc["chain_cc"] = cc["chain_cc"][:len(chains)]
    summ.update(atom_radius_a=cc["atom_radius_a"], cc_mask_voxels=cc.get("mask_voxels"),
                **{k: round(float(cc[k]), 4) for k in ("cc_mask", "cc_volume", "cc_peaks", "cc_box",
                                                       "cc_mask_atom_radius") if k in cc})
    # Q per residue in file order (validate's are per unique key)
    qa = r["q_atom"]
    q_res = np.full(nres, np.nan)
    if qa is not None:
        ok = np.isfinite(qa)
        s_ = np.bincount(rr["atom_res"][ok], weights=qa[ok], minlength=nres)
        c_ = np.bincount(rr["atom_res"][ok], minlength=nres)
        q_res = np.where(c_ > 0, s_ / np.maximum(c_, 1), np.nan)
        qe = q_expected_graded(res)
        if qe is not None:
            summ["q_expected"] = qe
        elif res is not None:
            summ["q_grading"] = (f"Q not graded: the expected Q-score is known for {EXPECTED_Q_RANGE[0]:g} - "
                                 f"{EXPECTED_Q_RANGE[1]:g} A maps, this one is {res:.2f} A")
        poly = ~np.isin(m.resname.astype(str), modelgeom.WATER) & np.isfinite(qa)
        if poly.any():                                   # (waters left out of the mean)
            summ["q_mean"] = round(float(np.mean(qa[poly])), 4)
    # atom inclusion
    lev = float(contour) if contour is not None else volume_contour(v, m, apix, xyz_vox)
    vals = sample_at(v, xyz_vox)
    inside_box = ((xyz_vox >= 0) & (xyz_vox <= n - 1)).all(1).cpu().numpy()
    bbm = np.isin(m.name.astype(str), ("N", "CA", "C", "O"))
    inc = (vals >= lev) & inside_box
    nw = ~np.isin(m.resname.astype(str), modelgeom.WATER) & ~np.isin(m.element.astype(str), ("H", "D"))
    summ.update(contour=round(lev, 5), contour_source="given" if contour is not None else "model volume",
                atom_inclusion=round(float(inc[nw].mean()), 4) if nw.any() else None,
                backbone_inclusion=round(float(inc[bbm & nw].mean()), 4) if (bbm & nw).any() else None)
    # per residue: its heavy atoms, as the model's share above and as the wwPDB report's residue_inclusion (a model
    # with hydrogens: counting them, most below the contour, read a residue far lower than the report does)
    hv_ = ~np.isin(np.char.upper(m.element.astype(str)), ("H", "D"))
    inc_res = np.bincount(rr["atom_res"][hv_], weights=inc[hv_].astype(float), minlength=nres) / np.maximum(
        np.bincount(rr["atom_res"][hv_], minlength=nres), 1)
    b_res = np.bincount(rr["atom_res"], weights=m.b.astype(float), minlength=nres) / np.maximum(
        np.bincount(rr["atom_res"], minlength=nres), 1)
    lr_res = None
    if localres is not None:
        lr = torch.as_tensor(np.asarray(localres, np.float32), device=dev)
        if lr.shape == v.shape:
            lv = sample_at(lr, xyz_vox)
            lr_res = np.bincount(rr["atom_res"], weights=lv, minlength=nres) / np.maximum(
                np.bincount(rr["atom_res"], minlength=nres), 1)
            from scipy.stats import spearmanr
            okr = np.isfinite(lr_res) & (lr_res > 0)
            if okr.sum() > 5:
                rho = spearmanr(b_res[okr], lr_res[okr]).correlation
                summ.update(b_localres_spearman=round(float(rho), 3),
                            localres_median_a=round(float(np.median(lr_res[okr])), 2))
    # clashes: MolProbity's all-atom clashscore (modelgeom.clashes); a quick report (all_atom off) has heavy-atom
    # contacts instead, said by clash_kind and never shown as a clashscore
    geo = modelgeom.geometry(m, clash="all-atom" if all_atom else "heavy", ccd=ccd) if geometry else None
    if geometry:
        try:                                                   # ligands against their dictionary (ligand_geometry)
            lg = ligand_geometry(m, ccd)
            if lg:
                summ["ligand_geometry"] = lg
        except Exception as ex:                                # noqa: BLE001 - the rest of the report stands
            log(f"[modelval] ligand geometry: {type(ex).__name__}: {ex}")
    sc = None
    if geo is not None:
        summ.update(geo["summary"])
        if n_alt and geo["clash"]["kind"] == "all-atom":       # the residue table: the conformer validated; the score:
            try:                                               # every conformer, as MolProbity counts a deposited model
                ca = modelgeom.clashes(m_all, modelgeom.residues(m_all), ccd=ccd)
                if ca["kind"] == "all-atom":
                    summ.update(clash_score_one_conformer=summ["clash_score"], clashes_one_conformer=summ["clashes"],
                                clash_score=ca["score"], clashes=ca["count"], clash_atoms=ca["atoms"],
                                hydrogens_placed=ca["hydrogens"], clash_conformers="all")
                    summ.pop("hydrogens_missing", None)
                    if ca.get("hydrogens_missing"):
                        summ["hydrogens_missing"] = ca["hydrogens_missing"]
                    geo["clash"] = dict(geo["clash"], score=ca["score"], count=ca["count"], atoms=ca["atoms"],
                                        hydrogens=ca["hydrogens"], report=dict(geo["clash"]["report"], summary=dict(
                                            ca["report"]["summary"])))
            except Exception as ex:                            # noqa: BLE001 - the one conformer's score stays
                log(f"[modelval] clashscore over every conformer: {type(ex).__name__}: {ex}")
        sc = modelgeom.side_chains(m, rr)                             # rotamers, C-beta deviations
        summ.update(sc["summary"])
        rzt = modelgeom.rama_z_terms(m, rr)
        rz = modelgeom.rama_z(m, rzt)                                 # Rama-Z (Sobolev et al. 2020)
        for part, z in rz.items():
            summ[f"rama_z_{part}"], summ[f"rama_z_{part}_sd"], summ[f"rama_z_{part}_n"] = z["z"], z["sd"], z["n"]
    # per chain
    ch_tab = []
    for i, c in enumerate(chains):
        sel = (rr["chain"].astype(str) == c) & ~np.isin(rr["name"].astype(str), modelgeom.WATER)
        if not sel.any():
            continue
        ch_tab.append(dict(chain=c, residues=int(sel.sum()), cc=None if not np.isfinite(cc["chain_cc"][i]) else
                           round(float(cc["chain_cc"][i]), 4),
                           q=None if not np.isfinite(q_res[sel]).any() else round(float(np.nanmean(q_res[sel])), 4),
                           inclusion=round(float(np.mean(inc_res[sel])), 4)))
    res_tab = dict(key=rr["key"].tolist(), chain=rr["chain"].tolist(), num=rr["num"].tolist(),
                   name=rr["name"].tolist(), q=_round(q_res), cc=_round(cc["residue_cc"]), b=_round(b_res, 1),
                   inclusion=_round(inc_res, 3))
    if lr_res is not None:
        res_tab["localres"] = _round(lr_res, 2)
    if geo is not None:
        res_tab.update(phi=_round(geo["phi"], 1), psi=_round(geo["psi"], 1), rama=geo["rama"].tolist(),
                       rama_class=geo["rama_class"].tolist(), cis=geo["cis"].tolist(), omega=_round(geo["omega"], 1),
                       cis_pro=np.asarray(geo["cis_pro"], int).tolist(),
                       bond_z=_round(geo["bond_z"], 2), bond_what=[str(x) for x in geo["bond_what"]],
                       bond_out=np.asarray(geo["bond_out"], int).tolist(), bond_wz=_round(geo["bond_wz"], 2),
                       bond_ww=[str(x) for x in geo["bond_ww"]], angle_out=np.asarray(geo["angle_out"], int).tolist(),
                       angle_wz=_round(geo["angle_wz"], 2), angle_ww=[str(x) for x in geo["angle_ww"]],
                       clashes=geo["clashes"].tolist(), missing=geo["missing_atoms"].tolist(),
                       water_close=_round(geo["water_close"], 2), water_partner=[str(x) for x in geo["water_partner"]],
                       missing_names=[str(x) for x in geo["missing_names"]],
                       pucker=np.asarray(geo["pucker"], int).tolist(), pucker_what=[str(x) for x in geo["pucker_what"]],
                       truncated=np.asarray(geo["truncated"], int).tolist(),
                       rotamer=_round(sc["rotamer"], 4), cbeta_dev=_round(sc["cbeta"], 3),
                       rama_z=_round(modelgeom.rama_z_scores(rzt), 2), ss=[str(x) for x in rzt["ss"]])
        try:                                                           # disulfides (disulfide.survey: the file's records
            summ.update(disulfide_report(v, m, apix, origin_a, res_tab, r))   # as declared, else by SG - SG)
        except Exception as ex:                                        # noqa: BLE001 - a report, never its failure
            log(f"[modelval] disulfides: {type(ex).__name__}: {ex}")
    low_rep = None
    try:                                                               # low-density stretches (lowdensity.py; full reports)
        if not geometry:
            raise _Skip
        from . import lowdensity as ld
        F = ld.features(m, v, apix, origin_a, res or 0.0, q_res=q_res, dev=dev)
        low = ld.low_mask(F)
        pl = None
        if plddt:
            pl = np.array([plddt.get(":".join(str(k).split(":")[:2]), np.nan) for k in F["key"]], float)
        low_rep = ld.summarise(F, low, pl)
        summ.update(low_rep["summary"])
        res_tab.update(dens_rel=_round(F["dens_rel"], 3), low_density=low.astype(int).tolist())
    except _Skip:
        pass
    except Exception as ex:                                            # noqa: BLE001 - a report, never its failure
        log(f"[modelval] low-density stretches: {type(ex).__name__}: {ex}")
    emr = _side_chain_scan(v, m, apix, origin_a, rr, log)               # EMRinger (emringer.py)
    summ.update(emr.pop("summary"))
    res_tab["emringer_chi1"] = _round(emr["per_residue_chi1"], 0)
    from . import cablam
    cab = cablam.for_report(m, rr, log)                                # CaBLAM (cablam.py)
    summ.update(cab.pop("summary"))
    res_tab["cablam"] = _round(cab.pop("per_residue"), 4)
    res_tab["cablam_ca"] = _round(cab.pop("per_residue_ca"), 4)
    if geo is not None and not all_atom:
        summ["all_atom"] = "not computed (quick report)"
    if geo is not None and all_atom:
        cl = geo["clash"]
        if cl["kind"] == "all-atom":                                   # (clashscore* keys: the names older readers know)
            summ.update(dict(cl["report"]["summary"], clashscore=cl["score"], clashscore_clashes=cl["count"],
                             clashscore_atoms=cl["atoms"]))
            res_tab["clashes_aa"] = [int(x) for x in geo["clashes"]]
            r["contacts"] = cl["report"]["pairs"][:200]
            log(f"[modelval] all-atom contacts: clashscore {cl['score']:.2f} ({cl['count']} clashes among {cl['atoms']} atoms, "
                f"{cl['hydrogens']} hydrogens placed" + (", every conformer" if summ.get("clash_conformers") == "all" else "") + ")")
        else:
            log(f"[modelval] all-atom contacts: {cl.get('note', 'not computed')}")
    keep = ~np.isin(rr["name"].astype(str), modelgeom.WATER)          # waters: not in the residue table
    if not keep.all():
        res_tab = {k: [x for x, kk in zip(v, keep) if kk] for k, v in res_tab.items()}
        summ["waters"] = int((~keep).sum())
    worst = worst_residues(res_tab, summ.get("q_expected"))
    summ["seconds"] = round(time.perf_counter() - t0 + summ.get("seconds", 0), 1)
    log(f"[modelval] CC_mask {summ['cc_mask']:.3f}, CC_volume {summ.get('cc_volume', float('nan')):.3f}, CC_peaks "
        f"{summ.get('cc_peaks', float('nan')):.3f}, CC_box {summ.get('cc_box', float('nan')):.3f} (within the atom radius "
        f"{cc['atom_radius_a']:.1f} A {summ.get('cc_mask_atom_radius', float('nan')):.3f}); atoms inside the "
        f"contour {100 * (summ['atom_inclusion'] or 0):.1f} %"
        + (f"; Ramachandran favoured {summ['rama_favoured_pct']} %, outliers {summ['rama_outliers_pct']} %, "
           f"{'clashscore' if summ.get('clash_kind') == 'all-atom' else 'heavy-atom contacts per 1000 atoms'} "
           f"{summ['clash_score']}" if geo is not None and summ.get("rama_favoured_pct") is not None else ""))
    if low_rep is not None:
        for c in ch_tab:
            lc = next((x for x in low_rep["chains"] if x["chain"] == c["chain"]), None)
            if lc is not None:
                c.update(low_density=lc["low"], low_density_share=lc["share"], misplaced=lc["flagged"])
    r.update(summary=summ, residues=res_tab, chains=ch_tab, worst=worst, atom_values=vals, atom_q=qa,
             geometry=geo, res_index=rr, emringer=emr, cablam=cab, low_density=low_rep)
    return r


def disulfide_report(v, m: Model, apix: float, origin_a, res_tab: dict, r: dict) -> dict:
    """The report's disulfides: the residue table's columns (disulfide.columns), r["disulfides"] = one row per pair (state,
    partners, SG - SG, both CB - SG - SG, chi3, CB - CB, outliers, the map at both SG atoms and their midpoint in rmsd
    units), summary counts."""
    from . import disulfide as ds
    S = ds.survey(m, declared=ds.pairs_of(m.ss))
    res_tab.update(ds.columns(S, [k.rsplit(":", 1)[0] for k in res_tab["key"]]))
    C = ds.cysteines(m)
    x = np.asarray(m.xyz, np.float64)
    vn = None if v is None or not S["pairs"] else np.asarray(_np(v), np.float32)
    rmsd = float(vn.std()) if vn is not None else None
    rows = []
    for p in S["pairs"]:
        sa, sb = x[C[p["a"]]["SG"]], x[C[p["b"]]["SG"]]
        dens = ds.evidence(vn, apix, origin_a, np.stack([sa, (sa + sb) / 2, sb]), rmsd) if vn is not None else None
        rows.append(dict(a=p["a"], b=p["b"], state=p["state"], sg_sg=round(p["d"], 3), cb_sg_sg=[round(p["a1"], 1), round(p["a2"], 1)],
                         chi3=round(p["chi3"], 1), cb_cb=round(p["cb"], 2), outliers=p["outliers"], density=dens))
    r["disulfides"] = rows
    c = S["counts"]
    return dict(disulfides=c["formed"], disulfides_broken=c["broken"], disulfides_open=c["open"],
                disulfide_outliers=c["outliers"], disulfides_recorded=len(ds.pairs_of(m.ss)))


def _np(t):
    return t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)


def _side_chain_scan(v, m, apix, origin_a, rr, log) -> dict:
    """emringer.score with its summary keys (never fails a report: an error is reported as no score)."""
    from . import emringer
    try:
        e = emringer.score(v, m, apix, origin_a, rr)
    except Exception as ex:                             # noqa: BLE001
        log(f"[modelval] EMRinger failed: {ex}")
        e = dict(score=None, residues_scanned=0, error=str(ex), per_residue_chi1=np.full(len(rr["start"]), np.nan))
    e["summary"] = emringer.summary(e)
    if e.get("score") is not None:
        log(f"[modelval] EMRinger {e['score']:.2f} ({e['residues_scanned']} side chains scanned, "
            f"{100 * e['rotameric_fraction']:.0f} % of {e['n_above']} peaks above {e['threshold']:.3g} rotameric)")
    return e


def _round(a, k: int = 4) -> list:
    a = np.asarray(a, np.float64)
    return [None if not np.isfinite(x) else round(float(x), k) for x in a]


def worst_residues(t: dict, q_exp: float | None, k: int = 40) -> list:
    """The residues to look at first: by Q-score (or CC) with what else is wrong with them (modelgeom.residue_problems:
    the To check list's and the editor's rules; the minor kinds - Ramachandran allowed, cis-Pro - left out)."""
    from . import modelgeom
    q = np.array([np.nan if x is None else x for x in t["q"]])
    cc = np.array([np.nan if x is None else x for x in t["cc"]])
    score = np.where(np.isfinite(q), q, np.where(np.isfinite(cc), cc - 0.3, np.inf))
    flags = [[v for k, v in modelgeom.residue_problems(t, i, q_exp).items() if k not in modelgeom.MINOR_KINDS]
             for i in range(len(q))]
    bad = np.array([len(f) for f in flags])
    order = np.lexsort((score, -np.minimum(bad, 1)))
    out = []
    for i in order[:k]:
        if not np.isfinite(score[i]) and not flags[i]:
            continue
        out.append(dict(i=int(i), key=t["key"][i], q=t["q"][i], cc=t["cc"][i], flags=flags[i]))
    return out


# the map CALCULATED from the model (5-Gaussian scattering factors, at the report's resolution) for the map-model FSC /
# CCs - not the map the model was fitted into (FitModel's map_fitted_into.mrc). Older jobs: model_map.mrc.
MODEL_MAP_FILE = "map_from_model.mrc"
MODEL_MAP_FILES = (MODEL_MAP_FILE, "model_map.mrc")


def model_map_file(job: Job) -> str | None:
    """A model job's map calculated from the model (either name), or None."""
    for n in MODEL_MAP_FILES:
        p = job.find(n)
        if p:
            return p
    return None


def write_report(project: Project, job: Job, r: dict, model_path: str, map_src: str, apix: float, origin,
                 title_: str) -> dict:
    """The report's files: report.json (summary, chains, the per-residue table, the worst residues, FSC curves),
    residues.csv, model_trace.json (atoms and bonds on the map's voxel grid for the 3D view), map_from_model.mrc (the
    map calculated from the model: MODEL_MAP_FILE), figures."""
    from . import modelgeom
    from .diagnostics import write_fsc
    from .plots3d import fsc_figure
    summ, c = r["summary"], r["curves"]
    write_mrc(job.out(MODEL_MAP_FILE), r["model_map"], apix, origin_a=origin)     # overlays the input map
    curves = [("map vs model, model mask", c["map_model_masked"])]
    if "work_masked" in c:
        curves += [("work half vs model", c["work_masked"]), ("free half vs model", c["free_masked"]),
                   ("expected (from the half maps)", c["expected_map_model"])]
    elif "half1_masked" in c:          # not refined against one half: no work / free
        curves += [("half 1 vs model", c["half1_masked"]), ("half 2 vs model", c["half2_masked"]),
                   ("expected (from the half maps)", c["expected_map_model"])]
    fsc_figure(job.out("model_fsc.png"), curves, r["box_a"], apix, title_, heading="Map vs model FSC",
               warnings=summ.get("warnings") or [])
    write_fsc(job.out("model_fsc.json")[:-5], c, r["box_a"], main="map_model_masked", title=job.name)
    t = r["residues"]
    write_residues_csv(job.out("residues.csv"), t)
    uniq = np.array(t["key"])
    qr = np.array([np.nan if x is None else x for x in t["q"]])
    q_figure(job.out("qscore.png"), uniq, qr, title_)
    residue_figure(job.out("residue_scores.png"), t, summ, title_)
    if "phi" in t:
        rama_figure(job.out("ramachandran.png"), t, title_)
    if "localres" in t:
        bfactor_figure(job.out("bfactor_localres.png"), t, summ, title_)
    if (r.get("emringer") or {}).get("score") is not None:
        from .emringer import figure as emringer_figure
        emringer_figure(job.out("emringer.png"), r["emringer"], title_)
    rep = report_payload(project, r, model_path, map_src, apix)
    try:                                                # each chain against the sample's sequences (sample.py)
        from .sample import check_model_file
        sq = check_model_file(project, model_path, str((job.params or {}).get("sequence_components") or ""))
    except Exception as e:                              # noqa: BLE001 - a sample problem never fails a report
        sq = dict(error=str(e), chains=[], warnings=[])
    if sq is not None:
        rep["sequence"] = sq
        summ["sequence_identity"] = sq.get("identity_mean")
        summ["sequence_chains"] = f"{sq.get('matched', 0)} of {sq.get('total', 0)}"
        if isinstance(summ.get("warnings"), list):
            summ["warnings"] += sq.get("warnings") or []
    with open(job.out("report.json"), "w", encoding="utf-8") as f:
        json.dump(_jsonable(rep), f)
    return rep


def _rel(project: Project, p) -> str:
    return pathmap.rel(p, project.root) if str(p).startswith(str(project.root)) else p


def report_payload(project: Project, r: dict, model_path: str, map_src: str, apix: float) -> dict:
    """report.json's contents: summary, chains, the per-residue table, the worst residues, FSC curves."""
    out = dict(summary=r["summary"], chains=r["chains"], residues=r["residues"], worst=r["worst"],
               model=_rel(project, model_path), map=_rel(project, map_src),
               fsc={k: _round(v, 4) for k, v in r["curves"].items()}, box_a=r["box_a"], apix=apix)
    if r.get("emringer"):
        from .emringer import payload
        out["emringer"] = payload(r["emringer"])
    if r.get("cablam"):
        out["cablam"] = r["cablam"]
    if r.get("disulfides") is not None:
        out["disulfides"] = r["disulfides"]
    if r.get("contacts"):
        out["contacts"] = [list(c) for c in r["contacts"]]
    if r.get("low_density") is not None:
        out["low_density"] = r["low_density"]
    return out


def write_residues_csv(path: str, t: dict):
    """residues.csv: one row per residue of a report's table."""
    cols = [k for k in ("key", "chain", "num", "name", "q", "cc", "b", "inclusion", "localres", "phi", "psi", "rama",
                        "rama_class", "cis", "bond_z", "bond_what", "clashes", "clashes_aa", "missing", "truncated", "emringer_chi1",
                        "cablam", "rotamer", "cbeta_dev", "dens_rel", "low_density")
            if k in t]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["residue" if k == "key" else "q_score" if k == "q" else k for k in cols])
        for i in range(len(t["key"])):
            w.writerow(["" if t[k][i] is None else t[k][i] for k in cols])


def write_trace(path: str, m: Model, apix: float, origin, map_rel: str, r: dict | None = None, max_atoms: int = 120000):
    """model_trace.json for the 3D view: heavy atoms (voxel x, y, z of the map file, element, residue index),
    bonds (pairs), C-alpha atoms per chain in order, per-residue Q / CC."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(trace_dict(m, apix, origin, map_rel, r, max_atoms), f)


def trace_dict(m: Model, apix: float, origin, map_rel: str, r: dict | None = None, max_atoms: int = 120000) -> dict:
    """write_trace's contents (the model editing page sends it again when the edits add or remove atoms)."""
    from . import modelgeom
    keep = ~np.isin(np.asarray(m.element).astype(str), ("H", "D"))
    sub = subset(m, keep)
    rr = modelgeom.residues(sub)
    vox = (sub.xyz - np.asarray(origin)[None]) / apix
    nm = sub.name.astype(str)
    kind = rr["kind"][rr["atom_res"]]
    rname = rr["name"][rr["atom_res"]].astype(str)
    ca = np.flatnonzero(((nm == "CA") & ((kind == "protein") | (rname == "UNK"))) | ((nm == "P") & (kind == "nucleic")))
    bonds = modelgeom.bonds_by_distance(sub) if len(sub) <= max_atoms else np.zeros((0, 2), int)
    if len(bonds):                                     # (in atom order: the tree's own order changed with every edit, and
        bonds = bonds[np.lexsort((bonds[:, 1], bonds[:, 0]))]   # the editor sends a trace as a change: tracedelta.py)
    if sub.ss is not None and len(sub.ss) and len(sub) <= max_atoms:                # the model's disulfides drawn even while stretched (< 3.5 A)
        from . import disulfide as ds
        C = ds.cysteines(sub)
        have = {(int(a), int(b)) for a, b in np.sort(bonds, axis=1)} if len(bonds) else set()
        extra = [sorted((C[a]["SG"], C[b]["SG"])) for a, b, d in _ss_written(sub) if d < 3.5]
        extra = [q for q in extra if tuple(q) not in have]
        if extra:
            bonds = np.concatenate([bonds.reshape(-1, 2), np.asarray(extra, int)])
    if len(ca) > 1:                                    # a CA trace (residues of their CA alone): CA - CA pseudo-bonds
        nres_atoms = np.bincount(rr["atom_res"], minlength=len(rr["start"]))
        lone = nres_atoms[rr["atom_res"][ca]] == 1
        a, b = ca[:-1], ca[1:]
        d = np.linalg.norm(sub.xyz[a] - sub.xyz[b], axis=1)
        lim = np.where(nm[a] == "P", 7.5, 4.3)            # C-alpha - C-alpha 3.8 A, P - P 5.5 - 7 A
        pair = (lone[:-1] | lone[1:]) & (rr["chain"][rr["atom_res"][a]] == rr["chain"][rr["atom_res"][b]]) & (d < lim)
        if pair.any():
            bonds = np.concatenate([np.asarray(bonds, int).reshape(-1, 2), np.stack([a[pair], b[pair]], 1)])
    out = dict(map=map_rel, apix=apix, origin=[float(x) for x in origin], n_atoms=int(len(sub)),
               xyz=np.round(vox, 2).reshape(-1).tolist(), element=sub.element.astype(str).tolist(),
               res=rr["atom_res"].tolist(), ca=ca.tolist(), bonds=bonds.reshape(-1).tolist(),
               residues=dict(key=rr["key"].tolist(), chain=rr["chain"].tolist()))
    na = np.flatnonzero(kind == "nucleic")
    if len(na):                                        # the nucleotides' atom names (web/modelgeom.js nucleotides: bases as slabs)
        out["na_atoms"] = na.tolist()
        out["na_names"] = nm[na].tolist()
    if r is not None:
        t = r["residues"]
        idx = {k: i for i, k in enumerate(t["key"])}
        out["residues"]["q"] = [t["q"][idx[k]] if k in idx else None for k in rr["key"]]
        out["residues"]["cc"] = [t["cc"][idx[k]] if k in idx else None for k in rr["key"]]
    return out


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.str_):
        return str(o)
    return o


# the numbers two reports are compared on and which way is better: +1 higher, -1 lower, 0 neither
COMPARE_KEYS = (("map_model_masked_0.5_a", -1), ("map_model_masked_0.143_a", -1), ("work_minus_free_mean", -1),
                ("cc_mask", 1), ("cc_volume", 1), ("cc_peaks", 1), ("cc_box", 1), ("q_mean", 1), ("atom_inclusion", 1),
                ("backbone_inclusion", 1), ("b_localres_spearman", 1), ("emringer_score", 1), ("rama_favoured_pct", 1),
                ("cablam_outliers_pct", -1), ("rama_outliers_pct", -1), ("rama_outliers", -1), ("bond_outliers", -1), ("angle_outliers", -1),
                ("bond_rmsz", -1), ("angle_rmsz", -1), ("bond_rmsd", -1), ("angle_rmsd", -1), ("clash_score", -1),
                ("clash_score_riding", -1), ("clashscore", -1), ("cis_peptides", -1), ("rotamer_outliers_pct", -1),
                ("cbeta_outliers", -1), ("rama_z_whole", 0), ("residues_missing_atoms", -1))
_RAMA_WORD = {2: "favoured", 1: "allowed", 0: "outlier"}      # modelgeom's Ramachandran classes, best first
# the map-model CCs whose definition changed to phenix.map_model_cc's (molecular mask, model box, model map cut
# sharply at the resolution); a report written with the earlier definition has no cc_mask_atom_radius in its summary
CC_KEYS = ("cc_mask", "cc_volume", "cc_peaks", "cc_box")


def cc_definition(summary: dict) -> str:
    """Which CC definitions a report's summary holds: "map_model_cc" (current reports) or "atom_radius" (older reports: the
    atom-radius region, the whole grid, a raised-cosine model map - per residue too)."""
    return "map_model_cc" if "cc_mask_atom_radius" in (summary or {}) else "atom_radius"


def _geom_worse(ta: dict, i: int, tb: dict, j: int) -> list:
    """What got worse in one residue's own geometry from report a (row i) to report b (row j)."""
    def col(t, k, n):
        c = t.get(k)
        return c[n] if c is not None and n < len(c) else None
    out = []
    ra, rb = col(ta, "rama", i), col(tb, "rama", j)
    if ra in _RAMA_WORD and rb in _RAMA_WORD and rb < ra:
        out.append(f"Ramachandran {_RAMA_WORD[ra]} to {_RAMA_WORD[rb]}")
    ca, cb = col(ta, "clashes", i) or 0, col(tb, "clashes", j) or 0
    if cb > ca:
        out.append(f"clashes {ca} to {cb}")
    za, zb = col(ta, "bond_z", i), col(tb, "bond_z", j)
    if zb is not None and zb > 4 and (za is None or za <= 4):
        out.append(f"new {col(tb, 'bond_what', j) or 'bond'} outlier")
    if col(tb, "cis", j) == 1 and col(ta, "cis", i) != 1:
        out.append("new cis peptide")
    return out


def unlike_reports(a: dict, b: dict) -> list:
    """What two reports were not scored alike on, as short phrases (empty: the same map file, grid and resolution): the
    map-dependent numbers of two models (FSC, CC, Q, atom inclusion, contour) compare the models only on one map at
    one resolution. A report without a value is not counted (older reports)."""
    sa, sb = a.get("summary") or {}, b.get("summary") or {}
    out = []
    ma, mb = a.get("map") or sa.get("map"), b.get("map") or sb.get("map")
    if ma and mb and os.path.normpath(str(ma)) != os.path.normpath(str(mb)):
        out.append(f"maps {ma} and {mb}")
    for k, what, tol in (("apix", "pixel size", 1e-4), ("box_a", "box", 1e-3)):
        x, y = a.get(k), b.get(k)
        if x and y and abs(float(x) - float(y)) > tol * abs(float(y)):
            out.append(f"{what} {float(x):g} and {float(y):g} A")
    x, y = sa.get("cc_resolution_a"), sb.get("cc_resolution_a")
    if x and y and abs(float(x) - float(y)) > 0.011:
        out.append(f"resolution {float(x):g} and {float(y):g} A (model map, CC atom radius, expected Q)")
    return out


def compare_reports(a: dict, b: dict) -> dict:
    """Two reports (report.json contents) of models of the same structure: the summary side by side (each row with the
    direction that is better, `dir`: +1 higher, -1 lower, 0 neither) and per residue (matched by chain:number:name) the
    differences b - a in Q-score and CC and what got worse in its own geometry (`geom`: Ramachandran class, clashes, a
    new bond / angle outlier, a new cis peptide). A report from before the CCs became phenix.map_model_cc's
    (`cc_definition`) and a newer one: no CC is differenced (a's CC rows None, its value in a_raw; dcc None; cc_note)."""
    sa, sb = a.get("summary", {}), b.get("summary", {})
    rows = [dict(key=k, a=sa.get(k), b=sb.get(k), dir=d) for k, d in COMPARE_KEYS if k in sa or k in sb]
    from .modelgeom import clash_number
    (va, ka), (vb, kb) = clash_number(sa), clash_number(sb)
    for r in rows:                               # clash_score: MolProbity's clashscore of both, or heavy-atom contacts of
        if r["key"] == "clash_score":            # both (a quick report, a report from before the score was MolProbity's)
            if ka == kb:
                r.update(a=va, b=vb, kind=ka)
            else:
                r.update(dir=0, a_raw=r["a"], b_raw=r["b"], a=va if ka == "all-atom" else None,
                         b=vb if kb == "all-atom" else None, kind="all-atom",
                         note="one report has no all-atom clashscore (a quick report, or written before the clash "
                              "score was MolProbity's): its heavy-atom contacts are not compared with a clashscore")
        # rotamers: a report from before Leu / Val were rated by their methyls' positions (modelgeom.ROTAMER_DEFINITION)
        if r["key"] == "rotamer_outliers_pct" and sa.get("rotamer_definition") != sb.get("rotamer_definition"):
            r.update(dir=0, a_raw=r["a"], a=None, note="not compared: the two reports rate Leu / Val rotamers by different "
                                                       "definitions (one was written by an older version)")
    rows = [r for r in rows if not (r["key"] == "clashscore" and ka == kb == "all-atom")]   # (the same number twice)
    same_cc = cc_definition(sa) == cc_definition(sb)
    if not same_cc:                     # one report from before the CCs became phenix.map_model_cc's: not comparable
        why = "not compared: the two reports use different CC definitions (one was written by an older version)"
        for r in rows:
            if r["key"] in CC_KEYS:
                r.update(dir=0, note=why, a_raw=r["a"], a=None)      # (b: "this model", kept as it is)
    ta, tb = a.get("residues", {}), b.get("residues", {})
    ia = {k: i for i, k in enumerate(ta.get("key", []))}
    keys_b, dq, dcc, geom = [], [], [], []
    for j, k in enumerate(tb.get("key", [])):
        if k not in ia:
            continue
        i = ia[k]
        qa_, qb_ = ta["q"][i], tb["q"][j]
        ca_, cb_ = ta["cc"][i], tb["cc"][j]
        keys_b.append(k)
        dq.append(None if qa_ is None or qb_ is None else round(qb_ - qa_, 4))
        dcc.append(None if ca_ is None or cb_ is None or not same_cc else round(cb_ - ca_, 4))
        geom.append(_geom_worse(ta, i, tb, j))
    d = np.array([np.nan if x is None else x for x in dq])
    out = dict(summary=rows, residues=dict(key=keys_b, dq=dq, dcc=dcc, geom=geom), matched=len(keys_b),
               only_a=len(set(ia) - set(tb.get("key", []))), only_b=len(set(tb.get("key", [])) - set(ia)),
               geom_worse=sum(1 for g in geom if g))
    unlike = unlike_reports(a, b)
    if unlike:                           # (said, not refused: two maps of one refinement are a fair question too)
        out["unlike"] = unlike
        out["unlike_note"] = ("the two reports are not like for like (" + "; ".join(unlike) + "): the differences in "
                              "FSC, CC, Q and atom inclusion mix the models with the maps they were scored on")
    if not same_cc:
        out["cc_note"] = ("the CCs (summary and per residue) are not compared: the reports use different CC definitions "
                          "(phenix.map_model_cc's in current versions); validate the older model again to compare them")
    if np.isfinite(d).any():
        out.update(dq_mean=round(float(np.nanmean(d)), 4), better=int(np.sum(d > 0.05)), worse=int(np.sum(d < -0.05)))
    return out


# --------------------------------------------------------------------------------------------- the job
@dataclass
class ModelValidateSettings:
    model: str = ""                 # the atomic model: a PDB id (e.g. 6CVM, downloaded) or a .pdb / .cif file (absolute,
                                    # or relative to the project); empty: the model of the model input (a fit)
    assembly: str = ""              # PDB id: a biological assembly (1, 2, ...) instead of the deposited model
    cls: int = 0                    # the map input has classes: the class (1-based); 0: the class with most particles
    use_sharpened: bool = False     # compare with the sharpened map (sharpened.mrc) where the job has one
    work_half: int = 0              # the half map (1 / 2) the model was refined against ALONE (FSC_work); the other is
                                    # FSC_free. 0: a RefineModel input's use_half when this map's half maps are the
                                    # ones it refined against (inherited_work_half), else not tested - a model refined
                                    # against the full map fits both halves' noise alike, so work - free says nothing
    mask_radius_a: float = 3.0      # the model mask: within this distance of an atom (cosine edge 3 A beyond)
    q_scores: bool = True           # Q-scores per atom and residue (residues.csv)
    q_interp: str = "linear"        # map sampling for the Q-scores: linear (trilinear, as MapQ: comparable with
                                    # published Q-scores) or cubic (tricubic: steadier per atom, ~0.02 higher)
    resolution_a: float = 0.0       # the map's resolution (model map, CCs and expected Q at it); 0: the map job's,
                                    # else the half maps' corrected FSC 0.143 in the model mask; none: not graded
    contour: float = 0.0            # the contour level for atom inclusion; 0: the EMDB's recommended one for an
                                    # imported EMDB map, else the level enclosing the model's volume
    geometry: bool = True           # the model's geometry: Ramachandran, bonds / angles, clashes, cis peptides, gaps
    origin_a: tuple = ()            # the map origin (x, y, z, A) if the model is not in the map's frame from 0; empty:
                                    # the map file's origin
    sequence_components: str = ""   # the sample's components (Project > Sample) the model's chains are checked against
                                    # (names, comma-separated); empty: every component with a sequence, each chain
                                    # against the one it matches best


def model_validate_job(project: Project, map_job, model_job=None, compare=None, s: ModelValidateSettings = None,
                       label: str = "") -> Job:
    if isinstance(model_job, ModelValidateSettings):          # (map, settings, label): the form before model inputs
        s, model_job, label = model_job, None, compare if isinstance(compare, str) else label
        compare = None
    s = s or ModelValidateSettings()
    if not s.model and model_job in (None, "", 0):
        raise ValueError("ModelValidate: give the model (a PDB id or a .pdb / .cif file) or a fitted model job")
    from .jobinputs import need
    j = need(project, map_job, who="ModelValidate")
    params, ins = dict(params_of(s), map=j.id), [j]
    tag = os.path.splitext(os.path.basename(s.model))[0] if s.model else ""
    for name, ref in (("model_job", model_job), ("compare", compare)):
        if ref not in (None, "", 0):
            mj = project.job(ref)
            if name == "model_job" and not model_file(mj):
                if mj.status == "finished":
                    raise ValueError(f"ModelValidate: {mj.name} holds no atomic model")
            params[name] = mj.id
            if mj.id not in [x.id for x in ins]:
                ins.append(mj)
            if name == "model_job" and not tag:
                tag = f"fit{mj.id:03d}"
    return project.new_job("ModelValidate", params, ins, label or f"{tag or 'model'}_on{j.id:03d}")


def model_file(job: Job) -> str | None:
    """The atomic model a job holds (a fit's fitted.cif; a validation's model), or None."""
    for n in ("fitted.cif", "fitted.pdb", "model.cif", "model.pdb"):
        p = job.find(n)
        if p:
            return p
    return None


def _origin(path: str, apix: float) -> tuple:
    from .maputil import mrc_origin
    return mrc_origin(path, apix)


def map_extras(project: Project, ref, cls: int = 0) -> dict:
    """What else a map job has for a model report: its local-resolution map (path or None), the EMDB contour (an
    imported EMDB map) and its resolution."""
    from .jobinputs import local_resolution_path, map_paths, parse_ref, resolution
    jr, k = parse_ref(ref)
    j = project.job(jr)
    m = map_paths(j, int(k or cls or 0), project)
    lr = local_resolution_path(j, m["cls"], project)
    summ = project.summary_of(j) if j.status == "finished" else {}
    return dict(localres=lr, contour=summ.get("emdb_contour"), resolution_a=resolution(summ, m["cls"]))


def _flipped_map(fit: Job) -> str | None:
    """The mirrored map a fit (FitModel) placed its model in: map_fitted_into.mrc, map_hand_flipped.mrc in older
    jobs (only call it for a fit whose summary says hand_flipped)."""
    from .modelfit import fitted_into_file
    return fitted_into_file(fit, own_only=True)


def mirrored_fit(project: Project, job) -> Job | None:
    """The fit that placed a job's model in the mirrored map, or None: the job itself (a fit whose summary says
    hand_flipped, with its mirrored map), or the fit behind RefineModel jobs that each took their model from the job
    before them (model_job, no model file of their own: a refinement of a refinement, the editor's saved edits) - their
    coordinates stay in the fit's mirrored frame. (Older versions counted only a model job that was itself the fit.)"""
    for _ in range(12):
        if job is None:
            return None
        if job.type in FIT_JOBS:
            ok = bool((project.summary_of(job) or {}).get("hand_flipped")) and bool(_flipped_map(job))
            return job if ok else None
        p = job.params or {}
        if job.type != "RefineModel" or str(p.get("model") or "").strip():
            return None
        nxt = p.get("model_job")
        if nxt in (None, "", 0):
            return None
        try:
            job = project.job(nxt)
        except KeyError:
            return None
    return None


def predicted_model(path: str, m: Model) -> str | None:
    """Why a model file is a structure prediction whose B column holds pLDDT (0 - 100), or None: a ModelCIF pLDDT
    metric (_ma_qa_metric ... pLDDT: AlphaFold DB, ColabFold, ModelArchive files), or "ALPHAFOLD" in a PDB file's
    header records unless its EXPDTA record names an experiment (a deposited X-ray or cryo-EM entry "solved with
    AlphaFold" keeps its B) - and in either case every B within 0 - 100."""
    import gzip
    b = np.asarray(m.b, np.float64)
    if not len(b) or b.min() < 0 or b.max() > 100:
        return None
    p = str(path)
    try:
        with (gzip.open if p.lower().endswith(".gz") else open)(p, "rt", encoding="utf-8", errors="replace") as f:
            q = p.lower()[:-3] if p.lower().endswith(".gz") else p.lower()
            if q.endswith((".cif", ".mmcif")):
                text = f.read()
                if "_ma_qa_metric" in text and "plddt" in text.lower():
                    return "ModelCIF pLDDT metric (_ma_qa_metric)"
                return None
            from .seqfind import LICENSE_NOTE
            named = False
            for ln in f:
                if ln.startswith(("ATOM", "HETATM", "MODEL")):
                    break
                if ln.startswith("REMARK 250 ") and ln[11:].rstrip() in LICENSE_NOTE:
                    continue        # Celeris's CC-BY note on a model built from AlphaFold DB parts: B is B there
                if ln.startswith("EXPDTA") and "THEORETICAL" not in ln.upper() and ln[6:].strip():
                    return None     # an experimental entry (X-RAY DIFFRACTION, ELECTRON MICROSCOPY ...) that names
                    #                 AlphaFold in its title or remarks ("SOLVED WITH ALPHAFOLD"): its B is B
                if "ALPHAFOLD" in ln.upper():
                    named = True
            return "AlphaFold header record" if named else None
    except OSError:
        return None
    return None


def _cached_source(project, spec: str, assembly: str = "") -> str | None:
    """model_source's file for a setting when it is on disk already (never downloaded here), else None."""
    root = str(getattr(project, "root", project))
    s = str(spec or "").strip()
    if not s:
        return None
    if (is_alphafold_id(s) or is_pdb_id(s)) and not os.path.exists(os.path.join(root, s)):
        name = f"{s.lower()}{'-assembly' + str(assembly) if assembly and not is_alphafold_id(s) else ''}.cif"
        p = os.path.join(root, "models", name)
        return p if os.path.exists(p) else None
    p = os.path.expanduser(s)
    p = pathmap.join(root, p)
    return p if os.path.isfile(p) else None


def predicted_upstream(project, job, m: Model) -> str | None:
    """Why the model m, read from a job's file, carries a prediction's pLDDT as B, or None: up the job's model line
    (model_job, theirs, ...) to the job that read a model file (its `model` setting); that file a prediction
    (predicted_model) and every atom of m with the B of the same residue number, residue and atom there (B copied
    unchanged on the way: a fit, not a refinement of B)."""
    for _ in range(12):
        if job is None:
            return None
        spec = str((job.params or {}).get("model") or "").strip()
        if spec:
            src = _cached_source(project, spec, (job.params or {}).get("assembly", ""))
            if src is None:
                return None
            try:
                sm = read_model(src)
            except (OSError, ValueError):
                return None
            why = predicted_model(src, sm)
            if why is None or not len(m):
                return None
            ref: dict = {}
            for rs_, rn, an, b in zip(sm.resseq.astype(str), sm.resname.astype(str), sm.name.astype(str), np.asarray(sm.b, float)):
                ref.setdefault((rs_, rn, an), set()).add(round(float(b), 2))
            same = [round(float(b), 2) in ref.get((rs_, rn, an), ())
                    for rs_, rn, an, b in zip(m.resseq.astype(str), m.resname.astype(str), m.name.astype(str), np.asarray(m.b, float))]
            if np.mean(same) < 0.99:
                return None
            return f"{why} of {os.path.basename(src)}, through {job.name}"
        nxt = (job.params or {}).get("model_job")
        job = project.job(nxt) if nxt not in (None, "", 0) else None
    return None


def plddt_as_b(path: str, m: Model, project=None, model_job=None) -> tuple[Model, dict | None]:
    """A predicted model (predicted_model) with its pLDDT turned into B factors as phenix.process_predicted_model
    does (Oeffner et al. 2022, the error estimate of Hiranuma et al. 2021: rmsd = 1.5 exp(4 (0.7 - pLDDT / 100)),
    B = 8 pi^2 rmsd^2 / 3, at most 300 A^2: pLDDT 90 -> 12 A^2, 70 -> 59, 50 -> 294): pLDDT used as B made confident
    residues the blurriest in the model map (B 90 for pLDDT 90). Returns (model, info or None).

    project + model_job: the model is a job's file (a FitModel's fitted.cif: Celeris's writers keep no ModelCIF pLDDT
    metric nor header), so the prediction is recognised from the file the job line started from (predicted_upstream)."""
    why = predicted_model(path, m)
    if why is None and project is not None and model_job not in (None, "", 0):
        why = predicted_upstream(project, project.job(model_job), m)
    if why is None:
        return m, None
    from dataclasses import replace
    from .fragments import plddt_to_b
    p = np.asarray(m.b, np.float64)
    scaled = bool(len(p) and p.max() <= 1.0 and p.max() > 0)   # pLDDT as 0 - 1 (ESMFold, some ModelCIF files)
    if scaled:
        p = p * 100.0
    out = replace(m, b=plddt_to_b(p).astype(np.float32))
    info = dict(source=why, plddt_mean=round(float(p.mean()), 1), b_mean=round(float(out.b.mean()), 1),
                rule="B = 8 pi^2 rmsd^2 / 3, rmsd = 1.5 exp(4 (0.7 - pLDDT / 100)) (Oeffner et al. 2022)")
    if scaled:
        info["scaled"] = "every value within 0 - 1: read as pLDDT x 100"
    return out, info


def residue_plddt(m: Model, info: dict | None) -> dict | None:
    """A predicted model's pLDDT per residue, {"chain:number": mean of its atoms' B} - m as read, before plddt_as_b
    (info: its result; None: not a prediction, no pLDDT)."""
    if not info:
        return None
    from . import modelgeom
    p = np.asarray(m.b, np.float64) * (100.0 if info.get("scaled") else 1.0)
    rr = modelgeom.residues(m)
    n = len(rr["start"])
    mean = np.bincount(rr["atom_res"], weights=p, minlength=n) / np.maximum(np.bincount(rr["atom_res"], minlength=n), 1)
    return {":".join(str(k).split(":")[:2]): round(float(x), 1) for k, x in zip(rr["key"], mean)}


def resolve_model(project: Project, s, model_job=None, log=print) -> tuple[str, Model]:
    """The model a job's settings name: a fit job's model, a PDB id (downloaded into models/) or a file."""
    if model_job not in (None, "", 0) and not getattr(s, "model", ""):
        p = model_file(project.job(model_job))
        if not p:
            raise ValueError(f"{project.job(model_job).name} holds no atomic model")
    else:
        p = model_source(project, s.model, getattr(s, "assembly", ""), log=log)
    m = read_model(p)
    note = models_note(m, os.path.basename(p))
    if note:
        log(f"[model] {note}")
    return p, m


def cc_calibrated(summ: dict):
    """The overall CC on which Celeris's placement thresholds were set (modelmorph.PLACED_CC / MIN_CC, the 0.3 warning,
    FitModel's 0.5): the atom-radius CC_mask (cc_mask_atom_radius), which was the report's CC_mask under the earlier
    definition; a report from then has only cc_mask, which is that number. The report's cc_mask is now phenix.map_model_cc's
    (molecular mask, sharp model map): stricter for small shifts (synthetic 4 A map, model 2.5 A off: 0.16 vs 0.36),
    laxer at low resolution (12 A, 10 A off: 0.24 vs 0.05)."""
    s = summ or {}
    v = s.get("cc_mask_atom_radius")
    return s.get("cc_mask") if v is None else v


# The work - free warning's limit scales with the band's resolution d (work_free_band_a): WORK_FREE_LIMIT x
# max(1, d / 3 A)^WORK_FREE_POWER. A refinement fits the same number of parameters to fewer Fourier coefficients at a
# coarser d, so a well-restrained model's gap grows with d (fixed 0.05: flat B fired on 5 of 9 cases at 3.4 - 4.5 A).
# Calibration (records/benchmarks/refinemodel-adp-shells.md, "The work - free warning"; records/data/refinemodel-adp-gap.json):
WORK_FREE_LIMIT = 0.06
WORK_FREE_POWER = 3.0


def work_free_limit(band_a) -> float:
    """The work - free mean above which the report warns, for a band ending at band_a (A): WORK_FREE_LIMIT up to 3 A,
    growing as (band_a / 3 A)^WORK_FREE_POWER beyond."""
    try:
        d = float(band_a)
    except (TypeError, ValueError):
        d = 3.0
    return WORK_FREE_LIMIT * max(1.0, d / 3.0) ** WORK_FREE_POWER if d > 0 else WORK_FREE_LIMIT


def project_ccd(project, log=print):
    """report()'s `ccd` of a job: residue name -> the PDB Chemical Component Dictionary file of the project
    (ligandreport.ccd_file: models/ccd/<NAME>.cif, fetched once). Every job that writes a report passes it, so a ligand
    or modified residue outside the library gets its hydrogens - and its clashes - in each of them alike."""
    from .ligandreport import ccd_file
    return lambda name: ccd_file(project, name, fetch=True, log=log)


def warnings_for(summ: dict) -> list:
    w = [summ[k] for k in ("grading", "q_grading") if summ.get(k)]
    if summ.get("unknown_elements"):
        w.append(f"no scattering factors for {', '.join(summ['unknown_elements'])} (not in the table Celeris carries): "
                 f"these atoms were modelled as carbon, so the model map, CCs and Q near them are off")
    if summ.get("atoms_in_box", 1) < 0.99:
        w.append(f"{(1 - summ['atoms_in_box']) * 100:.1f}% of the atoms lie outside the map's box: is the model in the "
                 f"map's frame (origin_a)? A Fit model into map job places it")
    cal = cc_calibrated(summ)
    if cal is not None and cal < 0.3:          # (set on the atom-radius CC: cc_calibrated)
        w.append(f"map-model correlation near the atoms {cal:.2f} (CC_mask {summ.get('cc_mask', float('nan')):.2f}): "
                 f"the model may not be placed in this map (frame, hand, pixel size?)")
    lim = summ.get("work_minus_free_limit")
    if lim is None and "work_minus_free_mean" in summ:
        lim = work_free_limit(summ.get("work_free_band_a"))
    if lim is not None and summ.get("work_minus_free_mean", 0) > lim:
        band = summ.get("work_free_band_a")
        to_ = f" to {band:.1f} Å" if isinstance(band, (int, float)) and band > 0 else ""
        w.append(f"FSC_work above FSC_free by {summ['work_minus_free_mean']:.3f} on average{to_}, more than the "
                 f"{lim:.3f} a restrained model shows at that resolution: compare refinements by the free half's FSC "
                 f"and consider stronger restraints")
    if summ.get("rama_outliers_pct") is not None and summ["rama_outliers_pct"] > 2:
        w.append(f"{summ['rama_outliers_pct']} % Ramachandran outliers (well-refined models: < 0.5 %)")
    from .modelgeom import clash_number
    cs, ck = clash_number(summ)
    if ck == "all-atom" and cs > 20:
        from .modelgeom import clash_percentile_text
        peers = clash_percentile_text(cs, summ.get("resolution_a"))
        w.append(f"all-atom clashscore {cs:g} (MolProbity's definition; refined models: < 10" + (f"; {peers}" if peers else "") + ")")
    if summ.get("clash_note"):
        w.append(f"no clashscore: {summ['clash_note']}")
    if summ.get("hydrogens_missing"):
        names = sorted({str(k).split(":")[-1] for k in summ["hydrogens_missing"]})
        w.append(f"no hydrogens on {len(summ['hydrogens_missing'])} residues without a dictionary "
                 f"({', '.join(names[:8])}{', ...' if len(names) > 8 else ''}): the clashscore counts none of their "
                 f"hydrogens' clashes; a restraint file or a network connection for the PDB's Chemical Component "
                 f"Dictionary gives them")
    for lg in summ.get("ligand_geometry") or ():
        if lg.get("bond_outliers") or lg.get("angle_outliers"):
            w.append(f"ligand geometry {lg['residue']}: {lg['bond_outliers']} bonds / {lg['angle_outliers']} angles far "
                     f"from the {lg['dictionary']} ideal (|Z| > {LIGAND_Z_OUT:g}; a stand-in for the wwPDB report's "
                     f"Mogul check) - check the ligand" + (f" (worst: {lg['worst'][0]})" if lg.get("worst") else ""))
    from .lowdensity import warnings_of
    w += warnings_of(summ)
    return w


LIGAND_Z_OUT = 5.0                 # a ligand bond / angle this many esds from its dictionary's ideal is an outlier (the wwPDB
                                   # report's Mogul outliers are |Z| > 2 against CSD distributions; with the dictionary's esd -
                                   # 0.02 A, 1.5 - 3 deg - |Z| > 5 marks a geometry that is wrong, not one that is tight)
LIGAND_KINDS = ("ligand", "sugar")


def ligand_geometry(m, ccd=None) -> list:
    """Per ligand (a residue of kind ligand or sugar: not protein, nucleic acid, water or ion) its heavy-atom bond and
    angle RMSZ and the counts of |Z| > LIGAND_Z_OUT against its dictionary: Celeris's restraint library or a user
    dictionary (restraints.monomer_of), else the PDB CCD entry's ideal geometry (restraints' CCD lookup when one is set -
    a RefineModel job -, else ccd(name) -> the entry's file, ligandcif.from_ccd) with that entry's esds. A residue with
    neither is listed with dictionary None. [] for a model without ligands."""
    from . import ligandcif as lc
    from . import restraints as rs
    from . import modelgeom as mg
    r = mg.residues(m)
    out = []
    res_h = rs.residue_hydrogens(m)                       # (CCD protonation groups: as refinement, rs.prot_unresolved)
    if ccd is not None:                                   # (one lookup per residue name in a report: offline, copies of
        _seen, _ccd = {}, ccd                             # a ligand do not ask again)
        ccd = lambda n: _seen[n] if n in _seen else _seen.setdefault(n, _ccd(n))   # noqa: E731
    for s, e, name, ch, num in zip(r["start"], r["end"], r["name"].astype(str), r["chain"].astype(str),
                                   r["num"].astype(str)):
        if name in rs.WATER or name in rs.IONS or name in rs.UNKNOWN_AA:
            continue                                      # (an UNK is protein to refinement: alanine or its own geometry)
        mon, src = rs.monomer_of(name), "restraint library"
        if mon is not None and mon.get("user"):
            src = mon["user"].get("source") or "user dictionary"
        if mon is not None and rs._kind(name, mon) not in LIGAND_KINDS:
            continue
        if mon is None and rs.ccd_lookup() is not None:
            try:
                mon = rs.ccd_lookup()(name)
            except Exception:                             # noqa: BLE001 - then the file below
                mon = None
            src = "PDB CCD"
        if mon is None and ccd is not None:
            try:
                p = ccd(name)
                if p:
                    with open(p, encoding="utf-8", errors="replace") as f:
                        E = lc.from_ccd(f.read(), name)
                    mon = rs._prepare(dict(lc.to_monomer(E), ccd=True)) if E is not None else None
            except Exception:                             # noqa: BLE001 - no dictionary
                mon = None
            src = "PDB CCD"
        res = f"{ch}:{num}:{name}"
        if mon is None:
            out.append(dict(residue=res, dictionary=None))
            continue
        A = mon["atoms"]
        heavy = [k for k in range(int(s), int(e)) if str(m.element[k]).strip().upper() not in ("H", "D")]
        at = {a: heavy[j] for a, j in rs.match_atoms([m.name[k] for k in heavy], mon).items()}   # (refinement's matcher)
        if not rs.ccd_covers(mon, at):                    # (refinement restrained it to its own input geometry)
            out.append(dict(residue=res, dictionary=f"{src}: not used - most atom names differ from the entry's",
                            bonds=0, angles=0))
            continue
        if mon.get("ccd") and mon.get("prot"):            # (groups refinement restrained to the model's own geometry:
            free = rs.prot_free(mon, res_h.get((ch.strip(), num.strip(), name), ()),   # not scored against the CCD)
                                {a: np.asarray(m.xyz[k], float) for a, k in at.items()})
            if free:
                mon = rs.without_atoms(mon, free)
        X = np.asarray(m.xyz, float)
        zb, za, worst = [], [], []
        for i, j, d0, sd in mon["bonds"]:
            if A[i] in at and A[j] in at:
                d = float(np.linalg.norm(X[at[A[i]]] - X[at[A[j]]]))
                z = (d - d0) / max(sd, 1e-3)
                zb.append(z)
                worst.append((abs(z), f"{A[i]}-{A[j]} {d:.2f} A (ideal {d0:.2f})"))
        for i, j, k, v0, sd in mon["angles"]:
            if A[i] in at and A[j] in at and A[k] in at:
                u, w_ = X[at[A[i]]] - X[at[A[j]]], X[at[A[k]]] - X[at[A[j]]]
                v = float(np.degrees(np.arccos(np.clip(u @ w_ / (np.linalg.norm(u) * np.linalg.norm(w_) + 1e-12), -1, 1))))
                z = (v - v0) / max(sd, 1e-3)
                za.append(z)
                worst.append((abs(z), f"{A[i]}-{A[j]}-{A[k]} {v:.0f} deg (ideal {v0:.0f})"))
        if not zb and not za:
            out.append(dict(residue=res, dictionary=src, bonds=0, angles=0))
            continue
        worst.sort(reverse=True)
        rmsz = lambda z: round(float(np.sqrt(np.mean(np.square(z)))), 2) if z else None    # noqa: E731
        out.append(dict(residue=res, dictionary=src, bonds=len(zb), angles=len(za), bond_rmsz=rmsz(zb),
                        angle_rmsz=rmsz(za), bond_outliers=int(sum(abs(z) > LIGAND_Z_OUT for z in zb)),
                        angle_outliers=int(sum(abs(z) > LIGAND_Z_OUT for z in za)),
                        worst=[w for z, w in worst[:3] if z > LIGAND_Z_OUT]))
    return out


def restrained_by(project: Project, job) -> str | None:
    """The job up a model's line (its model_job, theirs, ...) that refined the coordinates under Celeris's restraints
    (the Top8000 Ramachandran and rotamer grids these checks score): RefineModel, ModelMorph, FitModel with morph on.
    Its name, or None (deposited, predicted, rigidly fitted models)."""
    for _ in range(12):
        if job is None:
            return None
        if job.type in ("RefineModel", "ModelMorph") or (job.type == "FitModel"
                                                          and str(job.params.get("morph", "off")).strip().lower()
                                                          not in ("", "off", "false", "0", "no", "none")):
            return job.name
        nxt = job.params.get("model_job")
        job = project.job(nxt) if nxt not in (None, "", 0) else None
    return None


def inherited_work_half(project: Project, fit, map_ref, cls: int = 0) -> tuple:
    """(work half, note): the half map (1 / 2) a ModelValidate job with work_half 0 takes as FSC_work from its model
    job - a RefineModel's use_half, and only when this job's half map of that number is the file that refinement was
    run against (the same map job, or a job holding its half maps: Sharpen). Against another refinement's half maps
    (other particles, another split) the model saw neither half alone and both read alike, so the work - free
    difference would say "no overfitting" of a test that was not made: 0 and a note saying so."""
    if fit is None or fit.type != "RefineModel":
        return 0, None
    uh = int((fit.params or {}).get("use_half") or 0)
    if uh not in (1, 2):
        return 0, None
    from .jobinputs import map_paths, parse_ref

    def half_file(ref, c):
        if ref in (None, "", 0):
            return None
        try:
            jr, k = parse_ref(ref)
            return map_paths(project.job(jr), int(k or c or 0), project).get(f"half{uh}")
        except (KeyError, ValueError, TypeError):
            return None
    theirs, ours = half_file(fit.params.get("map"), fit.params.get("cls")), half_file(map_ref, cls)
    if theirs and ours and os.path.realpath(theirs) == os.path.realpath(ours):
        return uh, None
    return 0, (f"FSC_work - FSC_free not tested: {fit.name} refined the model against half map {uh} of its own map "
               f"job, and this map's half maps are other files - the model has seen neither of them alone. Set "
               f"work_half {uh} only if they are the same half sets")


@logged
def run_model_validate(project: Project, job, log=print) -> dict:
    from .voltools import _read, job_maps
    job = project.job(job)
    s = settings_of(job, ModelValidateSettings)
    path, m_all = resolve_model(project, s, job.params.get("model_job"), log=log)
    several = models_note(m_all, os.path.basename(path))
    n_alt = alternate_residues(m_all)
    m0 = m_all
    # pLDDT as B; report() is given every conformer (its clashscore counts them all, as MolProbity's of a deposited
    # model; the rest is scored on the conformer it validates), the trace the conformer validated
    m_all, pred = plddt_as_b(path, m_all, project, None if s.model else job.params.get("model_job"))
    m = one_conformer(m_all)
    jm = job_maps(project, job.params["map"], s.cls)
    vol, apix, src = jm["map"], jm["apix"], jm["source"]
    no_sharp = None                                 # use_sharpened without a sharpened map: said (was silent)
    if s.use_sharpened:
        mj = project.job(job.params["map"])
        sp = mj.find((f"class{jm['cls']:02d}_" if jm["cls"] else "") + "sharpened.mrc")
        if sp:
            vol, apix = _read(sp)
            src = sp
        else:
            no_sharp = f"use_sharpened: {mj.name} has no sharpened map - compared with its unsharpened map"
    from .voltools import cube_origin                # (a non-cubic file comes padded to a cube: its origin moves)
    origin = tuple(float(x) for x in s.origin_a) if s.origin_a else tuple(cube_origin(src, apix, vol.shape[0]))
    ex = map_extras(project, job.params["map"], s.cls)
    lr = None
    if ex["localres"]:
        lr_v, lr_ap = _read(ex["localres"])
        lr = lr_v if lr_v.shape == vol.shape and abs(lr_ap - apix) < 1e-3 * apix else None
    res = s.resolution_a or 0.0
    contour = s.contour if s.contour else ex["contour"]
    h1, h2, notes = jm["half1"], jm["half2"], [x for x in (no_sharp, several) if x]
    fit = project.job(job.params["model_job"]) if job.params.get("model_job") not in (None, "", 0) else None
    mf = mirrored_fit(project, fit) if not s.model else None   # (the fit, or the fit behind a refinement of its model)
    if mf is not None:
        # the fit placed the model in the mirrored map: compare with that map (and mirrored halves)
        from .voltools import flip_hand
        flip = (lambda x: None if x is None else (lambda y: y.cpu().numpy() if torch.is_tensor(y) else np.asarray(y))(
            flip_hand(x)))
        vol, h1, h2, lr = flip(vol), flip(h1), flip(h2), flip(lr)
        src = _flipped_map(mf)
        notes.append(f"{mf.name} placed the model in the mirrored map: compared with the mirrored map and half maps")
    work_half = int(s.work_half or 0)
    if not work_half:
        work_half, wh_note = inherited_work_half(project, fit, job.params["map"], s.cls)
        if wh_note:
            notes.append(wh_note)
    r = report(vol, m_all, apix, origin, h1, h2, res, work_half, s.mask_radius_a, s.q_scores, lr,
               contour, s.geometry, log=log, q_interp=s.q_interp, stated_res_a=ex["resolution_a"] or 0.0,
               ccd=project_ccd(project, log), plddt=residue_plddt(m0, pred))
    summ = dict(r["summary"], model=pathmap.rel(path, project.root) if path.startswith(str(project.root)) else path,
                map=pathmap.rel(src, project.root), origin_a=list(origin))
    if ex["contour"] and not s.contour:
        summ["contour_source"] = "EMDB recommended"
    if pred is not None:
        summ["b_from_plddt"] = pred
        notes.append(f"a predicted model ({pred['source']}): its B column is pLDDT (mean {pred['plddt_mean']}), turned "
                     f"into B factors (mean {pred['b_mean']} A^2) by {pred['rule']}; B vs local resolution reads the "
                     f"prediction's confidence, not a refined B")
    rb = restrained_by(project, fit)
    if rb:
        summ["restrained_with_same_reference"] = rb
        notes.append(f"the model was refined by {rb} under the same Top8000 Ramachandran and rotamer tables these "
                     f"checks score (Ramachandran %, rotamer outliers, Rama-Z): they say it obeys its restraints, not "
                     f"that it is right - judge it by the map (CC, Q, EMRinger) and an independent validator")
    if n_alt:
        summ["alternate_conformers"] = n_alt
        notes.append(f"{n_alt} residues have alternate conformers: validated in one each (the highest occupancy, "
                     f"then the first label)")
    summ["warnings"] = notes + warnings_for(summ)
    r["summary"] = summ
    title_ = f"{job.name} · {os.path.basename(path)}"
    rep = write_report(project, job, r, path, src, apix, origin, title_)
    write_trace(job.out("model_trace.json"), m, apix, origin, pathmap.rel(src, project.root), r)
    if job.params.get("compare") not in (None, "", 0):
        other = project.job(job.params["compare"]).find("report.json")
        if other:
            with open(other, encoding="utf-8") as f:
                cmp = compare_reports(json.load(f), rep)
            cmp["other"] = project.job(job.params["compare"]).name
            with open(job.out("compare.json"), "w", encoding="utf-8") as f:
                json.dump(_jsonable(cmp), f)
            summ["compare"] = dict(job=cmp["other"], matched=cmp["matched"], dq_mean=cmp.get("dq_mean"),
                                   better=cmp.get("better"), worse=cmp.get("worse"))
            if cmp.get("unlike_note"):
                summ["compare"]["unlike"] = cmp["unlike"]
                summ["warnings"] = summ["warnings"] + [f"compared with {cmp['other']}: {cmp['unlike_note']}"]
        else:                                       # (a fit / refinement made with validate off: no report)
            other_name = project.job(job.params["compare"]).name
            summ["compare"] = dict(job=other_name, missing="report.json")
            summ["warnings"] = summ["warnings"] + [f"compare: {other_name} has no model report (report.json; a job made "
                                                   "with Full report off writes none), so nothing was compared"]
    project.set_status(job, "finished", _jsonable(summ))
    return summ


def key(s: dict) -> str:
    if not s.get("atoms"):
        return ""
    out = f"FSC 0.5 {s.get('map_model_masked_0.5_a', '')} Å"
    if s.get("q_mean") is not None:
        out += f" · Q {s['q_mean']:.2f}"
    return out + warn_mark(s)


def _q_draw(path, uniq, qr, title_):
    from .plotstyle import T, grid_y, plt, title, top
    chains = np.array([u.split(":")[0] for u in uniq])
    num = np.array([u.split(":")[1] for u in uniq])
    order = np.lexsort((np.array([int("".join(c for c in x if c.isdigit() or c == "-") or 0) for x in num]), chains))
    fig, ax = plt.subplots(figsize=(8.0, 3.4))
    fig.subplots_adjust(left=0.09, right=0.98, top=top(fig, 0.75), bottom=0.16)
    q = qr[order]
    ch = chains[order]
    x = np.arange(len(q))
    for i, c in enumerate(np.unique(ch)):
        sel = ch == c
        ax.plot(x[sel], q[sel], ".", ms=3, color=T.series[i % len(T.series)], label=f"chain {c}" if c else "residues")
    ax.axhline(0.3, color=T.ink3, lw=1, ls=(0, (4, 3)))
    ax.set_ylim(-0.2, 1.0)
    ax.set_xlabel("residue (in chain order)")
    ax.set_ylabel("Q-score")
    grid_y(ax)
    if len(np.unique(ch)) <= 6:
        ax.legend(loc="lower right", fontsize=8, frameon=False)
    title(fig, "Q-score per residue", title_ + f" · median {np.nanmedian(qr):.2f}")
    fig.savefig(path)
    plt.close(fig)


def q_figure(path, uniq, qr, title_):
    from .plotstyle import themed
    return themed(_q_draw)(path, uniq, qr, title_)


def _chain_x(t: dict):
    """x positions along the sequence, chain after chain with a gap of 10 between chains; chain label positions."""
    ch = np.asarray(t["chain"]).astype(str)
    x = np.zeros(len(ch))
    ticks, pos = [], 0.0
    for c in dict.fromkeys(ch):
        sel = np.flatnonzero(ch == c)
        x[sel] = pos + np.arange(len(sel))
        ticks.append((pos + len(sel) / 2, c))
        pos += len(sel) + 10
    return x, ticks


def _res_draw(path, t, summ, title_):
    from .plotstyle import STATUS, T, grid_y, plt, title, top
    x, ticks = _chain_x(t)
    q = np.array([np.nan if v is None else v for v in t["q"]], float)
    cc = np.array([np.nan if v is None else v for v in t["cc"]], float)
    fig, axs = plt.subplots(2, 1, figsize=(8.4, 4.6), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=top(fig, 0.75), bottom=0.11, hspace=0.12)
    bad = np.zeros(len(x), bool)
    if "rama" in t:
        bad |= np.asarray(t["rama"]) == 0
    if "clashes" in t:
        bad |= np.asarray(t["clashes"]) > 0
    for ax, y, lab, ref in ((axs[0], q, "Q-score", summ.get("q_expected")), (axs[1], cc, "CC (residue)", None)):
        ax.plot(x, y, ".", ms=2.5, color=T.series[0], label=lab)
        ok = bad & np.isfinite(y)
        if ok.any():
            ax.plot(x[ok], y[ok], "x", ms=4, color=STATUS["serious"], label="geometry outlier / clash")
        if ref is not None:
            ax.axhline(ref, color=T.ink3, lw=1, ls=(0, (4, 3)), label=f"expected at {summ.get('resolution_a')} Å")
        ax.set_ylabel(lab)
        ax.set_ylim(-0.2, 1.0)
        grid_y(ax)
    axs[0].legend(loc="lower right", fontsize=8, frameon=False, ncol=3)
    if len(ticks) <= 30:
        axs[1].set_xticks([p for p, _ in ticks])
        axs[1].set_xticklabels([c for _, c in ticks], fontsize=8)
    axs[1].set_xlabel("residue (chain after chain)")
    title(fig, "Per-residue fit", title_ + f" · Q {summ.get('q_mean', float('nan')):.2f} · CC_mask "
          f"{summ.get('cc_mask', float('nan')):.2f}")
    fig.savefig(path)
    plt.close(fig)


def residue_figure(path, t, summ, title_):
    from .plotstyle import themed
    return themed(_res_draw)(path, t, summ, title_)


def _rama_draw(path, t, title_):
    from .modelgeom import RAMA_CLASSES, rama_grid
    from .plotstyle import STATUS, T, plt, title, top
    phi = np.array([np.nan if v is None else v for v in t["phi"]], float)
    psi = np.array([np.nan if v is None else v for v in t["psi"]], float)
    cls = np.asarray(t["rama_class"]).astype(str)
    rama = np.asarray(t["rama"])
    fig, axs = plt.subplots(2, 3, figsize=(11.0, 7.0))
    fig.subplots_adjust(left=0.05, right=0.99, top=top(fig, 0.8), bottom=0.15, wspace=0.25)
    names = dict(general="General", gly="Glycine", ileval="Ile / Val", prepro="Before proline", transpro="Trans proline", cispro="Cis proline")
    for ax, c in zip(axs.flat, RAMA_CLASSES):
        g, step = rama_grid(c)
        ax.imshow(g.T, origin="lower", extent=(-180, 180, -180, 180), cmap=T.density, vmin=-0.4, vmax=2.6,
                  interpolation="nearest", aspect="equal")
        sel = (cls == c) & np.isfinite(phi) & np.isfinite(psi)
        ok = sel & (rama > 0)
        ax.plot(phi[ok], psi[ok], ".", ms=1.6, color=T.ink2)
        out = sel & (rama == 0)
        ax.plot(phi[out], psi[out], "o", ms=3.5, mfc="none", mec=STATUS["critical"])
        n_ = int(sel.sum())
        ax.set_title(f"{names[c]} · {n_}" + (f" · {int(out.sum())} outliers" if out.any() else ""), fontsize=9,
                     color=T.ink2)
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_yticks([-180, -90, 0, 90, 180])
        ax.tick_params(labelsize=7)
        ax.set_xlabel("φ (°)", fontsize=8)
        if c == "general":
            ax.set_ylabel("ψ (°)", fontsize=8)
    nr = int((rama >= 0).sum())
    sub = (f"favoured {100 * (rama == 2).sum() / max(nr, 1):.1f} % · allowed {100 * (rama == 1).sum() / max(nr, 1):.1f} %"
           f" · outliers {100 * (rama == 0).sum() / max(nr, 1):.2f} % of {nr}")
    title(fig, "Ramachandran plot", title_ + " · " + sub)
    fig.savefig(path)
    plt.close(fig)


def rama_figure(path, t, title_):
    from .plotstyle import themed
    return themed(_rama_draw)(path, t, title_)


def _b_draw(path, t, summ, title_):
    from .plotstyle import T, grid_y, plt, title, top
    b = np.array([np.nan if v is None else v for v in t["b"]], float)
    lr = np.array([np.nan if v is None else v for v in t["localres"]], float)
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    fig.subplots_adjust(left=0.13, right=0.97, top=top(fig, 0.75), bottom=0.13)
    ok = np.isfinite(b) & np.isfinite(lr) & (lr > 0)
    ax.plot(lr[ok], b[ok], ".", ms=2.5, color=T.series[0])
    ax.set_xlabel("local resolution at the residue (Å)")
    ax.set_ylabel("B-factor (Å²)")
    grid_y(ax)
    rho = summ.get("b_localres_spearman")
    title(fig, "B-factor vs local resolution", title_ + (f" · Spearman ρ {rho:.2f}" if rho is not None else ""))
    fig.savefig(path)
    plt.close(fig)


def bfactor_figure(path, t, summ, title_):
    from .plotstyle import themed
    return themed(_b_draw)(path, t, summ, title_)


def spec():
    """The ModelValidate entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("ModelValidate", "map vs atomic model: map-model FSC (model mask), FSC_work / FSC_free, CC_mask / "
                   "CC_volume / CC_peaks, Q-scores and CC per residue, atom inclusion, the model's geometry "
                   "(Ramachandran, bonds, clashes); optionally compared with an earlier model's report",
                   ModelValidateSettings,
                   (Input("map", (), kind="map", doc="the job whose map (and half maps) the model is compared with"),
                    Input("model_job", MODEL_JOBS, optional=True, require=("model",),
                          doc="a job holding the model (a fit into the map); or the model setting"),
                    Input("compare", REPORT_JOBS, optional=True,
                          doc="an earlier validation (or fit) of a model of the same structure: both reports side by "
                              "side, per-residue differences")),
                   model_validate_job, run_model_validate, key=key,
                   figures=("model_fsc.png", "residue_scores.png", "ramachandran.png", "qscore.png", "emringer.png"),
                   holds=())


MODEL_JOBS = ("FitModel", "ModelFromSequence", "Structor", "RefineModel", "ImportMap")   # jobs holding an atomic model (model_file;
# an ImportMap only with a PDB entry: model_job inputs require "model")
REPORT_JOBS = ("ModelValidate", "FitModel", "ModelFromSequence", "Structor", "RefineModel")    # jobs with a model report (report.json)
FIT_JOBS = ("FitModel", "ModelFromSequence", "Structor")   # jobs that place a model in a map (fitted.cif, map_fitted_into.mrc, hand_flipped)
