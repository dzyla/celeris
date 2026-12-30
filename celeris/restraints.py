# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Geometry restraints for refinement of atomic models (modelrefine.py): library, topology, riding hydrogens, validation.

The library (celeris/restraint_data) holds Celeris's own entries for the 20 amino acids, MSE, SEP, the RNA nucleotides,
PSU, 2MG, AMP, ADP and BCL, the peptide and phosphodiester link blocks and the C-terminus / sugar-pucker modifications
(measured in PDB entries on the CCD's topology: scripts/make_monomer_restraints.py), geostd's values for other modified
residues, DNA nucleotides, sugars and ligands (scripts/build_restraints.py), and Top8000's rotamer and Ramachandran tables; glycosidic links: glycans.link_restraints.
`build(model)` turns a Model into index arrays; everything else here takes coordinates.

    bonds (d - d0)^2 / s^2     angles (a - a0)^2 / s^2 (true angle, degrees)     torsions, wrapped to the period
    chirality (V - V0)^2 / 0.2^2, V0 from the ideal bonds and angles; "both" centres |V|     planes: smallest eigenvalue / s^2

A residue with no library entry (a ligand) takes the ideal geometry of its PDB Chemical Component Dictionary entry when its
atom names match it; otherwise it is restrained to its own input geometry: bonds found by distance, 1-3 distances,
chiral volumes (reported in `self_restrained`): never dropped. Waters and ions are tethered to their input positions.
Hydrogens are never read from the model: `ride(x)` places them from their heavy atoms by connectivity, differentiably, so
that nonbonded energy and the clash count see the atoms MolProbity's Reduce would add. Rotatable OH / SH / NH3 hydrogens and His
ring NH are left out (Reduce optimises those).
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import torch

_DATA = os.path.join(os.path.dirname(__file__), "restraint_data")
_LIB, _GRIDS = None, None


def _prepare(m: dict) -> dict:
    m["ix"] = {a: i for i, a in enumerate(m["atoms"])}
    m["_arr"] = {
        "bonds": np.asarray([b[:2] for b in m["bonds"]], int).reshape(-1, 2),
        "bv": np.asarray([b[2:] for b in m["bonds"]], float).reshape(-1, 2),
        "angles": np.asarray([b[:3] for b in m["angles"]], int).reshape(-1, 3),
        "av": np.asarray([b[3:] for b in m["angles"]], float).reshape(-1, 2),
    }
    return m


# the factor on the sigmas of the library's own entries (restraint_data SOURCES.json "celeris_monomers": the amino acids,
# MSE / SEP / PSU / 2MG / AMP / ADP / BCL, every link and modification; not the RNA nucleotides, measured at their spread
# in both, nor geostd's entries): the file holds 1.0 x the measured spread; RefineModel jobs made before settings
# version 7 refined at 1.5 x (LEGACY_SIGMA_SCALE) and keep it when run again or opened in the editor (set_sigma_scale)
LEGACY_SIGMA_SCALE = 1.5
SIGMA_SCALE = 1.0
_RAW_SIGMAS: list = []          # (row, sigma as in the file) of every scaled term
# The factor is the process's (it rewrites the library's rows), so one reentrant lock makes each build see one factor:
# using_sigma_scale holds it for its whole scope, and build, restraints_update.update, user_key and set_sigma_scale take
# it, so a topology built on another thread waits until a scope at another factor has ended (an editor engine's builds,
# a legacy job's refinement run in this process) instead of reading its rows half-way.
import threading as _threading
_LOCK = _threading.RLock()


def _locked(fn):
    """fn under _LOCK (the library's factor and rows stay as they are while it runs)."""
    import functools

    @functools.wraps(fn)
    def run(*a, **kw):
        with _LOCK:
            return fn(*a, **kw)
    return run


def library() -> dict:
    global _LIB
    if _LIB is None:
        with gzip.open(os.path.join(_DATA, "monomers.json.gz"), "rt") as f:
            lib = json.load(f)
        _dna_phosphate(lib["monomers"])
        _purine_base(lib["monomers"])
        try:
            with open(os.path.join(_DATA, "SOURCES.json"), encoding="utf-8") as f:
                own = json.load(f).get("celeris_monomers", {}).get("monomers", [])
        except (OSError, ValueError):
            own = []
        blocks = [lib["monomers"][c] for c in own if c in lib["monomers"] and c not in ("A", "C", "G", "U")]
        blocks += list(lib.get("links", {}).values()) + list(lib.get("mods", {}).values())
        _RAW_SIGMAS[:] = [(row, row[-1]) for b in blocks for key in ("bonds", "angles", "planes") for row in b.get(key, [])]
        _LIB = lib
        if SIGMA_SCALE != 1.0:
            _scale(SIGMA_SCALE)
        for m in _LIB["monomers"].values():
            _prepare(m)
    return _LIB


def _scale(k: float):
    for row, raw in _RAW_SIGMAS:
        row[-1] = raw if k == 1.0 else round(raw * k, 4)


def set_sigma_scale(k: float = 1.0):
    """The library's own entries at k x their measured spread in this process (1.0: as the file holds them; RefineModel
    jobs of settings version <= 6: LEGACY_SIGMA_SCALE). Topologies built after the call use it."""
    global SIGMA_SCALE
    k = float(k or 1.0)
    with _LOCK:
        if k == SIGMA_SCALE:
            return
        SIGMA_SCALE = k
        if _LIB is not None:
            _scale(k)
            for m in _LIB["monomers"].values():
                if m.get("_arr") is not None:
                    _prepare(m)


# user dictionaries (ligandcif.py: AceDRG / eLBOW / Grade / RDKit restraint files) put into the library for this process:
# a ligand the library lacks, or one that replaces the library's entry of that code (the replaced one is kept to restore)
_USER: dict = {}
_REPLACED: dict = {}


def register_monomers(mons: dict) -> list:
    """These entries (ligandcif.to_monomer's form) used by build / ideal / validation from now on in this process; an
    entry of a code the library has replaces it. Returns the codes."""
    lib = library()["monomers"]
    for code, m in mons.items():
        m = _prepare(dict(m))
        if code in lib and code not in _USER:
            _REPLACED[code] = lib[code]
        lib[code] = m
        _USER[code] = m
    return sorted(mons)


def unregister_monomers(codes=None):
    """User entries taken out again (all when codes is None); the library's own entries they replaced come back."""
    lib = library()["monomers"]
    for code in list(_USER if codes is None else codes):
        if code not in _USER:
            continue
        del _USER[code]
        if code in _REPLACED:
            lib[code] = _REPLACED.pop(code)
        else:
            lib.pop(code, None)


def user_monomers() -> dict:
    return dict(_USER)


# a residue neither the library nor a user dictionary has (a ligand): its restraints from the PDB Chemical Component
# Dictionary when a lookup is set (ligandcif.ccd_monomer through a job's project: name -> entry or None); without one, or
# without an entry (offline, unknown code, a polymer-linking compound), its own input geometry as before (_self_restrain).
# Context-local (contextvars): an editor engine's scope never leaks into another's or into code that runs after it.
import contextvars as _cv
_CCD_VAR: _cv.ContextVar = _cv.ContextVar("celeris_ccd_lookup", default=None)
CCD_KEY = "ccd3"                      # in user_key() while a lookup is set: topologies built with CCD entries are not reused
                                      # without one (and the other way round); a topology also records which entries it
                                      # was built from (Topology.ccd_resolved: modelzone's cache checks them again)


def ccd_lookup():
    """The CCD lookup set in this context (None: none)."""
    return _CCD_VAR.get()


def set_ccd_lookup(fn):
    """name -> restraint entry (or None) for residues the library lacks, from now on in this context (None: off)."""
    _CCD_VAR.set(fn)


class using_ccd:
    """with using_ccd(fn): ... - the lookup fn inside (this context only), the previous one afterwards."""

    def __init__(self, fn):
        self.fn, self.token = fn, None

    def __enter__(self):
        self.token = _CCD_VAR.set(self.fn)
        return self

    def __exit__(self, *exc):
        _CCD_VAR.reset(self.token)
        return False


def ccd_signature(mon) -> str:
    """What a CCD entry was built from, for caches: its file's size and mtime ("-" for a miss)."""
    if mon is None:
        return "-"
    p = (mon.get("user") or {}).get("path") or ""
    try:
        st = os.stat(p)
        return f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return "?"


def atom_name(raw, mon) -> str:
    """A model atom's name as the entry names it (match_atoms' rule for one atom)."""
    raw = str(raw).strip().replace("*", "'")
    nm = _name(raw)
    if mon is not None and nm not in mon["ix"]:
        alt = mon.get("alt") or {}
        if raw in mon["ix"]:
            return raw
        if nm in alt and alt[nm] in mon["ix"]:
            return alt[nm]
        if raw in alt and alt[raw] in mon["ix"]:
            return alt[raw]
    return nm


def match_atoms(names_raw, mon) -> dict:
    """{entry atom name: position in names_raw} of a residue's heavy atoms against a library / dictionary entry - the
    one rule refinement (build) and validation (modelval.ligand_geometry) use: _name's normal form (O1P -> OP1, * -> '),
    the file's own spelling when the entry has that one and not the normal form, an entry's unambiguous alternate name
    (mon["alt"]: the CCD's alt_atom_id) when neither matches; the first position of a repeated name."""
    at = {}
    for k, r_ in enumerate(names_raw):
        at.setdefault(atom_name(r_, mon), k)
    return at


# centre - terminal O lengths either protonation state can have (A): a group's oxygen keeps the model's own geometry only
# inside this range with its angles at the centre within PROT_ANGLE_DEG; outside it the input is wrong, not a state, and
# the CCD's target repairs it (a 1 A-perturbed IHP kept P-O 1.10 - 2.05 A as input otherwise)
PROT_BOND_RANGE = {"P": (1.43, 1.66), "S": (1.40, 1.62), "AS": (1.60, 1.80), "SE": (1.55, 1.75), "C": (1.17, 1.40)}
PROT_ANGLE_DEG = (95.0, 130.0)


def prot_free(mon, h_names, xyz_of) -> set:
    """The oxygens of prot_unresolved whose own geometry is kept: those whose bond to the centre is within
    PROT_BOND_RANGE and whose angles at the centre (to its other heavy neighbours present) are within PROT_ANGLE_DEG.
    xyz_of: atom name -> coordinates of this residue's heavy atoms (missing: not kept)."""
    out = set()
    unres = prot_unresolved(mon, h_names)
    if not unres:
        return out
    A, ix = mon["atoms"], mon["ix"]
    nb = {}
    for i, j, *_ in mon["bonds"]:
        nb.setdefault(A[i], set()).add(A[j])
        nb.setdefault(A[j], set()).add(A[i])
    for c, g in (mon.get("prot") or {}).items():
        el = str(mon["el"][ix[c]]).upper() if c in ix else ""
        lo, hi = PROT_BOND_RANGE.get(el, (0.0, 9.0))
        pc = xyz_of.get(c)
        for o in g:
            po = xyz_of.get(o)
            if o not in unres or pc is None or po is None:
                continue
            d = float(np.linalg.norm(po - pc))
            ok = lo <= d <= hi
            for y in nb.get(c, ()):
                py = xyz_of.get(y)
                if not ok or y == o or py is None:
                    continue
                u, w = po - pc, py - pc
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(u @ w / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-12))))))
                ok = PROT_ANGLE_DEG[0] <= ang <= PROT_ANGLE_DEG[1]
            if ok:
                out.add(o)
    return out


def prot_unresolved(mon, h_names) -> set:
    """Terminal oxygens of a CCD entry's protonation groups (mon["prot"]: phosphate, sulfate, carboxylate ...) whose
    state the model does not say - it does not hold every hydrogen the entry puts on that group's oxygens (a model
    without hydrogens says none). Their bonds and angles are restrained to the model's own geometry, not the CCD's one
    drawn state (build), and not scored against it (modelval.ligand_geometry)."""
    h_names = set(h_names or ())
    out = set()
    for c, g in (mon or {}).get("prot", {}).items():
        need = {h for hs in g.values() for h in hs}
        if not h_names or not need <= h_names:
            out |= set(g)
    return out


_WITHOUT: dict = {}


def without_atoms(mon, free: set) -> dict:
    """mon without the terms (bonds, angles, torsions, riding hydrogens) that involve these atoms (cached)."""
    key = (id(mon), frozenset(free))
    if key in _WITHOUT:
        return _WITHOUT[key][1]
    fi = {mon["ix"][a] for a in free if a in mon["ix"]}
    out = dict(mon)
    out["bonds"] = [b for b in mon["bonds"] if b[0] not in fi and b[1] not in fi]
    out["angles"] = [a for a in mon["angles"] if not {a[0], a[1], a[2]} & fi]
    out["tors"] = [t_ for t_ in mon["tors"] if not {t_[0], t_[1], t_[2], t_[3]} & fi]
    out["h"] = {a: v for a, v in (mon.get("h") or {}).items() if a not in free}
    out = _prepare(out)
    _WITHOUT[key] = (mon, out)                   # (the entry kept alive with its key)
    return out


def residue_hydrogens(model) -> dict:
    """{(chain, number, residue name): hydrogen names} of a model as read (build strips them first)."""
    el = np.asarray(model.element).astype(str)
    out = {}
    for k in np.flatnonzero(np.isin(np.char.upper(np.char.strip(el)), ("H", "D"))):
        key = (str(model.chain[k]).strip(), str(model.resseq[k]).strip(), str(model.resname[k]).strip())
        out.setdefault(key, set()).add(str(model.name[k]).strip())
    return out


def ccd_covers(mon, at: dict) -> bool:
    """A CCD entry is used for a residue only when at least half of its heavy atoms carry the entry's names (else the
    model names them otherwise: its own input geometry) - build's gate, and validation's."""
    return mon is None or not mon.get("ccd") or 2 * sum(a in mon["ix"] for a in at) >= len(at)


def user_key() -> str:
    """A digest of the user entries registered now and of a sigma factor other than 1 ("" for neither): caches of built
    topologies include it."""
    if not _USER:
        return _key_suffix()
    import hashlib
    h = hashlib.blake2b(digest_size=12)
    for code in sorted(_USER):
        m = _USER[code]
        h.update(json.dumps([code, m["atoms"], m.get("el"), m.get("et"), m.get("group"), m["bonds"], m["angles"], m["tors"],
                             m["chir"], m["planes"], m.get("h")],
                            sort_keys=True, default=str).encode())
    return h.hexdigest() + _key_suffix()


def _key_suffix() -> str:
    """The sigma factor (when not 1) and the CCD lookup's version (when one is set: ligands built from the PDB CCD by
    ligandcif.from_ccd CCD_KEY; their files are the project's models/ccd/ entries, fetched once and kept)."""
    return ("" if SIGMA_SCALE == 1.0 else f"s{SIGMA_SCALE:g}") + (CCD_KEY if ccd_lookup() is not None else "")


class using_sigma_scale:
    """with using_sigma_scale(k): ... - the library's own sigmas at k x the measured spread inside, as before after.
    Holds _LOCK for the whole scope: no other thread builds a topology meanwhile (nor at this factor after it)."""

    def __init__(self, k):
        self.k, self.before = float(k or 1.0), None

    def __enter__(self):
        _LOCK.acquire()
        try:
            self.before = SIGMA_SCALE
            set_sigma_scale(self.k)
        except BaseException:
            _LOCK.release()
            raise
        return self

    def __exit__(self, *exc):
        try:
            set_sigma_scale(self.before)
        finally:
            _LOCK.release()
        return False


class using_monomers:
    """with using_monomers(mons): ... - registered inside, the library as before afterwards (a job run inline)."""

    def __init__(self, mons: dict):
        self.mons = dict(mons or {})
        self.before = {}

    def __enter__(self):
        self.before = {c: _USER[c] for c in self.mons if c in _USER}
        register_monomers(self.mons)
        return self

    def __exit__(self, *exc):
        unregister_monomers([c for c in self.mons if c not in self.before])
        if self.before:
            register_monomers(self.before)
        return False


PUCKER_KINDS = ("rna", "dna")        # sugar-pucker restraints (mods rna2p / rna3p) for DNA too (measured on both; with the earlier mods: deposited 7pf4 angles 1.38 -> 1.12, 9mys 1.22 -> 1.08 (Phenix reads 0.99 / 0.98))
PHOSPHATE = {"P", "OP1", "OP2", "O5'", "C5'"}


def _dna_phosphate(mons: dict):
    """geostd's DNA entries describe a free 5'-monophosphate (P-O5' 1.72 - 1.73, P-OP 1.52 A, O5'-P-OP 100 - 105 deg): in a
    chain the phosphodiester is RNA's (Parkinson et al. 1996: P-O5' 1.593, P-OP 1.485 A, O5'-P-OP 110.7 deg). Refinement
    held DNA at the free-nucleotide values, and phenix.validation_cryoem read P-O5' 0.13 A long in every residue (bond rmsd
    0.017 - 0.022 on two DNA-protein models). The bonds and angles among P, OP1, OP2, O5', C5' are taken from C (Celeris's
    own entry, measured in RNA structures <= 1.5 A); OP3's, kept for a 5' end, are left as they are. In a chain the phosphodiester link block (Celeris's
    own, measured in DNA structures <= 1.2 A: scripts/make_monomer_restraints.py) then sets the bonds and angles at P
    (P-O5' 1.592, P-OP 1.481, O3'-P 1.597 A; O5'-P-OP 109.2 / 107.3, O3'-P-OP 107.2 / 109.3, O3'-P-O5' 103.4,
    OP1-P-OP2 119.3, C3'-O3'-P 121.8, P-O5'-C5' 120.0 deg), so the 110.7 deg above is not what is restrained. Earlier,
    40 DNA-only crystal structures finer than 1.1 A (RCSB, ~500 phosphates) read P-O5' 1.595 +- 0.024,
    P-OP 1.477 / 1.480 +- 0.03, O3'-P 1.596 +- 0.027 A; O5'-P-OP 109.3 / 108.1 +- 3, OP1-P-OP2 118.8 +- 3.3, C5'-O5'-P
    119.8 +- 2.9, C3'-O3'-P 121.5 +- 3.1 deg."""
    rna = mons.get("C")
    if rna is None:
        return
    ra = rna["atoms"]
    rb = {frozenset((ra[b[0]], ra[b[1]])): b[2:] for b in rna["bonds"]}
    rg = {(ra[g[0]], ra[g[1]], ra[g[2]]): g[3:] for g in rna["angles"]}
    rg.update({k[::-1]: v for k, v in list(rg.items())})
    for m in mons.values():
        if m.get("group", "").lower() != "dna":
            continue
        a = m["atoms"]
        for b in m["bonds"]:
            k = frozenset((a[b[0]], a[b[1]]))
            if k <= PHOSPHATE and k in rb:
                b[2:] = list(rb[k])
        for g in m["angles"]:
            k = (a[g[0]], a[g[1]], a[g[2]])
            if set(k) <= PHOSPHATE and k in rg:
                g[3:] = list(rg[k])


# The purine of 2MG, AMP and ADP is G's / A's ring. Their entries were measured in PDB entries that carry these residues
# (scripts/make_monomer_restraints.py sets 2mg <= 3.0 A, amp / adp <= 1.5 A), which were refined against dictionaries
# with another ring (the CCP4 library's AMP / ADP: C4 - C5 1.49 A), so the measured ring sits between that and the real
# one: 2MG C4 - C5 1.469 A, C5 - C4 - N3 119.1 deg; AMP 1.456, 120.7; ADP 1.435, 122.3 - where G / A, measured in RNA
# chains <= 1.5 A, read 1.376 / 1.381 A and 128.8 / 127.0 deg (Parkinson et al. 1996: 1.379 / 1.383, 128.6 / 126.8;
# geostd's 2MG: 1.382, 128.75). Bonds and angles among these atoms take the parent's value and sigma.
PURINE_BASE = frozenset(("N1", "C2", "N3", "C4", "C5", "C6", "N7", "C8", "N9", "N2", "O6", "N6", "C1'"))
PURINE_PARENT = {"2MG": "G", "AMP": "A", "ADP": "A"}


def _purine_base(mons: dict):
    for code, parent in PURINE_PARENT.items():
        m, q = mons.get(code), mons.get(parent)
        if m is None or q is None:
            continue
        qa, a = q["atoms"], m["atoms"]
        qb = {frozenset((qa[b[0]], qa[b[1]])): b[2:] for b in q["bonds"]}
        qg = {(qa[g[0]], qa[g[1]], qa[g[2]]): g[3:] for g in q["angles"]}
        qg.update({k[::-1]: v for k, v in list(qg.items())})
        for b in m["bonds"]:
            k = frozenset((a[b[0]], a[b[1]]))
            if k <= PURINE_BASE and k in qb:
                b[2:] = list(qb[k])
        for g in m["angles"]:
            k = (a[g[0]], a[g[1]], a[g[2]])
            if set(k) <= PURINE_BASE and k in qg:
                g[3:] = list(qg[k])


def grids() -> dict:
    """Top8000 percentile grids (float32, per residue class): {key: (lo, hi, array)}."""
    global _GRIDS
    if _GRIDS is None:
        d = np.load(os.path.join(_DATA, "top8000.npz"))
        meta = json.loads(str(d["meta"]))
        _GRIDS = dict(rota_map=meta["rota_map"])
        for k in d.files:
            if k == "meta":
                continue
            lo, hi = meta[k]
            a = d[k]
            if k.startswith("smooth"):
                v = a.astype(np.float32) / 50.0
            else:
                steps = float(np.iinfo(a.dtype).max - 1)        # (16 bits; a file of 8-bit values: 254 steps)
                v = np.where(a > 0, 10.0 ** ((a.astype(np.float64) - 1) / steps * 7 - 7), 0.0).astype(np.float32)
            _GRIDS[k] = (np.asarray(lo, float), np.asarray(hi, float), v)
    return _GRIDS


CHI = {"ARG": ("N CA CB CG", "CA CB CG CD", "CB CG CD NE", "CG CD NE CZ"), "ASN": ("N CA CB CG", "CA CB CG OD1"),
       "ASP": ("N CA CB CG", "CA CB CG OD1"), "CYS": ("N CA CB SG",), "GLN": ("N CA CB CG", "CA CB CG CD", "CB CG CD OE1"),
       "GLU": ("N CA CB CG", "CA CB CG CD", "CB CG CD OE1"), "HIS": ("N CA CB CG", "CA CB CG ND1"),
       "ILE": ("N CA CB CG1", "CA CB CG1 CD1"), "LEU": ("N CA CB CG", "CA CB CG CD1"),
       "LYS": ("N CA CB CG", "CA CB CG CD", "CB CG CD CE", "CG CD CE NZ"), "MET": ("N CA CB CG", "CA CB CG SD", "CB CG SD CE"),
       "PHE": ("N CA CB CG", "CA CB CG CD1"), "PRO": ("N CA CB CG", "CA CB CG CD", "CB CG CD N"), "SER": ("N CA CB OG",),
       "THR": ("N CA CB OG1",), "TRP": ("N CA CB CG", "CA CB CG CD1"), "TYR": ("N CA CB CG", "CA CB CG CD1"), "VAL": ("N CA CB CG1",)}
# residues read as a standard one for rotamers and Ramachandran
ROT_ALIAS = {"MSE": "MET", "SEP": "SER", "TPO": "THR", "PTR": "TYR", "CSO": "CYS", "MLY": "LYS", "CME": "CYS", "KCX": "LYS",
             "HYP": "PRO", "ALY": "LYS", "M3L": "LYS"}
ALIAS_ATOM = {"MSE": {"SD": "SE"}}
# residues of unknown type (deposited cryo-EM models trace them as poly-UNK backbone): restrained as alanine when their
# atoms are N, CA, C, O (CB, OXT) - without an entry they kept their input geometry, broken bonds of a perturbed or
# rebuilt start included (TRPV1 3J5P: MolProbity bond rmsd 0.018 A from 40 such residues)
UNKNOWN_AA = frozenset(("UNK",))
# the last chi of these is defined modulo 180
SYM_CHI = {"PHE": 1, "TYR": 1, "ASP": 1, "GLU": 2}
ALPHA_SUGAR = {"MAN", "FUC", "GLA", "GLC", "NDG", "A2G", "SIA", "XYS", "RAM", "ARA", "IDR", "GL0"}
SUGAR_GROUPS = ("saccharide", "pyranose", "furanose")
WATER = ("HOH", "WAT", "DOD", "H2O", "SOL")
IONS = {"NA", "K", "MG", "CA", "ZN", "MN", "FE", "FE2", "CU", "CU1", "NI", "CO", "CL", "BR", "IOD", "CD", "HG", "SR", "RB", "CS", "LI", "BA"}
# Disulfide, measured in the protein set of scripts/make_monomer_restraints.py (219 disulfides, crystal structures <= 1.0 A;
# its `write` prints them): SG-SG 2.050 +- 0.020 A, CB-SG-SG 103.5 +- 1.8 deg, CB-SG-SG-CB two-fold with wells at -85.3 and
# +94.7 deg (sd 9.4, held at the torsion floor 15). A smaller set, 209 disulfides of 30 structures, read -88 +- 17 / +88 +- 21 deg.
SS_BOND, SS_ANGLE, SS_TORSION = (2.050, 0.02), (103.5, 1.8), (-85.3, 15.0, 2)
# Probe's radii (Word et al. 1999), electron-cloud hydrogens (Deis et al. 2013's lengths as geostd stores them)
RADII = {"C": 1.75, "N": 1.55, "O": 1.40, "S": 1.80, "SE": 1.90, "P": 1.80, "F": 1.30, "CL": 1.75, "BR": 1.95, "I": 2.15,
         "MG": 0.70, "ZN": 0.75, "CA": 1.00, "NA": 1.00, "K": 1.33, "MN": 0.65, "FE": 0.65, "CU": 0.70, "NI": 0.65, "CO": 0.65}
R_C_SP2, R_H_POLAR, R_H_AROM, R_H_APOLAR = 1.65, 1.00, 1.00, 1.17
# A metal ion and an atom that coordinates it (N, O, S / Se of another residue) are in contact at the coordination
# distance, not at the radii's sum: Zn 0.75 + S 1.80 less the contact term's margin starts repelling at 2.40 A, a Zn -
# S(Cys) bond is 2.31 A, Zn - N(His) 2.03 (repelled from 2.15), Cu - S 2.15 (from 2.35). Distances of Harding 2006
# (Acta Cryst. D62, 678: the shortest of water / carboxylate / carbonyl O, His N, Cys S per metal); another metal or
# pair: the radii's sum less METAL_COORD_ALLOW. pair_r0 takes the smaller of this and the radii's sum.
METAL_COORD = {"NA": {"O": 2.38}, "MG": {"O": 2.07}, "K": {"O": 2.74}, "CA": {"O": 2.36},
               "MN": {"O": 2.15, "N": 2.21, "S": 2.35}, "FE": {"O": 2.04, "N": 2.16, "S": 2.30},
               "CO": {"O": 2.05, "N": 2.14, "S": 2.25}, "CU": {"O": 1.99, "N": 2.02, "S": 2.15},
               "ZN": {"O": 1.99, "N": 2.03, "S": 2.31}}
METAL_COORD_ALLOW = 0.25
# The contact term repels from the contact distance less its margin (modelrefine.NB_MARGIN), so a metal's contact distance
# is its coordination distance plus that margin: the repulsion starts at the coordination distance. At the coordination
# distance itself (the first form of this rule) the density pulled each ion onto the onset, 0.15 A inside: row 67's zinc
# sites (37XD, 9WQ7, 9WDW) refined to Zn - S 2.13 - 2.17 and Zn - N 1.87 - 1.90 A, Phenix's bond rmsd 0.0068 -> 0.0126.
METAL_ONSET_MARGIN = 0.15                           # = modelrefine.NB_MARGIN (tests/test_restraints.py checks it)
METAL_LIGAND = {"N": 0, "O": 1, "S": 2, "SE": 2}


def metal_elements() -> dict:
    """{element: contact radius} of the metals: RADII's, else Probe's ion radius (modelh's table)."""
    from .modelh import _PROBE
    return {e: RADII.get(e, r) for e, (r, _c, kind) in _PROBE.items() if kind == "M" and e not in ("SI", "TE", "SB", "GE")}


def metal_contacts(el, n_all: int):
    """Per atom (heavy atoms el, then hydrogens up to n_all): the row of its metal in the table (-1: not a metal), its
    column as a coordinating atom (-1: none), and the table (metals, 3) of contact distances (METAL_COORD plus
    METAL_ONSET_MARGIN: the contact term's repulsion starts at the coordination distance)."""
    met = metal_elements()
    order = sorted(met)
    row = np.full(n_all, -1, np.int64)
    col = np.full(n_all, -1, np.int64)
    el = np.asarray(el).astype(str)
    for k, e in enumerate(order):
        row[:len(el)][el == e] = k
    for e, c in METAL_LIGAND.items():
        col[:len(el)][el == e] = c
    tab = np.zeros((len(order), 3), np.float32)
    lig_r = {0: RADII["N"], 1: RADII["O"], 2: RADII["S"]}
    for k, e in enumerate(order):
        for c, name in enumerate(("N", "O", "S")):
            tab[k, c] = METAL_COORD.get(e, {}).get(name, met[e] + lig_r[c] - METAL_COORD_ALLOW) + METAL_ONSET_MARGIN
    return row, col, tab
COV = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05, "P": 1.07, "SE": 1.20, "F": 0.57, "CL": 1.02, "BR": 1.20, "I": 1.39}


@__import__("functools").lru_cache(maxsize=8192)
def _name(a: str) -> str:                         # (cached: the links' atom names are looked up ~40 times per residue)
    return a.replace("*", "'").replace("O1P", "OP1").replace("O2P", "OP2").replace("O3P", "OP3")


def monomer_of(res: str) -> dict | None:
    return library()["monomers"].get(res)


def chiral_volume(da, db, dc, a_ab, a_ac, a_bc) -> float:
    """Volume of the tetrahedron from three bond lengths and the angles between them (degrees)."""
    ca, cb, cc = (math.cos(math.radians(x)) for x in (a_ab, a_ac, a_bc))
    return da * db * dc * math.sqrt(max(1e-9, 1 + 2 * ca * cb * cc - ca * ca - cb * cb - cc * cc))


@dataclass
class Topology:
    """Index arrays over the heavy atoms of the model (hydrogens are ridden: indices >= n)."""
    model: object                   # heavy atoms only (modelval.Model)
    keep: np.ndarray                # their indices in the input model
    n: int = 0
    x0: np.ndarray = None
    el: np.ndarray = None
    names: np.ndarray = None
    atom_res: np.ndarray = None
    res_name: list = field(default_factory=list)
    res_kind: list = field(default_factory=list)
    res_atoms: list = field(default_factory=list)   # {name: index}
    bonds: np.ndarray = None
    bond_v: np.ndarray = None
    angles: np.ndarray = None
    ang_v: np.ndarray = None
    tors: np.ndarray = None
    tor_v: np.ndarray = None                        # (T, 3): value, sigma, period
    chir: np.ndarray = None
    chir_v: np.ndarray = None                       # ideal signed volume (0 sign: |V|); chir_abs mask
    chir_abs: np.ndarray = None
    planes: dict = field(default_factory=dict)      # {k: (P, k) atoms}, sigma per plane
    plane_s: dict = field(default_factory=dict)
    phi: np.ndarray = None
    psi: np.ndarray = None
    rama_res: np.ndarray = None
    rama_cls: list = field(default_factory=list)    # validation class per entry
    chi: dict = field(default_factory=dict)         # {res: (residue indices, (R, nchi, 4))}
    cbeta: np.ndarray = None                        # (C, 4) N, CA, C, CB atoms
    omega: np.ndarray = None
    omega_cis: np.ndarray = None
    tether: np.ndarray = None                       # waters, ions
    riding: dict = field(default_factory=dict)      # geometry type -> arrays
    n_h: int = 0
    radius: np.ndarray = None                       # heavy + ridden hydrogens
    polar_h: np.ndarray = None
    acceptor: np.ndarray = None
    hb_role: np.ndarray = None                      # heavy + ridden H: bit 1 H-bond donor, bit 2 acceptor (pair_r0)
    excl: np.ndarray = None                         # sorted i * N + j (i < j)
    links: dict = field(default_factory=dict)
    self_restrained: list = field(default_factory=list)
    ccd_restrained: list = field(default_factory=list)       # residue names restrained to their CCD entry (ligandcif.from_ccd)
    ccd_resolved: dict = field(default_factory=dict)         # residue name -> ccd_signature of what the lookup gave (a miss: "-")
    ss: list = field(default_factory=list)          # disulfides bonded: residue-key pairs (disulfide.py)
    ss_info: dict = field(default_factory=dict)     # what decided them (disulfide.bonded_pairs)
    protein: np.ndarray = None
    ca: np.ndarray = None
    bonded: np.ndarray = None                       # all covalent heavy pairs (incl. those only used for connectivity)
    chir_tag: np.ndarray = None                     # (phase, residue) of each chir row as build made it (_Tagged)
    plane_tag: dict = field(default_factory=dict)   # per plane (phase, residue, its place in that step), {k: (P, 3)}
    self_restrained_res: list = field(default_factory=list)   # the residue of each self_restrained entry
    res_info: dict = None                           # modelgeom.residues of the heavy atoms
    build_args: dict = None                         # build's arguments (restraints_update: what the topology was made for)


def _kind(name: str, mon: dict | None) -> str:
    if name in WATER:
        return "water"
    if name in IONS:
        return "ion"
    if mon is None:
        return "ligand"
    g = mon["group"].lower()
    if "peptide" in g or g == "peptide":
        return "protein"
    if "rna" in g and "dna" not in g:
        return "rna"
    if "dna" in g:
        return "dna"
    if any(s in g for s in SUGAR_GROUPS):
        return "sugar"
    return "ligand"


def _dih(p0, p1, p2, p3) -> np.ndarray:
    if np.ndim(p0) == 1:                          # one dihedral (the build's loops): plain floats, ~5x faster than numpy's
        return _dih1(p0, p1, p2, p3)              # small-array calls (26k of them for a 100k-atom model)
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.clip(np.linalg.norm(b1, axis=-1, keepdims=True), 1e-9, None)
    v = b0 - (b0 * b1).sum(-1, keepdims=True) * b1
    w = b2 - (b2 * b1).sum(-1, keepdims=True) * b1
    return np.degrees(np.arctan2((np.cross(b1, v) * w).sum(-1), (v * w).sum(-1)))


def _dih1(p0, p1, p2, p3) -> float:
    a0, a1, a2 = float(p0[0]) - float(p1[0]), float(p0[1]) - float(p1[1]), float(p0[2]) - float(p1[2])
    c0, c1, c2 = float(p2[0]) - float(p1[0]), float(p2[1]) - float(p1[1]), float(p2[2]) - float(p1[2])
    d0, d1, d2 = float(p3[0]) - float(p2[0]), float(p3[1]) - float(p2[1]), float(p3[2]) - float(p2[2])
    nb = max(math.sqrt(c0 * c0 + c1 * c1 + c2 * c2), 1e-9)
    c0, c1, c2 = c0 / nb, c1 / nb, c2 / nb
    pa = a0 * c0 + a1 * c1 + a2 * c2
    v0, v1, v2 = a0 - pa * c0, a1 - pa * c1, a2 - pa * c2
    pd = d0 * c0 + d1 * c1 + d2 * c2
    w0, w1, w2 = d0 - pd * c0, d1 - pd * c1, d2 - pd * c2
    x = v0 * w0 + v1 * w1 + v2 * w2
    y = (c1 * v2 - c2 * v1) * w0 + (c2 * v0 - c0 * v2) * w1 + (c0 * v1 - c1 * v0) * w2
    return math.degrees(math.atan2(y, x))


class _Tagged(list):
    """A list of terms that notes, for each one appended, the step of build that made it (`cur`: (phase, residue) -
    phase 0 a residue's own terms, 1 the link to the next residue, 2 a glycosidic link): restraints_update puts the
    terms of an edited model's untouched residues and of the rebuilt ones back in build's order by it."""

    def __init__(self):
        super().__init__()
        self.tags, self.cur = [], (0, -1)

    def append(self, v):
        super().append(v)
        self.tags.append(self.cur)


class _Terms:
    """Terms collected while building; a later term on the same atoms replaces an earlier one (mods)."""

    def __init__(self):
        self.bonds, self.angles, self.tors, self.chir, self.planes = {}, {}, {}, _Tagged(), _Tagged()

    def at(self, phase: int, residue: int):
        """Terms appended from here on are tagged (phase, residue) (_Tagged)."""
        self.chir.cur = self.planes.cur = (phase, residue)

    def bond(self, a, b, d, s):
        self.bonds[(min(a, b), max(a, b))] = (d, s)

    def angle(self, a, b, c, v, s):
        self.angles[(min(a, c), b, max(a, c))] = (v, s)

    def tor(self, a, b, c, d, v, s, p):
        self.tors[(a, b, c, d)] = (v, s, p)


def _apply_mon(t: _Terms, mon: dict, at: dict):
    a = mon["atoms"]
    amap = np.array([at.get(x, -1) for x in a], int)
    for i, j, d, s in mon["bonds"]:
        if amap[i] >= 0 and amap[j] >= 0:
            t.bond(int(amap[i]), int(amap[j]), d, s)
    for i, j, k, v, s in mon["angles"]:
        if amap[i] >= 0 and amap[j] >= 0 and amap[k] >= 0:
            t.angle(int(amap[i]), int(amap[j]), int(amap[k]), v, s)
    for i, j, k, l, v, s, p, _id in mon["tors"]:
        if amap[i] >= 0 and amap[j] >= 0 and amap[k] >= 0 and amap[l] >= 0:
            t.tor(int(amap[i]), int(amap[j]), int(amap[k]), int(amap[l]), v, s, p or 1)
    for c, i, j, k, sg in mon["chir"]:
        if min(amap[c], amap[i], amap[j], amap[k]) >= 0:
            t.chir.append((int(amap[c]), int(amap[i]), int(amap[j]), int(amap[k]), sg))
    for g, s in mon["planes"]:
        q = amap[np.asarray(g, int)]
        q = q[q >= 0]
        if len(q) >= 4:
            t.planes.append((q.tolist(), s))


def _apply_mod(t: _Terms, mod: dict, at: dict):
    for a, b, d, s in mod["bonds"]:
        if a in at and b in at:
            t.bond(at[a], at[b], d, s)
    for a, b, c, v, s in mod["angles"]:
        if a in at and b in at and c in at:
            t.angle(at[a], at[b], at[c], v, s)
    for a, b, c, d, v, s, p, _id in mod["tors"]:
        if a in at and b in at and c in at and d in at:
            t.tor(at[a], at[b], at[c], at[d], v, s, p or 1)


def _apply_link(t: _Terms, lk: dict, at1: dict, at2: dict, drop=()):
    def g(q):
        return (at1 if q[0] == 1 else at2).get(_name(q[1]))
    for a, b, d, s in lk["bonds"]:
        if g(a) is not None and g(b) is not None:
            t.bond(g(a), g(b), d, s)
    for a, b, c, v, s in lk["angles"]:
        if None not in (g(a), g(b), g(c)):
            t.angle(g(a), g(b), g(c), v, s)
    for a, b, c, d, v, s, p, nm in lk["tors"]:
        if nm in drop:
            continue
        if None not in (g(a), g(b), g(c), g(d)):
            t.tor(g(a), g(b), g(c), g(d), v, s, p or 1)
    for c, a, b, d, sg in lk["chir"]:
        if None not in (g(c), g(a), g(b), g(d)):
            t.chir.append((g(c), g(a), g(b), g(d), sg))
    for atoms, s in lk["planes"]:
        q = [g(x) for x in atoms]
        q = [x for x in q if x is not None]
        if len(q) >= 4:
            t.planes.append((q, s))


SELF_PLANAR_A = 0.05      # a self-restrained group counts as planar when its atoms lie this close (rms, A) to their plane
SELF_PLANE_SIGMA = 0.02   # its plane restraint (geostd's aromatic planes)
SELF_CHIRAL_A3 = 0.5      # a 3-connected C / P / S / Se this far (A^3, |signed volume|) from flat keeps its input hand


def _rings(nb: dict, max_size: int = 6) -> list:
    """The smallest rings (<= max_size atoms) through each bond of a small graph (local indices)."""
    out = set()
    for u in nb:
        for v in nb[u]:
            if v < u:
                continue
            prev, front = {v: None}, [v]           # shortest v -> u path without the bond u - v
            while front and u not in prev and len(prev) < 200:
                nxt = []
                for a in front:
                    for b in nb[a]:
                        if b not in prev and not (a == v and b == u):
                            prev[b] = a
                            nxt.append(b)
                front = nxt
            if u in prev:
                ring, a = [], u
                while a is not None:
                    ring.append(a)
                    a = prev[a]
                if 3 <= len(ring) <= max_size:
                    out.add(tuple(sorted(ring)))
    return [list(r) for r in out]


def _plane_rms(p: np.ndarray) -> float:
    c = p - p.mean(0)
    return float(np.sqrt(max(np.linalg.eigvalsh(c.T @ c)[0], 0.0) / len(p)))


def _self_restrain(t: _Terms, x: np.ndarray, el: np.ndarray, idx: list, extra=None):
    """Restrain atoms to their own input geometry: bonds by distance + 1-3 distances as angles; a 3-connected C, P, S
    or Se that is pyramidal keeps its hand (chiral volume of the input's sign, its size from those bonds and angles); a
    3-connected centre that is flat, and rings of <= 6 atoms that are flat, stay flat with their substituents (planes,
    SELF_PLANE_SIGMA). Without the last two a ligand without a library entry could invert a centre or pucker an aromatic
    ring while its bonds and angles stayed (1-3 distances do not fix a hand: tests/test_restraints.py)."""
    idx = np.asarray(idx, int)
    extra = None if extra is None else set(extra)
    if len(idx) < 2:
        return
    d = np.linalg.norm(x[idx][:, None] - x[idx][None], axis=2)
    cov = np.array([COV.get(e, 1.0) for e in el[idx]])
    A = (d < (cov[:, None] + cov[None] + 0.45)) & (d > 0.4)
    nb = {i: [] for i in range(len(idx))}
    for i, j in zip(*np.nonzero(A)):
        if i < j:
            if extra is None or idx[i] in extra or idx[j] in extra:
                t.bond(int(idx[i]), int(idx[j]), float(d[i, j]), 0.02)
            nb[i].append(j)
            nb[j].append(i)
    for c, ns in nb.items():
        for u in range(len(ns)):
            for w in range(u + 1, len(ns)):
                p, q = x[idx[ns[u]]] - x[idx[c]], x[idx[ns[w]]] - x[idx[c]]
                ang = math.degrees(math.acos(np.clip(np.dot(p, q) / (np.linalg.norm(p) * np.linalg.norm(q)), -1, 1)))
                atoms = (int(idx[ns[u]]), int(idx[c]), int(idx[ns[w]]))
                if extra is None or any(a in extra for a in atoms):
                    t.angle(*atoms, ang, 3.0)
    planes = set()
    for c, ns in nb.items():
        if len(ns) != 3 or (extra is not None and not any(int(idx[a]) in extra for a in [c] + ns)):
            continue
        p0 = x[idx[c]]
        a, b, d = (x[idx[k]] - p0 for k in ns)
        vol = float(np.dot(a, np.cross(b, d)))
        if abs(vol) >= SELF_CHIRAL_A3:
            if el[idx[c]] in ("C", "P", "S", "SE"):          # (an amine's N inverts freely)
                t.chir.append((int(idx[c]), int(idx[ns[0]]), int(idx[ns[1]]), int(idx[ns[2]]), 1 if vol > 0 else -1))
        elif _plane_rms(x[idx[[c] + ns]]) < SELF_PLANAR_A:
            planes.add(tuple(sorted([c] + ns)))
    # a bond between two flat (sp2) atoms flat in the input with its substituents stays flat: a conjugated double bond
    # whose atom has only two heavy neighbours (no hydrogens here) has no flat centre to keep its twist otherwise - GFP's
    # chromophore turned its phenol about the methylidene bridge by 4 A in refinement
    def _sp2(i):
        ns = nb[i]
        if len(ns) == 3:
            return _plane_rms(x[idx[[i] + ns]]) < SELF_PLANAR_A
        if len(ns) == 2:
            p_, q_ = x[idx[ns[0]]] - x[idx[i]], x[idx[ns[1]]] - x[idx[i]]
            ang = math.degrees(math.acos(np.clip(np.dot(p_, q_) / (np.linalg.norm(p_) * np.linalg.norm(q_)), -1, 1)))
            return SP2_ANGLE_MIN < ang < 170.0
        return False
    for i, ns in nb.items():
        for j in ns:
            if j < i or len(ns) < 2 or len(nb[j]) < 2 or not (_sp2(i) and _sp2(j)):
                continue
            group = sorted({i, j} | set(ns) | set(nb[j]))
            if extra is not None and not any(int(idx[a]) in extra for a in group):
                continue
            if len(group) >= 5 and _plane_rms(x[idx[group]]) < SELF_PLANAR_A:
                planes.add(tuple(group))
    for ring in _rings(nb):
        if len(ring) < 5:
            continue
        group = sorted(set(ring) | {k for r_ in ring for k in nb[r_]})
        if extra is not None and not any(int(idx[a]) in extra for a in group):
            continue
        if _plane_rms(x[idx[ring]]) < SELF_PLANAR_A and _plane_rms(x[idx[group]]) < 2 * SELF_PLANAR_A:
            planes.add(tuple(group))
    for g in sorted(planes):
        t.planes.append(([int(idx[k]) for k in g], SELF_PLANE_SIGMA))


KEEP_LINK_A = 8.0                  # keep_links: a peptide link kept this far
COV_LINK_TOL = 0.35                # a self-restrained molecule's covalent bond to another residue: within the radii's sum + this
SP2_ANGLE_MIN = 113.0              # _self_restrain: a 2-connected atom this open (or wider) is taken as sp2
# Bonds the radii's sum misses by 0.07 A or more (it reads P - O 1.73, S - O 1.71, an ester's C - O 1.42): single-bond
# lengths of Allen et al. 1987 (J. Chem. Soc. Perkin Trans. 2, S1): phosphate / sulfonate esters and amides, and the
# bond of a carbonyl carbon (an acyl-enzyme's ester, an isopeptide's amide, a thioester)
COV_POLAR = {("O", "P"): 1.60, ("N", "P"): 1.68, ("O", "S"): 1.58, ("N", "S"): 1.63}
COV_ACYL = {"O": 1.34, "N": 1.33, "S": 1.76}
NUCLEOTIDE_ATOMS = frozenset(("P", "O5'", "C5'", "C4'", "C3'", "O3'", "C1'"))
LINK_ANY_A = 1.9                   # a self-restrained residue's C - N contact with its chain neighbour taken as a bond;
LINK_NEAR_A = 3.0                  # up to this when they are numbered next to each other (a chromophore that replaced
                                   # three residues is numbered 66 between 64 and 68; its ideal shape leaves its ends ~2.5 A
                                   # from the neighbours until refined)


def _covalent_length(el, a: int, b: int, x, bonds: dict, d0: float) -> float:
    """The length of a bond between atoms a and b of two residues (build's "covalent" links): COV_POLAR's for a P / S to
    an O / N, COV_ACYL's for a carbonyl carbon (one with a terminal O within 1.33 A among `bonds`) to an O / N / S, else
    d0 (the covalent radii's sum)."""
    key = tuple(sorted((str(el[a]), str(el[b]))))
    if key in COV_POLAR:
        return COV_POLAR[key]
    for c, o in ((a, b), (b, a)):
        if el[c] == "C" and el[o] in COV_ACYL:
            nb = [q if p == c else p for p, q in bonds if c in (p, q)]
            n_of = lambda k: sum(1 for p, q in bonds if k in (p, q))               # noqa: E731
            if any(el[k] == "O" and n_of(k) == 1 and np.linalg.norm(x[k] - x[c]) < 1.33 for k in nb):
                return COV_ACYL[str(el[o])]
    return d0


def link_length(el, a: int, b: int, x, bonds) -> float:
    """The target of a covalent bond the user makes between atoms a and b (the editor's Bond, a ligand placed with a
    link): the covalent radii's sum, or _covalent_length's value for a P / S to an O / N and for a carbonyl carbon (an
    isopeptide 1.33 A, not 1.47)."""
    d0 = COV.get(str(el[a]), 0.77) + COV.get(str(el[b]), 0.77)
    return float(_covalent_length(el, a, b, x, bonds, d0))


def build(model, cis_limit_deg: float = 60.0, no_library=(), keep_links=(), disulfides: str = "auto", log=None) -> Topology:
    """Topology of a model: heavy atoms in order; links found from names and distances in these coordinates. no_library: residue
    names treated as unknown (restrained to their input geometry), to measure what their library entries do. keep_links:
    "chain:number" of residues whose peptide link to the next number is kept up to KEEP_LINK_A (an edit's start, e.g. a
    cis / trans turn, may stretch it past the 4 A that finds links in a model as read; the refinement closes it).
    disulfides (disulfide.bonded_pairs): auto = the model's records (model.ss: mmCIF struct_conn / PDB SSBOND) + pairs with
    SG - SG < 3 A; keep = the records only; list = model.ss exactly (the editor's list); off = none. T.ss: the pairs bonded."""
    from . import modelgeom as mg
    from . import modelval as mv
    lib = library()
    keep = np.flatnonzero(~np.isin(model.element.astype(str), ("H", "D")))
    res_h = residue_hydrogens(model) if len(keep) < len(model) else {}     # (for CCD protonation groups: prot_unresolved)
    m = mv.subset(model, keep)
    r = mg.residues(m)
    x = np.asarray(m.xyz, float)
    nm = np.array([_name(s) for s in m.name.astype(str)], dtype="<U16")   # (wide: an entry's alias may be longer than the file's names)
    el = m.element.astype(str)
    n = len(m)
    T = Topology(model=m, keep=keep, n=n, x0=x.astype(np.float32), el=el, names=nm, atom_res=r["atom_res"].copy())
    names = r["name"].astype(str)
    chain = r["chain"].astype(str)
    numi = mg.resnum_int(r["num"])
    t = _Terms()
    rs = []
    for i, (s, e, name) in enumerate(zip(r["start"], r["end"], names)):
        at = {}
        mon = None if name in no_library else lib["monomers"].get(name)
        alias = False
        if mon is None and name in UNKNOWN_AA and name not in no_library and \
                {_name(str(a)) for a in m.name[s:e]} <= set(lib["monomers"]["ALA"]["ix"]) | {"OXT"}:
            mon, alias = lib["monomers"]["ALA"], True   # an unknown residue modelled as backbone (+ CB): alanine's restraints
        look = ccd_lookup()
        if mon is None and name not in no_library and name not in UNKNOWN_AA and look is not None \
                and name not in WATER and name not in IONS:
            try:
                mon = look(name)                        # (the PDB CCD's ideal geometry: ligandcif.ccd_monomer)
            except Exception as exc:                    # noqa: BLE001 - its own geometry as before, said (not `e`: the
                mon = None                              # residue's end index, which the handler would unbind)
                if log:
                    log(f"[restraints] {name}: no CCD restraints ({type(exc).__name__}: {exc})")
            T.ccd_resolved[name] = ccd_signature(mon)  # (a hit or a miss: modelzone's topology cache checks them again)
        for k in range(s, e):
            if mon is not None:                 # (match_atoms' rule: O1P / O2P / O3P of a lipid or ligand stay as its
                nm[k] = atom_name(m.name[k], mon)   # entry names them; a CCD entry's alternate names)
            if nm[k] in at:
                raise ValueError(f"{chain[i]}:{r['num'][i]}:{name} has multiple positions for {nm[k]}: restraints are "
                                 "built on one conformer per residue - Celeris refines each residue's highest-occupancy "
                                 "conformer and writes the others back (modelval.park_for_refinement / unpark), and "
                                 "scores one (modelval.one_conformer); this caller passed every conformer")
            at.setdefault(nm[k], k)
        if not ccd_covers(mon, at):
            if log:                                     # (the model names its atoms otherwise: its own geometry)
                log(f"[restraints] {chain[i]}:{r['num'][i]}:{name}: most atom names are not the CCD entry's - "
                    "restrained to its own input geometry")
            mon = None
        rs.append(dict(i=i, name=name, at=at, mon=mon, kind=_kind(name, mon), s=int(s), e=int(e), alias=alias))
    T.res_name = [q["name"] for q in rs]
    T.res_kind = [q["kind"] for q in rs]
    het_res = np.array([bool(np.all(np.asarray(m.het)[s_:e_])) for s_, e_ in zip(r["start"], r["end"])], bool)
    T.res_atoms = [q["at"] for q in rs]
    tether, nh_extra = [], {}
    sr_res = []                                 # the residue of each T.self_restrained entry
    # residues
    for q in rs:
        at, mon = q["at"], q["mon"]
        t.at(0, q["i"])
        if q["kind"] in ("water", "ion"):
            tether += list(range(q["s"], q["e"]))
            continue
        if mon is None:
            T.self_restrained.append(q["name"])
            sr_res.append(q["i"])
            _self_restrain(t, x, el, list(range(q["s"], q["e"])))
            continue
        free = set()
        if mon.get("ccd") and mon.get("prot"):  # (a protonation group the model does not say: its own geometry)
            free = prot_free(mon, res_h.get((chain[q["i"]], str(r["num"][q["i"]]).strip(), q["name"]), ()),
                             {a: x[k] for a, k in at.items()})
        _apply_mon(t, without_atoms(mon, free) if free else mon, at)
        if mon.get("ccd"):
            T.ccd_restrained.append(q["name"])
        extra = [k for a, k in at.items() if (a not in mon["ix"] or a in free) and a != "OXT"]
        if "OXT" in at and "COO" in lib["mods"]:
            _apply_mod(t, lib["mods"]["COO"], at)
        if extra:                       # atoms the library entry does not have: their own geometry
            T.self_restrained.append(f"{q['name']}+")
            sr_res.append(q["i"])
            _self_restrain(t, x, el, list(at.values()), extra=extra)
        if q["kind"] in PUCKER_KINDS and {"C5'", "C4'", "C3'", "O3'"} <= set(at):
            d = _dih(*[x[at[a]] for a in ("C5'", "C4'", "C3'", "O3'")])
            q["pucker"] = "rna3p" if abs(d) < 115 else "rna2p"
            base = "pur" if q["name"] in ("A", "G", "I", "DA", "DG", "DI") else "pyr" if q["name"] in ("C", "U", "DC", "DT", "DU") else ""
            mod = lib["mods"].get(f"{q['pucker']}_{base}") or lib["mods"].get(q["pucker"])
            _apply_mod(t, mod, at)
            for mt in lib["mods"][q["pucker"]]["tors"]:      # the pucker's torsions are in the plain mod
                a, b, c, dd, v, s, p, _ = mt
                if a in at and b in at and c in at and dd in at:
                    t.tor(at[a], at[b], at[c], at[dd], v, s, p or 1)
    # polymer links, in file order
    ph, ps, rres, rcl, om, omcis = [], [], [], [], [], []
    pep_next = np.full(len(rs), -1, int)
    links = {}

    def add(lk, a, b, drop=()):
        _apply_link(t, lib["links"][lk], rs[a]["at"], rs[b]["at"], drop)
        links[lk] = links.get(lk, 0) + 1

    def numbered_next(q):                               # residue q + 1 numbered after q: the next number, or the same
        dn = numi[q + 1] - numi[q]                      # number with an insertion code (64 -> 64A, 64A -> 64B)
        return dn == 1 or (dn == 0 and str(r["num"][q + 1]) != str(r["num"][q]))

    def goes_on_from(q):                                # residue q's C joined on to the next residue: same chain,
        if q + 1 >= len(rs) or chain[q] != chain[q + 1] or not 0 <= numi[q + 1] - numi[q] <= 1:   # numbered next, a
            return False                                # residue with a CA (not an ion), its N within 4 A (one
        nxt = rs[q + 1]                                 # without an N: any of its N atoms, a chromophore's N1)
        cq = rs[q]["at"].get("C")
        nq = [nxt["at"]["N"]] if "N" in nxt["at"] else [k for k in nxt["at"].values() if el[k] == "N"]
        if cq is None or not nq or "CA" not in nxt["at"] or nxt["kind"] not in ("protein", "ligand"):
            return False
        return float(np.min(np.linalg.norm(x[nq] - x[cq], axis=1))) < 4.0
    def nucleotide(q):                                  # a nucleotide of the library, or a residue the library lacks
        return q["kind"] in ("rna", "dna") or (         # with a nucleotide's sugar-phosphate atoms (a modified base):
            q["kind"] == "ligand" and NUCLEOTIDE_ATOMS <= set(q["at"]))   # its O3' - P bond is the phosphodiester link's
    for i in range(len(rs) - 1):
        a, b = rs[i], rs[i + 1]
        t.at(1, i)
        if chain[i] != chain[i + 1]:
            continue
        ata, atb = a["at"], b["at"]
        if "C" in ata and "N" in atb and "CA" in ata and "CA" in atb and a["kind"] in ("protein", "ligand") and b["kind"] in ("protein", "ligand"):
            d = np.linalg.norm(x[ata["C"]] - x[atb["N"]])
            kept = d < KEEP_LINK_A and keep_links and f"{chain[i]}:{r['num'][i]}" in keep_links
            # a stretched link (2.5 - 4 A) needs a chain that goes on: not after a C-terminus (OXT), not to a HETATM
            # residue that itself goes on to nothing (a free amino acid, SAH or SAM numbered after the chain's last
            # residue, touching it; a modified residue inside the chain, MSE, keeps its links; one ending a chain
            # stretched keeps it only through keep_links)
            goes_on = "OXT" not in ata and not (het_res[i + 1] and not goes_on_from(i + 1))
            if d < 2.5 or (numbered_next(i) and ((d < 4.0 and goes_on) or kept)):
                w = _dih(x[ata["CA"]], x[ata["C"]], x[atb["N"]], x[atb["CA"]])
                cis = abs(float(w)) < cis_limit_deg
                pro = b["name"] == "PRO" or (b["mon"] is not None and "CD" in b["mon"]["ix"] and "PRO" in b["name"])
                lk = ("PCIS" if pro else "CIS") if cis else ("PTRANS" if pro else "TRANS")
                add(lk, i, i + 1, drop=("phi", "psi"))
                pep_next[i] = i + 1
                om.append((ata["CA"], ata["C"], atb["N"], atb["CA"]))
                omcis.append(cis)
        if "O3'" in ata and "P" in atb and nucleotide(a) and nucleotide(b):
            d = np.linalg.norm(x[ata["O3'"]] - x[atb["P"]])
            if d < 2.6 or (numbered_next(i) and d < 4.0 and a["kind"] in ("rna", "dna") and b["kind"] in ("rna", "dna")):
                add(a.get("pucker", "p") if a["kind"] == "rna" else "p", i, i + 1)
    # a residue the library lacks (self-restrained: a chromophore's N1 / C3, a modified residue's own names; or an UNK on
    # alanine's entry whose peptide link lacks an atom, a missing CA) bonded to its
    # chain neighbour: the shortest C - N contact under LINK_ANY_A becomes a peptide-like bond (only where the atoms already
    # touch - an unbonded pair that close would be a clash)
    for i in range(len(rs) - 1):
        a, b = rs[i], rs[i + 1]
        own = lambda q: q["mon"] is None or q["alias"] or bool(q["mon"].get("ccd"))   # noqa: E731 (a CCD ligand: its
        if chain[i] != chain[i + 1] or pep_next[i] >= 0 or not (own(a) or own(b)):        # entry holds no link either)
            continue
        if a["kind"] not in ("protein", "ligand") or b["kind"] not in ("protein", "ligand"):
            continue
        ia = [k for k in a["at"].values() if el[k] == "C"]
        ib = [k for k in b["at"].values() if el[k] == "N"]
        if not ia or not ib:
            continue
        D = np.linalg.norm(x[ia][:, None] - x[ib][None], axis=2)
        p_, q_ = np.unravel_index(int(np.argmin(D)), D.shape)
        # up to LINK_NEAR_A only inside a chain, the first not a C-terminus: two amino acids (backbone N, CA, C: two
        # modified residues in a row), or a residue between library amino acids (a chromophore numbered 66 between 64
        # and 68). Two ligands numbered one after the other (lipids, detergents), or a ligand after a chain's last
        # residue, only touch
        aa_like = lambda q: {"N", "CA", "C"} <= set(q["at"])                         # noqa: E731
        lib_prot = lambda k: (0 <= k < len(rs) and chain[k] == chain[i] and rs[k]["kind"] == "protein"   # noqa: E731
                              and not own(rs[k]))

        def touches(p, q):                              # residue q follows p in the chain, numbered next, C - N close
            if not (0 <= p < len(rs) and 0 <= q < len(rs)) or chain[p] != chain[i] or chain[q] != chain[i]:
                return False
            if not 0 <= numi[q] - numi[p] <= 2 or "protein" not in (rs[p]["kind"], rs[q]["kind"]):   # (184A, 184)
                return False
            cp = [k for k in rs[p]["at"].values() if el[k] == "C"]
            nq = [k for k in rs[q]["at"].values() if el[k] == "N"]
            return bool(cp and nq) and float(np.min(np.linalg.norm(x[cp][:, None] - x[nq][None], axis=2))) < LINK_NEAR_A
        chained = (aa_like(a) and aa_like(b)) or (lib_prot(i) and lib_prot(i + 2) and touches(i + 1, i + 2)) \
            or (lib_prot(i + 1) and lib_prot(i - 1) and touches(i - 1, i))
        if D[p_, q_] < LINK_ANY_A or (D[p_, q_] < LINK_NEAR_A and 0 < numi[i + 1] - numi[i] <= 2 and chained
                                      and "OXT" not in a["at"]):
            t.bond(int(ia[p_]), int(ib[q_]), 1.33, 0.02)
            links["any C-N"] = links.get("any C-N", 0) + 1
    # a molecule the library lacks bonded to another residue (a covalent inhibitor on a Ser OG / Cys SG, a group on a
    # side chain): each of its atoms within the covalent radii's sum + COV_LINK_TOL of another residue's (not a water's
    # or an ion's) is restrained at that sum - an unbonded pair that close would be a clash
    from scipy.spatial import cKDTree as _KD
    other = np.array([k for q in rs if q["kind"] not in ("water", "ion") for k in q["at"].values()], int)
    if len(other):
        tree_all = _KD(x[other])
        res_of = np.full(len(x), -1, int)
        for qi, q in enumerate(rs):
            for k in q["at"].values():
                res_of[k] = qi
        for qi, q in enumerate(rs):
            if (q["mon"] is not None and not q["mon"].get("ccd") and not q["mon"].get("user")) or q["kind"] != "ligand":
                continue
            for k in q["at"].values():
                for j in tree_all.query_ball_point(x[k], 2.4):
                    b = int(other[j])
                    if res_of[b] == qi or (min(k, b), max(k, b)) in t.bonds:
                        continue
                    d0 = COV.get(el[k], 0.77) + COV.get(el[b], 0.77)
                    if np.linalg.norm(x[k] - x[b]) < d0 + COV_LINK_TOL:
                        t.bond(int(k), b, float(_covalent_length(el, k, b, x, t.bonds, d0)), 0.02)
                        links["covalent"] = links.get("covalent", 0) + 1
    # the user's links between any two atoms (Model.links: the editor's Bond): a bond at its target (covalent: link_length
    # unless given; a metal site: the distance it was made at), so the pair and its neighbours are no contact either
    ulinks = getattr(model, "links", None) or []
    if ulinks:
        kix = {f"{str(m.chain[k]).strip()}:{str(m.resseq[k]).strip()}:{str(m.name[k]).strip()}": k for k in range(n)}
        for lk in ulinks:
            a, b = kix.get(str(lk[0])), kix.get(str(lk[1]))
            if a is None or b is None or a == b:
                continue
            kind = str(lk[2]) if len(lk) > 2 else "covale"
            d0 = lk[3] if len(lk) > 3 and lk[3] is not None else link_length(el, int(a), int(b), x, t.bonds)
            t.bond(int(a), int(b), float(d0), 0.02 if kind == "covale" else 0.05)
            links["user " + kind] = links.get("user " + kind, 0) + 1
    # phi / psi
    for i in range(len(rs)):
        p = i - 1
        if p < 0 or pep_next[p] != i or pep_next[i] < 0:
            continue
        nx = pep_next[i]
        ati, atp, atn = rs[i]["at"], rs[p]["at"], rs[nx]["at"]
        ph.append((atp["C"], ati["N"], ati["CA"], ati["C"]))
        ps.append((ati["N"], ati["CA"], ati["C"], atn["N"]))
        rres.append(i)
        w = _dih(x[atp["CA"]], x[atp["C"]], x[ati["N"]], x[ati["CA"]])
        rcl.append((rs[i]["name"], rs[nx]["name"], w))     # (classes in one call below: per residue it was 0.2 s / 100k atoms)
    # disulfides (disulfide.bonded_pairs: the file's records, the distance rule, or the editor's own list)
    from . import disulfide as ds_
    ss_pairs, T.ss_info = ds_.bonded_pairs(m, x, declared=ds_.pairs_of(m.ss), mode=disulfides, log=log)
    C = ds_.cysteines(m) if ss_pairs else {}
    for a, b in ss_pairs:
        ca, cb = C[a], C[b]
        t.bond(ca["SG"], cb["SG"], *SS_BOND)
        t.angle(ca["CB"], ca["SG"], cb["SG"], *SS_ANGLE)
        t.angle(cb["CB"], cb["SG"], ca["SG"], *SS_ANGLE)
        t.tor(ca["CB"], ca["SG"], cb["SG"], cb["CB"], *SS_TORSION)
        links["SS"] = links.get("SS", 0) + 1
    T.ss = list(ss_pairs)
    # glycans: a sugar's anomeric carbon bonded to an O / N of another residue (glycans.link_restraints: the link
    # chemistry from the sugar's own library entry, not geostd's link blocks)
    from . import glycans
    t.at(2, -1)
    n_ch, n_pl = len(t.chir), len(t.planes)
    glycans.link_restraints(t, rs, x, el, nm, r["atom_res"], links)
    for lst, n0 in ((t.chir, n_ch), (t.planes, n_pl)):   # (a glycosidic link's terms: tagged by their first atom's residue -
        for k in range(n0, len(lst)):                    # the sugar's anomeric carbon - in the sugars' order)
            first = lst[k][0] if lst is t.chir else lst[k][0][0]
            lst.tags[k] = (2, int(r["atom_res"][first]))
    # (covalent ligands were linked by distance above, the block of molecules the library lacks; other residues get no
    # distance-based link here)
    T.tether = np.asarray(tether, int)
    T.bonds = np.asarray(sorted(t.bonds), int).reshape(-1, 2)
    T.bond_v = np.asarray([t.bonds[k] for k in sorted(t.bonds)], float).reshape(-1, 2)
    ak = sorted(t.angles)
    T.angles = np.asarray(ak, int).reshape(-1, 3)
    T.ang_v = np.asarray([t.angles[k] for k in ak], float).reshape(-1, 2)
    tk = sorted(t.tors)
    T.tors = np.asarray(tk, int).reshape(-1, 4)
    T.tor_v = np.asarray([t.tors[k] for k in tk], float).reshape(-1, 3)
    # ideal chiral volumes from the restrained bonds and angles
    ch, chv, cha = [], [], []
    for c, a, b, d_, sg_ in t.chir:
        def bl(p, q_):
            return t.bonds.get((min(p, q_), max(p, q_)), (1.5, 0))[0]

        def an(p, cc, q_):
            return t.angles.get((min(p, q_), cc, max(p, q_)), (109.5, 0))[0]
        v = chiral_volume(bl(c, a), bl(c, b), bl(c, d_), an(a, c, b), an(a, c, d_), an(b, c, d_))
        ch.append((c, a, b, d_))
        chv.append(v * (sg_ if sg_ else 1))
        cha.append(sg_ == 0)
    # (self-restrained ligands' centres are in t.chir with their input's sign: _self_restrain)
    T.chir = np.asarray(ch, int).reshape(-1, 4)
    T.chir_v = np.asarray(chv, float)
    T.chir_abs = np.asarray(cha, bool)
    T.chir_tag = np.asarray(t.chir.tags, np.int64).reshape(-1, 2)
    by, seen = {}, {}
    for (g, s), tg in zip(t.planes, t.planes.tags):     # (tag: phase, residue, its place among that step's planes)
        k_ = seen[tg] = seen.get(tg, -1) + 1
        by.setdefault(len(g), []).append((g, s, (tg[0], tg[1], k_)))
    T.planes = {k: np.asarray([g for g, _, _ in v], int) for k, v in by.items()}
    T.plane_s = {k: np.asarray([s for _, s, _ in v], float) for k, v in by.items()}
    T.plane_tag = {k: np.asarray([tg for _, _, tg in v], np.int64).reshape(-1, 3) for k, v in by.items()}
    T.phi, T.psi = np.asarray(ph, int).reshape(-1, 4), np.asarray(ps, int).reshape(-1, 4)
    if rcl:
        rcl = [str(c) for c in mg.rama_class(np.array([q[0] for q in rcl]), np.array([q[1] for q in rcl]),
                                             np.array([q[2] for q in rcl], float))]
    T.rama_res, T.rama_cls = np.asarray(rres, int), rcl
    T.omega, T.omega_cis = np.asarray(om, int).reshape(-1, 4), np.asarray(omcis, bool)
    # rotamers
    for q in rs:
        name = ROT_ALIAS.get(q["name"], q["name"])
        if name not in CHI or q["kind"] != "protein":
            continue
        ren = ALIAS_ATOM.get(q["name"], {})
        rows = []
        for c in CHI[name]:
            ids = [q["at"].get(ren.get(a, a), -1) for a in c.split()]
            rows.append(ids)
        rows = np.asarray(rows, int)
        if (rows >= 0).all():
            T.chi.setdefault(name, ([], []))
            T.chi[name][0].append(q["i"])
            T.chi[name][1].append(rows)
    T.chi = {k: (np.asarray(v[0], int), np.stack(v[1])) for k, v in T.chi.items()}
    if not CHI_LIB_TORSIONS and len(T.tors) and T.chi:
        # the rotamer term covers these chis: the library's torsion about the same bond (geostd's chi torsions) is a
        # second prior on the same angle
        mid = {(int(r[1]), int(r[2])) for _, rows in T.chi.values() for rr in rows for r in rr}
        mid |= {(b, a) for a, b in mid}
        keep_t = np.array([(int(b), int(c)) not in mid for _, b, c, _ in T.tors], bool)
        T.tors, T.tor_v = T.tors[keep_t], T.tor_v[keep_t]
    # C-beta
    cb = [(q["at"]["N"], q["at"]["CA"], q["at"]["C"], q["at"]["CB"]) for q in rs   # (the ideal C-beta is an L-amino
          if q["kind"] == "protein" and all(a in q["at"] for a in ("N", "CA", "C", "CB"))  # acid's: none for a D one)
          and not str((q["mon"] or {}).get("group", "")).lower().startswith("d-")]
    T.cbeta = np.asarray(cb, int).reshape(-1, 4)
    T.ca = np.asarray([q["at"]["CA"] for q in rs if q["kind"] == "protein" and "CA" in q["at"]], int)
    T.protein = np.asarray([q["kind"] == "protein" for q in rs], bool)
    T.links = links
    T.self_restrained_res = sr_res
    T.res_info = r
    T.build_args = dict(cis_limit_deg=cis_limit_deg, no_library=tuple(no_library), keep_links=set(keep_links or ()),
                        disulfides=disulfides, ss=None if m.ss is None else [list(p) for p in m.ss],
                        links=None if getattr(model, "links", None) is None else [list(q) for q in model.links])
    _build_hydrogens(T, rs, lib)
    _build_exclusions(T)
    return T


library, user_key, build = _locked(library), _locked(user_key), _locked(build)     # (_LOCK: one factor per build)


CHI_LIB_TORSIONS = True     # keep the library's torsions about side-chain chi bonds the rotamer term also restrains
# (two priors on one angle). Without them, 9 held-out pairs: rotamer outliers +1.5 / +3.9 % (deposited / 1.0 A perturbed
# starts), CC_mask -0.0003 / +0.0023, Q +0.002 / +0.004: the library's torsion keeps side chains in staggered wells
# the mixture's tails do not hold, so both stay.
RIDE_NH3 = True     # NH3+ hydrogens ride on Lys NZ and on free N-termini
CHALCOGEN = ("O", "S", "SE")   # divalent: bonded to two heavy atoms they carry no hydrogen (_build_hydrogens)
NH3_D = 0.89        # N-H of NH3+ (free N-terminus, Lys NZ), electron-cloud length (Deis et al. 2013)


def _build_hydrogens(T: Topology, rs: list, lib: dict):
    """Riding hydrogens by connectivity: arrays per geometry type, and the radii and flags for nonbonded pairs."""
    n = T.n
    adj = [[] for _ in range(n)]
    for a, b in T.bonds:
        adj[a].append(int(b))
        adj[b].append(int(a))
    T.bonded = T.bonds
    tetra, planar, ch2, ch3, nh2 = [], [], [], [], []       # (parent, neighbours..., d[, H ids])
    h_parent, h_polar, h_arom = [], [], []

    def add_h(parent, polar, arom=False):
        h_parent.append(parent)
        h_polar.append(polar)
        h_arom.append(arom)
        return n + len(h_parent) - 1
    for q in rs:
        mon = q["mon"]
        if mon is None:
            continue
        pn = q["at"].get("N")
        if RIDE_NH3 and q["kind"] == "protein" and "N" not in mon["h"] and pn is not None and \
                sorted(adj[pn]) == sorted(q["at"].get(a, -1) for a in ("CA", "CD")):
            # a free N-terminal Pro (its chain-form entry has no N-H; N bonded only to its own CA and CD, never to a
            # preceding C, as a non-Pro N-terminus is one with N bonded only to CA): NH2+, two H at NH3_D
            ch2.append((pn, adj[pn][0], adj[pn][1], NH3_D, add_h(pn, True), add_h(pn, True)))
        for pa, hs in mon["h"].items():
            p = q["at"].get(_name(pa))
            if p is None:
                continue
            nb = adj[p]
            k = len(hs)
            d = hs[0][1]
            e = T.el[p]
            polar = e in ("N", "O", "S")
            if q["name"] == "HIS" and pa in ("ND1", "NE2"):
                continue                            # the tautomer / charge is not known (Reduce chooses it by H-bonds)
            if RIDE_NH3 and pa == "N" and q["kind"] == "protein" and len(nb) == 1 and k == 1:
                k, d = 3, NH3_D                     # a free N-terminus: NH3+ (the library names one H; Lys NZ's length)
            if e in CHALCOGEN and len(nb) >= 2:
                continue                            # an O / S / Se with two heavy neighbours has no H: the library's
                                                    # free form names one (a nucleotide's HO3', a sugar's hydroxyl, Cys
                                                    # HG) that a phosphodiester, glycosidic or disulfide bond replaced
            if len(nb) == 3 and k >= 1:             # the link removed one, or one H on a tertiary centre
                tetra.append((p, nb[0], nb[1], nb[2], d, add_h(p, polar)))
            elif len(nb) == 2 and k == 1:
                planar.append((p, nb[0], nb[1], d, add_h(p, polar, mon["et"][mon["ix"][pa]].startswith("CR"))))
            elif len(nb) == 2 and k == 2 and e == "C":
                ch2.append((p, nb[0], nb[1], d, add_h(p, False), add_h(p, False)))
            elif len(nb) == 2 and k == 2:           # a linked amide N keeps one H (N-glycan ND2)
                planar.append((p, nb[0], nb[1], d, add_h(p, polar)))
            elif len(nb) == 1 and k == 3 and (e == "C" or RIDE_NH3):    # methyls; NH3+ (Lys NZ, an N-terminus): staggered
                ref = [x for x in adj[nb[0]] if x != p]
                if ref:
                    ch3.append((p, nb[0], ref[0], d, add_h(p, polar), add_h(p, polar), add_h(p, polar)))
            elif len(nb) == 1 and k == 2 and e == "N":
                ref = [x for x in adj[nb[0]] if x != p]
                if ref:
                    nh2.append((p, nb[0], ref[0], d, add_h(p, True), add_h(p, True)))
    T.riding = dict(tetra=np.asarray(tetra, float).reshape(-1, 6), planar=np.asarray(planar, float).reshape(-1, 5),
                    ch2=np.asarray(ch2, float).reshape(-1, 6), ch3=np.asarray(ch3, float).reshape(-1, 7),
                    nh2=np.asarray(nh2, float).reshape(-1, 6))
    T.n_h = len(h_parent)
    T.h_parent = np.asarray(h_parent, int)
    rad = np.zeros(n + T.n_h, np.float32)
    met = metal_elements()                  # (a metal RADII lacks - Cd, Hg, Sr, Li ...: its ion radius, not 1.6 A)
    for i in range(n):
        rad[i] = RADII.get(T.el[i], met.get(T.el[i], 1.6))
    # carbonyl and other sp2 carbons are a little smaller
    for q in rs:
        mon = q["mon"]
        if mon is None:
            continue
        for a, k in q["at"].items():
            j = mon["ix"].get(a)
            if j is not None and T.el[k] == "C" and mon["et"][j] in ("C", "C1", "C2", "CSP", "C2.", "COO"):
                rad[k] = R_C_SP2
    for i, (polar, arom) in enumerate(zip(h_polar, h_arom)):
        rad[n + i] = R_H_POLAR if polar else (R_H_AROM if arom else R_H_APOLAR)
    T.radius = rad
    pol = np.zeros(n + T.n_h, bool)
    pol[n:] = np.asarray(h_polar, bool) if T.n_h else pol[n:]
    T.polar_h = pol
    acc = np.zeros(n + T.n_h, bool)
    acc[:n] = np.isin(T.el, ("O", "N", "S"))
    T.acceptor = acc
    T.hb_role = _hb_roles(T, rs, adj)


def _hb_roles(T: Topology, rs: list, adj: list) -> np.ndarray:
    """Per atom (heavy + ridden H, H 0): bit 1 = an H-bond donor, bit 2 = an acceptor (pair_r0's heavy-atom allowance).
    O: an acceptor; also a donor where the monomer library gives it an H (hydroxyls, whether or not the H rides) and the
    model has not replaced that H by a second heavy neighbour (linked O3', glycosidic O). N with a library H: a donor.
    N without one: an acceptor with fewer than three heavy neighbours (His ring N, nucleic ring N), none in a plane or
    with three (amide, aromatic, internal Pro N), both when sp3 with three (a tertiary amine of a ligand or a modified
    residue: protonation unknown, the library's three angles at it summing below 345 deg). A free N-terminal Pro N
    (two heavy neighbours): a donor (NH2+). His ND1 / NE2 (tautomer unknown), waters and residues without a library
    entry: both. Carboxylate / phosphate O pairs that share a proton (aspartic-protease dyads) are acceptor pairs here,
    as Reduce leaves them unprotonated."""
    n = T.n
    role = np.zeros(n + T.n_h, np.int8)
    for q in rs:
        mon, at = q["mon"], q["at"]
        hn = {_name(pa) for pa in mon["h"]} if mon is not None else None
        for a, k in at.items():
            e = T.el[k]
            if e not in ("O", "N"):
                continue
            if hn is None or (q["name"] == "HIS" and a in ("ND1", "NE2")):
                role[k] = 3
            elif e == "O":
                role[k] = 2 | (1 if a in hn and len(adj[k]) < 2 else 0)
            elif a in hn:
                role[k] = 1
            elif q["name"] == "PRO" and a == "N":
                role[k] = 1 if len(adj[k]) < 3 else 0
            elif len(adj[k]) < 3:
                role[k] = 2
            else:
                role[k] = 3 if _sp3_n(mon, a) else 0
    return role


def _sp3_n(mon: dict, a: str) -> bool:
    """An N the library builds tetrahedral: in no plane group, with three angles at it summing below 345 deg (planar
    N: 355 - 360; the library's tertiary amines, MLY NZ and EPE N1 / N4: 330 - 334)."""
    i = mon["ix"].get(a)
    if i is None or any(i in (g[0] if g and isinstance(g[0], (list, tuple)) else g) for g in mon.get("planes") or ()):
        return False
    ang = [x[3] for x in mon.get("angles") or () if x[1] == i]
    return len(ang) == 3 and sum(ang) < 345.0


def _build_exclusions(T: Topology):
    """Pairs within three bonds of each other (hydrogens included: as Probe) never count as contacts."""
    import scipy.sparse as sp
    N = T.n + T.n_h
    ij = [T.bonds]
    if T.n_h:
        ij.append(np.stack([T.h_parent, np.arange(T.n, N)], 1))
    ij = np.concatenate(ij) if len(ij) else np.zeros((0, 2), int)
    A = sp.csr_matrix((np.ones(len(ij), bool), (ij[:, 0], ij[:, 1])), shape=(N, N))
    A = (A + A.T).astype(bool).astype(np.int8)
    A2 = (A @ A).astype(bool).astype(np.int8)
    A3 = (A2 @ A).astype(bool).astype(np.int8)
    E = sp.triu((A + A2 + A3).astype(bool), k=1).tocoo()
    T.excl = np.sort(E.row.astype(np.int64) * N + E.col.astype(np.int64))


# --------------------------------------------------------------------------------- tensors
RAMA_EDGE = 0.3                     # the validation percentile above which the Ramachandran term is flat (tuning set: 0.02 lost favoured %)


def rama_energy(raw, val) -> np.ndarray:
    """- the smoothed Top8000 surface `raw` (never flat: it falls to the forbidden regions), flat in the core of each region (the level of raw on
    the validation grid `val`'s RAMA_EDGE contour), so the map alone decides there and the term can be strong outside."""
    edge = np.median(raw[(val > RAMA_EDGE * 0.75) & (val < RAMA_EDGE * 1.5)])
    return (-np.minimum(raw, edge)).astype(np.float32)


# Rama energy. 29 EMDB / PDB cases x 2 starts (deposited, perturbed 1 A) vs Phenix 1.21.2 RSR, phenix.validation_cryoem,
# medians deposited / perturbed (on a cluster, bench/rz): "smooth" Rama-Z -2.75 / -3.08, |Z| < 2 in 2 / 0
# of 29, publishable (|Z| < 2, Rama out < 0.5 %, rotamer out < 2 %, clash < 10, MolProbity < 2, bond < 0.02, angle < 2) 2 / 0;
# "val" no flat K 0.8: Z -0.14 / 0.02, publ 20 / 17 (Rama outliers fail 11 of 58); K 1.2: Z 0.83 / 0.89, |Z| < 2 27 / 25,
# publ 22 / 20, CC_mask +0.020 / +0.026 over Phenix, favoured 98.4 / 98.6 %; K 1.6: Z 1.48 / 1.57 (over-idealised: |Z| < 2
# 19 / 19), publ 15 / 15; Phenix itself Z 0.16 / -0.52, publ 10 / 8 (clashes, rotamers). The smoothed Ala surface's beta
# region lies below its flat edge, so beta residues were pushed out of it (Z sheet -2.75).
RAMA_SOURCE = "val"                 # "smooth": the Top8000 smoothed Ala / Gly / prePro / Pro surfaces; "val": the validation grids per class
RAMA_K = 1.2                        # "val": energy = -K ln(percentile)
RAMA_VAL_FLAT = 0.0                 # "val": flat above this percentile (0: none, the whole surface pulls toward its peaks)


def rama_energy_val(val, k=None, flat=None, sigma=1.0) -> np.ndarray:
    """-K ln(percentile) of a validation grid (2-degree cells, periodic), flat above `flat`, smoothed by a Gaussian of `sigma` cells
    for continuous gradients. Unlike the smoothed Ala surface (beta at (-120, 130) lies below its flat edge: beta residues were pushed
    out of the beta basin), it scores each class's regions as validation does."""
    from scipy.ndimage import gaussian_filter
    k = RAMA_K if k is None else k
    flat = RAMA_VAL_FLAT if flat is None else flat
    L = np.log(np.clip(val, 1e-7, 1.0))
    if flat > 0:
        L = np.minimum(L, np.log(flat))
    if sigma > 0:
        L = gaussian_filter(L, sigma, mode="wrap")
    return (-k * L).astype(np.float32)


_RAMA_SURF = {}


def rama_surfaces() -> np.ndarray:
    """The Ramachandran energy surfaces of RAMA_SOURCE, (classes, 180, 180), cached per (source, K, flat): "val" one per
    validation class (rama_energy_val), "smooth" the four smoothed Top8000 surfaces (rama_energy)."""
    key = (RAMA_SOURCE, RAMA_K, RAMA_VAL_FLAT)
    if key not in _RAMA_SURF:
        g = grids()
        if RAMA_SOURCE == "val":
            s = np.stack([rama_energy_val(g[f"rama_{k}"][2]) for k in ("general", "ileval", "gly", "prepro", "transpro", "cispro")])
        else:
            s = np.stack([rama_energy(g[f"smooth_{k}"][2], g[f"rama_{v}"][2]) for k, v in
                          (("ala", "general"), ("gly", "gly"), ("prepro", "prepro"), ("pro", "transpro"))])
        _RAMA_SURF[key] = s.astype(np.float32)
    return _RAMA_SURF[key]


class Tensors:
    """A Topology's arrays on a device."""

    def __init__(self, T: Topology, device):
        self.T, self.dev = T, device

        def it(a):
            return torch.as_tensor(np.asarray(a), device=device, dtype=torch.long)

        def fl(a):
            return torch.as_tensor(np.asarray(a), device=device, dtype=torch.float32)
        self.n, self.N = T.n, T.n + T.n_h
        self.bonds, self.bond_d, self.bond_s = it(T.bonds), fl(T.bond_v[:, 0]), fl(T.bond_v[:, 1]).clamp_min(1e-3)
        self.ang, self.ang_v, self.ang_s = it(T.angles), fl(T.ang_v[:, 0]), fl(T.ang_v[:, 1]).clamp_min(0.1)
        # (sigmas clamped as the bonds' and angles': a zero sigma from a user's or a library's term would be infinite)
        self.tor, self.tor_v, self.tor_s, self.tor_p = it(T.tors), fl(T.tor_v[:, 0]), fl(T.tor_v[:, 1]).clamp_min(0.5), fl(T.tor_v[:, 2])
        self.chir, self.chir_v, self.chir_abs = it(T.chir), fl(T.chir_v), torch.as_tensor(T.chir_abs, device=device)
        self.planes = {k: (it(v), fl(T.plane_s[k])) for k, v in T.planes.items()}
        self.phi, self.psi = it(T.phi), it(T.psi)
        self.omega = it(T.omega)
        self.omega_v = fl(np.where(T.omega_cis, 0.0, 180.0))
        self.cbeta = it(T.cbeta)
        self.tether = it(T.tether)
        self.excl = torch.as_tensor(T.excl, device=device, dtype=torch.long)
        self.radius = fl(T.radius)
        self.polar_h = torch.as_tensor(T.polar_h, device=device)
        self.acceptor = torch.as_tensor(T.acceptor, device=device)
        self.is_o_n = torch.as_tensor(np.concatenate([np.isin(T.el, ("O", "N")), np.zeros(T.n_h, bool)]), device=device)
        row, col, tab = metal_contacts(T.el, T.n + T.n_h)
        self.metal = None                                # (most models have none: pair_r0 skips the lookup)
        if (row >= 0).any():
            self.metal = (it(row), it(col), fl(tab))
        role = getattr(T, "hb_role", None)
        if role is None:                                 # (a topology made without roles: every N / O both, as before)
            role = np.where(np.concatenate([np.isin(T.el, ("O", "N")), np.zeros(T.n_h, bool)]), 3, 0)
        role = torch.as_tensor(np.asarray(role, np.int64), device=device)
        self.hb_donor, self.hb_acceptor = (role & 1) > 0, (role & 2) > 0
        self.riding = {k: (it(v[:, :-_nh(k) - 1]) if len(v) else None, fl(v[:, -_nh(k) - 1]) if len(v) else None,
                           it(v[:, -_nh(k):]) if len(v) else None) for k, v in T.riding.items()}
        self.h_parent = it(T.h_parent)
        g = grids()
        self.rama_val = [fl(g[f"rama_{k}"][2]) for k in ("general", "ileval", "gly", "prepro", "transpro", "cispro")]
        v = {"general": 0, "ileval": 1, "gly": 2, "prepro": 3, "transpro": 4, "cispro": 5}
        self.rama_vcls = it([v[x] for x in T.rama_cls])
        # only the surface the energy uses, made once per process (rama_surfaces): every Tensors (each zone's Sub,
        # each rotamer proposal's shell) smoothed six 180 x 180 grids and built the unused smoothed surface again
        self.rama_e = fl(rama_surfaces())
        if RAMA_SOURCE == "val":                         # one surface per validation class (Ile / Val and cis-Pro their own)
            self.rama_cls = self.rama_vcls
        else:
            c = {"general": 0, "ileval": 0, "gly": 1, "prepro": 2, "transpro": 3, "cispro": 3}
            self.rama_cls = it([c[x] for x in T.rama_cls])
        lib = library()["rotamers"]
        self.chi = {}
        for k, (res, atoms) in T.chi.items():
            rows = lib.get(k, [])
            if not rows:
                continue
            mu = fl([r[2] for r in rows]) * math.pi / 180
            sd = fl([r[3] for r in rows]).clamp_min(5.0) * math.pi / 180
            f = fl([r[1] for r in rows]).clamp_min(1e-4)
            per = torch.ones_like(mu)
            if k in SYM_CHI:
                per[:, SYM_CHI[k]] = 2.0
            self.chi[k] = (it(atoms), mu, 1 / sd ** 2, torch.log(f / f.sum()), per, it(res))
        self._flat_planes(T, it, fl)
        self._flat_rotamers(it, fl)

    def _flat_planes(self, T, it, fl):
        """Every plane in one padded batch (plane_idx (P, k), plane_mask, plane_sig): one evaluation for all, where a
        loop over plane sizes with torch.linalg.eigvalsh was half of an evaluation and gradient on a GPU (5VY5: 15.5 of
        30 ms, eigvalsh's error check a host sync per size)."""
        groups = [(g, s) for k in sorted(T.planes) for g, s in zip(T.planes[k], T.plane_s[k])]
        if not groups:
            self.plane_idx = None
            return
        kmax = max(len(g) for g, _ in groups)
        idx = np.zeros((len(groups), kmax), np.int64)
        msk = np.zeros((len(groups), kmax), np.float32)
        for i, (g, _) in enumerate(groups):
            idx[i, :len(g)] = g
            msk[i, :len(g)] = 1.0
        self.plane_idx, self.plane_mask = it(idx), fl(msk)
        self.plane_sig = fl([s for _, s in groups])

    def _flat_rotamers(self, it, fl):
        """The rotamer mixture of every residue type at once: chi rows (C) of all residues, and one row per (residue,
        library rotamer) pair (rot_res, rot_mu / rot_kappa / rot_per per chi, rot_logf) - one evaluation where a loop over
        the residue types made ~30 small kernels each (5VY5 on a GPU: 9 of 30 ms per evaluation and gradient)."""
        self.rot_n = 0
        if not self.chi:
            return
        atoms, slot, res_of, nres = [], [], [], 0
        mu, ka, pe, lf, pr = [], [], [], [], []
        for k, (a, m_, kap, logf, per, _r) in self.chi.items():
            R, nchi = a.shape[0], a.shape[1]
            atoms.append(a.reshape(-1, 4))
            slot.append((torch.arange(R, device=a.device)[:, None] * 4 + torch.arange(nchi, device=a.device)[None] + nres * 4).reshape(-1))
            K = m_.shape[0]
            pad = (0, 4 - nchi)
            mu.append(torch.nn.functional.pad(m_, pad).repeat(R, 1))
            ka.append(torch.nn.functional.pad(kap / per ** 2, pad).repeat(R, 1))    # 0 for the missing chis
            pe.append(torch.nn.functional.pad(per, pad, value=1.0).repeat(R, 1))
            lf.append(logf.repeat(R))
            pr.append(torch.arange(R, device=a.device).repeat_interleave(K) + nres)
            nres += R
        self.rot_n = nres
        self.rot_atoms = torch.cat(atoms)                # (C, 4): every chi of every residue
        self.rot_slot = torch.cat(slot)                  # its place in a (residues x 4) table
        self.rot_mu, self.rot_kappa, self.rot_per = torch.cat(mu), torch.cat(ka), torch.cat(pe)
        self.rot_logf, self.rot_res = torch.cat(lf), torch.cat(pr)


def plane_normals(C: torch.Tensor) -> torch.Tensor:
    """Unit eigenvectors of the smallest eigenvalue of symmetric 3 x 3 matrices C (P, 3, 3), without a host sync:
    eigenvalue by the trigonometric method (Smith 1961), vector as the longest cross product of two rows of C - l I.
    The plane term is sum (c . n)^2 with n held fixed: its value is the smallest eigenvalue and its gradient
    (n n^T per atom) is eigvalsh's, wherever that eigenvalue is simple."""
    q = (C[:, 0, 0] + C[:, 1, 1] + C[:, 2, 2]) / 3
    p1 = C[:, 0, 1] ** 2 + C[:, 0, 2] ** 2 + C[:, 1, 2] ** 2
    eye = torch.eye(3, dtype=C.dtype, device=C.device)
    B = C - q[:, None, None] * eye
    p = torch.sqrt(((B[:, 0, 0] ** 2 + B[:, 1, 1] ** 2 + B[:, 2, 2] ** 2 + 2 * p1) / 6).clamp_min(0))
    Bn = B / p.clamp_min(1e-30)[:, None, None]
    r = (torch.linalg.det(Bn) / 2).clamp(-1, 1)
    lam = q + 2 * p * torch.cos(torch.acos(r) / 3 + 2 * math.pi / 3)
    A = C - lam[:, None, None] * eye
    cs = torch.stack([torch.linalg.cross(A[:, 0], A[:, 1], dim=-1), torch.linalg.cross(A[:, 0], A[:, 2], dim=-1),
                      torch.linalg.cross(A[:, 1], A[:, 2], dim=-1)], 1)                 # (P, 3, 3)
    nn = (cs ** 2).sum(-1)
    best = nn.argmax(1)
    v = cs[torch.arange(len(cs), device=C.device), best]
    ok = nn.gather(1, best[:, None])[:, 0] > 0
    v = torch.where(ok[:, None], v, torch.tensor([0.0, 0.0, 1.0], dtype=C.dtype, device=C.device))
    return torch.nn.functional.normalize(v, dim=1)


# Rows of the coordinates for the energy terms (x[idx]): on the CPU by index_select, whose gradient is an index_add_ -
# autograd's own for x[idx] is index_put_ with accumulate, ~2x slower there (400k rows of a (92k, 3) tensor: 2.6 ->
# 1.5 ms forward + backward); the same rows, the same sums (one serial pass either way).
TAKE_CPU = True
TAKE_MIN = 4096                 # rows: fewer use x[idx] (a custom Function's Python overhead is more than it saves there)


class _Take(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx):
        ctx.save_for_backward(idx)
        ctx.n = x.shape[0]
        return x.index_select(0, idx)

    @staticmethod
    def backward(ctx, g):
        (idx,) = ctx.saved_tensors
        return g.new_zeros((ctx.n,) + tuple(g.shape[1:])).index_add_(0, idx, g.contiguous()), None


def take(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x[idx] for an integer index tensor of any shape (rows of x)."""
    if TAKE_CPU and x.device.type == "cpu" and x.requires_grad and torch.is_grad_enabled() and idx.dtype == torch.long \
            and idx.numel() >= TAKE_MIN:
        return _Take.apply(x, idx.reshape(-1)).reshape(*idx.shape, *x.shape[1:])
    return x[idx]


def _nh(k: str) -> int:
    return {"tetra": 1, "planar": 1, "ch2": 2, "ch3": 3, "nh2": 2}[k]


# 3-vector products of the energy terms (x y z on the last axis) on the CPU as component arithmetic, on Windows: a
# sum, norm or cross product over a last axis of 3 is a slow reduction kernel in its torch builds - 7x the components'
# time ((150k, 3): (a * b).sum(1) 874 vs 118 us, 4 threads of a Core Ultra 7 268V, torch 2.15 XPU build; a 46k-atom
# evaluation 98 -> 83 ms). On Linux the reductions are fast and the extra dispatches cost more (Threadripper PRO 9955WX:
# whole-model live rounds 7.7 -> 6.9 /s with them), on a GPU the extra launches: torch's own ops there. The same
# values to float rounding.
VEC3_CPU = sys.platform == "win32"
VEC3_MIN = 4096                 # vectors: fewer (a zone of ~100 atoms) take torch's own ops - each component op is one more
                                # dispatch, and there the dispatches cost more than the kernels (88-atom zone, same laptop:
                                # an evaluation 10.3 ms with torch's ops, 17.2 ms with the components for every size)


def _comp(a: torch.Tensor) -> bool:
    return VEC3_CPU and a.device.type == "cpu" and a.numel() >= 3 * VEC3_MIN


def dot3(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(a * b).sum(-1) for 3-vectors."""
    if _comp(a):
        return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]
    return (a * b).sum(-1)


def norm3(a: torch.Tensor) -> torch.Tensor:
    """a.norm(dim=-1) for 3-vectors. Below 1e-15 A it reads 1e-15 with no gradient (torch: the exact value, and a
    unit-vector gradient down to 0, where it is 0): never met in the energy - its norms are of bonds, contact vectors
    (>= 1e-2 there) and vectors unit3 floors at 1e-6."""
    if _comp(a):
        return torch.sqrt(dot3(a, a).clamp_min(1e-30))
    return a.norm(dim=-1)


def cross3(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """torch.linalg.cross(a, b, dim=-1) for 3-vectors."""
    if _comp(a):
        a0, a1, a2 = a.unbind(-1)
        b0, b1, b2 = b.unbind(-1)
        return torch.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], -1)
    return torch.linalg.cross(a, b, dim=-1)


def unit3(a: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """F.normalize(a, dim=-1, eps=eps) for 3-vectors: a / max(|a|, eps)."""
    if _comp(a):
        return a / norm3(a).clamp_min(eps).unsqueeze(-1)
    return torch.nn.functional.normalize(a, dim=-1, eps=eps)


def dihedral(p: torch.Tensor) -> torch.Tensor:
    """Dihedral angle (radians) of p (..., 4, 3)."""
    b0, b1, b2 = p[..., 0, :] - p[..., 1, :], p[..., 2, :] - p[..., 1, :], p[..., 3, :] - p[..., 2, :]
    b1n = unit3(b1, 1e-6)
    v = b0 - dot3(b0, b1n).unsqueeze(-1) * b1n
    w = b2 - dot3(b2, b1n).unsqueeze(-1) * b1n
    return torch.atan2(dot3(cross3(b1n, v), w) + 1e-9, dot3(v, w) + 1e-9)


def ride(tt: Tensors, x: torch.Tensor) -> torch.Tensor:
    """Heavy atoms (n, 3) -> heavy + ridden hydrogens (N, 3), differentiable."""
    F = torch.nn.functional
    if tt.N == tt.n:
        return x
    out = torch.zeros(tt.N, 3, device=x.device, dtype=x.dtype)
    out = torch.cat([x, out[tt.n:]])
    H = [None] * 0
    parts = []

    def unit(v):
        return unit3(v, 1e-6)
    r = tt.riding
    if r["tetra"][0] is not None:
        a, d, h = r["tetra"]
        c, x1, x2, x3 = take(x, a[:, :4]).unbind(1)
        u = unit(unit(x1 - c) + unit(x2 - c) + unit(x3 - c))
        parts.append((h, (c - u * d[:, None])[:, None]))
    if r["planar"][0] is not None:
        a, d, h = r["planar"]
        c, x1, x2 = take(x, a[:, :3]).unbind(1)
        u = unit(unit(x1 - c) + unit(x2 - c))
        parts.append((h, (c - u * d[:, None])[:, None]))
    if r["ch2"][0] is not None:
        a, d, h = r["ch2"]
        c, x1, x2 = take(x, a[:, :3]).unbind(1)
        u1, u2 = unit(x1 - c), unit(x2 - c)
        b = unit(u1 + u2)
        nrm = unit(cross3(u1, u2))
        co, si = math.cos(math.radians(54.75)), math.sin(math.radians(54.75))
        p1 = c + (-b * co + nrm * si) * d[:, None]
        p2 = c + (-b * co - nrm * si) * d[:, None]
        parts.append((h, torch.stack([p1, p2], 1)))
    if r["ch3"][0] is not None:
        a, d, h = r["ch3"]
        c, nb, ref = take(x, a[:, :3]).unbind(1)
        ax = unit(c - nb)
        v = ref - nb
        perp = unit(v - dot3(v, ax).unsqueeze(-1) * ax)
        o = cross3(ax, perp)
        co, si = math.cos(math.radians(70.5)), math.sin(math.radians(70.5))
        ps = []
        for th in (180.0, 60.0, -60.0):
            t = math.radians(th)
            ps.append(c + (ax * co + (perp * math.cos(t) + o * math.sin(t)) * si) * d[:, None])
        parts.append((h, torch.stack(ps, 1)))
    if r["nh2"][0] is not None:
        a, d, h = r["nh2"]
        c, nb, ref = take(x, a[:, :3]).unbind(1)
        ax = unit(c - nb)
        v = ref - nb
        perp = unit(v - dot3(v, ax).unsqueeze(-1) * ax)
        co, si = math.cos(math.radians(60.0)), math.sin(math.radians(60.0))
        p1 = c + (ax * co + perp * si) * d[:, None]
        p2 = c + (ax * co - perp * si) * d[:, None]
        parts.append((h, torch.stack([p1, p2], 1)))
    idx = torch.cat([h.reshape(-1) for h, _ in parts])
    val = torch.cat([p.reshape(-1, 3) for _, p in parts])
    return out.index_copy(0, idx, val)


RIDE_FADE = 0.05    # ride_weights: a ridden H's contacts fade out where its placement is singular. Each H rides on the
                    # unit vectors from its parent: a tertiary centre's on -(u1 + u2 + u3), a planar or CH2 parent's on
                    # -(u1 + u2), a methyl / NH3+ / NH2 on the part of its reference bond across its axis. That vector -> 0
                    # (a flat tertiary centre with its neighbours spread evenly; the others need a bond angle of 180 deg)
                    # leaves the H's direction undefined, and a clashing H is drawn there: near the point its direction
                    # swings far for a small move, so the minimiser can turn it out of the clash. A morph left a C-alpha so
                    # (|u1 + u2 + u3| 4e-4; 9VNA half map 1 from its AlphaFold start, a RefineModel run): the HA's
                    # contacts gave gradients of 1.6e5 that no L-BFGS step could follow in float32, and every minimisation
                    # of the job ended without moving an atom (free FSC 0.584 against 0.716). Below RIDE_FADE of that
                    # vector's length (normal geometry: ~1; ideal tertiary centre 1, smallest in normal runs of that job
                    # 0.11) the H's contacts are weighted by a smoothstep in its square, 0 at the point: the energy stays
                    # smooth there. At and above RIDE_FADE every weight is 1.0 and the energy and gradient are the
                    # unweighted ones bit for bit. 0: off


def _ride_rho2(tt: Tensors, x: torch.Tensor):
    """The squared length of each ridden H row's placing vector (RIDE_FADE) and the H of each row ((rows, k) per kind)."""
    r = tt.riding
    rho2, rows = [], []

    def unit(v):
        return unit3(v, 1e-6)
    if r["tetra"][0] is not None:
        a, _d, h = r["tetra"]
        c, x1, x2, x3 = take(x, a[:, :4]).unbind(1)
        v = unit(x1 - c) + unit(x2 - c) + unit(x3 - c)
        rho2.append(dot3(v, v))
        rows.append(h.reshape(len(h), -1))
    for k in ("planar", "ch2"):
        if r[k][0] is not None:
            a, _d, h = r[k]
            c, x1, x2 = take(x, a[:, :3]).unbind(1)
            v = unit(x1 - c) + unit(x2 - c)
            rho2.append(dot3(v, v))
            rows.append(h.reshape(len(h), -1))
    for k in ("ch3", "nh2"):
        if r[k][0] is not None:
            a, _d, h = r[k]
            c, nb, ref = take(x, a[:, :3]).unbind(1)
            ax = unit(c - nb)
            v = unit(ref - nb)
            v = v - dot3(v, ax).unsqueeze(-1) * ax
            rho2.append(dot3(v, v))
            rows.append(h.reshape(len(h), -1))
    return rho2, rows


def ride_weights(tt: Tensors, x: torch.Tensor):
    """Per atom (heavy atoms and ridden H, (N,)) weight of the contact term, differentiable: 1.0 for every atom but a ridden
    H whose placing vector (RIDE_FADE) is shorter than RIDE_FADE, there w = t^2 (3 - 2 t), t = (length / RIDE_FADE)^2.
    None (no weight: the contact term exactly as without) when every H's vector is at least that long or none rides."""
    if RIDE_FADE <= 0 or tt.N == tt.n:
        return None
    with torch.no_grad():                            # (one host sync; the weights' graph only where one is below 1)
        rho2, _rows = _ride_rho2(tt, x)
        if not rho2 or not bool((torch.cat(rho2) < RIDE_FADE ** 2).any()):
            return None
    rho2, rows = _ride_rho2(tt, x)
    t = (torch.cat(rho2) / RIDE_FADE ** 2).clamp(max=1.0)
    w = t * t * (3 - 2 * t)
    hs = torch.cat([q.reshape(-1) for q in rows])
    wh = torch.cat([wq.unsqueeze(1).expand(-1, q.shape[1]).reshape(-1)
                    for wq, q in zip(torch.split(w, [len(q) for q in rows]), rows)])
    return torch.ones(tt.N, device=x.device, dtype=x.dtype).index_copy(0, hs, wh)


def neighbours(tt: Tensors, xh: torch.Tensor, cutoff: float = 4.0, block: int = 16384) -> torch.Tensor:
    """Pairs (i < j) within cutoff, excluded pairs out: (P, 2), sorted. A cell list (contact_pairs): the all-pairs
    torch.cdist this was cost O(N^2) (validate() without pairs, the editor's zone numbers)."""
    return contact_pairs(tt, xh, cutoff, block)


def contact_pairs(tt, xh: torch.Tensor, cutoff: float, block: int = 16384) -> torch.Tensor:
    """restraints.neighbours' pairs (i < j within cutoff, excluded pairs out, sorted by i then j) from a cell list:
    atoms sorted into cubes of the cutoff, each atom compared with the atoms of its own and the 26 neighbouring cubes
    after it in that order, instead of every atom with every atom (torch.cdist's matrix-product distances, whose float32
    rounding moved pairs within 0.02 A of the cutoff in or out: these are exact). 6YWE (219k atoms + 164k riding H,
    3.4 M pairs at 4.4 A): 2.8 s -> 0.02 s on an RTX 5090; the list is rebuilt whenever an atom moved half the skin, and
    that was most of ModelMorph's time."""
    n = len(xh)
    dev = xh.device
    with torch.no_grad():
        if n < 2:
            return torch.zeros((0, 2), dtype=torch.long, device=dev)
        if dev.type == "cpu" and KDTREE_CPU:
            return _pairs_kdtree(tt, xh, cutoff)
        c = torch.floor((xh - xh.min(0).values) / cutoff).long() + 1          # cells, one empty layer below
        D = c.max(0).values + 2
        key = (c[:, 0] * D[1] + c[:, 1]) * D[2] + c[:, 2]
        order = torch.argsort(key)
        skey = key[order]
        uk, cnt_u = torch.unique_consecutive(skey, return_counts=True)
        st_u = torch.cumsum(cnt_u, 0) - cnt_u
        r = torch.arange(-1, 2, device=dev)
        off = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
        dk = (off[:, 0] * D[1] + off[:, 1]) * D[2] + off[:, 2]
        xs = xh[order]
        out = []
        for i0 in range(0, n, block):
            ii = torch.arange(i0, min(n, i0 + block), device=dev)          # positions in the sorted order
            nk = (skey[ii, None] + dk[None, :]).reshape(-1)
            pos = torch.searchsorted(uk, nk).clamp_max(len(uk) - 1)
            hit = uk[pos] == nk
            cnt = torch.where(hit, cnt_u[pos], torch.zeros_like(pos))
            st = st_u[pos]
            tot = int(cnt.sum())
            if tot == 0:
                continue
            pi = ii.repeat_interleave(27).repeat_interleave(cnt)
            first = torch.cumsum(cnt, 0) - cnt
            pj = st.repeat_interleave(cnt) + torch.arange(tot, device=dev) - first.repeat_interleave(cnt)
            k = pj > pi                                                    # each pair once
            pi, pj = pi[k], pj[k]
            k = (xs[pi] - xs[pj]).norm(dim=1) < cutoff
            a, b = order[pi[k]], order[pj[k]]
            out.append(torch.stack([torch.minimum(a, b), torch.maximum(a, b)], 1))
        if not out:
            return torch.zeros((0, 2), dtype=torch.long, device=dev)
        p = torch.cat(out)
        kk = p[:, 0] * n + p[:, 1]
        kk, srt = torch.sort(kk)
        p = p[srt]
        if len(tt.excl):
            pos = torch.searchsorted(tt.excl, kk).clamp_max(len(tt.excl) - 1)
            p = p[tt.excl[pos] != kk]
    return p


# contact_pairs on the CPU: scipy's k-d tree instead of the cell list's candidate tensors (46k atoms + 46k riding H,
# 4.45 A, 4 threads: the search 0.40 -> 0.10 s); the same pairs (float64 distances: a pair within float32 rounding of the cutoff
# may differ, as the cell list's own note says - none of them is inside a contact distance).
KDTREE_CPU = True


def _exclude(tt, p: torch.Tensor, n: int) -> torch.Tensor:
    """Pairs (i < j) less the topology's excluded ones (tt.excl: sorted keys i * n + j)."""
    if len(p) and len(tt.excl):
        kk = p[:, 0] * n + p[:, 1]
        pos = torch.searchsorted(tt.excl, kk).clamp_max(len(tt.excl) - 1)
        p = p[tt.excl[pos] != kk]
    return p


def _pairs_kdtree(tt, xh: torch.Tensor, cutoff: float) -> torch.Tensor:
    from scipy.spatial import cKDTree
    n = len(xh)
    x = xh.detach().numpy().astype(np.float64)
    if not np.isfinite(x).all():                   # (a non-finite trial point: the minimisers' recovery catches it)
        raise ValueError("non-finite coordinates")
    q = cKDTree(x).query_pairs(float(cutoff), output_type="ndarray")
    if not len(q):
        return torch.zeros((0, 2), dtype=torch.long)
    p = torch.as_tensor(np.sort(q, axis=1).astype(np.int64))
    kk, srt = torch.sort(p[:, 0] * n + p[:, 1])
    return _exclude(tt, p[srt], n)


def pairs_of(tt, xh: torch.Tensor, cutoff: float, q: torch.Tensor) -> torch.Tensor:
    """The pairs within cutoff that have an atom in q (indices): (min, max) each once, excluded pairs out, unsorted.
    A neighbour list brought up to date for the atoms that moved (modelrefine.Energy.ensure_contacts)."""
    n = len(xh)
    with torch.no_grad():
        if not len(q) or n < 2:
            return torch.zeros((0, 2), dtype=torch.long, device=xh.device)
        dev = xh.device
        if not bool(torch.isfinite(xh).all()):
            raise ValueError("non-finite coordinates")
        # a cell list of every atom (cubes of the cutoff, as contact_pairs'), searched around the moved atoms only
        lo = xh.min(0).values
        c = torch.floor((xh - lo) / cutoff).long() + 1
        D = c.max(0).values + 2
        key = (c[:, 0] * D[1] + c[:, 1]) * D[2] + c[:, 2]
        order = torch.argsort(key)
        skey = key[order]
        uk, cnt_u = torch.unique_consecutive(skey, return_counts=True)
        st_u = torch.cumsum(cnt_u, 0) - cnt_u
        r = torch.arange(-1, 2, device=dev)
        off = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
        dk = (off[:, 0] * D[1] + off[:, 1]) * D[2] + off[:, 2]
        nk = (key[q][:, None] + dk[None, :]).reshape(-1)
        pos = torch.searchsorted(uk, nk).clamp_max(len(uk) - 1)
        hit = uk[pos] == nk
        cnt = torch.where(hit, cnt_u[pos], torch.zeros_like(pos))
        tot = int(cnt.sum())
        if tot == 0:
            return torch.zeros((0, 2), dtype=torch.long, device=dev)
        pi = q.repeat_interleave(27).repeat_interleave(cnt)
        first = torch.cumsum(cnt, 0) - cnt
        pj = order[st_u[pos].repeat_interleave(cnt) + torch.arange(tot, device=dev) - first.repeat_interleave(cnt)]
        k = (xh[pi] - xh[pj]).norm(dim=1) < cutoff
        p = torch.stack([pi[k], pj[k]], 1)
        p = p[p[:, 0] != p[:, 1]]
        inq = torch.zeros(n, dtype=torch.bool, device=xh.device)
        inq[q] = True
        p = p[~inq[p[:, 1]] | (p[:, 0] < p[:, 1])]                                    # a pair of two moved atoms once
        p = torch.stack([torch.minimum(p[:, 0], p[:, 1]), torch.maximum(p[:, 0], p[:, 1])], 1)
        return _exclude(tt, p, n)


def pair_r0(tt: Tensors, p: torch.Tensor) -> torch.Tensor:
    """Contact distance of pairs: the sum of radii, less the hydrogen-bond allowance for a polar H and an acceptor, and
    the heavy-atom allowance for an N / O pair that can H-bond (a donor and an acceptor, _hb_roles) - not a carbonyl O
    and a carboxylate O, not two amide N; a metal and an atom that coordinates it: at most the coordination distance
    (METAL_COORD)."""
    a, b = p[:, 0], p[:, 1]
    r0 = tt.radius[a] + tt.radius[b]
    hb = (tt.polar_h[a] & tt.acceptor[b]) | (tt.polar_h[b] & tt.acceptor[a])
    hb_heavy = tt.is_o_n[a] & tt.is_o_n[b] & ((tt.hb_donor[a] & tt.hb_acceptor[b]) | (tt.hb_donor[b] & tt.hb_acceptor[a]))
    r0 = r0 - 0.6 * hb.float() - 0.3 * hb_heavy.float()
    if getattr(tt, "metal", None) is not None:           # a metal and an atom that coordinates it: METAL_COORD
        row, col, tab = tt.metal
        for m, x in ((a, b), (b, a)):
            k = (row[m] >= 0) & (col[x] >= 0)
            if bool(k.any()):
                r0 = torch.where(k, torch.minimum(r0, tab[row[m].clamp_min(0), col[x].clamp_min(0)]), r0)
    return r0


def _interp_periodic(g: torch.Tensor, lo: np.ndarray, hi: np.ndarray, v: torch.Tensor) -> torch.Tensor:
    """Multilinear lookup, cell centres, wrapped on every axis: v (m, d) degrees."""
    d = v.shape[1]
    sz = torch.tensor(g.shape, device=v.device, dtype=torch.long)
    lo_t, hi_t = torch.as_tensor(lo, device=v.device, dtype=v.dtype), torch.as_tensor(hi, device=v.device, dtype=v.dtype)
    step = (hi_t - lo_t) / sz
    u = (((v - lo_t) % (hi_t - lo_t))) / step - 0.5
    i0 = torch.floor(u)
    f = u - i0
    i0 = i0.long() % sz
    out = 0.0
    for c in range(2 ** d):
        idx, w = [], 1.0
        for k in range(d):
            bit = (c >> k) & 1
            idx.append((i0[:, k] + bit) % sz[k])
            w = w * (f[:, k] if bit else 1 - f[:, k])
        out = out + g[tuple(idx)] * w
    return out


# a residue is allowed down to this Top8000 percentile of its class and an outlier below it: MolProbity's cut-offs
# (ramalyze: 0.05 % general, 0.2 % cis-Pro, 0.1 % the other classes)
RAMA_ALLOWED = {"general": 0.0005, "ileval": 0.001, "gly": 0.001, "prepro": 0.001, "transpro": 0.001, "cispro": 0.002}
RAMA_FAVOURED = 0.02
ROT_OUTLIER = 0.003
ROT_FAVOURED = 0.02


# ------------------------------------------------------------------------------------------------- conformation-dependent backbone
_CDL = None
CDL_TERMS = ("CNA", "NAB", "NAC", "BAC", "ACO", "ACN", "OCN", "CN", "NA", "AB", "AC", "CO")
CDL_RESIDUES = frozenset("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())


def cdl_table() -> np.ndarray:
    """CDL v1.2 (Berkholz et al. 2009; cctbx's table, restraint_data/cdl.npz built by scripts/build_cdl.py): (8 classes,
    36 phi bins, 36 psi bins, 12 terms, mean / esd), NaN where a term does not apply."""
    global _CDL
    if _CDL is None:
        d = np.load(os.path.join(_DATA, "cdl.npz"))
        _CDL = (d["table"], [str(c) for c in d["classes"]])
    return _CDL


def cdl_setup(tt: Tensors, T) -> bool:
    """Map every residue with phi and psi to its CDL class (Gly / Pro / Ile-Val / the rest, before a Pro or not) and its
    backbone angles and bonds to restraint rows; cdl_update then sets their targets from the residue's phi / psi.
    As cctbx applies the library: only the 20 standard (L-) amino acids (D-amino acids and modified residues keep
    the library's), and no residue next to a cis peptide (cis-Pro's C-N-CA keeps the PCIS link's 127 deg). Returns whether any term was
    mapped (tt.cdl None otherwise)."""
    tt.cdl = None
    if not len(T.phi):
        return False
    rows_a, rows_b, cls = _cdl_rows(T)
    if not len(rows_a) and not len(rows_b):
        return False
    table, classes = cdl_table()
    dev = tt.dev
    tt.cdl = dict(table=torch.as_tensor(table, device=dev), cls=torch.as_tensor(cls, device=dev),
                  ang=torch.as_tensor(rows_a, device=dev), bond=torch.as_tensor(rows_b, device=dev),
                  ang0=(tt.ang_v.clone(), tt.ang_s.clone()), bond0=(tt.bond_d.clone(), tt.bond_s.clone()), rev=0)
    return True


def _cdl_rows(T):
    """cdl_setup's mapping as arrays: (rows_a (j, term, angle row), rows_b (j, term, bond row), class per phi entry),
    each in (j, term) order - _cdl_rows_loop's, looked up by sorted keys instead of per-row dictionaries (0.3 s for a
    148k-atom ribosome, made again at every change of the atoms)."""
    table, classes = cdl_table()
    J = len(T.phi)
    ph, ps = np.asarray(T.phi, np.int64).reshape(-1, 4), np.asarray(T.psi, np.int64).reshape(-1, 4)
    om = np.asarray(T.omega, np.int64).reshape(-1, 4)
    cis_c = om[np.asarray(T.omega_cis, bool).reshape(-1), 1] if len(om) else np.zeros(0, np.int64)
    rr = np.asarray(T.rama_res, np.int64)
    names = np.asarray(T.res_name, dtype=object)
    name = names[rr].astype(str) if J else np.zeros(0, str)
    nxt = names[np.asarray(T.atom_res)[ps[:, 3]]].astype(str) if J else np.zeros(0, str)
    ok = np.isin(name, list(CDL_RESIDUES)) & ~np.isin(ph[:, 0], cis_c) & ~np.isin(ps[:, 2], cis_c)
    group = np.where(name == "GLY", "Gly", np.where(name == "PRO", "Pro", np.where(np.isin(name, ("ILE", "VAL")), "IleVal", "NonPGIV")))
    cl = np.char.add(np.char.add(group.astype(str), "_"), np.where(nxt == "PRO", "xpro", "nonxpro"))
    cix = {c: i for i, c in enumerate(classes)}
    cls = np.where(ok, [cix.get(str(c), 0) for c in cl], 0).astype(np.int64)
    c0, n, ca, c = ph[:, 0], ph[:, 1], ph[:, 2], ph[:, 3]
    n1 = ps[:, 3]
    cb = np.asarray([T.res_atoms[r].get("CB", -1) for r in rr], np.int64).reshape(-1)
    o = np.asarray([T.res_atoms[r].get("O", -1) for r in rr], np.int64).reshape(-1)
    trip = {"CNA": (c0, n, ca), "NAB": (n, ca, cb), "NAC": (n, ca, c), "BAC": (cb, ca, c), "ACO": (ca, c, o),
            "ACN": (ca, c, n1), "OCN": (o, c, n1)}
    pair = {"CN": (c0, n), "NA": (n, ca), "AB": (ca, cb), "AC": (ca, c), "CO": (c, o)}
    N = np.int64(T.n + 1)
    A = np.asarray(T.angles, np.int64).reshape(-1, 3)
    ka = (A[:, 0] * N + A[:, 1]) * N + A[:, 2]
    oa = np.argsort(ka, kind="stable")
    ka = ka[oa]
    B = np.asarray(T.bonds, np.int64).reshape(-1, 2)
    kb = B[:, 0] * N + B[:, 1]
    ob = np.argsort(kb, kind="stable")
    kb = kb[ob]
    jj = np.flatnonzero(ok)

    def find(keys, sorted_keys, order):
        i = np.searchsorted(sorted_keys, keys)
        i = np.minimum(i, max(len(sorted_keys) - 1, 0))
        hit = (sorted_keys[i] == keys) if len(sorted_keys) else np.zeros(len(keys), bool)
        return hit, (order[i] if len(order) else i)
    ra, rb = [], []
    for k, term in enumerate(CDL_TERMS):
        if term in trip:
            a, b, c_ = (v[jj] for v in trip[term])
            v = (a >= 0) & (b >= 0) & (c_ >= 0)
            lo, hi = np.minimum(a, c_), np.maximum(a, c_)
            hit, row = find((lo * N + b) * N + hi, ka, oa)
            m_ = v & hit
            ra.append(np.stack([jj[m_], np.full(m_.sum(), k), row[m_]], 1))
        else:
            a, b = (v[jj] for v in pair[term])
            v = (a >= 0) & (b >= 0)
            hit, row = find(np.minimum(a, b) * N + np.maximum(a, b), kb, ob)
            m_ = v & hit
            rb.append(np.stack([jj[m_], np.full(m_.sum(), k), row[m_]], 1))
    ra = np.concatenate(ra).astype(np.int64).reshape(-1, 3) if ra else np.zeros((0, 3), np.int64)
    rb = np.concatenate(rb).astype(np.int64).reshape(-1, 3) if rb else np.zeros((0, 3), np.int64)
    ra = ra[np.lexsort((ra[:, 1], ra[:, 0]))]
    rb = rb[np.lexsort((rb[:, 1], rb[:, 0]))]
    return ra, rb, cls


def _cdl_rows_loop(T):
    """_cdl_rows as cdl_setup made it before (a loop with dictionaries): tests/test_restraints_update.py compares."""
    table, classes = cdl_table()
    cis_c = set()                                       # the carbonyl C of every cis peptide
    for q, cis in zip(np.asarray(T.omega).reshape(-1, 4), np.asarray(T.omega_cis, bool).reshape(-1)):
        if cis:
            cis_c.add(int(q[1]))
    ang = {}
    for r, (a, b, c) in enumerate(np.asarray(T.angles)):
        ang[(min(a, c), b, max(a, c))] = r
    bnd = {}
    for r, (a, b) in enumerate(np.asarray(T.bonds)):
        bnd[(min(a, b), max(a, b))] = r
    rows_a, rows_b = [], []
    cls = []
    for j, (ph, ps) in enumerate(zip(np.asarray(T.phi), np.asarray(T.psi))):
        r = int(T.rama_res[j])
        name = str(T.res_name[r])
        nxt = str(T.res_name[int(T.atom_res[ps[3]])])
        if name not in CDL_RESIDUES or int(ph[0]) in cis_c or int(ps[2]) in cis_c:
            cls.append(0)                               # (a placeholder row: no terms mapped)
            continue
        group = "Gly" if name == "GLY" else "Pro" if name == "PRO" else "IleVal" if name in ("ILE", "VAL") else "NonPGIV"
        cls.append(classes.index(f"{group}_{'xpro' if nxt == 'PRO' else 'nonxpro'}"))
        c0, n, ca, c = (int(q) for q in ph)
        n1 = int(ps[3])
        at = T.res_atoms[r]
        cb, o = at.get("CB"), at.get("O")
        trip = {"CNA": (c0, n, ca), "NAB": (n, ca, cb), "NAC": (n, ca, c), "BAC": (cb, ca, c), "ACO": (ca, c, o),
                "ACN": (ca, c, n1), "OCN": (o, c, n1)}
        pair = {"CN": (c0, n), "NA": (n, ca), "AB": (ca, cb), "AC": (ca, c), "CO": (c, o)}
        for k, term in enumerate(CDL_TERMS):
            if term in trip:
                a, b, c_ = trip[term]
                if None in (a, b, c_):
                    continue
                row = ang.get((min(a, c_), b, max(a, c_)))
                if row is not None:
                    rows_a.append((j, k, row))
            else:
                a, b = pair[term]
                if None in (a, b):
                    continue
                row = bnd.get((min(a, b), max(a, b)))
                if row is not None:
                    rows_b.append((j, k, row))
    return (np.asarray(rows_a, np.int64).reshape(-1, 3), np.asarray(rows_b, np.int64).reshape(-1, 3),
            np.asarray(cls, np.int64))


class geostd_targets:
    """tt's bond and angle targets as the library has them for a block (validation reported against a fixed dictionary, as
    MolProbity's), the CDL's restored after; nothing to do without the CDL."""

    def __init__(self, tt):
        self.tt, self.C = tt, getattr(tt, "cdl", None)

    def __enter__(self):
        if self.C is not None:
            t = self.tt
            self.saved = (t.ang_v.clone(), t.ang_s.clone(), t.bond_d.clone(), t.bond_s.clone())
            (t.ang_v[:], t.ang_s[:]), (t.bond_d[:], t.bond_s[:]) = self.C["ang0"], self.C["bond0"]
        return self.tt

    def __exit__(self, *exc):
        if self.C is not None:
            t = self.tt
            t.ang_v[:], t.ang_s[:], t.bond_d[:], t.bond_s[:] = self.saved


def present_geometry(tt) -> tuple | None:
    """(bond_v, ang_v) as numpy (value, sigma) rows of the whole topology with tt's present targets, for a zone
    (modelzone.Sub) cut from it to restrain alike; None without the CDL (the topology's own values)."""
    C = getattr(tt, "cdl", None)
    if C is None:
        return None
    if C.get("np_rev") != C["rev"]:
        C["np"] = (torch.stack([tt.bond_d, tt.bond_s], 1).cpu().numpy(), torch.stack([tt.ang_v, tt.ang_s], 1).cpu().numpy())
        C["np_rev"] = C["rev"]
    return C["np"]


def cdl_update(tt: Tensors, x: torch.Tensor) -> bool:
    """The mapped backbone angles' and bonds' targets and sigmas from each residue's CDL bin at its present phi / psi
    (nearest 10 deg, as cctbx rounds); geostd's where the table has none. Called once per round of iterations.
    Returns whether a residue changed bin. refine_model calls it once per L-BFGS call, so one minimisation sees one
    function (cctbx updates once per macro-cycle): energies inside a call compare, the best-energy checkpoint holds."""
    C = getattr(tt, "cdl", None)
    if C is None:
        return False
    with torch.no_grad():
        ph, ps = dihedral(x[tt.phi]) * 180 / math.pi, dihedral(x[tt.psi]) * 180 / math.pi
        ip = (torch.round(ph / 10).long() + 18) % 36
        iq = (torch.round(ps / 10).long() + 18) % 36
        key = ip * 36 + iq
        if C.get("bins") is not None and bool((C["bins"] == key).all()):
            return False
        C["bins"] = key
        C["rev"] = C.get("rev", 0) + 1
        vals = C["table"][C["cls"], ip, iq]                                  # (J, 12, 2)
        for key, (v0, s0), tgt, sig, lo in (("ang", C["ang0"], tt.ang_v, tt.ang_s, 0.1), ("bond", C["bond0"], tt.bond_d, tt.bond_s, 1e-3)):
            R = C[key]
            if not len(R):
                continue
            v = vals[R[:, 0], R[:, 1]]
            ok = torch.isfinite(v[:, 0]) & torch.isfinite(v[:, 1])
            rows = R[:, 2]
            tgt[rows] = torch.where(ok, v[:, 0], v0[rows])
            sig[rows] = torch.where(ok, v[:, 1].clamp_min(lo), s0[rows])
    return True


def rama_values(tt: Tensors, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Top8000 percentile of each residue with phi and psi, and its outlier threshold."""
    if not len(tt.phi):
        return x.new_zeros(0), x.new_zeros(0)
    ph, ps = dihedral(x[tt.phi]) * 180 / math.pi, dihedral(x[tt.psi]) * 180 / math.pi
    out = x.new_zeros(len(ph))
    thr = x.new_zeros(len(ph))
    names = ["general", "ileval", "gly", "prepro", "transpro", "cispro"]
    for k, name in enumerate(names):
        s = tt.rama_vcls == k
        if s.any():
            out[s] = _interp_periodic(tt.rama_val[k], np.array([-180.0, -180.0]), np.array([180.0, 180.0]), torch.stack([ph[s], ps[s]], 1))
            thr[s] = RAMA_ALLOWED[name]
    return out, thr


def rotamer_values(tt: Tensors, x: torch.Tensor) -> dict:
    """{res type: (residue indices, percentile)} from Top8000's grids."""
    g = grids()
    out = {}
    for name, (atoms, *_r, res) in tt.chi.items():
        key = "rota_" + g["rota_map"].get(name, "")
        if key not in g:
            continue
        lo, hi, grid = g[key]
        chi = dihedral(x[atoms]) * 180 / math.pi
        if name == "PRO":
            chi = chi[:, :1]
        d = chi.shape[1]
        if grid.ndim != d:
            chi = chi[:, :grid.ndim]
        val = _interp_periodic(torch.as_tensor(grid, device=x.device), lo, hi, chi)
        out[name] = (res, val)
    return out


def validate(tt: Tensors, x: torch.Tensor, pairs: torch.Tensor | None = None) -> dict:
    """Bonds, angles (rmsd), Ramachandran (Top8000), rotamers (Top8000), close contacts, C-beta.

    contacts_riding / contact_score_riding: the pairs of the contact term (heavy atoms and riding hydrogens, the
    restraints' radii) that overlap by 0.4 A or more, and that count per 1000 positions (atoms + riding hydrogens). It
    is the refinement's own contact count, not MolProbity's clashscore: it has none of Probe's rules (the 4-bond
    exclusion for hydrogens, hydrogen-bond typing, the dot test, placed rotatable hydrogens) and reads a median 1.23 x
    the clashscore on deposited models (11 entries, r 0.993; 6.27 where the clashscore is 0.00). The weight trials use
    it only as a difference between trials of one model. The clashscore is modelgeom.clashes (0.2 ms per atom: too slow
    for every trial). clash_score: the same number under its old name, for stored geometry of older jobs and scripts."""
    with torch.no_grad():
        d = (x[tt.bonds[:, 0]] - x[tt.bonds[:, 1]]).norm(dim=1) if len(tt.bonds) else x.new_zeros(0)
        u, w = x[tt.ang[:, 0]] - x[tt.ang[:, 1]], x[tt.ang[:, 2]] - x[tt.ang[:, 1]]
        ang = torch.atan2(torch.linalg.cross(u, w, dim=-1).norm(dim=-1), (u * w).sum(-1)) * 180 / math.pi if len(tt.ang) else x.new_zeros(0)
        rv, thr = rama_values(tt, x)
        rot = rotamer_values(tt, x)
        rvals = torch.cat([v for _, v in rot.values()]) if rot else x.new_zeros(0)
        xh = ride(tt, x)
        p = neighbours(tt, xh, 3.5) if pairs is None else pairs
        dd = (xh[p[:, 0]] - xh[p[:, 1]]).norm(dim=1)
        overlap = pair_r0(tt, p) - dd
        n_clash = int((overlap >= 0.4).sum())
        out = dict(bond_rmsd=float(((d - tt.bond_d) ** 2).mean().sqrt()) if len(d) else 0.0,
                   angle_rmsd=float(((ang - tt.ang_v) ** 2).mean().sqrt()) if len(ang) else 0.0,
                   bond_max=float((d - tt.bond_d).abs().max()) if len(d) else 0.0,
                   angle_max=float((ang - tt.ang_v).abs().max()) if len(ang) else 0.0,
                   rama_favoured_pct=float((rv >= RAMA_FAVOURED).float().mean() * 100) if len(rv) else 0.0,
                   rama_outliers_pct=float((rv < thr).float().mean() * 100) if len(rv) else 0.0,
                   rotamer_outliers_pct=float((rvals < ROT_OUTLIER).float().mean() * 100) if len(rvals) else 0.0,
                   rotamer_favoured_pct=float((rvals >= ROT_FAVOURED).float().mean() * 100) if len(rvals) else 0.0,
                   contacts_riding=n_clash, contact_score_riding=1000.0 * n_clash / max(1, tt.N),
                   clash_score=1000.0 * n_clash / max(1, tt.N),
                   cbeta_outliers=cbeta_outliers(tt, x))
    return out


def cbeta_outliers(tt: Tensors, x: torch.Tensor) -> int:
    """Residues whose C-beta lies 0.25 A or more from its ideal position, measured as the reports measure it
    (modelgeom.cbeta_deviations: ModelValidate's number). cbeta_deviation below is the restraint's own simpler target
    and reads more of them on deposited models (3J5P 30, 4INS 9, 1IGT 7 where MolProbity counts 0, 3, 2); it is used
    only for tensors cut from a topology (a zone), which have no model to name the residues."""
    if not len(tt.cbeta):
        return 0
    T = getattr(tt, "T", None)
    if getattr(T, "model", None) is not None and getattr(T, "cbeta", None) is not None and len(T.cbeta) == len(tt.cbeta):
        from . import modelgeom as mg
        return int((mg.cbeta_deviations(T, x.detach().cpu().numpy())[1] >= 0.25).sum())
    return int(cbeta_deviation(tt, x).ge(0.25).sum())


def by_kind(T: Topology, x: np.ndarray) -> dict:
    """Per residue kind (protein, rna, dna, sugar, ...): n residues, rms bonds and angles against the library, and for nucleotides the
    share whose sugar delta (C5'-C4'-C3'-O3') is neither C3'-endo (82 +- 25) nor C2'-endo (145 +- 25); links: rms bond per link type."""
    x = np.asarray(x, float)
    kinds = np.asarray(T.res_kind)
    rk = kinds[T.atom_res]
    out = {}
    b, bd = np.asarray(T.bonds, int), np.asarray(T.bond_v, float)[:, 0]
    d = np.linalg.norm(x[b[:, 0]] - x[b[:, 1]], axis=1) - bd
    a, av = np.asarray(T.angles, int), np.asarray(T.ang_v, float)[:, 0]
    u, w = x[a[:, 0]] - x[a[:, 1]], x[a[:, 2]] - x[a[:, 1]]
    ang = np.degrees(np.arctan2(np.linalg.norm(np.cross(u, w), axis=1), (u * w).sum(1))) - av
    for k in sorted(set(kinds)):
        sb, sa = rk[b[:, 0]] == k, rk[a[:, 1]] == k
        if not sb.any():
            continue
        out[k] = dict(residues=int((kinds == k).sum()), bond_rmsd=round(float(np.sqrt((d[sb] ** 2).mean())), 4), bond_max=round(float(np.abs(d[sb]).max()), 3),
                      angle_rmsd=round(float(np.sqrt((ang[sa] ** 2).mean())), 2) if sa.any() else None)
    dl = []
    for at, kind in zip(T.res_atoms, T.res_kind):
        if kind in ("rna", "dna") and all(q in at for q in ("C5'", "C4'", "C3'", "O3'")):
            dl.append(float(dihedral(torch.as_tensor(x[[at["C5'"], at["C4'"], at["C3'"], at["O3'"]]][None], dtype=torch.float64))) * 180 / math.pi)
    if dl:
        dl = np.abs(np.array(dl))
        out["delta_outliers_pct"] = round(float((((np.abs(dl - 82) > 25) & (np.abs(dl - 145) > 25)).mean()) * 100), 1)
    return out


def cbeta_deviation(tt: Tensors, x: torch.Tensor) -> torch.Tensor:
    """Distance of each C-beta from an ideal position built from N, CA, C: 1.53 A from CA, at 54.75 deg out of the
    N-CA-C plane on the side away from the N-C bisector (half the tetrahedral angle). This is a simpler construction
    than Lovell et al. 2003's (MolProbity averages the positions built from the N-C-CA-CB and C-N-CA-CB torsions with
    the residue's own ideal angles), so the values are close to, not equal to, MolProbity's C-beta deviations."""
    F = torch.nn.functional
    n, ca, c, cb = take(x, tt.cbeta).unbind(1)
    nrm = unit3(cross3(ca - n, c - ca), 1e-6)
    b2 = unit3(unit3(n - ca, 1e-6) + unit3(c - ca, 1e-6), 1e-6)
    # the ideal CB points away from the N-C bisector and out of the plane; L-amino acids: 1.53 A, tetrahedral
    ideal = ca + 1.53 * (-b2 * math.cos(math.radians(54.75)) - nrm * math.sin(math.radians(54.75)))
    return norm3(cb - ideal)


def restraint_sources(T: Topology) -> str:
    """One run-log sentence on the residues outside the restraint library: how many of each name took the PDB CCD's ideal
    geometry and how many their own input geometry ("" when every residue has a library entry). A name with "+": a
    library or CCD residue whose extra atoms (not in its entry) keep their input geometry."""
    def counts(names):
        c = {}
        for q in names:
            c[str(q)] = c.get(str(q), 0) + 1
        return ", ".join(f"{k} x{v}" for k, v in sorted(c.items()))
    parts = []
    own = [q for q in T.self_restrained if not str(q).endswith("+")]
    extra = [str(q)[:-1] for q in T.self_restrained if str(q).endswith("+")]
    if getattr(T, "ccd_restrained", None):
        parts.append(f"from the PDB CCD's ideal geometry: {counts(T.ccd_restrained)}")
    if own:
        parts.append(f"on their own input geometry (bonds found by distance, angles and hands as in the input): {counts(own)}")
    text = ("residues without a library entry restrained " + "; ".join(parts)) if parts else ""
    if extra:
        text += ("; " if text else "") + f"atoms not in their entry kept on their input geometry in {counts(extra)}"
    return text


def describe(T: Topology) -> str:
    kinds = {}
    for k in T.res_kind:
        kinds[k] = kinds.get(k, 0) + 1
    return (f"{T.n} atoms + {T.n_h} ridden H, residues {kinds}; {len(T.bonds)} bonds, {len(T.angles)} angles, {len(T.tors)} torsions, "
            f"{len(T.chir)} chiral, {sum(len(v) for v in T.planes.values())} planes; links {T.links}"
            + (f"; own geometry for {sorted(set(T.self_restrained))}" if T.self_restrained else "")
            + (f"; CCD ideal geometry for {sorted(set(T.ccd_restrained))}" if getattr(T, "ccd_restrained", None) else ""))
