# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The project's sample (docs/guide-shared.md "Sample information"): what the protein or complex is, written once per
project and used by forms, reports and checks.

Stored in project.json "sample" (`VERSION`; written atomically like the other project.json keys, `save`):

    identity       name, description, organism, expression_system, particle_type (PARTICLE_TYPES), membrane_mimetic, notes
    components     the entities: name, chains ("A, B"), copies, kind (protein / dna / rna / other), sequence, uniprot,
                   organism, longest_a (its own size, optional), mass_da (from the sequence: residue masses, `mass_of`;
                   typed only for a component without a sequence); hits (predicted / deposited structures a "Find
                   structures" click found for its sequence: seqfind.find_structures, identity and coverage each) and
                   structure (the one the user chose: AF-<acc>-F1, "PDB 6CVM.A" or a file) - Model from sequence
                   (seqmodel.py) builds from them. A FASTA file adds components (`parse_fasta`, `add_fasta`).
    ligands        ligands, cofactors, glycans, ions, lipids: name, kind, ccd, copies, mass_da
    shape          symmetry (the user's statement: Cn / Dn / T / O / I; empty: not stated - never guessed or filled by
                   the program), helical_rise_a / helical_twist_deg / helical_sym, longest_a, diameter_a (what most views
                   show: Pick's blob), size_source (typed / "map 012" / "model 6cvm.cif")
    references     pdb, emdb, uniprot, alphafold, doi (lists of ids); ref_info: what a Fetch read about each id
                   (title, resolution, the deposited assembly's symmetry, the EMDB contour) - shown, never copied into
                   the fields the user states (symmetry above)
    collection     the user's part of the data collection (microscope, detector, grid, vitrification, notes); the
                   rest is read from the Import / MotionCtf jobs (`collection`, read-only)

Derived (`derived`, never stored): component masses, total mass, expected volume (protein 1.21 A^3/Da = partial
specific volume 0.73 cm^3/g; nucleic acid 0.91 A^3/Da = 0.55 cm^3/g), the diameter of a sphere of that volume.

Uses: `form_defaults` (a new Pick / ManualPick / Extract / ImportParticles / TemplateMatch / Class2D form's particle size
when the form has none: /api/project/context, marked like stain.defaults), `choices` (the dashboard's "from sample"
picker, web/samplepick.js, and the Python API's `Sample`), `sequence_check` (ModelValidate / FitModel / RefineModel
report: each chain against the sample's sequences), `volume_note` (MaskCreate / Sharpen: the mask against the expected
volume), `markdown` (report.py's methods.md), `fetch` (RCSB / UniProt / EMDB / AlphaFold DB, only when asked).
"""
from __future__ import annotations

import copy
import difflib
import hashlib
import json
import math
import os
import re
import threading
import time
from . import pathmap
from . import netssl

VERSION = 2                          # 2: components' hits / structure (version 1 records read as they are)

PARTICLE_TYPES = (("", "not said"), ("soluble", "soluble protein or complex"), ("membrane", "membrane protein"),
                  ("filament", "filament (helical)"), ("virus", "virus or large assembly"),
                  ("in_situ", "in situ (cells, lamellae)"))
KINDS = ("protein", "dna", "rna", "other")
LIGAND_KINDS = ("ligand", "cofactor", "glycan", "ion", "lipid", "other")
REF_KINDS = ("pdb", "emdb", "uniprot", "alphafold", "doi")

# average residue masses (Da) in a chain (amino acid minus water; ExPASy ProtParam / UniProt's average isotopic masses)
AA_MASS = dict(A=71.0788, R=156.1875, N=114.1038, D=115.0886, C=103.1388, E=129.1155, Q=128.1307, G=57.0519,
               H=137.1411, I=113.1594, L=113.1594, K=128.1741, M=131.1926, F=147.1766, P=97.1167, S=87.0782,
               T=101.1051, W=186.2132, Y=163.1760, V=99.1326, U=150.0388, O=237.3018,
               B=114.5962, Z=128.6231, J=113.1594, X=110.0)       # ambiguous: averages
WATER = 18.01524
# nucleotides in a chain (monophosphate minus water); a linear chain with 5'-OH and 3'-OH: sum - 61.96
DNA_MASS = dict(A=313.21, C=289.18, G=329.21, T=304.20, U=290.17, N=308.95)
RNA_MASS = dict(A=329.21, C=305.18, G=345.21, U=306.17, T=320.20, N=321.44)
NA_END = -61.96
A3_PER_DA = dict(protein=1.21, dna=0.91, rna=0.91, other=1.21)    # partial specific volume x 1.6605 A^3 per Da
RESIDUE_1 = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L",
                 LYS="K", MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V", MSE="M", SEC="U",
                 PYL="O", HSD="H", HSE="H", HSP="H", HIE="H", HID="H", HIP="H", CYX="C", ASX="B", GLX="Z", UNK="X")
NUCLEOTIDE_1 = dict(DA="A", DC="C", DG="G", DT="T", DU="U", A="A", C="C", G="G", U="U", T="T", I="N", DI="N")

USER_AGENT = "celeris/1.0"           # a generic client name (the AlphaFold DB refuses a bare "celeris")
_lock = threading.Lock()


# ------------------------------------------------------------------------------------------------- sequences, masses
def clean_sequence(text: str) -> str:
    """A sequence as one-letter codes: FASTA headers, white space, digits and gap / stop marks left out, upper case."""
    lines = [ln for ln in str(text or "").splitlines() if not ln.lstrip().startswith((">", ";"))]
    return re.sub(r"[^A-Za-z]", "", "".join(lines)).upper()


def guess_kind(seq: str) -> str:
    """protein, dna or rna from the letters (a sequence of only A C G T U N reads as nucleic acid)."""
    s = clean_sequence(seq)
    if not s:
        return "protein"
    if set(s) <= set("ACGTN") and len(s) >= 6:
        return "dna"
    if set(s) <= set("ACGUN") and len(s) >= 6:
        return "rna"
    return "protein"


def mass_of(seq: str, kind: str = "") -> float:
    """Average mass (Da) of one chain of this sequence: residue masses + one water (protein), nucleotides - 61.96 (a
    linear DNA / RNA with free ends). 0 for an empty sequence."""
    s = clean_sequence(seq)
    if not s:
        return 0.0
    kind = kind if kind in KINDS else guess_kind(s)
    if kind in ("dna", "rna"):
        t = DNA_MASS if kind == "dna" else RNA_MASS
        return round(sum(t.get(c, t["N"]) for c in s) + NA_END, 1)
    return round(sum(AA_MASS.get(c, AA_MASS["X"]) for c in s) + WATER, 1)


def volume_of(mass_da: float, kind: str = "protein") -> float:
    """Expected molecular volume (A^3) of this mass (partial specific volume: protein 0.73, nucleic acid 0.55 cm^3/g)."""
    return float(mass_da or 0) * A3_PER_DA.get(kind, A3_PER_DA["other"])


def sphere_diameter(volume_a3: float) -> float:
    """Diameter (A) of a sphere of this volume: a lower bound on a particle's size, not its size."""
    return (6.0 * float(volume_a3 or 0) / math.pi) ** (1 / 3) if volume_a3 else 0.0


def solvent_fraction(volume_a3: float, box_a: float) -> float:
    """Share of a cubic box (side box_a, A) that is not the particle."""
    return max(0.0, 1.0 - float(volume_a3) / float(box_a) ** 3) if box_a else 0.0


# ------------------------------------------------------------------------------------------------- the record
def _s(v) -> str:
    return "" if v is None else str(v).strip()


def _f(v) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) and x > 0 else 0.0
    except (TypeError, ValueError):
        return 0.0


def _signed(v) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _i(v, d: int = 1) -> int:
    try:
        return max(1, int(round(float(v))))
    except (TypeError, ValueError):
        return d


def _ids(v, kind: str) -> list:
    """A list of ids from a list or a text (commas, spaces, semicolons); normalised per kind, duplicates dropped."""
    vals = v if isinstance(v, (list, tuple)) else re.split(r"[\s,;]+", _s(v))
    out = []
    for x in vals:
        x = _s(x)
        if not x:
            continue
        if kind == "pdb":
            x = x.upper().replace("PDB_0000", "")
        elif kind == "emdb":
            d = re.sub(r"\D", "", x)
            x = f"EMD-{d}" if d else ""
        elif kind == "uniprot":
            x = x.upper()
        elif kind == "alphafold":
            x = x.upper()
            x = x if x.startswith("AF-") else f"AF-{x}-F1"
        elif kind == "doi":
            x = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", x, flags=re.I)
        if x and x not in out:
            out.append(x)
    return out


def chain_list(v) -> list:
    """Chain ids from "A, B" / "A B" / ["A", "B"]."""
    vals = v if isinstance(v, (list, tuple)) else re.split(r"[\s,;]+", _s(v))
    return [c for c in (_s(x) for x in vals) if c]


def empty() -> dict:
    return dict(version=VERSION, name="", description="", organism="", expression_system="", particle_type="",
                membrane_mimetic="", notes="", components=[], ligands=[], symmetry="", helical_rise_a=0.0,
                helical_twist_deg=0.0, helical_sym="", longest_a=0.0, diameter_a=0.0, size_source="",
                **{k: [] for k in REF_KINDS}, ref_info={}, collection=dict(microscope="", detector="", grid="",
                                                                            vitrification="", notes=""), updated=0.0)


def _component(c: dict) -> dict:
    seq = clean_sequence(c.get("sequence"))
    kind = c.get("kind") if c.get("kind") in KINDS else (guess_kind(seq) if seq else "protein")
    out = dict(name=_s(c.get("name")), chains=", ".join(chain_list(c.get("chains"))), copies=_i(c.get("copies")),
               kind=kind, sequence=seq, uniprot=(_ids(c.get("uniprot"), "uniprot") or [""])[0],
               organism=_s(c.get("organism")), longest_a=_f(c.get("longest_a")), note=_s(c.get("note")))
    # A blank count contributes one copy until Fetch can use a deposited count such as 6CVM's four copies.
    if c.get("copies") in (None, "") or c.get("copies_set") is False:
        out["copies_set"] = False
    out["mass_da"] = mass_of(seq, kind) if seq else _f(c.get("mass_da"))
    out["mass_from"] = "sequence" if seq else ("typed" if out["mass_da"] else "")
    out["structure"] = _s(c.get("structure"))
    out["hits"] = [_hit(h) for h in (c.get("hits") or [])[:MAX_HITS] if isinstance(h, dict) and _s(h.get("id"))]
    return out


MAX_HITS = 12
HIT_KEYS = dict(id=str, kind=str, source=str, title=str, organism=str, accession=str, identity=float, coverage=float,
                aligned=int, plddt=float, length=int, note=str)


def _hit(h: dict) -> dict:
    """One structure found for a component's sequence (seqfind.find_structures): id (AF-P00722-F1 / PDB 6CVM.A), kind
    (alphafold / pdb), source (how it was found), identity and coverage of the component's sequence (0-1), ..."""
    out = {}
    for k, t in HIT_KEYS.items():
        v = h.get(k)
        if v in (None, ""):
            continue
        try:
            out[k] = t(v) if t is not str else _s(v)
        except (TypeError, ValueError):
            continue
    return out


def _ligand(c: dict) -> dict:
    return dict(name=_s(c.get("name")), kind=c.get("kind") if c.get("kind") in LIGAND_KINDS else "ligand",
                ccd=_s(c.get("ccd")).upper(), copies=_i(c.get("copies")), mass_da=_f(c.get("mass_da")))


def symmetry_text(v, *, allow_d1: bool = False) -> str:
    """The user's point group in RELION's form (C1, C3, D2, T, O, I, I1-I4); '' when empty; ValueError otherwise."""
    s = _s(v).upper().replace(" ", "")
    if not s:
        return ""
    m = re.fullmatch(r"([CD])(\d{1,3})", s)
    if m and int(m.group(2)) >= (2 if m.group(1) == "D" and not allow_d1 else 1):
        return f"{m.group(1)}{int(m.group(2))}"         # (C01 is C1: one spelling per group)
    if re.fullmatch(r"T|O|I[1-4]?", s):
        return s
    raise ValueError(f"symmetry {v!r}: a point group such as C1, C3, D2, T, O or I (helical: rise and twist)")


def normalize(d: dict | None) -> dict:
    """A sample record cleaned and typed (unknown keys dropped, masses from the sequences, ids normalised); an older
    version is migrated here."""
    d = dict(d or {})
    out = empty()
    for k in ("name", "description", "organism", "expression_system", "membrane_mimetic", "notes", "size_source",
              "helical_sym"):
        out[k] = _s(d.get(k))
    out["particle_type"] = _s(d.get("particle_type")) if _s(d.get("particle_type")) in dict(PARTICLE_TYPES) else ""
    # Stored samples could use D01 or D001 for the twofold about x. D1 keeps those operators on save.
    out["symmetry"] = symmetry_text(d.get("symmetry"), allow_d1=True)
    if out["helical_sym"]:
        out["helical_sym"] = symmetry_text(out["helical_sym"], allow_d1=True)
    out["helical_rise_a"], out["helical_twist_deg"] = _f(d.get("helical_rise_a")), _signed(d.get("helical_twist_deg"))
    out["longest_a"], out["diameter_a"] = _f(d.get("longest_a")), _f(d.get("diameter_a"))
    out["components"] = [_component(c) for c in d.get("components") or [] if isinstance(c, dict)
                         and (_s(c.get("name")) or c.get("sequence") or c.get("uniprot") or c.get("chains"))]
    out["ligands"] = [_ligand(c) for c in d.get("ligands") or [] if isinstance(c, dict)
                      and (_s(c.get("name")) or _s(c.get("ccd")))]
    for k in REF_KINDS:
        out[k] = _ids(d.get(k), k)
    out["ref_info"] = {str(k): v for k, v in (d.get("ref_info") or {}).items() if isinstance(v, dict)}
    col = d.get("collection") or {}
    out["collection"] = {k: _s(col.get(k)) for k in out["collection"]}
    out["updated"] = float(d.get("updated") or 0)
    return out


def _pj(project) -> str:
    return os.path.join(str(getattr(project, "root", project)), "project.json")


def read(project) -> dict:
    """The project's sample (normalised; empty fields when none was written)."""
    try:
        with open(_pj(project), encoding="utf-8") as f:
            d = json.load(f).get("sample")
    except (OSError, ValueError, AttributeError):
        d = None
    try:
        return normalize(d if isinstance(d, dict) else {})
    except ValueError:                                  # a hand-edited file with a bad value: the rest still reads
        dd = dict(d)
        for k in ("symmetry", "helical_sym"):           # (only the field that does not read: the other is kept)
            try:
                symmetry_text(dd.get(k), allow_d1=True)
            except ValueError:
                dd.pop(k, None)
        return normalize(dd)


def save(project, d: dict) -> dict:
    """Write the sample (whole record) into project.json, atomically; returns it normalised."""
    if getattr(project, "remote", False):
        raise ValueError("the sample is written on the machine that runs the dashboard, not on a cluster node")
    s = normalize(d)
    s["updated"] = time.time()
    from . import projectfile                       # (one change at a time, never over a file it could not read)
    with _lock:
        projectfile.change(os.path.dirname(_pj(project)), lambda pj: pj.__setitem__("sample", s))
    return s


def update(project, **changes) -> dict:
    """Change some fields of the sample (components / ligands / id lists replace the old ones) and save it."""
    s = read(project)
    unknown = set(changes) - set(empty())
    if unknown:
        raise ValueError(f"not a sample field: {', '.join(sorted(unknown))} (fields: {', '.join(empty())})")
    if "collection" in changes:
        changes["collection"] = {**s["collection"], **(changes["collection"] or {})}
    s.update(changes)
    return save(project, s)


def rev(project) -> str:
    """Changes when project.json does (the dashboard re-reads the sample only then)."""
    try:
        st = os.stat(_pj(project))
        return f"{st.st_mtime_ns}-{st.st_size}"
    except OSError:
        return "0"


# ------------------------------------------------------------------------------------------------- derived numbers
def derived(s: dict) -> dict:
    """Masses and volumes of the record: per component (one copy and all copies), ligands, total; expected volume and
    the diameter of a sphere of it; a one-line summary."""
    comps, mass, vol = [], 0.0, 0.0
    for c in s.get("components") or []:
        m = float(c.get("mass_da") or 0)
        v = volume_of(m, c.get("kind", "protein"))
        comps.append(dict(name=c.get("name"), mass_da=m, total_da=m * c["copies"], volume_a3=v * c["copies"],
                          sphere_a=round(sphere_diameter(v * c["copies"]), 1), length=len(c.get("sequence") or "")))
        mass += m * c["copies"]
        vol += v * c["copies"]
    lig = sum(float(x.get("mass_da") or 0) * x["copies"] for x in s.get("ligands") or [])
    mass += lig
    vol += volume_of(lig, "other")
    missing = [c.get("name") or f"component {i + 1}" for i, c in enumerate(s.get("components") or []) if not c.get("mass_da")]
    return dict(components=comps, ligand_mass_da=lig, mass_da=round(mass, 1), volume_a3=round(vol),
                sphere_a=round(sphere_diameter(vol), 1), mass_missing=missing, summary=summary_line(s, mass))


def kda(m: float) -> str:
    m = float(m or 0)
    return f"{m / 1e6:.2f} MDa" if m >= 1e6 else f"{m / 1e3:.1f} kDa" if m >= 1e3 else f"{m:.0f} Da"


def helix_text(s: dict) -> str:
    if not s.get("helical_rise_a"):
        return ""
    return (f"helical {s['helical_rise_a']:g} Å / {s['helical_twist_deg']:g}°"
            + (f" {s['helical_sym']}" if s.get("helical_sym") and s["helical_sym"] != "C1" else ""))


def summary_line(s: dict, mass: float | None = None) -> str:
    """name · mass · symmetry (helix) - the header chip's text; '' for an empty record."""
    if mass is None:
        mass = derived(s)["mass_da"]
    parts = [s.get("name") or ""]
    if mass:
        parts.append(kda(mass))
    if s.get("symmetry"):
        parts.append(s["symmetry"])
    if s.get("helical_rise_a"):
        parts.append(helix_text(s))
    return " · ".join(p for p in parts if p)


def is_empty(s: dict) -> bool:
    return not any(s.get(k) for k in ("name", "components", "ligands", "symmetry", "helical_rise_a", "longest_a",
                                      "diameter_a", *REF_KINDS))


# ------------------------------------------------------------------------------------------------- choices
def component_of(s: dict, which) -> dict | None:
    """A component by name (case and spaces ignored, or a unique start of it), chain id, UniProt id or 1-based
    number; None for '', 'all' or 'whole' (the whole sample)."""
    w = _s(which)
    if w.lower() in ("", "all", "whole", "sample", "complex"):
        return None
    comps = s.get("components") or []
    key = lambda x: re.sub(r"\s+", " ", _s(x)).lower()
    for test in (lambda c: key(c["name"]) == key(w), lambda c: w in chain_list(c["chains"]),
                 lambda c: c.get("uniprot") and c["uniprot"] == w.upper()):
        hit = [c for c in comps if test(c)]
        if len(hit) == 1:
            return hit[0]
    named = [c for c in comps if key(c["name"]) == key(w)]
    if len(named) > 1:
        raise KeyError(f"{which!r} names {len(named)} components of the sample (chains "
                       f"{'; '.join(c['chains'] or '?' for c in named)}): give a chain id or the component's number")
    if w.isdigit() and 1 <= int(w) <= len(comps):
        return comps[int(w) - 1]
    hit = [c for c in comps if key(c["name"]).startswith(key(w))]
    if len(hit) == 1:
        return hit[0]
    raise KeyError(f"no component {which!r} in the sample (components: "
                   f"{', '.join(c['name'] or c['chains'] or '?' for c in comps) or 'none'})")


def components_of(s: dict, which: str) -> list:
    """The components a job's `components` setting names (comma-separated; each as component_of, except that a name
    several components share - a fetched entry's entities of one name, e.g. a cleaved precursor's chains - names them
    all). Empty: []."""
    key = lambda x: re.sub(r"\s+", " ", _s(x)).lower()        # noqa: E731
    out = []
    for w in re.split(r"\s*,\s*", _s(which)):
        if not w.strip():
            continue
        named = [c for c in s.get("components") or [] if key(c["name"]) == key(w)]
        for c in (named if len(named) > 1 else [component_of(s, w)]):
            if c is not None and all(c is not x for x in out):
                out.append(c)
    return out


def choices(s: dict) -> dict:
    """What the "from sample" picker offers, by kind; each choice {label, value, of} (of: '' = the whole sample, else
    the component's name). size: particle sizes (A); volume: expected volumes (A^3); symmetry / helix: the user's
    statements only; pdb / emdb / alphafold / uniprot: ids; chains: a component's chain ids; components: names."""
    d = derived(s)
    whole = s.get("name") or "the sample"
    size, volume = [], []
    if s.get("diameter_a"):
        size.append(dict(label=f"{whole}: diameter {s['diameter_a']:g} Å", value=s["diameter_a"], of="", what="diameter"))
    if s.get("longest_a"):
        size.append(dict(label=f"{whole}: longest dimension {s['longest_a']:g} Å", value=s["longest_a"], of="",
                         what="longest"))
    if d["sphere_a"]:
        size.append(dict(label=f"{whole}: ≈ {d['sphere_a']:.0f} Å (a sphere of its mass: a lower bound)",
                         value=round(d["sphere_a"]), of="", what="sphere"))
    if d["volume_a3"]:
        volume.append(dict(label=f"{whole}: {d['volume_a3'] / 1e6:.3g} M Å³ ({kda(d['mass_da'])})",
                           value=d["volume_a3"], of="", what="volume"))
    comps = s.get("components") or []
    for c, cd in zip(comps, d["components"]):
        nm = c["name"] or c["chains"] or "component"
        if c.get("longest_a"):
            size.append(dict(label=f"{nm}: longest dimension {c['longest_a']:g} Å", value=c["longest_a"], of=nm,
                             what="longest"))
        elif cd["sphere_a"] and len(comps) > 1:
            size.append(dict(label=f"{nm}: ≈ {cd['sphere_a']:.0f} Å (sphere of its mass, {c['copies']} "
                                   f"cop{'y' if c['copies'] == 1 else 'ies'})", value=round(cd["sphere_a"]), of=nm,
                             what="sphere"))
        if cd["volume_a3"] and len(comps) > 1:
            volume.append(dict(label=f"{nm}: {cd['volume_a3'] / 1e6:.3g} M Å³ ({kda(cd['total_da'])})",
                               value=round(cd["volume_a3"]), of=nm, what="volume"))
    info = s.get("ref_info") or {}
    ids = lambda k, fmt: [dict(label=fmt(x), value=x, of="") for x in s.get(k) or []]
    title = lambda key: (lambda t: f" · {t[:70]}" if t else "")((info.get(key) or {}).get("title", ""))
    chains = [dict(label=f"{c['name'] or 'component'}: chains {c['chains']}", value=c["chains"], of=c["name"])
              for c in comps if c.get("chains")]
    all_ch = [x for c in comps for x in chain_list(c["chains"])]
    if len(chains) > 1:
        chains.insert(0, dict(label=f"{whole}: every chain ({', '.join(all_ch)})", value=", ".join(all_ch), of=""))
    out = dict(size=size, volume=volume, pdb=ids("pdb", lambda x: f"PDB {x}{title('PDB ' + x)}"),
               emdb=ids("emdb", lambda x: f"{x}{title(x)}"),
               alphafold=ids("alphafold", lambda x: f"AlphaFold {x}{title(x)}"),
               uniprot=ids("uniprot", lambda x: f"UniProt {x}{title('UniProt ' + x)}"),
               chains=chains, components=[dict(label=f"{c['name']} ({c['chains'] or 'no chains given'}, "
                                                     f"{len(c['sequence'])} residues)", value=c["name"], of=c["name"])
                                          for c in comps if c.get("name") and c.get("sequence")],
               symmetry=[dict(label=f"Use sample symmetry ({s['symmetry']})", value=s["symmetry"], of="")]
               if s.get("symmetry") else [],
               helix=[dict(label=f"Use sample helix ({helix_text(s)})", value=dict(
                   helical_rise_a=s["helical_rise_a"], helical_twist_deg=s["helical_twist_deg"],
                   helical_sym=s.get("helical_sym") or "C1"), of="")] if s.get("helical_rise_a") else [])
    return out


# ------------------------------------------------------------------------------------------------- forms
# job type -> {setting: what of the sample}: a new form's field holding its default (0: none) starts from it
FORM_SIZES = {"Pick": dict(diameter_a="diameter"), "ManualPick": dict(diameter_a="diameter"),
              "ImportPicks": dict(diameter_a="diameter"),
              "Extract": dict(particle_a="longest"), "ImportParticles": dict(particle_a="longest"),
              "TemplateMatch": dict(diameter_a="longest"), "Class2D": dict(diameter_a="mask")}


def form_defaults(project, job_type: str) -> dict:
    """{settings, source, why}: a new job form's particle size from the sample (diameter for the pickers, longest
    dimension for Extract / TemplateMatch / ImportParticles, 1.25 x the longest for Class2D's mask, as its own default
    does from the extraction). Never symmetry (the user's choice: the picker offers it as a click)."""
    want = FORM_SIZES.get(job_type)
    if not want:
        return membrane_defaults(project, job_type)
    s = read(project)
    dia, lon = s.get("diameter_a") or 0.0, s.get("longest_a") or 0.0
    vals = dict(diameter=dia or lon, longest=lon or dia, mask=round(1.25 * (lon or dia)) if (lon or dia) else 0)
    out, why = {}, {}
    for field, what in want.items():
        if vals[what]:
            out[field] = vals[what]
            why[field] = dict(diameter="the sample's diameter", longest="the sample's longest dimension",
                              mask="1.25 x the sample's longest dimension")[what]
    mem = membrane_defaults(project, job_type)
    out.update(mem["settings"])
    why.update(mem["why"])
    return dict(settings=out, source=s.get("name") or "the sample" if out else "", why=why)


MEMBRANE_JOBS = ("Refine3D", "InitialModel")   # job types a membrane sample starts with a built-in preset's values
MEMBRANE_PRESET = {"Refine3D": "Membrane or flexible"}
# InitialModel: the values of the former preset "Small or membrane particle" (retired: for one map they are
# the defaults); start "particles" still matters for several models and filament segments
MEMBRANE_VALUES = {"InitialModel": dict(start="particles", sgd_rounds=80, sgd_res_end_a=10.0, sgd_starts=3)}


NO_MIMETIC = {"", "none", "no", "n/a", "na", "nan", "null", "nil", "false", "-", "--", "0", "not applicable",
              "no mimetic", "soluble"}       # words typed in the free-text field that name no membrane mimetic


def is_membrane(s: dict) -> bool:
    """The sample record says membrane protein (particle_type, or a membrane mimetic named; "none", "n/a", ... name
    none)."""
    mim = " ".join(str(s.get("membrane_mimetic") or "").lower().split()).strip(" .")
    return s.get("particle_type") == "membrane" or mim not in NO_MIMETIC


def membrane_defaults(project, job_type: str) -> dict:
    """{settings, source, why}: a Refine3D of a membrane sample starts from the built-in "Membrane or flexible" preset
    (local regularisation weighs the micelle / nanodisc down; jobpresets.BUILTIN). EMPIAR-10330 PfCRT + Fab in a
    nanodisc, 16,905 particles, from the right start: Standard 7.96 A, Standard + local_reg 4.2 A, Membrane or flexible
    3.74 A (map-model FSC 0.5 vs 6UKJ 7.76 / - / 3.70 A); HCN1 / CB1 gained on the model too (the preset's comment).
    Its InitialModel starts from the particles (MEMBRANE_VALUES: three starts): the 2D-class start gave PfCRT a wrong
    map (map-model 8.87 A), this one 3.74 A.
    Under every setting the user gives (form, API, MCP, Live, workflows)."""
    none = dict(settings={}, source="", why={})
    if job_type not in MEMBRANE_JOBS:
        return none
    try:
        s = read(project)
    except Exception:                    # noqa: BLE001 - no / broken sample record: nothing
        return none
    if not is_membrane(s):
        return none
    if job_type in MEMBRANE_VALUES:
        vals = dict(MEMBRANE_VALUES[job_type])
        return dict(settings=vals, source=s.get("name") or "the sample",
                    why={k: "membrane sample: ab initio from the particles" for k in vals})
    from . import jobpresets
    name = MEMBRANE_PRESET[job_type]
    p = next((x for x in jobpresets.BUILTIN if x["type"] == job_type and x["name"] == name), None)
    if p is None:
        return none
    vals = dict(p["values"])
    return dict(settings=vals, source=s.get("name") or "the sample",
                why={k: f"membrane sample: {name} preset" for k in vals})


# ------------------------------------------------------------------------------------------------- data collection
def collection(project) -> dict:
    """The data collection as the project's jobs have it (read-only): voltage, Cs, pixel size, binning, dose, frames,
    movies, detector (from a movie's frame size) - from the newest MotionCtf job (and its Import); the user's own
    fields (grid, vitrification, ...) are in the record's collection."""
    out = dict(source="")
    try:
        jobs = project.jobs()
    except Exception:                                   # noqa: BLE001 - no catalog
        return out
    mc = jobs[(jobs["type"] == "MotionCtf") & (jobs["status"] != "deleted")]
    if len(mc):
        j = project.job(int(mc.sort_values("id")["id"].iloc[-1]))
        p = j.params or {}
        out.update(source=j.name, voltage_kv=p.get("kv"), cs_mm=p.get("cs_mm"), apix=p.get("apix"),
                   bin=p.get("bin"), dose_total=p.get("dose_total"), amp_contrast=p.get("amp_contrast"),
                   ctf=p.get("ctf") or "fit", stain=bool(p.get("stain")))
        if p.get("apix") and p.get("bin"):
            out["micrograph_apix"] = round(float(p["apix"]) * float(p["bin"]), 4)
        imp = None
        try:
            imp = project.ancestor(j, "Import")
        except Exception:                               # noqa: BLE001
            pass
    else:
        imp = None
        im = jobs[(jobs["type"] == "Import") & (jobs["status"] != "deleted")]
        if len(im):
            imp = project.job(int(im["id"].iloc[-1]))
    if imp is not None:
        summ = project.summary_of(imp) or {}
        out["import_job"] = imp.name
        out["frames"] = summ.get("frames")
        try:
            out["movies"] = project.movie_count(imp)
            mv = project.movies(imp).head(1)
            if len(mv):
                from .mtf import detector_of, frame_shape
                path = str(mv["path"].iloc[0])
                path = project.abs(path)
                if path.lower().endswith(".eer"):
                    out["detector"] = "Falcon 4 (EER)"
                else:
                    det, sr = detector_of(frame_shape(path))
                    if det:
                        out["detector"] = det + (" super-resolution" if sr > 1 else "")
                out["movie_format"] = os.path.splitext(path)[1].lstrip(".").lower()
        except Exception:                               # noqa: BLE001 - movies moved / unreadable: the rest stays
            pass
    if out.get("dose_total") and out.get("frames"):
        out["dose_per_frame"] = round(float(out["dose_total"]) / max(1, int(out["frames"])), 3)
    return {k: v for k, v in out.items() if v not in (None, "")}


# ------------------------------------------------------------------------------------------------- fetching
def _cache_dir(project) -> str | None:
    return os.path.join(str(getattr(project, "root", project)), "models", "metadata") if project is not None else None


def get_json(url: str, cache: str | None = None, timeout: float = 30.0):
    """GET a public JSON endpoint (a generic User-Agent, nothing about the user), cached by URL in `cache` (the
    project's models/metadata/: a second Fetch of the same id reads the file)."""
    import urllib.request
    path = os.path.join(cache, hashlib.sha1(url.encode()).hexdigest()[:16] + ".json") if cache else None
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with netssl.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    if path:
        os.makedirs(cache, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f)
        pathmap.replace(tmp, path)
    return d


RCSB = "https://data.rcsb.org/rest/v1/core/"
UNIPROT = "https://rest.uniprot.org/uniprotkb/{acc}.json"
EMDB_API = "https://www.ebi.ac.uk/emdb/api/entry/{id}"
ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction/{acc}"
POINT_GROUPS = {"Cyclic", "Dihedral", "Tetrahedral", "Octahedral", "Icosahedral"}


def _kind_of_poly(t: str) -> str:
    t = (t or "").lower()
    return "dna" if "deoxyribonucleotide" in t and "/" not in t else "rna" if "ribonucleotide" in t else \
        "protein" if "polypeptide" in t else "other"


def _ligand_kind(name: str, ccd: str) -> str:
    n = (name or "").upper()
    if " ION" in f" {n}" or n.endswith("ION") or len(ccd) <= 2 and ccd.isalpha():
        return "ion"
    if any(w in n for w in ("ACETYLGLUCOSAMINE", "MANNOS", "FUCOS", "GALACTOS", "GLUCOS", "SIALIC", "NEURAMINIC")):
        return "glycan"
    if any(w in n for w in ("CHOLESTEROL", "PHOSPHATIDYL", "PHOSPHO", "LIPID", "OLEOYL", "PALMITOYL", "DODECYL",
                            "MALTOSIDE", "DIGITONIN", "GLYCO-DIOSGENIN")):
        return "lipid"
    if any(w in n for w in ("ADENOSINE", "NICOTINAMIDE", "FLAVIN", "HEME", "PROTOPORPHYRIN", "COENZYME", "PYRIDOXAL",
                            "IRON/SULFUR", "THIAMIN", "BIOTIN")):
        return "cofactor"
    return "ligand"


def _name(n: str) -> str:
    """'MAGNESIUM ION' -> 'Magnesium ion' (names written in capitals only); mixed case kept."""
    n = str(n or "").strip()
    return n[:1].upper() + n[1:].lower() if n.isupper() else n


def fetch_pdb(pid: str, get=get_json, cache=None) -> dict:
    """A PDB entry from the RCSB data API as a partial sample: name, its polymer entities as components (sequence,
    chains, copies in the deposited model, UniProt, organism), ligands / ions / glycans, EMDB ids, DOI; ref_info: title,
    resolution, method, the deposited assembly's symmetry (shown, not used: the symmetry is the user's statement)."""
    pid = _ids(pid, "pdb")[0] if _ids(pid, "pdb") else ""
    if not re.fullmatch(r"[0-9][A-Z0-9]{3}", pid):
        raise ValueError(f"{pid!r} is not a PDB id (e.g. 6CVM)")
    e = get(f"{RCSB}entry/{pid}", cache)
    ids = e.get("rcsb_entry_container_identifiers") or {}
    comps, orgs, hosts = [], [], []
    for eid in ids.get("polymer_entity_ids") or []:
        p = get(f"{RCSB}polymer_entity/{pid}/{eid}", cache)
        ci = p.get("rcsb_polymer_entity_container_identifiers") or {}
        ch = ci.get("auth_asym_ids") or ci.get("asym_ids") or []
        pe = p.get("rcsb_polymer_entity") or {}
        org = [o.get("scientific_name") for o in p.get("rcsb_entity_source_organism") or [] if o.get("scientific_name")]
        host = [o.get("scientific_name") for o in p.get("rcsb_entity_host_organism") or [] if o.get("scientific_name")]
        orgs += org
        hosts += host
        comps.append(dict(name=pe.get("pdbx_description") or f"entity {eid}", chains=", ".join(ch),
                          copies=len(ch) or int(pe.get("pdbx_number_of_molecules") or 1),
                          copies_set=bool(ch or pe.get("pdbx_number_of_molecules")),
                          kind=_kind_of_poly((p.get("entity_poly") or {}).get("type")),
                          sequence=(p.get("entity_poly") or {}).get("pdbx_seq_one_letter_code_can") or "",
                          uniprot=(ci.get("uniprot_ids") or [""])[0], organism=org[0] if org else "",
                          note=f"PDB {pid} entity {eid}"))
    ligs = []
    for eid in ids.get("non_polymer_entity_ids") or []:
        n = get(f"{RCSB}nonpolymer_entity/{pid}/{eid}", cache)
        nm = n.get("pdbx_entity_nonpoly") or {}
        ne = n.get("rcsb_nonpolymer_entity") or {}
        ccd = nm.get("comp_id") or ""
        if ccd in ("HOH", "DOD"):
            continue
        ligs.append(dict(name=_name(nm.get("name") or ccd), ccd=ccd, kind=_ligand_kind(nm.get("name"), ccd),
                         copies=int(ne.get("pdbx_number_of_molecules") or 1),
                         mass_da=round(float(ne.get("formula_weight") or 0) * 1000, 1)))
    for eid in ids.get("branched_entity_ids") or []:
        try:
            b = get(f"{RCSB}branched_entity/{pid}/{eid}", cache)
        except Exception:                               # noqa: BLE001 - listed but not served (5A63's glycans: 404)
            continue
        be = b.get("rcsb_branched_entity") or {}
        ligs.append(dict(name=be.get("pdbx_description") or f"glycan {eid}", kind="glycan", ccd="",
                         copies=int(be.get("pdbx_number_of_molecules") or 1),
                         mass_da=round(float(be.get("formula_weight") or 0) * 1000, 1)))
    sym, helix = "", None
    for a in (ids.get("assembly_ids") or [])[:1]:
        try:
            asm = get(f"{RCSB}assembly/{pid}/{a}", cache)
        except Exception:                               # noqa: BLE001 - an entry without assembly records
            asm = {}
        for g in asm.get("rcsb_struct_symmetry") or []:
            if g.get("kind") == "Global Symmetry" and g.get("type") in POINT_GROUPS:
                sym = str(g.get("symbol") or "")
            elif g.get("kind") == "Global Symmetry" and g.get("type") == "Helical":
                helix = dict(symbol=g.get("symbol"))
    rec = e.get("em_3d_reconstruction") or [{}]
    hel = e.get("em_helical_entity") or [{}]
    if hel and hel[0].get("axial_rise_per_subunit"):
        helix = dict(rise_a=hel[0].get("axial_rise_per_subunit"), twist_deg=hel[0].get("angular_rotation_per_subunit"),
                     sym=hel[0].get("axial_symmetry"))
    doi = (e.get("rcsb_primary_citation") or {}).get("pdbx_database_id_doi") or ""
    info = dict(title=(e.get("struct") or {}).get("title", ""), resolution_a=rec[0].get("resolution"),
                method=(e.get("exptl") or [{}])[0].get("method", ""), symmetry=sym, emdb=ids.get("emdb_ids") or [],
                mass_kda=(e.get("rcsb_entry_info") or {}).get("molecular_weight"), doi=doi)
    if helix:
        info["helix"] = helix
    return dict(name=info["title"], organism=orgs[0] if orgs else "", expression_system=hosts[0] if hosts else "",
                components=comps, ligands=ligs, pdb=[pid], emdb=ids.get("emdb_ids") or [], doi=[doi] if doi else [],
                uniprot=sorted({c["uniprot"] for c in comps if c["uniprot"]}), ref_info={f"PDB {pid}": info})


def fetch_uniprot(acc: str, get=get_json, cache=None) -> dict:
    """A UniProt entry as one component (name, sequence, organism, gene) and its ref_info (subunit text, mass)."""
    acc = (_ids(acc, "uniprot") or [""])[0]
    if not re.fullmatch(r"[A-Z0-9]{6,10}(-\d+)?", acc):
        raise ValueError(f"{acc!r} is not a UniProt accession (e.g. P00722)")
    u = get(UNIPROT.format(acc=acc), cache)
    pd_ = u.get("proteinDescription") or {}
    nm = ((pd_.get("recommendedName") or {}).get("fullName") or {}).get("value") or \
        (((pd_.get("submissionNames") or [{}])[0].get("fullName")) or {}).get("value") or acc
    gene = ((u.get("genes") or [{}])[0].get("geneName") or {}).get("value", "")
    org = (u.get("organism") or {}).get("scientificName", "")
    seq = (u.get("sequence") or {}).get("value", "")
    sub = [t.get("value", "") for c in u.get("comments") or [] if c.get("commentType") == "SUBUNIT"
           for t in c.get("texts") or []]
    info = dict(title=f"{nm}{' (' + gene + ')' if gene else ''}, {org}", mass_da=(u.get("sequence") or {}).get("molWeight"),
                length=(u.get("sequence") or {}).get("length"), subunit=" ".join(sub)[:400])
    return dict(organism=org, components=[dict(name=nm, kind="protein", sequence=seq, uniprot=acc, organism=org,
                                               copies=1, copies_set=False,
                                               note=f"UniProt {acc}" + (f", gene {gene}" if gene else ""))],
                uniprot=[acc], ref_info={f"UniProt {acc}": info})


def _val(x):
    return x.get("valueOf_") if isinstance(x, dict) else x


def fetch_emdb(eid: str, get=get_json, cache=None) -> dict:
    """An EMDB entry: name, components (macromolecules: name, copies, sequence, UniProt), PDB ids, DOI; ref_info: title,
    resolution, recommended contour, pixel size, the applied symmetry (point group or helical parameters) - shown."""
    eid = (_ids(eid, "emdb") or [""])[0]
    if not eid:
        raise ValueError(f"{eid!r} is not an EMDB id (e.g. EMD-7770)")
    e = get(EMDB_API.format(id=eid), cache)
    sd = ((e.get("structure_determination_list") or {}).get("structure_determination") or [{}])[0]
    ip = (sd.get("image_processing") or [{}])[0]
    fr = ip.get("final_reconstruction") or {}
    sym = fr.get("applied_symmetry") or {}
    helix = None
    if sym.get("helical_parameters"):
        h = sym["helical_parameters"]
        helix = dict(rise_a=_val(h.get("delta_z")), twist_deg=_val(h.get("delta_phi")), sym=h.get("axial_symmetry"))
    cl = ((e.get("map") or {}).get("contour_list") or {}).get("contour") or []
    best = next((c for c in cl if c.get("primary")), cl[0] if cl else None)
    ps = ((e.get("map") or {}).get("pixel_spacing") or {}).get("x")
    smp = e.get("sample") or {}
    comps, ligs = [], []
    for m in (smp.get("macromolecule_list") or {}).get("macromolecule") or []:
        it = m.get("instance_type", "")
        if it == "ligand":
            ccd = str(m.get("formula") or "").upper()
            if ccd not in ("HOH", "DOD"):
                mw = _val(((m.get("molecular_weight") or {}).get("theoretical") or {}))
                ligs.append(dict(name=_name(_val(m.get("name")) or ccd), ccd=ccd, copies=_i(m.get("number_of_copies")),
                                 kind=_ligand_kind(_val(m.get("name")) or "", ccd),
                                 mass_da=round(float(mw) * 1e6, 1) if mw else 0.0))
            continue
        sq = m.get("sequence") or {}
        up = [_val(r) for r in sq.get("external_references") or [] if r.get("type_") == "UNIPROTKB"]
        org = ((m.get("natural_source") or {}) if isinstance(m.get("natural_source"), dict)
               else ((m.get("natural_source") or [{}])[0])).get("organism")
        comps.append(dict(name=_val(m.get("name")) or "", copies=_i(m.get("number_of_copies")),
                          copies_set=bool(m.get("number_of_copies")),
                          kind="dna" if "dna" in it else "rna" if "rna" in it else "protein" if "protein" in it else "other",
                          sequence=sq.get("string") or "", uniprot=up[0] if up else "", organism=_val(org) or "",
                          note=f"{eid} macromolecule {m.get('macromolecule_id', '')}".strip()))
    pdbs = [str(r.get("pdb_id", "")).upper() for r in ((e.get("crossreferences") or {}).get("pdb_list") or {})
            .get("pdb_reference") or []]
    refs = ((((e.get("crossreferences") or {}).get("citation_list") or {}).get("primary_citation") or {})
            .get("citation_type") or {}).get("external_references") or []
    doi = next((_val(r) for r in refs if r.get("type_") == "DOI"), "") or ""
    res = _val((fr.get("resolution") or {}))
    info = dict(title=(e.get("admin") or {}).get("title", ""), resolution_a=float(res) if res else None,
                contour=best.get("level") if best else None, apix=float(_val(ps)) if ps else None,
                symmetry=sym.get("point_group") or "", method=sd.get("method", ""), pdb=pdbs, doi=doi)
    if helix:
        info["helix"] = helix
    return dict(name=_val(smp.get("name")) or info["title"], components=comps, ligands=ligs, emdb=[eid], pdb=pdbs,
                doi=[re.sub(r"^doi:", "", doi)] if doi else [], ref_info={eid: info})


def fetch_alphafold(acc: str, get=get_json, cache=None) -> dict:
    """The AlphaFold DB prediction of a UniProt accession: its id (AF-<acc>-F1, a model input fetch_model reads) and
    ref_info (model file, mean pLDDT)."""
    a = (_ids(acc, "uniprot") or [""])[0].replace("AF-", "").split("-F")[0]
    d = get(ALPHAFOLD_API.format(acc=a), cache)
    d = (d or [{}])[0] if isinstance(d, list) else d
    af = d.get("entryId") or f"AF-{a}-F1"
    return dict(alphafold=[af], uniprot=[d.get("uniprotAccession") or a],
                ref_info={af: dict(title=f"{d.get('uniprotDescription', '')} (predicted)".strip(),
                                   plddt=d.get("globalMetricValue"), cif=d.get("cifUrl"),
                                   version=d.get("latestVersion"))})


def merge(s: dict, add: dict) -> tuple[dict, list]:
    """The fetched record `add` merged into `s`: empty fields filled, components added unless one exists - a component
    with no sequence and the fetched one's name or chains, else one with the same sequence, else one with the same
    UniProt id / name (its empty parts filled; a filled sequence brings its kind: protein / RNA / DNA) -, ids appended,
    ref_info added or refreshed. Each rule is tried for every fetched component before the next (a fetched entity never
    takes the component that a later one matches exactly), two components of one record never fill the same component, and a component
    with another sequence on other chains is another entity (a cleaved precursor's chains share its UniProt id and
    often its name: 8UT2's F2 and F1 - the second was dropped before). Symmetry and helical parameters are never filled
    (the user states them). Returns (merged, the fields that changed)."""
    out, filled = copy.deepcopy(s), []
    for k in ("name", "organism", "expression_system"):
        if add.get(k) and not out.get(k):
            out[k] = add[k]
            filled.append(k)
    used = set()                # ids of the components this record already matched or added
    low = lambda v: _s(v).lower()                                                   # noqa: E731

    def named_empty(x, c):              # (an empty component named so, or on the same chains)
        if x.get("sequence"):
            return False
        return bool((c["name"] and low(x.get("name")) == low(c["name"]))
                    or set(chain_list(x.get("chains"))) & set(chain_list(c["chains"])))

    def same_sequence(x, c):
        return bool(c["sequence"] and x.get("sequence") == c["sequence"])

    def same_as(x, c):
        if c["sequence"] and x.get("sequence") and x["sequence"] != c["sequence"]:
            xc, cc = set(chain_list(x.get("chains"))), set(chain_list(c["chains"]))
            if xc and cc and not xc & cc:
                return False
        return bool((c["uniprot"] and x.get("uniprot") == c["uniprot"])
                    or (c["name"] and low(x.get("name")) == low(c["name"])))
    fetched = [_component(c) for c in add.get("components") or []]
    match = [None] * len(fetched)
    for rule in (named_empty, same_sequence, same_as):
        for i, c in enumerate(fetched):
            if match[i] is not None:
                continue
            cands = [x for x in out["components"] if id(x) not in used and rule(x, c)]
            cc = set(chain_list(c["chains"]))       # (several: the one on the same chains first)
            x = next((x for x in cands if cc & set(chain_list(x.get("chains")))), cands[0] if cands else None)
            if x is not None:
                match[i] = x
                used.add(id(x))
    for c, same in zip(fetched, match):
        if same is None:
            out["components"].append(c)
            filled.append(f"component {c['name']}")
            continue
        if same.get("copies_set") is False and c.get("copies_set") is not False:
            same["copies"] = c["copies"]
            same.pop("copies_set")
            filled.append(f"{same.get('name') or c['name'] or 'component'} copies")
        for k in ("sequence", "uniprot", "chains", "organism", "name"):
            if c.get(k) and not same.get(k):
                same[k] = c[k]
                filled.append(f"{same.get('name') or 'component'} {k}")
                if k == "sequence" and same.get("kind") != c["kind"]:
                    same["kind"] = c["kind"]
                    filled.append(f"{same.get('name') or 'component'} kind")
    for g in add.get("ligands") or []:
        if not any(x.get("ccd") and x["ccd"] == _s(g.get("ccd")).upper() or _s(x.get("name")).lower() == _s(g.get("name")).lower()
                   for x in out["ligands"]):
            out["ligands"].append(_ligand(g))
            filled.append(f"ligand {g.get('name')}")
    for k in REF_KINDS:
        for x in _ids(add.get(k), k):
            if x not in out[k]:
                out[k].append(x)
                filled.append(f"{k} {x}")
    # A changed contour or resolution can be the only update for an ID already listed.
    ref_info = out.setdefault("ref_info", {})
    for key, value in (add.get("ref_info") or {}).items():
        if ref_info.get(key) != value:
            ref_info[key] = value
            filled.append(f"{key} metadata")
    return normalize(out), filled


# ------------------------------------------------------------------------------------------------- FASTA
_UNIPROT_ACC = re.compile(r"\b([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?\b")


def _header(h: str) -> dict:
    """What a FASTA header says: name, UniProt accession, chains and copies. Read: UniProt ('sp|P00722|BGAL_ECOLI
    Beta-galactosidase OS=...'), RCSB ('6CVM_1|Chains A, B, C, D|Beta-galactosidase|Escherichia coli (562)'), and any
    header with 'copies=4' / 'x4' / 'chains=A,B' tokens; else the whole header is the name."""
    h = h.strip().lstrip(">").strip()
    out = dict(name="", uniprot="", chains="", copies=0, organism="", header=h)
    m = re.search(r"\bcop(?:y|ies)\s*[=:]\s*(\d+)", h, re.I) or re.search(r"(?:^|\s)[x×](\d+)(?:\s|$)", h)
    if m:
        out["copies"] = int(m.group(1))
        h = (h[:m.start()] + " " + h[m.end():]).strip()
    m = re.search(r"\bchains?\s*[=:]\s*([A-Za-z0-9]+(?:\s*,\s*[A-Za-z0-9]+)*)", h, re.I)
    if m:
        out["chains"] = ", ".join(chain_list(m.group(1)))
        h = (h[:m.start()] + " " + h[m.end():]).strip()
    parts = [p.strip() for p in h.split("|")]
    if len(parts) >= 3 and parts[0].lower() in ("sp", "tr"):              # UniProt
        out["uniprot"] = parts[1].upper()
        rest = parts[2].split(" ", 1)
        desc = rest[1] if len(rest) > 1 else rest[0]
        org = re.search(r"\bOS=(.+?)(?:\s[A-Z]{2}=|$)", desc)
        out["organism"] = org.group(1).strip() if org else ""
        out["name"] = re.split(r"\s[A-Z]{2}=", desc)[0].strip()
    elif len(parts) >= 3 and re.fullmatch(r"[0-9][A-Za-z0-9]{3}_\d+", parts[0]):   # RCSB
        ch = re.sub(r"^chains?\s*", "", parts[1], flags=re.I)
        # "C[auth E]": the author's chain id (E), which the model files use
        ids = [(re.search(r"\[auth\s*([^\]]+)\]", c).group(1).strip() if "[auth" in c else c.strip().split()[-1])
               for c in ch.split(",") if c.strip()]
        out["chains"] = out["chains"] or ", ".join(ids)
        out["copies"] = out["copies"] or len(ids)
        out["name"] = parts[2]
        out["organism"] = re.sub(r"\s*\(\d+\)$", "", parts[3]) if len(parts) > 3 else ""
    else:
        out["name"] = " ".join(h.split())
        m = _UNIPROT_ACC.search(h)
        if m and re.search(r"(uniprot|\bup\b|\bacc|\|)", h, re.I):
            out["uniprot"] = m.group(1)
    return out


def parse_fasta(text: str) -> list:
    """The entries of a FASTA text: [{name, header, sequence, kind, uniprot, chains, copies, organism}] in file order
    (sequence: one-letter codes, '*' / '-' / digits / spaces left out). A text without '>' is one unnamed entry."""
    text = str(text or "")
    if ">" not in text:
        s = clean_sequence(text)
        return [dict(name="", header="", sequence=s, kind=guess_kind(s), uniprot="", chains="", copies=0, organism="")] \
            if s else []
    out, cur, lines = [], None, []

    def close():
        s = clean_sequence("\n".join(lines))
        if cur is not None and s:
            out.append(dict(cur, sequence=s, kind=guess_kind(s)))
    for ln in text.splitlines():
        if ln.lstrip().startswith(">"):
            close()
            cur, lines = _header(ln), []
        elif not ln.lstrip().startswith(";"):
            lines.append(ln)
    close()
    return out


def components_from_fasta(text: str, copies: int = 0) -> list:
    """Sample components from a FASTA text: one per entry, identical sequences joined (their copies added); copies:
    the default number of copies for an entry whose header says none (0: 1)."""
    comps: list = []
    for e in parse_fasta(text):
        same = next((c for c in comps if c["sequence"] == e["sequence"]), None)
        n = int(e.get("copies") or copies or 1)
        if same is not None:
            same["copies"] += n
            same["copies_set"] = True
            same["chains"] = ", ".join(chain_list(same["chains"]) + [c for c in chain_list(e["chains"])
                                                                      if c not in chain_list(same["chains"])])
            continue
        comps.append(dict(name=e["name"] or f"entity {len(comps) + 1}", chains=e["chains"], copies=n, kind=e["kind"],
                          copies_set=bool(e.get("copies") or copies),
                          sequence=e["sequence"], uniprot=e["uniprot"], organism=e["organism"],
                          note=f"FASTA: {e['header'][:120]}" if e["header"] else "FASTA"))
    return [_component(c) for c in comps]


def add_fasta(project, text: str, replace: bool = False, copies: int = 0, apply: bool = True, base=None) -> dict:
    """A FASTA file's entries as the sample's components: each entry a component (its sequence, the copies and chains
    its header gives - else `copies`), a component with the same sequence updated (name, copies, chains, UniProt where
    the FASTA says), the rest kept unless replace. apply: saved (else returned for the dashboard to show).
    {sample, added, updated, derived}."""
    s = normalize(base) if base is not None else read(project)
    new = components_from_fasta(text, copies)
    if not new:
        raise ValueError("no sequence in the FASTA text (entries: '>name' lines, then one-letter codes)")
    said = {clean_sequence(e["sequence"]) for e in parse_fasta(text) if e.get("copies")}    # (copies the headers give)
    added, updated = [], []
    comps = [] if replace else list(s["components"])
    for c in new:
        same = next((x for x in comps if x.get("sequence") and x["sequence"] == c["sequence"]), None)
        if same is None:
            comps.append(c)
            added.append(c["name"])
            continue
        for k in ("name", "chains", "uniprot", "organism"):
            if c.get(k) and (k != "name" or not c["name"].startswith("entity ")):
                same[k] = c[k]
        if copies or c["sequence"] in said:            # (a header without copies kept a PDB's 4 copies, not 1)
            same["copies"] = c["copies"]
            same.pop("copies_set", None)
        updated.append(same["name"])
    s["components"] = comps
    s = normalize(s)
    if apply:
        s = save(project, s)
    return dict(sample=s, added=added, updated=updated, derived=derived(s))


def fetch(project, pdb=(), uniprot=(), emdb=(), alphafold=(), apply: bool = False, get=None, base=None) -> dict:
    """Read public records (only when the user asks: a network call) and merge them into the sample: {sample, filled,
    errors, info}. apply: save it (else the dashboard shows it to be saved). base: the record to merge into (the form's
    unsaved values; default the saved one)."""
    s = normalize(base) if base is not None else read(project)
    get = get or get_json
    cache, errors, info = _cache_dir(project), [], {}
    jobs = [(fetch_pdb, x) for x in _ids(pdb, "pdb")] + [(fetch_emdb, x) for x in _ids(emdb, "emdb")] + \
        [(fetch_uniprot, x) for x in _ids(uniprot, "uniprot")] + \
        [(fetch_alphafold, x) for x in _ids(alphafold, "uniprot")]
    if not jobs:
        raise ValueError("give a PDB, EMDB, UniProt or AlphaFold id to fetch")
    filled = []
    for fn, x in jobs:
        try:
            add = fn(x, get=get, cache=cache)
        except Exception as e:                           # noqa: BLE001 - offline, unknown id: say which
            errors.append(f"{x}: {e}")
            continue
        s, f = merge(s, add)
        filled += f
        info.update(add.get("ref_info") or {})
    if apply and filled:
        s = save(project, s)
    return dict(sample=s, filled=filled, errors=errors, info=info, derived=derived(s))


# ------------------------------------------------------------------------------------------------- sizes
def _extents(xyz) -> dict:
    """Longest distance between two points (subsampled to <= 3000) and the extents along the principal axes."""
    import numpy as np
    p = np.asarray(xyz, np.float64)
    if len(p) < 2:
        raise ValueError("too few points to measure")
    if len(p) > 3000:
        p = p[np.random.default_rng(0).choice(len(p), 3000, replace=False)]
    best = 0.0
    for i in range(0, len(p), 500):
        d = ((p[i:i + 500, None, :] - p[None, :, :]) ** 2).sum(-1)
        best = max(best, float(d.max()))
    c = p - p.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    pr = c @ vt.T
    ext = sorted((pr.max(0) - pr.min(0)).tolist(), reverse=True)
    return dict(longest_a=round(math.sqrt(best), 1), extents_a=[round(x, 1) for x in ext],
                diameter_a=round(ext[1] if len(ext) > 1 else ext[0], 1))


def measure_model(path: str) -> dict:
    """Size of an atomic model: longest distance between atoms, extents along its principal axes, diameter_a = the
    middle extent (the width most views show)."""
    from .modelval import read_model
    m = read_model(path)
    ca = m.name == "CA"
    xyz = m.xyz[ca] if ca.sum() >= 20 else m.xyz
    out = _extents(xyz)
    out.update(source=f"model {os.path.basename(path)}", atoms=len(m))
    return out


def map_level(lp, volume_a3: float, vox: float) -> float:
    """The level of a (low-passed) map above which `volume_a3` lies."""
    import numpy as np
    v = np.asarray(lp, np.float32).ravel()
    k = int(round(volume_a3 / vox ** 3))
    if k <= 0 or k >= v.size:
        raise ValueError(f"an expected volume of {volume_a3 / 1e6:.3g} M Å³ does not fit this box "
                         f"({v.size * vox ** 3 / 1e6:.3g} M Å³)")
    return float(np.partition(v, v.size - k)[v.size - k])


def _lowpassed(project, ref, cls: int = 0, lowpass_a: float = 0.0):
    """(low-passed map on MaskCreate's working grid, voxel size, lowpass used, map info) of a map job."""
    import torch
    from .masking import _grid, _lowpass, _resize
    from .voltools import job_maps
    jm = job_maps(project, ref, cls, halves=False)
    v = torch.as_tensor(jm["map"], dtype=torch.float32)
    res = jm.get("resolution_a")
    lp_a = lowpass_a or (min(15.0, max(8.0, 1.5 * res)) if res else 12.0)
    nb, vox = _grid(v.shape[0], jm["apix"], lp_a)
    lp = _lowpass(_resize(v, nb), vox, lp_a)
    return lp.numpy(), vox, lp_a, jm


def volume_level(project, ref, volume_a3: float, cls: int = 0, lowpass_a: float = 0.0) -> dict:
    """MaskCreate's threshold that encloses an expected volume: the level of the map low-passed as MaskCreate does
    (same working grid) above which that volume lies. A hint: the mask then grows by extend_a and soft_a."""
    lp, vox, lp_a, jm = _lowpassed(project, ref, cls, lowpass_a)
    lev = map_level(lp, volume_a3, vox)
    return dict(threshold=float(f"{lev:.6g}"), lowpass_a=round(lp_a, 2), volume_a3=round(volume_a3),
                map=jm["name"], apix=jm["apix"])


def measure_map(project, ref, mass_da: float = 0.0, cls: int = 0, volume_a3: float = 0.0) -> dict:
    """Size of a map's particle: thresholded (at the level enclosing the sample's expected volume when its mass is
    known, else 6 noise sd above the solvent as MaskCreate's automatic one), its largest connected piece measured as
    a model would be (measure_model). volume_a3: that expected volume (derived(): each component by its own partial
    specific volume, nucleic acid 0.91 Å³/Da); else mass_da x the protein's 1.21 Å³/Da."""
    import numpy as np
    from scipy import ndimage
    from .masking import solvent_stats
    lp, vox, lp_a, jm = _lowpassed(project, ref, cls)
    vol = float(volume_a3 or 0) or (volume_of(mass_da) if mass_da else 0.0)
    if vol:
        lev = map_level(lp, vol, vox)
        how = f"level enclosing {vol / 1e6:.3g} M Å³" + (f" ({kda(mass_da)})" if mass_da else "")
    else:
        import torch
        mu, sd = solvent_stats(torch.as_tensor(lp), vox, None)
        lev = float(mu + 6 * sd)
        how = "6 noise sd above the solvent"
    lab, n = ndimage.label(lp > lev)
    if not n:
        raise ValueError(f"{jm['name']}: nothing above the level")
    big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
    z, y, x = np.nonzero(lab == big)
    out = _extents(np.stack([x, y, z], 1) * vox)
    out.update(source=f"map {jm['name']}", how=f"low-passed to {lp_a:g} Å, {how}")
    return out


# ------------------------------------------------------------------------------------------------- sequence check
def model_sequences(m) -> dict:
    """{chain: (one-letter sequence, [residue numbers])} of a model's polymer residues in file order (protein and
    nucleic acid; other residues - ligands, water - left out)."""
    seqs: dict = {}
    seen = set()
    for ch, num, nm in zip(m.chain.astype(str), m.resseq.astype(str), m.resname.astype(str)):
        k = (ch, num)
        if k in seen:
            continue
        nm = nm.strip().upper()
        c = RESIDUE_1.get(nm) or NUCLEOTIDE_1.get(nm)
        if c is None:
            continue
        seen.add(k)
        s, nums = seqs.setdefault(str(ch), ([], []))
        s.append(c)
        nums.append(num)
    return {c: ("".join(s), nums) for c, (s, nums) in seqs.items() if len(s) >= 3}


def _kmers(s: str, k: int = 3) -> set:
    return {s[i:i + k] for i in range(max(0, len(s) - k + 1))}


def _ranges(nums: list) -> str:
    """'12-30, 55' from sorted 1-based positions."""
    out, start, prev = [], None, None
    for n in nums:
        if start is None:
            start = prev = n
        elif n == prev + 1:
            prev = n
        else:
            out.append(f"{start}-{prev}" if prev > start else f"{start}")
            start = prev = n
    if start is not None:
        out.append(f"{start}-{prev}" if prev > start else f"{start}")
    return ", ".join(out)


def compare_chain(model_seq: str, nums: list, ref: str) -> dict:
    """One chain against one reference sequence: identity over the aligned residues, substitutions (model numbering),
    model residues the reference lacks (extra), reference residues not modelled (missing, as reference positions)."""
    sm = difflib.SequenceMatcher(None, model_seq, ref, autojunk=False)
    same = subs = extra = 0
    missing, sub_list, extra_list = [], [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            same += i2 - i1
        elif op == "replace":
            k = min(i2 - i1, j2 - j1)
            subs += k
            sub_list += [f"{ref[j1 + t]}{nums[i1 + t]}{model_seq[i1 + t]}" for t in range(k)]   # sample, number, model
            if i2 - i1 > k:
                extra += i2 - i1 - k
                extra_list += nums[i1 + k:i2]
            if j2 - j1 > k:
                missing += list(range(j1 + k + 1, j2 + 1))
        elif op == "delete":
            extra += i2 - i1
            extra_list += nums[i1:i2]
        elif op == "insert":
            missing += list(range(j1 + 1, j2 + 1))
    aligned = same + subs
    return dict(identity=round(same / aligned, 4) if aligned else 0.0, aligned=aligned, model_residues=len(model_seq),
                reference_length=len(ref), coverage=round(aligned / len(ref), 4) if ref else 0.0,
                substitutions=subs, mutations=sub_list[:30], extra=extra, extra_residues=extra_list[:30],
                missing=len(missing), missing_ranges=_ranges(missing))


def sequence_check(m, s: dict, components: str = "") -> dict | None:
    """Each chain of a model against the sample's sequences: the component it matches best (by shared 3-mers, then
    aligned), identity, substitutions, extra / missing residues. components: names (comma-separated) to check
    against; empty: all with a sequence. None when the sample has no sequence."""
    comps = [c for c in s.get("components") or [] if c.get("sequence")]
    if components:
        comps = [c for c in components_of(s, components) if c.get("sequence")]
    if not comps:
        return None
    km = [(c, _kmers(c["sequence"])) for c in comps]
    rows = []
    for ch, (seq, nums) in model_sequences(m).items():
        ks = _kmers(seq)
        cand = sorted(km, key=lambda x: -len(ks & x[1]))[:3]
        best = None
        for c, kc in cand:
            if not ks & kc:
                continue
            r = compare_chain(seq, nums, c["sequence"])
            if best is None or r["identity"] * r["aligned"] > best[1]["identity"] * best[1]["aligned"]:
                best = (c, r)
        if best is None or best[1]["identity"] * best[1]["aligned"] < max(8, 0.5 * len(seq)):   # identical residues: half the chain
            rows.append(dict(chain=ch, component="", model_residues=len(seq), identity=None,
                             note="matches none of the sample's sequences"))
            continue
        c, r = best
        expected = chain_list(c["chains"])
        rows.append(dict(chain=ch, component=c["name"], **r,
                         chain_named=(not expected) or ch.split("-")[0] in expected))
    matched = [r for r in rows if r.get("identity") is not None]
    warnings = []
    for r in rows:
        if r.get("identity") is None:
            warnings.append(f"chain {r['chain']} matches none of the sample's sequences")
        elif r["identity"] < 0.95:
            warnings.append(f"chain {r['chain']}: {100 * r['identity']:.1f} % identical to {r['component']} "
                            f"({r['substitutions']} substitutions): another construct or species?")
    ids = [r["identity"] for r in matched]
    return dict(chains=rows, matched=len(matched), total=len(rows),
                identity_mean=round(sum(ids) / len(ids), 4) if ids else None,
                components=[c["name"] for c in comps], warnings=warnings)


def check_model_file(project, path: str, components: str = "") -> dict | None:
    """sequence_check of a model file against the project's sample (None without sequences)."""
    s = read(project)
    if not any(c.get("sequence") for c in s["components"]):
        return None
    from .modelval import read_model
    return sequence_check(read_model(path), s, components)


# ------------------------------------------------------------------------------------------------- masks
def volume_note(project, mask_a3: float) -> dict | None:
    """{expected_a3, mask_a3, share, note}: a mask's volume against the sample's expected volume (a hint for
    MaskCreate / Sharpen; None without a mass)."""
    try:
        d = derived(read(project))
    except Exception:                                   # noqa: BLE001 - a broken record never fails a job
        return None
    if not d["volume_a3"] or not mask_a3:
        return None
    share = float(mask_a3) / d["volume_a3"]
    return dict(expected_a3=d["volume_a3"], mask_a3=round(float(mask_a3)), share=round(share, 3),
                note=f"the mask encloses {100 * share:.0f} % of the sample's expected volume "
                     f"({d['volume_a3'] / 1e6:.3g} M Å³ from {kda(d['mass_da'])})")


# ------------------------------------------------------------------------------------------------- the report
def markdown(s: dict) -> list:
    """methods.md's Sample section (lines; [] for an empty record)."""
    if is_empty(s):
        return []
    d = derived(s)
    lines = ["## Sample", ""]
    head = s.get("name") or "The sample"
    bits = [x for x in (s.get("description"), f"from {s['organism']}" if s.get("organism") else "",
                        f"expressed in {s['expression_system']}" if s.get("expression_system") else "",
                        dict(PARTICLE_TYPES).get(s.get("particle_type"), "") if s.get("particle_type") else "",
                        f"in {s['membrane_mimetic']}" if s.get("membrane_mimetic") else "") if x]
    lines.append(f"**{head}**" + (f": {'; '.join(bits)}." if bits else "."))
    lines.append("")
    if s["components"]:
        lines += ["| component | chains | copies | residues | mass (kDa, one copy) | UniProt |", "|---|---|---|---|---|---|"]
        for c in s["components"]:
            lines.append(f"| {c['name']} | {c['chains']} | {c['copies']} | {len(c['sequence']) or ''} | "
                         f"{c['mass_da'] / 1e3:.1f} | {c['uniprot']} |" if c["mass_da"] else
                         f"| {c['name']} | {c['chains']} | {c['copies']} | {len(c['sequence']) or ''} |  | {c['uniprot']} |")
        lines.append("")
    if s["ligands"]:
        lines.append("Ligands: " + ", ".join(f"{g['name']}{' (' + g['ccd'] + ')' if g['ccd'] else ''}"
                                             f"{' x ' + str(g['copies']) if g['copies'] > 1 else ''}" for g in s["ligands"]) + ".")
        lines.append("")
    facts = []
    if d["mass_da"]:
        facts.append(f"total mass {kda(d['mass_da'])} (from the sequences{' and ligands' if d['ligand_mass_da'] else ''}"
                     f"{'; without ' + ', '.join(d['mass_missing']) if d['mass_missing'] else ''})")
    if s.get("symmetry"):
        facts.append(f"symmetry {s['symmetry']} (as stated)")
    if s.get("helical_rise_a"):
        facts.append(helix_text(s))
    if s.get("longest_a") or s.get("diameter_a"):
        facts.append("size " + " / ".join(x for x in (f"{s['diameter_a']:g} Å diameter" if s.get("diameter_a") else "",
                                                      f"{s['longest_a']:g} Å longest" if s.get("longest_a") else "") if x))
    if facts:
        t = "; ".join(facts)
        lines += [t[:1].upper() + t[1:] + ".", ""]
    refs = [f"{k.upper() if k != 'alphafold' else 'AlphaFold DB'}: {', '.join(s[k])}" for k in REF_KINDS if s.get(k)]
    if refs:
        lines += ["References: " + "; ".join(refs) + ".", ""]
    return lines


# ------------------------------------------------------------------------------------------------- Python API
class Component:
    """One component of the sample (cel.open(p).sample.component("Fab")): name, chains (list), copies, kind, sequence,
    uniprot, organism, mass_da (one copy), total_mass_da, volume_a3 (all copies), longest_a, diameter_a (its own
    longest dimension, else the diameter of a sphere of its mass)."""

    def __init__(self, c: dict):
        self._c = c
        m = float(c.get("mass_da") or 0)
        self.mass_da = m
        self.total_mass_da = m * c["copies"]
        self.volume_a3 = volume_of(m, c.get("kind", "protein")) * c["copies"]
        self.diameter_a = c.get("longest_a") or round(sphere_diameter(self.volume_a3), 1)

    def __getattr__(self, k):
        if k.startswith("_"):
            raise AttributeError(k)
        if k == "chains":
            return chain_list(self._c["chains"])
        try:
            return self._c[k]
        except KeyError:
            raise AttributeError(k) from None

    def to_dict(self) -> dict:
        return dict(self._c)

    def __repr__(self):
        return (f"<Component {self._c['name'] or '?'}: chains {self._c['chains'] or '-'} x{self._c['copies']}, "
                f"{len(self._c['sequence'])} residues, {kda(self.mass_da)}>")


class Sample:
    """The project's sample as read now (cel.open(p).sample): fields as attributes (name, organism, symmetry,
    helical_rise_a, longest_a, diameter_a, pdb, emdb, uniprot, alphafold, doi, ...), components (Component),
    component(name | chain | UniProt id | number), mass_da, volume_a3, ids(kind), choices(kind) (what the dashboard's
    "from sample" picker offers), solvent_fraction(box_a, component=None). Change it with project.set_sample(...)."""

    def __init__(self, d: dict):
        self._s = normalize(d)
        self._d = derived(self._s)

    def __getattr__(self, k):
        if k.startswith("_"):
            raise AttributeError(k)
        try:
            return self._s[k]
        except KeyError:
            raise AttributeError(f"the sample has no field {k!r} (fields: {', '.join(self._s)})") from None

    @property
    def components(self) -> list:
        return [Component(c) for c in self._s["components"]]

    def component(self, which) -> "Component | Sample":
        """A component by name (or a unique start of it), chain id, UniProt id or 1-based number; '', 'all' or
        'whole': the whole sample (self)."""
        c = component_of(self._s, which)
        return self if c is None else Component(c)

    @property
    def mass_da(self) -> float:
        return self._d["mass_da"]

    @property
    def volume_a3(self) -> float:
        return self._d["volume_a3"]

    @property
    def sequences(self) -> dict:
        """{component name: sequence} of the components with one."""
        return {c["name"]: c["sequence"] for c in self._s["components"] if c["sequence"]}

    def ids(self, kind: str) -> list:
        """The ids of one kind: pdb, emdb, uniprot, alphafold or doi."""
        if kind not in REF_KINDS:
            raise ValueError(f"kind: one of {', '.join(REF_KINDS)}")
        return list(self._s[kind])

    def choices(self, kind: str | None = None):
        """What the dashboard's "from sample" picker offers (size, volume, symmetry, helix, pdb, emdb, alphafold,
        uniprot, chains, components): all kinds, or one."""
        c = choices(self._s)
        return c if kind is None else c[kind]

    def solvent_fraction(self, box_a: float, component=None) -> float:
        """Share of a cubic box of side box_a (A) that is solvent around the sample (or one component's copies)."""
        v = self.volume_a3 if component in (None, "", "all") else self.component(component).volume_a3
        return solvent_fraction(v, box_a)

    def to_dict(self) -> dict:
        return copy.deepcopy(self._s)

    def __repr__(self):
        return f"<Sample {summary_line(self._s) or '(not described: project.set_sample(...))'}>"
