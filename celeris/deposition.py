# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Deposition files for EMDB (wwPDB OneDep) and EMPIAR, filled from the project: what Celeris knows about the final
maps is written in the archives' own formats, so a depositor types only what the project cannot hold (authors, sample
preparation, grid, vitrification, microscope settings Celeris never saw).

`write(project, finals)` writes <project>/report/deposition/:

    emdb_metadata.cif           one PDBx/mmCIF data block of em_* categories per final map (several final maps:
                                emdb_metadata_<NNN>.cif each - one OneDep deposition per map). Values the project does
                                not hold are '?' and listed in README.md. Values edited by hand in an earlier copy of the
                                file (a '?' replaced) are kept when it is written again (single-row categories).
    model_<NNN>_metadata.cif    a final model's coordinates (its own mmCIF) with the same em_* categories added to its
                                data block, for an entry with a model (OneDep upload type co-cif)
    fsc_<NNN>.xml               the map's corrected masked FSC (gold-standard half maps) in EMDB's FSC XML (fsc-xml)
    entry_image_<NNN>.png       500 x 500 picture of the map from an existing snapshot (img-emdb), when there is one
    empiar_deposition.json      EMPIAR's deposition JSON (empiar-depositor's schema) with the image sets the project
                                holds: movies, motion-corrected micrographs, the final refinement's particle stacks
                                (and the RELION / cryoSPARC files of an ExportParticles job when there is one); people,
                                title and citation as placeholders "TODO ..." (user values kept on a rewrite); not
                                written when the project holds none of these (imported maps only: the schema needs one)
    files.csv                   which file goes to which OneDep / EMPIAR slot: absolute path, size, md5
    README.md                   the same as a checklist: what was filled (with the job it came from), what is left

`summary(project, finals)` is the Report page's "Deposition" section (no file written, no checksum).

Formats, as established from the archives' own documents (checked as described below):
  - PDBx/mmCIF dictionary v5.419 (2026-11-16; v5.418 differed only by one _em_software.name enumeration value), https://mmcif.wwpdb.org/dictionaries/ascii/mmcif_pdbx_v50.dic : the item names,
    their enumerations (_item_enumeration / _pdbx_item_enumeration) and what is mandatory (_item.mandatory_code: a
    category key; _pdbx_item.mandatory_code: required for a OneDep deposition). Deprecated items
    (_pdbx_item_context WWPDB_DEPRECATED, e.g. _em_imaging.electron_dose, _em_single_particle_entity.symmetry_type,
    _em_3d_reconstruction.software) are not written. tests/data/pdbx_em_items.json holds the subset this module uses
    (scripts/pdbx_em_subset.py rebuilds it from the dictionary).
  - A metadata-only mmCIF for a map-only EMDB entry: pdb_extract's "map-only-metadata file (3DEM only) contains only the
    EM map-related metadata subset and is intended for direct upload to OneDep for map-only depositions ... some OneDep
    pages will be automatically filled with the metadata it contains" (https://pdb-extract.wwpdb.org/help). Whether
    OneDep's upload reads a file written by another program in the same way was not tested (it needs a deposition
    account); pdb_extract (https://pdb-extract.wwpdb.org) also merges such a file with model coordinates.
  - OneDep upload file types (onedep-deposition 0.2, https://pypi.org/project/onedep-deposition): vo-map (primary
    map), half-map, mask-map, add-map, fsc-xml, img-emdb, co-cif; EMDB's general deposition guide
    (https://www.ebi.ac.uk/emdb/pages/documentation/deposition/general): primary map and both half maps (unmodified
    from the refinement) mandatory for single particle, helical and subtomogram averaging, with an image of the map
    (500 x 500 px); the FSC curve (XML) and additional maps encouraged.
  - EMDB FSC XML: the current schema, FSC-schema/current/emdb_fsc.xsd (version 1.2, https://ftp.ebi.ac.uk/pub/
    databases/emdb/doc/XML-schemas/FSC-schema/current/): <fsc title=".." xaxis="Resolution (A-1)" yaxis="Correlation
    Coefficient"> with <coordinate><x>..</x><y>..</y></coordinate>, no namespace, x = spatial frequency in 1/A (a float
    >= 0), y a float in [-1, 1] (v1.0, emd_v1_0_fsc.xsd, had a namespace and y >= 0: the files EMDB distributes,
    EMD-7770 and EMD-55006 fsc/*.xml, validate against v1.2 only). Shells without data are left out (never 'nan').
  - EMPIAR: empiar_deposition.schema.json of github.com/emdb-empiar/empiar-depositor (Apache-2.0, commit 8f46851;
    a copy in tests/data/): required title, release_date (RE / EP / HP / HO), experiment_type (3 = raw data of an EMDB
    structure), authors, corresponding_author, principal_investigator, imagesets (name, directory, category T1-T14,
    header_format / data_format T1-T14, num_images_or_tilt_series, frames_per_image, voxel_type T1-T9; optional pixel
    and image sizes, micrographs_file_pattern, picked_particles_file_pattern), citation; cross_references
    [{"name": "EMD-NNNN"}] tie it to the EMDB entry (known only after the EMDB deposition). Unchanged at
    empiar-depositor 1.6b30 (PyPI, the latest release) and the repository's head at the check.
  - The model co-cif: the model's mmCIF as modelval.write_cif writes it (_entry, _atom_site with label ids defined by
    _entity, _entity_poly(_seq), _struct_asym, _pdbx_poly / nonpoly_scheme, _chem_comp, _atom_type: the
    dictionary's parent / child keys) with the em_* categories added, their entry_id the model's _entry.id.

Checked (scripts/deposition_check.py; record records/data/deposition-check.json): the
mmCIF files with gemmi 0.7.5's DDL2 validation against v5.419 (types, enumerations, mandatory items, parent / child
keys, unique keys; the only messages left are those a wwPDB entry file gives too: a non-polymer's label_seq_id '.' read
as a missing parent); the FSC XML against emdb_fsc.xsd 1.2 (lxml / xmllint); the EMPIAR JSON against the schema
(jsonschema Draft 7: only the TODO placeholders fail); the maps' MRC2014 headers (mrcfile.validate) and EMDB's rule
that half maps share voxel size, dimensions, origin, start and grid with the primary map. Public case EMD-7770 + 6CVM
refined by RefineModel, co-cif and map sent to the wwPDB OneDep validation web service (onedep_api 0.19, anonymous):
_exptl.method is what makes it a cryo-EM report (without it: X-ray); its model-vs-map part needs an _em_map contour
level and an EMDB code, both made by OneDep at deposition (the PDB's own 6CVM file: the same report sections). Not
checked: a real OneDep deposition or EMPIAR upload (accounts / tokens), EMDB's map validation (after deposition only).

    from celeris.deposition import write, summary
    r = write(Project(root))        # {"dir": ..., "files": [...], "todo": [...], ...}
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import os
import re

from . import pathmap
from .project import Job, Project

OUT = "deposition"                      # <project>/report/deposition
TODO = "TODO"                           # the mark of a placeholder in the EMPIAR JSON
UNSET = None                            # a value the project does not hold: '?' in the mmCIF


# ------------------------------------------------------------------------------------------------- vocabulary
# PDBx/mmCIF v5.419 enumeration values for what Celeris can know (checked against the dictionary by the test)
DETECTORS = {"k2": "GATAN K2 (4k x 4k)", "k3": "GATAN K3 (6k x 4k)", "de20": "DIRECT ELECTRON DE-20 (5k x 3k)"}
DETECTOR_ALIASES = (            # user text (sample record) -> enumeration value; first match wins, most specific first
    ("falcon 4i", "TFS FALCON 4i (4k x 4k)"), ("falcon4i", "TFS FALCON 4i (4k x 4k)"),
    ("falcon c", "TFS FALCON C (2k x 2k)"), ("falcon iv", "FEI FALCON IV (4k x 4k)"),
    ("falcon 4", "FEI FALCON IV (4k x 4k)"), ("falcon4", "FEI FALCON IV (4k x 4k)"),
    ("falcon iii", "FEI FALCON III (4k x 4k)"), ("falcon 3", "FEI FALCON III (4k x 4k)"),
    ("falcon ii", "FEI FALCON II (4k x 4k)"), ("falcon 2", "FEI FALCON II (4k x 4k)"),
    ("k3 biocontinuum", "GATAN K3 BIOCONTINUUM (6k x 4k)"), ("k3 bioquantum", "GATAN K3 BIOQUANTUM (6k x 4k)"),
    ("k3", "GATAN K3 (6k x 4k)"), ("k2 summit", "GATAN K2 SUMMIT (4k x 4k)"), ("k2 quantum", "GATAN K2 QUANTUM (4k x 4k)"),
    ("k2", "GATAN K2 (4k x 4k)"), ("de-64", "DIRECT ELECTRON DE-64 (8k x 8k)"), ("de64", "DIRECT ELECTRON DE-64 (8k x 8k)"),
    ("de-20", "DIRECT ELECTRON DE-20 (5k x 3k)"), ("de20", "DIRECT ELECTRON DE-20 (5k x 3k)"),
    ("apollo", "DIRECT ELECTRON APOLLO (4k x 4k)"), ("ceta", "FEI CETA (4k x 4k)"),
    ("alpine", "GATAN ALPINE (2.3k x 3.2k)"), ("rio16", "GATAN RIO16 (4k x 4k)"), ("oneview", "GATAN ONEVIEW (4k x 4k)"))
MICROSCOPE_ALIASES = (
    ("krios", "TFS KRIOS"), ("glacios", "TFS GLACIOS"), ("arctica", "FEI TALOS ARCTICA"), ("tundra", "TFS TUNDRA"),
    ("talos l120c", "TFS TALOS L120C"), ("l120c", "TFS TALOS L120C"), ("talos f200c", "TFS TALOS F200C"),
    ("f200c", "TFS TALOS F200C"), ("polara", "FEI POLARA 300"), ("cryo arm 300", "JEOL CRYO ARM 300"),
    ("cryoarm 300", "JEOL CRYO ARM 300"), ("cryo arm 200", "JEOL CRYO ARM 200"), ("cryoarm 200", "JEOL CRYO ARM 200"),
    ("spirit", "FEI TECNAI SPIRIT"), ("tecnai f20", "FEI TECNAI F20"), ("tecnai f30", "FEI TECNAI F30"),
    ("tecnai 12", "FEI TECNAI 12"), ("titan themis", "TFS TITAN THEMIS"), ("jem-1400", "JEOL 1400"), ("jeol 1400", "JEOL 1400"))
# job types -> _em_software.category (an em_software row per category, its jobs in details)
SOFTWARE_CATEGORY = dict(
    MotionCtf=("CTF CORRECTION",), CtfRefine=("CTF CORRECTION",), Pick=("PARTICLE SELECTION",),
    DeepPick=("PARTICLE SELECTION",), TemplateMatch=("PARTICLE SELECTION",), ManualPick=("PARTICLE SELECTION",),
    ReviewPicks=("PARTICLE SELECTION",), FilamentPick=("PARTICLE SELECTION",), FilamentNet=("PARTICLE SELECTION",),
    Class2D=("CLASSIFICATION",), Class3D=("CLASSIFICATION",), HeteroRefine=("CLASSIFICATION",),
    InitialModel=("INITIAL EULER ASSIGNMENT", "RECONSTRUCTION"), Refine3D=("FINAL EULER ASSIGNMENT", "RECONSTRUCTION"),
    LocalRefine=("FINAL EULER ASSIGNMENT", "RECONSTRUCTION"), Reconstruct=("RECONSTRUCTION",),
    MultiBody=("FINAL EULER ASSIGNMENT", "RECONSTRUCTION"), MaskCreate=("MASKING",), Sharpen=("OTHER",),
    DensityModify=("OTHER",), HelicalSearch=("SYMMETRY DETERMINATION",),
    HelicalSymmetry=("SYMMETRY DETERMINATION",), Polish=("OTHER",),
    FitModel=("MODEL FITTING",), RefineModel=("MODEL REFINEMENT",), TomoAlign=("SERIES ALIGNMENT",),
    TomoRefine3D=("FINAL EULER ASSIGNMENT", "RECONSTRUCTION"), TomoReconstructParticle=("RECONSTRUCTION",))
MAP_JOBS = ("Sharpen", "DensityModify", "Refine3D", "LocalRefine", "HeteroRefine", "Reconstruct", "Class3D",
            "InitialModel", "MultiBody", "VolumeTools", "ImportMap", "TomoRefine3D", "TomoReconstructParticle", "Sieve",
            "ModeMaps", "HelicalSearch", "HelicalSymmetry")
MODEL_TYPES = ("RefineModel", "ModelValidate", "FitModel")

# what to type where the project holds nothing (README.md / the Report page)
HINTS = {
    "_audit_author.name": "authors, 'Surname, F.M.' each (a loop: one row per author)",
    "_struct.title": "the entry's title",
    "_em_entity_assembly.name": "the sample's name (Project > Sample fills it)",
    "_em_entity_assembly.source": "NATURAL, RECOMBINANT, SYNTHETIC or MULTIPLE SOURCES",
    "_em_entity_assembly.type": "COMPLEX, VIRUS, RIBOSOME, CELL, TISSUE or ORGANELLE OR CELLULAR COMPONENT",
    "_em_entity_assembly_naturalsource.ncbi_tax_id": "NCBI taxonomy id of the organism",
    "_em_entity_assembly_recombinant.ncbi_tax_id": "NCBI taxonomy id of the expression host",
    "_em_specimen.concentration": "sample concentration (mg/ml)",
    "_em_buffer.pH": "buffer pH (OneDep also asks for its components)",
    "_em_vitrification.cryogen_name": "ETHANE, ETHANE-PROPANE, PROPANE, NITROGEN, HELIUM, ...",
    "_em_vitrification.instrument": "e.g. FEI VITROBOT MARK IV, LEICA EM GP2",
    "_em_vitrification.humidity": "relative humidity (%)",
    "_em_vitrification.chamber_temperature": "chamber temperature (K)",
    "_em_staining.material": "the stain, e.g. uranyl acetate",
    "_em_sample_support.grid_type": "e.g. Quantifoil R1.2/1.3, C-flat-1.2/1.3",
    "_em_sample_support.grid_material": "COPPER, GOLD, ...",
    "_em_sample_support.grid_mesh_size": "mesh (e.g. 300)",
    "_em_imaging.microscope_model": "OneDep's list, e.g. TFS KRIOS, TFS GLACIOS, FEI TALOS ARCTICA",
    "_em_imaging.illumination_mode": "FLOOD BEAM for single-particle and tomography data",
    "_em_imaging.mode": "BRIGHT FIELD for phase-contrast cryo-EM",
    "_em_imaging.electron_source": "FIELD EMISSION GUN on most current microscopes",
    "_em_imaging.nominal_defocus_min": "the defocus range set at the microscope (nm; the fitted one is in calibrated_*)",
    "_em_imaging.nominal_defocus_max": "the defocus range set at the microscope (nm)",
    "_em_imaging.nominal_magnification": "nominal magnification",
    "_em_imaging.nominal_cs": "spherical aberration (mm)",
    "_em_imaging.accelerating_voltage": "kV",
    "_em_imaging.specimen_holder_model": "e.g. FEI TITAN KRIOS AUTOGRID HOLDER",
    "_em_imaging.cryogen": "NITROGEN or HELIUM",
    "_em_image_recording.film_or_detector_model": "OneDep's list, e.g. GATAN K3 (6k x 4k), FEI FALCON IV (4k x 4k)",
    "_em_image_recording.detector_mode": "COUNTING, SUPER-RESOLUTION, INTEGRATING",
    "_em_image_recording.avg_electron_dose_per_image": "total exposure per movie (e/A^2)",
    "_em_image_recording.average_exposure_time": "exposure time (s)",
    "_em_software.name": "the acquisition program (EPU, SerialEM, Leginon, ...)",
    "_em_software.version": "its version",
    "_em_3d_reconstruction.refinement_type": "HALF-MAPS REFINED INDEPENDENTLY when the half sets were never joined",
    "_em_3d_reconstruction.resolution": "map resolution (A)",
    "_em_3d_reconstruction.num_particles": "particles in the final map",
    "_em_start_model.type": "NONE, OTHER (ab initio), EMDB MAP, PDB ENTRY, INSILICO MODEL, ...",
    "_em_single_particle_entity.point_symmetry": "the symmetry imposed (C1, Cn, Dn, T, O, I)",
}


# ------------------------------------------------------------------------------------------------- mmCIF
_RESERVED = re.compile(r"^(data_|loop_|save_|global_|stop_)", re.I)


def cif_value(v) -> str:
    """One mmCIF value: '?' for unknown, numbers plain, strings quoted when they must be (spaces, leading special
    characters, reserved words), a text field (;...;) when they hold a newline or both quote kinds."""
    if v is None or v == "":
        return "?"
    if isinstance(v, bool):
        return "YES" if v else "NO"
    if isinstance(v, float):
        return f"{v:.6g}" if abs(v) < 1e6 else f"{v:.1f}"
    if isinstance(v, int):
        return str(v)
    s = str(v)
    if s in ("?", "."):
        return s
    if "\n" in s or ("'" in s and '"' in s):
        return "\n;" + s.rstrip("\n") + "\n;\n"
    if re.search(r"\s", s) or s[0] in "_#$'\"[];" or _RESERVED.match(s):
        return f"'{s}'" if "'" not in s else f'"{s}"'
    return s


class Block:
    """An mmCIF data block being filled: categories in order, rows of {item: value}; every value None is '?' and a
    to-do (with HINTS' text); every value set from the project is remembered with the job it came from."""

    def __init__(self, name: str):
        self.name = re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:60] or "celeris"
        self.cats: dict[str, list[dict]] = {}
        self.src: dict[str, str] = {}                    # "_cat.item" (first row) -> where the value came from

    def row(self, cat: str, src: dict | None = None, **items) -> dict:
        r = {k: v for k, v in items.items()}
        self.cats.setdefault(cat, []).append(r)
        for k, s in (src or {}).items():
            if s and r.get(k) is not None:
                self.src.setdefault(f"_{cat}.{k}", s)
        return r

    def text(self, header: str = "") -> str:
        out = [f"data_{self.name}", *(f"# {x}" if x else "#" for x in header.splitlines()), "#"]
        for cat, rows in self.cats.items():
            keys = list(dict.fromkeys(k for r in rows for k in r))
            if len(rows) == 1:
                w = max(len(f"_{cat}.{k}") for k in keys) + 1
                for k in keys:
                    v = cif_value(rows[0].get(k))
                    out.append(f"_{cat}.{k}".ljust(w) + (v if v.startswith("\n") else " " + v))
            else:
                out.append("loop_")
                out += [f"_{cat}.{k}" for k in keys]
                for r in rows:
                    vals = [cif_value(r.get(k)) for k in keys]
                    if any(v.startswith("\n") for v in vals):
                        out.append("".join(v if v.startswith("\n") else " " + v for v in vals).lstrip())
                    else:
                        out.append(" ".join(vals))
            out.append("#")
        return "\n".join(out).replace("\n\n;", "\n;") + "\n"

    def items(self) -> list[str]:
        return [f"_{c}.{k}" for c, rows in self.cats.items() for k in dict.fromkeys(k for r in rows for k in r)]

    def unset(self) -> list[str]:
        return [f"_{c}.{k}" for c, rows in self.cats.items() for k in dict.fromkeys(k for r in rows for k in r)
                if any(r.get(k) is None for r in rows)]

    def filled(self) -> list[tuple]:
        """(item, value, source) of every value set from the project (first row of a loop)."""
        out = []
        for c, rows in self.cats.items():
            for k in dict.fromkeys(k for r in rows for k in r):
                vals = list(dict.fromkeys(r.get(k) for r in rows if r.get(k) is not None))
                if vals and f"_{c}.{k}" in self.src:
                    out.append((f"_{c}.{k}", vals[0] if len(vals) == 1 else "; ".join(map(str, vals)), self.src[f"_{c}.{k}"]))
        return out


def read_cif(text: str) -> dict:
    """A minimal mmCIF reader for one data block: {"block": name, "items": {"_cat.item": [values]}} ('?' and '.' kept
    as strings). Enough for files this module writes and for checking them; not a general CIF parser."""
    toks, i, lines = [], 0, text.splitlines()
    while i < len(lines):
        ln = lines[i]
        if ln.startswith(";"):                          # a text field up to the next line starting with ';'
            buf = [ln[1:]]
            i += 1
            while i < len(lines) and not lines[i].startswith(";"):
                buf.append(lines[i])
                i += 1
            toks.append(("v", "\n".join(buf).strip("\n")))
            i += 1
            continue
        for m in re.finditer(r"'(?:[^']|'(?=\S))*'(?=\s|$)|\"(?:[^\"]|\"(?=\S))*\"(?=\s|$)|#.*$|\S+", ln):
            t = m.group(0)
            if t.startswith("#"):
                break
            if t[0] in "'\"" and len(t) > 1 and t[-1] == t[0]:
                toks.append(("v", t[1:-1]))
            else:
                toks.append(("t", t))
        i += 1
    block, items, k = "", {}, 0
    while k < len(toks):
        kind, t = toks[k]
        if kind == "t" and t.lower().startswith("data_"):
            if block:
                break
            block = t[5:]
            k += 1
        elif kind == "t" and t.lower() == "loop_":
            names = []
            k += 1
            while k < len(toks) and toks[k][0] == "t" and toks[k][1].startswith("_"):
                names.append(toks[k][1])
                k += 1
            vals = []
            while k < len(toks) and not (toks[k][0] == "t" and (toks[k][1].startswith("_") or toks[k][1].lower() in
                                                                  ("loop_",) or toks[k][1].lower().startswith("data_"))):
                vals.append(toks[k][1])
                k += 1
            if names and len(vals) % len(names):
                raise ValueError(f"loop of {names[0]}: {len(vals)} values for {len(names)} items")
            for j, n in enumerate(names):
                items[n] = vals[j::len(names)]
        elif kind == "t" and t.startswith("_"):
            if k + 1 >= len(toks):
                raise ValueError(f"{t}: no value")
            items[t] = [toks[k + 1][1]]
            k += 2
        else:
            raise ValueError(f"unexpected {t!r} in the mmCIF")
    return dict(block=block, items=items)


# ------------------------------------------------------------------------------------------------- the project
def _num(v):
    try:
        x = float(v)
        return x if x == x else None
    except (TypeError, ValueError):
        return None


def _jobs_of(project: Project, j: Job) -> list[Job]:
    return [project.job(n) for n in project.lineage(j.id)]


def _first(jobs, types, last=True):
    types = (types,) if isinstance(types, str) else types
    hits = [x for x in jobs if x.type in types and x.status == "finished"]
    return (max if last else min)(hits, key=lambda x: x.id) if hits else None


def _match(text: str, aliases) -> str:
    t = re.sub(r"\s+", " ", str(text or "").lower().replace("_", " ")).strip()
    return next((v for a, v in aliases if a in t), "") if t else ""


def _detector(col: dict, user: str) -> tuple:
    """(enumeration value or None, detector mode or None, source, hint): the sample record's text first, else the
    detector the movies' frame size names (sample.collection)."""
    if user:
        v = _match(user, DETECTOR_ALIASES)
        mode = "SUPER-RESOLUTION" if "super" in user.lower() else ("COUNTING" if "eer" in user.lower() else None)
        if v:
            return v, mode, "sample record", ""
        return None, mode, "", f"the sample record says {user!r}: choose its name in OneDep's list"
    det = str(col.get("detector") or "")
    mode = "SUPER-RESOLUTION" if "super" in det else ("COUNTING" if "EER" in det else None)
    key = det.split()[0].lower() if det else ""
    if key in DETECTORS:
        return DETECTORS[key], mode, f"frame size of the movies ({col.get('import_job', 'Import')}): check the model", ""
    if det:
        return None, mode, "", (f"the movies' frame size suggests {det} (FEI FALCON III / IV or TFS FALCON 4i "
                                f"(4k x 4k)): choose the detector")
    return None, mode, "", ""


def _final_maps(project: Project, finals: list[int]) -> list[tuple[Job, Job | None]]:
    """(map job, model job or None) per entry: as report.table1's columns."""
    from .report import _model_job_for, _model_map
    fin = [project.job(f) for f in finals]
    out, used = [], set()
    for m in fin:
        if m.type in MODEL_TYPES:
            continue
        model = _model_job_for(project, m, fin)
        if model is not None:
            used.add(model.id)
        out.append((m, model))
    for f in fin:
        if f.type in MODEL_TYPES and f.id not in used:
            m = _model_map(project, f)
            if m is not None:
                out.append((m, f))
    return out


def _halves_job(project: Project, m: Job) -> Job:
    """The job whose half maps, FSC, resolution and half-set record an entry of map job m reports: m itself, or for
    a DensityModify the refinement it modified - its own half maps are density-modified (not the unmodified half
    maps EMDB asks for) and its FSC is a cross-validated one."""
    from .report import _map_source
    return _map_source(project, m) if m.type == "DensityModify" else m


def _map_files(project: Project, m: Job) -> dict:
    """{primary, half1, half2, mask, additional}: absolute paths or None. Primary = the sharpened (or density-modified)
    map of the whole box when there is one, else the unmasked map; half maps as the refinement wrote them (a
    DensityModify's: its refinement's); additional = the refinement's unsharpened map next to such a primary."""
    from .jobinputs import map_paths
    from .report import _map_source
    src = _map_source(project, m)
    p = map_paths(m, 0, project)
    out = dict(primary=None, half1=p.get("half1"), half2=p.get("half2"), mask=p.get("mask"), additional=None)
    if m.type in ("Sharpen", "DensityModify"):
        out["primary"] = p.get("map")
        if src is not m:
            ps = map_paths(src, int(m.params.get("cls") or 0), project)
            out["additional"] = ps.get("map")
            out["mask"] = out["mask"] or ps.get("mask")
            if m.type == "DensityModify" or not (out["half1"] and out["half2"]):
                out["half1"], out["half2"] = ps.get("half1"), ps.get("half2")
            if m.type == "DensityModify":
                out["mask"] = ps.get("mask") or out["mask"]
    else:
        sharp = m.find("sharpened.mrc")
        out["primary"] = sharp or p.get("map")
        if sharp and p.get("map") and p["map"] != sharp:
            out["additional"] = p["map"]
    return out


def _fsc_json(project: Project, m: Job) -> tuple[dict | None, Job | None]:
    from .report import _map_source
    for j in (_halves_job(project, m), _map_source(project, m)):
        f = os.path.join(j.path, "data", f"j{j.id:03d}_fsc.json")
        try:
            with open(f, encoding="utf-8") as fh:
                d = json.load(fh)
            if d.get("spatial_frequency_inv_a") and d.get("curves"):
                return d, j
        except (OSError, ValueError):
            continue
    return None, None


def fsc_xml(d: dict, title: str) -> str:
    """EMDB's FSC XML of a Celeris fsc.json (its main curve: the corrected masked FSC), shells without data (None,
    NaN) left out, correlations held to the schema's [-1, 1]."""
    from xml.sax.saxutils import quoteattr
    x = d["spatial_frequency_inv_a"]
    curves = d.get("curves") or {}
    y = curves.get(d.get("main_curve") or "corrected") or next(iter(curves.values()))
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             f'<fsc title={quoteattr(title)} xaxis="Resolution (A-1)" yaxis="Correlation Coefficient">']
    for xi, yi in zip(x, y):
        xi, yi = _num(xi), _num(yi)                 # (None / NaN: a shell without data)
        if xi is None or yi is None or xi < 0 or abs(xi) == float("inf") or abs(yi) == float("inf"):
            continue
        yi = min(1.0, max(-1.0, yi))                # the schema's range of a correlation
        lines.append(f"  <coordinate>\n    <x>{xi:.6f}</x>\n    <y>{yi:.5f}</y>\n  </coordinate>")
    return "\n".join(lines + ["</fsc>"]) + "\n"


def _sym_parts(sym: str) -> str | None:
    s = str(sym or "").strip().upper()
    return s if re.fullmatch(r"C[1-9][0-9]*|D[2-9]|D[1-9][0-9]+|O|T|I", s) else (
        "I" if re.fullmatch(r"I[1-5]", s) else None)


def _method(project: Project, m: Job, src: Job) -> tuple[str, str]:
    """(_em_experiment.reconstruction_method, aggregation_state)."""
    lin = {x.type for x in _jobs_of(project, src)}
    if src.type.startswith("Tomo") or any(t.startswith("TomoExtract") for t in lin):
        return "SUBTOMOGRAM AVERAGING", None
    from .helparams import rise_given               # (one value, or one per class: HeteroRefine's helical classes)
    if rise_given(src.params):
        return "HELICAL", "FILAMENT"
    return "SINGLE PARTICLE", "PARTICLE"


def _helix_of(m: Job, src: Job, ss: dict) -> tuple:
    """(rise A, twist deg, point group about the axis) of a helical entry's map: the refined values of its summary's
    helical record, else the settings - of the map's class for a job with classes (HeteroRefine: one per class; a
    Sharpen / DensityModify map: its cls; the job's own map: the class with most particles, as _map_files takes)."""
    from .helparams import class_value, summary_record
    from .jobinputs import map_class
    k = map_class(src, int(m.params.get("cls") or 0) if m.id != src.id else 0, ss)
    hel = summary_record(ss, k)
    rise = _num(hel.get("rise_a")) or _num(class_value(src.params, "helical_rise_a", k))
    twist = _num(hel.get("twist_deg")) if _num(hel.get("twist_deg")) is not None else \
        _num(class_value(src.params, "helical_twist_deg", k))
    return rise, twist, str(hel.get("sym") or class_value(src.params, "helical_sym", k) or "C1")


def _software(block: Block, jobs: list[Job], version: str, ipid: int = 1):
    cats: dict[str, list[str]] = {}
    for j in jobs:
        extra = ("MODEL REFINEMENT",) if j.type == "FitModel" and str(j.params.get("morph") or "off") != "off" else ()
        for c in SOFTWARE_CATEGORY.get(j.type, ()) + extra:
            cats.setdefault(c, []).append(f"{j.id:03d} {j.type}")
    block.row("em_software", id=1, name=None, version=None, category="IMAGE ACQUISITION", image_processing_id=ipid,
              details=None)
    url = "https://github.com/dzyla/celeris"
    for i, (c, js) in enumerate(cats.items(), 2):
        block.row("em_software", dict(name="the project's jobs", version="the project's jobs",
                                      category="the project's jobs", details="the project's jobs"),
                  id=i, name="Celeris", version=version, category=c, image_processing_id=ipid,
                  details=f"jobs {', '.join(js)} ({url})")


def emdb_block(project: Project, m: Job, model: Job | None, finals_ids: list[int]) -> tuple[Block, dict]:
    """The em_* categories of one EMDB entry (map job m, its model job) and what else the entry needs: (block, info);
    info = {map, model, resolution, files, todo (extra lines), fsc}."""
    from .report import _map_resolution, _map_source, _model_start, _validation, _version
    from . import sample as smp
    src = _map_source(project, m)
    jobs = sorted({j.id: j for j in _jobs_of(project, m) + (_jobs_of(project, model) if model else [])}.values(),
                  key=lambda j: j.id)
    s, ss = project.summary_of(m), project.summary_of(src)
    sample = smp.read(project)
    col = smp.collection(project)
    ucol = sample.get("collection") or {}
    der = smp.derived(sample)
    version = _version().strip("()")
    version = version if re.search(r"\d", version) else None          # (no package version and no git: unknown)
    mc = _first(jobs, "MotionCtf")
    imp = _first(jobs, "Import")
    mcp = mc.params if mc is not None else {}
    mcs = project.summary_of(mc) if mc is not None else {}
    stain = bool(mcp.get("stain"))
    eid = re.sub(r"[^A-Za-z0-9_]", "_", f"celeris_{os.path.basename(project.root.rstrip('/'))}_{m.id:03d}")
    b = Block(eid)
    notes: list[str] = []
    J = lambda j: f"{j.id:03d} {j.type}" if j is not None else ""          # noqa: E731

    b.row("entry", id=eid)
    b.row("exptl", entry_id=eid, method="ELECTRON MICROSCOPY")    # (without it the wwPDB validation reads X-ray)
    b.row("struct", entry_id=eid, title=None)
    b.row("audit_author", name=None, pdbx_ordinal=1)

    method, agg = _method(project, m, src)
    b.row("em_experiment", dict(reconstruction_method=J(src), aggregation_state=J(src)), entry_id=eid, id=1,
          entity_assembly_id=1, reconstruction_method=method, aggregation_state=agg)

    # the sample (Project > Sample)
    name = sample.get("name") or None
    ptype = sample.get("particle_type") or ""
    atype = dict(virus="VIRUS", soluble="COMPLEX", membrane="COMPLEX", filament="COMPLEX").get(ptype)
    b.row("em_entity_assembly", dict(name="sample record", type="sample record (particle type)",
                                     details="sample record"),
          id=1, parent_id=0, name=name, type=atype, source=None, details=sample.get("description") or None)
    comps = [c for c in sample.get("components") or [] if c.get("name")]
    if len(comps) > 1:
        for i, c in enumerate(comps, 2):
            b.row("em_entity_assembly", dict(name="sample record"), id=i, parent_id=1, name=c["name"], type=None,
                  source=None, details=None)
    if der.get("mass_da"):
        b.row("em_entity_assembly_molwt", dict(value="sample record (sequence masses)", units="sample record",
                                               experimental_flag="sample record"),
              id=1, entity_assembly_id=1, experimental_flag="NO", value=round(der["mass_da"] / 1e6, 4), units="MEGADALTONS")
    if sample.get("organism"):
        b.row("em_entity_assembly_naturalsource", dict(organism="sample record"), id=1, entity_assembly_id=1,
              organism=sample["organism"], ncbi_tax_id=None)
    if sample.get("expression_system"):
        b.row("em_entity_assembly_recombinant", dict(organism="sample record"), id=1, entity_assembly_id=1,
              organism=sample["expression_system"], ncbi_tax_id=None)

    # the specimen: stain or vitrified, from the MotionCtf job's stain mark
    sm = {k: f"{J(mc)} (stain: {'yes' if stain else 'no'})" for k in ("staining_applied", "vitrification_applied",
                                                                      "embedding_applied", "shadowing_applied")} \
        if mc is not None else {}
    b.row("em_specimen", sm, id=1, experiment_id=1, concentration=None,
          embedding_applied="NO" if mc is not None else None, shadowing_applied="NO" if mc is not None else None,
          staining_applied=("YES" if stain else "NO") if mc is not None else None,
          vitrification_applied=("NO" if stain else "YES") if mc is not None else None)
    b.row("em_buffer", id=1, specimen_id=1, pH=None)
    if stain:
        b.row("em_staining", id=1, specimen_id=1, type="NEGATIVE", material=None)
    else:
        b.row("em_vitrification", dict(details="sample record"), entry_id=eid, id=1, specimen_id=1, cryogen_name=None,
              instrument=None, humidity=None, chamber_temperature=None, details=ucol.get("vitrification") or None)
    b.row("em_sample_support", dict(details="sample record"), id=1, specimen_id=1, grid_type=None, grid_material=None,
          grid_mesh_size=None, details=ucol.get("grid") or None)

    # imaging and recording (MotionCtf / Import jobs, the movies, the sample record)
    micro = _match(ucol.get("microscope"), MICROSCOPE_ALIASES) or None
    if ucol.get("microscope") and not micro:
        notes.append(f"_em_imaging.microscope_model: the sample record says {ucol['microscope']!r}; choose its name "
                     f"in OneDep's list")
    d = mcs.get("defocus_a") if isinstance(mcs.get("defocus_a"), dict) else {}
    dmin, dmax = _num(d.get("min")), _num(d.get("max"))
    b.row("em_imaging", dict(accelerating_voltage=J(mc), nominal_cs=J(mc), microscope_model="sample record",
                             calibrated_defocus_min=f"{J(mc)} (fitted CTF, all micrographs)",
                             calibrated_defocus_max=f"{J(mc)} (fitted CTF, all micrographs)"),
          entry_id=eid, id=1, specimen_id=1, microscope_model=micro, illumination_mode=None, mode=None,
          electron_source=None, accelerating_voltage=int(round(mcp["kv"])) if _num(mcp.get("kv")) else None,
          nominal_cs=_num(mcp.get("cs_mm")), nominal_magnification=None, nominal_defocus_min=None,
          nominal_defocus_max=None, calibrated_defocus_min=round(dmin / 10) if dmin else None,
          calibrated_defocus_max=round(dmax / 10) if dmax else None, specimen_holder_model=None, cryogen=None)
    det, mode, det_src, det_hint = _detector(col, ucol.get("detector") or "")
    if det_hint:
        notes.append(f"_em_image_recording.film_or_detector_model: {det_hint}")
    nmov = _num(project.summary_of(imp).get("movies")) if imp is not None else None
    if imp is not None and not nmov:
        try:
            nmov = project.movie_count(imp)
        except Exception:                                   # noqa: BLE001 - no catalog rows
            nmov = None
    from .ctfrefit import motion_source               # (a CTF refit: the frames its source read)
    from .report import imported_micrographs
    no_movies = (mc is not None and imported_micrographs(motion_source(project, mc))) or \
        (imp is not None and imported_micrographs(imp))   # (imported micrographs: their movies' frames are not known)
    frames = None if no_movies else \
        (_num(motion_source(project, mc).params.get("movie_frames")) if mc is not None else None) or \
        (_num(project.summary_of(imp).get("frames")) if imp is not None else None)
    rec_src = dict(film_or_detector_model=det_src, detector_mode=det_src or "sample record",
                   avg_electron_dose_per_image=J(mc), num_real_images=J(imp))
    b.row("em_image_recording", rec_src, id=1, imaging_id=1, film_or_detector_model=det, detector_mode=mode,
          avg_electron_dose_per_image=_num(mcp.get("dose_total")) or None, num_real_images=int(nmov) if nmov else None,
          average_exposure_time=None,
          details=(f"{int(frames)} frames per movie" + (f", {mcp['dose_total'] / frames:.3g} e/A^2 per frame"
                                                         if _num(mcp.get("dose_total")) else "")) if frames else None)
    if frames:
        b.src.setdefault("_em_image_recording.details", J(mc))

    # image processing
    b.row("em_image_processing", dict(details="the project's jobs"), id=1, image_recording_id=1,
          details=f"Celeris{' ' + version if version else ''}; jobs {', '.join(J(j) for j in jobs)}")
    if mc is not None and not no_movies:          # (imported micrographs: corrected elsewhere, not by this job)
        b.row("em_motion_correction", dict(type=J(mc), details=J(mc)), id=1, image_processing_id=1,
              type="MICROGRAPH PATCHES",
              details=f"whole-frame and patch motion correction with dose weighting (Celeris {J(mc)})")
    pol = _first(jobs, "Polish")
    if pol is not None:
        b.row("em_motion_correction", dict(type=J(pol)), id=2, image_processing_id=1, type="PER PARTICLE",
              details=f"per-particle motion and per-frame weights (Celeris {J(pol)})")
    ctf = (mcp.get("ctf") or "fit") if mc is not None else None
    ctf_type = dict(fit="PHASE FLIPPING AND AMPLITUDE CORRECTION", flip="PHASE FLIPPING ONLY", none="NONE").get(ctf)
    cr = [j for j in jobs if j.type == "CtfRefine" and j.status == "finished"]
    given = mc is not None and (mcp.get("imported") or str(mcp.get("ctf_source") or "") in ("cryosparc", "relion"))
    ctf_details = (f"CTF parameters imported with the {'particles' if mcp.get('imported') else 'micrographs'} ({J(mc)})"
                   if given else f"CTF fitted per micrograph ({J(mc)})" if mc is not None else "") + (
        f"; per-particle defocus refined ({', '.join(J(j) for j in cr)})" if cr else "") + (
        "; the CTF enters the reconstruction (Wiener-type / likelihood weighting of each image by its CTF)"
        if ctf == "fit" else "")
    b.row("em_ctf_correction", dict(type=f"{J(mc)} ctf = {ctf}", details=J(mc)), id=1, em_image_processing_id=1,
          type=ctf_type, details=ctf_details or None)
    pk = _first(jobs, ("Pick", "DeepPick", "TemplateMatch", "ManualPick", "ReviewPicks", "MergePicks", "FilamentPick", "FilamentNet",
                             "ImportPicks"), last=False)
    ex = _first(jobs, ("Extract", "ImportParticles"), last=False)
    if pk is not None or ex is not None:
        npart = _num(project.summary_of(ex).get("particles")) if ex is not None else None
        b.row("em_particle_selection", dict(num_particles_selected=J(ex), details=J(pk or ex)), id=1,
              image_processing_id=1, num_particles_selected=int(npart) if npart else None,
              details=", ".join(x for x in (pk is not None and f"picked by Celeris {J(pk)}",
                                            ex is not None and f"extracted by {J(ex)}") if x))
    im = _first(jobs, "InitialModel", last=False)
    ref = None
    for j in jobs:
        if j.type == "ImportMap" and j.params.get("emdb_id"):
            ref = j
    if im is not None:
        b.row("em_start_model", dict(type=J(im)), id=1, image_processing_id=1, type="OTHER",
              details=f"ab initio from the data (Celeris {J(im)})")
    elif ref is not None:
        eid_ = str(ref.params["emdb_id"]).upper().replace("EMD_", "EMD-")
        b.row("em_start_model", dict(type=J(ref), emdb_id=J(ref)), id=1, image_processing_id=1, type="EMDB MAP",
              emdb_id=eid_ if eid_.startswith("EMD-") else f"EMD-{eid_}", details=None)
    else:
        b.row("em_start_model", id=1, image_processing_id=1, type=None, details=None)
    if src.type in ("Refine3D", "LocalRefine", "HeteroRefine", "MultiBody"):
        marg = _num(src.params.get("marginalize")) or 0
        b.row("em_euler_angle_assignment", dict(type=J(src)), id=1, image_processing_id=1, order="FINAL",
              type="MAXIMUM LIKELIHOOD" if marg > 0 else "PROJECTION MATCHING",
              details=f"Celeris {J(src)}: local search against each half set's own reference"
                      + (f", each particle at its {int(marg)} best poses weighted by posterior" if marg > 0 else ""))
    if method == "HELICAL":
        rise, twist, hsym = _helix_of(m, src, ss)
        b.row("em_helical_entity", dict(axial_symmetry=J(src), angular_rotation_per_subunit=J(src),
                                        axial_rise_per_subunit=J(src)),
              id=1, image_processing_id=1, axial_symmetry=_sym_parts(hsym),
              angular_rotation_per_subunit=round(twist, 4) if twist is not None else None,
              axial_rise_per_subunit=round(rise, 4) if rise else None)
    sym = ss.get("sym") or src.params.get("sym") or ""
    if method == "SINGLE PARTICLE":
        b.row("em_single_particle_entity", dict(point_symmetry=J(src)), entry_id=eid, id=1, image_processing_id=1,
              point_symmetry=_sym_parts(sym))
    hj = _halves_job(project, m)                     # (a DensityModify: its refinement's half maps and FSC)
    hs = project.summary_of(hj)
    res = _map_resolution(hj, hs)
    v = (_validation(hs) or _validation(ss) or {}) if hj is not m else (_validation(s) or _validation(ss) or {})
    if hj is not m:
        cv = _map_resolution(m, s)
        notes.append(f"the primary map is {J(m)}'s density-modified map; resolution, FSC and half maps are those of "
                     f"{J(hj)} (unmodified half maps)" + (f"; the modification's cross-validated FSC reads {cv:.2f} A"
                                                            if cv else ""))
    refine_type = "HALF-MAPS REFINED INDEPENDENTLY" if v.get("status") == "verified" else None
    if v.get("status") == "compromised":
        notes.append(f"the half-set record of {J(m)} says the half sets are not independent ({v.get('summary', '')}): "
                     f"the resolution is not a gold-standard one")
    elif v.get("status") and v.get("status") != "verified":
        notes.append(f"_em_3d_reconstruction.refinement_type: the half-set record of {J(m)} is '{v.get('headline')}'")
    apix = _num(s.get("apix")) or _num(ss.get("apix"))
    npart = _num(ss.get("particles_used")) or _num(ss.get("particles"))
    b.row("em_3d_reconstruction", dict(resolution=J(hj), resolution_method=J(hj), num_particles=J(src),
                                       actual_pixel_size=J(m), symmetry_type=J(src), algorithm=J(src),
                                       refinement_type=f"{J(hj)} half-set record", details=J(hj)),
          entry_id=eid, id=1, image_processing_id=1, resolution=round(res, 3) if res else None,
          resolution_method="FSC 0.143 CUT-OFF" if res else None, num_particles=int(npart) if npart else None,
          actual_pixel_size=round(apix, 5) if apix else None,
          symmetry_type="HELICAL" if method == "HELICAL" else "POINT", algorithm="FOURIER SPACE",
          refinement_type=refine_type,
          details=f"gold-standard FSC between the half maps in a solvent mask, corrected for the mask by phase "
                  f"randomisation; Celeris {J(hj)}" + (f" ({v['summary']})" if v.get("summary") else "")
                  + (f"; primary map density-modified by Celeris {J(m)}" if hj is not m else ""))

    _software(b, jobs, version)
    if model is not None:
        mtypes = [j for j in _jobs_of(project, model) if j.type in ("FitModel", "RefineModel") and j.status == "finished"]
        start, sj = _model_start(project, model)
        for i, fj in enumerate(sorted(mtypes, key=lambda x: x.id), 1):
            rigid = fj.type == "FitModel" and str(fj.params.get("morph") or "off") == "off"
            b.row("em_3d_fitting", dict(ref_protocol=J(fj), ref_space=J(fj), target_criteria=J(fj), details=J(fj)),
                  id=i, entry_id=eid, ref_protocol="RIGID BODY FIT" if rigid else "FLEXIBLE FIT",
                  ref_space="REAL", target_criteria="correlation coefficient" if rigid
                  else "real-space fit to the map with stereochemical restraints",
                  details=f"Celeris {J(fj)}" + (f" (docked, then morph = {fj.params.get('morph')})"
                                                if fj.type == "FitModel" and not rigid else ""))
        if mtypes and start:
            pdb = start if re.fullmatch(r"[0-9][A-Z0-9]{3}", start) else None
            b.row("em_3d_fitting_list", dict(pdb_entry_id=f"{sj} model", source_name=f"{sj} model"),
                  id=1, **{"3d_fitting_id": 1}, pdb_entry_id=pdb, source_name="PDB" if pdb else None,
                  type="experimental model" if pdb else None,
                  details=None if pdb else f"start model {start} (job {sj})")
    _complete(b)
    return b, dict(map=m, src=src, model=model, resolution=res, notes=notes, jobs=jobs, stain=stain)


# items a category needs (its key items and what OneDep requires: _item.mandatory_code / _pdbx_item.mandatory_code
# yes in the dictionary), added as '?' when a category is written without them
MANDATORY = {
    "em_experiment": ("entry_id", "id", "reconstruction_method", "aggregation_state", "entity_assembly_id"),
    "em_entity_assembly": ("id", "parent_id", "name", "source", "type"),
    "em_entity_assembly_naturalsource": ("id", "entity_assembly_id", "organism", "ncbi_tax_id"),
    "em_entity_assembly_recombinant": ("id", "entity_assembly_id", "organism", "ncbi_tax_id"),
    "em_entity_assembly_molwt": ("id", "entity_assembly_id"),
    "em_specimen": ("id", "experiment_id", "embedding_applied", "shadowing_applied", "staining_applied",
                    "vitrification_applied"),
    "em_buffer": ("id", "specimen_id", "pH"),
    "em_staining": ("id", "specimen_id", "type", "material"),
    "em_vitrification": ("entry_id", "id", "specimen_id", "cryogen_name"),
    "em_sample_support": ("id", "specimen_id"),
    "em_imaging": ("entry_id", "id", "specimen_id", "microscope_model", "illumination_mode", "mode",
                   "accelerating_voltage", "electron_source"),
    "em_image_recording": ("id", "imaging_id", "film_or_detector_model", "avg_electron_dose_per_image"),
    "em_image_processing": ("id", "image_recording_id"),
    "em_motion_correction": ("id",),
    "em_ctf_correction": ("id", "type"),
    "em_particle_selection": ("id", "image_processing_id"),
    "em_start_model": ("id", "image_processing_id", "type"),
    "em_euler_angle_assignment": ("id", "image_processing_id", "order", "type"),
    "em_helical_entity": ("id", "image_processing_id", "axial_symmetry", "angular_rotation_per_subunit",
                          "axial_rise_per_subunit"),
    "em_single_particle_entity": ("entry_id", "id", "image_processing_id"),
    "em_3d_reconstruction": ("entry_id", "id", "image_processing_id", "num_particles", "symmetry_type"),
    "em_software": ("id",),
    "em_3d_fitting": ("id", "entry_id"),
    "em_3d_fitting_list": ("id", "3d_fitting_id"),
    "audit_author": ("name", "pdbx_ordinal"),
    "struct": ("entry_id", "title"),
    "exptl": ("entry_id", "method"),
}


def _complete(b: Block):
    for cat, rows in b.cats.items():
        for k in MANDATORY.get(cat, ()):
            for r in rows:
                r.setdefault(k, None)


# ------------------------------------------------------------------------------------------------- EMPIAR
def _common_dir(paths: list[str]) -> str:
    try:
        return os.path.commonpath([os.path.dirname(p) for p in paths]) if paths else ""
    except ValueError:                                  # (mixed drives)
        return ""


def _pattern(paths: list[str]) -> str:
    """'<common folder>/**/*.tif'-like description of a file list."""
    if not paths:
        return ""
    ext = sorted({os.path.splitext(p)[1].lower() for p in paths})
    d = _common_dir(paths)
    deep = any(os.path.dirname(p) != d for p in paths)
    return os.path.join(d, "**" if deep else "", "*" + (ext[0] if len(ext) == 1 else ".*")).replace("/./", "/")


def _sizes(paths: list[str], cap: int = 20000) -> tuple[int, bool]:
    """Total bytes of the files (a sample of `cap` scaled up when there are more: (bytes, estimated))."""
    if not paths:
        return 0, False
    sample = paths if len(paths) <= cap else paths[:: max(1, len(paths) // cap)]
    tot = 0
    for p in sample:
        try:
            tot += os.path.getsize(p)
        except OSError:
            pass
    return (int(tot * len(paths) / len(sample)), len(sample) < len(paths))


_MRC_VOXEL = {0: "('T2', '')", 1: "('T4', '')", 2: "('T7', '')", 6: "('T3', '')", 12: "('OT', '16 BIT FLOAT')",
              101: "('T9', '')"}


def _voxel(path: str) -> tuple[str | None, tuple | None]:
    """(EMPIAR voxel_type, (width, height)) of an image file from its header, (None, None) when unreadable."""
    p = path.lower()
    try:
        if p.endswith(".eer"):
            return "('OT', 'ELECTRON EVENTS')", (4096, 4096)
        if p.endswith((".tif", ".tiff")):
            import tifffile
            import numpy as np
            with tifffile.TiffFile(path) as t:
                pg = t.pages[0]
                dt = np.dtype(pg.dtype)
                bits = getattr(pg, "bitspersample", dt.itemsize * 8)
                v = {("u", 8): "('T1', '')", ("i", 8): "('T2', '')", ("u", 16): "('T3', '')", ("i", 16): "('T4', '')",
                     ("u", 32): "('T5', '')", ("i", 32): "('T6', '')", ("f", 32): "('T7', '')"}.get((dt.kind, dt.itemsize * 8))
                if bits == 4:
                    v = "('T9', '')"
                return v, (int(pg.shape[-1]), int(pg.shape[-2]))
        import mrcfile
        with mrcfile.open(path, header_only=True, permissive=True) as m:
            return _MRC_VOXEL.get(int(m.header.mode)), (int(m.header.nx), int(m.header.ny))
    except Exception:                                    # noqa: BLE001 - moved / unreadable: left for the user
        return None, None


def _fmt(path: str) -> str:
    e = os.path.splitext(path.lower())[1]
    return {".tif": "('T3', '')", ".tiff": "('T3', '')", ".eer": "('T9', '')", ".mrc": "('T1', '')",
            ".mrcs": "('T2', '')", ".dm4": "('T6', '')", ".dm3": "('T5', '')"}.get(e, "('OT', 'OTHER')")


def _abs(project: Project, p) -> str:
    p = str(p or "")
    return project.abs(p) if p else p


def _mrc_particles(project: Project, src, stacks: list[str], mrc_dir: str | None, precision: str) -> tuple:
    """Compact particle stacks (particlestore .npy) as the MRC stacks EMPIAR takes: (stacks, note, planned).
    The MRC stacks of the newest ExportParticles job of the final refinement when it holds one per stack (nothing
    written); else written into mrc_dir (MrcCopies: reused when there and newer); mrc_dir None: the MRC names they
    will have there (planned True, nothing written). MRC stacks are kept as they are."""
    from .particlestore import MrcCopies, is_compact, mrcs_name
    compact = [s for s in stacks if is_compact(s)]
    if not compact:
        return stacks, "", False
    exp = _export_star(project, src)
    if exp:
        d = os.path.join(os.path.dirname(exp[0]), "stacks")
        mine = {s: os.path.join(d, mrcs_name(s)) for s in compact}
        if all(os.path.isfile(x) for x in mine.values()):
            return ([mine.get(s, s) for s in stacks],
                    f"compact particle stacks deposited as the MRC stacks of the export {os.path.dirname(os.path.dirname(exp[0]))}",
                    False)
    if mrc_dir is None:
        return ([os.path.join(OUT_PARTICLES, mrcs_name(s)) if is_compact(s) else s for s in stacks],
                "compact particle stacks: written as MRC (.mrcs) into the deposition folder's "
                f"{OUT_PARTICLES}/ when the deposition files are written (celeris deposit), or use an ExportParticles "
                "job's stacks", True)
    mc = MrcCopies(mrc_dir, precision)
    return [mc.path(s) for s in stacks], mc.note(), False


OUT_PARTICLES = "particles_mrc"          # <deposition folder>/particles_mrc: compact stacks written as MRC for EMPIAR


def empiar_imagesets(project: Project, entries: list[dict], sizes: bool = True, mrc_dir: str | None = None,
                     precision: str = "float16") -> tuple[list[dict], list[dict], list[str]]:
    """(image sets, files rows, notes) for the final maps' movies, micrographs and particle stacks (sizes False: the
    files are not looked at, only the first of each set's header). Compact particle stacks are deposited as MRC
    (_mrc_particles: an export's MRC stacks, else written into mrc_dir in precision float16 / float32)."""
    _sizes_ = _sizes if sizes else (lambda paths: (0, False))
    sets, rows, notes, seen = [], [], [], set()
    for e in entries:
        jobs = e["jobs"]
        mc, imp = _first(jobs, "MotionCtf"), _first(jobs, "Import")
        if imp is not None and ("movies", imp.id) not in seen:
            seen.add(("movies", imp.id))
            try:
                paths = [_abs(project, p) for p in project.movies(imp)["path"]]
            except Exception:                            # noqa: BLE001
                paths = []
            single = bool(project.summary_of(imp).get("single_images"))
            from .ctfrefit import motion_source       # (a CTF refit: the frames its source read)
            frames = (_num(motion_source(project, mc).params.get("movie_frames")) if mc else None) or \
                _num(project.summary_of(imp).get("frames"))
            if paths:                                   # (no movies: its micrographs and particles still go)
                vox, shape = _voxel(paths[0])
                apix = _num((mc.params if mc else {}).get("apix"))
                size, est = _sizes_(paths)
                from .gainest import gain_off
                gain = (mc.params if mc else {}).get("gain")
                gain = "" if gain_off(gain) else _abs(project, gain)      # ("none": no gain reference was used)
                sets.append(dict(
                    name="Multi-frame micrographs (movies)" if not single else "Micrographs (single images)",
                    directory="/data/movies", category="('T2', '')" if not single else "('T1', '')",
                    header_format=_fmt(paths[0]) if paths else "('OT', 'OTHER')",
                    data_format=_fmt(paths[0]) if paths else "('OT', 'OTHER')",
                    num_images_or_tilt_series=len(paths), frames_per_image=int(frames or 1),
                    frame_range_min=1 if frames else None, frame_range_max=int(frames) if frames else None,
                    voxel_type=vox or f"('OT', '{TODO}')", pixel_width=apix, pixel_height=apix,
                    details=f"movies imported by Celeris {imp.id:03d} Import" + (
                        f"; gain reference {os.path.basename(gain)}" if gain else ""),
                    image_width=shape[0] if shape else None, image_height=shape[1] if shape else None))
                rows.append(dict(repository="EMPIAR", slot="image set: movies -> /data/movies", path=_pattern(paths),
                                 files=len(paths), bytes=size, md5="", note="size estimated" if est else ""))
                if gain:
                    rows.append(dict(repository="EMPIAR", slot="image set: movies -> /data/movies (gain reference)",
                                     path=gain, files=1, bytes=_sizes_([gain])[0], md5="", note=""))
                if vox is None:
                    notes.append("EMPIAR movies voxel_type: the first movie could not be read here")
        if mc is not None and ("mics", mc.id) not in seen:
            seen.add(("mics", mc.id))
            try:
                mt = project.micrographs(mc)
                paths = [_abs(project, p) for p in mt["path"] if isinstance(p, str) and p]
            except Exception:                            # noqa: BLE001
                paths, mt = [], None
            if paths:
                vox, shape = _voxel(paths[0])
                apix = _num(mt["apix"].iloc[0]) if mt is not None and "apix" in mt else None
                size, est = _sizes_(paths)
                sets.append(dict(
                    name="Motion-corrected, dose-weighted micrographs", directory="/data/micrographs",
                    category="('T1', '')", header_format=_fmt(paths[0]), data_format=_fmt(paths[0]),
                    num_images_or_tilt_series=len(paths), frames_per_image=1, frame_range_min=None,
                    frame_range_max=None, voxel_type=vox or f"('OT', '{TODO}')", pixel_width=apix, pixel_height=apix,
                    details=f"sums of the aligned frames, dose-weighted (Celeris {mc.id:03d} MotionCtf)",
                    image_width=shape[0] if shape else None, image_height=shape[1] if shape else None))
                rows.append(dict(repository="EMPIAR", slot="image set: micrographs -> /data/micrographs",
                                 path=_pattern(paths), files=len(paths), bytes=size, md5="",
                                 note="size estimated" if est else ""))
        src = e["src"]
        try:
            pj = project.aligned_particles(src)
        except Exception:                                # noqa: BLE001 - not a particle job
            pj = None
        if pj is not None and ("ptc", pj.id) not in seen:
            seen.add(("ptc", pj.id))
            stacks, n, box, apix = [], 0, None, None
            try:
                with project._db() as c:
                    for sp, nn, bx, ap in c.execute("SELECT stack_path, n, box, apix FROM chunks WHERE job_id=?",
                                                    (pj.id,)).fetchall():
                        n += int(nn or 0)
                        box, apix = box or bx, apix or ap
                        if sp and str(sp).endswith(".json"):
                            try:
                                with open(_abs(project, sp), encoding="utf-8") as f:
                                    stacks += [_abs(project, x.get("path") if isinstance(x, dict) else x)
                                               for x in (json.load(f).get("stacks") or [])]
                            except (OSError, ValueError, AttributeError):
                                pass
                        elif sp:
                            stacks.append(_abs(project, sp))
            except Exception:                            # noqa: BLE001
                pass
            stacks = list(dict.fromkeys(stacks))
            stacks, mnote, planned = _mrc_particles(project, src, stacks, mrc_dir if sizes else None, precision)
            if mnote:
                notes.append(f"EMPIAR particles: {mnote}")
            if stacks:
                vox, shape = _voxel(stacks[0]) if not planned else \
                    (_MRC_VOXEL[12 if precision == "float16" else 2], None)
                size, est = _sizes_(stacks) if not planned else (0, False)
                used = _num(project.summary_of(src).get("particles_used")) or _num(project.summary_of(src).get("particles"))
                exp = _export_star(project, src)
                mics = next((r["path"] for r in rows if r["slot"].startswith("image set: micrographs")), "")
                sets.append(dict(
                    name="Particle images of the final reconstruction", directory="/data/particles",
                    category="('T7', '')", header_format="('T2', '')", data_format="('T2', '')",
                    num_images_or_tilt_series=n or None, frames_per_image=1, frame_range_min=None, frame_range_max=None,
                    voxel_type=vox or f"('OT', '{TODO}')", pixel_width=_num(apix), pixel_height=_num(apix),
                    details=f"particle stacks of Celeris {pj.id:03d} {pj.type}"
                            + (f"; {int(used):,} of them in the final map (Celeris {src.id:03d} {src.type})" if used else "")
                            + ("; poses and CTF in " + ", ".join(os.path.basename(x) for x in exp) if exp else
                               "; no RELION / cryoSPARC export yet (make an ExportParticles job of the refinement)"),
                    micrographs_file_pattern="/data/micrographs/" + os.path.basename(mics) if mics else None,
                    picked_particles_file_pattern=("/data/particles/" + os.path.basename(exp[0])) if exp else None,
                    picked_particles_directory="/data/particles" if exp else None,
                    image_width=int(box) if box else (shape[0] if shape else None),
                    image_height=int(box) if box else (shape[1] if shape else None)))
                rows.append(dict(repository="EMPIAR", slot="image set: particles -> /data/particles",
                                 path=_pattern(stacks), files=len(stacks), bytes=size, md5="",
                                 note="not written yet (compact stacks: written as MRC by celeris deposit)" if planned
                                 else "size estimated" if est else ""))
                for x in exp:
                    rows.append(dict(repository="EMPIAR", slot="image set: particles -> /data/particles (metadata)",
                                     path=x, files=1, bytes=_sizes_([x])[0], md5="", note=""))
    return sets, rows, notes


def _export_star(project: Project, src: Job) -> list[str]:
    """particles.star (and .cs / .csg) of the newest finished ExportParticles job of the final refinement."""
    try:
        rows = project.jobs()
        rows = rows[(rows["type"] == "ExportParticles") & (rows["status"] == "finished")].sort_values("id", ascending=False)
    except Exception:                                    # noqa: BLE001
        return []
    for r in rows.itertuples():
        j = project.job(int(r.id))
        if src.id in j.inputs or j.params.get("particles") in (src.id, src.name) or src.name in project.lineage(j.id):
            d = os.path.join(j.path, "export")
            return [os.path.join(d, f) for f in ("particles.star", "particles.cs", "particles.csg")
                    if os.path.exists(os.path.join(d, f))]
    return []


def empiar_json(project: Project, entries: list[dict], old: dict | None = None,
                sizes: bool = True, mrc_dir: str | None = None, precision: str = "float16") -> tuple[dict, list[dict], list[str]]:
    """The EMPIAR deposition JSON, its file rows and notes. People, title, citation: TODO placeholders, or the
    values of the earlier file `old` where the user replaced them."""
    from . import sample as smp
    sets, rows, notes = empiar_imagesets(project, entries, sizes, mrc_dir, precision)
    s = smp.read(project)
    scale = dict(virus="2", in_situ="3").get(s.get("particle_type") or "", "1")
    person = dict(author_orcid=None, first_name=f"{TODO} first name", middle_name=None, last_name=f"{TODO} last name",
                  organization=f"{TODO} organization", street=None, town_or_city=f"{TODO} town", state_or_province=None,
                  post_or_zip=f"{TODO} post code", telephone=None, fax=None, email="todo@example.org", country=TODO)
    d = dict(title=f"{TODO}: " + (f"{s['name']} - " if s.get("name") else "") + "raw cryo-EM data",
             release_date="EP", experiment_type=3, scale=scale, cross_references=[],
             authors=[dict(name=f"('{TODO}', 'A')", order_id=0, author_orcid=None)],
             corresponding_author=dict(person), principal_investigator=[dict(person)],
             imagesets=sets,
             citation=[dict(authors=[dict(name=f"('{TODO}', 'A')", order_id=0, author_orcid=None)], editors=[],
                            published=False, j_or_nj_citation=True, title=f"{TODO} title of the publication",
                            volume=None, country=None, first_page=None, last_page=None, year=None, language="English",
                            doi=None, pubmedid=None, details=None, book_chapter_title=None, publisher=None,
                            publication_location=None, journal=None, journal_abbreviation=None, issue=None)])
    for k in ("title", "release_date", "experiment_type", "scale", "cross_references", "authors", "corresponding_author",
              "principal_investigator", "citation", "biostudies_references", "empiar_references", "workflows"):
        if old and k in old and TODO not in json.dumps(old[k]) and old[k] not in (None, [], {}):
            d[k] = old[k]                                           # the user's own value
    if old and isinstance(old.get("imagesets"), list):              # a set's details / name the user rewrote
        byname = {x.get("directory"): x for x in old["imagesets"] if isinstance(x, dict)}
        for x in d["imagesets"]:
            o = byname.get(x["directory"])
            if o and o.get("name") and o.get("name") != x["name"]:
                x["name"] = o["name"]
    return d, rows, notes


def placeholders(d, path="") -> list[str]:
    """JSON pointers of every value of the EMPIAR JSON still holding a TODO placeholder."""
    out = []
    if isinstance(d, dict):
        for k, v in d.items():
            out += placeholders(v, f"{path}/{k}")
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out += placeholders(v, f"{path}/{i}")
    elif isinstance(d, str) and (TODO in d or d == "todo@example.org"):
        out.append(path)
    return out


# ------------------------------------------------------------------------------------------------- files
def md5_of(path: str, cache: dict | None = None) -> str:
    """md5 of a file (cached by path, size and mtime in `cache`)."""
    st = os.stat(path)
    key = f"{os.path.realpath(path)}|{st.st_size}|{int(st.st_mtime)}"
    if cache is not None and key in cache:
        return cache[key]
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    if cache is not None:
        cache[key] = h.hexdigest()
    return h.hexdigest()


def _entry_image(project: Project, m: Job, out: str) -> str | None:
    """A 500 x 500 PNG of an existing picture of the map (report._picture), padded to a square; None without one."""
    from .report import _picture
    pic = _picture(project, m)
    if not pic:
        return None
    try:
        from PIL import Image
        im = Image.open(project.abs(pic)).convert("RGB")
        side = max(im.size)
        sq = Image.new("RGB", (side, side), (255, 255, 255))
        sq.paste(im, ((side - im.size[0]) // 2, (side - im.size[1]) // 2))
        sq.resize((500, 500), Image.LANCZOS).save(out)
        return out
    except Exception:                                    # noqa: BLE001 - no picture: listed as to do
        return None


def _model_cif_with_metadata(model_path: str, block: Block, out: str) -> str | None:
    """The model's mmCIF (first data block) with the block's categories that it does not hold appended."""
    try:
        with open(model_path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    if model_path.lower().endswith((".pdb", ".ent")) or "data_" not in text:
        return None
    have = set(re.findall(r"^(?:loop_\s*\n)?\s*_([A-Za-z0-9_]+)\.", text, re.M))
    blocks = [i for i, ln in enumerate(text.splitlines()) if ln.lower().startswith("data_")]
    if len(blocks) > 1:
        text = "\n".join(text.splitlines()[:blocks[1]]) + "\n"
    eid = re.search(r"^_entry\.id\s+(\S+)", text, re.M)
    extra = Block(block.name)
    for cat, rows in block.cats.items():
        if cat in have or cat == "entry":
            continue
        rows2 = []
        for r in rows:
            r2 = dict(r)
            if eid and "entry_id" in r2:
                r2["entry_id"] = eid.group(1).strip("'\"")
            rows2.append(r2)
        extra.cats[cat] = rows2
    body = extra.text().split("\n", 1)[1]                 # (no second data_ line)
    with open(out, "w", encoding="utf-8") as f:
        f.write(text.rstrip("\n") + "\n#\n# em_* metadata added by Celeris (celeris.deposition)\n" + body)
    return out


def _merge_user(block: Block, old_text: str) -> int:
    """Values the user typed into an earlier copy of the file: single-row items written '?' now and set there are
    kept. Returns how many."""
    try:
        old = read_cif(old_text)["items"]
    except ValueError:
        return 0
    n = 0
    for cat, rows in block.cats.items():
        if len(rows) != 1:
            continue
        for k, v in rows[0].items():
            ov = old.get(f"_{cat}.{k}")
            if v is None and ov and len(ov) == 1 and ov[0] not in ("?", "."):
                rows[0][k] = ov[0]
                block.src[f"_{cat}.{k}"] = "typed (earlier copy of this file)"
                n += 1
    return n


def _finals(project: Project, finals) -> list[int]:
    from .report import _finals_of
    ids, _ = _finals_of(project, finals)
    return ids


def build(project: Project, finals: list | None = None, old_emp: dict | None = None, sizes: bool = True,
          mrc_dir: str | None = None, precision: str = "float16") -> dict:
    """Everything the files hold, nothing written (but compact particle stacks as MRC into mrc_dir when given):
    {entries: [{block, info}], empiar, empiar_rows, empiar_notes}; old_emp: an earlier empiar_deposition.json whose
    user values are kept."""
    ids = _finals(project, finals)
    entries = []
    with project.batch():
        for m, model in _final_maps(project, ids):
            block, info = emdb_block(project, m, model, ids)
            fsc, fsc_job = _fsc_json(project, m)
            info["fsc"], info["fsc_job"] = fsc, fsc_job
            info["files"] = _map_files(project, m)
            if model is not None:
                from .modelval import model_file
                info["model_file"] = model_file(model)
            entries.append(dict(block=block, info=info))
        emp, emp_rows, emp_notes = empiar_json(project, [e["info"] for e in entries], old_emp, sizes, mrc_dir, precision)
    return dict(ids=ids, entries=entries, empiar=emp, empiar_rows=emp_rows, empiar_notes=emp_notes)


def _left(blk: Block) -> list[str]:
    """The '?' items to list for the user: mandatory ones and those with a hint (optional details are left out)."""
    return [i for i in blk.unset() if i in HINTS or i.split(".")[1] in MANDATORY.get(i.split(".")[0].lstrip("_"), ())]


def _label(item: str) -> str:
    return item.lstrip("_").replace("em_", "").replace("_", " ").replace(".", ": ")


def write(project: Project, finals: list | None = None, out_dir: str | None = None, md5: bool = True,
          particles_mrc: bool = True, precision: str = "float16") -> dict:
    """Write the deposition files (module docstring) into out_dir (default <project>/report/deposition); md5 False:
    checksums only from the folder's cache (files.csv leaves the others empty). Compact particle stacks are deposited
    as MRC: an ExportParticles job's MRC stacks when it has them, else written into out_dir/particles_mrc (precision
    float16 / float32; particles_mrc False: only named there, not written). Returns {dir, files, todo, ...}."""
    from .particlestore import check_precision
    check_precision(precision)
    ids = _finals(project, finals)
    out_dir = out_dir or os.path.join(project.root, "report", OUT)
    os.makedirs(out_dir, exist_ok=True)
    cache_p = os.path.join(out_dir, ".md5_cache.json")
    try:
        with open(cache_p, encoding="utf-8") as f:
            cache = json.load(f)
    except (OSError, ValueError):
        cache = {}
    old_emp = None
    try:
        with open(os.path.join(out_dir, "empiar_deposition.json"), encoding="utf-8") as f:
            old_emp = json.load(f)
    except (OSError, ValueError):
        pass
    b = build(project, ids, old_emp, mrc_dir=os.path.join(out_dir, OUT_PARTICLES) if particles_mrc else None,
              precision=precision)
    emp, emp_rows, emp_notes = b["empiar"], b["empiar_rows"], b["empiar_notes"]
    rows, written, todo = [], [], []
    many = len(b["entries"]) > 1

    def add(repo, slot, path, note="", upload=""):
        if not path or not os.path.exists(path):
            return
        st = os.stat(path)
        h = md5_of(path, cache) if md5 else cache.get(f"{os.path.realpath(path)}|{st.st_size}|{int(st.st_mtime)}", "")
        rows.append(dict(repository=repo, slot=slot, path=os.path.abspath(path), files=1, bytes=st.st_size, md5=h,
                         note=note, upload_as=upload))

    entries_out = []
    for e in b["entries"]:
        blk, info = e["block"], e["info"]
        m, n = info["map"], f"{info['map'].id:03d}"
        cif = os.path.join(out_dir, f"emdb_metadata_{n}.cif" if many else "emdb_metadata.cif")
        kept = 0
        if os.path.exists(cif):
            with open(cif, encoding="utf-8") as f:
                kept = _merge_user(blk, f.read())
        header = (f"EMDB / OneDep metadata of {m.name} written by Celeris {build_version()} on "
                  f"{datetime.date.today().isoformat()}\n'?' = not held by the project: see README.md")
        with open(cif, "w", encoding="utf-8") as f:
            f.write(blk.text(header))
        written.append(cif)
        add("EMDB", "metadata (mmCIF, map-only entry; pdb_extract can merge it with coordinates)", cif)
        fl = info["files"]
        add("EMDB", "vo-map (primary map)", fl["primary"], {"DensityModify": "density-modified, sharpened, whole box",
            "Sharpen": "sharpened, whole box"}.get(m.type, "sharpened, whole box" if fl.get("additional") else ""),
            upload=f"emd_{n}_map.mrc")
        add("EMDB", "half-map", fl["half1"], "unfiltered, unmasked half map 1", upload=f"emd_{n}_half_map_1.mrc")
        add("EMDB", "half-map", fl["half2"], "unfiltered, unmasked half map 2", upload=f"emd_{n}_half_map_2.mrc")
        add("EMDB", "mask-map", fl["mask"], "solvent mask of the FSC", upload=f"emd_{n}_msk_1.mrc")
        add("EMDB", "add-map (additional map)", fl.get("additional"), "unsharpened map")
        if info["fsc"]:
            title = f"Celeris {m.name}: corrected masked FSC, gold-standard half maps"
            p = os.path.join(out_dir, f"fsc_{n}.xml")
            with open(p, "w", encoding="utf-8") as f:
                f.write(fsc_xml(info["fsc"], title))
            written.append(p)
            add("EMDB", "fsc-xml", p, f"from {info['fsc_job'].name}")
        else:
            todo.append(dict(entry=m.name, item="fsc-xml", hint="no FSC curve (data/jNNN_fsc.json) in the map's job"))
        img = _entry_image(project, m, os.path.join(out_dir, f"entry_image_{n}.png"))
        if img:
            written.append(img)
            add("EMDB", "img-emdb (entry image, 500 x 500)", img, "from an existing snapshot: replace by a figure of choice")
        else:
            todo.append(dict(entry=m.name, item="img-emdb", hint="an image of the map, 500 x 500 px (the job page's "
                                                                  "3D view: Save image)"))
        for k, what in (("primary", "primary map"), ("half1", "half map 1"), ("half2", "half map 2")):
            if not fl.get(k):
                todo.append(dict(entry=m.name, item=what, hint=f"no {what} file found in the job"))
        mf = info.get("model_file")
        if mf:
            mp = _model_cif_with_metadata(mf, blk, os.path.join(out_dir, f"model_{info['model'].id:03d}_metadata.cif"))
            if mp:
                written.append(mp)
                add("PDB", "co-cif (coordinates with the em_* metadata)", mp, f"from {info['model'].name}")
            add("PDB", "co-cif (coordinates as Celeris wrote them)", mf, f"{info['model'].name}")
        todo.append(dict(entry=m.name, item="contour level", hint="the recommended contour level of the primary map "
                                                                   "(OneDep asks per map; the 3D viewer's level)"))
        for it in _left(blk):
            todo.append(dict(entry=m.name, item=it, hint=HINTS.get(it, "")))
        for nt in info["notes"]:
            todo.append(dict(entry=m.name, item="note", hint=nt))
        entries_out.append(dict(map=m.name, model=info["model"].name if info["model"] is not None else "",
                                cif=os.path.basename(cif), resolution_a=info["resolution"], kept=kept,
                                filled=[dict(item=i, label=_label(i), value=str(v), src=s) for i, v, s in blk.filled()],
                                left=[t for t in todo if t["entry"] == m.name]))
    ej = os.path.join(out_dir, "empiar_deposition.json")
    if emp["imagesets"]:
        with open(ej, "w", encoding="utf-8") as f:
            json.dump(emp, f, indent=2)
        written.append(ej)
        add("EMPIAR", "deposition JSON (empiar-depositor JSON_INPUT)", ej)
        left_emp = placeholders(emp)
    else:                                   # (the schema needs an image set: a project of imported maps has none)
        if os.path.exists(ej):
            pathmap.replace(ej, ej + ".old")
        todo.append(dict(entry="EMPIAR", item="/imagesets", hint="the project holds no movies, micrographs or particle "
                         "stacks of the final maps: no EMPIAR deposition file is written"))
        left_emp = []
    rows += emp_rows
    for p in left_emp:
        todo.append(dict(entry="EMPIAR", item=p, hint="the voxel type of the set's files ('T1' - 'T9'): the first file "
                         "could not be read here" if p.startswith("/imagesets/") else
                         "ISO 3166-1 alpha-2 code" if p.endswith("/country") else
                         "people, title and citation"))
    if emp["imagesets"]:
        todo.append(dict(entry="EMPIAR", item="/cross_references", hint="the EMDB entry's id (EMD-NNNNN) once it is known"))
    for nt in emp_notes:
        todo.append(dict(entry="EMPIAR", item="note", hint=nt))
    with open(os.path.join(out_dir, "files.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["repository", "slot", "path", "files", "bytes", "md5", "upload_as", "note"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    written.append(os.path.join(out_dir, "files.csv"))
    readme = os.path.join(out_dir, "README.md")
    with open(readme, "w", encoding="utf-8") as f:
        f.write(readme_text(project, entries_out, rows, todo, emp))
    written.append(readme)
    try:
        from .project import put_json
        put_json(cache_p, cache)
    except OSError:
        pass
    return dict(dir=out_dir, files=written, rows=rows, todo=todo, entries=entries_out,
                empiar=dict(imagesets=[dict(name=x["name"], n=x["num_images_or_tilt_series"], directory=x["directory"])
                                       for x in emp["imagesets"]], placeholders=left_emp))


def build_version() -> str:
    from .report import _version
    return _version()


def _gb(n) -> str:
    n = float(n or 0)
    return f"{n / 1e9:.1f} GB" if n >= 1e8 else f"{n / 1e6:.1f} MB"


def readme_text(project: Project, entries: list[dict], rows: list[dict], todo: list[dict], emp: dict) -> str:
    L = [f"# Deposition files of {os.path.basename(project.root.rstrip('/'))}", "",
         f"Written by Celeris {build_version()} on {datetime.date.today().isoformat()} from the jobs marked final. "
         "Values come from the project's jobs and sample record; what the project does not hold is '?' in the mmCIF "
         "files and \"TODO ...\" in the EMPIAR JSON, listed below. Writing the files again keeps the values typed "
         "into them (mmCIF single-row items, EMPIAR people / title / citation).", "",
         "## EMDB (wwPDB OneDep, https://deposit.wwpdb.org)", "",
         "One OneDep deposition per final map. Upload each file in the slot named in files.csv (OneDep file types: "
         "vo-map, half-map, mask-map, add-map, fsc-xml, img-emdb, co-cif). For a map-only entry upload the "
         "emdb_metadata*.cif as the metadata file (pdb_extract's map-only metadata file is used the same way); for "
         "an entry with a model, model_NNN_metadata.cif is the model's coordinates with the same categories. "
         "Whether OneDep reads every category of a file not made by pdb_extract was not tested: check the pages it "
         "fills.", ""]
    for e in entries:
        L += [f"### {e['map']}" + (f" + {e['model']}" if e["model"] else ""), "",
              f"Metadata: `{e['cif']}`" + (f" ({e['kept']} values typed earlier kept)" if e["kept"] else ""), "",
              "Filled from the project:", ""]
        L += [f"- {x['label']}: {x['value']}  ({x['src']})" for x in e["filled"]] + ["", "Left for you:", ""]
        L += [f"- [ ] `{t['item']}`" + (f" - {t['hint']}" if t["hint"] else "") for t in e["left"]] + [""]
    L += ["## EMPIAR (https://www.ebi.ac.uk/empiar/deposition)", "",
          "empiar_deposition.json follows the schema of empiar-depositor (github.com/emdb-empiar/empiar-depositor): "
          "`empiar-depositor TOKEN empiar_deposition.json DATA_DIR`, with DATA_DIR holding the image sets' folders "
          "(data/movies, data/micrographs, data/particles: copy or link the files listed in files.csv there). It "
          "validates once the TODO values (and the two countries, ISO 3166-1 codes) are filled.", ""]
    L += [f"- {x['name']}: {x['num_images_or_tilt_series']} images -> {x['directory']}" for x in emp["imagesets"]] + [""]
    L += [f"- [ ] `{t['item']}` - {t['hint']}" for t in todo if t["entry"] == "EMPIAR"] + ["",
          "## Files", "", "| repository | slot | file | size | md5 |", "|---|---|---|---|---|"]
    L += [f"| {r['repository']} | {r['slot']} | `{r['path']}`" + (f" ({r['files']} files)" if r.get("files", 1) > 1 else "")
          + f" | {_gb(r['bytes'])} | {r.get('md5', '')} |" for r in rows] + [""]
    return "\n".join(L)


def summary(project: Project, finals: list | None = None) -> dict:
    """The Report page's Deposition section: per final map what is filled (item, value, job) and what is left, the
    EMPIAR image sets; nothing written, no checksum."""
    b = build(project, finals, sizes=False)
    out = []
    for e in b["entries"]:
        blk, info = e["block"], e["info"]
        left = [dict(item=i, label=_label(i), hint=HINTS.get(i, "")) for i in _left(blk)]
        left += [dict(item="note", label="note", hint=n) for n in info["notes"]]
        fl = info["files"]
        out.append(dict(map=info["map"].name, model=info["model"].name if info["model"] is not None else "",
                        resolution_a=info["resolution"],
                        filled=[dict(item=i, label=_label(i), value=str(v), src=s) for i, v, s in blk.filled()],
                        left=left, files={k: bool(v) for k, v in fl.items()}, fsc=bool(info["fsc"])))
    return dict(entries=out, empiar=[dict(name=x["name"], n=x["num_images_or_tilt_series"], directory=x["directory"])
                                     for x in b["empiar"]["imagesets"]],
                empiar_left=len(placeholders(b["empiar"])))


def zip_folder(project: Project, finals: list | None = None, md5: bool = True) -> str:
    """write(), then report/deposition_<project>.zip of the folder; returns its path."""
    import zipfile
    r = write(project, finals, md5=md5)
    out = os.path.join(project.root, "report", f"deposition_{os.path.basename(project.root.rstrip('/'))}.zip")
    tmp = f"{out}.{os.getpid()}.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in r["files"]:
            z.write(p, os.path.join("deposition", os.path.basename(p)))
    pathmap.replace(tmp, out)
    return out


def cli(argv=None) -> int:
    """celeris deposit PROJECT [--jobs 12,15] [--out DIR] [--no-md5]"""
    import argparse
    ap = argparse.ArgumentParser(prog="celeris deposit", description="EMDB (OneDep) and EMPIAR deposition files of "
                                 "the project's final jobs, in <project>/report/deposition (celeris/deposition.py)")
    ap.add_argument("project")
    ap.add_argument("--jobs", default="", help="final job numbers (comma-separated; default: every job marked final)")
    ap.add_argument("--out", default="", help="folder to write into (default <project>/report/deposition)")
    ap.add_argument("--no-md5", action="store_true", help="skip the checksums of the maps")
    a = ap.parse_args(argv)
    prj = Project(os.path.abspath(a.project))
    jobs = [int(x) for x in a.jobs.replace(" ", "").split(",") if x.isdigit()] or None
    try:
        r = write(prj, jobs, out_dir=a.out or None, md5=not a.no_md5)
    except ValueError as e:
        print(e)
        return 2
    print(f"wrote {len(r['files'])} files in {r['dir']}")
    for e in r["entries"]:
        print(f"  {e['map']}: {len(e['filled'])} values filled, {len(e['left'])} left")
    print(f"  EMPIAR: {len(r['empiar']['imagesets'])} image sets, {len(r['empiar']['placeholders'])} placeholders left")
    print(f"  checklist: {os.path.join(r['dir'], 'README.md')}")
    return 0
