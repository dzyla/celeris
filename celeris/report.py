# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Publication report of a project: the jobs marked final (Project.mark_final) and every job they were made from.

`report_data` is what the dashboard's Report page (web/report.js, /api/project/report/data) draws: the final results
(key numbers, FSC curve, an existing map picture, the half-set record), the processing route (one row per job in the
order they ran, lanes for the graph, counts in / out, run time, chosen settings and every setting), a "Table 1" of data
collection, processing and model refinement / validation (EMDB / wwPDB style, filled only from values the project
holds: a missing one stays missing), the methods as numbered paragraphs with their references (citations.for_jobs)
and a short summary paragraph. Only catalog rows, summaries and a few small files are read: nothing is computed.

`project_report` writes the same to <project>/report/: flowchart.svg / .png (light or dark: `theme`), methods.md,
settings.csv (every setting of every job in the chain), table1.csv / table1.md, references.bib; `bundle` zips them
with report.pdf and the EMDB / EMPIAR deposition files (deposition.py, report/deposition/).

    from celeris.report import project_report, report_data
    r = project_report(Project(root))          # {"flowchart": ..., "methods": ..., "settings": ..., "table1": ...}
    d = report_data(Project(root))             # the page's data
"""
from __future__ import annotations

import csv
import dataclasses
import datetime
import functools
import io
import json
import os
import re
import zipfile

from . import pathmap
from . import citations
from .notes import notes_only, warnings_only
from .project import Job, Project, class_table, _version as _raw_version
from .validation import HEADLINE, NOT_ASSESSED, headline, report_line, steps_text


@functools.lru_cache(maxsize=1)
def _version() -> str:
    """'0.4.1 (git abc1234)', or 'git abc1234' when the package version is unknown."""
    v = _raw_version().split()
    if len(v) == 2 and v[0] in ("?", ""):
        return f"(git {v[1]})"
    return f"{v[0]} (git {v[1]})" if len(v) == 2 else " ".join(v)

# job parameters that are bookkeeping, not settings
_INTERNAL = {"run_pid", "run_host", "run_proc", "run_started", "requested_by", "settings_version", "gpus", "seed",
             "figures"}
# parameters that name another job (shown as the arrow when it is an input)
_REFS = {"micrographs", "picks", "particles", "poses", "reference", "class2d", "refine", "map", "maps", "modes3d",
         "recenter", "mask_job"}
# settings worth showing even at their default (what a reader needs to repeat the step)
_ALWAYS = dict(MotionCtf=("apix", "bin", "dose_total", "kv", "cs_mm", "patch_ctf"), Pick=("diameter_a",),
               Extract=("src_box", "box", "box_a", "particle_a", "recenter"), Class2D=("n_classes", "diameter_a"),
               InitialModel=("sym", "n_models"), Refine3D=("sym", "local_reg", "mask"), HeteroRefine=("sym", "references"),
               Class3D=("n_classes", "sym", "res_a"), Sharpen=("b_factor", "mask"), Select=("classes",),
               LocalRefine=("sym", "fulcrum", "max_angle_deg", "max_shift_a", "prior"),
               Modes3D=("n_modes", "filter_res_a"), MaskCreate=(), ImportMap=("path", "emdb_id", "apix", "sym"),
               SubParticles=("group", "vectors", "diameter_a", "box", "source", "subtract", "height_defocus",
                             "height_sign", "local_sym"))
_SENTENCE = dict(
    Import="Movies were imported",
    MotionCtf="Beam-induced motion was corrected (whole-frame and patch motion, dose weighting) and the CTF fitted per "
              "micrograph",
    Curate="Micrographs were curated",          # (+ the statistics it limited: _curate_sentence)
    Pick="Particles were picked",
    Extract="Particles were extracted",
    Class2D="Particles were classified in 2D (maximum likelihood)",
    Select="2D classes were selected",
    InitialModel="An initial 3D model was computed ab initio from the selected 2D classes and their particles, or (start "
                 "particles) from a random map by stochastic projection matching on the particles",
    # (neutral: whether the half sets stayed independent is the job's half-set record, said after its results -
    # "gold-standard" here stood also before a record that says unknown or compromised)
    Refine3D="The particles were refined in 3D in two half sets",
    HeteroRefine="Particles were sorted by heterogeneous refinement",
    Class3D="Particles were classified in 3D without alignment",
    Polish="Particles were polished (per-particle motion, per-frame dose weights)",
    CtfRefine="Per-particle defocus was refined against each particle's own half map",
    Sharpen="The map was sharpened and its resolution measured (corrected masked FSC 0.143)",
    DensityModify="The map was improved by density modification of each half map (solvent flattening, a density "
                  "histogram prior, maximum-likelihood recombination), cross-validated against the other half map",
    HelicalSearch="The helical symmetry (rise, twist, point group about the axis) was found from the map's cylindrical "
                  "autocorrelation, and the map symmetrised with it",
    HelicalSymmetry="Candidate helical symmetries (rise, twist, point group about the axis) were listed from the layer "
                    "lines of the filament segments' power spectra, a scan of their 2D class averages and / or the "
                    "map's cylindrical autocorrelation",   # (+ ", and one was chosen" when one was: paragraph_parts)
    MaskCreate="A solvent mask was made",
    FitModel="The atomic model was fitted into the map as a rigid body: an exhaustive search over rotations with FFT "
             "translation search (local correlation), refined by correlation about the mean in the model map's "
             "envelope, both hands of the map compared",
    ModelFromSequence="An atomic model was built from the sample's sequences: predicted structures of the AlphaFold "
                      "Protein Structure Database were found for each sequence, residues with pLDDT below the threshold "
                      "removed and the rest split into rigid domains by graph clustering of the predicted aligned "
                      "error; the domains were placed in the map by exhaustive rotational and FFT translational "
                      "searches, the most significant placement first with the explained density removed before the "
                      "next, joined into chains by their sequence links and refined together as rigid bodies",
    Structor="An atomic model was built from the map with Structor: C-alpha positions, backbone directions and residue "
             "types were predicted per voxel by a three-dimensional U-Net, the C-alphas linked into chains by a learnt "
             "linker and a minimum-cost matching, the sequences threaded onto the chains by profile alignment (or "
             "no sequence given: residue names predicted), the backbone built from ideal peptide geometry, side chains "
             "placed from a rotamer library where the half maps supported them, and the model refined in real space",
    RefineModel="The atomic model was refined against the map in real space on the GPU: the map value at the atoms (atom-centred, Z "
                "weighted) on a blur cascade with a whole-model map weight, bond, angle, torsion, chirality and planarity restraints (measured in PDB entries for proteins, RNA, AMP, ADP and bacteriochlorophyll a; geostd's for other monomers) "
                "with their links, Top8000 Ramachandran and rotamer terms, nonbonded contacts with riding hydrogens, then one bounded B per "
                "residue",
    ModelValidate="The model was validated against the map (map-model FSC, CC_mask / CC_volume / CC_peaks, Q-scores, "
                  "Ramachandran regions, bond geometry, clashes)",
    ModelMap="A map was computed from the atomic model (five-Gaussian electron scattering factors, low-passed)",
    Projections="2D projections of the map were computed (Fourier central slices, RELION Euler angles)",
    Interfaces="The interfaces of the atomic model were analysed as PISA does (fastPISA's definitions and constants: "
               "buried surface area, solvation energy, P-value, hydrogen bonds, salt bridges), with COCOMAPS 2.0 "
               "interaction classes",
    LigandReport="Each bound ligand was assessed against the map and its half maps: local resolution and corrected "
                 "masked FSC in a pocket mask, Q-scores against the Q expected at the local resolution, CC_mask, atom "
                 "inclusion at the contour, and density in the half maps not explained by the rest of the model "
                 "(an omit test with the protein model subtracted), with a verdict from stated thresholds",
    UnexplainedDensity="Density not explained by the atomic model was located in a difference map (the map minus the model map, five-Gaussian scattering factors, each resolution band given the map's power less the noise's in the model mask, low-passed to the local resolution, the median difference at each distance from the model subtracted) in units of the half maps' noise; blobs were found in each half map alone and confirmed on the other half",
    ImportMap="A map was imported",
    MapScore="Particles were scored against the map and phase-randomised controls",
    Subtract="Signal outside the region of interest was subtracted",
    LocalRefine="The region of interest was refined locally (rotations about a fulcrum, limited searches with Gaussian "
                "priors on the change of pose)",
    SymExpand="Poses were symmetry-expanded",
    SubParticles="Each symmetry copy of the region of interest was cut out as a sub-particle with its own pose, the rest "
                 "of the particle subtracted and its defocus corrected for its height along the beam (localized "
                 "reconstruction, Ilca et al. 2015), and reconstructed",
    Modes3D="Modes of variability were computed at fixed poses",
    ModeMaps="Maps of the variation along the modes were made",      # (job_sentence: by kind)
    ReviewPicks="The picks were reviewed by hand (picks removed, restored or added, micrographs rejected)",
    ManualPick="Particles were picked by hand, alone or with templates made of the hand picks",
    DeepPick="Particles were picked by a convolutional network (U-Net) that scores every pixel",
    TemplateMatch="Particles were located by high-resolution 2D template matching with CTF-modulated projections of the "
                  "map over orientations and defocus planes",
    FilamentPick="Filaments were traced by hand and cut into overlapping segments",
    FilamentNet="Filaments were traced by a convolutional network and cut into overlapping segments",
    ImportParticles="Particles were imported with their CTF parameters",
    ImportMicrographs="Micrographs were imported with their CTF parameters",
    Reconstruct="A map was reconstructed from the particles at fixed poses, one half map per half set",
    RebalanceViews="Particles were removed from over-represented views to even out the view distribution",
    Sieve="Particles with the lowest high-resolution agreement with the map were removed in rounds, each half set scored against its own data",
    ParticleSets="Particle sets were joined, split or filtered",
    ClassAverages="Class averages were computed again from the 2D alignments",
    MultiBody="The bodies were refined locally on particle images with the other bodies' projections subtracted",
    VolumeTools="The map was transformed (resampled, aligned, shifted, filtered or combined)",
    ParticleCurve="Resolution against particle number was measured from nested random subsets (Rosenthal-Henderson "
                  "B-factor)",
    Starred="Starred micrographs were collected",
    MicrographSubset="A subset of the micrographs was selected",
    ExportParticles="Particles were exported with their poses")


# job-type categories (colour in the page and the figure): web/dash.js KIND / KIND_OF_GROUP
_KIND_GROUP = {"Movies & micrographs": "mic", "Particles": "ptc", "2D": "d2", "3D": "d3", "Particle corrections": "d3",
               "Variability": "d3", "Maps": "map", "Atomic models": "map", "Tomography": "d3"}
_KIND = dict(MapScore="map", ExportPicks="ptc", Subtract="d3", SymExpand="d3", TomoImport="mic", TomoMotionCtf="mic",
             TomoAlign="mic", TomoPick="ptc", TomoExtract="ptc")
KIND_NAMES = dict(mic="Micrographs", ptc="Particles", d2="2D classes", d3="3D", map="Maps & models", x="Other")
MODEL_TYPES = ("RefineModel", "ModelValidate", "FitModel", "ModelFromSequence", "Structor")          # their summaries hold model statistics
# the secondary regularised-halves FSC (fscset.regularised_fsc: summary key resolution_regularised_a)
REGULARISED_DEF = ("secondary, not the resolution: FSC 0.143 of the half maps after each was locally regularised from "
                   "its own statistics, same mask and correction")
_MAP_FROM = ("Sharpen", "DensityModify")                             # map jobs whose particles are their refinement's


def kind_of(job_type: str) -> str:
    if job_type in _KIND:
        return _KIND[job_type]
    from .uimeta import GROUPS
    for g, ts in GROUPS:
        if job_type in ts:
            return _KIND_GROUP.get(g, "x")
    return "x"


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _settings_class(job_type: str):
    from .jobs import registry
    reg = registry()
    if job_type in reg:
        return reg[job_type].settings
    from . import pipeline as pl
    cls = dict(MotionCtf=pl.MotionSettings, Pick=pl.PickSettings, Extract=pl.ExtractSettings).get(job_type)
    if cls is None:                     # the other movie jobs (Import, ManualPick, ...): without their class every
        try:                            # parameter counted as a changed setting, the job's bookkeeping too - the
            from .moviejobs import movie_registry         # methods read "Import: ... Fsc bridge rule 2; Fsc leakage 2"
            spec = movie_registry().get(job_type)
            cls = spec.settings if spec is not None else None
        except Exception:               # noqa: BLE001 - a report is never stopped over a form's metadata
            cls = None
    return cls


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return ", ".join(_fmt(x) for x in v) if len(v) <= 12 else f"list of {len(v)}"
    return str(v)


def _field(job_type: str, key: str) -> dict:
    """uimeta's plain words for one setting ({} when it has none)."""
    from .uimeta import TYPES
    return (TYPES.get(job_type) or {}).get("fields", {}).get(key) or {}


def setting_label(job_type: str, key: str) -> str:
    from .uimeta import _label
    return _field(job_type, key).get("label") or _label(key)


def setting_text(job_type: str, key: str, v) -> str:
    """A setting's value as a reader wants it: on / off, a choice's short label, a file's name, numbers as %g."""
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, str):
        for c in _field(job_type, key).get("choices") or ():
            if isinstance(c, (list, tuple)) and len(c) == 2 and str(c[0]) == v and len(str(c[1])) <= 32:
                return str(c[1])
        if "/" in v and len(v) > 24:                         # a path: its file name (settings.csv has all of it)
            return os.path.basename(v.rstrip("/")) or v
    if isinstance(v, dict):
        return json.dumps(v)[:60]
    return _fmt(v)


def job_settings(job: Job) -> tuple[dict, dict]:
    """(settings that differ from the defaults or are always shown, all settings) of a job; inputs (job numbers) and
    bookkeeping left out."""
    cls = _settings_class(job.type)
    ins = set(job.inputs)
    params = {}
    for k, v in job.params.items():
        if k in _INTERNAL or k.startswith(("run_", "threshold_", "live_", "cluster_")):
            continue
        is_ref = k in _REFS or bool(_field(job.type, k).get("job_types"))
        if is_ref and isinstance(v, int) and not isinstance(v, bool):
            if v in ins or not v:
                continue
            v = f"job {v:03d}"
        params[k] = v
    if cls is None:
        return params, params
    defaults = {f.name: (f.default if f.default is not dataclasses.MISSING else
                         f.default_factory() if f.default_factory is not dataclasses.MISSING else None)
                for f in dataclasses.fields(cls)}
    always = _ALWAYS.get(job.type, ())
    shown = {}
    for k in sorted(params, key=lambda k: (k not in always, always.index(k) if k in always else 0)):
        v = params[k]
        d = defaults.get(k, None)
        same = (list(v) == list(d)) if isinstance(v, (list, tuple)) and isinstance(d, (list, tuple)) else v == d
        if (k in always and v not in (0, "", None, ())) or (k in defaults and not same):   # other derived values: csv
            shown[k] = v
    return shown, params


def setting_rows(job: Job) -> list[dict]:
    """Every setting of a job as {key, label, value (text), changed}: the shown ones (job_settings) first."""
    shown, full = job_settings(job)
    rows = [dict(key=k, label=setting_label(job.type, k), value=setting_text(job.type, k, v), changed=k in shown)
            for k, v in full.items()]
    order = {k: i for i, k in enumerate(shown)}
    return sorted(rows, key=lambda r: (not r["changed"], order.get(r["key"], 0)))


def chain(project: Project, finals: list[int]) -> list[Job]:
    """The final jobs and every job they were made from, in the order they were made."""
    ids = set()
    for f in finals:
        for name in project.lineage(f):
            ids.add(project.job(name).id)
    return [project.job(i) for i in sorted(ids)]


def lanes(jobs: list[Job]) -> tuple[dict[int, int], int]:
    """The flow's lanes, oldest job on top (web/dash.js flowRail turned over): a job holds its lane from its row down
    to its last child's row; a job whose lane ends at its own input continues it straight. (lane per id, lanes)."""
    row = {j.id: r for r, j in enumerate(jobs)}
    kids: dict[int, list[int]] = {j.id: [] for j in jobs}
    for j in jobs:
        for i in j.inputs:
            if i in kids:
                kids[i].append(j.id)
    span = {j.id: (row[j.id], max([row[k] for k in kids[j.id]], default=row[j.id])) for j in jobs}
    lane, ends = {}, []                                    # ends[l] = (last row used, its job)
    for j in sorted(jobs, key=lambda j: (span[j.id][0], row[j.id])):
        s, e = span[j.id]
        free = [l for l, (end, who) in enumerate(ends) if end < s or (end == s and who in j.inputs)]
        cont = [l for l in free if ends[l][1] in j.inputs]  # straight on from an input, else the leftmost free lane
        l = (cont or free or [len(ends)])[0]
        if l == len(ends):
            ends.append((e, j.id))
        ends[l] = (e, j.id)
        lane[j.id] = l
    return lane, max(1, len(ends))


def _class_res(r: dict):
    """A class row's resolution: corrected solvent-masked FSC, else the refinement's."""
    return r.get("resolution_solvent_mask_a") or r.get("resolution_a")


def _with_defaults(j: Job) -> dict:
    """A job's parameters with its settings at their defaults where it stores none (citations.keys_for reads them)."""
    cls = _settings_class(j.type)
    out = {}
    for f in (dataclasses.fields(cls) if cls is not None else ()):
        if f.default is not dataclasses.MISSING:
            out[f.name] = f.default
        elif f.default_factory is not dataclasses.MISSING:
            out[f.name] = f.default_factory()
    out.update(getattr(cls, "STORED_ONLY", None) or {})   # (not stored: what it meant then - jobspec.settings_as_stored)
    return {**out, **dict(j.params)}


def _map_resolution(j: Job, s: dict):
    """A recorded measurement; legacy Sharpen overrides recorded only the filter cutoff."""
    measured = _num(s.get("fsc_resolution_a")) or _num(s.get("resolution_solvent_mask_a"))
    if measured is not None:
        return measured
    if j.type == "Sharpen" and j.params.get("resolution_a"):
        return None
    return _num(s.get("resolution_a"))


def _result_phrases(j: Job, s: dict) -> list[str]:
    res = []
    if (j.params or {}).get("made_by"):           # a record another job made: its time is part of that job's
        s = {k: v for k, v in s.items() if k != "seconds"}
    for k, label, unit in (("movies", "movies", ""), ("micrographs", "micrographs", ""),
                           ("picks", "picks", ""), ("particles", "particles", ""), ("particles_used", "particles in the reconstruction", ""),
                           ("resolution_solvent_mask_a", "resolution (corrected masked FSC 0.143)", " Å"),
                           ("resolution_unmasked_a", "unmasked", " Å"),
                           ("resolution_regularised_a", f"regularised halves ({REGULARISED_DEF})", " Å"),
                           ("b_factor", "B-factor", " Å²"),
                           ("seconds", "run time", " s")):
        v = s.get(k)
        if v is not None and not isinstance(v, (list, dict)):
            curve = ("loose-mask FSC 0.143: the corrected curve rose above it (mask leak guard)"
                     if s.get("resolution_curve") == "loose" else "corrected masked FSC 0.143")   # SubtomoRefine's guard
            if k == "resolution_solvent_mask_a":
                label = f"resolution ({curve})"
            if k == "resolution_solvent_mask_a" and s.get("resolution_not_a_test"):    # InitialModel: halves share the start
                label = f"resolution ({curve}; {s['resolution_not_a_test']})"
            fb_ = s.get("fsc_dip") if isinstance(s.get("fsc_dip"), dict) else {}
            if k == "resolution_solvent_mask_a" and fb_.get("source") == "unmasked":   # FSC bridge rule 2's fallback
                label = ("resolution (unmasked FSC 0.143: the mask is too tight for the mask correction"
                         + (f"; masked corrected {_fmt(fb_['resolution_masked_corrected_a'])} Å, secondary"
                            if fb_.get("resolution_masked_corrected_a") else "") + ")")
            res.append(f"{label} {f'{v:,}' if isinstance(v, int) and not isinstance(v, bool) else _fmt(v)}{unit}")
    if j.type == "Sharpen" and s.get("resolution_a"):
        measurement = _map_resolution(j, s)
        if measurement is not None:
            fbs_ = s.get("fsc_dip") if isinstance(s.get("fsc_dip"), dict) else {}
            if fbs_.get("source") == "unmasked":       # FSC bridge rule 2's fallback (fsc_dip)
                fbk_ = fbs_.get("fallback") or "no mask"
                res.insert(0, f"resolution {measurement} Å ("
                           + ("unmasked FSC" if fbk_ == "no mask" else f"FSC in {fbk_}")
                           + " 0.143: the mask is too tight for the mask correction"
                           + (f"; masked corrected {_fmt(fbs_['resolution_masked_corrected_a'])} Å, secondary"
                              if fbs_.get("resolution_masked_corrected_a") else "") + ")")
            else:
                res.insert(0, f"resolution {measurement} Å (corrected masked FSC 0.143)")
        else:
            res.append(f"legacy applied low-pass {s['resolution_a']} Å; FSC resolution not recorded separately")
        if s.get("applied_lowpass_a") is not None:
            res.append(f"applied low-pass {s['applied_lowpass_a']} Å")
    if j.type == "DensityModify" and s.get("resolution_a"):
        res.insert(0, f"resolution {s.get('resolution_input_a')} -> {s['resolution_a']} Å (cross-validated half-map "
                      f"FSC 0.143: each modified half against the other, unmodified half)")
    cp_ = s.get("copies") if j.type == "StatePathway" else None
    if isinstance(cp_, dict) and cp_.get("rows"):     # a landscape over symmetry copies (a SymExpand's poses)
        res.insert(0, f"landscape over {cp_['rows']:,} symmetry copies ({cp_.get('group', '?')}) of "
                      f"{cp_.get('particles', 0):,} particles, one point per copy; the copies of one particle are not "
                      f"independent (one half set per particle, resampled together in the bootstrap over micrographs)"
                      + ("; the variability mask was not focused on one subunit (it overlaps its symmetry-rotated "
                         f"copies by {cp_['mask_overlap']})" if cp_.get("focused") is False else ""))
    if j.type == "HelicalSearch" and s.get("rise_a"):
        res.insert(0, f"helical symmetry: rise {s['rise_a']} Å, twist {s['twist_deg']}° ({s.get('helical_sym', 'C1')}, "
                      f"{s.get('handedness', '')}-handed)")
    if j.type == "HelicalSymmetry":
        c = s.get("chosen") if isinstance(s.get("chosen"), dict) else None
        if c and c.get("rise_a"):
            res.insert(0, f"helical symmetry chosen: rise {c['rise_a']} Å, twist {c['twist_deg']}° ({c.get('sym', 'C1')})")
        elif s.get("rise_a"):
            ms = s.get("map_search") or {}
            res.insert(0, f"helical symmetry: rise {s['rise_a']} Å, twist {s['twist_deg']}° "
                          f"({s.get('helical_sym', 'C1')}, {ms.get('handedness', '')}-handed)")
    if j.type in MODEL_TYPES:
        for k, label, unit in (("map_model_masked_0.5_a", "map-model FSC 0.5 (masked)", " Å"), ("cc_mask", "CC_mask", ""),
                               ("q_mean", "mean Q-score", ""), ("rama_favoured_pct", "Ramachandran favoured", " %"),
                               _clash_key(s) + ("",)):
            if _num(s.get(k)) is not None:
                res.append(f"{label} {_fmt(s[k])}{unit}")
    table = class_table(s)
    if table:                                         # several 3D classes: each class's size and resolution
        res.append(f"{len(table)} classes: " + "; ".join(
            f"class {r['cls']} {_fmt(r.get('particles') or 0)} particles"
            + (f" ({_fmt(r['share'] * 100)} %)" if isinstance(r.get("share"), (int, float)) else "")
            + (f", {_fmt(_class_res(r))} Å" if _class_res(r) else "") for r in table))
    sh = s.get("sharpened")
    if isinstance(sh, dict) and sh.get("resolution_a"):
        res.append(f"sharpened in the job: {sh['resolution_a']} Å, B {sh.get('b_factor')} Å²")
    return res


def paragraph_parts(project: Project, j: Job, n: int, ref_num: dict | None = None) -> dict:
    """One step of the methods: {n, id, name, type, title, inputs, sentence, refs, settings [[label, value]], results,
    validation} (methods.md and the Report page both read it)."""
    from .uimeta import display_name
    s = project.summary_of(j)
    shown, _ = job_settings(j)
    try:                                              # the methods it rests on: numbers of the References list
        nums = sorted({ref_num[k] for k in citations.keys_for(j.type, _with_defaults(j)) if k in ref_num}) \
            if ref_num else []
    except ValueError:
        nums = []
    sentence = _curate_sentence(s) if j.type == "Curate" else job_sentence(j, s) or display_name(j.type)
    if j.type == "HelicalSymmetry" and isinstance(s.get("chosen"), dict) and s["chosen"].get("rise_a"):
        sentence += ", and one was chosen"
    results = _result_phrases(j, s)
    mf = _mirrored_fit(project, j) if j.type in MODEL_TYPES else None
    if mf is not None:
        results.insert(0, "compared with the MIRRORED map (the map as written has the other hand"
                       + ("" if mf.id == j.id else f"; fit {mf.id:03d}") + ")")
    return dict(n=n, id=j.id, name=j.name, type=j.type, title=display_name(j.type), label=j.label,
                inputs=[f"{project.job(i).id:03d}" for i in j.inputs], sentence=sentence,
                refs=nums, settings=[[setting_label(j.type, k), setting_text(j.type, k, v)] for k, v in shown.items()],
                results=results, validation=report_line(s))


def imported_micrographs(j: Job) -> bool:
    """A MotionCtf / Import job that stands for micrographs or particles brought in from elsewhere (ImportMicrographs:
    from_micrographs / micrographs_of; ImportParticles: imported / particles_from): no movie was read, no motion
    corrected here."""
    p = j.params or {}
    if j.type == "Import":
        return bool(p.get("micrographs_of") or p.get("particles_from"))
    return j.type == "MotionCtf" and bool(p.get("from_micrographs") or p.get("imported"))


# the particles a ModeMaps group needs for a reconstruction (both half sets represented too): modes.MIN_GROUP on
# particles, tomo_modes.MIN_GROUP on tilt stacks (not imported: both load torch)
_GROUP_MIN = dict(spa=20, tomo=2)


def job_sentence(j: Job, s: dict | None = None) -> str:
    """The methods' sentence of a job: _SENTENCE by type, except for the jobs that stand for imported data (the
    Import, MotionCtf and Extract jobs ImportMicrographs / ImportParticles make: "Beam-induced motion was corrected"
    was said of micrographs whose movies were never read), a CTF refit and a MotionCtf without a CTF."""
    p = j.params or {}
    if j.type == "Import" and p.get("micrographs_of"):
        return "Motion-corrected micrographs were imported (their movies were not processed here)"
    if j.type == "Import" and p.get("particles_from"):
        return "The micrographs of the imported particles were registered"
    if j.type == "MotionCtf" and p.get("from_micrographs"):
        src = str(p.get("ctf_source") or "fit")
        ctf = ("the CTF parameters of each micrograph were taken from the imported CTF file" if src in ("cryosparc", "relion")
               else "no CTF was fitted" if src == "none" or str(p.get("ctf") or "") == "none"
               else "the CTF was fitted per micrograph")
        return f"No motion correction was done here (the micrographs were imported); {ctf}"
    if j.type == "MotionCtf" and p.get("imported"):  # (ImportParticles; ImportMicrographs' in-place ones: above)
        return "The micrographs' CTF parameters were taken from the imported particles (no motion correction or CTF fit here)"
    if j.type == "MotionCtf" and p.get("refit_from"):
        return "The CTF was fitted again per micrograph on the motion-corrected micrographs"
    if j.type == "MotionCtf" and str(p.get("ctf") or "") == "none":
        return "Beam-induced motion was corrected (whole-frame and patch motion, dose weighting); no CTF was fitted"
    if j.type == "Extract" and p.get("imported"):
        return "The particle images were taken from the imported particle stacks"
    if j.type == "ClassAverages" and p.get("poses_from"):         # (classavg._poses_job: view bins of 3D poses)
        return ("Particle images were averaged by viewing direction: their 3D poses binned into view bins, each "
                "bin's images aligned in-plane at their poses")
    if j.type == "ModeMaps":                     # series / path: frames made from the mean and modes, no images read
        kind = str(p.get("kind") or "")
        if kind in ("series", "path"):
            return ("Maps along the modes were computed from the mean map and the modes" + (
                " along a path through the modes' coordinates" if kind == "path" else "") + " (no reconstruction)")
        if kind in ("bins", "clusters"):
            tab = (s or {}).get("class_table") or []          # (s: its summary; groups without a map have no resolution)
            done = sum(1 for r in tab if r.get("resolution_a") is not None)
            m = _GROUP_MIN["tomo" if (s or {}).get("tomo") else "spa"]     # (a tilt-stack run's summary has `tomo`)
            need = (f"{m} or more particles, from both half sets" if m > 2 else "particles in both half sets")
            how = ("each group was reconstructed" if not tab or done == len(tab) else
                   f"no group was reconstructed (none had {need})" if not done else
                   f"the {done} of {len(tab)} groups with {need} were reconstructed")
            return ("Particles were grouped " + ("in bins of equal size along a mode's coordinate" if kind == "bins"
                                                 else "by clusters of their coordinates along the modes")
                    + f", and {how}" + (" at fixed poses, one half map per half set" if done or not tab else ""))
    return _SENTENCE.get(j.type, "")


_CURATE_WORDS = dict(ctf_fit_a="CTF fit resolution", defocus_a="defocus", astigmatism_a="astigmatism",
                     ctf_score="CTF fit score", ctf_rings="Thon rings", ctf_tilt_deg="ice tilt", drift_a="drift",
                     phase_shift_deg="phase shift", local_rms_a="local motion", ice_a="ice thickness", ice_ring="water ring")


def _curate_sentence(summary: dict) -> str:
    """"Micrographs were curated by CTF fit resolution and defocus" - the statistics the job limited (its summary's
    limits), with the flagged ones named apart (curate.FLAGS: kept)."""
    lim = summary.get("limits") if isinstance(summary.get("limits"), dict) else {}
    used = [w for c, w in _CURATE_WORDS.items() if any(x is not None for x in (lim.get(c) or [None, None]))]
    text = _SENTENCE["Curate"] + (f" by {', '.join(used[:-1]) + ' and ' + used[-1] if len(used) > 1 else used[0]}"
                                  if used else "")
    flagged = [_CURATE_WORDS.get(c, c) for c in (summary.get("flagged") or {})]
    if flagged:
        text += f"; micrographs flagged for {' and '.join(flagged)} were kept"
    return text


def paragraph_markdown(p: dict) -> str:
    """methods.md's paragraph of one step (paragraph_parts)."""
    from_ = ", ".join(p["inputs"])
    text = f"**{p['n']}. {p['title']} ({p['type']}, job {p['id']:03d}{', from ' + from_ if from_ else ''}).** {p['sentence']}"
    if p["refs"]:
        text += " [" + ", ".join(map(str, p["refs"])) + "]"
    text += "." if not p["settings"] else ". Settings: " + "; ".join(f"{a} {b}" for a, b in p["settings"]) + "."
    if p["results"]:
        text += " Result: " + ", ".join(p["results"]) + "."
    if p["validation"]:                               # (a job without a record: nothing, no claim)
        text += " " + p["validation"]
    return text


def _paragraph(project: Project, j: Job, n: int, ref_num: dict | None = None) -> str:
    return paragraph_markdown(paragraph_parts(project, j, n, ref_num))


# ------------------------------------------------------------------------------------------------- final results
def _map_source(project: Project, j: Job) -> Job:
    """The refinement behind a Sharpen / DensityModify job (its particles, symmetry, poses); the job itself otherwise."""
    if j.type in _MAP_FROM:
        ref = j.params.get("refine") or (j.inputs[0] if j.inputs else None)
        try:
            return project.job(ref) if ref else j
        except (KeyError, ValueError):
            return j
    return j


def _model_map(project: Project, j: Job) -> Job | None:
    """The map job a model job was fitted / refined / validated against."""
    ref = j.params.get("map") or (j.inputs[0] if j.inputs else None)
    try:
        return project.job(ref) if isinstance(ref, int) and ref else None
    except (KeyError, ValueError):
        return None


def _fsc_curve(project: Project, j: Job, points: int = 90) -> dict | None:
    """The job's main FSC curve (jobs/<name>/data/jNNN_fsc.json), thinned to about `points` points, for a thumbnail."""
    p = os.path.join(j.path, "data", f"j{j.id:03d}_fsc.json")
    try:
        if os.path.getsize(p) > 4e6:
            return None
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        x = d["spatial_frequency_inv_a"]
        curves = d.get("curves") or {}
        y = curves.get(d.get("main_curve") or "corrected") or next(iter(curves.values()))
    except (OSError, ValueError, KeyError, StopIteration, TypeError):
        return None
    n = min(len(x), len(y))
    if n < 3:
        return None
    step = max(1, n // points)
    idx = list(range(0, n, step)) + ([n - 1] if (n - 1) % step else [])
    return dict(x=[round(float(x[i]), 5) for i in idx], y=[round(float(y[i]), 4) if y[i] is not None else None for i in idx],
                resolution_a=d.get("resolution_a"), curve=d.get("main_curve") or "corrected")


def _picture(project: Project, j: Job) -> str:
    """A picture that exists already (e2e.thumb: a map snapshot, a gallery; else the map views figure), or ''."""
    from . import e2e
    for x in (j, _map_source(project, j)):
        p = e2e.thumb(project.root, x.name, x.type, x.data_path, main=e2e.main_map(x))
        if p:
            return p
        f = os.path.join(x.dir, "figures", f"j{x.id:03d}_map_views.png")
        if os.path.exists(project.abs(f)):
            return f
    return ""


def _validation(s: dict) -> dict | None:
    v = s.get("validation")
    if isinstance(v, dict) and v.get("status") in HEADLINE:     # (a carried record names its job: validation.inherited)
        return dict(status=v["status"], headline=headline(v), summary=" ".join(x for x in (v.get("summary", ""),
                                                                                         steps_text(v)) if x),
                    carried_from=v.get("carried_from"))
    sc = s.get("validation_scope")
    if isinstance(sc, dict) and sc.get("assessed") is False:
        return dict(status="not_assessed", headline=NOT_ASSESSED, summary=sc.get("summary", ""))
    return None


CLASH_ALL = "all-atom, hydrogens placed (MolProbity's definition computed by Celeris, not MolProbity's programs)"
CLASH_HEAVY = "heavy atoms only, Celeris (reads far lower than an all-atom clashscore; not MolProbity)"


def _clash_key(s: dict) -> tuple[str, str]:
    """(summary key, words) of the clashscore a model report states: the all-atom one (hydrogens placed; the model
    page's Clashscore) where the validation made it, else the heavy-atom clash score, which reads far lower (the
    beta-galactosidase tutorial map with 6CVM: 0.12 against 3.59 all-atom) and is named as such."""
    if _num(s.get("clashscore")) is not None:
        return "clashscore", "clashscore (all-atom)"
    return "clash_score", "heavy-atom contacts"


def _mirrored_fit(project: Project, model: Job | None) -> Job | None:
    """The fit that placed a model job's model in the MIRRORED map (modelval.mirrored_fit), also behind a validation
    of that model (ModelValidate's model_job): its numbers are against the mirror image of the map job's map."""
    from .modelval import mirrored_fit
    if model is None:
        return None
    try:
        hit = mirrored_fit(project, model)
        if hit is None and model.type == "ModelValidate" and (model.params or {}).get("model_job") not in (None, "", 0):
            hit = mirrored_fit(project, project.job(model.params["model_job"]))
        return hit
    except (KeyError, ValueError, OSError):
        return None


def _model_numbers(s: dict) -> dict:
    keys = ("map_model_masked_0.5_a", "map_model_0.5_a", "cc_mask", "q_mean", "q_expected", "rama_favoured_pct",
            "rama_outliers_pct", "rotamer_outliers_pct", "rama_z_whole", "cbeta_outliers", "clash_score", "clashscore", "bond_rmsd", "angle_rmsd", "bond_rmsz",
            "angle_rmsz", "bond_rmsd_bb", "angle_rmsd_bb", "atoms", "chains", "protein_residues", "waters", "cc", "confidence")
    return {k: s[k] for k in keys if s.get(k) is not None and not isinstance(s.get(k), (list, dict))}


def final_card(project: Project, j: Job, marks: dict) -> dict:
    """A final job's header card: key numbers, an existing picture, the FSC curve, the half-set record, its note."""
    from .uimeta import display_name
    s = project.summary_of(j)
    src = _map_source(project, j)
    ss = project.summary_of(src) if src is not j else s
    sh = s.get("sharpened") if isinstance(s.get("sharpened"), dict) else {}
    out = dict(id=j.id, name=j.name, n=f"{j.id:03d}", type=j.type, title=display_name(j.type), label=j.label,
               status=j.status, kind=kind_of(j.type), note=(marks.get(j.id) or {}).get("note", ""),
               source=src.name if src is not j else "", picture=_picture(project, j),
               warnings=[str(w) for w in warnings_only(s.get("warnings")) if isinstance(w, str)][:4],
               notes=notes_only(s.get("warnings"))[:4])      # (diagnostics.NOTE: shown apart, without the warning mark)
    if j.type in MODEL_TYPES:
        out["model"] = _model_numbers(s)
        m = _model_map(project, j)
        if m is not None:
            out["map_job"] = m.name
            ms = project.summary_of(m)
            out["resolution_a"] = _map_resolution(m, ms)
            out["picture"] = out["picture"] or _picture(project, m)     # (the map the model sits in)
        out["validation"] = None
        return out
    out.update(resolution_a=_map_resolution(j, s),
               resolution_unmasked_a=_num(s.get("resolution_unmasked_a")) or _num(ss.get("resolution_unmasked_a")),
               resolution_regularised_a=_num(s.get("resolution_regularised_a")) or _num(ss.get("resolution_regularised_a")),
               resolution_fsc05_a=_num(s.get("resolution_fsc05_a")) or _num(sh.get("resolution_fsc05_a")),
               particles=_num(ss.get("particles_used")) or _num(ss.get("particles")),
               sym=ss.get("sym") or src.params.get("sym") or "",
               box=_num(s.get("box")) or _num(ss.get("box")), apix=_num(s.get("apix")) or _num(ss.get("apix")),
               b_factor=_num(s.get("b_factor")) if j.type == "Sharpen" else _num(sh.get("b_factor")),
               cfar=_num((s.get("directional_fsc") or {}).get("cfar")) if isinstance(s.get("directional_fsc"), dict) else None,
               classes=len(class_table(s)) or None,
               fsc=_fsc_curve(project, j) or (_fsc_curve(project, src) if src is not j else None),
               validation=_validation(s) or (_validation(ss) if src is not j else None))
    lr = s.get("local_resolution") if isinstance(s.get("local_resolution"), dict) else sh.get("local_resolution")
    if isinstance(lr, dict) and _num(lr.get("median_a")):
        out["local_res"] = dict(median=lr.get("median_a"), p05=lr.get("p05_a"), p95=lr.get("p95_a"))
    return out


# ------------------------------------------------------------------------------------------------- Table 1
def _lineage_jobs(project: Project, j: Job) -> list[Job]:
    return [project.job(n) for n in project.lineage(j.id)]


def _first(jobs, t, last=False):
    hits = [x for x in jobs if x.type == t and x.status == "finished"]
    if not hits:
        return None
    return max(hits, key=lambda x: x.id) if last else min(hits, key=lambda x: x.id)


def _pdb_name(v: str) -> str:
    """'6CVM' from the setting '6CVM' (a PDB id as typed: modelval.is_pdb_id, the rule of fetch); a file - even
    'uploads/models/2025.cif' or a fetched 'models/6cvm.cif' - its file name: only an explicit id names an entry."""
    from .modelval import is_pdb_id
    t = str(v or "").strip()
    if is_pdb_id(t):
        return t.upper()
    b = os.path.basename(t)
    return t if is_pdb_id(b) else b                # (a file named like an id, 'uploads/models/6cvm': its path)


def _model_start(project: Project, m: Job) -> tuple[str, str]:
    """The model a model job started from: (PDB id or file name, job number that names it). A model file another job of
    the project wrote (jobs/041_fitmodel/models/j041_fitted.cif) is followed to that job's own start, so the answer is
    the deposited model it came from where there is one, its file name only when nothing further back names one."""
    seen, todo, first = set(), [m], ("", "")
    while todo:
        x = todo.pop(0)
        if x.id in seen:
            continue
        seen.add(x.id)
        v = x.params.get("model") or (x.params.get("pdb_id") if x.type == "ImportMap" else "")
        if isinstance(v, str) and v.strip():
            name = _pdb_name(v)
            if _is_pdb_id(name):
                return name, f"{x.id:03d}"
            first = first if first[0] else (name, f"{x.id:03d}")
            maker = _maker_job(project, v)
            if maker is not None:
                todo.append(maker)
                continue
            return first
        mj = x.params.get("model_job")
        if isinstance(mj, int) and mj:
            try:
                todo.append(project.job(mj))
            except (KeyError, ValueError):
                pass
    return first


def _is_pdb_id(v: str) -> bool:
    from .modelval import is_pdb_id
    return is_pdb_id(v)


def _maker_job(project: Project, path: str) -> Job | None:
    """The job of this project that wrote a model file (a path in its jobs/<name>/ folder), or None: a file of another
    project or of no job is not followed (its job number would name an unrelated job here)."""
    p = str(path)
    a = os.path.normpath(p if os.path.isabs(p) else os.path.join(project.root, p))
    jobs = os.path.normpath(os.path.join(project.root, "jobs"))
    if not a.startswith(jobs + os.sep):
        return None
    name = os.path.relpath(a, jobs).split(os.sep)[0]
    try:
        j = project.job(name)
    except (KeyError, ValueError):
        return None
    return j if j.name == name else None


def _model_job_for(project: Project, m: Job, finals: list[Job]) -> Job | None:
    """A model job validated against map job m: a final one first, else the newest finished one made from m (or from
    m's refinement when m is a Sharpen / DensityModify)."""
    targets = {m.id, _map_source(project, m).id}
    fin = [f for f in finals if f.type in MODEL_TYPES and (_model_map(project, f) or f).id in targets]
    if fin:
        return max(fin, key=lambda x: (MODEL_TYPES[::-1].index(x.type), x.id))
    try:
        rows = project.jobs()
    except Exception:                                   # noqa: BLE001 - no catalog
        return None
    cands = []
    for r in rows[rows["type"].isin(MODEL_TYPES) & (rows["status"] == "finished")].itertuples():
        x = project.job(int(r.id))
        mm = _model_map(project, x)
        if mm is not None and mm.id in targets:
            cands.append(x)
    return max(cands, key=lambda x: (MODEL_TYPES[::-1].index(x.type), x.id)) if cands else None


def _cell(v, src: Job | None, fmt: str = "", note: str = "") -> dict | None:
    if v is None or v == "" or v == []:
        return None
    if isinstance(v, float) and fmt:
        txt = format(v, fmt)
    elif isinstance(v, int) and not isinstance(v, bool):
        txt = f"{v:,}"
    else:
        txt = str(v)
    return dict(v=txt, src=f"{src.id:03d}" if src is not None else "", note=note)


TABLE1_ROWS = (     # (section, key, label): a row is kept when a column has its value or the row is a standard one
    ("Data collection", "microscope", "Microscope"),
    ("Data collection", "detector", "Detector"),
    ("Data collection", "magnification", "Magnification"),
    ("Data collection", "voltage", "Voltage (kV)"),
    ("Data collection", "dose", "Electron exposure (e⁻/Å²)"),
    ("Data collection", "dose_frame", "Exposure per frame (e⁻/Å²)"),
    ("Data collection", "frames", "Frames per movie"),
    ("Data collection", "defocus", "Defocus range (µm)"),
    ("Data collection", "apix", "Pixel size (Å)"),
    ("Data collection", "movies", "Movies (no.)"),
    ("Data collection", "micrographs", "Micrographs used (no.)"),
    ("Data processing", "sym", "Symmetry imposed"),
    ("Data processing", "initial", "Initial particle images (no.)"),
    ("Data processing", "final", "Final particle images (no.)"),
    ("Data processing", "res", "Map resolution (Å), FSC 0.143"),
    ("Data processing", "res_unmasked", "Map resolution, unmasked (Å)"),
    ("Data processing", "res_regularised", "FSC 0.143 of regularised half maps (Å), secondary"),
    ("Data processing", "res_range", "Map resolution range (Å)"),
    ("Data processing", "map_apix", "Map pixel size (Å) / box (px)"),
    ("Data processing", "b", "Map sharpening B factor (Å²)"),
    ("Data processing", "halves", "Half-set separation"),
    ("Model refinement and validation", "start_model", "Initial model used (PDB code)"),
    ("Model refinement and validation", "model_hand", "Model compared with"),
    ("Model refinement and validation", "model_res", "Model resolution (Å), FSC 0.5 (masked)"),
    ("Model refinement and validation", "cc_mask", "Model-map CC_mask"),
    ("Model refinement and validation", "q", "Q-score (mean)"),
    ("Model refinement and validation", "chains", "Chains"),
    ("Model refinement and validation", "atoms", "Non-hydrogen atoms"),
    ("Model refinement and validation", "residues", "Protein residues"),
    ("Model refinement and validation", "waters", "Waters"),
    ("Model refinement and validation", "bond", "Bond lengths, r.m.s.d. (Å)"),
    ("Model refinement and validation", "angle", "Bond angles, r.m.s.d. (°)"),
    ("Model refinement and validation", "molprobity", "MolProbity score"),
    ("Model refinement and validation", "clash", "Clashscore"),
    ("Model refinement and validation", "rotamer", "Poor rotamers (%)"),
    ("Model refinement and validation", "rama_fav", "Ramachandran favoured (%)"),
    ("Model refinement and validation", "rama_allowed", "Ramachandran allowed (%)"),
    ("Model refinement and validation", "rama_out", "Ramachandran disallowed (%)"),
    ("Model refinement and validation", "rama_z", "Rama-Z (whole)"),
    ("Model refinement and validation", "cbeta", "Cβ outliers (%)"),
)
TABLE1_NOTES = (
    "Values come from the jobs named beside them (hover in the page; source column in table1.csv); an empty cell is "
    "a value the project does not hold.",
    "Map resolution: gold-standard FSC 0.143 between half maps, corrected for the mask (phase randomisation); range = "
    "5th to 95th percentile of the local resolution.",
    "FSC 0.143 of regularised half maps: a secondary number, not the map's resolution - the two half maps each locally "
    "regularised from its own statistics (band by band, region by region; Celeris localreg), then the same corrected "
    "masked FSC in the same mask. Programs that report the FSC of regularised half maps (cryoSPARC non-uniform "
    "refinement) report this kind of number; compare like with like.",
    "Clashscore, Ramachandran and rotamer numbers are Celeris' own (the all-atom clashscore with hydrogens placed "
    "where the validation computed it, else the heavy-atom clash score, which reads far lower: the cell's note says "
    "which; Ramachandran and rotamer classes on the Top8000 percentile tables), not MolProbity's: run MolProbity "
    "before deposition. A MolProbity score is not computed here.",
    "Rama-Z after Sobolev et al. (2020) with Celeris' own reference (697 high-resolution X-ray chains on the Top8000 "
    "class tables), not Phenix's; Cβ outliers deviate >= 0.25 Å from the ideal position. A model refined in Celeris was "
    "restrained against the same Top8000 tables, so its Ramachandran, rotamer and Rama-Z numbers are marked.",
)


def _column(project: Project, m: Job, model: Job | None, sample: dict, marks: dict) -> dict:
    """One column of Table 1: map job m (a final map, or the map a final model was refined into) and its model job."""
    lin = _lineage_jobs(project, m)
    src = _map_source(project, m)
    s, ss = project.summary_of(m), project.summary_of(src)
    sh = s.get("sharpened") if isinstance(s.get("sharpened"), dict) else (
        ss.get("sharpened") if isinstance(ss.get("sharpened"), dict) else {})
    c: dict = {}
    mc = _first(lin, "MotionCtf", last=True)
    imp = _first(lin, "Import")
    col = sample.get("collection") or {}
    if col.get("microscope"):
        c["microscope"] = _cell(col["microscope"], None, note="sample record")
    if col.get("detector"):
        c["detector"] = _cell(col["detector"], None, note="sample record")
    from .ctfrefit import motion_source               # (a CTF refit: the frames its source read)
    no_movies = (mc is not None and imported_micrographs(motion_source(project, mc))) or \
        (imp is not None and imported_micrographs(imp))   # (imported micrographs: their movies' frames are not known)
    if mc is not None:
        p, ms = mc.params, project.summary_of(mc)
        c["voltage"] = _cell(_num(p.get("kv")), mc, "g")
        c["dose"] = _cell(_num(p.get("dose_total")), mc, "g")
        frames = None if no_movies else _num(motion_source(project, mc).params.get("movie_frames")) or \
            _num((project.summary_of(imp) if imp else {}).get("frames"))
        c["frames"] = _cell(int(frames) if frames else None, mc)
        if frames and _num(p.get("dose_total")):
            c["dose_frame"] = _cell(round(p["dose_total"] / frames, 3), mc, "g")
        d = ms.get("defocus_a") if isinstance(ms.get("defocus_a"), dict) else {}
        if _num(d.get("min")) and _num(d.get("max")):
            c["defocus"] = _cell(f"{d['min'] / 1e4:.2f}–{d['max'] / 1e4:.2f}", mc, note="fitted, all micrographs")
        if _num(p.get("apix")):
            c["apix"] = _cell(round(p["apix"] * (_num(p.get("bin")) or 1.0), 4), mc, "g")
        c["micrographs"] = _cell(_num(ms.get("micrographs")), mc)
    if imp is not None and not no_movies:
        c["movies"] = _cell(_num(project.summary_of(imp).get("movies")), imp)
    sets = [x for x in lin if x.type in ("Curate", "MicrographSubset") and x.status == "finished"]
    ends = [x for x in sets if not any(x.name in project.lineage(o.id) for o in sets if o.id != x.id)]
    cur = max(ends, key=lambda x: x.id) if ends else None    # the micrograph set nearest the map (none made from it
    #                                                          in its lineage; not the highest number: one made again)
    key = "set_micrographs" if cur is not None and cur.type == "MicrographSubset" else "accepted"
    if cur is not None and _num(project.summary_of(cur).get(key)) is not None:
        c["micrographs"] = _cell(project.summary_of(cur)[key], cur)
    sym = ss.get("sym") or src.params.get("sym")
    c["sym"] = _cell(sym, src)
    ext = _first(lin, "Extract") or _first(lin, "ImportParticles")
    if ext is not None:
        c["initial"] = _cell(_num(project.summary_of(ext).get("particles")), ext)
    c["final"] = _cell(_num(ss.get("particles_used")) or _num(ss.get("particles")), src)
    res = _map_resolution(m, s)
    c["res"] = _cell(res, m, "g", note="corrected, masked")
    c["res_unmasked"] = _cell(_num(s.get("resolution_unmasked_a")) or _num(ss.get("resolution_unmasked_a")), m, "g")
    rg = _num(s.get("resolution_regularised_a"))
    c["res_regularised"] = _cell(rg if rg is not None else _num(ss.get("resolution_regularised_a")),
                                 m if rg is not None else src, "g", note=REGULARISED_DEF)
    lr = s.get("local_resolution") if isinstance(s.get("local_resolution"), dict) else sh.get("local_resolution")
    if isinstance(lr, dict) and _num(lr.get("p05_a")) and _num(lr.get("p95_a")):
        c["res_range"] = _cell(f"{lr['p05_a']:g}–{lr['p95_a']:g}", m, note="local resolution, 5-95 %")
    apix, box = _num(s.get("apix")) or _num(ss.get("apix")), _num(s.get("box")) or _num(ss.get("box"))
    if apix:
        c["map_apix"] = _cell(f"{apix:g}" + (f" / {int(box)}" if box else ""), m)
    b = _num(s.get("b_factor")) if m.type == "Sharpen" else _num(sh.get("b_factor"))
    c["b"] = _cell(b, m, "g")
    v = _validation(s) or _validation(ss)
    if v:
        vj = m                      # a carried record: the job whose record it is
        if v.get("carried_from"):
            try:
                vj = project.job(v["carried_from"])
            except KeyError:
                pass
        c["halves"] = _cell(v["headline"].replace("Half sets ", "").replace("Half-set separation ", ""), vj,
                            note=v.get("summary", ""))
    if model is not None:
        ms = project.summary_of(model)
        start, sj = _model_start(project, model)
        if start:
            c["start_model"] = dict(v=start, src=sj, note="")
        c["model_res"] = _cell(_num(ms.get("map_model_masked_0.5_a")) or _num(ms.get("map_model_0.5_a")), model, "g")
        c["cc_mask"] = _cell(_num(ms.get("cc_mask")), model, ".2f")
        c["q"] = _cell(_num(ms.get("q_mean")), model, ".2f",
                       note=f"expected at this resolution {ms['q_expected']:.2f}" if _num(ms.get("q_expected")) else "")
        for k, key in (("chains", "chains"), ("residues", "protein_residues"), ("waters", "waters")):
            c[k] = _cell(_num(ms.get(key)), model)
        if _num(ms.get("heavy_atoms")) is not None:
            c["atoms"] = _cell(_num(ms["heavy_atoms"]), model)
        elif _num(ms.get("atoms")) is not None:          # a report by an older version: every atom of the model
            c["atoms"] = _cell(_num(ms["atoms"]), model, note="all atoms, hydrogens included if the model had them "
                                                              "(a validation by an older version)")
        if _num(ms.get("bond_rmsd")) is not None:
            c["bond"] = _cell(ms["bond_rmsd"], model, ".3f")
        elif _num(ms.get("bond_rmsd_bb")) is not None:
            c["bond"] = _cell(ms["bond_rmsd_bb"], model, ".3f", note="backbone and C-beta bonds only (Engh & Huber), not every restraint")
        elif _num(ms.get("bond_rmsz")) is not None:
            c["bond"] = _cell(f"rmsZ {ms['bond_rmsz']:.2f}", model, note="r.m.s. Z-score; the r.m.s.d. is not recorded (a validation by an older version)")
        if _num(ms.get("angle_rmsd")) is not None:
            c["angle"] = _cell(ms["angle_rmsd"], model, ".2f")
        elif _num(ms.get("angle_rmsd_bb")) is not None:
            c["angle"] = _cell(ms["angle_rmsd_bb"], model, ".2f", note="backbone and C-beta angles only (Engh & Huber), not every restraint")
        elif _num(ms.get("angle_rmsz")) is not None:
            c["angle"] = _cell(f"rmsZ {ms['angle_rmsz']:.2f}", model, note="r.m.s. Z-score; the r.m.s.d. is not recorded (a validation by an older version)")
        ck, _ = _clash_key(ms)
        c["clash"] = _cell(_num(ms.get(ck)), model, ".2f", note=CLASH_ALL if ck == "clashscore" else CLASH_HEAVY)
        mf = _mirrored_fit(project, model)
        if mf is not None:              # the model's numbers are against the mirror image of this column's map
            c["model_hand"] = _cell("mirrored map", mf, note=f"{mf.name} placed the model in the mirrored map: the map "
                                    "as written has the other hand (flip it with Map tools, flip hand)")
        c["rotamer"] = _cell(_num(ms.get("rotamer_outliers_pct")), model, ".2f")
        c["rama_fav"] = _cell(_num(ms.get("rama_favoured_pct")), model, ".2f")
        c["rama_allowed"] = _cell(_num(ms.get("rama_allowed_pct")), model, ".2f")
        c["rama_out"] = _cell(_num(ms.get("rama_outliers_pct")), model, ".2f")
        if _num(ms.get("rama_z_whole")) is not None:
            sd = _num(ms.get("rama_z_whole_sd"))
            c["rama_z"] = _cell(f"{ms['rama_z_whole']:.2f}" + (f" ({sd:.2f})" if sd is not None else ""), model,
                                note="Celeris' reference, not Phenix's; sd by jackknife")
        if _num(ms.get("cbeta_residues")):
            c["cbeta"] = _cell(round(100.0 * float(ms.get("cbeta_outliers") or 0) / float(ms["cbeta_residues"]), 2),
                               model, ".2f")
        from .modelval import restrained_by
        rb = ms.get("restrained_with_same_reference") or restrained_by(project, model)
        if rb:
            for k in ("rotamer", "rama_fav", "rama_allowed", "rama_out", "rama_z"):
                if c.get(k):
                    c[k]["note"] = "; ".join(x for x in (c[k].get("note"), f"restrained against these same Top8000 "
                                                         f"tables by {rb}: says it obeys its restraints") if x)
    head = f"{m.id:03d} {m.type}" + (f" + {model.id:03d} {model.type}" if model is not None else "")
    title = (marks.get(m.id) or {}).get("note") or (marks.get(model.id) or {}).get("note", "") if model is not None \
        else (marks.get(m.id) or {}).get("note", "")
    return dict(map=m.name, model=model.name if model is not None else "",
                model_final=bool(model is not None and model.id in marks), head=head, title=title,
                cells={k: v for k, v in c.items() if v is not None})


def table1(project: Project, finals: list[int], marks: dict | None = None) -> dict:
    """Table 1 (data collection, processing, model refinement and validation): one column per final map (a final model
    joins the column of the map it was refined into; a model alone gets a column with its map). {columns, sections:
    [{title, rows: [{key, label, cells: [cell or None]}]}], notes}; a cell = {v, src (job number), note}."""
    from .sample import read as read_sample
    marks = project.final_marks() if marks is None else marks
    fin = [project.job(f) for f in finals]
    maps = [f for f in fin if f.type not in MODEL_TYPES]
    cols, used = [], set()
    for m in maps:
        model = _model_job_for(project, m, fin)
        if model is not None:
            used.add(model.id)
        cols.append((m, model))
    for f in fin:
        if f.type in MODEL_TYPES and f.id not in used:
            m = _model_map(project, f)
            if m is not None:
                cols.append((m, f))
    sample = read_sample(project)
    columns = [_column(project, m, model, sample, marks) for m, model in cols]
    sections, std = [], {"voltage", "dose", "defocus", "apix", "magnification", "sym", "initial", "final", "res", "b"}
    any_model = any(c["model"] for c in columns)
    for title in dict.fromkeys(r[0] for r in TABLE1_ROWS):
        rows = []
        for sec, key, label in TABLE1_ROWS:
            if sec != title:
                continue
            cells = [c["cells"].get(key) for c in columns]
            standard = key in std or (sec.startswith("Model") and any_model and key in ("molprobity", "clash",
                                                                                         "rama_fav", "rama_out", "bond", "angle"))
            if any(cells) or standard:
                rows.append(dict(key=key, label=label, cells=cells))
        if rows and (not title.startswith("Model") or any_model):
            sections.append(dict(title=title, rows=rows))
    for c in columns:
        c.pop("cells")
    return dict(columns=columns, sections=sections, notes=list(TABLE1_NOTES))


def table1_csv(t: dict) -> str:
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["section", "item"] + [f"{c['head']}" for c in t["columns"]] + [f"source {c['head']}" for c in t["columns"]])
    for sec in t["sections"]:
        for r in sec["rows"]:
            w.writerow([sec["title"], r["label"]] + [(x or {}).get("v", "") for x in r["cells"]]
                       + [("job " + x["src"]) if x and x.get("src") else ("" if x is None else (x.get("note") or ""))
                          for x in r["cells"]])
    return out.getvalue()


def table1_markdown(t: dict) -> list[str]:
    if not t["columns"]:
        return []
    lines = ["| | " + " | ".join(c["head"] + (f" ({c['title']})" if c["title"] else "") for c in t["columns"]) + " |",
             "|---|" + "---|" * len(t["columns"])]
    for sec in t["sections"]:
        lines.append(f"| **{sec['title']}** |" + " |" * len(t["columns"]))
        for r in sec["rows"]:
            lines.append(f"| {r['label']} | " + " | ".join((x or {}).get("v", "–") for x in r["cells"]) + " |")
    return lines + [""] + [f"- {n}" for n in t["notes"]] + [""]


def summary_text(t: dict, version: str) -> list[str]:
    """A short paragraph per Table 1 column, from its values only (a missing value drops its clause). With several
    columns the sentences a later one shares with the first (movies, extraction) are left out of it and each map is
    named by its job; the starting model is named only by its PDB id (a file of the project is no word for prose)."""
    def val(col_i, key):
        for sec in t["sections"]:
            for r in sec["rows"]:
                if r["key"] == key and r["cells"][col_i]:
                    return r["cells"][col_i]["v"]
        return ""
    out, shared, first_src = [], [], ()
    for i, c in enumerate(t["columns"]):
        acq = ", ".join(x for x in (val(i, "frames") and f"{val(i, 'frames')} frames",
                                    val(i, "dose") and f"{val(i, 'dose')} e⁻/Å²",
                                    val(i, "apix") and f"{val(i, 'apix')} Å/px",
                                    val(i, "voltage") and f"{val(i, 'voltage')} kV") if x)
        bits = []
        mv = val(i, "movies")
        bits.append((f"{mv} movies" if mv else "The movies") + (f" ({acq})" if acq else "") + f" were processed in Celeris {version}.")
        if val(i, "initial"):
            mic = val(i, "micrographs")
            bits.append(f"{val(i, 'initial')} particles were extracted" + (f" from {mic} micrographs" if mic else "") + ".")
        n_pre = len(bits)                          # the sentences about the data (movies, extraction)
        if val(i, "res"):
            sym = val(i, "sym")
            fin = val(i, "final")
            of = f" of job {c['map'].split('_')[0]}" if len(t["columns"]) > 1 and c.get("map") else ""
            bits.append(f"The final map{of}" + (f", from {fin} particles," if fin else "") + f" reached {val(i, 'res')} Å "
                        "resolution (gold-standard FSC 0.143, corrected for the mask)"
                        + (f" with {sym} symmetry imposed" if sym and sym != "C1" else "")
                        + (f"; it was sharpened with a B factor of {val(i, 'b')} Å²" if val(i, "b") else "") + ".")
            if val(i, "res_regularised"):
                bits.append(f"With each half map locally regularised from its own statistics, the FSC reaches 0.143 at "
                            f"{val(i, 'res_regularised')} Å (a secondary number, comparable with programs that report "
                            "the FSC of regularised half maps, such as cryoSPARC non-uniform refinement).")
        if c["model"] and (val(i, "model_res") or val(i, "cc_mask")):
            st = val(i, "start_model")
            mirrored = bool(val(i, "model_hand"))
            bits.append("The atomic model" + (f" (from PDB {st})" if _is_pdb_id(st) else "")
                        + (" fits the mirror image of the map (the map as written has the other hand) with "
                           if mirrored else " fits the map with ")
                        + ", ".join(x for x in (val(i, "model_res") and f"a map-model FSC 0.5 at {val(i, 'model_res')} Å",
                                                val(i, "cc_mask") and f"CC_mask {val(i, 'cc_mask')}",
                                                val(i, "q") and f"a mean Q-score of {val(i, 'q')}") if x) + ".")
        data_src = tuple((r["cells"][i] or {}).get("src") for sec in t["sections"] for r in sec["rows"]
                         if r["key"] in ("movies", "micrographs", "initial"))
        if out and data_src == first_src:          # a later result of the same data: its shared data sentences, once
            lead = 0
            while lead < min(n_pre, len(shared)) and bits[lead] == shared[lead]:
                lead += 1
            bits = bits[lead:]
        elif not out:
            shared, first_src = list(bits), data_src
        if bits:
            out.append(" ".join(bits))
    return out


# ------------------------------------------------------------------------------------------------- the route
def steps(project: Project, jobs: list[Job], finals: list[int], marks: dict, ref_num: dict) -> list[dict]:
    """One row per job of the chain: the route's numbers (e2e: in, out, kept, time, key number, warnings), its lane,
    the settings to show (`chips`) and every setting, its references."""
    from . import e2e
    from .jobspec import key_of
    from .uimeta import display_name
    makers = []                                   # the job that made a chain's records (ImportParticles): its time
    for j in jobs:
        m = (j.params or {}).get("made_by")
        if isinstance(m, int) and m not in {x.id for x in jobs + makers}:
            try:
                makers.append(project.job(m))
            except KeyError:
                pass
    rows = [dict(id=j.id, name=j.name, type=j.type, label=j.label, status=j.status, inputs=list(j.inputs),
                 params=dict(j.params)) for j in jobs + makers]
    summ = {j.id: project.summary_of(j) for j in jobs + makers}
    route = {}
    for f in finals:
        for r in e2e.overview(rows, summ, target=f, finals=finals)["route"]:
            route.setdefault(r["id"], r)
    lane, _ = lanes(jobs)
    ids = {j.id for j in jobs}
    out = []
    for j in jobs:
        r = route.get(j.id, {})
        if j.type in MODEL_TYPES:          # (the route's quality there is the map's resolution: say the model's fit)
            m = _model_numbers(summ[j.id])
            fsc = m.get("map_model_masked_0.5_a") or m.get("map_model_0.5_a")
            r = dict(r, quality=dict(v=fsc, u="Å", c="map-model FSC 0.5") if fsc else
                     dict(v=round(m["cc_mask"], 2), u="", c="CC_mask") if m.get("cc_mask") is not None else
                     dict(v=round(m["cc"], 3), u="", c="correlation") if m.get("cc") is not None else None)
        sets = setting_rows(j)
        try:
            refs = sorted({ref_num[k] for k in citations.keys_for(j.type, _with_defaults(j)) if k in ref_num})
        except ValueError:
            refs = []
        out.append(dict(id=j.id, name=j.name, n=f"{j.id:03d}", type=j.type, title=display_name(j.type), label=j.label,
                        status=j.status, kind=kind_of(j.type), lane=lane[j.id], inputs=[i for i in j.inputs if i in ids],
                        final=j.id in marks and j.id in finals, note=(marks.get(j.id) or {}).get("note", ""),
                        key=key_of(j.type, summ[j.id]), came=r.get("came"), came_unit=r.get("came_unit", ""),
                        out=r.get("out"), unit=r.get("unit", ""), kept=r.get("kept"), seconds=r.get("seconds"),
                        together=r.get("with", ""), made_by=r.get("made_by", ""), made_by_type=r.get("made_by_type", ""), quality=r.get("quality"), warnings=r.get("warnings") or [], notes=r.get("notes") or [],
                        chips=[[x["label"], x["value"]] for x in sets if x["changed"]][:4],
                        changed=sum(x["changed"] for x in sets), settings=sets, refs=refs))
    return out


def _class_jobs(project: Project, jobs: list[Job]) -> list[dict]:
    from .reportclasses import class_jobs
    return class_jobs(project, jobs)


def _refs_dicts(refs) -> list[dict]:
    return [dict(n=i, key=r.key, short=r.short, text=r.text, link=r.link, doi=r.doi, used_for=r.used_for,
                 authors=r.authors, year=r.year, title=r.title, journal=r.journal, volume=r.volume, pages=r.pages)
            for i, r in enumerate(refs, 1)]


def _finals_of(project: Project, finals) -> tuple[list[int], dict]:
    marks = project.final_marks()
    ids = [project.job(f).id for f in (finals or sorted(marks))]
    if not ids:
        raise ValueError("no job is marked final: mark the jobs whose maps / particles the publication reports")
    return ids, marks


def report_data(project: Project, finals: list | None = None) -> dict:
    """Everything the Report page shows (see the module's docstring), from catalog rows, summaries and small files."""
    from .sample import derived, is_empty, read as read_sample
    with project.batch():
        ids, marks = _finals_of(project, finals)
        jobs = chain(project, ids)
        refs = citations.for_jobs([(j.type, _with_defaults(j)) for j in jobs])
        ref_num = {r.key: i for i, r in enumerate(refs, 1)}
        paras = [paragraph_parts(project, j, n + 1, ref_num) for n, j in enumerate(jobs)]
        t1 = table1(project, ids, marks)
        smp = read_sample(project)
        version = _version()
        st = steps(project, jobs, ids, marks, ref_num)
        total = sum((s["seconds"] or 0) for s in st if not s["together"])
        return dict(project=os.path.basename(project.root.rstrip("/")), root=project.root, version=version,
                    date=datetime.date.today().isoformat(), finals=[final_card(project, project.job(f), marks) for f in ids],
                    steps=st, lanes=lanes(jobs)[1], seconds=total, classes=_class_jobs(project, jobs), methods=paras, summary=summary_text(t1, version),
                    methods_md="\n\n".join(paragraph_markdown(p) for p in paras),
                    references_md="\n".join(citations.markdown(refs)), table1=t1, references=_refs_dicts(refs),
                    sample=None if is_empty(smp) else dict(name=smp.get("name", ""), line=derived(smp)["summary"],
                                                           markdown="\n".join(_sample_md(smp))),
                    kinds=KIND_NAMES)


def _sample_md(s: dict) -> list[str]:
    from .sample import markdown
    return markdown(s)


# ------------------------------------------------------------------------------------------------- the figure
def flowchart(project: Project, jobs: list[Job], finals: list[int], path: str, title: str = "", theme: str = "light"):
    """The route as a figure (path + .svg / .png): one row per job in the order they ran - the graph's lanes on the
    left (a dot per job in its category's colour), its name, key result and chosen settings - final jobs marked.
    Light (journals) or dark. Colours from plotstyle's theme only; text stays text in the SVG (editable)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import plotstyle as ps
    with ps._lock:
        try:
            ps.apply(theme if theme in ("light", "dark") else "light")
            fig = flowchart_figure(project, jobs, finals, title)
            fig.savefig(path + ".svg", facecolor=ps.T.surface)
            fig.savefig(path + ".png", dpi=200, facecolor=ps.T.surface)
            plt.close(fig)
        finally:
            ps.apply(ps.DEFAULT)


def flowchart_figure(project: Project, jobs: list[Job], finals: list[int], title: str = ""):
    """flowchart's figure, drawn in the current plotstyle theme (the caller holds plotstyle._lock and applied it);
    the PDF report puts it on a page of its own."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyBboxPatch, PathPatch
    from matplotlib.path import Path
    from . import plotstyle as ps
    from .jobspec import key_of
    from .uimeta import display_name
    T = ps.T
    lane, nl = lanes(jobs)
    row = {j.id: r for r, j in enumerate(jobs)}
    W, RH, TOP, FOOT = 7.2, 0.5, 0.82, 0.55
    LW = min(0.17, 1.2 / max(nl, 1))
    x0 = 0.3
    tx = x0 + (nl - 1) * LW + 0.32
    H = TOP + len(jobs) * RH + FOOT
    plt.rcParams["svg.fonttype"] = "none"
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    X = lambda j: x0 + lane[j] * LW                                # noqa: E731
    Y = lambda j: TOP + row[j] * RH + RH / 2                       # noqa: E731
    fin = set(finals)
    for j in jobs:                                                  # final rows: a tinted band
        if j.id in fin:
            y = TOP + row[j.id] * RH
            ax.add_patch(FancyBboxPatch((tx - 0.1, y + 0.03), W - tx + 0.02, RH - 0.06,
                                        boxstyle="round,pad=0,rounding_size=0.06", fc=T.accent, alpha=0.1, ec="none"))
    for r in range(1, len(jobs)):                                   # hairlines between rows
        y = TOP + r * RH
        ax.plot([tx - 0.06, W - 0.12], [y, y], color=T.grid, lw=0.6, solid_capstyle="butt")
    for j in jobs:
        for i in j.inputs:
            if i not in row:
                continue
            xp, yp, xc, yc = X(i), Y(i), X(j.id), Y(j.id)
            if abs(xp - xc) < 1e-6:
                verts, codes = [(xp, yp), (xc, yc)], [Path.MOVETO, Path.LINETO]
            else:
                r_ = min(0.12, abs(yc - yp) / 2)
                sgn = 1 if xc > xp else -1
                verts = [(xp, yp), (xp, yc - r_), (xp, yc), (xp + sgn * r_ * 0.6, yc), (xc, yc)]
                codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO]
            ax.add_patch(PathPatch(Path(verts, codes), fc="none", ec=T.axis, lw=1.1, capstyle="round"))
    for j in jobs:
        k = kind_of(j.type)
        fc = T.kind.get(k, T.kind["x"])
        if j.id in fin:
            ax.add_patch(Circle((X(j.id), Y(j.id)), 0.085, fc="none", ec=T.accent, lw=1.4))
        ax.add_patch(Circle((X(j.id), Y(j.id)), 0.055, fc=fc, ec=T.surface, lw=1.2))
        y = TOP + row[j.id] * RH
        s = project.summary_of(j)
        name = display_name(j.type)
        t1 = ax.text(tx, y + 0.19, name, fontsize=8.6, fontweight="bold", color=T.ink, va="center")
        sub = f"{j.id:03d}" + (f"  {j.label}" if j.label else "")
        ax.annotate(sub[:44], xycoords=t1, xy=(1, 0.5), xytext=(5, 0), textcoords="offset points",
                    fontsize=7.4, color=T.ink3, va="center")
        key = key_of(j.type, s).replace(" · ⚠", "").replace("⚠", "").strip(" ·")
        right = [x for x in (key,) if x]
        if j.id in fin:
            right.append("FINAL")
        if right:
            ax.text(W - 0.16, y + 0.19, "  ·  ".join(right)[:58], fontsize=8, ha="right", va="center",
                    color=T.accent if j.id in fin else T.ink2, fontweight="bold" if j.id in fin else "normal")
        shown, _ = job_settings(j)
        bits = [f"{setting_label(j.type, k_)}: {setting_text(j.type, k_, v)}" for k_, v in shown.items()]
        line = "  ·  ".join(bits)
        room = int((W - 0.16 - tx) / (7.0 * 0.55 / 72))
        if len(line) > room:
            line = line[:room - 1].rsplit("  ·  ", 1)[0] + "  · …"
        ax.text(tx, y + 0.37, line or "default settings", fontsize=7, color=T.ink2 if line else T.ink3,
                va="center")
    ax.text(x0 - 0.06, 0.32, title or "Processing workflow", fontsize=12.5, fontweight="bold", color=T.ink,
            va="center")
    ax.text(x0 - 0.06, 0.56, f"{os.path.basename(project.root.rstrip('/'))} · Celeris {_version()} · "
            f"{datetime.date.today().isoformat()} · {len(jobs)} jobs, in the order they ran", fontsize=7.8,
            color=T.ink2, va="center")
    xk, yk = x0 - 0.06, H - FOOT / 2
    used = list(dict.fromkeys(kind_of(j.type) for j in jobs))
    rend = fig.canvas.get_renderer()
    for k in [k for k in KIND_NAMES if k in used]:
        ax.add_patch(Circle((xk + 0.05, yk), 0.045, fc=T.kind[k], ec="none"))
        t = ax.text(xk + 0.14, yk, KIND_NAMES[k], fontsize=7.4, color=T.ink2, va="center")
        xk += 0.14 + t.get_window_extent(rend).width / fig.dpi + 0.22
    if fin:
        ax.add_patch(Circle((xk + 0.05, yk), 0.06, fc="none", ec=T.accent, lw=1.3))
        ax.text(xk + 0.16, yk, "final", fontsize=7.4, color=T.ink2, va="center")
    return fig


# ------------------------------------------------------------------------------------------------- files
def methods_markdown(project: Project, jobs: list[Job], ids: list[int], marks: dict, refs, t1: dict) -> str:
    from .sample import read as read_sample
    ref_num = {r.key: i for i, r in enumerate(refs, 1)}
    lines = [f"# Processing report: {os.path.basename(project.root)}", "",
             f"Celeris {_version()}, {datetime.date.today().isoformat()}. {len(jobs)} jobs lead to the "
             f"{len(ids)} final job(s); the flowchart (flowchart.svg) shows them with the settings that differ from "
             f"the defaults, settings.csv lists every setting, table1.csv the data collection and processing table.", ""]
    lines += _sample_md(read_sample(project))          # Project > Sample: what the particles are (empty: nothing)
    summ = summary_text(t1, _version())
    if summ:
        lines += ["## Summary", ""] + [x + "\n" for x in summ]
    lines += ["## Methods", ""]
    lines += [_paragraph(project, j, n + 1, ref_num) + "\n" for n, j in enumerate(jobs)]
    lines += ["## Final results", "", "| job | type | particles | resolution (Å) | unmasked (Å) | B (Å²) | map | note |",
              "|---|---|---|---|---|---|---|---|"]
    for f in ids:
        j = project.job(f)
        s = project.summary_of(j)
        sh = s.get("sharpened") if isinstance(s.get("sharpened"), dict) else {}
        note = marks.get(j.id, {}).get("note", "")
        job_note = note
        if isinstance(s.get("validation"), dict):       # (jobs without a record: nothing, no claim)
            note = " · ".join(x for x in (note, headline(s["validation"])) if x)
        elif isinstance(s.get("validation_scope"), dict) and s["validation_scope"].get("assessed") is False:
            note = " · ".join(x for x in (note, NOT_ASSESSED) if x)
        table = class_table(s)
        if table:                                     # a multi-class job: a row per class (its own map)
            for r in table:
                if not r.get("particles"):
                    continue
                shc = sh.get(str(r["cls"]), {}) if isinstance(sh.get(str(r["cls"])), dict) else {}
                rv = r.get("validation")                # a class's own record (HeteroRefine), else the job's
                cnote = " · ".join(x for x in (job_note, HEADLINE.get(rv.get("status"), "")) if x) \
                    if isinstance(rv, dict) else note
                lines.append(f"| {j.name} class {r['cls']} | {j.type} | {_fmt(r['particles'])} | "
                             f"{_fmt(_class_res(r)) if _class_res(r) else ''} |  | "
                             f"{_fmt(r.get('b_factor') or shc.get('b_factor') or '')} | {r.get('map') or ''} | {cnote} |")
            continue
        res = _map_resolution(j, s)                   # (a legacy Sharpen's resolution_a can be its filter cutoff)
        lines.append(f"| {j.name} | {j.type} | {_fmt(s.get('particles_used') or s.get('particles') or '')} | "
                     f"{_fmt(res) if res else ''} | {_fmt(s.get('resolution_unmasked_a') or '')} | "
                     f"{_fmt(s.get('b_factor') or sh.get('b_factor') or '')} | {s.get('map') or sh.get('map') or ''} | "
                     f"{note} |")
    t1md = table1_markdown(t1)
    if t1md:
        lines += ["", "## Table 1: data collection, processing, model refinement and validation", ""] + t1md
    lines += ["", "## References", "",
              "Celeris and the published methods the jobs above rest on, for the settings they ran with "
              "(`celeris cite` lists every reference).", ""] + citations.markdown(refs)
    return "\n".join(lines) + "\n"


def project_report(project: Project, finals: list[int] | None = None, out_dir: str | None = None,
                   theme: str = "light") -> dict:
    """flowchart.svg / .png (theme light or dark), methods.md, settings.csv, table1.csv / .md and references.bib of the
    final jobs' chain (all final jobs, or finals), in out_dir (default <project>/report)."""
    ids, marks = _finals_of(project, finals)
    out_dir = out_dir or os.path.join(project.root, "report")
    os.makedirs(out_dir, exist_ok=True)
    with project.batch():
        jobs = chain(project, ids)
        base = "flowchart" if theme != "dark" else "flowchart.dark"
        flowchart(project, jobs, ids, os.path.join(out_dir, base), theme=theme)
        with open(os.path.join(out_dir, "settings.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["job", "type", "setting", "value"])
            for j in jobs:
                for k, v in job_settings(j)[1].items():
                    w.writerow([j.name, j.type, k, json.dumps(v) if isinstance(v, (list, dict)) else v])
        refs = citations.for_jobs([(j.type, _with_defaults(j)) for j in jobs])   # what they rest on, for their settings
        t1 = table1(project, ids, marks)
        with open(os.path.join(out_dir, "table1.csv"), "w", newline="", encoding="utf-8") as f:
            f.write(table1_csv(t1))
        with open(os.path.join(out_dir, "table1.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(table1_markdown(t1)) + "\n")
        with open(os.path.join(out_dir, "references.bib"), "w", encoding="utf-8") as f:
            f.write(citations.bibtex(refs))
        with open(os.path.join(out_dir, "methods.md"), "w", encoding="utf-8") as f:
            f.write(methods_markdown(project, jobs, ids, marks, refs, t1))
    rel = lambda p: project.rel(os.path.join(out_dir, p))       # noqa: E731
    return dict(flowchart=rel(base + ".png"), flowchart_svg=rel(base + ".svg"), methods=rel("methods.md"),
                settings=rel("settings.csv"), table1=rel("table1.csv"), table1_md=rel("table1.md"),
                bib=rel("references.bib"), jobs=[j.name for j in jobs], finals=[project.job(f).name for f in ids])


def bundle(project: Project, finals: list[int] | None = None, theme: str = "light", classes: str = "") -> str:
    """Every report file (both figure themes, report.pdf and the deposition folder - deposition.write, checksums only
    those already computed) in report/report_<project>.zip; returns its path. classes: "preview" / "high" adds the
    route's classes (reportclasses.py) to the PDF and as classes/classes_NNN.png."""
    r = project_report(project, finals, theme="dark" if theme == "dark" else "light")
    other = project_report(project, finals, theme="light" if theme == "dark" else "dark")
    out = os.path.join(project.root, "report", f"report_{os.path.basename(project.root.rstrip('/'))}.zip")
    tmp = f"{out}.{os.getpid()}.tmp"
    from . import reportpdf
    pdf = reportpdf.write(project, finals, classes=classes)
    cls = []
    if classes in ("preview", "high"):
        from .reportclasses import write as write_classes
        ids, _ = _finals_of(project, finals)
        cls = write_classes(project, chain(project, ids), os.path.join(project.root, "report", "classes"), classes, theme)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(pdf, os.path.basename(pdf))
        for c in cls:
            z.write(c, os.path.join("classes", os.path.basename(c)))
        for k in ("methods", "settings", "table1", "table1_md", "bib", "flowchart", "flowchart_svg"):
            z.write(project.abs(r[k]), os.path.basename(r[k]))
        for k in ("flowchart", "flowchart_svg"):
            z.write(project.abs(other[k]), os.path.basename(other[k]))
        from .deposition import write as write_deposition
        for p in write_deposition(project, finals, md5=False, particles_mrc=False)["files"]:   # (no GB of stacks here)
            z.write(p, os.path.join("deposition", os.path.basename(p)))
    pathmap.replace(tmp, out)
    return out
