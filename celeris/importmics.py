# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Import micrographs (ImportMicrographs): motion-corrected micrographs - .mrc / .mrcs single images, or .tif / .tiff
images - into a project without their movies, with their CTF fitted here or taken from cryoSPARC or RELION.

The job makes the two jobs our own chain would have made (as ImportParticles makes Import / MotionCtf / Extract), so
every job downstream takes them as it takes ours - Curate, Pick, DeepPick, ManualPick, ReviewPicks, TemplateMatch,
FilamentNet, Extract, Starred, the micrograph panel with its power spectra and CTF fits, its limits, the RELION
export of micrographs, CtfRefine:

    Import     the files, registered by path (params micrographs_of = this job; one frame each: single_images)
    MotionCtf  their pixel size, shape and CTF (params from_micrographs = this job): a MotionCtf job of single images
               that pipeline.run processes as any other - no motion to correct, a Stats json and a catalog row per
               micrograph, the power spectrum and CTF fit on the panel. Its params are MotionCtf's (apix, kv, cs_mm,
               amp_contrast, ctf fit / flip / none, stain) plus ctf_source and, for a CTF from a file, given_ctf (a json
               {movie id: defocus_u, defocus_v, angle, phase_shift_deg, fit_res_a, score, source_name, source_uid} that
               pipeline._motion uses instead of a fit; the water-ring index is measured here)

CTF (setting ctf): fit - our per-micrograph fit and local defocus as MotionCtf's (preprocess.estimate_ctf, on the
GPU); cryosparc - a Patch CTF / CTFFIND / Import / Curate Exposures job's exposures (.cs, or the .csg that names it):
micrograph_blob/path, ctf/df1_A, df2_A, df_angle_rad (RELION's U, V, angle), phase_shift_rad, ctf_stats/ctf_fit_to_A,
micrograph_blob/psize_A, the optics; relion - a micrographs_ctf.star (rlnMicrographName, rlnDefocusU / V / Angle,
rlnCtfMaxResolution, rlnCtfFigureOfMerit, rlnPhaseShift; voltage, Cs, amplitude contrast and pixel size from its optics
table); none - no CTF (stain, CTF = 1 in every particle job). The catalog keeps each finite phase, including
zero. Only a file with a nonzero measurement needs a particle
phase_shift column (pipeline._phase_columns: written as rlnPhaseShift / ctf/phase_shift_rad).

Files: `micrographs` (a folder or a pattern; Windows paths work), or, empty, the files the CTF file names (relative
to the cryoSPARC / RELION project folder: project_dir, else found from the file's location). They are matched to the
file's rows by name: the same file name, else without cryoSPARC's leading uid ("<digits>_") and without a motion
program's suffix (_patch_aligned_doseweighted, _doseweighted, _DW ...). Read where they are (default: the catalog
row names the file; an MRC image is not copied), or copied (copy_micrographs). TIFF images are always written as MRC
(every reader of micrographs reads MRC); with a RELION CTF file their rows are mirrored on the way (y -> ny - 1 - y,
param flip_tiff: pipeline.flips_tiff), because RELION and the CTFFIND it runs read a TIFF file y-flipped (as IMOD,
EMAN2, SerialEM and MotionCor2 do): the file's defocus angles and the coordinates ExportPicks writes under its .tif
names then refer to the image RELION sees. With our fit, no CTF or a cryoSPARC file the rows stay in file order
(ExportPicks then names our MRC copy; how cryoSPARC orients a TIFF micrograph was not checked). Files that are movies (more than one frame), truncated, unreadable or
already in the project are left out, named in the warnings; with a CTF file, so are files it does not name.

Not possible without movies: Polish and RefineChain's Polish stage (polish.movies_missing refuses them when made);
CtfRefine works. Picks of these micrographs go back to cryoSPARC / RELION by ExportPicks (exportpicks.py), named as
the CTF file named the micrographs (the Stats json's source_name).
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import pathmap
from .jobspec import params_of, settings_of
from .project import Job, Project, logged, movie_stem

CTF_SOURCES = ("fit", "cryosparc", "relion", "none")
OPTICS = {"kv": ("voltage", 0.5, "kV"), "cs_mm": ("Cs", 0.005, "mm"), "amp_contrast": ("amplitude contrast", 0.0005, "")}
MIC_EXT = (".mrc", ".mrcs", ".tif", ".tiff")


@dataclass
class ImportMicrographsSettings:
    micrographs: str = ""               # the micrographs: a folder (all .mrc / .mrcs / .tif / .tiff in it and below) or a
                                        # pattern such as /data/run1/**/*_doseweighted.mrc; Windows paths work. Empty: the
                                        # files ctf_file names (ctf cryosparc / relion)
    ctf: str = "fit"                    # fit: Celeris's per-micrograph CTF fit and local defocus, as Motion & CTF's (GPU);
                                        # cryosparc: the CTF of a cryoSPARC exposures file (ctf_file: a Patch CTF / CTFFIND
                                        # / Curate Exposures job's .cs or .csg); relion: a RELION micrographs_ctf.star
                                        # (ctf_file); none: no CTF (negative stain, CTF = 1 in every particle job)
    ctf_file: str = ""                  # cryosparc: the exposures .cs / .csg (e.g. J5/J5_passthrough_exposures.cs or
                                        # J5_exposures_accepted.csg); relion: the micrographs_ctf.star
    project_dir: str = ""               # the cryoSPARC / RELION project folder its relative micrograph paths start from
                                        # (empty: found from ctf_file's location)
    apix: float = 0.0                   # pixel size of the micrographs (A); 0: from ctf_file, else the MRC header
    kv: float = 300.0                   # acceleration voltage (kV); a CTF file's own value is used when it has one
    cs_mm: float = 2.7                  # spherical aberration (mm); a CTF file's own value is used when it has one
    amp_contrast: float = 0.1           # amplitude contrast (fraction); a CTF file's own value is used when it has one
    dose_total: float = 0.0             # e/A^2 the micrographs were exposed to: for the record (micrographs are not
                                        # dose-weighted again); 0: not known (a cryoSPARC file's own value is kept)
    phase_flip: bool = False            # the particle jobs only phase-flip (MotionCtf's ctf flip: the sign of the CTF, no
                                        # amplitude weighting - negative stain, low resolution)
    stain: bool = False                 # negative-stain sample: the jobs after this one start from stain defaults
                                        # (MotionCtf's stain)
    copy_micrographs: bool = False      # copy the micrographs into the project (data/NNN/Micrographs, float32) instead of
                                        # reading them where they are (default; the files must stay there)
    root: str = ""                      # the folder whose sub-folders are kept in the micrographs' names (default: their
                                        # common parent)
    ctf_res_lo_a: float = 30.0          # ctf fit: fit band, low-resolution end (A)
    ctf_res_hi_a: float = 4.2           # ctf fit: fit band, high-resolution end (A; stops short of the 3.7 A ice ring)
    defocus_min_a: float = 1000.0       # ctf fit: defocus search range (A), nearest to focus
    defocus_max_a: float = 50000.0      # ctf fit: defocus search range (A), furthest from focus
    patch_ctf: str = "auto"             # ctf fit: local defocus (a plane per micrograph) as MotionCtf's patch_ctf: auto /
                                        # apply / measure / off (a CTF from a file: off - its planes are relative to a fit)


# ------------------------------------------------------------------------------------------------ names and files
_CS_UID = re.compile(r"^\d{12,}_")   # cryoSPARC's "<uid>_" (21 digits) before the names of the files it imports /
                                     # motion-corrects - not a date such as 20170629_ at the start of a name
_SUFFIX = re.compile(r"(_patch_aligned_doseweighted|_patch_aligned|_rigid_aligned_doseweighted|_rigid_aligned|"
                     r"_aligned_doseweighted|_doseweighted|_aligned|_dose_weighted|_DW|_dw|_noDW)$")


def name_keys(path: str) -> tuple[str, str, str]:
    """A micrograph's names to match it by, strictest first: its file name without extension, that without cryoSPARC's
    leading uid, and that without a motion-correction suffix."""
    s = movie_stem(str(path))
    a = _CS_UID.sub("", s)
    return s, a, _SUFFIX.sub("", a)


def micrograph_paths(pattern: str) -> list[str]:
    """The micrograph files of a folder (and below) or a glob pattern; gain / dark references left out."""
    from .moviejobs import _wsl, is_reference
    p = _wsl(pattern)
    if os.path.isdir(p):
        out = [os.path.join(dp, f) for dp, _, fs in os.walk(p) for f in fs if f.lower().endswith(MIC_EXT)]
    else:
        out = [f for f in glob.glob(p, recursive=True) if os.path.isfile(f) and f.lower().endswith(MIC_EXT)]
    out = sorted(os.path.abspath(f) for f in out if not is_reference(f) and not f.endswith("_PS.mrc"))
    if not out:
        raise ValueError(f"no micrographs (.mrc / .mrcs / .tif / .tiff) at {pattern}")
    return out


def _root_of(start: str, rel, given: str = "") -> str:
    """The folder a CTF file's relative micrograph paths start from: given, else the first parent of the file's
    folder in which one of them exists (cryoSPARC: the project folder above Jxx/; RELION: the project folder); rel:
    one path or several (the first ROOT_TRIES are tried: a first micrograph deleted since does not decide). None
    found: the file's own folder - the paths then name no file, which matters only when the files are taken from the
    CTF file (micrographs empty: the job says so and asks for project_dir); given micrograph files are matched by
    name. (Raising here refused a CTF file copied away from its project even with the micrographs given.)"""
    from .moviejobs import _wsl
    if given:
        return os.path.abspath(_wsl(given))
    rels = [r for r in ([rel] if isinstance(rel, str) else rel) if not (os.path.isabs(r) or pathmap.origin(r))][:ROOT_TRIES]
    if not rels:                                     # (absolute paths need no folder; a file may hold both kinds)
        return "/"
    d = os.path.abspath(start)
    while True:
        if any(os.path.exists(os.path.join(d, r)) for r in rels):
            return d
        nd = os.path.dirname(d)
        if nd == d:
            return os.path.abspath(start)
        d = nd


ROOT_TRIES = 20


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


# ------------------------------------------------------------------------------------------------ CTF files
def _with_passthrough(path: str, cs: np.ndarray) -> np.ndarray:
    """A job's own exposures .cs (Patch CTF: ctf, ctf_stats) with the groups it passes through (micrograph_blob ...)
    from the *passthrough_exposures*.cs beside it, matched by uid - what the job's .csg links."""
    have = {n.split("/")[0] for n in cs.dtype.names if "/" in n}
    for pf in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(path)), "*passthrough_exposures*.cs"))):
        if os.path.abspath(pf) == os.path.abspath(path):
            continue
        try:
            pt = np.load(pf)
        except (OSError, ValueError):
            continue
        add = [d for d in pt.dtype.descr if "/" in d[0] and d[0].split("/")[0] not in have]
        if not add:
            continue
        idx = {int(u): i for i, u in enumerate(pt["uid"])}
        if not all(int(u) in idx for u in cs["uid"]):
            continue
        rows = np.array([idx[int(u)] for u in cs["uid"]])
        out = np.empty(len(cs), dtype=cs.dtype.descr + add)
        for n in cs.dtype.names:
            out[n] = cs[n]
        for d in add:
            out[d[0]] = pt[d[0]][rows]
        cs, have = out, have | {d[0].split("/")[0] for d in add}
    return cs


def read_cryosparc(path: str, project_dir: str = "") -> tuple[pd.DataFrame, dict]:
    """A cryoSPARC exposures .cs / .csg -> (one row per exposure: name (as cryoSPARC names it), path (absolute),
    defocus_u / v, angle (deg), phase_shift_deg, fit_res_a, score, apix, ny, nx, uid; optics {kv, cs_mm,
    amp_contrast, dose_total})."""
    from .moviejobs import _wsl
    from .sources import cs_path, read_cs_groups
    path = _wsl(path)
    if not os.path.isfile(path):
        raise ValueError(f"ctf_file {path}: no such file")
    try:
        cs, _ = read_cs_groups(path)
    except SystemExit as e:                          # (read_cs_groups' message for the command line)
        raise ValueError(str(e)) from None
    if path.endswith(".cs"):
        cs = _with_passthrough(path, cs)
    f = cs.dtype.names
    if "micrograph_blob/path" not in f:
        raise ValueError(f"{os.path.basename(path)} has no micrograph_blob/path: an exposures file (a Patch CTF, "
                         f"CTFFIND, Import Micrographs or Curate Exposures job's) is needed, not particles")
    if "ctf/df1_A" not in f:
        raise ValueError(f"{os.path.basename(path)} has no CTF (ctf/df1_A): use the exposures of a Patch CTF / CTFFIND "
                         f"job (or a Curate Exposures job after one), or ctf fit to fit the CTF here")
    names = [cs_path(v) for v in cs["micrograph_blob/path"]]
    root = _root_of(os.path.dirname(path), names, project_dir)
    n = len(cs)

    def col(name, default=np.nan, conv=lambda v: v):
        return conv(cs[name].astype(np.float64)) if name in f else np.full(n, default, np.float64)

    res = next((col(k) for k in ("ctf_stats/ctf_fit_to_A", "ctf_stats/fit_res_A") if k in f), np.full(n, np.nan))
    score = next((col(k) for k in ("ctf_stats/cross_corr_ctffind4", "ctf_stats/cross_corr") if k in f),
                 np.full(n, np.nan))                 # (no score: missing, never 0 - Curate's min_ctf_score read 0)
    # Match the precision of Extract's degree column. Promoting a float32 radian
    # measurement to double leaves e.g. pi/4 just above an inclusive 45 degree limit.
    phase = col("ctf/phase_shift_rad", conv=np.degrees).astype(np.float32)
    shape = cs["micrograph_blob/shape"] if "micrograph_blob/shape" in f else np.zeros((n, 2), np.int64)
    df = pd.DataFrame(dict(name=names, path=[os.path.normpath(os.path.join(root, x)) for x in names],
                           defocus_u=col("ctf/df1_A"), defocus_v=col("ctf/df2_A"),
                           angle=col("ctf/df_angle_rad", 0.0, np.degrees) % 180.0,
                           phase_shift_deg=phase, fit_res_a=res, score=score,
                           apix=col("micrograph_blob/psize_A"), ny=np.asarray(shape)[:, 0], nx=np.asarray(shape)[:, 1],
                           uid=[int(u) for u in cs["uid"]]))
    opt = {}
    for k, names_ in (("kv", ("ctf/accel_kv", "mscope_params/accel_kv")), ("cs_mm", ("ctf/cs_mm", "mscope_params/cs_mm")),
                      ("amp_contrast", ("ctf/amp_contrast",)), ("dose_total", ("mscope_params/total_dose_e_per_A2",))):
        for nm in names_:
            if nm in f:
                v = np.round(cs[nm].astype(np.float64), 5)      # (float32 in the file)
                opt[k] = float(np.median(v))
                if k in OPTICS:
                    df[k] = v                        # per row: run_import_micrographs takes the imported rows' values
                break
    return df, opt


def read_relion(path: str, project_dir: str = "") -> tuple[pd.DataFrame, dict]:
    """A RELION micrographs_ctf.star (RELION 3.1+ with an optics table, or 3.0 with the optics on every row) -> the
    rows and optics as read_cryosparc's."""
    from .moviejobs import _wsl
    from .star import read_star
    path = _wsl(path)
    if not os.path.isfile(path):
        raise ValueError(f"ctf_file {path}: no such file")
    blocks = read_star(path)
    mic = blocks.get("micrographs")
    if mic is None:
        mic = next((v for k, v in blocks.items() if k != "optics" and "rlnMicrographName" in v), None)
    if mic is None or "rlnMicrographName" not in mic:
        raise ValueError(f"{os.path.basename(path)} has no table with rlnMicrographName (a micrographs_ctf.star)")
    if "rlnDefocusU" not in mic:
        raise ValueError(f"{os.path.basename(path)} has no rlnDefocusU: a CtfFind job's micrographs_ctf.star is needed "
                         f"(or ctf fit)")
    n = len(mic)
    from .star import strip_format
    names = [strip_format(x.strip()) for x in mic["rlnMicrographName"].astype(str)]
    root = _root_of(os.path.dirname(path), names, project_dir)
    opt_t = blocks.get("optics")
    g = mic["rlnOpticsGroup"].to_numpy() if "rlnOpticsGroup" in mic else np.ones(n)

    def per_row(col_names, default=np.nan):
        for c in col_names:
            if c in mic:
                return pd.to_numeric(mic[c], errors="coerce").to_numpy(np.float64)
            if opt_t is not None and c in opt_t and "rlnOpticsGroup" in opt_t:
                m = dict(zip(opt_t["rlnOpticsGroup"].to_numpy(), pd.to_numeric(opt_t[c], errors="coerce")))
                return np.array([m.get(x, np.nan) for x in g], np.float64)
        return np.full(n, default, np.float64)

    apix = per_row(("rlnMicrographPixelSize", "rlnMicrographOriginalPixelSize", "rlnImagePixelSize"))
    if not np.isfinite(apix).any() and "rlnDetectorPixelSize" in mic and "rlnMagnification" in mic:   # RELION 3.0
        apix = pd.to_numeric(mic["rlnDetectorPixelSize"]).to_numpy(float) * 1e4 / pd.to_numeric(mic["rlnMagnification"]).to_numpy(float)
    num = lambda c, d=np.nan: pd.to_numeric(mic[c], errors="coerce").to_numpy(np.float64) if c in mic else np.full(n, d)
    df = pd.DataFrame(dict(name=names, path=[os.path.normpath(pathmap.join(root, x)) for x in names],
                           defocus_u=num("rlnDefocusU"), defocus_v=num("rlnDefocusV"), angle=num("rlnDefocusAngle", 0.0) % 180.0,
                           phase_shift_deg=num("rlnPhaseShift"), fit_res_a=num("rlnCtfMaxResolution"),
                           score=num("rlnCtfFigureOfMerit"), apix=apix, ny=np.zeros(n, np.int64),
                           nx=np.zeros(n, np.int64), uid=[None] * n))
    opt = {}
    for k, c in (("kv", "rlnVoltage"), ("cs_mm", "rlnSphericalAberration"), ("amp_contrast", "rlnAmplitudeContrast")):
        v = per_row((c,))
        if np.isfinite(v).any():
            opt[k] = float(np.nanmedian(v))
            df[k] = v                                # per row (optics group): see read_cryosparc
    return df, opt


def match(files: list[str], table: pd.DataFrame) -> tuple[dict, list[str]]:
    """{file: table row index} by name (name_keys: the same file name, else without cryoSPARC's uid, else without a
    motion-correction suffix; a name two files or two rows share is matched only at a stricter level), and the files
    no row names."""
    out, rows_used = {}, set()
    tkeys = [name_keys(p) for p in table["path"]]
    left = list(files)
    for lvl in range(3):
        by = {}
        for i, k in enumerate(tkeys):
            if i not in rows_used:
                by.setdefault(k[lvl], []).append(i)
        fk = {}
        for f in left:
            fk.setdefault(name_keys(f)[lvl], []).append(f)
        nxt = []
        for f in left:
            k = name_keys(f)[lvl]
            if len(by.get(k, ())) == 1 and len(fk[k]) == 1:
                out[f] = by[k][0]
                rows_used.add(by[k][0])
            else:
                nxt.append(f)
        left = nxt
    return out, left


# ------------------------------------------------------------------------------------------------ the job
def import_micrographs_job(project: Project, s: ImportMicrographsSettings, label: str = "") -> Job:
    """The ImportMicrographs job, queued (its run makes the Import and MotionCtf jobs); settings checked first."""
    from .moviejobs import _wsl
    src = str(s.ctf or "fit").lower()
    if src not in CTF_SOURCES:
        raise ValueError(f"ctf {s.ctf!r}: one of {', '.join(CTF_SOURCES)}")
    if src in ("cryosparc", "relion"):
        if not s.ctf_file:
            raise ValueError(f"ctf {src}: give the {'exposures .cs / .csg' if src == 'cryosparc' else 'micrographs_ctf.star'} "
                             f"(ctf_file)")
        if not os.path.isfile(_wsl(s.ctf_file)):
            raise ValueError(f"ctf_file {s.ctf_file}: no such file")
    elif not s.micrographs:
        raise ValueError("micrographs: a folder or a pattern of the micrograph files")
    if s.micrographs and not glob.glob(_wsl(s.micrographs), recursive=True):
        raise ValueError(f"micrographs {s.micrographs}: nothing there")
    if s.patch_ctf not in ("auto", "apply", "measure", "off"):
        raise ValueError(f"patch_ctf {s.patch_ctf!r}: auto / apply / measure / off")
    if src == "fit":                                 # (the fit's range and band: refused here, not per micrograph)
        from .preprocess import check_ctf_search
        check_ctf_search((s.defocus_min_a, s.defocus_max_a), s.ctf_res_lo_a, s.ctf_res_hi_a)
    base = os.path.basename(os.path.normpath(_wsl(s.micrographs).split("*")[0])) if s.micrographs else \
        os.path.splitext(os.path.basename(s.ctf_file))[0]
    return project.new_job("ImportMicrographs", dict(params_of(s), ctf=src), [], label or base or "micrographs")


def _frames(path: str) -> int:
    from .jobview import _header
    return int(_header(path).get("frames") or 0)


def _check(paths: list[str], log=print) -> tuple[list[str], dict]:
    """The files that are single images, and those left out by reason (movie / truncated / unreadable)."""
    from concurrent.futures import ThreadPoolExecutor
    from .moviejobs import truncated
    bad = {"movies": [], "truncated": [], "unreadable": []}

    def one(p):
        if truncated(p):
            return p, "truncated"
        n = _frames(p)
        return p, ("unreadable" if n == 0 else "movies" if n > 1 else "")
    ok = []
    with ThreadPoolExecutor(16) as ex:
        for p, why in ex.map(one, paths):
            (bad[why].append(p) if why else ok.append(p))
    return ok, bad


@logged
def run_import_micrographs(project: Project, job, log=print) -> dict:
    """The queued ImportMicrographs job: files and CTF checked, the Import and MotionCtf jobs made, the MotionCtf job run
    over the micrographs (pipeline.run: CTF fitted or given, Stats, catalog rows), and a summary naming them."""
    job = project.job(job)
    s = settings_of(job, ImportMicrographsSettings)
    src = str(s.ctf or "fit").lower()
    t0 = time.time()
    warn = []
    table, opt = None, {}
    if src == "cryosparc":
        table, opt = read_cryosparc(s.ctf_file, s.project_dir)
    elif src == "relion":
        table, opt = read_relion(s.ctf_file, s.project_dir)
    if table is not None:
        log(f"[import] {len(table):,} micrographs in {os.path.basename(s.ctf_file)}" +
            (f" ({', '.join(f'{k} {v:g}' for k, v in opt.items())})" if opt else ""))
    files = micrograph_paths(s.micrographs) if s.micrographs else \
        [p for p in table["path"] if os.path.exists(p)]
    if not files:
        raise ValueError(f"none of the {len(table)} micrographs {os.path.basename(s.ctf_file)} names is there (first: "
                         f"{table['path'].iloc[0]}): give project_dir, or the micrograph files (micrographs)")
    if table is not None:
        if s.micrographs:
            pos, unnamed = match(files, table)
        else:
            pos = {p: i for i, p in enumerate(table["path"]) if os.path.exists(p)}
            unnamed = []
        if unnamed:
            warn.append(f"{len(unnamed)} micrograph files have no CTF in {os.path.basename(s.ctf_file)} and were left "
                        f"out: " + ", ".join(os.path.basename(p) for p in unnamed[:8]) + (" ..." if len(unnamed) > 8 else ""))
        missing = len(table) - len(pos)
        if missing:
            warn.append(f"{missing} of the {len(table)} micrographs {os.path.basename(s.ctf_file)} names were not found "
                        f"among the files")
        files = [p for p in files if p in pos]
        du, dv = (table[c].to_numpy(np.float64) for c in ("defocus_u", "defocus_v"))   # (a "?" / empty value: NaN -
        bad_ctf = [p for p in files if not (np.isfinite(du[pos[p]]) and np.isfinite(dv[pos[p]]))]   # into every
        if bad_ctf:                                                                       # particle's CTF as a defocus)
            warn.append(f"{len(bad_ctf)} micrographs have no defocus (defocus U or V missing or not a number) in "
                        f"{os.path.basename(s.ctf_file)} and were left out: "
                        + ", ".join(os.path.basename(p) for p in bad_ctf[:8]) + (" ..." if len(bad_ctf) > 8 else ""))
            files = [p for p in files if p not in set(bad_ctf)]
        if not files:
            raise ValueError(f"no micrograph file matches a name in {os.path.basename(s.ctf_file)} with a usable "
                             "defocus (" + ("; ".join(warn[-1:]) + "; " if bad_ctf else "") + "files like "
                             f"{os.path.basename(unnamed[0]) if unnamed else '-'}; the file names e.g. "
                             f"{os.path.basename(table['path'].iloc[0])})")
    files, bad = _check(files, log)
    for why, lst in bad.items():
        if lst:
            what = dict(movies="are movies (more than one frame: import them with Import, then Motion & CTF)",
                        truncated="are truncated (shorter than their header says)",
                        unreadable="could not be read")[why]
            warn.append(f"{len(lst)} files {what} and were left out: " + ", ".join(os.path.basename(p) for p in lst[:8])
                        + (" ..." if len(lst) > 8 else ""))
    if not files:
        raise ValueError("no micrograph left to import: " + "; ".join(warn))
    from .moviejobs import _imported_by, _wsl
    owners = _imported_by(project, files)
    if owners:
        warn.append(f"{len(owners)} of the micrographs are in the project already (Import job "
                    + ", ".join(sorted(set(owners.values()))) + ") and were left out")
        files = [p for p in files if os.path.abspath(p) not in owners]
        if not files:
            raise ValueError("every micrograph is in the project already (" + ", ".join(sorted(set(owners.values())))
                             + "): use that job, or delete it first")
    # optics: the CTF file's where it has them (the settings' otherwise), from the rows imported - a file with several
    # optics groups gave every job its median over all rows (another group's Cs); one value of each per job
    if table is not None:
        sel = [pos[p] for p in files]
        for k, (what, tol, unit) in OPTICS.items():
            if k not in table:
                continue
            v = table[k].to_numpy(np.float64)[sel]
            v = v[np.isfinite(v)]
            if not len(v):
                continue
            if np.ptp(v) > tol:
                raise ValueError(f"the micrographs have several values of {what} ({v.min():g} - {v.max():g}{' ' + unit if unit else ''}"
                                 f") in {os.path.basename(s.ctf_file)}: import each set with its own job (micrographs = "
                                 f"its files; one {what} per job)")
            opt[k] = float(np.median(v))
    kv, cs_mm, q0 = (float(opt.get(k, v)) for k, v in (("kv", s.kv), ("cs_mm", s.cs_mm), ("amp_contrast", s.amp_contrast)))
    for k, given, used in (("kv", s.kv, kv), ("cs_mm", s.cs_mm, cs_mm), ("amp_contrast", s.amp_contrast, q0)):
        default = ImportMicrographsSettings.__dataclass_fields__[k].default
        if abs(given - used) > 1e-6 and abs(given - default) > 1e-6:
            warn.append(f"{k} {given:g} given, {used:g} in {os.path.basename(s.ctf_file)}: the file's value is used")
    apix = float(s.apix or 0)
    if not apix and table is not None:
        a = np.array([table["apix"].iloc[pos[p]] for p in files], float)
        a = a[np.isfinite(a) & (a > 0)]
        if len(a):
            apix = float(np.median(a))
            if np.ptp(a) > 0.005 * apix:
                raise ValueError(f"the micrographs have several pixel sizes ({a.min():.4f} - {a.max():.4f} A): import "
                                 f"each set with its own job (one pixel size per job)")
    if not apix:
        from .jobview import _header
        apix = float(_header(files[0]).get("apix") or 0)
        if apix:
            log(f"[import] pixel size {apix:g} A from {os.path.basename(files[0])}'s header")
    if not apix or apix <= 0.1:
        raise ValueError("pixel size unknown: give apix (A)")
    dose = float(s.dose_total or opt.get("dose_total") or 0)
    # ---------------------------------------------------------------- the jobs: Import, MotionCtf
    made = []
    own = {"made_by": job.id}
    try:
        imp = project.import_movies(files, root=_wsl(s.root) if s.root else "",
                                    params=dict(micrographs_of=job.id, **own),
                                    label=f"{job.label or 'micrographs'}_files")
        made.append(imp.id)
        summ_i = dict(project.summary_of(imp), frames=1, single_images=True)
        project.write_summary(imp, summ_i)
        mode = "none" if src == "none" else "flip" if s.phase_flip else "fit"
        mc_params = dict(apix=apix, dose_total=dose, bin=1.0, gain="", kv=kv, cs_mm=cs_mm, amp_contrast=q0, patches=0,
                         patch_ctf=s.patch_ctf if src == "fit" else "off", flip_y=False, flip_tiff=src == "relion",
                         dtype="float32", figures="sample" if src == "fit" else "none", ctf=mode,
                         ctf_res_lo_a=s.ctf_res_lo_a, ctf_res_hi_a=s.ctf_res_hi_a, defocus_min_a=s.defocus_min_a,
                         defocus_max_a=s.defocus_max_a, stain=bool(s.stain), movies=imp.id, from_micrographs=job.id,
                         ctf_source=src, in_place=not s.copy_micrographs, **own)
        if not s.copy_micrographs:
            mc_params["imported"] = True             # files outside the project: never purged
        from .pipeline import MotionSettings
        base = {k: f.default for k, f in MotionSettings.__dataclass_fields__.items() if k not in ("apix", "phase_plate")}
        if table is not None:
            base.pop("phase_shift", None)            # a supplied CTF has no fitting mode
        mc = project.new_job("MotionCtf", dict(base, **mc_params), [imp], f"{job.label or 'micrographs'}_{src}")
        made.append(mc.id)
        project.update_params(job, import_job=imp.id, micrographs_job=mc.id)
        if table is not None:                        # the CTF of every imported micrograph, by movie id
            mv = project.movies(imp).set_index("path")["id"]
            given, phase = {}, False
            for p in files:
                r = table.iloc[pos[p]]
                ph = _num(r["phase_shift_deg"])
                phase |= ph is not None and ph != 0.0
                given[str(int(mv[os.path.abspath(p)]))] = dict(
                    defocus_u=float(r["defocus_u"]), defocus_v=float(r["defocus_v"]), angle=float(r["angle"]),
                    phase_shift_deg=ph, fit_res_a=_num(r["fit_res_a"]), score=_num(r["score"]),
                    source_name=str(r["name"]), source_uid=None if r["uid"] is None else str(r["uid"]))
            gpath = os.path.join(mc.path, "given_ctf.json")
            with open(gpath, "w", encoding="utf-8") as fh:
                json.dump(given, fh)
            project.update_params(mc, given_ctf=project.rel(gpath), given_phase=bool(phase), source=s.ctf_file)
            if phase:
                log(f"[import] phase shifts in {os.path.basename(s.ctf_file)}: kept for every particle (phase_shift)")
        log(f"[import] {len(files):,} micrographs at {apix:g} A/px, {kv:g} kV, Cs {cs_mm:g} mm, CTF {src}"
            + ("" if s.copy_micrographs else ", read where they are"))
        from .pipeline import run as run_movies
        run_movies(project, [project.job(mc.id)], log=log)
    except BaseException as e:
        for j in made[::-1]:                         # nothing half made stays "running"
            try:
                if project.job(j).status == "running":
                    project.set_status(project.job(j), "failed", dict(error=f"import failed: {e!r}"[:500]))
            except Exception:                        # noqa: BLE001
                pass
        raise
    mc = project.job(mc.id)
    ms = project.summary_of(mc)
    n = project.movie_count(imp)
    done = int(ms.get("micrographs") or 0)
    if done < n:
        warn.append(f"{n - done} of the {n} micrographs could not be processed (see the log of {mc.name})")
    summ = dict(micrographs=done, files=n, ctf=src, apix=round(apix, 4), kv=kv, cs_mm=cs_mm, amp_contrast=q0,
                read=("copied" if s.copy_micrographs else "read in place"), import_job=imp.name, micrographs_job=mc.name,
                seconds=round(time.time() - t0, 1),
                **{k: ms[k] for k in ("defocus_a", "astigmatism_a", "ctf_fit_res_a", "ice_ring") if k in ms})
    if table is not None:
        summ.update(ctf_file=s.ctf_file, ctf_file_rows=int(len(table)), matched=len(files))
    if dose:
        summ["dose_total"] = dose
    from .pipeline_settings import given_phase
    if given_phase(mc.params):
        summ["phase_shift"] = True
    w = warn + list(ms.get("warnings") or [])
    if w:
        summ["warnings"] = w
    project.set_status(job, "finished", summ)
    log(f"[import] {done:,} micrographs into {mc.name} ({time.time() - t0:.0f} s)")
    return summ


def key(s: dict) -> str:
    if not s.get("micrographs"):
        return ""
    d = (s.get("defocus_a") or {}).get("median") if isinstance(s.get("defocus_a"), dict) else None
    return f"{s['micrographs']:,} mics · CTF {s.get('ctf', '')}" + (f" · {d / 1e4:.2f} µm" if d else "")


def spec():
    """The ImportMicrographs entry of jobs.registry()."""
    from .jobspec import JobSpec
    return JobSpec("ImportMicrographs", "motion-corrected micrographs (.mrc, .tif) into the project without their movies: "
                   "the CTF fitted here or taken from cryoSPARC exposures / a RELION micrographs_ctf.star; picking and "
                   "everything after it take them as a Motion & CTF job's",
                   ImportMicrographsSettings, (), import_micrographs_job, run_import_micrographs, key=key, holds=())
