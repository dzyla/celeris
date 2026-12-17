# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Report of one finished job (or several) to share or file: what was run, on what, with which settings and what came
out, with its figures - as one self-contained HTML page (prints to a paged PDF), a PDF, or a zip "share bundle".

    from celeris import jobreport
    d = jobreport.build(prj, 25)                                 # the report's data: rows, summaries, small files only
    jobreport.export(prj, 25, "html", "j025_report.html")        # also "pdf", "zip" (and "json": the data)
    jobreport.export(prj, [25, 27], "html", "both.html")         # several jobs: one report, a chapter per job

`build(project, job, options)` reads the catalog row, summary.json, job.json, the job's small result files (FSC
curves, per-micrograph tables, class tables, model reports) and its lineage; it computes nothing. What it cannot find
stays "not available": no value is made up, and every number names its source (job and file). Sections follow what
the job holds (jobinputs.type_holds and the files it wrote), so each job type gets the ones that apply:

    cover        project, job number, plain type name, label, status, dates, run time, machine / GPUs / cluster lane,
                 the Celeris version that ran it and the one that wrote the report, author, organisation and logo
                 (project.json "report": {org, logo, author, footer} - logo a file path relative to the project)
    summary      key numbers (jobspec key + the summary's scalars in the dashboard's words), warnings, half-set record
    lineage      the jobs behind it (report.steps: what went in / came out, key number, run time)
    settings     the settings that differ from the defaults (uimeta's plain names and help) and, in the appendix, all
    results      micrographs (CTF / motion / ice histograms from data/jNNN_micrographs.csv), picks per micrograph,
                 particles (per class, optics groups), 2D class gallery, 3D classes, maps (projections and central
                 sections: gallery.map_views), masks, FSC set table and curves, directional FSC / cFAR, angular
                 coverage, local resolution, sharpening, models (CC_mask, Q, geometry, Ramachandran), tomography
    figures      every figure the job wrote, in the light theme (figlight.light_png: x.light.png, else drawn again from
                 x.plot.json; a figure with neither is shown as written and its caption says so)
    methods      the job's methods paragraph and references (report.paragraph_parts, citations)
    appendix     every setting with its help, files with sizes, a run-log excerpt (option), sources

Pictures (figures redrawn, map views, galleries, histograms) are made when a report is rendered (`render_html`), not
in build. Renderers: `render_html` (one file: inline CSS, images as data: URIs, no scripts; a print stylesheet with
A4 pages, page breaks and a running header / footer with page numbers), `render_pdf` (headless Chromium through
playwright, or a Chromium / Chrome found on the machine; without one: PdfUnavailable, and the HTML's Print -> Save as
PDF gives the same pages), `bundle` (zip: report.html, settings.json, preset.json - the job's changed settings as a
preset the receiver can save - summary.json, job.json, the figures as PNG, the key small result files, a run log
excerpt; large files - maps, half maps, models, particle tables - only when asked, their sizes listed first by
`large_files`).
"""
from __future__ import annotations

import base64
import dataclasses
import datetime
import getpass
import html
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import zipfile

from .project import Job, Project, class_table, has_classes
from . import pathmap
from . import validation as _vl


def _pick_job_types() -> tuple:
    from .pickjobs import PICK_JOB_TYPES
    return PICK_JOB_TYPES

FORMATS = ("html", "pdf", "zip", "json")
NA = "not available"
SMALL_FILE = 8e6            # result files up to this size go into a share bundle by default
LARGE_EXT = (".mrc", ".mrcs", ".npz", ".npy", ".cif", ".pdb", ".cs", ".star", ".map", ".tif", ".tiff", ".eer")
SUMMARY_ROWS = 16          # numbers in the summary (all of them in the appendix)
FIG_MAX = 60                # figures per job in a report (per-micrograph figures are left out)


@dataclasses.dataclass
class Options:
    """What a report holds. author / org / logo / footer default to project.json "report", then the OS user."""
    figures: bool = True            # the job's figures (light theme)
    all_settings: bool = True       # the appendix table of every setting
    log: bool = False               # a run-log excerpt in the appendix
    log_lines: int = 80             # its length: the first lines, the last lines and every warning / error line
    large: tuple = ()               # bundle: large files to add (paths relative to the project, or "all")
    pictures: bool = True           # map views, class galleries, histograms (read the map / class files)
    author: str = ""
    org: str = ""
    logo: str = ""                  # an image file (absolute, or relative to the project)
    footer: str = ""                # a line at the foot of every page (e.g. "Confidential")
    title: str = ""                 # the report's title (default: the job's plain name and number)

    @classmethod
    def of(cls, project=None, given: dict | None = None) -> "Options":
        base = dict(report_settings(project)) if project is not None else {}
        g = {k: v for k, v in (given or {}).items() if v is not None and k in {f.name for f in dataclasses.fields(cls)}}
        o = cls(**{k: v for k, v in {**base, **g}.items() if k in {f.name for f in dataclasses.fields(cls)}})
        if not o.author:
            try:
                o.author = getpass.getuser()
            except Exception:                           # noqa: BLE001 - no user name: no author line
                o.author = ""
        if isinstance(o.large, str):
            o.large = tuple(x for x in o.large.split(",") if x)
        return o


def report_settings(project) -> dict:
    """project.json "report": {org, logo, author, footer} ({} when none)."""
    try:
        with open(os.path.join(project.root, "project.json"), encoding="utf-8") as f:
            d = json.load(f).get("report") or {}
    except (OSError, ValueError, AttributeError):
        return {}
    return {k: str(d[k]) for k in ("org", "logo", "author", "footer") if isinstance(d, dict) and d.get(k)}


# ============================================================================================ numbers in words
_LABEL = {
    "particles": "Particles", "particles_used": "Particles in the reconstruction", "images": "Images",
    "micrographs": "Micrographs", "movies": "Movies", "picks": "Picks", "candidates": "Candidates", "classes": "Classes",
    "picks_per_micrograph": "Picks per micrograph", "accepted": "Micrographs accepted", "rejected": "Rejected",
    "box": ("Box", "px"), "apix": ("Pixel size", "Å/px"), "box_a": ("Box", "Å"), "sym": "Symmetry",
    "resolution_a": ("Resolution", "Å"), "resolution_solvent_mask_a": ("Resolution, corrected masked FSC 0.143", "Å"),
    "resolution_unmasked_a": ("Resolution, unmasked", "Å"), "resolution_fsc05_a": ("Resolution, FSC 0.5", "Å"),
    "resolution_corrected_a": ("Resolution, corrected", "Å"), "resolution_tight_a": ("Resolution, tight mask", "Å"),
    "resolution_loose_a": ("Resolution, loose mask", "Å"), "resolution_spherical_a": ("Resolution, spherical mask", "Å"),
    "resolution_regularised_a": ("Resolution, regularised halves (secondary)", "Å"),
    "resolution_regularised_interp_a": ("Resolution, regularised halves, interpolated crossing", "Å"),
    "resolution_interp_a": ("Resolution, interpolated crossing", "Å"), "max_res_a": ("Finest resolution used", "Å"),
    "b_factor": ("B-factor", "Å²"), "mask_a": ("Mask diameter", "Å"), "seconds": ("Run time (the method)", "s"),
    "scf": "Sampling compensation factor (SCF)", "res_start_a": ("Starting resolution", "Å"), "start": "Start",
    "duplicates_removed": "Duplicates left out", "duplicate_distance_a": ("Duplicates within", "Å"),
    "duplicates_kept": "Duplicates kept (keep_duplicates)",
    "orientation_change_deg_median": ("Orientation change, median", "°"),
    "orientation_change_over_10deg": "Share moved more than 10°", "dtype": "Data type",
    "recenter_shift_median_a": ("Re-centring shift, median", "Å"), "recenter_shift_p95_a": ("Re-centring shift, 95th percentile", "Å"),
    "recenter_shift_max_a": ("Re-centring shift, largest", "Å"), "map_model_masked_0.5_a": ("Map-model FSC 0.5, masked", "Å"),
    "map_model_0.5_a": ("Map-model FSC 0.5", "Å"), "cc_mask": "CC_mask", "cc_volume": "CC_volume", "cc_peaks": "CC_peaks",
    "cc_box": "CC_box", "q_mean": "Q-score, mean", "q_expected": "Q-score expected at this resolution",
    "rama_favoured_pct": ("Ramachandran favoured", "%"), "rama_allowed_pct": ("Ramachandran allowed", "%"),
    "rama_outliers_pct": ("Ramachandran outliers", "%"), "rotamer_outliers_pct": ("Rotamer outliers", "%"),
    "clash_score": "Clashscore", "clash_score_riding": "Contacts per 1000 atoms (restraints, riding hydrogens)", "bond_rmsd": ("Bond lengths, r.m.s.d.", "Å"),
    "angle_rmsd": ("Bond angles, r.m.s.d.", "°"), "atoms": "Atoms", "chains": "Chains", "protein_residues": "Protein residues",
    "residues": "Residues", "waters": "Waters", "atom_inclusion": "Atom inclusion at the contour",
    "refined": "Particles refined", "delta_median_a": ("Defocus change, median", "Å"), "copies": "Copies per particle",
    "rows": "Rows (particle × copy)", "kept": "Particles kept", "frames": "Frames per movie",
}
_SKIP = {"warnings", "error", "figures", "history", "validation", "validation_scope", "map_source", "device", "select_id",
         "next", "files", "apix_header", "run_pid", "fsc_solvent", "map", "mask", "model", "table", "class_table",
         "class_history", "progress", "live", "note"}


def _human(k: str) -> str:
    k = re.sub(r"(\d)_(\d)", r"\1.\2", k)
    k = re.sub(r"_a$", " (Å)", k)
    k = re.sub(r"_a2$", " (Å²)", k)
    k = re.sub(r"_deg$", " (°)", k)
    k = re.sub(r"_s$", " (s)", k)
    k = re.sub(r"_pct$", " (%)", k)
    k = re.sub(r"_gb$", " (GB)", k)
    k = k.replace("_", " ")
    return k[:1].upper() + k[1:]


def label_of(k: str) -> tuple[str, str]:
    lab = _LABEL.get(k)
    if lab is None:
        return _human(k), ""
    return (lab, "") if isinstance(lab, str) else lab


def fmt(v, unit: str = "") -> str:
    """A value as a reader wants it: thousands separators, 4 significant digits, yes / no, the unit after."""
    if v is None or v == "" or (isinstance(v, float) and v != v):
        return NA
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        t = f"{v:,}"
    elif isinstance(v, float):
        t = f"{v:,.0f}" if abs(v) >= 1e4 else f"{float(f'{v:.4g}'):g}"
    elif isinstance(v, (list, tuple)):
        t = ", ".join(fmt(x) for x in v[:12]) + (f" … ({len(v)})" if len(v) > 12 else "")
    else:
        t = str(v)
    return f"{t} {unit}".rstrip() if unit and t != NA else t


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v else None


def numbers(s: dict, src: str) -> list[dict]:
    """The summary's scalars as rows {label, value, key, src}; a {median, min, max} dict as one row; paths, lists and
    bookkeeping left out (they are in the files / appendix)."""
    rows = []
    for k, v in (s or {}).items():
        if k in _SKIP or k.startswith(("seconds_", "run_")) or k.endswith("_seconds"):
            continue
        lab, unit = label_of(k)
        if isinstance(v, dict) and _num(v.get("median")) is not None:
            lo, hi = _num(v.get("min")), _num(v.get("max"))
            txt = fmt(v["median"], unit) + (f" (range {fmt(lo)}–{fmt(hi)})" if lo is not None and hi is not None else "")
            rows.append(dict(label=lab + ", median", value=txt, key=k, src=src))
            continue
        if v is None or isinstance(v, (dict, list)) or v == "":
            continue
        if isinstance(v, str) and (("/" in v and not re.match(r"^\d{3}_", v)) or len(v) > 120):
            continue
        if isinstance(v, float) and re.search(r"share|frac|_before$|_after$|_over_", k) and abs(v) <= 1 and not float(v).is_integer():
            rows.append(dict(label=lab, value=f"{100 * v:.1f} %", key=k, src=src))
            continue
        rows.append(dict(label=lab, value=fmt(v, unit), key=k, src=src))
    return rows


# ============================================================================================ reading
def _row_of(project: Project, j: Job) -> dict:
    """The catalog row's created / updated times (epoch s), {} when the catalog has none."""
    try:
        with project._db() as c:
            r = c.execute("SELECT created, updated FROM jobs WHERE id=?", (j.id,)).fetchone()
        return dict(created=float(r[0]), updated=float(r[1])) if r else {}
    except Exception:                                   # noqa: BLE001 - an old catalog
        return {}


def _date(t) -> str:
    if not _num(t):
        return NA
    return datetime.datetime.fromtimestamp(float(t)).strftime("%Y-%m-%d %H:%M")


def _span(sec) -> str:
    if not _num(sec):
        return NA
    sec = float(sec)
    if sec < 90:
        return f"{sec:.0f} s"
    if sec < 5400:
        return f"{sec / 60:.0f} min"
    return f"{int(sec // 3600)} h {int(sec % 3600 // 60)} min"


def _read_json(path: str, limit: float = 20e6):
    try:
        if not path or os.path.getsize(path) > limit:
            return None
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _log_head(j: Job, n: int = 12) -> list[str]:
    try:
        with open(j.log_path, encoding="utf-8", errors="replace") as f:
            return [next(f).rstrip("\n") for _ in range(n)]
    except (OSError, StopIteration):
        try:
            with open(j.log_path, encoding="utf-8", errors="replace") as f:
                return [x.rstrip("\n") for x in f][:n]
        except OSError:
            return []


def _strip_stamp(line: str) -> str:
    return re.sub(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d( [+-]\d{4})? ", "", line)


def run_info(project: Project, j: Job, s: dict) -> dict:
    """When, where and with what code a job ran: from its parameters, catalog row, job.json and run log."""
    p, row = j.params, _row_of(project, j)
    jj = _read_json(os.path.join(j.path, "job.json")) or {}
    head = _log_head(j)
    code = next((_strip_stamp(x) for x in head if re.search(r"\bCeleris [^ ]*, commit|^.{0,30}Celeris \S+, /", x)), "")
    code = code.replace("Celeris ?", "Celeris").replace("Celeris ,", "Celeris,")
    gpus = next((_strip_stamp(x) for x in head if "GPUs:" in x), "")
    started = _num(p.get("run_started"))
    finished = _num(p.get("run_finished")) or (row.get("updated") if j.status in ("finished", "failed") else None)
    wall = (finished - started) if started and finished and finished >= started else None
    lane = p.get("lane") if isinstance(p.get("lane"), dict) else {}
    where = p.get("cluster_lane") or lane.get("name") or ""
    gpu_text = gpus.replace("GPUs: ", "") if gpus else (
        ", ".join(f"GPU {g}" for g in p["run_gpus"]) if isinstance(p.get("run_gpus"), list) and p["run_gpus"] else
        ("CPU" if p.get("run_device") == "cpu" else ""))
    return dict(created=_date(row.get("created")), started=_date(started), finished=_date(finished),
                wall=_span(wall), method=_span(_num(s.get("seconds"))), host=p.get("run_host") or "",
                gpus=gpu_text, lane=where, cluster=p.get("cluster_where") or "",
                version=code or (f"Celeris {jj['celeris']}" if jj.get("celeris") not in (None, "", "?") else ""),
                gpu_setting=str(p.get("gpus") or ""))


def _figure_title(png: str) -> tuple[str, str]:
    """(title, subtitle) of a figure from its plot data's figure texts, else its file name in words."""
    spec = _read_json(os.path.splitext(png)[0] + ".plot.json", limit=40e6)
    if isinstance(spec, dict):
        tx = [t.get("text", "") for t in spec.get("texts") or [] if float(t.get("y", 0)) > 0.5]
        if tx:
            return tx[0], (tx[1] if len(tx) > 1 else "")
    b = re.sub(r"^j\d{3}_", "", os.path.basename(png))[:-4].replace("_", " ")
    return b[:1].upper() + b[1:], ""


def figure_files(j: Job, spec=None, summary: dict | None = None) -> list[str]:
    """The job's figures (absolute paths): the registry's main figures first, then the summary's list, then the rest
    by name; light / dark variants and per-micrograph figures left out."""
    fig_dir = os.path.join(j.path, "figures")
    found = []
    for d in (fig_dir, j.path):
        try:
            found += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".png")
                      and not f.endswith((".light.png", ".dark.png"))]
        except OSError:
            pass
    base = {os.path.basename(f): f for f in found}

    def key(name):
        n = os.path.basename(name)
        return base.get(n) or base.get(f"j{j.id:03d}_{n}")
    order = [key(n) for n in list(getattr(spec, "figures", ()) or ()) + list((summary or {}).get("figures") or [])]
    out = list(dict.fromkeys([f for f in order if f] + found))
    return out[:FIG_MAX]


def _csv_columns(path: str) -> dict:
    """A small CSV's numeric columns {name: [values]} ({} when unreadable)."""
    import csv
    try:
        if os.path.getsize(path) > 30e6:
            return {}
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    except (OSError, csv.Error, UnicodeDecodeError):
        return {}
    out = {}
    for k in (rows[0].keys() if rows else ()):
        vals = []
        for r in rows:
            try:
                vals.append(float(r[k]))
            except (TypeError, ValueError):
                vals = None
                break
        if vals:
            out[k] = vals
    return out


# per-micrograph columns: (label, unit, as kept); others: their key in words
_MIC_COLS = dict(defocus_a=("Defocus", "µm", 1e-4), astigmatism_a=("Astigmatism", "Å", 1), ctf_fit_a=("CTF fit resolution", "Å", 1),
                 ctf_fit_res_a=("CTF fit resolution", "Å", 1), drift_a=("Total drift", "Å", 1), local_rms_a=("Local motion, r.m.s.", "Å", 1),
                 ctf_score=("CTF fit score", "", 1), ice_ring=("Ice ring (3.7 Å) excess", "", 1),
                 relative_thickness=("Relative ice thickness", "Å", 1), ice_share=("Area that is ice", "", 1),
                 picks=("Picks per micrograph", "", 1), particles=("Particles per micrograph", "", 1),
                 candidates=("Candidates per micrograph", "", 1), threshold=("Pick threshold", "", 1))


def _stats(v: list) -> dict:
    import numpy as np
    a = np.asarray(v, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {}
    return dict(n=int(len(a)), median=float(np.median(a)), min=float(a.min()), max=float(a.max()),
                p05=float(np.percentile(a, 5)), p95=float(np.percentile(a, 95)))


# ============================================================================================ sections
def _sec(key: str, title: str, *blocks, intro: str = "") -> dict:
    return dict(key=key, title=title, intro=intro, blocks=[b for b in blocks if b])


def _kv(rows, src: str = "", title: str = "") -> dict | None:
    rows = [r if isinstance(r, dict) else dict(label=r[0], value=r[1], src=(r[2] if len(r) > 2 else src)) for r in rows
            if r is not None]
    rows = [r for r in rows if r.get("value") not in (None, "")]
    return dict(type="kv", rows=rows, title=title) if rows else None


def _table(head, rows, src: str = "", title: str = "", note: str = "", num_cols=()) -> dict | None:
    return dict(type="table", head=list(head), rows=[list(r) for r in rows], src=src, title=title, note=note,
                num=list(num_cols)) if rows else None


def _map_sym(project, j, s):
    """The symmetry row of a map job's page: a Sharpen / DensityModify map shows its refinement's (voltools.map_symmetry)."""
    from .voltools import map_symmetry
    try:
        return map_symmetry(project, j, s)
    except Exception:                                   # noqa: BLE001 (a page row, never a failed page)
        return s.get("sym") or j.params.get("sym") or None


def _rel(project: Project, p: str) -> str:
    return project.rel(p) if p and os.path.isabs(p) else (p or "")


def _micrograph_section(project, j, s) -> dict | None:
    csvp = j.find("micrographs.csv")
    cols = _csv_columns(csvp) if csvp else {}
    src = _rel(project, csvp) if csvp else ""
    blocks, rows = [], []
    for k, v in cols.items():
        if k not in _MIC_COLS or k in ("picks", "particles", "candidates", "threshold"):
            continue
        lab, unit, f = _MIC_COLS[k]
        st = _stats([x * f for x in v])
        if st:
            rows.append([lab + (f" ({unit})" if unit else ""), fmt(st["median"]), f"{fmt(st['p05'])} – {fmt(st['p95'])}",
                         f"{fmt(st['min'])} – {fmt(st['max'])}", fmt(st["n"])])
            blocks.append(dict(type="hist", title=lab, unit=unit, values=[x * f for x in v], src=src))
    if not rows and not any(k in s for k in ("micrographs", "accepted", "defocus_a")):
        return None
    head = [_kv([("Micrographs", fmt(s.get("micrographs")) if "micrographs" in s else None),
                 ("Accepted", fmt(s.get("accepted")) if "accepted" in s else None),
                 ("Rejected", fmt(s.get("rejected")) if "rejected" in s else None),
                 ("Pixel size (Å/px)", fmt(s.get("apix")) if "apix" in s else None)],
                src=_rel(project, os.path.join(j.path, "summary.json")))]
    tab = _table(["Per micrograph", "median", "5th – 95th percentile", "range", "micrographs"], rows, src=src,
                 num_cols=(1, 2, 3, 4))
    return _sec("micrographs", "Micrographs", *head, tab,
                dict(type="hists", items=blocks[:6], src=src) if blocks else None)


def _picks_section(project, j, s) -> dict | None:
    csvp = j.find("micrographs.csv")
    cols = _csv_columns(csvp) if csvp else {}
    src = _rel(project, csvp) if csvp else ""
    col = "picks" if "picks" in cols else None
    rows = [("Picks", fmt(s.get("picks")) if s.get("picks") is not None else None),
            ("Candidates", fmt(s.get("candidates")) if s.get("candidates") is not None else None),
            ("Micrographs", fmt(s.get("micrographs")) if s.get("micrographs") is not None else None),
            ("Picks per micrograph, mean", fmt(s.get("picks_per_micrograph")) if s.get("picks_per_micrograph") else None),
            ("Particle diameter (Å)", fmt(j.params.get("diameter_a")) if j.params.get("diameter_a") else None),
            ("Threshold", fmt(j.params.get("threshold")) if _num(j.params.get("threshold")) is not None else None)]
    blocks = [_kv(rows, src=_rel(project, os.path.join(j.path, "summary.json")))]
    if col:
        st = _stats(cols[col])
        blocks.append(_kv([("Picks per micrograph, median", fmt(st.get("median"))),
                           ("Picks per micrograph, 5th – 95th percentile", f"{fmt(st.get('p05'))} – {fmt(st.get('p95'))}"),
                           ("Fewest / most on one micrograph", f"{fmt(st.get('min'))} / {fmt(st.get('max'))}")], src=src))
        blocks.append(dict(type="hists", items=[dict(type="hist", title="Picks per micrograph", unit="", values=cols[col],
                                                     src=src)], src=src))
    if not any(b for b in blocks):
        return None
    return _sec("picks", "Picks", *blocks)


def _particles_section(project, j, s) -> dict | None:
    if not any(k in s for k in ("particles", "particles_used", "rows", "images")):
        return None
    src = _rel(project, os.path.join(j.path, "summary.json"))
    rows = [("Particles", fmt(s.get("particles")) if s.get("particles") is not None else None),
            ("Particles in the reconstruction", fmt(s.get("particles_used")) if s.get("particles_used") is not None else None),
            ("Rows (particle × copy)", fmt(s.get("rows")) if s.get("rows") is not None else None),
            ("Box (px)", fmt(s.get("box")) if s.get("box") is not None else None),
            ("Pixel size (Å/px)", fmt(s.get("apix")) if s.get("apix") is not None else None),
            ("Box (Å)", fmt(s.get("box_a")) if s.get("box_a") is not None else None)]
    blocks = [_kv(rows, src=src)]
    og = j.params.get("optics_groups") or s.get("optics_groups")
    if isinstance(og, list) and og:
        blocks.append(_table(["Optics group", "Particles"], [[str(g.get("name", i + 1)) if isinstance(g, dict) else str(g),
                                                             fmt(g.get("particles")) if isinstance(g, dict) else NA]
                                                            for i, g in enumerate(og[:40])], src=_rel(project, os.path.join(j.path, "job.json"))))
    elif isinstance(og, dict) and og:
        blocks.append(_table(["Optics group", "Particles"], [[str(k), fmt(v)] for k, v in list(og.items())[:40]],
                             src=_rel(project, os.path.join(j.path, "job.json"))))
    csvp = j.find("micrographs.csv")
    cols = _csv_columns(csvp) if csvp else {}
    if "particles" in cols:
        blocks.append(dict(type="hists", items=[dict(type="hist", title="Particles per micrograph", unit="",
                                                     values=cols["particles"], src=_rel(project, csvp))],
                           src=_rel(project, csvp)))
    return _sec("particles", "Particles", *blocks)


def _classes2d_section(project, j, s, ctx) -> dict | None:
    src_job = j
    if j.type == "Select":
        try:
            src_job = project.job(j.params.get("source"))
        except (KeyError, ValueError, TypeError):
            return None
        if src_job.type not in ("Class2D", "ClassAverages") or j.params.get("mapscore"):
            return None
    elif j.type not in ("Class2D", "ClassAverages"):
        return None
    table = [r for r in s.get("table", []) if isinstance(r, dict) and "cls" in r] if j is src_job else \
        [r for r in project.summary_of(src_job).get("table", []) if isinstance(r, dict) and "cls" in r]
    blocks = []
    rows = [("Particles", fmt(s.get("particles"))), ("Classes", fmt(s.get("classes")) if s.get("classes") else
                                                     (fmt(len(j.params.get("classes") or [])) if j.type == "Select" else None)),
            ("Mask diameter (Å)", fmt(s.get("mask_a")) if s.get("mask_a") else None),
            ("Finest resolution used (Å)", fmt(s.get("max_res_a")) if s.get("max_res_a") else None)]
    if j.type == "Select":
        rows += [("Classes kept", ", ".join(str(c) for c in j.params.get("classes") or []) or NA),
                 ("Particles left out", fmt(s.get("rejected")) if s.get("rejected") is not None else None),
                 ("Classes from", f"{src_job.name}")]
    blocks.append(_kv(rows, src=_rel(project, os.path.join(j.path, "summary.json"))))
    blocks.append(dict(type="gallery2d", job=j.name, src=_rel(project, src_job.find("classes.mrcs") or "")))
    if table:
        tab = sorted(table, key=lambda r: -(r.get("particles") or 0))
        n = (s.get("particles") if j is src_job and _num(s.get("particles")) else None) \
            or sum(r.get("particles") or 0 for r in tab) or 1
        views = bool((s if j is src_job else project.summary_of(src_job)).get("views"))   # (ClassAverages of 3D
        last = (("View rot (°)", "rot"), ("View tilt (°)", "tilt")) if views else \
            (("Resolution (Å)", "res_a"), ("Confidence", "conf"))                  # poses: view bins, no resolution)
        blocks.append(_table(["Class", "Particles", "Share", last[0][0], last[1][0]],
                             [[str(r["cls"]), fmt(r.get("particles")), f"{100 * (r.get('particles') or 0) / n:.1f} %",
                               fmt(r.get(last[0][1])), fmt(r.get(last[1][1]))] for r in tab[:60]],
                             src=_rel(project, os.path.join(src_job.path, "summary.json")), title="Classes by population",
                             note="" if len(tab) <= 60 else f"The 60 largest of {len(tab)} classes.", num_cols=(1, 2, 3, 4)))
    return _sec("classes2d", "2D classes", *blocks)


def _classes3d_section(project, j, s) -> dict | None:
    table = class_table(s)
    if not table or not has_classes(j):
        return None
    src = _rel(project, os.path.join(j.path, "summary.json"))
    rows = []
    for r in table:
        res = r.get("resolution_solvent_mask_a") or r.get("resolution_a")
        v = r.get("validation") if isinstance(r.get("validation"), dict) else {}
        rows.append([str(r.get("cls")), fmt(r.get("particles")),
                     f"{100 * r['share']:.1f} %" if _num(r.get("share")) is not None else NA, fmt(res),
                     fmt(r.get("cfar")), _vl.short(v.get("status")) or "–"])
    blocks = [_table(["Class", "Particles", "Share", "Resolution (Å)", "cFAR", "Half sets"], rows, src=src,
                     num_cols=(1, 2, 3, 4))]
    rep = s.get("reproducibility")
    if isinstance(rep, dict):
        blocks.append(_kv([(_human(k), fmt(v)) for k, v in rep.items() if not isinstance(v, (dict, list))], src=src,
                          title="Reproducibility of the classes between the half sets"))
    blocks.append(dict(type="gallery3d", job=j.name, src=src))
    return _sec("classes3d", "3D classes", *blocks)


def _main_map(project, j) -> str | None:
    from .jobinputs import map_paths
    try:
        m = map_paths(j, 0, project)
    except Exception:                                   # noqa: BLE001 - a job without a map layout
        return None
    return m.get("map") or m.get("masked")


def _map_section(project, j, s, holds) -> dict | None:
    if ("map" not in holds and j.type not in ("MaskCreate",)) or (has_classes(j) and class_table(s)):
        return None             # several classes: their maps are in the class gallery
    path = j.find("mask.mrc") if j.type == "MaskCreate" else _main_map(project, j)
    src = _rel(project, os.path.join(j.path, "summary.json"))
    rows = [("Box (px)", fmt(s.get("box")) if s.get("box") is not None else None),
            ("Pixel size (Å/px)", fmt(s.get("apix")) if s.get("apix") is not None else None),
            ("Symmetry", _map_sym(project, j, s)),
            ("Map file", _rel(project, path) if path else NA)]
    blocks = [_kv(rows, src=src)]
    if j.type == "MaskCreate":
        blocks.append(_kv([(label_of(k)[0], fmt(v, label_of(k)[1])) for k, v in s.items()
                           if not isinstance(v, (dict, list)) and k not in _SKIP], src=src, title="Mask"))
    if path:
        blocks.append(dict(type="mapviews", path=_rel(project, path), src=_rel(project, path),
                           caption="Projections along z, y and x and the central sections of the "
                                   + ("mask" if j.type == "MaskCreate" else "map") + "."))
    return _sec("map", "Mask" if j.type == "MaskCreate" else "Map", *blocks)


FSC_SET = (("corrected", "resolution_corrected_a", "Corrected (the resolution): tight mask, phase-randomisation corrected"),
           ("tight", "resolution_tight_a", "Tight: the job's solvent mask"),
           ("loose", "resolution_loose_a", "Loose: the tight mask grown by 19 Å plus a 15 Å edge"),
           ("spherical", "resolution_spherical_a", "Spherical: a soft sphere about the particle"),
           ("unmasked", "resolution_unmasked_a", "Unmasked"),
           ("regularised", "resolution_regularised_a", "Regularised halves (secondary, not the resolution): each half map "
            "locally regularised from its own statistics, tight mask, corrected"))



def _fallback(s: dict, fs: dict) -> bool:
    """The summary's reported FSC is rule 2's unmasked fallback (fsc_dip source "unmasked")."""
    fb = (s or {}).get("fsc_dip") or (fs or {}).get("fsc_dip") or {}
    return isinstance(fb, dict) and fb.get("source") == "unmasked"


def _bridge_text(fb) -> str | None:
    """A summary's fsc_dip entry in words: maputil.dip_note, the one formatter."""
    from .maputil import dip_note
    return dip_note(fb) if isinstance(fb, dict) and fb.get("status") and fb.get("dip_a") else None


def _fsc_section(project, j, s) -> dict | None:
    if has_classes(j) and class_table(s):          # per class in the class table
        return None
    fj = j.find("fsc.json")
    d = _read_json(fj) if fj else None
    if not d and not any(k.startswith("resolution_") and s.get(k) is not None for k in s):
        return None
    src_s = _rel(project, os.path.join(j.path, "summary.json"))
    src_f = _rel(project, fj) if fj else ""
    fs = d.get("fsc_set") if isinstance(d, dict) and isinstance(d.get("fsc_set"), dict) else {}
    rows = []
    for name, key, text in FSC_SET:
        v = s.get(key)
        if v is None and name == "corrected":
            v = s.get("resolution_solvent_mask_a") or s.get("resolution_a")
        if v is None:
            v = fs.get(key)
        if v is None and name != "corrected":
            continue
        if name == "corrected" and _fallback(s, fs):       # FSC bridge rule 2: the reported curve is the unmasked one
            text = "Reported (the resolution): the unmasked FSC - the mask is too tight for the mask correction"
        rows.append([text, fmt(v), src_s if s.get(key) is not None or name == "corrected" else src_f])
        if name == "corrected" and _fallback(s, fs):
            mc = (s.get("fsc_dip") or fs.get("fsc_dip") or {}).get("resolution_masked_corrected_a")
            if mc:
                rows.append(["Masked, phase-randomisation corrected (secondary: not measured past the "
                             "randomisation shell)", fmt(mc), src_s])
    blocks = [_table(["FSC curve (0.143)", "Resolution (Å)", "Source"], rows, num_cols=(1,),
                     note="Half-map FSC; the first row is the job's reported resolution (gold standard, 0.143).")]
    extra = [("FSC 0.5 (Å)", fmt(s.get("resolution_fsc05_a") or (s.get("sharpened") or {}).get("resolution_fsc05_a"))
              if (s.get("resolution_fsc05_a") or (isinstance(s.get("sharpened"), dict) and s["sharpened"].get("resolution_fsc05_a"))) else None),
             ("Interpolated 0.143 crossing (Å)", fmt(s.get("resolution_interp_a")) if s.get("resolution_interp_a") else None),
             ("Reporting rule", s.get("resolution_rule") or (d or {}).get("fsc_rule") or None),
             ("Dip past the randomisation shell", _bridge_text(s.get("fsc_dip") or fs.get("fsc_dip"))),
             ("FSC bridge rule", f"{s['fsc_bridge_rule']}: {s.get('fsc_bridge_rule_text', '')}"
              if s.get("fsc_bridge_rule") else None)]
    blocks.append(_kv(extra, src=src_s))
    if isinstance(d, dict) and d.get("curves") and d.get("spatial_frequency_inv_a"):
        blocks.append(dict(type="fsc", src=src_f, x=d["spatial_frequency_inv_a"],
                           curves={k: v for k, v in d["curves"].items() if isinstance(v, list)},
                           main=d.get("main_curve") or "corrected", title=d.get("title", "")))
    df = s.get("directional_fsc")
    if isinstance(df, dict):
        sp = df.get("sphericity") if isinstance(df.get("sphericity"), dict) else {}
        blocks.append(_kv([("cFAR", fmt(df.get("cfar"))), ("Sphericity (FSC 0.143)", fmt(sp.get("0.143")) if sp else None),
                           ("Cones", f"{fmt(df.get('cones'))} of {fmt(df.get('half_angle_deg'))}°" if df.get("cones") else None),
                           ("Directional resolution, best / median / worst (Å)",
                            f"{fmt(df.get('min_res_a'))} / {fmt(df.get('median_res_a'))} / {fmt(df.get('max_res_a'))}")],
                          src=src_s, title="Directional FSC"))
    vc = s.get("view_coverage")
    if isinstance(vc, dict) or s.get("scf") is not None:
        vc = vc if isinstance(vc, dict) else {}
        blocks.append(_kv([("Sampling compensation factor (SCF)", fmt(s.get("scf")) if s.get("scf") is not None else None),
                           ("View directions occupied", f"{100 * vc['occupied']:.0f} %" if _num(vc.get("occupied")) is not None else None),
                           ("Share of particles in the busiest 10 % of directions",
                            f"{100 * vc['top10_share']:.0f} %" if _num(vc.get("top10_share")) is not None else None)],
                          src=src_s, title="Angular distribution"))
    sh = s.get("sharpened") if isinstance(s.get("sharpened"), dict) else ({} if j.type != "Sharpen" else s)
    lr = s.get("local_resolution") if isinstance(s.get("local_resolution"), dict) else (sh.get("local_resolution") if isinstance(sh.get("local_resolution"), dict) else None)
    if lr is None and j.find("localres.json"):
        lr = _read_json(j.find("localres.json"))
    if isinstance(lr, dict) and lr.get("median_a"):
        blocks.append(_kv([("Median (Å)", fmt(lr.get("median_a"))),
                           ("5th – 95th percentile (Å)", f"{fmt(lr.get('p05_a'))} – {fmt(lr.get('p95_a'))}"),
                           ("Window (Å)", fmt(lr.get("window_a")) if lr.get("window_a") else None)],
                          src=src_s, title="Local resolution"))
    if sh and (sh.get("b_factor") is not None or s.get("b_factor") is not None):
        g = sh.get("guinier_fit") if isinstance(sh.get("guinier_fit"), dict) else {}
        blocks.append(_kv([("B-factor applied (Å²)", fmt(sh.get("b_factor", s.get("b_factor")))),
                           ("Sharpened map resolution (Å)", fmt(sh.get("resolution_a")) if sh.get("resolution_a") else None),
                           ("Guinier fit range (Å)", f"{fmt(g.get('from_a'))} – {fmt(g.get('to_a'))}" if g else None),
                           ("Guinier fit r²", fmt(g.get("r2")) if g else None)], src=src_s, title="Sharpening"))
    return _sec("fsc", "Resolution", *blocks)


_MODEL_KEYS = ("map_model_masked_0.5_a", "map_model_0.5_a", "cc_mask", "cc_volume", "cc_peaks", "cc_box", "q_mean",
               "q_expected", "atom_inclusion", "bond_rmsd", "angle_rmsd", "rama_favoured_pct", "rama_allowed_pct",
               "rama_outliers_pct", "rotamer_outliers_pct", "clash_score", "chains", "atoms", "protein_residues", "waters",
               "cc", "confidence", "copies", "resolution_a")


def _compare_input(j):
    """A RefineModel's compare_input.json (the job's own, or the one computed on request in data/NNN/model_input/):
    (path, contents) or None."""
    p = j.find("compare_input.json")
    if not p:
        q = os.path.join(j.data_path, "model_input", "compare_input.json")
        p = q if os.path.isfile(q) else None
    d = _read_json(p) if p else None
    return (p, d) if isinstance(d, dict) and d.get("summary") else None


def _model_section(project, j, s, holds) -> dict | None:
    if not ("model" in holds or j.type in ("ModelValidate", "FitModel", "ModelFromSequence", "Structor", "RefineModel", "ModelMorph", "Interfaces")):
        return None
    src = _rel(project, os.path.join(j.path, "summary.json"))
    from .modelgeom import clash_label, clash_number
    cv, ck = clash_number(s)                           # MolProbity's all-atom clashscore, or named as heavy-atom contacts
    rows = [((clash_label(ck)[0], fmt(cv)) if k == "clash_score" else (label_of(k)[0], fmt(s[k], label_of(k)[1])))
            for k in _MODEL_KEYS if s.get(k) is not None and not isinstance(s.get(k), (dict, list))]
    blocks = [_kv(rows, src=src, title="Model against the map" if rows else "")]
    a, b = s.get("start_geometry"), s.get("final_geometry")
    if isinstance(a, dict) and isinstance(b, dict):
        # restraints.validate's contact count: contact_score_riding (clash_score in geometry stored by older jobs)
        a, b = (dict(g, clash_score=g.get("contact_score_riding", g.get("clash_score"))) if "contact_score_riding" in g or "clash_score" in g
                else g for g in (a, b))
        keys = [k for k in ("bond_rmsd", "angle_rmsd", "rama_favoured_pct", "rama_outliers_pct", "rotamer_outliers_pct",
                            "rotamer_favoured_pct", "clash_score", "cbeta_outliers") if k in a or k in b]
        blocks.append(_table(["Geometry", "Input model", "Refined model"],
                             [[label_of("clash_score_riding")[0] if k == "clash_score" else
                               f"{label_of(k)[0]} ({label_of(k)[1]})" if label_of(k)[1] else label_of(k)[0], fmt(a.get(k)), fmt(b.get(k))]
                              for k in keys], src=src, title="Geometry before and after refinement", num_cols=(1, 2),
                             note="These are the refinement's own restraint numbers: its contact count uses riding "
                                  "hydrogens and the restraints' radii and is not MolProbity's clashscore (the model's "
                                  "clashscore is in the table above); Ramachandran and rotamer numbers use Celeris' Top8000 regions."))
    cmp_ = _compare_input(j)                           # a refinement: input -> refined -> change (compare_input.json)
    if cmp_:
        cpath, cdat = cmp_
        rows = []
        for r in cdat.get("summary") or []:
            a_, b_, d_ = r.get("a"), r.get("b"), r.get("dir", 0)
            if a_ is None and b_ is None:
                continue
            lab, unit = label_of(r["key"])
            ch = ""
            if isinstance(a_, (int, float)) and isinstance(b_, (int, float)):
                x = b_ - a_
                ch = fmt(x) if not d_ or abs(x) < 1e-9 else f"{fmt(x)} ({'better' if x * d_ > 0 else 'worse'})"
            rows.append([f"{lab} ({unit})" if unit else lab, fmt(a_), fmt(b_), ch])
        blocks.append(_table(["Number", "Input model", "Refined model", "Change"], rows, src=_rel(project, cpath),
                             title="Input model → refined model", num_cols=(1, 2, 3),
                             note="Both models scored in the same map, resolution, half maps and contour "
                                  "(modelrefine.write_input_report); better / worse by each number's direction."))
    sc = s.get("side_chains")
    if isinstance(sc, dict) and sc.get("candidates") is not None:
        p = j.find("side_chains.csv")
        csv_src = _rel(project, p) if p else None
        reasons = sc.get("reasons") or {}
        blocks.append(_kv([("Truncated residues (candidates)", fmt(sc.get("candidates"))),
                           ("Side chains built", fmt(sc.get("built"))),
                           ("Kept truncated (density test failed)", fmt(sc.get("kept_truncated"))),
                           ("Not buildable", fmt(sc.get("not_buildable"))),
                           ("Test map", sc.get("test")),
                           ("Residue Q of the candidates, before → after",
                            f"{fmt(sc.get('q_before'))} → {fmt(sc.get('q_after'))}" if sc.get("q_before") is not None else None),
                           ("Reasons kept truncated", "; ".join(f"{k}: {v}" for k, v in reasons.items()) or None)],
                          src=csv_src or src, title="Side chains built where the density supports them"))
    tr = s.get("truncation")
    if isinstance(tr, dict) and tr.get("level"):
        blocks.append(_kv([("Truncated to", str(tr["level"]).upper()),
                           ("Residues truncated", fmt(tr.get("residues"))),
                           ("Only where local resolution is coarser than (Å)", fmt(tr.get("limit_a")) if tr.get("limit_a") else None),
                           ("Atoms before → after", f"{fmt(tr.get('atoms_before'))} → {fmt(tr.get('atoms_after'))}")],
                          src=src, title="Side-chain truncation"))
    mdir = os.path.join(j.path, "models")
    models = sorted(os.listdir(mdir)) if os.path.isdir(mdir) else []
    blocks.append(_kv([("Model", s["model"] if isinstance(s.get("model"), str) else None),
                       ("Map", s["map"] if isinstance(s.get("map"), str) else None),
                       ("Model files written", ", ".join(models) if models else None)], src=src, title="Files"))
    if not any(blocks):
        return None
    return _sec("model", "Atomic model", *blocks)


def _ligand_section(project, j, s) -> dict | None:
    """A Ligand report job's ligands (ligandreport.report_section: its ligands.json, every value with its source)."""
    from .ligandreport import report_section
    return report_section(project, j, s)


def _unexplained_section(project, j, s) -> dict | None:
    """A Find unexplained density job's reproducible blobs (unexplained.report_section: its blobs.json)."""
    from .unexplained import report_section
    return report_section(project, j, s)


def _tomo_section(project, j, s) -> dict | None:
    if not j.type.startswith("Tomo"):
        return None
    ts = _read_json(os.path.join(j.path, "tilt_series.json"))
    src = _rel(project, os.path.join(j.path, "tilt_series.json"))
    blocks = []
    if isinstance(ts, dict):
        series = ts.get("series") if isinstance(ts.get("series"), list) else [v for v in ts.values() if isinstance(v, dict)]
        rows = []
        for x in series[:60]:
            if not isinstance(x, dict):
                continue
            rows.append([str(x.get("name") or x.get("ts") or ""), fmt(x.get("tilts") or x.get("n_tilts")),
                         fmt(x.get("apix")), fmt(x.get("dose_per_tilt") or x.get("dose")),
                         fmt(x.get("axis_deg") or x.get("tilt_axis_deg"))])
        blocks.append(_table(["Tilt series", "Tilts", "Pixel size (Å)", "Dose per tilt (e⁻/Å²)", "Tilt axis (°)"], rows, src=src,
                             num_cols=(1, 2, 3, 4)))
    if not any(blocks):
        return None
    return _sec("tomo", "Tilt series and tomograms", *blocks)


# ============================================================================================ build
def _settings(project, j) -> dict:
    """{changed: [{label, value, key, help}], all: [...], preset: {type, name, description, values, version},
    dropped: [names]}."""
    from . import report as rp
    from .uimeta import TYPES
    from .jobspec import schema
    fields = (TYPES.get(j.type) or {}).get("fields", {})
    cls = rp._settings_class(j.type)
    helps = {f["name"]: f["help"] for f in schema(cls)} if cls is not None else {}
    rows = []
    for r in rp.setting_rows(j):
        f = fields.get(r["key"]) or {}
        rows.append(dict(r, value="not set" if r.get("value") in ("None", None) else r["value"],
                         help=f.get("help") or helps.get(r["key"], ""), section=f.get("section", ""),
                         level=f.get("level", "")))
    preset, dropped = None, []
    try:
        from .jobpresets import non_default
        from .jobspec import settings_of, version_of
        if cls is not None:
            vals = dataclasses.asdict(settings_of(j, cls))
            vals, dropped = non_default(j.type, {k: v for k, v in vals.items() if k not in ("gpus",)})
            preset = dict(type=j.type, name=f"from {j.name}", description=f"Settings of {j.type} {j.name}",
                          values=vals, version=version_of(cls))
    except Exception:                                   # noqa: BLE001 - a settings class that cannot be read
        preset = None
    return dict(changed=[r for r in rows if r["changed"]], all=rows, preset=preset, dropped=dropped)


def _lineage(project, j) -> list[dict]:
    from . import report as rp
    try:
        jobs = [project.job(n) for n in reversed(project.lineage(j.id))]
        jobs = sorted(jobs, key=lambda x: x.id)
        st = rp.steps(project, jobs, [j.id], {}, {})
    except Exception:                                   # noqa: BLE001 - an odd chain: just the names
        return []
    out = []
    for r in st:
        out.append(dict(n=r["n"], name=r["name"], type=r["type"], title=r["title"], label=r["label"], status=r["status"],
                        key=r["key"], came=r["came"], came_unit=r["came_unit"], out=r["out"], unit=r["unit"],
                        seconds=r["seconds"], quality=r["quality"], inputs=[f"{i:03d}" for i in r["inputs"]],
                        changed=r["chips"], this=r["id"] == j.id))
    return out


def _methods(project, j) -> dict:
    from . import citations, report as rp
    try:
        refs = citations.for_jobs([(j.type, rp._with_defaults(j))])
    except Exception:                                   # noqa: BLE001
        refs = []
    num = {r.key: i for i, r in enumerate(refs, 1)}
    try:
        p = rp.paragraph_parts(project, j, 1, num)
        text = re.sub(r"^\*\*.*?\*\*\s*", "", rp.paragraph_markdown(p), count=1, flags=re.S)
    except Exception:                                   # noqa: BLE001
        p, text = {}, ""
    return dict(text=text, references=[dict(n=i, text=r.text, link=r.link, used_for=r.used_for)
                                       for i, r in enumerate(refs, 1)])


def _files(project, j) -> list[dict]:
    """The job folder's files and data/NNN's sub-folders with their sizes (bytes), largest kinds marked."""
    out = []
    for dp, dn, fn in os.walk(j.path):
        dn[:] = [d for d in dn if d not in ("staging",)]
        for f in fn:
            p = os.path.join(dp, f)
            try:
                if os.path.islink(p):
                    continue
                size = os.path.getsize(p)
            except OSError:
                continue
            rel = project.rel(p)
            out.append(dict(path=rel, size=size, large=size > SMALL_FILE or f.lower().endswith(LARGE_EXT)
                            or "/particles/" in rel or "/picks/" in rel, kind=_file_kind(f)))
    if os.path.isdir(j.data_path):
        for e in sorted(os.listdir(j.data_path)):
            p = os.path.join(j.data_path, e)
            size = _du(p)
            out.append(dict(path=project.rel(p) + ("/" if os.path.isdir(p) else ""), size=size, large=True,
                            kind="folder" if os.path.isdir(p) else _file_kind(e)))
    return sorted(out, key=lambda r: (r["path"].startswith("data/"), r["path"]))


def _du(path: str) -> int:
    if os.path.isfile(path):
        return os.path.getsize(path)
    n = 0
    for dp, _, fs in os.walk(path):
        for f in fs:
            q = os.path.join(dp, f)
            if not os.path.islink(q):
                try:
                    n += os.path.getsize(q)
                except OSError:
                    pass
    return n


def _file_kind(f: str) -> str:
    e = os.path.splitext(f)[1].lower()
    return {".mrc": "map", ".mrcs": "image stack", ".png": "figure", ".json": "data", ".csv": "table", ".star": "RELION",
            ".xml": "data", ".cif": "model", ".pdb": "model", ".npz": "table", ".log": "log", ".bild": "ChimeraX",
            ".cxc": "ChimeraX"}.get(e, e.lstrip(".") or "file")


def log_excerpt(j: Job, n: int = 80) -> list[str]:
    """The run log's first n/4 lines, its warning / error lines and its last n/2 lines (with "…" between)."""
    from .filesend import open_checked
    try:                                         # (a missing log, or a planted link: filesend.project_file; read
        with open_checked(j.root, j.log_path) as fb, \
                io.TextIOWrapper(fb, encoding="utf-8", errors="replace") as f:   # through the checked descriptor)
            lines = [x.rstrip("\n") for x in f]
    except Exception:                            # noqa: BLE001 - HTTPException (not served), OSError: no excerpt
        return []
    if len(lines) <= n:
        return lines
    head, tail = lines[:n // 4], lines[-n // 2:]
    mid = [x for x in lines[n // 4:-n // 2] if re.search(r"warn|error|traceback|failed", x, re.I)][:n // 4]
    return head + ["…"] + mid + (["…"] if mid else []) + tail


def _add_checked(z: zipfile.ZipFile, root: str, p: str, arc: str) -> bool:
    """p into the archive as arc when the dashboard would serve it, read through the descriptor that was checked
    (filesend.open_checked: a folder replaced by a link after the check gives nothing); the file's time and the
    archive's compression as ZipFile.write keeps them. False: left out."""
    import stat
    from .filesend import open_checked
    try:
        fh = open_checked(root, p)
    except Exception:                            # noqa: BLE001 - HTTPException (not served), OSError (gone)
        return False
    with fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode):
            return False
        t = time.localtime(st.st_mtime)
        zi = zipfile.ZipInfo(arc, date_time=t[:6] if t.tm_year >= 1980 else (1980, 1, 1, 0, 0, 0))
        zi.compress_type = z.compression
        zi.external_attr = (stat.S_IMODE(st.st_mode) | stat.S_IFREG) << 16
        zi.file_size = st.st_size
        with z.open(zi, "w", force_zip64=st.st_size >= zipfile.ZIP64_LIMIT) as w:
            shutil.copyfileobj(fh, w, 1 << 20)
    return True


def build(project: Project, job, options: Options | dict | None = None) -> dict:
    """The report's data for one job (see the module's docstring). A pure read: catalog, summaries, small files."""
    from . import report as rp
    from .jobinputs import _reg, type_holds
    from .jobspec import key_of
    from .uimeta import TYPES, display_name
    o = options if isinstance(options, Options) else Options.of(project, options)
    with project.batch():
        j = project.job(job)
        s = project.summary_of(j)
        reg = _reg()
        spec = reg.get(j.type)
        holds = tuple(type_holds(j.type, reg)) if j.type in reg else ()
        sum_src = project.rel(os.path.join(j.path, "summary.json"))
        info = run_info(project, j, s)
        validation = rp._validation(s)
        from .notes import notes_only, warnings_only
        allw = [str(w) for w in (s.get("warnings") or []) if isinstance(w, (str, int, float))]
        warnings, notes = warnings_only(allw), notes_only(allw)     # notes (a check that could not decide): apart
        if s.get("error"):
            warnings.insert(0, f"The job failed: {s['error']}")
        sections = []
        for fn in (lambda: _micrograph_section(project, j, s) if ("micrographs" in holds or j.type in
                                                                     ("MotionCtf", "Curate", "ImportMicrographs")) else None,
                   lambda: _picks_section(project, j, s) if ("picks" in holds or j.type in _pick_job_types()) else None,
                   lambda: _classes2d_section(project, j, s, None),
                   lambda: _particles_section(project, j, s) if (("images" in holds or "poses" in holds or
                                                                 j.type in ("TomoExtract", "Select"))
                                                                and not any(x["key"] == "classes2d" for x in sections)) else None,
                   lambda: _classes3d_section(project, j, s),
                   lambda: _map_section(project, j, s, holds),
                   lambda: _fsc_section(project, j, s) if ("map" in holds or "halves" in holds) else None,
                   lambda: _model_section(project, j, s, holds),
                   lambda: _ligand_section(project, j, s),
                   lambda: _unexplained_section(project, j, s),
                   lambda: _tomo_section(project, j, s)):
            try:
                sec = fn()
            except Exception as e:                      # noqa: BLE001 - one section must not lose the report
                sec = _sec("error", "Section not available", dict(type="text", text=f"({type(e).__name__}: {e})"))
            if sec and sec["blocks"]:
                sections.append(sec)
        figs = []
        if o.figures:
            for f in figure_files(j, spec, s):
                t, sub = _figure_title(f)
                figs.append(dict(path=project.rel(f), title=t, subtitle=sub,
                                 data=project.rel(os.path.splitext(f)[0] + ".plot.json")
                                 if os.path.exists(os.path.splitext(f)[0] + ".plot.json") else "",
                                 light=project.rel(os.path.splitext(f)[0] + ".light.png")
                                 if os.path.exists(os.path.splitext(f)[0] + ".light.png") else ""))
        names = [os.path.basename(f["path"]) for f in figs]
        blocks = [b for sec in sections for b in sec["blocks"]]
        if any(b.get("type") == "mapviews" for b in blocks):        # the report's own map views are larger
            figs = [f for f in figs if not f["path"].endswith(("map_views.png", "map_views_masked.png"))]
        if any(re.search(r"(^|_)fsc\.png$", n) for n in names):     # the job's FSC figure marks its crossings
            for sec in sections:
                sec["blocks"] = [b for b in sec["blocks"] if b.get("type") != "fsc"]
        meta = TYPES.get(j.type) or {}
        settings = _settings(project, j)
        pj = _read_json(os.path.join(project.root, "project.json")) or {}
        try:
            from .sample import derived, is_empty, read as read_sample
            smp = read_sample(project)
            sample = None if is_empty(smp) else dict(name=smp.get("name", ""), line=derived(smp)["summary"])
        except Exception:                               # noqa: BLE001
            sample = None
        from .project import code_version
        cv = code_version()
        return dict(
            version=1, made=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            made_with="Celeris" + (f" {cv['version']}" if cv.get("version") else "")
            + (f", commit {cv['commit'][:10]}" if cv.get("commit") else ""),
            options=dataclasses.asdict(o),
            project=dict(name=str(pj.get("name") or os.path.basename(project.root.rstrip("/"))), root=project.root),
            sample=sample,
            job=dict(id=j.id, n=f"{j.id:03d}", name=j.name, type=j.type, title=display_name(j.type), label=j.label,
                     status=j.status, blurb=meta.get("blurb", ""), holds=list(holds),
                     inputs=[project.job(i).name for i in j.inputs if _exists(project, i)]),
            run=info, key=key_of(j.type, s), numbers=numbers(s, sum_src), warnings=warnings, notes=notes,
            validation=validation, validation_line=_vl.report_line(s),
            lineage=_lineage(project, j), settings=settings, sections=sections, figures=figs,
            methods=_methods(project, j), files=_files(project, j),
            log=log_excerpt(j, o.log_lines) if o.log else [],
            sources=dict(summary=sum_src, job=project.rel(os.path.join(j.path, "job.json")),
                         log=project.rel(j.log_path) if os.path.exists(j.log_path) else ""),
            summary=s)


def _exists(project, i) -> bool:
    try:
        project.job(i)
        return True
    except (KeyError, ValueError):
        return False


# ============================================================================================ pictures
class Pictures:
    """Pictures of a report, made once per render (and reused by the bundle): PNG bytes by key, how each was made."""

    def __init__(self, project: Project):
        self.project, self.png, self.how, self.notes = project, {}, {}, {}

    def _abs(self, rel: str) -> str:
        return pathmap.join(self.project.root, rel)

    def figure(self, rel: str) -> tuple[bytes | None, str]:
        if rel not in self.png:
            from .figlight import light_png
            path = self._abs(rel)
            from .filesend import served

            def opened(p):                              # (a planted link: filesend.project_file; its sidecars too)
                try:
                    return served(self.project.root, p)
                except Exception:                       # noqa: BLE001 - HTTPException: not served
                    raise OSError(f"{os.path.basename(p)}: not a file of the project") from None
            try:
                real = opened(path)
                b, how = light_png(path, opened=opened)
                if b is None:
                    with open(real, "rb") as f:
                        b, how = f.read(), "dark"
            except Exception as e:                      # noqa: BLE001 - a figure that cannot be read or drawn
                b, how = None, f"error: {e}"
            self.png[rel], self.how[rel] = b, how
        return self.png[rel], self.how[rel]

    def map_views(self, rel: str) -> dict | None:
        key = "views:" + rel
        if key not in self.png:
            from .gallery import map_views
            try:
                from .viewframe import choose
                path = self._abs(rel)
                self.png[key] = map_views(path, px=220, frame_a=choose(self.project, path)[0])
            except Exception as e:                      # noqa: BLE001
                self.png[key], self.notes[key] = None, str(e)
        return self.png[key]

    def surface(self, rel: str) -> bytes | None:
        key = "surface:" + rel
        if key not in self.png:
            from .gallery import map_snapshot
            try:
                from .viewframe import choose
                path = self._abs(rel)
                self.png[key] = map_snapshot(path, px=300, theme="light", frame_a=choose(self.project, path)[0])[0]
            except Exception as e:                      # noqa: BLE001
                self.png[key], self.notes[key] = None, str(e)
        return self.png[key]

    def gallery(self, job: str) -> dict | None:
        key = "gallery:" + job
        if key not in self.png:
            from .gallery import class_gallery
            try:
                self.png[key] = class_gallery(self.project, job)
            except Exception as e:                      # noqa: BLE001
                self.png[key], self.notes[key] = None, str(e)
        return self.png[key]

    def chart(self, key: str, draw) -> bytes | None:
        if key not in self.png:
            try:
                self.png[key] = _light_figure(draw)
            except Exception as e:                      # noqa: BLE001
                self.png[key], self.notes[key] = None, str(e)
        return self.png[key]


def _light_figure(draw) -> bytes:
    """draw(fig, T) on a light-theme matplotlib figure -> PNG bytes (white paper)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import plotstyle as ps
    with ps._lock:
        ps.apply("light")
        try:
            fig = plt.figure()
            draw(fig, ps.T)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=150, facecolor="#ffffff")
            plt.close(fig)
            return buf.getvalue()
        finally:
            ps.apply(ps.DEFAULT)


def _hist_draw(items):
    def draw(fig, T):
        import numpy as np
        n = len(items)
        cols = min(3, n)
        rows = (n + cols - 1) // cols
        fig.set_size_inches(2.55 * cols, 1.95 * rows)
        for i, it in enumerate(items):
            ax = fig.add_subplot(rows, cols, i + 1)
            v = np.asarray(it["values"], float)
            v = v[np.isfinite(v)]
            ax.hist(v, bins=min(40, max(8, int(len(v) ** 0.5))), color=T.series[0], linewidth=0)
            ax.set_title(it["title"], fontsize=8.5, loc="left", color=T.ink)
            ax.set_xlabel(it.get("unit") or "", fontsize=7.5, color=T.ink2)
            ax.tick_params(labelsize=7, colors=T.ink3)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.grid(axis="y", color=T.grid, lw=0.5)
            ax.set_axisbelow(True)
        fig.tight_layout(pad=0.6)
    return draw


def _fsc_draw(b):
    def draw(fig, T):
        import numpy as np
        fig.set_size_inches(6.4, 3.0)
        ax = fig.add_subplot(1, 1, 1)
        x = np.asarray(b["x"], float)
        names = list(b["curves"])
        main = b.get("main") if b.get("main") in names else (names[0] if names else "")
        order = [main] + [k for k in names if k != main]
        for i, k in enumerate(order):
            y = np.asarray(b["curves"][k], float)
            m = min(len(x), len(y))
            reg = k == "regularised"           # fscset.regularised_fsc: secondary, dashed in the main curve's colour
            ax.plot(x[:m], y[:m], lw=2.0 if k == main else 1.1, color=T.series[0 if reg else i % len(T.series)],
                    ls="--" if reg else "-", label="regularised halves" if reg else k.replace("_", " "))
        ax.axhline(0.143, color=T.ink3, lw=0.7, ls="--")
        ax.axhline(0.5, color=T.ink3, lw=0.5, ls=":")
        top = float(np.nanmax(x)) if len(x) else 1.0
        ax.set_ylim(-0.05, 1.02)
        ax.set_xlim(0, top)
        ax.set_xlabel("spatial frequency (1/Å)", fontsize=8, color=T.ink2)
        ax.set_ylabel("FSC", fontsize=8, color=T.ink2)
        ax.tick_params(labelsize=7.5, colors=T.ink3)
        ticks = [t for t in (30, 15, 10, 7, 5, 4, 3.5, 3, 2.5, 2, 1.5) if 1 / t <= top]
        sec = ax.twiny()
        sec.set_xlim(ax.get_xlim())
        sec.set_xticks([1 / t for t in ticks])
        sec.set_xticklabels([f"{t:g}" for t in ticks])
        sec.set_xlabel("resolution (Å)", fontsize=8, color=T.ink2)
        sec.tick_params(labelsize=7.5, colors=T.ink3)
        for a in (ax, sec):
            a.spines["right"].set_visible(False)
        ax.grid(axis="y", color=T.grid, lw=0.5)
        ax.legend(fontsize=7.5, frameon=False, loc="upper right")
        fig.tight_layout(pad=0.6)
    return draw


# ============================================================================================ HTML
CSS = r"""
:root{--ink:#1d2129;--ink2:#4a5160;--ink3:#7a8190;--line:#d9dce2;--rule:#eceef2;--accent:#1c5cab;--paper:#fff;
--ok:#1f7a4a;--warn:#9a6200;--bad:#b42318;--well:#f5f6f8}
*{box-sizing:border-box}
html{background:#e9ebef}
body{margin:0;color:var(--ink);background:#e9ebef;font:10pt/1.5 "Inter","Segoe UI","Helvetica Neue",Helvetica,Arial,sans-serif;
font-variant-numeric:tabular-nums;-webkit-print-color-adjust:exact;print-color-adjust:exact}
.doc{max-width:210mm;margin:24px auto;background:var(--paper);box-shadow:0 1px 4px rgba(0,0,0,.12);padding:18mm 17mm}
h1,h2,h3,h4{font-weight:600;line-height:1.25;color:var(--ink);margin:0}
h2{font-size:14.5pt;margin:26px 0 10px;padding-bottom:5px;border-bottom:1.5px solid var(--ink);break-after:avoid}
h3{font-size:11.5pt;margin:18px 0 7px;break-after:avoid}
h4{font-size:8.5pt;margin:14px 0 5px;color:var(--ink2);text-transform:uppercase;letter-spacing:.05em;break-after:avoid}
.num{color:var(--ink3);font-weight:500;margin-right:.55em}
p{margin:6px 0 10px}
a{color:var(--accent);text-decoration:none}
code{font:8.5pt "DejaVu Sans Mono",Menlo,Consolas,monospace}
.src{font-size:7.3pt;color:var(--ink3);margin:3px 0 12px;overflow-wrap:anywhere}
.src::before{content:"Source: "}
table{border-collapse:collapse;width:100%;margin:6px 0 4px;font-size:8.8pt}
th{text-align:left;font-weight:600;color:var(--ink2);border-bottom:1px solid var(--ink);padding:5px 7px 4px;font-size:7.6pt;
text-transform:uppercase;letter-spacing:.04em;vertical-align:bottom}
td{border-bottom:1px solid var(--rule);padding:4px 7px;vertical-align:top;overflow-wrap:anywhere}
thead{display:table-header-group}
td.n,th.n{text-align:right;white-space:nowrap}
table.kv td:first-child{color:var(--ink2);width:44%}
table.kv td:last-child{font-weight:500}
.tnote{font-size:7.8pt;color:var(--ink2);margin:2px 0 0}
.help{display:block;font-size:7.6pt;color:var(--ink3);font-weight:400;margin-top:1px;line-height:1.35}
.na{color:var(--ink3);font-style:italic;font-weight:400}
.chg{font-weight:600}
.cover{display:flex;flex-direction:column;break-after:page;margin-bottom:28px}
.brand{display:flex;align-items:center;justify-content:space-between;gap:16px;padding-bottom:12px;border-bottom:1px solid var(--line)}
.brand img{max-height:15mm;max-width:60mm;display:block;margin-bottom:4px}
.brand .org{font-size:11pt;font-weight:600;color:var(--ink2)}
.brand .kind{font-size:8pt;color:var(--ink3);text-transform:uppercase;letter-spacing:.1em}
.title{margin:18mm 0 6mm}
.title .eyebrow{font-size:8.5pt;color:var(--accent);text-transform:uppercase;letter-spacing:.12em;font-weight:600}
.title h1{font-size:25pt;margin:6px 0 5px;letter-spacing:-.01em}
.title .sub{font-size:11.5pt;color:var(--ink2)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(36mm,1fr));gap:8px;margin:2mm 0 7mm}
.tile{background:var(--well);border-radius:4px;padding:10px 12px;break-inside:avoid}
.tile .v{font-size:14pt;font-weight:600;line-height:1.2;overflow-wrap:anywhere}
.tile .l{font-size:7.6pt;color:var(--ink2);margin-top:3px;text-transform:uppercase;letter-spacing:.04em}
.coverpic{text-align:center;margin:0 0 6mm}
.coverpic img{max-width:100%;max-height:52mm}
.facts{margin-top:auto}
.facts table.kv td{padding:3px 7px;font-size:8.6pt}
.callout{border-left:3px solid var(--ink3);background:var(--well);padding:8px 12px;margin:8px 0 12px;break-inside:avoid;font-size:9.2pt}
.callout.warn{border-color:var(--warn);background:#fdf6e9}
.callout.ok{border-color:var(--ok);background:#edf7f1}
.callout.bad{border-color:var(--bad);background:#fdeeed}
.callout ul{margin:4px 0 0;padding-left:18px}
.callout b{font-weight:600}
figure{margin:10px 0 16px;break-inside:avoid;text-align:center}
figure>img{max-width:100%;height:auto;max-height:205mm}
figcaption{text-align:left;font-size:8.3pt;color:var(--ink2);margin-top:5px;line-height:1.4}
figcaption b{color:var(--ink)}
figcaption .how{color:var(--ink3);overflow-wrap:anywhere}
.views{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;break-inside:avoid}
.views div{text-align:center;font-size:7.3pt;color:var(--ink3)}
.views img{width:100%;aspect-ratio:1;object-fit:contain;background:#000;border-radius:2px;display:block;margin-bottom:2px}
.gal{display:grid;grid-template-columns:repeat(auto-fill,minmax(22mm,1fr));gap:6px}
.gal.g3d{grid-template-columns:repeat(auto-fill,minmax(52mm,1fr))}
.cls{break-inside:avoid;font-size:7.1pt;color:var(--ink2);text-align:center;line-height:1.3}
.cls img{width:100%;aspect-ratio:1;display:block;background:#000;border-radius:2px;margin-bottom:2px}
.cls .tri{display:grid;grid-template-columns:repeat(3,1fr);gap:2px}
.cls.out{opacity:.35}
.cls.kept img{outline:2px solid var(--accent);outline-offset:-2px}
.toc{margin:6px 0 18px;columns:2;column-gap:12mm;font-size:9.3pt}
.toc div{break-inside:avoid;padding:1px 0}
.toc a{color:var(--ink)}
.toc .l2{padding-left:16px;color:var(--ink2);font-size:8.8pt}
.toc .l2 a{color:var(--ink2)}
pre.log{font:7.3pt/1.35 "DejaVu Sans Mono",Menlo,Consolas,monospace;background:var(--well);padding:8px 10px;
white-space:pre-wrap;overflow-wrap:anywhere;border-radius:3px}
.methods p{text-align:justify;hyphens:auto}
ol.refs{font-size:8.4pt;padding-left:20px}
ol.refs li{margin-bottom:5px;overflow-wrap:anywhere}
.lineage td:first-child{white-space:nowrap}
tr.this td{background:#eef4fc;font-weight:600}
.chapter{break-before:page}
.end{margin-top:20px;font-size:7.6pt;color:var(--ink3);border-top:1px solid var(--line);padding-top:6px;overflow-wrap:anywhere}
@media print{
 html,body{background:#fff}
 .doc{max-width:none;margin:0;padding:0;box-shadow:none}
 .cover{min-height:252mm;margin-bottom:0}
 a{color:var(--ink)}
}
@media (max-width:700px){.doc{padding:16px;margin:0}.toc{columns:1}}
"""

PAGE_CSS = """
@page{size:A4;margin:19mm 15mm 17mm 15mm;
 @top-left{content:%(hl)s;font:7.5pt Helvetica,Arial,sans-serif;color:#7a8190}
 @top-right{content:%(hr)s;font:7.5pt Helvetica,Arial,sans-serif;color:#7a8190}
 @bottom-left{content:%(fl)s;font:7.5pt Helvetica,Arial,sans-serif;color:#7a8190}
 @bottom-right{content:"Page " counter(page) " of " counter(pages);font:7.5pt Helvetica,Arial,sans-serif;color:#7a8190}}
@page:first{@top-left{content:none}@top-right{content:none}}
"""


def _e(x) -> str:
    return html.escape("" if x is None else str(x), quote=True)


def _uri(b: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(b).decode()}"


def _val(v) -> str:
    return f'<span class="na">{NA}</span>' if v in (None, "", NA) else _e(v)


def _md(text: str) -> str:
    """The little markdown the methods paragraphs use: **bold**, *italic*, `code`."""
    t = _e(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)\*(?!\w)", r"<i>\1</i>", t)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", t)


def _natural_width(png: bytes, scale: float = 0.82) -> str:
    """A figure's width on the page: its own size in inches (from the PNG's dpi) x scale, never wider than the text."""
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(png))
        dpi = float((im.info.get("dpi") or (110, 110))[0]) or 110.0
        return f"{im.size[0] / dpi * scale:.2f}in"
    except Exception:                                   # noqa: BLE001 - the browser's own size then
        return ""


def _css_str(s: str) -> str:
    """A CSS string literal that cannot end the <style> element it sits in: < and > as CSS escapes (a footer of
    "</style><script>..." ran as script on the dashboard's origin)."""
    return '"' + (str(s).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ")
                  .replace("<", "\\3c ").replace(">", "\\3e ")) + '"'


def _bytes(n) -> str:
    n = float(n or 0)
    for u in ("B", "kB", "MB", "GB"):
        if n < 1000:
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1000
    return f"{n:.1f} TB"


class _Html:
    def __init__(self, pics: Pictures, data_list: list[dict]):
        self.pics, self.data_list, self.out, self.toc, self.fig_n = pics, data_list, [], [], 0
        self.pictures = data_list[0]["options"].get("pictures", True)

    def w(self, s: str):
        self.out.append(s)

    def head(self, level: int, number: str, title: str):
        anchor = "s" + number.replace(".", "-")
        self.toc.append((level, number, title, anchor))
        tag = {1: "h2", 2: "h3"}.get(level, "h4")
        self.w(f'<{tag} id="{anchor}"><span class="num">{_e(number)}</span>{_e(title)}</{tag}>')

    @staticmethod
    def src(src: str) -> str:
        return f'<div class="src">{_e(src)}</div>' if src else ""

    # ----------------------------------------------------------------------------------------------- blocks
    def kv(self, b: dict):
        if b.get("title"):
            self.w(f"<h4>{_e(b['title'])}</h4>")
        self.w('<table class="kv">' + "".join(f"<tr><td>{_e(r['label'])}</td><td>{_val(r['value'])}</td></tr>"
                                              for r in b["rows"]) + "</table>")
        srcs = list(dict.fromkeys(r.get("src", "") for r in b["rows"] if r.get("src")))
        self.w(self.src("; ".join(srcs)))

    def table(self, b: dict):
        if b.get("title"):
            self.w(f"<h4>{_e(b['title'])}</h4>")
        num = set(b.get("num") or ())
        keep = [i for i in range(len(b["head"])) if i == 0 or any(r[i] not in (None, "", NA, "–") for r in b["rows"]
                                                                  if i < len(r))]
        h = "".join(f'<th class="{"n" if i in num else ""}">{_e(b["head"][i])}</th>' for i in keep)
        rows = "".join("<tr>" + "".join(f'<td class="{"n" if i in num else ""}">{_val(r[i] if i < len(r) else None)}</td>'
                                        for i in keep) + "</tr>" for r in b["rows"])
        self.w(f"<table><thead><tr>{h}</tr></thead><tbody>{rows}</tbody></table>")
        if b.get("note"):
            self.w(f'<p class="tnote">{_e(b["note"])}</p>')
        self.w(self.src(b.get("src", "")))

    def figure_img(self, png, title: str, sub: str = "", src: str = "", how: str = "", width: str = ""):
        self.fig_n += 1
        if png is None:
            self.w(f'<p class="na">Figure {self.fig_n} ({_e(title)}): picture {NA}'
                   f'{" (" + _e(how) + ")" if how else ""}.</p>')
            return
        if not width:
            width = _natural_width(png)
        style = f' style="width:{width}"' if width else ""
        cap = f"<b>Figure {self.fig_n}.</b> {_e(title)}" + (f" — {_e(sub)}" if sub else "") + "."
        notes = {"redrawn": "redrawn in the light theme from its plot data", "light": "light version written by the job",
                 "dark": "as written by the job: no light version or plot data"}.get(how, "")
        notes = "; ".join(x for x in (notes, ("source: " + src) if src else "") if x)
        self.w(f'<figure><img src="{_uri(png)}" alt="{_e(title)}"{style}><figcaption>{cap}'
               + (f' <span class="how">({_e(notes)})</span>' if notes else "") + "</figcaption></figure>")

    def hists(self, b: dict):
        items = b["items"]
        png = self.pics.chart("hist:" + "|".join(i["title"] for i in items) + ":" + b.get("src", ""), _hist_draw(items))
        self.figure_img(png, "Distributions per micrograph" if len(items) > 1 else items[0]["title"],
                        ", ".join(i["title"] for i in items) if len(items) > 1 else "", src=b.get("src", ""))

    def fsc(self, b: dict):
        png = self.pics.chart("fsc:" + b.get("src", ""), _fsc_draw(b))
        self.figure_img(png, "Fourier shell correlation between the half maps",
                        "dashed line 0.143, dotted line 0.5", src=b.get("src", ""))

    def mapviews(self, b: dict):
        if not self.pictures:
            return
        mv = self.pics.map_views(b["path"])
        if not mv:
            self.w(f'<p class="na">Map views {NA} ({_e(self.pics.notes.get("views:" + b["path"], ""))}).</p>')
            return
        self.fig_n += 1
        cells = "".join(f'<div><img src="{v["src"]}" alt="{_e(v["label"])}">{_e(v["label"])}</div>' for v in mv["views"])
        self.w(f'<figure><div class="views">{cells}</div><figcaption><b>Figure {self.fig_n}.</b> {_e(b.get("caption", ""))} '
               f'Box {_e(mv["box"][0])} px at {fmt(mv["apix"])} Å/px; views cropped to {_e(mv["crop"])} px about the '
               f'centre. <span class="how">(source: {_e(b["src"])})</span></figcaption></figure>')

    def gallery(self, b: dict, three_d: bool):
        if not self.pictures:
            return
        g = self.pics.gallery(b["job"])
        if not g or not g.get("classes"):
            why = self.pics.notes.get("gallery:" + b["job"], "")
            self.w(f'<p class="na">Class pictures {NA}{" (" + _e(why) + ")" if why else ""}.</p>')
            return
        chosen = set(g["chosen"]) if g.get("chosen") is not None else None
        limit = 60 if three_d else 120
        cells = []
        for c in g["classes"][:limit]:
            cl = "cls" + ("" if chosen is None else (" kept" if c["cls"] in chosen else " out"))
            share = f"{100 * c['share']:.1f} %" if _num(c.get("share")) is not None else ""
            res = f"{fmt(c['res'])} Å" if _num(c.get("res")) else ""
            imgs = c.get("images") or []
            if three_d:
                pic = ('<div class="tri">' + "".join(f'<img src="{s}" alt="">' for s in imgs) + "</div>") if imgs else \
                    '<div class="na">no map</div>'
            else:
                pic = f'<img src="{imgs[0]}" alt="">' if imgs else ""
            cells.append(f'<div class="{cl}">{pic}<b>{c["cls"]}</b> · {fmt(c.get("n"))}<br>'
                         f'{" · ".join(x for x in (share, res) if x)}</div>')
        self.fig_n += 1
        what = ("Each class: projections of its map along z, y and x; class number, particles, share, resolution."
                if three_d else "Class averages, largest first: class number, particles, share"
                                + (", resolution" if any(_num(c.get("res")) for c in g["classes"]) else "") + ".")
        if chosen is not None:
            what += " The classes this selection kept are outlined; the others are faded."
        if len(g["classes"]) > limit:
            what += f" {len(g['classes']) - limit} smaller classes are not shown."
        self.w(f'<figure><div class="gal{" g3d" if three_d else ""}">{"".join(cells)}</div><figcaption><b>Figure '
               f'{self.fig_n}.</b> {_e(what)} <span class="how">(source: {_e(b.get("src") or g.get("source"))})</span>'
               "</figcaption></figure>")

    def block(self, b: dict):
        t = b.get("type")
        if t == "kv":
            self.kv(b)
        elif t == "table":
            self.table(b)
        elif t == "hists":
            self.hists(b)
        elif t == "fsc":
            self.fsc(b)
        elif t == "mapviews":
            self.mapviews(b)
        elif t in ("gallery2d", "gallery3d"):
            self.gallery(b, t == "gallery3d")
        elif t == "text":
            self.w(f"<p>{_e(b['text'])}</p>")

    # ----------------------------------------------------------------------------------------------- cover
    def _logo(self, o, root) -> str:
        if not o.get("logo"):
            return ""
        lp = pathmap.join(root, o["logo"])
        ext = os.path.splitext(lp)[1].lower().lstrip(".")
        mime = {"svg": "image/svg+xml", "jpg": "image/jpeg", "jpeg": "image/jpeg", "gif": "image/gif",
                "webp": "image/webp"}.get(ext, "image/png")
        try:
            with open(lp, "rb") as f:
                return f'<img src="{_uri(f.read(), mime)}" alt="logo">'
        except OSError:
            return ""

    def _tiles(self, d) -> list[tuple[str, str]]:
        s, tiles = d["summary"], []
        if d.get("key"):
            tiles.append((d["key"], "key result"))
        for k, lab in (("resolution_a", "resolution (Å)"), ("particles", "particles"), ("micrographs", "micrographs"),
                       ("picks", "picks"), ("classes", "classes"), ("cc_mask", "CC_mask"), ("q_mean", "mean Q-score")):
            v = s.get(k)
            if _num(v) is not None and len(tiles) < 4 and fmt(v) not in (d.get("key") or ""):
                tiles.append((fmt(v), lab))
        v = d.get("validation") or {}
        if v.get("status") and len(tiles) < 4:
            tiles.append((_vl.short(v["status"]) if v["status"] != "not_assessed" else "not assessed",
                          "half-set record"))
        return tiles

    def _cover_picture(self, d):
        if not self.pictures:
            return None
        for sec in d["sections"]:
            for b in sec["blocks"]:
                if b.get("type") == "mapviews":
                    return self.pics.surface(b["path"])
        return None

    def cover(self):
        d0 = self.data_list[0]
        o = d0["options"]
        multi = len(self.data_list) > 1
        title = o.get("title") or (f"{d0['job']['title']} · job {d0['job']['n']}" if not multi else
                                   f"Report on {len(self.data_list)} jobs")
        sub = (d0["job"]["label"] or d0["job"]["blurb"]) if not multi else \
            " · ".join(f"{d['job']['n']} {d['job']['title']}" for d in self.data_list)
        self.w('<section class="cover">')
        self.w(f'<div class="brand"><div>{self._logo(o, d0["project"]["root"])}<div class="org">{_e(o.get("org") or "")}'
               '</div></div><div class="kind">Celeris job report</div></div>')
        self.w(f'<div class="title"><div class="eyebrow">{_e(d0["project"]["name"])}</div><h1>{_e(title)}</h1>'
               f'<div class="sub">{_e(sub)}</div></div>')
        if not multi:
            tiles = self._tiles(d0)
            if tiles:
                self.w('<div class="tiles">' + "".join(f'<div class="tile"><div class="v">{_e(v)}</div><div class="l">'
                                                      f'{_e(lab)}</div></div>' for v, lab in tiles) + "</div>")
            pic = self._cover_picture(d0)
            if pic:
                self.w(f'<div class="coverpic"><img src="{_uri(pic)}" alt="the map\'s surface"></div>')
            r = d0["run"]
            rows = [("Project", d0["project"]["name"]), ("Job", f"{d0['job']['name']} ({d0['job']['type']})"),
                    ("Status", d0["job"]["status"]), ("Made", r["created"]), ("Started", r["started"]),
                    ("Finished", r["finished"]), ("Run time", r["wall"] if r["wall"] != NA else r["method"]),
                    ("Machine", r["host"] or (f"cluster lane {r['lane']}" if r["lane"] else NA)),
                    ("GPUs", r["gpus"] or NA), ("Code that ran it", r["version"] or NA),
                    ("Report", f"{d0['made']}, {d0['made_with']}"), ("Author", o.get("author") or NA)]
            if r["lane"] and r["host"]:
                rows.insert(8, ("Compute lane", r["lane"]))
            if d0.get("sample"):
                rows.insert(1, ("Sample", d0["sample"]["line"] or d0["sample"]["name"]))
        else:
            rows = [("Project", d0["project"]["name"])] + [
                (f"Job {d['job']['n']}", f"{d['job']['title']} ({d['job']['type']}) · {d['job']['status']}"
                 + (f" · {d['key']}" if d.get("key") else "")) for d in self.data_list] + \
                [("Report", f"{d0['made']}, {d0['made_with']}"), ("Author", o.get("author") or NA)]
        self.w('<div class="facts"><table class="kv">' + "".join(
            f"<tr><td>{_e(a)}</td><td>{_val(b)}</td></tr>" for a, b in rows) + "</table></div>")
        self.w("</section>")

    # ----------------------------------------------------------------------------------------------- one job
    def job_body(self, d: dict, top: str):
        """The sections of one job; top "" (one job: sections 1, 2, ...) or "3." (chapter 3 of several)."""
        lv = 1 if not top else 2
        count = [0]

        def nxt():
            count[0] += 1
            return f"{top}{count[0]}"
        o = d["options"]
        self.head(lv, nxt(), "Summary")
        if d["job"].get("blurb"):
            self.w(f"<p><b>{_e(d['job']['title'])}</b> ({_e(d['job']['type'])}): {_e(d['job']['blurb'])}</p>")
        v = d.get("validation") or {}
        if v.get("status"):
            cls = {"verified": "ok", "compromised": "bad"}.get(v["status"], "")
            self.w(f'<div class="callout {cls}"><b>Half-set record.</b> '
                   f'{_e(d.get("validation_line") or v.get("summary") or "")}</div>')
        elif d.get("validation_line"):
            self.w(f'<div class="callout">{_e(d["validation_line"])}</div>')
        if d["warnings"]:
            self.w('<div class="callout warn"><b>Warnings</b><ul>' + "".join(f"<li>{_e(w)}</li>" for w in d["warnings"])
                   + "</ul></div>")
        if d.get("notes"):                          # (notes.NOTE: checks that could not decide - not warnings)
            self.w('<div class="callout"><b>Notes</b><ul>' + "".join(f"<li>Note: {_e(w)}</li>" for w in d["notes"])
                   + "</ul></div>")
        rows = ([dict(label="Key result", value=d["key"], src=d["sources"]["summary"])] if d.get("key") else []) \
            + d["numbers"]
        if len(rows) > SUMMARY_ROWS + 4:            # the best known first; every number is in the appendix
            known = [r for r in rows if r.get("key") in _LABEL or r.get("label") == "Key result"]
            rows = (known + [r for r in rows if r not in known])[:SUMMARY_ROWS]
            self.kv(dict(rows=rows, title=f"Main numbers ({len(rows)} of {len(d['numbers'])}; all in the appendix)"))
        elif rows:
            self.kv(dict(rows=rows, title="Numbers"))
        if d["lineage"]:
            self.head(lv, nxt(), "Inputs and lineage")
            self.w("<p>The jobs this result was made from, oldest first (this job highlighted). <i>In</i> and <i>out</i>"
                   " are what each job received and produced; the key result is the one its job page shows.</p>")
            body = []
            for r in d["lineage"]:
                came = f"{fmt(r['came'])} {r['came_unit'] or ''}".strip() if r.get("came") is not None else "–"
                out = f"{fmt(r['out'])} {r['unit'] or ''}".strip() if r.get("out") is not None else "–"
                body.append(f'<tr class="{"this" if r["this"] else ""}"><td>{_e(r["n"])}</td><td>{_e(r["title"])}'
                            + (f'<span class="help">{_e(r["label"])}</span>' if r.get("label") else "")
                            + f'</td><td class="n">{_e(came)}</td><td class="n">{_e(out)}</td>'
                            f'<td>{_val(r.get("key") or "")}</td>'
                            f'<td class="n">{_e(_span(r.get("seconds")) if r.get("seconds") else "–")}</td>'
                            f'<td>{_e(", ".join(r.get("inputs") or []) or "–")}</td></tr>')
            self.w('<table class="lineage"><thead><tr><th style="width:6%">Job</th><th style="width:25%">Type</th>'
                   '<th class="n" style="width:13%">In</th><th class="n" style="width:13%">Out</th><th>Key result</th>'
                   '<th class="n" style="width:8%">Run time</th><th style="width:8%">From</th></tr></thead><tbody>'
                   + "".join(body) + "</tbody></table>")
            self.w(self.src("the catalog (project.db) and each job's summary.json"))
        st = d["settings"]
        self.head(lv, nxt(), "Settings")
        if st["changed"]:
            self.w(f"<p>{len(st['changed'])} of {len(st['all'])} settings differ from their defaults"
                   + ("; every setting is listed in the appendix" if o.get("all_settings") else "") + ".</p>")
            self.w("<table><thead><tr><th>Setting</th><th>Value</th></tr></thead><tbody>" + "".join(
                f"<tr><td>{_e(r['label'])}" + (f'<span class="help">{_e(r["help"])}</span>' if r.get("help") else "")
                + f'</td><td class="chg">{_val(r["value"])}</td></tr>' for r in st["changed"]) + "</tbody></table>")
        elif st["all"]:
            self.w(f"<p>Every setting at its default ({len(st['all'])} settings"
                   + (", listed in the appendix" if o.get("all_settings") else "") + ").</p>")
        else:
            self.w("<p>This job type has no settings of its own.</p>")
        self.w(self.src(d["sources"]["job"] + " (parameters); defaults from the job type's settings"))
        if d["sections"]:
            res = nxt()
            self.head(lv, res, "Results")
            for i, sec in enumerate(d["sections"], 1):
                self.head(lv + 1, f"{res}.{i}", sec["title"])
                if sec.get("intro"):
                    self.w(f"<p>{_e(sec['intro'])}</p>")
                for b in sec["blocks"]:
                    try:
                        self.block(b)
                    except Exception as e:              # noqa: BLE001 - one picture must not lose the report
                        self.w(f'<p class="na">({_e(type(e).__name__)}: {_e(e)})</p>')
        if o.get("figures") and d["figures"]:
            self.head(lv, nxt(), "Figures")
            self.w("<p>The figures the job wrote, its main ones first. Each is shown in the light theme: the light "
                   "version the job wrote where there is one, else drawn again from the figure's plot data with the "
                   "light palette, else as written.</p>")
            for f in d["figures"]:
                png, how = self.pics.figure(f["path"])
                self.figure_img(png, f["title"], f.get("subtitle", ""), src=f["path"], how=how)
        m = d["methods"]
        if m.get("text") or m.get("references"):
            self.head(lv, nxt(), "Methods and references")
            if m.get("text"):
                self.w(f'<div class="methods"><p>{_md(m["text"])}</p></div>')
            if m.get("references"):
                self.w('<ol class="refs">' + "".join(
                    f'<li>{_e(r["text"])}' + (f' <a href="{_e(r["link"])}">{_e(r["link"])}</a>' if r.get("link") else "")
                    + (f'<span class="help">Used for: {_e(r["used_for"])}</span>' if r.get("used_for") else "")
                    + "</li>" for r in m["references"]) + "</ol>")
        ap = nxt()
        self.head(lv, ap, "Appendix")
        k = 0
        if o.get("all_settings") and st["all"]:
            k += 1
            self.head(lv + 1, f"{ap}.{k}", "All settings")
            self.w("<table><thead><tr><th>Setting</th><th>Value</th></tr></thead><tbody>" + "".join(
                f"<tr><td>{_e(r['label'])}" + (f'<span class="help">{_e(r["help"])}</span>' if r.get("help") else "")
                + f'</td><td class="{"chg" if r["changed"] else ""}">{_val(r["value"])}'
                + (" ●" if r["changed"] else "") + "</td></tr>" for r in st["all"]) + "</tbody></table>")
            self.w('<p class="tnote">● differs from the default.</p>')
        if len(d["numbers"]) > SUMMARY_ROWS + 3:
            k += 1
            self.head(lv + 1, f"{ap}.{k}", "All recorded numbers")
            self.kv(dict(rows=d["numbers"]))
        k += 1
        self.head(lv + 1, f"{ap}.{k}", "Files")
        total = sum(f["size"] for f in d["files"])
        self.w(f"<p>{len(d['files'])} files and data folders, {_bytes(total)} in all. Large files (maps, image stacks, "
               "particle tables) are listed here but not part of the report.</p>")
        self.w('<table><thead><tr><th>Path</th><th>Kind</th><th class="n">Size</th></tr></thead><tbody>' + "".join(
            f'<tr><td>{_e(f["path"])}</td><td>{_e(f["kind"])}</td><td class="n">{_bytes(f["size"])}</td></tr>'
            for f in d["files"][:300]) + "</tbody></table>")
        if len(d["files"]) > 300:
            self.w(f'<p class="tnote">{len(d["files"]) - 300} more not listed.</p>')
        if d.get("log"):
            k += 1
            self.head(lv + 1, f"{ap}.{k}", "Run log (excerpt)")
            self.w(f'<pre class="log">{_e(chr(10).join(d["log"]))}</pre>')
            self.w(self.src(d["sources"]["log"]))
        k += 1
        self.head(lv + 1, f"{ap}.{k}", "Sources")
        self.w("<p>Every number in this report is read from the job's files (each table and figure names its own); "
               f"nothing is computed again. A value the job did not record is shown as <span class=\"na\">{NA}</span>.</p>")
        self.kv(dict(rows=[dict(label="Summary", value=d["sources"]["summary"]),
                           dict(label="Parameters", value=d["sources"]["job"]),
                           dict(label="Run log", value=d["sources"]["log"] or NA),
                           dict(label="Project folder", value=d["project"]["root"])]))

    def document(self) -> str:
        d0 = self.data_list[0]
        o = d0["options"]
        self.cover()
        start = len(self.out)
        if len(self.data_list) == 1:
            self.job_body(d0, "")
        else:
            for i, d in enumerate(self.data_list, 1):
                self.w('<div class="chapter">')
                self.head(1, str(i), f"Job {d['job']['n']} · {d['job']['title']}")
                self.job_body(d, f"{i}.")
                self.w("</div>")
        body = self.out[start:]
        toc = '<h2 style="border:0;margin-top:0">Contents</h2><div class="toc">' + "".join(
            f'<div class="l{lv}"><a href="#{a}"><span class="num">{_e(n)}</span>{_e(t)}</a></div>'
            for lv, n, t, a in self.toc if lv <= 2) + "</div>"
        one = len(self.data_list) == 1
        title = (f"{d0['job']['title']} {d0['job']['n']}" if one else f"{len(self.data_list)} jobs") \
            + f" · {d0['project']['name']}"
        page = PAGE_CSS % dict(
            hl=_css_str(f"{d0['project']['name']} · " + (f"job {d0['job']['n']} {d0['job']['title']}" if one
                                                         else "jobs " + ", ".join(d["job"]["n"] for d in self.data_list))),
            hr=_css_str(o.get("org") or d0["made"][:10]),
            fl=_css_str(o.get("footer") or (f"{o['author']} · {d0['made'][:10]}" if o.get("author") else d0["made"][:10])))
        return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
                "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
                f"<title>{_e(title)}</title><meta name=\"generator\" content=\"{_e(d0['made_with'])}\">"
                f"<style>{CSS}{page}</style></head><body><main class=\"doc\">"
                + "".join(self.out[:start]) + toc + "".join(body)
                + f'<div class="end">Made {_e(d0["made"])} by {_e(d0["made_with"])} from the project at '
                  f'{_e(d0["project"]["root"])}.</div></main></body></html>')


def render_html(data, pics: Pictures | None = None, project: Project | None = None) -> str:
    """One self-contained HTML page (no scripts, images inline) of a report's data, or of a list of them (a chapter
    per job)."""
    data_list = data if isinstance(data, list) else [data]
    if pics is None:
        pics = Pictures(project or Project(data_list[0]["project"]["root"]))
    return _Html(pics, data_list).document()


# ============================================================================================ PDF
class PdfUnavailable(RuntimeError):
    """No headless Chromium to print with: open the HTML report and use the browser's Print -> Save as PDF."""


def _chromes() -> list[str]:
    import glob
    home = os.path.expanduser("~")
    found = sorted(glob.glob(os.path.join(home, ".cache", "ms-playwright", "chromium_headless_shell-*", "chrome-*",
                                          "chrome-headless-shell")), reverse=True)
    found += sorted(glob.glob(os.path.join(home, ".cache", "ms-playwright", "chromium-*", "chrome-linux*", "chrome")),
                    reverse=True)
    for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "chrome", "msedge"):
        p = shutil.which(name)
        if p:
            found.append(p)
    for p in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if os.path.exists(p):
            found.append(p)
    return [p for p in dict.fromkeys(found) if os.access(p, os.X_OK)]


def pdf_available() -> str:
    """How a PDF would be made here: "playwright", a browser's path, or "" (none: the HTML's Print -> Save as PDF)."""
    try:
        import playwright.sync_api  # noqa: F401
        return "playwright"
    except ImportError:
        pass
    c = _chromes()
    return c[0] if c else ""


def render_pdf(html_text: str, out: str) -> str:
    """Print the HTML report to a PDF with headless Chromium (A4, the page's own running header / footer and page
    numbers): playwright when installed, else a Chromium / Chrome found on the machine. Raises PdfUnavailable when
    there is none; the HTML's Print -> Save as PDF gives the same pages."""
    out = os.path.abspath(out)
    tmpdir = tempfile.mkdtemp(prefix=".report_", dir=os.path.dirname(out))
    src = os.path.join(tmpdir, "report.html")
    errors = []
    try:
        with open(src, "w", encoding="utf-8") as f:
            f.write(html_text)
        try:
            from .render import _in_thread, _playwright
            sync_playwright = _playwright()

            def run():
                with sync_playwright() as p:
                    b = p.chromium.launch(args=["--no-sandbox"])
                    try:
                        pg = b.new_page()
                        pg.goto("file://" + src, wait_until="load")
                        pg.pdf(path=out, prefer_css_page_size=True, print_background=True)
                    finally:
                        b.close()
            _in_thread(run)
            return out
        except Exception as e:                          # noqa: BLE001 - try a browser on the machine next
            errors.append(f"playwright: {e}".splitlines()[0])
        for exe in _chromes():
            try:
                r = subprocess.run([exe, "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                                    f"--print-to-pdf={out}", "file://" + src], capture_output=True, timeout=240)
                if r.returncode == 0 and os.path.exists(out) and os.path.getsize(out) > 0:
                    return out
                errors.append(f"{exe}: exit {r.returncode}")
            except (OSError, subprocess.TimeoutExpired) as e:
                errors.append(f"{exe}: {e}")
        raise PdfUnavailable("No headless Chromium could print the report (" + ("; ".join(errors) or "none found")
                             + "). Open the HTML report in a browser and use Print -> Save as PDF, or install one: "
                             "pip install playwright && python -m playwright install chromium")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ============================================================================================ share bundle
def large_files(project: Project, job) -> list[dict]:
    """The job's files a share bundle leaves out unless asked for: {path, size, kind} (path relative to the project;
    a data folder ends in /)."""
    return [f for f in _files(project, project.job(job)) if f["large"]]


def _small_result_files(j) -> list[str]:
    out = []
    for dp, dn, fn in os.walk(j.path):
        dn[:] = [x for x in dn if x not in ("staging", "live", "particles", "picks")]
        for f in fn:
            p = os.path.join(dp, f)
            if os.path.islink(p) or f in ("summary.json", "job.json") or f.endswith((".png", ".log")):
                continue
            try:
                size = os.path.getsize(p)
            except OSError:
                continue
            if size <= SMALL_FILE and not f.lower().endswith(LARGE_EXT):
                out.append(p)
    return sorted(out)


def _readme(datas, manifest) -> str:
    d0 = datas[0]
    lines = [f"Celeris job report - project {d0['project']['name']}", f"Made {d0['made']} by {d0['made_with']}.", "",
             "report.html   the report: one file, open it in a browser (Print -> Save as PDF gives a PDF)"]
    for d in datas:
        pre = f"{d['job']['name']}/" if len(datas) > 1 else ""
        lines += ["", f"Job {d['job']['name']} ({d['job']['type']}, {d['job']['status']})",
                  f"  {pre}settings.json   every setting with its value and help; the changed ones under \"changed\"",
                  f"  {pre}preset.json     the changed settings as a Celeris preset (copy its entry into presets.yaml"
                  " to run the same settings)",
                  f"  {pre}summary.json    the job's results as it recorded them",
                  f"  {pre}job.json        the job's parameters and inputs",
                  f"  {pre}figures/        its figures, light theme",
                  f"  {pre}data/           its small result files (FSC curves, tables, reports)"]
    if manifest:
        lines += ["", "Large files included (under large/):"] + [f"  {m['path']}  ({_bytes(m['size'])})" for m in manifest]
    return "\n".join(lines) + "\n"


def bundle(project: Project, jobs, out: str, options: Options | dict | None = None) -> str:
    """The share bundle (zip): report.html, README.txt and per job settings.json, preset.json, summary.json, job.json,
    figures/ (light PNGs), data/ (its small result files), run_log_excerpt.txt; large files only those asked for
    (options.large: paths relative to the project as large_files lists them, or "all")."""
    o = options if isinstance(options, Options) else Options.of(project, options)
    ids = list(jobs) if isinstance(jobs, (list, tuple)) else [jobs]
    datas = [build(project, i, o) for i in ids]
    pics = Pictures(project)
    page = render_html(datas, pics)
    want = set(o.large or ())
    manifest = []
    tmp = out + f".tmp{os.getpid()}"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("report.html", page)
        for d in datas:
            j = project.job(d["job"]["id"])
            pre = f"{j.name}/" if len(datas) > 1 else ""
            st = d["settings"]
            z.writestr(pre + "settings.json", json.dumps(dict(
                job=j.name, type=j.type, version=(st["preset"] or {}).get("version"),
                changed={r["key"]: r["value"] for r in st["changed"]},
                settings=[{k: r.get(k) for k in ("key", "label", "value", "changed", "help")} for r in st["all"]],
                params=j.params, inputs=d["job"]["inputs"]), indent=1, default=str))
            if st["preset"]:
                z.writestr(pre + "preset.json", json.dumps(dict(presets=[st["preset"]]), indent=1, default=str))
            z.writestr(pre + "summary.json", json.dumps(d["summary"], indent=1, default=str))
            jp = os.path.join(j.path, "job.json")
            if os.path.exists(jp):
                _add_checked(z, project.root, jp, pre + "job.json")
            for f in d["figures"]:
                png, _ = pics.figure(f["path"])
                if png:
                    z.writestr(pre + "figures/" + os.path.basename(f["path"]), png)
            for p in _small_result_files(j):
                _add_checked(z, project.root, p, pre + "data/" + os.path.relpath(p, j.path))
            ex = log_excerpt(j, max(o.log_lines, 200))
            if ex:
                z.writestr(pre + "run_log_excerpt.txt", "\n".join(ex) + "\n")
            for f in large_files(project, j):
                if not ("all" in want or f["path"] in want or f["path"].rstrip("/") in want):
                    continue
                p = os.path.join(project.root, f["path"].rstrip("/"))
                if os.path.isdir(p):
                    for dp, _, fs in os.walk(p):
                        for x in fs:
                            q = os.path.join(dp, x)
                            if not os.path.islink(q):
                                _add_checked(z, project.root, q, pre + "large/" + pathmap.rel(q, project.root))
                elif os.path.exists(p):
                    _add_checked(z, project.root, p, pre + "large/" + f["path"])
                manifest.append(dict(job=j.name, path=f["path"], size=f["size"]))
        z.writestr("README.txt", _readme(datas, manifest))
    pathmap.replace(tmp, out)
    return out


# ============================================================================================ entry point
def default_path(project: Project, jobs, fmt_: str) -> str:
    """<project>/report/jobs/<job>_report.<ext> (several jobs: <first>-<n>jobs_report.<ext>)."""
    ids = list(jobs) if isinstance(jobs, (list, tuple)) else [jobs]
    names = [project.job(i).name for i in ids]
    base = names[0] if len(names) == 1 else f"{names[0]}-{len(names)}jobs"
    d = os.path.join(project.root, "report", "jobs")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{base}_report.{fmt_}")


def export(project: Project, jobs, fmt_: str = "html", path: str = "", **options) -> str:
    """A report of one job (or of a list: one combined report) as html / pdf / zip / json, written to path (default
    <project>/report/jobs/<job>_report.<ext>; a folder: that name in it). Returns the path written."""
    fmt_ = (fmt_ or "html").lower()
    if fmt_ not in FORMATS:
        raise ValueError(f"format must be one of {', '.join(FORMATS)}")
    o = Options.of(project, options)
    if not path or os.path.isdir(path):
        name = os.path.basename(default_path(project, jobs, fmt_))
        path = os.path.join(path, name) if path else default_path(project, jobs, fmt_)
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ids = list(jobs) if isinstance(jobs, (list, tuple)) else [jobs]
    from .records import note_report             # (audit trail: report.exported, with the file's SHA-256)
    return note_report(project, ids, fmt_, _export(project, jobs, fmt_, path, o, ids))


def _export(project: Project, jobs, fmt_: str, path: str, o: "Options", ids: list) -> str:
    if fmt_ == "zip":
        return bundle(project, ids, path, o)
    datas = [build(project, i, o) for i in ids]
    if fmt_ == "json":
        text = json.dumps(datas if isinstance(jobs, (list, tuple)) else datas[0], indent=1, default=str)
    else:
        text = render_html(datas, Pictures(project))
    if fmt_ == "pdf":
        return render_pdf(text, path)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    pathmap.replace(tmp, path)
    return path


def main(argv=None) -> int:
    """celeris report JOB [JOB ...] [--format html|pdf|zip|json] [-o FILE] [--project ROOT] [options]"""
    import argparse
    ap = argparse.ArgumentParser(prog="celeris report", description="A report of one or more jobs, to share or file.")
    ap.add_argument("jobs", nargs="+", help="job numbers or names (several: one combined report)")
    ap.add_argument("--project", "-p", default=".", help="the project folder (default: the current folder)")
    ap.add_argument("--format", "-f", default="html", choices=FORMATS)
    ap.add_argument("-o", "--out", default="", help="file or folder to write to (default: <project>/report/jobs/)")
    ap.add_argument("--no-figures", action="store_true", help="leave the job's figures out")
    ap.add_argument("--no-pictures", action="store_true", help="no map views, class galleries or charts")
    ap.add_argument("--changed-only", action="store_true", help="no appendix table of every setting")
    ap.add_argument("--log", action="store_true", help="a run-log excerpt in the appendix")
    ap.add_argument("--large", default="", help="zip: large files to add (comma-separated paths as --list-large "
                                                "prints them, or all)")
    ap.add_argument("--list-large", action="store_true", help="list the jobs' large files with their sizes and stop")
    ap.add_argument("--author", default=None)
    ap.add_argument("--org", default=None, help="organisation name on the cover")
    ap.add_argument("--logo", default=None, help="logo image for the cover")
    ap.add_argument("--footer", default=None, help="a line at the foot of every page")
    ap.add_argument("--title", default=None)
    a = ap.parse_args(argv)
    prj = Project(os.path.abspath(a.project))
    jobs = [int(x) if x.isdigit() else x for x in a.jobs]
    if a.list_large:
        for jb in jobs:
            for f in large_files(prj, jb):
                print(f"{_bytes(f['size']):>10}  {f['path']}")
        return 0
    try:
        out = export(prj, jobs if len(jobs) > 1 else jobs[0], a.format, a.out, figures=not a.no_figures,
                     pictures=not a.no_pictures, all_settings=not a.changed_only, log=a.log, large=a.large,
                     author=a.author, org=a.org, logo=a.logo, footer=a.footer, title=a.title)
    except PdfUnavailable as e:
        print(str(e))
        return 2
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
