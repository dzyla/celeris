# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ExportPicks ("Export picks"): the kept picks of any picking job (Pick, ManualPick, DeepPick, ReviewPicks,
TemplateMatch, FilamentPick, FilamentNet, ImportPicks) as particle locations RELION and cryoSPARC import, to extract them there from
their own micrographs. A LIGHT_JOB on the CPU: nothing downstream (holds nothing).

    <job>/export/picks_cryosparc.star   cryoSPARC: one table, rlnMicrographName + rlnCoordinateX / Y (pixels of the
                                        micrograph), rlnAutopickFigureOfMerit: Import Particle Stack (Particle meta path =
                                        this file, Particle data path empty, the exposures connected), then Extract From
                                        Micrographs
    <job>/export/picks.cs               the same as a cryoSPARC dataset (location/* fields: micrograph_uid, path, shape,
                                        psize, center_x_frac / center_y_frac; pick_stats/ncc_score) - for cryosparc-tools
                                        (Import Particle Stack refuses a .cs on cryoSPARC 5)
    <job>/export/micrographs_ctf.star   RELION: the micrographs with their CTF (optics table)
    <job>/export/autopick.star          RELION: coordinate_files (rlnMicrographName -> coords/<stem>_autopick.star)
    <job>/export/coords/                one coordinate .star per micrograph (rlnCoordinateX / Y, figure of merit;
                                        filament segments: rlnHelicalTubeID, rlnAnglePsiPrior, track length)
    <job>/export/IMPORT.txt             what the page shows: the steps for each program

Coordinates: pixels of the micrograph as stored (x = column, y = row in the file's row order, 0-based, the box centre),
as RELION reads MRC files and as cryoSPARC's Import Particle Stack takes rlnCoordinateX / Y (checked by extracting the
same picks in cryoSPARC and here; IMPORT.txt). Micrograph names (micrograph_names):
auto = as the CTF file named them when the micrographs came from cryoSPARC / RELION (ImportMicrographs: Stats json
source_name - cryoSPARC's micrograph_blob/path, so its Import Particle Stack finds the exposure by that name; RELION's
rlnMicrographName, relative to its project), else the micrograph file's absolute path; path = absolute paths; name =
file names alone (cryoSPARC matches them to its exposures' file names).
"""
from __future__ import annotations

import json
import os
import shlex
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .jobspec import params_of, settings_of
from .project import Job, Project, logged

FORMATS = ("relion", "cryosparc", "both")
NAMES = ("auto", "path", "name")
PICK_TYPES = ("Pick", "ManualPick", "DeepPick", "ReviewPicks", "TemplateMatch", "FilamentPick", "FilamentNet", "ImportPicks")


@dataclass
class ExportPicksSettings:
    format: str = "both"                # relion, cryosparc or both
    micrograph_names: str = "auto"      # how the files name the micrographs: auto = as the CTF file named them
                                        # (micrographs imported from cryoSPARC / RELION: their own names, so the other
                                        # program finds its micrographs), else the files' absolute paths; path = absolute
                                        # paths; name = the file names alone
    out_dir: str = ""                   # the output folder (absolute, or relative to the project); empty: export/ in this
                                        # job's own folder


def exportpicks_job(project: Project, picks, s: ExportPicksSettings, label: str = "") -> Job:
    if s.format not in FORMATS:
        raise ValueError(f"format {s.format!r}: {' / '.join(FORMATS)}")
    if s.micrograph_names not in NAMES:
        raise ValueError(f"micrograph_names {s.micrograph_names!r}: {' / '.join(NAMES)}")
    p = project.job(picks)
    if p.type not in PICK_TYPES:
        raise ValueError(f"{p.name} is a {p.type} job: picks come from {', '.join(PICK_TYPES)}")
    return project.new_job("ExportPicks", dict(params_of(s), picks=p.id), [p], label or f"{s.format}_of{p.id:03d}")


def _names(project: Project, mics: pd.DataFrame, how: str) -> tuple[list, str]:
    """Each micrograph's name in the files, and which names they are (source / path / name)."""
    meta = [json.loads(m or "{}") for m in mics["meta"]]
    src = [m.get("source_name") for m in meta]
    paths = [os.path.abspath(project.abs(p)) for p in mics["path"]]
    if how == "auto" and all(src):
        return src, "source"
    if how == "name":
        return [os.path.basename(p) for p in paths], "name"
    return paths, "path"


def pick_rows(project: Project, job) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(kept picks: movie_id, x_px, y_px, score, + filament columns; the picked micrographs' catalog rows)."""
    job = project.job(job)
    mc = project.job(job.params["micrographs"])
    mics = project.micrographs(mc).set_index("movie_id")
    out = []
    for r in project.pick_table(job).itertuples():
        if r.movie_id not in mics.index:
            continue
        z = project.picks(job, r.movie_id)
        k = np.asarray(z["keep"], bool)
        if not k.any():
            continue
        a = float(mics.loc[r.movie_id, "apix"])
        d = dict(movie_id=np.full(int(k.sum()), int(r.movie_id)), x_px=z["xy_a"][k, 0] / a, y_px=z["xy_a"][k, 1] / a,
                 score=np.asarray(z.get("score", np.zeros(len(k))), np.float64)[k])
        for c in ("filament_id", "psi_prior_deg", "track_len_a"):
            if c in z:
                d[c] = np.asarray(z[c], np.float64)[k]
        out.append(pd.DataFrame(d))
    if not out:
        raise ValueError(f"{job.name} has no kept picks")
    return pd.concat(out, ignore_index=True), mics


def instructions(r: dict) -> dict:
    """The steps for each program, for the page and IMPORT.txt."""
    out = {}
    if r.get("cs_star"):
        steps = ["New job: Import Particle Stack.",
                 f"Particle meta path: {r['cs_star']}",
                 "Particle data path: leave it empty (locations only, no images).",
                 "Connect the exposures these micrographs are (the Patch CTF / CTFFIND / Curate Exposures job's) as its "
                 "micrographs input: the particles are matched to them by micrograph name"
                 + (" (the names cryoSPARC gave them: micrograph_blob/path)." if r["names"] == "source"
                    and r.get("source") == "cryosparc" else
                    " (RELION's names: cryoSPARC matches the file names)." if r["names"] == "source" else
                    " (file names; cryoSPARC's own names have its uid before them)."),
                 "Then Extract From Micrographs: micrographs = those exposures, particles = this import; box "
                 f"{r['box_hint']} px or as you need.",
                 "picks.cs holds the same locations as a dataset for cryosparc-tools (cryoSPARC 5's Import Particle Stack "
                 "takes the .star, not a .cs)."]
        out["cryosparc"] = dict(file=r["cs_star"], cs=r.get("cs"), steps=steps, commands=[])
    if r.get("autopick"):
        many = r.get("names_only") and not r["relion_dir"]     # (file names of micrographs in several folders)
        cwd = r["relion_dir"] or ("the folder holding the micrographs" if many else "any folder (the paths are absolute)")
        out["relion"] = dict(file=r["autopick"], micrographs=r["mics_star"], where=cwd, steps=[
            "RELION 4 / 5: an Extract job with Micrograph STAR file = micrographs_ctf.star and Input coordinates = "
            "autopick.star.",
            f"Run it from {cwd}." if r["relion_dir"] else
            ("The micrographs are named by file name only and lie in several folders: link them into one folder and "
             "run from there (or export with micrograph names = paths)." if many else
             "The micrograph paths are absolute: run from any folder.")],
            commands=[f"relion_preprocess --i {shlex.quote(r['mics_star'])} --coord_list {shlex.quote(r['autopick'])} "
                      "--part_star particles.star "
                      f"--part_dir Extract/ --extract --extract_size {r['box_hint']} --norm --bg_radius "
                      f"{max(1, int(r['box_hint'] * 0.375))} --white_dust -1 --black_dust -1"
                      + (" --invert_contrast" if r.get("dark", True) else "")])
    return out


def _text(ins: dict) -> str:
    lines = []
    for k, v in ins.items():
        lines += [f"== {'RELION' if k == 'relion' else 'cryoSPARC'}: {v['file']}"] + v["steps"] + [""] + v["commands"] + [""]
    return "\n".join(lines)


def _box_hint(project: Project, pj: Job, apix: float) -> int:
    from .picking import NICE
    d = float(pj.params.get("diameter_a") or pj.params.get("filament_width_a") or 150.0)
    want = 1.5 * d / apix
    return int(min((b for b in NICE if b % 2 == 0 and b >= want), default=int(want) // 2 * 2))


def picks_array(rows: pd.DataFrame, mics: pd.DataFrame, names: list) -> np.ndarray:
    """The picks as a cryoSPARC particle dataset (uid, location/*, pick_stats/ncc_score)."""
    name_of = dict(zip(mics.index, names))
    enc = [str(name_of[m]).encode() for m in rows["movie_id"]]
    n = len(rows)
    dt = [("uid", "<u8"), ("location/micrograph_uid", "<u8"), ("location/exp_group_id", "<u4"),
          ("location/micrograph_path", f"S{max(len(e) for e in enc) + 1}"), ("location/micrograph_shape", "<u4", (2,)),
          ("location/micrograph_psize_A", "<f4"), ("location/center_x_frac", "<f4"), ("location/center_y_frac", "<f4"),
          ("pick_stats/ncc_score", "<f4"), ("pick_stats/power", "<f4"), ("pick_stats/template_idx", "<u4"),
          ("pick_stats/angle_rad", "<f4")]
    a = np.zeros(n, dtype=dt)
    rng = np.random.default_rng(int(rows["movie_id"].sum()) + n)
    a["uid"] = rng.integers(1, np.iinfo(np.int64).max, n, dtype=np.int64).astype(np.uint64)
    meta = {m: json.loads(mics.loc[m, "meta"] or "{}") for m in rows["movie_id"].unique()}
    a["location/micrograph_uid"] = [int(meta[m].get("source_uid") or 0) for m in rows["movie_id"]]
    a["location/micrograph_path"] = enc
    ny = mics.loc[rows["movie_id"], "ny"].to_numpy()
    nx = mics.loc[rows["movie_id"], "nx"].to_numpy()
    a["location/micrograph_shape"] = np.stack([ny, nx], 1)
    a["location/micrograph_psize_A"] = mics.loc[rows["movie_id"], "apix"].to_numpy()
    a["location/center_x_frac"] = rows["x_px"].to_numpy() / nx
    a["location/center_y_frac"] = rows["y_px"].to_numpy() / ny
    a["pick_stats/ncc_score"] = rows["score"].to_numpy()
    return a


@logged
def run_exportpicks(project: Project, job, log=print) -> dict:
    from .cli import _write_csg
    from .export import _star, write_cs
    job = project.job(job)
    s = settings_of(job, ExportPicksSettings)
    t0 = time.time()
    pj = project.job(job.params["picks"])
    mc = project.job(pj.params["micrographs"])
    rows, mics = pick_rows(project, pj)
    used = mics.loc[sorted(rows["movie_id"].unique())]
    names, kind = _names(project, used, s.micrograph_names)
    name_of = dict(zip(used.index, names))
    out = os.path.join(job.path, "export") if not s.out_dir else project.abs(s.out_dir)
    os.makedirs(out, exist_ok=True)
    apix = float(used["apix"].median())
    from .pipeline_jobs import picks_dark          # (dark protein: RELION's --invert_contrast makes it white, as
    res = dict(names=kind, source=mc.params.get("ctf_source"), box_hint=_box_hint(project, pj, apix), relion_dir="",
               dark=bool(picks_dark(project, pj)))    # Extract does; bright stain particles stay as they are)
    files, notes = {}, []
    fil = "filament_id" in rows
    mic_name = [name_of[m] for m in rows["movie_id"]]
    if s.format in ("cryosparc", "both"):
        t = pd.DataFrame(dict(rlnMicrographName=mic_name, rlnCoordinateX=rows["x_px"].round(2),
                              rlnCoordinateY=rows["y_px"].round(2), rlnAutopickFigureOfMerit=rows["score"].round(4)))
        res["cs_star"] = _star(os.path.join(out, "picks_cryosparc.star"), {"particles": t})
        a = picks_array(rows, used, names)
        res["cs"] = write_cs(os.path.join(out, "picks.cs"), a)
        groups = {g: "picks.cs" for g in ("location", "pick_stats")}
        _write_csg(os.path.join(out, "picks.csg"), "particles", "Particles", "particle", groups, len(a))
        files.update(cryosparc=res["cs_star"], cryosparc_cs=res["cs"])
        if kind != "source":
            notes.append("The micrographs were not imported from cryoSPARC: the .star names them by "
                         + ("file name" if kind == "name" else "absolute path")
                         + " - cryoSPARC matches them to the exposures you connect by file name")
        log(f"[export] cryoSPARC: {len(t):,} picks on {len(used):,} micrographs: {res['cs_star']}")
    if s.format in ("relion", "both"):
        from .export import _group_optics
        rel_names = names
        src = [json.loads(m or "{}").get("source_name") for m in used["meta"]]
        from_relion = mc.params.get("ctf_source") == "relion" and all(src) and s.micrograph_names == "auto"
        if from_relion:                              # RELION's own names: relative to its project (run there)
            root = os.path.dirname(os.path.dirname(project.abs(mc.params.get("source") or "")))
            res["relion_dir"] = _relion_root(project, mc, used) or root
        elif kind == "source":                       # cryoSPARC's names mean nothing to RELION: the files' paths
            rel_names = [os.path.abspath(project.abs(p)) for p in used["path"]]
        elif kind == "name":                         # file names only: RELION runs where the micrographs are
            dirs = {os.path.dirname(os.path.abspath(project.abs(p))) for p in used["path"]}
            res["relion_dir"] = dirs.pop() if len(dirs) == 1 else ""
            res["names_only"] = True
        rn = dict(zip(used.index, rel_names))
        og, opt = _group_optics(project, mc, used.index.to_numpy(np.int64))
        meta = [json.loads(m or "{}") for m in used["meta"]]
        base = dict(rlnMicrographName=[rn[m] for m in used.index], rlnOpticsGroup=og)
        if str(mc.params.get("ctf") or "fit") != "none":
            base.update(rlnDefocusU=used["defocus_u"].to_numpy(), rlnDefocusV=used["defocus_v"].to_numpy(),
                        rlnCtfAstigmatism=(used["defocus_u"] - used["defocus_v"]).to_numpy(),
                        rlnDefocusAngle=used["defocus_angle"].to_numpy(),
                        rlnCtfFigureOfMerit=[m.get("ctf_score") or 0 for m in meta],
                        rlnCtfMaxResolution=used["ctf_fit_res"].to_numpy())
            if any(m.get("phase_shift_deg") for m in meta):
                base["rlnPhaseShift"] = [m.get("phase_shift_deg") or 0.0 for m in meta]
        res["mics_star"] = _star(os.path.join(out, "micrographs_ctf.star"), {"optics": opt,
                                                                               "micrographs": pd.DataFrame(base)})
        cdir = os.path.join(out, "coords")
        os.makedirs(cdir, exist_ok=True)
        ent = []
        for m, g in rows.groupby("movie_id", sort=True):
            stem = used.loc[m, "stem"]
            d = dict(rlnCoordinateX=g["x_px"].round(2).to_numpy(), rlnCoordinateY=g["y_px"].round(2).to_numpy(),
                     rlnAutopickFigureOfMerit=g["score"].round(4).to_numpy(), rlnClassNumber=np.zeros(len(g), int),
                     rlnAnglePsi=np.full(len(g), -999.0))
            if fil:                                  # filament segments: RELION's helical columns (export.py's mapping)
                d.update(rlnHelicalTubeID=g["filament_id"].astype(int).to_numpy(),          # (already 1-based)
                         rlnAngleTiltPrior=np.full(len(g), 90.0), rlnAnglePsiPrior=g["psi_prior_deg"].to_numpy(),
                         rlnHelicalTrackLengthAngst=g["track_len_a"].to_numpy(),
                         rlnAnglePsiFlipRatio=np.full(len(g), 0.5))
            cp = os.path.join(cdir, f"{stem}_autopick.star")
            _star(cp, {"": pd.DataFrame(d)})
            ent.append(dict(rlnMicrographName=rn[m], rlnMicrographCoordinates=os.path.abspath(cp)))
        res["autopick"] = _star(os.path.join(out, "autopick.star"), {"coordinate_files": pd.DataFrame(ent)})
        files.update(relion=res["autopick"], relion_micrographs=res["mics_star"])
        log(f"[export] RELION: {len(rows):,} picks on {len(used):,} micrographs: {res['autopick']}")
    ins = instructions(res)
    with open(os.path.join(out, "IMPORT.txt"), "w", encoding="utf-8") as f:
        f.write(_text(ins))
    summ = dict(picks=int(len(rows)), micrographs=int(len(used)), source=pj.name, micrographs_job=mc.name,
                names=kind, folder=project.rel(out), files={k: project.rel(v) for k, v in files.items()},
                import_steps=ins, notes=notes, filaments=bool(fil), seconds=round(time.time() - t0, 1))
    project.set_status(job, "finished", summ)
    return summ


def _relion_root(project: Project, mc: Job, used: pd.DataFrame) -> str:
    """The RELION project folder of micrographs imported from a micrographs_ctf.star: the folder their names
    (relative) start from - a file's path less its name."""
    for p, m in zip(used["path"], used["meta"]):
        n = json.loads(m or "{}").get("source_name") or ""
        full = os.path.abspath(project.abs(p))
        if n and not os.path.isabs(n) and full.endswith(os.path.normpath(n)):
            return full[: len(full) - len(os.path.normpath(n))].rstrip("/") or "/"
    return ""


def key(s: dict) -> str:
    if not s.get("picks"):
        return ""
    return f"{s['picks']:,} picks · " + " + ".join(k for k in ("relion", "cryosparc") if k in (s.get("files") or {}))


def spec():
    """The ExportPicks entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("ExportPicks", "the picks of a picking job as particle locations for RELION (coordinate files, "
                   "micrographs_ctf.star) and cryoSPARC (a .star for Import Particle Stack, matched to its exposures), with "
                   "the steps that import and extract them there", ExportPicksSettings,
                   (Input("picks", PICK_TYPES, doc="the picks: a Pick, ManualPick, DeepPick, ReviewPicks, TemplateMatch, "
                                                   "FilamentPick or FilamentNet job"),),
                   exportpicks_job, run_exportpicks, key=key, holds=())
