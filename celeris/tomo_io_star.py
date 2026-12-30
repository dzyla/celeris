# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tilt series in the project (celeris.tomo_io), RELION 5 tomography STAR in and out and the frames of angles:
astigmatism angles fitted on strips or in the image frame (CTF_ANGLE_MODEL), the frames of the angles in STAR files
of other programs and of older imports. Moved from celeris/tomo_io.py (pure move); celeris.tomo_io re-exports every
name.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

from . import pathmap
from .project import Job, Project
from .star import strip_format
from .tomo_io_series import ctf_origin_offset, tilt_matrices, tilt_uids, TiltSeriesSet


# --------------------------------------------------------------------------------------------- RELION 5 STAR
def _star_path(root: str, name) -> str:
    """A file named in a star, from its RELION project folder, as this system opens it."""
    return pathmap.join(root, strip_format(name))


def relion_file(star: str, name) -> str:
    """A file named in `star`, wherever its RELION project folder is (_relion_root)."""
    return _star_path(_relion_root(star, name), name)


def _relion_root(star: str, rel: str) -> str:
    """The RELION project folder of a star file: the first parent from which `rel` (a path in the star) exists."""
    d = os.path.dirname(os.path.abspath(star))
    while True:
        if os.path.exists(_star_path(d, rel)):
            return d
        up = os.path.dirname(d)
        if up == d:
            return os.path.dirname(os.path.abspath(star))
        d = up


def read_relion_tilt_series(star: str, names=()) -> list[tuple[dict, dict]]:
    """RELION 5 tilt-series STAR (data_global with one rlnTomoTiltSeriesStarFile per series: Import, MotionCorr,
    CtfFind, ExcludeTiltImages, AlignTiltSeries or Tomograms output): (series dict, columns) per series, with the
    micrographs, CTF and alignment wherever the star has them. Tilts listed are enabled (an ExcludeTiltImages star
    lists only the kept ones). Rows sorted to acquisition order by pre-exposure."""
    from .star import read_star
    g = read_star(star)
    glob_ = g.get("global")
    if glob_ is None:
        raise ValueError(f"{star}: no data_global block (a RELION 5 tilt_series.star)")
    out = []
    for r in glob_.to_dict("records"):
        name = str(r["rlnTomoName"])
        if names and name not in names:
            continue
        ts_star = r["rlnTomoTiltSeriesStarFile"]
        root = _relion_root(star, ts_star)
        ts_file = _star_path(root, ts_star)
        d = read_star(ts_file)
        d = d.get(name, next(iter(d.values())))
        miss = [c for c in ("rlnMicrographPreExposure", "rlnTomoNominalStageTiltAngle") if c not in d]
        if miss:          # (no pre-exposure: a bare KeyError; no tilt angle: NaN tilts, a NaN template weight in TomoPick)
            raise ValueError(f"{name} ({ts_star}) has no {', '.join(miss)}: the tilts' pre-exposure (e/A^2, their "
                             "acquisition order and dose) and nominal tilt angles are needed - RELION's Import "
                             "tomo job writes both")
        d = d.sort_values("rlnMicrographPreExposure", kind="stable")
        perm = d.index.to_numpy()                  # (the file's row of each sorted row: a mark's turns are in file order)
        d = d.reset_index(drop=True)
        n = len(d)
        get = lambda c, default=np.nan: d[c].to_numpy(np.float64) if c in d else np.full(n, default)
        movie = [strip_format(m) for m in d["rlnMicrographMovieName"]] if "rlnMicrographMovieName" in d else [""] * n
        z = [int(re.search(r"_(\d+)_-?[\d.]+\.\w+$", m).group(1)) if re.search(r"_(\d+)_-?[\d.]+\.\w+$", m) else i
             for i, m in enumerate(movie)]
        tilt = get("rlnTomoNominalStageTiltAngle")
        absp = lambda c: [_star_path(root, p) if str(p) else "" for p in d[c]] if c in d else None
        movies = absp("rlnMicrographMovieName") or [""] * n
        cols = dict(tilt_uid=tilt_uids(name, z, tilt), z_value=np.array(z), order=np.arange(n), tilt_deg=tilt,
                    axis_deg=get("rlnTomoNominalTiltAxisAngle"), pre_exposure=get("rlnMicrographPreExposure"),
                    dose=np.full(n, np.nan), frames=get("rlnTomoTiltMovieFrameCount", 0).astype(int),
                    defocus_nominal_um=get("rlnTomoNominalDefocus"), enabled=np.ones(n, bool),
                    has_movie=np.array([os.path.isfile(m) for m in movies]))
        pe = cols["pre_exposure"]
        steps = np.diff(pe)
        dose = float(np.median(steps)) if n > 1 else 0.0
        cols["dose"] = np.append(steps, dose)
        files = dict(movie=movies)
        for kind, c in (("micrograph", "rlnMicrographName"), ("even", "rlnMicrographNameEven"),
                        ("odd", "rlnMicrographNameOdd")):
            p = absp(c)
            if p:
                files[kind] = p
        ser = dict(name=name, source=os.path.abspath(star), apix=float(r.get("rlnMicrographOriginalPixelSize", 0)),
                   mic_apix=float(r.get("rlnTomoTiltSeriesPixelSize", 0) or 0), kv=float(r.get("rlnVoltage", 300)),
                   cs_mm=float(r.get("rlnSphericalAberration", 2.7)), amp_contrast=float(r.get("rlnAmplitudeContrast", 0.1)),
                   hand=int(float(r.get("rlnTomoHand", -1))), axis_deg=float(np.nanmedian(cols["axis_deg"])),
                   dose_per_tilt=dose, ctf="rlnDefocusU" in d, aligned="rlnTomoYTilt" in d, files=files)
        if ser["ctf"]:
            du = get("rlnDefocusU")                    # (no V / angle: round, as RELION reads it - not NaN)
            cols.update(defocus_u=du, defocus_v=get("rlnDefocusV") if "rlnDefocusV" in d else du.copy(),
                        defocus_angle=get("rlnDefocusAngle", 0.0),
                        ctf_fit_res_a=get("rlnCtfMaxResolution"))
            mark = star_angle_mark(ts_file)      # (a Celeris star's frame: star_angle_frames)
            if mark is not None and mark.get("turns") is not None:
                t = mark["turns"]
                mark["turns"] = [float(t[int(k)]) for k in perm] if len(t) == n else None
            ser["_angle_mark"] = mark
            ser["_star_file"] = ts_file
            if "rlnCtfScalefactor" in d:
                cols["ctf_scale"] = get("rlnCtfScalefactor")
            if "rlnCtfBfactor" in d:                               # (TomoCtfRefine dose_bfactor: written, so read)
                cols["ctf_bfactor"] = get("rlnCtfBfactor")
        if ser["aligned"]:
            cols.update(x_tilt=get("rlnTomoXTilt", 0), y_tilt=get("rlnTomoYTilt"), z_rot=get("rlnTomoZRot"),
                        x_shift_a=get("rlnTomoXShiftAngst", 0), y_shift_a=get("rlnTomoYShiftAngst", 0))
        if "rlnTomoSizeX" in r:
            try:                                    # (written as 400.000000 by some programs; nan: no tomogram)
                size = [float(r[c]) for c in ("rlnTomoSizeX", "rlnTomoSizeY", "rlnTomoSizeZ")]
            except (TypeError, ValueError):
                size = [float("nan")]
            if np.isfinite(size).all():
                ser["relion_tomo_size_px"] = [int(round(v)) for v in size]
        out.append((ser, cols))
    if not out:
        raise ValueError(f"{star}: no tilt series" + (f" named {', '.join(names)}" if names else ""))
    return out


def write_relion_tilt_series(project: Project, ts_set: TiltSeriesSet, folder: str, tomograms: dict | None = None,
                             name: str = "tilt_series.star", angles: str = "image", warns: list | None = None) -> str:
    """RELION 5 tilt_series.star (+ tilt_series/<name>.star) of a set: micrographs, CTF and alignment where known
    (enabled tilts only, as RELION after ExcludeTiltImages). tomograms: {name: dict(binning, size_px, half1, half2,
    tomogram)} adds the Tomograms columns. Returns the global star path.

    angles: "image" (default) = every astigmatism angle in the image frame, RELION's: strip-fitted angles of a
    TomoMotionCtf before CTF_ANGLE_MODEL 2, and those of an old star import, turned on a copy (_angle_frames; the
    set itself is not changed);
    "as_read" = as the set holds them (an extraction's export: the CTF its stacks were cut with). Each series' star
    says which frame its rlnDefocusAngle is in, in a comment before its block (ANGLE_MARK; star_angle_mark reads it,
    TomoImport ctf_angle_frame auto follows it): image, strip (with each row's turn to the image frame) or unknown.
    warns: gets a line per series whose enabled tilts include some with no defocus (written as not a number, as the
    Warp export says too), for the caller's log and summary."""
    from .star import write_star
    os.makedirs(os.path.join(folder, "tilt_series"), exist_ok=True)
    ts_set, frames = _angle_frames(project, ts_set, angles)
    glob_rows = []
    for i, s in enumerate(ts_set.series):
        df = ts_set.table(i)
        keep = df["enabled"].astype(bool).to_numpy()
        df = df[keep]
        mic_apix = s.get("mic_apix") or s.get("apix")
        from .tomo_trajectory import named_movies
        movies = named_movies([project.abs(p) if isinstance(p, str) and p else "" for p in df["movie"]]) \
            if "movie" in df else []      # (named but not on disk: kept; the older jobs' working folder: none)
        # rlnMicrographMovieName only when a tilt has a movie (a stack import has none): RELION reads it only to correct
        # motion, our readers take rlnMicrographName without it (read_relion_tilt_series, tomo_trajectory.star_rows);
        # a tilt without one among tilts with one is written "" (write_star), never an empty field that shifts the row
        o = pd.DataFrame(dict(rlnMicrographMovieName=movies) if any(movies) else {}, index=df.index)
        o = o.assign(rlnTomoTiltMovieFrameCount=df["frames"].astype(int),
                     rlnTomoNominalStageTiltAngle=df["tilt_deg"], rlnTomoNominalTiltAxisAngle=df["axis_deg"],
                     rlnMicrographPreExposure=df["pre_exposure"], rlnTomoNominalDefocus=df["defocus_nominal_um"])
        for kind, c in (("even", "rlnMicrographNameEven"), ("odd", "rlnMicrographNameOdd"),
                        ("micrograph", "rlnMicrographName")):
            if kind in df:
                o[c] = [project.abs(p) for p in df[kind]]
        if s.get("ctf"):
            o["rlnDefocusU"], o["rlnDefocusV"] = df["defocus_u"], df["defocus_v"]
            nodf = int((~(np.isfinite(df["defocus_u"].to_numpy(np.float64))
                          & np.isfinite(df["defocus_v"].to_numpy(np.float64)))).sum())
            if nodf and warns is not None:       # (a fit that measured no defocus, a RELION star's empty value)
                warns.append(no_defocus_note(s["name"], nodf, "RELION"))
            if s.get("aligned"):
                # RELION reads a tilt's defocus as the tomogram centre's: a strip fit's (the image centre's) carried
                # there (ctf_origin_offset: 0 for a series recorded otherwise; it reads CELERIS_TOMO_CTF_AT as the
                # engine and the Warp export do - the record alone was asked here), as TomoExtract cut the images
                A = tilt_matrices(df["x_tilt"].to_numpy(), df["y_tilt"].to_numpy(), df["z_rot"].to_numpy())
                d0 = ctf_origin_offset(s, A, np.c_[df["x_shift_a"].to_numpy(), df["y_shift_a"].to_numpy()])
                o["rlnDefocusU"] = df["defocus_u"].to_numpy() + d0
                o["rlnDefocusV"] = df["defocus_v"].to_numpy() + d0
            z0 = float((s.get("tomogram") or {}).get("z_offset_a") or 0.0)
            if z0 and s.get("aligned"):
                # RELION's depth is from the tomogram's centre (z0 in our frame): a particle's (A x)_z is ours minus
                # A[2,2] z0, so its defocus (U + hand x depth) matches the one the images were cut with only when the
                # tilt's defocus carries hand x A[2,2] x z0
                A = tilt_matrices(df["x_tilt"].to_numpy(), df["y_tilt"].to_numpy(), df["z_rot"].to_numpy())
                dz = float(s["hand"]) * A[:, 2, 2] * z0
                o["rlnDefocusU"] = np.asarray(o["rlnDefocusU"], np.float64) + dz
                o["rlnDefocusV"] = np.asarray(o["rlnDefocusV"], np.float64) + dz
            o["rlnCtfAstigmatism"] = (df["defocus_u"] - df["defocus_v"]).abs()
            o["rlnDefocusAngle"], o["rlnCtfMaxResolution"] = df["defocus_angle"], df["ctf_fit_res_a"]
            if "ctf_scale" in df and np.isfinite(df["ctf_scale"].to_numpy(np.float64)).all():
                o["rlnCtfScalefactor"] = df["ctf_scale"]          # (none: RELION takes 1, as TomoExtract does)
            if "ctf_bfactor" in df and np.isfinite(df["ctf_bfactor"].to_numpy(np.float64)).all():
                # TomoCtfRefine's B per tilt, applied in the extraction's CTF weights (engine.ctf_2d: exp(-B s^2 / 4),
                # RELION's CTF B-factor); RELION reads it per tilt (the tilt-series STAR's rlnCtfBfactor), but its
                # refinement leaves it out of the CTF it builds - the export says so (tomo_extract.export_notes)
                o["rlnCtfBfactor"] = df["ctf_bfactor"]
        if s.get("aligned"):
            o["rlnTomoXTilt"], o["rlnTomoYTilt"], o["rlnTomoZRot"] = df["x_tilt"], df["y_tilt"], df["z_rot"]
            # RELION's origin is the tomogram's centre: a tomogram centred at height z0 moves the shifts by A (0,0,z0)
            z0 = float((s.get("tomogram") or {}).get("z_offset_a") or 0.0)
            A = tilt_matrices(df["x_tilt"].to_numpy(), df["y_tilt"].to_numpy(), df["z_rot"].to_numpy())
            o["rlnTomoXShiftAngst"] = df["x_shift_a"].to_numpy() + A[:, 0, 2] * z0
            o["rlnTomoYShiftAngst"] = df["y_shift_a"].to_numpy() + A[:, 1, 2] * z0
        p = os.path.join(folder, "tilt_series", f"{s['name']}.star")
        fr, turn = frames.get(i, (None, None))
        write_star(p, {s["name"]: o}, comments=angle_mark_lines(fr, None if turn is None else turn[keep])
                   if s.get("ctf") and fr else ())
        row = dict(rlnTomoName=s["name"], rlnVoltage=s["kv"], rlnSphericalAberration=s["cs_mm"],
                   rlnAmplitudeContrast=s["amp_contrast"], rlnMicrographOriginalPixelSize=s["apix"],
                   rlnTomoHand=s["hand"], rlnOpticsGroupName="optics1", rlnTomoTiltSeriesPixelSize=mic_apix,
                   rlnTomoTiltSeriesStarFile=os.path.abspath(p))
        t = (tomograms or {}).get(s["name"])
        if t:
            sz = [int(round(float(v))) for v in t["size_px"]]
            row.update(rlnTomoTomogramBinning=float(t["binning"]), rlnTomoSizeX=sz[0], rlnTomoSizeY=sz[1],
                       rlnTomoSizeZ=sz[2])
            if t.get("tomogram"):                    # (an empty field would shift the row's later columns)
                row["rlnTomoReconstructedTomogram"] = t["tomogram"]
            if t.get("half1"):
                row.update(rlnTomoReconstructedTomogramHalf1=t["half1"], rlnTomoReconstructedTomogramHalf2=t["half2"])
        glob_rows.append(row)
    out = os.path.join(folder, name)
    write_star(out, {"global": pd.DataFrame(_global_rows(glob_rows))})
    return out


def no_defocus_note(name: str, n: int, files: str) -> str:
    """The warning of an export (RELION, Warp) whose series has n used tilts without a defocus."""
    return (f"{name}: {n} tilts used have no CTF values: their defocus is written as not a number in the {files} "
            "files - leave them out (TomoAlign exclude) or give their defocus")


def _global_rows(rows: list) -> list:
    """The global table's rows with one set of columns: a STAR loop has no empty field, and rows of unlike keys were
    written with nan sizes (as reals, in every row) and the word None for a tomogram's path - a file our own reader
    refused. When some series have a tomogram, those without one (not aligned, not reconstructed) are left out of
    the table (their tilt_series/<name>.star is still written); a tomogram or half-map path column stays only when
    every row has it."""
    if any("rlnTomoSizeX" in r for r in rows):
        rows = [r for r in rows if "rlnTomoSizeX" in r]
    for c in ("rlnTomoReconstructedTomogram", "rlnTomoReconstructedTomogramHalf1", "rlnTomoReconstructedTomogramHalf2"):
        if not all(c in r for r in rows):
            rows = [{k: v for k, v in r.items() if k != c} for r in rows]
    return rows


# --------------------------------------------------------------------------------------------- astigmatism angles
CTF_ANGLE_MODEL = 2      # the frame of a TomoMotionCtf's astigmatism angles (tomo_preprocess.tilt_ctf): 1 = a strip fit's
                         # angle as estimate_ctf gave it, in the strip's frame (the image's turned by the tilt axis); 2 =
                         # the image's, as every reader of defocus_angle takes it. Recorded in each series' record
                         # (`ctf_angle_model`) by every job that writes or converts its angles; the job parameter of
                         # the same name is the fallback for series recorded without it
CTF_ANGLE_READ = 2       # a job's parameter `ctf_angle_read`: 2 = it reads angles in the image frame, strip-fitted
                         # angles of an earlier TomoMotionCtf turned on reading (image_frame_angles); jobs made before
                         # it (none = 1) read the angles as stored, so they run again as they ran
CTF_ANGLE_READERS = ("TomoAlign", "TomoReconstruct", "TomoPick", "TomoExtract", "TomoCtfRefine", "TomoPolish",
                     "TomoExportWarp", "TomoReconstructParticle", "TomoRefine3D", "TomoClass3D",
                     "TomoCropSubvolumes", "SubtomoRefine")    # (Project.new_job stamps them)
PARENT_KEYS = ("tilts", "tomograms", "extract", "picks", "stacks")   # the input a job's tilt series is made from


def strip_fitted(tilt_deg, side_a: float, spread_a: float):
    """Whether TomoMotionCtf fits the CTF of a tilt on a strip along the tilt axis (tomo_preprocess.tilt_ctf): the
    strip, strip_spread / |tan(tilt)| wide, is narrower than the image's shorter side (side_a, Å). Array or bool."""
    t = np.abs(np.tan(np.radians(np.asarray(tilt_deg, np.float64))))
    width = np.where(t > 1e-3, spread_a / np.maximum(t, 1e-12), 1e9)
    out = width < side_a
    return bool(out) if out.ndim == 0 else out


def _row_uids(ts: "TiltSeriesSet") -> np.ndarray:
    if "tilt_uid" in ts.tilts:
        return np.asarray(ts.tilts["tilt_uid"], np.int64)
    out = np.zeros(len(ts.tilts["ts"]), np.int64)
    for i, ser in enumerate(ts.series):
        r = ts.rows(i)
        out[r] = tilt_uids(ser["name"], np.asarray(ts.tilts["z_value"])[r], np.asarray(ts.tilts["tilt_deg"])[r])
    return out


def tilts_parent(project: Project, job) -> Job | None:
    """The job whose tilt series `job` read and carries on (its `tilts` input, else its tomograms', extraction's,
    picks' or stacks' job, else the first input holding a tilt series), or None."""
    j = project.job(job)
    refs = [j.params.get(k) for k in PARENT_KEYS] + list(j.inputs)
    for v in refs:
        if v in (None, "") or isinstance(v, (list, dict)):
            continue
        try:
            p = project.job(v)
        except (KeyError, ValueError, TypeError):
            continue
        if p.id != j.id and os.path.exists(os.path.join(p.path, "tilt_series.json")):
            return p
    return None


def _series_side_a(project: Project, ts: "TiltSeriesSet", i: int) -> float | None:
    """The shorter side (Å) of a series' tilt images: its record's shape x mic_apix, else the first image's header."""
    ser = ts.series[i]
    apix = ser.get("mic_apix") or ser.get("apix")
    if ser.get("shape") and apix:
        return float(min(ser["shape"])) * float(apix)
    for p in ts.tilt_files(project, i, "micrograph"):
        if p and os.path.isfile(p):
            try:
                import mrcfile
                with mrcfile.open(p, header_only=True, permissive=True) as m:
                    a = float(m.voxel_size.x) or float(apix or 0)
                    return float(min(int(m.header.ny), int(m.header.nx))) * a if a else None
            except (OSError, ValueError):
                return None
    return None


def astig_same(u1, v1, a1, u2, v2, a2, tol_a: float = 0.5) -> np.ndarray:
    """Whether two CTFs have the same astigmatism: its Cartesian vector (U - V) / 2 (cos 2a, sin 2a) within tol_a Å or
    1e-3 of its size (0.03 deg at any astigmatism: the vector moves 2 h sin(da)). The same astigmatism written another way is the same: the angle mod
    180, or U and V swapped with the angle +-90 (TomoCtfRefine's refit writes every tilt's angle in (-90, 90]: 120.7 ->
    -59.3). The mean defocus is not compared: a defocus refit keeps the angle where it was. NaN: not the same."""
    def vec(u, v, a):
        h = 0.5 * (np.asarray(u, np.float64) - np.asarray(v, np.float64))
        t = np.radians(2 * np.asarray(a, np.float64))
        return h * np.cos(t), h * np.sin(t), np.abs(h)
    x1, y1, m1 = vec(u1, v1, a1)
    x2, y2, m2 = vec(u2, v2, a2)
    d = np.hypot(x1 - x2, y1 - y2)
    return np.isfinite(d) & (d <= np.maximum(tol_a, 1e-3 * np.maximum(m1, m2)))


def _series_model(j, ser: dict) -> int:
    """The angle model of a TomoMotionCtf's rows in one of its series: the series' record, else the job's parameter
    (absent: 1, a job made before CTF_ANGLE_MODEL 2)."""
    m = ser.get("ctf_angle_model")
    return int(m) if m is not None else int(j.params.get("ctf_angle_model", 1))


def strip_frame_turns(project: Project, job, ts: "TiltSeriesSet | None" = None, report: dict | None = None,
                      _depth: int = 0) -> dict:
    """{tilt_uid: (axis_deg, fitting job's name)} of the tilts of a job's tilt series whose astigmatism angle is in a
    CTF strip's frame (a TomoMotionCtf with CTF_ANGLE_MODEL 1): the image's angle is that + axis_deg (mod 180), the
    axis the strip was cut along. A series recorded with ctf_angle_model >= 2 holds none. Otherwise the angle is
    followed to the job that last wrote it: a row whose astigmatism equals its parent's (tilts_parent; by tilt_uid;
    astig_same: as a CTF, not as a number) was carried, and is the parent's; a row this job changed was written here -
    by a TomoMotionCtf with model 1 (_series_model: the series' record, else the job's parameter, absent = 1) on a
    strip when strip_fitted (its tilt, its image's shorter side, its strip_spread_a; tilts it gave the series'
    defocus, ctf_from_series, have no astigmatism and are left as they are), by anything else (an imported CTF, a
    TomoCtfRefine reading the image frame) in the image frame. Nothing is recorded about which tilts were fitted on a
    strip in jobs before the model: the rule tilt_ctf chose them by decides.

    A TomoImport of a RELION star made before its ctf_angle_frame setting read every angle as written: tilts its
    star's frame would turn now (old_star_import_turns) are not turned (the job keeps what it read) but reported.

    report (a dict, filled): "refit" {job name: {series name: tilts}} - tilts an old TomoCtfRefine (ctf_angle_read
    1, astigmatism on) refitted from a strip-frame angle: neither frame, left as stored; "refit_uids" {tilt_uid: job
    name} of them; "import" {job name: {series name: tilts}} - strip-frame tilts of an old star import (above), left
    as stored, and "import_turns" {tilt_uid: (turn, import job's name)} of them (the turn that puts them in the image
    frame: what an export or a new import of them uses); "unknown" [series names] whose frame could not be followed
    (a tilt set that cannot be read, no image size, a lineage deeper than 40); "files" [tilt_series.json files read].
    Each is of the rows as this job holds them (carried down from where they were written, like the turns)."""
    rep = report if report is not None else {}
    out, imp, refit = _frame_turns(project, job, ts, rep, _depth)
    if imp or refit:
        if ts is None:
            ts = TiltSeriesSet.load(project, project.job(job))
        nm = dict(zip(_row_uids(ts).tolist(), np.array([x["name"] for x in ts.series], object)[
            np.asarray(ts.tilts["ts"], np.int64)].tolist()))
        for key, d, name_of in (("import", imp, lambda v: v[1]), ("refit", refit, lambda v: v)):
            for u, v in d.items():
                per = rep.setdefault(key, {}).setdefault(name_of(v), {})
                per[nm[u]] = per.get(nm[u], 0) + 1
    if imp:
        rep.setdefault("import_turns", {}).update(imp)
    if refit:
        rep.setdefault("refit_uids", {}).update(refit)
    return out


def _is_old_star_import(j) -> bool:
    """A TomoImport of a RELION star that read its astigmatism angles as written, before ctf_angle_frame (the
    setting absent, or "legacy": what such a job migrates to, so a rerun or a restart in place reads and records
    as it did)."""
    return j.type == "TomoImport" and bool(j.params.get("star")) and \
        str(j.params.get("ctf_angle_frame", "legacy")) == "legacy"


def _frame_turns(project, job, ts, rep, _depth):
    """strip_frame_turns' lookup: (turns, old-import turns {uid: (turn, name)}, refit {uid: job name}), each of the
    rows as job holds them."""
    j = project.job(job)
    if ts is None:
        ts = TiltSeriesSet.load(project, j)
    n = len(ts.tilts["ts"])
    ang = ts.column("defocus_angle").astype(np.float64)
    open_ = np.zeros(n, bool)
    for i, ser in enumerate(ts.series):
        if int(ser.get("ctf_angle_model") or 0) < CTF_ANGLE_MODEL:
            open_[ts.rows(i)] = True
    open_ &= np.isfinite(ang)
    if not open_.any():
        return {}, {}, {}
    names = np.array([ser["name"] for ser in ts.series], object)[np.asarray(ts.tilts["ts"], np.int64)]

    def unknown(rows):
        u = rep.setdefault("unknown", [])
        for nm in dict.fromkeys(names[rows].tolist()):
            if nm not in u:
                u.append(nm)
    if _depth > 40:
        unknown(np.flatnonzero(open_))
        return {}, {}, {}
    uid = _row_uids(ts)
    parent = tilts_parent(project, j)
    pts, carried, have = None, np.zeros(n, bool), np.zeros(n, bool)
    if parent is not None:
        try:
            pts = TiltSeriesSet.load(project, parent)
            rep.setdefault("files", []).append(os.path.join(parent.path, "tilt_series.json"))
        except (OSError, ValueError, KeyError):
            unknown(np.flatnonzero(open_))
            return {}, {}, {}
    if pts is not None and "defocus_angle" in pts.tilts:
        at = {u_: k for k, u_ in enumerate(_row_uids(pts).tolist())}
        pk = np.array([at.get(int(u_), -1) for u_ in uid], np.int64)
        have = open_ & (pk >= 0)
        q = np.maximum(pk, 0)
        same = astig_same(ts.column("defocus_u"), ts.column("defocus_v"), ang,
                          pts.column("defocus_u")[q], pts.column("defocus_v")[q], pts.column("defocus_angle")[q])
        carried = have & same
    up, up_imp, up_refit = _frame_turns(project, parent, pts, rep, _depth + 1) if have.any() else ({}, {}, {})
    out, imp, refit = {}, {}, {}
    own = open_ & ~carried
    if j.type == "TomoMotionCtf" and j.params.get("ctf", "fit") != "none":
        own &= ~(np.nan_to_num(ts.column("ctf_from_series", default=0.0)) > 0)
        spread = float(j.params.get("strip_spread_a", 1200.0))      # (TomoMotionCtfSettings' default)
        tilt = np.asarray(ts.tilts["tilt_deg"], np.float64)
        axis = np.asarray(ts.tilts["axis_deg"], np.float64)
        for i, ser in enumerate(ts.series):
            r = ts.rows(i)
            r = r[own[r]]
            if not len(r) or _series_model(j, ser) >= CTF_ANGLE_MODEL:
                continue
            side = _series_side_a(project, ts, i)
            if side is None:
                unknown(r)
                continue
            for k in r[strip_fitted(tilt[r], side, spread)]:
                out[int(uid[k])] = (float(axis[k]), j.name)
    elif _is_old_star_import(j):
        flags = old_star_import_turns(project, j, ts)    # (a star import before ctf_angle_frame: read as written)
        if flags is None:                                # (cannot be known: its star gone or unreadable)
            unknown(np.flatnonzero(own))
        elif flags:
            rep.setdefault("files", []).append(str(j.params["star"]))
            for k in np.flatnonzero(own):
                if int(uid[k]) in flags:
                    imp[int(uid[k])] = (float(flags[int(uid[k])]), j.name)
    elif j.type == "TomoCtfRefine" and j.params.get("astigmatism") and \
            int(j.params.get("ctf_angle_read", 1)) < CTF_ANGLE_READ:
        for k in np.flatnonzero(own & have):           # (refitted from the parent's angle, not turned before)
            if int(uid[k]) in up or int(uid[k]) in up_imp:
                refit[int(uid[k])] = j.name
    for k in np.flatnonzero(carried):
        u = int(uid[k])
        for src, dst in ((up, out), (up_imp, imp), (up_refit, refit)):
            if u in src:
                dst[u] = src[u]
    return out, imp, refit


def image_frame_angles(project: Project, ts: "TiltSeriesSet", source=None, reader=None, log=None) -> dict | None:
    """A reading job's tilt series (ts, loaded from `source`: by default the job TiltSeriesSet.load read it from) with
    every astigmatism angle in the image frame: the strip-fitted angles of TomoMotionCtf jobs before CTF_ANGLE_MODEL 2
    (strip_frame_turns) turned by the axis they were fitted along (mod 180), and the series whose angles are all known
    to be the image's recorded ctf_angle_model 2. Only for a reader made with ctf_angle_read >= 2 (reader None:
    always); a job made before reads the angles as stored. Imported CTFs (RELION, Warp, IMOD, AreTomo) are the image's
    already and never turned. Tilts an old TomoCtfRefine refitted from strip-frame angles, and series whose lineage
    cannot be followed, are left as stored, their series not recorded, and named in a warning. Returns None, or
    {tilts, jobs: {name: tilts}, note, warnings} (each said once in log)."""
    if reader is not None and int(project.job(reader).params.get("ctf_angle_read", 1)) < CTF_ANGLE_READ:
        return None
    source = ts.source if source is None else source
    if source is None:
        return None
    rep = {}
    turns = strip_frame_turns(project, source, ts, rep)
    per = {}
    if turns:
        ang = ts.column("defocus_angle").astype(np.float64)
        for k, u in enumerate(_row_uids(ts).tolist()):
            if u in turns:
                a, name = turns[u]
                ang[k] = (ang[k] + a) % 180.0
                per[name] = per.get(name, 0) + 1
        ts.tilts["defocus_angle"] = ang.astype(np.float32)
    left = set(rep.get("unknown", ()))
    for v in list(rep.get("refit", {}).values()) + list(rep.get("import", {}).values()):
        left |= set(v)
    for ser in ts.series:
        if ser["name"] not in left:
            ser["ctf_angle_model"] = CTF_ANGLE_MODEL
    warnings = []
    for name, v in sorted(rep.get("refit", {}).items()):
        warnings.append(f"{sum(v.values())} tilts refitted from strip-frame angles by job {name} (its astigmatism "
                        "fit started from angles stored in the CTF strip's frame; series " + ", ".join(sorted(v)) +
                        "): left as stored - refit astigmatism again with a new TomoCtfRefine")
    for name, v in sorted(rep.get("import", {}).items()):
        warnings.append(old_import_warning(name, v))
    if rep.get("unknown"):
        u = rep["unknown"]
        warnings.append(f"the frame of the astigmatism angles of {len(u)} tilt series (" + ", ".join(u[:8]) +
                        (" ..." if len(u) > 8 else "") + ") could not be followed through the jobs they came from (a "
                        "tilt set, tilt image or imported star that cannot be read): read as stored")
    note = None
    if per:
        note = ("astigmatism angles of " + ", ".join(f"{v} strip-fitted tilts of {k}" for k, v in sorted(per.items()))
                + " turned into the image frame (+ the tilt axis of their CTF strip: stored in the strip's frame "
                "before CTF_ANGLE_MODEL 2)")
    if log is not None:
        for m in ([note] if note else []) + [f"warning: {w}" for w in warnings]:
            log(m)
    if not per and not warnings:
        return None
    return dict(tilts=sum(per.values()), jobs=per, note=note, warnings=warnings)


def old_import_warning(name: str, per: dict) -> str:
    """The warning on strip-frame tilts of an old star import (strip_frame_turns' report "import")."""
    return (f"{sum(per.values())} tilts of {name}, a TomoImport of a RELION star written by an older Celeris job "
            "(series " + ", ".join(sorted(per)[:8]) + (" ..." if len(per) > 8 else "") + "), hold astigmatism "
            "angles in the CTF strip's frame (stored so before the astigmatism-angle correction): read as stored - "
            "import the star again with a new TomoImport (ctf_angle_frame auto) and make the jobs again from it")


def note_angles(summ: dict, angles: dict | None) -> dict:
    """A reader's summary with image_frame_angles' result: key ctf_angles_turned, its warnings among the summary's."""
    if angles:
        summ["ctf_angles_turned"] = angles
        if angles.get("warnings"):
            summ["warnings"] = list(dict.fromkeys(list(summ.get("warnings") or []) + list(angles["warnings"])))
    return summ


def extraction_angle_warning(project: Project, extraction, reader=None) -> str:
    """'' or the warning of a job reading tilt-stack particles (TomoRefine3D, TomoReconstructParticle, TomoClass3D made
    with ctf_angle_read >= 2; reader None: always - Class2D, ModeMaps of a tilt-stack Modes3D job) whose extraction was cut with
    strip-frame astigmatism angles (strip_frame_turns): the stacks carry that CTF (premultiplied; the 3D jobs' CTF is
    always their extraction's), so the job cannot turn it - a new TomoExtract can. A lineage that cannot be read: no
    warning."""
    try:
        if reader is not None and int(project.job(reader).params.get("ctf_angle_read", 1)) < CTF_ANGLE_READ:
            return ""
        e = project.job(extraction)
        rep = {}
        turns = strip_frame_turns(project, e, report=rep)
    except Exception:                                    # noqa: BLE001 - a warning only
        return ""
    if not turns and not rep.get("import"):
        return ""
    msgs = []
    if turns:
        per = {}
        for _, name in turns.values():
            per[name] = per.get(name, 0) + 1
        msgs.append(f"the particles of {e.name} were cut with the astigmatism angles of "
                    + ", ".join(f"{v} strip-fitted tilts of {k}" for k, v in sorted(per.items()))
                    + " in the CTF strip's frame (stored so before CTF_ANGLE_MODEL 2: off by the tilt axis); the stacks "
                    "carry that CTF, so this job cannot correct it - a new TomoExtract of the same picks cuts them "
                    "with the angles in the image frame")
    for name, v in sorted((rep.get("import") or {}).items()):
        msgs.append(f"the particles of {e.name} were cut with the astigmatism angles of {sum(v.values())} tilts of "
                    f"{name}, a TomoImport of a RELION star written by an older Celeris job, in the CTF strip's frame "
                    "(read as written; off by the tilt axis); the stacks carry that CTF, so this job cannot correct "
                    "it - import the star again with a new TomoImport (ctf_angle_frame auto) and extract from it")
    return "; ".join(msgs)


# --------------------------------------------------------------------------------------------- frames of STAR files
ANGLE_MARK = "celeris_ctf_angle_frame"   # the comment before the block of each tilt series' star Celeris writes
                                         # (write_relion_tilt_series): the frame of its rlnDefocusAngle - image,
                                         # strip (+ "turns_deg" and one turn per data row, in the file's order: the
                                         # image-frame angle is the angle + the turn, mod 180;
                                         # nan: that row's frame is not known) or unknown. A comment:
                                         # RELION 5 skips it (star.write_star) and does not write it back
ANGLE_FRAMES = ("auto", "image", "strip")   # TomoImport ctf_angle_frame
_MARK_TEXT = dict(image="Celeris: rlnDefocusAngle is in the image frame (RELION's convention)",
                  strip="Celeris: rlnDefocusAngle of the tilts fitted on a CTF strip is in the strip's frame (stored "
                        "so by Celeris before its astigmatism-angle correction); image-frame angle = angle + the "
                        "row's turn below (deg, mod 180, one per row in file order; nan: its frame is not known)",
                  unknown="Celeris: the frame of rlnDefocusAngle could not be followed through the jobs it came from")


def angle_mark_lines(frame: str, turns=None) -> list[str]:
    """The header comments (star.write_star comments) of a tilt series' star whose angles are in `frame`."""
    if frame not in _MARK_TEXT:
        raise ValueError(f"astigmatism-angle frame {frame!r}: image, strip or unknown")
    line = f"{ANGLE_MARK} {frame}"
    if frame == "strip":
        line += " turns_deg " + " ".join(f"{float(t):.4f}" for t in np.asarray(turns, np.float64))
    return [_MARK_TEXT[frame], line]


def star_angle_mark(path: str) -> dict | None:
    """The ANGLE_MARK of a tilt series' star: {frame, turns (strip: a list in the file's row order, None when it
    cannot be read)}, or None (no mark: a star of RELION, another program or a Celeris version before the mark)."""
    from .star import header_comments
    try:
        lines = header_comments(path)
    except (OSError, UnicodeDecodeError):
        return None
    for c in lines:
        w = c.split()
        if len(w) >= 2 and w[0] == ANGLE_MARK:
            out = dict(frame=w[1], turns=None)
            if w[1] == "strip" and len(w) > 2 and w[2] == "turns_deg":
                try:
                    out["turns"] = [float(x) for x in w[3:]]
                except ValueError:
                    pass
            return out
    return None


def _angle_frames(project, ts_set: "TiltSeriesSet", angles: str):
    """(the set to write, {series index: (frame, per-row turns of the series or None)}) for write_relion_tilt_series.
    Each row's turn to the image frame is followed through the set's source job (strip_frame_turns): a strip fit's
    axis, an old star import's known turn (import_turns), NaN for a row whose frame is not known (an old refit, a
    lineage that cannot be read), else 0. as_read writes the angles as held: a series with any turn other than 0 is
    marked strip with them; image turns every row it can: a series with a row it cannot is marked strip with turn 0
    for the turned rows and NaN for that one. A series without a known row: unknown (an importer follows its tilts
    as if unmarked)."""
    if angles not in ("image", "as_read"):
        raise ValueError(f"angles must be image or as_read, not {angles!r}")
    if "defocus_angle" not in ts_set.tilts or not any(x.get("ctf") for x in ts_set.series):
        return ts_set, {}
    src = getattr(ts_set, "source", None)
    names = [x["name"] for x in ts_set.series]
    rep, turns = {}, {}
    if src is not None:
        try:
            turns = strip_frame_turns(project, src, ts_set, rep)
        except Exception:                       # noqa: BLE001 - a lineage that cannot be read: as held, "unknown"
            rep = dict(unknown=names)
    imp = rep.get("import_turns") or {}
    refit = rep.get("refit_uids") or {}
    unknown = set(rep.get("unknown") or ())
    uid = _row_uids(ts_set)
    t = np.zeros(len(uid))
    for k, u in enumerate(uid.tolist()):
        if u in turns:
            t[k] = turns[u][0]
        elif u in imp:
            t[k] = imp[u][0]
        elif u in refit:
            t[k] = np.nan
    for i, x in enumerate(ts_set.series):
        if int(x.get("ctf_angle_model") or 0) < CTF_ANGLE_MODEL and (src is None or x["name"] in unknown):
            t[ts_set.rows(i)] = np.nan
    out = ts_set
    if angles == "image":
        out = TiltSeriesSet([dict(x) for x in ts_set.series], dict(ts_set.tilts))
        a = np.array(ts_set.tilts["defocus_angle"], np.float64, copy=True)
        k = np.isfinite(t) & (t != 0) & np.isfinite(a)
        a[k] = (a[k] + t[k]) % 180.0
        out.tilts["defocus_angle"] = a.astype(np.asarray(ts_set.tilts["defocus_angle"]).dtype)
        out.source = src
        t = np.where(np.isfinite(t), 0.0, np.nan)
    frames = {}
    for i in range(len(ts_set.series)):
        r = t[ts_set.rows(i)]
        if len(r) and np.isnan(r).all():
            frames[i] = ("unknown", None)
        elif np.isnan(r).any() or np.any(r != 0):
            frames[i] = ("strip", r)
        else:
            frames[i] = ("image", None)
    return out, frames


class ProjectFiles:
    """Another Celeris project read from its job folders alone (jobs/NNN_*/job.json, tilt_series.json): the part of
    Project that strip_frame_turns and TiltSeriesSet.load use (job, abs, root). Opening it with Project() would write
    to its catalog and project.json; this writes nothing."""
    remote = False

    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        self.db_path = os.path.join(self.root, "project.db")
        self._names = None

    def _index(self) -> dict:
        if self._names is None:
            self._names = {}
            try:
                for d in os.listdir(os.path.join(self.root, "jobs")):
                    m = re.match(r"^(\d+)_", d)
                    if m:
                        self._names[int(m.group(1))] = d
            except OSError:
                pass
        return self._names

    def job(self, ref) -> Job:
        if isinstance(ref, Job):
            ref = ref.id
        if isinstance(ref, str):
            ref = os.path.basename(ref.rstrip("/"))
            m = re.match(r"^(\d+)(_|$)", ref)
            if not m:
                raise KeyError(f"no job {ref!r}")
            ref = int(m.group(1))
        if not isinstance(ref, (int, np.integer)):
            raise TypeError(f"a job reference: {ref!r}")
        name = self._index().get(int(ref))
        try:
            with open(os.path.join(self.root, "jobs", name or "", "job.json"), encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError, TypeError):
            raise KeyError(f"no job {ref!r} in {self.root}") from None
        ins = d.get("inputs") or []
        ins = [int(k) for k in (ins.keys() if isinstance(ins, dict) else ins)]
        return Job(int(d["id"]), d["type"], d.get("name") or name, d.get("label", ""), d.get("params") or {}, ins,
                   d.get("status", ""), self.root)

    def abs(self, rel: str) -> str:
        from . import pathmap
        return pathmap.join(self.root, rel)


def _project_root(path: str, memo: dict) -> str | None:
    """The Celeris project folder a file lies in (the nearest parent holding project.db and jobs/), or None."""
    d = os.path.dirname(os.path.abspath(path))
    seen = []
    for _ in range(16):
        if d in memo:
            r = memo[d]
            break
        seen.append(d)
        if os.path.isfile(os.path.join(d, "project.db")) and os.path.isdir(os.path.join(d, "jobs")):
            r = d
            break
        up = os.path.dirname(d)
        if up == d:
            r = None
            break
        d = up
    else:
        r = None
    for x in seen:
        memo[x] = r
    return r


def _job_of_path(root: str, path: str) -> int | None:
    """The job a file of a project belongs to: data/NNN/... or jobs/NNN_.../..., else None."""
    parts = os.path.relpath(os.path.abspath(path), root).split(os.sep)
    if len(parts) > 2 and parts[0] == "data" and parts[1].isdigit():
        return int(parts[1])
    if len(parts) > 2 and parts[0] == "jobs":
        m = re.match(r"^(\d+)_", parts[1])
        return int(m.group(1)) if m else None
    return None


def _path_keys(p: str) -> list[str]:
    a = os.path.normpath(os.path.abspath(p))
    try:
        r = os.path.realpath(a)
    except OSError:
        r = a
    return [a] if r == a else [a, r]


class _CelerisSources:
    """The Celeris jobs a star's tilts came from (star_angle_frames, auto / strip): the job whose folder holds the
    star (its relion/ export), then the jobs whose data / job folders hold its tilt images. A tilt is followed to the
    first of them that has its micrograph (by path) with the same astigmatism as a CTF (astig_same): its angle is
    that job's stored one, in the frame strip_frame_turns finds for it."""

    def __init__(self, project):
        self.project = project
        self._roots, self._views, self._sets = {}, {}, {}

    def view(self, root: str):
        if root not in self._views:
            p = self.project
            same = p is not None and os.path.normpath(os.path.realpath(p.root)) == os.path.normpath(
                os.path.realpath(root))
            self._views[root] = p if same else ProjectFiles(root)
        return self._views[root]

    def candidate(self, path: str):
        root = _project_root(path, self._roots)
        if root is None:
            return None
        jid = _job_of_path(root, path)
        return None if jid is None else (root, jid)

    def tilt_set(self, key):
        """(view, job, set, {path key: row}, turns, report) of a candidate, or None (it holds no readable set)."""
        if key not in self._sets:
            root, jid = key
            out = None
            try:
                v = self.view(root)
                j = v.job(jid)
                if os.path.exists(os.path.join(j.path, "tilt_series.json")):
                    ts = TiltSeriesSet.load(v, j)
                    if "defocus_angle" in ts.tilts:
                        at = {}
                        for i in range(len(ts.series)):
                            for r, f in zip(ts.rows(i), ts.tilt_files(v, i, "micrograph")):
                                if f:
                                    for k in _path_keys(f):
                                        at.setdefault(k, int(r))
                        rep = {}
                        turns = strip_frame_turns(v, j, ts, rep)
                        out = (v, j, ts, at, turns, rep)
            except Exception:                    # noqa: BLE001 - a job that cannot be read is not a source
                out = None
            self._sets[key] = out
        return self._sets[key]

    def turns(self, star: str, ser: dict, cols: dict):
        """(per-row turn to the image frame, NaN where not followed; per-row mask of the tilts not followed whose
        tilt image a Celeris job holds with another astigmatism - a later fit, or angles in neither frame: never
        turned by the strip rule; {job name: tilts followed}; warnings) of one imported series. A tilt whose job got
        it from an old star import (strip_frame_turns' import_turns) takes that import's known turn; one whose frame
        that job cannot tell (an old refit, a lineage that cannot be read) is looked up in the next candidate (the
        micrograph's own job), and is not followed when none can tell."""
        n = len(cols["defocus_angle"])
        out = np.full(n, np.nan)
        seen = np.zeros(n, bool)
        jobs, warns, differ, neither = {}, [], {}, {}
        mics = (ser.get("files") or {}).get("micrograph") or [""] * n
        keys = []
        for p in (star, ser.get("_star_file")):
            c = self.candidate(p) if p else None
            if c is not None and c not in keys:
                keys.append(c)
        U, V, A = (np.asarray(cols[c], np.float64) for c in ("defocus_u", "defocus_v", "defocus_angle"))
        for k in range(n):
            c = self.candidate(mics[k]) if mics[k] else None
            for key in keys + ([c] if c is not None and c not in keys else []):
                hit = self.tilt_set(key)
                if hit is None:
                    continue
                v, j, ts, at, turns, rep = hit
                row = next((at[x] for x in _path_keys(mics[k]) if x in at), None) if mics[k] else None
                if row is None:
                    continue
                u = int(_row_uids(ts)[row])
                if bool(astig_same(U[k], V[k], A[k], ts.column("defocus_u")[row], ts.column("defocus_v")[row],
                                   ts.column("defocus_angle")[row])):
                    nm = ts.series[int(ts.tilts["ts"][row])]["name"]
                    imp = rep.get("import_turns") or {}
                    if u in turns:
                        t = turns[u][0]
                    elif u in imp:
                        t = imp[u][0]
                    elif u in (rep.get("refit_uids") or {}) or nm in (rep.get("unknown") or ()):
                        neither.setdefault(k, j.name)            # (this job cannot tell: the next one may)
                        continue
                    else:
                        t = 0.0
                    out[k] = t
                    jobs[j.name] = jobs.get(j.name, 0) + 1
                    break
                seen[k] = True
                if u in turns:                       # (a strip fit there, but this star's angle is another one)
                    differ.setdefault(k, j.name)
        fol = np.isfinite(out)
        seen &= ~fol
        per = {}
        for k, name in differ.items():
            if not fol[k]:
                per[name] = per.get(name, 0) + 1
        for name, m in per.items():
            warns.append(f"{ser['name']}: {m} tilts have tilt images of {name}, which fitted them on a CTF strip "
                         "before the astigmatism-angle correction, but another astigmatism than it stored (a "
                         "later fit, here or by another program): read in the image frame; if an older Celeris "
                         "job refitted them from the strip-frame angles, they are in neither frame")
        per = {}
        for k, name in neither.items():
            if not fol[k]:
                seen[k] = True
                per[name] = per.get(name, 0) + 1
        for name, m in per.items():
            warns.append(f"{ser['name']}: the astigmatism of {m} tilts in {name} is in neither frame or its frame "
                         "could not be followed (an old Tilt CTF refinement refitted it, or a tilt set cannot be "
                         "read): read as stored")
        return out, seen, jobs, list(dict.fromkeys(warns))


def _star_side_a(ser: dict) -> float | None:
    """The shorter side (Å) of an imported series' tilt images, from the first one's header (its own pixel size,
    else the star's tilt-series pixel size)."""
    apix = float(ser.get("mic_apix") or ser.get("apix") or 0)
    for p in (ser.get("files") or {}).get("micrograph") or []:
        if p and os.path.isfile(p):
            try:
                import mrcfile
                with mrcfile.open(p, header_only=True, permissive=True) as m:
                    a = float(m.voxel_size.x) or apix
                    return float(min(int(m.header.ny), int(m.header.nx))) * a if a else None
            except Exception:                        # noqa: BLE001 - any unreadable header: no size (a warning)
                return None
    return None


def star_angle_frames(project, star: str, parts: list, mode: str = "auto") -> dict:
    """Imported series of a RELION star (read_relion_tilt_series' parts, changed in place) with every astigmatism
    angle in the image frame, and each series recorded ctf_angle_model 2 with how (ctf_angle_import). mode image:
    every angle as written (RELION's and other programs' frame). mode legacy (TomoImport jobs made before
    ctf_angle_frame, migrated): as written and nothing recorded, so the readers still see an old import
    (_is_old_star_import) and warn. Otherwise a series whose star carries Celeris' mark (ANGLE_MARK) image or strip
    follows it: image as it is, strip turned by the mark's per-row turns (a row whose turn is "nan" - its frame was
    not known when written - as written, with a warning). Series without such a mark (none, or "unknown": the writer
    could not tell, so the tilts are followed now): auto = the tilts followed to a Celeris job (_CelerisSources: by
    micrograph path and the same astigmatism) take that job's frame - strip-fitted tilts of a TomoMotionCtf before
    CTF_ANGLE_MODEL 2 turned by the axis they were fitted along, tilts of an old star import by its known turns -,
    the others as written; strip = as auto, and the tilts not followed are taken as strip fits of such a job: those
    that strip_fitted (their tilt, the image's shorter side, strip_spread_a of the job followed, else 1200 Å) chooses
    turned by the star's tilt axis (rlnTomoNominalTiltAxisAngle), as tilt_ctf cut them - except tilts whose tilt
    image a Celeris job holds with another astigmatism (a later fit: the evidence is against a strip fit), which stay
    as written with a warning. project None: every Celeris project is read from its files (ProjectFiles). Returns
    {mode, turned, series: {name: {how, turned}}, jobs: {name: tilts followed}, turns: {tilt_uid: turn}, warnings}."""
    if mode not in ANGLE_FRAMES + ("legacy",):
        raise ValueError(f"ctf_angle_frame must be one of {', '.join(ANGLE_FRAMES)}, not {mode!r}")
    rep = dict(mode=mode, turned=0, series={}, jobs={}, turns={}, warnings=[])
    finder = _CelerisSources(project)
    for ser, cols in parts:
        mark = ser.pop("_angle_mark", None)
        if not ser.get("ctf") or "defocus_angle" not in cols:
            ser.pop("_star_file", None)
            continue
        if mode == "legacy":
            ser.pop("_star_file", None)
            rep["series"][ser["name"]] = dict(how="as written (legacy: read as before ctf_angle_frame)", turned=0)
            continue
        if mark is not None and mark.get("frame") not in ("image", "strip"):
            mark = None                                  # (unknown when written: follow the tilts now)
        n = len(cols["defocus_angle"])
        ang = np.asarray(cols["defocus_angle"], np.float64).copy()
        turn = np.zeros(n)
        if mode == "image":
            how = "as written"
        elif mark is not None:
            how = f"marked {mark['frame']}"
            if mark["frame"] == "strip":
                if mark.get("turns") is None or len(mark["turns"]) != n:
                    how += ": its turns could not be read, as written"
                    rep["warnings"].append(f"{ser['name']}: its star marks strip-frame astigmatism angles but the "
                                           "turns could not be read: read as written")
                else:
                    turn = np.asarray(mark["turns"], np.float64)
                    bad = ~np.isfinite(turn)
                    if bad.any():
                        turn = np.where(bad, 0.0, turn)
                        how += f"; {int(bad.sum())} tilts of unknown frame as written"
                        rep["warnings"].append(f"{ser['name']}: its star says the frame of the astigmatism angles of "
                                               f"{int(bad.sum())} tilts could not be followed when it was written "
                                               "(an old refit, or a lineage that could not be read): read as written")
        else:
            t, seen, jobs, warns = finder.turns(star, ser, cols)
            rep["warnings"] += warns
            fol = np.isfinite(t)
            turn[fol] = t[fol]
            for k, v in jobs.items():
                rep["jobs"][k] = rep["jobs"].get(k, 0) + v
            how = ("followed to " + ", ".join(sorted(jobs))) if jobs else "as written"
            free = ~fol & ~seen
            if mode == "strip" and seen.any():
                how += f"; {int(seen.sum())} tilts held by a Celeris job with another astigmatism as written"
                rep["warnings"].append(f"{ser['name']}: {int(seen.sum())} tilts have tilt images a Celeris job holds "
                                       "with another astigmatism (a later fit): not taken as strip fits, read as "
                                       "written")
            if mode == "strip" and free.any():
                spread = 1200.0                          # (TomoMotionCtfSettings' default)
                for hit in finder._sets.values():
                    if hit is not None and hit[1].type == "TomoMotionCtf":
                        spread = float(hit[1].params.get("strip_spread_a", spread))
                        break
                side = _star_side_a(ser)
                if side is None:
                    rep["warnings"].append(f"{ser['name']}: strip asked, but its tilt images cannot be read for "
                                           "their size: the tilts not followed to a Celeris job read as written")
                else:
                    r = np.flatnonzero(free)
                    sf = np.atleast_1d(strip_fitted(np.asarray(cols["tilt_deg"], np.float64)[r], side, spread))
                    turn[r[sf]] = np.asarray(cols["axis_deg"], np.float64)[r[sf]]
                    how += f"; {int(free.sum())} tilts by the strip rule ({int(sf.sum())} turned)"
        k = (turn != 0) & np.isfinite(ang)
        ang[k] = (ang[k] + turn[k]) % 180.0
        cols["defocus_angle"] = ang
        for u, t in zip(np.asarray(cols["tilt_uid"])[k].tolist(), turn[k].tolist()):
            rep["turns"][int(u)] = float(t)
        ser["ctf_angle_model"] = CTF_ANGLE_MODEL
        ser["ctf_angle_import"] = dict(mode=mode, how=how, turned=int(k.sum()))
        ser.pop("_star_file", None)
        rep["series"][ser["name"]] = dict(how=how, turned=int(k.sum()))
        rep["turned"] += int(k.sum())
    rep["warnings"] = list(dict.fromkeys(rep["warnings"]))
    return rep


def angle_import_note(rep: dict | None) -> str:
    """One sentence on what star_angle_frames did, or ""."""
    if not rep or not rep.get("series"):
        return ""
    n = len(rep["series"])
    if rep["mode"] == "legacy":
        return (f"astigmatism angles of {n} tilt series read as written and not recorded as image frame "
                "(ctf_angle_frame legacy: as this job read them before the setting; readers warn where they are "
                "strip fits of an older Celeris job)")
    if rep["turned"]:
        via = ", ".join(f"{v} of {k}" for k, v in sorted(rep["jobs"].items()))
        return (f"astigmatism angles of {rep['turned']} tilts in {sum(1 for v in rep['series'].values() if v['turned'])}"
                f" of {n} tilt series turned into the image frame (ctf_angle_frame {rep['mode']}; strip fits of an "
                "older Celeris job stored in the CTF strip's frame" + (f"; tilts followed: {via}" if via else "") + ")")
    return f"astigmatism angles of {n} tilt series read in the image frame as written (ctf_angle_frame {rep['mode']})"


_OLD_IMPORTS: dict = {}                            # (import job path, star, mtimes) -> {tilt_uid: turn}


def _in_a_project(project, j, ts: "TiltSeriesSet", star: str) -> bool:
    """Whether an old star import could hold Celeris strip fits at all: its star, or the first tilt image of one of
    its series, lies in a Celeris project folder (the only places _CelerisSources follows a tilt to). A star of
    RELION or another program with its images outside any project: False, without reading the star again."""
    memo: dict = {}
    if _project_root(star, memo) is not None:
        return True
    for i in range(len(ts.series)):
        try:
            mics = [f for f in ts.tilt_files(project, i, "micrograph") if f]
        except Exception:                            # noqa: BLE001 - no images named: nothing to follow
            mics = []
        if mics and _project_root(mics[0], memo) is not None:
            return True
    return False


def old_star_import_turns(project, job, ts: "TiltSeriesSet") -> dict | None:
    """{tilt_uid: turn} of the tilts of a TomoImport of a RELION star made before ctf_angle_frame (its params lack
    it, or say legacy: _is_old_star_import) that ctf_angle_frame auto would turn now (star_angle_frames on its star,
    the tilts whose astigmatism the job still holds as read): their angles are in the CTF strip's frame of an older
    Celeris job. {} when neither the star nor the job's tilt images lie in a Celeris project (_in_a_project: the
    star is not read again) or nothing would turn; None when it cannot be known (the star is gone, or a file cannot
    be read now: not memoised). Memoised by the star's and the job's tilt set's modification times; a lookup reached
    again while it runs (a star whose tilts lead back to this import) gives {}."""
    j = project.job(job)
    star = str(j.params.get("star") or "")
    if not star or not _is_old_star_import(j):
        return {}
    from .moviejobs import _wsl
    star = _wsl(star)
    try:
        key = (j.path, star, os.path.getmtime(star), os.path.getmtime(os.path.join(j.path, "tilt_series.json")))
    except OSError:                                  # (the star is gone: unknown, unless it never could be a strip fit)
        return None if _in_a_project(project, j, ts, star) else {}
    if key in _OLD_IMPORTS:
        return _OLD_IMPORTS[key]
    if not _in_a_project(project, j, ts, star):
        out = {}
    else:
        _OLD_IMPORTS[key] = {}                       # (in progress: a lookup that comes back here finds nothing)
        out = None
        try:
            parts = read_relion_tilt_series(star, tuple(str(x) for x in j.params.get("names") or ()))
            before = {}
            for _, cols in parts:
                if "defocus_angle" in cols:
                    for u, a, b, c in zip(np.asarray(cols["tilt_uid"]).tolist(), cols["defocus_u"],
                                          cols["defocus_v"], cols["defocus_angle"]):
                        before[int(u)] = (a, b, c)
            rep = star_angle_frames(project, star, parts, "auto")
            uid = _row_uids(ts)
            have = {int(u): k for k, u in enumerate(uid.tolist())}
            out = {}
            for u, t in rep["turns"].items():
                k = have.get(u)
                if k is None or u not in before:
                    continue
                if bool(astig_same(*before[u], ts.column("defocus_u")[k], ts.column("defocus_v")[k],
                                   ts.column("defocus_angle")[k])):
                    out[u] = t
        except Exception:                            # noqa: BLE001 - a warning's evidence only
            out = None
        finally:
            _OLD_IMPORTS.pop(key, None)
        if out is None:                              # (failed: asked again next time)
            return None
    if len(_OLD_IMPORTS) > 64:
        _OLD_IMPORTS.pop(next(iter(_OLD_IMPORTS)))
    _OLD_IMPORTS[key] = out
    return out
