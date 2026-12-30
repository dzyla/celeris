# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoExportWarp ("Export to Warp / M"): the picks and poses of a tomography job, with the tilt series they were picked
in, as a Warp / WarpTools project that M refines from.

Input: picks of tilt series (TomoPick, TomoHandPick, TomoRefine3D, TomoReconstructParticle: tomo_pick.load_picks), the
aligned tilt series found up its lineage. Outputs in the job's warp/ folder, WarpTools' layout:

    tomostar/<ts>.tomostar           wrpMovieName (../warp_frameseries/<tilt>.mrc), wrpAngleTilt, wrpAxisAngle,
                                     wrpAxisOffsetX / Y (Å), wrpDose (pre-exposure, e/Å^2), every tilt in row order
    warp_tiltseries/<ts>.xml         Warp's tilt-series metadata (tomo_external.write_warp): Angles, Dose, UseTilt
                                     (enabled and aligned), AxisAngle, AxisOffsetX / Y, MoviePath, LevelAngleX, the
                                     per-tilt defocus as GridCTF / GridCTFDefocusDelta / GridCTFDefocusAngle, CTF optics,
                                     ImageDimensionsAngstrom, VolumeDimensionsAngstrom; DataDirectory = tomostar/
    warp_frameseries/average/<tilt>.mrc (+ odd/, even/)   links to the tilt images (Warp reads a tilt's image as the
                                     average of its frame series), and warp_frameseries/<tilt>.mrc
    warp_tiltseries.settings         the WarpTools processing settings MTools create_source reads (the two folders
                                     as absolute paths - M takes relative ones from its working folder -, pixel
                                     size, voltage, Cs, amplitude contrast, the tomogram size in pixels)
    species/half1.mrc, half2.mrc, mask.mrc   the input refinement's half maps and mask mirrored in z (Warp's frame:
                                     the poses below are for the mirrored reference), for MTools create_species
    particles.star                   rlnMicrographName = <ts>.tomostar, rlnCoordinateX / Y / Z (pixels at
                                     rlnImagePixelSize from the volume's corner, Warp's frame), rlnAngleRot / Tilt / Psi
                                     (the pose M = Ms Mp in Warp's frame), rlnRandomSubset (1 / 2), rlnOriginX/Y/ZAngst 0

Frames (tomo_external.py docstring): Warp's tomogram frame is Celeris's mirrored in z, X_w = F X, R_w = F M F, with
Warp's angle = y_tilt and LevelAngleX = -x_tilt; Warp's origin is the volume's centre, so as in the RELION 5 export the
tomogram's z offset z0 goes into the shifts (shift + [A (0, 0, z0)]_xy) and the positions (z - z0). Warp coordinate =
X_w + volume / 2 (Å). Per-tilt image warps (TomoPolish) and particle motion are not exported: Warp keeps its own grids.

Then, in a Warp / M installation (the layout above is WarpTools'):
    MTools create_population --directory m --name pop
    MTools create_source --name src --population m/pop.population --processing_settings warp/warp_tiltseries.settings
    MTools create_species --population m/pop.population --name sp --diameter D --sym C1
        --half1 warp/species/half1.mrc --half2 warp/species/half2.mrc --mask warp/species/mask.mrc
        --particles_relion warp/particles.star
The folder holds absolute paths (DataDirectory, the settings' folders) and links to the tilt images: it is read where
it was written. The tomogram's hand: Warp's AreAnglesInverted is True for a defocus handedness of +1; each tilt's
defocus carries hand x A[2,2] x z0 (Warp's depth is from the volume's centre).
"""
from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass

import numpy as np

from .jobspec import params_of, settings_of
from .project import logged

from .pickjobs import PICK_JOB_TYPES

INPUT_TYPES = PICK_JOB_TYPES + ("TomoRefine3D", "TomoReconstructParticle")
MANIFEST = ".written.json"              # warp/'s files this job wrote: a rerun replaces only these
SETTINGS_XML = """<?xml version="1.0" encoding="utf-8"?>
<Settings>
	<Param Name="ProcessCTF" Value="False" />
	<Param Name="ProcessMovement" Value="False" />
	<Param Name="ProcessPicking" Value="False" />
	<Import>
		<Param Name="DataFolder" Value="{data}" />
		<Param Name="CorrectDefects" Value="False" />
		<Param Name="CorrectGain" Value="False" />
		<Param Name="GainPath" Value="" />
		<Param Name="DefectsPath" Value="" />
		<Param Name="DosePerAngstromFrame" Value="{dose}" />
		<Param Name="BinTimes" Value="0" />
		<Param Name="Extension" Value="*.tomostar" />
		<Param Name="DoRecursiveSearch" Value="False" />
		<Param Name="ProcessingFolder" Value="{proc}" />
		<Param Name="PixelSize" Value="{apix}" />
	</Import>
	<CTF>
		<Param Name="Voltage" Value="{kv}" />
		<Param Name="Cs" Value="{cs}" />
		<Param Name="Amplitude" Value="{ac}" />
	</CTF>
	<Tomo>
		<Param Name="DimensionsX" Value="{nx}" />
		<Param Name="DimensionsY" Value="{ny}" />
		<Param Name="DimensionsZ" Value="{nz}" />
	</Tomo>
</Settings>
"""


@dataclass
class WarpExportSettings:
    apix: float = 0.0                   # pixel size (Å) of the particle coordinates in particles.star; 0: the tilt
                                        # images'
    thickness_a: float = 0.0            # tomogram thickness (Å) Warp places the particles in; 0: each series'
                                        # reconstructed tomogram's, else 3000
    link_images: bool = True            # warp_frameseries/average/: links to the tilt images (copies where links are
                                        # not possible); off: only the metadata (put Warp's own averages there)


def export_job(project, picks, s: WarpExportSettings, label: str = ""):
    from .tomojobs import ensure_types
    ensure_types()
    pj = project.job(picks)
    if pj.type not in INPUT_TYPES:
        raise ValueError(f"picks: {pj.name} is a {pj.type} job; picks of tilt series come from "
                         f"{', '.join(INPUT_TYPES)} jobs")
    if s.apix < 0 or s.thickness_a < 0:
        raise ValueError("apix and thickness_a: 0 (automatic) or a positive value in Å")
    return project.new_job("TomoExportWarp", dict(params_of(s), picks=pj.id), [pj], label or f"of{pj.id:03d}")


def tilt_set_of(project, pj):
    """The aligned tilt series the picks' positions refer to: the nearest job of the lineage holding them."""
    from .tomo_io import TiltSeriesSet
    for n in project.lineage(pj):
        j = project.job(n)
        if not os.path.exists(os.path.join(j.path, "tilt_series.json")):
            continue
        ts = TiltSeriesSet.load(project, j)
        if any(x.get("aligned") for x in ts.series):
            return ts
    raise ValueError(f"{pj.name}: no aligned tilt series up its lineage")


def _link(src: str, dst: str):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        os.symlink(src, dst)
    except OSError:                                   # (no links on this file system / Windows without rights)
        _whole(dst, lambda tmp: shutil.copyfile(src, tmp))


def _whole(path: str, write):
    """write(temporary path), then renamed onto path (project._atomic): Warp, or a reader of the folder while an export
    runs, sees every file whole - never one being written."""
    from .project import _atomic
    _atomic(path, write)


def _text(path: str, text: str):
    def write(tmp):
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
    _whole(path, write)


def _mrc(path: str, data, apix: float):
    import mrcfile

    def write(tmp):
        with mrcfile.new(tmp, overwrite=True) as m:
            m.set_data(data)
            m.voxel_size = float(apix)
    _whole(path, write)


def series_geometry(ser: dict, tab, apix: float, thickness_a: float):
    """Warp's per-tilt values of one series (rows of tab, its table): y_tilt / z_rot / x_tilt and shifts moved to the
    tomogram centre (z0), use flags, the volume (Å) and z0."""
    from .tomo_io import tilt_matrices
    t = ser.get("tomogram") or {}
    z0 = float(t.get("z_offset_a") or 0.0)
    n = len(tab)
    col = lambda c, d=0.0: np.nan_to_num(tab[c].to_numpy(np.float64), nan=d) if c in tab else np.full(n, d)
    ok = np.isfinite(tab["y_tilt"].to_numpy(np.float64)) if "y_tilt" in tab else np.zeros(n, bool)
    y, z, x = col("y_tilt"), col("z_rot", float(ser.get("axis_deg") or 0)), col("x_tilt")
    A = tilt_matrices(x, y, z)
    sx = col("x_shift_a") + A[:, 0, 2] * z0
    sy = col("y_shift_a") + A[:, 1, 2] * z0
    use = ok & tab["enabled"].to_numpy(bool)
    if t.get("size_px"):
        nx_, ny_, nz_ = (float(v) for v in t["size_px"])
        vol = (nx_ * apix, ny_ * apix, float(thickness_a) or nz_ * apix)
    else:
        vol = None
    return dict(y=y, z=z, x=x, sx=sx, sy=sy, use=use, vol=vol, z0=z0)


def centre_defocus(ser: dict, tab, g: dict) -> np.ndarray:
    """(T, 3) defocus U, V (Å) and astigmatism angle of a series' tilts at the volume's centre X = (0, 0, z0), Warp's
    reference of a tilt's defocus: the value TomoExtract and the RELION 5 export give that point - the column, plus
    tomo_io.ctf_origin_offset at the series' own shifts (a strip fit's defocus is the image centre's; the offset is
    to the tomogram origin X = 0, which projects to the shift as stored, not to g's shift moved to the centre: with
    that one the defocus was off by hand x z0 x sin^2 / cos of the tilt, 450 Å at 60 deg for z0 300 Å), plus
    hand x A[2, 2] x z0. Tilts without a value take the series' median."""
    from .tomo_io import ctf_origin_offset, tilt_matrices
    df = np.c_[tab["defocus_u"], tab["defocus_v"], tab["defocus_angle"]].astype(np.float64)
    df = np.where(np.isfinite(df), df, np.nanmedian(df, axis=0))
    A = tilt_matrices(g["x"], g["y"], g["z"])
    raw = np.c_[np.nan_to_num(tab["x_shift_a"].to_numpy(np.float64)), np.nan_to_num(tab["y_shift_a"].to_numpy(np.float64))]
    df[:, :2] += ctf_origin_offset(ser, A, raw)[:, None]
    if g["z0"]:
        df[:, :2] += (float(ser.get("hand", -1)) * A[:, 2, 2] * g["z0"])[:, None]
    return df


@logged
def run_export(project, job, log=print) -> dict:
    import pandas as pd

    from . import tomo_external as te
    from .star import write_star
    from .subvol_job import _poses
    from .tomo_pick import euler, load_picks
    t0 = time.time()
    job = project.job(job)
    s = settings_of(job, WarpExportSettings)
    tag = f"[{job.name}]"
    pj = project.job(int(job.params["picks"]))
    ts = tilt_set_of(project, pj)
    from .tomo_io import image_frame_angles, note_angles   # (strip angles of a TomoMotionCtf before CTF_ANGLE_MODEL 2)
    angles = image_frame_angles(project, ts, reader=job, log=lambda m: log(f"{tag} {m}"))
    picks = load_picks(project, pj, keep_only=True)
    out = os.path.join(job.path, "warp")
    _remove_written(out)                         # (files the user put in warp/ - Warp's own averages - stay)
    os.makedirs(out, exist_ok=True)
    before = _files(out)                         # what is left now is the user's: never recorded as ours
    warns, rows, per = [], [], []
    a_out = float(s.apix)
    a_img_all = []
    for k in sorted(picks):
        if k >= len(ts.series):
            continue
        ser = ts.series[k]
        if not ser.get("aligned"):
            warns.append(f"{ser['name']}: not aligned, left out")
            continue
        tab = ts.table(k)
        shape, apix = te.image_shape_of(project, ts, k)
        ny, nx = shape
        a_img_all.append(apix)
        g = series_geometry(ser, tab, apix, s.thickness_a)
        vol = g["vol"] or (nx * apix, ny * apix, float(s.thickness_a) or 3000.0)
        name = ser["name"]
        mics = ts.tilt_files(project, k, "micrograph")
        stems = [f"{name}_{int(z):03d}_{float(a):.1f}" for z, a in zip(tab["z_value"], tab["tilt_deg"])]
        movies = [f"../warp_frameseries/{st}.mrc" for st in stems]
        if s.link_images:
            for kind, sub in (("micrograph", "average"), ("even", os.path.join("average", "even")),
                              ("odd", os.path.join("average", "odd"))):
                files = ts.tilt_files(project, k, kind)
                for st, f in zip(stems, files):
                    if f and os.path.isfile(f):
                        _link(f, os.path.join(out, "warp_frameseries", sub, f"{st}.mrc"))
                        if kind == "micrograph":
                            _link(f, os.path.join(out, "warp_frameseries", f"{st}.mrc"))
            stack = ts.series_file(project, k, "stack")
            if stack and os.path.isfile(stack) and not any(f and os.path.isfile(f) for f in mics):
                _stack_slices(stack, tab["z_value"].to_numpy(int), stems, os.path.join(out, "warp_frameseries"),
                              apix)                       # (a stack import: its slices are the tilt images)
                mics = [os.path.join(out, "warp_frameseries", f"{st}.mrc") for st in stems]
            missing = sum(1 for f, u in zip(mics, g["use"]) if u and not (f and os.path.isfile(f)))
            if missing:
                warns.append(f"{name}: {missing} tilt images not found, not linked")
        df = None
        if ser.get("ctf") and "defocus_u" in tab:
            df = centre_defocus(ser, tab, g)
            nodf = ~np.isfinite(np.asarray(df, np.float64)).all(1) & np.asarray(g["use"], bool)
            if nodf.any():                           # (a RELION star's empty value, or a fit that measured no defocus)
                warns.append(f"{name}: {int(nodf.sum())} tilts used have no CTF values: their defocus is written "
                             "as not a number - leave them out (TomoAlign exclude) or give their defocus")
        xt = g["x"]
        if np.ptp(xt[g["use"]]) > 1e-3 if g["use"].any() else False:
            warns.append(f"{name}: the x tilt varies per tilt; Warp keeps one, the mean is written")
        xt = np.full(len(xt), float(np.mean(xt[g["use"]])) if g["use"].any() else 0.0)
        te.write_warp(out, name, g["y"], g["z"], np.c_[g["sx"], g["sy"]], movies, tab["pre_exposure"].to_numpy(),
                      x_tilt=xt, use=g["use"], image_a=(nx * apix, ny * apix), volume_a=vol, defocus=df, apix=apix,
                      kv=ser["kv"], cs_mm=ser["cs_mm"], amp_contrast=ser["amp_contrast"],
                      angles_inverted=int(ser.get("hand", -1)) == 1)       # (Warp's AreAnglesInverted: hand +1)
        xml = os.path.join(out, "warp_tiltseries", f"{name}.xml")
        _data_directory(xml, os.path.join(out, "tomostar"))
        c = picks[k]
        X = np.c_[c["x_a"], c["y_a"], np.asarray(c["z_a"], np.float64) - g["z0"]].astype(np.float64)
        M = _poses(c)
        Xw, Rw = te.warp_frame(X, M, vol)
        ang = euler(Rw)
        a_out = a_out or apix                    # (one pixel size for every row: create_species reads the first)
        sub = np.asarray(c["subset"], int) if "subset" in c else np.zeros(len(X), int)
        sub = np.where(sub > 0, sub, np.arange(len(X)) % 2 + 1)
        rows.append(pd.DataFrame(dict(rlnMicrographName=[f"{name}.tomostar"] * len(X),
                                      rlnCoordinateX=Xw[:, 0] / a_out, rlnCoordinateY=Xw[:, 1] / a_out,
                                      rlnCoordinateZ=Xw[:, 2] / a_out, rlnAngleRot=ang[:, 0], rlnAngleTilt=ang[:, 1],
                                      rlnAnglePsi=ang[:, 2], rlnOriginXAngst=0.0, rlnOriginYAngst=0.0,
                                      rlnOriginZAngst=0.0, rlnRandomSubset=sub, rlnImagePixelSize=a_out,
                                      rlnTomoName=[name] * len(X))))
        outside = int((~((Xw >= 0) & (Xw <= np.asarray(vol))).all(1)).sum())
        if outside:
            warns.append(f"{name}: {outside} particles lie outside the {vol[0]:.0f} x {vol[1]:.0f} x {vol[2]:.0f} Å "
                         "volume Warp is given: set a larger thickness_a")
        per.append(dict(name=name, particles=int(len(X)), tilts=int(g["use"].sum()), volume_a=[float(v) for v in vol]))
        log(f"{tag} {name}: {len(X):,} particles, {int(g['use'].sum())} tilts")
    if not rows:
        raise ValueError(f"{pj.name}: no picks in an aligned tilt series")
    star = os.path.join(out, "particles.star")
    write_star(star, {"particles": pd.concat(rows, ignore_index=True)})
    ser0 = ts.series[sorted(picks)[0]]
    apix0 = a_img_all[0]
    v0 = per[0]["volume_a"]
    from xml.sax.saxutils import escape
    _text(os.path.join(out, "warp_tiltseries.settings"),
          SETTINGS_XML.format(data=escape(os.path.join(out, "tomostar"), {'"': "&quot;"}),
                              proc=escape(os.path.join(out, "warp_tiltseries"), {'"': "&quot;"}),
                              dose=float(ser0.get("dose_per_tilt") or 0), apix=apix0, kv=ser0["kv"],
                              cs=ser0["cs_mm"], ac=ser0["amp_contrast"], nx=int(round(v0[0] / apix0)),
                              ny=int(round(v0[1] / apix0)), nz=int(round(v0[2] / apix0))))
    if len({round(a, 4) for a in a_img_all}) > 1:
        warns.append("the tilt series have different pixel sizes: Warp's settings and M's species take the first "
                     f"series' ({apix0:g} Å); export series of one pixel size together")
    maps = species_maps(project, pj, os.path.join(out, "species"))
    if not maps:
        warns.append("no half maps in the input: M's species needs half maps and a mask mirrored in z (Warp's frame)")
    _record_written(out, before)
    n = int(sum(p["particles"] for p in per))
    summ = dict(picks=n, tomograms=len(per), per_series=per, particles_star=star, folder=out, species_maps=maps,
                seconds=round(time.time() - t0, 1), warnings=warns)
    note_angles(summ, angles)
    project.set_status(job, "finished", summ)
    log(f"{tag} {n:,} particles of {len(per)} tilt series written for Warp / M ({summ['seconds']:.1f} s)")
    return summ


def _stack_slices(stack: str, z: np.ndarray, stems: list, folder: str, apix: float):
    """Tilt images of a stack import as Warp's averages: slice z_value of the stack -> average/<stem>.mrc (and the
    frame-series path beside it)."""
    import mrcfile
    with mrcfile.mmap(stack, permissive=True, mode="r") as m:
        for zi, st in zip(z, stems):
            for p in (os.path.join(folder, "average", f"{st}.mrc"), os.path.join(folder, f"{st}.mrc")):
                _mrc(p, np.asarray(m.data[int(zi)], np.float32), apix)


def mirror_z(v: np.ndarray) -> np.ndarray:
    """A map (z, y, x) mirrored in z about its centre voxel n // 2 (Warp's frame: m_w = F m)."""
    from .voltools import flip_hand
    return np.ascontiguousarray(flip_hand(np.ascontiguousarray(v), 0))   # (the roll only for an even box: an odd
                                                                         # one was moved a voxel off its centre)


def species_maps(project, pj, folder: str) -> dict:
    """The input's half maps and mask (a refinement's maps/), mirrored in z for M's create_species, as
    species/half1.mrc, half2.mrc, mask.mrc; {} when it holds none."""
    import glob

    from .maputil import read_mrc
    d = os.path.join(pj.path, "maps")
    found = {}
    for key, pat in (("half1", "*half1_unfil.mrc"), ("half2", "*half2_unfil.mrc"), ("mask", "*_mask.mrc")):
        c = sorted(glob.glob(os.path.join(d, pat)))
        if c:
            found[key] = c[0]
    if not {"half1", "half2"} <= set(found):
        return {}
    os.makedirs(folder, exist_ok=True)
    out = {}
    for key, src in found.items():
        v, a = read_mrc(src)
        p = os.path.join(folder, f"{key}.mrc")
        _mrc(p, np.ascontiguousarray(mirror_z(np.asarray(v, np.float32))), a)
        out[key] = p
    return out


def _remove_written(out: str):
    import json
    p = os.path.join(out, MANIFEST)
    if not os.path.isfile(p):
        return
    with open(p, encoding="utf-8") as f:
        for rel in json.load(f):
            q = os.path.join(out, rel)
            if os.path.lexists(q):
                os.remove(q)


def _files(out: str) -> dict:
    """warp/'s files (relative path -> lstat signature), the manifest left out."""
    found = {}
    for dp, _, fs in os.walk(out):
        for f in fs:
            q = os.path.join(dp, f)
            rel = os.path.relpath(q, out)
            if rel != MANIFEST:
                st = os.lstat(q)
                found[rel] = (st.st_ino, st.st_size, st.st_mtime_ns)
    return found


def _record_written(out: str, before: dict):
    """The manifest: the files this run made or replaced, not the ones the user put there (a walk of the whole
    folder recorded those too, and the next rerun deleted them)."""
    import json
    files = [rel for rel, sig in _files(out).items() if before.get(rel) != sig]
    _text(os.path.join(out, MANIFEST), json.dumps(sorted(files)))


def _data_directory(xml: str, folder: str):
    """The tilt series' DataDirectory (where its .tomostar and movie paths are read from): the absolute tomostar/."""
    import xml.etree.ElementTree as ET
    tree = ET.parse(xml)
    tree.getroot().set("DataDirectory", os.path.abspath(folder))
    _whole(xml, lambda tmp: tree.write(tmp, encoding="utf-8", xml_declaration=True))


def read_back(folder: str) -> dict:
    """{series: dict(X (n, 3) Å Celeris frame from the tomogram centre, M (n, 3, 3))} from an export's particles.star
    and XMLs (the inverse of run_export; tests and checks)."""
    from . import tomo_external as te
    from .star import read_star
    from .tomo_pick import matrices
    df = next(iter(read_star(os.path.join(folder, "particles.star")).values()))
    out = {}
    for name, d in df.groupby("rlnTomoName"):
        al = te.read_warp(os.path.join(folder, "warp_tiltseries", f"{name}.xml"))
        vol = np.asarray(al.tomogram_a, np.float64)
        a = d["rlnImagePixelSize"].to_numpy(np.float64)[:, None]
        Xw = d[["rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ"]].to_numpy(np.float64) * a - vol / 2
        Rw = matrices(d[["rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"]].to_numpy(np.float64))
        F = te.F_WARP
        out[name] = dict(X=Xw @ F, M=F @ Rw @ F, alignment=al)
    return out


def key(s: dict) -> str:
    def n(v):
        try:
            return f"{int(v):,}"
        except (TypeError, ValueError):
            return ""
    return f"{n(s.get('picks'))} particles · {n(s.get('tomograms'))} tilt series"


def spec():
    from .jobspec import Input, JobSpec
    return JobSpec("TomoExportWarp", "the picks and poses of tilt series as a Warp / WarpTools project for M: "
                   "tilt-series metadata (.xml, .tomostar), links to the tilt images, processing settings and a "
                   "particles.star in Warp's frame",
                   WarpExportSettings,
                   (Input("picks", INPUT_TYPES, doc="picks or refined particles of aligned tilt series (Pick in "
                                                    "tomograms, Pick by hand, Subtomogram refinement)"),),
                   export_job, run_export, key=key, holds=())
