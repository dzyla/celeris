# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoExportDynamo ("Export to Dynamo"): the picks and poses of a tomography job as a Dynamo particle table (.tbl), a
tomogram list (.doc) and, on request, a Dynamo data folder (particle_NNNNNN.em + crop.tbl) and the average.

Input: a TomoPick, TomoRefine3D, TomoImportDynamo or SubtomoRefine job (subvol_job.PICK_TYPES). Outputs in the job's
dynamo/ folder: particles.tbl, tomograms.doc (index -> the tomogram file), average.em and mask.em when the input holds
a map (map.mrc, mask.mrc), and with `particles` data/particle_<tag>.em and crop.tbl.

Rows. One row per pick (a SubtomoRefine's picks not averaged - separation - stay, with column 3 `averaged` 0; other
inputs: their kept picks), by tag. Positions are written at the table pixel size a_out (`apix`; 0: each tomogram's):
with v the particle centre in 0-based voxels of the tomogram file (x + dx - 0.5 = v, dynamo_io's convention) and
r = a_out / a_tomogram an integer, the cube dtcrop and `particles` cut is about the voxel c nearest to v and
x = (c + 0.5) / r, dx = (v - c) / r (a table at the binned pixel size whose cubes are the Fourier-binned ones); any
other r: p = (v + 0.5) / r, x = floor(p) + 0.5, dx = p - x. Angles: Dynamo's (tdrot, tilt, narot) of the pose M = Ms Mp
(dynamo_io.dynamo_angles); the tomogram index is the Dynamo index of an imported table's tomograms, a series' index + 1
otherwise.

Carried through an import (the table the picks came with: a TomoImportDynamo's own copy, or a SubtomoRefine's last
refined table, which kept the import's): joined on (tomogram, tag), every column of the original row - user columns past
41 included - and complex entries ('a+bi', whose imaginary parts the import's copy still holds) are written back
unchanged. Where a particle's position (to 1e-3 voxel) or pose (rotation matrix to 1e-5) is what the import gave, its
original x / dx (not with `particles`: the data folder's cubes are centred on voxel c, so dx must be v - c) or angles
are written back as they were (the angles recomputed from float32 matrices differ by ~1e-5
degree), so import -> export gives the table again, exactly, at the table's own pixel size; columns of a changed
quantity are recomputed, the others stay. What is not carried: rows the import left out (outside their tomogram, not in
the list, only_aligned) are not in the picks; for picks that did not come from an import (TomoPick, TomoRefine3D)
there is no original row, so the other columns are Dynamo's defaults (aligned, averaged 1; class 1; the wedge columns
of the tomogram's tilts: ftype 1 and the tilt range - a series' measured wedge is written as its tilt range).
The pixel size column 36 stays as the import's table had it when a_out is that pixel size (0 = not given), else a_out.

Data folder. `particles`: a box_px cube (0: the input's map in Å at a_out, rounded to an even number of voxels) is
cut about each particle's voxel c (subvolumes.crop_many, mean removed, no normalisation or inversion), Fourier-binned by
r; a particle whose cube leaves its tomogram is left out of the tables too (counted: skipped_edge). Needs a_out an
integer multiple of the tomogram's pixel size. dynamo_average('data', 'table', 'particles.tbl') then reproduces the
average at these poses.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np

from .jobspec import params_of, settings_of
from .project import logged

POS_TOL_VOX = 1e-3          # a position within this of the imported one is the imported one
POSE_TOL = 1e-5             # a rotation matrix within this of the imported one is the imported one


@dataclass
class DynamoExportSettings:
    particles: bool = False             # also write the data folder: data/particle_<tag>.em and crop.tbl
    apix: float = 0.0                   # the table's pixel size (Å); 0: each tomogram's. Positions are rescaled
    box_px: int = 0                     # the data folder's box (voxels at the table's pixel size); 0: the input's map
                                        # in Å at that pixel size (needs a map)


def export_job(project, picks, s: DynamoExportSettings, label: str = ""):
    from .subvol_job import PICK_TYPES
    from .tomojobs import ensure_types
    ensure_types()
    pj = project.job(picks)
    if pj.type not in PICK_TYPES:
        raise ValueError(f"picks: {pj.name} is a {pj.type} job; picks come from {', '.join(PICK_TYPES)} jobs")
    if s.apix < 0:
        raise ValueError("apix: 0 (each tomogram's pixel size) or the table's pixel size in Å")
    if int(s.box_px) < 0 or (int(s.box_px) and int(s.box_px) < 4):
        raise ValueError("box_px: 0 (the input's map) or at least 4 voxels")
    return project.new_job("TomoExportDynamo", dict(params_of(s), picks=pj.id), [pj], label or f"of{pj.id:03d}")


def _base_table(project, pj, root) -> str | None:
    """The Dynamo table the picks' rows came with: an import's copy, or the last table of a SubtomoRefine."""
    from .dynamo_import import TOMOGRAM_PICK_JOBS
    if root.type not in TOMOGRAM_PICK_JOBS and pj.type != "SubtomoRefine":
        return None
    if pj.type == "SubtomoRefine":
        d = os.path.join(pj.path, "dynamo")
        tb = sorted(f for f in os.listdir(d) if f.startswith("refined_table_ref_001_ite_")) if os.path.isdir(d) else []
        return os.path.join(d, tb[-1]) if tb else None
    d = os.path.join(pj.path, "dynamo")
    name = os.path.basename(str(pj.params.get("table") or ""))
    if name and os.path.isfile(os.path.join(d, name)):
        return os.path.join(d, name)
    return next((os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".tbl")), None) \
        if os.path.isdir(d) else None


def _positions(v: np.ndarray, a_f: float, a_out: float):
    """(x, dx, c or None, r) of centres v (n, 3: 0-based voxels of a tomogram at a_f Å) in a table at a_out Å."""
    from .dynamo_io import nearest_voxel
    r = a_out / a_f
    b = int(round(r))
    if b >= 1 and abs(r - b) < 1e-4 * max(r, 1.0):
        c = nearest_voxel(v)
        return (c + 0.5) / b, (v - c) / b, c, b
    p = (v + 0.5) / r
    x = nearest_voxel(p - 0.5) + 0.5
    return x, p - x, None, r


def _even(n: float) -> int:
    return max(4, 2 * int(round(n / 2.0)))


@logged
def run_export(project, job, log=print) -> dict:
    from . import dynamo_io as dio
    from . import progress
    from .maputil import read_mrc
    from .subvol_job import _groups, _poses, open_tomogram, picks_root
    t0 = time.time()
    job = project.job(job)
    s = settings_of(job, DynamoExportSettings)
    tag = f"[{job.name}]"
    pj = project.job(int(job.params["picks"]))
    root = picks_root(project, pj)
    warns: list[str] = []

    def warn(m):
        warns.append(m)
        log(f"{tag} warning: {m}")

    groups, missing, _ = _groups(project, pj, warn, keep_only=pj.type != "SubtomoRefine")
    if not groups:
        raise ValueError(f"{pj.name} has no picks in a tomogram that was found")
    from .dynamo_import import TOMOGRAM_PICK_JOBS
    imported = root.type in TOMOGRAM_PICK_JOBS
    per_base = {int(x["tomo"]): float(x.get("table_apix") or 0)
                for x in (project.summary_of(root).get("per_tomogram") or [])} if imported else {}
    bpath = _base_table(project, pj, root)
    base, bimag, bkey = None, None, {}
    # column 20 of the picks' own table: Dynamo's index for an import; for other picks the series' index + 1 when a
    # SubtomoRefine wrote its tomogram list with the table, the bare index in tables written before that
    from .sta3d_job import DynamoTables
    k_base = 0 if imported or not bpath else DynamoTables.index_base(os.path.dirname(bpath))
    if bpath:
        base = dio.read_tbl(bpath)
        bimag = dio.read_tbl_imag(bpath)
        bkey = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(base["tomo"].to_numpy(), base["tag"].to_numpy()))}
        log(f"{tag} the picks' own table {os.path.basename(bpath)} ({len(base):,} rows"
            f"{', complex entries' if bimag is not None else ''}) carries the other columns")
    out_dir = os.path.join(job.path, "dynamo")
    os.makedirs(out_dir, exist_ok=True)

    # ---- every pick: tomogram, tag, wedge, pose, centre (voxels of its file)
    rec = []
    for g in groups:
        c = g["cols"]
        n = len(c["x_a"])
        a_f = float(g["apix"][2])
        a_out = float(s.apix) if s.apix > 0 else a_f
        M = _poses(c)
        t_in = np.asarray(c["tag"], np.int64) if "tag" in c else np.zeros(n, np.int64)
        keep = np.asarray(c["keep"], bool) if "keep" in c else np.ones(n, bool)
        sub = np.asarray(c["subset"], np.int64) if "subset" in c else np.zeros(n, np.int64)
        wd = [g["wedge_defs"][k] for k in g["wedges"]]
        rec.append(dict(g=g, n=n, ref=(np.asarray(c["cls"], np.int64) + 1) if "cls" in c else None, a_f=a_f, a_out=a_out, M=M, tag=t_in, keep=keep, subset=sub,
                        cc=np.asarray(c["cc"] if "cc" in c else c["score"], np.float64),
                        cls=np.asarray(c["dyn_class"], np.int64) if "dyn_class" in c else np.full(n, -1),
                        wedge=np.array([(w["ftype"] if w.get("normals") is None else 1, w["ymin"], w["ymax"],
                                         w["xmin"], w["xmax"]) for w in wd], np.float64).reshape(-1, 5),
                        v=np.asarray(g["centres"], np.float64)))
    # Dynamo's ref column (34) from the picks' classes only after a multireference run (nref > 1): otherwise the
    # column as imported (a single-reference refinement assigns no class)
    multiref = pj.type == "SubtomoRefine" and int(pj.params.get("nref") or 1) > 1
    if not multiref:
        for r in rec:
            r["ref"] = None
    tags = np.concatenate([r["tag"] for r in rec])
    renumber = bool((tags <= 0).any() or len(np.unique(tags)) != len(tags))
    if renumber:
        k0 = 0
        for r in rec:
            r["tag_out"] = np.arange(k0 + 1, k0 + r["n"] + 1)
            k0 += r["n"]
        if bpath:
            warn("the picks' tags are missing or not unique: the table's tags are renumbered 1, 2, ... and the "
                 "other columns of the picks' own table are not carried (the classes of a multireference run, "
                 "column 34, are written from the picks)")
        bkey = {}
    else:
        for r in rec:
            r["tag_out"] = r["tag"]

    # ---- the data folder's box
    amap = None
    mp = pj.find("map.mrc")
    if mp:
        amap = read_mrc(mp)
    box_out = int(s.box_px)
    if s.particles:
        r0 = rec[0]
        outs = sorted({round(r["a_out"], 4) for r in rec})
        if len(outs) > 1:               # apix 0 keeps each tomogram's: one box would mean cubes of different sizes
            raise ValueError(f"particles: the tomograms' pixel sizes differ ({', '.join(f'{a:g}' for a in outs)} Å) and "
                             f"apix 0 keeps each one's, but a data folder holds cubes of one box at one pixel size: set "
                             f"apix to one table pixel size (a whole multiple of every tomogram's)")
        if any(abs(r["a_out"] / r["a_f"] - round(r["a_out"] / r["a_f"])) > 1e-4 or round(r["a_out"] / r["a_f"]) < 1
               for r in rec):
            raise ValueError(f"particles: the table's pixel size {r0['a_out']:g} Å is not a whole multiple of the "
                             f"tomograms' ({r0['a_f']:g} Å); set apix 0 (or a multiple) for the data folder")
        if not box_out:
            if amap is None:
                raise ValueError("box_px: the input holds no map to take the box from; give box_px")
            box_out = _even(amap[0].shape[0] * float(amap[1]) / r0["a_out"])
            log(f"{tag} data folder box {box_out} voxels at {r0['a_out']:g} Å (the map's {amap[0].shape[0]} at "
                f"{float(amap[1]):g} Å)")

    # ---- rows
    ncol = max(41, base.shape[1] if base is not None else 0)
    names = dio._names(ncol)
    ix = {n_: i for i, n_ in enumerate(names)}
    rows, imag, order_key = [], [], []
    carried = same_pos = same_pose = 0
    cut_info = []                                   # per row: (group index, local index, c voxel or None, ratio)
    for gi, r in enumerate(rec):
        n, a_f, a_out = r["n"], r["a_f"], r["a_out"]
        v = r["v"]
        x, dx, cvox, rr = _positions(v, a_f, a_out)
        td, tl, na = dio.dynamo_angles(r["M"])
        k_in = int(r["g"]["key"])
        k_out = k_in if imported else k_in + 1
        for i in range(n):
            b = bkey.get((k_in + k_base, int(r["tag"][i]))) if not renumber else None
            row = np.zeros(ncol)
            im = np.zeros(ncol)
            if b is not None:
                row[:base.shape[1]] = base.iloc[b].to_numpy(np.float64)
                if bimag is not None:
                    im[:bimag.shape[1]] = bimag[b]
                carried += 1
            else:
                row[0:3] = (0, 1, 1)
                row[12] = r["wedge"][i, 0]
                row[13:17] = r["wedge"][i, 1:5]
                row[21] = r["cls"][i] if r["cls"][i] >= 0 else 1
                row[22] = r["subset"][i] if r["subset"][i] > 0 else 0
            row[0] = r["tag_out"][i]
            if r["ref"] is not None:                 # a multireference run's class: Dynamo's ref column, whatever the join
                row[ix["ref"]] = r["ref"][i]
            row[ix["tomo"]] = k_out
            if not r["keep"][i]:
                row[ix["averaged"]] = 0
            elif b is None:
                row[ix["averaged"]] = 1
            if b is not None:                       # a position / pose that is the import's stays as it was
                a_b = per_base.get(k_in) or (float(base["apix"].iloc[b]) if "apix" in base and base["apix"].iloc[b] > 0
                                             else 0.0) or a_f
                if abs(a_b - a_f) <= 1e-4 * a_f:    # the tomogram's own pixel (the import's "not rescaled"): an
                    a_b = a_f                       # an import by an older version kept it at 4 decimals, off by up to 4e-5
                vb = (row[ix["x"]:ix["x"] + 3] + row[ix["dx"]:ix["dx"] + 3]) * (a_b / a_f) - 0.5
                pos_same = bool(np.abs(vb - v[i]).max() < POS_TOL_VOX)
                Mb = dio.dynamo_matrix(row[ix["tdrot"]], row[ix["tilt"]], row[ix["narot"]])[0]
                pose_same = bool(np.abs(Mb - r["M"][i]).max() < POSE_TOL)
                same_pos += pos_same
                same_pose += pose_same
                keep_apix = abs(a_b - a_out) < 1e-4 * a_out
                if not (pos_same and keep_apix) or s.particles:      # (a data folder's cubes are centred on c)
                    row[ix["x"]:ix["x"] + 3], row[ix["dx"]:ix["dx"] + 3] = x[i], dx[i]
                    for col in ("x", "y", "z", "dx", "dy", "dz"):
                        im[ix[col]] = 0
                    row[ix["apix"]] = a_out
                if not pose_same:
                    row[ix["tdrot"]], row[ix["tilt"]], row[ix["narot"]] = td[i], tl[i], na[i]
                    for col in ("tdrot", "tilt", "narot"):
                        im[ix[col]] = 0
                if abs(row[ix["cc"]] - r["cc"][i]) > 1e-5 * max(1.0, abs(r["cc"][i])):
                    row[ix["cc"]] = r["cc"][i]
                    im[ix["cc"]] = 0
            else:
                row[ix["x"]:ix["x"] + 3], row[ix["dx"]:ix["dx"] + 3] = x[i], dx[i]
                row[ix["tdrot"]], row[ix["tilt"]], row[ix["narot"]] = td[i], tl[i], na[i]
                row[ix["cc"]] = r["cc"][i]
                row[ix["apix"]] = a_out
            rows.append(row)
            imag.append(im)
            order_key.append(row[0])
            cut_info.append((gi, i, None if cvox is None else cvox[i], rr))
    rows, imag = np.array(rows), np.array(imag)
    n_all = len(rows)

    # ---- the data folder
    skipped_edge = 0
    if s.particles:
        from .subvolumes import crop_kept, crop_many
        data_dir = os.path.join(out_dir, "data")
        os.makedirs(data_dir, exist_ok=True)
        done = np.zeros(n_all, bool)
        by_group: dict[int, list[int]] = {}
        for j, (gi, i, c, rr) in enumerate(cut_info):
            by_group.setdefault(gi, []).append(j)
        steps = progress.Steps(len(by_group), "tomograms", log=log, tag=tag, last=True, what="tomogram")
        for gn, (gi, js) in enumerate(by_group.items(), 1):
            g = rec[gi]["g"]
            vol, h = open_tomogram(g["path"])
            try:
                cen = np.array([cut_info[j][2] for j in js], np.float64)
                b = int(cut_info[js[0]][3])
                for q0 in range(0, len(js), 128):
                    sel = np.arange(q0, min(len(js), q0 + 128))
                    cubes, kept = crop_many(vol, cen[sel], box_out, bin=b)
                    for cube, kk in zip(cubes, kept):
                        j = js[int(sel[kk])]
                        dio.write_em(os.path.join(data_dir, f"particle_{int(rows[j, 0]):06d}.em"),
                                     cube.astype(np.float32))
                        done[j] = True
            finally:
                if h is not None:
                    h.close()
            steps(gn)
        skipped_edge = int((~done).sum())
        if skipped_edge:
            warn(f"{skipped_edge:,} particles whose {box_out}-voxel cube leaves their tomogram are left out of the "
                 "tables and the data folder")
        rows, imag = rows[done], imag[done]
    o = np.argsort(rows[:, 0], kind="stable")
    rows, imag = rows[o], imag[o]
    import pandas as pd
    df = pd.DataFrame(rows, columns=names)
    im = imag if np.any(imag != 0) else None
    dio.write_tbl(df, os.path.join(out_dir, "particles.tbl"), imag=im)
    if s.particles:
        dio.write_tbl(df, os.path.join(out_dir, "crop.tbl"), imag=im)

    # ---- the tomogram list, the average and its mask
    doc = {}
    for r in rec:
        k_in = int(r["g"]["key"])
        doc[k_in if imported else k_in + 1] = os.path.abspath(r["g"]["path"])
    dio.write_doc(os.path.join(out_dir, "tomograms.doc"), doc)
    files = ["particles.tbl", "tomograms.doc"] + (["crop.tbl"] if s.particles else [])
    if amap is not None:
        dio.write_em(os.path.join(out_dir, "average.em"), amap[0])
        files.append("average.em")
        mk = pj.find("mask.mrc")
        if mk:
            dio.write_em(os.path.join(out_dir, "mask.em"), read_mrc(mk)[0])
            files.append("mask.em")
    if im is not None:
        log(f"{tag} complex entries of the imported table written back")
    n = int(len(rows))
    summ = dict(project.summary_of(job))
    summ.update(picks=n, tomograms=len(doc), carried=int(carried), position_unchanged=int(same_pos),
                pose_unchanged=int(same_pose), skipped_edge=skipped_edge, missing_tomogram=int(missing),
                apix=sorted({round(r["a_out"], 4) for r in rec}), files=files, folder=project.rel(out_dir),
                box=box_out if s.particles else 0, seconds=round(time.time() - t0, 1))
    if renumber:
        summ["renumbered"] = True
    if warns:
        summ["warnings"] = list(dict.fromkeys(list(summ.get("warnings") or []) + warns))
    log(f"{tag} {n:,} particles in {len(doc)} tomograms -> {out_dir} ({carried:,} rows carried from the table, "
        f"{same_pos:,} positions and {same_pose:,} poses as imported)")
    project.set_status(job, "finished", summ)
    return summ


def key(s: dict) -> str:
    def n(v):
        try:
            return f"{int(v):,}"
        except (TypeError, ValueError):
            return ""
    return f"{n(s.get('picks'))} particles · {n(s.get('tomograms'))} tomograms"


def spec():
    """The TomoExportDynamo entry of tomojobs.tomo_registry()."""
    from .jobspec import Input, JobSpec
    from .subvol_job import PICK_TYPES
    return JobSpec("TomoExportDynamo", "the picks and poses of a tomography job as a Dynamo particle table "
                   "(particles.tbl), tomogram list (tomograms.doc) and, on request, a data folder of subtomograms "
                   "and the average; the columns of an imported table are written back",
                   DynamoExportSettings,
                   (Input("picks", PICK_TYPES, doc="the picks and poses: a Pick in tomograms, Pick by hand in tomograms, "
                                                   "Subtomogram refinement, Import from Dynamo, CryoET Data Portal "
                                                   "download or subtomogram averaging job"),),
                   export_job, run_export, key=key, holds=())
