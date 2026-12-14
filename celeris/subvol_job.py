# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoCropSubvolumes ("Crop subtomograms"): 3D subtomograms cut out of tomograms at picked positions, with each
particle's missing wedge - the data the subtomogram alignment and averaging (Castaño-Díez et al. 2012) work on.

Picks. A TomoImportDynamo job (Dynamo's table: its tomograms by tomograms.json, positions in each tomogram's frame or
a linked series' frame), or a TomoPick / TomoRefine3D job on a Celeris tilt series (positions in the series'
alignment frame; the tomogram of the picks' lineage, else the newest finished TomoReconstruct with that series name:
tomoview.tomograms). PICK_TYPES lists them; a SubtomoRefine job's refined picks are read as those of the picks
behind its subtomograms (`picks_root`: Dynamo's tomograms for an import, the tilt series' tomograms otherwise).

Positions. A pick at X Å (x, y, z) sits in the tomogram at the voxel Tomogram(shape, apix, z0).to_voxel(X) (centre
n // 2, z offset z0: tomo_pick.Tomogram). A Dynamo tomogram that is a TomoReconstruct job's tomogram is in its own frame
the same way (z0 its z offset; tomograms.json frame "own"); one linked to a series otherwise was put into the series'
frame corner to corner (dynamo_import.py): there the series' tomogram gives u and the Dynamo tomogram's voxel is
v = (u + 0.5) a_s / a - 0.5. The crop is integer: box * bin voxels whose voxel (box * bin) // 2 is the voxel nearest to
the centre (subvolumes.crop_many, dtcrop's rule), Fourier-cropped by bin to box. The residual

    shift0 = (v - dynamo_io.nearest_voxel(v)) x the tomogram's voxel size (Å; x, y, z)

(nearest_voxel = floor(v + 0.5) after a snap to 1/1024 voxel: a half rounds up, as in dtcrop, also when float32
positions put it a hair below).

is stored per particle: the particle's centre sits at the cube's voxel box // 2 plus shift0 / apix (apix = the
tomogram's voxel x bin). The alignment starts from it; the crop is never interpolated. A cube that would leave the
tomogram is skipped and counted (skipped_edge), never padded.

Wedges. A Dynamo pick's own ftype and tilt ranges (subvolumes.Wedge(ftype, ymin, ymax, xmin, xmax)); a Celeris
series' measured beam directions (Wedge(normals=dewedge.series_normals(...))). Each distinct wedge is stored once in
data/jNNN_wedges.json, each particle has its index (column `wedge`). Unsupported Dynamo wedge types (3 cone, 5 mask
files, 6 / 7) are refused when the job runs.

Values. Each cube is cut in float32: its mean removed; normalise: zero mean and unit sd in the box-edge shell
(subvolumes.edge_shell: the voxels within max(2, box // 16) of a face); invert: the sign turned; then stored float16.

Memory. One tomogram at a time, read through a memory map (MRC with MAPC / MAPR / MAPS honoured, Dynamo .em), only the
cubes' regions copied; cubes in batches sized from engine.gpu_free on the job's device, written straight into the
tomogram's .npy (a memory map): neither a tomogram nor a whole stack is held in memory.

Outputs: data/NNN/Subvolumes/<tomogram>.npy (float16, (n, box, box, box), z y x), the `subvolumes` table (uid, tomo,
slice, x_a / y_a / z_a, sub_rot / sub_tilt / sub_psi + rot / tilt / psi = Ms, Mp with M = Ms Mp, wedge, dx_a / dy_a /
dz_a = shift0, score, subset, tag, dyn_class; keyed by the tomogram key), a picks table of the cropped particles
(tomo_pick.PICK_COLUMNS), data/jNNN_wedges.json, data/jNNN_tomograms.json ({key: path, shape_zyx, apix, name,
z_offset_a, series, file, n}), the picks' tilt series (tilt_series.json) when they have one. `load(project, job)` ->
SubvolSet.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import pathmap
from .jobspec import params_of, settings_of
from .subvolumes import edge_shell  # noqa: F401  (the normalisation shell, for callers)
from .project import logged, on_job_gpu
from .pickjobs import PICK_JOB_TYPES

PICK_TYPES = PICK_JOB_TYPES + ("TomoRefine3D", "TomoImportDynamo", "DownloadCZPortal", "SubtomoRefine")
SUBDIR = "Subvolumes"
CUBE_BYTES = 40             # bytes per voxel of the cut cube a batch needs on the device (float32 copy, complex64
                            # spectrum and its crops, the normalised float64 copy): sizes the batch from gpu_free
MAX_BATCH = 256
HOST_BATCH_BYTES = 2e9      # a batch's float32 cubes on the host (crop_many's buffer) stay under this


@dataclass
class SubvolSettings:
    box_px: int = 64                    # subvolume box (voxels of the output, after binning)
    bin: int = 1                        # binning of the tomogram's voxels (Fourier crop of a box_px x bin cube)
    invert: bool = False                # turn the sign (dense matter dark in a tomogram -> bright)
    normalise: bool = True              # zero mean, unit sd in the box-edge shell (the voxels within
                                        # max(2, box // 16) of a face); off: the mean removed only
    gpus: str = "auto"                  # the GPU (nvidia-smi number) the queue runs it on; "auto": a free one


def crop_job(project, picks, s: SubvolSettings, label: str = ""):
    from .tomojobs import ensure_types
    ensure_types()
    if int(s.box_px) < 4:
        raise ValueError(f"box_px: {s.box_px} voxels; a subvolume box is at least 4")
    if int(s.bin) < 1:
        raise ValueError(f"bin: {s.bin}; 1 (no binning) or more")
    pj = project.job(picks)
    if pj.type not in PICK_TYPES:
        raise ValueError(f"picks: {pj.name} is a {pj.type} job; picks come from {', '.join(PICK_TYPES)} jobs")
    return project.new_job("TomoCropSubvolumes", dict(params_of(s), picks=pj.id), [pj],
                           label or f"b{int(s.box_px)}_bin{int(s.bin)}")


# ------------------------------------------------------------------------------------------------ tomograms
def open_tomogram(path: str) -> tuple[np.ndarray, object]:
    """(a memory map of a tomogram as (z, y, x), its file handle or None): MRC (MAPC / MAPR / MAPS honoured: a
    transposed view) or Dynamo .em. Close the handle (mrcfile's) once the crops are copied."""
    if path.lower().endswith(".em"):
        from .dynamo_io import _EM_TYPES
        with open(path, "rb") as f:
            h = f.read(16)
        if len(h) < 16 or h[0] != 6 or h[3] not in _EM_TYPES:
            raise ValueError(f"{path}: not a little-endian EM file of a supported data type")
        nx, ny, nz = (int(v) for v in np.frombuffer(h[4:16], "<i4"))
        return np.memmap(path, dtype=_EM_TYPES[h[3]], mode="r", offset=512, shape=(nz, ny, nx)), None
    import mrcfile

    from .maputil import mrc_axes, to_zyx
    m = mrcfile.mmap(path, mode="r", permissive=True)
    if m.data is None or m.data.ndim != 3:
        m.close()
        raise ValueError(f"{path}: not a 3D tomogram")
    return to_zyx(m.data, mrc_axes(m.header)), m


def _shape_of(path: str) -> tuple:
    from .dynamo_import import tomogram_header
    return tuple(int(n) for n in tomogram_header(path)[0])


def _meta(shape, apix, z0):
    from .tomo_pick import Tomogram
    return Tomogram(torch.empty(tuple(int(n) for n in shape), device="meta"), tuple(float(a) for a in apix), float(z0))


def _poses(c: dict) -> np.ndarray:
    from .tomo_pick import matrices
    Ms = matrices(np.stack([c["sub_rot"], c["sub_tilt"], c["sub_psi"]], 1))
    Mp = matrices(np.stack([c["rot"], c["tilt"], c["psi"]], 1))
    return Ms @ Mp


def _xyz(c: dict) -> np.ndarray:
    return np.stack([c["x_a"], c["y_a"], c["z_a"]], 1).astype(np.float64)


def picks_root(project, pj):
    """The picks job whose tomograms a picks job's positions refer to: itself, or for a SubtomoRefine the picks behind
    its subtomograms (followed through SubtomoRefine -> TomoCropSubvolumes -> ... until another type)."""
    seen = set()
    while pj.type == "SubtomoRefine" and pj.id not in seen:
        seen.add(pj.id)
        pj = project.job(int(project.job(int(pj.params["subvolumes"])).params["picks"]))
    return pj


def _groups(project, pj, warn, keep_only: bool = True) -> tuple[list[dict], int, object]:
    """Per tomogram: dict(key, name, path, shape (z, y, x of the file), apix (z, y, x), z0, series, cols (the picks),
    centres (n, 3: 0-based x y z voxels of the file), wedges (n distinct-wedge keys), wedge_defs {key: dict}); the
    picks of tomograms not found (count); the picks' tilt-series set (None for Dynamo picks)."""
    from .tomo_pick import load_picks
    tabs = load_picks(project, pj, keep_only)
    out, missing = [], 0
    root = picks_root(project, pj)
    from .dynamo_import import TOMOGRAM_PICK_JOBS
    if root.type in TOMOGRAM_PICK_JOBS:
        from . import dynamo_import as dim
        info = dim.tomograms_of(project, root)
        linked = (dim._series_tomograms(project, int(root.params["series"]))
                  if any(info[k].get("series") is not None for k in info) and root.params.get("series") else {})
        for k in sorted(tabs):
            c, t = tabs[k], info.get(k)
            if t is None or not os.path.isfile(t["path"]):
                missing += len(c["x_a"])
                warn(f"tomogram {k}{' (' + t['path'] + ')' if t else ''} not found: its {len(c['x_a']):,} picks "
                     "left out")
                continue
            a = float(t["apix"])
            shape = _shape_of(t["path"])
            if tuple(shape) != tuple(t["shape_zyx"]):
                raise ValueError(f"tomogram {k} ({t['path']}): {shape} voxels (z y x) now, {tuple(t['shape_zyx'])} "
                                 f"when {pj.name} imported it: the file changed; import the table again")
            X = _xyz(c)
            if dim.corner_linked(t) and t["name"] in linked:
                _, ti = linked[t["name"]]
                sa = float(ti["apix"])
                u = _meta(ti["shape"], (sa,) * 3, t.get("z_offset_a") or 0.0).to_voxel(X)
                v = (u + 0.5) * (sa / a) - 0.5                       # corner to corner (dynamo_import.py)
            else:
                v = _meta(shape, (a,) * 3, t.get("z_offset_a") or 0.0).to_voxel(X)
            defs, keys = {}, []
            ranges = np.stack([np.asarray(c[n], np.float64) for n in ("ymin", "ymax", "xmin", "xmax")], 1)
            for ft, r in zip(np.asarray(c["ftype"], int), ranges):
                kk = ("dynamo", int(ft)) + tuple(round(float(x), 4) for x in r)
                if kk not in defs:
                    defs[kk] = dict(ftype=int(ft), ymin=float(r[0]), ymax=float(r[1]), xmin=float(r[2]),
                                    xmax=float(r[3]), normals=None, source="dynamo table")
                keys.append(kk)
            out.append(dict(key=int(k), name=t["name"], path=t["path"], shape=shape, apix=(a, a, a),
                            z0=float(t.get("z_offset_a") or 0.0), series=t.get("series"), cols=c,
                            centres=v[:, ::-1], wedges=keys, wedge_defs=defs))
        return out, missing, None
    from . import dewedge
    from .tomo_io import TiltSeriesSet
    from .tomoview import tomograms
    ts = TiltSeriesSet.load(project, pj)
    tomos = tomograms(project, pj)
    for k in sorted(tabs):
        c = tabs[k]
        name = ts.series[k]["name"]
        ti = tomos.get(name)
        if not ti:
            missing += len(c["x_a"])
            warn(f"series {name}: no tomogram in {pj.name}'s lineage nor a finished Reconstruct tomograms job: its "
                 f"{len(c['x_a']):,} picks left out")
            continue
        if ti.get("other"):
            warn(f"series {name}: the tomogram is {ti.get('job')}'s, a Reconstruct tomograms job outside "
                 f"{pj.name}'s lineage (the newest finished one of this series): its alignment may differ from the "
                 "one the picks were made on")
        path = project.abs(ti["path"])
        shape = _shape_of(path)
        a = float(ti["apix"])
        full = tuple(int(n) for n in (ti.get("shape") or shape))
        ap = tuple(a * float(n) / float(m) for n, m in zip(full, shape))       # a binned copy: its own voxel
        if max(ap) > 1.01 * min(ap):
            raise ValueError(f"series {name}: the tomogram {path} ({shape} voxels z y x) is not an isotropic copy of "
                             f"the reconstruction ({full} at {a:g} Å)")
        v = _meta(shape, ap, ti.get("z_offset_a") or 0.0).to_voxel(_xyz(c))
        rows, _, _ = ts.geometry(k)
        tilt = np.asarray(ts.tilts["tilt_deg"], np.float64)[rows]
        kk = ("series", int(k))
        defs = {kk: dict(ftype=1, ymin=float(tilt.min()) if len(tilt) else -90.0,
                         ymax=float(tilt.max()) if len(tilt) else 90.0, xmin=0.0, xmax=0.0,
                         normals=dewedge.series_normals(ts, k).tolist(), source=f"series {name}")}
        out.append(dict(key=int(k), name=name, path=path, shape=shape, apix=ap,
                        z0=float(ti.get("z_offset_a") or 0.0), series=int(k), cols=c, centres=v[:, ::-1],
                        wedges=[kk] * len(c["x_a"]), wedge_defs=defs, job=ti.get("job")))
    return out, missing, ts


def _wedge(d: dict):
    from .subvolumes import Wedge
    n = d.get("normals")
    return Wedge(int(d["ftype"]), float(d["ymin"]), float(d["ymax"]), float(d["xmin"]), float(d["xmax"]),
                 None if n is None else np.asarray(n, np.float64).reshape(-1, 3))


def _json(path: str, obj):
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    pathmap.replace(tmp, path)


@logged
@on_job_gpu
def run_crop(project, job, log=print) -> dict:
    import shutil

    from . import gpu, progress
    from .engine import cap_memory, gpu_free
    from .dynamo_io import nearest_voxel
    from .subvolumes import crop_kept, crop_many, wedge_normals
    from .tomo_pick import PICK_COLUMNS
    t0 = time.time()
    job = project.job(job)
    s = settings_of(job, SubvolSettings)
    tag = f"[{job.name}]"
    pj = project.job(int(job.params["picks"]))
    box, bn = int(s.box_px), int(s.bin)
    warns: list[str] = []

    def warn(m):
        warns.append(m)
        log(f"{tag} warning: {m}")

    groups, missing, ts = _groups(project, pj, warn)
    if not groups:
        raise ValueError(f"{pj.name}: no picks in a tomogram that was found")
    rec = {str(g["job"]) for g in groups if g.get("job")}           # where each tomogram came from: a job of the
    for n in project.lineage(pj):                                  # picks' lineage (the nearest TomoReconstruct
        if project.job(n).type == "TomoReconstruct":               # made it) or one outside it
            rec.add(str(project.job(n).name))
            break
    for jn in sorted(rec):                           # (the subvolumes keep the tomograms' back-projection filter:
        try:                                         # TomoReconstruct weighting, sirt_like by default)
            rj = project.job(jn)
        except (KeyError, ValueError):
            continue
        w = rj.params.get("weighting", "ramp") if rj.type == "TomoReconstruct" else "ramp"
        if w != "ramp":
            log(f"{tag} the tomograms of {rj.name} were reconstructed with weighting {w}"
                + (f" ({rj.params.get('sirt_iterations')} iterations)" if w == "sirt_like" else "")
                + ": the subvolumes keep that filter (weighting ramp gives weighted back-projections)")
    # every distinct wedge once, checked before any voxel is read
    wid, wedges = {}, []
    for g in groups:
        for kk, d in g["wedge_defs"].items():
            if kk not in wid:
                try:
                    wedge_normals(_wedge(d))
                except ValueError as e:
                    raise ValueError(f"tomogram {g['name']}: {e}") from None
                wid[kk] = len(wedges)
                wedges.append(d)
    a0 = np.array([g["apix"][2] for g in groups])
    if np.any(np.abs(a0 / a0[0] - 1) > 1e-3):
        raise ValueError("the tomograms have different voxel sizes (" + ", ".join(sorted({f'{a:g}' for a in a0}))
                         + " Å): subvolumes of one set share one pixel size")
    apix = float(a0[0]) * bn
    dev = torch.device(gpu.one_device(s.gpus))
    cap_memory(dev)
    big = box * bn
    batch = int(max(1, min(MAX_BATCH, gpu_free(dev) // (CUBE_BYTES * big ** 3),
                            HOST_BATCH_BYTES // (4 * big ** 3))))       # the device's room and the host's float32 cubes
    n_picks = int(sum(len(g["cols"]["x_a"]) for g in groups)) + missing
    log(f"{tag} {n_picks:,} picks of {pj.name} in {len(groups)} tomograms: box {box} x bin {bn} ({big} tomogram "
        f"voxels, {apix:g} Å/px), {len(wedges)} distinct wedge{'s' * (len(wedges) != 1)}; {batch} cubes at a time "
        f"on {dev}")
    folder = os.path.join(job.data_path, SUBDIR)
    if os.path.isdir(folder):
        shutil.rmtree(folder)
    os.makedirs(folder, exist_ok=True)
    tab, picks, mv, info, per = [], [], [], {}, []
    skipped = 0
    steps = progress.Steps(len(groups), "tomograms cropped", log=log, tag=tag, last=True, what="tomogram")
    for gi, g in enumerate(groups):
        t1 = time.time()
        c, cent = g["cols"], np.asarray(g["centres"], np.float64)
        fname = f"{g['name']}.npy"
        dest = os.path.join(folder, fname)
        tmp = dest + f".tmp{os.getpid()}.npy"
        vol, fh = open_tomogram(g["path"])
        try:
            n_keep = len(crop_kept(vol.shape, cent, big))
            out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n_keep, box, box, box))
            out, kept = crop_many(vol, cent, box, bn, dev, normalise=bool(s.normalise), invert=bool(s.invert),
                                  batch=batch, out=out, release=True)
            out.flush()
            del out
            pathmap.replace(tmp, dest)                                # the stack written straight to disk
        finally:
            del vol
            if fh is not None:
                fh.close()
            if os.path.exists(tmp):
                os.remove(tmp)
        n_edge = len(cent) - len(kept)
        skipped += n_edge
        if n_edge:
            warn(f"tomogram {g['name']}: {n_edge:,} of {len(cent):,} picks within half a box ({big // 2} voxels) of "
                 "an edge: skipped")
        res = cent[kept] - nearest_voxel(cent[kept])                 # tomogram voxels, x y z
        sh = (res * np.array(g["apix"][::-1])).astype(np.float32)   # Å
        kc = {k: np.asarray(v)[kept] for k, v in c.items()}
        n = len(kept)
        nan = np.full(n, -1)
        tab.append(dict(uid=kc["uid"].astype(np.int64), tomo=np.full(n, g["key"], np.int32),
                        slice=np.arange(n, dtype=np.int32),
                        **{k: kc[k].astype(np.float32) for k in ("x_a", "y_a", "z_a", "sub_rot", "sub_tilt",
                                                                 "sub_psi", "rot", "tilt", "psi", "score")},
                        wedge=np.array([wid[g["wedges"][i]] for i in kept], np.int32),
                        dx_a=sh[:, 0], dy_a=sh[:, 1], dz_a=sh[:, 2], subset=kc["subset"].astype(np.int8),
                        tag=kc.get("tag", nan).astype(np.int64), dyn_class=kc.get("dyn_class", nan).astype(np.int32)))
        picks.append({k: kc[k] for k in PICK_COLUMNS})
        mv.append(np.full(n, g["key"], np.int32))
        info[str(g["key"])] = dict(path=g["path"], shape_zyx=list(g["shape"]), apix=g["apix"][2], name=g["name"],
                                   z_offset_a=g["z0"], series=g["series"],
                                   file=project.rel(os.path.join(folder, fname)), n=n)
        dt = time.time() - t1
        per.append(dict(tomo=g["key"], name=g["name"], picks=len(cent), cropped=n, skipped_edge=n_edge,
                        seconds=round(dt, 2)))
        log(f"{tag} {g['name']}: {n:,} subvolumes ({n_edge:,} at an edge) in {dt:.1f} s")
        steps(gi + 1)
    for name in ("subvolumes", "picks"):
        p = os.path.join(job.path, name)
        if os.path.isdir(p):
            shutil.rmtree(p)
    keys = np.concatenate(mv)
    project.table(job, "subvolumes").write({k: np.concatenate([t[k] for t in tab]) for k in tab[0]}, keys)
    project.table(job, "picks").write({k: np.concatenate([p[k] for p in picks]) for k in PICK_COLUMNS}, keys)
    _json(job.out("wedges.json"), dict(version=1, wedges=wedges))
    _json(job.out("tomograms.json"), info)
    angles = None
    if ts is not None:
        from .tomo_io import image_frame_angles      # (strip angles of a TomoMotionCtf before CTF_ANGLE_MODEL 2: its
        angles = image_frame_angles(project, ts, reader=job, log=lambda m: log(f"{tag} {m}"))   # SubtomoRefine's CTF)
        ts.save(job)
    n = int(len(keys))
    if not n:
        warn("no subvolume was cut: every pick is within half a box of an edge")
    summ = dict(project.summary_of(job))
    summ.update(particles=n, picks=n_picks, skipped_edge=skipped, missing_tomogram=missing, tomograms=len(groups),
                box=box, bin=bn, apix=round(apix, 4), wedges=len(wedges), source=pj.type, per_tomogram=per,
                gb=round(n * box ** 3 * 2 / 1e9, 3), seconds=round(time.time() - t0, 1))
    if warns:
        summ["warnings"] = list(dict.fromkeys(list(summ.get("warnings") or []) + warns))
    from .tomo_io import note_angles
    note_angles(summ, angles)
    log(f"{tag} {n:,} subvolumes of {n_picks:,} picks ({skipped:,} at an edge, {missing:,} without a tomogram) "
        f"in {time.time() - t0:.1f} s")
    project.set_status(job, "finished", summ)
    return summ


# ------------------------------------------------------------------------------------------------ reading
class SubvolSet:
    """The subvolumes of a finished TomoCropSubvolumes job, in table order (tomogram key, then slice). get() reads
    the float16 stacks through memory maps and returns float32 tensors; poses() / shift0() / wedge() the rest."""

    def __init__(self, project, job):
        j = project.job(job)
        if j.type != "TomoCropSubvolumes":
            raise ValueError(f"{j.name} is a {j.type} job, not Crop subtomograms (TomoCropSubvolumes)")
        p, w = j.find("tomograms.json"), j.find("wedges.json")
        if not p or not w:
            raise ValueError(f"{j.name} has no subvolumes (not a finished Crop subtomograms job)")
        with open(p, encoding="utf-8") as f:
            self.tomograms = {int(k): v for k, v in json.load(f).items()}
        with open(w, encoding="utf-8") as f:
            self._wedges = [_wedge(d) for d in json.load(f)["wedges"]]
        t = project.table(j, "subvolumes").read()
        t.pop("movie", None)
        o = np.lexsort((np.asarray(t["slice"]), np.asarray(t["tomo"])))
        self.cols = {k: np.asarray(v)[o] for k, v in t.items()}
        s = settings_of(j, SubvolSettings)
        self.box, self.bin = int(s.box_px), int(s.bin)
        self.apix = float(project.summary_of(j).get("apix") or 0.0)
        if not self.apix:
            self.apix = float(next(iter(self.tomograms.values()))["apix"]) * self.bin if self.tomograms else 0.0
        self.project, self.job = project, j
        self._mm: dict = {}

    @property
    def n(self) -> int:
        return int(len(self.cols["uid"]))

    def __len__(self):
        return self.n

    @property
    def uid(self) -> np.ndarray:
        return self.cols["uid"]

    @property
    def tomo(self) -> np.ndarray:
        return self.cols["tomo"]

    @property
    def tag(self) -> np.ndarray:
        return self.cols["tag"]

    @property
    def subset(self) -> np.ndarray:
        return self.cols["subset"]

    def _stack(self, key: int) -> np.ndarray:
        if key not in self._mm:
            self._mm[key] = np.load(self.project.abs(self.tomograms[key]["file"]), mmap_mode="r")
        return self._mm[key]

    def get(self, idx, device="cpu") -> torch.Tensor:
        """Subvolume(s) as float32 on device: idx an int -> (box, box, box); a sequence -> (k, box, box, box)."""
        one = np.ndim(idx) == 0
        ii = np.atleast_1d(np.asarray(idx, np.int64))
        out = np.empty((len(ii), self.box, self.box, self.box), np.float32)
        tomo, sl = self.cols["tomo"][ii], self.cols["slice"][ii]
        for k in np.unique(tomo):
            m = tomo == k
            st = self._stack(int(k))
            o = np.argsort(sl[m])                                    # memory-map reads in file order
            out[np.flatnonzero(m)[o]] = st[sl[m][o]]
        t = torch.as_tensor(out, device=device)
        return t[0] if one else t

    def wedge(self, i: int):
        """The particle's subvolumes.Wedge (in the tomogram's frame; wedge_mask turns it with the pose)."""
        return self._wedges[int(self.cols["wedge"][int(i)])]

    @property
    def wedges(self) -> list:
        return list(self._wedges)

    def poses(self) -> tuple[np.ndarray, np.ndarray]:
        """(M (n, 3, 3) = Ms Mp: a reference point r at tomogram point X + M r; X (n, 3) Å, x y z)."""
        return _poses(self.cols), _xyz(self.cols)

    def shift0(self) -> np.ndarray:
        """(n, 3) Å, x y z: the particle's centre minus the cube's centre voxel (the integer crop's residual)."""
        return np.stack([self.cols["dx_a"], self.cols["dy_a"], self.cols["dz_a"]], 1).astype(np.float64)


def load(project, job) -> SubvolSet:
    return SubvolSet(project, job)


def key(s: dict) -> str:
    def n(v):
        try:
            return f"{int(v):,}"
        except (TypeError, ValueError):
            return ""
    try:
        a = f" · {float(s.get('apix')):.2f} Å"
    except (TypeError, ValueError):
        a = ""
    return f"{n(s.get('particles'))} subtomograms · box {n(s.get('box'))}" + a


def spec():
    """The TomoCropSubvolumes entry of tomojobs.tomo_registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("TomoCropSubvolumes", "3D subtomograms cut from the tomograms at picked positions (integer crop, "
                   "optionally Fourier-binned, normalised in the box-edge shell), each particle's missing wedge and "
                   "the sub-voxel residual of its position; the data of subtomogram alignment and averaging in 3D (SubtomoRefine)",
                   SubvolSettings,
                   (Input("picks", PICK_TYPES,
                          doc="the picks: an Import from Dynamo job (its tomograms and wedges), or picks / a "
                              "refinement on a tilt series (the series' tomogram and measured wedge)"),),
                   crop_job, run_crop, key=key, holds=("subvolumes", "picks"))
