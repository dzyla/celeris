# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ImportMap: a 3D map from outside the project (an .mrc / .map / .ccp4 file, an EMDB entry, or a PDB entry's map and
model) made a job, so that
every input that takes a map takes it (Refine3D / Class3D / HeteroRefine / LocalRefine references, TemplateMatch
templates, MaskCreate, VolumeTools, ModelValidate, MapScore; with half maps also Sharpen and DensityModify; with a
mask also the mask inputs of Subtract / LocalRefine / Modes3D and the refinements' mask setting).

The job folder gets map.mrc (+ half1_unfil.mrc / half2_unfil.mrc, mask.mrc when given): the names every map reader
looks for (jobinputs.map_paths), so nothing downstream knows the map was imported. Files are copied byte for byte
when nothing about them changes, linked instead with link=True (the summary's `files` says which), and written anew
when they change: another pixel size than the header's, the hand flipped, the contrast inverted, a non-cubic map
padded to a cube (with its edge value, as VolumeTools reads EMDB maps), half maps or a mask on another grid resampled
to the map's (voltools.resample; the mask clipped to 0..1). A written file keeps the source's origin (shifted by the
padding) so a model in the map's frame still fits (ModelValidate reads the origin).

A PDB entry (pdb_id): its model (model.cif, the deposited coordinates: in the map's frame) and, without path / emdb_id,
the EMDB map the entry names as its associated volume, with its half maps - the job then holds a map and a model, so
RefineModel / ModelValidate take both from it.

Resolution: the one given, else the half maps' corrected masked FSC at 0.143 (in the mask given, else an automatic
one from the half maps, as Sharpen), else the PDB entry's reported resolution (pdb_id), else unknown (then a
refinement started from it begins at its default 30 / 8 A).
A LIGHT_JOB: no GPU, runs at once beside a GPU job.
"""
from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass

import numpy as np

from . import pathmap
from . import netssl
from .maputil import anisotropic, header_voxel_sizes, mrc_axes, mrc_axes_of, to_cubic_voxels, to_zyx, voxel_sizes
from .jobspec import params_of, settings_of, warn_mark
from .project import Job, Project, logged


@dataclass
class ImportMapSettings:
    path: str = ""                  # the map: .mrc / .map / .ccp4, gzip-compressed too (absolute, or relative to the project); empty: the
                                    # EMDB entry in emdb_id
    emdb_id: str = ""               # instead of path: an EMDB entry (e.g. 11638 or EMD-11638), downloaded from the wwPDB
                                    # mirrors (PDBj, RCSB, wwPDB; the EBI only when they fail) with its half maps when
                                    # they were deposited
    pdb_id: str = ""                # a PDB entry (e.g. 7A4M): its model is downloaded into the job too (RefineModel /
                                    # ModelValidate take map and model from the job); without path / emdb_id also the
                                    # EMDB map the entry names (with its half maps)
    half1: str = ""                 # optional unfiltered half maps (both or neither): Sharpen, DensityModify, local
    half2: str = ""                 # resolution and gold-standard FSC need them
    mask: str = ""                  # optional mask .mrc (resampled to the map's grid if it is on another one)
    apix: float = 0.0               # pixel size (A); 0: from the map's header (a header without one needs it)
    sym: str = "C1"                 # the map's point-group symmetry (a refinement started from it uses this frame)
    resolution_a: float = 0.0       # the map's resolution (A); 0: from the half maps' FSC (0.143, corrected, masked),
                                    # else unknown
    flip_hand: bool = False         # mirror the map (and its half maps and mask) along z about the centre voxel
    invert: bool = False            # invert the contrast (a map whose density is negative)
    link: bool = False              # link the files instead of copying them where nothing about them changes (saves
                                    # disk; the project then depends on the original files staying where they are)
    emdb_halves: bool = True        # EMDB: also fetch the deposited half maps


HALVES_MIRROR_MARGIN = 0.15        # the halves' mean fits the map mirrored this much better: warn (model benchmark:
                                   # two EMDB entries' halves 0.22 / 0.18 as deposited, 0.55 / 0.49 mirrored;
                                   # a consistent entry 0.73 / 0.21)


def halves_agreement(v, h1, h2, step: int = 2) -> dict:
    """Correlation of the half maps' mean with the map as given and mirrored along z about the centre voxel (both
    roundings of the centre: the larger); every step-th voxel."""
    m = (np.asarray(h1, np.float32) + np.asarray(h2, np.float32))[::step, ::step, ::step]
    a = np.asarray(v, np.float32)[::step, ::step, ::step].ravel()

    def cc(x):
        x = x.ravel()
        x0, a0 = x - x.mean(), a - a.mean()
        d = float(np.sqrt((x0 * x0).sum()) * np.sqrt((a0 * a0).sum()))
        return float((x0 * a0).sum() / d) if d > 0 else 0.0
    full = (np.asarray(h1, np.float32) + np.asarray(h2, np.float32))[::-1]
    mir = max(cc(full[::step, ::step, ::step]), cc(np.roll(full, 1, axis=0)[::step, ::step, ::step]))
    return dict(as_is=round(cc(m), 3), mirrored=round(mir, 3))


def emdb_contour(emdb_id, timeout: float = 20.0):
    """The primary (recommended) contour level of an EMDB entry from the EMDB API, or None."""
    import json
    import urllib.request
    try:
        req = urllib.request.Request(f"https://www.ebi.ac.uk/emdb/api/entry/map/EMD-{_eid(emdb_id)}",
                                     headers={"User-Agent": "celeris", "Accept": "application/json"})
        with netssl.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
        cl = (d.get("map", d).get("contour_list") or {}).get("contour") or []
        best = next((c for c in cl if c.get("primary")), cl[0] if cl else None)
        return float(best["level"]) if best and best.get("level") is not None else None
    except Exception:                                  # noqa: BLE001 - offline, or an entry without one
        return None


UPLOADS = "uploads"                 # the project's folder of files uploaded through the dashboard (webapp project_upload)


def _eid(emdb_id) -> str:
    return str(emdb_id).upper().replace("EMD-", "").replace("EMD_", "").strip()


def pdb_entry_maps(pdb_id, timeout: float = 30.0) -> dict:
    """A PDB entry's EMDB maps from the RCSB entry record: dict(emdb_id (digits of the associated volume, else the first
    listed; "" for an entry without a map), others (further EMDB ids), resolution_a (reported, or None), method)."""
    from .sample import RCSB, get_json
    pid = str(pdb_id).strip().upper()
    e = get_json(f"{RCSB}entry/{pid}", timeout=timeout)
    rel = [r for r in (e.get("pdbx_database_related") or []) if str(r.get("db_name", "")).upper() == "EMDB"]
    ids = [str(r.get("db_id", "")) for r in rel if "associated" in str(r.get("content_type", "")).lower()]
    ids += [str(r.get("db_id", "")) for r in rel] + list((e.get("rcsb_entry_container_identifiers") or {})
                                                         .get("emdb_ids") or [])
    ids = list(dict.fromkeys(_eid(i) for i in ids if _eid(i).isdigit()))
    rec = (e.get("em_3d_reconstruction") or [{}])[0]
    res = rec.get("resolution")
    return dict(emdb_id=ids[0] if ids else "", others=ids[1:], resolution_a=float(res) if res else None,
                method=((e.get("exptl") or [{}])[0]).get("method", ""))


def _path(project: Project, p: str) -> str:
    p = os.path.expanduser(str(p).strip())
    return project.abs(p)


def import_map_job(project: Project, s: ImportMapSettings, label: str = "") -> Job:
    if not (s.path or s.emdb_id or s.pdb_id):
        raise ValueError("ImportMap: give the map file (path), an EMDB entry (emdb_id) or a PDB entry (pdb_id)")
    if bool(s.half1) != bool(s.half2):
        raise ValueError("ImportMap: give both half maps or neither")
    for k in ("path", "half1", "half2", "mask"):
        v = getattr(s, k)
        if v and not os.path.isfile(_path(project, v)):
            raise ValueError(f"ImportMap: {k} {v} not found")
    if s.emdb_id and not s.path:
        if not _eid(s.emdb_id).isdigit():
            raise ValueError(f"EMDB id {s.emdb_id!r}: expected digits (e.g. 11638 or EMD-11638)")
    if s.pdb_id:
        from .modelval import is_pdb_id
        if not is_pdb_id(s.pdb_id):
            raise ValueError(f"PDB id {s.pdb_id!r}: expected an entry id (e.g. 7A4M)")
    if s.apix < 0 or s.resolution_a < 0:
        raise ValueError("ImportMap: apix and resolution_a must be >= 0")
    from .abinitio import symmetry_ops
    symmetry_ops(s.sym or "C1")                  # (an unknown point group is an error now, not in the refinement)
    tag = (os.path.splitext(os.path.basename(s.path))[0] if s.path else f"emd{_eid(s.emdb_id)}" if s.emdb_id
           else str(s.pdb_id).strip().lower())
    return project.new_job("ImportMap", dict(params_of(s), sym=str(s.sym or "C1").upper()), [], label or tag)


def _header(path: str) -> tuple[np.ndarray, float, np.ndarray]:
    """(data (z, y, x) float32, header pixel size, origin (x, y, z) A) of an MRC-format file (.mrc / .map / .ccp4).
    The header's x, y and z spacings are all read: a map whose voxels are not cubes is resampled to cubic voxels of the
    finest spacing (maputil.to_cubic_voxels, voxel 0 in place), which is then the pixel size."""
    import mrcfile
    with mrcfile.open(path, permissive=True) as f:
        if f.data is None or f.data.ndim != 3:
            raise ValueError(f"{path}: not a 3D map")
        v, ap = np.array(f.data, np.float32), float(f.voxel_size.x)
        h = f.header
        vs = header_voxel_sizes(h)
        o = np.array([float(h.origin.x), float(h.origin.y), float(h.origin.z)])
        # MAPC / MAPR / MAPS: which of x, y, z the file's columns, rows, sections are (EMDB has every order); the array
        # is returned (z, y, x) and n?start follow the file's axes. Read as if xyz, 9 of 46 random EMDB maps gave Q ~ 0.
        axes = mrc_axes(h)
        start = (float(h.nxstart), float(h.nystart), float(h.nzstart))
        if axes != (1, 2, 3):
            v = np.ascontiguousarray(to_zyx(v, axes))
            start = tuple(start[axes.index(k)] for k in (1, 2, 3))
        if not np.any(o):
            o = np.array(start) * (vs if anisotropic(vs) else ap)
        if anisotropic(vs):
            v, ap = to_cubic_voxels(v, vs)
    return v, ap, o


def _cube(v: np.ndarray, origin: np.ndarray, apix: float) -> tuple[np.ndarray, np.ndarray, bool]:
    """A non-cubic map padded to a cube about its centre with its edge value (voltools._read's rule), the origin moved
    by the padding; (map, origin, padded)."""
    if len(set(v.shape)) == 1:
        return v, origin, False
    import torch
    from .voltools import edge_value
    n = max(v.shape)
    out = np.full((n, n, n), edge_value(torch.as_tensor(v)), np.float32)
    off = [n // 2 - s // 2 for s in v.shape]                  # z, y, x
    out[tuple(slice(o, o + s) for o, s in zip(off, v.shape))] = v
    return out, origin - np.array(off[::-1], float) * apix, True


def _cut_to(x: np.ndarray, x_origin, origin, apix: float, n: int) -> np.ndarray | None:
    """x (z, y, x; origin x_origin, A) cut to the n^3 box whose first voxel sits at origin (A), on the same grid: the
    half maps of an EMDB entry whose primary map was cut out of their box (8CT4 / EMD-26981: a 101 x 123 x 89 map,
    384^3 half maps). None when the boxes are not on one grid (the corner falls between voxels) or do not overlap;
    voxels outside x take its edge value. Resampling such half maps instead (voltools.resample about the centres)
    put another region of the box under the map: the omit test of a ligand report read -8 sd at every ligand."""
    off = (np.asarray(origin, float) - np.asarray(x_origin, float)) / apix          # x, y, z voxels
    if not np.all(np.abs(off - np.round(off)) < 0.05):
        return None
    lo = np.round(off).astype(int)[::-1]                                            # z, y, x
    a, b = np.maximum(lo, 0), np.minimum(lo + n, x.shape)
    if not np.all(b > a):
        return None
    import torch
    from .voltools import edge_value
    out = np.full((n, n, n), edge_value(torch.as_tensor(x)), np.float32)
    out[tuple(slice(p - q, p - q + (r - p)) for p, q, r in zip(a, lo, b))] = x[tuple(slice(p, r) for p, r in zip(a, b))]
    return out


def _write(path: str, v, apix: float, origin=None):
    import mrcfile
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.ascontiguousarray(np.asarray(v), np.float32))
        m.voxel_size = apix
        if origin is not None:
            m.header.origin.x, m.header.origin.y, m.header.origin.z = (float(x) for x in origin)


def _place(src: str, dst: str, link: bool, hard: bool = False) -> str:
    """An unchanged file into the job: linked (link) or copied. Returns how. hard: a file uploaded into the project
    (uploads/, the dashboard's Upload… / drop) is hard-linked instead of copied - the same bytes, no second copy of a
    large map, and the job keeps it if the upload is deleted; a copy where hard links do not work."""
    if os.path.lexists(dst):
        os.remove(dst)
    if link:
        try:
            os.symlink(os.path.abspath(src), dst)
            return "linked"
        except OSError:                 # (Windows without Developer Mode / admin: no symbolic links) - as hard below
            hard = True
    if hard:
        try:
            os.link(src, dst)
            return "copied"
        except OSError:
            pass
    shutil.copyfile(src, dst)
    return "copied"


def uploaded(project: Project, p: str) -> bool:
    """A file the dashboard's upload put into the project (uploads/)."""
    up = os.path.join(os.path.abspath(project.root), UPLOADS) + os.sep
    return os.path.abspath(p).startswith(up)


def half_map_resolution(h1, h2, apix: float, mask=None) -> dict:
    """The corrected masked FSC of two half maps (abinitio.corrected_masked_fsc) in mask, else in an automatic mask
    from the half maps (masks.auto_mask, as Sharpen): dict(resolution_a (0.143), resolution_05_a, curves (corrected,
    masked, unmasked), mask (the one used), mask_auto)."""
    import torch
    from .abinitio import corrected_masked_fsc, resolution_from_fsc
    auto = mask is None
    if auto:
        from .masks import auto_mask
        mask, _ = auto_mask(h1, h2, apix)
    t1, t2 = (torch.as_tensor(np.asarray(x), dtype=torch.float32) for x in (h1, h2))
    mt = torch.as_tensor(np.asarray(mask), dtype=torch.float32)
    f, f_m, _, f_un, _ = corrected_masked_fsc(t1, t2, mt, parts=True)
    box_a = h1.shape[0] * apix
    return dict(resolution_a=resolution_from_fsc(f, box_a, 0.143), resolution_05_a=resolution_from_fsc(f, box_a, 0.5),
                curves=dict(corrected=f.numpy(), masked=f_m.numpy(), unmasked=f_un.numpy()), mask=np.asarray(mask),
                mask_auto=auto)


@logged
def run_import_map(project: Project, job, log=print) -> dict:
    from .voltools import fetch_emdb, flip_hand, resample
    job = project.job(job)
    s = settings_of(job, ImportMapSettings)
    t0 = time.time()
    warnings, files = [], {}
    src = dict(map=s.path, half1=s.half1, half2=s.half2, mask=s.mask)
    src = {k: _path(project, v) for k, v in src.items() if v}
    tmp = None
    pdb = None                                       # the PDB entry: its model into the job, its map's EMDB id
    eid_ = _eid(s.emdb_id)
    if s.pdb_id:
        from .modelval import fetch_model
        pid = str(s.pdb_id).strip().upper()
        pdb = dict(pdb_id=pid)
        try:
            pdb.update(pdb_entry_maps(pid))
        except Exception as e:                       # noqa: BLE001 - the model comes from the file servers anyway
            if not (s.path or s.emdb_id):
                raise ValueError(f"PDB {pid}: its entry record could not be read ({e}), so its EMDB map is not "
                                 f"known - give emdb_id") from e
            warnings.append(f"PDB {pid}: entry record not read ({e})")
        if not (s.path or s.emdb_id):
            if not pdb.get("emdb_id"):
                raise ValueError(f"PDB {pid} names no EMDB map ({pdb.get('method') or 'not an EM entry'}): give the "
                                 f"map (path or emdb_id)")
            eid_ = pdb["emdb_id"]
            if pdb.get("others"):
                warnings.append(f"PDB {pid} names further EMDB maps ({', '.join('EMD-' + o for o in pdb['others'])}): "
                                f"EMD-{eid_}, its associated volume, imported")
        dst_m = job.out("model.cif")
        got = fetch_model(pid, os.path.dirname(dst_m), log=log)
        pathmap.replace(got, dst_m)
        pdb["model"] = project.rel(dst_m)
        log(f"[importmap] PDB {pid}: model {pdb['model']}" + (f", map EMD-{eid_}" if not s.path else ""))
        if s.flip_hand:
            warnings.append(f"the map's hand flipped: the PDB {pid} model is in the unflipped map's frame")
    if not s.path:                                   # the EMDB entry: downloaded into the job folder, then imported
        tmp = os.path.join(job.path, "download")
        r = fetch_emdb(eid_, tmp, halves=s.emdb_halves and not s.half1, log=log)
        eid = r["emdb_id"]
        src["map"] = os.path.join(tmp, f"emd_{eid}.mrc")
        hs = [os.path.join(tmp, f"emd_{eid}_half_map_{h}.mrc") for h in (1, 2)]
        if not s.half1 and all(os.path.exists(h) for h in hs):
            src["half1"], src["half2"] = hs
        elif s.emdb_halves and not s.half1:
            warnings.append(f"EMD-{eid} has no deposited half maps: no FSC, no Sharpen / DensityModify")
    def downloaded(p):
        """A file in the job's download folder, removed at the end: hard-linked or copied, never linked."""
        return tmp is not None and os.path.abspath(p).startswith(os.path.abspath(tmp) + os.sep)

    unzipped = set()                                 # .gz files (EMDB's downloads): decompressed, then copied
    for k, v in list(src.items()):
        if v.lower().endswith(".gz"):
            import gzip
            tmp = tmp or os.path.join(job.path, "download")
            os.makedirs(tmp, exist_ok=True)
            out = os.path.join(tmp, f"{k}_" + os.path.basename(v)[:-3])
            with gzip.open(v, "rb") as fi, open(out, "wb") as fo:
                shutil.copyfileobj(fi, fo, 16 << 20)
            src[k] = out
            unzipped.add(out)
    try:
        v, ap_h, origin = _header(src["map"])
        if s.apix:
            apix = float(s.apix)
            if ap_h > 0 and abs(ap_h - apix) > 1e-3 * apix:
                warnings.append(f"pixel size {apix:.4f} A given; the header says {ap_h:.4f} A")
        elif ap_h > 0:
            apix = ap_h
        else:
            raise ValueError(f"{src['map']}: the header has no pixel size: set apix")
        shape0, origin0 = v.shape, np.asarray(origin, float)
        v, origin, padded = _cube(v, origin, apix)
        if padded:
            warnings.append(f"the map is {shape0[2]} x {shape0[1]} x {shape0[0]} voxels: padded to a {v.shape[0]}^3 "
                            f"cube with its edge value")
        n = v.shape[0]
        vs_map = voxel_sizes(src["map"])
        resampled = anisotropic(vs_map)
        if resampled:
            warnings.append(f"the map's voxels are {vs_map[0]:.4g} x {vs_map[1]:.4g} x {vs_map[2]:.4g} A (x, y, z): "
                            f"resampled to cubic voxels of {apix:.4g} A")
        # a file in another axis order is always written in x y z order: every reader after it (maputil.read_mrc's
        # callers, mmap readers, other programs) then sees the map as it is
        reorder = mrc_axes_of(src["map"]) != (1, 2, 3)
        if reorder:
            warnings.append(f"the file's axis order (MAPC / MAPR / MAPS {' '.join(map(str, mrc_axes_of(src['map'])))}) "
                            "is not x y z: written again in x y z order")
        changed = padded or reorder or resampled or s.flip_hand or s.invert or abs(ap_h - apix) > 1e-6 * apix
        if s.flip_hand:
            v = flip_hand(v)
        if s.invert:
            v = -v
        dst = job.out("map.mrc")
        files["map"] = "written" if changed else _place(src["map"], dst, s.link and src["map"] not in unzipped
                                                               and not downloaded(src["map"]),
                                                               uploaded(project, src["map"]) or downloaded(src["map"]))
        if changed:
            _write(dst, v, apix, origin)
        log(f"[importmap] map {src['map']}: {shape0[2]} x {shape0[1]} x {shape0[0]} at {apix:.4f} A/px ({files['map']})"
            + (", hand flipped" if s.flip_hand else "") + (", contrast inverted" if s.invert else ""))

        def _mask_other(key, name, x, ap_x, ap_hdr, ox):
            """The mask onto the map's grid, as jobs.load_mask places a mask file from outside (jobs.mask_shift):
            by its coordinates in A against the map's when its header has an origin (a mask cut out of a larger box),
            centre on centre when it has none (origin 0: unset, whatever the map's origin); resampled by jobs.mask_to_box (map_to_box's
            exact Fourier crop / pad) with 0 beyond its own box - never padded with its edge value (a slab mask,
            whose faces are 1, filled the box) - and clipped to 0..1."""
            from .jobs_refine3d import mask_to_box
            from .jobs_refine3d import mask_shift
            shift, _ = mask_shift(x.shape, ap_x, ox, origin0, tuple(shape0[::-1]), apix)
            moved = bool(np.any(np.abs(shift) > 1e-3 * apix))
            regrid = x.shape != (n,) * 3 or abs(ap_x - apix) > 1e-4 * apix or moved
            lo, hi = float(x.min()), float(x.max())
            if regrid:
                warnings.append(f"{key} ({x.shape[2]} x {x.shape[1]} x {x.shape[0]} px at {ap_x:.4f} A) put on the "
                                f"map's grid " + (f"by its header's origin ({', '.join(f'{v:g}' for v in ox)} A)"
                                                  if moved else "about its centre" + (
                                                      "" if np.any(np.abs(np.asarray(ox, float)) > 1e-3 * ap_x) else
                                                      " (no origin in its header, 0 = unset: a mask cut out of another "
                                                      "box lands where it was made only with its origin)"))
                                + ", 0 outside its box")
                x = mask_to_box(x, ap_x, n, apix, shift)
            clip = not regrid and (lo < 0 or hi > 1)
            if lo < -1e-3 or hi > 1 + 1e-3:
                warnings.append(f"the mask's values span {lo:.3g} .. {hi:.3g}: clipped to 0..1")
            if clip:
                x = np.clip(x, 0, 1)
            if s.flip_hand:
                x = flip_hand(x)
            ch = regrid or clip or s.flip_hand or abs(ap_x - ap_hdr) > 1e-6 * apix \
                or mrc_axes_of(src[key]) != (1, 2, 3) or anisotropic(voxel_sizes(src[key]))
            d = job.out(name)
            files[key] = "written" if ch else _place(src[key], d, s.link and src[key] not in unzipped
                                                    and not downloaded(src[key]),
                                                    uploaded(project, src[key]) or downloaded(src[key]))
            if ch:
                _write(d, x, apix, origin)
            return x

        def other(key, name, is_mask=False):
            """A half map or the mask onto the map's grid (resampled where it is on another one)."""
            x, ap_hdr, ox = _header(src[key])
            # the map's box with no pixel size of its own, or the pixel size given for the map: the map's
            ap_x = apix if (x.shape == shape0 and (s.apix or ap_hdr <= 0)) or ap_hdr <= 0 else ap_hdr
            if is_mask:
                return _mask_other(key, name, x, ap_x, ap_hdr, ox)
            # a box of its own whose header origin differs from the map's: the map is a part of it
            cut = _cut_to(x, ox, origin, apix, n) if (x.shape != shape0 and abs(ap_x - apix) <= 1e-4 * apix and np.any(
                np.abs(origin0 - np.asarray(ox, float)) > 0.5 * apix)) else None
            if cut is not None:             # the map was cut out of the half maps' box (the EMDB's cropped maps)
                warnings.append(f"{key} ({x.shape[2]} x {x.shape[1]} x {x.shape[0]} px) cut to the map's box at the "
                                f"map's origin")
                x, pad_x = cut, True
            else:
                x, _, pad_x = _cube(x, origin, ap_x)
            regrid = x.shape[0] != n or abs(ap_x - apix) > 1e-4 * apix
            if regrid:
                warnings.append(f"{key} ({x.shape[0]} px at {ap_x:.4f} A) " + (
                    "resampled to the map's grid" if abs(ap_x - apix) > 1e-4 * apix else    # same pixels: a centred
                    f"cut to the map's {n} px box about its centre"))                       # window (n // 2 -> n // 2)
                x = resample(x, ap_x, apix, n, dev="cpu")[0].numpy()
            clip = is_mask and (float(x.min()) < 0 or float(x.max()) > 1)
            if clip:
                if float(x.min()) < -1e-3 or float(x.max()) > 1 + 1e-3:
                    warnings.append(f"the mask's values span {x.min():.3g} .. {x.max():.3g}: clipped to 0..1")
                x = np.clip(x, 0, 1)
            if s.invert and not is_mask:
                x = -x
            if s.flip_hand:
                x = flip_hand(x)
            ch = regrid or pad_x or clip or s.flip_hand or (s.invert and not is_mask) \
                or abs(ap_x - ap_hdr) > 1e-6 * apix or mrc_axes_of(src[key]) != (1, 2, 3) \
                or anisotropic(voxel_sizes(src[key]))
            d = job.out(name)
            files[key] = "written" if ch else _place(src[key], d, s.link and src[key] not in unzipped
                                                    and not downloaded(src[key]),
                                                    uploaded(project, src[key]) or downloaded(src[key]))
            if ch:
                _write(d, x, apix, origin)
            return x
        h1 = h2 = mask = None
        if "half1" in src:
            h1, h2 = other("half1", "half1_unfil.mrc"), other("half2", "half2_unfil.mrc")
        if "mask" in src:
            mask = other("mask", "mask.mrc", is_mask=True)
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    if s.link and not s.path:
        warnings.append("link: the downloaded entry's files are kept in the job (the download folder is removed), "
                        "not linked")
    if s.link and "written" in files.values():
        warnings.append("some files had to be written anew (" + ", ".join(k for k, m in files.items() if m == "written")
                        + "): those are copies, not links")
    res, res_src, fsc = (float(s.resolution_a), "given", None) if s.resolution_a else (None, None, None)
    tag = f"{job.name} · " + (f"EMD-{eid_}" if not s.path else os.path.basename(s.path)) + (
        f" · PDB {pdb['pdb_id']}" if pdb else "")
    halves_cc = None
    if h1 is not None:
        halves_cc = halves_agreement(v, h1, h2)
        if halves_cc["mirrored"] > halves_cc["as_is"] + HALVES_MIRROR_MARGIN:
            warnings.append(f"the half maps fit the map better mirrored along z (cc {halves_cc['mirrored']:.2f} vs "
                            f"{halves_cc['as_is']:.2f} as given): they are probably of the other hand (or another "
                            f"reconstruction) - FSC, half-map refinement and their work / free numbers are not valid "
                            f"with them; flip them or import the matching half maps")
            log(f"[importmap] warning: {warnings[-1]}")
        from .maputil import shared_band_scope
        from .refinecore import BAND_KEY
        # (a Live round taken as this map, kept unchanged with its round mark - scheduler.round_job_refusal: its
        # refinement's band, carried; a copy of it, whose files can be others, measures without)
        band = job.params.get("live_" + BAND_KEY) if job.params.get("live_map_round") else None
        band = band if isinstance(band, dict) and band.get("limit_a") else None
        with shared_band_scope(n * apix, band["limit_a"] if band else None):
            fsc = half_map_resolution(h1, h2, apix, mask)
        from .diagnostics import write_fsc
        from .plots3d import fsc_figure
        c = fsc["curves"]
        write_fsc(job.out("fsc.json")[:-5], dict(corrected=c["corrected"], masked=c["masked"], unmasked=c["unmasked"]),
                  n * apix, resolution_a=round(fsc["resolution_a"], 3), main="corrected", title=tag)
        fsc_figure(job.out("fsc.png"), [("corrected, masked", c["corrected"]), ("unmasked", c["unmasked"])],
                   n * apix, apix, tag + (" · automatic mask" if fsc["mask_auto"] else " · its mask"))
        log(f"[importmap] half maps: FSC 0.143 {fsc['resolution_a']:.2f} A (corrected, "
            f"{'automatic mask' if fsc['mask_auto'] else 'its mask'})")
        if res is None:
            res, res_src = fsc["resolution_a"], "half maps, FSC 0.143 (corrected, " + \
                ("automatic mask)" if fsc["mask_auto"] else "its mask)")
    if res is None and pdb and pdb.get("resolution_a"):
        res, res_src = pdb["resolution_a"], f"PDB {pdb['pdb_id']}'s reported resolution"
    from .plots3d import map_views_figure
    map_views_figure(job.out("map_views.png"), [v], ["map"], tag, [mask] if mask is not None else None)
    summ = dict(box=n, apix=round(apix, 5), apix_header=round(ap_h, 5), sym=str(s.sym or "C1").upper(),
                half_maps=h1 is not None, half_maps_cc=halves_cc,
                mask=project.rel(job.find("mask.mrc")) if mask is not None else None,
                source=f"EMD-{eid_}" if not s.path else s.path,
                files=files, hand_flipped=bool(s.flip_hand), inverted=bool(s.invert), map=project.rel(dst),
                warnings=warnings)
    if res is not None:
        summ.update(resolution_a=round(res, 2), resolution_source=res_src)
    if h1 is not None and band:
        summ[BAND_KEY] = band                    # (a refinement from these half maps carries it: refinecore.job_band)
    if pdb:
        summ.update(pdb_id=pdb["pdb_id"], model=pdb["model"])
    if not s.path:
        summ["emdb_id"] = f"EMD-{eid_}"
    if not s.path and not s.invert:
        lv = emdb_contour(eid_)
        if lv is not None:
            summ["emdb_contour"] = lv                # the authors' recommended level (atom inclusion of a model)
    if fsc is not None:
        summ.update(resolution_fsc_a=round(fsc["resolution_a"], 2), resolution_fsc05_a=round(fsc["resolution_05_a"], 2))
    d = os.path.dirname(job.out("map_views.png"))
    summ["figures"] = sorted(f for f in os.listdir(d) if f.endswith(".png") and ".light." not in f)
    summ["seconds"] = round(time.time() - t0, 1)
    for w in warnings:
        log(f"[importmap] warning: {w}")
    log(f"[importmap] {job.name}: {n} px at {apix:.4f} A/px, {summ['sym']}"
        + (f", {res:.2f} A ({res_src})" if res is not None else ", resolution unknown")
        + f"; files {', '.join(f'{k} {m}' for k, m in files.items())}")
    from .validation import not_assessed
    not_assessed(summ, "An imported map: how its half sets were made and kept apart is not known here, so its FSC has "
                       "not been checked for independence.")
    project.set_status(job, "finished", summ)
    return summ


def key(s: dict) -> str:
    """The job list's key numbers: the resolution first (the dashboard reads the first "x Å" as the resolution, so the
    pixel size is written without the unit)."""
    if not s.get("box"):
        return ""
    return ((f"{s['resolution_a']} Å · " if s.get("resolution_a") else "") + f"box {s['box']} · pixel {s.get('apix', 0):.3f}"
            + (" · halves" if s.get("half_maps") else "") + (" · mask" if s.get("mask") else "")
            + (f" · model {s['pdb_id']}" if s.get("model") else "")
            + warn_mark(s))


def spec():
    """The ImportMap entry of jobs.registry()."""
    from .jobspec import JobSpec
    return JobSpec("ImportMap", "a 3D map from a file, the EMDB or a PDB entry (with its model; optional half maps "
                   "and mask) as a job: usable wherever a map is taken", ImportMapSettings, (), import_map_job, run_import_map, key=key,
                   figures=("map_views.png", "fsc.png"))
