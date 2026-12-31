# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tilt series in the project: SerialEM .mdoc and RELION 5 tomography STAR in and out, the tilt-series data model,
the geometry convention, and the TomoImport job (alignments of other programs: tomo_external.py).

Data model (every tomography job writes its own copy, with the columns it adds; later jobs read their input's):

    jobs/NNN_tomo.../tilt_series.json   one entry per tilt series: name, optics, pixel sizes, hand, nominal tilt axis,
                                        dose, micrograph shape, flags (ctf, aligned), per-tilt file lists in row order
                                        (movie, micrograph, even, odd) and job results (tomograms); paths
                                        relative to the project inside it, else absolute as the dashboard's
                                        machine sees them (stored_series; older files: absolute) - read them
                                        through Project.abs (TiltSeriesSet.file / tilt_files / series_file), which
                                        on a cluster node applies the lane's path_map (lanepaths.py)
    jobs/NNN_tomo.../tilts/             tables.ShardedTable, one row per tilt, grouped by tilt series (its "movie"
                                        key is the series index `ts`), acquisition (dose) order within a series

tilts columns: tilt_uid (int64, the same tilt in every job: hash of series name, mdoc ZValue and nominal angle),
z_value, order (acquisition index), tilt_deg (nominal stage tilt), axis_deg (nominal tilt axis), pre_exposure and
dose (e/Å^2), frames, defocus_nominal_um, enabled, has_movie; after CTF: defocus_u, defocus_v, defocus_angle (Å, deg,
RELION convention), ctf_fit_res_a, ctf_score, drift_a, ctf_scale (rlnCtfScalefactor, if imported); after alignment: x_tilt, y_tilt, z_rot (deg), x_shift_a,
y_shift_a (Å), resid_a (mean landmark residual of the tilt). Particles of later phases go in a table of the same
kind keyed by `ts` (3D centred coordinates in Å, the tilt rows they are seen in by tilt_uid).

Geometry (RELION 5, verified by rebuilding RELION's TS_01 tomogram from its own alignment, tomo_reconstruct): a
point X (Å from the tomogram centre) is seen in tilt t at x = [Rz(ZRot) Ry(YTilt) Rx(XTilt) X]_xy + (XShiftAngst,
YShiftAngst), Å from the image centre (pixel n // 2, as RELION 5; x = column, y = row of the stored image), right-handed active
rotations. IMOD's .xf shifts relate as shift = -A^T d * pixel size (A, d: the .xf matrix and shift).
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import datetime as _dt
import glob
import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import ClassVar, TYPE_CHECKING

import numpy as np
import pandas as pd

from .jobspec import params_of, settings_of
from .project import Job, Project, logged, stored_path
from .tables import ShardedTable
from .tomo_io_series import (_beside, _concat, _dose_symmetric_order, _float, _generations, _jsonable, _mdoc_time,
    _movie_other_ext, _stack_paths, ALIGN_COLUMNS, CTF_AT_IMAGE, CTF_AT_MODEL, CTF_COLUMNS, ctf_origin_offset,
    FILE_KINDS, mdoc_movie_apix, MOVIE_EXTS, movie_width, parse_mdoc, PATH_KEYS, project_points, rot, series_file,
    series_from_mdoc, series_from_stack, STACK_EXTS, stored_series, TILT_COLUMNS, tilt_matrices, tilt_series_name,
    tilt_uids, TiltSeriesSet, TLT_EXTS, unsafe_series_name)  # noqa: F401
from .tomo_io_star import (_angle_frames, _CelerisSources, _frame_turns, _in_a_project, _is_old_star_import,
    _job_of_path, _MARK_TEXT, _OLD_IMPORTS, _path_keys, _project_root, _relion_root, _row_uids, _series_model,
    _series_side_a, _star_side_a, ANGLE_FRAMES, angle_import_note, ANGLE_MARK, angle_mark_lines, astig_same,
    CTF_ANGLE_MODEL, CTF_ANGLE_READ, CTF_ANGLE_READERS, extraction_angle_warning, image_frame_angles, note_angles,
    old_import_warning, old_star_import_turns, PARENT_KEYS, ProjectFiles, read_relion_tilt_series, star_angle_frames,
    star_angle_mark, strip_fitted, strip_frame_turns, tilts_parent, write_relion_tilt_series)  # noqa: F401

if TYPE_CHECKING:
    import torch


# --------------------------------------------------------------------------------------------- TomoImport job
@dataclass
class TomoImportSettings:
    VERSION: ClassVar[int] = 4          # 2: alignment_dose, and dose_per_tilt on an earlier tilt-series job (migrate);
                                        # 3: alignment_grid_nodes (earlier jobs: 3 x 3); 4: ctf_angle_frame (earlier
                                        # jobs: legacy, the star's angles as written and not recorded)
    mdoc: str = ""                      # the tilt series' SerialEM .mdoc files: a folder (every .mdoc in it) or a
                                        # pattern such as /data/mdoc/TS_*.mdoc
    frames: str = ""                    # folder of the tilt movies named in the mdocs' SubFramePath (default: next
                                        # to the mdocs, or their frames/ sibling); missing movies are listed
    star: str = ""                      # instead of mdocs: a RELION 5 tilt_series.star (Import, MotionCorr, CtfFind,
                                        # ExcludeTiltImages, AlignTiltSeries...): its micrographs, CTF and
                                        # alignment come along, so any later step can start from it
    stacks: str = ""                    # instead of mdocs: tilt stacks (IMOD .st / .mrc / .mrcs, one tilt per slice), a
                                        # folder or a pattern, each with its tilt angles beside it (.rawtlt / .tlt; dose
                                        # order from a .order file or an mdoc beside it, else dose-symmetric from 0 deg)
    names: tuple[str, ...] = ()         # only these tilt series (e.g. TS_01); empty: all
    apix: float = 0.0                   # movie pixel size (Å); 0: from the RELION star, or from the mdoc - its
                                        # PixelSpacing is that of SerialEM's saved (binned) image, so PixelSpacing /
                                        # Binning scaled to the movies' frame width (mdoc_movie_apix; the summary says)
    dose_per_tilt: float = 0.0          # e/Å^2 per tilt image; 0: the mdoc's ExposureDose (on an earlier tilt-series
                                        # job, `tilts`: 0 keeps its pre-exposures, > 0 sets them again in acquisition
                                        # order); given, it wins over an alignment's dose
    tilt_axis_deg: float | None = None  # nominal tilt-axis angle (deg, image x axis counter-clockwise to the axis,
                                        # RELION / IMOD convention); empty: the mdoc's
    hand: int = -1                      # RELION rlnTomoHand: -1 or 1, how defocus changes with height (sample
                                        # dependent; -1 for the RELION 5 tutorial data, Krios + K2)
    kv: float = 300.0                   # acceleration voltage (kV); an mdoc that states another Voltage is refused
    cs_mm: float = 2.7                  # spherical aberration (mm)
    amp_contrast: float = 0.1           # amplitude contrast
    exclude: tuple[str, ...] = ()       # tilts left out (disabled), as "TS_01:39" (series:ZValue) or ZValue for all
    alignments: str = ""                # tilt-series alignments made by another program, matched to the series by
                                        # name: a folder (searched recursively) or a pattern of AreTomo .aln, IMOD .xf
                                        # (with .tlt / .xtilt / tilt.com beside it) or Warp .xml / .tomostar files
                                        # (tomo_external.py); the series are then aligned as imported
    alignment_format: str = "auto"      # auto (by extension) / aretomo / imod / warp
    alignment_apix: float = 0.0         # pixel size (Å) of the images the alignment was made on; 0: from the
                                        # alignment's image size (AreTomo RawSize, IMOD tilt.com FULLIMAGE) against the
                                        # tilt images, else the tilt images' own
    alignment_dose: str = "auto"        # auto: each tilt's pre-exposure from the alignment when its file has one
                                        # (Warp .xml Dose, .tomostar wrpDose) and dose_per_tilt is 0; keep: the series'
                                        # own (jobs made before this setting)
    alignment_grids: str = "off"        # Warp's local model (GridMovement, GridVolumeWarp): "image" = fitted as a
                                        # per-tilt image warp (tomo_external.grid_fields; GridAngle has no equivalent
                                        # here), "off" = global alignment only
    alignment_grid_nodes: str = "auto"  # that warp's control grid, nodes along x x y: auto = M's own GridMovement
                                        # size (6 x 4 on the reference tube set; at most 8 per axis), or e.g. "3x3";
                                        # on the tube set at the particles M's 3.42 A rms displacement leaves 1.92 A
                                        # with 3 x 3 and 1.24 A with 6 x 4
    alignment_volume_a: str = ""        # "x,y,z" Å of the Warp tomogram (WarpTools' tomo_dimensions x pixel size),
                                        # for GridVolumeWarp's coordinates (warp-blackbox-spec 1, 3.3); empty: no
                                        # volume warp (an .xml's VolumeDimensionsAngstrom is not it: WarpTools ignores it)
    ctf_angle_frame: str = "auto"       # frame of a RELION star's astigmatism angles (rlnDefocusAngle): auto = the
                                        # image frame, RELION's, except where the star says otherwise (the mark
                                        # Celeris writes) or, for a star without the mark, tilts whose tilt images
                                        # and astigmatism are those of a Celeris tilt-motion job of the version that
                                        # stored strip fits in the CTF strip's frame (they are turned by the tilt
                                        # axis they were fitted along); image = as written; strip = as auto, and the
                                        # other tilts taken as such strip fits too (turned by the star's tilt axis
                                        # where the strip rule fitted them on a strip: tomo_io.strip_fitted;
                                        # not the tilts a Celeris job holds with another astigmatism); legacy = as
                                        # written and not recorded as image frame (jobs made before this setting:
                                        # their readers warn where the angles are such strip fits)

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        p = dict(params)
        if from_version < 2:                  # made before alignment_dose: the series' own pre-exposures, and a
            p.setdefault("alignment_dose", "keep")     # dose_per_tilt given with `tilts` was not used
            if p.get("tilts") not in (None, "", 0):
                p["dose_per_tilt"] = 0.0
        if from_version < 3:                  # made before alignment_grid_nodes: the 3 x 3 warp they were made with
            p.setdefault("alignment_grid_nodes", "3x3")
        if from_version < 4:                  # made before ctf_angle_frame: a star's angles as written, unrecorded
            p.setdefault("ctf_angle_frame", "legacy")   # (image would record them as image frame: a rerun or a
                                                        # restart in place silenced the readers' warnings)
        return p


def _mdoc_paths(spec: str) -> list[str]:
    from .moviejobs import _wsl
    p = _wsl(spec)
    if os.path.isdir(p):
        out = sorted(glob.glob(os.path.join(p, "*.mdoc")))
    else:
        out = sorted(glob.glob(p, recursive=True))
    if not out:
        raise ValueError(f"no .mdoc files at {spec}")
    return out


def tilt_series_mdocs(paths: list[str]) -> list[str]:
    """The .mdocs of a folder that are tilt series, one per series. A PACEtomo session folder also holds one-image
    previews (*_tgt_001.mrc.mdoc, *_view) and each series twice (x_ts_001 sorted by tilt, x_ts_001_unsorted): the
    previews are not series, and of mdocs naming the same movies the first in name order stays. Names asked for
    explicitly (TomoImport names) bypass this."""
    out, seen = [], set()
    for p in paths:
        secs = parse_mdoc(p)["sections"]
        if len(secs) < 3:
            continue
        subs = frozenset(re.split(r"[\\/]", s["SubFramePath"])[-1] for s in secs if s.get("SubFramePath"))
        if subs and subs in seen:
            continue
        seen.add(subs)
        out.append(p)
    return out or paths


_MDOC_MOVIES: dict = {}        # path -> ((mtime_ns, size), movie names, sections): a Live poll parses each .mdoc once


def mdoc_movies(path: str) -> tuple[frozenset, int]:
    """(the movie file names an .mdoc's sections name, its number of sections); read again only when the file
    changed. Raises what parse_mdoc raises."""
    st = os.stat(path)
    key = (st.st_mtime_ns, st.st_size)
    hit = _MDOC_MOVIES.get(path)
    if hit is None or hit[0] != key:
        secs = parse_mdoc(path)["sections"]
        subs = frozenset(re.split(r"[\\/]", x["SubFramePath"])[-1] for x in secs if x.get("SubFramePath"))
        hit = _MDOC_MOVIES[path] = (key, subs, len(secs))
    return hit[1], hit[2]


def repeated_mdocs(paths: list[str], known=()) -> dict:
    """{path: the series it repeats} for the .mdocs of a growing folder (a Live session) that name movies of another
    series: a PACEtomo session writes each series twice (x_ts_001 and x_ts_001_unsorted, the same movies - two
    different series never share one). The series already taken in (`known` names) stay, then the first in name
    order, as tilt_series_mdocs keeps them for a batch import; while both files grow one may be a tilt ahead, so
    sharing any movie counts. An unreadable .mdoc repeats nothing."""
    known = set(known)
    owner, out = {}, {}
    order = sorted(paths, key=lambda p: (tilt_series_name(p) not in known, p))
    for p in order:
        name = tilt_series_name(p)
        try:
            subs, _ = mdoc_movies(p)
        except (OSError, ValueError):
            continue
        first = next((owner[m] for m in sorted(subs) if m in owner), None)
        if first is not None and first != name and name not in known:
            out[p] = first
            continue
        for m in subs:
            owner.setdefault(m, name)
    return out


def series_left_out(name: str, patterns) -> bool:
    """A whole tilt series the user leaves out (exclude_series of TomoAlign / TomoReconstruct / TomoPick): its name or
    a shell pattern of names (TS_04*, NAV_19?) among `patterns` (a list, or one comma / space separated string)."""
    import fnmatch
    if isinstance(patterns, str):
        patterns = patterns.replace(",", " ").split()
    return any(fnmatch.fnmatchcase(name, str(p).strip()) for p in patterns or () if str(p).strip())


def _apply_exclude(ts_set: TiltSeriesSet, exclude) -> int:
    n = 0
    for e in exclude or ():
        e = str(e).strip()
        name, _, zv = e.rpartition(":")
        for i, s in enumerate(ts_set.series):
            if name and s["name"] != name:
                continue
            r = ts_set.rows(i)
            hit = r[np.asarray(ts_set.tilts["z_value"])[r] == int(zv)]
            ts_set.tilts["enabled"][hit] = False
            n += len(hit)
    return n


def _widen_tilt(src: torch.Tensor, dev: torch.device) -> torch.Tensor:
    """Upload native FP16 pixels once and expand them into their FP32 buffer."""
    import torch

    from . import gpu
    if not gpu.uses_cuda(dev) or src.numel() <= 128 * 1024:
        return src.to(dev).float()
    image = torch.empty(src.shape, device=dev, dtype=torch.float32)
    dst = image.view(-1)
    packed = dst.view(torch.float16)[dst.numel():]
    packed.copy_(src.view(-1))
    # The packed pixels occupy the second half of the remaining bytes.
    # Expanding floor(n/2) pixels writes only into the free first half,
    # leaving that invariant true even for odd lengths. Clone just the
    # final <= 256 KiB to finish without any overlapping copies.
    while dst.numel() > 128 * 1024:
        count = dst.numel() // 2
        dst[:count].copy_(packed[:count])
        dst, packed = dst[count:], packed[count:]
    dst.copy_(packed.clone())
    return image


def read_tilt_movie(path: str | Path, flip_y: bool) -> np.ndarray:
    """One movie as a frame stack in the tilt image convention."""
    from . import preprocess
    fr = preprocess.read_movie(path)
    if fr.ndim not in (2, 3) or not fr.size or fr.dtype == object:
        raise ValueError("no image data")
    if fr.ndim == 2:
        fr = fr[None]
    return np.ascontiguousarray(fr[:, ::-1]) if flip_y else fr


class TiltMovies:
    """One reader per series worker, with at most two future movies retained."""
    def __init__(self, flip_y: bool) -> None:
        from concurrent.futures import ThreadPoolExecutor
        self.flip = flip_y
        self.pool = ThreadPoolExecutor(1)
        self.futs = {}

    def prefetch(self, path: str | Path) -> None:
        if path and path not in self.futs and len(self.futs) < 2:
            self.futs[path] = self.pool.submit(read_tilt_movie, path, self.flip)

    def discard(self, path: str | Path) -> None:
        future = self.futs.pop(path, None)
        if future is not None:
            future.cancel()

    def frames(self, path: str | Path, ahead: Sequence[str | Path] = ()) -> np.ndarray:
        future = self.futs.pop(path, None) or self.pool.submit(read_tilt_movie, path, self.flip)
        for p in ahead:
            self.prefetch(p)
        return future.result()

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.futs.clear()


def read_tilt_image(path: str | Path, device: torch.device | str | None = None) -> np.ndarray | torch.Tensor:
    """Read one tilt as FP32. Convert native MRC mode 12 on the destination."""
    import mrcfile
    import torch

    dev = torch.device("cpu") if device is None else torch.device(device)
    try:
        with mrcfile.mmap(path, permissive=True) as m:
            a = m.data
            if isinstance(a, np.memmap) and a.ndim == 2 and a.dtype == np.float16 and a.flags.c_contiguous:
                # Private pages let torch borrow a writable view without
                # opening the source for writing. Transfer the stored bytes
                # before widening on the GPU. CPU conversion uses torch SIMD.
                view = np.memmap(path, mode="c", offset=a.offset, dtype=a.dtype, shape=a.shape)
                image = _widen_tilt(torch.from_numpy(view), dev)
                return image.numpy() if device is None else image
    except (OSError, ValueError, OverflowError):
        pass
    with mrcfile.open(path, permissive=True) as m:
        a = np.asarray(m.data, np.float32)
        return a if device is None else torch.tensor(a, device=dev)


def read_tilt_series(s: TomoImportSettings, project=None) -> TiltSeriesSet:
    """The tilt series a TomoImport job's settings name (mdocs or a RELION star). A star's astigmatism angles are put
    in the image frame by ctf_angle_frame (star_angle_frames; project: the importing one, the jobs of other Celeris
    projects are read from their files), what was done in the set's attribute star_angles."""
    from .moviejobs import _wsl
    names = tuple(str(n) for n in s.names)
    angles = None
    if s.star:
        parts = read_relion_tilt_series(_wsl(s.star), names)
        angles = star_angle_frames(project, _wsl(s.star), parts, getattr(s, "ctf_angle_frame", "legacy"))
        for ser, cols in parts:
            if s.apix:
                ser["apix"] = s.apix
            if s.tilt_axis_deg is not None:
                cols["axis_deg"] = np.full(len(cols["axis_deg"]), s.tilt_axis_deg)
                ser["axis_deg"] = float(s.tilt_axis_deg)
    elif s.mdoc:
        parts = []
        paths = [p for p in _mdoc_paths(s.mdoc) if not names or tilt_series_name(p) in names]
        for p in paths if names else tilt_series_mdocs(paths):
            parts.append(series_from_mdoc(p, _wsl(s.frames) if s.frames else "", s.dose_per_tilt, s.tilt_axis_deg,
                                          s.apix, s.kv, s.cs_mm, s.amp_contrast, s.hand))
        if not parts:
            raise ValueError(f"no tilt series at {s.mdoc}" + (f" named {', '.join(names)}" if names else ""))
    elif s.stacks:
        parts = [series_from_stack(p, "", s.dose_per_tilt, s.tilt_axis_deg, s.apix, s.kv, s.cs_mm, s.amp_contrast,
                                   s.hand) for p in _stack_paths(s.stacks) if not names or tilt_series_name(p) in names]
        if not parts:
            raise ValueError(f"no tilt stacks at {s.stacks}" + (f" named {', '.join(names)}" if names else ""))
    else:
        raise ValueError("TomoImport: give the mdoc files, tilt stacks or a RELION 5 tilt_series.star")
    bad = [why for why in (unsafe_series_name(ser["name"]) for ser, _ in parts) if why]
    if bad:
        raise ValueError("; ".join(bad))
    # what no later step can do without: read as 0 / NaN they failed late (motion correction on a 0 A grid, NaN tilt
    # matrices in TomoAlign / TomoReconstruct) or ran wrongly (NaN template weights in TomoPick: no picks)
    for what, miss, fix in (
            ("pixel size", [ser["name"] for ser, _ in parts if not (np.isfinite(float(ser.get("apix") or 0))
                                                                    and float(ser.get("apix") or 0) > 0)],
             "set the movie pixel size (apix)"),
            ("tilt angle of every tilt", [ser["name"] for ser, c in parts if not np.isfinite(c["tilt_deg"]).all()],
             "the mdoc's TiltAngle / the star's rlnTomoNominalStageTiltAngle"),
            ("tilt axis angle", [ser["name"] for ser, c in parts if not np.isfinite(float(ser.get("axis_deg", np.nan)))],
             "set the tilt axis angle (tilt_axis_deg)")):
        if miss:
            raise ValueError(f"{len(miss)} tilt series have no {what} ({', '.join(miss[:5])}"
                             f"{' ...' if len(miss) > 5 else ''}): {fix}")
    ts_set = _concat(parts)
    _apply_exclude(ts_set, s.exclude)
    ts_set.star_angles = angles
    return ts_set


ALIGNMENT_FORMATS = ("auto", "aretomo", "imod", "warp")


def imported_series(project: Project, s: TomoImportSettings, tilts=None, log=print) -> tuple[TiltSeriesSet, dict]:
    """The tilt series of a TomoImport: read from its files, or (tilts: an earlier TomoImport / TomoMotionCtf) that
    job's, then the alignments of another program applied when `alignments` names them. (set, alignment summary)."""
    if s.alignment_format not in ALIGNMENT_FORMATS:
        raise ValueError(f"alignment_format must be one of {', '.join(ALIGNMENT_FORMATS)}, not {s.alignment_format!r}")
    if tilts is not None:
        if s.mdoc or s.star or s.stacks:
            raise ValueError("TomoImport: give either tilt series to import (mdoc, stacks, star) or an earlier tilt-"
                             "series job, not both")
        if not s.alignments:
            raise ValueError("TomoImport on an earlier tilt-series job: alignments is required (the alignment files of another "
                             "program for these tilt series)")
        ts_set = TiltSeriesSet.load(project, tilts)
        names = tuple(str(n) for n in s.names)
        if names:
            keep = [i for i, x in enumerate(ts_set.series) if x["name"] in names]
            if not keep:
                raise ValueError(f"no tilt series named {', '.join(names)} in {project.job(tilts).name}")
            ts_set = _subset(ts_set, keep)
        _apply_exclude(ts_set, s.exclude)
        if s.dose_per_tilt > 0:
            set_dose_per_tilt(ts_set, float(s.dose_per_tilt))
    else:
        if getattr(s, "ctf_angle_frame", "legacy") not in ANGLE_FRAMES + ("legacy",):
            raise ValueError(f"ctf_angle_frame must be one of {', '.join(ANGLE_FRAMES)}, not {s.ctf_angle_frame!r}")
        ts_set = read_tilt_series(s, project)
        note = angle_import_note(ts_set.star_angles)
        if note:
            log(note)
        for w in (ts_set.star_angles or {}).get("warnings") or ():
            log(f"warning: {w}")
    if s.alignment_dose not in ("auto", "keep"):
        raise ValueError(f"alignment_dose must be auto or keep, not {s.alignment_dose!r}")
    if not s.alignments:
        return ts_set, {}
    from .moviejobs import _wsl
    from .tomo_external import apply_alignments
    dose = "alignment" if s.alignment_dose == "auto" and not s.dose_per_tilt > 0 else "keep"
    if s.alignment_grids not in ("off", "image"):
        raise ValueError(f"alignment_grids must be off or image, not {s.alignment_grids!r}")
    if s.alignment_grids == "image" and str(s.alignment_grid_nodes).strip().lower() not in ("auto", ""):
        from .tomo_warp import parse_dims
        parse_dims(s.alignment_grid_nodes)                  # (refused before anything is read)
    va = None
    if str(s.alignment_volume_a).strip():
        try:
            va = [float(v) for v in str(s.alignment_volume_a).replace(" ", "").split(",")]
        except ValueError:
            va = []
        if len(va) != 3 or min(va) <= 0:
            raise ValueError(f"alignment_volume_a: three sizes in Å, x,y,z (not {s.alignment_volume_a!r})")
    return ts_set, apply_alignments(project, ts_set, _wsl(s.alignments), s.alignment_format, s.alignment_apix, log,
                                    dose=dose, grids=s.alignment_grids, volume_a=va,
                                    grid_nodes_spec=s.alignment_grid_nodes)


def set_dose_per_tilt(ts_set: TiltSeriesSet, dose: float) -> None:
    """Every tilt's dose `dose` (e/Å^2) and pre-exposure = dose x the tilts taken before it (acquisition order, the
    disabled ones too: they were exposed), as an mdoc import with dose_per_tilt."""
    for i, ser in enumerate(ts_set.series):
        r = ts_set.rows(i)
        rank = np.empty(len(r), np.int64)
        rank[np.argsort(np.asarray(ts_set.tilts["order"])[r], kind="stable")] = np.arange(len(r))
        ts_set.tilts["pre_exposure"][r] = rank * dose
        ts_set.tilts["dose"][r] = dose
        ser["dose_per_tilt"] = dose


def _subset(ts_set: TiltSeriesSet, keep: list[int]) -> TiltSeriesSet:
    rows = np.concatenate([ts_set.rows(i) for i in keep])
    tilts = {k: np.asarray(v)[rows] for k, v in ts_set.tilts.items()}
    new = np.empty(len(ts_set.series), np.int32)
    new[keep] = np.arange(len(keep))
    tilts["ts"] = new[tilts["ts"]]
    return TiltSeriesSet([dict(ts_set.series[i], ts=n) for n, i in enumerate(keep)], tilts)


def tomo_import_job(project: Project, tilts=None, s: TomoImportSettings | None = None, label: str = "") -> Job:
    """Reads the tilt series at once (nothing to queue): the job is finished when made. tilts: an earlier TomoImport /
    TomoMotionCtf whose series get the alignments of another program (settings alignments)."""
    from .tomojobs import ensure_types
    ensure_types()
    if isinstance(tilts, TomoImportSettings):           # (project, settings, label)
        tilts, s, label = None, tilts, (s if isinstance(s, str) else label)
    s = s or TomoImportSettings()
    from .jobspec import refuse
    if int(s.hand) not in (-1, 1):                  # (used as the sign of defocus with depth: 0 or 5 ran wrongly)
        refuse(f"hand {s.hand}: -1 or 1 (RELION's rlnTomoHand)")
    src = project.job(tilts) if tilts not in (None, "", 0) else None
    said = []
    ts_set, al = imported_series(project, s, src.id if src else None, log=said.append)
    first = ts_set.series[0]["name"]
    tag = first if len(ts_set) == 1 else f"{len(ts_set)}ts"
    if al:
        tag += "_aligned"
    j = project.new_job("TomoImport", dict(params_of(s), tilts=src.id if src else None), [src] if src else [],
                        label or tag)
    ts_set.save(j)
    if al:
        project.update_params(j, alignment_formats=sorted({a["format"] for a in al["series"]}))
    summ = import_summary(ts_set, al)
    said += _legacy_warnings(project, j, ts_set, summ)
    if said:                                        # (made, not run: the run log gets what a run would have said)
        from .project import log_stamp
        os.makedirs(j.path, exist_ok=True)
        with open(j.log_path, "a", encoding="utf-8") as f:
            for m in said:
                f.write(f"{log_stamp()} {m}\n")
    project.set_status(j, "finished", summ)
    return j


def _legacy_warnings(project: Project, job, ts_set: TiltSeriesSet, summ: dict) -> list[str]:
    """A legacy star import (_is_old_star_import: made before ctf_angle_frame, run again or restarted in place):
    the warning its readers give (old_import_warning) on the tilts its star's frame would turn now, added to its
    summary; the lines for its run log."""
    j = project.job(job)
    if not _is_old_star_import(j):
        return []
    try:
        flags = old_star_import_turns(project, j, ts_set)
    except Exception:                               # noqa: BLE001 - a warning only
        return []
    if not flags:
        return []
    names = np.array([x["name"] for x in ts_set.series], object)[np.asarray(ts_set.tilts["ts"], np.int64)]
    per = {}
    for nm, u in zip(names.tolist(), _row_uids(ts_set).tolist()):
        if int(u) in flags:
            per[nm] = per.get(nm, 0) + 1
    w = old_import_warning(j.name, per)
    summ["warnings"] = list(dict.fromkeys(list(summ.get("warnings") or []) + [w]))
    return [f"warning: {w}"]


def import_summary(ts_set: TiltSeriesSet, alignments: dict | None = None) -> dict:
    t = ts_set.tilts
    has = np.asarray(t["has_movie"], bool)
    missing = int((~has).sum())
    # a tilt without its movie is a problem only without an imported tilt image either: a RELION MotionCorr / CtfFind /
    # AlignTiltSeries / Tomograms star names movies that are often not copied along, and its micrographs are what the
    # later jobs use (every aligned import of the RELION tutorial read "203 of 203 tilt movies were not found")
    no_image = 0
    for i, x in enumerate(ts_set.series):
        mics = (x.get("files") or {}).get("micrograph") or []
        h = has[ts_set.rows(i)]
        for k in range(len(h)):
            if not h[k] and not (k < len(mics) and mics[k] and os.path.isfile(str(mics[k]))):
                no_image += 1
    warn = []
    stacks = sum(1 for x in ts_set.series if x.get("stack"))
    if stacks:
        warn.append(f"{stacks} tilt series have no movies: their SerialEM image stacks are used as the tilt images (no "
                    "motion correction, no even / odd halves)")
    elif no_image:
        warn.append(f"{no_image} of {len(t['ts'])} tilts have neither their movie nor an imported tilt image (motion "
                    "correction needs the movies; imported micrographs are used where there are)")
    froms = sorted({x.get("apix_from", "") for x in ts_set.series if x.get("apix_from") and x["apix_from"] != "given"})
    apix = sorted({round(float(x.get("apix", 0)), 4) for x in ts_set.series})
    if froms:
        warn.append(f"movie pixel size {', '.join(f'{a:g}' for a in apix)} Å not given: from the {'; '.join(froms)} - "
                    "check it, or set Movie pixel size")
    if alignments and alignments.get("without_alignment"):
        miss = alignments["without_alignment"]
        warn.append(f"{len(miss)} tilt series have no alignment file and stay unaligned: {', '.join(miss[:10])}"
                    + (" ..." if len(miss) > 10 else ""))
    by_z = [x["name"] for x in ts_set.series if x.get("order_from") == "ZValue" and x.get("order_by_angle")]
    if by_z:
        warn.append(f"{len(by_z)} tilt series ({', '.join(by_z[:5])}{' ...' if len(by_z) > 5 else ''}): the .mdoc has "
                    "no DateTime in every section, so the acquisition order is its ZValue order, and that order is "
                    "sorted by tilt angle - right for a series collected in one sweep, wrong for a dose-symmetric or "
                    "bidirectional one whose stack was sorted afterwards (every pre-exposure, and with it the dose "
                    "weighting, would be wrong): check how it was collected")
    unmatched = [x["name"] for x in ts_set.series if x.get("order_unmatched")]
    if unmatched:
        warn.append(f"{len(unmatched)} tilt series ({', '.join(unmatched[:5])}{' ...' if len(unmatched) > 5 else ''}): "
                    "the .order file beside the stack lists other tilt angles than the stack's .tlt / .rawtlt, so it "
                    "was not used and the acquisition order was taken from "
                    + ("an mdoc beside it" if all(x.get("order_from") == "mdoc DateTime" for x in ts_set.series
                                                 if x.get("order_unmatched")) else "the dose-symmetric order from 0°")
                    + " (every pre-exposure, and with it the dose weighting, follows it): check the .order file")
    guessed = [x["name"] for x in ts_set.series if x.get("order_from") == "dose-symmetric guess"
               and not x.get("order_unmatched")]
    if guessed:
        warn.append(f"{len(guessed)} tilt series ({', '.join(guessed[:5])}{' ...' if len(guessed) > 5 else ''}): no "
                    ".order file or mdoc beside the stack records the acquisition order, so a dose-symmetric order "
                    "from 0° is assumed (every pre-exposure, and with it the dose weighting, follows it): give a "
                    ".order file if the series was collected otherwise")
    for a in (alignments or {}).get("series", []):
        if a["matched"] < a["tilts"]:
            warn.append(f"{a['name']}: {a['tilts'] - a['matched']} of {a['tilts']} tilts are not in its alignment "
                        "file and are left out")
    warn += list((alignments or {}).get("warnings") or [])
    extra = dict(alignments=(alignments or {}).get("series", [])) if alignments else {}
    ang = getattr(ts_set, "star_angles", None)
    if ang and ang.get("series"):                   # (star_angle_frames: what was done to the star's angles)
        extra["ctf_angle_frame"] = dict(mode=ang["mode"], turned=ang["turned"], jobs=ang["jobs"],
                                        series=dict(list(ang["series"].items())[:50]), note=angle_import_note(ang))
        warn += list(ang.get("warnings") or [])
    return dict(**extra, tilt_series=len(ts_set), tilts=int(len(t["ts"])), enabled=int(np.asarray(t["enabled"]).sum()),
                apix=apix[0] if len(apix) == 1 else apix,
                movies=int(len(t["ts"]) - missing), without_image=no_image, stacks=stacks, names=[s["name"] for s in ts_set.series][:50],
                micrographs=bool(all("micrograph" in s.get("files", {}) for s in ts_set.series)),
                ctf=bool(all(s.get("ctf") for s in ts_set.series)),
                aligned=bool(all(s.get("aligned") for s in ts_set.series)),
                tilt_range=[float(np.nanmin(t["tilt_deg"])), float(np.nanmax(t["tilt_deg"]))], warnings=warn)


@logged
def run_tomo_import(project: Project, job, log=print) -> dict:
    """Import jobs are finished when made; running one again re-reads its source."""
    job = project.job(job)
    ts_set, al = imported_series(project, settings_of(job, TomoImportSettings), job.params.get("tilts"), log)
    ts_set.save(job)
    if al:
        project.update_params(job, alignment_formats=sorted({a["format"] for a in al["series"]}))
    summ = import_summary(ts_set, al)
    for m in _legacy_warnings(project, job, ts_set, summ):
        log(m)
    project.set_status(job, "finished", summ)
    return summ
