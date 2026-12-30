# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tilt series in the project (celeris.tomo_io), the series: the geometry convention, the tilt-series data model
(TiltSeriesSet), SerialEM .mdoc and tilt stacks in, and where a fitted defocus is. Moved from celeris/tomo_io.py
(pure move); celeris.tomo_io re-exports every name.
"""
from __future__ import annotations

import datetime as _dt
import glob
import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import pathmap
from .project import Job, Project, stored_path
from .tables import ShardedTable


TILT_COLUMNS = dict(tilt_uid=np.int64, z_value=np.int16, order=np.int16, tilt_deg=np.float32, axis_deg=np.float32,
                    pre_exposure=np.float32, dose=np.float32, frames=np.int16, defocus_nominal_um=np.float32,
                    enabled=bool, has_movie=bool, warp_n=np.int32, warp_m=np.int32)   # (warp: 0 = none, never NaN)
CTF_COLUMNS = ("defocus_u", "defocus_v", "defocus_angle", "ctf_fit_res_a")
ALIGN_COLUMNS = ("x_tilt", "y_tilt", "z_rot", "x_shift_a", "y_shift_a")
FILE_KINDS = ("movie", "micrograph", "even", "odd")
PATH_KEYS = ("source", "stack")     # a series' own files beside its per-tilt "files" lists (stored_series)


# --------------------------------------------------------------------------------------------- geometry
def rot(axis: str, deg) -> np.ndarray:
    """Right-handed rotation(s) about x, y or z by deg: (..., 3, 3)."""
    a = np.radians(np.asarray(deg, np.float64))
    c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a)
    m = {"x": [[o, z, z], [z, c, -s], [z, s, c]], "y": [[c, z, s], [z, o, z], [-s, z, c]],
         "z": [[c, -s, z], [s, c, z], [z, z, o]]}[axis]
    return np.moveaxis(np.array(m), (0, 1), (-2, -1))


def tilt_matrices(x_tilt, y_tilt, z_rot) -> np.ndarray:
    """RELION 5 tilt matrices Rz(ZRot) Ry(YTilt) Rx(XTilt), (T, 3, 3)."""
    return rot("z", z_rot) @ rot("y", y_tilt) @ rot("x", x_tilt)


def project_points(A: np.ndarray, shifts_a: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Image positions (T, M, 2) Å of points X (M, 3) Å in tilts A (T, 3, 3), shifts (T, 2)."""
    return np.einsum("tij,mj->tmi", A[:, :2], X) + shifts_a[:, None, :]


def tilt_uids(name: str, z_values, tilt_deg) -> np.ndarray:
    """63-bit ids of tilts: the same tilt (series name, mdoc ZValue, nominal angle) in every job and project."""
    out = []
    for z, t in zip(np.atleast_1d(z_values), np.atleast_1d(tilt_deg)):
        h = hashlib.sha256(f"{name}|{int(z)}|{float(t):.2f}".encode()).digest()
        out.append(int.from_bytes(h[:8], "little") & ((1 << 63) - 1))
    return np.array(out, np.int64)


# --------------------------------------------------------------------------------------------- data model
@dataclass
class TiltSeriesSet:
    """Tilt series of a job: `series` (dicts: name, numbers, per-tilt file lists in row order) and `tilts` (numpy
    columns, one row per tilt, `ts` = index into series, rows of a series together in acquisition order)."""
    series: list = field(default_factory=list)
    tilts: dict = field(default_factory=dict)
    source = None                       # (not a field: the job number it was loaded from, by load)

    def __len__(self):
        return len(self.series)

    def rows(self, ts: int) -> np.ndarray:
        """Row indices of a tilt series (acquisition order)."""
        return np.flatnonzero(self.tilts["ts"] == ts)

    def table(self, ts: int) -> pd.DataFrame:
        """One tilt series as a DataFrame (its columns and its file lists)."""
        r = self.rows(ts)
        df = pd.DataFrame({k: np.asarray(v)[r] for k, v in self.tilts.items()})
        for k, v in self.series[ts].get("files", {}).items():
            if len(v) == len(df):
                df[k] = v
        return df

    def set_column(self, name: str, values, dtype=np.float32):
        self.tilts[name] = np.asarray(values, dtype)

    def column(self, name: str, ts: int | None = None, default=np.nan) -> np.ndarray:
        v = self.tilts.get(name)
        if v is None:
            v = np.full(len(self.tilts["ts"]), default, np.float32)
        return np.asarray(v) if ts is None else np.asarray(v)[self.rows(ts)]

    def geometry(self, ts: int, enabled_only: bool = True):
        """Alignment of a series: rows, tilt matrices (T, 3, 3), shifts (T, 2) Å - enabled tilts only by default."""
        r = self.rows(ts)
        if enabled_only:
            r = r[np.asarray(self.tilts["enabled"])[r]]
        c = {k: np.asarray(self.tilts[k])[r] for k in ALIGN_COLUMNS}
        return r, tilt_matrices(c["x_tilt"], c["y_tilt"], c["z_rot"]), np.c_[c["x_shift_a"], c["y_shift_a"]]

    def file(self, project: Project, ts: int, kind: str, row: int) -> str | None:
        """Absolute path of a tilt's file (kind: movie / micrograph / even / odd) by its global row, or None."""
        r = self.rows(ts)
        i = int(np.flatnonzero(r == row)[0])
        v = self.series[ts].get("files", {}).get(kind)
        if not v or not v[i]:
            return None
        return project.abs(v[i])

    def tilt_files(self, project: Project, ts: int, kind: str) -> list[str]:
        """A series' files of one kind (movie / micrograph / even / odd) in its row order, as this machine reads them
        (Project.abs: relative to the project, or absolute - on a cluster node moved by the lane's path_map); "" where
        a tilt has none."""
        return [project.abs(v) if v else "" for v in self.series[ts].get("files", {}).get(kind) or []]

    def series_file(self, project: Project, ts: int, key: str) -> str:
        """A series' own file (key: source - the .mdoc / star / stack it was imported from -, stack - an .mdoc's
        image stack) as this machine reads it (Project.abs), or ""."""
        return series_file(project, self.series[ts], key)

    # ------------------------------------------------------------------ storage
    def save(self, job: Job):
        """tilt_series.json + its tilts table, safe to read while written (a live job's output is read by the job
        following it): the table goes into a new generation folder (tilts_gNNN), then the json naming it replaces the
        old one in one step; the generation before stays until the next save (a reader that read the old json reads
        its table), older ones go. Jobs saved before read `tilts`."""
        import shutil
        gens = _generations(job.path)
        g = (max(gens) + 1) if gens else 1
        name = f"tilts_g{g:03d}"
        cols = {k: np.asarray(v) for k, v in self.tilts.items() if k != "ts"}
        ShardedTable(os.path.join(job.path, name)).write(cols, np.asarray(self.tilts["ts"]))
        tmp = os.path.join(job.path, f"tilt_series.json.tmp{os.getpid()}")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(dict(version=1, tilts=name, series=[stored_series(job.root, x) for x in self.series]), f,
                      indent=1, default=_jsonable)
        pathmap.replace(tmp, os.path.join(job.path, "tilt_series.json"))
        for old in [k for k in gens if k < g - 1]:
            shutil.rmtree(os.path.join(job.path, f"tilts_g{old:03d}"), ignore_errors=True)
        if os.path.isdir(os.path.join(job.path, "tilts")):          # (the table of a save before generations)
            shutil.rmtree(os.path.join(job.path, "tilts"), ignore_errors=True)

    @classmethod
    def load(cls, project: Project, job) -> "TiltSeriesSet":
        job = project.job(job)
        p = os.path.join(job.path, "tilt_series.json")
        if not os.path.exists(p):
            raise ValueError(f"{job.name} has no tilt series")
        for attempt in range(20):                   # a save in between (a live job): its json and table again
            try:
                with open(p, encoding="utf-8") as f:
                    head = json.load(f)
                t = ShardedTable(os.path.join(job.path, head.get("tilts") or "tilts")).read()
                t["ts"] = t.pop("movie").astype(np.int32)
                break
            except (OSError, ValueError, KeyError):
                if attempt == 19:
                    raise
                time.sleep(0.25)
        series = head["series"]
        from . import pathmap                       # the movies / stacks of a project made on WSL opened on Windows,
        for ser in series:                          # or the reverse, as this system opens them (the file stays as is)
            fl = ser.get("files")
            if isinstance(fl, dict):
                ser["files"] = {k: [pathmap.native(x) for x in v] if isinstance(v, list) else v for k, v in fl.items()}
            for k in ("stack", "mdoc"):
                if isinstance(ser.get(k), str):
                    ser[k] = pathmap.native(ser[k])
        out = cls(series, t)
        out.source = job.id
        return out


def _generations(path: str) -> list[int]:
    """The generation numbers of a job's tilts table folders (tilts_gNNN)."""
    out = []
    try:
        for d in os.listdir(path):
            if d.startswith("tilts_g") and d[7:].isdigit():
                out.append(int(d[7:]))
    except OSError:
        pass
    return sorted(out)


def series_file(project: Project | None, ser: dict, key: str) -> str:
    """TiltSeriesSet.series_file of a series record; project None: an absolute path only (lanepaths.here)."""
    v = ser.get(key)
    if not isinstance(v, str) or not v:
        return ""
    if project is not None:
        return project.abs(v)
    from .lanepaths import here
    return here(v) if os.path.isabs(v) else v


def stored_series(root: str, ser: dict) -> dict:
    """A series record as tilt_series.json keeps it (TiltSeriesSet.save): its files (PATH_KEYS) relative to the
    project when inside it, else absolute as the dashboard machine sees them (project.stored_path: a job on a cluster
    node maps its own paths back), so that a job on another machine reads them with Project.abs. Older files keep
    absolute paths (the tilt movies, the source and stack of every TomoImport of an older version): Project.abs reads
    them as they are, through the lane's path_map on a cluster node. The record in memory is not changed."""
    out = dict(ser)
    for k in PATH_KEYS:
        if k in out:
            out[k] = stored_path(root, out[k])
    if isinstance(out.get("files"), dict):
        out["files"] = {k: [stored_path(root, x) for x in v] if isinstance(v, list) else v
                        for k, v in out["files"].items()}
    return out


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _concat(parts: list[tuple[dict, dict]]) -> TiltSeriesSet:
    """(series dict, columns) per tilt series -> one set; columns missing in some series are NaN there."""
    names = []
    for _, c in parts:
        names += [k for k in c if k not in names]
    out = {k: [] for k in names}
    out["ts"] = []
    series = []
    for i, (s, c) in enumerate(parts):
        n = len(next(iter(c.values())))
        for k in names:
            if k in c:
                out[k].append(np.asarray(c[k]))
            else:
                dt = TILT_COLUMNS.get(k, np.float32)
                out[k].append(np.full(n, False if dt is bool else (0 if np.dtype(dt).kind in "iu" else np.nan), dt))
        out["ts"].append(np.full(n, i, np.int32))
        series.append(dict(s, ts=i))
    tilts = {k: np.concatenate(v) for k, v in out.items()}
    for k, dt in TILT_COLUMNS.items():
        if k in tilts:
            tilts[k] = tilts[k].astype(dt)
    for k, v in tilts.items():
        if v.dtype == np.float64:
            tilts[k] = v.astype(np.float32)
    return TiltSeriesSet(series, tilts)


# --------------------------------------------------------------------------------------------- SerialEM .mdoc
def parse_mdoc(path: str) -> dict:
    """A SerialEM .mdoc: header key = value pairs, title lines ([T = ...]: the tilt axis angle if given) and one dict
    per [ZValue = n] section (values as text)."""
    header, titles, sections, cur = {}, [], [], None
    with open(path, errors="replace", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            m = re.match(r"^\[\s*ZValue\s*=\s*(-?\d+)\s*\]", line)
            if m:
                cur = dict(ZValue=m.group(1))
                sections.append(cur)
                continue
            m = re.match(r"^\[\s*T\s*=\s*(.*)\]$", line)
            if m:
                titles.append(m.group(1))
                continue
            if line.startswith("["):                      # another section type (e.g. [MontSection]): not a tilt
                cur = {} if cur is not None else None
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                (cur if cur is not None else header)[k.strip()] = v.strip()
    axis = None
    for t in titles:
        m = re.search(r"Tilt\s*axis\s*angle\s*=\s*(-?[\d.]+)", t, re.I)
        if m:
            axis = float(m.group(1))
    if axis is None and "RotationAngle" in header:
        axis = float(header["RotationAngle"].split()[0])
    return dict(header=header, titles=titles, tilt_axis_deg=axis, sections=[s for s in sections if s])


def _mdoc_time(s: str):
    for fmt in ("%d-%b-%y %H:%M:%S", "%d-%b-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d-%b-%y  %H:%M:%S"):
        try:
            return _dt.datetime.strptime(" ".join(s.split()), fmt)
        except ValueError:
            continue
    return None


def _float(v, default=np.nan) -> float:
    try:
        return float(str(v).split()[0])
    except (TypeError, ValueError, IndexError):
        return default


def unsafe_series_name(name: str) -> str | None:
    """Why a tilt series name cannot be taken in (None: it can). A name ending in .gNNN reads as another series' stack
    generation in a TomoExtract's stacks (tomo_extract.stack_name: pos.g123 = pos cut again, generation 123), so a
    later cut could take its file for a free one."""
    if re.search(r"\.g\d{3}$", str(name)):
        return (f"the tilt series name {name} ends like a stack generation (.gNNN), which extraction cannot tell apart "
                f"from a cut of {name.rsplit('.', 1)[0]}: rename its files (for example {name.replace('.', '_')})")
    return None


def tilt_series_name(path: str) -> str:
    """TS_01 from TS_01.mrc.mdoc / TS_01.st.mdoc / TS_01.mdoc / TS_01.star."""
    b = os.path.basename(path)
    for ext in (".mdoc", ".star", ".mrc", ".st", ".mrcs", ".tif", ".tiff", ".eer"):
        if b.lower().endswith(ext):
            b = b[: -len(ext)]
    return b


def movie_width(path: str) -> int:
    """Width (x, pixels) of a movie's frames from its header: MRC (nx) or TIFF / EER (first page; EER: the physical
    pixels, as TomoMotionCtf renders it - upsampling 1); 0 when not known."""
    from . import pathmap
    path = pathmap.native(path)                     # (a project made on WSL opened on Windows, or the reverse)
    try:
        low = path.lower()
        if low.endswith((".mrc", ".mrcs", ".st")):
            with open(path, "rb") as f:
                return int(np.frombuffer(f.read(4), "<i4")[0])
        if low.endswith((".tif", ".tiff", ".eer")):
            import tifffile
            with tifffile.TiffFile(path) as t:
                return int(t.pages[0].shape[-1])
    except Exception:                                            # noqa: BLE001 - unknown: the mdoc's own value
        pass
    return 0


def mdoc_movie_apix(md: dict, movies: list) -> tuple[float, str]:
    """The movies' pixel size (Å) from an mdoc: its PixelSpacing is that of the image SerialEM saved (often a binned
    preview: the RELION 5 tutorial's 5.4 Å at ImageSize 924 for 0.675 Å super-resolution movies), so it is scaled by
    ImageSize x / the movies' frame width when both are known. (value, how it was found)."""
    sec = (md.get("sections") or [{}])[0]
    px = _float(md["header"].get("PixelSpacing", sec.get("PixelSpacing")), 0.0)
    size = str(md["header"].get("ImageSize", sec.get("ImageSize", ""))).split()
    width = next((w for w in (movie_width(m) for m in movies[:3]) if w > 0), 0)
    if px > 0 and size and width > 0:
        img = _float(size[0], 0.0)
        binning = _float(md["header"].get("Binning", sec.get("Binning")), 0.0)
        # SerialEM crops its saved image a little (924 x 4 = 3696 of the K2's 3710): the camera pixel is PixelSpacing /
        # Binning, the movies a power of two of it (super-resolution: half). The frames may be saved turned by 90 deg
        # against the image (TIFF movies of EMPIAR-10988 / -10499: the mdoc frame anti-transposed): their width is then
        # the image's height - a K3's 4092 of ImageSize 5760 4092, read against 5760 as 1.41 x the pixel size
        for i, d in enumerate(size[:2]):
            dim = _float(d, 0.0)
            if not (dim > 0 and binning > 0):
                continue
            r = math.log2(width / (dim * binning))
            if abs(r - round(r)) < 0.15:
                k = 2.0 ** round(r)
                return px / binning / k, (f"mdoc PixelSpacing {px:g} Å / Binning {binning:g}"
                                          + (f" / {k:g}" if k != 1 else "") + (f" (movies {width} px wide)" if k != 1
                                                                                 or i else "")
                                          + (f": frames turned against the mdoc's ImageSize {' x '.join(size[:2])}"
                                             if i else ""))
        if img > 0 and abs(img - width) > 0.5:
            return px * img / width, (f"mdoc PixelSpacing {px:g} Å x ImageSize {int(img)} / {width} px movie width")
    return px, f"mdoc PixelSpacing {px:g} Å"


MOVIE_EXTS = (".eer", ".tif", ".tiff", ".mrc", ".mrcs")


def _movie_other_ext(base: str, dirs) -> str | None:
    """The movie an mdoc names under another movie extension: a Falcon 4 session's mdoc names X_EER.tif (SerialEM's
    name) while the saved or deposited file is X_EER.eer (EMPIAR-13735). Only when exactly one such file exists in
    the folder; None otherwise."""
    stem, ext = os.path.splitext(base)
    if ext.lower() not in MOVIE_EXTS:
        return None
    for d in dirs:
        hits = [os.path.join(d, stem + e) for e in MOVIE_EXTS
                if e != ext.lower() and os.path.isfile(os.path.join(d, stem + e))]
        if len(hits) == 1:
            return hits[0]
    return None


def series_from_mdoc(path: str, frames: str = "", dose_per_tilt: float = 0.0, axis_deg: float | None = None,
                     apix: float = 0.0, kv: float = 300.0, cs_mm: float = 2.7, amp_contrast: float = 0.1,
                     hand: int = -1) -> tuple[dict, dict]:
    """One tilt series from its .mdoc: rows in acquisition order (DateTime, else ZValue), pre-exposure = the dose of
    the tilts taken before (dose per tilt: dose_per_tilt if > 0, else the mdoc's ExposureDose), movies looked up by
    the SubFramePath file name in `frames` (default: next to the mdoc, then its frames/ sibling)."""
    md = parse_mdoc(path)
    secs = md["sections"]
    if not secs:
        raise ValueError(f"{path}: no [ZValue = n] sections")
    name = tilt_series_name(path)
    z = np.array([int(s["ZValue"]) for s in secs])
    times = [_mdoc_time(s.get("DateTime", "")) for s in secs]
    order = np.argsort([t.timestamp() for t in times], kind="stable") if all(times) else np.argsort(z, kind="stable")
    secs = [secs[i] for i in order]
    z = z[order]
    md_dose = np.array([_float(s.get("ExposureDose"), 0.0) for s in secs])
    if dose_per_tilt > 0:
        dose = np.full(len(secs), float(dose_per_tilt))
    elif (md_dose > 0).all():
        dose = md_dose
    else:
        raise ValueError(f"{path}: the mdoc has no exposure dose (ExposureDose = 0): set the dose per tilt")
    pre = np.concatenate([[0.0], np.cumsum(dose)[:-1]])
    axis = axis_deg if axis_deg is not None else md["tilt_axis_deg"]
    if axis is None:
        raise ValueError(f"{path}: no tilt axis angle in the mdoc: set it")
    dirs = [frames] if frames else [os.path.dirname(path), os.path.join(os.path.dirname(os.path.dirname(path)), "frames"),
                                    os.path.join(os.path.dirname(path), "frames")]
    if not frames and os.path.basename(os.path.dirname(os.path.abspath(path))).lower() in ("mdoc", "mdocs"):
        dirs.append(os.path.dirname(os.path.dirname(os.path.abspath(path))))   # <series>/mdoc/x.mdoc, movies in <series>/
    movies, has = [], []
    for s in secs:
        sub = s.get("SubFramePath", "")
        base = re.split(r"[\\/]", sub)[-1] if sub else ""
        hit = next((os.path.join(d, base) for d in dirs if base and os.path.isfile(os.path.join(d, base))), None)
        if hit is None and base:
            hit = _movie_other_ext(base, dirs)
        movies.append(os.path.abspath(hit or os.path.join(dirs[0], base)) if base else "")   # (none named: "", never
        # abspath("") = the working folder, which the RELION star then named as the tilt's movie)
        has.append(hit is not None)
    tilt = np.array([_float(s.get("TiltAngle")) for s in secs])
    cols = dict(tilt_uid=tilt_uids(name, z, tilt), z_value=z, order=np.arange(len(secs)), tilt_deg=tilt,
                axis_deg=np.full(len(secs), axis), pre_exposure=pre, dose=dose,
                frames=np.array([int(_float(s.get("NumSubFrames"), 0)) for s in secs]),
                defocus_nominal_um=np.array([_float(s.get("TargetDefocus")) for s in secs]),
                enabled=np.ones(len(secs), bool), has_movie=np.array(has))
    volt = _float(md["header"].get("Voltage", secs[0].get("Voltage")), 0.0)
    if volt > 0 and abs(volt - float(kv)) > 1.0:     # (the mdoc's value was not read: a 200 kV series ran at 300 kV)
        raise ValueError(f"{path}: the mdoc says Voltage = {volt:g} kV, the import's kv is {float(kv):g} kV - set kv "
                         f"to the microscope's voltage ({volt:g})")
    apix_from = "given"
    if not apix:
        apix, apix_from = mdoc_movie_apix(md, [m for m, h in zip(movies, has) if h])
    ser = dict(name=name, source=os.path.abspath(path), apix=float(apix), apix_from=apix_from,
               kv=kv, cs_mm=cs_mm, amp_contrast=amp_contrast, hand=int(hand), axis_deg=float(axis),
               dose_per_tilt=float(np.median(dose)), mdoc_axis_deg=md["tilt_axis_deg"], ctf=False, aligned=False,
               files=dict(movie=movies))
    if not all(times):               # (no DateTime in every section: the order is the file's ZValue)
        ser["order_from"] = "ZValue"
        ser["order_by_angle"] = bool(len(tilt) > 2 and (np.all(np.diff(tilt) > 0) or np.all(np.diff(tilt) < 0)))
    if not any(has):                 # no frames saved: the tilt images are the SerialEM stack beside the mdoc (slice = ZValue)
        image = re.split(r"[\\/]", md["header"].get("ImageFile", ""))[-1]
        stack = next((os.path.join(d, image) for d in dirs if image and os.path.isfile(os.path.join(d, image))), None)
        if stack:
            ser["stack"] = os.path.abspath(stack)
    return ser, cols


# --------------------------------------------------------------------------------------------- tilt stacks
STACK_EXTS = (".st", ".mrcs", ".mrc", ".ali")
TLT_EXTS = (".rawtlt", ".tlt")


def _beside(path: str, exts) -> str | None:
    """A file next to `path` with the same stem and one of the extensions (TS_01.st -> TS_01.rawtlt)."""
    stem = os.path.splitext(path)[0]
    return next((stem + e for e in exts if os.path.isfile(stem + e)), None)


def _dose_symmetric_order(tilt: np.ndarray) -> np.ndarray:
    """Acquisition order of a dose-symmetric (Hagen) scheme when nothing records it: by |tilt|, the lower side first
    within a pair - a guess that only sets the pre-exposure of each tilt (dose weighting)."""
    return np.lexsort((tilt, np.round(np.abs(tilt), 1)))


def series_from_stack(path: str, tlt: str = "", dose_per_tilt: float = 0.0, axis_deg: float | None = None,
                      apix: float = 0.0, kv: float = 300.0, cs_mm: float = 2.7, amp_contrast: float = 0.1,
                      hand: int = -1) -> tuple[dict, dict]:
    """One tilt series from an image stack (IMOD .st / .mrc / .mrcs, one tilt per slice) and its tilt angles (a .tlt /
    .rawtlt beside it, or `tlt`: one angle per slice). The acquisition order (pre-exposure) comes from a beside
    .order file (tilt angle, accumulated dose per line: RELION's sub-tomogram tutorial), else an mdoc beside it, else
    the dose-symmetric order. Rows in acquisition order; slice = ZValue (TomoMotionCtf reads the slices)."""
    import mrcfile
    path = os.path.abspath(path)
    tf = tlt or _beside(path, TLT_EXTS)
    if not tf:
        raise ValueError(f"{path}: no tilt angles (.rawtlt / .tlt beside it)")
    tilt = np.loadtxt(tf, ndmin=1).astype(np.float64).ravel()
    with mrcfile.mmap(path, permissive=True, mode="r") as m:
        n = int(m.data.shape[0]) if m.data.ndim == 3 else 1
        hdr_apix = float(m.voxel_size.x)
    if len(tilt) != n:
        raise ValueError(f"{path}: {n} images but {len(tilt)} tilt angles in {tf}")
    name = tilt_series_name(path)
    z = np.arange(n)
    pre = None
    of = _beside(path, (".order",))
    md = _beside(path, (".st.mdoc", ".mrc.mdoc", ".mrcs.mdoc", ".mdoc"))
    mdh = parse_mdoc(md) if md else None
    if of:                                          # tilt angle, accumulated dose (e/Å^2) at the start of that tilt
        o = np.loadtxt(of, ndmin=2)
        if len(o) == n:                             # the same tilts: paired by rank (a .tlt may hold refined angles,
            k = np.empty(n, int)                    # 1.5 deg from the nominal ones of the .order: EMPIAR-10045)
            k[np.argsort(tilt, kind="stable")] = np.argsort(o[:, 0], kind="stable")
            pre = o[k, 1].astype(np.float64)
        else:
            tol = 0.5 * float(np.min(np.diff(np.unique(np.round(tilt, 2))))) if n > 1 else 1.0
            k = [int(np.argmin(np.abs(o[:, 0] - t))) for t in tilt]
            if all(abs(o[j, 0] - t) < tol for j, t in zip(k, tilt)) and len(set(k)) == n:
                pre = o[k, 1].astype(np.float64)
    if pre is None and mdh is not None and len(mdh["sections"]) == n:     # an mdoc of the stack: its ZValue = slice
        times = {int(sec["ZValue"]): _mdoc_time(sec.get("DateTime", "")) for sec in mdh["sections"]}
        if sorted(times) == list(range(n)) and all(times.values()):
            rank = np.empty(n)
            rank[np.argsort([times[k].timestamp() for k in range(n)], kind="stable")] = np.arange(n)
            pre_rank = rank
        else:
            pre_rank = None
    else:
        pre_rank = None
    order = (np.argsort(pre, kind="stable") if pre is not None else
             np.argsort(pre_rank, kind="stable") if pre_rank is not None else _dose_symmetric_order(tilt))
    order_from = ".order" if pre is not None else "mdoc DateTime" if pre_rank is not None else "dose-symmetric guess"
    unmatched = bool(of) and pre is None            # (a .order file whose angles pair with none of the stack's)
    if dose_per_tilt > 0:
        dose = float(dose_per_tilt)
    elif pre is not None and len(pre) > 1 and np.ptp(pre) > 0:
        dose = float(np.median(np.diff(np.sort(pre))))
    elif mdh is not None and _float(mdh["sections"][0].get("ExposureDose") if mdh["sections"] else None, 0.0) > 0:
        dose = _float(mdh["sections"][0].get("ExposureDose"))
    else:
        raise ValueError(f"{path}: no dose per tilt (no .order or mdoc beside the stack): set it")
    if pre is None or dose_per_tilt > 0:        # (a dose given: the .order file gives the order, not the doses)
        pre = np.zeros(n)
        pre[order] = np.arange(n) * dose
    axis = axis_deg if axis_deg is not None else (mdh["tilt_axis_deg"] if mdh else None)
    if axis is None:
        raise ValueError(f"{path}: no tilt-axis angle (no mdoc beside the stack): set it (TomoAlign looks for it in "
                         "the images when it is far off)")
    o = order
    cols = dict(tilt_uid=tilt_uids(name, z[o], tilt[o]), z_value=z[o], order=np.arange(n), tilt_deg=tilt[o],
                axis_deg=np.full(n, float(axis)), pre_exposure=pre[o], dose=np.full(n, dose),
                frames=np.ones(n, int), defocus_nominal_um=np.full(n, np.nan), enabled=np.ones(n, bool),
                has_movie=np.zeros(n, bool))
    ser = dict(name=name, source=path, apix=float(apix or hdr_apix), kv=kv, cs_mm=cs_mm, amp_contrast=amp_contrast,
               hand=int(hand), axis_deg=float(axis), dose_per_tilt=dose, mdoc_axis_deg=(mdh or {}).get("tilt_axis_deg"),
               ctf=False, aligned=False, files=dict(movie=[""] * n), stack=path, order_from=order_from)
    if unmatched:                                   # (not used: the import summary says so)
        ser["order_unmatched"] = os.path.basename(of)
    return ser, cols


def _stack_paths(spec: str) -> list[str]:
    from .moviejobs import _wsl
    p = _wsl(spec)
    if os.path.isdir(p):
        out = sorted(f for f in glob.glob(os.path.join(p, "*")) if f.lower().endswith(STACK_EXTS))
    else:
        out = sorted(glob.glob(p, recursive=True))
    if not out:
        raise ValueError(f"no tilt stacks (.st / .mrc / .mrcs) at {spec}")
    return out


# --------------------------------------------------------------------------------------------- where a defocus is
CTF_AT_IMAGE = "image_centre"
CTF_AT_MODEL = 2         # what a TomoMotionCtf's per-tilt defocus is the defocus of. A strip fit measures the specimen
                         # at the image centre (the strip runs along the tilt axis through it). The readers that go
                         # by depth (TomoExtract, TomoCtfRefine, the RELION / Warp exports: defocus of a point X = the
                         # column + hand x [A X]_z, RELION 5's convention) take the column for the
                         # defocus of the tomogram origin X = 0, which lies at image position s_t (the tilt's shift),
                         # not at the centre: they were off by hand x tan(tilt) x the shift across the axis (300 Å at
                         # 60 deg for 173 Å). Model 2: TomoMotionCtf records `ctf_at` = image_centre in each series
                         # it fits and those readers add `ctf_origin_offset`; a series without the record (jobs made
                         # before, RELION stars - whose values RELION reads as the origin's -, other programs' fits)
                         # is read as it was. TomoReconstruct's local defocus always was the image centre's + slope . p


def ctf_origin_offset(ser: dict, A, shifts_a, hand=None) -> np.ndarray:
    """(T,) Å to add to a tilt's defocus_u / defocus_v to get the defocus of the tomogram origin X = 0 (the reference
    of defocus = U + hand x depth). 0 unless the series' defocus is recorded as the image centre's (`ctf_at`,
    CTF_AT_MODEL): then the specimen plane z = 0 seen at the image centre is at X_c with [A X_c]_xy = -s, at camera
    height A[2, :2] A[:2, :2]^-1 (-s), so U_origin = U_centre + hand x A[2, :2] A[:2, :2]^-1 s
    (= tomo_reconstruct.defocus_slope . s). hand: the reader's (None: the series'). CELERIS_TOMO_CTF_AT=image_centre
    / legacy overrides the record (evaluations)."""
    A = np.asarray(A, np.float64).reshape(-1, 3, 3)
    at = os.environ.get("CELERIS_TOMO_CTF_AT") or ser.get("ctf_at")
    if at != CTF_AT_IMAGE:
        return np.zeros(len(A))
    h = float(ser.get("hand", -1)) if hand is None else float(hand)
    sh = np.asarray(shifts_a, np.float64).reshape(-1, 2)
    ok = np.isfinite(A).all((1, 2)) & np.isfinite(sh).all(1)           # (a tilt without an alignment: nothing)
    ok[ok] = np.abs(np.linalg.det(A[ok][:, :2, :2])) > 1e-6
    out = np.zeros(len(A))
    g = np.einsum("ti,tij->tj", A[ok][:, 2, :2], np.linalg.inv(A[ok][:, :2, :2]))
    out[ok] = h * np.einsum("tj,tj->t", g, sh[ok])
    return out
