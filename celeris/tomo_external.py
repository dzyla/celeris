# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tilt-series alignments of other programs, in and out, in Celeris's tilt-series geometry (RELION 5's, tomo_io):

    AreTomo / AreTomo2 / AreTomo3   <name>.aln (+ <name>_CTF.txt: per-tilt defocus in CTFFIND's format)
    IMOD (etomo)                    <name>.xf + .tlt (refined angles; else .rawtlt), optional .xtilt, tilt.com
                                    (OFFSET, XAXISTILT, EXCLUDELIST, FULLIMAGE, THICKNESS, IMAGEBINNED), newst.com
    Warp / WarpTools                <name>.xml (the tilt series' metadata) or <name>.tomostar

Celeris (tomo_io): a point X (Å from the tomogram centre) is seen in tilt t at x = [Rz(z_rot) Ry(y_tilt) Rx(x_tilt) X]_xy
+ (x_shift_a, y_shift_a), Å from the image centre at pixel n // 2 (x = column, y = row of the stored image), right-handed
active rotations. The other programs' conventions (IMOD's centres and signs as measured from its programs' outputs,
records/data/imod-centre-blackbox.json):

  IMOD .xf line A11 A12 A21 A22 DX DY maps a raw image to the aligned one, v_ali = M v_raw + d (pixels of the raw stack
      the alignment was made on, about each image's centre at (n - 1) / 2 for even and odd n: shifts applied after the
      rotation, the content moving by +d); the aligned image is the projection of the tilted volume about its centre
      (n - 1) / 2 plus tilt.com OFFSET's DELXX in x (the tilt axis moves by +DELXX in the aligned views),
      v_ali = [Ry(tilt) Rx(b) X]_xy / pixel + (DELXX, 0), b = the XTILTFILE value (0 without one) - XAXISTILT. So
      z_rot = the rotation of M^-1, y_tilt = .tlt angle + OFFSET's DELANG, x_tilt = b, shift = M^-1 ((DELXX, 0) - d)
      x pixel - half a pixel of an even axis of the tilt images (centre (n - 1) / 2 vs n // 2). tilt.com FULLIMAGE is
      the aligned stack's size: newstack transposes the raw size when every .xf turn is nearer +-90 deg than 0
      (aligned_size; FULLIMAGE of the raw size degrades tilt's reconstruction of such a stack, CC 0.26 vs 0.81).
      M^-1 is a rotation times a near-identity K (magnification, stretch); K's difference from the rotation goes into
      the per-tilt image warp (an affine field is exact on the 2 x 2 grid, tomo_warp) and `mag` = sqrt(det M^-1).
      (RELION 5's IMOD import: the same angles and shifts, no half pixel, no magnification.)
  AreTomo .aln rows SEC ROT GMAG TX TY SMEAN SFIT SCALE BASE TILT (global block; then "# Local Alignment"): ROT = the
      tilt axis angle, TX, TY = the shift (pixels of the raw stack, RawSize) of the tilt image, TILT = the tilt angle
      with AreTomo's alpha offset applied. AreTomo2's own IMOD export (the .xf files it writes) holds M = R(-ROT),
      d = -M (TX, TY): by the IMOD rule z_rot = ROT, shift = (TX, TY) x pixel (as RELION 5 reads .aln). SEC is the
      section of the raw stack; "# DarkFrame" lines list sections AreTomo left out. BetaOffset (AreTomo3) is a CTF
      fit result, not used by its reconstruction: recorded, not applied.
  Warp / WarpTools .xml (geometry: celeris.warp_geometry, written from the black-box specification
      records/benchmarks/warp-blackbox-spec.md, "spec", measurement record
      records/data/warp-blackbox-fixtures.json; WarpTools 2.0.0): a point P (Å from the tomogram centre)
      is seen in tilt k (position in the .xml's lists) at [M_k (P + w)]_xy + (AxisOffsetX_k, AxisOffsetY_k) - m, Å
      from the image centre at pixel width_px / 2 (half-integer on an odd axis; x = column, y = row, no flip; spec
      1.3), M_k = Rz(AxisAngle_k) Ry(-(Angle_k + LevelAngleY)) Rx(LevelAngleX) in right-handed rotations (spec 2.2,
      whose Ry(a) turns by -a). With X_w = F X, F = diag(1, 1, -1) (Warp's frame is Celeris's mirrored in z):
      F M_k F = Rz(AxisAngle) Ry(Angle + LevelAngleY) Rx(-LevelAngleX), so z_rot = AxisAngle, y_tilt = Angle +
      LevelAngleY, x_tilt = -LevelAngleX, shift = AxisOffset + (n / 2 - n // 2) x pixel (celeris_from_warp_tilts,
      warp_centre_a). F is the frame in which an IMOD .xf + .tlt means the same through WarpTools' ts_import_alignments
      (spec 6.2: Angle = .tlt angle, AxisAngle = -(the .xf rotation), offset = -R^T d x pixel) and through read_imod.
      Positions and poses in Warp's frame: X_w = F X, R_w = F R F (warp_frame). Dose (per tilt, e/Å^2; ts_import
      writes the acquisition index x the dose per tilt, spec 6.1) is read as the tilt's pre-exposure. Deformation
      grids (spec 3): GridVolumeWarpX/Y/Z (w, added to P before the rotation; multilinear over the tomogram's size
      and the dose fraction) and GridMovementX/Y (m, subtracted in the image; natural cubic spline over the tilt
      image's size and k / (T - 1)), normalised by sizes of the processing settings, not by the .xml's
      ImageDimensionsAngstrom / VolumeDimensionsAngstrom (spec 1): the tilt images' size and alignment_volume_a. They are
      imported only with alignment_grids "image", fitted as a per-tilt image warp (grid_fields, grid_nodes); the
      volume warp's change with depth is beyond any 2D field. GridAngleX/Y/Z changes particle orientations only, no
      position (spec 4): not imported (it needs a per-image pose).

Rows are matched to the tilts of a series by the raw-stack section (z_value of a stack import), by movie name (Warp)
or by tilt angle (rank pairing when the counts agree, else the nearest within half the smallest step).

    al = read_alignment("TS_01.aln");  cols, info = to_columns(al, table, image_shape=(ny, nx), apix=1.35)
    write_aln(path, rows) / write_imod(folder, name, rows) / write_warp(folder, name, rows): the inverse, for exports.
"""
from __future__ import annotations

import glob
import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

from . import warp_geometry as wg

FORMATS = ("auto", "aretomo", "imod", "warp")
EXTS = {".aln": "aretomo", ".xf": "imod", ".xml": "warp", ".tomostar": "warp"}
MAG_TOL = 1e-4                       # |K - I| below this: no image warp for an IMOD tilt (a pure rotation)
SIZE_TOL = 0.01                      # image sizes of the alignment and the tilt images agree (scale) within this


@dataclass
class ExternalAlignment:
    """One tilt series' alignment as another program wrote it, per row of its file (the program's tilt order)."""
    name: str
    format: str
    path: str
    tilt_deg: np.ndarray                         # the tilt angle used (refined, offsets applied), deg
    z_rot: np.ndarray                            # Celeris z_rot, deg
    x_tilt: np.ndarray                           # Celeris x_tilt, deg
    shifts: np.ndarray                           # (T, 2) in `shift_unit` of the alignment's images
    shift_unit: str = "px"                       # "px" (of the alignment's images) or "A"
    section: np.ndarray | None = None            # raw-stack section of each row (0-based), None when not known
    enabled: np.ndarray | None = None            # rows the program used (None: all)
    image_px: tuple | None = None                # (nx, ny) of the alignment's images, None when not known
    image_a: tuple | None = None                 # (x, y) Å: a Warp .xml's ImageDimensionsAngstrom when above 0 (a
    #                                              record only: WarpTools' positions do not depend on it, spec 1)
    affine: np.ndarray | None = None             # (T, 2, 2) M^-1 (IMOD): rotation x magnification / stretch
    centre: str = "n/2"                          # image centre of the program's transforms: "n/2", "(n-1)/2" (IMOD) or
    #                                              "width/2" (Warp: pixel n / 2, half-integer on an odd axis; to_columns)
    movies: list | None = None                   # per row, the tilt's movie / image file (Warp)
    dose: np.ndarray | None = None               # per row, pre-exposure e/Å^2 (Warp)
    defocus: np.ndarray | None = None            # (T, 3) defocus U, V (Å), angle (deg), RELION convention, NaN unknown
    tomogram_a: tuple | None = None              # (x, y, z) Å of the program's tomogram, when it records it
    grids: dict | None = None                    # Warp's deformation grids by .xml tag (warp_geometry layout), when
    #                                              not flat, and "unreadable": {tag: reason}
    warp: dict | None = None                     # Warp's own .xml values (warp_geometry.TiltSeries keywords but the
    #                                              sizes), XML order: warp_series
    notes: dict = field(default_factory=dict)    # what was read and not applied (offsets, binning ...)


# ----------------------------------------------------------------------------------------------- small helpers
def _rot2(deg) -> np.ndarray:
    a = np.radians(np.asarray(deg, np.float64))
    c, s = np.cos(a), np.sin(a)
    return np.moveaxis(np.array([[c, -s], [s, c]]), (0, 1), (-2, -1))


def _angle2(M: np.ndarray) -> np.ndarray:
    """The rotation angle (deg) nearest to each 2 x 2 matrix (polar part)."""
    M = np.asarray(M, np.float64).reshape(-1, 2, 2)
    return np.degrees(np.arctan2(M[:, 1, 0] - M[:, 0, 1], M[:, 0, 0] + M[:, 1, 1]))


def _numbers(path: str) -> np.ndarray:
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.split("#")[0].strip()
            if line:
                rows.append([float(v) for v in line.replace(",", " ").split()])
    return np.array(rows, np.float64) if rows else np.zeros((0, 0))


def _com(path: str) -> dict:
    """An IMOD .com file's `Key value` lines (keys upper-cased; the first of repeated keys)."""
    out = {}
    if not path or not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(("#", "$")):
                continue
            kv = line.split(None, 1)             # (any white space: etomo writes `Key<TAB>value`, and a tab-
            out.setdefault(kv[0].upper(), kv[1].strip() if len(kv) > 1 else "")   # separated file read as no key at all)
    return out


def _com_number(c: dict, key: str, default: float) -> float:
    """The first number of a .com entry ("2", "2,3" or "2 3"); default when absent or "/" (IMOD's default)."""
    v = (c.get(key) or "").replace(",", " ").split()
    return float(v[0]) if v and v[0] != "/" else default


def _ranges(spec: str) -> list[int]:
    """IMOD view lists "1-3,7" (1-based) -> [1, 2, 3, 7]."""
    out = []
    for part in str(spec).replace(" ", "").split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def series_name(path: str) -> str:
    """TS_01 from TS_01.aln / TS_01.xf / TS_01_st.xf / TS_01.xml / TS_01.tomostar / TS_01.mrc.xml."""
    b = os.path.basename(path)
    for ext in (".aln", ".xf", ".xml", ".tomostar"):
        if b.lower().endswith(ext):
            b = b[: -len(ext)]
            break
    for ext in (".mrc", ".st", ".mrcs", ".tomostar"):
        if b.lower().endswith(ext):
            b = b[: -len(ext)]
    return b[:-3] if b.endswith("_st") else b


def _beside(path: str, name: str, exts) -> str | None:
    d = os.path.dirname(os.path.abspath(path))
    stem = os.path.splitext(os.path.abspath(path))[0]
    for c in [stem + e for e in exts] + [os.path.join(d, name + e) for e in exts] + \
             [os.path.join(d, name + "_st" + e) for e in exts]:
        if os.path.isfile(c):
            return c
    return None


# ----------------------------------------------------------------------------------------------- AreTomo .aln
def read_aln(path: str) -> ExternalAlignment:
    """An AreTomo / AreTomo2 / AreTomo3 .aln (global alignment block), with a <name>_CTF.txt in CTFFIND's format beside it
    when there is one (its rows are the raw stack's sections, 1-based)."""
    head, rows = {}, []
    dark = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if "Local Alignment" in s:
                    break
                m = re.match(r"#\s*([A-Za-z ]+?)\s*=\s*(.*)$", s)
                if m:
                    key = m.group(1).replace(" ", "").lower()
                    if key == "darkframe":
                        v = m.group(2).split()
                        dark.append((int(v[0]), int(v[1]), float(v[2])))
                    else:
                        head[key] = m.group(2).split()
                continue
            v = s.split()
            if len(v) >= 10:
                rows.append([float(x) for x in v[:10]])
    if not rows:
        raise ValueError(f"{path}: no alignment rows (SEC ROT GMAG TX TY ... TILT)")
    a = np.array(rows)
    raw = [int(x) for x in head.get("rawsize", [])[:3]] if head.get("rawsize") else []
    name = series_name(path)
    sec = a[:, 0].astype(int)
    # AreTomo2 numbers sections from 0, AreTomo3 from 1 (CAlignParam: m_piSecIndex[i] = i + 1; CDarkFrames "1
    # based"); AreTomo3's own loader (CLoadAlignFile::mToOneBased) reads a file as 0-based when a 0 appears among the
    # sections or the dark frames' sections, or a dark frame's index equals its section
    zero = bool((sec == 0).any() or any(d[1] == 0 for d in dark) or (dark and dark[0][0] == dark[0][1]))
    base = 0 if zero else 1
    al = ExternalAlignment(name=name, format="aretomo", path=os.path.abspath(path), tilt_deg=a[:, 9],
                           z_rot=a[:, 1], x_tilt=np.zeros(len(a)), shifts=a[:, 3:5].copy(), shift_unit="px",
                           section=sec - base, image_px=(raw[0], raw[1]) if len(raw) >= 2 else None)
    al.notes["section_base"] = base
    if np.any(np.abs(a[:, 2] - 1) > MAG_TOL):
        al.notes["gmag"] = [float(np.min(a[:, 2])), float(np.max(a[:, 2]))]
    for k in ("alphaoffset", "betaoffset", "thickness"):
        if k in head:
            al.notes[k] = float(head[k][0])
    if dark:
        al.notes["dark_sections"] = [d[1] - base for d in dark]
    if raw:
        al.notes["raw_sections"] = raw[2]
    ctf = _beside(path, name, ("_CTF.txt", "_ctf.txt", ".ctf.txt"))   # (AreTomo3 _CTF.txt, AreTomo2 _ctf.txt)
    if ctf:
        c = _numbers(ctf)
        if c.size and c.shape[1] >= 4:
            al.defocus, al.notes["ctf_rows"] = _aretomo_ctf_rows(c, al.section)
            al.notes["ctf_file"] = os.path.abspath(ctf)
    return al


def _aretomo_ctf_rows(c: np.ndarray, section: np.ndarray) -> tuple[np.ndarray, str]:
    """(defocus (T, 3): U, V Å and angle per alignment row, how the rows were matched) from a _CTF.txt (CTFFIND's
    columns: micrograph number, defocus 1, defocus 2, azimuth, phase shift, correlation, fit resolution; AreTomo3 adds
    dfHand). The micrograph number is the raw stack's section + 1 ("section"). With dark frames left out that numbering
    has gaps; a file numbered 1 .. T without gaps while the kept sections reach past T cannot be the sections' (it
    would hold the dark sections' rows and lack kept ones): its rows are then the kept tilts in the alignment's own
    order ("aligned"), as a program that estimated the CTF on the series without its dark frames writes them. Such a
    file read by section gave the tilts after the first dark frame their neighbours' defocus and the last ones none.
    The CTF file holds no tilt angle (CTFFIND's columns), so that order is taken only where the alignment's rows run
    in section order - AreTomo3's own stacks (ascending tilt angle, SEC its index; its manual 2.3.0, 5.1 and 5.5),
    where the raw stack's order and the alignment's are one; with rows in another order (an .aln of a stack in
    another order) the two differ and nothing says which the file follows: no defocus is read ("unmatched").
    Undecidable: only trailing sections dark (both numberings are 1 .. T): read by section, as the notes say."""
    num = c[:, 0].astype(int)
    sec = np.asarray(section, int)
    T = len(sec)
    kept = set((sec + 1).tolist())
    by_section = {int(n) - 1: r for n, r in zip(num, c)}
    how = "section"
    if len(num) == T and set(num.tolist()) == set(range(1, T + 1)) and kept != set(num.tolist()):
        if not (np.diff(sec) > 0).all():
            return np.full((T, 3), np.nan), "unmatched"
        by_section = {int(s_): c[np.flatnonzero(num == i + 1)[0]] for i, s_ in enumerate(sec)}
        how = "aligned"
    df = np.array([[by_section[s_][1], by_section[s_][2], by_section[s_][3]] if s_ in by_section else [np.nan] * 3
                   for s_ in sec], np.float64)
    return df, how


def _whole(path: str, write):
    """write(temporary path), then renamed onto path: the other program (or a reader during an export) sees a whole
    file, never one being written."""
    from .project import _atomic
    _atomic(os.path.abspath(path), write)


def _whole_text(path: str, text: str):
    def write(tmp):
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
    _whole(path, write)


def write_aln(path: str, tilt_deg, z_rot, shifts_px, image_px: tuple, sections=None, n_raw: int | None = None,
              thickness_px: int = 0) -> str:
    """An AreTomo .aln (global block) of an alignment: rows in the order given, shifts in pixels of the images of size
    image_px (nx, ny) the alignment describes; sections = raw-stack sections (default 0..T-1)."""
    T = len(tilt_deg)
    sec = np.arange(T) if sections is None else np.asarray(sections, int)
    n_raw = int(n_raw if n_raw is not None else max(int(sec.max()) + 1, T))
    used = set(int(s) for s in sec)
    dark = [s for s in range(n_raw) if s not in used]
    lines = ["# AreTomo Alignment / Priims bprmMn", f"# RawSize = {int(image_px[0])} {int(image_px[1])} {n_raw}",
             f"# NumPatches = 0"]
    lines += [f"# DarkFrame =  {i:4d} {s:4d} {0.0:8.2f}" for i, s in enumerate(dark)]
    lines += ["# AlphaOffset =     0.00", "# BetaOffset =     0.00", f"# Thickness = {int(thickness_px)}",
              "# SEC     ROT         GMAG       TX          TY      SMEAN     SFIT    SCALE     BASE     TILT"]
    for i in range(T):
        lines.append(f"{int(sec[i]):5d}  {float(z_rot[i]):9.4f}  {1.0:9.5f}  {float(shifts_px[i][0]):9.3f}  "
                     f"{float(shifts_px[i][1]):9.3f}  {1.0:7.2f}  {1.0:7.2f}  {1.0:7.2f}  {0.0:7.2f}  "
                     f"{float(tilt_deg[i]):8.2f}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    _whole_text(path, "\n".join(lines) + "\n")
    return path


# ----------------------------------------------------------------------------------------------- IMOD
def com_pixel_factor(imagebinned: float, newstack, fullimage=None, stack_px=None) -> tuple[float, str]:
    """(raw-stack pixels per pixel of tilt.com's OFFSET / FULLIMAGE entries, how it was decided or ""). tilt's
    entries are in pixels of the aligned stack / IMAGEBINNED, the aligned stack's pixel is newstack's reduction
    (BinByFactor x ShrinkByFactor; newstack: None when no newst.com is beside the .xf) x the raw stack's, the .xf is in
    the raw stack's:

        the stack etomo started from, aligned as it is     IMAGEBINNED 1, reduction 1      -> 1
        newstack binning, tilt told                        IMAGEBINNED b, reduction b      -> 1
        newstack binning, tilt not told                    IMAGEBINNED 1, reduction n      -> n
        a stack binned before, tilt told                   IMAGEBINNED b, reduction 1      -> 1 / b
        newstack binning and shrinking                     IMAGEBINNED b, reductions n, m  -> n m / b
        no newst.com, the raw stack beside the .xf         FULLIMAGE F, stack S px         -> S / F (the longer sides)
        no newst.com, no stack                             IMAGEBINNED b                   -> 1, noted (the aligned
                                                           stack taken as newstack-binned by IMAGEBINNED)"""
    b = float(imagebinned) or 1.0
    if newstack is not None:
        return float(newstack) / b, ""
    if fullimage is not None and stack_px is not None and max(fullimage) > 0:
        return max(stack_px) / max(fullimage), "no newst.com: from FULLIMAGE and the stack beside the .xf"
    if b != 1.0:
        return 1.0, (f"no newst.com and no stack beside the .xf: IMAGEBINNED {b:g} taken as newstack's binning "
                     "(FULLIMAGE and OFFSET in the .xf's pixels); a stack binned before alignment needs the "
                     "alignment pixel size given")
    return 1.0, ""


def read_imod(path: str) -> ExternalAlignment:
    """An IMOD alignment: the .xf (one line per raw-stack section) with the tilt angles of the .tlt beside it (refined;
    else .rawtlt), the folder's tilt.com / newst.com when present and the per-view x tilts of the file tilt.com's
    XTILTFILE names (without a tilt.com, <name>.xtilt beside the .xf). As measured from IMOD's outputs
    (records/data/imod-centre-blackbox.json): the .xf's image centre (n - 1) / 2 and shift sign; OFFSET
    DELANG,DELXX adds DELANG to the angles and moves the tilt axis by +DELXX in the aligned views; x_tilt = the
    XTILTFILE value (0 without one) - XAXISTILT; FULLIMAGE = the aligned stack's size (aligned_size). DELXX and
    FULLIMAGE go to raw-stack pixels (the .xf's) by newst.com BINBYFACTOR / IMAGEBINNED (tilt's man page: IMAGEBINNED
    scales OFFSET and FULLIMAGE): com_pixel_factor's table."""
    name = series_name(path)
    xf = _numbers(path)
    if xf.ndim != 2 or xf.shape[1] < 6 or not len(xf):
        raise ValueError(f"{path}: not an IMOD .xf (six numbers per line)")
    M = xf[:, :4].reshape(-1, 2, 2)
    d = xf[:, 4:6]
    Mi = np.linalg.inv(M)
    tlt = _beside(path, name, (".tlt",)) or _beside(path, name, ("_fid.tlt",))
    raw = _beside(path, name, (".rawtlt",))
    tf = tlt or raw
    if not tf:
        raise ValueError(f"{path}: no tilt angles beside it ({name}.tlt or .rawtlt)")
    tilt = _numbers(tf).ravel()
    if len(tilt) != len(xf):
        raise ValueError(f"{path}: {len(xf)} transforms but {len(tilt)} tilt angles in {os.path.basename(tf)}")
    folder = os.path.dirname(os.path.abspath(path))
    tcp = next((p for p in (os.path.join(folder, "tilt.com"), os.path.join(folder, f"{name}_tilt.com"))
                if os.path.isfile(p)), "")
    tc = _com(tcp)
    ncp = next((p for p in (os.path.join(folder, "newst.com"), os.path.join(folder, f"{name}_newst.com"))
                if os.path.isfile(p)), "")
    nc = _com(ncp)
    notes = {"tilt_file": os.path.basename(tf)}
    image = None
    st = _beside(path, name, (".st", ".mrc", ".mrcs"))         # the raw stack beside the .xf: its size is exact - if it
    if st:                                                      # has one image per .xf line (a tomogram <name>.mrc
        import mrcfile                                          # beside it is not the stack)
        with mrcfile.mmap(st, permissive=True, mode="r") as m:
            if int(m.header.nz) == len(xf):
                image = (int(m.header.nx), int(m.header.ny))
                notes["stack_beside"] = os.path.basename(st)
    full = [float(v) for v in (tc.get("FULLIMAGE") or "").replace(",", " ").split()[:2]]
    unit, how = com_pixel_factor(_com_number(tc, "IMAGEBINNED", 1.0) or 1.0,
                                 None if not ncp else (_com_number(nc, "BINBYFACTOR", 1.0) or 1.0)
                                 * (_com_number(nc, "SHRINKBYFACTOR", 1.0) or 1.0),
                                 full if len(full) == 2 else None, image)
    if how:
        notes["com_pixels"] = how
    off = (tc.get("OFFSET") or "").replace(",", " ").split()        # OFFSET DELANG[,DELXX]
    offset = float(off[0]) if off else 0.0
    delxx = float(off[1]) * unit if len(off) > 1 else 0.0           # raw-stack pixels
    if offset:
        tilt = tilt + offset
        notes["tilt_offset_deg"] = offset
    if delxx:
        notes["delxx_px"] = delxx
    xt = np.zeros(len(xf))
    xtf = None
    if tc.get("XTILTFILE"):                                 # the file tilt.com names; without a tilt.com, <name>.xtilt
        p = os.path.join(folder, tc["XTILTFILE"].split()[0])        # (a tilt.com without XTILTFILE: tilt uses none)
        xtf = p if os.path.isfile(p) else None
    elif not tcp:
        xtf = _beside(path, name, (".xtilt",))
    if xtf:
        v = _numbers(xtf).ravel()
        if len(v) == len(xf):
            xt = v
            notes["xtilt_file"] = os.path.basename(xtf)
    xaxis = float((tc.get("XAXISTILT") or "0").replace(",", " ").split()[0])
    if xaxis:
        xt = xt - xaxis                                              # measured: b = XTILTFILE value - XAXISTILT
        notes["xaxistilt_deg"] = xaxis
    enabled = np.ones(len(xf), bool)
    for key in ("EXCLUDELIST", "EXCLUDELIST2"):
        if tc.get(key):
            for v in _ranges(tc[key]):
                if 1 <= v <= len(xf):
                    enabled[v - 1] = False
    if nc.get("EXCLUDESECTIONS"):
        for v in _ranges(nc["EXCLUDESECTIONS"]):              # newstack: 0-based sections left out
            if 0 <= v < len(xf):
                enabled[v] = False
    if image is None and tc.get("FULLIMAGE"):
        v = tc["FULLIMAGE"].replace(",", " ").split()
        image = (int(v[0]), int(v[1]))                      # the aligned stack's size: the raw images' when not turned
        if unit != 1.0:
            image = (int(round(image[0] * unit)), int(round(image[1] * unit)))
        if _turned(_angle2(M)):
            image = image[::-1]
            notes["fullimage"] = "the aligned stack's size, transposed (the .xf turns near 90 deg)"
    tomo = None
    if tc.get("THICKNESS") and image:
        b = float(tc.get("IMAGEBINNED", "1").split()[0] or 1)
        notes["imagebinned"] = b
        notes["thickness_px"] = float(tc["THICKNESS"].split()[0])       # in pixels of the binned aligned stack
    if nc.get("BINBYFACTOR"):
        notes["newstack_bin"] = float(nc["BINBYFACTOR"].split()[0])
    if raw and tlt:
        notes["rawtlt"] = _numbers(raw).ravel().tolist()
    sh = np.einsum("tij,tj->ti", Mi, np.array([delxx, 0.0]) - d)      # the axis at (n - 1) / 2 + DELXX in x
    return ExternalAlignment(name=name, format="imod", path=os.path.abspath(path), tilt_deg=tilt, z_rot=_angle2(Mi),
                             x_tilt=xt, shifts=sh, shift_unit="px", section=np.arange(len(xf)), enabled=enabled,
                             image_px=image, affine=Mi, centre="(n-1)/2", tomogram_a=tomo, notes=notes)


def centre_offset(image_px) -> np.ndarray:
    """(x, y) pixels from IMOD's image centre (n - 1) / 2 to the geometry's centre pixel n // 2 (tomo_extract.project_px)
    of images image_px = (nx, ny): 0.5 for an even axis, 0 for an odd one. IMOD's centre as measured from its
    programs' outputs (records/data/imod-centre-blackbox.json): newstack -xform turns even and odd images
    about (n - 1) / 2, and tilt's tilt axis crosses the aligned image at x = (nx - 1) / 2."""
    return np.array([n // 2 - (n - 1) / 2.0 for n in (int(image_px[0]), int(image_px[1]))])


def _turned(deg) -> bool:
    """newstack's output size for these .xf rotations (deg) is the input's transposed: every turn nearer +-90 deg than
    0 (newstack's man page; measured, records/data/imod-centre-blackbox.json: 90 deg swaps, 30 and 135 do
    not)."""
    a = np.radians(np.asarray(deg, np.float64).ravel())
    return bool(len(a)) and bool(np.all(np.abs(np.sin(a)) - np.abs(np.cos(a)) > 1e-12))


def aligned_size(image_px, z_rot) -> tuple:
    """(nx, ny) of the aligned stack newstack makes from raw images image_px = (nx, ny) with the .xf turns R(-z_rot):
    transposed when every turn is nearer +-90 deg than 0 (_turned). tilt.com FULLIMAGE must be this size (measured on
    a real series turned by 85.3 deg: FULLIMAGE of the aligned size gives tilt's plain reconstruction, CC 0.823 with
    Celeris's; of the raw size CC 0.259, records/data/imod-centre-blackbox.json)."""
    nx, ny = int(image_px[0]), int(image_px[1])
    return (ny, nx) if _turned(z_rot) else (nx, ny)


def write_imod(folder: str, name: str, tilt_deg, z_rot, shifts_px, x_tilt=None, image_px: tuple | None = None,
               raw_tilt_deg=None, thickness_px: int = 0, exclude=()) -> dict:
    """IMOD files of an alignment: <name>.xf (M = R(-z_rot), d = -M (shift - half pixel ... as read_imod inverts),
    <name>.tlt, <name>.xtilt (when any x tilt), <name>.rawtlt (raw_tilt_deg, when given) and a tilt.com with FULLIMAGE
    (the aligned stack's size, aligned_size) / THICKNESS / EXCLUDELIST. image_px: (nx, ny) of the raw tilt images.
    shifts_px: Celeris shifts in pixels of the images (image centre n // 2), written about
    IMOD's centre (n - 1) / 2 (centre_offset); the x tilts go to XTILTFILE (XAXISTILT 0), whose sign is the
    geometry's x_tilt as measured (records/data/imod-centre-blackbox.json)."""
    os.makedirs(folder, exist_ok=True)
    T = len(tilt_deg)
    # Celeris centre n // 2 -> IMOD's (n - 1) / 2: half a pixel for an even axis, none for an odd one
    s = np.asarray(shifts_px, np.float64).reshape(T, 2) + (centre_offset(image_px) if image_px else 0.5)
    M = _rot2(-np.asarray(z_rot, np.float64))
    d = -np.einsum("tij,tj->ti", M, s)
    out = {}
    p = os.path.join(folder, f"{name}.xf")
    _whole_text(p, "".join(f"{M[t, 0, 0]:12.7f}{M[t, 0, 1]:12.7f}{M[t, 1, 0]:12.7f}{M[t, 1, 1]:12.7f}"
                           f"{d[t, 0]:12.3f}{d[t, 1]:12.3f}\n" for t in range(T)))
    out["xf"] = p
    p = os.path.join(folder, f"{name}.tlt")
    _whole(p, lambda tmp: np.savetxt(tmp, np.asarray(tilt_deg, np.float64), fmt="%.2f"))
    out["tlt"] = p
    if raw_tilt_deg is not None:
        p = os.path.join(folder, f"{name}.rawtlt")
        _whole(p, lambda tmp: np.savetxt(tmp, np.asarray(raw_tilt_deg, np.float64), fmt="%.2f"))
        out["rawtlt"] = p
    if x_tilt is not None and np.any(np.abs(np.asarray(x_tilt)) > 1e-6):
        p = os.path.join(folder, f"{name}.xtilt")
        _whole(p, lambda tmp: np.savetxt(tmp, np.asarray(x_tilt, np.float64), fmt="%.2f"))
        out["xtilt"] = p
    lines = ["$tilt -StandardInput", f"InputProjections {name}.ali", f"OutputFile {name}_full_rec.mrc",
             f"TILTFILE {name}.tlt", "IMAGEBINNED 1", "RADIAL 0.35 0.035", "XAXISTILT 0.0", "MODE 2", "PERPENDICULAR",
             "SCALE 0.0 1.0", "SUBSETSTART 0 0", "AdjustOrigin"]
    if "xtilt" in out:
        lines.append(f"XTILTFILE {name}.xtilt")
    if image_px:
        fx, fy = aligned_size(image_px, -_angle2(np.round(M, 7)))      # the turns as written: read_imod's
        lines.append(f"FULLIMAGE {fx} {fy}")
    if thickness_px:
        lines.append(f"THICKNESS {int(thickness_px)}")
    ex = [int(e) + 1 for e in exclude]
    if ex:
        lines.append("EXCLUDELIST " + ",".join(str(e) for e in ex))
    p = os.path.join(folder, "tilt.com")
    _whole_text(p, "\n".join(lines) + "\n$if (-e ./savework) ./savework\n")
    out["tilt_com"] = p
    return out


# ----------------------------------------------------------------------------------------------- Warp
# The geometry is celeris.warp_geometry's (written from records/benchmarks/warp-blackbox-spec.md, "spec" below;
# measurement record records/data/warp-blackbox-fixtures.json). This section converts frames, image
# centres and units between it and Celeris's geometry, and reads / writes the files.
F_WARP = np.diag([1.0, 1.0, -1.0])
WARP_GRIDS = {tag: key for key, tag in wg.XML_GRIDS.items()}      # GridMovementX -> movement_x ...
IMAGE_GRIDS = ("GridMovementX", "GridMovementY", "GridVolumeWarpX", "GridVolumeWarpY", "GridVolumeWarpZ")   # grid_fields' input


def celeris_from_warp_tilts(angles, axis, level_x: float = 0.0, level_y: float = 0.0) -> tuple:
    """(x_tilt, y_tilt, z_rot) (T,) deg of Warp tilts: tomo_io.tilt_matrices(x_tilt, y_tilt, z_rot) = F M_k F with
    M_k = warp_geometry.tilt_matrices(angles, axis, level_x, level_y) (spec 2.2) and F = F_WARP.

    Spec 2.2's Ry(a) turns by -a (right-handed), so M_k = Rz(axis) Ry(-(angle + level_y)) Rx(level_x) in right-handed
    rotations; F Ry(b) F = Ry(-b), F Rx(a) F = Rx(-a), F Rz(c) F = Rz(c) give F M_k F = Rz(axis) Ry(angle + level_y)
    Rx(-level_x): x_tilt = -level_x, y_tilt = angle + level_y, z_rot = axis (tests/test_tomo_external.py checks the
    matrices against warp_geometry's)."""
    a = np.atleast_1d(np.asarray(angles, np.float64))
    z = np.broadcast_to(np.asarray(axis, np.float64), a.shape).copy()
    return np.full(a.shape, -float(level_x)), a + float(level_y), z


def warp_from_celeris_tilts(x_tilt, y_tilt, z_rot) -> dict:
    """Warp tilts of Celeris tilt columns, the inverse of celeris_from_warp_tilts with LevelAngleY = 0: angles =
    y_tilt, axis = z_rot, level_x = -x_tilt. Warp has one LevelAngleX per series: ValueError when x_tilt varies."""
    y = np.atleast_1d(np.asarray(y_tilt, np.float64))
    xt = np.broadcast_to(np.asarray(x_tilt, np.float64), y.shape)
    if y.size and np.ptp(xt) > 1e-3:
        raise ValueError("Warp has one x tilt per series (LevelAngleX); this alignment varies it per tilt")
    return dict(angles=y.copy(), axis=np.broadcast_to(np.asarray(z_rot, np.float64), y.shape).copy(),
                level_x=-float(xt[0]) if y.size else 0.0, level_y=0.0)


def warp_centre_a(image_px, apix: float) -> np.ndarray:
    """(x, y) Å from Celeris's image centre (pixel n // 2) to Warp's (pixel width_px / 2, spec 1.3 and 1.5: the same
    rule at any pixel size): 0 on an even axis, half a pixel on an odd one. A position x_w Å from Warp's centre is
    x_w + warp_centre_a Å from Celeris's: Celeris shift = AxisOffset + warp_centre_a."""
    return np.array([int(n) / 2.0 - int(n) // 2 for n in image_px]) * float(apix)


def warp_frame(X_a=None, R=None, volume_a=None):
    """Celeris tomogram positions (n, 3, Å from the centre) and particle rotations (n, 3, 3) in Warp's frame: X_w = F X,
    R_w = F R F (F = F_WARP, celeris_from_warp_tilts); with volume_a (Warp's tomogram size, Å) the positions are from the
    volume's corner, X_w + volume_a / 2 (spec 1.2, 1.4: P = c a - D / 2)."""
    out = []
    if X_a is not None:
        Xw = np.asarray(X_a, np.float64) @ F_WARP
        out.append(Xw + (np.asarray(volume_a, np.float64) / 2 if volume_a is not None else 0.0))
    if R is not None:
        out.append(F_WARP @ np.asarray(R, np.float64) @ F_WARP)
    return out[0] if len(out) == 1 else tuple(out)


def _xml_list(root, tag: str, conv=float):
    el = root.find(tag)
    if el is None or not (el.text or "").strip():
        return None
    return [conv(v) for v in el.text.strip().split("\n") if v.strip()]


def _grid_values(root, tag: str):
    """A grid's node values by Z (the tilt index): {z: mean value} of a (1 x 1 x T) grid; None if absent / flat."""
    el = root.find(tag)
    if el is None:
        return None
    vals = {}
    for n in el.findall("Node"):
        z = int(n.get("Z", 0))
        vals.setdefault(z, []).append(float(n.get("W", n.get("Value", "nan"))))
    if not vals:
        return None
    return {z: float(np.mean(v)) for z, v in vals.items()}


def _vec(s: str):
    if not s:
        return None
    v = [float(x) for x in re.split(r"[,\s]+", s.strip()) if x]
    return tuple(v) if v else None


def _positive(v, n: int):
    """The first n values of v when all are above 0, else None (WarpTools writes 0 for the dimension attributes)."""
    return tuple(float(x) for x in v[:n]) if v and len(v) >= n and min(v[:n]) > 0 else None


def read_warp(path: str) -> ExternalAlignment:
    """A Warp / WarpTools tilt series: its .xml (Angles, Dose, UseTilt, AxisAngle, AxisOffsetX/Y in Å, MoviePath,
    LevelAngleX/Y, GridCTF, the deformation grids) or, without one, its .tomostar (wrpMovieName, wrpAngleTilt,
    wrpAxisAngle, wrpAxisOffsetX/Y, wrpDose). A .tomostar given with an .xml of the same name in a sibling folder reads
    the .xml. Tilts: celeris_from_warp_tilts (spec 2.2); shifts = AxisOffset in Å from Warp's image centre (to_columns
    moves them to Celeris's, warp_centre_a). Grids are read by warp_geometry's reader (dense nodes, zero margins, spec
    3.1); one it refuses is listed as unreadable and the global alignment still imports."""
    name = series_name(path)
    if path.lower().endswith(".tomostar"):
        d = os.path.dirname(os.path.abspath(path))
        stem = os.path.basename(path)[: -len(".tomostar")]          # TS_01.mrc of TS_01.mrc.tomostar (WarpTools)
        for c in [os.path.join(f, x + ".xml") for x in dict.fromkeys((name, stem))
                  for f in (d, os.path.join(os.path.dirname(d), "warp_tiltseries"))]:
            if os.path.isfile(c):
                return read_warp(c)
        return _read_tomostar(path)
    root = ET.parse(path).getroot()
    if root.tag != "TiltSeries":
        raise ValueError(f"{path}: not a Warp tilt-series .xml (root <{root.tag}>)")
    ang = _xml_list(root, "Angles")
    if not ang:
        star = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(path))), "tomostar", name + ".tomostar")
        if os.path.isfile(star):
            return _read_tomostar(star)
        raise ValueError(f"{path}: no <Angles>")
    T = len(ang)
    axis = _xml_list(root, "AxisAngle") or [0.0] * T
    ox = _xml_list(root, "AxisOffsetX") or [0.0] * T
    oy = _xml_list(root, "AxisOffsetY") or [0.0] * T
    use = _xml_list(root, "UseTilt", lambda v: v.strip().lower() == "true") or [True] * T
    dose = _xml_list(root, "Dose")
    dose = np.asarray(dose, np.float64) if dose and len(dose) == T else None
    movies = _xml_list(root, "MoviePath", str)
    lx = float(root.get("LevelAngleX", 0) or 0)
    ly = float(root.get("LevelAngleY", 0) or 0)
    a = np.asarray(ang, np.float64)
    x_tilt, y_tilt, z_rot = celeris_from_warp_tilts(a, axis, lx, ly)
    al = ExternalAlignment(name=name, format="warp", path=os.path.abspath(path), tilt_deg=y_tilt, z_rot=z_rot,
                           x_tilt=x_tilt, shifts=np.c_[ox, oy].astype(np.float64), shift_unit="A",
                           enabled=np.asarray(use, bool), centre="width/2",
                           image_a=_positive(_vec(root.get("ImageDimensionsAngstrom", "")), 2),
                           movies=movies, dose=dose)
    al.warp = dict(angles=a, axis=np.asarray(z_rot), offset_x=np.asarray(ox, np.float64),
                   offset_y=np.asarray(oy, np.float64), level_x=lx, level_y=ly, dose=dose)
    al.notes["level_y"] = ly
    al.notes["frame"] = "Warp's tomogram frame is Celeris's mirrored in z (warp_frame)"
    if root.get("AreAnglesInverted") is not None:
        al.notes["angles_inverted"] = str(root.get("AreAnglesInverted")).lower() == "true"
    al.tomogram_a = _positive(_vec(root.get("VolumeDimensionsAngstrom", "")), 3)
    df = _grid_values(root, "GridCTF")
    if df:
        dd = _grid_values(root, "GridCTFDefocusDelta") or {}
        da = _grid_values(root, "GridCTFDefocusAngle") or {}
        u = np.array([df.get(t, np.nan) for t in range(T)])
        if np.isfinite(u).any() and len(df) > 1:
            delta = np.array([dd.get(t, 0.0) for t in range(T)])
            ang_ = np.array([da.get(t, 0.0) for t in range(T)])
            al.defocus = np.c_[(u + delta / 2) * 1e4, (u - delta / 2) * 1e4, ang_]
    grids, bad = {}, {}
    for g, key in WARP_GRIDS.items():
        el = root.find(g)
        if el is None:
            continue
        try:
            v = wg._read_grid(el, volume=key in wg.VOLUME_GRIDS)
        except (TypeError, ValueError) as e:     # nodes outside the grid, sparse, unreadable values or margins: the
            bad[g] = str(e)                      # global alignment still imports (the grids are only used when asked)
            al.notes.setdefault("local_grids_not_read", []).append(g)
            continue
        if not np.isfinite(v).all():
            bad[g] = f"{g} holds a value that is not finite"
            al.notes.setdefault("local_grids_not_read", []).append(g)
        elif np.abs(v).max() > 1e-6:             # (an unset grid: 1 x 1 x 1, value 0, spec 3.1)
            grids[g] = v
            al.notes.setdefault("local_grids_not_read", []).append(g)
    if grids or bad:
        al.grids = dict(grids)
        if bad:
            al.grids["unreadable"] = bad
    return al


def warp_series(al: ExternalAlignment, image_a=None, volume_a=None, grids: bool = True,
                tilt: int | None = None) -> wg.TiltSeries:
    """al's Warp parameters as a warp_geometry.TiltSeries. image_a (W, H) Å: the tilt images' size, which normalises
    GridMovement; volume_a (DX, DY, DZ) Å: the tomogram size of the Warp settings (tomo_dimensions x pixel size), which
    normalises GridVolumeWarp (spec 1, 3.2, 3.3). A grid whose size is not given is left out (and that size set to 1 Å,
    which nothing then reads); grids=False: the rigid model only.

    tilt k: a one-tilt series equal to row k of the whole series. Its grids are the whole series' grids evaluated along
    their time axis at row k's own coordinate (t = tilt_time()[k] for GridMovement, tau = dose_time()[k] for
    GridVolumeWarp, both of the whole series) with warp_geometry's 1D weights, leaving one node there; exact, since a
    grid value is a tensor product of 1D weights (spec 3.2, 3.3, 3.5)."""
    if al.warp is None:
        raise ValueError(f"{al.name}: not a Warp .xml alignment")
    kw = dict(al.warp)
    g = al.grids or {}
    if grids:
        for tag, key in WARP_GRIDS.items():
            if tag in g and ((tag.startswith("GridMovement") and image_a is not None)
                             or (tag.startswith("GridVolumeWarp") and volume_a is not None)):
                kw[key] = g[tag]
    sizes = dict(image_dims_a=tuple(image_a) if image_a is not None else (1.0, 1.0),
                 volume_dims_a=tuple(volume_a) if volume_a is not None else (1.0, 1.0, 1.0))
    full = wg.TiltSeries(**sizes, **kw)
    if tilt is None:
        return full
    k = int(tilt)
    one = {name: np.asarray(getattr(full, name))[k:k + 1] for name in ("angles", "axis", "offset_x", "offset_y")}
    for key in wg.CUBIC_GRIDS + wg.VOLUME_GRIDS:
        grid = getattr(full, key)
        if grid is None or grid.shape[0] == 1:
            one[key] = grid
        elif key in wg.CUBIC_GRIDS:
            one[key] = np.tensordot(wg.natural_cubic_weights(full.tilt_time()[k], grid.shape[0]), grid, 1)[None]
        else:
            one[key] = np.tensordot(wg.multilinear_weights(full.dose_time()[k], grid.shape[0]), grid, 1)[None]
    return wg.TiltSeries(level_x=full.level_x, level_y=full.level_y, **sizes, **one)


def grid_shifts(al: ExternalAlignment, k: int, X: np.ndarray, volume_a, image_a) -> np.ndarray:
    """The image displacement (P, 2) Å that Warp's deformation grids add to the points X (P, 3) (Celeris frame, Å from
    the tomogram centre) in alignment row k (XML order): warp_geometry.project with the grids minus project without
    them (spec 2.3, 3.2-3.4), at X_w = F X. Image x / y are the same axes in both programs (x = column, y = row, spec
    1.3), and a difference of two positions does not depend on the image centre. volume_a: Warp's tomogram size (Å;
    None: no volume warp); image_a: the tilt images' size (Å; needed for a GridMovement)."""
    g = al.grids or {}
    if image_a is None and ("GridMovementX" in g or "GridMovementY" in g):
        raise ValueError(f"{al.name}: GridMovement needs the tilt images' size")
    Xw = np.asarray(X, np.float64) @ F_WARP
    full = wg.project(warp_series(al, image_a, volume_a, tilt=k), Xw)[:, 0]
    rigid = wg.project(warp_series(al, grids=False, tilt=k), Xw)[:, 0]
    return full - rigid


def check_grids(al: ExternalAlignment, image_a=None, volume_a=None) -> None:
    """Refuses (ValueError) the Warp grids grid_fields cannot evaluate within the measured rules: unreadable ones (sparse,
    duplicate or out-of-range nodes, non-zero margins: spec 3.1, 8), a GridMovement without the tilt images' size, and
    a volume warp over time without a Dose list that varies (spec 3.3, 5). The .xml's ImageDimensionsAngstrom /
    VolumeDimensionsAngstrom play no part: WarpTools' positions do not depend on them (spec 1)."""
    g = al.grids or {}
    used = [c for c in IMAGE_GRIDS if c.startswith("GridMovement") or volume_a is not None]  # (no size: no volume warp)
    bad = {k: v for k, v in (g.get("unreadable") or {}).items() if k in used}
    if bad:
        raise ValueError(f"{al.name}: Warp grids {', '.join(bad)} cannot be read ({next(iter(bad.values()))}); "
                         "import with alignment_grids off")
    move = "GridMovementX" in g or "GridMovementY" in g
    vol = volume_a is not None and any(c in g for c in ("GridVolumeWarpX", "GridVolumeWarpY", "GridVolumeWarpZ"))
    if move and image_a is None:
        raise ValueError(f"{al.name}: GridMovement needs the tilt images' size")
    if vol and any(c in g and g[c].shape[0] > 1 for c in ("GridVolumeWarpX", "GridVolumeWarpY", "GridVolumeWarpZ")):
        d = al.dose
        if d is None or len(d) != len(al.tilt_deg) or not np.isfinite(d).all() or np.ptp(d) <= 0:
            raise ValueError(f"{al.name}: GridVolumeWarp changes over the exposure, and the .xml has no Dose list that "
                             "varies; import with alignment_grids off")


def movement_nodes(al: ExternalAlignment) -> tuple[int, int] | None:
    """(nx, ny) nodes of Warp's GridMovement (Width, Height; M's are 6 x 4), None without one."""
    g = (al.grids or {}).get("GridMovementX", (al.grids or {}).get("GridMovementY"))
    return None if g is None else (int(g.shape[-1]), int(g.shape[-2]))


def grid_nodes(al: ExternalAlignment, spec="auto") -> tuple[int, int]:
    """The image-warp grid TomoImport fits Warp's local model with: spec "auto" = GridMovement's node counts (at
    least 3 per axis, at most tomo_warp.MAX_NODES; 3 x 3 without a GridMovement), else "NX x NY" / one number."""
    from .tomo_warp import MAX_NODES, parse_dims
    if str(spec).strip().lower() not in ("auto", ""):
        return parse_dims(spec)
    m = movement_nodes(al)
    if m is None:
        return GRID_N, GRID_N
    return tuple(int(min(max(v, GRID_N), MAX_NODES)) for v in m)


GRID_N = 3                  # alignment_grids "image" before alignment_grid_nodes (TomoImport version < 3): 3 x 3
GRID_SAMPLES = 24           # points per image axis the field is fitted to (x 3 depths)


def grid_fields(al: ExternalAlignment, k: np.ndarray, A: np.ndarray, shifts: np.ndarray, en: np.ndarray,
                shape: tuple, apix: float, volume_a, grid=(GRID_N, GRID_N)) -> tuple[list, np.ndarray, dict]:
    """Warp's GridMovement + GridVolumeWarp as per-tilt image warps: for each tilt row (alignment row k, matrix A,
    shift shifts, enabled en) a tomo_warp field on `grid` (nx, ny) nodes (grid_nodes: GridMovement's own size by
    default) fitted by least squares to grid_shifts at points over the tilt image (GRID_SAMPLES^2 positions at the
    tomogram centre plane and +- 1/8 of the Warp tomogram's depth), at the positions TomoExtract reads it (the
    alignment shift plus the field's mean, which goes there). GridMovement is normalised by the tilt images' size
    (shape x apix, spec 1, 3.2), GridVolumeWarp by volume_a. Returns ([(grid, V) or None] mean zero over the nodes,
    the means (T, 2) Å for the tilts' shifts, info: the rms of the model and of what the field leaves, Å). Not
    representable here: the volume warp's change with depth beyond that fit (a 2D field is the same at every depth),
    and GridAngle (it changes particle orientations only, spec 4)."""
    from .tomo_warp import field_weights, split_mean, grid_of
    gn = grid_of(*grid)
    ny, nx = shape
    image_a = (nx * apix, ny * apix)
    T = len(k)
    fields, means = [None] * T, np.zeros((T, 2))
    vz = float(np.asarray(volume_a, np.float64)[2]) if volume_a is not None else 0.0
    gx = (np.linspace(0, nx - 1, GRID_SAMPLES) - nx // 2) * apix     # tilt-image pixels 0 .. n - 1 (field_weights' span)
    gy = (np.linspace(0, ny - 1, GRID_SAMPLES) - ny // 2) * apix
    tot = [0.0, 0.0, 0]
    for r in range(T):
        if k[r] < 0 or not en[r]:
            continue
        # points whose image (at this tilt) covers the tilt image: in-plane grid turned back by the tilt
        Ai = np.linalg.inv(A[r])
        pts = []
        for zz in (-vz / 8, 0.0, vz / 8):
            Y = np.stack(np.meshgrid(gx, gy, indexing="xy"), -1).reshape(-1, 2) - shifts[r]
            # X with [A X]_xy = Y at depth (A X)_z = zz
            pts.append(np.c_[Y, np.full(len(Y), zz)] @ Ai.T)
        X = np.concatenate(pts)
        d = grid_shifts(al, int(k[r]), X, volume_a, image_a)
        xy0 = (X @ A[r][:2].T + shifts[r]) / apix + np.array([nx // 2, ny // 2])
        m = np.zeros(2)
        for _ in range(4):                       # the mean goes into the tilt's shift, so the field is read at the
            W = field_weights(xy0 + m / apix, shape, gn)            # position that includes it (plan_series)
            V = np.linalg.lstsq(W, d, rcond=None)[0]
            m, rest = split_mean((gn, V))
        fields[r], means[r] = rest, m
        tot[0] += float((d ** 2).sum())
        tot[1] += float(((d - W @ V) ** 2).sum())
        tot[2] += len(d)
    n = max(tot[2], 1)
    return fields, means, dict(grid=f"{grid[0]}x{grid[1]}", model_rms_a=round(math.sqrt(tot[0] / n), 3),
                               left_rms_a=round(math.sqrt(tot[1] / n), 3))


def _read_tomostar(path: str) -> ExternalAlignment:
    from .star import read_star
    blocks = read_star(path)
    df = next(iter(blocks.values()))
    T = len(df)
    col = lambda c, default=0.0: df[c].to_numpy(np.float64) if c in df else np.full(T, default)
    if "wrpAngleTilt" not in df:
        raise ValueError(f"{path}: no wrpAngleTilt column (a Warp .tomostar)")
    x_tilt, y_tilt, z_rot = celeris_from_warp_tilts(col("wrpAngleTilt"), col("wrpAxisAngle"))
    return ExternalAlignment(name=series_name(path), format="warp", path=os.path.abspath(path),
                             tilt_deg=y_tilt, z_rot=z_rot, x_tilt=x_tilt,
                             shifts=np.c_[col("wrpAxisOffsetX"), col("wrpAxisOffsetY")], shift_unit="A",
                             centre="width/2",
                             movies=df["wrpMovieName"].astype(str).tolist() if "wrpMovieName" in df else None,
                             dose=col("wrpDose") if "wrpDose" in df else None)


def write_warp(folder: str, name: str, tilt_deg, z_rot, shifts_a, movies, dose, x_tilt=None, use=None,
               image_a: tuple | None = None, volume_a: tuple | None = None, defocus=None, apix: float = 0.0,
               kv: float = 300.0, cs_mm: float = 2.7, amp_contrast: float = 0.07, angles_inverted: bool = False) -> dict:
    """A Warp tilt series of an alignment: <folder>/tomostar/<name>.tomostar (wrpMovieName, wrpAngleTilt,
    wrpAxisAngle, wrpAxisOffsetX/Y, wrpDose) and <folder>/warp_tiltseries/<name>.xml (Angles, Dose, UseTilt,
    AxisAngle, AxisOffsetX/Y, MoviePath, GridCTF ...), the inverse of read_warp: tilts by warp_from_celeris_tilts
    (Angles = y_tilt, AxisAngle = z_rot, LevelAngleX = -x_tilt, one per series), AxisOffset = shift - warp_centre_a
    (Celeris's image centre n // 2 -> Warp's n / 2; the image size in pixels is image_a / apix, so image_a needs
    apix; without image_a the shifts are written as they are, right for even sizes only). shifts_a: Celeris shifts, Å. defocus (T, 3): U, V (Å), angle
    (deg) or None. image_a / volume_a are recorded as ImageDimensionsAngstrom / VolumeDimensionsAngstrom (for read_back;
    WarpTools' positions do not depend on them, spec 1). angles_inverted: Warp's AreAnglesInverted (True for a defocus
    handedness of +1). Layout: that of spec 3.1 for every element written (root attributes, one value per line, grid
    nodes X fastest), but fewer elements and attributes than WarpTools writes, no byte-order mark, PlaneNormal 0, 0, 1."""
    from .star import write_star
    import pandas as pd
    T = len(tilt_deg)
    try:
        tilts = warp_from_celeris_tilts(np.zeros(T) if x_tilt is None else x_tilt, tilt_deg, z_rot)
    except ValueError as e:
        raise ValueError(f"{name}: {e}") from None
    ang, axis, lx = tilts["angles"], tilts["axis"], tilts["level_x"]
    use = np.ones(T, bool) if use is None else np.asarray(use, bool)
    sh = np.asarray(shifts_a, np.float64).reshape(T, 2)
    if image_a:
        if not apix > 0:
            raise ValueError(f"{name}: image_a needs apix (the image size in pixels sets Warp's image centre)")
        sh = sh - warp_centre_a([round(float(v) / apix) for v in image_a[:2]], apix)
    os.makedirs(os.path.join(folder, "tomostar"), exist_ok=True)
    os.makedirs(os.path.join(folder, "warp_tiltseries"), exist_ok=True)
    star = os.path.join(folder, "tomostar", f"{name}.tomostar")
    write_star(star, {"": pd.DataFrame(dict(wrpMovieName=list(movies), wrpAngleTilt=np.round(ang, 4),
                                            wrpAxisAngle=np.round(axis, 4),
                                            wrpAxisOffsetX=np.round(sh[:, 0], 4), wrpAxisOffsetY=np.round(sh[:, 1], 4),
                                            wrpDose=np.round(np.asarray(dose, np.float64), 4)))})
    fmt = lambda v: "\n".join(repr(float(x)) if not isinstance(x, (bool, np.bool_)) else str(bool(x)) for x in v)
    root = ET.Element("TiltSeries", dict(DataDirectory="", AreAnglesInverted=str(bool(angles_inverted)),
                                          PlaneNormal="0, 0, 1",
                                          LevelAngleX=repr(lx), LevelAngleY="0", Bfactor="0", Weight="1",
                                          MagnificationCorrection="1, 0, 0, 1",
                                          UnselectFilter="False", UnselectManual="null",
                                          CTFSpecimenThicknessAngstrom="0", CTFResolutionEstimate="0"))
    if image_a:
        root.set("ImageDimensionsAngstrom", f"{float(image_a[0])}, {float(image_a[1])}")
    if volume_a:
        root.set("VolumeDimensionsAngstrom", ", ".join(str(float(v)) for v in volume_a))
    for tag, vals in (("Angles", ang), ("Dose", dose), ("UseTilt", use), ("AxisAngle", axis), ("AxisOffsetX", sh[:, 0]),
                      ("AxisOffsetY", sh[:, 1])):
        ET.SubElement(root, tag).text = fmt(vals)
    ET.SubElement(root, "MoviePath").text = "\n".join(str(m) for m in movies)
    ctf = ET.SubElement(root, "CTF")
    dmean = float(np.nanmean(np.asarray(defocus)[:, :2]) / 1e4) if defocus is not None else 0.0
    for k, v in (("PixelSize", apix or 1.0), ("PixelSizeDeltaPercent", 0), ("PixelSizeAngle", 0), ("Cs", cs_mm),
                 ("Voltage", kv), ("Amplitude", amp_contrast), ("Defocus", dmean), ("DefocusDelta", 0),
                 ("DefocusAngle", 0), ("PhaseShift", 0), ("Bfactor", 0), ("Scale", 1)):
        ET.SubElement(ctf, "Param", dict(Name=k, Value=repr(float(v))))
    if defocus is not None:
        dfa = np.asarray(defocus, np.float64)
        for tag, vals in (("GridCTF", (dfa[:, 0] + dfa[:, 1]) / 2 / 1e4), ("GridCTFDefocusDelta", (dfa[:, 0] - dfa[:, 1]) / 1e4),
                          ("GridCTFDefocusAngle", dfa[:, 2])):
            g = ET.SubElement(root, tag, dict(Width="1", Height="1", Depth=str(T)))
            for t, v in enumerate(vals):
                ET.SubElement(g, "Node", dict(X="0", Y="0", Z=str(t), Value=repr(float(v))))
    ET.indent(root, "\t")
    xml = os.path.join(folder, "warp_tiltseries", f"{name}.xml")
    _whole(xml, lambda tmp: ET.ElementTree(root).write(tmp, encoding="utf-8", xml_declaration=True))
    return dict(tomostar=star, xml=xml)


# ----------------------------------------------------------------------------------------------- reading any
def read_alignment(path: str, fmt: str = "auto") -> ExternalAlignment:
    fmt = fmt if fmt != "auto" else EXTS.get(os.path.splitext(path)[1].lower(), "")
    if fmt == "aretomo":
        return read_aln(path)
    if fmt == "imod":
        return read_imod(path)
    if fmt == "warp":
        return read_warp(path)
    raise ValueError(f"{path}: not an alignment file Celeris reads (.aln, .xf, Warp .xml / .tomostar)")


def find_alignments(spec: str, fmt: str = "auto") -> dict[str, str]:
    """{series name: alignment file} from a folder (searched recursively) or a pattern. Of several files for one
    series the .aln, then the .xf, then the Warp .xml, then the .tomostar is taken (an etomo folder also holds
    _fid.xf / .prexf / _xf files of earlier steps: only <name>.xf / <name>_st.xf count)."""
    from .moviejobs import _wsl
    p = _wsl(spec)
    if os.path.isdir(p):
        cands = [f for e in EXTS for f in glob.glob(os.path.join(p, "**", "*" + e), recursive=True)]
    else:
        cands = sorted(glob.glob(p, recursive=True))
    rank = {"aretomo": 0, "imod": 1, "warp": 2}
    out, best = {}, {}
    for f in sorted(cands):
        ext = os.path.splitext(f)[1].lower()
        kind = EXTS.get(ext)
        if kind is None or (fmt != "auto" and kind != fmt):
            continue
        b = os.path.basename(f)
        if re.search(r"\.tmp\d+_\d+\.[^.]+$", b):          # (a file being written: project._atomic's temporary name)
            continue
        if kind == "imod" and re.search(r"(_fid|_tmp|_xf|\.prexf|_patch)\.xf$|\.prexf$", b):
            continue
        if kind == "warp" and ext == ".xml" and "TiltSeries" not in _first_tag(f):
            continue
        name = series_name(f)
        key = (rank[kind], 1 if ext == ".tomostar" else 0)
        if name not in best or key < best[name]:
            best[name], out[name] = key, f
    return out


def _first_tag(path: str) -> str:
    try:
        with open(path, "rb") as fh:
            raw = fh.read(800)
        # a Warp .xml may be UTF-16 or UTF-8 with a byte-order mark (WarpTools 2.0.0: UTF-8, warp-blackbox-spec 3.1)
        enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
        head = raw.decode(enc, errors="replace")
        m = re.search(r"<([A-Za-z_]\w*)[\s>]", head.split("?>", 1)[-1])
        return m.group(1) if m else ""
    except OSError:
        return ""


# ----------------------------------------------------------------------------------------------- matching
def match_rows(al: ExternalAlignment, table, by_section: bool) -> np.ndarray:
    """For each tilt (row of `table`: a series' tilts, acquisition order) the row of the alignment that describes it,
    -1 for tilts the alignment does not have. by_section: tilts are sections of the stack the alignment was made
    on (z_value = section)."""
    n = len(table)
    out = np.full(n, -1, np.int64)
    if by_section and al.section is not None:
        pos = {int(s): i for i, s in enumerate(al.section)}
        z = np.asarray(table["z_value"]).astype(int)
        out[:] = [pos.get(int(v), -1) for v in z]
        if (out >= 0).sum() >= min(n, len(al.section)) * 0.9:
            return out
        out[:] = -1
    if al.movies and "movie" in table:
        base = lambda s: os.path.splitext(os.path.basename(str(s).replace("\\", "/")))[0]
        pos = {base(m): i for i, m in enumerate(al.movies)}
        hit = [pos.get(base(m), -1) for m in table["movie"]]
        if sum(h >= 0 for h in hit) >= 0.9 * min(n, len(al.movies)):
            return np.array(hit, np.int64)
    ours = np.asarray(table["tilt_deg"], np.float64)
    theirs = np.asarray(al.notes.get("rawtlt") or al.tilt_deg, np.float64)
    if al.format == "warp":                          # Warp's angle is the stage tilt; its sign is the nominal one
        theirs = np.asarray(al.tilt_deg, np.float64) - float(al.notes.get("level_y", 0.0))
    # a common tilt offset in the file's angles (AreTomo's alpha offset in its TILT column, IMOD's tilt.com OFFSET in
    # a .tlt without a .rawtlt; lamellae: 6 - 12 deg) is not a mismatch: the pairing is judged about the median
    # difference, and the nearest-angle route takes the known offset out first. Judged by the raw difference, an
    # offset >= 3 deg failed the rank pairing and every tilt took a neighbour's row (41 tilts, 3.2 deg: 40 of 40
    # matched tilts wrong), and below 3 deg on a symmetric scheme the two signs tied to within the stage angles'
    # noise (196 of 400 simulated series paired theta with the row of -theta and turned the hand)
    known = 0.0
    if not al.notes.get("rawtlt") and al.format != "warp":
        try:
            known = float(al.notes.get("alphaoffset") or al.notes.get("tilt_offset_deg") or 0.0)
        except (TypeError, ValueError):
            known = 0.0
    best = None
    for sign in (1.0, -1.0):                         # a file whose angles are the nominal ones negated pairs by -angle
        k = _match_angles(ours, sign * theirs, sign * known)
        ok = k >= 0
        if ok.any():
            d = sign * theirs[k[ok]] - ours[ok]
            m = float(np.median(d))
            # the offset the pairing needs beyond the file's own stated one, plus the spread about it: a lopsided
            # range negated also pairs by rank as "the nominal angles moved by max + min" (-48..60 negated: 12 deg)
            err = min(abs(m), abs(m - sign * known)) + float(np.mean(np.abs(d - m)))
        else:
            err = np.inf
        # the negated pairing only when it pairs more tilts or fits clearly better (a symmetric scheme fits both)
        if best is None or ok.sum() > best[1] or (ok.sum() == best[1] and err < best[2] - SIGN_MARGIN_DEG):
            best = (k, int(ok.sum()), err, sign)
    if best[3] < 0:
        al.notes["angles_negated"] = True
    return best[0]


SIGN_MARGIN_DEG = 0.25      # match_rows: the negated pairing must fit better than the plain one by this much (deg)


def _match_angles(ours: np.ndarray, theirs: np.ndarray, offset: float = 0.0) -> np.ndarray:
    """Row of `theirs` for each of `ours` (-1: none). Same count: by rank of angle, accepted when the differences
    agree within 3 deg about their median (refined angles drift from nominal; a common offset is allowed). Else the
    nearest angle within half a tilt step, after the known common `offset` of theirs is taken out."""
    n = len(ours)
    out = np.full(n, -1, np.int64)
    if len(theirs) == n:                              # same tilts: by rank of angle (refined angles drift from nominal)
        out[np.argsort(ours, kind="stable")] = np.argsort(theirs, kind="stable")
        d = theirs[out] - ours
        if np.all(np.abs(d - np.median(d)) < 3.0):
            return out
        out[:] = -1
    step = np.min(np.diff(np.unique(np.round(ours, 2)))) if n > 1 else 1.0
    tol = 0.5 * step
    best = None
    for off in dict.fromkeys((0.0, float(offset))):    # as written, then with the known offset out: the better pairing
        k = np.full(n, -1, np.int64)                   # (whether a file's angles carry its offset is the writer's choice)
        t = theirs - off
        used = set()
        for i in np.argsort(np.abs(ours)):
            d = np.abs(t - ours[i])
            j = int(np.argmin(d))
            if d[j] < tol and j not in used:
                k[i] = j
                used.add(j)
        ok = k >= 0
        key = (int(ok.sum()), -(float(np.mean(np.abs(t[k[ok]] - ours[ok]))) if ok.any() else np.inf))
        if best is None or key > best[0]:
            best = (key, k)
    return best[1]


def to_columns(al: ExternalAlignment, table, image_shape: tuple, apix: float, by_section: bool = False,
               alignment_apix: float = 0.0) -> tuple[dict, dict]:
    """The alignment as Celeris tilt columns for one series: (cols, info). cols: x_tilt, y_tilt, z_rot, x_shift_a,
    y_shift_a, mag, enabled (tilts the alignment leaves out or lacks are disabled), defocus_u / defocus_v /
    defocus_angle where the alignment has them, warp (per tilt (n, V) or None: IMOD's magnification / stretch);
    info: the scale, matched rows, what was not applied. image_shape (ny, nx) and apix (Å) of the series' tilt images;
    alignment_apix (Å) of the images the alignment was made on, 0: from the alignment's image size (else the same)."""
    ny, nx = int(image_shape[0]), int(image_shape[1])
    n = len(table)
    k = match_rows(al, table, by_section)
    info = dict(format=al.format, file=al.path, matched=int((k >= 0).sum()), tilts=n, notes=dict(al.notes))
    if (k >= 0).sum() == 0:
        raise ValueError(f"{al.name}: none of the {n} tilts matches a row of {os.path.basename(al.path)}")
    scale_note = ""
    if al.shift_unit == "px":
        if alignment_apix > 0:
            a_apix = float(alignment_apix)
            scale_note = "given"
        elif al.image_px:
            fx, fy = nx / al.image_px[0], ny / al.image_px[1]
            if al.format == "imod" and abs(nx / al.image_px[1] - ny / al.image_px[0]) < abs(fx - fy) and \
                    abs(nx / al.image_px[1] - ny / al.image_px[0]) <= SIZE_TOL * max(fx, fy):
                fx = fy = nx / al.image_px[1]     # a tilt.com FULLIMAGE of the aligned (turned) stack: its scale holds
                scale_note = "the alignment's image size read transposed (a tilt.com FULLIMAGE of the other stack)"
            if abs(fx - fy) > SIZE_TOL * max(fx, fy):
                if abs(nx / al.image_px[1] - ny / al.image_px[0]) <= SIZE_TOL * max(fx, fy):
                    raise ValueError(f"{al.name}: the alignment's images are {al.image_px[0]} x {al.image_px[1]} px, "
                                     f"the tilt images {nx} x {ny}: transposed - the alignment was made on other images")
                raise ValueError(f"{al.name}: the alignment's images are {al.image_px[0]} x {al.image_px[1]} px, the "
                                 f"tilt images {nx} x {ny}: not the same field of view")
            a_apix = apix * fx
            scale_note = scale_note or f"{al.image_px[0]} x {al.image_px[1]} px images"
        else:
            a_apix = apix
            scale_note = "assumed equal to the tilt images'"
        sh = al.shifts * a_apix
        info["alignment_apix"] = a_apix
    else:                                         # Å (Warp): used as written at any pixel size (spec 1.5)
        sh = np.asarray(al.shifts, np.float64).copy()
        info["alignment_apix"] = 0.0
    info["scale"] = scale_note
    if al.centre == "(n-1)/2":
        sh = sh - centre_offset((nx, ny)) * apix  # IMOD's image centre (n - 1) / 2: Celeris's n // 2
    elif al.centre == "width/2":
        sh = sh + warp_centre_a((nx, ny), apix)   # Warp's image centre n / 2 (spec 1.3): Celeris's n // 2
    y = al.tilt_deg
    ok = k >= 0
    kk = np.where(ok, k, 0)
    cols = dict(x_tilt=np.where(ok, al.x_tilt[kk], 0.0), y_tilt=np.where(ok, y[kk], np.nan),
                z_rot=np.where(ok, al.z_rot[kk], np.nan), x_shift_a=np.where(ok, sh[kk, 0], np.nan),
                y_shift_a=np.where(ok, sh[kk, 1], np.nan))
    en = ok.copy()
    if al.enabled is not None:
        en &= np.where(ok, al.enabled[kk], False)
    if al.format == "aretomo" and al.notes.get("dark_sections"):
        pass                                      # (dark sections have no row: unmatched above)
    cols["enabled"] = en
    mag = np.ones(n)
    warps = [None] * n
    if al.affine is not None:
        Mi = al.affine[kk]
        det = np.linalg.det(Mi)
        mag = np.where(ok, np.sqrt(np.abs(det)), 1.0)
        R = _rot2(cols["z_rot"])
        from .tomo_warp import node_px, split_mean
        nodes = node_px((ny, nx), 2)
        c_px = np.array([nx / 2, ny / 2])
        for t in np.flatnonzero(ok):
            K = R[t].T @ Mi[t]                    # Mi = R K
            if np.abs(K - np.eye(2)).max() < MAG_TOL:
                continue
            # x - c = R p + s + w(x), w(x) = (I - R M)(x - c - s): exact for an affine field on the 2 x 2 grid
            L = np.eye(2) - R[t] @ np.linalg.inv(Mi[t])
            s = np.array([cols["x_shift_a"][t], cols["y_shift_a"][t]])
            V = ((nodes - c_px) * apix - s) @ L.T
            m, f = split_mean((2, V))
            cols["x_shift_a"][t] += m[0]
            cols["y_shift_a"][t] += m[1]
            warps[t] = f
        info["mag_range"] = [float(mag[ok].min()), float(mag[ok].max())]
    cols["mag"] = mag
    cols["warp"] = warps
    if al.defocus is not None:
        d = np.where(ok[:, None], al.defocus[kk], np.nan)
        cols.update(defocus_u=d[:, 0], defocus_v=d[:, 1], defocus_angle=d[:, 2])
    if al.dose is not None and len(al.dose) == len(al.tilt_deg):
        cols["pre_exposure"] = np.where(ok, np.asarray(al.dose, np.float64)[kk], np.nan)
    info["disabled"] = int((~en).sum())
    return cols, info


def dose_unusable(ts_set, ts: int, pre) -> str | None:
    """Why an alignment's per-tilt pre-exposures (per row of the series, NaN unknown) carry no dose, or None: all the
    same (a Warp import without a dose: all 0), or not rising over the acquisition order (median step <= 0)."""
    if pre is None:
        return None
    rows = ts_set.rows(ts)
    pre = np.asarray(pre, np.float64)
    ok = np.isfinite(pre)
    if ok.sum() < 2:
        return None
    order = np.asarray(ts_set.tilts["order"])[rows] if "order" in ts_set.tilts else np.arange(len(rows))
    o = np.argsort(order[ok], kind="stable")
    v = pre[ok][o]
    if np.ptp(v) <= 1e-6:
        return f"every tilt has {v[0]:g} e/A^2"
    if float(np.median(np.diff(v))) <= 0:
        return "it does not rise over the acquisition order"
    return None


def apply_dose(ts_set, ts: int, pre) -> dict:
    """Pre-exposures (e/Å^2) of a series' tilts (pre: per row of the series, NaN where unknown - those keep theirs):
    pre_exposure set, each tilt's dose = the step to the next pre-exposure in acquisition order (the last: the median
    step), the series' dose_per_tilt = that median. {} when no row is known; else what changed."""
    rows = ts_set.rows(ts)
    pre = np.asarray(pre, np.float64)
    ok = np.isfinite(pre)
    if not ok.any():
        return {}
    old = np.asarray(ts_set.tilts["pre_exposure"], np.float64)[rows].copy()
    new = np.where(ok, pre, old)
    order = np.asarray(ts_set.tilts["order"])[rows] if "order" in ts_set.tilts else np.arange(len(rows))
    o = np.argsort(order, kind="stable")
    steps = np.diff(new[o])
    med = float(np.median(steps)) if len(steps) else 0.0
    dose = np.empty(len(rows))
    dose[o] = np.append(steps, med)
    ts_set.tilts["pre_exposure"][rows] = new
    if "dose" in ts_set.tilts:
        ts_set.tilts["dose"][rows] = dose
    ser = ts_set.series[ts]
    before = float(ser.get("dose_per_tilt") or 0.0)
    ser["dose_per_tilt"] = med
    return dict(source="alignment", per_tilt=round(med, 4), before=round(before, 4), tilts=int(ok.sum()),
                first=round(float(np.nanmin(new)), 4), order_differs=bool((steps < -1e-6).any()))


def image_shape_of(project, ts_set, ts: int) -> tuple[tuple, float]:
    """((ny, nx), apix) of a series' tilt images: its first micrograph, else its stack."""
    import mrcfile
    ser = ts_set.series[ts]
    r = ts_set.rows(ts)
    path = None
    for row in r:
        path = ts_set.file(project, ts, "micrograph", row) if project is not None else None
        if path and os.path.isfile(path):
            break
        path = None
    if path is None:
        st = ts_set.series_file(project, ts, "stack") if project is not None else ser.get("stack", "")
        path = st if st and os.path.isfile(st) else None
    if path is None:
        raise ValueError(f"{ser['name']}: no tilt image or stack to read the image size from")
    with mrcfile.mmap(path, permissive=True, mode="r") as m:
        nx, ny = int(m.header.nx), int(m.header.ny)
        hdr = float(m.voxel_size.x)
    return (ny, nx), float(ser.get("mic_apix") or hdr or ser.get("apix") or 0)


def apply_alignments(project, ts_set, spec: str, fmt: str = "auto", alignment_apix: float = 0.0, log=print,
                     dose: str = "keep", grids: str = "off", volume_a=None, grid_nodes_spec="auto") -> dict:
    """Every series of ts_set with an alignment file in `spec` (matched by name) gets its alignment (tilt columns,
    `aligned`, `alignment` record, image warps, defocus when the file has it); series without one stay as they
    were. dose "alignment": the file's per-tilt pre-exposure (Warp Dose / wrpDose) replaces the series' own where
    the file has one (apply_dose); "keep": the series' own. grids "image": Warp's GridMovement + GridVolumeWarp as
    per-tilt image warps (grid_fields on grid_nodes(al, grid_nodes_spec): M's own GridMovement size by default;
    volume_a: the Warp tomogram's size in Å, None: no volume warp - never the .xml's VolumeDimensionsAngstrom, spec 1);
    "off": not imported. Returns the
    summary part: per series what was read."""
    from .tomo_io import CTF_ANGLE_MODEL
    from .tomo_warp import write_warp
    files = find_alignments(spec, fmt)
    if not files:
        raise ValueError(f"no alignment files (.aln, .xf, Warp .xml / .tomostar) at {spec}")
    T = len(ts_set.tilts["ts"])
    for c in ("x_tilt", "y_tilt", "z_rot", "x_shift_a", "y_shift_a", "mag"):
        if c not in ts_set.tilts:
            ts_set.tilts[c] = np.full(T, np.nan if c != "mag" else 1.0, np.float32)
    per, missing, fields, warns = [], [], {}, []
    for i, ser in enumerate(ts_set.series):
        f = files.get(ser["name"])
        if f is None:
            missing.append(ser["name"])
            continue
        al = read_alignment(f, fmt)
        table = ts_set.table(i)
        shape, apix = image_shape_of(project, ts_set, i)
        by_section = bool(ser.get("stack"))           # (a stack import: z_value = section of that stack)
        cols, info = to_columns(al, table, shape, apix, by_section=by_section, alignment_apix=alignment_apix)
        rows = ts_set.rows(i)
        for c in ("x_tilt", "y_tilt", "z_rot", "x_shift_a", "y_shift_a", "mag"):
            ts_set.tilts[c][rows] = cols[c]
        ts_set.tilts["enabled"][rows] = np.asarray(ts_set.tilts["enabled"])[rows] & cols["enabled"]
        g_all = al.grids or {}
        present = {c for c in IMAGE_GRIDS if c in g_all or c in g_all.get("unreadable", {})}
        va = volume_a                            # (the settings' size; the .xml's VolumeDimensionsAngstrom is not it, spec 1)
        has_vol = any(c.startswith("GridVolumeWarp") for c in g_all)
        if grids == "image" and al.format == "warp" and va is None and has_vol:
            warns.append(f"{ser['name']}: Warp's GridVolumeWarp needs the Warp tomogram's size (alignment_volume_a: "
                         "WarpTools' tomo_dimensions x pixel size): left out")
        if va is None and not any(c.startswith("GridMovement") for c in present):
            present = set()                      # a volume warp alone, without the tomogram's size: nothing to fit
        if grids == "image" and al.format == "warp" and present:
            # (no GridMovement / GridVolumeWarp, e.g. only an unreadable GridAngle, or a GridVolumeWarp without the
            # tomogram's size: nothing to fit - before, zero-valued 3 x 3 warps were written for every tilt)
            from .tomo_io import tilt_matrices
            from .tomo_warp import compose, compose_dims
            check_grids(al, image_a=(shape[1] * apix, shape[0] * apix), volume_a=va)
            k = match_rows(al, table, by_section)
            A = tilt_matrices(cols["x_tilt"], np.nan_to_num(cols["y_tilt"]), np.nan_to_num(cols["z_rot"]))
            sh = np.nan_to_num(np.c_[cols["x_shift_a"], cols["y_shift_a"]])
            gf, gm, ginfo = grid_fields(al, k, A, sh, cols["enabled"], shape, apix, va,
                                        grid=grid_nodes(al, grid_nodes_spec))
            ts_set.tilts["x_shift_a"][rows] = cols["x_shift_a"] + gm[:, 0]
            ts_set.tilts["y_shift_a"][rows] = cols["y_shift_a"] + gm[:, 1]
            approx = sum(1 for w0, w1 in zip(cols["warp"], gf) if w0 is not None and w1 is not None
                         and not compose_dims(w0[0], w1[0])[1])
            cols["warp"] = [compose(w0, w1, shape) if w0 is not None and w1 is not None else (w1 if w0 is None else w0)
                            for w0, w1 in zip(cols["warp"], gf)]
            left = [g for g in info["notes"].get("local_grids_not_read", [])
                    if not g.startswith("GridMovement") and not (va is not None and g.startswith("GridVolumeWarp"))]
            info["notes"]["local_grids_not_read"] = left
            info["grids"] = dict(ginfo, volume_warp=va is not None and has_vol)
            if approx:                          # (the file's own warp + the grids' field: least squares on one axis)
                info["grids"]["composed_approx_tilts"] = approx
        for r, w in zip(rows, cols["warp"]):
            fields[int(r)] = w
        dfu = cols.get("defocus_u")
        if dfu is not None and np.isfinite(dfu[cols["enabled"]]).any():
            bad = cols["enabled"] & ~np.isfinite(dfu)
            if bad.any():                             # a tilt the CTF file lacks: the series' median, said
                warns.append(f"{ser['name']}: {int(bad.sum())} of {int(cols['enabled'].sum())} tilts have no defocus in "
                             "the alignment's CTF file; they take the series' median")
            for c in ("defocus_u", "defocus_v", "defocus_angle"):
                if c not in ts_set.tilts:
                    ts_set.tilts[c] = np.full(T, np.nan, np.float32)
                v = np.asarray(cols[c], np.float64).copy()
                v[bad] = np.nanmedian(v[cols["enabled"] & np.isfinite(v)])
                ts_set.tilts[c][rows] = v
            if "ctf_fit_res_a" not in ts_set.tilts:
                ts_set.tilts["ctf_fit_res_a"] = np.full(T, np.nan, np.float32)
            ser["ctf"] = True
            ser["ctf_angle_model"] = CTF_ANGLE_MODEL     # (the other program's angles: the image's frame)
            info["defocus"] = True
        why = dose_unusable(ts_set, i, cols.get("pre_exposure")) if dose == "alignment" else None
        if why:
            warns.append(f"{ser['name']}: the alignment's dose is not used ({why}); the tilt series keeps its own "
                         "pre-exposures")
            log(f"[import] {ser['name']}: alignment dose not used: {why}")
        elif dose == "alignment" and cols.get("pre_exposure") is not None:
            d_info = apply_dose(ts_set, i, cols["pre_exposure"])
            if d_info:
                info["dose"] = d_info
                if d_info.get("order_differs"):
                    warns.append(f"{ser['name']}: the alignment's dose order differs from the acquisition order of "
                                 "the tilts; its pre-exposures are used as they are")
        en = cols["enabled"]
        nominal = np.asarray(table["tilt_deg"], np.float64)[en]
        if al.format == "warp" and "angles_inverted" in al.notes:
            ser["hand"] = 1 if al.notes["angles_inverted"] else -1        # Warp's AreAnglesInverted: hand +1
        elif en.sum() > 2 and np.corrcoef(nominal, cols["y_tilt"][en])[0, 1] < 0:
            ser["hand"] = -int(ser.get("hand", -1))   # tilt angles of the other sign: the tomogram's z is mirrored,
            info["notes"]["hand_flipped"] = True      # so the defocus changes the other way with its height
            warns.append(f"{ser['name']}: the alignment's tilt angles have the other sign than the nominal ones; the "
                         "defocus handedness is turned with them")
        nt = info["notes"]
        if nt.get("local_grids_not_read"):
            warns.append(f"{ser['name']}: Warp's local grids ({', '.join(nt['local_grids_not_read'])}) are not "
                         "imported" + ("" if info.get("grids") else "; only the global alignment is"))
        if nt.get("ctf_rows") == "unmatched":
            warns.append(f"{ser['name']}: the rows of the alignment's CTF file cannot be matched to its tilts (numbered "
                         "without the dark frames, tilts not in stack order); its defocus is not imported")
        if nt.get("gmag"):
            warns.append(f"{ser['name']}: AreTomo's magnification column (GMAG) is not applied")
        if abs(float(nt.get("betaoffset", 0) or 0)) > 1e-6:
            warns.append(f"{ser['name']}: AreTomo's beta offset ({nt['betaoffset']:g}°) is recorded, not applied")
        ser["aligned"] = True
        ser["axis_deg"] = float(np.nanmedian(cols["z_rot"][cols["enabled"]])) if cols["enabled"].any() else ser.get("axis_deg")
        ser["alignment"] = dict(method="imported", format=al.format, file=os.path.abspath(f),
                                alignment_apix=info["alignment_apix"], notes=info["notes"])
        if al.tomogram_a:
            ser["imported_tomogram_a"] = [float(v) for v in al.tomogram_a]
        per.append(dict(name=ser["name"], format=al.format, file=os.path.basename(f), matched=info["matched"],
                        tilts=info["tilts"], disabled=info["disabled"], scale=info["scale"],
                        mag_range=info.get("mag_range"), defocus=bool(info.get("defocus")),
                        **({"dose": info["dose"]} if info.get("dose") else {}),
                        **({"grids": info["grids"]} if info.get("grids") else {})))
        log(f"[import] {ser['name']}: {al.format} alignment {os.path.basename(f)}, {info['matched']} of "
            f"{info['tilts']} tilts matched, {info['disabled']} left out")
    if any(w is not None for w in fields.values()):
        write_warp(ts_set, fields)
    if not per:
        raise ValueError(f"no alignment file at {spec} is named like a tilt series here "
                         f"({', '.join(s['name'] for s in ts_set.series[:5])})")
    return dict(series=per, without_alignment=missing, warnings=warns)
