# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoImportDynamo ("Import from Dynamo"): a Dynamo particle table (.tbl) and its tomogram list (.doc, .vll, or a
catalogue folder holding one) -> tomography picks with Dynamo's poses. Only the tomograms' headers are read, and, for a
tomogram linked to a series from outside the project, a coarse sample of it and of the series' tomogram (content_check).

Positions. A row's particle centre is (x + dx, y + dy, z + dz) (columns 24-26 + 4-6) in pixels of the table's pixel
size a_t, from the corner of voxel [1, 1, 1] (dynamo_io's docstring; the refined centre, not dtcrop's x alone). In a
tomogram of a Å/px the centre is scaled from that corner by f = a_t / a - Dynamo's own rescaling of a table
(positions and shifts multiplied; a binned tomogram covers the same field of view from the same corner) - and then

    v = f (x + dx) - 0.5                                   0-based voxel coordinates (dynamo_io.centre_voxel)
    X = tomo_pick.Tomogram(shape, a, z0).to_angstrom(v):   X_x = (v_x - n_x // 2) a,   X_y = (v_y - n_y // 2) a,
                                                           X_z = (v_z - n_z // 2) a + z0

X (Å, x y z) is in the frame Celeris tomography uses for a tomogram: voxel n // 2 of each axis at 0 (z at z0), as
tomoview.tomo_info's origin_a = -(n // 2) a (+ z0 for z) of the file's voxel 0. Without `series`, z0 = 0: the frame of
the imported tomogram itself. With `series` (a Reconstruct tomograms job) a tomogram whose file stem is the name of one
of its series is linked to that series, in one of two ways:
  - the file is a tomogram a finished TomoReconstruct job of this project wrote (`project_tomogram`, by file identity:
    the series' own, or another job's at another voxel size or z offset): X = Tomogram(n, a, z0).to_angstrom(v) with
    that job's z offset z0 - its own frame, which is the series' alignment frame when that job reconstructed the same
    alignment (`same_alignment`, else refused); tomograms.json frame "own", frame_job;
  - any other file (IMOD, AreTomo, a copy): corner to corner (Dynamo's rescaling and IMOD's binvol keep the outer corner
    of voxel [0, 0, 0]): the centre's distance from that corner, (v + 0.5) a Å, is put at the same distance from the
    series' tomogram's corner, u = (v + 0.5) a / a_s - 0.5 in its voxels (a_s its voxel size, n_s its shape), and
    X = Tomogram(n_s, a_s, z0).to_angstrom(u) with z0 = that tomogram's z_offset_a. It must be the series' tomogram's
    size (same voxel size: the same shape; another: n a = n_s a_s within one series voxel per axis), and its content
    must match the series' tomogram (`content_check`: coarse correlation as linked vs mirrored in z / y and z exchanged,
    and its offset; thresholds measured there), else refused; when the series' tomogram file is not found the link
    rests on the header alone and the job warns. tomograms.json frame "corner", content_check.

Pixel sizes. The table's a_t: the `apix` setting when > 0, else column 36 (rlnPixelSize's place in a Dynamo table) when
> 0, else the .vll's `* apix = ` of the tomogram, else the tomogram's. The tomogram's a: its MRC header's voxel size
(0 and 1.0 count as not set: what writers put when they know none; an .em file has none) unless `tomogram_apix` is
given (it wins over the header, which is then named in a warning: EMPIAR-10045's tomogram 05 says 2.2764 Å, the entry
2.17 Å), else assumed equal to the table's (the job says so: a table binned relative to such a tomogram then lands outside it, and
the refusal asks for tomogram_apix). A table at another pixel size than its tomogram is rescaled and the job says so
(summary warnings, log).

Checks (never a silent crop at the wrong place):
  - a tomogram more than half of whose rows lie outside it as it is and all of whose rows fit inside it with y and z
    swapped: refused (a tomogram written without IMOD's -flipyz / -rotx, or with it, against a table of the other one;
    a few edge rows of a tomogram with y and z sizes close are only outside, below);
  - a tomogram none of whose rows fall inside it: refused (wrong pixel size or wrong tomogram; with the tomogram's
    pixel size known, the table pixel size among 2^k times the one used, |k| <= 3, that would place them all);
  - some rows outside their tomogram (centre outside its voxels): left out, counted (summary `outside`), warned;
  - rows whose tomogram index is not in the list: left out, counted (`missing_tomogram`), warned; listed tomograms whose
    file is not found: their rows left out, counted (`missing_file`), warned (an EMPIAR entry downloaded in part);
  - only_aligned: rows with column 2 (aligned) 0 left out, counted (`not_aligned`).
  - class / ftype NaN: stored as -1 (no class) / 1 (single-axis wedge, Dynamo's default).

Poses. M = dynamo_io.dynamo_matrix(tdrot, tilt, narot) (reference -> particle, x = X + M r; checked against Dynamo's
dynamo_rot, tests/test_dynamo_conventions.py) is stored as the particle rotation Mp (columns rot / tilt / psi =
dynamo_io.to_relion) with the subtomogram rotation Ms = identity (sub_rot / sub_tilt / sub_psi = 0): M = Ms Mp.

Outputs: the picks table (tomo_pick.PICK_COLUMNS + tomo, tag, dyn_class, cc, ftype, ymin, ymax, xmin, xmax; keyed by
the Dynamo tomogram index; tomo_pick.load_picks reads it), data/jNNN_tomograms.json ({index: path, shape_zyx, apix,
series (index into the series job's set) | None, name, z_offset_a}; `tomograms_of`), and dynamo/ with copies of the
table and the tomogram list as given (an export joins on the tag).
"""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass

import numpy as np

from . import pathmap
from .jobspec import params_of, settings_of
from .project import logged


@dataclass
class DynamoImportSettings:
    table: str = ""                     # the Dynamo particle table (.tbl): positions (columns 24-26 + shifts 4-6),
                                        # angles (7-9), tomogram index (20)
    tomograms: str = ""                 # the tomogram list: a .doc (index path), a .vll (one tomogram per line, its
                                        # index the line's place) or a catalogue folder holding one; relative paths
                                        # from the list's folder, then the table's
    apix: float = 0.0                   # the table's pixel size (Å; 0: column 36, else the .vll's apix, else the
                                        # tomogram's); the positions are rescaled to the tomograms' pixel size
    tomogram_apix: float = 0.0          # the tomograms' pixel size (Å); given, it wins over the MRC header's (a
                                        # header that differs is named in a warning). 0: the header's (0 or 1.0 there
                                        # and every .em file: none); a tomogram with neither is assumed to be at the
                                        # table's pixel size (the job says so)
    series: int = 0                     # a Reconstruct tomograms job whose series names are the tomograms' file stems
                                        # (0: none): those tomograms' positions go into the series' alignment frame
    only_aligned: bool = False          # leave out rows whose column 2 (aligned) is 0
    link_check: str = "content"         # with series, for a tomogram not written by a Reconstruct tomograms job:
                                        # content (its content must match the series' tomogram, else refused) or
                                        # header (sizes only; a failed content comparison is a warning). header is
                                        # for a tomogram known to be the series' that compares badly: denoised,
                                        # missing-wedge corrected, a lamella of very low contrast


LIST_EXT = (".doc", ".vll")
_UNSET_APIX = (0.0, 1.0)                # MRC voxel sizes writers put when they know none


def _abs(p: str) -> str:
    return os.path.abspath(os.path.expanduser(str(p).strip()))


def tomogram_list(path: str) -> str:
    """The .doc / .vll file of `tomograms`: the file itself, or the one list file of a catalogue folder
    (tomograms.doc first)."""
    p = _abs(path)
    if os.path.isdir(p):
        found = sorted(f for f in os.listdir(p) if os.path.splitext(f)[1].lower() in LIST_EXT)
        for pref in ("tomograms.doc", "tomograms.vll"):
            if pref in found:
                return os.path.join(p, pref)
        if len(found) == 1:
            return os.path.join(p, found[0])
        raise ValueError(f"tomograms: {p} holds " + (f"several tomogram lists ({', '.join(found[:6])}): give one"
                                                     if found else "no .doc or .vll tomogram list: give the list file"))
    if not os.path.isfile(p):
        raise ValueError(f"tomograms: no such file {p}")
    if os.path.splitext(p)[1].lower() not in LIST_EXT:
        raise ValueError(f"tomograms: {p} is not a Dynamo tomogram list (.doc or .vll)")
    return p


def read_list(path: str) -> dict[int, dict]:
    """{Dynamo tomogram index: dict(path as written, apix (.vll option, 0 if none))} of a .doc / .vll."""
    from .dynamo_io import read_doc, read_vll
    if path.lower().endswith(".doc"):
        return {int(k): dict(path=v, apix=0.0) for k, v in read_doc(path).items()}
    out = {}
    for i, e in enumerate(read_vll(path), 1):
        o = e["options"]
        k = int(o["index"]) if isinstance(o.get("index"), (int, float)) else i
        a = o.get("apix")
        out[k] = dict(path=e["path"], apix=float(a) if isinstance(a, (int, float)) else 0.0)
    return out


def resolve(p: str, bases) -> str | None:
    """A list's tomogram path as a file: as written (absolute), from each base folder, then its file name in each."""
    p = os.path.expanduser(p)
    cands = [p] if os.path.isabs(p) else [os.path.join(b, p) for b in bases]
    cands += [os.path.join(b, os.path.basename(p)) for b in bases]
    return next((os.path.abspath(c) for c in cands if os.path.isfile(c)), None)


def tomogram_header(path: str) -> tuple[tuple, float]:
    """((nz, ny, nx), voxel size Å or 0) of an MRC (MAPC / MAPR / MAPS honoured) or Dynamo .em tomogram, header only."""
    if path.lower().endswith(".em"):
        with open(path, "rb") as f:
            h = f.read(16)
        if len(h) < 16 or h[0] != 6:
            raise ValueError(f"{path}: not a little-endian EM file")
        nx, ny, nz = (int(v) for v in np.frombuffer(h[4:16], "<i4"))
        return (nz, ny, nx), 0.0
    import mrcfile

    from .maputil import mrc_axes, zyx_shape
    with mrcfile.open(path, permissive=True, header_only=True) as m:
        h = m.header
        shape = zyx_shape((int(h.nz), int(h.ny), int(h.nx)), mrc_axes(h))
        a = float(m.voxel_size.x)
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError(f"{path}: not a 3D tomogram ({shape})")
    return tuple(int(n) for n in shape), (a if np.isfinite(a) and a > 0 else 0.0)


def _inside(v: np.ndarray, n_xyz) -> np.ndarray:
    """Rows whose centre (0-based voxel coordinates x y z) lies within a tomogram of n_xyz voxels."""
    n = np.asarray(n_xyz, np.float64)
    return np.isfinite(v).all(1) & (v >= -0.5).all(1) & (v < n - 0.5).all(1)


def _stem(p: str) -> str:
    b = os.path.basename(p)
    for ext in (".mrc", ".rec", ".em", ".map", ".st", ".ali"):
        if b.lower().endswith(ext):
            return b[: -len(ext)]
    return os.path.splitext(b)[0]


def _series_tomograms(project, series: int) -> dict[str, tuple[int, dict]]:
    """{series name: (index, its tomogram info)} of a Reconstruct tomograms job."""
    from .tomo_io import TiltSeriesSet
    s = TiltSeriesSet.load(project, series)
    return {ser["name"]: (i, ser["tomogram"]) for i, ser in enumerate(s.series) if ser.get("tomogram")}


def _fmt(a) -> str:
    return f"{float(a):g}"


LINK_GRID = 256             # the content check's coarse grid: at most this many voxels across x / y
LINK_HIGHPASS_VOX = 4.0     # ... minus a Gaussian of this sigma (coarse voxels): no ramps or background
LINK_MIN_CC = 0.35          # ... a linked tomogram correlating less with the series' tomogram is refused
LINK_MARGIN = 0.05          # ... and so is one that a mirrored / transposed reading beats by more than this
LINK_WARN_VOX = 2.0         # ... its offset from the series' tomogram: warned above this many finer voxels,
LINK_REFUSE_VOX = 3.0       # ... refused above this many
LINK_FLOOR_C = 0.25         # ... the bounds at least this / twice this many coarse voxels (the offset's error)
LINK_SLAB_BYTES = 64 << 20  # the content check reads a tomogram in float32 slabs of at most this size
                            # (all measured on tests/test_dynamo_bridge.py's phantom: content_check's docstring)
LINK_CHECKS = ("content", "header")


def _base_mmap(x):
    """The mmap.mmap behind a numpy memory map or a view of one (None for an array in memory)."""
    while x is not None:
        mm = getattr(x, "_mmap", None)
        if mm is not None:
            return mm
        x = getattr(x, "base", None)
    return None


def _binned(path: str, f: int) -> np.ndarray:
    """A tomogram file (z, y, x) block-averaged by f on every axis (a remainder of n % f voxels at the far end of an
    axis left out), read once, slab by slab: at most LINK_SLAB_BYTES of float32 planes and two plane-sized float64
    sums in memory at a time besides the result, and a memory-mapped file's pages released after each slab (madvise
    DONTNEED), so the resident memory does not grow with the file."""
    import mmap

    from .subvol_job import open_tomogram
    vol, fh = open_tomogram(path)
    try:
        nz, ny, nx = vol.shape
        f = max(1, min(int(f), nz, ny, nx))
        bz, by, bx = nz // f, ny // f, nx // f
        mm = _base_mmap(vol)
        g = max(1, min(f, LINK_SLAB_BYTES // max(ny * nx * 4, 1)))
        out = np.empty((bz, by, bx), np.float32)
        for k in range(bz):
            acc = np.zeros((ny, nx), np.float64)
            for z0 in range(k * f, (k + 1) * f, g):
                z1 = min(z0 + g, (k + 1) * f)
                acc += np.asarray(vol[z0:z1], np.float32).sum(0, dtype=np.float64)
                if mm is not None and hasattr(mmap, "MADV_DONTNEED"):
                    try:
                        mm.madvise(mmap.MADV_DONTNEED)
                    except (OSError, ValueError):
                        mm = None
            out[k] = acc[:by * f, :bx * f].reshape(by, f, bx, f).mean((1, 3)) / f
            del acc
    finally:
        del vol
        if fh is not None:
            fh.close()
    return out


def _sample(B: np.ndarray, step: float, c: float, lo_a, m, read: str, fov_d) -> np.ndarray:
    """B (a binned file, voxel `step` Å, voxel j centred (j + 0.5) step from the file's outer corner) on the coarse grid
    (z, y, x): points lo_a + (j + 0.5) c Å (x y z) from the corner, read as linked, mirrored in z (the file's z at
    fov_d_z - z) or with y and z exchanged (the file's y at the point's z and its z at the point's y). An affine
    resampling (trilinear): no coordinate arrays."""
    from scipy.ndimage import affine_transform
    lo = np.asarray(lo_a, np.float64)[::-1]                         # z y x
    s = c / step
    base = (lo + 0.5 * c) / step - 0.5                              # input index of output index 0, per axis (z y x)
    mat = np.diag([s, s, s])
    off = base.copy()
    if read == "z_mirrored":
        mat[0, 0] = -s
        off[0] = (float(fov_d[2]) - lo[0] - 0.5 * c) / step - 0.5
    elif read == "yz_swapped":
        mat = np.array([[0.0, s, 0.0], [s, 0.0, 0.0], [0.0, 0.0, s]])
        off = np.array([base[1], base[0], base[2]])
    return affine_transform(B, mat, off, output_shape=tuple(int(x) for x in m[::-1]), order=1, mode="nearest",
                            output=np.float32)


def _prep(x: np.ndarray) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    x = x - gaussian_filter(x, LINK_HIGHPASS_VOX, mode="nearest")
    x = x - x.mean()
    return x / max(float(np.sqrt((x.astype(np.float64) ** 2).sum())), 1e-30)


def _subvoxel_peak(xc: np.ndarray) -> np.ndarray:
    """The circular cross-correlation's maximum (z, y, x), refined below a voxel by a parabola through it and its two
    neighbours on each axis, as a signed shift."""
    n = np.array(xc.shape)
    i = np.array(np.unravel_index(int(np.argmax(xc)), xc.shape))
    pk = i.astype(np.float64)
    for d in range(3):
        if n[d] < 3:
            continue
        lo_i, hi_i = i.copy(), i.copy()
        lo_i[d], hi_i[d] = (i[d] - 1) % n[d], (i[d] + 1) % n[d]
        ym, y0, yp = float(xc[tuple(lo_i)]), float(xc[tuple(i)]), float(xc[tuple(hi_i)])
        den = ym - 2 * y0 + yp
        if den < 0:
            pk[d] += float(np.clip(0.5 * (ym - yp) / den, -0.5, 0.5))
    return np.where(pk > n / 2, pk - n, pk)


def content_check(path: str, shape, a: float, ser_path: str, sshape, sa: float) -> dict:
    """Whether a Dynamo tomogram (path, shape z y x, voxel a Å) holds what the series' own tomogram (ser_path, sshape,
    sa) holds when read corner to corner. Each file is read once, block-averaged (`_binned`); both are then resampled
    on one coarse grid over their common field of view (voxel c = 2 x the coarser voxel, or wider so that x / y have
    at most LINK_GRID voxels), high-passed and correlated over circular shifts: the file as linked, mirrored in z (the
    other hand) and, when its y and z extents allow it, with y and z exchanged. Each reading's best correlation (peak)
    and its offset (Å, x y z: the file's content sits there relative to the series' tomogram; sub-voxel by a parabola)
    are returned; link_verdict judges them. Nothing is corrected.

    Memory: the two binned files (voxels / f^3 float32 each, f = floor(c / voxel)), one slab of at most
    LINK_SLAB_BYTES plus two plane-sized float64 sums, and a few float32 / complex arrays of the coarse grid (at most
    LINK_GRID^2 x the z points); a memory-mapped file's pages are released slab by slab. A synthetic float32
    2000 x 2000 x 500 file at 10 Å (8 GB, in the page cache) checked against itself: 7.5 s, c 78 Å, peak resident
    0.74 GB of which 0.56 GB are the libraries (torch, scipy) loaded on first use: ~0.18 GB for the check.

    Measured on the phantom of tests/test_dynamo_bridge.py (the series' tomogram 112 x 112 x 40 voxels at 12 Å; c 24 Å,
    48 Å for the 24 Å files; peak correlation, offset):
      the series' tomogram copied 1.00, 0 Å; binned 2x from the corner 1.00, 0 Å; weighting sirt_like 0.94, 0 Å; ctf
      deconv 0.91, 0.1 Å; a TomoReconstruct of the series at 24 Å read corner to corner (truly 6 Å off on each axis:
      it is centre-aligned) 0.94, 3.3 - 3.6 Å per axis; their z mirrors 0.63 - 0.75;
      the copy mirrored in z: 0.63 as linked, 1.00 mirrored (refused: LINK_MARGIN);
      the copy Fourier-shifted by 6 / 12 / 18 / 30 / 60 Å in x: 3.5 / 11.6 / 20.5 / 27.5 / 59.6 Å, in z: 4.8 / 12.0 /
      19.2 / 28.8 / 60.0 Å (the parabola's error up to ~0.1 c), correlation 0.75 - 0.98;
      reconstructed with z offset 60 Å: 0.91, offset -59.9 Å in z;
      another simulated series (other particles) 0.09 (refused: LINK_MIN_CC 0.35 lies between it and 0.75).
    The offset bounds (link_bounds) are LINK_WARN_VOX 2 / LINK_REFUSE_VOX 3 finer voxels, never below 0.25 / 0.5 c:
    the offset's error measured above is up to ~0.1 c (2.5 Å at c 24 Å), so a correct link (<= 3.6 Å here) stays
    under the warning, a 30 Å shift (27.5 / 28.8 Å measured) is warned, and the 60 Å z-offset reconstruction (59.9 Å)
    is refused with a margin of 24 Å (tests/test_dynamo_bridge.py)."""
    fov = np.array(sshape[::-1], np.float64) * sa                        # x y z Å
    fov_d = np.array(shape[::-1], np.float64) * a
    common = np.minimum(fov, fov_d)
    c = max(2.0 * max(a, sa), float(min(common[0], common[1])) / LINK_GRID)
    m = np.maximum(np.floor(common / c).astype(int), 1)                  # x y z
    lo_a = (common - m * c) / 2
    fs, fd = max(1, int(c // sa)), max(1, int(c // a))
    ref = _prep(_sample(_binned(ser_path, fs), fs * sa, c, lo_a, m, "linked", fov))
    fr = np.fft.rfftn(ref)
    del ref
    B = _binned(path, fd)
    reads = ["linked", "z_mirrored"]
    if min(fov_d[1], fov_d[2]) >= float(np.max(lo_a[1:] + m[1:] * c)):   # y and z exchanged covers the region
        reads.append("yz_swapped")
    out = {}
    for name in reads:
        q = _prep(_sample(B, fd * a, c, lo_a, m, name, fov_d))
        fq = np.fft.rfftn(q)
        xc = np.fft.irfftn(fr * np.conj(fq), s=q.shape, axes=(0, 1, 2))
        n0 = float(xc.flat[0])                                          # unshifted
        pk = _subvoxel_peak(xc)
        off = (-pk[::-1] * c)                                           # x y z Å: where the file's content sits
        out[name] = dict(cc=round(n0, 4), peak=round(float(xc.max()), 4), shift_a=[round(float(x), 1) for x in off],
                         offset_a=round(float(np.sqrt((off ** 2).sum())), 1))
        del q, fq, xc
    return dict(readings=out, cc=out["linked"]["cc"], bin_a=round(c, 2), voxel_a=min(a, sa))


def link_bounds(chk: dict) -> tuple[float, float]:
    """(warn, refuse) offsets (Å) of a content check: LINK_WARN_VOX / LINK_REFUSE_VOX finer voxels, at least
    LINK_FLOOR_C / 2 x LINK_FLOOR_C coarse voxels."""
    v, c = float(chk["voxel_a"]), float(chk["bin_a"])
    return max(LINK_WARN_VOX * v, LINK_FLOOR_C * c), max(LINK_REFUSE_VOX * v, 2 * LINK_FLOOR_C * c)


def link_verdict(chk: dict) -> tuple[str | None, str | None]:
    """(why a content check refuses a link or None, a warning or None). A mirrored / transposed reading whose peak
    beats the linked one's by LINK_MARGIN wins; then the linked peak must reach LINK_MIN_CC and its offset stay within
    link_bounds' refusal bound; an offset above the warning bound is warned. Nothing is corrected."""
    r = chk["readings"]
    lin = r["linked"]
    words = dict(z_mirrored="mirrored in z (the other hand)", yz_swapped="with y and z exchanged (IMOD -flipyz / -rotx)")
    alts = {k: v for k, v in r.items() if k != "linked"}
    if alts:
        k, v = max(alts.items(), key=lambda kv: kv[1]["peak"])
        if v["peak"] > lin["peak"] + LINK_MARGIN:
            return (f"its content matches the series' tomogram {words[k]} (correlation {v['peak']:.2f}) better than "
                    f"as it is ({lin['peak']:.2f}; at {chk['bin_a']:g} Å)"), None
    if lin["peak"] < LINK_MIN_CC:
        return (f"its content does not match the series' tomogram (correlation {lin['peak']:.2f} at {chk['bin_a']:g} "
                f"Å, below {LINK_MIN_CC:g}): another tomogram, or one reconstructed with another alignment"), None
    warn_a, refuse_a = link_bounds(chk)
    dx, dy, dz = lin["shift_a"]
    off = (f"its content is offset from the series' tomogram by ({dx:g}, {dy:g}, {dz:g}) Å (x y z; {lin['offset_a']:g} "
           f"Å, correlation {lin['peak']:.2f})")
    if lin["offset_a"] > refuse_a:
        return (off + f", more than {refuse_a:g} Å: reconstructed with another alignment, centre or z offset"), None
    if lin["offset_a"] > warn_a:
        return None, (off + f", more than {warn_a:g} Å: the picks are that far from where the series' alignment puts "
                      "them (not corrected)")
    return None, None


def project_tomogram(project, path: str):
    """(TomoReconstruct job, series index, that series' tomogram info) when `path` is a tomogram (or a half tomogram)
    that a finished TomoReconstruct job of this project wrote - the same file, with the shape that job recorded -, else
    None. Its frame is that job's own (voxel n // 2 at 0, its z offset), whatever its binning: not corner to corner."""
    if not os.path.exists(path):
        return None
    try:
        shape, _ = tomogram_header(path)
    except Exception:                       # noqa: BLE001 - not a readable tomogram: not one of ours
        return None
    jobs = project.jobs("TomoReconstruct")
    for jid in reversed([int(i) for i, st in zip(jobs["id"], jobs["status"]) if st == "finished"]):
        j = project.job(jid)
        f = os.path.join(j.path, "tilt_series.json")
        if not os.path.isfile(f):
            continue
        with open(f, encoding="utf-8") as fh:
            series = json.load(fh).get("series") or []
        for i, ser in enumerate(series):
            t = ser.get("tomogram") or {}
            for key in ("path", "half1", "half2"):
                q = project.abs(t[key]) if t.get(key) else None
                if q and os.path.exists(q) and os.path.samefile(q, path) and \
                        tuple(int(x) for x in t.get("shape") or ()) == tuple(int(x) for x in shape):
                    return j, i, t
    return None


def same_alignment(project, job_a, i_a: int, job_b, i_b: int) -> bool:
    """Whether series i_a of job_a and i_b of job_b have the same tilt geometry (matrices, shifts): positions in one's
    alignment frame are then in the other's."""
    from .tomo_io import TiltSeriesSet
    try:
        ra, Aa, sa = TiltSeriesSet.load(project, job_a).geometry(i_a)
        rb, Ab, sb = TiltSeriesSet.load(project, job_b).geometry(i_b)
    except (KeyError, ValueError, IndexError):          # no alignment recorded: not shown to be the same
        return False
    return len(ra) == len(rb) and np.allclose(Aa, Ab, atol=1e-6) and np.allclose(sa, sb, atol=1e-3)


def _check_link(p, k, shape, a, sshape, sa, name, sjob):
    """A Dynamo tomogram linked to a series' tomogram must be that tomogram (same voxel size: the same shape) or a
    binned copy of it from the corner (another voxel size: the same extent in Å, within one series voxel per axis)."""
    def xyz(n):
        return f"{n[2]} x {n[1]} x {n[0]}"
    fov, sfov = np.array(shape) * a, np.array(sshape) * sa
    swapped = np.all(np.abs(fov[[1, 0, 2]] - sfov) <= sa + 1e-6) and shape[0] != shape[1]
    why = ": y and z are swapped (IMOD -flipyz / -rotx)" if swapped else ""
    tail = "; positions cannot be put in that series' frame (leave series empty, or list the series' own tomograms)"
    if abs(a - sa) <= 1e-4 * sa:
        if tuple(shape) != tuple(sshape):
            raise ValueError(f"tomogram {k} ({p}): {xyz(shape)} voxels (x y z) at {_fmt(a)} Å, series {name}'s "
                             f"tomogram in {sjob} {xyz(sshape)} at the same voxel size: not the same tomogram"
                             + why + tail)
    elif np.any(np.abs(fov - sfov) > sa + 1e-6):
        raise ValueError(f"tomogram {k} ({p}): its field of view {fov[2]:.0f} x {fov[1]:.0f} x {fov[0]:.0f} Å (x y z, "
                         f"{xyz(shape)} at {_fmt(a)} Å) is not that of series {name}'s tomogram in {sjob} "
                         f"({sfov[2]:.0f} x {sfov[1]:.0f} x {sfov[0]:.0f} Å, {xyz(sshape)} at {_fmt(sa)} Å; within "
                         "one series voxel per axis for a binned copy)" + why + tail)


def import_job(project, s: DynamoImportSettings, label: str = ""):
    from .tomojobs import ensure_types
    ensure_types()
    if not str(s.table).strip():
        raise ValueError("table: the Dynamo particle table (.tbl) is needed")
    t = _abs(s.table)
    if not os.path.isfile(t):
        raise ValueError(f"table: no such file {t}")
    if not str(s.tomograms).strip():
        raise ValueError("tomograms: the tomogram list (.doc, .vll or a catalogue folder) is needed")
    lst = tomogram_list(s.tomograms)
    if s.apix < 0:
        raise ValueError("apix: 0 (from the table or the tomograms) or the table's pixel size in Å")
    if s.tomogram_apix < 0:
        raise ValueError("tomogram_apix: 0 (from the tomograms' headers) or the tomograms' pixel size in Å")
    if s.link_check not in LINK_CHECKS:
        raise ValueError(f"link_check: {' or '.join(LINK_CHECKS)}")
    ins = []
    if s.series:
        sj = project.job(int(s.series))
        if sj.type != "TomoReconstruct":
            raise ValueError(f"series: {sj.name} is a {sj.type} job, not a Reconstruct tomograms (TomoReconstruct) job")
        ins.append(sj)
    return project.new_job("TomoImportDynamo", dict(params_of(s), table=t, tomograms=_abs(s.tomograms),
                                                    tomogram_list=lst), ins,
                           label or _stem(t))


@logged
def run_import(project, job, log=print) -> dict:
    from . import dynamo_io as dio
    from . import progress
    from .tomo_pick import Tomogram, picks_table
    import torch
    t0 = time.time()
    job = project.job(job)
    s = settings_of(job, DynamoImportSettings)
    tag = f"[{job.name}]"
    tbl_path, lst = _abs(s.table), job.params.get("tomogram_list") or tomogram_list(s.tomograms)
    tbl = dio.read_tbl(tbl_path)
    if tbl.shape[1] < 26:
        raise ValueError(f"{tbl_path}: {tbl.shape[1]} columns; a Dynamo table has at least 26 (positions in 24-26)")
    entries = read_list(lst)
    bases = list(dict.fromkeys([os.path.dirname(lst), os.path.dirname(tbl_path)]))
    log(f"{tag} {len(tbl):,} rows of {tbl_path}; {len(entries)} tomograms listed in {lst}")
    warns: list[str] = []

    def warn(m):
        warns.append(m)
        log(f"{tag} warning: {m}")

    n_rows = len(tbl)
    keep = np.ones(n_rows, bool)
    not_aligned = 0
    if s.only_aligned:
        keep &= np.asarray(tbl["aligned"]) != 0
        not_aligned = int(n_rows - keep.sum())
        if not_aligned:
            log(f"{tag} {not_aligned:,} rows not aligned (column 2 = 0) left out (only_aligned)")
    tomo = np.asarray(tbl["tomo"], np.float64)
    xyz = tbl[["x", "y", "z"]].to_numpy(np.float64)
    dxyz = tbl[["dx", "dy", "dz"]].to_numpy(np.float64)
    col_apix = tbl["apix"].to_numpy(np.float64) if "apix" in tbl else np.zeros(n_rows)
    linked = _series_tomograms(project, int(s.series)) if s.series else {}

    missing_idx = sorted(int(k) for k in np.unique(tomo[keep]) if np.isfinite(k) and int(k) not in entries)
    bad_idx = keep & ~np.isfinite(tomo)
    missing_tomogram = int(np.isin(tomo[keep], missing_idx).sum() + bad_idx.sum())
    if missing_tomogram:
        warn(f"{missing_tomogram:,} rows of tomograms not in the list (index "
             f"{', '.join(map(str, missing_idx[:12]))}{' ...' if len(missing_idx) > 12 else ''}): left out")
    used = [k for k in sorted(int(k) for k in np.unique(tomo[keep & np.isfinite(tomo)])) if k in entries]
    stems = [_stem(entries[k]["path"]) for k in used]
    names = {k: (st if stems.count(st) == 1 else f"{st}_{k}") for k, st in zip(used, stems)}
    tables, info, per = {}, {}, []
    missing_file = outside = 0
    missing_files = []
    steps = progress.Steps(len(used), "tomograms", log=log, tag=tag, last=True, what="tomogram")
    for i, k in enumerate(used):
        rows = np.flatnonzero(keep & (tomo == k))
        e = entries[k]
        p = resolve(e["path"], bases)
        if p is None:
            missing_file += len(rows)
            missing_files.append(e["path"])
            steps(i + 1)
            continue
        shape, hdr = tomogram_header(p)
        nz, ny, nx = shape
        hdr = 0.0 if any(abs(hdr - u) < 1e-6 for u in _UNSET_APIX) else hdr
        a_t = np.full(len(rows), float(s.apix)) if s.apix > 0 else \
            np.where(col_apix[rows] > 0, col_apix[rows], e["apix"])          # the table's (0: not known)
        a_known = float(s.tomogram_apix) or hdr                              # the tomogram's (0: not known)
        if s.tomogram_apix > 0 and hdr and abs(hdr - float(s.tomogram_apix)) > 1e-4 * hdr:
            warn(f"tomogram {k} ({os.path.basename(p)}): its header gives {_fmt(hdr)} Å/px; tomogram_apix "
                 f"{_fmt(float(s.tomogram_apix))} Å/px used")
        a = a_known or (float(np.median(a_t[a_t > 0])) if np.any(a_t > 0) else 0.0)
        if a <= 0:
            raise ValueError(f"tomogram {k} ({p}): no pixel size in its header, the table or the list: set apix "
                             "(the table's pixel size in Å) and, if it differs, tomogram_apix (the tomogram's)")
        a_t = np.where(a_t > 0, a_t, a)
        assumed = ""
        if not a_known:
            assumed = (f"tomogram {k} ({os.path.basename(p)}): its header gives no pixel size and tomogram_apix is 0: "
                       f"assumed equal to the table's, {_fmt(a)} Å")
            warn(assumed + " (set tomogram_apix if the tomogram is binned relative to the table)")
        f = a_t / a
        if np.any(np.abs(f - 1) > 1e-4):
            ats = sorted({round(float(x), 4) for x in a_t})
            warn(f"tomogram {k} ({os.path.basename(p)}): the table's positions at "
                 + ", ".join(f"{_fmt(x)} Å/px" for x in ats) + f" rescaled to the tomogram's {_fmt(a)} Å/px "
                 f"(positions x {', '.join(_fmt(x / a) for x in ats)})")
        v = dio.centre_voxel(xyz[rows] * f[:, None], dxyz[rows] * f[:, None])      # 0-based x y z voxels
        ins = _inside(v, (nx, ny, nz))
        if ny != nz and (~ins).sum() > len(ins) / 2 and _inside(v, (nx, nz, ny)).all():   # (one edge row: skipped)
            raise ValueError(
                f"tomogram {k} ({p}, {nx} x {ny} x {nz} voxels x y z): the table's positions fit it only with y and z "
                f"swapped ({nx} x {nz} x {ny}). The table belongs to this tomogram turned the other way: one written "
                "with IMOD's -flipyz or -rotx (trimvol, clip rotx) where the table's had not been, or the other way "
                "round. List the tomogram the table was made on, or turn this one (trimvol -yz / -rx, or clip "
                "flipyz / rotx).")
        if not ins.any():
            if a_known:     # the tomogram's pixel size is known: a table pixel size that would place every row
                hint = next((f" (they would all fit with the table at {_fmt(np.median(a_t) / 2 ** e2)} Å/px: set "
                             "apix to the table's pixel size)" for e2 in (-3, -2, -1, 1, 2, 3)
                             if _inside(dio.centre_voxel(xyz[rows] * f[:, None] / 2 ** e2,
                                                         dxyz[rows] * f[:, None] / 2 ** e2), (nx, ny, nz)).all()), "")
            else:           # both pixel sizes would move together: no table pixel size can be suggested
                hint = (f". {assumed}: set tomogram_apix to the tomogram's pixel size (and apix to the table's, when "
                        "neither the table nor the list gives it)")
            raise ValueError(f"tomogram {k} ({p}): all {len(rows):,} of its rows fall outside it ({nx} x {ny} x {nz} "
                             f"voxels at {_fmt(a)} Å, table at {_fmt(np.median(a_t))} Å/px){hint}")
        n_out = int((~ins).sum())
        if n_out:
            outside += n_out
            warn(f"tomogram {k} ({os.path.basename(p)}): {n_out:,} of {len(rows):,} rows outside it ({nx} x {ny} x "
                 f"{nz} voxels): left out")
        rows, v = rows[ins], v[ins]
        z0, ser_i, name = 0.0, None, names[k]
        frame = Tomogram(torch.empty(shape, device="meta"), (a, a, a), 0.0)
        extra = {}
        if _stem(p) in linked:
            name = _stem(p)
            ser_i, ti = linked[name]
            sjob = project.job(int(s.series))
            sa, sshape = float(ti["apix"]), tuple(int(x) for x in ti["shape"])
            own = project_tomogram(project, p)
            if own is not None:
                # a tomogram a TomoReconstruct job of this project wrote (the series' own, or one at another binning
                # or z offset): in that job's own frame - voxel n // 2 at 0, its z offset -, which is the series'
                # alignment frame when both jobs reconstructed the same alignment
                oj, oi, ot = own
                if not same_alignment(project, oj, oi, sjob, ser_i):
                    raise ValueError(f"tomogram {k} ({p}) is {oj.name}'s tomogram of series {name}, reconstructed from "
                                     f"another alignment than {sjob.name}'s: link the table to {oj.name} (setting "
                                     "series) or list a tomogram of the series' alignment")
                if abs(float(ot["apix"]) - a) > 1e-4 * a or tuple(int(x) for x in ot["shape"]) != tuple(shape):
                    raise ValueError(f"tomogram {k} ({p}): {tuple(shape)} voxels at {_fmt(a)} Å as read, "
                                     f"{tuple(ot['shape'])} at {_fmt(ot['apix'])} Å in {oj.name}: set tomogram_apix "
                                     f"to {_fmt(ot['apix'])}")
                z0 = float(ot.get("z_offset_a") or 0.0)
                frame = Tomogram(torch.empty(shape, device="meta"), (a, a, a), z0)
                extra = dict(frame="own", frame_job=int(oj.id))
                if oj.id != sjob.id:
                    log(f"{tag} tomogram {k} ({os.path.basename(p)}) is {oj.name}'s ({_fmt(a)} Å, z offset "
                        f"{_fmt(z0)} Å; the same alignment as {sjob.name}): positions in its own frame")
            else:
                _check_link(p, k, shape, a, sshape, sa, name, sjob.name)
                ser_file = project.abs(ti["path"]) if ti.get("path") else None
                if ser_file and os.path.isfile(ser_file):
                    t_c = time.perf_counter()
                    chk = content_check(p, shape, a, ser_file, sshape, sa)
                    why, caution = link_verdict(chk)
                    lin = chk["readings"]["linked"]
                    extra = dict(frame="corner", content_check=chk)
                    log(f"{tag} tomogram {k} ({os.path.basename(p)}) vs series {name}'s tomogram: correlation "
                        f"{lin['peak']:.2f} at {_fmt(chk['bin_a'])} Å, offset {_fmt(lin['offset_a'])} Å "
                        f"({time.perf_counter() - t_c:.1f} s)")
                    if why and s.link_check == "header":
                        warn(f"tomogram {k} ({os.path.basename(p)}) linked to series {name} by its header (link_check "
                             f"header) although {why}")
                    elif why:
                        raise ValueError(f"tomogram {k} ({p}) linked to series {name} of {sjob.name}: {why}. List the "
                                         "series' own tomogram, or one made from it by binning only; for a tomogram "
                                         "known to be the series' (denoised, missing-wedge corrected, very low "
                                         "contrast) set link_check to header")
                    if caution:
                        warn(f"tomogram {k} ({os.path.basename(p)}) linked to series {name}: {caution}")
                else:
                    extra = dict(frame="corner", content_check=None)
                    warn(f"tomogram {k} ({os.path.basename(p)}) is linked to series {name} by its header only: the "
                         f"series' tomogram ({ti.get('path')}) was not found to compare contents with")
                z0 = float(ti.get("z_offset_a") or 0.0)
                # corner to corner (Dynamo's rescaling and IMOD's binvol keep voxel [0, 0, 0]'s outer corner): the
                # centre's distance from the corner, (v + 0.5) a Å, is the same in the series' tomogram, whose own
                # convention (voxel n // 2 at 0, z at z0) then gives X
                v = (v + 0.5) * (a / sa) - 0.5
                frame = Tomogram(torch.empty(sshape, device="meta"), (sa, sa, sa), z0)
        X = frame.to_angstrom(v[:, ::-1])
        rot, tilt_, psi = dio.to_relion(tbl["tdrot"].to_numpy()[rows], tbl["tilt"].to_numpy()[rows],
                                        tbl["narot"].to_numpy()[rows])
        cc = tbl["cc"].to_numpy(np.float64)[rows].astype(np.float32)
        c = picks_table(name, X, np.nan_to_num(cc, nan=0.0), part=np.stack([rot, tilt_, psi], 1))
        def col(n, dt, nan=0):       # (NaN cast to an integer is garbage: class NaN -> -1 = none, ftype NaN -> 1 =
            x = tbl[n].to_numpy(np.float64)[rows]           # Dynamo's single-axis wedge, the default)
            return (np.where(np.isfinite(x), x, nan) if np.dtype(dt).kind in "iu" else x).astype(dt)
        c.update(tomo=np.full(len(rows), k, np.int32), tag=col("tag", np.int64), dyn_class=col("class", np.int32, -1),
                 cc=cc, ftype=col("ftype", np.int32, 1), ymin=col("ymintilt", np.float32),
                 ymax=col("ymaxtilt", np.float32), xmin=col("xmintilt", np.float32), xmax=col("xmaxtilt", np.float32))
        tables[k] = c
        info[k] = dict(path=p, shape_zyx=list(shape), apix=a, series=ser_i, name=name, z_offset_a=z0, **extra)
        lc = (extra.get("content_check") or {}).get("readings", {}).get("linked")
        per.append(dict(tomo=k, name=name, picks=len(rows), outside=n_out, apix=a,
                        table_apix=float(np.median(a_t)), series=ser_i,   # (unrounded: the export's "position
                        #   unchanged" test scales by it - at 4 decimals 1.33125 A moved every x)
                        **(dict(link_frame=extra["frame"]) if extra else {}),
                        **(dict(link_cc=lc["peak"], link_offset_a=lc["shift_a"]) if lc else {})))
        steps(i + 1)
    if missing_file:
        warn(f"{missing_file:,} rows of {len(missing_files)} listed tomograms whose file was not found "
             f"({', '.join(missing_files[:6])}{' ...' if len(missing_files) > 6 else ''}): left out")
    if not tables:
        raise ValueError("no row of the table has a tomogram that was found: check the tomogram list and its paths")
    if s.series:
        unlinked = [info[k]["name"] for k in info if info[k]["series"] is None]
        if unlinked:
            warn(f"{len(unlinked)} tomograms are named after no series of {project.job(int(s.series)).name} "
                 f"({', '.join(unlinked[:6])}{' ...' if len(unlinked) > 6 else ''}): their positions stay in their own "
                 "frame")
    _write(project, job, tables, info, tbl_path, lst)
    n = int(sum(len(c["x_a"]) for c in tables.values()))
    aps = sorted({round(v["apix"], 4) for v in info.values()})
    summ = dict(project.summary_of(job))
    summ.update(picks=n, rows=n_rows, tomograms=len(tables), missing_tomogram=missing_tomogram,
                missing_file=missing_file, outside=outside, not_aligned=not_aligned,
                apix=aps[0] if len(aps) == 1 else aps,
                table_apix=sorted({round(p["table_apix"], 4) for p in per}),
                linked=sum(v["series"] is not None for v in info.values()),
                link_check=s.link_check if s.series else None,
                per_tomogram=per, seconds=round(time.time() - t0, 1))
    if warns:
        summ["warnings"] = list(dict.fromkeys(list(summ.get("warnings") or []) + warns))
    log(f"{tag} {n:,} picks in {len(tables)} tomograms (of {n_rows:,} rows: {missing_tomogram:,} without a listed "
        f"tomogram, {missing_file:,} without its file, {outside:,} outside, {not_aligned:,} not aligned)")
    project.set_status(job, "finished", summ)
    return summ


def _write(project, job, tables: dict, info: dict, tbl_path: str, lst: str):
    """The picks table (keyed by the Dynamo tomogram index), tomograms.json, and dynamo/ (the inputs as given)."""
    write_picks(project, job, tables, info)
    d = os.path.join(job.path, "dynamo")
    os.makedirs(d, exist_ok=True)
    shutil.copyfile(tbl_path, os.path.join(d, os.path.basename(tbl_path)))
    shutil.copyfile(lst, os.path.join(d, os.path.basename(lst)))


def write_picks(project, job, tables: dict, info: dict):
    """A job's picks held as this import holds them (TOMOGRAM_PICK_JOBS): the picks table keyed by tomogram index
    (tomo_pick.PICK_COLUMNS + the Dynamo wedge columns) and tomograms.json ({index: path, shape_zyx, apix, ...})."""
    from .tomo_pick import PICK_COLUMNS
    out = job.out("tomograms.json")
    tmp = out + f".tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({str(k): info[k] for k in sorted(info)}, f, indent=1)
    pathmap.replace(tmp, out)
    if not tables:
        return
    keys = sorted(tables)
    cols = {c: np.concatenate([np.asarray(tables[k][c]) for k in keys]) for c in tables[keys[0]]}
    if not set(PICK_COLUMNS) <= set(cols):            # the picks table every reader expects
        raise ValueError(f"picks table without the columns {sorted(set(PICK_COLUMNS) - set(cols))}")
    mv = np.concatenate([np.full(len(tables[k]["x_a"]), k, np.int32) for k in keys])
    p = os.path.join(job.path, "picks")
    if os.path.isdir(p):
        shutil.rmtree(p)
    project.table(job, "picks").write(cols, mv)


def corner_linked(t: dict) -> bool:
    """Whether a tomograms_of entry's positions were put into its series' frame corner to corner (else they are in the
    file's own frame: Tomogram(shape_zyx, apix, z_offset_a))."""
    return t.get("series") is not None and t.get("frame") != "own"


TOMOGRAM_PICK_JOBS = ("TomoImportDynamo", "DownloadCZPortal")   # jobs holding picks in tomograms of their own (no tilt
                                                                # series behind them): tomograms.json + picks table


def tomograms_of(project, job) -> dict[int, dict]:
    """{Dynamo tomogram index: dict(path, shape_zyx, apix, series, name, z_offset_a[, frame, frame_job, content_check])}
    of a TomoImportDynamo job. frame "own": the file's own centre frame (voxel n // 2 at 0, z at z_offset_a: a
    TomoReconstruct job's tomogram, frame_job); "corner": linked corner to corner to its series' tomogram; absent: the
    file's own frame with z_offset_a 0 (unlinked), or corner to corner when linked (jobs made before `frame`)."""
    j = project.job(job)
    p = j.find("tomograms.json")
    if not p:
        raise ValueError(f"{j.name} has no tomograms.json (not a finished Import from Dynamo job)")
    with open(p, encoding="utf-8") as f:
        return {int(k): v for k, v in json.load(f).items()}


def key(s: dict) -> str:
    def n(v):
        try:
            return f"{int(v):,}"
        except (TypeError, ValueError):
            return ""
    return f"{n(s.get('picks'))} picks · {n(s.get('tomograms'))} tomograms"


def spec():
    """The TomoImportDynamo entry of tomojobs.tomo_registry()."""
    from .jobspec import JobSpec
    return JobSpec("TomoImportDynamo", "a Dynamo particle table and its tomogram list (.doc / .vll) as tomography "
                   "picks: positions in Å in each tomogram's frame (or a linked series' alignment frame), Dynamo's "
                   "poses, wedge and class columns kept; tables binned relative to their tomograms rescaled",
                   DynamoImportSettings, (), import_job, run_import, key=key, holds=("picks", "tomograms"))
