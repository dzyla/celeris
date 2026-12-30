# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dynamo file formats: .tbl (particle table), .em (volume), .doc (tomogram catalogue), .vll (volume list), and
Dynamo's angle, position and crop conventions in Celeris's terms. Arrays are (z, y, x).

Angles (tests/test_dynamo_conventions.py). Dynamo's (tdrot, tilt, narot) rotate the template onto the particle:
dynamo_rot(v, [tdrot tilt narot]) is the template as the particle shows it. Celeris's M (reference -> particle,
acting on (x, y, z), x = X + M r; tomo_pick.rotate(vol, M): out(X) = vol(M^T X)) is the RELION matrix of
    rot = narot - 90,  tilt = tilt,  psi = tdrot + 90
(`to_relion`), which is Dynamo's dynamo_euler2matrix(tdrot, tilt, narot) transposed (that matrix m moves a point p
to m p, while dynamo_rot moves the voxel at r to inv(m) r). Checked against Dynamo 1.1.591 (the standalone build):
dynamo_rot of an asymmetric phantom vs tomo_pick.rotate(phantom, dynamo_matrix(...)) for 20 random triples, box 48
and 47: cc >= 0.9999993, max |difference| 5e-6 (of 2) inside the inscribed sphere (both are trilinear; they differ
only at the box border), so both rotate about voxel N // 2 (0-based) for even and odd N; with M transposed the median
cc is 0.32 / 0.40, and a centre 0.25 voxel off would read 0.996. dynamo_euler2matrix agrees to 1e-9 with the matrix
the test computes from Dynamo's documented ZXZ convention.

Positions. A particle's centre is (x + dx, y + dy, z + dz) (columns 24-26 + 4-6) in tomogram pixels whose continuous
origin is the corner of voxel [1, 1, 1] (that voxel is centred at 0.5), so in 0-based voxel coordinates
    centre_voxel = x + dx - 0.5
and `crop_cube` takes the voxel nearest to it, floor(centre_voxel + 0.5) (`nearest_voxel`: a half rounds up, also
after float32 rounding), as the box's voxel N // 2. dtcrop
crops at columns 24-26 ALONE (as its output tables and cubes show): x' = floor(x) + 0.5, the residual
x - x' added to dx, the box's central voxel ceil(x') = floor(x) + 1 (1-based) = floor(x) (0-based) at index N / 2
(indices c - N/2 .. c + N/2 - 1), a box that leaves the tomogram skipped. Checked against dtcrop (Dynamo 1.1.591) on a
random 120 x 110 x 100 tomogram (MRC) and 30 positions (semi-integer, fractional and integer x; five near the edges,
on both sides of the limits): at box 32, from the file and in memory, crop_cube(vol, centre_voxel(x, 0), 32) equals
every particle dtcrop wrote (max |difference| 0), the same 2 particles skipped, and dtcrop's crop.tbl keeps
centre_voxel(x', dx'): dtcrop names the voxel it cropped around (0-based floor(x)) by the coordinate x' = floor(x) +
0.5, which is the - 0.5 above. With dx != 0, crop_cube centres on the voxel nearest to x + dx, dtcrop on the one nearest to
x: different boxes, the same particle centre.
Odd boxes: dtcrop crops none (from the file: "Non integer values in x range", all excluded; in memory: all-zero
cubes). Against Dynamo's own odd crop, dynamo_crop(v, 33, floor(x) + 1, -1), crop_cube is identical (central voxel
N // 2, as dynamo_rot's). dynamo_crop also drops a box that starts exactly at voxel 0 (0-based); crop_cube keeps it.
"""
from __future__ import annotations

import contextlib
import os
import threading

import numpy as np
import pandas as pd

from . import pathmap

TBL_NAMES = (
    "tag", "aligned", "averaged", "dx", "dy", "dz", "tdrot", "tilt", "narot", "cc", "cc2", "cpu", "ftype",
    "ymintilt", "ymaxtilt", "xmintilt", "xmaxtilt", "fs1", "fs2", "tomo", "reg", "class", "annotation",
    "x", "y", "z", "dshift", "daxis", "dnarot", "dcc", "otag", "npar", "col33", "ref", "sref", "apix", "def",
    "col38", "col39", "col40", "eig",
)
INT_COLUMNS = (1, 2, 3, 12, 13, 20, 21, 22, 23, 31, 32, 34, 35)  # 1-based
MIN_COLUMNS = 35


def _names(n: int) -> list[str]:
    return [TBL_NAMES[i] if i < len(TBL_NAMES) else "col%d" % (i + 1) for i in range(n)]


def _number(t: str) -> float:
    """A table entry; MATLAB complex ones ('0+1.2074e-06i': column 28 of EMPIAR-10702's merged_particles.tbl in 2198
    of 19254 rows) give their real part (`read_tbl_imag` the imaginary one)."""
    return _complex(t).real


def _complex(t: str) -> complex:
    try:
        return complex(float(t))
    except ValueError:
        if t.endswith("i"):
            return complex(t[:-1] + "j")
        raise


def _read_rows(path) -> list[list[complex]]:
    rows = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                rows.append([_complex(t) for t in s.split()])
    return rows


def read_tbl(path) -> pd.DataFrame:
    """A Dynamo table with named columns (every column kept); '#' lines are skipped. A complex entry (MATLAB's
    'a+bi') gives its real part: `read_tbl_imag` has the imaginary parts."""
    rows = _read_rows(path)
    if not rows:
        return pd.DataFrame(columns=_names(MIN_COLUMNS))
    n = len(rows[0])
    if any(len(r) != n for r in rows):
        raise ValueError("%s: rows with different numbers of columns" % path)
    df = pd.DataFrame(np.array([[z.real for z in r] for r in rows], dtype=np.float64), columns=_names(n))
    for c in INT_COLUMNS:
        if c <= n:
            col = df.iloc[:, c - 1]
            if np.isfinite(col).all():
                df[df.columns[c - 1]] = col.astype(np.int64)
    return df


def read_tbl_imag(path) -> np.ndarray | None:
    """The imaginary parts (rows, columns) of a table's complex entries, or None when it has none."""
    rows = _read_rows(path)
    if not rows:
        return None
    im = np.array([[z.imag for z in r] for r in rows], dtype=np.float64)
    return im if np.any(im != 0) else None


def write_tbl(df: pd.DataFrame, path, imag: np.ndarray | None = None) -> None:
    """Write a table with at least 35 columns (zeros added); integer columns as integers, others %.10g (the angles of a table survive a read and write; %.6g lost 5e-4 degree). imag (rows,
    columns): imaginary parts, written as MATLAB's 'a+bi' where not 0 (the entries `read_tbl_imag` found)."""
    a = df.to_numpy(dtype=np.float64)
    if a.shape[1] < MIN_COLUMNS:
        a = np.hstack([a, np.zeros((a.shape[0], MIN_COLUMNS - a.shape[1]))])
    im = None
    if imag is not None:
        im = np.zeros(a.shape)
        k = min(a.shape[1], imag.shape[1])
        im[:, :k] = np.asarray(imag, np.float64)[:, :k]
    ints = {c - 1 for c in INT_COLUMNS}
    with _replacing(path, "w") as f:
        for i, r in enumerate(a):
            f.write(" ".join(("%.10g%+.10gi" % (v, im[i, j])) if im is not None and im[i, j] != 0
                             else str(int(round(v))) if j in ints and np.isfinite(v) else "%.10g" % v
                             for j, v in enumerate(r)) + "\n")


@contextlib.contextmanager
def _replacing(path, mode: str):
    """open(path, mode) through a temporary file beside it, renamed onto path when the block ends: a reader (Dynamo,
    our importer, a rerun that stops half way) sees the old file or the whole new one, never a table cut short."""
    path = os.fspath(path)
    tmp = "%s.tmp%d_%d" % (path, os.getpid(), threading.get_ident())
    try:
        with open(tmp, mode) as f:
            yield f
        pathmap.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


_EM_TYPES = {1: "i1", 2: "<i2", 4: "<i4", 5: "<f4", 9: "<f8"}


def read_em(path) -> tuple[np.ndarray, dict]:
    """(z, y, x) float32 volume and header dict (machine, dtype_code, nx, ny, nz) of a Dynamo .em file."""
    with open(path, "rb") as f:
        hdr = f.read(512)
        if len(hdr) < 512:
            raise ValueError("%s: not an EM file (header shorter than 512 bytes)" % path)
        if hdr[0] != 6:
            raise ValueError("%s: EM machine code %d is not supported (only 6, little-endian PC)" % (path, hdr[0]))
        code = hdr[3]
        if code not in _EM_TYPES:
            raise ValueError("%s: EM data type %d is not supported" % (path, code))
        nx, ny, nz = (int(v) for v in np.frombuffer(hdr[4:16], "<i4"))
        n = nx * ny * nz
        a = np.fromfile(f, dtype=_EM_TYPES[code], count=n)
    if a.size != n:
        raise ValueError("%s: data shorter than the header's %d x %d x %d" % (path, nx, ny, nz))
    h = {"machine": int(hdr[0]), "dtype_code": int(code), "nx": nx, "ny": ny, "nz": nz}
    return a.reshape(nz, ny, nx).astype(np.float32), h


def write_em(path, vol: np.ndarray) -> None:
    """Write a (z, y, x) volume as a float32 .em file (machine code 6)."""
    v = np.ascontiguousarray(vol, dtype="<f4")
    if v.ndim != 3:
        raise ValueError("write_em needs a 3D array")
    nz, ny, nx = v.shape
    hdr = bytearray(512)
    hdr[0], hdr[3] = 6, 5
    hdr[4:16] = np.array([nx, ny, nz], "<i4").tobytes()
    with _replacing(path, "wb") as f:
        f.write(bytes(hdr))
        f.write(v.tobytes())


def read_doc(path) -> dict[int, str]:
    """A tomogram catalogue: lines 'index path' (an optional ':' after the index)."""
    out = {}
    with open(path) as f:
        for n, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split(None, 1)
            try:
                if len(parts) != 2:
                    raise ValueError
                out[int(parts[0].rstrip(":"))] = parts[1].strip()
            except ValueError:
                raise ValueError("%s line %d: expected 'index path', got %r" % (path, n, s)) from None
    return out


def write_doc(path, d: dict[int, str]) -> None:
    with _replacing(path, "w") as f:
        for k in sorted(d):
            f.write("%d %s\n" % (k, d[k]))


def _value(s: str):
    parts = s.split()
    try:
        nums = [float(t) for t in parts]
    except ValueError:
        return s.strip()
    return nums[0] if len(nums) == 1 else nums


def read_vll(path) -> list[dict]:
    """A volume list: a path line starts an entry; '* key = value' lines are its options, '> file' its table sources."""
    out: list[dict] = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s[0] in "*>" and not out:
                raise ValueError("%s line %d: option or source before any path line" % (path, n))
            if s[0] == "*":
                k, _, v = s[1:].partition("=")
                out[-1]["options"][k.strip()] = _value(v)
            elif s[0] == ">":
                out[-1]["sources"].append(s[1:].strip())
            else:
                out.append({"path": s, "options": {}, "sources": []})
    return out


# ---------------------------------------------------------------------------------------------- conventions
def _wrap(a):
    """Degrees into (-180, 180]."""
    return 180.0 - np.mod(180.0 - np.asarray(a, np.float64), 360.0)


def to_relion(tdrot, tilt, narot):
    """Dynamo (tdrot, tilt, narot) -> RELION (rot, tilt, psi), degrees: rot = narot - 90, psi = tdrot + 90 (both
    wrapped into (-180, 180]); the RELION matrix of the result is Celeris's M (reference -> particle)."""
    return _wrap(np.asarray(narot, np.float64) - 90.0), np.asarray(tilt, np.float64) + 0.0, \
        _wrap(np.asarray(tdrot, np.float64) + 90.0)


def from_relion(rot, tilt, psi):
    """RELION (rot, tilt, psi) -> Dynamo (tdrot, tilt, narot), degrees (the inverse of `to_relion`)."""
    return _wrap(np.asarray(psi, np.float64) - 90.0), np.asarray(tilt, np.float64) + 0.0, \
        _wrap(np.asarray(rot, np.float64) + 90.0)


def dynamo_matrix(tdrot, tilt, narot) -> np.ndarray:
    """Celeris's M (N, 3, 3) of Dynamo angles: reference -> particle, acting on (x, y, z) vectors (float64 of
    abinitio.euler_to_matrix's float32: ~1e-7)."""
    import torch

    from .abinitio import euler_to_matrix
    r, t, p = (torch.as_tensor(np.atleast_1d(v)) for v in to_relion(tdrot, tilt, narot))
    return euler_to_matrix(r, t, p).double().numpy()


def dynamo_angles(M) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dynamo (tdrot, tilt, narot) (each (N,), degrees, tilt in [0, 180]) of Celeris matrices M (N, 3, 3).
    abinitio.matrix_to_euler's RELION angles in float64, the tilt by atan2 (arccos lost ~1e-4 deg near 0 / 180), and
    a tilt of 180 handled (matrix_to_euler's degenerate case is the tilt-0 one)."""
    M = np.asarray(M, np.float64).reshape(-1, 3, 3)
    s = np.hypot(M[:, 2, 0], M[:, 2, 1])
    tilt = np.arctan2(s, M[:, 2, 2])
    rot = np.arctan2(M[:, 2, 1], M[:, 2, 0])
    psi = np.arctan2(M[:, 1, 2], -M[:, 0, 2])
    degen = s < 1e-6                                  # tilt 0 or 180: only rot +- psi is defined
    rot = np.where(degen, 0.0, rot)
    psi = np.where(degen, np.arctan2(-np.sign(M[:, 2, 2]) * M[:, 1, 0], M[:, 1, 1]), psi)   # tilt 180 too
    return from_relion(np.rad2deg(rot), np.rad2deg(tilt), np.rad2deg(psi))


def centre_voxel(xyz, dxyz) -> np.ndarray:
    """0-based (x, y, z) voxel coordinates (N, 3) of particle centres: x + dx - 0.5 (module docstring)."""
    return np.asarray(xyz, np.float64) + np.asarray(dxyz, np.float64) - 0.5


SNAP = 1024          # centres are snapped to 1 / SNAP voxel before rounding (nearest_voxel)


def nearest_voxel(centre_vox_xyz) -> np.ndarray:
    """floor(c + 0.5) as integers, c snapped to 1 / SNAP voxel first: a half rounds up (dtcrop's floor(x) + 1) also
    when float32 positions put it a hair below. Integer Dynamo coordinates lie exactly half way (c = x - 0.5);
    through Å positions at a voxel size like 2.2764 Å about half of them came out below and were cut one voxel off
    (tests/test_subvol_job.py). float32 Å positions are good to ~1e-7 x |X|, well under 1 / SNAP voxel."""
    c = np.asarray(centre_vox_xyz, np.float64)
    return np.floor(np.round(c * SNAP) / SNAP + 0.5).astype(np.int64)


def crop_cube(vol: np.ndarray, centre_vox_xyz, box: int):
    """The box^3 cube of vol (z, y, x) whose voxel box // 2 is the voxel nearest to centre_vox_xyz (0-based x, y, z;
    a half rounds up, as dtcrop's floor(x) + 1); None when it leaves the volume. Integer crop (a view of vol), no
    interpolation."""
    c = nearest_voxel(centre_vox_xyz)
    lo = c - box // 2
    hi = lo + box
    n = np.array(vol.shape[::-1])                     # nx, ny, nz
    if (lo < 0).any() or (hi > n).any():
        return None
    return vol[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
