# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Micrographs on disk: the motion-corrected .mrc (the master copy and the file other programs read) and, beside it,
an optional internal compact copy `<name>.mrc.m8z` (int8 codes + zstd) that Celeris reads instead of the MRC while the
copy is valid. The copy is a cache: delete it and the MRC is read as before; it is never an input of another program.

Every reader of a micrograph file goes through `read` (maputil.read_micrograph) or `read_coded`, which find the copy by
the MRC's path and fall back to the MRC. A project chooses what MotionCtf jobs write (project.json "micrograph_format":
"mrc" when the key is missing, or "int8"; a job may set its own, "project" = the project's).

Format "celeris-micrograph" version 1, codec "int8-zstd", one .m8z file per micrograph:

    8 bytes   magic b"CELMIC8Z"
    4 bytes   uint32 LE  length h of the header
    h bytes   header, UTF-8 JSON (below)
    nstrip x 8 bytes  int64 LE cumulative end of each strip's frame, counted from the first frame
    exc_bytes         the exceptions: one zstd frame of int32 flat pixel indices then float32 values
    frames            one zstd frame per strip of `strip` rows, each the strip's int8 codes, row-major

Header keys: format, version, codec, shape [ny, nx], apix, step, offset, strip, divisor, n_exceptions, exc_bytes, rule,
source {name, size, mtime_ns, head_sha1, mode, origin, labels} (the MRC the copy was made from: the validity key), and
quantisation {step, rms_error}. pixel = code * step + offset (float32; code * step is rounded first, then the sum:
`decode_torch` is bit-identical to `decode_np`); an exception pixel is its stored float32 value.

Quantisation (`encode`): offset = mean of the micrograph (a per-tile offset gained nothing on the 60 measured
micrographs: their background is flat); step = sqrt(weakest of 10 shells' mean power) / DIVISOR (shells
to Nyquist, pixel-variance units, as particlestore: white noise of variance s^2 gives s), so the rounding noise
(step^2 / 12) is 1 / (12 x DIVISOR^2) of that shell; pixels beyond +-127 steps of the offset (gold, carbon
edge, hot pixel) are exceptions stored exactly, and the step grows by 25 % until fewer than 0.1 % are. A micrograph
with a non-finite value gets no copy.

Validity (`valid`): the copy's source key - the MRC's size, mtime in ns and the SHA-1 of its 1024-byte header (which
holds the data's min / max / mean / rms) - equals the MRC's now, and the format version is this one. A rewritten, edited
or copied MRC (a new mtime) makes the copy stale: it is not read, and `ensure` / MotionCtf write it again. When the MRC
is gone the copy is the only copy: `read` reads it without a check, `to_mrc` writes an MRC from it with the
quantisation in the header labels (`free_mrc` is the one call that deletes an MRC, after checking the copy decodes).
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

FORMAT = "celeris-micrograph"
VERSION = 1
CODEC = "int8-zstd"
EXT = ".m8z"
MAGIC = b"CELMIC8Z"
KNOWN = ("mrc", "int8")
DEFAULT = "mrc"                      # a project.json without micrograph_format
DIVISOR = 16                         # step = weakest shell level / DIVISOR (see the module docstring)
STRIP = 256                          # rows of one zstd frame (frames are decoded on several threads)
LEVELS = 127
NSHELL = 10
EXC_MAX = 1e-3                       # largest fraction of exception pixels before the step grows
RULE = (f"offset = mean; step = sqrt(weakest of {NSHELL} shells' mean power) / {DIVISOR}; "
        f"code = round((x - offset) / step) within +-{LEVELS}, other pixels stored exactly")
HEAD_BYTES = 1024
_THREADS = 8


# --------------------------------------------------------------------------------------------------- the codec
_SHELL: dict = {}
_SHELL_LOCK = threading.Lock()


def _shell_index(ny: int, nx: int):
    import torch
    if (ny, nx) not in _SHELL:
        k = np.hypot(np.fft.fftfreq(ny)[:, None], np.fft.rfftfreq(nx)[None, :]) / 0.5
        s = np.floor(k * NSHELL).astype(np.int64)
        s[k >= 1] = NSHELL                                       # beyond Nyquist (corners): counted into no shell
        with _SHELL_LOCK:
            if len(_SHELL) > 4:
                _SHELL.clear()
            _SHELL[(ny, nx)] = torch.from_numpy(s.reshape(-1))
    return _SHELL[(ny, nx)]


def weakest_shell(x) -> float:
    """sqrt of the smallest mean power over NSHELL shells to Nyquist of a float32 torch image (ny, nx), pixel-variance
    units."""
    import torch
    ny, nx = x.shape
    F = torch.fft.rfft2(x)
    p = ((F.real.square() + F.imag.square()) / float(ny * nx)).reshape(-1).double()
    s = _shell_index(ny, nx)
    tot = torch.bincount(s, weights=p, minlength=NSHELL + 1)[:NSHELL]
    cnt = torch.bincount(s, minlength=NSHELL + 1)[:NSHELL].clamp_min(1)
    return float((tot / cnt).min().sqrt())


class Encoded:
    """What encode returns: q int8 (ny, nx), step, offset, exceptions (idx int32, val float32)."""

    def __init__(self, q, step, offset, exc_idx, exc_val, divisor=DIVISOR, rms_error=0.0):
        self.q, self.step, self.offset = q, float(step), float(offset)
        self.exc_idx, self.exc_val = exc_idx, exc_val
        self.divisor, self.rms_error = divisor, float(rms_error)

    @property
    def shape(self):
        return tuple(self.q.shape)


def encode(x: np.ndarray, divisor: int = DIVISOR) -> Encoded:
    """Quantise a float micrograph (ny, nx) by the module docstring's rule. ValueError for a non-finite value."""
    import torch
    t = torch.from_numpy(np.ascontiguousarray(x, np.float32))
    if not bool(torch.isfinite(t).all()):
        raise ValueError("the micrograph has non-finite values")
    off = float(t.mean(dtype=torch.float64))
    d = t - np.float32(off)
    step = max(weakest_shell(t) / divisor, 1e-30)
    for _ in range(60):
        q = torch.round(d / np.float32(step))
        bad = q.abs() > LEVELS
        if int(bad.sum()) <= EXC_MAX * t.numel():
            break
        step *= 1.25
    else:                                          # (a band-limited image: the weakest shell is far below the range)
        step = float(d.abs().flatten()[::97].quantile(1 - EXC_MAX / 2)) / LEVELS
        q = torch.round(d / np.float32(step))
        bad = q.abs() > LEVELS
    idx = torch.nonzero(bad.reshape(-1)).reshape(-1).to(torch.int32)
    val = t.reshape(-1)[idx.long()].clone()
    q = q.clamp_(-LEVELS, LEVELS).to(torch.int8)
    err = q.float() * np.float32(step) + np.float32(off) - t
    err.reshape(-1)[idx.long()] = 0
    return Encoded(q.numpy(), step, off, idx.numpy(), val.numpy(), divisor, float(err.square().mean().sqrt()))


def decode_torch(q, step, offset, exc_idx=None, exc_val=None):
    """float32 image from codes (int8 (ny, nx), any device), step, offset and exceptions: plain torch ops on q's device,
    bit-identical to decode_np (the product rounded to float32, then the sum - never a fused multiply-add)."""
    import torch
    out = q.to(torch.float32) * torch.tensor(float(step), dtype=torch.float32, device=q.device)
    out = out + torch.tensor(float(offset), dtype=torch.float32, device=q.device)
    if exc_idx is not None and len(exc_idx):
        out.reshape(-1)[torch.as_tensor(exc_idx, device=q.device).long()] = torch.as_tensor(exc_val, device=q.device)
    return out


def decode_np(q: np.ndarray, step, offset, exc_idx=None, exc_val=None) -> np.ndarray:
    out = q.astype(np.float32) * np.float32(step)
    out += np.float32(offset)
    if exc_idx is not None and len(exc_idx):
        out.reshape(-1)[exc_idx] = exc_val
    return out


# ------------------------------------------------------------------------------------------------------- the file
def zstd():
    from .particlestore import zstd_codec
    return zstd_codec()


def cache_path(path: str) -> str:
    """The compact copy's path of the micrograph path (an MRC; a path already ending .m8z is its own)."""
    return path if path.endswith(EXT) else path + EXT


def source_key(path: str) -> dict | None:
    """The MRC's validity key (size, mtime_ns, SHA-1 of its header), None when it is not there."""
    try:
        st = os.stat(path)
        with open(path, "rb") as f:
            head = f.read(HEAD_BYTES)
    except OSError:
        return None
    return dict(name=os.path.basename(path), size=int(st.st_size), mtime_ns=int(st.st_mtime_ns),
                head_sha1=hashlib.sha1(head).hexdigest())


def _mrc_facts(path: str) -> dict:
    import mrcfile
    with mrcfile.open(path, permissive=True, header_only=True) as m:
        o = m.header.origin
        return dict(mode=int(m.header.mode), origin=[float(o.x), float(o.y), float(o.z)],
                    labels=[bytes(v).decode("ascii", "replace").strip("\x00 ") for v in m.header.label
                            if bytes(v).strip(b"\x00 ")])


def write(path: str, x: np.ndarray | None = None, apix: float | None = None, divisor: int = DIVISOR) -> str | None:
    """Write the compact copy of the MRC `path` (x: its pixels when the caller has them, else read from the file; apix:
    its pixel size, else the header's), to a temporary name renamed onto `path`.m8z. Returns the copy's path, None
    when the micrograph has no copy (a non-finite value, not 2D)."""
    from .maputil import read_mrc_micrograph
    src = source_key(path)                        # (before the pixels are read: an MRC made again meanwhile = stale)
    if src is None:
        raise FileNotFoundError(path)
    if x is None or apix is None:
        x, apix = read_mrc_micrograph(path)
    if x.ndim != 2:
        return None
    try:
        e = encode(x, divisor)
    except ValueError:
        return None
    src.update(_mrc_facts(path))
    src["dtype"] = str(np.asarray(x).dtype)
    ny, nx = e.shape
    comp, _ = zstd()
    rows = range(0, ny, STRIP)
    with ThreadPoolExecutor(min(_THREADS, len(rows))) as ex:      # (zstd releases the GIL: the strips on a few threads)
        frames = list(ex.map(lambda r: comp(np.ascontiguousarray(e.q[r:r + STRIP]).tobytes()), rows))
    ends = np.cumsum([len(f) for f in frames]).astype("<i8")
    exc = comp(e.exc_idx.astype("<i4").tobytes() + e.exc_val.astype("<f4").tobytes()) if len(e.exc_idx) else b""
    head = dict(format=FORMAT, version=VERSION, codec=CODEC, shape=[ny, nx], apix=float(apix), step=e.step, offset=e.offset,
                strip=STRIP, divisor=int(divisor), n_exceptions=int(len(e.exc_idx)), exc_bytes=len(exc), rule=RULE,
                source=src, quantisation=dict(step=e.step, offset=e.offset, rms_error=e.rms_error))
    hb = json.dumps(head, sort_keys=True).encode("utf-8")
    dest = cache_path(path)
    tmp = f"{dest}.tmp{os.getpid()}_{threading.get_ident()}"
    try:
        with open(tmp, "wb") as f:
            f.write(MAGIC + struct.pack("<I", len(hb)) + hb)
            f.write(ends.tobytes())
            f.write(exc)
            for fr in frames:
                f.write(fr)
        from . import pathmap
        again = source_key(path)
        if again is None or any(again[k] != src[k] for k in ("size", "mtime_ns", "head_sha1")):
            return None                           # the MRC changed while this was written: no copy of the old pixels
        pathmap.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return dest


def _open(dest: str):
    """(header dict, byte offset of the strip index) of a .m8z file; ValueError for anything this version does not
    know or a file cut short."""
    with open(dest, "rb") as f:
        m = f.read(12)
        if len(m) < 12 or m[:8] != MAGIC:
            raise ValueError(f"{os.path.basename(dest)}: not a Celeris micrograph file")
        (n,) = struct.unpack("<I", m[8:])
        h = json.loads(f.read(n).decode("utf-8"))
    if h.get("format") != FORMAT or h.get("version") != VERSION or h.get("codec") != CODEC:
        raise ValueError(f"{os.path.basename(dest)}: format {h.get('format')} {h.get('version')} {h.get('codec')} "
                         f"is not one this version reads")
    return h, 12 + n


def header(path: str) -> dict | None:
    """The header of a micrograph's compact copy (None when there is no readable one)."""
    try:
        return _open(cache_path(path))[0]
    except (OSError, ValueError):
        return None


def valid(path: str) -> bool:
    """True when the MRC `path` has a compact copy whose source key is the MRC's now (module docstring)."""
    h = header(path)
    if h is None or path.endswith(EXT):
        return False
    src, now = h.get("source") or {}, source_key(path)
    return now is not None and all(src.get(k) == now[k] for k in ("size", "mtime_ns", "head_sha1"))


def usable(path: str) -> bool:
    """True when `read` would read the compact copy: valid beside its MRC, or the MRC is gone."""
    if path.endswith(EXT):
        return header(path) is not None
    if not os.path.exists(cache_path(path)):
        return False
    return valid(path) if os.path.exists(path) else header(path) is not None


class Coded:
    """A micrograph as stored: codes int8 (ny, nx) numpy, step, offset, exceptions, apix. `.torch(dev)` decodes on a
    device, `.numpy()` on the CPU (the same values)."""

    def __init__(self, q, step, offset, exc_idx, exc_val, apix):
        self.q, self.step, self.offset, self.exc_idx, self.exc_val = q, float(step), float(offset), exc_idx, exc_val
        self.apix = apix

    @property
    def shape(self):
        return tuple(self.q.shape)

    def torch(self, device):
        import torch
        return decode_torch(torch.from_numpy(self.q).to(device), self.step, self.offset, self.exc_idx, self.exc_val)

    def numpy(self) -> np.ndarray:
        return decode_np(self.q, self.step, self.offset, self.exc_idx, self.exc_val)


def read_coded(path: str) -> Coded:
    """The codes of a micrograph's compact copy (FileNotFoundError / ValueError when there is none or it is cut
    short). Frames are decoded on a few threads. No validity check: `read` does it."""
    dest = cache_path(path)
    h, pos = _open(dest)
    ny, nx = h["shape"]
    nstrip = -(-ny // int(h["strip"]))
    _, dec = zstd()
    with open(dest, "rb") as f:
        f.seek(pos)
        ends = np.frombuffer(f.read(nstrip * 8), "<i8")
        exc = f.read(int(h["exc_bytes"]))
        body = f.read()
    if len(ends) != nstrip or len(exc) != h["exc_bytes"] or len(body) != int(ends[-1]):
        raise ValueError(f"{os.path.basename(dest)}: the file is shorter than its index says")
    q = np.empty((ny, nx), np.int8)
    starts = np.concatenate([[0], ends[:-1]])
    srow = int(h["strip"])

    def one(i):
        raw = dec(body[starts[i]:ends[i]])
        r0, r1 = i * srow, min(ny, (i + 1) * srow)
        if len(raw) != (r1 - r0) * nx:
            raise ValueError(f"{os.path.basename(dest)}: strip {i} has the wrong size")
        q[r0:r1] = np.frombuffer(raw, np.int8).reshape(r1 - r0, nx)
    if nstrip > 1:
        with ThreadPoolExecutor(min(_THREADS, nstrip)) as ex:
            list(ex.map(one, range(nstrip)))
    else:
        one(0)
    ne = int(h["n_exceptions"])
    if ne:
        raw = dec(exc)
        idx = np.frombuffer(raw[:4 * ne], "<i4").astype(np.int64)
        val = np.frombuffer(raw[4 * ne:], "<f4").copy()
    else:
        idx, val = np.zeros(0, np.int64), np.zeros(0, np.float32)
    return Coded(q, h["step"], h["offset"], idx, val, float(h["apix"]))


def read(path: str, dtype=None) -> np.ndarray | None:
    """The micrograph's pixels (ny, nx) float32 from its compact copy, or None when there is no usable copy (the
    caller reads the MRC). dtype: converted to it when given."""
    if not usable(path):
        return None
    try:
        a = read_coded(path).numpy()
    except Exception:                                         # noqa: BLE001 - zstd's own errors are not OSError / ValueError
        if not os.path.exists(path):                          # the only copy, and damaged: say so
            raise
        return None                                           # a damaged copy beside its MRC: the MRC is read
    return a if dtype is None else a.astype(dtype, copy=False)


def shape_of(path: str):
    """(ny, nx, apix) from a compact copy's header when the MRC is missing, else None."""
    if os.path.exists(path):
        return None
    h = header(path)
    return None if h is None else (int(h["shape"][0]), int(h["shape"][1]), float(h["apix"]))


def ensure(path: str, x: np.ndarray | None = None, apix: float | None = None) -> str | None:
    """The compact copy exists and is valid after this (written now when missing or stale); None when the micrograph
    has none (non-finite values) or the MRC is missing."""
    if not os.path.exists(path):
        return None
    if valid(path):
        return cache_path(path)
    return write(path, x, apix)


def to_mrc(path: str, dest: str, dtype: str = "float32") -> str:
    """Write an MRC of a micrograph from its compact copy (the MRC `path` need not exist). The header's labels record
    the quantisation (step, offset, the source MRC's name and size); the pixel size and origin are the source's."""
    import mrcfile

    from .maputil import write_mrc
    h, _ = _open(cache_path(path))
    x = read_coded(path).numpy()
    write_mrc(dest, x, float(h["apix"]), dtype, origin_a=(h["source"] or {}).get("origin"))
    with mrcfile.open(dest, mode="r+", permissive=True) as m:
        for i, s in enumerate((f"Celeris int8 copy: step {h['step']:.6g} offset {h['offset']:.6g} divisor {h['divisor']}",
                               f"source {h['source'].get('name', '')} {h['source'].get('size', 0)} bytes")[:2]):
            m.header.label[i] = s[:80].encode("ascii", "replace").ljust(80, b" ")
        m.header.nlabl = 2
    return dest


def free_mrc(path: str) -> bool:
    """Delete the MRC of a micrograph whose compact copy is valid and decodes (the one place Celeris deletes a master
    file for it); True when deleted. The copy then is the only copy: `to_mrc` makes an MRC again."""
    if not valid(path):
        return False
    try:
        read_coded(path)
    except (OSError, ValueError):
        return False
    os.remove(path)
    return True


# ------------------------------------------------------------------------------------------- project / job setting
def check_format(fmt: str) -> str:
    if fmt not in KNOWN:
        raise ValueError(f"micrograph_format {fmt!r}: use one of {', '.join(KNOWN)}")
    return fmt


def project_format(project) -> str:
    """The project's micrograph_format (project.json; "mrc" when unset or unreadable)."""
    root = project if isinstance(project, str) else getattr(project, "root", None)
    if not root:
        return DEFAULT
    try:
        with open(os.path.join(root, "project.json"), encoding="utf-8") as f:
            v = json.load(f).get("micrograph_format")
    except (OSError, ValueError, TypeError, AttributeError):
        return DEFAULT
    return v if v in KNOWN else DEFAULT


def set_project_format(project, fmt: str) -> str:
    """Save the project's micrograph_format (project.json, atomically); MotionCtf jobs made from now on use it."""
    check_format(fmt)
    root = project if isinstance(project, str) else project.root
    from .scratch import _write_project_json
    _write_project_json(root, lambda d: d.update(micrograph_format=fmt))
    return fmt


def job_format(job) -> str:
    """The format a job writes its micrographs in: its params' micrograph_format ("project" = the project's, "mrc"
    when the job was made without the setting)."""
    v = (getattr(job, "params", None) or {}).get("micrograph_format")
    if v == "project":
        return project_format(getattr(job, "root", None) or "")
    return DEFAULT if not v else check_format(v)


# ------------------------------------------------------------------------------------------------------------- tools
def convert(folder: str, workers: int = 4, log=print) -> dict:
    """Write the compact copy of every .mrc below `folder` that has none or a stale one (the micrographs of a project
    made with micrograph_format mrc: <project>/data/NNN/Micrographs). {written, valid, none, seconds}."""
    import time
    t0 = time.time()
    files = []
    for root, _, names in os.walk(folder):
        files += [os.path.join(root, n) for n in names if n.lower().endswith(".mrc")]
    out = dict(written=0, valid=0, none=0)

    def one(p):
        if valid(p):
            return "valid"
        return "written" if ensure(p) else "none"
    with ThreadPoolExecutor(max(1, workers)) as ex:
        for k in ex.map(one, sorted(files)):
            out[k] += 1
    out["seconds"] = round(time.time() - t0, 1)
    log(f"[micrographs] {out['written']} compact copies written, {out['valid']} already valid, {out['none']} without "
        f"(non-finite values), {out['seconds']} s")
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m celeris.micstore", description="Compact micrograph copies (.mrc.m8z)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="write the compact copy of every .mrc below a folder")
    c.add_argument("folder")
    c.add_argument("--workers", type=int, default=4)
    m = sub.add_parser("to-mrc", help="write an MRC from a compact copy (the MRC itself may be gone)")
    m.add_argument("path", help="the micrograph's .mrc path (or its .m8z)")
    m.add_argument("dest")
    m.add_argument("--dtype", default="float32", choices=("float16", "float32"))
    a = ap.parse_args(argv)
    if a.cmd == "convert":
        convert(a.folder, a.workers)
    else:
        p = a.path[:-len(EXT)] if a.path.endswith(EXT) else a.path
        print(to_mrc(p, a.dest, a.dtype))


if __name__ == "__main__":
    main()
