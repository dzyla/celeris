# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Particle image stacks on disk: MRC (.mrcs, float16 / float32) or Celeris's compact formats (int8 codes: .npy, or
.i8z with each particle's codes compressed by zstd).

Every reader and writer of a particle stack goes through this module. A project chooses the format of the stacks its jobs write (project.json
"particle_format": "int8-zstd" for a new project (int8 without a zstd library), "mrcs" when the key is missing: projects
made before int8-zstd became the default, "int8"; Project > Compute & storage), a job may choose its own
(setting particle_format, "project" = the project's); each job that writes stacks records the format it was made with
in its params (`particle_format`), so a rerun or resume writes the same format and older jobs (no such param: MRC)
never change. Readers detect the format of each file, so a project may mix them. Maps, masks, class averages and every
export to RELION / cryoSPARC stay MRC (`to_mrcs`).

Format "celeris-particles" version 1, codec "int8": one NumPy .npy file (format 1.0) per stack (one per micrograph, as
the .mrcs it replaces), a structured array of n records

    scale   <f4         step of the code (per particle)
    offset  <f4         value of code 0 (per particle)
    image   i1 (b, b)   code, row-major (y, x) as in the MRC stack; pixel = image * scale + offset (float32)

so numpy reads it without Celeris:

    a = np.load("stem.npy", mmap_mode="r")                   # nothing read yet; a cut-short file raises ValueError
    img = a["image"][i] * a["scale"][i] + a["offset"][i]     # particle i (0-based = the MRC slice), float32

Codec "int8-zstd" (the study's version 1z, about 2.6x smaller than float16 MRC on cryo particles, 2.25x on negative
stain): the same codes, one .i8z file per stack = three np.save arrays - head int64 [1, n, box, 1], table (scale <f4,
offset <f4) per particle, ends int64 (cumulative byte end of each particle's frame, counted from the first frame) - then
one zstd frame (level 3) per particle. Lossless over "int8" (the same values), read by particle (one seek and one frame);
a file shorter than its index says is refused. Any zstd binding reads and writes it (`zstd_codec`: zstandard, Python
3.14's compression.zstd, imagecodecs).

Quantisation (encode_int8): offset = mean of the background ring (r > 0.4 of the box); step = s / 16, s = sqrt of the
particle's weakest-shell mean power (10 shells to Nyquist, pixel-variance units: white noise of variance s^2 gives s),
so the added white rounding noise (step^2 / 12) is at most 3.3e-4 of that particle's weakest shell; a particle whose
values exceed +-127 steps (gold, carbon edges) gets a coarser step instead of clipped values. Code -128 is not used.

The folder of a job's stacks holds particles_format.json (format, version, codec, rule, pixel size, box): the files'
headers cannot carry more keys. Readers do not need it - the codec of each file is recognised from its name and
layout (`CODECS`), so a stack copied to a scratch disk alone still reads. A codec is one class here (`Codec`: file
extension, layout test, reader, writer); the setting names it (`PLANNED`: names known but refused until their codec
exists - none now); a file of a layout this version does not know is refused, never misread.

Encode is numpy on the CPU. Readers give float32 images, or (Stack.read(native16=True)) `Coded` = the codes + scale /
offset that the engine's loader sends to its device and decodes there with `decode_torch` - plain torch ops on any
device (CPU, CUDA, ROCm, XPU, MPS), bit-identical to numpy's (tests/test_particlestore.py)."""
from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING
import json
import os
import re
import threading

import numpy as np
from . import pathmap

if TYPE_CHECKING:
    import torch

try:
    from . import _cpu
except ImportError:
    _cpu = None

FORMAT = "celeris-particles"
VERSION = 1
DEFAULT = "mrcs"                      # a project.json without particle_format (projects made before int8-zstd became the default)
NEW_PROJECT_FORMAT = "int8-zstd"      # what a new project is made with (Project.__init__ writes it)
META = "particles_format.json"
STEP_DIVISOR = 16                     # step = weakest-shell level / 16: added noise 1 / (12 x 256) of that shell
RING = 0.4                            # background ring: r > RING x box (= particleimage.RING_BOX x the box radius)
NSHELL = 10
LEVELS = 127
RULE = (f"offset = mean of the ring r > {RING} box; step = max(sqrt(weakest of {NSHELL} shells' mean power) / "
        f"{STEP_DIVISOR}, max|x - offset| / {LEVELS}); code = clip(round((x - offset) / step), -{LEVELS}, {LEVELS})")
WRITER_TYPES = ("Extract", "Polish", "CtfRefine", "Subtract", "SubParticles", "ImportParticles", "ParticleSets")
                                      # job types that write particle stacks (or make an Extract that does)


# ------------------------------------------------------------------------------------------------------- the codec
def record_dtype(box: int) -> np.dtype:
    return np.dtype([("scale", "<f4"), ("offset", "<f4"), ("image", "i1", (box, box))])


_SHELLS: dict = {}


def _shell_matrix(box: int) -> tuple:
    """(ring mask (b, b), W (b * (b // 2 + 1), NSHELL) with 1 / count for each rfft2 frequency in its shell to
    Nyquist, 0 in the corners)."""
    if box not in _SHELLS:
        y = np.arange(box) - box // 2
        ring = np.hypot(y[:, None], y[None, :]) > RING * box
        k = np.hypot(np.fft.fftfreq(box)[:, None], np.fft.rfftfreq(box)[None, :]) / 0.5
        s = np.floor(k * NSHELL).astype(np.int64).reshape(-1)
        s[k.reshape(-1) >= 1] = -1
        W = np.zeros((s.size, NSHELL), np.float32)
        for j in range(NSHELL):
            m = s == j
            if m.any():
                W[m, j] = 1.0 / m.sum()
        _SHELLS[box] = (ring, W, np.array([(s == j).any() for j in range(NSHELL)]))
    return _SHELLS[box]


def steps(x: np.ndarray) -> tuple:
    """(offset, step) per particle of images x (n, b, b), float32 (module docstring's rule)."""
    x = np.asarray(x, np.float32)
    n, b = len(x), x.shape[-1]
    ring, W, has = _shell_matrix(b)
    off = x[:, ring].mean(1, dtype=np.float64).astype(np.float32) if ring.any() else x.reshape(n, -1).mean(1)
    st = np.empty(n, np.float32)
    for i in range(0, n, 256):
        F = np.abs(np.fft.rfft2(x[i:i + 256])) ** 2 / np.float32(b * b)
        p = F.reshape(len(F), -1).astype(np.float32) @ W
        st[i:i + 256] = np.sqrt(np.min(p[:, has], 1)) / STEP_DIVISOR if has.any() else 0.0
    dev = np.abs(x.reshape(n, -1) - off[:, None]).max(1) if n else np.zeros(0, np.float32)
    st = np.maximum(st, dev / LEVELS)
    return off, np.maximum(st, np.float32(1e-30)).astype(np.float32)


def encode_int8(x: np.ndarray) -> tuple:
    """(codes int8 (n, b, b), scale (n,), offset (n,)) of images x (n, b, b): steps' rule, computed in torch on the
    CPU's threads (numpy's single-threaded passes made int8-zstd stacks 2.3x slower to write than float16 MRC: Extract
    2.0 -> 4.8 s per movie on EMPIAR-10444, panel run; box 256 2.25 -> 0.42 ms per particle). Its sums and FFT
    differ from numpy's in the last float bits (step ~1e-6 relative), so about 3 in a million codes at a rounding
    boundary differ by one step from steps() + numpy - a choice of quantisation, not a stored parameter."""
    x = np.ascontiguousarray(x, np.float32)
    n, b = len(x), int(x.shape[-1]) if x.ndim == 3 else 0
    if not n:
        return np.zeros(x.shape, np.int8), np.zeros(0, np.float32), np.zeros(0, np.float32)
    # Bound the float64 offset conversion, Fourier planes and rounding
    # scratch together. Each particle is encoded independently.
    block = max(1, (8 << 20) // max(1, b * b))
    # Keep sub-batches aligned with the 256-row shell-power GEMM below.
    # An odd block introduces extra partial SIMD tiles and can change a
    # scale near a rounding boundary. Only the final block needs a tail.
    if block < 256:
        block = 1 << (block.bit_length() - 1)
    else:
        block = block // 256 * 256
    if n <= block:
        return _encode_batch(x, b)
    codes = np.empty_like(x, dtype=np.int8)
    step = np.empty(n, dtype=np.float32)
    offset = np.empty(n, dtype=np.float32)
    for start in range(0, n, block):
        rows = slice(start, start + block)
        _, step[rows], offset[rows] = _encode_batch(x[rows], b, codes[rows])
    return codes, step, offset


def _squared_magnitude(ft: torch.Tensor) -> torch.Tensor:
    """One pass over the interleaved FFT. Preserve separate FP32 roundings."""
    import torch
    if (_cpu is not None and ft.dtype == torch.complex64 and ft.device.type == "cpu"
            and ft.is_contiguous() and ft.numel() >= 131072 and not ft.requires_grad):
        out = torch.empty(ft.shape, dtype=torch.float32, device="cpu")
        if _cpu.power(ft.numpy(), out.numpy(), torch.get_num_threads()):
            return out
    return ft.real.square().add_(ft.imag.square())


def _encode_batch(x: np.ndarray, b: int, codes: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch
    n = len(x)
    ring, W, has = _shell_matrix(b)
    X = torch.from_numpy(x).reshape(n, -1)
    if ring.any():
        rv = torch.from_numpy(ring.reshape(-1).astype(np.float64))
        # Only the offset dot product needs FP64. Convert whole rows in
        # cache-sized panels, preserving all columns and the FFT batches.
        rows = max(4, ((8 << 20) // (8 * b * b)) // 4 * 4)
        if n >= rows + 4:
            # A one-row tail may take the BLAS vector dot path. Include
            # the last four rows with it to keep matrix-vector products.
            stop = (n - 4) // rows * rows
            sums = torch.cat([a.double() @ rv for a in X[:stop].split(rows)] + [X[stop:].double() @ rv])
        else:
            sums = X.double() @ rv
        off = (sums / float(rv.sum())).float()
    else:
        off = X.mean(1)
    Wt, hs = torch.from_numpy(W), torch.from_numpy(has)
    st = torch.zeros(n)
    if bool(has.any()):
        for i in range(0, n, 256):
            F = torch.fft.rfft2(torch.from_numpy(x[i:i + 256]))
            power = _squared_magnitude(F)
            del F
            p = power.reshape(len(power), -1).div_(float(b * b)) @ Wt
            del power
            st[i:i + 256] = torch.sqrt(p[:, hs].amin(1)) / STEP_DIVISOR
    if (_cpu is not None and LEVELS == 127 and x.size >= 262144 and x.flags.aligned
            and st.dtype == off.dtype == torch.float32 and st.device.type == "cpu"):
        if codes is None:
            codes = np.empty_like(x, dtype=np.int8)
        scale = st.numpy().copy()
        if _cpu.pack(x, off.numpy(), scale, codes, torch.get_num_threads()):
            return codes, scale, off.numpy()
    d = X - off[:, None]
    st = torch.maximum(torch.maximum(st, d.abs().amax(1) / LEVELS), torch.tensor(1e-30))
    d.div_(st[:, None]).round_().clamp_(-LEVELS, LEVELS)
    # Convert directly into the final stack slice using the CPU tensor
    # workers. Avoid a temporary code plane and a serial NumPy copy.
    if codes is None:
        codes = np.empty_like(x, dtype=np.int8)
    torch.from_numpy(codes).copy_(d.reshape(x.shape))
    return codes, st.numpy().astype(np.float32), off.numpy().astype(np.float32)


def decode_int8(q: np.ndarray, scale: np.ndarray, offset: np.ndarray, out=None) -> np.ndarray:
    """float32 images: q * scale + offset (the product rounded to float32, then the sum: torch's order too)."""
    out = np.multiply(q, np.asarray(scale, np.float32)[:, None, None], out=out, dtype=np.float32)
    out += np.asarray(offset, np.float32)[:, None, None]
    return out


def decode_torch(q, scale, offset, *, out=None):
    """The same decode in plain torch ops on q's device (int8 (n, b, b), scale / offset (n,) float32 there):
    bit-identical to decode_int8 (two separate elementwise ops, as numpy - never a fused multiply-add)."""
    import torch
    if out is None:
        product = q.to(torch.float32) * scale.to(torch.float32)[:, None, None]
        return product + offset.to(torch.float32)[:, None, None]
    if out.dtype != torch.float32 or out.shape != q.shape:
        raise ValueError("expected an FP32 destination matching the code shape")
    torch.mul(q, scale.to(torch.float32)[:, None, None], out=out)
    return out.add_(offset.to(torch.float32)[:, None, None])


# ------------------------------------------------------------------------------------------------------ the codecs
class Codec:
    """A compact particle-stack format: its files' extension, how to recognise one, how to read and write it. The
    setting (project / job particle_format) names it; readers find it per file (codec_of)."""
    name = ""
    ext = ""
    label = ""

    def matches(self, path: str) -> bool:                 # a file of this codec (opened only when needed)
        raise NotImplementedError

    def reader(self, path: str):                          # -> object with n, box, nbytes_per_image, read(rows), close()
        raise NotImplementedError

    def writer(self, tmp: str, n: int, box: int):         # -> object with put(at, float32 images), close(), abort()
        raise NotImplementedError

    def write(self, tmp: str, x: np.ndarray):             # all images at once (default: through writer)
        w = self.writer(tmp, len(x), int(x.shape[-1]))
        try:
            if len(x):
                w.put(np.arange(len(x)), x)
            w.close()
        except BaseException:
            w.abort()
            raise


def _npy_header(f) -> tuple:
    """(n, dtype, data offset) of an open .npy file of particle records."""
    from numpy.lib import format as npf
    try:
        major, _ = npf.read_magic(f)
        shape, _, dtype = npf.read_array_header_1_0(f) if major == 1 else npf.read_array_header_2_0(f)
    except ValueError as e:
        raise ValueError(f"{getattr(f, 'name', 'stack')}: not a particle stack ({e})") from None
    return (int(shape[0]) if len(shape) else 1), dtype, f.tell()


class _Int8Reader:
    """A compact int8 stack opened for reading: plain file reads, no memory map (the file can be replaced or removed
    at once on any system, and 8 reader threads do not serialise on numpy's structured copies)."""

    def __init__(self, path: str):
        self.path = path
        self._f = open(path, "rb")
        try:
            self.n, dt, self._at = _npy_header(self._f)
            if not Int8Npy.layout_ok(dt):
                raise ValueError(f"{path}: a .npy file of another layout ({dt.descr}), not a particle stack this "
                                 "version of Celeris reads")
            self.dtype, self.box = dt, int(dt["image"].shape[-1])
            need = self._at + self.n * dt.itemsize
            size = os.fstat(self._f.fileno()).st_size
            if size < need:
                raise ValueError(f"{path}: cut short ({size:,} of {need:,} bytes)")
        except BaseException:
            self._f.close()
            raise
        self.nbytes_per_image = int(dt.itemsize)

    def close(self):
        self._f.close()

    def _read_into(self, b: np.ndarray):
        mv = memoryview(b)
        got = 0
        while got < len(mv):
            k = self._f.readinto(mv[got:])
            if not k:
                raise ValueError(f"{self.path}: cut short")
            got += k

    def records(self, rows) -> np.ndarray:
        """Records (scale, offset, image) of rows, in their order."""
        isz = self.dtype.itemsize
        rows = np.asarray(rows, np.int64).reshape(-1)
        out = np.empty(len(rows), self.dtype)
        if not len(rows):
            return out
        if rows.min() < 0 or rows.max() >= self.n:
            raise IndexError(f"{self.path}: particle {int(rows.max()) + 1} of a stack of {self.n}")
        buf = out.view(np.uint8).reshape(len(rows), isz)
        if rows[-1] - rows[0] + 1 == len(rows) and bool(np.all(np.diff(rows) == 1)):
            self._f.seek(self._at + int(rows[0]) * isz)
            self._read_into(buf.reshape(-1))
            return out
        u, inv = np.unique(rows, return_inverse=True)
        tmp = np.empty((len(u), isz), np.uint8)
        cut = np.flatnonzero(np.diff(u) > 8) + 1          # runs (gaps of up to 8 records are read through)
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(u)]):
            lo, hi = int(u[a]), int(u[b - 1]) + 1
            blk = np.empty((hi - lo, isz), np.uint8)
            self._f.seek(self._at + lo * isz)
            self._read_into(blk.reshape(-1))
            tmp[a:b] = blk[u[a:b] - lo]
        buf[:] = tmp[inv.reshape(-1)]
        return out

    def codes(self, rows) -> "Coded":
        r = self.records(rows)
        return Coded(r["image"], r["scale"], r["offset"])

    def read(self, rows) -> np.ndarray:
        r = self.records(rows)
        return decode_int8(r["image"], r["scale"], r["offset"])


class _Int8Writer:
    def __init__(self, tmp: str, n: int, box: int):
        self._a = np.lib.format.open_memmap(tmp, mode="w+", dtype=record_dtype(box), shape=(n,))

    def put(self, at, x):
        q, st, off = encode_int8(x)
        rec = np.empty(len(q), self._a.dtype)
        rec["scale"], rec["offset"], rec["image"] = st, off, q
        self._a[np.asarray(at, np.int64)] = rec

    def close(self):
        self._a.flush()
        del self._a

    def abort(self):
        self.__dict__.pop("_a", None)


class Int8Npy(Codec):
    """Codec "int8": one .npy of records (scale <f4, offset <f4, image i1 (b, b)) per stack."""
    name, ext = "int8", ".npy"
    label = "Compact, int8 (.npy): 2x smaller than 16-bit MRC"
    read_hint = "a = numpy.load(path, mmap_mode='r'); image_i = a['image'][i] * a['scale'][i] + a['offset'][i] (float32)"

    @staticmethod
    def layout_ok(dt: np.dtype) -> bool:
        return (dt.names == ("scale", "offset", "image") and dt["image"].base == np.int8
                and len(dt["image"].shape) == 2 and dt["scale"] == np.float32 and dt["offset"] == np.float32)

    def matches(self, path: str) -> bool:
        try:
            with open(path, "rb") as f:
                return self.layout_ok(_npy_header(f)[1])
        except (OSError, ValueError):
            return False

    def reader(self, path):
        return _Int8Reader(path)

    def writer(self, tmp, n, box):
        return _Int8Writer(tmp, n, box)

    def write(self, tmp, x):
        rec = np.empty(len(x), record_dtype(int(x.shape[-1])))
        if len(x):
            q, st, off = encode_int8(x)
            rec["scale"], rec["offset"], rec["image"] = st, off, q
        with open(tmp, "wb") as f:
            np.save(f, rec)


# ------------------------------------------------------------------------------------- int8 + zstd (version 1z)
_ZSTD = None
_ZSTD_LOCK = threading.Lock()
ZSTD_LEVEL = 3                        # part of the format's version: level 1 - 19 change the size by < 0.1 % (study)


def zstd_codec() -> tuple:
    """(compress(bytes) -> bytes, decompress(bytes) -> bytes) of the first zstd binding found: zstandard (a dependency),
    Python 3.14's compression.zstd, imagecodecs. All three read and write the same frames. RuntimeError without one."""
    global _ZSTD
    with _ZSTD_LOCK:
        if _ZSTD is not None:
            return _ZSTD
        try:
            import zstandard as zs
            loc = threading.local()

            def _c(b):
                if not hasattr(loc, "c"):
                    loc.c = zs.ZstdCompressor(level=ZSTD_LEVEL)
                return loc.c.compress(b)

            def _d(b, size=-1):
                if not hasattr(loc, "d"):
                    loc.d = zs.ZstdDecompressor()
                return loc.d.decompress(b, max_output_size=max(size, 0)) if size > 0 else loc.d.decompress(b)
            _ZSTD = (_c, _d)
            return _ZSTD
        except ImportError:
            pass
        try:
            from compression import zstd as z          # Python >= 3.14
            _ZSTD = ((lambda b: z.compress(b, ZSTD_LEVEL)), (lambda b, size=-1: z.decompress(b)))
            return _ZSTD
        except ImportError:
            pass
        try:
            import imagecodecs as ic
            if not hasattr(ic, "zstd_decode"):
                raise ImportError("imagecodecs without zstd")
            _ZSTD = ((lambda b: ic.zstd_encode(b, level=ZSTD_LEVEL)), (lambda b, size=-1: ic.zstd_decode(b)))
            return _ZSTD
        except ImportError:
            pass
    raise RuntimeError("particle format int8-zstd needs a zstd library: pip install zstandard (or Python 3.14, or "
                       "imagecodecs)")


class Coded:
    """Compact images not decoded yet: int8 codes (n, b, b) + scale / offset (n,), value = code x scale + offset.
    Readers hand these to the engine's loader (Stack.read(native16=True)), which decodes on its device
    (to(dev): decode_torch there; numpy on the CPU) - a quarter of float32's bytes cross to the GPU."""
    __slots__ = ("q", "scale", "offset")

    def __init__(self, q, scale, offset):
        self.q = q
        self.scale = np.asarray(scale, np.float32)
        self.offset = np.asarray(offset, np.float32)

    def __len__(self):
        return len(self.q)

    @property
    def shape(self):
        return self.q.shape

    def __getitem__(self, i):
        return Coded(self.q[i], self.scale[i], self.offset[i])

    def negate(self, sign):
        """Times sign per particle (-1: protein dark in its file): exact on scale and offset."""
        sg = np.asarray(sign, np.float32)
        return Coded(self.q, self.scale * sg, self.offset * sg)

    def decode(self) -> np.ndarray:
        return decode_int8(self.q, self.scale, self.offset)

    def to(self, dev, *, out=None):
        """float32 torch images on dev, decoded there (plain torch ops on a GPU; numpy on the CPU), = decode()."""
        import torch
        from . import gpu
        if not gpu.is_gpu(dev):
            if out is None:
                return torch.from_numpy(self.decode())
            if out.dtype != torch.float32 or out.shape != self.q.shape:
                raise ValueError("expected an FP32 destination matching the code shape")
            decode_int8(self.q, self.scale, self.offset, out=out.numpy())
            return out
        q = torch.as_tensor(np.ascontiguousarray(self.q)).to(dev, non_blocking=False)
        return decode_torch(q, torch.as_tensor(self.scale).to(dev), torch.as_tensor(self.offset).to(dev), out=out)


def _i8z_head(f, path: str = "") -> tuple:
    """(n, box, block, table, ends, base) of an open version-1z file."""
    try:
        head = np.load(f, allow_pickle=False)
        if head.dtype != np.int64 or head.shape != (4,) or int(head[0]) != 1:
            raise ValueError(f"head {head!r}")
        table = np.load(f, allow_pickle=False)
        ends = np.load(f, allow_pickle=False)
    except (ValueError, EOFError, OSError) as e:
        raise ValueError(f"{path}: not an int8-zstd particle stack this version of Celeris reads ({e})") from None
    _, n, b, k = (int(v) for v in head)
    if table.dtype.names != ("scale", "offset") or len(table) != n or k < 1 or len(ends) != (n + k - 1) // k:
        raise ValueError(f"{path}: an int8-zstd stack with an inconsistent index")
    return n, b, k, table, ends, f.tell()


_PARALLEL_READ_BYTES = 8 << 20


class _ZstReader:
    """A version-1z stack opened for reading: the three small arrays at open, then one seek + one zstd frame per
    particle (neighbouring frames read in one go)."""

    def __init__(self, path: str):
        self.path = path
        self._f = open(path, "rb")
        try:
            self.n, self.box, self.block, self.table, self.ends, self.base = _i8z_head(self._f, path)
            need = self.base + (int(self.ends[-1]) if len(self.ends) else 0)
            size = os.fstat(self._f.fileno()).st_size
            if size < need:
                raise ValueError(f"{path}: cut short ({size:,} of {need:,} bytes)")
        except BaseException:
            self._f.close()
            raise
        self._dec = zstd_codec()[1]
        self.nbytes_per_image = int(round((need - self.base) / max(1, self.n) + 8))

    def close(self):
        self._f.close()

    def codes(self, rows) -> Coded:
        rows = np.asarray(rows, np.int64).reshape(-1)
        b, k = self.box, self.block
        q = np.empty((len(rows), b, b), np.int8)
        if len(rows):
            if rows.min() < 0 or rows.max() >= self.n:
                raise IndexError(f"{self.path}: particle {int(rows.max()) + 1} of a stack of {self.n}")
            blocks, inv = np.unique(rows // k, return_inverse=True)
            ends = self.ends
            lo = np.where(blocks > 0, ends[np.maximum(blocks - 1, 0)], 0)
            hi = ends[blocks]
            # Decode neighbouring frames straight into their output rows.
            # Bound each read and avoid a second copy of the compressed stack.
            per = b * b
            order = np.argsort(inv.reshape(-1), kind="stable")
            edges = np.r_[0, np.cumsum(np.bincount(inv.reshape(-1)))]
            # In a worker thread the caller already parallelises reads.
            # Otherwise split large single-image frames into four contiguous
            # ranges. Positional reads share no seek cursor. All requests
            # for one frame, including duplicate rows, stay in one range.
            parallel = (hasattr(os, "pread") and len(blocks) >= 32 and k == 1
                        and per * len(blocks) >= _PARALLEL_READ_BYTES and threading.current_thread() is threading.main_thread())
            budget = (1 if parallel else 4) << 20

            def decode(start: int | np.int64, end: int | np.int64) -> None:
                while start < end:
                    stop = start + 1
                    while (stop < end and blocks[stop] == blocks[stop - 1] + 1
                           and hi[stop] - lo[start] <= budget):
                        stop += 1
                    offset = self.base + int(lo[start])
                    size = int(hi[stop - 1] - lo[start])
                    if parallel:
                        raw = memoryview(os.pread(self._f.fileno(), size, offset))
                    else:
                        self._f.seek(offset)
                        raw = memoryview(self._f.read(size))
                    if len(raw) != size:
                        raise ValueError(f"{self.path}: cut short")
                    for j in range(start, stop):
                        frame = raw[int(lo[j] - lo[start]):int(hi[j] - lo[start])]
                        pixels = np.frombuffer(self._dec(frame, per * k), np.int8).reshape(-1, b, b)
                        for dest in order[edges[j]:edges[j + 1]]:
                            q[dest] = pixels[rows[dest] - blocks[j] * k]
                        del frame, pixels
                    del raw
                    start = stop

            if parallel:
                from concurrent.futures import ThreadPoolExecutor
                cuts = np.linspace(0, len(blocks), 5, dtype=int)
                with ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(decode, cuts[:-1], cuts[1:]))
            else:
                decode(0, len(blocks))
        t = self.table[rows]
        return Coded(q, np.ascontiguousarray(t["scale"]), np.ascontiguousarray(t["offset"]))

    def read(self, rows) -> np.ndarray:
        return self.codes(rows).decode()


class _ZstWriter:
    """Codes encoded as put, compressed and written by close (one zstd frame per particle)."""

    def __init__(self, tmp: str, n: int, box: int):
        zstd_codec()                                       # (no binding: refused before any work)
        self.tmp, self.n, self.box = tmp, int(n), int(box)
        self._q = np.zeros((self.n, self.box, self.box), np.int8)
        self._t = np.zeros(self.n, [("scale", "<f4"), ("offset", "<f4")])
        self._t["scale"] = 1.0

    def put(self, at, x):
        q, st, off = encode_int8(x)
        at = np.asarray(at, np.int64)
        self._q[at], self._t["scale"][at], self._t["offset"][at] = q, st, off

    def close(self):
        _write_i8z(self.tmp, self._q, self._t)
        self._q = None

    def abort(self):
        self._q = None


def _write_i8z(path: str, q: np.ndarray, table: np.ndarray):
    comp = zstd_codec()[0]

    def compress(image: np.ndarray) -> bytes:
        return comp(memoryview(np.ascontiguousarray(image)).cast("B"))

    def frames() -> Iterator[bytes]:
        if q.nbytes < 8 << 20 or len(q) < 8:
            yield from map(compress, q)
            return
        from concurrent.futures import ThreadPoolExecutor
        # Bound the number of completed frames waiting on the file writer.
        batch = max(8, min(64, (8 << 20) // q[0].nbytes))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(q), batch):
                yield from pool.map(compress, q[start:start + batch])

    with open(path, "wb") as f:
        np.save(f, np.array([1, len(q), int(q.shape[-1]) if q.ndim == 3 else 0, 1], np.int64))
        np.save(f, table)
        # Reserve the index, then fill it once frame lengths are known.
        index = f.tell()
        ends = np.zeros(len(q), np.int64)
        np.save(f, ends)
        base = f.tell()
        for i, frame in enumerate(frames()):
            f.write(frame)
            ends[i] = f.tell() - base
        f.seek(index)
        np.save(f, ends)


class Int8Zstd(Codec):
    """Codec "int8-zstd" (version 1z): the int8 codes of "int8" (the same values), each particle one zstd frame
    (level 3) after three np.save arrays - head int64 [1, n, box, 1], table (scale <f4, offset <f4) per particle,
    ends int64 per frame (byte end, counted from the first frame). Lossless over "int8", about 1.3x smaller on cryo
    particles; read by particle (one seek, one frame)."""
    name, ext = "int8-zstd", ".i8z"
    label = "Compact, int8 + zstd (.i8z): about 2.6x smaller than 16-bit MRC"
    read_hint = ("f = open(path, 'rb'); head = numpy.load(f); table = numpy.load(f); ends = numpy.load(f); "
                 "base = f.tell(); particle i: f.seek(base + (ends[i - 1] if i else 0)); codes = numpy.frombuffer("
                 "zstd.decompress(f.read(ends[i] - (ends[i - 1] if i else 0))), numpy.int8).reshape(b, b); "
                 "image = codes * table['scale'][i] + table['offset'][i]")

    def matches(self, path: str) -> bool:
        try:
            with open(path, "rb") as f:
                _i8z_head(f, path)
            return True
        except (OSError, ValueError):
            return False

    def reader(self, path):
        return _ZstReader(path)

    def writer(self, tmp, n, box):
        return _ZstWriter(tmp, n, box)

    def write(self, tmp, x):
        b = int(x.shape[-1]) if np.ndim(x) == 3 else 0
        t = np.zeros(len(x), [("scale", "<f4"), ("offset", "<f4")])
        if len(x):
            q, t["scale"], t["offset"] = encode_int8(x)
        else:
            q = np.empty((0, b, b), np.int8)
        _write_i8z(tmp, q, t)


CODECS = {c.name: c for c in (Int8Npy(), Int8Zstd())}   # implemented compact codecs, by the name the setting holds
PLANNED: tuple = ()                            # known names, refused until their codec is here
FORMATS = ("mrcs",) + tuple(CODECS)            # what a project / job may write now
KNOWN = FORMATS + PLANNED
LABELS = dict(mrcs="MRC, 16-bit (.mrcs, float16)", **{k: c.label for k, c in CODECS.items()})


def check_format(fmt: str) -> str:
    """fmt when this version writes it; else ValueError saying why (planned, or unknown)."""
    if fmt in FORMATS:
        return fmt
    if fmt in PLANNED:
        raise ValueError(f"particle format {fmt!r} is not available in this version of Celeris yet "
                         f"(available: {', '.join(FORMATS)})")
    raise ValueError(f"particle format {fmt!r}: one of {', '.join(FORMATS)}")


def ext_for(fmt: str) -> str:
    return ".mrcs" if fmt == "mrcs" else CODECS[check_format(fmt)].ext


def codec_of(path: str):
    """The compact codec of a stack file (by its extension, then its layout when several share one), None for MRC."""
    low = str(path).lower()
    if low.endswith((".mrcs", ".mrc", ".st", ".map")):
        return None
    cands = [c for c in CODECS.values() if low.endswith(c.ext)]
    if len(cands) == 1:
        return cands[0]
    for c in cands:
        if c.matches(path):
            return c
    return None


def is_compact(path: str) -> bool:
    """A compact particle stack (a codec's file, by its name)."""
    low = str(path).lower()
    return any(low.endswith(c.ext) for c in CODECS.values())


# ------------------------------------------------------------------------------------------- reading one stack file
_MODE_BYTES = {0: 1, 1: 2, 2: 4, 3: 4, 4: 8, 6: 2, 12: 2}


def unreadable_stack(path: str) -> str:
    """Why a stack file gives no images (mrcfile's data None): empty, truncated (its size against what its MRC header
    needs), or not an MRC file - e.g. a compact stack of a codec this code does not know (written by newer Celeris)."""
    try:
        size = os.path.getsize(path)
    except OSError as e:
        return f"{path}: cannot be read ({e})"
    if size == 0:
        return f"{path}: empty particle stack (0 bytes): its job was stopped or failed while writing it"
    try:
        with open(path, "rb") as f:
            head = f.read(1024)
    except OSError as e:                        # (permission denied, a file gone between the two calls)
        return f"{path}: cannot be read ({size:,} bytes; {e})"
    known = ", ".join(f"{c.ext} ({c.name})" for c in CODECS.values())
    if len(head) < 1024 or head[208:211] != b"MAP":
        return (f"{path}: not an MRC stack ({size:,} bytes, no MRC header) nor a compact stack this Celeris reads "
                f"({known}): written by another program or by a newer Celeris - run this job on the code that wrote it")
    nx, ny, nz, mode = (int(x) for x in np.frombuffer(head[:16], "<i4"))
    nsymbt = int(np.frombuffer(head[92:96], "<i4")[0])
    per = _MODE_BYTES.get(mode)
    if per is None:
        return f"{path}: MRC stack of mode {mode}, which this Celeris does not read ({size:,} bytes)"
    need = 1024 + max(nsymbt, 0) + nx * ny * nz * per
    if size < need:
        return (f"{path}: truncated particle stack: {size:,} bytes, its header ({nx} x {ny} x {nz}, mode {mode}) "
                f"needs {need:,} - its job was stopped or failed while writing it, or the copy is incomplete")
    return f"{path}: MRC stack with no readable data ({nx} x {ny} x {nz}, mode {mode}, {size:,} bytes)"


class Stack:
    """One particle stack file, MRC or compact, opened for reading: len(), n, box, kind ("mrcs" or the codec's
    name), stored dtype (MRC), apix (MRC header; 0 for compact files: meta_of), read(rows) -> float32 (n, b, b).
    Use as a context manager (open_stack), or call close()."""

    def __init__(self, path: str):
        path = pathmap.native(path)                 # (a stack recorded on WSL opened on Windows, or the reverse)
        self.path = path
        codec = codec_of(path)
        if codec is not None:
            self._r = codec.reader(path)
            self.kind, self.codec = codec.name, codec
            self.n, self.box = int(self._r.n), int(self._r.box)
            self.stored = np.dtype(np.int8)
            self.apix = 0.0
            self.nbytes_per_image = int(self._r.nbytes_per_image)
            return
        import mrcfile
        try:
            self._m = mrcfile.mmap(path, mode="r", permissive=True)
        except (ValueError, OSError) as e:          # (an empty or cut header: mrcfile's own words name no file)
            if not os.path.exists(path):
                raise
            raise ValueError(unreadable_stack(path)) from e
        d = self._m.data
        if d is None:
            self._m.close()
            raise ValueError(unreadable_stack(path))
        self._d = d if d.ndim == 3 else d[None]
        self.kind, self.codec = "mrcs", None
        self.n, self.box = int(self._d.shape[0]), int(self._d.shape[-1])
        self.stored = self._d.dtype
        self.apix = float(self._m.voxel_size.x)
        self.nbytes_per_image = self.box * self.box * self.stored.itemsize

    def __len__(self):
        return self.n

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def close(self):
        if self.codec is not None:
            self._r.close()
        else:
            self._d = None
            self._m.close()

    def read(self, rows=None, native16: bool = False) -> np.ndarray:
        """Images of rows (all when None; an int, a slice or an index array), float32 (n, b, b) - or, native16, a
        float16 MRC stack's values as float16 and a compact stack's as Coded (codes + scale / offset): the caller
        converts / decodes them (the engine's loader, on its device)."""
        if isinstance(rows, (int, np.integer)):
            return self.read(np.array([int(rows)]), native16)[0]
        if isinstance(rows, slice):
            rows = np.arange(self.n)[rows]
        if self.codec is not None:
            r = np.arange(self.n) if rows is None else rows
            return self._r.codes(r) if native16 else self._r.read(r)
        d = self._d
        if rows is None:
            sl = slice(0, self.n)
        else:
            rows = np.asarray(rows, np.int64).reshape(-1)
            if len(rows) and (int(rows.min()) < 0 or int(rows.max()) >= self.n):
                bad = int(rows.max()) if int(rows.max()) >= self.n else int(rows.min())   # (a slice past the end
                raise IndexError(f"{self.path}: particle {bad + 1} of a stack of {self.n}")  # reads short, silently)
            sl = rows
            if len(rows) and rows[-1] - rows[0] + 1 == len(rows) and bool(np.all(np.diff(rows) == 1)):
                sl = slice(int(rows[0]), int(rows[-1]) + 1)     # one ascending run: no fancy-index copy
        keep = native16 and d.dtype == np.float16
        if isinstance(sl, slice):      # (np.array: a copy - the slice is a view of the mapping, which closes)
            return np.array(d[sl]) if keep else np.array(d[sl], dtype=np.float32)
        return d[sl] if keep else np.asarray(d[sl], dtype=np.float32)

    def __getitem__(self, i):
        return self.read(i)


def open_stack(path: str) -> Stack:
    """with open_stack(path) as s: s.read(rows) - any particle stack (MRC or compact), detected per file."""
    return Stack(path)


def read_images(path: str, rows=None, native16: bool = False) -> np.ndarray:
    """float32 images (n, b, b) of rows (all when None) of one stack file, MRC or compact."""
    with Stack(path) as s:
        return s.read(rows, native16)


def stack_shape(path: str) -> tuple:
    """(n, box) of a stack file from its header."""
    with Stack(path) as s:
        return s.n, s.box


def check_stack(path: str) -> bool:
    """A complete, readable stack file (the header's particles all there)."""
    try:
        with Stack(path) as s:
            if s.kind == "mrcs":
                from .moviejobs import truncated
                return not truncated(path)
        return True
    except (OSError, ValueError):
        return False


def read_rows(stacks, slices, sign=None, rows=None, box: int | None = None, where=None) -> np.ndarray:
    """float32 images of particle rows from any number of stack files: stacks / slices / sign per particle (the
    columns of Project.particles: file, 0-based index, -1 for protein dark in its file), rows: which particles (all
    when None), in that order. where(path) -> the file to open (e.g. project.abs + scratch.local_path)."""
    stacks = np.asarray(stacks, dtype=object)
    slices = np.asarray(slices, np.int64)
    rows = np.arange(len(stacks)) if rows is None else np.asarray(rows, np.int64).reshape(-1)
    out = None
    for f in dict.fromkeys(stacks[rows]):
        k = np.flatnonzero(stacks[rows] == f)
        with Stack(where(f) if where is not None else f) as s:
            if out is None:
                out = np.empty((len(rows), box or s.box, box or s.box), np.float32)
            out[k] = s.read(slices[rows[k]])
    if out is None:
        out = np.empty((0, box or 0, box or 0), np.float32)
    if sign is not None:
        sg = np.asarray(sign, np.float32)[rows]
        if (sg != 1).any():
            out *= sg[:, None, None]
    return out


# --------------------------------------------------------------------------------------------------------- writing
def _tmp_name(path: str) -> str:
    base, ext = os.path.splitext(path)
    return f"{base}.tmp{os.getpid()}_{threading.get_ident()}{ext}"     # (pipeline.verify_tail removes a dead one's)


def write_stack(path: str, images, apix: float, fmt: str = DEFAULT, dtype: str = "float16") -> str:
    """Images (n, b, b) (array or tensor) as one stack file, written to a temporary name and renamed onto path: fmt
    "mrcs" = MRC float16 (where the values fit it: project.fits_float16) or float32 (dtype), a codec's name = that
    compact format (path with its extension; particles_format.json written beside the job's stacks). Returns what
    was written: "float16", "float32" or the codec's name."""
    if hasattr(images, "detach"):
        images = images.detach().cpu().numpy()
    if fmt == "mrcs":
        from .maputil import write_mrc
        from .project import fits_float16
        if dtype == "float16" and not fits_float16(images):
            dtype = "float32"
        write_mrc(path, images, apix, dtype)
        return dtype
    codec = CODECS[check_format(fmt)]
    if not str(path).lower().endswith(codec.ext):
        raise ValueError(f"{path}: a {fmt} particle stack is a {codec.ext} file")
    x = np.asarray(images, np.float32)
    if x.ndim == 2:
        x = x[None]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = _tmp_name(path)
    try:
        codec.write(tmp, x)
        pathmap.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    _note_folder(path, fmt, apix, int(x.shape[-1]))
    return fmt


class StackWriter:
    """A stack of n images written in parts (put(at, images) in any order), for stacks too large to hold at once:
    a temporary file renamed onto path by close() (abort() removes it). fmt / dtype as write_stack (MRC float16
    values clipped to its range)."""

    def __init__(self, path: str, n: int, box: int, apix: float, fmt: str = DEFAULT, dtype: str = "float16"):
        self.path, self.n, self.box, self.apix, self.fmt, self.dtype = path, int(n), int(box), float(apix), fmt, dtype
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        self.tmp = _tmp_name(path)
        if fmt == "mrcs":
            import mrcfile
            self._m = mrcfile.new_mmap(self.tmp, shape=(self.n, self.box, self.box),
                                       mrc_mode=12 if dtype == "float16" else 2, overwrite=True)
            self._m.voxel_size = self.apix
        else:
            codec = CODECS[check_format(fmt)]
            if not str(path).lower().endswith(codec.ext):
                raise ValueError(f"{path}: a {fmt} particle stack is a {codec.ext} file")
            self._w = codec.writer(self.tmp, self.n, self.box)

    def put(self, at, images):
        at = np.asarray(at, np.int64).reshape(-1)
        x = np.asarray(images, np.float32).reshape(len(at), self.box, self.box)
        if self.fmt == "mrcs":
            self._m.data[at] = np.clip(x, -65000, 65000) if self.dtype == "float16" else x
        else:
            self._w.put(at, x)

    stat_bytes = 1 << 28        # close(): MRC header statistics summed over parts of this many bytes (float64 sums)

    def _header_stats(self):
        """min / max / mean / rms of the stack into the MRC header, part by part: mrcfile's update_header_stats makes a
        temporary as large as the stack for its standard deviation even memory-mapped (100,000 images of 512 px: ~98
        GiB at the end of a streamed export)."""
        d, h = self._m.data, self._m.header
        per = max(1, int(self.stat_bytes // (8 * self.box * self.box)))
        lo, hi, mean, m2, n = np.inf, -np.inf, 0.0, 0.0, 0
        for a in range(0, self.n, per):             # (per part: count, mean, squared deviations - combined as Chan et
            x = np.asarray(d[a:a + per], np.float64)   # al.: a sum of squares less n mean^2 cancelled to rms 0 for a
            lo, hi = np.minimum(lo, x.min()), np.maximum(hi, x.max())   # stack of ones with one pixel a step above;
            k, mk = x.size, float(x.mean())                             # NaN carried as update_header_stats did)
            m2k = float(np.square(x - mk).sum())
            dlt, tot = mk - mean, n + k
            mean, m2, n = mean + dlt * k / tot, m2 + m2k + dlt * dlt * n * k / tot, tot
        if n:
            if not (np.isfinite(lo) and np.isfinite(hi)):
                import warnings
                warnings.warn(f"{self.path}: the stack holds values that are not finite - header statistics NaN",
                              RuntimeWarning, stacklevel=2)
            h.dmin, h.dmax, h.dmean = float(lo), float(hi), mean
            h.rms = float(np.sqrt(max(m2 / n, 0.0)))
        else:                                       # (MRC's "not computed": dmax < dmin, dmean and rms below both)
            h.dmin, h.dmax, h.dmean, h.rms = 0.0, -1.0, -2.0, -1.0

    def close(self) -> str:
        if self.fmt == "mrcs":
            self._header_stats()
            self._m.close()
        else:
            self._w.close()
        pathmap.replace(self.tmp, self.path)
        if self.fmt != "mrcs":
            _note_folder(self.path, self.fmt, self.apix, self.box)
        return self.path

    def abort(self):
        try:
            if self.fmt == "mrcs":
                self._m.close()
            else:
                self._w.abort()
        except Exception:                            # noqa: BLE001 - only the temporary file matters
            pass
        if os.path.exists(self.tmp):
            os.remove(self.tmp)


_NOTED: set = set()
_NOTED_LOCK = threading.Lock()


def _note_folder(path: str, fmt: str, apix: float, box: int):
    """particles_format.json in the job's Particles folder (the stack's folder up to a folder named Particles), once
    per folder and process."""
    d = os.path.dirname(os.path.abspath(path))
    p, top = d, d
    for _ in range(4):
        if os.path.basename(p) == "Particles":
            top = p
            break
        p = os.path.dirname(p)
    with _NOTED_LOCK:
        if (top, fmt) in _NOTED and os.path.exists(os.path.join(top, META)):
            return
        _NOTED.add((top, fmt))
    write_meta(top, fmt, apix=apix, box=box)


def write_meta(folder: str, codec: str = "int8", **kw) -> str:
    """particles_format.json in folder (atomic): format, version, codec, rule, how to read it with numpy, kw."""
    body = dict(format=FORMAT, version=VERSION, codec=codec, rule=RULE, read=getattr(CODECS.get(codec), "read_hint", ""),
                **{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in kw.items()})
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, META)
    tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(body, f, indent=1)
    pathmap.replace(tmp, p)
    return p


def meta_of(path: str) -> dict:
    """particles_format.json of the folder holding a compact stack (looked for up to three folders up), {} when none."""
    d = os.path.dirname(os.path.abspath(path))
    for _ in range(4):
        p = os.path.join(d, META)
        if os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as f:
                    return json.load(f)
            except (OSError, ValueError):
                return {}
        d = os.path.dirname(d)
    return {}


def to_mrcs(src: str, dest: str, apix: float | None = None, dtype: str = "float16", sign: float = 1.0) -> str:
    """An MRC stack (float16 where the values fit, else float32) of any stack file, the values as stored (times
    sign): for RELION / cryoSPARC. Written atomically; returns dest."""
    with Stack(src) as s:
        a = apix or s.apix or float(meta_of(src).get("apix") or 0) or 1.0
        out = []
        for i in range(0, s.n, 1024):
            out.append(s.read(np.arange(i, min(i + 1024, s.n))))
        imgs = np.concatenate(out) if out else np.zeros((0, s.box, s.box), np.float32)
    if sign != 1:
        imgs *= np.float32(sign)
    write_stack(dest, imgs, a, "mrcs", dtype)
    return dest


def mrcs_name(path: str) -> str:
    """The MRC file name of a stack: x.npy / x.i8z -> x.mrcs, x.mrc -> x.mrcs, x.mrcs as is."""
    b = os.path.basename(str(path))
    c = codec_of(b)
    if c is not None and b.lower().endswith(c.ext):
        return b[:-len(c.ext)] + ".mrcs"
    return b + "s" if b.endswith(".mrc") else b if b.endswith(".mrcs") else b + ".mrcs"


CACHE = "stacks_mrc"                # data/NNN/stacks_mrc: kept MRC copies of a job's compact stacks (a clearable cache)
PRECISIONS = ("float16", "float32")


def check_precision(dtype: str) -> str:
    if dtype not in PRECISIONS:
        raise ValueError(f"precision {dtype!r}: float16 or float32")
    return dtype


def mrc_cache_path(src: str) -> str:
    """Where the kept MRC copy of a compact stack goes: <the folder holding its Particles folder>/stacks_mrc/<the same
    sub-path>.mrcs - for a job's data/NNN/Particles/... that is data/NNN/stacks_mrc/..., a cache of that job's that
    the dashboard's storage card clears and a purge removes with the stacks."""
    real = os.path.abspath(src)
    d = os.path.dirname(real)
    for _ in range(4):
        if os.path.basename(d) == "Particles":
            rel = os.path.relpath(os.path.dirname(real), d)
            sub = "" if rel == "." else rel
            return os.path.join(os.path.dirname(d), CACHE, sub, mrcs_name(real))
        d = os.path.dirname(d)
    return os.path.join(os.path.dirname(real), CACHE, mrcs_name(real))


def _mrc_mode(path: str):
    """The MRC data type of a file ("float16" / "float32" / other), None when unreadable."""
    try:
        import mrcfile
        with mrcfile.open(path, header_only=True, permissive=True) as m:
            return {12: "float16", 2: "float32"}.get(int(m.header.mode), str(int(m.header.mode)))
    except Exception:
        return None


class MrcCopies:
    """MRC stacks for compact stacks, for programs that read only MRC (RELION, cryoSPARC, cryoDRGN, EMPIAR).

    folder given: the copies go there (an export's own destination), named <stack>.mrcs (k_<stack>.mrcs when two
    stacks share a name); folder None: the kept copies of mrc_cache_path (reused by later exports, cleared by the
    storage card). A copy already there, newer than its stack and of the asked precision is reused. dtype: "float16"
    (values beyond its range: float32) or "float32". path(src) gives the MRC file to name (an MRC stack: itself);
    files / written / reused / bytes count what was named."""

    def __init__(self, folder: str | None = None, dtype: str = "float16"):
        self.folder, self.dtype = folder, check_precision(dtype)
        self.map: dict = {}
        self.used: set = set()
        self.written = self.reused = self.bytes = 0

    def _dest(self, src: str, dest: str | None) -> str:
        """Where src's MRC copy goes (dest: the caller's own name for it), taken so no other stack gets the name."""
        if dest is not None:
            pass
        elif self.folder is None:
            dest = mrc_cache_path(src)
        else:
            b = mrcs_name(src)
            dest, k = os.path.join(self.folder, b), 1
            while dest in self.used:
                k += 1
                dest = os.path.join(self.folder, f"{k}_{b}")
        self.used.add(dest)
        return dest

    def _fresh(self, src: str, dest: str) -> bool:
        return (os.path.exists(dest) and os.path.getmtime(dest) >= os.path.getmtime(src)
                and _mrc_mode(dest) in ((self.dtype, "float32") if self.dtype == "float16" else (self.dtype,)))

    def _record(self, src: str, dest: str, fresh: bool) -> str:
        if fresh:
            self.reused += 1
        else:
            self.written += 1
        self.bytes += os.path.getsize(dest)
        self.map[src] = dest
        return dest

    def path(self, src: str, dest: str | None = None) -> str:
        """The MRC file for src (written when needed); dest: that file's path (a folder-mode name of the caller's)."""
        src = str(src)
        if src in self.map:
            return self.map[src]
        if not is_compact(src):
            self.map[src] = src
            return src
        dest = self._dest(src, dest)
        fresh = self._fresh(src, dest)
        if not fresh:
            to_mrcs(src, dest, dtype=self.dtype)
        return self._record(src, dest, fresh)

    def prepare(self, srcs, dests=None, threads: int | None = None) -> None:
        """path() of many stacks at once: the same files under the same names as path(src) called in this order, the
        copies written by several threads (decode, float16 and the write release the interpreter lock: 9,600
        particles of 256 px in 48 int8-zstd stacks 10.7 s one after the other, 3.5 s by 8 threads). A stack file
        beyond BIG_BYTES is written on its own after the others (to_mrcs holds a whole stack in memory)."""
        from concurrent.futures import ThreadPoolExecutor
        todo, seen = [], set()
        for i, src in enumerate(srcs):
            src = str(src)
            if src in self.map or src in seen or not is_compact(src):
                continue
            seen.add(src)
            dest = self._dest(src, None if dests is None else dests[i])
            todo.append((src, dest, self._fresh(src, dest)))
        work = [(s_, d_) for s_, d_, fresh in todo if not fresh]
        big = [w for w in work if os.path.getsize(w[0]) > self.BIG_BYTES]
        small = [w for w in work if w not in big]
        n = min(threads or self.THREADS, os.cpu_count() or 1, len(small))
        if n > 1:
            with ThreadPoolExecutor(n) as ex:
                list(ex.map(lambda w: to_mrcs(w[0], w[1], dtype=self.dtype), small))
        else:
            big = small + big
        for s_, d_ in big:
            to_mrcs(s_, d_, dtype=self.dtype)
        for s_, d_, fresh in todo:
            self._record(s_, d_, fresh)

    THREADS = 8                 # prepare: copies written at once
    BIG_BYTES = 1 << 28         # prepare: a compact stack file larger than this (about 1.3 GB of float32 images) alone

    @property
    def files(self) -> int:
        return len(self.used)

    def where(self) -> str:
        return self.folder if self.folder is not None else "the stacks' jobs' data/NNN/" + CACHE

    def summary(self) -> dict:
        """Summary keys of an export: how many MRC files, GB and where (nothing when no compact stack was named)."""
        if not self.files:
            return {}
        return dict(mrc_files=self.files, mrc_written=self.written, mrc_reused=self.reused,
                    mrc_gb=round(self.bytes / 1e9, 3), mrc_bytes=int(self.bytes), mrc_precision=self.dtype, mrc_folder=self.where(),
                    mrc_kept=self.folder is None)

    def note(self) -> str:
        if not self.files:
            return ""
        return (f"{self.files} compact particle stacks as MRC ({self.dtype}; {self.written} written, {self.reused} "
                f"reused): {self.bytes / 1e9:.2f} GB in {self.where()}")


def image_names_as_mrc(names, folder: str | None, root: str = "", dtype: str = "float16", copies=None) -> list:
    """RELION rlnImageName values ("n@path") with every compact stack replaced by its MRC copy (MrcCopies(folder,
    dtype), or the given copies; paths relative to root resolved there): a .star that RELION reads. Names of MRC
    stacks are kept as they are."""
    mc = copies if copies is not None else MrcCopies(folder, dtype)
    out = []
    names = [str(v) for v in names]
    files = dict.fromkeys(x.split("@", 1)[-1] for x in names)        # (each stack once, in the rows' order)
    mc.prepare([f if not root else pathmap.join(root, f) for f in files])
    for x in names:
        i, p = x.split("@", 1) if "@" in x else ("1", x)
        real = p if not root else pathmap.join(root, p)
        out.append(f"{i}@{mc.path(real) if is_compact(real) else p}")
    return out


# -------------------------------------------------------------------------------------- project and job settings
def project_format(project) -> str:
    """The project's particle_format (project.json; "mrcs" when unset or unreadable)."""
    root = project if isinstance(project, str) else getattr(project, "root", None)
    if not root:
        return DEFAULT
    try:
        with open(os.path.join(root, "project.json"), encoding="utf-8") as f:
            v = json.load(f).get("particle_format")
    except (OSError, ValueError, TypeError, AttributeError):
        return DEFAULT
    return v if v in KNOWN else DEFAULT


def new_project_format(log=print) -> str:
    """The particle_format a NEW project is made with: NEW_PROJECT_FORMAT ("int8-zstd"), or "int8" - logged - when no
    zstd binding can be imported. Projects whose project.json has no particle_format stay DEFAULT (mrcs)."""
    try:
        zstd_codec()
    except Exception as e:                                  # noqa: BLE001 - RuntimeError / ImportError: no binding
        log(f"[particles] no zstd library ({e}); this project writes int8 (.npy) particle stacks instead of int8-zstd")
        return "int8"
    return NEW_PROJECT_FORMAT


def set_project_format(project, fmt: str) -> str:
    """Save the project's particle_format (project.json, atomically). Jobs made after it write their stacks so;
    jobs already made keep theirs."""
    check_format(fmt)
    root = project if isinstance(project, str) else project.root
    from .scratch import _write_project_json
    _write_project_json(root, lambda d: d.update(particle_format=fmt))
    return fmt


def job_format(job) -> str:
    """The format a job writes its stacks in: its params' particle_format (recorded when it was made), "mrcs" for
    a job made before the setting existed. A format this version does not write (made by a newer one, or planned):
    ValueError - never silently another format."""
    v = (getattr(job, "params", None) or {}).get("particle_format")
    if v == "project":                         # (a setting changed in place on a queued job: Project.new_job resolves it)
        return project_format(getattr(job, "root", None) or "")
    return DEFAULT if not v else check_format(v)


def stack_path(job, movie: dict, fmt: str | None = None) -> str:
    """data/NNN/Particles/<subdir>/<stem>.mrcs, .npy or .i8z of a job's stack of one micrograph (its first write;
    written again: stack_versions)."""
    return job.per_movie("Particles", movie, ext_for(fmt or job_format(job)))


_VERSION = re.compile(r"\.w(\d+)$", re.I)       # (case ignored: x.W2 and x.w2 are one name on some file systems)


def stack_versions(base: str, first: bool = False, taken=None) -> list[tuple[int, str]]:
    """The files of one micrograph's stack on disk, (write number, path): base itself is write 1, a stack written
    again goes to <stem>.w<k><ext> (Project.add_particles) - a new name per write, so rows read before a rewrite never
    point into the new file's images (the same-count window file times cannot see). Any extension
    (a job's format may change).
    first: base is the micrograph's first-write name (stack_path), so a stem that itself ends in .w<k> (a movie named
    so) is the stem, not a later write of the micrograph without it.
    taken(stem): whether ANOTHER micrograph has this stem - its first write <stem><ext> is then not this one's
    write k. Without the two, micrographs X and X.w2 of one folder were one stack's writes, and writing one removed
    the other's file."""
    d, b = os.path.split(base)
    stem = b
    for e in (".mrcs", ".npy", ".i8z"):
        if b.endswith(e):
            stem = b[:-len(e)]
            break
    v = None if first else _VERSION.search(stem)     # (a later write's name: the same micrograph's files)
    if v:
        stem = stem[:v.start()]
    out = []
    try:
        names = os.listdir(d)
    except OSError:
        return out
    for n in names:                                # (a listing a micrograph: ~4 ms for 10,000 stacks in one folder)
        if not n.startswith(stem):
            continue
        for e in (".mrcs", ".npy", ".i8z"):
            if not n.endswith(e):
                continue
            rest = n[len(stem):-len(e)]
            if rest == "":
                out.append((1, os.path.join(d, n)))
            else:
                m = _VERSION.fullmatch(rest)
                if m and not (taken is not None and taken(stem + rest)):
                    out.append((int(m.group(1)), os.path.join(d, n)))
    return sorted(out)


def next_stack_path(base: str, taken=None) -> tuple[str, list[str]]:
    """(the path a micrograph's stack is written to now, the older files of it): base (its first-write name) for a
    first write, else <stem>.w<k+1><ext> after the highest write k on disk. taken: stack_versions'. The new name is
    never one another micrograph's stem takes."""
    old = stack_versions(base, first=True, taken=taken)
    if not old:
        return base, []
    ext = next(e for e in (".mrcs", ".npy", ".i8z") if base.endswith(e))
    own = _VERSION.search(base[:-len(ext)])      # (a stem ending in .w<j>: project.stack_write reads j off its first
    k = max(max(v for v, _ in old), int(own.group(1)) if own else 1) + 1     # write's name - the next is past it)
    while taken is not None and taken(os.path.basename(base[:-len(ext)]) + f".w{k}"):
        k += 1
    return base[:-len(ext)] + f".w{k}" + ext, [p for _, p in old]


def state(project) -> dict:
    """The setting for Project > Compute & storage, the api and MCP."""
    return dict(particle_format=project_format(project), formats=list(FORMATS), planned=list(PLANNED), labels=LABELS,
                options=[dict(name=f, **DESCRIBE[f], recommended=f == RECOMMENDED) for f in FORMATS],
                recommended=RECOMMENDED,
                help=("The format of the particle stacks that jobs write (Extract, Polish, CtfRefine corrected "
                      "stacks, Subtract, SubParticles, ImportParticles copies, ParticleSets written stacks). It "
                      "applies to jobs made from now on; existing stacks are not converted. The compact formats give "
                      "the same maps as 16-bit MRC; they load as fast from a local SSD and faster from network or "
                      "hard disks. A job's own Particle stacks on disk setting (Extract and the other jobs above) can "
                      "choose another format, or 32-bit MRC instead of 16-bit."))
    # (maps from the compact formats were unchanged within run-to-run noise on beta-galactosidase, HCN1, CB1 and a
    # negative-stain set)


RECOMMENDED = "int8-zstd"     # the card's suggestion = the new-project default (a missing key stays DEFAULT): 2.6x smaller, loads about as fast as
                              # float16 from a local SSD and fastest from network / hard disks (guide-shared.md)
DESCRIBE = {      # the Compute & storage card's lines per format (sizes: 16-bit MRC = 1x; guide-shared.md has the data;
    # titles = the job forms' Particle stacks on disk, uimeta.STACK_TITLES)
    "mrcs": dict(title="MRC, 16-bit (.mrcs)", size="1x",
                 reads="RELION, cryoSPARC and any other program",
                 note="The format of projects made before int8-zstd became the default. No export step before other programs."),
    "int8": dict(title="Compact, int8 (.npy)", size="2x smaller",
                 reads="Celeris and numpy; MRC for other programs through Export particles",
                 note="Fastest loads from a local SSD (about 1.5x faster than 16-bit MRC)."),
    "int8-zstd": dict(title="Compact, int8 + zstd (.i8z)", size="about 2.6x smaller (2.25x on negative stain)",
                      reads="Celeris and numpy with a zstd library; MRC for other programs through Export particles",
                      note="Smallest. Loads about as fast as 16-bit MRC from a local SSD and fastest from network or "
                           "hard disks."),
}

