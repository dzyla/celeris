# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Optional batched inflate for verified counting TIFFs with one strip per row.

nvCOMP requires valid raw DEFLATE streams. Only accept an exact SHA-256
match to files previously checked by verify(), and parse the same bytes
that were hashed. The allowlist must come from a trusted local operator.
"""
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
from functools import lru_cache
import hashlib
from pathlib import Path
import zlib

import numpy as np
import tifffile
import torch

from . import gpu


def _layout(data: bytes | bytearray) -> tuple:
    from .movieio import _ordinary_strips, _plain_rows, MemFile
    with MemFile(data) as fh, tifffile.TiffFile(fh) as tf:
        pages = list(tf.pages)
        shape = tuple(tf.series[0].shape)
        if (len(shape) != 3 or len(pages) != shape[0] or not pages or shape[2] % 2
                or not _ordinary_strips(tf, pages, shape, tf.series[0].dtype) or not _plain_rows(tf, pages)):
            raise ValueError("expected little-endian unsigned 16-bit images with one deflated strip per row")
        offsets = np.asarray([p.dataoffsets for p in pages], np.int64).ravel()
        sizes = np.asarray([p.databytecounts for p in pages], np.int64).ravel()
    if (len(offsets) != shape[0] * shape[1] or sizes.shape != offsets.shape
            or np.any(offsets < 0) or np.any(offsets > len(data))
            or np.any(sizes <= 6) or np.any(sizes > len(data) - offsets)):
        raise ValueError("inconsistent TIFF strips")
    return shape, offsets, sizes


def verify(path: str | Path) -> str:
    """Validate each independent zlib stream before authorizing GPU replay."""
    data = Path(path).read_bytes()
    shape, offsets, sizes = _layout(data)
    width = 2 * shape[2]
    for pos, size in zip(offsets, sizes):
        decoder = zlib.decompressobj()
        pixels = decoder.decompress(data[pos:pos + size], width + 1)
        if not decoder.eof or decoder.unused_data or len(pixels) != width:
            raise ValueError(f"invalid TIFF row at byte {pos}")
    return hashlib.sha256(data).hexdigest()


class _Options(c.Structure):
    _fields_ = [("backend", c.c_int), ("sort", c.c_int), ("reserved", c.c_char * 56)]


@lru_cache(maxsize=1)
def _library() -> tuple:
    from importlib.metadata import distribution
    dist = distribution("nvidia-libnvcomp-cu12")
    if dist.version != "6.1.0.15":
        raise RuntimeError("unsupported nvCOMP ABI")
    lib = c.CDLL(str(dist.locate_file("nvidia/libnvcomp/lib64/libnvcomp.so.6")))
    ptr, size = c.c_void_p, c.c_size_t
    temp = lib.nvcompBatchedDeflateDecompressGetTempSize
    temp.argtypes = [size, size, _Options, c.POINTER(size), size, ptr]
    decode = lib.nvcompBatchedDeflateDecompressAsync
    decode.argtypes = [ptr, ptr, ptr, ptr, size, ptr, size, ptr, _Options, ptr, ptr]
    return temp, decode


def _inflate(
    data: bytes | bytearray, shape: tuple[int, ...], offsets: torch.Tensor, sizes: torch.Tensor,
    dev: torch.device | str,
) -> torch.Tensor:
    from . import splat
    temp, decode = _library()
    opts = _Options(2, 0)  # nvCOMP's compute backend across SM80, SM90 and SM100
    stream = gpu.driver_stream_address(dev)
    n, width = len(offsets), 2 * shape[2]
    size = c.c_size_t()
    if temp(n, width, opts, c.byref(size), n * width, stream):
        raise RuntimeError("nvCOMP workspace query failed")
    # Remove each 2-byte zlib header and 4-byte checksum. Repack the
    # variable-length payloads on device to meet nvCOMP alignment.
    stride = (int(sizes.max()) + 15) // 16 * 16
    if stride > 16384 or stride * n > 1 << 30 or n * width > 1 << 30 or size.value > 256 << 20:
        raise ValueError("movie exceeds the batched decoder workspace limit")
    lens = torch.from_numpy(sizes - 6).to(dev)
    src = splat.pack_strips(torch.frombuffer(data, dtype=torch.uint8).to(dev),
                            torch.from_numpy(offsets + 2).to(dev), lens, stride)
    dest = torch.empty(shape, dtype=torch.uint16, device=dev)
    work = torch.empty(size.value, dtype=torch.uint8, device=dev)
    caps = torch.full_like(lens, width)
    actual = torch.empty_like(caps)
    status = torch.empty(n, device=dev, dtype=torch.int32)
    rows = torch.arange(n, device=dev)
    ip = src.data_ptr() + rows * stride
    op = dest.data_ptr() + rows * width
    err = decode(ip.data_ptr(), lens.data_ptr(), caps.data_ptr(), actual.data_ptr(), n, work.data_ptr(),
                 size.value, op.data_ptr(), opts, status.data_ptr(), stream)
    if err or bool(((status != 0) | (actual != width)).any()):
        raise RuntimeError("nvCOMP failed to decode a complete frame")
    # As in movieio.tiff_into, compact only after proving all high bytes zero.
    raw = dest.view(torch.uint8)
    if not bool(raw[..., 1::2].any()):
        return raw[..., ::2].contiguous()
    return dest


def _prepare(path: str | Path, hashes: set[str]) -> tuple:
    path = Path(path)
    size = path.stat().st_size
    if size > 256 << 20:
        raise ValueError("TIFF exceeds input limit")
    with path.open("rb") as f:
        data = bytearray(size)
        if f.readinto(data) != len(data) or f.read(1):
            raise ValueError("file size changed during read")
    if hashlib.sha256(data).hexdigest() not in hashes:
        raise ValueError("TIFF was not verified")
    return data, *_layout(data)


def _decode(prepared: tuple, dev: torch.device | str) -> torch.Tensor:
    from . import splat
    with gpu.use(dev):
        if not splat.enabled(torch.empty(1, device=dev)):
            raise RuntimeError("Triton is unavailable")
        return _inflate(*prepared, dev)


class Reader:
    """Prepare one verified input ahead, then decode on the consumer stream."""

    def __init__(
        self, paths: Callable, ids: list, manifest: str | Path, dev: torch.device | str, fallback: Callable,
        log: Callable,
    ) -> None:
        self.paths, self.dev, self.fallback, self.log = paths, dev, fallback, log
        self.hashes = set(Path(manifest).read_text().split())
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.following = dict(zip(ids, ids[1:]))
        self.pending = {}
        if len(ids):
            self._submit(ids[0])

    def _submit(self, movie: int) -> None:
        self.pending[movie] = self.pool.submit(_prepare, self.paths(movie), self.hashes)

    def get(self, movie: int) -> tuple:
        try:
            if movie not in self.pending:
                self._submit(movie)
            ready = self.pending.pop(movie)
            if movie in self.following:
                self._submit(self.following[movie])
            return None, _decode(ready.result(), self.dev)
        except Exception as exc:
            self.log(f"[polish] movie {movie} using host decoder ({exc})")
            return None, self.fallback(movie)

    def close(self) -> None:
        self.pool.shutdown(cancel_futures=True)
        self.pending.clear()
