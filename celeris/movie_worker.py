# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Spawn entry points for movie decoding. Ordinary TIFF and MRC workers need no compute runtime."""
from __future__ import annotations

import os
import sys
import threading
from contextlib import suppress

import numpy as np

from . import movieio, pathmap


_WORKER_SHM: list = []      # Windows: (block, offset of its ack byte) a worker keeps open until the parent opened it
_WIN_HANDLES = sys.platform == "win32"      # a named mapping lives only while some process has a handle open (Windows)


def _drop_acked() -> None:
    """On Windows the parent acknowledges a mapping after opening its own handle."""
    keep = []
    for shm, at in _WORKER_SHM:
        with suppress(TypeError, ValueError, IndexError):  # Already closed.
            if not shm.buf[at]:
                keep.append((shm, at))
                continue
        with suppress(Exception):  # The handle closes at process exit.
            shm.close()
    _WORKER_SHM[:] = keep


# modules whose exceptions mean "this file could not be decoded" (a damaged or cut movie), not a bug in the reading code
_DECODER_MODULES = ("imagecodecs", "tifffile", "zlib", "lzma", "bz2", "gzip", "zstandard", "mrcfile", "lzw")


def _unreadable(e: BaseException) -> OSError | None:
    """Only convert decoder errors and exceptions the pool cannot send back.

    The parent already skips OSError, ValueError and EOFError. Preserve
    programming errors, interrupts and out-of-memory failures.
    """
    import pickle
    if not isinstance(e, Exception) or isinstance(e, MemoryError):
        return None
    try:
        pickle.loads(pickle.dumps(e))
    except Exception:                                # noqa: BLE001 - it cannot reach the parent as it is
        return OSError(f"cannot decode it ({type(e).__name__}: {e})")
    mod = (type(e).__module__ or "").split(".")[0].lstrip("_")
    if mod in _DECODER_MODULES and not isinstance(e, (OSError, ValueError, EOFError)):
        return OSError(f"cannot decode it ({type(e).__name__}: {e})")
    import struct
    if isinstance(e, (LookupError, struct.error)) and e.__traceback__:
        # A truncated TIFF can raise IndexError in the decoder. The same
        # error in the caller must still stop the job.
        tb = e.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        where = tb.tb_frame.f_globals.get("__name__") or ""
        if where.split(".")[0].lstrip("_") in _DECODER_MODULES:
            return OSError(f"cannot decode it ({type(e).__name__} in {where}: {e})")
    return None


def _decode_shm(
    path: str, eer_grouping: int = 40, eer_upsampling: int = 1, raw: tuple[str, int] | None = None,
    movie_read: str | None = None, retain_bytes: int = 0,
) -> tuple:
    """Decode into shared memory and return its name, shape and dtype.

    Sequential readers supply a shared (name, size) pair. A parallel
    worker opens the path itself. TIFF and MRC workers need no compute runtime.
    """
    from multiprocessing import shared_memory
    if raw is None:                                  # (a project made on WSL opened on Windows, or the reverse)
        path = pathmap.located(path, "movie")
    extra = 1 if _WIN_HANDLES else 0                 # (Windows: one byte after the frames, the parent's ack)
    if _WIN_HANDLES:
        _drop_acked()
    shm = out = None

    def alloc(shape: tuple[int, ...], dt: np.dtype | type) -> np.ndarray:
        nonlocal shm, out
        if shm is not None:                      # (a compact decode met a count above 255: movieio.tiff_into)
            out = None
            movieio._release(shm)
        shm = movieio.new_shared(int(np.prod(shape)) * dt.itemsize + extra, owner=os.getppid())
        out = np.ndarray(shape, dt, buffer=shm.buf)
        return out
    try:
        if raw is not None:
            blk = shared_memory.SharedMemory(name=raw[0])
            try:
                with blk.buf[:int(raw[1])] as view:
                    frames = movieio.decode(path, view, eer_grouping, eer_upsampling, alloc=alloc)
            finally:
                with suppress(BufferError):
                    blk.close()  # The parent owns the input and unlinks it.
        elif path.lower().endswith((".tif", ".tiff", ".mrc", ".mrcs")):
            try:
                if path.lower().endswith((".mrc", ".mrcs")):
                    frames = movieio.read_mrc_movie(path, alloc)
                else:
                    import tifffile
                    with tifffile.TiffFile(path) as tf:
                        frames = movieio.tiff_into(tf, alloc, movieio.tiff_workers(tf))
            finally:
                movieio.drop_cache(path, retain_bytes)
        else:
            from . import preprocess as pp
            frames = pp.read_movie(path, eer_grouping, eer_upsampling, movie_read="parallel")
        if out is None:  # EER and library fallbacks return their own arrays.
            alloc(frames.shape, frames.dtype)
            out[...] = frames
        del frames
    except BaseException as e:                   # e.g. a truncated movie: its block goes too (it stayed in /dev/shm
        out = None                               # until the job's process ended, a movie's size each)
        if shm is not None:
            movieio._release(shm)
        unreadable = _unreadable(e)
        if unreadable is not None:
            raise unreadable from None
        raise
    res = (shm.name, out.shape, out.dtype.str)
    nbytes = out.nbytes
    del out
    if _WIN_HANDLES:
        # Another decode can finish before the parent opens this mapping.
        # Keep each handle until the parent sets its own acknowledgment byte.
        shm.buf[nbytes] = 0
        _WORKER_SHM.append((shm, nbytes))
        _drop_acked()
    else:
        shm.close()
    return res


def _noop() -> None:
    return None


def _init_decoder(row_workers: int) -> None:
    """Set the row budget and exit with the parent, even if the job is killed."""
    movieio.ROW_WORKERS = row_workers
    if not sys.platform.startswith("linux"):
        import multiprocessing as mp
        from multiprocessing.connection import wait
        parent = mp.parent_process()
        if parent is not None:
            def watch() -> None:
                wait([parent.sentinel])              # (a process handle on Windows, a pipe's end on macOS)
                os._exit(1)
            threading.Thread(target=watch, name="parent-watch", daemon=True).start()
        return
    try:
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGKILL))     # PR_SET_PDEATHSIG
        if os.getppid() == 1:                        # (the parent already gone)
            os._exit(1)
    except (OSError, AttributeError):
        pass
