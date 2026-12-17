# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Packed particle spectra (Classifier2D's store for the 3D jobs).

The loader's half spectra (N, b, b//2+1) are kept as the frequencies inside the disc |k| <= b/2 only (shells round(|k|)
<= b/2: the corners of the half plane carry nothing the 3D jobs insert or score), ordered by |k|, so the frequencies to
any radius are a prefix of every particle's row. Values are float16 (x the loader's store_scale) or int8 with one
float32 scale per particle and shell (the shell's largest |re| / |im| / 127: no clipping).

Two tiers: the prefix to k_mem (shells; the whole disc by default) in memory - the master GPU, every GPU of the job
(shards of contiguous rows; each GPU's share of abinitio.on_devices) or pinned host RAM - and the rest of the disc, if
any, in a disk-backed file (read through the page cache; under a memory limit dropped from it after each read) that
only fetches asking for frequencies beyond k_mem read: the 3D iterations ask for their band, the last reconstruction
for everything.

Quantisation noise: a uniform error of variance s^2 / 12 per component, s = max / 127. A shell of m pixels of complex
Gaussian data of variance sigma^2 per component has max ~ sqrt(2 ln 2m) sigma (3.9 sigma at m = 1000), so the error
is ~8e-5 of the data's own variance; particle images are noise-dominated (SNR << 1 per pixel), so it adds ~1e-4 to the
noise (tests/test_specstore.py measures it).
"""
from __future__ import annotations

from collections.abc import Sequence
import errno
import math
import mmap
import os
import tempfile
import threading

import numpy as np
import torch

from . import gpu


def disc_order(b: int):
    """Packed frequencies of a b-px half spectrum: (flat index into (b, b//2+1), |k|, shell round(|k|)), sorted by |k|
    (then by flat index), shells <= b // 2."""
    ky = torch.arange(b, dtype=torch.float64)
    ky = torch.where(ky < (b + 1) // 2, ky, ky - b)          # fftfreq: rows below (b + 1) // 2 are >= 0 (odd b too)
    kx = torch.arange(b // 2 + 1, dtype=torch.float64)
    r = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2).reshape(-1)
    sh = torch.round(r).long()
    keep = torch.nonzero(sh <= b // 2).squeeze(1)
    o = torch.argsort(r[keep], stable=True)        # by radius; ties keep their (ascending) position
    pos = keep[o]
    return pos, r[pos].float(), sh[pos]


def packed_bytes(b: int, bits: int, k: float | None = None) -> float:
    """Bytes per particle of a store of box b (bits 8 / 16), its prefix to radius k (None: the whole disc)."""
    pos, r, _ = disc_order(b)
    f = len(pos) if k is None else int(torch.searchsorted(r, torch.tensor([float(k)]), right=True)[0])
    return f * 2 * (1 if bits == 8 else 2) + ((b // 2 + 1) * 4 if bits == 8 else 0)


F16_MAX = 65504.0      # the largest finite float16: the 16-bit store's (and so the 8-bit store's) row limit


PIN_CHUNK = (1 << 30) - (1 << 20)   # bytes of one pinned host piece of the memory tier (rounded up to 1 GiB)
BAND_SHELLS = 8                     # disk tier: shells per band (each band's rows contiguous: a read of the band to k
                                    # reads the bands below k only, each run of rows in one pread)


def spill_file(folder: str, prefix: str, suffix: str) -> tuple[int, str]:
    """(descriptor, path) of a new temporary file for spectra, opened for reading and writing. Its space is freed with its
    last descriptor or mapping, also when the process is killed: on POSIX the caller unlinks it once it is open and
    mapped (spill_unlink); Windows deletes no open file, so it is opened there as delete-on-close (O_TEMPORARY) and
    mapped through its descriptor (spill_map; a second open by name would be refused)."""
    if os.name != "nt":
        return tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=folder)
    import uuid
    path = os.path.join(os.path.abspath(folder), f"{prefix}{uuid.uuid4().hex[:12]}{suffix}")
    return os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_BINARY | os.O_TEMPORARY | os.O_NOINHERIT), path


def spill_map(path: str, fd: int, **kw) -> np.memmap:
    """np.memmap (mode "r+") of a spill_file."""
    if os.name != "nt":
        return np.memmap(path, mode="r+", **kw)
    with os.fdopen(os.dup(fd), "r+b") as f:                 # (the mapping keeps a handle of its own)
        return np.memmap(f, mode="r+", **kw)


def spill_unlink(path: str):
    """A spill_file's name removed while it is in use (Windows: nothing to do, it goes with its last handle)."""
    if os.name != "nt":
        os.unlink(path)


def spill_discard(path: str, fd: int):
    """A spill_file that is not used after all: closed and gone."""
    os.close(fd)
    spill_unlink(path)


def reserve_spill(
    folders: Sequence[str], nb: int, prefix: str, suffix: str,
    *, mapped: bool = False,
) -> tuple[int, str]:
    """Reserve the whole file before mapping it. Only positional I/O may use a network folder."""
    from .engine import spill_room
    from .fsinfo import on_network
    tried = []
    for folder in folders:
        if mapped and on_network(folder):
            tried.append(f"{folder} (a network file system: this whole-array store is memory-mapped)")
            continue
        if not spill_room(folder, nb):
            tried.append(f"{folder} (less than {nb / 1e9:.0f} GB free beyond its reserve)")
            continue
        fd = None
        try:
            fd, path = spill_file(folder, prefix, suffix)
            if hasattr(os, "posix_fallocate"):
                os.posix_fallocate(fd, 0, nb)
            else:  # macOS can size the file but cannot reserve its blocks this way.
                os.ftruncate(fd, nb)
            return fd, path
        except OSError as e:
            if fd is not None:
                spill_discard(path, fd)
            tried.append(f"{folder} ({e.strerror or e})")
    raise RuntimeError(f"no room for {nb / 1e9:.0f} GB of disk-backed spectra: tried "
                       + (", ".join(tried) or "no folder on a disk") + "; set a scratch folder (Project > "
                       "Compute & storage) or Params.spill_dir (CLI: --param spill_dir=DIR) to a larger "
                       "local disk, or a coarser max_res_a (smaller working box)")


_POS_LOCK = threading.Lock()


def _preadv(fd: int, bufs: list, off: int) -> int:
    """os.preadv; without it (Windows) a seek and a read into the first buffer, one thread at a time."""
    if hasattr(os, "preadv"):
        return os.preadv(fd, bufs, off)
    with _POS_LOCK:
        os.lseek(fd, off, os.SEEK_SET)
        b = os.read(fd, min(len(bufs[0]), 1 << 30))
    bufs[0][:len(b)] = b
    return len(b)


def _pwritev(fd: int, bufs: list, off: int) -> int:
    """os.pwritev; without it (Windows) a seek and a write of the first buffer, one thread at a time."""
    if hasattr(os, "pwritev"):
        return os.pwritev(fd, bufs, off)
    with _POS_LOCK:
        os.lseek(fd, off, os.SEEK_SET)
        return os.write(fd, bufs[0][:1 << 30])


class _BandFile:
    """The disk tier: frequencies F_mem .. F of every particle in an unlinked file, band-major - band j (frequencies
    e[j] .. e[j + 1]) holds all N rows of its frequencies contiguously - so a read to radius k touches only the bands
    below k, and a run of rows is one positional read per band (os.preadv: through the page cache, not mapped into the
    process). Rows that are not a run are gathered through a mapping of the band - on a network file system nothing is
    mapped (a mapped page of the unlinked file that has to come back over the network can be a SIGBUS): the rows are
    written and read by position, scattered ones in spans of GAP_ROWS (sync() at the end of a load and after add()
    raises a write error the server reported late). As one
    (N, F - F_mem, 2) array read through a mapping, every row's whole tail paged in for a prefix of it (a refinement
    of 1.18M particles with most of its store on disk read at ~580 MB/s, 20 - 40 min per iteration). A temporary file
    of the job's own (never kept, never read by another): no stored format changes.

    drop (under a memory limit: _drop_pages): nothing mapped either, every range written is dropped from the page cache
    after an fdatasync (POSIX_FADV_DONTNEED) and reads bypass it (O_DIRECT, aligned blocks; where a file system has
    none, buffered reads dropped after each) - the file's page cache counts against the cgroup's limit, and mapped pages
    of it stay resident while the kernel swaps the job's own memory instead (Refine3D, 153k particles box 320 under
    MemoryMax=15G: memory.current at the limit in iteration 1 and from iteration 7 to the end, 4-6 GB of the disk tier
    cached and mapped, 1.4 GB of anonymous memory swapped out). Buffered reads of the uncached file ran at 0.55-0.77
    GB/s on a local NVMe disk, O_DIRECT ones at 2.15 GB/s (the cached mapping: 2.5)."""

    def __init__(self, path: str, fd: int, N: int, edges: list[int], f0: int, dtype, drop: bool = False):
        import weakref
        weakref.finalize(self, _close_fd, fd)            # (the unlinked file's space goes with its last reference; first:
        #                                                   fd is this object's also when a mapping below fails)
        self.path, self.fd, self.N, self.edges, self.f0, self.dtype = path, fd, N, edges, f0, np.dtype(dtype)
        self.drop = bool(drop) and hasattr(os, "posix_fadvise")
        self.es = 2 * self.dtype.itemsize                       # bytes per frequency (re, im)
        self.off, o = [], 0
        for a, z in zip(edges[:-1], edges[1:]):
            self.off.append(o)
            o += N * (z - a) * self.es
        self.nbytes = o
        # on a network file system (and with drop) no mapping at all - positional reads and writes only (a mapped page
        # of the unlinked file that must come back over the network: SIGBUS)
        from .fsinfo import on_network
        self.mapped = not self.drop and not on_network(os.path.dirname(path))
        self.maps = [spill_map(path, fd, dtype=self.dtype, offset=off, shape=(N, z - a, 2))
                     if z > a and self.mapped else None
                     for off, a, z in zip(self.off, edges[:-1], edges[1:])]
        self.dfd = _open_direct(path) if self.drop and not on_network(os.path.dirname(path)) else None
        if self.dfd is not None:
            weakref.finalize(self, _close_fd, self.dfd)

    def write(self, rows: np.ndarray, q: np.ndarray):
        """q (n, F - F_mem, 2): the rows' disk frequencies."""
        runs = None if self.mapped else _runs(rows)       # (not mapped: each run of consecutive rows one write)
        done_ranges = []
        for j, (a, z) in enumerate(zip(self.edges[:-1], self.edges[1:])):
            if self.maps[j] is not None:
                self.maps[j][rows] = q[:, a - self.f0:z - self.f0]
            elif z > a:
                w = z - a
                part = np.ascontiguousarray(q[:, a - self.f0:z - self.f0], dtype=self.dtype)
                for i0, i1 in runs:
                    mv = memoryview(part[i0:i1].reshape(-1).view(np.uint8))
                    start, done = self.off[j] + int(rows[i0]) * w * self.es, 0
                    while done < len(mv):
                        k = _pwritev(self.fd, [mv[done:]], start + done)
                        if k <= 0:
                            raise OSError(f"short write to the disk tier ({done} of {len(mv)} bytes)")
                        done += k
                    done_ranges.append((start, len(mv)))
        if self.drop and done_ranges:                     # written pages are dirty: on the disk first, then dropped
            try:
                os.fdatasync(self.fd)
            except OSError as e:                          # (reported once per descriptor: a later sync() passes, so
                raise self._write_failed(e) from e        # it is raised by name here)
            for start, n in done_ranges:
                _dontneed(self.fd, start, n)

    def _pread(self, j: int, r0: int, r1: int) -> np.ndarray:
        """(r1 - r0, w, 2) rows r0 .. r1 of band j by positional reads."""
        w = self.edges[j + 1] - self.edges[j]
        if self.maps[j] is not None and not hasattr(os, "preadv"):      # (Windows: no positional reads)
            return np.array(self.maps[j][r0:r1])
        start = self.off[j] + r0 * w * self.es
        dfd = self.dfd                                    # (once: another gather thread may give it up meanwhile)
        if dfd is not None:
            n = (r1 - r0) * w * self.es
            a0 = start - start % DIRECT_ALIGN
            a1 = -(-(start + n) // DIRECT_ALIGN) * DIRECT_ALIGN
            raw = _aligned(a1 - a0)
            try:
                # The last aligned block may extend beyond EOF. Only the requested bytes are required.
                _preadv_full(dfd, [memoryview(raw)], a0, required=start - a0 + n)
                return raw[start - a0:start - a0 + n].view(self.dtype).reshape(r1 - r0, w, 2)
            except OSError as e:                          # a file system that opens O_DIRECT but refuses its reads
                if e.errno != errno.EINVAL:               # (alignment): buffered reads from here on
                    raise
                self.dfd = None
        buf = np.empty((r1 - r0, w, 2), self.dtype)
        _preadv_full(self.fd, [memoryview(buf.reshape(-1).view(np.uint8))], start)
        if self.drop:
            _dontneed(self.fd, start, buf.nbytes)
        return buf

    def read(self, run, idx: np.ndarray | None, nd: int, out=None) -> np.ndarray:
        """(n, nd, 2): frequencies F_mem .. F_mem + nd of the rows run (first, last + 1) or idx."""
        n = run[1] - run[0] if run is not None else len(idx)
        if out is None:
            out = np.empty((n, nd, 2), self.dtype)
        top = self.f0 + nd
        spans = None
        if run is None and not self.mapped:               # (not mapped: idx's distinct rows read in spans, once
            u, inv = np.unique(np.asarray(idx, np.int64), return_inverse=True)   # worked out for every band)
            wmax = max(z - a for a, z in zip(self.edges[:-1], self.edges[1:]))
            spans = _spans(u, GAP_ROWS, max(1, SPAN_BYTES // max(1, wmax * self.es)))
        for j, (a, z) in enumerate(zip(self.edges[:-1], self.edges[1:])):
            if a >= top:
                break
            w = z - a
            if run is not None:
                buf = self._pread(j, run[0], run[1])
            elif spans is None:
                buf = self.maps[j][idx, :top - a]
            else:
                ubuf = np.empty((len(u), w, 2), self.dtype)
                for r0, r1, k0, k1 in spans:
                    ubuf[k0:k1] = self._pread(j, r0, r1)[u[k0:k1] - r0]
                buf = ubuf[inv, :top - a]
            out[:, a - self.f0:min(z, top) - self.f0] = buf[:, :min(z, top) - a]
        return out

    def sync(self):
        """Every write on its disk (os.fsync): a write error a network file system reported late (a full or lost
        server) is raised here, by name, not left to a later read of wrong values."""
        try:
            os.fsync(self.fd)
        except OSError as e:
            raise self._write_failed(e) from e

    def _write_failed(self, e: OSError) -> "SpillWriteError":
        return SpillWriteError(f"the disk-backed spectra in {os.path.dirname(self.path)} could not be written "
                               f"({e.strerror or e}): set a scratch folder on a local disk (Project > Compute & "
                               "storage)")


class SpillWriteError(RuntimeError):
    """The disk tier's writes failed on their disk (fsync): its values cannot be trusted."""


class SquareFile:
    """The square store (engine._load, store_bits 0: complex64 or fp16 pairs) on disk under a memory limit, in place of
    its np.memmap: the file of a one-band _BandFile with drop - nothing mapped, every write fdatasync'ed and dropped
    from the page cache (_BandFile.write), reads by position into the result and dropped after (_gather). The mapped
    array's page cache counted against the limit and its mapped pages stayed resident while the job's own memory was
    swapped out (Class2D, 39k particles, 4.1 GB store, MemoryMax=6G: memory.current at the limit, 4.06 GB of the
    file mapped, swap). Indexed like the tensor it stands for, on the host: [rows] / [a:b] give a CPU tensor,
    [rows] = values writes them (the loader, subtract.py's in-place subtraction); crop(rows, h) reads only the rows
    of ky an even crop keeps (engine._fetch: the 2D passes work far below the stored box). Reads go as byte ranges
    (ranges at most SQUARE_GAP_BYTES apart joined), SQUARE_READ_THREADS at a time, and prefetch(rows, h) starts one
    ahead (engine._run_pass: a pass's next batch is read while the GPU works on this one) - with nothing cached every
    pass reads the disk. A write clears what was read ahead. A write error is kept: every later read raises it."""
    device = torch.device("cpu")
    write_error = None
    AHEAD = 2               # reads ahead kept at most (a pass's next batch, one per GPU worker): host memory bound

    def __init__(self, path: str, fd: int, shape):
        self.shape = torch.Size(shape)
        self.ndim = len(self.shape)
        self.dtype = torch.complex64 if self.ndim == 3 else torch.float16
        self.F = self.shape[1] * self.shape[2]
        self.file = _BandFile(path, fd, self.shape[0], [0, self.F], 0,
                              np.float32 if self.ndim == 3 else np.float16, drop=True)
        if hasattr(os, "posix_fadvise"):               # (reads go by position: no read-ahead into the page cache)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
            except OSError:
                pass
        from collections import OrderedDict
        self._ahead, self._ahead_lock, self._gen = OrderedDict(), threading.Lock(), 0

    def __len__(self):
        return self.shape[0]

    def is_pinned(self) -> bool:
        return False

    def _rows(self, key):
        """(run (first, last + 1) or None, rows as an int64 array) of an index: a slice of step 1, an int, a tensor /
        array / list of row numbers or a boolean mask."""
        N = self.shape[0]
        if isinstance(key, slice):
            a, z, s = key.indices(N)
            if s != 1:
                raise IndexError("SquareFile: slices of step 1 only")
            return (a, max(a, z)), None
        if isinstance(key, (int, np.integer)):
            i = int(key) + (N if int(key) < 0 else 0)
            if not 0 <= i < N:
                raise IndexError(f"row {key} out of range for {N} rows")
            return (i, i + 1), None
        r = torch.as_tensor(key).cpu()
        if r.dtype == torch.bool:
            r = torch.nonzero(r).squeeze(1)
        r = r.long().reshape(-1)
        r = torch.where(r < 0, r + N, r)
        if len(r) and (int(r.min()) < 0 or int(r.max()) >= N):
            raise IndexError(f"rows out of range for {N} rows")
        return PackedSpectra._run(r), r.numpy()

    def _gather(self, key, h: int = 0) -> np.ndarray:
        """The rows of key in the stored precision: every ky (h 0), or ky 0 .. h - 1 and b - h .. b - 1 (an even
        crop's rows, all kx; two ranges per row unless the ky between are at most SQUARE_GAP_BYTES). Positional reads
        straight into the result (os.preadv: the kernel copies, the GIL is free meanwhile; ranges at most
        SQUARE_GAP_BYTES apart joined, the bytes between into a scratch buffer), no read-ahead (POSIX_FADV_RANDOM),
        each thread's ranges and then the whole span dropped from the page cache - O_DIRECT reads needed an aligned
        bounce buffer and a Python copy per range: crops of 25,000 rows of a box-226 store in batches of 1,000 took
        1.61 s against 0.70 s, a Python thread beside them ran at 44 % against 67 % of its speed alone."""
        if self.write_error is not None:
            raise self.write_error
        run, rows = self._rows(key)
        if run is not None:
            u, inv = np.arange(run[0], run[1], dtype=np.int64), None
        else:
            u, inv = np.unique(rows, return_inverse=True)
            if len(u) == len(rows) and bool((u == rows).all()):
                inv = None
        b, bh = self.shape[1], self.shape[2]
        es = self.file.es
        RB = self.F * es
        crop = 0 < h and 2 * h < b and (b - 2 * h) * bh * es > SQUARE_GAP_BYTES
        segs = ((0, h * bh * es), (RB - h * bh * es, RB)) if crop else ((0, RB),)
        out = np.empty((len(u), 2 * h if crop else b, bh, 2), self.file.dtype)
        if len(u):
            OB = out[0].nbytes
            mv = memoryview(out.reshape(-1).view(np.uint8))
            # every row's ranges in file order (file offset, length, offset in out), joined into reads of at most
            # SPAN_BYTES and _IOV_MAX buffers
            ns = len(segs)
            st = (u[:, None] * RB + np.array([a for a, _ in segs])[None]).reshape(-1).tolist()
            ln = [z_ - a_ for a_, z_ in segs] * len(u)
            do = (np.arange(len(u))[:, None] * OB + np.cumsum([0] + ln[:ns - 1])[None]).reshape(-1).tolist()
            reads, i0 = [], 0
            for i in range(1, len(st) + 1):
                if i == len(st) or st[i] - (st[i - 1] + ln[i - 1]) > SQUARE_GAP_BYTES or \
                        st[i] + ln[i] - st[i0] > SPAN_BYTES or i - i0 >= _IOV_MAX // 2:
                    reads.append((i0, i))
                    i0 = i
            fd = self.file.fd

            def part(rs):
                scratch = None
                for j0, j1 in rs:
                    bufs = []
                    for j in range(j0, j1):
                        gap = st[j] - st[j - 1] - ln[j - 1] if j > j0 else 0
                        if gap:
                            if scratch is None:
                                scratch = memoryview(np.empty(SQUARE_GAP_BYTES, np.uint8))
                            bufs.append(scratch[:gap])
                        bufs.append(mv[do[j]:do[j] + ln[j]])
                    _preadv_full(fd, bufs, st[j0])
                _dontneed(fd, st[rs[0][0]], st[rs[-1][1] - 1] + ln[rs[-1][1] - 1] - st[rs[0][0]])
            k = min(len(reads), 2 * SQUARE_READ_THREADS)
            if k > 1:
                cuts = [round(len(reads) * i / k) for i in range(k + 1)]
                list(_read_pool().map(part, [reads[c0:c1] for c0, c1 in zip(cuts[:-1], cuts[1:])]))
                _dontneed(fd, st[0], st[-1] + ln[-1] - st[0])     # (a page another thread was reading was kept)
            else:
                part(reads)
        if inv is not None:
            out = out[inv]
        if h and not crop and 2 * h < b:
            out = np.concatenate([out[:, :h], out[:, b - h:]], 1)
        return out.view(np.complex64)[..., 0] if self.ndim == 3 else out

    def _ahead_key(self, key, h: int):
        run, rows = self._rows(key)
        return (h,) + (run if run is not None else (rows.tobytes(),))

    def prefetch(self, key, h: int = 0):
        """Start reading what crop(key, h) (h 0: self[key]) reads; that call then takes it. At most AHEAD kept (the
        oldest dropped)."""
        if self.write_error is not None:
            return
        k = self._ahead_key(key, h)
        with self._ahead_lock:
            if k in self._ahead:
                return
            while len(self._ahead) >= self.AHEAD:
                self._ahead.popitem(last=False)[1][1].cancel()   # (not started: not read at all)
            self._ahead[k] = (self._gen, _ahead_pool().submit(self._gather, key, h))

    def _read(self, key, h: int) -> np.ndarray:
        if self._ahead:
            k = self._ahead_key(key, h)
            with self._ahead_lock:
                v = self._ahead.pop(k, None)
                gen = self._gen
            if v is not None and v[0] == gen:             # (not across a write)
                try:
                    return v[1].result()
                except Exception:                         # noqa: BLE001 - read again: its error is raised there
                    pass
        return self._gather(key, h)

    def crop(self, key, h: int) -> torch.Tensor:
        """The rows of key cropped to box 2h (h < b / 2): ft_resize's even crop (the values of
        self[key] cropped, read without the ky between)."""
        if not 0 < 2 * h < self.shape[1]:
            raise ValueError(f"crop to {2 * h} of a {self.shape[1]} px store")
        return torch.from_numpy(self._read(key, h))[:, :, :h + 1]

    def __getitem__(self, key):
        t = torch.from_numpy(self._read(key, 0))
        return t[0] if isinstance(key, (int, np.integer)) else t

    def _written(self):
        with self._ahead_lock:                            # (what was read ahead may hold the old values)
            self._gen += 1
            for _, f in self._ahead.values():
                f.cancel()
            self._ahead.clear()

    def __setitem__(self, key, value):
        run, rows = self._rows(key)
        if rows is None:
            rows = np.arange(run[0], run[1], dtype=np.int64)
        if not len(rows):
            return
        v = torch.as_tensor(value).detach().to("cpu", self.dtype).expand(len(rows), *self.shape[1:])
        if v.is_complex():
            v = torch.view_as_real(v.resolve_conj())
        self._written()
        try:
            self.file.write(rows, v.reshape(len(rows), self.F, 2).numpy())
        except SpillWriteError as e:
            self.write_error = e
            raise
        finally:
            self._written()                               # (a read ahead started during the write)


SQUARE_GAP_BYTES = 16 << 10   # SquareFile: byte ranges at most this far apart are read in one preadv (the bytes
                              # between into a scratch buffer)
SQUARE_READ_THREADS = 8       # SquareFile: preads in flight at once (a local NVMe disk needs a queue to reach its rate)
_POOLS: dict = {}
_POOL_LOCK = threading.Lock()


def _pool(name: str, n: int):
    with _POOL_LOCK:
        if name not in _POOLS:
            from concurrent.futures import ThreadPoolExecutor
            _POOLS[name] = ThreadPoolExecutor(n, thread_name_prefix=f"celeris-square-{name}")
    return _POOLS[name]


def _forget_pools():
    """In a forked child: none of the pools' threads came along (a read there would wait for ever), the lock new."""
    global _POOL_LOCK
    _POOL_LOCK = threading.Lock()
    _POOLS.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_pools)


try:
    _IOV_MAX = max(4, min(1024, os.sysconf("SC_IOV_MAX")))
except (AttributeError, ValueError, OSError):
    _IOV_MAX = 16


def _preadv_full(fd: int, bufs: list, off: int, *, required=None):
    """Read through the requested bytes, allowing extra alignment padding on the final buffer."""
    total = sum(map(len, bufs)) if required is None else required
    got = 0
    while got < total:
        k = _preadv(fd, bufs, off + got)
        if k <= 0:
            raise OSError(f"short read from the disk-backed spectra ({got} of {total} bytes)")
        got += k
        if got >= total:
            return
        # Only a short read needs a new vector. Skip complete buffers in one pass.
        i = 0
        while k >= len(bufs[i]):
            k -= len(bufs[i])
            i += 1
        bufs = [bufs[i][k:], *bufs[i + 1:]]


def _read_pool():
    """The SquareFile reads' thread pool (made at the first read of one; positional reads release the GIL)."""
    return _pool("read", SQUARE_READ_THREADS)


def _ahead_pool():
    """SquareFile.prefetch's threads: each runs one _gather, whose reads go to the read pool (a gather waiting on
    the pool it runs in could wait for ever)."""
    return _pool("ahead", SquareFile.AHEAD)


GAP_ROWS = 16      # not mapped: rows of idx at most this far apart are read in one span (the rows between come too)
SPAN_BYTES = 32 << 20   # ... and a span at most this many bytes of a band (a read's buffer, per band, per thread)
DIRECT_ALIGN = 4096    # drop: reads by O_DIRECT in blocks of this many bytes (offset, length and buffer aligned)
_PAGE = mmap.PAGESIZE  # drop: page cache ranges dropped in whole pages


def _spans(u: np.ndarray, gap: int, max_rows: int | None = None) -> list:
    """(r0, r1, k0, k1): spans of rows r0 .. r1 - 1 that cover the sorted distinct rows u[k0:k1], neighbours at most gap
    rows apart in one span, a span at most max_rows rows long (None: no limit)."""
    if not len(u):
        return []
    out = []
    cut = np.nonzero(np.diff(u) > gap)[0] + 1
    b = np.concatenate([[0], cut, [len(u)]])
    for k0, k1 in zip(b[:-1].tolist(), b[1:].tolist()):
        while k0 < k1:                                    # (a long span cut where it passes max_rows)
            e = k1 if max_rows is None else int(np.searchsorted(u[k0:k1], u[k0] + max_rows, side="left")) + k0
            e = max(e, k0 + 1)
            out.append((int(u[k0]), int(u[e - 1]) + 1, int(k0), int(e)))
            k0 = e
    return out


def _runs(rows, limit=None) -> list:
    """(i0, i1) slices of rows over which the values go up by one (rows[i0] .. rows[i1 - 1] consecutive)."""
    r = np.asarray(rows, np.int64)
    if not len(r):
        return []
    cut = np.nonzero(np.diff(r) != 1)[0] + 1
    if limit is not None and len(cut) >= limit:
        return [(0, len(r))]  # too fragmented for separate transfers, gather once
    b = np.concatenate([[0], cut, [len(r)]])
    return list(zip(b[:-1].tolist(), b[1:].tolist()))


def _dontneed(fd: int, start: int, n: int):
    """The file's cached pages of bytes start .. start + n out of the page cache (clean ones: written ones after an
    fdatasync). The range is widened to whole pages: Linux drops only the pages wholly inside it, so a row shorter
    than a page, and the partial pages at each run's ends, would stay cached (a neighbour's dirty page is skipped and
    dropped by its own writer after its fdatasync)."""
    a0 = start - start % _PAGE
    a1 = -(-(start + n) // _PAGE) * _PAGE
    try:
        os.posix_fadvise(fd, a0, a1 - a0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def _aligned(n: int) -> np.ndarray:
    """n uint8 bytes whose address is a multiple of DIRECT_ALIGN."""
    raw = np.empty(n + DIRECT_ALIGN, np.uint8)
    o = (-raw.ctypes.data) % DIRECT_ALIGN
    return raw[o:o + n]


def _open_direct(path: str) -> int | None:
    """A read-only O_DIRECT descriptor of path (reads that bypass the page cache), None where there is none."""
    flag = getattr(os, "O_DIRECT", 0)
    if not flag:
        return None
    try:
        return os.open(path, os.O_RDONLY | flag)
    except OSError:
        return None


def _drop_pages() -> bool:
    """Whether the disk tier keeps no page cache (_BandFile drop): under a memory limit (a systemd / Slurm / LSF
    cgroup, gpu.cgroup_memory), where the cache counts against the limit - the rule of sources.chunks for the stacks.
    Without a limit the cache stays: a machine's free memory serves the next pass's reads."""
    try:
        from .gpu import cgroup_memory
        return cgroup_memory() is not None
    except Exception:                                    # noqa: BLE001
        return False


def _row_bytes(f_mem: int, nsh: int, bits: int) -> int:
    """The larger of a memory-tier row's values and its per-shell scales (bits 8): each kind of pinned piece of the
    tier holds at most PIN_CHUNK bytes of it, also with few shells in memory."""
    return max(f_mem * 2 * (1 if bits == 8 else 2), nsh * 4 if bits == 8 else 0)


def host_tier_bytes(n: int, f_mem: int, nsh: int, bits: int, pinned: bool) -> float:
    """Host memory the memory tier of n rows of f_mem packed frequencies takes: its pieces of at most PIN_CHUNK bytes
    (values; with bits 8 also the per-shell scales), each pinned one rounded up to a power of two by PyTorch's host
    allocator (engine.pinned_bytes: 153k particles box 320, 7.30 GB of values and scales pinned as 7.63 GB)."""
    from .engine import pinned_bytes
    vb = 1 if bits == 8 else 2
    step = max(1, PIN_CHUNK // max(_row_bytes(f_mem, nsh, bits), 1))
    size = (lambda x: pinned_bytes(x) if x > 0 else 0.0) if pinned else float
    total = 0.0
    for lo in range(0, n, step):
        m = min(n, lo + step) - lo
        total += size(m * f_mem * 2 * vb) + (size(m * nsh * 4) if bits == 8 else 0.0)
    return total


def _close_fd(fd: int):
    try:
        os.close(fd)
    except OSError:
        pass


class PackedSpectra:
    """See the module docstring. rows / idx are host LongTensors of particle indices."""
    PUT_ROWS = 512

    def __init__(self, N: int, b: int, bits: int, store_scale: float, k_mem: float | None, mem: str, devs,
                 spill_dirs=(), log=print):
        if bits not in (8, 16):
            raise ValueError(f"store_bits must be 8 or 16, not {bits}")
        self.N, self.b, self.bh, self.bits, self.scale_ = N, b, b // 2 + 1, bits, float(store_scale)
        self.pos, self.r, self.sh = disc_order(b)
        self.F = len(self.pos)
        self.nsh = b // 2 + 1
        self.F_mem = self.F if k_mem is None else min(self.F, int(torch.searchsorted(self.r, torch.tensor(
            [float(k_mem)]), right=True)[0]))
        self.k_mem = float(self.r[self.F_mem - 1]) if self.F_mem else 0.0
        self.dt = torch.int8 if bits == 8 else torch.float16
        self._dev_cache, self._lock = {}, threading.Lock()
        devs = [torch.device(d) for d in devs]
        self.mem = mem
        # memory tier
        if mem == "shards":
            k = len(devs)
            cuts = [round(N * i / k) for i in range(k + 1)]
            self.shards = [(d, cuts[i], cuts[i + 1], torch.empty((cuts[i + 1] - cuts[i], self.F_mem, 2), dtype=self.dt,
                                                                  device=d),
                            torch.empty((cuts[i + 1] - cuts[i], self.nsh), device=d) if bits == 8 else None)
                           for i, d in enumerate(devs)]
        else:
            where = devs[0] if mem == "gpu" else torch.device("cpu")
            pin = where.type == "cpu" and gpu.is_gpu(devs[0])
            # pinned host RAM in pieces of at most PIN_CHUNK bytes: PyTorch's host allocator rounds every pinned block up
            # to a power of two (47 GB pinned as 64 GB: a continuous Refine3D of 460k particles killed by its 70 GB
            # memory limit); a piece just under 2^k is rounded to 2^k, a few rows at most
            step = N if where.type != "cpu" else max(1, PIN_CHUNK // max(_row_bytes(self.F_mem, self.nsh, bits), 1))
            cuts = list(range(0, N, step)) + [N] if N else [0, 0]
            self.shards = [(where, lo, hi, torch.empty((hi - lo, self.F_mem, 2), dtype=self.dt, device=where,
                                                        pin_memory=pin),
                            torch.empty((hi - lo, self.nsh), device=where, pin_memory=pin) if bits == 8 else None)
                           for lo, hi in zip(cuts[:-1], cuts[1:])]
        # disk tier: the rest of the disc (_BandFile)
        self.disk, self.disk_path = None, None
        nd = self.F - self.F_mem
        if nd:
            nb = N * nd * 2 * (1 if bits == 8 else 2)
            fd, self.disk_path = reserve_spill(spill_dirs, nb, "celeris_spec_", ".bin")
            # bands of BAND_SHELLS shells from the memory tier's edge; "r+" maps of the file as reserved above ("w+"
            # truncates it and gives the reserved blocks back: a full disk later is a SIGBUS in the middle of a pass)
            sh0 = int(self.sh[self.F_mem]) if self.F_mem < self.F else 0
            cuts = [self.F_mem] + [int(torch.searchsorted(self.sh, torch.tensor([s_]), right=False)[0])
                                   for s_ in range(sh0 + BAND_SHELLS, int(self.sh[-1]) + 1, BAND_SHELLS)] + [self.F]
            edges = sorted(set(c_ for c_ in cuts if self.F_mem <= c_ <= self.F))
            try:
                self.disk = _BandFile(self.disk_path, fd, N, edges, self.F_mem, np.int8 if bits == 8 else np.float16,
                                      drop=_drop_pages())
            finally:
                spill_unlink(self.disk_path)    # the space goes with the mappings and the open file
        self.mem_bytes = sum(t.numel() * t.element_size() + (s.numel() * 4 if s is not None else 0)
                             for _, _, _, t, s in self.shards)
        # what the memory tier takes of host RAM (pinned pieces rounded up to a power of two; 0 on GPUs)
        self.host_bytes = (host_tier_bytes(N, self.F_mem, self.nsh, bits, pin) if mem not in ("gpu", "shards")
                           else 0.0)
        self.disk_bytes = 0 if self.disk is None else self.disk.nbytes

    # ------------------------------------------------------------------ helpers
    def _consts(self, dev):
        key = str(dev)
        c = self._dev_cache.get(key)
        if c is None:
            with self._lock:
                c = self._dev_cache.get(key)
                if c is None:
                    c = dict(pos=self.pos.to(dev), sh=self.sh.to(dev), posb={})
                    self._dev_cache[key] = c
        return c

    def count(self, k: float | None) -> int:
        """Packed frequencies with |k| <= k (None: all)."""
        if k is None or k >= float(self.r[-1]):
            return self.F
        return int(torch.searchsorted(self.r, torch.tensor([float(k)]), right=True)[0])

    def _posb(self, dev, b: int, n_k: int):
        """(index of the packed frequencies among the first n_k that lie in box b's half spectrum, their flat index
        there): an even crop (ft_resize: rows -h..h-1, columns 0..h) or a zero pad."""
        c = self._consts(dev)
        key = (b, n_k)
        v = c["posb"].get(key)
        if v is None:
            p = self.pos[:n_k]
            ky, kx = p // self.bh, p % self.bh
            ky = torch.where(ky < (self.b + 1) // 2, ky, ky - self.b)
            if b < self.b:
                h = b // 2
                ok = (ky >= -h) & (ky < h) & (kx <= h)
            else:
                ok = torch.ones_like(ky, dtype=torch.bool)
            sel = torch.nonzero(ok).squeeze(1)
            flat = (torch.remainder(ky[sel], b)) * (b // 2 + 1) + kx[sel]
            v = (None if len(sel) == n_k else sel.to(dev), flat.to(dev))
            c["posb"][key] = v
        return v

    @staticmethod
    def _run(idx):
        """(first, last + 1) when idx is one ascending run of consecutive rows, else None."""
        if len(idx) > 1 and int(idx[-1]) - int(idx[0]) == len(idx) - 1 and bool((idx[1:] > idx[:-1]).all()):
            return int(idx[0]), int(idx[-1]) + 1
        if len(idx) == 1:
            return int(idx[0]), int(idx[0]) + 1
        return None

    # ------------------------------------------------------------------ write
    def encode(self, ft: torch.Tensor):
        """(n, b, bh) complex half spectra (the loader's, unscaled) -> (packed values (n, F, 2), scales (n, nsh) or
        None, per-row finite flag), on ft's device."""
        c = self._consts(ft.device)
        a = torch.view_as_real(ft.reshape(len(ft), -1)[:, c["pos"]])                  # (n, F, 2)
        if self.bits == 16:
            q = (a * self.scale_).half()
            ok = torch.isfinite(q).flatten(1).all(1)
            return q, None, ok
        m = a.abs().amax(-1)                                                          # (n, F)
        s = torch.zeros((len(ft), self.nsh), device=ft.device).scatter_reduce_(
            1, c["sh"][None].expand(len(ft), -1), m, "amax", include_self=True) / 127.0
        # the rows the 16-bit store rejects (a value beyond float16 once scaled: inf there) are rejected here too - a
        # corrupt image normalised to ~1e29 kept its row in int8 (finite scales) and overflowed every second moment
        # (EMPIAR-10180: Modes3D failed in its first eigh)
        ok = torch.isfinite(s).all(1) & (s.amax(1) * 127.0 * self.scale_ <= F16_MAX)
        s = torch.where(s > 0, s, torch.ones_like(s))
        q = torch.round(a / s[:, c["sh"], None]).clamp_(-127, 127).to(torch.int8)
        return q, s, ok

    def put(self, rows: torch.Tensor, ft: torch.Tensor):
        """Store the spectra ft (n, b, bh complex, unscaled) of particles rows; returns the finite flag per row (rows
        with non-finite values are stored as zeros)."""
        rows = torch.as_tensor(rows).long().cpu()
        if len(rows) > self.PUT_ROWS:            # the float32 temporaries of encode in pieces
            return torch.cat([self.put(rows[i:i + self.PUT_ROWS], ft[i:i + self.PUT_ROWS])
                              for i in range(0, len(rows), self.PUT_ROWS)])
        q, s, ok = self.encode(ft)
        if not bool(ok.all()):
            q[~ok] = 0
            if s is not None:
                s[~ok] = 1.0
        from .engine import put_rows
        for d, lo, hi, t, sc in self.shards:
            sel = torch.nonzero((rows >= lo) & (rows < hi)).squeeze(1)
            if not len(sel):
                continue
            sd = sel.to(q.device)
            put_rows(t, rows[sel] - lo, q[sd, :self.F_mem])
            if sc is not None:
                put_rows(sc, rows[sel] - lo, s[sd])
        if self.disk is not None:
            try:
                self.disk.write(rows.numpy(), q[:, self.F_mem:].cpu().numpy())
            except SpillWriteError as e:                 # (kept: every later get() raises it, as sync()'s)
                self.write_error = e
                raise
        return ok

    # ------------------------------------------------------------------ read
    def _resident_read(self, idx: torch.Tensor, dev: torch.device | str, b: int, n_k: int) -> torch.Tensor | None:
        """Single GPU, every requested shell local. No packed batch temporary."""
        from . import splat
        _, lo, hi, values, scales = self.shards[0]
        target = torch.device(dev)
        if (not gpu.uses_cuda(values.device) or target.type != values.device.type or lo != 0 or hi != self.N
                or not values.is_contiguous() or values.requires_grad
                or scales is None or not scales.is_contiguous() or scales.requires_grad
                or self.F_mem >= 2**31 or not 0 < b * (b // 2 + 1) <= 65535 * 256):
            return None
        target = gpu._index(target)
        if target != values.device or not gpu.sm80_or_newer(target) or not splat.enabled(values):
            return None
        # Raw loads need validated row addresses. idx is already on the host.
        if idx.ndim != 1 or int(idx.min()) < 0 or int(idx.max()) >= self.N:
            return None
        c = self._consts(target)
        try:
            # Cache the most recent box. Changing a band's radius only
            # changes the cutoff in this table. Missing cells map past the disc.
            packed = c.get("packed")
            if packed is None or packed.numel() != b * (b // 2 + 1):
                sel, flat = self._posb("cpu", b, self.F_mem)
                layout = torch.full((b * (b // 2 + 1),), self.F_mem, dtype=torch.int32)
                layout[flat] = torch.arange(self.F_mem, dtype=torch.int32) if sel is None else sel.int()
                packed = c["packed"] = layout.to(target)
            return splat.read_spectra(values, scales, c["sh"], idx, packed, n_k, b)
        except gpu.OutOfMemoryError:
            raise
        except Exception as exc:
            gpu.kernel_fallback("packed spectrum read", exc)
            return None

    def get(self, idx: torch.Tensor, dev, b: int, kmax: float | None = None) -> torch.Tensor:
        """Spectra (n, b, b//2+1) complex64 on dev of particles idx: the stored frequencies with |k| <= kmax (cycles per
        box; None: all) that lie in box b (cropped or zero-padded), unscaled, zeros elsewhere."""
        if self.write_error is not None:
            raise self.write_error
        idx = torch.as_tensor(idx).long().cpu()
        n = len(idx)
        lim = (b // 2) * math.sqrt(2) + 1 if b < self.b else None
        k = kmax if lim is None else (lim if kmax is None else min(kmax, lim))
        n_k = self.count(k)
        # Keep the store's division for FP16. A rounded reciprocal can change the last bit.
        if self.bits == 8 and n and n_k and n_k <= self.F_mem and len(self.shards) == 1:
            direct = self._resident_read(idx, dev, b, n_k)
            if direct is not None:
                return direct
        sel, flat = self._posb(dev, b, n_k)
        # Decode a few contiguous runs straight into the final box. Scattered rows use one gather.
        runs = _runs(idx.numpy(), limit=17) if n > 2 else [(0, n)]
        # Release the largest decode workspace before allocating the output, even for a long final run.
        if len(runs) > 1:
            runs.sort(key=lambda span: span[1] - span[0], reverse=True)
        out = None
        for i, j in runs:
            values = self._read_rows(idx[i:j], dev, n_k)
            if out is None:
                out = torch.zeros((n, b * (b // 2 + 1)), dtype=torch.complex64, device=dev)
            out[i:j, flat] = values if sel is None else values[:, sel]
            del values
        return out.view(n, b, b // 2 + 1)

    def _read_rows(self, idx: torch.Tensor, dev: torch.device | str, n_k: int) -> torch.Tensor:
        """Join memory and disk bands, then undo the stored scale once in FP32."""
        n = len(idx)
        n1 = min(n_k, self.F_mem)
        q = torch.empty((n, n_k, 2), dtype=self.dt, device=dev)
        sc = torch.empty((n, self.nsh), device=dev) if self.bits == 8 else None
        run = self._run(idx)
        for d, lo, hi, t, st in self.shards:
            if run is not None:
                a, z = max(run[0], lo), min(run[1], hi)
                if a >= z:
                    continue
                o0, o1 = a - run[0], z - run[0]
                src = t[a - lo:z - lo]
                if n1 == self.F_mem or (t.device.type == "cpu" and n1 > 0.3 * self.F_mem):
                    # whole rows: one contiguous (pinned: asynchronous) copy; a prefix of each row would first be made
                    # contiguous in pageable memory by the CPU
                    q[o0:o1, :n1] = src.to(dev, non_blocking=True)[:, :n1]
                else:
                    q[o0:o1, :n1] = src[:, :n1].to(dev, non_blocking=True)
                if st is not None:
                    sc[o0:o1] = st[a - lo:z - lo].to(dev, non_blocking=True)
            else:
                sel = torch.nonzero((idx >= lo) & (idx < hi)).squeeze(1)
                if not len(sel):
                    continue
                loc = (idx[sel] - lo).to(t.device)
                sd = sel.to(dev)
                q[sd, :n1] = t[loc, :n1].to(dev, non_blocking=True)
                if st is not None:
                    sc[sd] = st[loc].to(dev, non_blocking=True)
        if n_k > self.F_mem:
            nd = n_k - self.F_mem
            dst = q[:, self.F_mem:]
            part = self.disk.read(run, None if run is not None else idx.numpy(), nd,
                                  out=dst.numpy() if dst.device.type == "cpu" else None)
            if dst.device.type != "cpu":
                dst.copy_(torch.from_numpy(part), non_blocking=True)
        values = q.float()
        if sc is None:
            values.div_(self.scale_)
        else:
            values.mul_(sc[:, self._consts(dev)["sh"][:n_k], None])
        return torch.view_as_complex(values)

    def local_reader(self, dev: torch.device | str, budget: float) -> PackedSpectra:
        """For repeated reads after loading, copy a small single-device store once to a peer."""
        import copy

        if self.disk is not None or len(self.shards) != 1 or self.mem_bytes > budget:
            return self
        source, lo, hi, values, scales = self.shards[0]
        if source == dev or not gpu.is_gpu(source):
            return self
        reader = copy.copy(self)
        try:
            reader.shards = [(dev, lo, hi, values.to(dev), None if scales is None else scales.to(dev))]
        except gpu.OutOfMemoryError:
            return self
        return reader

    def on_gpu(self) -> bool:
        """Whether any of the memory tier lies on a GPU (mem "gpu" / "shards")."""
        return any(gpu.is_gpu(d) for d, *_ in self.shards)

    def to_host(self, log=print) -> float:
        """The memory tier moved from the GPU(s) to pinned host RAM, the same values (refine_particles' out-of-memory
        fallback: the GPU memory goes to the volumes, each fetch copies its rows from the host as with mem "host").
        Not while the loader still writes rows. Returns the GPU bytes freed (0 if none were on a GPU).

        In pieces of at most PIN_CHUNK bytes, as a host memory tier (one pinned block is rounded up to a power of two),
        reserved in the host ledger (hostmem) with that rounding before they are made and released with the store; a
        move that does not fit in the available host memory raises RuntimeError (the caller's next fallback) instead
        of growing past a memory limit."""
        on = [(lo, hi) for d, lo, hi, _, _ in self.shards if gpu.is_gpu(d)]
        if not on:
            return 0.0
        need = sum(host_tier_bytes(hi - lo, self.F_mem, self.nsh, self.bits, True) for lo, hi in on)
        from . import hostmem
        from .engine import _host_available
        avail = _host_available()
        if need > 0.9 * avail:
            raise RuntimeError(f"the particle spectra need {need / 1e9:.1f} GB of pinned host memory, "
                               f"{avail / 1e9:.1f} GB is available")
        tok = hostmem.reserve(need, f"{self.N:,} particles' packed store (moved from the GPU)")
        try:
            step = max(1, PIN_CHUNK // max(_row_bytes(self.F_mem, self.nsh, self.bits), 1))
            moved = 0.0
            new = []
            for d, lo, hi, t, s in self.shards:
                if not gpu.is_gpu(d):
                    new.append((d, lo, hi, t, s))
                    continue
                for a in range(lo, hi, step):
                    z = min(hi, a + step)
                    ht = torch.empty((z - a,) + tuple(t.shape[1:]), dtype=t.dtype, pin_memory=True)
                    ht.copy_(t[a - lo:z - lo])
                    hs = None
                    if s is not None:
                        hs = torch.empty((z - a,) + tuple(s.shape[1:]), dtype=s.dtype, pin_memory=True)
                        hs.copy_(s[a - lo:z - lo])
                    new.append((torch.device("cpu"), a, z, ht, hs))
                moved += t.numel() * t.element_size() + (s.numel() * 4 if s is not None else 0)
        except BaseException:
            hostmem.release(tok)
            raise
        self.shards = new
        self.mem = "host"
        self.host_bytes += need
        if tok is not None:
            import weakref
            weakref.finalize(self, hostmem.release, tok)
        log(f"[load] particle spectra moved to pinned host RAM ({moved / 1e9:.1f} GB of GPU memory freed)")
        return moved

    def add(self, idx: torch.Tensor, delta: torch.Tensor, dev):
        """Spectra of idx += delta ((n, b, bh) complex on dev, unscaled units): read, changed, stored again."""
        x = self.get(idx, dev, self.b) + delta
        self.put(idx, x)

    def sync(self):
        """The disk tier's writes on disk (_BandFile.sync; nothing without one) - after a load and after a loop of add()
        (subtract.py). A failure is kept: every later get() raises it (no read of values a server lost)."""
        if self.disk is not None:
            try:
                self.disk.sync()
            except SpillWriteError as e:
                self.write_error = e
                raise

    write_error = None

    def describe(self) -> str:
        where = {"gpu": f"on {self.shards[0][0]}", "host": "in pinned host RAM",
                 "shards": "shared among " + ", ".join(str(d) for d, *_ in self.shards)}[self.mem]
        s = (f"{'int8 (per-shell scales)' if self.bits == 8 else 'fp16'} disc |k| <= {self.b // 2}, "
             f"{self.mem_bytes / 1e9:.1f} GB {where}")
        if self.disk is not None:
            s += (f"; frequencies beyond {self.k_mem:.0f} of {self.b // 2} shells ({self.disk_bytes / 1e9:.1f} GB) "
                  f"in a disk-backed file in {os.path.dirname(self.disk_path)}")
        return s
