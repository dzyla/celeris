# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Movie files read for decoding: on a spinning disk one file at a time, whole, in large sequential reads.

The movie readers (pipeline._run, polish._MovieReader, gainest, tomography, Denoise's halves) decode movies in worker
processes or threads, two or more at once. Each reading its own file (tifffile reads a TIFF segment by segment), on
a hard disk the interleaved streams would make the head move between files. On a single HDD (a workstation's, 227 MB TIFF movies
of 50 x 4092 x 5760) two decoding processes read 151-153 MB/s together, one file at a time 196-215 MB/s (the disk's
sequential rate; scripts/movie_read_bench.py), and MotionCtf on two GPUs went from 1.90 to 1.23 s per movie. Here each
file is read by one thread per disk (disk_reader), whole, in reads of CHUNK bytes, into shared memory (Fetching, for
decoding processes) or into this process (fetch, for threads); the bytes are decoded from memory by the same tifffile /
mrcfile / EER code on a file object over them (decode), so the frames are the same bit for bit. Decoding stays parallel.

mode(path) picks it: "sequential" on a rotational disk (/sys/block/<dev>/queue/rotational, through partitions, LVM, md
and the mount's device to the disks under them), "parallel" (each decoder reads its own file, as before) on SSD / NVMe,
network and unknown file systems (not measured on network storage, which usually serves parallel reads better). The
MotionCtf setting movie_read (auto / sequential / parallel) chooses it for a job's movies; CELERIS_MOVIE_READ overrides
both.
"""
from collections.abc import Callable
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import TYPE_CHECKING
import io
import math
import mmap
import os
import sys
import threading
from concurrent.futures import Future
from contextlib import suppress

import numpy as np

from . import hostcpu, pathmap

if TYPE_CHECKING:
    from mrcfile.mrcobject import MrcObject
    from tifffile import TiffFile

CHUNK = 16 << 20                    # bytes per read() of a sequential read
MODES = ("auto", "sequential", "parallel")
KINDS = ("rotational", "ssd", "network", "unknown")
NETWORK_FS = {"nfs", "nfs4", "cifs", "smb3", "smbfs", "9p", "fuse.sshfs", "sshfs", "lustre", "beegfs", "gpfs",
              "fuse.glusterfs", "glusterfs", "ceph", "fuse.ceph", "fuse.cephfs", "panfs", "afs", "orangefs",
              "fuse.rclone", "wekafs", "virtiofs", "fuse.s3fs", "fuse.juicefs", "fuse.lizardfs", "fuse.moosefs"}
LOCAL_FUSE = {"fuse.ntfs-3g", "fuse.mergerfs", "fuse.exfat"}     # (fuse file systems on local disks: by their device)


# ------------------------------------------------------------------------------------------------- the disk
_kind_cache: dict = {}


COMPRESSION = {".bz2": "bz2", ".gz": "gzip", ".xz": "lzma"}     # suffix -> the standard-library module reading it
COMPRESSED = tuple(COMPRESSION)              # (preprocess.MOVIE_COMPRESSION)


def packed_header(path: str) -> dict:
    """Frames (MRC only: a TIFF / EER's page count needs the whole file decompressed), size and dtype of a compressed
    movie (x.tif.bz2, x.eer.gz, x.mrc.xz) from the start of its decompressed stream; {} for a plain or unreadable
    one. The readers of plain headers (jobview._header, tifffile / mrcfile on the path) gave nothing for these: a
    compressed movie had no frame size for the gain estimate's groups (gainest._header_key) or Import's page."""
    import importlib
    low = str(path).lower()
    suf = next((x for x in COMPRESSED if low.endswith(x)), None)
    if suf is None:
        return {}
    inner = low[: -len(suf)]
    try:
        with importlib.import_module(COMPRESSION[suf]).open(path, "rb") as f:
            if inner.endswith((".tif", ".tiff", ".eer")):
                import tifffile
                with tifffile.TiffFile(f) as t:          # (the first page only: forward reads of the stream)
                    pg = t.pages[0]
                    return dict(ny=int(pg.shape[0]), nx=int(pg.shape[1]), dtype=str(pg.dtype),
                                compression=str(getattr(pg.compression, "name", pg.compression)))
            if inner.endswith((".mrc", ".mrcs")):
                h = f.read(1024)
                if len(h) < 1024:
                    return {}
                end = ">" if h[212] == 0x11 else "<"            # (MACHST: 0x11 big endian, else little)
                nx, ny, nz, mode = np.frombuffer(h[:16], end + "i4")
                apix = float(np.frombuffer(h[40:44], end + "f4")[0]) / max(1, int(np.frombuffer(h[28:32], end + "i4")[0]))
                return dict(frames=int(nz), nx=int(nx), ny=int(ny), apix=round(apix, 4) or None, mode=int(mode))
    except Exception:                                 # noqa: BLE001 - shown as unknown
        pass
    return {}


def is_eer(path) -> bool:
    """An EER movie by its name, compressed or not (x.eer, x.eer.bz2 / .gz / .xz: read_movie reads both). A test of
    the plain suffix took a compressed EER for a movie of frames: its fractions were held to the job's first movie's
    count (a movie one fraction shorter refused as truncated) and its dose judged per frame."""
    low = str(path).lower()
    for suf in COMPRESSED:
        if low.endswith(suf):
            low = low[: -len(suf)]
            break
    return low.endswith(".eer")


def _mounts() -> list:
    """(mount point, fs type, source) of /proc/self/mounts, longest mount point first (of mounts on one point, the
    last mounted: autofs under its NFS mount)."""
    out = []
    try:
        with open("/proc/self/mounts") as f:
            for line in f:
                p = line.split()
                if len(p) >= 3:
                    out.append((p[1].replace("\\040", " "), p[2], p[0]))
    except OSError:
        return []
    return [m for _, m in sorted(enumerate(out), key=lambda im: (-len(im[1][0]), -im[0]))]   # (stacked: the top one)


def mount_of(path: str) -> tuple:
    """(mount point, fs type, source) of the mount holding path (empty strings when unknown)."""
    try:
        real = os.path.realpath(path)
    except OSError:
        return "", "", ""
    for mnt, typ, src in _mounts():
        if real == mnt or real.startswith(mnt.rstrip("/") + "/"):
            return mnt, typ, src
    return "", "", ""


def fs_type(path: str) -> str:
    """The file system type of the mount holding path ("" when unknown)."""
    return mount_of(path)[1]


def _block_root(sysdir: str) -> str:
    """The whole-disk sysfs folder of a block device folder (a partition's parent)."""
    if os.path.exists(os.path.join(sysdir, "partition")):
        return os.path.dirname(os.path.realpath(sysdir))
    return os.path.realpath(sysdir)


def _disks(sysdir: str, seen=None) -> list:
    """The physical disks (sysfs folders) under a block device: partitions to their disk, LVM / dm-crypt / md to
    their slaves, recursively."""
    seen = set() if seen is None else seen
    root = _block_root(sysdir)
    if root in seen:
        return []
    seen.add(root)
    sl = os.path.join(root, "slaves")
    kids = sorted(os.listdir(sl)) if os.path.isdir(sl) else []
    if kids:
        out = []
        for k in kids:
            out += _disks(os.path.join(sl, k), seen)
        return out
    return [root]


def disk_kind(path: str) -> str:
    """"rotational" (any disk under the file is a spinning one), "ssd", "network" or "unknown"."""
    try:
        st = os.stat(path)
    except OSError:
        return "unknown"
    key = st.st_dev
    if key in _kind_cache:
        return _kind_cache[key]
    kind = "unknown"
    _mnt, typ, src = mount_of(path)
    if typ in NETWORK_FS or (typ.startswith("fuse.") and typ not in LOCAL_FUSE):
        kind = "network"
    elif hasattr(os, "major") and sys.platform.startswith("linux"):   # (Windows: no os.major, macOS: no /sys: the
        # disk kind stays unknown there, so movies are read in parallel)
        sysdir = f"/sys/dev/block/{os.major(key)}:{os.minor(key)}"
        if not os.path.exists(sysdir) and src.startswith("/dev/"):
            try:                                         # (btrfs, ntfs-3g: an anonymous st_dev - the mount's device)
                rdev = os.stat(src).st_rdev
                sysdir = f"/sys/dev/block/{os.major(rdev)}:{os.minor(rdev)}"
            except OSError:
                pass
        if os.path.exists(sysdir):
            rot = []
            for d in _disks(sysdir):
                try:
                    with open(os.path.join(d, "queue", "rotational")) as f:
                        rot.append(f.read().strip() == "1")
                except OSError:
                    pass
            if rot:
                kind = "rotational" if any(rot) else "ssd"
    _kind_cache[key] = kind
    return kind


def disk_key(path: str):
    """One key per physical disk set (the device of the file system): files with the same key share one reader."""
    try:
        return os.stat(path).st_dev
    except OSError:
        return None


def mode(path: str, setting: str | None = None) -> str:
    """"sequential" or "parallel" for the movies at path: CELERIS_MOVIE_READ, else setting (auto / sequential /
    parallel), else auto = sequential on a rotational disk."""
    m = (os.environ.get("CELERIS_MOVIE_READ") or setting or "auto")
    m = str(m).strip().lower()
    if m in ("sequential", "parallel"):
        return m
    return "sequential" if disk_kind(path) == "rotational" else "parallel"


# ------------------------------------------------------------------------------------------------- reading
def _fadvise(fd: int, advice: str, start=0):
    if hasattr(os, "posix_fadvise"):
        try:
            os.posix_fadvise(fd, start, 0, getattr(os, advice))
        except OSError:
            pass


def file_size(path: str) -> int:
    return os.stat(path).st_size


ALIGN = 4096                        # O_DIRECT: buffer address, offsets and lengths in multiples of this


def direct_wanted() -> bool:
    """O_DIRECT reads (no page cache at all) when CELERIS_MOVIE_DIRECT=1."""
    return (os.environ.get("CELERIS_MOVIE_DIRECT") or "") in ("1", "on", "yes")


def padded(size: int) -> int:
    """size rounded up to ALIGN (a buffer O_DIRECT can read the file's last block into)."""
    return -(-int(size) // ALIGN) * ALIGN


def read_into(path: str, buf, chunk: int | None = None, direct: bool | None = None) -> int:
    """The whole file into buf (a writable buffer of at least its size), in reads of `chunk` bytes, front to back;
    its pages leave the page cache afterwards (as preprocess.drop_cache). Returns the bytes read. direct: O_DIRECT
    (buf page-aligned and padded(size) long: shared memory / mmap), else buffered with POSIX_FADV_SEQUENTIAL."""
    chunk = int(chunk or CHUNK)
    mv = memoryview(buf).cast("B")
    direct = direct_wanted() if direct is None else direct
    fd = -1
    if direct and hasattr(os, "O_DIRECT") and len(mv) % ALIGN == 0:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        except OSError:                                  # (a file system without O_DIRECT: buffered)
            fd = -1
    direct = fd >= 0
    if direct:
        chunk = max(ALIGN, chunk // ALIGN * ALIGN)
    if fd < 0:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    with io.FileIO(fd, "rb", closefd=True) as f:        # (unbuffered: each readinto one read() of the OS)
        if not direct:
            _fadvise(fd, "POSIX_FADV_SEQUENTIAL")
        n = 0
        while n < len(mv):
            k = f.readinto(mv[n:n + chunk])
            if not k:
                break
            n += k
            if direct and n % ALIGN:                     # (O_DIRECT: a short read is the file's end)
                break
        if not direct and n == len(mv) and f.read(1):
            raise OSError(f"{path}: larger than its {len(mv)} byte buffer (still being written?)")
        if not direct:
            _fadvise(fd, "POSIX_FADV_DONTNEED")
        return n


def read_bytes(path: str, chunk: int | None = None, direct: bool | None = None):
    """The whole file, read as read_into (a bytes-like object of the file's length)."""
    size = file_size(path)
    direct = direct_wanted() if direct is None else direct
    if direct:
        buf = mmap.mmap(-1, max(ALIGN, padded(size)))
    else:
        buf = bytearray(size)
    n = read_into(path, buf, chunk, direct)
    return memoryview(buf)[:min(n, size)]


def fetch(path: str):
    """The whole file read by its disk's reader thread (disk_reader: the callers of this process take turns)."""
    path = pathmap.located(path, "movie")
    return disk_reader(path).submit(path, read_bytes).result()


def sequential(path: str, setting: str | None = None) -> bool:
    """path is read whole by its disk's reader (mode sequential and a format decode() reads from memory)."""
    return is_plain(path) and mode(pathmap.native(path), setting) == "sequential"


class MemFile(io.RawIOBase):
    """A read-only, seekable binary file over bytes in memory (no copy), named after the file they came from:
    tifffile and mrcfile read it as they read the file."""

    def __init__(self, data, name: str = ""):
        super().__init__()
        self._mv = memoryview(data).cast("B")
        self._pos = 0
        self.name = name

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            p = offset
        elif whence == io.SEEK_CUR:
            p = self._pos + offset
        elif whence == io.SEEK_END:
            p = len(self._mv) + offset
        else:
            raise ValueError(f"whence {whence}")
        if p < 0:
            raise ValueError("negative seek position")
        self._pos = int(p)
        return self._pos

    def readinto(self, b):
        b = memoryview(b).cast("B")
        n = max(0, min(len(b), len(self._mv) - self._pos))
        b[:n] = self._mv[self._pos:self._pos + n]
        self._pos += n
        return n

    def read(self, size=-1):
        end = len(self._mv) if size is None or size < 0 else min(len(self._mv), self._pos + size)
        out = bytes(self._mv[self._pos:end]) if end > self._pos else b""
        self._pos = max(self._pos, end)
        return out

    def readall(self):
        return self.read(-1)

    def close(self):
        try:
            self._mv.release()
        except BufferError:                                  # (a view of it still alive: released with it)
            pass
        super().close()


def is_plain(path: str) -> bool:
    """A movie format decode() reads from memory (others - .mrc.gz, .bz2 ... - are read from their files)."""
    return path.lower().endswith((".tif", ".tiff", ".eer", ".mrc", ".mrcs"))


def page_allowance(count: int, available: float) -> int:
    """Per-movie share of reclaimable file cache for a planned second pass."""
    if count <= 0 or not math.isfinite(available) or available <= 0 or os.getenv("CELERIS_POLISH_PAGES", "1") == "0":
        return 0
    return int(min(4 << 30, available / 32) // count)


def drop_cache(path: str, retain_bytes: int = 0) -> None:
    """Evict single-pass data. For rereads leave only whole pages within the allowance."""
    if hasattr(os, "posix_fadvise"):
        start = max(0, retain_bytes) // mmap.PAGESIZE * mmap.PAGESIZE
        with suppress(OSError), io.FileIO(path, "rb") as f:
            _fadvise(f.fileno(), "POSIX_FADV_DONTNEED", start)


def tiff_workers(tf: 'TiffFile', threads: int = 8) -> int:
    """Many strips per frame serialize Python work. Limit contention in that case."""
    return 2 if len(tf.pages[0].dataoffsets) > 128 else threads


def decoded_bytes(path: str, eer: dict | None = None, *, compact_tiff: bool = False) -> int:
    """Estimate one decoded movie for the host memory budget. Return zero for unknown inputs."""
    path = pathmap.native(path)
    low = path.lower()
    try:
        if low.endswith((".mrc", ".mrcs")):
            import mrcfile
            with mrcfile.open(path, permissive=True, header_only=True) as m:
                h = m.header
                shape = mrcfile.utils.data_shape_from_header(h)
                return int(np.prod(shape)) * mrcfile.utils.data_dtype_from_header(h).itemsize if min(shape) > 0 else 0
        if low.endswith((".tif", ".tiff", ".eer")):
            import tifffile
            with tifffile.TiffFile(path) as tf:
                ser = tf.series[0]
                if low.endswith(".eer"):
                    from .preprocess import eer_args, eer_fractions
                    args = eer_args(eer or {})
                    n = ser.shape[0] if len(ser.shape) == 3 else 1
                    edges = eer_fractions(n, args["eer_grouping"])
                    item = 1 if int(np.diff(edges).max()) <= 255 else 2
                    return (len(edges) - 1) * int(np.prod(ser.shape[-2:])) * args["eer_upsampling"] ** 2 * item
                dtype = np.dtype(ser.dtype)
                size = dtype.itemsize
                if compact_tiff and dtype.kind in "ui" and size >= 2 and len(ser.shape) == 3 and sample_byte_counts(tf):
                    size = 1
                return int(np.prod(ser.shape)) * size
    except Exception:  # The decoder reports unreadable inputs. Scheduling uses a fallback estimate.
        pass
    return 0


def reader_threads(readers: int) -> int:
    """Leave half the available CPU capacity for the job and split the rest among readers."""
    return max(1, min(8, hostcpu.available() // (2 * readers)))


def read_mrc_movie(path: str | Path, alloc: Callable = np.empty) -> np.ndarray:
    """Read frames in file order and keep their stored dtype."""
    import mrcfile
    with mrcfile.open(path, permissive=True, header_only=True) as m:
        return _mrc_frames(m, alloc)


def _mrc_frames(m: 'MrcObject', alloc: Callable, buffer_size: int | None = None) -> np.ndarray:
    """Fill the movie buffer directly when the header describes the whole payload."""
    from .maputil import _read_pixels
    # Outside the decoder pool, allow for a pair of concurrent movie reads.
    # In-memory input already has a sequential reader and only needs one copy.
    workers = 1 if buffer_size is not None else ROW_WORKERS or reader_threads(2)
    data = _read_pixels(m, alloc=alloc, workers=workers, buffer_size=buffer_size)
    if data is not None:
        return data
    m._read_data()
    if m.data is None:
        raise ValueError("unreadable MRC movie data")
    return np.asarray(m.data)


def decode(path: str, data, eer_grouping: int = 40, eer_upsampling: int = 1, alloc=None) -> np.ndarray:
    """The frames of the movie whose file's bytes are `data` (path: its name, for the format and messages), as
    preprocess.read_movie reads them from the file. alloc(shape, dtype) -> array: where TIFF or MRC frames are decoded
    to (default a new array)."""
    low = path.lower()
    with MemFile(data, path) as fh:
        if low.endswith(".eer"):
            from . import preprocess as pp
            return pp.read_eer(path, eer_grouping, eer_upsampling, fh=fh)
        if low.endswith((".tif", ".tiff")):
            import tifffile
            with tifffile.TiffFile(fh) as tf:
                ser = tf.series[0]
                if alloc is None:
                    return ser.asarray(maxworkers=tiff_workers(tf))
                return tiff_into(tf, alloc, tiff_workers(tf))
        from mrcfile.mrcinterpreter import MrcInterpreter
        m = MrcInterpreter(iostream=fh, permissive=True, header_only=True)
        return _mrc_frames(m, alloc or np.empty, memoryview(data).nbytes)


def _ordinary_strips(tf: 'TiffFile', pages: list, shape: tuple[int, ...], dt: np.dtype) -> bool:
    if dt != np.uint16 or tf.series[0].kind not in ("uniform", "generic"):
        return False
    if len(pages[0].dataoffsets) <= 128:
        return False
    for page in pages:
        p = page.keyframe
        if (p.shape != shape[1:] or p.dtype != dt or p.bitspersample != 16 or p.is_tiled
                or p.compression not in (8, 32946) or p.photometric != 1 or p.predictor != 1
                or p.tags.valueof("Orientation", 1) != 1 or not all(page.databytecounts)):
            return False
    return True


def _plain_rows(tf: 'TiffFile', pages: list) -> bool:
    """Raw row decoders need little-endian samples and one strip per row without bit reversal."""
    if tf.byteorder != "<":
        return False
    for page in pages:
        p = page.keyframe
        if p.rowsperstrip != 1 or p.fillorder != 1 or len(page.dataoffsets) != p.imagelength:
            return False
    return True


ROW_WORKERS = None  # set only in dedicated decoder processes by pipeline._init_decoder


def sample_byte_counts(tf: 'TiffFile') -> bool:
    """Estimate decoded width from three frames. The real decode still checks every pixel."""
    ser = tf.series[0]
    n = ser.shape[0]
    pages = [tf.pages[i] for i in sorted({0, n // 2, n - 1})]
    for page in pages:
        frame = page.asarray(maxworkers=1)
        if frame.max() > 255 or (frame.dtype.kind == "i" and frame.min() < 0):
            return False
        del frame
    return True


def tiff_into(tf, alloc, workers: int = 8) -> np.ndarray:
    """A TIFF movie's frames decoded into alloc(shape, dtype)'s array. Counting movies stored as 16- or 32-bit integers
    whose values all lie in 0 - 255 go into uint8, half the memory of each decoded movie the movie reader holds (it
    holds up to five at once: a K2 TIFF of 40 frames, counts <= 80, 1.14 -> 0.57 GB each; the frames are the same
    numbers, EER fractions are uint8 already). Frames are decoded page by page on `workers` threads (0.58 s vs 0.56 s
    for tifffile's own on that movie). A value outside 0 - 255: the movie is decoded again in its stored dtype into a
    second alloc (the caller frees the first)."""
    from concurrent.futures import ThreadPoolExecutor
    ser = tf.series[0]
    shape, dt = tuple(ser.shape), np.dtype(ser.dtype)
    pages = tf.pages
    if dt.kind not in "ui" or dt.itemsize < 2 or len(shape) != 3 or len(pages) != shape[0]:
        out = alloc(shape, dt)
        ser.asarray(out=out, maxworkers=workers)
        return out
    pl = [pages[i] for i in range(shape[0])]     # (each page's header read here, in order, on one thread)
    out = alloc(shape, np.dtype(np.uint8))
    try:
        tf.filehandle.set_lock(True)             # (pages read from one file handle on several threads: its seeks and
    except AttributeError:                       # reads under the handle's lock, as tifffile's own maxworkers)
        workers = 1                              # (a tifffile without it: one page at a time)

    def one(i):
        f = pl[i].asarray(maxworkers=1)
        if f.shape != shape[1:] or f.max() > 255 or (dt.kind == "i" and f.min() < 0):
            return False
        np.copyto(out[i], f, casting="unsafe")
        return True

    with ThreadPoolExecutor(max(1, int(workers))) as ex:
        ok = all(list(ex.map(one, range(shape[0]))))
    if ok:
        return out
    out = None
    wide = alloc(shape, dt)                      # (rare: a count above 255 - the movie in its stored dtype)
    ser.asarray(out=wide, maxworkers=workers)
    return wide


# ------------------------------------------------------------------------------------------------- one reader per disk
class _DiskReader:
    """A thread reading files one after another, in the order asked (one per physical disk and process)."""

    def __init__(self, key):
        import queue
        self.key, self.q = key, queue.Queue()
        self.busy = 0.0                                   # seconds spent reading, files read (stats())
        self.files = 0
        self.t = threading.Thread(target=self._run, daemon=True, name=f"movie-reader-{key}")
        self.t.start()

    def _run(self):
        import time
        while True:
            job = self.q.get()
            if job is None:
                return
            path, fut, make = job
            if not fut.set_running_or_notify_cancel():
                continue
            t0 = time.perf_counter()
            try:
                fut.set_result(make(path))
            except BaseException as e:                    # noqa: BLE001 - handed to whoever waits for this file
                fut.set_exception(e)
            finally:
                self.busy += time.perf_counter() - t0
                self.files += 1

    def stats(self) -> tuple:
        """(seconds spent reading, files read) since this reader started."""
        return self.busy, self.files

    def submit(self, path: str, make) -> Future:
        fut: Future = Future()
        self.q.put((path, fut, make))
        return fut


_readers: dict = {}
_readers_lock = threading.Lock()


def disk_reader(path: str) -> _DiskReader:
    """The reader thread of path's disk in this process."""
    key = disk_key(path)
    with _readers_lock:
        r = _readers.get(key)
        if r is None or not r.t.is_alive():
            r = _readers[key] = _DiskReader(key)
        return r


SHM_PREFIX = "celeris_"          # shared blocks of a job's movie reading: celeris_<job process pid>_<random> (POSIX)


def _release(item: SharedMemory | tuple | BaseException | None) -> None:
    """Free a shared-memory block, or the frames of a reader queue item (i, (shm, frames)): unlinked first (the
    /dev/shm name goes now), then closed if no array still views it (else when the last view is collected)."""
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], tuple):
        item = item[1][0]
    if item is None or isinstance(item, (BaseException, tuple)):
        return
    for release in (item.unlink, item.close):
        with suppress(FileNotFoundError, BufferError):
            release()


def new_shared(size: int, owner: int | None = None):
    """A new shared memory block named for the job process that owns it (owner: default this process - a decode
    worker passes its parent), so the blocks a killed job left in /dev/shm can be found and removed (sweep_shared;
    each block a decoded movie, 1.1 GB for a K2 TIFF: a 10 GB memory limit filled with 7 of them after kills in a
    fault replay). Windows: the system's own names (a mapping ends with its last handle)."""
    from multiprocessing import shared_memory
    if sys.platform == "win32":
        return shared_memory.SharedMemory(create=True, size=size)
    import secrets
    pid = os.getpid() if owner is None else int(owner)
    for _ in range(5):
        try:
            return shared_memory.SharedMemory(name=f"{SHM_PREFIX}{pid}_{secrets.token_hex(6)}", create=True, size=size)
        except FileExistsError:
            continue
    return shared_memory.SharedMemory(create=True, size=size)


def sweep_shared(pids=None, log=None) -> int:
    """Remove the shared blocks of job processes that are gone (pids: of these processes only, gone or not - the
    queue's sweep after a job's process ended): what a job killed by the kernel (out of memory) or by kill -9 left
    in /dev/shm, held against the machine's (or a memory limit's) memory until removed. Returns the bytes freed."""
    d = "/dev/shm"
    if sys.platform == "win32" or not os.path.isdir(d):
        return 0
    freed, want = 0, None if pids is None else {int(p) for p in pids}
    for n in os.listdir(d):
        if not n.startswith(SHM_PREFIX):
            continue
        try:
            pid = int(n[len(SHM_PREFIX):].split("_", 1)[0])
        except ValueError:
            continue
        if want is not None and pid not in want:
            continue
        if want is None:
            from .project import is_process_alive
            try:
                if is_process_alive(pid):            # (its job still runs, or another user's)
                    continue
            except OSError:
                continue
        try:
            p = os.path.join(d, n)
            size = os.path.getsize(p)
            os.remove(p)
            freed += size
        except OSError:
            continue
    if freed and log is not None:
        log(f"{freed / 1e9:.1f} GB of shared memory left by ended job processes removed")
    return freed


def read_shared(path: str):
    """The whole file read (read_into) into a new shared memory block: (block, bytes read). The caller frees it."""
    path = pathmap.located(path, "movie")
    size = file_size(path)
    if size <= 0:
        raise OSError(f"{path}: empty file")
    direct = direct_wanted()
    total = padded(size) if direct else size
    shm = new_shared(total)
    try:
        n = min(size, read_into(path, shm.buf[:total], direct=direct))
    except BaseException:
        free(shm)
        raise
    return shm, n


def free(shm):
    """Unlink and close a shared block (closed later if a view of it is still alive)."""
    _release(shm)


class Fetching:
    """pool.submit(decode, path, **kw) for movies, with a spinning disk's files read first, one at a time and whole, by
    the disk's reader thread (disk_reader) into shared memory and decoded from there (decode(path, raw=(name, size),
    **kw): pipeline._decode_shm). In mode parallel, or for a format decode() does not read from memory, the worker
    reads the file itself as before. pool: the executor, or a function returning the current one (a broken pool is
    replaced by its owner). The raw bytes are freed once the decode has ended either way."""

    def __init__(self, pool, decode_fn, setting: str | None = None):
        self._pool = pool if callable(pool) and not hasattr(pool, "submit") else (lambda: pool)
        self.decode_fn, self.setting = decode_fn, setting
        self._reads: set = set()
        self._ahead: dict = {}                           # path -> (read future, bytes): read ahead, not asked for yet
        self._ahead_bytes = 0
        self._lock = threading.Lock()
        self.closed = False

    def read_ahead(self, paths, budget: float, setting: str | None = None) -> int:
        """Queue whole-file reads of the movies that come after the ones asked for (paths, in the order they will be
        asked), on their disk's reader, while the files read ahead and not yet asked for hold at most `budget` bytes:
        the disk keeps reading the next files while the decoders and the GPU loop are busy (a decoded movie is 2 - 5x
        its file, so the raw files are the cheap place to buffer). Sequential mode only; the bytes are the same ones
        submit() would read (setting: the job's movie_read). Returns the files queued now."""
        n = 0
        for path in paths:
            path = pathmap.native(path)
            if self.closed:
                break
            with self._lock:
                if path in self._ahead:
                    continue
                room = budget - self._ahead_bytes
            if not self.sequential(path, setting):
                continue
            try:
                size = file_size(pathmap.located(path, "movie"))
            except OSError:                              # (read when asked: its error goes to that movie)
                continue
            if size > room:
                break
            with self._lock:
                self._ahead[path] = (disk_reader(path).submit(path, read_shared), size)
                self._ahead_bytes += size
            n += 1
        return n

    def _claim(self, path: str):
        """The read-ahead future of path (None if it was not read ahead)."""
        with self._lock:
            got = self._ahead.pop(path, None)
            if got is None:
                return None
            self._ahead_bytes -= got[1]
            return got[0]

    def sequential(self, path: str, setting: str | None = None) -> bool:
        """setting: the job's movie_read ("auto" or none: this reader's own setting)."""
        return sequential(path, setting if setting and setting != "auto" else self.setting)

    def submit(self, path: str, **kw) -> Future:
        """decode(path, **kw) in the pool (kw movie_read: the job's setting, else this reader's). The pool is the one
        current now, also for a decode that starts after the read: a read still waiting for the disk when its pool
        broke fails with that pool and is never decoded in the owner's new one (pipeline._run renews the pool and asks
        for the movies again itself) - decoded there, a movie that ends its workers broke the new pool too, and the loss
        was counted for the next movie read (tests/test_wpd_pipeline.py::test_a_reading_worker_that_dies_is_replaced
        skipped a good movie as "ended its worker twice" when the disk reader ran late)."""
        path = pathmap.native(path)                      # (a project made on WSL opened on Windows, or the reverse)
        pool = self._pool()
        if not self.sequential(path, kw.get("movie_read")):
            return pool.submit(self.decode_fn, path, **kw)
        out: Future = Future()
        if self.closed:
            out.cancel()
            return out
        rf = self._claim(path) or disk_reader(path).submit(path, read_shared)
        with self._lock:
            self._reads.add(rf)

        def decoded(df, shm):
            free(shm)
            if df.cancelled():                               # (its pool shut down: out is running, so an error)
                from concurrent.futures import CancelledError
                out.set_exception(CancelledError(f"{path}: decoding cancelled"))
                return
            e = df.exception()
            if e is not None:
                out.set_exception(e)
            else:
                out.set_result(df.result())

        def read(f):
            with self._lock:
                self._reads.discard(f)
            if f.cancelled():
                out.cancel()
                return
            e = f.exception()
            if e is not None:
                if out.set_running_or_notify_cancel():
                    out.set_exception(e)
                return
            shm, n = f.result()
            if self.closed:
                out.cancel()
            if not out.set_running_or_notify_cancel():       # cancelled: nothing decoded, the bytes freed
                free(shm)
                return
            try:                                             # (running from here: cancel() no longer stops it, the
                df = pool.submit(self.decode_fn, path, raw=(shm.name, n), **kw)   # caller frees its frames)
            except BaseException as e:                       # noqa: BLE001 - e.g. a broken pool: its owner renews it
                free(shm)
                out.set_exception(e)
                return
            df.add_done_callback(lambda d: decoded(d, shm))

        rf.add_done_callback(read)
        return out

    def close(self):
        """Reads not started yet are dropped (their futures cancelled)."""
        self.closed = True
        with self._lock:
            reads = list(self._reads)
            ahead = [f for f, _ in self._ahead.values()]
            self._ahead.clear()
            self._ahead_bytes = 0
        for f in reads:
            f.cancel()
        for f in ahead:                                  # read ahead and never asked for: their blocks freed
            if not f.cancel():
                f.add_done_callback(_free_read)

    def drop_ahead(self, keep=()) -> None:
        """Forget the files read ahead that are not in keep (their blocks freed): the order of the movies changed."""
        keep = {pathmap.native(p) for p in keep}
        with self._lock:
            gone = [p for p in self._ahead if p not in keep]
            fs = [self._ahead.pop(p) for p in gone]
            self._ahead_bytes -= sum(b for _, b in fs)
        for f, _ in fs:
            if not f.cancel():
                f.add_done_callback(_free_read)


def _free_read(f):
    """A read_shared future's block freed (it ended with one)."""
    if not f.cancelled() and f.exception() is None:
        free(f.result()[0])
