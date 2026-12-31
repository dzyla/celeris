# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Movie preprocessing on the GPU: gain reference, whole-frame motion correction, dose weighting, CTF estimation.

First pass ("easy pass"): one rigid shift per frame (no local / patch motion), per-micrograph CTF (defocus U/V,
astigmatism angle). Conventions follow the rest of Celeris: rfft2 spectra, RELION CTF convention (engine.ctf_2d:
defocus U along the astigmatism angle, measured from the x axis), Angstrom everywhere.

    mov = read_movie(path)                                        # (frames, ny, nx) uint8/uint16/float32
    gain = orient_gain(read_gain(gain_path), mov)                  # the orientation that removes the fixed pattern
    mic = motion_correct(mov, gain, apix=0.6575, dose_per_frame=1.39, bin=2)
    ctf = estimate_ctf(mic.sum, mic.apix, Optics(300, 2.7, 0.1))
"""
import math
import os
import threading
import warnings
from dataclasses import dataclass

import numpy as np
import torch

from . import gpu
from .movieio import COMPRESSION, is_eer  # noqa: F401 - (pp.is_eer)
from .engine import Optics, ctf_2d, freqs


# ------------------------------------------------------------------------------------------------- input
def read_movie(path: str, eer_grouping: int = 40, eer_upsampling: int = 1, movie_read: str | None = None,
               compact: bool = False) -> np.ndarray:
    """Frames of a movie (.tif/.tiff, .mrc/.mrcs, .eer) as (n, ny, nx), in their stored dtype (EER: fractions of
    eer_grouping hardware frames, read_eer). The file's pages leave the page cache after it is read (drop_cache). On a
    spinning disk (movieio.mode; movie_read: the MotionCtf job's setting, eer_args) the file is read whole by the
    disk's reader thread - the callers in this process take turns - and decoded from memory: the same frames.
    compact: a TIFF of counts that fit 0 - 255 as uint8 (movieio.tiff_into: the same numbers, half the memory)."""
    from . import movieio, pathmap
    path = pathmap.located(path, "movie")       # (a project made on WSL opened on Windows, or the reverse)
    new = (lambda shape, dt: np.empty(shape, dt)) if compact else None
    try:
        packed = compressed_movie(path)
        if packed is not None:                  # x.tif.bz2 (EMPIAR deposits): decompressed in memory, decoded as x.tif
            return movieio.decode(path[: -len(packed[0])], packed[1](path), eer_grouping, eer_upsampling, alloc=new)
        if movieio.sequential(path, movie_read):
            return movieio.decode(path, movieio.fetch(path), eer_grouping, eer_upsampling, alloc=new)
        if path.lower().endswith(".eer"):
            return read_eer(path, eer_grouping, eer_upsampling)
        if path.lower().endswith((".tif", ".tiff")):
            import tifffile
            with tifffile.TiffFile(path) as tf:
                if new is not None:
                    return movieio.tiff_into(tf, new, tiff_workers(tf))
                return tf.series[0].asarray(maxworkers=tiff_workers(tf))
        import mrcfile
        with mrcfile.open(path, permissive=True) as m:
            return np.asarray(m.data)                   # read into memory (not memory-mapped)
    finally:
        drop_cache(path)


def _unpack(module: str):
    def read(path: str) -> bytes:
        import importlib
        with importlib.import_module(module).open(path, "rb") as f:
            return f.read()
    return read


MOVIE_COMPRESSION = COMPRESSION                  # (suffix -> module: movieio's table)


def compressed_movie(path: str):
    """(suffix, reader of the decompressed bytes) of a compressed movie (x.tif.bz2, x.mrc.gz, x.eer.xz), None for a
    plain one. A TIFF or EER under bz2 was handed to mrcfile, which read the TIFF bytes as an MRC header and returned a
    0-d array with warnings only; .zst / .lz4 are refused by name (no reader in the standard library)."""
    low = path.lower()
    for suf, mod in MOVIE_COMPRESSION.items():
        if low.endswith(suf):
            return suf, _unpack(mod)
    for suf in (".zst", ".lz4"):
        if low.endswith(suf):
            raise ValueError(f"{os.path.basename(path)}: {suf[1:]}-compressed movies are not read - decompress them "
                             "first (bz2, gzip and xz are read as they are)")
    return None


def drop_cache(path: str) -> None:
    """Tell the kernel the file's cached pages are not needed again (POSIX_FADV_DONTNEED; Linux, no-op elsewhere or
    on failure). A movie is read once per pass: its pages only crowd the page cache, which a cgroup memory limit
    counts (systemd MemoryMax, Slurm / LSF jobs) - a Polish pass over 56 GB of movies inside a 28 GB service filled it
    and the next job's 10 GB of pinned memory ran into reclaim stalls until systemd-oomd killed the service."""
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass
    finally:
        os.close(fd)


def tiff_workers(tf, threads: int = 8) -> int:
    """Decode threads (tifffile maxworkers: frames decoded in parallel, each frame's segments one after another) for a
    TIFF movie. Two when the frames have many segments: tifffile's per-segment Python work holds the GIL and more
    threads queue on it (RELION's tutorial movies, deflate with one row per strip, 3838 strips per frame: 2 threads
    1.4 s, 8 threads 2.6-6.8 s per movie; the same frames re-written with 225 LZW tiles or 240 strips: 2 threads 0.4 s,
    8 threads 0.6-0.7 s). `threads` for few segments, where decoding runs in C (EPU's LZW K3 movies, 12 strips per
    frame: 2 threads 0.44 s, 8 threads 0.16 s); from ~60 segments on (2 to 8 threads) it makes little difference."""
    return 2 if len(tf.pages[0].dataoffsets) > 128 else threads


def eer_args(params: dict) -> dict:
    """read_movie's arguments from a MotionCtf job's settings: its EER fractions (the same wherever its movies are
    read) and how its movies are read (movie_read: movieio.mode)."""
    return dict(eer_grouping=int(params.get("eer_grouping", 40) or 40),
                eer_upsampling=int(params.get("eer_upsampling", 1) or 1),
                movie_read=str(params.get("movie_read") or "auto"))


def frame_window(params: dict, n: int) -> tuple[int, int]:
    """(start, stop) of the frames a MotionCtf job keeps of a movie of n frames (EER: n fractions), from its
    first_frame / last_frame settings: frame numbers 0-based, last_frame inclusive, 0 = through the last frame
    (first_frame 2, last_frame 39 keeps frames 2..39 of 0..49, RELION's first_frame_sum 3 / last_frame_sum 40).
    Every reader of a job's movies applies it (pipeline._motion, polish._movie_frames), so motion, dose weighting
    and Polish see the same frames. A single image (n = 1) is never cut."""
    if n <= 1:
        return 0, n
    first = max(0, int(params.get("first_frame", 0) or 0))
    last = int(params.get("last_frame", 0) or 0)
    stop = n if last <= 0 else min(n, last + 1)
    if first >= stop:
        raise ValueError(f"first_frame {first} / last_frame {last}: no frames left of {n}")
    return first, stop


def eer_fractions(n: int, grouping: int) -> np.ndarray:
    """Boundaries (n_fractions + 1,) of the fractions of n hardware frames: round(n / grouping) fractions of
    grouping +- 1 frames. RELION drops the frames after the last whole group (up to grouping - 1 of the most exposed
    ones); here they are spread over the fractions, so every electron counts and the dose per fraction is the total
    dose / the number of fractions (what the motion job assumes) up to one frame in grouping."""
    k = max(1, int(round(n / max(1, grouping))))
    return np.round(np.linspace(0, n, k + 1)).astype(int)


def read_eer(path: str, grouping: int = 40, upsampling: int = 1, chunk: int = 16, fh=None) -> np.ndarray:
    """A Falcon 4 / 4i EER movie (electron event representation: a BigTIFF with one run-length coded page per hardware
    frame, ~1000 per movie, each electron with a 4 x 4 sub-pixel position): the electrons counted into fractions of
    `grouping` hardware frames (eer_fractions), (n_fractions, ny, nx) uint8 (uint16 for groups of more than 255
    frames). upsampling 2 places the electrons on the 2 x finer sub-pixel grid (8192^2 for the 4096^2 detector, as
    RELION's --eer_upsampling 2; set the motion job's pixel size to half the physical one and binning to 2), 1 the
    physical pixels. Decoding is tifffile + imagecodecs (compression 65000 / 65001 / 65002); its sub-pixel convention
    matches RELION's EER rendering (tests/test_wpc_eer.py). Orientation: the file's row order, as RELION renders EER (no
    y flip, unlike its TIFF movies). fh: the file's bytes as a file object (movieio.MemFile), read instead of path."""
    import tifffile
    if upsampling not in (1, 2, 4):
        raise ValueError(f"eer_upsampling {upsampling}: 1, 2 or 4")
    with tifffile.TiffFile(path if fh is None else fh, superres=int(round(math.log2(upsampling)))) as tf:
        ser = tf.series[0]                       # the frames (a leading integrated page, if any, is series 1)
        if int(getattr(ser.keyframe, "compression", 0)) not in (65000, 65001, 65002):
            raise ValueError(f"{path}: not an EER movie (compression {ser.keyframe.compression})")
        n = ser.shape[0] if len(ser.shape) == 3 else 1
        ny, nx = ser.shape[-2:]
        edges = eer_fractions(n, grouping)
        dt = np.uint8 if int(np.diff(edges).max()) <= 255 else np.uint16
        out = np.zeros((len(edges) - 1, ny, nx), dt)
        if not _eer_counted(tf, ser, edges, out, int(round(math.log2(upsampling))), fh):
            for f in range(len(edges) - 1):
                for a in range(edges[f], edges[f + 1], chunk):
                    b = min(a + chunk, edges[f + 1])
                    fr = tf.asarray(key=range(a, b), series=0, maxworkers=8)
                    out[f] += fr.reshape(-1, ny, nx).sum(0, dtype=dt)
    return out


EER_THREADS = 8         # fractions counted at once (_eer_counted)
_eer_adds: list = []    # [bool]: imagecodecs.eer_decode adds each electron to an integer out= array (checked once)


def _eer_bits(key) -> tuple:
    """(skip bits, horizontal sub-pixel bits, vertical sub-pixel bits) of an EER page, as tifffile decodes it."""
    comp = int(key.compression)
    if comp == 65002:
        return (int(key.tags.valueof(65007, 7)), int(key.tags.valueof(65008, 2)), int(key.tags.valueof(65009, 2)))
    return (7 if comp == 65001 else 8), 2, 2


def _eer_counted(tf, ser, edges, out, superres: int, fh=None) -> bool:
    """The electrons of each fraction's hardware frames counted straight into its integer image (out[f]):
    imagecodecs.eer_decode with an integer out= adds one per electron, so no dense image per frame is made and summed
    (one 414-frame Falcon 4i movie, 224 MB: tifffile.asarray of 16 frames at a time + numpy sums 3.14 s on 8 threads,
    this 0.2 s - the same counts, integers). Fractions in parallel threads. False (nothing written) when the movie's
    layout or the installed imagecodecs does not allow it: read_eer then decodes frame images and sums them."""
    try:
        import imagecodecs
    except ImportError:
        return False
    if len(ser.shape) != 3 or out.ndim != 3:
        return False
    n, (ny, nx) = int(ser.shape[0]), out.shape[1:]
    pages = [ser.pages[i] for i in range(n)]
    if any(p is None or len(p.dataoffsets) != 1 for p in pages):
        return False
    bits = _eer_bits(ser.keyframe)
    from .movieio import MemFile
    mv = fh._mv if isinstance(fh, MemFile) else None
    if mv is not None:                                   # (the file's bytes in memory: frames sliced, not copied)
        segs = [mv[int(p.dataoffsets[0]):int(p.dataoffsets[0]) + int(p.databytecounts[0])] for p in pages]
    else:                                                # (a file: its frames read front to back, one at a time)
        h = tf.filehandle
        segs = [None] * n
        for i in sorted(range(n), key=lambda i: int(pages[i].dataoffsets[0])):
            h.seek(int(pages[i].dataoffsets[0]))
            segs[i] = h.read(int(pages[i].databytecounts[0]))
    if any(len(s) != int(p.databytecounts[0]) for s, p in zip(segs, pages)):
        return False
    try:
        if not _eer_adds:                                # once per process: an integer out= is added to, not set
            one = imagecodecs.eer_decode(segs[0], (ny, nx), *bits, superres=superres)
            if not one.any():
                return False
            two = np.zeros((ny, nx), np.uint8)
            for _ in range(2):
                imagecodecs.eer_decode(segs[0], (ny, nx), *bits, superres=superres, out=two)
            _eer_adds.append(np.array_equal(two, 2 * one.astype(np.uint8)))
        if not _eer_adds[0]:
            return False

        nf = len(edges) - 1                              # fewer fractions than threads: each fraction's frames in
        k = max(1, min(EER_THREADS // max(nf, 1), 8))    # k parts, counted apart and added (integers: the same sums)
        work = []
        for f in range(nf):
            cut = np.linspace(edges[f], edges[f + 1], k + 1).round().astype(int)
            work += [(f, int(cut[j]), int(cut[j + 1])) for j in range(k) if cut[j + 1] > cut[j]]

        def count(w):
            f, a, b = w
            acc = out[f] if k == 1 else np.zeros((ny, nx), out.dtype)
            for i in range(a, b):
                imagecodecs.eer_decode(segs[i], (ny, nx), *bits, superres=superres, out=acc)
            return f, acc
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max(1, min(EER_THREADS, len(work)))) as ex:
            for f, acc in ex.map(count, work):
                if k > 1:
                    out[f] += acc
    except Exception:                                    # noqa: BLE001 - (an imagecodecs without out=, a damaged frame:
        out[...] = 0                                     # read_eer's frame images then, and their error)
        return False
    return True


_DM_TYPES = {2: "h", 3: "i", 4: "H", 5: "I", 6: "f", 7: "d", 8: "?", 9: "b", 10: "B", 11: "q", 12: "Q"}


def read_dm4(path: str) -> np.ndarray:
    """The largest image of a Gatan DM4 file (a K2 / K3 gain reference, CountRef_*.dm4: EMPIAR-10988, -10499), float32
    (ny, nx). The tag tree is walked for ImageData/Data arrays and their Dimensions; DM3 is not read."""
    import struct
    arrays = []                                           # (tag path, type, count, offset or value)
    with open(path, "rb") as f:
        ver, = struct.unpack(">i", f.read(4))
        if ver != 4:
            raise ValueError(f"{path}: DM version {ver} (only DM4 is read)")
        f.read(8)
        le, = struct.unpack(">i", f.read(4))
        end = "<" if le == 1 else ">"

        def group(prefix):
            f.read(2)
            n, = struct.unpack(">Q", f.read(8))
            for i in range(n):
                kind = f.read(1)[0]
                ln, = struct.unpack(">H", f.read(2))
                name = f.read(ln).decode("latin-1") or str(i)
                size, = struct.unpack(">Q", f.read(8))
                tag = prefix + "/" + name
                if kind == 20:
                    group(tag)
                elif kind == 21:
                    start = f.tell()
                    if f.read(4) != b"%%%%":
                        raise ValueError(f"{path}: damaged tag {tag}")
                    ni, = struct.unpack(">Q", f.read(8))
                    info = struct.unpack(f">{ni}Q", f.read(8 * ni))
                    if info[0] == 20 and info[1] in _DM_TYPES:
                        arrays.append((tag, info[1], info[2], f.tell()))
                    elif info[0] in _DM_TYPES and ni == 1:
                        v, = struct.unpack(end + _DM_TYPES[info[0]], f.read(struct.calcsize(_DM_TYPES[info[0]])))
                        arrays.append((tag, info[0], 1, v))
                    f.seek(start + size)
                else:
                    raise ValueError(f"{path}: tag kind {kind} at byte {f.tell()}")
        group("")
        data = [a for a in arrays if a[2] > 1 and a[0].endswith("ImageData/Data")]
        if not data:
            raise ValueError(f"{path}: no image in the DM4 file")
        big = max(data, key=lambda a: a[2])
        root = big[0][: -len("/Data")]
        dims = [a[3] for a in arrays if a[0].startswith(root + "/Dimensions/") and a[2] == 1]
        f.seek(big[3])
        img = np.frombuffer(f.read(big[2] * struct.calcsize(_DM_TYPES[big[1]])), dtype=np.dtype(end + _DM_TYPES[big[1]]))
    return img.reshape(dims[::-1]).astype(np.float32)


def read_gain(path: str) -> np.ndarray:
    """Gain reference (multiplied into the frames), float32 (ny, nx). A Falcon .gain file is a TIFF (RELION 5 reads it as
    multiplicative; whether a gain has to be multiplied or divided is decided on the movies by orient_gain); a Gatan
    .dm4 (read_dm4) as stored."""
    from . import pathmap
    path = pathmap.located(path, "gain reference")
    if path.lower().endswith(".dm4"):
        g = read_dm4(path)
    elif path.lower().endswith((".tif", ".tiff", ".gain")):
        import tifffile
        g = tifffile.imread(path, key=0)
    else:
        import mrcfile
        with mrcfile.open(path, permissive=True) as m:
            g = np.asarray(m.data)
    return np.asarray(g, dtype=np.float32).squeeze()


GAIN_ORIENT = {"as is": lambda g: g, "flip y": lambda g: g[::-1], "flip x": lambda g: g[:, ::-1],
               "rotate 180": lambda g: g[::-1, ::-1], "transpose": lambda g: g.T, "rotate 90": lambda g: np.rot90(g, 1),
               "rotate 270": lambda g: np.rot90(g, 3), "anti-transpose": lambda g: np.rot90(g, 2).T}


def _gain_to_shape(g: np.ndarray, shape) -> np.ndarray | None:
    """A gain at the frames' size: as is, each pixel repeated 2 x 2 (a physical-pixel gain for super-resolution / EER
    upsampled frames, as RELION) or 2 x 2 averaged (the other way round; a block holding a defect sub-pixel is a defect,
    0); None if neither fits."""
    if g.shape == tuple(shape):
        return g
    if (2 * g.shape[0], 2 * g.shape[1]) == tuple(shape):
        return np.repeat(np.repeat(g, 2, 0), 2, 1)
    if g.shape == (2 * shape[0], 2 * shape[1]):
        b = g.reshape(shape[0], 2, shape[1], 2)
        out = b.mean((1, 3))
        # a defect sub-pixel (0 / not finite, as gain_defects reads them) makes its block a defect: averaged, a dead one
        # gave a 0.75 pixel - inside gain_defects' outlier limits, a dark pixel in every micrograph
        dead = (~np.isfinite(b) | (b <= 0)).any((1, 3))
        if dead.any():
            out[dead] = 0
        return out
    return None


def _inverted(g: np.ndarray) -> np.ndarray:
    """The reciprocal of a gain, scaled to the gain's mean; defect pixels (0, not finite) stay 0. The means are taken
    over the pixels within GAIN_ABSURD_FACTOR of the median (all of a clean gain's: as before): a gain with a few absurd
    pixels (one had 37 up to 7.6e31) had its mean at ~1e26, every normal pixel of the inverted gain went there and the
    frames overflowed float32 in the power spectrum."""
    ok = np.isfinite(g) & (g > 0)
    out = np.zeros_like(g)
    if ok.any():
        out[ok] = 1.0 / g[ok]
        med = float(np.median(g[ok]))
        sane = ok & (g <= med * GAIN_ABSURD_FACTOR) & (g >= med / GAIN_ABSURD_FACTOR)
        sane = sane if sane.any() else ok
        out *= g[sane].mean() / out[sane].mean()
    return out


def oriented_gain(gain: np.ndarray, name: str, shape, bases: dict | None = None) -> np.ndarray | None:
    """The gain orient_gain returns for the orientation it called name ("rotate 90", "flip y, inverted", ...) at the
    frames' shape (ny, nx); None if it does not fit, or for GAIN_UNMATCHED (no orientation matched: no gain); for
    a GAIN_DEFECTS_ONLY name the gain's defects in that orientation, with its line profiles where the name says so
    (defects_only_gain). bases: a
    dict kept by a caller that orients the same gain many times (orientation_scores): the inverted gain is made once
    (a median and a reciprocal over the whole gain each time otherwise), the same array."""
    if name == GAIN_UNMATCHED:
        return None
    part = partial_gain(name)
    if part is not None:
        g = oriented_gain(gain, part[0], shape, bases)
        return None if g is None else defects_only_gain(g, columns=part[1], rows=part[2])
    inv = name.endswith(", inverted")
    if bases is None or inv not in bases:
        base = _inverted(np.asarray(gain, np.float32)) if inv else gain
        if bases is not None:
            bases[inv] = base
    else:
        base = bases[inv]
    g = _gain_to_shape(np.asarray(GAIN_ORIENT[name[:-len(", inverted")] if inv else name](base)), tuple(shape))
    return None if g is None else np.array(g, dtype=np.float32)


def _frame_sum(frames: np.ndarray, dev) -> torch.Tensor:
    """The frames' sum as float32 on dev. Integer frames are summed exactly (int64) on the GPU, frame by frame - the
    same integers as numpy's sum, so the same float32 values (numpy's uint16 -> uint64 sum of a 30-frame CB1 movie
    took 0.3 s); other frames by numpy as before."""
    if gpu.is_gpu(dev) and isinstance(frames, np.ndarray) and frames.dtype.kind in "iu" and frames.dtype.itemsize <= 4:
        import warnings
        acc = torch.zeros(frames.shape[1:], dtype=torch.int64, device=dev)
        with warnings.catch_warnings():    # (an MRC movie's array is read-only: only read)
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            for f in frames:
                acc += torch.as_tensor(np.ascontiguousarray(f)).to(dev).to(torch.int64)
        return acc.to(torch.float32)
    return torch.as_tensor(np.asarray(frames.sum(0), dtype=np.float32), device=dev)


GAIN_UNMATCHED = "unmatched"      # orient_gain's name when no orientation matches the movies: no gain applied
GAIN_ORIENT_MODEL = 2             # how orient_gain chooses (a MotionCtf / TomoMotionCtf job stores it when made:
                                  # gain_orient_model; jobs without it keep model 1): 1 the frame sum's flatness,
                                  # 2 chosen on a third of the frames, applied only if it lowers the
                                  # fixed pattern of the other two thirds (orientation_scores)
ORIENT_Z = 5.0                    # model 2: the drop in the judged frames' fixed-pattern variance at least this many sd
ORIENT_MARGIN_Z = 5.0             # ... and at least this many sd more than the next distinct orientation's drop
ORIENT_SAME = 0.05                # two orientations whose gains differ by less than this share of the best one's
                                  # pattern variance are one correction (a gain of column lines alone, flipped in y)
ORIENT_MIN_PIXELS = 16384         # fewer pixels to judge on (after the border and defects): not judged, no gain
GAIN_DEFECTS_ONLY = GAIN_UNMATCHED + ", defects"    # orient_gain's name when the gain's correction matched no
                                  # orientation but its defect map did ("unmatched, defects as is"; "unmatched, defects +
                                  # columns + rows as is" with the line profiles that passed line_scores): the frames are
                                  # not multiplied by the gain's pixels, its defect pixels are replaced as the movie's
                                  # own. A Falcon 4 EER gain (EMPIAR-13097, 0.72 A/px, ~31 e- / px per movie) added more
                                  # pixel pattern than it took away (-1.9 % rms, z -98.5: not applied) while 2 dead
                                  # columns and their 2 bright neighbours read 42 - 78 % off in every micrograph (its
                                  # defect map: 16,384 pixels, matched z 949) and 4 columns beside them 2.3 - 3.8 % low,
                                  # which its column profile corrects (line_scores z 36 / 34, rows 6.0 / 7.8 on two
                                  # movies; column streak 30.1 / 2.5 -> 1.04 / 1.05, the whole gain's 0.97 / 1.01)
LINE_PROFILE_WIN = 33             # line profiles: each column's (row's) median gain over the running median of this many
                                  # lines' medians (a smooth gradient is not a line)
DEFECT_ORIENT_MAX_SHARE = 0.02    # a defect map of more than this share of the pixels is not used without its gain
DEFECT_ORIENT_MIN_PIXELS = 256    # ... nor one with fewer judged pixels: a squared deviation is skewed (one pixel on a
                                  # 3 sd fluctuation alone reads z 5.7); over 256 of them the mean's upper tail at 5 se
                                  # is ~5e-6 (Wilson-Hilferty, chi-square 256), and a detector column holds thousands


def gain_unmatched(name) -> bool:
    """Whether a recorded gain orientation leaves the gain's pixel correction out: GAIN_UNMATCHED, or a
    GAIN_DEFECTS_ONLY name (the gain's defect pixels replaced, at most its line profiles applied)."""
    return isinstance(name, str) and (name == GAIN_UNMATCHED or partial_gain(name) is not None)


def partial_gain(name) -> tuple[str, bool, bool] | None:
    """(orientation, columns, rows) of a GAIN_DEFECTS_ONLY name ("unmatched, defects + columns as is"), None for any
    other name."""
    if not isinstance(name, str) or not name.startswith(GAIN_DEFECTS_ONLY + " "):
        return None
    rest = name[len(GAIN_DEFECTS_ONLY):]
    cols = rest.startswith(" + columns")
    rest = rest[len(" + columns"):] if cols else rest
    rows = rest.startswith(" + rows")
    rest = rest[len(" + rows"):] if rows else rest
    return rest.strip(), cols, rows


def _line_reference(v: np.ndarray, ok: np.ndarray, win: int = LINE_PROFILE_WIN) -> np.ndarray:
    """The running median of v over win lines, valid lines (ok) only; NaN where fewer than half the window is valid
    (a fill value for the others would become the reference of its neighbours)."""
    h = win // 2
    x = np.pad(np.where(ok, v, np.nan).astype(np.float64), h, constant_values=np.nan)
    w = np.lib.stride_tricks.sliding_window_view(x, win)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # (a window without a valid line: NaN)
        ref = np.nanmedian(w, axis=1)
    ref[np.isfinite(w).sum(1) <= h] = np.nan
    return ref


def _lag_corr(v: np.ndarray, k: int) -> float:
    """v's correlation with itself k lines on (0 for a constant v)."""
    a, b = v[:-k] - v.mean(), v[k:] - v.mean()
    den = float((v - v.mean()) @ (v - v.mean()))
    return float(a @ b) / den if den > 0 else 0.0


def _repeated_2x2(g: np.ndarray) -> bool:
    """Whether every value of g fills a 2 x 2 block (_gain_to_shape of a gain at half the frames' size: a physical-pixel
    gain for super-resolution or upsampled EER frames)."""
    ny, nx = g.shape
    return (ny % 2 == 0 and nx % 2 == 0 and ny >= 4 and nx >= 4 and np.array_equal(g[0::2], g[1::2], equal_nan=True)
            and np.array_equal(g[:, 0::2], g[:, 1::2], equal_nan=True))


def line_profiles(g: np.ndarray, defects: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(column factors (nx,), row factors (ny,)) of an oriented gain at the frames' shape: the median of each column's
    (row's) good pixels (defects: gain_defects' mask, left out) over the running median of LINE_PROFILE_WIN valid
    lines' medians (_line_reference), each deviation p shrunk by its estimation noise s - p (1 - s^2 / p^2), 0 where
    |p| <= s - with s half the robust spread of the even and the odd pixels' medians' difference (the gain's own
    noise: a factor at that level, applied to every line, would add as much pattern as a few strong lines take away);
    1 for a line without good pixels or without enough valid neighbours. A gain repeated 2 x 2 (_repeated_2x2) has its
    even and odd pixels in pairs of the same value: its halves are the even and the odd pairs (the gain file's own
    even and odd pixels) - pixel by pixel their difference is 0 and nothing was shrunk."""
    g = np.asarray(g, np.float32)
    if defects is None:
        defects = gain_defects(g).cpu().numpy()
    x = np.where(defects | ~np.isfinite(g) | (g <= 0), np.nan, g)
    rep = _repeated_2x2(g)
    out = []
    for axis in (0, 1):
        n = x.shape[axis]
        parts = [slice(k, None, 2) for k in (0, 1)] if not rep else [np.arange(n) // 2 % 2 == k for k in (0, 1)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # (a line of defects only: its median is NaN)
            m = np.nanmedian(x, axis=axis)
            half = [np.nanmedian(x[q] if axis == 0 else x[:, q], axis=axis) for q in parts]
        ok = np.isfinite(m) & (m > 0)
        ref = _line_reference(m, ok)
        use = ok & np.isfinite(ref) & (ref > 0) & np.isfinite(half[0]) & np.isfinite(half[1])
        f = np.ones(m.shape, np.float32)
        if use.sum() > 2 * LINE_PROFILE_WIN:
            p = m[use] / ref[use] - 1
            d = (half[0] - half[1])[use] / ref[use]
            s = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / 2
            f[use] = 1 + p * np.clip(1 - s ** 2 / np.maximum(p ** 2, 1e-30), 0, None)
        out.append(f)
    return out[0], out[1]


def line_scores(g: np.ndarray, frames: np.ndarray, dev=None, defects: np.ndarray | None = None) -> dict:
    """Whether these frames show an oriented gain's column / row profile (line_profiles) and are flatter with it. Each
    line's mean over the good pixels (the movie's own hot / dead pixels, the gain's defects and a 16 px border left
    out; lines with less than half their pixels good are not judged) is taken relative to the running median of its
    valid neighbours (_line_reference). Shown: a matched filter - the profile's deviations p against the movie's line
    deviations m, z = -sum(p m) / (sd(m) sqrt(sum p^2)); sd(m) is the lines' whole spread (specimen and counting noise
    included), z divided by sqrt(1 + 2 sum_k r_m(k) r_p(k)) over lags 1 - 3 (neighbouring lines that move together
    are fewer independent ones); the profile comes from another exposure, so an unrelated profile scores about 0; a few
    strong lines (columns beside a defect) count as much as a weak pattern over the detector. Flatter: the frames dealt into three parts by frame number, the mean product of two
    parts' deviations (their counting noise is independent) with the profile less without it must drop (drop > 0: a
    profile at the wrong scale would not). Returns dict(columns, rows: z, or min(z, 0) when it does not drop; z_columns,
    z_rows, drop_columns, drop_rows (relative units^2), lines_columns, lines_rows)."""
    from . import gainest as ge
    dev = gpu.exact_device(dev if dev is not None else gpu.default())
    shape = tuple(np.shape(frames)[-2:])
    if defects is None:
        defects = gain_defects(np.asarray(g, np.float32)).cpu().numpy()
    hot, _ = frame_defects(frames, None, dev)
    good = (~hot & ge.interior(shape, dev=dev)).cpu().numpy() & ~defects
    fc, fr = line_profiles(g, defects)
    parts = [np.asarray(frames[i::3]).sum(0, dtype=np.float64) * good for i in range(3)]   # (no float copy of frames)
    out = {}
    for key, axis, f in (("columns", 0, fc), ("rows", 1, fr)):
        w = good.sum(axis).astype(np.float64)
        support = w > 0.5 * good.shape[axis]             # (one support for every reference: raw and with the profile
        valid = support.copy()                           # judged against the same neighbours)
        z = drop = 0.0
        devs = {}
        for which, prof in (("raw", np.ones_like(f, np.float64)), ("with", f.astype(np.float64))):
            d = []
            for s in [sum(parts)] + parts:
                c = s.sum(axis) / np.maximum(w, 1) * prof
                ref = _line_reference(c, support)
                ok = support & np.isfinite(ref) & (ref > 0)
                valid &= ok
                d.append(np.where(ok, c / np.where(ok, ref, 1.0) - 1, 0.0))
            devs[which] = d
        keep = valid
        n = int(keep.sum())
        if n > 2 * LINE_PROFILE_WIN:
            m = devs["raw"][0][keep]
            pdev = (f.astype(np.float64) - 1)[keep]
            sp, sm = math.sqrt(float((pdev ** 2).sum())), float(m.std())
            z = -float((pdev * m).sum()) / (sm * sp) if sp > 0 and sm > 0 else 0.0
            z /= math.sqrt(max(1.0, 1 + 2 * sum(_lag_corr(m, k) * _lag_corr(pdev, k) for k in (1, 2, 3))))
            pair = {k: (v[1][keep] * v[2][keep] + v[1][keep] * v[3][keep] + v[2][keep] * v[3][keep]) / 3
                    for k, v in devs.items()}
            drop = float((pair["raw"] - pair["with"]).mean())
        out.update({key: z if drop > 0 else min(z, 0.0), f"z_{key}": z, f"drop_{key}": drop, f"lines_{key}": n})
    return out


def defects_only_gain(g: np.ndarray, model: int | None = None, columns: bool = False, rows: bool = False) -> np.ndarray:
    """A gain of ones with 0 at the defects gain_defects finds in g (an oriented gain at the frames' shape), times
    the gain's column and / or row profile (line_profiles) when asked: given to motion correction as the gain it
    multiplies nothing but those lines, and its 0 pixels are defects (frame_defects replaces them)."""
    g = np.asarray(g, np.float32)
    mask = gain_defects(g, model=GAIN_DEFECT_MODEL if model is None else model).cpu().numpy()
    out = np.ones(g.shape, np.float32)
    if columns or rows:
        fc, fr = line_profiles(g, mask)
        if columns:
            out *= fc[None, :]
        if rows:
            out *= fr[:, None]
    out[mask] = 0.0
    return out


def defect_orientation(gain: np.ndarray, frames: np.ndarray, dev=None, model: int | None = None) -> dict:
    """Which orientation of the gain's defect map (gain_defects of each of the 8 orientations at the frames' size) these
    frames show, for a gain whose correction orient_gain did not apply. A defect of the detector is off in every movie,
    so the frame sum's squared relative deviation from its 33 px local mean (gainest.rel_dev, clipped at 8 robust sd;
    the movie's own hot / dead pixels and a 16 px border left out) is larger at the map's pixels than elsewhere: the
    excess over all judged pixels in standard errors (z, the pixels independent) for each orientation, and the lead -
    the best excess less the next distinct orientation's (masks that differ in under half the best one's pixels are
    one map: a map of whole columns as is and flipped in y), in sd of the difference (pixels in both maps cancel in
    it). Maps with fewer than DEFECT_ORIENT_MIN_PIXELS judged pixels are not judged. Returns dict(name, z, margin_z,
    runner_up, pixels (the best map's judged pixels), share (its defects over all pixels), reason (why none: no defect
    pixel, a map of more than DEFECT_ORIENT_MAX_SHARE of the pixels, the gain fits no orientation))."""
    from . import gainest as ge
    model = GAIN_DEFECT_MODEL if model is None else model
    dev = gpu.exact_device(dev if dev is not None else gpu.default())
    shape = tuple(np.shape(frames)[-2:])
    out = dict(name=None, z=0.0, margin_z=0.0, runner_up=None, pixels=0, share=0.0, reason="")
    hot, _, s = frame_defects(frames, None, dev, want_sum=True)
    good = torch.isfinite(s) & ~hot & ge.interior(shape, dev=dev)
    del hot
    d2 = _clipped(ge.rel_dev(s, good), good) ** 2
    del s
    n_all = int(good.sum())
    if n_all < ORIENT_MIN_PIXELS:
        return dict(out, reason=f"{n_all} pixels to judge on (< {ORIENT_MIN_PIXELS})")
    m_all = float(d2[good].mean())
    sd_all = float(d2[good].std())
    if not sd_all > 0:
        return dict(out, reason="the frame sum has no pixel-to-pixel variation to judge on")
    raw = np.nan_to_num(np.asarray(gain, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    found = []                                           # (excess, se, name, judged mask, defect share)
    for name in GAIN_ORIENT:
        g = oriented_gain(raw, name, shape)
        if g is None:
            continue
        D = gain_defects(torch.as_tensor(g, device=dev), model=model)
        share = float(D.float().mean())
        D &= good
        n = int(D.sum())
        if n < DEFECT_ORIENT_MIN_PIXELS:
            continue
        found.append((float(d2[D].mean()) - m_all, sd_all / math.sqrt(n), name, D, share))
    if not found:
        return dict(out, reason=f"fewer than {DEFECT_ORIENT_MIN_PIXELS} of the gain's defect pixels in the judged area in "
                                f"every orientation, or the gain fits no orientation")
    found.sort(key=lambda t: -(t[0] / t[1]))
    e1, se1, name, D1, share = found[0]
    if share > DEFECT_ORIENT_MAX_SHARE:
        return dict(out, share=share, reason=f"its defect map holds {100 * share:.2g} % of the pixels "
                                             f"(> {100 * DEFECT_ORIENT_MAX_SHARE:g} %)")
    n1 = int(D1.sum())
    margin, runner = float("inf"), None
    for e2, se2, name2, D2, _ in found[1:]:
        if int((D1 ^ D2).sum()) < 0.5 * n1:
            continue                                     # (the same map: not a competitor)
        n2, n12 = int(D2.sum()), int((D1 & D2).sum())    # (shared pixels are in both means: they cancel in the
        var = se1 ** 2 + se2 ** 2 - 2 * sd_all ** 2 * n12 / (n1 * n2)     # difference's variance)
        lead = (e1 - e2) / math.sqrt(max(var, 1e-300))
        if lead < margin:
            margin, runner = lead, name2
    return dict(out, name=name, z=e1 / se1, margin_z=margin, runner_up=runner, pixels=n1, share=share)


def _first_line(e: BaseException) -> str:
    """The first line of an error's message, at most 120 characters ("" for none: an out-of-memory error may carry no
    message, and the log line that says it must not raise in its place)."""
    return ((str(e).strip().splitlines() or [""])[0])[:120]


def _defects_alone(gain, frames, dev, log):
    """(defects-only gain, its name, what was found and done) when the gain's defect map clearly matches these frames
    (defect_orientation: z >= ORIENT_Z and a lead >= ORIENT_MARGIN_Z), else (None, GAIN_UNMATCHED, why not). The
    caller says the result (orient_gain: one warning). Each of its two checks (the defect map, then the line profiles)
    that runs out of GPU memory is made on the CPU (the same statistics), said in the log."""
    def on_cpu_after_oom(check, what):
        return gpu.retry_on_oom(lambda: check(dev), lambda: check("cpu"),
                                on_oom=lambda e: log(f"[gain] the {what} check ran out of GPU memory "
                                                     f"({_first_line(e)}): judged on the CPU"),
                                catch=lambda e: gpu.is_gpu(dev) and gpu.is_oom(e))
    dc = on_cpu_after_oom(lambda d: defect_orientation(gain, frames, d), "defect map")
    if dc["name"] is None or dc["z"] < ORIENT_Z or dc["margin_z"] < ORIENT_MARGIN_Z:
        why = dc["reason"] or (f"best {dc['name']}: z {dc['z']:.1f}" + (f", lead z {dc['margin_z']:.1f}"
                                                                         if dc["runner_up"] else ""))
        return None, GAIN_UNMATCHED, f"its defect map does not clearly match them either ({why})"
    shape = tuple(np.shape(frames)[-2:])
    g = oriented_gain(gain, dc["name"], shape)
    ls = on_cpu_after_oom(lambda d: line_scores(g, frames, d), "line profile")
    cols, rows = ls["columns"] >= ORIENT_Z, ls["rows"] >= ORIENT_Z
    name = GAIN_DEFECTS_ONLY + (" + columns" if cols else "") + (" + rows" if rows else "") + " " + dc["name"]
    lines = " and ".join(k for k, on in (("column", cols), ("row", rows)) if on)
    said = (f"its defect map matches these movies ({dc['name']}: {dc['pixels']:,} pixels, z {dc['z']:.1f}"
            + (f", lead z {dc['margin_z']:.1f} over {dc['runner_up']}" if dc["runner_up"] else "")
            + f"; line profiles z {ls['columns']:.1f} columns, {ls['rows']:.1f} rows), so those pixels are replaced in "
            + "every frame and " + (f"the frames are multiplied by the gain's {lines} profile only" if lines else
                                    "nothing else of the gain is applied"))
    return oriented_gain(gain, name, shape), name, said


def gain_orient_model(params: dict) -> int:
    """The orientation rule a job uses: the one it stored when made (gain_orient_model), else model 1."""
    return int(params.get("gain_orient_model") or 1)


GAIN_DEFECT_MODEL = 2       # which gain defects motion correction replaces (a MotionCtf / TomoMotionCtf job stores it
                            # when made: gain_defect_model; jobs without it keep model 1): 1 the pixel rule alone,
                            # 2 also defect lines (_gain_lines). EMPIAR-10345's K2 gain: rows 1036 / 1037 /
                            # 1040 / 1041 at x0.63 / x2.5 over the left ~5,000 px - ~40 % of each row off by > 30 %, under
                            # the pixel rule's 20 sd (x4.8 on that gain) and next to each other, so a row's own neighbours
                            # in the 9 x 9 mean hid it: 2,726 pixels flagged, 0 lines; Blob Pick then picked a row of dots
                            # on that line in every micrograph. Model 2 replaces gain rows 1036 - 1041 (LINE_FILL); on 5
                            # of its movies the line's row mean (x < 2,500 px, robust z against the other rows, local
                            # median removed) went from 34 - 77 to 0.9 - 3.0 (other rows' largest 3.5 - 5.1 both ways)


def gain_defect_model(params: dict) -> int:
    """The gain defect rule a job uses: the one it stored when made (gain_defect_model), else model 1."""
    return int(params.get("gain_defect_model") or 1)


def _clipped(d: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """d on ok, clipped at gainest.CLIP_SD robust sd (a hot pixel, a near-dead pixel's huge inverted gain), 0 elsewhere."""
    from . import gainest as ge
    s = ge._robust_sd(d[ok]) if bool(ok.any()) else 0.0
    out = torch.where(ok, d, torch.zeros_like(d))
    return out.clamp(-ge.CLIP_SD * s, ge.CLIP_SD * s) if s > 0 else out


def _cov(a: torch.Tensor, b: torch.Tensor, keep: torch.Tensor) -> float:
    n = float(keep.sum())
    if n < 2:
        return 0.0
    a, b = a[keep], b[keep]
    return float((a * b).sum() / n - (a.sum() / n) * (b.sum() / n))


def orientation_scores(gain: np.ndarray, frames: np.ndarray, dev=None) -> dict:
    """Which of the gain's 16 orientations (GAIN_ORIENT, each also inverted, at the frames' size: _gain_to_shape)
    to apply to these frames, and whether to apply it. The frames are dealt into three parts by frame number (i mod
    3: C, V1, V2). Chosen on C: a gain that multiplies the frames flat is the reciprocal of the detector's
    sensitivity, so with dC the part's relative deviation from its 33 px local mean and dG the gain's (gainest.rel_dev;
    both clipped at 8 robust sd; the movie's hot / dead pixels - frame_defects - and a 16 px border left out) the
    orientation with the largest -cov(dG, dC). Judged on V1 and V2, which the choice did not see: their counting
    noise is independent, so cov(dV1, dV2) is the movie's fixed pattern (with the specimen, the same with or without
    the gain) and cov(d(V1 G), d(V2 G)) what is left of it after the gain; drop = their difference, the fixed-pattern
    variance the gain takes away - the part it describes less its own (estimation noise, defects, a pattern the movies
    do not have), exactly, not to first order. Its sd from the per-pixel products (the noise of each pixel independent;
    checked against a jackknife over the judged frames on real movies: _mean_se): z = drop / sd. The lead: the same
    for every distinct orientation (orientations whose gains differ by < ORIENT_SAME of the best one's variance are the
    same correction and skipped), the two drops' difference in sd of the per-pixel difference; the smallest is the
    lead (margin_z, runner_up; all in leads). A periodic or block pattern is judged by what its correction does, not
    by a null for its structure: a gain whose cells or blocks match the movie's lowers the pattern and is applied, one
    that does not raises it and is not (a shifted-gain null accepted unrelated 2 x 2 cell / 2 x 8 block
    gains that raised the pattern 4.3 -> 11.3 % and refused a true checkerboard gain, every shift keeping its phase).
    The specimen and the counting noise are independent of the gain: they add nothing to the expected drop, they set
    its spread. Fewer than 3 frames or ORIENT_MIN_PIXELS pixels: not judged. Returns dict(scores = [(name, C score)]
    best first, z, margin_z, runner_up, leads, drop and before (fixed-pattern variance taken away / without the gain,
    relative units^2), pixels, shape, reason (why not judged, or "": also no pixel where the gain is positive))."""
    from . import gainest as ge
    dev = gpu.exact_device(dev if dev is not None else gpu.default())    # (float64 statistics: the CPU for MPS)
    shape = tuple(np.shape(frames)[-2:])
    out = dict(scores=[], z=0.0, margin_z=0.0, runner_up=None, drop=0.0, before=0.0, pixels=0, shape=shape, reason="")
    if len(frames) < 3:
        return dict(out, reason=f"{len(frames)} frame(s): too few to choose on some and judge on others")
    hot, _, s = frame_defects(frames, None, dev, want_sum=True)
    good = torch.isfinite(s) & ~hot & ge.interior(shape, dev=dev)
    del hot, s
    n_good = int(good.sum())
    if n_good < ORIENT_MIN_PIXELS:
        return dict(out, pixels=n_good, reason=f"{n_good} pixels to judge on (< {ORIENT_MIN_PIXELS})")
    S = {k: _frame_sum(frames[k::3], dev) for k in range(3)}         # 0: choose (C), 1 / 2: judge (V1, V2)
    dC = _clipped(ge.rel_dev(S.pop(0), good), good)                   # (each map freed once used: ORIENT_BYTES_PER_PX)
    S[1], S[2] = S[1].to(torch.float64), S[2].to(torch.float64)       # (held_out_products' cast, made once)
    raw = np.nan_to_num(np.asarray(gain, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    bases = {}                                           # the gain and its inverse, each made once (oriented_gain)

    def oriented(name):                                  # (G on the device, G > 0 pixels, clipped dG); None: no fit
        g = oriented_gain(raw, name, shape, bases)
        if g is None:
            return None
        G = torch.as_tensor(g, device=dev)
        ok = good & (G > 0)
        return G, ok, _clipped(ge.rel_dev(G, ok), ok)

    scores = []
    for inv in ("", ", inverted"):
        for name in GAIN_ORIENT:
            o = oriented(name + inv)
            if o is not None:
                scores.append((name + inv, -_cov(o[2], dC, o[1])))
            del o
    del dC
    if not scores:
        return dict(out, reason="the gain fits the frames in no orientation")
    scores.sort(key=lambda t: -t[1])

    def products(G, ok, before=True):
        return held_out_products(S[1], S[2], G, ok, before=before)

    G1, ok1, d1 = oriented(scores[0][0])
    if int(ok1.sum()) < ORIENT_MIN_PIXELS:
        return dict(out, scores=scores, pixels=int(ok1.sum()),
                    reason=f"{int(ok1.sum())} pixels where the gain is positive (< {ORIENT_MIN_PIXELS})")
    pb, pa = products(G1, ok1)
    q = torch.where(ok1, pb - pa, torch.zeros_like(pb))
    drop, sd = _mean_se(q, ok1)
    before = float(pb[ok1].mean())
    del pb, q
    z = drop / sd if sd > 0 else 0.0
    v1 = _cov(d1, d1, ok1)
    margin, runner, leads = float("inf"), None, {}
    for name, _ in scores[1:]:                           # every distinct orientation, judged on V1 / V2: the lead
        G2, ok2, d2 = oriented(name)                     # is over the closest of them
        keep = ok1 & ok2
        diff = torch.where(keep, d1 - d2, torch.zeros_like(d1))
        if _cov(diff, diff, keep) < ORIENT_SAME * v1:
            continue                                     # (the same correction as the best: not a competitor)
        _, pa2 = products(G2, keep, before=False)        # (the products without the gain are not used here)
        # the best's products on keep: the ones above when keep is ok1 (a gain positive wherever the best one is -
        # every orientation of a gain without defect pixels), the same numbers; made again otherwise
        pa1 = pa if torch.equal(keep, ok1) else products(G1, keep, before=False)[1]
        w = torch.where(keep, pa2 - pa1, torch.zeros_like(pa1))   # what it leaves beyond what the best leaves
        m, sw = _mean_se(w, keep)
        leads[name] = m / sw if sw > 0 else 0.0
        if leads[name] < margin:
            margin, runner = leads[name], name
        del G2, ok2, d2, keep, diff, pa2, pa1, w
    return dict(out, scores=scores, z=z, margin_z=margin, runner_up=runner, drop=drop, before=before, pixels=n_good,
                leads=leads)


def held_out_products(S1: torch.Tensor, S2: torch.Tensor, G: torch.Tensor, ok: torch.Tensor, before: bool = True):
    """Per-pixel centred products of the judged parts' deviations (orientation_scores): (dV1 dV2, d(V1 G) d(V2 G))
    on ok, float64; their means are the fixed pattern without / with the gain G. before False: (None, d(V1 G) d(V2 G))
    - the products without the gain (two of the four local means) are not made."""
    from . import gainest as ge

    def dev_of(x):
        d = _clipped(ge.rel_dev(x, ok), ok)
        return d - d[ok].mean()
    if not G.dtype.is_floating_point:
        G = G.to(torch.float64)
    S1, S2 = S1.to(torch.float64), S2.to(torch.float64)    # (S1 * G is float64 either way: no float64 copy of G kept)
    pb = None
    if before:
        b1, b2 = dev_of(S1), dev_of(S2)
        pb = b1 * b2
        del b1, b2
    a1, a2 = dev_of(S1 * G), dev_of(S2 * G)
    return pb, a1 * a2


def _mean_se(qmap: torch.Tensor, keep: torch.Tensor) -> tuple[float, float]:
    """(mean of qmap over keep, its standard error with each pixel's products independent), float64. Measured on the
    nine benchmark sets (records/benchmarks/gain-estimate.md part 3): a jackknife over the judged frames
    gives median 1.07 x this (0.77 - 1.49 for 80 % of 162 movies / windows / controls; K3 super-resolution 1.3 - 1.5:
    neighbouring sub-pixels share counts) and moved no full-dose decision; tile means give up to 7 x, but that is how
    the gain's effect varies over the detector, not noise of this movie's drop."""
    k = keep.to(torch.float64)
    n = float(k.sum())
    if n < 2:
        return 0.0, 0.0
    x = qmap.to(torch.float64) * k
    mean = float(x.sum()) / n
    return mean, math.sqrt(max(float(((x - mean * k) ** 2).sum()) / (n - 1), 0.0) / n)


def _orient_flatness(gain: np.ndarray, frames: np.ndarray, log=print):
    """Model 1 (older jobs keep it): the orientation (of 8 flips / rotations with the frame's shape,
    each also inverted) that makes the frame sum flattest; (gain, name). Fails where near-dead pixels dominate the
    roughness (EMPIAR-10568's EER gain: a different wrong pick per movie; records/benchmarks/gain-estimate.md part 3)."""
    dev = gpu.default()
    s = _frame_sum(frames, dev)
    best = None
    for inv in (False, True):
        base = _inverted(np.asarray(gain, np.float32)) if inv else gain
        for name, f in GAIN_ORIENT.items():
            g = _gain_to_shape(np.asarray(f(base)), s.shape)
            if g is None:
                continue
            g = np.array(g, dtype=np.float32)                             # a writable, contiguous copy
            gt = torch.as_tensor(g, device=dev)
            ok = (torch.isfinite(gt) & (gt > 0))[16:-16, 16:-16]
            x = (s * gt.nan_to_num(0.0))[16:-16, 16:-16]
            x = torch.where(ok, x, x[ok].mean())
            rough = float(((x[1:, :] - x[:-1, :]).pow(2).mean() + (x[:, 1:] - x[:, :-1]).pow(2).mean()) / x.mean() ** 2)
            if best is None or rough < best[0]:
                best = (rough, name + (", inverted" if inv else ""), g)
    if best is None:
        raise ValueError(f"gain reference {gain.shape} does not fit the frames {tuple(s.shape)} (as is, rotated, "
                         f"at half or twice the size)")
    x = s[16:-16, 16:-16]
    plain = float(((x[1:, :] - x[:-1, :]).pow(2).mean() + (x[:, 1:] - x[:, :-1]).pow(2).mean()) / x.mean() ** 2)
    if best[0] > plain:              # every orientation adds pattern: not this detector's gain, or frames gain-corrected
        log(f"[gain] warning: the frames are smoother without this gain reference (roughness {plain:.3g}) than with it "
            f"in any orientation (best {best[1]}: {best[0]:.3g}): it is probably not these movies' gain, or the frames "
            f"are gain-corrected already - consider leaving the gain out")
    log(f"[gain] orientation: {best[1]}")
    return best[2], best[1]


ORIENT_BYTES_PER_PX = 160        # orientation_scores' device memory per frame pixel at its peak (its float64 maps: the
# parts' sums, local means, deviations and products of two orientations at once). Measured on a K2
# super-resolution movie (7676 x 7420, 38 frames, RTX 2080 Ti): peak 133 B/px (7.6 GB; 169 before the maps were freed
# once used), + 20 %; the same scores on the CPU take ~5 min there instead of ~20 s.


def _orient_device(shape, log=print):
    """Where orientation_scores works: the default device, or the CPU (same float64 statistics, slower) when the GPU
    memory this process may use holds less than its peak (ORIENT_BYTES_PER_PX per frame pixel) or in low_memory mode.
    A super-resolution movie of 7676 x 7420 px needs ~8 GB: a third of a 24 GB card (a Live session's share) ran out
    of memory there."""
    dev = gpu.exact_device(gpu.default())
    if not gpu.is_gpu(dev):
        return dev
    need = ORIENT_BYTES_PER_PX * int(shape[0]) * int(shape[1])
    have = _usable(dev)
    if low_memory() or need > have:
        log("[gain] the orientation check is made on the CPU: " + ("low-memory mode after an out-of-memory error"
            if low_memory() else f"it needs ~{need / 1e9:.1f} GB of GPU memory, {have / 1e9:.1f} GB are available"))
        return torch.device("cpu")
    return dev


def orient_gain(gain: np.ndarray, frames: np.ndarray, log=print, return_name: bool = False,
                model: int = GAIN_ORIENT_MODEL):
    """The orientation of the gain reference (of 8 flips / rotations with the frame's shape, each also inverted; a gain
    at half or twice the frame size repeated / binned 2 x 2 first) for these frames: a mis-oriented gain imprints its
    pattern instead of removing it, and so does a gain that should have divided the frames (EER: RELION 5 multiplies
    by a .gain file, divides by other ones; which one a file is, is not stored in it). model 2 (GAIN_ORIENT_MODEL):
    orientation_scores - chosen on a third of the frames, applied only when it takes fixed pattern away on the other
    two thirds (z >= ORIENT_Z) clearly more than the next distinct orientation would (lead >= ORIENT_MARGIN_Z). Otherwise
    the gain's pixel correction is not applied (another detector's gain, frames gain-corrected already, a gain that adds
    more pattern of its own than it removes, a pattern too weak to see in one movie) and one warning says what is done
    instead: when the gain's defect map alone clearly matches the frames (_defects_alone), a gain of ones with 0 at
    those defects, times the gain's column / row profile where the frames show it (line_scores), and its
    GAIN_DEFECTS_ONLY name ("unmatched, defects[ + columns][ + rows] <orientation>"); else (None, GAIN_UNMATCHED).
    Frames too small to judge (ORIENT_MIN_PIXELS): (None, GAIN_UNMATCHED), warned. model 1: _orient_flatness (older
    jobs)."""
    if int(model) < 2:
        g, name = _orient_flatness(gain, frames, log)
        return (g, name) if return_name else g
    dev = _orient_device(np.shape(frames)[-2:], log)
    # out of GPU memory (an estimate short of the need, memory another process took): judged on the CPU, after the
    # except block (gpu.retry_on_oom: the failed attempt's tensors are gone by then)
    sc = gpu.retry_on_oom(lambda: orientation_scores(gain, frames, dev), lambda: orientation_scores(gain, frames, "cpu"),
                          on_oom=lambda e: log(f"[gain] the orientation check ran out of GPU memory "
                                               f"({_first_line(e)}): judged on the CPU"),
                          catch=lambda e: gpu.is_gpu(dev) and gpu.is_oom(e))
    if sc["reason"] == "the gain fits the frames in no orientation":
        raise ValueError(f"gain reference {np.shape(gain)} does not fit the frames {sc['shape']} (as is, rotated, "
                         f"at half or twice the size)")
    if sc["reason"]:
        log(f"[gain] warning: the gain reference's orientation cannot be judged on these frames ({sc['reason']}): "
            f"the gain is not applied")
        return (None, GAIN_UNMATCHED) if return_name else None
    name, z, m = sc["scores"][0][0], sc["z"], sc["margin_z"]
    how = (f"fixed pattern {100 * math.copysign(math.sqrt(abs(sc['drop'])), sc['drop']):.2g} % rms taken away, "
           f"z {z:.1f}" + (f"; next distinct {sc['runner_up']}, lead z {m:.1f}" if sc["runner_up"] else
                           "; every other orientation the same correction or none"))
    if z < ORIENT_Z or m < ORIENT_MARGIN_Z:
        refused = (f"no orientation of the gain reference clearly describes these movies' fixed pattern (best {name}: "
                   f"{how}; needs z >= {ORIENT_Z:g} and a lead >= {ORIENT_MARGIN_Z:g})")
        g, name, said = _defects_alone(gain, frames, dev, log)
        if g is None:
            log(f"[gain] warning: {refused}, and {said}: the gain is not applied. It is probably not these movies' "
                f"gain, or the frames are gain-corrected already - check the gain file, leave it out, or set the gain "
                f"to estimate")
        else:
            log(f"[gain] warning: {refused}: the gain's pixel correction is not applied, but {said}. Check that the "
                f"gain file belongs to these movies, leave it out, or set the gain to estimate")
        return (g, name) if return_name else g
    log(f"[gain] orientation: {name} ({how})")
    g = oriented_gain(gain, name, sc["shape"])
    return (g, name) if return_name else g


# --------------------------------------------------------------------------------------- Fourier helpers
def crop_half(ft: torch.Tensor, ny: int, nx: int) -> torch.Tensor:
    """Crop rfft2 spectra (..., NY, NX//2+1) to (..., ny, nx//2+1): exact Fourier downsampling (norm='forward'). Rows
    0 .. (ny - 1) // 2 and the last ny // 2 (an odd ny keeps its middle row)."""
    hp, hn = (ny + 1) // 2, ny // 2
    parts = [ft[..., :hp, : nx // 2 + 1]] + ([ft[..., -hn:, : nx // 2 + 1]] if hn else [])
    return torch.cat(parts, -2)


def _grid(ny: int, nx: int, apix: float, dev):
    """Frequencies (1/A) of an rfft2 grid: ky (ny, 1), kx (1, nx//2+1)."""
    ky = torch.fft.fftfreq(ny, d=apix, device=dev)[:, None]
    kx = torch.fft.rfftfreq(nx, d=apix, device=dev)[None, :]
    return ky, kx


def _shift_factors(ky, kx, sy, sx):
    """The phase ramp that moves an image by (+sx, +sy) A as its row and column factors: (n, ny, 1) and
    (n, 1, nx//2+1) complex, whose product is the ramp."""
    return (torch.exp(-2j * math.pi * (ky[None] * sy[:, None, None])),
            torch.exp(-2j * math.pi * (kx[None] * sx[:, None, None])))


def _shift_phase(ky, kx, sy, sx):
    """Phase ramp that moves an image by (+sx, +sy) A: (n, ky, kx). The product of its row and column factors
    (_shift_factors): two exponentials of n ny and n (nx//2+1) values and one product over the grid, where the sum of
    the two arguments, its scaling and its exponential were three passes over the grid (the same ramp to float32
    rounding)."""
    ey, ex = _shift_factors(ky, kx, sy, sx)
    return ey * ex


# ----------------------------------------------------------------------------------------- motion
@dataclass
class Micrograph:
    sum: torch.Tensor           # aligned sum, no dose weighting (for CTF estimation), (ny, nx), A/px = apix
    sum_dw: torch.Tensor        # aligned, dose-weighted sum (for particles)
    apix: float
    shifts: np.ndarray          # (frames, 2) shift (x, y) in A applied to each frame
    halves: tuple = ()          # dose-weighted sums of the even and of the odd frames: their FRC measures the
                                # aligned signal with independent noise (an alignment quality check)
    local: dict | None = None   # local motion: fit rms, patch centres, measured and modelled patch shifts (A)
    dose_per_frame: float = 0.0
    frames_ft: torch.Tensor | None = None   # keep_frames: gain-corrected, binned frame spectra (n, ny, nx//2+1)
    model: "MotionModel | None" = None      # local motion model (frame shift at a position = shifts + model)
    exposure: float | None = None           # counts per A^2 recorded (exposure(); set by the MotionCtf pipeline)
    regions: object = None                  # regions.RegionMap of sum_dw (MotionCtf junk_mask; set by the pipeline)
    memory: dict | None = None              # motion_correct's memory plan (_motion_plan): where the frame stack was kept


# The exposure model of MotionCtf jobs: 2 = the beta^2 scaling below, 1 = 0.8 below 250 kV. A job
# records the one it was made with (params dose_model; none = 1: an older job) and keeps it when it is resumed or goes
# on in a live session - otherwise one job held 120 kV micrographs weighted two ways (critical exposure 0.8 -> 0.571)
DOSE_MODEL = 2
EXPOSURE_MODEL = 2              # MotionCtf exposure_e_a2: 2 = counts per A^2 of the movie's pixel (a binned micrograph
                                # keeps the mean per pixel, so its own pixel gave bin^2 too little: 2.5 for 10 e/A^2 at
                                # bin 2); none = 1, kept for jobs made before it (their relative ice
                                # thickness is a ratio within the job: the same either way)


def exposure_voltage_factor(kv: float, model: int = DOSE_MODEL) -> float:
    """Critical exposure at kv relative to 300 kV. Grant & Grigorieff (2015) measured Ne(k) at 300 kV and expect it
    1.25 x lower at 200 kV (after Yalcin et al. 2006: damage follows the inelastic cross-section, ~ 1 / beta^2). That
    scaling computed for any voltage: beta^2(kv) / beta^2(300), beta^2 = 1 - 1 / (1 + kv / 511)^2 - exactly 1 at
    300 kV (RELION-exact), 0.802 at 200 (their 1 / 1.25 = 0.8; RELION / MotionCor2 0.8), 0.571 at 120, 0.498 at 100
    (RELION 0.64). Model 1 (dose_model): 0.8 for every voltage below 250 kV."""
    kv = float(kv or 300.0)
    if int(model or 1) < 2:                      # the first model (jobs made by earlier versions)
        return 0.8 if kv < 250 else 1.0
    if abs(kv - 300.0) < 1e-6 or kv <= 0:
        return 1.0

    def beta2(v):
        return 1.0 - 1.0 / (1.0 + v / 510.999) ** 2
    return beta2(kv) / beta2(300.0)


def dose_weights(n: int, dose_per_frame: float, k: torch.Tensor, pre_dose: float = 0.0,
                 kv: float = 300.0, frames: range | None = None, model: int = DOSE_MODEL) -> torch.Tensor:
    """Grant & Grigorieff (2015) exposure filter per frame, (n, *k.shape), scaled so that sum_i w_i^2 = n at
    every frequency (the dose-weighted sum keeps the noise level of a plain sum). The critical exposure was measured
    at 300 kV; other voltages scale it by exposure_voltage_factor (0.802 at 200 kV). frames: only these frames
    (len(frames), *k.shape), normalised over all n (for full-size micrographs, where all n at once is half a frame
    stack)."""
    ne = 0.245 * k.clamp_min(1e-4).pow(-1.665) + 2.81                 # critical exposure (e/A^2) at 300 kV
    f = exposure_voltage_factor(kv, model)
    if f != 1.0:
        ne = f * ne
    if n < 1 or not math.isfinite(dose_per_frame) or dose_per_frame < 0:
        raise ValueError("dose weights need at least one frame and a finite, non-negative dose per frame")
    # The pre-exposure and half-frame dose multiply every weight at a frequency by the same number, which
    # cancels in the noise normalisation. Remove it before exponentiating to avoid underflow at large pre-dose.
    # sum q_i^2 is a geometric series: calculating it once per requested chunk would take n full-image
    # exponentials, making a pair-at-a-time sum quadratic in the movie's frame count.
    a = dose_per_frame / ne
    den = -torch.expm1(-a)
    q2 = torch.where(a > 0, -torch.expm1(-n * a) / den.clamp_min(torch.finfo(a.dtype).tiny),
                     torch.full_like(a, n))
    del ne, den
    ids = torch.arange(n, device=k.device, dtype=torch.float32)
    if frames is not None:
        ids = ids[list(frames)]
    q = torch.exp(-ids.view(-1, *[1] * k.dim()) * a[None] / 2)
    return q * torch.sqrt(n / q2)[None]


def _peak(cc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sub-pixel peak (dy, dx) of fftshifted correlation maps (n, h, w), relative to the centre (parabola fit)."""
    n, h, w = cc.shape
    i = cc.reshape(n, -1).argmax(1)
    y, x = i // w, i % w
    y, x = y.clamp(1, h - 2), x.clamp(1, w - 2)
    ar = torch.arange(n, device=cc.device)
    c0 = cc[ar, y, x]

    def para(m, p):
        d = m - 2 * c0 + p
        return torch.where(d.abs() > 1e-12, 0.5 * (m - p) / d, torch.zeros_like(d)).clamp(-1, 1)
    oy = para(cc[ar, y - 1, x], cc[ar, y + 1, x])
    ox = para(cc[ar, y, x - 1], cc[ar, y, x + 1])
    return (y.float() + oy - h // 2), (x.float() + ox - w // 2)


def align_bytes(n: int, ny: int, nx: int, group: int = 1, chunk: int = 8) -> int:
    """Working memory (bytes) of align_frames on `group` batch entries (patches) of n spectra (ny, nx//2+1), the input
    itself not counted: the shifted copy, one chunk of phase ramps, the sum, the chunk's products, correlations
    and their shifted copies."""
    e = ny * (nx // 2 + 1) * 8
    return int(group * e * (n + 1 + chunk * 6))


def align_frames(F: torch.Tensor, apix: float, bfactor: float = 1500.0, n_iter: int = 10,
                 max_shift_a: float = 150.0, chunk: int = 8, bfactor_final: float = 1.0, group: int | None = None,
                 device=None) -> torch.Tensor:
    """Rigid shift (x, y) in A per frame that aligns frame spectra F (n, ny, nx//2+1) to the sum of the other
    frames (leave-one-out, so a frame's own noise does not pull it to zero shift). Correlations are B-factor
    filtered (low-pass) and searched within max_shift_a of the current shift. F may carry a batch dimension
    (B, n, ny, nx//2+1), e.g. all patches of a micrograph at once: shifts (B, n, 2), one GPU pass for all.
    bfactor_final < 1: the B-factor steps down over the first iterations to bfactor x bfactor_final (B, sqrt(B B_f),
    B_f, then B_f until the shifts settle).
    group: batch entries aligned together (default all; motion_correct's memory plan, _motion_plan, gives fewer when
    all do not fit beside the frame stack); every iteration still covers all of them and the stop test is over all,
    so each batch entry gets the same iterations either way. device: where the work runs (default F's: F may stay in
    host memory, each group's spectra then go to the device once per iteration)."""
    single = F.dim() == 3
    if single:
        F = F[None]
    B, n, ny, nh = F.shape
    nx = 2 * (nh - 1)
    dev = F.device if device is None else torch.device(device)
    g = B if not group else max(1, min(B, int(group)))
    ky, kx = _grid(ny, nx, apix, dev)
    k2 = ky ** 2 + kx ** 2
    sched = [bfactor] if bfactor_final >= 1 else [bfactor, bfactor * math.sqrt(bfactor_final), bfactor * bfactor_final]
    sh = torch.zeros(B, n, 2, device=dev)                                # (x, y) A
    rad = int(min(ny, nx) // 2 - 2)
    lim = min(rad, int(max_shift_a / apix) + 2)
    win = torch.arange(-lim, lim + 1, device=dev)
    wy, wx = win % ny, win % nx
    for it in range(n_iter + len(sched) - 1):
        filt = torch.exp(-sched[min(it, len(sched) - 1)] * k2 / 4)
        upd = torch.zeros_like(sh)
        for b0 in range(0, B, g):
            b1 = min(B, b0 + g)
            Fg, Bg = F[b0:b1].to(dev), b1 - b0
            # the shifted spectra, one chunk of frames at a time (the phase ramps of one chunk, not of the whole stack
            # beside it and its shifted copy: the same products, element by element)
            Fs = torch.empty_like(Fg)
            for i in range(0, n, chunk):
                j = min(n, i + chunk)
                Fs[:, i:j] = Fg[:, i:j] * _shift_phase(ky, kx, sh[b0:b1, i:j, 1].reshape(-1),
                                                       sh[b0:b1, i:j, 0].reshape(-1)).view(Bg, j - i, ny, nh)
            del Fg
            tot = Fs.sum(1, keepdim=True)
            for i in range(0, n, chunk):
                fi = Fs[:, i:i + chunk]
                cc = torch.fft.irfft2((tot - fi) * fi.conj() * filt, s=(ny, nx))
                # the search window around zero shift, read straight from the unshifted maps (the values an fftshift
                # of every whole map put at the centre)
                c = cc[..., wy[:, None], wx[None, :]]
                k = c.shape[1]
                dy, dx = _peak(c.reshape(Bg * k, *c.shape[-2:]))
                upd[b0:b1, i:i + k, 0], upd[b0:b1, i:i + k, 1] = (dx * apix).view(Bg, k), (dy * apix).view(Bg, k)
            # (fi, cc and c are views of Fs: dropped too, or Fs lived on into the next iteration beside its successor)
            del Fs, tot, fi, cc, c
        sh = sh + upd
        sh = sh - sh.mean(1, keepdim=True)
        if it >= len(sched) - 1 and float(upd.abs().max()) < 0.05 * apix:
            break
    return sh[0] if single else sh


class MotionModel:
    """Smooth local motion (a polynomial in space and time, as in Zheng et al. 2017): the shift of the frame at time t (0..1) at position (x, y) (-1..1
    over the micrograph) is sum_ij c_ij * s_i(x, y) * t^j with s = 1, x, y, x^2, xy, y^2 and j = 0..3, per axis,
    fitted by least squares (two rounds, outliers beyond 3 MAD dropped) to shifts measured on patches."""
    SPACE = 6
    TIME = 4

    def __init__(self, xy: torch.Tensor, t: torch.Tensor, r: torch.Tensor):
        """xy (P, 2) patch centres in -1..1, t (n,) frame times in 0..1, r (P, n, 2) measured shifts (A)."""
        X = self._basis(xy, t).reshape(-1, self.SPACE * self.TIME)                   # (P*n, 24)
        y = r.reshape(-1, 2)
        keep = torch.ones(len(y), dtype=torch.bool, device=y.device)
        # float64 normal equations with a tiny ridge (solve_ex: no host sync), not float32 lstsq: the same answer on
        # the CPU and GPU, also when the basis is rank deficient (2 x 2 patches, patches dropped as outliers), where
        # the GPU's lstsq (gels) returned shifts of ~1e6 A and the CPU's (gelsy) another solution
        Xd, yd = _f64(X, y)
        for _ in range(2):
            w = keep.to(Xd.device).to(Xd.dtype)[:, None]      # (move first: MPS takes no float64 copy)
            G = Xd.T @ (Xd * w)
            G = G + torch.eye(len(G), dtype=G.dtype, device=G.device) * (1e-10 * G.diagonal().mean() + 1e-30)
            self.c = torch.linalg.solve_ex(G, Xd.T @ (yd * w))[0].to(y.device, torch.float32)   # (24, 2)
            res = (X @ self.c - y).norm(dim=1)
            mad = res[keep].median() * 1.4826 + 1e-6
            keep = res < 3 * mad + 0.5
        # the shifts are relative to the frame average (patch and whole-frame shifts have zero mean over the frames):
        # so is the model at every position, exactly. A fit without the dropped outliers has a small time-independent
        # part (a static warp of the micrograph; up to 0.8 A at the corners with 3 of 25 patches off in a test), which
        # the t^0 terms take out here. Anchoring at a frame instead (zero shift at t = 0) would change the convention
        # (RELION's: frame 1), moving positions by the drift
        mt = torch.stack([(t ** j).mean() for j in range(self.TIME)])                # (4,) frame means of t^j
        c = self.c.view(self.SPACE, self.TIME, 2)
        c[:, 0] -= (c * mt[None, :, None]).sum(1)
        self.rms = float((X[keep] @ self.c - y[keep]).pow(2).sum(1).mean().sqrt())
        self.n_used = int(keep.sum())

    def _basis(self, xy, t):
        x, y = xy[:, 0], xy[:, 1]
        sp = torch.stack([torch.ones_like(x), x, y, x * x, x * y, y * y], 1)          # (P, 6)
        tm = torch.stack([t ** j for j in range(self.TIME)], 1)                       # (n, 4)
        return sp[:, None, :, None] * tm[None, :, None, :]                            # (P, n, 6, 4)

    def __call__(self, xy: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Shifts (P, n, 2) at positions xy (P, 2) and times t (n,)."""
        return self._basis(xy, t).reshape(len(xy), len(t), -1) @ self.c


def patch_size(ny: int, nx: int, apix: float, grid: int = 5, align_apix: float = 2.6) -> tuple[int, int, int, int]:
    """(py, px, na, ma): a patch's size in the frames and its cropped spectrum's size (patch_shifts)."""
    py, px = (ny // grid) // 2 * 2, (nx // grid) // 2 * 2
    # never larger than the patch: crop_half cannot enlarge (columns clipped, so x shifts came out align_apix / apix of
    # the truth at pixels coarser than align_apix: 0.80 at 3.25 A/px; rows padded with copies, so y stayed right)
    na = min(py, max(64, int(round(py * apix / align_apix / 2)) * 2))
    ma = min(px, max(64, int(round(px * apix / align_apix / 2)) * 2))
    return py, px, na, ma


def patch_shifts(R, apix: float, grid: int = 5, align_apix: float = 2.6, bfactor: float = 500.0, shape=None,
                 bfactor_final: float = 1.0, group: int | None = None, store=None):
    """Residual shifts of globally aligned real-space frames on a grid x grid set of patches: (centres (P, 2) in
    -1..1 as (x, y), shifts (P, n, 2) in A). All patches are aligned in one batch. R: the frames (n, ny, nx), or a
    function i -> frame i (ny, nx) with shape = (n, ny, nx): frames made one at a time, so the aligned stack never
    has to be held (only the patches' cropped spectra are kept). group: patches aligned together (align_frames);
    store: where the patches' spectra are kept (default the frames' device; "cpu" when they do not fit on the GPU,
    each group then goes up once per iteration)."""
    n, ny, nx = R.shape if shape is None else shape
    frame = (lambda i: R[i]) if shape is None else R
    py, px, na, ma = patch_size(ny, nx, apix, grid, align_apix)
    cen = [((gx * px + px / 2) / nx * 2 - 1, (gy * py + py / 2) / ny * 2 - 1) for gy in range(grid) for gx in range(grid)]
    Fs = dev = None
    for i in range(n):
        r = frame(i)
        P = torch.stack([r[gy * py:(gy + 1) * py, gx * px:(gx + 1) * px] for gy in range(grid) for gx in range(grid)])
        f = crop_half(torch.fft.rfft2(P - P.mean((1, 2), keepdim=True), norm="forward"), na, ma)    # (P, na, ma/2+1)
        if Fs is None:
            dev = f.device
            Fs = torch.empty((len(P), n) + f.shape[1:], dtype=f.dtype, device=dev if store is None else store)
        Fs[:, i] = f
    del r, P, f                                      # (the last frame's patches: not held through the alignment)
    out = align_frames(Fs, apix * py / na, bfactor=bfactor, max_shift_a=40.0, bfactor_final=bfactor_final,
                       group=group, device=dev)
    # each axis its own pixel size (as motion_correct's real_bin branch): align_frames measured x in y's (apix py / na),
    # x's is apix px / ma - they differ by the two roundings (K3 0.83 A: 0.3 %; a 320 x 500 frame: x 0.64 of the truth)
    out = torch.cat([out[..., :1] * ((px / ma) / (py / na)), out[..., 1:]], -1)
    return torch.tensor(cen, device=dev), out


def _frames(F):
    """The unshifted frames (n, ny, nx) from their spectra F, one frame at a time (all at once, and reflect-padded as a
    second copy, held the spectra, the frames, the padded copy and the FFT workspace together: 5.7 GB for a 1.4 GB
    frame stack)."""
    n, ny, nh = F.shape
    nx = 2 * (nh - 1)
    R = torch.empty((n, ny, nx), device=F.device)
    for i in range(n):
        R[i] = torch.fft.irfft2(F[i], s=(ny, nx), norm="forward")
    return R


def _frames_over(F, device=None):
    """_frames(F) written over F's own memory: frame i goes into the storage of spectrum i (ny x (nx + 2) floats),
    which nothing needs once it is transformed - so the frames and the spectra are never held together (a second
    stack's worth of memory). Returns a (n, ny, nx) view with row stride nx + 2; F is used up. device: where the
    transforms run (F in host memory: each spectrum goes up, its frame comes back - the same numbers)."""
    n, ny, nh = F.shape
    nx = 2 * (nh - 1)
    dev = F.device if device is None else device
    Rr = torch.view_as_real(F.contiguous()).view(n, ny, 2 * nh)
    for i in range(n):
        Rr[i, :, :nx] = torch.fft.irfft2(F[i].to(dev), s=(ny, nx), norm="forward")
    return Rr[:, :, :nx]


def _reflect_index(n: int, before: int, after: int, dev) -> torch.Tensor:
    """Source index of every position of a reflect-padded axis (as torch's / numpy's 'reflect' padding: the edge not
    repeated), for pads of any length: folded as often as needed (a single fold gave negative / out-of-range indices
    when a pad exceeded n - 1: frames under ~396 px with 512 px tiles)."""
    i = torch.arange(-before, n + after, device=dev)
    if n < 2:
        return torch.zeros_like(i)
    p = 2 * (n - 1)
    i = i.abs() % p
    return torch.where(i > n - 1, p - i, i)


TILE_BATCH_ELEMS = 2 ** 26        # frame pixels per batch of tiles in _local_sums (~0.8 GB of spectra and frames)


TILE_BATCH_BYTES = 20             # _local_sums: device bytes per frame pixel of a batch (gathered tiles, their spectra,
                                  # phase ramps, FFT workspace), for sizing its batches and strips from free memory


def local_sums_bytes(n: int, ny: int, nx: int, tile: int = 512, elems: int = TILE_BATCH_ELEMS,
                     strip: bool = False) -> int:
    """Device memory (bytes) of _local_sums besides its frames: the four padded sums, one batch of tiles of ~elems
    frame pixels (at least one tile) and, with strip (frames in host memory), one strip of tile rows of every frame."""
    st = tile // 2
    Ny, Nx = ny + st + st + (-ny) % st, nx + st + st + (-nx) % st
    b = 4 * Ny * Nx * 4 + max(int(elems), n * tile * tile) * TILE_BATCH_BYTES
    return b + (n * tile * Nx * 4 if strip else 0)


def _local_sums(R, sh_g, model, w, apix, tile=512, pre_dose=0.0, kv=300.0, dose_model=DOSE_MODEL, device=None,
                elems: int = TILE_BATCH_ELEMS, stream: str = ""):
    """Aligned sums with local motion: overlapping tiles (half-tile steps, sin^2 weights that add up to 1), each
    frame of a tile shifted in Fourier space by the global shift plus the model at the tile centre. R: the unshifted
    frames (n, ny, nx); tiles reach past the edges into a reflected copy, read through an index map (no padded copy
    of the stack). Returns the plain sum, the dose-weighted sum and the dose-weighted sums of the even and the odd
    frames (ny, nx).
    device: where the work runs (default R's). elems: frame pixels per batch of tiles. stream: R is in host memory -
    "strip" copies each row of tiles of every frame to the device once (n x tile x width), "tiles" each batch's tiles
    (when a strip does not fit). The sums are the same numbers whichever way the tiles reach the device."""
    n, ny, nx = R.shape
    dev = R.device if device is None else torch.device(device)
    st = tile // 2
    pad_y, pad_x = st + (-ny) % st, st + (-nx) % st
    iy, ix = _reflect_index(ny, st, pad_y, dev), _reflect_index(nx, st, pad_x, dev)
    Ny, Nx = len(iy), len(ix)
    out = torch.zeros(4, Ny, Nx, device=dev)                                       # plain, dw, dw even, dw odd
    r = torch.arange(tile, device=dev, dtype=torch.float32)
    win1 = torch.sin(math.pi * (r + 0.5) / tile) ** 2
    win = win1[:, None] * win1[None, :]
    ky, kx = _grid(tile, tile, apix, dev)
    wt = dose_weights(n, w, torch.sqrt(ky ** 2 + kx ** 2), pre_dose, kv, model=dose_model)            # w = dose per frame here
    t = torch.linspace(0, 1, n, device=dev)
    ys, xs = list(range(0, Ny - tile + 1, st)), list(range(0, Nx - tile + 1, st))
    # the tiles of a row in batches (one rfft2 / irfft2 per batch, not per tile): ~TILE_BATCH_ELEMS frame pixels each
    nb = max(1, min(len(xs), int(elems // (n * tile * tile))))
    iy_h, ix_h = (iy.to(R.device), ix.to(R.device)) if stream else (iy, ix)
    loc = torch.arange(tile, device=dev)
    from . import splat
    fused = _TILE_FUSED["ok"] and os.environ.get("CELERIS_MOTION_FUSED", "1") != "0" and splat.enabled(out)
    for y0 in ys:
        cy = ((y0 - st + tile / 2) / ny) * 2 - 1
        ry = iy[y0:y0 + tile]
        S = R.index_select(1, iy_h[y0:y0 + tile]).to(dev) if stream == "strip" else None   # (n, tile, nx)
        for j0 in range(0, len(xs), nb):
            xb = xs[j0:j0 + nb]
            T = len(xb)
            cxy = torch.tensor([[((x0 - st + tile / 2) / nx) * 2 - 1, cy] for x0 in xb], device=dev)
            shf = sh_g[None] + model(cxy, t)                                          # (T, n, 2)
            cols = torch.stack([ix[x0:x0 + tile] for x0 in xb])                       # (T, tile)
            # the tiles frame-major, (n, T, tile, tile), as the gather lays them out (tile-major, a transposed view,
            # was copied once more for the transform)
            if S is not None:
                Rt = S[:, loc[None, :, None], cols[:, None, :]]
            elif stream:
                ch = torch.stack([ix_h[x0:x0 + tile] for x0 in xb])
                Rt = R[:, iy_h[y0:y0 + tile][None, :, None], ch[:, None, :]].to(dev)
            else:
                Rt = R[:, ry[None, :, None], cols[:, None, :]]
            shf = shf.transpose(0, 1)                                                 # (n, T, 2)
            ey, ex = _shift_factors(ky, kx, shf[..., 1].reshape(-1), shf[..., 0].reshape(-1))
            Ft = torch.fft.rfft2(Rt)
            del Rt
            acc = None
            if fused:                                # one kernel: every spectrum value read once (splat.tile_sums)
                try:
                    acc = splat.tile_sums(Ft, ey.view(n, T, tile), ex.view(n, T, -1), wt)
                except Exception as e:               # noqa: BLE001 - a build or launch error: the torch sums from here
                    if gpu.device_fault(e) or gpu.is_oom(e):     # (out of memory - Triton's is a RuntimeError "Triton
                        raise                                    # Error [CUDA]: out of memory" - goes to the caller's
                                                                 # memory plan, the kernel stays on)
                    fused = _TILE_FUSED["ok"] = False
                    gpu.kernel_fallback("motion correction's sums over a tile's frames (splat.tile_sums)", e)
            if acc is None:
                acc = _tile_sums(Ft, ey.view(n, T, tile, 1), ex.view(n, T, 1, -1), wt)
            del Ft, ey, ex
            img = torch.fft.irfft2(acc, s=(tile, tile)) * win
            for q, x0 in enumerate(xb):
                out[:, y0:y0 + tile, x0:x0 + tile] += img[q]
        S = None                                     # (freed before the next strip is copied)
    return out[:, st:st + ny, st:st + nx]


_TILE_FUSED = {"ok": True}        # False once splat.tile_sums failed to build or launch in this process (the torch sums)


def _tile_sums(Ft, ey, ex, wt):
    """_local_sums' sums over the frames of a batch of tiles: Ft (n, T, tile, tile//2+1) tile spectra (used up), ey /
    ex their ramps' row and column factors (broadcastable to Ft), wt (n, tile, tile//2+1) the dose weights.
    (T, 4, ...): the plain sum, the dose-weighted sum, and that of the even and of the odd frames. Products in place:
    one batch of spectra alive. splat.tile_sums is the same in one kernel."""
    Ft.mul_(ey).mul_(ex)
    s0 = Ft.sum(0)
    Fw = Ft.mul_(wt[:, None])                                                         # dose-weighted, in place
    return torch.stack([s0, Fw.sum(0), Fw[0::2].sum(0), Fw[1::2].sum(0)], 1)


def _dead_pixels(tot: torch.Tensor, hot: torch.Tensor, mu: float, win: int = 9) -> torch.Tensor:
    """Dead (or nearly dead) pixels and lines of a counting movie: far fewer counts over the movie than the Poisson
    spread of their neighbourhood allows (none where >= 20 are expected), so a dead column is found too. Judged
    against the local mean (win x win, hot pixels at the movie's median), not the movie's: a grid bar or the dark edge
    of the beam is a dark region, not a defect, and stays as it is."""
    t = torch.where(hot, torch.full_like(tot, mu), tot)
    loc = torch.nn.functional.avg_pool2d(t[None, None], win, stride=1, padding=win // 2,
                                         count_include_pad=False)[0, 0]
    return (loc >= 20) & (tot <= (loc - 10 * loc.sqrt()).clamp_min(0))


OVERDISPERSED = 1.5                # frame_defects: robust spread over sqrt(median) from which integers are not plain counts
MAX_DEFECT_SHARE = 1e-3            # ... and the share of pixels the Poisson rule may call defects on such an image
ABSURD_Z = 1e4                     # frame_defects: a movie-sum pixel this many robust spreads (at least sqrt(median), so
                                   # sparse counts too) from the median is a defect before any other rule


def frame_defects(frames: np.ndarray, gain, dev, want_sum: bool = False, gain_model: int = GAIN_DEFECT_MODEL):
    """(defect mask (NY, NX) bool, gain on dev or None) of a movie: hot pixels (far more counts over the movie than
    the Poisson spread allows), dead pixels / lines (_dead_pixels) and the gain's defects (gain_defects: 0 / non-finite
    pixels and outliers against their neighbourhood) in one mask. The frames' values there become the mean of the good
    pixels (motion_correct, and Polish rebuilding its frames). want_sum: also the raw frame sum it judged (float32 on
    dev; the fixed-pattern check and the gain estimate read it, gainest.py). gain_model: the gain defect rule
    (gain_defect_model of the job whose movies these are)."""
    n, NY, NX = frames.shape
    kept = _gain_on(gain, dev, gain_model)           # (the job's gain: on the device and judged once, not per movie)
    g = None if gain is None or kept is not None else _gain_tensor(gain, dev)
    tot = torch.zeros(NY, NX, device=dev)
    for i in range(n):
        tot += torch.as_tensor(frames[i], dtype=torch.float32, device=dev)
    # robust statistics: a few absurd values (EMPIAR-10291 micrograph 42 holds 1.6e34) wreck a mean; a counting
    # movie's hot pixels are far above the Poisson spread, a float micrograph's above the median's spread
    fin = torch.isfinite(tot)
    # (a fixed sample: the same defect pixels every time a movie is read - MotionCtf, then Polish rebuilding its frames)
    gen = gpu.generator(0)                 # (on the CPU: a CUDA generator's numbers depend on the GPU model)
    if not bool(fin.any()):
        raise ValueError("no finite pixel in the movie (every frame sum NaN / inf): not motion-corrected")
    smp = tot[fin][gpu.randint(0, int(fin.sum()), (min(int(fin.sum()), 2_000_000),), gen, dev)]
    mu = float(smp.median())
    sd = float(1.4826 * (smp - mu).abs().median())
    const = None
    is_float = (frames.dtype.is_floating_point if torch.is_tensor(frames)
                else np.issubdtype(np.asarray(frames[:1]).dtype, np.floating))
    if sd == 0 and mu != 0 and is_float:   # more than half the pixels of a float movie hold one value other than 0
        const = fin & (tot == mu)          # (a filled region outside the beam): the statistics from the others, and
                                           # that region is no defect. Median 0 stays with the rules below: sparse
                                           # counts (a tomography tilt) and zero padding are what the sparse rule is for
        rest = fin & ~const
        if int(rest.sum()) >= 100:
            smp = tot[rest][gpu.randint(0, int(rest.sum()), (min(int(rest.sum()), 2_000_000),), gen, dev)]
            mu = float(smp.median())
            sd = float(1.4826 * (smp - mu).abs().median())
    # absurd values (not finite, or ABSURD_Z robust units from the median: an EMPIAR-10146 movie holds one pixel of
    # 7e31) are defects whatever the rule below, and stay out of the mean and spread it uses: that pixel alone made the
    # mean ~5e25, sent the movie to the sparse-count rule, and its std overflowed - nothing was flagged and the
    # micrograph came out NaN
    bad = ~fin | ((tot - mu).abs() > ABSURD_Z * max(sd, math.sqrt(max(abs(mu), 1.0))))
    if const is not None:
        bad &= ~const
    if bool(bad.any()):
        ok = ~bad if const is None else ~bad & ~const
        if not bool(ok.any()):
            raise ValueError("every pixel of the movie is a defect (not finite or absurd): not motion-corrected")
        smp = tot[ok][gpu.randint(0, int(ok.sum()), (min(int(ok.sum()), 2_000_000),), gen, dev)]
    mean = float(smp.mean())
    if mu < 0.25 * mean:          # sparse counts (a tomography tilt: 93 % zeros, median 0): the Poisson rule on the
        hot = bad | (tot > mean + 20 * float(smp.std()))                # median flagged 11 % of the pixels
    elif (not frames.dtype.is_floating_point if torch.is_tensor(frames)      # counts: far above the Poisson spread
          else np.issubdtype(np.asarray(frames[:1]).dtype, np.integer)):
        hot = bad | (tot > mu + 10 * math.sqrt(max(mu, 1.0)) + 10)
        hot |= _dead_pixels(tot, hot, mu)
        # integers that are not electron counts (an integrating camera, a scaled or gain-normalised image: SerialEM's
        # int16 tilt images, spread 3.6 x Poisson, 0.5 % flagged; 20 ADU per electron 2.4 %) have a spread the Poisson
        # rule does not describe: it replaces ordinary bright and dark pixels. Both tests must hold, so a counting movie
        # with real defects or a little contrast stays with the rule above, pixel for pixel
        if sd > OVERDISPERSED * math.sqrt(max(mu, 1.0)) and float(hot.float().mean()) > MAX_DEFECT_SHARE:
            hot = bad | ((tot - mu).abs() > 20 * sd)
    else:                                                                # a float image: far from the median
        hot = bad | ((tot - mu).abs() > 20 * max(sd, 1e-12))
    if const is not None:                   # (the constant region stays as it is)
        hot &= ~const | ~fin
    if kept is not None:                    # the gain's defect pixels and the gain with its non-finite pixels 0, as
        g, gd = kept                        # made the first time this gain came on this device; the caller gets a
        hot |= gd                           # copy of the gain (a change to it never reaches the next movie's)
        g = g.clone()
    elif g is not None:                     # the gain's defect pixels (0 / not finite, outliers: gain_defects)
        gd = gain_defects(g, model=gain_model)
        hot |= gd
        g = torch.where(torch.isfinite(g), g, torch.zeros_like(g))
        if _gain_keep(gain, dev, gain_model, g, gd):
            g = g.clone()                   # (kept: the caller gets its own copy, as later callers do)
    return (hot, g, tot) if want_sum else (hot, g)


GAIN_KEPT = 2                # gains kept per device with their defect masks (_gain_on): a job's gain, and another's
_gain_kept: list = []        # [(gain array, (device key, defect model), gain on the device, defect mask, number)]
_gain_serial = [0]
_gain_kept_lock = threading.Lock()


def _gain_tensor(gain, dev=None):
    """A gain array as a tensor (on dev). A read-only array (keep_gain's) is copied: a tensor sharing its memory
    would be a way to write into it."""
    a = np.ascontiguousarray(gain)
    return torch.as_tensor(a, device=dev) if a.flags.writeable else torch.tensor(a, device=dev)


class KeptGain(np.ndarray):
    """A job's gain as keep_gain hands it out: its own read-only copy (no array made before shares its memory).
    Only the array keep_gain returned is `kept`: a view, a copy or a result made from it is a KeptGain too (NumPy
    keeps the class) but not kept - it is judged per call like any array."""
    kept = False

    def __array_finalize__(self, obj):
        self.kept = False


def keep_gain(gain):
    """A job's gain array as one frame_defects may keep on a device: a read-only copy of its own (KeptGain, kept) -
    what is kept is found again by the array itself, so its values must not change under it, also not through a view
    of the array given here. The pipeline's gain caches hand theirs out so; any other array is uploaded and judged
    per call as before."""
    if not isinstance(gain, np.ndarray) or _gain_keepable(gain):
        return gain
    c = np.array(gain, order="C", subok=False)
    c.flags.writeable = False
    g = c.view(KeptGain)
    g.kept = True
    return g


def _gain_keepable(gain) -> bool:
    return isinstance(gain, KeptGain) and gain.kept is True and not gain.flags.writeable \
        and type(gain.base) is np.ndarray and gain.base.base is None and not gain.base.flags.writeable


def _gain_on(gain, dev, model: int):
    """(gain on dev with its non-finite pixels 0, its defect mask) kept for this read-only gain array (keep_gain),
    device and defect rule, or None. frame_defects made both for every movie - the upload and gain_defects, the same
    every time (its sample is drawn with a fixed seed). Both are read only."""
    if not _gain_keepable(gain):
        return None
    key = (gpu.here(dev), int(model))
    with _gain_kept_lock:
        for a, k, g, gd, _ in _gain_kept:
            if a is gain and k == key:
                return g, gd
    return None


def _gain_keep(gain, dev, model: int, g, gd) -> bool:
    """g and gd kept for this gain, device and rule (True), or not (keep_gain's arrays only; once per key)."""
    if not _gain_keepable(gain):
        return False
    key = (gpu.here(dev), int(model))
    with _gain_kept_lock:
        if any(a is gain and k == key for a, k, _, _, _ in _gain_kept):   # (another worker of this device made it too)
            return False
        _gain_serial[0] += 1
        _gain_kept.append((gain, key, g, gd, _gain_serial[0]))
        mine = [e for e in _gain_kept if e[1][0] == key[0]]
        for e in mine[:-GAIN_KEPT]:                  # (per device: the latest GAIN_KEPT)
            _gain_kept[:] = [x for x in _gain_kept if x is not e]
    return True


def kept_gains() -> set:
    """Which entries are kept now - their numbers, not the arrays - (for drop_kept_gains(but=...): a caller outside a
    job's run drops the entries it added, a gain already kept for another device or rule included)."""
    with _gain_kept_lock:
        return {e[4] for e in _gain_kept}


def drop_kept_gains(but=()):
    """The gains kept on the devices given back (between two jobs of one process: gpu.release_between_jobs). but:
    entries to leave (kept_gains() taken before: a running job's stay; one it added meanwhile is uploaded again)."""
    with _gain_kept_lock:
        _gain_kept[:] = [e for e in _gain_kept if e[4] in set(but)]


gpu.between_jobs(drop_kept_gains)


GAIN_OUTLIER_SD = 20.0      # gain_defects: a gain pixel this many robust sd of the gain's log ratio to its neighbourhood
GAIN_OUTLIER_FACTOR = 1.5   # ... and at least this factor above or below it is a defect (a clean gain flags nothing:
                            # its pixel-to-pixel spread is a few %, so 20 sd is ~2x - motion correction is unchanged)
GAIN_WIN = 9                # the neighbourhood (win x win, the pixel itself and other defects left out)
GAIN_ABSURD_FACTOR = 100.0  # gain_defects: a pixel this factor above or below the gain's median is a defect whatever its
                            # neighbours hold (a gain spans ~0.5 - 2x: one deposited gain's 0.001 - 99.999 % 0.54 -
                            # 1.93). That gain holds a run of 37 pixels of a row at up to 7.6e31: each one's neighbourhood mean
                            # held the others, so 34 stayed in; frames x gain overflowed the spectra, every micrograph
                            # drifted ~800 A and every CTF fit failed
GAIN_WARN_SHARE = 1e-3      # MotionCtf warns above this share of defect pixels in its gain (frame_defects' MAX_DEFECT_SHARE)
LINE_SEG = 64               # _gain_lines: pixels per segment along a row / column (the segment mean's noise: sd / 8)
LINE_RUN = 8                # ... a line: this many consecutive segments (512 px) off the same way
LINE_FACTOR = 1.2           # ... each segment's mean gain off its reference by at least this factor
LINE_SD = 8.0               # ... and this many robust sd of all segments' log deviations
LINE_REF = 6                # ... references: the medians of the same segment in the rows 4, 6, .. 2 (LINE_REF + 1) away,
                            # above and below apart (a line is off both; a step in the gain one) - even offsets only: a K2 super-resolution gain's odd rows / columns sit ~14 %
                            # above the even ones (10345, 10025), a mixed reference made that the segments' spread
                            # (threshold x1.85); the rows 1 - 3 away left out: a bad pair (x0.63 beside x2.5) is not
                            # its own reference; medians of 6, so another line nearby does not move them
LINE_EDGE = 4               # ... rows / columns this close to the sensor's edge are not judged (their reference is one-
                            # sided, and the edge rows of many detectors differ: 12 of 24 gain references had 1 - 14
                            # such lines 0 - 3 px from the edge - the pixel rule still applies there)
LINE_FILL = 3               # ... up to this many rows between two lines belong to the band. EMPIAR-10345: the gain's two
                            # pairs (movie rows 6378 / 6379 and 6382 / 6383) correct those rows (0.99 - 1.04 of their
                            # neighbours after the gain), but the two rows between, normal in the gain (x1.05), hold
                            # 0.49 of the counts in the movies, in dashes 64 px apart - the dark dashed line Blob Pick
                            # picked; replacing the pairs alone left it as it was



def _window_sum(x: torch.Tensor, win: int) -> torch.Tensor:
    return torch.nn.functional.avg_pool2d(x[None, None], win, stride=1, padding=win // 2,
                                          divisor_override=1)[0, 0]


def _line_rows(L: torch.Tensor, ok: torch.Tensor) -> tuple[torch.Tensor, float]:
    """(bool (ny,) rows of L that hold a defect line, the threshold used): L the log gain, ok its usable pixels. Each
    row cut into LINE_SEG px segments (the mean of their ok pixels), each segment compared with the median of the
    same segment in the reference rows above it and, apart, below it (4, 6, .. 2 (LINE_REF + 1) away, those that
    exist); a line is LINE_RUN consecutive segments off BOTH sides' references the same way by more than max(ln
    LINE_FACTOR, LINE_SD robust sd of all deviations) - a step in the gain (a sector boundary) is off one side only;
    one median of both sides split across a x1.3 step and called the 4 rows next to it lines. Rows
    within LINE_EDGE of the edge are not judged; the rows between two lines <= LINE_FILL apart are lines too (a
    band). A single defect pixel moves a segment's mean by 1 / 64 of its offset."""
    ny, nx = L.shape
    ns = -(-nx // LINE_SEG)
    if ns < LINE_RUN or ny < 9:
        return torch.zeros(ny, dtype=torch.bool, device=L.device), 0.0
    w = ok.float()
    pad = ns * LINE_SEG - nx
    lw = torch.nn.functional.pad(L * w, (0, pad)).view(ny, ns, LINE_SEG).sum(-1)
    cnt = torch.nn.functional.pad(w, (0, pad)).view(ny, ns, LINE_SEG).sum(-1)
    seg = torch.where(cnt >= LINE_SEG / 4, lw / cnt.clamp_min(1.0), torch.full_like(lw, float("nan")))
    del lw, w
    o = 2 * (LINE_REF + 1)
    nan = torch.full((o, ns), float("nan"), device=L.device)
    padded = torch.cat([nan, seg, nan])
    ds = []
    for sgn in (-1, 1):                                # above, below: each side's own median
        refs = torch.stack([padded[o + sgn * k:o + sgn * k + ny] for k in range(4, o + 1, 2)])
        if refs.is_cuda and torch.are_deterministic_algorithms_enabled():
            # CUDA nanmedian also computes nondeterministic indices. NaNs sort last,
            # so take the lower middle valid value (index zero for an all-NaN column).
            middle = ((~refs.isnan()).sum(0, keepdim=True).clamp_min_(1) - 1) // 2
            median = refs.sort(dim=0, stable=True).values.gather(0, middle)[0]
        else:
            median = torch.nanmedian(refs, dim=0).values
        ds.append(seg - median)
        del refs
    del padded
    fin = torch.isfinite(ds[0]) & torch.isfinite(ds[1])
    if not bool(fin.any()):
        return torch.zeros(ny, dtype=torch.bool, device=L.device), 0.0
    v = torch.cat([ds[0][fin], ds[1][fin]])
    sd = float(1.4826 * (v - v.median()).abs().median())
    thr = max(math.log(LINE_FACTOR), LINE_SD * sd)
    up, dn = (torch.where(fin, d, torch.zeros_like(d)) for d in ds)
    rows = torch.zeros(ny, dtype=torch.bool, device=L.device)
    for off in ((up > thr) & (dn > thr), (up < -thr) & (dn < -thr)):   # LINE_RUN segments, all off the same way
        run = torch.nn.functional.avg_pool1d(off.float()[:, None], LINE_RUN, stride=1)[:, 0]
        rows |= (run > 1 - 0.5 / LINE_RUN).any(1)
    rows[:LINE_EDGE] = False
    rows[ny - LINE_EDGE:] = False
    idx = rows.nonzero().flatten().tolist()            # lines <= LINE_FILL apart: one band, the rows between too
    for a, b in zip(idx, idx[1:]):
        if b - a - 1 <= LINE_FILL:
            rows[a:b] = True
    return rows, thr


def _gain_lines(g: torch.Tensor, bad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """(rows, columns, threshold) of a gain holding a defect line (_line_rows along both axes): a row or column, or
    a stretch of >= LINE_RUN x LINE_SEG px of one, whose gain is off its neighbours' by >= LINE_FACTOR throughout -
    whole or partial, alone or beside another (EMPIAR-10345: two pairs, x0.63 beside x2.5, over ~40 % of the row).
    bad: the pixel rule's defects (left out of the segment means)."""
    ok = ~bad
    L = torch.where(ok, torch.log(torch.where(ok, g, torch.ones_like(g))), torch.zeros_like(g))
    rows, tr = _line_rows(L, ok)
    cols, tc = _line_rows(L.t(), ok.t())
    return rows, cols, max(tr, tc)


def gain_defects(gain, dev=None, details: bool = False, model: int = GAIN_DEFECT_MODEL):
    """Defect pixels of a gain reference (bool (ny, nx), on the gain's device or dev): 0 or not finite (how Falcon /
    EER gains mark dead pixels; frame_defects took only these before), absurd values (GAIN_ABSURD_FACTOR off the
    median of the positive finite pixels either way, whatever the neighbours hold: a run of them hides each one from the
    neighbourhood test; a rule on the log ratio, so the same for a scaled or inverted gain) and outliers - a pixel whose
    gain is far from its neighbourhood's mean (GAIN_WIN x GAIN_WIN good pixels, itself left out): the log of its ratio
    to it more than GAIN_OUTLIER_SD robust sd of all pixels' log ratios from 0 AND the ratio beyond GAIN_OUTLIER_FACTOR
    either way (a log: a pixel at 0.2x is as far as one at 5x; a linear ratio cannot fall below -1). Two passes: the second mean
    leaves out the first's outliers, so a bright column does not lift its neighbours' mean and hide a defect next to it.
    A smooth gradient or the dark edge of the sensor is in the mean, not an outlier. motion_correct (frame_defects)
    replaces the frames' values there by the mean of the good pixels, as for hot / dead pixels of the movie itself.
    details=True: (mask, dict of counts - zero, not_finite, absurd, high, low, defects, share, rows / columns with most
    of their pixels defects, sd, threshold (both of the log ratio) - and a sample of log ratios for the figure).
    model (the job's gain_defect_model) >= 2: also defect lines (_gain_lines), every pixel of such a row / column a
    defect, as a dead column of the movie (details: line_rows, line_columns, line_threshold); model 1 the pixels alone."""
    g = gain if torch.is_tensor(gain) else _gain_tensor(gain)
    g = g.to(dev or g.device, torch.float32)
    fin = torch.isfinite(g)
    bad0 = ~fin | (g <= 0)
    pos = g[fin & (g > 0)]
    if pos.numel():                                                   # absurd values: off the median by GAIN_ABSURD_FACTOR
        # (every pixel up to 2M, else a fixed sample: a sample drawn with replacement from a few positive pixels can
        # take the absurd one for the median), never in a mean
        med = float((pos if pos.numel() <= 2_000_000 else
                     pos[gpu.randint(0, pos.numel(), (2_000_000,), 0, pos.device)]).median())
        bad0 = bad0 | (fin & (g > 0) & ((g > med * GAIN_ABSURD_FACTOR) | (g < med / GAIN_ABSURD_FACTOR)))
        del pos
    gz = torch.where(bad0, torch.zeros_like(g), g)
    bad, out, sd, r = bad0, torch.zeros_like(bad0), 0.0, None
    for _ in range(2):
        w = (~bad).float()
        n = _window_sum(w, GAIN_WIN) - w                              # neighbours only
        loc = (_window_sum(gz * w, GAIN_WIN) - gz * w) / n.clamp_min(1.0)
        ok = ~bad0 & (n > 0) & (loc > 0)
        r = torch.where(ok, torch.log(torch.where(ok, gz, torch.ones_like(gz))
                                      / torch.where(ok, loc, torch.ones_like(loc))), torch.zeros_like(g))
        del n, loc, w
        if sd == 0.0:                                                 # (pass 1's spread, as frame_defects: a fixed sample)
            v = r[ok]
            if not v.numel():
                break
            v = v[gpu.randint(0, v.numel(), (min(v.numel(), 2_000_000),), 0, v.device)]
            sd = float(1.4826 * (v - v.median()).abs().median())
        out = ok & (r.abs() > max(GAIN_OUTLIER_SD * sd, math.log(GAIN_OUTLIER_FACTOR)))
        bad = bad0 | out
    lrows = lcols = None
    lthr = 0.0
    if int(model) >= 2:
        lrows, lcols, lthr = _gain_lines(gz, bad)
        if bool(lrows.any()) or bool(lcols.any()):
            bad = bad | lrows[:, None] | lcols[None, :]
    if not details:
        return bad
    ny, nx = bad.shape
    rows, cols = bad.float().mean(1), bad.float().mean(0)
    smp = r[~bad0]
    if smp.numel() > 200_000:
        smp = smp[gpu.randint(0, smp.numel(), (200_000,), 1, smp.device)]
    nd = int(bad.sum())
    info = dict(defects=nd, share=nd / max(ny * nx, 1), zero=int((fin & (g <= 0)).sum()), not_finite=int((~fin).sum()),
                absurd=int((bad0 & fin & (g > 0)).sum()),
                high=int((out & (r > 0)).sum()), low=int((out & (r < 0)).sum()), sd=round(sd, 5),
                threshold=round(max(GAIN_OUTLIER_SD * sd, math.log(GAIN_OUTLIER_FACTOR)), 4), shape=[ny, nx],
                bad_rows=[int(i) for i in (rows > 0.5).nonzero().flatten()[:50]],
                bad_columns=[int(i) for i in (cols > 0.5).nonzero().flatten()[:50]],
                ratio_sample=smp.cpu().numpy())
    if lrows is not None:
        info.update(line_rows=[int(i) for i in lrows.nonzero().flatten()[:50]],
                    line_columns=[int(i) for i in lcols.nonzero().flatten()[:50]], line_threshold=round(lthr, 4))
    return bad, info


_LOW = {"on": False}             # low_memory(): this process's movie work after a GPU out-of-memory error


def low_memory(on: bool | None = None) -> bool:
    """The movie work's low-memory mode (pipeline: a movie that ran out of GPU memory is made again in it, and a MotionCtf
    run started again after such an error starts in it - its param gpu_low_memory): motion correction plans with half
    the memory it may use (_motion_plan: the frame stack in host memory sooner), the raw frames are not uploaded in one
    copy (_stack_on), and the gain's orientation is judged on the CPU (orient_gain). on: switched (True / False);
    returns the mode."""
    if on is not None:
        _LOW["on"] = bool(on)
    return _LOW["on"]


def _usable(dev) -> int:
    """Bytes this process may plan for on dev: engine.gpu_free plus what PyTorch's cache holds reserved but unused
    (mem_get_info counts those blocks as taken: after one 80-frame super-resolution movie ~20 GB of them sat in the
    cache and the next movie planned for ~1 GB - the host-memory tier, 5 - 15 x slower; as abinitio._free). The caps
    in gpu_free (CELERIS_VRAM_GB, a GPU share) subtract the reserved bytes, so with them this is cap - allocated."""
    from .engine import gpu_free
    return int(gpu_free(dev) + gpu.memory_reserved(dev) - gpu.memory_allocated(dev))


def _stack_on(frames, dev, reserve: int = 0):
    """The raw frames on dev in one copy, when that is cheap in memory: integers of <= 2 bytes (counting movies) taking
    at most a quarter of the free memory, and leaving `reserve` bytes free beside them (the frame stack motion_correct
    builds while they are held: _motion_plan); else the frames as given (each reader uploads its own frame).
    frame_defects and the frame corrections both read every frame, so a movie went up twice; the values are the same
    either way."""
    if not gpu.is_gpu(dev) or not isinstance(frames, np.ndarray) or frames.dtype not in (np.uint8, np.int8, np.uint16, np.int16) \
            or low_memory():
        return frames
    free = _usable(dev)
    if frames.nbytes > 0.25 * free or frames.nbytes + reserve > free:
        return frames
    import warnings
    with warnings.catch_warnings():        # (an MRC movie's array is read-only: copied to the device, never written)
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        return torch.as_tensor(frames, device=dev)


def _correct_frame(frame, hot, gain, good=None):
    """The same detector correction in MotionCtf and Polish (one raw frame on the device at a time). good: the good
    pixels' flat indices (int32, _good_pixels) made once per movie: the same mean as x[~hot], without a boolean index's
    int64 indices and host wait per frame."""
    x = torch.as_tensor(frame, dtype=torch.float32, device=hot.device)
    if gain is not None:
        x = x * gain
    return torch.where(hot, x[~hot].mean() if good is None else x.view(-1).index_select(0, good).mean(), x)


def _good_pixels(hot):
    return (~hot).view(-1).nonzero().squeeze(1).to(torch.int32)


def _bin_real(x, ny: int, nx: int, bin_: float):
    """Real-space averaging used by the laptop/screen modes and when Polish re-reads their movies."""
    b = int(round(bin_))
    if x.shape == (ny * b, nx * b):
        return x.reshape(ny, b, nx, b).mean(dim=(1, 3))
    return gpu.adaptive_avg_pool(x[None, None], (ny, nx))[0, 0]


MOTION_SPARE = int(0.5e9)        # _motion_plan: device bytes kept out of the plan (grids, dose weights, sums, cuFFT plans)
MOTION_PLAN_SHARE = 0.95         # ... and the share of the rest it plans for (the estimates are approximate; the caching
                                 # allocator's split blocks: an 80-frame super-resolution movie planned to 0.2 GB of the
                                 # limit ran out of memory)


def _motion_plan(n: int, NY: int, NX: int, ny: int, nx: int, na: int, ma: int, p: float, patches: int, tile: int,
                 dev, free: int | None = None) -> dict:
    """Where motion_correct keeps its frame stack and how it batches, from the memory it may use on dev
    (_usable: engine.gpu_free and this process's unused cache; CELERIS_VRAM_GB caps it). The stack (n x ny x (nx/2+1) complex: 18 GB for 80 super-resolution
    K2 frames of 7676 x 7420 unbinned) grows with frames and frame size, and the patch alignment and the local sums
    need room beside it. In order, the first that fits:
    - everything as it always was (stack on the device, all patches in one batch, TILE_BATCH_ELEMS tiles): the same
      operations as before this plan existed, so the same numbers;
    - the stack on the device, patches aligned in groups and smaller batches of tiles;
    - the stack in host memory (each frame's spectrum made on the device and copied down, sent up when used; the local
      sums read each row of tiles as one strip, or tile batches when a strip does not fit), patch spectra on the device
      in groups, or in host memory too.
    A long movie gets slower, not out of memory. Keys: stack ("device" / "host"), reserve (bytes the raw frames must
    leave free to go up in one copy: _stack_on), group (patches per alignment batch, None = all), patch_store (None /
    "cpu"), elems (frame pixels per batch of tiles), stream ("" / "strip" / "tiles"), free (the bytes planned for)."""
    free0 = _usable(dev) if free is None else int(free)
    if free is None and low_memory():
        free0 //= 2
    free = int(MOTION_PLAN_SHARE * (free0 - MOTION_SPARE))
    stack = n * ny * (nx // 2 + 1) * 8
    fixed = 5 * NY * NX                                  # defect mask and gain (+ the good pixels' indices, 4 B, while
                                                         # the stack is made)
    frame = 6 * NY * (NX // 2 + 1) * 8                   # one raw frame corrected, its spectrum, FFT workspace, the crop
    glob = n * na * (ma // 2 + 1) * 8 + align_bytes(n, na, ma)        # whole-frame alignment on the binned copy
    P = patches * patches
    if patches:
        _, _, nap, map_ = patch_size(ny, nx, p, patches)
        pst = P * n * nap * (map_ // 2 + 1) * 8          # the patches' spectra
        pal = lambda g: align_bytes(n, nap, map_, g)     # noqa: E731
        one = 3 * ny * (nx // 2 + 1) * 8                 # one globally aligned frame made for the patches
    else:
        pst, pal, one = 0, (lambda g: 0), 0
    tmin = n * tile * tile                               # one tile of every frame
    sums = 6 * ny * (nx // 2 + 1) * 8                    # without patches: four sums and a pair of frames
    plan = dict(stack="device", reserve=stack + fixed + frame + MOTION_SPARE, group=None, patch_store=None,
                elems=TILE_BATCH_ELEMS, stream="", free=free0)

    def local(elems, strip=False):
        return local_sums_bytes(n, ny, nx, tile, elems, strip) if patches else sums

    frame += 4 * NY * NX
    if stack + fixed + max(frame, glob, pst + pal(P) + one, local(TILE_BATCH_ELEMS)) <= free:
        return plan                                      # as always
    room = free - fixed

    def largest(fits, hi):                               # the largest k in 1..hi with fits(k), 0 if none
        k = 0
        for c in range(1, hi + 1):
            if fits(c):
                k = c
        return k

    def elems_fitting(avail, strip=False):               # frame pixels per batch of tiles within avail, >= one tile
        if local(tmin, strip) > avail:
            return 0
        e = TILE_BATCH_ELEMS
        while e > tmin and local(e, strip) > avail:
            e //= 2
        return max(e, tmin)

    def patch_plan(avail):                               # (group, store): all patch spectra on the device, aligned
        if not patches:                                  # in groups; else in host memory, a group up at a time
            return 1, None
        g = largest(lambda c: pst + pal(c) + one <= avail, P)
        if g:
            return g, None
        ge = n * nap * (map_ // 2 + 1) * 8
        return largest(lambda c: c * ge + pal(c) + one <= avail, P), "cpu"

    # the stack on the device, smaller batches (patch spectra in host memory before the stack goes there: they move
    # ~12 x 2 GB per movie, the stack 5 - 6 x its size)
    g, store = patch_plan(room - stack)
    e = elems_fitting(room - stack)
    if stack + max(frame, glob) <= room and g and e:
        plan.update(group=None if g >= P else g, patch_store=store, elems=e)
        return plan
    # the stack in host memory
    plan.update(stack="host", reserve=fixed + frame + MOTION_SPARE)
    if patches:
        g, store = patch_plan(room)
        plan.update(group=None if g >= P else max(1, g), patch_store=store)
        e = elems_fitting(room, strip=True)
        plan.update(stream="strip", elems=e) if e else plan.update(stream="tiles", elems=max(tmin, elems_fitting(room)))
    return plan


def _host_like(shape, dtype):
    """An empty host tensor for a stack that does not fit on the device (pageable: tens of GB pinned per movie, per
    GPU worker, would starve the machine)."""
    return torch.empty(shape, dtype=dtype, device="cpu")


def binned_shape(NY: int, NX: int, bin: float) -> tuple[int, int]:
    """The (ny, nx) a frame NY x NX is Fourier-binned to by motion_correct (and replayed at by Polish): even, and never
    above the frame - at bin 1 round(n / 2) * 2 is n + 1 for n = 3 mod 4 (a 99-row movie gave 100 rows: a spectrum a
    column short of its array, and a row repeated); MotionCtf jobs made before this rule recorded that size, and a
    replay of their motion keeps the size their micrographs have (polish._stored_frames)."""
    return (min(int(round(NY / bin / 2)) * 2, NY // 2 * 2), min(int(round(NX / bin / 2)) * 2, NX // 2 * 2))


def motion_correct(frames: np.ndarray, gain: np.ndarray | None, apix: float, dose_per_frame: float, bin: float = 1,
                   align_apix: float = 4.0, pre_dose: float = 0.0, patches: int = 5, device=None,
                   keep_frames: bool = False, kv: float = 300.0, bfactor_final: float = 1.0,
                   real_bin: bool = False, tile: int = 512, dose_model: int = DOSE_MODEL, on_sum=None,
                   gain_model: int = GAIN_DEFECT_MODEL) -> Micrograph:
    """Gain, Fourier binning by `bin` (any factor >= 1: 2 for super-resolution -> physical pixels, more to save
    space and time; the pixel size becomes apix * NY / ny, x within one pixel of the same), whole-frame alignment on a copy
    binned to ~align_apix, then the aligned sums (plain and dose-weighted) at apix * bin. patches > 0: local
    motion measured on patches x patches patches of the globally aligned frames, a smooth model fitted to it
    (MotionModel), and the sums built from overlapping tiles that each follow the model. EMPIAR-10025 (20 movies,
    the cryoSPARC refinement's 10k particles at its refined poses, D7): whole-frame 3.47 A, patches=5 3.27 A, cryoSPARC's patch-motion
    micrographs 3.43 A (ours with each micrograph's particle positions registered to cryoSPARC's by a smooth field:
    the two local-motion models place particles ~1 A apart).
    real_bin=True (laptop / low-power mode): performs fast real-space box averaging on super-resolution frames,
    eliminating the full-size FFTs, and uses direct patch alignment on the binned frames. Box averaging changes the
    frequency response and can alias signal above the reduced Nyquist; default Fourier binning is preferred for
    final high-resolution processing.
    on_sum: called as on_sum(raw frame sum, defect mask, gain on the device or None) once the movie is on the device
    (the fixed-pattern check: gainest.check_add). gain_model: which gain defects are replaced (frame_defects; the
    job's gain_defect_model)."""
    dev = device or gpu.default()
    if frames.ndim == 2:
        frames = frames[None]
    n, NY, NX = frames.shape
    ny, nx = binned_shape(NY, NX, bin)
    p = apix * NY / ny
    na = min(ny, max(64, int(round(ny * p / align_apix / 2)) * 2))     # (no larger than the frame: patch_shifts)
    ma = min(nx, max(64, int(round(nx * p / align_apix / 2)) * 2))
    # the real-space binning path (laptop / screen mode) runs only for a whole binning of 2 or more; any other movie of
    # those modes (bin 1, bin 1.5: a Falcon or K3 counted movie) takes the Fourier path below - with the memory plan
    # the default mode has (without it the whole frame stack was put on the device, out of memory where the default
    # mode's plan keeps it in host memory)
    use_real = real_bin and n > 1 and bin >= 2 and abs(bin - round(bin)) < 1e-4
    # where the frame stack lives and how the work is batched, from the memory free on the device (the Fourier path of
    # a movie; Polish's keep_frames and the real-space binning path keep the stack on the device as before)
    plan = (_motion_plan(n, NY, NX, ny, nx, na, ma, p, patches, tile, dev)
            if n > 1 and not keep_frames and not use_real else None)
    src = _stack_on(frames, dev, plan["reserve"] if plan else 0)    # (frame_defects and the corrections: one upload)
    if on_sum is not None:
        hot, g, tot = frame_defects(src, gain, dev, want_sum=True, gain_model=gain_model)
        on_sum(tot, hot, g)
        del tot
    else:
        hot, g = frame_defects(src, gain, dev, gain_model=gain_model)
    good = _good_pixels(hot)
    if n == 1:      # a micrograph (aligned and summed elsewhere, e.g. a public set): gain and Fourier binning only
        x = _correct_frame(src[0], hot, g, good)
        m = torch.fft.irfft2(crop_half(torch.fft.rfft2(x, norm="forward"), ny, nx), s=(ny, nx), norm="forward")
        return Micrograph(sum=m, sum_dw=m, apix=apix * NY / ny, shifts=np.zeros((1, 2), np.float32),
                          dose_per_frame=dose_per_frame)

    # Fast real-space binning mode (laptop / low power)
    if use_real:
        R = torch.empty((n, ny, nx), dtype=torch.float32, device=dev)
        for i in range(n):
            R[i] = _bin_real(_correct_frame(src[i], hot, g, good), ny, nx, bin)
        src = None

        Fa = torch.empty((n, na, ma // 2 + 1), dtype=torch.complex64, device=dev)
        for i in range(n):
            Fa[i] = crop_half(torch.fft.rfft2(R[i], norm="forward"), na, ma)
        sh = align_frames(Fa, p * ny / na, bfactor_final=bfactor_final)

        if patches:
            py, px = (ny // patches) // 2 * 2, (nx // patches) // 2 * 2
            na_p = min(py, max(64, int(round(py * p / 2.6 / 2)) * 2))
            ma_p = min(px, max(64, int(round(px * p / 2.6 / 2)) * 2))
            cen = torch.tensor([((gx * px + px / 2) / nx * 2 - 1, (gy * py + py / 2) / ny * 2 - 1)
                                for gy in range(patches) for gx in range(patches)], device=dev)
            # each axis its own pixel size (py / na_p and px / ma_p differ by their roundings: ~0.3 % on K3 bin 2 -
            # the global shifts' phases and the measured x shifts used y's)
            ap_y, ap_x = p * py / na_p, p * px / ma_p
            ky_p = torch.fft.fftfreq(na_p, d=ap_y, device=dev)[:, None]
            kx_p = torch.fft.rfftfreq(ma_p, d=ap_x, device=dev)[None, :]
            Fs = torch.empty((patches * patches, n, na_p, ma_p // 2 + 1), dtype=torch.complex64, device=dev)
            for i in range(n):
                P = torch.stack([R[i, gy * py:(gy + 1) * py, gx * px:(gx + 1) * px]
                                 for gy in range(patches) for gx in range(patches)])
                f = crop_half(torch.fft.rfft2(P - P.mean((1, 2), keepdim=True), norm="forward"), na_p, ma_p)
                ph = _shift_phase(ky_p, kx_p, sh[i:i + 1, 1], sh[i:i + 1, 0])
                Fs[:, i] = f * ph
            rs = align_frames(Fs, ap_y, bfactor=500.0, max_shift_a=40.0, bfactor_final=bfactor_final)
            rs = torch.cat([rs[..., :1] * (ap_x / ap_y), rs[..., 1:]], -1)     # x shifts measured in y's pixel size
            model = MotionModel(cen, torch.linspace(0, 1, n, device=dev), rs)
            out = _local_sums(R, sh, model, dose_per_frame, p, tile=tile, pre_dose=pre_dose, kv=kv, dose_model=dose_model)
            F_ret = torch.fft.rfft2(R, norm="forward") if keep_frames else None
            del R
            return Micrograph(sum=out[0], sum_dw=out[1], apix=p, shifts=sh.cpu().numpy(), halves=(out[2], out[3]),
                              dose_per_frame=dose_per_frame, frames_ft=F_ret, model=model,
                              local=dict(rms_a=model.rms, used=model.n_used, measured=rs.cpu().numpy(),
                                         centres=cen.cpu().numpy(),
                                         model=model(cen, torch.linspace(0, 1, n, device=dev)).cpu().numpy()))

        ky, kx = _grid(ny, nx, p, dev)
        kk = torch.sqrt(ky ** 2 + kx ** 2)
        wt = dose_weights(n, dose_per_frame, kk, pre_dose, kv, model=dose_model)
        S = torch.zeros((ny, nx // 2 + 1), dtype=torch.complex64, device=dev)
        Sw, He, Ho = torch.zeros_like(S), torch.zeros_like(S), torch.zeros_like(S)
        for i in range(n):
            Fi = torch.fft.rfft2(R[i], norm="forward") * _shift_phase(ky, kx, sh[i:i + 1, 1], sh[i:i + 1, 0])[0]
            Fw = Fi * wt[i]
            S += Fi
            Sw += Fw
            if i % 2 == 0:
                He += Fw
            else:
                Ho += Fw
        F_ret = torch.fft.rfft2(R, norm="forward") if keep_frames else None
        del R
        inv = lambda X: torch.fft.irfft2(X, s=(ny, nx), norm="forward")
        return Micrograph(sum=inv(S), sum_dw=inv(Sw), apix=p, shifts=sh.cpu().numpy(), halves=(inv(He), inv(Ho)),
                          dose_per_frame=dose_per_frame, frames_ft=F_ret)

    # Standard Fourier binning mode
    host = plan is not None and plan["stack"] == "host"
    F = (_host_like((n, ny, nx // 2 + 1), torch.complex64) if host
         else torch.empty((n, ny, nx // 2 + 1), dtype=torch.complex64, device=dev))
    Fa = None
    for i in range(n):
        x = _correct_frame(src[i], hot, g, good)
        f = crop_half(torch.fft.rfft2(x, norm="forward"), ny, nx)
        if host:                                     # (the binned copy for the whole-frame alignment made here: the
            if Fa is None:                           # same values as cropping the stack)
                Fa = torch.empty((n, na, ma // 2 + 1), dtype=torch.complex64, device=dev)
            Fa[i] = crop_half(f, na, ma)
        F[i] = f
    src = x = f = good = None
    if not host:
        Fa = crop_half(F, na, ma)
    sh = align_frames(Fa, p * ny / na, bfactor_final=bfactor_final)
    Fa = None                                        # (not needed again: freed before the patches' spectra are made)
    ky, kx = _grid(ny, nx, p, dev)
    if patches:
        # the globally aligned frames, made one at a time for the patch measurement (holding them all next to F
        # took another stack's worth of memory)
        def aligned(i):
            return torch.fft.irfft2(F[i].to(dev) * _shift_phase(ky, kx, sh[i:i + 1, 1], sh[i:i + 1, 0])[0],
                                    s=(ny, nx), norm="forward")
        cen, rs = patch_shifts(aligned, p, grid=patches, shape=(n, ny, nx), bfactor_final=bfactor_final,
                               group=plan and plan["group"], store=plan and plan["patch_store"])
        model = MotionModel(cen, torch.linspace(0, 1, n, device=dev), rs)
        if keep_frames:
            R = _frames(F)
        else:                                          # the spectra are not needed again: the frames take their place
            R = _frames_over(F, dev)
            F = None
        out = _local_sums(R, sh, model, dose_per_frame, p, tile=tile, pre_dose=pre_dose, kv=kv, dose_model=dose_model,
                          device=dev, elems=plan["elems"] if plan else TILE_BATCH_ELEMS,
                          stream=plan["stream"] if host else "")
        del R
        return Micrograph(sum=out[0], sum_dw=out[1], apix=p, shifts=sh.cpu().numpy(), halves=(out[2], out[3]),
                          dose_per_frame=dose_per_frame, frames_ft=F if keep_frames else None, model=model,
                          local=dict(rms_a=model.rms, used=model.n_used, measured=rs.cpu().numpy(),
                                     centres=cen.cpu().numpy(),
                                     model=model(cen, torch.linspace(0, 1, n, device=dev)).cpu().numpy()),
                          memory=plan)
    kk = torch.sqrt(ky ** 2 + kx ** 2)
    S = torch.zeros((ny, nx // 2 + 1), dtype=torch.complex64, device=dev)
    Sw, He, Ho = torch.zeros_like(S), torch.zeros_like(S), torch.zeros_like(S)
    for i in range(0, n, 2):                                         # i is even: row 0 of a pair is an even frame
        Fi = F[i:i + 2].to(dev) * _shift_phase(ky, kx, sh[i:i + 2, 1], sh[i:i + 2, 0])
        Fw = Fi * dose_weights(n, dose_per_frame, kk, pre_dose, kv, frames=range(i, min(i + 2, n)), model=dose_model)
        S += Fi.sum(0)
        Sw += Fw.sum(0)
        He += Fw[0::2].sum(0)
        Ho += Fw[1::2].sum(0)
    inv = lambda X: torch.fft.irfft2(X, s=(ny, nx), norm="forward")
    return Micrograph(sum=inv(S), sum_dw=inv(Sw), apix=p, shifts=sh.cpu().numpy(), halves=(inv(He), inv(Ho)),
                      dose_per_frame=dose_per_frame, frames_ft=F if keep_frames else None, memory=plan)


def frc(a: torch.Tensor, b: torch.Tensor, apix: float, n_shell: int = 40):
    """Fourier ring correlation of two images: (shell centres in 1/A, FRC) as numpy arrays."""
    fa, fb = torch.fft.rfft2(a), torch.fft.rfft2(b)
    ky, kx = _grid(a.shape[0], a.shape[1], apix, a.device)
    sh = (torch.sqrt(ky ** 2 + kx ** 2) / (0.5 / apix) * n_shell).long().clamp(max=n_shell)
    m = sh < n_shell
    s = sh[m]
    z = lambda v: torch.zeros(n_shell, device=a.device).index_add_(0, s, v[m])
    num, da, db = z((fa * fb.conj()).real), z(fa.abs().pow(2)), z(fb.abs().pow(2))
    ks = (torch.arange(n_shell, device=a.device) + 0.5) / n_shell * 0.5 / apix
    return ks.cpu().numpy(), (num / (da.sqrt() * db.sqrt()).clamp_min(1e-12)).cpu().numpy()


# -------------------------------------------------------------------------------------------- CTF
@dataclass
class CTFFit:
    defocus_u: float            # A (RELION: U along the angle, V perpendicular)
    defocus_v: float
    angle: float                # deg from the x axis
    fit_res_a: float            # resolution to which the fitted CTF agrees with the Thon rings (A)
    score: float
    profile: dict               # for figures (plots_preprocess): ring correlation, 2D and equal-phase 1D fit
    patch: dict | None = None   # local defocus (patch_defocus): plane, its errors, tilt, whether it is applied
    ice_ring: float | None = None   # water-ring excess (%, ice_ring): a relative ice-thickness index
    failed: str = ""            # why the fit is not to be trusted (pipeline.ctf_fit_failed), "" when it is
    failed_fit: dict | None = None  # ctf "flip": the untrusted fit's values (the micrograph is kept unflipped: defocus 0)
    ice_share: float | None = None  # junk masking: share of the spectrum tiles used (P(ice) >= TILE_ICE); None: all tiles
    rings: float | None = None  # Thon rings (CTF zeros) of the fitted CTF inside the fit band (ctf_rings)
    null: dict | None = None    # the reproducibility test of the fit (ctf_null), None when not run
    search_deg: int | None = None   # background degree of the defocus search that gave this fit (CTF_SEARCH_DEGS)
    thickness: dict | None = None   # sample tilt and thickness upper bound (ctfthick.summary), when asked (sample_tilt)
    phase_shift: float | None = None    # deg: the phase plate's shift fitted with the defocus (estimate_ctf phase);
                                        # None: not fitted (no phase plate), the CTF's phase is the amplitude contrast's
    phase_test: dict | None = None      # metadata selection or rejection of an ambiguous phase
    phase_probe: dict | None = None     # a failed fit without phase plate refitted with a shift (pipeline.phase_probe)
    phase_range: tuple | None = None    # (lo, hi) deg: the window phase_shift was searched in (pipeline.ctf_fit_failed)
    phase_source: str | None = None     # explicit choice or acquisition field behind the phase decision
    band_hi: float | None = None        # A: the fit band's high-resolution end when not the job's (a phase plate's fit
                                        # near focus with the finer band, pipeline.phase_fit_finer); None: the job's


# ------------------------------------------------------------------------------------------------- ice thickness
# Two estimators from what a movie already gives, neither needing a vacuum reference image:
#  - ice_ring: elastic scattering of vitreous ice puts a diffuse ring at ~3.7 A in the power spectrum. Its power over the
#    smooth background (shot noise) grows with the thickness, so the ring's excess is a relative index - within one
#    dataset; it also grows with how well 3.7 A is transferred (drift, local motion, envelope), so it is not a thickness.
#  - relative_thickness: electrons scattered outside the objective aperture / energy-filter slit are lost, I = I0
#    exp(-t / mfp), so t - t_ref = mfp ln(I_ref / I) from the exposure each micrograph recorded (mean counts per A^2),
#    I_ref the brightest micrographs of the job (2nd percentile from the top: often empty or broken holes - then t is
#    close to absolute). Needs counts (not normalised micrographs) and a constant beam over the session.
#    mfp 1770 A = 1 / (1/3950 + 1/3220), from Rice et al. 2018 (Titan Krios, 300 kV, 100 um objective aperture): 395 nm
#    for the zero-loss method (energy filter, 15 eV slit; t = L ln(I_total / I_zero-loss)) and 322 nm for the loss
#    outside the aperture on the energy-filtered instrument (t = L ln(I0 / I), I0 over vacuum). The paper gives the two
#    as alternative estimators; adding the two losses is this program's assumption. If the 322 nm already contains the
#    filter's loss, the sum counts it twice and absolute thicknesses read up to ~1.8x too small (the relative index is
#    only rescaled). Without an energy filter Rice et al. measured 3,329 nm (10x the filtered value), so on such data
#    the values from 1770 A are ~19x too small.
# On real movies the two agree (Spearman, per micrograph): beta-gal tutorial 0.93 (24), lab sets 0.79 (1,200) and 0.71
# (747); not on INX-6's imported dose-weighted micrographs (-0.04: a narrow thickness range, the ring follows the
# transfer there) or on normalised imported micrographs (no counts).
ICE_RING_A = (3.9, 3.5)         # the band summed (A)
ICE_FLANKS_A = ((5.6, 4.9), (3.15, 2.9))    # background: log power linear in k through these bands (protein's ~4.5 A
                                # scattering and the ring's own tails left out)
ICE_MFP_A = 1770.0
# estimate_ctf's defocus search (_search_ctf; _fit_resolution keeps its own background, deg + 2). EMPIAR-10526 (K2
# super-resolution, ribosomes, half the micrographs ~0.4 um, half ~3.5 um under focus): 24 of 100 within 10 % + 300 A
# of the deposited refined defocus. Its spectra have a broad peak at ~7.3 A that is no Thon ring on every micrograph.
# (1) With the envelope free in sign the search fitted -CTF^2 of ~2,614 A (first zero at 7.2 A) to it, whatever the
# defocus: an envelope < 0 is no CTF. (2) Kept positive, a 1,400 - 2,000 A CTF (< 2 rings in the 30 - 4.2 A band)
# fitted the peak with its first maximum; a degree-4 background cannot follow the peak, a degree-6 / 8 one can, so the
# rings of the true 35,000 A then win. A higher degree everywhere also follows true broad rings close to focus
# (EMPIAR-10345, 0.45 um: 25 -> 22 / 4 of 30 at degree 6 / 8), so a fit with < CTF_MIN_RINGS rings (only those: the
# retry costs ~3x the search) is searched again at degree 6, then 8, and the retry replaces it only when more of its
# decoy-tested ring windows hold (_fit_resolution's lead, the same degree-(deg + 2) background for both, >= NULL_WINDOWS):
# no count of rings decides it. A first gate kept any retry with >= 3 rings: it can only move a micrograph whose true
# defocus has < 3 rings (< ~3,050 A at 300 kV) to a wrong one - a synthetic 1,500 / 2,000 A spectrum with the 7.3 A
# peak goes to ~3,850 A at degree 8 (ring lead 0), as 10 of 10526's 0.4 um micrographs did (counted right there).
# Against the deposited refined defoci (median per micrograph; right = within 10 % + 300 A): EMPIAR-10526 24 -> 59 of
# 100 (2.2 - 3.9 um 20 -> 54 of 54; 0.13 - 0.44 um 4 -> 5 of 46: 21 fit 1,870 - 2,020 A with no ring window holding,
# 20 fit 41,000 - 50,400 A with 7 - 17 windows holding, fit resolution 7.0 - 10.4 A: the ring test does not tell those
# from right fits, and 6 of them are degree-4 fits); 27 other entries (30 micrographs each, 15 / 24
# for two) 767 -> 774 of 789: 10075 23 -> 30, 10345 25 -> 28; lost 10184 one (4,558 A: 5,032 -> 3,794 A, by the
# envelope rule) and 10387 / 10669 one each whose deposited value is 1,000 A (a placeholder: the old fit, < 1 ring,
# agreed). 0.25 -> 0.24 s per fit over all, 10526 0.26 -> 0.44 s (retries). EMPIAR-10097 (40 deg tilted grids): the
# tilted-collection verdict from patch_defocus refitted is the same before and after (42.0 deg, 90 of 100 agree).
# A search range that leaves out the true defocus but holds twice it now fits that multiple (its CTF^2 is zero at
# every zero of the true one) in range, where the free envelope's fit was anti-correlated at the bound; no ring window
# holds such a fit (lead 0), and pipeline.ctf_fit_failed flags it "no_window" (a warning: Curate keeps it).
CTF_ENVELOPE = "mean"           # _fit_score: "free" envelope, or a candidate scores 0 when its fitted envelope is negative
                                # ("mean" over the band's pixels; "min", anywhere on it, lost fits on most entries: real
                                # deg-4 envelopes dip below 0 near the band's ends)
CTF_ENV_DEG = 4                 # degree of the envelope polynomial in |k|
CTF_SEARCH_DEGS = (4, 6, 8)     # degrees of the background polynomial, in order (above)
CTF_MIN_RINGS = 3.0             # ... a fit with fewer Thon rings in the band (ctf_rings) is searched again (which fits
                                # are worth a retry; the retry's own windows decide whether it is kept)
CTF_SEARCH_VERSION = 3  # Stats ctf_search: 1 (none) free envelope, degree 4 only; 2 this search (never released); 3 also
                        # pipeline.ctf_fit_failed's "no_window" flag (lead 0)
DECOYS = (0.55, 0.65, 0.75, 1.3, 1.45, 1.6, 1.8, 2.0)    # _fit_resolution: defocus factors of the decoy CTFs
ASTIG_EXTEND = 4                # estimate_ctf: the astigmatism grid (0 - 0.32 x the mean defocus) searched this many
                                # times further out while its largest value wins; 1: never
MAX_TILT_DEG = 30.0             # local-defocus planes steeper than this are not believed (patch_defocus: "not measured").
                                # Tilts that CtfRefine confirmed: up to 15-25 deg (HCN1, one of our sets); TMV's layer lines and
                                # wrong global fits gave planes of 40-60 deg. A tilted collection's steep planes are
                                # believed only through the whole job's agreement (tilted_collection / steep_believed).

# Steep planes on a tilted collection (MotionCtf steep_planes "tilted"; jobs made before it: "off"). One micrograph's
# steep plane is not evidence enough: z = slope / slope_se measures how well the regions agree on a plane, not that its
# magnitude is right, and its null tail is heavy with few regions (pure noise: P(z > 12) 8.4 % with 4 regions, 1.5 %
# with 5, 0.3 % with 6, 0.1 % with 7). One of our untilted data sets of 5,056 micrographs had one 38 deg plane at z 12.4
# (9 regions) where CtfRefine's per-particle defocus says 9.7 deg: applying it would have raised that micrograph's
# defocus error from 133 to 898 A rms. Other untilted sets reach z 7.2 (TMV, EMPIAR-13339: 149 of 221 micrographs
# steep), 8.4 - 11.2 (our sets). So a steep plane is believed only when the collection itself is tilted: at least
# TILTED_MIN measured micrographs (>= STEEP_MIN_REGIONS regions each), of which a share >= TILTED_SHARE reads steep
# (> MAX_TILT_DEG, <= STEEP_MAX_DEG) with z >= STEEP_Z, and >= TILTED_AGREE of those within TILTED_TILT_TOL deg of their
# median tilt and TILTED_AXIS_TOL deg of their mean gradient direction (circular mean); then each micrograph's own steep plane is
# believed when it agrees with them the same way (regions, z, tilt, direction). EMPIAR-10097 (influenza HA on 40 deg
# tilted grids, 100 micrographs): 86 pass (42.0 deg median, 40.2 - 44.1, direction -96 to -90 deg); our set
# above: 1 of 5,056 steep at z >= 12 - not a tilted collection, nothing applied.
STEEP_Z = 12.0
STEEP_MAX_DEG = 65.0
STEEP_MIN_REGIONS = 7
TILTED_MIN = 10
TILTED_SHARE = 0.5
TILTED_AGREE = 0.8
TILTED_TILT_TOL = 6.0
TILTED_AXIS_TOL = 20.0


def plane_stats(pz) -> tuple | None:
    """(tilt deg, gradient direction deg, z = slope / slope_se, regions) of a stored local-defocus plane (patch_defocus /
    MotionCtf meta ctf_patch), or None."""
    try:
        _, bx, by = (float(v) for v in pz["plane"])
        _, sx, sy = (float(v) for v in pz["plane_se"])
    except (KeyError, TypeError, ValueError):
        return None
    sse = math.hypot(sx, sy) / math.sqrt(2)
    slope = math.hypot(bx, by)
    if not (math.isfinite(slope) and math.isfinite(sse)) or sse <= 0:
        return None
    n = len(pz.get("offsets_a") or pz.get("offsets") or [])
    return math.degrees(math.atan(slope)), math.degrees(math.atan2(by, bx)), slope / sse, n


def _steep(st) -> bool:
    return (st is not None and MAX_TILT_DEG < st[0] <= STEEP_MAX_DEG and st[2] >= STEEP_Z
            and st[3] >= STEEP_MIN_REGIONS)


def _angle_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def tilted_collection(patches) -> dict | None:
    """The job-level verdict over its micrographs' stored planes (iterable of ctf_patch dicts): {tilt_deg, axis_deg,
    steep, measured, agree} when the collection is tilted (see STEEP_Z above), else None. Decided again as micrographs
    come (a live job: once enough agree)."""
    return tilted_from_stats([plane_stats(p) for p in patches if p])


def tilted_from_stats(st) -> dict | None:
    """tilted_collection from the planes' plane_stats (None entries: not measured)."""
    meas = [x for x in st if x is not None and x[3] >= STEEP_MIN_REGIONS]
    steep = [x for x in meas if _steep(x)]
    if len(steep) < TILTED_MIN or len(steep) < TILTED_SHARE * len(meas):
        return None
    tilt = float(np.median([x[0] for x in steep]))
    ang = np.radians([x[1] for x in steep])
    axis = math.degrees(math.atan2(np.sin(ang).mean(), np.cos(ang).mean()))
    agree = [x for x in steep if abs(x[0] - tilt) <= TILTED_TILT_TOL and _angle_diff(x[1], axis) <= TILTED_AXIS_TOL]
    if len(agree) < TILTED_AGREE * len(steep):
        return None
    return dict(tilt_deg=round(tilt, 2), axis_deg=round(axis, 1), steep=len(steep), measured=len(meas),
                agree=len(agree))


def steep_believed(pz, verdict: dict | None) -> bool:
    """A micrograph's steep plane is believed: the collection is tilted (verdict: tilted_collection) and the plane
    agrees with it (regions, z, tilt within TILTED_TILT_TOL of the median tilt, direction within TILTED_AXIS_TOL of
    the circular mean direction)."""
    if not verdict:
        return False
    st = plane_stats(pz)
    return bool(_steep(st) and abs(st[0] - verdict["tilt_deg"]) <= TILTED_TILT_TOL
                and _angle_diff(st[1], verdict["axis_deg"]) <= TILTED_AXIS_TOL)


def ice_ring(power: torch.Tensor, apix: float) -> float | None:
    """Water-ring index of a tile power spectrum (power_spectrum, not its square root): mean power in ICE_RING_A over a
    background through ICE_FLANKS_A (log power linear in |k|), minus 1, in %. None when Nyquist does not reach the upper
    flank (pixels larger than ~1.45 A)."""
    t = power.shape[0]
    fy, fx = freqs(t, power.device)
    k = (torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / (t * apix)).flatten()
    p = power.flatten()
    kmax = 0.92 / (2 * apix)                         # clear of the corners and the anti-aliasing roll-off
    (a0, a1), (b0, b1) = ICE_FLANKS_A
    lo = (k >= 1 / a0) & (k <= 1 / a1)
    hi = (k >= 1 / b0) & (k <= min(1 / b1, kmax))
    ring = (k >= 1 / ICE_RING_A[0]) & (k <= 1 / ICE_RING_A[1])
    if not bool(hi.any()) or not bool(ring.any()) or 1 / ICE_RING_A[1] > kmax:
        return None
    # radial means in thin shells (one Fourier pixel), so the fit weights k, not pixel counts
    sh = (k * t * apix).round().long()
    m = lo | hi | ring
    n = torch.zeros(t, device=p.device).index_add_(0, sh[m], torch.ones_like(p[m]))
    s = torch.zeros(t, device=p.device).index_add_(0, sh[m], p[m])
    kk = torch.arange(t, device=p.device, dtype=torch.float32) / (t * apix)
    ok = n > 0
    prof, kk = (s[ok] / n[ok]).cpu().double().numpy(), kk[ok].cpu().double().numpy()
    if not np.all(prof > 0):
        return None
    fl, fh = (kk >= 1 / a0) & (kk <= 1 / a1), (kk >= 1 / b0) & (kk <= min(1 / b1, kmax))
    f = fl | fh
    r = (kk >= 1 / ICE_RING_A[0]) & (kk <= 1 / ICE_RING_A[1])
    if fl.sum() < 2 or fh.sum() < 2 or not r.any():
        return None
    c = np.polyfit(kk[f], np.log(prof[f]), 1)
    return float(100 * (np.mean(prof[r] / np.exp(np.polyval(c, kk[r]))) - 1))


def exposure(mic: torch.Tensor, apix: float, ice: torch.Tensor | None = None, min_ice: float = 0.5,
             min_share: float = 0.1) -> float | None:
    """Mean counts per A^2 of a summed (not normalised) micrograph; None when the values are not counts (mean not
    above the standard deviation: normalised or background-subtracted images). ice (h, w): P(ice) over the whole
    micrograph (junk masking) - the mean over the pixels where it is >= min_ice (the micrograph pooled to the map's
    grid), when they are at least min_share of it; else the whole micrograph's."""
    m, s = float(mic.mean()), float(mic.std())
    if not (m > s > 0 or (m > 0 and s == 0)):
        return None
    if ice is not None:
        w = (ice >= min_ice).float()
        if float(w.mean()) >= min_share:
            pooled = gpu.adaptive_avg_pool(mic.float()[None, None], tuple(ice.shape))[0, 0]   # (MPS: sizes it divides)
            m = float((pooled * w).sum() / w.sum())
    return m / apix ** 2


def relative_thickness(exposures, mfp_a: float = ICE_MFP_A) -> np.ndarray:
    """Ice thickness (A) above the job's thinnest ice from each micrograph's exposure (counts / A^2; NaN where
    unknown): mfp ln(I_ref / I), I_ref the 98th percentile (the brightest micrographs; the largest with fewer than
    10). NaN for all without at least 2 exposures or with mfp 0."""
    e = np.asarray(exposures, float)
    out = np.full(len(e), np.nan)
    ok = np.isfinite(e) & (e > 0)
    ref = ice_reference(e)
    if ref is None or not mfp_a:
        return out
    out[ok] = mfp_a * np.log(ref / e[ok])
    return out


def ice_reference(exposures) -> float | None:
    """relative_thickness's I_ref; None without at least 2 exposures."""
    e = np.asarray(exposures, float)
    e = e[np.isfinite(e) & (e > 0)]
    if len(e) < 2:
        return None
    return float(np.percentile(e, 98)) if len(e) >= 10 else float(e.max())


def tile_ice(ice: torch.Tensor, shape, tile: int = 512, origin=(0, 0), full=None) -> torch.Tensor:
    """Mean of an ice-probability map over each half-overlapping tile of power_spectrum: (rows * cols,) in its order.
    ice (h, w) covers the whole micrograph (regions.RegionMap: P(ice) at ~17 A/px); shape is the (sub-)image the tiles
    are cut from, at `origin` (row, col) in a micrograph of shape `full` (default: the image itself)."""
    ny, nx = shape
    fy_, fx_ = full or shape
    st = tile // 2
    nr, nc = (ny - tile) // st + 1, (nx - tile) // st + 1
    if nr < 1 or nc < 1:
        return torch.ones(0, device=ice.device)
    s = (torch.arange(8, device=ice.device, dtype=torch.float32) + 0.5) * tile / 8      # 8 x 8 points in a tile
    y = origin[0] + (torch.arange(nr, device=ice.device) * st)[:, None].float() + s[None]       # (nr, 8)
    x = origin[1] + (torch.arange(nc, device=ice.device) * st)[:, None].float() + s[None]       # (nc, 8)
    gy = (y / fy_ * 2 - 1)[:, None, :, None].expand(nr, nc, 8, 8)
    gx = (x / fx_ * 2 - 1)[None, :, None, :].expand(nr, nc, 8, 8)
    grid = torch.stack([gx, gy], -1).reshape(1, nr * nc * 8, 8, 2)
    v = torch.nn.functional.grid_sample(ice.float()[None, None], grid, mode="bilinear", padding_mode="border",
                                        align_corners=False)
    return v.reshape(nr * nc, 64).mean(1)


# Junk masking (MotionSettings.junk_mask): tiles of the power spectrum whose mean P(ice) is below TILE_ICE are left out of
# the CTF fit, the water-ring index and each local-defocus region; fewer than MIN_TILES kept (or < MIN_TILE_SHARE of them):
# all tiles, as before (a micrograph that is mostly carbon or thick ice still gets a fit). Measured on our D2 set (see
# MotionSettings.junk_mask).
TILE_ICE = 0.5
MIN_TILES = 4
MIN_TILE_SHARE = 0.15


def tile_keep(ice: torch.Tensor | None, shape, tile: int = 512, origin=(0, 0), full=None,
              min_ice: float = TILE_ICE, min_tiles: int = MIN_TILES, min_share: float = MIN_TILE_SHARE):
    """(keep (n,) bool or None, share kept): the tiles power_spectrum uses under junk masking; None = all tiles (no map,
    or too few ice tiles)."""
    if ice is None:
        return None, None
    v = tile_ice(ice, shape, tile, origin, full)
    if not len(v):
        return None, None
    keep = v >= min_ice
    k = int(keep.sum())
    if k < min_tiles or k < min_share * len(v):
        return None, None
    return keep, k / len(v)


def power_spectrum(mic: torch.Tensor, apix: float, tile: int = 512, keep: torch.Tensor | None = None) -> torch.Tensor:
    """Mean |FT|^2 of half-overlapping, mean-subtracted, edge-tapered tiles: (tile, tile//2+1).
    Keep the overlapping tiles as a view; only a batch is copied and tapered (at most 64 tiles in memory).
    keep: (rows * cols,) bool - only these tiles (junk masking: tile_keep).
    """
    st = tile // 2
    tiles = mic.unfold(0, tile, st).unfold(1, tile, st)
    nrows, ncols = tiles.shape[:2]
    r = torch.arange(tile, device=mic.device, dtype=torch.float32)
    edge = torch.clamp(torch.minimum(r, tile - 1 - r) / (tile * 0.05), max=1.0)
    win = (torch.sin(0.5 * math.pi * edge) ** 2)
    ps = torch.zeros(tile, tile // 2 + 1, device=mic.device)
    use = (torch.arange(nrows * ncols, device=mic.device) if keep is None
           else keep.to(mic.device).nonzero()[:, 0])
    for i in range(0, len(use), 64):
        idx = use[i:i + 64]
        t = tiles[idx // ncols, idx % ncols]
        t -= t.mean((1, 2), keepdim=True)
        t = t.to(torch.promote_types(t.dtype, win.dtype))  # preserve float32 tapering of float16 micrographs
        t *= win[None, :, None]
        t *= win[None, None, :]
        ps += torch.fft.rfft2(t).abs().pow(2).sum(0)
    return ps / max(1, len(use))


def _ctf2(du, dv, ang, optics, fy, fx, box_a, at=None, ph=None):
    """CTF^2 on the half-plane grid for parameter vectors du, dv (A), ang (deg): (m, ny, nx); at: flat indices of
    the pixels wanted ((m, len(at)): a precomputed index, not a boolean mask that waits for the GPU every call); ph: the
    phase plate's shift (deg; a number or (m,)), None: none."""
    m = len(du)
    p = torch.zeros(m, 6, device=fy.device)
    p[:, 0], p[:, 1], p[:, 2], p[:, 5] = du, dv, ang, 1.0
    if ph is not None:
        p[:, 3] = ph
        if at is not None:
            # The phase grid multiplies the candidate count. Evaluate only the selected pixels,
            # using the same convention as ctf_2d (unit scale and no B-factor here).
            from .optics import ctf_phase
            chi, _ = ctf_phase(p, optics, fx[at % len(fx)], fy[at // len(fx)], box_a)
            return chi.sin().square()
    c = ctf_2d(p, optics, fy, fx, box_a, bfactor=False).pow(2)          # (no B-factor: no test for one, no sync)
    return c if at is None else c.flatten(1)[:, at]


def _where(mask: torch.Tensor) -> torch.Tensor:
    """Flat indices of a boolean mask (row-major: the order of x[mask])."""
    return mask.flatten().nonzero()[:, 0]


def _basis(kn: torch.Tensor, deg: int) -> torch.Tensor:
    """Polynomial basis of normalised frequency (..., deg+1)."""
    return torch.stack([kn ** j for j in range(deg + 1)], -1)


def _f64(*t):
    """Tensors in float64 for the CTF least-squares fits (Intel GPUs without float64, Apple MPS: on the CPU)."""
    dev = "cpu" if t[0].device.type in ("xpu", "mps") else t[0].device
    return [x.to(dev).double() for x in t]          # (move first: MPS takes no float64 copy)


def _fit_score(y, c2, B, de: int | None = None):
    """y (P,) data, c2 (m, P) candidate CTF^2, B (P, d) smooth basis. Fits y ~ B a + (B e) * c2 by least squares
    (background and envelope smooth in k) and returns the explained fraction of variance (m,).
    Normal equations in float64, built from GEMMs over P without forming the design matrices X = [B, B c2]
    (m, P, 2d): X^T X = [[B^T B, B^T C B], [B^T C B, B^T C^2 B]] with C = diag(c2), the products from c2 @ (B_a B_b)
    (P, d^2), and the residual from y^T y - sol^T X^T y; solve_ex: no host sync. Same optima as the float32 batched
    lstsq it replaces on the GPU (8 beta-gal micrographs: identical defocus, astigmatism, angle, fit resolution and
    score, patch tilt within 0.001 deg), estimate_ctf + patch_defocus 2.4 -> 0.4 s per micrograph. On the CPU that
    lstsq (gelsy, rcond eps * P) dropped basis columns and found other optima (defocus 4.6 instead of 10.9 um). Float32
    normal equations moved the optima. de: the envelope takes B's first de columns (a lower degree than the
    background's; default all)."""
    dev = y.device
    yd, cd, Bd = _f64(y, c2, B)
    m, d = len(cd), Bd.shape[1]
    de = d if de is None else min(d, int(de))
    BB = (Bd[:, :, None] * Bd[:, None, :]).reshape(len(Bd), d * d)                       # (P, d^2)
    mm = gpu.long_mm                                                                     # (rocBLAS: split K by hand)
    cB = mm(cd, BB).view(m, d, d)[:, :, :de]                                             # B^T C Be
    G = torch.cat([torch.cat([mm(Bd.T, Bd).expand(m, d, d), cB], 2),
                   torch.cat([cB.transpose(1, 2), mm(cd * cd, BB).view(m, d, d)[:, :de, :de]], 2)], 1)
    r = torch.cat([mm(Bd.T, yd[:, None])[:, 0].expand(m, d), mm(cd, Bd[:, :de] * yd[:, None])], 1)  # X^T y
    sol = torch.linalg.solve_ex(G, r[..., None])[0][..., 0]
    rss = yd @ yd - (sol * r).sum(1)
    sc = 1 - rss / len(yd) / yd.var()
    sc = torch.where(torch.isfinite(sc), sc, torch.zeros_like(sc))   # (a singular candidate explains nothing: NaN
    #                                                                   would win _search_ctf's `<= best` test)
    if CTF_ENVELOPE != "free":                       # the Thon-ring amplitude (Be e) is never negative
        e = sol[:, d:]
        if CTF_ENVELOPE == "mean":
            ok = e @ Bd[:, :de].mean(0) > 0
        else:                                          # "min": on 32 points across the band (B's kn: 0 .. 1)
            g = _basis(torch.linspace(0, 1, 32, device=Bd.device, dtype=Bd.dtype), de - 1)
            ok = (e @ g.T).amin(1) >= 0
        sc = torch.where(ok, sc, torch.zeros_like(sc))
    return sc.float().to(dev)


def spot_mask(ps: torch.Tensor, k: torch.Tensor, z: float = 6.0, grow: int = 1) -> torch.Tensor:
    """True where a spectrum pixel is part of a sharp peak that is no Thon ring: more than z robust standard deviations
    (1.4826 MAD) above the median of its ring of equal |k| (one Fourier pixel wide), grown by `grow` pixels - the
    layer lines of filaments (TMV: 23 / 11.5 / 7.7 A), crystalline ice spots, detector artefacts. Thon rings are
    (near-)circular, so they move the whole ring and stay; spots fill a few pixels of it. z 0: nothing masked."""
    if not z:
        return torch.zeros_like(ps, dtype=torch.bool)
    r = torch.round(k / k[0, 1]).long()               # ring index: |k| in Fourier pixels
    nr = int(r.max()) + 1
    v = gpu.exact(ps.flatten())                    # (float64 sort key; on the CPU for MPS)
    rf = r.flatten().to(v.device)
    cnt = torch.bincount(rf, minlength=nr)
    mid = (torch.cumsum(cnt, 0) - cnt + cnt // 2).clamp(max=len(v) - 1)

    def ring_median(x):                              # sorted by ring, then value (float64 key: ring + value in [0, 1))
        key = rf + 0.999 * (x - x.min()) / (x.max() - x.min() + 1e-300)
        return x[torch.argsort(key)][mid]
    med = ring_median(v)
    mad = ring_median((v - med[rf]).abs())
    bad = (v > med[rf] + z * 1.4826 * mad[rf].clamp_min(1e-12)) & (cnt[rf] >= 16)
    bad = bad.view_as(ps).to(ps.device)
    if grow:                                         # and their neighbours
        bad = torch.nn.functional.max_pool2d(bad.float()[None, None], 2 * grow + 1, 1, padding=grow)[0, 0] > 0
    return bad


def check_ctf_search(df_range, res_lo: float, res_hi: float,
                     names=("defocus_min_a", "defocus_max_a", "ctf_res_lo_a")) -> None:
    """A CTF search's defocus range (A) and fit band (A), or a ValueError that says what is wrong. A range from 0 failed
    every micrograph in the log-spaced scan (math domain error), and a reversed one ran and put every fit "at a bound"
    (pipeline.ctf_fit_failed), so Curate left out every micrograph. names: the job's settings for the range's ends and
    the band's low end (TomoMotionCtf: df_min_a, df_max_a, res_lo_a)."""
    lo, hi = (float(x) for x in df_range)
    if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo < hi):
        raise ValueError(f"defocus search range {lo:g} - {hi:g} A: it must run from a defocus above 0 "
                         f"({names[0]}, nearest to focus) to a larger one ({names[1]})")
    if not (float(res_lo) > float(res_hi) > 0):
        raise ValueError(f"CTF fit band {res_lo:g} - {res_hi:g} A: the low-resolution end ({names[2]}) must be "
                         "the larger number, both above 0")


CTF_TILE_MIN = 256      # the smallest spectrum tile estimate_ctf fits on (ctf_tile). One tile of a synthetic micrograph
                        # (tests/test_ctf_null.micrograph, 1.06 / 2 / 4.24 A/px, 8,000 / 25,000 A, contrast 0.1 / 0.3,
                        # 4 seeds; MotionCtf's checks; the null is not measured below ~1,024 px): 128 px - 4 of 33 fits
                        # the checks trusted were off by more than 1,000 A (up to 22,900); 192 px - 1 of 43 (2,760 A);
                        # 256 - 480 px - none of 45 - 48 per size (median error 13 - 26 A, at most 348); 512 px: 48
                        # trusted, median 16 A, at most 65


def ctf_tile(shape, tile: int = 512) -> int:
    """The spectrum tile for a micrograph of shape (ny, nx): `tile`, or the largest even size that fits a smaller
    micrograph (a heavily binned movie: a K2 at bin 8 is 464 x 480, a 2k camera at bin 5 is 409 px; a 480 px image made
    power_spectrum's unfold raise and the MotionCtf job fail). ValueError below CTF_TILE_MIN: too small for a fit."""
    if int(tile) < CTF_TILE_MIN:
        raise ValueError(f"a CTF fit needs a spectrum tile of at least {CTF_TILE_MIN} px, not {int(tile)}")
    side = int(min(shape[-2:]))
    if side >= tile:
        return tile
    t = side // 2 * 2
    if t < CTF_TILE_MIN:
        raise ValueError(f"the micrograph ({shape[-2]} x {shape[-1]} px) is smaller than the {CTF_TILE_MIN} px a CTF fit "
                         f"needs: bin the movies less, or use ctf none")
    return t


CTF_BAND_MIN_SHELLS = 8  # Fourier shells of the spectrum tile in the fit band (res_lo to res_hi or Nyquist) at least


def ctf_band_check(tile: int, apix: float, res_lo: float, res_hi: float) -> None:
    """ValueError (the movie skipped, said why) when the fit band holds fewer than CTF_BAND_MIN_SHELLS shells of the
    tile: a pixel whose Nyquist is near or past res_lo (16 A/px: Nyquist 32 A, outside a 30 A band) left the band empty
    and the fit raised RuntimeError, which failed the whole MotionCtf job."""
    hi = min(1.0 / float(res_hi), 1.0 / (2.0 * float(apix)))
    shells = (hi - 1.0 / float(res_lo)) * tile * float(apix)
    if shells < CTF_BAND_MIN_SHELLS:
        raise ValueError(f"the CTF fit band {res_lo:g} - {max(float(res_hi), 2 * float(apix)):.1f} A holds "
                         f"{max(shells, 0):.0f} spectrum shells at {apix:g} A/px on a {tile} px tile (at least "
                         f"{CTF_BAND_MIN_SHELLS}): the pixel's Nyquist ({2 * float(apix):.1f} A) is too close to "
                         "ctf_res_lo_a - bin the movies less, raise ctf_res_lo_a, or use ctf none")


def estimate_ctf(mic: torch.Tensor, apix: float, optics: Optics, res_lo: float = 30.0, res_hi: float = 4.2,
                 df_range=(1000.0, 50000.0), tile: int = 512, deg: int = 4, spot_z: float = 6.0,
                 ice: torch.Tensor | None = None, search_deg: int | None = None,
                 env_deg: int | None = None, phase=None, phase_shift: str | None = None) -> CTFFit:
    """Per-micrograph defocus and astigmatism. The tile power spectrum (sqrt, so Thon-ring amplitude does not
    vanish under the background) is modelled as background(k) + envelope(k) * CTF^2(k, theta) with background and
    envelope low-order polynomials in |k| solved by least squares for every candidate CTF (variable projection);
    the CTF maximising the explained variance between res_lo and res_hi wins: a 1D defocus scan on circular rings,
    then astigmatism (magnitude x angle grid), then a local grid refinement. Sharp spectrum peaks (spot_mask: filament
    layer lines, ice spots) are left out. res_hi 4.2 A, just short of the 3.7 A ice ring: close to focus 30-5 A holds
    only 3-4 rings (TMV, EMPIAR-13339, 0.35-0.85 um); against CtfRefine with a +-4.5 um search, right within 300 A
    40 % -> 53 % (spot mask) -> 73 % (and 4.2 A) of 187 micrographs; HCN1 and another set (100 micrographs each): unchanged (32 / 29 ->
    33 A median). ice (h, w): P(ice) over the micrograph (junk masking: tiles mostly not ice left out, tile_keep);
    the fit's ice_share says how many were used. deg: the background degree of the ring-window test
    (_fit_resolution, deg + 2); the search's degrees are CTF_SEARCH_DEGS (search_deg: one background degree only) and
    CTF_ENV_DEG (env_deg). A fit with < CTF_MIN_RINGS rings is searched again at the higher degrees (~3x the time
    for such micrographs) and replaced only when more of the retry's decoy-tested ring windows hold (lead).
    phase (lo, hi) deg: a phase plate's shift is fitted with the defocus (_search_ctf: PHASE_STEP_DEG grid in the defocus
    scan, then refined; CTFFit.phase_shift). With no mode, supplying a range means fit, as before. phase_shift:
    fit searches the positive half cycle. MotionCtf resolves auto to fit on positive movie metadata.
    Without that evidence auto is exactly off, including the search and its diagnostics."""
    check_ctf_search(df_range, res_lo, res_hi)
    mode = phase_shift if phase_shift is not None else ("off" if phase is None else "fit")
    if mode not in ("auto", "off", "fit"):
        raise ValueError("phase_shift must be auto, fit or off")
    phase = check_phase_range((0., 180.) if phase is None else phase, legacy=phase_shift is None) \
        if mode == "fit" else None
    dev = mic.device
    tile = ctf_tile(mic.shape, tile)
    ctf_band_check(tile, apix, res_lo, res_hi)
    keep, share = tile_keep(ice, mic.shape, tile)
    ps = power_spectrum(mic, apix, tile, keep)
    ring = ice_ring(ps, apix)
    ps = ps.sqrt()
    fy, fx = freqs(tile, dev)
    box_a = tile * apix
    k = torch.sqrt((fy[:, None] / box_a) ** 2 + (fx[None, :] / box_a) ** 2)
    ed = CTF_ENV_DEG if env_deg is None else env_deg
    rhi = max(res_hi, 2 * apix)
    from .pipeline import BOUND_RATIO
    degs = CTF_SEARCH_DEGS if search_deg is None else (search_deg,)

    def fitted(sd, **search):                        # search at background degree sd, then its ring windows
        starts = [] if phase is not None else None
        r = _search_ctf(ps, k, fy, fx, box_a, optics, res_lo, res_hi, df_range, sd, spot_z, ed, phase=phase,
                        starts=starts, **search)
        out = (sd, r) + _fit_resolution(ps, k, r[1], r[2], r[3], optics, fy, fx, box_a, res_lo, deg, keep=~r[4],
                                        ph=r[5])
        if starts is None:
            return out
        # phase plate: the start whose rings hold best (PHASE_CHOICE), those inside the defocus range first (a start
        # walked out of it fails at a bound however many windows it holds)
        inside = lambda a: df_range[0] * BOUND_RATIO < 0.5 * (a[1] + a[2]) < df_range[1] / BOUND_RATIO
        rank = lambda o: (inside(o[1]), o[3]["lead"])
        for a in starts[1:]:
            if _same_start(a, r):
                continue
            alt = (sd, a) + _fit_resolution(ps, k, a[1], a[2], a[3], optics, fy, fx, box_a, res_lo, deg, keep=~a[4],
                                            ph=a[5])
            if rank(alt) > rank(out):
                out = alt
        return out
    best = fitted(degs[0])
    lead0 = best[3]["lead"]
    if phase is not None and len(degs) > 1 and lead0 < NULL_SKIP_WINDOWS:
        # a phase plate: every other degree when the first fit's rings do not hold far (PHASE_DEGREES)
        for sd in degs[1:]:
            alt = fitted(sd)
            m = 0.5 * (alt[1][1] + alt[1][2])
            if df_range[0] * BOUND_RATIO < m < df_range[1] / BOUND_RATIO and alt[3]["lead"] >= NULL_WINDOWS \
                    and alt[3]["lead"] > best[3]["lead"]:
                best = alt
    elif len(degs) > 1 and ctf_rings(0.5 * (best[1][1] + best[1][2]), optics, res_lo, rhi) < CTF_MIN_RINGS:
        for sd in degs[1:]:
            alt = fitted(sd)
            m = 0.5 * (alt[1][1] + alt[1][2])
            if not df_range[0] * BOUND_RATIO < m < df_range[1] / BOUND_RATIO:
                continue                             # at a bound: no evidence
            # the same test for both defoci (_fit_resolution: one degree-(deg + 2) background, decoy-tested ring
            # windows from res_lo): the retry wins only when more of its rings hold, and at least NULL_WINDOWS
            if alt[3]["lead"] >= NULL_WINDOWS and alt[3]["lead"] > lead0:
                best = alt
                break
    # Very near focus the circular scan can have many almost equal peaks. Walking them
    # before fitting astigmatism can collapse distinct phases into one unsupported fit.
    # Retry below the minimum support of a competing fit, with the same in-range and decoy tests.
    if phase_shift == "fit" and best[3]["lead"] < NULL_WINDOWS:
        alt = fitted(degs[0], rescue=True)
        m = 0.5 * (alt[1][1] + alt[1][2])
        if df_range[0] * BOUND_RATIO < m < df_range[1] / BOUND_RATIO and alt[3]["lead"] >= NULL_WINDOWS:
            best = alt
    sd, (sc, du, dv, an, spots, ph), fit_res, prof = best
    if phase_shift == "fit" and ambiguous_phase(ph):
        # Never attach a zero phase to defocus/astigmatism optimised for a different CTF.
        # Refit from scratch and retain the rejected solution only as a diagnostic.
        plain = estimate_ctf(mic, apix, optics, res_lo, res_hi, df_range, tile, deg, spot_z,
                             ice=ice, search_deg=search_deg, env_deg=env_deg, phase_shift="off")
        plain.phase_test = dict(applied=False, reason="ambiguous_sign", phase_deg=ph)
        return plain
    prof["lead_first"] = lead0                       # the first degree's fit's lead (the retry compared against it)
    return CTFFit(du, dv, an, fit_res, sc, prof, ice_ring=ring, ice_share=share,
                  rings=ctf_rings(0.5 * (du + dv), optics, res_lo, rhi), search_deg=sd, phase_shift=ph,
                  phase_range=None if phase is None else tuple(phase))


# Phase plate (estimate_ctf phase; MotionSettings.phase_shift). The CTF is sin(chi + amplitude-contrast phase +
# phase shift); a Volta plate's shift drifts from micrograph to micrograph (30 - 120 deg over a session), so it is fitted
# per micrograph with the defocus, as CTFFIND's phase search does. The defocus scan is run on a grid of phases
# PHASE_STEP_DEG apart (a 10 deg error moves the rings by 1 / 18 of a period: the right defocus still wins its column),
# astigmatism at the best phase, then the local refinement alternates defocus / angle steps with phase steps
# PHASE_REFINE_DEG (each pass +-4 steps). Synthetic micrographs (300 kV, Cs 0.01 mm, 1.053 A/px, 2048^2, 0.3 - 1.5 um,
# shifts 0 - 120 deg, Cs 0.01 and 2.7 mm: 40; MotionCtf's checks; RTX PRO 4000): none failed, |defocus error| median
# 3 A (Cs 0.01) and 7 A (Cs 2.7), max 22 A, phase error median 0.25 / 0.5 deg, max 2.3 deg (before the fixes, same
# card: defocus median 3.9 / 4.1 A, max 22 A; phase 0.25 deg median, but one micrograph without a shift
# came out at 180 deg - same power, opposite sign); fitted without a phase, 23 of the 32 with a shift failed and the
# other 9 were 280 - 1,130 A off. 1.2 s per fit (median) on the RTX PRO 4000 (0.6 s, max 2.8 s near focus, on an RTX
# 5090; 0.13 - 0.46 s without). EMPIAR-10269 (Volta, 235 micrographs, Cs 0.01 mm, 1.053 A/px), one RTX PRO 4000:
#   before the fixes   38 failed (17 at the 1,000 A bound), fit resolution of the fits that hold 3.65 A, 0 at 180 deg
#   fixes, no fold     21 failed (1 at the bound), 3.72 A, 10 fits that hold at 180 deg (the window's end)
#   fixes + fold       29 failed (3 at a bound), 3.68 A, 0 at 180 deg; shifts 46 - 125 deg (5 - 95 %), 3.2 s each
# The fold is kept: a fit held at the window's end passes with the CTF's sign flipped (inverted contrast after
# correction, nothing flags it); the fold turns those into failures the user sees (Curate, RefitCtf). Without a phase:
# 126 failed at amplitude contrast 0.7, 80 at 0.95, 5.27 A (RTX 5090).
# CTF^2 has a period of 180 deg in the phase, the CTF's sign 360: the range is one half period (PHASE_WINDOW).
PHASE_STEP_DEG = 10.0
PHASE_REFINE_DEG = (3.0, 1.0, 0.25)
PHASE_PRE = 12          # the scan's best local maxima walked up the ridge (_walk_ridge) before the PHASE_STARTS best
                        # distinct ones are refined: the scan's maxima differ by ~1e-4 in score near focus, so their order
                        # says little (the Cs 2.7 mm 3,000 A / 60 deg micrograph's true basin was the scan's 5th)
# PHASE_DEGREES: with a phase plate every background degree (CTF_SEARCH_DEGS) is searched when the first one's fit has
# fewer than NULL_SKIP_WINDOWS ring windows, and the fit whose windows hold furthest wins (not only near focus, as without
# a phase: the shift is one more way for a wrong defocus to fit a degree-4 background - an EMPIAR-10269 micrograph at
# 6,100 A / 66 deg, 12 windows at degree 8, came out at degree 4 as 1,666 A / 179 deg with 1 window)
PHASE_APART = 0.2       # refined starts at least this far apart in ln(defocus), and the best with CTF_MIN_RINGS rings
                        # among them: on the EMPIAR-10269 Volta micrographs the near-focus maxima (1,000 - 1,700 A, a
                        # ring or two that the background stands in for) took every start, and micrographs at 4,000 -
                        # 6,000 A came out at ~1,600 A / 175 deg (1 ring window) on one GPU and right on another
PHASE_STARTS = 3        # the scan's best local maxima refined each (one alone: a synthetic 3,000 A / 60 deg micrograph at
                        # Cs 2.7 mm went to 2,161 A / 127 deg, scored below the truth: the scan's best was a wrong peak)
PHASE_SCAN_N = 400      # defocus values of the phase search's scan (as the plain scan's). 200 (2 % steps) took a
                        # synthetic 3,000 A / 60 deg micrograph to 3,253 A / 30.5 deg: near focus a defocus error and a
                        # phase error trade along a ridge
# PHASE_CHOICE: among the refined starts the one with the most decoy-tested ring windows (lead) wins, the score breaks
# ties: near focus at a high background degree the polynomials stand in for a ring or two and a start at ~1,000 A
# outscored the truth (Cs 2.7 mm, 3,000 A / 60 deg: 1,040 A / 176 deg at 0.886 with 1 window vs 0.883)
PHASE_WALK = 12         # joint (mean defocus, phase) steps per refinement round while the score rises. One step per
                        # round left the Cs 2.7 mm 3,000 A / 60 deg micrograph's 3 starts on the ridge's flat side
                        # (2,104 A / 130 deg, scored below the truth; the scan's maxima all within 0.0003 of each other)


# PHASE_WINDOW: the grid omits the repeated endpoint of a full half-cycle. A refinement
# step past 180 may fold to the low end. Both ends are therefore checked on the final fit.
PHASE_SIGN_MARGIN_DEG = 10.0  # fixed even when a narrow phase range gives a finer grid


def ambiguous_phase(phase_deg: float) -> bool:
    """Reject the signed solution within the fixed margin of either sign boundary, inclusive.
    Power repeats after 180 degrees, but the signed CTF reverses. Even a small error in the
    fitted phase or amplitude contrast can put a solution on the opposite branch."""
    return not PHASE_SIGN_MARGIN_DEG < phase_deg < 180.0 - PHASE_SIGN_MARGIN_DEG


def check_phase_range(phase, *, legacy=False) -> tuple[float, float]:
    """Positive plate branch in degrees. Older explicit phase_plate windows could be offset."""
    try:
        lo, hi = (float(x) for x in phase)
    except (TypeError, ValueError):
        raise ValueError(f"phase search range {phase!r}: two numbers (deg), phase_min_deg and phase_max_deg") from None
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError(f"phase search range {lo:g} - {hi:g} deg: phase_min_deg must not be above phase_max_deg")
    if hi - lo > 180.0 + 1e-9:
        raise ValueError(f"phase search range {lo:g} - {hi:g} deg: at most 180 deg wide (the CTF's power repeats every "
                         "180 deg with the opposite sign, so a wider range holds two shifts of opposite contrast); "
                         "0 - 180 holds a Volta plate's shift")
    if not legacy and (lo < 0.0 or hi > 180.0):
        raise ValueError("phase search range must be within 0 - 180 deg for the plate's sign convention")
    return lo, hi


def _phase_grid(phase, dev) -> torch.Tensor:
    """The phase scan grid: at most PHASE_STEP_DEG apart, from lo to hi, omitting hi for a full
    half-period window (hi is lo's power again: PHASE_WINDOW)."""
    lo, hi = phase
    full = hi - lo >= 180.0 - 1e-6
    n = max(1, int(math.ceil((hi - lo) / PHASE_STEP_DEG - 1e-9)) + (0 if full else 1))
    if n == 1:
        return torch.tensor([lo], device=dev)
    return torch.arange(n, device=dev, dtype=torch.float32) * ((hi - lo) / n) + lo if full else \
        torch.linspace(lo, hi, n, device=dev)


def _phase_step(P: torch.Tensor, phase) -> torch.Tensor:
    """Phases of the refinement's steps kept inside the window (PHASE_WINDOW). A full half-period window folds a step
    past its upper end to its start (181 -> 1 deg: the same power, and the reading a plate's shift has - it rises from
    0), never the other way (a step below the start stays there: -2 -> 0, not 178); a narrower window clamps."""
    lo, hi = phase
    if hi - lo >= 180.0 - 1e-6:
        P = torch.where(P >= lo + 180.0, P - 180.0, P)
    return P.clamp(lo, hi)


def _same_start(a, r) -> bool:
    """Two refined starts of the phase search that are one fit: defocus U and V within 20 A together, the phase within
    2 deg, and the astigmatism axes within 2 deg (mod 180) unless both are nearly round (< 20 A: no axis to speak of)."""
    if abs(a[1] - r[1]) + abs(a[2] - r[2]) >= 20.0 or abs(a[5] - r[5]) >= 2.0:
        return False
    round_ = abs(a[1] - a[2]) < 20.0 and abs(r[1] - r[2]) < 20.0
    return round_ or abs((a[3] - r[3] + 90.0) % 180.0 - 90.0) < 2.0


PHASE_CHUNK = 768               # _search_ctf with a phase plate: candidates scored per call at most ...
PHASE_CHUNK_BYTES = 48          # ... and bytes per candidate and band pixel (float64 CTF^2, its square, float32 CTF^2,
                                # GEMM workspace), against a quarter of the free memory (engine.gpu_free)


def phase_chunk(n_pixels: int, dev) -> int:
    """Candidates a phase-plate search scores per _fit_score call: 24 (the plain search's) .. PHASE_CHUNK on a GPU; 24
    on the CPU (768 needed ~1.2 GB at 1.9 A/px against 38 MB, and the host memory is shared)."""
    if not gpu.is_gpu(dev):
        return 24
    from .engine import gpu_free
    return int(max(24, min(PHASE_CHUNK, 0.25 * gpu_free(dev) // max(1, n_pixels * PHASE_CHUNK_BYTES))))


def _search_ctf(ps, k, fy, fx, box_a, optics, res_lo, res_hi, df_range, deg, spot_z, env_deg=None, phase=None,
                starts=None, rescue=False):
    """estimate_ctf's search on a sqrt tile power spectrum ps: (score, defocus U, V, angle, spot mask, phase shift deg
    or None). phase (lo, hi) deg: the phase plate's shift searched with the defocus (PHASE_STEP_DEG above); None: none
    (as before it existed, value for value). starts (a list): every refined start of the phase search appended, best
    score first."""
    dev = ps.device
    spots = spot_mask(ps, k, spot_z)
    band = (k >= 1 / res_lo) & (k <= 1 / res_hi) & ~spots
    y = ps[band]
    y = (y - y.mean()) / y.std()
    kn = (k[band] - 1 / res_lo) / (1 / res_hi - 1 / res_lo)
    B = _basis(kn, deg)
    at = _where(band)
    # a phase plate's search scores ~5x the candidates of a plain one; 24 a call made it launch-bound (EMPIAR-10269:
    # 3,031 _fit_score calls per fit). Its candidates go in batches sized from free memory (PHASE_CHUNK_BYTES each, at
    # most PHASE_CHUNK); the plain search keeps 24 (its fits stay value for value).
    pchunk = phase_chunk(len(y), dev) if phase is not None else 24

    def score(du, dv, ang, chunk=None, ph=None):
        chunk = chunk or (24 if ph is None else pchunk)
        out = []
        for i in range(0, len(du), chunk):
            p = ph if ph is None or not torch.is_tensor(ph) else ph[i:i + chunk]
            c2 = _ctf2(du[i:i + chunk], dv[i:i + chunk], ang[i:i + chunk], optics, fy, fx, box_a, at, ph=p)
            out.append(_fit_score(y, c2, B, None if env_deg is None else env_deg + 1))
        return torch.cat(out)

    # 1) mean defocus, no astigmatism (log-spaced scan; with a phase plate on a grid of phases)
    d = torch.exp(torch.linspace(math.log(df_range[0]), math.log(df_range[1]), 400, device=dev))
    ph0 = None
    if phase is None:
        s = score(d, d, torch.zeros_like(d))
        d0 = float(d[s.argmax()])
    else:
        P = _phase_grid(phase, dev)
        d = torch.exp(torch.linspace(math.log(df_range[0]), math.log(df_range[1]), PHASE_SCAN_N, device=dev))
        D, Pg = torch.meshgrid(d, P, indexing="ij")
        D, Pg = D.flatten(), Pg.flatten()
        s = score(D, D, torch.zeros_like(D), ph=Pg)
        # the scan's PHASE_STARTS best local maxima over (defocus, phase), each refined; the best refined one wins
        # by score here; estimate_ctf chooses among them by their ring windows (PHASE_CHOICE)
        peaks = _scan_maxima(s.view(len(d), len(P)), phase, PHASE_PRE * (2 if rescue else 1))
        pre = [(float(s[j]), float(D[j]), float(Pg[j])) for j in peaks]
        if not rescue:
            pre = [_walk_ridge(score, *r, phase, dev) for r in pre]
        # those the walk left inside the defocus range first (one walked out of it fails at a bound: it must not take
        # the place of a start inside), then by score
        from .pipeline import BOUND_RATIO
        inside = lambda dm: df_range[0] * BOUND_RATIO < dm < df_range[1] / BOUND_RATIO
        pre.sort(key=lambda r: (not inside(r[1]), -r[0]))
        kept = []                                    # the PHASE_STARTS best ones PHASE_APART apart in defocus
        for r in pre:
            # In the rescue search, also keep different phase basins at similar
            # defocus. Refine these directly with astigmatism, before any ridge walk.
            if all(abs(math.log(r[1] / q[1])) > PHASE_APART or
                   (rescue and abs((r[2] - q[2] + 90.) % 180. - 90.) >= 3 * PHASE_STEP_DEG) for q in kept):
                kept.append(r)
            if len(kept) == PHASE_STARTS * (2 if rescue else 1):
                break
        pinned = [r for r in pre if ctf_rings(r[1], optics, res_lo, res_hi) >= CTF_MIN_RINGS]
        if pinned and pinned[0] not in kept and not any(q in pinned for q in kept):
            kept.append(pinned[0])                   # and the best with rings enough to pin the defocus (PHASE_APART)
        out = [_search_phase(score, *r, phase, dev, spots) for r in kept]
        out.sort(key=lambda r: (not inside(0.5 * (r[1] + r[2])), -r[0]))
        if starts is not None:
            starts.extend(out)
        return out[0]
    # 2) astigmatism: magnitude x angle around d0
    best = (float(s.max()), d0, d0, 0.0)
    for span, step_a in ((0.08, 15.0), (0.02, 5.0)):
        mean = 0.5 * (best[1] + best[2])
        means = torch.linspace(mean * (1 - span), mean * (1 + span), 9, device=dev)
        top = max(4 * span * mean, 200.0)
        # the grid's astigmatism 0 .. top, the second stage's around the first's astigmatism (from 0 its grid, 0.08 x
        # the mean, could not reach one the first stage found above that, and the stage was skipped: 40,000 A with
        # 7,000 A astigmatism came out up to 335 A off)
        lo = max(0.0, abs(best[1] - best[2]) - top / 2)
        angs = torch.arange(0, 180, step_a, device=dev)
        for i in range(ASTIG_EXTEND):
            astig = torch.linspace(lo, lo + top, 9, device=dev)
            M, Aa, G = torch.meshgrid(means, astig, angs, indexing="ij")
            du, dv, an = (M + Aa / 2).flatten(), (M - Aa / 2).flatten(), G.flatten()
            sc = score(du, dv, an)
            j = int(sc.argmax())
            if float(sc[j]) <= best[0]:
                break
            best = (float(sc[j]), float(du[j]), float(dv[j]), float(an[j]))
            if (span < 0.08 or i == ASTIG_EXTEND - 1 or float(Aa.flatten()[j]) < float(astig[-1]) - 1e-3
                    or lo + 2 * top >= 2 * mean):
                break
            # the first stage's largest astigmatism won: the true one may lie beyond its grid (0.32 x the mean;
            # strong astigmatism close to focus - 3,500 A at 8,000 A came out 2,963 A at a claimed 5.0 A fit
            # resolution): the same grid once more beyond it
            lo = lo + top
    # 3) local refinement: small steps in u, v, angle
    for step, ast in ((60.0, 3.0), (20.0, 1.0)):
        r = torch.arange(-3, 4, device=dev, dtype=torch.float32)
        U, V, G = torch.meshgrid(best[1] + r * step, best[2] + r * step, best[3] + r * ast, indexing="ij")
        sc = score(U.flatten(), V.flatten(), G.flatten())
        j = int(sc.argmax())
        if float(sc[j]) > best[0]:
            best = (float(sc[j]), float(U.flatten()[j]), float(V.flatten()[j]), float(G.flatten()[j]))
    sc, du, dv, an = best
    if du < dv:                                       # RELION: U >= V, angle of U
        du, dv, an = dv, du, an + 90.0
    an = an % 180.0
    return sc, du, dv, an, spots, None


def _scan_maxima(S: torch.Tensor, phase, k: int) -> list:
    """Flat indices of the k highest local maxima of the phase search's scan S (defocus, phase): each at least its
    8 neighbours (neither axis wraps: PHASE_WINDOW)."""
    pad = torch.nn.functional.pad(S[None, None], (1, 1, 1, 1), value=-math.inf)
    peak = (S >= torch.nn.functional.max_pool2d(pad, 3, 1)[0, 0]).flatten()
    v = torch.where(peak, S.flatten(), torch.full_like(S.flatten(), -math.inf))
    top = torch.topk(v, min(k, int(peak.sum()) or 1))
    return [int(i) for i, s in zip(top.indices, top.values) if math.isfinite(float(s))] or [int(S.argmax())]


def _walk_ridge(score, s0, d0, ph0, phase, dev):
    """A scan maximum (score, defocus, phase) walked up the (mean defocus, phase) ridge without astigmatism: joint steps of
    60 A x 3 deg while the score rises (PHASE_WALK). Returns (score, defocus, phase)."""
    best = (s0, d0, ph0)
    r = torch.arange(-3, 4, device=dev, dtype=torch.float32)
    rp = torch.arange(-4, 5, device=dev, dtype=torch.float32)
    for _ in range(PHASE_WALK):
        M, Pv = torch.meshgrid(best[1] + r * 60.0, best[2] + rp * 3.0, indexing="ij")
        M, Pv = M.flatten().clamp(min=1.0), _phase_step(Pv.flatten(), phase)
        sc = score(M, M, torch.zeros_like(M), ph=Pv)
        j = int(sc.argmax())
        if float(sc[j]) <= best[0]:
            break
        best = (float(sc[j]), float(M[j]), float(Pv[j]))
    return best


def _search_phase(score, s0, d0, ph0, phase, dev, spots):
    """_search_ctf's stages 2 and 3 with a phase plate: astigmatism as there at the scan's best phase ph0, then the local
    refinement in defocus U, V and angle alternating with the phase (PHASE_REFINE_DEG, kept inside the range)."""
    best = (s0, d0, d0, 0.0, ph0)

    def better(sc, cand):                            # cand: (U, V, angle, phase) tensors of the scored candidates
        nonlocal best
        j = int(sc.argmax())
        if float(sc[j]) > best[0]:
            best = (float(sc[j]),) + tuple(float(c[j]) for c in cand)
            return True
        return False
    for span, step_a in ((0.08, 15.0), (0.02, 5.0)):  # 2) astigmatism, as _search_ctf's
        mean = 0.5 * (best[1] + best[2])
        means = torch.linspace(mean * (1 - span), mean * (1 + span), 9, device=dev)
        top = max(4 * span * mean, 200.0)
        alo = max(0.0, abs(best[1] - best[2]) - top / 2)
        angs = torch.arange(0, 180, step_a, device=dev)
        for i in range(ASTIG_EXTEND):
            astig = torch.linspace(alo, alo + top, 9, device=dev)
            M, Aa, G = torch.meshgrid(means, astig, angs, indexing="ij")
            du, dv, an = (M + Aa / 2).flatten(), (M - Aa / 2).flatten(), G.flatten()
            pv = torch.full_like(du, best[4])
            sc = score(du, dv, an, ph=pv)
            j = int(sc.argmax())
            if not better(sc, (du, dv, an, pv)):
                break
            if (span < 0.08 or i == ASTIG_EXTEND - 1 or float(Aa.flatten()[j]) < float(astig[-1]) - 1e-3
                    or alo + 2 * top >= 2 * mean):
                break
            alo = alo + top
    # 3) local refinement: defocus U, V, angle at the phase, then the mean defocus and the phase together (near focus
    # a defocus error and a phase error trade along a ridge: one at a time does not follow it)
    r = torch.arange(-3, 4, device=dev, dtype=torch.float32)
    rp = torch.arange(-4, 5, device=dev, dtype=torch.float32)
    for (step, ast), pst in zip(((60.0, 3.0), (20.0, 1.0), (20.0, 1.0)), PHASE_REFINE_DEG):
        U, V, G = torch.meshgrid(best[1] + r * step, best[2] + r * step, best[3] + r * ast, indexing="ij")
        U, V, G = U.flatten(), V.flatten(), G.flatten()
        pv = torch.full_like(U, best[4])
        better(score(U, V, G, ph=pv), (U, V, G, pv))
        for _ in range(PHASE_WALK):                  # walk along the ridge while it rises
            M, Pv = torch.meshgrid(r * step, best[4] + rp * pst, indexing="ij")
            M, Pv = M.flatten(), Pv.flatten()
            Pv = _phase_step(Pv, phase)
            U, V, G = best[1] + M, best[2] + M, torch.full_like(M, best[3])
            if not better(score(U, V, G, ph=Pv), (U, V, G, Pv)):
                break
    sc, du, dv, an, ph = best
    if du < dv:                                       # RELION: U >= V, angle of U
        du, dv, an = dv, du, an + 90.0
    return sc, du, dv, an % 180.0, spots, ph


def ctf_rings(defocus: float, optics: Optics, res_lo: float, res_hi: float) -> float:
    """Thon rings of a CTF at this (mean) defocus between res_lo and res_hi (A): chi / pi across the band, the number of
    CTF zeros there. Below ~2 the fitted CTF^2 is a broad hump or two that the fit's smooth background and envelope
    (polynomials in |k|) can stand in for: such a fit cannot be told from the background (estimate_ctf picks 1,000 -
    2,000 A on spectra without rings: 300 kV, 30 - 4.2 A holds 1.2 - 2.0 rings there)."""
    lam, cs = optics.wavelength, optics.cs_mm * 1e7

    def chi(s2):                                     # / pi, at s2 = k^2
        return lam * defocus * s2 - 0.5 * cs * lam ** 3 * s2 * s2
    a, b = 1 / res_lo ** 2, 1 / res_hi ** 2
    if cs > 0 and defocus > 0:                       # the phase turns over at s2 = df / (Cs lambda^2): inside the band
        t = defocus / (cs * lam * lam)               # the zeros on both sides count (the signed end difference read
        if a < t < b:                                # -15.5 rings for 2,500 A over 30 - 1.2 A, 27.2 zeros)
            return float(2 * chi(t) - chi(a) - chi(b))
        return float(abs(chi(b) - chi(a)))           # (a band wholly past the turnover: chi falls, -21 for 2.0 - 1.2 A)
    return float(chi(b) - chi(a))


def ctf_phase_span(defocus: float, optics: Optics, res_lo: float, res_hi: float) -> float:
    """chi / pi at res_hi less at res_lo (signed; no turnover counted): two defocus values' difference of it is how
    many Thon rings their CTFs drift apart across the band (ctf_null's half fits)."""
    lam, cs = optics.wavelength, optics.cs_mm * 1e7

    def chi(k):
        return lam * defocus * k * k - 0.5 * cs * lam ** 3 * k ** 4
    return float(chi(1 / res_hi) - chi(1 / res_lo))


def ctf_first_zero_a(defocus: float, optics: Optics) -> float:
    """Resolution (A) of the first zero of the CTF sin(chi) at this defocus (A, underfocus positive), with
    chi(s) = pi lambda defocus s^2 - pi/2 Cs lambda^3 s^4 + atan(q0 / sqrt(1 - q0^2)): where chi first reaches pi, or -
    close to focus, where the Cs term turns chi over before pi - where it falls back to 0. inf: no zero (defocus <= 0
    without spherical aberration). 300 kV, Cs 2.7 mm, q0 0.07: 3.4 um -> 26.2 A, 6 um -> 34.8 A."""
    lam, cs = optics.wavelength, optics.cs_mm * 1e7
    w = math.atan(optics.q0 / math.sqrt(1 - optics.q0 ** 2)) / math.pi     # chi / pi at s = 0
    a, b = 0.5 * cs * lam ** 3, lam * float(defocus)                       # chi / pi = w + b x - a x^2, x = s^2
    if a <= 0:
        return math.sqrt(b / (1 - w)) if b > 0 else math.inf
    disc = b * b - 4 * a * (1 - w)
    if b > 0 and disc >= 0:
        x = 2 * (1 - w) / (b + math.sqrt(disc))      # the smaller root of a x^2 - b x + (1 - w) = 0
    else:
        x = (b + math.sqrt(b * b + 4 * a * w)) / (2 * a)                   # w + b x - a x^2 = 0 past the turnover
    return 1 / math.sqrt(x) if x > 0 else math.inf


def ctf_zeros(defocus: float, optics: Optics, res_lo: float, res_hi: float) -> int:
    """How many zeros of the CTF sin(chi) (ctf_first_zero_a's chi) lie between res_lo and res_hi (A; res_lo inf: from
    the origin): the integers chi / pi passes on each monotonic piece of the band (the Cs term turns it over at
    s^2 = defocus / (Cs lambda^2))."""
    lam, cs = optics.wavelength, optics.cs_mm * 1e7
    w = math.atan(optics.q0 / math.sqrt(1 - optics.q0 ** 2)) / math.pi
    a, b = 0.5 * cs * lam ** 3, lam * float(defocus)
    x1 = 0.0 if math.isinf(res_lo) else 1.0 / float(res_lo) ** 2
    x2 = 1.0 / float(res_hi) ** 2
    if not x2 > x1:
        return 0
    g = lambda x: w + b * x - a * x * x              # chi / pi
    xs = [x1, x2]
    if a > 0 and x1 < b / (2 * a) < x2:
        xs.insert(1, b / (2 * a))
    return int(sum(abs(math.floor(g(q)) - math.floor(g(p))) for p, q in zip(xs[:-1], xs[1:])))


def _df_grid(lo: float, hi: float, res_lo: float, end: float, n_min: int = 64) -> list:
    """Defoci from lo to hi (A, geometric) close enough that a CTF zero inside the band (res_lo, end) A is not
    stepped over: from one to the next the band's window of chi / pi (width ~ lambda d (1/end^2 - 1/res_lo^2)) moves
    by at most half its width at the band's high end. At least n_min (a 0.1 A band near 35 A needs ~500)."""
    if not 0 < lo < hi:
        return [hi]
    x1 = 0.0 if math.isinf(res_lo) else 1.0 / float(res_lo) ** 2
    x2 = 1.0 / float(end) ** 2
    r = 1.0 + 0.5 * max(x2 - x1, 1e-12) / x2
    n = int(min(4096, max(n_min, math.ceil(math.log(hi / lo) / math.log(r)) + 1)))
    return [lo * (hi / lo) ** (i / (n - 1)) for i in range(n)]


def ctf_unmeasurable(apix: float, optics: Optics, band, df_range, defocus: float | None = None, spread_a: float = 0.0,
                     end: float | None = None) -> str:
    """Why a CTF fit on images of this pixel size (A) over the fit band (res_lo, res_hi) (A) measures no defocus, ""
    when it can: a defocus is read off the CTF's zeros (Thon rings), and with no zero inside the band every defocus
    fits the band's smooth slope equally well - the fit then returns a number set by noise and background (a tilt
    series of 3.4 um defocus Fourier-binned to 17 A/px: first zero at 26 A, Nyquist 34 A; fits of 2.8 - 5.4 um). The
    band's high-resolution end is `end` when given (a fit that cuts it further), else res_hi or Nyquist, whichever is
    coarser. Without `defocus`: no defocus of the search range df_range (A; + spread_a at its top) puts a zero inside
    the band - nothing can be fitted. With the fitted `defocus` (A): no defocus from it to the highest in the fitted
    image, defocus + spread_a (the defocus gradient of a tilted image, astigmatism), has one.
    The reason says what limits: an empty band, the pixel (no zero below Nyquist), the band's low end (zeros only
    coarser than res_lo) or its high-resolution cutoff (a zero between it and Nyquist) - ctf_unmeasurable_fix."""
    apix, nyq = float(apix), 2 * float(apix)
    res_lo, res_hi = float(band[0]), float(band[1])
    end = max(res_hi, nyq) if end is None else max(float(end), nyq)
    lo, hi = (float(x) for x in df_range)
    hi += float(spread_a)
    at = f"at {apix:.2f} A/px"
    if not res_lo > end:
        return (f"the CTF fit band is empty: its low-resolution end {res_lo:g} A is not coarser than its "
                f"high-resolution end {end:.1f} A" + (f" (Nyquist {at})" if end <= nyq * 1.06 else ""))
    if defocus is not None:                     # (the fitted span first: an astigmatic axis may lie outside the search)
        best = float(defocus) + float(spread_a)
        span = _df_grid(float(defocus), best, res_lo, end, 2) if best > float(defocus) > 0 else [float(defocus)]
        if any(ctf_zeros(d, optics, res_lo, end) for d in span):
            return ""
    grid = _df_grid(lo, hi, res_lo, end)
    whole = not any(ctf_zeros(d, optics, res_lo, end) for d in grid)   # (a grid: close to focus the zeros are not
    if not whole and defocus is None:                                  #  monotonic in defocus)
        return ""
    if whole:
        best = hi
    which = f"for defocus up to {hi / 1e4:.2f} um" if whole else \
        f"at the fitted defocus {float(defocus) / 1e4:.2f} um" if best - float(defocus) < 50 else \
        (f"at the fitted defoci {float(defocus) / 1e4:.2f} - {best / 1e4:.2f} um (both astigmatic axes and the defocus "
         "range across the image)")
    probe = grid if whole else _df_grid(float(defocus), best, res_lo, nyq, 2) if best > float(defocus) > 0 else [best]
    kv = f"{optics.voltage_kv:g} kV"
    if end > nyq * 1.001 and any(ctf_zeros(d, optics, res_lo, nyq) for d in probe):
        return (f"the fit band's high-resolution cutoff leaves no CTF zero to measure defocus: none between {res_lo:g} "
                f"and {end:.1f} A {which} ({kv}; Nyquist {nyq:.1f} A)")
    if any(ctf_zeros(d, optics, math.inf, nyq) for d in probe):
        return (f"the fit band's low-resolution end leaves no CTF zero to measure defocus: none between {res_lo:g} A "
                f"and Nyquist ({nyq:.1f} A {at}) {which} ({kv}; the zeros below Nyquist are coarser than {res_lo:g} A)")
    return f"the pixel is too coarse to measure defocus: no CTF zero below Nyquist ({nyq:.1f} A {at}) {which} ({kv})"


def ctf_unmeasurable_fix(why: str) -> str:
    """What to do about a ctf_unmeasurable reason: a finer binning only where the pixel is what limits."""
    if why.startswith("the pixel") or ("band is empty" in why and "(Nyquist" in why):
        return "fit the CTF at a finer binning (a smaller bin)"
    if "high-resolution cutoff" in why:
        return "extend the fit band to a higher resolution"
    if "low-resolution end" in why and "is empty" not in why:
        return "start the fit band at a lower resolution, or fit the CTF at a finer binning"
    return "set the fit band's low-resolution end above its high-resolution end"


def ctf_measurable_from_a(apix: float, optics: Optics, band, df_range, end: float | None = None) -> float | None:
    """The lowest defocus (A) of the search range whose CTF has a zero inside the band (ctf_unmeasurable's band); None
    when none has."""
    res_lo, nyq = float(band[0]), 2 * float(apix)
    end = max(float(band[1]), nyq) if end is None else max(float(end), nyq)
    lo, hi = (float(x) for x in df_range)
    if not (0 < lo < hi and res_lo > end):
        return None
    for d in _df_grid(lo, hi, res_lo, end, 257):
        if ctf_zeros(d, optics, res_lo, end):
            return d
    return None


NULL_RINGS = 1.0         # ctf_null: half fits whose CTFs differ by at most this many Thon rings across the fit band
                         # agree (a defocus ratio of 2 % flagged weak right fits close to focus: TMV, simulated 1 %
                         # contrast; noise-only micrographs: 3 of 200 agree by chance at 1 ring, 2 of 200 at 2 %)
NULL_WINDOWS = 2         # ... or the CTF of one half agrees with the other half's rings in this many windows from res_lo
NULL_SKIP_WINDOWS = 6    # a fit whose own ring test holds this many windows from res_lo needs no null test: on 120
                         # simulated micrographs without rings (noise, smooth backgrounds) it held at most 1


def _ctf_halves(mic, tile, ice):
    """Disjoint groups of tiles for the CTF null test."""
    st = tile // 2
    nr, nc = (mic.shape[0] - tile) // st + 1, (mic.shape[1] - tile) // st + 1
    if nr < 1 or nc < 1:
        return None
    # blocks of 2 x 2 tiles (4 x 4 steps of half a tile) in a checkerboard; a tile belongs to the block it lies in, the
    # tiles across a block's edge to neither half (they would share pixels, and so noise, with both)
    i, j = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
    inside = (i % 4 != 3) & (j % 4 != 3)
    a = inside & (((i // 4) + (j // 4)) % 2 == 0)
    halves = [torch.from_numpy(a.ravel()), torch.from_numpy((inside & ~a).ravel())]
    use, _ = tile_keep(ice, mic.shape, tile)
    if use is not None:                              # junk masking: the tiles the fit used
        halves = [h & use.cpu() for h in halves]
    tiles = [int(h.sum()) for h in halves]
    if min(tiles) < 2:
        return None
    return halves


def ctf_null(mic: torch.Tensor, apix: float, optics: Optics, fit: CTFFit, res_lo: float = 30.0, res_hi: float = 4.2,
             df_range=(1000.0, 50000.0), tile: int = 512, deg: int = 4, spot_z: float = 6.0,
             ice: torch.Tensor | None = None, search_deg: int | None = None,
             env_deg: int | None = None, phase=None) -> dict | None:
    """Is the fit more than the best of many candidate CTFs laid over noise? estimate_ctf keeps the best of ~2,700
    CTFs, and on a spectrum without rings that best one still correlates with the noise in the first ring windows
    (the fit resolution then reads 12 - 21 A on such micrographs). Here the micrograph is split in a checkerboard of
    blocks into two halves with independent noise; each half's spectrum is fitted alone (the same search; a half's
    tiles overlap as the full fit's do, so it holds about half the information) and the
    test passes when the two halves' CTFs differ by at most NULL_RINGS Thon rings across the fit band, or when the
    CTF fitted to one half agrees with the other half's rings (_fit_resolution's windows, its z test) in NULL_WINDOWS
    windows from res_lo. Without rings the halves' fits are independent draws: they agree by chance in ~1.5 % of
    micrographs (3 of 200 simulated). Returns dict(passed, defocus (A, B), rings_apart, windows (A on B, B on A),
    tiles (A, B)); None when it was not measured (fewer than 2 tiles a half; a fit whose own ring test holds
    NULL_SKIP_WINDOWS windows). phase (lo, hi) deg: each half's phase plate shift searched as estimate_ctf's (its
    difference counts in rings_apart: 180 deg = one ring); None: none."""
    if (fit.profile or {}).get("lead", 0) >= NULL_SKIP_WINDOWS:
        return None
    halves = _ctf_halves(mic, tile, ice)
    if halves is None:
        return None
    tiles = [int(h.sum()) for h in halves]
    dev = mic.device
    fy, fx = freqs(tile, dev)
    box_a = tile * apix
    k = torch.sqrt((fy[:, None] / box_a) ** 2 + (fx[None, :] / box_a) ** 2)
    ps, fits = [], []
    for h in halves:
        p = power_spectrum(mic, apix, tile, h.to(dev)).sqrt()
        ps.append(p)
        fits.append(_search_ctf(p, k, fy, fx, box_a, optics, res_lo, res_hi, df_range,
                                search_deg or fit.search_deg or CTF_SEARCH_DEGS[0], spot_z,
                                CTF_ENV_DEG if env_deg is None else env_deg, phase=phase))
    win = []
    for (_, du, dv, an, _, ph), (_, _, _, _, spots, _), p in ((fits[0], fits[1], ps[1]), (fits[1], fits[0], ps[0])):
        _, prof = _fit_resolution(p, k, du, dv, an, optics, fy, fx, box_a, res_lo, deg, keep=~spots, ph=ph)
        win.append(int(prof["lead"]))
    d = [0.5 * (f[1] + f[2]) for f in fits]
    top = max(res_hi, 2 * apix)
    apart = null_rings_apart([f[1:4] for f in fits], optics, res_lo, top,
                             phases=None if phase is None else [f[5] for f in fits])
    out = dict(passed=bool(apart <= NULL_RINGS or max(win) >= NULL_WINDOWS), defocus=[round(x, 1) for x in d],
               astig=[[round(f[1] - f[2], 1), round(f[3] % 180.0, 1)] for f in fits],
               rings_apart=round(apart, 3), windows=win, tiles=tiles)
    if phase is not None:
        out["phase_deg"] = [round(f[5], 2) for f in fits]
    return out


def null_rings_apart(halves, optics: Optics, res_lo: float, res_hi: float, n_dir: int = 90, phases=None) -> float:
    """How many Thon rings two CTFs ((defocus U, V, angle deg) each) drift apart across the band, along the direction
    where they differ most (n_dir directions over 180 deg). The mean defocus alone (before) read (20,000, 10,000, 0 deg)
    and (20,000, 10,000, 90 deg) as 0 rings apart: along x they differ by ~11 at 4.2 A (300 kV). phases (deg, two; a
    phase plate's fits): the rings are apart by lambda (dA - dB) k^2 + (pA - pB) / 180 + n at k, n any whole number
    (CTF^2 repeats every 180 deg of phase): per direction the n that brings the two ends of the band nearest, the most
    at either end. The same for either order of the halves (the phase difference taken the nearer way alone was not:
    at 90 deg apart 0.839 one way, 1.839 the other)."""
    th = np.linspace(0.0, math.pi, n_dir, endpoint=False)
    (ua, va, aa), (ub, vb, ab) = halves
    da = 0.5 * (ua + va) + 0.5 * (ua - va) * np.cos(2 * (th - math.radians(aa)))
    db = 0.5 * (ub + vb) + 0.5 * (ub - vb) * np.cos(2 * (th - math.radians(ab)))
    lam = optics.wavelength                          # (the spherical term is the same for both: only defocus differs)
    if phases is None:
        return float(np.abs(da - db).max() * lam * (1 / res_hi ** 2 - 1 / res_lo ** 2))
    dp = (float(phases[0]) - float(phases[1])) / 180.0
    lo_, hi_ = (da - db) * lam / res_lo ** 2 + dp, (da - db) * lam / res_hi ** 2 + dp     # (per direction)
    # max(|lo + n|, |hi + n|) is least at n nearest -(lo + hi) / 2: the two whole numbers around it decide
    n0 = np.floor(-0.5 * (lo_ + hi_))
    best = np.minimum(np.maximum(np.abs(lo_ + n0), np.abs(hi_ + n0)),
                      np.maximum(np.abs(lo_ + n0 + 1), np.abs(hi_ + n0 + 1)))
    return float(best.max())


def patch_defocus(mic: torch.Tensor, apix: float, optics: Optics, fit: CTFFit, grid: int = 3, tile: int = 512,
                  res_lo: float = 30.0, res_hi: float = 4.2, span_a: float = 2000.0, step_a: float = 20.0,
                  deg: int = 4, spot_z: float = 6.0, max_tilt_deg: float = MAX_TILT_DEG,
                  ice: torch.Tensor | None = None) -> dict:
    """Local defocus (patch CTF): the micrograph in grid x grid regions, each region's tile power spectrum
    scored like estimate_ctf for defocus offsets -span..span (astigmatism, its angle and the envelope / background
    model as the global fit's), the best offset refined by a parabola. A plane is fitted to the offsets (weighted by
    each region's fit score, residual-based standard errors): offset(x, y) = a + bx x + by y with x, y in A from the
    micrograph centre. Returns centres (P, 2) A, offsets (P,), scores (P,), plane (a, bx, by), its standard errors,
    tilt (deg), whether it is plausible (<= max_tilt_deg) and whether the tilt is significant (> 3 standard errors and
    plausible). A region whose best offset is at the end of the search (the global defocus is off there by more than
    span_a, or the region has no rings) is left out; sharp spectrum peaks are masked as in estimate_ctf (spot_mask).
    ice (h, w): P(ice) over the micrograph (junk masking) - each region's tiles below TILE_ICE are left out, a region
    without an ice tile is not measured."""
    dev = mic.device
    ny, nx = mic.shape
    fy, fx = freqs(tile, dev)
    box_a = tile * apix
    k = torch.sqrt((fy[:, None] / box_a) ** 2 + (fx[None, :] / box_a) ** 2)
    band = (k >= 1 / res_lo) & (k <= 1 / res_hi)
    offs = torch.arange(-span_a, span_a + 0.5 * step_a, step_a, device=dev)
    cen, off, scr = [], [], []
    hy, hx = ny // grid, nx // grid
    for gy in range(grid):
        for gx in range(grid):
            sub = mic[gy * hy:(gy + 1) * hy, gx * hx:(gx + 1) * hx]
            if min(sub.shape) < tile:
                continue
            keep = None
            if ice is not None:
                keep = tile_ice(ice, sub.shape, tile, (gy * hy, gx * hx), (ny, nx)) >= TILE_ICE
                if not bool(keep.any()):                 # a region of carbon / thick ice / contamination only
                    continue
            ps = power_spectrum(sub, apix, tile, keep).sqrt()
            keep = band & ~spot_mask(ps, k, spot_z)
            y = ps[keep]
            if not bool(torch.isfinite(y).all()) or float(y.std()) <= 0:     # empty / saturated region
                continue
            y = (y - y.mean()) / y.std()
            B = _basis((k[keep] - 1 / res_lo) / (1 / res_hi - 1 / res_lo), deg)
            at = _where(keep)
            sc = []
            for i in range(0, len(offs), 24):
                o = offs[i:i + 24]
                c2 = _ctf2(fit.defocus_u + o, fit.defocus_v + o, torch.full_like(o, fit.angle), optics, fy, fx,
                           box_a, at, ph=getattr(fit, "phase_shift", None))
                sc.append(_fit_score(y, c2, B))
            sc = torch.cat(sc)
            if not bool(torch.isfinite(sc).all()):
                continue
            j = int(sc.argmax())
            if j in (0, len(offs) - 1):                  # at the end of the search: no measurement
                continue
            y0, y1, y2 = float(sc[j - 1]), float(sc[j]), float(sc[j + 1])
            den = y0 - 2 * y1 + y2
            frac = 0.5 * (y0 - y2) / den if den < 0 else 0.0
            cen.append(((gx + 0.5) * hx * apix - 0.5 * nx * apix, (gy + 0.5) * hy * apix - 0.5 * ny * apix))
            off.append(float(offs[j]) + max(-1.0, min(1.0, frac)) * step_a)
            scr.append(y1)
    cen, off, scr = np.array(cen), np.array(off), np.array(scr)
    out = dict(centres_a=cen, offsets_a=off, scores=scr, plane=(0.0, 0.0, 0.0), plane_se=(np.inf,) * 3,
               tilt_deg=0.0, plausible=False, significant=False)          # fewer than 4 regions: not measured
    if len(off) >= 4:
        w = np.clip(scr, 1e-3, None)
        X = np.c_[np.ones(len(off)), cen]
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(X * sw[:, None], off * sw, rcond=None)
        r = off - X @ coef
        dof = max(1, len(off) - 3)
        s2 = float((w * r * r).sum() / w.sum()) * len(off) / dof
        cov = s2 * np.linalg.pinv((X * w[:, None]).T @ X / w.mean())
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
        slope = np.hypot(coef[1], coef[2])
        slope_se = np.hypot(se[1], se[2]) / math.sqrt(2)
        tilt = float(np.degrees(np.arctan(slope)))
        out.update(plane=tuple(float(c) for c in coef), plane_se=tuple(float(x) for x in se), tilt_deg=tilt,
                   plausible=tilt <= max_tilt_deg, significant=bool(slope > 3 * slope_se and tilt <= max_tilt_deg),
                   residual_a=float(np.sqrt(np.mean(r * r))))
    return out


def _ring_index(chi: torch.Tensor, s2: torch.Tensor, df: torch.Tensor, optics: Optics, ph: float) -> torch.Tensor:
    """With a phase plate: the Thon ring each frequency lies in, counted from the centre - the CTF's zeros are where
    T = chi + amplitude-contrast phase + the plate's shift is a multiple of pi, and the index steps at each. T rises to
    its peak at the Cs turnover (s^2 = df / (Cs lambda^2)) and falls beyond it, each zero crossed on the way down a ring
    more: 2 floor(T_peak / pi) - floor(T / pi) there. (Reflecting chi first and adding the phases after, and leaving the
    amplitude-contrast phase out, put the window edges between zeros: beyond the turnover by up to a ring.) chi: the
    defocus and Cs phase as _fit_resolution's, s2 = |k|^2, df the defocus in each frequency's direction, ph deg. The
    plain fit (no phase plate) keeps its own index (_fit_resolution), value for value."""
    lam, cs = optics.wavelength, optics.cs_mm * 1e7
    c = math.atan(optics.q0 / math.sqrt(1 - optics.q0 ** 2)) + math.radians(ph)
    T = chi + c
    n = (T / math.pi).floor()
    if cs > 0:
        peak = math.pi * df * df / (2 * cs * lam) + c
        n = torch.where(s2 > df / (cs * lam * lam), 2 * (peak / math.pi).floor() - n, n)
    return n.long()


def _fit_resolution(ps, k, du, dv, an, optics, fy, fx, box_a, res_lo, deg, z=3.0, keep=None, ph=None):
    """How far the fitted CTF matches the Thon rings: the spectrum above res_lo minus a smooth background
    (polynomial in |k|, fitted together with the envelope x CTF^2 by least squares) is correlated with CTF^2
    ring by ring (windows of two CTF periods, by the fitted phase at every pixel, so astigmatic rings are
    followed); the fit resolution is the start of the first two consecutive windows whose correlation is not
    significant: below z / sqrt(pixels in the window) (single spectrum pixels are noisy, so a real ring correlation
    can be small; EMPIAR-10025 at 3.8 A: 0.13 over ~4000 pixels), or below z x the rms correlation of decoy CTFs
    (defocus x 0.55 ... 2) with what the fitted CTF leaves in the window: structure the smooth background and the fit
    miss (filament layer lines, the ice ring's edge, a whitened spectrum) correlates with any ring pattern; after a
    right fit only noise is left. It also stops where the fitted envelope does not behave like one (below). TMV
    (EMPIAR-13339, 187 micrographs, right = within 300 A of CtfRefine with a +-4.5 um search): of the fits claiming
    better than 8 A, 39 % were wrong before (45 of 114), 26 % now (36 of 136); 26 of the 39 now at 10 A or worse are
    right (the rings are that faint). HCN1 (the same imported images): median fit resolution 4.73 -> 4.88 A.
    ph: a phase plate's shift (deg; estimate_ctf phase) in the CTF, its decoys and the ring index; None: none."""
    dev = k.device
    one = lambda v: torch.tensor([v], device=dev)
    c2 = _ctf2(one(du), one(dv), one(an), optics, fy, fx, box_a, ph=ph)[0]
    p = torch.zeros(1, 6, device=dev)
    p[0, 0], p[0, 1], p[0, 2] = du, dv, an
    lam, cs = optics.wavelength, optics.cs_mm * 1e7
    sy, sx = (fy / box_a)[:, None], (fx / box_a)[None, :]
    s2 = sx * sx + sy * sy
    ang = torch.atan2(sy.expand_as(s2), sx.expand_as(s2))
    df = 0.5 * (du + dv) + 0.5 * (du - dv) * torch.cos(2 * (ang - math.radians(an)))
    chi = math.pi * lam * df * s2 - 0.5 * math.pi * cs * lam ** 3 * s2 * s2
    ring_ph = None if ph is None else _ring_index(chi, s2, df, optics, ph)    # (a phase plate: _ring_index)
    if cs > 0:
        # the phase turns over at s^2 = df / (Cs lambda^2) (chi = pi df^2 / (2 Cs lambda) there) and falls again beyond
        # it: unwrapped there (2 chi_peak - chi), the ring index rises with |k| to Nyquist. Without it, close to focus
        # at a small pixel (300 kV, 2.7 mm, 2,500 A, 0.8 A/px: turnover at 2.05 A) the rings beyond the turnover fell
        # into the windows of rings at 3 - 4 A, or below the first ring (ring.min() < 0: the first window at Nyquist)
        chi = torch.where(s2 > df / (cs * lam * lam), math.pi * df * df / (cs * lam) - chi, chi)
    band = (k >= 1 / res_lo) & (k <= float(fx[-1]) / box_a)
    if keep is not None:                             # spectrum pixels outside sharp peaks (spot_mask)
        band = band & keep
    y = ps[band]
    y = (y - y.mean()) / y.std()
    kn = (k[band] - k[band].min()) / (k[band].max() - k[band].min())
    B = _basis(kn, deg + 2)
    Xd, yd = _f64(torch.cat([B, B * c2[band][:, None]], -1), y)          # normal equations in float64 (_fit_score)
    sol = torch.linalg.solve_ex(gpu.long_mm(Xd.T, Xd), gpu.long_mm(Xd.T, yd[:, None])[:, 0])[0].to(y.device, y.dtype)
    a = y - B @ sol[:B.shape[1]]                                     # data minus background
    ring = (chi[band] / math.pi).floor().long() if ring_ph is None else ring_ph[band]
    ring = ring - ring.min()
    kb, cb = k[band], c2[band]
    model = (B * cb[:, None]) @ sol[B.shape[1]:]
    resid = a - model                                # what the fitted CTF leaves: noise, or structure it misses
    f = torch.tensor(DECOYS, device=dev)
    cd = _ctf2(du * f, dv * f, torch.full_like(f, an), optics, fy, fx, box_a, _where(band), ph=ph)  # (decoys, P)
    # windows r = rings r and r + 1: centred correlations from per-ring sums (float64, one pass, no host sync per
    # window - a boolean mask per window waited for the GPU ~10 times each)
    nw = int(ring.max()) - 1
    kd, ad, cbd, rd, cdd = _f64(kb, a, cb, resid, cd.T)
    one_ = torch.ones_like(ad)
    cols = torch.cat([torch.stack([one_, kd, ad, ad * ad, cbd, cbd * cbd, ad * cbd, rd, rd * rd], 1),
                      cdd, cdd * cdd, rd[:, None] * cdd], 1)                                 # (P, 9 + 3 decoys)
    S = torch.zeros(nw + 2, cols.shape[1], dtype=cols.dtype, device=cols.device).index_add_(0, ring.to(cols.device), cols)
    S = S[:nw] + S[1:nw + 1]                                                                 # window sums
    nd = len(DECOYS)
    n_, sk, sa, saa, sc, scc, sac, se, see = S[:, :9].T
    sd, sdd, sed = S[:, 9:9 + nd], S[:, 9 + nd:9 + 2 * nd], S[:, 9 + 2 * nd:]
    nn = n_.clamp_min(1)
    ccx = lambda sxy, sx, sy, sxx, syy, n: ((sxy - sx * sy / n) / ((sxx - sx * sx / n).clamp_min(0).sqrt()
                                            * (syy - sy * sy / n).clamp_min(0).sqrt()).clamp_min(1e-12))
    c1 = ccx(sac, sa, sc, saa, scc, nn)
    cdec = ccx(sed, se[:, None], sd, see[:, None], sdd, nn[:, None]).pow(2).mean(1).sqrt()
    w = torch.stack([sk / nn, c1, n_, cdec], 1).cpu().numpy()
    rows = [(float(km), float(c), int(round(n)), float(d)) for km, c, n, d in w if n >= 50]
    fit = 1 / rows[-1][0] if rows else res_lo
    lead = len(rows)                                 # windows from res_lo before the first two insignificant ones
    for j in range(len(rows) - 1):
        if all(rows[i][1] < max(z / math.sqrt(rows[i][2]), z * rows[i][3]) for i in (j, j + 1)):
            fit = 1 / rows[j][0]
            lead = j
            break
    # no further than the fitted Thon-ring amplitude (envelope, in 24 shells of |k|) behaves like one: it fades with
    # resolution, so where it has fallen below 1 % of its value at res_lo, or grows again by more than 5 % of that value
    # above its lowest point so far, the CTF^2 term models something else (a rising, whitened background). TMV
    # (EMPIAR-13339): fits 2,000 A too close to focus claimed 2.6-3.5 A with an envelope that fell to 4 % at 8 A and
    # rose to 14 % at 4.5 A
    env = B @ sol[B.shape[1]:]
    edges = torch.linspace(float(kb.min()), float(kb.max()) + 1e-9, 25, device=dev)
    shell = torch.bucketize(kb, edges[1:-1])
    cnt = torch.bincount(shell, minlength=24).clamp_min(1)
    es = (torch.bincount(shell, env, minlength=24) / cnt).cpu().numpy()
    kc = (0.5 * (edges[:-1] + edges[1:])).cpu().numpy()
    # (from the envelope's largest shell: below the first CTF maximum the envelope multiplies a CTF^2 near 0, so a
    # broad first ring close to focus leaves it to the background there and it can come out negative - right fits of
    # with the first shell as the reference, 23 of 57 right simulated fits (3,300 - 34,000 A) read 6 - 30 A where the
    # rings reach 2.2 - 7 A, and 8 real ones of one of our data sets read 18 A where they reach 3.2 - 3.6 A)
    p = int(np.argmax(es))
    ref = es[p]
    if ref <= 0:
        fit = res_lo
    else:
        low = ref
        for i in range(p + 1, len(es)):
            low = min(low, es[i])
            if es[i] < 0.01 * ref or es[i] - low > 0.05 * ref:
                fit = max(fit, float(1 / kc[i]))
                break
    ks = np.array([r[0] for r in rows])
    # for figures: background-subtracted spectrum and fitted envelope x CTF^2 on the 2D grid (NaN outside the
    # band), and both averaged along equal CTF phase (astigmatism removed) against the equivalent frequency at
    # the mean defocus
    d2, m2 = torch.full_like(ps, float("nan")), torch.full_like(ps, float("nan"))
    d2[band], m2[band] = a, model
    dfm = 0.5 * (du + dv)
    qa, qb = 0.5 * math.pi * cs * lam ** 3, math.pi * lam * dfm
    if qa > 0:                                       # (chi unwrapped above: the upper root beyond the turnover)
        disc = qb * qb - 4 * qa * chi[band]
        s2e = (qb - disc.sign() * disc.abs().sqrt()) / (2 * qa)
    else:                                            # Cs = 0: chi = qb s^2 (the root above is 0 / 0)
        s2e = chi[band] / qb
    ke = s2e.clamp_min(0).sqrt()
    nb = 160
    lo, hi = float(kb.min()), float(kb.max())
    ib = ((ke - lo) / (hi - lo) * nb).long().clamp(0, nb - 1)
    cnt = torch.zeros(nb, device=dev).index_add_(0, ib, torch.ones_like(ke)).clamp_min(1)
    d1 = torch.zeros(nb, device=dev).index_add_(0, ib, a) / cnt
    m1 = torch.zeros(nb, device=dev).index_add_(0, ib, model) / cnt
    kc = lo + (torch.arange(nb, device=dev) + 0.5) * (hi - lo) / nb
    return fit, dict(k=ks, cc=np.array([r[1] for r in rows]), n=np.array([r[2] for r in rows]), z=z, lead=lead,
                     cc_decoy=np.array([r[3] for r in rows]),
                     data2d=d2.cpu().numpy(), model2d=m2.cpu().numpy(), apix=box_a / ps.shape[0],
                     k1d=kc.cpu().numpy(), data1d=d1.cpu().numpy(), model1d=m1.cpu().numpy())
