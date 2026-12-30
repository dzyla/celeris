# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Particle inputs: RELION .star, cryoSPARC .cs/.csg, or a plain .mrc/.mrcs stack.

Every source exposes: N, box, apix, ctf (N x 6: dfU, dfV [A], astig angle [deg], phase shift [deg],
B-factor, scale), optics, parts (RELION-format DataFrame used for the output star), blocks (star blocks),
chunks() -> (row indices, float32 images) streamed one stack file at a time, and a polarity_hint string.
"""
from __future__ import annotations

import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import mrcfile
import numpy as np
import pandas as pd

from . import scratch
from .engine import Optics
from .particlestore import Coded, is_compact, meta_of, open_stack
from .star import read_star
from . import pathmap


class SourceError(ValueError, SystemExit):
    """A particle file that cannot be read as given. A ValueError, so an API / MCP / dashboard caller's `except
    Exception` reports it (a plain SystemExit from these readers ended an MCP server), and a SystemExit with the message
    as its code, so the command line still prints it and exits 1 and older `except SystemExit` callers still catch it."""

    def __init__(self, msg: str):
        super().__init__(msg)
        self.code = msg


class StackChanged(OSError):
    """A particle stack was written again after its particle table was read: a Live session made the micrograph again
    (a new gain estimate) and its extraction wrote the stack anew - its rows are other particles now (or fewer: a
    simulated collection's continuous 2D read row 344 of a stack of 320 and failed for good). The reader
    starts again from the table as it is now (jobs._live_class2d / _live_refine3d)."""
    error_kind = "stale_images"                  # (errorhelp.error_kind: a failed job's summary says it)


READ_PIECE_BYTES = 256e6         # chunks(): a stack file larger than this (as float32 images) is read in pieces of about
                                 # this size, in file order. Read whole, one 54 GB stack of 131,899 particles (an EMPIAR
                                 # deposition, box 320) had to be in memory before the first image reached the GPU: the
                                 # load could not start the classification early, and in a 24 GB cgroup it was killed
STACK_CHANGED_SLACK_S = 2.0      # a file time this much past the table's read counts (a network file system's clock may
                                 # run a little ahead of this machine's; a shrunken stack is caught by its row count too)


def stack_changed(e: BaseException | None) -> bool:
    """Whether an error is (or was caused by) StackChanged."""
    seen = 0
    while e is not None and seen < 10:
        if isinstance(e, StackChanged):
            return True
        e, seen = e.__cause__ or e.__context__, seen + 1
    return False


class _StackReader:
    """Threaded, bounded read-ahead over (file, slice) image addresses.
    Particles are grouped by stack file once (file_list + per-particle file_idx), never by rescanning."""

    def pick_positions(self):
        return None

    def poses(self):
        """3D poses of the particles in the input, or None: dict of (N,) arrays rot, tilt, psi (deg, RELION Euler,
        image = A @ volume), shift_x_a, shift_y_a (A, the particle's centre at +shift from the box centre: RELION
        origin = -shift), and where the input has them half (0 / 1) and cls (0-based)."""
        return None

    @property
    def optics_group(self) -> np.ndarray:
        """Optics group (exposure group) of every particle, from 1."""
        return np.ones(self.N, np.int64)

    root: str
    file_list: list       # unique relative paths
    file_idx: np.ndarray  # per particle: index into file_list
    slices: np.ndarray    # per particle: 0-based index within the file
    _parts = None
    _extra_blocks: dict = {}
    sign = None           # per particle: -1 = protein dark in its file, negated as read (export.job_source of an
                          # import read in place), or None
    NATIVE16 = True       # chunks(native16=True) is understood (Classifier2D's loader)
    _bytes = 0            # image bytes read from the stack files so far (as stored: float16 = 2 bytes a pixel)
    files_as_of = None    # when the file list was read from the particle table: a stack written after it is not the
                          # one its rows point into (StackChanged)
    _bytes_lock = threading.Lock()

    @property
    def bytes_read(self) -> int:
        """Image bytes this source has read from its stack files (the loaders' MB/s)."""
        return self._bytes

    def _index_files(self, files):
        """file_list: the stack files as this system opens them (pathmap.native: absolute names recorded on WSL or
        Windows; the particle table keeps the recorded names)."""
        import time
        self.files_as_of = time.time()
        codes, uniq = pd.factorize(np.asarray(files, dtype=object))
        self.file_list, self.file_idx = [pathmap.native(u) for u in uniq], codes.astype(np.int32)

    def _as_of_catalog(self):
        """files_as_of no earlier than the last write of the project catalog the table came from (its file times,
        the stacks' clock): its rows were written after their stacks, so a stack written before the table was read
        is never newer than the catalog. The wall clock alone was not enough - WSL steps it back 1.4 - 2.1 s about
        every 30 s, and a stack written just before the read then looked written after it (StackChanged, a live
        round started again for nothing). A source outside a project: the read's time alone."""
        if self.files_as_of is None or not getattr(self, "root", None):
            return
        for name in ("project.db", "project.db-wal"):
            try:
                self.files_as_of = max(self.files_as_of, os.stat(os.path.join(self.root, name)).st_mtime)
            except OSError:
                pass

    def _read(self, fi, rows, staging=None, drop: bool = False, native16: bool = False):
        """(rows, their images) from file fi: in a reading pass (chunks) through its staging (scratch.stage), else
        from a copy already on scratch or the file itself. drop: the file's pages leave the page cache after the read
        (preprocess.drop_cache). native16: a float16 file's images stay float16 (the same values; the caller converts
        them, e.g. on the GPU after a copy of half the bytes) and a compact stack's as particlestore.Coded (int8 codes
        + scale / offset, decoded on the loader's device), any other file's come as float32."""
        p = os.path.join(self.root, self.file_list[fi])
        if self.files_as_of is not None:
            try:
                changed = os.stat(p).st_mtime > self.files_as_of + STACK_CHANGED_SLACK_S
            except OSError:                         # (gone: open_stack says so)
                changed = False
            if changed:
                raise StackChanged(f"{p}: written again after its particle table was read (the micrograph made again)")
        if self.files_as_of is not None and not os.path.exists(p):   # written again under a new name since the
            from .particlestore import stack_versions                # table was read (Project.add_particles); a
            if any(q != p for _, q in stack_versions(p)):            # file missing for another reason: the reader's
                raise StackChanged(f"{p}: written again (as another file) after its particle table was read")   # error
        src = staging.path(p) if staging is not None else scratch.local_path(p, copy=False)
        with open_stack(src) as m:                  # (MRC or Celeris's compact format: particlestore, per file)
            try:
                out = m.read(self.slices[rows], native16=native16)
            except IndexError as e:                 # rows past the stack's end: it was written again with fewer
                if self.files_as_of is None:        # (between its write and its rows' - a window the time misses)
                    raise
                raise StackChanged(f"{p}: {e} - written again after its particle table was read") from e
            if len(out) != len(rows):               # (an MRC stack read past its end gives fewer images, silently)
                msg = f"{p}: {len(out)} images read for {len(rows)} particles (rows up to {int(self.slices[rows].max()) + 1})"
                raise (StackChanged(msg + " - written again after its particle table was read")
                       if self.files_as_of is not None else IndexError(msg))
            nb = int(len(out)) * m.nbytes_per_image
        with _StackReader._bytes_lock:
            self._bytes = self._bytes + nb
        if drop:
            from .preprocess import drop_cache
            drop_cache(src)
        if self.sign is not None:                    # particles read where an import found them, protein dark there
            if isinstance(out, Coded):
                out = out.negate(self.sign[rows])
            else:
                out *= self.sign[rows][:, None, None]
        return rows, out

    def chunks(self, threads: int = 8, shuffle_seed=None, native16: bool = False):
        """Yield (row_indices, float32 images) per stack file (one past READ_PIECE_BYTES in pieces of about that
        size); reads run ahead in a thread pool.
        With shuffle_seed the files come in random order, so any prefix is a random sample. The files are read
        through scratch (scratch.stage: copied to the scratch disk as they are read, or read from there).
        native16: float16 stacks' images come as float16 (_read)."""
        order = np.argsort(self.file_idx, kind="stable")
        counts = np.bincount(self.file_idx, minlength=len(self.file_list))
        groups = [(fi, g) for fi, g in enumerate(np.split(order, np.cumsum(counts)[:-1])) if len(g)]
        if shuffle_seed is not None:
            np.random.default_rng(shuffle_seed).shuffle(groups)
        stg = scratch.stage([os.path.join(self.root, self.file_list[fi]) for fi, _ in groups])
        # a large file in pieces, after the shuffle (the same files' order, the same rows in the same order: only
        # where one yield ends changes); the read-ahead below then holds at most 2 x threads pieces
        piece = max(64, int(READ_PIECE_BYTES / (4.0 * max(1, int(getattr(self, "box", 0) or 0)) ** 2)))
        groups = [(fi, g[i:i + piece]) for fi, g in groups for i in range(0, len(g), piece)]
        # Under a memory limit (a systemd / Slurm / LSF cgroup) the page cache of the stacks counts against it beside
        # the pinned copy of the spectra, and reclaiming it stalled the load (CB1, 18 GB of stacks + 17 GB pinned in
        # a 28 GB service: memory pressure 55 %, the load stuck for 3 min, systemd-oomd's limit is 50 %). Each file is
        # read once per pass, so there its pages go after the read; without a limit they stay (a rerun reads them from
        # memory, not from a network disk).
        from .gpu import cgroup_memory
        drop = cgroup_memory() is not None
        read = lambda fi, g: self._read(fi, g, stg, drop, native16)      # noqa: E731
        try:
            with ThreadPoolExecutor(threads) as ex:
                pending = deque(ex.submit(read, fi, g) for fi, g in groups[: 2 * threads])
                for nxt in groups[2 * threads:] + [None] * len(pending):
                    rows_imgs = pending.popleft().result()
                    if nxt is not None:
                        pending.append(ex.submit(read, *nxt))
                    yield rows_imgs
        finally:
            stg.close()

    def read_all(self) -> np.ndarray:
        out = np.empty((self.N, self.box, self.box), dtype=np.float32)
        for rows, d in self.chunks():
            out[rows] = d
        return out

    @property
    def parts(self) -> pd.DataFrame:
        """RELION-format particle table (built lazily: only needed when writing the output star)."""
        if self._parts is None:
            self._parts = self._build_parts()
        return self._parts

    @property
    def blocks(self) -> dict:
        return {**self._extra_blocks, "particles": self.parts}

    def image_names(self) -> list:
        return [f"{i + 1:06d}@{os.path.join(self.root, self.file_list[f])}"
                for i, f in zip(self.slices, self.file_idx)]

    def subset(self, idx: np.ndarray):
        """Restrict to particles idx (sorted indices into the current table)."""
        self.file_idx, self.slices, self.ctf = self.file_idx[idx], self.slices[idx], self.ctf[idx]
        if self._parts is not None:
            self._parts = self._parts.iloc[idx].reset_index(drop=True)
        if hasattr(self, "cs"):
            self.cs = self.cs[idx]
            self.subsetted = True
        if getattr(self, "optics_fix_group", None) is not None:      # (export.job_source: optics applied on the fly)
            self.optics_fix_group = self.optics_fix_group[idx]
        if self.sign is not None:
            self.sign = self.sign[idx]
        self.N = len(idx)

    def _probe(self):
        p = os.path.join(self.root, self.file_list[0])
        with open_stack(p) as m:
            return m.box, (m.apix or float(meta_of(p).get("apix") or 0)) if m.codec is not None else m.apix


def _find_root(start_dir: str, rel: str) -> str:
    d = os.path.abspath(start_dir)
    while True:
        if os.path.exists(os.path.join(d, rel)):
            return d
        nd = os.path.dirname(d)
        if nd == d:
            raise SourceError(f"cannot locate {rel}; pass --project-dir")
        d = nd


def _beside(star_dir: str, files: list) -> list | None:
    """The stacks a star file names, found by their base names next to it (EMPIAR depositions often keep the star and
    its stacks in one folder while rlnImageName keeps the RELION project's job path, e.g. Extract/job012/x.mrcs): the
    base names when they are distinct and every one exists there, else None."""
    base = [os.path.basename(f) for f in files]
    if len(set(base)) != len(set(files)) or not all(os.path.exists(os.path.join(star_dir, b)) for b in set(base)):
        return None
    return base


def _binned_mic_apix(base: float, mic_names, root: str, image_pixel: bool = False) -> tuple[float, bool]:
    """The pixel size of the micrographs the coordinates are in, when the star does not give it. relion_preprocess
    leaves rlnMicrographPixelSize out of a particle star's optics table (checked with RELION 5.1): its
    rlnMicrographOriginalPixelSize is the movies' pixel, and the coordinates are in pixels of the motion-corrected
    micrographs - twice as large for super-resolution movies binned 2. The first readable micrograph's header pixel size
    when it is `base` times a whole binning factor; otherwise (no micrograph here, a header without a pixel size)
    base. image_pixel: base is the particle images' pixel size (the star names no micrograph pixel size at all, as
    RELION 3.0 stars) - particles downsampled at extraction have micrographs FINER than that, so any pixel size a
    header gives is taken (1.0, what a header without one reads as, only when it is base). Returns (pixel size,
    whether a micrograph gave it: False also for a header read and not taken, so the caller's warning shows)."""
    names = list(dict.fromkeys(str(n).strip() for n in mic_names))
    for n in names[:: max(1, len(names) // 3)][:4]:
        path = pathmap.join(root, n)
        try:
            with mrcfile.mmap(path, mode="r", permissive=True) as m:
                px = float(m.voxel_size.x)
        except (OSError, ValueError):
            continue
        if not np.isfinite(px) or px <= 0:           # (a header without a pixel size: the next micrograph)
            continue
        if image_pixel:
            ok = abs(px - 1.0) > 1e-6 or abs(base - 1.0) <= 1e-6
        else:
            r = px / base if base > 0 else 0.0
            k = round(r)
            ok = k >= 1 and abs(r - k) <= 0.01 * r
        return (px, True) if ok else (base, False)
    return base, False


# --------------------------------------------------------------------------- RELION
def _phase_flipped_rows(parts: pd.DataFrame, optics) -> bool:
    """Whether a RELION star marks the images of its particles phase-flipped: rlnCtfDataArePhaseFlipped 1 in the
    particle table or in an optics group the particles use (group 1 for rows without rlnOpticsGroup)."""
    def on(v) -> np.ndarray:
        return np.nan_to_num(pd.to_numeric(pd.Series(np.asarray(v)), errors="coerce").to_numpy(np.float64)) > 0.5
    if "rlnCtfDataArePhaseFlipped" in parts and on(parts["rlnCtfDataArePhaseFlipped"]).any():
        return True
    if optics is None or "rlnCtfDataArePhaseFlipped" not in optics:
        return False
    flag = on(optics["rlnCtfDataArePhaseFlipped"])
    if "rlnOpticsGroup" not in optics:
        return bool(flag.any())
    og = parts["rlnOpticsGroup"].to_numpy() if "rlnOpticsGroup" in parts else np.ones(1, int)
    used = np.isin(pd.to_numeric(optics["rlnOpticsGroup"], errors="coerce").to_numpy(),
                   pd.to_numeric(pd.Series(og), errors="coerce").to_numpy())
    return bool((flag & used).any())


class RelionSource(_StackReader):
    kind = "relion"

    def __init__(self, star_path, project_dir=None, no_ctf=False, apix=None):
        """star_path: a .star file, or its blocks ({name: DataFrame}; then project_dir is required)."""
        if isinstance(star_path, str):               # (a project made on WSL opened on Windows, or the reverse)
            star_path = pathmap.native(star_path)
        project_dir = pathmap.native(project_dir)
        blocks = read_star(star_path) if isinstance(star_path, str) else dict(star_path)
        parts = blocks.pop("particles", None)
        optics = blocks.get("optics")
        if parts is None and not blocks:
            raise SourceError(f"{star_path if isinstance(star_path, str) else 'particles'}: no particles "
                              f"(the file holds no table)")
        if parts is None:  # RELION 3.0 style: the first table (not a block of key-value pairs)
            parts = blocks.pop(next((k for k, v in blocks.items() if v.attrs.get("star") != "pairs"), next(iter(blocks))))
        self._parts, self._extra_blocks = parts, blocks
        if len(parts) == 0 or "rlnImageName" not in parts:
            raise SourceError(f"{star_path if isinstance(star_path, str) else 'particles'}: no particles "
                              f"(a particle table with rlnImageName and at least one row is needed)")
        names = parts["rlnImageName"].astype(str).str.strip().str.split("@", n=1, expand=True)
        for c in names.columns[1:]:             # RELION's n@file.mrc:mrcs (a stack in a .mrc file): the file
            names[c] = names[c].str.removesuffix(":mrcs")
        if names.shape[1] == 1:                      # single images ("path.mrc", no "N@"): slice 0 of each file
            names = pd.DataFrame({0: "1", 1: names[0]})
        else:
            one = names[1].isna()
            names.loc[one, 1], names.loc[one, 0] = names.loc[one, 0], "1"
        self.slices = names[0].astype(int).to_numpy() - 1
        self._index_files(names[1].to_numpy())
        try:
            self.root = project_dir or _find_root(os.path.dirname(star_path), self.file_list[0])
        except SourceError:
            here = os.path.dirname(os.path.abspath(star_path)) if isinstance(star_path, str) else None
            base = _beside(here, self.file_list) if here else None
            if base is None:
                raise
            self.file_list, self.root = base, here
        self._as_of_catalog()
        self.N = len(parts)
        self.box, apix_hdr = self._probe()

        what = star_path if isinstance(star_path, str) else "particles"

        def col(name, default):
            if name in parts:
                return parts[name].to_numpy(dtype=np.float64)
            if optics is not None and name in optics:
                og = parts["rlnOpticsGroup"].to_numpy() if "rlnOpticsGroup" in parts else np.ones(self.N, int)
                if "rlnOpticsGroup" not in optics:  # (one row without a number: every particle's; several: which?)
                    if len(optics) != 1:
                        raise SourceError(f"{what}: the optics table has {len(optics)} rows and no rlnOpticsGroup "
                                          f"column - the particles' optics groups cannot be told apart")
                    return np.full(self.N, optics[name].iloc[0], dtype=np.float64)
                lut = dict(zip(optics["rlnOpticsGroup"], optics[name]))
                gone = sorted({g for g in pd.unique(og) if g not in lut}, key=str)
                if gone:                            # (a KeyError before: a table cut by hand, or two stars joined)
                    raise SourceError(f"{what}: the particles name optics group {', '.join(str(g) for g in gone[:5])}"
                                      f"{' ...' if len(gone) > 5 else ''}, which the optics table does not have "
                                      f"(its groups: {', '.join(str(g) for g in list(lut)[:8])})")
                return np.array([lut[g] for g in og], dtype=np.float64)
            return np.full(self.N, default, dtype=np.float64)

        if "rlnImagePixelSize" in parts or (optics is not None and "rlnImagePixelSize" in optics):
            px = float(col("rlnImagePixelSize", apix_hdr)[0])
        elif "rlnDetectorPixelSize" in parts and "rlnMagnification" in parts:     # RELION 3.0: detector pixel (um)
            px = float(col("rlnDetectorPixelSize", 0)[0]) * 1e4 / float(col("rlnMagnification", 1)[0])  # / magnification
        else:
            px = float(col("rlnDetectorPixelSize", apix_hdr)[0])
        self.apix_file = px                         # (the file's own; apix given overrides it - ImportParticles warns)
        self.apix = apix or px
        if optics is not None and "rlnCtfDataAreCtfPremultiplied" in optics:     # (per group: any group the rows use -
            # group 1 for rows without rlnOpticsGroup, as col() reads them; a flag missing in a group the rows do not use
            # is ignored, one that is no number in a group they use refused: never guessed as 0)
            og = parts["rlnOpticsGroup"].to_numpy() if "rlnOpticsGroup" in parts else np.ones(1, int)
            used = (np.isin(pd.to_numeric(optics["rlnOpticsGroup"], errors="coerce").to_numpy(),
                            pd.to_numeric(pd.Series(og), errors="coerce").to_numpy())
                    if "rlnOpticsGroup" in optics else np.ones(len(optics), bool))
            num = pd.to_numeric(optics["rlnCtfDataAreCtfPremultiplied"], errors="coerce").to_numpy(np.float64)
            if (np.isnan(num) & used).any():
                v = optics["rlnCtfDataAreCtfPremultiplied"].to_numpy()[np.isnan(num) & used][0]
                raise SourceError(f"rlnCtfDataAreCtfPremultiplied {v!r} in an optics group the particles use: not "
                                  "0 or 1 - cannot tell whether the images are CTF-premultiplied")
            pre = np.nan_to_num(num) != 0
            if (pre & used).any():
                raise SourceError("CTF-premultiplied particles are not supported")
        self.ctf_in_file = "rlnDefocusU" in parts
        if not no_ctf and self.ctf_in_file and _phase_flipped_rows(parts, optics):
            # the engine models x = CTF P + n: images already multiplied by sign(CTF) would be fitted with the wrong
            # sign in every other Thon ring (class averages, Wiener weights and maps wrong, no message)
            raise SourceError("the star file says these images are already phase-flipped (rlnCtfDataArePhaseFlipped "
                              "1), which Celeris does not model: use images that are not phase-flipped, or read these "
                              "without their CTF (--no-ctf, ImportParticles ctf none)")
        no_ctf = no_ctf or not self.ctf_in_file
        self.ctf = np.stack([col("rlnDefocusU", 1e4), col("rlnDefocusV", 1e4), col("rlnDefocusAngle", 0),
                             col("rlnPhaseShift", 0), col("rlnCtfBfactor", 0), col("rlnCtfScalefactor", 1)], 1)
        self.optics = Optics(col("rlnVoltage", 300)[0], col("rlnSphericalAberration", 2.7)[0],
                             col("rlnAmplitudeContrast", 0.1)[0], no_ctf=no_ctf)
        # optics the star file does not give, taken as 300 kV / 2.7 mm / 0.1 (ImportParticles warns: a 200 kV data set
        # read as 300 kV has every CTF wrong)
        self.optics_defaults = [] if no_ctf else [
            nm for nm in ("rlnVoltage", "rlnSphericalAberration", "rlnAmplitudeContrast")
            if nm not in parts and (optics is None or nm not in optics)]
        if optics is not None and len(optics) > 1:   # several optics groups: one set of optics for all (the engine's)
            for nm in ("rlnImagePixelSize", "rlnImageSize"):
                if nm in optics and np.ptp(col(nm, 0)) > 1e-4:
                    raise SourceError(f"{star_path if isinstance(star_path, str) else 'particles'}: the optics groups "
                                     f"differ in {nm} - import each group separately")
            for nm in ("rlnVoltage", "rlnSphericalAberration", "rlnAmplitudeContrast"):
                if nm in optics and np.ptp(col(nm, 0)) > 1e-3:
                    print(f"[warn] {nm} differs between optics groups; using the first group's")
        self.polarity_hint = "RELION extraction (normally --invert_contrast: white)"
        mp = col("rlnMicrographPixelSize", col("rlnMicrographOriginalPixelSize", self.apix)[0])
        self._mic_apix = float(mp[0])
        # per particle where the star gives rlnMicrographPixelSize per row or per optics group (sessions at different
        # magnifications, particles rescaled to one sampling: the first group's was used for every particle)
        self._mic_apix_rows = mp if len(mp) and np.ptp(mp) > 1e-6 else None
        self.mic_apix_assumed = False    # the coordinates' pixel size not given by the star nor read from a micrograph
        if "rlnMicrographPixelSize" not in parts and (optics is None or "rlnMicrographPixelSize" not in optics) \
                and "rlnMicrographName" in parts:
            self._mic_apix_rows = None
            orig = "rlnMicrographOriginalPixelSize" in parts or (
                optics is not None and "rlnMicrographOriginalPixelSize" in optics)
            self._mic_apix, read = _binned_mic_apix(self._mic_apix, parts["rlnMicrographName"], self.root,
                                                    image_pixel=not orig)
            self.mic_apix_from = "movies" if orig else "images"     # what the assumed value is (the import's warning)
            self.mic_apix_assumed = not read

    def set_micrograph_apix(self, apix: float) -> None:
        """The micrographs' pixel size (A) given by the user (ImportParticles micrograph_apix): for every particle."""
        self._mic_apix, self._mic_apix_rows, self.mic_apix_assumed = float(apix), None, False

    def micrograph_psize(self) -> np.ndarray:
        """Per particle: the pixel size (A) of the micrograph its rlnCoordinateX / Y are in."""
        rows = getattr(self, "_mic_apix_rows", None)
        return np.asarray(rows, np.float64).copy() if rows is not None else np.full(self.N, float(self._mic_apix))

    def subset(self, idx: np.ndarray):
        if getattr(self, "_mic_apix_rows", None) is not None:
            self._mic_apix_rows = self._mic_apix_rows[idx]
        super().subset(idx)

    @property
    def optics_group(self) -> np.ndarray:
        """rlnOpticsGroup; with a single one (or none: RELION 3.0) the older rlnBeamTiltClass where the rows have it."""
        p = self.parts
        og = p["rlnOpticsGroup"].to_numpy(np.int64) if "rlnOpticsGroup" in p else np.ones(self.N, np.int64)
        if "rlnBeamTiltClass" in p and len(np.unique(og)) < 2:
            return p["rlnBeamTiltClass"].to_numpy(np.int64)
        return og

    def poses(self):
        p = self.parts
        if not {"rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"} <= set(p.columns):
            return None
        out = {k: p[f"rlnAngle{k.capitalize()}"].to_numpy(np.float64) for k in ("rot", "tilt", "psi")}
        if not out["rot"].any() and not out["tilt"].any() and "rlnClassNumber" in p and p["rlnClassNumber"].nunique() > 1:
            return None        # a 2D classification's star: rot = tilt = 0, psi in plane, rlnClassNumber the 2D classes
            #                    (zero angles alone are not 2D: a refinement of top views, or one class, keeps its poses)
        # a shift is a distance in the images' pixels: with a pixel size given over the file's (apix), the file's A
        # values (its pixels x its own pixel size) are that many pixels of the given size - as 3.0's pixel values
        k = self.apix / self.apix_file if getattr(self, "apix_file", 0) and self.apix_file > 0 else 1.0
        for ax in ("X", "Y"):                        # RELION origin = -shift; 3.0: rlnOriginX in pixels
            c = f"rlnOrigin{ax}"
            o = p[c + "Angst"].to_numpy(np.float64) * k if c + "Angst" in p else \
                p[c].to_numpy(np.float64) * self.apix if c in p else np.zeros(self.N)
            out[f"shift_{ax.lower()}_a"] = -o
        if "rlnRandomSubset" in p:                   # (a row without one - nan - is not given a half set by a cast:
            h = p["rlnRandomSubset"].to_numpy(np.float64)       # the split is left to the refinement)
            if np.isfinite(h).all():
                out["half"] = (h.astype(np.int64) - 1) % 2
        if "rlnClassNumber" in p and p["rlnClassNumber"].nunique() > 1:
            c = p["rlnClassNumber"].to_numpy(np.float64)
            out["cls"] = np.maximum(np.where(np.isfinite(c), c, 0).astype(np.int64) - 1, -1)   # 0 / nan: no class -> -1
        return out

    def pick_positions(self):
        """(micrograph code per particle, pick position in A) or None."""
        p = self.parts
        if not {"rlnMicrographName", "rlnCoordinateX", "rlnCoordinateY"} <= set(p.columns):
            return None
        codes = pd.factorize(p["rlnMicrographName"])[0]
        return codes, p[["rlnCoordinateX", "rlnCoordinateY"]].to_numpy(float) * self.micrograph_psize()[:, None]


# --------------------------------------------------------------------------- cryoSPARC
def read_cs_groups(path: str):
    """(merged array, {result group: absolute metafile path})."""
    if path.endswith(".cs"):
        arr = np.load(path)
        groups = {g: os.path.abspath(path) for g in {n.split("/")[0] for n in arr.dtype.names if "/" in n}}
        return _add_passthrough(path, arr, groups)
    import yaml
    with open(path, encoding="utf-8") as fh:
        grp = yaml.safe_load(fh)
    base = os.path.dirname(os.path.abspath(path))
    groups = {}
    for gname, res in grp["results"].items():
        groups[gname] = os.path.abspath(os.path.join(base, res["metafile"].lstrip(">")))
    cache = {mf: np.load(mf) for mf in set(groups.values())}
    first = cache[next(iter(groups.values()))]
    n = len(first)
    for mf, arr in cache.items():
        if len(arr) == n and np.array_equal(arr["uid"], first["uid"]):
            continue
        # same particles in another order (e.g. extraction jobs): reorder rows by uid
        o_first, o_arr = np.argsort(first["uid"]), np.argsort(arr["uid"])
        if len(arr) != n or not np.array_equal(arr["uid"][o_arr], first["uid"][o_first]):
            raise SourceError(f"{path}: metafiles describe different particles ({os.path.basename(mf)})")
        perm = np.empty(n, np.int64)
        perm[o_first] = o_arr
        cache[mf] = arr[perm]
    # each result group comes only from its own metafile (as in cryoSPARC); other files may carry
    # stale copies of the same fields
    descr = [("uid", "<u8")]
    for g, mf in groups.items():
        descr += [d for d in cache[mf].dtype.descr if d[0].startswith(g + "/")]
    out = np.empty(n, dtype=descr)
    out["uid"] = first["uid"]
    for g, mf in groups.items():
        for f in cache[mf].dtype.names:
            if f.startswith(g + "/"):
                out[f] = cache[mf][f]
    return out, groups


def _add_passthrough(path, arr, groups):
    """A bare job .cs (e.g. extracted_particles.cs) often lacks groups that cryoSPARC keeps in the job's
    passthrough file (ctf above all). Add the missing groups from a passthrough .cs in the same folder that
    holds the same particles (matched on uid)."""
    import glob
    d = os.path.dirname(os.path.abspath(path))
    for pf in sorted(glob.glob(os.path.join(d, "*passthrough_particles*.cs"))):
        if os.path.abspath(pf) == os.path.abspath(path):
            continue
        try:
            pt = np.load(pf)
        except (OSError, ValueError):
            continue
        new = sorted({n.split("/")[0] for n in pt.dtype.names if "/" in n} - set(groups))
        if not new or len(pt) != len(arr):
            continue
        o_a, o_p = np.argsort(arr["uid"]), np.argsort(pt["uid"])
        if not np.array_equal(arr["uid"][o_a], pt["uid"][o_p]):
            continue
        perm = np.empty(len(arr), np.int64)
        perm[o_a] = o_p
        pt = pt[perm]
        add = [x for x in pt.dtype.descr if x[0].split("/")[0] in new]
        out = np.empty(len(arr), dtype=arr.dtype.descr + add)
        for f in arr.dtype.names:
            out[f] = arr[f]
        for f, *_ in add:
            out[f] = pt[f]
        groups.update({g: os.path.abspath(pf) for g in new})
        print(f"[input] {os.path.basename(path)}: added {', '.join(new)} from {os.path.basename(pf)}")
        arr = out
    return arr, groups


def cs_path(v) -> str:
    """A path field of a cryoSPARC .cs (bytes or str): decoded, without the '>' cryoSPARC puts before paths relative to
    a job's own folder (as in .csg metafiles), relative to the cryoSPARC project directory."""
    v = v.decode() if isinstance(v, bytes) else str(v)
    return v.lstrip(">")


class CryosparcSource(_StackReader):
    kind = "cryosparc"

    def __init__(self, path: str, project_dir=None, no_ctf=False, apix=None):
        path, project_dir = pathmap.native(path), pathmap.native(project_dir)     # (pathmap)
        cs, self.cs_groups = read_cs_groups(path)
        self.subsetted = False
        if "blob/path" not in cs.dtype.names:
            raise SourceError(f"{path} has no particle blob (image) fields")
        self.cs = cs
        self.N = len(cs)
        codes, uniq = pd.factorize(cs["blob/path"])
        self.file_list, self.file_idx = [pathmap.native(cs_path(u)) for u in uniq], codes.astype(np.int32)
        self.slices = cs["blob/idx"].astype(np.int64)
        # blob paths are relative to the cryoSPARC project directory (parent of the Jxx job dir)
        self.root = project_dir or _find_root(os.path.dirname(os.path.abspath(path)), self.file_list[0])
        self.box = int(cs["blob/shape"][0][0])
        self.apix_file = float(cs["blob/psize_A"][0])   # (the file's own; ImportParticles warns when apix overrides it)
        shp, psz = np.asarray(cs["blob/shape"]).reshape(self.N, -1), np.asarray(cs["blob/psize_A"], np.float64)
        if (shp != shp[0]).any() or np.ptp(psz) > 1e-4 * abs(psz[0]):     # (one sampling: each row took the first's)
            raise SourceError(f"{os.path.basename(path)}: the particles differ in box ({sorted(set(shp[:, 0].tolist()))}"
                              f" px) or pixel size ({np.min(psz):.4g} - {np.max(psz):.4g} A) - a set joined from "
                              "extractions at different samplings: import each extraction separately")
        self.apix = apix or self.apix_file
        f = cs.dtype.names
        has_ctf = "ctf/df1_A" in f
        no_ctf = no_ctf or not has_ctf

        def fld(name, default, conv=lambda v: v):
            return conv(cs[name].astype(np.float64)) if name in f else np.full(self.N, default, np.float64)

        self.ctf = np.stack([fld("ctf/df1_A", 1e4), fld("ctf/df2_A", 1e4), fld("ctf/df_angle_rad", 0, np.degrees),
                             fld("ctf/phase_shift_rad", 0, np.degrees), fld("ctf/bfactor", 0),
                             fld("ctf/scale", 1)], 1)
        kv, q0 = (fld(n, d)[0] for n, d in (("ctf/accel_kv", 300), ("ctf/amp_contrast", 0.1)))
        for n in ("ctf/accel_kv", "ctf/amp_contrast"):
            if n in f and np.ptp(cs[n]) > 1e-3:
                print(f"[warn] {n} varies between particles; using the first value")
        # Cs: the particles' median (a Global CTF Refinement fits one per exposure group: each group's own is applied
        # as an even term, _optics_rows); varying within a group is noted there
        c_ = fld("ctf/cs_mm", 2.7)
        csmm = float(np.nanmedian(c_)) if np.isfinite(c_).any() else 2.7
        self.optics = Optics(kv, csmm, q0, no_ctf=no_ctf)
        self.optics_notes = []      # what the import should say about the fitted optics (ImportParticles logs them)
        sign = cs["blob/sign"][0] if "blob/sign" in f else None
        self.polarity_hint = f"cryoSPARC blob/sign={sign:+.0f}" if sign is not None else None
        # rows of both signs (a file merging stacks of white and of dark protein: a join of imports, exported): the
        # rows unlike the first are negated as read, so the set has one contrast and one decision holds for all of it
        self.mixed_sign = False
        if sign is not None and sign != 0:
            unlike = np.asarray(cs["blob/sign"], np.float64) * float(sign) < 0
            if unlike.any():
                self.sign = np.where(unlike, -1.0, 1.0).astype(np.float32)
                self.mixed_sign = True
                self.polarity_hint += f" (first row; {int(unlike.sum()):,} rows of the other sign are negated as read)"

        self._extra_blocks = {"optics": pd.DataFrame(self._optics_rows(kv, csmm, q0, not no_ctf))}
        self._has_ctf = has_ctf

    def _optics_rows(self, kv, csmm, q0, with_ctf: bool) -> list:
        """The optics table: one row per exposure group (optics_group), with the group's fitted optics (ctf/tilt_A,
        trefoil_A, tetra_A, anisomag, its own cs_mm) as RELION's columns (optics.relion_row_from_cryosparc), so the
        import applies them as a star's (ImportParticles relion_optics)."""
        from .optics import CS_OPTICS, relion_row_from_cryosparc
        f = self.cs.dtype.names
        og = self.optics_group
        base = dict(rlnVoltage=kv, rlnSphericalAberration=csmm, rlnAmplitudeContrast=q0, rlnImagePixelSize=self.apix,
                    rlnImageSize=self.box, rlnImageDimensionality=2, rlnCtfDataAreCtfPremultiplied=0)

        def col(n):
            return self.cs[n].astype(np.float64).reshape(self.N, -1)

        def given(n):                                # any finite non-zero value (NaN rows ignored)
            return n in f and bool((np.abs(np.nan_to_num(col(n))) > 0).any())
        cs_ = col("ctf/cs_mm") if "ctf/cs_mm" in f else None
        fitted = with_ctf and (any(given(n) for n in CS_OPTICS[:4]) or
                               (cs_ is not None and np.nanmax(cs_) - np.nanmin(cs_) > 1e-6))
        rows, varied, bad = [], set(), set()
        for g in np.unique(og):
            r = dict(rlnOpticsGroupName=f"opticsGroup{int(g)}", rlnOpticsGroup=int(g), **base)
            if fitted:
                sel = og == g

                def val(n, k, default=0.0):
                    if n not in f:
                        return np.full(k, default)
                    v = col(n)[sel]
                    ok = np.isfinite(v).all(1)
                    if not ok.all():
                        bad.add(n)
                    if not ok.any():
                        return np.full(k, default)
                    v = v[ok]
                    if np.ptp(v, 0).max() > 1e-6 * max(1.0, np.abs(v).max()):
                        varied.add(n)
                    return np.median(v, 0)
                r.update(relion_row_from_cryosparc(val("ctf/tilt_A", 2), val("ctf/trefoil_A", 2), val("ctf/tetra_A", 4),
                                                   val("ctf/anisomag", 4), float(val("ctf/cs_mm", 1, csmm)[0]),
                                                   self.optics))
            rows.append(r)
        if fitted:                                   # every row the same columns (NaN would read as a phase)
            fill = dict(rlnBeamTiltX=0.0, rlnBeamTiltY=0.0, rlnOddZernike=[0.0] * 6, rlnEvenZernike=[0.0] * 9,
                        rlnMagMat00=1.0, rlnMagMat01=0.0, rlnMagMat10=0.0, rlnMagMat11=1.0)
            keys = [k for k in fill if any(k in r for r in rows)]
            for r in rows:
                for k in keys:
                    r.setdefault(k, fill[k])
                for k in ("rlnOddZernike", "rlnEvenZernike"):
                    if k in r:
                        r[k] = "[" + ",".join(f"{float(x):.10g}" for x in r[k]) + "]"   # (as a star holds it)
        notes = self.optics_notes
        if varied:
            notes.append(f"{', '.join(sorted(varied))} vary within an exposure group: each group's median is used")
        if bad:
            notes.append(f"{', '.join(sorted(bad))} hold non-finite values: those rows are left out of their group's "
                         f"value")
        if fitted and given("ctf/shift_A"):
            notes.append("ctf/shift_A (an extra shift per exposure group) is not applied")
        if fitted and cs_ is not None and np.nanmax(cs_) - np.nanmin(cs_) > 1e-6:
            notes.append(f"ctf/cs_mm differs between exposure groups ({np.nanmin(cs_):.3f} - {np.nanmax(cs_):.3f} mm): "
                         f"applied as one spherical aberration error for the data set, the groups' particle-weighted "
                         f"mean beyond Cs {csmm:.3f} mm")
        return rows

    @property
    def optics_group(self) -> np.ndarray:
        """Each particle's exposure group (ctf/exp_group_id) numbered 1, 2, ... in the order of the ids (any ids:
        cryoSPARC's need not start at 1 or be consecutive); the optics table has one row per number."""
        f = self.cs.dtype.names
        for n in ("ctf/exp_group_id", "location/exp_group_id"):
            if n in f:
                ids = self.cs[n].astype(np.int64).reshape(-1)
                if getattr(self, "_exp_ids", None) is None:     # the numbering of the whole set (the optics table's
                    self._exp_ids = np.unique(ids)              # rows): kept when a subset leaves some ids out
                return np.searchsorted(self._exp_ids, ids) + 1
        return np.ones(self.N, np.int64)

    def poses(self):
        """alignments3D: pose is the rotation vector of the transpose of our A (the convention scripts/abinitio_truth.py
        found by reconstruction), shift in pixels of alignments3D/psize_A with cryoSPARC's sign (-shift, as for 2D:
        cli.CS_SHIFT_SIGN); split = half; class (several) = cls."""
        cs, f = self.cs, self.cs.dtype.names
        if "alignments3D/pose" not in f:
            return None
        import torch
        from scipy.spatial.transform import Rotation
        from .abinitio import matrix_to_euler
        R = Rotation.from_rotvec(cs["alignments3D/pose"].astype(np.float64)).as_matrix()
        rot, tilt, psi = matrix_to_euler(torch.as_tensor(np.ascontiguousarray(R.transpose(0, 2, 1))))
        ps = cs["alignments3D/psize_A"].astype(np.float64) if "alignments3D/psize_A" in f else np.full(self.N, self.apix)
        if "alignments3D/psize_A" in f and self.apix_file > 0:      # a pixel size given over the file's: the shifts
            ps = ps * (self.apix / self.apix_file)                  # are pixels of the images (RelionSource.poses)
        sh = cs["alignments3D/shift"].astype(np.float64) * ps[:, None] if "alignments3D/shift" in f \
            else np.zeros((self.N, 2))
        out = dict(rot=rot.numpy().astype(np.float64), tilt=tilt.numpy().astype(np.float64),
                   psi=psi.numpy().astype(np.float64), shift_x_a=-sh[:, 0], shift_y_a=-sh[:, 1])
        if "alignments3D/split" in f:
            out["half"] = cs["alignments3D/split"].astype(np.int64) % 2
        if "alignments3D/class" in f:
            c = cs["alignments3D/class"].astype(np.int64)
            if "alignments3D/class_posterior" in f:     # posterior 0: no class (export.cryosparc_class)
                c[cs["alignments3D/class_posterior"] == 0] = -1
            if len(np.unique(c)) > 1 or len(np.unique(cs["alignments3D/class"])) > 1:
                out["cls"] = c                          # (one class, every row in it: a refinement - no classes; one
                                                        # class + unassigned rows, or several raw classes all
                                                        # unassigned (-1 each, as before): classes)
        return out

    mic_apix_given = 0.0        # the micrographs' pixel size (A) given by the user (ImportParticles micrograph_apix)

    def micrograph_psize(self) -> np.ndarray:
        """Per particle: the pixel size (A) of the micrograph its location/center_*_frac refer to. cryoSPARC before v4.5
        wrote no location/micrograph_psize_A (an extraction's .cs of v4.4.1 has only micrograph_uid / path / shape):
        then the user's micrograph_apix, else the micrographs' pixel size from a micrograph .cs beside the input
        (an extraction job's J*_passthrough_micrographs.cs / picked_micrographs.cs: micrograph_blob(_non_dw) or
        background_blob psize_A, matched by location/micrograph_uid)."""
        cs, f = self.cs, self.cs.dtype.names
        if "location/micrograph_psize_A" in f:
            return cs["location/micrograph_psize_A"].astype(np.float64)
        if self.mic_apix_given and self.mic_apix_given > 0:
            return np.full(self.N, float(self.mic_apix_given))
        ps = getattr(self, "_sibling_psize", None)
        if ps is None:
            ps = self._sibling_psize = self._sibling_micrograph_psize()
        if ps is None:
            raise SourceError("the particles' .cs has no location/micrograph_psize_A (cryoSPARC before v4.5) and no "
                              "micrograph .cs beside it gives the micrographs' pixel size: set micrograph_apix to the "
                              "pixel size of the micrographs the particles were extracted from")
        return ps

    def _sibling_micrograph_psize(self):
        if "location/micrograph_uid" not in self.cs.dtype.names:
            return None
        want = self.cs["location/micrograph_uid"]
        dirs = dict.fromkeys(os.path.dirname(m) for m in getattr(self, "cs_groups", {}).values())
        for d in dirs:
            try:
                names = sorted(n for n in os.listdir(d) if n.endswith(".cs") and "micrograph" in n)
            except OSError:
                continue
            for n in names:
                try:
                    m = np.load(os.path.join(d, n), mmap_mode="r")
                except (OSError, ValueError):
                    continue
                fm = m.dtype.names or ()
                col = next((c for c in ("micrograph_blob/psize_A", "micrograph_blob_non_dw/psize_A",
                                        "background_blob/psize_A") if c in fm), None)
                if col is None or "uid" not in fm:
                    continue
                uid, ps = np.asarray(m["uid"]), np.asarray(m[col], np.float64)
                o = np.argsort(uid)
                k = np.clip(np.searchsorted(uid[o], want), 0, len(uid) - 1)
                if np.array_equal(uid[o][k], want):
                    print(f"[cryosparc] micrograph pixel size from {n} ({col}): "
                          f"{', '.join(f'{v:.4g}' for v in np.unique(ps[o][k])[:4])} A")
                    return ps[o][k]
        return None

    def pick_positions(self):
        f = self.cs.dtype.names
        if "location/micrograph_uid" not in f:
            return None
        cs = self.cs
        shp = cs["location/micrograph_shape"].astype(float)
        ps = self.micrograph_psize()
        xy = np.stack([cs["location/center_x_frac"] * shp[:, 1] * ps, cs["location/center_y_frac"] * shp[:, 0] * ps], 1)
        return pd.factorize(cs["location/micrograph_uid"])[0], xy

    def _build_parts(self):
        """RELION view of the same particles (for the output .star)."""
        cs, f = self.cs, self.cs.dtype.names
        df = {"rlnImageName": self.image_names()}
        if "location/micrograph_path" in f:
            codes, uniq = pd.factorize(cs["location/micrograph_path"])
            df["rlnMicrographName"] = np.asarray([cs_path(u) for u in uniq], dtype=object)[codes]
            shp = cs["location/micrograph_shape"]  # (ny, nx)
            df["rlnCoordinateX"] = cs["location/center_x_frac"] * shp[:, 1]
            df["rlnCoordinateY"] = cs["location/center_y_frac"] * shp[:, 0]
        if self._has_ctf:
            df.update(rlnDefocusU=self.ctf[:, 0], rlnDefocusV=self.ctf[:, 1], rlnDefocusAngle=self.ctf[:, 2],
                      rlnPhaseShift=self.ctf[:, 3], rlnCtfBfactor=self.ctf[:, 4], rlnCtfScalefactor=self.ctf[:, 5])
        df["rlnOpticsGroup"] = self.optics_group        # (the optics table's rows: one per exposure group)
        return pd.DataFrame(df)


# --------------------------------------------------------------------------- plain stack
class StackSource(_StackReader):
    kind = "stack"

    def __init__(self, path: str, project_dir=None, no_ctf=True, apix=None):
        path = os.path.abspath(pathmap.native(path))
        with open_stack(path) as m:                 # (an .mrcs / .mrc, or a Celeris compact .npy stack)
            n, self.box = m.n, m.box
            self.apix = apix or m.apix or (float(meta_of(path).get("apix") or 0) if is_compact(path) else 0.0)
        if not self.apix or self.apix <= 0:
            raise SourceError("pixel size missing from the stack header; pass --apix")
        self.N, self.root = n, "/"
        self.file_list, self.file_idx = [path.lstrip("/")], np.zeros(n, dtype=np.int32)
        self.slices = np.arange(n)
        self._extra_blocks = {"optics": pd.DataFrame({
            "rlnOpticsGroupName": ["opticsGroup1"], "rlnOpticsGroup": [1], "rlnImagePixelSize": [self.apix],
            "rlnImageSize": [self.box], "rlnImageDimensionality": [2], "rlnCtfDataAreCtfPremultiplied": [0]})}
        self.ctf = np.tile([1e4, 1e4, 0, 0, 0, 1], (n, 1)).astype(np.float64)
        self.optics = Optics(300.0, 2.7, 0.1, no_ctf=True)
        self.polarity_hint = None

    def _build_parts(self):
        return pd.DataFrame({"rlnImageName": self.image_names(), "rlnOpticsGroup": np.ones(self.N, dtype=int)})


def open_source(path: str, project_dir=None, no_ctf=False, apix=None):
    path, project_dir = pathmap.native(path), pathmap.native(project_dir)  # (recorded on WSL or Windows: pathmap)
    if os.path.isfile(os.path.join(path, "job.json")):          # a Celeris Extract job folder
        from .export import job_source
        return job_source(path, no_ctf=no_ctf, apix=apix)
    if path.endswith((".cs", ".csg")):
        return CryosparcSource(path, project_dir, no_ctf, apix)
    if path.endswith((".mrcs", ".mrc")) or is_compact(path):
        return StackSource(path, project_dir, True, apix)
    return RelionSource(path, project_dir, no_ctf, apix)


def load_particles(path: str, project_dir=None):
    """Convenience for small data sets / scripts: everything in memory."""
    src = open_source(path, project_dir)
    return src.blocks, src.parts, src.read_all(), src.ctf, src.apix, src.optics


def find_duplicates(mic, xy_a, shift_a, score, min_dist_a):
    """Boolean mask of duplicates: within one micrograph, aligned centres (pick + fitted shift) closer than
    min_dist_a; the higher-scoring particle of each close pair is kept (greedy, best first)."""
    from scipy.spatial import cKDTree
    centre = np.asarray(xy_a, dtype=np.float64) + shift_a
    span = np.ptp(centre, axis=0).max() + 10 * min_dist_a + 1.0
    pts = centre + np.stack([np.asarray(mic, dtype=np.float64) * span, np.zeros(len(mic))], 1)  # mics far apart
    pairs = cKDTree(pts).query_pairs(min_dist_a, output_type="ndarray")
    dup = np.zeros(len(mic), bool)
    if len(pairs) == 0:
        return dup
    rank = np.empty(len(score), np.int64)
    rank[np.argsort(-np.asarray(score), kind="stable")] = np.arange(len(score))
    i, j = pairs[:, 0], pairs[:, 1]
    better = np.where(rank[i] < rank[j], i, j)
    worse = np.where(rank[i] < rank[j], j, i)
    order = np.argsort(rank[better], kind="stable")  # a particle's own fate is settled before its pairs are used
    for bt, wr in zip(better[order], worse[order]):
        if not dup[bt]:
            dup[wr] = True
    return dup
