# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One movie of one job: motion correction and the CTF fit, gain and gain defects, picking, extraction, the per-thread
stages kept on the GPU and the I/O thread.
Moved from pipeline.py; celeris.pipeline re-exports every name.
"""
from __future__ import annotations

import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
import torch

from . import pathmap
from . import gpu
from . import curate
from . import gainest as ge
from . import micstore
from . import picking as pk
from . import pickon
from . import regions as rg
from . import preprocess as pp
from .engine import Optics
from .project import Job, Project, particle_uids, stored_picks
from .pipeline_settings import MotionSettings, junk_mode, ctf_mode, given_phase, legacy_phase, phase_mode, phase_range, PickSettings, DEDUP_PICK_HALF, optics_of, is_stain
from .pipeline_jobs import (
    pick_settings_of, _vote_shape, raw_features, noise_seed, pick_candidates, learned_confirm, picks_dark, resolve_dark,
    src_box_of,
    _recentred, FILAMENT_COLUMNS, MEMBRANE_COLUMNS, _dedup, _lock, membrane_mode, refocus_optics_refusal
)


def save_regions(path: str, compact: dict):
    """An .npz written whole or not at all (a temporary name, then os.replace): a region map, membranes, ... The
    temporary name is short and its own (in the same folder, created exclusively; the umask's permissions as before):
    the destination's name plus a suffix ran past the 255-byte limit for a long micrograph name."""
    import uuid
    tmp = os.path.join(os.path.dirname(os.path.abspath(path)),
                       f".reg{os.getpid()}_{threading.get_ident()}_{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "xb") as fh:
            np.savez_compressed(fh, **compact)
        pathmap.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def regions_for(project: Project, mic_job: Job, movie_id: int, img, apix: float, dark: bool = True):
    """A micrograph's region map: the one its MotionCtf job made (in this run's memory, else its data/NNN/Regions file,
    when made with the same contrast), else made now from img (MotionCtf jobs without junk_mask, older ones)."""
    rm = _mem_regions.get((mic_job.id, movie_id))
    if rm is not None and rm.prob.device == img.device and rm.dark == bool(dark):
        return rm
    mv = project.movie(movie_id)
    p = os.path.join(mic_job.data_path, "Regions", mv["subdir"] or "", mv["stem"] + ".npz")
    if os.path.exists(p):
        try:
            c = rg.load_compact(p)
            if "prob" in c and bool(c.get("dark", True)) == bool(dark):
                return rg.from_compact(c, img.device)
        except (OSError, ValueError, KeyError):    # a cut-short file: made again below
            pass
    return rg.region_map(img, apix, dark=dark)


# ------------------------------------------------------------------------------- one movie of one job
class _ThreadDict:
    """A dict of its own for every thread: the stages of one movie keep its micrograph and picks on the GPU of the
    worker doing that movie (pipeline._run with several GPUs: one worker thread per GPU, each on its own movies)."""
    def __init__(self):
        self._tl = threading.local()

    def _d(self) -> dict:
        d = getattr(self._tl, "d", None)
        if d is None:
            d = self._tl.d = {}
        return d

    def __getitem__(self, k):
        return self._d()[k]

    def __setitem__(self, k, v):
        self._d()[k] = v

    def __contains__(self, k):
        return k in self._d()

    def __len__(self):
        return len(self._d())

    def get(self, k, default=None):
        return self._d().get(k, default)

    def pop(self, k, *default):
        return self._d().pop(k, *default)

    def clear(self):
        self._d().clear()
_gain_cache: dict = {}    # (gain file, orientation or None, frame shape) -> (gain at that shape, orientation)
_mem = _ThreadDict()      # movie_id -> (micrograph on the GPU, apix, CTF): stages of one movie in one run (per thread)
_mem_picks = _ThreadDict()    # (pick job id, movie_id) -> picks (per thread)
_pick_writes = _ThreadDict()  # (pick job id, movie_id) -> (the writer thread's _write_picks of them, its rev, mrev):
                              # several GPUs (picks_for_extract)
_mem_regions = _ThreadDict()  # (MotionCtf job id, movie_id) -> its RegionMap (per thread; the file is written later)
_mem_ctf: dict = {}       # (project root, MotionCtf job id, movie_id) -> (du, dv, angle, patch) (the project: job ids
                          # repeat across projects, _phase_key): the catalog row is written on the
                          # I/O thread, and extraction can reach a micrograph first (single-frame micrographs)
_mem_phase: dict = {}     # _phase_key -> shift in degrees or None, only until the I/O thread commits the row
_mem_write = _ThreadDict()    # (MotionCtf job id, movie_id) -> the I/O thread's write of its files and catalog row:
                              # a Curate job / the panel's limits judge the micrograph from that row (_run waits for it)
_n_live: dict = {}       # job folder -> figures drawn while processing (figures = N)
_n_seen: dict = {}        # job folder -> micrographs processed in this run (figures = "sample")


def _jk(job: Job) -> str:
    """A job's key in this process's caches: its folder (job numbers repeat across projects); a stand-in job without
    one (tests, scripts) by its number."""
    p = getattr(job, "path", None)
    return os.path.abspath(p) if p else f"#{job.id}"


_SAMPLE = {1, 2, 5, 10, 20, 50}


def _live_figure(job: Job, figures) -> bool:
    """Draw this micrograph's figure now? figures = "all", or a number N while fewer than N have been drawn (the
    count starts from the figures already in the job's folder, so a resumed job does not draw N more)."""
    with _lock:
        return _live_figure_(job, figures)


def _live_figure_(job: Job, figures) -> bool:
    if figures == "all":
        return True
    jk = _jk(job)                                    # (job numbers repeat across projects: its folder)
    if figures == "sample":                          # early ones (is the data good?) then a steady trickle
        k = _n_seen[jk] = _n_seen.get(jk, 0) + 1
        return k in _SAMPLE or k % 100 == 0
    try:
        n = int(figures)
    except (TypeError, ValueError):
        return False
    if jk not in _n_live:
        try:                                         # (a folder that cannot be listed: none drawn now - a figure
            d = job.file("figures")                  # never keeps a micrograph from being written)
            _n_live[jk] = sum(f.endswith(".png") and not f.endswith(".light.png")
                              for f in (os.listdir(d) if os.path.isdir(d) else []))
        except OSError:
            return False
    if _n_live[jk] >= n:
        return False
    _n_live[jk] += 1
    return True
_sel_cache: dict = {}     # (project root, Select job id) -> uids
_rc_cache: dict = {}      # (project root, re-centring Extract job id) -> per-movie particles


class _Writer(ThreadPoolExecutor):
    """The I/O thread: one worker (catalog order kept); check() raises the first failed write. At most max_pending
    writes wait (each holds its images): a full-size re-centred extraction (366k particles, box 300, 4,802
    micrographs) cut faster than one thread wrote them and its queue held 75 GB of images - with other jobs on the
    machine, the kernel killed a refinement."""
    def __init__(self, max_pending: int = 16):
        super().__init__(1)
        self.futs = []
        self.max_pending = max_pending
        self._fl = threading.Lock()                  # (submitted from several GPU workers)

    def submit(self, *a, **k):
        from concurrent.futures import FIRST_COMPLETED, wait
        while True:
            with self._fl:
                pending = [f for f in self.futs if not f.done()]
            if len(pending) < self.max_pending:
                break
            wait(pending, return_when=FIRST_COMPLETED)
        f = super().submit(*a, **k)
        with self._fl:
            self.futs.append(f)
        return f

    def check(self):
        with self._fl:                               # (each future asked once: one ending between two passes
            state = [(f, f.done()) for f in self.futs]   # was in neither list, its error lost)
            done = [f for f, d in state if d]
            self.futs = [f for f, d in state if not d]
        for f in done:
            if f.exception() is not None:
                raise RuntimeError("writing results failed") from f.exception()


def _release(item):
    """Free a shared-memory block, or the frames of a reader queue item (i, (shm, frames)): unlinked first (the
    /dev/shm name goes now), then closed if no array still views it (else when the last view is collected)."""
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], tuple):
        item = item[1][0]
    if item is None or isinstance(item, (BaseException, tuple)):
        return
    for f in (item.unlink, item.close):
        try:
            f()
        except (FileNotFoundError, BufferError):
            pass


def _release_name(name: str):
    from multiprocessing import shared_memory
    try:
        shm = shared_memory.SharedMemory(name=name)
        shm.close()
        shm.unlink()
    except FileNotFoundError:
        pass


def _io(executor, fn, *args, **kw):
    """Run a file write (+ its catalog entry) on the I/O thread if there is one: the GPU loop does not wait."""
    return executor.submit(fn, *args, **kw) if executor else fn(*args, **kw)


_ahead: dict = {}             # (project root, MotionCtf job id, movie id) -> Future of a micrograph read ahead
_ahead_lock = threading.Lock()  # (read_ahead: an Extract-only chain's reader thread; taken by _load_mic on a GPU worker)


def _ahead_key(project: Project, mic_job: Job, movie_id: int) -> tuple:
    return os.path.abspath(project.root), int(mic_job.id), int(movie_id)


def _file_tag(path: str) -> tuple:
    """What tells a file made again at the same path (MotionCtf's gain remake): inode, size, modification time."""
    st = os.stat(path)
    return st.st_ino, st.st_size, st.st_mtime_ns


def _read_one(project: Project, mic_job: Job, movie_id: int):
    from .maputil import read_micrograph
    path = project.micrograph(mic_job, movie_id)["path"]
    tag = _file_tag(project.abs(path))               # (before the read: a file replaced during it reads again)
    return path, tag, read_micrograph(project.abs(path))


def read_ahead(pool, project: Project, mic_job: Job, movie_id: int) -> None:
    """Start reading a micrograph on the pool's threads (pipeline._run, a chain without MotionCtf: several reads at
    once on a network drive - 1 thread 129 MB/s, 8 threads 575 MB/s measured on NFS); _load_mic takes it. Nothing
    once the pool is shut (the run ending: no read left held after its cleanup)."""
    key = _ahead_key(project, mic_job, movie_id)
    with _ahead_lock:
        if key not in _ahead:
            try:
                _ahead[key] = pool.submit(_read_one, project, mic_job, movie_id)
            except RuntimeError:                     # (cannot schedule new futures after shutdown)
                pass


def extract_reads(project: Project, job: Job, movie_id: int) -> bool:
    """Whether the Extract job cuts a particle from this micrograph as far as is known before its picks are read: a
    re-centring one only where an aligned particle lies (pipeline._run reads only those ahead)."""
    if not job.params.get("recenter"):
        return True
    try:
        with _lock:
            rc = _rc_cache.get(_ck(project, job))
            if rc is None:
                _rc_cache.clear()
                rc = _rc_cache[_ck(project, job)] = _recentred(project, job)
    except Exception:                                # noqa: BLE001 - its error is the extraction's (said there)
        return True
    return movie_id in rc


def drop_ahead(project: Project, mic_job: Job, movie_id: int | None = None) -> None:
    """Forget a micrograph read ahead that was not used (its movie skipped), or all of the job's (movie_id None)."""
    with _ahead_lock:
        keys = ([_ahead_key(project, mic_job, movie_id)] if movie_id is not None else
                [k for k in _ahead if k[:2] == _ahead_key(project, mic_job, 0)[:2]])
        futs = [_ahead.pop(k) for k in keys if k in _ahead]
    for f in futs:
        f.cancel()


def picks_pending(pj: Job) -> bool:
    """A threshold or membrane change saved on the picks job's page that its stored picks (n_kept, keep) do not show
    yet (pickthreshold.pending; membrane_applied behind membrane_rev - every picker type, whatever its membrane
    modes)."""
    from .pickthreshold import pending as threshold_pending
    a = pj.params.get("membrane_applied")
    applied = int(a.get("rev", 0)) if isinstance(a, dict) else 0
    return threshold_pending(pj) or applied < int(pj.params.get("membrane_rev") or 0)


_said_stored: dict = {}


def current_picks(project: Project, pj: Job, movie_id: int, z: dict, quick: bool = False):
    """One micrograph's stored picks z (Project.picks: xy_a, keep, threshold, candidate columns) as the picks job's
    parameters make them now: while a threshold or membrane change saved on its page waits to be applied
    (picks_pending), keep - and, for a membrane change, the candidates' membrane columns (mode along: the candidates)
    - computed here from the stored candidates, as its re-flag will (pickthreshold.reflag: membranepick.mic_columns,
    rule_values, keep_for), and nothing of the job written: an Extract cut the stored keep, the old one's. Unchanged
    when nothing waits, for TomoPick, and for a TemplateMatch cut at its false-discovery rate (a cut of the whole job)
    or with a membrane change (its own membrane modes): the stored keep until the job's re-flag, said once. None when
    the computation failed (said once; the caller cuts nothing now: a later pass, or the applied change, decides), and
    with quick when it would need a micrograph-sized map (a mode-along membrane change, a P(ice) limit on candidates
    without region values) - the caller (_takes) then takes the micrograph and its extraction decides."""
    if not picks_pending(pj):
        return z
    from .pickthreshold import _limit, _rev, _tm_fdr, keep_for, kind, rule_values
    p = pj.params
    a = p.get("membrane_applied")
    mpend = (int(a.get("rev", 0)) if isinstance(a, dict) else 0) < int(p.get("membrane_rev") or 0)
    if kind(pj) == "tomo" or (pj.type == "TemplateMatch" and (_tm_fdr(p) or mpend)):
        key = (os.path.abspath(project.root), pj.id, _rev(p))
        if not _said_stored.get(key):
            _said_stored[key] = True
            print(f"[{pj.name}] a change saved on its page is not applied yet: its picks are cut as stored until it is")
        return z
    try:
        cols = {k: v for k, v in z.items() if k not in ("keep", "threshold")}
        if mpend:
            from .membranepick import mic_columns, mode
            md = mode(p)
            if md == "along" and quick:
                return None
            if md != "off":
                cols = {k: v for k, v in mic_columns(project, pj, p, int(movie_id), cols).items() if k != "mrev"}
        xy = np.asarray(cols["xy_a"], np.float64).reshape(-1, 2)
        if not len(xy):
            return dict(z, **cols, keep=np.zeros(0, bool))
        if quick and _limit(pj, p) > 0 and ("region" not in cols
                                            or not np.isfinite(np.asarray(cols["region"], np.float64)).all()):
            return None
        zz = rule_values(project, pj, dict({k: v for k, v in cols.items() if k != "xy_a"},
                                           movie=np.full(len(xy), int(movie_id)), x_a=xy[:, 0], y_a=xy[:, 1]), p)
        at = np.asarray(cols["auto_th"], np.float64) if "auto_th" in cols else np.zeros(0)
        auto = float(at[0]) if len(at) and np.isfinite(at[0]) else None
        first = p.get("threshold_history") or []
        if auto is None and (first[0].get("threshold") if first else p.get("threshold")) in (None, 0, 0.0):
            with project._db() as c:                 # (an older job that ran automatic: the catalog's, full precision
                r = c.execute("SELECT threshold FROM picks WHERE job_id=? AND movie_id=?",    # as reflag reads it)
                              (pj.id, int(movie_id))).fetchone()
            auto = float(r[0]) if r and r[0] is not None and np.isfinite(float(r[0])) else None
        keep = keep_for(pj, p, {k: v for k, v in zz.items() if k != "movie"}, auto)[0]    # (as reflag's part)
    except Exception as e:                           # noqa: BLE001 - nothing cut now
        key = (os.path.abspath(project.root), pj.id, _rev(p), "failed")
        if not _said_stored.get(key):
            _said_stored[key] = True
            print(f"[{pj.name}] the change saved on its page could not be applied to its picks here ({e!r}): those "
                  f"micrographs are cut once it is applied")
        return None
    out = stored_picks(cols, keep)
    out["threshold"] = z.get("threshold", np.float32(np.nan))
    return out


def _mic_ctf(project: Project, mic_job: Job, movie_id: int):
    """The micrograph's CTF as _load_mic gives it, without reading its image (an extraction cutting nothing there)."""
    if movie_id in _mem:
        return _mem[movie_id][2]
    return _row_ctf(project.micrograph(mic_job, movie_id))


def _load_mic(project: Project, mic_job: Job, movie_id: int):
    from .maputil import read_micrograph
    if movie_id in _mem:
        return _mem[movie_id]
    with _ahead_lock:
        fut = _ahead.pop(_ahead_key(project, mic_job, movie_id), None)
    d = got = None
    if fut is not None:
        try:
            got = fut.result()
        except Exception:                            # noqa: BLE001 - read once more here: its error as without
            got = None                               # the read-ahead (a freed micrograph's message)
    m = project.micrograph(mic_job, movie_id)        # (its row after the read: a remake ended meanwhile - its CTF)
    mpath = project.abs(m["path"])
    if got is not None:
        path, tag, d = got                           # (made again since - another path, or the same file
        try:                                         # rewritten: its file now)
            d = d if path == m["path"] and tag == _file_tag(project.abs(path)) else None
        except OSError:
            d = None
    if d is None and micstore.usable(mpath):         # the compact copy (micstore.py): int8 codes to the GPU, decoded there
        try:
            return micstore.read_coded(mpath).torch(gpu.default()), float(m["apix"]), _row_ctf(m)
        except Exception:                            # noqa: BLE001 - a damaged copy (zstd's errors too): the MRC, or "freed" when it is gone too
            pass
    try:
        if d is None:
            d = read_micrograph(mpath)  # (ny, nx): a single-section stack (1, ny, nx) read in place too
    except FileNotFoundError:                        # freed to save space (micfree.py): say so, and how to get it back
        from .micfree import Freed, missing_message
        why = missing_message(project, m["path"], m.get("stem", ""))
        if why is None:
            raise
        raise Freed(why) from None
    # a float16 micrograph goes to the GPU as it is and is converted there (exact; numpy's float16 -> float32 cast
    # is slow: ~1.2 ns a value)
    img = (torch.from_numpy(d).to(gpu.default()).float() if d.dtype == np.float16
           else torch.as_tensor(np.asarray(d, dtype=np.float32), device=gpu.default()))
    return img, float(m["apix"]), _row_ctf(m)


def _row_ctf(m):
    """Read defocus, astigmatism, patch and phase from one revision of one catalog row."""
    meta = json.loads(m["meta"] or "{}") or {}
    return pp.CTFFit(m["defocus_u"], m["defocus_v"], m["defocus_angle"], m.get("ctf_fit_res"), 0., {},
                     patch=meta.get("ctf_patch"), phase_shift=_measured_phase(meta))


def _measured_phase(meta):
    """Missing and nonfinite shifts have no measurement. Zero can be measured."""
    try:
        v = float(meta.get("phase_shift_deg"))
        return v if math.isfinite(v) else None
    except (TypeError, ValueError, AttributeError):
        return None


def _phase_shift_of(m) -> float:
    """A micrograph row's phase-plate shift in degrees (its meta's phase_shift_deg, fitted or imported), else 0."""
    try:
        meta = m["meta"] if "meta" in m.keys() else None
        return _measured_phase(json.loads(meta) if isinstance(meta, str) else meta) or 0.0
    except (TypeError, ValueError, AttributeError):
        return 0.0


HALVES_APIX_A = 2.0          # MotionSettings.keep_halves: the even / odd sums are kept at this pixel (or the micrograph's)
_halves_n: dict = {}         # MotionCtf job folder -> even / odd sums kept so far (this process; counted from its files first)


def halves_path(job: Job, movie: dict) -> str:
    """Where a MotionCtf job keeps one micrograph's even / odd dose-weighted sums (keep_halves)."""
    return os.path.join(job.data_path, "Halves", movie["subdir"] or "", movie["stem"] + ".mrcs")


def keep_halves_of(params: dict) -> int:
    """A MotionCtf job's keep_halves as it runs: jobs made before the setting keep none (as they ran: a resumed or
    live job of an older version does not start writing even / odd sums into its data folder)."""
    return int(params.get("keep_halves", 0) or 0)


def _keep_halves(job: Job, n_keep: int) -> bool:
    """Whether this micrograph's even / odd sums are kept: the job's first n_keep (-1: all)."""
    if not n_keep:
        return False
    if n_keep < 0:
        return True
    with _lock:
        jk = _jk(job)
        if jk not in _halves_n:
            root = os.path.join(job.data_path, "Halves")
            _halves_n[jk] = sum(f.endswith(".mrcs") for _, _, fs in os.walk(root) for f in fs) \
                if os.path.isdir(root) else 0
        if _halves_n[jk] >= n_keep:
            return False
        _halves_n[jk] += 1
        return True


def _halves_binned(mic) -> tuple[np.ndarray, float]:
    """The even / odd sums Fourier-binned to HALVES_APIX_A (never finer than they are): (2, ny, nx) float32, pixel."""
    from .denoise import fourier_bin
    e, a = fourier_bin(mic.halves[0], mic.apix, HALVES_APIX_A)
    o, _ = fourier_bin(mic.halves[1], mic.apix, HALVES_APIX_A)
    return torch.stack([e, o]).cpu().numpy(), a


# A MotionCtf run draws at its end the figures of its first micrograph and of up to 10 outliers (pipeline.finish), known
# only then. They were made again from the movies (read, motion, CTF: 1-2 s each). The run keeps what movie_figure
# reads instead - frame shifts, local motion, the binned image shown, the CTF fit with its profile, the even / odd
# FRC - of the micrographs that may be asked for: the first FIG_KEEP_FIRST of the run and, after them, those
# FIG_KEEP_MAD from the median of the micrographs so far in a value micrograph_stats judges. Over FIG_KEEP_MB the
# ones nearest the median go. One not kept (a resumed job's earlier micrographs, another process's, an outlier only
# by the final statistics) is made from its movie as before.
# What is kept is tagged with the micrograph's result - the identity (inode, mtime, size) of the Stats file its catalog
# write made (_stats_token) - and is served only while that file is the micrograph's Stats file (kept_figure): never
# across results, whichever write came last, in this process or another. A figure file is stamped as of its result
# (its mtime set to the Stats file's, _publish); one that is not (an earlier result's, a render that lost a race, one
# drawn before this rule) is not current (figure_is_current) and is drawn again when asked for. Cleanup costs speed
# only: no run owns a record.
FIG_KEEP_FIRST = 64
FIG_KEEP_MAD = 3.0
FIG_KEEP_MB = 192
FIG_ROW_BYTES = 512        # a value row in the limit (7 floats in a list with its key: ~300 B as Python objects)
FIG_ROWS = 4096            # value rows a job's record holds (its latest micrographs: the running median's window)
FIG_JOBS = 4               # job records held (the latest used)
# job folder -> dict(rows={movie id: value row}, first=lowest movie id seen, kept={movie id: (mic, fit, frc, bytes,
# Stats token)}); oldest record first
_fig_kept: dict = {}
_fig_defects: list = []    # tracebacks of unexpected errors while keeping or drawing a figure (tests/conftest.py fails a
                           # test that leaves one: a defect of this code is never only a log line)


def figure_run(jobs):
    """A run of these jobs starts in this process (pipeline.run): what was kept for them before is dropped."""
    for j in jobs:
        drop_kept_figures(j)


def end_figure_run(jobs):
    """A run ends (pipeline.run's finally; finish() drops its job's too): what was kept for its jobs goes. A run of
    the same job that goes on in this process draws its figures from the movies."""
    for j in jobs:
        drop_kept_figures(j)


def _fig_values(stats: dict, fit) -> list:
    """The values Project.micrograph_stats finds outliers in (or what they follow from), nan where there is none."""
    num = lambda v: float("nan") if v is None else float(v)
    ok = fit.score is not None and not fit.failed
    ex = stats.get("exposure_e_a2")
    return [num(stats.get("motion_path_a")), (fit.defocus_u + fit.defocus_v) / 2 if ok else float("nan"),
            fit.defocus_u - fit.defocus_v if ok else float("nan"), num(fit.fit_res_a) if ok else float("nan"),
            num(stats.get("ice_ring")), float(np.log(ex)) if ex and ex > 0 else float("nan"),
            num(fit.phase_shift) if ok else float("nan")]


def _fig_scores(rows: list) -> np.ndarray:
    """Per row, its largest distance from the columns' medians in MADs (micrograph_stats' measure)."""
    import warnings
    v = np.asarray(rows, float)
    with warnings.catch_warnings():                  # (a column of nan only: no such value in this job)
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(v, 0)
        mad = np.nanmedian(np.abs(v - med), 0) * 1.4826 + 1e-9
        return np.nan_to_num(np.nanmax(np.abs(v - med) / mad, 1), nan=0.0)


def _fig_record(job: Job) -> dict:
    """The job's record (under _lock), made the latest; over FIG_JOBS records the oldest goes."""
    jk = _jk(job)
    r = _fig_kept.pop(jk, None) or dict(rows={}, first=None, kept={})
    _fig_kept[jk] = r
    while len(_fig_kept) > FIG_JOBS:
        del _fig_kept[next(iter(_fig_kept))]
    return r


def _fig_wanted(job: Job, movie_id: int, row: list) -> bool:
    """Would this micrograph's figure inputs be kept: among the run's first FIG_KEEP_FIRST, or FIG_KEEP_MAD from the
    median of the latest micrographs (its earlier values replaced). Changes nothing (_fig_commit does)."""
    with _lock:
        r = _fig_kept.get(_jk(job))
        rows = dict(r["rows"]) if r is not None else {}
    rows.pop(int(movie_id), None)
    rows[int(movie_id)] = row
    if len(rows) <= FIG_KEEP_FIRST:
        return True
    return float(_fig_scores(list(rows.values()))[-1]) > FIG_KEEP_MAD


def _fig_total() -> int:
    return sum(e[3] for r in _fig_kept.values() for e in r["kept"].values()) \
        + FIG_ROW_BYTES * sum(len(r["rows"]) for r in _fig_kept.values())


def _fig_commit(job: Job, movie_id: int, row: list | None, entry, token):
    """The micrograph's catalog write: its value row counted (once: its latest values; None: no figure inputs for this
    result) and its figure inputs kept (entry from _fig_inputs) as of result `token`, or what was kept of an earlier
    result dropped. Over FIG_KEEP_MB (value rows counted) kept inputs go - older jobs' first, then the ones nearest
    the median, a job's first micrograph last - then older jobs' records, then the oldest rows."""
    mid = int(movie_id)
    limit = FIG_KEEP_MB * 2 ** 20
    with _lock:
        r = _fig_record(job)
        r["kept"].pop(mid, None)
        r["rows"].pop(mid, None)
        if row is not None:
            r["rows"][mid] = row
            r["first"] = mid if r["first"] is None else min(r["first"], mid)
            while len(r["rows"]) > FIG_ROWS:
                del r["rows"][next(iter(r["rows"]))]
            if entry is not None and token not in (None, UNREADABLE):
                r["kept"][mid] = (*entry, token)
        if _fig_total() <= limit:
            return
        try:
            _fig_evict(r, limit)
        except BaseException:                        # (out of memory while evicting: the new entry is not kept)
            r["kept"].pop(mid, None)
            raise


def _fig_evict(r: dict, limit: int):
    """Under _lock, over the limit: see _fig_commit."""
    order = []
    for rank, rec in enumerate(_fig_kept.values()):
        sc = dict(zip(rec["rows"], _fig_scores(list(rec["rows"].values())))) if rec["rows"] else {}
        order += [(i == rec["first"], rank, sc.get(i, 0.0), id(rec), i) for i in rec["kept"]]
    recs = {id(x): x for x in _fig_kept.values()}
    for *_, rid, i in sorted(order, key=lambda o: o[:3]):
        if _fig_total() <= 0.9 * limit:
            return
        del recs[rid]["kept"][i]
    while len(_fig_kept) > 1 and _fig_total() > limit:
        del _fig_kept[next(iter(_fig_kept))]
    while r["rows"] and _fig_total() > limit:
        del r["rows"][next(iter(r["rows"]))]


def _fig_bytes(x, seen: set | None = None) -> int:
    """Bytes held by the arrays in x: through dicts, lists, dataclasses and SimpleNamespace (a fit's profile, patch
    and its default-band fit with a profile of its own), each allocation once - a view counts as the array it keeps
    alive."""
    from dataclasses import is_dataclass
    from types import SimpleNamespace
    seen = set() if seen is None else seen
    if x is None or isinstance(x, (str, bytes, int, float, bool)):
        return 0
    if isinstance(x, np.ndarray):
        while isinstance(x.base, np.ndarray):
            x = x.base
        if id(x) in seen:
            return 0
        seen.add(id(x))
        return x.nbytes
    if torch.is_tensor(x):
        st = x.untyped_storage()
        if st.data_ptr() in seen:
            return 0
        seen.add(st.data_ptr())
        return st.nbytes()
    if id(x) in seen:
        return 0
    seen.add(id(x))
    if isinstance(x, dict):
        return sum(_fig_bytes(v, seen) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(_fig_bytes(v, seen) for v in x)
    if (is_dataclass(x) and not isinstance(x, type)) or isinstance(x, SimpleNamespace):    # (a fit, a kept mic - not
        return sum(_fig_bytes(v, seen) for v in vars(x).values())                         # any object: its class,
    return 0                                                                              # module ... lead everywhere)


def _fig_entry(mic, fit, frc_eo, shown):
    """(mic for movie_figure, fit, FRC, bytes) of one micrograph, or None when it alone is above a quarter of
    FIG_KEEP_MB (a display image that is not binned)."""
    from types import SimpleNamespace
    m = SimpleNamespace(shifts=mic.shifts, local=mic.local, apix=mic.apix, shown=shown, sum=None, sum_dw=None,
                        halves=())
    size = _fig_bytes((m, fit, frc_eo))
    return None if size > FIG_KEEP_MB * 2 ** 20 / 4 else (m, fit, frc_eo, size)


FIG_EXPECTED = (OSError, MemoryError)    # what keeping or drawing a figure may meet in the machine (and out of GPU
                                         # memory: gpu.is_oom); anything else is a defect of this code


def _fig_error(job: Job, mv: dict, what: str, e: BaseException, log=print) -> tuple[bool, str]:
    """(out of memory, text) of an error keeping or drawing a figure, said: the machine's in one line, anything else
    with its traceback, also in _fig_defects."""
    import traceback
    oom = gpu.is_oom(e) or isinstance(e, MemoryError)
    if oom or isinstance(e, FIG_EXPECTED):
        log(f"[{getattr(job, 'name', '')}] {mv.get('stem', '')}: {what} ({e!r}); its figure is made from the movie "
            f"if asked for")
        return oom, repr(e)
    text = "".join(traceback.format_exception(type(e), e, e.__traceback__))
    _fig_defects.append(text)
    log(f"[{getattr(job, 'name', '')}] {mv.get('stem', '')}: {what}, an unexpected error:\n{text}")
    return oom, text


def _fig_inputs(job: Job, mv: dict, mic, fit, stats: dict, data, log=print):
    """(value row, entry) for a micrograph's catalog write (_fig_commit): its values, and what movie_figure reads of it
    (_fig_entry) when the run's end may ask for its figure (_fig_wanted), else None. Never the micrograph's failure
    (a device fault is): an error gives (None, None) and is said (_fig_error)."""
    oom = False
    try:
        row = _fig_values(stats, fit)
        if not _fig_wanted(job, mv["id"], row):
            return row, None
        from .plots_preprocess import shown_image
        frc_eo = pp.frc(*mic.halves, mic.apix, n_shell=120) if mic.halves else None
        return row, _fig_entry(mic, fit, frc_eo,
                               shown_image(torch.from_numpy(data) if data is not None else mic.sum_dw.cpu(), mic.apix))
    except Exception as e:                           # noqa: BLE001 - said in _fig_error; the exception is not kept
        if gpu.device_fault(e):
            raise
        oom = _fig_error(job, mv, "figure inputs not kept", e, log)[0]
    # (here the exception, its traceback and the frames holding the FRC's tensors are gone: the memory can be given back)
    if oom:
        gpu.release_after_oom()
    return None, None


UNREADABLE = ("unreadable",)    # a Stats file that is there but cannot be read: no figure is current, nothing served


def _stats_token(path: str):
    """(inode, mtime, size) of a Stats file - which result of a micrograph it is -, None (no such file) or
    UNREADABLE."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    except OSError:
        return UNREADABLE
    return (st.st_ino, st.st_mtime_ns, st.st_size)


def _fig_token(job: Job, mv: dict):
    """The micrograph's result now (_stats_token of its Stats file); None: no Stats file (a job made before them)."""
    return _stats_token(job.per_movie("Stats", mv, ".json"))


def _fig_files(job: Job, mv: dict) -> list:
    from . import plotstyle
    f = job.figure(mv)
    return sorted({f, f[:-4] + ".plot.json", *(plotstyle.variant(f, n) for n in ("dark", "light"))})


def _ident(path: str):
    """Which file is at path now: (inode, mtime, size), or None. A figure is saved by temp + replace: a new file."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_ino, st.st_mtime_ns, st.st_size)


def figure_is_current(job: Job, mv: dict, path: str, token="now") -> bool:
    """A micrograph's figure file is of its current result: stamped with its Stats file's mtime (_publish). Without a
    Stats file (a job made before them): any figure file is; with one that cannot be read: none."""
    token = _fig_token(job, mv) if token == "now" else token
    if token is UNREADABLE:
        return False
    try:
        f = os.stat(path).st_mtime_ns
    except OSError:
        return False
    return token is None or f == token[1]


def _remove(x: str, ident, log=print, job=None, mv=None):
    """Remove the file at x if it is still the one with this ident (a file another render put there stays)."""
    try:
        if ident is not None and _ident(x) != ident:
            return
        os.remove(x)
    except FileNotFoundError:
        pass
    except OSError as e:
        log(f"[{getattr(job, 'name', '')}] {(mv or {}).get('stem', '')}: a figure file of another result could not "
            f"be removed ({e!r})")


def _stale_figure(job: Job, mv: dict, log=print):
    """A micrograph's figure files not stamped with its current result removed (called by its catalog write after the
    new Stats file). One that cannot be removed is said."""
    token = _fig_token(job, mv)
    for x in _fig_files(job, mv):
        i = _ident(x)
        if i is None or (token not in (None, UNREADABLE) and i[1] == token[1]):
            continue                                 # (none, or the current result's: a render stamped it)
        _remove(x, i, log, job, mv)


def render_current(job: Job, mv: dict, token, draw, log=print) -> bool:
    """draw(path) draws a micrograph's figure of result `token` (_fig_token when its inputs were taken) - into a folder
    of its own beside the figure. If the micrograph is still that result, its files are stamped (mtime = the Stats
    file's) and only then put in place (os.replace), and the figure's other files not stamped as current (a variant
    or plot data of an earlier result it did not draw again) go; else, or if it fails, nothing it drew is put in place.
    A render never touches another render's files. True: the figure (the default theme's PNG) was put in place."""
    import shutil
    import uuid
    final = job.figure(mv)
    top = os.path.dirname(final)
    _sweep_renders(top)
    d = os.path.join(top, f".render_{uuid.uuid4().hex[:16]}")
    os.makedirs(d)
    try:
        draw(os.path.join(d, os.path.basename(final)))
        now = _fig_token(job, mv)
        if now != token or now is UNREADABLE:
            return False
        names = sorted(os.listdir(d))
        if token is not None:
            for n in names:
                os.utime(os.path.join(d, n), ns=(token[1], token[1]))
        placed = {}
        for n in names:
            pathmap.replace(os.path.join(d, n), os.path.join(top, n))
            placed[n] = _ident(os.path.join(top, n))
        if _fig_token(job, mv) != token:             # (made again while they moved in: they go again)
            for n, i in placed.items():
                _remove(os.path.join(top, n), i, log, job, mv)
            return False
        if token is not None:
            for x in _fig_files(job, mv):
                if os.path.basename(x) not in names and (i := _ident(x)) is not None and i[1] != token[1]:
                    _remove(x, i, log, job, mv)
        return os.path.basename(final) in names
    finally:
        shutil.rmtree(d, ignore_errors=True)


RENDER_LEFT_S = 3600         # a render folder older than this is one a render could not remove (or was killed in)


def _sweep_renders(top: str):
    """Render folders left behind (a removal that failed, a process killed while it drew) removed."""
    import shutil
    try:
        names = [n for n in os.listdir(top) if n.startswith(".render_")]
    except OSError:
        return
    for n in names:
        p = os.path.join(top, n)
        try:
            if time.time() - os.stat(p).st_mtime > RENDER_LEFT_S:
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass


def _render_live(job: Job, mv: dict, token, args, kw, log=print):
    """A figure drawn while the run goes on (live sessions, figures all): never the run's failure, said if it fails."""
    try:
        from .plots_preprocess import movie_figure
        render_current(job, mv, token, lambda p: movie_figure(p, *args[1:], **kw), log)
    except Exception as e:                           # noqa: BLE001 - said in _fig_error
        _fig_error(job, mv, "figure not drawn", e, log)


def kept_figure(job: Job, movie_id: int, token):
    """(mic for movie_figure, CTF fit, even / odd FRC) kept in this process of a micrograph's result `token` (its
    _fig_token), or None."""
    with _lock:
        e = _fig_kept.get(_jk(job), {}).get("kept", {}).get(int(movie_id))
        return None if e is None or token in (None, UNREADABLE) or e[4] != token else e[:3]


def drop_kept_figures(job: Job):
    """What was kept for the job's figures dropped (a run of it that goes on draws them from the movies)."""
    with _lock:
        _fig_kept.pop(_jk(job), None)


def _cpu(mic):
    """The micrograph fields a figure needs, off the GPU (figures are drawn on another thread)."""
    import copy
    m = copy.copy(mic)
    m.sum, m.sum_dw = mic.sum.cpu(), mic.sum_dw.cpu()
    m.halves = ()
    return m


def gain_for(path: str, fr: np.ndarray, orientation: str | None = None, log=print, model: int = 1,
             refind: bool = False, flip=None, owner=None):
    """(gain at the frames' shape, its orientation name) for frames fr (n, ny, nx) as motion correction reads them
    (flip_y applied): the named orientation (preprocess.oriented_gain; "unmatched": no gain), or, with none, the one
    orient_gain finds on these frames with rule `model` (the job's preprocess.gain_orient_model; once per process,
    gain file, rule and frame shape). refind: a named orientation that does not fit these frames (another frame
    shape) is found again instead of an error (the job's own run reusing its recorded orientation). "": a reader of
    the movies whose job recorded none (Denoise): found on these frames as with None, recorded nowhere (it raised a
    KeyError before). flip: the job's flip_y (frames read the other way find another orientation); owner: the job
    whose movies it is found on (another job's movies may match another orientation, or none); the cache is by the
    gain file itself (its absolute path and mtime: a file written again is read again)."""
    orientation = orientation or None
    try:
        fa = os.path.abspath(pathmap.located(path))  # (the file read_gain opens: a recorded path mapped here)
        stamp = os.stat(fa).st_mtime_ns
    except (OSError, TypeError, ValueError):
        fa, stamp = path, None
    key = (fa, stamp, orientation, int(model), tuple(fr.shape[-2:]), flip, bool(refind), owner)
    with _lock:                                      # (several GPU workers: one finds it, the others reuse it)
        return _gain_for(key, path, fr, orientation, log, model, refind)


def _gain_for(key, path, fr, orientation, log, model=1, refind=False):
    if orientation == pp.GAIN_UNMATCHED:             # (orient_gain found no orientation on the job's first movie)
        return None, orientation
    if key not in _gain_cache:
        if len(_gain_cache) > 8:
            _gain_cache.clear()
        g = None
        if orientation is not None:
            g = pp.oriented_gain(pp.read_gain(path), orientation, fr.shape[-2:])
            if g is None and not refind:
                raise ValueError(f"gain reference {path} ({orientation}) does not fit the frames {fr.shape[-2:]}")
        if g is None:
            g, name = pp.orient_gain(pp.read_gain(path), fr, log=log, return_name=True, model=model)
        else:
            name = orientation
        _gain_cache[key] = (pp.keep_gain(g), name)   # (read-only: frame_defects keeps it on the device, once)
    return _gain_cache[key]


def movie_gain(project: Project, job: Job, mv: dict, fr: np.ndarray, orientation: str | None = None,
               log=print, refind: bool = False) -> tuple[np.ndarray | None, str | None, dict]:
    """(gain at the frames' shape, its orientation name, gain info for the micrograph's stats) of one movie of a
    MotionCtf job: none, its gain file (gain_for), or its estimated gain (gainest.movie_gain: the movie's group and
    segment; orientation "estimated"). A CTF refit's movies (Polish, Denoise): the gain, its rule and its estimate of
    the job that corrected their motion as it is now (ctfrefit.motion_source), not the refit's copies."""
    if job.params.get("refit_from"):
        from .ctfrefit import motion_source
        job = motion_source(project, job)
    g = job.params.get("gain") or ""
    if not g or ge.gain_off(g):                       # ("none": the gain turned off - no file read, no orientation)
        return None, None, {}
    if g == ge.ESTIMATE:
        gain, f, info = ge.movie_gain(project, job, mv, fr, log)
        return gain, "estimated", dict(info, gain_file=f)
    gain, name = gain_for(g, fr, orientation, log, model=pp.gain_orient_model(job.params), refind=refind,
                          flip=bool(job.params.get("flip_y")), owner=_jk(job))
    return gain, name, {}


def _flush_check(project: Project, job: Job):
    """The fixed-pattern check's open windows of this process recorded (the end of a run or of a cluster part)."""
    if ge.gain_off(job.params.get("gain")):          # (the gain turned off: no check ran)
        return
    try:
        kind = "" if pp.gain_unmatched(job.params.get("gain_orientation")) else job.params.get("gain") or ""
        ge.check_flush(job, None, kind, _fixed_pattern_writer(project, job, kind, job.params.get("gain_orientation")))
    except Exception as e:                            # noqa: BLE001 - a check never fails the job
        print(f"[{job.name}] fixed-pattern check: {e!r}")


def fixed_pattern_path(job: Job) -> str:
    return job.out(ge.REPORT)


def _fixed_pattern_writer(project: Project, job: Job, gain_kind: str, orientation: str | None):
    """The check's record (data/jNNN_fixed_pattern.json): per frame shape its finished windows and the latest
    evaluation (gainest.check_add / check_flush call it under their lock; the file is read-modified-written)."""
    def write(key, res, final):
        with ge._lock(job):
            _write_fp(key, res, final)

    def _write_fp(key, res, final):
        f = fixed_pattern_path(job)
        try:
            with open(f, encoding="utf-8") as fh:
                rec = json.load(fh)
        except (OSError, ValueError):
            rec = {}
        sk = ge._shape_key(key[1])
        g = rec.setdefault("groups", {}).setdefault(sk, dict(windows=[]))
        res = dict(res, gain=gain_kind, orientation=orientation)
        g["current"] = res
        if final:
            g["windows"].append(res)
        rec.update(version=1, updated=time.time())
        tmp = f"{f}.tmp{os.getpid()}_{threading.get_ident()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, default=float)
        pathmap.replace(tmp, f)
    return write


def window_verdict(e: dict, expected_pct: float | None = None) -> dict:
    """One fixed-pattern check window `e` (of the job's check record) with its verdict and message by today's thresholds
    (gainest.verdict), in place. A gain that matched these movies in no orientation (orientation "unmatched": the window
    is stored with gain "", nothing was applied) is said as such, not as "no gain reference was given". Used by
    fixed_pattern_summary and the gain card (gaincheck_api.card), so both say the same."""
    e["verdict"], e["message"] = ge.verdict(e.get("raw"), e.get("corrected"), e.get("gain") or "", expected_pct)
    if e["message"] and pp.gain_unmatched(e.get("orientation")):
        part = pp.partial_gain(e.get("orientation"))
        lines = " and ".join(k for k, on in (("column", part and part[1]), ("row", part and part[2])) if on)
        e["message"] = ("the gain reference matched these movies in no orientation and was not applied"
                        + ("" if part is None else " (its defect pixels were replaced"
                           + (f" and its {lines} profile applied)" if lines else ")"))
                        + "; " + e["message"].replace("no gain reference was given, but the", "the"))
    return e


def fixed_pattern_summary(job: Job) -> tuple[dict | None, str]:
    """(summary key fixed_pattern, the warning of its worst evaluation or "") from the job's check record: per frame
    shape the verdict, raw / corrected pattern rms (%), the halves' correlation, movies; the job's verdict is the worst
    of every window's (a live session's later windows count too)."""
    f = job.find(ge.REPORT)
    if not f:
        return None, ""
    try:
        with open(f, encoding="utf-8") as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        return None, ""
    rank = dict(adds=4, uncorrected=3, residual=2, noisy_gain=1.5, estimated=1, corrected=0, unknown=-1)
    out, worst, warn = [], None, ""
    exp = ge.expected_residual(job) if job.params.get("gain") == ge.ESTIMATE else None
    for sk, g in (rec.get("groups") or {}).items():
        evals = [dict(w) for w in g.get("windows") or []]       # finished windows, then the one still filling
        cur = g.get("current")
        if cur is not None and not any(abs(float(w.get("t", 0)) - float(cur.get("t", 0))) < 1e-6 for w in evals):
            evals.append(dict(cur))
        if not evals:
            continue
        for e in evals:                               # (the verdict from the stored numbers: today's thresholds)
            window_verdict(e, exp)
        flagged = [e for e in evals if e.get("message")]
        top = max(evals, key=lambda e: (bool(e.get("message")), rank.get(e.get("verdict"), -1)))
        raw, cor = top.get("raw") or {}, top.get("corrected") or {}
        out.append(dict(shape=sk, verdict=top.get("verdict"), movies=sum(int(e.get("movies") or 0) for e in evals),
                        raw_pct=raw.get("rms_pct"), corrected_pct=cor.get("rms_pct") if cor else None,
                        r=(cor or raw).get("r"), windows=len(evals), flagged_windows=len(flagged),
                        **{k: cor.get(k) for k in ("match", "own_pct", "left_pct") if cor and cor.get(k) is not None}))
        if top.get("message") and (worst is None or rank.get(top["verdict"], 0) > rank.get(worst, 0)):
            worst = top["verdict"]
            warn = top["message"] + (f" ({len(flagged)} of {len(evals)} windows of {ge.CHECK_WINDOW} movies)"
                                     if len(evals) > 1 else "") + (f" [frames {sk} px]" if len(rec["groups"]) > 1 else "")
    if not out:
        return None, ""
    best = max(out, key=lambda d: rank.get(d["verdict"], -1))
    return dict(best, verdict=worst or best["verdict"], shapes=out if len(out) > 1 else None), warn


def gain_line(summ: dict, params: dict) -> dict | None:
    """One line for the Live Motion stage card: {text, warn} from a MotionCtf summary's fixed_pattern / gain_estimated."""
    fp, est = summ.get("fixed_pattern") or {}, summ.get("gain_estimated") or {}
    if ge.gain_off(params.get("gain")):
        return dict(text="gain: off (quick run: none applied, the fixed pattern not checked)", warn=False)
    if params.get("gain") == ge.ESTIMATE:
        if not est:
            return dict(text=f"gain: estimated from the movies once {ge.LIVE_MIN_MOVIES} have arrived", warn=False)
        ch = sum(len(g.get("changes") or []) for g in est.get("groups") or [])
        text = (f"gain: estimated from {est.get('movies_used')} movies (expected residual "
                f"{est.get('residual_pct') or 0:.1f} %)" + (f", {ch} re-gain(s) found" if ch else ""))
        return dict(text=text, warn=bool(ch) or bool(fp.get("flagged_windows")))
    if not fp:
        return None
    v = fp.get("verdict")
    if v == "uncorrected":
        return dict(text=f"⚠ fixed pattern {fp.get('raw_pct')} %: movies probably not gain-corrected", warn=True)
    if v == "noisy_gain" and fp.get("flagged_windows"):
        return dict(text=f"⚠ the gain describes the movies' pattern but adds its own ({fp.get('corrected_pct')} % with it)",
                    warn=True)
    if v in ("residual", "adds"):
        return dict(text=f"⚠ the gain leaves a {fp.get('corrected_pct')} % fixed pattern ({'adds pattern' if v == 'adds' else 'stale or wrong gain?'})",
                    warn=True)
    if v == "corrected":
        return dict(text="gain: no fixed pattern left", warn=False)
    if v == "noisy_gain":
        return dict(text="gain: matches the movies' pattern (the rest is the gain's own, small next to the counting noise)", warn=False)
    return None


GAIN_REPORT = "gain_defects.json"     # a MotionCtf job's gain defects (data/jNNN_gain_defects.json) + gain_defects.png
_gain_reported: set = set()           # (job folder, gain file, orientation) reported in this process


def gain_report(project: Project, job: Job, path: str, gain: np.ndarray, name: str, log=print) -> dict | None:
    """Once per MotionCtf job and gain (file, orientation): the gain's defects (preprocess.gain_defects - what motion
    correction replaces in every frame besides the movie's own hot / dead pixels) counted, written to the job's
    data/jNNN_gain_defects.json and drawn (gain_defects.png); the job's summary reads them (gain_defects_summary). A
    gain whose correction was not applied but whose defects were (preprocess.GAIN_DEFECTS_ONLY): the gain file's own
    defects in that orientation - the pixels replaced. A report never fails the job."""
    key = (_jk(job), path, name)
    with _lock:
        if key in _gain_reported:
            return None
        _gain_reported.add(key)
    try:
        f = job.find(GAIN_REPORT)
        if f:
            with open(f, encoding="utf-8") as fh:
                old = json.load(fh)
            if old.get("gain") == path and old.get("orientation") == name:
                return old
        if pp.partial_gain(name):                    # (defects only: the file's gain, not the ones / zeros applied)
            gain = pp.oriented_gain(pp.read_gain(path), pp.partial_gain(name)[0], np.shape(gain))
        from . import progress as _prog
        with _prog.working(log, "counting the gain's defects", "[gain]"):
            mask, info = pp.gain_defects(gain, dev=gpu.default(), details=True, model=pp.gain_defect_model(job.params))
        mask = mask.cpu().numpy()
        rec = dict({k: v for k, v in info.items() if k != "ratio_sample"}, gain=path, orientation=name)
        out = job.out(GAIN_REPORT)
        tmp = f"{out}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(rec, fh)
        pathmap.replace(tmp, out)
        log(f"[gain] defects: {rec['defects']:,} pixels ({100 * rec['share']:.3g} %; zero {rec['zero']:,}, not finite "
            f"{rec['not_finite']:,}, absurd {rec.get('absurd', 0):,}, high {rec['high']:,}, low {rec['low']:,}; robust sd "
            f"{rec['sd']:.3g})"
            + (f", whole rows {len(rec['bad_rows'])} / columns {len(rec['bad_columns'])}"
               if rec["bad_rows"] or rec["bad_columns"] else "")
            + (f"; defect lines (>= {pp.LINE_RUN * pp.LINE_SEG} px off their neighbours by >= x{pp.LINE_FACTOR:g}, "
               f"whole line replaced): rows {rec['line_rows']}, columns {rec['line_columns']}"
               if rec.get("line_rows") or rec.get("line_columns") else ""))
        try:
            from .plots_preprocess import gain_defects_figure
            gain_defects_figure(job.out("gain_defects.png"), np.asarray(gain), mask, info,
                                f"{job.name} · {os.path.basename(path)} ({name})")
        except Exception as e:                       # noqa: BLE001 - a figure never fails the job
            log(f"[gain] defect figure skipped ({e!r})")
        return rec
    except Exception as e:                           # noqa: BLE001
        log(f"[gain] defect report skipped ({e!r})")
        return None


def gain_defects_summary(job: Job) -> tuple[dict | None, str]:
    """(summary numbers of the job's gain defects or None, a warning when more than GAIN_WARN_SHARE of the pixels are
    defects or whole rows / columns are)."""
    f = job.find(GAIN_REPORT)
    if not f:
        return None, ""
    try:
        with open(f, encoding="utf-8") as fh:
            r = json.load(fh)
    except (OSError, ValueError):
        return None, ""
    d = {k: r.get(k) for k in ("defects", "share", "zero", "not_finite", "absurd", "high", "low", "orientation")}
    d["lines"] = len(r.get("bad_rows") or []) + len(r.get("bad_columns") or [])
    warn = ""
    many = float(r.get("share") or 0) > pp.GAIN_WARN_SHARE
    if many or d["lines"]:
        warn = (f"the gain reference has {int(r.get('defects') or 0):,} defect pixels ({100 * float(r['share']):.2g} %"
                + (f", {d['lines']} whole rows / columns" if d["lines"] else "") + "): motion correction replaces them "
                "in every frame by the mean, so check the gain (figure gain_defects.png)"
                + (" - a gain from another detector or session, or a damaged file, looks like this" if many else
                   " - a defect line the gain does not correct shows as a line in every micrograph"))
    return d, warn


def no_ctf_fit() -> pp.CTFFit:
    """The "fit" of a MotionCtf job with ctf "none": nothing fitted - defocus 0 in the tables (every particle job then
    uses CTF = 1: optics_of), no fit resolution (NULL in the catalog: Curate never judges it), no score."""
    return pp.CTFFit(0.0, 0.0, 0.0, None, None, {})


PHASE_EDGE_DEG = 0.5        # ctf_fit_failed: a fitted phase shift within this of its window's end is "at the bound"
BOUND_RATIO = 1.03          # ctf_fit_failed: a defocus within this factor of a search bound is "at the bound"
MIN_RINGS = 2.0             # ctf_warning: fewer Thon rings than this in the fit band (preprocess.ctf_rings) leave the
                            # defocus unconstrained - a warning, not a failure (data may be taken close to
                            # focus on purpose). TMV (EMPIAR-13339): the 14 fits at 1,290 - 1,410 A (< 2 rings at 30 -
                            # 4.2 A) with a CtfRefine value were all wrong (2,660 - 6,900 A); Curate's min_ctf_rings
                            # rejects them
PHASE_MIN_WINDOWS = 3       # ctf_warning: a fitted phase plate's shift with fewer decoy-tested ring windows than this
                            # (_fit_resolution's lead; NULL_WINDOWS + 1: the shift is one more free parameter, and near
                            # focus defocus and phase trade along a ridge) is not resolved by the data - a warning. Near-
                            # focus sweep (tests/test_phase_plate_ctf.py SWEEP_FULL: Cs 2.7 mm, tile 512 on 2048^2,
                            # 300 - 3,000 A x 0 - 170 deg x 3 noise / ice levels x 2 seeds, 252 fits): the 11 wrong fits
                            # the other checks passed had 1 - 2 windows, the 34 right ones 3 - 8 (chosen there: zero
                            # margin). Held out (126 fits, other grid and seeds): it decided 2 fits,
                            # both wrong with 1 window; no right fit flagged - consistent, too few cases to validate


def ctf_fit_failed(fit: pp.CTFFit, res_lo: float, df_range, coarse: tuple | None = None) -> str:
    """Why a micrograph's CTF fit cannot be trusted, "" if it can: no Thon ring agrees with it (its fit resolution
    is the band's low end, where estimate_ctf reports a fit without rings), its defocus sits at a bound of the search
    range (the true one is outside it, or there is nothing to fit) or two halves of the micrograph do not reproduce it
    (preprocess.ctf_null, fit.null). Too few Thon rings in the band is a warning only (ctf_warning).
    coarse = (pixel size A, optics, the band's high-resolution end A): also when no defocus of the search range puts
    a CTF zero inside the band (preprocess.ctf_unmeasurable: micrographs binned too far - the fit is then a number
    set by noise, whatever its fit resolution); not asked of a fit with a phase shift (the shift moves the zeros)."""
    if fit is None or fit.score is None:
        return ""
    if coarse is not None and getattr(fit, "phase_shift", None) is None:
        why = pp.ctf_unmeasurable(coarse[0], coarse[1], (res_lo, coarse[2]), df_range)
        if why:
            return why
    if fit.fit_res_a is not None and fit.fit_res_a >= 0.99 * float(res_lo):
        return f"no Thon rings agree with the fit (fit resolution {fit.fit_res_a:.0f} A = the fit band's low end)"
    lo, hi = (float(x) for x in df_range)
    d = 0.5 * (fit.defocus_u + fit.defocus_v)
    # within 3 % (a ratio: estimate_ctf scans defocus on a log grid, steps of ~1 % for the default range) of a bound.
    # A margin of 2 % of the range (980 A of 1000 - 50000 A) flagged right fits at 1,500 / 1,900 A on simulated
    # micrographs as untrusted (and left them unflipped with ctf flip)
    if d <= lo * BOUND_RATIO or d >= hi / BOUND_RATIO:
        return f"defocus {d:.0f} A at a bound of the search range ({lo:.0f}-{hi:.0f} A)"
    # a phase plate's shift at the end of a window narrower than a half period (pp.PHASE_WINDOW: steps clamped there)
    # wanted to go further: the true one is outside it. (A full window folds its end to its start: no end there.) The
    # start is a bound only when moved from 0 (0: no shift, a physical value)
    win, ph = getattr(fit, "phase_range", None), getattr(fit, "phase_shift", None)
    # A fixed phase or a window covered by the two edge margins is a constraint.
    if win is not None and ph is not None and win[1] - win[0] > 2 * PHASE_EDGE_DEG and (
            (win[1] - win[0] < 180.0 - 1e-6 and ph >= win[1] - PHASE_EDGE_DEG)
            or (win[0] > 0 and ph <= win[0] + PHASE_EDGE_DEG)):
        return f"phase shift {ph:.1f} deg at a bound of the search range ({win[0]:g}-{win[1]:g} deg)"
    # no decoy-tested ring window holds (_fit_resolution's lead 0; its fit resolution is then the first window's centre,
    # ~20 A, not the band's low end, so the test above cannot see it). With the envelope kept positive a search range
    # without the true defocus fits a multiple of it in range (2 x: its CTF^2 is zero at every zero of the true one),
    # where the free envelope's fit had run into the bound. Wrong more often than right (deposited defoci: EMPIAR-10526
    # 21 of 25, 27 other entries 9 of 12), but not always (near focus, < 2 rings; 3 of 12 at 15 - 22,000 A), so
    # Curate keeps these (code "no_window", not in FAILED_DROPPED): a warning, as "halves"
    prof = getattr(fit, "profile", None)
    if isinstance(prof, dict) and prof.get("lead") == 0:
        return (f"no Thon ring window of the fit ({d:.0f} A) holds against decoy defoci: the defocus may be wrong "
                "(a multiple of the true one when the search range leaves the true one out)")
    nl = getattr(fit, "null", None)
    if nl is not None and not nl.get("passed", True):
        da, db = nl["defocus"]
        return (f"not reproduced by two halves of the micrograph (defocus {da:.0f} vs {db:.0f} A; neither half's CTF "
                "agrees with the other half's rings): no better than a fit to noise")
    return ""


# ctf_fit_failed's reasons as codes (Stats ctf_failed_code): "rings" no Thon ring agrees, "bound" the defocus at a bound
# of the search, "halves" not reproduced by two halves of the micrograph, "no_window" no decoy-tested ring window holds
# (wrong in 30 of 37 such fits on 28 EMPIAR entries, right in 7). Curate drop_failed_ctf leaves out the first
# two (FAILED_DROPPED) - what its earlier 3,000 A defocus and 8 A CTF-fit limits left out; a halves-only failure with a
# good fit resolution and an in-range defocus was always kept, and no map measured says leaving it out helps (nor a
# no_window one: checks warn, they do not drop)
FAILED_DROPPED = ("rings", "bound", "coarse")     # ("coarse": no CTF zero inside the band for any defocus searched)


def ctf_failed_code(why: str) -> str:
    """The code of a ctf_fit_failed reason ("" for none)."""
    w = str(why or "")
    if not w:
        return ""
    if w.startswith(("the pixel is too coarse to measure defocus", "the CTF fit band is empty", "the fit band's")):
        return "coarse"                              # (preprocess.ctf_unmeasurable's reasons)
    if w.startswith("no Thon rings"):
        return "rings"
    if "at a bound of the search" in w:
        return "bound"
    if w.startswith("not reproduced"):
        return "halves"
    if w.startswith("no Thon ring window"):
        return "no_window"
    return "other"


def ctf_warning(fit: pp.CTFFit) -> str:
    """An ambiguous signed solution replaced with a plain fit, or a kept fit with too few rings.
    Fewer than MIN_RINGS Thon rings in the fit band
    (preprocess.ctf_rings) - a broad hump the smooth background can stand in for, so the defocus is not constrained
    (on TMV all 14 such fits CtfRefine measured were wrong). Shown on the panel and in the job's warnings; Curate's min_ctf_rings rejects.
    A fitted phase plate's shift supported by fewer than PHASE_MIN_WINDOWS ring windows: defocus and phase not resolved
    (phase_unresolved)."""
    return ctf_warning_kind(fit)[1]


def ctf_warning_kind(fit) -> tuple[str, str]:
    """ctf_warning's (code, text): "ambiguous_sign", "rings", "phase_unresolved" or ("", "")."""
    test = getattr(fit, "phase_test", None) or {}
    if test.get("reason") == "ambiguous_sign":
        return "ambiguous_sign", (f"phase shift {test['phase_deg']:.2f} deg near 0 or 180 deg has ambiguous CTF "
                                  "sign. Refitted with zero shift. Check the plate history before using this micrograph.")
    rings = getattr(fit, "rings", None)
    if fit is None or fit.score is None or getattr(fit, "failed", "") or rings is None:
        return "", ""
    lead = int((getattr(fit, "profile", None) or {}).get("lead", 0))
    if rings < MIN_RINGS and not (getattr(fit, "phase_shift", None) is not None and lead >= pp.NULL_SKIP_WINDOWS):
        # (a phase plate's fit near focus whose rings to the fit resolution hold against decoys is not warned: the
        # band's count alone does not constrain it; its decoy-tested windows from res_lo to Nyquist do)
        return "rings", (f"fewer than {MIN_RINGS:g} Thon rings in the fit band ({rings:.1f} at "
                         f"{0.5 * (fit.defocus_u + fit.defocus_v):.0f} A): defocus not constrained (a finer ctf_res_hi_a "
                         "holds more)")
    if phase_unresolved(fit):
        d = 0.5 * (fit.defocus_u + fit.defocus_v)
        return "phase_unresolved", (
            f"phase shift {fit.phase_shift:.1f} deg and defocus {d:.0f} A rest on {lead} ring window"
            f"{'' if lead == 1 else 's'} that hold against decoys (fewer than {PHASE_MIN_WINDOWS}): near focus the two "
            "trade against each other, so this pair is not established by the data")
    return "", ""


def phase_unresolved(fit) -> bool:
    """A fitted (not imported) phase plate's shift on a kept fit with fewer than PHASE_MIN_WINDOWS decoy-tested ring
    windows (ctf_warning). Fits without a phase are never affected."""
    return (getattr(fit, "phase_shift", None) is not None and not getattr(fit, "phase_given", False)
            and fit.score is not None and not getattr(fit, "failed", "")
            and int((getattr(fit, "profile", None) or {}).get("lead", 0)) < PHASE_MIN_WINDOWS)


# phase_probe: a failed fit of a job without phase_plate is fitted again with a phase shift (0 - 180 deg, the first
# fit's background degree only); when that fit's decoy-tested ring windows hold (>= pp.NULL_SKIP_WINDOWS: on noise at
# most 1) at a shift inside PROBE_PHASE_DEG (away from 0 / 180, where the plain CTF would do), the micrograph counts
# for the summary's hint "phase plate?" (phase_plate_hint). It changes no fit: a phase plate is the user's setting.
# The off path (phase_plate off) against the code before phase_plate: a fit that holds is identical, value for value,
# Stats and catalog meta included (no phase code reached); a failed one keeps its fit and failure but its Stats / meta
# gain ctf_phase_probe, and the probe's refit adds its time (~2x that micrograph's fit). Imported micrographs carry
# their given shift for the pickers and record each finite measurement, including zero
# (no ctf_windows: _ctf_stats writes those for a fitted shift alone).
PROBE_PHASE_DEG = (20.0, 160.0)
PROBE_SHARE = 0.25          # phase_plate_hint: at least this share of the job's micrographs probed so ...
PROBE_MIN = 5               # ... and at least this many


def phase_probe(mic, apix: float, optics, fit: pp.CTFFit, df_range, ice, band: dict) -> dict | None:
    """A failed plain fit fitted again with a phase shift: {phase_deg, defocus, fit_res_a, windows, windows_plain,
    phase_plate} (phase_plate: its ring windows hold, NULL_SKIP_WINDOWS, at a shift inside PROBE_PHASE_DEG), None when
    the refit failed to run (never fails the micrograph)."""
    try:
        f = pp.estimate_ctf(mic, apix, optics, df_range=df_range, ice=ice, phase=(0.0, 180.0),
                            search_deg=fit.search_deg or pp.CTF_SEARCH_DEGS[0], **band)
    except Exception:                                # noqa: BLE001 - a hint, never a failure
        return None
    lead = int((f.profile or {}).get("lead", 0))
    yes = bool(lead >= pp.NULL_SKIP_WINDOWS and PROBE_PHASE_DEG[0] <= f.phase_shift <= PROBE_PHASE_DEG[1]
               and not ctf_fit_failed(f, band["res_lo"], df_range))
    return dict(phase_deg=round(float(f.phase_shift), 2), defocus=round(0.5 * (f.defocus_u + f.defocus_v), 1),
                fit_res_a=None if f.fit_res_a is None else round(float(f.fit_res_a), 2), windows=lead,
                windows_plain=int((fit.profile or {}).get("lead", 0)), phase_plate=yes)


# phase_fit_finer: a phase plate's fit (phase_shift fit, or a plate stated by acquisition metadata) with few
# decoy-tested ring windows (lead < NULL_SKIP_WINDOWS) - near focus, where few rings lie inside the default band and
# defocus and phase trade against each other - is fitted again with the band extended to FINER_BAND_A (or 2.2 pixels):
# the rings between 4.2 and 3 A pin the pair. The finer fit is kept when its own windows hold FINER_MARGIN more. A plain
# fit is never refitted. EMPIAR-10269 stack_0002 (deposited 3,653 A / 82 deg): band 4.2 A 1,646 A / 157 deg, 2 windows;
# band 3.5 A 3,681 A / 83 deg, 7 windows; stack_1333 (4,743 A / 94 deg): 1,392 A / 15 deg, 1 window -> 3.0 A
# 4,661 A / 92 deg, 7.
FINER_BAND_A = 3.0
FINER_MARGIN = 1            # EMPIAR-10269 phase fits (all 235, vs the deposited CTF): near focus (< 0.5 um, 38) 13 agree
                            # with the default band, 21 with margin 2, 24 with 1, 23 with the finer band always; all
                            # micrographs 139 / 149 / 151 / 134 of 192


def phase_fit_finer(mic, apix: float, optics, fit: pp.CTFFit, df_range, ice, band: dict, window) -> pp.CTFFit:
    """fit, or the same phase fit with the band extended to FINER_BAND_A when that holds FINER_MARGIN more windows
    and is not itself untrusted (ctf_fit_failed without the halves: a failed finer fit - at a defocus bound, without
    a window - never replaces a fit, failed or not: Curate rejects some failures and not others); its band end in
    fit.band_hi (the halves' test uses it). The default-band fit is kept in default_band_fit (_fit_ctf takes it back
    when the finer fit fails the halves' test)."""
    lead = int((fit.profile or {}).get("lead", 0))
    hi = max(FINER_BAND_A, 2.2 * apix)
    if fit.phase_shift is None or lead >= pp.NULL_SKIP_WINDOWS or hi >= float(band["res_hi"]) - 0.05:
        return fit
    try:
        g = pp.estimate_ctf(mic, apix, optics, df_range=df_range, ice=ice, phase=window, phase_shift="fit",
                            res_lo=band["res_lo"], res_hi=hi)    # (every background degree: the fit's degree alone was
        #   3x faster but lost EMPIAR-10269 fits - explicit fit 160 -> 156 of 205 agreeing, 5 more failed)
    except Exception:                                # noqa: BLE001 - a refinement of the fit, never a failure
        return fit
    if g.phase_shift is None or g.phase_test is not None or int((g.profile or {}).get("lead", 0)) < lead + FINER_MARGIN:
        return fit
    if ctf_fit_failed(g, band["res_lo"], df_range):
        return fit
    g.band_hi = hi
    g.default_band_fit = fit
    return g


def phase_plate_hint(metas) -> str:
    """The MotionCtf summary's hint for a job without phase_plate whose failed fits a phase shift would fit
    (phase_probe in the micrographs' Stats): "" when there is nothing to say."""
    metas = [m for m in metas if isinstance(m, dict)]
    yes = [m["ctf_phase_probe"] for m in metas if (m.get("ctf_phase_probe") or {}).get("phase_plate")]
    if len(yes) < PROBE_MIN or len(yes) < PROBE_SHARE * len(metas):
        return ""
    ph = np.array([p["phase_deg"] for p in yes], float)
    return (f"{len(yes)} of {len(metas)} micrographs' CTF fits failed but fit with a phase shift "
            f"({np.percentile(ph, 5):.0f} - {np.percentile(ph, 95):.0f} deg): data taken with a phase plate? A CTF refit "
            "with phase_plate fit or a new MotionCtf job with phase_shift fit fits each micrograph's shift")


def _distrust(fit: pp.CTFFit, why: str, flip: bool) -> pp.CTFFit:
    """A fit judged untrusted (ctf_fit_failed): flagged; with ctf "flip" its micrograph is not phase-flipped (defocus
    0: picking and every particle job use CTF = 1 for it, engine.ctf_2d) - flipping by a wrong defocus inverts the
    phases of whole bands of every particle on it. The fitted values are kept in failed_fit."""
    fit.failed = why
    if flip:
        fit.failed_fit = dict(defocus_u=round(float(fit.defocus_u), 1), defocus_v=round(float(fit.defocus_v), 1),
                              angle=round(float(fit.angle), 2), fit_res_a=fit.fit_res_a)
        fit.defocus_u = fit.defocus_v = fit.angle = 0.0
    return fit


_given_cache: dict = {}   # (absolute file, mtime) -> {movie id: the CTF an import gave} (given_ctf); by job id and
                          # relative name, a second project in the process got the first's CTF for its job of that id


def given_ctf(project: Project, job: Job, movie_id: int) -> dict | None:
    """The CTF an ImportMicrographs job read from cryoSPARC / RELION for one micrograph (its MotionCtf job's params
    given_ctf: a json of {movie id: defocus_u, defocus_v, angle, phase_shift_deg, fit_res_a, score, source_name,
    source_uid}), None for every other MotionCtf job."""
    f = job.params.get("given_ctf")
    if not f:
        return None
    path = os.path.abspath(project.abs(f))
    key = (path, os.path.getmtime(path))
    with _lock:
        if key not in _given_cache:
            if len(_given_cache) > 8:
                _given_cache.clear()
            with open(path, encoding="utf-8") as fh:
                _given_cache[key] = json.load(fh)
        return _given_cache[key].get(str(int(movie_id)))


def _given_fit(project: Project, job: Job, mv: dict, mic, ice_map=None) -> pp.CTFFit:
    """A micrograph's CTF as an import gave it (given_ctf), with the water-ring index measured here (Curate's
    max_ice_ring; the fit itself is the other program's: not judged by ctf_fit_failed). ice_map: junk masking."""
    g = given_ctf(project, job, mv["id"])
    if g is None:
        raise ValueError(f"{job.name}: no CTF given for {mv['stem']}")
    try:
        keep, _ = pp.tile_keep(ice_map, mic.sum.shape)
        ice = pp.ice_ring(pp.power_spectrum(mic.sum, mic.apix, keep=keep), mic.apix)
    except Exception:                                # noqa: BLE001 - an index, never a failure
        ice = None
    res, sc = g.get("fit_res_a"), g.get("score")
    fit = pp.CTFFit(float(g["defocus_u"]), float(g["defocus_v"]), float(g["angle"]),
                    None if res is None or not math.isfinite(float(res)) else float(res),
                    float(sc or 0.0), {}, ice_ring=ice)
    # (score None = "no CTF" everywhere else: a given fit keeps a number, but a file without scores gives none -
    # stored as 0, Curate's min_ctf_score would reject every imported micrograph)
    fit.score_unknown = sc is None or not math.isfinite(float(sc))
    ph = g.get("phase_shift_deg")
    fit.phase_shift = float(ph) if ph is not None and math.isfinite(float(ph)) else 0.0   # (pickers phase-flip with it)
    fit.phase_given = True        # (not a fitted shift: _ctf_stats writes no phase_shift_deg / ctf_windows from it)
    return fit


def flips_tiff(job: Job, mv: dict) -> bool:
    """A TIFF image read with its rows mirrored (y -> ny - 1 - y) by a job with param flip_tiff: ImportMicrographs with
    a RELION CTF file. RELION (as IMOD, EMAN2, SerialEM and MotionCor2) and the CTFFIND it runs read a TIFF
    file y-flipped, so the defocus angle in its micrographs_ctf.star and every coordinate it reads for that file refer
    to the mirrored rows (measured on a cluster: the same rows as .mrc and .tif gave angles -51.8 / +51.0 deg, and RELION's
    particles from the .tif matched the mirrored rows at cc 1.000)."""
    return bool(job.params.get("flip_tiff")) and str(mv["path"]).lower().endswith((".tif", ".tiff"))


def _in_place(job: Job, mv: dict, single: bool) -> bool:
    """A micrograph an import reads where it is (ImportMicrographs, the default): an MRC single image, not binned or
    flipped - its catalog row names the file itself (no copy in data/NNN/Micrographs). TIFF images are written as MRC
    (every reader of micrographs reads MRC)."""
    p = job.params
    return bool(p.get("in_place")) and single and str(mv["path"]).lower().endswith((".mrc", ".mrcs")) \
        and float(p.get("bin") or 1) == 1 and not p.get("flip_y")


def _fit_ctf(project: Project, job: Job, s: "MotionSettings", mv: dict, mic, ctf: bool = True, log=print):
    """The CTF part of a MotionCtf job on one micrograph (mic: a preprocess.Micrograph; its sum is fitted, its region
    map is made from sum_dw): region map (junk_mask), CTF fit or none / given, the halves' null test, the untrusted-fit
    check, exposure, local defocus plane. Sets mic.regions and mic.exposure; returns the fit (None when ctf is False).
    Motion correction (_motion) and a CTF refit of an earlier job's micrographs (process_movie_refit, ctfrefit.py)
    share it."""
    optics = Optics(s.kv, s.cs_mm, s.amp_contrast)
    band = dict(res_lo=s.ctf_res_lo_a, res_hi=s.ctf_res_hi_a)
    jm = junk_mode(job.params) if ctf else "off"    # the region map (junk_mask): made once here, kept for Pick / Extract
    ice = None
    if jm != "off":
        try:
            mic.regions = rg.region_map(mic.sum_dw, mic.apix, dark=not s.stain)
            ice = mic.regions.clear() if jm == "on" else None
        except Exception as e:                       # noqa: BLE001 - a region map never fails a job (Pick makes its own)
            log(f"[{job.name}] {mv['stem']}: region map skipped ({e!r})")
    if ctf and ctf_mode(job.params) == "none":       # no CTF: nothing fitted (no_ctf_fit: defocus 0, no fit resolution)
        fit = no_ctf_fit()
    elif ctf and job.params.get("given_ctf"):        # imported micrographs with cryoSPARC's / RELION's CTF
        fit = _given_fit(project, job, mv, mic, ice)
    elif ctf:
        df_range = (s.defocus_min_a, s.defocus_max_a)
        mode = phase_mode(job.params)
        metadata = False
        stated = None
        source = "fit" if mode == "fit" else None
        if mode == "auto":
            from .optics import phase_plate_metadata, stated_plate_phase
            metadata, source = phase_plate_metadata(mv["path"])
            mode = "fit" if metadata else "off"
            stated = stated_plate_phase(mv["path"]) if metadata else None
        elif mode == "fit" and mv.get("path"):        # (a plate the user states: the table's branch is kept as well)
            from .optics import stated_plate_phase
            stated = stated_plate_phase(mv["path"])
        # Replaying a saved phase_plate job preserves its explicitly chosen sign window.
        legacy = legacy_phase(job.params)
        fit = pp.estimate_ctf(mic.sum, mic.apix, optics, df_range=df_range, ice=ice,
                              phase=phase_range(job.params) if mode == "fit" else None,
                              phase_shift=None if legacy else mode, **band)
        if mode == "fit" and not legacy:             # a phase plate's weak fit near focus: the finer band
            fit = phase_fit_finer(mic.sum, mic.apix, optics, fit, df_range, ice, band,
                                  fit.phase_range or phase_range(job.params) or (0.0, 180.0))

        def judged(f):                               # ctf_fit_failed, with the fit against its null: two halves of
            coarse = (mic.apix, optics, f.band_hi or band["res_hi"])
            w = ctf_fit_failed(f, s.ctf_res_lo_a, df_range, coarse)    # the micrograph alone
            if not w:
                f.null = pp.ctf_null(mic.sum, mic.apix, optics, f, df_range=df_range,
                                     ice=ice if f.ice_share is not None else None, phase=f.phase_range,
                                     res_lo=band["res_lo"], res_hi=f.band_hi or band["res_hi"])
                w = ctf_fit_failed(f, s.ctf_res_lo_a, df_range, coarse)
            return w
        why = judged(fit)
        base = getattr(fit, "default_band_fit", None)
        if why and base is not None:                 # the finer fit failed its halves' test: the default-band fit, as
            fit, why = base, judged(base)            # without the finer band (with its own verdict)
        fit.phase_source = "legacy_fit" if legacy else source
        if stated is not None and not legacy and fit.phase_shift is not None:
            # (the table stating the plate gave its phase on the other half-cycle: the same power, the opposite CTF)
            from .optics import stated_branch
            fit.phase_shift = stated_branch(fit.phase_shift, stated)
        if metadata and fit.phase_test is None:
            fit.phase_test = dict(applied=True, reason="metadata")
        if why and mode == "off" and not s.stain:    # would a phase plate's CTF fit it? (phase_probe: a hint only)
            fit.phase_probe = phase_probe(mic.sum, mic.apix, optics, fit, df_range, ice, band)
            if (fit.phase_probe or {}).get("phase_plate"):
                log(f"[{job.name}] {mv['stem']}: possible phase-plate data. Check acquisition metadata "
                    "and set phase_shift fit if a plate was used.")
        if why:
            fit = _distrust(fit, why, ctf_mode(job.params) == "flip")
    else:
        fit = None
    e = micrograph_exposure(job.params, s.apix, mic, ice)   # counts per A^2 (ice thickness from the electrons lost)
    mic.exposure = None if e is None else round(e, 4)
    pz = None
    if fit is not None and fit.score is not None and not fit.failed and s.patch_ctf != "off":
        try:
            pz = pp.patch_defocus(mic.sum, mic.apix, optics, fit, grid=s.patch_ctf_grid,
                                  ice=ice if fit.ice_share is not None else None, **band)
        except Exception as e:                       # a local-defocus measurement never fails a job
            log(f"[{job.name}] {mv['stem']}: patch CTF skipped ({e!r})")
    if fit is not None and fit.score is not None and not fit.failed and getattr(s, "sample_tilt", False):
        try:
            from . import ctfthick
            fit.thickness = ctfthick.summary(ctfthick.measure(mic.sum, mic.apix, optics, fit, plane_from=pz))
        except Exception as e:                       # a thickness measurement never fails a job
            log(f"[{job.name}] {mv['stem']}: sample tilt skipped ({e!r})")
    if pz is not None:
        apply = pz.get("plausible", True) and (s.patch_ctf == "apply" or (s.patch_ctf == "auto" and pz["significant"]
                                                                        and pz["tilt_deg"] >= 5.0))
        fit.patch = dict(plane=[round(v, 6) for v in pz["plane"]], plane_se=[round(v, 6) for v in pz["plane_se"]],
                         tilt_deg=round(pz["tilt_deg"], 3), significant=pz["significant"], applied=bool(apply),
                         measured=bool(pz.get("plausible", True)),     # False: implausible plane / too few regions
                         residual_a=round(pz.get("residual_a", float("nan")), 1),
                         centre_a=[0.5 * mic.sum.shape[1] * mic.apix, 0.5 * mic.sum.shape[0] * mic.apix],
                         regions_a=np.round(pz["centres_a"], 1).tolist(), offsets_a=np.round(pz["offsets_a"], 1).tolist(),
                         grid=s.patch_ctf_grid)
        if not fit.patch["measured"] and str(job.params.get("steep_planes", "off")) == "tilted" \
                and pp._steep(pp.plane_stats(fit.patch)):
            fit.patch.update(measured=True, steep=True)  # (a steep candidate: its tilt is shown - panel, Curate,
    return fit                                           # filtersel -; its particles get it on a tilted collection)


def _same_length(project: Project, job: Job, path, n: int, own_run: bool) -> None:
    """Every movie as long as the job's first (params movie_frames, written by the job's own run only): a shorter one
    is a truncated file (an interrupted download read as 1 or 43 of 49 frames), and dose_total / its frames would be
    wrong. Not for EER, compressed or not: its fractions follow each movie's own count of hardware frames."""
    if pp.is_eer(path):
        return
    nf = job.params.get("movie_frames")
    if not nf:
        if own_run:
            with _lock:
                project.update_params(job, movie_frames=n)
    elif n < nf:
        raise ValueError(f"{n} frames, the job's movies have {nf}: a truncated file? (copy it again, then "
                         "Continue with new movies)")


def _motion(project: Project, job: Job, mv: dict, frames=None, log=print, keep_frames: bool = False, ctf: bool = True,
            gain_orientation: str | None = None, check: bool = False):
    """Gain, motion correction (and CTF) of one movie with a MotionCtf job's settings. gain_orientation None: the job's
    own run (or its figure) - the orientation found on the movies, recorded in the job's params; a name: another job
    reading the movies with the job's settings (Polish), which never writes the MotionCtf job's params. check: the
    movie goes into the job's fixed-pattern check (its own run only - process_movie_motion; a figure redrawn for a
    movie already counted would put its noise in both halves)."""
    s = MotionSettings(**{k: v for k, v in job.params.items() if k in MotionSettings.__dataclass_fields__})
    t = {}
    t0 = time.time()
    fr = pp.read_movie(mv["path"], **pp.eer_args(job.params)) if frames is None else frames
    if fr.ndim == 2:                                 # a micrograph: one frame, no motion to correct
        fr = fr[None]
    _same_length(project, job, mv["path"], len(fr), gain_orientation is None)
    n_all = len(fr)
    a, b = pp.frame_window(job.params, n_all)        # first_frame / last_frame (the movie as read: all frames)
    fr = fr[a:b]
    if s.flip_y or flips_tiff(job, mv):
        fr = np.ascontiguousarray(fr[:, ::-1])
    t["read"] = time.time() - t0
    own = gain_orientation is None                   # the job's own run: its recorded orientation (resumed, another
    orient = job.params.get("gain_orientation") if own else gain_orientation      # process) is reused, "unmatched" too
    gain, name, ginfo = movie_gain(project, job, mv, fr, orient, log, refind=own)
    if name is not None and gain_orientation is None and job.params.get("gain_orientation") != name:
        with _lock:
            project.update_params(job, gain_orientation=name)              # always recorded (also when found earlier in
                                                                           # this process for another job; "unmatched":
                                                                           # no gain applied - every reader keeps that)
    if gain is not None and gain_orientation is None:
        gain_report(project, job, ginfo.get("gain_file") or s.gain, gain, name, log)
    t0 = time.time()
    dpf = s.dose_total / n_all                       # dose_total is all the movie's frames; the dropped first
    real_bin = getattr(s, "mode", "default") in ("laptop", "screen")
    patches = 0 if getattr(s, "mode", "default") == "screen" else s.patches
    on_sum = None
    if check and not keep_frames and len(fr) > 1 and not ge.gain_off(s.gain):   # the job's own run: the fixed-pattern
                                                     # check (not with the gain turned off: a quick run)
        unmatched = pp.gain_unmatched(name)          # (a gain file no orientation matched: none applied - its defect
        kind = "" if unmatched else s.gain           # pixels may be: the check then sees no gain, as before)
        cpm = s.dose_total * s.apix ** 2 * len(fr) / n_all if s.dose_total > 0 else None
        writer = _fixed_pattern_writer(project, job, kind, name)

        def on_sum(tot, hot, g):
            try:
                ge.check_add(job, tot, hot, None if unmatched else g, mv["id"], tuple(fr.shape[-2:]), s.bin, kind,
                             cpm, writer, independent=not ginfo.get("gain_sampled"))
            except Exception as e:                   # noqa: BLE001 - a check never fails the job
                log(f"[gain] fixed-pattern check skipped ({e!r})")
    mic = pp.motion_correct(fr, gain, s.apix, dpf, bin=s.bin, patches=patches,     # frames' dose is pre-exposure
                            keep_frames=keep_frames, kv=s.kv, pre_dose=a * dpf,
                            bfactor_final=s.align_bfactor_final, real_bin=real_bin,
                            dose_model=int(job.params.get("dose_model") or 1),   # (none: made before model 2)
                            on_sum=on_sum, gain_model=pp.gain_defect_model(job.params))
    mic.gain_info = ginfo
    tier = memory_tier(getattr(mic, "memory", None))
    if tier not in (None, "device"):                 # a movie that did not fit beside its work: slower, said so
        log(f"[{mv['stem']}] motion correction in less GPU memory ({tier}; planned for "
            f"{mic.memory['free'] / 1e9:.1f} GB)")
    fit = _fit_ctf(project, job, s, mv, mic, ctf, log)
    gpu.synchronize()
    t["motion_ctf"] = time.time() - t0
    return s, fr, mic, fit, t


def _ctf_stats(fit: pp.CTFFit, mic) -> dict:
    """A micrograph's CTF values for its Stats json and catalog meta (MotionCtf and a CTF refit, process_movie_refit):
    score, local defocus plane, ice ring, exposure, the region map's area shares, Thon rings, the halves' null test,
    the warning and the untrusted-fit flags."""
    st = dict(ctf_score=None if fit.score is None or getattr(fit, "score_unknown", False) else float(fit.score),
              # (unrounded: Curate reads an imported exactly-0 score as missing - a rounded 0.00004 is not 0)
              ctf_patch=fit.patch, ctf_tilt_deg=fit.patch["tilt_deg"] if fit.patch and fit.patch["measured"] else None,
              ice_ring=None if fit.ice_ring is None else round(fit.ice_ring, 3), exposure_e_a2=mic.exposure)
    rm = mic.regions
    if rm is not None:                               # the region map: area shares (ice_share: the micrograph's ice)
        area = rm.area()
        st.update(ice_share=area["ice"], regions=area)
        if fit.ice_share is not None:                # junk masking: share of the spectrum tiles the fit used
            st["ctf_ice_share"] = round(fit.ice_share, 3)
    if getattr(fit, "search_deg", None) is not None:  # which estimator made the fit (CTF fits are not versioned per
        st["ctf_search"] = pp.CTF_SEARCH_VERSION        # job: a resumed / Live job fits later micrographs with the
        st["ctf_search_deg"] = fit.search_deg         # current one)
    th = getattr(fit, "thickness", None)
    if th:                                           # sample tilt, thickness upper bound (sample_tilt)
        st["ctf_sample"] = th
        st["ctf_thickness_max_nm"] = th["thickness_max_nm"]
    if getattr(fit, "rings", None) is not None:      # Thon rings in the fit band; the halves' null test (ctf_null)
        st["ctf_rings"] = round(fit.rings, 2)
    if getattr(fit, "null", None) is not None:
        st["ctf_null"] = fit.null
    if getattr(fit, "phase_shift", None) is not None and not getattr(fit, "phase_given", False):
        # a phase plate's fitted shift (phase_plate fit; an import's given shift is written with its source): every
        st["phase_shift_deg"] = float(fit.phase_shift)    # particle extracted from it gets it (_phase_columns)
        st["ctf_windows"] = int((fit.profile or {}).get("lead", 0))     # its decoy-tested ring windows (ctf_warning)
        if getattr(fit, "band_hi", None):                  # fitted with the finer band (phase_fit_finer)
            st["ctf_band_hi_a"] = round(float(fit.band_hi), 3)
    if getattr(fit, "phase_source", None):
        st["phase_shift_source"] = fit.phase_source
    if getattr(fit, "phase_test", None):
        st["ctf_phase_test"] = fit.phase_test
    if getattr(fit, "phase_probe", None):            # a failed plain fit refitted with a phase shift (phase_probe)
        st["ctf_phase_probe"] = fit.phase_probe
    kind, warn = ctf_warning_kind(fit)
    if warn:                                         # too few Thon rings: kept, marked (Curate min_ctf_rings)
        st["ctf_warning"] = warn
    if kind == "phase_unresolved":                   # a plate's shift and defocus not resolved: kept, marked
        st["ctf_phase_unresolved"] = True
    if fit.failed:                                   # an untrusted CTF fit (ctf_fit_failed): flagged on the page
        st["ctf_failed"] = fit.failed
        st["ctf_failed_code"] = ctf_failed_code(fit.failed)
        if fit.failed_fit:
            st["ctf_failed_fit"] = fit.failed_fit    # flip: not phase-flipped (defocus 0), the fit kept here
    return st


def memory_tier(plan: dict | None) -> str | None:
    """motion_correct's memory plan in a word: "device" (as always), "device, patch groups", "host, strip" ...; None
    without a plan (single images, kept frames, real-space binning)."""
    if not plan:
        return None
    if plan["stack"] == "device" and plan["group"] is None and plan["patch_store"] is None \
            and plan["elems"] == pp.TILE_BATCH_ELEMS:
        return "device"
    parts = [plan["stack"]]
    if plan["stream"]:
        parts.append(plan["stream"])
    if plan["group"] is not None:
        parts.append(f"patches in groups of {plan['group']}")
    if plan["patch_store"]:
        parts.append("patch spectra in host memory")
    if plan["stack"] == "device" and plan["elems"] != pp.TILE_BATCH_ELEMS:
        parts.append("smaller tile batches")
    return ", ".join(parts)


def _phase_text(fit) -> str:
    """A micrograph log line's "phase shift 64.2 deg, " of a phase plate's fit (phase_plate fit), else ""."""
    ph = getattr(fit, "phase_shift", None)
    return "" if ph is None else f"phase shift {float(ph):.1f} deg, "


def _fit_res_text(fit) -> str:
    """A micrograph log line's "CTF fit 3.5 A"; a CTF given without a fit resolution (a micrographs star with no
    rlnCtfMaxResolution, exposures without a fit column: _given_fit) has none - formatting None raised a TypeError
    after the micrograph was written, the movie was "skipped" and ImportMicrographs failed after five of them."""
    r = fit.fit_res_a
    return "CTF fit resolution not given" if r is None or not math.isfinite(float(r)) else f"CTF fit {float(r):.1f} A"


def _new_result_figure(job: Job, mv: dict, movie_id: int, row, entry, token, live_args, figures, log=print):
    """A micrograph's new result (Stats token `token`) is in the catalog (called by its write): what is kept for its
    figure is this result's, figure files of other results go, and a figure to draw now is drawn (_render_live). Never
    the write's failure: an error is said (_fig_error)."""
    try:
        _fig_commit(job, movie_id, row, entry, token)
    except Exception as e:                           # noqa: BLE001 - said in _fig_error
        _fig_error(job, mv, "figure inputs not kept", e, log)
    try:
        _stale_figure(job, mv, log)
        if live_args is not None:
            a, kw = live_args
            if figures is not None:
                figures.submit(_render_live, job, mv, token, a, kw, log)
            else:
                _render_live(job, mv, token, a, kw, log)
    except Exception as e:                           # noqa: BLE001 - said in _fig_error
        _fig_error(job, mv, "figure not drawn", e, log)


def _live_args(job: Job, mv: dict, mic, fit, frc: bool, log=print):
    """(args, kwargs) of movie_figure for a figure drawn while the run goes on, or None when they cannot be made (said,
    _fig_error; a device fault is the micrograph's failure) - never a reason not to write the micrograph."""
    oom = False
    try:
        kw = dict(title=mv["stem"])
        if frc:
            kw["frc_eo"] = pp.frc(*mic.halves, mic.apix, n_shell=120) if mic.halves else None
        return (job.figure(mv), _cpu(mic), fit), kw
    except Exception as e:                           # noqa: BLE001 - said in _fig_error
        if gpu.device_fault(e):
            raise
        oom = _fig_error(job, mv, "figure not drawn", e, log)[0]
    if oom:
        gpu.release_after_oom()
    return None


def process_movie_motion(project: Project, job: Job, movie_id: int, frames: np.ndarray | None = None, log=print,
                         figures: ThreadPoolExecutor | None = None, io: ThreadPoolExecutor | None = None):
    """Gain, motion correction, dose weighting and CTF of one movie into a MotionCtf job (a CTF refit of an earlier
    job's micrographs, params refit_from: process_movie_refit)."""
    if project.done(job, movie_id):
        return None
    mv = project.movie(movie_id)
    if job.params.get("refit_from"):
        return process_movie_refit(project, job, mv, frames, log, figures, io)
    s, fr, mic, fit, t = _motion(project, job, mv, frames, log, check=True)
    sh = mic.shifts
    single = len(fr) == 1                            # a micrograph (single image): no motion measured
    stats = dict(frames=len(fr), motion_path_a=None if single else
                 round(float(np.linalg.norm(np.diff(sh, axis=0), axis=1).sum()), 2),
                 local_rms_a=round(mic.local["rms_a"], 3) if mic.local else None, **_ctf_stats(fit, mic),
                 seconds={k: round(v, 2) for k, v in t.items()}, **(getattr(mic, "gain_info", None) or {}))
    if memory_tier(getattr(mic, "memory", None)):
        stats["motion_memory"] = memory_tier(mic.memory)
    rm = mic.regions
    g = given_ctf(project, job, movie_id)
    if g is not None:                                # imported micrographs: where the CTF came from, its phase shift
        stats.update(ctf_source=job.params.get("ctf_source"), source_name=g.get("source_name"),
                     **({"source_uid": g["source_uid"]} if g.get("source_uid") is not None else {}))
        ph = g.get("phase_shift_deg")
        if ph is not None:
            stats["phase_shift_deg"] = ph
            stats["phase_shift_source"] = {"relion": "relion_star", "cryosparc": "cryosparc_cs"}.get(
                stats["ctf_source"], "import")
    _mem.clear()
    _mem[movie_id] = (mic.sum_dw, mic.apix, fit)
    _mem_regions.clear()
    if rm is not None:
        _mem_regions[(job.id, movie_id)] = rm
    data, shape = mic.sum_dw.cpu().numpy(), tuple(mic.sum_dw.shape)
    halves = None                                    # even / odd sums for a Denoise job (keep_halves)
    if mic.halves and not single and _keep_halves(job, keep_halves_of(job.params)):
        try:
            halves = _halves_binned(mic)
        except Exception as e:                       # noqa: BLE001 - never fails the micrograph
            log(f"[{job.name}] {mv['stem']}: even / odd sums not kept ({e!r})")
    in_place = _in_place(job, mv, single)
    m_apix = mic.apix
    if in_place:                                     # the file itself (ImportMicrographs): its own size and pixel size
        mpath, shape, m_apix, data = mv["path"], tuple(int(v) for v in fr.shape[-2:]), float(s.apix), None
        if tuple(mic.sum_dw.shape) != shape:         # (an odd size: cropped to even for the FFTs) - the jobs after
            _mem.clear()                             # this one in the run read the file itself, as later ones do
    else:
        mpath = job.per_movie("Micrographs", mv, ".mrc")
    live_fig = _live_figure(job, s.figures)          # its figure drawn now (after the write) or kept for the run's end
    row, entry = _fig_inputs(job, mv, mic, fit, stats, data, log) \
        if str(s.figures) != "none" and fit.score is not None and not live_fig else (None, None)
    live_args = _live_args(job, mv, mic, fit, True, log) if live_fig else None

    def write():                                     # files first, then the catalog entry that says they exist
        if rm is not None:
            save_regions(job.per_movie("Regions", mv, ".npz"), rm.compact(full=True, dark=not s.stain))
        if halves is not None:
            project.write_mrc(halves_path(job, mv), halves[0], halves[1], "float16")
        if data is not None:
            used = project.write_mrc(mpath, data, mic.apix, s.dtype)
            if used != s.dtype:                      # values beyond float16 (raw-count micrographs)
                stats["stored_dtype"] = used
            if micstore.job_format(job) == "int8":   # the internal int8 + zstd copy beside the MRC (never the only file)
                try:
                    if micstore.write(mpath, data, mic.apix) is None:
                        log(f"[{job.name}] {mv['stem']}: no compact copy (the micrograph has non-finite values)")
                except Exception as e:               # noqa: BLE001 - a cache: never fails the micrograph
                    log(f"[{job.name}] {mv['stem']}: compact copy not written ({e!r})")
        fitted = fit.score is not None               # ctf none: no defocus shown (the catalog keeps 0 for particles)
        st = dict(stats, movie=mv["path"], micrograph=project.rel(mpath), apix=m_apix, shape=shape,
                  defocus_u=fit.defocus_u if fitted else None, defocus_v=fit.defocus_v if fitted else None,
                  angle=fit.angle if fitted else None, fit_res_a=fit.fit_res_a, ctf=ctf_mode(job.params),
                  shifts=sh.tolist(), local=None if not mic.local else
                  dict(centres=mic.local["centres"].tolist(), rms_a=mic.local["rms_a"],
                       # per patch and frame (A): measured shifts and the fitted model - the dashboard draws them
                       measured=np.round(np.asarray(mic.local["measured"], np.float32), 2).tolist(),
                       model=np.round(np.asarray(mic.local["model"], np.float32), 2).tolist()))
        stats_path = job.per_movie("Stats", mv, ".json")
        tmp = f"{stats_path}.tmp{os.getpid()}_{threading.get_ident()}"   # (the panel: a folder's mtime says a file
        with open(tmp, "w", encoding="utf-8") as fh:                                       # changed, micview._Stats; not named *.json)
            json.dump(st, fh)
        token = _stats_token(tmp)                    # (this result's: a rename keeps inode and mtime)
        pathmap.replace(tmp, stats_path)
        project.add_micrograph(job, movie_id, mpath, m_apix, shape, fit, meta=stats)
        _ctf_committed(job, movie_id)
        curate.forget_pending(job, movie_id)      # (after the commit: a reader takes the pending rows first)
        _new_result_figure(job, mv, movie_id, row, entry, token, live_args, figures, log)
    _note_ctf(job, movie_id, fit)
    curate.note_pending(job, movie_id, mv["stem"], fit, stats)   # a Curate job / the panel's limits judge it now,
    _mem_write.clear()                                              # not after the I/O thread has written it
    fut = _io(io, write)
    if fut is not None:
        _mem_write[(job.id, movie_id)] = fut
    log(f"[{job.name}] {mv['stem']}: "
        + ("single image (no motion), " if single else f"drift {stats['motion_path_a']:.0f} A, ")
        + ("no CTF; " if fit.score is None else f"defocus {(fit.defocus_u + fit.defocus_v) / 2:.0f} A, "
                                                f"{_phase_text(fit)}{_fit_res_text(fit)}; ")
        + (f"CTF FIT FAILED: {fit.failed}{' - not phase-flipped' if fit.failed_fit else ''}; " if fit.failed else "")
        + (f"CTF warning: {stats['ctf_warning']}; " if stats.get("ctf_warning") else "")
        + ", ".join(f"{k} {v:.1f} s" for k, v in t.items()))
    return stats


def _refit_mic(project: Project, job: Job, mv: dict, frames=None):
    """(settings, Micrograph, source catalog row, source Stats json, seconds reading) of a refit job's micrograph: the
    source job's file as stored (the dose-weighted sum; float16 goes to the GPU as it is), cropped to even sizes as
    motion correction makes them (an imported odd-sized one), with the source's frame shifts for the figure."""
    from . import ctfrefit as cr
    from .maputil import read_micrograph
    t0 = time.time()
    src = cr.source_of(project, job)
    row = project.micrograph(src, int(mv["id"]))
    if frames is None:
        try:
            img = read_micrograph(project.abs(row["path"]))
        except FileNotFoundError:                    # freed to save space (micfree.py): say so, and how to get it back
            from .micfree import Freed, missing_message
            why = missing_message(project, row["path"], mv.get("stem", ""))
            if why is None:
                raise
            raise Freed(why) from None
    else:
        img = np.asarray(frames)
        if img.ndim == 3:
            if len(img) != 1:
                raise ValueError(f"{row['path']}: {len(img)} images, a micrograph has one")
            img = img[0]
    dev = gpu.default()
    m = (torch.from_numpy(np.array(img)).to(dev).float() if img.dtype == np.float16
         else torch.as_tensor(np.asarray(img, dtype=np.float32), device=dev))
    ny, nx = m.shape
    m = m[:ny // 2 * 2, :nx // 2 * 2]
    sst = cr.source_stats(src, mv)
    sh = np.asarray(sst.get("shifts") or [[0.0, 0.0]], np.float32).reshape(-1, 2)
    mic = pp.Micrograph(sum=m, sum_dw=m, apix=float(row["apix"]), shifts=sh)
    s = MotionSettings(**{k: v for k, v in job.params.items() if k in MotionSettings.__dataclass_fields__})
    return s, mic, row, sst, time.time() - t0


def process_movie_refit(project: Project, job: Job, mv: dict, frames: np.ndarray | None = None, log=print,
                        figures: ThreadPoolExecutor | None = None, io: ThreadPoolExecutor | None = None):
    """The CTF of one micrograph of a refit job (MotionCtf with params refit_from, ctfrefit.py): the source job's
    micrograph read where it is, fitted by _fit_ctf (MotionCtf's own CTF code) with this job's settings; its Stats json
    = the source's motion values with the CTF values replaced; the catalog row names the source's file and movie."""
    from . import ctfrefit as cr
    movie_id = int(mv["id"])
    s, mic, row, sst, t_read = _refit_mic(project, job, mv, frames)
    t = dict(read=t_read)
    t0 = time.time()
    fit = _fit_ctf(project, job, s, mv, mic, True, log)
    gpu.synchronize()
    t["ctf"] = time.time() - t0
    new = dict(_ctf_stats(fit, mic), seconds={k: round(v, 2) for k, v in t.items()},
               refit_from=cr.source_of(project, job).name)
    stats, st = cr.merged_stats(json.loads(row.get("meta") or "{}") or {}, sst, new)
    shape = (int(row["ny"]), int(row["nx"]))
    mpath, m_apix = project.abs(row["path"]), float(row["apix"])
    rm = mic.regions
    _mem.clear()
    if tuple(mic.sum_dw.shape) == shape:             # (an odd-sized imported file: later jobs read the file itself)
        _mem[movie_id] = (mic.sum_dw, mic.apix, fit)
    _mem_regions.clear()
    if rm is not None:
        _mem_regions[(job.id, movie_id)] = rm
    fitted = fit.score is not None                   # ctf none: no defocus shown (the catalog keeps 0 for particles)

    def write():                                     # files first, then the catalog entry that says they exist
        if rm is not None:
            save_regions(job.per_movie("Regions", mv, ".npz"), rm.compact(full=True, dark=not s.stain))
        out = dict(st, micrograph=project.rel(mpath), apix=m_apix, shape=list(shape),
                   defocus_u=fit.defocus_u if fitted else None, defocus_v=fit.defocus_v if fitted else None,
                   angle=fit.angle if fitted else None, fit_res_a=fit.fit_res_a, ctf=ctf_mode(job.params))
        stats_path = job.per_movie("Stats", mv, ".json")
        tmp = f"{stats_path}.tmp{os.getpid()}_{threading.get_ident()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(out, fh)
        token = _stats_token(tmp)
        pathmap.replace(tmp, stats_path)
        project.add_micrograph(job, movie_id, mpath, m_apix, shape, fit, meta=stats)
        _ctf_committed(job, movie_id)
        curate.forget_pending(job, movie_id)      # (after the commit: a reader takes the pending rows first)
        _new_result_figure(job, mv, movie_id, None, None, token, live_args, figures, log)     # (a refit keeps no inputs)
    _note_ctf(job, movie_id, fit)
    curate.note_pending(job, movie_id, mv["stem"], fit, stats)
    _mem_write.clear()
    live_args = _live_args(job, mv, mic, fit, False, log) if _live_figure(job, s.figures) else None
    fut = _io(io, write)
    if fut is not None:
        _mem_write[(job.id, movie_id)] = fut
    du, dv = row.get("defocus_u"), row.get("defocus_v")
    old = (f" (was {0.5 * (float(du) + float(dv)):.0f})" if du is not None and dv is not None
           and float(du) + float(dv) > 0 else "")
    log(f"[{job.name}] {mv['stem']}: "
        + ("no CTF; " if fit.score is None else f"defocus {(fit.defocus_u + fit.defocus_v) / 2:.0f} A{old}, "
                                                f"{_phase_text(fit)}{_fit_res_text(fit)}; ")
        + (f"CTF FIT FAILED: {fit.failed}{' - not phase-flipped' if fit.failed_fit else ''}; " if fit.failed else "")
        + (f"CTF warning: {stats['ctf_warning']}; " if stats.get("ctf_warning") else "")
        + ", ".join(f"{k} {v:.2f} s" for k, v in t.items()))
    return stats


def _inside(img, apix: float, xy_a: np.ndarray) -> np.ndarray:
    """Candidates centred in the micrograph's real area (its padded border excluded). Not half a diameter in: on
    EMPIAR-10017 that drops ~1 % of the curated particles, whose boxes reach into the padding."""
    return inside_bounds(pk.valid_bounds(img), apix, xy_a)       # (apix: a picking.WorkApix when binned)


def learned_rethreshold_refusal(job: Job) -> str:
    """Why a Pick made by re-thresholding a learned picker (params learned: pipeline.rethreshold of a DeepPick /
    FilamentNet job) picks no new micrographs: it holds the network's candidates, and Pick would pick blobs there."""
    return (f"{job.name} re-thresholds the candidates of a learned picker (job {job.params.get('rethreshold_of')}): it "
            f"picks no new micrographs (ordinary Pick would pick blobs and mix their scores with the network's). Pick "
            f"the new micrographs with that DeepPick / FilamentNet job (Continue) or a new one reusing its network")


def process_movie_pick(project: Project, job: Job, movie_id: int, log=print,
                       figures: ThreadPoolExecutor | None = None, io: ThreadPoolExecutor | None = None):
    """Candidates and kept picks of one micrograph into a Pick job. io: the picks table and its catalog row written on
    that thread (several GPU workers: one writer per job's rows)."""
    if project.done(job, movie_id):
        return None
    job = project.job(job)                           # (its blob shape may have been chosen since)
    if job.params.get("learned"):
        raise ValueError(learned_rethreshold_refusal(job))
    s = pick_settings_of(job.params)                 # (a job made before a setting: its current default)
    mic_job = project.job(job.params["micrographs"])
    img, apix, ctf = _load_mic(project, mic_job, movie_id)
    pimg = img                                       # the image the candidates come from (pick_on denoised: the
    if pickon.wanted(job.params):                    # Denoise job's copy on the raw grid; regions, the padded border
        pimg = pickon.image(project, pickon.resolved(project, job), movie_id, img, mic_job)   # and membranes: img)
    live = _live_figure(job, s.figures)
    fil = s.filament_width_a > 0
    mmode = membrane_mode(s)
    rm = fil_rm = None
    if s.region_filter and not fil:                  # ~2-5 ms: the region map, then the candidates in pickable ice
        rm = (rg.region_map(img, apix, dark=s.dark, keep_input=True) if live    # (the figure needs its input image)
              else regions_for(project, mic_job, movie_id, img, apix, s.dark))     # MotionCtf's map when it kept one
    elif s.region_filter:                            # filaments: traces cut on contamination (cut_at_junk), no
        fil_rm = regions_for(project, mic_job, movie_id, img, apix, s.dark)    # P(ice) column (a filament crosses film)
    mm = None
    mrev = 0
    if mmode != "off":                               # membranes2d: traced, kept in data/NNN/Membranes/<stem>.npz
        from . import membranepick as mpk            # (this micrograph's values: the job's, or its own set on the page)
        for k, v in mpk.values(job.params, project.movie(movie_id)["stem"]).items():
            setattr(s, k, v)
        mrev = mpk.rev(job.params)
        mm = _membranes(project, job, s, mic_job, movie_id, img, apix, ctf, rm)
    extra, confirmed = {}, None
    if mmode == "along":
        c = _along_candidates(s, mm, img, apix, ctf, optics_of(project, mic_job))
        extra = c.saved
    else:
        c = pick_candidates(project, s, pimg, apix, ctf, optics_of(project, mic_job), keep_maps=live,
                            seed=noise_seed(project.movie(movie_id)["stem"]), artefacts=pimg is img, regions=fil_rm)
        if pimg is not img and len(c.score):         # pick_on denoised: the contamination features of the raw
            c.local_std, c.local_mean = raw_features(s, img, apix, ctf, optics_of(project, mic_job), c.xy_a)
        confirmed = learned_confirm(s, c, img, apix, ctf, optics_of(project, mic_job), regions=rm)   # (the raw one)
    if mm is not None:                               # every traced curve (membranepick changes the selection later)
        save_regions(job.per_movie("Membranes", project.movie(movie_id), ".npz"), dict(mm.full.compact(), **extra))
    if s.blob_shape == "auto" and getattr(c, "shape", ""):
        _vote_shape(project, job, c.shape_counts or {c.shape: 1})
    cols = dict(xy_a=c.xy_a, score=c.score, local_std=c.local_std, local_mean=c.local_mean)
    if fil:                                          # psi_prior_deg, filament_id, track_len_a, bend_deg
        cols.update({k: v for k, v in c.columns().items() if k not in cols})
    cols["inside"] = _inside(img, apix, c.xy_a)          # not on a padded border (picked as stripes)
    ok = cols["inside"].copy()
    if getattr(c, "noise_ok", None) is not None:     # automatic blob noise_floor: above the noise copy's floor - a
        cols["noise_ok"] = np.asarray(c.noise_ok, np.float32)   # floor of the automatic threshold only: a threshold
        if s.threshold is None:                      # the user set keeps whatever scores above it
            ok &= c.noise_ok
    if mm is not None:                               # distance / normal / curve; membrane_ok: the mode's rule
        from . import membranes2d as m2
        cols.update(m2.pick_columns(mm, c.xy_a, mmode, s.diameter_a, s.membrane_min_a, s.membrane_max_a))
        if mmode == "along":                         # each point's own normal (membrane -> pick) and side decision
            cols.update(c.membrane)
        ok &= cols["membrane_ok"] > 0
        cols["mrev"] = np.full(len(c.score), mrev, np.float32)    # the membrane values' rev (membranepick)
        cols["auto_of_ok"] = np.full(len(c.score), float(c.default_threshold is None), np.float32)
    if rm is not None:
        if mmode == "along":                         # (from the map as the job keeps it: membranepick makes the same)
            from .regionview import ice_values
            cols["region"] = ice_values(rm.compact(), c.xy_a, 0.5 * s.diameter_a).astype(np.float32)
        else:
            from . import junkpicks as jp              # P(ice), 0 on a crystal, an edge or the carbon film
            t0 = s.threshold if s.threshold is not None else c.default_threshold
            above = c.score >= (pk.auto_threshold(c.score[ok]) if t0 is None and ok.any() else t0 if t0 is not None else 0.0)
            cols["region"] = jp.region_column(rm, img, apix, c.xy_a, c.score, ok & above, s.diameter_a, s.dark,
                                                on_carbon=s.pick_on_carbon)
        ok &= cols["region"] >= s.region_min
        save_regions(job.per_movie("Regions", project.movie(movie_id), ".npz"), rm.compact())
    if confirmed is not None:                        # automatic blob learned_confirm: candidates the learned picker
        kept = np.zeros(len(c.score), bool)          # confirms, kept below the automatic threshold too (with it only:
        kept[pk.select(c, c.default_threshold, s.max_std, s.max_mean, s.upper_threshold)] = True   # select, keep_for)
        kept &= ok                                   # the agreement share: of the picks the automatic threshold keeps
        if s.threshold is not None and getattr(c, "noise_ok", None) is not None:   # (its noise floor too, also when
            kept &= np.asarray(c.noise_ok, bool)                                  # the job starts with a threshold)
        c.learned_ok = pk.learned_ok(confirmed, c.score, kept, s.min_score)   # (the share is fixed here: filters
        #                                  changed on the page later re-flag with this column, the gate not re-judged)
        cols["learned_ok"] = c.learned_ok.astype(np.float32)
    keep = np.zeros(len(c.score), bool)
    rev = int(job.params.get("threshold_rev") or 0)  # (the page's threshold changes: pickthreshold.job_write)
    if fil:     # filaments scoring >= threshold (a segment's score is its filament's; None: filament.KEEP_Z), not
        from . import filament as fl              # edges, off extreme-mean regions; no auto threshold (it assumes
        auto = float(c.default_threshold)         # mostly noise candidates) nor max_std (rejects filaments)
        th = s.threshold if s.threshold is not None else auto
        keep[fl.select(c, th, None, s.max_mean)] = True
    else:
        auto = c.default_threshold if c.default_threshold is not None else pk.auto_threshold(c.score[ok])
        th = s.threshold if s.threshold is not None else auto
        keep[pk.select(c, th, s.max_std, s.max_mean, s.upper_threshold, learned=s.threshold is None)] = True
    keep &= ok
    cols["auto_th"] = np.full(len(c.score), np.nan if auto is None else float(auto), np.float64)   # each micrograph's
    # automatic threshold kept: a threshold set back to automatic is per micrograph again (pickthreshold.reflag)
    if c.template is not None:
        cols["template"] = c.template
    from .pickthreshold import rule_values, rules_mask, rules_of     # (after every column a rule may name: template)
    rules = rules_of(job.params)                     # rules saved on the page (applied at this rev: the writer makes
    if rules and len(c.score):                       # the keep again only when the rev moved): as keep_for applies them
        xy = np.asarray(c.xy_a, np.float64).reshape(-1, 2)
        z = rule_values(project, job, dict({k: v for k, v in cols.items() if k != "xy_a"},
                                           movie=np.full(len(xy), int(movie_id)), x_a=xy[:, 0], y_a=xy[:, 1]),
                        job.params)
        keep &= rules_mask(rules, z)
    _mem_picks.clear()
    _pick_writes.clear()
    _mem_picks[(job.id, movie_id)] = stored_picks(cols, keep)    # (as the table will hold them: project.stored_picks)
    mr = cols.get("mrev")                            # (read before the writer may make the candidates again in cols)
    mr = None if mr is None or not len(mr) else int(np.asarray(mr)[0])
    w = _io(io, _write_picks, project, job, movie_id, cols, keep, th, rev, log)
    if io is not None:                               # (on the writer thread: the threshold may change before it runs)
        _pick_writes[(job.id, movie_id)] = (w, rev, mr)
    else:                                            # (written here: the micrograph as the table holds it now)
        _mem_picks[(job.id, movie_id)] = {k: v for k, v in w.items() if k not in ("_rev", "_mrev")}
    if live:
        from .plots_preprocess import picks_figure, regions_figure
        mv = project.movie(movie_id)
        if fil:
            args = (job.figure(mv), c, mv["stem"])
            figures.submit(fl.filaments_figure, *args) if figures else fl.filaments_figure(*args)
        else:
            args = (job.figure(mv), c, np.flatnonzero(keep), s.diameter_a, th)
            figures.submit(picks_figure, *args, title=mv["stem"]) if figures else picks_figure(*args, title=mv["stem"])
        if rm is not None:
            args = (job.figure(mv)[:-4] + "_regions.png", rm.binned.cpu().numpy(), rm.binned_apix, rm.classes(),
                    rm.area(), c.xy_a[keep], c.xy_a[~ok], s.diameter_a)
            figures.submit(regions_figure, *args, title=mv["stem"]) if figures else regions_figure(*args, title=mv["stem"])
    out = dict(candidates=len(keep), kept=int(keep.sum()), threshold=th)
    if rm is not None:
        out["regions"] = rm.area()
    if getattr(c, "null", None) is not None:         # automatic blob: picks not told from noise (a warning only)
        rec = dict(stem=project.movie(movie_id)["stem"], above=c.null["above"], tops=c.null["tops"], kept=int(keep.sum()))
        with _lock, open(job.out(NOISE_PICKS), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if c.null["above"] == 0 and keep.any():
            log(f"[{job.name}] {rec['stem']}: no candidate above the highest peak of {len(rec['tops'])} phase-randomised "
                f"copies - its {int(keep.sum())} picks are not told from noise (an empty hole or carbon?)")
    return out


def _membranes(project: Project, job: Job, s, mic_job: Job, movie_id: int, img, apix: float, ctf, rm):
    """One micrograph's traced membranes (membranes2d.trace; the region map's film / edge left out), selected at
    membrane_threshold / membrane_min_length_a; .full = every curve (the caller writes it to the Pick job's
    data/NNN/Membranes/<stem>.npz)."""
    from . import membranes2d as m2
    optics = optics_of(project, mic_job)
    if optics.no_ctf or (ctf is not None and (ctf.defocus_u or 0) + (ctf.defocus_v or 0) <= 0):
        ctf = None
    if rm is None:
        rm = regions_for(project, mic_job, movie_id, img, apix, s.dark)
    p = m2.TraceParams(bilayer_a=float(s.membrane_bilayer_a), dark=s.dark)
    # (TemplateMatch's settings have neither: the trace defaults, Pick's own defaults - else an AttributeError on the first
    # micrograph of every TemplateMatch with membrane edge / face / both)
    th, ml = getattr(s, "membrane_threshold", None), getattr(s, "membrane_min_length_a", None)
    p.select = max(float(th if th is not None else 1.0), p.low)
    p.min_length_a = float(ml if ml is not None else p.min_length_a)
    return m2.trace(img, apix, ctf, optics, p, veto=m2.veto_from_regions(rm))


def _along_candidates(s, mm, img, apix: float, ctf, optics) -> pk.Candidates:
    """Pick membrane "along": candidates every membrane_step_a along each traced membrane, membrane_offset_a off it
    along its outward normal (membranes2d.along_points; curves whose side is undecided as membrane_undecided),
    scored by the density there (membranes2d.along_scored on along_score_map: the picking image smoothed over a
    quarter diameter, kept as float16 with the Membranes file so the page's changes score without the image). Every
    candidate is kept by default: the automatic threshold is below the lowest score (2D classification sorts them;
    the page's threshold drops the weakest). .saved: the arrays the Membranes file keeps for that."""
    from . import membranes2d as m2
    step = along_step(s)
    smap, wa = along_score_map(s, img, apix, ctf, optics)
    xy, score, nrm, cur, dec = m2.along_scored(mm, smap, float(wa), wa.x, float(s.membrane_offset_a or 0.0), step,
                                               s.membrane_undecided)
    n = len(score)
    c = pk.Candidates(xy_a=xy.astype(np.float32), score=score, local_std=np.zeros(n, np.float32),
                      local_mean=np.zeros(n, np.float32), default_threshold=float(score.min()) - 1.0 if n else None)
    c.membrane = dict(membrane_normal_deg=nrm.astype(np.float32), membrane_decided=dec.astype(np.float32))
    c.saved = dict(score_map=smap, score_wa=np.array([float(wa), wa.x], np.float32),
                   score_bounds=np.array(pk.valid_bounds(img), np.int32), score_apix=np.float32(apix))
    return c


def along_step(s) -> float:
    """Pick membrane along's distance between candidates (A): membrane_step_a, else min_dist_frac x the diameter."""
    return float(s.membrane_step_a) if s.membrane_step_a and s.membrane_step_a > 0 else s.min_dist_frac * s.diameter_a


def along_score_map(s, img, apix: float, ctf, optics):
    """(float16 (H, W) scoring image, its picking.WorkApix): the picking image (binned, phase-flipped, band-passed,
    protein white) smoothed by a Gaussian of a quarter diameter, unit sd."""
    if optics is not None and optics.no_ctf:
        ctf = None
    if ctf is not None and (ctf.defocus_u or 0) + (ctf.defocus_v or 0) <= 0:
        ctf = None
    im, wa = pk.prepare(img, apix, s.diameter_a, ctf, optics, s.dark)
    H, W = im.shape
    ky = torch.fft.fftfreq(H, d=float(wa), device=im.device)[:, None]
    kx = torch.fft.rfftfreq(W, d=float(wa), device=im.device)[None, :]
    sg = 0.25 * s.diameter_a
    sm = torch.fft.irfft2(torch.fft.rfft2(im) * torch.exp(-2 * math.pi ** 2 * sg * sg * (ky * ky + kx * kx)), s=(H, W))
    sm = sm / sm.std().clamp_min(1e-9)
    return sm.half().cpu().numpy(), wa


def inside_bounds(bounds, apix: float, xy_a: np.ndarray) -> np.ndarray:
    """_inside from a micrograph's stored valid_bounds (x0, x1, y0, y1 px at apix)."""
    x0, x1, y0, y1 = (int(v) for v in bounds)
    x, y = pk.xy_to_px(np.asarray(xy_a).reshape(-1, 2), apix).T
    return (x >= x0) & (x < x1) & (y >= y0) & (y < y1)


NOISE_PICKS = "noise_picks.jsonl"    # a Pick job's per-micrograph noise check (automatic blob; picking.BLOB_NOISE_COPIES)


def noise_picks(job: Job) -> dict:
    """stem -> the micrograph's noise check {above, tops, kept} (a micrograph picked again: its last line); {} for jobs
    without one (not automatic blob, or made by an older version)."""
    p = job.find(NOISE_PICKS)
    out = {}
    if not p:
        return out
    with open(p, encoding="utf-8") as fh:
        for ln in fh:
            try:
                d = json.loads(ln)
            except ValueError:                        # a line being written
                continue
            out[d["stem"]] = d
    return out


def noise_picks_warning(job: Job) -> tuple[int, str]:
    """(micrographs whose picks are not told from noise, the summary's warning) - picking.BLOB_NOISE_COPIES."""
    recs = noise_picks(job)
    bad = sorted(st for st, d in recs.items() if not d.get("above"))
    if not bad:
        return 0, ""
    return len(bad), (f"{len(bad)} of {len(recs)} micrographs have no candidate above the highest peak of "
                      f"{pk.BLOB_NOISE_COPIES} phase-randomised copies of themselves, so their picks are not told from noise "
                      f"(e.g. {', '.join(bad[:3])}): look at them - an empty hole, carbon or a contaminated edge - and "
                      "leave them out (Curate, ReviewPicks) if so. Their picks are kept: on real micrographs with few "
                      "particles the same test also flags some with real particles")


def picks_for_extract(project: Project, pick_job: Job, movie_id: int):
    """This worker's picks of the micrograph (_mem_picks), or None (the caller reads the table). With several GPUs
    they are written on the writer thread, where a threshold / P(ice) limit / membranes changed on the page since they
    were made is applied (pickthreshold.job_write, and its re-flag of every micrograph): when the write has run, or
    the job's revisions moved since the picks were made, or a change waits to be applied, its result is waited for -
    the micrograph as the table holds it after the write, with the revisions it shows (a snapshot of its own, never
    the dict the writer changes); else this worker's picks, made at the revisions now. A snapshot older than the job's
    revisions now (a change saved after the write) gets the threshold change applied here (keep_for); one older than
    its membrane revision gets its candidates / membrane columns made again with the values now (membranepick
    mic_columns, as job_write does for a micrograph read at an older revision) and its keep with them: the table is not
    re-flagged until the job's next write, so reading it gave the picks before the change."""
    from .pickthreshold import _applied, _mrev, _rev, keep_for, rule_values
    key = (pick_job.id, movie_id)
    w = _pick_writes.pop(key, None)
    if w is None:                                    # (written in this thread: a change saved since - the caller
        z = _mem_picks.get(key)                      # reads the table and applies it, current_picks)
        return None if z is not None and picks_pending(project.job(pick_job.id)) else z
    f, rev0, mrev0 = w
    cur = project.job(pick_job.id)
    p = cur.params
    if not (f.done() or _rev(p) != int(rev0) or (mrev0 is not None and _mrev(p) != mrev0) or _applied(p) < _rev(p)):
        return _mem_picks.get(key)
    snap = dict(f.result())
    cur = project.job(pick_job.id)
    p = cur.params
    srev, smrev = snap.pop("_rev"), snap.pop("_mrev")
    if "mrev" in snap and smrev != _mrev(p):         # (membranes changed since: the candidates as the change makes them)
        from .membranepick import mic_columns
        snap = dict(mic_columns(project, cur, p, movie_id, {k: v for k, v in snap.items() if k != "keep"}))
        srev = None
    if srev != _rev(p):
        xy = np.asarray(snap["xy_a"], np.float64).reshape(-1, 2)
        z = rule_values(project, cur, dict({k: v for k, v in snap.items() if k not in ("xy_a", "keep")},
                                           movie=np.full(len(xy), int(movie_id)), x_a=xy[:, 0], y_a=xy[:, 1]), p)
        at = snap.get("auto_th")
        auto = float(np.asarray(at)[0]) if at is not None and len(at) else None
        snap["keep"] = keep_for(cur, p, z, auto)[0]
    return stored_picks(snap, snap["keep"])          # (candidates made again here: float32 as the table will hold them)


def _write_picks(project: Project, job: Job, movie_id: int, cols: dict, keep: np.ndarray, th: float, rev: int,
                 log=print) -> dict:
    """One micrograph's candidates into the Pick job (its one writer): pickthreshold.job_write - a threshold changed on
    the page since this micrograph's keep was made (threshold_rev) is its keep now, and every micrograph so far is
    re-flagged once. Returns the micrograph as written (job_write's snap: candidates, keep, _rev, _mrev) - on the
    writer thread of several GPUs the picking worker's Extract reads it (picks_for_extract)."""
    from .pickthreshold import job_write
    snap: dict = {}
    job_write(project, job, movie_id, cols, keep, th, rev, log=log, snap=snap)
    return snap


_ctf_cache: dict = {}      # (project root, MotionCtf job id) -> movie id -> (du, dv, angle, patch)


def _local_ctf(project: Project, mic_job: Job, movie_id: int, xy: np.ndarray, fit=None) -> dict:
    """Per-particle defocus columns at positions xy (A) when the MotionCtf job can apply local defocus (patch_ctf
    "auto" / "apply"): the micrograph's defocus plus its plane where it was applied - or, steeper than MAX_TILT_DEG,
    believed on a tilted collection (steep_planes "tilted": tilt_verdict, pp.steep_believed) - else plus 0 (every
    micrograph of the job gets the columns, so the table's columns stay the same). {} for jobs that never apply it."""
    if mic_job.params.get("patch_ctf", "off") not in ("auto", "apply"):
        return {}
    if fit is None:
        fit = _measurement(project, mic_job, movie_id)
    du, dv, an, pz = fit.defocus_u, fit.defocus_v, fit.angle, fit.patch
    if pz and not pz.get("applied") and pp.steep_believed(pz, tilt_verdict(project, mic_job)):
        pz = dict(pz, applied=True)
    return _ctf_columns(du, dv, an, pz, xy)


_tilt_cache: dict = {}     # (project root, MotionCtf job id) -> (micrographs counted, verdict, movie id -> pp.plane_stats)


def tilt_verdict(project: Project, mic_job: Job) -> dict | None:
    """pp.tilted_collection over a MotionCtf job's micrographs (its catalog rows and those fitted in this run), None
    for jobs whose steep_planes is not "tilted" (made before the setting: "off"). Decided again whenever micrographs
    have come, so a live job decides once enough agree, and the same catalog always gives the same verdict."""
    if str(mic_job.params.get("steep_planes", "off")) != "tilted":
        return None
    key = (os.path.abspath(project.root), mic_job.id)
    with _lock:
        rows = _ctf_cache.get(key) if key in _tilt_cache else None
        if rows is None:
            rows = _ctf_table(project, mic_job)
        n0, v, st = _tilt_cache.get(key, (-1, None, {}))
        for (r_, j, m), g in list(_mem_ctf.items()):     # (fitted in this run: newer than a catalog row)
            if (r_, j) == key:
                st[m] = pp.plane_stats(g[3]) if g[3] else None
        for m, r in rows.items():
            if m not in st:
                st[m] = pp.plane_stats(r[3]) if r[3] else None
        if len(st) != n0:
            v = pp.tilted_from_stats(st.values())
        _tilt_cache[key] = (len(st), v, st)
    return v


def collection_tilt(project: Project, job) -> dict | None:
    """Were the micrographs behind a job (the nearest MotionCtf ancestor of its particles, else of the job, or the job
    itself) collected tilted?
    pp.tilted_collection over their stored local-defocus planes, whatever that MotionCtf job's steep_planes setting
    (which decides only whether the steep planes are applied to the particles): {tilt_deg, axis_deg, steep, measured,
    agree, motionctf}, or None (untilted, no MotionCtf behind it, or no planes stored). EMPIAR-10097 (40 deg tilted
    grids): 42.0 deg, 87 of 100 micrographs; the untilted panel sets (10025, 10028, 10216, 10345, 10444, 10671, 13508):
    None. The directional FSC's wrong-map clause reads it (diagnostics.collection)."""
    j = project.job(job)
    mc = j if j.type == "MotionCtf" else None
    src = (getattr(j, "params", None) or {}).get("particles") if mc is None else None
    if src not in (None, "", 0) and not isinstance(src, (list, tuple)):
        try:                                         # the particles' own collection first: a reference map's lineage
            mc = project.ancestor(project.job(src), "MotionCtf")    # (another, shorter chain) must not decide it
        except Exception:                            # noqa: BLE001
            mc = None
    if mc is None and j.type != "MotionCtf":
        mc = project.ancestor(j, "MotionCtf")
    if mc is None:
        return None
    try:
        mi = project.micrographs(mc)
    except Exception:                                # noqa: BLE001 - no catalog rows: not known
        return None
    st = []
    for m in mi["meta"] if "meta" in mi else ():
        pz = (json.loads(m or "{}") or {}).get("ctf_patch")
        st.append(pp.plane_stats(pz) if pz else None)
    v = pp.tilted_from_stats(st)
    return None if v is None else dict(v, motionctf=mc.id)


_steep_ok: dict = {}       # (project root, Extract job id) -> movies whose particles have their believed steep plane


def steep_redo(project: Project, ej: Job) -> list[int]:
    """An Extract job's micrographs whose particles were cut before their MotionCtf job's collection was found tilted
    (tilt_verdict), so their table has the micrograph's central defocus where a believed steep plane now applies: to
    be forgotten and extracted again at the same picks (same uids). [] when the collection is not tilted. _run calls
    it before its movies (Live: every pass) and after them (a batch chain: the verdict came during the run). Between
    the forget and the new extraction (seconds) a Live 2D round selecting particles does not see these; the next round
    does. A plane cut with a verdict since lost is left as it is (steep_record warns)."""
    try:
        mic_job = project.job(int(ej.params["micrographs"]))
    except (KeyError, TypeError, ValueError, LookupError):
        return []
    if mic_job.params.get("patch_ctf", "off") not in ("auto", "apply") or ej.params.get("ctf_from"):
        return []                                    # (ctf_from: the particles' own CTF, not the micrographs')
    v = tilt_verdict(project, mic_job)
    if v is None:
        return []
    ok = _steep_ok.setdefault((os.path.abspath(project.root), ej.id), set())
    tab = project.table(ej, "particles")
    if "defocus_u" not in tab.columns:
        return []
    movies = [int(m) for m in dict.fromkeys(tab.movies())]
    rows = dict(_ctf_cache.get(_ck(project, mic_job)) or {})
    if any(m not in rows for m in movies if m not in ok):
        with _lock:                                  # (micrographs fitted since the cache was read)
            rows = dict(_ctf_table(project, mic_job))
    rows.update({m: g for (r_, j, m), g in list(_mem_ctf.items()) if (r_, j) == _ck(project, mic_job)})
    cand = [int(m) for m in movies if int(m) not in ok and int(m) in rows and rows[int(m)][3]
            and not rows[int(m)][3].get("applied") and pp.steep_believed(rows[int(m)][3], v)]
    if not cand:
        return []
    t = tab.read(["defocus_u", "x_a", "y_a"], movies=cand)
    redo = []
    for m in cand:
        k = t["movie"] == m
        du, _, _, pz = rows[m]
        a, bx, by = pz["plane"]
        cx, cy = pz["centre_a"]
        off = a + bx * (t["x_a"][k] - cx) + by * (t["y_a"][k] - cy)
        if np.abs(off).max(initial=0.0) > 5.0 and np.abs(t["defocus_u"][k] - du).max(initial=0.0) < 0.5:
            redo.append(int(m))                      # (still the central value)
            _steep_rec.get(_ck(project, ej), {}).pop(int(m), None)
        else:
            ok.add(int(m))
    return redo


_steep_rec: dict = {}      # (project root, Extract job id) -> movie id -> its particles carry a plane (bool)


def steep_record(project: Project, ej: Job, mic_job: Job) -> dict:
    """What an Extract job's particles got, read from its table: planed = micrographs whose particles' defocus differs
    from their micrograph's central value (a local-defocus plane); verdict = tilt_verdict now; warning when some of
    them carry a steep plane (> MAX_TILT_DEG) that the job no longer believes (the verdict was lost or moved: a mixed
    session whose untilted micrographs came to outnumber the tilted ones). Those particles are left as they are - their
    plane was measured, the verdict is a majority - and the warning says how to undo it. Only micrographs not read
    before are read (a running job's summary asks every few seconds; steep_redo drops the ones it re-extracts)."""
    tab = project.table(ej, "particles")
    v = tilt_verdict(project, mic_job)
    if "defocus_u" not in tab.columns:
        return dict(planed=0, verdict=v, warning="", lost=[])
    movies = [int(m) for m in dict.fromkeys(tab.movies())]
    seen = _steep_rec.setdefault(_ck(project, ej), {})
    for m in set(seen) - set(movies):
        seen.pop(m)
    rows = _ctf_table(project, mic_job)
    new = [m for m in movies if m not in seen and m in rows]
    if new:
        t = tab.read(["defocus_u"], movies=new)
        mv = np.asarray(t["movie"], np.int64)
        du = np.asarray(t["defocus_u"], np.float64)
        for m in new:
            d = du[mv == m] - float(rows[m][0])
            seen[m] = bool(len(d) and np.nanmax(np.abs(d)) > 0.5)
    planed = [m for m in movies if seen.get(m)]
    lost = [m for m in planed if (pz := (rows.get(m) or (None,) * 4)[3]) and not pz.get("applied") and pz.get("tilt_deg", 0) > pp.MAX_TILT_DEG
            and not pp.steep_believed(pz, v)]
    warn = "" if not lost else (
        f"{len(lost)} micrographs' particles carry a steep local-defocus plane (> {pp.MAX_TILT_DEG:g} deg) that "
        f"{mic_job.name} no longer believes: the collection is no longer read as tilted (or their plane moved away from "
        "the others'), e.g. because untilted micrographs now outnumber the tilted ones. Their particles were left as "
        "extracted; to give them the central defocus, run a new Extract on these picks")
    return dict(planed=len(planed), verdict=v, warning=warn, lost=lost[:50])


_own_ctf_cache: dict = {}  # (project root, Extract job id) -> per-particle CTF of its ctf_from job (_own_ctf)


def _own_ctf(project: Project, job: Job) -> dict | None:
    """The per-particle CTF of an Extract job's ctf_from particle job, sorted by uid: uid, defocus_u / defocus_v /
    defocus_angle (A, deg) as its readers take them (Project.particles: its own columns, else its micrographs'), and
    phase_shift / ctf_bfactor / ctf_scale where it carries them (export.ctf_extra); None without ctf_from. Refused (at
    run too: the CtfRefine may have finished after the Extract was made) when its images get optics corrections."""
    src_id = int(job.params.get("ctf_from") or 0)
    if not src_id:
        return None
    key = _ck(project, job)
    with _lock:                                      # (several GPU workers: read once)
        if key in _own_ctf_cache:
            return _own_ctf_cache[key]
        src = project.job(src_id)
        why = refocus_optics_refusal(project, src)
        if why:
            raise ValueError(why)
        from .export import ctf_extra
        have = project.table(src, "particles").columns
        d = project.particles(src, columns=["uid", *(k for k in ("phase_shift", "ctf_bfactor", "ctf_scale") if k in have)])
        uid = d["uid"].to_numpy(np.int64)
        xc = ctf_extra(project, d, project.ancestor(src, "Extract"), uid)
        u, first = np.unique(uid, return_index=True)
        out = dict(uid=u, **{k: d[k].to_numpy(np.float64)[first] for k in ("defocus_u", "defocus_v", "defocus_angle")},
                   **{k: np.asarray(v, np.float64)[first] for k, v in xc.items()})
        # Project.particles gives a row without its own CTF (NaN in the table) its micrograph's: here it has none, so
        # _refocus_ctf takes the MotionCtf job's, all of it (local defocus, phase plate) - not the micrograph's defocus
        # with this row's phase shift and B-factor
        own = [k for k in ("defocus_u", "defocus_v", "defocus_angle") if k in have]
        if own:
            raw = project.table(src, "particles").read(columns=["uid", *own])
            gap = ~np.logical_and.reduce([np.isfinite(np.asarray(raw[k], np.float64)) for k in own])
            none = np.isin(u, np.asarray(raw["uid"], np.int64)[gap])
            for k in ("defocus_u", "defocus_v", "defocus_angle"):
                out[k] = np.where(none, np.nan, out[k])
        if len(_own_ctf_cache) > 4:
            _own_ctf_cache.clear()
        _own_ctf_cache[key] = out
        return out


def _refocus_ctf(project: Project, job: Job, p: dict, movie_id: int, xy: np.ndarray, uid=None, fit=None):
    """(CTF rows (n, 6) a refocused extraction multiplies the particles at xy by, columns its table gets for them), or
    None without refocus. One CTF for both: each particle's own (ctf_from: _own_ctf, by uid) where it has one, else the
    MotionCtf job's - local-defocus columns where it applies them, else the micrograph's, a phase plate's phase shift.
    The columns: {} without ctf_from (the table then gets the MotionCtf job's, as an extraction from picks), else
    defocus_u / defocus_v / defocus_angle, phase_shift (where the source or the micrographs have one) and the
    source's ctf_bfactor / ctf_scale (not in the product: the plain CTF; the readers' CTF applies them,
    engine.ctf_2d)."""
    if not int(p.get("refocus") or 0):
        return None
    mic_job = project.job(p["micrographs"])
    n = len(xy)
    if fit is None:
        fit = _measurement(project, mic_job, movie_id)
    c = _local_ctf(project, mic_job, movie_id, xy, fit)
    if not c:
        c = _ctf_columns(fit.defocus_u, fit.defocus_v, fit.angle, None, xy)
    rows = np.zeros((n, 6), np.float64)
    rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 5] = c["defocus_u"], c["defocus_v"], c["defocus_angle"], 1.0
    ph = _phase_columns(project, mic_job, movie_id, n, fit)
    if ph:
        rows[:, 3] = ph["phase_shift"]
    own = _own_ctf(project, job)
    if own is None:
        return rows.astype(np.float32), {}
    cols = {}
    extra = [k for k in ("ctf_bfactor", "ctf_scale") if k in own]
    for k in extra:
        cols[k] = np.full(n, 0.0 if k == "ctf_bfactor" else 1.0)
    if n and len(own["uid"]):
        u = np.asarray(uid if uid is not None else particle_uids(project.movie(movie_id)["fingerprint"], xy), np.int64)
        pos = np.searchsorted(own["uid"], u).clip(0, len(own["uid"]) - 1)
        hit = own["uid"][pos] == u
        for k in ("defocus_u", "defocus_v", "defocus_angle"):
            hit &= np.isfinite(own[k][pos])
        r = pos[hit]
        rows[hit, 0], rows[hit, 1], rows[hit, 2] = own["defocus_u"][r], own["defocus_v"][r], own["defocus_angle"][r]
        if "phase_shift" in own:
            rows[hit, 3] = own["phase_shift"][r]
        for k in extra:
            cols[k][hit] = own[k][r]
    cols.update(defocus_u=rows[:, 0], defocus_v=rows[:, 1], defocus_angle=rows[:, 2])
    if ph or "phase_shift" in own:
        cols["phase_shift"] = rows[:, 3]
    return rows.astype(np.float32), {k: np.asarray(v, np.float32) for k, v in cols.items()}


def _refocus_arg(project: Project, job: Job, p: dict, rf):
    """picking.extract's refocus argument (window, CTF rows, optics) of an Extract job with refocus, from _refocus_ctf's
    result rf, or None."""
    return None if rf is None else (int(p["refocus"]), rf[0], optics_of(project, job))


def _ck(project: Project, job: Job) -> tuple:
    return (os.path.abspath(project.root), job.id)


def _ctf_table(project: Project, mic_job: Job) -> dict:
    """A MotionCtf job's catalog CTF rows, movie id -> (du, dv, angle, ctf_patch), read again into _ctf_cache."""
    mi = project.micrographs(mic_job)
    rows = _ctf_cache[_ck(project, mic_job)] = {int(r.movie_id): (r.defocus_u, r.defocus_v, r.defocus_angle,
                                                                  (json.loads(r.meta or "{}") or {}).get("ctf_patch"))
                                                for r in mi.itertuples()}
    return rows


def _measurement(project: Project, mic_job: Job, movie_id: int):
    """One pending fit or one indexed catalog read. The collection tilt cache can be older."""
    key = _phase_key(project.root, mic_job.id, movie_id)
    with _lock:
        if key in _mem_ctf:
            du, dv, angle, patch = _mem_ctf[key]
            return pp.CTFFit(du, dv, angle, None, 0., {}, patch=patch, phase_shift=_mem_phase.get(key))
    return _row_ctf(project.micrograph(mic_job, movie_id))


def _note_ctf(job, movie_id, fit):
    key = _phase_key(job.root, job.id, movie_id)
    with _lock:
        _mem_ctf[key] = (fit.defocus_u, fit.defocus_v, fit.angle, fit.patch)
        _note_phase(job, movie_id, fit)


def _ctf_committed(job, movie_id):
    key = _phase_key(job.root, job.id, movie_id)
    with _lock:
        got = _mem_ctf.pop(key, None)
        _mem_phase.pop(key, None)
        rows = _ctf_cache.get(key[:2])
        if rows is not None and got is not None:
            if key[2] in rows:
                _tilt_cache.pop(key[:2], None)
            rows[key[2]] = got


def _ctf_columns(du, dv, an, pz, xy: np.ndarray) -> dict:
    """Defocus columns at positions xy (A): the micrograph's, plus its local-defocus plane where it was applied."""
    off = np.zeros(len(xy))
    if pz and pz.get("applied"):
        a, bx, by = pz["plane"]
        cx, cy = pz["centre_a"]
        off = a + bx * (xy[:, 0] - cx) + by * (xy[:, 1] - cy)
    return dict(defocus_u=(du + off).astype(np.float32), defocus_v=(dv + off).astype(np.float32),
                defocus_angle=np.full(len(xy), an, np.float32))


def _phase_key(root: str, job_id: int, movie_id: int) -> tuple:
    return (os.path.abspath(root), int(job_id), int(movie_id))


def _note_phase(job: Job, movie_id: int, fit) -> None:
    """Bridge the interval before the I/O thread commits this row, including a plain refit."""
    with _lock:
        _mem_phase[_phase_key(job.root, job.id, movie_id)] = fit.phase_shift


def _catalog_phase(project: Project, mic_job: Job, movie_id: int) -> float | None:
    """A pending measurement or the current catalog value. A committed zero differs from no measurement.
    Use one indexed lookup, since another worker can replace an existing row at any time."""
    key = _phase_key(project.root, mic_job.id, movie_id)
    with _lock:
        if key in _mem_phase:
            return _mem_phase[key]
    try:
        row = project.micrograph(mic_job, movie_id)
    except KeyError:
        return None
    return _measured_phase(json.loads(row["meta"] or "{}"))


def fitted_phase(project: Project, mic_job: Job, movie_id: int) -> float:
    """Phase shift in degrees for the CTF, zero in the absence of a measurement."""
    return float(_catalog_phase(project, mic_job, movie_id) or 0.0)


def _phase_columns(project: Project, mic_job: Job, movie_id: int, n: int, fit=None) -> dict:
    """Extract's phase in degrees. Leave the schema unchanged on a plain auto/off stream.
    In mixed streams, ctf_extra supplies zero for rows missing the optional column."""
    mode = phase_mode(mic_job.params)
    if given_phase(mic_job.params) and not mic_job.params.get("catalog_phase"):
        ph = fit.phase_shift if fit is not None else _measured_phase(given_ctf(project, mic_job, movie_id))
    elif mic_job.params.get("catalog_phase") or (mode != "off" and ctf_mode(mic_job.params) != "none"):
        ph = fit.phase_shift if fit is not None else _catalog_phase(project, mic_job, movie_id)
        if ph is None and mode == "auto":
            return {}
    else:
        return {}
    return dict(phase_shift=np.full(n, float(ph or 0.0), np.float32))


def extract_junk_mode(project: Project, job: Job) -> str:
    """An Extract job's junk_mask as it runs: "on" (columns junk_box / junk_dist_a and background statistics from ice),
    "columns" (the columns only) or "off". auto: AUTO_EXTRACT_JUNK on cryo-EM - filament segments too (columns only:
    nothing is dropped and the images are not changed; on a filament test set junk_box told the segments of junk 2D
    classes from filament classes with AUC 0.88) -, "off" on stain (the region network has seen cryo-EM only). Jobs
    from before the setting: "off" (their table's columns stay as they were)."""
    p = job.params
    m = str(p.get("junk_mask") or "off").lower()
    if m not in ("auto", "on", "columns", "off"):
        raise ValueError(f"junk_mask {m!r}: one of auto, on, columns, off")
    if m == "auto":
        return "off" if is_stain(project, job) else AUTO_EXTRACT_JUNK
    return m


AUTO_EXTRACT_JUNK = "columns"      # "on" is a no-op for Celeris's own jobs (ExtractSettings.junk_mask)


def _junk(project: Project, job: Job, movie_id: int, img, apix: float, xy_a: np.ndarray):
    """(pk.extract's ice argument or None, the junk columns {} / junk_box, junk_dist_a) of one micrograph's particles.
    A map that is not believed (RegionMap.trusted: nearly all of the micrograph junk) gives NaN columns and no ice
    (range filters keep a particle without a junk value: filtersel.KEEP_MISSING)."""
    mode = extract_junk_mode(project, job)
    if mode == "off":
        return None, {}
    if not len(np.asarray(xy_a).reshape(-1, 2)):    # no particle cut: no map made (0.2 s a micrograph)
        return None, dict(junk_box=np.zeros(0, np.float32), junk_dist_a=np.zeros(0, np.float32))
    p = job.params
    dark = p["dark"] if isinstance(p["dark"], bool) else resolve_dark(p["dark"], picks_dark(project, project.job(p["picks"])))
    rm = regions_for(project, project.job(p["micrographs"]), movie_id, img, apix, bool(dark))
    if not rm.trusted():
        n = len(np.asarray(xy_a).reshape(-1, 2))
        return None, dict(junk_box=np.full(n, np.nan, np.float32), junk_dist_a=np.full(n, np.nan, np.float32))
    cols = rm.junk_columns(xy_a, src_box_of(project, job) * apix)
    return ((1 - rm.junk(), rm.shape_a) if mode == "on" else None), cols


def _extract_unique(project: Project, job: Job, pick_job: Job, xy, score, k, fil=None, dist=None,
                    first=None) -> np.ndarray:
    """The kept picks of one micrograph without duplicates (jobs.unique_points: of picks closer than the duplicate
    distance - Extract dedup_a, else jobs.duplicate_distance: half the picking diameter, filament segments half a step
    and only across filaments - the better score), as every job taking these particles judges them: two pickers merged,
    picks added by hand, a re-threshold. TemplateMatch picks are kept as picked: its picks closer than its spacing are
    particles at other depths (tm2d depth_sep_frac); the 3D jobs judge them by their centres in 3D (image position and
    depth, jobs.pick_depths) before their half split - unless the Extract job was given a distance (dedup_a > 0), which
    applies to them in the image as to any picks. first (the picks table's `manual` column: picks the user made by
    hand or accepted): of a close pair the user's pick stays whatever the scores - a learned candidate never takes
    the place of a pick made by hand; two picks of the user's are judged by score as any pair."""
    if int(np.count_nonzero(k)) < 2:
        return k
    if pick_job.type == "TemplateMatch" and dist is None:
        given = job.params.get("dedup_a", -1.0)
        if given is None or float(given) <= 0:
            return k
    from .jobs import unique_points
    d = _dedup_distance(project, job, pick_job) if dist is None else dist
    if d is None:
        return k
    i = np.flatnonzero(k)
    sc = np.ones(len(i)) if score is None else np.asarray(score, np.float64)[i]
    if first is not None:
        sc = _hand_first(sc, np.asarray(first, np.float64)[i])
    g = None if fil is None else np.asarray(fil)[i]
    k = np.asarray(k, bool).copy()
    k[i] = unique_points(np.asarray(xy, np.float64)[i], np.zeros(len(i)), sc, float(d), group=g)
    return k


def _hand_first(fit, hand) -> np.ndarray:
    """The fits the duplicate rule ranks by, the picks made by hand (hand > 0: the picks table's `manual` column)
    above every other pick, the order among each kind kept: of a close pair the user's pick stays."""
    fit = np.asarray(fit, np.float64).copy()
    f = np.nan_to_num(np.asarray(hand, np.float64)) > 0
    if f.any():
        ok = np.isfinite(fit)
        lo, hi = (float(fit[ok].min()), float(fit[ok].max())) if ok.any() else (0.0, 0.0)
        fit[f & ~ok] = lo - 1.0                              # a pick of the user's without a score: before every
        fit[f] += hi - lo + 2.0                              # other pick, after the user's picks that have one
    return fit


def _hand_uids(project: Project, pick_job: Job, movie_id: int) -> np.ndarray:
    """uids of the picks of one micrograph the user made by hand or accepted (a picks table with a `manual` column: a
    ManualPick), sorted; empty for any other picks."""
    try:
        if "manual" not in project.table(pick_job, "picks").columns:
            return np.zeros(0, np.int64)
        z = project.picks(pick_job, movie_id)
        m = (np.nan_to_num(np.asarray(z["manual"], np.float64)) > 0) & np.asarray(z["keep"], bool)   # (kept ones)
        return np.sort(particle_uids(project.movie(movie_id)["fingerprint"], z["xy_a"][m]).astype(np.int64))
    except (KeyError, ValueError, OSError):
        return np.zeros(0, np.int64)


def _recenter_unique(xy, pick, score, on, d: float, uid, group=None, depth=None, hand=None) -> np.ndarray:
    """A re-centring Extract's particles of one micrograph without duplicates: the 3D jobs' rule (jobs.unique_points)
    on the picked or aligned centres closer than d, the best fit kept; segments of one filament never duplicates of
    each other; template matching's picks with their depths, in 3D. hand: uids of the picks made by hand - where two
    particles become one after alignment the user's pick stays, before the fit decides."""
    from .jobs import unique_points
    k = np.asarray(on, bool).copy()
    i = np.flatnonzero(k)
    fit = np.asarray(score, np.float64)[i]
    if hand is not None and len(hand):
        fit = _hand_first(fit, np.isin(np.asarray(uid, np.int64)[i], hand))
    k[i] = unique_points([np.asarray(xy)[i], np.asarray(pick)[i]], np.zeros(len(i)), fit, d,
                         group=None if group is None else np.asarray(group)[i], tie=np.asarray(uid)[i], depth=depth)
    return k


def _dedup_distance(project: Project, job: Job, pick_job: Job) -> float | None:
    """The distance _extract_unique calls two picks one particle (Extract dedup_a, else jobs.duplicate_distance; None:
    not known), kept per job and its picks job's sizes: jobs.duplicate_distance walks the lineage (~17 catalog reads),
    once per micrograph before - 680 of a 40-micrograph finalize's 923 catalog connections."""
    d = job.params.get("dedup_a", -1.0)
    if d is not None and d >= 0:
        return float(d)
    pp = pick_job.params
    key = (project.root, job.id, pick_job.id, job.params.get("particle_a"),
           *(pp.get(k) for k in ("diameter_a", "filament_width_a", "filament_step_a", "min_dist_frac", "min_distance_a")))
    with _lock:
        if key in _dedup_cache:
            return _dedup_cache[key]
    from .jobs import duplicate_distance
    try:
        d = float(duplicate_distance(project, job))
    except (ValueError, KeyError, TypeError):
        d = None
    with _lock:
        if len(_dedup_cache) > 64:
            _dedup_cache.clear()
        _dedup_cache[key] = d
    return d


_dedup_cache: dict = {}


WINDOW_APIX_TOL = 0.005     # relative: a micrograph pixel this close to the job's is the job's pixel (extract_window)


def extract_window(p: dict, apix: float) -> int | None:
    """The window (micrograph px) an Extract job with params p cuts from a micrograph of pixel size apix: its src_box
    where the micrograph's pixel is the one the box was made for (within WINDOW_APIX_TOL), None otherwise
    (picking.extract then derives the window from out_apix: no src_box recorded, or a micrograph of another pixel
    size). The job's boxes are made from the nominal pixel (movie pixel x bin, box_inputs); a micrograph records
    apix x NY / ny (preprocess.binned_shape rounds ny to even), which is below the nominal one where ny was rounded up
    (3838 rows at bin 2 -> 1920: 1.99896 for 2.0), and picking.source_box - a ceiling - then gave src_box + 2 px for
    every binned box, particles 2 / src_box larger in pixel size than the out_apix their table holds."""
    try:
        sb, box, out = int(p.get("src_box") or 0), int(p["box"]), float(p["out_apix"])
    except (KeyError, TypeError, ValueError):
        return None
    if sb < box or sb % 2 or not out > 0 or not apix > 0:
        return None
    nominal = out * box / sb                         # the pixel the job's boxes were made for (box_numbers)
    return sb if abs(apix / nominal - 1) <= WINDOW_APIX_TOL else None


def on_micrograph(xy_a, apix: float, shape) -> np.ndarray:
    """Mask of centres (A) on a micrograph of shape (ny, nx) at apix: the centres Extract cuts. A window partly beyond
    the edge is cut as always (reflected there: particleimage.cut_windows); a centre off the micrograph is not cut
    (ImportPicks outside "keep", aligned centres moved past the edge)."""
    ny, nx = int(shape[0]), int(shape[1])
    xy = np.asarray(xy_a, np.float64).reshape(-1, 2)
    return (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < nx * apix) & (xy[:, 1] < ny * apix)


def _mic_shapes(project: Project, job: Job) -> dict:
    """movie id -> ((ny, nx), apix) of an Extract job's micrographs (one catalog read)."""
    mi = project.micrographs(job.params["micrographs"])
    return {int(r.movie_id): ((int(r.ny), int(r.nx)), float(r.apix)) for r in mi.itertuples()}


def extract_counts(project: Project, job: Job) -> dict:
    """What an Extract job left out, counted again from its inputs on the micrographs it did: outside_micrograph
    (centres off their micrograph: on_micrograph) and, picks not re-centred, duplicates_removed (_extract_unique).
    Keys missing: not counted (joined / imported extractions, no picks table)."""
    p = job.params
    if p.get("joined") or p.get("imported") or not p.get("picks"):
        return {}
    with project._db() as c:                          # one query each, not one per micrograph
        done = {int(r[0]) for r in c.execute("SELECT DISTINCT movie_id FROM chunks WHERE job_id=?", (job.id,))}
        fp = dict(c.execute("SELECT id, fingerprint FROM movies").fetchall()) if p.get("select") and \
            not p.get("recenter") else {}
    shapes = _mic_shapes(project, job)
    if p.get("recenter"):
        rc = _recentred(project, job)
        return dict(outside_micrograph=sum(int((~on_micrograph(rc[m][1], shapes[m][1], shapes[m][0])).sum())
                                           for m in done if m in rc and m in shapes))
    pj = project.job(p["picks"])
    t = project.table(pj, "picks")
    cols = [c for c in ("x_a", "y_a", "score", "keep", "filament_id", "manual") if c in t.columns]
    if "keep" not in cols:
        return {}
    z = t.read(cols)
    mv = np.asarray(z["movie"], np.int64)
    k = np.asarray(z["keep"], bool)
    done &= {int(m) for m in np.unique(mv[k])}
    if p.get("select"):
        sel = project.selected_uids(p["select"])
        for m in done:
            r = np.flatnonzero(k & (mv == m))
            k[r] &= np.isin(particle_uids(fp[m], np.stack([z["x_a"][r], z["y_a"][r]], 1)), sel)
    n = n_out = 0
    for m in done:
        r = np.flatnonzero(mv == m)
        xy = np.stack([z["x_a"][r], z["y_a"][r]], 1)
        on = k[r] & (on_micrograph(xy, shapes[m][1], shapes[m][0]) if m in shapes else True)
        n_out += int(k[r].sum() - on.sum())
        kk = _extract_unique(project, job, pj, xy, z["score"][r] if "score" in z else None, on,
                             z["filament_id"][r] if "filament_id" in z else None,
                             first=z["manual"][r] if "manual" in z else None)
        n += int(on.sum() - kk.sum())
    return dict(duplicates_removed=n, outside_micrograph=n_out)


def _recenter_dedup(project: Project, job: Job, pick_job: Job) -> tuple[float, bool]:
    """(distance, legacy) of a re-centring Extract's duplicate rule: dedup_a when given, else jobs.duplicate_distance
    (_dedup_distance) - the 3D jobs' distance. legacy: a job made before settings version 3 (or dedup_a
    DEDUP_PICK_HALF) - aligned centres only, automatic distance half the pick diameter, as it ran."""
    p = job.params
    d = float(p.get("dedup_a", -1.0))
    legacy = int(p.get("settings_version", 1)) < 3 or d == DEDUP_PICK_HALF
    if d >= 0:
        return d, legacy
    if legacy:        # half the pick diameter; filament segments: half the distance between them (they overlap)
        fw = float(pick_job.params.get("filament_width_a") or 0)
        return (0.5 * (float(pick_job.params.get("filament_step_a") or 0) or 0.5 * fw) if fw > 0 else
                pick_job.params["diameter_a"] / 2), True
    dd = _dedup_distance(project, job, pick_job)
    return (0.0 if dd is None else float(dd)), False


def _membrane_subtracted(project: Project, job: Job, pick_job_: Job, movie_id: int, img, apix: float, ctf):
    """Extract membrane_subtract: the micrograph less its membranes' model (membranes2d.membrane_model) - the picks
    job's traced membranes (data/NNN/Membranes/<stem>.npz of a Pick with membrane), else traced now."""
    from . import membranes2d as m2
    path = pick_job_.per_movie("Membranes", project.movie(movie_id), ".npz") if pick_job_.type == "Pick" else ""
    if path and os.path.exists(path):
        mm = m2.load(path)
    else:
        mic_job = project.job(job.params["micrographs"])
        pp_ = pick_settings_of(pick_job_.params) \
            if pick_job_.type == "Pick" else PickSettings(diameter_a=float(pick_job_.params.get("diameter_a") or 100))
        optics = optics_of(project, mic_job)
        c = None if optics.no_ctf or ctf is None or (ctf.defocus_u or 0) + (ctf.defocus_v or 0) <= 0 else ctf
        rm = regions_for(project, mic_job, movie_id, img, apix, pp_.dark)
        mm = m2.trace(img, apix, c, optics, m2.TraceParams(bilayer_a=float(pp_.membrane_bilayer_a), dark=pp_.dark),
                      veto=m2.veto_from_regions(rm))
    return img - m2.membrane_model(img, apix, mm).to(img.dtype)


_NO_BACKGROUND_SAID: set = set()


def _normalize_segments(job: Job, imgs, psi_deg, width_px: float):
    """filament.normalize_segments, and once per job the run log's line when the box leaves no background beside the
    tube (those segments keep picking.extract's normalisation)."""
    from . import filament as fl
    info: dict = {}
    out = fl.normalize_segments(imgs, psi_deg, width_px, info=info)
    if info.get("no_background") and job.id not in _NO_BACKGROUND_SAID:
        _NO_BACKGROUND_SAID.add(job.id)
        print(f"[{job.name}] the box ({imgs.shape[-1]} px) leaves too little background beside the {width_px:.0f} px "
              f"wide filament: its segments keep the extraction's own normalisation (a box ~1.5 x the filament width "
              f"or wider has room beside the tube)", flush=True)
    return out


def process_movie_extract(project: Project, job: Job, movie_id: int, io: ThreadPoolExecutor | None = None):
    if project.done(job, movie_id):
        from .pipeline import redo_ids               # (cut before it was picked, asked again: its empty chunk is
        if int(movie_id) not in redo_ids(project, job):     # replaced by this write)
            return None
    p = job.params
    pick_job_ = project.job(p["picks"])
    mc = project.job(p["micrographs"])
    out_apix = p["out_apix"]

    def load():                                      # the micrograph, only where a particle is cut (read after
        img, apix, ctf = _load_mic(project, mc, movie_id)    # the picks: not read for none)
        if p.get("membrane_subtract"):               # the membranes' own image out first (membranes2d)
            img = _membrane_subtracted(project, job, pick_job_, movie_id, img, apix, ctf)
        return img, apix, ctf
    if p.get("recenter"):                            # the aligned particles at their aligned centres
        with _lock:                                  # (several GPU workers: made once)
            rc = _rc_cache.get(_ck(project, job))     # (held here: another job's worker may empty the cache)
            if rc is None:
                _rc_cache.clear()
                rc = _rc_cache[_ck(project, job)] = _recentred(project, job)
        fw = float(pick_job_.params.get("filament_width_a") or 0)
        if movie_id not in rc:                       # none of its particles: an empty chunk, the micrograph not read
            ctf = _mic_ctf(project, mc, movie_id)
            imgs = np.zeros((0, p["box"], p["box"]), np.float32)
            some = next(iter(rc.values()), None)
            cols = dict(score=np.zeros(0), **_local_ctf(project, mc, movie_id, np.zeros((0, 2)), ctf),
                        **_phase_columns(project, mc, movie_id, 0, ctf),
                        **{c: np.zeros(0) for c in (some[4] if some else {})},
                        **_junk(project, job, movie_id, None, 0.0, np.zeros((0, 2)))[1])
            cols.update((_refocus_ctf(project, job, p, movie_id, np.zeros((0, 2)), np.zeros(0, np.int64), fit=ctf) or (None, {}))[1])
            _io(io, project.add_particles, job, movie_id, np.zeros((0, 2)), imgs, out_apix, dtype=p["dtype"],
                uid=np.zeros(0, np.int64), pick_xy_a=np.zeros((0, 2)), columns=cols)
            return dict(particles=0)
        img, apix, ctf = load()
        uid, xy, pick, score, extra = rc[movie_id]
        on = on_micrograph(xy, apix, img.shape)      # an aligned centre moved off the micrograph: not cut
        d, legacy = _recenter_dedup(project, job, pick_job_)
        if legacy:                                   # (jobs made before settings version 3, as they ran)
            k = _dedup(xy, score, d) & on
        else:                                        # the 3D jobs' rule; a pick made by hand first (_recenter_unique)
            from .jobs import pick_depths
            dz = pick_depths(project, pick_job_, uid[on]) if pick_job_.type == "TemplateMatch" else None
            k = _recenter_unique(xy, pick, score, on, d, uid, extra.get("filament_id"), dz,
                                 _hand_uids(project, pick_job_, movie_id))
        ice, jcols = _junk(project, job, movie_id, img, apix, xy[k])
        rf = _refocus_ctf(project, job, p, movie_id, xy[k], uid[k], fit=ctf)     # (refocus: one CTF for pixels and table)
        imgs = pk.extract(img, apix, xy[k], p["box"], out_apix=out_apix if out_apix > apix * 1.001 else None,
                          dark=resolve_dark(p["dark"], picks_dark(project, pick_job_)) if not isinstance(p["dark"], bool) else p["dark"],
                          diameter_a=pick_job_.params["diameter_a"], ice=ice, refocus=_refocus_arg(project, job, p, rf),
                          src_box=extract_window(p, apix))
        cols = dict(score=score[k], **_local_ctf(project, mc, movie_id, xy[k], ctf),
                    **_phase_columns(project, mc, movie_id, int(k.sum()), ctf), **jcols)
        cols.update(rf[1] if rf is not None else {})
        if "psi_prior_deg" in extra:
            from . import filament as fl
            cols.update({c: v[k] for c, v in extra.items()})
            imgs = _normalize_segments(job, imgs, extra["psi_prior_deg"][k], (fw or pick_job_.params["diameter_a"]) / out_apix)
        _io(io, project.add_particles, job, movie_id, xy[k], imgs, out_apix, columns=cols,
            dtype=p["dtype"], uid=uid[k], pick_xy_a=pick[k])
        return dict(particles=int(k.sum()), duplicates=int((on & ~k).sum()), outside=int((~on).sum()))
    z = picks_for_extract(project, pick_job_, movie_id)
    if not z:
        from .project import PER_MOVIE
        if PER_MOVIE.get(pick_job_.type) == "picks" and not project.done(pick_job_, movie_id):
            # its picks job has not picked this micrograph yet (no row of its own): nothing is cut and nothing
            # written - an empty chunk would count the micrograph as done for ever. The chain's rule leaves such a
            # micrograph out before it comes here (pipeline._takes "not_picked"); this is the same rule at the write
            return dict(particles=0, not_picked=True)
        # the table's, with a change saved on its page and not applied yet applied here
        z = current_picks(project, pick_job_, movie_id, project.picks(pick_job_, movie_id))
        if z is None:                                # (could not be: nothing cut now, not done - a later pass or
            return dict(particles=0, no_picks=1)     # the applied change decides)
        if not len(z["xy_a"]) and PER_MOVIE.get(pick_job_.type) == "picks" and \
                not project.done(pick_job_, movie_id):
            return dict(particles=0, not_picked=True)   # (its row went between the look and the read: a picks job
            #                                             rebuilt meanwhile - the same rule)
    k = z["keep"].copy()
    if not k.any():                                  # no kept pick: nothing to cut - not read, no junk map, no
        return dict(particles=0, no_picks=1)         # empty stack or chunk (_takes leaves these out: "no_picks")
    if p.get("select"):                              # only the selected particles (by uid)
        with _lock:                                  # (several GPU workers: read once)
            sk = (os.path.abspath(project.root), p["select"])
            sel = _sel_cache.get(sk)
            if sel is None:
                _sel_cache.clear()
                sel = _sel_cache[sk] = project.selected_uids(p["select"])
        uid = particle_uids(project.movie(movie_id)["fingerprint"], z["xy_a"])
        k &= np.isin(uid, sel)
    if k.any():
        img, apix, ctf = load()
        k &= on_micrograph(z["xy_a"], apix, img.shape)    # a centre off the micrograph (ImportPicks outside "keep"):
                                                         # not cut - its window index would leave the micrograph
    else:                                            # none of its picks selected: an empty chunk, not read
        img, apix, ctf = None, 0.0, _mic_ctf(project, mc, movie_id)
    k = _extract_unique(project, job, pick_job_, z["xy_a"], z.get("score"), k, z.get("filament_id"),
                        first=z.get("manual"))
    ice, jcols = _junk(project, job, movie_id, img, apix, z["xy_a"][k])
    rf = _refocus_ctf(project, job, p, movie_id, z["xy_a"][k], fit=ctf)        # (select: the Select job's particles' own CTF)
    if k.any():
        imgs = pk.extract(img, apix, z["xy_a"][k], p["box"], out_apix=out_apix if out_apix > apix * 1.001 else None,
                          dark=resolve_dark(p["dark"], picks_dark(project, pick_job_)) if not isinstance(p["dark"], bool) else p["dark"],
                          diameter_a=pick_job_.params["diameter_a"], ice=ice, refocus=_refocus_arg(project, job, p, rf),
                          src_box=extract_window(p, apix))
    else:
        imgs = np.zeros((0, p["box"], p["box"]), np.float32)
    cols = dict(score=z["score"][k], local_std=z["local_std"][k],
                **_local_ctf(project, mc, movie_id, z["xy_a"][k], ctf),
                **_phase_columns(project, mc, movie_id, int(k.sum()), ctf), **jcols)
    cols.update(rf[1] if rf is not None else {})
    cols.update({c: z[c][k] for c in MEMBRANE_COLUMNS if c in z})
    from .tm2d import STAT_COLUMNS                   # TemplateMatch picks: the search's statistics at each pick (the
    cols.update({c: z[c][k] for c in STAT_COLUMNS if c in z})   # micrograph's values come from the catalog: filtersel)
    if "filament_id" in z:                           # filament segments (a Pick job's filament mode)
        from . import filament as fl
        cols.update({c: z[c][k] for c in FILAMENT_COLUMNS if c in z})
        # normalised on the background beside the tube: the box's edge ring holds the filament where it leaves the box
        w = float(pick_job_.params.get("filament_width_a") or pick_job_.params["diameter_a"])
        if k.any():
            imgs = _normalize_segments(job, imgs, z["psi_prior_deg"][k], w / out_apix)
    _io(io, project.add_particles, job, movie_id, z["xy_a"][k], imgs, out_apix, columns=cols, dtype=p["dtype"])
    return dict(particles=int(k.sum()))


def micrograph_exposure(params: dict, movie_apix: float, mic, ice=None) -> float | None:
    """Counts per A^2 recorded in a micrograph (Stats exposure_e_a2). Binning (Fourier crop or real-space mean) keeps
    the mean per pixel, so it is per the movie's pixel (pp.EXPOSURE_MODEL 2); MotionCtf jobs made before it
    (exposure_model none) keep the micrograph's pixel - bin^2 too little - so one job's values stay
    comparable with each other (relative ice thickness is a ratio within the job)."""
    apix = movie_apix if int(params.get("exposure_model") or 1) >= 2 else mic.apix
    return pp.exposure(mic.sum, apix, ice)
