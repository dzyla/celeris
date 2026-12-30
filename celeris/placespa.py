# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Place molecules on micrographs (single particles): the poses of a 3D refinement, classification or TemplateMatch
job put back where the particles are in their micrographs, a check of that placement against the images, and residual
micrographs (the micrograph minus every placed particle's CTF-modulated projection).

Placement. A particle's box was cut at its pick (x_a, y_a: Å from pixel 0 of the micrograph, pixel i at i apix). Its
3D pose (RELION Euler matrix A, image = A @ map, and shift t: the particle centre at +t in the box, api.projections'
convention) puts a map point r at

    x = (x_a + t_x, y_a + t_y, z) + A r

in the micrograph's frame (Å, x along columns, y along rows; z along the projection axis of A). z is the particle's
depth when its defocus is its own (a CtfRefine's per-particle defocus, or a TemplateMatch pick's best defocus plane):
z = -(df - median df of its micrograph), df the mean of defocus U and V, so z > 0 is less underfocus, higher in the ice,
towards the electron source (tm2d.DEPTH_SIGN); with the micrograph's defocus only, z = 0. Which way the map's own z
points along the beam depends on the hand of the map (a mirrored map turns the molecules over, the projections stay):
depth and the map's hand are separate statements.

The check (`spa_check`). For up to CHECK_N particles of each type the projection at the pose, CTF-modulated with the
particle's defocus, is correlated with the micrograph cut around its centre (both at a working pixel size, band-passed
to BAND_A, inside the box's circle). Controls with the same images: the shift negated, the projection mirrored in y
(the micrograph's y axis reversed), the rotation transposed, the map's hand flipped, and uniformly random rotations.
The poses are placed right when their median r is above every control's; z = (mean - random mean) / random sd.

Residuals (`residuals`). On the micrographs with the most placed particles (at most `residual_max`), each particle's
model m_i (its CTF-modulated projection, Fourier-cropped to the working pixel size) gets a least-squares scale a_i >= 0
against the micrograph in BAND_A, and R = micrograph - sum a_i m_i is written as data/NNN/residual/<stem>.mrc. Two
checks of R: band-passed power in a disk of the particle's radius at the placed particles falls against the same at
random positions away from every pick (power ratio R / micrograph at the particles vs at the random positions); and
picks of the same particle job that were not placed (rejected by a selection, a sieve) keep their power, so they stand
out from the subtracted ones (ratio of their residual power to the random positions')."""
from __future__ import annotations

import json
import math
import os
import struct
import time

import numpy as np
import pandas as pd

from . import pathmap
from .project import Project

WORK_APIX = 2.0             # the check's and the residuals' pixel size (Å, at least the micrograph's): Nyquist 4 Å
BAND_A = (6.0, 40.0)        # band of the check's correlations and the residual scale fits (Å)
POWER_BAND_A = (12.0, 80.0) # band of the residual power check (Å): the CTF's first lobes, where a particle stands out
                            # (beta-gal at 1.1 um: 6-40 Å placed 1.05 x random, 12-80 Å see the job's numbers)
CHECK_N = 300               # check: particles sampled per type
RESIDUAL_MAX = 20           # residual micrographs written (the ones with the most placed particles)
DISPLAY_PX = 1536           # a micrograph's longest side on the page (pixels)


# ------------------------------------------------------------------------------------------------ instances
def _rows(project: Project, t: dict, s) -> tuple:
    """(pose rows dict, particle job): the type's particles with their poses, picks, defocus and micrographs."""
    from . import export
    j = project.job(t["job"])
    pj, tab, kind = export.aligned_rows(project, j)
    if kind != "3d" or tab is None:
        raise ValueError(f"Place molecules: {j.name} holds no 3D poses")
    tab = {k: np.asarray(v) for k, v in tab.items()}
    n = len(tab["uid"])
    keep = np.ones(n, bool)
    if s.kept_only:
        for k in ("used", "keep"):
            if k in tab:
                keep &= np.asarray(tab[k], bool)
    cls = np.asarray(tab["cls"], np.int64) + 1 if "cls" in tab else np.zeros(n, np.int64)
    if t["cls"]:
        keep &= cls == t["cls"]
    tab = {k: v[keep] for k, v in tab.items()}
    cls = cls[keep]
    own_df = "defocus_u" in tab                         # per-particle defocus in the poses (CtfRefine, TemplateMatch)
    if "x_a" in tab and "mic_path" not in tab and "movie" in tab:            # TemplateMatch: picks by movie
        from .pipeline import mic_job_of
        mc = mic_job_of(project, pj)
        mics = project.micrographs(mc)
        from .pipeline_movie import _phase_shift_of
        by = {int(r.movie_id): r for r in mics.itertuples()}
        phases = {mid: _phase_shift_of(r._asdict()) for mid, r in by.items()}
        mv = np.asarray(tab["movie"], np.int64)
        ok = np.array([int(m) in by for m in mv], bool)
        tab = {k: v[ok] for k, v in tab.items()}
        cls, mv = cls[ok], mv[ok]
        rows = dict(tab, stem=np.array([by[int(m)].stem for m in mv], object),
                    mic_path=np.array([by[int(m)].path for m in mv], object),
                    mic_apix=np.array([by[int(m)].apix for m in mv], np.float64),
                    mic_ny=np.array([by[int(m)].ny for m in mv], np.int64),
                    mic_nx=np.array([by[int(m)].nx for m in mv], np.int64),
                    mic_du=np.array([by[int(m)].defocus_u for m in mv], np.float64),
                    mic_dv=np.array([by[int(m)].defocus_v for m in mv], np.float64), movie_id=mv)
        if "phase_shift" not in rows:
            rows["phase_shift"] = np.array([phases[int(m)] for m in mv])
    else:
        parts = project.particles(pj)
        pu = np.asarray(parts["uid"], np.int64)
        o = np.argsort(pu)
        pos = np.clip(np.searchsorted(pu[o], np.asarray(tab["uid"], np.int64)), 0, max(len(o) - 1, 0))
        hit = pu[o][pos] == np.asarray(tab["uid"], np.int64) if len(o) else np.zeros(len(tab["uid"]), bool)
        tab = {k: v[hit] for k, v in tab.items()}
        cls = cls[hit]
        pr = parts.iloc[o[pos[hit]]]
        rows = dict(tab)
        if "phase_shift" not in rows:
            extra = export.ctf_extra(project, pr, project.ancestor(pj, "Extract"), tab["uid"])
            rows["phase_shift"] = extra.get("phase_shift", np.zeros(len(pr)))
        for c in ("x_a", "y_a", "stem", "mic_path", "mic_apix", "mic_ny", "mic_nx", "movie_id"):
            rows[c] = np.asarray(pr[c])
        mc = {}
        from .pipeline import mic_job_of
        mj = mic_job_of(project, pj)
        if mj is not None:
            for r in project.micrographs(mj).itertuples():
                mc[r.stem] = (r.defocus_u, r.defocus_v)
        rows["mic_du"] = np.array([mc.get(st, (np.nan, np.nan))[0] for st in rows["stem"]], np.float64)
        rows["mic_dv"] = np.array([mc.get(st, (np.nan, np.nan))[1] for st in rows["stem"]], np.float64)
        for c in ("defocus_u", "defocus_v", "defocus_angle"):
            if c not in rows:
                rows[c] = np.asarray(pr[c], np.float64)
    # Mixed tables written by older jobs can carry NaN for a plain exposure.
    ph = rows["phase_shift"]
    rows["phase_shift"] = np.where(np.isfinite(ph), ph, 0.)
    rows["cls"] = cls
    rows["own_defocus"] = own_df
    return rows, pj


def spa_instances(project: Project, t: dict, s, rng) -> dict:
    """{micrograph stem: dict(xyz (n, 3) Å, M (n, 3, 3), uid, score, half, cls, depth_a, pick (n, 2), shift (n, 2),
    ctf (n, 4: defocus U, V, angle, phase shift), path, apix, ny, nx)} of one type, and the particle job (key "_job")."""
    from .tomo_pick import matrices
    r, pj = _rows(project, t, s)
    n = len(r["uid"])
    M = matrices(np.c_[r["rot"], r["tilt"], r["psi"]]) if n else np.zeros((0, 3, 3))
    sh = np.c_[r.get("shift_x_a", np.zeros(n)), r.get("shift_y_a", np.zeros(n))].astype(np.float64)
    pick = np.c_[r["x_a"], r["y_a"]].astype(np.float64)
    df = 0.5 * (np.asarray(r["defocus_u"], np.float64) + np.asarray(r["defocus_v"], np.float64))
    score = np.asarray(r.get("fit", r.get("maxprob", r.get("score", np.full(n, np.nan)))), np.float64)
    # half sets as 1 / 2 (RELION's rlnRandomSubset, the tomography tables' subset, the page's two colours); 0: not known.
    # The particle tables hold 0 / 1, which drew both halves in the first colour
    half = np.asarray(r["half"], np.int32) % 2 + 1 if "half" in r else np.zeros(n, np.int32)
    ctf = np.c_[r["defocus_u"], r["defocus_v"], r["defocus_angle"], r["phase_shift"]].astype(np.float64)
    stems = np.asarray(r["stem"]).astype(str)
    from .placemol import series_rule
    rule, want = series_rule(s.series)
    want = want if rule == "names" else None
    out = {}
    for st in np.unique(stems):
        if want and st not in want:
            continue
        idx = np.flatnonzero(stems == st)
        if s.max_per_unit and len(idx) > s.max_per_unit:
            idx = np.sort(rng.choice(idx, int(s.max_per_unit), replace=False))
        z = -(df[idx] - np.median(df[idx])) if r["own_defocus"] else np.zeros(len(idx))
        out[st] = dict(xyz=np.c_[pick[idx] + sh[idx], z], M=M[idx], uid=np.asarray(r["uid"], np.int64)[idx],
                       score=score[idx], half=half[idx], cls=np.asarray(r["cls"], np.int32)[idx], depth_a=z,
                       pick=pick[idx], shift=sh[idx],
                       ctf=ctf[idx],
                       path=str(r["mic_path"][idx[0]]), apix=float(r["mic_apix"][idx[0]]),
                       ny=int(r["mic_ny"][idx[0]]), nx=int(r["mic_nx"][idx[0]]), movie=int(r["movie_id"][idx[0]]))
    return out, pj


def micrograph_units(project: Project, per: dict) -> dict:
    """{stem: dict(name, kind 'micrograph', path, apix, shape [1, ny, nx], origin_a [0, 0, 0])} of the micrographs the
    copies are on (a micrograph is a plane of one voxel at z = 0 in the scene)."""
    out = {}
    for st, d in per.items():
        out[st] = dict(name=st, kind="micrograph", path=d["path"], apix=d["apix"], shape=[1, d["ny"], d["nx"]],
                       origin_a=[0.0, 0.0, 0.0], movie=d["movie"])
    return out


# ------------------------------------------------------------------------------------------------ images
# Every image operation runs in torch on one device (`device`: the job's GPU when it was given one, else the CPU):
# the map's padded spectrum is built once per map and pixel size (Projector), each micrograph read and Fourier-cropped
# once per job (Micrographs), the controls of the check reuse the projections at the poses. a beta-gal Sieve on the
# CPU (24 micrographs, 2,857 copies): 156 s before (project_map rebuilt the map's spectrum per call: 164 calls x 0.45 s;
# every micrograph read and cropped twice), numbers after in the job's log and the commit.
class Clock:
    """Seconds and counts per stage of the image work (read, crop, project, ctf, band, write ...): a job's log line
    and the numbers its summary keeps (`spa_time`)."""

    def __init__(self, dev="cpu"):
        self.t: dict = {}
        self.n: dict = {}
        self.dev = dev

    def add(self, k: str, t0: float, n: int = 1):
        if self.dev != "cpu":
            from . import gpu
            gpu.synchronize(self.dev)
        self.t[k] = self.t.get(k, 0.0) + time.perf_counter() - t0
        self.n[k] = self.n.get(k, 0) + n

    def summary(self) -> dict:
        return {k: dict(s=round(v, 2), n=self.n.get(k, 0)) for k, v in self.t.items()}

    def line(self) -> str:
        return ", ".join(f"{k} {v:.1f} s ({self.n.get(k, 0):,})" for k, v in self.t.items())


CLOCK = Clock()             # the current job's (run_place_molecules makes a new one)


def device():
    """The job's device: its GPU when the queue gave it one (gpus setting), else the CPU."""
    from . import gpu
    return gpu.default() if gpu.available() else "cpu"


def _band(shape, apix_yx, band=BAND_A, soft: float = 0.15, dev=None):
    """A soft band-pass on an rfft2 grid (ny, nx // 2 + 1) between band[1] and band[0] Å (a torch tensor on dev, or
    numpy when dev is None)."""
    ny, nx = shape
    fy = np.fft.fftfreq(ny, d=apix_yx[0])[:, None]
    fx = np.fft.rfftfreq(nx, d=apix_yx[1])[None, :]
    k = np.sqrt(fy ** 2 + fx ** 2)
    lo, hi = 1.0 / band[1], 1.0 / band[0]
    up = 0.5 * (1 + np.tanh((k - lo) / (soft * lo)))
    dn = 0.5 * (1 - np.tanh((k - hi) / (soft * hi)))
    out = (up * dn).astype(np.float32)
    if dev is None:
        return out
    import torch
    return torch.from_numpy(out).to(dev)


def bandpass(img, apix_yx, band=BAND_A, dev="cpu") -> np.ndarray:
    import torch
    x = torch.as_tensor(np.asarray(img, np.float32)).to(dev)
    F = torch.fft.rfft2(x)
    return torch.fft.irfft2(F * _band(x.shape, apix_yx, band, dev=dev), s=x.shape).cpu().numpy()


def resized(img: np.ndarray, apix: float, w: float, dev="cpu") -> tuple:
    """A micrograph Fourier-cropped to about w Å per pixel: (image, (apix_y, apix_x))."""
    import torch
    ny, nx = img.shape
    if w <= apix * 1.0001:
        return np.asarray(img, np.float32), (apix, apix)
    my, mx = 2 * int(round(ny * apix / w / 2)), 2 * int(round(nx * apix / w / 2))
    F = torch.fft.rfft2(torch.as_tensor(np.asarray(img, np.float32)).to(dev))
    G = torch.zeros((my, mx // 2 + 1), dtype=torch.complex64, device=dev)
    h = my // 2
    G[:h] = F[:h, :mx // 2 + 1]
    G[my - h:] = F[ny - h:, :mx // 2 + 1]
    out = torch.fft.irfft2(G, s=(my, mx)) * ((my * mx) / (ny * nx))
    return out.cpu().numpy().astype(np.float32), (ny * apix / my, nx * apix / mx)


def read_mic(project: Project, path: str) -> np.ndarray:
    from .maputil import read_micrograph
    return read_micrograph(project.abs(path), np.float32)


class Micrographs:
    """Micrographs at a working pixel size, each read and cropped once per job (the check and the residuals share
    them); at most max_bytes kept."""

    def __init__(self, project: Project, dev="cpu", max_bytes: float = 3e9):
        self.project, self.dev, self.max_bytes, self._c = project, dev, max_bytes, {}
        self._ahead: dict = {}
        self._pool = None
        self._raw_bytes = 64e6

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def prefetch(self, items: list, threads: int = 4):
        """Read these (path, apix, w) micrographs ahead on threads (a network file system: reads overlap the work);
        get() takes them, the first one at once."""
        from concurrent.futures import ThreadPoolExecutor
        todo = [(p, a, w) for p, a, w in items if (p, round(w, 4)) not in self._c and p not in self._ahead]
        if not todo:
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(threads)
        lim = max(1, int(self.max_bytes // max(self._raw_bytes, 1)))   # (raw files in flight within the budget)
        for p, a, w in todo[:lim]:
            self._ahead[p] = self._pool.submit(read_mic, self.project, p)

    def get(self, path: str, apix: float, w: float) -> tuple:
        key = (path, round(w, 4))
        if key not in self._c:
            t0 = time.perf_counter()
            f = self._ahead.pop(path, None)
            m = f.result() if f is not None else read_mic(self.project, path)
            self._raw_bytes = max(self._raw_bytes, m.nbytes)
            CLOCK.add("read micrographs (waited)", t0)
            t0 = time.perf_counter()
            out = resized(m, apix, w, self.dev)
            CLOCK.add("crop micrographs", t0)
            while self._c and sum(v[0].nbytes for v in self._c.values()) + out[0].nbytes > self.max_bytes:
                self._c.pop(next(iter(self._c)))
            self._c[key] = out
        return self._c[key]


def contrast_sign(project: Project, pj) -> float:
    """The sign of a particle in its micrograph against the engine's CTF x projection: the engine's CTF modulates
    white-protein images (Extract inverts dark particles: picking.extract), so a cryo-EM micrograph (dark protein) is
    -CTF P and a negative stain one (`dark` off) +CTF P. Measured on beta-gal (a CtfRefine, 174 particles): r of
    +CTF P with the micrograph -0.143 at the poses, controls -0.03 to 0.00."""
    j = project.job(pj)
    ex = j if j.type == "Extract" else project.ancestor(j, "Extract")
    src = ex if ex is not None else j
    dark = src.params.get("dark", True)
    return -1.0 if (dark is True or dark in ("pick", "yes", 1, "1", "true")) else 1.0


class Projector:
    """CTF-modulated projections of one map at a working pixel size w: images (k, b, b) of x = X + A r for poses A,
    sub-pixel offsets (Å) and per-particle defocus (U, V, angle), centred on pixel b // 2, times `sign` (the particles'
    contrast in the micrograph: contrast_sign). The map's padded spectrum (abinitio.Volume, gridding-corrected; one
    without the correction for orientations on the grid, as volproj.project_map) is made once, on `dev`."""

    def __init__(self, vol: np.ndarray, apix_m: float, w: float, optics, sign: float = -1.0, dev="cpu"):
        from .jobs import map_to_box
        n = vol.shape[0]
        self.b = b = 2 * int(round(n * apix_m / w / 2))
        self.w, self.optics, self.sign, self.dev = w, optics, float(sign), dev
        self.vol = map_to_box(vol, apix_m, b, w).float().to(dev)
        self._V: dict = {}
        from .engine import freqs
        self.fy, self.fx = freqs(b, dev)

    def _volume(self, gc: bool):
        if gc not in self._V:
            from .abinitio import Volume
            from .volproj import _pad_for
            V = Volume(self.b, self.dev, pad=_pad_for(self.b, self.dev), grid_correct=gc)
            V.set_real(self.vol)
            self._V[gc] = V
        return self._V[gc]

    def raw(self, M: np.ndarray):
        """Projections (k, b, b) at rotations M, a torch tensor on the device (no CTF, no shift)."""
        import torch
        from .volproj import on_grid
        b = self.b
        M = np.asarray(M, np.float32)
        out = torch.empty((len(M), b, b), dtype=torch.float32, device=self.dev)
        if not len(M):
            return out
        t0 = time.perf_counter()
        if not self._V:
            self._volume(False)
            CLOCK.add("map spectra", t0)
            t0 = time.perf_counter()
        A = torch.as_tensor(M)
        grid = on_grid(M)
        for gc in (False, True):                           # (on-grid orientations without the gridding correction)
            idx = np.flatnonzero(grid != gc)
            for i in range(0, len(idx), 512):
                sel = torch.as_tensor(idx[i:i + 512], device=self.dev)
                P = self._volume(gc).project(A[idx[i:i + 512]].to(self.dev))
                out[sel] = torch.fft.irfft2(P, s=(b, b), norm="forward")
        CLOCK.add("projections", t0, len(M))
        return out

    def modulate(self, imgs, off_a: np.ndarray, ctf: np.ndarray, flip_y: bool = False) -> np.ndarray:
        """raw() images x the particles' CTF, moved by off_a (Å), times the sign: numpy (k, b, b)."""
        import torch
        from .engine import ctf_2d
        b, w, fy, fx = self.b, self.w, self.fy, self.fx
        out = np.empty((len(imgs), b, b), np.float32)
        t0 = time.perf_counter()
        if flip_y:                                     # (the control: the image's y axis reversed)
            imgs = torch.flip(imgs, (1,)) if b % 2 else torch.roll(torch.flip(imgs, (1,)), 1, 1)
        for i in range(0, len(imgs), 512):
            sl = slice(i, i + 512)
            F = torch.fft.rfft2(imgs[sl], norm="forward")
            c = np.asarray(ctf[sl], np.float64)
            p = torch.tensor(np.c_[c, np.zeros((len(c), 5 - c.shape[1])), np.ones(len(c))],
                             dtype=torch.float32, device=self.dev)
            F = F * ctf_2d(p, self.optics, fy, fx, b * w)
            t = torch.as_tensor(np.asarray(off_a[sl], np.float32) / w, device=self.dev)
            F = F * torch.exp(-2j * math.pi / b * (fx[None, None, :] * t[:, 0, None, None]
                                                    + fy[None, :, None] * t[:, 1, None, None]))
            out[sl] = (self.sign * torch.fft.irfft2(F, s=(b, b), norm="forward")).cpu().numpy()
        CLOCK.add("CTF and shifts", t0, len(imgs))
        return out

    def images(self, M: np.ndarray, off_a: np.ndarray, ctf: np.ndarray, flip_y: bool = False) -> np.ndarray:
        return self.modulate(self.raw(M), off_a, ctf, flip_y)


def _patches(img: np.ndarray, centres_px: np.ndarray, b: int) -> tuple:
    """Boxes (k, b, b) of img around the nearest pixels to centres (x, y px), their sub-pixel remainders (px) and
    which boxes lie inside the image."""
    ny, nx = img.shape
    ic = np.round(centres_px).astype(int)
    lo = ic - b // 2
    ok = (lo[:, 0] >= 0) & (lo[:, 1] >= 0) & (lo[:, 0] + b <= nx) & (lo[:, 1] + b <= ny)
    out = np.zeros((len(ic), b, b), np.float32)
    for i in np.flatnonzero(ok):
        out[i] = img[lo[i, 1]:lo[i, 1] + b, lo[i, 0]:lo[i, 0] + b]
    return out, centres_px - ic, ok


def _corr(a: np.ndarray, m: np.ndarray, circ: np.ndarray) -> np.ndarray:
    av = a[:, circ]
    mv = m[:, circ]
    av = av - av.mean(1, keepdims=True)
    mv = mv - mv.mean(1, keepdims=True)
    return (av * mv).sum(1) / np.maximum(np.sqrt((av ** 2).sum(1)) * np.sqrt((mv ** 2).sum(1)), 1e-20)


def _band_stack(x: np.ndarray, w: float, dev="cpu") -> np.ndarray:
    import torch
    b = x.shape[-1]
    t = torch.as_tensor(np.asarray(x, np.float32)).to(dev)
    return torch.fft.irfft2(torch.fft.rfft2(t) * _band((b, b), (w, w), dev=dev)[None], s=(b, b)).cpu().numpy()


def _work_apix(apix: float, setting: float = 0.0) -> float:
    return max(float(apix), float(setting) if setting else WORK_APIX)


def _map_of(t: dict):
    from .maputil import read_mrc
    v, a = read_mrc(t["map"])
    return np.asarray(v, np.float32), float(a)


def spa_check(project: Project, types: list, insts: dict, units: dict, optics, rng, log=print,
              n_check: int = CHECK_N, w_set: float = 0.0, signs: dict | None = None, mics: Micrographs | None = None,
              dev=None) -> dict:
    """Per type: r of the projections at the poses with the micrograph, and of the controls (module docstring). The
    projections at the poses serve three of them (the shift negated: the same image moved by the other sub-pixel
    remainder; mirrored: flipped)."""
    out = {}
    dev = dev if dev is not None else device()
    mics = mics or Micrographs(project, dev)
    from scipy.spatial.transform import Rotation
    for t in types:
        k = t["key"]
        rows = [(u, i) for u in insts if k in insts[u] for i in range(len(insts[u][k]["xyz"]))]
        if not rows:
            continue
        pick = rng.choice(len(rows), min(n_check, len(rows)), replace=False)
        by_unit: dict = {}
        for p in pick:
            u, i = rows[p]
            by_unit.setdefault(u, []).append(i)
        v, apix_m = _map_of(t)
        res = {c: [] for c in ("pose", "shift_negated", "mirrored_y", "transposed", "hand_flipped", "random_rotation")}
        projs, projs_hand = {}, {}
        shift_max = 0.0
        mics.prefetch([(units[u]["path"], units[u]["apix"], _work_apix(units[u]["apix"], w_set)) for u in by_unit])
        for u, idx in by_unit.items():
            d = insts[u][k]
            w = _work_apix(units[u]["apix"], w_set)
            key = round(w, 4)
            if key not in projs:
                sg = (signs or {}).get(k, -1.0)
                projs[key] = Projector(v, apix_m, w, optics, sg, dev)
                projs_hand[key] = Projector(v[::-1].copy(), apix_m, w, optics, sg, dev)
            pr, ph = projs[key], projs_hand[key]
            b = pr.b
            mic, (wy, wx) = mics.get(units[u]["path"], units[u]["apix"], w)
            idx = np.asarray(idx)
            X, M, sh, ctf = d["xyz"][idx], d["M"][idx], d["shift"][idx], d["ctf"][idx]
            shift_max = max(shift_max, float(np.abs(sh).max()) if len(sh) else 0.0)
            yy, xx = np.mgrid[:b, :b] - b // 2
            circ = (xx ** 2 + yy ** 2) <= (0.5 * b - 1) ** 2

            def at(centres_a, raw, proj=pr, flip=False):
                cpx = np.c_[centres_a[:, 0] / wx, centres_a[:, 1] / wy]
                pt, frac, ok = _patches(mic, cpx, b)
                m = proj.modulate(raw, np.c_[frac[:, 0] * wx, frac[:, 1] * wy], ctf, flip_y=flip)
                t0 = time.perf_counter()
                r = _corr(_band_stack(pt, w, dev), _band_stack(m, w, dev), circ)
                CLOCK.add("check correlations", t0, len(m))
                r[~ok] = np.nan
                return r
            raw = pr.raw(M)
            res["pose"].append(at(X, raw))
            res["shift_negated"].append(at(X - 2 * np.c_[sh, np.zeros(len(sh))], raw))
            res["mirrored_y"].append(at(X, raw, flip=True))
            del raw
            res["transposed"].append(at(X, pr.raw(np.transpose(M, (0, 2, 1)))))
            res["hand_flipped"].append(at(X, ph.raw(M), proj=ph))
            res["random_rotation"].append(at(X, pr.raw(Rotation.random(len(X), random_state=int(rng.integers(1 << 31)))
                                                         .as_matrix())))
        r = {c: np.concatenate(x) for c, x in res.items()}
        r = {c: x[np.isfinite(x)] for c, x in r.items()}
        if shift_max < 0.5:            # no shifts (template-matching picks): negating them is the pose itself
            r.pop("shift_negated")
        a, b0 = r["pose"], r["random_rotation"]
        if not len(a) or not len(b0):
            continue
        z = float((a.mean() - b0.mean()) / max(b0.std(), 1e-9))
        med = {c: round(float(np.median(x)), 4) for c, x in r.items() if len(x)}
        best_ctrl = max((c for c in med if c != "pose"), key=lambda c: med[c])
        out[k] = dict(n=int(len(a)), r_pose=med["pose"], r_random_rotation=med["random_rotation"],
                      controls={c: med[c] for c in med if c != "pose"}, z=round(z, 2),
                      above_random95=round(float((a > np.percentile(b0, 95)).mean()), 3),
                      verdict="placed" if (z >= 2 and med["pose"] > med[best_ctrl]) else
                      "not better than the controls",
                      hist=dict(pose=np.histogram(a, 30, (-0.2, 0.4))[0].tolist(),
                                rotation=np.histogram(b0, 30, (-0.2, 0.4))[0].tolist(), range=[-0.2, 0.4]))
        log(f"[place] {t['label']}: r of the projections with the micrographs at the poses {med['pose']:.3f}; "
            + ", ".join(f"{c.replace('_', ' ')} {med[c]:.3f}" for c in med if c != "pose")
            + f"; z {z:.1f} ({len(a)} particles)")
    return out


# ------------------------------------------------------------------------------------------------ residuals
def _disk_power(img_b: np.ndarray, centres_px: np.ndarray, r_px: float) -> np.ndarray:
    ny, nx = img_b.shape
    h = int(math.ceil(r_px))
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    disk = xx ** 2 + yy ** 2 <= r_px ** 2
    out = np.full(len(centres_px), np.nan)
    for i, (x, y) in enumerate(np.round(centres_px).astype(int)):
        if x - h < 0 or y - h < 0 or x + h + 1 > nx or y + h + 1 > ny:
            continue
        out[i] = float((img_b[y - h:y + h + 1, x - h:x + h + 1][disk] ** 2).mean())
    return out


def residuals(project: Project, job, types: list, insts: dict, units: dict, meshes: dict, optics, rng,
              pick_rows: dict, max_mics: int = RESIDUAL_MAX, w_set: float = 0.0, signs: dict | None = None,
              log=print, mics: Micrographs | None = None, dev=None) -> dict:
    """Residual micrographs and their two checks (module docstring). pick_rows: {stem: (n, 2) Å} every pick of the
    particle jobs on that micrograph (placed or not)."""
    from .maputil import write_mrc
    dev = dev if dev is not None else device()
    mics = mics or Micrographs(project, dev)
    rdir = os.path.join(job.data_path, "residual")
    os.makedirs(rdir, exist_ok=True)
    counts = sorted(((sum(len(insts[u][k]["xyz"]) for k in insts[u]), u) for u in insts if u in units), reverse=True)
    chosen = [u for _, u in counts[:max(0, int(max_mics))]]
    projs: dict = {}
    maps = {t["key"]: _map_of(t) for t in types}
    stats = dict(placed=[], random=[], missed=[])
    per = []
    from concurrent.futures import ThreadPoolExecutor
    writer, writes = ThreadPoolExecutor(2), []          # (residual files written while the next one is made)
    try:
        mics.prefetch([(units[u]["path"], units[u]["apix"], _work_apix(units[u]["apix"], w_set)) for u in chosen])
        for u in chosen:
            t1 = time.time()
            U = units[u]
            w = _work_apix(U["apix"], w_set)
            mic, (wy, wx) = mics.get(U["path"], U["apix"], w)
            model = np.zeros_like(mic)
            placed_xy = []
            rad = []
            n_fit = 0
            for t in types:
                k = t["key"]
                d = insts[u].get(k)
                if d is None or not len(d["xyz"]):
                    continue
                pk = (k, round(w, 4))
                if pk not in projs:
                    projs[pk] = Projector(*maps[k], w, optics, (signs or {}).get(k, -1.0), dev)
                pr = projs[pk]
                b = pr.b
                X = d["xyz"]
                cpx = np.c_[X[:, 0] / wx, X[:, 1] / wy]
                pt, frac, ok = _patches(mic, cpx, b)
                m = pr.images(d["M"], np.c_[frac[:, 0] * wx, frac[:, 1] * wy], d["ctf"])
                t0 = time.perf_counter()
                pb, mb = _band_stack(pt, w, dev), _band_stack(m, w, dev)
                a = (pb * mb).sum((1, 2)) / np.maximum((mb * mb).sum((1, 2)), 1e-20)
                a = np.where(ok, np.clip(a, 0, None), 0.0)
                d["residual_scale"] = a
                ic = np.round(cpx).astype(int) - b // 2
                for i in np.flatnonzero(ok):
                    model[ic[i, 1]:ic[i, 1] + b, ic[i, 0]:ic[i, 0] + b] += a[i] * m[i]
                CLOCK.add("residual fit and subtraction", t0, len(m))
                n_fit += int(ok.sum())
                placed_xy.append(X[:, :2])
                rad.append(meshes[k]["radius_a"])
            if not placed_xy:
                continue
            res = mic - model
            writes.append(writer.submit(write_mrc, os.path.join(rdir, f"{u}.mrc"), res, w))
            t0 = time.perf_counter()
            # the checks: band-passed power in a disk at placed particles, at random positions away from every pick, at
            # picks not placed
            pxy = np.concatenate(placed_xy)
            R = float(np.median(rad))
            allp = pick_rows.get(u, np.zeros((0, 2)))
            mb_, rb_ = bandpass(mic, (wy, wx), POWER_BAND_A, dev), bandpass(res, (wy, wx), POWER_BAND_A, dev)
            rp = R / w
            from scipy.spatial import cKDTree
            tp = cKDTree(pxy)
            miss = allp[tp.query(allp)[0] > R] if len(allp) else np.zeros((0, 2))
            both = np.concatenate([pxy, allp]) if len(allp) else pxy
            tb = cKDTree(both)
            ext = np.array([mic.shape[1] * wx, mic.shape[0] * wy])
            cand = R + rng.uniform(0, 1, (4000, 2)) * (ext - 2 * R)
            cand = cand[tb.query(cand)[0] > 2 * R][:max(200, len(pxy))]
            scale = np.array([1 / wx, 1 / wy])
            for name, pts in (("placed", pxy), ("random", cand), ("missed", miss)):
                if not len(pts):
                    continue
                p0 = _disk_power(mb_, pts * scale, rp)
                p1 = _disk_power(rb_, pts * scale, rp)
                ok = np.isfinite(p0) & np.isfinite(p1)
                stats[name].append(np.c_[p0[ok], p1[ok]])
            CLOCK.add("residual power checks", t0)
            per.append(dict(name=u, particles=n_fit, missed=int(len(miss)), seconds=round(time.time() - t1, 1)))
            log(f"[place] {u}: residual of {n_fit} particles, {len(miss)} picks not placed ({time.time() - t1:.1f} s)")
    except BaseException:                             # (an error - out of GPU memory - ends the writers too)
        writer.shutdown(wait=True, cancel_futures=True)
        raise
    t0 = time.perf_counter()
    for f in writes:
        f.result()
    writer.shutdown()
    CLOCK.add("write residuals (waited)", t0, len(writes))
    out = dict(micrographs=per, apix=round(_work_apix(next(iter(units.values()))["apix"], w_set), 4) if units else None,
               band_a=list(POWER_BAND_A))
    agg = {k: np.concatenate(v) if v else np.zeros((0, 2)) for k, v in stats.items()}
    rnd = agg["random"]
    if len(rnd) < 50:                                   # (dense picks leave no room away from every pick)
        out["note"] = f"{len(rnd)} random positions away from every pick: too few to compare powers"
        log(f"[place] residual power not compared: {out['note']}")
    else:
        base0, base1 = float(np.median(rnd[:, 0])), float(np.median(rnd[:, 1]))
        for k, a in agg.items():
            if not len(a):
                continue
            out[k] = dict(n=int(len(a)), power_micrograph=round(float(np.median(a[:, 0])) / base0, 3),
                          power_residual=round(float(np.median(a[:, 1])) / base1, 3),
                          ratio=round(float(np.median(a[:, 1] / np.maximum(a[:, 0], 1e-30))), 3))
        log("[place] residual power (band " + f"{POWER_BAND_A[0]:g}-{POWER_BAND_A[1]:g} Å, relative to random positions; "
            "micrograph -> residual): " + "; ".join(
                f"{k} {out[k]['power_micrograph']:.2f} -> {out[k]['power_residual']:.2f} (ratio {out[k]['ratio']:.2f}, "
                f"{out[k]['n']})" for k in ("placed", "missed", "random") if k in out))
    return out


def pick_positions(project: Project, pjobs: list, stems: set) -> dict:
    """{stem: (n, 2) Å} every particle of the particle jobs (their picks), for the residual check. A TemplateMatch job
    (poses at its picks, no images: Project.particles has no rows for it): every candidate of its picks table, kept or
    not - the random controls keep away from all of them, and those not placed count as missed."""
    out: dict = {}
    for pj in pjobs:
        try:
            if pj.type == "TemplateMatch":
                z = project.table(pj, "picks").read(["x_a", "y_a"])
                mv = project.movies()[["id", "stem"]]
                stem = dict(zip(mv["id"].astype(np.int64), mv["stem"]))
                p = pd.DataFrame(dict(x_a=z["x_a"], y_a=z["y_a"],
                                      stem=[stem.get(int(m), "") for m in np.asarray(z["movie"], np.int64)]))
            else:
                p = project.particles(pj, columns=["uid", "x_a", "y_a"])
        except Exception:                                # (other pick tables: not checked)
            continue
        for st, g in p.groupby("stem"):
            if st in stems:
                out.setdefault(st, []).append(np.c_[g["x_a"], g["y_a"]].astype(np.float64))
    return {k: np.unique(np.concatenate(v), axis=0) for k, v in out.items()}


# ------------------------------------------------------------------------------------------------ the page
def payload(project: Project, path: str, unit_apix: float, size: int = DISPLAY_PX, lowpass_a: float = 0.0,
            cache_dir: str | None = None) -> bytes:
    """A micrograph (or a residual) for the 3D viewer: a plane of one voxel (volume.js header as tomoview.payload3d),
    binned to <= size pixels on the long side, inverted (dense matter bright), smoothed by one shown pixel (or to
    lowpass_a); crop_size in the unit's pixels (unit_apix), so a residual at another pixel size lands on the same
    place, and crop_start z centred on 0 (the plane at z = 0 of the scene)."""
    from scipy import ndimage
    import mrcfile
    from .maputil import read_micrograph
    p = project.abs(path)
    size = int(min(max(size, 256), 4096))
    cache = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        import hashlib
        tag = os.path.splitext(os.path.basename(p))[0] + "_" + hashlib.sha1(p.encode()).hexdigest()[:8]
        cache = os.path.join(cache_dir, f"{tag}.{size}_{int(lowpass_a)}.bin")
        if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(p):
            with open(cache, "rb") as fh:
                return fh.read()
    v = read_micrograph(p, np.float32)              # file order, as read_mic and every reader of micrographs
    with mrcfile.open(p, header_only=True, permissive=True) as fh:
        apix = float(fh.voxel_size.x) or 1.0
    f = max(1, math.ceil(max(v.shape) / size))
    sh = [n // f for n in v.shape]
    a = v[:sh[0] * f, :sh[1] * f].reshape(sh[0], f, sh[1], f).mean((1, 3))
    a = -a
    ap = float(apix) * f
    sig = max(1.0, (lowpass_a / ap / 2.355) if lowpass_a else 1.0)
    a = ndimage.gaussian_filter(a, sig)
    lo, hi = (float(x) for x in np.percentile(a, [0.5, 99.9]))
    q = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    data = (q * 255).astype(np.uint8)[None]
    k = ap / float(unit_apix)                          # shown pixel in the unit's pixels
    p50, p99, p995 = (float(x) for x in np.percentile(q, [50, 99, 99.5]))
    level = lo + (p50 + 0.62 * (p99 - p50)) * (hi - lo)
    hd = dict(shape=list(data.shape), apix=ap, apix_file=float(unit_apix), box=int(max(sh) * k),
              crop=float(max(sh) * k), crop_start=[0.5 - k / 2, 0, 0], crop_size=[k, sh[0] * k, sh[1] * k],
              min=lo, max=hi, level=level, levels={"clean": level, "1%": lo + p99 * (hi - lo), "0.5%": lo + p995 * (hi - lo)},
              name=os.path.basename(p), dust=False, smooth_a=round(sig * ap * 2.355, 1), extent=1.0, tomogram=True,
              micrograph=True)
    h = json.dumps(hd).encode()
    out = struct.pack("<I", len(h)) + h + data.tobytes(order="C")
    if cache:
        with open(cache + ".tmp", "wb") as fh:
            fh.write(out)
        pathmap.replace(cache + ".tmp", cache)
    return out


def write_star(path: str, unit: dict, rows: list):
    """RELION particles of one micrograph: rlnMicrographName, rlnCoordinateX / Y at the particle centre (pick + shift,
    pixels), rlnCoordinateZ the depth (pixels), the angles of A, origins 0."""
    from .star import _token                 # (a name with a space in quotes, as star.write_star)
    from .tomo_pick import euler
    cols = ["rlnMicrographName", "rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ", "rlnAngleRot", "rlnAngleTilt",
            "rlnAnglePsi", "rlnOriginXAngst", "rlnOriginYAngst", "rlnClassNumber", "rlnImageName",
            "rlnLogLikeliContribution"]
    lines = ["", "# Celeris PlaceMolecules: particles at their centres on the micrograph (pick + shift), depth as z",
             "", "data_particles", "", "loop_"] + [f"_{c} #{i + 1}" for i, c in enumerate(cols)]
    ap = unit["apix"]
    for tnum, d, tname in rows:
        if not len(d["xyz"]):
            continue
        ang = euler(d["M"])
        px = d["xyz"] / ap
        for i in range(len(px)):
            sc = d["score"][i]
            img = _token(f"{tname}/{int(d['uid'][i])}")
            lines.append(f"{_token(unit['path'])} {px[i, 0]:.2f} {px[i, 1]:.2f} {px[i, 2]:.2f} {ang[i, 0]:.3f} "
                         f"{ang[i, 1]:.3f} {ang[i, 2]:.3f} 0 0 {tnum} {img} {(sc if np.isfinite(sc) else 0):.4f}")
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    pathmap.replace(path + ".tmp", path)
