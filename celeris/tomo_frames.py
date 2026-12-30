# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Motion within a tilt (TomoPolish `frame_motion`): the frames of each tilt movie aligned again against the half maps.

A tilt image is the dose-weighted sum of its movie's frames, each moved by one whole-frame shift (TomoMotionCtf;
preprocess.motion_correct with patches 0: tilt movies have little dose per frame and the shifts come from the frames'
own cross-correlation at low resolution). Warp/M (Tegunov et al. 2021, "tilt movie alignment") refines these frames
against the reference: per frame a shift and a smooth field over the image (3 x 3 in space x 3 in time), the particles
fixed at their positions in the tilt image. RELION 5 has no such step (its Polish moves particles between tilts).

Model: in frame f of tilt t a particle at tilt-image pixel (x, y) is displaced by

    d_f(x, y) = u_f + sum_j sum_tau B_j(x, y) T_tau(f) V_j,tau          sum_f d_f = 0

u (F, 2) one shift per frame, V the control values of a natural cubic spline on an n x n grid over the image (B_j:
tomo_warp.field_weights) times one in time over the frames (T_tau: tomo_warp.spline_weights at the frames' times,
centred over the frames). The field is zero-mean over the frames: the tilt's mean position stays the alignment's and
TomoPolish's per-tilt shift / image warp, fitted after it on the new tilt image, carries any change of it.

Fit: each particle cut from every frame (or group of frames) at its position in the tilt image, x_f; against
a w_f m with m its own half map's projection (gold standard, as every TomoPolish fit), w_f = CTF x the dose weight at
the frame's own exposure, and per frame the band's noise 1 / s2 from the particles' power: the Gaussian
log-likelihood 2 a C_f(d) - a^2 P_f with C_f(d) = Re sum_k G_k exp(-2 pi i k.d), G = hw conj(x_f) w_f m / s2 (the
tomo_warp terms, one per frame), one amplitude a per tilt (from the unmoved frames). Each C_f is sampled on a
+-range grid about 0 (tomo_motion.band_surfaces) and read bicubically, so the optimiser cuts nothing again.
u and V by L-BFGS under Gaussian priors (sd sigma_u on u, sigma_v on V) and a wall at the grid's edge.
Models none / shifts (u) / grid (u + V) are fitted on 80 % of the particles and the one the held-out 20 % gain most
on is kept, then fitted on all; nothing changes where neither gains.

Output: every tilt that changed is summed again from its frames (the movie read and aligned as its TomoMotionCtf job
did, the frames shifted by their whole-frame shift minus d_f: preprocess.motion_correct's sums for shifts, its tile
sums `_local_sums` for a field) into the TomoPolish job's own data/NNN/Tilts/<series>/, micrograph, even and odd, and
the job's tilt series names them, so TomoExtract (tilts = this job) and every later job read the new images.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

MODELS = ("none", "shifts", "grid")
MAX_GROUPS = 12                       # frames summed into at most this many groups (EER fractions): one fit each
WALL = 100.0                          # nats / Å^2 beyond 0.9 x the surfaces' range
SIGMA_U = 5.0                         # prior sd of the per-frame shifts (Å): weak, they are well determined
NT_MAX = 3                            # temporal control points of the field (M's 3)


# ------------------------------------------------------------------------------------------------ the movies
def motion_source(project, job, given=0, ts_set=None):
    """The TomoMotionCtf job that made a tilt series' images from its movies: `given` (a job number: TomoPolish
    motion_job), else found up the inputs (tilts first, then tomograms, stacks, picks), else - ts_set given, tilt images
    that came in through an import (a RELION star of this project's TomoMotionCtf output) - the finished TomoMotionCtf
    job of the project whose tilt images are most of ts_set's (the same files); None when there is none."""
    if given not in (None, "", 0, "0"):
        j = project.job(int(given))
        if j.type != "TomoMotionCtf":
            raise ValueError(f"motion_job {int(given)}: {j.name} is a {j.type} job, not a TomoMotionCtf job")
        return j
    found = _motion_up(project, job)
    if found is None and ts_set is not None:
        found = _motion_by_files(project, ts_set)
    return found


ANGLE_TOL_DEG = 0.25    # movie_files: a tilt matched by nominal angle when one tilt of the movies' series is this close
DOSE_TOL = 0.5          # ... and its pre-exposure agrees within this (e/Å^2)


def _realpaths(project, ts_set, kind="micrograph") -> dict:
    """{real path of a tilt's file: (series index, row)} of a tilt-series set."""
    out = {}
    for ts in range(len(ts_set.series)):
        for r, f in zip(ts_set.rows(ts), ts_set.tilt_files(project, ts, kind)):
            if f:
                out[os.path.realpath(f)] = (ts, int(r))
    return out


def _motion_by_files(project, ts_set):
    """The finished TomoMotionCtf job (movies read) whose tilt images are the most of ts_set's, or None."""
    from .tomo_io import TiltSeriesSet
    mine = set(_realpaths(project, ts_set))
    best, n_best = None, 0
    if not mine:
        return None
    for jid in project.jobs("TomoMotionCtf").query("status == 'finished'")["id"]:
        try:
            j = project.job(int(jid))
            if j.params.get("movies_read", True) is False:
                continue
            n = len(mine & set(_realpaths(project, TiltSeriesSet.load(project, j))))
        except Exception:                                       # noqa: BLE001 - an unreadable job: not a candidate
            continue
        if n > n_best:
            best, n_best = j, n
    return best


def movie_files(project, mc, src, log=None) -> dict:
    """{(series index, row) of src: the tilt movie} from TomoMotionCtf job mc's tilt series: each src tilt matched to
    mc's by its image file (the same file); a series whose images are not mc's files (an imported copy: none
    matched by file) or that only a few of them miss (most matched by file), within mc's series of the same name by
    nominal tilt angle (nearest, within ANGLE_TOL_DEG, one-to-one) where the pre-exposure (within DOSE_TOL e/Å^2) and
    the frame count agree too - the same exposure. Never by acquisition order alone; a series with some but under
    half of its tilts matched by file is not completed by angle (a mix of two acquisitions). Tilts not matched are
    left out (their frame motion is not measured)."""
    from .tomo_io import TiltSeriesSet
    ms = TiltSeriesSet.load(project, mc)
    by_file = _realpaths(project, ms)
    names = {str(x.get("name")): i for i, x in enumerate(ms.series)}
    out = {}
    for ts in range(len(src.series)):
        rows = src.rows(ts)
        mics = src.tilt_files(project, ts, "micrograph")
        hit = {int(r): by_file.get(os.path.realpath(f)) if f else None for r, f in zip(rows, mics)}
        n_file = sum(v is not None for v in hit.values())
        mts = names.get(str(src.series[ts].get("name")))
        by_angle = mts is not None and n_file < len(rows) and (n_file == 0 or 2 * n_file >= len(rows))
        if by_angle:
            mrows = ms.rows(mts)
            used = {v[1] for v in hit.values() if v is not None}
            ta, tb = src.column("tilt_deg", ts), ms.column("tilt_deg", mts)
            pa, pb = src.column("pre_exposure", ts), ms.column("pre_exposure", mts)
            fa, fb = src.column("frames", ts, default=0), ms.column("frames", mts, default=0)
            for i, r in enumerate(rows):
                if hit[int(r)] is not None or not np.isfinite(ta[i]):
                    continue
                d = np.abs(tb - ta[i])
                d[[k for k, m in enumerate(mrows) if int(m) in used]] = np.inf
                k = int(np.argmin(d)) if len(d) else -1
                if k < 0 or d[k] > ANGLE_TOL_DEG or np.sum(d <= ANGLE_TOL_DEG) != 1:
                    continue
                if np.isfinite(pa[i]) and np.isfinite(pb[k]) and abs(pa[i] - pb[k]) > DOSE_TOL:
                    continue
                if fa[i] > 0 and fb[k] > 0 and int(fa[i]) != int(fb[k]):
                    continue
                hit[int(r)] = (mts, int(mrows[k]))
                used.add(int(mrows[k]))
        n_miss = sum(v is None for v in hit.values())
        if n_miss and log:
            log(f"[frames] {src.series[ts].get('name')}: {n_miss} of {len(rows)} tilts matched to no movie of "
                f"{mc.name} ({n_file} by file" + (", the rest by nominal angle, dose and frame count)" if by_angle
                                                   else "; not completed by angle)"))
        for r, v in hit.items():
            if v is not None:
                f = ms.file(project, v[0], "movie", v[1])
                if f:
                    out[(ts, r)] = f
    return out


def _motion_up(project, job):
    """The TomoMotionCtf job up a job's inputs (tilts first, then tomograms, stacks, picks), or None."""
    todo = [project.job(job) if not hasattr(job, "params") else job]
    seen = set()
    while todo:
        j = todo.pop()
        if j is None or j.id in seen:
            continue
        seen.add(j.id)
        if j.type == "TomoMotionCtf":
            if j.params.get("movies_read", True) is not False:
                return j
        for key in ("picks", "stacks", "tomograms", "tilts"):           # (popped last first: tilts first)
            v = j.params.get(key)
            if isinstance(v, (int, np.integer)) or (isinstance(v, str) and v.isdigit()):
                try:
                    todo.append(project.job(int(v)))
                except Exception:                               # noqa: BLE001 - a deleted input: not followed
                    pass
    return None


class Movies:
    """A tilt movie read, gain-corrected, binned and aligned as its TomoMotionCtf job did (whole-frame shifts:
    patches 0), with the frames' spectra kept: load(path, apix, dose, pre_dose, kv) -> dict(F (n, ny, nh)
    complex, sh (n, 2) Å, p (Å/px), n, dpf, sum_dw). The next movie is read on a thread while this one is fitted."""

    def __init__(self, project, mc, dev, log=print):
        from concurrent.futures import ThreadPoolExecutor
        self.project, self.mc, self.dev, self.log = project, mc, dev, log
        self.bin = float(mc.params.get("bin", 1.0) or 1.0)
        self.flip = bool(mc.params.get("frames_flipped", mc.params.get("flip_y") in (True, "yes")))
        self.gain_path = mc.params.get("gain") or ""
        self.orient = mc.params.get("gain_orientation")
        self._gain = {}
        self.pool = ThreadPoolExecutor(1)
        self.futs = {}

    def _read(self, path):
        from . import preprocess as pp
        fr = pp.read_movie(path)
        if fr.ndim == 2:
            fr = fr[None]
        return np.ascontiguousarray(fr[:, ::-1]) if self.flip else fr

    def prefetch(self, path):
        if path and path not in self.futs and len(self.futs) < 2:
            self.futs[path] = self.pool.submit(self._read, path)

    def frames(self, path) -> np.ndarray:
        f = self.futs.pop(path, None)
        return f.result() if f is not None else self._read(path)

    def gain(self, fr):
        from . import preprocess as pp
        if not self.gain_path:
            return None
        key = fr.shape[1:]
        if key not in self._gain:
            g = pp.read_gain(self.gain_path)
            if self.orient:
                g = pp.oriented_gain(g, self.orient, key)
            else:
                g = pp.orient_gain(g, fr, log=self.log, model=pp.gain_orient_model(self.mc.params))
            self._gain[key] = pp.keep_gain(g)          # (read-only: frame_defects keeps it on the device, once)
        return self._gain[key]

    def load(self, path, apix, dose, pre_dose, kv) -> dict | None:
        """dose: the tilt's whole exposure (e/Å^2), shared among its frames as TomoMotionCtf did."""
        from . import preprocess as pp
        fr = self.frames(path)
        if len(fr) < 2:
            return None
        dpf = float(dose) / len(fr) if np.isfinite(dose) and dose > 0 else 0.0
        m = pp.motion_correct(fr, self.gain(fr), apix, dpf, bin=self.bin, pre_dose=pre_dose, patches=0,
                              kv=kv, device=self.dev, keep_frames=True,
                              gain_model=pp.gain_defect_model(self.mc.params))
        del fr
        return dict(F=m.frames_ft, sh=torch.as_tensor(m.shifts, dtype=torch.float32, device=self.dev), p=m.apix,
                    n=int(m.frames_ft.shape[0]), dpf=dpf, sum_dw=m.sum_dw)

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def groups_of(n: int, max_groups: int = MAX_GROUPS) -> list:
    """Consecutive frames in at most max_groups groups (index arrays)."""
    return [g for g in np.array_split(np.arange(n), min(n, max_groups)) if len(g)]


def aligned_group(mv: dict, grp, shifts: torch.Tensor | None = None) -> torch.Tensor:
    """The sum of the frames grp (no dose weighting) shifted by shifts (n, 2) Å (default: their whole-frame shifts),
    as an image (ny, nx)."""
    from .preprocess import _grid, _shift_phase
    Fs = mv["F"]
    n, ny, nh = Fs.shape
    nx = 2 * (nh - 1)
    ky, kx = _grid(ny, nx, mv["p"], Fs.device)
    sh = mv["sh"] if shifts is None else shifts
    idx = torch.as_tensor(np.asarray(grp), device=Fs.device)
    acc = (Fs[idx] * _shift_phase(ky, kx, sh[idx, 1], sh[idx, 0])).sum(0)
    return torch.fft.irfft2(acc, s=(ny, nx), norm="forward")


# ------------------------------------------------------------------------------------------------ the model
class FrameField:
    """d (n, G, 2) Å of particles at tilt-image pixels xy (n, 2) in the G frame groups at times tg (G,) (0 .. 1):
    u_g - mean_g u_g + B(xy) Tc(g) V, B the n_s x n_s spatial spline weights, Tc the temporal spline weights centred
    over the groups."""

    def __init__(self, xy, shape, tg, grid: int, dev):
        from .tomo_warp import field_weights, spline_weights
        self.G = len(tg)
        self.grid = max(1, int(grid))
        self.nt = min(NT_MAX, self.G)
        T = spline_weights(np.asarray(tg, np.float64), self.nt)
        self.Tc = torch.as_tensor(T - T.mean(0), dtype=torch.float32, device=dev)            # (G, nt)
        self.W = torch.as_tensor(field_weights(xy, shape, self.grid), dtype=torch.float32, device=dev)   # (n, j)
        self.shape, self.dev = shape, dev

    def disp(self, U, V=None, sel=None) -> torch.Tensor:
        u = U - U.mean(0)
        W = self.W if sel is None else self.W[sel]
        d = u[None].expand(len(W), -1, -1)
        if V is not None:
            d = d + torch.einsum("pj,gt,jtc->pgc", W, self.Tc, V)
        return d

    def at_pixels(self, U, V, xy_px) -> np.ndarray:
        """d (m, G, 2) Å at tilt-image pixels xy_px (m, 2)."""
        from .tomo_warp import field_weights
        W = torch.as_tensor(field_weights(xy_px, self.shape, self.grid), dtype=torch.float32, device=self.dev)
        Ut = torch.as_tensor(np.asarray(U, np.float32), device=self.dev)
        u = Ut - Ut.mean(0)
        d = u[None].expand(len(W), -1, -1)
        if V is not None:
            d = d + torch.einsum("pj,gt,jtc->pgc", W, self.Tc, torch.as_tensor(np.asarray(V, np.float32),
                                                                                device=self.dev))
        return d.cpu().numpy().astype(np.float64)


class FrameTerms:
    """One tilt's surfaces S (n, G, P, P) on offsets g (P,) Å (S(0) = 0), amplitude a, the particles' pixels xy,
    the image shape and the groups' times tg."""

    def __init__(self, S, g, a, xy, shape, tg):
        self.S, self.g, self.a = S, g, float(a)
        self.range_a = float(g[-1])
        self.xy, self.shape, self.tg = np.asarray(xy, np.float64), shape, np.asarray(tg, np.float64)
        self.n, self.G = S.shape[0], S.shape[1]

    def ll(self, d: torch.Tensor, sel: torch.Tensor | None = None) -> torch.Tensor:
        """2 a S(d) per particle (m,) summed over the groups, d (m, G, 2) Å, of the particles sel (None: all)."""
        S = self.S if sel is None else self.S[sel]
        m = S.shape[0]
        q = (d / self.range_a).reshape(-1, 1, 1, 2).to(S.dtype)
        v = F.grid_sample(S.reshape(m * self.G, 1, *S.shape[2:]), q, mode="bicubic", padding_mode="border",
                          align_corners=True).reshape(m, self.G)
        return 2 * self.a * v.float().sum(1)


def _wall(d: torch.Tensor, range_a: float) -> torch.Tensor:
    r = torch.sqrt((d ** 2).sum(-1) + 1e-12)
    return WALL * ((r - 0.9 * range_a).clamp_min(0) ** 2).sum()


def fit_model(tt: FrameTerms, fld: FrameField, model: int, sel: np.ndarray, sigma_v: float, iters: int = 60,
              start: tuple | None = None):
    """(U (G, 2), V (j, nt, 2) or None) of model 1 (shifts) / 2 (grid) maximising the particles sel's
    log-likelihood minus the priors."""
    dev = tt.S.device
    s = torch.as_tensor(np.flatnonzero(sel), device=dev)
    U0 = np.zeros((tt.G, 2)) if start is None else start[0]
    U = torch.tensor(np.asarray(U0, np.float32), device=dev, requires_grad=True)
    params = [U]
    V = None
    if model >= 2:
        V0 = np.zeros((fld.grid ** 2, fld.nt, 2)) if start is None or start[1] is None else start[1]
        V = torch.tensor(np.asarray(V0, np.float32), device=dev, requires_grad=True)
        params.append(V)
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=iters, tolerance_grad=1e-9, tolerance_change=1e-12,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        d = fld.disp(U, V, s)
        f = -tt.ll(d, s).sum() + _wall(d, tt.range_a)
        u = U - U.mean(0)
        f = f + (u ** 2).sum() / (2 * SIGMA_U ** 2)
        if V is not None and sigma_v > 0:
            f = f + (V ** 2).sum() / (2 * sigma_v ** 2)
        f.backward()
        return f
    opt.step(closure)
    U_ = U.detach().cpu().numpy().astype(np.float64)
    V_ = None if V is None else V.detach().cpu().numpy().astype(np.float64)
    return U_, V_


def heldout_gain(tt: FrameTerms, fld: FrameField, U, V, sel: np.ndarray) -> np.ndarray:
    """Per particle of sel the log-likelihood at (U, V) minus at no motion (S(0) = 0)."""
    dev = tt.S.device
    s = torch.as_tensor(np.flatnonzero(sel), device=dev)
    with torch.no_grad():
        d = fld.disp(torch.as_tensor(np.asarray(U, np.float32), device=dev),
                     None if V is None else torch.as_tensor(np.asarray(V, np.float32), device=dev), s)
        return tt.ll(d, s).cpu().numpy().astype(np.float64)


def fit_tilt(tt: FrameTerms, holdout: np.ndarray, grid: int = 3, sigma_v: float = 2.0, min_heldout: int = 5) -> dict:
    """The tilt's frame model: shifts and grid fitted on the particles not held out, the one the held-out particles
    gain most on kept (none if neither gains), refitted on all. Returns dict(model, U, V, gains {model: nats}, z
    {model: z of the per-particle gains}, field: FrameField)."""
    from .tomo_motion import gain_z
    fld = FrameField(tt.xy, tt.shape, tt.tg, grid, tt.S.device)
    n = tt.n
    tr = ~holdout
    use_ho = int(holdout.sum()) >= min_heldout and int(tr.sum()) >= min_heldout
    gains, zs = {}, {}
    if not use_ho:
        return dict(model=0, U=np.zeros((tt.G, 2)), V=None, gains=gains, z=zs, field=fld)
    best, best_gain, fits = 0, 0.0, {}
    for model in ((1, 2) if grid >= 2 and tt.G >= 3 else (1,)):
        start = None if model == 1 else (fits[1][0], None)
        U, V = fit_model(tt, fld, model, tr, sigma_v, start=start)
        fits[model] = (U, V)
        g = heldout_gain(tt, fld, U, V, holdout)
        gains[model], zs[model] = round(float(g.sum()), 2), round(gain_z(g), 2)
        if g.sum() > best_gain:
            best, best_gain = model, float(g.sum())
    if best == 0:
        return dict(model=0, U=np.zeros((tt.G, 2)), V=None, gains=gains, z=zs, field=fld)
    U, V = fit_model(tt, fld, best, np.ones(n, bool), sigma_v, start=fits[best])
    return dict(model=best, U=U, V=V, gains=gains, z=zs, field=fld)


# ------------------------------------------------------------------------------------------------ the terms
def _tick(clock: dict | None, key: str, dev=None):
    """Adds the time since the last tick to clock[key] (after the device's queued work: gpu.synchronize)."""
    if clock is None:
        return
    from . import gpu
    if dev is not None and gpu.is_gpu(dev):
        gpu.synchronize(dev)
    t = time.perf_counter()
    clock[key] = clock.get(key, 0.0) + t - clock.get("_t", t)
    clock["_t"] = t


def tilt_terms(frames, mm, p, op, pre, dpf, groups, n_raw, ctx, xy, shape, g, clock=None) -> FrameTerms:
    """The surfaces of one tilt from its frame groups' band spectra (an iterable of (n, Fb)), the particles' own
    half maps' projections mm (n, Fb), CTF parameters p (n, 6), optics op, the tilt's pre-exposure pre and dose per
    frame dpf; ctx: the band's grids (fy, fx, band, shb, ns, kb, hw, sub, kxb, kyb, box_a)."""
    from .engine import ctf_2d
    from .tomo_ctfrefine import _noise
    from .tomo_extract import dose_weight
    from .tomo_motion import band_surfaces
    c = ctx
    dev = mm.device
    ctf = ctf_2d(p, op, c["fy"], c["fx"], c["box_a"], bfactor=None)[:, c["band"]]
    Ss, c0s, Ps = [], [], []
    _tick(clock, "setup", dev)
    for gi, x in enumerate(frames):
        _tick(clock, "cut", dev)
        f_mid = float(np.mean(groups[gi])) + 0.5
        w = ctf * dose_weight(c["kb"], torch.tensor([pre + f_mid * dpf], device=dev), op.voltage_kv)[0]
        wm = w * mm
        isig = _noise(x, c["shb"], c["ns"]) * c["hw"]
        G = (x.conj() * wm * isig)[:, c["sub"]]
        Ps.append(float((wm.abs() ** 2 * isig)[:, c["sub"]].sum()))
        del x, w, wm
        S, c0 = band_surfaces(G, c["kxb"], c["kyb"], torch.zeros((len(G), 2), device=dev), g)
        Ss.append(S)
        c0s.append(float(c0.sum()))
        del G
        _tick(clock, "surfaces", dev)
    a = float(np.clip(sum(c0s) / max(sum(Ps), 1e-30), 0.05, 5.0))
    tg = np.array([float(np.mean(gr)) / max(n_raw - 1, 1) for gr in groups])
    return FrameTerms(torch.stack(Ss, 1), g, a, xy, shape, tg)


# ------------------------------------------------------------------------------------------------ the new images
def resum(mv: dict, groups, res: dict, pre: float, kv: float, tile: int = 512):
    """The tilt's new dose-weighted sum, even and odd sums (ny, nx) with its frames moved back by the fitted field:
    each frame shifted by its whole-frame shift minus d_f (the field's content displacement)."""
    from . import preprocess as pp
    Fs, sh = mv["F"], mv["sh"]
    n, ny, nh = Fs.shape
    nx = 2 * (nh - 1)
    dev = Fs.device
    gid = np.zeros(n, np.int64)
    for gi, gr in enumerate(groups):
        gid[np.asarray(gr)] = gi
    U = np.asarray(res["U"], np.float64)
    u = U - U.mean(0)
    if res["model"] == 1:                       # one shift per frame: the whole-frame sums, as motion_correct's
        sh2 = sh - torch.as_tensor(u[gid], dtype=torch.float32, device=dev)
        ky, kx = pp._grid(ny, nx, mv["p"], dev)
        kk = torch.sqrt(ky ** 2 + kx ** 2)
        Sw = torch.zeros((ny, nh), dtype=torch.complex64, device=dev)
        He, Ho = torch.zeros_like(Sw), torch.zeros_like(Sw)
        for i in range(0, n, 2):
            Fi = Fs[i:i + 2] * pp._shift_phase(ky, kx, sh2[i:i + 2, 1], sh2[i:i + 2, 0])
            Fw = Fi * pp.dose_weights(n, mv["dpf"], kk, pre, kv, frames=range(i, min(i + 2, n)))
            Sw += Fw.sum(0)
            He += Fw[0::2].sum(0)
            Ho += Fw[1::2].sum(0)
        inv = lambda X: torch.fft.irfft2(X, s=(ny, nx), norm="forward")            # noqa: E731
        return inv(Sw), inv(He), inv(Ho)
    fld = res["field"]
    gidt = torch.as_tensor(gid, device=dev)

    def model(cxy, t):                          # (T, n, 2) Å added to the whole-frame shifts at tile centres
        xy = np.c_[(cxy[:, 0].cpu().numpy() + 1) / 2 * nx, (cxy[:, 1].cpu().numpy() + 1) / 2 * ny]
        d = torch.as_tensor(fld.at_pixels(U, res["V"], xy), dtype=torch.float32, device=dev)   # (T, G, 2)
        return -d[:, gidt]
    R = pp._frames(Fs)
    out = pp._local_sums(R, sh, model, mv["dpf"], mv["p"], tile=tile, pre_dose=pre, kv=kv)
    del R
    return out[1], out[2], out[3]


# ------------------------------------------------------------------------------------------------ the job's step
def polish_frames(project, job, s, S, refs, band, box, bin_, box_a, hi, base, dev, fsc, log=print) -> dict:
    """TomoPolish frame_motion: every tilt with a movie and enough particles refitted frame by frame (fit_tilt) and,
    where a model gains, summed again into this job's data folder; base's files and columns (frame_model: -1 not
    fitted, 0 none, 1 shifts, 2 grid; frame_rms_a; frame_gain) updated. Returns the summary's "frames" entry."""
    from .abinitio import half_plane_weight
    from .engine import freqs, release_cache
    from .tomo_ctfrefine import fit_limit, start_shifts, tilt_particles
    from .tomo_extract import extract_tilt
    from .tomo_motion import offset_grid
    from .tomo_warp import holdout_split
    t0 = time.time()
    src = S.tp.ts_set
    mc = motion_source(project, job.params.get("tilts") or S.extract_job.id, given=getattr(s, "motion_job", 0),
                       ts_set=src)
    if mc is None:
        log(f"[{job.name}] frame motion: no TomoMotionCtf job made these tilt images from movies (name it: "
            f"motion_job) - skipped")
        return dict(skipped="no movies")
    mapped = movie_files(project, mc, src, log=log)
    n_src = len(src.tilts["ts"])
    log(f"[{job.name}] frame motion: {len(mapped)} of {n_src} tilts matched to the movies of {mc.name}")
    fy, fx = freqs(box, dev)
    kk = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    shb = torch.round(kk[band]).long()
    lim = max(hi, fit_limit(fsc, box_a)) if not s.max_res_a else hi
    kb = (kk / box_a)[band]
    sub = kb <= 1.0 / lim
    bh = box // 2 + 1
    ctx = dict(fy=fy, fx=fx, band=band, shb=shb, ns=int(shb.max()) + 1, kb=kb, hw=half_plane_weight(fx, band),
               sub=sub, kxb=(fx[None, :].expand(box, bh)[band] / box_a)[sub],
               kyb=(fy[:, None].expand(box, bh)[band] / box_a)[sub], box_a=box_a)
    step = float(np.clip(lim / 8, 0.2, 0.75))
    g = offset_grid(s.frame_range_a, step, dev)
    hol = holdout_split(S.half.numpy(), s.holdout, seed=1)
    movies = Movies(project, mc, dev, log)
    log(f"[{job.name}] frame motion: tilt movies of {mc.name} (bin {movies.bin:g}"
        + (", y-flipped" if movies.flip else "") + (f", gain {os.path.basename(movies.gain_path)}" if
                                                    movies.gain_path else "")
        + f") aligned again frame by frame against the half maps to {lim:.1f} Å; models none / shifts / grid "
          f"{s.frame_grid}x{s.frame_grid}x{NT_MAX} chosen by {s.holdout:.0%} held-out particles; surfaces "
          f"+-{float(g[-1]):.1f} Å in {float(g[1] - g[0]):.2f} Å steps")
    T = len(base.tilts["ts"])
    model_col = np.full(T, -1, np.int32)
    rms = np.zeros(T)
    gain_col = np.zeros(T)
    dose = np.asarray(src.column("dose", default=np.nan), np.float64)
    pre_all = np.asarray(src.tilts["pre_exposure"], np.float64)
    new_files = {}
    state = {}
    order = []                                    # movies in the order tilt_particles visits them (for read-ahead)
    for ts in np.unique(S.ts):
        rows = (base.geometry(int(ts))[0])
        order += [(int(ts), int(r)) for r in rows]
    pos = {k: i for i, k in enumerate(order)}

    def movie_of(ts, r):
        return mapped.get((int(ts), int(r))) or src.file(project, ts, "movie", r) or base.file(project, ts, "movie", r)

    def cut(ts, r, xy_t, apix, gx, band_):
        path = movie_of(ts, r)
        if not path or not os.path.isfile(path):
            return None
        i = pos.get((ts, r), -1)
        if 0 <= i + 1 < len(order):
            movies.prefetch(movie_of(*order[i + 1]))
        ser = src.series[ts]
        try:
            mv = movies.load(path, float(ser["apix"]), float(dose[r]), pre_all[r], float(ser["kv"]))
        except Exception as e:                                   # noqa: BLE001 - that tilt keeps its image
            log(f"[{job.name}] frame motion: {os.path.basename(path)} not read ({str(e)[:100]}) - tilt kept")
            return None
        if mv is None:
            return None
        mv.pop("sum_dw", None)
        fr_n = mv["n"]
        with __import__("mrcfile").open(src.file(project, ts, "micrograph", r), header_only=True,
                                        permissive=True) as m_:
            shape = (int(m_.header.ny), int(m_.header.nx))
        ny, nx = mv["F"].shape[1], 2 * (mv["F"].shape[2] - 1)
        if (ny, nx) != shape or abs(mv["p"] - apix) > 1e-3 * apix:
            log(f"[{job.name}] frame motion: {os.path.basename(path)} gives {ny} x {nx} at {mv['p']:.4f} Å, the tilt "
                f"image is {shape[0]} x {shape[1]} at {apix:.4f} Å - tilt kept")
            return None
        groups = groups_of(fr_n)
        state["mv"], state["groups"] = mv, groups

        def frames():
            for gr in groups:
                img = aligned_group(mv, gr)
                x = extract_tilt(img, xy_t, apix, gx)
                del img
                yield torch.fft.rfft2(x, norm="forward")[:, band_]
        return frames()
    shifts0 = start_shifts(project, job, S, s.local_shifts)
    out_dir = os.path.join(job.data_path, "Tilts")
    fitted = 0
    clock = {}                                    # seconds per stage (synchronised), in the progress lines
    _tick(clock, "start", dev)
    try:
        for r, frames, mm, p, pre, _, info in tilt_particles(project, job, S, refs, box, bin_, band, dev,
                                                             s.min_particles, log, local_shifts=s.local_shifts,
                                                             ctf_set=base, shifts=shifts0, cut=cut):
            mv, groups = state.pop("mv"), state.pop("groups")
            op = S.optics_of(info["ts"])
            _tick(clock, "movie+projections", dev)
            tt = tilt_terms(frames, mm, p, op, pre, mv["dpf"], groups, mv["n"], ctx, info["xy"], info["shape"], g,
                            clock=clock)
            del mm
            res = fit_tilt(tt, hol[info["seen"]], s.frame_grid, s.frame_sigma_a)
            _tick(clock, "fit", dev)
            fitted += 1
            model_col[r] = res["model"]
            gain_col[r] = max([0.0] + list(res["gains"].values()))
            if res["model"]:
                d = res["field"].disp(torch.as_tensor(np.asarray(res["U"], np.float32), device=dev),
                                      None if res["V"] is None else torch.as_tensor(np.asarray(res["V"], np.float32),
                                                                                     device=dev))
                rms[r] = float(torch.sqrt((d ** 2).sum(-1).mean()))
                imgs = resum(mv, groups, res, pre, float(op.voltage_kv))
                ts = info["ts"]
                ser = base.series[ts]
                stem = os.path.splitext(os.path.basename(movie_of(ts, r)))[0].replace(".", "_")
                folder = os.path.join(out_dir, ser["name"])
                os.makedirs(folder, exist_ok=True)
                for kind, img, suf in zip(("micrograph", "even", "odd"), imgs, ("", "_EVN", "_ODD")):
                    pth = os.path.join(folder, stem + suf + ".mrc")
                    project.write_mrc(pth, img.cpu().numpy(), float(mv["p"]), "float16")
                    new_files[(ts, r, kind)] = project.rel(pth)
                del imgs
            del tt, mv, res
            _tick(clock, "new images", dev)
            if fitted % 10 == 0:
                log(f"[{job.name}] frame motion: {fitted} tilts ({int((model_col == 1).sum())} shifts, "
                    f"{int((model_col == 2).sum())} grid; {time.time() - t0:.0f} s: "
                    + ", ".join(f"{k} {v:.0f}" for k, v in clock.items() if k != "_t") + ")")
            release_cache()
            _tick(clock, "other", dev)
    finally:
        movies.close()
    for (ts, r, kind), pth in new_files.items():
        files = base.series[ts].setdefault("files", {})
        rows = base.rows(ts)
        lst = list(files.get(kind) or [""] * len(rows))
        lst[int(np.flatnonzero(rows == r)[0])] = pth
        files[kind] = lst
    base.set_column("frame_model", model_col, np.int32)
    base.set_column("frame_rms_a", rms)
    base.set_column("frame_gain", gain_col)
    ch = model_col >= 1
    summ = dict(tilts_fitted=fitted, none=int((model_col == 0).sum()), shifts=int((model_col == 1).sum()),
                grid=int((model_col == 2).sum()), fit_res_a=round(lim, 2),
                rms_median_a=round(float(np.median(rms[ch])), 3) if ch.any() else 0.0,
                rms_p90_a=round(float(np.percentile(rms[ch], 90)), 3) if ch.any() else 0.0,
                gain_nats=round(float(gain_col.sum()), 1), motion_job=mc.id, seconds=round(time.time() - t0, 1))
    log(f"[{job.name}] frame motion: {fitted} tilts fitted - {summ['shifts']} per-frame shifts, {summ['grid']} grid, "
        f"{summ['none']} unchanged; frames moved {summ['rms_median_a']:.2f} Å rms (median of the changed tilts), "
        f"held-out gain {summ['gain_nats']:.0f} nats ({summ['seconds']:.0f} s)")
    return summ
