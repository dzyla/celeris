# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Helical power spectra of filament segments: the sum of power spectra beside the power spectrum of the sum.

Two ways to see a filament's layer lines in 2D:

  sum of power spectra   the mean of |F|^2 of every segment, each turned into one frame (its 2D class's, then the
                         filament axis vertical). Incoherent: a segment's power spectrum does not change with a shift,
                         so segments out of register along the axis, or at other azimuths, still add their layer lines
                         and Bessel peaks; it keeps the faint high-resolution lines used to index a helix.
  power spectrum of the sum
                         |F(class average)|^2 on the same grid and frame. Coherent: what averaging blurs (segments
                         out of register, a class mixing azimuths) is gone from it.

Frames: a particle is shift_t(rot_psi(class)) (engine), so rotating its image by -psi puts it in its class's frame;
the class is then turned by orient2d.class_angles (its long axis horizontal, "one way") and by 90 deg more, so the
filament axis is vertical (image rows, the meridian vertical, layer lines horizontal). Rotating an image rotates its
Fourier transform by the same angle in the same pixel convention (rows = y = k_y, columns = x = k_x), so the power
spectra themselves are rotated (bilinear, on the zero-padded grid), never the images. A shift does not change a
power spectrum: the in-plane shifts are not needed. Segments of an Extract job (no classes) are turned by their psi
prior (the axis along (-cos psi, sin psi): psi - 90 puts it vertical).

Images are masked by a soft circle (rotation-invariant, so the window's own transform turns with the segment) and
zero-padded `pad` times before the transform: finer sampling of the layer lines (segments are short along the axis).
The half spectrum is completed to the full plane by Hermitian symmetry.

Where it is computed:
  - by Class2D at the end of a run on filament segments (write_class2d): from the engine's loaded spectra (already
    normalised, masked and Fourier-cropped to the working box): no I/O, about a second;
  - on request (compute_job, `python -m celeris.helspectra ROOT JOB [--res A]`, started by the dashboard in a process
    of its own): the job's segments read through their source (scratch), on a GPU with room or on the CPU; a finer
    grid than the Class2D's working box can be asked for (res_a): the class averages are then Fourier-padded (their
    power spectrum is empty beyond their own Nyquist).

Stored as npz (log10 of the spectra, float16; the averages float32; meta JSON): Class2D's in jobs/NNN/data/
(jNNN_helical_spectra.npz), the on-request ones in data/NNN/helspectra/ (purgeable). Group 0 is all segments (the
counts-weighted mean of the classes' spectra; its "power spectrum of the sum" is that of the counts-weighted mean of
the turned class averages, or for an Extract job of the straightened segments' own average), groups 1..K the classes.

view(): background-corrected spectra divide by the ring median (each |k| shell's median, smoothed over neighbouring
shells: the layer lines are a small part of every ring, the Thon rings and the falling envelope are all of it).
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import math
import os
import subprocess
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import pathmap
from . import gpu
from .engine import ft_resize, gpu_free, half_to_full_centered, rot_grid, soft_circle
from .plotstyle import GRAY, T, plt, themed, title

PAD = 2                 # zero padding of the segments before the transform (layer-line sampling 1 / (pad x box))
MAX_GRID = 512          # the padded grid at most this wide (pad x box)
VERSION = 1
FILE = "helical_spectra.npz"
MAP_FILE = "helical_spectra_map.npz"    # a HelicalIndex job's spectra of a map's side views (helindexjob.py)


# --------------------------------------------------------------------------- the computation
def power_spectra(x_half: torch.Tensor, b: int, pad: int = PAD) -> torch.Tensor:
    """Half spectra (n, b, b//2+1) of real images at box b (rfft2, norm="forward") -> centred full-plane power
    spectra (n, P, P), P = pad x b, of the images zero-padded to P (DC at P // 2). Scaled by pad^2 so the values do not
    depend on the padding."""
    if pad > 1:
        img = torch.fft.irfft2(x_half, s=(b, b), norm="forward")
        P = pad * b
        big = img.new_zeros(img.shape[:-2] + (P, P))
        o = P // 2 - b // 2
        big[..., o:o + b, o:o + b] = img
        x_half = torch.fft.rfft2(big, norm="forward") * float(pad * pad)
        b = P
    return half_to_full_centered(x_half.real ** 2 + x_half.imag ** 2, b)


def rotate_planes(planes: torch.Tensor, ang_deg: torch.Tensor) -> torch.Tensor:
    """Centred planes (n, P, P) rotated about P // 2 by ang (deg, engine.rot_grid's convention: content
    counter-clockwise, x = column, y = row), bilinear; outside the grid 0."""
    P = planes.shape[-1]
    g = rot_grid(ang_deg.to(planes.device, torch.float32), P, P)
    return F.grid_sample(planes[:, None], g, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]


def rotate_images(images, ang_deg) -> np.ndarray:
    """Real images (n, b, b) rotated about b // 2 by ang (deg, rot_grid's convention), bicubic."""
    x = torch.as_tensor(np.asarray(images, np.float32))
    a = torch.as_tensor(np.asarray(ang_deg, np.float32)).reshape(-1)
    b = x.shape[-1]
    return F.grid_sample(x[:, None], rot_grid(a, b, b), mode="bicubic", padding_mode="zeros",
                         align_corners=False)[:, 0].numpy()


class Accumulator:
    """Sums of turned power spectra per group (and, coherent=True, of the turned images: the straightened average of
    an Extract job's segments) on one device."""

    def __init__(self, n_groups: int, b: int, pad: int, dev, coherent: bool = False):
        self.G, self.b, self.pad, self.dev = n_groups, b, pad, dev
        self.P = pad * b
        self.ps = torch.zeros((n_groups, self.P, self.P), device=dev)
        self.img = torch.zeros((n_groups, b, b), device=dev) if coherent else None
        self.n = torch.zeros(n_groups, dtype=torch.float64)

    def batch(self) -> int:
        """Segments per batch: the spectra, their rotation grids and the rotated copies (~ 40 bytes per grid point)."""
        if gpu.is_gpu(self.dev):
            return int(max(8, min(1024, 0.4 * gpu_free(self.dev) / (40 * self.P * self.P))))
        return int(max(4, min(128, 3e8 / (40 * self.P * self.P))))

    def add(self, x_half: torch.Tensor, groups, ang_deg):
        """x_half (n, b, b//2+1) half spectra at box b, their groups (n,) and the angle (deg) that turns each into the
        groups' frame with the axis vertical."""
        g = torch.as_tensor(np.asarray(groups), dtype=torch.long, device=self.dev).reshape(-1)
        a = torch.as_tensor(np.asarray(ang_deg, np.float32), device=self.dev).reshape(-1)
        self.ps.index_add_(0, g, rotate_planes(power_spectra(x_half, self.b, self.pad), a))
        if self.img is not None:
            im = torch.fft.irfft2(x_half, s=(self.b, self.b), norm="forward")
            im = F.grid_sample(im[:, None], rot_grid(a, self.b, self.b), mode="bilinear", padding_mode="zeros",
                               align_corners=False)[:, 0]
            self.img.index_add_(0, g, im)
        self.n += torch.bincount(g.cpu(), minlength=self.G).double()

    def mean(self):
        n = self.n.clamp_min(1).float()
        ps = (self.ps.cpu() / n[:, None, None]).numpy()
        img = None if self.img is None else (self.img.cpu() / n[:, None, None]).numpy()
        return ps, img


def spectra_of_images(images, b_grid: int, pad: int = PAD, ang_deg=None) -> np.ndarray:
    """Power spectra (n, P, P) of real images (n, b, b) on the grid of box b_grid (Fourier-cropped or zero-padded in
    Fourier space: an image coarser than the grid has nothing beyond its Nyquist), optionally turned by ang_deg."""
    x = torch.as_tensor(np.asarray(images, np.float32))
    b = x.shape[-1]
    ft = torch.fft.rfft2(x, norm="forward")
    if b != b_grid:
        ft = ft_resize(ft, b_grid)
    ps = power_spectra(ft, b_grid, pad)
    if ang_deg is not None:
        ps = rotate_planes(ps, torch.as_tensor(np.asarray(ang_deg, np.float32)).reshape(-1))
    return ps.numpy()


def resample_images(images, b_new: int) -> np.ndarray:
    """Real images (n, b, b) on box b_new by Fourier cropping / zero padding (the same field of view)."""
    x = torch.as_tensor(np.asarray(images, np.float32))
    if x.shape[-1] == b_new:
        return x.numpy()
    return torch.fft.irfft2(ft_resize(torch.fft.rfft2(x, norm="forward"), b_new), s=(b_new, b_new),
                            norm="forward").numpy()


def _result(kind, sums, ps_sum, avgs, counts, apix, b, pad, labels, angles, **meta) -> dict:
    """Groups 0 (all) .. K as stored: sums / ps_sum (G, P, P) power spectra, avgs (G, b, b) turned averages."""
    P = pad * b
    return dict(sum_ps=np.asarray(sums, np.float32), ps_sum=np.asarray(ps_sum, np.float32),
                avg=np.asarray(avgs, np.float32),
                meta=dict(version=VERSION, kind=kind, box=int(b), apix=float(apix), pad=int(pad), grid=int(P),
                          dk=1.0 / (P * apix), nyquist_a=2.0 * apix, counts=[int(c) for c in counts],
                          classes=[int(c) for c in labels], angles=[round(float(a), 2) for a in angles], **meta))


def _class_frames(images, pops):
    """Per class the angle that turns it one way (orient2d) and then the axis vertical (+90)."""
    from .orient2d import class_angles
    return class_angles(images, pops).astype(np.float64) + 90.0


def _all_group(sums, counts, avgs_turned, b_grid, pad):
    """Group 0 of a classification: counts-weighted mean of the classes' sums of power spectra, and the power spectrum
    of the counts-weighted mean of the turned class averages."""
    w = np.asarray(counts, np.float64)
    w = w / max(w.sum(), 1.0)
    s0 = np.tensordot(w, sums, 1)
    a0 = np.tensordot(w, avgs_turned, 1)
    return s0, spectra_of_images(a0[None], b_grid, pad)[0], a0


def from_classifier(clf, idx, labels, psi, class_images, pad: int = PAD, log=print) -> dict:
    """From a Classifier2D whose particles are loaded: idx (n,) global particle indices, labels (n,) 0-based classes
    (< 0: none), psi (n,) deg of each particle on class_images (K, b, b) (the classes as written: a particle is
    shift_t(rot_psi(class)))."""
    t0 = time.perf_counter()
    imgs = np.asarray(class_images, np.float32)
    K, b = len(imgs), int(clf.bmax)
    if imgs.shape[-1] != b:
        imgs = resample_images(imgs, b)
    lab = np.asarray(labels, np.int64)
    ok = lab >= 0
    idx = np.asarray(idx, np.int64)[ok]
    lab, psi = lab[ok], np.asarray(psi, np.float64)[ok]
    pops = np.bincount(lab, minlength=K)
    turn = _class_frames(imgs, pops)
    dev = clf.dev
    acc = Accumulator(K, b, pad, dev)
    clf._wait_loaded(clf.N)
    n_b = acc.batch()
    with gpu.use(dev) if gpu.is_gpu(dev) else _null():
        for i in range(0, len(idx), n_b):
            j = torch.as_tensor(idx[i:i + n_b])
            acc.add(clf._fetch(j, dev, b), lab[i:i + n_b], turn[lab[i:i + n_b]] - psi[i:i + n_b])
    sums, _ = acc.mean()
    avg_t = rotate_images(imgs, turn)
    ps_sum = spectra_of_images(imgs, b, pad, turn)
    s0, p0, a0 = _all_group(sums, pops, avg_t, b, pad)
    apix = clf.box_a / b
    del acc
    out = _result("class2d", np.concatenate([s0[None], sums]), np.concatenate([p0[None], ps_sum]),
                  np.concatenate([a0[None], avg_t]), np.r_[pops.sum(), pops], apix, b, pad,
                  np.arange(K + 1), np.r_[0.0, turn], source="engine", class_nyquist_a=2.0 * apix,
                  seconds=round(time.perf_counter() - t0, 2))
    log(f"[helical] sum of power spectra of {len(idx)} segments in {K} classes (grid {pad * b}, "
        f"{1 / out['meta']['dk']:.0f} A sampling) in {time.perf_counter() - t0:.1f}s")
    return out


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def from_source(src, rows, groups, ang_deg, n_groups: int, b_out: int, mask_d_a: float, pad: int = PAD, dev=None,
                coherent: bool = False, progress=None) -> tuple:
    """From a particle source (sources.py: chunks() reads through scratch): the rows to use, their groups and turning
    angles; each image normalised outside the mask (mean 0, std 1 as the engine does), multiplied by a soft circle of
    diameter mask_d_a, Fourier-cropped to box b_out. Returns (power-spectrum sums mean (G, P, P), coherent averages
    (G, b_out, b_out) or None, counts (G,), apix of the grid)."""
    dev = dev or torch.device("cpu")
    B, apix_full = int(src.box), float(src.apix)
    sel = np.full(src.N, -1, np.int64)
    sel[np.asarray(rows, np.int64)] = np.arange(len(rows))
    groups, ang = np.asarray(groups, np.int64), np.asarray(ang_deg, np.float64)
    r = torch.arange(B, device=dev, dtype=torch.float32) - B // 2
    rr = torch.sqrt(r[:, None] ** 2 + r[None, :] ** 2)
    rad_px = min(0.5 * mask_d_a / apix_full, 0.48 * B)
    mask = soft_circle(B, rad_px - 0.05 * B, 0.05 * B, dev)
    bg = rr > rad_px
    if bg.sum() < 0.05 * B * B:
        bg = rr > 0.8 * (B / 2)
    acc = Accumulator(n_groups, b_out, pad, dev, coherent)
    n_b, done = acc.batch(), 0
    with gpu.use(dev) if gpu.is_gpu(dev) else _null():
        for rws, imgs in src.chunks():
            k = sel[np.asarray(rws, np.int64)]
            keep = np.flatnonzero(k >= 0)
            for i in range(0, len(keep), n_b):
                kk = keep[i:i + n_b]
                x = torch.as_tensor(np.asarray(imgs[kk], np.float32), device=dev)
                x = torch.nan_to_num(x)
                xb = x[:, bg]
                x = (x - xb.mean(1)[:, None, None]) / xb.std(1).clamp_min(1e-6)[:, None, None]
                ft = ft_resize(torch.fft.rfft2(x * mask, norm="forward"), b_out)
                acc.add(ft, groups[k[kk]], ang[k[kk]])
            done += len(keep)
            if progress:
                progress(done, len(rows))
    ps, img = acc.mean()
    return ps, img, acc.n.numpy().astype(np.int64), B * apix_full / b_out


MIN_GRID = 2          # the smallest working box (px): a res_a that rounds the grid to 0 is refused (a 6 px scan
#                       grid runs and is kept)


def grid_box(box: int, apix: float, res_a: float = 0.0, pad: int = PAD) -> int:
    """The working box (even) for a stack of box px at apix: Nyquist at res_a (0: the stack's own), at most the stack's
    box and MAX_GRID / pad."""
    b = box if not res_a or res_a <= 2 * apix else int(math.ceil(box * 2 * apix / res_a))
    b = min(b, box, MAX_GRID // pad)
    b -= b % 2
    if b < MIN_GRID:
        raise ValueError(f"res_a {res_a:g} A on a {box} px box at {apix:g} A/px gives a {b} px working grid (at least "
                         f"{MIN_GRID}): a finer res_a, at most {2 * apix * box / MIN_GRID:.0f} A")
    return b


# --------------------------------------------------------------------------- jobs: which, and where the files are
def extraction_of(project, job):
    """The particle job holding a job's images (itself for an Extract / Polish ...)."""
    from .project import PARTICLE_JOBS
    j = project.job(job)
    return j if j.type in PARTICLE_JOBS else project.ancestor(j, PARTICLE_JOBS)


def is_filament(project, job) -> bool:
    """A Class2D / Extract job (or another particle job) of filament segments: its extraction carries psi priors."""
    try:
        ex = extraction_of(project, job)
        return ex is not None and "psi_prior_deg" in project.table(ex, "particles").columns
    except (KeyError, ValueError, OSError):
        return False


def is_filament_source(src) -> bool:
    return "rlnAnglePsiPrior" in src.parts or "rlnHelicalTubeID" in src.parts


def cache_dir(job) -> str:
    return os.path.join(job.data_path, "helspectra")


def variants(project, job) -> list[dict]:
    """The stored spectra of a job: [{tag, path, meta}], the job's own first, then the on-request ones (finest first)."""
    j = project.job(job)
    out = []
    if j.type in ("HelicalIndex", "HelicalSymmetry"):   # its own two: the segments' (FILE), the map's side views (MAP_FILE)
        for tag, name in (("segments", FILE), ("map", MAP_FILE)):
            p = j.find(name)
            if p:
                try:
                    out.append(dict(tag=tag, path=p, meta=load(p)["meta"]))
                except (OSError, ValueError, KeyError):
                    pass
        return out
    p = j.find(FILE)
    if p:
        out.append(dict(tag="job", path=p))
    d = cache_dir(j)
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.endswith(".npz") and not f.endswith(".tmp.npz"):
                out.append(dict(tag=f[:-4], path=os.path.join(d, f)))
    for v in out:
        try:
            v["meta"] = load(v["path"])["meta"]
        except (OSError, ValueError, KeyError):
            v["meta"] = None
    out = [v for v in out if v["meta"]]
    return out[:1] + sorted(out[1:], key=lambda v: v["meta"]["nyquist_a"]) if out and out[0]["tag"] == "job" \
        else sorted(out, key=lambda v: v["meta"]["nyquist_a"])


# --------------------------------------------------------------------------- files
def save(path: str, res: dict):
    """npz: log10 of the spectra as float16 (NaN where empty), the averages, meta as JSON."""
    def lg(a):
        a = np.asarray(a, np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(a > 0, np.log10(np.where(a > 0, a, 1.0)), np.nan)
        return out.astype(np.float16)
    tmp = path[:-4] + f".{os.getpid()}.tmp.npz"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(tmp, "wb") as fh:
        np.savez(fh, sum_ps=lg(res["sum_ps"]), ps_sum=lg(res["ps_sum"]), avg=np.asarray(res["avg"], np.float32),
                 meta=np.array(json.dumps(res["meta"])))
    pathmap.replace(tmp, path)
    _cache.pop(path, None)


_cache: dict = {}
_cache_lock = threading.Lock()


def load(path: str) -> dict:
    """A stored result (sum_ps / ps_sum as log10, float32), cached by modification time."""
    st = os.stat(path)
    key = (st.st_mtime_ns, st.st_size)
    with _cache_lock:
        hit = _cache.get(path)
        if hit and hit[0] == key:
            return hit[1]
    with np.load(path, allow_pickle=False) as z:
        d = dict(sum_ps=z["sum_ps"].astype(np.float32), ps_sum=z["ps_sum"].astype(np.float32),
                 avg=z["avg"].astype(np.float32), meta=json.loads(str(z["meta"])))
    with _cache_lock:
        _cache[path] = (key, d)
        while len(_cache) > 6:
            _cache.pop(next(iter(_cache)))
    return d


# --------------------------------------------------------------------------- Class2D's hook
def write_class2d(project, job, clf, r, log=print) -> dict | None:
    """At the end of a Class2D run on filament segments (its particles still loaded): the spectra of every class into
    jobs/NNN/data/jNNN_helical_spectra.npz and the figure helical_spectra.png. Returns summary entries."""
    res = from_classifier(clf, r.idx, r.labels, r.psi, r.images, PAD, log)
    save(job.out(FILE), res)
    try:
        spectra_figure(job.out("helical_spectra.png"), res)
    except Exception as e:                      # noqa: BLE001 - the figure is a picture of the file, not the result
        log(f"[helical] spectra figure not drawn: {e}")
    return dict(helical_spectra=dict(grid=res["meta"]["grid"], nyquist_a=round(res["meta"]["nyquist_a"], 2),
                                     seconds=res["meta"]["seconds"]))


# --------------------------------------------------------------------------- on request (its own process)
def compute_job(project, job, res_a: float = 0.0, pad: int = PAD, device: str = "auto", log=print,
                progress=None) -> str:
    """The spectra of a finished Class2D (per class, at its particles' psi; grid: the classes' box, or finer with res_a)
    or of a filament Extract job (all segments at their psi priors) from the particle images. Writes
    data/NNN/helspectra/<tag>.npz and returns its path."""
    t0 = time.perf_counter()
    res = compute(project, job, res_a, pad, device, log, progress)
    out = os.path.join(cache_dir(project.job(job)), f"res{2 * res['meta']['apix']:.2f}.npz")
    save(out, res)
    log(f"[helical] written in {time.perf_counter() - t0:.1f}s: {out}")
    return out


def compute(project, job, res_a: float = 0.0, pad: int = PAD, device="auto", log=print, progress=None,
            uids=None) -> dict:
    """compute_job's spectra as a result dict (_result: linear power, not written): a Class2D's per class, an Extract
    (Polish, CtfRefine) job's over all its segments. device: "auto", "cpu", a device name or a torch.device. uids (a
    Class2D): only these particles (a selection of them by rules), each in its class."""
    from .jobs import particle_source
    from .maputil import read_mrc
    t0 = time.perf_counter()
    j = project.job(job)
    dev = device if isinstance(device, torch.device) else _device(device)
    if j.type == "Class2D":
        src = particle_source(project, j.params["particles"])
        t = project.table(j, "particles").read(["uid", "cls", "psi"])
        uid_src = src.parts["celUid"].to_numpy(np.int64)
        o = np.argsort(uid_src)
        pos = np.searchsorted(uid_src[o], np.asarray(t["uid"], np.int64)).clip(0, len(o) - 1)
        hit = uid_src[o[pos]] == np.asarray(t["uid"], np.int64)
        lab = np.asarray(t["cls"], np.int64)
        hit &= lab >= 0
        if uids is not None:
            hit &= np.isin(np.asarray(t["uid"], np.int64), np.asarray(uids, np.int64))
        rows, lab, psi = o[pos][hit], lab[hit], np.asarray(t["psi"], np.float64)[hit]
        path = j.find("classes.mrcs")
        if not path:
            raise ValueError(f"{j.name} has no class averages")
        imgs, apix_c = read_mrc(path)
        imgs = np.asarray(imgs, np.float32)
        K, bc = len(imgs), imgs.shape[-1]
        box_a = bc * float(apix_c)
        b = grid_box(int(src.box), float(src.apix), res_a, pad) if res_a else min(bc, MAX_GRID // pad)
        pops = np.bincount(lab, minlength=K)
        turn = _class_frames(imgs, pops)
        mask_d = float(project.summary_of(j).get("mask_a") or 0.9 * box_a)
        log(f"[helical] {len(rows)} segments of {j.name} in {K} classes, grid {pad * b} ({box_a / b:.2f} A/px) on {dev}")
        sums, _, counts, apix = from_source(src, rows, lab, turn[lab] - psi, K, b, mask_d, pad, dev,
                                            progress=progress)
        avg = resample_images(imgs, b)
        avg_t = rotate_images(avg, turn)
        ps_sum = spectra_of_images(imgs, b, pad, turn)
        s0, p0, a0 = _all_group(sums, counts, avg_t, b, pad)
        res = _result("class2d", np.concatenate([s0[None], sums]), np.concatenate([p0[None], ps_sum]),
                      np.concatenate([a0[None], avg_t]), np.r_[counts.sum(), counts], apix, b, pad, np.arange(K + 1),
                      np.r_[0.0, turn], source="images", class_nyquist_a=2.0 * float(apix_c),
                      seconds=round(time.perf_counter() - t0, 1))
    else:
        src = particle_source(project, j)
        if not is_filament_source(src) or "rlnAnglePsiPrior" not in src.parts:
            raise ValueError(f"{j.name} holds no filament segments (no psi priors)")
        psi_p = src.parts["rlnAnglePsiPrior"].to_numpy(np.float64)
        rows = np.arange(src.N)
        b = grid_box(int(src.box), float(src.apix), res_a, pad)
        box_a = src.box * float(src.apix)
        log(f"[helical] {len(rows)} segments of {j.name}, grid {pad * b} ({box_a / b:.2f} A/px) on {dev}")
        sums, img, counts, apix = from_source(src, rows, np.zeros(len(rows), np.int64), psi_p - 90.0, 1, b,
                                              0.9 * box_a, pad, dev, coherent=True, progress=progress)
        ps_sum = spectra_of_images(img, b, pad)
        res = _result("extract", sums, ps_sum, img, counts, apix, b, pad, [0], [0.0], source="images",
                      seconds=round(time.perf_counter() - t0, 1))
    res["meta"]["job"] = j.name
    return res


def _device(device: str = "auto"):
    if device == "cpu" or not gpu.count():
        return torch.device("cpu")
    dev = gpu.default() if device == "auto" else torch.device(device)
    if device == "auto" and gpu_free(dev) < 2e9:
        return torch.device("cpu")
    return dev


def _progress_path(job) -> str:
    return os.path.join(cache_dir(job), "progress.json")


def progress_of(job) -> dict | None:
    """The on-request computation of a job: {state running | done | failed, done, total, res_a, error}."""
    try:
        with open(_progress_path(job), encoding="utf-8") as fh:
            p = json.load(fh)
    except (OSError, ValueError):
        return None
    if p.get("state") == "running" and not _alive(p.get("pid")):
        p.update(state="failed", error=p.get("error") or "the computation stopped")
    return p


def _alive(pid) -> bool:
    from .project import is_process_alive
    try:
        return is_process_alive(int(pid))
    except (OSError, TypeError, ValueError):
        return False


def _write_progress(job, _lock: bool = True, **kw):
    """Write progress.json. The worker writes under the job's start flock (_lock), so its first record follows the
    launcher's, which start writes while holding that flock: the worker's state is never overwritten by its launcher."""
    p = _progress_path(job)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.tmp{os.getpid()}.{threading.get_ident()}"     # (the dashboard and the worker both write it)
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(kw, fh)
    with (_job_flock(job) if _lock else contextlib.nullcontext()):
        pathmap.replace(tmp, p)


_START = threading.Lock()


@contextlib.contextmanager
def _job_flock(j):
    """The flock on the job's cache folder's start.lock (skipped where there is no flock)."""
    fd = None
    try:
        from . import flocks as fcntl
        fd = os.open(os.path.join(cache_dir(j), "start.lock"), os.O_CREAT | os.O_RDWR, 0o666)
        fcntl.flock(fd, fcntl.LOCK_EX)
    except OSError:
        pass
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)


@contextlib.contextmanager
def _start_lock(j):
    """One start at a time per job: this process's lock, then the job's flock (another dashboard process)."""
    with _START, _job_flock(j):
        yield


def start(project, job, res_a: float = 0.0) -> dict:
    """Start compute_job in a process of its own (the dashboard's: not in its request threads); one per job."""
    j = project.job(job)
    os.makedirs(cache_dir(j), exist_ok=True)
    with _start_lock(j):                     # (two requests at once: one worker; the second sees it running)
        p = progress_of(j)
        if p and p.get("state") == "running":
            return p
        env = dict(os.environ)
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = here + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        with open(os.path.join(cache_dir(j), "compute.log"), "ab") as log:
            from .oomguard import child_env    # (the kernel's first choice when memory runs out, not the dashboard)
            pr = subprocess.Popen([sys.executable, "-m", "celeris.helspectra", project.root, j.name, "--res",
                                   str(res_a)], stdout=log, stderr=subprocess.STDOUT, env=child_env(env),
                                  start_new_session=True)
        _write_progress(j, False, state="running", pid=pr.pid, done=0, total=None, res_a=res_a, started=time.time())
        if callable(getattr(pr, "wait", None)):  # (reaped when it ends: a zombie child reads as alive and blocks a retry)
            threading.Thread(target=pr.wait, daemon=True, name=f"helspectra-reap-{pr.pid}").start()
    return progress_of(j) or {}


def _main(argv=None):
    import argparse
    from .project import Project
    ap = argparse.ArgumentParser(description="helical power spectra of a Class2D / filament Extract job")
    ap.add_argument("root")
    ap.add_argument("job")
    ap.add_argument("--res", type=float, default=0.0, help="Nyquist of the grid (A); 0: the classes' / the stack's")
    ap.add_argument("--pad", type=int, default=PAD)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    prj = Project(a.root)
    j = prj.job(a.job)
    last = [0.0]

    def prog(done, total):
        if time.time() - last[0] > 1.0 or done >= total:
            last[0] = time.time()
            _write_progress(j, state="running", pid=os.getpid(), done=int(done), total=int(total), res_a=a.res)
    try:
        if gpu.count() and a.device == "auto":
            from .engine import cap_memory
            dev = _device("auto")
            if gpu.is_gpu(dev):
                cap_memory(dev)
        path = compute_job(prj, j, a.res, a.pad, a.device, progress=prog)
        _write_progress(j, state="done", pid=os.getpid(), res_a=a.res, path=os.path.basename(path))
    except Exception as e:                       # noqa: BLE001 - reported to the page
        _write_progress(j, state="failed", pid=os.getpid(), res_a=a.res, error=f"{type(e).__name__}: {e}")
        raise


# --------------------------------------------------------------------------- for the page
def ring_background(lg: np.ndarray) -> np.ndarray:
    """A plane's ring median (log10 values, NaN ignored) per integer |k| shell, smoothed over 5 shells, as a plane."""
    P = lg.shape[-1]
    c = np.arange(P) - P // 2
    ring = np.rint(np.hypot(c[:, None], c[None, :])).astype(np.int64)
    v, rg = lg.reshape(-1), ring.reshape(-1)
    ok = np.isfinite(v)
    v, rg = v[ok], rg[ok]
    nr = int(ring.max()) + 1
    o = np.lexsort((v, rg))
    v, rg = v[o], rg[o]
    cnt = np.bincount(rg, minlength=nr)
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    med = np.full(nr, np.nan)
    has = cnt > 0
    med[has] = 0.5 * (v[start[has] + (cnt[has] - 1) // 2] + v[start[has] + cnt[has] // 2])
    good = np.isfinite(med)
    if good.any():
        med = np.interp(np.arange(nr), np.flatnonzero(good), med[good])
    k = np.ones(5) / 5
    sm = np.convolve(np.pad(med, 2, mode="edge"), k, mode="valid")
    return sm[ring]


def plane(lg: np.ndarray, bg: bool, r_max: float | None = None) -> np.ndarray:
    """A stored log10 spectrum for display: inside the Nyquist circle (or r_max Fourier pixels: a class average's own
    Nyquist on a finer grid), NaN outside; bg: over the ring median."""
    P = lg.shape[-1]
    c = np.arange(P) - P // 2
    r = P // 2 if r_max is None else min(P // 2, r_max)
    out = np.where(np.hypot(c[:, None], c[None, :]) <= r, lg, np.nan).astype(np.float64)
    if bg:
        out = out - ring_background(out)
    return out


def _png8(a: np.ndarray, lo: float, hi: float) -> str:
    from PIL import Image
    v = np.where(np.isfinite(a), (a - lo) / max(hi - lo, 1e-12), 0.0)
    im = Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _range(a: np.ndarray, bg: bool, centre_px: int = 2) -> tuple[float, float]:
    """Display range of a log plane: the percentiles inside the circle, the few pixels about the origin left out."""
    P = a.shape[-1]
    c = np.arange(P) - P // 2
    m = np.isfinite(a) & (np.hypot(c[:, None], c[None, :]) > centre_px)
    v = a[m]
    if not len(v):
        return 0.0, 1.0
    return (float(np.percentile(v, 30 if bg else 2)), float(np.percentile(v, 99.9 if bg else 99.8)))


def _avg_png(img: np.ndarray) -> str:
    a = np.asarray(img, np.float64)
    lo, hi = np.percentile(a, [1, 99.5])
    return _png8(a, lo, hi)


def view(project, job, tag: str | None = None, group: int = 0, bg: bool = True) -> dict:
    """One group's three pictures (the turned average, the sum of power spectra, the power spectrum of the sum) as
    8-bit PNGs over each one's own display range (log10, or over the ring median with bg), with the grid's numbers."""
    vs = variants(project, job)
    if not vs:
        raise ValueError(f"{project.job(job).name}: no helical spectra yet")
    v = next((x for x in vs if x["tag"] == tag), vs[0]) if tag else vs[0]
    d = load(v["path"])
    m = d["meta"]
    g = int(group)
    if not 0 <= g < len(d["sum_ps"]):
        raise ValueError(f"group {g}: 0 (all) .. {len(d['sum_ps']) - 1}")
    out = dict(tag=v["tag"], group=g, bg=bool(bg), n=m["counts"][g], meta=m)
    for key, name in (("sum_ps", "sum"), ("ps_sum", "psum")):
        a = plane(d[key][g], bg, _r_max(m) if key == "ps_sum" else None)
        lo, hi = _range(a, bg)
        out[name] = dict(src=_png8(a, lo, hi), lo=round(lo, 3), hi=round(hi, 3))
    out["avg"] = dict(src=_avg_png(d["avg"][g]))
    return out


def _r_max(meta) -> float | None:
    """The class averages' Nyquist in Fourier pixels of the grid when it is coarser than the grid's (else None)."""
    cn = meta.get("class_nyquist_a")
    if not cn or cn <= meta["nyquist_a"] * 1.01:
        return None
    return 1.0 / cn / meta["dk"] - 1.0


def layer_line_contrast(lg: np.ndarray, z_inv_a: float, dk: float, r_band=None, half_px: int = 1,
                        r_max: float | None = None) -> float:
    """Height of a layer line over the ring background: the mean of the background-corrected log10 power at |Z| =
    z_inv_a (rows within half_px, both sides, R in r_band = (lo, hi) A^-1 or every R) minus the median of the rows
    midway to the neighbouring rows of the grid's own spacing. For tests and numbers, not the page."""
    a = plane(lg, True, r_max)
    P = a.shape[-1]
    c = (np.arange(P) - P // 2) * dk
    rows = np.flatnonzero(np.abs(np.abs(c) - z_inv_a) <= (half_px + 0.5) * dk)
    cols = np.ones(P, bool) if r_band is None else (np.abs(c) >= r_band[0]) & (np.abs(c) <= r_band[1])
    line = a[np.ix_(rows, np.flatnonzero(cols))]
    off = np.flatnonzero((np.abs(np.abs(c) - z_inv_a) > (half_px + 2.5) * dk)
                         & (np.abs(np.abs(c) - z_inv_a) <= (half_px + 6.5) * dk) & (np.abs(c) > 2 * dk))
    ref = a[np.ix_(off, np.flatnonzero(cols))]
    return float(np.nanmean(line) - np.nanmedian(ref))


def state(project, job) -> dict:
    """What the page needs first: filament or not, the stored variants, a computation running, per class its size and
    a small picture (turned, axis vertical), and helical symmetries known in the project (for predicted lines)."""
    from .gallery import _thumb
    j = project.job(job)
    own = j.type in ("HelicalIndex", "HelicalScan", "HelicalSymmetry")      # (spectra of its own, stored when it ran)
    vs = variants(project, j) if own else None
    out = dict(job=j.name, type=j.type, helical=bool(vs) if own else is_filament(project, j), variants=[], groups=[],
               progress=None if own else progress_of(j), symmetries=[])
    if own and not vs:                    # the page says which files it looked for (a job whose data files are gone)
        out["missing"] = [f"j{j.id:03d}_{FILE}", f"j{j.id:03d}_{MAP_FILE}"] if j.type != "HelicalScan" else [f"j{j.id:03d}_{FILE}"]
    if not out["helical"]:
        return out
    vs = vs if own else variants(project, j)
    out["variants"] = [dict(tag=v["tag"], nyquist_a=round(v["meta"]["nyquist_a"], 2), grid=v["meta"]["grid"],
                            box=v["meta"]["box"], source=v["meta"].get("source"), seconds=v["meta"].get("seconds"),
                            kind=v["meta"].get("kind"), job=v["meta"].get("job"), radius_a=v["meta"].get("radius_a"))
                       for v in vs]
    for v in vs:                                    # per variant its groups (a map's azimuths, a classification's classes)
        d = load(v["path"])
        m = d["meta"]
        tot = max(m["counts"][0], 1)
        names = m.get("group_names") or []
        v["groups"] = [dict(group=g, cls=int(m["classes"][g]), n=int(m["counts"][g]),
                            share=round(m["counts"][g] / tot, 4), thumb=_thumb(d["avg"][g], 96),
                            **({"name": names[g]} if g < len(names) else {}))
                       for g in range(len(d["avg"])) if g == 0 or m["counts"][g] > 0]
    if vs:
        out["groups"] = vs[0]["groups"]
        out["kind"] = vs[0]["meta"]["kind"]
        out["variant_groups"] = {v["tag"]: v["groups"] for v in vs}
    try:
        ex = extraction_of(project, j)
    except (KeyError, ValueError, TypeError):
        ex = None
    try:
        out["box_a"] = float(project.summary_of(ex).get("box_a") or 0) or None if ex is not None else None
    except (KeyError, ValueError, AttributeError):
        out["box_a"] = None
    out["stack_nyquist_a"] = _stack_nyquist(project, ex) if ex is not None else None
    out["filament_width_a"] = _width(project, j)
    out["symmetries"] = known_symmetries(project)
    return out


def _stack_nyquist(project, ex):
    try:
        s = project.summary_of(ex)
        return round(2 * float(s["apix"]), 2)
    except (KeyError, ValueError, TypeError):
        return None


def _width(project, job):
    """The filament width of the picking behind a job's segments (a HelicalIndex: of its segments input, not its
    map's lineage); None without one."""
    try:
        if job.type in ("HelicalIndex", "HelicalScan", "HelicalSymmetry"):
            sid = (job.params or {}).get("segments")
            if sid in (None, "", 0):
                return None
            job = project.job(sid)
        pick = project.ancestor(job, ("Pick", "FilamentPick", "FilamentNet"))
    except (KeyError, ValueError):                # (a job of its lineage deleted)
        return None
    try:
        return float(pick.params.get("filament_width_a") or 0) or None if pick is not None else None
    except (TypeError, ValueError):
        return None


def known_symmetries(project, n: int = 4) -> list[dict]:
    """Helical symmetries of the project's finished jobs, newest first: helical Refine3D (its refined rise / twist)
    HelicalSymmetry / HelicalSearch (the symmetry chosen on its page, else a map search's best) and HelicalIndex /
    HelicalScan (the one chosen)."""
    out = []
    try:
        jobs = project.jobs()
    except Exception:                             # noqa: BLE001
        return out
    for r in jobs.sort_values("id", ascending=False).itertuples():
        if r.status != "finished" or r.type not in ("Refine3D", "HelicalSymmetry", "HelicalSearch", "HelicalIndex",
                                                    "HelicalScan"):
            continue
        try:
            s = project.summary_of(int(r.id))
        except (KeyError, ValueError, OSError):
            continue
        h = s.get("helical") if r.type == "Refine3D" else s.get("chosen") if r.type in ("HelicalIndex", "HelicalScan") else \
            (s.get("chosen") or s)
        if isinstance(h, dict) and h.get("rise_a") and h.get("twist_deg") is not None:
            out.append(dict(job=f"{int(r.id):03d}", type=r.type, rise_a=float(h["rise_a"]),
                            twist_deg=float(h["twist_deg"])))
        if len(out) >= n:
            break
    return out


# --------------------------------------------------------------------------- figure
@themed
def spectra_figure(path: str, res: dict, n_classes: int = 4):
    """The largest classes (columns): class average, sum of power spectra, power spectrum of the sum (rows), axis
    vertical, background over the ring median, each spectrum over its own range."""
    m = res["meta"]
    counts = np.asarray(m["counts"])
    order = [int(g) for g in np.argsort(-counts[1:], kind="stable") + 1 if counts[g] > 0][:n_classes] or [0]
    lg = {k: np.where(res[k] > 0, np.log10(np.where(res[k] > 0, res[k], 1.0)), np.nan) for k in ("sum_ps", "ps_sum")}
    nc = len(order)
    fig, ax = plt.subplots(3, nc, figsize=(2.2 * nc + 0.9, 7.4), squeeze=False)
    for c, g in enumerate(order):
        a = res["avg"][g]
        lo, hi = np.percentile(a, [1, 99.5])
        ax[0, c].imshow(a, cmap=GRAY, vmin=lo, vmax=hi)
        ax[0, c].set_title(f"class {m['classes'][g]} · {counts[g]:,}" if g else f"all · {counts[g]:,}", fontsize=9)
        for r, key in ((1, "sum_ps"), (2, "ps_sum")):
            p = plane(lg[key][g], True, _r_max(m) if key == "ps_sum" else None)
            lo, hi = _range(p, True)
            ax[r, c].imshow(np.nan_to_num(p, nan=lo), cmap=GRAY, vmin=lo, vmax=hi)
        for r in range(3):
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
            for s in ax[r, c].spines.values():
                s.set_visible(False)
    for r, t in enumerate(("average, axis vertical", "sum of power spectra", "power spectrum of the sum")):
        ax[r, 0].set_ylabel(t, color=T.ink2)
    title(fig, "Layer lines of the largest classes",
          f"over the ring median · Nyquist {m['nyquist_a']:.1f} Å · layer-line sampling 1/{1 / m['dk']:.0f} Å⁻¹")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()))
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    from celeris.oomguard import apply as _oom_apply
    _oom_apply()                                   # (child_env: the kernel's first choice when memory runs out)
    _main()
