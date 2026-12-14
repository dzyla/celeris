# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""MapScore job: how well each particle fits a 3D map, against a control that has the particle's own power spectrum
but no structure. Every particle is phase-flipped, low-passed and compared with projections of the map over all
orientations (normalised correlation inside the particle circle, best over directions x in-plane angles x small
shifts); the same is done for a phase-randomised copy of it. Each is also compared with a decoy: the map's envelope
without its structure (phases random beyond `decoy_res_a`). A particle "fits" when its map score minus its decoy
score beats the controls' quantile `q` (a share 1 - q of structureless images passes by chance): high-contrast junk
(carbon edges, ice) correlates with any object of the right size, a particle more with the map than with the decoy.

At single-particle SNR a single score separates poorly (our D2 set at 16 A: 34 % of 2D-selected particles vs 2.5 % of
the "honeycomb" classes above the 99th percentile of controls), so the job also reports, per 2D class of the
particles' Class2D job, the share that fits with its binomial interval: a class of real particles sits far above the
chance rate, a noise-attractor class at it - an objective class selection where class-average scores against map
projections are fooled by round, textured averages. Measured with the map score alone (before the decoy):
our D2 set (152,932 template picks, Class2D K100 vs the D2 map at
20 A, 6 min on one RTX PRO 4000): particles in the classes selected by class-average scores fit at 28.6 %, the rest
at 2.7 %; classes such as two at 84 % and 70 % fit had been left out. One of our data sets (198k particles, the whole stack, against
its own ab initio map): particles of clean 2D classes fit at 40 %, of noisy ones at 15 %; the class proposal keeps
97 % of the clean particles and removes 81 % of the noisy ones (3D classification at fixed poses: 80 % / 56 %).
Decisions stay the user's: the job proposes, Select decides.

At 16-20 A the score tells particle-like density of the right size from empty ice / noise, not one protein from
another (synthetic: 95 % of particles, 0 % of noise, 36 % of another globular object of the same size fit).

A selection tool: every particle gets z (its score in robust standard deviations of the controls, from their median),
p_control (the share of controls scoring at least as high: the false-positive rate of a threshold there) and p_real
(1 - the local false-discovery rate against the controls); the job page (mapscore_api.py, web/mapscore.js) moves a
threshold on the histogram of particles vs controls - default: the controls' 1 - keep_fpr quantile - shows what is
kept / removed overall, per micrograph and per 2D class, particle images either side of it, and the classes to drop;
keep() makes the Select job (the kept or the removed particles) that Refine3D / Class2D / Extract take. A Select
queued on a MapScore job (mode auto, or auto_select) keeps the particles above the default threshold.

Measured (Refine3D with the same settings, corrected FSC in one common mask: 0.143 interpolated / mean FSC over a
band). On sets already cleaned by 2D selection the low scorers are the weakest particles, not empty ice: INX-6, 99,618
re-extracted particles vs its own 3.6 A map, default threshold keeps 85 %: all 3.65 A / 0.465 (4.5-3.5 A), kept 84,634
3.68 / 0.467, random 84,634 3.67 / 0.464; the 14,984 removed refine to 4.25 A / 0.335 (6-4 A) vs 3.97 / 0.591 for
14,984 random ones; at 1 % of controls (67,517 kept) 3.70 / 0.445 vs random 67,517 3.76 / 0.396. beta-gal (4,317
vs its 3.1 A map, 92 % kept): all 3.03 / 0.406 (4-3 A); kept 3,955 3.07 / 0.393 vs three random 3,955 3.07-3.09 /
0.385-0.391; 1 % (3,601) 3.06 / 0.377 vs random 3.10-3.14 / 0.363-0.365. So removing them keeps the resolution with
fewer particles (and beats a random subset of the same size) but has not improved on keeping all - the gain is where
junk is real (2D classes kept by mistake, ice / carbon): on the whole INX-6 stack (230,472, Class2D K80) the
default threshold keeps 68 % of the user's 2D selection and 12.5 % of what the user rejected; the 21 proposed classes
are all among the user's 25 (precision 1.00, recall 0.89 of the particles).

    ms = mapscore_job(project, particles=45, map_job=53, s=MapScoreSettings())
    run_mapscore(project, ms)
    sel = keep(project, ms, threshold=None, drop=[3, 17])        # None: the default threshold
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import gpu, scratch
from .clock import since
from .abinitio import _free
from .engine import ctf_2d
from .preprocess import crop_half
from .jobspec import params_of, settings_of
from .plotstyle import STATUS, T, grid_y, note, plt, themed, title, top
from .project import Job, Project, logged, on_job_gpu


@dataclass
class MapScoreSettings:
    res_a: float = 20.0             # compare particles and projections to this resolution (A): low resolution carries
                                    # the shape; finer adds noise and time
    n_dirs: int = 150               # projection directions over the whole sphere
    psi_step: float = 10.0          # in-plane angle step (deg)
    shift_a: float = 10.0           # largest shift searched (A) around the box centre: whole working pixels, rounded,
                                    # at least one (Scorer.s)
    diameter_a: float = 0.0         # circle the correlation is taken in (A); 0: the extraction's particle size
    quantile: float = 0.99          # a particle fits when it beats this quantile of the phase-randomised controls
                                    # (the per-class shares and the class proposal)
    keep_fpr: float = 0.05          # default particle threshold (the page's slider starts here, auto_select keeps
                                    # the particles above it): the score this share of the phase-randomised controls
                                    # reaches - the false-positive rate for a structureless image
    auto_select: bool = False       # when finished, make a Select job of the particles above the default threshold
                                    # (unless a Select is queued on this job: it does that in its mode auto)
    decoy_res_a: float = 80.0       # also score against a structureless decoy (the map's phases kept to this
                                    # resolution - its envelope - random beyond, same power); a particle fits by how
                                    # much more it correlates with the map than with the decoy (0: by the map score
                                    # alone). Carbon edges / ice blobs correlate with any envelope of the right size:
                                    # on a test set scored by the map score alone, edge classes topped the list; scored
                                    # against the decoy (40-120 A, best at 60-80 A) they fell below the protein views.
                                    # Synthetic (test_mapscore): 40 A 6 %, 60 A 35 %, 80 A 48 %, 120 A 25 %
    propose_over_chance: float = 10.0   # propose a 2D class when the lower 95 % bound of its share that fits exceeds
                                    # this x the chance rate ...
    propose_relative: float = 0.4   # ... and this x the median share of the 10 best classes (>= 100 particles): the
                                    # share of real particles that fits depends on the SNR. On a test set with many
                                    # noisy classes, 0.4 kept every clean class and removed most noisy ones; 0.5 - 0.6
                                    # removed all noisy classes but also some clean ones
    map_class: int = 0              # the map job has classes: the class map (1-based; a "job:class" map input sets it);
                                    # 0: the class with most particles
    max_particles: int = 0          # score a random subset of this many (0: all); class shares need ~200 per class
    seed: int = 0                   # control phases and subset
    gpus: str = "auto"              # GPU to use: "auto" or an index
    scratch: str = "auto"           # copy the particle stacks to the scratch disk (scratch.py): auto (when on another
                                    # filesystem), on, off; the directory: CELERIS_SCRATCH or the project setting


def _norm(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    x = (x - (x * m).sum((-2, -1), keepdim=True) / m.sum()) * m
    return x / x.flatten(1).norm(dim=1).clamp_min(1e-9)[:, None, None]


class Scorer:
    """Projections of one map, prepared once; score(images, ctf) for batches of particles."""

    def __init__(self, vol: np.ndarray, vol_apix: float, box: int, apix: float, optics, diameter_a: float,
                 res_a: float = 20.0, n_dirs: int = 150, psi_step: float = 10.0, shift_a: float = 10.0, dev=None):
        from .picking import _resample, _rotate2d, templates_from_map
        dev = dev or gpu.default()
        self.dev, self.optics, self.box, self.apix = dev, optics, box, apix
        wa = max(apix, res_a / 2.2)                                   # working pixel: Nyquist a little past res_a
        # (at least 16 px, never more than the particles' box: their spectra are cropped to it, not padded)
        self.bw = min(max(16, int(round(box * apix / wa / 2)) * 2), box)
        self.wa = box * apix / self.bw
        self.box_a = box * apix
        # every template stays on the GPU: real images, their spectra and the transients of building them (~5 floats
        # per pixel), and the correlation of one particle with all of them; refused here instead of running out of
        # memory (8 A, 1200 directions, 5 deg: 86,400 templates)
        n_t = n_dirs * len(torch.arange(0, 360, psi_step))
        need = n_t * self.bw * self.bw * 4 * 6
        free = _free(torch.device(dev))                  # (PyTorch's cached blocks released first: free too)
        if gpu.is_gpu(dev) and need > 0.8 * free:
            raise ValueError(f"MapScore: {n_t:,} templates ({n_dirs} directions x {360 / psi_step:.0f} in-plane angles) at "
                             f"{self.bw} px need ~{need / 1e9:.1f} GB of GPU memory, {free / 1e9:.1f} GB "
                             f"free: use fewer directions (n_dirs), a coarser psi_step or res_a")
        pr, pa = templates_from_map(vol, vol_apix, n_dirs, wa=self.wa)
        pr = _resample(torch.as_tensor(pr, device=dev), pa, self.wa)
        o = (pr.shape[-1] - self.bw) // 2
        if o >= 0:
            pr = pr[:, o:o + self.bw, o:o + self.bw]
        else:                                        # (an odd box: pixel n // 2 to bw // 2, exactly bw - symmetric
            lo = self.bw // 2 - pr.shape[-1] // 2    # padding made bw + 1 and the spectra did not broadcast)
            hi = self.bw - pr.shape[-1] - lo
            pr = torch.nn.functional.pad(pr, (lo, hi, lo, hi))
        pr = _rotate2d(pr, torch.arange(0, 360, psi_step))
        b = self.bw
        self.fy = torch.fft.fftfreq(b, device=dev) * b
        self.fx = torch.fft.rfftfreq(b, device=dev) * b
        self.lp = ((self.fy[:, None] ** 2 + self.fx[None, :] ** 2).sqrt() / self.box_a <= 1 / res_a).float()
        r = (torch.arange(b, device=dev) - b // 2).float()
        self.m = ((r[:, None] ** 2 + r[None, :] ** 2).sqrt() * self.wa <= diameter_a / 2).float()
        self.Ft = torch.fft.rfft2(_norm(torch.fft.irfft2(torch.fft.rfft2(pr) * self.lp, s=(b, b)), self.m)).conj()
        self.s = max(1, int(round(shift_a / self.wa)))
        free = _free(torch.device(dev))
        self.chunk = int(max(1, min(64, 0.3 * free / (len(self.Ft) * b * b * 4 * 3))))

    def prepare(self, imgs: torch.Tensor, ctf: torch.Tensor, gen: torch.Generator):
        """Particles (n, box, box) and their CTF (n, 6) -> (phase-flipped, low-passed, normalised images; the same
        with random phases), both at the working box."""
        b = self.bw
        F = torch.fft.rfft2(imgs.float().to(self.dev), norm="forward")
        F = crop_half(F, b, b) if b < self.box else F
        F = F * torch.sign(ctf_2d(ctf.float().to(self.dev), self.optics, self.fy, self.fx, self.box_a)) * self.lp
        rnd = random_phases(F, b, gen)
        return (_norm(torch.fft.irfft2(F, s=(b, b), norm="forward"), self.m),
                _norm(torch.fft.irfft2(rnd, s=(b, b), norm="forward"), self.m))

    def score(self, x: torch.Tensor) -> torch.Tensor:
        """Best normalised correlation of each prepared image over all projections and shifts up to +-s px."""
        b, s, out = self.bw, self.s, []
        for i in range(0, len(x), self.chunk):
            c = torch.fft.irfft2(self.Ft[None] * torch.fft.rfft2(x[i:i + self.chunk])[:, None], s=(b, b))
            c = torch.roll(c, (s, s), (-2, -1))[..., :2 * s + 1, :2 * s + 1]
            out.append(c.amax((1, 2, 3)))
        return torch.cat(out)


def random_phases(F: torch.Tensor, b: int, gen: torch.Generator) -> torch.Tensor:
    """F's amplitudes (n, b, b // 2 + 1) with random phases that keep Hermitian symmetry (those of a white-noise
    image), so irfft2 keeps all the power. Uniform phases drawn on the half spectrum broke it in the kx = 0 (and
    Nyquist) column, and irfft2 dropped part of that column's power."""
    ph = torch.angle(torch.fft.rfft2(torch.randn((F.shape[0], b, b), generator=gen, device="cpu")))
    return F.abs() * torch.exp(1j * ph.to(F.device))


def class_shares(cls: np.ndarray, fits: np.ndarray, chance: float) -> list[dict]:
    """Per class: particles, share that fits, its 95 % Wilson interval, and the share over the chance rate."""
    out = []
    for k in np.unique(cls):
        f = fits[cls == k]
        n, p = len(f), float(f.mean())
        z = 1.96
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        out.append(dict(cls=int(k) + 1, n=n, fit=round(p, 4), lo=round(c - h, 4), hi=round(c + h, 4),
                        over_chance=round(p / max(chance, 1e-9), 2)))
    return out


def _isotonic(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Non-decreasing least-squares fit of y with weights w (pool adjacent violators)."""
    vals, wts, cnt = [], [], []
    for yi, wi in zip(np.asarray(y, float), np.asarray(w, float)):
        vals.append(yi)
        wts.append(wi)
        cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            wv = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / wv
            wts[-2], cnt[-2] = wv, cnt[-2] + cnt[-1]
            del vals[-1], wts[-1], cnt[-1]
    return np.repeat(vals, cnt)


def calibrate(val, cval, fpr: float = 0.05, bins: int = 200) -> dict:
    """Particle scores against their controls (one phase-randomised copy per particle). z: the score in robust
    standard deviations of the controls (1.4826 MAD) from their median; p_control: the share of controls scoring at
    least as high (the false-positive rate of a threshold at that score); p_real: 1 - the local false-discovery rate
    pi0 f0(z) / f(z) - pi0 (share of particles indistinguishable from the controls) by Storey's lambda = 0.5, the
    densities from smoothed histograms, made non-decreasing in z; threshold: the controls' 1 - fpr quantile of z."""
    val, cval = np.asarray(val, np.float64), np.asarray(cval, np.float64)
    med = float(np.median(cval))
    sd = 1.4826 * float(np.median(np.abs(cval - med))) or float(np.std(cval)) or 1.0
    z, cz = (val - med) / sd, (cval - med) / sd
    cs = np.sort(cz)
    n0 = len(cs)
    p_ctrl = (n0 - np.searchsorted(cs, z, "left") + 1) / (n0 + 1)
    pi0 = float(np.clip(np.mean(p_ctrl > 0.5) / 0.5, 0.0, 1.0))
    lo, hi = np.percentile(np.concatenate([z, cz]), [0.1, 99.9])
    hi = max(hi, lo + 1e-6)
    edges = np.linspace(lo, hi, bins + 1)
    h1 = np.histogram(np.clip(z, lo, hi), edges)[0].astype(float)
    h0 = np.histogram(np.clip(cz, lo, hi), edges)[0].astype(float)
    k = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    f1 = np.convolve(h1, k, "same") / max(len(z), 1)
    f0 = np.convolve(h0, k, "same") / max(n0, 1)
    pr = _isotonic(1 - np.clip(pi0 * f0 / np.maximum(f1, 1e-12), 0, 1), np.maximum(h1, 1e-3))
    p_real = np.interp(z, 0.5 * (edges[1:] + edges[:-1]), pr)
    return dict(z=z.astype(np.float32), control_z=cz.astype(np.float32), p_control=p_ctrl.astype(np.float32),
                p_real=p_real.astype(np.float32), pi0=pi0, threshold=float(np.quantile(cz, 1 - fpr)), centre=med,
                scale=sd)


def false_positives(z, cz, threshold: float, pi0: float, kept=None) -> tuple[float, float]:
    """At this threshold: the share of controls that pass (false-positive rate), and the share of the kept particles
    expected to be structureless (false-discovery rate: pi0 x that rate x all particles / kept particles)."""
    fp = float(np.mean(np.asarray(cz) >= threshold)) if len(cz) else 0.0
    n_kept = int(np.sum(np.asarray(z) >= threshold)) if kept is None else int(kept)
    return fp, float(min(1.0, pi0 * fp * len(z) / max(n_kept, 1)))


def class_job_of(project: Project, pj: Job) -> Job | None:
    """The Class2D job whose classes the particles of `pj` carry: pj itself, or the nearest one it descends from (a
    Select of its classes, an extraction re-centred from them: the uids stay)."""
    return pj if pj.type == "Class2D" else project.ancestor(pj, "Class2D")


def _classes(project: Project, cj: Job, uid: np.ndarray) -> np.ndarray | None:
    """The 0-based class of each particle in a Class2D job (-1: not in it); None when fewer than half are."""
    t = project.table(cj, "particles").read(["uid", "cls"])
    o = np.argsort(t["uid"])
    su = t["uid"][o]
    pos = np.searchsorted(su, uid).clip(0, max(len(su) - 1, 0))
    hit = (su[pos] == uid) if len(su) else np.zeros(len(uid), bool)
    if hit.mean() < 0.5:
        return None
    return np.where(hit, t["cls"][o][pos], -1).astype(np.int32)


def mapscore_job(project: Project, particles, map_job, s: MapScoreSettings, label: str = "") -> Job:
    pj, mj = project.job(particles), project.job(map_job)
    return project.new_job("MapScore", dict(params_of(s), particles=pj.id, map=mj.id), [pj, mj],
                           label or f"on{pj.id:03d}_map{mj.id:03d}")


@logged
@on_job_gpu
def run_mapscore(project: Project, job, log=print) -> dict:
    from .jobs import _reference_map, map_job, particle_source
    job = project.job(job)
    s = settings_of(job, MapScoreSettings)
    pj, mj = project.job(job.params["particles"]), project.job(job.params["map"])
    t0 = time.time()
    src = particle_source(project, pj)
    uid = src.parts["celUid"].to_numpy(np.int64)
    rng = np.random.default_rng(s.seed)
    if s.max_particles and s.max_particles < len(uid):
        keep_ = np.sort(rng.choice(len(uid), s.max_particles, replace=False))
        src.subset(keep_)
        uid = uid[keep_]
    vol, vapix, _ = _reference_map(map_job(project, mj), int(s.map_class or 0))   # a Subtract job: its refinement's map
    from .subtract import map_frame, region_map
    rf = map_frame(project, pj, map_job(project, mj), float(src.apix), int(src.box))
    if rf is not None:          # a re-centring Subtract's images against a consensus-frame map: the map's region
        vol, vapix = region_map(project, rf, vol, vapix).cpu().numpy(), float(src.apix)
        log(f"[mapscore] {rf.subtract_job.name}'s images are re-centred on its region: {mj.name}'s map moved to its "
            f"centre {rf.describe()} and cut to their box"
            + (", inside the mask that job kept" if rf.subtract_job.params.get("mask_marks", "keep") == "keep" else ""))
    diam = s.diameter_a or getattr(src, "mask_diameter_a", 0.0) / 1.25 or 0.6 * src.box * src.apix
    dev = gpu.one_device(s.gpus)
    sc = Scorer(vol, vapix, src.box, src.apix, src.optics, diam, s.res_a, s.n_dirs, s.psi_step, s.shift_a, dev)
    log(f"[mapscore] {len(uid):,} particles of {pj.name} vs {mj.name}: {len(sc.Ft):,} projections, working box "
        f"{sc.bw} ({sc.wa:.1f} A/px), {s.res_a:g} A, circle {diam:.0f} A")
    sd = None
    if s.decoy_res_a > 0:
        from .jobs import decoy_map
        vt = torch.as_tensor(np.asarray(vol), dtype=torch.float32, device=dev)
        dec = decoy_map(vt, vt.shape[0] * vapix, s.decoy_res_a, 1.2 * diam, s.seed).cpu().numpy()
        sd = Scorer(dec, vapix, src.box, src.apix, src.optics, diam, s.res_a, s.n_dirs, s.psi_step, s.shift_a, dev)
        del vt
    gen = torch.Generator().manual_seed(s.seed)
    score, ctrl, dscore, dctrl = (np.zeros(len(uid), np.float32) for _ in range(4))
    done = 0
    for idx, im in src.chunks():
        x, r = sc.prepare(torch.as_tensor(im), torch.as_tensor(src.ctf[idx]), gen)
        score[idx] = sc.score(x).cpu().numpy()
        ctrl[idx] = sc.score(r).cpu().numpy()
        if sd is not None:
            dscore[idx] = sd.score(x).cpu().numpy()
            dctrl[idx] = sd.score(r).cpu().numpy()
        done += len(idx)
        if done % 20000 < len(idx):
            log(f"[mapscore] {done:,}/{len(uid):,} ({since(t0):.0f} s)")
    return finish(project, job, uid, src.parts["celMovie"].to_numpy(np.int64), score, ctrl,
                  *((dscore, dctrl) if sd is not None else (None, None)), t0=t0, log=log)


def finish(project: Project, job, uid, movie, score, ctrl, dscore=None, dctrl=None, t0=None, log=print) -> dict:
    """The scores of every particle (and of its control; against the decoy when given) -> the job's particle table
    (uid, score, control, [decoy, control_decoy], fits, z, control_z, p_control, p_real, [cls]), figure and summary;
    with auto_select the Select job of the particles above the default threshold."""
    job = project.job(job)
    s = settings_of(job, MapScoreSettings)
    pj, mj = project.job(job.params["particles"]), project.job(job.params["map"])
    t0 = time.time() if t0 is None else t0
    decoy = dscore is not None
    val, cval = (score - dscore, ctrl - dctrl) if decoy else (score, ctrl)     # what is thresholded
    thr = float(np.quantile(cval, s.quantile))
    fits = val > thr
    chance = 1 - s.quantile
    cal = calibrate(val, cval, s.keep_fpr)
    z, tz = cal["z"], cal["threshold"]
    cols = dict(uid=np.asarray(uid, np.int64), score=score, control=ctrl, fits=fits, z=z, control_z=cal["control_z"],
                p_control=cal["p_control"], p_real=cal["p_real"])
    if decoy:
        cols.update(decoy=dscore, control_decoy=dctrl)
    shares, cj = [], class_job_of(project, pj)
    cls = _classes(project, cj, cols["uid"]) if cj is not None else None
    if cls is not None:
        cols["cls"] = cls
        on = cls >= 0
        shares = class_shares(cls[on], fits[on], chance)
        for c in shares:
            m = cls == c["cls"] - 1
            c["kept"] = round(float(np.mean(z[m] >= tz)), 4)
            c["p_real"] = round(float(np.mean(cal["p_real"][m])), 4)
    project.table(job, "particles").write(cols, np.asarray(movie, np.int64))
    top_ = sorted((c["fit"] for c in shares if c["n"] >= 100), reverse=True)[:10]
    bar = max(s.propose_over_chance * chance, s.propose_relative * float(np.median(top_)) if top_ else 0.0)
    proposed = [c["cls"] for c in shares if c["lo"] > bar]
    kept = int(np.sum(z >= tz))
    fp, fdr = false_positives(z, cal["control_z"], tz, cal["pi0"], kept)
    _figure(job.out("mapscore.png"), z, cal["control_z"], tz, shares, bar, decoy,
            f"{job.name}: {kept:,} of {len(z):,} particles ({100 * kept / max(len(z), 1):.0f} %) above the threshold "
            f"that {100 * fp:.0f} % of the controls pass ({mj.name})")
    summ = dict(particles=len(z), fit=round(float(fits.mean()), 4), chance=chance, threshold=round(thr, 4),
                score_median=round(float(np.median(val)), 4), control_median=round(float(np.median(cval)), 4),
                decoy_res_a=s.decoy_res_a if decoy else None,
                threshold_z=float(tz), keep_fpr=s.keep_fpr, kept=kept, kept_share=round(kept / max(len(z), 1), 4),
                fdr=round(fdr, 4), pi0=round(cal["pi0"], 4), real_share=round(1 - cal["pi0"], 4),
                z_median=round(float(np.median(z)), 3), class_job=cj.name if cls is not None else None,
                seconds=round(time.time() - t0, 1), classes=shares, proposal_bar=round(bar, 4),
                proposed_classes=proposed,
                proposed_particles=int(sum(c["n"] for c in shares if c["cls"] in proposed)))
    log(f"[mapscore] {kept:,} of {len(z):,} particles ({summ['kept_share'] * 100:.1f} %) above z {tz:.2f} "
        f"({fp * 100:.0f} % of controls; ~{fdr * 100:.1f} % of them expected structureless); "
        f"at least {summ['real_share'] * 100:.0f} % of all differ from the controls (a lower bound: weak particles read "
        f"as controls); {summ['fit'] * 100:.1f} % fit at the "
        f"{s.quantile:g} quantile (chance {chance * 100:.0f} %); {len(proposed)} classes proposed; {summ['seconds']} s")
    if s.auto_select and not kept:  # (keep() refuses an empty selection: said here, before the job is finished)
        summ["warnings"] = [f"auto_select: no particle scores above the default threshold (z {tz:.2f}, keep_fpr "
                            f"{s.keep_fpr:g}): no Select was made"]
        log(f"[mapscore] {summ['warnings'][0]}")
    project.set_status(job, "finished", summ)
    # (the queue is looked at after the job is finished, as before: a Select queued until then makes the choice)
    if s.auto_select and kept and not _queued_selects(project, job):
        sel = keep(project, job, note_extra="made automatically (auto_select)")
        log(f"[mapscore] {sel.name}: {project.summary_of(sel).get('particles', 0):,} particles above the default "
            "threshold")
    return summ


def _queued_selects(project: Project, ms: Job) -> list[Job]:
    """Select jobs queued on this MapScore job that have not chosen yet (queued / waiting)."""
    out = []
    for r in project.jobs("Select").itertuples():
        if r.status in ("queued", "waiting"):
            j = project.job(int(r.id))
            if j.params.get("source") == ms.id:
                out.append(j)
    return out


# ------------------------------------------------------------------------------------------- the job page
_CACHE: dict = {}


def scores(project: Project, job) -> dict:
    """The job's particle table as arrays (uid, movie, z, control_z, p_real, cls or None) and its default threshold;
    cached per job until its summary changes. A job scored before z was stored is calibrated here."""
    import os
    j = project.job(job)
    if j.type != "MapScore":
        raise ValueError(f"{j.name} is not a MapScore job")
    if j.status != "finished":
        raise ValueError(f"{j.name} is {j.status}: its scores come when it has finished")
    sp = os.path.join(j.path, "summary.json")
    key = (project.root, j.id, os.path.getmtime(sp) if os.path.exists(sp) else 0)
    if key in _CACHE:
        return _CACHE[key]
    tab = project.table(j, "particles")
    have = tab.columns                                   # only what is used: its raw scores are half the table
    t = tab.read([k for k in ("uid", "z", "control_z", "p_real", "cls") if k in have] if "z" in have else None)
    summ = project.summary_of(j)
    s = settings_of(j, MapScoreSettings)
    if "z" in t:
        z, cz, pr = t["z"], t["control_z"], t["p_real"]
        tz, pi0 = summ.get("threshold_z"), summ.get("pi0")
    else:
        val = t["score"] - t["decoy"] if "decoy" in t else t["score"]
        cval = t["control"] - t["control_decoy"] if "control_decoy" in t else t["control"]
        cal = calibrate(val, cval, s.keep_fpr)
        z, cz, pr, tz, pi0 = cal["z"], cal["control_z"], cal["p_real"], cal["threshold"], cal["pi0"]
    if tz is None or pi0 is None:
        tz, pi0 = float(np.quantile(cz, 1 - s.keep_fpr)), 1.0
    d = dict(uid=np.asarray(t["uid"], np.int64), movie=np.asarray(t["movie"], np.int64), z=np.asarray(z, np.float32),
             control_z=np.asarray(cz, np.float32), p_real=np.asarray(pr, np.float32),
             cls=np.asarray(t["cls"], np.int32) if "cls" in t else None, threshold=float(tz), pi0=float(pi0),
             summary=summ, fpr=s.keep_fpr)
    for k in [k for k in _CACHE if k[:2] == key[:2]]:
        del _CACHE[k]
    while len(_CACHE) > 3:
        del _CACHE[next(iter(_CACHE))]
    _CACHE[key] = d
    return d


def _mask(d: dict, threshold: float | None, drop=()) -> np.ndarray:
    keep_ = d["z"] >= (d["threshold"] if threshold is None else float(threshold))
    if drop and d["cls"] is not None:
        keep_ &= ~np.isin(d["cls"], np.asarray(list(drop), int) - 1)
    return keep_


def state(project: Project, job, bins: int = 160) -> dict:
    """What the page draws without asking again while the threshold moves: histograms of the particles' and the
    controls' z on common bins, per 2D class the counts per bin (so kept counts follow the slider), the class images,
    shares and proposal, and the default threshold."""
    from .gallery import _thumb
    from .maputil import read_mrc
    j = project.job(job)
    d = scores(project, j)
    z, cz, summ = d["z"], d["control_z"], d["summary"]
    lo, hi = np.percentile(np.concatenate([z, cz]), [0.1, 99.9])
    lo, hi = float(min(lo, d["threshold"] - 0.5)), float(max(hi, d["threshold"] + 0.5))
    step = (hi - lo) / bins                              # the default threshold on an edge: the page starts there
    edges = d["threshold"] + step * np.arange(np.floor((lo - d["threshold"]) / step), np.ceil((hi - d["threshold"]) / step) + 1)
    bins = len(edges) - 1
    bi = lambda v: np.clip(np.searchsorted(edges, v, "right") - 1, 0, bins - 1)
    zb = bi(z)
    out = dict(job=j.name, n=int(len(z)), edges=edges.tolist(),
               particles=np.bincount(zb, minlength=bins).tolist(), controls=np.bincount(bi(cz), minlength=bins).tolist(),
               threshold=d["threshold"], fpr=d["fpr"], pi0=round(d["pi0"], 4),
               real_share=round(1 - d["pi0"], 4), micrographs=int(len(np.unique(d["movie"]))),
               particles_job=project.job(j.params["particles"]).name, map_job=project.job(j.params["map"]).name,
               decoy=summ.get("decoy_res_a") is not None, res_a=j.params.get("res_a"), classes=[],
               class_job=summ.get("class_job"), waiting_select=[x.name for x in _queued_selects(project, j)
                                                                 if x.status == "waiting"],
               selects=[x.name for x in _selects_of(project, j)])
    # p_real per bin (for the readout), the controls' cumulative share above each edge (false-positive rate)
    pr = np.zeros(bins)
    np.add.at(pr, zb, d["p_real"])
    cnt = np.bincount(zb, minlength=bins)
    out["p_real"] = np.round(np.where(cnt > 0, pr / np.maximum(cnt, 1), np.nan), 3).tolist()
    if d["cls"] is not None and summ.get("class_job"):
        cj = project.job(summ["class_job"])
        cls = d["cls"]
        K = int(cls.max()) + 1 if len(cls) else 0
        on = cls >= 0
        per = np.bincount(cls[on] * bins + zb[on], minlength=K * bins).reshape(K, bins)
        info = {c["cls"]: c for c in summ.get("classes", [])}
        prop = set(summ.get("proposed_classes") or [])
        imgs = None
        path = cj.find("classes.mrcs")
        if path:
            imgs, _ = read_mrc(path)
        for k in np.argsort(-per.sum(1)):
            if per[k].sum() == 0:
                continue
            c = info.get(int(k) + 1, {})
            out["classes"].append(dict(cls=int(k) + 1, n=int(per[k].sum()), counts=per[k].tolist(), fit=c.get("fit"),
                                       lo=c.get("lo"), hi=c.get("hi"), proposed=int(k) + 1 in prop,
                                       images=[_thumb(imgs[k])] if imgs is not None and k < len(imgs) else []))
        out["unclassified"] = int((~on).sum())
    from .figjson import _clean
    return _clean(out)


def _selects_of(project: Project, ms: Job) -> list[Job]:
    """Select jobs made from this MapScore job (finished)."""
    out = []
    for r in project.jobs("Select").itertuples():
        if r.status == "finished":
            j = project.job(int(r.id))
            if j.params.get("mapscore") == ms.id:
                out.append(j)
    return out


def counts(project: Project, job, threshold: float | None = None, drop=()) -> dict:
    """At a threshold (and with these 1-based classes dropped): particles kept and removed, the controls that pass,
    the share of the kept expected structureless, and per micrograph (stem, particles, kept)."""
    d = scores(project, job)
    th = d["threshold"] if threshold is None else float(threshold)
    k = _mask(d, th, drop)
    above = d["z"] >= th
    fp, fdr = false_positives(d["z"], d["control_z"], th, d["pi0"], int(above.sum()))
    mids, inv = np.unique(d["movie"], return_inverse=True)
    n = np.bincount(inv, minlength=len(mids))
    kk = np.bincount(inv, weights=k, minlength=len(mids)).astype(int)
    stems = project.movies().set_index("id")["stem"].to_dict()
    mics = [dict(stem=str(stems.get(int(m), m)), n=int(a), kept=int(b)) for m, a, b in zip(mids, n, kk)]
    share = kk / np.maximum(n, 1)
    return dict(threshold=round(th, 4), kept=int(k.sum()), removed=int((~k).sum()), total=int(len(k)),
                above=int(above.sum()), fpr=round(fp, 4), fdr=round(fdr, 4), mics=mics,
                mics_mostly_removed=int(np.sum((share < 0.5) & (n >= 5))),
                mic_kept_median=round(float(np.median(share)) if len(share) else 0.0, 4))


def examples(project: Project, job, threshold: float | None = None, n: int = 8, lowpass_a: float = 20.0,
             seed: int = 0) -> dict:
    """A few particle images in four groups - the lowest scores, just below the threshold (removed), just above it
    (kept), the highest - each low-passed and normalised, with its z, class and micrograph."""
    import base64
    import io
    from PIL import Image
    from .particlestore import read_images
    from .project import PARTICLE_JOBS
    j = project.job(job)
    d = scores(project, j)
    th = d["threshold"] if threshold is None else float(threshold)
    z, rng = d["z"], np.random.default_rng(seed)
    order = np.argsort(z)
    m = max(n, int(0.02 * len(z)))
    groups = [("lowest", "lowest scores", order[:m]),
              ("below", "just below the threshold (removed)", np.flatnonzero((z < th) & (z >= th - 0.75))),
              ("above", "just above the threshold (kept)", np.flatnonzero((z >= th) & (z < th + 0.75))),
              ("highest", "highest scores", order[-m:])]
    pick = {g: np.sort(rng.choice(ix, min(n, len(ix)), replace=False)) if len(ix) else ix for g, _, ix in groups}
    pj = project.job(j.params["particles"])
    want = np.concatenate(list(pick.values())).astype(int)
    df = None
    for ex in (pj if pj.type in PARTICLE_JOBS else None, project.ancestor(pj, PARTICLE_JOBS),
               project.ancestor(pj, "Extract")):
        if ex is None:
            continue
        try:
            df = project.particles(ex, ["uid", "slice"], movies=np.unique(d["movie"][want]).tolist())
            break
        except Exception:                   # noqa: BLE001 - a particle job without its own stacks: its extraction's
            df = None
    if df is None or not len(df):
        raise ValueError(f"{pj.name}: no particle images found")
    df = df.drop_duplicates("uid").set_index("uid")
    tiles = {g: [] for g in pick}
    for g, ix in pick.items():
        for i in ix:
            u = int(d["uid"][i])
            if u not in df.index:
                continue
            r = df.loc[u]
            a = read_images(scratch.local_path(project.abs(r["stack"]), copy=False), int(r["slice"])) \
                * np.float32(r.get("sign", 1.0))
            if lowpass_a and r["apix"]:
                from scipy import ndimage
                a = ndimage.gaussian_filter(a, 0.1874 * lowpass_a / float(r["apix"]))
            lo, hi = np.percentile(a, [1, 99])
            im = Image.fromarray((np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8))
            if im.width > 128:
                im = im.resize((128, 128), Image.LANCZOS)
            elif im.width < 96:
                im = im.resize((96, 96), Image.BICUBIC)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            tiles[g].append(dict(src="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), uid=u,
                                 z=round(float(z[i]), 2), p_real=round(float(d["p_real"][i]), 2), stem=str(r["stem"]),
                                 cls=int(d["cls"][i]) + 1 if d["cls"] is not None and d["cls"][i] >= 0 else None))
    return dict(threshold=round(th, 4), lowpass_a=lowpass_a,
                groups=[dict(key=g, label=lab if g in ("below", "above") else lab + _fate(z[pick[g]], th), tiles=tiles[g])
                        for g, lab, _ in groups])


def _fate(z: np.ndarray, th: float) -> str:
    """What the threshold does with these particles, for their heading."""
    k = int((z >= th).sum())
    return "" if not len(z) else " (kept)" if k == len(z) else " (removed)" if not k else f" ({k} of {len(z)} kept)"


def keep(project: Project, job, threshold: float | None = None, drop=(), which: str = "kept", label: str = "",
         job_select=None, note_extra: str = "") -> Job:
    """A Select job of the particles at or above the threshold (z; None: the default) and outside the dropped classes
    (1-based) - or, which="removed", of the others, to look at what was taken out. The Select's source is the
    MapScore job's particle job (a Select of a Class2D keeps the 2D poses for what follows), its inputs that job and
    the MapScore job; the particles not chosen are its rejected ones. job_select: a Select job queued on the MapScore
    job (waiting for this choice, or in mode auto) that is filled instead of making a new one; with none given, a
    waiting one is filled when the kept particles are chosen."""
    if which not in ("kept", "removed"):
        raise ValueError(f"which={which!r}: kept or removed")
    ms = project.job(job)
    d = scores(project, ms)
    th = d["threshold"] if threshold is None else float(threshold)
    drop = sorted({int(k) for k in drop or ()})
    k = _mask(d, th, drop)
    chosen = k if which == "kept" else ~k
    if not chosen.any():
        raise ValueError(f"no particle is {which} at z {th:.2f}" + (f" with classes {drop} dropped" if drop else ""))
    if job_select is None and which == "kept":
        w = [x for x in _queued_selects(project, ms) if x.status == "waiting"]
        job_select = w[0] if w else None
    pj = project.job(ms.params["particles"])
    fp, fdr = false_positives(d["z"], d["control_z"], th, d["pi0"])
    what = (f"{int(chosen.sum()):,} of {len(k):,} particles of {pj.name} "
            + (f"scoring z >= {th:.2f}" if which == "kept" else f"removed at z {th:.2f}")
            + f" against {project.job(ms.params['map']).name} ({100 * fp:.1f} % of controls pass)"
            + (f", classes {drop} dropped" if drop else "") + f" ({ms.name})")
    sel = project.select(pj, d["uid"][chosen], label=label or (f"z{th:.1f}_of{ms.id:03d}" if which == "kept" else
                                                                f"removed_z{th:.1f}_of{ms.id:03d}"),
                         note=what + (f"; {note_extra}" if note_extra else ""), inputs=(ms,), rejected=d["uid"][~chosen],
                         job=job_select)
    project.update_params(sel, mapscore=ms.id, threshold_z=round(th, 4), dropped_classes=drop, kept_set=which,
                          fpr=round(fp, 4))
    summ = dict(project.summary_of(sel), mapscore=ms.name, threshold_z=round(th, 4), fpr=round(fp, 4),
                fdr=round(fdr, 4) if which == "kept" else None, dropped_classes=drop, kept_set=which)
    project.write_summary(sel, summ)
    return project.job(sel.id)


def select_gallery(project: Project, sel) -> dict:
    """The class gallery of a Select job made by keep(): per 2D class the particles this selection holds (share: of
    the class's scored particles), classes with any kept first."""
    from .gallery import _thumb
    from .maputil import read_mrc
    j = project.job(sel)
    ms = project.job(j.params["mapscore"])
    d = scores(project, ms)
    cj = d["summary"].get("class_job")
    if d["cls"] is None or not cj:
        raise ValueError(f"{ms.name} has no 2D classes")
    cj = project.job(cj)
    inside = np.isin(d["uid"], project.selected_uids(j))
    cls = d["cls"]
    K = int(cls.max()) + 1
    tot = np.bincount(cls[cls >= 0], minlength=K)
    n = np.bincount(cls[(cls >= 0) & inside], minlength=K)
    path = cj.find("classes.mrcs")
    imgs = read_mrc(path)[0] if path else None
    out = dict(job=j.name, source=ms.name, source_type="MapScore", waiting=False, kind="2d",
               chosen=[int(k) + 1 for k in range(K) if n[k] > 0], particles=int(n.sum()), classes=[])
    for k in np.lexsort((-tot, -n)):
        if tot[k] == 0:
            continue
        out["classes"].append(dict(cls=int(k) + 1, n=int(n[k]), share=round(float(n[k]) / tot[k], 4), res=None,
                                   images=[_thumb(imgs[k])] if imgs is not None and k < len(imgs) else []))
    return out


@themed
def _figure(path, score, ctrl, thr, shares, bar, decoy, title_):
    n = 2 if shares else 1
    fig, axes = plt.subplots(1, n, figsize=(6.2 * n, 3.6), squeeze=False)
    title(fig, "Particles vs map", title_)
    fig.subplots_adjust(top=top(fig, 0.82), bottom=0.16, left=0.07, right=0.98, wspace=0.25)
    ax = axes[0, 0]
    bins = np.histogram_bin_edges(np.concatenate([score, ctrl]), bins=60)
    ax.hist(ctrl, bins=bins, color=T.series[1], alpha=0.7, label="phase-randomised control")
    ax.hist(score, bins=bins, color=T.series[0], alpha=0.7, label="particles")
    ax.axvline(thr, color=STATUS["warning"], lw=1.2, ls="--")
    ax.set(xlabel="z: score in control standard deviations" + (" (map minus decoy)" if decoy else ""),
           ylabel="particles")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    grid_y(ax)
    if shares:
        ax = axes[0, 1]
        sh = sorted(shares, key=lambda c: -c["fit"])
        x = np.arange(len(sh))
        f = np.array([c["fit"] for c in sh])
        ax.bar(x, f, color=[T.series[0] if c["lo"] > bar else T.series[1] for c in sh], width=0.8)
        ax.errorbar(x, f, yerr=[f - [c["lo"] for c in sh], [c["hi"] for c in sh] - f], fmt="none",
                    ecolor=T.ink3, lw=0.8)
        ax.axhline(bar, color=STATUS["warning"], lw=1.0, ls="--")
        ax.set(xlabel="2D class (sorted)", ylabel="share of particles that fit", xticks=[])
        note(ax, f"{sum(c['lo'] > bar for c in sh)} of {len(sh)} classes proposed")
        grid_y(ax)
    fig.savefig(path)
