# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Denoise job ("Denoise micrographs / tomograms"): Noise2Noise denoising of micrographs (2D) and tomograms (3D), trained
in minutes on the job's own data and applied to every micrograph / tomogram of its input, also while that input still
runs (scheduler.FOLLOWS).

Noise2Noise (Lehtinen et al. 2018): a network f trained to map one noisy image of an object to another noisy image of
the same object, with independent zero-mean noise, minimises E|f(x1) - x2|^2 = E|f(x1) - s|^2 + E|n2|^2: the same
minimiser as training against the clean signal s, which is never seen. The two images are the dose-weighted sums of the
even and of the odd frames of each movie (Topaz-Denoise: Bepler et al. 2020) and the half tomograms reconstructed from
them (cryoCARE: Buchholz et al. 2019). This module is our own code; it does not copy those programs.

    2D  input: a MotionCtf job (or a Curate / Starred / BestMicrographs job's set of its micrographs). The even / odd
        sums of the training micrographs come from the MotionCtf job's data/NNN/Halves (MotionSettings.keep_halves:
        the first 64 micrographs by default, Fourier-binned to HALVES_APIX_A) or, for micrographs without them (jobs
        made before the setting), from the movies again (pipeline._motion, as Polish reads them). Training and
        denoising at apix_a (default DEFAULT_APIX_2D: a picture for looking and picking). Every micrograph is denoised
        from its full dose-weighted sum (its MRC file), so the halves are needed only for the training micrographs.
    3D  input: a TomoReconstruct job with half tomograms (its default). Training on the two halves at the tomogram's
        voxel; each tomogram denoised from the full tomogram (default) or from its halves, the two predictions averaged
        (setting inference). Measured on synthetic data with a known truth (scripts/denoise_eval.py inference, the
        network trained on halves): mean squared error in half-noise units, 2D full 0.0077 / halves 0.0077 / one half
        0.0119 / raw full sum 0.50; 3D full 0.239 / halves 0.244 / one half 0.478 / raw 0.50 - the full input is as good
        or better and needs one pass instead of two.

Units: every image is put in units of the noise of ONE half (sigma_half, measured in a high-frequency band where noise
dominates: noise_sigma). A full sum f = e + o has twice the signal and sqrt(2) x the noise of a half, so the network
gets (f / 2 - mean) / sigma_half: the half's signal level with 1 / sqrt(2) of its noise. The written output is in
these units (mean 0): for display, picking and segmentation.

What it must never be used for: particle images, reconstructions, refinements or any measurement of resolution. A
denoised image is the network's estimate, not data - its noise is no longer independent between halves and its
spectrum is the network's. No particle job takes a Denoise job as an input (holds nothing; Extract / Pick inputs name
their types).

Held-out check (the honest measure): the last `held_out` training micrographs / tomograms are not trained on (none, or one
item: the last eighth of each training item in y instead). For them
the network denoises the even half, and the result is compared with the raw odd half (and the other way): since the
odd half's noise is independent of everything the network saw, E|D(e) - o|^2 - E|n_o|^2 = E|D(e) - s|^2, the error of
the denoised half against the (unknown) truth, and E|e - o|^2 / 2 = E|n|^2 the raw half's. The held-out data is split
in two along x (selection_split): the left halves choose the checkpoint kept, the right halves are scored. Their ratio
(error_ratio; < 1 is a gain, in dB as gain_db) and the Fourier ring / shell correlation of D(e) with o against e with o
(frc_*) are in the summary and denoise_heldout.png.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import shutil
import threading
import time
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import pathmap
from . import gpu
from .jobspec import params_of, settings_of
from .project import Job, Project, logged, on_job_gpu

DEFAULT_APIX_2D = 3.0       # Å: the working pixel of micrographs (a picture for looking and picking)
NET_FILE = "denoise_net.pt"
NET_VERSION = 2             # 2: config has residual / inputs (version-1 files load as residual one-input networks)
GENERAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "denoise.pt")   # the shipped general network
FINETUNE_TIME_S = 60.0      # fine-tuning the general network on a job's own sums (s; time_s overrides it)
FINETUNE_LR = 1e-4          # its Adam rate (the general network is near its optimum: a full rate first undoes it)
FINETUNE_WARM = 50
NOISE_BAND = (0.6, 0.95)    # x Nyquist: the band whose mean power gives the noise level (noise_sigma)
LR = 3e-4                   # Adam's learning rate. 1e-3 diverged at random: on TS_026 (CryoET
                            # Data Portal 10000, our deconvolved 13.48 A half tomograms) 3,000 steps of seeds 0 / 1 / 2
                            # spiked to loss 14 / 41 (NaN from step 161) / 203 within 30 steps of reaching full rate,
                            # activations climbing to the float16 limit (65,504) while the weight norm rose 15 %; in
                            # float32 the same runs diverged to 1e8-1e10 (not a float16 problem); clipping at 1 did not
                            # stop it (Adam's step does not scale with the gradient). At 3e-4: no spike in any seed,
                            # last-500-step loss 0.90 vs 0.93 for the 1e-3 runs that survived
MIN_STEPS, MAX_STEPS = 200, 20000
VAL_PATCHES = 32            # fixed held-out patches for the loss curve
TIMING_STEPS = (30, 80)     # train(timing="warm"): the step time measured between these steps (after the one-off costs
                            # of a process's first GPU work)
WARM_STEPS = 200            # learning-rate warm-up (steps)
GRAD_CLIP = 1.0             # gradient norm clipped to this (after loss-scale unscaling): keeps one outlier batch (gold
                            # beads at 40-60 x the half noise in the HIV tomograms) from moving Adam's moments
STALL_STEPS = 20            # this many non-finite steps in a row: back to the best weights, learning rate halved
VAL_STRIP = 8               # no held-out items: the last 1 / VAL_STRIP of every training item in y is held out
NOTHING_DB = 0.2            # held-out gain below this (dB): the network learned nothing (warned; trained once more)
PROGRESS_S = 20.0
HOST_SHARE = 0.4            # training pairs: in host RAM up to this share of the available memory (float32 as loaded;
                            # _Pairs' float16 copy too), beyond it memory-mapped in data/NNN/denoise_pairs (spill_pair)
                            # - 20 large tomograms took > 100 GB of float32


# --------------------------------------------------------------------------------------------- the network
class _Block(nn.Module):
    def __init__(self, dim: int, i: int, o: int):
        super().__init__()
        C = nn.Conv2d if dim == 2 else nn.Conv3d
        self.a, self.b = C(i, o, 3, padding=1), C(o, o, 3, padding=1)

    def forward(self, x):
        return F.leaky_relu(self.b(F.leaky_relu(self.a(x), 0.1)), 0.1)


class UNet(nn.Module):
    """A small U-Net for 2D or 3D: `levels` poolings (average), widths width x 1, 2, 4, 4 ..., skip connections by
    concatenation, nearest-neighbour upsampling; the output is the last input channel plus a correction (residual
    learning: the network models the noise to take away) - the image itself, or with inputs 2 (the image and its own
    Wiener estimate, net_input) that estimate; residual False: the correction alone. No normalisation layers
    (statistics of a batch of patches are not those of a whole image at inference)."""

    def __init__(self, dim: int = 2, width: int = 32, levels: int = 3, residual: bool = True, inputs: int = 1):
        super().__init__()
        self.dim, self.width, self.levels, self.residual = int(dim), int(width), int(levels), bool(residual)
        self.inputs = int(inputs)                     # 2: the image and its own Wiener estimate (wiener_filter)
        w = [width * min(2 ** k, 4) for k in range(levels + 1)]
        self.enc = nn.ModuleList([_Block(dim, self.inputs if k == 0 else w[k - 1], w[k]) for k in range(levels + 1)])
        self.dec = nn.ModuleList([_Block(dim, w[k + 1] + w[k], w[k]) for k in reversed(range(levels))])
        C = nn.Conv2d if dim == 2 else nn.Conv3d
        self.head = C(w[0], 1, 1)
        nn.init.zeros_(self.head.weight)              # residual: the identity at the start; direct: 0 (the mean)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        pool = F.avg_pool2d if self.dim == 2 else F.avg_pool3d
        skips, h = [], x
        for k, e in enumerate(self.enc):
            h = e(h if k == 0 else pool(h, 2))
            skips.append(h)
        h = skips.pop()
        for d in self.dec:
            s = skips.pop()
            h = d(torch.cat([F.interpolate(h, size=s.shape[2:], mode="nearest"), s], 1))
        return x[:, -1:] + self.head(h) if self.residual else self.head(h)

    @property
    def multiple(self) -> int:
        return 2 ** self.levels

    def config(self) -> dict:
        return dict(dim=self.dim, width=self.width, levels=self.levels, residual=self.residual, inputs=self.inputs)


def save_network(path: str, net: UNet, info: dict, half: bool = False):
    """The network's config, weights and info in one file; half: weights stored as float16 (a shipped model: half
    the size; loaded back as float32)."""
    tmp = f"{path}.tmp{os.getpid()}"
    st = {k: (v.half() if half and v.is_floating_point() else v).cpu() for k, v in net.state_dict().items()}
    torch.save(dict(version=NET_VERSION, config=net.config(), state=st, info=info), tmp)
    pathmap.replace(tmp, path)


def load_network(path: str, device="cpu") -> tuple[UNet, dict]:
    from .safeload import torch_load    # (safeload.check_checkpoint first: an allowlist of its own)
    d = torch_load(path, map_location="cpu")     # (plain types only: a file of another job runs
    net = UNet(**d["config"])                                        # no code when it is read)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in d["state"].items()})
    return net.to(device).eval(), dict(d.get("info") or {})


# --------------------------------------------------------------------------------------------- images and units
def binned_pixel(n: int, apix: float, apix_out: float) -> float:
    """The pixel fourier_bin gives an axis of n pixels at apix asked for apix_out (never finer than apix)."""
    if apix_out <= apix * 1.001:
        return float(apix)
    return float(apix * n / max(2, int(round(n * apix / apix_out / 2)) * 2))


def finite_or_mean(x: torch.Tensor) -> torch.Tensor:
    """x with its non-finite pixels (a bad pixel of an imported micrograph) set to the mean of the others - before
    any Fourier binning, which would spread one NaN over the whole image; no finite pixel: ValueError."""
    fin = torch.isfinite(x)
    if bool(fin.all()):
        return x
    if not bool(fin.any()):
        raise ValueError("no finite pixel")
    return torch.where(fin, x, x[fin].mean())


def fourier_bin(x: torch.Tensor, apix: float, apix_out: float) -> tuple[torch.Tensor, float]:
    """Exact Fourier binning (cropping) of a 2D or 3D array to about apix_out (never finer than it is): (array, its
    pixel size along the first axis). Sizes stay even."""
    if apix_out <= apix * 1.001:
        return x.float(), float(apix)
    shp = x.shape
    out = [max(2, int(round(n * apix / apix_out / 2)) * 2) for n in shp]
    ax = tuple(range(-x.dim(), 0))
    ft = torch.fft.rfftn(x.float(), dim=ax, norm="forward")
    for d in range(x.dim() - 1):                     # full axes: keep the lowest |k| (positive then negative)
        n, m = shp[d], out[d]
        hp, hn = (m + 1) // 2, m // 2
        idx = torch.cat([torch.arange(hp), torch.arange(n - hn, n)]).to(x.device)
        ft = ft.index_select(d, idx)
    ft = ft.narrow(x.dim() - 1, 0, out[-1] // 2 + 1)
    return torch.fft.irfftn(ft, s=out, dim=ax, norm="forward"), float(apix * shp[0] / out[0])


def _kgrid(shape, dev) -> torch.Tensor:
    """|k| in units of Nyquist (0..~1.4) of an rfftn grid of this shape."""
    ks = [torch.fft.fftfreq(n, device=dev) * 2 for n in shape[:-1]] + [torch.fft.rfftfreq(shape[-1], device=dev) * 2]
    g = torch.meshgrid(*ks, indexing="ij")
    return torch.sqrt(sum(a * a for a in g))


def noise_sigma(x: torch.Tensor, band=NOISE_BAND, max_side: int = 0) -> float:
    """The noise standard deviation of an image / volume, from its mean power in a high-frequency band (where the
    noise dominates the signal): sqrt(mean |X(k)|^2 * N) over band[0]..band[1] x Nyquist, X = the unitary spectrum.
    max_side: a central crop of at most this many pixels per side (a tomogram: its middle) is measured."""
    if max_side:
        sl = tuple(slice(max(0, (n - max_side) // 2), max(0, (n - max_side) // 2) + min(n, max_side)) for n in x.shape)
        x = x[sl]
    x = x.float() - x.float().mean()
    ft = torch.fft.rfftn(x, norm="ortho")
    k = _kgrid(x.shape, x.device)
    m = (k >= band[0]) & (k <= band[1])
    return float(torch.sqrt((ft.abs() ** 2)[m].mean()).clamp_min(1e-12))


def _mean(x: torch.Tensor) -> float:
    return float(x.float().mean())


def wiener_filter(x: torch.Tensor, smooth_px: float = 2.0, noise: float = 1.0) -> torch.Tensor:
    """A linear estimate of the signal in an image in half-noise units (2D) from its own power spectrum: the 2D power
    spectrum smoothed by a Gaussian of smooth_px Fourier pixels (so CTF rings and astigmatism stay), less white noise
    of power `noise` per pixel (1 for a half; 1 / 2 for a full sum's (f / 2)), gives the signal power S and the
    weights S / (S + N) - a Wiener filter that follows each micrograph's defocus and ice. The mean is kept."""
    xf = x.float()
    mu = xf.mean()                                   # (the mean out first: its power in the DC term would leak into
    X = torch.fft.fft2(xf - mu, norm="ortho")        # the lowest shells by the smoothing - a held-out strip's mean)
    P = X.abs() ** 2
    h, w = x.shape
    L = math.sqrt(h * w)                             # the kernel isotropic in physical frequency (non-square images:
    ky = torch.fft.fftfreq(h, device=x.device)[:, None] * L     # smooth_px Fourier pixels of the geometric-mean side)
    kx = torch.fft.fftfreq(w, device=x.device)[None, :] * L
    g = torch.exp(-0.5 * (ky ** 2 + kx ** 2) / smooth_px ** 2)      # the kernel on the spectrum's own grid
    g = g / g.sum()
    Ps = torch.fft.ifft2(torch.fft.fft2(P) * torch.fft.fft2(g)).real.clamp_min(0)   # circular smoothing of P
    S = (Ps - noise).clamp_min(0)
    W = S / (S + noise)
    return torch.fft.ifft2(X * W, norm="ortho").real + mu


NOISE_SHELLS = 32           # radial shells of noise_shape (to Nyquist)
WHITE_MIN = 0.8             # noise_shape: a profile whose low / middle shells (0.1 - 0.5 Nyquist) fall below this x the
                            # noise band's level is not white: those micrographs are whitened (whiten) before the network


def radial_power(x: torch.Tensor, n_shell: int = NOISE_SHELLS) -> np.ndarray:
    """Mean power of a 2D image per radial shell (0 .. Nyquist, n_shell shells; the corners out), unitary spectrum."""
    P = torch.fft.rfft2(x.float(), norm="ortho").abs() ** 2
    k = _kgrid(x.shape, x.device)
    sh = (k * n_shell).long().flatten()
    m = sh < n_shell
    wd = gpu.wide(x.device)                        # float64; float32 on MPS (no float64 there)
    tot = torch.zeros(n_shell, dtype=wd, device=x.device).index_add_(0, sh[m], P.flatten()[m].to(wd))
    cnt = torch.zeros_like(tot).index_add_(0, sh[m], torch.ones_like(tot[:1]).expand(int(m.sum())))
    return (tot / cnt.clamp_min(1)).cpu().numpy()


def noise_shape(profiles: list) -> np.ndarray | None:
    """The noise spectrum's shape of micrographs without even / odd sums, from their radial power spectra (radial_power
    of each, at the working pixel): per shell the 20th percentile over the micrographs - the signal changes from one
    micrograph to the next, the noise of one processing does not - relative to the noise band (NOISE_BAND). A
    micrograph dose-weighted with weights that sum to one at every frequency (rather than Celeris's sum of squares)
    has noise that rises with frequency: the network, trained on white noise, then takes that rise for signal at low
    frequencies and noise at high ones (TMV, EMPIAR-13339's MotionCorr micrographs: power 0.1 - 0.15 x the noise band's
    below 0.3 Nyquist). None: white within WHITE_MIN (nothing to do)."""
    if not profiles:
        return None
    a = np.percentile(np.stack(profiles), 20, axis=0)
    n = len(a)
    k = (np.arange(n) + 0.5) / n
    band = (k >= NOISE_BAND[0]) & (k <= NOISE_BAND[1])
    a = a / max(float(a[band].mean()), 1e-12)
    mid = (k >= 0.1) & (k <= 0.5)
    if float(a[mid].min()) >= WHITE_MIN:
        return None
    return np.clip(a, 0.02, None)


def whiten(x: torch.Tensor, shape, inverse: bool = False) -> torch.Tensor:
    """x with its spectrum divided by the noise shape's square root (linear in |k| between shell centres; the mean
    kept): white noise at the noise band's level. inverse: multiplied instead (the denoised image back in the
    micrograph's own spectral balance)."""
    if shape is None:
        return x
    sh = torch.as_tensor(np.asarray(shape, np.float32), device=x.device)
    n = len(sh)
    k = (_kgrid(x.shape, x.device) * n - 0.5).clamp(0, n - 1)
    i0 = k.floor().long().clamp_max(n - 1)
    i1 = (i0 + 1).clamp_max(n - 1)
    f = k - i0
    w = (sh[i0] * (1 - f) + sh[i1] * f).clamp_min(1e-3)
    w = w.sqrt() if inverse else w.rsqrt()
    w[(0,) * x.dim()] = 1.0
    return torch.fft.irfft2(torch.fft.rfft2(x.float()) * w, s=x.shape)


BALANCE_SHELLS = 64         # balance_halves: radial shells of the halves' power ratio (to Nyquist)


def balance_halves(e: torch.Tensor, o: torch.Tensor, max_side: int = 0) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """The even and odd halves made alike frequency by frequency. Dose weighting gives every odd frame the weight of
    the even frame before it times exp(-a(k) / 2) (a = dose per frame / critical exposure: preprocess.dose_weights), so
    the odd sum is the even sum attenuated by r(k) = W_odd / W_even in signal and by r^2 in noise power: the halves'
    power ratio P_odd / P_even is r^2 at every frequency, signal or noise (exactly for an even frame count; about 10 %
    at 6 Å for 40 frames, 18 - 32 % for an 8-frame tilt movie). e sqrt(r) and o / sqrt(r) then hold the same signal
    and the same noise - what Noise2Noise's target and the held-out identity assume - and the Wiener input's noise level
    (1 per half after normalise_pair) holds for both. r from the pair's own radial power spectra (BALANCE_SHELLS shells
    to Nyquist, 3-shell running mean, 0.5 - 2; 3D: measured on a central crop of max_side), applied to the whole
    image / volume; the mean is kept. Returns (e', o', info: the ratio near Nyquist)."""
    def crop(x):
        if not max_side:
            return x
        sl = tuple(slice(max(0, (n - max_side) // 2), max(0, (n - max_side) // 2) + min(n, max_side)) for n in x.shape)
        return x[sl]
    n_sh = BALANCE_SHELLS
    pw = []
    for x in (crop(e), crop(o)):
        x = x.float()
        P = torch.fft.rfftn(x - x.mean(), norm="ortho").abs() ** 2
        sh = (_kgrid(x.shape, x.device) * n_sh).long().clamp_max(n_sh).flatten()
        wd = gpu.wide(x.device)                    # (float32 on MPS)
        pw.append(torch.zeros(n_sh + 1, dtype=wd, device=x.device).index_add_(0, sh, P.flatten().to(wd)))
    r = torch.sqrt(pw[1] / pw[0].clamp_min(1e-30))
    r[0] = 1.0
    r = torch.cat([r[:1], F.avg_pool1d(r[None, None, 1:].float(), 3, 1, 1, count_include_pad=False)[0, 0].to(r.dtype)])
    r = torch.nan_to_num(r, nan=1.0).clamp(0.5, 2.0).float()
    out = []
    for x, pwr in ((e, 0.5), (o, -0.5)):
        xf = x.float()
        k = (_kgrid(xf.shape, xf.device) * n_sh).long().clamp_max(n_sh)
        f = r.to(xf.device)[k] ** pwr
        out.append(torch.fft.irfftn(torch.fft.rfftn(xf) * f, s=xf.shape))
    hi = r[int(NOISE_BAND[0] * n_sh):int(NOISE_BAND[1] * n_sh)]
    return out[0], out[1], dict(odd_even_power_ratio_high=round(float(hi.mean()) ** 2, 4))


def normalise_pair(e: torch.Tensor, o: torch.Tensor, max_side: int = 0, balance: bool = False
                   ) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Even / odd halves in units of one half's noise (each about its own mean). balance: the halves made alike
    first (balance_halves)."""
    info = {}
    if balance:
        e, o, info = balance_halves(e, o, max_side)
    s = math.sqrt(0.5 * (noise_sigma(e, max_side=max_side) ** 2 + noise_sigma(o, max_side=max_side) ** 2))
    return (e - _mean(e)) / s, (o - _mean(o)) / s, dict(info, sigma_half=s)


def normalise_full(f: torch.Tensor, max_side: int = 0) -> tuple[torch.Tensor, dict]:
    """A full sum (= even + odd) as the network's input: f / 2 about its mean, in units of one half's noise, which is
    the full sum's noise / sqrt(2) (module docstring)."""
    s = noise_sigma(f, max_side=max_side) / math.sqrt(2.0)
    return (0.5 * (f - _mean(f))) / s, dict(sigma_half=s)


# --------------------------------------------------------------------------------------------- applying the network
def _autocast(dev):
    return torch.autocast(dev.type if gpu.is_gpu(dev) else "cpu", dtype=torch.float16, enabled=gpu.is_gpu(dev))


def tile_size(net: UNet, dev, shape) -> int:
    """The largest tile (pixels / voxels per side, a multiple of the network's) whose activations fit in a quarter of
    the free GPU memory (~ width x 14 bytes per pixel at the first level in float16, measured)."""
    from .engine import gpu_free
    m = net.multiple
    free = gpu_free(dev) if gpu.is_gpu(dev) else 2e9
    per = net.width * 14.0 * (2 if net.dim == 3 else 1)
    t = int((0.25 * free / per) ** (1.0 / net.dim))
    t = max(m * 4, min(t, 2048 if net.dim == 2 else 256))
    big = max(shape)
    t = min(t, ((big + m - 1) // m) * m + 2 * m)
    return max(m * 2, (t // m) * m)


def symmetry_ops(dim: int) -> list:
    """The symmetry operations the training augments with, as (forward, inverse) pairs of functions on an image /
    volume: 2D the 8 of the square (4 turns x mirror); 3D the identity and the inversion through the centre (all
    three axes flipped): the inversion maps k to -k, and a real volume's missing wedge holds -k with k, so any wedge
    - asymmetric tilt ranges and tilted lamellae too - is kept; a single flip or a turn would mirror or move it.
    Each is exact (a permutation of pixels), so Noise2Noise holds under every one."""
    ops = []
    if dim == 2:
        for k in range(4):
            for m in (False, True):
                def fw(x, k=k, m=m):
                    x = torch.rot90(x, k, (-2, -1))
                    return x.flip(-1) if m else x

                def bw(y, k=k, m=m):
                    y = y.flip(-1) if m else y
                    return torch.rot90(y, -k, (-2, -1))
                ops.append((fw, bw))
    else:
        for ax in ([], [-3, -2, -1]):
            op = (lambda x, ax=ax: x.flip(ax) if ax else x)
            ops.append((op, op))
    return ops


def net_input(net: UNet, x: torch.Tensor, noise: float = 1.0) -> torch.Tensor:
    """What the network reads: (channels, *shape) - the image, and for a two-input network its own Wiener estimate
    (wiener_filter at the image's noise level: 1 for a half, 1 / 2 for a full sum in half-noise units)."""
    x = x.float()
    if getattr(net, "inputs", 1) == 2:
        return torch.stack([x, wiener_filter(x, noise=noise)])
    return x[None]


@torch.no_grad()
def apply_net(net: UNet, x: torch.Tensor, dev, tile: int | None = None, overlap: int | None = None,
              tta: bool = False, noise: float = 1.0) -> torch.Tensor:
    """The network on a whole image / volume x (normalised; any device), tiled with overlap (each tile's border of
    `overlap` thrown away), reflection-padded at the edges; a tile whose float16 pass overflows is run again in float32.
    tta: the mean of the network over the 8 symmetry operations (symmetry_ops: each applied to the input, the output
    turned back), 8x the time. noise: the input's noise level in half-noise units (two-input networks: net_input).
    Returns float32 on the CPU."""
    if tta:
        out = None
        for fw, bw in symmetry_ops(net.dim):
            y = bw(apply_net(net, fw(x), dev, tile, overlap, noise=noise))
            out = y if out is None else out.add_(y)
        return out.div_(len(symmetry_ops(net.dim)))
    dim = net.dim
    m = net.multiple
    if tile is None:
        tile = tile_size(net, dev, x.shape)
    if overlap is None:
        overlap = max(m, (min(tile // 6, 32 if dim == 2 else 16) // m) * m)
    shape = tuple(x.shape)
    tiles, cores, pads = [], [], []
    for n in shape:                                   # per axis: tile, core and how many
        t = min(tile, ((n + 2 * overlap + m - 1) // m) * m)
        c = t - 2 * overlap
        k = max(1, math.ceil(n / c))
        tiles.append(t)
        cores.append(c)
        pads.append((overlap, k * c - n + overlap))
    xin = net_input(net, x.to(dev) if net.inputs > 1 else x, noise).cpu()[None]
    pad = [p for lr in reversed(pads) for p in lr]
    mode = "reflect" if all(max(p) < n for p, n in zip(pads, shape)) else "replicate"
    xin = F.pad(xin, pad, mode=mode)
    out = torch.empty(shape, dtype=torch.float32)
    counts = [math.ceil(n / c) for n, c in zip(shape, cores)]
    for idx in np.ndindex(*counts):
        src = tuple(slice(i * c, i * c + t) for i, c, t in zip(idx, cores, tiles))
        blk = xin[(slice(None), slice(None)) + src].to(dev, non_blocking=True)
        with _autocast(dev):
            y = net(blk)
        y = y.float()[0, 0]
        if not bool(torch.isfinite(y).all()):        # float16 overflow in the activations: this tile in float32
            y = net(blk.float()).float()[0, 0]
        core = tuple(slice(overlap, overlap + min(c, n - i * c)) for i, c, n in zip(idx, cores, shape))
        dst = tuple(slice(i * c, i * c + min(c, n - i * c)) for i, c, n in zip(idx, cores, shape))
        out[dst] = y[core].cpu()
    return out


# --------------------------------------------------------------------------------------------- training
class _Pairs:
    """Training pairs (even, odd) in half-noise units, kept on the GPU when they fit (float16), else on the host;
    random patches with random symmetry operations (2D: the 8 of the square; 3D: flips of x, y and z only - a turn
    about z would move the missing wedge) and a random direction (even -> odd or odd -> even)."""

    def __init__(self, pairs: list, dim: int, dev, patch: int, seed: int = 0, groups=None, augment: bool = True,
                 inputs: int = 1, spill_dir: str = ""):
        from .engine import _host_available, gpu_free
        self.dim, self.dev, self.patch, self.augment = dim, dev, patch, augment
        nbytes = sum(2 * e.numel() * 2 * inputs for e, _ in pairs)
        where = dev if (gpu.is_gpu(dev) and nbytes < 0.4 * gpu_free(dev)) or not gpu.is_gpu(dev) else torch.device("cpu")
        spilled = where.type == "cpu" and nbytes > HOST_SHARE * _host_available() and \
            all(e.device.type == "cpu" for e, _ in pairs)
        # every half is a list of channels (the image; for two-input networks also its own Wiener estimate, made on
        # the whole image); patches are cut from each channel as it is and stacked
        self.pairs = []
        for i, (e, o) in enumerate(pairs):
            if spilled:                              # no float16 copy on the host: patches cut from the pairs as they
                he, ho = [e], [o]                    # are (memory-mapped: spill_pair) and made float16 one by one
            else:
                he, ho = [e.to(where, torch.float16)], [o.to(where, torch.float16)]
            if inputs == 2:
                we, wo = (wiener_filter(torch.as_tensor(h).to(dev).float().clone()) for h in (e, o))   # (a fresh
                #   copy: the FFT of a memory-mapped array can differ from that of the same values in RAM in the last bit)
                if spilled and spill_dir:            # the Wiener channels spilled beside the pairs
                    we, wo = spill_pair(os.path.join(spill_dir, "wiener"), i, we, wo)
                else:                                # (no folder for them: float16 on the host)
                    we, wo = we.to(where, torch.float16), wo.to(where, torch.float16)
                he.append(we)
                ho.append(wo)
            self.pairs.append((he, ho))
        self.weights = np.array([max(1, np.prod([max(1, n - patch + 1) for n in he[0].shape]))
                                 for he, _ in self.pairs], float)
        if groups is not None:                       # every group (data set) sampled equally, by area within it
            g = np.asarray(groups)
            for k in np.unique(g):
                self.weights[g == k] /= self.weights[g == k].sum()
        self.weights /= self.weights.sum()
        self.rng = np.random.default_rng(seed)

    def batch(self, b: int) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        p = self.patch
        for _ in range(b):
            i = int(self.rng.choice(len(self.pairs), p=self.weights))
            e, o = self.pairs[i]
            st = [int(self.rng.integers(0, max(1, n - p + 1))) for n in e[0].shape]
            sl = tuple(slice(s, s + p) for s in st)
            a = torch.stack([torch.as_tensor(ch[sl]).to(torch.float16) for ch in e])     # (no copy when float16)
            c = torch.stack([torch.as_tensor(ch[sl]).to(torch.float16) for ch in o])
            if self.rng.random() < 0.5:
                a, c = c, a
            xs.append(a)
            ys.append(c[:1])                         # the target: the other half itself
        x = torch.stack(xs).to(self.dev, torch.float32, non_blocking=True)
        y = torch.stack(ys).to(self.dev, torch.float32, non_blocking=True)
        return self._augment(x, y)

    def _augment(self, x, y):
        if not self.augment:
            return x, y
        ax = list(range(2, 2 + self.dim))
        if self.dim == 2:
            flips = [a for a in ax if self.rng.random() < 0.5]
        else:                                        # 3D: the inversion only (symmetry_ops: keeps any missing wedge)
            flips = ax if self.rng.random() < 0.5 else []
        if flips:
            x, y = x.flip(flips), y.flip(flips)
        if self.dim == 2 and x.shape[-1] == x.shape[-2]:
            k = int(self.rng.integers(0, 4))
            if k:
                x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
        return x, y


def planned_steps(time_s: float, done: int, elapsed: float, dt: float) -> int:
    """The steps of a run with a time budget: `done` steps taken in `elapsed` s, dt s a step from now on (between
    MIN_STEPS and MAX_STEPS). With dt = elapsed / done (train's timing "first") it is time_s / dt; when the first steps
    held one-off costs, that dt is too long and the run ends early - timing "warm" measures dt after them."""
    return int(min(MAX_STEPS, max(MIN_STEPS, done + (time_s - elapsed) / max(dt, 1e-6))))


def train(net: UNet, pairs: list, val_pairs: list, dev, patch: int, batch: int, time_s: float, steps: int = 0,
          seed: int = 0, log=print, progress=None, lr: float | None = None, loss: str = "l2", augment: bool = True,
          groups=None, warm: int = WARM_STEPS, val_every: int = 50, val_patches: int = VAL_PATCHES,
          spill_dir: str = "", timing: str = "first") -> dict:
    """Noise2Noise training of net (in place) on `pairs` [(even, odd)] in half-noise units: MSE of the prediction from
    one half against the other, Adam with a warm-up (WARM_STEPS) and a cosine decay over the run, the gradient norm
    clipped at GRAD_CLIP; steps 0 = as many as time_s allows (between MIN_STEPS and MAX_STEPS), the step time
    measured (timing) "first": over the first TIMING_STEPS[0] steps from the start - which hold the process's one-off
    GPU costs (kernel selection, the first allocations), so a job's first training ran 13-62 % of its time_s;
    "warm": between steps TIMING_STEPS[0] and [1], the steps left from the time left. A fixed set of held-out patches
    (val_pairs) gives the loss curve every 50 steps, and the weights with the lowest held-out loss are the ones
    kept. Mixed precision (float16 with loss scaling) on a GPU, the loss in float32; a step whose loss or gradient
    is not finite is skipped, and STALL_STEPS of them in a row put the best weights back with the learning rate
    halved. Returns the history (hist["finite"]: the kept network is finite)."""
    torch.manual_seed(seed)
    LR = lr if lr else globals()["LR"]              # this run's rate (the module's LR when none is given)
    data = _Pairs(pairs, net.dim, dev, patch, seed, groups=groups, augment=augment, inputs=net.inputs,
                  spill_dir=spill_dir)
    val = None
    if val_pairs:
        vd = _Pairs(val_pairs, net.dim, dev, patch, seed + 1, inputs=net.inputs)
        n_val = max(8, int(val_patches))
        vb = [vd.batch(8) for _ in range(max(1, n_val // 8))]
        val = (torch.cat([v[0] for v in vb]), torch.cat([v[1] for v in vb]))
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    lossf = F.mse_loss if loss == "l2" else F.l1_loss
    scaler = torch.amp.GradScaler(dev.type if gpu.is_gpu(dev) else "cpu", enabled=gpu.is_gpu(dev))
    total = int(steps) if steps else None
    hist = dict(step=[], train=[], val=[], t=[], val_raw=None, skipped=0, restored=0, best_step=None)
    if val is not None:
        hist["val_raw"] = float(((val[0][:, :1] - val[1]) ** 2).mean())
    t0 = time.time()
    run, n_run, it = 0.0, 0, 0
    est_at, every = 30, int(val_every)
    lr_scale, bad_run = 1.0, 0
    best = dict(val=math.inf, state=None, step=None)
    start_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

    def lr_at(i):
        tot = total or max(MIN_STEPS, 10 * warm)
        w = min(1.0, (i + 1) / max(1, min(warm, max(1, tot // 5))))
        return LR * lr_scale * w * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, i / tot))))

    def val_loss():
        if val is None:
            return None
        net.eval()
        with torch.no_grad(), _autocast(dev):
            ls = [float(((net(val[0][i:i + 8]).float() - val[1][i:i + 8]) ** 2).mean()) for i in range(0, len(val[0]), 8)]
        net.train()
        return float(np.mean(ls))

    def finite_net():
        return all(bool(torch.isfinite(p).all()) for p in net.parameters())

    def snapshot():
        return {k: v.detach().clone() for k, v in net.state_dict().items()}

    def restore(why):
        nonlocal opt, lr_scale, bad_run
        if best["state"] is not None:
            net.load_state_dict(best["state"])
        else:                                        # nothing good yet: the weights it started from (the identity
            net.load_state_dict(start_state)         # start of a new network, the general one when fine-tuning)
        lr_scale *= 0.5
        opt = torch.optim.Adam(net.parameters(), lr=LR * lr_scale)
        bad_run = 0
        hist["restored"] += 1
        log(f"[denoise] step {it}: {why}; back to the weights of step {best['step'] or 0}, learning rate x {lr_scale:g}")
    while True:
        for g in opt.param_groups:
            g["lr"] = lr_at(it)
        x, y = data.batch(batch)
        with _autocast(dev):
            pred = net(x)
        loss = lossf(pred.float(), y)
        opt.zero_grad(set_to_none=True)
        it += 1
        if not bool(torch.isfinite(loss)):           # (a float16 forward pass that overflowed): no step
            hist["skipped"] += 1
            bad_run += 1
            why = "a loss"
        else:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
            scale0 = scaler.get_scale() if scaler.is_enabled() else None
            if scaler.is_enabled() or bool(torch.isfinite(gn)):
                scaler.step(opt)                     # (the scaler skips it itself when gn is not finite)
            scaler.update()
            if not bool(torch.isfinite(gn)):
                hist["skipped"] += 1
                if scale0 is None or scaler.get_scale() < 2 ** -10:   # not just the loss scale settling
                    bad_run += 1
                why = "a gradient"
            else:
                bad_run = 0
                run += float(loss.detach())
                n_run += 1
        if bad_run >= STALL_STEPS:
            restore(f"{bad_run} steps in a row with {why} that is not finite")
        if total is None and timing == "warm" and it == TIMING_STEPS[0]:
            gpu.synchronize(dev)
            t_warm = time.time()
        if total is None and (it == est_at if timing != "warm" else it == TIMING_STEPS[1]):
            gpu.synchronize(dev)
            now = time.time()
            dt = (now - t_warm) / (TIMING_STEPS[1] - TIMING_STEPS[0]) if timing == "warm" else (now - t0) / it
            total = planned_steps(time_s, it, now - t0, dt)
            log(f"[denoise] {dt * 1000:.0f} ms a step (batch {batch}, patch {patch}): {total} steps in about "
                f"{total * dt:.0f} s")
        if it % every == 0 or (total is not None and it >= total):
            v = val_loss()
            if v is not None and not math.isfinite(v):
                v = None
                if not finite_net():
                    restore("the weights are not finite")
            elif v is not None and v < best["val"]:
                best.update(val=v, state=snapshot(), step=it)
            hist["step"].append(it)
            hist["train"].append(run / n_run if n_run else None)
            hist["val"].append(v)
            hist["t"].append(round(time.time() - t0, 1))
            run, n_run = 0.0, 0
            if progress is not None and total:
                progress(min(it, total), total)
        if total is not None and it >= total:
            break
        if not steps and time.time() - t0 > 1.5 * time_s + 30:     # a slower GPU than the first steps said
            log(f"[denoise] stopped at {it} steps: over the time budget")
            break
    if best["state"] is not None:
        net.load_state_dict(best["state"])
        hist["best_step"] = best["step"]
    net.eval()
    hist["finite"] = finite_net()
    hist["steps"] = it
    hist["seconds"] = round(time.time() - t0, 1)
    if hist["skipped"] or hist["restored"]:
        log(f"[denoise] {hist['skipped']} steps skipped (not finite), {hist['restored']} restarts from the best weights")
    return hist


NOT_DENOISED = "not denoised (unreadable, or no input for them)"     # the summary warning of items left out


class NonFiniteOutput(RuntimeError):
    """A denoised item came out NaN / inf: the job fails instead of writing it."""


def held_out_strips(pairs: list, patch: int) -> tuple[list, list]:
    """Without held-out items: the last 1 / VAL_STRIP of every pair in y (axis -2; at least a patch, at most a third)
    is held out, the rest trains - so there is always a held-out score and a best checkpoint. Returns (train, val)."""
    trn, val = [], []
    for e, o in pairs:
        n = e.shape[-2]
        h = min(max(n // VAL_STRIP, patch), n // 3)
        if h < 8:                                    # too small to split: in-sample (the curve only)
            trn.append((e, o))
            val.append((e, o))
            continue
        cut = [slice(None)] * e.dim()
        cut[-2] = slice(0, n - h)
        trn.append((e[tuple(cut)], o[tuple(cut)]))
        cut[-2] = slice(n - h, n)
        val.append((e[tuple(cut)].contiguous(), o[tuple(cut)].contiguous()))
    return trn, val


def spill_pair(folder: str, i: int, e: torch.Tensor, o: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A training pair written to float32 files in folder and given back memory-mapped (the same values: training and
    the held-out check read them as they would the pair in RAM; the page cache holds what fits)."""
    from numpy.lib.format import open_memmap
    os.makedirs(folder, exist_ok=True)
    out = []
    for name, t in (("e", e), ("o", o)):
        m = open_memmap(os.path.join(folder, f"{i:04d}{name}.npy"), mode="w+", dtype=np.float32, shape=tuple(t.shape))
        m[...] = t.detach().float().cpu().numpy()
        m.flush()
        out.append(torch.from_numpy(m))
    return out[0], out[1]


def selection_split(val: list, patch: int) -> tuple[list, list, bool]:
    """The held-out pairs split in two along x (the last axis): the first half chooses the checkpoint (train's
    val_pairs: the held-out loss curve, the weights kept), the second is scored (heldout_scores), so the score reported
    is not that of the weights chosen on it. Returns (selection, report, split); when a half would be narrower than a
    training patch the whole set does both (split False: the score is then the selection's own, optimistic)."""
    if not val or any(e.shape[-1] // 2 < patch for e, _ in val):
        return val, val, False
    sel, rep = [], []
    for e, o in val:
        h = e.shape[-1] // 2
        sel.append((e[..., :h], o[..., :h]))
        rep.append((e[..., h:].contiguous(), o[..., h:].contiguous()))
    return sel, rep, True


@dataclass
class Recipe:
    """How a 2D network is trained (training/denoise/denoise_bench.py varies these; the Denoise job's settings map onto them)."""
    apix_a: float = 0.0                 # working pixel (A); 0: DEFAULT_APIX_2D
    width: int = 32
    levels: int = 3
    patch: int = 128
    batch: int = 16
    steps: int = 0                      # 0: from time_s
    time_s: float = 150.0
    lr: float = 0.0                     # Adam's rate; 0: LR
    warm: int = WARM_STEPS
    loss: str = "l2"                    # l2 (the Noise2Noise mean) or l1 (median)
    augment: bool = True                # the 8 symmetry operations of the square on every patch pair
    tta: bool = False                   # inference: mean over the 8 symmetry operations
    val_every: int = 50
    residual: bool = True               # output = input + correction (True) or the network's output alone
    timing: str = "warm"                # train's step timing (warm: measured after the first steps)
    wiener: bool = False                # a second input channel: the image's own Wiener estimate (wiener_filter);
                                        # the output corrects that estimate


def train_recipe(rec: Recipe, pairs: list, dev, seed: int = 0, start: UNet | None = None, groups: bool = False,
                 val_pairs: list | None = None, log=print, progress=None) -> tuple[UNet, dict]:
    """A network trained by rec on pairs [(even, odd)] in half-noise units (groups: a list of such lists, one per data
    set, each sampled equally); start: a network whose weights it starts from (fine-tuning; its config wins over
    rec's width / levels). Held out: val_pairs, else the last 1 / VAL_STRIP of every pair (held_out_strips)."""
    gid = None
    if groups:
        gid = [k for k, g in enumerate(pairs) for _ in g]
        pairs = [p for g in pairs for p in g]
    if val_pairs is None:
        pairs, val_pairs = held_out_strips(pairs, rec.patch)
    if start is not None:
        net = UNet(**start.config()).to(dev)
        net.load_state_dict(start.state_dict())
    else:
        net = UNet(2, rec.width, rec.levels, rec.residual, 2 if rec.wiener else 1).to(dev)
    m = net.multiple
    patch = min(rec.patch, *[min(e.shape) for e, _ in pairs + val_pairs])
    patch = max(m * 2, (patch // m) * m)
    hist = train(net, pairs, val_pairs, dev, patch, rec.batch, rec.time_s, rec.steps, seed, log, progress,
                 lr=rec.lr or None, loss=rec.loss, augment=rec.augment, groups=gid, warm=rec.warm, val_every=rec.val_every,
                 timing=rec.timing,
                 val_patches=max(VAL_PATCHES, 8 * len(val_pairs)))
    return net, hist


# --------------------------------------------------------------------------------------------- held-out scores
def shell_correlation(a: torch.Tensor, b: torch.Tensor, n_shell: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Fourier ring (2D) / shell (3D) correlation of a and b: (shell centres in x Nyquist, correlation). The half
    spectrum's kx = 0 plane holds each frequency and its mate: half weight elsewhere is not needed for a ratio of
    sums over the same shells, but those planes are weighted 1 / 2 as their mates are not stored twice."""
    fa, fb = torch.fft.rfftn(a.float()), torch.fft.rfftn(b.float())
    k = _kgrid(a.shape, a.device)
    w = torch.full_like(k, 2.0)
    w[..., 0] = 1.0
    sh = (k * n_shell).long()
    m = sh < n_shell
    s = sh[m]
    wd = gpu.wide(a.device)                        # float64; float32 on MPS
    z = lambda v: torch.zeros(n_shell, dtype=wd, device=a.device).index_add_(0, s, (v * w)[m].to(wd))
    num, da, db = z((fa * fb.conj()).real), z(fa.abs() ** 2), z(fb.abs() ** 2)
    c = (num / (da.sqrt() * db.sqrt()).clamp_min(1e-30)).cpu().numpy()
    return (np.arange(n_shell) + 0.5) / n_shell, c


def heldout_scores(net: UNet, val_pairs: list, dev, apix: float, tta: bool = False) -> dict:
    """For each held-out pair: the denoised even half against the raw odd half (and the other way), as the module
    docstring says - error_ratio = E|D(h1) - s|^2 / E|n|^2 estimated from E|D(h1) - h2|^2 - E|h2 - s|^2 with
    E|h2 - s|^2 = E|h1 - h2|^2 / 2, gain_db = -10 log10(error_ratio), and the shell correlations FRC(D(h1), h2) /
    FRC(h1, h2) averaged over the items (frequencies as 1/Å)."""
    if not val_pairs:
        return {}
    ratios, fd, fr, items, ccs = [], [], [], [], []
    for e, o in val_pairs:
        de, do = apply_net(net, e, dev, tta=tta), apply_net(net, o, dev, tta=tta)
        e, o = e.float().cpu(), o.float().cpu()
        raw = float(((e - o) ** 2).mean())
        n2 = 0.5 * raw
        err = 0.5 * (float(((de - o) ** 2).mean()) + float(((do - e) ** 2).mean())) - n2
        r = max(err, 1e-6 * n2) / n2 if math.isfinite(err) else math.inf
        ratios.append(r)
        ccs.append(float(torch.corrcoef(torch.stack([de.flatten(), e.flatten()]))[0, 1]))
        k, c1 = shell_correlation(de, o)
        _, c2 = shell_correlation(do, e)
        _, c0 = shell_correlation(e, o)
        fd.append(0.5 * (c1 + c2))
        fr.append(c0)
        fin = math.isfinite(r)
        items.append(dict(error_ratio=round(r, 4) if fin else None, gain_db=round(-10 * math.log10(r), 2) if fin else None))
    fd, fr = np.mean(fd, 0), np.mean(fr, 0)
    k_a = k * 0.5 / apix                              # x Nyquist -> 1/Å
    r = float(np.mean(ratios))

    def band(c, lo_a, hi_a):
        m = (k_a >= 1 / lo_a) & (k_a <= 1 / hi_a)
        return round(float(np.mean(c[m])), 4) if m.any() else None
    hi = max(2 * apix * 1.05, 2 * apix)
    lo_band = (200.0, 40.0) if apix < 8 else (500.0, 100.0)
    mid_band = (40.0, max(hi, 8.0)) if apix < 8 else (100.0, hi)
    fin = math.isfinite(r)
    return dict(error_ratio=round(r, 4) if fin else None, gain_db=round(-10 * math.log10(r), 2) if fin else None,
                items=items, cc_input=round(float(np.mean(ccs)), 5) if np.isfinite(np.mean(ccs)) else None,
                frc_k=np.round(k_a, 5).tolist(), frc_denoised=np.round(fd, 4).tolist(), frc_raw=np.round(fr, 4).tolist(),
                bands=dict(low=list(lo_band), mid=list(mid_band)),
                frc_low=dict(raw=band(fr, *lo_band), denoised=band(fd, *lo_band)),
                frc_mid=dict(raw=band(fr, *mid_band), denoised=band(fd, *mid_band)))


# --------------------------------------------------------------------------------------------- settings
@dataclass
class DenoiseSettings:
    VERSION: ClassVar[int] = 4

    apix_a: float = 0.0                 # working pixel / voxel size (Å): images are Fourier-binned to it; 0: 3 Å for
                                        # micrographs (DEFAULT_APIX_2D), the tomogram's own voxel for tomograms
    train_items: int = 0                # train on the first this many micrographs / tomograms (in the order the input
                                        # made them; at most the input's); 0: 50 micrographs (48 trained + held_out
                                        # 2: DEFAULT_TRAIN_2D), 20 tomograms
    held_out: int = 2                   # of the training items, this many are not trained on: the held-out check
                                        # (module docstring); 0 (or a single item): the last 1/8 of every training
                                        # item in y is held out instead, so there is always a score
    time_s: float = 0.0                 # training time (s); 0: 300 s for micrographs with start scratch
                                        # (SCRATCH_TIME_2D), 150 s when start auto / general falls back to a new network
                                        # (another pixel size), 60 s fine-tuning the general network (FINETUNE_TIME_S),
                                        # 300 s for tomograms. Jobs of settings version < 4 with start scratch: 150 s
                                        # (migrate writes it)
    steps: int = 0                      # training steps; 0: as many as time_s allows
    patch_px: int = 0                   # training patch (pixels per side); 0: 128 (2D), 64 (3D)
    batch: int = 0                      # patches per step; 0: 16 (2D), 4 (3D)
    width: int = 0                      # network size: channels of its first level (x 2, x 4 below); 0: 32 (2D), 16 (3D)
    levels: int = 0                     # poolings of the U-Net; 0: 3
    start: str = "scratch"              # micrographs: scratch = a new network trained on this job's even / odd sums (where
                                        # there are none - micrographs without movies - see no_halves); general = the network shipped with
                                        # Celeris (GENERAL_FILE, trained on several public data sets) fine-tuned on the
                                        # sums, or used as it is without them; auto = general at its 3 Å pixel, scratch
                                        # at any other apix_a (the default of versions < 4). Tomograms always train from
                                        # scratch. Default scratch: 48 micrographs from
                                        # scratch, 300 s, warm timing show particles the fine-tuned general network dims
                                        # on full sums
    network: int = 0                    # an earlier Denoise job whose trained network denoises here: nothing is trained
                                        # (same kind - micrographs or tomograms - and working pixel); 0: train here
    apply: str = "all"                  # all: every micrograph / tomogram; new: those the `network` job has not
                                        # denoised; training: only the training items (a quick look)
    wiener_input: bool = True           # micrographs: the network also reads each micrograph's own Wiener estimate
                                        # (wiener_filter: its smoothed power spectrum less white noise, so the CTF rings
                                        # and the ice of that micrograph) and corrects it; off: the image alone
    balance_halves: bool = True         # the even and odd halves made alike frequency by frequency before training and
                                        # the held-out score (balance_halves: dose weighting makes the odd half the even
                                        # one attenuated at high frequency, so they differ in signal as well as noise)
    tta: bool = False                   # denoise each item in every orientation that keeps it valid (symmetry_ops: 8
                                        # in 2D, 2 in 3D) and average: +0.02 - 0.03 dB held out on T20S / beta-gal, 8x time
    inference: str = "auto"             # what the network denoises: full (the full sum / tomogram), halves (both halves,
                                        # the two predictions averaged; 3D only: micrographs have no halves past the
                                        # training ones); auto: full (as good or better: module docstring)
    curate: int = 0                     # a Curate / Starred / BestMicrographs job: only the micrographs it accepts
                                        # (set from such a job given as the micrographs input)
    seed: int = 0                       # random seed of the training (a run that diverges or learns nothing is
                                        # trained once more with seed + 1)
    step_timing: str = "auto"           # how time_s becomes a number of steps (train's timing): first = measured from
                                        # the start, the process's one-off GPU costs included, so a job's training
                                        # stops after 13-62 % of time_s (2D fine-tuning: 8-16 s of 60 on an idle RTX
                                        # PRO 4500 Blackwell); warm = measured after the first steps (the training takes
                                        # about time_s); auto = warm for micrographs, first for tomograms (3D does
                                        # not spend the full time). Jobs of settings version < 4: first
    no_halves: str = "general"          # micrographs without even / odd sums (imported without movies): general = the
                                        # general network denoises them as it is; fail = the job fails (start scratch in
                                        # jobs of settings version < 4)
    gpus: str = "auto"                  # the GPU (nvidia-smi number) the queue runs it on; "auto": a free one

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        # version 1 trained every network from scratch: such jobs keep doing so
        if from_version < 2:
            params = dict(params, start=params.get("start", "scratch"),
                          wiener_input=params.get("wiener_input", False))
        # version 2 trained on the halves as dose weighting left them
        if from_version < 3:
            params = dict(params, balance_halves=params.get("balance_halves", False))
        # version 3: start auto, 20 training items, the step time measured from the start, 150 s from scratch, and
        # start scratch without even / odd sums failed; train_items 0 meant one item (max(1, 0)). Written out, so that
        # a copy or a rerun (a new job of the current version made from these values) does what the job did
        if from_version < 4:
            ti = params.get("train_items", 20)
            start = params.get("start", "auto")
            params = dict(params, start=start, train_items=ti if ti else 1,
                          step_timing=params.get("step_timing", "first"),
                          no_halves=params.get("no_halves", "general" if start in ("auto", "general") and
                                               params.get("wiener_input", True) and not params.get("width")
                                               and not params.get("levels") else "fail"))
            if params.get("micrographs") and not params.get("time_s") and start == "scratch":
                params["time_s"] = 150.0
        return params


DEFAULT_TRAIN_2D = 50      # micrographs trained on by default (48 + held_out 2)
DEFAULT_TRAIN_3D = 20
SCRATCH_TIME_2D = 300.0    # s from scratch on micrographs (settings version >= 4; 150 s before)


def step_timing(s: DenoiseSettings, dim: int) -> str:
    """train's timing for these settings: step_timing, auto = warm for micrographs, first for tomograms."""
    if s.step_timing == "auto":
        return "warm" if dim == 2 else "first"
    return s.step_timing


def train_count(s: DenoiseSettings, dim: int) -> int:
    """How many items train (the held-out ones among them): train_items, 0 = DEFAULT_TRAIN_2D / DEFAULT_TRAIN_3D."""
    return max(1, int(s.train_items) or (DEFAULT_TRAIN_2D if dim == 2 else DEFAULT_TRAIN_3D))


def _defaults(s: DenoiseSettings, dim: int) -> dict:
    t2 = SCRATCH_TIME_2D if s.start == "scratch" else 150.0   # (auto / general at another pixel: a new network, 150 s)
    return dict(time_s=s.time_s or (t2 if dim == 2 else 300.0), patch=s.patch_px or (128 if dim == 2 else 64),
                batch=s.batch or (16 if dim == 2 else 4), width=s.width or (32 if dim == 2 else 16),
                levels=s.levels or 3)


UI = dict(
    name="Denoise micrographs / tomograms",
    blurb="Trains a small network in a few minutes on your own movies' even and odd frame sums (Noise2Noise, as "
          "Topaz-Denoise) or on the half tomograms (as cryoCARE), then denoises every micrograph or tomogram - also "
          "the new ones while motion correction or reconstruction still runs. For looking, picking (by eye, or "
          "Pick in tomograms on denoised tomograms) and segmentation only: particles, reconstructions and "
          "refinements never read denoised images.",
    needs="Motion-corrected movies (a Motion correction & CTF job, or a Curate / Starred job of it), or a Reconstruct "
          "tomograms job with its half tomograms.",
    typical="After Motion correction & CTF: up to 5 minutes of training from scratch on the first 50 micrographs (48 "
            "trained, 2 held out; beside a running Motion correction job the queue starts it once they exist), then "
            "about a tenth of a second per micrograph. The micrograph pages get a Raw / Denoised switch; the tomogram pages too. "
            "A network trained once denoises other micrographs untrained (Trained network from).",
    inputs={"micrographs": dict(label="Micrographs", help="A Motion correction & CTF job (or a Curate / Starred job: "
                                                          "only the micrographs it keeps). Its movies give the even / "
                                                          "odd frame sums the network learns from."),
            "tomograms": dict(label="Tomograms", help="A Reconstruct tomograms job with half tomograms (its default): "
                                                      "the network learns from the two halves.")},
    fields={
        "apix_a": dict(label="Pixel size (Å)", help="Micrographs are binned to this pixel (Fourier cropping) before "
                       "they are denoised; tomograms too when it is coarser than their voxel. 0: 3 Å for micrographs, "
                       "the tomogram's own voxel.", level="basic", section=""),
        "train_items": dict(label="Train on", help="The first this many micrographs or tomograms (in the order they "
                            "were made) are the training set, the held-out ones included; fewer when there are fewer. "
                            "0: 50 micrographs (48 trained, 2 held out), 20 tomograms. Beside a running Motion "
                            "correction job the training starts once that many micrographs exist (or the job ends).",
                            level="basic", section=""),
        "start": dict(label="Start from", help="scratch: a new network trained on these micrographs' even / odd sums "
                      "(the network that comes with Celeris as it is when there are none: micrographs imported without "
                      "movies). general: the network that comes with Celeris (trained on several public data sets), "
                      "fine-tuned on the sums - faster, but it can show particles fainter. auto: general "
                      "at 3 Å, scratch at any other pixel size. Tomograms always start from scratch.",
                      level="basic", section="",
                      choices=[["scratch", "scratch"], ["general", "general network"], ["auto", "auto"]]),
        "time_s": dict(label="Training time (s)", help="How long the network trains. 0: 300 s from scratch for "
                       "micrographs (less on a fast GPU, which reaches 20,000 steps sooner), 60 s fine-tuning the "
                       "general network, 300 s for tomograms.", level="basic", section=""),
        "network": dict(label="Trained network from", help="A finished Denoise job whose network is used as it is: "
                        "nothing is trained. It must have denoised the same kind of data (micrographs or tomograms) "
                        "at the same pixel size. 0: train here.", level="basic", section="", job_types=("Denoise",)),
        "apply": dict(label="Denoise", help="all: every micrograph / tomogram. new: only those the job of Trained "
                      "network from has not denoised. training: only the training set (a quick look).",
                      level="basic", section="", choices=[["all", "all"], ["new", "new"], ["training", "training set"]]),
        "held_out": dict(label="Held out", help="Training items kept out of the training to measure the gain: the "
                         "denoised even half against the raw odd half, whose noise the network never saw. 0: the last eighth of each "
                         "training item (in y) is held out instead.",
                         level="advanced", section="Training"),
        "steps": dict(label="Training steps", help="How many training steps the network takes; "
                                                       "0 = as many as the training time allows.", level="advanced",
                      section="Training"),
        "patch_px": dict(label="Patch size (pixels)", help="Side of the training patches. 0: 128 (2D), 64 (3D).",
                         level="advanced", section="Training"),
        "batch": dict(label="Patches per step", help="Training patches per step; 0 = 16 (2D) or 4 (3D).",
                      level="advanced", section="Training"),
        "width": dict(label="Network size", help="Channels of the network's first level (twice and four times that "
                      "below). 0: 32 (2D), 16 (3D).", level="advanced", section="Network"),
        "levels": dict(label="Network depth", help="Poolings of the U-Net. 0: 3.", level="advanced", section="Network"),
        "wiener_input": dict(label="Wiener input", help="Micrographs: the network also reads each micrograph's own "
                             "Wiener-filtered image (from its power spectrum: its CTF rings and ice) and corrects it. "
                             "Off: the image alone (jobs made before this setting).", level="advanced", section="Network"),
        "balance_halves": dict(label="Balance the halves", help="The even and odd sums are made alike frequency by "
                               "frequency before training and scoring: dose weighting leaves the odd sum weaker at "
                               "high resolution. Off: as they are (jobs made before this setting).", level="advanced",
                               section="Training"),
        "step_timing": dict(label="Step timing", help="How the training time becomes a number of steps. warm: the "
                            "time of a step measured after the first steps, so the training takes about the time given. "
                            "first: measured from the start, which includes the GPU's one-off start-up costs, so the "
                            "training stops well before the time given. auto: warm for micrographs, first for "
                            "tomograms.", level="advanced", section="Training",
                            choices=[["auto", "auto"], ["warm", "after the first steps"],
                                     ["first", "from the start"]]),
        "no_halves": dict(label="Without frame sums", help="Micrographs without even / odd frame sums (imported "
                          "without movies): general = the network that comes with Celeris denoises them as it is; fail "
                          "= the job stops with an error (jobs made before this setting, with Start from scratch).",
                          level="advanced", section="Training",
                          choices=[["general", "general network as it is"], ["fail", "fail"]]),
        "tta": dict(label="Average orientations", help="Each item is denoised in every orientation that keeps it valid "
                    "(8 for micrographs, 2 for tomograms) and the results averaged: about 0.03 dB better at 8x the "
                    "time.", level="advanced", section="Network"),
        # (halves: on test data no better than full)
        "inference": dict(label="Denoise from", help="full: the full sum or tomogram. halves: each half tomogram, the "
                          "two results averaged (tomograms only; twice the time). auto: full.",
                          level="advanced", section="Network",
                          choices=[["auto", "auto"], ["full", "full"], ["halves", "halves"]]),
        "curate": dict(label="Only curated micrographs", help="A Curate micrographs job: only the micrographs it "
                       "accepts are trained on and denoised. 0: all.", level="advanced", section="Other",
                       job_types=("Curate", "Starred", "BestMicrographs")),
        "seed": dict(label="Random seed", help="Seed of the training's random choices.", level="advanced",
                     section="Other"),
        "gpus": dict(label="GPU", help="auto: one free GPU, or its number.", level="advanced", section="Other",
                     free=True, choices=[["auto", "One free GPU"]]),
    })


# --------------------------------------------------------------------------------------------- the data
def _read_mrc(path: str) -> tuple[np.ndarray, float]:
    import mrcfile
    with mrcfile.open(path, permissive=True) as f:
        return np.asarray(f.data), float(f.voxel_size.x) or 1.0


class _Mics:
    """Micrographs of a MotionCtf job (as a Denoise job sees them)."""
    dim = 2

    def __init__(self, project: Project, job: Job, s: DenoiseSettings):
        self.project, self.job, self.s = project, job, s
        self.mc = project.job(int(job.params["micrographs"]))
        from .ctfrefit import motion_source           # the job that corrected the motion (a CTF refit's source): its
        self.mm = motion_source(project, self.mc)     # even / odd sums and movie settings, read when the halves are
        self.cj = project.job(int(s.curate)) if s.curate else None
        self.apix_w = None
        self.not_made = {}                            # micrograph stem -> why its even / odd sums could not be made

    def keys(self, live: bool = False) -> list:
        """Movie ids of the micrographs made so far, in the order they were made, accepted by its Curate job."""
        from . import pipeline as pl
        ids = pl._ids_of(self.project, self.mc)
        if self.cj is None:
            return ids
        from . import curate as cur
        out = []
        for m in ids:
            try:
                if cur.accepted(self.project, self.cj, m):
                    out.append(m)
            except ValueError:
                if not live:
                    raise
        return out

    def name(self, key) -> str:
        return self.project.movie(int(key))["stem"]

    def working_apix(self, key) -> float:
        a = float(self.project.micrograph(self.mc, int(key))["apix"])
        return max(a, float(self.s.apix_a or DEFAULT_APIX_2D))

    def binned_apix(self, key, apix_w: float) -> float:
        """The pixel full() gives at apix_w, from the catalog alone (nothing read)."""
        r = self.project.micrograph(self.mc, int(key))
        shp, _ = _read_header(self.project.abs(r["path"]))
        return binned_pixel(shp[-2], float(r["apix"]), apix_w)

    def full(self, key, apix_w: float, dev) -> tuple[torch.Tensor, float, dict]:
        r = self.project.micrograph(self.mc, int(key))
        from .maputil import read_micrograph
        d = read_micrograph(self.project.abs(r["path"]))
        x = finite_or_mean(torch.from_numpy(np.array(d, np.float32)).to(dev))
        y, a = fourier_bin(x, float(r["apix"]), apix_w)
        return y, a, dict(shape=list(d.shape), apix=float(r["apix"]))

    def halves(self, key, apix_w: float, dev, log=print) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The even / odd dose-weighted sums at apix_w: the stored ones of the MotionCtf job that corrected the motion
        (a CTF refit keeps none: its source's), else from the movie again with that job's settings as they are now;
        None when there is no movie, or it cannot be read (why: not_made, logged)."""
        from .pipeline import halves_path
        mv = self.project.movie(int(key))
        mm = self.mm = self.project.job(self.mm.id)   # (its parameters now: a source still running records them)
        p = halves_path(mm, mv)
        if os.path.exists(p):
            d, a = _read_mrc(p)
            if a <= apix_w * 1.001 and d.ndim == 3 and len(d) == 2:
                e, o = (torch.from_numpy(np.array(d[i], np.float32)).to(dev) for i in (0, 1))
                return fourier_bin(e, a, apix_w)[0], fourier_bin(o, a, apix_w)[0]
        if mv.get("path") is None or not os.path.exists(self.project.abs(str(mv["path"]))):
            return None
        from .pipeline import _motion
        orient = mm.params.get("gain_orientation")    # (none recorded: "" = found on the frames, recorded nowhere)
        try:
            _, fr, mic, _, _ = _motion(self.project, mm, mv, log=lambda *a: None, ctf=False,
                                       gain_orientation=orient if orient is not None else "")
        except Exception as e:                       # noqa: BLE001 - an unreadable movie: no halves for it
            log(f"[denoise] {mv['stem']}: even / odd sums not made again from its movie ({e!r}): not trained on")
            self.not_made[mv["stem"]] = f"{type(e).__name__}: {e}"
            return None
        if not mic.halves or len(fr) < 2:
            return None
        e, o = mic.halves
        return fourier_bin(e.to(dev), mic.apix, apix_w)[0], fourier_bin(o.to(dev), mic.apix, apix_w)[0]

    def out_path(self, key) -> str:
        return self.job.per_movie("Denoised", self.project.movie(int(key)), ".mrc")

    def done(self) -> set:
        root = os.path.join(self.job.data_path, "Denoised")
        out = set()
        if not os.path.isdir(root):
            return out
        names = set()
        for dp, _, fs in os.walk(root):
            names |= {f[:-4] for f in fs if f.endswith(".mrc")}
        if not names:
            return out
        with self.project._db() as c:
            for mid, stem in c.execute("SELECT id, stem FROM movies"):
                if stem in names:
                    out.add(int(mid))
        return out

    def write(self, key, den: torch.Tensor, apix_w: float, meta: dict):
        p = self.out_path(key)
        self.project.write_mrc(p, den.numpy().astype(np.float32), apix_w, "float16")
        try:
            preview_png(den.numpy(), meta["shape"], os.path.join(self.job.data_path, "Preview", self.name(key) + ".png"))
        except Exception:                            # noqa: BLE001 - a preview never fails the job (made on demand)
            pass


class _Tomos:
    """Tomograms (and their halves) of a TomoReconstruct job."""
    dim = 3

    def __init__(self, project: Project, job: Job, s: DenoiseSettings):
        self.project, self.job, self.s = project, job, s
        self.tj = project.job(int(job.params["tomograms"]))
        from .tomo_io import TiltSeriesSet
        self.names = [ser["name"] for ser in TiltSeriesSet.load(self.project, self.tj.params["tilts"]).series]

    def files(self, name) -> tuple[str, str, str]:
        d = os.path.join(self.tj.data_path, "Tomograms")
        return tuple(os.path.join(d, f"{name}{suf}.mrc") for suf in ("", "_half1", "_half2"))

    def keys(self, live: bool = False) -> list:
        """Series whose tomogram (and, when the job makes them, both halves) is written, in the input's order. Once
        the input has stopped running, a tomogram without halves counts too (a series without even / odd tilt
        images gets none, halves on or not: tomo_reconstruct): it is denoised from the full tomogram, never trained on
        (halves() gives None)."""
        need = 3 if self.tj.params.get("halves", True) else 1
        if need == 3 and self.project.job(self.tj.id).status != "running":
            need = 1
        return [n for n in self.names if all(os.path.exists(f) for f in self.files(n)[:need])]

    def name(self, key) -> str:
        return key

    def working_apix(self, key) -> float:
        _, a = _read_header(self.files(key)[0])
        return max(a, float(self.s.apix_a or 0))

    def binned_apix(self, key, apix_w: float) -> float:
        shp, a = _read_header(self.files(key)[0])
        return binned_pixel(shp[0], a, apix_w)

    def full(self, key, apix_w, dev):
        d, a = _read_mrc(self.files(key)[0])
        y, aw = fourier_bin(finite_or_mean(torch.from_numpy(np.array(d, np.float32))), a, apix_w)
        return y, aw, dict(shape=list(d.shape), apix=a)

    def has_halves(self, key) -> bool:
        f = self.files(key)
        return os.path.exists(f[1]) and os.path.exists(f[2])

    def halves(self, key, apix_w, dev, log=print):
        f = self.files(key)
        if not self.has_halves(key):
            return None
        out = []
        for p in f[1:]:
            d, a = _read_mrc(p)
            out.append(fourier_bin(torch.from_numpy(np.array(d, np.float32)), a, apix_w)[0])
        return tuple(out)

    def out_path(self, key) -> str:
        p = os.path.join(self.job.data_path, "Tomograms", f"{key}.mrc")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def done(self) -> set:
        return {n for n in self.names if os.path.exists(self.out_path(n))}

    def write(self, key, den: torch.Tensor, apix_w: float, meta: dict):
        a = den.numpy().astype(np.float32)
        self.project.write_mrc(self.out_path(key), a, apix_w, "float16")
        from .tomoview import write_view             # the Tomogram view's 8-bit copy made here, from the values in
        write_view(self.project, self.out_path(key), a, apix_w)    # memory, not by the page's first request


def _read_header(path: str) -> tuple[tuple, float]:
    import mrcfile
    with mrcfile.open(path, header_only=True, permissive=True) as f:
        h = f.header
        return (int(h.nz), int(h.ny), int(h.nx)), float(f.voxel_size.x) or 1.0


def source_of(project: Project, job: Job, s: DenoiseSettings | None = None):
    s = s or settings_of(job, DenoiseSettings)
    return _Mics(project, job, s) if job.params.get("micrographs") else _Tomos(project, job, s)


def preview_coords(n_raw: int, f: int, n_den: int) -> np.ndarray:
    """Along one axis: where each pixel of the raw preview (the micrograph block-binned by f, cropped to whole blocks:
    micview._bin) lies on the denoised array's samples. fourier_bin keeps the field: denoised sample j sits on raw
    sample j r, r = n_raw / n_den; preview pixel i is the mean of raw samples i f .. i f + f - 1, centred on
    i f + (f - 1) / 2."""
    i = np.arange(n_raw // f, dtype=np.float64)
    return (i * f + (f - 1) / 2) * n_den / n_raw


def preview_array(den: np.ndarray, raw_shape, size: int = 1024) -> np.ndarray:
    """The denoised micrograph resampled onto the raw preview's grid (block-binned by f = ceil(max side / size)), so the
    raw and denoised pictures - and picks drawn on either - fall on the same pixels. Bilinear at the exact sample
    positions (preview_coords); F.interpolate to round(n / f) pixels would put them up to half a preview pixel
    off at the far edge. tests/test_denoise.py::test_preview_on_the_raw_previews_pixels checks it against the
    block-binned raw micrograph."""
    h, w = int(raw_shape[0]), int(raw_shape[1])
    f = max(1, int(math.ceil(max(h, w) / size)))
    d = np.asarray(den, np.float32)
    ny, nx = d.shape
    cy, cx = preview_coords(h, f, ny), preview_coords(w, f, nx)
    gy = torch.from_numpy(2 * cy / max(ny - 1, 1) - 1).float()
    gx = torch.from_numpy(2 * cx / max(nx - 1, 1) - 1).float()
    grid = torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], -1)[None]       # (1, oh, ow, (x, y))
    t = F.grid_sample(torch.from_numpy(d)[None, None], grid, mode="bilinear", padding_mode="border", align_corners=True)
    return t[0, 0].numpy()


def preview_png(den: np.ndarray, raw_shape, path: str):
    """The denoised micrograph as an 8-bit picture on the raw preview's grid (preview_array)."""
    from PIL import Image
    a = preview_array(den, raw_shape)
    lo, hi = np.percentile(a, [0.1, 99.9])
    img = (np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1) * 255).astype(np.uint8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}_{threading.get_ident()}"
    Image.fromarray(img).save(tmp, format="PNG")
    pathmap.replace(tmp, path)


PREVIEW_EXACT_T = 1794126000      # previews written before preview_array existed are made again: they lay up to a
                                  # third of a preview pixel off the raw one


def output_path(job, mv: dict) -> str:
    """Where a Denoise job writes a micrograph's denoised MRC (Job.per_movie's path, without making its folder)."""
    return os.path.join(job.data_path, "Denoised", mv["subdir"] or "", mv["stem"] + ".mrc")


def denoised_preview(project: Project, job, stem: str) -> bytes | None:
    """The PNG the micrograph panel shows for a Denoise job's micrograph (made from its MRC when missing or older than
    PREVIEW_EXACT_T)."""
    j = project.job(job)
    p = os.path.join(j.data_path, "Preview", stem + ".png")
    if not os.path.exists(p) or os.path.getmtime(p) < PREVIEW_EXACT_T:
        mv = project.movie_by_stem(stem)
        if mv is None or not j.params.get("micrographs"):
            return None
        src = output_path(j, mv)
        if not os.path.exists(src):
            return None
        mc = project.job(int(j.params["micrographs"]))
        r = project.micrograph(mc, int(mv["id"]))
        shp, _ = _read_header(project.abs(r["path"]))
        d, _ = _read_mrc(src)
        preview_png(np.asarray(d, np.float32), shp[1:], p)
    with open(p, "rb") as fh:
        return fh.read()


def latest_for(project: Project, input_job, kind: str = "micrographs") -> Job | None:
    """The newest Denoise job of these micrographs (a MotionCtf job) / tomograms (a TomoReconstruct job) that has
    denoised something: finished first, else a running one. A quick pass (is_quick) gives way to any other job that
    has denoised something (the full model made with it): its pictures stay until then."""
    jobs = project.jobs()
    if not len(jobs):
        return None
    from .clearing import state as clear_state
    rows = jobs[(jobs["type"] == "Denoise") & jobs["status"].isin(("finished", "running", "cancelled", "failed"))]
    cands = []
    iid = project.job(input_job).id
    for r in rows.sort_values("id").itertuples():
        j = project.job(int(r.id))
        if int(j.params.get(kind) or 0) != iid:
            continue
        s = project.summary_of(j) or {}
        n = int(s.get("denoised") or 0) or int(bool(s.get("pictures")))     # (pictures: written while it runs)
        if (not n and j.status != "running") or clear_state(j) == "cleared":
            continue                                 # (cleared: its pictures moved away)
        cands.append((j, n))
    full = [j for j, n in cands if not is_quick(j) and n]
    best = None
    for j in (full or [j for j, _ in cands]):
        if best is None or (j.status == "finished") >= (best.status == "finished"):
            best = j
    return best


# the micrograph panel's Denoised switch (denoise_api.denoise_start) makes two ordinary jobs at once (a quick general
# view first, then the 48-micrograph model): a quick pass - the general network fine-tuned
# for 20 s on the first 4 micrographs, a first view within about a minute, denoising arrivals beside the motion
# correction until DEFAULT_TRAIN_2D micrographs exist - and the full default job, queued beside the same input, which
# the queue starts once it has its training micrographs (scheduler.beside: follow_min). The viewers show the full job's
# picture where it exists, the quick one's otherwise (latest_for, webapp micraw).
QUICK_SETTINGS = dict(start="general", train_items=4, time_s=20.0)
QUICK_LABEL = "quick"


def is_quick(job) -> bool:
    """A quick pass made by the micrograph panel's switch (params quick)."""
    return bool((getattr(job, "params", None) or {}).get("quick"))


def follow_min(job) -> int:
    """Micrographs a Denoise job's running input must have made before the queue starts it beside that input
    (scheduler.beside): its training items (train_count), so a job does not hold a GPU while it waits for them; 1 for
    tomograms (TomoReconstruct items come slowly; the job waits inside as before) and for a job that trains nothing."""
    from .jobspec import settings_of
    if not (job.params or {}).get("micrographs"):
        return 1
    try:
        s = settings_of(job, DenoiseSettings)
    except Exception:                                # noqa: BLE001 - an unreadable settings record: as before
        return 1
    if s.network or os.path.exists(os.path.join(job.path, NET_FILE)):
        return 1                                     # (no training: another job's network, or its own from before)
    return train_count(s, 2)


# --------------------------------------------------------------------------------------------- the job
def denoise_job(project: Project, micrographs=None, tomograms=None, s: DenoiseSettings | None = None,
                label: str = "") -> Job:
    s = s or DenoiseSettings()
    if bool(micrographs) == bool(tomograms):
        raise ValueError("Denoise: give micrographs (a Motion correction & CTF job) or tomograms (a Reconstruct "
                         "tomograms job), one of them")
    if s.apply not in ("all", "new", "training"):
        raise ValueError("apply: all, new or training")
    if s.no_halves not in ("general", "fail"):
        raise ValueError("no_halves: general or fail")
    if s.step_timing not in ("auto", "warm", "first"):
        raise ValueError("step_timing: auto, warm or first")
    if s.inference not in ("auto", "full", "halves"):
        raise ValueError("inference: auto, full or halves")
    src = project.job(micrographs or tomograms)
    want = "MotionCtf" if micrographs else "TomoReconstruct"
    if src.type != want:
        raise ValueError(f"Denoise: {src.name} is a {src.type} job, not a {want} job")
    if micrographs and s.inference == "halves":
        raise ValueError("inference halves: micrographs keep their even / odd sums only for the training micrographs; "
                         "use full (or auto)")
    if tomograms and not s.network:
        _refuse_tilt_halves(src)
    if tomograms and not src.params.get("halves", True) and not s.network:
        raise ValueError(f"{src.name} made no half tomograms (setting halves off): Noise2Noise needs them. Run Reconstruct "
                         f"tomograms again with halves on (Copy {src.name}, tick halves; half_split frames needs "
                         "tilt movies with frames), then choose that job here - or give a network trained by another "
                         "job (network)")
    ins = [src]
    if s.network:
        nj = project.job(int(s.network))
        if nj.type != "Denoise":
            raise ValueError(f"Trained network from: {nj.name} is a {nj.type} job, not a Denoise job")
        kind = "micrographs" if micrographs else "tomograms"
        if not nj.params.get(kind):
            raise ValueError(f"{nj.name}'s network denoised {'tomograms' if micrographs else 'micrographs'}, not {kind}")
        ins.append(nj)
    elif s.apply == "new":
        raise ValueError("apply new: only with a trained network from another Denoise job")
    if s.curate:
        ins.append(project.job(int(s.curate)))
    params = dict(params_of(s), micrographs=src.id if micrographs else None, tomograms=src.id if tomograms else None)
    return project.new_job("Denoise", params, ins, label or (f"net{int(s.network):03d}" if s.network else
                                                             "mics" if micrographs else "tomos"))


def network_source(project: Project, job: Job) -> Job | None:
    """The job whose network file a Denoise job uses: its own when it has one, else the one its `network` names,
    followed through jobs that themselves reuse another's."""
    seen = set()
    j = job
    while j is not None and j.id not in seen:
        seen.add(j.id)
        if os.path.exists(os.path.join(j.path, NET_FILE)):
            return j
        n = int(j.params.get("network") or 0)
        j = project.job(n) if n else None
    return None


def key(s: dict) -> str:
    if not s:
        return ""
    n = s.get("denoised")
    g = (s.get("heldout") or {}).get("gain_db")
    return (f"{n:,} denoised" if n else "") + (f" · held-out {g:+.1f} dB" if g is not None else "")


def _refuse_tilt_halves(tj: Job):
    """Half tomograms from the even / odd TILTS (TomoReconstruct half_split tilts) are no Noise2Noise pair: each holds
    every other plane of the tilt series, so beyond about 1 / (thickness x 2 x tilt step) their planes no longer
    overlap and the halves do not share their signal (on EMPIAR-10045 their FRC is ~0 at 100 - 21 Å). A network
    trained on them learns the other half's gaps, and the held-out score rewards deleting that band (with uncorrelated
    signals D = 0 scores perfect there). Refused; a network trained on frame halves can denoise such tomograms."""
    if str(tj.params.get("half_split") or "frames") == "tilts":
        raise ValueError(f"{tj.name}'s half tomograms are made from the even / odd tilts (half_split tilts): they do "
                         "not share their signal past the lowest resolutions, so no network is trained on them. Use "
                         "a Reconstruct tomograms job with half_split frames, or Trained network from another "
                         "Denoise job")


def load_general(dev, apix_w: float, log=print):
    """The general network shipped with Celeris (GENERAL_FILE) as (net, info), or None (logged) when the file is
    missing or the working pixel is not its own (within 2 %: it was trained at DEFAULT_APIX_2D)."""
    if not os.path.exists(GENERAL_FILE):
        log(f"[denoise] the general network ({os.path.basename(GENERAL_FILE)}) is not installed: trained from scratch")
        return None
    net, info = load_network(GENERAL_FILE, dev)
    a = float(info.get("apix") or DEFAULT_APIX_2D)
    if abs(apix_w - a) > 0.02 * a:
        log(f"[denoise] working pixel {apix_w:.2f} Å: the general network works at {a:g} Å, so a network is trained "
            "from scratch")
        return None
    return net, info


def seeded(make, seed: int):
    """make() with the torch random state set to seed first: a network's initial weights follow the job's seed (before,
    they followed whatever the process had drawn until then - reproducible only within one code path)."""
    torch.manual_seed(int(seed))
    return make()


def _train_job_network(job, s, d, dim, pairs, names, apix_w, general, dev, log, spill_dir: str = ""):
    """A Denoise job's training: the held-out items (or strips) set aside, the network trained - from scratch, or
    the general network fine-tuned (FINETUNE_*) - with a second seed when the first diverged or learned nothing; a
    fine-tuned network is kept only when its gain on the selection half beats the general network's there. The
    held-out items are split (selection_split): the checkpoint, the second seed and general vs fine-tuned are all
    chosen on one half; the one network kept is scored on the other (held). Returns (net, training summary, held-out
    scores, warnings)."""
    from .progress import Steps, stage
    n_held = min(int(s.held_out), max(0, len(pairs) - 1))
    val, trn = pairs[len(pairs) - n_held:], pairs[:len(pairs) - n_held]
    val_names = names[len(names) - n_held:] if n_held else []
    internal = not val
    if internal:                                     # no held-out item: a strip of every training item instead
        trn, val = held_out_strips(trn, d["patch"])
        val_names = list(names)
    what = "micrographs" if dim == 2 else "tomograms"
    log(f"[denoise] {len(trn)} training and {len(val)} held-out {what} at {apix_w:.2f} Å"
        + (f" (held out: the last 1/{VAL_STRIP} of each in y)" if internal else "")
        + (", starting from the general network" if general is not None else ""))
    stage("train")
    prog = {}

    def progress(i, n):                              # (the number of steps is known after the first ones)
        if "s" not in prog:
            prog["s"] = Steps(n, "training steps", log=log, tag="[denoise]", every=60.0)
        prog["s"](i)

    def new_net():
        if general is None:
            return UNet(dim, d["width"], d["levels"], inputs=2 if dim == 2 and s.wiener_input else 1).to(dev)
        n = UNet(**general[0].config()).to(dev)
        n.load_state_dict(general[0].state_dict())
        return n
    mult = new_net().multiple
    patch = min(d["patch"], *[min(e.shape) for e, _ in trn + val])
    patch = max(mult * 2, (patch // mult) * mult)
    batch = d["batch"]
    sel, rep, split = selection_split(val, patch)    # the checkpoint chosen on one half, scored on the other
    time_s = (s.time_s or FINETUNE_TIME_S) if general is not None else d["time_s"]
    lr = FINETUNE_LR if general is not None else None
    # every choice here - the second seed, general vs fine-tuned - is made on the selection half (sel); only the
    # network chosen is scored on the report half (rep), so the score reported is not the larger of several
    start_gain = 0.0                                 # (one input: the identity scores 0 dB by construction)
    if general is None and new_net().inputs == 2:
        start_gain = heldout_scores(new_net(), sel, dev, apix_w).get("gain_db") or 0.0
    fallback = None                                  # (seed 1's network when seed 2 is not finite)
    attempts = []
    for seed in (int(s.seed), int(s.seed) + 1):      # a second seed when the first learned nothing / diverged
        while True:
            net = seeded(new_net, seed)
            try:
                hist = train(net, trn, sel, dev, patch, batch, time_s, s.steps, seed, log, progress, lr=lr,
                             warm=FINETUNE_WARM if general is not None else WARM_STEPS, spill_dir=spill_dir,
                             timing=step_timing(s, dim))
                break
            except gpu.OutOfMemoryError:
                if batch <= 1:
                    raise
            # out of memory (a success breaks above): out of the except block, so the failed attempt's tensors are freed
            batch = max(1, batch // 2)
            del net
            gpu.release_after_oom()
            log(f"[denoise] out of GPU memory: batch {batch}")
        sel_gain = heldout_scores(net, sel, dev, apix_w).get("gain_db") if hist["finite"] else None
        finite = hist["finite"] and sel_gain is not None
        # learned: over its start - the input (one-input) or its Wiener estimate (two-input), measured untrained
        learned = (sel_gain - start_gain) if finite and general is None else None
        if finite and fallback is None:
            fallback = (net, hist, sel_gain)
        attempts.append(dict(seed=seed, finite=finite, selection_db=sel_gain, learned_db=learned,
                             steps=hist["steps"], best_step=hist.get("best_step"), skipped=hist["skipped"],
                             restored=hist["restored"]))
        if general is not None or (finite and learned >= NOTHING_DB):
            break
        if not finite and fallback is not None:      # seed 2 diverged: seed 1's network (it learned little) stays
            net, hist, sel_gain = fallback
            finite = True
            break                                    # (fine-tuning: the general network is the fallback below)
        log(f"[denoise] seed {seed}: " + (f"{learned:+.2f} dB over its start on the selection half - nothing learned"
                                          if finite else "the network is not finite")
            + ("; training again with another seed" if len(attempts) == 1 else ""))
        prog.clear()
    start = None
    if general is not None:
        g_sel = heldout_scores(general[0], sel, dev, apix_w).get("gain_db")
        start = dict(network="general", trained_on=general[1].get("trained_on"), general_selection_db=g_sel,
                     finetuned_selection_db=sel_gain if finite else None, kept="fine-tuned")
        if g_sel is not None and (not finite or g_sel > sel_gain):
            log(f"[denoise] the general network as it is ({g_sel:+.2f} dB on the selection half) beats the "
                f"fine-tuned one ({sel_gain} dB): kept as it is")
            net, finite = general[0], True
            start["kept"] = "general"
    if not finite:
        raise RuntimeError(f"Denoise training diverged (seeds {attempts[0]['seed']} and {attempts[-1]['seed']}: the "
                           "network or its held-out output is not finite); nothing was written. Try another seed, "
                           "a lower patch / batch, or other training items.")
    held = heldout_scores(net, rep, dev, apix_w)     # the one network chosen, on data that chose nothing
    gain = held.get("gain_db")
    if gain is None:
        raise RuntimeError("Denoise: the held-out score of the network chosen is not finite; nothing was written")
    if start is not None:
        start["reported"] = "general" if start["kept"] == "general" else "fine-tuned"
    warns = []
    last = attempts[-1]
    if general is None and last["learned_db"] is not None and last["learned_db"] < NOTHING_DB:
        warns.append(f"the network learned nothing: {last['learned_db']:+.2f} dB over its start (the input"
                     + (", or its Wiener estimate" if new_net().inputs == 2 else "") + f") with seeds "
                     f"{attempts[0]['seed']} and {attempts[-1]['seed']} (output vs input cc {held.get('cc_input')}): "
                     f"the denoised {what} are " + ("its Wiener estimate" if new_net().inputs == 2 else
                                                    "the input rescaled"))
    held["names"] = val_names
    held["selection"] = ("the checkpoint, the seed and the network (general or fine-tuned) chosen on the held-out "
                         "items' left halves (x), the network kept scored on their right halves" if split else
                         "chosen and scored on the same held-out data (too narrow to split): the score is optimistic")
    if internal:
        held["internal"] = f"the last 1/{VAL_STRIP} in y of each training item, left out of training"
    log(f"[denoise] held out ({', '.join(val_names)}{', strips' if internal else ''}): error against the truth "
        f"{held['error_ratio']:.3f} x the raw half's noise ({gain:+.1f} dB); FRC with the other "
        f"half {held['bands']['mid'][0]:g}-{held['bands']['mid'][1]:g} Å: raw {held['frc_mid']['raw']}, "
        f"denoised {held['frc_mid']['denoised']}")
    tr = dict(items=len(trn), held_out=len(val), steps=hist["steps"], seconds=hist["seconds"], patch=patch,
              timing=step_timing(s, dim),
              batch=batch, width=net.width, levels=net.levels, seed=attempts[-1]["seed"], attempts=attempts,
              best_step=hist.get("best_step"), skipped=hist["skipped"], restored=hist["restored"],
              history={k: hist[k] for k in ("step", "train", "val", "t", "val_raw")})
    if start is not None:
        tr["start"] = start
    try:
        from .plots_denoise import heldout_figure
        heldout_figure(job.out("denoise_heldout.png"), net, val, dev, apix_w, hist, held, dim,
                       title=f"{job.name} · held-out check")
    except Exception as e:                           # noqa: BLE001 - a figure never fails a job
        log(f"[denoise] figure: {e!r}")
    return net, tr, held, warns


@logged
@on_job_gpu
def run_denoise(project: Project, job, log=print) -> dict:
    """Train (or load the network of `network`), then denoise the input's micrographs / tomograms: every one there now,
    or - beside an input still running (param follow, scheduler.FOLLOWS) - what it has made, then what it adds every
    pipeline.FOLLOW_POLL_S until it ends. Items an earlier run of this job denoised are kept (Resume goes on), as is
    its trained network."""
    from . import pipeline as pl
    from .engine import cap_memory
    from .progress import Steps, stage, stages
    job = project.job(job)
    s = settings_of(job, DenoiseSettings)
    src = source_of(project, job, s)
    dim = src.dim
    dev = torch.device(gpu.one_device(s.gpus))
    cap_memory(dev)
    d = _defaults(s, dim)
    t0 = time.time()
    stages([("data", "training data"), ("train", "training"), ("apply", "denoising")])
    up = None
    from .cluster import lane_of
    if lane_of(job) is None:
        up = _followed(project, job, src)
    # ----------------------------------------------------------------- the network
    own = os.path.join(job.path, NET_FILE)
    tr, held, kind = {}, {}, "trained"
    if s.network:
        nsrc = network_source(project, project.job(int(s.network)))
        if nsrc is None:
            raise ValueError(f"{project.job(int(s.network)).name} has no trained network (it has not finished?)")
        net, info = load_network(os.path.join(nsrc.path, NET_FILE), dev)
        if int(info.get("dim", dim)) != dim:
            raise ValueError(f"{nsrc.name}'s network is {info.get('dim')}D, this job's data {dim}D")
        apix_w = float(info["apix"])
        a_in = None
        for k in src.keys(live=True)[:5]:            # (Fourier binning never makes a pixel finer; the first item
            try:                                     # whose header reads - an unreadable one is a warning later)
                a_in = src.binned_apix(k, apix_w)
                break
            except (OSError, ValueError, KeyError):
                continue
        if a_in is not None and a_in > apix_w * 1.02:
            raise ValueError(f"{nsrc.name}'s network works at {apix_w:.2f} Å, and these "
                             f"{'micrographs' if dim == 2 else 'tomograms'} are at {a_in:.2f} Å (coarser): a network "
                             "denoises only at its own pixel size - train one here")
        kind = f"from {nsrc.name}"
        project.update_params(job, network_source=nsrc.id)
        log(f"[denoise] network of {nsrc.name} ({info.get('apix')} Å): nothing trained")
    elif os.path.exists(own):                        # an earlier run of this job (resumed): its network
        net, info = load_network(own, dev)
        apix_w = float(info["apix"])
        old = project.summary_of(job)
        tr, held = old.get("training") or info.get("training") or {}, old.get("heldout") or info.get("heldout") or {}
        kind = old.get("model") or ((("general" if tr["start"].get("kept") == "general" else "fine-tuned")
                                     if isinstance(tr.get("start"), dict) else kind))
        log(f"[denoise] the network this job trained before: not trained again")
    else:
        stage("data")
        if dim == 3:
            _refuse_tilt_halves(src.tj)
        keys = _wait_training(project, job, src, s, up, log)
        if hasattr(src, "has_halves"):               # (tomograms without halves: denoised, not trained on)
            keys = [k for k in keys if src.has_halves(k)] or keys
        n_tr = min(len(keys), train_count(s, dim))
        keys = keys[:n_tr]
        apix_w = src.working_apix(keys[0])
        general = None
        if dim == 2 and s.start in ("auto", "general") and s.wiener_input and not (s.width or s.levels):
            general = load_general(dev, apix_w, log)
        pairs, names = [], []
        t_load = time.time()
        from .engine import _host_available
        spill = os.path.join(job.data_path, "denoise_pairs")      # pairs beyond HOST_SHARE of the host's memory
        shutil.rmtree(spill, ignore_errors=True)                  # (a crashed run's)
        room, in_ram = HOST_SHARE * _host_available(), 0.0
        for k in keys:
            h = src.halves(k, apix_w, dev, log)
            if h is None:
                continue
            if not (bool(torch.isfinite(h[0]).all()) and bool(torch.isfinite(h[1]).all())):
                log(f"[denoise] {src.name(k)}: its even / odd sums are not finite (NaN / inf): not trained on")
                continue
            e, o, _ = normalise_pair(h[0], h[1], max_side=256 if dim == 3 else 0, balance=s.balance_halves)
            nb = 2.0 * e.numel() * 4
            if in_ram + nb <= room:
                pairs.append((e.cpu(), o.cpu()))
                in_ram += nb
            else:
                if not os.path.isdir(spill):
                    log(f"[denoise] training pairs beyond {room / 1e9:.1f} GB of host memory: memory-mapped in {spill}")
                pairs.append(spill_pair(spill, len(pairs), e, o))
            names.append(src.name(k))
            del h, e, o
        what = "micrographs" if dim == 2 else "tomograms"
        warns = []
        if pairs:
            log(f"[denoise] {len(pairs)} training pairs loaded ({time.time() - t_load:.0f} s)")
        bad = dict(getattr(src, "not_made", None) or {})   # movies there but not read: said, never skipped in silence
        bad_text = ""
        if bad:
            bad_text = (f"{len(bad)} of the {len(keys)} training {what}' even / odd sums could not be made again from "
                        f"their movies, left out of training: "
                        + ", ".join(f"{n} ({w})" for n, w in list(bad.items())[:3]) + (" ..." if len(bad) > 3 else ""))
            warns.append(bad_text)
            log(f"[denoise] warning: {bad_text}")
        if len(pairs) < 1 and s.no_halves == "fail":
            general = None                           # (a job migrated to fail: it failed without sums, and still does)
        if len(pairs) < 1 and general is None and dim == 2 and s.no_halves == "general":
            general = load_general(dev, apix_w, log)    # (no even / odd sums: the general network as it is)
        if len(pairs) < 1 and general is None:
            raise ValueError("no even / odd halves for any training item: the movies are needed for micrographs "
                             "(single images: start general uses the network shipped with Celeris as it is), half "
                             "tomograms for tomograms" + (f"; {bad_text}" if bad_text else ""))
        if len(pairs) < 1:                           # micrographs without movies: the general network as it is
            net, ginfo = general
            kind = "general"
            prof = []
            for k in keys:                           # their noise may not be white (noise_shape)
                try:
                    pr = radial_power(normalise_full(src.full(k, apix_w, dev)[0])[0])
                except (OSError, ValueError, KeyError):
                    continue
                if np.isfinite(pr).all():            # (a micrograph with a bad pixel: not in the shape)
                    prof.append(pr)
            shape = noise_shape(prof)
            tr = dict(items=0, held_out=0, start=dict(network="general", kept="general", general_db=None,
                                                      trained_on=ginfo.get("trained_on")),
                      noise_shape=None if shape is None else [round(float(v), 4) for v in shape])
            held = {}
            warns.append(f"no even / odd frame sums for the training {what} (no movies): the general network "
                         "denoises them as it is, without a held-out score")
            log(f"[denoise] {warns[-1]}")
            if shape is not None:
                log(f"[denoise] their noise is not white (power below 0.3 Nyquist {float(np.min(shape[:10])):.2f} x "
                    "the noise band's): each is whitened before the network (noise_shape)")
            info = dict(dim=dim, apix=apix_w, trained_on=[], units="half-noise", version=NET_VERSION, training=tr,
                        heldout=held, general=ginfo.get("trained_on"), noise_shape=tr["noise_shape"],
                        training_items=[src.name(k) for k in keys])     # (apply training: these)
        else:
            net, tr, held, more = _train_job_network(job, s, d, dim, pairs, names, apix_w, general, dev, log,
                                                     spill_dir=spill)
            warns += more
            kind = ("general" if tr["start"]["kept"] == "general" else "fine-tuned") if "start" in tr else "trained"
            info = dict(dim=dim, apix=apix_w, trained_on=names, units="half-noise", version=NET_VERSION, training=tr,
                        heldout=held)
        save_network(own, net, info)
        del pairs
        shutil.rmtree(spill, ignore_errors=True)
        old_s = project.summary_of(job)
        project.write_summary(job, dict(old_s, training=tr, heldout=held, apix=apix_w, dim=dim,
                                        warnings=list(old_s.get("warnings") or []) + warns,
                                        **({"halves_not_made": len(bad)} if bad else {})))
    t_train = time.time() - t0
    # ----------------------------------------------------------------- denoising
    stage("apply")
    shape = info.get("noise_shape") if isinstance(info, dict) else None
    if s.network and shape is not None and int(project.job(int(s.network)).params.get("micrographs") or 0) != \
            int(job.params.get("micrographs") or 0):
        shape = None                                 # (another job's micrographs' noise: not these)
    inf = s.inference if s.inference != "auto" else "full"         # (module docstring: measured, full >= halves)
    done = src.done()
    skip = set()
    if s.apply == "new" and s.network:
        nj = project.job(int(s.network))
        try:
            skip = source_of(project, nj).done() if int(nj.params.get("micrographs") or 0) == \
                int(job.params.get("micrographs") or 0) and int(nj.params.get("tomograms") or 0) == \
                int(job.params.get("tomograms") or 0) else set()
        except Exception:                            # noqa: BLE001
            skip = set()
    times = []
    wanted = Wanted(project, job)
    failed = {}                                      # items that could not be denoised: name -> why
    train_keys = set()
    if s.apply == "training":
        names_tr = set(info.get("trained_on") or []) | set(held.get("names") or []) | \
            set(info.get("training_items") or [])
        train_keys = {k for k in src.keys() if src.name(k) in names_tr}

    quick_cap = is_quick(job) and dim == 2
    pics = [False]

    def do(keys, last: bool) -> int:
        todo = [k for k in keys if k not in done and k not in skip and (s.apply != "training" or k in train_keys)]
        if not todo:
            return 0
        st = Steps(len(todo), "micrographs denoised" if dim == 2 else "tomograms denoised", log=log, tag="[denoise]",
                   every=60.0, last=last)
        rest = list(todo)
        for i in range(len(todo)):
            if quick_cap and len(done) >= DEFAULT_TRAIN_2D:      # a quick pass: a first view of 50 micrographs (those
                break                                            # pages show first); the full model does the rest
            k = rest.pop(wanted.first(rest) if dim == 2 else 0)   # (the micrographs pages show now: first)
            t1 = time.time()
            try:
                a_k = None
                if inf == "halves" and dim == 3:
                    a_k = src.binned_apix(k, apix_w)
                    if a_k > apix_w * 1.02:
                        raise ValueError(f"its voxel {a_k:.2f} Å is coarser than the network's {apix_w:.2f} Å")
                    h = src.halves(k, apix_w, dev, log)
                    if h is None:
                        raise ValueError("no half tomograms")
                    e, o, _ = normalise_pair(h[0], h[1], max_side=256, balance=s.balance_halves)
                    den = 0.5 * (apply_net(net, e, dev, tta=s.tta) + apply_net(net, o, dev, tta=s.tta))
                    meta = dict(shape=list(h[0].shape))
                else:
                    x, a_k, meta = src.full(k, apix_w, dev)
                    if a_k > apix_w * 1.02:
                        raise ValueError(f"its pixel {a_k:.2f} Å is coarser than the network's {apix_w:.2f} Å")
                    xn, _ = normalise_full(x, max_side=256 if dim == 3 else 0)
                    if shape is not None and dim == 2:
                        xn = whiten(xn, shape)
                    den = apply_net(net, xn, dev, tta=s.tta, noise=0.5)    # (f / 2: half a half's noise power)
                    if shape is not None and dim == 2:
                        den = whiten(den, shape, inverse=True)          # (the micrograph's own spectral balance)
                if not bool(torch.isfinite(den).all()):
                    raise NonFiniteOutput(f"the denoised {src.name(k)} is not finite (NaN / inf): nothing written for "
                                          f"it; the network gives non-finite values on this input")
                src.write(k, den, a_k or apix_w, meta)        # (the pixel fourier_bin made)
            except (OSError, ValueError, KeyError) as e:
                log(f"[denoise] {src.name(k)}: not denoised ({e!r})")
                skip.add(k)
                failed[src.name(k)] = repr(e)
                continue
            done.add(k)
            times.append(time.time() - t1)
            st(i + 1)
            if not pics[0]:                          # its first picture: the viewers take this job's pictures now
                pics[0] = True                       # (latest_for), not after the whole batch
                s0 = project.summary_of(job)
                if not s0.get("denoised") and not s0.get("pictures"):
                    project.write_summary(job, dict(s0, pictures=True))
        _refresh(project, job, len(done), times)
        return len(todo)
    status, error = "finished", None
    if up is not None:
        status, error = _follow_loop(project, job, up, src, do, log)
    else:
        do(src.keys(), last=True)
    summ = dict(project.summary_of(job))
    summ.update(denoised=len(done), dim=dim, apix=apix_w, model=kind, inference=inf,
                seconds_per_item=round(float(np.median(times)), 3) if times else summ.get("seconds_per_item"),
                train_seconds=round(t_train, 1), seconds=round(time.time() - t0, 1))
    if tr:
        summ["training"] = tr
    if held:
        summ["heldout"] = held
    if error:
        summ["error"] = error
    summ["warnings"] = [w for w in summ.get("warnings") or [] if NOT_DENOISED not in w]   # (this run's, below)
    summ.pop("not_denoised", None)
    if failed:                                       # (never a quiet "finished": say what was left out, and fail
        what = "micrographs" if dim == 2 else "tomograms"     # when nothing could be denoised)
        ex = ", ".join(f"{n} ({w})" for n, w in list(failed.items())[:3])
        summ["not_denoised"] = len(failed)
        summ["warnings"].append(f"{len(failed)} {what} {NOT_DENOISED}: {ex}" + (" ..." if len(failed) > 3 else ""))
        if not done and status == "finished":
            status, summ["error"] = "failed", f"nothing denoised: {ex}"
    log(f"[denoise] {len(done)} {'micrographs' if dim == 2 else 'tomograms'} denoised at {apix_w:.2f} Å "
        f"({inf}); {np.median(times) if times else float('nan'):.2f} s each; training {t_train:.0f} s")
    project.set_status(job, status, summ)
    return summ


WANT_FILE = "wanted.json"    # in the job's data folder: the micrographs pages show now, denoised before the others
WANT_TTL_S = 600.0          # a request older than this is forgotten (the page was closed)


def want(project: Project, job, stems: list) -> bool:
    """The micrographs a page shows now (the one on screen, the next): the running job denoises them before the
    others (Wanted, read between micrographs). One small file in the job's data folder, replaced atomically - no
    catalog write. False when the job is not queued or running (nothing to ask)."""
    j = project.job(job)
    if j.type != "Denoise" or j.status not in ("queued", "waiting", "running"):
        return False
    stems = [os.path.basename(str(x)) for x in (stems or []) if x][:4]
    os.makedirs(j.data_path, exist_ok=True)
    p = os.path.join(j.data_path, WANT_FILE)
    tmp = f"{p}.tmp{os.getpid()}_{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(dict(stems=stems, t=time.time()), f)
    pathmap.replace(tmp, p)
    return True


class Wanted:
    """The running job's side of want(): which of the items left comes next. The file is looked at (one stat) before
    every micrograph and read again only when it changed; its stems are matched to movie ids once per change."""

    def __init__(self, project: Project, job: Job):
        self.project, self.path = project, os.path.join(job.data_path, WANT_FILE)
        self.mtime, self.ids = None, []

    def _ids(self) -> list:
        try:
            m = os.stat(self.path).st_mtime_ns
        except OSError:
            return []
        if m != self.mtime:
            self.mtime, self.ids = m, []
            try:
                with open(self.path, encoding="utf-8") as f:
                    d = json.load(f)
                if time.time() - float(d.get("t") or 0) < WANT_TTL_S:
                    for stem in d.get("stems") or []:
                        mv = self.project.movie_by_stem(str(stem))
                        if mv is not None:
                            self.ids.append(int(mv["id"]))
            except (OSError, ValueError, TypeError):
                self.ids = []
        elif self.ids and time.time() - os.path.getmtime(self.path) > WANT_TTL_S:
            self.ids = []
        return self.ids

    def first(self, rest: list) -> int:
        """The index in `rest` (movie ids left, in order) of the item to do next: the first wanted one there, else 0."""
        for k in self._ids():
            try:
                return rest.index(k)
            except ValueError:                       # (done already, or not one of these)
                continue
        return 0


def _refresh(project: Project, job: Job, n: int, times: list):
    s = project.summary_of(job)
    project.write_summary(job, dict(s, denoised=int(n), seconds_per_item=round(float(np.median(times)), 3) if times
                                    else s.get("seconds_per_item")))


def _followed(project: Project, job: Job, src) -> Job | None:
    """The input this job runs beside (param follow): a MotionCtf / TomoReconstruct still running in another
    process."""
    import socket
    if not job.params.get("follow"):
        return None
    up = src.mc if src.dim == 2 else src.tj
    up = project.job(up.id)
    if up.status != "running":
        return None
    if up.params.get("run_pid") == os.getpid() and up.params.get("run_host") == socket.gethostname():
        return None
    return up


def _ended(project: Project, up: Job, dead_since: list) -> str:
    from . import pipeline as pl
    u = project.job(up.id)
    st = u.status
    if st == "running" and not project.is_running(u):
        dead_since[0] = dead_since[0] or time.time()
        if time.time() - dead_since[0] > pl.FOLLOW_DEAD_S:
            return "failed"
    else:
        dead_since[0] = None
    return st


def _wait_training(project: Project, job: Job, src, s: DenoiseSettings, up, log) -> list:
    """The training items: the first train_items of the input (beside a running input: waits until it has made them,
    or has ended)."""
    want = train_count(s, src.dim)
    if up is None:
        keys = src.keys()
        if not keys:
            raise ValueError(f"{(src.mc if src.dim == 2 else src.tj).name} has nothing to denoise yet")
        return keys
    from . import pipeline as pl
    dead = [None]
    logged_wait = False
    while True:
        keys = src.keys(live=True)
        st = _ended(project, up, dead)
        if len(keys) >= want or st != "running":
            if not keys:
                raise ValueError(f"{up.name} ended with nothing to denoise")
            return keys
        if not logged_wait:
            log(f"[denoise] beside {up.name}: waiting for {want} items to train on ({len(keys)} so far)")
            logged_wait = True
        pl._follow_note(project, [job], up, len(keys), 0, "running")
        time.sleep(pl.FOLLOW_POLL_S)


def _follow_loop(project: Project, job: Job, up: Job, src, do, log) -> tuple[str, str | None]:
    """Beside a running input (pipeline._follow's rules): what it has made, then what it adds, until it ends; this job
    ends as it did (stopped / failed: "stopped with" it, what is denoised kept, Resume goes on)."""
    from . import pipeline as pl
    dead = [None]
    log(f"[denoise] beside {up.name} (running): its items as they come; this job ends after it")
    while True:
        st = _ended(project, up, dead)
        ending = st != "running"
        keys = src.keys(live=not ending)
        pl._follow_note(project, [job], project.job(up.id), len(keys), 0, "ended" if ending else "running")
        do(keys, last=ending)
        if ending:
            break
        if is_quick(job) and src.dim == 2 and len(keys) >= DEFAULT_TRAIN_2D:     # the full model's turn (it starts
            log(f"[denoise] {len(keys)} micrographs: the quick pass ends, the full model takes over")    # now: its GPU)
            st = "finished"
            break
        time.sleep(pl.FOLLOW_POLL_S)
    if st in ("cancelled", "failed", "deleted"):
        log(f"[denoise] {up.name} {'was stopped' if st == 'cancelled' else 'failed'}: this job stops too, what it "
            "has denoised kept")
        return (("cancelled", f"stopped with {up.name}") if st == "cancelled" else
                ("failed", f"{up.name} failed: resume {up.name} and this job resumes with it"))
    return "finished", None


def spec():
    """The Denoise entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("Denoise", "Noise2Noise denoising of micrographs (even / odd frame sums) or tomograms (half "
                   "tomograms), trained on the job's own data and applied to every micrograph / tomogram; for viewing, "
                   "picking and segmentation only - no particle job reads it (TomoPick tomogram denoised: positions)",
                   DenoiseSettings,
                   (Input("micrographs", ("MotionCtf", "Curate", "Starred", "BestMicrographs"), optional=True,
                          doc="the motion-corrected micrographs (their movies give the even / odd sums)"),
                    Input("tomograms", ("TomoReconstruct",), optional=True,
                          doc="tomograms with their half tomograms")),
                   denoise_job, run_denoise, key=key, figures=("denoise_heldout.png",), holds=())
