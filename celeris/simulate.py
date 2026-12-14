# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Simulate particles ("Simulate particles"): a particle stack made from a map at known poses, with a CTF, shifts,
noise at a stated signal-to-noise ratio, optional ice-like background and per-particle scale - a data set whose answer
is known, for testing a processing chain or another program.

Model of particle i (white protein, RELION's convention for extracted particles; image = A @ volume):

    clean_i = s_i * IFT[ CTF_i(k) * E(k) * T_{t_i}(k) * P_{A_i}(k) ]           P = central slice of the map (volproj)
    image_i = (clean_i + sigma * (sqrt(1 - q) * w_i + sqrt(q) * c_i)) / sigma, background ring mean subtracted

    A_i     the pose: random (rot, psi uniform, cos tilt uniform: every direction equally likely) or a list
    t_i     the shift (A): Gaussian, sd shift_a per axis (particle = shift_t(projection), RELION origin = -t)
    CTF_i   engine.ctf_2d (RELION convention) with the particle's micrograph's defocus (uniform in the range, the
            astigmatism at a random angle) plus a per-particle spread, at the optics settings (kv, cs, amp_contrast)
    E       exp(-bfactor k^2 / 4): the signal's fall-off (none at 0)
    s_i     exp(N(0, scale_sd^2)): the particle's contrast (1 at 0)
    w_i     white Gaussian noise of unit variance (detector, shot noise)
    c_i     Gaussian noise passed through the particle's CTF, scaled to unit variance (ice: a background with Thon
            rings of its own); q = ice_share of the noise variance
    sigma   one noise level for the set: snr = mean over particles of the clean image's variance inside the particle
            circle (diameter particle_a; from the map at 0) / sigma^2, from the first 512 particles at scale 1

Outputs: data/NNN/Particles/mic_NNNNNN.mrcs (float32, one per simulated micrograph), particles.star (RELION 3.1:
optics, rlnImageName relative to the project, rlnMicrographName (no file: the micrographs are not simulated),
coordinates on a grid two boxes apart, defocus, the true rlnAngleRot / Tilt / Psi and rlnOriginX / YAngst), truth.csv
(every particle's pose, shift in Celeris's sign, defocus, scale), particles.png. The run then imports the star file as
an ImportParticles job (its Import / MotionCtf / Extract jobs; the true poses as its particle table), so Class2D,
Refine3D and the other particle jobs take the simulated set as they take an imported one, and the RELION / cryoSPARC
exports write it out (export.py)."""
from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from . import pathmap
from .jobspec import params_of, settings_of
from .plotstyle import themed
from .project import Job, Project, logged

POSES = ("random", "list")
PILOT = 512                         # particles whose clean images set the noise level
NOISE_THREADS = max(1, min(8, os.cpu_count() or 1))   # threads drawing the particles' noise on the CPU (Simulator.noise)
MAX_PARTICLES = 2_000_000


@dataclass
class SimulateSettings:
    n_particles: int = 10000        # particles made; list poses with 0: one particle per listed pose (a longer set
                                    # repeats the list)
    poses: str = "random"           # random (every viewing direction and in-plane angle equally likely) or list (the
                                    # angles given in angles)
    angles: str = ""                # list: rot tilt psi triples (deg, RELION convention) separated by ";" or new lines,
                                    # or a .star (rlnAngleRot / Tilt / Psi) or .csv (columns rot, tilt, psi) file,
                                    # absolute or relative to the project
    cls: int = 0                    # the map input has classes: the class (1-based); 0: the class with most particles
    box_px: int = 0                 # box of the particles (px, even); 0: the map's (or its field of view at a new apix)
    apix: float = 0.0               # pixel size of the particles (A); 0: the map's; the map is resampled exactly
    particle_a: float = 0.0         # particle diameter (A): the circle the signal's variance is measured in, and the
                                    # imported set's particle size; 0: from the map (twice the largest distance from
                                    # the box centre of a voxel above 10 % of the map's maximum)
    snr: float = 0.1                # signal-to-noise ratio: the clean images' variance inside the particle circle over
                                    # the noise variance, mean over the set at contrast 1 (with scale_sd the set's
                                    # mean is snr x exp(2 scale_sd^2)); the noise level from the first PILOT (512)
                                    # particles (list poses: the list's first, in its order); 0.1 is a typical cryo-EM
                                    # particle at a few A, 0.01 a hard one
    ice_share: float = 0.0          # share of the noise variance that is ice-like background: Gaussian noise passed
                                    # through the particle's CTF (Thon rings of its own); the rest is white. 0 - 0.9
    bfactor: float = 0.0            # B-factor of the signal's fall-off (A^2): exp(-B k^2 / 4) on the clean images;
                                    # 0: none (every resolution as strong as in the map)
    scale_sd: float = 0.0           # per-particle contrast: each clean image times exp(N(0, scale_sd^2)); 0: all 1
    shift_a: float = 2.0            # standard deviation of each particle's x and y shift (A); 0: centred
    defocus_min_um: float = 0.8     # defocus range (um, positive = underfocus): each micrograph's defocus is drawn
    defocus_max_um: float = 2.5     # uniformly from it
    astigmatism_a: float = 200.0    # defocus U - V of every micrograph (A), at a random angle; 0: none
    defocus_spread_a: float = 0.0   # standard deviation of each particle's defocus about its micrograph's (A): the
                                    # particles' heights in the ice; 0: the micrograph's defocus
    per_micrograph: int = 100       # particles per simulated micrograph (the defocus groups; CTF refinement and the
                                    # duplicate removal work per micrograph)
    kv: float = 300.0               # voltage (kV)
    cs: float = 2.7                 # spherical aberration (mm)
    amp_contrast: float = 0.1       # amplitude contrast
    seed: int = 0                   # random seed: the same settings and seed make the same particles on every device
                                    # (to float rounding: the noise is drawn on the CPU)


def check(s: SimulateSettings):
    poses = (s.poses or "random").strip().lower()
    if poses not in POSES:
        raise ValueError(f"poses {s.poses!r}: one of {POSES}")
    if poses == "random" and not s.n_particles > 0:
        raise ValueError("n_particles must be > 0")
    if not 0 <= s.n_particles <= MAX_PARTICLES:
        raise ValueError(f"n_particles: 1 - {MAX_PARTICLES:,}")
    if not s.snr > 0:
        raise ValueError("snr must be > 0")
    if not 0 <= s.ice_share <= 0.9:
        raise ValueError("ice_share: 0 - 0.9")
    if s.bfactor < 0 or s.scale_sd < 0 or s.shift_a < 0 or s.astigmatism_a < 0 or s.defocus_spread_a < 0:
        raise ValueError("bfactor, scale_sd, shift_a, astigmatism_a and defocus_spread_a must be >= 0")
    if not 0 < s.defocus_min_um <= s.defocus_max_um:
        raise ValueError("defocus range: 0 < defocus_min_um <= defocus_max_um")
    if s.astigmatism_a / 2 + 4 * s.defocus_spread_a >= s.defocus_min_um * 1e4:
        raise ValueError("astigmatism_a / 2 + 4 x defocus_spread_a must stay below the smallest defocus (no particle "
                         "may come out overfocused)")
    if s.per_micrograph < 1:
        raise ValueError("per_micrograph must be >= 1")
    if s.box_px < 0 or s.apix < 0 or s.particle_a < 0:
        raise ValueError("box_px, apix and particle_a: 0 (automatic) or > 0")
    if s.box_px % 2:
        raise ValueError("box_px must be even (the particle jobs take even boxes)")
    if not (s.kv > 0 and s.cs >= 0 and 0 <= s.amp_contrast < 1):
        raise ValueError("optics: kv > 0, cs >= 0, 0 <= amp_contrast < 1")


# ------------------------------------------------------------------------------------------------- the parameters
def map_diameter_a(vol, apix: float, frac: float = 0.1) -> float:
    """The particle's diameter (A) in a map: twice the largest distance from the box centre of a voxel above frac of
    the map's maximum (at most the box)."""
    v = torch.as_tensor(vol).float()
    b = v.shape[0]
    c = torch.arange(b, dtype=torch.float32) - b // 2
    r = torch.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2)
    on = v > frac * float(v.max())
    if not bool(on.any()):
        return float(b * apix)
    return float(min(b, 2 * float(r[on].max()) + 2) * apix)


def random_angles(n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, 3) RELION rot, tilt, psi (deg) uniform over the rotations: rot and psi uniform, cos(tilt) uniform."""
    rot = rng.uniform(-180.0, 180.0, n)
    tilt = np.degrees(np.arccos(rng.uniform(-1.0, 1.0, n)))
    psi = rng.uniform(-180.0, 180.0, n)
    return np.stack([rot, tilt, psi], 1)


def draw(s: SimulateSettings, n: int, box: int, apix: float, angles: np.ndarray | None = None) -> dict:
    """Every particle's true parameters (numpy, from s.seed): angles (n, 3), shift_a (n, 2; Celeris sign),
    micrograph (n,), defocus_u / defocus_v / defocus_angle (A, deg), scale (n,), coordinates (n, 2 px)."""
    rng = np.random.default_rng(int(s.seed))
    if angles is None:
        angles = random_angles(n, rng)
    else:
        angles = np.asarray(angles, np.float64)[np.arange(n) % len(angles)]
    shift = rng.normal(0.0, float(s.shift_a), (n, 2)) if s.shift_a > 0 else np.zeros((n, 2))
    per = int(s.per_micrograph)
    mic = np.arange(n) // per
    n_mic = int(mic[-1]) + 1
    d_mic = rng.uniform(s.defocus_min_um * 1e4, s.defocus_max_um * 1e4, n_mic)
    a_mic = rng.uniform(0.0, 180.0, n_mic)
    spread = rng.normal(0.0, float(s.defocus_spread_a), n) if s.defocus_spread_a > 0 else np.zeros(n)
    floor = s.astigmatism_a / 2 + 100.0
    d = np.maximum(d_mic[mic] + spread, floor)      # (never overfocused: check() keeps 4 sd; run_simulate warns)
    raised = int(np.sum(d_mic[mic] + spread < floor))
    du, dv = d + s.astigmatism_a / 2, d - s.astigmatism_a / 2
    scale = np.exp(rng.normal(0.0, float(s.scale_sd), n)) if s.scale_sd > 0 else np.ones(n)
    cols = int(math.ceil(math.sqrt(per)))
    k = np.arange(n) % per
    xy = np.stack([(k % cols + 1) * 2.0 * box, (k // cols + 1) * 2.0 * box], 1)     # two boxes apart
    return dict(angles=angles, shift_a=shift, micrograph=mic, first_of_micrograph=np.arange(n_mic) * per,
                defocus_u=du, defocus_v=dv,
                defocus_angle=a_mic[mic], scale=scale, coordinates=xy, micrograph_px=(cols + 1) * 2 * box,
                defocus_raised=raised, defocus_floor_a=float(floor))


# ------------------------------------------------------------------------------------------------- the images
def batch_size(box: int, dev) -> int:
    """Particles simulated at once: from the free GPU memory (engine.gpu_free; ~64 bytes per pixel in flight: the
    projection's spectra, the CTF, two noise fields, the images), 2 GB worth on the CPU; 32 - 8,192."""
    from . import gpu
    from .engine import gpu_free
    per = 64 * box * box
    free = 0.5 * gpu_free(dev) if gpu.is_gpu(dev) else 2e9
    return int(np.clip(free // per, 32, 8192))



class Simulator:
    """The clean images and the noise of one set: map (b^3 on the particles' grid), apix, settings."""

    def __init__(self, vol, apix: float, s: SimulateSettings, dev):
        from .engine import Optics, freqs
        self.vol, self.apix, self.s, self.dev = vol, float(apix), s, dev
        b = self.b = int(vol.shape[0])
        self.optics = Optics(float(s.kv), float(s.cs), float(s.amp_contrast))
        self.fy, self.fx = freqs(b, dev)
        k2 = (self.fy[:, None] ** 2 + self.fx[None, :] ** 2) / (b * self.apix) ** 2         # (1/A)^2
        self.env = torch.exp(-float(s.bfactor) * k2 / 4) if s.bfactor > 0 else None
        c = torch.arange(b, device=dev, dtype=torch.float32) - b // 2
        r2 = c[:, None] ** 2 + c[None, :] ** 2
        self.diameter_a = float(s.particle_a) if s.particle_a > 0 else map_diameter_a(vol.cpu(), self.apix)
        d_px = self.diameter_a / self.apix
        self.inside = r2 <= (min(d_px, b) / 2) ** 2
        self.ring = r2 > (min(d_px, b) / 2) ** 2
        if not bool(self.ring.any()):
            self.ring = r2 > (0.4 * b) ** 2
        self.sigma = None

    def ctf(self, p: dict, sel) -> torch.Tensor:
        from .engine import ctf_2d
        n = len(sel)
        q = torch.zeros(n, 6, device=self.dev)
        q[:, 0] = torch.as_tensor(p["defocus_u"][sel], dtype=torch.float32)
        q[:, 1] = torch.as_tensor(p["defocus_v"][sel], dtype=torch.float32)
        q[:, 2] = torch.as_tensor(p["defocus_angle"][sel], dtype=torch.float32)
        q[:, 5] = 1.0
        return ctf_2d(q, self.optics, self.fy, self.fx, self.b * self.apix)

    def clean(self, p: dict, sel, with_scale: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """The noise-free images (k, b, b) of particles sel and their CTFs (k, b, b // 2 + 1)."""
        from .volproj import project_map
        img = project_map(self.vol, p["angles"][sel], self.apix, shifts_a=p["shift_a"][sel], dev=self.dev)
        F = torch.fft.rfft2(torch.as_tensor(img, device=self.dev), norm="forward")
        c = self.ctf(p, sel)
        F = F * c
        if self.env is not None:
            F = F * self.env[None]
        x = torch.fft.irfft2(F, s=(self.b, self.b), norm="forward")
        if with_scale:
            x = x * torch.as_tensor(p["scale"][sel], dtype=torch.float32, device=self.dev)[:, None, None]
        return x, c

    def set_noise(self, p: dict) -> float:
        """sigma from the first PILOT particles: their mean clean variance inside the circle / snr."""
        sel = np.arange(min(PILOT, len(p["scale"])))
        x, _ = self.clean(p, sel, with_scale=False)
        v = x[:, self.inside]
        var = float(v.var(1).mean())
        if not var > 0:
            raise ValueError("the map's projections are empty (an all-zero map?)")
        self.sigma = math.sqrt(var / float(self.s.snr))
        self.signal_var = var
        return self.sigma

    def noise(self, p: dict, sel, n_white: int) -> torch.Tensor:
        """n_white fields of unit Gaussian noise (n_white, k, b, b) for particles sel: each particle's from a CPU
        generator seeded by (seed, micrograph, its place in the micrograph), so its noise depends neither on how the run
        batched the particles nor on the GPU model (a CUDA generator's numbers do). NOISE_THREADS threads draw them
        (torch's CPU draws release the GIL). SimulateParticles, 10,000 particles, box 256, ice_share 0.3, RTX PRO 4000:
        11.5 s (a CUDA generator: 10.8 s; one CPU generator per micrograph chunk of 256 on one thread: 17 s)."""
        from concurrent.futures import ThreadPoolExecutor
        b = self.b
        mic = np.asarray(p["micrograph"][sel])
        idx = np.asarray(sel) - p["first_of_micrograph"][mic]       # the particles' places in their micrograph
        base = int(self.s.seed) * 1_000_003
        out = torch.empty((len(sel), n_white, b, b))

        # (torch's CPU generator keeps only the low 32 bits of a seed: the odd multiplier spreads (micrograph, place) so
        # that no two particles of a set share one - none in 20,000 micrographs x 100, seeds 0 - 42, nor across them)
        def draw(lo):
            for i in range(lo, min(len(sel), lo + 32)):
                g = torch.Generator().manual_seed(((base + int(mic[i])) * 1_000_033 + int(idx[i])) % (2 ** 63))
                torch.randn((n_white, b, b), generator=g, out=out[i])
        with ThreadPoolExecutor(NOISE_THREADS) as ex:
            list(ex.map(draw, range(0, len(sel), 32)))
        return out.to(self.dev).transpose(0, 1).contiguous()

    def images(self, p: dict, sel) -> torch.Tensor:
        """The noisy images (k, b, b) of particles sel in noise units, the background ring's mean subtracted."""
        b, q = self.b, float(self.s.ice_share)
        x, c = self.clean(p, sel)
        z = self.noise(p, sel, 2 if q > 0 else 1)
        noise = z[0]
        if q > 0:
            w = z[1]
            ice = torch.fft.irfft2(torch.fft.rfft2(w, norm="forward") * c, s=(b, b), norm="forward")
            ice = ice / ice.flatten(1).std(1).clamp_min(1e-12)[:, None, None]
            noise = math.sqrt(1 - q) * noise + math.sqrt(q) * ice
        y = x / self.sigma + noise
        y = y - y[:, self.ring].mean(1)[:, None, None]
        return y


# ------------------------------------------------------------------------------------------------- the job
def simulate_job(project: Project, map_in, s: SimulateSettings = None, label: str = "") -> Job:
    """A Simulate particles job on map_in (any job holding a map - e.g. a ModelMap job for a model -, or "job:class")."""
    from .jobinputs import need, parse_ref
    from .volproj import parse_angles
    s = s or SimulateSettings()
    check(s)
    if map_in in (None, "", 0):
        raise ValueError("Simulate particles: choose the map")
    poses = (s.poses or "random").strip().lower()
    if poses == "list":
        parse_angles(s.angles, str(project.root))
    mj = need(project, map_in, who="Simulate particles")
    k = parse_ref(map_in)[1]
    params = dict(params_of(s), poses=poses, map=mj.id, cls=int(k or s.cls or 0))
    label = label or f"{s.n_particles if s.n_particles else 'list'}_snr{s.snr:g}"
    return project.new_job("SimulateParticles", params, [mj], label)


def write_star(project: Project, job: Job, p: dict, names: list, box: int, apix: float, s: SimulateSettings) -> str:
    """particles.star: RELION 3.1 optics + particles (image and micrograph names, coordinates, CTF, true poses)."""
    import pandas as pd
    from .star import write_star as ws
    n = len(names)
    optics = pd.DataFrame(dict(rlnOpticsGroupName=["opticsGroup1"], rlnOpticsGroup=[1],
                               rlnMicrographOriginalPixelSize=[apix], rlnMicrographPixelSize=[apix],
                               rlnImagePixelSize=[apix], rlnImageSize=[box], rlnImageDimensionality=[2],
                               rlnVoltage=[s.kv], rlnSphericalAberration=[s.cs], rlnAmplitudeContrast=[s.amp_contrast]))
    mic = [f"Simulated/mic_{m + 1:06d}.mrc" for m in p["micrograph"]]
    parts = pd.DataFrame(dict(
        rlnImageName=names, rlnMicrographName=mic,
        rlnCoordinateX=p["coordinates"][:, 0], rlnCoordinateY=p["coordinates"][:, 1],
        rlnDefocusU=np.round(p["defocus_u"], 2), rlnDefocusV=np.round(p["defocus_v"], 2),
        rlnDefocusAngle=np.round(p["defocus_angle"], 3),
        rlnAngleRot=np.round(p["angles"][:, 0], 4), rlnAngleTilt=np.round(p["angles"][:, 1], 4),
        rlnAnglePsi=np.round(p["angles"][:, 2], 4),
        rlnOriginXAngst=np.round(-p["shift_a"][:, 0], 4), rlnOriginYAngst=np.round(-p["shift_a"][:, 1], 4),
        rlnOpticsGroup=np.ones(n, int)))
    path = job.out("particles.star")
    ws(path, dict(optics=optics, particles=parts))
    return path


def write_truth(job: Job, p: dict, names: list) -> str:
    """truth.csv: every particle's true parameters (shift_x_a / shift_y_a in Celeris's sign: particle =
    shift(projection); RELION's origin is minus that)."""
    import pandas as pd
    df = pd.DataFrame(dict(image=names, micrograph=p["micrograph"] + 1, rot=p["angles"][:, 0], tilt=p["angles"][:, 1],
                           psi=p["angles"][:, 2], shift_x_a=p["shift_a"][:, 0], shift_y_a=p["shift_a"][:, 1],
                           defocus_u=p["defocus_u"], defocus_v=p["defocus_v"], defocus_angle=p["defocus_angle"],
                           scale=p["scale"]))
    path = job.out("truth.csv")
    tmp = path + f".tmp{os.getpid()}"
    df.to_csv(tmp, index=False, float_format="%.5f")
    pathmap.replace(tmp, path)
    return path


@themed
def particles_figure(path: str, clean: np.ndarray, noisy: np.ndarray, angles: np.ndarray, sub: str = ""):
    """Eight particles: noise-free (top) and as simulated (bottom)."""
    import matplotlib.pyplot as plt
    from .plotstyle import GRAY, T, image_axes, norm_img, title
    k = len(clean)
    fig, axs = plt.subplots(2, k, figsize=(10.5, 3.3), squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.76, bottom=0.03, wspace=0.05, hspace=0.12)
    for i in range(k):
        for r, im in enumerate((clean[i], noisy[i])):
            ax = axs[r, i]
            image_axes(ax)
            ax.imshow(norm_img(im), cmap=GRAY)
        r_, t_, p_ = angles[i]
        axs[0, i].set_title(f"{r_:.0f}° / {t_:.0f}° / {p_:.0f}°", fontsize=7.5, color=T.ink2, fontweight="normal")
    axs[0, 0].set_ylabel("noise-free", fontsize=8, color=T.ink2)
    axs[1, 0].set_ylabel("simulated", fontsize=8, color=T.ink2)
    for ax in axs[:, 0]:
        ax.yaxis.set_visible(True)
        ax.set_yticks([])
    title(fig, "Simulated particles", (sub + " · " if sub else "") + "rot / tilt / psi above each")
    fig.savefig(path)
    plt.close(fig)


@logged
def run_simulate(project: Project, job, log=print) -> dict:
    from . import gpu
    from .engine import cap_memory
    from .jobs import map_to_box
    from .particlestore import write_stack
    from .volproj import parse_angles
    from .voltools import job_maps
    job = project.job(job)
    s = settings_of(job, SimulateSettings)
    check(s)
    t0 = time.time()
    warnings = []
    jm = job_maps(project, job.params["map"], cls=int(s.cls or 0), halves=False)
    v, ap0 = np.asarray(jm["map"], np.float32), float(jm["apix"])
    b0 = int(v.shape[0])
    apix = float(s.apix) if s.apix > 0 else ap0
    box = int(s.box_px) if s.box_px > 0 else (b0 if abs(apix / ap0 - 1) < 1e-6 else
                                              int(round(b0 * ap0 / apix / 2)) * 2)
    if box % 2:
        box += 1
    vt = torch.from_numpy(v)
    if box != b0 or abs(apix / ap0 - 1) >= 1e-6:
        vt = map_to_box(vt, ap0, box, apix)
        log(f"[sim] map {b0} px at {ap0:.4f} A/px -> {box} px at {apix:.4f} A/px")
    poses = (s.poses or "random").lower()
    listed = parse_angles(s.angles, str(project.root)) if poses == "list" else None
    n = int(s.n_particles) if s.n_particles > 0 else len(listed)
    p = draw(s, n, box, apix, listed)
    dev = gpu.default() if gpu.available() else "cpu"
    cap_memory(dev)
    sim = Simulator(vt.to(dev), apix, s, dev)
    sigma = sim.set_noise(p)
    n_mic = int(p["micrograph"][-1]) + 1
    log(f"[sim] {n:,} particles on {n_mic:,} micrographs, box {box} at {apix:.4f} A/px, SNR {s.snr:g} "
        f"(noise sd {sigma:.4g} x the map's projection units), on {dev}")
    folder = os.path.join(job.data_path, "Particles")
    os.makedirs(folder, exist_ok=True)
    names = [""] * n
    per = int(s.per_micrograph)
    batch = batch_size(box, dev)                     # particles in flight (from the free memory)
    group = max(1, batch // per)                     # whole micrographs per batch; a larger micrograph in parts
    t1 = time.perf_counter()
    show = np.arange(min(8, n))
    noisy = None
    for m0 in range(0, n_mic, group):
        sel_all = np.flatnonzero((p["micrograph"] >= m0) & (p["micrograph"] < m0 + group))
        y = np.empty((len(sel_all), box, box), np.float32)
        for i in range(0, len(sel_all), batch):
            y[i:i + batch] = sim.images(p, sel_all[i:i + batch]).cpu().numpy()
        if noisy is None:
            noisy = y[show].copy()
        for m in range(m0, min(n_mic, m0 + group)):
            rows = np.flatnonzero(p["micrograph"][sel_all] == m)
            path = os.path.join(folder, f"mic_{m + 1:06d}.mrcs")
            write_stack(path, y[rows], apix, fmt="mrcs", dtype="float32")
            rel = pathmap.rel(path, project.root)
            for j_, r in enumerate(rows):
                names[int(sel_all[r])] = f"{j_ + 1:06d}@{rel}"
        if m0 // group % 10 == 0:
            log(f"[sim] {int(sel_all[-1]) + 1:,} / {n:,} particles")
    t_sim = time.perf_counter() - t1
    log(f"[sim] {n:,} particles in {t_sim:.1f} s")
    star = write_star(project, job, p, names, box, apix, s)
    write_truth(job, p, names)
    clean = (sim.clean(p, show)[0] / sigma).cpu().numpy()
    sub = f"{n:,} particles · SNR {s.snr:g} · box {box} at {apix:.3f} Å/px"
    particles_figure(job.out("particles.png"), clean, noisy, p["angles"][show], sub)
    if p.get("defocus_raised"):
        warnings.append(f"{p['defocus_raised']:,} particles' drawn defocus was below {p['defocus_floor_a']:.0f} A "
                        f"(astigmatism_a / 2 + 100 A) and was set to it, so that no particle is overfocused: their "
                        f"defocus is not the value drawn")
    if s.bfactor == 0:
        warnings.append("bfactor 0: the simulated signal does not fall off with resolution")
    if s.particle_a > 0 and s.particle_a > box * apix:
        warnings.append(f"particle_a {s.particle_a:g} A is larger than the box ({box * apix:.0f} A)")
    imp = import_simulated(project, job, star, sim.diameter_a, log)
    isumm = project.summary_of(imp)
    summ = dict(particles=int(n), micrographs=int(n_mic), box=int(box), apix=round(apix, 5), poses=poses,
                snr=float(s.snr), noise_sigma=float(sigma), signal_variance=float(sim.signal_var),
                ice_share=float(s.ice_share), bfactor=float(s.bfactor), scale_sd=float(s.scale_sd),
                shift_a=float(s.shift_a), defocus_um=[float(s.defocus_min_um), float(s.defocus_max_um)],
                map=jm["name"], map_source=pathmap.rel(jm["source"], project.root),
                import_job=imp.name, particles_job=isumm.get("particles_job"),
                particle_a=round(sim.diameter_a, 1), simulation_seconds=round(t_sim, 2), device=str(dev), warnings=warnings,
                seconds=round(time.time() - t0, 1))
    project.set_status(job, "finished", summ)
    return summ


def import_simulated(project: Project, job: Job, star: str, diameter_a: float, log) -> Job:
    """The simulated star file as an ImportParticles job (input: the Simulate job), run here: its Import / MotionCtf /
    Extract jobs and the true poses as its particle table. White protein as written (invert no)."""
    from .importparticles import ImportParticlesSettings, run_import
    st = ImportParticlesSettings(path=star, particle_a=round(float(diameter_a), 1), invert="no", project_dir=str(project.root), sym="C1",
                                 ctf="auto", beam_tilt_groups="none", relion_optics="keep")
    imp = project.new_job("ImportParticles", dict(asdict(st)), [job], job.label or "simulated")
    log(f"[sim] importing the particles as {imp.name}")
    run_import(project, imp, log=log)
    return project.job(imp.id)


def key(s: dict) -> str:
    if not s.get("particles"):
        return ""
    return (f"{s['particles']:,} particles · SNR {s.get('snr', 0):g} · box {s.get('box')}"
            + (" · ⚠" if s.get("warnings") else ""))


def spec():
    """The SimulateParticles entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("SimulateParticles", "a particle stack simulated from a map at known poses (random or a list), with "
                   "a CTF over a defocus range, shifts, noise at a stated SNR, optional ice-like background and "
                   "per-particle contrast; imported as an ImportParticles job with the true poses", SimulateSettings,
                   (Input("map", (), kind="map", doc="the map the particles are projections of (any job holding a map; "
                                                     "a ModelMap job for an atomic model)"),),
                   simulate_job, run_simulate, key=key, figures=("particles.png",), holds=())
