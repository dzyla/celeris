# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Modes of variation of subtomogram particles (Modes3D on tilt stacks): the probabilistic PCA of modes.py with every
tilt image of a particle in its likelihood, one latent coordinate per particle.

Model. Particle p (a TomoExtract tilt stack at the poses of a TomoRefine3D / TomoReconstructParticle / TomoClass3D job;
tomo_refine.TomoSet) is seen in tilt t at the composite orientation C_t = A_t Ms Mp with the model shift e_t, and its
images are premultiplied (RELION 5, TomoExtract): x_t = w_t^2 e_t a_p P_{C_t}(mu + sum_k z_pk W_k) + w_t n, w_t = CTF x
dose weight x scale at the particle's depth, n noise of power sigma2(k) per shell, z_p ~ N(0, I) shared by all its
tilts. modes.solve's EM with the per-image terms summed per particle (modes.solve tilt_pass):

    a_p      = sum_t sum_k D Re(P0* x_t) / sum_t sum_k D w_t^2 |P0|^2            (D = 2 / sigma2, half-plane counting)
    Sigma_p  = (I + sum_t sum_k D w_t^2 a_p^2 Re(P_k* P_l))^-1
    E[z_p]   = Sigma_p sum_t sum_k D a_p Re(P_k* (x_t - w_t^2 a_p P0))
    M-step   per Fourier voxel sum_t a^2 E[z^ z^T] D w_t^2 V = sum_t a E[z^] D x_t, each image at its own C_t
    sigma2   = sum |x - w^2 model|^2 / sum w^2 per shell                            (tomo_refine's)

so a particle's 20-40 tilts, each a different view, pin one coordinate: the high tilts with small w weigh little, and
the missing wedge is no hole in any particle's data - every particle contributes the views it has. The images are read
once (TiltData.prepare: band-limited spectra in the volume frame, float16) and every EM pass works from that cache.

Everything after the solve is Modes3D's: mean.mrc / mode_NN.mrc / mask.mrc, the particle table (uid, movie = tilt
series, mode_k, mode_k_sd, mode_k_half, mode_k_half_sd, scale, half, n_images), the half-set check, the figures, the
artefact check (modecheck: tilt series, defocus, depth, tilt images, the viewing direction - the missing wedge's
orientation -, pose fit, scale, half set); ModeMaps (series / path from the files; bins / clusters reconstructed from the
tilt stacks here, tomo_mode_maps), the volume explorer (latent.py) and its lasso Select (source = the tilt-stack job:
TomoRefine3D / TomoReconstructParticle / TomoExtract take it by uid).

tilt_images n (setting): only each particle's n tilt images nearest 0 deg (the least dose first among equal tilts);
n = 1 is the particles as single 2D images - what a single-particle Modes3D of the lowest tilt would see.

Synthetic checks (scripts/tomo_modes_eval.py, tests/test_tomo_modes.py) and real data: numbers in
docs/guide-sta.md "Modes of variation of subtomograms".
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import torch

from . import gpu
from .clock import since
from .engine import ctf_2d, freqs, gpu_free, release_cache

CACHE_GPU_SHARE = 0.3          # the spectra cache goes on the GPU when it takes less than this share of its free memory


# ------------------------------------------------------------------------------------------------ the data
class TiltData:
    """The images of some particles of a TomoSet (rows: particle indices into it, sorted; tilt_images n > 0: each
    particle's n tilts nearest 0 deg) for modes.solve: per image its band spectrum in the volume frame (moved by its
    model shift), its premultiplication weight w and composite orientation, cached by prepare(); particles in rows'
    order (S is sorted by half set, so each half's particles are contiguous)."""

    tilt_stacks = True

    def __init__(self, S, rows=None, tilt_images: int = 0, diameter_a: float = 0.0, dev=None, log=print):
        self.S = S
        rows = np.arange(S.n) if rows is None else np.sort(np.asarray(rows, np.int64))
        start = np.asarray(S.start, np.int64)
        nf = start[rows + 1] - start[rows]
        img = np.concatenate([np.arange(start[p], start[p + 1]) for p in rows]) if len(rows) else np.zeros(0, np.int64)
        pid = np.repeat(np.arange(len(rows)), nf)
        if tilt_images and int(tilt_images) > 0:                 # each particle's n tilts nearest 0 deg
            tilt = np.abs(tilt_angles(S)[img])
            dose = S.dose.numpy()[img]
            o = np.lexsort((dose, tilt, pid))
            first = np.concatenate([[0], np.cumsum(nf)[:-1]])
            rank = np.arange(len(o)) - first[pid[o]]
            keep = np.sort(o[rank < int(tilt_images)])
            img, pid = img[keep], pid[keep]
        cnt = np.bincount(pid, minlength=len(rows))
        self.rows, self.img, self.pid = rows, img, pid
        self.start = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
        self.n, self.m = len(rows), len(img)
        self.n_images = cnt
        self.max_images = int(cnt.max()) if len(cnt) else 1
        self.half = S.half.numpy()[rows]
        self.dev = dev or gpu.default()
        self.box_a = float(S.box_a)
        self.bmax = None
        self.p = SimpleNamespace(diameter_a=float(diameter_a or 0.8 * S.box_a))
        self.envelope_a = 0.0
        self.tilt_images = int(tilt_images or 0)
        self._key = None
        self.log = log

    def prepare(self, b: int, band: torch.Tensor, chk: torch.Tensor, ph: float, fxb: torch.Tensor, fyb: torch.Tensor,
                log=None):
        """Every image's spectrum on the band (rfft2, norm forward, Fourier-cropped to b), moved to the volume frame by
        its model shift and chk (abinitio.Volume.centre_phase), times 1 / scale (float16, real / imaginary), its weight
        w on the band (float16) and composite orientation; on the GPU when it fits (CACHE_GPU_SHARE), else in host
        memory. Kept for the next solve on the same band (the half solves)."""
        from .preprocess import crop_half
        log = log or self.log
        key = (int(b), int(band.sum()), float(fxb.float().abs().sum()))
        if self._key == key:
            return
        S, dev = self.S, self.dev
        t0 = time.time()
        P = int(band.sum())
        bix = torch.nonzero(band.reshape(-1)).squeeze(1)
        xc = torch.empty((self.m, P, 2), dtype=torch.float16)
        wc = torch.empty((self.m, P), dtype=torch.float16)
        Cc = torch.empty((self.m, 3, 3))
        from .tomo_refine import _image_batch
        step = _image_batch(S, b)
        scale = None
        fy, fx = freqs(b, dev)
        k = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / S.box_a
        for a in range(0, self.m, step):
            e = min(self.m, a + step)
            ii = self.img[a:e]
            im = S.img[torch.as_tensor(ii)] if torch.is_tensor(S.img) else S.img[ii]
            x = torch.fft.rfft2(im.to(dev, non_blocking=True).float(), norm="forward")
            x = (crop_half(x, b, b) if b < S.c else x).reshape(len(ii), -1)[:, bix]
            w = image_weights(S, ii, dev, fy, fx, k).reshape(len(ii), -1)[:, bix]
            t = image_shifts(S, ii).to(dev)
            x = x * torch.exp(1j * ph * (fxb[None] * t[:, 0, None] + fyb[None] * t[:, 1, None])) * chk
            if scale is None:                                  # float16: the spectra scaled to rms ~1 on the band
                scale = float(1.0 / (x.abs().pow(2).mean().sqrt().clamp_min(1e-30)))
            xc[a:e] = torch.view_as_real(x * scale).to(torch.float16).cpu()
            wc[a:e] = w.to(torch.float16).cpu()
            Cc[a:e] = image_composite(S, ii)
            del x, w, im
        nbytes = self.m * P * 6 + self.m * 36
        on_gpu = gpu.is_gpu(dev) and nbytes < CACHE_GPU_SHARE * gpu_free(dev)
        if on_gpu:
            xc, wc, Cc = xc.to(dev), wc.to(dev), Cc.to(dev)
        self.xc, self.wc, self.Cc, self.scale = xc, wc, Cc, scale or 1.0
        self.on_gpu = on_gpu
        self._key = key
        log(f"[modes] {self.n:,} particles, {self.m:,} tilt images ({self.m / max(self.n, 1):.1f} per particle"
            + (f", the {self.tilt_images} nearest 0 deg" if self.tilt_images else "")
            + f"): spectra on {P} frequencies of box {b} cached ({nbytes / 1e9:.2f} GB, "
            f"{'GPU' if on_gpu else 'host'}) in {time.time() - t0:.1f} s")

    def particles_per_batch(self, per_image: float, free: float) -> int:
        """Particles per batch: their images' share of the solve's per-image memory in a quarter of free."""
        nb_img = int(max(32, min(8192, 0.25 * free / max(per_image, 1.0))))
        return max(1, nb_img // max(self.max_images, 1))

    def batches(self, idx, nb: int, dev):
        """(i, m, lp, x, h, C) per batch of nb particles of idx (rows of this TiltData): i = position in idx, m
        particles, lp (mi,) each image's particle 0..m-1, x (mi, P) complex spectra (volume frame), h = w^2 (mi, P),
        C (mi, 3, 3) composite orientations."""
        idx = np.asarray(idx.cpu() if torch.is_tensor(idx) else idx, np.int64)
        for i in range(0, len(idx), nb):
            pj = idx[i:i + nb]
            m = len(pj)
            cnt = self.n_images[pj]
            if m and pj[-1] - pj[0] + 1 == m and (np.diff(pj) == 1).all():
                sl = slice(int(self.start[pj[0]]), int(self.start[pj[-1] + 1]))
            else:
                sl = torch.as_tensor(np.concatenate([np.arange(self.start[p], self.start[p + 1]) for p in pj]))
                if self.on_gpu:
                    sl = sl.to(self.xc.device)
            lp = torch.as_tensor(np.repeat(np.arange(m), cnt), device=dev)
            x = torch.view_as_complex(self.xc[sl].to(dev, non_blocking=True).float()) / self.scale
            h = self.wc[sl].to(dev, non_blocking=True).float() ** 2
            C = self.Cc[sl].to(dev, non_blocking=True)
            yield i, m, lp, x, h, C

    def free(self):
        self.xc = self.wc = self.Cc = None
        self._key = None


def tilt_angles(S) -> np.ndarray:
    """Each image's tilt angle (deg) of a TomoSet (its tilt row in the tilt series)."""
    T = S.tp.ts_set.tilts
    col = "y_tilt" if "y_tilt" in T else "tilt_deg"
    return np.asarray(T[col], np.float64)[np.asarray(S.tilt_row)]


def image_weights(S, ii, dev, fy, fx, k) -> torch.Tensor:
    """TomoSet.weights for the images ii (any index array): w = CTF x dose weight x scale, each with its series' optics."""
    from .tomo_extract import ctf_optics, dose_weight
    ii = torch.as_tensor(np.asarray(ii, np.int64))
    has_b = getattr(S, "has_b", False)
    mode = getattr(S, "ctf_mode", "fitted")                     # (the extraction's CTF mode: TomoSet.weights' w)
    ol = [ctf_optics(o, mode) for o in (getattr(S, "optics_list", None) or [S.optics])]
    b = len(fy)
    if len(ol) == 1:
        c = ctf_2d(S.ctfp[ii].to(dev), ol[0], fy, fx, S.box_a, bfactor=has_b)
        return c * dose_weight(k, S.dose[ii].to(dev), ol[0].voltage_kv)
    og = S.img_optics[ii]
    out = torch.empty((len(ii), b, b // 2 + 1), device=dev)
    for g, o in enumerate(ol):
        j = torch.nonzero(og == g).squeeze(1)
        if len(j):
            c = ctf_2d(S.ctfp[ii[j]].to(dev), o, fy, fx, S.box_a, bfactor=has_b)
            out[j.to(dev)] = c * dose_weight(k, S.dose[ii[j]].to(dev), o.voltage_kv)
    return out


def image_composite(S, ii) -> torch.Tensor:
    """C = A_t Ms Mp (n, 3, 3) of the images ii (host)."""
    ii = torch.as_tensor(np.asarray(ii, np.int64))
    p = S.pid[ii]
    return S.At[ii] @ (S.Ms[p] @ S.Mp[p])


def image_shifts(S, ii) -> torch.Tensor:
    """Model shifts t = -[A_t Ms o]_xy + the image's own shift (n, 2) Å of the images ii (host; TomoSet.shifts)."""
    ii = torch.as_tensor(np.asarray(ii, np.int64))
    p = S.pid[ii]
    o = S.off[p]
    return -(S.At[ii] @ (S.Ms[p] @ o[:, :, None]))[:, :2, 0] + S.ishift[ii]


# ------------------------------------------------------------------------------------------------ inputs
def tomo_particles(project, ref):
    """(tilt-stack job, uids or None) behind a Modes3D job's particles input, or None: not subtomogram particles."""
    if ref in (None, "", 0):
        return None
    from .tomo_class2d import tomo_behind
    try:
        return tomo_behind(project, ref)
    except (KeyError, ValueError):
        return None


def is_tomo(project, job) -> bool:
    """Whether a Modes3D / ModeMaps job works on tilt stacks."""
    j = project.job(job)
    if j.type == "ModeMaps":
        j = project.job(j.params["modes3d"])
    return j.type == "Modes3D" and tomo_particles(project, j.params.get("particles")) is not None


def check_input(project, particles):
    """The tilt-stack pose job behind a Modes3D particles input; raises when the particles carry no 3D poses."""
    from .tomo_refine import POSE_JOBS
    r = tomo_particles(project, particles)
    if r is None:
        raise ValueError(f"{project.job(particles).name} holds no subtomogram particles")
    if r[0].type not in POSE_JOBS:
        raise ValueError(f"Modes3D keeps the particles' poses fixed: {r[0].name} holds tilt stacks without 3D poses - "
                         f"refine them first (TomoRefine3D or TomoReconstructParticle) and choose that job")
    return r[0]


def _diameter(project, pj, s_diam: float, box_a: float) -> float:
    d = float(s_diam or 0)
    if d <= 0:
        try:
            d = float(project.job(pj).params.get("diameter_a") or 0)
        except (KeyError, ValueError, TypeError):
            d = 0.0
    return d if d > 0 else 0.8 * box_a


def _mask(project, job, qj, b: int, apix: float, S):
    """(mask on the working grid or None, description): the job's mask input, else the poses job's mask.mrc."""
    from .jobs import map_to_box
    from .maputil import read_mrc
    ref = job.params.get("mask")
    p, what = None, None
    if ref not in (None, "", 0):
        mj = project.job(ref)
        p, what = mj.find("mask.mrc"), mj.name
        if p is None:
            raise ValueError(f"{mj.name} has no mask.mrc")
    else:
        p = qj.find("mask.mrc")
        what = f"{qj.name} solvent mask" if p else None
    if p is None:
        return None, "automatic (from the mean)"
    v, ap = read_mrc(p)
    m = torch.as_tensor(map_to_box(v, ap, b, apix)).float().clamp(0, 1)
    if float(m.sum()) * apix ** 3 < 1000:
        return None, f"automatic (from the mean; {what} is nearly empty)"
    return m, what


# ------------------------------------------------------------------------------------------------ the Modes3D job
def tomo_modes3d(project, job, s, log=print) -> dict:
    """The work of a Modes3D job on tilt stacks (modes.modes3d calls it): files through job.out, the per-particle
    table, the summary returned."""
    from . import modes as md
    from . import progress
    from . import tomo_refine as tf
    t0 = time.time()
    progress.stages([("load", "Load particles"), ("full", "All particles"),
                     *([("half1", "Half 1", ("full", 0.52)), ("half2", "Half 2", ("full", 0.52))] if s.half_check else []),
                     ("outputs", "Maps and checks", ("full", 0.1))])
    progress.stage("load")
    if s.method != "ppca":
        raise ValueError("Modes3D on tilt stacks: method ppca (the covariance fit reads single-particle images)")
    pj = project.job(job.params["particles"])
    qj = check_input(project, pj)
    dev = gpu.default()
    classes = tf.class_list(s.classes) or None
    S = tf.TomoSet.load(project, pj, dev, log=log, classes=classes, diameter_a=s.diameter_a or
                        float(qj.params.get("diameter_a") or 0))
    tf.scales_ignored(S, "Modes3D on tilt stacks", log)   # (a refinement's particle_scale / weight: not applied)
    ej = S.extract_job
    diam = _diameter(project, qj, s.diameter_a, S.box_a)
    rows = np.arange(S.n)
    if s.max_particles and s.max_particles < S.n:
        rows = np.sort(np.random.default_rng(s.seed).choice(S.n, int(s.max_particles), replace=False))
    td = TiltData(S, rows, s.tilt_images, diam, dev, log=log)
    max_res = max(0.9 * s.filter_res_a, 2.0 * S.apix)
    b = S.box_for(max_res)
    td.bmax = b
    box_a = S.box_a
    apix = box_a / b
    mask, mask_src = _mask(project, job, qj, b, apix, S)
    n = td.n
    log(f"[modes] {n:,} subtomogram particles of {pj.name} ({ej.name}: {td.m:,} tilt images, "
        f"{td.m / max(n, 1):.1f} per particle) at the poses of {qj.name}; working box {b} at {apix:.2f} A; "
        f"mask: {mask_src}")
    kw = dict(n_comp=s.n_modes, filter_res_a=s.filter_res_a, n_iter=s.n_iter, lam=s.reg_lambda, sym=s.sym,
              highpass_a=s.highpass_a, scale=s.per_particle_scale, seed=s.seed, log=log, last=True)
    progress.stage("full")
    res = md.solve(td, torch.arange(n), None, None, mask=mask, **kw)
    t_solve = time.time() - t0
    mask = res["mask"]
    K = s.n_modes
    rep = None
    if s.half_check:
        kept, H = {}, []
        for hh in (0, 1):
            progress.stage(f"half{hh + 1}")
            sel = np.flatnonzero(td.half == hh)
            if len(sel) < max(4 * K, 10):
                raise ValueError(f"half set {hh + 1} has {len(sel)} particles: too few for the half check "
                                 f"(half_check off)")
            r = md.solve(td, torch.as_tensor(sel), None, None, mask=mask, tag=f" half {hh + 1}",
                         **dict(kw, seed=int(s.seed) + 1 + hh))
            H.append(r["basis"])
            kept[hh] = dict(sel=sel, z=r["z"].numpy(), z_var=None if r.get("z_var") is None else r["z_var"].numpy(),
                            sd=r["sd"].numpy())
        rep = md.half_reproducibility(res["basis"], H[0], H[1], box_a)
        zh, zh_sd = md.half_coordinates(res["basis"], H, kept, res["sd"].numpy(), n)
        log(f"[modes] halves: per mode |cc| {rep['cc']}, agree to {rep['res_a']} A, subspace overlap "
            f"{rep['subspace_overlap']}")
        del H, kept
    td.free()
    progress.stage("outputs")
    z, scl = res["z"].numpy(), res["scale"].numpy()
    b_out = md._map_box(S.c, b, box_a, s.filter_res_a)
    a_out = box_a / b_out
    mean_o = md.upsample(res["mean"], b_out).cpu().numpy()
    basis_o = np.stack([md.upsample(res["basis"][k], b_out).cpu().numpy() for k in range(K)])
    nrm = np.sqrt((basis_o.reshape(K, -1).astype(np.float64) ** 2).sum(1))
    basis_o = (basis_o / np.maximum(nrm, 1e-30)[:, None, None, None]).astype(np.float32)
    sd_o = res["sd"].numpy() * nrm
    mask_o = md.upsample(mask, b_out).clamp(0, 1).cpu().numpy()
    wmrc = project.write_mrc
    wmrc(job.out("mean.mrc"), mean_o, a_out)
    wmrc(job.out("mask.mrc"), mask_o, a_out)
    for k in range(K):
        wmrc(job.out(f"mode_{k + 1:02d}.mrc"), basis_o[k], a_out)
    zv = res.get("z_var")
    cols = {f"mode_{k + 1}": z[:, k].astype(np.float32) for k in range(K)}
    if zv is not None:
        cols.update({f"mode_{k + 1}_sd": np.sqrt(np.maximum(zv[:, k].numpy(), 0)).astype(np.float32) for k in range(K)})
    if rep is not None:
        cols.update({f"mode_{k + 1}_half": zh[:, k] for k in range(K)})
        cols.update({f"mode_{k + 1}_half_sd": zh_sd[:, k] for k in range(K)})
    write_particle_table(project, job, S, rows, dict(**cols, scale=scl.astype(np.float32),
                                                     half=td.half.astype(np.uint8),
                                                     n_images=td.n_images.astype(np.int16)))
    mnorm = float(np.sqrt(((mean_o.astype(np.float64) * mask_o) ** 2).sum()))
    sd_rel = [float(x) / max(mnorm, 1e-30) for x in sd_o]
    half_cc = rep["cc"] if rep else None
    shown = md.display_res(half_cc, rep["res_a"], s.filter_res_a) if rep else [float(s.filter_res_a)] * K
    warnings = []
    if half_cc:
        bad = [k + 1 for k in range(K) if half_cc[k] < md.REPRODUCIBLE]
        if bad:
            warnings.append(f"mode{'s' if len(bad) > 1 else ''} {', '.join(map(str, bad))} "
                            f"{'do' if len(bad) > 1 else 'does'} not reproduce between the half sets (|cc| < "
                            f"{md.REPRODUCIBLE}): noise rather than structure")
    last = res["history"][-1]["overlap"] if res["history"] else float("nan")
    if last == last and 1 - last > 1e-3:
        warnings.append(f"the modes still changed at the last iteration (1 - overlap {1 - last:.1e}): "
                        "more iterations")
    tag = f"{job.name} · {n:,} subtomograms · {K} modes · {s.filter_res_a:g} Å · {s.sym}"
    outs = md.mode_outputs(job.out, mean_o, basis_o, sd_o, mask_o, a_out, sd_rel, half_cc, shown, s.filter_res_a, tag,
                           s.series_range, s.n_frames, write_mrc=wmrc, log=log)
    md.variance_figure(job.out("variance.png"), sd_rel, half_cc, res["history"], tag, warnings)
    md.latent_figure(job.out("latent.png"), z, tag)
    modes_ = [dict(mode=k + 1, sd=round(float(sd_o[k]), 6), sd_rel_mean=round(sd_rel[k], 5),
                   z_sd=round(float(z[:, k].std()), 4), half_cc=None if not half_cc else half_cc[k],
                   status=md.status(None if not half_cc else half_cc[k]), display_res_a=shown[k],
                   series=project.rel(outs["series"][k]["cxc"])) for k in range(K)]
    summ = dict(particles=int(n), n_modes=K, modes=modes_, filter_res_a=s.filter_res_a,
                reproducible=sum(m["status"] == "reproducible" for m in modes_),
                band_a=[round(x, 2) for x in res["band_a"]], sym=s.sym, mask=mask_src, box=b, apix=round(apix, 4),
                map_box=b_out, map_apix=round(a_out, 4), iterations=len(res["history"]), method="ppca",
                final_subspace_change=round(1 - last, 6) if last == last else None,
                half_check=rep, scale_sd=round(float(scl.std()), 4), duplicates_removed=int(S.duplicates.get(
                    "duplicates_removed", 0) if isinstance(getattr(S, "duplicates", None), dict) else 0),
                seconds_solve=round(t_solve, 1), seconds=round(since(t0), 1), history=res["history"],
                warnings=warnings, gifs=[project.rel(g_) for g_ in outs["gifs"]],
                movies=[project.rel(m_) for m_ in outs["movies"]], mean=project.rel(job.find("mean.mrc")),
                images=int(td.m), poses_job=qj.name, frame=dict(kind="consensus"), halves_from="poses job",
                tomo=dict(extraction=ej.name, poses_job=qj.name, tilt_images=td.tilt_images, images=int(td.m),
                          images_per_particle=round(td.m / max(n, 1), 2), diameter_a=round(diam, 1)))
    tf._angle_warning(project, job, S, summ, lambda m: log(f"[modes] {m}"), gate=False)
    from . import modecheck
    modecheck.attach(project, job, summ, log=log)
    log("[modes] " + ", ".join(f"mode {m['mode']}: sd {m['sd_rel_mean'] * 100:.2f}% of |mean|"
                               + (f", halves |cc| {m['half_cc']:.2f} ({m['status']})" if m['half_cc'] is not None
                                  else "") for m in modes_) + f" ({summ['seconds']:.0f}s)")
    release_cache()
    return summ


def write_particle_table(project, job, S, rows, cols: dict, name: str = "particles"):
    """A per-particle table of tilt-stack particles (uid, movie = the tilt series), series by series."""
    ts = np.asarray(S.ts)[rows].astype(np.int64)
    order = np.lexsort((np.arange(len(rows)), ts))
    project.table(job, name).write(dict(uid=np.asarray(S.uid)[rows].astype(np.int64)[order],
                                        **{k: np.asarray(v)[order] for k, v in cols.items()}), ts[order])


# ------------------------------------------------------------------------------------------------ ModeMaps
MIN_GROUP = 2       # subtomograms a ModeMaps group needs for its half maps (both half sets too; report._GROUP_MIN)


def tomo_mode_maps(project, job, s, v, vs, vsum, K, sel_modes, log=print, t0=None) -> dict:
    """ModeMaps bins / clusters of a Modes3D job on tilt stacks: the particles grouped by their coordinates, each
    group's half maps reconstructed from its tilt stacks at the poses (tomo_refine.reconstruct_halves), FSC in the
    Modes3D job's mask; the table (uid, cls 0-based, the coordinates, half, prob_k) for the explorer and Select."""
    from . import modes as md
    from . import plots3d
    from . import tomo_refine as tf
    from .jobs import map_to_box, write_class_fsc
    from .maputil import read_mrc
    from .masking import _lowpass
    t0 = t0 or time.perf_counter()
    dev = gpu.default()
    pj = project.job(v.params["particles"])
    qj = check_input(project, pj)
    S = tf.TomoSet.load(project, pj, dev, log=log, classes=tf.class_list(vs.classes) or None,
                        diameter_a=vs.diameter_a or float(qj.params.get("diameter_a") or 0))
    tf.scales_ignored(S, "ModeMaps on tilt stacks", log)
    lat = project.table(v, "particles").read()
    u = np.asarray(lat["uid"], np.int64)
    o = np.argsort(u)
    pos = np.searchsorted(u[o], np.asarray(S.uid, np.int64)).clip(0, max(len(u) - 1, 0))
    ok = u[o[pos]] == np.asarray(S.uid, np.int64)
    if not ok.any():
        raise ValueError(f"none of the particles have coordinates in {v.name}")
    rows = np.flatnonzero(ok)
    row = o[pos[ok]]
    Z = np.stack([np.asarray(lat[f"mode_{k}"], np.float64)[row] for k in range(1, K + 1)], 1)
    n = len(rows)
    extra, edges, g = {}, None, None
    if s.kind == "clusters":
        md.clusters_refusal(n, s, v.name)
        g = md.gmm(Z[:, np.asarray(sel_modes) - 1], s.n_clusters, seed=s.seed)
        labels, ng = g["labels"], s.n_clusters
        extra = {f"prob_{k + 1}": g["probs"][:, k].astype(np.float32) for k in range(ng)}
        names = [f"cluster {k + 1}" for k in range(ng)]
    else:
        labels, edges = md.quantile_bins(Z[:, sel_modes[0] - 1], s.n_bins)
        ng = s.n_bins
        names = [f"bin {k + 1}" for k in range(ng)]
    log(f"[modes] {ng} {s.kind} on modes {sel_modes}: " + ", ".join(f"{int((labels == k).sum()):,}" for k in range(ng)))
    max_res = s.max_res_a or (0.0 if s.kind == "clusters" else vs.filter_res_a)
    b = S.box_for(max_res) if max_res > 0 else S.c
    box_a = S.box_a
    apix = box_a / b
    diam = _diameter(project, qj, vs.diameter_a, box_a)
    sphere = tf.sphere_for(S, b, diam, dev)
    fm = v.find("mask.mrc")
    fmask = sphere
    if fm:
        mv, ma = read_mrc(fm)
        cm = torch.as_tensor(map_to_box(mv, ma, b, apix)).to(dev).float().clamp(0, 1)
        if float(cm.sum()) * apix ** 3 > 1000:
            fmask = cm
    sym = s.sym or vs.sym or "C1"
    table, maps, res_g, fsc, edge_warn = [], [], [], {}, []
    for k in range(ng):
        use = np.zeros(S.n, bool)
        use[rows[labels == k]] = True
        nk = int(use.sum())
        row_ = dict(cls=k + 1, particles=nk, share=round(nk / max(n, 1), 4), resolution_a=None,
                    resolution_solvent_mask_a=None,
                    coordinates_mean=[round(float(x), 3) for x in Z[labels == k].mean(0)] if nk else None)
        hs = S.half.numpy()[use]
        if nk < MIN_GROUP or not (hs == 0).any() or not (hs == 1).any():
            maps.append(None)
            res_g.append(float("nan"))
            table.append(row_)
            continue
        h1v, h2v = tf.reconstruct_halves(S, b, sym, res_a=max_res, use=use, dev=dev)
        h1, h2 = h1v.real(), h2v.real()
        me = {}                                    # (the group's mask-edge check: its row and a warning)
        f_c, r_c = write_class_fsc(job, k + 1, h1, h2, fmask, box_a, f"{job.name} · {names[k]} · {nk:,} particles",
                                   mask_edge=me, log=log)
        row_.update(me.get("numbers") or {})
        if me.get("warning"):
            edge_warn.append(f"{names[k]}: {me['warning']}")
        avg = 0.5 * (h1 + h2)
        for nm, vol in ((f"class{k + 1:02d}_map_nomask.mrc", avg), (f"class{k + 1:02d}_map.mrc", avg * fmask),
                        (f"class{k + 1:02d}_half1_unfil.mrc", h1), (f"class{k + 1:02d}_half2_unfil.mrc", h2),
                        (f"class{k + 1:02d}_mask.mrc", fmask)):
            project.write_mrc(job.out(nm), vol.cpu().numpy(), apix)
        fsc[k] = f_c.cpu().numpy()
        maps.append(_lowpass(avg, apix, max(vs.filter_res_a, 2.2 * apix)).cpu().numpy())
        res_g.append(float(r_c))
        row_.update(resolution_a=round(float(r_c), 2), resolution_solvent_mask_a=round(float(r_c), 2))
        table.append(row_)
        log(f"[modes] {names[k]}: {nk:,} particles, {r_c:.2f} A (corrected)")
        del h1v, h2v, h1, h2, avg
    write_particle_table(project, job, S, rows, dict(
        cls=labels.astype(np.int16), half=S.half.numpy()[rows].astype(np.uint8),
        **{f"mode_{k}": Z[:, k - 1].astype(np.float32) for k in range(1, K + 1)}, **extra))
    tag = f"{job.name} · {v.name} · {n:,} subtomograms · {s.kind} · {sym}"
    centres = np.array([Z[labels == k].mean(0) if (labels == k).any() else np.full(K, np.nan) for k in range(ng)])
    md.latent_figure(job.out("latent.png"), Z.astype(np.float32), tag, labels=labels if s.kind == "clusters" else None,
                     edges=edges, comp=None if edges is None else sel_modes[0] - 1,
                     centres=centres if s.kind == "clusters" else None, names=names)
    vmask = md.upsample(torch.as_tensor(read_mrc(fm)[0]), b).clamp(0, 1).numpy() if fm else None
    md.groups_figure(job.out("map_views.png"), maps, names, [r_["particles"] for r_ in table], res_g, tag, vmask)
    curves = [(names[k], fsc[k]) for k in range(ng) if k in fsc][:3]
    if curves:
        plots3d.fsc_figure(job.out("fsc.png"), curves, box_a, apix, tag)
    if s.kind == "bins":
        frames = [job.find(f"class{k + 1:02d}_map_nomask.mrc") for k in range(ng) if maps[k] is not None]
        ok_maps = [m_ for m_ in maps if m_ is not None]
        if frames:
            md.write_cxc(job.out("bins.mrc")[:-4] + ".cxc", frames, md.surface_level(ok_maps[0], vmask))
    summ = dict(kind=s.kind, modes3d=v.name, particles=int(n), modes=sel_modes, classes=len(table), class_table=table,
                cls_base=0, sym=sym, box=b, apix=round(apix, 4), seconds=round(time.perf_counter() - t0, 1),
                poses_job=qj.name, frame=dict(kind="consensus"),
                tomo=dict(extraction=S.extract_job.name, poses_job=qj.name))
    if edge_warn:
        summ.setdefault("warnings", []).extend(edge_warn)
    if g is not None:
        summ.update(bic=round(g["bic"], 1), cluster_means=[[round(float(x), 3) for x in m] for m in g["means"]],
                    confident=int((g["probs"].max(1) > 0.9).sum()))
    else:
        summ["bin_edges"] = [round(float(x), 4) for x in edges]
    tf._angle_warning(project, job, S, summ, lambda m: log(f"[modes] {m}"), gate=False)
    tf._not_assessed(summ)
    from . import modecheck
    modecheck.attach(project, job, summ, log=log)
    release_cache()
    return summ


# ------------------------------------------------------------------------------------------------ artefact check
def covariates(project, job, uid: np.ndarray, put, skipped: list) -> np.ndarray:
    """modecheck.gather's covariates of a tilt-stack Modes3D job's particles (rows in uid's order), each through put(key,
    label, kind, values, ...): the tilt series (the grouping micrographs are in single-particle data) and its order, the
    defocus at the particle's lowest tilt (its depth's), its depth in the tomogram, its number of tilt images, the
    viewing direction at its lowest tilt - where its missing wedge lies - and that view's tilt, the pose fit, the half
    set. Returns each row's tilt-series index (-1 none: modecheck's micrograph level)."""
    from .tomo_extract import TomoParticles
    from .tomo_pick import euler, matrices
    from .tomo_refine import POSE_JOBS, extraction_of, read_poses
    v = project.job(job)
    qj = tomo_particles(project, v.params["particles"])[0]
    tp = TomoParticles.load(project, extraction_of(project, qj))
    P, T = tp.particles, tp.tilts
    pu = np.asarray(P["uid"], np.int64)
    o = np.argsort(pu)
    pos = np.searchsorted(pu[o], uid).clip(0, max(len(pu) - 1, 0))
    ok = pu[o[pos]] == uid
    pr = np.where(ok, o[pos], -1)                         # each row's particle in the extraction
    n = len(uid)

    def at(vals, fill=np.nan):
        vals = np.asarray(vals, np.float64)
        out = np.full((n,) + vals.shape[1:], fill)
        out[ok] = vals[pr[ok]]
        return out

    ts = at(np.asarray(P["ts"], np.float64))
    mic = np.full(n, -1, np.int64)
    fin = np.isfinite(ts)
    if fin.any():
        _, mic[fin] = np.unique(ts[fin].astype(np.int64), return_inverse=True)
    if len(np.unique(mic[fin])) >= 2:
        put("tilt_series", "the tilt series", "category", np.where(fin, mic, np.nan).astype(np.float64),
            level="particle")
        put("order", "the tilt-series order", "continuous", ts)
    else:
        skipped.append("tilt series: one only")
    # per particle its lowest-tilt image (the tilt nearest 0 deg, least dose first): defocus, view; its image count
    ts_set = tp.ts_set
    col = "y_tilt" if "y_tilt" in ts_set.tilts else "tilt_deg"
    tilt_all = np.asarray(ts_set.tilts[col], np.float64)
    geo = {int(t): ts_set.geometry(int(t))[:2] for t in np.unique(np.asarray(P["ts"])[pr[ok]])}
    dfz, nimg = np.full(n, np.nan), np.full(n, np.nan)
    A0 = np.tile(np.eye(3), (n, 1, 1))
    pre = np.asarray(T["pre_exposure"], np.float64)
    du, dv = np.asarray(T["defocus_u"], np.float64), np.asarray(T["defocus_v"], np.float64)
    trow = np.asarray(T["row"]).astype(np.int64)
    for i in np.flatnonzero(ok):
        p = int(pr[i])
        fr = tp.frames(p)
        if not len(fr):
            continue
        gr, A = geo[int(P["ts"][p])]
        rw = trow[fr]
        k = int(np.lexsort((pre[fr], np.abs(tilt_all[gr[rw]])))[0])
        dfz[i] = 0.5 * (du[fr[k]] + dv[fr[k]])
        nimg[i] = len(fr)
        A0[i] = A[rw[k]]
    put("defocus", "the defocus (lowest tilt, at the particle's depth)", "continuous", dfz)
    put("depth", "the depth in the tomogram", "continuous", at(np.asarray(P["z_a"], np.float64)))
    put("n_images", "the number of tilt images", "continuous", nimg)
    if qj.type not in POSE_JOBS:
        skipped.append("viewing direction: no poses")
        return mic
    q = read_poses(project, qj)
    qu = np.asarray(q["uid"], np.int64)
    oq = np.argsort(qu)
    pq = np.searchsorted(qu[oq], uid).clip(0, max(len(qu) - 1, 0))
    okq = qu[oq[pq]] == uid
    rq = oq[pq]
    Ms = matrices(at(np.c_[P["sub_rot"], P["sub_tilt"], P["sub_psi"]], 0.0))
    Mp = matrices(np.where(okq[:, None], np.c_[q["rot"], q["tilt"], q["psi"]][rq], 0.0))
    d = np.where((ok & okq)[:, None], euler(A0 @ Ms @ Mp)[:, :2].astype(np.float64), np.nan)
    put("wedge", "the viewing direction at the lowest tilt (the missing wedge's orientation)", "direction", d,
        sym=str((qj.params or {}).get("sym") or "C1"))
    put("tilt", "the view's tilt angle", "continuous", d[:, 1])
    if "fit" in q and np.ptp(np.asarray(q["fit"], np.float64)) > 0:
        put("fit", "pose confidence (fit)", "continuous", np.where(okq, np.asarray(q["fit"], np.float64)[rq], np.nan))
    else:
        skipped.append("pose confidence: not in the poses")
    return mic
