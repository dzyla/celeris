# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Modes3D on subtomogram particles (tilt stacks) and what reads its results.

tomo_modes3d: the covariance fit of covmodes.py with every tilt image of a particle at its own composite orientation
C_t = A_t Ms Mp, model shift and CTF x dose weight (each image's shell scaled by its rms weight: TiltImages), the
images of a particle grouped so that they share its one coordinate (covmodes.Groups). With rho_pt the whitened
residual of image t and B_pt = Q_t U its modes' projections, the particle's second moments are those of the
concatenation, E[rho_p rho_p^T] = B_p B_p^T + N_p with B_p = (B_p1; ...; B_pT) (each less its component along the
particle's whitened mean projection c_p, a unit vector over all its images; N_p the noise after that projection,
(I - c c^T) diag(nu) (I - c c^T), as for single particles), fitted without their diagonal:

    L(U) = sum_p sum_{a != b} (rho_pa rho_pb - (B_p B_p^T + N_p)_ab)^2     (a, b over all coefficients of all T_p
                                                                            images; N_p off the diagonal: the scale's)

so the products between two tilt images of one particle carry the covariance (their noise is independent) and the
diagonal left out is the particle's own. The coordinates on the fixed basis: z_p = (I + sum_t B_pt^T B_pt)^-1 sum_t
B_pt^T rho_pt. The contrast scale is one per particle, fitted over all its images. tilt_images n > 0 keeps each
particle's n images nearest 0 deg (1: the single-image model, for comparison).

Readers of a finished job: ModeMaps (series / path from the files; bins / clusters reconstructed from the tilt stacks,
tomo_mode_maps), the volume explorer (latent.py) and its lasso Select (source = the tilt-stack job: TomoRefine3D /
TomoReconstructParticle / TomoExtract take it by uid), and the artefact check's covariates (modecheck: tilt series,
defocus, depth, tilt images, the viewing direction - the missing wedge's orientation -, pose fit, scale, half set).
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import gpu
from .engine import release_cache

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
                         f"refine them first (TomoRefine3D or TomoReconstructParticle)")
    return r[0]


def poses_refusal(project, pj, qj, given) -> str:
    """Why Modes3D refuses poses from another job than the one behind its subtomogram particles."""
    return (f"Modes3D on subtomogram particles keeps the poses of the job behind them ({qj.name}, behind "
            f"{pj.name}); {given.name} was given as the poses: give the particles of that job (a class of it as "
            f"'{given.id}:k') as the particles, and no other poses")


def _diameter(project, pj, s_diam: float, box_a: float) -> float:
    d = float(s_diam or 0)
    if d <= 0:
        try:
            d = float(project.job(pj).params.get("diameter_a") or 0)
        except (KeyError, ValueError, TypeError):
            d = 0.0
    return d if d > 0 else 0.8 * box_a


# ------------------------------------------------------------------------------------------------ the Modes3D job
WBAR_MIN = 1e-4     # a shell of an image whose rms weight (CTF x dose x scale) is below this holds no observation: left
                    # out (its coefficients are not counted in the noise or the likelihood)


class TiltImages:
    """covmodes' view of a TomoSet (TomoSet.load): the attributes of a loaded classifier that covmodes.solve reads (dev,
    box_a, bmax, p.diameter_a) and its `images` hook. The stacks are premultiplied: x_t = w_t^2 P_t mu + noise, w_t =
    CTF x dose weight x scale (tomo_refine). The noise of a stored coefficient is not w_t n_t: the extraction
    multiplies by w_t and then masks and crops in real space, which mixes neighbouring coefficients, so the noise does
    not vanish where w_t does and x_t / w_t is unbounded near the CTF's zeros. The hook keeps x_t as it is and scales
    each image's shell by its rms weight wbar_t(k): the image x_t / wbar_t with the "CTF" w_t^2 / wbar_t, whose noise is
    taken as white per shell (the noise of x_t as the mean of w_t^2 over the shell times that of the raw image) - no
    division by w_t. Shells with wbar_t < WBAR_MIN are returned as not observed (valid False)."""

    def __init__(self, S, b: int, diameter_a: float, dev):
        from types import SimpleNamespace
        self.S, self.dev, self.box_a, self.bmax = S, dev, float(S.box_a), int(b)
        self.p = SimpleNamespace(diameter_a=float(diameter_a))
        self.envelope_a = 0.0

    def weights(self, j: np.ndarray, dev, b: int) -> torch.Tensor:
        """TomoSet.weights of images j (any order): CTF x dose weight x scale, each with its series' optics."""
        from .engine import ctf_2d, freqs
        from .tomo_extract import ctf_optics, dose_weight
        S = self.S
        fy, fx = freqs(b, dev)
        k = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / S.box_a
        ol = [ctf_optics(o, getattr(S, "ctf_mode", "fitted")) for o in (getattr(S, "optics_list", None) or [S.optics])]
        jt = torch.as_tensor(j, dtype=torch.long)
        cp, dose, og = S.ctfp[jt], S.dose[jt], S.img_optics[jt]
        out = torch.empty((len(jt), b, b // 2 + 1), device=dev)
        for g, o in enumerate(ol):
            s = torch.nonzero(og == g).squeeze(1)
            if len(s):
                out[s.to(dev)] = (ctf_2d(cp[s].to(dev), o, fy, fx, S.box_a, bfactor=getattr(S, "has_b", False))
                                  * dose_weight(k, dose[s].to(dev), o.voltage_kv))
        return out

    def spectra(self, j: np.ndarray, dev, b: int) -> torch.Tensor:
        S = self.S
        if len(j) and int(j[-1]) - int(j[0]) + 1 == len(j) and np.all(np.diff(j) == 1):
            return S.spectra(int(j[0]), int(j[-1]) + 1, dev, b)
        from .preprocess import crop_half
        img = (S.img[torch.as_tensor(j, device=S.img.device)] if isinstance(S.img, torch.Tensor) else S.img[j])
        x = torch.fft.rfft2(img.to(dev).float(), norm="forward")
        return crop_half(x, b, b) if b < S.c else x

    row_bytes = 0       # (set per run: the full-box load before the crop, per image - covmodes' batch size)

    def __call__(self, j, dev, b: int):
        from .engine import freqs
        j = np.asarray(j.cpu() if isinstance(j, torch.Tensor) else j, np.int64)
        x, w = self.spectra(j, dev, b), self.weights(j, dev, b)
        fy, fx = freqs(b, dev)
        sh = torch.round(torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)).long().reshape(-1)
        nsh = int(sh.max()) + 1
        w2 = (w * w).reshape(len(w), -1)
        cnt = torch.zeros(nsh, device=dev).index_add_(0, sh, torch.ones_like(sh, dtype=torch.float32))
        wbar = torch.sqrt(torch.zeros((len(w), nsh), device=dev).index_add_(1, sh, w2) / cnt.clamp_min(1))
        wbar = wbar[:, sh].reshape(w.shape)
        ok = wbar >= WBAR_MIN
        inv = torch.where(ok, 1.0 / wbar.clamp_min(WBAR_MIN), torch.zeros_like(wbar))
        return x * inv, w * w * inv, ok


OFFSET_STEPS = 6    # covmodes offset_steps for tilt stacks: a mean offset fitted before the modes. Without it a simulated
                    # set without heterogeneity (121 particles x 31 tilts, noise 1) gave a mode reproducing between the
                    # half sets (|cc| 0.66 - 0.74) whose coordinates were all alike (mean -0.92, sd 0.16): a difference
                    # between the images and the back-projected mean shared by every particle, which 31 images per
                    # particle make visible; with it 0.17 - 0.24 (three simulations), and the motion / occupancy modes
                    # unchanged (|r| 0.978 - 0.984 / 0.989 - 0.991). A diagonal (Richardson) correction of the mean
                    # did not remove it


def tilt_rows(S, particles: np.ndarray, tilt_images: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The images of particles (indices into S, increasing) - every one, or each particle's tilt_images nearest 0 deg
    (smallest |tilt|, then least dose) - in S's image order, and each image's position in `particles` (the group)."""
    particles = np.asarray(particles, np.int64)
    st = S.start
    n_img = st[particles + 1] - st[particles]
    if not tilt_images or tilt_images <= 0:
        rows = np.concatenate([np.arange(st[p], st[p + 1]) for p in particles]) if len(particles) else \
            np.zeros(0, np.int64)
        return rows, np.repeat(np.arange(len(particles)), n_img)
    ts = S.tp.ts_set.tilts
    col = "y_tilt" if "y_tilt" in ts else "tilt_deg"
    tilt = np.abs(np.asarray(ts[col], np.float64)[np.asarray(S.tilt_row, np.int64)])
    dose = np.asarray(S.dose, np.float64)
    rows, gid = [], []
    for g, p in enumerate(particles):
        r = np.arange(st[p], st[p + 1])
        keep = np.sort(r[np.lexsort((dose[r], tilt[r]))[:int(tilt_images)]])
        rows.append(keep)
        gid.append(np.full(len(keep), g))
    return np.concatenate(rows), np.concatenate(gid)


def solve_tilts(S, particles: np.ndarray, b: int, diameter_a: float, tilt_images: int = 0, dev=None, **kw) -> dict:
    """covmodes.solve on the tilt images of particles (indices into S, increasing): every image at its composite
    orientation C_t = A_t Ms Mp and model shift, the images of a particle grouped (covmodes.Groups: one coordinate per
    particle from all its images). kw: covmodes.solve's arguments. Returns its dict (z, z_var, scale per particle in
    the order of `particles`) with rows (images used), images (per particle) and envelope_a (the mean's sphere)."""
    from .abinitio import mask_diameter
    from .covmodes import solve
    dev = dev or gpu.default()
    rows, gid = tilt_rows(S, particles, tilt_images)
    pid = S.pid.numpy()
    C = S.At @ (S.Ms[pid] @ S.Mp[pid])
    t = -(S.At @ (S.Ms[pid] @ S.off[pid][:, :, None]))[:, :2, 0] + S.ishift
    src = TiltImages(S, b, diameter_a, dev)
    src.row_bytes = S.c * S.c * 6 + S.c * (S.c // 2 + 1) * 8 + b * (b // 2 + 1) * 24   # (float16 + float32 image, its
                                                                                       # rfft2; weights, scale, mask)
    rt = torch.as_tensor(rows)
    kw.setdefault("offset_steps", OFFSET_STEPS)
    res = solve(src, rt, C[rt], t[rt], groups=gid, images=src, **kw)
    res.update(rows=rows, images=np.bincount(gid, minlength=len(particles)), envelope_a=mask_diameter(src))
    return res


def tomo_modes3d(project, job, s, log=print) -> dict:
    """Modes3D on tilt stacks (modes.modes3d calls it): the covariance fit with each particle's tilt images grouped
    (solve_tilts), the half check as the single-particle job's, and the same files, summary and per-particle columns
    (mode_k, mode_k_sd, mode_k_half, mode_k_half_sd, half, scale) by uid."""
    from . import modes as md
    from . import progress
    from . import tomo_refine as tf
    from .clock import since
    from .jobs import map_to_box
    from .maputil import read_mrc
    if why := md.method_refusal(s.method if "method" in job.params else md.EARLIER_METHOD):
        raise ValueError(why)
    t0 = time.time()
    progress.stages([("load", "Load particles"), ("full", "All particles"),
                     *([("half1", "Half 1", ("full", 0.52)), ("half2", "Half 2", ("full", 0.52))] if s.half_check
                       else []),
                     ("outputs", "Maps and checks", ("full", 0.1))])
    progress.stage("load")
    dev = gpu.default()
    pj = project.job(job.params["particles"])
    qj = check_input(project, pj)
    q_ = job.params.get("poses")
    if q_ not in (None, "", 0) and project.job(q_).id != qj.id:
        raise ValueError(poses_refusal(project, pj, qj, project.job(q_)))
    S = tf.TomoSet.load(project, pj, dev, log=log, classes=tf.class_list(s.classes) or None,
                        diameter_a=s.diameter_a or float(qj.params.get("diameter_a") or 0))
    tf.scales_ignored(S, "Modes3D on tilt stacks", log)
    parts = np.arange(S.n)
    if s.max_particles and S.n > s.max_particles:
        parts = np.sort(np.random.default_rng(s.seed).choice(S.n, int(s.max_particles), replace=False))
    h = S.half.numpy()[parts]
    if s.half_check and (h == 0).sum() * (h == 1).sum() == 0:
        raise ValueError(f"the half check needs particles in both half sets ({int((h == 0).sum()):,} / "
                         f"{int((h == 1).sum()):,} here): more particles (max_particles), or half_check off")
    box_a = S.box_a
    b = S.box_for(max(0.8 * s.filter_res_a, 2.0 * S.apix))
    apix = box_a / b
    diam = _diameter(project, qj, s.diameter_a, box_a)
    mask, mask_src = None, "automatic (from the mean)"
    mj = job.params.get("mask")
    fm = project.job(mj).find("mask.mrc") if mj not in (None, "", 0) else qj.find("mask.mrc")
    if fm:
        mv, ma = read_mrc(fm)
        mask = torch.as_tensor(map_to_box(mv, ma, b, apix)).to(dev).float().clamp(0, 1)
        mask_src = project.rel(fm)
    n = len(parts)
    log(f"[modes] {n:,} subtomograms of {pj.name} at the poses of {qj.name}, "
        + (f"all their tilt images" if not s.tilt_images else f"the {s.tilt_images} tilt images nearest 0 deg")
        + f"; mask: {mask_src}")
    kw = dict(n_comp=s.n_modes, filter_res_a=s.filter_res_a, n_iter=s.n_iter or 12, sym=s.sym,
              highpass_a=s.highpass_a, scale=s.per_particle_scale, seed=s.seed, log=log, last=True)
    progress.stage("full")
    res = solve_tilts(S, parts, b, diam, s.tilt_images, dev, mask=mask, **kw)
    t_solve = time.time() - t0
    mask = res["mask"]
    K = s.n_modes
    rep = None
    if s.half_check:
        kept, H = {}, []
        for hh in (0, 1):
            progress.stage(f"half{hh + 1}")
            sel = np.flatnonzero(h == hh)
            r = solve_tilts(S, parts[sel], b, diam, s.tilt_images, dev, mask=mask, tag=f" half {hh + 1}",
                            **dict(kw, seed=int(s.seed) + 1 + hh))
            H.append(r["basis"])
            kept[hh] = dict(sel=sel, z=r["z"].numpy(), z_var=r["z_var"].numpy(), sd=r["sd"].numpy())
        rep = md.half_reproducibility(res["basis"], H[0], H[1], box_a)
        zh, zh_sd = md.half_coordinates(res["basis"], H, kept, res["sd"].numpy(), n)
        log(f"[modes] halves: per mode |cc| {rep['cc']}, agree to {rep['res_a']} A, subspace overlap "
            f"{rep['subspace_overlap']}")
        del H, kept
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
    project.write_mrc(job.out("mean.mrc"), mean_o, a_out)
    project.write_mrc(job.out("mask.mrc"), mask_o, a_out)
    for k in range(K):
        project.write_mrc(job.out(f"mode_{k + 1:02d}.mrc"), basis_o[k], a_out)
    zv = res["z_var"].numpy()
    cols = {f"mode_{k + 1}": z[:, k].astype(np.float32) for k in range(K)}
    cols.update({f"mode_{k + 1}_sd": np.sqrt(np.maximum(zv[:, k], 0)).astype(np.float32) for k in range(K)})
    if rep is not None:
        cols.update({f"mode_{k + 1}_half": zh[:, k] for k in range(K)})
        cols.update({f"mode_{k + 1}_half_sd": zh_sd[:, k] for k in range(K)})
    cols.update(half=h.astype(np.uint8), scale=scl.astype(np.float32), n_images=res["images"].astype(np.int16))
    write_particle_table(project, job, S, parts, cols)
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
    n_img = res["images"]
    tag = f"{job.name} · {n:,} subtomograms · {K} modes · {s.filter_res_a:g} Å · {s.sym}"
    outs = md.mode_outputs(job.out, mean_o, basis_o, sd_o, mask_o, a_out, sd_rel, half_cc, shown, s.filter_res_a, tag,
                           s.series_range, s.n_frames, write_mrc=project.write_mrc, log=log)
    md.variance_figure(job.out("variance.png"), sd_rel, half_cc, res["history"], tag, warnings)
    md.latent_figure(job.out("latent.png"), z, tag)
    modes_ = [dict(mode=k + 1, sd=round(float(sd_o[k]), 6), sd_rel_mean=round(sd_rel[k], 5),
                   z_sd=round(float(z[:, k].std()), 4), half_cc=None if not half_cc else half_cc[k],
                   status=md.status(None if not half_cc else half_cc[k]), display_res_a=shown[k],
                   series=project.rel(outs["series"][k]["cxc"])) for k in range(K)]
    summ = dict(particles=int(n), n_modes=K, modes=modes_, filter_res_a=s.filter_res_a, envelope_a=res["envelope_a"],
                reproducible=sum(m["status"] == "reproducible" for m in modes_),
                band_a=[round(x, 2) for x in res["band_a"]], sym=s.sym, mask=mask_src, box=b, apix=round(apix, 4),
                map_box=b_out, map_apix=round(a_out, 4), iterations=len(res["history"]), method=s.method,
                final_subspace_change=round(1 - last, 6) if last == last else None,
                half_check=rep, scale_sd=round(float(scl.std()), 4), seconds_solve=round(t_solve, 1),
                seconds=round(since(t0), 1), history=res["history"], warnings=warnings,
                gifs=[project.rel(g_) for g_ in outs["gifs"]], movies=[project.rel(m_) for m_ in outs["movies"]],
                mean=project.rel(job.find("mean.mrc")), images=int(n_img.sum()), poses_job=qj.name,
                frame=dict(kind="consensus"), **S.duplicates,
                tomo=dict(extraction=S.extract_job.name, poses_job=qj.name, tilt_images=int(s.tilt_images or 0),
                          images_per_particle=round(float(n_img.mean()), 2) if n else 0.0))
    tf._angle_warning(project, job, S, summ, lambda m: log(f"[modes] {m}"), gate=False)
    from . import modecheck
    modecheck.attach(project, job, summ, log=log)
    log("[modes] " + ", ".join(f"mode {m['mode']}: sd {m['sd_rel_mean'] * 100:.2f}% of |mean|"
                               + (f", halves |cc| {m['half_cc']:.2f} ({m['status']})" if m['half_cc'] is not None
                                  else "") for m in modes_) + f" ({summ['seconds']:.0f}s)")
    del S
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
        g = md.cluster_coordinates(lat, row, sel_modes, s.n_clusters, s.seed, s.deconvolve, log=log)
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
    try:                                # the images the job used (tilt_images n: at most n), else those extracted
        mt = project.table(v, "particles").read(["uid", "n_images"]) if v.type == "Modes3D" else None
    except (KeyError, OSError, ValueError):
        mt = None
    if mt is not None and "n_images" in mt:
        mu_ = np.asarray(mt["uid"], np.int64)
        om = np.argsort(mu_)
        pm = np.searchsorted(mu_[om], uid).clip(0, max(len(mu_) - 1, 0))
        okm = mu_[om[pm]] == uid
        nimg = np.where(okm, np.asarray(mt["n_images"], np.float64)[om[pm]], nimg)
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
