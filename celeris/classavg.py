# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ClassAverages ("Class averages from 2D alignments"): the 2D classes of a Class2D job averaged again from particle
images at their stored class, in-plane angle and shift, with no new alignment: class averages recomputed from stored
2D alignments.

Uses: the same particles after CTF refinement or polishing, an unbinned re-extraction of the binned particles the
classification ran on (sharper classes at the finer pixel), a subset (a Select of the Class2D: its particles only), or
another mask / Wiener constant. The particles must share uids with the classification (any extraction of the same
picks does). Their shifts are the classification's, corrected for a box centre that moved: offset = t - (x_new -
x_old), with x the particles' centres on the micrograph (`shifts` auto; an extraction re-centred on these alignments
has x_new = x_old + t, so the residual is the rounding left). The averages are the engine's CTF-Wiener averages
(Classifier2D.average: the Class2D's own estimator, `wiener` its constant), at the new particles' pixel size up to
`max_res_a`.

Output: classes.mrcs (every class number of the Class2D, an empty class zero), gallery.png, the per-class counts and
correlation with the Class2D's own averages (resampled to the new grid) in the summary. Templates for Pick take it
as a Class2D job's classes.

From 3D poses (a refinement, one class of a 3D classification "job:class", a Select / latent selection of one, imported
poses): 2D classes by viewing direction. The directions are binned on the sphere (Fibonacci bins `view_deg` apart, as
RebalanceViews); each particle takes the copy of its pose under the user's `sym` (never applied unless the user states it) that falls in the
lowest bin, and its in-plane angle relative to that bin's reference pose (rot, tilt, 0): pose A = Rz(phi) A_bin
(nearly) is the engine's particle = rot_phi(class), phi = atan2(M[1, 0], M[0, 0]) of M = A A_bin^T (a direction near
a pole is no special case). Shifts are the 3D shifts (the same convention as 2D). A direction and its opposite are
mirror images: separate classes. Classes = the `max_classes` most populated bins, numbered by population, each with
its bin's (rot, tilt) in the summary table.

    j = jobs.new_job(project, "ClassAverages", {"class2d": 12, "particles": 20}, {})
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np

from .jobspec import params_of, settings_of, warn_mark
from .project import Job, Project, logged

SHIFTS = ("auto", "keep", "zero")
INVERT = ("class", "auto", "no", "yes")


@dataclass
class ClassAveragesSettings:
    classes: tuple = ()             # only these classes (1-based): of the Class2D, or of the 3D classification the
                                    # poses come from; empty: every class
    shifts: str = "auto"            # auto: the classification's shifts less the move of each particle's box centre
                                    # between the two extractions (exact for re-centred ones); keep: as classified;
                                    # zero: none (particles already centred)
    wiener: float = 0.1             # Wiener constant of the CTF-weighted average (relative to the mean CTF^2 weight)
    max_res_a: float = 0.0          # finest resolution in the averages (A; 0: the new particles' Nyquist)
    diameter_a: float = 0.0         # circular mask of the averages (A; 0: the Class2D's)
    invert: str = "class"           # contrast: class - as the classification decided; auto / no / yes as Class2D's
    view_deg: float = 10.0          # 3D poses: bin spacing of the viewing directions (deg; ~10: ~400 bins on the sphere)
    sym: str = "C1"                 # 3D poses: point group - symmetry-related views are one class (your choice)
    max_classes: int = 50           # 3D poses: the most populated view bins as classes (0: every occupied bin)
    gpus: str = "auto"              # GPUs: "auto" (one free), "any:2", "all" or a list like "0,2"


def _alignments(project: Project, ref) -> tuple:
    """("2d", the Class2D job, a Select of it or None) or ("3d", the input job, its class (0: none), the job holding
    its 3D poses)."""
    from .jobinputs import parse_ref, poses_of
    jr, k = parse_ref(ref)
    j = project.job(jr)
    if j.type == "Class2D":
        return "2d", j, None
    if j.type == "Select" and j.params.get("source") not in (None, ""):
        src = project.job(j.params["source"])
        if src.type == "Class2D":
            return "2d", src, j
    q = poses_of(project, j)
    if q is None and j.type == "Select":            # a selection on a latent model (Modes3D, ...): the nearest job
        for n in project.lineage(j)[1:]:            # it descends from that has 3D poses
            q = poses_of(project, project.job(n))
            if q is not None:
                break
    if q is None:
        raise ValueError(f"{j.name}: give a 2D classification (a Class2D job, or a Select of its classes) or particles "
                         f"with 3D poses (a refinement, one class of a 3D classification \"job:class\", or a selection "
                         f"of one)")
    return "3d", j, int(k or 0), q


def _class_job(project: Project, ref) -> tuple[Job, Job | None]:
    """(the Class2D job, a Select of it or None)."""
    a = _alignments(project, ref)
    if a[0] != "2d":
        raise ValueError(f"{project.job(ref).name}: give a 2D classification (a Class2D job, or a Select of its classes)")
    return a[1], a[2]


VIEW_BLOCK_BYTES = 256 * 2 ** 20     # view_classes: host memory of one block's pose x bin product


def view_classes(rot, tilt, psi, view_deg: float = 10.0, sym: str = "C1"):
    """3D poses (RELION degrees) -> (view bin per particle, the engine's in-plane angle per particle relative to the
    bin's reference pose (rot_b, tilt_b, 0), bin rot (nb,), bin tilt (nb,)). Each particle's symmetry copy A S is the
    one in the lowest bin (equivalent views share a bin); opposite directions stay apart (mirror images)."""
    import torch
    from .abinitio import euler_to_matrix, sphere_directions, symmetry_ops
    from .rebalance import directions
    rb, tb = sphere_directions(view_deg)
    B = torch.as_tensor(directions(rb.numpy(), tb.numpy()), dtype=torch.float64)
    Ab = euler_to_matrix(rb, tb, torch.zeros_like(rb)).double()
    ops = symmetry_ops(sym).double()
    A = euler_to_matrix(torch.as_tensor(np.asarray(rot, np.float64)), torch.as_tensor(np.asarray(tilt, np.float64)),
                        torch.as_tensor(np.asarray(psi, np.float64))).double()
    n = len(A)
    best = torch.full((n,), len(B), dtype=torch.long)
    arg = torch.zeros(n, dtype=torch.long)
    # rows per block from the bins: (rows x bins) float64 products of at most VIEW_BLOCK_BYTES (65,536 rows x 10,313
    # bins at view_deg 2 was 5.4 GB)
    ch = max(256, int(VIEW_BLOCK_BYTES // (8 * max(len(B), 1))))
    for i in range(0, n, ch):
        d = A[i:i + ch, 2, :]
        for g, S in enumerate(ops):                     # the direction of A @ S is d @ S
            k = ((d @ S) @ B.T).argmax(1)
            better = k < best[i:i + ch]
            best[i:i + ch] = torch.where(better, k, best[i:i + ch])
            arg[i:i + ch] = torch.where(better, torch.full_like(k, g), arg[i:i + ch])
    M = A @ ops[arg] @ Ab[best].transpose(1, 2)        # ~ Rz(phi): A S = Rz(phi) A_bin
    phi = torch.rad2deg(torch.atan2(M[:, 1, 0], M[:, 0, 0]))
    return best.numpy(), phi.numpy(), rb.numpy().astype(np.float64), tb.numpy().astype(np.float64)


def classavg_job(project: Project, class2d, particles, s: ClassAveragesSettings, label: str = "") -> Job:
    """class2d: a Class2D job (or a Select of it: only its particles); particles: the images to average (default: the
    classification's own)."""
    if s.shifts not in SHIFTS:
        raise ValueError(f"shifts={s.shifts!r}: one of {', '.join(SHIFTS)}")
    if s.invert not in INVERT:
        raise ValueError(f"invert={s.invert!r}: one of {', '.join(INVERT)}")
    if s.wiener <= 0:
        raise ValueError("wiener: > 0")
    a = _alignments(project, class2d)
    if a[0] == "3d":
        return _poses_job(project, a[1], a[2], a[3], particles, s, label)
    cj, sel = a[1], a[2]
    pj = project.job(particles) if particles not in (None, "", 0) else project.job(cj.params["particles"])
    ins = [project.job(class2d)] + ([pj] if pj.id != project.job(class2d).id else [])
    return project.new_job("ClassAverages", dict(params_of(s), classes_job=cj.id, select=sel.id if sel else 0,
                                                 particles=pj.id, classes=list(s.classes)),
                           ins, label or f"of{cj.id:03d}_on{pj.id:03d}")


def _poses_job(project: Project, j: Job, k: int, q: Job, particles, s: ClassAveragesSettings, label: str) -> Job:
    from .abinitio import symmetry_ops
    from .project import has_classes
    if not 2.0 <= s.view_deg <= 45.0:
        raise ValueError("view_deg: 2 - 45 degrees")
    if s.max_classes < 0:
        raise ValueError("max_classes: >= 0 (0: every occupied view)")
    sym = str(s.sym or "C1").strip().upper()
    symmetry_ops(sym)                               # (an unknown group raises here)
    cls = [int(c) for c in s.classes] or ([k] if k else [])
    if has_classes(q) and not cls and j.id == q.id:
        raise ValueError(f"{q.name} has classes: choose them (classes, or \"job:class\")")
    pj = project.job(particles) if particles not in (None, "", 0) else j
    ins = [j] + [x for x in (q, pj) if x.id != j.id]
    ins = [x for i, x in enumerate(ins) if x.id not in {y.id for y in ins[:i]}]
    return project.new_job("ClassAverages", dict(params_of(s), sym=sym, classes=cls, classes_job=0, select=0,
                                                 poses_from=j.id, poses=q.id, particles=pj.id),
                           ins, label or f"views_of{j.id:03d}_on{pj.id:03d}")


def _positions(project: Project, job: Job):
    """(uid, (x_a, y_a), copy or None) of the particles a job's images come from - copy where its images are copies of
    their own (an expanded Subtract: each copy's own box) -, None when the table has no positions."""
    from .jobinputs import images_of
    from .project import PARTICLE_JOBS
    im = images_of(project, job)
    ex = im if im.type in PARTICLE_JOBS else project.ancestor(im, PARTICLE_JOBS)
    if ex is None:
        return None
    t = project.table(ex, "particles")
    if not {"uid", "x_a", "y_a"} <= set(t.columns):
        return None
    e = t.read(["uid", "x_a", "y_a"] + (["copy"] if "copy" in t.columns else []))
    return (np.asarray(e["uid"], np.int64), np.stack([np.asarray(e["x_a"], np.float64), np.asarray(e["y_a"], np.float64)], 1),
            np.asarray(e["copy"], np.int64) if "copy" in e else None)


def _lookup(keys: np.ndarray, uid: np.ndarray) -> np.ndarray:
    """Index into keys of each uid (-1 if absent)."""
    o = np.argsort(keys)
    pos = np.searchsorted(keys[o], uid)
    ok = pos < len(o)
    ok[ok] = keys[o[pos[ok]]] == uid[ok]
    out = np.full(len(uid), -1, np.int64)
    out[ok] = o[pos[ok]]
    return out


def _resample(img: np.ndarray, apix0: float, apix1: float, b1: int) -> np.ndarray:
    """2D images at apix0 -> apix1 on a b1 box (exact Fourier crop / pad of the same field of view, centred)."""
    import torch
    x = torch.as_tensor(img, dtype=torch.float32)
    b0 = x.shape[-1]
    m = int(round(b0 * apix0 / apix1))                 # the old images' field at the new pixel size
    f = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))
    out = torch.zeros(x.shape[:-2] + (m, m), dtype=f.dtype)
    c0, c1 = b0 // 2, m // 2                           # (DC after fftshift; n // 2 negative, (n - 1) // 2 positive
    q, p = min(b0 // 2, m // 2), min((b0 - 1) // 2, (m - 1) // 2)       # frequencies: an odd box's last one kept)
    out[..., c1 - q:c1 + p + 1, c1 - q:c1 + p + 1] = f[..., c0 - q:c0 + p + 1, c0 - q:c0 + p + 1]
    y = torch.fft.ifft2(torch.fft.ifftshift(out, dim=(-2, -1))).real * (m * m) / (b0 * b0)
    if m >= b1:
        s = (m - b1) // 2
        return y[..., s:s + b1, s:s + b1].numpy()
    p = (b1 - m) // 2
    z = torch.zeros(x.shape[:-2] + (b1, b1))
    z[..., p:p + m, p:p + m] = y
    return z.numpy()


def _corr(a: np.ndarray, b: np.ndarray, r: float) -> float:
    n = a.shape[-1]
    c = np.arange(n) - n // 2
    m = (c[:, None] ** 2 + c[None, :] ** 2) <= r * r
    x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
    d = np.sqrt((x * x).sum()) * np.sqrt((y * y).sum())
    return float((x * y).sum() / d) if d > 0 else float("nan")


def class_averages(project: Project, job: Job, cj: Job, pj: Job, select: Job | None = None, classes=(), shifts="auto",
                   invert="class", diameter_a=0.0, max_res_a=0.0, wiener=0.1, gpus="auto", log=print, workdir=None,
                   per_class: int = 0, **load) -> dict:
    """The classes of cj (a Class2D, or a Select's particles of it) averaged from pj's images at cj's stored class,
    in-plane angle and shift (ClassAverages; Select's particle size). per_class > 0: at most that many particles of each
    class, at random (seed 0). load: extra Session.load parameters (image_mask_a). Returns dict(imgs (K, b, b), pops (K,)
    averaged, apix, K, particles, missing, note, diam, max_res, inv, cs = cj's summary)."""
    from .engine import release_cache
    from .jobs import POLARITY, _session, particle_source
    tab = project.table(cj, "particles").read()
    uid, cls = np.asarray(tab["uid"], np.int64), np.asarray(tab["cls"]).astype(np.int64)
    psi = np.asarray(tab["psi"], np.float64)
    t = np.stack([np.asarray(tab["shift_x_a"], np.float64), np.asarray(tab["shift_y_a"], np.float64)], 1)
    K = int(project.summary_of(cj).get("classes") or (cls.max() + 1))
    keep = cls >= 0
    if select is not None:
        keep &= np.isin(uid, np.asarray(project.selected_uids(select), np.int64))
    want = [int(c) for c in classes or ()]
    if want:
        if min(want) < 1 or max(want) > K:
            raise ValueError(f"classes {want}: {cj.name} has classes 1 - {K}")
        keep &= np.isin(cls, np.asarray(want) - 1)
    if per_class > 0:
        rng = np.random.default_rng(0)
        for k in np.unique(cls[keep]):
            rows = np.flatnonzero(keep & (cls == k))
            if len(rows) > per_class:
                keep[rng.choice(rows, len(rows) - per_class, replace=False)] = False
    src = particle_source(project, pj)
    puid = src.parts["celUid"].to_numpy(np.int64)
    gi = _lookup(puid, uid)
    found = keep & (gi >= 0)
    n_missing = int((keep & (gi < 0)).sum())
    if not found.any():
        raise ValueError(f"none of {cj.name}'s particles are in {pj.name} (no shared uids: another set of picks?)")
    note = "shifts as classified"
    if shifts == "zero":
        t = np.zeros_like(t)
        note = "no shifts"
    elif shifts == "auto":
        old, new = _positions(project, cj), _positions(project, pj)
        if old is not None and new is not None:
            io, inew = _lookup(old[0], uid), _lookup(new[0], uid)
            ok = (io >= 0) & (inew >= 0)
            move = np.zeros_like(t)
            move[ok] = new[1][inew[ok]] - old[1][io[ok]]
            t = t - move
            mv = np.linalg.norm(move[found], axis=1)
            note = (f"shifts less the move of the box centres (median {np.median(mv):.2f} A, max {mv.max():.2f} A)"
                    if mv.max() > 1e-3 else "shifts as classified (the same box centres)")
    log(f"[classavg] {int(found.sum()):,} particles of {cj.name} in {K} classes from {pj.name}"
        + (f" ({n_missing:,} not in it)" if n_missing else "") + f"; {note}")
    cs = project.summary_of(cj)
    inv = invert
    if inv == "class":
        inv = "yes" if cs.get("inverted") else "no"
    diam = diameter_a or float(cs.get("mask_a") or 0) or None
    max_res = max_res_a or 2.0 * src.apix
    rows = gi[found]
    if len(rows) < src.N:                        # load only the particles averaged (a Select's size: a sample of each class)
        keep_rows = np.unique(rows)
        src.subset(keep_rows)
        rows = np.searchsorted(keep_rows, rows)
    ses, _ = _session(project, job, src, diam, max_res, gpus, log, polarity=POLARITY[inv],
                      workdir=workdir or os.path.join(job.data_path, "session"), **load)
    try:
        clf = ses.clf
        # the contrast: only the engine's polarity decision sets the sign the images are read with (clf.flip) -
        # average() alone does not make it: without this call invert yes / the classification's inversion is not applied
        clf.ensure_polarity()
        inv = "yes" if clf.flip else "no"
        imgs = clf.average(rows, cls[found], K, psi=psi[found].astype(np.float32),
                           offsets=t[found].astype(np.float32), wiener=wiener)
        apix_out = clf.box_a / clf.bmax
        if clf.bmax < src.box:                       # (the engine's working box stops short of Nyquist): padded back
            imgs = _resample(imgs, apix_out, src.apix, int(src.box)).astype(np.float32)   # to the particles' own grid
            apix_out = float(src.apix)
    finally:
        clf = None                       # (the local name too: release_cache frees nothing while it holds the spectra)
        ses.unload()                     # its loader stopped first: left reading, it kept the classifier alive
    pops = np.bincount(cls[found], minlength=K)
    imgs[pops == 0] = 0
    return dict(imgs=imgs, pops=pops, apix=apix_out, K=K, particles=int(found.sum()), missing=n_missing, note=note,
                diam=diam, max_res=max_res, inv=inv, cs=cs)


EXTENT_RES_A = 20.0       # particle_extent: low-pass of the average (A)
EXTENT_K = 4.0            # ... density above this many robust sd of the box-edge ring counts as particle


def particle_extent(img: np.ndarray, apix: float, limit_a: float = 0.0) -> tuple[float, bool]:
    """The particle's projected extent in one class average (A): twice the largest radius of the density connected to
    the centre, 20 A low-passed, above EXTENT_K robust sd of the ring at 40-48 % of the box (the background). limit_a:
    the mask the average was made in (0: the box). Returns (extent, reached): reached = the density runs to within 10 %
    of the limit, so the particle may be larger (measure with a larger box / mask). An elongated membrane
    complex of ours (~250 A long in 3D), its two clearest views from a 422 A box without a 2D mask: 232 / 241 A at 5 sd,
    240 / 250 A at 3 sd; in the 225 A mask they were classified in, the density never stood out from the neighbours
    (crowded micrographs) - measure without the mask."""
    from scipy import ndimage
    img = np.asarray(img, np.float32)
    n = img.shape[-1]
    c = (n - 1) / 2
    y, x = np.indices((n, n))
    r = np.hypot(y - c, x - c) * apix
    lim = min(limit_a or n * apix, n * apix)
    lp = ndimage.gaussian_filter(img, EXTENT_RES_A / apix / 2.355)
    ring = lp[(r > 0.40 * n * apix) & (r < 0.48 * n * apix)]
    if not ring.size or not np.any(lp):
        return 0.0, False
    med = np.median(ring)
    sd = 1.4826 * np.median(np.abs(ring - med)) or float(ring.std()) or 1e-12
    lab, nl = ndimage.label((lp > med + EXTENT_K * sd) & (r < lim / 2))
    if not nl:
        return 0.0, False
    core = np.bincount(lab[r < max(20.0, 0.1 * lim)].ravel(), minlength=nl + 1)[1:]
    if not core.any():
        return 0.0, False
    rmax = float(r[lab == int(core.argmax()) + 1].max())
    return 2.0 * rmax, rmax > 0.45 * lim


def particle_size(imgs: np.ndarray, pops: np.ndarray, apix: float, limit_a: float = 0.0) -> tuple[float, bool, list]:
    """The particle's size from class averages (A): the population-weighted 90th percentile of the classes' extents (the
    longest dimension shows in side views, not in every class), whether classes holding >= 10 % of the particles reach
    the limit (a few junk classes spanning the mask do not count: INX-6's all 50 classes, 161 A, flagged by them before
    this rule), and every class's extent (None for an empty class)."""
    ext = [particle_extent(im, apix, limit_a) if p else None for im, p in zip(imgs, pops)]
    use = [(e[0], p, e[1]) for e, p in zip(ext, pops) if e is not None and e[0] > 0]
    if not use:
        return 0.0, False, ext
    e, w, hit = (np.array(v) for v in zip(*use))
    o = np.argsort(e)
    cw = np.cumsum(w[o]) / w.sum()
    size = float(e[o][min(len(o) - 1, int(np.searchsorted(cw, 0.9)))])
    return size, bool(w[hit.astype(bool)].sum() >= 0.1 * w.sum()), ext


@logged
def run_classavg(project: Project, job, log=print) -> dict:
    from .maputil import read_mrc
    from .plots import gallery
    job = project.job(job)
    s = settings_of(job, ClassAveragesSettings)
    if job.params.get("poses"):
        return _run_views(project, job, s, log)
    t0 = time.perf_counter()
    cj = project.job(job.params["classes_job"])
    sel = project.job(job.params["select"]) if job.params.get("select") else None
    pj = project.job(job.params["particles"])
    a = class_averages(project, job, cj, pj, select=sel, classes=job.params.get("classes") or (), shifts=s.shifts,
                       invert=s.invert, diameter_a=s.diameter_a, max_res_a=s.max_res_a, wiener=s.wiener, gpus=s.gpus,
                       log=log, workdir=os.path.join(job.data_path, "session"))
    imgs, pops, apix_out, K = a["imgs"], a["pops"], a["apix"], a["K"]
    diam, max_res, inv, note, n_missing, cs = a["diam"], a["max_res"], a["inv"], a["note"], a["missing"], a["cs"]
    found_n = a["particles"]
    project.write_mrc(job.out("classes.mrcs"), imgs, apix_out)
    # the classification's own averages on this grid: what changed
    cc = [None] * K
    f0 = cj.find("classes.mrcs")
    if f0:
        c0, a0 = read_mrc(f0)
        c0 = np.asarray(c0).reshape(-1, *np.asarray(c0).shape[-2:])
        if len(c0) == K:
            r0 = _resample(c0, float(a0), apix_out, imgs.shape[-1])
            rad = 0.5 * (diam or 0.8 * imgs.shape[-1] * apix_out) / apix_out
            cc = [round(_corr(imgs[k], r0[k], rad), 3) if pops[k] else None for k in range(K)]
    gallery(job.out("gallery.png"), imgs, pops, apix_out, title=f"{job.name} · class averages of {cj.name} from {pj.name}")
    ok = [c for c in cc if c is not None]
    size, reached, ext = particle_size(imgs, pops, apix_out, diam or 0.0)
    summ = dict(particles=found_n, classes=K, classes_job=cj.name, select=sel.name if sel else None,
                particles_job=pj.name, missing=n_missing, shifts=note, apix=round(apix_out, 4),
                box=int(imgs.shape[-1]), max_res_a=round(float(max_res), 2), inverted=inv == "yes",
                corr_with_classes_median=round(float(np.median(ok)), 3) if ok else None,
                table=[dict(cls=int(k) + 1, particles=int(pops[k]), corr_with_class=cc[k],
                            extent_a=round(ext[k][0], 1) if ext[k] else None) for k in np.argsort(-pops) if pops[k]],
                particle_size_a=round(size, 1) if size else None, particle_size_reached_limit=reached,
                seconds=round(time.perf_counter() - t0, 1), warnings=[])
    mask2d = float(cs.get("mask_a") or 0)
    if size:
        log(f"[classavg] particle size from the averages {size:.0f} A" + (" (at least: the density reaches the "
            f"{diam or apix_out * imgs.shape[-1]:.0f} A limit)" if reached else "") + f"; {cj.name}'s 2D mask {mask2d:.0f} A")
    if reached:
        summ["warnings"].append(f"the particles' density reaches the edge of the {diam or apix_out * imgs.shape[-1]:.0f} A "
                                f"{'mask' if diam else 'box'}: they are at least {size:.0f} A across - average them in a "
                                f"larger mask (diameter_a) or a larger box to measure their size")
    elif size and mask2d and size > mask2d:
        summ["warnings"].append(f"the particles are {size:.0f} A across, larger than {cj.name}'s {mask2d:.0f} A mask: "
                                f"classify and extract them with a particle size of about {size:.0f} A")
    if n_missing:
        summ["warnings"].append(f"{n_missing:,} of the classified particles are not in {pj.name}: averaged without them")
    if ok and np.median(ok) < 0.5:
        summ["warnings"].append(f"the averages differ from {cj.name}'s own (median correlation {np.median(ok):.2f}): "
                                f"other picks, another contrast (invert), or shifts that do not apply")
    project.set_status(job, "finished", summ)
    return summ


SELECT_SIZE_PER_CLASS = 2000   # select_size: particles per class averaged (our elongated set, 2 classes: 300 per class read
                               # 215 A, 1500 244 A; the 422 A box with all 6.8k 236 / 245 A; reading only these is seconds)
SELECT_SIZE_RES_A = 12.0       # ... finest resolution read (the measure low-passes to EXTENT_RES_A)


def select_size(project: Project, select, log=print) -> dict:
    """The particle size of a Select of 2D classes, measured where it can be: its classes averaged again from the
    Class2D's own particle stack without the particle mask (the box-edge window only, a circle of 0.95 x the box), at
    most SELECT_SIZE_PER_CLASS particles per class, and particle_size on them. Written into the Select's summary:
    particle_size_a, particle_size_reached_limit, a warning when the particles fill the box or are larger than the
    Class2D's mask. The 2D mask (1.25 x the extraction's particle size) cannot show a particle larger than it: our
    ~250 A membrane complex extracted at 180 A, classified in a 225 A mask - its masked classes could not tell its arms
    from the crowded neighbours. Runs in its own CPU process (start_select_size)."""
    sel = project.job(select)
    c = project.job(sel.params["source"])
    if c.type != "Class2D" or not sel.params.get("classes"):
        return {}
    pj = project.job(c.params["particles"])
    from .jobs import particle_source
    src = particle_source(project, pj)
    box_a = float(src.box) * float(src.apix)
    lim = 0.95 * box_a
    a = class_averages(project, sel, c, pj, classes=sel.params["classes"], diameter_a=lim,
                       max_res_a=max(SELECT_SIZE_RES_A, 2.0 * float(src.apix)), log=log,
                       workdir=os.path.join(sel.data_path, "size_session"), per_class=SELECT_SIZE_PER_CLASS,
                       image_mask_a=-1.0)
    size, reached, _ = particle_size(a["imgs"], a["pops"], a["apix"], lim)
    mask2d = float(a["cs"].get("mask_a") or 0)
    out = dict(particle_size_a=round(size, 1) if size else None, particle_size_reached_limit=reached,
               particle_size_from=f"{a['particles']:,} particles of the {len(sel.params['classes'])} classes averaged "
                                  f"without the 2D mask in {pj.name}'s {box_a:.0f} A box")
    warn = None
    if size and reached:
        warn = (f"the selected particles fill {pj.name}'s {box_a:.0f} A box: they are at least {size:.0f} A across - "
                f"extract them with a larger box (particle size above {size:.0f} A) and select again to measure them")
    elif size and mask2d and size > mask2d:
        warn = (f"the selected particles are {size:.0f} A across, larger than {c.name}'s {mask2d:.0f} A mask: extract "
                f"and classify them with a particle size of about {size:.0f} A")
    log(f"[select] particle size {size:.0f} A{' (at least)' if reached else ''} from {out['particle_size_from']}"
        f"; {c.name}'s mask {mask2d:.0f} A")
    sel = project.job(sel.id)                                  # (read again: the summary may have changed meanwhile)
    sm = dict(project.summary_of(sel))
    sm.update(out)
    if warn:
        sm["warnings"] = [w for w in (sm.get("warnings") or []) if "particles fill" not in w and "across, larger" not in w] + [warn]
    project.write_summary(sel, sm)
    return out


def start_select_size(project: Project, select) -> None:
    """select_size in its own detached CPU process (a Select is made in the dashboard, MCP or a job: none of them should
    read thousands of particle images). CELERIS_SELECT_SIZE: 0 = never, inline = in this process."""
    import subprocess
    import sys
    how = os.environ.get("CELERIS_SELECT_SIZE", "1").lower()
    if how in ("0", "off", "no"):
        return
    sel = project.job(select)
    if how == "inline":
        select_size(project, sel)
        return
    env = dict(os.environ, CELERIS_DEVICE="cpu", CUDA_VISIBLE_DEVICES="")
    with open(os.path.join(sel.path, f"j{sel.id:03d}_size.log"), "ab") as f:
        from .oomguard import child_env    # (the kernel's first choice when memory runs out, not the dashboard)
        subprocess.Popen([sys.executable, "-m", "celeris.classavg", "select-size", project.root, str(sel.id)], env=child_env(env),
                         stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)


def _shift_moves(project: Project, a: Job, b: Job, uid: np.ndarray, t: np.ndarray, found: np.ndarray, copy=None):
    """t less the move of each box centre from a's images to b's (shifts auto); (t, note). copy: the copy each pose is
    of, where a's or b's images are copies of their own (each copy's own box centre)."""
    from .jobs_sources import match_rows
    old, new = _positions(project, a), _positions(project, b)
    if old is None or new is None:
        return t, "shifts as aligned"
    io, inew = (match_rows(x[0], x[2] if copy is not None else None, uid, copy if x[2] is not None else None)
                for x in (old, new))
    ok = (io >= 0) & (inew >= 0)
    move = np.zeros_like(t)
    move[ok] = new[1][inew[ok]] - old[1][io[ok]]
    mv = np.linalg.norm(move[found], axis=1)
    if not len(mv) or mv.max() <= 1e-3:
        return t, "shifts as aligned (the same box centres)"
    return t - move, f"shifts less the move of the box centres (median {np.median(mv):.2f} A, max {mv.max():.2f} A)"


def _run_views(project: Project, job: Job, s: ClassAveragesSettings, log) -> dict:
    """ClassAverages from 3D poses: classes = view bins (module docstring)."""
    from .engine import release_cache
    from .jobs import POLARITY, _session, decide_contrast, particle_source
    from .plots import gallery
    from .rebalance import pose_rows
    t0 = time.perf_counter()
    j, q, pj = (project.job(job.params[x]) for x in ("poses_from", "poses", "particles"))
    sym = job.params.get("sym") or "C1"
    p = pose_rows(project, j, q, job.params.get("classes"), log)
    n = len(p["uid"])
    if n == 0:
        raise ValueError(f"no particles with poses in {j.name}")
    bins, phi, rb, tb = view_classes(p["rot"], p["tilt"], p["psi"], s.view_deg, sym)
    counts = np.bincount(bins, minlength=len(rb))
    order = [int(b) for b in np.argsort(-counts, kind="stable") if counts[b] > 0]
    if s.max_classes:
        order = order[:int(s.max_classes)]
    rank = np.full(len(rb), -1, np.int64)
    rank[order] = np.arange(len(order))
    K = len(order)
    cls = rank[bins]
    src = particle_source(project, pj)
    if p.get("copy") is not None and "celCopy" in src.parts:
        # images that are copies of their own (an expanded Subtract): the copy whose pose was kept, not the first one
        from .jobs_sources import match_rows
        gi = match_rows(src.parts["celUid"].to_numpy(np.int64), src.parts["celCopy"].to_numpy(np.int64),
                        p["uid"], p["copy"])
    else:
        gi = _lookup(src.parts["celUid"].to_numpy(np.int64), p["uid"])
    keep = cls >= 0
    found = keep & (gi >= 0)
    n_missing = int((keep & (gi < 0)).sum())
    if not found.any():
        if (gi >= 0).any():         # (shared uids, all in views past the cap: "no shared uids" was not the reason)
            raise ValueError(f"the {K} fullest views of {j.name} (max_classes) hold none of {pj.name}'s particles: "
                             f"its {int((gi >= 0).sum()):,} are in other views - raise max_classes (0: every view)")
        raise ValueError(f"none of {j.name}'s particles are in {pj.name} (no shared uids: another set of picks?)")
    t = np.stack([p["shift_x_a"], p["shift_y_a"]], 1)
    note = "shifts as aligned"
    if s.shifts == "zero":
        t, note = np.zeros_like(t), "no shifts"
    elif s.shifts == "auto":
        t, note = _shift_moves(project, q, pj, p["uid"], t, found, copy=p.get("copy"))
    if s.shifts != "zero":
        # a re-centring Subtract's images at consensus-frame poses: the shifts put the consensus centre at each class's
        # centre, the region (A c)_xy away from it - at the edge of the cut box, and smeared over a view bin's width.
        # About the region's centre instead (subtract.RecentredFrame.shifts), as the 3D jobs
        from . import abinitio as ab
        from .subtract import frame_note, images_frame
        rf = images_frame(project, pj, q, float(src.apix), int(src.box))
        if rf is not None:
            import torch
            A_ = ab.euler_to_matrix(*(torch.as_tensor(np.asarray(p[k_], np.float32)) for k_ in ("rot", "tilt", "psi")))
            t = rf.shifts(A_, torch.as_tensor(t).float()).numpy().astype(np.float64)
            note += "; " + frame_note(rf, q)
    log(f"[classavg] {n:,} particles of {j.name} with the poses of {q.name} in {int((counts > 0).sum())} of {len(rb)} "
        f"view bins ({s.view_deg:g} deg, {sym}); the {K} fullest as classes: {int(found.sum()):,} particles from "
        f"{pj.name}" + (f" ({n_missing:,} not in it)" if n_missing else "") + f"; {note}")
    diam = s.diameter_a or float(q.params.get("diameter_a") or 0) or None
    max_res = s.max_res_a or 2.0 * src.apix
    kw = {} if s.invert == "class" else dict(polarity=POLARITY[s.invert])
    ses, _ = _session(project, job, src, diam, max_res, s.gpus, log, workdir=os.path.join(job.data_path, "session"),
                      **kw)
    try:
        clf = ses.clf
        clf._wait_loaded(clf.N)
        if s.invert == "class":
            inv = decide_contrast(project, job, clf, log)
        else:                                       # auto / no / yes: the engine's decision sets the sign (clf.flip)
            clf.ensure_polarity()
            inv = bool(clf.flip)
        imgs = clf.average(gi[found], cls[found], K, psi=phi[found].astype(np.float32),
                           offsets=t[found].astype(np.float32), wiener=s.wiener)
        apix_out = clf.box_a / clf.bmax
        if clf.bmax < src.box:
            imgs = _resample(imgs, apix_out, src.apix, int(src.box)).astype(np.float32)
            apix_out = float(src.apix)
    finally:
        clf = None                       # (the local name too: release_cache frees nothing while it holds the spectra)
        ses.unload()                     # its loader stopped first: left reading, it kept the classifier alive
    pops = np.bincount(cls[found], minlength=K)
    project.write_mrc(job.out("classes.mrcs"), imgs, apix_out)
    gallery(job.out("gallery.png"), imgs, pops, apix_out,
            title=f"{job.name} · views of {j.name} ({s.view_deg:g} deg bins, {sym}) from {pj.name}")
    summ = dict(particles=int(found.sum()), classes=K, poses_job=q.name, poses_from=j.name, particles_job=pj.name,
                views=True, view_deg=float(s.view_deg), sym=sym, bins=int(len(rb)), bins_occupied=int((counts > 0).sum()),
                in_classes_share=round(float(keep.sum()) / n, 4), missing=n_missing, shifts=note,
                apix=round(apix_out, 4), box=int(imgs.shape[-1]), max_res_a=round(float(max_res), 2), inverted=bool(inv),
                table=[dict(cls=c + 1, particles=int(pops[c]), rot=round(float(rb[b]), 1), tilt=round(float(tb[b]), 1))
                       for c, b in enumerate(order)],
                seconds=round(time.perf_counter() - t0, 1), warnings=[])
    if n_missing:
        summ["warnings"].append(f"{n_missing:,} of the posed particles are not in {pj.name}: averaged without them")
    if keep.sum() < n:
        summ["warnings"].append(f"{n - int(keep.sum()):,} particles are in views past the {K} fullest (max_classes): "
                                f"left out")
    project.set_status(job, "finished", summ)
    return summ


def key(s: dict) -> str:
    if not s.get("particles"):
        return ""
    return (f"{s['particles']:,} ptcls · {s.get('classes')} classes · {s.get('apix')} Å/px"
            + warn_mark(s).replace(" · ", " "))


def spec():
    """The ClassAverages entry of jobs.registry()."""
    from .jobs import _IMPORTED, _PARTICLES, _POSES_CLS
    from .jobspec import Input, JobSpec
    return JobSpec("ClassAverages", "the 2D classes averaged again from particle images at their stored 2D "
                   "alignments (no new classification): after CTF refinement, polishing or an unbinned re-extraction; or "
                   "2D classes by viewing direction from 3D poses",
                   ClassAveragesSettings,
                   (Input("class2d", ("Class2D", "Select", "ParticleSets") + _POSES_CLS + _IMPORTED
                          + ("Reconstruct", "Sieve"), kind="job",       # (poses with their half sets, as a refinement's)
                          classes=True,
                          doc="the alignments: a 2D classification (a Select of its classes: only those particles), or "
                              "particles with 3D poses (a refinement, one class of a 3D classification \"job:class\", "
                              "a selection of one): classes by viewing direction"),
                    Input("particles", _PARTICLES, optional=True, kind="particles", classes=False,
                          doc="the particle images to average (default: the classification's own); the same picks")),
                   classavg_job, run_classavg, key=key, figures=("gallery.png",))


if __name__ == "__main__":                       # start_select_size's process: python -m celeris.classavg select-size ROOT ID
    from celeris.oomguard import apply as _oom_apply
    _oom_apply()                                   # (child_env: the kernel's first choice when memory runs out)
    import sys as _sys
    if len(_sys.argv) == 4 and _sys.argv[1] == "select-size":
        _p = Project(_sys.argv[2])
        try:
            select_size(_p, int(_sys.argv[3]), log=lambda *a: print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True))
        except Exception as e:                   # never fatal: the Select stands without its size
            print(f"[select] particle size not measured: {type(e).__name__}: {e}", flush=True)
