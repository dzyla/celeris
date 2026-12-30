# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""2D classification of subtomogram particles (TomoExtract tilt stacks): each particle as ONE 2D image, its tilt image
nearest 0 deg (the lowest |tilt|, among those the first acquired: the least dose), with that image's own CTF, so the
ordinary Class2D engine sorts the particles and a Select of its good classes goes on to TomoRefine3D /
TomoReconstructParticle / TomoExtract (re-extraction) by particle uid.

Images. TomoExtract stacks are premultiplied (RELION 5): x_t = w_t^2 P_t + w_t n, w_t = scale_t x CTF_t (defocus at the
particle's depth, TomoExtract) x dose weight_t (pre-exposure). The source gives the engine x with the CTF
w^2 = scale^2 CTF^2 x dose weight^2 (engine Optics.premultiplied: ctf_2d returns scale x sin(chi)^2 x exp(-B s^2 / 4)),
so its class averages are sum(w^2 x) / sum(w^4) per frequency - the particle, not a CTF^2-filtered average. Stacks cut
without the CTF (premultiply_ctf off) keep the ordinary CTF (scale x CTF x the dose weight's envelope). The dose
weight (Grant & Grigorieff at the tilt's pre-exposure, tomo_extract.dose_weight, x a TomoCtfRefine per-tilt B) is not a
Gaussian in frequency; it goes into the CTF table's B-factor column as the B fitted to ln(weight) by least squares up
to Nyquist (at the lowest tilt's ~0-3 e/Å^2 the weight is within a few % of 1 below 10 Å: the fit matters little).

tilt_images n > 1: the sum of the particle's n tilt images nearest 0 deg (within max_tilt_deg of the nearest), each
already centred on the particle's projected position by the extraction; they share the detector frame, so in plane
they agree, and they differ by the few degrees of tilt about the tilt axis (other views of the particle). Their CTF in
the table is one CTF at the scale-weighted mean defocus, scale = the sum of the scales (squared, premultiplied), B from
the summed dose weights - exact for a single tilt, approximate for several (the tilts' defoci differ by their depth
term x sin(tilt) and the per-tilt fit; at bin >= 4 the CTF barely changes over a few hundred Å).

Not projections of reconstructed subtomograms: a subtomogram's missing wedge lies along the beam in the tomogram
frame, so a projection of it carries the wedge in a direction set by how the particle sits relative to the beam -
2D classes of such projections sort the particles by wedge orientation as much as by structure. A tilt image near 0
deg has no wedge: it is the ordinary projection of the particle, as in single-particle cryo-EM.

    src = tomo_source(project, job, tilt_images=1)       # job: TomoExtract / TomoRefine3D / TomoReconstructParticle /
                                                         # TomoClass3D, or a Select / Class2D of such particles
    src.N, src.box, src.apix, src.ctf (N x 6), src.optics, src.parts (celUid, celMovie = tilt series), src.chunks()

scripts/tomo_class2d_eval.py measures it (a phantom with junk, the RELION 5 HIV tutorial with junk picks added).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .jobrules import TOMO_PARTICLE_JOBS  # noqa: F401
from .pickjobs import PICK_JOB_TYPES

# TOMO_PARTICLE_JOBS (jobrules): tilt-stack particles
TOMO_SELECTION_JOBS = ("Select", "Class2D")     # 2D classifications of them and selections of their classes
TOMO_LATENT_JOBS = ("Modes3D", "ModeMaps", "StatePathway")    # modes of their variation, classes along them, the
                                                                # landscape over them (tomo_modes)
TOMO_2D_OK = ("Class2D", "Select")              # the 2D job types that take tomography particles (or their classes)
TOMO_OK = TOMO_2D_OK + ("Modes3D",)             # ... and the other single-particle types that take them (tomo_modes)
MAX_TILT_DEG = 10.0     # tilt_images > 1: only tilts within this of the particle's nearest-to-0 one


def tomo_behind(project, job, _depth: int = 0):
    """The tilt-stack job behind a job and the particle uids it keeps: (tomo job, uids or None = all), or None when
    the job holds no tomography particles. A Select keeps its uids; a Class2D all of its particles' (its particles
    input: a tomo job, or a Select of one); a tomo job itself (None)."""
    if job is None or _depth > 12:
        return None
    job = project.job(job)
    if job.type in TOMO_PARTICLE_JOBS:
        return job, None
    if job.type == "Select":
        src = job.params.get("source")
        if src in (None, "", 0):
            return None
        up = tomo_behind(project, src, _depth + 1)
        if up is None:
            return None
        try:
            u = np.asarray(project.selected_uids(job), np.int64)
        except (OSError, ValueError, KeyError):         # (a Select still waiting for its choice: no table yet)
            u = None
        if up[1] is not None and u is not None:
            u = np.intersect1d(u, up[1])
        return up[0], (u if u is not None else up[1])
    if job.type in ("Class2D",) + TOMO_LATENT_JOBS:
        p = job.params.get("particles") or job.params.get("latent")
        return None if p in (None, "", 0) else tomo_behind(project, p, _depth + 1)
    return None


def is_tomo(project, job) -> bool:
    """Whether a job's particles are tomography particles (a tilt-stack job, or a Class2D / Select of them)."""
    try:
        j = project.job(job)
    except KeyError:
        return False
    if j.type in TOMO_PARTICLE_JOBS:
        return True
    if j.type not in TOMO_SELECTION_JOBS + TOMO_LATENT_JOBS:
        return False
    for _ in range(12):                                 # (cheap: params only, no tables)
        nxt = j.params.get("source") if j.type == "Select" else (j.params.get("particles") or j.params.get("latent"))
        if nxt in (None, "", 0):
            return False
        try:
            j = project.job(nxt)
        except KeyError:
            return False
        if j.type in TOMO_PARTICLE_JOBS:
            return True
        if j.type not in TOMO_SELECTION_JOBS + TOMO_LATENT_JOBS:
            return False
    return False


def refusal(project, consumer: str, job) -> str | None:
    """Why a job type cannot take this job as particles (tomography particles in a single-particle job, or a
    single-particle selection in a tomography job), or None."""
    from .tomojobs import TOMO_JOB_TYPES
    try:
        j = project.job(job)
    except KeyError:
        return None
    if j.type not in TOMO_SELECTION_JOBS:
        return None
    tomo = is_tomo(project, j)
    if tomo and consumer not in TOMO_OK and consumer not in TOMO_JOB_TYPES:
        return (f"{j.name} holds tomography particles (tilt stacks): {consumer} works on single-particle images. "
                "Use them in TomoRefine3D, TomoReconstructParticle or TomoExtract")
    if not tomo and consumer in TOMO_JOB_TYPES:
        return f"{j.name} holds no tomography particles: {consumer} takes a selection of a Class2D on tilt-stack particles"
    return None


def selected_uids(project, job) -> np.ndarray | None:
    """The uids a Select / Class2D keeps of its tomo job (None: all; a tomo job itself: None)."""
    r = tomo_behind(project, job)
    return None if r is None else r[1]


def dose_bfactor(k: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """B (Å^2) per row with exp(-B k^2 / 4) closest to weights (rows, len(k)) in ln by least squares (k in 1/Å)."""
    lw = np.log(np.clip(weights, 1e-6, None))
    k2 = k ** 2
    return -4.0 * (lw * k2).sum(-1) / max(float((k2 * k2).sum()), 1e-30)


class TomoSource:
    """Tilt-stack particles as a 2D particle source (sources.py's interface: N, box, apix, ctf (N x 6), optics, parts,
    chunks(), subset(), kind "celeris": white protein as written). One image per particle: its tilt image nearest 0
    deg, or the sum of its tilt_images nearest ones."""

    kind = "celeris"
    NATIVE16 = False
    polarity_hint = None

    def __init__(self, project, job, uids=None, tilt_images: int = 1, max_tilt_deg: float = MAX_TILT_DEG,
                 log=print):
        import torch
        from .engine import Optics
        from .tomo_extract import TomoParticles, dose_weight
        from .tomo_refine import POSE_JOBS, extraction_of, read_poses
        job = project.job(job)
        ej = extraction_of(project, job)
        tp = TomoParticles.load(project, ej)
        if not tp.n:
            raise ValueError(f"{ej.name} has no particles")
        if getattr(tp, "ctf_mode", "fitted") != "fitted":   # (the 2D CTF table below is the fitted CTF's)
            raise ValueError(f"{ej.name} was extracted with ctf {tp.ctf_mode}: 2D classification of tilt stacks takes "
                             "stacks with the fitted CTF")
        self.tp, self.extract_job, self.job = tp, ej, job
        P, T = tp.particles, tp.tilts
        keep = np.ones(tp.n, bool)
        if job.type in POSE_JOBS:                     # the particles the refinement / reconstruction used
            q = read_poses(project, job)
            u = np.asarray(q["uid"], np.int64)
            if "used" in q:
                u = u[np.asarray(q["used"], bool)]
            keep &= np.isin(np.asarray(P["uid"], np.int64), u)
        if uids is not None:
            keep &= np.isin(np.asarray(P["uid"], np.int64), np.asarray(uids, np.int64))
        idx = np.flatnonzero(keep)
        if not len(idx):
            raise ValueError(f"none of the particles asked for are in {ej.name}")
        n_img = max(1, int(tilt_images))
        ts_set = tp.ts_set
        has_y = "y_tilt" in ts_set.tilts
        tilt_all = np.asarray(ts_set.tilts["y_tilt" if has_y else "tilt_deg"], np.float64)
        geo = {int(t): ts_set.geometry(int(t))[0] for t in np.unique(np.asarray(P["ts"])[idx])}
        rows_of, n_used = [], np.zeros(len(idx), np.int32)
        tilt_used = np.zeros(len(idx))
        for j, i in enumerate(idx):
            fr = tp.frames(int(i))                    # this particle's tilt rows (ptilts), stack order
            g = geo[int(P["ts"][i])][np.asarray(T["row"])[fr].astype(int)]
            a = np.abs(tilt_all[g])
            o = np.lexsort((np.asarray(T["pre_exposure"])[fr], a))
            o = o[a[o] <= a[o[0]] + max_tilt_deg][:n_img]
            rows_of.append(fr[o])
            n_used[j] = len(o)
            tilt_used[j] = a[o[0]]
        self._rows = rows_of
        self.index = idx
        self.N = len(idx)
        self.box = int(tp.crop)
        self.apix = float(tp.apix)
        self.tilt_images = n_img
        self.n_images = n_used                       # images summed per particle (fewer when fewer tilts are close)
        self.tilt_deg = tilt_used                    # |tilt| of each particle's nearest-to-0 image
        # the 2D engine takes one Optics: the series with the most particles; a particle of a series at another
        # voltage gets its defocus as the reference voltage's equivalent (lambda_v / lambda_ref: the defocus term of
        # the phase exact; Cs and amplitude contrast the reference's - at 200 vs 300 kV the Cs term differs by 0.03
        # rad at 10 Å) and its dose weights at its own voltage (was: the first particle's series' optics for all)
        p_ts = np.asarray(P["ts"])[idx].astype(int)
        ts_u, ts_n = np.unique(p_ts, return_counts=True)
        ser = ts_set.series[int(ts_u[np.argmax(ts_n)])]
        self.premultiplied = bool(tp.premultiplied)
        self.optics = Optics(float(ser["kv"]), float(ser["cs_mm"]), float(ser["amp_contrast"]),
                             premultiplied=self.premultiplied)
        kv_of = {int(t): float(ts_set.series[int(t)]["kv"]) for t in ts_u}
        if len(set(kv_of.values())) > 1:
            log(f"[tomo 2d] tilt series at {sorted(set(kv_of.values()))} kV: CTFs at {self.optics.voltage_kv:g} kV with "
                f"each series' defocus scaled to it (lambda ratio), dose weights at each series' voltage")
        pw = 2 if self.premultiplied else 1
        flat = np.concatenate(rows_of)
        who = np.repeat(np.arange(self.N), n_used)
        img_kv = np.array([kv_of[int(t)] for t in p_ts])[who]
        lam = lambda kv: Optics(kv, 0.0, 0.0).wavelength                                        # noqa: E731
        dscale = np.array([lam(v) for v in img_kv]) / self.optics.wavelength
        # an image whose tilt has no measured defocus (TomoMotionCtf's failed fit: not a number; stacks cut without
        # premultiplication keep such tilts) has no CTF to give the 2D engine: read as 0 it was a defocus of 0 A
        no_ctf = np.zeros(len(flat), bool)
        for c in ("defocus_u", "defocus_v", "defocus_angle"):
            if c in T:
                no_ctf |= ~np.isfinite(np.asarray(T[c], np.float64)[flat])
        if no_ctf.any():
            raise ValueError(f"{ej.name}: {int(no_ctf.sum()):,} of the {len(flat):,} tilt images used (of "
                             f"{int(np.unique(who[no_ctf]).size):,} particles) have no CTF values: leave those tilts "
                             f"out (TomoAlign exclude) or give their defocus")
        g = lambda c, d=0.0: np.nan_to_num(np.asarray(T[c], np.float64)[flat], nan=d) if c in T else np.full(len(flat), d)  # noqa: E731
        sc = g("ctf_scale", 1.0) ** pw
        ssum = np.bincount(who, sc, self.N)
        U = np.bincount(who, sc * g("defocus_u") * dscale, self.N) / ssum
        V = np.bincount(who, sc * g("defocus_v") * dscale, self.N) / ssum
        first = np.concatenate([[0], np.cumsum(n_used)[:-1]])
        ang = g("defocus_angle")[first]
        k = np.linspace(0, 0.5 / self.apix, 33)[1:]
        pre = g("pre_exposure")
        w = np.zeros((len(flat), len(k)))
        for v in set(img_kv.tolist()):                                  # (images, k), each at its series' voltage
            m = img_kv == v
            w[m] = dose_weight(torch.as_tensor(k, dtype=torch.float64), torch.as_tensor(pre[m]), v).numpy()
        w = (w * np.exp(-g("ctf_bfactor")[:, None] * k[None] ** 2 / 4)) ** pw
        W = np.zeros((self.N, len(k)))
        np.add.at(W, who, sc[:, None] * w)
        W /= ssum[:, None]
        B = dose_bfactor(k, W)
        self.ctf = np.stack([U, V, ang, np.zeros(self.N), B, ssum], 1).astype(np.float64)
        self.flip = -1.0 if not tp.inverted else 1.0  # white protein for the engine (kind "celeris": taken as stored)
        self.sign = None
        self._parts = pd.DataFrame(dict(celUid=np.asarray(P["uid"], np.int64)[idx],
                                        celMovie=np.asarray(P["ts"], np.int64)[idx],
                                        rlnTomoName=[ts_set.series[int(t)]["name"] for t in np.asarray(P["ts"])[idx]],
                                        rlnTomoParticleName=[f"{ts_set.series[int(t)]['name']}/{int(n)}" for t, n in
                                                             zip(np.asarray(P["ts"])[idx], np.asarray(P["number"])[idx])],
                                        rlnCoordinateX=np.asarray(P["x_a"])[idx], rlnCoordinateY=np.asarray(P["y_a"])[idx],
                                        rlnCoordinateZ=np.asarray(P["z_a"])[idx]))
        self.path = f"{project.root}#{ej.id:03d}#{job.id:03d}#tilt{n_img}"
        self.mask_diameter_a = self._diameter(project)

    def _diameter(self, project) -> float:
        """The 2D mask: 1.25 x the picks' particle diameter where the picking job had one, else 0.8 x the box."""
        try:
            pj = project.job(self.extract_job.params["picks"])
            while pj.type not in PICK_JOB_TYPES and pj.params.get("extract"):
                pj = project.job(project.job(pj.params["extract"]).params["picks"])
            d = float(pj.params.get("diameter_a") or 0) if pj.type in PICK_JOB_TYPES else 0.0
        except (KeyError, ValueError, TypeError):
            d = 0.0
        box_a = self.box * self.apix
        return round(min(1.25 * d, 0.95 * box_a) if d > 0 else 0.8 * box_a, 1)

    # ------------------------------------------------------------------ sources interface
    @property
    def parts(self) -> pd.DataFrame:
        return self._parts

    @property
    def blocks(self) -> dict:
        return {"particles": self.parts}

    @property
    def optics_group(self) -> np.ndarray:
        return np.ones(self.N, np.int64)

    def pick_positions(self):
        return None

    def poses(self):
        return None

    def image_names(self) -> list:
        return list(self._parts["rlnTomoParticleName"])

    def subset(self, idx):
        idx = np.asarray(idx)
        self._rows = [self._rows[int(i)] for i in idx]
        self.index, self.ctf = self.index[idx], self.ctf[idx]
        self.n_images, self.tilt_deg = self.n_images[idx], self.tilt_deg[idx]
        self._parts = self._parts.iloc[idx].reset_index(drop=True)
        self.N = len(idx)

    def _read(self, js: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(js, images (len(js), box, box) float32) of these source rows, all in one stack file."""
        import mrcfile
        from . import scratch
        tp = self.tp
        P, T = tp.particles, tp.tilts
        path = tp.stack_path(int(self.index[js[0]]))
        local = tp._local.get(path)
        if local is None:
            local = tp._local[path] = scratch.local_path(path)
        out = np.zeros((len(js), self.box, self.box), np.float32)
        with mrcfile.mmap(local, permissive=True, mode="r") as m:
            d = m.data if m.data.ndim == 3 else m.data[None]
            for a, j in enumerate(js):
                i = int(self.index[j])
                base = int(P["first"][i]) if tp.layout == "series" else 0
                fr = base + np.asarray(T["frame"])[self._rows[j]].astype(np.int64)
                out[a] = np.asarray(d[np.sort(fr)], np.float32).sum(0)
        if self.flip != 1.0:
            out *= self.flip
        return js, out

    def chunks(self, threads: int = 8, shuffle_seed=None, native16: bool = False):
        """(row indices, float32 images) per stack file (layout series: per tilt series, in blocks of 2,000; relion:
        files of 256 particles at a time), read ahead in a thread pool; shuffle_seed: groups in random order."""
        paths = np.array([self.tp.stack_path(int(i)) for i in self.index], dtype=object)
        codes, _ = pd.factorize(paths)
        order = np.argsort(codes, kind="stable")
        groups = []
        for c in np.unique(codes):
            rows = order[codes[order] == c]
            step = 2000 if self.tp.layout == "series" else 1
            groups += [rows[a:a + step] for a in range(0, len(rows), step)]
        if shuffle_seed is not None:
            np.random.default_rng(shuffle_seed).shuffle(groups)
        if self.tp.layout != "series":          # one file per particle: batches of files per task
            groups = [np.concatenate(groups[a:a + 256]) for a in range(0, len(groups), 256)]

        def task(rows):
            js, ims = [], []
            for c in np.unique(codes[rows]):
                j, im = self._read(rows[codes[rows] == c])
                js.append(j)
                ims.append(im)
            return np.concatenate(js), np.concatenate(ims)
        with ThreadPoolExecutor(threads) as ex:
            for r in ex.map(task, groups):
                yield r

    def read_all(self) -> np.ndarray:
        out = np.empty((self.N, self.box, self.box), np.float32)
        for rows, d in self.chunks():
            out[rows] = d
        return out


def tomo_source(project, job, tilt_images: int = 1, log=print) -> TomoSource:
    """The 2D source of the tomography particles a job holds (a tilt-stack job, or a Select / Class2D of one)."""
    r = tomo_behind(project, job)
    if r is None:
        raise ValueError(f"{project.job(job).name} holds no tomography particles")
    tj, uids = r
    return TomoSource(project, tj, uids=uids, tilt_images=tilt_images, log=log)


def summary_notes(src: TomoSource) -> dict:
    """What a Class2D summary records of tomography particles: images per particle, their tilt."""
    return dict(tomo=dict(extract=src.extract_job.name, tilt_images=int(src.tilt_images),
                          images_mean=round(float(np.mean(src.n_images)), 2),
                          tilt_abs_median_deg=round(float(np.median(src.tilt_deg)), 1),
                          premultiplied=bool(src.premultiplied)))


__all__ = ["TomoSource", "tomo_source", "tomo_behind", "is_tomo", "refusal", "TOMO_PARTICLE_JOBS"]
