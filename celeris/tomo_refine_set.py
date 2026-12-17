# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Subtomogram averaging (celeris.tomo_refine): the particles and their reconstruction. TomoSet (the stacks in
memory or memory-mapped, per-image geometry, CTF, dose and tilt rows, per-particle poses and origins), box sizes,
host-memory checks, the lineage of pose and extraction jobs, duplicate distances (object_spacing,
tomo_duplicate_distance), back-projection into the two half maps and their FSC. Moved from celeris/tomo_refine.py (pure move); celeris.tomo_refine re-exports every name.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from . import abinitio as ab, scratch
from . import gpu
from .engine import TWO_PI, Optics, ctf_2d, freqs, gpu_free
from .jobrules import TOMO_POSE_TABLE_JOBS

if TYPE_CHECKING:
    from mrcfile.mrcobject import MrcObject
    from .tomo_extract import TomoParticles


POSE_JOBS = TOMO_POSE_TABLE_JOBS     # jobs with a poses/ table (and their extraction's images)
MAP_JOBS = POSE_JOBS + ("Refine3D", "InitialModel", "LocalRefine", "HeteroRefine", "Class3D", "Sharpen",
                        "VolumeTools", "MaskCreate")


# ------------------------------------------------------------------------------------------------ the particles
def _matrices(angles: np.ndarray) -> torch.Tensor:
    from .tomo_pick import matrices
    return torch.as_tensor(matrices(np.asarray(angles, np.float64).reshape(-1, 3)), dtype=torch.float32)


class TomoSet:
    """The particles of a TomoExtract job with their current poses, images in memory (float16; on the GPU when they
    take less than a third of its free memory, else in host memory), sorted by half set so each half's particles and
    images are contiguous:

        S = TomoSet.load(project, job)          # job: a TomoExtract job, or a TomoRefine3D / TomoReconstructParticle
                                                # (its poses, its extraction's images)
        S.n, S.m                                 # particles, images
        S.start                                  # images of particle i: S.start[i]:S.start[i + 1] (stack order)
        S.pid, S.At, S.ctfp, S.dose              # per image: particle, tilt matrix, CTF (U, V, angle, 0, 0, scale), dose
        S.Ms, S.Mp, S.off, S.half                # per particle: subtomogram / particle matrices, origin (Å), half 0 / 1
        S.pscale, S.pweight                      # per particle: the poses job's amplitude scale / weight, or None
        S.apix, S.c, S.box_a                     # image pixel (Å), box (px), box (Å)
    """

    @classmethod
    def load(cls, project, job, dev=None, log=print, threads: int = 16, images: bool = True,
             classes=None, dedup_a: float = 0.0, diameter_a: float = 0.0, keep_duplicates: bool = False,
             halves: dict | None = None, segments: bool = False) -> "TomoSet":
        from .tomo_extract import TomoParticles, tp_ctf_mode
        job = project.job(job)
        chosen = None                                          # a Select of 2D classes: its tilt-stack job + uids
        if job.type in ("Select", "Class2D"):
            from .tomo_class2d import tomo_behind
            r = tomo_behind(project, job)
            if r is None:
                raise ValueError(f"{job.name} holds no tomography particles")
            sel_job, (job, chosen) = job, r
            if chosen is not None:
                log(f"[tomo 3d] {sel_job.name}: {len(chosen):,} particles of {job.name}")
        ej = extraction_of(project, job)
        tp = TomoParticles.load(project, ej, hold=images)    # (the stacks it reads stay: drop_old_generations)
        if not tp.premultiplied:
            raise ValueError(f"{ej.name}: the 3D jobs need CTF-premultiplied stacks (premultiply_ctf on)")
        if not tp.n:
            raise ValueError(f"{ej.name} has no particles")
        S = cls.__new__(cls)
        S.project, S.extract_job, S.tp = project, ej, tp
        P = tp.particles
        n = tp.n
        ang = np.c_[P["rot"], P["tilt"], P["psi"]].astype(np.float64)
        off = np.zeros((n, 3), np.float64)
        fit = np.asarray(P["score"], np.float64) if "score" in P else np.zeros(n)
        half = np.where(np.asarray(P["subset"]) == 2, 1, 0).astype(np.int64)
        pscale_ = pweight_ = None                              # per-particle scale / weight of a poses job (refine)
        if job.type in POSE_JOBS:                              # poses (and half sets) of an earlier 3D job, by uid
            q = read_poses(project, job)
            key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(q["ts"], q["uid"]))}
            k = np.array([key.get((int(a), int(b)), -1) for a, b in zip(P["ts"], P["uid"])])
            if (k < 0).any():
                log(f"[tomo 3d] {int((k < 0).sum())} particles of {ej.name} have no pose in {job.name}: left out")
            have = k >= 0
            ang[have] = np.c_[q["rot"], q["tilt"], q["psi"]][k[have]]
            off[have] = np.c_[q["origin_x_a"], q["origin_y_a"], q["origin_z_a"]][k[have]]
            half[have] = np.asarray(q["half"])[k[have]]
            if "fit" in q and np.ptp(np.asarray(q["fit"], np.float64)) > 0:   # (a reconstruction's are all 0)
                fit = np.where(have, np.asarray(q["fit"], np.float64)[np.maximum(k, 0)], -np.inf)
            keep = have & np.asarray(q["used"], bool)[np.maximum(k, 0)] if "used" in q else have
            if "particle_scale" in q:                          # (particle_scale / particle_weight columns: 1 without)
                pscale_ = np.where(have, np.asarray(q["particle_scale"], np.float64)[np.maximum(k, 0)], 1.0)
            if "particle_weight" in q:
                pweight_ = np.where(have, np.asarray(q["particle_weight"], np.float64)[np.maximum(k, 0)], 1.0)
            if classes:                                        # some classes of a TomoClass3D (1-based)
                if "cls" not in q:
                    raise ValueError(f"classes {classes}: {job.name} has no classes")
                keep &= np.isin(np.asarray(q["cls"])[np.maximum(k, 0)] + 1, list(classes))
                log(f"[tomo 3d] classes {', '.join(map(str, classes))} of {job.name}: {int(keep.sum()):,} particles")
        else:
            keep = np.ones(n, bool)
        S.halves_kept = 0
        if halves:                                             # {(series, uid): 0 / 1}: half sets a particle had before
            given = np.array([halves.get((int(a), int(b)), -1) for a, b in zip(P["ts"], P["uid"])], np.int64)
            k_ = given >= 0
            S.halves_kept = int((k_ & (given != half)).sum())
            half[k_] = given[k_]
        if chosen is not None:
            keep &= np.isin(np.asarray(P["uid"], np.int64), np.asarray(chosen, np.int64))
        sel = np.flatnonzero(keep)
        if not len(sel):                                         # (an empty class, or no particle with a pose)
            raise ValueError(f"no particles of {ej.name} left"
                             + (f" in classes {', '.join(map(str, classes))} of {job.name}" if classes else
                                f" with a pose in {job.name}"))
        # duplicates (the strict duplicate rule): of particles whose centres (X - Ms o) lie closer than the duplicate
        # distance in one tilt series only the best fit is kept, before anything is done per half set
        dd = tomo_duplicate_distance(dedup_a, diameter_a, float(tp.crop) * float(tp.apix))
        Ms_ = _matrices(np.c_[P["sub_rot"], P["sub_tilt"], P["sub_psi"]][sel]).double().numpy()
        X = np.c_[P["x_a"], P["y_a"], P["z_a"]][sel].astype(np.float64) - np.einsum("nij,nj->ni", Ms_, off[sel])
        try:
            segments = segments or filament_lineage(project, job)
        except Exception:                                     # noqa: BLE001 - (an unreadable lineage: the plain rule)
            pass
        S.filaments = bool(segments)
        obj_ = np.asarray(P["sphere"], np.int64)[sel] if "sphere" in P else np.full(len(sel), -1, np.int64)
        # particles on objects (filament segments; sphere or surface picks - all of them on one): duplicates only
        # within half their spacing on the object (a lattice's neighbours stay)
        if not (dedup_a and dedup_a > 0) and (obj_ >= 0).any() and (segments or (obj_ >= 0).all()):
            sp = object_spacing(X, np.asarray(P["ts"])[sel], obj_)
            if sp > 0 and 0.5 * sp < dd:
                what = "filament segments" if segments else "particles on one sphere or surface"
                log(f"[tomo 3d] {what} {sp:.0f} Å apart (median to the nearest on the same object): duplicates within "
                    f"{0.5 * sp:.0f} Å (half of it) instead of {dd:.0f} Å")
                dd = 0.5 * sp
        from .jobs import unique_points
        k_ = unique_points(X, np.asarray(P["ts"])[sel], fit[sel], dd, tie=np.asarray(P["uid"], np.int64)[sel])
        nd = int((~k_).sum())
        S.duplicate_distance = float(dd)                       # (unrounded: the cross-half check's, write_outputs)
        S.duplicates = dict(duplicates_removed=0 if keep_duplicates else nd, duplicate_distance_a=round(dd, 1),
                            **({"duplicates_kept": nd} if keep_duplicates else {}))
        if nd and keep_duplicates:
            log(f"[tomo 3d] warning: {nd:,} particles are duplicates (centres < {dd:.0f} Å apart in one tilt series) "
                "and are KEPT (keep_duplicates): pairs in different half sets inflate the FSC")
        elif nd:
            log(f"[tomo 3d] {nd:,} duplicate particles left out (centres < {dd:.0f} Å apart in one tilt series; "
                f"best fit kept): {len(sel) - nd:,} particles")
            sel = sel[k_]
        sel = sel[np.lexsort((sel, half[sel]))]                  # half 0 first, then half 1; extraction order within
        S.index = sel                                            # row of each particle in tp.particles
        S.n = len(sel)
        S.uid, S.ts = np.asarray(P["uid"])[sel], np.asarray(P["ts"])[sel]
        nf = np.asarray(P["n_frames"], np.int64)[sel]
        S.start = np.concatenate([[0], np.cumsum(nf)]).astype(np.int64)
        S.m = int(S.start[-1])
        S.half = torch.as_tensor(half[sel])
        S.Ms = _matrices(np.c_[P["sub_rot"], P["sub_tilt"], P["sub_psi"]][sel])
        S.Mp = _matrices(ang[sel])
        S.off = torch.as_tensor(off[sel], dtype=torch.float32)
        # the poses job's per-particle amplitude scales / reconstruction weights (refine particle_scale /
        # particle_weight; None: it has none): TomoReconstructParticle applies them, a TomoRefine3D with them on starts
        # from them (poses_scales, refine)
        S.pscale = None if pscale_ is None else torch.as_tensor(pscale_[sel], dtype=torch.float32)
        S.pweight = None if pweight_ is None else torch.as_tensor(pweight_[sel], dtype=torch.float32)
        S.scales_of = job.name if pscale_ is not None or pweight_ is not None else None
        S.tilt_prior = torch.as_tensor(np.asarray(P["tilt_prior"], np.float32)[sel])
        S.psi_prior = torch.as_tensor(np.asarray(P["psi_prior"], np.float32)[sel] if "psi_prior" in P
                                      else np.zeros(len(sel), np.float32))
        S.obj = (np.asarray(P["sphere"], np.int64)[sel] if "sphere" in P   # the object (sphere, filament) of each
                 else np.full(len(sel), -1, np.int64))                     # particle: -1 none
        rows = np.concatenate([tp.frames(int(i)) for i in sel])  # tilt rows of every image, particle by particle
        T = tp.tilts
        S.pid = torch.as_tensor(np.repeat(np.arange(S.n), nf))
        geo = {int(t): tp.ts_set.geometry(int(t))[:2] for t in np.unique(S.ts)}
        tsi = np.asarray(T["ts"])[rows]
        r = np.asarray(T["row"])[rows].astype(np.int64)
        At = np.empty((S.m, 3, 3), np.float64)
        S.tilt_row = np.empty(S.m, np.int64)                    # each image's tilt: its row in tp.ts_set.tilts
        for t, (gr, A) in geo.items():
            k = tsi == t
            At[k] = A[r[k]]
            S.tilt_row[k] = gr[r[k]]
        S.At = torch.as_tensor(At, dtype=torch.float32)
        z = np.zeros(S.m, np.float32)
        bf = np.asarray(T["ctf_bfactor"])[rows] if "ctf_bfactor" in T else z     # per-tilt B (TomoCtfRefine dose_bfactor)
        S.has_b = bool(np.any(bf != 0))
        S.ctfp = torch.as_tensor(np.stack([np.asarray(T["defocus_u"])[rows], np.asarray(T["defocus_v"])[rows],
                                           np.asarray(T["defocus_angle"])[rows], z, bf,
                                           np.asarray(T["ctf_scale"])[rows]], 1).astype(np.float32))
        S.dose = torch.as_tensor(np.asarray(T["pre_exposure"], np.float32)[rows])
        S.img_uid = np.asarray(T["uid"])[rows]
        S.img_tilt_uid = np.asarray(T["tilt_uid"])[rows]
        # per-image shifts the extraction cut the images at (an earlier refinement's local shifts / TomoPolish motion:
        # the stacks are centred there, so not a model shift; the per-tilt fits cut afresh at them, TomoExtract carries
        # them into a re-extraction)
        S.eshift = torch.as_tensor(np.c_[np.asarray(T["ishift_dx_a"])[rows], np.asarray(T["ishift_dy_a"])[rows]],
                                   dtype=torch.float32) if "ishift_dx_a" in T else torch.zeros((S.m, 2))
        S.ishift = torch.zeros((S.m, 2))                    # per-image model shifts (Å; local motion, refine)
        if job.type in POSE_JOBS and os.path.isdir(os.path.join(job.path, "ishifts")):
            z = project.table(job, "ishifts").read()
            key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(z["uid"], z["tilt_uid"]))}
            k = np.array([key.get((int(a), int(b)), -1) for a, b in zip(S.img_uid, S.img_tilt_uid)])
            ok = k >= 0
            S.ishift[torch.as_tensor(ok)] = torch.as_tensor(np.c_[z["dx_a"], z["dy_a"]][k[ok]], dtype=torch.float32)
        # optics per tilt series (voltage, Cs, amplitude contrast: series of one set may differ - two sessions, 200 and
        # 300 kV), one Optics per distinct set, in series order (never the first particle's: the particles are sorted
        # by half set, so that one changed with the half order: a 200 kV series weighted with 300 kV
        # CTFs and dose weights was 91-97 % off in relative L2)
        groups, S.series_optics = {}, {}
        for t in np.unique(S.ts):
            ser = tp.ts_set.series[int(t)]
            key = (float(ser["kv"]), float(ser["cs_mm"]), float(ser["amp_contrast"]))
            S.series_optics[int(t)] = groups.setdefault(key, Optics(*key))
        S.optics_list = list(groups.values())
        og = {key: i for i, key in enumerate(groups)}
        part_og = np.array([og[(o.voltage_kv, o.cs_mm, o.q0)] for o in (S.series_optics[int(t)] for t in S.ts)], np.int64)
        S.img_optics = torch.as_tensor(part_og[S.pid.numpy()])       # each image's index into S.optics_list
        S.optics = S.optics_list[0] if len(S.optics_list) == 1 else None   # (several: S.optics_of(ts) / weights())
        # the extraction's CTF mode (fitted / flip / none, tomo_extract.ctf_optics): the w its stacks were premultiplied
        # by, which weights() rebuilds; series_optics / optics stay the microscope's (the CTF of the raw tilt images)
        S.ctf_mode = tp_ctf_mode(tp)
        if S.ctf_mode != "fitted":
            log(f"[tomo 3d] {ej.name}: stacks weighted with ctf {S.ctf_mode} - the map is not CTF-corrected")
        S.apix, S.c = float(tp.apix), int(tp.crop)
        S.inverted = bool(getattr(tp, "inverted", True))          # white matter in the stacks (TomoExtract invert)
        S.box_a = S.c * S.apix
        # images: read in threads into one float16 array (stack order), then onto the GPU if they fit
        dev = dev or gpu.default()
        t0 = time.time()
        if not images:                                           # poses only (the per-tilt fits cut their own)
            S.img = None
            log(f"[tomo 3d] {S.n:,} particles, {S.m:,} tilt images of {ej.name} (poses only)")
            return S
        nbytes = S.m * S.c * S.c * 2
        on_gpu = gpu.is_gpu(dev) and nbytes < gpu_free(dev) / 3
        host = _host_room()                      # (less what other Celeris processes reserved: hostmem.py)
        if not on_gpu and nbytes > 0.25 * host:
            # more than a quarter of the free host memory: read from the stacks (memory-mapped) batch by batch - the
            # page cache keeps what fits, nothing is pinned (a 36 GB load beside other jobs starved the machine)
            S.img = _MappedImages(tp, sel, nf, max_open=MAX_OPEN_STACKS)
            where = "memory-mapped stacks"
        else:
            buf = np.empty((S.m, S.c, S.c), np.float16)

            _read_stacks(tp, sel, S.start, buf, threads)
            if on_gpu:
                S.img = torch.as_tensor(buf).to(dev)
            else:
                S.img = torch.as_tensor(buf)
                try:
                    S.img = S.img.pin_memory() if gpu.is_gpu(dev) and nbytes < 0.15 * host else S.img
                except RuntimeError:                               # pinned memory refused: pageable is slower only
                    pass
                from .engine import pinned_bytes
                _reserve_host(S, pinned_bytes(nbytes) if S.img.is_pinned() else nbytes,
                              f"tomo stacks of {ej.name}")         # (the host ledger: other jobs size around it)
            del buf
            tp.release_stacks()                                    # (read: older generations may go now)
            where = "GPU" if on_gpu else "host"
        log(f"[tomo 3d] {S.n:,} particles, {S.m:,} tilt images ({S.m / max(S.n, 1):.1f} per particle) of {ej.name}, "
            f"box {S.c} at {S.apix:.3f} Å ({nbytes / 1e9:.1f} GB, {where}; "
            f"read in {time.time() - t0:.1f} s"
            f"{'' if where.startswith('memory') else f', {nbytes / 1e6 / max(time.time() - t0, 1e-6):.0f} MB/s'}); half sets {int((S.half == 0).sum()):,} / {int((S.half == 1).sum()):,}")
        return S

    # ---- per image
    def spectra(self, i0: int, i1: int, dev, b: int) -> torch.Tensor:
        """Half spectra (n, b, b//2+1) of images i0..i1 (rfft2, norm forward; Fourier-cropped to b)."""
        from .preprocess import crop_half
        x = torch.fft.rfft2(self.img[i0:i1].to(dev, non_blocking=True).float(), norm="forward")
        return crop_half(x, b, b) if b < self.c else x

    def optics_of(self, ts: int) -> Optics:
        """The optics (voltage, Cs, amplitude contrast) of tilt series ts."""
        return self.series_optics[int(ts)]

    def weights(self, i0: int, i1: int, dev, b: int) -> torch.Tensor:
        """w = CTF x dose weight x scale (n, b, b//2+1) of images i0..i1: each image is w^2 x its projection. Each
        image with its own tilt series' optics (CTF and the dose weight's voltage). The CTF as the extraction's ctf
        mode put it in (tomo_extract.ctf_optics: fitted, flip = sign(CTF) x scale, none = 1)."""
        from .tomo_extract import ctf_optics, dose_weight
        fy, fx = freqs(b, dev)
        k = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / self.box_a
        has_b = getattr(self, "has_b", False)
        mode = getattr(self, "ctf_mode", "fitted")
        ol = [ctf_optics(o, mode) for o in (getattr(self, "optics_list", None) or [self.optics])]
        if len(ol) == 1:
            c = ctf_2d(self.ctfp[i0:i1].to(dev), ol[0], fy, fx, self.box_a, bfactor=has_b)
            return c * dose_weight(k, self.dose[i0:i1].to(dev), ol[0].voltage_kv)
        og = self.img_optics[i0:i1]
        out = torch.empty((i1 - i0, b, b // 2 + 1), device=dev)
        for g, o in enumerate(ol):
            j = torch.nonzero(og == g).squeeze(1)                    # (host tensor: no GPU sync)
            if len(j):
                c = ctf_2d(self.ctfp[i0:i1][j].to(dev), o, fy, fx, self.box_a, bfactor=has_b)
                out[j.to(dev)] = c * dose_weight(k, self.dose[i0:i1][j].to(dev), o.voltage_kv)
        return out

    def composite(self, i0: int, i1: int, dev, Mp: torch.Tensor | None = None) -> torch.Tensor:
        """C = A_t Ms Mp (n, 3, 3) of images i0..i1."""
        p = self.pid[i0:i1]
        Mp = self.Mp if Mp is None else Mp
        return self.At[i0:i1].to(dev) @ (self.Ms[p] @ Mp[p]).to(dev)

    def shifts(self, i0: int, i1: int, dev, off: torch.Tensor | None = None) -> torch.Tensor:
        """Model shifts t = -[A_t Ms o]_xy + the image's own shift (local motion) (n, 2) Å of images i0..i1."""
        p = self.pid[i0:i1]
        o = (self.off if off is None else off)[p]
        return (-(self.At[i0:i1] @ (self.Ms[p] @ o[:, :, None]))[:, :2, 0] + self.ishift[i0:i1]).to(dev)

    def half_range(self, h: int) -> tuple[int, int]:
        k = torch.nonzero(self.half == h).squeeze(1)
        return (int(k[0]), int(k[-1]) + 1) if len(k) else (0, 0)

    def box_for(self, res_a: float) -> int:
        """Working box: Nyquist at res_a (0: the images' box), even, at most the images' box."""
        if res_a <= 0:
            return self.c
        return min(self.c, int(math.ceil(2 * self.box_a / res_a / 2)) * 2)

    def auto_box(self, res_a: float) -> int:
        """Working box of an automatic refinement (TomoRefine3D max_res_a 0) at alignment resolution res_a: auto_box()."""
        return auto_box(self.box_a, self.c, res_a)

    # the per-particle and per-image arrays subset() takes rows of (any other array of length n or m is refused there,
    # so a new attribute cannot be carried over unsubset)
    PER_PARTICLE = ("index", "uid", "ts", "half", "Ms", "Mp", "off", "pscale", "pweight", "tilt_prior", "psi_prior",
                    "obj", "hold_anchor")
    PER_IMAGE = ("At", "ctfp", "dose", "img_uid", "img_tilt_uid", "eshift", "ishift", "img_optics", "tilt_row")

    def subset(self, idx) -> "TomoSet":
        """A new set of the particles idx (sorted: the half sets stay contiguous) with their own copies of the poses and
        images (float16, on the device the images are on; memory-mapped stacks are read into host memory); the
        extraction, tilt series and optics are shared. For short runs on a part of the particles (tomo_denovo)."""
        import copy
        idx = np.unique(np.asarray(idx, np.int64))
        nf = (self.start[1:] - self.start[:-1])[idx]
        ii = (np.concatenate([np.arange(self.start[i], self.start[i + 1]) for i in idx]) if len(idx)
              else np.zeros(0, np.int64))
        T = copy.copy(self)
        for k, v in vars(self).items():
            if k in ("start", "pid", "img"):
                continue
            rows = idx if k in self.PER_PARTICLE else ii if k in self.PER_IMAGE else None
            if rows is None:
                if isinstance(v, (np.ndarray, torch.Tensor)) and v.ndim and self.n and len(v) in (self.n, self.m):
                    raise ValueError(f"TomoSet.subset: {k} has one row per {'particle' if len(v) == self.n else 'image'}"
                                     " but is not in PER_PARTICLE / PER_IMAGE")
                continue
            if v is None:
                continue
            setattr(T, k, v[torch.as_tensor(rows, device=v.device)] if isinstance(v, torch.Tensor) else v[rows])
        T.n, T.m = len(idx), len(ii)
        T.start = np.concatenate([[0], np.cumsum(nf)]).astype(np.int64)
        T.pid = torch.as_tensor(np.repeat(np.arange(T.n), nf))
        if self.img is not None:
            nbytes = len(ii) * self.c * self.c * 2
            if (isinstance(self.img, torch.Tensor) and gpu.is_gpu(self.img.device)
                    and nbytes < gpu_free(self.img.device) / 3):
                T.img = self.img[torch.as_tensor(ii, device=self.img.device)].contiguous()
            else:                                   # (host images, memory-mapped stacks, or no room beside them on
                if nbytes > 0.5 * _host_room():     # the GPU: the rows in host memory, reserved in the host ledger)
                    raise MemoryError(f"TomoSet.subset: {nbytes / 1e9:.1f} GB of images for {len(idx):,} particles "
                                      "do not fit in the free host memory")
                if isinstance(self.img, torch.Tensor):            # (in batches: never the whole subset on the GPU)
                    T.img = torch.empty((len(ii), self.c, self.c), dtype=self.img.dtype)
                    step = 256                      # (256 images: 32 MB at a 256-pixel box)
                    for a in range(0, len(ii), step):
                        T.img[a:a + step] = self.img[torch.as_tensor(ii[a:a + step], device=self.img.device)].cpu()
                else:
                    T.img = self.img[ii]
                _reserve_host(T, nbytes, "tomo stacks (subset)")
        return T


AUTO_BOX_MARGIN = 1.5    # an automatic working box (TomoRefine3D max_res_a 0): its Nyquist (b / 2 - 1 shells) at least
# this x the iteration's insertion band (1.3 x the resolution + 6 shells), so ~2 x the resolution's frequency + 9
# shells: the band never reaches the box (each iteration's search and reconstruction are the full box's). A box of
# 481 Å at 13.4 Å: 162 px (2.97 Å/px) instead of the stacks' 224 (2.149 Å/px).
# The last reconstruction (the reported FSC, the written maps, the mask checks) is always made on the stacks' box: at
# the same poses the corrected masked FSC on a smaller box differed from the stacks' box's (crop 224 at 3 Å: up to 0.3
# at one shell, 0.08 at mid shells; on a test phantom the density outside a given mask read 12 vs 27 %). The cause: the half maps of the stacks' box hold
# noise to its Nyquist, which the box's real-space edge spreads into every shell, so the unmasked FSC is lower there
# (shell 10: 0.004 vs 0.019) and the correction's randomisation shells (k_r, and the leakage shell where it falls
# below 0.143) and the randomised maps' FSC change with the box, while the masked FSC itself agreed within 0.03.


def _fft_size(n: int) -> int:
    """The smallest even size >= n with no prime factor above 7 (the padded volumes' FFTs)."""
    n = int(n) + int(n) % 2
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 2


def auto_box(box_a: float, c: int, res_a: float, margin: float = AUTO_BOX_MARGIN) -> int:
    """The working box (px, even, at most the stacks' box c) whose Nyquist lies `margin` x past the insertion band of
    alignment resolution res_a (refine: 1.3 x box_a / res_a + 6 shells): b / 2 - 1 >= margin x band."""
    if not res_a or res_a <= 0 or not math.isfinite(res_a):
        return int(c)
    band = 1.3 * box_a / res_a + 6
    return int(min(c, _fft_size(2 * math.ceil(margin * band + 1))))


def _rebox(v: torch.Tensor, b: int) -> torch.Tensor:
    """A cubic map on another box over the same field of view (exact Fourier crop / pad, voxel values kept, centre voxel
    n // 2 -> b // 2). Not for masks: a soft mask's edge rings when cropped or padded in Fourier space (_regrid_mask)."""
    if v.shape[-1] == b:
        return v
    from .voltools import fourier_resize
    return fourier_resize(v.float(), int(b)).to(v.device)


def _regrid_mask(m: torch.Tensor, b: int) -> torch.Tensor:
    """A mask on another box over the same field of view, resampled in real space (masking.regrid, trilinear, centre
    voxel n // 2 -> b // 2), within 0 .. 1: a Fourier crop / pad rang (a 3-pixel soft sphere 64 -> 48 px: 0.05 left
    4 px outside its edge, 0.93 4 px inside)."""
    if m.shape[-1] == b:
        return m
    from .masking import regrid
    return regrid(m.float(), int(b), centre=True).clamp(0, 1)


def _n_shells(b: int, dev) -> int:
    """The number of shells (0 .. the corner) of a b x b image's half spectrum: sigma2's length on box b."""
    fy, fx = freqs(b, dev)
    return int(torch.round(torch.sqrt(fy.abs().max() ** 2 + fx.abs().max() ** 2))) + 1


MAX_OPEN_STACKS = 128        # stacks memory-mapped at once by _MappedImages (relion layout: one file per particle)


def _drop_stacks(project, stacks_job, log=print, own: int | None = None) -> None:
    """Old stack generations of the extraction behind stacks_job removed when no round reads them any more
    (tomo_extract.drop_old_generations); never fails a job."""
    try:
        from .tomo_extract import drop_old_generations
        drop_old_generations(project, extraction_of(project, project.job(stacks_job.id)), log=log, own=own)
    except Exception as e:                       # noqa: BLE001
        log(f"[stacks] earlier cuts not removed: {e!r}")


def _host_room() -> float:
    """Host memory this process may plan for (engine._host_available: MemAvailable / the cgroup's limit, less what
    other Celeris processes reserved in the host ledger and have not taken yet)."""
    free = _mem_available()
    try:
        from .engine import _host_available
        return float(min(free, _host_available()))
    except Exception:                            # noqa: BLE001
        return free


def _reserve_host(S, nbytes: float, what: str) -> None:
    """The loaded images' reservation in the host ledger (hostmem.py), given back with the set."""
    try:
        from . import hostmem
        tok = hostmem.reserve(nbytes, what)
    except Exception:                            # noqa: BLE001 - the ledger must never stop a job
        return
    if tok is not None:
        import weakref
        weakref.finalize(S, hostmem.release, tok)


def _mem_available() -> float:
    """Free host memory (bytes; MemAvailable), or 64 GB where unavailable."""
    try:
        from . import gpu
        avail, _ = gpu._ram()
        if avail > 0 or gpu.cgroup_memory() is not None:   # (0 under a cgroup limit at its end is 0, not the
            return float(max(0, avail))                    # machine's MemAvailable)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) * 1024
    except OSError:
        pass
    return 64e9


def _copy_frames(stack: MrcObject, first: int, dst: np.ndarray) -> None:
    """Copy one consecutive frame range, including a possible one-frame MRC image."""
    data = stack.data if stack.data.ndim == 3 else stack.data[None]
    stop = first + len(dst)
    if first < 0 or stop > len(data) or data.shape[1:] != dst.shape[1:]:
        raise ValueError("tilt stack does not contain the requested frames at the expected crop size")
    # For native mode 12 the file bytes are already the working representation.
    # A positional read avoids faulting a second stack into the process's mapped pages.
    stream = getattr(stack, "_iostream", None)
    if (hasattr(os, "preadv") and stream is not None and data.dtype == dst.dtype
            and data.flags.c_contiguous and hasattr(data, "offset")):
        try:
            offset = data.offset + int(first) * data.strides[0]
            if os.preadv(stream.fileno(), [dst], offset) == dst.nbytes:
                return
        except OSError:
            pass
    dst[:] = data[first:stop]  # format conversion, unsupported positional I/O or a short read


def _read_stacks(tp: TomoParticles, sel: np.ndarray, start: np.ndarray, buf: np.ndarray, threads: int) -> None:
    """Read in file order into disjoint slices in half-set order."""
    import mrcfile

    def read_particle(j: int) -> None:
        buf[start[j]:start[j + 1]] = tp.images(int(sel[j]), dtype=buf.dtype)

    def read_series(path: str | Path, entries: list) -> None:
        with mrcfile.mmap(path, mode="r", permissive=True) as stack:
            for first, j in entries:
                _copy_frames(stack, first, buf[start[j]:start[j + 1]])

    workers = max(1, threads)
    with ThreadPoolExecutor(workers) as pool:
        if tp.layout != "series":
            list(pool.map(read_particle, range(len(sel))))
            return
        groups = {}
        for j, i in enumerate(sel):
            groups.setdefault(tp.stack_path(int(i)), []).append((int(tp.particles["first"][i]), j))
        jobs = []
        for path, entries in groups.items():
            local = scratch.local_path(path)
            entries.sort()
            # Bound the lifetime of mapped pages when the file requires conversion.
            per_particle = max(1, int(buf.nbytes / len(sel)))
            batch = min(math.ceil(len(entries) / workers), max(1, (32 << 20) // per_particle))
            for a in range(0, len(entries), batch):
                jobs.append(pool.submit(read_series, local, entries[a:a + batch]))
        for job in jobs:
            job.result()


class _MappedImages:
    """The images of a TomoExtract job read from its stacks on demand: img[a:b] -> float16 tensor (b - a, crop, crop)
    in TomoSet's image order. Either layout: "series" (one stack per tilt series) or "relion" (one <n>_stack2d.mrcs
    per particle: tens of thousands of files) - at most max_open stacks are memory-mapped at a time (least recently
    used closed first), so the open files stay under the descriptor limit."""

    def __init__(self, tp, sel: np.ndarray, nf: np.ndarray, max_open: int = 128):
        import threading
        from collections import OrderedDict
        P = tp.particles
        self.paths, index, fidx, slot = [], {}, [], []
        series = tp.layout == "series"
        for j, i in enumerate(sel):
            path = tp.stack_path(int(i))
            if path not in index:
                index[path] = len(self.paths)
                self.paths.append(path)
            first = int(P["first"][i]) if series else 0
            fidx.append(np.full(int(nf[j]), index[path]))
            slot.append(np.arange(first, first + int(nf[j])))
        self.fidx = np.concatenate(fidx) if fidx else np.zeros(0, np.int64)
        self.slot = np.concatenate(slot) if slot else np.zeros(0, np.int64)
        self.shape = (len(self.slot), int(tp.crop), int(tp.crop))
        self.max_open = max(1, int(max_open))
        self._open = OrderedDict()                       # file index -> mrcfile mmap, least recently used first
        self._lock = threading.Lock()                    # batches may be read from one thread per GPU
        self.opened = 0                                  # stacks memory-mapped so far (tests)
        self.is_cuda = False

    def _map(self, q: int):
        import mrcfile
        m = self._open.get(q)
        if m is not None:
            self._open.move_to_end(q)
            return m
        while len(self._open) >= self.max_open:
            self._open.popitem(last=False)[1].close()
        m = self._open[q] = mrcfile.mmap(scratch.local_path(self.paths[q]), mode="r", permissive=True)
        self.opened += 1
        return m

    def __getitem__(self, sl):
        f, k = self.fidx[sl], self.slot[sl]
        out = np.empty((len(k),) + self.shape[1:], np.float16)
        # Keep requested order, including repeated or nonmonotone frame indices.
        cuts = np.flatnonzero((f[1:] != f[:-1]) | (k[1:] != k[:-1] + 1)) + 1
        with self._lock:
            for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(k)]):
                if b > a:
                    _copy_frames(self._map(int(f[a])), k[a], out[a:b])
        return torch.as_tensor(out)

    def __len__(self):
        return len(self.slot)

    def close(self):
        with self._lock:
            while self._open:
                self._open.popitem()[1].close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _lineage(project, job):
    """A tilt-stack job and the jobs its particles came from, nearest first: a pose job -> its stacks, a TomoExtract ->
    its picks (a Select / Class2D of tilt-stack particles: the job behind it)."""
    out, seen = [], set()
    j = project.job(job)
    while j is not None and j.id not in seen:
        seen.add(j.id)
        out.append(j)
        if j.type in ("Select", "Class2D"):
            from .tomo_class2d import tomo_behind
            r = tomo_behind(project, j)
            nxt = r[0] if r is not None else None
        else:
            nxt = j.params.get("stacks") or j.params.get("picks") if j.type != "TomoPick" else None
        try:
            j = project.job(nxt) if nxt is not None and not (isinstance(nxt, (str, int)) and nxt in ("", 0)) else None
        except Exception:                                   # noqa: BLE001 - a missing job ends the walk
            j = None
    return out


def refined_pose_job(project, job):
    """The refinement whose poses a tilt-stack job's particles carry (TomoRefine3D / TomoClass3D in its lineage,
    through re-extractions at its refined positions), or None: poses of picks."""
    return next((j for j in _lineage(project, job) if j.type in ("TomoRefine3D", "TomoClass3D")), None)


def filament_lineage(project, job) -> bool:
    """Whether a tilt-stack job's particles are filament segments: a helical refinement / reconstruction or a filament
    pick (TomoPick mode filament, or a RELION import with tube ids: summary "filaments"; TomoHandPick filaments) behind
    them. Every 3D job
    loading such particles counts duplicates within half the segment spacing (TomoSet.load)."""
    for j in _lineage(project, job):
        if j.type in POSE_JOBS and float(j.params.get("helical_rise_a") or 0) > 0:
            return True
        if j.type == "TomoPick":
            return j.params.get("mode") == "filament" or bool((project.summary_of(j) or {}).get("filaments"))
        if j.type == "TomoHandPick":                   # filaments drawn by hand (summary models: kind -> count)
            return int(((project.summary_of(j) or {}).get("models") or {}).get("filament", 0) or 0) > 0
    return False


def extraction_of(project, job):
    """The TomoExtract job whose images a TomoExtract / TomoRefine3D / TomoReconstructParticle job uses (a Select of
    2D classes of such particles: the job behind it, tomo_class2d.tomo_behind)."""
    job = project.job(job)
    if job.type in ("Select", "Class2D"):
        from .tomo_class2d import tomo_behind
        r = tomo_behind(project, job)
        if r is None:
            raise ValueError(f"{job.name} holds no tomography particles (a Select of a Class2D on tilt-stack particles)")
        job = r[0]
    while job.type in POSE_JOBS:
        job = project.job(job.params["extract"])
    if job.type != "TomoExtract":
        raise ValueError(f"{job.name}: not a TomoExtract, TomoRefine3D or TomoReconstructParticle job")
    return job


def template_picks(project, job):
    """The TomoPick job (mode template) whose poses a TomoReconstructParticle's particles carry unrefined, else None."""
    try:
        pj = project.job(extraction_of(project, job).params["picks"])
    except Exception:
        return None
    return pj if pj.type == "TomoPick" and pj.params.get("mode", "template") == "template" else None


def read_poses(project, job) -> dict:
    z = project.table(project.job(job), "poses").read()
    z["ts"] = np.asarray(z.pop("movie"), np.int32)
    return z


# ------------------------------------------------------------------------------------------------ reconstruction
def _image_batch(S: TomoSet, b: int, n_mats: int = 1, frac: float = 0.25) -> int:
    """Images per batch: their spectra, weights and products (~12 complex b x b/2 arrays each, x n_mats for the
    search's projections) in frac of the free GPU memory."""
    dev = gpu.default()
    per = b * (b // 2 + 1) * 8 * (12 + 3 * n_mats)
    if b < S.c:                                  # spectra() loads the full box before the crop
        per += S.c * S.c * 6 + S.c * (S.c // 2 + 1) * 8
    free = gpu_free(dev) if gpu.is_gpu(dev) else 4e9
    return int(max(16, min(16384, frac * free / per)))


def backproject(S: TomoSet, vols, b: int, kmax: float, dev, sym_ops=None, Mp=None, off=None, use=None, scale=None,
                weight=None, support=None):
    """Insert every image of the particles into its half's Volume (vols[0], vols[1]): num += x shifted back by its
    model shift at C = A_t Ms Mp, den += w^2. use: (n,) bool, the particles to insert (None: all). sym_ops: inserted
    at every operator too (pad 1); at pad 2 the caller symmetrises the accumulators instead. scale (n,): each
    particle's amplitude a (its model a w^2 P: particle_scales), weight (n,): its reconstruction weight o
    (particle_weights) - num += o a x, den += o a^2 w^2, the weighted least-squares map of that model (None: 1).
    support (refine marginalize): dict(D (n, K, 3, 3), dO (n, S, 3) Å, w (n, K, S)) - each particle's images
    inserted at K rotations D_k Mp, each with its S origins o + dO_s weighted by w_ks (sum 1 per particle): for
    rotation k one insertion of x times the w-weighted sum of the S shifts' phase ramps, den w^2 sum_s w_ks (the
    M-step of the pose posterior on the support; the den does not depend on the shift)."""
    fy, fx = freqs(b, dev)
    ph = TWO_PI / S.box_a
    step = _image_batch(S, b)
    wimg = None if use is None else torch.as_tensor(use, dtype=torch.bool)[S.pid]
    fa = fd = None
    if scale is not None or weight is not None:
        a_ = torch.ones(S.n) if scale is None else torch.as_tensor(scale, dtype=torch.float32).cpu()
        o_ = torch.ones(S.n) if weight is None else torch.as_tensor(weight, dtype=torch.float32).cpu()
        fa, fd = a_ * o_, a_ * a_ * o_
    if support is not None:
        step = max(1, step // 2)                 # (the summed phase ramps: one more image-sized array per image)
    for h in (0, 1):
        vols[h]._acc()
        p0, p1 = S.half_range(h)
        i0, i1 = int(S.start[p0]), int(S.start[p1])
        for a in range(i0, i1, step):
            e = min(i1, a + step)
            sel = None if wimg is None else torch.nonzero(wimg[a:e]).squeeze(1).to(dev)
            if sel is not None and not len(sel):
                continue
            x = S.spectra(a, e, dev, b)
            w = S.weights(a, e, dev, b)
            t = S.shifts(a, e, dev, off)
            x = x * torch.exp(1j * ph * (fx[None, None, :] * t[:, 0, None, None] + fy[None, :, None] * t[:, 1, None, None]))
            if support is not None:
                _insert_support(S, vols[h], x, w, a, e, dev, b, kmax, ph, fx, fy, sym_ops, Mp, support, sel, fa, fd)
                del x, w
                continue
            C = S.composite(a, e, dev, Mp)
            # (a noise-group Volume, nch 4: each point's squared value weight - the premultiplied stack's noise is
            # w n, so (scale x w)^2)
            v4 = getattr(vols[h], "nch", 3) > 3
            if fa is not None:                   # (scales / weights: an image's weights its particle's)
                pi_ = S.pid[a:e]
                fa_ = fa[pi_].to(dev)[:, None, None]
                x = x * fa_
                v2 = (w * fa_) ** 2 if v4 else None
                w = w * w * fd[pi_].to(dev)[:, None, None]
                if sel is not None:
                    x, w, C = x[sel], w[sel], C[sel]
                    v2 = None if v2 is None else v2[sel]
                vols[h].insert(x, w, C, kmax=kmax, ops=sym_ops, v2=v2)
                del x, w, C, v2
                continue
            if sel is not None:
                x, w, C = x[sel], w[sel], C[sel]
            vols[h].insert(x, w * w, C, kmax=kmax, ops=sym_ops, v2=w * w if v4 else None)
            del x, w, C


def _insert_support(S: TomoSet, vol, x, w, a: int, e: int, dev, b: int, kmax: float, ph: float, fx, fy, sym_ops,
                    Mp, support: dict, sel, fa, fd) -> None:
    """backproject's insertion of images a..e at their particles' pose support (backproject's docstring); x already
    shifted back by the images' model shifts at the particles' origins."""
    pi_ = S.pid[a:e]
    Mp_ = (S.Mp if Mp is None else Mp)[pi_]
    B = S.At[a:e] @ S.Ms[pi_]                                              # (m, 3, 3) subtomogram frame -> image
    d = -(B[:, None] @ support["dO"][pi_][..., None])[..., :2, 0].to(dev)   # (m, S, 2): the offsets' image shifts (Å)
    ey = torch.exp(1j * ph * fy[None, None, :] * d[:, :, 1, None])          # (m, S, b)
    ex = torch.exp(1j * ph * fx[None, None, :] * d[:, :, 0, None])          # (m, S, b // 2 + 1)
    del d
    w2 = w * w
    v4 = getattr(vol, "nch", 3) > 3          # (a noise-group Volume: each point's squared value weight)
    n2 = w * w
    if fa is not None:
        x = x * fa[pi_].to(dev)[:, None, None]
        n2 = n2 * (fa[pi_].to(dev) ** 2)[:, None, None]
        w2 = w2 * fd[pi_].to(dev)[:, None, None]
    Bd = B.to(dev)
    D = support["D"][pi_]
    sw = support["w"][pi_]
    for k in range(D.shape[1]):
        wk = sw[:, k].to(dev)                                               # (m, S)
        Wk = wk.sum(1)
        if float(Wk.max()) < 1e-6:
            continue
        G = (ey * wk[:, :, None].to(ey.dtype)).transpose(1, 2) @ ex         # (m, b, b // 2 + 1): sum_s w e^(i ph k d_s)
        C = Bd @ (D[:, k] @ Mp_).to(dev)
        xk, dk = x * G, w2 * Wk[:, None, None]
        vk = n2 * G.abs() ** 2 if v4 else None
        del G
        if sel is not None:
            xk, dk, C = xk[sel], dk[sel], C[sel]
            vk = None if vk is None else vk[sel]
        vol.insert(xk, dk, C, kmax=kmax, ops=sym_ops, v2=vk)
        del xk, dk, C, vk


def reconstruct_halves(S: TomoSet, b: int, sym: str = "C1", res_a: float = 0.0, pad: int = 2, Mp=None, off=None,
                       use=None, dev=None, grid_correct: bool = True, scale=None, weight=None):
    """Two half Volumes (solved) of the particles at their poses: (h1, h2), inserted to res_a (0: Nyquist). scale /
    weight (n,): per-particle amplitude scales / weights (backproject; poses_scales gives a poses job's)."""
    dev = dev or gpu.default()
    ops = ab.symmetry_ops(sym).to(dev)
    vols = [ab.Volume(b, dev, pad=pad, grid_correct=grid_correct, spectrum=False) for _ in (0, 1)]
    kmax = b / 2 - 1 if res_a <= 0 else min(b / 2 - 1, S.box_a / res_a + 2)
    after = len(ops) > 1 and pad >= 2
    backproject(S, vols, b, kmax, dev, sym_ops=None if after or len(ops) < 2 else ops, Mp=Mp, off=off, use=use,
                **({k_: v_ for k_, v_ in (("scale", scale), ("weight", weight)) if v_ is not None}))
    for v in vols:
        if after:
            v.symmetrize(ops)
        ab._regularise_solve(v, 0.02)
        v.free_acc()
    return vols


def poses_scales(S: TomoSet, log=print) -> dict:
    """The poses job's per-particle scales / weights (TomoSet.load: its particle_scale / particle_weight columns) as
    reconstruct_halves / backproject arguments, so a reconstruction at a scaled refinement's poses is that refinement's
    map; {} when it has none. Logged."""
    kw = {k_: v_ for k_, v_ in (("scale", getattr(S, "pscale", None)), ("weight", getattr(S, "pweight", None)))
          if v_ is not None}
    if kw:
        log(f"[tomo 3d] the per-particle {' and '.join('scales' if k_ == 'scale' else 'weights' for k_ in kw)} of "
            f"{S.scales_of} applied to the reconstruction (its particle_scale / particle_weight columns)")
    return kw


def scales_ignored(S: TomoSet, what: str, log=print) -> bool:
    """Log that a job using these poses does not apply the poses job's per-particle scales / weights (TomoClass3D,
    ModeMaps on tilt stacks: their models have no per-particle amplitude). True when there were any."""
    if getattr(S, "pscale", None) is None and getattr(S, "pweight", None) is None:
        return False
    log(f"[tomo 3d] {S.scales_of} has per-particle scales / weights (particle_scale / particle_weight): {what} does not "
        "apply them - every particle counts 1")
    return True


def sphere_for(S: TomoSet, b: int, diameter_a: float, dev, edge_apix: float | None = None) -> torch.Tensor:
    """The particle's soft sphere on box b, a 3-pixel cosine edge; edge_apix: pixels of that size (Å; an automatic
    working box: the stacks' pixel, so the mask in Å does not depend on the working box)."""
    apix = S.box_a / b
    e = 3.0 * (edge_apix or apix) / apix
    r = min(diameter_a / 2 / apix, b / 2 - e)
    return ab.sphere_mask(b, r, e, dev)


def fsc_sphere(b: int, diameter_a: float, apix: float, dev, edge_apix: float | None = None) -> torch.Tensor:
    """abinitio.fsc_sphere (1.2 x the particle radius, a 3-pixel edge) with the edge in pixels of edge_apix (Å; None:
    apix, = abinitio.fsc_sphere): the same mask in Å on any working box."""
    e = 3.0 * (edge_apix or apix) / apix
    r = min(ab.FSC_SPHERE_SCALE * diameter_a / 2 / apix, b / 2 - 1 - e)
    return ab.sphere_mask(b, r, e, dev)


def half_fsc(h1: torch.Tensor, h2: torch.Tensor, sphere: torch.Tensor, solvent=None, kmax: float | None = None):
    """FSC of two real half maps: in the solvent mask with phase randomisation (corrected), else in the sphere;
    shells beyond the insertion limit kmax set to 0 (what a mask leaks there is not signal)."""
    f = ab.corrected_masked_fsc(h1, h2, solvent) if solvent is not None else ab.fsc_maps(h1 * sphere, h2 * sphere)
    if kmax is not None:
        f[int(kmax) + 1:] = 0
    return f


CROSS_HALF_FRAC = 0.15   # particles of different half sets closer than this x the diameter count as duplicates
CROSS_HALF_WARN = 0.02   # warn above this share: HIV CA from RELION's Extract/job013 (30,596, no duplicate removal) had
                         # 31.8 % within 30 A of the other half's; its bin-1 corrected FSC sat at 0.15-0.2 from 3.3 to
                         # 2.8 A (3.16 A with RELION's mask, RELION's own 3.28 A map 0.03 there)


def object_spacing(X: np.ndarray, ts: np.ndarray, obj: np.ndarray) -> float:
    """Median distance (Å) from each particle on an object - a filament's segments, a sphere's or a surface's picks
    (object id obj >= 0, per tilt series ts) - to the nearest other particle of its own object; 0 when no object has
    two. The duplicates of such particles are what lies closer than half of it (tomo_duplicate_distance): the
    default 0.15 x the diameter would drop every other segment of filaments stepped closer than that (a 350 Å tube:
    52 Å), and lattice neighbours of sphere picks (HIV-1 Gag at the de novo map's 500 Å diameter: 75 Å, picks 60 Å
    apart, median nearest 56-57 Å on radii 300-650 Å)."""
    from scipy.spatial import cKDTree
    d = []
    for key in {(int(a), int(b)) for a, b in zip(ts, obj) if b >= 0}:
        k = np.flatnonzero((ts == key[0]) & (obj == key[1]))
        if len(k) > 1:
            q, _ = cKDTree(X[k]).query(X[k], k=2)
            d.append(q[:, 1])
    return float(np.median(np.concatenate(d))) if d else 0.0


def tomo_duplicate_distance(dedup_a: float, diameter_a: float, box_a: float) -> float:
    """The duplicate distance of the subtomogram jobs (Å): the one set, else CROSS_HALF_FRAC x the particle diameter
    (0.8 x the box without one); TomoSet.load lowers the latter to half the particles' spacing on their objects
    (object_spacing) when that is smaller and every particle is on one (filament segments: any). The cross-half check (write_outputs) uses the distance used, so a set left
    without duplicates passes it. Not half the diameter as for single particles: lattice units (HIV CA hexamers ~95 Å
    apart in a ~200 Å box) are distinct particles closer than that; RELION's tutorial removes duplicates at 30 Å (HIV
    CA: 0.15 x 207 = 31 Å). Sphere picks with the de novo map's 500 Å diameter (EMPIAR-10164 TS_01 + TS_03):
    0.15 x 500 = 75 Å removed 5,704 of 7,981 particles and the bin-2 refinement reached 8.04 Å, at 30 Å 6.40 Å; half
    the picks' spacing gives 28 Å there."""
    return float(dedup_a) if dedup_a and dedup_a > 0 else CROSS_HALF_FRAC * (float(diameter_a) or 0.8 * float(box_a))
