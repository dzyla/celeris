# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""StatePathway (statepath.py), the job's coordinates: the latent job's posteriors per particle,
symmetry copies, the posterior pass and the latent model's volumes."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "statepath")          # (this file's code runs in statepath's namespace: modparts.include)

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .statepath import StatePathwaySettings

LATENT_TYPES = ("Modes3D", "ModeMaps")
# a Modes3D mask that overlaps its own symmetry-rotated copies by more than this (mean over the expansion's operators)
# is not focused on one subunit: a whole-particle mask on copies sharing one image gives each particle's coordinates
# once per operator in rotated frames, so the landscape repeats the particle instead of measuring each subunit
FOCUS_OVERLAP = 0.5
COPIES_NOTE = ("The landscape is over symmetry copies: one point per copy (one subunit when the variability job's mask "
               "covers one subunit). Copies of one particle are not independent - they come from the same image - so "
               "they share their particle's half set, and the bootstrap over micrographs resamples them together; "
               "populations are shares of the copies, not of the particles.")


def mask_symmetry_overlap(mask: np.ndarray, group: str, max_box: int = 96) -> float | None:
    """How much a mask (z, y, x; box centre at n // 2, RELION's) covers its own copies under the non-identity operators
    of a point group: mean over them of sum(m S(m)) / sum(m^2). About 0 for a mask on one subunit away from the
    symmetry axes, about 1 for a mask on the whole symmetric particle. Strided to <= max_box voxels per side."""
    from scipy.ndimage import affine_transform
    from .abinitio import symmetry_ops
    m0 = np.asarray(mask, np.float32)
    f = max(1, int(np.ceil(max(m0.shape) / max_box)))
    m = np.ascontiguousarray(m0[::f, ::f, ::f], np.float64)
    den = float((m * m).sum())
    if den <= 0:
        return None
    c = np.array([s_ // 2 for s_ in m0.shape], np.float64) / f
    swap = np.eye(3)[::-1]                          # (x, y, z) operators on (z, y, x) arrays
    vals = []
    for S in symmetry_ops(group).double().numpy():
        if np.allclose(S, np.eye(3), atol=1e-6):
            continue
        R = swap @ S @ swap
        r = affine_transform(m, R, offset=c - R @ c, order=1, mode="constant", cval=0.0)
        vals.append(float((m * r).sum()) / den)
    return float(np.mean(vals)) if vals else None


def copies_check(project, v) -> dict:
    """What a StatePathway over a Modes3D job's symmetry copies says about them: {group (the expansion's point group,
    found in the poses' history), shared_image (the copies are one image each particle: a SymExpand, not a Subtract's
    own images per copy), mask (the Modes3D's own mask file), mask_overlap (mask_symmetry_overlap; None when not
    measured), focused, why_not_measured}."""
    from .modes import map_origin, shared_image_copies
    from .subtract import expansion_group
    q = v.params.get("poses")
    q = project.job(q) if q not in (None, "", 0) else None
    group = expansion_group(project, [], poses_job=q) if q is not None else "C1"
    out = dict(group=group, shared_image=bool(q is not None and shared_image_copies(project, q)), mask=None,
               mask_overlap=None, focused=None, why_not_measured=None)
    p = v.find("mask.mrc")
    if p:
        out["mask"] = project.rel(p)
    if group == "C1":
        out["why_not_measured"] = "the expansion's point group was not found in the poses' history"
    elif not p:
        out["why_not_measured"] = f"{v.name} has no mask.mrc"
    elif not out["shared_image"]:
        out["why_not_measured"] = ("each copy is an image of its own (a Subtract's per-copy images): the subtraction "
                                   "focuses the copies, not the mask")
    elif map_origin(p) is not None:
        out["why_not_measured"] = "the mask is in a region's frame (not about the symmetry axes)"
    else:
        from .maputil import read_mrc
        ov = mask_symmetry_overlap(read_mrc(p)[0], group)
        if ov is not None:
            out["mask_overlap"] = round(ov, 3)
            out["focused"] = bool(ov <= FOCUS_OVERLAP)
    return out


def _uid_halves(uid: np.ndarray, seed: int) -> np.ndarray:
    """A random half set (0 / 1) per particle, the same for all of its rows (symmetry copies)."""
    u, inv = np.unique(np.asarray(uid, np.int64), return_inverse=True)
    return (np.random.default_rng(seed).permutation(len(u)) % 2)[inv.reshape(-1)]


def _modes_job(project, lj):
    return project.job(lj.params["modes3d"]) if lj.type == "ModeMaps" else lj


def parse_modes(text: str) -> list:
    t = str(text or "").replace(";", ",").replace(" ", ",")
    try:
        return sorted({int(x) for x in t.split(",") if x.strip()})
    except ValueError:
        raise ValueError(f"modes {text!r}: mode numbers such as 1 or 1, 2")


def coordinates(project, lj, s: StatePathwaySettings, log=print) -> dict:
    """The landscape's coordinates of every particle of a latent job: {kind, uid, z (n, d) as stored, var (n, d) or None
    (posterior variances), zh (n, d) half-model coordinates or None, half, movie, axes (one dict per dimension), left_out
    (dimensions not used and why), noise_source, need_pass, modes (Modes3D numbers, 1-based), pc (None), latent (the job whose table / maps are read), warnings}."""
    from .latent import PROVIDERS
    warnings = []
    if lj.type in ("Modes3D", "ModeMaps"):
        from .modes import REPRODUCIBLE
        v = _modes_job(project, lj)
        vs = project.summary_of(v)
        ms = vs.get("modes") or []
        K = int(vs.get("n_modes") or len(ms))
        t = project.table(v, "particles").read()
        rep = [m["mode"] for m in ms if m.get("half_cc") is not None and m["half_cc"] >= REPRODUCIBLE]
        chosen = parse_modes(s.modes) or rep
        if any(k < 1 or k > K for k in chosen):
            raise ValueError(f"modes {chosen}: {v.name} has modes 1..{K}")
        bad = [k for k in chosen if k not in rep and ms[k - 1].get("half_cc") is not None]
        if bad and not s.allow_unreproducible:
            raise ValueError(f"mode{'s' if len(bad) > 1 else ''} {', '.join(map(str, bad))} of {v.name} "
                             f"{'do' if len(bad) > 1 else 'does'} not reproduce between the half sets (|cc| < "
                             f"{REPRODUCIBLE}): a landscape over noise; choose reproducible modes "
                             f"({', '.join(map(str, rep)) or 'none'}) or allow_unreproducible")
        if not chosen and ms and all(m.get("half_cc") is None for m in ms):
            # (no mode was tested: a job run with half_check off reproduces none and fails none)
            raise ValueError(f"{v.name} was run without the half check, so no mode is known to reproduce between the "
                             f"half sets: name the modes to use (modes), or run the Modes3D job with half_check on")
        if not chosen:
            raise ValueError(f"{v.name} has no mode that reproduces between the half sets: no landscape to measure")
        if len(chosen) > 3:
            warnings.append(f"modes {chosen[3:]} left out: at most 3 dimensions")
            chosen = chosen[:3]
        if bad:
            warnings.append(f"mode{'s' if len(bad) > 1 else ''} {', '.join(map(str, bad))} do not reproduce between "
                            f"the half sets: the landscape along {'them' if len(bad) > 1 else 'it'} is noise")
        z = np.stack([np.asarray(t[f"mode_{k}"], np.float64) for k in chosen], 1)
        var = None
        src = "none"
        if all(f"mode_{k}_sd" in t for k in chosen) and s.noise in ("auto", "stored"):
            var = np.stack([np.asarray(t[f"mode_{k}_sd"], np.float64) ** 2 for k in chosen], 1)
            src = "posterior (stored by the Modes3D job)"
        zh = zh_var = None
        if all(f"mode_{k}_half" in t for k in chosen):
            zh = np.stack([np.asarray(t[f"mode_{k}_half"], np.float64) for k in chosen], 1)
            if all(f"mode_{k}_half_sd" in t for k in chosen):
                zh_var = np.stack([np.asarray(t[f"mode_{k}_half_sd"], np.float64) ** 2 for k in chosen], 1)
        need_pass = s.deconvolve and var is None and s.noise in ("auto", "posterior")
        if s.noise == "posterior":
            need_pass, var, src = s.deconvolve, None, "none"
        uid = np.asarray(t["uid"], np.int64)
        copy = np.asarray(t["copy"], np.int64) if "copy" in t else None
        if copy is not None and "half" in t:     # symmetry copies: each row's own (its particle's) half, not by uid
            half = np.asarray(t["half"], np.float64) + 1
        else:
            half = PROVIDERS["Modes3D"]._half(project, v, uid)
        axes = [dict(key=f"mode_{k}", label=f"mode {k}", mode=k, half_cc=ms[k - 1].get("half_cc"),
                     display_res_a=ms[k - 1].get("display_res_a"), sd=ms[k - 1].get("sd")) for k in chosen]
        left = [dict(key=f"mode_{m['mode']}", why="not reproducible (half |cc| "
                     f"{m.get('half_cc')} < {REPRODUCIBLE})" if m["mode"] not in rep else "not chosen")
                for m in ms if m["mode"] not in chosen]
        return dict(kind="linear", latent=v, uid=uid, copy=copy, z=z, var=var, zh=zh, zh_var=zh_var, half=half,
                    movie=np.asarray(t["movie"], np.int64) if "movie" in t else None, axes=axes, left_out=left,
                    noise_source=src, need_pass=need_pass, modes=chosen, K=K, pc=None, warnings=warnings,
                    filter_res_a=float(vs.get("filter_res_a") or 8.0))
    raise ValueError(f"{lj.name}: the landscape needs a Modes3D or ModeMaps job")


def latent_volume(project, C: dict, point) -> tuple:
    """The latent model's map at a landscape point (the chosen dimensions; the others at their mean, 0)."""
    from .latent import PROVIDERS
    p = np.asarray(point, np.float64)
    if C["kind"] == "linear":
        z = np.zeros(C["K"])
        for i, k in enumerate(C["modes"]):
            z[k - 1] = p[i]
        return PROVIDERS["Modes3D"].volume(project, C["latent"], z)
    raise ValueError(f"{C['latent'].name}: its job type is not available in this version")


def _match(uid_src: np.ndarray, uid_tab: np.ndarray):
    """Positions in uid_tab of each uid_src (and whether found)."""
    o = np.argsort(uid_tab)
    pos = np.searchsorted(uid_tab[o], uid_src).clip(0, max(len(o) - 1, 0))
    ok = uid_tab[o[pos]] == uid_src
    return o[pos], ok


def run_posterior_pass(project, C, clf, idx, A, t, log=print) -> dict:
    """modes.posterior_pass with the Modes3D job's own maps put on its band's box; checks the recomputed coordinates
    against the stored ones (correlation per mode)."""
    import torch
    from .jobspec import settings_of
    from .maputil import read_mrc
    from .modes import Modes3DSettings, posterior_pass
    from .voltools import resample
    v = C["latent"]
    vs = settings_of(v, Modes3DSettings)
    vsum = project.summary_of(v)
    b = int(vsum.get("box") or clf.bmax)
    apix_b = clf.box_a / b
    mean, ap = read_mrc(v.find("mean.mrc"))
    ms = vsum.get("modes") or []
    dev = clf.dev

    def onbox(a):
        r, _ = resample(np.asarray(a, np.float32), ap, apix_b, box_out=b, dev=dev)
        return r.float()
    mean_b = onbox(mean)
    W = torch.stack([onbox(float(ms[k - 1]["sd"]) * read_mrc(v.find(f"mode_{k:02d}.mrc"))[0]) for k in range(1, C["K"] + 1)])
    log(f"[pathway] the coordinates' posterior under {v.name}'s model again on {len(idx):,} particles (box {b}, {vs.filter_res_a:g} A): "
        f"each coordinate's posterior sd")
    r = posterior_pass(clf, idx, A, t, mean_b, W, vs.filter_res_a, vs.highpass_a, vs.per_particle_scale, log=log)
    return r


def _ckpt(job, name, **arrays):
    np.savez(job.out(name), **arrays)


def _posed_for(project, job, C, s, log):
    """The latent job's particles at their poses, ordered as C (rows of C kept that have a pose)."""
    from .modes import posed_rows
    v = C["latent"]
    classes = tuple(v.params.get("classes") or ())
    Q = posed_rows(project, job, v.params["particles"], v.params["poses"], classes, log)
    Q.like(C["latent"])                     # the latent job's frame (its grid's centre), as its maps have it
    if C.get("copy") is None:
        uid = Q.src.parts["celUid"].to_numpy(np.int64)[Q.img]
        if len(np.unique(uid)) < len(uid):
            raise ValueError(f"{v.name}'s poses are symmetry copies of the particles but its table has no copy "
                             f"column (a job made before {v.type} wrote it): run the {v.type} job again")
        row, ok = _match(uid, C["uid"])
    else:                                   # symmetry copies: each row by (uid, copy), its image loaded once (Q.img)
        from .jobs import match_rows
        u_, c_ = Q.uid_copy()
        if c_ is None:
            raise ValueError(f"{v.name} holds symmetry copies, but its poses job {Q.qj.name} gives one row per "
                             f"particle: the rows cannot be matched")
        row = match_rows(C["uid"], C["copy"], u_, c_)
        ok = row >= 0
    if not ok.any():
        raise ValueError(f"none of {v.name}'s particles have poses")
    sel = np.flatnonzero(ok)
    if len(sel) < len(ok):
        Q.subset(sel)
    return dict(pj=Q.pj, qj=Q.qj, src=Q.src, poses=Q.poses, t_start=Q.t_start, half=Q.half, row=row[sel],
                history=Q.history, posed=Q, img=Q.img)


def _session(project, job, P, s, max_res, log):
    from .jobs import session_3d
    v = P["src"]
    diam = 0.0
    return session_3d(project, job, v, diam, max(max_res, 2.0 * v.apix), s.gpus, log)
