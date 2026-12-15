# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Results of Modes3D jobs on subtomogram particles (tilt stacks). Running Modes3D on subtomogram particles is not
available in this version (tomo_modes3d refuses); a finished job's results stay readable: ModeMaps (series / path from
the files; bins / clusters reconstructed from the tilt stacks, tomo_mode_maps), the volume explorer (latent.py) and its
lasso Select (source = the tilt-stack job: TomoRefine3D / TomoReconstructParticle / TomoExtract take it by uid), and
the artefact check's covariates (modecheck: tilt series, defocus, depth, tilt images, the viewing direction - the
missing wedge's orientation -, pose fit, scale, half set).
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
                         f"Modes3D on subtomogram particles is not available in this version")
    return r[0]


def _diameter(project, pj, s_diam: float, box_a: float) -> float:
    d = float(s_diam or 0)
    if d <= 0:
        try:
            d = float(project.job(pj).params.get("diameter_a") or 0)
        except (KeyError, ValueError, TypeError):
            d = 0.0
    return d if d > 0 else 0.8 * box_a


# ------------------------------------------------------------------------------------------------ the Modes3D job
def tomo_modes3d(project, job, s, log=print) -> dict:
    """Modes3D on tilt stacks (modes.modes3d calls it): not available in this version."""
    raise ValueError("Modes3D on subtomogram particles is not available in this version")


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
