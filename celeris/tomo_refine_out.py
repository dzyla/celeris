# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Subtomogram averaging (celeris.tomo_refine): the outputs of a refinement. Left-out rows, scale records, the maps,
FSC files and reports (write_outputs), working resolution and box records, the cross-half duplicate check, the
poses and picks tables, and the RELION export. Moved from celeris/tomo_refine.py (pure move); celeris.tomo_refine re-exports every name.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from . import abinitio as ab
from .tomo_refine_set import (_rebox, _regrid_mask, AUTO_BOX_MARGIN, CROSS_HALF_FRAC, CROSS_HALF_WARN, extraction_of,
    fsc_sphere, POSE_JOBS, TomoSet)
from .tomo_refine_terms import refined_positions, SCALE_RANGE


# ------------------------------------------------------------------------------------------------ outputs
def left_out_rows(X: np.ndarray, ts: np.ndarray, fit: np.ndarray, used: np.ndarray, duplicate_a: float) -> tuple:
    """(used, low_fit): the particles kept in the poses for later jobs (used, without duplicate losers - the duplicate
    rule over ALL particles, dropped ones too, best fit kept: jobs.drop_duplicates) and those left out of the map by
    drop_frac that a TomoExtract of the job takes back (poses/ low_fit: not used, and not a duplicate loser either -
    of two dropped copies of one particle only the better one, a dropped copy of a better particle none)."""
    used = np.asarray(used, bool).copy()
    keep = np.ones(len(used), bool)
    if duplicate_a > 0:
        from .jobs import drop_duplicates
        keep = drop_duplicates(X, ts, fit, duplicate_a)
    return used & keep, ~used & keep


def scale_record(scale, fit) -> dict:
    """The summary's per-particle scale numbers: median, 5 - 95 % range, SCALE_RANGE and the rank correlation of scale
    with fit, over every particle. The clipped share is particle_scales' (strictly outside the range, counted before
    clipping): the clipped values alone cannot tell a scale clipped to a bound from one that fitted there."""
    a = np.asarray(scale, np.float64)
    lo, hi = SCALE_RANGE
    q = np.percentile(a, [5, 50, 95]) if len(a) else np.ones(3)
    rec = dict(median=round(float(q[1]), 4), p05=round(float(q[0]), 4), p95=round(float(q[2]), 4), range=[lo, hi])
    f = np.asarray(fit, np.float64)
    if len(a) > 2 and np.ptp(a) > 0 and np.ptp(f) > 0:
        ra, rf = np.argsort(np.argsort(a)), np.argsort(np.argsort(f))
        rec["rank_r_fit"] = round(float(np.corrcoef(ra, rf)[0, 1]), 3)
    return rec


def write_outputs(project, job, S: TomoSet, out: dict, sym: str, diameter_a: float, tag: str, log=print,
                  duplicate_a: float = 0.0, used=None) -> dict:
    """Maps, FSC and the refinement figures, the poses / picks tables, tilt series and RELION particles.star.
    duplicate_a > 0: of refined centres closer than this in a tomogram only the best-fitting one is kept for later
    jobs (poses used = False, picks dropped; RELION's Select --remove_duplicates after Refine3D) - neighbours on a
    lattice that moved onto the same unit; this job's own maps hold them all."""
    from .jobs import refinement_report
    from .masking import StrongDensity, check_given_mask, checked_auto_mask, to_sphere
    b, apix, box_a = out["b"], out["apix"], S.box_a
    h1, h2 = out["halves"]
    it_mask = out["mask"]           # the last iteration's mask (alignment): mask.mrc, map.mrc, the jobs that read them
    # The headline is measured in a mask made here from the whole map, whatever the last iteration ran in. mask auto
    # makes each iteration's mask from the average x the particle sphere: on a lattice (HIV CA) that mask carries the
    # sphere's edge, and a run whose resolution crosses solvent_from_a alternates between it and the sphere, so the
    # report depended on the last iteration's kind (a Live STA round 20.33 A vs 12.80 A in this mask on the same halves).
    # Making the iterations' mask from the whole average instead cost the bin-1
    # map (mean FSC 4.5 - 3.5 A in RELION's mask 0.452 -> 0.429): the alignment mask stays. A given mask stays the
    # headline's (the user's choice, the same every iteration).
    # Every report mask is checked for cutting the particle (masking.density_outside: the share of the low-passed
    # density outside it, sharpening's rule): an automatic one is widened until it holds, else the sphere
    # (masking.checked_auto_mask), so the headline never comes from a mask that cuts the particle; a given or helical
    # mask (the user's choice; a helical one by its cross-section) is kept and warned about. summary solvent_mask.
    mask_rec = {}
    # the mask's low-pass is an algorithm band, not the reported number: maputil's first_below rule (FSC_RULE "relion" reads a
    # shell coarser; the mask changed with it, and TomoPolish's grid choice in test_tomo_warp with it)
    r_mask = max(ab.resolution_from_fsc(out["fsc"], box_a, rule="first_below") if out.get("fsc") is not None
                 else float(out["res"]), 2.2 * apix)       # (also the cut check's: masking.StrongDensity res_a)
    smask = it_mask if out.get("mask_given") else None
    if smask is None and out.get("report_mask") is not None:     # a helical tube mask for a C1 map at helical poses
        smask = out["report_mask"]                               # (or the sphere: mask none)
        check_given_mask(out["map"], smask, apix, kind=out.get("report_mask_kind") or "helical", record=mask_rec,
                         res_a=r_mask)
        if out.get("report_mask_from"):
            mask_rec["from"] = out["report_mask_from"]
    elif smask is not None:
        check_given_mask(out["map"], smask, apix, kind=out.get("mask_kind") or (
            "helical" if out.get("helical_run") else "given"), record=mask_rec, res_a=r_mask)
        if out.get("mask_from"):
            mask_rec["from"] = out["mask_from"]
    else:                                                        # a solvent mask for the report
        try:
            smask = checked_auto_mask(out["map"], apix, res_a=r_mask, sphere=out["sphere"],
                                      record=mask_rec, k_sigma=5.0, halves=(h1, h2),
                                      diameter_a=diameter_a or 0.8 * box_a)
        except Exception as e:                                   # noqa: BLE001
            log(f"[tomo 3d] no solvent mask for the report ({e}): the sphere")
            smask = out["sphere"]
            to_sphere(mask_rec, smask, out["map"], apix, f"no automatic mask could be made ({e})", res_a=r_mask)
        if smask is not out["sphere"] and not _mask_usable(smask, out["sphere"]):
            log("[tomo 3d] the automatic solvent mask is nearly empty: the sphere")
            smask = out["sphere"]                                # (its record: the sphere's, no stale "widened")
            to_sphere(mask_rec, smask, out["map"], apix, "the automatic solvent mask was nearly empty", res_a=r_mask)
    if mask_rec.get("warning"):
        log(f"[tomo 3d] warning: {mask_rec['warning']}")
    elif mask_rec:
        log(f"[tomo 3d] report mask {mask_rec.get('kind')}: {mask_rec.get('box_share', 0) * 100:.1f} % of the box, "
            f"{mask_rec.get('density_outside', 0) * 100:.1f} % of the low-passed density outside it")
    fsc_sol = ab.corrected_masked_fsc(h1, h2, smask)
    own = it_mask is not None and it_mask is not smask            # the iteration's mask is not the headline's
    fsc_it = ab.corrected_masked_fsc(h1, h2, it_mask) if own else None
    fsc_unm = ab.fsc_maps(h1, h2)
    fsc_hel, hel_rec = None, None
    if out.get("helical_fsc_mask") is not None:   # C1 at a helical refinement's poses: its mask, beside (not the headline)
        hm = out["helical_fsc_mask"]
        fsc_hel = ab.corrected_masked_fsc(h1, h2, hm)
        hel_rec = check_given_mask(out["map"], hm, apix, kind="helical", res_a=r_mask)
        hel_rec.pop("warning", None)              # (the z taper by design; its cross-section measured)
        hel_rec.update(resolution_a=round(float(ab.resolution_from_fsc(fsc_hel, box_a)), 2),
                       **({"from": out["helical_fsc_from"]} if out.get("helical_fsc_from") else {}))
        log(f"[tomo 3d] in the helical mask of {(out.get('helical_fsc_from') or {}).get('job', '?')} (for comparison): "
            f"{hel_rec['resolution_a']:.2f} Å")
    fsc_sph = ab.corrected_masked_fsc(h1, h2, fsc_sphere(int(h1.shape[-1]), diameter_a or 0.8 * box_a, apix, h1.device,
                                                         edge_apix=(out.get("box_auto") or {}).get("stacks_apix")))
    #                                                         (corrected, wider than the particle)
    fmask = it_mask if it_mask is not None else smask             # mask.mrc / map.mrc: as before (later jobs read them)
    if own and not out.get("mask_given"):     # the last iteration's automatic mask cuts the particle: map.mrc / mask.mrc
        j_it = StrongDensity(out["map"], apix, res_a=r_mask).judge(it_mask)   # in the report's mask instead (with the guard:
        o_it = j_it["density_outside"]                          # a small or fragmented mask, masking.GUARD_*)
        mask_rec["iteration_mask_outside"] = round(o_it, 4)
        if not j_it["passes"]:
            fmask = smask
            mask_rec["map_mask"] = "report"
            log(f"[tomo 3d] the last iteration's mask leaves {o_it * 100:.1f} % of the low-passed density outside: "
                "map.mrc and mask.mrc use the report's mask")
    # an automatic working box (refine box_auto): measured here on the working grid, written on the stacks' grid
    # (exact Fourier zero-padding: nothing past the working Nyquist), so later jobs and the page read the maps as before;
    # maps x b / wb: a reconstruction's voxel values go as 1 / its box (its projections are the images: Volume.project
    # of one map grows with the box), so these are the values a reconstruction on the stacks' box has
    wb = int(out.get("write_box") or b)
    for name, v in (("map.mrc", out["map"] * fmask), ("map_nomask.mrc", out["map"]), ("mask.mrc", fmask),
                    ("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2)) + ((("fsc_mask.mrc", smask),) if own else ()):
        if wb != b:
            is_mask = name in ("mask.mrc", "fsc_mask.mrc")
            v = _regrid_mask(v, wb) if is_mask else _rebox(v, wb) * (b / wb)
        ab._save_mrc(job.out(name), v, box_a / wb)
    res_sol = ab.resolution_from_fsc(fsc_sol, box_a)
    res_it = ab.resolution_from_fsc(fsc_it, box_a) if own else None
    if own:
        log(f"[tomo 3d] headline in a mask from the whole map (fsc_mask.mrc): {res_sol:.2f} Å; in the last iteration's "
            f"mask (mask.mrc): {res_it:.2f} Å")
    A = S.Ms @ S.Mp        # the view is the whole pose: template picks hold it in Ms, Mp alone read "0 % of directions"
    fit = out["fit"].numpy().astype(np.float32)
    used = np.ones(S.n, bool) if used is None else np.asarray(used, bool).copy()
    n_fit = int((~used).sum())
    if n_fit:
        log(f"[tomo 3d] {n_fit:,} of {S.n:,} particles ({n_fit / max(S.n, 1):.0%}; worst-fitting, drop_frac, last "
            "iteration) left out of the map; their poses are kept (a TomoExtract of this job cuts them again unless "
            "include_dropped is off)")
    earlier = earlier_low_fit(project, S.extract_job)
    used, low_fit = left_out_rows(refined_positions(S), S.ts, fit, used, duplicate_a)
    if duplicate_a > 0:
        log(f"[tomo 3d] {int((~used).sum()) - n_fit:,} duplicates (refined centres within {duplicate_a:g} Å of a "
            f"better-fitting one) left out of the poses for later jobs: {int(used.sum()):,} particles")
    o3 = S.off.norm(dim=1).numpy()
    report = refinement_report(job, tag, sym, box_a, apix, out.get("A_start"), A, np.c_[o3, 0 * o3], fit, used,
                               out.get("history") or [],
                               fsc=dict(corrected=fsc_sol, unmasked=fsc_unm, sphere_masked=fsc_sph,
                                        **({"iteration_mask": fsc_it} if own else {}),
                                        **({"helical_mask": fsc_hel} if fsc_hel is not None else {})),
                               resolution_a=res_sol, maps=[out["map"].cpu().numpy()], masks=[smask.cpu().numpy()],
                               nomask=[out["map"]], view_masks=[fmask],     # (views: map.mrc's mask)
                               halves=[(h1, h2)], corrected=fsc_sol, diameter_a=diameter_a or 0.8 * box_a,
                               device=h1.device, log=log, helical=bool(out.get("helical_run")))
    report["solvent_mask"] = mask_rec
    if hel_rec is not None:
        report["fsc_mask"] = hel_rec                # the helical refinement's mask: resolution in it, its job
        report["resolution_helical_mask_a"] = hel_rec["resolution_a"]
    if mask_rec.get("warning"):
        report.setdefault("warnings", []).append(mask_rec["warning"])
    hp_ = out.get("helical_poses")
    if hp_:
        report["helical_poses"] = hp_           # (helical_pose_mask walks on past a C1 job that records it)
    if out.get("helical_run"):      # filament segments are side views by nature, and the view statistics are of the
        # segments' own poses, without the screw's copies (as Refine3D's helical jobs)
        report["warnings"] = [w for w in report.get("warnings", []) if not w.startswith(
            ("narrow range of views", "uneven Fourier sampling"))]
    extra = dict(low_fit=low_fit)
    for key_ in ("particle_scale", "particle_weight"):      # per-particle scale / weight (refine): poses columns
        if out.get(key_) is not None:
            extra[key_] = np.asarray(out[key_], np.float32)
            report[key_] = dict(out.get(key_ + "_info") or {})
    if out.get("marginal") is not None:         # pose marginalisation: the posterior's width per particle
        for key_ in ("pose_sd_deg", "origin_sd_a", "marginal_mass"):
            extra[key_] = np.asarray(out[key_], np.float32)
        report["marginal"] = dict(out["marginal"])
    if out.get("particle_scale") is not None:
        report["particle_scale"].update(scale_record(out["particle_scale"], fit))
        report["particle_scale"].setdefault("clipped_share", 0.0)
        log(f"[tomo 3d] particle scales: median {report['particle_scale']['median']:.3f}, 5 - 95 % "
            f"{report['particle_scale']['p05']:.2f} - {report['particle_scale']['p95']:.2f}, "
            f"{report['particle_scale']['clipped_share'] * 100:.1f} % clipped")
        try:
            from .plots_tomo_refine import particle_scale_figure
            dfc = S.ctfp[:, :2].mean(1).double()
            dfp = torch.zeros(S.n, dtype=torch.float64).index_add_(0, S.pid, dfc) / torch.as_tensor(
                np.diff(S.start)).clamp_min(1)
            particle_scale_figure(job.out("particle_scale.png"), np.asarray(out["particle_scale"]), fit,
                                  dfp.numpy(), None if out.get("particle_weight") is None
                                  else np.asarray(out["particle_weight"]), title=tag)
        except Exception as e:                                   # noqa: BLE001 - a figure only
            log(f"[tomo 3d] particle_scale.png not made: {e!r}")
    relion = save_poses(project, job, S, fit, used=used, log=log, extra=extra)
    if isinstance(relion, dict) and relion.get("warning"):       # (logged by _finish_relion: the summary's too)
        report.setdefault("warnings", []).append(relion["warning"])
    d_close = float(getattr(S, "duplicate_distance", 0.0) or 0.0) or CROSS_HALF_FRAC * (diameter_a or 0.8 * box_a)
    close = cross_half_close(refined_positions(S), S.ts, S.half.numpy(), d_close)
    report["cross_half_close"] = dict(distance_a=round(d_close, 1), particles=int(close.sum()),
                                      share=round(float(close.mean()) if S.n else 0.0, 4))
    obj = getattr(S, "obj", None)
    if obj is not None and len(obj) == S.n and (obj >= 0).any():
        n_obj, n_split = objects_in_both_halves(S.ts, obj, S.half.numpy())
        report["objects_in_both_halves"] = dict(objects=n_obj, split=n_split)
        if n_split:
            w = (f"{n_split} of {n_obj} objects (filaments, spheres) have particles in both half sets: their "
                 "overlapping images are in both half maps and inflate the FSC (TomoPick filament / spheres picks "
                 "keep each object in one half; a re-split did not. An object the picking job itself cut in two "
                 "because it held most of the picks - its summary's objects_cut_for_halves - is counted here too: "
                 "its two parts are contiguous and share images only at the cut)")
            report.setdefault("warnings", []).append(w)
            log(f"[tomo 3d] warning: {w}")
    if earlier and n_fit:
        w = (f"drop_frac compounds: {earlier:,} particles were left out by drop_frac of the refinement this extraction "
             f"({S.extract_job.name}) was cut from and not cut again (its include_dropped off), and this run left out "
             f"{n_fit:,} more - {S.n - n_fit:,} of {S.n + earlier:,} remain. A TomoExtract with include_dropped on "
             "takes every particle of the earlier refinement back")
        report.setdefault("warnings", []).append(w)
        log(f"[tomo 3d] warning: {w}")
    if S.n and close.mean() > CROSS_HALF_WARN:
        w = (f"{close.mean():.0%} of the particles have a particle of the other half set within {d_close:.0f} Å "
             "(duplicates: the same images in both half maps inflate the FSC)" + (
                 " - keep_duplicates kept them" if (getattr(S, "duplicates", None) or {}).get("duplicates_kept") else
                 " - they moved together during this refinement: the next job at these poses leaves them out"))
        report.setdefault("warnings", []).append(w)
        log(f"[tomo 3d] warning: {w}")
    return dict(**(getattr(S, "duplicates", None) or {}),
                duplicates_after_refinement=int((~used).sum()) - n_fit, low_fit_removed=n_fit, low_fit_of=int(S.n),
                **({"low_fit_earlier": int(earlier)} if earlier else {}), resolution_a=round(float(out["res"] if out.get("mask_given") and it_mask is not None else res_sol), 2), resolution_solvent_mask_a=round(res_sol, 2),
                **({"resolution_iteration_mask_a": round(res_it, 2)} if own else {}),
                resolution_unmasked_a=round(ab.resolution_from_fsc(fsc_unm, box_a), 2),
                resolution_sphere_a=round(ab.resolution_from_fsc(fsc_sph, box_a), 2),
                **_fallback_labels(fsc_sol=fsc_sol, fsc_sph=fsc_sph),
                apix=round(box_a / wb, 4), box=wb, sym=sym, particles=int(S.n), images=int(S.m),
                **({"working_box": _working_box_record(out, box_a)} if out.get("box_auto") else {}),
                fsc_solvent=[round(float(x), 4) for x in fsc_sol.cpu()], map=project.rel(job.find("map.mrc")),
                relion_export=relion, **report)


def earlier_low_fit(project, ej) -> int:
    """Particles a TomoExtract job ej did not cut again although the refinement it was cut from only left them out by
    drop_frac (its summary low_fit_left_out; an extraction made before that key: the refinement's low_fit_removed
    unless the extraction took them back); 0 when nothing was lost that way."""
    try:
        summ = project.summary_of(ej) or {}
        if "low_fit_left_out" in summ or "low_fit_included" in summ:
            return int(summ.get("low_fit_left_out") or 0)
        pj = project.job(ej.params.get("picks")) if ej.params.get("picks") else None
        if pj is None or pj.type not in POSE_JOBS:
            return 0
        return int((project.summary_of(pj) or {}).get("low_fit_removed") or 0)
    except Exception:                                            # noqa: BLE001 - a note, never fails the job
        return 0


def _working_box_record(out: dict, box_a: float) -> dict:
    """summary working_box of an automatic working box: the box of each iteration's search (boxes) and reconstruction
    (rec_boxes), the last reconstruction's box, pixel size and Nyquist (the stacks'), the box the maps are written on."""
    rec = dict(out["box_auto"])
    rec["stacks_apix"] = round(float(rec["stacks_apix"]), 4)
    b = int(out["b"])
    rec.update(mode="auto", box=b, apix=round(box_a / b, 4), nyquist_a=round(2 * box_a / b, 3),
               margin=AUTO_BOX_MARGIN, written_box=int(out.get("write_box") or b))
    return rec


def working_resolution(summ: dict, fallback: bool = True) -> float:
    """The resolution later jobs start from (TomoCtfRefine / TomoPolish fit band, TomoClass3D working resolution, a
    subtomogram refinement's reference low-pass): resolution_iteration_mask_a - the corrected FSC in the last
    iteration's mask, which resolution_solvent_mask_a held before the headline moved to the whole map's mask
    (write_outputs) - when the job has it, else resolution_solvent_mask_a, else (fallback) resolution_a. 0 when none.
    So those jobs run exactly as before that change."""
    for k in ("resolution_iteration_mask_a", "resolution_solvent_mask_a") + (("resolution_a",) if fallback else ()):
        try:
            r = float(summ.get(k) or 0)
        except (TypeError, ValueError):
            r = 0.0
        if r > 0 and math.isfinite(r):
            return r
    return 0.0


def _fallback_labels(**curves) -> dict:
    """resolution_solvent_mask_from / resolution_sphere_from = "unmasked FSC ..." when that curve is FSC bridge rule
    2's fallback (abinitio.fsc_info_of): the number under the mask's name is then the unmasked one."""
    names = dict(fsc_sol="resolution_solvent_mask_from", fsc_sph="resolution_sphere_from")
    return {names[k]: "unmasked FSC (the mask is too tight for the mask correction)" for k, c in curves.items()
            if (ab.fsc_info_of(c) or {}).get("source") == "unmasked"}


def objects_in_both_halves(ts: np.ndarray, obj: np.ndarray, half: np.ndarray) -> tuple[int, int]:
    """(objects, objects with particles in both half sets) over the particles with an object id (>= 0), objects by
    (series, id)."""
    k = np.asarray(obj) >= 0
    if not k.any():
        return 0, 0
    key = np.asarray(ts, np.int64)[k] * (1 << 40) + np.asarray(obj, np.int64)[k]
    h = np.asarray(half)[k]
    u, inv = np.unique(key, return_inverse=True)
    lo = np.full(len(u), 9, np.int64)
    hi = np.full(len(u), -1, np.int64)
    np.minimum.at(lo, inv, h)
    np.maximum.at(hi, inv, h)
    return int(len(u)), int(np.sum(lo != hi))


def cross_half_close(X: np.ndarray, ts: np.ndarray, half: np.ndarray, dist: float) -> np.ndarray:
    """Particles with a particle of the other half set within dist (A) in the same tilt series."""
    from scipy.spatial import cKDTree
    out = np.zeros(len(X), bool)
    if dist <= 0:
        return out
    for t in np.unique(ts):
        i = np.flatnonzero(ts == t)
        pr = cKDTree(X[i]).query_pairs(dist, output_type="ndarray")
        if len(pr):
            pr = pr[half[i[pr[:, 0]]] != half[i[pr[:, 1]]]]
            out[i[pr.ravel()]] = True
    return out


def _mask_usable(mask: torch.Tensor, sphere: torch.Tensor, min_share: float = 0.02) -> bool:
    """False for a mask that kept almost nothing: on a weak average auto_mask left one voxel at 0.02, whose "corrected" FSC
    is 1.0 at every shell (a resolution at Nyquist) and whose masked map is empty (template picks on one of our tilt series)."""
    return float(mask.max()) >= 0.5 and float(mask.sum()) >= min_share * float(sphere.sum())


def save_poses(project, job, S: TomoSet, fit: np.ndarray | None = None, used: np.ndarray | None = None, log=print,
               extra: dict | None = None):
    """poses/ (uid, rot, tilt, psi, RELION origins, half, fit, used), picks/ (refined positions X - Ms o with the
    refined angles, origins folded in: a TomoExtract job cuts them again), the tilt series and relion/."""
    import shutil
    from .tomo_pick import PICK_COLUMNS, euler
    tp = S.tp
    P = tp.particles
    ang = euler(S.Mp.double().numpy())
    o = S.off.numpy().astype(np.float32)
    cols = dict(uid=S.uid.astype(np.int64), rot=ang[:, 0], tilt=ang[:, 1], psi=ang[:, 2], origin_x_a=o[:, 0],
                origin_y_a=o[:, 1], origin_z_a=o[:, 2], half=S.half.numpy().astype(np.uint8),
                fit=(np.zeros(S.n, np.float32) if fit is None else np.asarray(fit, np.float32)),
                used=np.ones(S.n, bool) if used is None else np.asarray(used, bool), **(extra or {}))
    order = np.lexsort((np.arange(S.n), S.ts))                   # series by series
    for name in ("poses", "picks"):
        p = os.path.join(job.path, name)
        if os.path.isdir(p):
            shutil.rmtree(p)
    project.table(job, "poses").write({k: np.asarray(v)[order] for k, v in cols.items()}, S.ts[order].astype(np.int32))
    p = os.path.join(job.path, "ishifts")
    if os.path.isdir(p):
        shutil.rmtree(p)
    if bool((S.ishift != 0).any()):                 # per-image shifts (local motion): (uid, tilt) -> dx, dy Å
        tsi = S.ts[S.pid.numpy()].astype(np.int32)
        project.table(job, "ishifts").write(dict(uid=S.img_uid.astype(np.int64), tilt_uid=S.img_tilt_uid.astype(np.int64),
                                                 dx_a=S.ishift[:, 0].numpy(), dy_a=S.ishift[:, 1].numpy()), tsi)
    Xr = refined_positions(S)
    pick = {}
    for k in PICK_COLUMNS:
        if k in ("x_a", "y_a", "z_a", "rot", "tilt", "psi", "keep", "subset"):
            continue
        pick[k] = np.asarray(P[k])[S.index] if k in P else np.zeros(S.n, np.float32)
    pick.update(x_a=Xr[:, 0], y_a=Xr[:, 1], z_a=Xr[:, 2], rot=ang[:, 0], tilt=ang[:, 1], psi=ang[:, 2],
                keep=cols["used"], subset=(S.half.numpy() + 1).astype(np.int8),
                score=cols["fit"])
    dt = dict(uid=np.int64, keep=bool, sphere=np.int32, subset=np.int8)
    project.table(job, "picks").write({k: np.asarray(pick[k])[order].astype(dt.get(k, np.float32))
                                       for k in PICK_COLUMNS}, S.ts[order].astype(np.int32))
    tp.ts_set.save(job)
    from .tomo_extract import job_lock, relion_refusal, series_export_note
    refused = relion_refusal(S.extract_job)
    with job_lock(S.extract_job, "export", exclusive=True):  # (this job's relion/ changes only outside an export)
        if S.extract_job.params.get("layout", "relion") == "series" or refused:
            # no RELION star naming per-particle stacks that do not exist (the export writes both: export_relion), nor
            # one RELION would misread
            shutil.rmtree(os.path.join(job.path, "relion"), ignore_errors=True)
            return dict(note=refused or series_export_note(project, S.extract_job))
        try:
            return write_relion(project, job, S, ang, o, used=cols["used"], log=log)
        except Exception as e:                                   # noqa: BLE001 - RELION files are a convenience
            log(f"[tomo 3d] relion/particles.star not written: {e!r}")
            return dict(error=repr(e))


def write_relion(project, job, S: TomoSet, ang: np.ndarray, o: np.ndarray, used: np.ndarray | None = None,
                 log=print) -> dict:
    """relion/particles.star: the extraction's RELION 5 particles (its stacks) with the refined angles, origins and
    half sets - only the used ones (poses used, as picks/ keep: drop_frac and duplicates leave the others out); motion.star (tomo_trajectory.write_refinement: the extraction's
    trajectories + this job's per-image shifts); tomograms.star copied; optimisation_set.star pointing at them.
    Returns a summary (particles, left_out, motion file, note)."""
    from .star import read_star
    used = np.ones(S.n, bool) if used is None else np.asarray(used, bool)
    src = os.path.join(S.extract_job.path, "relion")
    d = read_star(os.path.join(src, "particles.star"))
    df = d["particles"]
    names = {f"{S.tp.ts_set.series[int(t)]['name']}/{int(nr)}": i
             for i, (t, nr) in enumerate(zip(S.ts, np.asarray(S.tp.particles["number"])[S.index]))}
    k = np.array([names.get(str(v), -1) for v in df["rlnTomoParticleName"]])
    ok = k >= 0
    found = np.zeros(S.n, bool)
    found[k[ok]] = True
    absent = int((used & ~found).sum())          # (used here, not in the extraction's star: relion_placed left them out)
    ok[ok] = used[k[ok]]
    df = df[ok].copy()
    k = k[ok]
    for c, v in (("rlnAngleRot", ang[k, 0]), ("rlnAngleTilt", ang[k, 1]), ("rlnAnglePsi", ang[k, 2]),
                 ("rlnOriginXAngst", o[k, 0]), ("rlnOriginYAngst", o[k, 1]), ("rlnOriginZAngst", o[k, 2]),
                 ("rlnRandomSubset", S.half.numpy()[k] + 1)):
        df[c] = v
    return _finish_relion(project, job, src, d, df, np.asarray(S.tp.particles["uid"])[S.index][k], np.asarray(S.ts)[k],
                          S.tp.ts_set, int((~used).sum()), bool((S.ishift != 0).any()), log, absent)


def _finish_relion(project, job, src, d, df, uids, ts_of, ts_set, left_out: int, ishift_any: bool, log,
                   absent: int = 0) -> dict:
    """The pose job's relion/ from its rows of the extraction's particles star (df, posed): particles.star,
    tomograms.star (+ tilt_series/) copied from the extraction's export src, motion.star, optimisation_set.star.
    absent: particles this job used that the extraction's star does not hold (their tomogram size was not known:
    tomo_pick.relion_placed) - counted in the result's not_in_export and its warning, not in left_out."""
    import shutil
    from .star import write_star
    from .tomo_pick import pairs
    folder = os.path.join(job.path, "relion")
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, "particles.star")
    write_star(p, dict(d, particles=df))
    # its own tilt-series STAR files (copies of the extraction export's) and its own tomograms.star naming them: an
    # extraction run or export later cannot change what this job's RELION files point at (absolute paths, as every
    # path in these files: RELION reads them from wherever it runs)
    from .star import read_star
    if os.path.isdir(os.path.join(src, "tilt_series")):
        shutil.copytree(os.path.join(src, "tilt_series"), os.path.join(folder, "tilt_series"), dirs_exist_ok=True)
    tb = read_star(os.path.join(src, "tomograms.star"))
    g = tb["global"].copy()
    if "rlnTomoTiltSeriesStarFile" in g:
        g["rlnTomoTiltSeriesStarFile"] = [os.path.join(os.path.abspath(folder), "tilt_series", os.path.basename(str(x)))
                                          for x in g["rlnTomoTiltSeriesStarFile"]]
    write_star(os.path.join(folder, "tomograms.star"), dict(tb, **{"global": g}))
    opt = dict(rlnTomoParticlesFile=os.path.abspath(p),
               rlnTomoTomogramsFile=os.path.join(os.path.abspath(folder), "tomograms.star"))
    from .tomo_trajectory import write_refinement      # the extraction's trajectories + this job's local shifts
    motion = write_refinement(project, job, folder, src, list(df["rlnTomoParticleName"].astype(str)),
                              np.asarray(uids), np.asarray(ts_of), ts_set)
    if motion:
        opt["rlnTomoTrajectoriesFile"] = os.path.abspath(motion)
    write_star(os.path.join(folder, "optimisation_set.star"), {"optimisation_set": pairs(opt)})
    out = dict(particles=int(len(df)), left_out=int(left_out), motion=project.rel(motion) if motion else None)
    if absent:
        out["not_in_export"] = int(absent)
        out["warning"] = (f"{absent:,} particle{'s' if absent != 1 else ''} of this job are not in relion/particles.star: "
                          "the extraction's RELION export left them out (the size of their tomograms is not known). "
                          "Reconstruct a tomogram of those tilt series and extract again to export them")
        log(f"[{job.name}] warning: {out['warning']}")
    if motion and ishift_any:
        out["note"] = ("relion/motion.star holds this job's per-image shifts; the particle stacks it names were cut "
                       "without them: re-extract (relion_tomo_subtomo with relion/optimisation_set.star, or a "
                       "TomoExtract from this job) before a refinement that reads the stacks")
        log(f"[tomo 3d] {out['note']}")
    return out


def _relion_from_poses(project, job, tp, log) -> str:
    """The pose job's relion/ from its saved poses (poses/: the RELION angles and origins as saved, never through a
    rotation matrix - (0, 180, 0) stays so), joined by particle uid within each series to the extraction's particles
    star just written from the snapshot tp (export_relion holds its stacks and tables meanwhile): exactly the used
    particles."""
    from .star import read_star
    q = project.table(job, "poses").read()
    src = os.path.join(tp.job.path, "relion")
    d = read_star(os.path.join(src, "particles.star"))
    df = d["particles"]
    # keyed by (series name, uid): the pose job's series index (its own tilt-series set) need not be the extraction's
    from .tomo_io import TiltSeriesSet
    own = [x["name"] for x in TiltSeriesSet.load(project, job).series]
    ex_names = [x["name"] for x in tp.ts_set.series]
    uid_of = {f"{ex_names[int(t)]}/{int(n)}": (ex_names[int(t)], int(u))
              for t, n, u in zip(tp.particles["ts"], tp.particles["number"], tp.particles["uid"])}
    used = np.asarray(q["used"], bool) if "used" in q else np.ones(len(q["uid"]), bool)
    pose = {(own[int(t)], int(u)): i for i, (t, u) in enumerate(zip(q["movie"], q["uid"])) if used[i]}
    rows = [pose.get(uid_of.get(str(nm), ("", -1)), -1) for nm in df["rlnTomoParticleName"]]
    rows = np.asarray(rows, np.int64)
    keep = rows >= 0
    absent = int(len(pose) - len(set(rows[keep].tolist())))    # (used poses the extraction's star does not hold)
    df = df[keep].copy()
    r = rows[keep]
    for c, k in (("rlnAngleRot", "rot"), ("rlnAngleTilt", "tilt"), ("rlnAnglePsi", "psi"),
                 ("rlnOriginXAngst", "origin_x_a"), ("rlnOriginYAngst", "origin_y_a"),
                 ("rlnOriginZAngst", "origin_z_a")):
        df[c] = np.asarray(q[k], np.float64)[r]
    df["rlnRandomSubset"] = np.asarray(q["half"], np.int64)[r] + 1
    ex_index = {nm: t for t, nm in enumerate(ex_names)}
    keys = [(ex_index[uid_of[str(nm)][0]], uid_of[str(nm)][1]) for nm in df["rlnTomoParticleName"]]
    ish = os.path.isdir(os.path.join(job.path, "ishifts"))
    _finish_relion(project, job, src, d, df, [u for _, u in keys], [t for t, _ in keys], tp.ts_set,
                   int(len(q["uid"]) - used.sum()), ish, log, absent)
    return os.path.join(job.path, "relion", "particles.star")


def export_relion(project, job, log=print, notes: list | None = None) -> str:
    """RELION 5 files of a TomoRefine3D / TomoReconstructParticle job (relion/particles.star with its saved poses,
    tomograms.star, motion.star, optimisation_set.star). The extraction's export first (its per-particle stacks after
    the disk check: tomo_extract.NoRoom), then - its stacks and tables still held, one snapshot - this job's star from
    poses/, joined by particle uid. Refused (ValueError) when RELION 5 would misread the stacks. Returns particles.star's
    path."""
    from . import tomo_extract as te
    job = project.job(job)
    ex = extraction_of(project, job)
    why = te.relion_refusal(ex)
    if why:
        raise ValueError(why)
    return te.export_relion(project, ex, log, then=lambda tp: _relion_from_poses(project, job, tp, log), notes=notes)
