# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The report of a 3D refinement: FSC in a sphere, the fit-sign and contrast warnings, FSC sets, refinement_report.
Moved from jobs.py; celeris.jobs re-exports every name.
"""
from __future__ import annotations

from concurrent.futures import Executor, Future
import json
import math
import os

import numpy as np
import torch


SCALE_FIT_N = 500       # particles a scale fit draws by default (_scale_to_data, search_scale)


def _scale_to_data(clf, idx, A, t, vol: torch.Tensor, b: int, res_a: float, n: int | None = None,
                   k_lo: float = 2.0) -> float:
    """Least-squares scale of the map's CTF-modulated projections to particles at their poses (frequencies from shell
    k_lo up to res_a; 0 when that band holds no frequency): a map from another box or pixel size has other intensity
    units than these particles. n: particles drawn from idx (all of them when idx has no more; default SCALE_FIT_N)."""
    n = SCALE_FIT_N if n is None else int(n)
    from .abinitio import Volume, _to_box
    from .engine import TWO_PI, ctf_2d, freqs
    dev, box_a = clf.dev, clf.box_a
    # on the smallest box that holds the band (the data are cropped alike): a pad-2 volume at box 512 is 8.6 GB
    b = min(b, int(math.ceil(2 * box_a / res_a / 2)) * 2 + 8)
    v = Volume(b, dev)
    # cropped in the units of the particle spectra (class3d.rebox): projections at this box equal the full box's, so
    # the scale fitted here is the map's scale at any box (with the voxel values kept, x (b / b0)^3, the fit came out
    # b0 / b too large and every Refine3D / Class3D / Subtract start from another job's map began that much too
    # strong: ~4x at box 256 fitted at 10 A)
    v.set_real(_to_box(vol.to(dev), b, dev) * (b / vol.shape[0]) ** 2)
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= k_lo) & (kr <= box_a / res_a)
    fyb, fxb = fy[:, None].expand_as(kr)[band], fx[None, :].expand_as(kr)[band]
    sel = torch.randperm(len(idx), generator=torch.Generator().manual_seed(0))[:n]
    j = idx[sel]
    x = clf._fetch(j, dev, b)[:, band]
    ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy, fx, box_a)[:, band]
    tt = t[sel].to(dev)
    P = v.project(A[sel].to(dev), band) * ctf * torch.exp(-1j * TWO_PI / box_a * (fxb * tt[:, 0, None] + fyb * tt[:, 1, None]))
    from .abinitio import half_plane_scale, half_plane_weight
    return float(half_plane_scale(x.reshape(-1), P.reshape(-1), half_plane_weight(fx, band).repeat(len(x))))


def search_scale(clf, idx, A, t, vol: torch.Tensor, b: int, res_a: float, last: float, failed: list,
                 n: int | None = None, signed: bool = False, k_lo: float = 1.0) -> float:
    """|_scale_to_data| for a start without poses, on the shells a global search at res_a reads (shell 1 on, as
    abinitio.global_search's band; _scale_to_data's own band starts at shell 2, which a search at res_a >= half the
    box does not reach: no frequency, scale 0 - every reference zeroed). A fit that gives no positive finite scale
    returns last (the previous fit's, or 1 for the first) and is appended to failed: never a zero reference.
    signed: the fit's own sign kept (a start at known poses, HeteroRefine's: a negative fit inverts the map); then a
    fit of 0 or not finite falls back. k_lo: the first band's low shell; 2 (_scale_to_data's own band, Refine3D's start
    from a map) is fitted again from shell 1 when it holds no frequency, as refinecore.scale_start does. Fitting every
    Refine3D start from shell 1 moved runs that never had an empty band: a held-out refinement (EMPIAR-10309, 30 A
    start, defaults) took another path from its first iteration (per-particle scale 5 / 95 % 0.72 / 1.39 -> 0.71 /
    1.37) and its map-model FSC fell (band 5.14 - 4.11 A 0.267 / 0.273 / 0.265 -> 0.226 / 0.255 / 0.251, seeds 1-3)."""
    for lo in ((float(k_lo), 1.0) if float(k_lo) > 1.0 else (1.0,)):
        sc = _scale_to_data(clf, idx, A, t, vol, b, res_a, n=n, k_lo=lo)
        sc = sc if signed else abs(sc)
        if math.isfinite(sc) and sc != 0 and (signed or sc > 0):
            return sc
    failed.append(sc)
    return last


def search_scale_note(failed: list, n_fits: int, box_a: float, res_a: float, scale: float) -> str | None:
    """The log line when search_scale fits gave no positive scale, else None."""
    if not failed:
        return None
    return (f"{len(failed)} of {n_fits} scale fits of the start map gave no positive scale ({box_a / res_a:.2f} shells "
            f"to {res_a:.0f} A in a {box_a:.0f} A box): scale {scale:.4g} kept"
            + (" (1: the map as it is)" if len(failed) == n_fits else ""))


_SET_KEYS = ("corrected", "tight", "loose", "spherical", "unmasked", "randomised", "masked", "sphere_masked")


def sphere_fsc(h1: torch.Tensor, h2: torch.Tensor, diameter_a: float, apix: float) -> torch.Tensor:
    """FSC of two half maps in a soft sphere (the report's "soft sphere" curve): abinitio.fsc_sphere (1.2 x the particle
    radius), corrected by phase randomisation. Not the uncorrected sphere at the particle's radius,
    whose edge across density correlates the halves by itself (8 A
    data read 5.2 A). The refinement's own last FSC is not this curve: with a solvent mask (mask auto / static / a
    job) it is the corrected solvent-masked FSC, and was drawn under this name."""
    from . import abinitio as ab
    b = int(h1.shape[-1])
    return ab.corrected_masked_fsc(h1, h2, ab.fsc_sphere(b, diameter_a, apix, h1.device))


def sphere_resolution(curve, box_a: float) -> float:
    """The summary's resolution_sphere_a: the 0.143 resolution of the job's soft-sphere curve (sphere_fsc: corrected by
    phase randomisation, 1.2 x the particle radius). Reconstruct, Sieve and SubParticles reported under this name the
    UNCORRECTED FSC in a sphere at the particle radius - the control their automatic mask is made at,
    which reads noisy maps too fine (a 96^3 phantom filling its sphere, signal to 8 A, noise sd 3, three
    seeds: 21.3 / 14.8 / 14.8 A against 24.0 / 19.2 / 24.0 A corrected; signal to 6 A, noise 2: 10.1 / 9.6 / 10.7
    against 19.2 / 14.8 / 11.3 A; equal within a shell at high signal) - and Sieve the full set's for the kept set."""
    from .maputil import resolution_from_fsc
    return float(resolution_from_fsc(curve, box_a))


NEGATIVE_FIT_WARNING = ("the map fits the particles only with its sign reversed ({how}): the particle images (or the "
                        "map) have the protein dark. Every map Celeris makes has white protein; check the 2D classes "
                        "and import the particles again with invert set the other way (ImportParticles invert), or "
                        "extract them again with the right dark setting")


def fit_sign_warning(clf, idx, A, t, vol, b: int, res_a: float, log=print, what: str = "the start map") -> str | None:
    """The warning (NEGATIVE_FIT_WARNING) when a map's least-squares scale to the particles at their poses
    (_scale_to_data, 500 particles, frequencies to res_a) is negative: with white protein in the map, the images have it
    dark - whatever the map's own sign reads (a refinement or an ab initio map from dark images can come out white,
    AAV2 imported dark: 0.000 - 0.503 negative share). None when it fits with a positive scale or cannot be measured."""
    try:
        sc = _scale_to_data(clf, idx, A, t, vol, b, res_a)
    except Exception as e:                       # noqa: BLE001 - a diagnostic only
        log(f"[contrast] {what}'s scale to the particles not measured ({e!r})")
        return None
    if not sc < 0:
        return None
    w = NEGATIVE_FIT_WARNING.format(how=f"least-squares scale of {what} to the particles at their poses {sc:.3g}")
    log(f"[contrast] warning: {w}")
    return w


def contrast_warnings(maps, apix: float, out: dict | None = None, labels=None, log=print) -> list[str]:
    """The warning (maputil.DARK_MAP_WARNING) when a job's map - or any class map - has its strongest density negative:
    the particles went in with the protein dark. maps: per model / class a map, a pair of half maps (their average is
    checked), or None. out: gets `contrast` = dict(negative_share, dark) (per class with labels: a list). Never raises
    (a failed check is logged and says nothing)."""
    from .maputil import DARK_MAP_WARNING, map_contrast
    res, warns = [], []
    for i, m in enumerate(maps or []):
        if m is None:
            res.append(None)
            continue
        try:
            c = map_contrast(tuple(m) if isinstance(m, (tuple, list)) else m, apix)
        except Exception as e:                       # noqa: BLE001 - a diagnostic: the job's results stand
            log(f"[contrast] map {i + 1}: not checked ({e!r})")
            res.append(None)
            continue
        res.append(c)
        if c["dark"]:
            w = DARK_MAP_WARNING.format(share=c["negative_share"])
            warns.append(f"{labels[i]}: {w}" if labels else w)
            log(f"[contrast] warning: {warns[-1]}")
    if out is not None and res:
        out["contrast"] = res if (labels or len(res) > 1) else res[0]
    return warns


def _unmasked_views(out_, maps: list, classes: bool, nomask=None, masks=None) -> tuple[list, bool]:
    """The maps before the solvent mask for a refinement's map views, per model / class: nomask[i] when given, else
    the <pre>map_nomask.mrc the job wrote beside them (pre classNN_ with classes; same box as maps[i]), else maps[i]
    as given (the map as written). A file lying exactly in masks[i] (plots3d.masked_already: older jobs
    wrote map_nomask.mrc as the map x the mask) counts as the map as written; a nomask the caller passed is never
    tested (a particle sphere can coincide with the fallback sphere mask, a helical cylinder with its mask). Host
    float32 arrays, and whether every non-empty map is a map before masking
    (False: the figure's heading says the map is shown as written - not the unfiltered half maps' average, which
    would be noisier than any map the job wrote)."""
    from . import plots3d
    from .maputil import read_mrc

    def host(x):
        return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, np.float32)
    out, known = [], True
    for i, m in enumerate(maps):
        shape = tuple(np.shape(m))
        if nomask is not None and i < len(nomask) and nomask[i] is not None:
            out.append(host(nomask[i]))
            continue
        p = out_(f"class{i + 1:02d}_map_nomask.mrc" if classes else "map_nomask.mrc")
        if os.path.exists(p):
            try:
                v, _ = read_mrc(p)
                if tuple(v.shape) == shape:
                    v = np.asarray(v, np.float32)
                    mk = masks[i] if masks is not None and i < len(masks) else None
                    if mk is not None and plots3d.masked_already(v, mk):
                        known = False                # (an older job's map_nomask.mrc: the map x its mask)
                    out.append(v)
                    continue
            except Exception:                                # noqa: BLE001 - the views fall back to the map given
                pass
        h = host(m)
        known = known and not h.any()                       # (an empty class's zeros say nothing either way)
        out.append(h)
    return out, known


def fsc_set_curves(path: str) -> tuple:
    """(curves by name, [(label, curve)], styles) of an FSC-set file (fscset.report_halves' fsc.json) for the fsc.png
    figure (plots3d.fsc_figure): the set's curves and the secondary ones refinements add (regularised halves, the last
    iteration's mask, a helical refinement's mask). refinement_report draws a job's figure with it, refreshdiag an
    older job's again."""
    from . import plotstyle
    with open(path, encoding="utf-8") as f:
        cv = {k: np.array([np.nan if x is None else x for x in v], float) for k, v in json.load(f)["curves"].items()}
    # web/charts.json: the live card's curves, names and styles. The figure draws what the card shows and what it keeps a
    # click away in its legend (phase randomisation only, spherical), not a description's "figure": false (randomised) or the mask
    # core / edge shell (fscset.mask_edge_check's figure). FSC bridge rule 2 (corrected_masked beside it): the
    # reported curve is the unmasked FSC, named so.
    rows = [r for r in plotstyle.chart("fsc")["curves"]
            if r["show"] in ("yes", "legend") and r.get("figure", True) and r["key"] in cv]
    name = lambda r: r["label_fallback"] if r["key"] == "corrected" and "corrected_masked" in cv else r["label"]
    return cv, [(name(r), cv[r["key"]]) for r in rows], [
        (r["colour"], plotstyle.DASHES[r["dash"]], True, r["width"]) for r in rows]     # (tokens: plots3d._fsc_axes)


def refinement_report(job, tag: str, sym: str, box_a: float, apix: float, A_start, A, t, fit, used, history,
                      fsc: dict, resolution_a: float, maps: list, masks: list, cls=None, class_labels=None,
                      class_res=None, searched: bool = False, halves=None, corrected=None,
                      diameter_a: float | None = None, device=None,
                      log=print, directional: bool = True, limit_tilt=0.0, helical: bool = False,
                      moved_sym: str | None = None, nomask=None, view_masks=None, fit_carried: bool = False,
                      class_post=None) -> dict:
    """Diagnostics every 3D refinement writes (Refine3D, HeteroRefine, LocalRefine): FSC curves (fsc.png + fsc.json /
    .star / .xml), angular distribution (views.png + views.json, angdist.bild for ChimeraX; per class with classes),
    progress per iteration (progress.png), per-particle fit / shift / orientation change (particles.png), map
    projections and sections with the mask's outline: map_views.png the map NOT masked, map_views_masked.png the map
    x the mask (plots3d.map_views_pair / class_summary_pair; the map before masking per model: nomask[i], else the
    <pre>map_nomask.mrc the job wrote, else maps[i] as written - _unmasked_views; the mask:
    view_masks[i], else masks[i]). job: a Job (files go to job.out(...)) or a folder.
    halves: per model / class (h1, h2) unfiltered half maps (None for an empty class), the masks being their tight
    masks: then the FSC set (fscset.py: corrected, tight, loose, spherical, unmasked; fsc.json, or classNN_fsc.json
    per class) and the directional FSC (fsc_directional.*: sphericity, cFAR) are written from them; corrected: the
    job's own corrected curve (one, or one per class) instead of computing it again; diameter_a: the soft sphere's;
    helical: helical maps (fscset.fsc_set: the unmasked curve with the box's z faces tapered).
    Returns the summary entries (SCF, coverage, warnings, history; with halves resolution_spherical / loose /
    tight_a, fsc_set and directional_fsc, or class_fsc per class)."""
    out_ = job.out if hasattr(job, "out") else (lambda n: os.path.join(job, n))
    from . import diagnostics as dg
    from . import fscset
    from . import plots3d
    from .abinitio import matrix_to_euler, report_draws
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from . import gpu

    poses = A.cpu()
    rot, tilt, _ = (x.numpy() for x in matrix_to_euler(poses))
    stats = dg.angular_stats(poses, sym)
    # Symmetry-equivalent orientations count as the same pose.
    moved = dg.orientation_change(A_start.cpu(), poses, moved_sym or sym) if A_start is not None else None
    tt = t.cpu().numpy() if torch.is_tensor(t) else np.asarray(t)

    # Keep the original mask for the device diagnostics. The plots and
    # angular distribution share one host copy when they use the same mask.
    radius_mask = masks[0] if masks else None
    if torch.is_tensor(radius_mask) and gpu.is_gpu(radius_mask.device) and view_masks is None and len(masks) == 1:
        radius_mask = gpu.host_volume(radius_mask.detach()).numpy()
        view_masks = [radius_mask]

    def render_views(pool: Executor | None = None) -> Future | None:
        # Resolve paths and finish any device-to-host copies on the calling thread.
        vmasks = view_masks if view_masks is not None else masks
        vmasks = None if vmasks is None else [None if m is None else
                                              (m.detach().cpu().numpy() if torch.is_tensor(m) else np.asarray(m))
                                              for m in vmasks]
        unm, known = _unmasked_views(out_, maps, cls is not None, nomask, vmasks)
        sph = 0.5 * diameter_a / apix if diameter_a else None
        path = out_("map_views.png")
        views_path, particles_path = out_("views.png"), out_("particles.png")
        progress_path = out_("progress.png") if history else None
        scores, active = np.asarray(fit), np.asarray(used, bool)

        def draw() -> None:
            plots3d.views_figure(views_path, rot, tilt, tag, stats, limit_tilt=limit_tilt, sym=sym)
            if progress_path:
                plots3d.refine_history_figure(progress_path, history, tag, classes=cls is not None)
            plots3d.particle_stats_figure(particles_path, scores, active, tt, moved, tag, carried=fit_carried)
            if cls is None:
                plots3d.map_views_pair(path, unm, ["map"], tag, vmasks, sphere_px=sph, known=known)
            else:
                populations = [int((cls == i).sum()) for i in range(len(maps))]
                plots3d.class_summary_pair(path, unm, class_labels, populations, class_res, tag, vmasks,
                                           sphere_px=sph, known=known)

        return pool.submit(draw) if pool is not None else draw()

    overlap = False
    fsc_np = {k: (v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v)) for k, v in fsc.items()}
    set_out, set_warn = {}, []
    if halves is not None and cls is None and halves[0] is not None:     # one model: the whole set in fsc.json
        h1, h2 = halves[0]
        cc = corrected[0] if isinstance(corrected, (list, tuple)) else corrected
        # The host map views and the single-model FSC use independent outputs.
        # The themed plot lock serializes drawing with any directional FSC figure.
        overlap = (torch.is_tensor(h1) and gpu.is_gpu(h1.device) and nomask is not None
                   and len(nomask) > 0 and nomask[0] is not None)
        with ThreadPoolExecutor(1, thread_name_prefix="map-views") if overlap else nullcontext() as pool:
            if overlap:
                views = render_views(pool)
            with report_draws(h1):
                rep = fscset.report_halves(out_, "", h1, h2, masks[0], apix, tag, diameter_a, corrected=cc,
                                           resolution_a=resolution_a, device=device, directional=directional,
                                           extra_curves={k: v for k, v in fsc_np.items() if k not in _SET_KEYS},
                                           helical=helical, log=log)
            if overlap:
                views.result()
        set_warn = rep.pop("warnings", [])
        # resolution_unmasked_a / the corrected one are the caller's own summary keys (also in fsc_set)
        set_out = {k: v for k, v in rep.items() if k not in ("resolution_unmasked_a", "resolution_corrected_a")}
        cv, curves, styles = fsc_set_curves(out_("fsc.json"))
    else:
        dg.write_fsc(out_("fsc.json")[:-5], fsc_np, box_a, resolution_a=round(resolution_a, 3), title=tag)
        curves = [(lab, fsc_np[k]) for k, lab in (("corrected", "solvent mask, corrected"),
                                                  ("sphere_masked", "soft sphere"), ("unmasked", "no mask"))
                  if k in fsc_np]
        styles = None
    if cls is not None:
        curves = [(class_labels[i], fsc_np[f"class{i + 1}"]) for i in range(len(class_labels)) if f"class{i + 1}" in fsc_np]
        styles = None
        if halves is not None:                                          # per class: classNN_fsc.json + 3DFSC
            per, guards_ = [], {}
            for i, hh in enumerate(halves):
                if hh is None:
                    continue
                cc = corrected[i] if isinstance(corrected, (list, tuple)) else None
                r_i = class_res[i] if class_res is not None and class_res[i] == class_res[i] else None
                rep = fscset.report_halves(out_, f"class{i + 1:02d}_", hh[0], hh[1], masks[i], apix,
                                           f"{tag} · {class_labels[i]}", diameter_a, corrected=cc, resolution_a=r_i,
                                           device=device, directional=directional, helical=helical, log=log)
                set_warn += [f"{class_labels[i]}: {w}" for w in rep.get("warnings", [])]
                per.append(dict(cls=i + 1, **fscset.class_numbers(rep)))
                if rep.get("fsc_guard"):
                    guards_[i + 1] = rep["fsc_guard"]
            set_out = dict(class_fsc=per, **(dict(fsc_guard_classes=guards_) if guards_ else {}))
    dg.write_views(out_("views.json"), rot, tilt, stats)
    radius = dg.particle_radius(radius_mask, apix, box_a)
    dg.write_angdist_bild(out_("angdist.bild"), rot, tilt, box_a, radius)
    warnings = list(stats["warnings"]) + set_warn
    from .plotstyle import report_figure
    report_figure(plots3d.fsc_figure, out_("fsc.png"), curves, box_a, apix, tag, styles=styles)
    out = dict(scf=stats["scf"], view_coverage=dict(occupied=stats["occupied"], top10_share=stats["top10_share"]))
    if cls is not None:
        groups, per = [], []
        for i, lab in enumerate(class_labels):
            sel = cls == i
            if sel.sum() >= 10:
                st = dg.angular_stats(poses[torch.as_tensor(sel)], sym)
                # (class_post (N, K): a particle counts in its class's map by its probability of that class - its pose
                # is the one refined in that class, so it is not drawn in the others')
                groups.append((lab, rot[sel], tilt[sel], st) if class_post is None or len(class_post) != len(cls) else
                              (lab, rot[sel], tilt[sel], st, np.asarray(class_post, np.float64)[sel, i]))
                dg.write_angdist_bild(out_(f"class{i + 1:02d}_angdist.bild"), rot[sel], tilt[sel], box_a, radius)
                per.append(dict(cls=i + 1, scf=st["scf"], occupied=st["occupied"]))
        plots3d.views_grid_figure(out_("views_classes.png"), groups, tag, sym=sym)
        out["class_views"] = per
    if history:
        out["history"] = history
    if moved is not None:
        out["orientation_change_deg_median"] = round(float(np.median(moved)), 2)
        out["orientation_change_over_10deg"] = round(float((moved > 10).mean()), 4)
        if (moved > 10).mean() > 0.3:
            warnings.append(f"{(moved > 10).mean() * 100:.0f}% of particles moved more than 10 degrees from their "
                            + ("starting orientation in the global search (with poses that already fit, turn it off: "
                               "global_search)" if searched else
                               "starting orientation: the start poses did not fit this map (global search may help)"))
    if not overlap:
        render_views()
    out.update(set_out)
    if diameter_a and not helical:
        out["envelope_a"] = float(diameter_a)         # the 3D sphere used for these maps, also for the dashboard
    # which rule the reported resolution follows (maputil.FSC_RULE) and the interpolated 0.143 crossing beside it
    from .maputil import FSC_RULE, FSC_RULE_TEXT, resolution_info
    cur = None
    if cls is None:
        cur = cv.get("corrected") if (halves is not None and halves[0] is not None) else fsc_np.get("corrected")
    if cur is not None and len(cur) > 2:
        out.update(resolution_info(cur, box_a))
    else:
        out.update(resolution_rule=FSC_RULE, resolution_rule_text=FSC_RULE_TEXT[FSC_RULE])
    # the sign of the strongest density, on the unmasked half-map average where there is one (a solvent mask made from
    # the positive density of a dark-protein map leaves the protein out: AAV2's masked map read 0.57, unmasked 1.00)
    chk = list(halves if halves is not None else maps)
    if cls is not None:     # a small class (or a decoy's junk) is mostly noise: its sign says nothing about the data,
        cl_ = np.asarray(cls)   # and inverted particles darken the large classes too
        few_ = max(20, 0.1 * len(cl_))
        chk = [None if int((cl_ == i).sum()) < few_ else m_ for i, m_ in enumerate(chk)]
    warnings += contrast_warnings(chk, apix, out, class_labels if cls is not None else None, log=log)
    del chk
    out["warnings"] = warnings
    d = os.path.dirname(out_("fsc.png"))
    out["figures"] = sorted(f for f in os.listdir(d) if f.endswith(".png") and ".light." not in f)
    return out
