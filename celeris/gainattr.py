# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Attribute gains to steps (job AttributeGains): which processing step improved a 3D map.

A chain of refinements with particle corrections between them - Refine3D -> CtfRefine -> Refine3D -> Polish -> Refine3D,
queued by hand or by a RefineChain job - ends with a better map, but the refinements' own numbers mix what each step
did with everything a refinement also changes (its mask, its poses, its reconstruction). This job takes the chain apart
at fixed poses. Each STATE is one set of particle images at one set of poses:

    corrections_first (the default): the starting images at the starting poses; then the images after each correction
        (CtfRefine, then the Polish on top of it) at the STARTING poses; then the final images at the final poses
        (the realignment);
    as_run: each correction at the poses it was fitted at, each refinement's realignment where it happened (a
        RefineChain's rounds; for one correction per refinement both orders are the same).

Every state is reconstructed the same way: the same particles (the uids every state has, each in the same half set in
every state), hard poses, the same working box, padding, symmetry and per-volume regulariser (Reconstruct's
back-projection, reconstruct.backproject, as particlecurve._Curve), one mask (the starting refinement's) and one
corrected masked FSC (abinitio.corrected_masked_fsc with the phase-randomisation shell of the first state, so the
correction cannot jump between states). A step's gain is the change between two consecutive states: in the mean FSC
over a top band (1.25 x the finest crossing to it) and a middle band (2 x to 1.25 x), in the interpolated 0.143
crossing, and, with an atomic model, in the map-model FSC (the model placed once on the first state's map, moved by a
sub-voxel shift onto each state's map).

Noise is measured, not assumed: the micrographs are dealt into `groups` groups and every state's maps are made again
without each group (delete-one-group jackknife; the group is taken out of the running sums with weight -1, as sieve.py
does). A step's standard error is the jackknife's of the paired difference (the same particles leave both states), added
in quadrature to the spread of the gain over `draws` seed sets of the phase randomisation. A step within
`z_noise` standard errors of zero is "within noise".

Gold standard: each particle is inserted only into the half its poses carry, in every state; a particle whose half
differs between two states' poses is left out of all of them (counted). The corrections themselves were fitted against
each particle's own half map (CtfRefine, Polish).

The states' gains add up exactly to the change from the first state to the last (they telescope). The refinements' own
half maps, measured in the same mask and bands, give the chain's own gain; the residual between the two is what the
refinements' reconstructions (marginalisation, their padding, Ewald correction, the masks they refined with) and the
pose-search noise add, and is reported beside the sum. Steps interact: the order changes how the total is split, so the
order is part of the result and is stated with it.

Measured (docs/wiki/attributegains.md "Measured"): beta-gal EMPIAR-10204 bgal24 (4,604 particles, D2,
3.58-2.86 A) CTF refinement +0.053 +- 0.008, polishing +0.029 +- 0.003, realignment +0.007 +- 0.003, sum +0.089 against
+0.100 for the refinements' own half maps; T20S EMPIAR-10025 (10,059, D7, 3.43-2.75 A) +0.171 +- 0.013,
+0.068 +- 0.006, +0.013 +- 0.005, sum +0.252 against +0.251. ~40 s of GPU per job on an RTX 5090 (4-5 states).

    j = attribute_gains_job(project, refine=final_refinement, start=None, model_job=None, s=AttributeGainsSettings())
    run_attribute_gains(project, j)
"""
from __future__ import annotations

import csv
import hashlib
import math
import os
import time
from dataclasses import dataclass, replace

import numpy as np
import torch

from . import pathmap
from .jobspec import params_of, settings_of
from .project import Job, Project, logged

THRESHOLD = 0.143
CORRECTIONS = ("CtfRefine", "Polish")
REFINEMENTS = ("Refine3D",)
STEP_NAMES = {"CtfRefine": "CTF refinement", "Polish": "polishing", "realign": "realignment"}
ORDERS = ("corrections_first", "as_run")
PLACE_MIN = 0.3                  # a model as given (or mirrored) is taken as placed when its mean FSC over 8 - 4.5 A
                                 # with the first state's map reaches this; else it is docked (voltools.align_maps)
HALF_CHANGED_WARN = 0.02         # share of particles whose half set differs between states above which it warns
INTERACT_NOTE = ("Steps interact: a correction changes what the next step can gain, so another order would split the "
                 "same total differently. The order is part of the result.")


@dataclass
class AttributeGainsSettings:
    order: str = "corrections_first"   # corrections_first: every correction at the starting poses, then the realignment
                                    # to the final poses; as_run: each correction at the poses it was fitted at, each
                                    # refinement's realignment where it happened (a RefineChain's rounds)
    mask: str = "start"             # the one mask of every FSC: "start" (the starting refinement's mask.mrc, else a mask
                                    # made from its half maps), a MaskCreate job or .mrc path, or "none" (the particle sphere)
    band_lo_a: float = 0.0          # the top band of the mean FSC: from this resolution (A; 0: 1.25 x the finest
                                    # interpolated 0.143 crossing among the states and the refinements' own maps) ...
    band_hi_a: float = 0.0          # ... to this one (0: that finest crossing). The middle band is 2 x to 1.25 x of it
    model: str = ""                 # an atomic model for the map-model FSC: a PDB id or a .pdb / .cif file (or the
                                    # model_job input); placed once on the first state's map
    groups: int = 8                 # micrograph groups of the jackknife (fewer micrographs: one group each)
    draws: int = 3                  # seed sets of the phase randomisation (4 draws each) the FSC gains are averaged over
    z_noise: float = 2.0            # a gain within this many standard errors of zero is "within noise"
    max_res_a: float = 0.0          # images and maps to Nyquist here (A); 0: 0.85 x the finest reported resolution of the
                                    # chain's refinements, never finer than the particles' Nyquist
    pad: int = 0                    # padding of the 3D spectra: 0 automatic (2 if the jackknife's four accumulators fit
                                    # the GPU, else 1), 1 or 2; the same for every state
    particle_scale: bool = True     # each state's poses carry per-particle contrast scales (Refine3D particle_scale): use them
    sym: str = ""                   # point group of every state's map (empty: the final refinement's); never applied unless the user states it
    diameter_a: float = 0.0         # particle diameter for the sphere (0: from the extraction)
    save_maps: bool = False         # also write every state's half maps (data/NNN/states/)
    seed: int = 0                   # the micrographs' assignment to jackknife groups
    gpus: str = "auto"              # GPUs: "auto" or a list like "0,2"
    scratch: str = "auto"           # copy the particle stacks to the scratch disk (scratch.py): auto, on, off


# ---------------------------------------------------------------------------------------------------- the chain
def _parse(ref):
    from .jobinputs import parse_ref
    return parse_ref(ref)[0]


def poses_behind(project: Project, rj: Job) -> Job | None:
    """The refinement whose poses a refinement started from: its poses input, followed through Reconstruct jobs (a
    RefineChain round's refinement starts at the Reconstruct made at the previous round's poses); None for a start
    without such a refinement (poses "none", an ab initio, an import)."""
    p = rj.params.get("poses")
    for _ in range(8):
        if p in (None, "", 0) or str(p).strip().lower() == "none":
            return None
        try:
            q = project.job(_parse(p))
        except (KeyError, ValueError):
            return None
        if q.type in REFINEMENTS:
            return q
        if q.type != "Reconstruct":
            return None
        p = q.params.get("poses")
    return None


def corrections_between(project: Project, images: Job, until: Job) -> list[Job] | None:
    """The CtfRefine / Polish jobs that lead from image job `until` to image job `images`, in the order they were made
    ([] when they are the same job); None when `images` does not come from `until` through such jobs (another
    extraction, a selection)."""
    out, j = [], images
    for _ in range(24):
        if j.id == until.id:
            return out[::-1]
        if j.type not in CORRECTIONS:
            return None
        out.append(j)
        j = images_before(project, j)
        if j is None:
            return None
    return None


def images_before(project: Project, c: Job) -> Job | None:
    """The image job a CtfRefine / Polish job corrected: its input particle job (input_job: CTF refinement of a
    correction's particles), its selection (select: a refinement of a Select - its particles param is the extraction
    the selection descends from), else its refinement's images (a Polish stores only the extraction), else its
    particles."""
    from .jobinputs import images_of
    p = c.params or {}
    for k in ("input_job", "select"):
        if p.get(k) not in (None, "", 0):
            return project.job(_parse(p[k]))
    if p.get("refine") not in (None, "", 0):
        try:
            return images_of(project, project.job(_parse(p["refine"])))
        except (KeyError, ValueError):
            pass
    return project.job(_parse(p["particles"])) if p.get("particles") not in (None, "", 0) else None


def find_chain(project: Project, final: Job, start: Job | None = None) -> list[tuple]:
    """The refinements behind `final` on the same particles: [(previous refinement, [corrections], refinement), ...]
    from the first to the last. It follows each refinement's poses back (poses_behind) as long as its images come from the
    previous refinement's images through CtfRefine / Polish jobs only. Without `start`, realignments before the first
    correction are left out (the chain starts at the last refinement before the first correction); with it, the chain
    must reach it."""
    from .jobinputs import images_of
    if final.type not in REFINEMENTS:
        raise ValueError(f"{final.name} is a {final.type}: the chain ends with a 3D refinement (Refine3D)")
    out, rj = [], final
    for _ in range(64):
        prev = poses_behind(project, rj)
        if prev is None:
            break
        cs = corrections_between(project, images_of(project, rj), images_of(project, prev))
        if cs is None:
            break
        out.append((prev, cs, rj))
        if start is not None and prev.id == start.id:
            break
        rj = prev
    out.reverse()
    if start is not None:
        if not out or out[0][0].id != start.id:
            raise ValueError(f"{start.name} is not behind {final.name} through refinements, CTF refinements and polishing "
                             f"of the same particles (each refinement's poses from the one before, its images from the "
                             f"one before's images through CtfRefine / Polish jobs)")
        return out
    while out and not out[0][1]:
        out.pop(0)
    if not out:
        raise ValueError(f"no CTF refinement or polishing behind {final.name} on its particles: name the refinement to "
                         f"start from (start) to measure realignments alone")
    return out


def refine_problem(project: Project, j: Job) -> str | None:
    """Why refinement j cannot end a chain whatever the start, or None: no refinement behind it on the same particles
    (its poses from no refinement, or its images not the previous refinement's through CtfRefine / Polish jobs). The
    chooser and make ask the same question (jobinputs.STATE_CHECKS)."""
    from .jobinputs import images_of
    prev = poses_behind(project, j)
    try:
        cs = corrections_between(project, images_of(project, j), images_of(project, prev)) if prev else None
    except (KeyError, ValueError):
        cs = None
    if cs is None:
        return (f"no refinement behind {j.name} on its particles (its poses from a refinement, its images from that "
                f"refinement's through CtfRefine / Polish jobs): choose the last refinement of a chain")
    return None


def start_problem(project: Project, j: Job) -> str | None:
    """Why refinement j cannot start a chain, or None: no refinement went on from its poses on the same particles
    (find_chain from any later refinement can never reach it)."""
    rows = project.jobs()
    for r in rows[rows["type"].isin(REFINEMENTS) & (rows["id"] > j.id)].itertuples():
        try:
            rj = project.job(int(r.id))
        except KeyError:
            continue
        if refine_problem(project, rj) is None and poses_behind(project, rj).id == j.id:
            return None
    return (f"no refinement went on from {j.name}'s poses on its particles (through CtfRefine / Polish jobs): the "
            f"start is a refinement behind the chain's last one")


def chain_states(project: Project, chain: list[tuple], order: str = "corrections_first") -> list[dict]:
    """The states of a chain in this order: dicts images (Job), poses (Job, a refinement) and step (None for the first:
    dict kind CtfRefine / Polish / realign, jobs (the job names it stands for), label)."""
    from .jobinputs import images_of
    if order not in ORDERS:
        raise ValueError(f"order {order!r}: one of {', '.join(ORDERS)}")
    r0 = chain[0][0]
    out = [dict(images=images_of(project, r0), poses=r0, step=None)]

    def add(images, poses, kind, jobs):
        names = [j.name for j in jobs]
        nums = ", ".join(f"{j.id:03d}" for j in jobs)
        out.append(dict(images=images, poses=poses,
                        step=dict(kind=kind, jobs=names, label=f"{STEP_NAMES[kind]} ({nums})")))
    if order == "as_run":
        for prev, cs, rj in chain:
            for c in cs:
                add(c, prev, c.type, [c])
            add(images_of(project, rj), rj, "realign", [rj])
    else:
        for _prev, cs, _rj in chain:
            for c in cs:
                add(c, r0, c.type, [c])
        final = chain[-1][2]
        add(images_of(project, final), final, "realign", [rj for _p, _c, rj in chain])
    return out


def order_text(states: list[dict], order: str) -> str:
    """The order of the steps in words, for the summary and the page."""
    r0 = states[0]["poses"].name
    if order == "as_run":
        return (f"as run: each correction at the poses it was fitted at, each refinement's realignment where it happened, "
                f"from {r0}")
    corr = [st["step"]["label"] for st in states[1:] if st["step"]["kind"] != "realign"]
    return (f"corrections first: {', then '.join(corr) or 'no correction'} at the poses of {r0}, then the realignment "
            f"to the poses of {states[-1]['poses'].name}")


# --------------------------------------------------------------------------------------------- the numbers (pure)
def band_shells(box_a: float, band, n_shells: int) -> tuple[int, int]:
    """The shells of a band (A, coarse end first), as RefineChain counts them."""
    lo = int(math.ceil(box_a / band[0]))
    hi = min(int(math.floor(box_a / band[1])), n_shells - 1)
    return lo, max(lo, hi)


def band_mean(f, box_a: float, band) -> float:
    f = np.asarray(f, np.float64)
    lo, hi = band_shells(box_a, band, len(f))
    return float(np.nanmean(f[lo:hi + 1]))


def crossing_a(f, box_a: float, thr: float = THRESHOLD) -> float:
    from .maputil import fsc_crossing
    return float(box_a / max(fsc_crossing(np.nan_to_num(np.asarray(f, np.float64)), thr), 1e-3))


def state_fsc(h1, h2, mask, k_r: int, seed: int = 0) -> np.ndarray:
    """A state's corrected masked FSC (numpy, NaN -> 0) as every curve of the job is measured: phases randomised from
    the one shell k_r, and never FSC bridge rule 2's unmasked fallback (bridge=False). The fallback is decided per call
    on a value near 0.143 right past k_r, which moves with the draw's seed, the state and the left-out group: with it
    the mean over the draws averaged masked and unmasked curves of the same half maps, and a step's gain or a
    jackknife difference could be the mask's (half maps whose draws 0 - 4000 came back unmasked and 5000 masked, band
    mean 0.14 against 0.38: tests/test_gainattr.py).
    Curves without a flagged dip are the same either way."""
    from . import abinitio as ab
    return ab.corrected_masked_fsc(h1, h2, mask, seed=seed, k_r=k_r, bridge=False).nan_to_num(0).cpu().numpy()


def jackknife_se(values) -> float:
    """Delete-one-group jackknife standard error of a statistic from its m leave-one-out values."""
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v)]
    m = len(v)
    if m < 2:
        return float("nan")
    return float(math.sqrt((m - 1) / m * float(((v - v.mean()) ** 2).sum())))


METRICS = ("top", "mid", "res_a", "res05_a", "mm_top", "mm_mid")
SE_FLOOR = 1e-12


def state_metrics(curves: dict, box_a: float, top, mid) -> dict:
    """One state's numbers from its curves: dict full (list of corrected FSC curves, one per draw), loo (leave-one-group-
    out curves, seed 0), mm / mm_loo (map-model FSC, optional). Values of the full maps (FSC averaged over the draws) and
    per metric the leave-out values and the per-draw values."""
    full = np.mean(np.asarray(curves["full"], np.float64), 0)
    out = dict(value={}, loo={}, draws={})

    def put(key, fn, cur, loo, draws=None):
        out["value"][key] = fn(cur)
        out["loo"][key] = [fn(c) for c in loo] if loo is not None else []
        out["draws"][key] = [fn(c) for c in draws] if draws is not None else []
    put("top", lambda c: band_mean(c, box_a, top), full, curves.get("loo"), curves["full"])
    put("mid", lambda c: band_mean(c, box_a, mid), full, curves.get("loo"), curves["full"])
    put("res_a", lambda c: crossing_a(c, box_a, THRESHOLD), full, curves.get("loo"), curves["full"])
    put("res05_a", lambda c: crossing_a(c, box_a, 0.5), full, curves.get("loo"), curves["full"])
    if curves.get("mm") is not None:
        mm = np.asarray(curves["mm"], np.float64)
        put("mm_top", lambda c: band_mean(c, box_a, top), mm, curves.get("mm_loo"))
        put("mm_mid", lambda c: band_mean(c, box_a, mid), mm, curves.get("mm_loo"))
    return out


def step_gain(a: dict, b: dict, key: str, z: float = 2.0) -> dict | None:
    """The change of one metric from state a to state b with its standard error: the jackknife of the paired leave-out
    differences, and (FSC metrics) the spread of the change over the phase-randomisation draws (its standard error of
    the mean), in quadrature. verdict: gain / loss / within noise (resolutions: finer / coarser / within noise)."""
    if key not in a["value"] or key not in b["value"]:
        return None
    g = float(b["value"][key] - a["value"][key])
    la, lb = a["loo"].get(key) or [], b["loo"].get(key) or []
    se_j = jackknife_se(np.asarray(lb) - np.asarray(la)) if len(la) == len(lb) and len(la) > 1 else float("nan")
    da, db = a["draws"].get(key) or [], b["draws"].get(key) or []
    se_d = float(np.std(np.asarray(db) - np.asarray(da), ddof=1) / math.sqrt(len(da))) if len(da) == len(db) and len(da) > 1 else 0.0
    se = math.sqrt((se_j if math.isfinite(se_j) else 0.0) ** 2 + se_d ** 2)
    se = se if se > SE_FLOOR else 0.0                # rounding only: no noise measured, never a verdict
    finer = key.startswith("res")
    if not (se > 0) or abs(g) < z * se:
        verdict = "within noise"
    elif (g < 0) if finer else (g > 0):
        verdict = "finer" if finer else "gain"
    else:
        verdict = "coarser" if finer else "loss"
    return dict(gain=g, se=se, se_jackknife=se_j if math.isfinite(se_j) else None, se_draws=se_d, z=g / se if se > 0 else None,
                verdict=verdict)


def attribution(metrics: list[dict], states: list[dict], own: dict | None = None, z: float = 2.0) -> dict:
    """Steps (state k-1 -> k for every metric), the total (first -> last state, = their sum), and, with the refinements'
    own maps (own: {"start": metrics, "final": metrics}, values only), the chain's own gain and its residual against the
    sum."""
    steps = []
    for k in range(1, len(states)):
        st = states[k]["step"]
        row = dict(k=k, kind=st["kind"], label=st["label"], jobs=st["jobs"])
        for key in METRICS:
            g = step_gain(metrics[k - 1], metrics[k], key, z)
            if g is not None:
                row[key] = g
        steps.append(row)
    total = {key: step_gain(metrics[0], metrics[-1], key, z) for key in METRICS if key in metrics[0]["value"]}
    total = {k: v for k, v in total.items() if v is not None}
    out = dict(steps=steps, total=total)
    if own:
        chain = {}
        for key in METRICS:
            a, b = own["start"]["value"].get(key), own["final"]["value"].get(key)
            if a is None or b is None or key not in total:
                continue
            g = float(b - a)
            res = g - total[key]["gain"]
            se = total[key]["se"]
            chain[key] = dict(gain=g, sum=total[key]["gain"], residual=res, se=se,
                              start_own_minus_fixed=float(a - metrics[0]["value"][key]),
                              final_own_minus_fixed=float(b - metrics[-1]["value"][key]),
                              verdict="within noise" if not (se > 0) or abs(res) < z * se else "differs")
        out["chain"] = chain
    return out


def _sig(g: dict, fmt: str = "+.3f") -> str:
    se = g.get("se")
    if not se:
        return f"{g['gain']:{fmt}}"
    if se < 0.0005:                                  # one significant digit, never "± 0.000"
        return f"{g['gain']:+.4f} ± {se:.1g}"
    return f"{g['gain']:{fmt}} ± {se:.3f}"


def sentence(att: dict, top, model: str = "") -> dict:
    """The result in words: per step its gain in the top band (within noise said so), the sum against the chain's own
    gain, and the same for the map-model FSC when there is a model."""
    band = f"{top[0]:g}-{top[1]:g} Å"

    def part(key, lead_tail):
        bits = []
        for s in att["steps"]:
            g = s.get(key)
            if not g:
                continue
            tail = {"within noise": " (within noise)", "loss": " (a loss)"}.get(g["verdict"], "")
            if not bits:
                name = s["label"][0].upper() + s["label"][1:]
                bits.append(f"{name} {lead_tail}{_sig(g)}{'' if lead_tail else ''}" + (f" in the mean FSC over {band}"
                                                                                       if lead_tail else "") + tail)
            else:
                bits.append(f"{s['label']} {_sig(g)}{tail}")
        return bits
    out = {}
    bits = part("top", "gained ")
    if bits:
        txt = "; ".join(bits) + "."
        tot = att["total"].get("top")
        ch = (att.get("chain") or {}).get("top")
        if tot:
            txt += f" Together {_sig(tot)} at fixed poses"
            if ch:
                txt += (f"; the refinements' own half maps gained {ch['gain']:+.3f} (residual {ch['residual']:+.3f}, "
                        f"{'within the noise of the sum' if ch['verdict'] == 'within noise' else 'beyond the noise of the sum'})")
            txt += "."
        out["half_maps"] = txt
    bits = part("mm_top", "")
    if bits:
        out["model"] = (f"Against the model{f' ({model})' if model else ''}, the map-model FSC over {band} changed by: "
                        + "; ".join(bits) + ".")
    return out


# -------------------------------------------------------------------------------------------------- the model
def _mirror(m, n: int, apix: float):
    """The model mirrored as voltools.flip_hand mirrors a map: z about voxel n // 2."""
    xyz = m.xyz.copy()
    xyz[:, 2] = 2 * (n // 2) * apix - xyz[:, 2]
    return replace(m, xyz=xyz)


def _mm_score(model, target, mask, apix: float, dev, band=(8.0, 4.5)) -> float:
    from . import abinitio as ab
    from .modelval import model_map
    n = target.shape[0]
    mm = model_map(model, n, apix, dev=dev).to(dev)
    f = ab.fsc_maps(target * mask, mm * mask).cpu().numpy()
    return band_mean(f, n * apix, band)


def shift_onto(model, target, mask, apix: float, dev, band=(8.0, 3.5)):
    """The model translated (sub-voxel) onto target: the peak of their band-passed, masked cross-correlation.
    Returns (model, shift in A, x y z)."""
    from .maputil import kgrid3
    from .modelval import model_map
    n = target.shape[0]
    mm = model_map(model, n, apix, dev=dev).to(dev)
    Ft, Fm = torch.fft.rfftn(target * mask), torch.fft.rfftn(mm * mask)
    k = kgrid3(n, dev) / (n * apix)
    C = torch.fft.irfftn(Ft * Fm.conj() * ((k >= 1 / band[0]) & (k <= 1 / band[1])), s=(n, n, n))
    i = int(torch.argmax(C))
    z, y, x = i // (n * n), (i // n) % n, i % n
    p = []
    for ax, v in zip((0, 1, 2), (z, y, x)):
        def at(off):
            q = [z, y, x]
            q[ax] = (v + off) % n
            return float(C[q[0], q[1], q[2]])
        c0, c1, c2 = at(-1), at(0), at(1)
        den = c0 - 2 * c1 + c2
        s = ((v + n // 2) % n) - n // 2
        p.append(s + (0.5 * (c0 - c2) / den if den else 0.0))
    shift = np.array([p[2], p[1], p[0]]) * apix
    return replace(model, xyz=model.xyz + shift), shift


def dock(model, target, mask, apix: float, dev, log=print):
    """The model placed in target's frame (origin 0) by voltools.align_maps (both hands) and a scale search about the box
    centre (scripts/denmod_eval.dock). Returns (model, info)."""
    from . import voltools
    from .modelval import model_map
    n = target.shape[0]
    c = model.xyz.mean(0)
    origin = c - (n // 2) * apix
    mm = model_map(model, n, apix, origin, dev=dev)
    al = voltools.align_maps(mm, target, apix, check_hand=True, res_a=6.0, log=log)
    R = al["R"].cpu().double().numpy()
    t = al["t_a"].cpu().double().numpy() / apix
    y = (model.xyz - origin) / apix - n // 2
    if al["flipped"]:
        y = y * np.array([1.0, 1.0, -1.0])
    x = y @ R + t
    best = None
    for sc in list(np.arange(0.97, 1.0301, 0.005)):
        xyz = (x * sc + n // 2) * apix
        v = _mm_score(replace(model, xyz=xyz), target, mask, apix, dev, band=(8.0, 3.5))
        if best is None or v > best[0]:
            best = (v, sc, xyz)
    for sc in np.arange(best[1] - 0.004, best[1] + 0.0041, 0.001):
        xyz = (x * sc + n // 2) * apix
        v = _mm_score(replace(model, xyz=xyz), target, mask, apix, dev, band=(8.0, 3.5))
        if v > best[0]:
            best = (v, sc, xyz)
    return replace(model, xyz=best[2]), dict(placed="docked", flipped=bool(al["flipped"]), scale=round(float(best[1]), 4),
                                             rotation_deg=round(float(al.get("angle_deg") or 0.0), 2))


def place_model(model, target, mask, apix: float, dev, log=print):
    """The model on target's grid: as given or mirrored when one of them already fits (a fit into a map of these
    particles), else docked. Returns (model, info with the score and how it was placed)."""
    n = target.shape[0]
    cands = [("as given", model), ("mirrored", _mirror(model, n, apix))]
    scored = [(_mm_score(m, target, mask, apix, dev), name, m) for name, m in cands]
    sc, name, m = max(scored, key=lambda x: x[0])
    if sc >= PLACE_MIN:
        info = dict(placed=name, flipped=name == "mirrored", scale=1.0)
    else:
        log(f"[gains] the model as given fits the first state's map at {sc:.3f} (mean FSC 8-4.5 A): docking it")
        m, info = dock(model, target, mask, apix, dev, log=log)
    m, sh = shift_onto(m, target, mask, apix, dev)
    info.update(score=round(_mm_score(m, target, mask, apix, dev), 4), shift_a=round(float(np.linalg.norm(sh)), 3))
    log(f"[gains] model {info['placed']}{', mirrored' if info.get('flipped') else ''}: mean FSC 8-4.5 A with the first "
        f"state's map {info['score']:.3f}")
    return m, info


# ------------------------------------------------------------------------------------------------------ the job
def attribute_gains_job(project: Project, refine, start, model_job, s: AttributeGainsSettings, label: str = "") -> Job:
    """refine: the last refinement of the chain; start: the refinement to start from (None: the last refinement before
    the first correction); model_job: a job holding an atomic model (or the model setting). The chain is found now, so
    a refinement it cannot take apart is refused before anything is queued."""
    from .jobs import mask_jobs
    rj = project.job(refine)
    sj = project.job(start) if start not in (None, "", 0) else None
    mj = project.job(model_job) if model_job not in (None, "", 0) else None
    if str(s.order) not in ORDERS:
        raise ValueError(f"order {s.order!r}: one of {', '.join(ORDERS)}")
    if int(s.groups) < 2:
        raise ValueError("groups: at least 2 (the jackknife needs groups to leave out)")
    if float(s.band_lo_a or 0) and float(s.band_hi_a or 0) and float(s.band_lo_a) <= float(s.band_hi_a):
        raise ValueError(f"band {s.band_lo_a} - {s.band_hi_a} A: the first value is the coarser end (larger)")
    ch = find_chain(project, rj, sj)
    ins = [rj] + ([sj] if sj else []) + ([mj] if mj else []) + mask_jobs(project, s.mask)
    ins = [j for i, j in enumerate(ins) if j.id not in [x.id for x in ins[:i]]]
    params = dict(params_of(s), refine=rj.id, start=sj.id if sj else None, model_job=mj.id if mj else None)
    tag = f"{ch[0][0].id:03d}to{rj.id:03d}"
    return project.new_job("AttributeGains", params, ins, label or tag)


def _resolution(project: Project, j: Job) -> float | None:
    s = project.summary_of(j) or {}
    v = s.get("resolution_interp_a") or s.get("resolution_a")
    return float(v) if isinstance(v, (int, float)) and v > 0 else None


def _pick_pad(b: int, dev) -> int:
    """2 when the jackknife's accumulators (two running sums, two leave-out copies, a solve) fit the GPU, else 1."""
    from .engine import gpu_free
    from . import gpu
    if not gpu.is_gpu(dev):
        return 2
    need = 5 * 6 * (2 * b) ** 3 + 2e9
    return 2 if need < 0.9 * gpu_free(dev) else 1


def _vol_like(curve, v):
    from . import abinitio as ab
    w = ab.Volume(curve.b, curve.dev, pad=curve.pad, ft=torch.zeros(0, device=curve.dev), grid_correct=curve.gc)
    w.acc, w._open = v.acc.clone(), v._open
    return w


def _solve_real(curve, vols) -> list:
    """Real half maps of accumulators that are not needed again (solved in place: symmetrised, regularised)."""
    from .reconstruct import solve_halves
    out = []
    for v in vols:
        if curve.resample:
            v.symmetrize(curve.ops)
        solve_halves([v])
        v.free_acc()
        out.append(v.real())
        v.ft = None
    return out


@logged
def run_attribute_gains(project: Project, job, log=print) -> dict:
    from . import abinitio as ab
    from .engine import release_cache
    from .jobs import _posed_particles, map_to_box, refinement_halves, session_3d
    from .particlecurve import _Curve
    from .progress import Steps
    job = project.job(job)
    s = settings_of(job, AttributeGainsSettings)
    t_start = time.perf_counter()
    final = project.job(job.params["refine"])
    start = project.job(job.params["start"]) if job.params.get("start") not in (None, "", 0) else None
    chain = find_chain(project, final, start)
    states = chain_states(project, chain, s.order)
    refs = [chain[0][0]] + [rj for _p, _c, rj in chain]
    otext = order_text(states, s.order)
    log(f"[gains] {len(states)} states, {otext}")
    for i, st in enumerate(states):
        log(f"[gains]   state {i}: images of {st['images'].name} at the poses of {st['poses'].name}"
            + (f" ({st['step']['label']})" if st["step"] else ""))
    warnings = []

    # every state's particles, halves and poses (tables only)
    meta = []
    for st in states:
        src, poses, t0, half, n_dup, dist, img = _posed_particles(project, job, st["images"], st["poses"], (), log,
                                                                  with_img=True)
        uid = src.parts["celUid"].to_numpy(np.int64)[img]
        if len(np.unique(uid)) != len(uid):
            raise ValueError(f"{st['poses'].name}: several pose rows per particle (symmetry-expanded poses): not taken")
        if half is None:
            raise ValueError(f"{st['poses'].name} carries no half sets: the states could not be compared gold-standard")
        meta.append(dict(src=src, poses=poses, t0=np.asarray(t0), half=np.asarray(half, np.int64), img=np.asarray(img),
                         uid=uid, n=len(uid), dup=int(n_dup)))
    common = meta[0]["uid"]
    for m in meta[1:]:
        common = np.intersect1d(common, m["uid"])
    halves = []
    for m in meta:
        o = np.argsort(m["uid"])
        sel = o[np.searchsorted(m["uid"][o], common)]
        m["sel"] = sel
        halves.append(m["half"][sel])
    halves = np.stack(halves)
    same = (halves == halves[0]).all(0)
    keep = common[same]
    n_half_changed = int((~same).sum())
    n_missing = int(max(m["n"] for m in meta) - len(common))
    if len(keep) < 40:
        raise ValueError(f"only {len(keep)} particles are in every state with the same half set")
    if n_half_changed > HALF_CHANGED_WARN * len(common):
        warnings.append(f"{n_half_changed:,} particles ({100 * n_half_changed / len(common):.1f} %) are in another half set in "
                        f"one of the states' poses: left out of every state (the halves of the chain's refinements were "
                        f"split again somewhere)")
    for m in meta:
        o = np.argsort(m["uid"])
        sel = o[np.searchsorted(m["uid"][o], keep)]
        for k in ("t0", "half", "img", "uid"):
            m[k] = m[k][sel]
        m["poses"] = {k: np.asarray(v)[sel] for k, v in m["poses"].items()}
    n = len(keep)
    half = meta[0]["half"]
    log(f"[gains] {n:,} particles in every state with the same half set ({int((half == 0).sum()):,} / "
        f"{int((half == 1).sum()):,}); {n_missing:,} not in every state, {n_half_changed:,} in another half in some state")

    # jackknife groups: whole micrographs
    mov = meta[0]["src"].parts["celMovie"].to_numpy(np.int64)[meta[0]["img"]] if "celMovie" in meta[0]["src"].parts \
        else np.zeros(n, np.int64)
    mics = np.unique(mov)
    rng = np.random.default_rng(int(s.seed) + 17)
    if len(mics) >= 2:
        m_groups = int(min(int(s.groups), len(mics)))
        gid = dict(zip(mics[rng.permutation(len(mics))].tolist(), [i % m_groups for i in range(len(mics))]))
        group = np.array([gid[int(v)] for v in mov], np.int64)
        group_by = "micrograph"
    else:
        m_groups = int(s.groups)
        group = rng.permutation(n) % m_groups
        group_by = "particle"
        warnings.append("one micrograph only: the jackknife groups are random particles, which ignores what particles "
                        "of one micrograph share")
    log(f"[gains] jackknife: {m_groups} groups of {group_by}s ({len(mics):,} micrographs)")

    # one working grid
    reported = [r for r in (_resolution(project, j) for j in refs) if r]
    max_res = float(s.max_res_a) or (0.85 * min(reported) if reported else 0.0)
    max_res = max(max_res, 2.0 * float(meta[0]["src"].apix))
    from .symalign import applied_sym, frame_moves, move_volume
    # A refinement whose symmetry check (weak or passed) or relaxation took its map and poses into a new frame
    # (frame_moves; [] for every other refinement): each state's poses, the starting mask and each refinement's half
    # maps are taken into the final refinement's frame by the moves made after them, in chain order.
    to_final = {final.id: []}
    for prev, _, child in reversed(chain):
        to_final[prev.id] = frame_moves(project.summary_of(child)) + to_final.get(child.id, [])
    sym = str(s.sym or applied_sym(project, final)).strip().upper()
    syms = {applied_sym(project, j) for j in refs}
    if any(float(j.params.get("helical_rise_a") or 0) > 0 for j in refs):
        warnings.append("helical refinements: every state is reconstructed with the point group only, without the screw "
                        "symmetry, so the resolutions here are coarser than the refinements' own (the steps' gains are "
                        "compared on the same footing)")
    if len(syms) > 1:
        warnings.append(f"the chain's refinements imposed different symmetry ({', '.join(sorted(syms))}): every state here "
                        f"is reconstructed with {sym}")
    grid = None
    mask = mask_src = None
    k_r = None
    model = model_info = None
    model_name = ""
    model_by_state = {}
    curves = [dict(full=[], loo=[], mm=None, mm_loo=[]) for _ in states]
    maps = [None] * len(states)                             # the states' full half maps (host), for the other draws
    steps = Steps(len(states), "states", log=log, tag="[gains]", last=False, what="state")
    order = sorted(range(len(states)), key=lambda i: (min(k for k, st in enumerate(states)
                                                          if st["images"].id == states[i]["images"].id), i))
    loaded = None
    ses = clf = None
    dev = None
    pad = None
    done = 0
    for i in order:
        st, m = states[i], meta[i]
        if loaded is None or loaded != st["images"].id:
            if ses is not None:
                ses.clf = clf = None
                release_cache()
            group_states = [k for k in range(len(states)) if states[k]["images"].id == st["images"].id]
            src = meta[group_states[0]]["src"]
            pu = src.parts["celUid"].to_numpy(np.int64)
            po = np.argsort(pu)
            for k in group_states:                          # each state's images as rows of this source
                meta[k]["row"] = po[np.searchsorted(pu[po], meta[k]["uid"])]
            union = np.unique(np.concatenate([meta[k]["row"] for k in group_states]))
            src.subset(union)
            for k in group_states:
                meta[k]["row"] = np.searchsorted(union, meta[k]["row"])
            ses, clf, _ = session_3d(project, job, src, s.diameter_a, max_res, s.gpus, log)
            loaded = st["images"].id
            dev = clf.dev
            if grid is None:
                b = clf.bmax
                pad = int(s.pad) if s.pad else _pick_pad(b, dev)
                grid = dict(b=b, box_a=float(clf.box_a), apix=float(clf.box_a) / b, diam=float(clf.p.diameter_a))
                log(f"[gains] {sym}, box {b} at {grid['apix']:.4f} A/px (Nyquist {2 * grid['apix']:.2f} A), pad {pad}")
        b_s, apix_s = clf.bmax, float(clf.box_a) / clf.bmax
        regrid = b_s != grid["b"] or abs(apix_s - grid["apix"]) > 1e-6

        def on_grid(v):
            return map_to_box(v, apix_s, grid["b"], grid["apix"]).to(dev) if regrid else v
        poses = m["poses"]
        A = ab.euler_to_matrix(torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]),
                               torch.as_tensor(poses["psi"])).float()
        t = torch.as_tensor(m["t0"]).float()
        for centre, turn in to_final.get(states[i]["poses"].id, []):
            from .helical import transform_poses
            A, t = transform_poses(A, t, torch.eye(3) if turn is None else torch.as_tensor(turn),
                                   torch.as_tensor(centre))
        ctf_rows = None
        if s.particle_scale and "scale" in poses:
            sc = np.asarray(poses["scale"], np.float32)
            if np.isfinite(sc).all() and np.abs(sc - 1).max() > 1e-6:
                ctf_rows = clf.ctf_p[torch.as_tensor(m["row"])].clone().float()
                ctf_rows[:, 5] *= torch.as_tensor(sc)
        curve = _Curve(clf, m["row"], A, t, torch.as_tensor(m["half"]), ctf_rows, sym, pad, log=log)
        full = curve.running()
        curve.insert(full, np.arange(n))
        h1, h2 = (on_grid(x) for x in curve.half_maps(full))
        if mask is None:                                    # the first state (state 0 is first in the order)
            mask, mask_src = _the_mask(project, s, refs[0], grid, h1, h2, dev, log)
            if to_final.get(refs[0].id) and mask_src != "sphere":
                mask = move_volume(mask, grid["apix"], to_final[refs[0].id]).clamp(0, 1).to(dev)
            f0_ = ab.corrected_masked_fsc(h1, h2, mask, parts=True)
            k_r = int(f0_[4])
            if (ab.fsc_info_of(f0_[0]) or {}).get("status"):        # (a flagged dip: said, the curves stay masked)
                warnings.append("The mask is too tight for the mask correction (the corrected FSC dips below 0.143 "
                                "right past the randomisation shell): every curve here is the masked corrected one as "
                                "computed, not the unmasked FSC a refinement reports in that case - resolutions read "
                                "from these curves may sit at the dip. Use a looser mask.")
            del f0_
            log(f"[gains] mask {mask_src} ({100 * float(mask.mean()):.1f} % of the box); phase randomisation from shell {k_r} "
                f"({grid['box_a'] / max(k_r, 1):.2f} A) in every state")
            model, model_name = _the_model(project, s, job.params.get("model_job"), log)
            if model is not None:
                model, model_info = place_model(model, 0.5 * (h1 + h2), mask, grid["apix"], dev, log=log)
        mm = None
        if model is not None:
            mi, sh = shift_onto(model, 0.5 * (h1 + h2), mask, grid["apix"], dev)
            model_by_state[i] = round(float(np.linalg.norm(sh)), 3)
            from .modelval import model_map
            mm = model_map(mi, grid["b"], grid["apix"], dev=dev).to(dev) * mask
            curves[i]["mm"] = ab.fsc_maps(0.5 * (h1 + h2) * mask, mm).cpu().numpy()
        curves[i]["full"].append(state_fsc(h1, h2, mask, k_r))
        maps[i] = (h1.cpu(), h2.cpu())
        if s.save_maps:
            d = _states_dir(project, job)
            ab._save_mrc(os.path.join(d, f"state{i}_half1.mrc"), h1, grid["apix"])
            ab._save_mrc(os.path.join(d, f"state{i}_half2.mrc"), h2, grid["apix"])
        del h1, h2
        for g in range(m_groups):                           # the jackknife: each group taken out of the running sums
            rows = np.flatnonzero(group == g)
            lo = [_vol_like(curve, v) for v in full]
            curve.insert(lo, rows, weight=-torch.ones(len(rows)))
            l1, l2 = (on_grid(x) for x in _solve_real(curve, lo))
            del lo
            curves[i]["loo"].append(state_fsc(l1, l2, mask, k_r))
            if mm is not None:
                curves[i]["mm_loo"].append(ab.fsc_maps(0.5 * (l1 + l2) * mask, mm).cpu().numpy())
            del l1, l2
            release_cache()
        for v in full:
            v.free_acc()
        del full, mm
        curve.clf = None
        release_cache()
        done += 1
        steps(done)
        r_ = crossing_a(curves[i]["full"][0], grid["box_a"])
        log(f"[gains] state {i}: {r_:.3f} A (corrected, interpolated), {time.perf_counter() - t_start:.0f} s")
    if ses is not None:
        ses.clf = clf = None
    release_cache()

    # the refinements' own half maps, in the same mask
    own = {}
    for rj in (refs[0], refs[-1]):
        try:
            h1, h2, apix_r = refinement_halves(rj)
        except (OSError, ValueError, KeyError) as e:
            warnings.append(f"{rj.name}'s own half maps could not be read ({e}): the chain's own gain is not compared")
            own = {}
            break
        a = map_to_box(torch.as_tensor(np.asarray(h1, np.float32), device=dev), apix_r, grid["b"], grid["apix"]).to(dev)
        c = map_to_box(torch.as_tensor(np.asarray(h2, np.float32), device=dev), apix_r, grid["b"], grid["apix"]).to(dev)
        if moves := to_final.get(rj.id):
            a, c = (move_volume(v, grid["apix"], moves).to(dev) for v in (a, c))
        cv = dict(full=[state_fsc(a, c, mask, k_r)], mm=None)
        if model is not None:
            from .modelval import model_map
            mi, _sh = shift_onto(model, 0.5 * (a + c), mask, grid["apix"], dev)
            mm = model_map(mi, grid["b"], grid["apix"], dev=dev).to(dev) * mask
            cv["mm"] = ab.fsc_maps(0.5 * (a + c) * mask, mm).cpu().numpy()
        own[rj.id] = dict(job=rj, curves=cv, maps=(a.cpu(), c.cpu()))
        del a, c, h1, h2
        release_cache()

    # the other draws of the phase randomisation (the noise cache holds one seed's volumes: seed by seed)
    for d in range(1, max(1, int(s.draws))):
        seed = 1000 * d
        for i in range(len(states)):
            h1, h2 = (x.to(dev) for x in maps[i])
            curves[i]["full"].append(state_fsc(h1, h2, mask, k_r, seed))
        for o in own.values():
            h1, h2 = (x.to(dev) for x in o["maps"])
            o["curves"]["full"].append(state_fsc(h1, h2, mask, k_r, seed))
        del h1, h2
        release_cache()
    maps = None

    # bands, numbers, words
    box_a, apix = grid["box_a"], grid["apix"]
    finest = min([crossing_a(np.mean(c["full"], 0), box_a) for c in curves]
                 + [crossing_a(np.mean(o["curves"]["full"], 0), box_a) for o in own.values()])
    finest = max(finest, 2.0 * apix)
    top = (float(s.band_lo_a) or round(1.25 * finest, 2), float(s.band_hi_a) or round(finest, 2))
    mid = (round(2.0 * top[1], 2), top[0])
    metrics = [state_metrics(c, box_a, top, mid) for c in curves]
    own_m = {k: state_metrics(dict(full=o["curves"]["full"], mm=o["curves"]["mm"]), box_a, top, mid) for k, o in own.items()}
    att = attribution(metrics, states, dict(start=own_m[refs[0].id], final=own_m[refs[-1].id]) if len(own) == 2 else None,
                      float(s.z_noise))
    words = sentence(att, top, model_name)
    log(f"[gains] {words.get('half_maps', '')}")
    if words.get("model"):
        log(f"[gains] {words['model']}")

    rows = []
    for i, (st, mt) in enumerate(zip(states, metrics)):
        se = {k: jackknife_se(v) for k, v in mt["loo"].items()}
        rows.append(dict(state=i, images=st["images"].name, poses=st["poses"].name,
                         step=st["step"]["label"] if st["step"] else "start",
                         **{k: _r(v, 4) for k, v in mt["value"].items()}, **{f"se_{k}": _r(v, 4) for k, v in se.items()},
                         model_shift_a=model_by_state.get(i), poses_validation=_status(project, st["poses"])))
    own_rows = [dict(refine=o["job"].name, **{k: _r(v, 4) for k, v in own_m[k_]["value"].items()})
                for k_, o in own.items()]
    for st in states:
        v = _status(project, st["poses"])
        if v == "compromised":
            warnings.append(f"{st['poses'].name}'s half sets are compromised (its validation record): its states are not a "
                            f"gold-standard comparison")
    total_top = att["total"].get("top") or {}
    ch_top = (att.get("chain") or {}).get("top") or {}
    if ch_top and ch_top.get("verdict") == "differs":
        warnings.append(f"The refinements' own maps gained {ch_top['gain']:+.3f} in the top band, the steps at fixed poses "
                        f"{ch_top['sum']:+.3f}: the residual ({ch_top['residual']:+.3f}) is beyond the noise of the sum. "
                        f"The refinements' own reconstructions (marginalisation, padding, Ewald correction, the masks they "
                        f"refined with) differ from a fixed-pose reconstruction.")
    tag = f"{job.name} · {n:,} particles · {sym}"
    _figure(job.out("gains.png"), att, metrics, curves, states, box_a, top, mid, tag, model_name)
    _write_csv(job.out("steps.csv"), att)
    summ = dict(order=s.order, order_text=otext, note_interact=INTERACT_NOTE, start=refs[0].name, final=final.name,
                refinements=[j.name for j in refs], states=rows, steps=_rounded(att["steps"]), total=_rounded(att["total"]),
                chain=_rounded(att.get("chain") or {}), own=own_rows, sentence=words.get("half_maps", ""),
                sentence_model=words.get("model", ""), band_a=list(top), band_mid_a=list(mid), finest_a=round(finest, 3),
                mask=mask_src, mask_share=round(float(mask.mean()), 4),
                mask_id=hashlib.sha1(mask.detach().cpu().numpy().tobytes()).hexdigest()[:12],
                k_r=int(k_r), particles=int(n), particles_left_out=dict(not_in_every_state=n_missing, half_changed=n_half_changed),
                half_counts=[int((half == 0).sum()), int((half == 1).sum())], groups=int(m_groups), groups_by=group_by,
                micrographs=int(len(mics)), draws=int(max(1, int(s.draws))), z_noise=float(s.z_noise), sym=sym,
                box=int(grid["b"]), apix=round(apix, 4), pad=int(pad), nyquist_a=round(2 * apix, 3),
                model=dict(name=model_name, **(model_info or {})) if model is not None else None,
                key_gain=_r(total_top.get("gain"), 4), figures=["gains.png"], warnings=warnings,
                seconds=round(time.perf_counter() - t_start, 1))
    project.set_status(job, "finished", summ)
    release_cache()
    return summ


def _status(project, j) -> str | None:
    v = (project.summary_of(j) or {}).get("validation")
    return v.get("status") if isinstance(v, dict) else None


def _states_dir(project: Project, job: Job) -> str:
    d = os.path.join(project.root, "data", f"{job.id:03d}", "states")
    os.makedirs(d, exist_ok=True)
    return d


def _the_mask(project: Project, s, start: Job, grid: dict, h1, h2, dev, log):
    """The one mask, on the working grid: the start's (mask.mrc, else made from its half maps), a MaskCreate job / .mrc,
    or the particle sphere."""
    from . import abinitio as ab
    from .jobs import load_mask, map_to_box
    from .refinechain import _start_mask
    m = str(s.mask or "start").strip()
    b, apix = grid["b"], grid["apix"]
    if m.lower() in ("none", "sphere", "off"):
        return ab.sphere_mask(b, grid["diam"] / 2 / apix, 3.0, dev), "sphere"
    if m.lower() in ("start", "", "auto"):
        sm = _start_mask(project, start)
        out = map_to_box(torch.as_tensor(np.asarray(sm["map"], np.float32)), sm["apix"], b, apix)
        return out.to(dev).clamp(0, 1), f"{start.name}'s mask"
    return torch.as_tensor(load_mask(project, m, b, apix, like=start)).to(dev).float().clamp(0, 1), m


def _the_model(project: Project, s, model_job, log):
    """(model, name) of the model setting or the model job; (None, "") without either."""
    from .modelval import model_file, model_source, read_model
    if str(s.model or "").strip():
        path = model_source(project, s.model, log=log)
        return read_model(path), os.path.basename(str(s.model).strip())       # a PDB id, or the file's name
    if model_job not in (None, "", 0):
        mj = project.job(model_job)
        path = model_file(mj)
        if not path:
            raise ValueError(f"{mj.name} holds no atomic model")
        return read_model(path), mj.name
    return None, ""


def _r(v, k):
    return None if v is None or not isinstance(v, (int, float)) or not math.isfinite(v) else round(float(v), k)


def _rounded(v):
    if isinstance(v, dict):
        return {k: _rounded(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_rounded(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return _r(float(v), 5)
    if isinstance(v, np.integer):
        return int(v)
    return v


def _write_csv(path: str, att: dict) -> None:
    keys = [k for k in METRICS if any(k in s for s in att["steps"])]
    with open(path + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "kind", "jobs"] + [x for k in keys for x in (f"{k}_gain", f"{k}_se", f"{k}_verdict")])
        for s in att["steps"] + [dict(label="total (first to last state)", kind="total", jobs=[], **att["total"])]:
            w.writerow([s["label"], s["kind"], " ".join(s["jobs"])]
                       + [x for k in keys for x in ((round(s[k]["gain"], 5), round(s[k]["se"], 5), s[k]["verdict"])
                                                    if k in s else ("", "", ""))])
    pathmap.replace(path + ".tmp", path)


def _figure(path, att, metrics, curves, states, box_a, top, mid, tag, model_name):
    from .plotstyle import themed
    themed(_draw)(path, att, curves, states, box_a, top, mid, tag, model_name)


def _draw(path, att, curves, states, box_a, top, mid, tag, model_name):
    """Left: each step's gain in the top band (mean corrected FSC; map-model FSC beside it) with 2 standard errors, the
    refinements' own gain and the sum. Right: every state's corrected FSC with the bands shaded."""
    from .plotstyle import T, grid_y, plt, title, top as top_
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw=dict(width_ratios=[1.1, 1.0]))
    fig.subplots_adjust(left=0.07, right=0.985, top=top_(fig, 0.8), bottom=0.2, wspace=0.22)
    a = ax[0]
    labels = [s["label"] for s in att["steps"]] + ["sum (fixed poses)"]
    rows = att["steps"] + [dict(att["total"], kind="total")]
    ch = (att.get("chain") or {}).get("top")
    if ch:
        labels.append("refinements' own maps")
        rows.append(dict(top=dict(gain=ch["gain"], se=0.0, verdict=""), kind="own"))
    x = np.arange(len(labels))
    has_mm = any("mm_top" in r for r in rows)
    w = 0.38 if has_mm else 0.6
    for j, (key, col, name) in enumerate((("top", T.series[0], "half maps"), ("mm_top", T.series[1], "map-model"))):
        if key == "mm_top" and not has_mm:
            continue
        g = [r[key]["gain"] if key in r else np.nan for r in rows]
        e = [2 * (r[key].get("se") or 0) if key in r else 0 for r in rows]
        off = (j - 0.5) * w if has_mm else 0.0
        bars = a.bar(x + off, g, w, yerr=e, color=col, alpha=0.9, capsize=3, ecolor=T.ink, label=f"{name} (± 2 SE)")
        for bi, r in zip(bars, rows):
            if key in r and r[key].get("verdict") == "within noise":
                bi.set_alpha(0.4)
    a.axhline(0, color=T.ink, lw=0.8)
    a.set_xticks(x)
    a.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
    a.set(title=f"Gain in mean FSC {top[0]:g} - {top[1]:g} Å", ylabel="change of the mean FSC")
    a.legend(loc="best", fontsize=8.5)
    grid_y(a)
    b2 = ax[1]
    for i, (c, st) in enumerate(zip(curves, states)):
        f = np.mean(np.asarray(c["full"]), 0)
        k = np.arange(len(f))
        res = np.where(k > 0, box_a / np.maximum(k, 1e-3), np.inf)
        lab = "start" if not st["step"] else st["step"]["label"]
        b2.plot(1 / res, f, color=T.series[i % len(T.series)], lw=1.4, label=f"{i}: {lab}")
    for band, alpha in ((top, 0.16), (mid, 0.07)):
        b2.axvspan(1 / band[0], 1 / band[1], color=T.ink, alpha=alpha, lw=0)
    b2.axhline(THRESHOLD, color=T.ink, lw=0.6, ls=":")
    lo = 1 / (2.5 * top[0])
    b2.set_xlim(lo, min(1 / (0.9 * top[1]), len(curves[0]["full"][0]) / box_a))
    b2.set_ylim(-0.05, 1.02)
    b2.set(title="States: corrected masked FSC, one mask", xlabel="1 / resolution (1/Å)", ylabel="FSC")
    b2.legend(loc="lower left", fontsize=8)              # empty: at low frequency the curves are near 1
    grid_y(b2)
    title(fig, "Gains by step", tag + (f" · model {model_name}" if model_name else ""))
    fig.savefig(path)
    plt.close(fig)


def key(s: dict) -> str:
    st = s.get("steps") or []
    if not st:
        return ""
    short = {"CtfRefine": "CTF", "Polish": "polish", "realign": "realign"}
    return " · ".join(f"{short.get(x['kind'], x['kind'])} {x['top']['gain']:+.3f}" for x in st if x.get("top"))


def spec():
    from .jobspec import Input, JobSpec
    return JobSpec("AttributeGains", "which step improved the map: a chain of CTF refinement, polishing and refinement "
                   "taken apart at fixed poses, in one mask and fixed bands, each step's gain with its measured noise",
                   AttributeGainsSettings,
                   (Input("refine", REFINEMENTS, kind="job", doc="the last refinement of the chain"),
                    Input("start", REFINEMENTS, optional=True, no_default=True,
                          doc="the refinement to start from (default: the last refinement before the first CTF "
                              "refinement or polishing)"),
                    Input("model_job", ("FitModel", "ModelFromSequence", "Structor", "RefineModel"), optional=True, no_default=True,
                          doc="a job holding an atomic model for the map-model FSC (or the model setting)")),
                   attribute_gains_job, run_attribute_gains, key=key, figures=("gains.png",), holds=(),
                   particles_from="refine")
