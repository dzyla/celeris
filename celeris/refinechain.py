# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RefineChain: CtfRefine -> Polish (optionally with the frame warp) -> Refine3D, round after round, one job.

Each stage is an ordinary job of its type (its own folder, form, figures and page); this job only makes and runs them in
its own process and measures every round's map the same way: the corrected masked FSC, in the starting refinement's mask
and over one fixed band, so a mask or a shell boundary that moves between rounds cannot look like a gain. It stops when
that mean rises by less than `stop_gain`, and names the best round's refinement. CtfRefine and Polish both need a
refinement of their own particles, so inside a round the map CtfRefine's particles go to Polish with is a Reconstruct at the
same poses (the poses do not change there, and it costs a fraction of a refinement).

The alternation is the baseline any joint fit has to beat.
"""
from __future__ import annotations

import os
import socket
import time
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch

from . import gpu
from .validation import short, status_text
from .jobspec import params_of
from .project import Job, Project, logged


@dataclass
class RefineChainSettings:
    VERSION: ClassVar[int] = 2      # 2: particle_format (chains made before keep the project's format)
    rounds: int = 3                 # largest number of rounds (CtfRefine, Polish, Refine3D each)
    ctf: bool = True                # the CtfRefine stage of each round
    polish: bool = True             # the Polish stage of each round
    particle_format: str = "int8-zstd"  # the polished particle stacks of every round (particlestore.py): "int8-zstd"
                                    # (.i8z, about 2.6x smaller than float16 MRC; plain int8 when no zstd library is
                                    # installed), "int8", "mrcs", or "project" (the project's setting, Compute &
                                    # storage). A particle_format=... in polish_options wins

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        return _migrate(params, from_version)
    warp: bool = False              # Polish with its frame warp (framewarp.py)
    stop_gain: float = 0.002        # stop when the mean FSC over the band rises by less than this in a round (run-to-run
                                    # differences of Refine3D on the same particles: ~0.0002 on beta-gal)
    band_lo_a: float = 0.0          # the fixed band of that mean: from this resolution (A; 0: 1.35 x the start's) ...
    band_hi_a: float = 0.0          # ... to this one (0: the start's resolution, not past Nyquist)
    ctf_options: str = ""           # settings of the CtfRefine jobs, "name=value,name=value"
    polish_options: str = ""        # settings of the Polish jobs, the same way
    refine_options: str = ""        # settings of the Refine3D jobs, the same way, over the start's own model settings
                                    # (stage_settings: symmetry, mask, local_reg, helical rise / twist / priors ...; a helical
                                    # start's refined rise / twist, continued from its map: never a new cylinder or
                                    # lattice start). The start must be a Refine3D
    sym: str = ""                   # point group of the maps (empty: the start's; a helical start: C1, helical_sym)
    ewald: str = "start"            # Ewald sphere correction of the rounds' Refine3D and Reconstruct jobs (ewald.py):
                                    # start = the start's own setting; off / +1 / -1 / both (try both signs, keep the
                                    # better) / auto (the sign the round's CtfRefine measured with its ewald_check, else
                                    # off). An ewald=... in refine_options wins for the Refine3D jobs
    attribute: bool = True          # at the end, take the chain from the start to the best round apart at fixed poses
                                    # (an AttributeGains job, gainattr.py, order as_run, the starting mask, this band):
                                    # each CTF refinement, polishing and realignment's own gain with its noise
    model: str = ""                 # an atomic model (PDB id or file) for that job's map-model FSC; empty: half maps only
    gpus: str = "auto"              # GPUs: "auto" or a list like "0,2" (each stage's jobs share them)
    scratch: str = "auto"           # copy the particle stacks to the scratch disk (scratch.py): auto, on, off. Given to
                                    # every stage job that reads stacks (CtfRefine, Reconstruct, Refine3D), each run with
                                    # its own scratch scope; a scratch=... in ctf_options / refine_options wins for that
                                    # stage (precedence: stage options > this > the start's own setting, not copied)


def _migrate(params: dict, from_version: int) -> dict:
    """Settings version 1 (before particle_format): such a chain keeps writing the project's format."""
    if from_version < 2:
        params = dict(params)
        params.setdefault("particle_format", "project")
    return params


def polish_format(fmt: str) -> str:
    """The format the rounds' Polish jobs write: the chain's setting, checked; int8-zstd falls back to int8 when no
    zstd library is installed (particlestore.zstd_codec), so a chain never fails on a missing package."""
    from . import particlestore
    f = str(fmt or "project").strip().lower()
    if f == "project":
        return f
    f = particlestore.check_format(f)
    if f == "int8-zstd":
        try:
            particlestore.zstd_codec()
        except RuntimeError:
            return "int8"
    return f


def refine_chain_job(project: Project, refine, s: RefineChainSettings, label: str = "") -> Job:
    """refine: the refinement to start from (poses, half maps, mask): a Refine3D. Its stage settings are checked now
    (stage_settings), so a start the chain cannot continue is refused before anything is queued."""
    from .jobinputs import resolution
    rj = project.job(refine)
    res0 = resolution(project.summary_of(rj)) if rj.status == "finished" else None
    band_of(s, res0)                                 # (a start not finished yet: its resolution, so the band, at run)
    stage_settings(project, rj, s)
    return project.new_job("RefineChain", dict(params_of(s), refine=rj.id), [rj], label or f"on{rj.id:03d}")


def band_of(s: RefineChainSettings, res0: float | None) -> tuple:
    """The fixed band (lo, hi) in A of the chain's mean FSC: band_lo_a / band_hi_a, an unset end from the start's
    resolution res0 (lo 1.35 x, hi itself; res0 None: only the ends given are checked). Refused when it is empty (lo
    not coarser than hi: every gain NaN, the chain never stops)."""
    from .jobspec import refuse
    lo = s.band_lo_a or (round(1.35 * res0, 2) if res0 else 0.0)
    hi = s.band_hi_a or (round(float(res0), 2) if res0 else 0.0)
    if lo > 0 and hi > 0 and lo <= hi:
        refuse(f"the band from {lo:g} A to {hi:g} A is empty: band_lo_a must be coarser than band_hi_a"
               + ("" if s.band_lo_a and s.band_hi_a else f" (an unset end follows the start's {res0:g} A)")
               + " - give band_lo_a larger than band_hi_a, or leave both at 0")
    return lo, hi


def options(text: str) -> dict:
    """"a=1,b=x" -> {"a": 1, "b": "x"} (strings are coerced by the job's settings class)."""
    out = {}
    for item in (text or "").split(","):
        if item.strip():
            if "=" not in item:
                raise ValueError(f"settings {text!r}: expected name=value, not {item!r}")
            k, v = item.split("=", 1)
            out[k.strip()] = v.strip()
    return out


# Refine3D settings of the start NOT carried into the rounds: how the start found its poses and map (a continuation
# starts from the previous round's map and poses: res_start_a 0 = that reference's resolution, no global search), the
# inputs it named, and where it ran. Every other Refine3D setting (symmetry, mask, local_reg, marginalisation, rescue, helical
# rise / twist / symmetry / priors / ranges ...) is the model and goes on unchanged.
REFINE_RESTART = ("res_start_a", "search_res_elements", "global_iters", "global_res_a", "global_shift_a", "classes",
                  "reference_class", "reference_map", "search_new", "helical_start", "helical_lock_iters",
                  "helical_lock_res_a", "helical_start_seed", "helical_start_seeds", "gpus", "scratch")
# the start's settings a Reconstruct of the same model takes (the mask: a MaskCreate job / .mrc / none as given; auto and
# static -> auto, made from the map)
RECONSTRUCT_FROM_REFINE = ("max_res_a", "pad", "diameter_a", "wiener")
START_TYPES = ("Refine3D",)


def _fields(typ: str) -> set:
    from .jobs import registry
    import dataclasses
    return {f.name for f in dataclasses.fields(registry()[typ].settings)}


def stage_settings(project: Project, start: Job, s: RefineChainSettings) -> dict:
    """The settings of each stage's jobs, checked before any job is made: {"CtfRefine": ..., "Reconstruct": ...,
    "Polish": ..., "Refine3D": ..., "helical": bool}. The Refine3D rounds keep the start's model (everything but
    REFINE_RESTART), a helical start's refined rise / twist (its summary) and start from the previous map (helical_start
    "map", no joined iterations); the Reconstruct between CtfRefine and Polish the same symmetry, mask, box and
    regulariser. scratch: the chain's, unless a stage's options name it. Raises ValueError for a start the chain cannot
    continue: not a Refine3D (a LocalRefine's fulcrum / focus mask / priors, a class of a multi-class job, an ab initio
    have no Refine3D form here: no SPA defaults are put in their place), or a helical one with both CtfRefine and Polish
    (that Reconstruct has no helical symmetrisation)."""
    from .jobspec import coerce
    from .jobs import registry
    if start.type not in START_TYPES:
        raise ValueError(f"RefineChain continues a Refine3D; {start.name} is a {start.type}: its model settings cannot be "
                         f"carried into Refine3D rounds (they would run with default settings). Refine it with Refine3D "
                         f"first, or queue CtfRefine / Polish / {start.type} by hand")
    if s.polish:                                # no movies (imported micrographs or particles): no Polish stage
        from .jobs import refinement_input
        from .polish import movies_missing
        try:
            why = movies_missing(project, refinement_input(project, start, 0, "polishing"))
        except (KeyError, ValueError):               # (no particle job found: the stages say what is wrong)
            why = ""
        if why:
            raise ValueError(f"{why}: run the chain without its Polish stage (polish false)")
    from .jobs import nu_renamed
    p = nu_renamed(dict(start.params))          # an older start's nu = true goes on as local_reg (settings version 2)
    sm = project.summary_of(start) or {}
    helical = float(p.get("helical_rise_a") or 0) > 0
    keep = _fields("Refine3D") - set(REFINE_RESTART)
    ref = {k: p[k] for k in keep if k in p}
    if helical:
        hs = sm.get("helical") if isinstance(sm.get("helical"), dict) else {}
        if hs.get("rise_a"):                    # the refined screw goes on (the user's "Use the refined values")
            ref.update(helical_rise_a=float(hs["rise_a"]), helical_twist_deg=float(hs["twist_deg"]))
        if not float(p.get("helical_outer_a") or 0) and hs.get("outer_diameter_a"):
            ref["helical_outer_a"] = float(hs["outer_diameter_a"])
        ref.update(helical_start="map", helical_lock_iters=0)
    sym = (s.sym or p.get("sym") or "C1").strip()
    if helical and sym.upper() != "C1":
        raise ValueError(f"{start.name} is a helical refinement: sym stays C1 (its point group about the axis is "
                         f"helical_sym {p.get('helical_sym', 'C1')}), not {sym}")
    ref["sym"] = sym
    opt = {t: options(getattr(s, f"{n}_options")) for t, n in (("CtfRefine", "ctf"), ("Polish", "polish"),
                                                                ("Refine3D", "refine"))}
    from .ewald import MODES as EWALD_MODES
    ew = str(s.ewald or "start").strip().lower()
    if ew not in ("start",) + EWALD_MODES:
        raise ValueError(f"ewald {s.ewald!r}: one of start, {', '.join(EWALD_MODES)}")
    if ew != "start":
        ref["ewald"] = ew
    ref.update(opt["Refine3D"])
    if helical and str(ref.get("helical_start", "map")).strip().lower() != "map":
        raise ValueError(f"RefineChain continues {start.name}'s map and poses: helical_start must stay 'map' (a "
                         f"{ref['helical_start']} start would throw them away)")
    pol = {"warp": s.warp, **opt["Polish"]}      # (a warp=... in polish_options wins, as every stage option does)
    pol["particle_format"] = polish_format(pol.get("particle_format", getattr(s, "particle_format", "project")))
    out = {"Refine3D": ref, "CtfRefine": dict(opt["CtfRefine"]), "Polish": pol,
           "helical": helical}
    if s.ctf and s.polish:
        if helical:
            raise ValueError(f"{start.name} is a helical refinement: the Reconstruct between CTF refinement and polishing "
                             f"cannot impose the helical symmetry, so polishing would fit frames to a map of another "
                             f"model. Run the chain with polish off (CTF refinement and helical refinement) or ctf off, or "
                             f"queue CtfRefine -> Refine3D -> Polish by hand")
        mask = str(ref.get("mask", "auto")).strip()
        rec = {k: ref[k] for k in RECONSTRUCT_FROM_REFINE if k in ref}
        out["Reconstruct"] = dict(rec, sym=sym, sharpen=False,
                                  mask="auto" if mask.lower() in ("auto", "static", "dynamic", "") else mask)
        if ew != "start":                       # the map Polish fits its frames against: the same correction
            out["Reconstruct"]["ewald"] = ew
    for typ, st in out.items():
        if typ == "helical" or (typ == "CtfRefine" and not s.ctf) or (typ == "Polish" and not s.polish):
            continue                                # (a stage the chain does not run: its options are not judged)
        if "scratch" in _fields(typ) and "scratch" not in opt.get(typ, {}):
            st["scratch"] = s.scratch
        val = coerce(registry()[typ].settings, st)    # unknown names / bad values: refused now, not after a round's jobs
        if typ == "Refine3D":
            from .jobs import Refine3DSettings, check_refine3d
            from .jobspec import when_refusal
            r3 = Refine3DSettings(**val)
            check_refine3d(r3)
            if why := when_refusal("Refine3D", r3):     # (a start's mask_tighten with a refine_options mask that does
                raise ValueError(f"Refine3D rounds: {why}")     # not take it: refused now, not after round 1)
        elif typ == "CtfRefine":                # (the stage jobs' own make checks: refused now, not in round 1)
            from .ctfrefine import CtfRefineSettings, check_ctf_refine
            check_ctf_refine(CtfRefineSettings(**val))
        elif typ == "Polish":
            from .polish import PolishSettings, check_polish
            check_polish(PolishSettings(**val))
    return out


def _child(project: Project, parent: Job, typ: str, inputs: dict, settings: dict, label: str, log) -> Job:
    """Make and run one stage's job in this process, under this job's process number (scheduler's chains: stopping the
    process ends them all, and the queue does not start it again). It runs in a scratch scope of its own (its own
    `scratch` setting: the chain's or the stage's override), not the chain's."""
    from . import jobs, scheduler, scratch
    from .engine import release_cache
    from .project import proc_record
    settings = dict(settings)
    if parent.params.get("gpus") and parent.params["gpus"] != "auto" and "gpus" in _fields(typ):
        settings.setdefault("gpus", parent.params["gpus"])    # (every stage type has one; a type without is left out)
    j = jobs.new_job(project, typ, inputs, settings, label)
    project.update_params(j, run_pid=os.getpid(), run_host=socket.gethostname(), run_started=time.time(),
                          run_proc=proc_record(os.getpid()))
    log(f"[chain] {project.job(j.id).name}")
    with scratch.detached():
        scheduler.run_job(project, j, log=log, auto_select=False)
    release_cache()
    j = project.job(j.id)
    if j.status != "finished":
        raise RuntimeError(f"{j.name} ended {j.status}")
    return j


def _measure(rj: Job, mask, band, dev, source: str | None = None) -> dict:
    """Corrected masked FSC of a refinement's half maps in the fixed mask: mean over the band, the interpolated 0.143
    and 0.5 crossings, and the curve's source: "masked", or "unmasked" - the fallback of a mask too tight for the
    mask correction (FSC bridge rule 2) or asked for (source="unmasked": the unmasked FSC, so rounds compare on one
    support; _pin_source)."""
    from .abinitio import corrected_masked_fsc, fsc_info_of, fsc_maps
    from .jobs import map_to_box, refinement_halves
    from .maputil import fsc_crossing
    h1, h2, apix = refinement_halves(rj)
    n = h1.shape[0]
    box_a = n * apix
    m = np.asarray(mask["map"], np.float32)
    if m.shape[0] != n or abs(mask["apix"] - apix) > 1e-3:
        m = map_to_box(torch.as_tensor(m), mask["apix"], n, apix).cpu().numpy()
    t1, t2 = torch.as_tensor(np.asarray(h1), device=dev), torch.as_tensor(np.asarray(h2), device=dev)
    if source == "unmasked":
        f, src = fsc_maps(t1, t2), "unmasked"
    else:
        if mask.get("transforms"):
            from .symalign import move_volume
            m = move_volume(torch.as_tensor(m), apix, mask["transforms"]).numpy()
        f = corrected_masked_fsc(t1, t2, torch.as_tensor(np.clip(m, 0, 1), device=dev))
        src = "unmasked" if (fsc_info_of(f) or {}).get("source") == "unmasked" else "masked"
    f = f.cpu().numpy() if torch.is_tensor(f) else np.asarray(f)
    lo, hi = int(np.ceil(box_a / band[0])), min(int(np.floor(box_a / band[1])), len(f) - 1)
    return dict(mean_fsc=round(float(np.mean(f[lo:hi + 1])), 4), res_a=round(float(box_a / max(fsc_crossing(f, 0.143), 1e-3)), 3),
                fsc05_a=round(float(box_a / max(fsc_crossing(f, 0.5), 1e-3)), 3), source=src)


def _pin_source(rows: list, made: dict, mask, band, dev, log=print) -> None:
    """One support for every round's measurement: when the newest row is unmasked (its mask too tight for the mask
    correction) and earlier ones masked, the earlier rounds are measured again unmasked (and their gains); when the
    earlier ones are unmasked and the newest masked, the newest is measured unmasked."""
    if len(rows) < 2 or len({r.get("source") for r in rows}) == 1:
        return
    if rows[-1].get("source") == "unmasked":
        log("[chain] the starting mask is too tight for the mask correction at this round: earlier rounds measured "
            "again with the unmasked FSC (one support for the comparison)")
        for r in rows[:-1]:
            r.update(_measure(made[r["round"]], mask, band, dev, source="unmasked"))
    else:
        rows[-1].update(_measure(made[rows[-1]["round"]], mask, band, dev, source="unmasked"))
    for i in range(1, len(rows)):
        if "gain" in rows[i]:
            rows[i]["gain"] = round(rows[i]["mean_fsc"] - rows[i - 1]["mean_fsc"], 4)


def _start_mask(project: Project, rj: Job, log=print) -> dict:
    """The one mask every round is measured in: the start's mask.mrc, else a checked report mask of its half maps
    (jobs.report_mask; its check in "record": the summary's solvent_mask)."""
    from .jobinputs import map_paths
    from .jobs import refinement_halves, report_mask
    from .maputil import read_mrc
    path = map_paths(rj).get("mask")
    if path:
        m, apix = read_mrc(path)
        return dict(map=np.asarray(m), apix=float(apix))
    h1, h2, apix = refinement_halves(rj)
    a, b = torch.as_tensor(np.asarray(h1)), torch.as_tensor(np.asarray(h2))
    rec = {}
    m = report_mask(0.5 * (a + b), apix, None, a, b, record=rec, log=log)
    m = m[0] if isinstance(m, tuple) else m
    return dict(map=m.cpu().numpy() if torch.is_tensor(m) else np.asarray(m), apix=float(apix), record=rec)


@logged
def run_refine_chain(project: Project, job, log=print) -> dict:
    from .jobinputs import resolution
    from .symalign import frame_moves, weak_frame
    job = project.job(job)
    p = job.params
    from .jobspec import settings_of
    s = settings_of(job, RefineChainSettings)        # (upgraded: a chain made before particle_format keeps "project")
    start = project.job(p["refine"])
    st = stage_settings(project, start, s)          # before any job is made: a start it cannot continue fails here
    t0 = time.perf_counter()
    dev = torch.device(gpu.default())
    res0 = resolution(project.summary_of(start)) or 4.0
    band = band_of(s, res0)                          # (refused before any job when it is empty)
    mask = _start_mask(project, start)          # (its check: the summary's solvent_mask and warnings)
    base = st["Refine3D"]
    sym = base["sym"]
    hel = f", helical {base['helical_rise_a']:g} A / {base['helical_twist_deg']:g} deg" if st["helical"] else ""
    rows = [dict(round=0, refine=start.name, ctf=None, polish=None, **_measure(start, mask, band, dev),
                 reported_a=res0, seconds=0.0, validation=_status(project, start))]
    checked = {}                                    # round -> its own symmetry_frame record
    if frame := weak_frame(project.summary_of(start)):
        rows[0]["symmetry_frame"] = checked[0] = frame   # already in the starting mask's frame
    log(f"[chain] start {start.name}: mean FSC {band[0]}-{band[1]} A {rows[0]['mean_fsc']}, {rows[0]['res_a']} A "
        f"(starting mask, corrected), symmetry {sym}{hel}")
    cur, made = start, {0: start}                   # each round's refinement
    tag = f"j{job.id:03d}"
    for r in range(1, s.rounds + 1):
        t1 = time.perf_counter()
        row = dict(round=r, ctf=None, polish=None)
        at = cur
        if s.ctf:
            c = _child(project, job, "CtfRefine", {"refine": at.id}, st["CtfRefine"], f"{tag}_r{r}", log)
            sc = project.summary_of(c)
            row.update(ctf=c.name, defocus_delta_a=sc.get("delta_abs_median_a"),
                       optics=bool((sc.get("optics") or {}).get("corrected")))
            at = c
        src = at                                                # the particle images of the next stage
        if s.polish:
            on = cur
            if s.ctf:
                on = _child(project, job, "Reconstruct", {"particles": c.id, "poses": cur.id}, st["Reconstruct"],
                            f"{tag}_r{r}", log)
            q = _child(project, job, "Polish", {"refine": on.id}, st["Polish"], f"{tag}_r{r}", log)
            sq = project.summary_of(q)
            row.update(polish=q.name, track_rms_a=sq.get("track_rms_a_median"), warp=sq.get("warp"))
            src, cur_poses = q, on
        else:
            cur_poses = cur
        rj = _child(project, job, "Refine3D", {"particles": src.id, "poses": cur_poses.id, "reference": cur_poses.id},
                    base, f"{tag}_r{r}", log)
        child = project.summary_of(rj)
        if frame := child.get("symmetry_frame"):
            checked[r] = frame                      # (a later check supersedes an earlier weak one)
            if weak_frame(child):                   # (only a weak record goes into the round's row)
                row["symmetry_frame"] = frame
        if moves := frame_moves(child):         # (any frame move of its map: a passed check's turn, a relaxation's
            mask.setdefault("transforms", []).extend(moves)     # with or without a frame search)
        row.update(refine=rj.name, reported_a=resolution(child), **_measure(rj, mask, band, dev),
                   seconds=round(time.perf_counter() - t1, 1), validation=_status(project, rj))
        row["gain"] = round(row["mean_fsc"] - rows[-1]["mean_fsc"], 4)
        rows.append(row)
        made[r] = rj
        _pin_source(rows, made, mask, band, dev, log)       # (one support across the rounds)
        log(f"[chain] round {r}: mean FSC {row['mean_fsc']} ({row['gain']:+.4f}), {row['res_a']} A in the starting mask, "
            f"{row['seconds']:.0f} s, half sets {short(row['validation']) if row['validation'] else 'without a record'}")
        best, best_by = choose_best(rows, band)
        project.write_summary(job, dict(rounds=rows, band_a=list(band), best_round=best, best_refine=rows[best]["refine"],
                                        best_by=best_by))
        _figure(job, rows, band)
        cur = rj
        if row["gain"] < s.stop_gain:
            log(f"[chain] stopped: the mean rose by {row['gain']:+.4f}, less than {s.stop_gain}")
            break
    best, best_by = choose_best(rows, band)
    win = made[rows[best]["round"]]
    summ = dict(rounds=rows, band_a=list(band), best_round=best, best_refine=rows[best]["refine"], best_by=best_by,
                resolution_a=rows[best]["res_a"], mean_fsc=rows[best]["mean_fsc"], start_mean_fsc=rows[0]["mean_fsc"],
                seconds=round(time.perf_counter() - t0, 1))
    summ["validation"] = _carried(project, win, best_by)
    log(f"[chain] best: round {best} ({win.name}; {best_by}); {status_text(summ['validation'])}")
    if summ["validation"]["status"] == "compromised":
        summ["warnings"] = [summ["validation"]["summary"]]
    for row in reversed(rows[:best + 1]):
        if frame := checked.get(row["round"]):
            if w := frame.get("warning"):
                summ.setdefault("warnings", []).append(f"Round {row['round']}. {w}")
            break
    if s.attribute and best > 0:
        summ["attribution"] = _attribute(project, job, start, win, band, s, tag, log)
        if summ["attribution"].get("error"):
            summ.setdefault("warnings", []).append(f"the gains by step were not measured: {summ['attribution']['error']}")
    if mask.get("record"):
        from .jobs import solvent_mask_summary
        solvent_mask_summary(summ, mask["record"])
    project.set_status(job, "finished", summ)
    return summ


ATTRIBUTION_KEYS = ("steps", "total", "chain", "states", "own", "sentence", "sentence_model", "order", "order_text",
                    "note_interact", "band_a", "band_mid_a", "mask", "particles", "particles_left_out", "groups", "groups_by",
                    "draws", "z_noise", "sym", "box", "apix", "pad", "warnings")


def _attribute(project: Project, job: Job, start: Job, win: Job, band, s: RefineChainSettings, tag: str, log) -> dict:
    """An AttributeGains job (gainattr.py) on the chain from the start to the best round, as run, in the starting mask
    and this band: its steps and sentence for this job's summary and page, or {"error": why} (the chain's own result
    stands without it)."""
    try:
        a = _child(project, job, "AttributeGains", {"refine": win.id, "start": start.id},
                   dict(order="as_run", mask="start", band_lo_a=float(band[0]), band_hi_a=float(band[1]),
                        model=s.model, scratch=s.scratch), tag, log)
    except Exception as e:                          # noqa: BLE001 - a measurement of the chain, not the chain itself
        log(f"[chain] gains by step not measured: {e}")
        return dict(error=str(e))
    sa = project.summary_of(a) or {}
    out = {k: sa[k] for k in ATTRIBUTION_KEYS if k in sa}
    out["job"] = a.name
    log(f"[chain] {sa.get('sentence', '')}")
    return out


def _status(project: Project, rj: Job) -> str | None:
    """A refinement's half-set status (its validation record), None without one."""
    v = (project.summary_of(rj) or {}).get("validation")
    return v.get("status") if isinstance(v, dict) else None


def choose_best(rows: list, band) -> tuple[int, str]:
    """The best round and how it was chosen: the highest mean FSC over the fixed band in the starting mask, among the
    rounds whose half sets are not compromised (a compromised refinement's FSC is not a gold-standard one: its mean is
    not comparable). All compromised: the highest mean, and it says so."""
    ok = [i for i, r in enumerate(rows) if r.get("validation") != "compromised"]
    pool = ok or list(range(len(rows)))
    best = max(pool, key=lambda i: (rows[i]["mean_fsc"], -i))
    text = f"highest mean FSC {band[0]:g}-{band[1]:g} A in the starting mask"
    left = [rows[i]["round"] for i in range(len(rows)) if i not in ok]
    if left and ok:
        text += f", among the rounds whose half sets are not compromised (left out: round {', '.join(map(str, left))})"
    elif left:
        text += "; every round's half sets are compromised, so this is no gold-standard choice"
    if rows[best].get("validation") is None:
        text += "; its refinement has no half-set record"
    return best, text


def _carried(project: Project, win: Job, best_by: str) -> dict:
    """The winning refinement's half-set record, as the chain's (its page, methods.md): status and reasons are that
    job's, never a claim of the chain's own; without a record: unknown."""
    v = (project.summary_of(win) or {}).get("validation")
    if isinstance(v, dict) and v.get("status"):
        return dict(v, summary=f"Best round's refinement {win.name}: {v.get('summary', '')}", carried_from=win.name,
                    chosen_by=best_by)
    return dict(status="unknown", summary=f"Best round's refinement {win.name} has no half-set record: its half-set "
                                          f"history is not known here.",
                reasons=[dict(code="parent_no_record", status="unknown",
                              text=f"{win.name} has no validation record (a job from before these records).")],
                carried_from=win.name, chosen_by=best_by, lineage=None, shared_reference_a=None, shared=[])


def _figure(job: Job, rows: list, band) -> None:
    from .plotstyle import themed
    themed(_draw)(job.out("chain.png"), rows, band, job.name)


def _draw(path, rows, band, title_):
    """The mean FSC over the fixed band and the interpolated crossings per round, in the starting mask."""
    from .plotstyle import T, grid_y, plt, title, top
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    fig.subplots_adjust(left=0.08, right=0.98, top=top(fig, 0.82), bottom=0.14, wspace=0.26)
    x = [r["round"] for r in rows]
    ax[0].plot(x, [r["mean_fsc"] for r in rows], "o-", color=T.series[0])
    ax[0].set(title=f"Mean FSC {band[0]:g} - {band[1]:g} Å", xlabel="round", ylabel="mean FSC")
    ax[1].plot(x, [r["res_a"] for r in rows], "o-", color=T.series[1], label="FSC 0.143")
    ax[1].plot(x, [r["fsc05_a"] for r in rows], "s-", color=T.series[2], label="FSC 0.5")
    ax[1].set(title="Resolution, interpolated", xlabel="round", ylabel="Å")
    ax[1].legend(loc="upper right")
    for a in ax:
        a.set_xticks(x)
        grid_y(a)
    title(fig, "Refinement rounds", title_)
    fig.savefig(path)
    plt.close(fig)
