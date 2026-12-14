# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Negative stain (docs/guide-negative-stain.md): what changes when the micrographs are marked as stain.

A MotionCtf job (or an ImportParticles job) with `stain` on marks every job after it as stain (pipeline.is_stain).
Stain differs from cryo-EM in ways several defaults assume: the protein is brighter than the background (the stain
around it is dark), Thon rings are few or none, pixels are large, and the 2D classes reach 15-30 A rather than 4-10 A.
So, for jobs made after a stain MotionCtf job:

    defaults(project, type, inputs)   the settings a new job starts from (below `DEFAULTS`), under the user's own and a
                                      preset's: jobs.new_job applies them to settings not given (Python API, MCP) and the
                                      dashboard's form shows them (/api/project/context, web/inputs.js), with a note
    Select mode auto                  waits for the user instead (jobs.run_select): the automatic choice was no better
                                      than keeping particles at random on a stain test set (autoselect.py: a negative-stain set vs its curated set,
                                      F1 0.177 of a best 0.449)
    live session Select stage         a Select job per 2D round that waits for the user (livesession._t_select): neither
                                      rule separates stain classes - on NF155 (EMPIAR-11400) the junk classes of stain
                                      specks resolve to 17-21 A, the particle's to 20-25 A, and the default 10 A keeps
                                      none
    Pick region_filter                off (on cryo-EM it is on) - the region map was trained on cryo-EM micrographs only; a
                                      stain Pick job with it on gets a warning (pipeline._movie_summary). The same for
                                      FilamentNet's region_filter (traces cut on contamination)
    Pick template_ctf                 off (on cryo-EM it is on): templates are not multiplied by the micrograph's |CTF|,
                                      which was measured on cryo-EM only and rests on a CTF fit that is often unreliable
                                      on stain
    micrograph panel limits           the stain Curate defaults (no CTF-fit limit): miclimits.state, so an Extract job's
                                      micrograph_limits "panel" (its default) keeps stain micrographs - NF155's 9-11 A
                                      fits were all left out by the 8 A default
    Extract junk_mask                 off (no junk columns): the same region map; MotionCtf junk_mask auto is off on stain

The CTF mode is MotionCtf's `ctf` (fit / flip / none), chosen on its own: stain is often phase-flipped only or run
without a CTF, but some stain data have good rings.
"""
from __future__ import annotations

import dataclasses

# job type -> settings: each value's reason next to it
DEFAULTS: dict[str, dict] = {
    "Pick": dict(dark=False, blob_shape="disk", region_filter=False, template_ctf=False, noise_floor=0.0,
                 min_score=0.0),          # stain: particles brighter than
                                          # the background (PickSettings.dark comment); the automatic blob score was measured on
                                          # cryo-EM only: the plain disk stays; templates are not multiplied by the micrograph's
                                          # |CTF| (measured on six cryo-EM sets only, and a stain micrograph's CTF fit is often
                                          # unreliable - a wrong fit puts the template's zeros at the wrong frequencies; the
                                          # Negative stain preset's value); the automatic blob's floors (noise_floor,
                                          # min_score: measured on cryo-EM only) off
    "ManualPick": dict(dark=False),       # the same switch on every picker
    "ImportPicks": dict(dark=False),      # (the sign of its orientation check)
    "DeepPick": dict(dark=False, start="scratch", region_filter=False),   # the general model has seen cryo-EM only: a new network on stain
    "FilamentPick": dict(dark=False),
    "FilamentNet": dict(dark=False, region_filter=False),   # the region map has seen cryo-EM only (as Pick's)
    "TemplateMatch": dict(dark=False),
    "Curate": dict(max_ctf_fit_a=0.0, drop_failed_ctf=False),    # no CTF-fit limit: few Thon rings, a fit without rings reads 30 A
                                          # (preprocess._fit_resolution), so the default 10 A rejects most stain micrographs
    "Select": dict(mode="wait"),          # the automatic class choice does not work on stain (autoselect.py, the negative-stain set)
    "Extract": dict(junk_mask="off"),     # the region map was trained on cryo-EM only (its auto is off on stain too:
                                          # pipeline.extract_junk_mode; MotionCtf's auto reads its own stain flag)
    "Refine3D": dict(particle_scale=False),   # on by default (measured on cryo-EM only); stain 3D was
                                          # measured without it (NF155 18.4 A): kept as it was
}


def _spec(job_type: str):
    from .jobs import registry
    from .moviejobs import movie_registry
    return {**movie_registry(), **registry()}.get(job_type)


def stain_inputs(project, inputs: dict) -> str:
    """The name of the stain MotionCtf job the given inputs descend from ("" if none is marked stain)."""
    from .jobinputs import parse_ref
    from .pipeline import mic_job_of
    for v in (inputs or {}).values():
        for ref in (v if isinstance(v, (list, tuple)) else [v]):
            if ref in (None, "", 0, "0", "none", "decoy"):
                continue
            try:
                mc = mic_job_of(project, parse_ref(ref)[0])
            except (KeyError, ValueError, TypeError):
                continue
            if mc is not None and mc.params.get("stain"):
                return mc.name
    return ""


# settings a given value makes moot: the stain default is then left out (a DeepPick picking with a network trained
# before trains nothing - start would be refused as a training setting given in network mode, WHEN)
_MOOT = {"DeepPick": {"start": ("network",)}}


def defaults(project, job_type: str, inputs: dict, given: dict | None = None) -> dict:
    """Stain defaults for a new job of this type on these inputs: {settings, source} (empty settings when the inputs
    are not stain or the type has none). Only fields the type's settings have. given: the settings given (_MOOT)."""
    src = stain_inputs(project, inputs)
    sp = _spec(job_type)
    if not src or sp is None or job_type not in DEFAULTS:
        return dict(settings={}, source=src)
    names = {f.name for f in dataclasses.fields(sp.settings)}
    g = {**(inputs or {}), **(given or {})}
    moot = {k for k, by in _MOOT.get(job_type, {}).items()
            if any(str(g.get(b) or "").strip() not in ("", "0", "none", "None") for b in by)}
    return dict(settings={k: v for k, v in DEFAULTS[job_type].items() if k in names and k not in moot}, source=src)
