# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoint of a MotionCtf job's gain card (web/gaincheck.js):

    GET /api/project/gaincheck?job=     the fixed-pattern check's record (gainest.py: per frame shape its windows of
                                        movies, raw / gain-corrected pattern, verdict), the estimated gain's record
                                        (gain estimate: groups, segments, precision, change points), the gain's defect
                                        numbers, and the figures (gain_defects.png, gain_estimate.png) - files only,
                                        nothing computed
"""
from __future__ import annotations

import json
import os


def card(project, job) -> dict:
    """What the gain card shows (a pure read of the job's files and summary). A CTF refit reads no movie and checks no
    gain: its card is that of the job that corrected the motion (ctfrefit.motion_source), as it is now."""
    from . import gainest as ge
    from .ctfrefit import motion_source
    job = motion_source(project, job)
    from .pipeline import GAIN_REPORT, fixed_pattern_summary, window_verdict

    def load(name):
        f = job.find(name)
        if not f:
            return None
        try:
            with open(f, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def fig(name):
        f = job.find(name)
        return project.rel(f) if f and os.path.exists(f) else None

    s = project.summary_of(job)
    check = load(ge.REPORT)
    exp = ge.expected_residual(job) if job.params.get("gain") == ge.ESTIMATE else None
    for g in ((check or {}).get("groups") or {}).values():          # verdicts by today's thresholds (a gain no
        for e in list(g.get("windows") or []) + ([g["current"]] if g.get("current") else []):   # orientation matched:
            window_verdict(e, exp)                                                               # said so, as the summary
    est = load(ge.EST_REPORT)
    if est is not None:
        for g in est.get("groups") or []:
            for seg in g.get("segments") or []:
                f = project.abs(seg["file"])
                seg["exists"] = os.path.exists(f)
                seg["path"] = f
    fp, warning = fixed_pattern_summary(job)             # (today's verdict from the stored numbers)
    return dict(job=job.name, gain=job.params.get("gain") or "",
                **({"gain_off": True} if ge.gain_off(job.params.get("gain")) else {}),   # (other answers as before)
                gain_base=job.params.get("gain_base") or "",
                orientation=job.params.get("gain_orientation"), check=check, estimate=est,
                defects=load(GAIN_REPORT), fixed_pattern=fp, warning=warning, gain_estimated=s.get("gain_estimated"),
                gain_defects=s.get("gain_defects"), figures=dict(defects=fig("gain_defects.png"),
                                                                 estimate=fig("gain_estimate.png")),
                thresholds=dict(uncorrected_pct=ge.UNCORRECTED_PCT, residual_pct=ge.RESIDUAL_PCT, window=ge.CHECK_WINDOW,
                                match_min=ge.MATCH_MIN, noisy_gain=ge.NOISY_GAIN,
                                min_movies=ge.CHECK_MIN))


def router(project_of):
    from fastapi import APIRouter, HTTPException

    from .figjson import _clean

    r = APIRouter(prefix="/api/project")

    @r.get("/gaincheck")
    def gaincheck(job: str):
        prj = project_of()
        try:
            j = prj.job(job)
        except KeyError as e:
            raise HTTPException(404, str(e))
        if j.type != "MotionCtf":
            raise HTTPException(400, f"{j.name} is not a MotionCtf job")
        return _clean(card(prj, j))

    return r
