# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Curate job: which micrographs of a MotionCtf job go on to picking (micrograph curation by
CTF, motion and ice). Each micrograph is judged by its CTF fit (resolution the Thon rings were fitted to, defocus,
astigmatism, fit score, tilt of the local-defocus plane), its motion (total drift, local residual) and its ice
(thickness from the electrons it lost, the 3.7 A water ring): fixed limits where a value has a physical meaning; drift
/ local motion and ice are limited only when asked (a value, or for motion motion_outliers: median + outlier_mad x MAD),
since motion that cost resolution already shows in the CTF fit. The ice thickness is relative to the job's brightest
micrographs, so it moves a little as micrographs are added (the reference is their 98th percentile of exposure).

    cur = curate_job(project, mc, CurateSettings(max_ctf_fit_a=6))
    run_curate(project, cur)                                    # table, figure, summary with the limits used
    pick = pipeline.pick_job(project, mc, PickSettings(..., curate=cur.id))   # only accepted micrographs are picked

The limits are resolved when the job runs and stored in its summary; micrographs added later (more movies, live
collection) are judged against the same limits when the pipeline reaches them (accepted()).

Review (mode "review", the dashboard's default): when its micrographs are there the job waits for the user, who goes
through them with the limits' verdict shown, keeps or rejects any micrograph by hand (set_decision; decisions
override the limits, stored in data/jNNN_decisions.json) and confirms (confirm). Mode "auto": the limits decide at
once. A confirmed job can be opened again (reopen) until a job that uses it has started.

Mode "panel" (the Live session's micrograph gate, livesession.py): the job holds no limits of its own - it follows the
micrograph panel of its MotionCtf job (miclimits.py: the limits of the "Every micrograph" plots and the micrographs
kept or left out there by hand, saved in that job's data/jNNN_miclimits.json, the one place they are kept). It
finishes at once; accepted() reads the panel's verdict whenever a micrograph is judged (miclimits.verdicts, cached
on the file's time and the micrographs' rows), so limits changed on the panel apply to every micrograph a picking job
has not reached yet - also in a picking job already running (it reads its curate job again on every pass).
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd

from . import pathmap
from .jobspec import params_of, settings_of
from .preprocess import ICE_MFP_A, ice_reference, relative_thickness
from .plotstyle import STATUS, T, grid_y, note, plt, themed, title, top
from .project import Job, Project, logged


@dataclass
class CurateSettings:
    mode: str = "review"                # "review": wait for you to go through the micrographs (the limits proposing)
                                        # and confirm; "auto": the limits decide by themselves; "panel": the limits and
                                        # the micrographs kept / left out by hand on its MotionCtf job's micrograph
                                        # panel (miclimits.py), read whenever a micrograph is judged - changed there,
                                        # they apply at once to every micrograph not picked yet (the Live session's
                                        # micrograph gate); the limit settings below are not used
    max_ctf_fit_a: float = 10.0         # reject a CTF fitted only to worse than this (A): Thon rings fade early (thick
                                        # ice, drift, carbon); 0: no limit. Fits between FLAGS' 8 A and this limit are
                                        # flagged and kept (settings version 3; the limit was 8 A, curate.md "Flags")
    min_defocus_a: float = 0.0          # reject nearer to focus than this (A); 0: no limit - micrographs nearer than
                                        # FLAGS' 3,000 A are then flagged and kept (little low-resolution contrast to
                                        # pick; settings version 3, the limit was 3,000 A)
    max_defocus_a: float = 40000.0      # reject further from focus than this (A). Kept as a limit: on EMPIAR-10031
                                        # the 9 micrographs over it (43,300 - 50,050 A) made a worse map than a random
                                        # 2,368 particles (map-model FSC 8-5 A 0.149 vs 0.375), and leaving them out
                                        # beat keeping all (5-4 A 0.308 vs 0.249). Not the CTF search's 50,000 A bound
                                        # (MotionSettings.defocus_max_a): refitted with 80,000 A they kept their
                                        # defocus within 30 A, and the map of their particles was the same (0.152 vs
                                        # 0.147)
    max_astigmatism_a: float = 0.0      # reject a larger defocus difference (A) between the CTF's axes (0: no limit).
                                        # Without one, micrographs over FLAGS' 2,000 A are flagged and kept: on
                                        # EMPIAR-10031 (MAVS filaments, 100 micrographs, fits 3.5 - 6.5 A) the 2,000 A
                                        # limit left out 51 micrographs holding 52 % of the deposited filaments; at
                                        # a refinement's fixed poses, defocus limits kept, leaving them out too
                                        # (8,192 -> 3,945 particles) lowered map-model FSC 5-4 A 0.308 -> 0.263, CC_mask
                                        # 0.797 -> 0.788 (3J6J, the better hand; the other hand the same order). Curate
                                        # jobs made before settings version 2 keep their 2,000 A limit
    min_ctf_score: float = 0.0          # reject a lower CTF fit score (0: no limit; imported micrographs: the score of
                                        # the program that fitted them, none when the file has none - never rejected)
    min_phase_shift_deg: float | None = None  # reject a smaller phase shift (degrees). Empty leaves the lower end open.
    max_phase_shift_deg: float | None = None  # reject a larger phase shift (degrees). Empty leaves the upper end open.
    drop_failed_ctf: bool = True        # reject a micrograph whose CTF fit failed with no Thon ring agreeing or its
                                        # defocus at a bound of the search (pipeline.ctf_fit_failed, FAILED_DROPPED):
                                        # a limit, not a flag - an untrusted CTF is not a judgment call. These are the
                                        # fits the earlier 3,000 A defocus / 8 A CTF-fit limits left out; a fit failed
                                        # only by the halves' test is kept as before (no evidence for a drop). With ctf
                                        # flip too: such a fit is not phase-flipped (defocus 0), and it is left out by
                                        # the fit it failed (Stats ctf_failed_fit), with its reason named ("CTF fit
                                        # failed: ...": review rows, micrographs.csv, summary ctf_failed_by / its note,
                                        # the Live gate's card) - older jobs kept it. Off on negative
                                        # stain (stain.DEFAULTS: fits without rings are common there and were kept).
                                        # Settings version 3; older jobs: off
    min_ctf_rings: float = 0.0          # reject fewer Thon rings in the CTF fit band (preprocess.ctf_rings; 0: no limit;
                                        # 2: what MotionCtf warns about - close to focus the defocus is not constrained,
                                        # TMV's 14 checked fits below 2 rings were all wrong). Micrographs of older
                                        # MotionCtf jobs have no count: never rejected by it
    max_ctf_tilt_deg: float = 0.0       # reject a steeper local-defocus plane (patch CTF; deg; 0: no limit)
    max_drift_a: float = 0.0            # reject a longer total drift (A); 0: automatic (with motion_outliers) or none
    max_local_rms_a: float = 0.0        # reject a larger local (patch) motion residual (A); 0: automatic or none
    min_ice_a: float = 0.0              # reject thinner ice (A above the job's thinnest; from the electrons each
                                        # micrograph lost, preprocess.relative_thickness; 0: no limit): the brightest
                                        # micrographs are often empty or broken holes (no Thon rings): few of their
                                        # particles survive 2D classification and their CTF fits are poor
    max_ice_a: float = 0.0              # reject thicker ice (A above the thinnest; 0: no limit): on thick ice the CTF
                                        # fit resolution falls
    max_ice_ring: float = 0.0           # reject a stronger water ring (% over the background at 3.7 A,
                                        # preprocess.ice_ring; 0: no limit) - for micrographs without counts
    motion_outliers: bool = False       # automatic drift / local-motion limits (median + outlier_mad x MAD). Off by
                                        # default: motion that cost resolution shows in the CTF fit, which already
                                        # limits; on a 1,000-movie test set the automatic limits rejected micrographs
                                        # only for motion although their CTF fits were good and their particles plainly
                                        # visible
    outlier_mad: float = 5.0            # automatic limits: this many robust sd (1.4826 x MAD) above the median

    VERSION: ClassVar[int] = 3          # 2: astigmatism flagged (FLAGS), not limited, by default. 3: defocus under
                                        # 3,000 A flagged, not limited; the CTF-fit limit 10 A with 8 - 10 A flagged.
                                        # An older job without a stored value keeps the defaults it was made with
                                        # (LEGACY_LIMITS; jobs store every value, so this is for hand-made params)

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        p = dict(params)
        for k, v in LEGACY_LIMITS.get(max(1, min(int(from_version), cls.VERSION - 1)), {}).items():
            p.setdefault(k, v)
        return p


# the defaults that changed, by the settings version that had them (default_limits(version=), migrate): a job of
# that version keeps them (Curate, by its stored values; Extract's micrograph gate: miclimits._defaults_version)
LEGACY_LIMITS = {1: dict(max_astigmatism_a=2000.0, min_defocus_a=3000.0, max_ctf_fit_a=8.0, drop_failed_ctf=False),
                 2: dict(max_astigmatism_a=0.0, min_defocus_a=3000.0, max_ctf_fit_a=8.0, drop_failed_ctf=False)}

# Values a micrograph is FLAGGED for by default: kept, counted (Curate's summary, the micrograph panel, the Live gate's
# card, the MotionCtf and Extract summaries) and named, so the user can leave them out with a limit (a limit set on
# the statistic replaces its flag). A default only drops micrographs where dropping is shown to help; for these the
# EMPIAR panel showed the opposite (curate.md "Flags"): astigmatism over 2,000 A left out 51 of 100 EMPIAR-10031
# micrographs (MAVS filaments, fits 3.5 - 6.5 A, 52 % of the deposited filaments; 0 micrographs on 10025, 10028,
# 10097, 10216, 10345, 10444, 10671, 13508, 11400).
# Defocus nearer to focus than 3,000 A: flagged since settings version 3 (the 10216 panel entry lost 3 micrographs at
# 2,855 - 2,896 A with 5.9 A fits, 2.8 % of the deposited particles). CTF fit worse than 8 A: flagged up to the limit
# (FLAG_UNDER_LIMIT; numbers in curate.md "Flags").
FLAGS = {"astigmatism_a": (None, 2000.0), "defocus_a": (3000.0, None), "ctf_fit_a": (None, 8.0)}
# the flags of older settings versions (flags_for): an Extract job made then counts what it flagged then
FLAGS_OF = {1: {}, 2: {"astigmatism_a": (None, 2000.0)}}
FLAG_UNDER_LIMIT = {"ctf_fit_a"}   # flagged only between the flag and a looser limit: without a limit (negative stain,
                                   # whose fits read 30 A) nothing is flagged

# statistic: (column, the settings that limit it from below / above)
_LIMITS = dict(ctf_fit_a=(None, "max_ctf_fit_a"), defocus_a=("min_defocus_a", "max_defocus_a"),
               astigmatism_a=(None, "max_astigmatism_a"), ctf_score=("min_ctf_score", None),
               phase_shift_deg=("min_phase_shift_deg", "max_phase_shift_deg"),
               ctf_tilt_deg=(None, "max_ctf_tilt_deg"), drift_a=(None, "max_drift_a"),
               local_rms_a=(None, "max_local_rms_a"), ice_a=("min_ice_a", "max_ice_a"),
               ice_ring=(None, "max_ice_ring"), ctf_rings=("min_ctf_rings", None), ctf_failed=(None, "drop_failed_ctf"))
# on / off statistics (a bool setting; column 1 = the micrograph has it): limit [None, 0.5] when on - not plotted
_SWITCHES = {"ctf_failed"}
_AUTO = ("max_drift_a", "max_local_rms_a")
_LABEL = dict(ctf_fit_a="CTF fit resolution (Å)", defocus_a="defocus (Å)", astigmatism_a="astigmatism (Å)",
              ctf_score="CTF fit score", ctf_tilt_deg="local-defocus tilt (deg)", drift_a="total drift (Å)",
              local_rms_a="local motion residual (Å)", ice_a="ice thickness (Å above the thinnest)",
              ice_ring="water ring at 3.7 Å (%)", ctf_rings="Thon rings in the CTF fit band",
              phase_shift_deg="phase shift (°)", ctf_failed="CTF fit failed (untrusted)")


# A tilted micrograph's CTF fit cannot reach finer than its defocus spread allows: over a spread dz (A) across the
# micrograph the CTF phase pi lambda dz / d^2 changes by pi at d = sqrt(lambda dz), and the Thon rings average out
# there. EMPIAR-10097 (influenza HA on 40 deg tilted grids, 100 micrographs, 300 kV): every global fit was 8.7 -
# 10.9 A and fit / sqrt(lambda dz) = 0.89 - 1.25 (median 0.99), so the default 8 A limit left out all 100, though the
# authors' particles on our CTF reached 6.6 A. Untilted panel sets (10025, 10028, 10216, 10345, 10444, 10671, 10031):
# sqrt(lambda dz) <= 6.9 A, planes steeper than 15 deg there with z < 4 (noise) or a floor x 1.3 under 9 A. So the
# CTF-fit limit of a micrograph whose local-defocus plane is believable (z >= TILT_FIT_Z, tilt >= TILT_FIT_MIN_DEG,
# also beyond preprocess.MAX_TILT_DEG, where the particles get the plane only on a tilted collection:
# pipeline.tilt_verdict) is max(limit, TILT_FIT_MARGIN x sqrt(lambda dz)): the fit is judged against what its geometry
# allows. This only loosens a limit, one micrograph at a time: on one of our untilted data sets 47 of 5,056 micrographs
# have such a plane (false: CtfRefine reads them flatter), which gets them a looser CTF-fit limit here and nothing else.
TILT_FIT_MARGIN = 1.3
TILT_FIT_Z = 5.0
TILT_FIT_MIN_DEG = 15.0


def defocus_spread_a(patch) -> float | None:
    """The defocus range (A) across a micrograph by its local-defocus plane (MotionCtf's Stats / meta ctf_patch:
    plane (a, bx, by), plane_se, centre_a = half the micrograph's size in A), when the plane is believable (slope over
    TILT_FIT_Z standard errors, tilt >= TILT_FIT_MIN_DEG); None otherwise."""
    if not isinstance(patch, dict):
        return None
    try:
        _, bx, by = (float(v) for v in patch["plane"])
        _, sx, sy = (float(v) for v in patch["plane_se"])
        cx, cy = (float(v) for v in patch["centre_a"])
    except (KeyError, TypeError, ValueError):
        return None
    slope, se = float(np.hypot(bx, by)), float(np.hypot(sx, sy)) / np.sqrt(2)
    if not (np.isfinite(slope) and np.isfinite(se)) or slope <= TILT_FIT_Z * se \
            or np.degrees(np.arctan(slope)) < TILT_FIT_MIN_DEG:
        return None
    return abs(bx) * 2 * cx + abs(by) * 2 * cy


def tilt_fit_floor(patch, kv: float) -> float | None:
    """The CTF-fit limit a tilted micrograph is held to at least (A): TILT_FIT_MARGIN x sqrt(lambda dz); None for a
    micrograph without a believable tilt."""
    dz = defocus_spread_a(patch)
    if dz is None:
        return None
    from .engine import Optics
    lam = Optics(float(kv or 300.0), 2.7, 0.1).wavelength
    return round(TILT_FIT_MARGIN * float(np.sqrt(lam * dz)), 2)


# The I/O thread writes the row after the movie chain has already judged it.
_pending: dict = {}  # (project root, MotionCtf id) -> movie id -> pending catalog row
_pending_lk = threading.Lock()


def _pending_key(mc: Job):
    return os.path.abspath(mc.root), mc.id


def pending_ids(mc: Job) -> set[int]:
    """Movie ids with an uncommitted measurement in this worker."""
    with _pending_lk:
        return set(_pending.get(_pending_key(mc), ()))


def note_pending(mc: Job, movie_id: int, stem: str, ctf, meta: dict | None):
    """A micrograph whose catalog row (Project.add_micrograph's arguments ctf, meta) is on its way: micrograph_table
    reads it as if it were written, so a Curate job / the panel's limits judge it at once (forget_pending when written)."""
    row = dict(movie_id=int(movie_id), stem=str(stem),
               defocus_u=ctf.defocus_u if ctf else None, defocus_v=ctf.defocus_v if ctf else None,
               ctf_fit_res=ctf.fit_res_a if ctf else None,
               meta=json.dumps(meta or {}, default=str))     # (as add_micrograph stores it: the same values read back)
    with _pending_lk:
        _pending.setdefault(_pending_key(mc), {})[int(movie_id)] = row


def forget_pending(mc: Job, movie_id: int | None = None):
    """The row is in the catalog (or the run ended: movie_id None = every one of the job)."""
    key = _pending_key(mc)
    with _pending_lk:
        rows = _pending.get(key, {})
        if movie_id is not None:
            rows.pop(int(movie_id), None)
        if movie_id is None or not rows:
            _pending.pop(key, None)


def _with_pending(project: Project, mc: Job, movies=None) -> pd.DataFrame:
    """project.micrographs(mc, movies) and the rows of this process's micrographs not written yet. The pending rows
    are taken first: a row leaves them only after its commit, so none is missed between the two reads."""
    want = None if movies is None else {int(m) for m in movies}
    with _pending_lk:
        pend = [r for m, r in _pending.get(_pending_key(mc), {}).items() if want is None or m in want]
    mi = project.micrographs(mc, movies)
    if not pend:
        return mi
    # During a rebuild the pending measurement supersedes the previous catalog row.
    mi = mi[~mi["movie_id"].isin([r["movie_id"] for r in pend])]
    cols = ["movie_id", "stem", "defocus_u", "defocus_v", "ctf_fit_res", "meta"]

    def typed(f):                                # (numbers as float64 on both sides: a pending row without CTF holds
        f = f[cols].copy()                       # None, and pandas 3 no longer leaves an all-None column, or an empty
        f["movie_id"] = f["movie_id"].astype(np.int64)    # table, out of the joined column's type - defocus read as
        for c in cols[2:5]:                               # object, where pandas 2 gave float64)
            f[c] = pd.to_numeric(f[c], errors="coerce").astype(np.float64)
        return f
    out = pd.concat([f for f in (typed(mi), typed(pd.DataFrame(pend, columns=cols))) if len(f)], ignore_index=True)
    return out.sort_values("movie_id", kind="stable").reset_index(drop=True)


def _metas(col) -> list[dict]:
    return [json.loads(m or "{}") if isinstance(m, str) else (m or {}) for m in col]


def _values(meta: list[dict], k: str) -> np.ndarray:
    return np.array([np.nan if m.get(k) is None else float(m.get(k)) for m in meta], float)


def micrograph_table(project: Project, mc, movies=None, job_ice: bool = True) -> pd.DataFrame:
    """One row per micrograph of a MotionCtf job (movies: only these movie ids): movie_id, stem and the statistics judged.
    The ice thickness is above the job's thinnest ice (all its micrographs, also with movies given; job_ice False:
    above the thinnest of these movies - not to read every row when no ice limit is asked for). Micrographs made in
    this process whose catalog row is not written yet are included (note_pending). The CTF score 0 of micrographs
    imported with their CTF (given_ctf) is no score (_scores)."""
    mc = project.job(mc)
    mi = _with_pending(project, mc, movies)
    meta = _metas(mi["meta"])

    def g(k):
        return _values(meta, k)
    mfp = mc.params.get("ice_mfp_a", ICE_MFP_A)
    e = g("exposure_e_a2")
    if movies is not None and job_ice:               # the reference from every micrograph of the job
        ref = ice_reference(_values(_metas(_with_pending(project, mc)["meta"]), "exposure_e_a2"))
        ice = np.full(len(e), np.nan)
        ok = np.isfinite(e) & (e > 0)
        if ref is not None and mfp:
            ice[ok] = mfp * np.log(ref / e[ok])
    else:
        ice = relative_thickness(e, mfp)
    du, dv = mi["defocus_u"].to_numpy(float), mi["defocus_v"].to_numpy(float)
    kv = mc.params.get("kv") or 300.0
    return pd.DataFrame(dict(movie_id=mi["movie_id"].to_numpy(int), stem=mi["stem"].to_numpy(),
                             ctf_fit_a=mi["ctf_fit_res"].to_numpy(float), defocus_a=(du + dv) / 2,
                             astigmatism_a=np.abs(du - dv), phase_shift_deg=g("phase_shift_deg"),
                             ctf_score=_scores(g("ctf_score"), mc), ctf_tilt_deg=g("ctf_tilt_deg"),
                             drift_a=g("motion_path_a"),
                             local_rms_a=g("local_rms_a"), ice_a=ice, ice_ring=g("ice_ring"),
                             ctf_rings=_rings(meta, g("ctf_rings")),
                             ctf_failed=_failed_dropped(meta, (du + dv) / 2, mc),
                             ctf_failed_why=[failed_reason(m) for m in meta],
                             ctf_fit_floor_a=[np.nan if (f := tilt_fit_floor(m.get("ctf_patch"), kv)) is None else f
                                              for m in meta])).pipe(_no_ctf, mc, meta)


def _scores(v: np.ndarray, mc) -> np.ndarray:
    """CTF fit scores; of micrographs imported with their CTF (given_ctf) exactly +0 is no score (an import stores a
    missing score as 0); a negative one (-0.0 too: a small negative rounded) is a score and judged."""
    if mc.params.get("given_ctf"):
        v = np.where((v == 0) & ~np.signbit(v), np.nan, v)
    return v


def _table(project: Project, job: Job, movies=None) -> pd.DataFrame:
    """A Curate job's micrograph table."""
    return micrograph_table(project, job.params["micrographs"], movies)


def supported_phase_fit(meta: dict) -> bool:
    """The decoy-tested windows support this plate fit even with few rings in the fit band."""
    from .preprocess import NULL_SKIP_WINDOWS
    return meta.get("phase_shift_deg") is not None and int(meta.get("ctf_windows") or 0) >= NULL_SKIP_WINDOWS


def _rings(meta: list, rings: np.ndarray) -> np.ndarray:
    """The Thon-ring counts min_ctf_rings judges: a phase plate's fit (phase_plate fit, Stats ctf_windows) whose
    decoy-tested ring windows hold (preprocess.NULL_SKIP_WINDOWS, the fit resolution's own evidence, to Nyquist) is
    not judged by its count in the band (NaN: never rejected by it) - near focus a phase plate's spectrum has few rings
    in the band and a right fit (pipeline.ctf_warning says nothing about them either)."""
    held = np.array([supported_phase_fit(m) for m in meta], bool)
    return np.where(held, np.nan, rings) if held.any() else rings


def _failed_dropped(meta: list, defocus: np.ndarray, mc) -> list[float]:
    """Per micrograph 1.0 when its CTF fit failed in a way drop_failed_ctf leaves out (pipeline.FAILED_DROPPED: no Thon
    rings, defocus at a search bound), else 0.0. A micrograph of an older MotionCtf job has the reason without its
    code (Stats ctf_failed_code): counted only when its defocus is at a bound of the job's search range."""
    bounds = failed_bounds(mc)
    return [1.0 if failed_drops(m, d, bounds) else 0.0 for m, d in zip(meta, defocus)]


def failed_bounds(mc) -> tuple[float, float]:
    """The defocus at or beyond which an older job's failed fit without a code is at a bound of its search."""
    from .pipeline import BOUND_RATIO, MotionSettings
    lo = float(mc.params.get("defocus_min_a") or MotionSettings.defocus_min_a)
    hi = float(mc.params.get("defocus_max_a") or MotionSettings.defocus_max_a)
    return lo * BOUND_RATIO, hi / BOUND_RATIO


def failed_drops(m: dict, d: float, bounds: tuple) -> bool:
    """drop_failed_ctf's rule for one micrograph (Stats m, defocus d): failed with a FAILED_DROPPED code, or without a
    code with the defocus the fit found (_failed_defocus) at a bound. The one rule of Curate, the Extract gate and the
    micrograph panel's page (micview gives each row ctf_failed_drop from it)."""
    from .pipeline import FAILED_DROPPED
    if not m.get("ctf_failed"):
        return False
    if m.get("ctf_failed_code"):
        return m["ctf_failed_code"] in FAILED_DROPPED
    d = _failed_defocus(m, d)
    return bool(np.isfinite(d) and (d <= bounds[0] or d >= bounds[1]))


def _failed_defocus(m: dict, d) -> float:
    """The defocus a failed fit found: with ctf flip the fitted one kept in Stats ctf_failed_fit (the micrograph's own
    defocus was set to 0 so that it is not phase-flipped), else the micrograph's."""
    ff = m.get("ctf_failed_fit") or {}
    if ff.get("defocus_u") is not None and ff.get("defocus_v") is not None:
        return 0.5 * (float(ff["defocus_u"]) + float(ff["defocus_v"]))
    return float("nan") if d is None else float(d)


FAILED_WORDS = {"rings": "no Thon rings agree with the fit", "bound": "defocus at a bound of the search range",
                "coarse": "pixel too coarse to measure defocus (no CTF zero inside the fit band)"}


def failed_reason(m: dict) -> str:
    """"CTF fit failed: <why>" for a micrograph's Stats (pipeline.ctf_fit_failed's reason), "" without one."""
    why = str(m.get("ctf_failed") or "")
    return f"CTF fit failed: {why}" if why else ""


def failed_counts(reasons) -> dict:
    """{reason in words: micrographs} of the "CTF fit failed: ..." reasons of the micrographs the rule left out
    (dropped_reasons): FAILED_WORDS by the reason's code, else the reason itself."""
    from .pipeline import ctf_failed_code
    out: dict = {}
    for w in reasons:
        r = str(w).split(": ", 1)[-1]
        k = FAILED_WORDS.get(ctf_failed_code(r), r)
        out[k] = out.get(k, 0) + 1
    return out


def dropped_reasons(df: pd.DataFrame, why, keep) -> list[str]:
    """The ctf_failed_why of the rejected micrographs whose fit the rule judges failed: ctf_failed among the limits'
    reasons (the rule on), rejected in the end - also when by hand, as rejected_by counts them (and the panel's
    miclimits.failed_reasons alike)."""
    if "ctf_failed_why" not in df:
        return []
    return [w for w, r, k in zip(df["ctf_failed_why"].astype(str), why, keep)
            if not k and "ctf_failed" in str(r).split(", ")]


def _failed_keys(fcount: dict) -> dict:
    """ctf_failed_by / ctf_failed_note of a summary when the rule left micrographs out (none: not there, as before)."""
    return dict(ctf_failed_by=fcount, ctf_failed_note=failed_text(fcount)) if fcount else {}


def failed_text(counts: dict) -> str:
    """"3 micrographs left out because their CTF fit failed (no Thon rings agree with the fit: 2; ...)" ("" none)."""
    if not counts:
        return ""
    n = sum(counts.values())
    parts = "; ".join(f"{k}: {v:,}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
    return (f"{n:,} micrograph{'s' * (n != 1)} left out because {'their' if n != 1 else 'its'} CTF fit failed "
            f"({parts}): an untrusted CTF is not used (Curate drop_failed_ctf)")


def _no_ctf(df: pd.DataFrame, mc, meta: list | None = None) -> pd.DataFrame:
    """A MotionCtf job without a CTF (ctf none): its CTF statistics are no measurements (defocus 0), so missing - and a
    missing value never rejects (judge). The same for the defocus of a micrograph whose untrusted fit was set to 0 so
    that it is not phase-flipped (ctf flip, pipeline._distrust: Stats ctf_failed_fit): 0 is no measurement, and the
    defocus limits would otherwise leave it out though its images are used as they are."""
    if meta is not None and len(meta) == len(df):
        zero = np.array([bool(m.get("ctf_failed_fit")) for m in meta], bool) & (df["defocus_a"].to_numpy(float) == 0)
        df["ctf_unflipped"] = zero.astype(float)     # (flagged: with the rule off such a fit is flagged as before)
        if zero.any():                               # (the failed fit itself is judged as with ctf fit: ctf_failed)
            df.loc[zero, ["defocus_a", "astigmatism_a"]] = np.nan
            if mc.params.get("stain") and "ctf_failed" in df:    # negative stain: kept, not phase-flipped, as
                df.loc[zero, "ctf_failed"] = 0.0                 # before (failed_drops_row: the page alike)
    if str(mc.params.get("ctf") or "fit") == "none":
        for c in ("ctf_fit_a", "defocus_a", "astigmatism_a", "ctf_score", "ctf_tilt_deg", "ctf_rings", "ctf_fit_floor_a",
                  "ctf_failed", "phase_shift_deg"):
            df[c] = np.nan
        if "ctf_failed_why" in df:
            df["ctf_failed_why"] = ""
    return df


def _bound(col, value):
    """A phase range can cross zero, so only an empty bound opens that side."""
    if value is None or value == "":
        return None
    v = float(value)
    return v if v or col == "phase_shift_deg" else None


def limits(s: CurateSettings, df: pd.DataFrame) -> dict:
    """Resolved limits {statistic: [low or None, high or None]}; automatic ones from the data in df."""
    out = {}
    for col, (lo, hi) in _LIMITS.items():
        a = getattr(s, lo) if lo else 0.0
        b = getattr(s, hi) if hi else 0.0
        if col in _SWITCHES:
            b = 0.5 if b else 0.0
        if hi in _AUTO and not b and s.motion_outliers:
            v = df[col].to_numpy(float)
            v = v[np.isfinite(v)]
            if len(v) >= 10:
                med = float(np.median(v))
                b = med + s.outlier_mad * max(1.4826 * float(np.median(np.abs(v - med))), 1e-3 * abs(med), 1e-6)
        out[col] = [_bound(col, a), _bound(col, b)]
    return out


def judge(df: pd.DataFrame, lim: dict) -> tuple[np.ndarray, list[str]]:
    """(accepted mask, reason per micrograph: '' or the failed criteria). A missing value never rejects. The CTF-fit
    limit of a tilted micrograph is at least its tilt floor (column ctf_fit_floor_a: tilt_fit_floor)."""
    bad = {}
    for col, (lo, hi) in lim.items():
        if col not in df:                            # a table without that statistic
            continue
        v = df[col].to_numpy(float)
        f = np.zeros(len(v), bool)
        if lo is not None:
            f |= np.isfinite(v) & (v < lo)
        if hi is not None:
            top = np.full(len(v), float(hi))
            if col == "ctf_fit_a" and "ctf_fit_floor_a" in df:
                fl = df["ctf_fit_floor_a"].to_numpy(float)
                top = np.where(np.isfinite(fl), np.maximum(top, fl), top)
            f |= np.isfinite(v) & (v > top)
        bad[col] = f
    reasons = [", ".join(c for c in bad if bad[c][i]) for i in range(len(df))]
    return np.array([not r for r in reasons], bool), reasons


def flag_limits(lim: dict, flags: dict | None = None) -> dict:
    """The flags {statistic: [lo, hi]} that apply under these limits: FLAGS on each side where the limit is open or
    looser than the flag (a limit at the flag or inside it replaces the flag: what it leaves out is left out, not
    flagged; a looser one leaves the band between them flagged). FLAG_UNDER_LIMIT statistics are flagged only below a
    limit (the band), never without one."""
    out = {}
    for col, (flo, fhi) in (FLAGS if flags is None else flags).items():
        lo, hi = (list(lim.get(col) or [None, None]) + [None, None])[:2]
        under = col in FLAG_UNDER_LIMIT
        f = [flo if flo is not None and ((lo is None and not under) or (lo is not None and lo < flo)) else None,
             fhi if fhi is not None and ((hi is None and not under) or (hi is not None and hi > fhi)) else None]
        if f != [None, None]:
            out[col] = f
    return out


def flags_for(version: int | None = None) -> dict:
    """The flags of a settings version (FLAGS_OF; None: today's FLAGS)."""
    return FLAGS if version is None else FLAGS_OF.get(int(version), FLAGS)


def flagged(df: pd.DataFrame, lim: dict, flags: dict | None = None) -> list[str]:
    """Per micrograph the statistics it is flagged for ("astigmatism_a", or ""): beyond a flag that applies
    (flag_limits) - kept all the same. A missing value is never flagged, nor a micrograph whose CTF fit failed
    (ctf_failed: left out by drop_failed_ctf, or kept by an older job's settings - its values are not measurements)."""
    fl = flag_limits(lim, flags)
    if not fl or not len(df):
        return [""] * len(df)
    why = judge(df, fl)[1]
    if "ctf_failed" in df:                           # a failed fit left out: its values are no measurements
        bad = df["ctf_failed"].to_numpy(float) > 0.5
        if (lim.get("ctf_failed") or [None, None])[1] is None and "ctf_unflipped" in df:
            bad &= df["ctf_unflipped"].to_numpy(float) < 0.5     # rule off: a flip fit not phase-flipped is flagged
        why = ["" if b else w for w, b in zip(why, bad)]  # as before the rule took it (its values: the fit's, kept)
    return why


def flag_counts(why, keep=None) -> dict:
    """{statistic: micrographs flagged for it} (only the kept ones when keep is given)."""
    out: dict = {}
    for i, w in enumerate(why):
        if not w or (keep is not None and not keep[i]):
            continue
        for c in str(w).split(", "):
            out[c] = out.get(c, 0) + 1
    return out


def flag_words(col: str, side) -> str:
    """"astigmatism over 2,000 Å"."""
    lab = _LABEL.get(col, col)
    name, unit = (lab.split(" (", 1) + [""])[:2]
    unit = unit.rstrip(")")
    lo, hi = (list(side) + [None, None])[:2]
    rng = " or ".join(x for x in (f"under {lo:,g}" if lo is not None else "", f"over {hi:,g}" if hi is not None else "")
                      if x)
    return f"{name} {rng}" + (f" {unit}" if unit and unit != "%" else unit)


def flag_text(counts: dict, lim: dict | None = None, total: int | None = None, where: str = "",
              n: int | None = None, flags: dict | None = None) -> str:
    """"42 of 100 micrographs flagged and kept (astigmatism over 2,000 Å: 42) - ..." ("" when none). n: the
    micrographs flagged (one can be flagged for several statistics; default: the largest count)."""
    if not counts:
        return ""
    fl = flag_limits(lim or {}, flags)
    parts = [f"{flag_words(c, fl.get(c, FLAGS.get(c, (None, None))))}: {k:,}"
             for c, k in sorted(counts.items(), key=lambda kv: -kv[1])]
    n = max(counts.values()) if n is None else int(n)
    head = f"{n:,} of {total:,} micrographs" if total else f"{n:,} micrograph{'s' * (n != 1)}"
    return (f"{head} flagged and kept ({'; '.join(parts)}): not left out, as leaving them out was not shown to help - "
            f"{where or 'a limit on the micrograph panel or a Curate job'} leaves them out")


def settings_for(lim: dict) -> dict:
    """The settings that make these limits {statistic: [low or None, high or None]} (the inverse of limits(); a
    missing bound is 0 except for signed phase shifts, where it is None). Unknown statistics
    are an error: a limit the job could not apply must not pass silently."""
    bad = set(lim) - set(_LIMITS)
    if bad:
        raise ValueError(f"no Curate limit on {sorted(bad)} (known: {sorted(_LIMITS)})")
    out = {}
    for col, (lo, hi) in _LIMITS.items():
        a, b = (list(lim.get(col) or [None, None]) + [None, None])[:2]
        for name, v in ((lo, a), (hi, b)):
            if name:
                if col in _SWITCHES:
                    out[name] = v is not None
                else:
                    out[name] = float(v) if v is not None else (None if col == "phase_shift_deg" else 0.0)
    return out


def default_limits(stain: bool = False, legacy: bool = False, version: int | None = None) -> dict:
    """{statistic: [low, high]} of a Curate job with the default settings; stain: with the negative-stain ones over
    them (stain.DEFAULTS: no CTF-fit limit), as a Curate job made on stain micrographs starts. version: the defaults of
    that settings version (LEGACY_LIMITS) - legacy = version 1 (astigmatism, defocus 3,000 A and CTF fit 8 A limited)."""
    v = 1 if legacy and version is None else version
    s = CurateSettings(**(LEGACY_LIMITS.get(int(v), {}) if v is not None else {}))
    if stain:
        from .stain import DEFAULTS
        s = CurateSettings(**{**s.__dict__, **DEFAULTS.get("Curate", {})})
    return limits(s, pd.DataFrame())


def curate_job(project: Project, micrographs, s: CurateSettings, label: str = "", decisions: dict | None = None) -> Job:
    """A new Curate job of a MotionCtf job's micrographs; decisions {movie_id: keep} = the user's verdicts given
    beforehand (the micrograph panel's micrographs kept or left out by hand), which override the limits."""
    mc = project.job(micrographs)
    if mc.type != "MotionCtf":
        raise ValueError(f"{mc.name} is not a MotionCtf job")
    j = project.new_job("Curate", dict(params_of(s), micrographs=mc.id), [mc],
                        label or f"ctf{s.max_ctf_fit_a:g}A_on{mc.id:03d}")
    if decisions:
        _save_decisions(j, {int(k): bool(v) for k, v in decisions.items()})
    return j


def seed_decisions(job: Job, d: dict):
    """The user's verdicts {movie_id: keep} written into a job that has not run yet (set_decision needs a waiting
    one): a Curate job made from the micrograph panel with micrographs kept or left out there by hand."""
    if job.status in ("finished", "failed", "cancelled"):
        raise ValueError(f"{job.name} is {job.status}: open it again to change the micrographs")
    _save_decisions(job, {int(k): bool(v) for k, v in d.items()})


def decisions(job: Job) -> dict:
    """The user's own verdicts {movie_id: True (keep) / False (reject)}, which override the limits."""
    p = job.find("decisions.json")
    if p is None:
        return {}
    with open(p, encoding="utf-8") as fh:
        return {int(k): bool(v) for k, v in json.load(fh).items()}


def _save_decisions(job: Job, d: dict):
    tmp = job.out("decisions.json") + f".tmp{os.getpid()}_{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({str(k): bool(v) for k, v in sorted(d.items())}, fh)
    pathmap.replace(tmp, job.out("decisions.json"))


def is_panel(job: Job) -> bool:
    """A Curate job that follows its MotionCtf job's micrograph panel (mode "panel")."""
    return job.type == "Curate" and str(job.params.get("mode") or "") == "panel"


def is_live(job: Job) -> bool:
    """A Curate job that is a Live session's micrograph gate (param live, set by livesession._t_micgate) and has run:
    its limits and the user's verdicts change at any time (set_live_settings, set_decision), applied at once to every
    micrograph - the pick stage's job reads its verdicts on every pass - and it judges each new micrograph as Motion &
    CTF makes it (refresh_live keeps its numbers). Not a one-time review: no confirm, no reopen."""
    return job.type == "Curate" and bool(job.params.get("live")) and job.status == "finished"


LIMIT_SETTINGS = tuple(n for lo, hi in _LIMITS.values() for n in (lo, hi) if n) + ("motion_outliers", "outlier_mad")


def current_settings(project: Project, job: Job) -> dict:
    """The limit settings a Curate job judges by now ({setting: value}, as in settings_for): its own, or (mode panel) its
    MotionCtf job's micrograph panel's limits as settings."""
    if is_panel(job):
        from . import miclimits as ml
        st = ml.state(project, job.params["micrographs"])
        return dict(settings_for(ml.judge_limits(st)),
                    motion_outliers=False, outlier_mad=CurateSettings.outlier_mad)
    s = settings_of(job, CurateSettings)
    return {k: getattr(s, k) for k in LIMIT_SETTINGS}


def set_live_settings(project: Project, job, settings: dict) -> dict:
    """New limits for a Live micrograph gate ({setting: value} of CurateSettings' limits), applied at
    once to every micrograph made so far and to come: mode panel writes them on its MotionCtf job's micrograph panel
    (miclimits.save, the one place a panel gate's limits are kept); a live Curate (review / auto: is_live) gets them
    as its settings and every micrograph judged again (its table, figure and summary; the picking job given it reads
    the new verdicts on its next pass - curate.revision). The user's own verdicts (decisions.json) still win.
    Returns review()."""
    job = project.job(job)
    bad = set(settings) - set(LIMIT_SETTINGS)
    if bad:
        raise ValueError(f"no Curate limit {sorted(bad)} (limits: {', '.join(LIMIT_SETTINGS)})")
    if is_panel(job) and "drop_failed_ctf" in settings:
        from . import miclimits as ml
        now = settings_for(ml.judge_limits(ml.state(project, job.params["micrographs"])))["drop_failed_ctf"]
        if bool(settings["drop_failed_ctf"]) != bool(now):
            raise ValueError(f"{job.name} follows a micrograph panel, whose failed-CTF-fit rule is fixed "
                             f"(drop_failed_ctf {now}): make a Curate job in mode review or auto to change it")
    from . import audit
    before = current_settings(project, job)
    if is_panel(job):
        from . import miclimits as ml
        inv = {c: col for col, c in ml.COLUMNS.items()}
        st = ml.state(project, job.params["micrographs"])
        lim = {}
        for stat, (lo, hi) in _LIMITS.items():
            for side, name in ((0, lo), (1, hi)):
                if name and name in settings and stat in inv:
                    cur = lim.setdefault(inv[stat], list(st["limits"].get(inv[stat]) or [None, None]))
                    cur[side] = _bound(stat, settings[name])
        ml.save(project, job.params["micrographs"], limits=lim)
        refresh_live(project, project.job(job.id), force=True)
    else:
        if not is_live(job):
            raise ValueError(f"{job.name} is {job.status}: only a Live session's micrograph gate changes its limits "
                             "after it has run (open it again, or make a new Curate job)")
        from .jobspec import coerce
        vals = coerce(CurateSettings, dict(settings))
        project.update_params(job, **vals)
        j = project.job(job.id)
        summ = _judged(project, j)
        _write_live(project, j, summ)
    audit.record(project, "curation.limits_changed", job, before=before, after=current_settings(project,
                                                                                                project.job(job.id)))
    return review(project, job.id)


_live_at: dict = {}     # (project root, job id) -> (micrographs, decisions mtime, time) of the last refresh_live
LIVE_REFRESH_S = 30.0


def _write_live(project: Project, job: Job, summ: dict):
    old = project.summary_of(job)
    keys = ("micrographs", "accepted", "rejected", "rejected_by", "kept_by_you", "rejected_by_you", "limits",
            "flagged", "flags", "flag_note", "ctf_failed_by", "ctf_failed_note", "warnings")
    new = dict(old, **{k: summ[k] for k in keys if k in summ},
               live=dict(state="judging", micrographs=summ.get("micrographs"), accepted=summ.get("accepted"),
                         t=round(time.time(), 1)))
    for k in ("ctf_failed_by", "ctf_failed_note"):   # (none left out by the rule now: gone, not kept from before)
        if k not in summ:
            new.pop(k, None)
    if all(old.get(k) == new.get(k) for k in keys) and (old.get("live") or {}).get("state") == "judging":
        return False
    project.write_summary(job, new)
    return True


def refresh_live(project: Project, job: Job, force: bool = False) -> bool:
    """A Live micrograph gate's numbers (micrographs judged, accepted, rejected and why) brought up to date with the
    micrographs made since - by the limits it has (a live Curate: those stored in its summary, so automatic motion
    limits do not drift with every new micrograph; mode panel: the panel's now) - at most every LIVE_REFRESH_S unless
    forced. The summary is written only when a number changed. True when it was."""
    key = (os.path.realpath(project.root), job.id)
    if not (is_live(job) or (is_panel(job) and job.params.get("live"))):
        return False
    last = _live_at.get(key)
    now = time.time()
    if not force and last is not None and now - last[2] < LIVE_REFRESH_S:
        return False
    try:
        if is_panel(job):
            summ = panel_summary(project, job)
        else:
            stored = project.summary_of(job).get("limits") or {}
            summ = _judged(project, job, lim={c: stored.get(c, [None, None]) for c in _LIMITS},
                           figure=force or last is None or now - last[2] > 600)
    except ValueError:                               # (no micrographs yet)
        return False
    _live_at[key] = (summ.get("micrographs"), 0, now)
    return _write_live(project, job, summ)


_PANEL_HAND = ("{job} follows the micrograph panel of {mc}: keep or leave out micrographs there (Motion correction & "
               "CTF page, Every micrograph) - it applies at once")


def _limits_and_decisions(project: Project, job: Job, df: pd.DataFrame, stored: bool = False) -> tuple[dict, dict]:
    """The limits {statistic: [lo, hi]} and the user's verdicts {movie_id: keep} a Curate job judges by: its own
    settings and decisions.json, or (mode panel) its MotionCtf job's micrograph panel now. stored: a finished job's
    limits as stored in its summary (what accepted() judges by), not its settings' resolved again."""
    if is_panel(job):
        from . import miclimits as ml
        st = ml.state(project, job.params["micrographs"])
        lim = {c: [None, None] for c in _LIMITS}
        lim.update(ml.judge_limits(st))
        ids = dict(zip(df["stem"].astype(str), df["movie_id"].astype(int))) if len(df) else {}
        return lim, {ids[s]: bool(k) for s, k in st["hand"].items() if s in ids}
    stored = project.summary_of(job).get("limits") if stored and job.status == "finished" else None
    if stored:                                       # a finished job: the limits it stored, which accepted() judges by
        return {c: stored.get(c, [None, None]) for c in _LIMITS}, decisions(job)   # (an automatic drift limit is
    s = settings_of(job, CurateSettings)             # data-dependent: recomputed with later micrographs it differed)
    lim = limits(s, df) if len(df) else {c: [None, None] for c in _LIMITS}
    return lim, decisions(job)


def review(project: Project, job) -> dict:
    """What the review page shows: every micrograph with its statistics, the limits' verdict (by_limits, reason)
    and the user's (yours: true / false / null), and the result (keep). Mode panel: the panel's limits and the
    micrographs kept / left out there by hand."""
    job = project.job(job)
    s = settings_of(job, CurateSettings)
    df = _table(project, job)
    lim, dec = _limits_and_decisions(project, job, df, stored=True)
    ok, why = judge(df, lim) if len(df) else (np.zeros(0, bool), [])
    fl = flagged(df, lim)
    yours = [dec.get(int(m)) for m in df["movie_id"]]
    keep = [bool(o) if y is None else y for o, y in zip(ok, yours)]
    cols = [c for c in _LIMITS if c in df and c not in _SWITCHES and np.isfinite(df[c].to_numpy(float)).any()]
    rows = [dict(movie_id=int(r.movie_id), stem=r.stem, by_limits=bool(o), reason=w, flag=f, yours=y, keep=k,
                 **({"ctf_failed_why": r.ctf_failed_why} if "ctf_failed" in w.split(", ") else {}),
                 **{c: (None if not np.isfinite(getattr(r, c)) else round(float(getattr(r, c)), 3)) for c in cols})
            for r, o, w, f, y, k in zip(df.itertuples(), ok, why, fl, yours, keep)]
    fc = flag_counts(fl, keep)
    fcount = failed_counts(dropped_reasons(df, why, keep)) if len(df) else {}
    return dict(job=job.name, status=job.status, mode=s.mode, micrographs=project.job(job.params["micrographs"]).name,
                live=is_live(job) or (is_panel(job) and bool(job.params.get("live"))),
                settings=current_settings(project, job), limits=lim, columns=cols,
                labels={c: _LABEL[c] for c in cols + [c for c in sorted(_SWITCHES) if any(c in w.split(", ") for w in why)]},
                rows=rows, **_failed_keys(fcount),
                kept=int(sum(keep)), rejected=int(len(keep) - sum(keep)), by_you=int(sum(y is not None for y in yours)),
                flags=flag_limits(lim), flagged=fc,
                flag_note=flag_text(fc, lim, len(df), n=sum(1 for f, k in zip(fl, keep) if f and k)))


def set_decision(project: Project, job, movie_ids, keep) -> dict:
    """The user's verdict on micrographs (keep True / False; None: back to the limits' verdict)."""
    job = project.job(job)
    if is_panel(job):
        raise ValueError(_PANEL_HAND.format(job=job.name, mc=project.job(job.params["micrographs"]).name))
    live = is_live(job)
    if job.status != "waiting" and not live:
        raise ValueError(f"{job.name} is {job.status}: open it again to change the micrographs")
    from . import projectfile                        # (read - change - write, one at a time: the page sends a request
    with projectfile._locked(job.out("decisions.json")):     # per key press, answered on several threads - of two
        d = decisions(job)                           # verdicts given at once one was lost)
        for m in ([movie_ids] if isinstance(movie_ids, (int, np.integer)) else movie_ids):
            if keep is None:
                d.pop(int(m), None)
            else:
                d[int(m)] = bool(keep)
        _save_decisions(job, d)
    if live:                                         # applies at once: its numbers (and what a picking job passes) now
        refresh_live(project, job, force=True)
    return d


def _judged(project: Project, job: Job, lim: dict | None = None, figure: bool = True) -> dict:
    """Every micrograph of the job judged (by lim, or its settings' limits resolved now) and its verdicts: the table
    micrographs.csv, the figure (figure) and the summary's numbers, returned (not written)."""
    df = _table(project, job)
    if not len(df):
        raise ValueError("no micrographs yet")
    lim0, dec = _limits_and_decisions(project, job, df)
    lim = lim0 if lim is None else {c: list(lim.get(c) or [None, None]) for c in _LIMITS}
    ok, why = judge(df, lim)
    fl = flagged(df, lim)
    yours = np.array([dec.get(int(m), None) is not None for m in df["movie_id"]])
    keep = np.array([dec.get(int(m), bool(o)) for m, o in zip(df["movie_id"], ok)], bool)
    df["by_limits"], df["reason"], df["flag"], df["by_you"], df["accepted"] = ok, why, fl, yours, keep
    rule = (lim.get("ctf_failed") or [None, None])[1] is not None
    csv = df.drop(columns=[c for c in ("ctf_unflipped",) + (() if rule else ("ctf_failed_why",)) if c in df])
    if not rule and "ctf_unflipped" in df:          # (the rule off: the table as before it, a flip fit not failed)
        csv["ctf_failed"] = np.where(df["ctf_unflipped"].to_numpy(float) > 0.5, 0.0, df["ctf_failed"].to_numpy(float))
    csv.to_csv(job.out("micrographs.csv"), index=False)
    by = {c: int(sum(c in r.split(", ") for r, k in zip(why, keep) if not k)) for c in _LIMITS}
    by = {c: n for c, n in by.items() if n}
    fc = flag_counts(fl, keep)
    if figure:
        _figure(job.out("curate.png"), df, lim, f"{job.name}: {int(keep.sum()):,} of {len(df):,} micrographs accepted")
    warn = [f"only {keep.mean() * 100:.0f}% of micrographs accepted"] if keep.mean() < 0.5 else []
    warn += unjudged_notes(df, lim, project.job(job.params["micrographs"]))
    note = flag_text(fc, lim, len(df), "a limit on this Curate job (its settings)",
                     n=sum(1 for f, k in zip(fl, keep) if f and k))
    fcount = failed_counts(dropped_reasons(df, why, keep))
    if fcount:
        from .notes import NOTE
        warn.append(NOTE + failed_text(fcount))
    return dict(micrographs=len(df), accepted=int(keep.sum()), rejected=int((~keep).sum()), rejected_by=by,
                **_failed_keys(fcount),
                kept_by_you=int((yours & keep).sum()), rejected_by_you=int((yours & ~keep).sum()),
                limits={c: v for c, v in lim.items() if v != [None, None]},
                flagged=fc, flags=flag_limits(lim), flag_note=note, warnings=warn + ([note] if note else []))


def unjudged_notes(df: pd.DataFrame, lim: dict, mc) -> list:
    """Notes for the limits that judged nothing - set, but no micrograph has the statistic (imported micrographs: no
    drift or ice; patch_ctf off: no tilt; single images: no drift) - and for a CTF score limit on imported scores
    (the other program's scale)."""
    from .notes import NOTE
    out = []
    for c, (lo_k, hi_k) in _LIMITS.items():
        if c in _SWITCHES or c not in df or list(lim.get(c) or [None, None]) == [None, None]:
            continue
        v = df[c].to_numpy(float)
        name = " / ".join(k for k in (lo_k, hi_k) if k and lim[c][(lo_k, hi_k).index(k)] is not None)
        if len(v) and not np.isfinite(v).any():
            out.append(f"{NOTE}{name}: no micrograph has a {_LABEL[c].split(' (')[0]} - this limit judged none")
        elif c == "ctf_score" and mc.params.get("given_ctf"):
            out.append(f"{NOTE}{name}: the CTF scores came with the imported micrographs, on the scale of the program "
                       f"that fitted them (not Celeris's)")
    return out


def _finish(project: Project, job: Job, log=print) -> dict:
    summ = _judged(project, job)
    n = summ["micrographs"]
    by = summ["rejected_by"]
    log(f"[curate] {summ['accepted']:,} of {n:,} accepted ({summ['kept_by_you']} kept and "
        f"{summ['rejected_by_you']} rejected by you); rejected by {by}; limits {summ['limits']}")
    project.set_status(job, "finished", summ)
    return summ


def panel_summary(project: Project, job: Job) -> dict:
    """A mode-panel Curate job's numbers now (its MotionCtf job's panel): micrographs, accepted, rejected, rejected_by
    {statistic or "by hand": count}, kept_by_you / rejected_by_you, limits {statistic: [lo, hi]} that are set, follows
    (the MotionCtf job). With no micrograph yet: zeros."""
    from . import miclimits as ml
    mc = project.job(job.params["micrographs"])
    v = ml.verdicts(project, mc)
    st = ml.state(project, mc)
    lim = {c: list(x) for c, x in ml.judge_limits(st).items() if list(x) != [None, None]}
    by: dict = {}
    for keep, _stem, why in v.values():
        if keep:
            continue
        for r in ([why] if why == ml.HAND else [x.strip() for x in str(why).split(",") if x.strip()]):
            by[r] = by.get(r, 0) + 1
    acc = sum(1 for k, _s, _w in v.values() if k)
    hand = [w for _k, _s, w in v.values() if w in (ml.HAND, ml.KEPT_BY_HAND)]
    fc = ml.flags_of(project, mc, kept_only=True)
    nf = fc.pop("_n", 0)
    fcount = failed_counts(ml.failed_reasons(project, mc)) if by.get("ctf_failed") else {}
    return dict(micrographs=len(v), accepted=acc, rejected=len(v) - acc, rejected_by=by, limits=lim,
                **_failed_keys(fcount),
                kept_by_you=sum(1 for w in hand if w == ml.KEPT_BY_HAND),
                rejected_by_you=sum(1 for w in hand if w == ml.HAND), follows=mc.name, mode="panel",
                flagged=fc, flags=flag_limits(lim),
                flag_note=flag_text(fc, lim, len(v), f"a limit on the micrograph panel of {mc.name}", n=nf))


@logged
def run_curate(project: Project, job, log=print) -> dict:
    """Mode auto: judge and finish. Mode review: wait for the user (confirm finishes). Mode panel: finishes at once
    (nothing of its own to decide: its MotionCtf job's micrograph panel decides whenever asked); the panel's limits are
    saved for that job first, so what it showed is what applies."""
    job = project.job(job)
    if is_panel(job):
        from . import miclimits as ml
        mc = project.job(job.params["micrographs"])
        ml.pin(project, mc)
        summ = panel_summary(project, job)
        log(f"[curate] follows the micrograph panel of {mc.name}: {summ['accepted']:,} of {summ['micrographs']:,} "
            f"micrographs pass now; limits {summ['limits']}; changes on that panel apply at once")
        project.set_status(job, "finished", summ)
        return summ
    s = settings_of(job, CurateSettings)
    if s.mode == "review" and not job.params.get("confirmed"):
        if not len(_table(project, job)):
            raise ValueError("no micrographs yet")
        r = review(project, job)
        summ = dict(micrographs=len(r["rows"]), accepted=r["kept"], rejected=r["rejected"],
                    waiting="go through the micrographs and confirm which to keep",
                    **{k: r[k] for k in ("ctf_failed_by", "ctf_failed_note") if k in r})
        project.set_status(job, "waiting", summ)
        log(f"[curate] {len(r['rows']):,} micrographs to review (the limits keep {r['kept']:,}): waiting for you")
        return summ
    return _finish(project, job, log)


def confirm(project: Project, job) -> dict:
    """The user's review is done: the job finishes with the limits and the user's verdicts."""
    job = project.job(job)
    if job.status != "waiting":
        raise ValueError(f"{job.name} is {job.status}, not waiting for a review")
    project.update_params(job, confirmed=True)
    out = run_curate(project, job)
    from . import audit
    d = decisions(job)
    audit.record(project, "curation.confirmed", job, accepted=out.get("accepted"), rejected=out.get("rejected"),
                 kept_by_you=out.get("kept_by_you"), rejected_by_you=out.get("rejected_by_you"),
                 limits=out.get("limits"), verdicts={str(k): v for k, v in sorted(d.items())})
    return out


def reopen(project: Project, job) -> Job:
    """A confirmed review back to waiting, while no job that uses it has started."""
    job = project.job(job)
    if is_panel(job):
        raise ValueError(_PANEL_HAND.format(job=job.name, mc=project.job(job.params["micrographs"]).name))
    if job.status != "finished":
        raise ValueError(f"{job.name} is {job.status}")
    used = [project.job(d) for d in project.dependents(job)]
    started = [d.name for d in used if d.status in ("running", "finished")]
    if started:
        raise ValueError(f"{', '.join(started)} already used it: make a new Curate job instead")
    project.update_params(job, confirmed=False, mode="review")
    project.set_status(job, "waiting", dict(project.summary_of(job), waiting="go through the micrographs and confirm"))
    from . import audit
    audit.record(project, "curation.reopened", job)
    return project.job(job.id)


_cache: dict = {}       # (project root, job id) -> (stamp, limits, judged micrographs, the user's verdicts)


def _stamp(job: Job):
    """When the job's verdicts last changed: its summary (limits) and decisions.json - also when another process (the
    dashboard, a job) changed them. Time, inode and size of each, as miclimits.stamp: a file replaced within one tick
    of a coarse file-system clock keeps its time."""
    out = []
    for p in (os.path.join(job.path, "summary.json"), job.find("decisions.json")):
        try:
            st = os.stat(p) if p else None
        except OSError:
            st = None
        out.append((st.st_mtime_ns, st.st_ino, st.st_size) if st is not None else 0)
    return tuple(out) + (job.status,)


_live: dict = {}        # (project root, live Curate id) -> its judged micrographs (_live_entry)
_live_lk = threading.Lock()
LIVE_FULL_S = 300.0     # every micrograph judged again at least this often (as miclimits.FULL_S)


def _live_entry(project: Project, job: Job) -> dict:
    """A live Curate gate's cached verdicts, started again when its limits or the user's verdicts change (_stamp) or
    LIVE_FULL_S passed. Each verdict is kept with the catalog revision (the row's `created`) it was judged from."""
    key, stamp, now = (os.path.realpath(project.root), job.id), _stamp(job), time.monotonic()
    e = _live.get(key)
    if e is not None and e["stamp"] == stamp and now - e["full"] < LIVE_FULL_S:
        return e
    # (the stamped file, not batch()'s copy: one read earlier in a batch would pair the new stamp with old limits)
    lim = Project._summary_file(os.path.join(job.path, "summary.json")).get("limits") or {}
    e = dict(stamp=stamp, full=now, lim=lim, dec=decisions(job), mc=project.job(job.params["micrographs"]),
             ice=any(x is not None for x in lim.get("ice_a") or []), seen={}, rev={})
    with _live_lk:
        if len(_live) > 8:
            _live.clear()
        _live[key] = e
    return e


def _live_rejected(project: Project, job: Job, movie_ids) -> set:
    """The movie ids among these that a live Curate gate leaves out now. A Live gate follows replacements as well as
    appends: a cached verdict is used only while its row's catalog revision (`created`) is the same and no write of it
    is pending in this process - one revision query per call, so a whole pass asks once (rejected). Changed rows are
    judged together; with an ice limit (thickness above the job's thinnest ice: every row counts) the revisions of the
    whole job are checked and any change judges the whole job again in one read, so the ice reference is computed
    once per pass. Hand decisions win, also before the row is committed."""
    ids = {int(i) for i in movie_ids}
    if not ids:
        return set()
    e = _live_entry(project, job)
    mc = e["mc"]
    pending = pending_ids(mc)                        # (first: a row leaves them only after its commit)
    whole = e["ice"] or len(ids) > 2000
    q = "SELECT movie_id, created FROM micrographs WHERE job_id=?"
    if not whole:
        q += f" AND movie_id IN ({','.join(str(i) for i in ids)})"
    with project._db() as c:
        current = {int(m): t for m, t in c.execute(q, (mc.id,))}
    for m in (pending if whole else pending & ids):
        current[m] = None                            # (a pending row is judged again until it is committed)
    seen, rev = e["seen"], e["rev"]
    with _live_lk:
        look = list(current) if whole else [m for m in ids if m in current]
        changed = [m for m in look if current[m] is None or m not in seen or rev.get(m) != current[m]]
        gone = [m for m in (list(seen) if whole else ids) if m in seen and m not in current]
    if changed or (e["ice"] and gone):
        all_rows = e["ice"] or len(changed) > 2000
        df = micrograph_table(project, mc, None if all_rows else changed, job_ice=e["ice"])
        ok, _ = judge(df, e["lim"])
        got = dict(zip(df["movie_id"].astype(int).tolist(), ok.tolist()))
        with _live_lk:
            if all_rows:
                seen.clear()
                rev.clear()
            seen.update(got)
            rev.update({m: current.get(m) for m in got})
    dec = e["dec"]
    with _live_lk:
        for m in gone:                               # (a row taken out: no verdict, as a micrograph not made yet)
            seen.pop(m, None)
            rev.pop(m, None)
        return {i for i in ids if not dec.get(i, seen.get(i, True))}


FIXED_SETS = {"Starred": "starred.json", "BestMicrographs": "set.json", "MicrographSubset": "set.json"}   # set jobs
# whose set is a file of movie ids (their accepted(); revision() watches the file)


def accepted(project: Project, job, movie_id: int) -> bool:
    """Is this micrograph accepted by a Curate job (with the limits stored when it ran; also for micrographs that
    were not there then)? A Starred job given as a picking job's curation: is it in its set (starred.accepted)? A Best
    micrographs or Micrograph subset job: is it in its set (bestmics.accepted, micsubset.accepted)? A Curate job in mode panel: does its MotionCtf job's
    micrograph panel keep it now (miclimits.verdicts; a micrograph without a row yet is not left out)? A live Curate
    gate checks the micrograph's catalog revision (_live_rejected). One catalog connection per call: a pass over many
    micrographs asks rejected() once instead."""
    with project.batch():
        return _accepted(project, job, movie_id)


def _accepted(project: Project, job, movie_id: int) -> bool:
    if not (isinstance(job, Job) and (job.type in FIXED_SETS or is_panel(job))):   # (as given: no catalog read per
        job = project.job(job)                                                    # micrograph)
    if is_panel(job):
        from . import miclimits as ml
        return ml.panel_accepted(project, int(job.params["micrographs"]), movie_id)
    if job.type == "Starred":
        from .starred import accepted as starred_accepted
        return starred_accepted(project, job, movie_id)
    if job.type == "BestMicrographs":
        from .bestmics import accepted as best_accepted
        return best_accepted(project, job, movie_id)
    if job.type == "MicrographSubset":
        from .micsubset import accepted as subset_accepted
        return subset_accepted(project, job, movie_id)
    if is_live(job):
        return not _live_rejected(project, job, [movie_id])
    key, stamp = (os.path.realpath(project.root), job.id), _stamp(job)     # job ids repeat across projects
    entry = _cache.get(key)                          # (one read: another thread may empty the cache meanwhile)
    if entry is None or entry[0] != stamp:
        summ = Project._summary_file(os.path.join(job.path, "summary.json"))       # (the stamped file: _live_entry)
        if job.status != "finished" or "limits" not in summ:
            raise ValueError(f"{job.name} has not run yet")
        lim = {c: summ["limits"].get(c, [None, None]) for c in _LIMITS}
        if len(_cache) > 8:
            _cache.clear()
        entry = _cache[key] = (stamp, lim, {}, decisions(job))
    _, lim, seen, dec = entry
    if movie_id in dec:                              # the user's verdict wins
        return dec[movie_id]
    if movie_id not in seen:
        df = _table(project, job)
        ok, _ = judge(df, lim)
        seen.update(zip(df["movie_id"].tolist(), ok.tolist()))
    return bool(seen.get(movie_id, True))


def rejected(project: Project, job, movie_ids, strict: bool = False) -> set:
    """The movie ids among these that a Curate (any mode) / Starred / Best micrographs / Micrograph subset job leaves
    out now (one judgement of the whole set, then lookups). A set job that has not run leaves none out (strict: raises
    ValueError as accepted() does)."""
    if not isinstance(job, Job):
        job = project.job(job)
    if is_panel(job):                                # (the whole panel judged once, not a catalog read per micrograph)
        from . import miclimits as ml
        v = ml.verdicts(project, int(job.params["micrographs"]))
        return {int(m) for m in movie_ids if not v.get(int(m), (True,))[0]}
    if is_live(job):
        return _live_rejected(project, job, movie_ids)
    out = set()
    with project.batch():                            # (one catalog connection for the whole set)
        for m in movie_ids:
            try:
                if not accepted(project, job, int(m)):
                    out.add(int(m))
            except ValueError:                       # (it has not run: nothing is left out yet)
                if strict:
                    raise
                return set()
    return out


def revision(project: Project, job) -> tuple:
    """Changes whenever the verdicts of a micrograph set job may have changed (its limits, the user's verdicts, the
    stars, a mode-panel job's MotionCtf panel): a live picking job looks again at once at the micrographs it left out
    (pipeline._live, deeppick), instead of after LIVE_RETRY_S. () for none."""
    if job is None:
        return ()
    if not isinstance(job, Job):
        job = project.job(job)
    if is_panel(job):
        from . import miclimits as ml
        return (job.id, "panel", ml.stamp(project, int(job.params["micrographs"])))
    if job.type == "Curate":
        return (job.id,) + _stamp(job)
    name = FIXED_SETS.get(job.type)
    p = job.find(name) if name else None
    try:
        return (job.id, os.stat(p).st_mtime_ns if p else 0, job.status)
    except OSError:
        return (job.id, 0, job.status)


@themed
def _figure(path, df: pd.DataFrame, lim: dict, title_: str):
    cols = [c for c in _LIMITS if c in df and c not in _SWITCHES and np.isfinite(df[c].to_numpy(float)).any()]
    n = len(cols)
    if not n:                                        # (no statistic measured: nothing to draw)
        return
    nc = min(4, n)
    nr = (n + nc - 1) // nc
    fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 2.9 * nr + 0.6), squeeze=False)
    title(fig, "Micrograph curation", title_)
    fig.subplots_adjust(top=top(fig, 0.9), bottom=0.1, left=0.06, right=0.98, hspace=0.6, wspace=0.3)
    ok = df["accepted"].to_numpy(bool)
    for ax, c in zip(axes.flat, cols):
        v = df[c].to_numpy(float)
        f = np.isfinite(v)
        bins = np.histogram_bin_edges(v[f], bins=40)
        ax.hist([v[f & ok], v[f & ~ok]], bins=bins, stacked=True, color=[T.series[0], STATUS["critical"]],
                label=["accepted", "rejected"])
        for x in lim[c]:
            if x is not None:
                ax.axvline(x, color=STATUS["warning"], lw=1.2, ls="--")
        for x in flag_limits(lim).get(c, (None, None)):     # a flag: kept, marked (dotted)
            if x is not None:
                ax.axvline(x, color=STATUS["warning"], lw=1.0, ls=":")
        ax.set(xlabel=_LABEL[c], ylabel="micrographs")
        r = int(sum(c in str(w).split(", ") for w in df["reason"]))
        fr = int(sum(c in str(w).split(", ") for w, k in zip(df["flag"], ok) if k)) if "flag" in df else 0
        if r or fr:
            note(ax, ", ".join(x for x in (f"{r} rejected" if r else "", f"{fr} flagged, kept" if fr else "") if x))
        grid_y(ax)
    axes.flat[0].legend(loc="upper left", fontsize=8, frameon=False)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.savefig(path)
