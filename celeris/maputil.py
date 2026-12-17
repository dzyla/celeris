# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Small helpers shared by the map jobs: resolution from an FSC curve, |k| grids of 3D spectra, MRC files.

    resolution_from_fsc(f, box_a)      A of an FSC curve at 0.143: RELION postprocess's rule (the last shell at or
                                       above it before the first below; FSC_RULE), or rule="first_below" (one shell
                                       finer: the rule of Celeris's earlier reported numbers)
    fsc_crossing(f, thr)               the crossing as a fractional shell (linear between shells)
    resolution_interpolated(f, box_a)  box_a / fsc_crossing: the interpolated crossing in A
    resolution_info(f, box_a)          the summary keys: rule, shell-quantised and interpolated resolution
    conditioned(f, f_r, k_r)           a corrected FSC without the shells its mask correction cannot measure (for
                                       crossings other than the headline 0.143 and for weights)
    bridge_dip(f, f_r, k_r)            a corrected FSC with a dip below 0.143 right past k_r bridged, where the
                                       mask correction does not measure, under FSC bridge rule 1 only (rule 2, the
                                       default: never bridged, the dip flagged - dip_entry / dip_note);
                                       abinitio.corrected_masked_fsc applies it: a job runs with its own rule
    kgrid3(n, dev)                     |k| (cycles per box) on the rfftn grid of an n^3 map (half=False: fftn)
    read_mrc(path) / write_mrc(...)    (float32 array, pixel size); float32 / float16 maps and stacks, written
                                       atomically (readers see the old file or the complete new one), tensors or arrays
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import BinaryIO, TYPE_CHECKING
import contextvars
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import math
import os
import threading
import warnings

import numpy as np
from . import pathmap

if TYPE_CHECKING:
    from mrcfile.mrcobject import MrcObject
    import torch


# The reported FSC resolution's rule. "relion": RELION's postprocess (3.1 - 5.0, as its reported numbers show: the
# resolution box * apix / i of the last shell i at or above 0.143 before the first shell below it); "first_below":
# the first shell below it (Celeris's earlier reported numbers: one shell finer - on beta-gal
# 2.897 vs RELION's 2.924 A on the same curve). CELERIS_FSC_RULE=first_below reports by that rule. The
# refinement loops' alignment-band control keeps "first_below" (its behaviour unchanged; not a reported number).
FSC_RULES = ("relion", "first_below")
FSC_RULE = os.environ.get("CELERIS_FSC_RULE", "relion") or "relion"
if FSC_RULE not in FSC_RULES:
    FSC_RULE = "relion"
FSC_RULE_TEXT = dict(relion="last shell at or above the threshold before the first below (RELION postprocess)",
                     first_below="first shell below the threshold (older Celeris versions)")


def _curve(f) -> np.ndarray:
    return np.asarray(f.detach().cpu().numpy() if hasattr(f, "detach") else f, dtype=float).reshape(-1)


# FSC curves themselves (abinitio.fsc_maps / corrected_masked_fsc) count the rfftn half spectrum as RELION does
# ("half", default) or the full spectrum ("full": CELERIS_FSC_WEIGHT=full, weight="full"; axis-order independent): on five
# real maps the 0.143 resolutions agree to 0.006 A (docs/fsc-weighting.md).


def resolution_from_fsc(f, box_a: float, thr: float = 0.143, rule: str | None = None) -> float:
    """Resolution (A) of an FSC curve (one value per shell of a box_a box; tensor or array). rule (default FSC_RULE):
    "relion" - box_a / (i - 1) for the first shell i >= 1 below thr, i.e. the last shell at or above it (RELION
    postprocess); "first_below" - box_a / i (one shell finer; the refinement loops' alignment control). Either way a
    NaN shell (past the half maps' content) ends the curve at the shell before it (RELION would read NaN as not below
    and run on), a curve that never falls below thr gives the last shell, and one below thr at shell 1 gives box_a
    (RELION: infinite)."""
    rule = rule or FSC_RULE
    if rule not in FSC_RULES:
        raise ValueError(f"FSC rule {rule!r}: one of {FSC_RULES}")
    c = _curve(f)
    for i in range(1, len(c)):
        if np.isnan(c[i]):
            return box_a / max(i - 1, 1)
        if c[i] < thr:
            return box_a / (max(i - 1, 1) if rule == "relion" else i)
    return box_a / max(len(c) - 1, 1)


# Past k_r the corrected FSC is (f_m - f_r) / (1 - f_r): where the mask alone correlates the phase-randomised halves
# strongly (f_r >= F_R_SKIP) the formula divides noise and the leakage of the intact shells below k_r by 1 - f_r <= 1/3,
# and with a tight mask cut into strong density it reads far below the truth. Refine3D 3.25 A (C1, 1.32 A/px, box 256,
# a custom mask of 1.6 % of the box): k_r = 14 (24.1 A), corrected 0.18 / 0.37 / 0.47 / 0.60 at shells 15-18 (RELION
# 5.1 relion_postprocess on the same halves and mask: 0.24 / 0.44 / 0.58 at 16-18), back to 0.83 at shell 25, while
# the masked FSC of the high-passed halves (the same quantity without the leakage) is 0.85 - 0.88 there and f_r 0.85 /
# 0.80 / 0.75 / 0.68. Its FSC 0.5 read 24.1 A and the directional FSC took the dip for the global crossing (22.6 A:
# "not measured"). Those shells do not set crossings other than the headline 0.143 or weights: the line between the
# nearest kept shells stands in. The 0.143 crossing reads the curve as corrected_masked_fsc returns it (RELION's
# quantity), where only a dip below 0.143 that the measured shells after it leave again is bridged (bridge_dip below).
F_R_SKIP = 0.66


def conditioned(f, f_r, k_r: int | None, max_fr: float = F_R_SKIP) -> np.ndarray:
    """A corrected FSC curve (array) with its shells past k_r where the randomised-phase FSC f_r >= max_fr replaced by
    the line between the nearest kept shells (the curve as is without f_r / k_r; shells with no kept shell after them
    and NaN shells stay as they are)."""
    c = _curve(f).copy()
    if f_r is None or k_r is None:
        return c
    r = _curve(f_r)[:len(c)]
    drop = np.zeros(len(c), bool)
    drop[k_r + 1:len(r)] = np.nan_to_num(r[k_r + 1:], nan=0.0) >= max_fr
    keep = ~drop & np.isfinite(c)
    x = np.arange(len(c))
    drop &= np.isfinite(c) & (x < (x[keep].max() if keep.any() else -1))     # (a dropped run at the end stays)
    if drop.any():
        c[drop] = np.interp(x[drop], x[keep], c[keep])
    return c


# The same unmeasured shells can take the headline 0.143 crossing and the refinement loops' alignment band, which read
# the corrected curve itself. One of our data sets with a tight mask (C1, 1.32 A/px, box 256, a custom mask of 1.5 % of the
# box that cuts 11.6 % of the low-passed density): k_r 14 - 15 (24.1 / 22.5 A), f_r 0.84 - 0.86 in the first shell past
# it while f_m is 0.86 - 0.88, so the corrected value there was 0.177 / 0.174 / 0.142 in three refinements of the same
# particles, then 0.34 - 0.37 one shell further, >= 0.59 from four shells on and >= 0.24 down to 3.5 A. The 0.142 was
# read as 21.1 A (first_below) / 22.5 A (relion) instead of 3.38 A, and that refinement aligned its later iterations at
# 19.9 - 21.1 A (the map degraded). The cause is the division: f_m and f_r agree to within a few hundredths there (f_r
# even exceeds f_m by 0.003 - 0.03 in the intact shells k_r - 2 and k_r - 1, where nothing is randomised), and
# 1 / (1 - f_r) ~ 7 turns such a mismatch into 0.1 - 0.2 of corrected FSC. RELION's postprocess leaves the first two
# shells past k_r uncorrected ("small artefacts near the resolution of randomisation"; 0.22 - 0.24 at k_r + 2 on these
# halves), corrected_masked_fsc only shell k_r (tests/test_wpa_fsc.py: a map whose FSC falls from 1 to 0 at k_r is read
# at k_r + 1, not later). bridge_dip removes that failure alone: a run of shells right past k_r, each with f_r >=
# F_R_SKIP and at least one below DIP_THRESHOLD, followed by measured shells (f_r < F_R_SKIP) at or above the threshold,
# is replaced by the line from shell k_r to the first measured shell. A curve that does not fall below the threshold
# there, or does not come back above it where the correction measures (a true fall right past k_r), is left as it is.
DIP_THRESHOLD = 0.143

# Which dips bridge_dip bridges (the "FSC bridge rule"; a job records the rule it ran with as its parameter
# fsc_bridge_rule, project.new_job, and runs with it, project.logged: old jobs keep theirs).
#   1  the line from k_r whenever the first two measured shells after the run are at or above the threshold
#      (jobs without the parameter)
#   2  no bridge (default): when the corrected curve dips below the threshold in the run right past k_r (where
#      FSC_random >= F_R_SKIP and the correction does not measure), the mask is flagged TIGHT_MASK and the curve
#      returned for every use - the reported resolution, a refinement's alignment band, FSC and Wiener weights - is
#      the unmasked FSC (RELION's postprocess falls back to it the same way); the computed masked curve and its
#      resolution are kept beside it as secondary (info computed_curve / computed_shell), with the advice to use a
#      looser mask. The masked FSC of the halves high-passed at k_r over the dip is recorded as a diagnostic only.
# Ground truth (phantom halves): rule 1 bridged 15 of 2,160 phantom null halves to
# 4.9 - 9.8 A and bridged true falls at k_r; a checked bridge (high-passed halves >= 0.143 over the dip, four measured
# shells after it) still bridged a pure null (32^3, a mask of 0.25 % of the box: 64 -> 4.9 A): in such masks a few shells hold too few independent samples for any such check to be calibrated.
BRIDGE_RULES = (1, 2)
BRIDGE_RULE = 2
BRIDGE_RULE_TEXT = {1: "a dip right past the randomisation shell bridged when two measured shells follow above 0.143",
                    2: "no bridge: when the corrected FSC dips right past the randomisation shell (mask too tight for "
                       "the mask correction) the unmasked FSC is used and reported, the masked one shown beside it"}
TIGHT_MASK = "mask too tight for the mask correction"
# The rule in force: the bridge_rule_scope of this context (a job's thread, and the worker threads abinitio.on_devices
# starts with a copy of it), else the innermost scope open in this process (other worker threads: a module value, as
# before - refinements compute FSCs in worker threads). Scopes leave the stack by identity, so a scope closed out of
# order (another thread's) never leaves a stale rule behind.
_RULE_SCOPE = contextvars.ContextVar("celeris_fsc_bridge_rule", default=None)
_rule_scopes: list = []


def bridge_rule() -> int:
    """The FSC bridge rule in force: a job's own (bridge_rule_scope around its run), else BRIDGE_RULE."""
    sc = _current(_RULE_SCOPE)
    if sc is None:
        with _scopes_lock:
            sc = _rule_scopes[-1] if _rule_scopes else None
    return BRIDGE_RULE if sc is None or sc.rule is None else int(sc.rule)


# The second mask correction of corrected_masked_fsc (abinitio.LEAK_TH: the leakage of the shells the halves share down
# to the unmasked FSC's 0.143 crossing, which RELION's correction from the 0.8 shell leaves in): stored with every new
# job (fsc_leakage, project.new_job) and run with it (bridge_rule_scope(leak=)); the value is the version of the
# correction, so a job keeps the numbers it had:
#   0  none: RELION's correction alone (jobs made before the parameter existed, which have none)
#   1  the correction with abinitio.leak_dip's one-shell dip: a shell at k_l or k_l + 1 below LEAK_TH whose next two
#      shells are at or above it is not taken
#   2  as 1, and a dip spanning both k_l and k_l + 1 is not taken either when the two shells after it lie
#      above LEAK_TH by more than abinitio.LEAK_DIP_Z x the mask's null spread (abinitio.leak_dip; version 1 took its
#      first shell) (default)
# Beside a leakage-corrected headline, jobs made with fsc_relion also report RELION's correction alone (job parameter
# fsc_relion = RELION_CURVE, project.new_job; bridge_rule_scope(relion=)) as a labelled second curve: fsc.json
# "corrected_relion", summary resolution_relion_a / _interp_a (fscset.relion_curve) - the number relion_postprocess gives
# on the same half maps and mask (5 pairs: same shell on 4, interpolated within 0.02 A on 4); it uses RELION's
# correction (abinitio.corrected_masked_fsc relion=True), so the curve too: within 0.02 - 0.05 per shell (RELION's one
# draw) on 3 pairs. Only the report: the
# headline and every loop inside the job stay leakage-corrected (on phantoms in tight masks RELION's correction alone
# reads finer than the truth where the halves share only low resolution: scripts/fsc_leakage_truth_eval.py). Jobs made
# before have no fsc_relion (no second curve) and calls outside a job report none.
# A job keeps its version when it is run again, restarted or made again with other inputs (jobs.rerun,
# scheduler.queue_rerun / _remake / _restart_with_inputs / _remake_in_place); compare resolutions of jobs made with
# different versions knowing that (the job parameter fsc_leakage, also in the summary keys resolution_info writes).
# CELERIS_FSC_LEAKAGE overrides it (A/B comparisons): 0 / off / false / no = none, 1 / on / true / yes = the current
# version (FSC_LEAKAGE), v0 / v1 / v2 (or 2) that version; any other value: the current version, with a warning. "1"
# meant "on" before versions existed and still does. Text given as a leakage= argument reads the same way
# (leakage_value); numbers are versions (1 = version 1), and stored job parameters are read by the numeric rule only
# (stored_leakage: a stored "1" is version 1, a value that is not a number 0).
FSC_LEAKAGE_VERSIONS = (0, 1, 2)
FSC_LEAKAGE = 2
RELION_CURVE = 1           # fsc_relion of new jobs: RELION's correction alone reported beside the headline
_ENV_OFF = ("0", "off", "false", "no")
_ENV_ON = ("1", "on", "true", "yes")


def stored_leakage(v, default: int = 0) -> int:
    """A stored leakage setting (a job's fsc_leakage) as its version, by the numeric rule only: None, False: 0; True:
    FSC_LEAKAGE; a number or numeric text (2, 2.0, "2", "2.0"; "1" = version 1) a listed integer that version, another
    non-zero finite one FSC_LEAKAGE, 0 none; anything else (not a number, NaN): default (0 - the correction off, as
    for a job made before the parameter)."""
    if v is None:
        return 0
    if isinstance(v, bool):
        return FSC_LEAKAGE if v else 0
    try:
        x = float(v.strip() if isinstance(v, str) else v)
    except (TypeError, ValueError, AttributeError):
        return default
    if not math.isfinite(x):
        return default
    v = int(x) if x == int(x) else None
    return v if v in FSC_LEAKAGE_VERSIONS else (FSC_LEAKAGE if x else 0)


def leakage_value(v, default: int = 0) -> int:
    """A leakage setting given by the user - CELERIS_FSC_LEAKAGE or an explicit argument (leakage=, bridge_rule_scope
    leak=) - as its version (FSC_LEAKAGE_VERSIONS):
      None, False: 0; True: FSC_LEAKAGE; a number (int / float): as stored_leakage (1 = version 1);
      text, as the environment variable: _ENV_OFF none, _ENV_ON (and "1.0") the current version, "vN" / "N" / "N.0"
        a listed version N, anything else the current version with a warning (once per value).
    Stored job parameters are read by stored_leakage (job_fsc_leakage): a stored "1" is version 1 there."""
    if isinstance(v, str):
        t = v.strip().lower()
        if t in _ENV_OFF:
            return 0
        if t in _ENV_ON:
            return FSC_LEAKAGE
        num = t[1:] if t.startswith("v") else t
        try:
            x = float(num)
        except ValueError:
            x = None
        if x is not None and math.isfinite(x) and x == int(x):
            if not t.startswith("v") and int(x) == 1:
                return FSC_LEAKAGE                      # "1.0": as "1"
            if int(x) in FSC_LEAKAGE_VERSIONS:
                return int(x)
        _warn_env(t)
        return FSC_LEAKAGE
    return stored_leakage(v, default)


def env_leakage(text: str) -> int:
    """CELERIS_FSC_LEAKAGE's text as a version (leakage_value's text rule)."""
    return leakage_value(str(text))


_warned_env: set = set()


def _warn_env(t: str) -> None:
    if t not in _warned_env:
        _warned_env.add(t)
        warnings.warn(f"FSC leakage setting (CELERIS_FSC_LEAKAGE or leakage=) {t!r} is not 0 / off / false / no, "
                      f"1 / on / true / yes or v0 - v{max(FSC_LEAKAGE_VERSIONS)}: read as on (version {FSC_LEAKAGE})",
                      stacklevel=3)


def _leakage_env() -> int | None:
    env = os.environ.get("CELERIS_FSC_LEAKAGE")
    return None if env is None or env.strip() == "" else env_leakage(env)


def new_job_fsc_leakage() -> int:
    """fsc_leakage stored with a new job: CELERIS_FSC_LEAKAGE when set (what the job will run with), else FSC_LEAKAGE."""
    env = _leakage_env()
    return FSC_LEAKAGE if env is None else env


def new_job_fsc_relion(headline: int | None = None) -> int:
    """fsc_relion stored with a new job: RELION_CURVE (RELION's correction alone reported beside the headline), or 0
    when the headline (fsc_leakage, default new_job_fsc_leakage()) already is RELION's correction alone."""
    headline = new_job_fsc_leakage() if headline is None else stored_leakage(headline)
    return RELION_CURVE if headline else 0


def _scope_now():
    sc = _current(_RULE_SCOPE)
    if sc is None:
        with _scopes_lock:
            sc = _rule_scopes[-1] if _rule_scopes else None
    return sc


def fsc_leakage_version() -> int:
    """The version of abinitio.LEAK_TH's correction corrected_masked_fsc applies (0: none): CELERIS_FSC_LEAKAGE when
    set, else the job's own (bridge_rule_scope(leak=) around its run), else FSC_LEAKAGE."""
    env = _leakage_env()
    if env is not None:
        return env
    sc = _scope_now()
    return FSC_LEAKAGE if sc is None or sc.leak is None else sc.leak


def fsc_relion() -> int:
    """Whether the FSC set reports RELION's correction alone beside a leakage-corrected headline (fscset.relion_curve;
    0: no): the job's own (bridge_rule_scope(relion=): job_fsc_relion - absent, 0, for jobs made before the parameter existed);
    outside any job 0."""
    sc = _scope_now()
    return 0 if sc is None or sc.relion is None else sc.relion


def fsc_leakage() -> bool:
    """Whether corrected_masked_fsc applies abinitio.LEAK_TH's correction (fsc_leakage_version() > 0)."""
    return fsc_leakage_version() > 0


def leakage_version(leakage=None) -> int:
    """The version a call's leakage argument stands for: None the one in force (fsc_leakage_version), False / 0 none,
    True the one in force or, where that is none, FSC_LEAKAGE; a number its version; text as CELERIS_FSC_LEAKAGE
    ("v1", "off", ...: leakage_value)."""
    if leakage is None:
        return fsc_leakage_version()
    if leakage is True:
        return fsc_leakage_version() or FSC_LEAKAGE
    return leakage_value(leakage)


def job_fsc_leakage(params: dict | None) -> int:
    """The leakage correction a job runs with: its stored fsc_leakage (the version, by stored_leakage's numeric rule:
    "1" = version 1); a job made before the parameter existed, or a value that does not read as a number: 0."""
    return stored_leakage((params or {}).get("fsc_leakage"))


def job_fsc_relion(params: dict | None) -> int:
    """Whether a job reports RELION's correction alone beside its headline: its stored fsc_relion (1 / 0); a job made
    before the parameter existed has none: 0 (it reads exactly as it was made)."""
    v = (params or {}).get("fsc_relion")
    try:
        return RELION_CURVE if v is not None and not isinstance(v, str) and float(v) > 0 else 0
    except (TypeError, ValueError):
        return 0


def job_bridge_rule(params: dict | None) -> int:
    """The bridge rule a job runs with: its stored fsc_bridge_rule; a job made before the parameter existed: 1."""
    v = (params or {}).get("fsc_bridge_rule")
    try:
        v = int(v) if v is not None else 1
    except (TypeError, ValueError):
        v = 1
    return v if v in BRIDGE_RULES else BRIDGE_RULE


class bridge_rule_scope:
    """with bridge_rule_scope(rule, leak=, relion=): every corrected_masked_fsc inside runs with that rule and leakage
    correction (fsc_leakage; None: the default), and the FSC set reports RELION's correction alone beside a
    leakage-corrected headline when relion is 1 (fsc_relion; None / 0: not) - restored after."""

    def __init__(self, rule, leak=None, relion=None):
        self.rule = None if rule is None else int(rule)
        self.leak = None if leak is None else leakage_value(leak)
        self.relion = None if relion is None else (RELION_CURVE if relion else 0)

    def __enter__(self):
        _enter(_RULE_SCOPE, self, _rule_scopes)
        return self

    def __exit__(self, *exc):
        _leave(_RULE_SCOPE, self, _rule_scopes)
        return False


_scopes_lock = threading.Lock()


# The band both half maps share by construction: a refinement whose two halves start from one map shares the shells up
# to validation.align_limit_a of its start (the band its half-set record declares shared). abinitio.leak_dip never
# leaves a dip shell of the second correction out inside that band: there a value below LEAK_TH followed by higher ones
# is not the mask spreading the intact shells into the first randomised shell, it can be the mask spreading that
# shell's own shared content into the next shells (randomised away from the reference): pure noise refined from a
# 15 A start read 11.9 - 13.3 A on 5 of 20 seeds that way (records/benchmarks/fsc-dip-in-start-band.md).
_BAND_SCOPE = contextvars.ContextVar("celeris_fsc_shared_band", default=None)


class shared_band_scope:
    """with shared_band_scope(box_a, limit_a): every corrected_masked_fsc inside, on maps of that physical box (box_a A
    across, on any grid), takes the shells at or below limit_a (shell index <= box_a / limit_a) as shared by
    construction (abinitio.leak_dip). limit_a None: no band (an inner scope without one hides an outer one).
    set(box_a, limit_a) sets it on an open scope (a job that learns its start after the scope was opened:
    shared_band_job). This context only - abinitio.on_devices' worker threads run in a copy of it; any other thread
    reads no band (the rule as before), never another run's."""

    def __init__(self, box_a=None, limit_a=None):
        self.shell = None
        self.set(box_a, limit_a)

    def set(self, box_a, limit_a) -> None:
        try:
            k = float(box_a) / float(limit_a)
        except (TypeError, ValueError, ZeroDivisionError):
            k = None
        self.shell = k if k is not None and math.isfinite(k) and k > 0 else None

    def __enter__(self):
        _enter(_BAND_SCOPE, self)
        return self

    def __exit__(self, *exc):
        _leave(_BAND_SCOPE, self)
        return False


def shared_band_shell() -> float | None:
    """The innermost shared_band_scope's band of this context (shells; None: none)."""
    sc = _current(_BAND_SCOPE)
    return None if sc is None else sc.shell


def shared_band_set(box_a, limit_a) -> None:
    """Set the band of the innermost open shared_band_scope of this context (shared_band_job's), if any."""
    sc = _current(_BAND_SCOPE)
    if sc is not None:
        sc.set(box_a, limit_a)


def shared_band_job(fn):
    """A job's run inside an empty shared_band_scope, which the job sets (shared_band_set) once its start is known: its
    refinements from two half maps of its own (continuations, relaxed passes, per-class passes), its report masks,
    final FSCs and sharpening then read the job's band."""
    import functools

    @functools.wraps(fn)
    def run(*args, **kwargs):
        with shared_band_scope():
            return fn(*args, **kwargs)
    return run


def _current(var):
    """The innermost open scope of this context (closed ones skipped: one closed from another thread)."""
    p = var.get()
    while p is not None and getattr(p, "_closed", False):
        p = p._prev
    return p


def _enter(var, scope, stack=None) -> None:
    scope._prev, scope._closed = var.get(), False
    var.set(scope)
    if stack is not None:
        with _scopes_lock:
            stack.append(scope)


def _leave(var, scope, stack=None) -> None:
    """Close scope. In its context the innermost scope still open becomes current (a scope closed out of order -
    an outer one before an inner one - is skipped then, never restored); on the process stack it is removed by
    identity, not whatever is on top."""
    scope._closed = True
    if var.get() is scope:
        var.set(_current(var))
    if stack is not None:
        with _scopes_lock:
            for i in range(len(stack) - 1, -1, -1):
                if stack[i] is scope:
                    del stack[i]
                    break



def _unmeasured_run(r, k_r: int, max_fr: float) -> int:
    """j: the first shell past k_r with f_r < max_fr (or the curve's end)."""
    j = k_r + 1
    while j < len(r) and np.isfinite(r[j]) and r[j] >= max_fr:
        j += 1
    return j


def bridge_candidate(f, f_r, k_r: int | None, thr: float = DIP_THRESHOLD, max_fr: float = F_R_SKIP):
    """Rule 1's span: (first, last) shells k_r + 1 .. j - 1, every one with f_r >= max_fr, at least one below thr, the
    first shell j with f_r < max_fr - and j + 1 when it has a value - at or above thr; or None."""
    c = _curve(f)
    if f_r is None or k_r is None or k_r < 1:
        return None
    r = _curve(f_r)[:len(c)]
    j = _unmeasured_run(r, k_r, max_fr)
    if j == k_r + 1 or j >= len(r) or not np.isfinite(c[k_r:j + 1]).all() or not (c[k_r + 1:j] < thr).any():
        return None
    after = c[j:j + 2]
    if not (after[np.isfinite(after)] >= thr).all():
        return None
    return k_r + 1, j - 1


def tight_mask_dip(f, f_r, k_r: int | None, thr: float = DIP_THRESHOLD, max_fr: float = F_R_SKIP):
    """Rule 2's flag: (first, last) shells of the run right past k_r where f_r >= max_fr (the correction does not
    measure) when the corrected curve falls below thr in it - whatever follows; or None."""
    c = _curve(f)
    if f_r is None or k_r is None or k_r < 1:
        return None
    r = _curve(f_r)[:len(c)]
    j = _unmeasured_run(r, k_r, max_fr)
    run = c[k_r + 1:j]
    if j == k_r + 1 or not (np.isfinite(run) & (run < thr)).any():
        return None
    return k_r + 1, j - 1


def _shell_of(c, thr: float = DIP_THRESHOLD) -> float:
    """The shell resolution_from_fsc reads a curve at (box 1: 1 / its value)."""
    return 1.0 / resolution_from_fsc(c, 1.0, thr)


def bridge_dip(f, f_r, k_r: int | None, thr: float = DIP_THRESHOLD, max_fr: float = F_R_SKIP, rule: int | None = None,
               f_hp=None, info: dict | None = None, f_un=None) -> tuple:
    """(curve, span). Rule 1: an unmeasured dip right past k_r (bridge_candidate) replaced by the line from shell k_r
    to the first measured shell, span = the bridged shells; else (the curve as is, None). Rule 2 (default
    bridge_rule()): never bridged (span None); a dip in the unmeasured run (tight_mask_dip) is flagged and, with f_un
    (the unmasked FSC), the curve returned is f_un - the computed curve goes to info. info (a dict): rule, k_r, span
    (bridged or flagged shells), status ("bridged" / TIGHT_MASK / None), source ("unmasked" when f_un replaced it),
    computed_curve / computed_shell (the masked corrected curve and the shell its resolution is read at) and, with
    f_hp (the masked FSC of the halves high-passed at k_r), its values over the flagged shells (a diagnostic)."""
    rule = bridge_rule() if rule is None else int(rule)
    c = _curve(f).copy()
    if rule == 1:
        span = bridge_candidate(c, f_r, k_r, thr, max_fr)
        if info is not None:
            info.update(rule=1, k_r=k_r, span=list(span) if span else None, status="bridged" if span else None)
        if span is None:
            return c, None
        a, b = span
        c[a:b + 1] = np.interp(np.arange(a, b + 1), [k_r, b + 1], [c[k_r], c[b + 1]])
        return c, span
    dip = tight_mask_dip(c, f_r, k_r, thr, max_fr)
    out = c
    if info is not None:
        info.update(rule=rule, k_r=k_r, span=list(dip) if dip else None, status=TIGHT_MASK if dip else None)
        if dip and f_hp is not None:
            h = _curve(f_hp)
            info["high_passed_fsc"] = [round(float(x), 4) for x in h[dip[0]:dip[1] + 1]]
    if dip and f_un is not None:
        u = _curve(f_un)[:len(c)].copy()
        if info is not None:
            info.update(source="unmasked", computed_shell=round(float(_shell_of(c, thr)), 3),
                        computed_curve=[None if not np.isfinite(x) else round(float(x), 4) for x in c])
        out = u
    return out, None


def dip_in_curves(f, f_m, f_r, thr: float = DIP_THRESHOLD, max_fr: float = F_R_SKIP):
    """tight_mask_dip of a corrected curve as written, found from the curves alone (k_r: the last shell that still
    holds the masked FSC before the correction starts), or None."""
    c, m = _curve(f), _curve(f_m)
    n = min(len(c), len(m))
    diff = np.flatnonzero(np.isfinite(c[1:n]) & np.isfinite(m[1:n]) & (np.abs(c[1:n] - m[1:n]) > 1e-4))
    if not len(diff):
        return None
    return tight_mask_dip(c, f_r, int(diff[0]), thr, max_fr)


# Rule 2's fallback is never silent. Every corrected curve that came back as the unmasked FSC is recorded here
# (note_fallback, from abinitio.corrected_masked_fsc): inside a job's run (project.logged opens a fallback_scope) it is
# logged once per case (box, fallback kind) and the job's summary gets `fsc_fallbacks` and, when its reported curve
# is not already labelled unmasked (fsc_dip), one warning (project.fsc_fallback_fields, merged by set_status);
# outside a job (scripts, the api, a notebook) it is a FscFallbackWarning. A reader of the curve - a script printing
# "resolution in mask X" - otherwise reported an unmasked FSC under a mask's name: the EMPIAR-10164 Live replay at bin
# 2, RELION's mask_fsc.mrc brought to 2.7 A/px, read 12.86 / 14.21 A "in RELION's mask" for two refinements, the
# unmasked curves; their masked corrected curves read ~19-20 A.
class FscFallbackWarning(UserWarning):
    """A corrected masked FSC that is the unmasked FSC (FSC bridge rule 2: the mask too tight for the correction)."""


# The fallback_scope collecting now: a context variable (a job's thread, and the worker threads abinitio.on_devices
# starts with a copy of its context). A thread with no scope in its context - a dashboard handler, a thread another
# job started - warns instead: two scopes in one process (api inline, in-process MCP jobs) never take each other's.
_SINK = contextvars.ContextVar("celeris_fsc_fallback_scope", default=None)
MAX_FALLBACK_CASES = 20


class fallback_scope:
    """with fallback_scope(log, job_id) as fb: every rule-2 fallback inside (this context) goes to fb instead of a
    FscFallbackWarning. A case = (box, fallback kind): a refinement's iterations are one case, its latest state kept
    (k_r and the dip move as the maps improve); each case logged once, when first seen. fb.computed: every fallback
    computed, fb.events: the cases (at most MAX_FALLBACK_CASES, the latest state of each)."""

    def __init__(self, log=None, job_id=None):
        self.log, self.job_id, self.computed = log, job_id, 0
        self._cases: dict = {}
        self._lock = threading.Lock()

    @property
    def events(self) -> list:
        with self._lock:
            return [dict(e) for e in self._cases.values()]

    def add(self, entry: dict, text: str):
        key = (entry.get("box"), entry.get("fallback"))
        with self._lock:
            self.computed += 1
            first = key not in self._cases
            if first and len(self._cases) >= MAX_FALLBACK_CASES:
                return
            e = dict(entry, times=(self._cases.get(key) or {}).get("times", 0) + 1)
            self._cases.pop(key, None)                   # (latest last)
            self._cases[key] = e
        if first and self.log is not None:
            try:
                self.log(f"[fsc] warning: {text}")
            except Exception:                    # noqa: BLE001 - a note only
                pass

    def __enter__(self):
        _enter(_SINK, self)
        return self

    def __exit__(self, *exc):
        _leave(_SINK, self)
        return False


def current_fallback_scope():
    """The fallback_scope of this context, or None."""
    return _current(_SINK)


def fallback_text(entry: dict) -> str:
    """One sentence for a fallback entry (note_fallback's)."""
    a, b = entry.get("dip_shells") or (None, None)
    ms = entry.get("masked_shell")
    return (f"{TIGHT_MASK}: a corrected masked FSC (box {entry.get('box')}, phase randomisation from shell "
            f"{entry.get('k_r')}, dip at shells {a}-{b}) came back as {entry.get('fallback') or 'the unmasked FSC'}"
            + (f" (the masked corrected curve crosses 0.143 at shell {ms:.1f})" if ms else "")
            + (" - a resolution read from it is not one in the given mask" if entry.get("fallback") != "the unmasked FSC"
               else " - a resolution read from it is not a masked one"))


def note_fallback(info: dict, n: int) -> dict:
    """Record one rule-2 fallback (info: bridge_dip's, source "unmasked"; n: the box): into the open fallback_scope,
    else as a FscFallbackWarning. Returns the entry."""
    span = info.get("span") or (None, None)
    fb = info.get("fallback")
    entry = dict(box=int(n), k_r=info.get("k_r"), dip_shells=list(span), masked_shell=info.get("computed_shell"),
                 fallback="the unmasked FSC" if not fb or fb == "no mask" else fb)
    text = fallback_text(entry)
    sink = _current(_SINK)
    if sink is not None:
        sink.add(entry, text)
    else:                                # (shown at the caller's line outside the package, not at abinitio's)
        import warnings
        warnings.warn(text, FscFallbackWarning, skip_file_prefixes=(os.path.dirname(os.path.abspath(__file__)),))
    return entry


def dip_entry(info: dict | None, box_a: float, unmasked_a=None, separate: bool = False) -> dict | None:
    """The summary / API entry of a corrected curve's bridge info (bridge_dip's): rule, status, k_r and the shells
    in A, the high-passed diagnostic, the fallback used (rule 2: "no mask", or a window's corrected FSC) and the
    resolution beside it (unmasked_a: the fallback curve's own, when it was used); separate: from a check made beside
    a job's own curve. None when there is nothing to say (no dip, nothing bridged)."""
    if not info or not info.get("status") or not info.get("span"):
        return None
    a, b = info["span"]
    k_r = info.get("k_r")
    out = dict(rule=info.get("rule"), status=info["status"], dip_a=[round(box_a / max(a, 1), 2), round(box_a / max(b, 1), 2)])
    if info.get("source"):
        out["source"] = info["source"]
        out["fallback"] = info.get("fallback") or "no mask"
    if info.get("computed_shell"):
        out["resolution_masked_corrected_a"] = round(box_a / max(float(info["computed_shell"]), 1.0), 3)
    if k_r:
        out["randomised_from_a"] = round(box_a / max(int(k_r), 1), 2)
    if info.get("high_passed_fsc") is not None:
        out["high_passed_fsc"] = info["high_passed_fsc"]
    if unmasked_a:
        out["resolution_unmasked_a"] = round(float(unmasked_a), 3)
    if separate:
        out["separate_check"] = True
    return out


def dip_note(entry: dict | None, label: str = "") -> str | None:
    """The one sentence every report gives for a dip_entry: rule 2's flag (the unmasked FSC used and reported, the
    masked corrected value beside it, a looser mask advised) or rule 1's bridge; label: which curve it is about (a
    consensus / comparison / spherical curve), put first."""
    if not entry:
        return None
    if label:
        n = dip_note(entry)
        return f"{label}: {n}" if n else None
    a, b = entry["dip_a"]
    rf = f"phase randomisation from {entry['randomised_from_a']:.1f} A; " if entry.get("randomised_from_a") else ""
    pre = ("a separate check - a correction made here in this mask beside the job's own curve - found: "
           if entry.get("separate_check") else "")
    if entry["status"] == "bridged" and entry.get("separate_check"):
        return (f"{pre}the corrected FSC fell below 0.143 at {a:.1f} - {b:.1f} A, right past its randomisation start, "
                "where the mask alone correlates the randomised halves (>= 0.66) and the correction does not measure: "
                "a crossing of the reported curve in that range is not a measurement either - the mask cuts strong "
                "density or is very tight, a softer or larger mask is safer")
    if entry["status"] == "bridged":
        return (f"{pre}the corrected FSC fell below 0.143 at {a:.1f} - {b:.1f} A, right past the phase-randomisation "
                "start, where the mask alone correlates the randomised halves (>= 0.66) and the correction does not "
                "measure; it is above 0.143 again after them, so those shells were bridged - the "
                "mask cuts strong density or is very tight: a softer or larger mask is safer")
    unm = entry.get("resolution_unmasked_a")
    hp = entry.get("high_passed_fsc")
    mc = entry.get("resolution_masked_corrected_a")
    if entry.get("source") == "unmasked":
        fbk = entry.get("fallback") or "no mask"
        how = (("the unmasked FSC" if fbk == "no mask" else f"the FSC in {fbk}") + " is used and reported"
               + (f" ({unm:.2f} A)" if unm else "")
               + (f"; the masked corrected curve reads {mc:.2f} A (secondary)" if mc else ""))
    else:
        how = "the resolution is read from the computed curve" + (f"; unmasked FSC {unm:.2f} A" if unm else "")
    return (f"{pre}{TIGHT_MASK} ({rf}the corrected FSC dips below 0.143 at {a:.1f} - {b:.1f} A, where the mask alone "
            f"correlates the randomised halves (>= 0.66) and the correction does not measure): {how} - use a looser "
            "mask"
            + (f" (diagnostic: the halves high-passed at the randomisation shell give a masked FSC of "
               f"{min(hp):.2f} - {max(hp):.2f} there; not used for the resolution)" if hp else ""))


def bridged_shells(f, f_m, f_r) -> list:
    """Shells of a corrected curve that hold neither the masked FSC f_m nor the correction (f_m - f_r) / (1 - f_r):
    the ones bridge_dip replaced (for a job's note, from the curves as written; NaN shells left out)."""
    c, m, r = (_curve(x) for x in (f, f_m, f_r))
    n = min(len(c), len(m), len(r))
    c, m, r = c[:n], m[:n], r[:n]
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = (m - r) / np.maximum(1 - r, 1e-6)
    ok = np.isfinite(c) & np.isfinite(m) & np.isfinite(r)
    # a bridge raises a dip; shells lowered below the correction are abinitio.LEAK_TH's leakage correction, not bridged
    return [int(i) for i in np.flatnonzero(ok & (np.abs(c - m) > 1e-4) & (c - corr > 1e-3))]


def fsc_crossing(f, thr: float = 0.143) -> float:
    """Shell (fractional, linear between the last shell at or above thr and the first below) where f first falls
    below thr; the last shell if it never does; a NaN shell ends the curve (the shell before it, at least 1)."""
    f = _curve(f)
    for i in range(1, len(f)):
        if np.isnan(f[i]):
            return float(max(i - 1, 1))
        if f[i] < thr:
            a, b = f[i - 1], f[i]
            return i - 1 + (a - thr) / max(a - b, 1e-9) if a >= thr else float(i)
    return float(len(f) - 1)


def resolution_interpolated(f, box_a: float, thr: float = 0.143) -> float:
    """The interpolated crossing in A: box_a / fsc_crossing (between the two rules' shells)."""
    return box_a / max(fsc_crossing(f, thr), 1e-3)


def resolution_info(f, box_a: float, thr: float = 0.143, rule: str | None = None) -> dict:
    """Summary keys of a reported FSC resolution: the rule, its shell-quantised value and the interpolated crossing."""
    rule = rule or FSC_RULE
    return dict(resolution_rule=rule, resolution_rule_text=FSC_RULE_TEXT[rule], fsc_bridge_rule=bridge_rule(),
                fsc_bridge_rule_text=BRIDGE_RULE_TEXT[bridge_rule()], fsc_leakage=fsc_leakage_version(),
                fsc_relion=fsc_relion() if fsc_leakage_version() else 0,
                resolution_shell_a=round(float(resolution_from_fsc(f, box_a, thr, rule)), 3),
                resolution_interp_a=round(float(resolution_interpolated(f, box_a, thr)), 3))


def kgrid3(n: int, dev, half: bool = True):
    """|k| (cycles per box, float32) on the rfftn grid (n, n, n // 2 + 1) of an n^3 map, or the full fftn grid
    (n, n, n) with half=False."""
    import torch
    k = torch.fft.fftfreq(n, device=dev) * n
    kz = torch.arange(n // 2 + 1, device=dev, dtype=torch.float32) if half else k
    return torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)


DARK_SHARE = 0.25       # map_contrast: a map whose strongest voxels are this share negative or more reads as dark
# protein. Measured as refinement_report reads it (the unfiltered half maps; 8 A low-pass): 15 refinement / ab initio /
# reconstruction maps of 11 data sets with white protein (T20S, GLP-1R, INX-6, Pf80S, TRPV1, apoferritin, PfCRT,
# tri-snRNP, CB1, MAVS, AAV2) 0.000 - 0.002. AAV2 with its stack negated at import (protein dark): the reconstruction
# at the deposited poses 1.000, the four Refine3D runs from it 0.981 - 1.000; its ab initio map 0.139 and the Refine3D
# from that 0.000 - a refinement fits its start map to the images with either sign (_scale_to_data), so its map need
# not turn negative: the start's sign is checked by the jobs themselves (jobs.fit_sign_warning)


SIGNIFICANT_SD = 5.0    # map_contrast: a voxel belongs to the particle at >= this x the outer shell's noise ...
PARTICLE_TOP = 0.1      # ... and the strongest voxels are at most this share of the particle's voxels


def _contrast_median(x: torch.Tensor) -> torch.Tensor | float:
    """Lower median of a host vector. Preserve torch.median's NaN propagation."""
    if x.numel() < 65536:
        return x.median()
    a = x.numpy()
    if np.isnan(a.max()):
        return float("nan")
    k = (len(a) - 1) // 2
    return float(np.partition(a, k)[k])


def _contrast_lowpass(volume: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Apply the CPU contrast filter, keeping the inverse FFT on consecutive frequency planes."""
    import torch
    n = volume.shape[0]
    spectrum = torch.fft.rfftn(volume)
    if 120 <= n <= 216 and torch.backends.mkl.is_available() and torch.get_num_threads() >= 32:
        # With many MKL threads a row-major C2R transform can spend
        # more time rearranging data than transforming it. Place the
        # product in plane order while multiplying, without a copy.
        filtered = spectrum.new_empty((n // 2 + 1, n, n)).movedim(0, -1)
        torch.mul(spectrum, weights, out=filtered)
    else:
        filtered = spectrum * weights
    del spectrum
    return torch.fft.irfftn(filtered, s=volume.shape)


def map_contrast(vol, apix: float, res_a: float = 8.0, top: float = 0.01) -> dict:
    """The sign of a map's strongest density: the share of its strongest voxels by |map| (low-passed to res_a, about
    its median, inside a sphere of 0.45 of the box) that is negative - the top `top` of the sphere, at most the top
    PARTICLE_TOP of the particle's voxels (>= SIGNIFICANT_SD x the robust noise sd of the sphere's outer shell, 0.38 -
    0.45 of the box). Protein is white in every Celeris map (2D, 3D,
    exports), so a share near 1 means the particle images went in with the protein dark (the contrast inverted: an
    import's wrong guess, a stack written dark). vol: a map, or a pair of half maps (their average). Returns
    dict(negative_share, dark). The map is binned to <= res_a / 2.5 voxels first (a box 726 map: about 1 s on the
    CPU). Read it on an unmasked map: a solvent mask made from the positive density of a dark-protein map leaves the
    protein out (AAV2's masked map 0.57, unmasked 1.00)."""
    import torch
    s = max(1, int(res_a / 2.5 / apix))

    def binned(m):          # (binned where the map is: a GPU map leaves as a small one, no full-size copy made)
        m = m.detach() if torch.is_tensor(m) else torch.as_tensor(np.asarray(m, np.float32))
        if s > 1:           # (the pooling drops the last n % s planes itself: no cropped copy)
            m = torch.nn.functional.avg_pool3d((m if m.dtype == torch.float32 else m.float())[None, None], s)[0, 0]
        return m.float().cpu()
    none = dict(negative_share=None, dark=False)
    dif = None                                          # half maps: their difference / 2 is the average's noise
    if isinstance(vol, (tuple, list)):
        ms = [binned(m) for m in vol if m is not None]
        if not ms:
            return none
        v = sum(ms) / len(ms)
        if len(ms) == 2 and ms[0].shape == ms[1].shape:
            dif = 0.5 * (ms[0] - ms[1])
        del ms
    else:
        v = binned(vol)
    if v.ndim != 3 or len(set(v.shape)) != 1 or v.shape[0] < 8:     # (maps here are cubic; anything else unchecked)
        return none
    n = v.shape[0]
    a = apix * s
    lp = torch.exp(-0.5 * (kgrid3(n, "cpu") / (n * a / res_a)) ** 2)
    x = _contrast_lowpass(v, lp)
    c = torch.arange(n, dtype=torch.float32) - n // 2
    r = torch.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2)
    # NumPy packs a Boolean selection directly, without constructing
    # an int64 (z, y, x) tuple for each selected voxel.
    inside = (r < 0.45 * n).numpy()
    if dif is not None:
        del r
        shell = torch.from_numpy(_contrast_lowpass(dif, lp).numpy()[inside])
        del dif
    else:
        shell = torch.from_numpy(x.numpy()[(r >= 0.38 * n).numpy() & inside])
        del r
    x = torch.from_numpy(x.numpy()[inside])
    del inside, lp, v
    x = x - _contrast_median(x)
    if not bool(torch.isfinite(x).all()) or float(x.abs().max()) <= 0:
        return none
    # the particle's voxels: >= SIGNIFICANT_SD x the noise (robust sd of the half maps' difference / 2, else of the
    # sphere's outer shell - a tightly boxed capsid reaching that shell read its own density as noise), so the top set
    # is a share of the particle's volume, not of the box - with the top 1 % of the whole sphere a 20 A ball in a 320 A box
    # (0.3 % of the sphere) filled it with half-negative solvent noise and read 0.28 - 0.35. A masked map (no noise
    # in the shell): its non-zero voxels; fewer than 20 particle voxels: not measured (None, no warning)
    sh = shell - _contrast_median(shell)
    noise = 1.4826 * float(_contrast_median(sh.abs())) if sh.numel() else 0.0
    sig = x.abs() >= SIGNIFICANT_SD * noise if noise > 0 else x != 0
    significant = int(sig.sum())
    if significant < 20:     # no particle above the noise (or nothing at all): not measured, no warning
        return none
    # the strongest k voxels: the top `top` of the sphere (as measured on the real maps below), at most the top
    # PARTICLE_TOP of the particle's own voxels (a small particle in a large box: its core, not the solvent)
    k = max(20, min(int(top * len(x)), int(PARTICLE_TOP * significant)))
    sel = x[torch.topk(x.abs(), min(k, len(x))).indices]
    neg = float((sel < 0).float().mean())
    return dict(negative_share=round(neg, 3), dark=bool(neg >= DARK_SHARE))


DARK_MAP_WARNING = ("the map's strongest density is negative ({share:.0%} of its brightest voxels): the protein is dark "
                    "in these particle images (the contrast is inverted). Every map Celeris makes has white protein, "
                    "and the masks, the map's envelope and the pose searches assume it. Check the 2D classes; import "
                    "the particles again with invert set the other way (ImportParticles invert), or extract them again "
                    "with the right dark setting")


def mrc_axes(header) -> tuple:
    """(MAPC, MAPR, MAPS) of an MRC header: which of x (1), y (2), z (3) the file's columns, rows and sections are;
    (1, 2, 3) when the fields are missing or not a permutation (old or broken writers)."""
    try:
        axes = (int(header.mapc), int(header.mapr), int(header.maps))
    except (AttributeError, TypeError, ValueError):
        return (1, 2, 3)
    return axes if sorted(axes) == [1, 2, 3] else (1, 2, 3)


def to_zyx(data: np.ndarray, axes: tuple) -> np.ndarray:
    """A 3D array in the file's (section, row, column) order -> (z, y, x) for MAPC / MAPR / MAPS = axes (a view)."""
    if data.ndim != 3 or tuple(axes) == (1, 2, 3):
        return data
    pos = {axes[0]: 2, axes[1]: 1, axes[2]: 0}          # axis (1 = x) -> its position in the file's array
    return data.transpose(pos[3], pos[2], pos[1])


def zyx_shape(shape: tuple, axes: tuple) -> tuple:
    """The (z, y, x) shape of a 3D file array of `shape` (sections, rows, columns) with MAPC / MAPR / MAPS = axes."""
    if len(shape) != 3 or tuple(axes) == (1, 2, 3):
        return tuple(shape)
    by_axis = {axes[0]: shape[2], axes[1]: shape[1], axes[2]: shape[0]}
    return (by_axis[3], by_axis[2], by_axis[1])


# voxel spacings (x, y, z) that differ by more than this share of the largest are not cubic: such a map is resampled
VOXEL_TOL = 1e-3


def header_voxel_sizes(header) -> np.ndarray:
    """(x, y, z) voxel spacing (A) of an MRC header: CELLA / MX, MY, MZ (per x, y, z in MRC2014, not per file axis);
    0 where the header has none."""
    out = []
    for c, m in ((header.cella.x, header.mx), (header.cella.y, header.my), (header.cella.z, header.mz)):
        out.append(float(c) / float(m) if float(m) > 0 else 0.0)
    return np.array(out, float)


def voxel_sizes(path: str) -> np.ndarray | None:
    """(x, y, z) voxel spacing (A) of an MRC file, None when it cannot be read as one."""
    import mrcfile
    try:
        with mrcfile.open(path, permissive=True, header_only=True) as f:
            return header_voxel_sizes(f.header)
    except Exception:                                       # noqa: BLE001 - not an MRC file
        return None


def anisotropic(vs) -> bool:
    """True when voxel spacings (x, y, z) are all known and are not cubes."""
    if vs is None:
        return False
    a = np.asarray(vs, float)
    return bool(a.min() > 0 and np.ptp(a) > VOXEL_TOL * a.max())


def cubic_shape(shape_zyx, vs_xyz) -> tuple:
    """The (z, y, x) size of a map with spacings vs (x, y, z) resampled to cubic voxels of the finest spacing: every
    new voxel inside the old map's extent, voxel 0 where it was."""
    a = float(min(vs_xyz))
    sp = (vs_xyz[2], vs_xyz[1], vs_xyz[0])
    return tuple(int(math.floor((n - 1) * float(s) / a + 1e-6)) + 1 for n, s in zip(shape_zyx, sp))


def to_cubic_voxels(v: np.ndarray, vs_xyz) -> tuple[np.ndarray, float]:
    """A 3D map (z, y, x) with voxel spacings vs (x, y, z) resampled by cubic B-splines onto cubic voxels of the
    finest spacing, voxel 0 kept in place (so the header origin stays right); (map, spacing). Jobs work on cubic
    voxels with one pixel size: read with the x spacing alone, such a map put every coordinate along y and z off by
    the ratio of the spacings."""
    from scipy import ndimage
    a = float(min(vs_xyz))
    step = np.array([a / float(vs_xyz[2]), a / float(vs_xyz[1]), a / float(vs_xyz[0])])        # z, y, x
    out = ndimage.affine_transform(np.asarray(v, np.float32), step, output_shape=cubic_shape(v.shape, vs_xyz),
                                   order=3, mode="nearest", prefilter=True)
    return np.ascontiguousarray(out, np.float32), a


def mrc_origin(path: str, apix: float) -> tuple:
    """Å of a map's voxel 0 (x, y, z): the header's origin, else its n?start x its voxel spacing (n?start in the file's
    axis order; each axis's own spacing when the voxels are not cubes)."""
    import mrcfile
    with mrcfile.open(path, permissive=True, header_only=True) as f:
        h = f.header
        o = np.array([float(h.origin.x), float(h.origin.y), float(h.origin.z)])
        if not np.any(o):
            axes = mrc_axes(h)              # n?start follow the file's axes (as importmap._header)
            st = (float(h.nxstart), float(h.nystart), float(h.nzstart))
            vs = header_voxel_sizes(h)
            o = np.array([st[axes.index(k)] for k in (1, 2, 3)]) * (vs if anisotropic(vs) else apix)
    return tuple(float(x) for x in o)


def _writable_pixels(data: np.ndarray, dtype: np.dtype | type | None) -> np.ndarray:
    """Reuse the private RAM buffer from mrcfile.open when no conversion is needed."""
    pixels = np.asarray(data, dtype=dtype, order="C")
    if pixels.flags.writeable:
        return pixels
    # mrcfile marks its in-memory bytearray read-only for mode "r". A view
    # can own the writable flag without changing the reader or the file.
    # Other backings (immutable bytes, mapped files) get an independent copy.
    base = pixels
    while isinstance(base, np.ndarray):
        base = base.base
    if isinstance(base, memoryview) and isinstance(base.obj, bytearray) and not base.readonly:
        pixels = pixels.view()
        pixels.setflags(write=True)
        return pixels
    return pixels.copy()


_READ_TILE_BYTES = 32 << 20


def _read_pixels(
    f: MrcObject,
    *, alloc: Callable | None = None, workers: int = 8, buffer_size: int | None = None,
) -> np.ndarray | None:
    """Read plain MRC pixels into owned RAM or a movie worker's output buffer.

    The library handles compression, padding and malformed headers. A sequential
    movie reader already has the file in memory and needs only one readinto.
    """
    import mrcfile
    from mrcfile.mrcfile import MrcFile

    if buffer_size is None and type(f) is not MrcFile:
        return None
    stream = getattr(f, "_iostream", None)
    if stream is None or stream.tell() != f.header.nbytes + int(f.header.nsymbt):
        return None
    start = stream.tell()
    if buffer_size is None:
        fd = stream.fileno()
        buffer_size = os.fstat(fd).st_size
    else:
        workers = 1
    size = buffer_size - start
    if alloc is None and (size < 2 * _READ_TILE_BYTES or int(f.header.mode) != 2):
        return None
    try:
        dtype = mrcfile.utils.data_dtype_from_header(f.header)
        shape = mrcfile.utils.data_shape_from_header(f.header)
    except ValueError:
        return None
    if len(shape) != 3 or min(shape) <= 0 or dtype.itemsize * math.prod(map(int, shape)) != size:
        return None
    if alloc is None and dtype != np.float32:
        return None
    workers = min(workers, size // _READ_TILE_BYTES) if hasattr(os, "preadv") else 1
    if hasattr(os, "sched_getaffinity"):
        workers = min(workers, len(os.sched_getaffinity(0)))
    if workers < 2 and alloc is None:
        return None
    data = (np.empty if alloc is None else alloc)(shape, dtype)
    raw = memoryview(data).cast("B")

    def read_part(i: int) -> bool:
        lo, hi = size * i // workers, size * (i + 1) // workers
        try:
            return os.preadv(fd, [raw[lo:hi]], start + lo) == hi - lo
        except OSError:
            # Some filesystems only support ordinary sequential reads.
            return False

    if workers >= 2:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            if all(pool.map(read_part, range(workers))):
                return data
        if alloc is None:
            return None
    # Positional reads leave the stream at the start of the pixels.
    if stream.readinto(raw) != size:
        raise EOFError("short MRC movie data block")
    return data


def read_mrc(path: str, cubic: bool = False):
    """(data as a writable float32 array (z, y, x) or (n, y, x), pixel size A). A 3D map whose MAPC / MAPR / MAPS are
    not 1 2 3 (EMDB has every order) is transposed to (z, y, x); read as if xyz, one swap of two axes is a mirror. The
    pixel size is the x axis's (CELLA / MX are per x, y, z in MRC2014, not per file axis);
    cubic=True (maps, not stacks): a map whose x, y, z spacings differ is resampled to cubic voxels of the finest one
    (to_cubic_voxels), which is then the pixel size."""
    import mrcfile
    from . import pathmap
    from mrcfile.mrcfile import MrcFile
    delayed = hasattr(os, "preadv") and hasattr(MrcFile, "_read_data")
    with mrcfile.open(pathmap.native(path), permissive=True, header_only=delayed) as f:
        axes = mrc_axes(f.header)
        raw = _read_pixels(f) if delayed else None
        if raw is None:
            if delayed:
                f._read_data()
            raw = f.data
        if np.ndim(raw) == 3 and axes != (1, 2, 3):
            raw = to_zyx(raw, axes)
        v = _writable_pixels(raw, np.float32)
        vs = header_voxel_sizes(f.header)
        if cubic and v.ndim == 3 and anisotropic(vs):
            return to_cubic_voxels(v, vs)
        return v, float(f.voxel_size.x)


def micrograph_image(a: np.ndarray, path: str = "") -> np.ndarray:
    """A micrograph's pixels as (ny, nx): a single-section stack (1, ny, nx) - MRC images as some programs and EMPIAR
    entries write them (EMPIAR-11544), read in place by an ImportMicrographs job - loses its length-1 axis; a stack of
    several sections is refused (a micrograph is one image)."""
    if a.ndim == 3 and a.shape[0] == 1:
        return a[0]
    if a.ndim != 2:
        raise ValueError(f"{os.path.basename(path) or 'micrograph'}: {a.shape} is not one image (ny, nx)")
    return a


def read_micrograph(path: str, dtype=None) -> np.ndarray:
    """A micrograph file's pixels (ny, nx) in memory (a copy; dtype None: as stored), through micrograph_image: every
    reader of micrographs (pipeline._load_mic, micview, manualpick, jobview, subparticles, denoise, placespa) reads them
    here. In file order (rows = y): the header's MAPC / MAPR are not applied to images, as pick coordinates assume.
    A micrograph that has a valid compact copy (micstore.py: <name>.mrc.m8z, float32 pixels) is read from it - the
    only copy once its MRC is deleted; otherwise from the MRC (float16 or float32 as stored)."""
    from . import micstore
    a = micstore.read(path, dtype)
    return a if a is not None else read_mrc_micrograph(path, dtype)[0]


def read_mrc_micrograph(path: str, dtype=None):
    """(pixels (ny, nx) of the MRC file itself, pixel size A): read_micrograph without the compact copy."""
    import mrcfile
    with mrcfile.open(path, permissive=True) as f:
        return micrograph_image(_writable_pixels(f.data, dtype), path), float(f.voxel_size.x)


def mrc_axes_of(path: str) -> tuple:
    """mrc_axes of a file's header (reads the header only)."""
    import mrcfile
    with mrcfile.open(path, permissive=True, header_only=True) as f:
        return mrc_axes(f.header)


try:
    from ._mapstats import stats as _vector_stats
except ImportError:
    _vector_stats = None


_OVERLAP_BYTES = 64 << 20


def _map_stats_blocks(
    x: np.ndarray, mean: np.float32, work: np.ndarray, vector_stats: Callable | None,
) -> tuple[np.float32, np.float32, np.float32]:
    """Compute extrema and squared deviations using a bounded workspace."""
    # Preserve the existing NumPy pairwise reduction order across blocks.
    if x.size > work.size:
        mid = (x.size // 2) // 8 * 8
        a, b, left = _map_stats_blocks(x[:mid], mean, work, vector_stats)
        c, d, right = _map_stats_blocks(x[mid:], mean, work, vector_stats)
        return np.minimum(a, c), np.maximum(b, d), left + right
    source, tmp = x, work[:x.size]
    if x.dtype == np.float16:
        # Widen exactly, then reuse the same buffer for the squared
        # deviations. The SIMD routine loads each lane before storing it.
        np.copyto(tmp, x)
        x = tmp
    if vector_stats is None:
        lo, hi = x.min(), x.max()
        np.subtract(x, mean, out=tmp)
        np.square(tmp, out=tmp)
    else:
        lo, hi = vector_stats(x, tmp, mean)
        if lo == 0 or hi == 0:  # SIMD lanes can break signed-zero ties differently from NumPy.
            return _map_stats_blocks(source, mean, work, None)
    return lo, hi, tmp.sum()


def _parallel_map_stats(x: np.ndarray, mean: np.float32) -> tuple:
    """Use the same four subtrees and FP32 additions with either leaf implementation."""
    def halves(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mid = (a.size // 2) // 8 * 8
        return a[:mid], a[mid:]

    def deviations(part: np.ndarray) -> tuple:
        return _map_stats_blocks(part, mean, np.empty(1 << 18, np.float32), _vector_stats)

    left, right = halves(x)
    parts = (*halves(left), *halves(right))
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = [pool.submit(deviations, p) for p in parts[1:]]
        lows, highs, (a, b, c, d) = zip(deviations(parts[0]), *(task.result() for task in pending))
    return np.minimum.reduce(lows), np.maximum.reduce(highs), (a + b) + (c + d)


def _header_stats(m, data: np.ndarray, chunk: int = 1 << 20):
    """mrcfile's update_header_stats for stacks and large maps, the same header fields (dmin / dmax / dmean / rms), with
    min / max taken on float32 copies of 1M-value chunks: numpy's float16 min / max took 0.25 s for a 4092 x 5760
    micrograph and 0.12 s for a 180-particle stack of 240 px (0.04 / 0.02 s this way; exact: float16 -> float32 is)."""
    import warnings
    f = data.reshape(-1)
    # Keep the full NumPy mean even for large maps. Chunk means round differently.
    mean = data.mean(dtype=np.float32)
    if data.dtype == np.float32 or (data.dtype == np.float16 and np.isfinite(mean)):
        aligned = f.flags.aligned and f.flags.c_contiguous and np.isfinite(mean)
        if aligned and data.dtype == np.float32 and data.nbytes >= _OVERLAP_BYTES:
            lo, hi, total = _parallel_map_stats(f, mean)
        else:
            work = np.empty(min(f.size, 1 << 19), dtype=np.float32)
            lo, hi, total = _map_stats_blocks(f, mean, work, _vector_stats if aligned else None)
        rms = np.sqrt(np.float32(total / np.float64(f.size)))
    else:
        lo, hi = np.float32(np.inf), np.float32(-np.inf)
        for i in range(0, f.size, chunk):
            part = f[i:i + chunk].astype(np.float32, copy=False)
            lo, hi = np.minimum(lo, part.min()), np.maximum(hi, part.max())
            del part
        rms = data.std(dtype=np.float32)
    if np.isnan(lo):
        warnings.warn("Data array contains NaN values", RuntimeWarning)
    if np.isinf(lo) or np.isinf(hi):
        warnings.warn("Data array contains infinite values", RuntimeWarning)
    m.header.dmin = np.float32(lo)
    m.header.dmax = np.float32(hi)
    m.header.dmean = mean
    m.header.rms = rms


def _sparse_runs(data: np.ndarray) -> np.ndarray | None:
    """Byte ranges to write in a mostly empty mask, or None for a dense write."""
    block = 16384
    if os.name != "posix" or data.nbytes < 16 << 20:
        return None
    raw = data.reshape(-1).view(np.uint8)
    # Skip the scan for ordinary maps. Test bits, since -0.0 must survive.
    if raw[:4096].any() or raw[-4096:].any():
        return None
    end = len(raw) // block * block
    words = raw[:end].view(np.uint64).reshape(-1, block // 8)
    live = np.bitwise_or.reduce(words, axis=1) != 0
    if np.count_nonzero(live) > len(live) // 2:
        return None
    # Always write any partial last block. Bound seeks on fragmented masks.
    edges = np.flatnonzero(np.diff(np.r_[False, live, end < len(raw), False]))
    if len(edges) > 2048:
        return None
    return (edges * block).reshape(-1, 2)


def _write_pixels(f: BinaryIO, start: int, data: np.ndarray, runs: np.ndarray | None = None) -> None:
    """Write a contiguous volume or just populated ranges in a fresh file."""
    if runs is None:
        runs = _sparse_runs(data)
    raw = memoryview(data).cast("B")
    if runs is None:
        f.seek(start)
        f.write(raw)
    else:
        for lo, hi in runs:
            f.seek(start + int(lo))
            f.write(raw[lo:hi])
        f.truncate(start + len(raw))


@contextmanager
def _map_output(tmp: str | Path, data: np.ndarray) -> Iterator[MrcObject]:
    import mrcfile
    from mrcfile.mrcobject import MrcObject

    overlap = os.name == "posix" and data.dtype == np.float32 and data.nbytes >= _OVERLAP_BYTES
    runs = None if overlap else _sparse_runs(data)
    if (runs is None and not overlap) or not hasattr(MrcObject, "_create_default_attributes"):
        with mrcfile.new(tmp, overwrite=True) as m:
            yield m
        return

    m = MrcObject()
    m._create_default_attributes()
    with open(tmp, "wb") as f:
        start = m.header.nbytes + m.extended_header.nbytes
        if overlap:
            # Share the input without a copy. Keep NumPy statistics on the
            # caller thread for its floating-point and warning settings.
            with ThreadPoolExecutor(max_workers=1) as pool:
                pixels = pool.submit(_write_pixels, f, start, data)
                yield m
                pixels.result()
        else:
            yield m
            _write_pixels(f, start, m.data, runs)
        f.seek(0)
        f.write(m.header)
        f.write(m.extended_header)


def write_mrc(path: str, data, apix: float, dtype: str = "float32", origin_a=None) -> str:
    """A map or stack (array or tensor, any device) as MRC: float32 (mode 2) or float16 (mode 12), pixel size apix,
    origin_a (x, y, z A, the header's origin; None: 0), written to a temporary name and renamed onto path. Returns
    path."""
    if hasattr(data, "detach"):                         # a tensor
        data = data.detach().cpu().numpy()
    data = np.ascontiguousarray(data, dtype=np.float16 if dtype == "float16" else np.float32)
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    base, ext = os.path.splitext(path)
    tmp = f"{base}.tmp{os.getpid()}_{threading.get_ident()}{ext}"
    try:
        with _map_output(tmp, data) as m:
            if data.size and (data.dtype == np.float16 or data.size >= 1 << 20):
                m.update_header_stats = lambda: None    # avoid set_data allocating a map-sized temporary
                m.set_data(data)
                _header_stats(m, data)
            else:
                m.set_data(data)
            m.voxel_size = apix
            if origin_a is not None:
                m.header.origin.x, m.header.origin.y, m.header.origin.z = (float(x) for x in origin_a)
        pathmap.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path
