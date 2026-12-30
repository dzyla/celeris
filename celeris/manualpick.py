# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Manual picking with a non-neural boxer trained from accepted and rejected examples. The user picks particles by
hand on a few micrographs; train() turns those picks into a few 2D templates (crops from the binned, phase-flipped
micrographs, centred and rotationally aligned into reference-free class averages, ~1 s); suggest() picks the next
micrographs with them (picking.template_candidates: every candidate keeps its score, so the threshold moves without
picking again); corrections also train a regularized discriminant on template and rejected-example matches and
local shape statistics, which changes the candidates' scores, not their places. Grouped validation must improve before
the correction is enabled. The user retrains and
finally runs the job. One job is both a manual and a learned picker (setting picks_from):
    "both"    every micrograph is picked with the templates through the queue. On a micrograph the user picked, the
              user's picks stay as they are and the learned picks are added to them: none within the minimum distance
              (at least Extract's duplicate distance: own_radius) of a pick of the user's, none where the user removed a suggestion (repick_mine off: those micrographs
              keep exactly the user's picks).
    "manual"  the output is exactly the user's picks: no training, no templates, no micrograph read.
The output is a Pick job's: a "picks" table and catalog rows (Extract reads it); its `source` column says where
each pick came from (SOURCES: 0 learned, 1 clicked by the user, 2 a suggestion the user accepted), `manual` is 1 for
the user's picks (1 and 2: later jobs keep them whatever the threshold).

    j = manualpick_job(project, mc, ManualPickSettings(diameter_a=130))     status "waiting" (for the user)
    set_picks(project, j, stem, picks=[[x_a, y_a, 0], ...])                 by hand (the dashboard does this)
    queue_run(project, j, "manual") -> run_manualpick(project, j)            the hand picks alone, or
    train(project, j); suggest(project, j)                                    templates, then the next micrographs
    queue_run(project, j, "both") -> run_manualpick(project, j)              every micrograph

Interactive state (dashboard process): jobs/NNN/data/jNNN_manualpick.json - per micrograph (movie id) the user's
picks [x_a, y_a, src] (src 0: clicked, 1: an accepted suggestion), the rejected suggestions [x_a, y_a], and its state
("suggested": suggestions not yet checked, "reviewed": picks final) and its painted zones ([x_a, y_a, r_a, +1 excluded /
-1 not], in order); the lowest template score (threshold) and the power range (power_lo / power_hi: the power
score - the local standard deviation of the band-passed micrograph over its median; high:
carbon edges, ice, contamination, aggregates; low: empty ice); excluded zones found by themselves (zone_maps: cells
of half a diameter denser than ~8 diameters around them by more than zone_dark robust standard deviations - ethane /
ice balls, carbon edges - or over ~4 diameters denser than the micrograph's median by more than zone_mean - carbon,
thick ice); templates switched off ("off": their candidates
are never picked, and the picks that made them - data/jNNN_members.json, each training pick's template - are "junk":
left out of the next trainings and scored as negatives, until put back); the templates' version and training numbers. Every pick trains (clicked and accepted, on any
micrograph), whatever the micrograph's state. Templates: maps/jNNN_templates.mrcs (white protein at the picker's working pixel size, diameter/20).
Suggestions: data/NNN/Suggest/<stem>.npz (all candidates of a micrograph: xy_a, score, ok, template version).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch

from . import pathmap
from . import gpu
from . import picking as pk
from .plotstyle import themed
from .preprocess import _grid, _shift_phase
from .project import SET_JOBS, Job, Project, logged


@dataclass
class ManualPickSettings:
    diameter_a: float = 0.0             # particle diameter (A): the circle drawn around each pick, the templates'
                                        # window and the spacing of picks (as a Pick job's); 0: measured in the picker
                                        # first (scheduler.change_settings)
    dark: bool = True                   # particles darker than the background (cryo); False for negative stain
    templates: int = 4                  # templates trained from the picks: 2D classes of them (one per ~10 picks
                                        # while there are few)
    suggest: int = 4                    # micrographs picked with the templates per Suggest, for you to check
    min_dist_frac: float = 0.5          # x diameter: the closest two picks may be (template picker and Pick all)
    curate: int = 0                     # a Curate or Starred job: only its micrographs are shown and picked (set by
                                        # choosing it as the micrographs input); 0: every micrograph
    picks_from: str = "both"            # what the job's output holds. both: your picks and, on every micrograph, the
                                        # picks of the picker trained on them. manual: exactly your picks - no
                                        # training and no template picking (the picker page sets it: Use my picks
                                        # only / Pick all micrographs)
    repick_mine: bool = True            # picks_from both: the learned picker also picks the micrographs you picked
                                        # and adds the particles you did not click. Your picks stay as they are, a
                                        # learned pick closer than the minimum distance to one of yours (at least
                                        # half the diameter: Extract's duplicate distance) is not added,
                                        # and a suggestion you removed stays out. What is added is held to your own
                                        # picks on that micrograph: nothing scoring under the 10th percentile of the
                                        # scores the picker gives them, and at most twice your number of picks unless
                                        # the candidates score at least as well as the lower quartile of yours. Off:
                                        # every micrograph with a pick of yours keeps exactly
                                        # your picks - for micrographs on which you picked every particle and want
                                        # nothing added


PICKS_FROM = ("both", "manual")
SOURCES = ("learned", "manual", "accepted")     # the picks table's `source` column: 0 picked by the trained picker,
                                                # 1 clicked by the user, 2 a suggestion of the picker the user accepted


MAX_STD, MAX_MEAN = 2.0, 3.0            # contamination filters of picking.select (the Pick job's defaults); MAX_STD is
                                        # the default power_hi here
CARBON_LEVEL = 0.95                     # carbon passes at most this x the hole's electrons: 0.58 - 0.92 on carbon, 0.96 -
                                        # 0.995 on slopes of the ice that carbon_cells took for it (16 of 40 micrographs
                                        # of one set, 10 % of its particles)
ZONE_DARK, ZONE_MEAN = 6.0, 8.0         # default zones (robust sd): contamination, carbon / thick ice - see zone_maps
                                        # CryoPPP 10017 / 10005 / 10081 (84 / 29 / 300 micrographs, curated sets),
                                        # with the carbon: curated particles left out 6.1 / 1.2 / 1.1 % at a dense
                                        # limit of 5, 1.7 / 0.7 / 1.0 % at 8 (contamination alone 0.15 / 0.13 / 1.0 %);
                                        # at 5 it left out more curated particles than false candidates on 10017
                                        # (2,535 vs 1,206: particles in the thicker ice by the hole edges), at 8 690 vs
                                        # 386; our set B: the same at 5 and 8 (our picks 5.2 vs 5.1 %)
ZONE_FINE, ZONE_GROW = 4, 1.0           # zones on cells of 1/ZONE_FINE of zone_maps' (bilinear), grown by ZONE_GROW x
                                        # the diameter (a disk): our set B, 34 reviewed micrographs, our
                                        # 7,218 picks vs 1,307 junk (removed + switched-off templates' picks): at 5 %
                                        # of the picks left out 14.7 % of the junk is (half-diameter cells grown by
                                        # one cell: 10.1 %; smooth, grown by the radius: 8.6 %); at 2 %: 7.3 vs 5.5 %
# Scores calibrated to defocus: the median score of the user's picks per micrograph
# against its defocus, a line, each micrograph's scores x (line at the median defocus / line at its own), within 0.5 - 2.
# The picks' median moved with defocus (r 0.83 on our set B, 0.63-0.82 on CryoPPP 10017 / 10005 / 10081); fitted on
# 8 micrographs (40 draws) the spread of that median between micrographs fell 0.95 -> 0.67, 1.00 -> 0.52,
# 0.83 -> 0.61, 0.69 -> 0.34 (of the picks' IQR) and the F1 of one threshold for all micrographs moved +0.011 /
# -0.006 / +0.006 / +0.004 (worst draw -0.013 / -0.016 / -0.012 / -0.001); on 3 micrographs worst draws lost up to
# 0.18, so CAL_MIN. Subtracting the line instead of the ratio: the same within 0.01; the median of all candidates (no
# labels) instead of the picks': less of the spread removed (0.62-0.90).
MIN_CHECKED = 10                                # picks on checked micrographs for a threshold by F1 (choose_threshold)
CAL_MIN, CAL_PICKS, CAL_RANGE = 8, 5, 2000.0    # micrographs with >= CAL_PICKS picks; their defocus range (A)
MATCH = 0.3                             # x diameter: a pick and a candidate this close are the same particle
MAX_TRAIN = 3000                        # picks used for templates at most (random subset beyond)


def manualpick_label(s: ManualPickSettings) -> str:
    return f"d{s.diameter_a:g}" if s.diameter_a > 0 else ""


def sized(job: Job) -> ManualPickSettings:
    """The job's settings; an error while it has no particle diameter."""
    s = settings(job)
    if not s.diameter_a > 0:
        raise ValueError(f"{job.name}: measure the particle first (drag across one on a micrograph)")
    return s


def manualpick_job(project: Project, micrographs, s: ManualPickSettings, label: str = "") -> Job:
    """A ManualPick job, waiting for the user (the dashboard's picker); Pick all queues it."""
    mc = project.job(micrographs)
    if mc.type in SET_JOBS:                         # (jobinputs.apply stores these as curate already)
        s = replace(s, curate=mc.id)
        mc = project.job(mc.params["micrographs"])
    cj = project.job(s.curate) if s.curate else None
    j = project.new_job("ManualPick", dict(asdict(s), micrographs=mc.id), [mc] + ([cj] if cj is not None else []),
                        label or manualpick_label(s))
    project.set_status(j, "waiting", dict(waiting="pick particles by hand, then use your picks only, or train the "
                                                  "picker and pick all micrographs"))
    return j


# ------------------------------------------------------------------------------------------- interactive state
_locks: dict = {}
_glock = threading.Lock()


def lock(job: Job) -> threading.Lock:
    """One writer per job in the dashboard process (picks saved while a training reads them)."""
    with _glock:
        return _locks.setdefault(job.path, threading.RLock())


def _state_path(job: Job) -> str:
    return job.out("manualpick.json")


def load_state(job: Job) -> dict:
    p = _state_path(job)
    st = dict(mics={}, threshold=None, power_lo=None, power_hi=MAX_STD, zone_dark=ZONE_DARK, zone_mean=ZONE_MEAN,
              calibrate=True, calib=None, off=[], junk={},
              junk_base={}, version=0, train=None, t_edit=0.0)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            st.update(json.load(fh))
    return st


def save_state(job: Job, st: dict):
    p = _state_path(job)
    tmp = f"{p}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(st, fh)
    pathmap.replace(tmp, p)


def settings(job: Job) -> ManualPickSettings:
    from .jobspec import settings_of
    return settings_of(job, ManualPickSettings)


def micrographs(project: Project, job: Job):
    """The job's micrographs: all of its MotionCtf job's, or those its curate job (Curate / Starred) keeps."""
    mi = project.micrographs(project.job(job.params["micrographs"]))
    if job.params.get("curate"):
        from . import curate as cur
        cj = project.job(job.params["curate"])
        from .pipeline import gate_mismatch
        if why := gate_mismatch(project, [job], cj):  # (a set of another MotionCtf job's micrographs)
            raise ValueError(why)
        mi = mi[~mi["movie_id"].astype(int).isin(cur.rejected(project, cj, mi["movie_id"], strict=True))].reset_index(
            drop=True)
    return mi


def movie_of(project: Project, job: Job, stem: str) -> int:
    mi = micrographs(project, job)
    r = mi[mi["stem"] == stem]
    if not len(r):
        raise KeyError(f"no micrograph {stem} in {project.job(job.params['micrographs']).name}")
    return int(r["movie_id"].iloc[0])


def _editable(job: Job):
    if job.status in ("queued", "running"):
        raise ValueError(f"{job.name} is {job.status}: picks can change when it has finished (or stop it)")


def set_picks(project: Project, job, stem: str, picks=None, rejected=None, state: str | None = None,
              zones=None, order=None) -> dict:
    """Store one micrograph's picks ([x_a, y_a, src]), rejected suggestions ([x_a, y_a]), state and painted zones
    ([x_a, y_a, r_a, +1 / -1]). order: (page id, running number) of a save from the page - one that arrives after a
    newer save of the same page for this micrograph (an autosave overtaken by the beacon sent when the page went
    away) is dropped, the newer one stays - also when another page (the page loaded again) saved in between: the
    last number of each of the last SAVE_PAGES pages is kept."""
    job = project.job(job)
    _editable(job)
    mid = str(movie_of(project, job, stem))
    with lock(job):
        st = load_state(job)
        if order is not None and order[0] and order[1] is not None:
            seen = st.setdefault("saves", {}).setdefault(mid, {})       # page id -> its last number (the last pages)
            if not isinstance(seen, dict):
                seen = st["saves"][mid] = {}
            pg_, no = str(order[0]), int(order[1])
            if no < int(seen.get(pg_, -1)):
                return st["mics"].get(mid) or dict(picks=[], rejected=[], state="")
            seen.pop(pg_, None)
            seen[pg_] = no                                               # (the newest page last)
            while len(seen) > SAVE_PAGES:
                seen.pop(next(iter(seen)))
        m = st["mics"].setdefault(mid, dict(picks=[], rejected=[], state=""))
        if picks is not None:
            m["picks"] = [[round(float(p[0]), 1), round(float(p[1]), 1), int(p[2]) if len(p) > 2 else 0] for p in picks]
        if rejected is not None:
            m["rejected"] = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in rejected]
        if zones is not None:
            m["zones"] = [[round(float(z[0]), 1), round(float(z[1]), 1), round(float(z[2]), 1), 1 if z[3] > 0 else -1]
                          for z in zones]
        if state is not None:
            if state not in ("", "suggested", "reviewed"):
                raise ValueError(f"state {state!r}: '', suggested or reviewed")
            m["state"] = state
        m["t"] = st["t_edit"] = time.time()
        if not m["picks"] and not m["rejected"] and not m["state"] and not m.get("zones"):
            st["mics"].pop(mid)
        save_state(job, st)
    return m


SAVE_PAGES = 8          # set_picks order: pages whose last save number is remembered per micrograph
_KEEP = object()


def set_threshold(project: Project, job, threshold=_KEEP, power_lo=_KEEP, power_hi=_KEEP, zone_dark=_KEEP,
                  zone_mean=_KEEP, zone_carbon=_KEEP, calibrate=_KEEP, zone_junk=_KEEP) -> dict:
    """The filters of the template picks: lowest score, power range, zones by density (None: no limit / off), the
    carbon beyond a hole edge (zone_carbon: on / off), the junk network's zones (zone_junk: on / off), scores
    calibrated to defocus (calibrate: on / off)."""
    job = project.job(job)
    with lock(job):
        st = load_state(job)
        for k, v in (("threshold", threshold), ("power_lo", power_lo), ("power_hi", power_hi),
                     ("zone_dark", zone_dark), ("zone_mean", zone_mean)):
            if v is not _KEEP:
                st[k] = None if v is None else float(v)
        if zone_carbon is not _KEEP:
            st["zone_carbon"] = bool(zone_carbon)
        if zone_junk is not _KEEP:
            st["zone_junk"] = bool(zone_junk)
        if calibrate is not _KEEP:
            st["calibrate"] = bool(calibrate)
            if st.get("train"):
                _train_scores(st["train"], st["calibrate"])
        st["t_edit"] = time.time()
        save_state(job, st)
    return dict({k: st.get(k) for k in ("threshold", "power_lo", "power_hi", "zone_dark", "zone_mean")},
                zone_carbon=st.get("zone_carbon", True), zone_junk=st.get("zone_junk", True),
                calibrate=st.get("calibrate", True), calib=st.get("calib"), train=st.get("train"))


def _defocus(ctf) -> float:
    try:
        return 0.5 * (float(ctf.defocus_u) + float(ctf.defocus_v))
    except (AttributeError, TypeError, ValueError):             # no CTF fit
        return float("nan")


def fit_calibration(defocus_a, medians) -> dict | None:
    """The line of the picks' median score against defocus (one point per micrograph; CAL_MIN), or None."""
    d, m = np.asarray(defocus_a, float), np.asarray(medians, float)
    ok = np.isfinite(d) & np.isfinite(m)
    d, m = d[ok], m[ok]
    if len(d) < CAL_MIN or np.ptp(d) < CAL_RANGE:
        return None
    b, a = np.polyfit(d, m, 1)
    d0 = float(np.median(d))
    ref = float(a + b * d0)
    if not ref > 0:
        return None
    return dict(a=float(a), b=float(b), ref=ref, defocus_a=d0, n=int(len(d)), r=round(float(np.corrcoef(d, m)[0, 1]), 3),
                lo=float(d.min()), hi=float(d.max()))


def score_scale(st: dict, defocus_a: float) -> float:
    """What a micrograph's scores are multiplied by (1: no calibration, off, or no defocus); a defocus outside the
    fitted range counts as its nearest end (a near-focus micrograph at 0.14 um kept 232 of 497 candidates with the
    line extended, 24 raw)."""
    cal = st.get("calib")
    if not cal or not st.get("calibrate", True) or not np.isfinite(defocus_a):
        return 1.0
    e = cal["a"] + cal["b"] * min(max(defocus_a, cal.get("lo", -np.inf)), cal.get("hi", np.inf))    # not extrapolated
    return float(np.clip(cal["ref"] / e, 0.5, 2.0)) if e > 0 else 2.0


def _train_scores(info: dict, on: bool):
    """The training's pos / neg as shown and thresholded: raw, or x each one's micrograph's scale."""
    for k in ("pos", "neg"):
        raw, f = np.asarray(info.get(k + "_raw", info.get(k, [])), float), info.get(k + "_scale")
        info[k] = np.round(raw * np.asarray(f, float) if on and f is not None else raw, 4).tolist()


def _members(job: Job) -> dict:
    """The last training's picks per template: {movie id: [[x_a, y_a, template], ...]}."""
    p = job.find("members.json")
    if p is None:
        return {}
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def _junk_of(base: dict, members: dict, off) -> dict:
    """Junk picks: those carried from earlier trainings plus the members of the templates now off."""
    off = {int(k) for k in off}
    out = {k: [list(q) for q in v] for k, v in base.items()}
    for mid, ps in members.items():
        add = [[q[0], q[1]] for q in ps if int(q[2]) in off]
        if add:
            out.setdefault(mid, []).extend(add)
    return {k: v for k, v in out.items() if v}


def _is_junk(xy: np.ndarray, junk) -> np.ndarray:
    if not junk or not len(xy):
        return np.zeros(len(xy), bool)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(np.asarray(junk, np.float64).reshape(-1, 2)).query(xy, distance_upper_bound=1.0)
    return np.isfinite(d)


def set_off(project: Project, job, off) -> list:
    """Templates switched off (0-based): candidates they found best are not picked (e.g. one that averaged ice), and
    the picks that made them leave the next trainings (negatives instead)."""
    job = project.job(job)
    with lock(job):
        st = load_state(job)
        st["off"] = sorted({int(k) for k in off})
        st["junk"] = _junk_of(st.get("junk_base") or {}, _members(job), st["off"])
        st["t_edit"] = time.time()
        save_state(job, st)
    return st["off"]


def put_back(project: Project, job) -> int:
    """Every junk pick back into training (templates stay as they are, none off)."""
    job = project.job(job)
    with lock(job):
        st = load_state(job)
        n = sum(len(v) for v in (st.get("junk") or {}).values())
        st.update(junk={}, junk_base={}, off=[], t_edit=time.time())
        save_state(job, st)
    return n


def has_templates(job: Job) -> bool:
    return job.find("templates.mrcs") is not None


def set_settings(project: Project, job, diameter_a=None, templates=None) -> ManualPickSettings:
    """The particle size and the number of templates, at any time but while Pick all runs. A new size drops the
    templates (they are made at the particle's size: train again) and the score range; the picks stay."""
    job = project.job(job)
    _editable(job)
    old = settings(job)
    kw = {}
    if templates is not None:
        kw["templates"] = int(np.clip(int(templates), 1, 50))
    if diameter_a is not None:
        d = float(diameter_a)
        if not 10 <= d <= 5000:
            raise ValueError(f"particle diameter {d:g} A: between 10 and 5000 A")
        kw["diameter_a"] = round(d, 1)
    if not kw:
        return old
    project.update_params(job, **kw)
    if "diameter_a" in kw and kw["diameter_a"] != old.diameter_a:
        with lock(job):
            for nm in ("templates.mrcs", "templates.png", "members.json", "boxer.npz"):
                p = job.find(nm)
                if p:
                    os.remove(p)
            st = load_state(job)
            st.update(train=None, threshold=None, off=[], junk_base=st.get("junk") or {},
                      t_edit=time.time())
            save_state(job, st)
        job = project.job(job.id)
        if job.label == manualpick_label(old) and job.status != "running":
            job = project.rename(job, manualpick_label(settings(job)))
    return settings(project.job(job.id))


# ------------------------------------------------------------------------------------------------ micrographs
_mics: OrderedDict = OrderedDict()      # (project, MotionCtf job, movie id) -> (micrograph as stored, apix, CTF)
_mics_lock = threading.Lock()
_MIC_CACHE_BYTES = 256 << 20            # full-size float32 micrographs can be hundreds of MB each
_PREP_BYTES = 256 << 20                 # binned micrographs one training keeps on its device (a few MB each)


def load_mic(project: Project, mc: Job, row, dev) -> tuple[torch.Tensor, float, object]:
    """A micrograph (catalog row) on dev, with its pixel size and CTF; the last few are kept in host memory (training
    reads the same micrographs again)."""
    from .maputil import read_micrograph
    from .preprocess import CTFFit
    key = (project.root, mc.id, int(row.movie_id))
    with _mics_lock:
        hit = _mics.get(key)
        if hit is not None:
            _mics.move_to_end(key)
    if hit is None:
        a = read_micrograph(project.abs(row.path))
        from .pipeline_movie import _phase_shift_of
        c = CTFFit(row.defocus_u, row.defocus_v, row.defocus_angle, row.ctf_fit_res, 0.0, {})
        c.phase_shift = _phase_shift_of(row._asdict() if hasattr(row, "_asdict") else row)   # (a phase plate's: the
        hit = (a, float(row.apix), c)                                                       # flip follows its bands)
        with _mics_lock:
            _mics[key] = hit
            while len(_mics) > 8 or sum(v[0].nbytes for v in _mics.values()) > _MIC_CACHE_BYTES:
                _mics.popitem(last=False)
    return torch.as_tensor(hit[0], dtype=torch.float32, device=dev), hit[1], hit[2]


def _device():
    return gpu.default()


def _gpu_or_cpu(fn):
    """fn(dev) on the GPU, or on the CPU when the GPU has no room (a job of the queue may hold it)."""
    return gpu.retry_on_oom(lambda: fn(_device()), lambda: fn("cpu"))     # (the CPU after the except block)


def _work_apix(s: ManualPickSettings) -> float:
    return s.diameter_a / 20                     # picking.template_candidates' working pixel size


# ------------------------------------------------------------------------------- templates from picks (2D classes)
def _rot(x: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
    """(n, b, b) each rotated by its own angle (deg, bilinear) about the centre; b odd: about pixel b // 2, the
    centre the FFT shifts use too."""
    a = torch.deg2rad(ang.float().to(x.device))
    c, s = torch.cos(a), torch.sin(a)
    th = torch.zeros(len(a), 2, 3, device=x.device)
    th[:, 0, 0], th[:, 0, 1], th[:, 1, 0], th[:, 1, 1] = c, -s, s, c
    g = torch.nn.functional.affine_grid(th, (len(a), 1, *x.shape[-2:]), align_corners=False)
    return torch.nn.functional.grid_sample(x[:, None].float(), g, align_corners=False, padding_mode="zeros")[:, 0]


def _shift(x: torch.Tensor, dy: torch.Tensor, dx: torch.Tensor) -> torch.Tensor:
    """(n, b, b) moved by (+dx, +dy) px (Fourier, circular)."""
    b = x.shape[-1]
    ky, kx = _grid(b, b, 1.0, x.device)
    return torch.fft.irfft2(torch.fft.rfft2(x) * _shift_phase(ky, kx, dy.float(), dx.float()), s=(b, b))


def _lowpass(x: torch.Tensor, sigma_px: float) -> torch.Tensor:
    b = x.shape[-1]
    ky, kx = _grid(b, b, 1.0, x.device)
    return torch.fft.irfft2(torch.fft.rfft2(x) * torch.exp(-2 * math.pi ** 2 * sigma_px ** 2 * (ky * ky + kx * kx)),
                            s=(b, b))


def _radial(x: torch.Tensor) -> torch.Tensor:
    """Rotational average of one image (b, b) about its centre pixel."""
    b = x.shape[-1]
    c = torch.arange(b, device=x.device) - b // 2
    r = torch.sqrt(c[:, None] ** 2 + c[None, :] ** 2).round().long()
    prof = torch.zeros(int(r.max()) + 1, device=x.device).index_add_(0, r.flatten(), x.flatten())
    cnt = torch.bincount(r.flatten(), minlength=len(prof)).clamp_min(1)
    return (prof / cnt)[r]


def _centre(refs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Each image moved so the centre of mass of its positive density inside the mask is on the centre pixel."""
    b = refs.shape[-1]
    c = (torch.arange(b, device=refs.device) - b // 2).float()
    w = (refs * mask).clamp_min(0)
    tot = w.sum((1, 2)).clamp_min(1e-9)
    cy, cx = (w * c[:, None]).sum((1, 2)) / tot, (w * c[None, :]).sum((1, 2)) / tot
    return _shift(refs, -cy, -cx)


def _align(X: torch.Tensor, refs: torch.Tensor, angles: torch.Tensor, mask: torch.Tensor, smax: float):
    """Best reference, angle and shift of every image: X ~ shift_t(rot_a(ref_k)), |t| <= smax px. Returns k, angle
    (deg), dy, dx, score (correlation with the masked, normalised reference).

    One matrix product: the images against every rotated reference at every allowed shift (circular, as a correlation
    by FFT gives it). The shifts are few (49 at the working pixel), so this does less work than an inverse FFT per
    image, reference and angle, and it runs as a matrix product does on any processor."""
    K, A, b = len(refs), len(angles), X.shape[-1]
    dev = X.device
    R = _rot(refs.repeat_interleave(A, 0), angles.repeat(K)) * mask
    R = R - (R.sum((1, 2), keepdim=True) / mask.sum()) * mask
    R = (R / R.flatten(1).norm(dim=1).clamp_min(1e-9)[:, None, None]).flatten(1)
    c = torch.arange(b, device=dev) - b // 2
    iy, ix = torch.nonzero(c[:, None] ** 2 + c[None, :] ** 2 <= smax * smax, as_tuple=True)
    ty, tx = c[iy], c[ix]                                             # the allowed shifts (px)
    S, px = len(ty), torch.arange(b, device=dev)
    src = ((px[None, :, None] - ty[:, None, None]) % b * b + (px[None, None, :] - tx[:, None, None]) % b).flatten()
    F = X.flatten(1)
    n = len(F)
    v = torch.full((n,), -float("inf"), device=dev)
    j = torch.zeros(n, dtype=torch.long, device=dev)
    per = max(1, (32 << 20) // (S * b * b * 4))                       # rotated references, images at a time: ~32 MiB
    for g in range(0, K * A, per):
        bank = R[g:g + per].index_select(1, src).reshape(-1, b * b).T     # each at every shift
        chunk = max(1, (32 << 20) // (bank.shape[1] * 4))
        for i in range(0, n, chunk):
            m, q = (F[i:i + chunk] @ bank).max(1)
            up = m > v[i:i + chunk]
            v[i:i + chunk] = torch.where(up, m, v[i:i + chunk])
            j[i:i + chunk] = torch.where(up, q + g * S, j[i:i + chunk])
    r, s = j // S, j % S
    return r // A, angles[r % A], ty[s].float(), tx[s].float(), v


def class_averages(X: torch.Tensor, n_classes: int, radius_px: float, n_iter: int = 10, seed: int = 0):
    """Reference-free 2D classes of picked images (n, b, b), b odd, white protein: centred on their rotational
    average, then k-means in the aligned space (every image to every class at every in-plane angle and a shift
    within a fifth of the diameter; each class re-centred on its centre of mass). Returns the classes (K, b, b),
    each image's class and its score; classes ordered by size."""
    dev, (n, b, _) = X.device, X.shape
    X = X - X.mean((1, 2), keepdim=True)
    X = X / X.std((1, 2), keepdim=True).clamp_min(1e-6)
    c = (torch.arange(b, device=dev) - b // 2).float()
    rr = torch.sqrt(c[:, None] ** 2 + c[None, :] ** 2)
    mask = torch.sigmoid((1.2 * radius_px - rr) / 1.0)                # the template window (picking: 0.6 diameter)
    smax = max(1.0, 0.4 * radius_px)
    zero = torch.zeros(1, device=dev)
    ref = _radial(X.mean(0))
    for _ in range(3):                                                # centring on the rotational average
        _, _, dy, dx, _ = _align(X, ref[None], zero, mask, smax)
        ref = _radial(_shift(X, -dy, -dx).mean(0))
    _, _, dy, dx, _ = _align(X, ref[None], zero, mask, smax)
    Xc = _shift(X, -dy, -dx)
    K = max(1, min(int(n_classes), n // 10 if n >= 20 else 1))
    step = float(np.clip(math.degrees(1.0 / max(radius_px, 1.0)), 3.0, 12.0))      # a pixel at the edge
    angles = torch.arange(0, 360, step, device=dev)
    g = torch.Generator().manual_seed(seed)
    if K == 1:
        refs = Xc.mean(0, keepdim=True)
    else:                                                             # seeds: K images, as different as possible
        first = int(torch.randint(n, (1,), generator=g))
        pick = [first]
        flat = (_lowpass(Xc, 1.0) * mask).flatten(1)
        flat = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-9)
        sim = flat @ flat[first]
        for _ in range(K - 1):
            j = int(torch.argmin(sim))
            pick.append(j)
            sim = torch.maximum(sim, flat @ flat[j])
        refs = _lowpass(Xc[pick], 1.5)
    cls = torch.zeros(n, dtype=torch.long, device=dev)
    score = torch.zeros(n, device=dev)
    for it in range(n_iter):
        k, a, dy, dx, score = _align(X, refs, angles, mask, smax)
        Y = _rot(_shift(X, -dy, -dx), -a)
        new = torch.zeros_like(refs)
        new.index_add_(0, k, Y)
        cnt = torch.bincount(k, minlength=K)
        for e in torch.nonzero(cnt == 0).flatten().tolist():                 # an empty class: the worst-fitting image
            w = int(torch.argmin(score))
            new[e], cnt[e], score[w] = Y[w], 1, float("inf")
        refs = _centre(_lowpass(new / cnt[:, None, None].clamp_min(1), 0.5), mask)
        changed = int((k != cls).sum()) if it else n
        cls = k
        if it >= 3 and changed <= max(1, n // 200):
            break
    o = torch.argsort(torch.bincount(cls, minlength=K), descending=True)
    rank = torch.empty_like(o)
    rank[o] = torch.arange(K, device=dev)
    return refs[o], rank[cls], score


def _crop(img: torch.Tensor, xy_px: np.ndarray, b: int) -> torch.Tensor:
    """(n, b, b) boxes (b odd) of img centred on the nearest pixels of xy_px (x, y); zero outside the image."""
    h = b // 2
    p = torch.nn.functional.pad(img, (h, h, h, h))
    x = np.clip(np.round(xy_px[:, 0]).astype(int), 0, img.shape[1] - 1)
    y = np.clip(np.round(xy_px[:, 1]).astype(int), 0, img.shape[0] - 1)
    return torch.stack([p[yy:yy + b, xx:xx + b] for xx, yy in zip(x, y)]) if len(x) else img.new_zeros(0, b, b)


def _scores_at(cand: pk.Candidates, xy_a: np.ndarray, radius_a: float) -> np.ndarray:
    """Best score within radius of each position: from the score map when the candidates kept it (a particle a
    stronger neighbour suppressed as a candidate still scores: nearest candidates missed 15 % of accepted suggestions
    on INX-6), else the nearest candidate's (-inf: none)."""
    from scipy.spatial import cKDTree
    out = np.full(len(xy_a), -np.inf, np.float32)
    if not len(xy_a):
        return out
    sm = cand.work.get("score") if cand.work else None
    if sm is not None:
        wa, (h, w) = cand.work["apix"], sm.shape
        r = int(math.ceil(radius_a / wa))
        dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
        disk = dy * dy + dx * dx <= (radius_a / wa) ** 2
        dy, dx = dy[disk], dx[disk]
        p = np.round(pk.xy_to_px(np.asarray(xy_a, np.float64).reshape(-1, 2), wa)).astype(int)
        chunk = max(1, (1 << 18) // max(1, len(dy)))
        for i in range(0, len(p), chunk):
            q = p[i:i + chunk]
            yy, xx = q[:, 1:2] + dy[None], q[:, 0:1] + dx[None]
            ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            v = np.where(ok, sm[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)], -np.inf)
            out[i:i + chunk] = v.max(1)
        return out
    if not len(cand.xy_a):
        return out
    d, j = cKDTree(cand.xy_a).query(np.asarray(xy_a, np.float64).reshape(-1, 2), k=1, distance_upper_bound=radius_a)
    ok = np.isfinite(d)
    out[ok] = cand.score[j[ok]]
    return out


def _annotation_scores(im, wa, s: ManualPickSettings, points: np.ndarray, templates, template_apix, negatives=None,
                       features: bool = False):
    """The template scores of a prepared micrograph around the given positions only (within MATCH x the diameter, where
    _scores_at and boxer.sample look), as Candidates holding the score map (-inf elsewhere); features: the boxer's at
    each position, in work["boxer_features"]."""
    from . import boxer as bx
    radius = MATCH * s.diameter_a
    at = torch.zeros(im.shape, dtype=torch.bool, device=im.device)
    if len(points):
        small = min(float(wa), getattr(wa, "x", wa))
        r = int(math.ceil(radius / small))
        dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
        disk = dy * dy + dx * dx <= (radius / small) ** 2 + 1e-6
        p = np.round(pk.xy_to_px(np.asarray(points, np.float64).reshape(-1, 2), wa)).astype(int)
        y, x = (p[:, 1:2] + dy[disk][None]).ravel(), (p[:, 0:1] + dx[disk][None]).ravel()
        ok = (y >= 0) & (y < im.shape[0]) & (x >= 0) & (x < im.shape[1])
        at[torch.as_tensor(y[ok], device=im.device), torch.as_tensor(x[ok], device=im.device)] = True
    ncc, var, rr, Fi, _ = pk.template_score_maps(im, wa, s.diameter_a, templates, template_apix, at=at)
    work = dict(score=ncc.cpu().numpy(), apix=wa)
    if features:
        maps = bx.feature_maps(im, wa, ncc, var, rr, Fi, s.diameter_a, negatives, template_apix, at=at)
        work["boxer_features"] = bx.sample(maps, ncc, points, wa, radius)
    none = np.zeros(0, np.float32)
    return pk.Candidates(np.zeros((0, 2), np.float32), none, none, none, work)


def choose_threshold(pos: np.ndarray, neg: np.ndarray, checked=None) -> float | None:
    """Score threshold from the scores of the user's picks (pos; -inf: not a candidate at all) and of the suggestions
    the user removed (neg). checked: which picks lie on micrographs where suggestions were removed: there the picks and
    the removed suggestions occur in the proportion the next micrographs will have, and the threshold is the one with
    the best F1 (the harmonic mean of the share of suggestions that are picks and the share of the picks found).
    Without MIN_CHECKED such picks: the lowest threshold of the best TPR - FPR, which ignores the proportion. Without
    removed suggestions: the 10th percentile of the picks' scores (keeps ~90 % of what the user would pick)."""
    p = np.asarray(pos, float)
    pf = p[np.isfinite(p)]
    if not len(pf):
        return None
    n = np.asarray(neg, float)
    n = n[np.isfinite(n)]
    if len(n) >= 3:
        q = p[np.asarray(checked, bool)] if checked is not None else p[:0]
        f1 = np.isfinite(q).sum() >= MIN_CHECKED
        q = q if f1 else p
        qf = q[np.isfinite(q)]
        cand = np.unique(np.concatenate([qf, n]))
        # Count scores >= each threshold without allocating a thresholds x picks matrix.
        tp = len(qf) - np.searchsorted(np.sort(qf), cand) + np.isposinf(q).sum()
        fp = len(n) - np.searchsorted(np.sort(n), cand)
        j = 2 * tp / (tp + fp + len(q)) if f1 else tp / len(q) - fp / len(n)
        t = float(cand[np.flatnonzero(j >= j.max() - 1e-9)[0]])
        lower = cand[cand < t]
        return 0.5 * (t + float(lower.max())) if len(lower) else t - 1e-4
    return float(np.quantile(pf, 0.1)) - 1e-4


def _candidates(img, apix, ctf, optics, s: ManualPickSettings, tm: np.ndarray, ta: float, batch: int = 96,
                keep_maps: bool = False, off=(), boxer=None):
    """Template candidates of one micrograph and which pass the contamination filters and lie inside its real area.
    off: templates switched off - matched without them (template numbers stay the job's), so where one of them
    scored best the templates still on find their own candidates (hiding its candidates afterwards left holes)."""
    on = np.array([i for i in range(len(tm)) if i not in set(int(k) for k in off)], int)
    if not len(on):
        raise ValueError("every template is switched off: switch one on, or Train again")
    def transform(im, wa, score, var, rr, Fi):
        from . import boxer as bx
        return bx.score_map(boxer["model"], bx.feature_maps(im, wa, score, var, rr, Fi, s.diameter_a,
                                                            boxer["negatives"], ta, batch))
    c = pk.template_candidates(img, apix, s.diameter_a, tm[on], ta, ctf, optics, s.dark, s.min_dist_frac, batch=batch,
                               keep_maps=keep_maps, score_transform=transform if boxer is not None else None)
    if c.template is not None:
        c.template = on[np.asarray(c.template, int)]
    x0, x1, y0, y1 = pk.valid_bounds(img)
    x, y = c.xy_a[:, 0] / apix, c.xy_a[:, 1] / apix
    inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    ok = inside & (np.abs(c.local_mean) <= MAX_MEAN)                 # the power range is the user's (auto_keep)
    return c, ok, inside


def zone_maps(img: torch.Tensor, apix: float, s: ManualPickSettings, junk: bool = False) -> dict:
    """Density maps of a micrograph on cells of half a diameter, in robust standard deviations (more density: higher;
    padded edges 0), that find zones to leave out. dark_z: each cell over the mean of ~8 diameters around it -
    contamination (ethane / ice balls), carbon edges; the band-passed power did not find these (a ball's inside is
    flat). mean_z: over ~4 diameters, against the micrograph's median - carbon, thick ice (one-sided: where carbon
    covers most of a micrograph the median is carbon's and nothing is left out). junk: also "junk", the fine cells
    (ZONE_FINE per cell) the junk network calls junk (junk_cells)."""
    D = s.diameter_a
    cell = D / 2
    ny, nx = img.shape
    gy, gx = max(1, int(round(ny * apix / cell))), max(1, int(round(nx * apix / cell)))
    m = gpu.adaptive_avg_pool(img[None, None].float(), (gy, gx))[0, 0] * (-1.0 if s.dark else 1.0)

    def smooth(a, h):
        h = max(1, min(h, (min(gy, gx) - 1) // 2))
        return torch.nn.functional.avg_pool2d(torch.nn.functional.pad(a[None, None], (h, h, h, h), mode="replicate"),
                                              2 * h + 1, 1)[0, 0]

    def robust_z(a):
        med = a.median()
        mad = (a - med).abs().median() * 1.4826
        return ((a - med) / mad.clamp_min(1e-9 * float(a.abs().max()) + 1e-12)).cpu().numpy().astype(np.float32)

    out = dict(cell_a=float(cell), dark_z=robust_z(m - smooth(m, int(round(4 * D / cell)))),
               mean_z=robust_z(smooth(m, int(round(2 * D / cell)))))
    x0, x1, y0, y1 = pk.valid_bounds(img)                             # padded edges: not a zone of their own
    ys, xs = (np.arange(gy) + 0.5) * cell / apix, (np.arange(gx) + 0.5) * cell / apix
    edge = ~(((ys >= y0) & (ys < y1))[:, None] & ((xs >= x0) & (xs < x1))[None, :])
    out["dark_z"][edge], out["mean_z"][edge] = 0.0, 0.0
    cells = m.cpu().numpy().astype(np.float64)
    out["carbon"] = carbon_cells(cells, edge)
    from .regions import ZERO_MEAN
    if out["carbon"].any():                                          # (a mean-subtracted image has no level to compare)
        on, off = float(np.median(cells[out["carbon"]])), float(np.median(cells[~out["carbon"] & ~edge]))
        level = on / off if s.dark else off / on if on else 0.0      # (mass raises m: carbon / hole transmission)
        if float(img.float().mean()) > ZERO_MEAN * float(img.float().std()) and level > CARBON_LEVEL:
            out["carbon"][:] = False
    if junk:
        out["junk"] = junk_cells(img, apix, s.dark, out["cell_a"], out["mean_z"].shape, edge)
    return out


def junk_cells(img: torch.Tensor, apix: float, dark: bool, cell_a: float, shape, edge: np.ndarray) -> np.ndarray:
    """The fine cells (ZONE_FINE per zone_maps cell) whose centre the junk network (junknet.py) calls junk: P(junk)
    above the pickers' junkpicks.JUNK; none when it calls more than regions.JUNK_TRUST of the micrograph junk (as the
    pickers). Not grown: the network's junk is the object itself, as the hand masks it learned from."""
    from .junknet import junk_prob
    from .junkpicks import JUNK
    from .regions import JUNK_TRUST
    jm = junk_prob(img, apix, dark)
    on = (jm.prob > JUNK).cpu().numpy()
    h, w = shape[0] * ZONE_FINE, shape[1] * ZONE_FINE
    if on.mean() > JUNK_TRUST:
        return np.zeros((h, w), bool)
    c = cell_a / ZONE_FINE
    yy, xx = np.meshgrid((np.arange(h) + 0.5) * c, (np.arange(w) + 0.5) * c, indexing="ij")
    iy, ix = jm.index(np.stack([xx.ravel(), yy.ravel()], 1))
    out = on[iy, ix].reshape(h, w)
    out[np.repeat(np.repeat(edge, ZONE_FINE, 0), ZONE_FINE, 1)] = False
    return out


def junk_guard(zm: dict, xy_a: np.ndarray, score: np.ndarray) -> None:
    """The junk cells off on a micrograph whose particles the network takes for junk (junkpicks.particles_as_junk on
    the candidates picked: xy_a, score), as the pickers."""
    j = zm.get("junk")
    if j is None or not j.any() or not len(xy_a):
        return
    from .junkpicks import particles_as_junk
    on = in_zones(xy_a, zm, j)
    if particles_as_junk(on, score, np.ones(len(on), bool)):
        zm["junk"] = np.zeros_like(j)


def carbon_cells(m: np.ndarray, edge: np.ndarray | None = None, grad_z: float = 4.0, step_z: float = 3.0) -> np.ndarray:
    """The carbon beyond a hole edge, on the cells of zone_maps (m: cell means, denser higher). The edge: a long line
    (>= 0.3 x the micrograph's shorter side) of cells whose gradient (Gaussian, 1 cell) exceeds grad_z x the cell
    noise; the regions it cuts the micrograph into, compared within 3 cells of it: those denser than the least dense
    one by step_z x the noise are carbon (with the edge line next to them). A smooth ice gradient across a hole has no
    such step (the denser half of a two-class split of the map was a zone on every micrograph). Our set B, 75
    micrographs looked at: carbon found on each straight or arc edge, nothing on micrographs without one; 2.0 % of
    our picks inside (1.8 % of the junk), 3.2 % with the zone's growth by a diameter (4.9 % of the junk)."""
    from scipy.ndimage import binary_dilation, gaussian_filter, gaussian_gradient_magnitude, label, uniform_filter
    out = np.zeros(m.shape, bool)
    if min(m.shape) < 8:
        return out
    valid = np.ones(m.shape, bool) if edge is None else ~edge
    if valid.sum() < 16:
        return out
    m = np.where(valid, m, np.median(m[valid]))
    hp = (m - uniform_filter(m, 3, mode="nearest"))[valid]
    noise = 1.4826 * np.median(np.abs(hp - np.median(hp))) + 1e-12
    g = gaussian_gradient_magnitude(m, 1.0, mode="nearest") / noise
    g[binary_dilation(~valid, iterations=2)] = 0.0                    # the padding's border is not an edge
    lab, n = label(g > grad_z, np.ones((3, 3), bool))
    line = np.zeros(m.shape, bool)
    for i in range(1, n + 1):
        yy, xx = np.nonzero(lab == i)
        if max(np.ptp(yy), np.ptp(xx)) + 1 >= 0.3 * min(m.shape):    # long: an edge (balls are small rings)
            line |= lab == i
    if not line.any():
        return out
    ms = gaussian_filter(m, 1.0, mode="nearest")
    wall = binary_dilation(line)
    rl, rn = label(~wall & valid)
    near = binary_dilation(wall, iterations=3) & ~wall
    regs = [(float(np.median(ms[(rl == i) & near])), i) for i in range(1, rn + 1)
            if (rl == i).mean() >= 0.02 and ((rl == i) & near).any()]
    if len(regs) < 2:
        return out
    hole = min(regs)[0]
    for v, i in regs:
        if (v - hole) / noise > step_z:
            out |= rl == i
    if out.any():
        out |= wall & binary_dilation(out, iterations=2)
    return out & valid


def zone_floor(zm: dict, xy_a: np.ndarray) -> float:
    """The lowest contamination limit of a micrograph: three times the median dark_z at its particles (the candidates
    picked) - contamination is far denser than particles. Real cryo particles sit near 0 (our set B: median 0),
    high-contrast ones (negative stain, the synthetic test's: median 6) would be zones of their own. (Twice the 90th
    percentile rose with candidates on junk: 10.6 on a micrograph whose ice balls reach 11, left in.)"""
    xy = np.asarray(xy_a, np.float64).reshape(-1, 2)
    if len(xy) < 10:
        return 0.0
    d, c = zm["dark_z"], zm["cell_a"]
    v = d[np.clip((xy[:, 1] / c).astype(int), 0, d.shape[0] - 1), np.clip((xy[:, 0] / c).astype(int), 0, d.shape[1] - 1)]
    return float(max(0.0, 3 * np.median(v)))


def _fine(a: np.ndarray, f: int = ZONE_FINE) -> np.ndarray:
    """A cell map on cells f times smaller, bilinear between the cell centres (edges held) - as web/picker.js."""
    h, w = a.shape

    def axis(n):
        t = np.clip((np.arange(n * f) + 0.5) / f - 0.5, 0, n - 1)
        i0 = np.floor(t).astype(int)
        return i0, np.minimum(i0 + 1, n - 1), (t - i0).astype(np.float32)
    y0, y1, wy = axis(h)
    x0, x1, wx = axis(w)
    a = np.asarray(a, np.float32)
    top = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    bot = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    return top * (1 - wy)[:, None] + bot * wy[:, None]


def zone_disk(f: int = ZONE_FINE, grow: float = ZONE_GROW) -> np.ndarray:
    """The growth of a zone on the fine cells (cell = half a diameter / f): a disk of grow diameters."""
    r = int(round(grow * 2 * f))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return yy ** 2 + xx ** 2 <= r * r


def zone_mask(zm: dict, zone_dark, zone_mean, floor: float = 0.0, carbon: bool = True, junk: bool = True) -> np.ndarray:
    """Fine cells (ZONE_FINE per zone_maps cell) left out: the bilinear dark_z above zone_dark (at least floor:
    zone_floor) or mean_z above zone_mean (None: that test off), the carbon cells (carbon_cells; carbon False: off),
    grown by ZONE_GROW diameters - round zones that follow a ball or a carbon edge, and keep particles off its rim; then
    the junk network's cells as they are (zm["junk"], junk_cells; junk False: off)."""
    bad = np.zeros(tuple(n * ZONE_FINE for n in zm["mean_z"].shape), bool)
    if carbon and zm.get("carbon") is not None:
        bad |= np.repeat(np.repeat(np.asarray(zm["carbon"], bool), ZONE_FINE, 0), ZONE_FINE, 1)
    if zone_dark is not None:
        bad |= _fine(zm["dark_z"]) > max(zone_dark, floor)
    if zone_mean is not None:
        bad |= _fine(zm["mean_z"]) > zone_mean
    if bad.any():
        from scipy.ndimage import binary_dilation
        bad = binary_dilation(bad, zone_disk())
    if junk and zm.get("junk") is not None and zm["junk"].shape == bad.shape:
        bad |= np.asarray(zm["junk"], bool)
    return bad


def in_zones(xy_a: np.ndarray, zm: dict | None, bad: np.ndarray | None, painted=()) -> np.ndarray:
    """Which points lie in an excluded zone: the cells found by themselves (zone_mask), then the painted strokes in
    order (+1 excludes, -1 frees - also a cell found by itself)."""
    xy = np.asarray(xy_a, np.float64).reshape(-1, 2)
    out = np.zeros(len(xy), bool)
    if zm is not None and bad is not None and len(xy):
        c = zm["cell_a"] * zm["dark_z"].shape[0] / bad.shape[0]          # the fine cells of zone_mask
        i = np.clip((xy[:, 1] / c).astype(int), 0, bad.shape[0] - 1)
        j = np.clip((xy[:, 0] / c).astype(int), 0, bad.shape[1] - 1)
        out = bad[i, j].copy()
    for x, y, r, sg in painted or ():
        hit = (xy[:, 0] - x) ** 2 + (xy[:, 1] - y) ** 2 < r * r
        out[hit] = sg > 0
    return out


def templates_of(job: Job):
    """The job's trained templates (n, b, b) and their pixel size, or (None, None)."""
    import mrcfile
    p = job.find("templates.mrcs")
    if p is None:
        return None, None
    with mrcfile.open(p, permissive=True) as f:
        return np.array(f.data, np.float32).reshape(-1, *f.data.shape[-2:]), float(f.voxel_size.x)


def boxer_of(job: Job, tm, ta, st):
    from . import boxer as bx
    model = bx.load(job.find("boxer.npz"), tm, ta, int(st.get("version", 0)))
    if model is None and ((st.get("train") or {}).get("boxer") or {}).get("active"):
        raise ValueError("the trained boxer model is missing or out of date: Train again")
    return model


def train(project: Project, job, log=print) -> dict:
    """Templates from the picks of the reviewed micrographs (2D classes), and a threshold from how templates score the
    user's picks and the suggestions the user removed. The picks are scored by templates made from the other half of
    the picks (in-sample they score ~0.03 higher than new particles: the templates' noise matches their own: the
    threshold came out too strict, 70 % recall on the synthetic test against 98 % half-set). Rejected appearances
    and image statistics train a non-neural correction, enabled only after grouped validation improves."""
    from .pipeline import optics_of
    from . import boxer as bx
    job = project.job(job)
    _editable(job)
    s = sized(job)
    mc = project.job(job.params["micrographs"])
    optics = optics_of(project, mc)
    t0 = time.time()
    with lock(job):
        st = load_state(job)
    mi = micrographs(project, job).set_index("movie_id", drop=False)
    # every pick trains: clicked or accepted, on reviewed micrographs and on ones with suggestions still to check
    # picks of switched-off templates ("junk") leave training and are scored as negatives
    junk = st.get("junk") or {}
    rev, jxy = {}, {}
    for k, v in sorted(st["mics"].items(), key=lambda kv: int(kv[0])):
        if not v.get("picks") or int(k) not in mi.index:
            continue
        pa = np.asarray(v["picks"], np.float64)
        bad = _is_junk(pa[:, :2], junk.get(k))
        if bad.any():
            jxy[int(k)] = pa[bad, :2]
        if (~bad).any():
            rev[int(k)] = dict(v, picks=[p for p, b in zip(v["picks"], bad) if not b])
    n_junk = sum(len(v) for v in jxy.values())
    n_picks = sum(len(v["picks"]) for v in rev.values())
    n_accepted = sum(sum(1 for p in v["picks"] if len(p) > 2 and p[2]) for v in rev.values())
    if n_picks < 5:
        raise ValueError(f"{n_picks} picks so far: pick at least 5 particles (better 20-50) on a micrograph first")
    rejected = {}
    for k, v in st["mics"].items():
        m = int(k)
        if m not in mi.index:
            continue
        r = np.concatenate([np.asarray(v.get("rejected") or [], np.float64).reshape(-1, 2),
                            jxy.get(m, np.zeros((0, 2)))])
        if len(r) and m in rev:
            from scipy.spatial import cKDTree
            d, _ = cKDTree(np.asarray(rev[m]["picks"])[:, :2]).query(r)
            r = r[d > MATCH * s.diameter_a]          # explicit acceptance wins over an older rejection
        if len(r):
            rejected[m] = np.unique(np.round(r, 1), axis=0)
    wa_target = _work_apix(s)
    rng = np.random.default_rng(0)
    xy = {m: np.asarray(v["picks"], np.float64)[:, :2] for m, v in rev.items()}
    half, off = {}, 0                                                 # alternating halves over all picks
    for m, p in xy.items():
        half[m] = (off + np.arange(len(p))) % 2
        off += len(p)
    use = {m: (rng.random(len(p)) < MAX_TRAIN / n_picks) if n_picks > MAX_TRAIN else np.ones(len(p), bool)
           for m, p in xy.items()}                                    # beyond MAX_TRAIN: the same share of each
    split = int(sum(u.sum() for u in use.values())) >= 20
    negative_half, offset = {}, 0
    for m, r in rejected.items():
        negative_half[m] = (np.arange(len(r)) + offset) % 2
        offset += len(r)
    fit_correction = split and n_picks >= bx.MIN_POS and offset >= bx.MIN_NEG

    members = {}

    def run(dev):
        members.clear()
        kept, held = {}, 0

        def prepared(m):
            """Micrograph m binned for picking, its pixel size and CTF; kept for the training's later steps."""
            nonlocal held
            if m in kept:
                return kept[m]
            img, apix, ctf = load_mic(project, mc, mi.loc[m], dev)
            im, wa_ = pk.prepare(img, apix, s.diameter_a, ctf, optics, s.dark, work_apix=wa_target)
            size = im.numel() * im.element_size()
            if held + size <= _PREP_BYTES:
                kept[m] = (im, wa_, ctf)
                held += size
            return im, wa_, ctf
        patches, halves, wa = [], [], None
        for m, p in xy.items():
            im, wa, _ = prepared(m)
            b = 2 * int(math.ceil(0.8 * s.diameter_a / wa)) + 1      # 1.6 diameters, odd (centre pixel b // 2)
            patches.append(_crop(im, pk.xy_to_px(p[use[m]], wa), b))
            halves.append(half[m][use[m]])
        X, H = torch.cat(patches), np.concatenate(halves)
        rad = 0.5 * s.diameter_a / wa
        refs, cls, _ = class_averages(X, s.templates, rad)
        cl, off_ = cls.cpu().numpy(), 0
        for m, p in xy.items():                                       # each training pick's template
            q = p[use[m]]
            members[str(m)] = [[round(float(a), 1), round(float(b_), 1), int(c_)]
                               for (a, b_), c_ in zip(q, cl[off_:off_ + len(q)])]
            off_ += len(q)
        tm = refs[:, :-1, :-1].cpu().numpy()                          # even box, centre pixel kept at b // 2
        counts = torch.bincount(cls, minlength=len(refs)).cpu().numpy()
        th_tm = [class_averages(X[torch.as_tensor(H == h, device=X.device)], s.templates, rad)[0][:, :-1, :-1]
                 .cpu().numpy() for h in (0, 1)] if split else [tm, tm]
        # Rejected appearances get their own rotation-aligned bank. Split it as well, so a correction is never
        # scored against a rejected template containing its own image noise.
        ng = np.empty((0, *tm.shape[-2:]), np.float32)
        th_ng = [ng, ng]
        if fit_correction and offset >= 2 * bx.MIN_NEG:
            npatches, nhalves = [], []
            negative_rng = np.random.default_rng(0)
            remaining = bx.MAX_NEG
            total = offset
            for m, r in rejected.items():
                take = min(len(r), max(0, int(round(remaining * len(r) / total))))
                remaining -= take
                total -= len(r)
                if not take:
                    continue
                chosen = np.sort(negative_rng.choice(len(r), take, replace=False))
                im, nwa, _ = prepared(m)
                npatches.append(_crop(im, pk.xy_to_px(r[chosen], nwa), X.shape[-1]))
                nhalves.append(negative_half[m][chosen])
            if npatches:
                N, NH = torch.cat(npatches), np.concatenate(nhalves)
                if all((NH == h).sum() >= 3 for h in (0, 1)):
                    ng = class_averages(N, min(4, s.templates), rad, n_iter=6)[0][:, :-1, :-1].cpu().numpy()
                    th_ng = [class_averages(N[torch.as_tensor(NH == h, device=N.device)], min(4, s.templates), rad,
                                            n_iter=6)[0][:, :-1, :-1].cpu().numpy() for h in (0, 1)]
                del N
            del npatches
        # the threshold: the picks scored by the other half's templates, the removed suggestions by both (mean)
        pos, neg, pdf, ndf, pck = [], [], [], [], []
        pos_features, neg_features, pos_groups, neg_groups = [], [], [], []
        for k, v in st["mics"].items():
            m = int(k)
            if m not in mi.index or not (m in rev or v.get("rejected") or m in jxy):
                continue
            im, mwa, ctf = prepared(m)
            p = xy.get(m, np.empty((0, 2)))
            r = rejected.get(m, np.empty((0, 2)))
            points = np.concatenate([p, r])
            cs = [_annotation_scores(im, mwa, s, points, t, wa, th_ng[h], fit_correction)
                  for h, t in enumerate(th_tm if split else th_tm[:1])]
            cs = cs if split else cs * 2                                 # [scored by half 0, by half 1]
            if m in rev:
                sc = [_scores_at(c, xy[m], MATCH * s.diameter_a) for c in cs]
                pos.append(np.where(half[m] == 0, sc[1], sc[0]))
                pdf.append(np.full(len(pos[-1]), _defocus(ctf)))
                pck.append(np.full(len(pos[-1]), len(r) > 0))
            if len(r):
                neg.append(np.mean([_scores_at(c, r, MATCH * s.diameter_a) for c in cs[:2]], 0))
                ndf.append(np.full(len(neg[-1]), _defocus(ctf)))
            if fit_correction:
                fs = [c.work["boxer_features"] for c in cs]
                # Spatial blocks stay together during classifier validation. Template and rejected banks use
                # the other annotation half to limit self-matching noise.
                group = lambda q: [f"{m}:{int(x // (8 * s.diameter_a))}:{int(y // (8 * s.diameter_a))}" for x, y in q]
                if len(p):
                    pos_features.append(np.where(half[m][:, None] == 0, fs[1][:len(p)], fs[0][:len(p)]))
                    pos_groups.extend(group(p))
                if len(r):
                    neg_features.append(np.where(negative_half[m][:, None] == 0, fs[1][len(p):], fs[0][len(p):]))
                    neg_groups.extend(group(r))
        cat = lambda a: np.concatenate(a) if a else np.zeros(0)     # noqa: E731
        model, cv_scores, diagnostic = bx.fit(cat(pos_features), cat(neg_features), pos_groups, neg_groups)
        diagnostic["template_threshold"] = choose_threshold(cat(pos), cat(neg), cat(pck))
        if model is not None:
            n_positive = len(cat(pos))
            pos, neg = [cv_scores[:n_positive]], [cv_scores[n_positive:]]
        return tm, wa, counts, cat(pos), cat(neg), cat(pdf), cat(ndf), cat(pck), model, ng, diagnostic
    tm, wa, counts, pos, neg, pdf, ndf, pck, model, ng, diagnostic = _gpu_or_cpu(run)
    pf = np.isfinite(pos)                                             # calibration: the picks' median per micrograph
    by = {d: pos[pf & (pdf == d)] for d in np.unique(pdf[pf & np.isfinite(pdf)])}
    by = {d: v for d, v in by.items() if len(v) >= CAL_PICKS}
    cal = fit_calibration(list(by), [np.median(v) for v in by.values()])
    on = bool(st.get("calibrate", True))
    ps = np.array([score_scale(dict(calib=cal, calibrate=True), d) for d in pdf])
    ns = np.array([score_scale(dict(calib=cal, calibrate=True), d) for d in ndf])
    th = choose_threshold(pos * ps if on else pos, neg * ns if on else neg, pck)
    project.write_mrc(job.out("templates.mrcs"), tm.astype(np.float32), wa, "float32")
    with open(job.out("members.json"), "w", encoding="utf-8") as fh:
        json.dump(members, fh)
    with lock(job):
        st = load_state(job)
        st["version"] = int(st.get("version", 0)) + 1
        st["off"] = []                                                # new templates, new numbering
        st["junk_base"] = st.get("junk") or {}                        # junk stays junk until put back
        st["calib"] = cal
        if th is not None:
            st["threshold"] = th
        info = dict(version=st["version"], n=len(tm), counts=counts.tolist(), apix=round(wa, 4), box=int(tm.shape[-1]),
                    picks=int(sum(u.sum() for u in use.values())), accepted=n_accepted, junk=n_junk,
                    micrographs=len(xy),
                    half_sets=split,
                    rejected=int(np.isfinite(neg).sum()), missing=int((~np.isfinite(pos)).sum()),
                    pos_raw=np.round(pos[pf].astype(float), 4).tolist(),
                    neg_raw=np.round(neg[np.isfinite(neg)].astype(float), 4).tolist(),
                    pos_scale=np.round(ps[pf], 4).tolist(), neg_scale=np.round(ns[np.isfinite(neg)], 4).tolist(),
                    calib=cal, threshold=th, boxer=diagnostic,
                    seconds=round(time.time() - t0, 2), t=time.time())
        bx.save(job.out("boxer.npz"), model, ng, wa, tm, st["version"])
        _train_scores(info, on)
        st["train"] = info
        save_state(job, st)
    log(f"[{job.name}] {len(tm)} templates from {info['picks']} picks ({n_accepted} accepted, {n_junk} junk left out) "
        f"on {len(xy)} micrographs "
        f"({counts.tolist()}), threshold {th if th is None else round(th, 3)}, "
        + (f"scores calibrated to defocus ({cal['n']} micrographs, r {cal['r']}), " if cal else "")
        + f"{info['seconds']} s")
    return info


def suggest(project: Project, job, stems=None, after: str = "", n: int | None = None, log=print) -> list[str]:
    """Pick micrographs with the templates: the given stems, else the next n (settings.suggest) not reviewed and
    without suggestions of the current templates, after `after` in catalog order. Candidates (all, with scores) go
    to data/NNN/Suggest/<stem>.npz; the micrographs become "suggested" (reviewed ones stay reviewed)."""
    from .pipeline import optics_of
    job = project.job(job)
    _editable(job)
    s = sized(job)
    tm, ta = templates_of(job)
    if tm is None:
        raise ValueError("no templates yet (or the particle size changed): Train first")
    mc = project.job(job.params["micrographs"])
    optics = optics_of(project, mc)
    mi = micrographs(project, job)
    with lock(job):
        st = load_state(job)
    ver = int(st.get("version", 0))
    boxer = boxer_of(job, tm, ta, st)
    th0 = st.get("threshold") if st.get("threshold") is not None else 0.0
    prange = (st.get("power_lo"), st.get("power_hi", MAX_STD))
    if stems:
        rows = mi[mi["stem"].isin(list(stems))]
    else:
        order = list(mi["stem"])
        start = order.index(after) + 1 if after in order else 0
        pick = []
        for stem in order[start:] + order[:start]:
            r = mi[mi["stem"] == stem].iloc[0]
            m = st["mics"].get(str(int(r.movie_id)), {})
            if m.get("state") == "reviewed" or suggestion_version(project, job, r) == ver:
                continue
            pick.append(stem)
            if len(pick) >= (n or s.suggest):
                break
        rows = mi[mi["stem"].isin(pick)]
    done = []

    def run(dev):
        done.clear()
        for r in rows.itertuples():
            img, apix, ctf = load_mic(project, mc, r, dev)
            c, ok, _ = _candidates(img, apix, ctf, optics, s, tm, ta, batch=32, off=st.get("off") or [], boxer=boxer)
            zm = zone_maps(img, apix, s, junk=True)
            f = score_scale(st, _defocus(ctf))                       # raw scores saved, x f when shown / picked
            kept = auto_keep(c, ok, th0 / f, st.get("off") or [], prange)
            floor = zone_floor(zm, c.xy_a[kept])
            junk_guard(zm, c.xy_a[kept], c.score[kept])
            del img
            path = job.per_movie("Suggest", project.movie(r.movie_id), ".npz")
            tmp = path + ".tmp"
            with open(tmp, "wb") as fh:
                np.savez(fh, xy_a=c.xy_a.astype(np.float32), score=c.score.astype(np.float32), ok=ok,
                         template=c.template.astype(np.int16), version=np.int32(ver),
                         power=c.local_std.astype(np.float32), zone_dark=zm["dark_z"].astype(np.float16),
                         zone_mean=zm["mean_z"].astype(np.float16), zone_cell=np.float32(zm["cell_a"]),
                         zone_floor=np.float32(floor), zone_carbon=zm["carbon"], zone_junk=zm["junk"], off=np.asarray(sorted(st.get("off") or []), np.int16),
                         defocus=np.float32(_defocus(ctf)))
            pathmap.replace(tmp, path)
            done.append(r)
    t0 = time.time()
    _gpu_or_cpu(run)
    with lock(job):
        st = load_state(job)
        for r in done:
            m = st["mics"].setdefault(str(int(r.movie_id)), dict(picks=[], rejected=[], state=""))
            if m.get("state") != "reviewed":
                m["state"] = "suggested"
        save_state(job, st)
    log(f"[{job.name}] suggestions on {len(done)} micrographs in {time.time() - t0:.1f} s")
    return [r.stem for r in done]


def _suggest_path(project: Project, job: Job, row) -> str:
    return os.path.join(job.data_path, "Suggest", row.subdir or "", row.stem + ".npz")


def suggestion_version(project: Project, job: Job, row) -> int:
    """Template version of a micrograph's suggestions (0: none)."""
    p = _suggest_path(project, job, row)
    if not os.path.exists(p):
        return 0
    try:
        with np.load(p) as z:
            return int(z["version"])
    except (OSError, ValueError, KeyError):
        return 0


def _update_zones(project: Project, job: Job, row, p: str):
    """Suggestions made before the zones were (carbon past a hole edge, the floor's rule, the junk network's cells): the
    micrograph's zone maps made now (CPU) and written into its file, so every micrograph shows the zones of this
    version."""
    with np.load(p) as z:
        arrays = {k: z[k] for k in z.files}
    s = sized(job)
    img, apix, _ = load_mic(project, project.job(job.params["micrographs"]), row, "cpu")
    zm = zone_maps(img, apix, s, junk=True)
    st = load_state(job)
    th = st.get("threshold") if st.get("threshold") is not None else 0.0
    f = score_scale(st, float(arrays["defocus"])) if "defocus" in arrays else 1.0
    kept = arrays["ok"].astype(bool) & (arrays["score"] * f >= th)
    if "template" in arrays:
        kept &= ~np.isin(arrays["template"], list(st.get("off") or []))
    junk_guard(zm, arrays["xy_a"][kept], arrays["score"][kept])
    arrays.update(zone_dark=zm["dark_z"].astype(np.float16), zone_mean=zm["mean_z"].astype(np.float16),
                  zone_cell=np.float32(zm["cell_a"]), zone_carbon=zm["carbon"], zone_junk=zm["junk"],
                  zone_floor=np.float32(zone_floor(zm, arrays["xy_a"][kept])))
    tmp = p + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    pathmap.replace(tmp, p)


def suggestions(project: Project, job: Job, row) -> dict | None:
    p = _suggest_path(project, job, row)
    if not os.path.exists(p):
        return None
    with np.load(p) as z:
        old = "zone_carbon" not in z.files or "zone_junk" not in z.files
    if old:
        try:
            _update_zones(project, job, row, p)
        except (OSError, ValueError, KeyError):      # the micrograph cannot be read: its suggestions as they are
            pass
    with np.load(p) as z:
        f = score_scale(load_state(job), float(z["defocus"])) if "defocus" in z.files else 1.0
        out = dict(xy=np.round(z["xy_a"], 1).tolist(), score=np.round(z["score"] * f, 4).tolist(), scale=round(f, 4),
                   ok=z["ok"].astype(int).tolist(), version=int(z["version"]),
                   template=z["template"].astype(int).tolist() if "template" in z else None,
                   power=np.round(z["power"], 3).tolist() if "power" in z else None, zones=None,
                   off=z["off"].astype(int).tolist() if "off" in z else None)     # the templates off when matched
        if "zone_dark" in z:                      # files of older versions: no zones, the power cut was in "ok"
            out["zones"] = dict(cell_a=float(z["zone_cell"]), shape=list(z["zone_dark"].shape),
                                floor=round(float(z["zone_floor"]), 2),
                                dark_z=np.round(z["zone_dark"].astype(np.float32), 2).ravel().tolist(),
                                mean_z=np.round(z["zone_mean"].astype(np.float32), 2).ravel().tolist(),
                                carbon=z["zone_carbon"].astype(int).ravel().tolist() if "zone_carbon" in z else None,
                                junk=np.flatnonzero(z["zone_junk"]).tolist() if "zone_junk" in z else None)
        return out


def auto_keep(c, ok, lo: float, off, power=(None, None), zone=None) -> np.ndarray:
    """Template candidates picked: past the filters, score >= lo, power (local_std) within the range, not of a
    template switched off, not in an excluded zone (zone: bool per candidate)."""
    keep = ok & (c.score >= lo)
    if power[0] is not None:
        keep &= c.local_std >= power[0]
    if power[1] is not None:
        keep &= c.local_std <= power[1]
    if off:
        keep &= ~np.isin(c.template, np.asarray(off, int))
    if zone is not None:
        keep &= ~zone
    return keep


# ---------------------------------------------------------------------------------------- the job: Pick all
@themed
def templates_figure(path: str, tm: np.ndarray, counts, apix: float, title: str = ""):
    """The trained templates (white protein) with how many picks each was averaged from."""
    import matplotlib.pyplot as plt
    from .plotstyle import GRAY, T
    n = len(tm)
    fig, axs = plt.subplots(1, n, figsize=(1.6 * n + 0.4, 2.2), squeeze=False)
    for a, t, c in zip(axs[0], tm, counts):
        lo, hi = np.percentile(t, [1, 99.5])
        a.imshow(t, cmap=GRAY, vmin=lo, vmax=hi)
        a.set_xticks([]), a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color(T.line)
        a.set_title(f"{c} picks", fontsize=9, color=T.ink2, fontweight="normal")
    fig.suptitle(title or f"Templates ({apix:.2f} Å/px)", fontsize=10.5, color=T.ink, x=0.02, ha="left")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _user_picks(m: dict) -> tuple[np.ndarray, np.ndarray]:
    """A micrograph's picks of the user: xy (n, 2) in A and their source (SOURCES: 1 clicked, 2 accepted)."""
    pk_ = m.get("picks") or []
    xy = np.asarray([p[:2] for p in pk_], np.float64).reshape(-1, 2)
    src = np.asarray([2 if len(p) > 2 and int(p[2]) != 0 else 1 for p in pk_], np.float32)
    return xy, src


def own_radius(s: ManualPickSettings) -> float:
    """The distance (A) from a pick of the user's within which no learned candidate stays: the picker's minimum
    distance, and never less than the distance at which Extract and the 3D jobs call two picks of this job one
    particle (jobs.pick_duplicate_distance) - a candidate left between the two would be a duplicate of the user's
    pick there, and one of the two would go."""
    from .jobs import pick_duplicate_distance
    return max(s.min_dist_frac * s.diameter_a, pick_duplicate_distance("ManualPick", dict(diameter_a=s.diameter_a)))





def merge_picks(cols: dict, keep: np.ndarray, m: dict, s: ManualPickSettings, th: float) -> tuple[dict, np.ndarray]:
    """The learned candidates of one micrograph (cols, keep) with the user's picks there (m: the state's picks and
    rejected). A candidate within MATCH x diameter of a removed suggestion, or within own_radius of a pick of the
    user's (the user's pick is that particle: never twice, here or after Extract's duplicate rule), leaves the
    table - so no later threshold brings it back. The user's picks are added at their own positions, kept, with the
    score of the candidate they match (th without one)."""
    cand = np.asarray(cols["xy_a"], np.float64).reshape(-1, 2)
    stay = np.ones(len(cand), bool)
    xy, src = _user_picks(m)
    # distances between positions AS STORED (float32, project.stored_picks) and with the radius included, as Extract
    # measures them: a candidate a hair outside the radius in float64 can be on it in the table
    f32 = lambda a: np.asarray(a, np.float32).astype(np.float64).reshape(-1, 2)      # noqa: E731
    n1 = len(xy)
    score, lstd, lmean, tmpl = np.full(n1, th, np.float64), np.ones(n1), np.zeros(n1), np.full(n1, -1.0)
    if len(cand):
        from scipy.spatial import cKDTree
        tree = cKDTree(cand)
        near_mine = cKDTree(f32(cand)).query_ball_point(f32(xy), own_radius(s) * (1 + 1e-12)) if len(xy) else []
        for q in m.get("rejected") or []:
            stay[tree.query_ball_point(q[:2], MATCH * s.diameter_a)] = False
        if n1:
            for near in near_mine:
                stay[near] = False
            d, j = tree.query(xy, k=1, distance_upper_bound=MATCH * s.diameter_a)
            hit = np.isfinite(d)
            jj = np.where(hit, j, 0)
            score = np.where(hit, np.asarray(cols["score"])[jj], th)
            lstd = np.where(hit, np.asarray(cols["local_std"])[jj], 1.0)
            lmean = np.where(hit, np.asarray(cols["local_mean"])[jj], 0.0)
            tmpl = np.where(hit, np.asarray(cols["template"])[jj], -1)
    add = dict(xy_a=xy, score=score, local_std=lstd, local_mean=lmean, inside=np.ones(n1), template=tmpl,
               manual=np.ones(n1), source=src)
    out = {k: np.concatenate([np.asarray(cols[k], np.float64).reshape((-1, 2) if k == "xy_a" else (-1,))[stay], add[k]])
           for k in add}
    return out, np.concatenate([np.asarray(keep, bool)[stay], np.ones(n1, bool)])


ADD_LOW, ADD_SURE, ADD_MIN, ADD_CAP = 0.10, 0.25, 5, 2.0     # see own_limits / cap_additions


def own_scores(cols: dict, m: dict, s: ManualPickSettings) -> tuple[np.ndarray, np.ndarray]:
    """The trained model's scores of the user's own picks on one micrograph: for each pick the score of the candidate
    within MATCH x diameter of it (NaN: the model has no candidate there), and whether the pick was clicked (not an
    accepted suggestion - those passed the model's threshold already and say less about it)."""
    xy, src = _user_picks(m)
    out = np.full(len(xy), np.nan)
    cand = np.asarray(cols["xy_a"], np.float64).reshape(-1, 2)
    if len(xy) and len(cand):
        from scipy.spatial import cKDTree
        d, j = cKDTree(cand).query(xy, k=1, distance_upper_bound=MATCH * s.diameter_a)
        hit = np.isfinite(d)
        out[hit] = np.asarray(cols["score"], np.float64)[j[hit]]
    return out, src == 1


def own_limits(scores: np.ndarray, clicked: np.ndarray, fallback, th: float) -> tuple[float, float, str]:
    """What the learned picker may add on a micrograph the user picked, from the user's picks there - the best
    calibration of the model on that micrograph. (lowest score added, score from which a candidate is added whatever
    their number, what the limits came from). lowest: the ADD_LOW quantile (10th percentile) of the scores the model
    gives the user's picks, never under the job's threshold th. sure: their ADD_SURE quantile (lower quartile).
    The scores are the clicked picks' when the model scores at least ADD_MIN of them, else all the user's picks',
    else the training's (fallback: the scores of every pick of the job), else none: th alone, sure never reached."""
    scores = np.asarray(scores, np.float64)
    for v, what in ((scores[np.isfinite(scores) & clicked], "clicked"), (scores[np.isfinite(scores)], "picks"),
                    (np.asarray(fallback if fallback is not None else [], np.float64), "training")):
        v = v[np.isfinite(v)]
        if len(v) >= ADD_MIN:
            return max(float(th), float(np.quantile(v, ADD_LOW))), float(np.quantile(v, ADD_SURE)), what
    return float(th), float("inf"), "none"


def cap_additions(score: np.ndarray, add: np.ndarray, n_user: int, sure: float) -> np.ndarray:
    """The learned picks added on a micrograph the user picked (add: bool per row), capped to stay plausible beside
    the user's own count: at most ADD_CAP x the user's picks there - more only as far as the scores support it, that
    is every candidate scoring at least `sure` (own_limits: the lower quartile of the user's own picks' scores). The
    best-scoring ones are kept. Returns the rows still added."""
    idx = np.flatnonzero(add)
    score = np.asarray(score, np.float64)
    n = max(int(ADD_CAP * n_user), int((score[idx] >= sure).sum()))
    out = np.zeros(len(add), bool)
    out[idx[np.argsort(-score[idx], kind="stable")[:n]]] = True
    return out


@logged
def run_manualpick(project: Project, job, log=print) -> dict:
    """The job's output, made anew at every run, as a Pick job's (picks table, catalog rows).
    picks_from manual: exactly the user's picks, nothing trained or matched, no micrograph read.
    picks_from both: every micrograph is picked with the trained templates at the chosen threshold; where the user
    picked, the user's picks stay as they are and the learned picks are added (merge_picks) - or, repick_mine off,
    every micrograph with a pick of the user's (and every reviewed one) keeps exactly the user's picks. On a
    micrograph with picks of the user's, reviewed or not, the additions are held to the user's own picks there
    (own_limits: no candidate scoring under the 10th percentile of the scores the model gives those picks;
    cap_additions: at most 2 x the user's count, beyond it only candidates scoring at least their lower quartile -
    the count limit on a reviewed micrograph or one with ADD_MIN picks of the user's: fewer picks on a micrograph
    not reviewed, one added beside unchecked suggestions, do not count what it holds); data/jNNN_added.json records
    the limits per micrograph."""
    from concurrent.futures import ThreadPoolExecutor
    from .pipeline import optics_of
    job = project.job(job)
    s = sized(job)
    if s.picks_from not in PICKS_FROM:
        raise ValueError(f"picks_from {s.picks_from!r}: one of {', '.join(PICKS_FROM)}")
    only = s.picks_from == "manual"
    mc = project.job(job.params["micrographs"])
    st = load_state(job)
    tm, ta = (None, None) if only else templates_of(job)
    mine = {int(k): v for k, v in st["mics"].items() if v.get("picks") or v.get("rejected")
            or v.get("state") == "reviewed"}
    rev = {k for k, v in mine.items() if v.get("state") == "reviewed"}
    exact = {k for k, v in mine.items() if k in rev or v.get("picks")}       # repick_mine off: nothing is added there
    if only and not any(v.get("picks") for v in mine.values()):
        raise ValueError("no picks yet: pick particles on some micrographs first")
    if not only and tm is None:
        raise ValueError("no templates yet: Train first, or finish with your picks only")
    optics = None if only else optics_of(project, mc)
    boxer = None if only else boxer_of(job, tm, ta, st)
    th = st.get("threshold")
    off = st.get("off") or []
    prange = (st.get("power_lo"), st.get("power_hi", MAX_STD))
    zdark, zmean = st.get("zone_dark", ZONE_DARK), st.get("zone_mean", ZONE_MEAN)
    if not only and th is None:
        th = pk.auto_threshold(np.asarray((st.get("train") or {}).get("pos") or [0.0]))
    shutil.rmtree(os.path.join(job.path, "picks"), ignore_errors=True)       # a new output each run
    if job.find("added.json"):                                               # (the last run's limits)
        pathmap.remove(job.find("added.json"))
    project.forget(job)
    mi = micrographs(project, job)
    if only:
        log(f"{len(mi)} micrographs: your picks only, nothing trained or matched")
    else:
        log(f"{len(mi)} micrographs with {len(tm) - len(off)} of {len(tm)} templates, score >= {th:.3f}, power "
            f"{prange[0]} - {prange[1]}, zones at contamination > {zdark} / dense > {zmean} / carbon "
            f"{'on' if st.get('zone_carbon', True) else 'off'} / junk {'on' if st.get('zone_junk', True) else 'off'}"
            + (f", scores calibrated to defocus ({st['calib']['n']} micrographs)"
               if st.get("calib") and st.get("calibrate", True) else "")
            + (f"; on the {len(mine)} micrographs with picks of yours they stay and the learned picks are added"
               if s.repick_mine else f"; the {len(exact)} micrographs you picked or reviewed keep exactly your picks"))
    t0, n_manual, n_auto, n_added, n_with = time.time(), 0, 0, 0, 0
    calibrated = ADD_LOW is not None                              # (None: the plain threshold there too - evaluations)
    pos_all = None if only else (st.get("train") or {}).get("pos")       # every pick's score at the last training
    own_all, limits = [], {}
    rows = list(mi.itertuples())
    need = [] if only else rows                                   # your picks only: no micrograph is read
    dev = None if only else _device()

    def read(r):
        return load_mic(project, mc, r, "cpu")
    with ThreadPoolExecutor(1) as ex:
        fut = ex.submit(read, need[0]) if need else None
        k = 0
        for i, r in enumerate(rows):
            mid = int(r.movie_id)
            m = mine.get(mid)
            if only:                                                  # the user's picks, as they are
                xy, src = _user_picks(m or {})
                n1 = len(xy)
                cols = dict(xy_a=xy, score=np.ones(n1), local_std=np.ones(n1), local_mean=np.zeros(n1),
                            inside=np.ones(n1), template=np.full(n1, -1.0), manual=np.ones(n1), source=src)
                project.add_picks(job, mid, cols, np.ones(n1, bool), np.nan)
                n_manual += n1
                n_with += bool(n1)
            else:
                img, apix, ctf = fut.result()
                k += 1
                fut = ex.submit(read, need[k]) if k < len(need) else None
                gi = img.to(dev)
                c, ok, inside = _candidates(gi, apix, ctf, optics, s, tm, ta, off=off, boxer=boxer)
                zm = zone_maps(gi, apix, s, junk=st.get("zone_junk", True))
                c.score = c.score * score_scale(st, _defocus(ctf))    # calibrated (1: off / none)
                del img, gi
                painted = (m or {}).get("zones") or (st["mics"].get(str(mid)) or {}).get("zones")
                kept = auto_keep(c, ok, th, off, prange)
                floor = zone_floor(zm, c.xy_a[kept])
                junk_guard(zm, c.xy_a[kept], c.score[kept])
                zone = in_zones(c.xy_a, zm, zone_mask(zm, zdark, zmean, floor, st.get("zone_carbon", True),
                                                      st.get("zone_junk", True)), painted)
                keep = auto_keep(c, ok, th, off, prange, zone)
                n0 = len(c.score)
                cols = dict(xy_a=c.xy_a, score=c.score, local_std=c.local_std, local_mean=c.local_mean,
                            inside=inside, template=c.template, manual=np.zeros(n0), source=np.zeros(n0))
                # exactly the user's picks, no candidate beside them: repick_mine off, a micrograph with a pick of the
                # user's or reviewed (accepted suggestions are picks of the user's too, reviewed or not); and one
                # the user reviewed and left empty (no pick, nothing removed: nothing is to be picked there)
                if m is not None and ((mid in exact and not s.repick_mine)
                                      or (mid in rev and not (m.get("picks") or m.get("rejected")))):
                    cols, keep = {k_: np.asarray(v)[:0] for k_, v in cols.items()}, keep[:0]
                if m is not None:
                    n1 = len(m.get("picks") or [])
                    if (n1 or mid in rev) and len(keep) and calibrated:   # picks of the user's, reviewed or not (or
                        sc, clicked = own_scores(cols, m, s)          # reviewed): what is added is held to their scores
                        lo, sure, what = own_limits(sc, clicked, pos_all, th)
                        own_all.extend(sc[np.isfinite(sc) & clicked].tolist())
                        before = int(keep.sum())
                        keep &= np.asarray(cols["score"]) >= lo
                        cols, keep = merge_picks(cols, keep, m, s, th)
                        learned = keep & (cols["source"] == 0)
                        # the count limit where the user's count says what the micrograph holds: one reviewed,
                        # or with ADD_MIN picks; one pick added beside unchecked suggestions does not (limiting
                        # there took a quarter of a synthetic micrograph's particles; the score limit none)
                        counted = mid in rev or n1 >= ADD_MIN
                        capped = cap_additions(cols["score"], learned, n1, sure) if counted else learned
                        keep &= ~(learned & ~capped)
                        limits[r.stem] = dict(lowest=round(lo, 4), sure=None if not np.isfinite(sure) else round(sure, 4),
                                              source=what, picks=n1, candidates=before, counted=counted,
                                              added=int(capped.sum()))
                    else:
                        cols, keep = merge_picks(cols, keep, m, s, th)
                    n_manual += n1
                    n_added += int(keep.sum()) - n1
                    n_with += 1
                    n_auto += int(keep.sum()) - n1
                else:
                    n_auto += int(keep.sum())
                project.add_picks(job, mid, cols, keep, th)
            if (i + 1) % 25 == 0 or i + 1 == len(rows):
                el = time.time() - t0
                log(f"{i + 1}/{len(rows)} micrographs, {el / (i + 1):.2f} s each")
                project.write_summary(job, dict(project.summary_of(job), progress=dict(movies_done=i + 1,
                                                                                       movies_to_do=len(rows))))
    project.table(job, "picks").close()
    if not only:
        with lock(job):                                               # unchecked suggestions: Pick all picked those
            st = load_state(job)
            for v in st["mics"].values():
                if v.get("state") == "suggested":
                    v["state"] = ""
            st["mics"] = {k: v for k, v in st["mics"].items()               # (painted zones are the user's too)
                          if v.get("state") or v.get("picks") or v.get("rejected") or v.get("zones")}
            save_state(job, st)
    t = project.pick_table(job)
    summ = dict(micrographs=len(t), picks=int(t["n_kept"].sum()), candidates=int(t["n_candidates"].sum()),
                picks_per_micrograph=round(float(t["n_kept"].mean()), 1) if len(t) else 0, reviewed=len(rev),
                picks_from=s.picks_from, manual_picks=n_manual, template_picks=n_auto,
                picked_by_hand=n_with, added_to_yours=n_added, templates=0 if tm is None else len(tm),
                # the model's scores of the clicked picks on the reviewed micrographs, pooled: their 10th percentile
                own_score_low=round(float(np.quantile(own_all, ADD_LOW)), 4) if calibrated and len(own_all) >= ADD_MIN else None,
                threshold=None if tm is None else round(float(th), 4),
                power_range=list(prange), zone_dark=zdark, zone_mean=zmean,
                templates_off=len(off), seconds=round(time.time() - t0, 1),
                t_run=time.time())
    try:                                                              # a figure never fails a job
        from .plots_preprocess import overview_figure
        overview_figure(job.out("overview.png"), [("Picks per micrograph", "picks", t["n_kept"].to_numpy())],
                        "ManualPick: your picks only" if only else "ManualPick: all micrographs",
                        f"{job.name} · {len(t):,} micrographs · {n_with} with picks of yours")
        if tm is not None:
            templates_figure(job.out("templates.png"), tm, (st.get("train") or {}).get("counts") or [0] * len(tm), ta)
    except Exception as e:                                            # noqa: BLE001
        log(f"figures: {e!r}")
    if limits:                                                        # per micrograph picked by hand: what was allowed
        tmp = job.out("added.json") + f".tmp{os.getpid()}"            # whole or not at all: the page reads it
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(limits, fh)
        pathmap.replace(tmp, job.out("added.json"))
    project.set_status(job, "finished", summ)
    log(f"{summ['picks']:,} picks ({n_manual:,} yours, {n_auto:,} from the templates, {n_added:,} of them on "
        f"micrographs you picked) in {summ['seconds']} s")
    return summ


def queue_run(project: Project, job, picks_from: str | None = None, repick_mine: bool | None = None) -> Job:
    """The job into the queue (scheduler: in its own process). picks_from (None: as the job's setting): "manual" - the
    user's picks alone, with no GPU (scheduler._table_only); "both" - Pick all with the trained templates.
    repick_mine: the setting, when given."""
    job = project.job(job)
    _editable(job)
    kw = {}
    if picks_from is not None:
        if picks_from not in PICKS_FROM:
            raise ValueError(f"picks_from {picks_from!r}: one of {', '.join(PICKS_FROM)}")
        kw["picks_from"] = picks_from
    if repick_mine is not None:
        kw["repick_mine"] = bool(repick_mine)
    mode = kw.get("picks_from") or settings(job).picks_from
    sized(job)
    st = load_state(job)
    if mode == "manual":
        if not any(v.get("picks") for v in st["mics"].values()):
            raise ValueError("no picks yet: pick particles on some micrographs first")
    elif not has_templates(job):
        raise ValueError("no templates yet: Train first, or finish with your picks only")
    if kw:
        project.update_params(job, **kw)
    project.set_status(job, "queued", {k: v for k, v in project.summary_of(job).items()
                                       if k not in ("error", "waiting")})
    return project.job(job.id)
