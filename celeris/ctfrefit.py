# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Refit CTF only (RefitCtf): the CTF of a finished Motion correction & CTF job's micrographs fitted again with other
CTF settings - fit band, defocus range, voltage, Cs, amplitude contrast, local defocus, junk masking - without
motion correction: no movie is read.

The job it makes is an ordinary MotionCtf job (params refit_from = the source MotionCtf job), so every job downstream
takes it as it takes the source - Curate, Pick, DeepPick, ManualPick, TemplateMatch, Extract, Starred, the micrograph
panel, CtfRefine, Polish (through the movies: readers of its movies take the motion and gain settings - gain file,
gain_orient_model, gain_orientation, movie_frames, flip_y, apix, bin, frame window, EER fractions - of the job that
corrected their motion, motion_source, when they read them; the copies in its own parameters are the source's as
they were when the refit was made) - and it runs, resumes, follows a running source and goes to a cluster lane as MotionCtf jobs do
(pipeline.run). Per micrograph (pipeline.process_movie_refit):

    read      the source's micrograph file, where it is (its catalog row's path: nothing is copied or written again)
    fit       pipeline._fit_ctf - the code MotionCtf's own fit runs: region map (junk_mask), preprocess.estimate_ctf,
              the halves' null test (ctf_null), ctf_fit_failed, exposure, the local-defocus plane (patch_defocus),
              ice_ring
    write     a Stats json: the source's (motion: frames, drift, shifts, local motion, the micrograph's path, pixel size,
              shape) with the CTF values replaced; the region map in data/NNN/Regions; a catalog row with the source's
              movie id and micrograph path and the new CTF

The one difference from the source's fit: MotionCtf fits the aligned sum without dose weighting, which is not kept;
a refit fits the stored micrograph, the dose-weighted sum. With the same settings the defocus agrees to the fit's
noise (numbers: the RefitCtf spec's docstring and tests/test_ctfrefit.py), and every micrograph of the refit job is fitted
the same way, so its ice / exposure values compare among themselves.

Refused: a source that is not a MotionCtf job, a purged one (its micrographs are gone: rebuild it first), and one
with phase shifts taken from cryoSPARC / RELION unless the refit fits the shift itself (phase_plate fit). Settings left
empty (None / "") keep the source's value; the dashboard's form fills them in from the source (jobworkflows.context).

What the refit job does not make: even / odd sums (keep_halves 0: a Denoise job on it reads the movies again), a gain
estimate or fixed-pattern check (readers of its movies take the gain of the job that corrected their motion:
motion_source). A source's micrographs freed to save space are left out (pipeline._takes).

The source's micrograph files are the refit's: while a refit is there (not deleted), purging, clearing, clearing a run
of and force-deleting its source are refused (readers, read_by), and a refit has no micrographs of its own to purge.
Its copies keep it a refit (form_view: type RefitCtf on its source; scheduler.change_inputs / change_settings /
_repoint, jobworkflows.capture, the dashboard's Duplicate with changes); Run again queues the same job.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

import numpy as np

from .project import Job, Project


@dataclass
class RefitCtfSettings:
    ctf: str = ""                       # fit / flip / none (pipeline.CTF_MODES); empty: the source's
    ctf_res_lo_a: float | None = None   # CTF fit band, low-resolution end (A); empty: the source's
    ctf_res_hi_a: float | None = None   # CTF fit band, high-resolution end (A); empty: the source's
    defocus_min_a: float | None = None  # defocus search range (A), nearest to focus; empty: the source's
    defocus_max_a: float | None = None  # defocus search range (A), furthest from focus; empty: the source's
    kv: float | None = None             # acceleration voltage (kV) in the CTF model (the micrographs keep the dose
                                        # weighting they were made with); empty: the source's
    cs_mm: float | None = None          # spherical aberration (mm); empty: the source's
    amp_contrast: float | None = None   # amplitude contrast (fraction); empty: the source's
    phase_plate: str = ""               # auto / off / fit: a phase plate's shift fitted per micrograph with the defocus
                                        # (MotionSettings.phase_shift); empty: the source's
    phase_min_deg: float | None = None  # phase plate fit: the shift searched from (deg); empty: the source's
    phase_max_deg: float | None = None  # ... to (deg); empty: the source's
    patch_ctf: str = ""                 # local defocus plane: auto / apply / measure / off (MotionSettings.patch_ctf);
                                        # empty: the source's
    patch_ctf_grid: int | None = None   # local defocus regions per side; empty: the source's
    junk_mask: str = ""                 # region map: auto / map / on / off (MotionSettings.junk_mask; "on" also masks
                                        # the CTF fit); empty: the source's
    ice_mfp_a: float | None = None      # ice thickness from the exposure (MotionSettings.ice_mfp_a); empty: the source's
    sample_tilt: bool | None = None     # also the sample's tilt and an upper bound on its thickness
                                        # (MotionSettings.sample_tilt): lamellae; empty: the source's
    figures: str = "sample"             # control figures (MotionSettings.figures): sample | all | outliers | none | N
    gpus: str = "auto"                  # GPUs (as MotionSettings.gpus): one worker per GPU, the micrographs shared


# what the made job keeps of the source's parameters besides MotionSettings' fields: what readers of a MotionCtf job's
# movies and micrographs use (Polish: gain orientation, frames, dose model; polish.movies_missing: from_micrographs;
# storage: imported = files another program made; ExportPicks: ctf_source / source = where the micrographs' names come
# from). Omit given_ctf / given_phase (a supplied CTF is replaced by the fit) and run state (run_*, live*, follow,
# unreadable, purged, lane, cluster_*).
# A reader of the refit's movies does not take these copies: it reads the motion / gain settings of the job that
# corrected the motion at read time (motion_source: polish, denoise, pipeline.movie_gain), so a refit made before
# its source oriented its first movie, or a source whose settings changed after the refit was made, reads the movies
# as the source did.
KEEP = ("movies", "gain_orientation", "gain_orient_model", "gain_defect_model", "movie_frames", "dose_model", "exposure_model",
        "from_micrographs", "imported", "ctf_source", "source")
# per-micrograph values of the CTF part (Stats json and catalog meta), replaced by the refit
CTF_KEYS = ("ctf_score", "ctf_patch", "ctf_tilt_deg", "ice_ring", "exposure_e_a2", "ice_share", "regions",
            "ctf_ice_share", "ctf_rings", "ctf_null", "ctf_warning", "ctf_failed", "ctf_failed_fit", "ctf_source",
            "phase_shift_deg", "phase_shift_source", "defocus_u", "defocus_v", "angle", "fit_res_a", "ctf", "seconds", "refit_from",
            "ctf_sample", "ctf_thickness_max_nm", "ctf_failed_code", "ctf_windows", "ctf_phase_probe", "ctf_phase_test",
            "ctf_phase_unresolved", "ctf_band_hi_a")
PATCH_MODES = ("auto", "apply", "measure", "off")


def source_of(project: Project, job: Job) -> Job:
    """The MotionCtf job whose micrographs a refit job fits (params refit_from)."""
    return project.job(int(job.params["refit_from"]))


def is_refit(job) -> bool:
    return getattr(job, "type", None) == "MotionCtf" and bool((job.params or {}).get("refit_from"))


def motion_source(project: Project, job: Job) -> Job:
    """The MotionCtf job that corrected the motion of a refit's micrographs (refit_from followed down: a refit of a
    refit), the job itself when it is no refit. Its gain estimate and freed files are the refit's, and every reader
    of the refit's movies (Polish, Denoise, pipeline.movie_gain) takes its parameters - gain, gain_orient_model,
    gain_orientation, movie_frames, flip_y, apix, bin, first_frame / last_frame, EER fractions, mode, patches, dose -
    as they are when the movies are read (copies made with the refit go stale)."""
    seen = set()
    while job.params.get("refit_from") and job.id not in seen:
        seen.add(job.id)
        job = project.job(int(job.params["refit_from"]))
    return job


def readers(project: Project) -> dict:
    """{job id: [names of the CTF refits, not deleted, that read its micrograph files in place]}: a refit's catalog
    rows name its source's files, a refit of a refit's those of the source's source, so a job is read by every refit
    whose refit_from chain passes through it. Clearing, purging, clearing a run of or force-deleting such a job would
    take the refits' micrographs (Project.purge / clear_run / delete_job, clearing.why_not, storage's purge column).
    One catalog read."""
    with project._db() as c:
        rows = c.execute("SELECT id, name, status, params FROM jobs WHERE type='MotionCtf' AND params LIKE "
                         "'%refit_from%'").fetchall()
    up, live = {}, {}
    for i, name, status, prm in rows:
        try:
            src = (json.loads(prm) if isinstance(prm, str) else prm or {}).get("refit_from")
        except (TypeError, ValueError, AttributeError):
            src = None
        if src in (None, "", 0):
            continue
        up[int(i)] = int(src)
        if status != "deleted":
            live[int(i)] = name
    out: dict = {}
    for i, name in live.items():
        k, seen = up.get(i), {i}
        while k is not None and k not in seen:
            seen.add(k)
            out.setdefault(k, []).append(name)
            k = up.get(k)
    return out


def read_by(project: Project, job, what: str, by: dict | None = None) -> str | None:
    """Why `job`'s files may not be `what` ("cleared", "purged", "deleted alone", ...) because CTF refits read its
    micrographs in place; None when none does. by: readers(project), when the caller has it."""
    names = sorted((readers(project) if by is None else by).get(int(job.id), []))
    if not names:
        return None
    one = len(names) == 1
    return (f"{', '.join(names)} {'reads' if one else 'read'} {job.name}'s micrographs in place (a CTF refit makes "
            f"no copy of them): not {what} while {'it is' if one else 'they are'} there (delete "
            f"{'it' if one else 'them'} first, or {job.name} with the jobs after it)")


def form_view(job: Job) -> Job:
    """A refit job as its form made it: type RefitCtf, the source as its input "micrographs". What a copy of the job
    is made from (jobworkflows.capture, scheduler.change_inputs / change_settings, the dashboard's Duplicate with
    changes), so the copy fits the CTF again instead of correcting the motion of the movies."""
    from dataclasses import replace
    from .pipeline_settings import phase_mode
    # An empty override follows a replacement source. For older refits only
    # the effective mode survived, so retain that choice on edit or replay.
    override = job.params.get("refit_phase_plate", phase_mode(job.params))
    return replace(job, type="RefitCtf", params=dict(job.params, phase_plate=override,
                                                     micrographs=int(job.params["refit_from"])))


def settings_params(project: Project, job: Job, s: RefitCtfSettings) -> dict:
    """The parameters new settings `s` of a refit job write (scheduler.change_settings): refit_params against its
    source, empty values = the source's (or MotionSettings' default where the source has none)."""
    from .pipeline import MotionSettings
    from .pipeline_settings import legacy_phase
    _check(s)
    legacy = legacy_phase(job.params, s)
    p = refit_params(source_of(project, job), s, legacy=legacy)
    fd = MotionSettings.__dataclass_fields__
    values = {k: p.get(k, fd[k].default) for k in RefitCtfSettings.__dataclass_fields__ if k in fd and k != "phase_plate"}
    if legacy:
        return values  # keep the saved phase_plate key and its search convention
    return dict(values, phase_shift=p["phase_shift"], refit_phase_plate=s.phase_plate)


def source_paths(project: Project, job: Job) -> dict:
    """{movie id: absolute path} of the micrographs a refit job fits: its source's catalog rows (the files where they
    are)."""
    with project._db() as c:
        rows = c.execute("SELECT movie_id, path FROM micrographs WHERE job_id=?",
                         (int(job.params["refit_from"]),)).fetchall()
    return {int(m): project.abs(p) for m, p in rows}


def source_stats(src: Job, mv: dict) -> dict:
    """The source's Stats json of one micrograph ({} when it has none or it cannot be read). Read without making the
    folder (Job.per_movie makes it: not in another job's data)."""
    p = os.path.join(src.data_path, "Stats", mv["subdir"] or "", mv["stem"] + ".json")
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def merged_stats(src_meta: dict, src_stats: dict, new: dict) -> tuple[dict, dict]:
    """(catalog meta, Stats json) of a refitted micrograph: the source's with its CTF values (CTF_KEYS) replaced by
    `new` (the refit's meta keys). The Stats json keeps the source's motion: frames, drift, shifts, local motion,
    micrograph path, pixel size, shape."""
    meta = {k: v for k, v in (src_meta or {}).items() if k not in CTF_KEYS}
    meta.update(new)
    st = {k: v for k, v in (src_stats or {}).items() if k not in CTF_KEYS}
    st.update(meta)
    return meta, st


def _check(s: RefitCtfSettings):
    from .pipeline import CTF_MODES, JUNK_MODES
    if s.ctf and s.ctf not in CTF_MODES:
        raise ValueError(f"ctf {s.ctf!r}: one of {', '.join(CTF_MODES)} (empty: the source's)")
    if s.junk_mask and s.junk_mask not in JUNK_MODES:
        raise ValueError(f"junk_mask {s.junk_mask!r}: one of {', '.join(JUNK_MODES)} (empty: the source's)")
    if s.patch_ctf and s.patch_ctf not in PATCH_MODES:
        raise ValueError(f"patch_ctf {s.patch_ctf!r}: one of {', '.join(PATCH_MODES)} (empty: the source's)")
    for k in ("ctf_res_lo_a", "ctf_res_hi_a", "defocus_max_a", "kv"):
        v = getattr(s, k)
        if v is not None and not v > 0:
            raise ValueError(f"{k} must be > 0 (empty: the source's)")
    for k in ("defocus_min_a", "cs_mm", "amp_contrast", "ice_mfp_a"):
        v = getattr(s, k)
        if v is not None and v < 0:
            raise ValueError(f"{k} must be >= 0 (empty: the source's)")
    if s.patch_ctf_grid is not None and s.patch_ctf_grid < 1:
        raise ValueError("patch_ctf_grid must be >= 1 (empty: the source's)")
    from .pipeline import PHASE_PLATE_MODES
    if s.phase_plate and s.phase_plate not in PHASE_PLATE_MODES:
        raise ValueError(f"phase_plate {s.phase_plate!r}: one of {', '.join(PHASE_PLATE_MODES)} (empty: the source's)")


def refit_params(src: Job, s: RefitCtfSettings, *, legacy=False) -> dict:
    """The made MotionCtf job's parameters: the source's motion settings, the given CTF settings over its own."""
    from .jobspec import refuse
    from .pipeline import MotionSettings
    base = {k: v for k, v in src.params.items() if k in MotionSettings.__dataclass_fields__ or k in KEEP}
    from .pipeline_settings import given_phase, phase_mode
    if given_phase(src.params) and s.phase_plate != "fit":
        raise ValueError(f"{src.name}'s micrographs have phase shifts from {src.params.get('ctf_source') or 'a file'} "
                         "(phase plate): a refit without phase_plate fit has no phase shift, so it cannot refit "
                         "them (set phase_plate fit)")
    if src.params.get("catalog_phase") and phase_mode(src.params) == "off" and s.phase_plate not in ("fit", "auto"):
        raise ValueError(f"{src.name} joins micrographs with fitted phase shifts (phase plate) from sources that do not "
                         "share one phase-plate mode: set phase_plate fit (or auto) for the refit")
    # Merge the form's phase_plate override, replacing any Boolean import marker.
    base.pop("phase_shift", None)
    base["phase_plate"] = phase_mode(src.params)
    over = {k: v for k, v in asdict(s).items() if v is not None and v != ""}
    p = dict(base, **over, refit_from=src.id, keep_halves=0)    # (no frames: no even / odd sums)
    p["refit_phase_plate"] = s.phase_plate
    p["phase_shift"] = p.pop("phase_plate")  # store the current MotionCtf mode, including the sign safeguard
    if not p.get("ctf_res_lo_a", 30.0) > p.get("ctf_res_hi_a", 4.2):
        raise ValueError(f"the fit band runs from ctf_res_lo_a {p.get('ctf_res_lo_a')} A to ctf_res_hi_a "
                         f"{p.get('ctf_res_hi_a')} A: the low-resolution end must be the larger number")
    if not p.get("defocus_min_a", 1000.0) < p.get("defocus_max_a", 50000.0):
        raise ValueError(f"defocus_min_a {p.get('defocus_min_a')} A must be below defocus_max_a "
                         f"{p.get('defocus_max_a')} A")
    from .pipeline import ctf_mode, phase_range
    from .preprocess import check_phase_range
    if phase_mode(p) == "fit" and ctf_mode(p) == "none":                    # (its own or the source's ctf; MotionCtf refuses it alike)
        refuse("phase_plate fit fits the phase shift with the CTF: ctf none fits no CTF (choose ctf fit)")
    rng = phase_range(p)
    if rng is not None:
        check_phase_range(rng, legacy=legacy)
    return p


def refit_job(project: Project, micrographs, s: RefitCtfSettings, label: str = "") -> Job:
    """A MotionCtf job that fits the CTF of `micrographs`' micrographs again (queued; pipeline.run does the work)."""
    src = project.job(micrographs)
    if src.type != "MotionCtf":
        raise ValueError(f"{src.name} is a {src.type} job: a CTF refit takes a Motion correction & CTF job")
    if src.params.get("purged"):
        raise ValueError(f"{src.name} was purged: its micrographs are not there (rebuild it first)")
    _check(s)
    params = refit_params(src, s)
    return project.new_job("MotionCtf", params, [src], label or f"ctf_of{src.id:03d}")


def form_defaults(project: Project, inputs: dict) -> dict:
    """The form's starting values for a refit of inputs["micrographs"] (jobworkflows.context): the source's CTF
    settings as it ran (its params, else MotionSettings' defaults), {settings, why {field: source name}, source}."""
    from .pipeline import MotionSettings
    ref = (inputs or {}).get("micrographs")
    if ref in (None, "", 0, "0"):
        return dict(settings={}, why={}, source="")
    src = project.job(ref)
    if src.type != "MotionCtf":
        return dict(settings={}, why={}, source="")
    fd = MotionSettings.__dataclass_fields__
    out = {}
    for k in RefitCtfSettings.__dataclass_fields__:
        if k in ("figures", "gpus") or k not in fd:
            continue
        v = src.params.get(k, fd[k].default)
        if k == "phase_plate":
            from .pipeline_settings import phase_mode
            v = phase_mode(src.params)
        if k == "junk_mask" and src.params.get(k) in (None, ""):
            v = "off"                                # (a job made before the setting ran without a map: junk_mode)
        if v is not None:
            out[k] = v
    return dict(settings=out, why={k: src.name for k in out}, source=src.name)


def compare(project: Project, job: Job) -> dict:
    """Summary numbers of a refit against its source, over the micrographs both have: defocus change (mean of U and V,
    refit - source; median, median |change|, 90th percentile |change|) and the fit resolutions' medians."""
    src = source_of(project, job)
    with project._db() as c:
        rows = c.execute("SELECT a.defocus_u, a.defocus_v, b.defocus_u, b.defocus_v, a.ctf_fit_res, b.ctf_fit_res "
                         "FROM micrographs a JOIN micrographs b ON a.movie_id = b.movie_id "
                         "WHERE a.job_id=? AND b.job_id=?", (job.id, src.id)).fetchall()
    out = dict(refit_of=src.name)
    if not rows:
        return out
    a = np.array([[np.nan if v is None else float(v) for v in r] for r in rows])
    d_new, d_old = 0.5 * (a[:, 0] + a[:, 1]), 0.5 * (a[:, 2] + a[:, 3])
    ok = np.isfinite(d_new) & np.isfinite(d_old) & (d_new != 0) & (d_old != 0)    # (0: no CTF / not trusted, flip)
    cmp = dict(micrographs=int(len(rows)))
    if ok.any():
        dd = d_new[ok] - d_old[ok]
        cmp.update(compared=int(ok.sum()), defocus_change_median_a=round(float(np.median(dd)), 1),
                   defocus_change_abs_median_a=round(float(np.median(np.abs(dd))), 1),
                   defocus_change_abs_p90_a=round(float(np.percentile(np.abs(dd), 90)), 1))
    for k, col in (("fit_res_median_a", 4), ("source_fit_res_median_a", 5)):
        v = a[:, col]
        v = v[np.isfinite(v)]
        if len(v):
            cmp[k] = round(float(np.median(v)), 2)
    out["refit_compare"] = cmp
    return out


def key(s: dict) -> str:
    from .jobspec import MOVIE_KEYS
    return MOVIE_KEYS["MotionCtf"](s)


def spec():
    """The RefitCtf entry of moviejobs.movie_registry(): a form whose job is a MotionCtf job (refit_from).

    Measured (EMPIAR-10288, CB1; 20 micrographs spread over a MotionCtf's 298, 3838 x 3710 at 0.86 A/px, 40 frames,
    defocus 17,000-28,000 A, RTX 5090; scratch copy of the catalog). A MotionCtf of the same 20 movies with the current
    code, then a refit of it with the same settings: mean defocus |change| median 18 A (90 % within 40 A, at most 40 A;
    +18 A median: the dose-weighted sum), astigmatism 20 A, fit resolution median 3.49 vs 3.50 A, exposure the same
    (ratio 1.000), ice ring 0.95 x the source's (r 0.98: the dose-weighted sum has less high-resolution power), no fit
    flagged in either; 0.45 s per micrograph (the fit 0.29 s) vs 1.44 s per movie for the motion correction and fit.
    The refit of 003 itself (made by older code, before the halves' null test) gives 20 / 40 / 40 A, 3.49 vs 3.50 A, as measured then.
    Band 20-3.2 A with junk_mask on: median |change| 30 A, 90 % within 59 A, fit 3.48 A."""
    from .jobspec import Input, JobSpec

    def run(project, job, log=print):            # (the made job is a MotionCtf job: the queue runs it as one)
        from .pipeline import run as run_movies
        return run_movies(project, [job], log=log)

    return JobSpec("RefitCtf", "the CTF of a Motion correction & CTF job's micrographs fitted again with other CTF "
                   "settings, motion correction kept (no movie is read): a new Motion correction & CTF job that every "
                   "later job takes as the source", RefitCtfSettings,
                   (Input("micrographs", ("MotionCtf",), doc="the Motion correction & CTF job whose micrographs are "
                          "fitted again"),),
                   refit_job, run, key=key, holds=("micrographs",))
