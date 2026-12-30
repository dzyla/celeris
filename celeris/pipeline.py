# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Processing jobs from movies to particles (docs/project-design.md). Each job type is independent: a job reads
its inputs from the jobs named in its parameters, writes into its own folder and skips movies it already has, so
jobs can run again with other settings (a new job each time), continue as movies arrive, or resume after a crash.

    imp = project.import_movies(paths)                        jobs/001_import_<movie folder>
    mc = motion_job(project, imp, MotionSettings(...))        jobs/002_motionctf_1.32apx
    pk = pick_job(project, mc, PickSettings(...))             jobs/003_pick_blob120
    ex = extract_job(project, pk, ExtractSettings(...))       jobs/004_extract_336A_1.32apx_f16
    run(project, [mc, pk, ex])            all three over the movies, overlapped (the live / fast path)
    sel = project.select(ex, good_uids)                       jobs/006_select_...
    extract_job(project, pk, ExtractSettings(..., select=sel.id))   only the selected particles, another box
    draw_figure(project, job, movie_id)   control figure of one micrograph (made again: ~3 s), on demand
    purge(job) / rebuild(project, job)    drop / remake a job's micrographs or particle stacks

The fast path keeps the current micrograph and picks in GPU memory between jobs, decodes the next movies in
worker processes into shared memory and writes files / draws figures on background threads.
"""
from __future__ import annotations

import json
import math
import queue
import re
import socket
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import ClassVar

import numpy as np
import pandas as pd
import torch

from . import gpu
from . import curate
from . import gainest as ge
from . import picking as pk
from . import pickon
from . import regions as rg
from . import preprocess as pp
from .engine import Optics
from .jobrules import MOVIE_JOBS
from .project import PARTICLE_JOBS, Job, Project, has_classes, particle_uids, run_log
from .pipeline_settings import (  # noqa: F401
    MotionSettings, CTF_MODES, PHASE_PLATE_MODES, given_phase, phase_mode, phase_range, JUNK_MODES, junk_mode, AUTO_JUNK, ctf_mode, PickSettings, DEDUP_PICK_HALF,
    ExtractSettings, optics_of, mic_job_of, is_stain, no_ctf
)
from .pipeline_jobs import (  # noqa: F401
    motion_job, check_motion, pick_settings_of, pick_label, pick_on_refusal, check_pick, pick_job, _tmpl_cache, pick_templates,
    _pick_templates, SHAPE_VOTES, _chosen_shape, _vote_shape, votes_in, raw_features, noise_seed, pick_candidates,
    BOX_DEFOCUS_A, BOX_DEFOCUS_PCT, BOX_DEFOCUS_MIN_MICS, EVEN_BOXES, LONG_BOXES, box_inputs, _box_df_cache, _box_df_lock,
    measured_box_defocus, particle_size, box_numbers, extract_box, nice_box, _legacy_box, extract_settings,
    extract_preview, _TRUE, _FALSE, picks_dark, resolve_dark, extract_label, extract_input, extract_job, box_too_small,
    _recenter_later, ensure_box, live_box, live_refine_box, src_box_of, ALIGN_TYPES, _shift_cache, _shift_lock,
    _ex_reads, extraction_reads,
    pick_uids, _centres, aligned_stamps, _aligned_centres, recenter_sources, recenter_source, _source_row,
    recentred_positions, _recentred, FILAMENT_COLUMNS, MEMBRANE_COLUMNS, _dedup, _lock, membrane_mode, ctf_source,
    refocus_optics_refusal
)
from .pipeline_movie import (  # noqa: F401
    save_regions, regions_for, _ThreadDict, _gain_cache, _mem, _mem_picks, _mem_regions, _mem_ctf, _mem_write, _n_live,
    _pick_writes, _n_seen, kept_figure, drop_kept_figures, figure_run, end_figure_run,
    figure_is_current, render_current, _fig_token, _fig_error,
    _SAMPLE, _live_figure, _live_figure_, _sel_cache, _rc_cache, _Writer, _release, _release_name, _io,
    _load_mic, read_ahead, drop_ahead, extract_reads, picks_pending, current_picks, _jk, HALVES_APIX_A, _halves_n, halves_path, keep_halves_of, _keep_halves, _halves_binned, _cpu, gain_for,
    _gain_for, movie_gain, _flush_check, fixed_pattern_path, _fixed_pattern_writer, window_verdict,
    fixed_pattern_summary, gain_line, GAIN_REPORT, _gain_reported, gain_report, gain_defects_summary, no_ctf_fit,
    BOUND_RATIO, MIN_RINGS, ctf_fit_failed, FAILED_DROPPED, ctf_failed_code, ctf_warning, _distrust, _given_cache,
    given_ctf, _given_fit, flips_tiff, _in_place, _fit_ctf, _motion, _ctf_stats, memory_tier, _fit_res_text,
    process_movie_motion, _refit_mic, process_movie_refit, _inside, process_movie_pick, _membranes, _along_candidates,
    along_step, along_score_map, inside_bounds, NOISE_PICKS, noise_picks, noise_picks_warning, _write_picks,
    _ctf_cache, _local_ctf, _tilt_cache, tilt_verdict, collection_tilt, _steep_ok, steep_redo, _steep_rec,
    steep_record, _own_ctf_cache, _own_ctf, _refocus_ctf, _refocus_arg, _ck, _ctf_table, _ctf_columns,
    _phase_columns, extract_junk_mode, AUTO_EXTRACT_JUNK, _junk, _extract_unique, _dedup_distance, _dedup_cache,
    on_micrograph, _mic_shapes, extract_counts, _recenter_dedup, _membrane_subtracted, process_movie_extract,
    micrograph_exposure, phase_probe, phase_plate_hint, fitted_phase, _note_phase, _mem_phase
)


# ------------------------------------------------------------------------------------------ jobs over movies
def rethreshold(project: Project, picks: Job, threshold: float | None = None, max_std: float = 2.0,
                max_mean: float = 3.0, label: str = "", min_ice: float | None = None, rules=None) -> Job:
    """A new Pick job with other thresholds on the same candidates (no picking). Filament picks: whole filaments scoring
    >= threshold (None: the job's own per micrograph), not edges, off extreme-mean regions (|local mean| <= max_mean);
    max_std is not used. rules (None: the job's own; []: none): ranges on the candidates' values (pickthreshold), stored
    in the new job's params and applied to its keep, so the two agree."""
    fil = float(picks.params.get("filament_width_a") or 0) > 0
    kind = ("learned" if picks.type == "DeepPick" or picks.params.get("learned") else
            "tmpl" if picks.params.get("templates") or picks.params.get("template_file") else
            "log" if picks.params.get("blob_shape") == "log" else "blob")    # (a re-threshold of
    # a DeepPick job named blob..._th0.02 must not read as a blob pick)
    lab = label or ((f"fil{picks.params['filament_width_a']:g}_th" if fil else f"{kind}{picks.params['diameter_a']:g}_th")
                    + ("auto" if threshold is None else f"{threshold:g}")
                    + (f"_std{max_std:g}" if max_std != 2.0 and not fil else "")
                    + (f"_mean{max_mean:g}" if max_mean != 3.0 else "")
                    + (f"_ice{min_ice:g}" if min_ice else ""))
    # (not how the job ran: with a cluster job's keys the new one read as running on the cluster - followed by poll, which
    # emptied its catalog rows from the old job's copy, and never reaped)
    own = {k: v for k, v in picks.params.items() if not k.startswith(("cluster_", "run_", "stuck_"))
           and k not in ("threshold_rev", "threshold_history", "threshold_applied", "threshold_t", "follow")}
    if "min_dist_frac" in own and own["min_dist_frac"] is None:   # (DeepPick's automatic spacing: the one it ran with;
        own["min_dist_frac"] = float(own.get("min_dist_used") or 0.5)  # PickSettings needs a number - figures, labels)
    from .pickthreshold import rules_of, rules_mask, with_rule_columns
    from .particlesets import parse_rules
    rl = rules_of(picks.params) if rules is None else parse_rules(rules)
    own["rules"] = [dict(r) for r in rl]
    new = project.new_job("Pick", dict(own, threshold=threshold, max_std=max_std, max_mean=max_mean, rethreshold_of=picks.id,
                                       figures="none", learned=bool(picks.type == "DeepPick" or picks.params.get("learned"))),
                          [picks], lab)
    z = project.table(picks, "picks").read()         # all candidates at once (rows grouped by micrograph)
    # the region limit: as the job had it, or the one given (0: none); a job that ran without the column gets it now
    old_min = rg.MIN_ICE if "region_min" in own or "region" not in z else rg.LEGACY_MIN_ICE   # (its column's own limit)
    limit = (float(own.get("region_min", old_min)) if own.get("region_filter") or (own.get("region_filter") is None and "region" in z) else 0.0) \
        if min_ice is None else float(min_ice)
    if fil:                                          # filaments cross regions: never filtered by them (process_movie_pick)
        limit = 0.0
    if limit > 0:                                    # a job that ran without the column, or micrographs picked before it
        reg = np.asarray(z["region"], np.float32) if "region" in z else None   # (NaN there: tables.py _missing): their
        miss = np.ones(len(z["score"]), bool) if reg is None else ~np.isfinite(reg)   # values now, as pickthreshold.reflag
        if miss.any():
            from .regionview import column_for
            reg = np.full(len(miss), np.nan, np.float32) if reg is None else reg.copy()
            reg[miss] = column_for(project, picks, z["movie"][miss], np.stack([z["x_a"][miss], z["y_a"][miss]], 1),
                                   float(picks.params.get("diameter_a") or 0)).astype(np.float32)
            z = dict(z, region=reg)
    project.update_params(new, region_filter=limit > 0, region_min=limit if limit > 0 else float(own.get("region_min", old_min)))
    keep = np.zeros(len(z["score"]), bool)
    rin = rules_mask(rl, with_rule_columns(project, picks, z, rl)) if rl else np.ones(len(keep), bool)
    ids, start = np.unique(z["movie"], return_index=True)
    order = np.argsort(start)
    ids, start = ids[order], start[order]
    end = np.append(start[1:], len(keep))
    rows = []
    at = np.full(len(keep), np.nan, np.float64)      # (the new job's auto_th: below)
    for m, a, b in zip(ids, start, end):
        c = pk.Candidates(np.stack([z["x_a"][a:b], z["y_a"][a:b]], 1), z["score"][a:b], z["local_std"][a:b],
                          z["local_mean"][a:b])
        ok = z["region"][a:b] >= limit if limit > 0 and "region" in z else np.ones(b - a, bool)   # the region limit
        if "inside" in z:                            # not on the micrograph's padded border
            ok &= z["inside"][a:b] > 0
        if "noise_ok" in z and threshold is None:    # above the noise copy's floor (automatic threshold only; NaN = a
            ok &= ~(z["noise_ok"][a:b] <= 0)         # micrograph picked without the floor: none, as keep_for)
        if "membrane_ok" in z:                       # the membrane rule (avoid / outside / inside), as keep_for
            ok &= np.asarray(z["membrane_ok"][a:b]) > 0
        # each micrograph's automatic threshold: its stored one, else the source job's own rule - kept in the new
        # job's auto_th, so its own re-flags read the same (a FilamentNet's 0.3 became the copy's - a Pick's - KEEP_Z)
        stored = float(z["auto_th"][a]) if "auto_th" in z and b > a else np.nan
        if np.isfinite(stored):
            auto_m = stored
        elif fil:
            from .filament import KEEP_Z
            auto_m = KEEP_Z if picks.type == "Pick" else 0.3
        else:
            from .pickthreshold import own_automatic
            auto_m = own_automatic(picks, picks.params, c.score[ok])
        at[a:b] = auto_m
        th = threshold if threshold is not None else auto_m
        if fil:                                      # whole filaments by their score (filament.select), edges out
            from .filament import MAX_EDGE
            k = np.abs(c.local_mean) <= max_mean
            if np.isfinite(th):                      # (float64: as keep_for, which the copy's re-flags use)
                k &= np.asarray(c.score, np.float32).astype(np.float64) >= float(th)
            if "edge" in z:
                k &= z["edge"][a:b] <= MAX_EDGE
            keep[a:b] = k
        else:
            if threshold is None and "learned_ok" in z:   # confirmed by the learned picker: kept with the automatic
                c.learned_ok = z["learned_ok"][a:b] > 0    # threshold (learned_confirm), as keep_for
            keep[a + pk.select(c, th, max_std, max_mean, own.get("upper_threshold"), learned=threshold is None)] = True
        keep[a:b] &= ok & rin[a:b]
        rows.append((new.id, int(m), "picks", int(b - a), int(keep[a:b].sum()), float(th), time.time()))
    project.table(new, "picks").write({k: (keep if k == "keep" else at if k == "auto_th" else v)
                                       for k, v in dict(z, auto_th=at).items() if k != "movie"}, z["movie"])
    with project._db() as c:
        c.executemany("INSERT OR REPLACE INTO picks VALUES (?,?,?,?,?,?,?)", rows)
    finish(project, new)
    return new


def finish(project: Project, job: Job, status: str = "finished", when: tuple | None = None) -> dict:
    """Consolidated table, summary.json, exports the job asked for; status. when: the statuses the job must still have
    when its status is written (Project.set_status _when: finalize.py ends a stopped job only if nothing resumed it
    meanwhile). A finalized job (params `finalized`, finalize.py) keeps its record and warning in the summary, and its run
    time ends at its stop."""
    if status == "finished" and job.params.get("purged"):
        if all(project.done(job, int(m)) for m in _job_movies(project, job)):
            project.update_params(job, purged=False)
    if job.type == "Pick":                           # a threshold changed on the page while it ran: applied before
        from .pickthreshold import catch_up, lock    # its table is closed (its lock: not while the dashboard
        catch_up(project, job)                       # re-flags it)
        project.refresh_owned(job)                   # (its region limit as the page set it: the summary's warning)
        with lock(job):
            project.consolidate(job)
    elif job.type in ("MotionCtf", "Extract"):
        project.consolidate(job)
    fg = job.params.get("figures")
    _n_seen.pop(_jk(job), None)
    if job.type in ("MotionCtf", "Pick") and fg not in ("all", "none") and status == "finished":  # outliers / N
        mc = project.ancestor(job, "MotionCtf")
        st = project.micrograph_stats(mc)
        stems = {o for v in st.values() if isinstance(v, dict) for o in v.get("outliers", [])}
        mi = project.micrographs(mc)
        ids = mi["movie_id"][mi["stem"].isin(stems)].tolist()[:10]
        for i in ([int(mi["movie_id"].iloc[0])] if len(mi) else []) + ids:
            try:
                draw_figure(project, job, i)
            except Exception as e:                    # a figure never fails a job (a MotionCtf figure's defect of
                if job.type == "MotionCtf":           # this code: traceback, recorded - tests fail on it)
                    _fig_error(job, dict(stem=f"movie {i}"), "figure not drawn", e)
                else:
                    print(f"[{job.name}] figure for movie {i}: {e!r}")
    drop_kept_figures(job)                            # (what was kept for these figures)
    if job.type == "MotionCtf":                       # the fixed-pattern check's last (partial) window
        _flush_check(project, job)
    summ = _movie_summary(project, job, status)
    if job.type == "Extract":                         # micrographs the panel's limits kept out (miclimits.Gate)
        from .miclimits import left_out_report
        lo = left_out_report(job)
        if lo:
            lo = left_out_report(job, total=int(summ.get("micrographs") or 0) + lo["n"] + int(summ.get("no_picks") or 0))
            summ["left_out_by_limits"] = lo["n"]
            summ["left_out_limits"] = lo["by"]
            w = list(summ.get("warnings") or [])     # (most of them left out: the first warning)
            summ["warnings"] = [lo["warning"]] + w if lo.get("most") else w + [lo["warning"]]
        if lo and job.params.get("picks") not in (None, ""):     # of those, the ones holding picks: said first
            try:
                from .miclimits import left_out as _left_stems
                stems = set(_left_stems(job))
                mv = project.movies()
                ids = mv["id"][mv["stem"].astype(str).isin(stems)].astype(int).tolist()
                pkj = project.job(int(str(job.params["picks"]).partition(":")[0]))
                pw = limits_picks_warning(project, pkj, ids)
                if pw:
                    summ["left_out_with_picks"] = _picks_on(project, pkj, ids)[1]
                    summ["warnings"] = [pw] + list(summ.get("warnings") or [])
            except Exception as e:                    # noqa: BLE001 - a warning, never a failed job
                print(f"[{job.name}] picks left out by the limits not counted: {e!r}")
        from .miclimits import flagged_report         # micrographs extracted although flagged (curate.FLAGS)
        fr = flagged_report(job, total=int(summ.get("micrographs") or 0) + (lo["n"] if lo else 0))
        if fr:
            summ["flagged_micrographs"], summ["flagged_by"] = fr["n"], fr["by"]
            summ["warnings"] = list(summ.get("warnings") or []) + [fr["note"]]
    if job.type == "MotionCtf" and status == "finished":    # the panel's limits would leave out most micrographs:
        try:                                                # said before anything is extracted
            from .miclimits import flag_report, panel_report
            pr = panel_report(project, job)
            if pr:
                summ["outside_limits"] = pr["n"]
                summ["warnings"] = [pr["warning"]] + list(summ.get("warnings") or [])
            fr = flag_report(project, job)            # kept but flagged (curate.FLAGS): counted, named
            if fr:
                summ["flagged_micrographs"], summ["flagged_by"] = fr["n"], fr["by"]
                summ["warnings"] = list(summ.get("warnings") or []) + [fr["note"]]
        except Exception as e:                        # noqa: BLE001 - a warning, never a failed job
            print(f"[{job.name}] micrograph limits not checked: {e!r}")
    if status == "finished" and job.type == "Extract":
        try:
            cnt = extract_counts(project, job)
            summ.update(cnt)
            n_out = cnt.get("outside_micrograph") or 0
            if n_out and not job.params.get("recenter"):
                summ["warnings"] = list(summ.get("warnings") or []) + [
                    f"{n_out:,} picks lie outside their micrograph and were not extracted (a picks job keeping them: "
                    f"ImportPicks outside \"keep\"; check its mapping - scale, flips, offsets)"]
        except Exception as e:                        # noqa: BLE001 - a count, never a failed extraction
            print(f"[{job.name}] duplicates not counted: {e!r}")
    if status == "finished" and job.type == "Extract" and not summ.get("particles") and not job.params.get("live") \
            and not job.params.get("finalized"):      # no particles: failed at once, saying why (every later job
        from .miclimits import no_particles_message   # would fail on it - a KeyError deep in a Class2D)
        msg = no_particles_message(project, job, micrographs=int(summ.get("micrographs") or 0))
        project.set_status(job, "failed", dict(summ, error=f"NoParticles: {msg}"), _when=when)
        raise NoParticles(msg)
    if status == "finished" and job.type == "Extract" and summ.get("particles") == 0:
        summ["warnings"] = list(summ.get("warnings") or []) + ["No particles: the picks kept none. Check the picking job's "
                                                               "threshold; no job can start from this one."]
    if status == "finished" and job.type == "Pick" and job.params.get("region_filter"):
        share = region_drop_share(project, job)
        if share is not None and share > REGION_WARN_SHARE:
            summ["warnings"] = list(summ.get("warnings") or []) + [
                f"The region filter removed {share:.0%} of the picks above the score threshold. On micrographs unlike its "
                f"training data it can call good ice film or contamination: check the Pick page's Show regions, or lower "
                f"Lowest P(ice) (region_min {float(job.params.get('region_min') or 0):g}) or turn region_filter off."]
    summ.update(_kept_keys(project, job))             # (the input it followed, a resume's record)
    fz = job.params.get("finalized") if status == "finished" else None
    if fz:                                            # finalized with what it had done (finalize.py)
        from .finalize import stamp
        stamp(summ, fz)
    if status == "finished" and job.params.get("run_started"):    # run time, start to finish (set_status: the job
        end = float(job.params.get("run_finished") or time.time()) if fz else time.time()   # clock's, when it times
        summ["seconds"] = round(end - float(job.params["run_started"]), 1)                  # the job)
    if status == "finished" and job.type in MOVIE_JOBS:
        try:
            overview(project, job)
        except Exception as e:                        # a figure never fails a job
            print(f"[{job.name}] overview figure: {e!r}")
    if job.params.get("live") and job.status == "running" and when is None:
        # Stop of one member of a shared process can arrive during consolidation,
        # even on the last pass. Read it under the same lock as the final write.
        with project.transaction():
            current = project.job(job.id)
            if current.status != "running" or any(current.params.get(k) != job.params.get(k)
                                                   for k in ("run_pid", "run_started")):
                return project.summary_of(current)
            if current.params.get("live_stop"):
                status, summ["error"] = "cancelled", "stopped by the user"
            project.set_status(job, status, summ, _when=("running",))
    else:
        project.set_status(job, status, summ, _when=when)
    rr = job.params.get("rerun_after_clear") or {}
    if status == "finished" and rr and not rr.get("done"):    # made again after a clear: checked (clearing; a done
                                                              # record is an earlier run again's, cleared since)
        from .clearing import after_run
        after_run(project, job)
    elif status == "finished" and job.params.get("cleared"):    # a cleared job's files made again by rebuild (the
        from .clearing import rebuilt                            # storage page's / MCP's): its clear mark off
        rebuilt(project, job)
    if job.type == "Pick":                           # (a change saved between its catch-up and its end)
        from .pickthreshold import catch_up
        if catch_up(project, job) is not None:
            summ = project.summary_of(job)
    return summ


REGION_WARN_SHARE = 0.5     # a Pick job warns when its region filter removed more than this share of the picks above threshold
                            # (held-out cryo-EM sets lost 0 - 1 % of true particles; a synthetic micrograph lost every pick)


def region_drop_share(project: Project, job: Job, n_movies: int = 200) -> float | None:
    """Share of a Pick job's candidates above its score threshold and inside the micrograph that the region filter removed,
    over its first n_movies micrographs (a summary number, not every row of a large job); None without the column."""
    t = project.pick_table(job)
    if not len(t):
        return None
    ids = [int(m) for m in t["movie_id"][:n_movies]]
    try:
        z = project.table(job, "picks").read(["score", "region", "inside"], movies=ids)
    except (KeyError, ValueError, OSError):
        return None
    if "region" not in z or not len(z["score"]):
        return None
    th = t.set_index("movie_id")["threshold"].reindex(np.asarray(z["movie"], int)).to_numpy(float)
    above = (np.asarray(z["score"]) >= np.nan_to_num(th, nan=-np.inf)) & (np.asarray(z["inside"]) > 0)
    if not above.sum():
        return None
    gone = above & (np.asarray(z["region"]) < float(job.params.get("region_min") or 0))
    return float(gone.sum() / above.sum())


def fast_mode_warning(mode, what: str = "these micrographs") -> str:
    """The warning of MotionCtf's speed modes (and of a Polish of their movies): fast, not for the best map. Measured
    on beta-gal movies: box averaging gave
    a lower even / odd-frame FRC over 8-4 A than Fourier binning (0.0314 vs 0.0352)."""
    if mode not in ("laptop", "screen"):
        return ""
    how = "whole-frame motion only and real-space binning" if mode == "screen" else "real-space binning"
    return (f"speed mode {mode!r}: {what} were made with {how}, which keeps less high-resolution signal than the default "
            f"(Fourier binning{', patch motion' if mode == 'screen' else ''}) - fine for screening and a first look; for "
            f"the best map run Motion & CTF again with speed mode Default before Polish and the final refinement")


def acquisition_voltage(paths) -> tuple[float, str]:
    """The voltage (kV) an acquisition file beside the first movies states, and that file's name; (0, "") when none
    does. Read: SerialEM's MOVIE.mdoc / STEM.mdoc ("Voltage = 300") and EPU's STEM.xml (AccelerationVoltage in volts;
    EPU names a movie STEM_fractions / STEM_EER). Never guessed from anything else."""
    import re
    for path in list(paths)[:3]:
        path = str(path)
        stem = os.path.splitext(path)[0]
        if stem.endswith(".tif"):                     # (.tif.gz, .mrc.bz2 ...)
            stem = os.path.splitext(stem)[0]
        base = re.sub(r"_(fractions|EER|Fractions)$", "", stem)
        for f in (path + ".mdoc", stem + ".mdoc", base + ".xml"):
            try:
                if not os.path.isfile(f) or os.path.getsize(f) > 4_000_000:
                    continue
                with open(f, encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            m = re.search(r"^\s*Voltage\s*=\s*([0-9.]+)", text, re.M) if f.endswith(".mdoc") else re.search(
                r"AccelerationVoltage</[^>]*Key>\s*<[^>]*Value[^>]*>\s*([0-9.eE+]+)", text)
            if m:
                v = float(m.group(1))
                return (v / 1000.0 if v > 2000 else v), os.path.basename(f)
    return 0.0, ""


def optics_note(project: Project, job: Job) -> str:
    """The warning of a MotionCtf made without kv or cs_mm (jobs._mark_assumed_optics): the defaults were used, and the
    voltage an acquisition file beside the movies states, when one does."""
    p = job.params or {}
    if not p.get("optics_assumed"):
        return ""
    kv, cs = float(p.get("kv") or 0), float(p.get("cs_mm") or 0)
    try:
        movies = project.movies(project.job(p.get("movies") or job.inputs[0]))["path"].tolist()
    except Exception:                                 # noqa: BLE001 - no file read: the general sentence
        movies = []
    meta, name = acquisition_voltage(movies)
    if meta and abs(meta - kv) > 0.5:
        return (f"No voltage or spherical aberration was given, so the CTF was fitted at {kv:g} kV and Cs {cs:g} mm, "
                f"but {name} states {meta:g} kV: run Motion & CTF again with kv {meta:g} and the microscope's cs_mm.")
    return (f"No voltage or spherical aberration was given, so the CTF was fitted at {kv:g} kV and Cs {cs:g} mm: if "
            f"the microscope differs, run Motion & CTF again with its kv and cs_mm.")


def _movie_summary(project: Project, job: Job, status: str) -> dict:
    """The numbers of a MotionCtf / Pick / Extract job so far (finished: also re-centring report and exports)."""
    if job.type == "MotionCtf":
        summ = project.micrograph_stats(job)
        hint = stain_hint(project, job, summ)
        if hint:
            summ["warnings"] = summ.get("warnings", []) + [hint]
        fast = fast_mode_warning(job.params.get("mode"))
        if fast:
            summ["warnings"] = summ.get("warnings", []) + [fast]
        try:                                          # (a check's record never fails a job)
            if w := optics_note(project, job):
                summ["warnings"] = summ.get("warnings", []) + [w]
        except Exception:                             # noqa: BLE001
            pass
        try:                                          # (a check's record never fails a job)
            if w := apix_check(project, job):
                summ["warnings"] = summ.get("warnings", []) + [w]
        except Exception:                             # noqa: BLE001
            pass
        try:                                          # (a check's record never fails a job)
            dc = dose_check(project, job)
            if dc:
                summ["dose_check"] = {k: v for k, v in dc.items() if k != "warning"}
                if dc.get("warning"):
                    summ["warnings"] = summ.get("warnings", []) + [dc["warning"]]
        except Exception:                             # noqa: BLE001
            pass
        gd, warn = gain_defects_summary(job)
        if gd:
            summ["gain_defects"] = gd
        if warn:
            summ["warnings"] = summ.get("warnings", []) + [warn]
        try:                                          # (a check's record never fails a job)
            fp, warn = fixed_pattern_summary(job)
            if fp:
                summ["fixed_pattern"] = fp
            if warn:
                summ["warnings"] = summ.get("warnings", []) + [warn]
            if job.params.get("gain") == ge.ESTIMATE and not job.params.get("refit_from"):   # (a refit: its source's)
                est, warns = ge.summary(project, job)
                if est:
                    summ["gain_estimated"] = est
                summ["warnings"] = summ.get("warnings", []) + warns
        except Exception as e:                        # noqa: BLE001
            print(f"[{job.name}] fixed-pattern / gain estimate summary: {e!r}")
        try:                                          # gain "none" (a quick run): said, so that no fixed-pattern verdict
            from .ctfrefit import motion_source       # reads as absent, not as "corrected" (a refit: its source's gain)
            if ge.gain_off(motion_source(project, job).params.get("gain")):
                summ["gain_off"] = True
                summ["gain_note"] = ("gain turned off (gain \"none\"): no gain applied, no orientation search, no "
                                     "fixed-pattern check and no gain defect report - whether the movies carry a "
                                     "detector pattern was not measured")
        except Exception:                             # noqa: BLE001
            pass
        ur = job.params.get("unreadable")             # movies a run skipped that still have no micrograph
        if ur and not job.params.get("refit_from"):   # (_note_unreadable): said in the summary, not only in the run log -
            names = sorted(ur)                        # a job that made 2 of 6 micrographs ended "finished" without a word
            summ["skipped_movies"] = len(names)
            summ["warnings"] = summ.get("warnings", []) + [
                f"{len(names)} movie{'s' * (len(names) > 1)} skipped, no micrograph made ({', '.join(names[:3])}"
                f"{', ...' if len(names) > 3 else ''}): unreadable, or with fewer frames than the job's first movie - "
                "the run log has each reason (\"skipped ...\")"]
        if job.params.get("refit_from"):              # a CTF refit: its source and how far the defocus moved
            from .ctfrefit import compare
            try:
                summ.update(compare(project, job))
            except Exception as e:                    # noqa: BLE001 - numbers for the page, never a failure
                print(f"[{job.name}] refit comparison: {e!r}")
    elif job.type == "Pick":
        t = project.pick_table(job)
        summ = dict(micrographs=len(t), candidates=int(t["n_candidates"].sum()), picks=int(t["n_kept"].sum()),
                    picks_per_micrograph=round(float(t["n_kept"].mean()), 1) if len(t) else 0)
        n_noise, warn = noise_picks_warning(job)
        if n_noise:
            summ["noise_pick_micrographs"] = n_noise
            summ["warnings"] = summ.get("warnings", []) + [warn]
        if job.params.get("region_filter") and is_stain(project, job):
            summ["warnings"] = summ.get("warnings", []) + ["the region filter was trained on cryo-EM micrographs only: on negative stain it may drop "
                                "good particles (it does not know stain or carbon) - compare with a Pick job without it"]
    elif job.type == "Extract":
        with project._db() as c:
            n, k = c.execute("SELECT SUM(n), COUNT(*) FROM chunks WHERE job_id=?", (job.id,)).fetchone()
        p = job.params
        try:
            raw = src_box_of(project, job)
        except (KeyError, ValueError, TypeError):    # imported particles: no micrographs of their own
            raw = p["box"]
        summ = dict(micrographs=k, particles=int(n or 0), raw_box=raw, box=p["box"], apix=round(p["out_apix"], 4),
                    box_a=p["box_a_used"], dtype=p["dtype"])
        if p.get("picks") not in (None, "") and not p.get("recenter"):   # micrographs its picks job kept none on:
            try:                                                         # not read, no chunk (_takes "no_picks";
                pkid = int(str(p["picks"]).partition(":")[0])            # the ones the limits left out are theirs)
                from .miclimits import left_out as _left_stems
                lim = set(_left_stems(job))
                with project._db() as c:
                    rows = c.execute("SELECT v.stem FROM picks p JOIN movies v ON v.id = p.movie_id WHERE p.job_id=? "
                                     "AND p.n_kept=0 AND p.movie_id NOT IN (SELECT movie_id FROM chunks WHERE job_id=?)",
                                     (pkid, job.id)).fetchall()
                nn = sum(str(r[0]) not in lim for r in rows)
                if nn:
                    summ["no_picks"] = int(nn)
            except (ValueError, TypeError):
                pass
        if p.get("select"):
            summ["selection"] = project.job(p["select"]).name
        if p.get("recenter"):
            summ["recentred_on"] = project.job(p["recenter"]).name
        mcj = project.job(p["micrographs"]) if p.get("micrographs") is not None else None
        part = particle_size(project, job)
        if part > 0 and p["box_a_used"] < 1.5 * part:   # beta-gal: 212 A box for 173 A, 3.03 A; 283 A box: 2.95 A
            summ["warnings"] = [f"raw box {raw} px ({p['box_a_used']:.0f} A) is under 1.5 x the particle ({part:.0f} A): "
                                f"the CTF-spread high-resolution signal is cut off; extract with a larger raw box (0: "
                                f"automatic) for 3D"]
        # a typed box is rounded to the nearest FFT-friendly size (nice_box: 2^a 3^b 5^c, 3^b <= 9): say so, a raw box
        # of 432 px asked for became 450 without notice
        asked = [(nm, int(p.get(key) or 0), got) for nm, key, got in (("raw box", "raw_box", raw), ("box", "box_px", p["box"]))]
        changed = [f"{nm} {a} px -> {g} px" for nm, a, g in asked if a and g and a != g]
        if changed:
            summ.setdefault("warnings", []).append("the box size asked for was changed (rounded to the nearest FFT-"
                                                   "friendly size, a saved box at most the raw box): " + ", ".join(changed))
        if mcj is not None and mcj.params.get("patch_ctf", "off") in ("auto", "apply") and k:
            try:                                     # micrographs whose particles got a local-defocus plane: from
                sr = steep_record(project, job, mcj)  # the particle table, not from the verdict
                summ["local_defocus_micrographs"] = sr["planed"]
                if sr["verdict"] is not None:
                    summ["tilted_collection"] = sr["verdict"]
                if sr["warning"]:
                    summ["steep_planes_warning"] = sr["warning"]
                    summ.setdefault("warnings", []).append(sr["warning"])
            except Exception as e:                    # noqa: BLE001 - a summary never fails a job
                print(f"[{job.name}] local-defocus count: {e!r}")
        if p.get("recenter") and status == "finished":
            try:
                summ.update(recenter_report(project, job))
            except Exception as e:                    # a figure never fails a job
                print(f"[{job.name}] re-centring report: {e!r}")
        if job.params.get("export") and status == "finished":
            from .export import export
            for fmt in job.params["export"]:
                summ[f"export_{fmt}"] = project.rel(export(project, job, fmt))
    else:
        summ = {}
    return summ


DOSE_HIGH = 1.5          # dose_mismatch: the movies recorded more than this x the total dose given, or less than
DOSE_LOW = 1 / 3.0       # this x it. A detector cannot count more electrons than arrived (the tutorial's 24-frame
#                          movies: 34.6 counts/A^2 for the 30.6 given, 1.13 x; the same field's 49-frame originals run
#                          with that dose_total: 70.7, 2.3 x - nothing said so); thick ice, an energy filter and
#                          coincidence loss take electrons away, so the low side is wide
COUNTING_MAX = 8.0       # ... judged only where the counts can be electrons: at most this many per movie pixel and
#                          frame (counting detectors record ~0.5 - 2; integrating ones tens to thousands of units)


def dose_mismatch(exposures, frames, movie_apix: float, dose_total: float) -> dict | None:
    """The total dose given (dose_total, e/A^2) against what the movies recorded (each micrograph's counts per A^2,
    Stats exposure_e_a2; frames per movie): {measured_e_a2, given_e_a2, ratio, per_pixel_frame[, warning]}, or None
    where the counts cannot be read as electrons (no values, no dose given, more than COUNTING_MAX counts per movie
    pixel and frame: an integrating detector, a gain reference not normalised to 1)."""
    e = np.asarray([x for x in exposures if x is not None and np.isfinite(x) and x > 0], np.float64)
    f = np.asarray([x for x in frames if x], np.float64)
    if not len(e) or not len(f) or not dose_total or dose_total <= 0 or not movie_apix:
        return None
    meas = float(np.median(e))
    per = meas * float(movie_apix) ** 2 / float(np.median(f))
    if per > COUNTING_MAX:
        return None
    ratio = meas / float(dose_total)
    out = dict(measured_e_a2=round(meas, 2), given_e_a2=round(float(dose_total), 2), ratio=round(ratio, 3),
               per_pixel_frame=round(per, 3))
    if ratio > DOSE_HIGH or ratio < DOSE_LOW:
        out["warning"] = (
            f"the movies recorded {meas:.1f} counts/Å² (median; {per:.2f} per pixel and frame), {ratio:.1f} x the total "
            f"dose given ({float(dose_total):g} e/Å², dose_total). If the detector counts electrons and the gain "
            f"reference is normalised, " + ("more electrons were recorded than that dose holds: " if ratio > 1 else
                                            "far fewer electrons were recorded than that dose holds: ")
            + "check dose_total (dose weighting and the exposure in the report use it) and the pixel size")
    return out


def dose_check(project: Project, job: Job) -> dict | None:
    """dose_mismatch of a MotionCtf job's micrographs so far (catalog meta of its first 500); None for negative stain,
    micrographs imported without movies, single images and jobs whose exposure is per the micrograph's pixel
    (exposure_model before 2)."""
    p = job.params
    if p.get("stain") or p.get("from_micrographs") or p.get("imported") or int(p.get("exposure_model") or 1) < 2:
        return None
    with project._db() as c:
        rows = c.execute("SELECT meta FROM micrographs WHERE job_id=? LIMIT 500", (job.id,)).fetchall()
    meta = [json.loads(r[0] or "{}") or {} for r in rows]
    frames = [int(m.get("frames") or 0) for m in meta]
    if not frames or float(np.median(frames)) <= 1:
        return None
    return dose_mismatch([m.get("exposure_e_a2") for m in meta], frames, float(p.get("apix") or 0),
                         float(p.get("dose_total") or 0))


APIX_TOL = 0.05          # apix_mismatch: the pixel size given and the movies' MRC header disagree by more than this
#                          fraction (headers round to 4 digits; a 0.83 / 0.832 pair is the same pixel)
_header_apix: dict = {}  # (project root, MotionCtf job id) -> its first movie's header pixel size (0: none credible)


def apix_mismatch(header_apix: float, apix: float, bin_: float) -> str | None:
    """The pixel size given (apix: the movie's pixel, super-resolution with bin 2) against the one an MRC movie's
    header records: a warning, or None where they agree or the header holds none (0, or 1.0: what a writer that
    knows no pixel size puts there). A disagreement is warned about, not refused: a header can be wrong."""
    h, a, b = float(header_apix or 0), float(apix or 0), float(bin_ or 1)
    if not (0.2 <= h <= 20.0) or abs(h - 1.0) < 1e-4 or not a > 0 or abs(a / h - 1) <= APIX_TOL:
        return None
    r = a / h
    if abs(r - 0.5) <= APIX_TOL and b >= 2:      # (super-resolution movies whose header holds the physical pixel)
        return None
    why = (f"apix {a:g} A is twice the {h:g} A the movies' header records: super-resolution movies take their own "
           f"pixel size (apix {h:g}) and bin 2, which gives {2 * h:.4g} A micrographs - with apix {a:g} and bin "
           f"{b:g} every distance, the CTF and the resolution are off by 2" if abs(r - 2) <= 2 * APIX_TOL else
           f"apix {a:g} A is half the {h:g} A the movies' header records: apix is the pixel size of the movies as "
           f"they are on disk (super-resolution pixels only when the movies are super-resolution)"
           if abs(r - 0.5) <= APIX_TOL else
           f"apix {a:g} A differs from the {h:g} A the movies' header records ({r:.2f} x)")
    return why + ": check the pixel size (micrographs, CTF fits and every map take it)"


def apix_check(project: Project, job: Job) -> str | None:
    """apix_mismatch of a MotionCtf job against its first movie's MRC header (read once per job; TIFF / EER
    movies record no pixel size). None for micrographs imported without movies."""
    p = job.params
    if p.get("from_micrographs") or p.get("imported"):
        return None
    key = (project.root, job.id)
    if key not in _header_apix:
        with project._db() as c:
            r = c.execute("SELECT v.path FROM micrographs m JOIN movies v ON v.id = m.movie_id WHERE m.job_id=? "
                          "ORDER BY m.movie_id LIMIT 1", (job.id,)).fetchone()
        if r is None:
            return None                         # (no micrograph yet: asked again with the next summary)
        path = project.abs(r[0])
        h = 0.0
        if path.lower().endswith((".mrc", ".mrcs")):
            from .jobview import _header
            hd = _header(path)
            if not hd:
                return None                     # (not readable now: asked again with the next summary)
            h = float(hd.get("apix") or 0)
        _header_apix[key] = h
    return apix_mismatch(_header_apix[key], float(p.get("apix") or 0), float(p.get("bin") or 1))


def stain_hint(project: Project, job: Job, summ: dict) -> str:
    """A note when a MotionCtf job not marked as negative stain looks like stain: single images (or a few frames) at a
    large pixel (>= 1.8 A) whose CTF fits reach no better than 8 A (stain shows few Thon rings; cryo-EM micrographs
    reach 3-6 A). "" otherwise, and for stain jobs."""
    p = job.params
    if p.get("stain") or p.get("imported") or not summ.get("micrographs"):
        return ""
    with project._db() as c:
        rows = c.execute("SELECT meta FROM micrographs WHERE job_id=? LIMIT 200", (job.id,)).fetchall()
    frames = [int((json.loads(r[0] or "{}") or {}).get("frames") or 0) for r in rows]
    few = bool(frames) and float(np.median(frames)) <= 4
    fit = (summ.get("ctf_fit_res_a") or {}).get("median")
    apix = float(p.get("apix", 1.0)) * float(p.get("bin", 1.0))
    if few and apix >= 1.8 and (fit is None or fit >= 8.0):      # NF155 (EMPIAR-11400): 3.31 A, fits 10 A
        return (f"these look like negative-stain micrographs ({'single images' if max(frames) <= 1 else 'a few frames'}, "
                f"{apix:.2f} A/px, CTF fit " + ("none" if fit is None else f"{fit:.0f} A") + "): if so, mark the job as "
                "negative stain (stain) and choose a CTF mode (ctf: flip or none) - the jobs after it then start from "
                "stain defaults (docs/guide-negative-stain.md)")
    return ""


def _refresh(project: Project, job: Job, done: int, of: int, live: bool = False):
    """While a run goes: the job's summary.json (numbers so far + progress) and overview.png, so its folder shows how
    the data look before the end. live: a live job's progress in the user's terms (live_counts: done of what its gate
    passes, made, left out and why - "260 of 260" said nothing of the 145 micrographs its Curate job left out)."""
    try:
        summ = _movie_summary(project, job, "running")
        prog = dict(movies_done=done, movies_to_do=of)
        if live:
            c = live_counts(project, job)
            if c is not None:
                prog = dict(movies_done=c["done"], movies_to_do=c["passed"], made=c["made"], gate=c["gate"],
                            left_out=c["left_out"], text=c["text"])
        project.write_summary(job, dict(summ, **_kept_keys(project, job), progress=prog))
        overview(project, job)
    except Exception as e:                            # a figure never fails a job
        print(f"[{job.name}] progress refresh: {e!r}")


def recenter_report(project: Project, job) -> dict:
    """A re-centred extraction: how far each particle's box moved from its pick (dx_a, dy_a: aligned centre - pick).
    recenter_shifts.png (magnitudes, 2D distribution, median per micrograph) and the numbers for the summary. A
    systematic mean shift means the picker is off-centre for this particle; a long tail, picks on the particle's edge
    or on neighbours (duplicates merge)."""
    from .plots_preprocess import shifts_figure
    job = project.job(job)
    t = project.table(job, "particles").read(["dx_a", "dy_a"])
    d = np.stack([t["dx_a"], t["dy_a"]], 1).astype(np.float64)
    r = np.linalg.norm(d, axis=1)
    stems = project.movies().set_index("id")["stem"]
    per = pd.DataFrame(dict(movie=t["movie"], r=r)).groupby("movie")["r"].median()
    out = dict(recenter_shift_median_a=round(float(np.median(r)), 2), recenter_shift_p95_a=round(float(np.percentile(r, 95)), 2),
               recenter_shift_mean_a=[round(float(x), 2) for x in d.mean(0)], recenter_shift_max_a=round(float(r.max()), 1))
    shifts_figure(job.out("recenter_shifts.png"), d, per.to_numpy(),
                  f"{job.name} · {len(r):,} particles re-centred on {project.job(job.params['recenter']).name}",
                  project.job(job.params["picks"]).params.get("diameter_a"))
    pd.DataFrame(dict(stem=stems.loc[per.index].to_numpy(), median_shift_a=per.to_numpy())).to_csv(
        job.out("recenter_shifts.csv"), index=False, float_format="%.3g")
    return out


def overview(project: Project, job) -> str:
    """Every micrograph of a MotionCtf / Pick / Extract job at a glance: overview.png (per-micrograph values in
    processing order) and the numbers as micrographs.csv. Redrawn whenever the job finishes (also after new movies)."""
    from .plots_preprocess import overview_figure
    job = project.job(job)
    if job.type == "MotionCtf":
        mi = project.micrographs(job)
        meta = [json.loads(m) if m else {} for m in mi["meta"]]
        df = pd.DataFrame(dict(stem=mi["stem"], defocus_a=(mi["defocus_u"] + mi["defocus_v"]) / 2,
                               astigmatism_a=(mi["defocus_u"] - mi["defocus_v"]).abs(), ctf_fit_a=mi["ctf_fit_res"],
                               drift_a=[m.get("motion_path_a", np.nan) for m in meta],
                               local_rms_a=[m.get("local_rms_a", np.nan) for m in meta],
                               ctf_score=[m.get("ctf_score", np.nan) for m in meta]))
        df = df.astype({c: float for c in df.columns if c != "stem"})
        panels = [("Defocus", "Å", df.defocus_a), ("Astigmatism", "Å", df.astigmatism_a),
                  ("CTF fit resolution", "Å", df.ctf_fit_a), ("Total drift", "Å", df.drift_a),
                  ("Local motion (rms)", "Å", df.local_rms_a), ("CTF fit score", "", df.ctf_score)]
        if ctf_mode(job.params) == "none":           # no CTF fitted: its panels say nothing
            panels = [q for q in panels if q[0] in ("Total drift", "Local motion (rms)")]
        panels = [q for q in panels if np.isfinite(q[2].to_numpy(float)).any()]   # single images: no drift
        num = lambda k: np.array([np.nan if m.get(k) is None else m[k] for m in meta], float)
        phase = num("phase_shift_deg")
        if ctf_mode(job.params) != "none" and np.isfinite(phase).any():
            df["phase_shift_deg"] = phase
            if np.any(np.isfinite(phase) & (phase != 0)):
                panels.append(("Phase shift", "°", df.phase_shift_deg))
        ice = pp.relative_thickness(num("exposure_e_a2"), job.params.get("ice_mfp_a", pp.ICE_MFP_A))
        ring = num("ice_ring")
        if np.isfinite(ice).any() or np.isfinite(ring).any():      # (micrographs fitted before ice was measured: none)
            df["ice_a"], df["ice_ring"] = ice, ring
            panels += [("Ice thickness (above the thinnest)", "Å", df.ice_a), ("Water ring (3.7 Å)", "%", df.ice_ring)]
    elif job.type == "Pick":
        t = project.pick_table(job)
        df = pd.DataFrame(dict(stem=t["stem"], candidates=t["n_candidates"], picks=t["n_kept"], threshold=t["threshold"]))
        panels = [("Picks per micrograph", "picks", df.picks), ("Candidates per micrograph", "candidates",
                                                                  df.candidates), ("Score threshold", "", df.threshold)]
    else:
        with project._db() as c:
            ch = pd.read_sql("SELECT c.movie_id, c.n, v.stem FROM chunks c JOIN movies v ON v.id = c.movie_id "
                             "WHERE c.job_id=? ORDER BY c.movie_id", c, params=(job.id,))
        df = pd.DataFrame(dict(stem=ch["stem"], particles=ch["n"]))
        panels = [("Particles per micrograph", "particles", df.particles)]
    if not len(df) or not panels:
        return ""
    df.to_csv(job.out("micrographs.csv"), index=False, float_format="%.4g")
    path = job.out("overview.png")
    overview_figure(path, panels, f"{job.type}: all micrographs", f"{job.name} · {len(df):,} micrographs")
    return path


_WORKER_SHM: list = []      # Windows: (block, offset of its ack byte) a worker keeps open until the parent opened it
_WIN_HANDLES = sys.platform == "win32"      # a named mapping lives only while some process has a handle open (Windows)


def _drop_acked():
    """Close the worker's handles of blocks the parent has opened (it set their ack byte, _open_decoded)."""
    keep = []
    for shm, at in _WORKER_SHM:
        try:
            acked = shm.buf[at] != 0
        except (TypeError, ValueError, IndexError):     # (closed already)
            acked = True
        if acked:
            try:
                shm.close()
            except Exception:                            # noqa: BLE001 - the handle goes with the worker anyway
                pass
        else:
            keep.append((shm, at))
    _WORKER_SHM[:] = keep


# modules whose exceptions mean "this file could not be decoded" (a damaged or cut movie), not a bug in the reading code
_DECODER_MODULES = ("imagecodecs", "tifffile", "zlib", "lzma", "bz2", "gzip", "zstandard", "mrcfile", "lzw")


def _unreadable(e: BaseException) -> OSError | None:
    """A movie-reading worker's error as an OSError the parent skips the movie on, or None: raise e as it is.

    Converted: an error the parent could not receive (it does not pickle back: imagecodecs.ImcdError, a corrupt LZW
    strip of a TIFF - 'attribute lookup ImcdError on imagecodecs failed' made the pool report a PicklingError and one
    damaged movie failed the whole MotionCtf job, "reading movies failed"), and a decoder's own error class (a module
    of _DECODER_MODULES), and an IndexError / KeyError / struct.error raised inside such a module. Left as they are: OSError / ValueError / EOFError that pickle (the parent skips them already),
    builtin programming errors (TypeError, KeyError, AttributeError, ...: a bug must fail the job, not skip every
    movie), MemoryError and interrupts."""
    import pickle
    if not isinstance(e, Exception) or isinstance(e, MemoryError):
        return None
    try:
        pickle.loads(pickle.dumps(e))
    except Exception:                                # noqa: BLE001 - it cannot reach the parent as it is
        return OSError(f"cannot decode it ({type(e).__name__}: {e})")
    mod = (type(e).__module__ or "").split(".")[0].lstrip("_")
    if mod in _DECODER_MODULES and not isinstance(e, (OSError, ValueError, EOFError)):
        return OSError(f"cannot decode it ({type(e).__name__}: {e})")
    import struct
    if isinstance(e, (LookupError, struct.error)):    # an index / offset error raised inside a decoder on a damaged
        tb = e.__traceback__                         # file (tifffile on a TIFF whose page table was cut: IndexError
        while tb is not None and tb.tb_next is not None:     # 'list index out of range', E2 panel); the
            tb = tb.tb_next                          # same error class raised by our own code still propagates
        where = (tb.tb_frame.f_globals.get("__name__") or "") if tb is not None else ""
        if where.split(".")[0].lstrip("_") in _DECODER_MODULES:
            return OSError(f"cannot decode it ({type(e).__name__} in {where}: {e})")
    return None


def _decode_shm(path: str, eer_grouping: int = 40, eer_upsampling: int = 1, raw=None, movie_read=None):
    """Decode a movie in a worker process straight into shared memory: (name, shape, dtype). TIFF decoding is
    Python-heavy (tifffile iterates over strips; threads per movie: pp.tiff_workers); in another process it does not
    compete with the GPU loop. EER: the MotionCtf job's fractions (pp.eer_args). raw = (name, size): the file's bytes,
    read by the caller's disk reader into that shared block (movieio: a spinning disk read one file at a time) -
    decoded from there, the same frames; without it this process reads the file itself (movie_read: decided by the
    caller)."""
    from multiprocessing import shared_memory
    from . import pathmap
    if raw is None:                                  # (a project made on WSL opened on Windows, or the reverse)
        path = pathmap.located(path, "movie")
    extra = 1 if _WIN_HANDLES else 0                 # (Windows: one byte after the frames, the parent's ack)
    if _WIN_HANDLES:
        _drop_acked()
    shm = out = None
    from . import movieio

    def alloc(shape, dt):
        nonlocal shm, out
        if shm is not None:                      # (a compact decode met a count above 255: movieio.tiff_into)
            out = None
            _release(shm)
        shm = movieio.new_shared(int(np.prod(shape)) * dt.itemsize + extra, owner=os.getppid())
        out = np.ndarray(shape, dt, buffer=shm.buf)
        return out
    try:
        if raw is not None:
            blk = shared_memory.SharedMemory(name=raw[0])
            try:
                view = blk.buf[:int(raw[1])]
                try:
                    a = movieio.decode(path, view, eer_grouping, eer_upsampling, alloc=alloc)
                finally:
                    view.release()
                if out is None:                      # (EER / MRC: decoded to an array of their own)
                    alloc(a.shape, a.dtype)
                    out[...] = a
                del a
            finally:
                try:
                    blk.close()                      # (the caller unlinks it)
                except BufferError:
                    pass
        elif path.lower().endswith((".tif", ".tiff")):
            import tifffile
            with tifffile.TiffFile(path) as tf:
                movieio.tiff_into(tf, alloc, pp.tiff_workers(tf))    # (counts that fit: uint8, half the memory)
            pp.drop_cache(path)                      # read once: its pages out of the page cache (read_movie too)
        else:
            a = pp.read_movie(path, eer_grouping, eer_upsampling, movie_read="parallel")
            alloc(a.shape, a.dtype)
            out[...] = a
    except BaseException as e:                   # e.g. a truncated movie: its block goes too (it stayed in /dev/shm
        out = None                               # until the job's process ended, a movie's size each)
        if shm is not None:
            _release(shm)
        unreadable = _unreadable(e)
        if unreadable is not None:
            raise unreadable from None
        raise
    res = (shm.name, out.shape, out.dtype.str)
    nbytes = out.nbytes
    del out
    if _WIN_HANDLES:
        # On Windows a named mapping is destroyed when its last handle closes, and the parent opens it some time after this
        # returns (the reader keeps two movies decoding ahead, so this worker may finish the next one first). The handle stays
        # open until the parent says it has its own: the ack byte after the frames (_open_decoded). Finishing another decode
        # is no such sign. Handles the parent never acknowledges (a run that stopped) close when the worker ends.
        shm.buf[nbytes] = 0
        _WORKER_SHM.append((shm, nbytes))
        _drop_acked()
    else:
        shm.close()
    return res


def _open_decoded(name: str, shape, dt: str):
    """The parent's side of _decode_shm: (block, frames). On Windows it then sets the ack byte after the frames, which tells the
    worker that its own handle may close (the mapping now lives on this process's handle)."""
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(name=name)
    a = None
    try:
        a = np.ndarray(shape, np.dtype(dt), buffer=shm.buf)
        if _WIN_HANDLES:
            shm.buf[a.nbytes] = 1
    except BaseException:
        a = None
        shm.close()
        raise
    return shm, a


def _noop():
    return None


def _free_decoded(fut):
    """A done callback: the shared block of a decode nobody will take freed."""
    if not fut.cancelled() and fut.exception() is None:
        _release_name(fut.result()[0])


def _die_with_parent():
    """A decode worker ends when its job's process does (Linux: PR_SET_PDEATHSIG; elsewhere a thread that waits for the
    parent): killed for memory, the job's workers lived on, holding their memory (a fault replay: three
    orphans of 350 MB each; Windows: every worker of a job that was stopped)."""
    import sys
    if not sys.platform.startswith("linux"):
        import multiprocessing as mp
        from multiprocessing.connection import wait
        parent = mp.parent_process()
        if parent is not None:
            def watch():
                wait([parent.sentinel])              # (a process handle on Windows, a pipe's end on macOS)
                os._exit(1)
            threading.Thread(target=watch, name="parent-watch", daemon=True).start()
        return
    try:
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGKILL))     # PR_SET_PDEATHSIG
        if os.getppid() == 1:                        # (the parent already gone)
            os._exit(1)
    except (OSError, AttributeError):
        pass


def _decode_pool(n: int):
    """Worker processes for movie decoding (spawn: no CUDA or thread state is inherited). Spawned workers would
    import the caller's main script again (running a script without a __main__ guard a second time, or failing
    for stdin / python -c); they only need this module, so the script is hidden from them while they start, and
    they are all started here."""
    import multiprocessing as mp
    import sys
    from concurrent.futures import ProcessPoolExecutor
    main = sys.modules["__main__"]
    f = getattr(main, "__file__", None)
    hide = f is not None
    if hide:
        del main.__file__
    try:
        pool = ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=_die_with_parent)
        for fu in [pool.submit(_noop) for _ in range(n)]:
            fu.result()
    finally:
        if hide:
            main.__file__ = f
    return pool


POOL_IDLE_S = 60.0          # a live chain's decode workers kept between passes are ended after this long without a movie


class _KeptPool:
    """A live chain's movie-decoding worker processes kept from one pass to the next (_live_loop -> _run, through
    _kept: the passes are calls of _run on this thread). A pass that started its own and ended them would, with movies
    arriving one at a time, spend 1.2 - 1.4 s to start two spawned workers and 0.5 s to end them around every movie,
    and ~5 s of CPU for their imports (measured, 1024 px test movies fed every 6 s: 2.1 s a pass outside the movies).
    The decode is the same function in the same kind of process: the micrographs are bit-identical. Kept only after a
    pass that ended clean with every decode taken (take / give), never in a small memory limit or after an
    out-of-memory kill (_read_depth's one-worker mode: as before, nothing held between passes), and ended after
    POOL_IDLE_S without a pass (close); the chain's host-memory reservation counts its workers for the whole run
    (chain_peak_bytes)."""

    def __init__(self):
        self.pool, self.n, self.used = None, 0, 0.0

    def take(self, n: int):
        """A working pool of n workers: the kept one, else a new one. The caller owns it until it gives it back."""
        pool, self.pool = self.pool, None
        if pool is not None and self.n == n:
            try:
                pool.submit(_noop).result()
                return pool
            except Exception:                        # noqa: BLE001 - broken or shut down meanwhile: a new one
                pass
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        return _decode_pool(n)

    def give(self, pool, n: int):
        self.pool, self.n, self.used = pool, n, time.time()

    def close(self, idle_s: float = 0.0, wait: bool = True):
        if self.pool is not None and time.time() - self.used >= idle_s:
            pool, self.pool = self.pool, None
            pool.shutdown(wait=wait, cancel_futures=True)


_kept = threading.local()   # .pool: the _KeptPool of the live chain whose passes run on this thread (_live), else unset


def run(project: Project, jobs: list[Job], movie_ids=None, log=print, stop: threading.Event | None = None,
        progress=None, finish_jobs: bool = True) -> dict:
    """A movie chain over its movies; beside a running input (followed: a Pick on a MotionCtf that runs in another
    process, an Extract on a running Pick) it follows that input (_follow)."""
    jobs = [project.job(j) for j in jobs]
    live = movie_ids is None and any(j.params.get("live") for j in jobs)
    up = followed(project, jobs) if movie_ids is None and not live else None
    figure_run(jobs)                                      # (what was kept for their figures before: dropped)
    try:
        with run_log(jobs, log, "movies " + " -> ".join(j.type for j in jobs) + (f" beside {up.name}" if up else "")
                     + (" (live: runs until the session ends it)" if live else "")) as lg, \
                _chain_reserved(project, jobs, lg):
            if live:
                out = _live(project, jobs, lg, stop, progress)
            elif up is not None:
                out = _follow(project, jobs, up, lg, stop, progress, finish_jobs)
            else:
                out = _run(project, jobs, movie_ids, lg, stop, progress, finish_jobs)
                if not finish_jobs:                       # (a cluster part: finish runs in one part only)
                    for j in jobs:
                        if j.type == "MotionCtf":
                            _flush_check(project, project.job(j.id))
            lg(f"{out}")
            return out
    finally:                                              # (a run that failed, or a part that never finishes its
        end_figure_run(jobs)                              # job: what was kept for the closing figures)


CHAIN_BASE_GB = 4.0         # a movie chain's own memory beside its decoded movies (runtime, GPU context, sums, the
                            # writer's queue): measured 3.0 - 3.4 GB anon while it runs, 4.1 - 5.3 GB through a live gain
                            # re-estimate and its remakes (K2 movies, replay 12; at 2.5 GB the
                            # reservation fell 2 GB short and 2D sized its store into the difference)
CHAIN_WORKER_GB = 0.4       # each decode worker process (measured 0.35 - 0.47 GB)
CHAIN_TIGHT_SHARE = 0.35    # a chain whose usual read-ahead would hold more than this share of the host memory (its
                            # limit) decodes one movie ahead with one worker (_read_depth): replay 10,
                            # a 10 GB limit, five K2 movies decoded at once (5.7 GB) beside the chain's own 2.8 GB
_movie_size: dict = {}      # MotionCtf job id -> bytes of one decoded movie (_movie_bytes)


def _movie_bytes(project: Project, mc: Job) -> float:
    """Bytes of one decoded movie of the MotionCtf job, from its first movie's header (a TIFF of counts that fit
    0 - 255, judged on its first, middle and last frame: one byte a pixel, movieio.tiff_into); 0 when it cannot be
    told."""
    if mc.id in _movie_size:
        return _movie_size[mc.id]
    one = 0.0
    try:
        mv = project.movies(project.ancestor(mc, "Import"))
        p = str(mv["path"].iloc[0]) if len(mv) else None
        if p and p.lower().endswith((".tif", ".tiff")):
            import tifffile
            with tifffile.TiffFile(p) as tf:
                ser = tf.series[0]
                dt = np.dtype(ser.dtype)
                size = dt.itemsize
                if dt.kind in "ui" and size >= 2 and len(ser.shape) == 3:
                    n = int(ser.shape[0])                # (first, middle and last frame: one alone judged a movie
                    look = [tf.pages[i].asarray() for i in sorted({0, n // 2, n - 1})]   # whose later counts
                    if all(f.max() <= 255 and f.min() >= 0 for f in look):              # do not fit)
                        size = 1
                one = float(np.prod(ser.shape)) * size
        elif p and p.lower().endswith((".mrc", ".mrcs")):
            import mrcfile
            with mrcfile.open(p, header_only=True, permissive=True) as m:
                h = m.header
                one = float(int(h.nx) * int(h.ny) * int(h.nz)) * 2
        elif p and p.lower().endswith(".eer"):    # the job's fractions (polish._decoded_bytes): a
            from .polish import _movie_bytes as decoded         # 414-frame Falcon 4i movie in 10 fractions is 0.17 GB,
            one = float(decoded(p, pp.eer_args(mc.params)))      # not the 1.2 GB assumed when unknown (a 24 GB limit
                                                                 # fell to one worker and nothing read ahead)
    except Exception:                                # noqa: BLE001 - an estimate only
        one = 0.0
    if one:
        _movie_size[mc.id] = one
    return one


RAW_AHEAD_GB = 2.0          # movie files read ahead of the decoders on a spinning disk (movieio.Fetching.read_ahead): at
RAW_AHEAD_SHARE = 0.05      # most this, and this share of the host memory free for jobs (hostmem.available); none in a
RAW_AHEAD_MOVIES = 32       # tight memory limit (_read_depth's reason). Emulated 150 MB/s disk, 24 K2 TIFFs (133 MB),
                            # GPU 0.5 s with a 3 s stall every 8th movie: 30.6 -> 26.3 s; steady GPU times the same (+-1 %)


def _raw_ahead_bytes(small: str = "") -> float:
    """Bytes of movie files a sequential reader may hold read ahead of the decoders (0 in a tight memory limit)."""
    if small:
        return 0.0
    from . import hostmem
    try:
        free = float(hostmem.available())
    except Exception:                                # noqa: BLE001 - unknown: the cap alone
        free = 0.0
    return min(RAW_AHEAD_GB * 1e9, RAW_AHEAD_SHARE * free) if free > 0 else 0.0


def _read_depth(project: Project, jobs: list[Job]) -> tuple[int, int, str]:
    """(decode workers, movies decoded ahead, why smaller) of a single-GPU movie chain. The reader holds at once the
    movies decoding ahead, its queue's (one per worker) and the GPU loop's: 2 + 2 + 1 as a rule; 1 + 1 + 1 after an
    out-of-memory kill (oom_shrink) or when the rule's would take more than CHAIN_TIGHT_SHARE of the host memory."""
    mc = next((j for j in jobs if j.type == "MotionCtf"), None)
    workers = 1 if (mc is not None and mc.params.get("mode") in ("laptop", "screen")) else 2
    if mc is None:
        return workers, 2, ""
    if mc.params.get("oom_shrink"):
        return 1, 1, f"retry {int(mc.params['oom_shrink'])} after an out-of-memory kill"
    one = _movie_bytes(project, mc) or 1.2e9
    try:
        total = float(gpu._ram()[1])
    except Exception:                                # noqa: BLE001
        total = 0.0
    if total > 0 and CHAIN_BASE_GB * 1e9 + (2 + workers + 1) * one > CHAIN_TIGHT_SHARE * total:
        return 1, 1, f"{total / 1e9:.1f} GB of host memory (its limit)"
    return workers, 2, ""


EXTRACT_READ_THREADS = 8   # most micrograph reads at once in an Extract-only chain (NFS v4.2, 47 MB micrographs:
                           # 1 thread 0.36 s, 4 threads 0.12 s, 8 threads 0.08 s per micrograph; issue report)
EXTRACT_SIZE_SAMPLE = 200   # micrographs whose file sizes size the read-ahead (the largest of them)


def _extract_read_ahead(project: Project, jobs: list[Job], todo, n_dev: int = 1) -> tuple[int, int]:
    """(reading threads, micrographs queued ahead of the GPU loop) for a chain that is one Extract job (no MotionCtf
    to decode movies ahead): (0, 0) for other chains and for an extraction of selected particles (which micrographs
    hold one is known only once its picks are read: not read ahead). Threads: half the CPUs this process may use, 2
    to EXTRACT_READ_THREADS; 1 on a spinning disk (movieio.mode sequential). Every micrograph held at once - queued
    (the depth), read by the reader waiting to queue it, being cut on each GPU - is counted at twice the largest
    file of the first micrographs (a read holds the file and its copy) and stays within the chain's host-memory
    reservation beside its own memory (chain_peak_bytes - CHAIN_BASE_GB), its movie share and CHAIN_TIGHT_SHARE of
    the host memory available."""
    if len(jobs) != 1 or jobs[0].type != "Extract" or not todo:
        return 0, 0
    ej = jobs[0]
    if not ej.params.get("micrographs"):             # (no micrographs of its own to read: imported particles)
        return 0, 0
    if ej.params.get("select") and not ej.params.get("recenter"):
        return 0, 0
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 4
    threads = max(2, min(EXTRACT_READ_THREADS, cpus // 2))
    one = 0.0
    try:
        mj = project.job(ej.params["micrographs"])
        rows = project.micrographs(mj, [int(i) for i in todo[:EXTRACT_SIZE_SAMPLE]])
        paths = [project.abs(x) for x in rows["path"]]
        for f in paths:
            try:
                one = max(one, float(os.path.getsize(f)))
            except OSError:
                pass
        from . import movieio                        # a spinning disk (or CELERIS_MOVIE_READ sequential): one read at
        if paths and movieio.mode(paths[0]) == "sequential":     # a time, still ahead of the GPU loop (several at
            threads = 1                              # once seek)
    except Exception:                                # noqa: BLE001 - (recentred / imported: no file to size by)
        pass
    one = 2 * max(one, 5e7)
    workers, ahead, _ = _read_depth(project, jobs)
    budget = min((ahead + workers + 1) * 1.2e9,      # (chain_peak_bytes' movie share for a chain without MotionCtf)
                 chain_peak_bytes(project, jobs) - CHAIN_BASE_GB * 1e9)
    try:
        from . import hostmem
        budget = min(budget, CHAIN_TIGHT_SHARE * hostmem.available())
    except Exception:                                # noqa: BLE001 - the ledger never stops a run
        pass
    depth = min(2 * threads, int(budget // one) - n_dev - 1)
    return (threads, depth) if depth >= 1 else (0, 0)


def chain_peak_bytes(project: Project, jobs: list[Job]) -> float:
    """The host memory a movie chain is expected to hold at its peak: the largest its earlier runs reached (the
    queue's sampled peak, mem_peak_gb / oom_peak_gb, x 1.1), else CHAIN_BASE_GB + the movies its reader holds at once
    (_read_depth: ahead + one per worker + the GPU loop's) at one decoded movie's size (_movie_bytes), and its decode
    workers (CHAIN_WORKER_GB each)."""
    seen = [float(j.params.get(k) or 0) for j in jobs for k in ("mem_peak_gb", "oom_peak_gb")]
    if max(seen, default=0) > 0:
        return 1.1 * max(seen) * 1e9
    mc = next((j for j in jobs if j.type == "MotionCtf"), None)
    one = (_movie_bytes(project, mc) if mc is not None else 0.0) or 1.2e9
    workers, ahead, _ = _read_depth(project, jobs)
    return (CHAIN_BASE_GB + CHAIN_WORKER_GB * workers) * 1e9 + (ahead + workers + 1) * one


@contextmanager
def _chain_reserved(project: Project, jobs: list[Job], log=print):
    """A movie chain holds its expected peak in the host ledger (hostmem.reserve) for its whole run: 2D, ab initio and
    refinements size their memory around it (engine._host_available), instead of taking what the chain needs next
    and the kernel killing the chain (a fault replay in a 10 GB limit: the chain killed 4 times beside
    them)."""
    token = None
    if any(j.type in MOVIE_JOBS for j in jobs):
        try:
            from . import hostmem
            need = chain_peak_bytes(project, jobs)
            token = hostmem.reserve(need, "movie chain " + " -> ".join(j.name for j in jobs))
            if token:
                log(f"[memory] {need / 1e9:.1f} GB of host memory reserved for the movie chain (other jobs size around it)")
        except Exception:                            # noqa: BLE001 - the ledger never stops a run
            token = None
    try:
        yield
    finally:
        if token:
            from . import hostmem
            hostmem.release(token)


FOLLOW_POLL_S = 10.0        # a job beside a running input looks for its new micrographs this often
FOLLOW_DEAD_S = 120.0       # that input "running" without its process this long: it ended (as reap_stale finds)
SUMMARY_KEEP = ("follows", "follows_done", "follows_total", "follows_status", "resumed", "live")   # kept by _refresh /
                                                                                                   # finish
_FOLLOW_KEY = dict(TemplateMatch="micrographs", Pick="micrographs", DeepPick="micrographs", FilamentNet="micrographs", Extract="picks",
                   MotionCtf="refit_from")   # (MotionCtf: a CTF refit beside its running source, ctfrefit.py)


def producer_status(up: Job) -> str:
    """An ordinary follower must free its slot if the run it followed ended.
    A retry may need that very slot. A cooperative release is still the same run."""
    from .scheduler import job_status
    if up.status == "queued" and up.params.get("run_resumed_from") in ("failed", "cancelled"):
        return up.params["run_resumed_from"]
    return job_status(up)


def follow_state(project: Project, up: Job, dead_since):
    """Poll until the producer really ends. A release or requeue has no
    process to check, and never changes an ordinary follower's own status."""
    status = producer_status(up)
    if status in ("queued", "waiting", "suspended"):
        return "running", None
    if status == "running" and not project.is_running(up):
        dead_since = dead_since or time.time()
        return ("failed" if time.time() - dead_since > FOLLOW_DEAD_S else "running"), dead_since
    return status, None


def follow_source(up: Job, job: Job) -> Job | None:
    """Follow only a producer active at this run's start. Retained rows from
    an earlier stop or failure are a fixed input, even with Follow selected."""
    if up.status in ("failed", "cancelled") and not up.params.get("live_yield"):
        end, start = up.params.get("run_finished"), job.params.get("run_started")
        if not end or not start or end <= start:
            return None
    if up.status == "finished" or (up.status == "running" and up.params.get("run_pid") == os.getpid()
                                   and up.params.get("run_host") == socket.gethostname()):
        return None
    return up


def followed(project: Project, jobs: list[Job]) -> Job | None:
    """The input the first job of a chain takes its micrographs from while that input still runs in another process
    (scheduler.FOLLOWS: a Pick's MotionCtf, an Extract's picks job), for a job set to follow it (param follow: the
    queue starts only those beside a running input); None when it has finished or runs in this process
    (a script that made both jobs: as before, what is there now)."""
    from .scheduler import FOLLOWS
    first = jobs[0]
    key = _FOLLOW_KEY.get(first.type)
    if key is None or first.params.get(key) in (None, "", 0) or not first.params.get("follow"):
        return None
    up = project.job(int(first.params[key]))
    if up.type not in FOLLOWS.get(first.type, ()) or up.id in {j.id for j in jobs}:
        return None
    return follow_source(up, first)


def _ids_of(project: Project, job: Job) -> list[int]:
    """Movie ids a movie job has done (its catalog rows: written after its files), in the order it did them."""
    from .project import PER_MOVIE
    with project._db() as c:
        return [int(r[0]) for r in c.execute(f"SELECT movie_id FROM {PER_MOVIE[job.type]} WHERE job_id=? "
                                             "ORDER BY created, movie_id", (job.id,))]


def _follow_note(project: Project, jobs: list[Job], up: Job, n_up: int, n_all: int, status: str):
    """The followed input's numbers in each job's summary (its page and the Live card: "running beside 011: 246 of
    5,601 micrographs so far")."""
    for j in jobs:
        s = project.summary_of(j)
        new = dict(follows=up.name, follows_done=int(n_up), follows_total=int(n_all), follows_status=status)
        if any(s.get(k) != v for k, v in new.items()):
            project.write_summary(j, dict(s, **new))


def _follow(project: Project, jobs: list[Job], up: Job, log=print, stop: threading.Event | None = None,
            progress=None, finish_jobs: bool = True) -> dict:
    """Run a chain beside its running input `up` (scheduler.FOLLOWS): what `up` has done so far, then every
    FOLLOW_POLL_S what it has added (its catalog rows, which it writes after its files), until `up` is no longer
    running; then the rest, and the chain ends as `up` did - finished, or cancelled ("stopped with" it) / failed, with
    what it did kept (scheduler.resume_job resumes both). A micrograph a pass leaves undone (rejected by a Curate job,
    unreadable) is not tried again until the last pass. One process writes each job's rows: `up` writes its own, this
    one only its jobs' (no table is shared)."""
    from .project import PER_MOVIE
    t0 = time.time()
    imp = project.ancestor(jobs[0], "Import")
    n_all = len(project.movies(imp)) if imp is not None else 0
    tried: set = set()
    processed, passes, dead_since, st = 0, 0, None, "running"
    log(f"beside {up.name} (running): its {'micrographs' if up.type == 'MotionCtf' else 'picks'} as they come; "
        f"this job ends after it")
    while True:
        u = project.job(up.id)
        st, dead_since = follow_state(project, u, dead_since)
        ending = st != "running"
        ids = _ids_of(project, u)
        done = None
        for j in jobs:                               # one query per job (project.done per movie: 5,601 x 2 queries)
            with project._db() as c:
                d = {int(r[0]) for r in c.execute(f"SELECT movie_id FROM {PER_MOVIE[j.type]} WHERE job_id=?", (j.id,))}
            done = d if done is None else done & d
        todo = [i for i in ids if i not in done and (ending or i not in tried)]
        _follow_note(project, jobs, u, len(ids), n_all, "ended" if ending else "running")
        if todo:
            tried.update(todo)
            base = len(done)
            out = _run(project, jobs, todo, log, stop, progress, finish_jobs=False,
                       count=lambda n, m, base=base, n_up=len(ids): (base + n, n_up))
            processed += out["processed"]
            passes += 1
        if ending or (stop is not None and stop.is_set()):
            break
        from .cluster import check_time
        check_time()                                 # (on a cluster node near its time limit: ends between passes)
        if stop is not None:
            stop.wait(FOLLOW_POLL_S)
        else:
            time.sleep(FOLLOW_POLL_S)
    status = st if st in ("finished", "cancelled") else "failed"
    if stop is not None and stop.is_set():
        status = "cancelled"
    log(f"{up.name} has finished: this job has done all of it" if status == "finished" else
        "stopped (Stop pressed): what it has done is kept" if st == "running" else
        f"{up.name} {'was stopped' if st == 'cancelled' else 'failed'}: this job stops too, what it has done kept "
        f"(Resume {up.name} and this job resumes with it)")
    if finish_jobs:
        for j in jobs:
            summ = finish(project, j, status)
            if status != "finished":                 # (resume_job finds it by this: it resumes with its input)
                why = (f"stopped with {up.name}" if st == "cancelled" else
                       f"{up.name} failed: resume {up.name} and this job resumes with it" if st != "running" else
                       "stopped")
                project.write_summary(j, dict(project.summary_of(j), error=why, **{k: summ[k] for k in SUMMARY_KEEP
                                                                                   if k in summ}))
    return dict(processed=processed, passes=passes, beside=up.name, input_ended=st, status=status,
                seconds=round(time.time() - t0, 1))


LIVE_POLL_S = 5.0           # a live movie job looks for new movies / micrographs this often
LIVE_EXCLUSIVE_PASS = 20    # a live chain on an exclusive-process GPU takes at most this many movies per pass: between
#                             passes it can hand the GPU to a waiting 2D / 3D job (livesession _yield_movies) - one pass
#                             over a backlog of hundreds of movies kept 2D waiting for all of them
LIVE_RETRY_S = 600.0        # a movie a pass left undone (unreadable, rejected by a Curate job) is tried again after this
LIVE_REFRESH_S = 30.0       # a live job's summary numbers and overview figure, at most this often


def input_done(up: Job | None) -> bool:
    """A live job's input from another process has ended for good: it finished (or was deleted). Only then may a live
    job told the collection is over (live_end) end - an input that failed, was stopped, waits for the user (a Pick
    without a particle size, a ManualPick) or is queued may still be resumed or swapped by the session, and a job that
    ended beside it then "finished" with nothing (an Extract: 0 micrographs in 1.8 s after its DeepPick failed).
    None (a MotionCtf: its Import job's movies, which the session adds) counts as ended."""
    return up is None or up.status in ("finished", "deleted")


def _input_id(j: Job) -> int:
    """The job a chain job after the first reads (_FOLLOW_KEY: a picker its MotionCtf, an Extract its picks job); 0:
    none stored."""
    try:
        return int(j.params.get(_FOLLOW_KEY[j.type]) or 0)
    except (KeyError, TypeError, ValueError):
        return 0


def _live_input(project: Project, j: Job) -> tuple[list[int], Job | None]:
    """The movie ids a live movie job may take now, in order, and the job they come from (None: the Import job's
    movies, which the session adds as they land): a MotionCtf the movies of its Import job, a Pick the micrographs its
    MotionCtf has made, an Extract the micrographs its picks job has picked (their catalog rows, written after the
    files: any process may be writing them)."""
    if j.type == "MotionCtf":
        imp = project.ancestor(j, "Import")
        return ([int(i) for i in project.movies(imp)["id"]] if imp is not None else []), None
    up = project.job(int(j.params[_FOLLOW_KEY[j.type]]))
    return _ids_of(project, up), up


PICKERS = ("Pick", "DeepPick", "FilamentNet", "ManualPick", "TemplateMatch")   # jobs whose `curate` gates micrographs


def gate_of(project: Project, jobs: list[Job]) -> Job | None:
    """The micrograph set job (a picking job's `curate`: a Curate job - the Live micrograph gate is one in mode panel -,
    Starred, Best micrographs) a run of chain jobs takes micrographs through, as the catalog has it now: the picking
    job's own, or an Extract's picks job's. None: every micrograph."""
    pj = next((j for j in jobs if j.type in PICKERS), None)
    if pj is None:
        ej = next((j for j in jobs if j.type == "Extract"), None)
        if ej is None or not ej.params.get("picks"):
            return None
        try:
            pj = project.job(int(ej.params["picks"]))
        except (KeyError, ValueError, LookupError):
            return None
    cid = int(pj.params.get("curate") or 0) if str(pj.params.get("curate") or "0").isdigit() else 0
    if not cid:
        return None
    try:
        return project.job(cid)
    except (KeyError, ValueError, LookupError):
        return None


def gate_mismatch(project: Project, jobs: list[Job], gate: Job) -> str:
    """Why a picking job (or an Extract's picks job) cannot take its micrograph set: the set holds micrographs of
    another MotionCtf job than the one it picks (its movie numbers would be judged by another job's set - a picker
    made from the set's micrographs just before the set was made again on others); "" when they agree or either is
    unknown. Asked when the job runs (_takes with write)."""
    pj = next((j for j in jobs if j.type in PICKERS), None)
    if pj is None:
        ej = next((j for j in jobs if j.type == "Extract"), None)
        try:
            pj = project.job(int(ej.params["picks"])) if ej is not None and ej.params.get("picks") else None
        except (KeyError, ValueError, LookupError, TypeError):
            pj = None
    if pj is None:
        return ""
    try:
        pm = int(pj.params.get("micrographs") or 0)
    except (TypeError, ValueError):
        return ""
    gm = project.motion_job(gate)
    if not pm or gm is None or gm.id == pm:
        return ""
    return (f"{pj.name} picks the micrographs of job {pm:03d}, but its micrograph set {gate.name} holds those of "
            f"{gm.name}: make {pj.name} again with {gate.name} as its micrographs")


def gate_ack(project: Project, j: Job, gate: Job | None):
    """A running picking job says which micrograph gate it applies (summary `gate_applied`: the curate job's id, 0 for
    none), so the Live session can tell a job started by code that read its gate only when it started (it is started
    again once: livesession._regate)."""
    want = gate.id if gate is not None else 0
    s = project.summary_of(j)
    if s.get("gate_applied") != want:
        project.write_summary(j, dict(s, gate_applied=want))


def _no_kept_picks(project: Project, pj: Job, ids=None) -> set:
    """Of ids (None: all), the micrographs a picks job has picked and kept no pick on (its catalog's n_kept 0): an
    Extract on it has nothing to cut there and does not read them (not done: once a change keeps picks there, a later
    pass takes them). While a threshold or membrane change saved on its page waits to be applied
    (pipeline_movie.picks_pending), n_kept is the old one's: every picked micrograph's keep (of ids) is computed as
    the Extract will cut it (pipeline_movie.current_picks on the stored candidates: one read of the picks table for
    them, one micrograph at a time if that fails; an unreadable one is left out, a later pass looks again) - one the
    change keeps none on is left out too, not taken by every pass while the change waits."""
    with project._db() as c:
        rows = c.execute("SELECT movie_id, threshold, n_kept FROM picks WHERE job_id=?", (pj.id,)).fetchall()
    want = None if ids is None else {int(i) for i in ids}
    rows = [r for r in rows if want is None or int(r[0]) in want]
    if not picks_pending(pj):
        return {int(m) for m, _, k in rows if not k}
    th = {int(m): t for m, t, _ in rows}
    none = set(th)
    if not none:
        return none

    from .pickthreshold import _segments

    def held(movies) -> set:
        z = project.table(pj, "picks").read(movies=sorted(movies))
        mv = np.asarray(z.get("movie", ()), np.int64)
        order = np.argsort(mv, kind="stable")        # (rows grouped by micrograph once, not one scan per micrograph)
        zs = {k: np.asarray(v)[order] for k, v in z.items()}
        seg = {m: (a, b) for m, a, b in _segments(mv[order])}
        empty = {k: np.asarray(v)[:0] for k, v in zs.items()}
        out = set()
        for m in sorted(movies):
            a, b = seg.get(m, (0, 0))
            part = {k: v[a:b] for k, v in zs.items()} if m in seg else empty     # (no candidates: a membrane
            one = {k: v for k, v in part.items() if k not in ("movie", "x_a", "y_a")}   # change may make some)
            one["xy_a"] = np.stack([part["x_a"], part["y_a"]], 1) if "x_a" in part else np.zeros((0, 2), np.float32)
            one.setdefault("keep", np.zeros(b - a, bool))
            one["threshold"] = np.float32(np.nan if th.get(m) is None else th[m])
            now = current_picks(project, pj, m, one, quick=True)
            if now is None or np.asarray(now["keep"]).any():   # (not known here: taken, its extraction decides)
                out.add(m)
        return out
    try:
        return none - held(none)
    except Exception:                                # noqa: BLE001 - one unreadable: the others one by one
        out = set()
        for m in none:
            try:
                out |= {m} - held({m})
            except Exception:                        # noqa: BLE001 - (see above)
                out.add(m)
        return out


def _picks_on(project: Project, pj: Job, ids) -> tuple[int, int]:
    """(micrographs, kept picks) of these movie ids that hold kept picks in the picks job pj."""
    want = {int(i) for i in ids}
    if not want:
        return 0, 0
    with project._db() as c:
        rows = [(int(m), int(n)) for m, n in c.execute("SELECT movie_id, n_kept FROM picks WHERE job_id=? AND n_kept>0",
                                                       (pj.id,)) if int(m) in want]
    return len(rows), sum(n for _, n in rows)


def limits_picks_warning(project: Project, pj: Job, ids) -> str:
    """The warning for micrographs holding kept picks that an Extract's micrograph panel limits left out ("" when none
    of ids holds one)."""
    n, m = _picks_on(project, pj, ids)
    if not n:
        return ""
    return (f"{n:,} micrograph{'s' * (n != 1)} with {m:,} pick{'s' * (m != 1)} {'were' if n != 1 else 'was'} left out by "
            "the micrograph limits: change the limits on the micrograph panel (or set micrograph_limits none) and "
            "extract again to include them")


_said_limits: dict = {}     # (project, Extract job id) -> the limits_picks_warning _takes last logged


def _done_ids(project: Project, j: Job) -> set:
    from .project import PER_MOVIE
    with project._db() as c:
        out = {int(r[0]) for r in c.execute(f"SELECT movie_id FROM {PER_MOVIE[j.type]} WHERE job_id=?", (j.id,))}
    if j.type == "MotionCtf":                        # freed micrographs whose rebuild was asked for: to do again
        from .micfree import rebuild_ids
        out -= rebuild_ids(project, j)
    if j.type == "Extract":                          # cut before they were picked (empty), asked again: to do again
        out -= redo_ids(project, j)
    return out


REDO_FILE = "unpicked_redo.json"


def redo_ids(project: Project, j: Job) -> set:
    """The micrographs of an Extract job asked again because they were cut before their picks existed (the Live
    session's repair, livesession._repair_unpicked): REDO_FILE in the job's folder holds {movie id: the time of the
    empty chunk it found}; one is to do again while its chunk is still that one. Nothing is deleted for it: the
    Extract's own write replaces the chunk and its table entry (a row deleted from outside raced that write)."""
    p = j.find(REDO_FILE)
    if not p:
        return set()
    try:
        with open(p, encoding="utf-8") as f:
            rec = {int(k): float(v) for k, v in json.load(f).items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return set()
    if not rec:
        return set()
    with project._db() as c:
        now = {int(m): float(t or 0) for m, t in c.execute("SELECT movie_id, created FROM chunks WHERE job_id=?", (j.id,))}
    return {m for m, t in rec.items() if now.get(m) == t}


ITEM_KEY = dict(MotionCtf="motion_ctf", Pick="pick", TemplateMatch="pick", Extract="extract")   # (_run's timers)


def _live_note(project: Project, j: Job, state: str, info: dict, force: bool = False):
    """The live state in the job's summary (`live`: state working / waiting / paused / ending, since, last_new = when
    it last finished a movie, done): its page and the Live card say what it does. Written when the state changes."""
    s = project.summary_of(j)
    old = s.get("live") or {}
    new = dict(info, state=state, since=old.get("since") if old.get("state") == state else time.time())
    if force or old.get("state") != state or old.get("done") != new.get("done") or old.get("movies") != new.get("movies"):
        project.write_summary(j, dict(s, live=new))


class _Looks:
    """A live chain's looks at the catalog between its runs as one kept connection (Project.batch): a pass opened one
    per catalog call - 117 per pass of a waiting 3-job chain (tests/test_live_continuous.py), 1.1 now - and on a
    network file system each opening is stat + open + pragmas (tens of ms, seconds when the server is loaded). Off
    around _run (minutes per movie: no read snapshot or summary kept across it) and the poll's sleep, so what other
    processes write is seen at every pass."""

    def __init__(self, project: Project):
        self.project, self.cm = project, None

    def on(self):
        if self.cm is None:
            self.cm = self.project.batch()
            self.cm.__enter__()

    def off(self):
        if self.cm is not None:
            cm, self.cm = self.cm, None
            cm.__exit__(None, None, None)


def _live(project: Project, jobs: list[Job], log=print, stop: threading.Event | None = None, progress=None) -> dict:
    """A live movie chain (param `live`, set by the Live session): it does what its input has now, then waits for
    more - every LIVE_POLL_S it looks at its input's catalog rows (the Import job's movies, the MotionCtf's micrographs,
    the picks job's picks, written by whichever process runs that job) and processes what is new - and goes on until
    the session ends it: stopped (scheduler.stop), or `live_end` set on every job of the chain once the collection is
    over, and then only when the inputs from other processes have finished (input_done) and nothing is left. A job with `live_paused`
    takes nothing new meanwhile (the jobs before it in the chain go on; it catches up when ▶ clears it). A Pick job's
    threshold changed on its page while it runs (pickthreshold.py) is applied by the job itself, also while it waits
    (_threshold_catch_up at every poll). A movie a pass leaves undone (unreadable, rejected by a Curate job) is tried again after
    LIVE_RETRY_S, and in the last pass."""
    t0 = time.time()
    log("live: every new movie as it comes; it ends when the session ends it")
    looks = _Looks(project)
    clean = False
    _kept.pool = _KeptPool()                         # (its decode workers, from one pass to the next)
    try:
        out = _live_loop(project, jobs, log, stop, progress, looks, t0)
        clean = True
        return out
    finally:
        kept, _kept.pool = _kept.pool, None
        kept.close(wait=clean)                       # (an error or an interruption: not waited for)
        looks.off()


def _stopped_with(project, jobs, cur, j, log):
    """After job j of this process was stopped out of the middle (_live_loop): the jobs here that read it leave with
    it, "stopped with" it; returns (jobs, cur) without them. A reader the user stopped meanwhile (its own live_stop,
    pressed while j was being ended - a Pick's table takes seconds to close) is left to end as the user's stop at the
    next pass, and its stop is never written over: "stopped with" reads as resumable."""
    gone = {j.id} if _input_id(j) in {y.id for y in cur} else set()
    for x in list(cur) if gone else ():
        if x.type not in _FOLLOW_KEY or _input_id(x) not in gone:
            continue
        x = project.job(x.id)                        # (as it is now, not as this pass read it)
        if x.params.get("live_stop") or x.status != "running":
            continue                                 # (the user's stop: its own, at the next pass)
        gone.add(x.id)
        log(f"live: {x.name} reads {j.name}: stopped with it")
        sx = project.summary_of(x)
        if "live" in sx:
            project.write_summary(x, dict(sx, live=dict(sx["live"], state="ended", since=time.time())))
        x = project.set_params(x, live_released=dict(pid=x.params.get("run_pid"), started=x.params.get("run_started")))
        finish(project, x, "cancelled")
        now = project.job(x.id)
        err = str(project.summary_of(now).get("error") or "")
        if now.status == "cancelled" and not now.params.get("live_stop") and not err.startswith("stopped by the user"):
            project.write_summary(now, dict(project.summary_of(now), error=f"stopped with {j.name}"))   # (why, for
            # its page and the session: not the user)
        jobs = [y for y in jobs if y.id != x.id]
        cur = [y for y in cur if y.id != x.id]
    return jobs, cur


def _exclusive_pass(project: Project, jobs: list[Job]) -> int | None:
    """LIVE_EXCLUSIVE_PASS when the chain runs on a GPU in exclusive-process mode (gpu.exclusive_gpus), else None."""
    try:
        gpus = {int(g) for j in jobs for g in (project.job(j.id).params.get("run_gpus") or [])}
        return LIVE_EXCLUSIVE_PASS if gpus and gpus <= gpu.exclusive_gpus() else None
    except Exception:                                # noqa: BLE001 - (no nvidia-smi: passes as before)
        return None


def _live_loop(project, jobs, log, stop, progress, looks, t0) -> dict:
    """_live's passes (looks: its catalog connection, on while it looks, off while it runs or sleeps)."""
    from .cluster import check_time
    cap = _exclusive_pass(project, jobs)             # (on an exclusive-process GPU: passes of at most cap movies)
    cut_seen: dict = {}                              # jobs -> movies cut passes took once the collection was over
    tried: dict = {}                                 # (jobs, movie) -> when a pass last tried it
    reuse: set = set()                               # movies made again whose picks are kept (remake_forget)
    gate_rev: dict = {}                              # jobs -> the revision of their micrograph gate last seen
    processed, passes, waiting_logged, last_refresh = 0, 0, False, 0.0
    last_new, ended = None, None
    item_s: dict = {}                            # job id -> seconds per item it measured (stage_s_per_movie)
    status = "finished"
    while True:
        looks.on()
        cur = [project.job(j.id) for j in jobs]      # (their params as now: paused, the end, a new threshold)
        if stop is not None and stop.is_set():
            status = "cancelled"
            break
        check_time()                                 # (on a cluster node near its time limit: ends here, between passes)
        for j in [j for j in cur if j.params.get("live_stop")]:     # one job of the chain stopped (scheduler.stop):
            log(f"live: {j.name} stopped by the user; the others go on")   # it ends, the process goes on
            summ = project.summary_of(j)
            if "live" in summ:
                project.write_summary(j, dict(summ, live=dict(summ["live"], state="ended", since=time.time())))
            # this process writes nothing of it from here on, though it lives on for the others: said with its run
            # (scheduler._process_ending), or ▶ / Resume waited for this process to end - never, while the session runs
            j = project.set_params(j, live_released=dict(pid=j.params.get("run_pid"), started=j.params.get("run_started")))
            finish(project, j, "cancelled")
            jobs = [x for x in jobs if x.id != j.id]
            cur = [x for x in cur if x.id != j.id]
            # a job stopped out of the middle (the Pick of MotionCtf -> Pick -> Extract): the jobs of this process
            # that read it (the Extract) leave it too, "stopped with" it - the session starts them again with it, or
            # beside it (scheduler.FOLLOWS). Kept here they stood right after the job before the stopped one, as one
            # run: MotionCtf + Extract took each new movie together, and the Extract cut a micrograph its Pick - in
            # another process by then - had not picked: no particles, and done for good. (As a run of their own here
            # they would never end: this process ends once the Pick has, the Pick once this process's MotionCtf has.)
            # The first job stopped (MotionCtf): the rest stay, a whole chain that reads it wherever it runs.
            jobs, cur = _stopped_with(project, jobs, cur, j, log)
        if not jobs:
            status = "cancelled"
            break
        if all(j.params.get("live_yield") for j in cur):
            log("live: releasing the GPU between passes")
            status = "cancelled"
            break
        for j in cur:
            if j.type == "Pick":
                _threshold_catch_up(project, j, log)
                gate_ack(project, j, gate_of(project, [j]))
        ending = all(j.params.get("live_end") for j in cur)
        segs, seg = [], []                            # the chain in runs of jobs that are not paused, each job
        for j in cur:                                 # reading the one before it (else a run of its own, which
            if j.params.get("live_paused"):           # takes what its input - a job elsewhere - has done)
                if seg:
                    segs.append(seg)
                seg = []
            else:
                if seg and j.type in _FOLLOW_KEY and _input_id(j) != seg[-1].id:
                    segs.append(seg)
                    seg = []
                seg.append(j)
        if seg:
            segs.append(seg)
        did, left, ups_ended, cut = 0, 0, True, False
        gain_wait: dict = {}                          # segment -> its gain estimate's wait (live_due) this pass
        ids_in = {j.id for j in cur}
        for sg in segs:
            ids, up = _live_input(project, sg[0])
            if up is not None and up.id not in ids_in and not input_done(up):
                ups_ended = False                    # (its process may still add micrographs, or it may be resumed)
            done = None
            for j in sg:
                d = _done_ids(project, j)
                done = d if done is None else done & d
            now = time.time()
            gone = set()                              # movies it could not read twice: done (_note_unreadable)
            if sg[0].type == "MotionCtf" and sg[0].params.get("unreadable"):
                bad = {m for m, n in sg[0].params["unreadable"].items() if int(n) >= 2}
                mv = project.movies()
                gone = set(int(i) for i in mv["id"][mv["stem"].isin(bad)])
            todo = [i for i in ids if i not in done and i not in gone]
            left += len(todo)
            if todo and any(project.job(j.id).params.get("live_paused") or project.job(j.id).params.get("live_stop")
                            for j in sg):
                continue                             # paused / stopped since `cur` was read: read again after the
                # input's rows, a pause that came with them is seen (a cluster node's inbox brings both in one
                # transaction; the dashboard writes the pause before it imports more) - read before them only, the
                # new movies were processed on a node paused 1 s before (tests/test_live_cluster.py, a loaded machine)
            key = tuple(j.id for j in sg)            # (tried by this run of jobs: a job ▶'d again catches up at once)
            g = gate_of(project, sg)                 # its micrograph gate changed (limits, hand verdicts, another
            rev = _gate_revision(project, sg, g)     # gate, an Extract's panel limits): what it left out, at once
            if gate_rev.get(key, rev) != rev:
                n_was = sum(1 for i in todo if (key, i) in tried)
                for k_ in [k_ for k_ in tried if k_[0] == key]:
                    tried.pop(k_)
                if n_was:
                    log(f"live: the micrograph gate changed - {n_was} micrograph{'s' * (n_was > 1)} it held back "
                        "looked at again")
            gate_rev[key] = rev
            todo = [i for i in todo if ending or now - tried.get((key, i), -1e18) >= LIVE_RETRY_S]
            if ending and cap:                       # (the last passes, cut: each movie once - the ones a cut pass
                todo = [i for i in todo if i not in cut_seen.get(key, ())]   # took and did not finish are not taken
            if not todo:                                                   # again: they ended it at the first cut)
                continue
            if sg[0].type == "MotionCtf" and sg[0].params.get("gain") == ge.ESTIMATE:
                due, need = ge.live_due(project, sg[0], len(ids), ending)
                if due:                              # the cards say it: waiting for movies to estimate from, or
                    gain_wait[key] = dict(movies=len(ids), need=need, estimating=due == "estimate")   # estimating
                    for j in sg:                     # (minutes on 200 movies, the micrographs held meanwhile)
                        _live_note(project, j, "gain", dict(done=len(done), last_new=last_new, **gain_wait[key]))
                ready, remake = ge.live_step(project, sg[0], ids, log, ending=ending)
                if ready:
                    gain_wait.pop(key, None)
                if not ready:                        # (not marked tried: they go as soon as the estimate can be made)
                    if not waiting_logged:
                        log(f"live: {len(ids)} movies so far - the gain is estimated from the movies once "
                            f"{ge.LIVE_MIN_MOVIES} have arrived")
                    continue
                changed = changed_since_made(project, remake) if remake else {}
                if changed:                          # overwritten after its micrograph was made: not made again
                    remake = [m for m in remake if m not in changed]   # (the new content is another movie's)
                    stems = {project.movie(m)["stem"]: how for m, how in changed.items()}
                    log(f"live: {len(changed)} movie file(s) changed after their micrographs were made - not made "
                        f"again with the new gain (their micrographs stay): " +
                        ", ".join(f"{k} ({v})" for k, v in list(stems.items())[:5]))
                    cm = dict(sg[0].params.get("changed_movies") or {})
                    if not set(stems) <= set(cm):
                        project.update_params(sg[0], changed_movies=dict(cm, **stems))
                if remake:                           # made with an earlier estimate that differs: made again (and
                    rg = ge.regained(sg[0].id)       # (a re-gain: picked again - remake_forget)
                    kept = remake_forget(project, sg, remake, regain=rg)
                    log(f"live: {len(remake)} micrographs made again with the new gain estimate"
                        + (f" - picks kept on {len(kept)}, so their particles keep their ids (and any choice of them)"
                           if kept else "")
                        + (f" - {len(set(rg) & set(remake))} made with another gain (a re-gain) are picked again: "
                           "their particles get new ids and leave any class choice made of them" if set(rg) & set(remake)
                           else ""))
                    reuse |= kept
                    at = {m: k for k, m in enumerate(ids)}
                    todo = sorted(set(todo) | set(remake), key=lambda m: at.get(m, len(at)))
            for i in todo:
                tried[(key, i)] = now
            todo = _takes(project, sg, todo, log, subset=True)["ids"]    # (_run's own rules: what it would take)
            if cap and len(todo) > cap:              # (an exclusive GPU: what it would take, cap at a time; the rest
                for i in todo[cap:]:                 # is not tried - the next pass takes it - and this pass is not the
                    tried.pop((key, i), None)        # last, whatever it did)
                todo, cut = todo[:cap], True
                if ending:
                    cut_seen.setdefault(key, set()).update(todo)
            if not todo:                             # all left out (its gate, the panel's limits, purged): no run
                continue                             # over nothing - looked at again with the gate or LIVE_RETRY_S
            if waiting_logged:
                log(f"live: {len(todo)} new for {' -> '.join(j.type for j in sg)}")
            waiting_logged = False
            for j in sg:
                _live_note(project, j, "working", dict(done=len(done), todo=len(todo), last_new=last_new,
                                                       **({"item_s": item_s[j.id]} if j.id in item_s else {})))
            looks.off()
            out = _run(project, sg, todo, log, stop, progress, finish_jobs=False,
                       **({"reuse_picks": reuse & set(todo)} if reuse & set(todo) else {}))
            if reuse:                                # (made again and taken: picked like any other from now on)
                reuse -= {m for m in reuse & set(todo) if all(project.done(j_, m) for j_ in sg)}
            looks.on()
            did += out["processed"]
            passes += 1
            if out["processed"]:
                last_new = time.time()
                per = out.get("stage_s_per_movie") or {}
                for j_ in sg:                    # (its own seconds per item, smoothed: the cost of doing every item
                    v = per.get(ITEM_KEY.get(j_.type, ""))   # again - livestream.preview)
                    if v:
                        item_s[j_.id] = round(v if j_.id not in item_s else 0.7 * item_s[j_.id] + 0.3 * v, 3)
        processed += did
        paused = [j for j in cur if j.params.get("live_paused")]
        if (did and time.time() - last_refresh > LIVE_REFRESH_S) or (did == 0 and not waiting_logged) or \
                (time.time() - last_refresh > 6 * LIVE_REFRESH_S):      # (caught up, or the gate changed meanwhile)
            last_refresh = time.time()
            for j in cur:
                n = len(_done_ids(project, j))
                _refresh(project, project.job(j.id), n, n, live=True)
        if ending and ups_ended and did == 0 and not paused and not cut:     # (a paused job: its input not done)
            ended = _ended_note(project, cur, left)
            log(f"live: the session ended it ({processed} movies in {passes} passes" +
                (f"; {ended['text']}" if ended["text"] else "") + ")")
            break
        gw = {i: w for k_, w in gain_wait.items() for i in k_}     # (a job of a segment held by its gain estimate)
        for j in cur:
            if j in paused:
                st, extra = "paused", {}
            elif j.id in gw:                          # waiting for movies to estimate the gain from, not caught up
                st, extra = "gain", gw[j.id]
            else:
                st, extra = ("ending" if ending else "waiting"), {}
            _live_note(project, j, st, dict(done=len(_done_ids(project, j)), last_new=last_new, **extra,
                                            **({"item_s": item_s[j.id]} if j.id in item_s else {})))
        if not waiting_logged and not gw:
            log("live: caught up - waiting for new movies" + (f" ({', '.join(j.name for j in paused)} paused)"
                                                             if paused else ""))
            waiting_logged = True
        looks.off()
        kp = getattr(_kept, "pool", None)
        if kp is not None:
            kp.close(POOL_IDLE_S)                    # (no movie for a while: its decode workers are not kept waiting)
        if stop is not None:
            stop.wait(LIVE_POLL_S)
        else:
            time.sleep(LIVE_POLL_S)
    for original in jobs:
        # A previous member may already have ended. Stop can then cancel the
        # last member directly, or a new worker can own it by the time we look.
        with project.transaction():
            j = project.job(original.id)
            if j.status != "running" or any(j.params.get(k) != original.params.get(k)
                                            for k in ("run_pid", "run_started")):
                continue
            summ = project.summary_of(j)
            pv = ended["jobs"].get(j.id) if ended else None
            if "live" in summ or pv is not None:
                project.write_summary(j, dict(summ, live=dict(summ.get("live") or {}, state="ended", since=time.time(), **(
                    dict(undone=pv["todo"], left_out=pv["left_out"], left_out_text=left_out_text(pv)) if pv else {}))))
        finish(project, j, status)
    return dict(processed=processed, passes=passes, live=True, status=status, seconds=round(time.time() - t0, 1))


def remake_forget(project: Project, jobs: list[Job], movie_ids, regain=frozenset()) -> set:
    """A live chain's micrographs made again (a new gain estimate, gainest.live_step): every job of the chain forgets
    them except a Pick, whose picks are kept and extracted again from the new micrographs (_run reuse_picks). A
    particle's uid is its movie and position (project.particle_uids), so picks made again on the new micrograph moved
    by a fraction of a pixel and gave every particle a new uid: a class choice of them (Select = uids) then held
    particles that no longer exist (EMPIAR-10097 in Live: the 100-movie estimate made the first 20 micrographs again
    and 20,049 of the 20,170 particles the user had judged left the 2D table). A better estimate of the same gain
    (gainest.remake_needed's larger sample, >= REMAKE_PCT 1 % rms apart) does not change where the particles are.
    regain: movies made again for a re-gain or a new segment (gainest.regained) - their old micrographs carried another
    gain's fixed pattern, which can be picked: their picks are forgotten and made again (new uids, said in the log).
    Returns the movies whose picks are kept (none without a Pick)."""
    pk = [j for j in jobs if j.type == "Pick"]
    regain = {int(m) for m in regain} & {int(m) for m in movie_ids}
    for j in jobs:
        if j.type != "Pick":
            project.forget(j, movie_ids)
        elif regain:
            project.forget(j, sorted(regain))
    if not pk:
        return set()
    return {int(m) for m in movie_ids if int(m) not in regain and project.done(pk[0], int(m))}


def _gate_revision(project: Project, jobs: list[Job], g: Job | None) -> tuple:
    """What a live chain's micrograph verdicts depend on that the user changes: its gate job's revision
    (curate.revision), else an Extract's micrograph panel (miclimits.stamp of its MotionCtf: limits, hand verdicts) - a
    change and the micrographs it left out are looked at again at once."""
    rev = curate.revision(project, g)
    ej = next((j for j in jobs if j.type == "Extract"), None)
    if g is None and ej is not None and str(ej.params.get("micrograph_limits", "none")) == "panel":
        from . import miclimits as ml
        mjob = next((j for j in jobs if j.type == "MotionCtf"), None) or project.ancestor(ej, "MotionCtf")
        if mjob is not None:
            rev = rev + ("panel", ml.stamp(project, mjob))
    return rev


def _ended_note(project: Project, jobs: list[Job], left: int) -> dict:
    """A live chain the session ended: what each job leaves (pending: undone - it would take them but did not -, left
    out by its rules and why), for its end line and summary (`live`: undone, left_out). Counted as "190 left undone"
    before, a live Extract said that of the 190 micrographs its panel limits left out, at every one of 230
    starts. {text, jobs {id: pending}}; a job pending cannot judge: the chain's not-done count, as before."""
    out, parts = {}, []
    for j in jobs:
        try:
            pv = pending(project, project.job(j.id))
        except Exception:                              # noqa: BLE001 - the end line must not fail the job
            pv = None
        if pv is None:
            continue
        out[j.id] = pv
        t = ", ".join(x for x in (f"{pv['todo']:,} left undone" if pv["todo"] else "",
                                  left_out_text(pv, short=True)) if x)
        if t:
            parts.append(t if len(jobs) == 1 else f"{j.type} {t}")
    if not out and left:
        parts.append(f"{left} left undone")
    return dict(text="; ".join(parts), jobs=out)


def _threshold_catch_up(project: Project, job: Job, log=print):
    """A live Pick job waiting for micrographs whose threshold was changed on its page (pickthreshold.py: params
    threshold / region limit and threshold_rev; the job, the one writer of its rows, re-flags its stored candidates):
    applied now, not only with its next micrograph."""
    try:
        from .pickthreshold import catch_up
    except ImportError:                              # (before pickthreshold.py)
        return
    try:
        catch_up(project, job, log)
    except Exception as e:                           # noqa: BLE001 - logged; tried again at the next poll
        log(f"threshold change not applied yet: {type(e).__name__}: {e}")


def _kept_keys(project: Project, job: Job) -> dict:
    """Summary keys a run's own summaries keep (SUMMARY_KEEP: the input it follows, a resume's record)."""
    s = project.summary_of(job)
    return {k: s[k] for k in SUMMARY_KEEP if k in s}


RESUME_CHECK = 3            # resume_job checks this many of a job's last micrographs (by when their row was written)
_TMP = re.compile(r"\.tmp(\d+)_\d+")


def verify_tail(project: Project, job, n_last: int = RESUME_CHECK, log=print, dry: bool = False) -> dict:
    """Before a failed / stopped movie job resumes (scheduler.resume_job): its last n_last micrographs (catalog rows,
    newest first) are checked - the file there and as long as its header says (an MRC cut short: a node lost, a full
    disk, a file system that kept a rename but not the data), a MotionCtf's Stats json readable, the table rows a picks /
    particles row counts - and the ones that fail are forgotten (Project.forget: the resumed run makes them again, its
    rows replacing theirs). Also: table rows of micrographs without a catalog row (written just before the crash) are
    dropped, and temporary files of processes that are gone (<name>.tmp<pid>_<thread>...) removed. Returns {kept,
    checked, redone: [stems], redone_ids: [movie ids], why: {stem: reason}, tmp_removed, orphans}. dry: only looks
    (finalize.plan: what a finalize would drop) - nothing forgotten, dropped or removed, the counts as they would be.
    The tail is one writer's: a movie chain split into cluster parts (movie_parts) has one per part, and the parts go
    on after one dies (a lost node's last files - renamed, data not written back - are older than the others' newest
    rows), and nodes' clocks order `created` apart. So the last n_last of each part's movies are checked too
    (cluster/partNN/movies.json of the job's last run), and the last n_last taken into the catalog (rowid: the order
    of the dashboard's ingest, not of a node's clock). n_last is per GPU the job ran on (one writer thread each). Not
    every file: a header read per micrograph on every resume of a chain (a dashboard request, a Live tick) took
    minutes for 10k movies on NFS / sshfs."""
    from .moviejobs import truncated
    from .project import PER_MOVIE, is_process_alive
    job = project.job(job)
    t = PER_MOVIE[job.type]
    col = dict(micrographs="path", picks="n_candidates", chunks="stack_path, n").get(t, "1")
    parts = _part_movies(project, job)
    g = job.params.get("run_gpus")
    n_last = int(n_last) * max(1, len(g) if isinstance(g, list) else 0, int(job.params.get("cluster_gpus") or 0))
    with project._db() as c:
        rows = c.execute(f"SELECT movie_id, {col} FROM {t} WHERE job_id=? ORDER BY created DESC, movie_id DESC LIMIT ?",
                         (job.id, int(n_last))).fetchall()
        seen = {int(r[0]) for r in rows}
        for r in c.execute(f"SELECT movie_id, {col} FROM {t} WHERE job_id=? ORDER BY rowid DESC LIMIT ?",
                           (job.id, int(n_last))).fetchall():
            if int(r[0]) not in seen:                # (taken in last: a node whose clock runs behind)
                seen.add(int(r[0]))
                rows.append(r)
        for mv in parts:                             # each part's own tail
            for r in c.execute(f"SELECT movie_id, {col} FROM {t} WHERE job_id=? AND movie_id IN "
                               f"({','.join(str(int(m)) for m in mv) or '-1'}) ORDER BY created DESC, movie_id DESC "
                               "LIMIT ?", (job.id, int(n_last))).fetchall():
                if int(r[0]) not in seen:
                    seen.add(int(r[0]))
                    rows.append(r)
        n_rows = int(c.execute(f"SELECT COUNT(*) FROM {t} WHERE job_id=?", (job.id,)).fetchone()[0])
    tab_name = dict(picks="picks", chunks="particles").get(t)
    poses = project.table(job, "particles") if job.type == "TemplateMatch" else None
    tab = None
    if tab_name and (poses is not None or os.path.isdir(os.path.join(job.path, tab_name))):
        tab = project.table(job, tab_name)
    from .micfree import freed_ids
    freed = freed_ids(project, job, [int(r[0]) for r in rows]) if t == "micrographs" else {}   # freed to save space:
    why, ids = {}, []                                # not lost work - kept as they are (picks, particles too)
    for r in rows:
        m = int(r[0])
        mv = project.movie(m)
        bad = ""
        try:
            if t == "micrographs":
                p = project.abs(r[1])
                if m in freed:
                    pass
                elif not os.path.exists(p):
                    bad = "micrograph file missing"
                elif truncated(p):
                    bad = "micrograph file cut short"
                else:                                # (older jobs and imports have none: only one cut short counts)
                    sp = os.path.join(job.data_path, "Stats", mv["subdir"] or "", mv["stem"] + ".json")
                    if os.path.exists(sp):
                        try:
                            with open(sp, encoding="utf-8") as fh:
                                json.load(fh)
                        except (OSError, ValueError):
                            bad = "its statistics file is cut short"
            elif t == "picks" and tab is not None:
                n = len(tab.read(["keep"] if "keep" in tab.columns else None, movies=[m])["movie"])
                if n != int(r[1] or 0):
                    bad = f"{n} picks in its table, {int(r[1] or 0)} in the catalog"
                elif poses is not None and (count := len(poses.read(["uid"], movies=[m])["uid"])) != n:
                    bad = f"{count} poses in its table, {n} picks in the catalog"
            elif t == "chunks":
                p = project.abs(r[1])
                if not os.path.exists(p):
                    bad = "particle stack missing"
                elif truncated(p):
                    bad = "particle stack cut short"
                elif tab is not None:
                    n = len(tab.read(["uid"], movies=[m])["movie"])
                    if n != int(r[2] or 0):
                        bad = f"{n} particles in its table, {int(r[2] or 0)} in the catalog"
        except Exception as e:                       # noqa: BLE001 - whatever it is, the micrograph is made again
            bad = f"{type(e).__name__}: {e}"
        if bad:
            why[mv["stem"]] = bad
            ids.append(m)
            if not dry:
                project.forget(job, [m])
    orphans = 0
    if tab is not None:                              # rows appended, the catalog row never written (the crash)
        with project._db() as c:
            have = {int(x[0]) for x in c.execute(f"SELECT movie_id FROM {t} WHERE job_id=?", (job.id,))}
        written = set(tab.movies())
        if poses is not None:
            written.update(poses.movies())
        extra = sorted(written - have)
        if extra:
            if not dry:
                if poses is not None:
                    project.forget(job, extra)
                else:
                    tab.drop(extra)
            orphans = len(extra)
    tmp_removed = 0
    for d in (job.data_path, job.path):
        if not os.path.isdir(d):
            continue
        for root, _, files in os.walk(d):
            for f in files:
                mt = _TMP.search(f)
                if mt and not is_process_alive(int(mt.group(1))):
                    if dry:
                        tmp_removed += 1
                        continue
                    try:
                        os.remove(os.path.join(root, f))
                        tmp_removed += 1
                    except OSError:
                        pass
    if (why or orphans or tmp_removed) and not dry:
        log(f"[resume] {job.name}: checked its last {len(rows)} of {n_rows}"
            + (f" (the tails of its {len(parts)} cluster parts)" if parts else "") + f"; made again: {len(why)}"
            + (f", table rows without a catalog row dropped for {orphans} micrograph(s)" if orphans else "")
            + (f", {tmp_removed} temporary file(s) removed" if tmp_removed else ""))
    return dict(kept=n_rows - len(why), checked=len(rows), redone=list(why), redone_ids=ids, why=why,
                tmp_removed=tmp_removed, orphans=orphans)


def _part_movies(project: Project, job) -> list[list[int]]:
    """The movie shares of the job's last cluster run when it was split into parts (cluster/partNN/movies.json of its
    head job), else []."""
    p = job.params or {}
    if p.get("run_device") != "cluster" or not (p.get("cluster_parts") or p.get("cluster_ids")):
        return []
    try:
        head = project.job(int(p.get("cluster_head") or job.id))
    except (KeyError, LookupError, TypeError, ValueError):
        return []
    d = os.path.join(head.path, "cluster")
    out = []
    try:
        names = sorted(n for n in os.listdir(d) if n.startswith("part"))
    except OSError:
        return []
    for n in names:
        try:
            with open(os.path.join(d, n, "movies.json"), encoding="utf-8") as f:
                out.append([int(m) for m in json.load(f)["movies"]])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def _shape_open(project: Project, pj: Job) -> bool:
    """A Pick job whose blob shape its micrographs still vote for (blob_shape auto, SHAPE_VOTES)."""
    p = project.job(pj.id).params
    return (p.get("blob_shape", "auto") == "auto" and not p.get("templates") and not p.get("template_file")
            and not float(p.get("filament_width_a") or 0) > 0)


class _InOrder:
    """Several GPUs while a Pick job's blob shape is still voted for: its micrographs are picked in the run's order, as
    with one GPU (each waits until every earlier one is done or skipped), so the same micrographs vote and the same
    ones are picked with all shapes. Once the shape is chosen nothing waits. The worker holding the earliest movie
    never waits: no deadlock."""
    def __init__(self, todo):
        self.pos = {int(m): k for k, m in enumerate(todo)}
        self.finished: set = set()
        self.low = 0                                 # the earliest position not done
        self.cv = threading.Condition()
        self.open = True

    def wait(self, movie_id, halt: threading.Event):
        p = self.pos[int(movie_id)]
        with self.cv:
            while self.open and self.low < p and not halt.is_set():
                self.cv.wait(0.5)

    def chosen(self):
        with self.cv:
            self.open = False
            self.cv.notify_all()

    def done(self, movie_id):
        with self.cv:
            self.finished.add(self.pos[int(movie_id)])
            while self.low in self.finished:
                self.finished.discard(self.low)
                self.low += 1
            self.cv.notify_all()


LEFT_OUT = {"gate": "left out by the micrograph gate", "limits": "left out by the micrograph panel's limits",
            "no_micrograph": "without a micrograph", "purged": "purged (Best micrographs)",
            "unreadable": "unreadable (read twice)", "not_picked": "not picked yet",
            "no_picks": "with no kept picks",
            "freed": "freed to save disk space (rebuild them on Project > Compute & storage to use them)"}
# why a chain job does not take a movie its input has made (_takes, pending), in the words of its end line and card


def _takes(project: Project, jobs: list[Job], movie_ids, log=print, write: bool = True, subset: bool = False) -> dict:
    """Of movie_ids, the movies a run of this chain (MotionCtf [-> Pick [-> Extract]], or one of them alone) takes, in
    their order - the rules of _run, which every caller shares (_run, pipeline._live's passes, the Live session's
    pending): the picking job's (or the Extract's picks job's) micrograph gate - a Curate / Starred / Best micrographs
    job -, else an Extract's micrograph panel limits (miclimits.Gate), only movies with a micrograph, no purged ones.
    The gate and the limits are applied here only when the chain has no MotionCtf (its micrographs exist; with one, the
    GPU loop judges each micrograph once made). Returns ids (kept), out {reason (LEFT_OUT): [ids]}, cj (the gate job),
    lgate (the panel's Gate) and by_limit {statistic or "left out by hand": n} of out["limits"]. write False (a look
    from outside the job: the Live session): the Gate writes nothing into the job and a gate that has not run leaves
    nothing out; subset: only these micrographs judged (not every one of the MotionCtf job)."""
    by = {j.type: j for j in jobs}
    mc, ej = by.get("MotionCtf"), by.get("Extract")
    ids, out = list(movie_ids), {}

    def keep(reason, ok):
        nonlocal ids
        kept, left = [], []
        for i in ids:
            (kept if ok(i) else left).append(i)
        if left:
            out.setdefault(reason, []).extend(left)
        ids = kept
    # a Curate job on the picking job (or the Extract job's picks job): the micrographs it rejects are not picked
    cj = gate_of(project, jobs)
    if write and cj is not None and (why := gate_mismatch(project, jobs, cj)):
        raise ValueError(why)
    if cj is not None and mc is None and ids:     # micrographs exist already: rejected ones are not even read
        rej = curate.rejected(project, cj, ids, strict=write)   # (the whole pass judged at once; a gate that has
        keep("gate", lambda i: int(i) not in rej)                 # not run raises when this run writes, as before)
    # no Curate job: an Extract job takes the micrograph panel's selection (its limits and hand verdicts)
    lgate = None
    if ej is not None and cj is None and str(ej.params.get("micrograph_limits", "none")) == "panel":
        mjob = mc or project.ancestor(ej, "MotionCtf")
        if mjob is not None:
            from .miclimits import Gate
            lgate = Gate(project, mjob, ej, write=write)
            if mc is None and ids:                   # micrographs exist: judged at once, left-out ones not read
                if subset:
                    lgate.judge(ids)
                else:
                    lgate.prefetch()
                keep("limits", lgate.accepted)
    if mc is None and ids:                           # Pick / Extract alone: only movies that have a micrograph (the
        mj = project.ancestor(jobs[0], "MotionCtf")  # MotionCtf job skips the ones it cannot read)
        if mj is not None:                           # (a few given ones - a pass beside a running input: only theirs)
            have = set(project.micrographs(mj, ids if len(ids) < 1000 else None)["movie_id"].astype(int))
            keep("no_micrograph", lambda i: int(i) in have)
    pj_ = None
    if ej is not None:                               # (resolved also when the limits left out every micrograph: the
        try:                                         # warning below)
            pj_ = project.job(int(str(ej.params.get("picks") or "").partition(":")[0]))
        except (KeyError, ValueError, LookupError):
            pj_ = None
    if ej is not None and pj_ is not None and ids:   # an Extract whose picks job is not of this run takes only the
        from .project import PER_MOVIE               # micrographs that job has picked - in every path (a batch run
        if pj_.id not in {j.id for j in jobs} and PER_MOVIE.get(pj_.type) == "picks":     # beside a Motion ahead of
            picked = _done_ids(project, pj_)         # the Pick, a cluster part, a live pass): cut before its picks
            keep("not_picked", lambda i: int(i) in picked)    # exist, a micrograph got an empty chunk, done for ever
        if (ids and (PER_MOVIE.get(pj_.type) == "picks" or pj_.type == "ImportPicks")
                and not ej.params.get("recenter")):  # (re-centred: the aligned particles decide, not today's keeps)
            none = _no_kept_picks(project, pj_, ids)  # picked, none kept (a hand-drawn
                                                     # job on 20 of 22,758 micrographs):
            if pj_.id in {j.id for j in jobs}:       # not read, no empty stack - with the picker in this run, only
                ahead = [j for j in jobs if j.type != "Extract"]     # those every earlier job has done already
                none = {i for i in none if all(project.done(j, i) for j in ahead)} if none else none
            if none and any(int(i) in none for i in ids):
                n_none = sum(int(i) in none for i in ids)
                if log is not None:
                    log(f"[chain] {n_none:,} micrographs with no kept picks in {pj_.name} left out (not read)")
                keep("no_picks", lambda i: int(i) not in none)
    if ej is not None and pj_ is not None and out.get("limits") and log is not None and write:
        w = limits_picks_warning(project, pj_, out["limits"])     # micrographs with picks the panel's limits left
        key = (os.path.abspath(project.root), ej.id)              # out: said (once per count) - two micrographs
        if w and _said_limits.get(key) != w:                      # holding 17 % of a hand-drawn job's picks were
            _said_limits[key] = w                                 # left out without a word
            log(f"[chain] {w}")
    from .storage import purged_movies              # micrographs purged (Best micrographs: files in a quarantine or
    gone = purged_movies(project) if ids else {}     # deleted) are not made again, picked or extracted
    if gone and any(int(i) in gone for i in ids):
        n_gone = sum(int(i) in gone for i in ids)
        if log is not None:
            log(f"[chain] {n_gone:,} purged micrographs left out ({', '.join(sorted(set(gone.values())))[:200]}; "
                f"restore the quarantine on that Best micrographs page to use them again)")
        keep("purged", lambda i: int(i) not in gone)
    mj = mc or (project.ancestor(jobs[0], "MotionCtf") if ids else None)
    if mj is not None and ids:                       # micrographs freed to save space (micfree.py): a job of the chain
        from .micfree import freed_ids               # that has not done one cannot read it (a new Pick, a re-extraction)
        fr = freed_ids(project, mj, ids)
        if fr:
            later = [_done_ids(project, j) for j in jobs if j.type != "MotionCtf"]

            def usable(i):
                i = int(i)
                return i not in fr or (mc is not None and fr[i] == "rebuild") or all(i in d for d in later)
            n_fr = sum(not usable(i) for i in ids)
            if n_fr and log is not None:
                log(f"[chain] {n_fr:,} micrographs of {mj.name} left out: their files were freed to save disk space "
                    f"(rebuild them on Project > Compute & storage to use them)")
            keep("freed", usable)
    if mc is not None and mc.params.get("refit_from") and ids:    # a CTF refit reads its source's files: those freed
        from .ctfrefit import motion_source                       # there are left out (rebuild them in the source)
        from .micfree import freed_ids
        owner = motion_source(project, mc)
        fr = freed_ids(project, owner, ids)
        if fr:
            if log is not None:
                log(f"[chain] {len(fr):,} micrographs of {owner.name} left out: their files were freed "
                    "to save disk space (rebuild them on Project > Compute & storage to refit them)")
            keep("freed", lambda i: int(i) not in fr)
    by_limit: dict = {}
    if lgate is not None and out.get("limits"):
        from .miclimits import HAND
        for i in out["limits"]:
            why = HAND if int(i) in lgate.hand else (lgate.seen.get(int(i)) or (True, None, ""))[2]
            for r in [x.strip() for x in str(why or HAND).split(",") if x.strip()]:
                by_limit[r] = by_limit.get(r, 0) + 1
    return dict(ids=ids, out=out, cj=cj, lgate=lgate, by_limit=by_limit)


def pending(project: Project, j: Job) -> dict | None:
    """What a live movie job (MotionCtf, Pick, Extract, a learned picker) has left of its input now, by its own rules
    (_takes, as a run of it alone): todo = the movies its input has made that it has not done and would take, ids =
    those, left_out {reason (LEFT_OUT): n} = the others (its micrograph gate, an Extract's panel limits, purged, a
    MotionCtf's unreadable movies), by_limit {statistic: n} of the panel's limits, gate = the gate job's name. The Live
    session starts a stage's job again only for todo (livesession._chain_live): counting "left" as its input's
    micrographs less its own started a live Extract again every 20 s for ever - 190 micrographs its panel
    limits left out each time. None for a job of another type (a ManualPick)."""
    if j.type not in ("MotionCtf",) + tuple(_FOLLOW_KEY):
        return None
    ids, up = _live_input(project, j)
    done = _done_ids(project, j)
    rest = [i for i in ids if i not in done]
    out: dict = {}
    if j.type == "MotionCtf" and j.params.get("unreadable") and rest:
        bad = {m for m, n in j.params["unreadable"].items() if int(n) >= 2}
        mv = project.movies()
        gone = set(int(i) for i in mv["id"][mv["stem"].isin(bad)])
        if any(i in gone for i in rest):
            out["unreadable"] = [i for i in rest if i in gone]
            rest = [i for i in rest if i not in gone]
    tk = _takes(project, [j], rest, log=None, write=False, subset=True)
    for r, v in tk["out"].items():
        out.setdefault(r, []).extend(v)
    return dict(todo=len(tk["ids"]), ids=tk["ids"], left_out={r: len(v) for r, v in out.items()}, left_out_ids=out,
                by_limit=tk["by_limit"], gate=tk["cj"].name if tk["cj"] is not None and out.get("gate") else None)


VERB = dict(MotionCtf="made", TemplateMatch="picked", Pick="picked", DeepPick="picked", FilamentNet="picked", Extract="extracted")


def gate_reasons(project: Project, gate) -> list[str]:
    """Why a micrograph gate leaves micrographs out, per limit, over every micrograph it has judged ("150 fail CTF fit
    ≤ 8 Å", "4 left out by hand"); a micrograph may fail several limits. [] when it cannot tell."""
    from . import curate as cu
    from .livesession import _limits_text
    try:
        g = gate if isinstance(gate, Job) else project.job(gate)
        sm = cu.panel_summary(project, g) if cu.is_panel(g) else project.summary_of(g)
    except Exception:                                # noqa: BLE001 - (a Starred / Best micrographs job: no limits)
        return []
    lim = sm.get("limits") or {}
    out = []
    for c, n in sorted((sm.get("rejected_by") or {}).items(), key=lambda kv: -kv[1]):
        t = _limits_text({c: lim[c]}) if c in lim else [c]
        out.append(f"{int(n):,} fail {t[0] if t else c}")
    if sm.get("rejected_by_you"):
        out.append(f"{int(sm['rejected_by_you']):,} left out by hand")
    return out


def live_counts(project: Project, j: Job, pv: dict | None = None) -> dict | None:
    """A live movie job's numbers in the user's terms: done, made (its input's micrographs, or the Import's movies),
    passed (with a micrograph gate: those of made it passes now, else done + still to do), left_out {reason: n} of
    those not done (pipeline.pending), late (done before the gate left them out), the gate's name and text - "260 picked
    of 266 passed by 003_curate_ctf8A (411 micrographs made; 145 left out: 150 fail CTF fit ≤ 8 Å, ...)". Without a
    gate: "400 made of 421 movies". None for other jobs."""
    if j.type not in VERB:
        return None
    try:
        ids, up = _live_input(project, j)
        done_ids = set(_done_ids(project, j))
        pv = pv if pv is not None else pending(project, j)
    except Exception:                                # noqa: BLE001 - (an input deleted: no numbers)
        return None
    if pv is None:
        return None
    made, done = len(ids), len(done_ids)
    verb, what = VERB[j.type], ("movies" if j.type == "MotionCtf" else
                                "micrographs picked" if j.type == "Extract" else "micrographs made")
    gate = gate_of(project, [j])
    if gate is None:
        left = sum(pv["left_out"].values())
        text = f"{done:,} {verb} of {made:,} {what}"
        if left:
            text += f" ({left_out_text(pv, short=True)})"
        return dict(done=done, made=made, passed=done + int(pv["todo"]), left_out=pv["left_out"], late=0, gate=None,
                    text=text)
    try:                                             # the gate's verdicts now, over everything made (also what was
        rej = {int(m) for m in curate.rejected(project, gate, ids)}  # done before a change left it out)
    except Exception:                                # noqa: BLE001 - (a gate job gone)
        rej = set()
    passed = made - len(rej)
    done_in = len(done_ids - rej)
    late = len(done_ids & rej)
    other = {r: n for r, n in pv["left_out"].items() if r != "gate" and n}
    why = gate_reasons(project, gate) if rej else []
    parts = [f"{len(rej):,} left out" + (f": {', '.join(why)}" if why else "") if rej else "none left out"]
    parts += [f"{n:,} {LEFT_OUT.get(r, r)}" for r, n in other.items()]
    if late:
        parts.append(f"{late:,} {verb} before the gate left them out")
    text = f"{done_in:,} {verb} of {passed:,} passed by {gate.name} ({made:,} {what}; " + "; ".join(parts) + ")"
    return dict(done=done_in, made=made, passed=passed, left_out=dict(other, gate=len(rej)) if rej else other,
                late=late, gate=gate.name, text=text, late_ids=sorted(done_ids & rej))


def left_out_text(pv: dict | None, short: bool = False) -> str:
    """pending()'s left-out micrographs in words: "190 micrographs left out by the micrograph panel's limits (CTF fit:
    184, astigmatism: 49, defocus: 19)"; short: "190 left out by ..." without the statistics. "" when none."""
    if not pv or not pv.get("left_out"):
        return ""
    from .livesession import LIMIT_TEXT
    parts = []
    for r, n in sorted(pv["left_out"].items(), key=lambda kv: -kv[1]):
        why = LEFT_OUT.get(r, r)
        if r == "gate" and pv.get("gate"):
            why = f"left out by the micrograph gate ({pv['gate']})"
        t = f"{n:,}" + ("" if short else f" micrograph{'s' * (n != 1)}") + f" {why}"
        if r == "limits" and not short:
            if pv.get("by_limit"):
                t += " (" + ", ".join(f"{LIMIT_TEXT.get(s, (s, ''))[0]}: {k:,}" for s, k in
                                      sorted(pv["by_limit"].items(), key=lambda kv: -kv[1])) + ")"
            t += " - change them on the Motion & CTF page's micrograph panel to take them"
        parts.append(t)
    return "; ".join(parts)


_said_small: dict = {}      # first job id -> the reason _run last logged for a smaller read-ahead
_said_dn: dict = {}         # Pick job id -> the Denoise job _run logged it picks on (pick_on denoised)


def _motion_fitting(project: Project, mc: Job, i: int, frames, dev, log, figs, io):
    """process_movie_motion of one movie within the GPU memory there is: on a GPU shared with other jobs the movie takes
    the whole card while it is alone there, its share otherwise (engine.elastic_share); out of GPU memory, the movie is
    made again once in low-memory mode (preprocess.low_memory: smaller batches, the frame stack in host memory, the
    gain's orientation on the CPU), which the rest of the run keeps - the same error four times in a row stopped a Live
    session's movie chain."""
    from .engine import elastic_release, elastic_share
    on = gpu.is_gpu(dev)
    if on:
        elastic_share(dev, log)

    def once():
        process_movie_motion(project, mc, i, frames=frames, log=log, figures=figs, io=io)

    def again():
        pp.low_memory(True)
        once()

    def said(e):
        log(f"[memory] {project.movie(i)['stem']}: out of GPU memory ({str(e).splitlines()[0][:160]}); made again "
            "with less GPU memory (smaller batches, frames in host memory, the gain check on the CPU), as is every "
            "movie after it in this run")
    try:                                 # (the retry after the except block, gpu.retry_on_oom: a retry inside it ran
        if pp.low_memory() or not on:    # with the failed attempt's tensors alive; cuFFT's ALLOC_FAILED counts too)
            once()
        else:
            gpu.retry_on_oom(once, again, on_oom=said, catch=gpu.is_oom)
    finally:
        if on:
            elastic_release(dev)


def _run(project: Project, jobs: list[Job], movie_ids=None, log=print, stop: threading.Event | None = None,
         progress=None, finish_jobs: bool = True, count=None, reuse_picks=None) -> dict:
    """A chain of jobs (MotionCtf [-> Pick [-> Extract]]) over movies (default: all movies of the MotionCtf job's
    Import job), overlapped: worker processes decode the next movies while the GPU works on the current one, the
    micrograph and picks stay on the GPU between the jobs, files and figures are written on other threads.
    reuse_picks: movies whose Pick rows are kept and not picked again (micrographs made again: remake_forget)."""
    reuse_picks = set(int(m) for m in (reuse_picks or ()))
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    by = {j.type: j for j in jobs}
    if "Pick" in by and not by["Pick"].params.get("diameter_a", 0) > 0:
        raise ValueError(f"{by['Pick'].name} has no particle diameter yet (diameter_a)")
    if "Extract" in by:
        by["Extract"] = live_box(project, ensure_box(project, by["Extract"]), log)
        jobs = [by[j.type] for j in jobs]
    mc, pj, ej = by.get("MotionCtf"), by.get("Pick"), by.get("Extract")
    if pj is not None and pickon.wanted(pj.params):  # (checked at every pass: settings may change between runs)
        why = pick_on_refusal(pick_settings_of(pj.params))
        if why:
            raise ValueError(why)
        den = pickon.resolved(project, pj, log)
        pj = by["Pick"] = project.job(pj.id)
        jobs = [by[j.type] for j in jobs]
        key = (os.path.abspath(project.root), pj.id)
        if _said_dn.get(key) != den.id:              # the run log names the Denoise job (once per job, process)
            _said_dn[key] = den.id
            log(f"[{pj.name}] {pickon.describe(project, den)}")
    if movie_ids is None and ej is not None and ej.params.get("live_snapshot"):
        movie_ids = _ids_of(project, project.job(ej.params["picks"]))
    if movie_ids is None:                            # the movies of the Import job the chain descends from
        movie_ids = project.movies(project.ancestor(jobs[0], "Import"))["id"].tolist()
    tk = _takes(project, jobs, movie_ids, log)       # (the micrograph gate, the panel's limits, purged micrographs)
    movie_ids, cj, lgate = tk["ids"], tk["cj"], tk["lgate"]
    if mc is not None:                               # decoded movies a killed job left in /dev/shm (gone processes')
        from .movieio import sweep_shared
        sweep_shared(log=log)
    if ej is not None:                               # a collection found tilted since these particles were cut:
        try:                                         # their steep planes now apply - extracted again at the same
            redo = steep_redo(project, ej)           # picks (same uids)
        except Exception as e:                       # noqa: BLE001 - local defocus never fails a job
            log(f"{ej.name}: steep local-defocus planes not checked ({e!r})")
            redo = []
        if redo:
            project.forget(ej, redo)
            reuse_picks |= set(redo)
            movie_ids = list(movie_ids) + [m for m in redo if m not in set(movie_ids)]
            log(f"{ej.name}: the collection is tilted ({tilt_verdict(project, project.job(ej.params['micrographs']))}"
                f"): {len(redo)} micrographs extracted before that are extracted again with their local defocus "
                "plane (same picks, same particle ids)")
    refit = mc is not None and bool(mc.params.get("refit_from"))
    if refit:                                        # a CTF refit (ctfrefit.py): the source job's micrographs, read
        from .ctfrefit import source_paths           # where they are, instead of the movies
        src_paths = source_paths(project, mc)
        movie_ids = [i for i in movie_ids if int(i) in src_paths]
    todo = [i for i in movie_ids if not all(project.done(j, i) for j in jobs)]
    paths = pd.Series(src_paths, dtype=object) if refit else project.movies().set_index("id")["path"]
    if mc is not None and not refit and mc.params.get("gain") == ge.ESTIMATE and any(not project.done(mc, i) for i in todo):
        from . import progress as _prog              # the run strip: Gain estimate, then the micrographs (not a
        if _prog.active():                           # silent wait before the first micrograph)
            _prog.stages([("gain_read", "Gain: reading movies"),
                          ("gain_fit", "Gain: fitting", ("gain_read", ge.FIT_PER_READ)), ("movies", "Micrographs")])
            _prog.prior("movies", motion_prior(project, mc, todo))
            _prog.stage("gain_read")
        with gpu.use(gpu.job_devices(jobs[0].params.get("gpus", "auto"))[0]):   # (on the chain's GPU: gpus "1" run
            ge.ensure(project, mc, log)              # inline estimated on GPU 0; a live session's estimate: _live ->
        if _prog.active():                           # gainest.live_step first)
            _prog.stage("movies")
    from . import multigpu
    devs = gpu.job_devices(jobs[0].params.get("gpus", "auto"))  # a chain runs on its first job's GPUs, one worker
    multi = len(devs) > 1                                        # thread each, pulling the movies from one queue
    workers, ahead, small = _read_depth(project, jobs)   # movies decoding ahead of the GPU loop: 2, or 1 after an
    if multi:                                        # out-of-memory kill / in a small memory limit
        workers = ahead = max(workers, min(2 * len(devs), 8, max(2, (os.cpu_count() or 4) // 2)))
    elif small and _said_small.get(jobs[0].id) != small:
        _said_small[jobs[0].id] = small              # (once per run of the job: a live job calls this each pass)
        log(f"{small}: one movie worker and one movie decoded ahead")
    n_read, depth = _extract_read_ahead(project, jobs, todo, len(devs))    # an Extract alone: its micrographs
    rpool = ThreadPoolExecutor(n_read, thread_name_prefix="mic-read") if n_read else None   # read ahead, several at
    rmic = project.job(ej.params["micrographs"]) if rpool is not None else None              # once
    q: queue.Queue = queue.Queue(maxsize=depth or max(len(devs) if multi else workers, 1))   # (read ahead: the
                                                 # depth exactly, its memory counted for it)
    kept = getattr(_kept, "pool", None) if mc is not None and not small else None   # (a live chain's passes)
    pool = (kept.take(workers) if kept is not None else _decode_pool(workers)) if mc is not None else None
    pools = [pool]                                   # (a worker process that dies - killed, a bus error reading a
                                                     # network file - breaks the pool: a new one, the movie once more)
    from . import movieio                            # a spinning disk: its files read one at a time, whole, by one
    fetch = movieio.Fetching(lambda: pools[-1], _decode_shm)     # reader thread; the workers decode the bytes
    seq = mc is not None and bool(todo) and fetch.sequential(paths[todo[0]], mc.params.get("movie_read"))
    raw_budget = 0.0
    if seq:
        ahead = workers + 1                          # (the next file read while every worker decodes)
        raw_budget = _raw_ahead_bytes(small)         # files read ahead of the decoders (movieio.Fetching.read_ahead)
    raw_done: dict = {}                              # movie -> MotionCtf done (asked once each)
    disk0 = movieio.disk_reader(paths[todo[0]]).stats() if seq else None
    halt = threading.Event()                         # the GPU loop has stopped (error): the reader stops too
    futs: dict = {}

    def put(x) -> bool:
        while not halt.is_set():
            try:
                q.put(x, timeout=0.5)
                return True
            except queue.Full:
                pass
        _release(x)
        return False

    from concurrent.futures.process import BrokenProcessPool

    lost: dict = {}                                  # movie -> pools that broke while reading it
    order = {m: n for n, m in enumerate(todo)}       # (the reader's order: the earliest pending one broke the pool)

    def submit(k):
        if lost.get(k, 0) >= 2:                      # skipped as unreadable (the GPU loop logs it)
            from concurrent.futures import Future
            futs[k] = Future()
            futs[k].set_exception(OSError("reading it ended its worker process twice"))
            return
        for attempt in range(3):
            try:
                futs[k] = fetch.submit(paths[k], **pp.eer_args(mc.params))
                return
            except BrokenProcessPool:
                renew()
        raise RuntimeError("new movie-reading worker processes broke at once, three times")

    def renew():                                     # new workers; the movies they had not read are read again
        log("a movie-reading worker process ended abruptly: new workers, the movies being read once more")
        pools.append(_decode_pool(workers))
        redo = [k for k, f in futs.items() if f is None or not f.done() or f.cancelled() or f.exception() is not None]
        first = min(redo, key=lambda k: order.get(k, k)) if redo else None
        for k in redo:
            f = futs.pop(k)                          # (submitted again when the reader comes to them)
            if k == first:                           # only the earliest one counts as the one that broke it: the
                lost[k] = lost.get(k, 0) + 1         # others were queued behind it (a movie waiting for the disk
                                                     # reader was skipped as "ended its worker twice" with the culprit)
            if f is not None and not f.done():       # (one still being read ends in the pool it was asked of, the
                f.add_done_callback(_free_decoded)    # broken one - never in the new one, movieio.Fetching.submit:
                                                     # its frames freed if it decoded)

    def result(i):
        while True:
            try:
                return futs.pop(i).result()
            except BrokenProcessPool:
                futs[i] = None                       # (counted by renew)
                renew()
                submit(i)

    def reader():                                    # keeps `ahead` movies decoding ahead, in order
        try:
            for n, i in enumerate(todo):
                for k in todo[n:n + ahead]:
                    if k not in futs and mc is not None and not project.done(mc, k):
                        submit(k)
                if raw_budget:                       # the disk goes on to the next files while the decoders and
                    nxt = []                         # the GPU loop are busy (a GPU stall no longer stops the disk)
                    for k in todo[n + ahead:n + ahead + RAW_AHEAD_MOVIES]:
                        if k not in raw_done:
                            raw_done[k] = project.done(mc, k)
                        if not raw_done[k] and k not in futs:
                            nxt.append(paths[k])
                    fetch.read_ahead(nxt, raw_budget, mc.params.get("movie_read"))
                if (stop is not None and stop.is_set()) or halt.is_set():
                    break
                if rpool is not None and extract_reads(project, ej, i):
                    read_ahead(rpool, project, rmic, i)
                if i not in futs and mc is not None and not project.done(mc, i):
                    submit(i)                        # (dropped by renew)
                if i in futs:
                    sf = None
                    for attempt in range(2):
                        try:
                            name, shape, dt = result(i)
                        except (OSError, ValueError, EOFError) as e:      # an unreadable movie: skipped by the GPU loop
                            sf = e
                            break
                        try:
                            sf = _open_decoded(name, shape, dt)
                            break
                        except (OSError, ValueError, TypeError) as e:     # its block was gone before this opened it:
                            sf = OSError(f"its decoded frames were gone before they could be opened "   # this movie is
                                         f"({type(e).__name__}: {e})")    # read once more, then skipped as unreadable
                            _release_name(name)
                            if attempt == 0:
                                log(f"movie {i}: the decoded frames could not be opened ({type(e).__name__}); reading it again")
                                submit(i)
                    if not put((i, sf)):
                        return
                elif not put((i, None)):
                    return
            put(None)
        except BaseException as e:                   # the GPU loop raises it instead of waiting forever
            put(e)

    from . import bgthreads                          # (joined in the finally below: a block it decoded after the queue
    rd = bgthreads.start(reader, name="movies-reader", stop=halt.set)    # was emptied would stay in /dev/shm)
    cut = [False]                                    # (interrupted - a signal's exception: the joins left to exit)
    clean = False                                    # (the GPU loop ended without an error and the writes are done)
    t0 = time.time()
    tm = dict(wait_for_reader=0.0, motion_ctf=0.0, pick=0.0, extract=0.0)   # (several GPUs: summed over the workers)
    lk = threading.Lock()                            # the counters, the log lines and progress, from every worker
    cnt = dict(n=0, rejected=0)
    per_dev = [0] * len(devs)

    def lap(k, t):
        with lk:
            tm[k] += time.time() - t
        return time.time()

    skipped: list = []                               # movies that could not be read (logged, not fatal ...
    why_first: list = []                             # ... unless the first NONE_READ_STOP all fail: NoMoviesProcessed)
    n_frames = [_most_frames(project, mc) if mc is not None and not refit else 0]   # a movie with far fewer: cut
                                                                                     # short (a refit reads micrographs)
    t_start, last_log, last_refresh = time.time(), [time.time()], [time.time()]
    gate = _InOrder(todo) if multi and pj is not None and _shape_open(project, pj) else None
    errors: list = []
    log(f"{len(todo)} of {len(movie_ids)} movies to do" + (f" on {multigpu.describe(devs)} ({workers} movie-reading "
                                                         "processes)" if multi and mc is not None else
                                                         f" on {multigpu.describe(devs)}" if multi else "")
        + ("; movies read one at a time (spinning disk)" if seq else ""))

    from . import progress as _prog                  # the job's progress.json (when it is timed: project.run_log):
    steps = (_prog.Steps(len(todo), "micrographs", last=True) if _prog.active() and todo and finish_jobs   # the
             else None)              # rail's "123 of 544" (one run; a live / following job's passes say it otherwise)

    first_beat = None
    t_first = [None]

    def counted(k, figs):                            # a movie through the whole chain
        with lk:
            cnt["n"] += 1
            per_dev[k] += 1
            n = cnt["n"]
            if n == 1:                               # the pace counts from the first micrograph: it carries the
                t_first[0] = time.time()             # start-up (47 s against 5 s a movie after it)
                if first_beat is not None:
                    first_beat.stop()
                if steps is not None:
                    steps.rebase(1)
            if progress:
                progress(n, len(todo))
            if steps is not None:
                steps(n)
            if n == 5 or (time.time() - last_refresh[0] > 60 and n < len(todo)):   # numbers + overview so far
                last_refresh[0] = time.time()
                for j in jobs:
                    if j.type in MOVIE_JOBS:
                        figs.submit(_refresh, project, j, *(count(n, len(todo)) if count else (n, len(todo))))
            if time.time() - last_log[0] > 30 or n == len(todo):   # the run log: a line every ~30 s
                last_log[0] = time.time()
                el = time.time() - t_start
                pace = (time.time() - t_first[0]) / (n - 1) if n > 1 else None     # (without the first one's start-up)
                log(f"{n}/{len(todo)} movies, {el / n:.2f} s per movie"
                    + (f", ~{pace * (len(todo) - n) / 60:.1f} min left" if pace is not None and n < len(todo) else ""))

    had_mics = mc is not None and _has_micrographs(project, mc)

    def skip(i, why):
        stem = project.movie(i)["stem"]
        with lk:
            skipped.append(stem)
            why_first.append(why)
            fail = (mc is not None and not had_mics and cnt["n"] == 0
                    and len(skipped) >= min(NONE_READ_STOP, len(todo)))
        log(f"skipped {stem}: {why}")
        if fail:                                     # nothing went through: a setting, not a bad file
            raise NoMoviesProcessed(none_read_message(len(skipped), len(todo), why_first))

    def gpu_loop(k, dev, figs, io):                  # one GPU's worker: movies from the reader until it ends
        if multi:
            multigpu.start_device(dev)
        cur = None
        try:
            while not halt.is_set():
                io.check()
                t = time.time()
                try:
                    item = q.get(timeout=0.5) if multi else q.get()
                except queue.Empty:
                    continue
                t = lap("wait_for_reader", t)
                if item is None:
                    if multi:
                        q.put(None)                  # (the other workers end too)
                    break
                if isinstance(item, BaseException):
                    raise RuntimeError("reading movies failed") from item
                i, sf = item
                try:
                    if isinstance(sf, BaseException):
                        skip(i, f"cannot read it ({type(sf).__name__}: {sf})")
                        continue
                    cur = None if sf is None else sf[0]
                    nf = None if sf is None else frames_of(sf[1].shape)
                    if mc is not None and nf and n_frames[0] and nf < 0.8 * n_frames[0]:
                        skip(i, f"{nf} frames, the others {n_frames[0]} (cut short?)")   # a truncated file (a TIFF
                        continue                                                       # cut short reads as short)
                    if mc is not None:
                        try:
                            _motion_fitting(project, mc, i, None if sf is None else sf[1], dev, log, figs, io)
                            _completed_movie(project, i, log)
                            if not refit:
                                with lk:
                                    n_frames[0] = max(n_frames[0], nf or 0)
                        except (OSError, ValueError, TypeError, EOFError) as e:   # e.g. a truncated download
                            skip(i, f"{type(e).__name__}: {e}")
                            continue
                        t = lap("motion_ctf", t)
                    sf = item = None                 # frames are on the GPU by now: free the shared block
                    _release(cur)
                    cur = None
                    w = _mem_write.pop((mc.id, i), None) if mc is not None else None
                    if w is not None and i not in _mem:
                        w.result()                   # (a micrograph not kept in memory is read from its file and row;
                                                     # Curate / the panel's limits judge a row not written yet from
                                                     # the values noted in memory: curate.note_pending)
                    if cj is not None and not curate.accepted(project, cj, i):
                        with lk:
                            cnt["rejected"] += 1     # left out by the Curate job: no picks, no particles
                        continue
                    if lgate is not None and not lgate.accepted(i):
                        continue                     # outside the micrograph panel's limits: not carried forward
                    if pj is not None and int(i) in reuse_picks and project.done(pj, i):
                        pass                         # (kept: its particles keep their uids - remake_forget)
                    elif pj is not None:
                        if gate is not None:
                            gate.wait(i, halt)
                        process_movie_pick(project, pj, i, log=log, figures=figs, io=io if multi else None)
                        if gate is not None and gate.open and not _shape_open(project, pj):
                            gate.chosen()
                        t = lap("pick", t)
                    if ej is not None:
                        process_movie_extract(project, ej, i, io=io)
                        t = lap("extract", t)
                    counted(k, figs)
                finally:
                    sf = item = None
                    _release(cur)
                    cur = None
                    if gate is not None:
                        gate.done(i)
                    if rpool is not None:            # (read ahead and not used: its movie skipped)
                        drop_ahead(project, rmic, i)
        except BaseException as e:                   # noqa: BLE001 - several GPUs: raised by the run once the other
            if not multi:                            # workers have stopped after their current movie
                raise
            with lk:
                errors.append(e)
            halt.set()
        finally:
            _release(cur)
            if multi:
                _mem.clear()                         # (this worker's micrograph and picks off its GPU)
                _mem_picks.clear()
                _pick_writes.clear()
                _mem_write.clear()

    if _prog.active() and todo and mc is not None:   # (a run log line every 30 s before the first one is done)
        first_beat = _prog.Beat(log, "starting the movie workers and making the first micrograph", "[motion]").start()
    low0 = pp.low_memory()                           # (a run started again after a GPU out-of-memory error: in low-
    if mc is not None and mc.params.get("gpu_low_memory") and not low0:     # memory mode from its first movie;
        pp.low_memory(True)                                                 # livesession _retry)
        log("[memory] low-memory mode: the previous run ran out of GPU memory")
    try:
        with ThreadPoolExecutor(1) as figs, _Writer() as io:     # one writer: catalog order kept
            if multi:
                multigpu.warm_up(devs)               # (lazily loaded backend parts, on this thread first)
                threads = [bgthreads.start(gpu_loop, args=(k, d, figs, io), name=f"movies-gpu{k}", stop=halt.set)
                           for k, d in enumerate(devs)]
                try:
                    for th in threads:
                        th.join()
                except BaseException as e:           # (interrupted: a signal's exception on a cluster node, Ctrl+C) the
                    halt.set()                       # workers end their movie; waited for here only on an error - an
                    if not bgthreads.interrupted(e):     # interruption leaves the wait to bgthreads at exit, after the
                        bgthreads.join_all(threads, timeout=120)  # caller's cleanup (a node runner's last copy)
                    raise
                if errors:
                    raise errors[0]
            else:                                    # one device: made current here too (gpus "1" run inline -
                with gpu.use(devs[0]):               # api, MCP, Session - ran on gpu.default(), GPU 0)
                    gpu_loop(0, devs[0], figs, io)
            t = time.time()
        io.check()                                       # a failed write (e.g. a full disk) fails the run
        tm["writes_after_last"] = time.time() - t
        clean = True
    except BaseException as e:
        cut[0] = bgthreads.interrupted(e)
        raise
    finally:
        halt.set()
        if finish_jobs:                                  # (a live job's passes keep it; an inline run's next job in this
            pp.low_memory(low0)                          # process starts as it was)
        if first_beat is not None:
            first_beat.stop()
        while True:                                      # blocks the reader decoded but the loop did not use
            try:
                _release(q.get_nowait())
            except queue.Empty:
                break
        # _mem / _mem_picks / _mem_write are _ThreadDicts: these clears touch only this thread's entries, so GPU
        # workers left running by an interruption (joined at exit by bgthreads) keep theirs and clear them themselves
        # in their own finally (gpu_loop). Only release pending CTFs from this job.
        _mem.clear()
        _mem_picks.clear()
        _pick_writes.clear()
        _mem_write.clear()
        if mc is not None:
            with _lock:
                key = _ck(project, mc)
                for cache in (_mem_ctf, _mem_phase):
                    for k in [k for k in cache if k[:2] == key]:
                        cache.pop(k)
            curate.forget_pending(mc)             # (a row a failed write left noted)
        _sel_cache.clear()
        _rc_cache.clear()
        fetch.close()                                # (files not read yet: not read)
        if rpool is not None:                        # no read starts after this (read_ahead: the pool shut), then
            rpool.shutdown(wait=False, cancel_futures=True)      # none is left held (a read running on a hung network
            drop_ahead(project, rmic)                            # drive is not waited for: the node still reports)
        for pool in pools[:-1]:
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
        pool = pools[-1]
        # a live chain's pass that ended clean with every decode taken (the reader's last put came after its last
        # submit; a stop leaves some pending): its workers go on to the next pass instead of being ended and started
        # again (_KeptPool) - any other end as before
        if pool is not None and kept is not None and clean:
            rd.join(5)                               # (the reader has ended: nothing is submitted after this look)
        if pool is not None and kept is not None and clean and not rd.is_alive() and \
                all(f is not None and f.done() for f in list(futs.values())):
            kept.give(pool, workers)
        elif pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        bgthreads.stop_join(rd, halt.set, timeout=2 if cut[0] else 60)   # (the reader's last put: halt makes it
                                                         # free what it holds; interrupted: no long wait here, see above)
        while True:
            try:
                _release(q.get_nowait())
            except queue.Empty:
                break
        if pool is not None:
            for f in list(futs.values()):
                if f.done() and not f.cancelled() and f.exception() is None:
                    _release_name(f.result()[0])
        if mc is not None and (skipped or mc.params.get("unreadable")):
            _note_unreadable(project, mc, skipped)
    if ej is not None and not (stop is not None and stop.is_set()):
        for _ in range(3):                           # a batch chain: the collection found tilted during this run -
            try:                                     # its micrographs extracted before that get their planes now
                redo = steep_redo(project, project.job(ej.id))
            except Exception as e:                   # noqa: BLE001 - local defocus never fails a job
                log(f"{ej.name}: steep local-defocus planes not checked ({e!r})")
                break
            if not redo:
                break
            _run(project, [project.job(j.id) for j in jobs], redo, log, stop=stop, finish_jobs=False)  # (its start
                                                     # forgets their Extract rows and keeps their picks: same uids)
    if finish_jobs:
        for j in jobs:
            finish(project, j)
            if j.type == "MotionCtf" and cnt["n"] >= 3:          # (the next job's time left: motion_prior)
                try:
                    project.write_summary(j, dict(project.summary_of(j), per_movie_s=round((time.time() - t0) / cnt["n"], 2)),
                                          audited=False)
                except Exception:                    # noqa: BLE001 - a time estimate's record never fails the job
                    pass
    n = cnt["n"]
    if disk0 is not None:                            # the share of the stage the disk spent reading movies (sequential
        busy = movieio.disk_reader(paths[todo[0]]).stats()[0] - disk0[0]    # reading: near 1 = the disk sets the pace)
        tm_disk = dict(disk_busy=round(busy / max(time.time() - t0, 1e-6), 2))
    else:
        tm_disk = {}
    return dict(processed=n, of=len(todo), **({"rejected_by_curate": cnt["rejected"]} if cj is not None else {}),
                **tm_disk,
                **({"left_out_by_limits": len(lgate.left)} if lgate is not None else {}),
                seconds=round(time.time() - t0, 1),
                per_movie_s=round((time.time() - t0) / max(n, 1), 2),
                stage_s_per_movie={k: round(v / max(n, 1), 2) for k, v in tm.items()},
                **(dict(gpus=len(devs), movies_per_gpu=per_dev) if multi else {}))


MOTION_SAME = ("patches", "ctf", "bin", "dose_weight", "gpus", "junk_mask", "figures")     # settings that set a movie's cost


def motion_prior(project, mc, todo) -> float | None:
    """Seconds the micrograph stage of `mc` will take for its movies (those of `todo` it has not made) from the project's finished MotionCtf jobs made with
    the same cost settings (the median of their per-movie seconds), None without one: the whole job's time left is then
    not known before the stage starts."""
    try:
        n = len([i for i in todo if not project.done(mc, i)])
        vals = []
        for r in project.jobs("MotionCtf").to_dict("records"):
            if int(r["id"]) == mc.id or r["status"] != "finished":
                continue
            j = project.job(int(r["id"]))
            per = project.summary_of(j).get("per_movie_s")
            if per and all(j.params.get(k) == mc.params.get(k) for k in MOTION_SAME):
                vals.append(float(per))
        return float(np.median(vals[-3:])) * n if vals and n > 0 else None
    except Exception:                                # noqa: BLE001 - a time estimate never fails the job
        return None


def frames_of(shape) -> int:
    """Frames of a decoded movie of this shape: (n, ny, nx) -> n; a single image (ny, nx) -> 1 (not its height: the
    cut-short check compared micrographs' heights with the frames of the job's first movie)."""
    return 1 if len(shape) == 2 else int(shape[0])


def _most_frames(project: Project, mc: Job) -> int:
    """The most frames any of the MotionCtf job's micrographs had (0: none yet)."""
    with project._db() as c:
        rows = c.execute("SELECT meta FROM micrographs WHERE job_id=?", (mc.id,)).fetchall()
    best = 0
    for (m,) in rows:
        try:
            best = max(best, int(json.loads(m or "{}").get("frames") or 0))
        except (ValueError, TypeError, AttributeError):
            pass
    return best


NONE_READ_STOP = 5      # a MotionCtf run whose first this-many movies all fail, with no micrograph made before, stops


class NoParticles(RuntimeError):
    """An Extract run that ended with no particles (the micrograph panel's limits left out every micrograph, or the
    picks kept none). It used to end "finished" with 0, and the jobs after it failed with KeyError: 'x_a'."""


class NoMoviesProcessed(RuntimeError):
    """A MotionCtf run that could process none of its first movies. Each was skipped as unreadable before (a missing or
    wrong-size gain, a pixel size that gives no frequencies: every movie of a run), and the job ended "finished" with
    0 micrographs and no warning - a live session then counted every movie as done."""


def none_read_message(n: int, of: int, reasons: list) -> str:
    """The run's error: how many failed, the commonest reason, and what usually causes it."""
    from collections import Counter
    top, k = Counter(reasons).most_common(1)[0]
    hint = ("the gain reference (the gain setting: its path, and that it is the gain of these movies, same size or 2x)"
            if "gain" in top.lower() else
            "the movies themselves (complete files, the right format / pattern), the gain reference and the pixel "
            "size")
    return (f"none of the first {n} of {of} movies could be processed ({k} x: {top}). Every movie failing the same "
            f"way points to a setting, not to bad files: check {hint}, then run it again.")


def _has_micrographs(project: Project, mc: Job) -> bool:
    """Has this MotionCtf job made a micrograph already (an earlier run, or a resumed one)?"""
    with project._db() as c:
        return c.execute("SELECT 1 FROM micrographs WHERE job_id=? LIMIT 1", (mc.id,)).fetchone() is not None


def _completed_movie(project: Project, movie_id: int, log=print):
    """A movie read complete whose file grew since its Import registered it (taken in while still being written): its
    record is taken again, with an audit entry (integrity.completed_after_registration). Never fails the run."""
    try:
        from . import integrity
        p = project.movie(movie_id)["path"]
        if integrity.completed_after_registration(project, p):
            log(f"{os.path.basename(p)}: registered while it was still being written - recorded again complete "
                "(audit: file.completed_after_registration)")
    except Exception as e:                           # noqa: BLE001 - the audit trail never fails a run
        log(f"[audit] {movie_id}: completed movie not recorded again ({type(e).__name__}: {e})")


def changed_since_made(project: Project, movie_ids) -> dict:
    """{movie id: how} of movies whose file differs from its record (integrity.changed_input: the size / time its
    Import registered, or recorded again complete) - a movie overwritten after its micrograph was made. A remake
    (a new gain estimate) must not read it: the micrograph would be another movie's content under this one's name."""
    out = {}
    try:
        from . import integrity
        for m in movie_ids:
            how = integrity.changed_input(project, project.movie(int(m))["path"])
            if how and how != "missing":
                out[int(m)] = how
    except Exception:                                # noqa: BLE001 - no record (integrity off): as before
        return out
    return out


def _note_unreadable(project: Project, mc: Job, skipped: list):
    """The MotionCtf job's parameter `unreadable` {stem: runs that could not read it}: a live session stops queueing
    the job again for a movie it failed to read twice (a corrupt file; once may be a file still being written), and
    the page names them. A movie read since is taken off."""
    ur = mc.params.get("unreadable") or {}
    ur = {k: int(v) for k, v in ur.items()} if isinstance(ur, dict) else {k: 1 for k in ur}   # (a list: an older merge)
    for s in skipped:
        ur[s] = ur.get(s, 0) + 1
    if ur:
        with project._db() as c:
            ok = {r[0] for r in c.execute("SELECT v.stem FROM micrographs m JOIN movies v ON v.id = m.movie_id "
                                          "WHERE m.job_id=?", (mc.id,))}
        ur = {k: v for k, v in ur.items() if k not in ok}
    project.update_params(mc, unreadable=ur)


def draw_figure(project: Project, job, movie_id: int) -> str:
    """Control figure of one micrograph of a MotionCtf or Pick job (jobs/<job>/figures/<stem>.png), drawn now if
    it is not there: motion + CTF are computed again from the movie (~3 s warm), picks from the stored micrograph."""
    job = project.job(job)
    mv = project.movie(movie_id)
    path = job.figure(mv)
    if job.type != "MotionCtf":
        return path if os.path.exists(path) else _draw_figure(project, job, mv, movie_id, path, None)
    for _ in range(3):                               # a MotionCtf figure is of the micrograph's current result (its
        token = _fig_token(job, mv)                  # Stats file): one of an earlier result is drawn again, one
        if figure_is_current(job, mv, path, token):  # drawn while the micrograph was made again is drawn once more
            return path
        if render_current(job, mv, token, lambda p: _draw_figure(project, job, mv, movie_id, p, token)):
            return path
    if not figure_is_current(job, mv, path):         # (made again each time it was drawn, or its Stats unreadable)
        raise RuntimeError(f"the figure of {mv['stem']} could not be drawn for its current result")
    return path


def _draw_figure(project: Project, job, mv: dict, movie_id: int, path: str, token) -> str:
    if job.type == "MotionCtf" and job.params.get("refit_from"):      # a CTF refit: its fit again from the micrograph
        from .plots_preprocess import movie_figure
        s, mic, _, _, _ = _refit_mic(project, job, mv)
        fit = _fit_ctf(project, job, s, mv, mic, True, lambda *a: None)
        movie_figure(path, _cpu(mic), fit, title=mv["stem"])
    elif job.type == "MotionCtf":
        from .plots_preprocess import movie_figure
        kept = kept_figure(job, movie_id, token)     # (kept in this process of this result: what the figure reads)
        if kept is not None:
            import copy
            mic, fit, frc_eo = kept[0], copy.copy(kept[1]), kept[2]
        else:
            s, fr, mic, fit, t = _motion(project, job, mv, log=lambda *a: None,
                                         gain_orientation=job.params.get("gain_orientation"))
            frc_eo = pp.frc(*mic.halves, mic.apix, n_shell=120) if mic.halves else None
            mic = _cpu(mic)
        if fit.patch and not fit.patch.get("applied") and pp.steep_believed(fit.patch, tilt_verdict(project, job)):
            fit.patch = dict(fit.patch, applied=True)    # (a steep plane its particles get: a tilted collection)
        movie_figure(path, mic, fit, title=mv["stem"], frc_eo=frc_eo)
    elif job.type == "Pick":
        from .plots_preprocess import picks_figure, regions_figure
        s = pick_settings_of(job.params)
        mic_job = project.job(job.params["micrographs"])
        img, apix, ctf = _load_mic(project, mic_job, movie_id)
        pimg = img                                   # (the image it picked on; regions from the raw one)
        if pickon.wanted(job.params) and job.params.get("denoise_job"):
            pimg = pickon.image(project, project.job(int(job.params["denoise_job"])), movie_id, img)
        fil = s.filament_width_a > 0                 # (filaments: traces cut on contamination, as picked)
        c = pick_candidates(project, s, pimg, apix, ctf, optics_of(project, mic_job), keep_maps=True,
                            seed=noise_seed(mv["stem"]), artefacts=pimg is img,
                            regions=regions_for(project, mic_job, movie_id, img, apix, s.dark)
                            if fil and s.region_filter else None)
        if fil:                                      # the traces and segment centres
            from .filament import filaments_figure
            filaments_figure(path, c, mv["stem"])
            return path
        z = project.picks(job, movie_id)
        # the job's stored candidates and their kept mask (another threshold after rethreshold) on this picking's
        # maps: a job picked by an earlier build keeps its own candidates in the figure
        th = float(z["threshold"])
        sc = np.asarray(z.get("score", np.zeros(len(z["xy_a"]), np.float32)))   # (no rows yet: none drawn)
        c = pk.Candidates(np.asarray(z["xy_a"]), sc, np.asarray(z.get("local_std", sc)),
                          np.asarray(z.get("local_mean", sc)), c.work)
        keep = np.flatnonzero(np.asarray(z["keep"], bool))
        picks_figure(path, c, keep, s.diameter_a, th, title=mv["stem"])
        if s.region_filter:
            rm = rg.region_map(img, apix, dark=s.dark, keep_input=True)
            ok = (np.asarray(z["region"]) if "region" in z else rm.ice_margin(c.xy_a, 0.5 * s.diameter_a)) >= s.region_min
            regions_figure(path[:-4] + "_regions.png", rm.binned.cpu().numpy(), rm.binned_apix, rm.classes(), rm.area(),
                           c.xy_a[keep], c.xy_a[~ok], s.diameter_a, title=mv["stem"])
    else:
        raise ValueError(f"no per-micrograph figures for {job.type} jobs")
    return path


def rebuild(project: Project, job, log=print) -> dict:
    """Make a purged job's micrographs / particle stacks again from its recorded parameters (its input jobs must
    still have their data: rebuild those first)."""
    job = check_rebuild(project, job)
    return run(project, [job], log=log)


def _job_movies(project: Project, job: Job) -> list[int]:
    from .project import PER_MOVIE
    with project._db() as c:
        return [r[0] for r in c.execute(f"SELECT movie_id FROM {PER_MOVIE[job.type]} WHERE job_id=?", (job.id,))]


def check_rebuild(project: Project, job) -> Job:
    """The job, if rebuild can make its files again: nothing is changed before the run, which writes each movie's
    files again and replaces its catalog row; a purged job's movie counts as done once its file exists, and the
    purged flag is cleared when every movie is (finish). A failed rebuild leaves the job purged and can be repeated."""
    from .project import REBUILDABLE
    job = project.job(job)
    if job.type not in REBUILDABLE:
        raise ValueError(f"nothing to rebuild for {job.type} jobs")
    if not job.params.get("purged"):
        raise ValueError(f"{job.name} was not purged")
    if project.is_running(job):
        raise ValueError(f"{job.name} is running")
    for i in job.inputs:
        if project.job(i).params.get("purged"):
            raise ValueError(f"{job.name} needs {project.job(i).name}, which is purged: rebuild that first")
    return job
