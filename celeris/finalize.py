# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Finalize with what is done: a stopped (cancelled) or failed movie / picking job ended as finished on the micrographs it
has made, picked or extracted, so the jobs after it take it as any finished job.

What it does (finalize_job): the tail check a resume does (pipeline.verify_tail: its last outputs that are missing or
cut short, or whose table rows disagree with the catalog, are dropped - not made again -, table rows without a catalog
row and dead processes' temporary files go), then the job's own end-of-run step on what it has (pipeline.finish for
MotionCtf / Pick / Extract: consolidated tables, micrographs.npz, summary, figures, the exports it asked for, duplicates
and re-centring reports; the pickers' end for DeepPick / FilamentNet / TemplateMatch: tables closed, counts, a threshold
changed on the page applied), status finished. The record: params and summary `finalized` {at, done, total, unit,
from_status, error, dropped, why, orphans, tmp_removed} and a summary warning "finalized partial: 37 of 60 movies"
(the job page's checks and the job list's "partial" tag).

Rules:
  - offered for FINALIZABLE types only, when the job is stopped or failed, its process has ended (a stop takes up to
    15 s), its cluster work is over, and it has at least one output that passes the tail check;
  - its inputs must be finished: a stopped / failed finalizable input is finalized first (chain=True; the dashboard's
    dialog names it), any other unfinished input refuses - a finished job never stands on an unfinished input;
  - the job of a Live stage is refused while the session runs (a stage running or paused); with the session stopped
    the job stops being its stage's job (the card asks for another) and loses the session's live settings;
  - a finalized job is final. Resume (scheduler.resume_job, and the page's Continue) opens it again only while no
    started job uses it (reopen_refusal: running / finished jobs on it, or a stopped movie job that resumes from what it
    made of it); otherwise make a new job for the rest.
"""
from __future__ import annotations

import time

from .project import SET_JOBS, Job, Project

FINALIZABLE = ("MotionCtf", "Pick", "DeepPick", "FilamentNet", "TemplateMatch", "Extract")
PICKERS_OWN_END = ("DeepPick", "FilamentNet", "TemplateMatch")   # not pipeline.finish: their run functions end them
UNIT = dict(MotionCtf="movies")                                   # the others: micrographs
GATES = SET_JOBS   # an input that only chose the micrographs (a Live panel's Curate may
                                                   # stay waiting / running): the job's outputs do not depend on its state


def unit_of(j: Job) -> str:
    return UNIT.get(j.type, "micrographs")


def counts(project: Project, j: Job) -> tuple[int, int | None]:
    """(done, total): the micrographs it has made / picked / extracted (catalog rows) and that plus what its input
    has that it would still take by its own rules (pipeline.pending: its gate, panel limits, purged and unreadable
    movies left out). total None when it cannot be told."""
    from . import pipeline as pl
    done_ids = pl._done_ids(project, j)
    done = len(done_ids)
    try:
        if j.type == "TemplateMatch":
            mj = project.job(int(j.params["micrographs"]))
            ids = [int(m) for m in project.micrographs(mj)["movie_id"] if int(m) not in done_ids]
            tk = pl._takes(project, [j], ids, log=None, write=False, subset=True)
            return done, done + len(tk["ids"])
        pv = pl.pending(project, j)
        return done, (None if pv is None else done + int(pv["todo"]))
    except Exception:                                # noqa: BLE001 - a count for the message, never a refusal
        return done, None


def partial_text(rec: dict) -> str:
    """"37 of 60 movies" (or "37 movies" when the total is unknown)."""
    d, t, u = int(rec.get("done") or 0), rec.get("total"), rec.get("unit") or "micrographs"
    return f"{d:,} of {int(t):,} {u}" if t is not None else f"{d:,} {u}"


def warning_text(rec: dict) -> str:
    t = rec.get("total")
    word = "partial" if t is None or int(rec.get("done") or 0) < int(t) else "after it was " + (
        "stopped" if rec.get("from_status") == "cancelled" else "failed")
    head = f"finalized {word}: {partial_text(rec)}"
    tail = (f" - it was {'stopped' if rec.get('from_status') == 'cancelled' else 'failed'} and finalized with what it "
            "had done; the jobs after it take only these. Make a new job for the rest")
    if rec.get("dropped"):
        tail += f" ({len(rec['dropped'])} cut-short last output(s) dropped: {', '.join(rec['dropped'][:5])})"
    return head + tail


def stamp(summ: dict, rec: dict) -> dict:
    """A finalized job's summary: the record, its text as a flat key (the job list carries flat keys only:
    finalized_partial, "37 of 60 movies") and the warning (once)."""
    summ["finalized"] = rec
    summ["finalized_partial"] = partial_text(rec)
    summ["warnings"] = [w for w in (summ.get("warnings") or []) if not str(w).startswith("finalized ")] \
        + [warning_text(rec)]
    return summ


def _inputs(project: Project, j: Job) -> list[Job]:
    return [project.job(int(i)) for i in j.inputs]


def _own_refusal(project: Project, j: Job) -> str | None:
    """Why this job itself cannot be finalized (its inputs aside); None when it can."""
    from .cluster import unsettled
    from .scheduler import _process_ending
    if j.type not in FINALIZABLE:
        return f"{j.type} jobs are not finalized (only {', '.join(FINALIZABLE)})"
    if j.status not in ("failed", "cancelled"):
        return (f"{j.name} is {j.status}: only a stopped or failed job is finalized"
                + (" (it is final already)" if j.status == "finished" and j.params.get("finalized") else ""))
    if unsettled(j):
        return (f"{j.name}'s cluster job {j.params.get('cluster_id')} may still run there: finalize it when the "
                "cluster has ended it")
    if _process_ending(project, j):
        return f"{j.name}'s process {j.params.get('run_pid')} is still ending: in a moment"
    why = live_refusal(project, j)
    if why:
        return why
    if not counts(project, j)[0]:
        return f"{j.name} has made nothing to keep: Resume or Restart it"
    return None


def live_refusal(project: Project, j: Job) -> str | None:
    """The job of a stage of a Live session that runs (a stage running or paused): finalizing it would end a job the
    session may start again for its next movies."""
    from . import livesession as ls
    import os
    if not os.path.exists(ls.path(project)):
        return None
    d = ls.load(project)
    mine = [k for k, s in d["stages"].items() if s.get("job") == j.id]
    on = [k for k, s in d["stages"].items() if s.get("state") in ("running", "paused")]
    if mine and on:
        stage = ls.NAMES.get(mine[0], mine[0])
        return (f"{j.name} is the job of the Live session's {stage} stage and the session runs ({', '.join(on)}): stop "
                f"the session on the Live page first (or give the stage another job), then finalize it")
    return None


def chain_of(project: Project, j: Job) -> tuple[list[Job], str | None]:
    """The stopped / failed finalizable jobs upstream of j that must be finalized before it (upstream first), and a
    refusal when an input cannot become finished (running, queued, waiting, or stopped and not finalizable)."""
    out, seen = [], set()

    def walk(k: Job) -> str | None:
        for u in _inputs(project, k):
            if u.id in seen or u.status == "finished" or u.type in GATES:
                continue
            seen.add(u.id)
            if u.status in ("failed", "cancelled") and u.type in FINALIZABLE:
                why = walk(u)
                if why:
                    return why
                why = _own_refusal(project, u)
                if why:
                    return f"its input {u.name} cannot be finalized first: {why}"
                out.append(u)
            elif u.status in ("failed", "cancelled") and u.params.get("made_by") is not None:
                continue                              # made by another job's process (an ImportMicrographs' Import)
            else:
                return (f"its input {u.name} is {u.status}: a finalized job stands on finished inputs - "
                        + ("let it finish or stop it first" if u.status in ("running", "queued", "waiting")
                           else "it cannot be finalized"))
        return None
    why = walk(j)
    return out, why


def plan(project: Project, ref) -> dict:
    """What finalize_job would do, changing nothing: {job, can, why, done, total, unit, text, drop {stem: reason},
    orphans, chain: [{job, done, total, unit, drop}]} - the dashboard's dialog and the menu item's count."""
    with project.batch():                            # one catalog connection (finalize_job)
        return _plan(project, ref)


def _plan(project: Project, ref) -> dict:
    from . import pipeline as pl
    j = project.job(ref)

    dropped: dict = {}                               # job id -> movie ids it would drop (its inputs' drops with them)

    def one(k: Job) -> dict:
        done, total = counts(project, k)
        chk = pl.verify_tail(project, k, dry=True) if done else dict(why={}, orphans=0, kept=0, redone_ids=[])
        why = dict(chk["why"])
        gone = _input_drops(project, k, dropped) - set(chk["redone_ids"])
        for m in sorted(gone):
            why[project.movie(m)["stem"]] = DOWN_WHY
        dropped[k.id] = set(chk["redone_ids"]) | gone
        rec = dict(job=k.name, type=k.type, status=k.status, done=done - len(why), total=total, unit=unit_of(k),
                   drop=why, orphans=chk["orphans"])
        rec["text"] = partial_text(rec)
        return rec
    ups, why_up = chain_of(project, j)
    chain = [one(u) for u in ups]
    out = dict(job=j.name, type=j.type, status=j.status, unit=unit_of(j), can=False, why=None, chain=[])
    if j.type not in FINALIZABLE:
        out["why"] = f"{j.type} jobs are not finalized"
        return out
    out.update(one(j) if j.status in ("failed", "cancelled") else dict(done=counts(project, j)[0], total=None, drop={}))
    out["text"] = partial_text(out)
    why = _own_refusal(project, j)
    if why is None and not out["done"]:
        why = f"{j.name}'s outputs all fail the check (cut short or missing): nothing to keep - Resume makes them again"
    out["chain"] = chain
    out["why"] = why or why_up
    out["can"] = out["why"] is None
    return out


def finalize_job(project: Project, ref, chain: bool = True, log=print) -> Job:
    """Finalize a stopped / failed job with what it has done (module docstring). chain: stopped / failed inputs are
    finalized first (False: refused, naming them). Returns the job, finished.
    One catalog connection for the whole of it (Project.batch): each catalog call opened and closed its own before - ~410
    of them for a 10-micrograph chain, each a lock and a journal check on a network file system."""
    with project.batch():
        return _finalize(project, ref, chain, log)


def _finalize(project: Project, ref, chain: bool, log) -> Job:
    j = project.job(ref)
    why = _own_refusal(project, j)
    if why:
        raise ValueError(why)
    ups, why = chain_of(project, j)
    if why:
        raise ValueError(f"{j.name}: {why}")
    if ups and not chain:
        raise ValueError(f"{j.name} stands on {', '.join(u.name for u in ups)}, also stopped: finalize "
                         f"{'them' if len(ups) > 1 else 'it'} first (or finalize with its inputs)")
    dropped: dict = {}
    for u in ups:
        _finalize_one(project, u, log, dropped)
    return _finalize_one(project, j, log, dropped)


DOWN_WHY = "made from a micrograph its input drops (cut short there)"


def _input_drops(project: Project, k: Job, dropped: dict) -> set:
    """Movie ids k has outputs of that a job of the same finalize dropped among k's inputs: made from a cut-short
    micrograph (or from picks of one), so dropped here too - as resume_job forgets them down a chain it resumes."""
    from . import pipeline as pl
    got = set().union(*(dropped.get(int(i), set()) for i in k.inputs)) if k.inputs else set()
    return got & pl._done_ids(project, k) if got else set()


def _finalize_one(project: Project, j: Job, log=print, dropped: dict | None = None) -> Job:
    from . import pipeline as pl
    from .cluster import before_rerun
    j = project.job(j.id)
    why = _own_refusal(project, j)
    if why:
        raise ValueError(why)
    if j.params.get("run_device") == "cluster":     # what its cluster run left taken in first (or followed again)
        back = before_rerun(project, j, log)
        if back is not None:
            raise ValueError(f"{j.name}'s cluster job is followed again ({back.status}): finalize it when it has ended")
        j = project.job(j.id)
    from_status = j.status
    old = project.summary_of(j)
    _, total = counts(project, j)
    chk = pl.verify_tail(project, j, log=log)
    dropped = {} if dropped is None else dropped
    gone = _input_drops(project, j, dropped)
    if gone:                                         # outputs made from what an input of this finalize dropped
        project.forget(j, sorted(gone))
        for m in sorted(gone):
            st = project.movie(m)["stem"]
            chk["redone"].append(st)
            chk["why"][st] = DOWN_WHY
    dropped[j.id] = set(chk["redone_ids"]) | gone
    if j.type == "TemplateMatch":                    # its poses table: rows of micrographs without a catalog row
        _drop_orphan_poses(project, j)
    done = len(pl._done_ids(project, j))
    if not done:
        raise ValueError(f"{j.name}: its outputs all failed the check (cut short or missing) - nothing to keep; "
                         "Resume makes them again")
    rec = dict(at=time.time(), done=done, total=total, unit=unit_of(j), from_status=from_status,
               error=str(old.get("error") or j.params.get("cluster_error") or "")[:500], dropped=chk["redone"],
               why=chk["why"], orphans=chk["orphans"], tmp_removed=chk["tmp_removed"])
    ran = (j.params.get("run_started"), j.params.get("run_finished"))
    from .livesession import release, unstage
    upd = release(project, j)                        # an ordinary job again (the session's live / share settings off)
    unstage(project, j)                              # no longer a (stopped) Live stage's job
    project.update_params(j, finalized=rec)
    try:
        j = project.job(j.id)
        if j.type in PICKERS_OWN_END:
            _finish_picker(project, j, when=(from_status,))
        else:
            pl.finish(project, j, "finished", when=(from_status,))
    except Exception:
        project.update_params(project.job(j.id), finalized=None)
        raise
    j = project.job(j.id)
    if ran[0] and ran[1]:                            # the job page's "finished": when it stopped, not the finalize
        project.set_params(j, run_finished=ran[1])
    log(f"[finalize] {j.name}: finished with {partial_text(rec)}"
        + (f"; dropped {', '.join(chk['redone'])} ({'; '.join(chk['why'].values())})" if chk["redone"] else "")
        + (f"; {', '.join(upd)} reset (no Live stage runs it)" if upd else ""))
    return project.job(j.id)


def _drop_orphan_poses(project: Project, j: Job):
    import os
    if not os.path.isdir(os.path.join(j.path, "particles")):
        return
    from . import pipeline as pl
    have = pl._done_ids(project, j)
    tab = project.table(j, "particles")
    extra = sorted(set(int(m) for m in tab.movies()) - have)
    if extra:
        tab.drop(extra)


def _finish_picker(project: Project, j: Job, when: tuple):
    """DeepPick / FilamentNet / TemplateMatch: the end of their run functions on what they have - tables closed, counts
    and the summary's numbers, finished, a threshold changed on the page applied."""
    import os
    from . import pipeline as pl
    from .deeppick import _counts
    from .pickthreshold import catch_up
    for name in ("picks", "particles", "decoys", "searched"):
        if os.path.isdir(os.path.join(j.path, name)):
            project.table(j, name).close()
    fdr_est, fdr_warns = None, []
    if j.type == "TemplateMatch":                    # its picks by the whole job's FDR cut, as its run's end would
        from . import tmfdr                          # (or by z when they were taken as they were made: said so)
        fdr_est, fdr_warns = tmfdr.finish(project, j)
        j = project.job(j.id)
    n, n_cand, n_keep = _counts(project, j)
    old = project.summary_of(j)
    summ = {k: v for k, v in old.items() if k not in ("error", "gpu_wait", "progress", "hint")}
    summ.update(micrographs=n, candidates=n_cand, picks=n_keep, picks_per_micrograph=round(n_keep / max(n, 1), 1))
    if j.type == "FilamentNet":
        from .filamentnet import _filament_count, _threshold_now, zero_warning
        summ["filaments"] = _filament_count(project, j)
        summ["warnings"] = [w for w in (summ.get("warnings") or []) if not str(w).startswith("no filaments traced")]
        if not n_keep:                               # (as its run's end says it)
            summ["warnings"].append(zero_warning(_threshold_now(j)[0], n_cand))
    if j.type == "TemplateMatch":
        import numpy as np
        from .tm2d import _median_or_none, records_rebuilt
        tab = project.pick_table(j)
        if len(tab):                                 # (threshold_by fdr with no cut holding: NULL rows, None)
            summ["threshold"] = _median_or_none(tab["threshold"])
        recs = list(records_rebuilt(project, j).values())
        for key, name in (("depth_spread_a", "depth_spread_median_a"), ("ice_tilt_deg", "ice_tilt_median_deg"),
                          ("dz_median_a", "dz_median_of_micrographs_a"), ("template_b", "template_b_median")):
            v = [r[key] for r in recs if r.get(key) is not None]
            summ[name] = round(float(np.median(v)), 2 if key == "ice_tilt_deg" else 1) if v else None
        if fdr_est is not None:
            from . import tmfdr
            summ["warnings"] = [w for w in summ.get("warnings") or [] if not str(w).startswith(tmfdr.NO_CUT)]
            summ["threshold_by"] = tmfdr.by(j.params)
            summ.update(tmfdr.summary_block(fdr_est))
            if summ["threshold_by"] == "fdr":
                summ["threshold"] = None if fdr_est.get("cut") is None else round(float(fdr_est["cut"]), 4)
                if fdr_est.get("cut") is None and fdr_est.get("note"):
                    summ["warnings"].append(fdr_est["note"])
            else:
                summ.update(tmfdr.z_estimate(project, j, fdr_est, picks=n_keep))
            summ["warnings"] += fdr_warns
    summ.update({k: v for k, v in pl._kept_keys(project, j).items() if k not in summ})
    rec = j.params.get("finalized")
    if rec:
        stamp(summ, rec)
    ran = (j.params.get("run_started"), j.params.get("run_finished"))
    if ran[0] and ran[1]:
        summ["seconds"] = round(float(ran[1]) - float(ran[0]), 1)
    project.set_status(j, "finished", summ, _when=when)
    catch_up(project, j)


def reopen_refusal(project: Project, j: Job) -> str | None:
    """Why a finalized job cannot be resumed (opened again for the rest of its input); None when it can: no started job
    uses what it made (running or finished on it, or a stopped movie job that resumes from what it made of it)."""
    from .scheduler import RESUMABLE
    used = [d for d in (project.job(n) for n in project.dependents(j)) if d.status in ("running", "finished")
            or (d.type in RESUMABLE and d.status in ("failed", "cancelled") and d.params.get("run_started"))]
    if used:
        return (f"{j.name} was finalized and {', '.join(f'{d.name} ({d.status})' for d in used)} used it: it is final - "
                f"make a new {j.type} job for the rest")
    return None
