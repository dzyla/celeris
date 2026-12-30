# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A Pick job's membrane settings changed on the job itself (the Pick page's Membranes tools: threshold, least length,
offset, step, distance band, undecided side, mode), never by a new job - as its score threshold (pickthreshold.py).

What changes without tracing again. A Pick job with membrane on keeps every curve the trace grew (membranes2d.trace_all:
peak, median saliency, length, side-lobe pairs) in data/NNN/Membranes/<stem>.npz, and for membrane "along" the scoring
image (float16), the micrograph's valid area and pixel size beside it. So:

  membrane_threshold, membrane_min_length_a   which curves are kept (membranes2d.select): down to the trace's lower
                                              level (0.5 x the automatic threshold) and STORE_MIN_LENGTH_A (100 A)
  membrane_offset_a, membrane_step_a,         along: the candidates are made again from the kept curves and scored on
  membrane_undecided                          the stored image (membranes2d.along_scored); P(ice) from the stored
                                              region map; the job's threshold rules then keep them (pickthreshold)
  membrane_min_a, membrane_max_a, membrane    trace / avoid / outside / inside: the stored blob candidates' membrane
  (not to or from along)                      columns made again (membranes2d.pick_columns) and their keep with them

The bilayer thickness (and contrast) change the trace itself: a new Pick job. The values hold for every micrograph,
or for one (membrane_mics {stem: {values}}: the page's "this micrograph"); a Pick job run with the same parameters
makes the same picks (tests/test_membranepick.py).

Bookkeeping in the job's parameters (Project.MEMBRANE_KEYS: kept by update_params unless named, as OWNED_KEYS):
membrane_rev (+1 per change), membrane_t, membrane_history (the values before each change: Undo), membrane_applied
{rev, n, t}, membrane_mics. Every picks row has the rev its membrane columns were made at (column mrev). Who writes,
under the job's threshold lock (pickthreshold.lock):

  running job      the dashboard writes the parameters only; the job, before writing each micrograph
                   (pickthreshold.job_write), makes a micrograph read at an older rev again, and while membrane_applied
                   lags membrane_rev it makes every micrograph so far again (reapply); at its end catch_up.
  not running      a process of its own (python -m celeris.membranepick ROOT JOB, started by set_values; progress in
                   data/NNN/membrane_apply.json) makes the micrographs of older revs again, then their keep.

A finished job an Extract already used asks first, as a threshold change does (pickthreshold.state's mode "choice"):
"here" (the same job; particles already cut stay) or cancel."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np

from . import pathmap
from .project import Job, Project

LIVE = dict(membrane_threshold=1.0, membrane_min_length_a=300.0, membrane_offset_a=75.0, membrane_step_a=0.0,
            membrane_min_a=0.0, membrane_max_a=0.0, membrane_undecided="drop")   # values a micrograph may have its own of
MODES_LIVE = ("trace", "avoid", "outside", "inside")    # the mode changes among these on the job (blob candidates kept)
TRACE_KEYS = ("membrane_bilayer_a", "dark", "diameter_a")    # change the trace / candidates: a new Pick job
UNDECIDED = ("drop", "both", "keep")
HISTORY_MAX = 20
APPLY_FILE = "membrane_apply.json"


# ------------------------------------------------------------------------------------------------- the values
def mode(params: dict) -> str:
    from .pipeline import membrane_mode
    return membrane_mode(type("S", (), dict(membrane=params.get("membrane", "off"),
                                            filament_width_a=float(params.get("filament_width_a") or 0)))())


def _clean(k: str, v):
    if k == "membrane_undecided":
        v = str(v or "drop").lower()
        if v not in UNDECIDED:
            raise ValueError(f"membrane_undecided {v!r}: one of {', '.join(UNDECIDED)}")
        return v
    if v is None:
        return LIVE[k]
    v = float(v)
    if not np.isfinite(v):
        raise ValueError(f"{k}: {v}")
    if k == "membrane_threshold":
        return round(max(v, 0.5), 4)
    if k in ("membrane_min_length_a", "membrane_step_a", "membrane_min_a", "membrane_max_a"):
        return round(max(v, 0.0), 2)
    return round(v, 2)


def job_values(params: dict) -> dict:
    """The job's own membrane values (defaults where it has none)."""
    return {k: _clean(k, params.get(k, d)) for k, d in LIVE.items()}


def values(params: dict, stem: str | None = None) -> dict:
    """The values one micrograph is picked with: the job's, with its own (membrane_mics[stem]) over them."""
    v = job_values(params)
    own = (params.get("membrane_mics") or {}).get(stem) if stem else None
    if isinstance(own, dict):
        v.update({k: _clean(k, x) for k, x in own.items() if k in LIVE})
    return v


def rev(params: dict) -> int:
    return int(params.get("membrane_rev") or 0)


def _applied(params: dict) -> int:
    a = params.get("membrane_applied")
    return int(a.get("rev", 0)) if isinstance(a, dict) else 0


def pending(job: Job) -> bool:
    """A membrane change saved that the stored picks do not show yet."""
    return mode(job.params) != "off" and _applied(job.params) < rev(job.params)


def membranes_path(project: Project, job: Job, stem: str) -> str:
    return job.per_movie("Membranes", project.movie_by_stem(stem), ".npz")


# ------------------------------------------------------------------------------------------------- one micrograph
def _score_map(project: Project, job: Job, movie_id: int, path: str) -> dict:
    """An along job's stored scoring image and bounds; a job from before they were kept: made from the micrograph now
    (CPU unless the process has a GPU) and added to its Membranes file."""
    from . import membranes2d as m2
    ex = m2.extras(path)
    if "score_map" in ex and "score_bounds" in ex:
        return ex
    from . import picking as pk
    from .pipeline import PickSettings, _load_mic, along_score_map, optics_of, pick_settings_of
    s = pick_settings_of(job.params)
    mic_job = project.job(job.params["micrographs"])
    img, apix, ctf = _load_mic(project, mic_job, movie_id)
    smap, wa = along_score_map(s, img, apix, ctf, optics_of(project, mic_job))
    ex = dict(score_map=smap, score_wa=np.array([float(wa), wa.x], np.float32),
              score_bounds=np.array(pk.valid_bounds(img), np.int32), score_apix=np.float32(apix))
    with np.load(path) as z:
        cur = {k: z[k] for k in z.files}
    cur.update(ex)
    tmp = path[:-4] + f".tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, **cur)
    pathmap.replace(tmp, path)
    return ex


def mic_columns(project: Project, job: Job, params: dict, movie_id: int, z: dict) -> dict:
    """One micrograph's candidate columns (xy_a and the stored columns, as Project.add_picks takes them) with the
    membrane values params give it now: along - the candidates made again; other modes - the membrane columns of the
    same candidates. auto_th follows (along: below the lowest score; automatic blob: from the candidates the filters
    keep, as process_movie_pick). mrev = the params' rev. Unchanged (but mrev) when the micrograph has no Membranes
    file (picked before membranes were on)."""
    from . import membranes2d as m2
    from .pipeline import along_step, inside_bounds, PickSettings, pick_settings_of
    stem = project.movie(movie_id)["stem"]
    path = job.per_movie("Membranes", project.movie(movie_id), ".npz")
    out = {k: np.asarray(v) for k, v in z.items()}
    n0 = len(out["score"])
    if not os.path.exists(path):
        out["mrev"] = np.full(n0, rev(params), np.float32)
        return out
    md = mode(params)
    v = values(params, stem)
    full = m2.load_all(path)
    mm = m2.select(full, max(v["membrane_threshold"], full.floor), max(v["membrane_min_length_a"], full.floor_length_a))
    diameter = float(params.get("diameter_a") or 0)
    if md == "along":
        s = pick_settings_of(params)
        for k, x in v.items():
            setattr(s, k, x)
        ex = _score_map(project, job, movie_id, path)
        wy, wx = (float(q) for q in ex["score_wa"])
        xy, score, nrm, cur, dec = m2.along_scored(mm, ex["score_map"], wy, wx, v["membrane_offset_a"], along_step(s),
                                                   v["membrane_undecided"])
        n = len(score)
        out = dict(xy_a=xy, score=score, local_std=np.zeros(n, np.float32), local_mean=np.zeros(n, np.float32),
                   inside=inside_bounds(ex["score_bounds"], float(ex["score_apix"]), xy))
        out.update(m2.pick_columns(mm, xy, md, diameter, v["membrane_min_a"], v["membrane_max_a"]))
        out.update(membrane_normal_deg=nrm.astype(np.float32), membrane_decided=dec.astype(np.float32))
        if "region" in z:
            from .regionview import compact_of, ice_values
            out["region"] = ice_values(compact_of(project, job, stem), xy, 0.5 * diameter).astype(np.float32)
        out["auto_th"] = np.full(n, float(score.min()) - 1.0 if n else np.nan, np.float64)
        out["auto_of_ok"] = np.zeros(n, np.float32)
        for k in z:                                  # any other stored column (zeros: as a staged file lacking it)
            if k not in out and k != "keep":
                out[k] = np.zeros(n, np.asarray(z[k]).dtype)
    else:
        out.update(m2.pick_columns(mm, out["xy_a"], md, diameter, v["membrane_min_a"], v["membrane_max_a"]))
        derived = out.get("auto_of_ok")
        derived = bool(derived[0]) if derived is not None and len(derived) else \
            params.get("blob_shape", "disk") == "disk" and not params.get("templates") and not params.get("template_file")
        if derived and n0:                           # the automatic threshold of the scores the filters keep
            from . import picking as pk
            from .pickthreshold import keep_for
            ok = keep_for(job, dict(params, threshold=-np.inf, max_std=np.inf, max_mean=np.inf, upper_threshold=None),
                          out, None)[0]
            auto = float(pk.auto_threshold(np.asarray(out["score"])[ok])) if ok.any() else float("nan")
            out["auto_th"] = np.full(n0, auto, np.float64)
    n = len(out["score"])
    out["mrev"] = np.full(n, rev(params), np.float32)
    return {k: (np.asarray(x, np.float64) if k == "auto_th" else np.asarray(x, np.float32) if k != "xy_a"
                else np.asarray(x, np.float32).reshape(-1, 2)) for k, x in out.items()}     # (auto_th: project.stored_picks)


def _segments(movie):
    from .pickthreshold import _segments as seg
    return seg(movie)


def reapply(project: Project, job, log=None, progress=None) -> dict:
    """Every micrograph whose picks were made at an older membrane rev made again (mic_columns), its keep under the
    job's threshold rules (pickthreshold.keep_for), written in place (Project.add_picks replaces the micrograph's rows);
    membrane_applied = the rev. The caller holds pickthreshold.lock(job) and is the job's one writer. Returns
    {micrographs, changed}."""
    from .pickthreshold import keep_for
    job = project.job(job.id if isinstance(job, Job) else job)
    p = job.params
    r = rev(p)
    tab = project.table(job, "picks")
    z = tab.read()
    segs = _segments(z["movie"]) if len(z.get("score", [])) else []
    seen = {m for m, _, _ in segs}
    todo = [(m, a, b) for m, a, b in segs
            if "mrev" not in z or not len(z["mrev"][a:b]) or int(z["mrev"][a]) != r]
    rows = project.pick_table(job)
    for m in rows["movie_id"].astype(int):           # micrographs with no candidates at all (no rows in the table)
        if int(m) not in seen:
            todo.append((int(m), 0, 0))
    done = 0
    for k, (m, a, b) in enumerate(todo):
        part = {c: v[a:b] for c, v in z.items() if c not in ("movie", "x_a", "y_a")}
        part["xy_a"] = np.stack([z["x_a"][a:b], z["y_a"][a:b]], 1) if "x_a" in z else np.zeros((0, 2), np.float32)
        if not len(part.get("score", [])):
            part.setdefault("score", np.zeros(0, np.float32))
        cols = mic_columns(project, job, p, m, {c: v for c, v in part.items() if c != "keep"})
        at = cols.get("auto_th")
        auto = float(at[0]) if at is not None and len(at) and np.isfinite(at[0]) else None
        keep, th = keep_for(job, p, {c: v for c, v in cols.items() if c != "xy_a"}, auto)
        project.add_picks(job, m, cols, keep, th)
        done += 1
        if progress is not None:
            progress(k + 1, len(todo))
    tab.flush()
    from .pipeline import _mem_picks
    _mem_picks.clear()
    n_m = int(len(rows))
    project.set_params(job, membrane_applied=dict(rev=r, n=n_m, t=round(time.time(), 1)))
    if log and todo:
        log(f"membranes {_text(job_values(p), mode(p))}: {done} micrograph{'s' if done != 1 else ''} picked again from the "
            f"stored curves")
    return dict(micrographs=n_m, changed=done)


def _text(v: dict, md: str = "") -> str:
    off = f", offset {v['membrane_offset_a']:+g} A" if md == "along" else ""
    return f"threshold {v['membrane_threshold']:g}, length >= {v['membrane_min_length_a']:g} A{off}"


def summary_numbers(project: Project, job: Job):
    """The job list's key numbers after a change (as pickthreshold.reflag)."""
    cat = project.pick_table(job)
    s = dict(project.summary_of(job))
    if s and len(cat):
        n_k, n_m = int(cat["n_kept"].sum()), int(len(cat))
        s.update(picks=n_k, micrographs=n_m, candidates=int(cat["n_candidates"].sum()) if "n_candidates" in cat
                 else s.get("candidates"), picks_per_micrograph=round(n_k / max(n_m, 1), 1))
        project.write_summary(job, s)


# ------------------------------------------------------------------------------------------------- the dashboard
def _apply_state(job: Job) -> dict:
    path = os.path.join(job.data_path, APPLY_FILE)
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
    except (OSError, ValueError):
        return {}
    pid = d.get("pid")
    alive = False
    if pid and not d.get("ended"):
        from .project import is_process_alive
        try:
            alive = is_process_alive(int(pid))
        except (OSError, ValueError):
            alive = False
    d["alive"] = alive
    return d


def state(project: Project, job) -> dict:
    """The page's view: the job's values, the micrographs with their own, rev / applied / pending, the previous
    values (Undo), how Apply goes (pickthreshold.state's mode), the apply process's progress."""
    from .pickthreshold import state as pt_state
    j = project.job(job)
    p = j.params
    hist = p.get("membrane_history") or []
    st = pt_state(project, j, heal=False)
    out = dict(job=j.name, mode=mode(p), modes=list(MODES_LIVE) if mode(p) in MODES_LIVE else [mode(p)],
               values=job_values(p), mics=p.get("membrane_mics") or {}, rev=rev(p), applied=p.get("membrane_applied"),
               pending=pending(j), running=st["running"], apply_mode=st["mode"], users=st["users"],
               changed_t=p.get("membrane_t"), history=len(hist), previous=hist[-1] if hist else None,
               bilayer_a=float(p.get("membrane_bilayer_a") or 37.0), diameter_a=float(p.get("diameter_a") or 0),
               min_dist_frac=float(p.get("min_dist_frac") or 0.5), process=_apply_state(j))
    return out


def set_values(project: Project, job, changes: dict | None = None, stem: str | None = None, choice: str | None = None,
               undo: bool = False, clear_stem: bool = False, start: bool = True) -> dict:
    """Change membrane values of a Pick job on the job itself (module docstring). changes: {key: value} of LIVE (and
    "membrane": the mode among MODES_LIVE); stem: only that micrograph (its own values; clear_stem: back to the job's);
    undo: the values before the last change. A finished job an Extract used: {needs_choice} until choice "here".
    start: a job not running gets its apply process. Returns {job, changed, pending, needs_choice, users, state}."""
    from .pickthreshold import lock
    j = project.job(job)
    if j.type != "Pick" or mode(j.params) == "off":
        raise ValueError(f"{j.name}: membranes are changed on a Pick job with membrane on")
    changes = dict(changes or {})
    bad = [k for k in changes if k not in LIVE and k != "membrane"]
    if bad:
        raise ValueError(f"{', '.join(bad)}: not changed on the job (the bilayer thickness and contrast change the "
                         f"trace itself: a new Pick job)")
    md = mode(j.params)
    if "membrane" in changes:
        new_md = str(changes["membrane"]).lower()
        if new_md != md and (md == "along" or new_md not in MODES_LIVE or stem):
            raise ValueError(f"membrane {md} -> {new_md}: picks along a membrane and blob picks are made differently: "
                             f"a new Pick job" if md == "along" or new_md == "along" else
                             f"membrane {new_md!r}: one of {', '.join(MODES_LIVE)} on this job, for all micrographs")
    clean = {k: (_clean(k, v) if k in LIVE else str(v).lower()) for k, v in changes.items()}
    from .pickthreshold import state as pt_state
    st = pt_state(project, j, heal=False)
    if st["mode"] == "cluster":
        raise ValueError(f"{j.name} runs on a cluster: change its membranes when it has ended")
    p = j.params
    hist = list(p.get("membrane_history") or [])
    mics = dict(p.get("membrane_mics") or {})
    snap = dict(values=job_values(p), membrane=md, mics=mics, rev=rev(p), t=p.get("membrane_t"))
    if undo:
        if not hist:
            raise ValueError(f"{j.name}: no earlier membrane values to go back to")
        prev = hist[-1]
        new_vals, new_md, new_mics = dict(prev["values"]), prev.get("membrane", md), dict(prev.get("mics") or {})
    else:
        new_vals = job_values(p)
        new_md = clean.pop("membrane", md)
        new_mics = {k: dict(v) for k, v in mics.items()}
        if stem:
            mine = dict(new_mics.get(stem) or {})
            if clear_stem:
                new_mics.pop(stem, None)
            else:
                mine.update(clean)
                new_mics[stem] = {k: x for k, x in mine.items() if x != new_vals[k]}
                if not new_mics[stem]:
                    new_mics.pop(stem)
        else:
            new_vals.update(clean)
    if new_vals == snap["values"] and new_md == md and new_mics == mics and not undo:
        return dict(job=j.name, changed=False, pending=pending(j), needs_choice=False, users=st["users"],
                    state=state(project, j))
    if st["mode"] == "choice" and choice != "here":
        return dict(job=j.name, changed=False, pending=False, needs_choice=True, users=st["users"],
                    state=state(project, j))
    with lock(j):
        j = project.job(j.id)
        p = j.params
        hist = list(p.get("membrane_history") or [])
        hist = hist[:-1] if undo else (hist + [snap])[-HISTORY_MAX:]
        kw = dict(new_vals, membrane=new_md, membrane_mics=new_mics, membrane_rev=rev(p) + 1,
                  membrane_t=round(time.time(), 1), membrane_history=hist)
        if "membrane_applied" not in p:
            kw["membrane_applied"] = dict(rev=rev(p), n=0, t=None)
        if "threshold_rev" not in p:                 # (Project.update_params keeps owned keys once the job has these)
            kw["threshold_rev"] = 0
        project.set_params(j, _audit=("picks.membranes_changed", dict(before=snap["values"], after=new_vals,
                                                                      mode=new_md, stem=stem, undo=bool(undo),
                                                                      rev=kw["membrane_rev"], choice=choice)), **kw)
    j = project.job(j.id)
    if start and j.status != "running":
        start_apply(project, j)
    return dict(job=j.name, changed=True, pending=True, needs_choice=False, users=st["users"],
                state=state(project, j))


def start_apply(project: Project, job: Job) -> int:
    """The apply process for a job that is not running (python -m celeris.membranepick ROOT JOB; CPU)."""
    os.makedirs(job.data_path, exist_ok=True)
    cur = _apply_state(job)
    if cur.get("alive"):                             # (it reads the rev again before it ends: no second process)
        return int(cur["pid"])
    env = dict(os.environ, CELERIS_DEVICE="cpu")
    logf = open(os.path.join(job.data_path, "membrane_apply.log"), "a", encoding="utf-8")
    from .oomguard import child_env    # (the kernel's first choice when memory runs out, not the dashboard)
    pr = subprocess.Popen([sys.executable, "-m", "celeris.membranepick", project.root, str(job.id)], env=child_env(env),
                          stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                          cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    logf.close()
    _write_apply(job, dict(pid=pr.pid, started=round(time.time(), 1), done=0, total=None))
    return pr.pid


def _write_apply(job: Job, d: dict):
    path = os.path.join(job.data_path, APPLY_FILE)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(d, fh)
    pathmap.replace(tmp, path)


def apply_now(project: Project, job, log=print) -> dict:
    """What the apply process does: under the job's lock, reapply while a change is pending (a change made meanwhile
    is taken too), then the keep flags and numbers (pickthreshold.reflag), and the job's summary."""
    from .pickthreshold import lock, reflag
    j = project.job(job)
    t0 = round(time.time(), 1)
    info = {}
    for _ in range(20):
        if not pending(j):
            break
        with lock(j):
            j = project.job(j.id)
            if j.status == "running":                # (it started meanwhile: the job applies it itself)
                break
            info = reapply(project, j, log, progress=lambda d, n: _write_apply(
                j, dict(pid=os.getpid(), started=t0, done=d, total=n, rev=rev(j.params))))
            reflag(project, project.job(j.id), log)
        j = project.job(j.id)
    summary_numbers(project, j)
    if j.status == "finished":
        try:
            from . import integrity
            integrity.register_outputs(project, j)
        except Exception:                            # noqa: BLE001 - the picks are written
            pass
    _write_apply(j, dict(pid=os.getpid(), started=t0, ended=round(time.time(), 1), rev=rev(j.params),
                         done=info.get("changed", 0), total=info.get("changed", 0)))
    return info


# ------------------------------------------------------------------------------------------------- the page's data
def payload(project: Project, job, stem: str) -> dict:
    """One micrograph's membranes for the page (web/membraneview.js): every stored curve (points every work pixel,
    outward normals, its stats - peak, median saliency, length, sides, decided -, side-lobe pairs), the floor the
    sliders go down to, the values this micrograph is picked with, and, for along, the step / diameter the page needs
    to place candidates itself (web/memgeom.js). job: a Pick job with membrane on, or a ManualPick / other picking job
    of the same micrographs (then the newest Pick job with membranes of that micrograph: read only)."""
    from . import membranes2d as m2
    j = project.job(job)
    src = j if j.type == "Pick" and mode(j.params) != "off" else _membrane_source(project, j, stem)
    if src is None:
        return dict(job=j.name, source=None, curves=[], note="no traced membranes for these micrographs: a Pick job "
                                                             "with Membranes on traces them")
    path = membranes_path(project, src, stem)
    if not os.path.exists(path):
        return dict(job=j.name, source=src.name, curves=[], note=f"{src.name} has not traced this micrograph")
    full = m2.load_all(path)
    sides = [c.get("sides") for c in full.curves]
    curves = []
    for i, c in enumerate(full.curves):
        k = np.flatnonzero(full.curve == i)
        curves.append(dict(i=i, length_a=round(float(c.get("length_a", 0)), 1), peak=round(float(c.get("peak", 0)), 4),
                           saliency=round(float(c.get("saliency", 0)), 4), sides=sides[i],
                           grouped=int(bool(c.get("grouped"))),
                           decided=sides[i] in m2.DECIDED, radius_a=round(float(c.get("radius_a", 0)), 1),
                           xy=np.round(full.xy_a[k], 1).tolist(), n=np.round(full.normal_deg[k], 1).tolist(),
                           s=np.round(full.saliency[k] / max(full.threshold, 1e-9), 4).tolist()))
    p = src.params
    out = dict(job=j.name, source=src.name, own=src.id == j.id, stem=stem, curves=curves,
               lobes=full.lobes.tolist() if full.lobes is not None else [], floor=full.floor,
               floor_length_a=full.floor_length_a, threshold=float(full.threshold), wa=[full.wa, full.wa_x],
               bilayer_a=full.bilayer_a, mode=mode(p), values=values(p, stem), job_values=job_values(p),
               own_values=(p.get("membrane_mics") or {}).get(stem) or {}, diameter_a=float(p.get("diameter_a") or 0),
               min_dist_frac=float(p.get("min_dist_frac") or 0.5), rev=rev(p))
    return out


def _membrane_source(project: Project, job: Job, stem: str):
    """The newest Pick job with membranes that traced this micrograph, on the same micrographs as job."""
    mc = job.params.get("micrographs")
    try:
        mv = project.movie_by_stem(stem)
    except KeyError:
        return None
    rows = project.jobs()
    best = None
    for r in rows.itertuples():
        if r.type != "Pick" or r.status in ("deleted", "queued"):
            continue
        params = json.loads(r.params or "{}")
        if mode(params) == "off" or (mc is not None and params.get("micrographs") != mc):
            continue
        pj = project.job(int(r.id))
        if os.path.exists(pj.per_movie("Membranes", mv, ".npz")):
            best = pj if best is None or pj.id > best.id else best
    return best


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Apply a Pick job's changed membrane values (membranepick.py)")
    ap.add_argument("root")
    ap.add_argument("job")
    a = ap.parse_args(argv)
    prj = Project(a.root)
    j = prj.job(int(a.job) if a.job.isdigit() else a.job)
    try:
        apply_now(prj, j)
    except Exception as e:                           # noqa: BLE001 - the page shows it
        _write_apply(j, dict(pid=os.getpid(), ended=round(time.time(), 1), error=repr(e)))
        raise


if __name__ == "__main__":
    from celeris.oomguard import apply as _oom_apply
    _oom_apply()                                   # (child_env: the kernel's first choice when memory runs out)
    main()
