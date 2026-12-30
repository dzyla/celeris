# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One job per class (or per particle job): the jobs a user would make one at a time, made together.

Several classes of one classification ticked for one particles input are joined into one job by default
(jobinputs.make_join). With `each`, every one of them gets its own job instead: Refine3D on classes 1-5 of Class3D 033
is five Refine3D jobs, the first on "033:1", the second on "033:2" ... Each job is made exactly as the same job made
alone from that reference (its particles, its poses and, for a class, its class map as the start: jobinputs.apply), with
the same settings and a label naming its source (c033_k1: class 1 of 033; s057_2: subset 2 of ParticleSets 057; of040:
job 040; after the label given, if any). Everything is checked first (jobs.check_job for each): one refused means none
is made. Then, as clearing.run_again does, every job is made without being queued (a new row stays "running" by this
process, so no queue in any process starts it), and only when all are made are they queued; a job that cannot be made
takes the ones made before it to the Trash. A queue in another process (the dashboard serving the project) may start a
job as soon as it is queued, so a failure while queueing takes back the jobs not started and names any it could not.

Used by /api/project/new {each: true} (/api/project/resolve {each: true}: resolve, the form's checks), api
Project.run_each and MCP new_job(each=True).
"""
from __future__ import annotations

from contextlib import nullcontext

from .project import Project

MAX_EACH = 32                       # jobs from one request: more is a mistake (a whole 2D classification's classes)


def each_input(spec, inputs: dict) -> tuple[str, list[str]]:
    """The input given several references and the references (normalised, in order): exactly one input of the job
    must have two or more; it must take particle jobs (the inputs that join)."""
    from .jobinputs import join_list, joinable
    lists = [(i, L) for i in spec.inputs if i.name in inputs and not i.many and not i.setting
             and (L := join_list(inputs[i.name])) is not None and len(L) > 1]
    if not lists:
        raise ValueError(f"{spec.type}: one job per class needs two or more classes (or particle jobs) for one input")
    if len(lists) > 1:
        raise ValueError(f"{spec.type}: one job per class takes several references for one input only, not for "
                         f"{' and '.join(i.name for i, _ in lists)}")
    i, L = lists[0]
    if not joinable(spec, i):
        raise ValueError(f"{spec.type}: {i.name} takes one job; one job per class needs a particles input")
    if len(L) > MAX_EACH:
        raise ValueError(f"{spec.type}: {len(L)} jobs at once is more than {MAX_EACH}: choose fewer classes")
    return i.name, L


def _label(project: Project, label: str, ref: str) -> str:
    """The label of the job made from ref: its source job's number with the class (c033_k1) or subset (s057_2), or the
    job alone (of040); after the label given."""
    from .jobinputs import parse_ref
    jr, k = parse_ref(ref)
    try:
        j = project.job(jr)
        n, typ = j.id, j.type
    except (KeyError, ValueError):
        n, typ = (int(jr), "") if str(jr).isdigit() else (None, "")
    if n is None:
        tag = str(jr)
    elif not k:
        tag = f"of{n:03d}"
    else:
        tag = f"s{n:03d}_{k}" if typ == "ParticleSets" else f"c{n:03d}_k{k}"
    return f"{label}_{tag}" if label else tag


def _spec(job_type: str):
    from .jobs import registry
    from .moviejobs import movie_registry
    spec = registry().get(job_type) or movie_registry().get(job_type)
    if spec is None:
        raise ValueError(f"unknown job type {job_type!r}")
    return spec


def plan(project: Project, job_type: str, inputs: dict, settings: dict | None = None, label: str = "") -> list[dict]:
    """The jobs `queue_each` would make, each checked as jobs.check_job checks a job (nothing written): a list of
    dict(ref, label, inputs, settings, ok, error) - settings: the given ones, with each job's own input symmetry where
    they state none (jobinputs.with_input_symmetry: classes of a C2 and of a D2 refinement, each its own)."""
    from .jobinputs import with_input_symmetry
    from .jobs import check_job
    name, refs = each_input(_spec(job_type), inputs)
    out = []
    for r in refs:
        ins = {**inputs, name: r}
        try:
            st, _ = with_input_symmetry(project, job_type, ins, settings)
        except (KeyError, ValueError, TypeError):    # (the input refused below, in check_job's words)
            st = dict(settings or {})
        c = check_job(project, job_type, ins, dict(st))
        out.append(dict(ref=r, label=_label(project, label, r), inputs=ins, settings=st, ok=c["ok"], error=c["error"]))
    return out


def resolve(project: Project, job_type: str, inputs: dict, settings: dict | None = None, label: str = "") -> dict:
    """The form's line for an input given several references with one job each (/api/project/resolve {each: true}):
    plan's checks of every job - {input: text, __each: {input: {ok, error, jobs: [{ref, label, ok, error}]}}}. What
    each_input refuses is answered the same way (ok False), not raised. No join is planned or described."""
    spec = _spec(job_type)
    try:
        name, _ = each_input(spec, inputs)
    except ValueError as e:
        name = next((i.name for i in spec.inputs if i.name in inputs and i.kind == "particles"), next(iter(inputs), ""))
        return {name: str(e), "__each": {name: dict(ok=False, error=str(e), jobs=[])}}
    p = plan(project, job_type, inputs, settings, label)
    bad = [x for x in p if not x["ok"]]
    if bad:
        text = "; ".join(f"{x['ref']}: {x['error']}" for x in bad) + " - no job would be made"
    else:
        text = f"{len(p)} {job_type} jobs, each checked as if made alone: " + ", ".join(x["label"] for x in p)
    jobs = [dict(ref=x["ref"], label=x["label"], ok=x["ok"], error=x["error"]) for x in p]
    return {name: text, "__each": {name: dict(ok=not bad, error=text if bad else "", jobs=jobs)},
            "__pose_classes": False}


def _take_back(project: Project, made: list) -> list[str]:
    """The jobs of a set that could not be made whole, to the Trash, last first. One not queued yet (a new row: running
    by this process, no run started) is cancelled first, only while it is still that row; a queued one leaves the
    queue in one statement (Project.delete_job) unless a queue has started it meanwhile. Returns '<name> (<why>)' for
    each one left."""
    left = []
    for j in reversed(made):
        try:
            k = project.job(j.id)
            if k.status == "deleted":
                continue
            if k.status == "running":
                project.set_status(k, "cancelled", _when=("running",),
                                   _run=(j.params.get("run_pid"), j.params.get("run_started")))
            project.delete_job(k.id, force=True)
        except Exception as e:                    # noqa: BLE001 - said by the caller
            left.append(f"{j.name} ({e})")
    return left


def queue_each(project: Project, job_type: str, inputs: dict, settings: dict | None = None, label: str = "",
               lane=None, params: dict | None = None) -> list:
    """One queued job per reference of the input given several (each_input); all checked before any is made, all made
    before any is queued, all or none - a job that could not be taken back (a queue started it meanwhile) is named in
    the error, never hidden. Returns the jobs."""
    from .scheduler import HOLD, queue_job, queue_made
    p = plan(project, job_type, inputs, settings, label)
    bad = [x for x in p if not x["ok"]]
    if bad:
        raise ValueError("; ".join(f"{x['ref']}: {x['error']}" for x in bad) + " - no job was made")
    from .livesession import requested_stream, stream_stage
    streams = [k for k, x in enumerate(p) if requested_stream(project, job_type, x["inputs"], settings)]
    if len(streams) > 1:
        raise ValueError("Choose one running Live extraction for continuous 2D")
    live = (stream_stage(project, job_type, p[streams[0]]["inputs"], dict(settings or {}, stream=True), lane, params)
            if streams else nullcontext((params, None)))     # (the job on the running Live extraction: the 2D stage's)
    made: list = []
    with live as (extra, assign), HOLD:      # (the stream's: its former job's cluster cancel after both are released)
        step, ref = "making", job_type
        try:
            for k, x in enumerate(p):
                ref = x["ref"]
                own = k in streams
                queue_job(project, job_type, x["inputs"], dict(x["settings"], **({"stream": True} if own else {})),
                          x["label"], lane=lane, params=extra if own else params, queue=False, made=made)
            step = "queueing"
            for j, x in zip(list(made), p):
                ref = x["ref"]
                queue_made(project, project.job(j.id))
            if assign is not None:
                step, ref = "giving it the Live 2D stage", p[streams[0]]["ref"]
                assign(made[streams[0]])
        except Exception as e:
            left = _take_back(project, made)
            what = (f"{', '.join(left)} could not be taken back: stop or delete "
                    f"{'it' if len(left) == 1 else 'them'} in the job list") if left else "no job was made"
            raise ValueError(f"{ref}: {e} (while {step} it) - {what}") from e
    return [project.job(j.id) for j in made]
