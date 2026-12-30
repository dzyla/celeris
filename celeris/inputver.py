# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Which result of its inputs a job ran on (live-nodes-plan step C). A job's results revision rises when its results are
made again - run again in place (scheduler.restart_in_place, clearing.run_again), or new settings for a running stream
from an item on (livestream: live_revisions) - and not when the same run goes on (resumed, yielded). A job records the
revisions of its inputs when it starts (input_seen, written once per run of its results); an input whose revision is
newer now is stale for it: its wire is amber in the Jobs view, and Run to here makes again what the job needs
(jobgraph.run_to_here)."""
from __future__ import annotations


def rev(params: dict) -> int:
    """A job's results revision from its parameters."""
    return int(params.get("results_rev") or 0) + len(params.get("live_revisions") or [])


def remade(project, j) -> None:
    """j's results are made again (before it is queued): its revision up, its record of its inputs taken back (the new
    run records the inputs it starts on)."""
    project.set_params(j, results_rev=int(j.params.get("results_rev") or 0) + 1, _remove=("input_seen",))


def record(project, j) -> None:
    """At a run's start: the revisions of j's inputs, once (a resumed run keeps the record of its first start)."""
    if "input_seen" in j.params:
        return
    seen = {}
    for i in j.inputs or []:
        try:
            seen[str(int(i))] = rev(project.job(int(i)).params)
        except (KeyError, ValueError, LookupError, TypeError):
            continue
    project.set_params(j, input_seen=seen)


def stale(params: dict, inputs: dict) -> dict:
    """{input id: (revision seen, revision now)} of the inputs newer than a job saw; inputs: {id: their params}."""
    seen = params.get("input_seen") or {}
    out = {}
    for k, s in seen.items():
        p = inputs.get(int(k))
        if p is not None and rev(p) > int(s):
            out[int(k)] = (int(s), rev(p))
    return out
