# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A finished result that one of the existing "may be wrong" checks flagged carries a warning: the job page's "May be
wrong" box, the job list's badge, JobResult.review, MCP job_status. Nothing waits on it by default: no program tells a wrong map from a right one reliably, and the checks have
false alarms (a correct map flagged by the class check, which says itself it cannot decide; mask_correlates on a
correct map). Holding the jobs made from a flagged result is an option a project turns on (project.json review_gate
true: set_gate).

Review state (summary key `review`, written by Project.set_status / write_summary for REVIEW_TYPES when the job has
finished; dropped when nothing trips): {needs_review: True, reasons: [{code, text, detail}]}. One reason per tripped
check, each one plain sentence (what was measured, what to try); `detail` is the check's own full text. The checks and
their thresholds are not here and are not changed by this module: it reads their output (the warnings they wrote, the
half-set record) - CHECKS lists each one's marker, tests/test_review_gate.py pins each marker to its check's text.

    validation compromised        validation.py: the half sets are not independent (one map, one image or filament in
                                  both halves, near duplicates in both, fixed poses inside a shared band)
    views_narrow                  diagnostics.angular_stats: narrow range of views (the wrong-map clause)
    anisotropy                    diagnostics directional FSC: resolution differs between directions (wrong-map clause)
    anisotropy_unsized            diagnostics directional FSC not sized but far more spread than noise (ANISO_UNSIZED_WRONG)
    mask_correlates               fscset.set_warnings: the tight-mask FSC much finer than the corrected one (the mask
                                  correlates the half maps by itself)
    class_check                   mapcheck.verdict: the map's projections do not explain the 2D classes
    helical_symmetry              jobs.wrong_screw_warning: the helical symmetry may be wrong
    start_disagree                jobs.start_check_warning: the class route and the particle route gave other maps
    duplicates                    jobs.duplicates_warning: many particles were duplicates
    small_selection               autoselect.small_selection_message: an automatic selection kept few particles
    pad1_references               refinecore.pad1_summary (summary `padding` pad 1): this job's references were made
                                  without padding (pad 2 did not fit the GPU, or the pad setting); its half-set record
                                  is capped at unknown (validation.pad1_reasons) and the resolution can be overstated

Marked as checked (the page's "Mark as checked", accept() / use_anyway()): job param `review_accepted` {codes, t};
audit review.accepted. The badge goes; it covers the reasons it was given for: a reason that appears later flags the
result again. A run of the job again clears it (Project.set_status running).

Gate (hold(); only when the project's gate is on): a queued job whose inputs have finished is held while an input is
flagged and not marked as checked - scheduler.next_job and api._drive skip it and its summary's `review_hold` says why
(note_hold). The rule is held_back(), which the Live session's nodes follow for what they take (livebranch._source). Off by default (project_gate); with it on, a job's own param review_gate false lets that job run
(override, audit review.overridden). A held job is never failed, changed or cancelled; nothing about the flagged result
changes."""
from __future__ import annotations

import re
import time

REFINEMENTS = ("Refine3D", "LocalRefine", "HeteroRefine", "MultiBody", "SubtomoRefine", "TomoRefine3D")
INITIAL_MODELS = ("InitialModel", "AmyloidInitialModel")
CLASS_JOBS = ("Class2D", "Class3D", "TomoClass3D", "Select")
REVIEW_TYPES = REFINEMENTS + INITIAL_MODELS + CLASS_JOBS

_N = r"([\d.]+)"
_I = r"([\d,]+)"
# code: (marker in the check's warning, regex for its numbers). A warning holding the marker trips the check; a warning
# that starts "class N: " is about that class (Class3D / HeteroRefine / InitialModel models prefix their class label).
CHECKS = {
    "views_narrow": ("narrow range of views: the map may be wrong",
                     re.compile(r"(\d+)% of the particles are in the busiest 10% of directions and (\d+)% are occupied")),
    "anisotropy": ("the map may be wrong - its resolution differs",
                   re.compile(rf"resolution differs {_N} x between directions")),
    "anisotropy_unsized": ("the map may be wrong - its directions disagree",
                           re.compile(rf"the cones' FSC is {_N} x as spread as noise")),
    "mask_correlates": ("is much finer than the corrected one",
                        re.compile(rf"tight-mask FSC \({_N} A\) is much finer than the corrected one \({_N} A\)")),
    "class_check": ("the map may be wrong: ", None),
    "helical_symmetry": ("the helical symmetry may be wrong", re.compile(rf"cFAR about the axis {_N}")),
    "start_disagree": ("the map from the 2D classes and the map from the particles alone differ",
                       re.compile(rf"correlation {_N} after alignment")),
    "duplicates": ("particles were duplicates (centres <",
                   re.compile(rf"{_I} of {_I} particles were duplicates \(centres < (\d+) A apart\)")),
    "partial_classes": ("when it stopped before finishing: check them", None),     # (lastiter.partial_warning)
    "small_selection": (" % of the classified particles (",
                        re.compile(rf"the (automatic selection|selection by the .+?) keeps {_N} % of the classified "
                                   rf"particles \({_I} of {_I}\)")),
}
_ABOUT = re.compile(r"^(class \d+|model \d+): ", re.I)
_WORST = re.compile(rf"{_N} A along the worst(?: direction)? vs {_N} A along the best")
_CC = re.compile(rf"particle-weighted cc {_N}")
_POOR = re.compile(r"(\d+) % of the particles are in classes that no projection matches")
_CLASS = re.compile(r"class (\d+) matches no projection of the map \(cc (-?[\d.]+)")


def _first_sentence(s: str) -> str:
    s = str(s or "").strip()
    m = re.match(r"(.+?[.:;])(\s|$)", s)
    return (m.group(1) if m else s).rstrip(".:;")


def _sentence(code: str, w: str, pre: str) -> str:
    """The one-sentence reason for a tripped check, from its warning w (its numbers); pre: "Class 2: " or ""."""
    rx = CHECKS[code][1]
    m = rx.search(w) if rx is not None else None
    if code == "views_narrow" and m:
        return (f"{pre}{m.group(1)} % of the particles lie in the busiest 10 % of viewing directions and {m.group(2)} % "
                "of directions are occupied, so the map is not measured along the others and may be wrong: choose 2D "
                "classes of more views, or check the map against the 2D classes or a known structure.")
    if code == "anisotropy" and m:
        wb = _WORST.search(w)
        span = f" ({wb.group(1)} Å along the worst direction, {wb.group(2)} Å along the best)" if wb else ""
        return (f"{pre}The resolution differs {m.group(1)} x between directions{span}, which preferred views or a wrong "
                "start can cause: check the map against the 2D class averages or a known structure before using it.")
    if code == "anisotropy_unsized" and m:
        return (f"{pre}The directional FSC is {m.group(1)} x as spread as noise alone makes it (too few samples per "
                "cone to size the anisotropy), more than preferred views alone give: check the map against the 2D "
                "class averages or a known structure before using it.")
    if code == "mask_correlates" and m:
        return (f"{pre}The tight-mask FSC ({m.group(1)} Å) is much finer than the corrected one ({m.group(2)} Å): the "
                "mask correlates the half maps by itself, so the map may be wrong or its resolution overstated: check "
                "it against the 2D class averages or a known structure, or refine with a softer, larger mask.")
    if code == "class_check":
        cc, poor, one = _CC.search(w), _POOR.search(w), _CLASS.search(w)
        what = "; ".join(x for x in (f"particle-weighted cc {cc.group(1)}" if cc else "",
                                     f"{poor.group(1)} % of the particles in classes no projection matches" if poor
                                     else "",
                                     f"class {one.group(1)} matches no projection, cc {one.group(2)}" if one else "")
                         if x)
        return (f"{pre}The map's projections match the 2D classes poorly" + (f" ({what})" if what else "") + ", so the "
                "map may be wrong: choose the 2D classes again (centred views of the whole particle, every view) or "
                "start InitialModel from the particles.")
    if code == "helical_symmetry" and m:
        return (f"{pre}The half maps agree less along some directions than the segments' side views explain (cFAR "
                f"about the axis {m.group(1)}), so the helical symmetry may be wrong: refine the other candidate "
                "lattices and compare the maps with a known structure.")
    if code == "start_disagree" and m:
        return (f"{pre}The map from the 2D classes and the map from the particles alone differ (correlation "
                f"{m.group(1)} after alignment), so one of them is wrong: compare both with what is known about the "
                "particle and check the 2D class choice.")
    if code == "duplicates" and m:
        return (f"{pre}{m.group(1)} of {m.group(2)} particles were duplicates (centres closer than {m.group(3)} Å), so "
                "the picks may be too dense and the resolution can look fine on a wrong map: pick again with a larger "
                "diameter or spacing, or check the map against a known one.")
    if code == "partial_classes":
        return (f"{pre}These classes are a stopped Class2D's last iteration, not its finished result: check them, or "
                "classify these particles again.")
    if code == "small_selection" and m:
        who = "The selection by the automatic rule" if m.group(1) == "automatic selection" else f"The {m.group(1)}"
        return (f"{pre}{who} keeps {m.group(2)} % of the classified particles ({m.group(3)} of {m.group(4)}), so "
                "most picks are likely not the particle, or the rule leaves good classes out: try another picker on "
                "the same micrographs, another selection rule, or choose the classes yourself.")
    return pre + _first_sentence(w) + "."


def _half_set_sentence(v: dict) -> str:
    bad = next((r for r in v.get("reasons") or () if r.get("status") == "compromised"), None)
    why = _first_sentence((bad or {}).get("text") or v.get("summary") or "")
    return ("The half-set check found the two half sets not independent" + (f" ({why[:1].lower() + why[1:]})" if why
            else "") + ", so the reported resolution is not a gold-standard measurement: refine again from an "
            "independent start (without these poses, or from another reference).")


def decoy_classes(job_type: str, summary: dict) -> set:
    """The class labels ("Class 2") of a HeteroRefine's decoy classes (references "decoy": phase-randomised junk maps
    that collect junk particles): class table rows with decoy true, or - jobs made before that key - a reference named
    "decoy (...)" (an explicit decoy false wins). A decoy's map is junk by design, so its tight-mask FSC against the
    corrected one says nothing about the job: on four of five auto-chain sets (beta-gal, T20S, two EMPIAR sets) every
    decoy class tripped mask_correlates on correct final maps. Only that check is left out for them (DECOY_SKIP); the
    others (directional FSC, ...) stay reasons. Applied when a summary's review is computed (set_status / write_summary):
    a job finished before keeps its stored review until its summary is written again (or it is marked as checked)."""
    if job_type != "HeteroRefine" or not isinstance(summary, dict):
        return set()
    rows = summary.get("class_table")
    if rows is None and isinstance(summary.get("classes"), list):
        rows = summary["classes"]
    return {f"Class {r.get('cls')}" for r in rows or () if isinstance(r, dict) and (
        r.get("decoy") is True or ("decoy" not in r and str(r.get("reference") or "").startswith("decoy (")))}


DECOY_SKIP = ("mask_correlates",)       # the checks that are no reason for a decoy class (decoy_classes)


PAD1 = "pad1_references"


def pad1_reason(summary: dict) -> dict | None:
    """The review reason of a job that refined without padding (its own summary `padding` pad 1, refinecore.pad1_summary;
    a record carried from a parent does not count: the text is about this job's references), else None."""
    pad = summary.get("padding") if isinstance(summary, dict) else None
    if not isinstance(pad, dict) or pad.get("pad") != 1:
        return None
    # (the six unattended Live sessions of the RC panel's three hard entries all ended at pad 1 with the record
    # "unknown: pad-1 references" and no review reason; two of them reported 2.9 A maps 13 A from the model -
    # records/benchmarks/e2-unattended-panel-rc.md; whether pad 1 caused the wrong maps was not tested)
    if pad.get("how") == "given":
        text = ("The references were computed without padding because the pad setting asked for it, so the half maps "
                "can share content and the resolution may be overestimated: set pad to 0 (automatic) or 2 and refine "
                "again.")
    else:
        box = f" {pad['box']} px" if pad.get("box") else ""
        gb = f" ({pad['gpu_gb']:g} GB)" if pad.get("gpu_gb") else ""
        text = (f"The references were computed without padding because padding the{box} box would not fit in GPU "
                f"memory{gb}, "
                "so the half maps can share content and the resolution may be overestimated: refine with a coarser "
                "max_res_a (a smaller working box), particles extracted at a coarser pixel size, or a GPU with more "
                "memory.")
    from . import validation as vl
    detail = next((w for w in summary.get("warnings") or () if str(w).startswith("Refined without padding")),
                  vl.PAD1_TEXT)
    return dict(code=PAD1, text=text, detail=str(detail))


def reasons(job_type: str, summary: dict) -> list[dict]:
    """The review reasons of a job's summary: [] when no check tripped (or the type is not reviewed). A HeteroRefine
    decoy class's mask_correlates warning is left out (decoy_classes, DECOY_SKIP): it stays among the job's warnings."""
    if job_type not in REVIEW_TYPES or not isinstance(summary, dict):
        return []
    from .notes import is_note
    out, seen = [], set()
    decoys = decoy_classes(job_type, summary)
    v = summary.get("validation") if isinstance(summary.get("validation"), dict) else None
    vtext = str((v or {}).get("summary") or "")
    if v and v.get("status") == "compromised":
        out.append(dict(code="half_sets", text=_half_set_sentence(v), detail=vtext))
        seen.add(vtext)
    for w in summary.get("warnings") or ():
        w = str(w)
        if w in seen or is_note(w):
            continue
        about = _ABOUT.match(w)
        pre = about.group(1)[:1].upper() + about.group(1)[1:] + ": " if about else ""
        for code, (marker, _rx) in CHECKS.items():
            if marker not in w:
                continue
            if code in DECOY_SKIP and pre and pre[:-2] in decoys:     # a decoy's map: junk by design
                seen.add(w)
                break
            out.append(dict(code=code, text=_sentence(code, w, pre), detail=w, **({"about": pre[:-2]} if pre else {})))
            seen.add(w)
            break
    p1 = pad1_reason(summary)
    if p1 is not None:
        out.append(p1)
    return out


def with_review(job_type: str, summary: dict) -> dict:
    """summary with its `review` key as its checks say now (no key when nothing trips)."""
    rs = reasons(job_type, summary)
    out = {k: v for k, v in summary.items() if k != "review"}
    if rs:
        out["review"] = dict(needs_review=True, reasons=rs)
    return out


def _codes(rv: dict | None) -> list:
    return sorted({f"{r.get('code')}:{r.get('about', '')}" for r in (rv or {}).get("reasons") or ()})


def accepted(job, summary: dict | None = None, project=None) -> bool:
    """Whether job's review was accepted for every reason it has now (job.params review_accepted)."""
    if summary is None:
        summary = project.summary_of(job) if project is not None else {}
    return accepted_params(job.params, summary)


def accepted_params(params: dict | None, summary: dict) -> bool:
    """accepted() from a job's parameters and summary (the job list's rows: no lookup)."""
    acc = (params or {}).get("review_accepted")
    if not isinstance(acc, dict):
        return False
    return set(_codes((summary or {}).get("review"))) <= set(acc.get("codes") or ())


def page_state(params: dict | None, status: str, summary: dict, project_gate_on: bool | None = None) -> dict | None:
    """The job page's and the job list's review state from what they already hold (no catalog lookup): None when the
    job is neither flagged nor held."""
    rv = (summary or {}).get("review") or {}
    held = (summary or {}).get("review_hold") if status == "queued" else None
    if not rv.get("needs_review") and not held and (params or {}).get("review_gate", True) is not False:
        return None
    acc = accepted_params(params, summary)
    out = dict(needs_review=bool(rv.get("needs_review")) and status == "finished" and not acc,
               flagged=bool(rv.get("needs_review")), accepted=acc, held=held,
               gate=(params or {}).get("review_gate", True) is not False)
    if project_gate_on is not None:
        out["project_gate"] = bool(project_gate_on)
    return out


def needs_review(project, job, summary: dict | None = None) -> bool:
    """A finished job flagged for review and not accepted."""
    job = project.job(job)
    if job.status != "finished":
        return False
    s = project.summary_of(job) if summary is None else summary
    return bool((s.get("review") or {}).get("needs_review")) and not accepted(job, s)


def state(project, job) -> dict:
    """What the job page, the API and MCP show: {needs_review, reasons, accepted, accepted_at, held (a queued job's
    hold text or None), gate (on / off for this job), project_gate}."""
    job = project.job(job)
    s = project.summary_of(job)
    rv = s.get("review") or {}
    acc = (job.params or {}).get("review_accepted") if isinstance((job.params or {}).get("review_accepted"), dict) else None
    return dict(needs_review=bool(rv.get("needs_review")) and job.status == "finished" and not accepted(job, s),
                flagged=bool(rv.get("needs_review")), reasons=list(rv.get("reasons") or []),
                accepted=bool(acc) and accepted(job, s), accepted_at=(acc or {}).get("t"),
                held=s.get("review_hold") if job.status == "queued" else None,
                gate=job_gate(job), project_gate=project_gate(project))


# ------------------------------------------------------------------------------------------------------------ gate
def project_gate(project) -> bool:
    """The project's review gate (project.json review_gate): off unless set true - a flagged result is a warning, and
    jobs made from it run as usual."""
    import json
    import os
    try:
        with open(os.path.join(project.root, "project.json"), encoding="utf-8") as f:
            return json.load(f).get("review_gate", False) is True
    except (OSError, ValueError, AttributeError):
        return False


def job_gate(job) -> bool:
    """A job's own gate (param review_gate; on unless set false)."""
    return (job.params or {}).get("review_gate", True) is not False


def result_key(job, summary: dict) -> str:
    """A result as review sees it: the job, and for a continuous refinement (Live) its best round - a later round is
    a new result, flagged or not on its own."""
    rnd = ((summary or {}).get("live") or {}).get("best_round")
    return f"{job.id}:{rnd}" if rnd else str(job.id)


def reason_codes(rs) -> list:
    """The codes of review reasons as a mark as checked records them (code:about)."""
    return sorted({f"{r.get('code')}:{r.get('about', '')}" for r in rs or ()})


def _run_of(job, key: str):
    """The run a result is of: a finished result's run (run_started - a run of the job again is a new result, as Mark
    as checked is cleared by one); None for a continuous refinement's round (its key names the round, which a restart
    after a GPU yield keeps)."""
    return None if ":" in str(key) else (job.params or {}).get("run_started")


def continue_record(job, rs, key: str) -> dict:
    """What the Live session records when it goes on with a flagged result (live.json review.continued[key]): the
    reasons it went on with and the run they were of."""
    return dict(codes=reason_codes(rs), run=_run_of(job, key))


def went_on_with(job, rs, rec, key: str) -> bool:
    """Whether a continue record (continue_record) covers this result now: the same run and no reason come since."""
    return isinstance(rec, dict) and rec.get("run") == _run_of(job, key) and \
        set(reason_codes(rs)) <= set(rec.get("codes") or ())


def current_reasons(project, job, summary: dict | None = None) -> list:
    """A result's review reasons now: a finished job's as stored on it, a running one's from its summary."""
    s = project.summary_of(job) if summary is None else summary
    if job.status == "finished":
        return list((s.get("review") or {}).get("reasons") or ())
    return reasons(job.type, s)


def held_back(project, job, summary: dict | None = None, continued: dict | None = None) -> list:
    """The review reasons for which nothing may be made from this result while the project's gate is on, [] when none:
    the one rule for a queued job's inputs (hold) and for what the Live session's nodes take (livebranch._source). A
    finished result of REVIEW_TYPES flagged and not marked as checked; a continuous refinement's best round while the
    job runs, or holds that round queued again / stopped (GPU yielding), from the warnings its rounds wrote.
    continued: {result_key: continue_record} the Live session went on with (its continue, live.json
    review.continued): such a result holds nothing back unless a reason has come since or the job has run again (a new
    reason or run needs review again, as with Mark as checked)."""
    if job.type not in REVIEW_TYPES:
        return []
    s = project.summary_of(job) if summary is None else summary
    if job.status == "finished":
        if not needs_review(project, job, s):
            return []
        rs = list((s.get("review") or {}).get("reasons") or []) or [dict(code="flagged", text="a check flagged it")]
    elif job.status in ("running", "queued", "waiting", "cancelled") and (s.get("live") or {}).get("best_round"):
        rs = reasons(job.type, s)
    else:
        return []
    k = result_key(job, s)
    if rs and isinstance(continued, dict) and went_on_with(job, rs, continued.get(k), k):
        return []
    return rs


def hold(project, job, gate: bool | None = None) -> dict | None:
    """{text, jobs: [ids]} when the queued job must wait for review of an input (held_back), else None (gate off for
    the project - the default - or the job, or every input checked / not flagged). gate: the project's gate as read
    once for a whole pass of the queue (None: read here)."""
    if not job_gate(job) or not (project_gate(project) if gate is None else gate):
        return None
    flagged, rs = [], []
    for i in job.inputs:
        try:
            src = project.job(int(i))
        except (KeyError, ValueError, LookupError):
            continue
        why = held_back(project, src)
        if why:
            flagged.append(src)
            rs = rs or why
    if not flagged:
        return None
    first = flagged[0]
    names = " and ".join(j.name for j in flagged)
    text = (f"Held until you review {names}: " + (rs[0]["text"].rstrip(".") if rs else "a check flagged it")
            + (f" (and {len(rs) - 1} more)" if len(rs) > 1 else "")
            + f". Open {first.name} and choose Mark as checked, or choose Run anyway on this job.")
    return dict(text=text, jobs=[j.id for j in flagged])


def note_hold(project, job, text: str | None) -> None:
    """The held job's card says why (summary review_hold), written only when the summary's own note differs (no
    memory of earlier passes: a job cancelled and queued again, or a summary another process wrote, is compared as it
    is now)."""
    summ = project.summary_of(job)
    if (summ.get("review_hold") or None) != (text or None):
        rest = {a: b for a, b in summ.items() if a != "review_hold"}
        project.write_summary(project.job(job.id), dict(rest, review_hold=text) if text else rest)


def check_queued(project, job, gate: bool | None = None) -> bool:
    """next_job / api._drive: True when the queued job (inputs finished) may start; False while it is held (its card
    says why). gate: the project's gate, read once per pass."""
    h = hold(project, job, gate)
    note_hold(project, job, h["text"] if h else None)
    return h is None


# ------------------------------------------------------------------------------------------------------- decisions
def accept(project, job, note: str = "") -> dict:
    """Mark a flagged result as checked (the page's Mark as checked): its badge goes and, with the project's gate on,
    every job held on it may start. Recorded (audit review.accepted, with the reasons accepted). Refused for a job that
    is not flagged."""
    job = project.job(job)
    s = project.summary_of(job)
    rv = s.get("review") or {}
    if job.status != "finished" or not rv.get("needs_review"):
        raise ValueError(f"{job.name} does not need review: nothing to mark as checked")
    codes = _codes(rv)
    rec = dict(codes=codes, t=time.time(), **({"note": str(note)[:500]} if note else {}))
    project.set_params(job, review_accepted=rec,
                       _audit=("review.accepted", dict(codes=codes, reasons=[r.get("text") for r in rv.get("reasons")
                                                                             or ()], note=str(note)[:500])))
    return state(project, job)


def override(project, job, on: bool = False, note: str = "") -> dict:
    """A job's own gate: off (run it even though an input needs review) or on again. Only a job that has not started.
    Recorded (audit review.overridden)."""
    job = project.job(job)
    if job.status not in ("queued", "waiting"):
        raise ValueError(f"{job.name} is {job.status}: the review gate applies only to a job that has not started")
    h = hold(project, job) if not on else None
    project.set_params(job, review_gate=bool(on), _when=("queued", "waiting"),
                       _audit=("review.overridden", dict(gate="on" if on else "off", held_on=(h or {}).get("jobs", []),
                                                         note=str(note)[:500])))
    if not on:
        note_hold(project, project.job(job.id), None)
    return state(project, job)


def set_gate(project, on: bool) -> bool:
    """The project's review gate on (jobs made from a flagged result wait until it is marked as checked) or off (the
    default: flags are warnings). Written to project.json review_gate; recorded (audit review.gate_changed)."""
    import os
    from contextlib import nullcontext
    from . import audit
    from .scratch import _write_project_json
    from .livesession import _locked, path as live_path
    # (under the Live session's lock when there is one: a node's round is made under it after its last look at the
    # gate, livebranch._review_recheck - the switch comes before that look or after the round, never between)
    with _locked(project) if os.path.exists(live_path(project)) else nullcontext():
        was = project_gate(project)
        _write_project_json(project.root, lambda d: d.update(review_gate=bool(on)))
    if was != bool(on):
        audit.record(project, "review.gate_changed", None, gate="on" if on else "off")
    return bool(on)


def use_anyway(project, job, note: str = "") -> dict:
    """The one click: on a flagged result accept() (Mark as checked); on a held job override() (Run anyway: its own
    gate off)."""
    job = project.job(job)
    if job.status == "finished":
        return accept(project, job, note)
    return override(project, job, False, note)
