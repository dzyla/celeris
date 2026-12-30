# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One job rule, one list: the dashboard pages and the Live session read the queue's and the registry's rules from the
served job types (/api/project/jobtypes, uimeta.annotate) instead of keeping lists of their own (which
drift apart). No GPU; the dash.js parts need node."""
import json
import os
import re
import shutil
import subprocess

import pytest

from celeris import jobs, jobspec, moviejobs, scheduler, uimeta

WEB = os.path.join(os.path.dirname(__file__), "..", "celeris", "web")
SPECS = {**moviejobs.movie_registry(), **jobs.registry()}
node = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


def _dash():
    return open(os.path.join(WEB, "dash.js"), encoding="utf-8").read()


def _served():
    """The job types as /api/project/jobtypes sends them, by type."""
    return {d["type"]: d for d in uimeta.annotate([jobspec.describe(sp) for sp in SPECS.values()])}


def _line(src, start):
    """The one-line declaration of dash.js that starts with `start`."""
    m = re.search(r"^" + re.escape(start) + r".*$", src, re.M)
    assert m, start
    return m.group(0) + "\n"


def _node(code, served, *keys):
    """Run `code` in node with `types` = the served job types (only `keys` of each: the whole list is too long for a
    command line); its last output line, parsed."""
    small = {t: {k: d[k] for k in keys if k in d} for t, d in served.items()}
    p = subprocess.run(["node", "-e", "const types = JSON.parse(process.argv[1]);" + code, json.dumps(small)], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------------------------------------ resumable (B1)
def test_resumable_types_are_served_from_the_queues_list():
    served = _served()
    assert {t for t, d in served.items() if d.get("resumable")} == set(scheduler.RESUMABLE) & set(served)
    assert served["MergePicks"]["resumable"] and served["TomoDewedge"]["resumable"]
    assert "resumable" not in served["Refine3D"]


def test_live_reads_the_queues_resumable_list():
    from celeris.livesession import state
    assert state.RESUMABLE is scheduler.RESUMABLE


@node
def test_the_pages_resume_button_follows_the_served_types():
    dash = _dash()
    assert "const RESUMABLE" not in dash and "RESUMABLE.includes" not in dash       # no list of its own
    assert "const canResume = resumableType(j.type) &&" in dash                    # the job page's Resume button
    assert "jobs.filter(x => resumableType(x.type) &&" in dash                     # the queue's "ended" rows
    out = _node(_line(dash, "const resumableType = ")
                + "console.log(JSON.stringify(Object.keys(types).filter(resumableType)))", _served(), "resumable")
    assert set(out) == set(scheduler.RESUMABLE) & set(SPECS) and {"MergePicks", "TomoDewedge"} <= set(out)


# ---------------------------------------------------------------------------- start beside a running input (B2)
def test_follow_types_are_served_from_the_queues_table():
    served = _served()
    for t, d in served.items():
        assert tuple(d.get("follows", ())) == scheduler.follow_types(t), t
    assert served["MergePicks"]["follows"] == ["Pick", "DeepPick"] and "MergePicks" in served["Extract"]["follows"]
    # Class2D starts beside its Extract by its stream setting: the `follow` tick is not for it (change_follow refuses)
    assert "Class2D" in scheduler.FOLLOWS and scheduler.follow_types("Class2D") == () and "follows" not in served["Class2D"]
    assert all(scheduler.follow_types(t) == tuple(ups) for t, ups in scheduler.FOLLOWS.items() if t != "Class2D")
    # a follower that holds no GPU (MergePicks) may start beside a chain Live feeds: served so the pages know
    assert {t for t, d in served.items() if d.get("cpu_job")} == \
        {t for t in served if scheduler.follow_types(t) and t in scheduler.CPU_JOBS} and served["MergePicks"]["cpu_job"]


def test_the_socket_fallback_keeps_one_registry():
    """jobgraph._taken_as caches by registry; callers build a new registry per call - only the latest is kept."""
    from celeris import jobgraph, jobinputs_core
    for _ in range(5):
        jobgraph._taken_as("ExportParticles", jobinputs_core._reg())
    assert len(jobgraph._TAKEN) == 1


FOLLOW_JS = r"""
const jobs = [{id: 1, name: '001_motion', type: 'MotionCtf', status: 'finished'},
  {id: 2, name: '002_pick', type: 'Pick', status: 'running', inputs: ['001_motion']},
  {id: 3, name: '003_deep', type: 'DeepPick', status: 'queued', inputs: ['001_motion']},
  {id: 4, name: '004_merge', type: 'MergePicks', status: 'running', inputs: ['002_pick', '003_deep']},
  {id: 5, name: '005_pick', type: 'Pick', status: 'finished', inputs: ['001_motion']},
  {id: 6, name: '006_manual', type: 'ManualPick', status: 'running', inputs: ['001_motion']},
  {id: 7, name: '007_pick', type: 'Pick', status: 'running', live_stage: 'pick', inputs: ['001_motion']},
  {id: 8, name: '008_extract', type: 'Extract', status: 'running', inputs: ['005_pick']},
  {id: 9, name: '009_merge', type: 'MergePicks', status: 'running', follow: true, inputs: ['007_pick']}];
const by = n => jobs.find(x => x.name === n), name = x => x && x.name;
console.log(JSON.stringify({
  page: name(followUp({type: 'Extract'}, [by('004_merge')])),                  // a queued Extract of a running MergePicks
  merge: name(followUp({type: 'MergePicks'}, [by('002_pick'), by('003_deep')])),
  other: name(followUp({type: 'MergePicks'}, [by('002_pick'), by('006_manual')])),    // one input it cannot follow
  live: name(followUp({type: 'Extract'}, [by('007_pick')])),
  liveMerge: name(followUp({type: 'Extract'}, [by('009_merge')])),             // a merge Live's pickers feed
  liveMergeLive: name(followUp({type: 'Extract', live_stage: 'extract'}, [by('009_merge')])),
  cpuBesideLive: name(followUp({type: 'MergePicks'}, [by('007_pick')])),       // a Live pick stage's merge (no GPU)
  class2d: name(followUp({type: 'Class2D'}, [by('008_extract')])),
  none: name(followUp({type: 'Extract'}, [])),
  inputs: Object.fromEntries(['Pick', 'Extract', 'MergePicks', 'Denoise', 'Class2D', 'Refine3D'].map(t => [t, followInputs(types[t]).map(i => i.name)])),
  form: name(followChoice('MergePicks', ['5, 2, 3'])),                         // the list of a MergePicks form
  formDone: name(followChoice('MergePicks', ['5'])),
  formOther: name(followChoice('MergePicks', ['2, 6'])),
  formExtract: name(followChoice('Extract', ['4'])),
}));
"""


def _function(src, name):
    a = src.index(f"\nfunction {name}(")
    return src[a:src.index("\n}\n", a) + 3]


@node
def test_the_pages_start_beside_a_running_input_as_the_queue_does():
    dash = _dash()
    assert "const FOLLOWS" not in dash and "FOLLOWS[" not in dash                  # no table of its own
    code = (_line(dash, "const followsOf = ") + _function(dash, "followUp") + _line(dash, "const followCpu = ")
            + _function(dash, "liveAbove") + _line(dash, "const followInputs = ")
            + _function(dash, "followChoice") + FOLLOW_JS)
    out = _node(code, _served(), "follows", "inputs", "type", "cpu_job")
    assert out["page"] == "004_merge" and out["merge"] == "002_pick", out
    # an ordinary Extract never starts beside a merge whose pickers Live runs (scheduler.beside walks the ancestors)
    assert out["liveMerge"] is None and out["liveMergeLive"] == "009_merge" and out["cpuBesideLive"] == "007_pick", out
    assert out["other"] is None and out["live"] is None and out["class2d"] is None and out["none"] is None, out
    assert out["inputs"] == dict(Pick=["micrographs"], Extract=["picks"], MergePicks=["picks"],
                                 Denoise=["micrographs", "tomograms"], Class2D=[], Refine3D=[]), out
    assert out["form"] == "002_pick" and out["formDone"] is None and out["formOther"] is None, out
    assert out["formExtract"] == "004_merge", out
    # the job page's Start-beside button, the list's "starts beside" text and the form's tick all ask followUp
    assert "followUp({type: j.type, live_stage: j.live_stage || meta.live_stage}, pend)" in dash
    assert "j.follow && followUp(j, p)" in dash
    # the job page's status line reads the same unfinished inputs (a queued job's page drew nothing without it)
    page = dash[dash.index("followUp({type: j.type, live_stage"):]
    page = page[:page.index("\n}\n")]
    assert "!up && liveAbove(pend)" in page
    assert "pend.every(x => x.status === 'running') ? 'now'" in page                # (every input runs, as beside)
    assert "!meta.lane && !(j.live_stage || meta.live_stage)" in page              # (no Wait / Start beside in Live)
    assert "const pend = j.status === 'queued' ? pendingInputs(meta) : [];" in dash
    assert "${followsOf(type) && !edit && !stage ||" in dash and "followChoice(type, sels.map(el => el.value))" in dash


# ------------------------------------------------------------------ the node graph takes what the forms take (B3)
@pytest.fixture(scope="module")
def everything(tmp_path_factory):
    """tests/fidelity_project.py: a job of every type, nothing runs."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fidelity_project as fp
    from celeris.jobinputs_core import Cached
    prj = fp.build_all(str(tmp_path_factory.mktemp("rules") / "prj"))["prj"]
    cp = Cached(prj)
    return prj, cp, [cp.job(int(i)) for i in cp.rows["id"].tolist()]


def test_every_type_an_input_names_has_an_output_socket():
    from celeris import jobgraph
    from celeris.jobinputs_core import _reg
    reg = _reg()
    none = sorted({s for sp in reg.values() for i in sp.inputs for s in i.types
                   if s in reg and not jobgraph.outputs(s, {}, None, reg)})
    assert none == [], f"no wire can leave these: {none}"
    assert jobgraph.outputs("TomoPick", {}, None, reg) == ["locations"]          # 3D picks, as TomoHandPick
    assert jobgraph.outputs("TomoExtract", {}, None, reg) == ["particles"]       # tilt-stack particles
    assert set(jobgraph.SOCKET.values()) | {jobgraph.RESULTS} == set(jobgraph.KINDS)


def test_the_node_graph_takes_exactly_what_input_refusal_takes(everything):
    """Every (input of every job type, job of the project) pair: a wire is legal exactly when the form's rule says so,
    and the job types offered for a new draft are the ones whose input takes the job."""
    from celeris import jobgraph, uimeta
    from celeris.jobinputs_core import _reg, input_refusal
    prj, cp, all_jobs = everything
    reg = _reg()
    assert len({j.type for j in all_jobs}) > 80
    differ, n = [], 0
    for src in all_jobs:
        if src.status in jobgraph.UNUSABLE:
            continue
        takes = set()
        for t, sp in reg.items():
            for inp in sp.inputs:
                form = input_refusal(cp, sp, inp, src, reg)
                wire = jobgraph._refusal(cp, sp, inp, src, reg)
                n += 1
                if (form is None) != (wire is None):
                    differ.append((src.name, f"{t}.{inp.name}", form, wire))
                if form is None and t not in uimeta.HIDDEN:
                    takes.add((t, inp.name))
        offered = {(x["type"], i["name"]) for x in jobgraph.targets(prj, src.id)["types"] for i in x["inputs"]}
        if offered != takes:
            differ.append((src.name, "new drafts", sorted(takes - offered), sorted(offered - takes)))
    assert n > 10000 and not differ, differ[:10]


def test_tomography_picks_and_particles_wire_as_the_forms_make_them(everything):
    from celeris import jobgraph
    prj, cp, all_jobs = everything
    first = lambda t: next(j for j in all_jobs if j.type == t and j.status not in jobgraph.UNUSABLE)   # noqa: E731

    def offered(t):
        return {(x["type"], i["name"]) for x in jobgraph.targets(prj, first(t).id)["types"] for i in x["inputs"]}
    assert {("TomoExtract", "picks"), ("TomoHandPick", "candidates"), ("TomoCropSubvolumes", "picks")} <= offered("TomoPick")
    assert ("Class2D", "particles") in offered("TomoExtract")
    assert ("TomoExtract", "picks") in offered("TomoRefine3D")


@node
def test_the_pages_socket_kinds_only_colour():
    """web/jobgraph.js while a wire is dragged: an input is greyed by kind only when the job has another socket of a
    kind the input names; else the server's answer (jobgraph.targets) decides."""
    js = open(os.path.join(WEB, "jobgraph.js"), encoding="utf-8").read()
    assert "if (jgKindOff(dr, inp)) return {ok: false, off: true" in js
    assert "const fits = x => (x.inputs || []).find(i => !jgKindOff(dr, i));" in js
    out = _node(_line(js, "const jgKindOff = ") + r"""
const refine = {n: {outputs: ['maps', 'masks']}, kind: 'maps'}, sp = {n: {outputs: ['poses', 'maps']}, kind: 'maps'};
const picks = {kinds: ['locations', 'particles', 'poses']};
console.log(JSON.stringify([jgKindOff(refine, picks), jgKindOff(sp, picks), jgKindOff({...sp, kind: 'poses'}, picks),
  jgKindOff(refine, {kinds: []}), jgKindOff(refine, {kinds: ['maps']})]));""", {})
    # a tomography refinement (maps, masks) as an extraction's picks: asked; a job with a poses socket: drag that one
    assert out == [False, True, False, False, False], out


# ----------------------------------------------------------------------------------- job-number mask settings (B4)
def test_mask_settings_offer_every_job_that_writes_a_mask():
    from celeris.jobinputs_core import MASK_WRITERS, type_holds
    assert set(uimeta.MASK_JOBS) == {"MaskCreate", "ImportMap"} | set(MASK_WRITERS)
    assert {"SubParticles", "SubtomoRefine"} <= set(uimeta.MASK_JOBS)
    assert all("mask" in type_holds(t) for t in uimeta.MASK_JOBS)
    served = _served()
    mask = next(f for f in served["Sharpen"]["settings"] if f["name"] == "mask")
    assert {"SubParticles", "SubtomoRefine", "MaskCreate"} <= set(mask["job_types"])


# -------------------------------------------------------------------------------------- half-set record chip (B6)
def test_the_half_set_record_chip_is_for_the_types_that_hold_half_maps():
    """Checks (jobdata.checks) and the job page (dash.js validationNote) say "Half-set record unavailable" for a
    result without a record exactly when its type holds half maps - both from the registry's holds."""
    from celeris import jobdata
    from celeris.jobinputs_core import type_holds
    served = _served()
    for t in ("StatePathway", "SubParticles", "TomoClass3D", "Refine3D", "Sharpen", "ImportMap"):
        assert jobdata.half_record_type(t), t
    for t in ("HelicalSearch", "HelicalSymmetry", "Extract", "MaskCreate", "Class2D"):
        assert not jobdata.half_record_type(t), t
    for t, d in served.items():                    # what the page reads is what the checks read
        assert ("halves" in d["holds"]) == jobdata.half_record_type(t) == ("halves" in type_holds(t)), t
    dash = _dash()
    assert "HALF_RECORD_JOBS" not in dash and not hasattr(jobdata, "HALF_RECORD_JOBS")
    assert "return halfRecordType(type)" in dash


@node
def test_the_pages_half_set_chip_reads_the_served_holds():
    out = _node(_line(_dash(), "const halfRecordType = ")
                + "console.log(JSON.stringify(Object.keys(types).filter(halfRecordType)))", _served(), "holds")
    from celeris import jobdata
    assert set(out) == {t for t in SPECS if jobdata.half_record_type(t)}
    assert {"StatePathway", "SubParticles", "TomoClass3D"} <= set(out) and not {"HelicalSearch", "HelicalSymmetry"} & set(out)


def test_checks_say_record_unavailable_by_holds():
    from types import SimpleNamespace
    from celeris import jobdata
    job = lambda t: SimpleNamespace(type=t, params={}, name="001_x", status="finished")    # noqa: E731
    said = lambda t, s: [c["text"] for c in jobdata.checks(job(t), s) if c.get("source") == "validation"]   # noqa: E731
    assert any("record unavailable" in x for x in said("TomoClass3D", {}))
    assert said("HelicalSearch", {}) == []
    # a SubParticles made without its reconstruction says why nothing was assessed (validation.not_assessed's record)
    from celeris.validation import not_assessed
    s = {}
    not_assessed(s, "No reconstruction of the sub-particles was made: there are no half maps and no FSC here.")
    assert any("not assessed" in x and "No reconstruction" in x for x in said("SubParticles", s))


# ------------------------------------------------------------------------------ the header's Next button (B7)
@node
def test_the_header_next_button_is_suggest_nexts_first_answer(everything):
    """The job page's Next / Then button is jobinputs.suggest_next's first answer (served: /api/project/suggest),
    for the types the page's own table of usual next steps had no entry for too; that table is gone."""
    from celeris.jobinputs import suggest_next
    prj, cp, all_jobs = everything
    dash = _dash()
    assert "const NEXT = {" not in dash and "types[NEXT[" not in dash
    assert '<span id="nextslot" class="nextslot"></span>' in dash          # nothing drawn before the answer
    assert "on('nextj'" not in dash                                        # ... and no handler of the table's button
    sug = {}
    for t in ("TemplateMatch", "MergePicks", "Reconstruct", "Sieve", "Pick"):
        j = next(x for x in all_jobs if x.type == t and x.status == "finished")
        sug[t] = [x for x in suggest_next(prj, j.id) if x["type"] != "workflow"]
        assert sug[t], t
    code = ("const esc = s => String(s), jobs = [{name: '090_extract', type: 'Extract', status: 'failed', id: 90, inputs: ['001_x']}];"
            "const jobTypeName = t => (types[t] || {}).name || t;"
            + _line(dash, "const nextName = ") + _line(dash, "const nextLabel = ") + _line(dash, "const nextWord = ")
            + _line(dash, "const nextFailed = ") + _line(dash, "const nextOther = ") + _line(dash, "const nextMark = ")
            + _function(dash, "nextSlotHtml")
            + f"const S = {json.dumps(sug)};"
            "const j = {name: '001_x', status: 'finished'};"
            "console.log(JSON.stringify({done: Object.fromEntries(Object.entries(S).map(([t, s]) => [t, nextSlotHtml(j, s, false)])),"
            " running: nextSlotHtml({name: '001_x', status: 'running'}, S.Pick, false), kept: nextSlotHtml({name: '001_x', status: 'cancelled'}, S.Pick, true),"
            " none: nextSlotHtml(j, [], false)}));")
    out = _node(code, _served(), "name")
    served = _served()
    for t, s in sug.items():
        name = re.sub(r"\s*\([^)]*\)\s*$", "", served[s[0]["type"]]["name"])     # (dash.js nextLabel)
        first = re.sub("^" + s[0]["type"] + "(?=,|$)", name, s[0]["title"]) if s[0].get("title") else name
        assert f'<button id="nextj"' in out["done"][t] and f">Next: {first}</button>" in out["done"][t], (t, out["done"][t])
    assert ">Then: " in out["running"] and ">Next: " in out["kept"] and out["none"] == ""
    assert "090 (" in out["done"]["Pick"] and "failed" in out["done"]["Pick"]      # a failed job of that step is named


def test_no_list_without_a_reader():
    """jobinputs_core.ALIGNMENT_ORDER (an order of alignment job types nothing read) is gone, re-export included."""
    from celeris import jobinputs, jobinputs_core
    assert not hasattr(jobinputs_core, "ALIGNMENT_ORDER") and not hasattr(jobinputs, "ALIGNMENT_ORDER")
