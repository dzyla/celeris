# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's job forms in a real browser (headless Chromium; skipped without playwright): what the New job forms,
the job list and the job pages send and show, against a dashboard on a temporary project (CPU, ~1 min).

    CELERIS_DEVICE=cpu pytest -q tests/test_dashjs_forms_browser.py
"""
import json
import os
import socket
import subprocess
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _jobs(p):
    """Jobs the forms below choose from (made as the jobs write their rows; nothing runs)."""
    out = {}
    for t, lab, params in (("Import", "a", dict(apix=1.0)), ("Import", "b", dict(apix=1.0)),
                           ("MotionCtf", "stain", dict(apix=1.0, bin=1, stain=True)),
                           ("Pick", "p", dict(diameter_a=150.0)), ("TomoReconstruct", "tr", {}),
                           ("TomoPolish", "tpol", {})):
        j = p.new_job(t, params, [], lab)
        p.set_status(j, "finished", {})
        out[lab] = p.job(j.id)
    r3 = p.jobs()                                       # (the first refinement of _project)
    r3 = p.job(int(r3[r3["type"] == "Refine3D"]["id"].min()))
    sel = p.new_job("Select", dict(source=r3.id), [r3], "sel")
    p.set_status(sel, "finished", {})
    out["sel"] = p.job(sel.id)
    pw = p.new_job("Pick", dict(micrographs=out["stain"].id), [out["stain"]], "pw")   # (waits for a diameter)
    p.set_status(pw, "waiting", {})
    out["pw"] = p.job(pw.id)
    tp = p.new_job("TomoPick", dict(diameter_a=150.0), [], "tp")
    p.set_status(tp, "finished", {})
    out["tp"] = p.job(tp.id)
    other = p.new_job("Select", dict(source=r3.id), [r3], "sel2")      # (a newer Select: not the form's default)
    p.set_status(other, "finished", {})
    # a Select of 2D classes of tilt-stack particles: what a TomoExtract takes as its picks (jobinputs: a Select of a
    # refinement's particles is refused there, and the form's candidates leave it out)
    x0 = p.new_job("TomoExtract", dict(picks=tp.id, tilts=None), [tp], "tx0")
    p.set_status(x0, "finished", {})
    c2t = p.new_job("Class2D", dict(particles=x0.id), [x0], "c2t")
    p.set_status(c2t, "finished", {})
    selt = p.new_job("Select", dict(source=c2t.id), [c2t], "selt")
    p.set_status(selt, "finished", {})
    out["selt"] = p.job(selt.id)
    seltf = p.new_job("Select", dict(source=c2t.id), [c2t], "seltf")    # (ended without a result: not in the form's lists)
    p.set_status(seltf, "failed", {})
    out["seltf"] = p.job(seltf.id)
    for t, lab, params, ins in (("CtfRefine", "ctf", dict(refine=r3.id, particles=sel.id, input_job=sel.id), [sel]),
                                ("CtfRefine", "ctfcls", dict(refine=r3.id, particles=sel.id, input_job=sel.id, cls=1),
                                 [sel]),
                                ("TomoExtract", "tx", dict(picks=tp.id, select=selt.id, tilts=None), [selt]),
                                # (made from a Select TomoExtract refuses: a Select of a refinement's particles)
                                ("TomoExtract", "txbad", dict(picks=tp.id, select=sel.id, tilts=None), [sel]),
                                # (made from a Select that has failed since)
                                ("TomoExtract", "txgone", dict(picks=tp.id, select=seltf.id, tilts=None), [seltf])):
        j = p.new_job(t, params, ins, lab)
        p.set_status(j, "finished", {})
        out[lab] = p.job(j.id)
    return out


@pytest.fixture(scope="module")
def dash(tmp_path_factory):
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    from test_dashboard_nav import _project
    from celeris.project import Project
    tmp = tmp_path_factory.mktemp("dashjs")
    root, other = str(tmp / "prj"), str(tmp / "other")
    names = _project(root)
    made = _jobs(Project(root))
    _project(other)                                     # a second project with the same job numbers
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = dict(os.environ, CELERIS_CONFIG_DIR=str(tmp / "cfg"), CELERIS_DEVICE="cpu", CELERIS_WEB_NO_PASSWORD="1",
               CELERIS_TERMS_DIALOG="0", CELERIS_ACCEPT_LICENSE="1", PYTHONPATH=os.pathsep.join(sys.path))
    proc = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", root,
                             "--workdir", str(tmp / "w")], env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        if "Celeris dashboard on" in line:
            break
    time.sleep(1.0)
    pw = sync_playwright().start()
    try:
        b = pw.chromium.launch()
    except Exception as e:                              # noqa: BLE001
        pw.stop(); proc.terminate()
        pytest.skip(f"no browser: {e}")
    try:
        yield dict(browser=b, port=port, root=root, other=other, names=names, made=made)
    finally:
        b.close(); pw.stop(); proc.terminate()


def _open(dash):
    pg = dash["browser"].new_page(viewport={"width": 1400, "height": 900})
    from urllib.parse import quote
    pg.goto(f"http://127.0.0.1:{dash['port']}/project?project={quote(dash['root'])}", wait_until="domcontentloaded")
    pg.wait_for_function("Object.keys(types).length > 0 && jobs.length > 0 && PROJECT", timeout=30000)
    pg.evaluate("clearTimeout(pollTimer)")              # (no list poll redrawing the page under a test)
    return pg


def _copy_form(pg, name, deadline_ms=30000):
    """Duplicate with changes of job `name` (the job page's form: /api/project/job, formParams), returned once the form
    has settled: every request it makes after it is drawn (candidates, prefill, context, ...) answered and handled, the
    requests those handlers make too, and nothing new asked for 300 ms (a debounced request: the particles note's 120 ms)
    - its selects are pruned to the server's candidates and its inputs prefilled after it is drawn. Fails when that has
    not happened within deadline_ms."""
    settled = pg.evaluate("""async ([n, ms]) => {
        const orig = window.api, pending = [], until = Date.now() + ms;
        let answered = 0;
        const left = () => new Promise(r => setTimeout(r, Math.max(0, until - Date.now())));
        window.api = (...a) => { const r = orig(...a); pending.push(r); r.then(() => answered++, () => answered++); return r; };
        try {
          const d = await Promise.race([orig('/api/project/job?job=' + encodeURIComponent(n)), left()]);
          if (!d) return false;
          jobForm(d.type, formParams(d));
          for (;;) {
            if (Date.now() >= until) return false;
            const seen = pending.length;
            await Promise.race([Promise.allSettled(pending), left()]);
            await new Promise(r => setTimeout(r, 300));
            if (pending.length === seen && answered === seen) return true;   // (every request answered, none new)
          }
        } finally { window.api = orig; }
    }""", [name, deadline_ms])
    assert settled, f"the copy form of {name} did not settle within {deadline_ms} ms"
    pg.wait_for_selector("#frun", timeout=15000)


def _form(pg, type_, params):
    pg.evaluate("([t, p]) => jobForm(t, p)", [type_, params])
    pg.wait_for_selector("#frun", timeout=15000)


def test_back_to_all_job_types_shows_the_job_types(dash):
    """A New job form's "All job types" button opens the job picker (its click event was taken for the job to schedule
    after: every type filtered out, "The server did not send job types")."""
    pg = _open(dash)
    try:
        _form(pg, "Sharpen", {"refine": int(dash["names"][0][:3])})
        pg.click("#fback")
        pg.wait_for_selector("#main .jt, #main .empty", timeout=10000)
        assert pg.evaluate("document.querySelectorAll('#main .jt').length") > 5
        assert "did not send job types" not in pg.inner_text("#main")
    finally:
        pg.close()


def test_a_project_switch_takes_the_old_form_away(dash):
    """Switching to another project of the dashboard: the old project's form is gone at once (it stayed clickable
    while the new project's list loaded, and api() already named the new project: its settings were queued there),
    and a form whose project is no longer the tab's refuses to send."""
    pg = _open(dash)
    try:
        root, other = dash["root"], dash["other"]
        rid = int(dash["names"][0][:3])
        posted = []
        pg.route("**/api/project/new", lambda r: (posted.append(r.request.headers.get("x-celeris-project")),
                                                 r.fulfill(status=400, content_type="application/json",
                                                           body='{"detail": "test: not made"}')))
        # a form left open while the tab names another project: refused, nothing sent
        _form(pg, "Sharpen", {"refine": rid})
        pg.evaluate("o => setProject(o)", other)
        pg.click("#frun")
        pg.wait_for_timeout(600)
        assert posted == [] and pg.inner_text("#ferr").strip()
        pg.evaluate("r => setProject(r)", root)
        # the switch itself: the list of the new project held back, the old form must be gone meanwhile
        held = []
        is_list = lambda u: u.split("?")[0].endswith("/api/project")
        pg.route(is_list, lambda r: held.append(r))
        _form(pg, "Sharpen", {"refine": rid})
        pg.evaluate("o => { openProject(o); }", other)
        try:
            pg.wait_for_function("o => PROJECT === o", arg=other, timeout=15000)
            form_left = pg.evaluate("!!document.getElementById('frun')")
        finally:
            pg.unroute(is_list)
            for r in held:
                r.continue_()
        assert not form_left
    finally:
        try:
            pg.evaluate("r => openProject(r)", dash["root"])
            pg.wait_for_function("r => PROJECT === r", arg=dash["root"], timeout=15000)
        finally:
            pg.close()




@pytest.mark.parametrize("lab,inp,sel", [("ctf", "refine", "sel"), ("tx", "picks", "selt")])
def test_copy_with_changes_keeps_the_selection_as_its_input(dash, lab, inp, sel):
    """Duplicate with changes of a job made from a Select whose params keep the job behind it (CtfRefine: refine = the
    refinement, input_job = the Select; TomoExtract: picks = the picks, select = the Select): the form's input is the
    Select (jobspec.input_refs, as a rerun) - it took the job behind, every particle of it. Read once the form has
    settled: its selects are pruned to the server's candidates and its inputs prefilled after it is drawn. (The
    TomoExtract here was made from a Select of a refinement, which TomoExtract refuses: the prune put the TomoPick in its
    place a moment later, and the test passed only when it read the value first - under load it did not.)"""
    pg = _open(dash)
    try:
        j = dash["made"][lab]
        _copy_form(pg, j.name)
        pg.wait_for_selector("#frun", timeout=15000)
        assert pg.evaluate("i => String(document.getElementById('in_' + i).value).split(':')[0]", inp) \
            == str(dash["made"][sel].id)
    finally:
        pg.close()


@pytest.mark.parametrize("lab,sel", [("txbad", "sel"), ("txgone", "seltf")])
def test_copy_whose_input_is_refused_now_chooses_nothing_in_its_place(dash, lab, sel):
    """Duplicate with changes of a job whose input this job type does not take (txbad: a TomoExtract made from a Select
    of a refinement's particles - the server's candidates prune it) or that the form's list does not hold (txgone: its
    Select has failed since): the input the copy came with must not be swapped unseen for a job of the list - the
    TomoPick behind the Select (every particle) or another Select. Nothing is chosen (Add is refused until a job is),
    and the select names the job it cannot use."""
    pg = _open(dash)
    try:
        _copy_form(pg, dash["made"][lab].name)
        assert pg.evaluate("document.getElementById('in_picks').value") == ""
        shown = pg.evaluate("(e => e.options[e.selectedIndex].textContent)(document.getElementById('in_picks'))")
        assert shown.startswith(f"{dash['made'][sel].id:03d}") and "cannot be used here" in shown, shown
        # a draft of the form keeps the job it came with (opened again, it refuses it again), not the empty choice
        kept = pg.evaluate("String(CelerisDrafts.capture(types['TomoExtract'], 'TomoExtract').picks)")
        assert kept.split(":")[0].lstrip("0") == str(dash["made"][sel].id), kept
        posted = []
        pg.route("**/api/project/new", lambda r: (posted.append(r.request.post_data),
                                                 r.fulfill(status=400, content_type="application/json",
                                                           body='{"detail": "test: not made"}')))
        pg.click("#frun")
        pg.wait_for_function("document.getElementById('ferr').textContent.trim() !== ''", timeout=10000)
        assert posted == [] and "picks" in pg.inner_text("#ferr").lower(), (posted, pg.inner_text("#ferr"))
    finally:
        pg.close()


def test_a_draft_opened_from_a_running_live_streams_form_is_a_new_job(dash):
    """A draft opened (rail's Queue: Open) while a running Live stream's form was shown kept that form's liveStream:
    Add of the draft changed the stream's settings instead of queueing a new job, and its inputs were not checked."""
    pg = _open(dash)
    try:
        left = pg.evaluate("""() => {
            localStorage.setItem('celeris-drafts|' + PROJECT,
                                 JSON.stringify({d1: {id: 'd1', type: 'Class2D', params: {}, label: '', t: Date.now()}}));
            liveStream = 'pick';
            CelerisDrafts.open('d1');
            return liveStream; }""")
        assert left is None, left
    finally:
        pg.close()


@pytest.mark.parametrize("type_,inp", [("TomoExtract", "picks"), ("TomoCtfRefine", "stacks"),
                                       ("TomoPolish", "stacks")])
def test_tomo_tilt_series_override_is_not_preselected(dash, type_, inp):
    """The optional tilt series of an extraction / a tilt correction (default: the particles' own) starts empty: the
    form preselected the newest tilt-series job of the project, maybe of other series, and the job cut from it."""
    pg = _open(dash)
    try:
        src = dash["made"]["tp" if type_ == "TomoExtract" else "tx"]
        _form(pg, type_, {inp: src.id})
        assert pg.evaluate("document.getElementById('in_tilts').value") == ""
    finally:
        pg.close()



def test_motionctf_dose_hint_uses_the_import_chosen_now(dash):
    """MotionCtf's dose: the frames per movie come from the chosen Import's movie header (/api/project/jobview). A
    late answer for the Import chosen before (40 frames) overwrote the one chosen now (20 frames), and per frame…
    multiplied by 40: 1 e/A^2 per frame became 40 in all, 2 per frame on the 20-frame movies."""
    pg = _open(dash)
    try:
        a, b = dash["made"]["a"], dash["made"]["b"]
        held = {}
        pg.route("**/api/project/jobview?*", lambda r: held.setdefault(r.request.url.split("job=")[1].split("&")[0], r))
        _form(pg, "MotionCtf", {"movies": a.id})
        pg.wait_for_function("() => true")
        pg.select_option("#in_movies", str(b.id))
        for _ in range(50):
            if len(held) >= 2:
                break
            pg.wait_for_timeout(100)
        from urllib.parse import quote
        frames = {a.name: 40, b.name: 20}
        for name in (b.name, a.name):                   # the answer for b first, a's (the old choice) last
            held[quote(name)].fulfill(status=200, content_type="application/json",
                                      body=json.dumps(dict(header=dict(frames=frames[name]))))
            pg.wait_for_timeout(300)
        help_ = pg.evaluate("document.getElementById('f_dose_total').parentElement.innerText")
        assert "20 frames" in help_ and "40 frames" not in help_, help_
    finally:
        pg.close()



def test_pasted_rounds_of_a_subtomo_refinement_stay_json(dash):
    """Paste settings of a SubtomoRefine: its rounds (a list of objects) were written into the form as
    "[object Object], [object Object]" and the job refused them. They are written as the form shows them first: JSON."""
    pg = _open(dash)
    try:
        _form(pg, "SubtomoRefine", {})
        rounds = [dict(name="r1", iterations=2), dict(name="r2", iterations=3)]
        pg.evaluate("v => presetSetField('SubtomoRefine', types.SubtomoRefine.settings.find(f => f.name === 'rounds'),"
                    " v)", rounds)
        txt = pg.evaluate("document.getElementById('f_rounds').value")
        assert json.loads(txt) == rounds, txt
    finally:
        pg.close()


def test_an_old_extract_preview_does_not_paint_a_new_form(dash):
    """Extract form 1 left before its preview came back, Extract form 2 opened: form 1's answer was drawn into form 2
    (the checks looked for any #xtiles - form 2's - and form 1's own request counter)."""
    pg = _open(dash)
    try:
        held = []
        pg.route("**/api/project/extract_preview?*", lambda r: held.append(r))
        pk = dash["made"]["p"].id
        _form(pg, "Extract", {"picks": pk})
        for _ in range(50):
            if held:
                break
            pg.wait_for_timeout(100)
        assert len(held) == 1
        _form(pg, "Extract", {"picks": pk})
        pg.wait_for_timeout(300)
        held[0].fulfill(status=400, content_type="application/json", body='{"detail": "ANSWER FOR FORM 1"}')
        pg.wait_for_timeout(500)
        assert "FORM 1" not in pg.evaluate("document.getElementById('xinfo').innerText")
    finally:
        pg.unroute("**/api/project/extract_preview?*")
        for r in held[1:]:
            try:
                r.continue_()
            except Exception:                   # noqa: BLE001 - (a request of a form already left)
                pass
        pg.close()


def test_the_size_page_keeps_looking_while_motion_correction_is_queued(dash):
    """A Pick waiting for a diameter on a MotionCtf still queued: its size page asked for micrographs once and looked
    again only while the MotionCtf ran, so it stayed empty when micrographs came. It keeps looking while queued."""
    pg = _open(dash)
    try:
        asked = []
        pg.route("**/api/project/mics?*", lambda r: (asked.append(1), r.fulfill(
            status=200, content_type="application/json",
            body=json.dumps(dict(rows=[], n=0, rev=len(asked), status="queued")))))
        pg.evaluate("n => showJob(n)", dash["made"]["pw"].name)
        pg.wait_for_selector("#szc", timeout=15000)
        pg.wait_for_timeout(9500)
        assert len(asked) >= 2, asked
    finally:
        pg.close()


@pytest.mark.parametrize("summary,want,never", [
    (dict(files=dict(relion="export/particles.star", relion_optimisation_set="export/optimisation_set.star"),
          poses="none"), [], ["Fitted optics", "cryoSPARC"]),                     # tomography: RELION 5 files only
    (dict(files=dict(relion="export/particles.star"), optics="on the fly", relion_optics="columns", poses="3d"),
     ["optics table"], ["cryoSPARC"]),                                    # format relion, optics fitted
    (dict(files=dict(relion="a.star", cryosparc="b.star"), optics="on the fly", relion_optics="columns", poses="3d"),
     ["optics table", "corrected images"], []),
    (dict(files=dict(relion="a.star"), optics="none", poses="3d"), ["none to write"], ["cryoSPARC"])])
def test_the_export_page_says_only_what_the_export_wrote(dash, summary, want, never):
    """ExportParticles' page: a tomography export (RELION 5 files, no optics fields in its summary) read as fitted
    optics written on the fly with cryoSPARC corrected images; the optics row comes from the summary's fields and
    names cryoSPARC only when cryoSPARC files were written."""
    pg = _open(dash)
    try:
        txt = pg.evaluate("s => { const st = document.createElement('div'); document.body.append(st);"
                          " stageExportParticles(st, {summary: s}); const t = st.innerText; st.remove(); return t; }",
                          summary)
        assert all(w in txt for w in want) and not any(n in txt for n in never), txt
    finally:
        pg.close()


def test_copy_of_a_ctfrefine_of_one_class_keeps_the_class_input(dash):
    """CtfRefine made from a Select of one class (params refine = the classification, cls = the class, input_job = the
    Select): its copy's input stays "refinement:class" as main sent it - the Select with the class number (a class of
    the job behind it) was refused when made."""
    pg = _open(dash)
    try:
        j = dash["made"]["ctfcls"]
        pg.evaluate("async n => { const d = await api('/api/project/job?job=' + encodeURIComponent(n));"
                    " jobForm(d.type, formParams(d)); }", j.name)
        pg.wait_for_selector("#frun", timeout=15000)
        v = pg.evaluate("String(document.getElementById('in_refine').value)")
        assert v.split(":")[0] != str(dash["made"]["sel"].id), v
    finally:
        pg.close()


def test_a_copy_finds_upstream_poses_again_and_never_names_them(dash):
    """Copy of a refinement whose poses were found upstream of its particles (a Select of 2D classes of a
    refinement): the copy form does not send them as the poses input - sent, they would be taken as named by the
    user and no longer checked against the start map at the run (jobinputs_apply.POSES_NAMED) - and the copy finds
    them again for its own inputs."""
    import numpy as np
    from celeris import jobs
    from celeris.jobinputs_apply import POSES_NAMED
    from celeris.project import Project
    from test_poses_lineage import _extract, _refinement, _sel_2d_of
    prj = Project(dash["root"])
    uid = np.arange(50)
    r = _refinement(prj, _extract(prj, uid, "copy_ex"), uid, "copy_r")
    s = _sel_2d_of(prj, r)
    old = jobs.new_job(prj, "Refine3D", {"particles": s.id}, {}, "found")
    assert old.params["poses"] == r.id and not old.params.get(POSES_NAMED)
    prj.set_status(old, "finished", dict(particles=25))
    pg = _open(dash)
    try:
        sent = []
        pg.route("**/api/project/new", lambda rq: (sent.append(json.loads(rq.request.post_data or "{}")),
                                                  rq.fulfill(status=400, content_type="application/json",
                                                             body='{"detail": "test: not made"}')))
        pg.evaluate("load()")
        pg.wait_for_function("n => jobs.some(j => j.name === n)", arg=prj.job(old.id).name, timeout=15000)
        pg.evaluate("n => showJob(n)", prj.job(old.id).name)
        pg.wait_for_selector("#edit", timeout=15000)
        pg.click("#edit")
        pg.wait_for_selector("#frun", timeout=15000)
        pg.wait_for_timeout(1500)                       # (the form's defaults filled in)
        pg.click("#frun")
        pg.wait_for_function("() => true", timeout=1000)
        for _ in range(50):
            if sent:
                break
            pg.wait_for_timeout(100)
        assert sent, "the copy form sent nothing"
        ins = sent[0].get("inputs") or {}
        assert str(ins.get("poses") or "") in ("", "0", "none"), ins
        made = jobs.new_job(prj, sent[0]["type"], ins, sent[0].get("settings") or {}, "copy")
        # found again: the refinement upstream of the Select, or the finished copied job on the same particles
        assert made.params.get("poses") in (r.id, old.id) and not made.params.get(POSES_NAMED), made.params
    finally:
        pg.close()
