# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Notes among a job's warnings (celeris.notes: a summary warning starting with "note: " is a check that could not
decide - the class check abstaining, anisotropy on a tilted collection): never counted as a warning by the job list's
mark, the End to end page, the report's final cards and steps, the Checks data or api JobResult.warnings; each shows
them apart. CPU, no GPU work.

    pytest -q tests/test_notes.py
"""
from celeris import e2e
from celeris.jobspec import warn_mark
from celeris.notes import NOTE, is_note, notes_only, warnings_only
from celeris.project import Project

WARN = "the map may be wrong - its resolution differs 3.4 x between directions"
NOTE_TEXT = "the class check could not judge this map (a right map would be expected to reach cc 0.38, below 0.6)"


def test_note_helpers_and_warn_mark():
    ws = [WARN, NOTE + NOTE_TEXT]
    assert is_note(ws[1]) and not is_note(ws[0]) and not is_note(None)
    assert warnings_only(ws) == [WARN] and notes_only(ws) == [NOTE_TEXT]
    assert warn_mark(dict(warnings=ws)) == " · ⚠"
    assert warn_mark(dict(warnings=[NOTE + NOTE_TEXT])) == ""          # a note alone: no warning mark in the list
    assert warn_mark(dict()) == ""


def test_e2e_shows_notes_apart():
    rows = [dict(id=1, name="001_import", type="Import", label="", status="finished", inputs=[], params={}),
            dict(id=2, name="002_refine3d", type="Refine3D", label="", status="finished", inputs=[1], params={}),
            dict(id=3, name="003_refine3d", type="Refine3D", label="", status="finished", inputs=[2], params={})]
    summ = {1: dict(movies=2), 2: dict(resolution_a=3.3, warnings=[WARN, NOTE + NOTE_TEXT]),
            3: dict(resolution_a=3.2, warnings=[NOTE + NOTE_TEXT])}
    by = {j["id"]: j for j in e2e.overview(rows, summ)["route"]}
    assert by[2]["warnings"] == [WARN] and by[2]["notes"] == [NOTE_TEXT]
    assert by[3]["warnings"] == [] and by[3]["notes"] == [NOTE_TEXT]


def test_report_data_final_cards_and_steps(tmp_path):
    from celeris.report import report_data
    p = Project(str(tmp_path / "prj"))
    imp = p.new_job("Import", dict(root="/data", pattern="*.tif"), [], "movies")
    p.set_status(imp, "finished", dict(movies=24))
    r1 = p.new_job("Refine3D", dict(sym="C1"), [imp], "one")
    p.set_status(r1, "finished", dict(resolution_a=3.6, sym="C1", warnings=[WARN, NOTE + NOTE_TEXT]))
    r2 = p.new_job("Refine3D", dict(sym="C1"), [r1], "two")
    p.set_status(r2, "finished", dict(resolution_a=3.5, sym="C1", warnings=[NOTE + NOTE_TEXT]))
    p.mark_final(r1)
    p.mark_final(r2)
    d = report_data(p)
    card = {c["id"]: c for c in d["finals"]}
    assert card[r1.id]["warnings"] == [WARN] and card[r1.id]["notes"] == [NOTE_TEXT]
    assert card[r2.id]["warnings"] == [] and card[r2.id]["notes"] == [NOTE_TEXT]
    st = {s["id"]: s for s in d["steps"]}
    assert st[r1.id]["warnings"] == [WARN] and st[r1.id]["notes"] == [NOTE_TEXT]
    assert st[r2.id]["warnings"] == [] and st[r2.id]["notes"] == [NOTE_TEXT]
    assert "⚠" not in (st[r2.id]["key"] or "") and "⚠" in (st[r1.id]["key"] or "")


def test_checks_and_api_keep_notes_apart(tmp_path):
    import celeris as cel
    from celeris import jobdata
    prj = cel.open(str(tmp_path / "prj"), create=True)
    st = prj.store
    j = st.new_job("Refine3D", dict(sym="C1"), [], "one")
    st.set_status(j, "finished", dict(resolution_a=3.6, warnings=[WARN, NOTE + NOTE_TEXT]))
    ck = jobdata.checks(st.job(j.id), st.summary_of(j.id))
    assert [(c["kind"], c["source"], c["text"]) for c in ck if c["source"] in ("warning", "note")] == \
        [("caution", "warning", WARN), ("info", "note", NOTE_TEXT)]
    r = prj.job(j.id)
    assert r.warnings() == [WARN] and r.notes() == [NOTE_TEXT]
    assert r.warnings(notes=True) == [WARN, NOTE + NOTE_TEXT]


def test_refreshdiag_replaces_the_tilt_note():
    """refreshdiag strips the directional FSC's old entries before adding the new ones: the tilted-collection note too
    (else every refresh appended another copy)."""
    from celeris import refreshdiag
    note = NOTE + "the micrographs were collected tilted (42 deg, from their local-defocus planes). On tilted data ..."
    assert note.startswith(refreshdiag._DIR_WARN) and not NOTE_TEXT.startswith(refreshdiag._DIR_WARN)


def test_key_lines_use_warn_mark():
    """Key lines that marked any summary warning with their own ⚠ (DensityModify and ~15 others) use warn_mark: a
    note alone gives no mark."""
    from celeris import classavg, denmod, voltools
    base = dict(resolution_input_a=3.1, resolution_a=2.9)
    assert denmod.key(dict(base, warnings=[NOTE + NOTE_TEXT])) == "3.1 → 2.9 Å"
    assert denmod.key(dict(base, warnings=[WARN, NOTE + NOTE_TEXT])) == "3.1 → 2.9 Å · ⚠"
    # the delivered map cut at the input's resolution: the key says so beside the modified halves' number
    assert denmod.key(dict(base, warnings=[], map_lowpass_a=3.1)) == "3.1 → 2.9 Å · map.mrc 3.1 Å"
    assert denmod.key(dict(base, warnings=[], map_lowpass_a=2.9)) == "3.1 → 2.9 Å"
    import inspect
    for mod in (classavg, voltools):                 # (no own ⚠ test left in their key functions)
        assert 'if s.get("warnings") else' not in inspect.getsource(mod)


def test_jobreport_lists_notes_apart(tmp_path):
    from celeris import jobreport as jr
    p = Project(str(tmp_path / "prj"))
    imp = p.new_job("Import", dict(root="/data", pattern="*.tif"), [], "movies")
    p.set_status(imp, "finished", dict(movies=24))
    r1 = p.new_job("Refine3D", dict(sym="C1"), [imp], "one")
    p.set_status(r1, "finished", dict(resolution_a=3.6, sym="C1", warnings=[WARN, NOTE + NOTE_TEXT]))
    d = jr.build(p, r1.id)
    assert d["warnings"] == [WARN] and d["notes"] == [NOTE_TEXT]
    page = jr.render_html(d)
    box = page[page.index("<b>Warnings</b>"):]
    box = box[:box.index("</div>")]
    assert WARN in page and "Note: " + NOTE_TEXT in page
    assert NOTE_TEXT not in box and "<b>Notes</b>" in page


def test_figure_warnings_mark_notes_apart():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from celeris.plotstyle import warnings_text
    fig = plt.figure()
    warnings_text(fig, [WARN, NOTE + NOTE_TEXT])
    txt = fig.texts[-1].get_text()
    plt.close(fig)
    assert "⚠ " + WARN in txt and "Note: " + NOTE_TEXT in txt and "⚠ note:" not in txt
