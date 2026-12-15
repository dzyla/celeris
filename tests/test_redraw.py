# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Figures of finished jobs drawn again from saved numbers (redraw.py): only figure files change, the originals come back.

    CELERIS_DEVICE=cpu pytest -q tests/test_redraw.py
"""
import hashlib
import json
import os

import numpy as np
import pytest

from celeris import diagnostics as dg
from celeris import plots3d, redraw
from celeris.project import Project

quiet = dict(log=lambda *_: None)


def _cones(measured):
    rng = np.random.default_rng(0)
    u = rng.normal(size=(60, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    r, k = rng.uniform(3, 5, 60), np.arange(40) / 160.0
    f = np.clip(1.2 - k[None] * r[:, None], 0, 1)
    return dict(res_a={0.143: r}, directions=u, fsc=f, fsc_global=f.mean(0), box_a=160.0, apix=2.0, shells=40, half_angle_deg=20.0,
                global_res_a={0.143: 3.6}, sphericity={0.143: 0.95}, cfar=0.8, anisotropy=1.6, min_res_a=3.0, median_res_a=4.0,
                max_res_a=5.0, status="measured" if measured else "not measured", cone_measured=np.full(60, measured),
                measured_share=float(measured), mask_share=0.1, band_sd=0.1)


def _age(png):
    """As an earlier version left it: another picture, figure data of version 1 with the same headings."""
    js = png[:-4] + ".plot.json"
    s = json.load(open(js, encoding="utf-8"))
    s["version"] = 1
    json.dump(s, open(js, "w", encoding="utf-8"))
    open(png, "wb").write(b"old")


def old_job(P, measured=False):
    job = P.new_job("Refine3D", {}, label="t")
    dg.write_directional(job.out, _cones(measured), "my title", volume_size=0, **quiet)
    h = [dict(it=i, res=[9.0 - i], align_res=12, step=7.5, moved=0.5, pops=[1.0], seconds=4.0) for i in range(3)]
    plots3d.refine_history_figure(job.out("progress.png"), h, "my tag")
    P.set_status(job, "finished", dict(resolution_a=7.0, history=h))
    for n in ("fsc_directional.png", "progress.png"):
        _age(job.find(n))
    return P.job(job.id)


def _hashes(job):
    out = {}
    for d, dirs, files in os.walk(job.path):
        dirs[:] = [x for x in dirs if x != redraw.BACKUP_DIR]
        out.update({os.path.relpath(os.path.join(d, f), job.path): hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest()
                    for f in files if not f.startswith(".") and f != "job.json"})      # (job.json: the reservation's bookkeeping)
    return out


@pytest.mark.parametrize("measured", [False, True])
def test_only_the_figures_change_and_undo_brings_them_back(tmp_path, measured):
    P = Project(str(tmp_path / "p"))
    job = old_job(P, measured)
    before, summ = _hashes(job), P.summary_of(job)
    old_sub = json.load(open(job.find("progress.png")[:-4] + ".plot.json", encoding="utf-8"))["texts"][1]["text"]
    assert redraw.redraw(P, job.id, dry=True, **quiet)["drawn"] == ["fsc_directional", "progress"] and _hashes(job) == before
    r = redraw.redraw(P, job.id, **quiet)
    assert r["drawn"] == ["fsc_directional", "progress"], r
    after = _hashes(job)
    assert set(after) == set(before) and P.summary_of(job) == summ
    assert all(f.endswith((".png", ".plot.json")) for f in after if after[f] != before[f])
    s = json.load(open(job.find("fsc_directional.png")[:-4] + ".plot.json", encoding="utf-8"))
    assert s["texts"][1]["text"].startswith("my title · 60 cones of 20°") and s["version"] == 2
    assert bool(s["panels"][1]["bars"]) == measured
    assert open(job.find("progress.png"), "rb").read(4) == b"\x89PNG"
    g = json.load(open(job.find("progress.png")[:-4] + ".plot.json", encoding="utf-8"))      # one model stays one model
    assert len(g["panels"]) == 3 and g["texts"][1]["text"] == old_sub
    assert not redraw.redraw(P, job.id, **quiet)["drawn"]                 # up to date: not written again
    assert len(redraw.undo(P, job.id, **quiet)["restored"]) == 4 and _hashes(job) == before
    assert not os.path.exists(redraw._store(job))
    assert not [f for f in os.listdir(job.path) if f.startswith(".redraw_")]


def test_the_drawing_from_the_json_is_the_jobs_own(tmp_path):
    """directional_of gives the figure write_directional drew (up to the rounding of the file)."""
    out = lambda n: str(tmp_path / n)                                     # noqa: E731
    dg.write_directional(out, _cones(True), "t", volume_size=0, **quiet)
    a = json.load(open(out("fsc_directional.plot.json"), encoding="utf-8"))
    d, s = dg.directional_of(json.load(open(out("fsc_directional.json"), encoding="utf-8")))
    dg.directional_fsc_figure(out("again.png"), d, "t", s)
    b = json.load(open(out("again.plot.json"), encoding="utf-8"))
    assert a["texts"] == b["texts"]
    assert [x["h"] for x in a["panels"][1]["bars"]] == [x["h"] for x in b["panels"][1]["bars"]]


def test_a_failed_replacement_leaves_the_job_as_it_was(tmp_path, monkeypatch):
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    before, real, n = _hashes(job), os.replace, []

    def failing(src, dest):
        if ".redraw_" in str(src):
            n.append(1)
            if len(n) == 3:
                raise OSError("input/output error")
        real(src, dest)
    monkeypatch.setattr(os, "replace", failing)
    with pytest.raises(OSError):
        redraw.redraw(P, job.id, **quiet)
    monkeypatch.undo()
    assert _hashes(job) == before and not [f for f in _all(job) if ".redraw_" in f]


def test_running_jobs_and_missing_numbers_are_left(tmp_path):
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    os.remove(job.find("fsc_directional.json"))
    r = redraw.redraw(P, job.id, **quiet)
    assert r["drawn"] == ["progress"] and "not in the job" in r["left"]["fsc_directional"]
    P.set_status(job, "running")
    assert "not finished" in redraw.redraw(P, job.id, **quiet)["skipped"]


def _all(job):
    """Every file of the job, dot files and the copies folder included."""
    return {os.path.relpath(os.path.join(d, f), job.path) for d, _, fs in os.walk(job.path) for f in fs}


def test_a_dry_run_writes_nothing_at_all(tmp_path):
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    files, before = _all(job), _hashes(job)
    assert redraw.redraw(P, job.id, dry=True, **quiet)["drawn"] and _all(job) == files and _hashes(job) == before
    assert redraw.main(["--dry-run", "--undo", P.root, str(job.id)]) == 2


def _killed(*a, **k):
    raise KeyboardInterrupt


def test_a_change_cut_short_is_rolled_back_by_the_next_run(tmp_path, monkeypatch):
    """A killed process leaves its journal and no audit entry: the next undo (or redraw) moves the files back first."""
    from celeris import audit
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    before = _hashes(job)
    monkeypatch.setattr(audit, "append", _killed)
    monkeypatch.setattr(redraw, "_rollback", lambda *a, **k: None)         # (as if the process died here)
    with pytest.raises(KeyboardInterrupt):
        redraw.redraw(P, job.id, **quiet)
    assert _hashes(job) != before and os.path.exists(os.path.join(redraw._store(job), redraw.JOURNAL))
    monkeypatch.undo()
    assert "not drawn again" in redraw.undo(P, job.id, **quiet)["skipped"]
    assert _hashes(job) == before and not os.path.exists(os.path.join(redraw._store(job), redraw.JOURNAL))
    assert not [f for d, _, fs in os.walk(job.path) for f in fs if ".redraw_" in f or f.endswith(".before")]


def test_a_change_cut_short_after_its_audit_entry_is_finished(tmp_path, monkeypatch):
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    before = _hashes(job)
    monkeypatch.setattr(redraw, "_finish", _killed)
    with pytest.raises(KeyboardInterrupt):
        redraw.redraw(P, job.id, **quiet)
    monkeypatch.undo()
    drawn = _hashes(job)
    assert drawn != before
    assert not redraw.redraw(P, job.id, **quiet)["drawn"] and _hashes(job) == drawn       # (finished, then up to date)
    assert len(redraw.undo(P, job.id, **quiet)["restored"]) == 4 and _hashes(job) == before


def test_a_rollback_leaves_a_file_written_meanwhile(tmp_path, monkeypatch):
    from celeris import audit
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    before = _hashes(job)
    monkeypatch.setattr(audit, "append", _killed)
    monkeypatch.setattr(redraw, "_rollback", lambda *a, **k: None)
    with pytest.raises(KeyboardInterrupt):
        redraw.redraw(P, job.id, **quiet)
    monkeypatch.undo()
    js = job.find("fsc_directional.png")[:-4] + ".plot.json"
    open(js, "w").write("{}")                                             # (refreshdiag, meanwhile)
    redraw.undo(P, job.id, **quiet)
    after = _hashes(job)
    assert open(js).read() == "{}" and all(after[k] == before[k] for k in after if not k.endswith("fsc_directional.plot.json"))


def test_a_full_disk_while_staging_changes_nothing(tmp_path, monkeypatch):
    import shutil
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    files, before, real, n = _all(job), _hashes(job), shutil.copyfile, []

    def full(a, b, **k):
        n.append(1)
        if len(n) == 3:
            raise OSError(28, "No space left on device")
        return real(a, b, **k)
    monkeypatch.setattr(shutil, "copyfile", full)
    with pytest.raises(OSError):
        redraw.redraw(P, job.id, **quiet)
    assert _hashes(job) == before and {f for f in _all(job) if ".redraw_" in f or "before" in f} == set()


def test_a_figure_written_by_something_else_becomes_the_original(tmp_path):
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    redraw.redraw(P, job.id, **quiet)
    png = job.find("fsc_directional.png")
    _age(png)                                                            # (another tool wrote it, as an older figure)
    theirs = _hashes(job)
    assert redraw.redraw(P, job.id, **quiet)["drawn"] == ["fsc_directional"]
    redraw.undo(P, job.id, **quiet)
    after = _hashes(job)
    assert all(after[k] == theirs[k] for k in after if "fsc_directional" in k)


def test_a_reserved_job_is_not_renamed(tmp_path):
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    with redraw._reserved(P, job):
        with pytest.raises(ValueError):
            P.rename(job.id, "other")
    assert P.rename(job.id, "other").label == "other"


def test_no_audit_entry_no_change(tmp_path, monkeypatch):
    from celeris import audit
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    before = _hashes(job)

    def refused(*a, **k):
        raise RuntimeError("catalog refused")
    monkeypatch.setattr(audit, "append", refused)
    with pytest.raises(RuntimeError):
        redraw.redraw(P, job.id, **quiet)
    assert _hashes(job) == before and not os.path.exists(os.path.join(redraw._store(job), redraw.INDEX))


def test_links_files_of_other_jobs_and_foreign_index_entries_are_never_written(tmp_path):
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    d = os.path.dirname(job.find("progress.png"))
    for n in ("progress.png", "progress.plot.json"):                      # a copy of another job's figure
        os.link(os.path.join(d, f"j{job.id:03d}_{n}"), os.path.join(d, f"j{job.id + 1:03d}_{n}"))
    os.symlink(job.find("progress.png"), job.find("fsc_directional.png")[:-4] + ".light.png")   # (any figure with a link)
    assert [n for n, *_ in redraw.figures(job)] == ["progress"]
    assert redraw.redraw(P, job.id, **quiet)["drawn"] == ["progress"]
    ix = os.path.join(redraw._store(job), redraw.INDEX)
    index = json.load(open(ix, encoding="utf-8"))
    g = next(iter(index.values()))
    g["summary.json"] = dict(before=next(iter(g.values()))["before"], drawn=hashlib.sha256(open(os.path.join(job.path, "summary.json"), "rb").read()).hexdigest())
    json.dump(index, open(ix, "w", encoding="utf-8"))
    summ = open(os.path.join(job.path, "summary.json"), "rb").read()
    with pytest.raises(ValueError):
        redraw.undo(P, job.id, **quiet)
    assert open(os.path.join(job.path, "summary.json"), "rb").read() == summ


def test_undo_leaves_a_figure_written_again_since(tmp_path):
    """refreshdiag measured the directional FSC again after the redraw: undo does not bring back the older figure."""
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    before = _hashes(job)
    redraw.redraw(P, job.id, **quiet)
    js = job.find("fsc_directional.png")[:-4] + ".plot.json"
    open(js, "a").write(" ")
    now = open(js, "rb").read()
    r = redraw.undo(P, job.id, **quiet)
    assert r["kept"] == [os.path.relpath(job.find("fsc_directional.png"), job.path).replace(os.sep, "/")] \
        and len(r["restored"]) == 2                                       # (the record's paths use / on every system)
    assert open(js, "rb").read() == now and not os.path.exists(redraw._store(job))
    after = _hashes(job)
    assert all(after[k] == before[k] for k in after if "progress" in k)


def test_a_job_reserved_or_running_is_left(tmp_path):
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    with P.reserve(job.id, "cleared"):
        assert "being cleared" in redraw.redraw(P, job.id, **quiet)["skipped"]
    redraw.redraw(P, job.id, **quiet)
    P.set_status(job, "running")
    assert "not finished" in redraw.undo(P, job.id, **quiet)["skipped"]


def test_best_and_worst_cones_are_the_ones_the_job_named(tmp_path):
    """Rounded per-cone values tie: the figure takes the directions the job saved, not the first of the ties."""
    c = _cones(True)
    c["res_a"][0.143][:] = 4.0
    c["res_a"][0.143][7], c["res_a"][0.143][9] = 4.00001, 3.99999
    out = lambda n: str(tmp_path / n)                                     # noqa: E731
    dg.write_directional(out, c, "t", volume_size=0, **quiet)
    d, s = dg.directional_of(json.load(open(out("fsc_directional.json"), encoding="utf-8")))
    assert (d["worst_cone"], d["best_cone"]) == (7, 9)


def test_strays_other_projects_journals_and_folders_named_like_figures(tmp_path):
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    d = os.path.dirname(job.find("progress.png"))
    os.mkdir(os.path.join(d, ".redraw_0123456789abcdef"))
    open(os.path.join(d, ".redraw_0123456789abcdef", redraw.MARK), "wb").close()        # (a stage of ours: its mark)
    open(os.path.join(d, ".redraw_0123456789abcdef", os.path.basename(job.find("progress.png"))), "wb").write(b"left by a kill")
    open(os.path.join(d, ".redraw_draft.png"), "wb").write(b"the user's")                # (not ours: kept)
    open(os.path.join(d, ".redraw_0123456789abcdef_preview.png"), "wb").write(b"the user's")
    os.makedirs(redraw._store(job))
    open(os.path.join(redraw._store(job), "." + redraw.JOURNAL + ".tmp123"), "w").write("{")
    os.mkdir(job.find("fsc_directional.png")[:-4] + ".light.png")              # (a folder: that figure is left)
    assert redraw.redraw(P, job.id, **quiet)["drawn"] == ["progress"]
    assert not os.path.exists(os.path.join(d, ".redraw_0123456789abcdef")) and os.path.exists(os.path.join(d, ".redraw_draft.png"))
    assert os.path.exists(os.path.join(d, ".redraw_0123456789abcdef_preview.png"))
    assert not [f for f in os.listdir(redraw._store(job)) if ".tmp" in f]
    jp = os.path.join(redraw._store(job), redraw.JOURNAL)
    json.dump(dict(txn="abc", root="/elsewhere", moves=[]), open(jp, "w"))
    with pytest.raises(ValueError, match="another project"):
        redraw.undo(P, job.id, **quiet)


def test_a_figure_with_one_file_changed_moves_as_one(tmp_path):
    """The figure data differ, the picture is drawn byte for byte as it is: both files move, so an undo after a picture
    written again since leaves that figure (its data are not put back beside a newer picture)."""
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    png = job.find("progress.png")
    redraw.redraw(P, job.id, **quiet)
    redraw.undo(P, job.id, **quiet)
    redraw.redraw(P, job.id, **quiet)
    assert not redraw.redraw(P, job.id, **quiet)["drawn"]                # (all identical: nothing moves)
    js = png[:-4] + ".plot.json"
    s = json.load(open(js, encoding="utf-8"))
    s["version"] = 1
    json.dump(s, open(js, "w", encoding="utf-8"))
    assert redraw.redraw(P, job.id, **quiet)["drawn"] == ["progress"]
    open(png, "wb").write(b"newer")                                     # (refreshdiag, cut short before its data)
    r = redraw.undo(P, job.id, **quiet)
    assert "figures/" + os.path.basename(png) in r["kept"] and open(png, "rb").read() == b"newer"


def test_a_rollback_cut_short_is_done_again_with_every_file_registered(tmp_path, monkeypatch):
    from celeris import audit, refreshdiag
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    before, real, seen = _hashes(job), refreshdiag._registered, []
    monkeypatch.setattr(audit, "append", _killed)

    def dies(prj, j, paths, *a, **k):
        if seen:                                                       # (the rollback's: killed after its restores)
            raise KeyboardInterrupt
        seen.append(1)
        return real(prj, j, paths, *a, **k)
    monkeypatch.setattr(refreshdiag, "_registered", dies)
    with pytest.raises(KeyboardInterrupt):
        redraw.redraw(P, job.id, **quiet)
    monkeypatch.undo()
    got = []
    monkeypatch.setattr(refreshdiag, "_registered", lambda prj, j, paths, *a, **k: got.append(sorted(paths)) or real(prj, j, paths, *a, **k))
    redraw.undo(P, job.id, **quiet)
    assert _hashes(job) == before and len(got[0]) == 4


def test_without_hard_links_a_copy_cut_short_is_never_put_back(tmp_path, monkeypatch):
    import shutil
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    before = _hashes(job)

    def nolink(*a, **k):
        raise OSError(1, "no hard links here")

    def half(a, b, **k):
        open(b, "wb").write(open(a, "rb").read()[:3])
        raise KeyboardInterrupt
    monkeypatch.setattr(os, "link", nolink)
    monkeypatch.setattr(shutil, "copy2", half)
    monkeypatch.setattr(redraw, "_rollback", lambda *a, **k: None)
    with pytest.raises(KeyboardInterrupt):
        redraw.redraw(P, job.id, **quiet)
    monkeypatch.undo()
    redraw.undo(P, job.id, **quiet)
    assert _hashes(job) == before and not [f for f in _all(job) if f.endswith(".part") or ".redraw_" in f]
    monkeypatch.setattr(os, "link", nolink)
    redraw.redraw(P, job.id, **quiet)
    monkeypatch.undo()
    redraw.undo(P, job.id, **quiet)
    assert _hashes(job) == before


def test_an_undo_cut_short_leaves_no_copies(tmp_path, monkeypatch):
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    before = _hashes(job)
    redraw.redraw(P, job.id, **quiet)
    real, n = redraw._stage, []

    def full(*a, **k):
        n.append(1)
        if len(n) == 2:
            raise OSError(28, "No space left on device")
        return real(*a, **k)
    monkeypatch.setattr(redraw, "_stage", full)
    with pytest.raises(OSError):
        redraw.undo(P, job.id, **quiet)
    monkeypatch.undo()
    assert not [f for f in _all(job) if ".redraw_" in f]
    monkeypatch.setattr(redraw, "_finish", _killed)
    with pytest.raises(KeyboardInterrupt):
        redraw.undo(P, job.id, **quiet)
    monkeypatch.undo()
    assert redraw.redraw(P, job.id, dry=True, **quiet)["drawn"]          # (a dry run never finishes a change)
    redraw.redraw(P, job.id, **quiet)                                    # (the next run finishes the undo first ...)
    redraw.undo(P, job.id, **quiet)
    assert _hashes(job) == before and not os.path.exists(redraw._store(job))


def test_a_dry_run_never_makes_a_project(tmp_path):
    assert redraw.main(["--dry-run", str(tmp_path / "none"), "1"]) == 3 and not os.path.exists(tmp_path / "none")


def test_a_dry_run_reads_a_catalog_never_opened_by_this_version(tmp_path):
    import sqlite3
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    c = sqlite3.connect(P.db_path)
    c.execute("DELETE FROM audit")
    c.commit()
    c.close()
    assert redraw.main(["--dry-run", P.root, str(job.id)]) == 3
    c = sqlite3.connect(P.db_path)
    assert c.execute("SELECT COUNT(*) FROM audit").fetchone()[0] == 0


def test_an_undo_killed_while_clearing_its_copies_is_finished(tmp_path, monkeypatch):
    import shutil
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    before = _hashes(job)
    redraw.redraw(P, job.id, **quiet)
    real = os.rmdir
    monkeypatch.setattr(os, "rmdir", lambda q, *a, **k: _killed() if q == redraw._store(job) else real(q, *a, **k))
    with pytest.raises(KeyboardInterrupt):                               # (killed after its journal, before the folder)
        redraw.undo(P, job.id, **quiet)
    monkeypatch.undo()
    assert _hashes(job) == before
    redraw.redraw(P, job.id, **quiet)
    rt = shutil.rmtree
    monkeypatch.setattr(shutil, "rmtree", lambda q, *a, **k: _killed() if q.startswith(redraw._store(job)) and
                        os.path.exists(os.path.join(redraw._store(job), redraw.JOURNAL)) else rt(q, *a, **k))
    with pytest.raises(KeyboardInterrupt):                               # (killed while emptying it: the journal stays)
        redraw.undo(P, job.id, **quiet)
    monkeypatch.undo()
    assert _hashes(job) == before and os.path.exists(os.path.join(redraw._store(job), redraw.JOURNAL))
    assert "not drawn again" in redraw.undo(P, job.id, **quiet)["skipped"] and not os.path.exists(redraw._store(job))
    redraw.redraw(P, job.id, **quiet)
    assert redraw.undo(P, job.id, **quiet)["restored"] and _hashes(job) == before and not os.path.exists(redraw._store(job))


def test_a_moved_project_finishes_its_own_change_and_undo_needs_no_figures_folder(tmp_path, monkeypatch):
    import shutil
    from celeris import audit
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    before = _hashes(job)
    monkeypatch.setattr(audit, "append", _killed)
    monkeypatch.setattr(redraw, "_rollback", lambda *a, **k: None)
    with pytest.raises(KeyboardInterrupt):
        redraw.redraw(P, job.id, **quiet)
    monkeypatch.undo()
    shutil.move(P.root, str(tmp_path / "q"))
    Q = Project(str(tmp_path / "q"))
    job = Q.job(job.id)
    assert "not drawn again" in redraw.undo(Q, job.id, **quiet)["skipped"] and _hashes(job) == before
    redraw.redraw(Q, job.id, **quiet)
    shutil.rmtree(redraw._figdir(job))
    assert redraw.undo(Q, job.id, **quiet)["restored"] == [] and not os.path.exists(redraw._store(job))


def test_a_linked_job_folder_and_a_folder_named_like_a_stage_are_left(tmp_path):
    import shutil
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    d = os.path.join(redraw._figdir(job), ".redraw_0123456789abcdef")
    os.mkdir(d)
    open(os.path.join(d, "notes.txt"), "w").write("the user's")
    e = os.path.join(redraw._figdir(job), ".redraw_fedcba9876543210")
    os.mkdir(e)
    open(os.path.join(e, "user.png"), "w").write("the user's")
    redraw.redraw(P, job.id, **quiet)
    assert os.path.exists(os.path.join(d, "notes.txt")) and os.path.exists(os.path.join(e, "user.png"))
    redraw.undo(P, job.id, **quiet)
    away = str(tmp_path / "elsewhere")
    shutil.move(job.path, away)
    try:
        os.symlink(away, job.path, target_is_directory=True)            # (a copied project sharing the job folder)
    except OSError:                                                      # (Windows without the symlink privilege)
        pytest.skip("no symbolic links here")
    before = _hashes(P.job(job.id))
    assert "link" in redraw.redraw(P, job.id, **quiet)["skipped"] and _hashes(P.job(job.id)) == before
    assert "link" in redraw.redraw(P, job.id, dry=True, **quiet)["skipped"]


def test_undo_puts_back_a_file_removed_since(tmp_path):
    """A figure's .plot.json removed after the redraw: undo puts the original PNG and .plot.json back (before, the
    group counted as written again and both originals were deleted, the redrawn PNG left)."""
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    before = _hashes(job)
    redraw.redraw(P, job.id, **quiet)
    js = job.find("progress.png")[:-4] + ".plot.json"
    os.remove(js)
    r = redraw.undo(P, job.id, **quiet)
    assert r["kept"] == [] and os.path.relpath(js, job.path).replace(os.sep, "/") in r["restored"]
    assert _hashes(job) == before and not os.path.exists(redraw._store(job))


def test_a_figures_folder_linked_out_of_the_job_is_refused(tmp_path):
    """figures/ pointing outside the job (a symbolic link here; a junction on Windows is refused the same way): no
    file outside the job is replaced."""
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    fd, away = os.path.join(job.path, "figures"), str(tmp_path / "archive")
    os.rename(fd, away)
    if os.name == "nt":                            # (a junction: no privilege needed, and os.path.islink misses it)
        import subprocess
        if subprocess.run(["cmd", "/c", "mklink", "/J", fd, away], capture_output=True).returncode:
            pytest.skip("no junction could be made here")
    else:
        try:
            os.symlink(away, fd, target_is_directory=True)
        except OSError:
            pytest.skip("no symbolic links here")
    held = {f: open(os.path.join(away, f), "rb").read() for f in os.listdir(away)}
    assert "no figure" in redraw.redraw(P, job.id, **quiet)["skipped"]
    assert {f: open(os.path.join(away, f), "rb").read() for f in os.listdir(away)} == held
    with pytest.raises(ValueError, match="link"):
        redraw._path(job, "figures/x.png")


def test_an_undo_killed_before_its_journal_leaves_no_staged_copy(tmp_path, monkeypatch):
    """A file removed since is staged under a name with no figure beside it; a kill before the journal left that copy
    for good (the cleanup took only copies named as figures beside them). The staging folder's mark says it is ours."""
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    redraw.redraw(P, job.id, **quiet)
    js = job.find("progress.png")[:-4] + ".plot.json"
    os.remove(js)
    monkeypatch.setattr(redraw, "_change", _killed)
    monkeypatch.setattr(redraw, "_unstage", lambda *a, **k: None)     # (a hard kill: no cleanup on the way out)
    monkeypatch.setattr(redraw, "_rm", lambda *a, **k: None)
    with pytest.raises(KeyboardInterrupt):
        redraw.undo(P, job.id, **quiet)
    monkeypatch.undo()
    st = [f for f in os.listdir(redraw._figdir(job)) if redraw.STAGED.fullmatch(f)]
    assert st                                    # (the copy the kill left)
    r = redraw.undo(P, job.id, **quiet)
    assert os.path.relpath(js, job.path).replace(os.sep, "/") in r["restored"]
    assert not any(redraw.STAGED.fullmatch(f) for f in os.listdir(redraw._figdir(job))), st


def test_a_folder_named_like_a_stage_with_a_mark_folder_is_left(tmp_path):
    """A user's folder named like a stage holding a FOLDER named as the mark is not ours: recovery leaves all of it."""
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    d = os.path.join(redraw._figdir(job), ".redraw_0123456789abcdef", redraw.MARK)
    os.makedirs(d)
    open(os.path.join(d, "notes.txt"), "w").write("the user's")
    redraw.redraw(P, job.id, **quiet)
    assert open(os.path.join(d, "notes.txt")).read() == "the user's"


def test_an_unmarked_folder_named_like_a_stage_is_left_whatever_it_holds(tmp_path):
    """No mark: not this module's, even holding only probe.png or copies named as the figures beside it."""
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    fd = redraw._figdir(job)
    a, b = os.path.join(fd, ".redraw_00000000000000aa"), os.path.join(fd, ".redraw_00000000000000bb")
    os.makedirs(a)
    os.makedirs(b)
    open(os.path.join(a, "probe.png"), "w").write("the user's")
    open(os.path.join(b, os.path.basename(job.find("progress.png"))), "w").write("the user's")
    redraw.redraw(P, job.id, **quiet)
    redraw.undo(P, job.id, **quiet)
    assert sorted(os.listdir(a)) == ["probe.png"] and len(os.listdir(b)) == 1


def test_a_stage_cleanup_removes_only_what_redraw_puts_there(tmp_path):
    """A user's file in a marked stage stays, with the folder; an empty stage-named folder (a kill before its mark)
    goes."""
    P = Project(str(tmp_path / "p"))
    job = old_job(P)
    fd = redraw._figdir(job)
    a, b = os.path.join(fd, ".redraw_00000000000000cc"), os.path.join(fd, ".redraw_00000000000000dd")
    os.makedirs(a)
    os.makedirs(b)
    open(os.path.join(a, redraw.MARK), "wb").close()
    open(os.path.join(a, "copy.png"), "wb").write(b"ours")
    open(os.path.join(a, "notes.txt"), "w").write("the user's")
    redraw.redraw(P, job.id, **quiet)
    assert sorted(os.listdir(a)) == [redraw.MARK, "notes.txt"] and not os.path.exists(b)
