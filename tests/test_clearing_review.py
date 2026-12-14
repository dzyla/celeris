# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Clearing (clearing.py): Restore after a stopped run again of a job that is not a
MotionCtf / Extract puts the cleared run back exactly (folder, data, catalog rows, summary, status); emptying only
the part of a clear on another disk marks the clear deleted; the tag of a new clear avoids folders left on another
disk; those folders stay listed in the Trash after the job ran again; jobs that read particle stacks through
`refine` / `stacks`, a SubParticles cutting from micrographs and the Tomo* readers of tilt images are refused on
cleared inputs; a job whose files an Import a map job links to is not cleared; a MotionCtf's estimated gain stays;
Trash/ linked into another project receives nothing; a MotionCtf run again is checked against its defocus. CPU only.

    pytest -q tests/test_clearing_review.py
"""
import errno
import json
import os

import numpy as np
import pytest

from celeris import clearing
from celeris.project import Project

from test_clearing import _file, build

Q = dict(log=lambda *a: None)


def _bytes(p):
    with open(p, "rb") as fh:
        return fh.read()


def test_restore_after_a_stopped_run_again_puts_the_run_back(tmp_path):
    from celeris import scheduler
    prj, J = build(str(tmp_path))
    rf = J["rf"]
    with prj._db() as c:                                     # a catalog row of its own (a Polish / Subtract has them)
        c.execute("INSERT INTO chunks (job_id, movie_id, table_path, stack_path, n, box, apix, created) "
                  "VALUES (?,?,?,?,?,?,?,?)", (rf.id, 1, "t", "s", 5, 64, 1.0, 1.0))
    before = {p: _bytes(os.path.join(rf.path, p)) for p in ("maps/map.mrc", "figures/fsc.png", "data/fsc.json")}
    uids = np.asarray(prj.table(rf, "particles").read()["uid"])
    clearing.clear(prj, [rf.id], confirm=3, **Q)
    clearing.run_again(prj, rf.id, confirm=True, **Q)
    k = prj.job(rf.id)
    _file(os.path.join(k.path, "maps", "partial.mrc"), 7)    # the run again wrote a little, then was stopped
    scheduler.cancel(prj, rf.id)
    st = clearing.job_state(prj, rf.id)
    assert st["state"] == "cleared" and st["restorable"], st
    out = clearing.restore(prj, rf.id, **Q)
    assert out["restored"] == 3 and not out["failed"]
    k = prj.job(rf.id)
    assert k.status == "finished" and clearing.state(k) is None
    assert "cleared" not in k.params and "rerun_after_clear" not in k.params
    assert {p: _bytes(os.path.join(k.path, p)) for p in before} == before
    assert not os.path.exists(os.path.join(k.path, "maps", "partial.mrc"))
    assert prj.summary_of(k)["resolution_a"] == 4.2 and "error" not in prj.summary_of(k)
    assert np.array_equal(np.asarray(prj.table(k, "particles").read()["uid"]), uids)
    with prj._db() as c:
        assert c.execute("SELECT n FROM chunks WHERE job_id=?", (rf.id,)).fetchall() == [(5,)]
    # the stopped run is kept in the Trash as an earlier run; the cleared run's folder is gone from it
    names = {e["name"]: e["what"] for e in clearing.trash_entries(prj)}
    assert sum(w == "an earlier run" for w in names.values()) == 1, names


def test_restore_refused_when_the_cleared_run_left_the_trash(tmp_path):
    import shutil
    from celeris import scheduler
    prj, J = build(str(tmp_path))
    clearing.clear(prj, [J["rf"].id], confirm=3, **Q)
    clearing.run_again(prj, J["rf"].id, confirm=True, **Q)
    scheduler.cancel(prj, J["rf"].id)
    shutil.rmtree(prj.abs(prj.job(J["rf"].id).params["rerun_after_clear"]["old_run"]))
    st = clearing.job_state(prj, J["rf"].id)
    assert not st["restorable"] and "no longer in the Trash" in st["restore_refusal"]
    with pytest.raises(ValueError, match="no longer in the Trash"):
        clearing.restore(prj, J["rf"].id)
    assert prj.job(J["rf"].id).status == "cancelled"              # nothing moved


def _other_disk(monkeypatch, prj, j):
    """Files of job j's data folder cannot be renamed into Trash/ (EXDEV): they go beside the data folder."""
    real = clearing._move
    trash = os.path.join(prj.root, "Trash") + os.sep

    def mv(src, dst):
        if os.path.abspath(src).startswith(os.path.abspath(j.data_path) + os.sep) and os.path.abspath(dst).startswith(os.path.abspath(trash) + os.sep):
            raise OSError(errno.EXDEV, "cross-device link")
        real(src, dst)
    monkeypatch.setattr(clearing, "_move", mv)


def test_emptying_the_other_disk_part_marks_the_clear_deleted(tmp_path, monkeypatch):
    prj, J = build(str(tmp_path))
    ex = J["ex"]
    _other_disk(monkeypatch, prj, ex)
    clearing.clear(prj, [ex.id], confirm=2, **Q)
    side = [e for e in clearing.trash_entries(prj) if e["what"] == "cleared files (another disk)"]
    assert len(side) == 1 and side[0]["bytes"] == 400_000
    clearing.empty_trash(prj, 1, names=[side[0]["name"]], **Q)
    ex = prj.job(ex.id)
    assert ex.params["cleared"]["deleted"]
    assert not clearing.job_state(prj, ex.id)["restorable"]
    with pytest.raises(ValueError, match="deleted"):
        clearing.restore(prj, ex.id)


def test_tag_avoids_folders_left_on_another_disk(tmp_path):
    prj, J = build(str(tmp_path))
    ex = J["ex"]
    os.makedirs(os.path.join(ex.data_path, clearing.SIBLING, f"{ex.name}_cleared1"))
    assert clearing._tag(prj, ex) == f"{ex.name}_cleared2"


def test_other_disk_files_stay_listed_after_a_run_again(tmp_path, monkeypatch):
    prj, J = build(str(tmp_path))
    ex = J["ex"]
    _other_disk(monkeypatch, prj, ex)
    clearing.clear(prj, [ex.id], confirm=2, **Q)
    clearing.run_again(prj, ex.id, **Q)
    ex = prj.job(ex.id)
    prj.update_params(ex, purged=False)
    prj.set_status(ex, "finished", {})
    assert clearing.after_run(prj, ex)["done"]
    assert "cleared" not in prj.job(ex.id).params
    side = [e for e in clearing.trash_entries(prj) if e["what"] == "cleared files (another disk)"]
    assert len(side) == 1                                    # not an orphan nobody can empty
    clearing.empty_trash(prj, 1, names=[side[0]["name"]], **Q)
    assert not os.path.exists(os.path.join(ex.data_path, clearing.SIBLING, f"{ex.name}_cleared1"))


def test_readers_of_cleared_stacks_micrographs_and_tilts_are_refused(tmp_path):
    prj, J = build(str(tmp_path))
    clearing.clear(prj, [J["ex"].id, J["mc"].id], confirm=5, **Q)
    rf = J["rf"]
    for t in ("CtfRefine", "Polish", "Sieve", "RefineChain"):
        n = clearing.needs(prj, t, {"refine": rf.id}, [rf.id])
        assert [x["name"] for x in n] == [J["ex"].name] and n[0]["what"] == ["particles"], t
    assert clearing.needs(prj, "Sharpen", {"refine": rf.id}, [rf.id]) == []       # maps only
    assert [x["name"] for x in clearing.needs(prj, "TomoRefine3D", {"stacks": J["ex"].id}, [J["ex"].id])] == \
        [J["ex"].name]
    n = {x["name"]: x["what"] for x in clearing.needs(prj, "SubParticles", {"particles": rf.id}, [rf.id])}
    assert n == {J["ex"].name: ["particles"], J["mc"].name: ["micrographs"]}       # auto: from the micrographs
    n = {x["name"]: x["what"] for x in clearing.needs(prj, "SubParticles", {"particles": rf.id, "source": "particles"},
                                                      [rf.id])}
    assert n == {J["ex"].name: ["particles"]}
    assert [x["name"] for x in clearing.needs(prj, "TomoAlign", {}, [J["pk"].id])] == [J["mc"].name]
    n = clearing.needs(prj, "ParticleSets", {"particles": [J["ex"].id], "stacks": "write"}, [J["ex"].id])
    assert [x["name"] for x in n] == [J["ex"].name]
    assert clearing.needs(prj, "ParticleSets", {"particles": [J["ex"].id]}, [J["ex"].id]) == []


def test_a_job_linked_by_an_importmap_is_not_cleared(tmp_path):
    prj, J = build(str(tmp_path))
    rf = J["rf"]
    im = prj.new_job("ImportMap", dict(path=os.path.join(rf.path, "maps", "map.mrc"), link=True), [], "ln")
    os.makedirs(os.path.join(im.path, "maps"), exist_ok=True)
    os.symlink(os.path.join(rf.path, "maps", "map.mrc"), os.path.join(im.path, "maps", "map.mrc"))
    prj.set_status(im, "finished", {})
    p = clearing.plan(prj, [rf.id])
    assert not p["jobs"] and im.name in p["refused"][0]["why"]
    from celeris import storage
    jobs = {x["name"]: x for x in storage.measure(prj, wait=True)["result"]["jobs"]}
    assert not jobs[rf.name]["clear_ok"] and im.name in jobs[rf.name]["clear_why"]


def test_estimated_gain_stays(tmp_path):
    prj, J = build(str(tmp_path))
    mc = J["mc"]
    g = os.path.join(mc.path, "maps", "j002_gain_estimate_v2_a.mrc")
    _file(g, 1_000)
    heavy, _ = clearing.files_of(prj, mc)
    assert g not in [x[0] for x in heavy] and len(heavy) == 3


def test_trash_linked_into_another_project_receives_nothing(tmp_path):
    prj, J = build(str(tmp_path))
    other = Project(str(tmp_path / "other"))
    os.makedirs(os.path.join(other.root, "Trash"))
    os.symlink(os.path.join(other.root, "Trash"), os.path.join(prj.root, "Trash"))
    with pytest.raises(ValueError, match="another project"):
        clearing.clear(prj, [J["rf"].id], confirm=3, **Q)
    assert os.path.getsize(os.path.join(J["rf"].path, "maps", "map.mrc")) == 80_000
    assert not os.listdir(os.path.join(other.root, "Trash"))


def test_motionctf_run_again_is_checked_against_its_defocus(tmp_path):
    prj, J = build(str(tmp_path))
    mc = J["mc"]
    clearing.clear(prj, [mc.id], confirm=3, **Q)
    snap = prj.job(mc.id).params["cleared"]["snapshot"]
    assert snap["micrographs"] == 3 and os.path.isfile(prj.abs(snap["file"]))
    clearing.run_again(prj, mc.id, **Q)
    with prj._db() as c:                                    # made again: one micrograph's defocus 3 A off
        c.execute("UPDATE micrographs SET defocus_u = defocus_u + 3 WHERE job_id=? AND movie_id=2", (mc.id,))
    k = prj.job(mc.id)
    prj.update_params(k, purged=False)
    prj.set_status(k, "finished", {})
    r = clearing.after_run(prj, k)
    assert r["check"]["same_micrographs"] and r["check"]["max_defocus_change_a"] == 3.0
    assert r["check"]["median_defocus_change_a"] == 0.0
    # the snapshot gone: said, not a crash
    assert clearing._check(prj, k, dict(file="data/nope.json")) == dict(error="the snapshot is gone")


def _link_data(j, target, n=5_000):
    """j's data folder as a link to target (a folder on a "second disk") holding n bytes."""
    import shutil
    os.makedirs(target, exist_ok=True)
    if os.path.isdir(j.data_path) and not os.path.islink(j.data_path):
        for x in os.listdir(j.data_path):
            shutil.move(os.path.join(j.data_path, x), os.path.join(target, x))
        os.rmdir(j.data_path)
    _file(os.path.join(target, "Stacks", "s.mrcs"), n)
    os.symlink(target, j.data_path)


def test_trash_frees_a_linked_data_folder_of_its_own_job(tmp_path):
    prj, J = build(str(tmp_path / "a"))
    disk2 = str(tmp_path / "disk2" / "sharpen_data")
    _link_data(J["sh"], disk2)
    from celeris import storage                              # the job ran with its data folder there (set_status
    storage.claim_links(prj.root, prj.job(J["sh"].id))       # running / finished marks it): provably ours
    prj.delete_job(J["sh"].id)
    ent = next(e for e in clearing.trash_entries(prj) if e["name"] == J["sh"].name)
    assert ent["linked"] and ent["linked"][0]["target"] == os.path.realpath(disk2) and not ent["kept"]
    assert ent["bytes"] >= 5_000 + 80_000
    out = clearing.empty_trash(prj, 1, names=[J["sh"].name], **Q)
    assert out["linked_freed"] == [os.path.realpath(disk2)] and not out["kept"]
    assert not os.path.exists(disk2) and os.path.isdir(str(tmp_path / "disk2"))      # the folder, not the disk


def test_trash_keeps_a_linked_folder_that_is_not_ours(tmp_path):
    import shutil
    prj, J = build(str(tmp_path / "a"))
    # 1. a target inside another project
    other = Project(str(tmp_path / "other"))
    foreign = os.path.join(other.root, "data", "007")
    _link_data(J["sh"], foreign)
    prj.delete_job(J["sh"].id)
    # 2. a target another link of this project still reaches (a running job's data folder links there too)
    shared = str(tmp_path / "disk2" / "shared")
    _link_data(J["c2"], shared)
    os.symlink(shared, os.path.join(prj.root, "data", "999"))
    prj.delete_job(J["c2"].id)
    # 3. a link moved into the Trash before links were recorded
    old = str(tmp_path / "disk2" / "old")
    os.makedirs(old)
    _file(os.path.join(old, "x.mrc"), 3_000)
    os.makedirs(os.path.join(prj.root, "Trash", "009_old"))
    os.symlink(old, os.path.join(prj.root, "Trash", "009_old", "data"))
    ents = {e["name"]: e for e in clearing.trash_entries(prj)}
    for name, why in ((J["sh"].name, "inside another project"), (J["c2"].name, "links to it too"),
                      ("009_old", "not recorded")):
        e = ents[name]
        assert not e["linked"] and len(e["kept"]) == 1 and why in e["kept"][0]["why"], (name, e)
        assert "not ours to delete" in e["what"] and e["kept"][0]["bytes"] >= 3_000
    out = clearing.empty_trash(prj, len(ents), **Q)
    assert not out["linked_freed"] and len(out["kept"]) == 3
    for d in (foreign, shared, old):
        assert os.path.isdir(d) and os.listdir(d)
    assert not os.path.exists(os.path.join(prj.root, "Trash", J["sh"].name))          # the link itself: gone
    shutil.rmtree(str(tmp_path / "disk2"))
