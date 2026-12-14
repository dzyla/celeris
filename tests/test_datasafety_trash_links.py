# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Data safety: emptying the Trash must never delete a folder another project still uses.

A copy of a project whose data/NNN is a link into the original project, where the original's data/NNN is itself a
link to a second disk: the copy deletes its job and empties its Trash, and the original's files on the second disk
must stay. The same holds when the copy's link was copied verbatim (cp -a / rsync -a of the original: the copy's
data/NNN points straight at the second disk), and for the quarantine. A target is deleted through a link only when it
carries the project's ownership mark (storage.OWNER, written when the job runs through the link), so the copy removes
its link and keeps the folder, and its Purge, quarantine and clear refuse. CPU only.

    pytest -q tests/test_datasafety_trash_links.py
"""
import os

from celeris import clearing
from celeris.project import Project

Q = dict(log=lambda *a: None)


def _file(path, n):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\0" * n)


def _original(base):
    """Project A whose Extract's data folder lives on a second disk (data/NNN -> disk2/a_extract)."""
    a = Project(os.path.join(base, "A"))
    j = a.new_job("Extract", {}, [], "a")
    disk2 = os.path.join(base, "disk2", "a_extract")
    _file(os.path.join(disk2, "Particles", "m0.mrcs"), 50_000)
    if os.path.isdir(j.data_path):
        os.rmdir(j.data_path)
    os.makedirs(os.path.dirname(j.data_path), exist_ok=True)
    os.symlink(disk2, j.data_path)
    a.set_status(j, "finished", {})
    return a, j, disk2


def _copy_with_link(base, target):
    """Project B (the copy) with one failed job whose data folder is a link to target."""
    b = Project(os.path.join(base, "B"))
    j = b.new_job("Extract", {}, [], "copy")
    if os.path.isdir(j.data_path):
        os.rmdir(j.data_path)
    os.makedirs(os.path.dirname(j.data_path), exist_ok=True)
    os.symlink(target, j.data_path)
    b.set_status(j, "failed", {})
    return b, j


def test_empty_trash_keeps_a_folder_reached_through_another_projects_link(tmp_path):
    a, aj, disk2 = _original(str(tmp_path))
    b, bj = _copy_with_link(str(tmp_path), aj.data_path)       # B/data/NNN -> A/data/NNN -> disk2/a_extract
    b.delete_job(bj.id)
    clearing.empty_trash(b, 1, **Q)
    assert os.path.isfile(os.path.join(disk2, "Particles", "m0.mrcs")), \
        "B's Trash deleted project A's live particle stacks (reached through A's own data link)"


def test_empty_trash_keeps_a_folder_a_copied_link_shares_with_another_project(tmp_path):
    a, aj, disk2 = _original(str(tmp_path))
    b, bj = _copy_with_link(str(tmp_path), os.readlink(aj.data_path))   # cp -a: B/data/NNN -> disk2/a_extract
    b.delete_job(bj.id)
    out = clearing.empty_trash(b, 1, **Q)
    assert os.path.isfile(os.path.join(disk2, "Particles", "m0.mrcs")), \
        "B's Trash deleted a folder project A's data link still points at"
    assert not out["linked_freed"] and out["kept"] and "another project" in out["kept"][0]["why"], out
    assert not os.path.lexists(os.path.join(b.root, "Trash", bj.name))        # B's link itself: gone
    assert not os.path.exists(os.path.join(disk2, clearing.MARK))              # nothing of B's written into A's folder


def test_a_copied_link_to_an_unmarked_folder_is_kept_too(tmp_path):
    """The same with a target no project has marked (A's link made by hand after its job finished): ownership cannot
    be shown, so B keeps it - and B's Purge and clear of that job refuse."""
    from celeris import storage
    base = str(tmp_path)
    disk2 = os.path.join(base, "disk2", "x")
    _file(os.path.join(disk2, "Particles", "m0.mrcs"), 5_000)
    b = Project(os.path.join(base, "B"))
    j = b.new_job("Extract", {}, [], "copy")
    os.makedirs(os.path.dirname(j.data_path), exist_ok=True)
    os.symlink(disk2, j.data_path)
    with b._db() as c:
        c.execute("UPDATE jobs SET status='finished' WHERE id=?", (j.id,))    # (no set_status: nothing marked)
    j = b.job(j.id)
    assert "carries no mark" in storage.link_refusal(b, j.data_path)
    assert "carries no mark" in clearing.why_not(b, j)
    try:
        b.purge(j)
        raise AssertionError("purged through an unproven link")
    except ValueError as e:
        assert "carries no mark" in str(e)
    assert os.path.isfile(os.path.join(disk2, "Particles", "m0.mrcs"))


def test_a_folder_the_job_ran_in_is_freed_by_its_own_project(tmp_path):
    """A's own job ran with its data folder on the second disk (set_status marks it): A's Trash frees it; a copy B
    with the link copied verbatim still keeps it."""
    from celeris import storage
    a, aj, disk2 = _original(str(tmp_path))
    mk = storage.read_owner(disk2)
    assert mk["project"] == os.path.realpath(a.root) and mk["job_id"] == aj.id
    b, bj = _copy_with_link(str(tmp_path), os.readlink(aj.data_path))
    assert storage.read_owner(disk2) == mk                                     # B's status change claimed nothing
    a.set_status(a.job(aj.id), "failed", {})
    a.delete_job(aj.id)
    out = clearing.empty_trash(a, 1, **Q)
    assert out["linked_freed"] == [os.path.realpath(disk2)] and not os.path.exists(disk2)


def test_micrograph_purge_refuses_stacks_reached_through_another_projects_link(tmp_path):
    """The same chain through storage.quarantine (Best micrographs' purge): B's chunks row names data/NNN/..., which
    is A's folder on the second disk. _why_not's other_project() looks at realpath (disk2, in no project), so B moves
    A's stacks into a .celeris_purged folder beside them - and empty_quarantine then deletes them."""
    from celeris import storage
    a, aj, disk2 = _original(str(tmp_path))
    b = Project(os.path.join(str(tmp_path), "B"))
    bj = b.new_job("Extract", {}, [], "copy")
    if os.path.isdir(bj.data_path):
        os.rmdir(bj.data_path)
    os.makedirs(os.path.dirname(bj.data_path), exist_ok=True)
    os.symlink(aj.data_path, bj.data_path)                 # B/data/NNN -> A/data/NNN -> disk2/a_extract
    b.set_status(bj, "finished", {})
    with b._db() as c:
        c.execute("INSERT INTO movies (id, path, stem, subdir, fingerprint, import_job, added) VALUES (1,?,?,?,?,?,?)",
                  ("movies/m0.tiff", "m0", "", "f0", None, 0.0))
        c.execute("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                  (bj.id, 1, "particles", b.rel(os.path.join(bj.data_path, "Particles", "m0.mrcs")), 5, 64, 1.0, 0.0))
    plan = storage.plan_purge(b, [1], kinds=("stack",))
    out = storage.quarantine(b, [1], "t1", 1, kinds=("stack",), log=lambda *x: None)
    assert os.path.isfile(os.path.join(disk2, "Particles", "m0.mrcs")), \
        f"B's micrograph purge moved project A's stacks (plan: {plan['refused_why']}, moved {out['moved']})"


def _legacy(prj):
    """prj as a project made before project.json recorded its real root (storage.ROOT_KEY)."""
    import json
    from celeris import storage
    pj = os.path.join(prj.root, "project.json")
    with open(pj, encoding="utf-8") as fh:
        d = json.load(fh)
    d.pop(storage.ROOT_KEY, None)
    with open(pj, "w", encoding="utf-8") as fh:
        json.dump(d, fh)


def test_a_copy_of_an_older_project_never_claims_the_originals_folder(tmp_path):
    """A probe: an older project A (no recorded root) whose Extract's data folder is an unmarked link to a
    second disk, copied with copytree(symlinks=True) to B; B runs that job again: nothing is marked, B's purge
    refuses, B's Trash keeps the folder; A frees it after its explicit claim."""
    import shutil
    from celeris import storage
    base = str(tmp_path)
    a = Project(os.path.join(base, "A"))
    _legacy(a)
    aj = a.new_job("Extract", {}, [], "a")
    disk2 = os.path.join(base, "disk2", "a_extract")
    _file(os.path.join(disk2, "Particles", "m0.mrcs"), 50_000)
    os.makedirs(os.path.dirname(aj.data_path), exist_ok=True)
    os.symlink(disk2, aj.data_path)
    a.set_status(a.job(aj.id), "finished", {})
    assert not storage.read_owner(disk2)                   # (legacy: A marks nothing by itself either)
    shutil.copytree(a.root, os.path.join(base, "B"), symlinks=True)
    b = Project(os.path.join(base, "B"))
    bj = b.job(aj.id)
    b.set_status(bj, "running")                            # B runs the job (its folder: the copied link)
    b.set_status(b.job(bj.id), "finished", {})
    assert not storage.read_owner(disk2), "the copy claimed the original's folder"
    try:
        b.purge(b.job(bj.id))
        raise AssertionError("B purged through the copied link")
    except ValueError as e:
        assert "carries no mark" in str(e)
    b.set_status(b.job(bj.id), "failed", {})
    b.delete_job(bj.id)
    out = clearing.empty_trash(b, 1, **Q)
    assert not out["linked_freed"] and os.path.isfile(os.path.join(disk2, "Particles", "m0.mrcs"))
    # A, the owner, claims its folder explicitly; then its own Trash frees it
    plan = a.claim_storage()
    assert [(f["link"], f["action"]) for f in plan["folders"]] == [(os.path.join("data", f"{aj.id:03d}"), "mark")]
    a.claim_storage(confirm=plan["to_mark"])
    assert storage.read_owner(disk2)["project"] == os.path.realpath(a.root) and storage.at_home(a.root)
    a.set_status(a.job(aj.id), "failed", {})
    a.delete_job(aj.id)
    out = clearing.empty_trash(a, 1, **Q)
    assert out["linked_freed"] == [os.path.realpath(disk2)] and not os.path.exists(disk2)


def test_a_copy_cannot_claim_a_folder_the_original_marked(tmp_path):
    import shutil
    from celeris import storage
    a, aj, disk2 = _original(str(tmp_path))                # (A at home: its run marked disk2)
    shutil.copytree(a.root, os.path.join(str(tmp_path), "B"), symlinks=True)
    os.remove(os.path.join(str(tmp_path), "B", "data", f"{aj.id:03d}"))
    os.symlink(disk2, os.path.join(str(tmp_path), "B", "data", f"{aj.id:03d}"))   # (cp -a: the target itself)
    b = Project(os.path.join(str(tmp_path), "B"))
    assert not storage.at_home(b.root)
    plan = b.claim_storage()
    f = plan["folders"][0]
    assert f["action"] == "refused" and "is a copy of" in f["why"] and plan["to_mark"] == 0
    b.claim_storage(confirm=0)
    assert storage.read_owner(disk2)["project"] == os.path.realpath(a.root)


def test_a_moved_project_claims_its_folders_again(tmp_path):
    """A project moved to another path: its marks name the old root, so nothing is deleted through its links and its
    jobs mark nothing; the claim marks them again (re-mark), after which purge works and its jobs mark their links."""
    from celeris import storage
    a, aj, disk2 = _original(str(tmp_path))
    old = os.path.realpath(a.root)
    new_root = os.path.join(str(tmp_path), "A_moved")
    os.rename(a.root, new_root)
    m = Project(new_root)
    assert not storage.at_home(m.root) and storage.recorded_root(m.root) == old
    j = m.job(aj.id)
    assert "another project" in storage.link_refusal(m, j.data_path)
    plan = m.claim_storage()
    assert [x["action"] for x in plan["folders"]] == ["re-mark"] and plan["to_mark"] == 0 and plan["to_remark"] == 1
    assert "if it is a copy of that project" in plan["folders"][0]["warn"]
    try:                                                   # a re-mark needs its own confirmation: --yes alone is not it
        m.claim_storage(confirm=1)
        raise AssertionError("re-marked without re_mark")
    except ValueError:
        pass
    out = m.claim_storage(confirm=0)
    assert out["skipped"] == [os.path.realpath(disk2)] and storage.read_owner(disk2)["project"] == old
    out = m.claim_storage(confirm=1, re_mark=True)
    assert out["done"] == [os.path.realpath(disk2)] and storage.at_home(m.root)
    assert storage.read_owner(disk2)["project"] == os.path.realpath(m.root)
    assert not storage.link_refusal(m, j.data_path)


def test_the_mark_is_never_written_over(tmp_path):
    """storage._put_owner creates the mark exclusively: a mark that is there (another project's, written meanwhile)
    stays."""
    from celeris import storage
    a, aj, disk2 = _original(str(tmp_path))
    before = storage.read_owner(disk2)
    b = Project(os.path.join(str(tmp_path), "B"))
    bj = b.new_job("Extract", {}, [], "b")
    os.makedirs(os.path.dirname(bj.data_path), exist_ok=True)
    os.symlink(disk2, bj.data_path)
    assert not storage._put_owner(b.root, bj.data_path)
    assert storage.read_owner(disk2) == before


def test_a_copy_of_a_project_at_home_cannot_claim_the_folders_it_reaches(tmp_path):
    """A where it was made, data/ a link to disk2/A_data carrying no mark (linked after A's last
    job); B = copytree(A, symlinks=True). B's claim refuses the folder (A, which exists, reaches it), says B is a copy
    of A; after B's claim B's own jobs do not mark it either, and B's purge still refuses."""
    import shutil
    from celeris import storage
    base = str(tmp_path)
    a = Project(os.path.join(base, "A"))
    aj = a.new_job("Extract", {}, [], "a")
    a.set_status(aj, "finished", {})
    disk2 = os.path.join(base, "disk2", "A_data")
    if os.path.isdir(os.path.join(a.root, "data")):
        shutil.move(os.path.join(a.root, "data"), disk2)
    os.makedirs(disk2, exist_ok=True)
    os.symlink(disk2, os.path.join(a.root, "data"))
    _file(os.path.join(disk2, f"{aj.id:03d}", "Particles", "m0.mrcs"), 50_000)
    assert storage.at_home(a.root) and not storage.read_owner(disk2)
    shutil.copytree(a.root, os.path.join(base, "B"), symlinks=True)
    b = Project(os.path.join(base, "B"))
    plan = b.claim_storage()
    assert plan["copy_of"] == os.path.realpath(a.root) and "is a copy of" in plan["note"]
    row = [f for f in plan["folders"] if f["link"] == "data"][0]
    assert row["action"] == "refused" and "is a copy of" in row["why"] and plan["to_mark"] == 0
    b.claim_storage(confirm=0)
    assert storage.at_home(b.root) and not storage.read_owner(disk2)
    bj = b.job(aj.id)
    b.set_status(bj, "running")                            # B at home now: its jobs mark links - never A's
    b.set_status(b.job(bj.id), "finished", {})
    assert not storage.read_owner(disk2)
    try:
        b.purge(b.job(bj.id))
        raise AssertionError("B purged A's files")
    except ValueError:
        pass
    assert os.path.isfile(os.path.join(disk2, f"{aj.id:03d}", "Particles", "m0.mrcs"))
    assert b.claim_storage()["folders"][0]["action"] == "refused"      # (a later claim: refused still)


def test_a_re_mark_is_refused_where_the_old_place_cannot_be_reached(tmp_path):
    """A copy B of A (A's job marked its linked folder); A then renamed: B's plan offers a re-mark,
    warned, and only with re_mark; with A's parent folder unreachable (a disk offline) the re-mark is refused."""
    import json
    import shutil
    from celeris import storage
    a, aj, disk2 = _original(str(tmp_path))
    shutil.copytree(a.root, os.path.join(str(tmp_path), "B"), symlinks=True)
    os.rename(a.root, os.path.join(str(tmp_path), "A2"))
    b = Project(os.path.join(str(tmp_path), "B"))
    plan = b.claim_storage()
    r = plan["folders"][0]
    assert r["action"] == "re-mark" and "if it is a copy of that project" in r["warn"] and plan["to_mark"] == 0
    b.claim_storage(confirm=0)                             # (--yes alone: nothing re-marked)
    assert storage.read_owner(disk2)["project"] == os.path.realpath(os.path.join(str(tmp_path), "A"))
    c_root = os.path.join(str(tmp_path), "C")              # a copy whose original lies on a disk that is not mounted
    shutil.copytree(os.path.join(str(tmp_path), "A2"), c_root, symlinks=True)
    gone = os.path.join(str(tmp_path), "offline", "A")
    for root in (c_root,):
        pj = os.path.join(root, "project.json")
        d = json.load(open(pj, encoding="utf-8"))
        d[storage.ROOT_KEY] = gone
        json.dump(d, open(pj, "w", encoding="utf-8"))
    mk = storage.read_owner(disk2)
    storage._put_owner(c_root, os.path.join(c_root, "data", f"{aj.id:03d}"), replace=True)
    with open(os.path.join(disk2, storage.OWNER), "w", encoding="utf-8") as fh:
        json.dump(dict(mk, project=gone), fh)
    c = Project(c_root)
    r = c.claim_storage()["folders"][0]
    assert r["action"] == "refused" and "cannot be reached" in r["why"]


def _copy_of_unmarked(base, where="A"):
    """A where it was made, its data/ a link to disk2/A_data carrying no mark (linked after its last job), and
    B = copytree(A, symlinks=True)."""
    import shutil
    a = Project(os.path.join(base, where))
    aj = a.new_job("Extract", {}, [], "a")
    a.set_status(aj, "finished", {})
    disk2 = os.path.join(base, "disk2", "A_data")
    if os.path.isdir(os.path.join(a.root, "data")):
        shutil.move(os.path.join(a.root, "data"), disk2)
    os.makedirs(disk2, exist_ok=True)
    os.symlink(disk2, os.path.join(a.root, "data"))
    _file(os.path.join(disk2, f"{aj.id:03d}", "Particles", "m0.mrcs"), 50_000)
    shutil.copytree(a.root, os.path.join(base, "B"), symlinks=True)
    return a, aj, disk2, Project(os.path.join(base, "B"))


def _b_runs_a_job(b, jid):
    bj = b.job(jid)
    b.set_status(bj, "running")
    b.set_status(b.job(bj.id), "finished", {})
    return b.job(bj.id)


def test_late_renamed_unmarked(tmp_path, capsys):
    """B claims while A is there (the shared folder refused, B's root recorded); A is renamed
    later. B's jobs mark no unmarked folder (B has earlier roots) and say so; B's purge refuses; B's claim offers the
    folder only as a re-mark, with its own confirmation. The same when A was renamed before B's first claim."""
    from celeris import storage
    base = str(tmp_path)
    a, aj, disk2, b = _copy_of_unmarked(base)
    plan = b.claim_storage()
    assert plan["folders"][0]["action"] == "refused" and plan["to_mark"] == plan["to_remark"] == 0
    b.claim_storage(confirm=0)
    assert storage.at_home(b.root) and storage._earlier_roots(b.root) == [os.path.realpath(a.root)]
    os.rename(a.root, os.path.join(base, "A2"))
    capsys.readouterr()
    bj = _b_runs_a_job(b, aj.id)
    assert not storage.read_owner(disk2), "B's job marked A's folder"
    assert "not marked as this project's" in capsys.readouterr().out
    try:
        b.purge(bj)
        raise AssertionError("B purged A's files")
    except ValueError:
        pass
    plan = b.claim_storage()
    r = [f for f in plan["folders"] if f["link"] == "data"][0]
    assert r["action"] == "re-mark" and r["prior"] is None and plan["to_mark"] == 0 and plan["to_remark"] == 1
    assert "if it is a copy" in r["warn"]
    b.claim_storage(confirm=0)                             # (the plain confirmation: not marked)
    assert not storage.read_owner(disk2)
    try:
        b.claim_storage(confirm=1)
        raise AssertionError("an unmarked shared folder taken without re_mark")
    except ValueError:
        pass
    assert os.path.isfile(os.path.join(disk2, f"{aj.id:03d}", "Particles", "m0.mrcs"))
    # A renamed before B ever claims: the unmarked folder is a re-mark too, never a plain mark
    base2 = str(tmp_path / "second")
    a, aj, disk2, b = _copy_of_unmarked(base2)
    os.rename(a.root, os.path.join(base2, "A2"))
    plan = b.claim_storage()
    r = [f for f in plan["folders"] if f["link"] == "data"][0]
    assert r["action"] == "re-mark" and plan["to_mark"] == 0 and plan["to_remark"] == 1
    b.claim_storage(confirm=0)
    assert not storage.read_owner(disk2)


def test_late_offline_unmarked(tmp_path, capsys):
    """A on a disk (base/mnt) that is later not mounted - its mount point an empty folder. B's jobs
    mark nothing, B's purge refuses, B's claim refuses the folder (its earlier place cannot be reached) - also when
    B claimed while A was there."""
    from celeris import storage
    base = str(tmp_path)
    os.makedirs(os.path.join(base, "mnt"))
    a, aj, disk2, b = _copy_of_unmarked(base, where=os.path.join("mnt", "A"))
    b.claim_storage(confirm=0)                             # (A there: refused, B's root recorded)
    os.rename(os.path.join(base, "mnt", "A"), os.path.join(base, "unmounted_A"))   # mnt/ empty: the disk is gone
    bj = _b_runs_a_job(b, aj.id)
    assert not storage.read_owner(disk2)
    try:
        b.purge(bj)
        raise AssertionError("B purged A's files")
    except ValueError:
        pass
    plan = b.claim_storage()
    r = [f for f in plan["folders"] if f["link"] == "data"][0]
    assert r["action"] == "refused" and "cannot be reached" in r["why"] and plan["to_remark"] == 0
    try:
        b.claim_storage(confirm=1, re_mark=True)
        raise AssertionError("claimed a folder whose original is offline")
    except ValueError:
        pass
    assert not storage.read_owner(disk2)


def _moved(base, old_parent, how):
    """A (in old_parent, alone there) whose Extract's data folder is a marked link to disk2, moved to base/new/A;
    how "empty": old_parent left as an empty folder, "removed": old_parent gone (its disk taken out)."""
    a = Project(os.path.join(old_parent, "A"))
    j = a.new_job("Extract", {}, [], "a")
    disk2 = os.path.join(base, "disk2", "a_extract")
    _file(os.path.join(disk2, "Particles", "m0.mrcs"), 50_000)
    os.makedirs(os.path.dirname(j.data_path), exist_ok=True)
    os.symlink(disk2, j.data_path)
    a.set_status(j, "finished", {})
    from celeris import storage
    assert storage.read_owner(disk2)["project"] == os.path.realpath(a.root)
    old = os.path.realpath(a.root)
    os.makedirs(os.path.join(base, "new"))
    os.rename(a.root, os.path.join(base, "new", "A"))
    if how == "removed":
        os.rmdir(old_parent)
    return Project(os.path.join(base, "new", "A")), j, disk2, old


def _stuck_then_forgotten(tmp_path, how):
    from celeris import storage
    base = str(tmp_path)
    m, j, disk2, old = _moved(base, os.path.join(base, "olddisk"), how)
    plan = m.claim_storage()
    r = plan["folders"][0]
    assert r["action"] == "refused" and "cannot be reached" in r["why"] and "--forget-earlier" in r["why"]
    try:
        m.claim_storage(forget=[os.path.join(base, "elsewhere")])      # (not one of its places: nothing forgotten)
        raise AssertionError("forgot a place the project was never at")
    except ValueError:
        pass
    plan = m.claim_storage(forget=[old])                   # (the user types the old place)
    assert plan["folders"][0]["action"] == "re-mark" and plan["to_remark"] == 1 and old not in plan["earlier_roots"]
    out = m.claim_storage(confirm=1, re_mark=True)
    assert out["done"] == [os.path.realpath(disk2)]
    assert not storage.link_refusal(m, m.job(j.id).data_path)
    # a link made after the move: an ordinary mark of the explicit claim - never marked by its job (a forget
    # enables only the claim)
    k = m.new_job("Extract", {}, [], "b")
    disk3 = os.path.join(base, "disk3", "b")
    os.makedirs(disk3)
    os.makedirs(os.path.dirname(k.data_path), exist_ok=True)
    os.symlink(disk3, k.data_path)
    m.set_status(k, "finished", {})
    assert not storage.read_owner(disk3)
    plan = m.claim_storage()
    assert [f["action"] for f in plan["folders"] if f["target"] == os.path.realpath(disk3)] == ["mark"]
    m.claim_storage(confirm=plan["to_mark"])
    assert storage.read_owner(disk3)["project"] == os.path.realpath(m.root)


def test_moved_old_empty(tmp_path):
    _stuck_then_forgotten(tmp_path, "empty")


def test_moved_old_removed(tmp_path):
    _stuck_then_forgotten(tmp_path, "removed")


def test_a_forget_never_frees_a_present_originals_folder(tmp_path):
    """A copy whose original is there: forgetting another path is refused, forgetting the original's is refused,
    and the shared folder stays refused."""
    from celeris import storage
    base = str(tmp_path)
    a, aj, disk2, b = _copy_of_unmarked(base)
    for p in (os.path.join(base, "elsewhere"), os.path.realpath(a.root)):
        try:
            b.claim_storage(forget=[p])
            raise AssertionError(f"forgot {p}")
        except ValueError:
            pass
    plan = b.claim_storage()
    assert [f["action"] for f in plan["folders"] if f["link"] == "data"] == ["refused"]
    assert plan["to_mark"] == plan["to_remark"] == 0 and not storage.read_owner(disk2)


def test_an_earlier_place_that_is_an_empty_folder_cannot_be_reached(tmp_path):
    """The original's own folder was the mount point: once its disk is out, the place is an empty folder (its parent
    not empty) - unreachable, so the unmarked shared folder is refused."""
    import shutil
    from celeris import storage
    base = str(tmp_path)
    a, aj, disk2, b = _copy_of_unmarked(base)
    b.claim_storage(confirm=0)                             # (A there: refused, B's root recorded)
    shutil.move(a.root, os.path.join(base, "unmounted"))
    os.makedirs(a.root)                                    # (the empty mount point left behind)
    assert not storage._reachable(os.path.realpath(a.root))
    r = [f for f in b.claim_storage()["folders"] if f["link"] == "data"][0]
    assert r["action"] == "refused" and "cannot be reached" in r["why"]


def _forget_a_gone_original(base, offline):
    """B = copy of A (A's data/ folder unmarked); B claims while A is there (refused); then A's disk is taken out
    (offline: A's place an empty mount point) or A is renamed. Returns (a_root, aj, disk2, b, moved_to)."""
    import shutil
    from celeris import storage
    os.makedirs(os.path.join(base, "mnt"))
    a, aj, disk2, b = _copy_of_unmarked(base, where=os.path.join("mnt", "A"))
    b.claim_storage(confirm=0)
    a_root = os.path.realpath(a.root)
    moved_to = os.path.join(base, "away", "A")
    os.makedirs(os.path.dirname(moved_to))
    shutil.move(a_root, moved_to)
    if not offline:                                        # (renamed beside where it was: the place is reachable)
        os.makedirs(os.path.join(base, "mnt", "other"))
    assert storage._reachable(a_root) == (not offline)
    return a_root, aj, disk2, b, moved_to


def _b_cannot_delete(b, aj, disk2):
    from celeris import storage
    bj = _b_runs_a_job(b, aj.id)
    assert not storage.read_owner(disk2), "B's job marked A's folder"
    try:
        b.purge(bj)
        raise AssertionError("B purged A's files")
    except ValueError:
        pass
    assert os.path.isfile(os.path.join(disk2, f"{aj.id:03d}", "Particles", "m0.mrcs"))


def test_copy_offline_unmarked(tmp_path):
    """B forgets its original's offline place: the forget enables only the explicit claim - B's jobs mark nothing,
    B's purge refuses."""
    from celeris import storage
    a_root, aj, disk2, b, _ = _forget_a_gone_original(str(tmp_path), offline=True)
    assert storage.cli([b.root, "--forget-earlier", a_root]) == 0          # (without --yes: nothing written)
    assert a_root in storage._earlier_roots(b.root)
    b.claim_storage(forget=[a_root])
    assert a_root not in storage._earlier_roots(b.root) and storage._forgotten_roots(b.root) == [a_root]
    _b_cannot_delete(b, aj, disk2)


def test_copy_renamed_unmarked(tmp_path):
    """A renamed (its place reachable): the forget is refused - the folder stays a re-mark of the claim, and B's
    jobs mark nothing."""
    from celeris import storage
    a_root, aj, disk2, b, _ = _forget_a_gone_original(str(tmp_path), offline=False)
    try:
        b.claim_storage(forget=[a_root])
        raise AssertionError("forgot a place that can be reached")
    except ValueError as e:
        assert "can be reached" in str(e)
    r = [f for f in b.claim_storage()["folders"] if f["link"] == "data"][0]
    assert r["action"] == "re-mark"
    _b_cannot_delete(b, aj, disk2)


def test_forgot_then_A_back(tmp_path):
    """A wrong forget: A's disk comes back - its place is an earlier root again, the shared folder refused again,
    B's jobs mark nothing."""
    import shutil
    from celeris import storage
    a_root, aj, disk2, b, moved_to = _forget_a_gone_original(str(tmp_path), offline=True)
    b.claim_storage(forget=[a_root])
    shutil.move(moved_to, a_root)                          # (the disk mounted again)
    assert a_root in storage._earlier_roots(b.root)
    plan = b.claim_storage()
    r = [f for f in plan["folders"] if f["link"] == "data"][0]
    assert r["action"] == "refused" and "is a copy of" in r["why"] and plan["to_mark"] == plan["to_remark"] == 0
    _b_cannot_delete(b, aj, disk2)


def test_a_linked_job_folder_takes_no_data_folder_into_its_target(tmp_path):
    """A job whose jobs/NNN folder is a link to another disk. delete_job moved the
    link to Trash/<name> and then moved data/NNN to Trash/<name>/data - through the link, into the other disk's
    folder: the data left the project (a copy across disks), the Trash showed the entry as 0 bytes, and a Trash that
    keeps a target it may not delete kept that data there for ever. The data folder stays in the project's Trash."""
    base = str(tmp_path)
    a = Project(os.path.join(base, "A"))
    j = a.new_job("Extract", {}, [], "a")
    disk2 = os.path.join(base, "disk2", "a_job")
    _file(os.path.join(disk2, "job_file.txt"), 10)
    import shutil
    for f in os.listdir(j.path):                      # job.json / summary.json follow the folder to the other disk
        shutil.move(os.path.join(j.path, f), os.path.join(disk2, f))
    os.rmdir(j.path)
    os.symlink(disk2, j.path)
    _file(os.path.join(j.data_path, "Particles", "m0.mrcs"), 5_000)
    a.set_status(a.job(j.id), "failed", {})
    dst = a.delete_job(j.id)
    assert not os.path.lexists(os.path.join(disk2, "data")), "data/NNN was moved into the linked folder's target"
    assert not os.path.islink(dst), "the Trash entry is the link itself: anything put inside it goes to the target"
    trashed = [os.path.join(dp, f) for dp, _, fs in os.walk(dst) for f in fs]
    assert any(p.endswith(os.path.join("Particles", "m0.mrcs")) for p in trashed), trashed
    assert os.path.isfile(os.path.join(disk2, "job_file.txt"))          # the target itself untouched until emptied
    out = clearing.empty_trash(a, 1, **Q)
    assert not os.path.exists(os.path.join(a.root, "Trash", j.name)) and not out["failed"], out


def test_a_dangling_link_in_the_trash_is_not_taken_for_a_free_name(tmp_path):
    """Trash/<name> a dangling link (a deleted job's link whose disk is gone): os.path.exists says it is free and
    the next delete of a job of that name moved its folder onto the link. lexists keeps both."""
    a = Project(os.path.join(str(tmp_path), "A"))
    j = a.new_job("Extract", {}, [], "a")
    os.makedirs(os.path.join(a.root, "Trash"), exist_ok=True)
    os.symlink(os.path.join(str(tmp_path), "gone_disk", "x"), os.path.join(a.root, "Trash", j.name))
    a.set_status(a.job(j.id), "failed", {})
    dst = a.delete_job(j.id)
    assert dst != os.path.join(a.root, "Trash", j.name) and os.path.isdir(dst) and not os.path.islink(dst)
    assert os.path.islink(os.path.join(a.root, "Trash", j.name))
