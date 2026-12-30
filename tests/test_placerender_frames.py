# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Where a Place molecules movie's frames go (placerender._encode, no browser): a folder that is not an earlier
movie's frames is never removed."""

import os

import pytest

from celeris import placerender as pr


def _frames(tmp_path, n=3):
    d = tmp_path / "celeris-movie-tmp"
    d.mkdir()
    for i in range(n):
        (d / f"f{i:05d}.png").write_bytes(b"png")
    return str(d)


def _tree(root):
    return sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs)


def test_nothing_of_the_users_is_removed_for_the_frames(tmp_path):
    """movie(out=<an existing folder>) removed the folder with everything in it. No folder is ever removed: frames
    are added to an existing folder, a file under the name and an entry named like a frame are refused, and a folder
    that only looks like frames (a subfolder named f00000.png, another program's image sequence) keeps everything."""
    keep = tmp_path / "Movies"
    (keep / "sub").mkdir(parents=True)
    (keep / "thesis.mp4").write_bytes(b"x" * 10)
    (keep / "sub" / "raw.dat").write_bytes(b"y")
    assert pr._encode(_frames(tmp_path), str(keep), 30, False, lambda *a: None) == str(keep)
    assert (keep / "thesis.mp4").read_bytes() == b"x" * 10 and (keep / "sub" / "raw.dat").read_bytes() == b"y"
    assert all((keep / f"f{i:05d}.png").exists() for i in range(3))
    f = tmp_path / "notes.txt"                       # a file under the name
    f.write_text("mine")
    with pytest.raises(ValueError, match="another name"):
        pr._frames_dst(str(f), 3)
    assert f.read_text() == "mine"
    seq = tmp_path / "sequence"                      # another program's image sequence, and a folder named like a frame
    (seq / "f00001.png").mkdir(parents=True)
    (seq / "f00001.png" / "inner.txt").write_text("deep")
    (seq / "f00000.png").write_bytes(b"theirs")
    before = _tree(seq)
    with pytest.raises(ValueError, match="another name"):
        pr._frames_dst(str(seq), 3)                  # (before any frame is drawn)
    src = _frames(tmp_path)
    with pytest.raises(ValueError, match="no movie of ours"):
        pr._encode(src, str(seq), 30, False, lambda *a: None)
    assert _tree(seq) == before and (seq / "f00000.png").read_bytes() == b"theirs"
    assert len(os.listdir(src)) == 3                 # (the new frames are kept where they were drawn)
    link = tmp_path / "link"
    os.symlink(str(keep), str(link))
    with pytest.raises(ValueError, match="not a folder"):
        pr._frames_dst(str(link), 3)


def test_an_earlier_movies_frames_are_replaced_by_their_record(tmp_path, monkeypatch):
    """Only the frame files a movie of ours recorded in the folder are replaced by the next movie; a record naming
    anything else (a path, a folder) removes nothing."""
    import json
    out = tmp_path / "turn"
    assert pr._encode(_frames(tmp_path, 5), str(out), 30, False, lambda *a: None) == str(out)
    assert sorted(x for x in os.listdir(out) if x.endswith(".png")) == [f"f{i:05d}.png" for i in range(5)]
    (out / "caption.txt").write_text("mine")
    assert pr._encode(_frames(tmp_path, 2), str(out), 30, False, lambda *a: None) == str(out)
    assert sorted(os.listdir(out)) == [pr.FRAMES_RECORD, "caption.txt", "f00000.png", "f00001.png"]
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    (out / "dir").mkdir()
    (out / "dir" / "a").write_text("a")
    with open(out / pr.FRAMES_RECORD, "w", encoding="utf-8") as fh:
        json.dump(["../victim.txt", "dir", "caption.txt", str(victim), "f00000.png", "f00001.png"], fh)
    pr._encode(_frames(tmp_path, 1), str(out), 30, False, lambda *a: None)
    assert victim.read_text() == "keep" and (out / "dir" / "a").exists() and (out / "caption.txt").exists()
    assert not (out / "f00001.png").exists() and (out / "f00000.png").exists()
    # no ffmpeg: a movie file's frames go to <name>_frames beside what is there; keep_frames after ffmpeg too
    monkeypatch.setattr(pr.shutil, "which", lambda name: None)
    other = tmp_path / "fly_frames"
    other.mkdir()
    (other / "data.star").write_text("x")
    assert pr._encode(_frames(tmp_path), str(tmp_path / "fly.mp4"), 30, False, lambda *a: None) == str(other)
    assert (other / "data.star").read_text() == "x" and (other / "f00002.png").exists()
    monkeypatch.setattr(pr.shutil, "which", lambda name: "/bin/true")
    monkeypatch.setattr(pr.subprocess, "run", lambda *a, **k: __import__("types").SimpleNamespace(returncode=0, stderr=""))
    assert pr._encode(_frames(tmp_path, 4), str(tmp_path / "fly.mp4"), 30, True, lambda *a: None) == str(tmp_path / "fly.mp4")
    assert (other / "data.star").read_text() == "x" and (other / "f00003.png").exists()
    assert not (tmp_path / "celeris-movie-tmp").exists()


def test_a_recorded_frame_name_now_a_folder_or_a_link_removes_nothing(tmp_path):
    """A frame name the record lists that is now a folder (or a link, or the record itself a link) is refused before
    anything is removed: it was let through as recorded, the earlier frames were removed and the move then failed on
    the folder (a link was written through)."""
    out = tmp_path / "turn"
    pr._encode(_frames(tmp_path, 5), str(out), 30, False, lambda *a: None)
    (out / "f00001.png").unlink()
    (out / "f00001.png").mkdir()
    (out / "f00001.png" / "notes.txt").write_text("mine")
    before = _tree(out)
    with pytest.raises(ValueError, match="no movie of ours"):
        pr._frames_dst(str(out), 3)
    src = _frames(tmp_path, 3)
    with pytest.raises(ValueError, match="no movie of ours"):
        pr._encode(src, str(out), 30, False, lambda *a: None)
    assert _tree(out) == before and len(os.listdir(src)) == 3       # (nothing removed; the new frames kept)
    target = tmp_path / "elsewhere.png"
    target.write_bytes(b"theirs")
    out2 = tmp_path / "turn2"
    for x in ("b", "c"):
        (tmp_path / x).mkdir()
    pr._encode(_frames(tmp_path / "b", 2), str(out2), 30, False, lambda *a: None)
    (out2 / "f00000.png").unlink()
    os.symlink(str(target), str(out2 / "f00000.png"))
    with pytest.raises(ValueError, match="no movie of ours"):
        pr._encode(_frames(tmp_path / "c", 2), str(out2), 30, False, lambda *a: None)
    assert target.read_bytes() == b"theirs" and (out2 / "f00001.png").exists()
    rec = out2 / pr.FRAMES_RECORD                                       # the record a link: refused
    os.unlink(str(out2 / "f00000.png"))
    os.replace(str(rec), str(tmp_path / "rec.json"))
    os.symlink(str(tmp_path / "rec.json"), str(rec))
    with pytest.raises(ValueError, match="not a file of ours"):
        pr._frames_dst(str(out2), 2)
    import re
    assert re.fullmatch(pr.FRAME_NAME, "f100000.png")                   # (a 100,001st frame is kept, not discarded)


def test_a_segmentation_surface_is_read_only_from_the_jobs_folder(tmp_path):
    """/segmesh's key and unit are plain names: a key holding folders read (and, smoothed, wrote beside) a file
    outside the job's data/NNN/segments."""
    import numpy as np
    from types import SimpleNamespace
    from celeris import placeseg as ps
    from celeris.placemol import mesh_bytes
    job = SimpleNamespace(data_path=str(tmp_path / "data" / "007"))
    prj = SimpleNamespace(job=lambda j: job)
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    b = mesh_bytes(dict(V=V, T=np.array([[0, 1, 2]], np.uint32), N=np.tile([0, 0, 1.0], (3, 1)), grid=4, level=0.3,
                        lab=np.ones(3, np.uint8)))
    os.makedirs(os.path.join(job.data_path, "segments"))
    with open(ps.seg_path(job, "s1", "TS_01", 0), "wb") as fh:
        fh.write(b)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "x_TS_01_lod0.bin").write_bytes(b)
    assert ps.seg_mesh(prj, 7, "s1", "TS_01", 0) == b
    for key, unit in (("../../../elsewhere/x", "TS_01"), ("s1", "../s1_TS_01"), ("s1", ".hidden"),
                      (str(outside / "x"), "TS_01")):
        with pytest.raises(FileNotFoundError):
            ps.seg_mesh(prj, 7, key, unit, 0, smooth=3)
    assert os.listdir(outside) == ["x_TS_01_lod0.bin"]
    # a mesh name in the folder that is a link to a file elsewhere, and a cached smoothed copy that is one
    os.symlink(str(outside / "x_TS_01_lod0.bin"), ps.seg_path(job, "s2", "TS_01", 0))
    with pytest.raises(FileNotFoundError):
        ps.seg_mesh(prj, 7, "s2", "TS_01", 0)
    with pytest.raises(FileNotFoundError):
        ps.seg_mesh(prj, 7, "s2", "TS_01", 0, smooth=3)
    target = outside / "written.bin"
    os.symlink(str(target), ps.seg_path(job, "s1", "TS_01", 0)[:-4] + f"_t3{ps.SMOOTH_TAG}.bin")
    with pytest.raises(FileNotFoundError):
        ps.seg_mesh(prj, 7, "s1", "TS_01", 0, smooth=3)
    assert sorted(os.listdir(outside)) == ["x_TS_01_lod0.bin"]


def test_copies_of_a_unit_named_with_either_separator_are_refused(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from celeris import placemol as pm
    data = tmp_path / "data" / "007"
    (data / "instances").mkdir(parents=True)
    (data / "x.json").write_text("{}")
    if os.sep == "/":                                           # (a name a Windows server reads as a folder and a file)
        (data / "instances" / "a\\b.json").write_text("{}")
    monkeypatch.setattr(pm, "scene_of", lambda P, j: dict(data="data/007"))
    prj = SimpleNamespace(job=lambda j: SimpleNamespace(name="007_place"), abs=lambda p: str(tmp_path / p))
    for unit in ("..\\x", "../x", ".x", "a\\b"):
        with pytest.raises(FileNotFoundError):
            pm.instances_of(prj, 7, unit)
    # a unit whose copies file is a link to a file outside the instances folder: refused (real path, as seg_mesh)
    secret = tmp_path / "secret.json"
    secret.write_text('{"types": {}}')
    os.symlink(str(secret), str(data / "instances" / "TS_1.json"))
    (data / "instances" / "TS_2.json").write_text('{"types": {"a": 1}}')
    with pytest.raises(FileNotFoundError):
        pm.instances_of(prj, 7, "TS_1")
    assert pm.instances_of(prj, 7, "TS_2") == {"types": {"a": 1}}
