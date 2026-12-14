# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Projects moved between WSL and native Windows: recorded external paths opened in this system's form (pathmap).

A project made on WSL records its movies as /mnt/<drive>/...; on native Windows the same files are <DRIVE>:\\... (a
Polish job failed with FileNotFoundError 'C:\\mnt\\e\\...': the WSL path resolved against the current drive). The
reverse: a project made on Windows (E:\\...) run under WSL. The stored values never change."""
import os
import pickle
import sys

import numpy as np
import pytest

from celeris import pathmap


@pytest.fixture(autouse=True)
def _fresh_mounts():
    pathmap._seen_mounts.clear()
    yield
    pathmap._seen_mounts.clear()


def test_native_on_windows(monkeypatch):
    monkeypatch.setattr(os, "name", "nt")
    n = pathmap.native
    assert n("/mnt/e/data/movies/m1.tiff") == "E:\\data\\movies\\m1.tiff"
    assert n("/mnt/c") == "C:\\" and n("/mnt/d/") == "D:\\"
    assert n("E:\\data\\m1.tiff") == "E:\\data\\m1.tiff"             # already native
    assert n("\\\\server\\share\\m1.tiff") == "\\\\server\\share\\m1.tiff"     # UNC: unchanged
    assert n("data/005/m1.mrc") == "data/005/m1.mrc"                 # relative: unchanged
    assert n("/data/movies/m1.tiff") == "/data/movies/m1.tiff"       # other POSIX paths: unchanged
    assert n("/mnt/wsl/x") == "/mnt/wsl/x" and n("/mnt/ef/x") == "/mnt/ef/x"     # not a drive letter
    assert n("") == "" and n(None) is None


def test_native_on_posix(monkeypatch, tmp_path):
    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(pathmap, "MOUNT", str(tmp_path / "mnt"))
    (tmp_path / "mnt" / "e").mkdir(parents=True)
    m = str(tmp_path / "mnt")
    n = pathmap.native
    assert n("E:\\data\\movies\\m1.tiff") == f"{m}/e/data/movies/m1.tiff"
    assert n("e:/data/movies/m1.tiff") == f"{m}/e/data/movies/m1.tiff"
    assert n("E:") == f"{m}/e" and n("E:\\") == f"{m}/e"
    assert n("Z:\\data\\m1.tiff") == "Z:\\data\\m1.tiff"             # a drive WSL does not mount: unchanged
    assert n("/mnt/e/data/m1.tiff") == "/mnt/e/data/m1.tiff"         # already POSIX
    assert n("\\\\server\\share\\m1.tiff") == "\\\\server\\share\\m1.tiff"
    assert n("data/005/m1.mrc") == "data/005/m1.mrc"
    # join: a recorded absolute path of either system replaces the root, a relative one stays under it
    assert pathmap.join("/prj", "E:\\data\\m1.tiff") == f"{m}/e/data/m1.tiff"
    assert pathmap.join("/prj", "Z:\\data\\m1.tiff") == "Z:\\data\\m1.tiff"   # (not /prj/Z:\..., for the message)
    assert pathmap.join("/prj", "data/m1.mrc") == os.path.join("/prj", "data/m1.mrc")


def test_mac_lane_mapping_unchanged(monkeypatch, tmp_path):
    """cluster.map_paths maps a lane's folders on the stored strings; native() leaves the mapped POSIX paths alone."""
    from celeris.cluster import map_paths
    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(pathmap, "MOUNT", str(tmp_path / "none"))     # (macOS: no WSL drive mounts)
    v = map_paths({"gain": "/mnt/e/data/gain.mrc", "mask": ["/mnt/e/data/mask.mrc"]}, [("/mnt/e", "/Volumes/e")])
    assert v == {"gain": "/Volumes/e/data/gain.mrc", "mask": ["/Volumes/e/data/mask.mrc"]}
    assert pathmap.native(v["gain"]) == v["gain"]


def test_missing_names_stored_and_tried(monkeypatch, tmp_path):
    monkeypatch.setattr(pathmap, "_windows", lambda: True)
    e = pathmap.missing("/mnt/e/data/movies/m1.tiff", what="movie")
    assert isinstance(e, FileNotFoundError)
    s = str(e)
    assert "/mnt/e/data/movies/m1.tiff" in s and "E:\\data\\movies\\m1.tiff" in s
    assert "made on WSL" in s and "drive E:" in s
    back = pickle.loads(pickle.dumps(e))                 # (raised in a movie decoding worker process)
    assert type(back) is pathmap.Missing and str(back) == s
    s = str(pathmap.missing("/data/movies/m1.tiff", what="movie"))
    assert "recorded on Linux or macOS" in s
    monkeypatch.setattr(pathmap, "_windows", lambda: False)
    monkeypatch.setattr(pathmap, "MOUNT", str(tmp_path / "mnt"))
    s = str(pathmap.missing("Z:\\data\\m1.tiff", what="movie"))
    assert "made on Windows" in s and "not mounted" in s and "mount -t drvfs Z:" in s
    (tmp_path / "mnt" / "e").mkdir(parents=True)
    s = str(pathmap.missing("E:\\data\\m1.tiff", what="movie"))
    assert "made on Windows" in s and f"{pathmap.MOUNT}/e/data/m1.tiff" in s
    with pytest.raises(pathmap.Missing, match="gain reference not found"):
        pathmap.located("E:\\data\\gain.mrc", "gain reference")


def _write_mrc(path, data):
    import mrcfile
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(data)


def _windows_world(monkeypatch, tmp_path):
    """(record, opened): how a movie on drive E: is recorded on WSL and where Windows opens it. On Windows the drive
    of tmp_path; elsewhere Windows is simulated - pathmap's Windows branch, and the native path's string is a file
    name in the current folder (backslashes and colons are plain characters in POSIX file names)."""
    if sys.platform == "win32":
        drive, rest = os.path.splitdrive(str(tmp_path / "data" / "movies"))
        base = f"/mnt/{drive[0].lower()}" + rest.replace("\\", "/")
        return (lambda name: f"{base}/{name}"), (lambda name: os.path.join(str(tmp_path), "data", "movies", name))
    monkeypatch.chdir(tmp_path)
    return (lambda name: f"/mnt/e/data/movies/{name}"), (lambda name: f"E:\\data\\movies\\{name}")


@pytest.mark.parametrize("read", ["parallel", "sequential"])
def test_wsl_project_runs_on_windows(monkeypatch, tmp_path, read):
    """A project made on WSL (movies recorded as /mnt/e/...), opened on Windows: the movie readers (MotionCtf's and
    Polish's: read_movie, the decoding worker's _decode_shm, movieio.Fetching) and Project.abs open the files at
    E:\\..., the catalog keeps /mnt/e/..., and a missing movie's error names both paths."""
    from concurrent.futures import ThreadPoolExecutor
    from celeris import movieio, preprocess as pp
    from celeris.pipeline import _decode_shm, _open_decoded, _release
    from celeris.project import Project
    monkeypatch.setenv("CELERIS_MOVIE_READ", read)
    recorded, opened = _windows_world(monkeypatch, tmp_path)
    frames = np.arange(3 * 8 * 8, dtype=np.float32).reshape(3, 8, 8)
    _write_mrc(opened("m1.mrc"), frames)

    prj = Project(str(tmp_path / "prj"))                 # made "on WSL": the catalog holds the paths WSL recorded
    imp = prj.import_movies([opened("m1.mrc"), opened("m2.mrc")], fingerprint="path")
    m1, m2 = recorded("m1.mrc"), recorded("m2.mrc")
    with prj._db() as c:
        for name in ("m1.mrc", "m2.mrc"):
            c.execute("UPDATE movies SET path=? WHERE path LIKE ?", (recorded(name), f"%{name}"))
    if sys.platform != "win32":
        monkeypatch.setattr(pathmap, "_windows", lambda: True)       # now "on Windows"
    stored = prj.movies(imp)["path"].tolist()
    assert stored == [m1, m2]
    assert prj.abs(m1) == pathmap.native(m1)
    assert os.path.samefile(prj.abs(m1), opened("m1.mrc"))

    assert np.array_equal(pp.read_movie(m1), frames)                 # MotionCtf, Polish's first-movie read
    name, shape, dt = _decode_shm(m1)                                # a decoding worker (MotionCtf, Polish)
    shm, a = _open_decoded(name, shape, dt)
    try:
        assert np.array_equal(a, frames)
    finally:
        del a
        _release(shm)
    with ThreadPoolExecutor(1) as pool:                              # Polish's _MovieReader / MotionCtf's reader
        f = movieio.Fetching(pool, _decode_shm)
        name, shape, dt = f.submit(m1).result(timeout=60)
        f.close()
    shm, a = _open_decoded(name, shape, dt)
    try:
        assert np.array_equal(a, frames)
    finally:
        del a
        _release(shm)

    with pytest.raises(FileNotFoundError) as e:                      # m2 was never there
        pp.read_movie(m2)
    assert m2 in str(e.value) and pathmap.native(m2) in str(e.value) and "made on WSL" in str(e.value)
    with pytest.raises(FileNotFoundError, match="made on WSL"):
        _decode_shm(m2)
    assert prj.movies(imp)["path"].tolist() == stored               # the records stay as they were


@pytest.mark.skipif(sys.platform == "win32", reason="simulates WSL's drive mount under a temporary folder (POSIX)")
def test_windows_project_runs_under_wsl(monkeypatch, tmp_path):
    """The reverse: a project made on native Windows (E:\\... recorded) run under WSL, the drive at <MOUNT>/e."""
    from celeris import preprocess as pp
    from celeris.project import Project
    from celeris.sources import RelionSource
    monkeypatch.setattr(pathmap, "_windows", lambda: False)
    monkeypatch.setattr(pathmap, "MOUNT", str(tmp_path / "mnt"))
    frames = np.ones((2, 8, 8), np.float32)
    _write_mrc(str(tmp_path / "mnt" / "e" / "data" / "movies" / "m1.mrc"), frames)
    stack = np.random.default_rng(0).standard_normal((4, 16, 16)).astype(np.float32)
    _write_mrc(str(tmp_path / "mnt" / "e" / "data" / "stacks" / "s1.mrcs"), stack)
    prj = Project(str(tmp_path / "prj"))
    rec = "E:\\data\\movies\\m1.mrc"
    assert np.array_equal(pp.read_movie(rec), frames)
    assert prj.abs(rec) == str(tmp_path / "mnt" / "e" / "data" / "movies" / "m1.mrc")
    # particles read in place from a stack Windows recorded (stacks.json / rlnImageName): the source opens it here
    import pandas as pd
    parts = pd.DataFrame({"rlnImageName": [f"{i + 1:06d}@E:\\data\\stacks\\s1.mrcs" for i in range(4)],
                          "rlnDefocusU": [1e4] * 4, "rlnDefocusV": [1e4] * 4, "rlnDefocusAngle": [0.0] * 4,
                          "rlnVoltage": [300.0] * 4, "rlnSphericalAberration": [2.7] * 4,
                          "rlnAmplitudeContrast": [0.1] * 4, "rlnImagePixelSize": [1.0] * 4})
    src = RelionSource({"particles": parts}, project_dir=prj.root)
    got = np.zeros_like(stack)
    for rows, im in src.chunks(threads=1):
        got[rows] = im
    assert np.allclose(got, stack)
    assert src.parts["rlnImageName"].iloc[0].endswith("@E:\\data\\stacks\\s1.mrcs")    # (the table as recorded)
    with pytest.raises(FileNotFoundError, match="made on Windows"):
        pp.read_movie("E:\\data\\movies\\m2.mrc")


def test_dotdot_stays_on_the_drive(monkeypatch, tmp_path):
    """A rest that climbs above the drive's root is not mapped (WSL's /mnt/e/.. is /mnt, Windows' E:\\.. is E:\\);
    other dots are normalised."""
    monkeypatch.setattr(pathmap, "MOUNT", str(tmp_path / "mnt"))
    (tmp_path / "mnt" / "e").mkdir(parents=True)
    m = str(tmp_path / "mnt")
    monkeypatch.setattr(pathmap, "_windows", lambda: False)
    assert pathmap.native("E:\\..\\..\\etc\\passwd") == "E:\\..\\..\\etc\\passwd"
    assert pathmap.native("E:\\data\\..\\..\\x") == "E:\\data\\..\\..\\x"
    assert pathmap.native("E:\\data\\..\\movies\\.\\m1.tiff") == f"{m}/e/movies/m1.tiff"
    assert pathmap.native("E:\\data\\..") == f"{m}/e"
    monkeypatch.setattr(pathmap, "_windows", lambda: True)
    assert pathmap.native("/mnt/e/../../etc/passwd") == "/mnt/e/../../etc/passwd"
    assert pathmap.native("/mnt/e/..") == "/mnt/e/.."
    assert pathmap.native("/mnt/e/data/../movies//m1.tiff") == "E:\\movies\\m1.tiff"


def test_join_keeps_unc_and_key_case(monkeypatch):
    monkeypatch.setattr(pathmap, "_windows", lambda: False)
    unc = "\\\\server\\share\\m1.tiff"
    assert pathmap.join("/prj", unc) == unc                  # (not /prj/\\server...)
    assert pathmap.key("/data/A.tiff") != pathmap.key("/data/a.tiff")       # Linux: case-sensitive
    monkeypatch.setattr(pathmap, "_windows", lambda: True)
    assert pathmap.join("E:\\prj", unc) == unc
    assert pathmap.key("e:\\Data\\M1.tiff") == pathmap.key("/mnt/e/data/m1.tiff") == pathmap.key("E:/data/m1.tiff")


def test_small_cases(monkeypatch, tmp_path):
    from pathlib import Path, PurePosixPath
    monkeypatch.setattr(pathmap, "_windows", lambda: True)
    s = pathmap.explain("/mnt/e/data/m1.tiff", "", "movie")             # (no tried path: no IndexError)
    assert "drive E:" in s
    assert str(pathmap.Missing("only a message")) == "only a message"
    assert pathmap.native(PurePosixPath("/mnt/e/data/m1.tiff")) == "E:\\data\\m1.tiff"
    assert pathmap.native(None) is None                                # (optional settings pass through)
    monkeypatch.setattr(pathmap, "_windows", lambda: False)
    monkeypatch.setattr(pathmap, "MOUNT", str(tmp_path / "mnt"))      # (no drive mounted there yet)
    with pytest.raises(TypeError, match="no movie path given"):
        pathmap.located(None, "movie")
    with pytest.raises(ValueError, match="no movie path given"):
        pathmap.located("", "movie")
    f = tmp_path / "m1.mrc"
    f.write_bytes(b"x")
    assert pathmap.located(Path(f), "movie") == str(f)
    # a drive mounted after a first look is seen (only mounted drives are remembered)
    assert pathmap.native("F:\\x") == "F:\\x"
    (tmp_path / "mnt" / "f").mkdir(parents=True)
    assert pathmap.native("F:\\x") == f"{pathmap.MOUNT}/f/x"


def test_reimport_after_deleting_the_import_on_windows(monkeypatch, tmp_path):
    """A project made on WSL, its Import job deleted, the folder imported again on Windows: the same movie rows (ids,
    stems) are taken over, not an empty job; the same files with another case are not added twice there."""
    from celeris.project import Project
    recorded, opened = _windows_world(monkeypatch, tmp_path)
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies([opened("m1.mrc"), opened("m2.mrc")], fingerprint="path")
    with prj._db() as c:
        for name in ("m1.mrc", "m2.mrc"):
            c.execute("UPDATE movies SET path=? WHERE path LIKE ?", (recorded(name), f"%{name}"))
    before = prj.movies()[["id", "stem", "path"]].to_dict("records")
    if sys.platform != "win32":
        monkeypatch.setattr(pathmap, "_windows", lambda: True)
    prj.delete_job(imp)
    again = prj.import_movies([opened("m1.mrc"), opened("m2.mrc")], fingerprint="path")
    assert prj.movie_count(again) == 2 and prj.movie_count() == 2
    assert prj.movies(again)[["id", "stem", "path"]].to_dict("records") == before     # (rows and records as they were)
    other_case = opened("M1.mrc")
    other_case = other_case[0].lower() + other_case[1:]
    prj.import_movies([other_case], job=again, live=True)
    assert prj.movie_count() == 2
