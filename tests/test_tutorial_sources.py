# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tutorial sources (tutorial data over https, FTP only as a fallback, checksums verified): every
file's first host is https and every file has a SHA-256; a host that cannot be connected to is left after
UNREACHABLE_TRIES quick tries; a dataset whose hosts all fail takes its fallback source (betagal: RELION's FTP archive)
and queues its jobs on the fallback's files; when nothing can be reached the message names where else to get the
files and a first try that fetched nothing leaves no project behind. No network: a local HTTP server."""
import hashlib
import http.server
import os
import threading
import types
import urllib.error

import pytest

import celeris.tutorial as tut


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = self.server.files.get(self.path.rsplit("/", 1)[-1])
        if body is None:
            self.send_error(self.server.missing)
            return
        self.server.served += len(body)
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server():
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    s.files, s.served, s.missing = {}, 0, 404
    threading.Thread(target=s.serve_forever, daemon=True).start()
    s.url = f"http://127.0.0.1:{s.server_address[1]}/"
    yield s
    s.shutdown()


DEAD = "http://127.0.0.1:9/"                     # (the discard port: nothing listens, the connection is refused)


def _file(name, body, url):
    return tut.File(name, (url + os.path.basename(name),), len(body), hashlib.sha256(body).hexdigest())


def _dataset(monkeypatch, files, fallback=None, name="fake"):
    ds = tut.Dataset(name=name, title="Fake", source="test", empiar="EMPIAR-0", emdb="0", emdb_note="", sym="C1",
                     sym_note="", params=dict(apix=1.0, kv=300.0, cs_mm=2.7, amp_contrast=0.1, dose_total=30.0),
                     params_source="", files=tuple(files), connections=1, project_gb=0.0, fallback=fallback)
    monkeypatch.setitem(tut.DATASETS, name, ds)
    monkeypatch.setattr(tut, "REFUSED_TRIES", 1)          # (a refused connection: the next host at once)
    return ds


def test_every_tutorial_file_is_checked_and_first_fetched_over_https():
    for ds in tut.DATASETS.values():
        sources = [ds.files] + ([ds.fallback.files] if ds.fallback else [])
        for f in ds.files:
            assert f.urls[0].startswith("https://"), (ds.name, f.name)
            assert len(f.sha256) == 64, (ds.name, f.name)
            schemes = [u.split(":", 1)[0] for u in f.urls]
            assert "ftp" not in schemes or schemes.index("ftp") > schemes.index("https"), (ds.name, f.name)
        for files in sources:
            assert all(len(f.sha256) == 64 for f in files), ds.name
    bg = tut.dataset("betagal")
    assert {u.split("/")[2] for f in bg.files for u in f.urls} == {"ftp.empiar.pdbj.org", "ftp.ebi.ac.uk"}
    assert bg.fallback.files[0].urls[0].startswith("ftp://") and len(bg.fallback.members) == 26
    assert sum(f.size for f in bg.files) == 6_386_796_622 and len(bg.files) == 25


def test_a_host_that_cannot_be_connected_to_is_left_after_two_tries(tmp_path, monkeypatch):
    """A connect timeout (a blocked port) is tried UNREACHABLE_TRIES times with a 1 s wait, then the next host: not
    RETRIES' back-off of 2 to 32 s (429 s on a blocked FTP server)."""
    data = b"y" * 100
    f = tut.File("a.bin", ("https://blocked.example/a.bin", "ftp://other.example/a.bin"), len(data))
    calls, waits = [], []

    def http(url, have, size, stop):
        calls.append("https")
        raise urllib.error.URLError(TimeoutError("timed out"))

    def ftp(url, have, size, stop):
        calls.append("ftp")
        return False, iter([data])
    monkeypatch.setattr(tut, "_read_http", http)
    monkeypatch.setattr(tut, "_read_ftp", ftp)
    stop = threading.Event()
    monkeypatch.setattr(stop, "wait", lambda t=None: waits.append(t) and False)

    class P:
        def add(self, n):
            pass
        have = add
    tut._transfer(f, str(tmp_path / "a.bin.part"), 0, stop, P())
    assert calls == ["https"] * tut.UNREACHABLE_TRIES + ["ftp"] and sum(waits) <= tut.UNREACHABLE_TRIES
    assert (tmp_path / "a.bin.part").read_bytes() == data


def test_ftp_connect_timeout_counts_as_no_connection(monkeypatch):
    """_read_ftp turns a connect timeout into _NotConnected (the FTP server's port blocked)."""
    def boom(host, timeout):
        raise TimeoutError("timed out")
    monkeypatch.setattr(tut.ftplib, "FTP", boom)
    with pytest.raises(tut._NotConnected):
        tut._read_ftp("ftp://blocked.example/a.bin", 0, 10, threading.Event())
    assert tut._no_connection(tut._NotConnected(TimeoutError()))


def test_fallback_source_when_no_host_answers(monkeypatch, server, tmp_path):
    """The default source's host refuses every connection: the fallback's files are fetched, source_in names the
    fallback (build_chain's source: test_fallback_chain_settings), and a second start goes to the complete fallback
    first: no request to the default's host, nothing fetched again."""
    pytest.importorskip("tifffile")
    import numpy as np
    import tifffile
    movie = tmp_path / "m.tif"
    tifffile.imwrite(str(movie), np.zeros((4, 16, 16), np.uint8), photometric="minisblack")
    body = movie.read_bytes()
    server.files["old.tif"] = body
    fb = tut.Source(label="the old archive", files=(_file("old/old.tif", body, server.url),), movies="old/*.tif",
                    motion=dict(gain="none", dose_total=12.0, last_frame=0))
    ds = _dataset(monkeypatch, [_file("movies/new.tif", b"n" * 1000, DEAD)], fb)
    root = str(tmp_path / "p")
    printed = []
    tut.create("fake", root)
    d = tut.download("fake", root, printer=printed.append)
    data = os.path.join(root, tut.DATA)
    assert d["state"] == "downloaded" and open(os.path.join(data, "old", "old.tif"), "rb").read() == body
    assert any("Trying the old archive instead" in m for m in printed)
    assert tut.source_in(ds, data) is fb
    # a second start finds the fallback complete: nothing fetched again
    n, asked = server.served, []
    real = tut._read_http
    monkeypatch.setattr(tut, "_read_http", lambda url, *a: asked.append(url) or real(url, *a))
    tut.download("fake", root)
    assert server.served == n and asked == []
    # the default's files partly there (one movie of a source of two) and the fallback complete: the fallback first
    new2 = _file("movies/new2.tif", b"m" * 10, DEAD)
    ds2 = _dataset(monkeypatch, [ds.files[0], new2], fb)
    os.makedirs(os.path.join(data, "movies"), exist_ok=True)
    with open(os.path.join(data, "movies", "new.tif"), "wb") as f:
        f.write(b"n" * 1000)
    assert tut._present(ds2, data)["download"] and tut.source_in(ds2, data) is fb
    tut.download("fake", root)
    sp = tut.space("fake", root)                                 # (the fallback's: nothing left to fetch)
    assert asked == [] and sp["download_bytes"] == sp["already_bytes"] == len(body)


def test_a_resumed_chain_keeps_the_source_of_its_import(monkeypatch, tmp_path):
    """The Import was made on the fallback's movies, then the default source was completed: MotionCtf still gets the
    fallback's frames, dose and gain (never one source's settings with the other's movies)."""
    ds = tut.dataset("betagal")
    fb = ds.fallback
    existing = [(types.SimpleNamespace(type="Import", name="001_import", status="finished"),
                 dict(movies=os.path.join(str(tmp_path), fb.movies), tutorial_stage="betagal:import"))]
    assert tut._chain_source(ds, str(tmp_path), {"import": "001_import"}, existing, "betagal") is fb
    assert tut._chain_source(ds, str(tmp_path), {}, existing, "betagal") is fb
    existing[0][1]["movies"] = os.path.join(str(tmp_path), tut._MOVIES["betagal"])
    assert tut._chain_source(ds, str(tmp_path), {"import": "001_import"}, existing, "betagal") is None


def test_fallback_chain_settings(monkeypatch, server, tmp_path):
    """build_chain on the fallback's files: Import of its movie glob, MotionCtf with its gain, dose and frames."""
    pytest.importorskip("tifffile")
    import numpy as np
    import tifffile
    from celeris.project import Project
    root, data = str(tmp_path / "p"), tmp_path / "d"
    (data / "relion30_tutorial" / "Movies").mkdir(parents=True)
    ds = tut.dataset("betagal")
    ver = {}
    for m in ds.fallback.members:
        path = data / m.name
        if m.name.endswith(".tiff"):
            tifffile.imwrite(str(path), np.zeros((4, 16, 16), np.uint8), photometric="minisblack")
        else:
            path.write_bytes(b"x")
        st = path.stat()
        ver[m.name] = [st.st_size, st.st_mtime_ns, m.sha256]
    # sizes differ from the recorded ones: record them as checked for this test's files
    fb = tut.Source(label=ds.fallback.label, files=ds.fallback.files,
                    members=tuple(tut.Member(m.name, (data / m.name).stat().st_size, m.sha256) for m in ds.fallback.members),
                    movies=ds.fallback.movies, motion=ds.fallback.motion)
    monkeypatch.setitem(tut.DATASETS, "betagal", tut.replace(ds, fallback=fb))
    import json
    (data / tut.VERIFIED).write_text(json.dumps(ver), encoding="utf-8")
    Project(root)
    tut.write_state(root, dict(dataset="betagal", data_dir=str(data), chain={}))
    st = tut.build_chain(root, "betagal")
    prj = Project(root)
    imp, mc = prj.job(st["chain"]["import"]), prj.job(st["chain"]["motion"])
    assert os.path.normpath(imp.params["movies"]).endswith(os.path.join("relion30_tutorial", "Movies", "*.tiff"))
    assert mc.params["dose_total"] == 30.6 and mc.params["last_frame"] == 0
    assert os.path.normpath(mc.params["gain"]) == os.path.join(str(data), "relion30_tutorial", "Movies", "gain.mrc")


def test_a_refusal_stops_without_the_fallback(monkeypatch, server, tmp_path):
    server.missing = 403
    server.files["old.bin"] = b"o" * 10
    fb = tut.Source(label="the old archive", files=(_file("old.bin", b"o" * 10, server.url),))
    _dataset(monkeypatch, [_file("new.bin", b"n" * 10, server.url)], fb)
    with pytest.raises(tut.Refused):
        tut.download("fake", str(tmp_path / "p"))
    assert server.served == 0


def test_the_administrators_refusal_stops_without_retries_or_fallback(monkeypatch, tmp_path):
    """siteconfig.Refused (downloads not allowed: a PermissionError) is a refusal, not an unreachable host."""
    from celeris import siteconfig
    calls = []

    def policy(url, *a):
        calls.append(url)
        raise siteconfig.Refused("downloads", "Downloads are turned off on this computer.")
    monkeypatch.setattr(tut, "_read_http", policy)
    monkeypatch.setattr(tut, "_read_ftp", policy)
    _dataset(monkeypatch, [_file("new.bin", b"n" * 10, "https://a.example/")],
             tut.Source(label="the old archive", files=(_file("old.bin", b"o" * 10, "ftp://b.example/"),)))
    with pytest.raises(tut.Refused, match="turned off"):
        tut.download("fake", str(tmp_path / "p"))
    assert calls == ["https://a.example/new.bin"]


def test_nothing_reachable_names_the_alternatives_and_leaves_no_project(monkeypatch, tmp_path):
    """Every host refuses: the error names where the files come from and where to put them, and the project made by
    this call (nothing downloaded) is removed again; the command's own folder too when it made it."""
    monkeypatch.setattr(tut, "RETRIES", 1)

    def refused(url, have, size, stop):
        raise ConnectionRefusedError(111, "Connection refused")
    monkeypatch.setattr(tut, "_read_ftp", refused)
    _dataset(monkeypatch, [_file("movies/new.bin", b"n" * 10, DEAD)],
             tut.Source(label="the old archive", files=(_file("old.bin", b"o" * 10, "ftp://127.0.0.1:9/"),)))
    root = tmp_path / "p"
    with pytest.raises(tut.DownloadError) as e:
        tut.tutorial("fake", str(root))
    msg = str(e.value)
    assert "Other ways to get the files" in msg and DEAD in msg and "ftp://127.0.0.1:9/" in msg
    assert os.path.join(str(root), tut.DATA) in msg and "movies/new.bin" in msg
    if os.name == "nt":
        pytest.skip("the removal is best effort where an open file keeps a folder (Windows)")
    assert not root.exists()
    kept = tmp_path / "k"                                        # a folder that was there: kept, emptied of ours
    kept.mkdir()
    (kept / ".DS_Store").write_bytes(b"")
    with pytest.raises(tut.DownloadError):
        tut.tutorial("fake", str(kept))
    assert sorted(os.listdir(kept)) == [".DS_Store"]
    empty = tmp_path / "e"                                       # an empty folder that was there: still there
    empty.mkdir()
    with pytest.raises(tut.DownloadError):
        tut.tutorial("fake", str(empty))
    assert empty.is_dir() and os.listdir(empty) == []
    # the message's way: files put by hand in <project>/tutorial_data, the same command again (a folder holding only
    # the data folder counts as a new project's)
    (root / tut.DATA / "movies").mkdir(parents=True)
    (root / tut.DATA / "movies" / "new.bin").write_bytes(b"n" * 10)
    tut.create("fake", str(root))
    assert tut.download("fake", str(root))["state"] == "downloaded"


def test_a_failed_first_try_keeps_what_others_put_there(monkeypatch, tmp_path):
    """A file saved in the project while it waited, or a data folder outside it that another download holds: kept."""
    monkeypatch.setattr(tut, "RETRIES", 1)
    _dataset(monkeypatch, [_file("new.bin", b"n" * 10, DEAD)])
    root = tmp_path / "p"
    real = tut._download

    def note_meanwhile(ds, root_, *a):
        (root / "notes.txt").write_text("mine", encoding="utf-8")
        return real(ds, root_, *a)
    monkeypatch.setattr(tut, "_download", note_meanwhile)
    with pytest.raises(tut.DownloadError):
        tut.tutorial("fake", str(root))
    assert (root / "notes.txt").read_text(encoding="utf-8") == "mine" and tut.read_state(str(root))
    monkeypatch.setattr(tut, "_download", real)
    shared = tmp_path / "shared"                                 # another process downloads into it: Busy, no cleanup
    shared.mkdir()
    held = tut._lock(str(shared))
    if held is None:
        pytest.skip("no file locks here")
    try:
        other = tmp_path / "q"
        if tut._lock(str(shared)) is not None:
            pytest.skip("this system's locks do not exclude the same process")
        with pytest.raises(tut.Busy):
            tut.tutorial("fake", str(other), data_dir=str(shared))
        assert (shared / tut.LOCK).exists() and tut.read_state(str(other))
    finally:
        held.close()


def test_a_failed_first_try_with_bytes_keeps_the_project(monkeypatch, server, tmp_path):
    """Something was downloaded before the failure: the project and its parts stay for the next start."""
    monkeypatch.setattr(tut, "RETRIES", 1)
    server.files["a.bin"] = b"a" * 50
    _dataset(monkeypatch, [_file("a.bin", b"a" * 50, server.url), _file("b.bin", b"b" * 50, DEAD)])
    root = tmp_path / "p"
    with pytest.raises(tut.DownloadError):
        tut.tutorial("fake", str(root))
    assert (root / tut.DATA / "a.bin").exists() and tut.read_state(str(root))["dataset"] == "fake"
