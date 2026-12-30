# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tutorial datasets and Learn, with no network: a tiny local HTTP server with ranges stands in for the archives. Resume, a bad
checksum, a failed host, the disk check, the archive's paths, the job chain, Select waiting for the learner.

    pytest -q tests/test_tutorial.py
"""
import hashlib
import http.server
import io
import json
import os
import sys
import tarfile
import threading

import pytest

import celeris.tutorial as tut
from celeris import learn


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        srv = self.server
        srv.requests.append(self.path)
        body = srv.files.get(self.path.rsplit("/", 1)[-1])
        if body is None:
            self.send_error(404)
            return
        rng = self.headers.get("Range")
        start = int(rng.split("=")[1].split("-")[0]) if rng and srv.ranges else 0
        self.send_response(206 if rng and srv.ranges else 200)
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        srv.served += len(body) - start
        self.wfile.write(body[start:])


@pytest.fixture
def server():
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    s.files, s.requests, s.served, s.ranges = {}, [], 0, True
    threading.Thread(target=s.serve_forever, daemon=True).start()
    s.url = f"http://127.0.0.1:{s.server_address[1]}/"
    yield s
    s.shutdown()


def _dataset(monkeypatch, server, name="fake", files=(), members=(), connections=2):
    ds = tut.Dataset(name=name, title="Fake", source="test", empiar="EMPIAR-0", emdb="0", emdb_note="", sym="C1", sym_note="",
                     params=dict(apix=1.0, kv=300.0, cs_mm=2.7, amp_contrast=0.1, dose_total=30.0), params_source="",
                     files=tuple(files), members=tuple(members), connections=connections, project_gb=0.0)
    monkeypatch.setitem(tut.DATASETS, name, ds)
    return ds


def _file(server, name, body, sha=True, archive=False):
    server.files[name] = body
    return tut.File(name, (server.url + name,), len(body), hashlib.sha256(body).hexdigest() if sha else "", archive)


def test_import_fetches_nothing(monkeypatch):
    """Importing and listing touch no network."""
    import urllib.request

    def boom(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    assert {d["name"] for d in tut.info()} == {"betagal", "t20s", "hiv", "tmv"}
    for d in tut.info():
        assert d["download_bytes"] > 1e9 and d["sym"] and d["empiar"].startswith("EMPIAR-")
    assert tut.info("betagal")["sym"] == "D2" and tut.info("t20s")["sym"] == "D7" and tut.info("hiv")["sym"] == "C6"


def test_download_and_check(monkeypatch, server, tmp_path):
    a, b = os.urandom(300_000), os.urandom(200_000)
    _dataset(monkeypatch, server, files=[_file(server, "a.bin", a), _file(server, "b.bin", b)])
    d = tut.download("fake", str(tmp_path))
    assert d["state"] == "downloaded" and d["bytes_done"] == 500_000
    assert open(tmp_path / tut.DATA / "a.bin", "rb").read() == a and not os.path.exists(tmp_path / tut.DATA / "a.bin.part")
    assert tut.status(str(tmp_path))["state"] == "downloaded"
    # again: checked already, nothing fetched
    n = server.served
    tut.download("fake", str(tmp_path))
    assert server.served == n


def test_resume_fetches_only_the_rest(monkeypatch, server, tmp_path):
    body = os.urandom(400_000)
    _dataset(monkeypatch, server, files=[_file(server, "m.bin", body)])
    data = tmp_path / tut.DATA
    data.mkdir()
    (data / "m.bin.part").write_bytes(body[:150_000])
    d = tut.download("fake", str(tmp_path))
    assert d["bytes_done"] == 400_000 and server.served == 250_000
    assert (data / "m.bin").read_bytes() == body


def test_server_ignoring_ranges_starts_again(monkeypatch, server, tmp_path):
    body = os.urandom(200_000)
    _dataset(monkeypatch, server, files=[_file(server, "m.bin", body)])
    server.ranges = False
    data = tmp_path / tut.DATA
    data.mkdir()
    (data / "m.bin.part").write_bytes(b"x" * 50_000)                # (not the file's bytes: only a restart gets it right)
    tut.download("fake", str(tmp_path))
    assert (data / "m.bin").read_bytes() == body


def test_bad_checksum(monkeypatch, server, tmp_path):
    body = os.urandom(50_000)
    f = _file(server, "m.bin", body)
    _dataset(monkeypatch, server, files=[tut.File(f.name, f.urls, f.size, "0" * 64)])
    with pytest.raises(tut.DownloadError, match="checksum"):
        tut.download("fake", str(tmp_path))
    assert not os.path.exists(tmp_path / tut.DATA / "m.bin") and not os.path.exists(tmp_path / tut.DATA / "m.bin.part")
    assert server.served == 100_000                                  # once more from the start, then it gives up
    st = tut.status(str(tmp_path))
    assert st["state"] == "failed" and "checksum" in st["error"]


def test_size_change_on_the_host(monkeypatch, server, tmp_path):
    f = _file(server, "m.bin", os.urandom(1000))
    _dataset(monkeypatch, server, files=[tut.File(f.name, f.urls, 999, "")])
    with pytest.raises(tut.DownloadError, match="changed on the host"):
        tut.download("fake", str(tmp_path))


def test_failed_host_message(monkeypatch, server, tmp_path):
    monkeypatch.setattr(tut, "RETRIES", 1)
    _dataset(monkeypatch, server, files=[tut.File("m.bin", ("http://127.0.0.1:9/m.bin",), 100, "")])
    with pytest.raises(tut.DownloadError) as e:
        tut.download("fake", str(tmp_path))
    assert "127.0.0.1" in str(e.value) and "kept" in str(e.value)


def test_stop_keeps_the_part_and_continue_finishes(monkeypatch, server, tmp_path):
    body = os.urandom(3_000_000)
    _dataset(monkeypatch, server, files=[_file(server, "m.bin", body)], connections=1)
    orig = tut._read_http
    stop = threading.Event()

    def slow(url, offset, size, st):                                 # stops after the first megabyte
        restart, chunks = orig(url, offset, size, st)

        def gen():
            for b in chunks:
                yield b
                stop.set()
        return restart, gen()
    monkeypatch.setattr(tut, "_read_http", slow)
    with pytest.raises(tut.Stopped):
        tut.download("fake", str(tmp_path), stop=stop)
    part = tmp_path / tut.DATA / "m.bin.part"
    assert part.exists() and 0 < part.stat().st_size < len(body)
    assert tut.status(str(tmp_path))["state"] == "stopped"
    monkeypatch.setattr(tut, "_read_http", orig)
    tut.download("fake", str(tmp_path))
    assert (tmp_path / tut.DATA / "m.bin").read_bytes() == body


def _tar(entries) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, body in entries:
            ti = tarfile.TarInfo(name)
            ti.size = len(body)
            tf.addfile(ti, io.BytesIO(body))
    return buf.getvalue()


def test_archive_unpacked_safely_and_removed(monkeypatch, server, tmp_path):
    good = os.urandom(5000)
    raw = _tar([("t/Movies/a.tiff", good), ("../evil.txt", b"no"), ("t/other.txt", b"not listed")])
    _dataset(monkeypatch, server, files=[_file(server, "d.tar", raw, archive=True)],
             members=[tut.Member("t/Movies/a.tiff", len(good), hashlib.sha256(good).hexdigest())])
    tut.download("fake", str(tmp_path / "p"))
    data = tmp_path / "p" / tut.DATA
    assert (data / "t/Movies/a.tiff").read_bytes() == good
    assert not (data / "d.tar").exists() and not (data / "t/other.txt").exists()
    assert not (tmp_path / "p" / "evil.txt").exists() and not (tmp_path / "evil.txt").exists()
    # again: the unpacked files are enough, the archive is not fetched
    n = server.served
    tut.download("fake", str(tmp_path / "p"))
    assert server.served == n


def test_disk_check_before_anything(monkeypatch, server, tmp_path):
    f = _file(server, "m.bin", os.urandom(1000))
    _dataset(monkeypatch, server, files=[f])

    class U:
        free = 10
    monkeypatch.setattr(tut.shutil, "disk_usage", lambda p: U)
    sp = tut.space("fake", str(tmp_path / "p"))
    assert not sp["ok"] and "free" in sp["message"]
    with pytest.raises(ValueError, match="free"):
        tut.create("fake", str(tmp_path / "p"))
    assert not (tmp_path / "p").exists()
    with pytest.raises(tut.DownloadError):
        tut.download("fake", str(tmp_path / "q"))
    assert server.served == 0


def test_create_refuses_a_used_folder(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "something").write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="not empty"):
        tut.create("betagal", str(tmp_path / "x"))


def _project_with_fake_movies(tmp_path, name):
    tifffile = pytest.importorskip("tifffile")
    import numpy as np
    root = str(tmp_path / "p")
    tut.space(name, root)
    data = tmp_path / "d"
    pat = tut._MOVIES[name]
    folder = data / os.path.dirname(pat)
    folder.mkdir(parents=True)
    from celeris.project import Project
    Project(root)
    tut.write_state(root, dict(dataset=name, data_dir=str(data), chain={}))
    for i in range(3):
        if pat.endswith(".mrc"):
            import mrcfile
            with mrcfile.new(str(folder / f"m{i}.frames.mrc")) as m:
                m.set_data(np.zeros((4, 16, 16), np.int8))
        else:
            tifffile.imwrite(str(folder / f"m{i}{os.path.splitext(pat)[1]}"), np.zeros((4, 16, 16), np.uint8))
    return root


@pytest.mark.parametrize("name,sym", [("betagal", "D2"), ("t20s", "D7")])
def test_chain_is_ordinary_jobs(tmp_path, name, sym):
    from celeris.project import Project
    from celeris import jobs, moviejobs
    root = _project_with_fake_movies(tmp_path, name)
    st = tut.build_chain(root, name)
    prj = Project(root)
    order = ["import", "motion", "pick", "extract", "class2d", "select", "initial", "refine", "sharpen"]
    assert list(st["chain"]) == order
    js = {k: prj.job(v) for k, v in st["chain"].items()}
    assert [js[k].type for k in order] == ["Import", "MotionCtf", "Pick", "Extract", "Class2D", "Select", "InitialModel", "Refine3D", "Sharpen"]
    assert set(j.type for j in js.values()) <= set(jobs.registry()) | set(moviejobs.movie_registry())    # no tutorial job type
    # the class choice waits for the learner
    assert js["select"].params["mode"] == "wait" and js["select"].status == "queued"
    # the symmetry is the stated one, in both 3D jobs
    assert js["initial"].params["sym"] == sym and js["refine"].params["sym"] == sym
    # published optics
    ds = tut.dataset(name)
    for k in ("apix", "kv", "cs_mm", "dose_total"):
        assert js["motion"].params[k] == ds.params[k]
    if name == "betagal":                       # (EMPIAR-10204's 49-frame movies: the tutorial's first 24 frames)
        assert js["motion"].params["last_frame"] == 23 and js["motion"].params["gain"].endswith("K2-gain170629.mrc")
    # plain global sharpening
    assert not js["sharpen"].params.get("mtf") and not js["sharpen"].params.get("b_factor")
    assert js["motion"].status == "queued" and js["refine"].status == "queued"
    # again: nothing new
    n = len(prj.jobs())
    tut.build_chain(root, name)
    assert len(Project(root).jobs()) == n


def test_nothing_runs_past_the_waiting_select(tmp_path):
    from celeris import jobs, scheduler
    from celeris.project import Project
    root = _project_with_fake_movies(tmp_path, "betagal")
    st = tut.build_chain(root, "betagal")
    prj = Project(root)
    c = prj.job(st["chain"]["class2d"])
    sel = st["chain"]["select"]
    prj.set_status(c, "finished", {"particles": 10, "classes": 2})
    jobs.run_select(prj, prj.job(sel), log=lambda *a: None)          # what the queue does when Class2D has finished
    assert prj.job(sel).status == "waiting"
    for later in ("initial", "refine", "sharpen"):
        j = prj.job(st["chain"][later])
        assert j.status == "queued"
    nxt = scheduler.next_job(prj)                                    # what the queue would start now: only earlier jobs
    assert nxt is None or nxt.type in ("MotionCtf", "Pick", "Extract")
    prj.set_status(prj.job(st["chain"]["motion"]), "finished", {})
    prj.set_status(prj.job(st["chain"]["pick"]), "finished", {})
    prj.set_status(prj.job(st["chain"]["extract"]), "finished", {})
    assert scheduler.next_job(prj) is None                           # everything else stands behind the waiting Select


def test_learn_state_and_lessons(tmp_path):
    root = str(tmp_path)
    assert learn.load(root)["on"] is False                           # off by default
    d = learn.save(root, dict(on=True, step="pick"))
    assert d["on"] and learn.load(root)["step"] == "pick"
    learn.save(root, dict(tried=["pick:try"]))
    assert learn.load(root)["step"] == "pick" and learn.load(root)["tried"] == ["pick:try"]
    plain = learn.steps_for("")
    assert not any(s["id"] in ("data", "compare") for s in plain)
    assert not any(s.get("measured") for s in plain)                 # no numbers from our run on someone else's data
    from celeris import jobs, moviejobs
    known = set(jobs.registry()) | set(moviejobs.movie_registry())
    for name in ("betagal", "t20s"):
        ss = learn.steps_for(name)
        assert ss[0]["id"] == "data" and len({s["id"] for s in ss}) == len(ss)
        for s in ss:
            assert s["title"] and s["does"] and (not s["type"] or s["type"] in known)
            assert not s.get("guide") or s["guide"].startswith("/docs/guide-tutorial#")
        assert next(s for s in ss if s["id"] == "compare")["try"]["form"]["params"]["emdb_id"] == learn.DEPOSITED[name]


def test_guide_anchors_of_the_lessons_exist():
    from celeris import mdpage
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "guide-tutorial.md"), encoding="utf-8") as f:
        import re
        heads = {mdpage._slug(mdpage._inline(h)) for h in re.findall(r"^#{1,4}\s+(.*)$", f.read(), re.M)}
    for s in learn.steps_for("betagal"):
        if s.get("guide"):
            assert s["guide"].split("#")[1] in heads, s["guide"]


def test_dashboard_endpoints(tmp_path):
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    root = str(tmp_path / "plain")
    from celeris.project import Project
    Project(root)
    c = TestClient(create(str(tmp_path / "web"), project_dir=root), follow_redirects=False)
    r = c.get("/api/project/learn").json()
    assert r["state"]["on"] is False and r["tutorial"] is None and r["download"] is None and r["steps"] == []   # an ordinary project
    assert c.post("/api/project/learn", json=dict(on=True, step="pick")).status_code == 200
    r = c.get("/api/project/learn").json()
    assert r["state"]["on"] and r["steps"] and r["steps"][0]["id"] == "tour"
    d = c.get("/api/tutorials").json()["datasets"]
    assert [x["name"] for x in d] == ["betagal", "t20s", "hiv", "tmv"]
    ck = c.post("/api/tutorials/check", json=dict(name="betagal", root=str(tmp_path / "new"))).json()
    assert ck["need_bytes"] > ck["download_bytes"] and ck["busy"] == ""
    assert not (tmp_path / "new").exists()                           # a check makes nothing
    busy = c.post("/api/tutorials/check", json=dict(name="betagal", root=root)).json()
    assert busy["busy"]


def test_cli_list(capsys):
    assert tut.cli(["list"]) == 0
    out = capsys.readouterr().out
    assert "betagal" in out and "t20s" in out and "EMPIAR-10025" in out


def test_module_is_callable():
    import celeris as cel
    assert callable(cel.tutorial) and {d["name"] for d in cel.tutorial()} == {"betagal", "t20s", "hiv", "tmv"}
    assert "celeris.tutorial" in sys.modules and json.dumps(cel.tutorial())


def test_speed_counts_only_bytes_moved(tmp_path):
    ds = tut.DATASETS["betagal"]
    p = tut._Progress(str(tmp_path), ds, str(tmp_path))
    p.have(10_000_000_000)                                          # what a resumed download finds on disk
    p.add(1_000_000)
    p.window[0] = (p.window[0][0] - 1.0, p.window[0][1])
    p.tick()
    assert p.d["bytes_done"] == 10_001_000_000 and p.d["speed_mb_s"] < 2


def test_disk_check_counts_the_unpacking_of_a_complete_archive(monkeypatch, server, tmp_path):
    """The archive in place but not unpacked (stopped while unpacking): the unpacked files still need its size."""
    good = os.urandom(5000)
    raw = _tar([("t/a.bin", good)])
    f = _file(server, "d.tar", raw, archive=True)
    _dataset(monkeypatch, server, files=[f], members=[tut.Member("t/a.bin", len(good), hashlib.sha256(good).hexdigest())])
    data = tmp_path / "p" / tut.DATA
    data.mkdir(parents=True)
    (data / "d.tar").write_bytes(raw)
    sp = tut.space("fake", str(tmp_path / "p"))
    assert sp["already_bytes"] == len(raw) and sp["unpack_bytes"] == len(good)
    tut.download("fake", str(tmp_path / "p"))                        # unpacked: nothing more to unpack
    sp = tut.space("fake", str(tmp_path / "p"))
    assert sp["already_bytes"] == len(raw) and sp["unpack_bytes"] == 0 and server.served == 0


def test_disk_check_counts_only_what_is_left_to_unpack(monkeypatch, server, tmp_path):
    """Unpacking stopped after the first member: the check charges the members still to write, not the whole archive
    (a resume with little left would be refused for the archive's size)."""
    big, small = os.urandom(20000), os.urandom(3000)
    raw = _tar([("t/big.bin", big), ("t/small.bin", small)])
    f = _file(server, "d.tar", raw, archive=True)
    _dataset(monkeypatch, server, files=[f], members=[tut.Member("t/big.bin", len(big), hashlib.sha256(big).hexdigest()),
                                                     tut.Member("t/small.bin", len(small), hashlib.sha256(small).hexdigest())])
    data = tmp_path / "p" / tut.DATA
    (data / "t").mkdir(parents=True)
    (data / "d.tar").write_bytes(raw)
    (data / "t" / "big.bin").write_bytes(big)
    tut._Verified(str(data)).add("t/big.bin", str(data / "t" / "big.bin"), hashlib.sha256(big).hexdigest())
    sp = tut.space("fake", str(tmp_path / "p"))
    assert sp["already_bytes"] == len(raw) and sp["unpack_bytes"] == len(small)
    (data / "d.tar").unlink()                                        # the archive to fetch again: the same members left
    assert tut.space("fake", str(tmp_path / "p"))["unpack_bytes"] == len(small)
    (data / "t" / "big.bin").unlink()                                # nothing unpacked: every member
    assert tut.space("fake", str(tmp_path / "p"))["unpack_bytes"] == len(big) + len(small)
