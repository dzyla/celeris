# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The tomography tutorial (EMPIAR-10164, tilt series TS_01 and TS_03) and the Learn panel's two routes, with no network:
the dataset's download etiquette (one stream, the PDBj mirror, EBI's web server only for small files, a refusal stops the
download at once, a refused connection is tried a few times within seconds), the chain of ordinary jobs from the built-in workflow, the lessons as data and the SPA / STA choice.

    pytest -q tests/test_sta_tutorial.py
"""
import http.server
import os
import re
import threading
import urllib.parse

import pytest

import celeris.tutorial as tut
from celeris import learn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------------------------------------- the dataset
def test_dataset_entry():
    ds = tut.dataset("hiv")
    assert ds.kind == "sta" and ds.sym == "C6" and ds.empiar == "EMPIAR-10164" and ds.emdb == "4015"
    assert ds.connections == 1                                       # one stream
    names = [f.name for f in ds.files]
    assert len(names) == len(set(names)) == 84
    assert sum(n.startswith("frames/TS_01_") for n in names) == 41 and sum(n.startswith("frames/TS_03_") for n in names) == 41
    assert {n for n in names if n.endswith(".mdoc")} == {"mdoc-files/TS_01.mrc.mdoc", "mdoc-files/TS_03.mrc.mdoc"}
    for f in ds.files:
        assert f.size > 0 and re.fullmatch(r"[0-9a-f]{64}", f.sha256), f.name     # every file checked by its SHA-256
        hosts = [urllib.parse.urlparse(u) for u in f.urls]
        assert hosts[0].scheme == "https" and hosts[0].hostname == "ftp.empiar.pdbj.org"   # the PDBj mirror first
        assert all(h.scheme == "https" for h in hosts)               # no FTP
        if any(h.hostname == "ftp.ebi.ac.uk" for h in hosts):        # EBI's web server: small files only
            assert f.size < 1_000_000, f.name
    assert sum(f.size for f in ds.files) == 37_363_210_333
    assert "Aspera" in ds.note and "Globus" in ds.note
    from celeris import citations
    assert all(k in citations.REFS for k in ds.refs) and "schur2016" in ds.refs
    i = tut.info("hiv")
    assert i["kind"] == "sta" and i["note"] == ds.note and "ftp.ebi.ac.uk" in i["hosts"]
    assert [d["name"] for d in tut.info()] == ["betagal", "t20s", "hiv", "tmv"]
    assert {d["name"]: d["kind"] for d in tut.info()} == {"betagal": "spa", "t20s": "spa", "hiv": "sta", "tmv": "helical"}


def test_movie_names_follow_the_dose_symmetric_order():
    angles = [float(n.rsplit("_", 1)[1][:-4]) for n in (f.name for f in tut.dataset("hiv").files) if n.startswith("frames/TS_01_")]
    assert angles[:5] == [0.0, 3.0, -3.0, -6.0, 6.0] and sorted(angles) == [float(a) for a in range(-60, 61, 3)]


# ------------------------------------------------------------------------------------------------- refusals
class _Refuser(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        srv = self.server
        srv.requests.append(self.path)
        name = self.path.rsplit("/", 1)[-1]
        if name in srv.refuse:
            self.send_error(srv.refuse[name])
            return
        body = srv.files.get(name)
        if body is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def refuser():
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Refuser)
    s.files, s.refuse, s.requests = {}, {}, []
    threading.Thread(target=s.serve_forever, daemon=True).start()
    s.url = f"http://127.0.0.1:{s.server_address[1]}/"
    yield s
    s.shutdown()


def _one(monkeypatch, files, connections=1):
    ds = tut.Dataset(name="fake", title="Fake", source="test", empiar="EMPIAR-0", emdb="0", emdb_note="", sym="C1",
                     sym_note="", params=dict(apix=1.0, kv=300.0, cs_mm=2.7, amp_contrast=0.1, dose_total=30.0),
                     params_source="", files=tuple(files), connections=connections, project_gb=0.0)
    monkeypatch.setitem(tut.DATASETS, "fake", ds)


@pytest.mark.parametrize("code", [403, 429, 503])
def test_a_refusal_stops_at_once(monkeypatch, refuser, tmp_path, code):
    refuser.files["a.bin"] = b"x" * 1000
    refuser.refuse["a.bin"] = code
    _one(monkeypatch, [tut.File("a.bin", (refuser.url + "a.bin", refuser.url + "mirror/a.bin"), 1000, ""),
                       tut.File("b.bin", (refuser.url + "b.bin",), 10, "")])
    with pytest.raises(tut.DownloadError, match="refused"):
        tut.download("fake", str(tmp_path))
    assert refuser.requests == ["/a.bin"]                            # asked once: no retry, no second host, no next file
    st = tut.status(str(tmp_path))
    assert st["state"] == "failed" and "refused" in st["error"] and "kept" in st["error"]


def test_a_refused_connection_gives_up_within_seconds(monkeypatch, tmp_path):
    """A connection refused at the TCP level is tried REFUSED_TRIES times with short waits (a busy web server refuses
    some connections), then the next host or the error: a dead host holds the tutorial for seconds, not minutes."""
    import time
    calls = []
    orig = tut._read_http

    def counting(url, offset, size, stop):
        calls.append(url)
        return orig(url, offset, size, stop)
    monkeypatch.setattr(tut, "_read_http", counting)
    _one(monkeypatch, [tut.File("m.bin", ("http://127.0.0.1:9/m.bin",), 100, "")])
    t0 = time.monotonic()
    with pytest.raises(tut.DownloadError, match="refused"):
        tut.download("fake", str(tmp_path))
    assert len(calls) == tut.REFUSED_TRIES and time.monotonic() - t0 < 15


def test_a_missing_file_goes_to_the_next_host(monkeypatch, refuser, tmp_path):
    body = os.urandom(2000)
    refuser.files["c.bin"] = body
    import hashlib
    _one(monkeypatch, [tut.File("c.bin", (refuser.url + "gone/nothere.bin", refuser.url + "c.bin"), len(body),
                                hashlib.sha256(body).hexdigest())])
    # the first url names another file: a 404 there, then the second host
    tut.download("fake", str(tmp_path))
    assert refuser.requests == ["/gone/nothere.bin", "/c.bin"]
    assert (tmp_path / tut.DATA / "c.bin").read_bytes() == body


def test_one_download_per_data_folder(monkeypatch, refuser, tmp_path):
    refuser.files["a.bin"] = b"y" * 100
    _one(monkeypatch, [tut.File("a.bin", (refuser.url + "a.bin",), 100, "")])
    data = tmp_path / tut.DATA
    data.mkdir()
    held = tut._lock(str(data))                                      # another process holds the folder
    assert held is not None and tut._busy(str(data)) is True
    with pytest.raises(tut.DownloadError, match="another process"):
        tut.download("fake", str(tmp_path))
    assert refuser.requests == []
    held.close()
    assert tut._busy(str(data)) is False
    tut.download("fake", str(tmp_path))
    assert (data / "a.bin").read_bytes() == b"y" * 100


def test_a_refusal_wins_over_the_other_files_stop(monkeypatch, refuser, tmp_path):
    """Several connections: the refused file's message is the state, not the others' Stopped."""
    import time
    for n in ("a.bin", "b.bin", "c.bin"):
        refuser.files[n] = b"z" * 50
    refuser.refuse["c.bin"] = 403
    orig = tut._read_http

    def slow(url, offset, size, stop):
        if not url.endswith("c.bin"):
            time.sleep(0.5)
            if stop.is_set():
                raise tut.Stopped()
        return orig(url, offset, size, stop)
    monkeypatch.setattr(tut, "_read_http", slow)
    _one(monkeypatch, [tut.File(n, (refuser.url + n,), 50, "") for n in ("a.bin", "b.bin", "c.bin")], connections=3)
    with pytest.raises(tut.DownloadError, match="refused"):
        tut.download("fake", str(tmp_path))
    assert tut.status(str(tmp_path))["state"] == "failed"


def test_no_redirect_to_another_host():
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", "http://localhost:9/elsewhere.bin")
            self.end_headers()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(tut.DownloadError, match="redirects"):
            tut._read_http(f"http://127.0.0.1:{srv.server_address[1]}/x.bin", 0, 10, threading.Event())
    finally:
        srv.shutdown()


# ------------------------------------------------------------------------------------------------- the chain
ANG = [0.0, 3.0, -3.0]


def _fake_data(data):
    for ts in ("TS_01", "TS_03"):
        os.makedirs(os.path.join(data, "mdoc-files"), exist_ok=True)
        os.makedirs(os.path.join(data, "frames"), exist_ok=True)
        lines = ["PixelSpacing = 5.4", f"ImageFile = {ts}.mrc", "", "[T = SerialEM: test]", "",
                 "[T =     Tilt axis angle = 85.3, binning = 4  spot = 8  camera = 2]", ""]
        for z, a in enumerate(ANG):
            lines += [f"[ZValue = {z}]", f"TiltAngle = {a + 0.001}", "ExposureDose = 0", "TargetDefocus = -4",
                      f"SubFramePath = D:\\DATA\\x\\frames\\{ts}_{z:03d}_{a:.1f}.mrc", "NumSubFrames = 8",
                      f"DateTime = 30-Nov-15  15:{21 + z:02d}:00", ""]
            open(os.path.join(data, "frames", f"{ts}_{z:03d}_{a:.1f}.mrc"), "wb").close()
        with open(os.path.join(data, "mdoc-files", f"{ts}.mrc.mdoc"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))


def test_chain_is_the_built_in_workflow_as_ordinary_jobs(tmp_path):
    from celeris import jobs, jobworkflows, moviejobs
    from celeris.project import Project
    root, data = str(tmp_path / "p"), str(tmp_path / "d")
    _fake_data(data)
    Project(root)
    tut.write_state(root, dict(dataset="hiv", data_dir=data, chain={}))
    st = tut.build_chain(root, "hiv")
    wf = jobworkflows.builtin(tut.STA_WORKFLOW)["jobs"]
    assert list(st["chain"]) == [w["key"] for w in wf]
    prj = Project(root)
    js = {k: prj.job(v) for k, v in st["chain"].items()}
    assert [js[w["key"]].type for w in wf] == [w["type"] for w in wf]
    assert [js[k].type for k in ("import", "motion", "align", "tomograms", "pick", "extract6", "denovo", "refine2")] == \
        ["TomoImport", "TomoMotionCtf", "TomoAlign", "TomoReconstruct", "TomoPick", "TomoExtract", "TomoRefine3D", "TomoRefine3D"]
    assert set(j.type for j in js.values()) <= set(jobs.registry()) | set(moviejobs.movie_registry())   # no tutorial job type
    from celeris.pickjobs import PICK_JOB_TYPES
    assert js["pick"].type in PICK_JOB_TYPES
    ds = tut.dataset("hiv")
    p = js["import"].params
    assert p["mdoc"] == os.path.join(data, "mdoc-files") and p["frames"] == os.path.join(data, "frames")
    assert p["dose_per_tilt"] == 3.0 and p["apix"] == 0.675 and p["hand"] == -1 and p["kv"] == 300.0
    assert list(p["names"]) == ["TS_01", "TS_03"]                  # only the series of the manifest, whatever else is there
    assert js["motion"].params["bin"] == 2.0
    assert js["tomograms"].params["apix"] == 10.0 and js["tomograms"].params["ctf"] == "deconv"
    assert js["pick"].params["mode"] == "spheres"
    assert (js["pick"].params["radius_min_a"], js["pick"].params["radius_max_a"]) == (300.0, 650.0)
    # the symmetry is the stated one in every refinement; nothing detects it
    refs = [k for k, j in js.items() if j.type == "TomoRefine3D"]
    assert refs == ["denovo", "refine2", "refine1", "final"] and all(js[k].params["sym"] == ds.sym == "C6" for k in refs)
    assert js["denovo"].params["global_iters"] == 5 and js["denovo"].params["diameter_a"] == 500.0
    assert js["denovo"].params["duplicate_distance_a"] == 30.0                # not 0.15 x 500 A: a lattice neighbour
    assert js["refine2"].params["diameter_a"] == js["refine1"].params["diameter_a"] == js["final"].params["diameter_a"] == 230.0
    assert js["final"].params["drop_frac"] == 0.2 and js["polish2"].params["max_grid"] == 2
    assert [js[k].params["bin"] for k in ("extract6", "extract2", "extract1", "extract1b")] == [6.0, 2.0, 1.0, 1.0]
    assert js["extract1b"].params["crop"] == 224
    # the edges of the workflow
    assert js["denovo"].params["stacks"] == int(js["extract6"].name[:3])
    assert js["refine2"].params["reference"] == int(js["denovo"].name[:3])
    assert js["extract1"].params["tilts"] == int(js["polish1"].name[:3])
    assert all(js[k].status == "queued" for k in st["chain"] if k != "import")
    n = len(prj.jobs())
    tut.build_chain(root, "hiv")                                     # again: nothing new
    assert len(Project(root).jobs()) == n


# ------------------------------------------------------------------------------------------------- the lessons
def _anchors(name):
    from celeris import mdpage
    with open(os.path.join(ROOT, "docs", name + ".md"), encoding="utf-8") as f:
        return {mdpage._slug(mdpage._inline(h)) for h in re.findall(r"^#{1,4}\s+(.*)$", f.read(), re.M)}


def test_sta_lessons_are_valid_data():
    from celeris import jobs, jobworkflows, moviejobs
    known = set(jobs.registry()) | set(moviejobs.movie_registry())
    stages = {w["key"] for w in jobworkflows.builtin(tut.STA_WORKFLOW)["jobs"]}
    tg, sg = _anchors("guide-tutorial"), _anchors("guide-sta")
    ss = learn.steps_for("hiv")
    assert ss[0]["id"] == "data" and ss[-1]["id"] == "next" and len({s["id"] for s in ss}) == len(ss)
    covered = set()
    for s in ss:
        assert s["title"] and s["does"]
        assert not s["type"] or s["type"] in known, s["id"]
        for st in (s.get("stages") or ([s["stage"]] if s["stage"] else [])):
            assert st in stages, (s["id"], st)
            covered.add(st)
        if s["type"]:                                                # a job's lesson: what to look at, good and bad
            assert s.get("look") and s.get("good") and s.get("bad"), s["id"]
        assert s["guide"].startswith("/docs/guide-tutorial#") and s["guide"].split("#")[1] in tg, s["guide"]
        if s.get("ref"):
            assert s["ref"].startswith("/docs/guide-sta#") and s["ref"].split("#")[1] in sg, s["ref"]
    assert covered == stages                                         # every job of the route has its lesson
    assert any(s.get("pitfalls") for s in ss) and any(s.get("practice") for s in ss) and any(s.get("back") for s in ss)
    assert next(s for s in ss if s["id"] == "compare")["try"]["form"]["params"]["emdb_id"] == "4015"
    assert all(s.get("measured") for s in ss if s["id"] in learn.MEASURED["hiv"]) and learn.MEASURED["hiv"]
    plain = learn.steps_for("", "sta")                               # another project's STA route: no tutorial numbers
    assert plain[0]["id"] == "tour" and not any(s.get("measured") or s["id"] in ("data", "compare") for s in plain)


def test_mode_of():
    assert learn.mode_of("hiv") == "sta" and learn.mode_of("betagal") == "spa" and learn.mode_of("t20s", "sta") == "spa"
    assert learn.mode_of("", "sta") == "sta" and learn.mode_of("", "") == "spa" and learn.mode_of("", "x") == "spa"
    assert [s["id"] for s in learn.steps_for("", "")] == [s["id"] for s in learn.steps_for("", "spa")]


def test_learn_endpoints_mode_choice(tmp_path):
    from fastapi.testclient import TestClient
    from celeris.project import Project
    from celeris.webapp import create
    root = str(tmp_path / "plain")
    Project(root)
    c = TestClient(create(str(tmp_path / "web"), project_dir=root), follow_redirects=False)
    r = c.get("/api/project/learn").json()
    assert r["mode"] == "" and r["modes"] == ["spa", "sta", "helical"]          # not chosen yet: the panel asks
    assert c.post("/api/project/learn", json=dict(on=True)).status_code == 200
    assert c.get("/api/project/learn").json()["steps"][0]["id"] == "tour"
    assert c.post("/api/project/learn", json=dict(mode="cryo")).status_code == 400
    assert c.post("/api/project/learn", json=dict(mode="sta")).status_code == 200
    r = c.get("/api/project/learn").json()
    assert r["mode"] == "sta" and learn.load(root)["mode"] == "sta"
    assert [s["id"] for s in r["steps"]] == [s["id"] for s in learn.steps_for("", "sta")]
    assert c.post("/api/project/learn", json=dict(mode="spa")).status_code == 200
    assert c.get("/api/project/learn").json()["steps"][1]["type"] == "Import"
    # a tutorial project: its dataset's route, whatever learn.json says
    troot = str(tmp_path / "tut")
    Project(troot)
    tut.write_state(troot, dict(dataset="hiv", data_dir=str(tmp_path / "d"), chain={}))
    learn.save(troot, dict(on=True, mode="spa"))
    c2 = TestClient(create(str(tmp_path / "web2"), project_dir=troot), follow_redirects=False)
    r = c2.get("/api/project/learn").json()
    assert r["mode"] == "sta" and r["steps"][0]["id"] == "data" and r["tutorial"]["kind"] == "sta"
    d = c2.get("/api/tutorials").json()["datasets"]
    assert {x["name"]: x["kind"] for x in d} == {"betagal": "spa", "t20s": "spa", "hiv": "sta", "tmv": "helical"}


def test_panel_and_page_offer_the_choice():
    """web/learn.js: the Tutorials page and the panel offer both routes; lessons are matched by the route's stage."""
    with open(os.path.join(ROOT, "celeris", "web", "learn.js"), encoding="utf-8") as f:
        js = f.read()
    assert "Single particle (SPA)" in js and "Tomography / subtomogram averaging (STA)" in js
    assert "data-kind" in js and "data-mode" in js and "lessonFor" in js and "stagesOf" in js
    assert "/api/project/learn" in js and "fetch(" not in js        # page fetches go through api()
    assert "localStorage" in js and "try {" in js


def test_guides_link_the_sta_tutorial():
    with open(os.path.join(ROOT, "docs", "guide-tutorial.md"), encoding="utf-8") as f:
        md = f.read()
    assert "(guide-sta.md)" in md and "EMPIAR-10164" in md and "PDBj" in md and "Aspera" in md
