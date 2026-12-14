# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""DownloadCZPortal (czportal.py) without the network: the portal's answers stubbed, files written locally. The plan
(selection, licence refusal, size limit), points -> picks in the tomogram's own frame (subvol_job reads them back at the
annotated voxels), oriented points -> poses, masks -> label volumes, the citation record."""
import json
import os

import numpy as np
import pytest

from celeris import czportal as cz
from celeris import tomojobs
from celeris.project import Project

SHAPE = (20, 24, 28)                                     # z, y, x voxels of the stub tomogram
APIX = 13.48


def _run_detail(rid):
    base = "https://files.example/10000/TS_026"
    return dict(id=rid, name="TS_026", https_prefix=base, voxel_spacings=[13.48],
                tomograms=[dict(id=5, name="TS_026", voxel_spacing=APIX, sizeX=28, sizeY=24, sizeZ=20,
                                httpsMrcFile=f"{base}/Tomograms/100/TS_026.mrc", fileSizeMrc=0, processing="raw",
                                isPortalStandard=True)],
                tiltseries=[], annotations=[
                    dict(id=11, objectName="cytosolic ribosome", objectId="GO:0022626", groundTruthStatus=True,
                         methodType="hybrid", authors=["A B"], annotationPublication="doi:x",
                         files=[dict(shape="Point", format="ndjson", httpsPath=f"{base}/Annotations/ribo.ndjson",
                                     fileSize=0, voxel_spacing=APIX, source="dataset_author")]),
                    dict(id=12, objectName="fatty acid synthase complex", groundTruthStatus=False, methodType="manual",
                         authors=[], files=[dict(shape="OrientedPoint", format="ndjson",
                                                 httpsPath=f"{base}/Annotations/fas.ndjson", fileSize=0,
                                                 voxel_spacing=APIX, source="dataset_author")]),
                    dict(id=13, objectName="membrane", groundTruthStatus=True, methodType="automated", authors=[],
                         files=[dict(shape="SegmentationMask", format="mrc", httpsPath=f"{base}/Annotations/mem.mrc",
                                     fileSize=0, voxel_spacing=APIX, source="portal_standard"),
                                dict(shape="SegmentationMask", format="zarr", httpsPath=f"{base}/mem.zarr",
                                     fileSize=0, voxel_spacing=APIX),
                                dict(shape="Mesh", format="glb", httpsPath=f"{base}/mem.glb", fileSize=0,
                                     voxel_spacing=APIX)])])


RIBO = np.array([[3, 4, 5], [10, 12, 7], [27, 23, 19], [14, 12, 10]], float)          # x y z voxels
R = [[[0, -1, 0], [1, 0, 0], [0, 0, 1]], [[1, 0, 0], [0, 1, 0], [0, 0, 1]]]


@pytest.fixture
def portal(monkeypatch):
    import mrcfile
    monkeypatch.setattr(cz, "dataset", lambda did: dict(id=did, title="S. pombe cells", authors=["X Y"],
                                                         datasetPublications="doi:10.1/a, doi:10.1/b",
                                                         relatedDatabaseEntries="EMPIAR-10988",
                                                         httpsPrefix="https://files.example/10000/"))
    monkeypatch.setattr(cz, "runs", lambda did: [dict(id=241, name="TS_026"), dict(id=242, name="TS_027")])
    monkeypatch.setattr(cz, "run_detail", _run_detail)

    def fetch(url, dest, size=None, stop=None, progress=None):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if url.endswith(".mrc"):
            with mrcfile.new(dest, overwrite=True) as m:
                m.set_data(np.zeros(SHAPE, np.float32) if "Tomograms" in url else np.ones(SHAPE, np.int8))
                m.voxel_size = APIX
        elif "ribo" in url:
            with open(dest, "w", encoding="utf-8") as f:
                for x, y, z in RIBO:
                    f.write(json.dumps(dict(type="point", location=dict(x=x, y=y, z=z))) + "\n")
        else:
            with open(dest, "w", encoding="utf-8") as f:
                for m_ in R:
                    f.write(json.dumps(dict(type="orientedPoint", location=dict(x=5, y=6, z=7),
                                            xyz_rotation_matrix=m_)) + "\n")
        if progress:
            progress(os.path.getsize(dest))
        return dest
    monkeypatch.setattr(cz, "fetch", fetch)
    import urllib.request

    def no_net(*a, **k):
        raise OSError("no network in tests")
    monkeypatch.setattr(urllib.request, "urlopen", no_net)


def test_plan_selection_licence_and_size(portal, monkeypatch):
    p = cz.plan(cz.CZPortalSettings(dataset=10000, annotations="ribosome, membrane"))
    assert p["licence"] == "CC0-1.0" and [r["run"] for r in p["runs"]] == ["TS_026"]
    r = p["runs"][0]
    assert [a["object"] for a in r["points"]] == ["cytosolic ribosome"] and len(r["masks"]) == 1
    assert any("Mesh" in s for s in r["skipped"]) and not any("zarr" in s for s in r["skipped"])
    assert p["citation"]["publications"] == ["doi:10.1/a", "doi:10.1/b"]
    with pytest.raises(cz.PortalError, match="no run"):
        cz.plan(cz.CZPortalSettings(dataset=10000, runs=("TS_999",)))
    gt = cz.plan(cz.CZPortalSettings(dataset=10000, ground_truth_only=True))["runs"][0]
    assert [a["object"] for a in gt["points"]] == ["cytosolic ribosome"]
    monkeypatch.setattr(cz, "licence_of", lambda meta: "CC-BY-NC-4.0")
    with pytest.raises(cz.PortalError, match="not an open licence"):
        cz.plan(cz.CZPortalSettings(dataset=10000))
    assert cz.plan(cz.CZPortalSettings(dataset=10000, accept_licence=True))["licence"] == "CC-BY-NC-4.0"
    assert cz.is_open("CC0 1.0") and cz.is_open("CC-BY-4.0") and not cz.is_open("All rights reserved")


def test_choose_tomogram():
    t = [dict(id=1, voxel_spacing=4.99, httpsMrcFile="a", processing="raw"),
         dict(id=2, voxel_spacing=10.0, httpsMrcFile="b", processing="raw", isPortalStandard=True),
         dict(id=3, voxel_spacing=10.0, httpsMrcFile="c", processing="denoised")]
    assert cz.choose_tomogram(t, 0, "raw")["id"] == 2 and cz.choose_tomogram(t, 5.0, "raw")["id"] == 1
    assert cz.choose_tomogram(t, 0, "denoised")["id"] == 3 and cz.choose_tomogram(t, 0, "filtered") is None


def test_job_picks_land_on_the_annotated_voxels(portal, tmp_path):
    from celeris.subvol_job import _groups
    from celeris.tomo_pick import load_picks, matrices
    P = Project(str(tmp_path / "prj"))
    j = tomojobs.new_job(P, "DownloadCZPortal", {}, dict(dataset=10000, annotations="all"))
    summ = tomojobs.tomo_registry()["DownloadCZPortal"].run(P, j)
    assert summ["tomograms"] == 1 and summ["picks"] == len(RIBO) + len(R) and summ["labels"] == 1
    assert summ["objects"] == {"cytosolic ribosome": 4, "fatty acid synthase complex": 2}
    g, missing, _ = _groups(P, P.job(j), lambda m: None)
    assert missing == 0 and len(g) == 1 and g[0]["shape"] == SHAPE
    c = g[0]["cols"]
    ribo = np.asarray(c["object_code"]) == summ["object_codes"]["cytosolic ribosome"]
    assert np.allclose(g[0]["centres"][ribo], RIBO, atol=1e-5)            # (x y z voxels of the file)
    pk = load_picks(P, P.job(j))[1]
    fas = ~ribo
    M = matrices(np.c_[pk["rot"], pk["tilt"], pk["psi"]][fas])
    assert np.allclose(M, np.array(R), atol=1e-5)
    rec = json.load(open(os.path.join(P.job(j).path, "portal", "TS_026.json"), encoding="utf-8"))
    assert rec["licence"] == "CC0-1.0" and {f["kind"] for f in rec["files"]} == {"tomogram", "points", "mask"}
    lab = json.load(open(P.job(j).find("labels.json"), encoding="utf-8"))
    assert lab[0]["object"] == "membrane" and os.path.isfile(lab[0]["path"])
    with pytest.raises(ValueError, match="dataset is required"):
        tomojobs.new_job(P, "DownloadCZPortal", {}, dict(dataset=0))


def test_remote_names_stay_inside_the_job(portal, monkeypatch, tmp_path):
    """A run named like a path ("../../../X") is one safe folder name inside the job's data folder."""
    def evil(rid):
        d = _run_detail(rid)
        d["name"] = "../../../X"
        return d
    monkeypatch.setattr(cz, "run_detail", evil)
    P = Project(str(tmp_path / "prj"))
    j = tomojobs.new_job(P, "DownloadCZPortal", {}, dict(dataset=10000, annotations="ribosome"))
    tomojobs.tomo_registry()["DownloadCZPortal"].run(P, j)
    root = os.path.realpath(P.job(j).data_path)
    for dp, _, fs in os.walk(str(tmp_path)):
        for f in fs:
            if f.endswith((".mrc", ".ndjson")):
                assert os.path.realpath(os.path.join(dp, f)).startswith(root + os.sep), (dp, f)
    assert cz.safe_name("../../../X") == "X" and cz.safe_name("..") == "item"


def test_alignment_and_offset_mismatch_are_left_out(portal, monkeypatch):
    def other(rid):
        d = _run_detail(rid)
        d["tomograms"][0]["alignmentId"] = 7
        d["annotations"][0]["files"][0]["alignmentId"] = 8          # ribosome points of another alignment
        return d
    monkeypatch.setattr(cz, "run_detail", other)
    r = cz.plan(cz.CZPortalSettings(dataset=10000, annotations="ribosome"))["runs"][0]
    assert not r["points"] and any("another alignment" in x for x in r["skipped"])

    def offset(rid):
        d = _run_detail(rid)
        d["tomograms"][0]["offsetZ"] = 40
        return d
    monkeypatch.setattr(cz, "run_detail", offset)
    r = cz.plan(cz.CZPortalSettings(dataset=10000, annotations="ribosome"))["runs"][0]
    assert not r["points"] and any("offset" in x for x in r["skipped"])


def test_fetch_resume_size_scheme_and_endpoint_fallback(tmp_path, monkeypatch):
    """A local server (http to 127.0.0.1 only): a cut download resumes by Range; a host sending more than the stated
    size is refused and nothing kept; other schemes / hosts over http are refused; the API falls back to the next
    endpoint when one cannot be reached."""
    import http.server
    import threading
    body = bytes(range(256)) * 400

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            start = int(self.headers.get("Range", "bytes=0-")[6:].split("-")[0] or 0)
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(body) - start))
            self.end_headers()
            self.wfile.write(body[start:])

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            out = json.dumps(dict(data=dict(ok=1))).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        dest = str(tmp_path / "d" / "f.bin")
        os.makedirs(os.path.dirname(dest))
        with open(dest + ".part", "wb") as f:
            f.write(body[:1000])                                       # a cut earlier download
        seen = []
        cz.fetch(base + "/f.bin", dest, len(body), progress=seen.append)
        assert open(dest, "rb").read() == body and sum(seen) == len(body) - 1000
        with pytest.raises(cz.PortalError, match="more than"):
            cz.fetch(base + "/g.bin", str(tmp_path / "g.bin"), 100)
        assert not os.path.exists(str(tmp_path / "g.bin.part"))
        with pytest.raises(cz.PortalError, match="only https"):
            cz.fetch("http://example.org/x", str(tmp_path / "x.bin"), 10)
        monkeypatch.setattr(cz.time, "sleep", lambda s: None)
        monkeypatch.setattr(cz, "ENDPOINTS", ("http://127.0.0.1:1/graphql", base + "/graphql"))
        assert cz.query("{ x }") == dict(ok=1)
    finally:
        srv.shutdown()


def test_tilt_angle_files_count_against_max_gb(portal, monkeypatch, tmp_path):
    """A tilt series' angle list (.rawtlt) is fetched with the stop event and the byte budget like every other file,
    and its bytes are in the summary."""
    seen = {}
    fetch0 = cz.fetch

    def with_ts(rid):
        d = _run_detail(rid)
        d["tiltseries"] = [dict(id=9, httpsMrcFile="https://files.example/10000/TS_026/TiltSeries/ts.mrc",
                                fileSizeMrc=0, httpsAngleList="https://files.example/10000/TS_026/TiltSeries/ts.rawtlt",
                                tiltMin=-50, tiltMax=50)]
        return d

    def fetch(url, dest, size=None, stop=None, progress=None):
        seen[os.path.basename(dest)] = (stop is not None, progress is not None)
        return fetch0(url, dest, size, stop, progress)
    monkeypatch.setattr(cz, "run_detail", with_ts)
    monkeypatch.setattr(cz, "fetch", fetch)
    P = Project(str(tmp_path / "prj"))
    j = tomojobs.new_job(P, "DownloadCZPortal", {}, dict(dataset=10000, annotations="none", tiltseries=True))
    summ = tomojobs.tomo_registry()["DownloadCZPortal"].run(P, j)
    assert seen["TS_026.rawtlt"] == (True, True), seen
    on_disk = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(P.job(j).data_path) for f in fs)
    assert summ["bytes"] == on_disk


def test_the_default_reconstruction_rule_is_what_the_help_says():
    """processing raw (the default) considers raw reconstructions only: a portal-standard denoised tomogram is not
    taken, and a run with only a denoised one gets none; the form's help and the guide say so."""
    from celeris import uimeta
    t = [dict(id=1, voxel_spacing=10.0, httpsMrcFile="a", processing="raw"),
         dict(id=2, voxel_spacing=10.0, httpsMrcFile="b", processing="denoised", isPortalStandard=True)]
    s = cz.CZPortalSettings()
    assert cz.choose_tomogram(t, s.voxel_spacing, s.processing)["id"] == 1
    assert cz.choose_tomogram(t[1:], s.voxel_spacing, s.processing) is None
    assert cz.choose_tomogram(t, s.voxel_spacing, "any")["id"] == 2
    f = uimeta.TYPES["DownloadCZPortal"]["fields"]
    assert "only that kind is considered" in f["processing"]["help"]
    assert "among the reconstructions of the kind" in f["voxel_spacing"]["help"]
    guide = open(os.path.join(os.path.dirname(__file__), "..", "docs", "guide-sta.md"), encoding="utf-8").read()
    assert "only reconstructions of the kind named in *Reconstruction*" in guide


def test_a_stopped_download_says_it_fetches_again(portal, monkeypatch, tmp_path):
    """Stop ends the job as cancelled; running it again (Restart in place) moves its files to Trash, so the log and the
    guide say the files are fetched again, not resumed."""
    from celeris import scheduler
    fetch0 = cz.fetch

    def stopped(url, dest, size=None, stop=None, progress=None):
        if "Annotations" in url:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            open(dest + ".part", "wb").write(b"x")                  # a cut transfer
            raise InterruptedError("stopped")
        return fetch0(url, dest, size, stop, progress)
    monkeypatch.setattr(cz, "fetch", stopped)
    P = Project(str(tmp_path / "prj"))
    j = tomojobs.new_job(P, "DownloadCZPortal", {}, dict(dataset=10000, annotations="ribosome"))
    P.set_status(P.job(j), "running")
    lines = []
    summ = cz.run_download(P, P.job(j), log=lines.append)
    assert summ["state"] == "stopped" and P.job(j).status == "cancelled"
    parts = [f for _, _, fs in os.walk(P.job(j).data_path) for f in fs if f.endswith(".part")]
    assert parts
    assert any("fetches the files again" in str(x) for x in lines), lines
    scheduler.queue_rerun(P, P.job(j))
    left = [f for _, _, fs in os.walk(P.job(j).data_path) for f in fs] if os.path.isdir(P.job(j).data_path) else []
    assert not any(f.endswith(".part") for f in left)
    guide = open(os.path.join(os.path.dirname(__file__), "..", "docs", "guide-sta.md"), encoding="utf-8").read()
    assert "A stopped download does not resume" in guide


def test_a_download_without_picks_offers_no_crop(portal, tmp_path):
    """annotations none (or a run with no point annotation): the finished job holds no picks, so Next does not offer
    Crop subtomograms and a crop made on it is refused at make; a download with points still holds them."""
    from celeris import jobinputs
    P = Project(str(tmp_path / "prj"))
    reg = tomojobs.tomo_registry()
    j = tomojobs.new_job(P, "DownloadCZPortal", {}, dict(dataset=10000, annotations="none"))
    reg["DownloadCZPortal"].run(P, j)
    assert "picks" not in jobinputs.holds(P, P.job(j))
    assert not [x for x in jobinputs.suggest_next(P, j) if x["type"] == "TomoCropSubvolumes"]
    with pytest.raises(ValueError, match="holds no picks"):
        tomojobs.new_job(P, "TomoCropSubvolumes", {"picks": j}, {})
    k = tomojobs.new_job(P, "DownloadCZPortal", {}, dict(dataset=10000, annotations="ribosome"))
    assert "picks" in jobinputs.holds(P, P.job(k))                        # (queued: by its settings)
    reg["DownloadCZPortal"].run(P, k)
    assert "picks" in jobinputs.holds(P, P.job(k))
    assert [x for x in jobinputs.suggest_next(P, k) if x["type"] == "TomoCropSubvolumes"]


def test_the_portal_records_are_job_outputs(portal, tmp_path):
    """The citation and per-run records the job writes in portal/ are listed by outputs() and readable by name (the
    Python API's and MCP job_data's reader)."""
    from celeris import jobdata
    P = Project(str(tmp_path / "prj"))
    j = tomojobs.new_job(P, "DownloadCZPortal", {}, dict(dataset=10000, annotations="ribosome"))
    tomojobs.tomo_registry()["DownloadCZPortal"].run(P, j)
    names = {r["name"] for r in jobdata.outputs(P.job(j))}
    assert {"portal/citation.json", "portal/TS_026.json"} <= names, sorted(names)
    assert jobdata.result_path(P.job(j), "portal/citation.json").endswith(os.path.join("portal", "citation.json"))
