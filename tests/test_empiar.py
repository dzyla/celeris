# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Download from EMPIAR (celeris/empiar.py) with no network: a local HTTP server stands in for EBI's public folder (index
pages as Apache writes them, ranges, ETags, HEAD), the EMPIAR / EMDB APIs, and tests/fake_aspera/ascp.py for the user's
ascp. Listing and selection (folders, patterns, first N movies), segments, resume after a stop (only the rest is
fetched), a host ignoring ranges, a changed file, published checksums (good and bad), FTP after https fails, aspera
(the command, a dropped session resumed, a missing ascp / key refused), the disk check, the job end to end (summary
metadata, manifest, Import next, MotionCtf values "from EMPIAR"), Stop and Resume of a real job process. CPU, ~20 s.

    pytest -q tests/test_empiar.py
"""
import contextlib
import email.utils
import hashlib
import http.client
import http.server
import json
import os
import stat
import sys
import threading
import time
import urllib.parse

import pytest

from celeris import empiar as emp
from celeris import jobinputs, jobs, scheduler
from celeris.project import Project

HANG_S = 600.0     # a hang guard: the waits below return as soon as the download / thread / job process gets there
EID = "10204"
INFO = {f"EMPIAR-{EID}": {
    "title": "A fake beta-galactosidase entry", "entry_doi": "10.6019/EMPIAR-10204", "dataset_size": "5 MB",
    "release_date": "2018-08-15", "authors": [{"author": {"name": "Kato T"}}], "cross_references": ["EMD-6840"],
    "citation": [{"doi": None}], "experiment_type": "EMDB",
    "imagesets": [{"name": "Unaligned multi-frame micrographs", "directory": "data", "category": "micrographs - multiframe",
                   "data_format": "TIFF", "num_images_or_tilt_series": 4, "frames_per_image": 49, "pixel_width": 0.885,
                   "details": "gain beside the movies"}]}}
EMDB = {"admin": {"title": "beta-galactosidase"},
        "crossreferences": {"pdb_list": {"pdb_reference": [{"pdb_id": "6cvm"}]}},
        "structure_determination_list": {"structure_determination": [{"microscopy_list": {"microscopy": [{
            "acceleration_voltage": {"units": "kV", "valueOf_": 200}, "nominal_cs": {"units": "mm", "valueOf_": 1.4},
            "microscope": "JEOL CRYO ARM 200",
            "image_recording_list": {"image_recording": [{"average_electron_dose_per_image": {"valueOf_": 70.0},
                                                          "film_or_detector_model": {"valueOf_": "GATAN K2 IS"}}]}}]}}]}}

# a row of EBI's real index page (https://ftp.ebi.ac.uk/empiar/world_availability/10204/data/, 2026-11)
EBI_ROWS = '''<table>
<tr><th valign="top"><img src="/icons/blank.gif" alt="[ICO]"></th><th><a href="?C=N;O=D">Name</a></th><th><a href="?C=M;O=A">Last modified</a></th><th><a href="?C=S;O=A">Size</a></th><th><a href="?C=D;O=A">Description</a></th></tr>
<tr><td valign="top"><img src="/icons/back.gif" alt="[PARENTDIR]"></td><td><a href="/empiar/world_availability/10204/">Parent Directory</a></td><td>&nbsp;</td><td align="right">  - </td><td>&nbsp;</td></tr>
<tr><td valign="top"><img src="/icons/image2.gif" alt="[IMG]"></td><td><a href="20170630_3_00998_frameImage.tif">20170630_3_00998_frameImage.tif</a></td><td align="right">2019-07-09 09:12  </td><td align="right">255M</td><td>&nbsp;</td></tr>
<tr><td valign="top"><img src="/icons/unknown.gif" alt="[   ]"></td><td><a href="K2-gain170629.mrc">K2-gain170629.mrc</a></td><td align="right">2019-07-09 09:12  </td><td align="right"> 54M</td><td>&nbsp;</td></tr>
<tr><td valign="top"><img src="/icons/folder.gif" alt="[DIR]"></td><td><a href="sub%20dir/">sub dir/</a></td><td align="right">2019-09-19 16:07  </td><td align="right">  - </td><td>&nbsp;</td></tr>
<tr><td valign="top"><img src="/icons/text.gif" alt="[TXT]"></td><td><a href="10204.xml">10204.xml</a></td><td align="right">2025-04-22 15:43  </td><td align="right">4.3K</td><td>&nbsp;</td></tr>
   <tr><th colspan="5"><hr></th></tr>
</table>'''


def _human(n):
    """Apache's rounded sizes ("54M", "4.3K")."""
    for u in ("", "K", "M", "G"):
        if n < 1024 or u == "G":
            return f"{n:.1f}{u}" if u and n < 10 else f"{n:.0f}{u}"
        n /= 1024


class _H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_HEAD(self):
        self._serve(head=True)

    def do_GET(self):
        self._serve()

    def _serve(self, head=False):
        srv = self.server
        path = urllib.parse.unquote(urllib.parse.urlparse(self.path).path)
        srv.requests.append((self.command, path, self.headers.get("Range")))
        if path.startswith("/api/") or path.startswith("/emdb/"):
            d = srv.json.get(path)
            if d is None:
                return self.send_error(404)
            b = json.dumps(d).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            return None if head else self.wfile.write(b)
        local = os.path.join(srv.root, *path[len("/empiar/"):].split("/")) if path.startswith("/empiar/") else ""
        if not local or not os.path.exists(local) or path.strip("/").split("/", 2)[-1] in srv.gone:
            return self.send_error(404)                # (srv.gone: listed in its folder, 404 itself)
        if os.path.isdir(local):
            rows = "".join(
                f'<tr><td valign="top"><img src="/icons/x.gif" alt="[ ]"></td><td><a href="{urllib.parse.quote(n)}{"/" if os.path.isdir(os.path.join(local, n)) else ""}">{n}</a></td>'
                f'<td align="right">2019-07-09 09:12  </td><td align="right">{"  - " if os.path.isdir(os.path.join(local, n)) else _human(os.path.getsize(os.path.join(local, n)))}</td><td>&nbsp;</td></tr>\n'
                for n in sorted(os.listdir(local)))
            b = f'<html><body><table><tr><td><a href="/empiar/">Parent Directory</a></td><td></td><td>-</td></tr>\n{rows}</table></body></html>'.encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            return None if head else self.wfile.write(b)
        rel = os.path.relpath(local, srv.root).replace(os.sep, "/")
        if srv.fail.get(rel, 0) > 0 and not head:
            srv.fail[rel] -= 1
            return self.send_error(503)
        body = open(local, "rb").read()
        etag = f'"{len(body)}-{int(os.path.getmtime(local) * 1e6)}"'
        lastmod = email.utils.formatdate(os.path.getmtime(local), usegmt=True)
        validator = lastmod if srv.lastmod else etag     # (srv.lastmod: a weak ETag; Last-Modified names the copy)
        if srv.lastmod:
            etag = "W/" + etag
        rng, start, end = self.headers.get("Range"), 0, len(body)
        partial = bool(rng) and srv.ranges and self.headers.get("If-Range", validator) == validator
        if partial:
            a, b_ = rng.split("=")[1].split("-")
            start, end = int(a), (int(b_) + 1 if b_ else len(body))
        self.send_response(206 if partial else 200)
        self.send_header("Content-Length", str(end - start))
        self.send_header("ETag", etag)
        if srv.lastmod:
            self.send_header("Last-Modified", lastmod)
        self.send_header("Accept-Ranges", "bytes")
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end - 1}/{len(body)}")
        self.end_headers()
        if head:
            return None
        try:
            for p in range(start, end, 16384):
                if srv.cut and srv.served >= srv.cut:
                    return None                       # the connection drops
                chunk = body[p:min(p + 16384, end)]
                self.wfile.write(chunk)
                srv.served += len(chunk)
                if srv.delay:
                    time.sleep(srv.delay)
        except (BrokenPipeError, ConnectionResetError):
            pass


SOCKET_SLACK = 256 << 10   # (the test server counts what it writes into a connection: a range the client closes at its
                           # segment's end or splits keeps up to a socket buffer it never reads - larger on macOS,
                           # 13-53 KB over on GitHub's runner; a whole file fetched again is far above)


@pytest.fixture
def server(tmp_path, monkeypatch):
    root = tmp_path / "ebi"
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
    s.daemon_threads = True
    s.root, s.requests, s.served, s.ranges, s.fail, s.delay, s.cut = str(root), [], 0, True, {}, 0.0, 0
    s.lastmod = False
    s.json = {f"/api/entry/{EID}/": INFO, "/emdb/EMD-6840": EMDB}
    threading.Thread(target=s.serve_forever, daemon=True).start()
    s.url = f"http://127.0.0.1:{s.server_address[1]}/"
    monkeypatch.setenv("CELERIS_EMPIAR_HTTP", s.url + "empiar")
    monkeypatch.setenv("CELERIS_EMPIAR_API", s.url + "api/entry")
    monkeypatch.setenv("CELERIS_EMDB_API", s.url + "emdb")
    monkeypatch.setenv("CELERIS_EMPIAR_FTP", "ftp://127.0.0.1:1/none")
    monkeypatch.setattr(emp, "SEG_MIN", 64 << 10)
    monkeypatch.setattr(emp, "PUBLISH_S", 0.1)
    monkeypatch.setattr(emp, "LIST_WAIT_S", 0.01)
    monkeypatch.setattr(emp, "SETTLE_S", 0.5)                      # (a downloaded file's check waits this long)
    monkeypatch.setattr(emp, "LOCK_CONFIRM_S", 0.02)
    s.body, s.gone = {}, set()

    def put(rel, data):
        p = root / EID / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        s.body[rel] = data
    s.put = put
    yield s
    s.shutdown()


def _entry(server, n_movies=4, size=400_000):
    """data/ with movies (each with an .xml beside it), a gain reference and a sub-folder; an md5 file at the root."""
    for k in range(n_movies):
        server.put(f"data/m{k:03d}.tif", os.urandom(size))
        server.put(f"data/m{k:03d}.xml", b"<xml>%d</xml>" % k)
    server.put("data/K2-gain170629.mrc", os.urandom(50_000))
    server.put("data/extra/notes.txt", b"notes")
    server.put(f"{EID}.xml", b"<entry/>")
    lines = "".join(f"{hashlib.md5(b).hexdigest()}  ./{r}\n" for r, b in server.body.items() if r.startswith("data/"))
    server.put("md5sum.txt", lines.encode())


def _mrc_bytes(n=64, seed=0):
    """A small valid MRC file (image files without a published checksum are read through: decode_check)."""
    import tempfile

    import mrcfile
    import numpy as np
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.mrc")
        with mrcfile.new(p) as m:
            m.set_data(np.random.default_rng(seed).normal(size=(n, n)).astype(np.float32))
        with open(p, "rb") as f:
            return f.read()


def _settings(**k):
    return emp.DownloadEMPIARSettings(**{"entry": EID, **k})


def _select(**k):
    return emp.select(EID, k.get("files", ()), k.get("exclude", ()), k.get("first_n", 0))


# --------------------------------------------------------------------------------------------- listing, selection
def test_entry_ids_and_index_parsing():
    assert emp.entry_id("EMPIAR-10204") == emp.entry_id(" empiar 10204 ") == emp.entry_id(10204) == "10204"
    with pytest.raises(ValueError):
        emp.entry_id("EMD-6840")
    rows = {n: (d, s, a) for n, d, s, a in emp._parse_index(EBI_ROWS)}
    assert set(rows) == {"20170630_3_00998_frameImage.tif", "K2-gain170629.mrc", "sub dir", "10204.xml"}
    assert rows["K2-gain170629.mrc"] == (False, 54 << 20, True) and rows["sub dir"][0] is True
    assert rows["10204.xml"][1] == int(4.3 * 1024)
    # names that decode to a parent or the folder itself are not listed ("%2e%2e/" passed the ".." test before decoding)
    evil = ('<a href="%2e%2e/">x</a></td><td>-</td></tr><a href="./">y</a></td><td>-</td></tr>'
            '<a href="a%5c..%5cb">z</a></td><td>1K</td></tr><a href="ok.tif">ok</a></td><td>1K</td></tr></table>')
    assert [n for n, *_ in emp._parse_index(evil)] == ["ok.tif"]


def test_file_outside_the_folder_refused(tmp_path):
    it = emp.Item(path="../outside.tif", is_dir=False, size=10, approx=False)
    with pytest.raises(ValueError, match="outside the download folder"):
        emp._File(it, str(tmp_path / "dest"), "10204")


def test_settings_fetch_nothing(monkeypatch, tmp_path):
    """Making the job (settings checked, destination resolved) touches no network: only running it does."""
    import urllib.request

    def boom(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    p = _project(tmp_path)
    j = jobs.new_job(p, "DownloadEMPIAR", {}, dict(entry="EMPIAR-10204", dest=str(tmp_path / "elsewhere")))
    assert j.params["entry"] == "EMPIAR-10204" and j.params["dest_path"] == str(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="method"):
        jobs.new_job(p, "DownloadEMPIAR", {}, dict(entry="10204", method="scp"))


def test_a_queued_jobs_new_dest_is_where_it_downloads(monkeypatch, tmp_path):
    """dest changed on a queued job (scheduler.change_settings) was stored, but dest_path - what the run reads and the
    space check measures - stayed the folder resolved at make: the files went to the old disk. The edit resolves it
    again (and refuses a folder that cannot be written)."""
    from celeris import scheduler
    p = _project(tmp_path)
    j = jobs.new_job(p, "DownloadEMPIAR", {}, dict(entry="10204", dest=str(tmp_path / "disk-a")))
    p.set_status(j, "queued")                        # (never started: no queue runs in this test)
    assert p.job(j.id).params["dest_path"] == str(tmp_path / "disk-a")
    scheduler.change_settings(p, j.id, {"dest": str(tmp_path / "disk-b")})
    j = p.job(j.id)
    assert j.params["dest"] == j.params["dest_path"] == str(tmp_path / "disk-b")


def test_metadata(server):
    i = emp.entry_info("EMPIAR-10204")
    assert i["title"].startswith("A fake") and i["emdb"] == ["EMD-6840"] and i["pdb"] == ["6CVM"]
    v = i["values"]
    assert v["apix"]["value"] == 0.885 and "image set" in v["apix"]["source"]
    assert v["kv"]["value"] == 200 and v["cs_mm"]["value"] == 1.4 and v["dose_total"]["value"] == 70.0
    assert "EMD-6840" in v["kv"]["source"] and i["detector"] == "GATAN K2 IS" and i["frames"] == 49
    assert "sym" not in v and not any("diameter" in k or "sym" in k for k in i)     # never symmetry or size


def test_selection(server):
    _entry(server)
    a = _select(files=["data"])
    paths = [i.path for i in a["files"]]
    assert "data/extra/notes.txt" in paths and "md5sum.txt" in paths and f"{EID}.xml" not in paths
    assert a["movies"] == 4 and all(i.approx for i in a["files"] if i.size and i.size >= 1024)
    b = _select(files=["data/*.tif"], first_n=2)
    assert [i.path for i in b["files"] if i.path.endswith(".tif")] == ["data/m000.tif", "data/m001.tif"]
    c = _select(files=["data"], first_n=1, exclude=["*.txt"])
    cp = {i.path for i in c["files"]}
    assert {"data/m000.tif", "data/m000.xml", "data/K2-gain170629.mrc"} <= cp
    assert "data/m001.xml" not in cp and "data/m001.tif" not in cp and "data/extra/notes.txt" not in cp
    assert "md5sum.txt" in cp                                       # (the checksums always come)
    whole = _select()
    assert f"{EID}.xml" in {i.path for i in whole["files"]}
    assert emp.listing(EID, "data")["items"][0]["dir"]               # folders first


def test_a_file_without_extension_lists_only_its_folder(server):
    """A file named without an extension (EMPIAR-10045's data/ribosomes/NOTES) looks like a folder; its 404 used to
    send the selection to walk the parent's whole tree. Now the parent folder alone is listed for it, other folders
    named with it are walked as before."""
    _entry(server)
    server.put("data/NOTES", b"read me")
    for k in range(3):
        server.put(f"data/deep{k}/sub/x{k}.mrc", b"x")
    server.requests.clear()
    a = _select(files=["data/NOTES", "data/extra"])
    paths = {i.path for i in a["files"]}
    assert {"data/NOTES", "data/extra/notes.txt"} <= paths
    assert not any(p.startswith("data/deep") or p.endswith(".tif") for p in paths)
    listed = {p for c, p, _ in server.requests if c == "GET" and p.endswith("/")}
    assert not any("/deep" in p for p in listed), listed


def test_a_missing_folder_below_a_requested_one_is_an_error(server):
    """A folder listed inside a requested one that answers 404 (data/run2/) made the fallback for a file without
    an extension take `data` for a file and replace its walk with the entry root's files - the requested folder left
    out without a word. A missing descendant is an error again (as before that fallback); a requested name that is
    neither a folder nor a file in its parent's listing is one too."""
    _entry(server)
    server.put("data/run1/a.mrc", b"a")
    server.put("data/run2/b.mrc", b"b")
    server.put("data/NOTES", b"read me")
    server.gone.add("data/run2")
    with pytest.raises(FileNotFoundError, match="run2"):
        _select(files=["data", "md5sum.txt"])
    with pytest.raises(FileNotFoundError):
        _select(files=["data/nothing_here"])
    paths = {i.path for i in _select(files=["data/NOTES", "data/run1"])["files"]}
    assert {"data/NOTES", "data/run1/a.mrc"} <= paths and not any(p.startswith("data/run2") for p in paths)
    paths = {i.path for i in _select(files=["data/missing/*.mrc", "data/run1"])["files"]}    # (a pattern
    assert "data/run1/a.mrc" in paths and not any(p.startswith("data/run2") for p in paths)  # under no folder: none)


# --------------------------------------------------------------------------------------------- https
def _run(server, dest, **k):
    sel = _select(**{x: k.pop(x) for x in ("files", "exclude", "first_n") if x in k})
    stop = k.pop("stop", None)
    pubs = []
    r = emp.download(EID, sel["files"], str(dest), _settings(**k), stop=stop, publish=pubs.append, log=lambda *a: None)
    return r, pubs


def test_download_segments_and_checksums(server, tmp_path):
    _entry(server, n_movies=3, size=300_000)
    r, pubs = _run(server, tmp_path / "d", files=["data"], connections=4)
    assert not r["errors"] and r["progress"]["state"] == "done"
    for rel, body in server.body.items():
        if rel.startswith("data/"):
            assert (tmp_path / "d" / rel).read_bytes() == body, rel
    assert not list((tmp_path / "d").rglob("*.part*"))
    by = {f["path"]: f for f in r["files"]}
    assert by["data/m000.tif"]["check"] == "md5" and by["data/m000.tif"]["md5"] == hashlib.md5(server.body["data/m000.tif"]).hexdigest()
    ranges = [h for m, p, h in server.requests if p.endswith("m000.tif") and m == "GET"]
    assert len(ranges) >= 2 and all(h for h in ranges)               # cut into segments fetched together
    assert r["progress"]["bytes_done"] == sum(len(b) for k, b in server.body.items() if k.startswith("data/") or k == "md5sum.txt")
    # again: everything checked, nothing fetched
    n = server.served
    r2, _ = _run(server, tmp_path / "d", files=["data"])
    assert server.served == n and len(r2["files"]) == len(r["files"]) and not r2["errors"]


def test_bad_checksum_is_removed_and_named(server, tmp_path):
    _entry(server, n_movies=1, size=200_000)
    lines = server.body["md5sum.txt"].decode().replace(hashlib.md5(server.body["data/m000.tif"]).hexdigest(), "0" * 32)
    server.put("md5sum.txt", lines.encode())
    r, _ = _run(server, tmp_path / "d", files=["data/*.tif"])
    assert len(r["errors"]) == 1 and "md5 does not match" in r["errors"][0]
    assert not (tmp_path / "d" / "data" / "m000.tif").exists() and not (tmp_path / "d" / "data" / "m000.tif.part").exists()


def test_checksums_of_files_with_one_name_in_two_folders(server, tmp_path):
    """A checksum file in data/ that lists its paths from the entry's folder (data/a/gain.mrc), two files of one name:
    each is checked against its own line. The name alone matched data/a's checksum to data/b/gain.mrc too, which was
    then removed as damaged and failed again on every resume."""
    sums = emp.parse_checksums("1" * 32 + "  data/a/gain.mrc\n" + "2" * 32 + "  data/b/gain.mrc\n", "data")
    assert emp.published(sums, "data/a/gain.mrc") == ("md5", "1" * 32)
    assert emp.published(sums, "data/b/gain.mrc") == ("md5", "2" * 32)
    assert emp.published(sums, "data/c/gain.mrc") is None                 # ambiguous by name: no checksum, not a wrong one
    one = emp.parse_checksums("3" * 32 + "  gain.mrc\n", "data/x")
    assert emp.published(one, "data/x/gain.mrc") == ("md5", "3" * 32) and emp.published(one, "elsewhere/gain.mrc")
    assert emp.published(emp.parse_checksums("4" * 32 + "  ./data/q.tif\n"), "data/q.tif") == ("md5", "4" * 32)
    # end to end: both files fetched and checked by md5
    a, b = os.urandom(70_000), os.urandom(70_000)
    server.put("data/a/gain.mrc", a)
    server.put("data/b/gain.mrc", b)
    server.put("data/md5sum.txt", "".join(f"{hashlib.md5(x).hexdigest()}  data/{n}/gain.mrc\n"
                                          for n, x in (("a", a), ("b", b))).encode())
    r, _ = _run(server, tmp_path / "d", files=["data"])
    assert not r["errors"], r["errors"]
    by = {f["path"]: f for f in r["files"]}
    assert by["data/b/gain.mrc"]["check"] == "md5" and by["data/b/gain.mrc"]["md5"] == hashlib.md5(b).hexdigest()
    assert (tmp_path / "d" / "data" / "b" / "gain.mrc").read_bytes() == b


def test_stop_and_resume_fetches_only_the_rest(server, tmp_path):
    _entry(server, n_movies=2, size=1_500_000)
    server.delay = 0.004
    stop = threading.Event()
    out = {}

    def go():
        try:
            out["r"] = _run(server, tmp_path / "d", files=["data/*.tif"], stop=stop, connections=4)
        except emp.Stopped:
            out["stopped"] = True
    t = threading.Thread(target=go)
    t.start()

    def recorded():                                  # (the bytes the segments' records hold: what a resume keeps)
        n = 0
        for f in (tmp_path / "d").rglob("*.part.json"):
            try:
                n += sum(sg[2] for sg in json.loads(f.read_text(encoding="utf-8")).get("segments", []))
            except (OSError, ValueError):
                pass                                 # (read while it is replaced)
        return n

    def partial():                                   # (a segment the record shows begun and not done: what a resume goes on with)
        for f in (tmp_path / "d").rglob("*.part.json"):
            try:
                if any(0 < sg[2] < sg[1] - sg[0] for sg in json.loads(f.read_text(encoding="utf-8")).get("segments", [])):
                    return True
            except (OSError, ValueError):
                pass
        return False
    end = time.time() + 120                          # (the record is written every PUBLISH_S: wait until it holds some)
    while (server.served < 700_000 or recorded() < 300_000 or not partial()) and time.time() < end:
        time.sleep(0.01)
    stop.set()
    t.join(HANG_S)
    assert out.get("stopped")
    parts = list((tmp_path / "d").rglob("*.part.json"))
    assert parts, "the segments' record stays"
    kept = recorded()
    assert kept >= 300_000, kept
    server.delay, server.served = 0.0, 0
    r, _ = _run(server, tmp_path / "d", files=["data/*.tif"], connections=4)
    assert not r["errors"]
    total = 3_000_000
    assert (tmp_path / "d" / "data" / "m000.tif").read_bytes() == server.body["data/m000.tif"]
    assert (tmp_path / "d" / "data" / "m001.tif").read_bytes() == server.body["data/m001.tif"]
    # only the rest: what the records held is not fetched again (give or take the md5 file and a segment's overlap)
    assert server.served <= total - kept + 200_000 + SOCKET_SLACK, (server.served, kept)


def test_a_resume_fetches_again_bytes_its_record_counts_but_the_disk_lost(server, tmp_path, monkeypatch):
    """After a machine crash the .part.json may reach the disk while some data pages it counts do not; the .part has
    its full length, so they read as zeros, and a resume of a file without a published checksum must not publish
    it as done. The record carries each segment's CRC-32s per block, checked at the resume: the damaged block and
    the rest of its segment are fetched again, every other recorded byte is kept."""
    monkeypatch.setattr(emp, "HASH_BLOCK", 16 << 10)
    body = os.urandom(1_200_000)
    server.put("data/blob.bin", body)                       # (no md5 file: no checksum checks the whole at the end)
    server.delay = 0.004
    stop, out = threading.Event(), {}
    sel = _select(files=["data/blob.bin"])["files"]

    def go():
        try:
            out["r"] = emp.download(EID, sel, str(tmp_path / "d"), _settings(connections=4), stop=stop,
                                    log=lambda *a: None)
        except emp.Stopped:
            out["stopped"] = True
    t = threading.Thread(target=go)
    t.start()
    part = tmp_path / "d" / "data" / "blob.bin.part"

    def side():
        try:
            return json.loads((tmp_path / "d" / "data" / "blob.bin.part.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    end = time.time() + 120
    while time.time() < end and max((sg[2] for sg in side().get("segments", [])), default=0) < 200_000:
        time.sleep(0.01)
    stop.set()
    t.join(HANG_S)
    assert out.get("stopped")
    rec = side()
    a, e, n = max(rec["segments"], key=lambda sg: sg[2])
    assert n >= 200_000 and len(rec["sums"]) == len(rec["segments"])
    with open(part, "r+b") as f:                            # (a crash: pages the record counts never reached the disk)
        f.seek(a + 100_000)
        f.write(b"\0" * 4096)
    kept = sum(sg[2] for sg in rec["segments"])
    server.delay, server.served = 0.0, 0
    logs = []
    r = emp.download(EID, sel, str(tmp_path / "d"), _settings(connections=4), log=logs.append)
    assert not r["errors"] and (tmp_path / "d" / "data" / "blob.bin").read_bytes() == body
    assert any("did not match their checksums" in str(x) for x in logs), logs
    again = n - (100_000 // (16 << 10)) * (16 << 10)        # (from the damaged block to the end of its segment)
    assert len(body) - kept + again <= server.served <= len(body) - kept + again + (64 << 10) + SOCKET_SLACK, \
        (server.served, kept)


def _refused_kept(r, part, body, d, rel):
    """A .part without its record: kept as it was, its file refused (nothing fetched over it)."""
    assert len(r["errors"]) == 1 and rel in r["errors"][0] and "kept" in r["errors"][0], r["errors"]
    assert part.read_bytes() == body and not (d / rel).exists()


def test_a_part_without_its_record_is_kept(server, tmp_path):
    """A .part without its .part.json (an older run, another tool) is not taken as the file's first bytes: nothing
    proves it holds no holes or zeros (st_blocks is wrong on compressed ZFS, NFS, DrvFS and APFS and absent on
    Windows). Nor is it removed: Celeris writes the record before the .part, so one without it is not shown to be
    Celeris's - kept, the file refused; once it is moved away, the file is fetched from the start."""
    _entry(server, n_movies=1, size=400_000)
    d = tmp_path / "d"
    part = d / "data" / "m000.tif.part"
    part.parent.mkdir(parents=True)
    body = server.body["data/m000.tif"][:300_000]
    part.write_bytes(body)
    it = emp.Item("data/m000.tif", False, 400_000, False)
    assert emp.present_bytes(str(d), [it]) == 0 and emp.stale_part_bytes(str(d), [it]) == 0
    r, _ = _run(server, d, files=["data/m000.tif"], connections=4)
    _refused_kept(r, part, body, d, "data/m000.tif")
    part.unlink()
    server.requests.clear()
    r, _ = _run(server, d, files=["data/m000.tif"], connections=4)
    assert not r["errors"] and (d / "data" / "m000.tif").read_bytes() == server.body["data/m000.tif"]
    gets = [rg for m, path, rg in server.requests if m == "GET" and path.endswith("/data/m000.tif")]
    assert any(rg is None or rg.startswith("bytes=0-") for rg in gets), gets      # (from the start: all 400 kB)


def test_a_part_without_its_record_never_supplies_its_bytes(server, tmp_path):
    """A .part without its record - with zeros allocated after a prefix (Windows, DrvFS), full size and sparse (a job
    killed before its record was on disk, older versions), shorter and sparse (the file grown on the host since) - was
    taken as a prefix and a file checked by size alone (.xml) renamed with the zeros in it. Its bytes count neither as
    there nor as freed for the space check, and it is kept: the file is refused."""
    server.put("data/x.xml", os.urandom(400_000))                  # (no checksum published: checked by size)
    it = emp.Item("data/x.xml", False, 400_000, False)
    for k, fill in enumerate([lambda f: f.write(server.body["data/x.xml"][:100_000] + bytes(200_000)),
                              lambda f: f.truncate(400_000), lambda f: f.truncate(300_000)]):
        d = tmp_path / f"d{k}"
        part = d / "data" / "x.xml.part"
        part.parent.mkdir(parents=True)
        with open(part, "wb") as f:
            fill(f)
        body = part.read_bytes()
        assert emp.present_bytes(str(d), [it]) == 0 and emp.space(str(d), [it])["reclaim_bytes"] == 0
        r, _ = _run(server, d, files=["data/x.xml"], connections=4)
        _refused_kept(r, part, body, d, "data/x.xml")


def test_a_stopped_restart_leaves_a_record(server, tmp_path):
    """A file restarted from the start (the host ignored a range or changed) has its record written anew, not
    removed: its .part stays shown to be Celeris's, and the next start fetches it again rather than refusing it."""
    body = os.urandom(200_000)
    server.put("data/blob.bin", body)
    d = tmp_path / "d"
    f = emp._File(emp.Item("data/blob.bin", False, 200_000, False), str(d), EID)
    f.plan(2, lambda: emp._head(f.https))
    f.reset_single(f.gen)
    side = json.loads((d / "data" / "blob.bin.part.json").read_text())
    assert side["segments"] == [[0, None, 0]] and side["size"] is None
    r, _ = _run(server, d, files=["data/blob.bin"], connections=2)
    assert not r["errors"] and (d / "data" / "blob.bin").read_bytes() == body


def test_the_part_record_is_on_disk_before_the_part_is_extended(server, tmp_path, monkeypatch):
    """The .part.json (each segment's bytes) is written before the .part is extended to the full size, so a job killed
    in between leaves a record that says nothing is there yet."""
    server.put("data/x.bin", os.urandom(400_000))
    seen = []
    save0 = emp._File.save

    def save(self, force=False):
        if force and not seen:
            seen.append(os.path.getsize(self.part) if os.path.exists(self.part) else 0)
        return save0(self, force)
    monkeypatch.setattr(emp._File, "save", save)
    r, _ = _run(server, tmp_path / "d", files=["data/x.bin"], connections=4)
    assert not r["errors"] and (tmp_path / "d" / "data" / "x.bin").read_bytes() == server.body["data/x.bin"]
    assert seen == [0]


def test_host_ignoring_ranges_and_changed_file(server, tmp_path):
    _entry(server, n_movies=1, size=600_000)
    server.ranges = False
    r, _ = _run(server, tmp_path / "d", files=["data/*.tif"], connections=4)
    assert not r["errors"] and (tmp_path / "d" / "data" / "m000.tif").read_bytes() == server.body["data/m000.tif"]
    # a .part.json of an older version of the file (other ETag): started again, right bytes
    server.ranges = True
    full = tmp_path / "e" / "data" / "m000.tif"
    full.parent.mkdir(parents=True)
    (tmp_path / "e" / "data" / "m000.tif.part").write_bytes(b"x" * 600_000)
    (tmp_path / "e" / "data" / "m000.tif.part.json").write_text(json.dumps(dict(size=600_000, etag='"old"', segments=[[0, 300_000, 300_000], [300_000, 600_000, 0]])), encoding="utf-8")
    r, _ = _run(server, tmp_path / "e", files=["data/*.tif"], connections=2)
    assert not r["errors"] and full.read_bytes() == server.body["data/m000.tif"]


def test_https_failures_go_on_over_ftp(server, tmp_path, monkeypatch):
    _entry(server, n_movies=1, size=100_000)
    server.fail["10204/data/m000.tif"] = 10 ** 6                    # https never gives it
    monkeypatch.setattr(emp, "RETRIES", 2)
    monkeypatch.setattr(emp, "_pause", lambda stop, t: stop.is_set())     # no back-off waits
    body = server.body["data/m000.tif"]

    def fake_ftp(url, offset, size, stop):
        assert url.endswith("data/m000.tif") and size == len(body)
        return False, iter([body[offset:]])
    monkeypatch.setattr(emp._tut, "_read_ftp", fake_ftp)
    monkeypatch.setattr(emp, "_ftp_size", lambda url: len(body))
    r, _ = _run(server, tmp_path / "d", files=["data/m000.tif"])
    assert not r["errors"] and r["via_ftp"] == 1 and (tmp_path / "d" / "data" / "m000.tif").read_bytes() == body
    # without the fallback: the file fails, named
    r, _ = _run(server, tmp_path / "e", files=["data/m000.tif"], ftp_fallback=False)
    assert len(r["errors"]) == 1 and "m000.tif" in r["errors"][0]


# --------------------------------------------------------------------------------------------- aspera
NO_SH = pytest.mark.skipif(sys.platform == "win32", reason="the stand-in ascp is a /bin/sh script")


def _ascp(tmp_path, server, monkeypatch):
    sh = tmp_path / "bin" / "ascp"
    sh.parent.mkdir()
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_aspera", "ascp.py")
    sh.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
    sh.chmod(sh.stat().st_mode | stat.S_IEXEC)
    key = tmp_path / "aspera.key"
    key.write_text("not a key", encoding="utf-8")
    monkeypatch.setenv("FAKE_ASCP_ROOT", server.root)
    monkeypatch.setenv("FAKE_ASCP_LOG", str(tmp_path / "ascp.log"))
    return str(sh), str(key)


@NO_SH
def test_aspera(server, tmp_path, monkeypatch):
    _entry(server, n_movies=2, size=300_000)
    ascp, key = _ascp(tmp_path, server, monkeypatch)
    monkeypatch.setenv("FAKE_ASCP_FAIL_ONCE", str(tmp_path / "failed.flag"))
    monkeypatch.setattr(emp, "_pause", lambda stop, t: stop.is_set())
    r, pubs = _run(server, tmp_path / "d", files=["data/*.tif"], method="aspera", ascp=ascp, aspera_key=key)
    assert not r["errors"], r["errors"]
    for k in ("data/m000.tif", "data/m001.tif"):
        assert (tmp_path / "d" / k).read_bytes() == server.body[k]
    assert {f["check"] for f in r["files"] if f["path"].endswith(".tif")} == {"md5"}
    calls = [json.loads(x) for x in open(tmp_path / "ascp.log", encoding="utf-8")]
    assert len(calls) >= 3                                          # the md5 file, then data/ twice (dropped once)
    c = calls[-1]
    assert c[:2] == ["-QT", "-l"] and "-P33001" in c and c[c.index("-k") + 1] == "2" and c[c.index("-i") + 1] == key
    assert "--user=fasp-public" in c and "--host=fasp.ebi.ac.uk" in c and c[-1] == str(tmp_path / "d" / "data")
    assert any(p["bytes_done"] > 0 for p in pubs if p["state"] == "running") or r["progress"]["bytes_done"] >= 600_000
    # what is missing is said before anything runs
    with pytest.raises(ValueError, match="ascp"):
        emp._settings_check(_settings(method="aspera", aspera_key=key))
    with pytest.raises(ValueError, match="key"):
        emp._settings_check(_settings(method="aspera", ascp=ascp, aspera_key=str(tmp_path / "nokey")))


@NO_SH
def test_aspera_sessions(server, tmp_path, monkeypatch):
    """`connections` ascp sessions at once: a folder's files dealt over them (EBI gives about 1 MB/s per session)."""
    _entry(server, n_movies=5, size=200_000)
    ascp, key = _ascp(tmp_path, server, monkeypatch)
    for n, want in ((1, 1), (3, 3), (8, 5)):
        log = tmp_path / f"ascp{n}.log"
        monkeypatch.setenv("FAKE_ASCP_LOG", str(log))
        d = tmp_path / f"d{n}"
        r, _ = _run(server, d, files=["data/*.tif"], method="aspera", ascp=ascp, aspera_key=key, connections=n)
        assert not r["errors"], r["errors"]
        for k in (f"data/m{i:03d}.tif" for i in range(5)):
            assert (d / k).read_bytes() == server.body[k]
        calls = [json.loads(x) for x in open(log, encoding="utf-8")]
        assert sum(c[-1] == str(d / "data") for c in calls) == want, (n, calls)


# --------------------------------------------------------------------------------------------- the job
def _project(tmp_path):
    return Project(str(tmp_path / "prj"))


def test_job_end_to_end_and_next_steps(server, tmp_path):
    _entry(server, n_movies=3, size=200_000)
    p = _project(tmp_path)
    j = jobs.new_job(p, "DownloadEMPIAR", {}, dict(entry="EMPIAR-10204", files="data/*.tif, data/*.mrc", first_n=2))
    assert j.params["dest_path"] == os.path.join(p.root, "downloads", "EMPIAR-10204")
    reg = jobs.registry()
    s = reg["DownloadEMPIAR"].run(p, j, log=lambda *a: None)
    j = p.job(j.id)
    assert j.status == "finished" and s["files"] == 4 and s["n_movies"] == 2           # 2 movies, gain, md5 file
    assert s["movies_path"] == os.path.join(j.params["dest_path"], "data", "*.tif")
    assert s["gain_files"] == [os.path.join(j.params["dest_path"], "data", "K2-gain170629.mrc")]
    assert s["info"]["values"]["kv"]["value"] == 200 and s["download"]["state"] == "done"
    man = json.load(open(p.abs(s["manifest"]), encoding="utf-8"))
    assert {f["path"] for f in man["files"]} >= {"data/m000.tif", "data/m001.tif"}
    assert os.path.exists(os.path.join(j.params["dest_path"], "EMPIAR-10204_manifest.json"))
    sug = jobinputs.suggest_next(p, j.id)
    assert sug[0]["type"] == "Import" and sug[0]["settings"]["movies"] == s["movies_path"]
    assert any(x["type"] == "ImportMap" and x["settings"]["emdb_id"] == "EMD-6840" for x in sug)
    imp = jobs.new_job(p, "Import", {}, dict(movies=s["movies_path"])) if "Import" in reg else None
    if imp is None:
        from celeris.moviejobs import ImportSettings, import_job
        imp = import_job(p, ImportSettings(movies=s["movies_path"]))
    fd = emp.form_defaults(p, "MotionCtf", {"movies": imp.id})
    assert fd["settings"] == dict(apix=0.885, kv=200, cs_mm=1.4, dose_total=70.0, gain=s["gain_files"][0])
    assert "EMD-6840" in fd["why"]["kv"] and "image set" in fd["why"]["apix"]
    assert emp.form_defaults(p, "Pick", {"micrographs": imp.id})["settings"] == {}
    assert "DownloadEMPIAR" in scheduler.LIGHT_JOBS and "DownloadEMPIAR" in scheduler.CPU_JOBS
    assert "DownloadEMPIAR" in scheduler.RESUMABLE


def test_disk_check_fails_before_fetching(server, tmp_path, monkeypatch):
    _entry(server, n_movies=1, size=200_000)
    p = _project(tmp_path)
    j = jobs.new_job(p, "DownloadEMPIAR", {}, dict(entry="10204", files="data"))
    import collections
    monkeypatch.setattr(emp.shutil, "disk_usage", lambda path: collections.namedtuple("u", "total used free")(10, 10, 1000))
    with pytest.raises(emp.DownloadError, match="free"):
        jobs.registry()["DownloadEMPIAR"].run(p, j, log=lambda *a: None)
    assert server.served == 0
    s = p.summary_of(j)
    assert s["space"]["ok"] is False and s["space"]["need_bytes"] > 200_000


def test_stop_and_resume_a_job_process(server, tmp_path):
    """The queue's own path: the job in a process of its own (scheduler.start), Stop (SIGTERM to its group) keeps the
    parts, Resume queues the same job again and it finishes with the right bytes."""
    _entry(server, n_movies=2, size=1_200_000)
    server.delay = 0.05
    p = _project(tmp_path)
    j = scheduler.queue_job(p, "DownloadEMPIAR", {}, dict(entry="10204", files="data/*.tif", connections=2))
    proc = scheduler.start(p, j.id, device="cpu")
    t0 = time.time()
    while time.time() - t0 < HANG_S:
        d = p.summary_of(j).get("download") or {}
        if d.get("bytes_done", 0) > 300_000:
            break
        time.sleep(0.1)
    else:
        raise AssertionError(open(scheduler.process_log(p.job(j.id)), encoding="utf-8").read()[-2000:])
    scheduler.stop(p, j.id)
    proc.wait(HANG_S)
    j = p.job(j.id)
    assert j.status == "cancelled" and scheduler.resumable(p, j)
    assert list(tmp_path.joinpath("prj", "downloads").rglob("*.part.json"))
    got = server.served
    assert "FAILED" not in open(j.log_path, encoding="utf-8").read() and p.summary_of(j)["download"]["state"] == "stopped"
    n_index = len([r for r in server.requests if r[1].endswith("/data/")])
    server.delay = 0.0
    j = scheduler.resume_job(p, j.id, log=lambda *a: None)
    assert j.status == "queued" and j.id == j.id
    scheduler.run_job(p, j.id, log=lambda *a: None)
    j = p.job(j.id)
    assert j.status == "finished", p.summary_of(j)
    d = j.params["dest_path"]
    for k in ("data/m000.tif", "data/m001.tif"):
        assert open(os.path.join(d, k), "rb").read() == server.body[k]
    assert server.served < 2_400_000 + 600_000 and got > 0
    assert len([r for r in server.requests if r[1].endswith("/data/")]) == n_index     # the first run's selection
    s = p.summary_of(j)
    assert 0 < s["fetched_bytes"] < 2_400_000


def test_dashboard_lookups_and_form_values(server, tmp_path):
    """The form's look-ups (empiar_api) and /api/project/context's "from EMPIAR" values for a MotionCtf."""
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from celeris.webapp import create
    _entry(server, n_movies=2, size=100_000)
    p = _project(tmp_path)
    c = TestClient(create(str(tmp_path / "web"), project_dir=p.root))
    h = {"X-Celeris-Project": p.root}
    i = c.get("/api/project/empiar/info?entry=EMPIAR-10204", headers=h).json()
    assert i["values"]["kv"]["value"] == 200 and i["pdb"] == ["6CVM"]
    ls = c.get("/api/project/empiar/list?entry=10204&path=data", headers=h).json()
    assert {x["name"] for x in ls["items"]} >= {"m000.tif", "K2-gain170629.mrc", "extra"}
    assert c.get("/api/project/empiar/list?entry=10204&path=nothere", headers=h).status_code == 400
    assert c.get("/api/project/empiar/info?entry=EMD-1", headers=h).status_code == 400
    pl = c.post("/api/project/empiar/plan", json=dict(entry="10204", files="data/*.tif", first_n=1, method="aspera"), headers=h).json()
    assert pl["files"] == 2 and pl["movies"] == 1 and pl["space"]["ok"] and pl["dest"].endswith("EMPIAR-10204")
    assert pl["aspera_missing"]                                        # (no ascp / key given)
    j = jobs.new_job(p, "DownloadEMPIAR", {}, dict(entry="10204", files="data/*.tif, data/*.mrc"))
    jobs.registry()["DownloadEMPIAR"].run(p, j, log=lambda *a: None)
    from celeris.moviejobs import ImportSettings, import_job
    imp = import_job(p, ImportSettings(movies=p.summary_of(j)["movies_path"]))
    r = c.post("/api/project/context", json={"type": "MotionCtf", "inputs": {"movies": imp.id}}, headers=h).json()
    assert r["settings"]["kv"] == 200 and r["settings"]["apix"] == 0.885
    assert set(r["from_empiar"]) == {"apix", "kv", "cs_mm", "dose_total", "gain"}
    assert "EMD-6840" in r["why"]["kv"] and r["empiar_source"]
    assert not any("sym" in k or "diameter" in k or "particle" in k for k in r["settings"])
    r = c.post("/api/project/context", json={"type": "Pick", "inputs": {}}, headers=h).json()
    assert r["from_empiar"] == []


def test_cli(server, tmp_path, capsys):
    _entry(server, n_movies=3, size=100_000)
    from celeris import cli
    with pytest.raises(SystemExit) as e:
        cli.main(["empiar", "10204", "--info"])
    assert e.value.code == 0 and "200" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        cli.main(["empiar", "10204", "-o", str(tmp_path / "o"), "--files", "data/*.tif", "--first", "2", "--yes"])
    assert e.value.code == 0
    assert sorted(os.listdir(tmp_path / "o" / "data")) == ["m000.tif", "m001.tif"]
    assert (tmp_path / "o" / "EMPIAR-10204_manifest.json").exists()


def test_best_n_by_deposited_star_files(server, tmp_path):
    """best_n with rank_by: the deposition's own star files fetched first, micrographs ranked by their particles (summed
    over particles stars) then CTF fit (a micrographs star), named however motion correction named them; a job keeps the
    best ones with their side files and the star files, and writes the ranking."""
    names = [f"FoilHole_{k}_Data_1_2_20170428_18{k:02d}" for k in range(5)]
    for n in names:
        server.put(f"data/MG/{n}_frames_aligned_mic_DW.mrc", _mrc_bytes(seed=len(n)))
        server.put(f"data/MG/{n}_frames_aligned_mic_DW.jpg", b"jpg")
    server.put("data/MG/unknown_mic.mrc", _mrc_bytes(seed=99))
    counts = {0: 1, 1: 4, 2: 4, 3: 0, 4: 2}                          # particles per micrograph (3: none deposited)
    ctf = {0: 3.1, 1: 4.5, 2: 3.3, 3: 2.9, 4: 3.8}
    head = "data_\nloop_\n_rlnCoordinateX #1\n_rlnCoordinateY #2\n_rlnImageName #3\n_rlnMicrographName #4\n"
    half = [[], []]
    for k, n in counts.items():
        for p in range(n):
            half[p % 2].append(f"{10 * p} {20 * p} {p + 1:06d}@Extract/job067/MG/{names[k]}_frames_aligned_mic_DW.mrcs "
                               f"MG/{names[k]}_frames_aligned_mic_DW.mrc\n")
    server.put("data/classX_particles.star", (head + "".join(half[0])).encode())
    server.put("data/classY_particles.star", (head + "".join(half[1])).encode())
    server.put("data/micrographs_ctf.star", ("data_\nloop_\n_rlnMicrographName #1\n_rlnCtfImage #2\n"
                                             "_rlnCtfMaxResolution #3\n" + "".join(
        f"MG/{names[k]}_frames_aligned_mic_DW.mrc CtfFind/job003/MG/{names[k]}_frames_aligned_mic_DW.ctf:mrc {r}\n"
        for k, r in ctf.items())).encode())
    meta_files = [str(server.root + f"/{EID}/data/{f}") for f in ("classX_particles.star", "classY_particles.star",
                                                                 "micrographs_ctf.star")]
    meta = emp.deposited_metadata(meta_files)
    assert meta["particles"][emp.deposited_key(names[1] + ".tif")] == 4 and [f["kind"] for f in meta["files"]] == \
        ["particles", "particles", "micrographs"]
    sel = _select(files=["data/MG"])
    kept, dropped, rows = emp.rank_movies(sel["files"], meta, 3)
    order = [r["path"].rsplit("/", 1)[-1].split("_frames")[0] for r in rows]
    assert order[:5] == [names[2], names[1], names[4], names[0], names[3]] and order[5] == "unknown_mic.mrc"
    kp = {i.path for i in kept}
    assert f"data/MG/{names[2]}_frames_aligned_mic_DW.jpg" in kp and f"data/MG/{names[0]}_frames_aligned_mic_DW.jpg" not in kp
    p = _project(tmp_path)
    with pytest.raises(ValueError, match="rank_by"):
        jobs.new_job(p, "DownloadEMPIAR", {}, dict(entry=EID, files="data/MG", best_n=2))
    j = jobs.new_job(p, "DownloadEMPIAR", {}, dict(entry=EID, files="data/MG", best_n=2,
                                                    rank_by="data/classX_particles.star, data/classY_particles.star, "
                                                            "data/micrographs_ctf.star"))
    s = jobs.registry()["DownloadEMPIAR"].run(p, j, log=lambda *a: None)
    got = {f["path"] for f in json.load(open(p.abs(s["manifest"]), encoding="utf-8"))["files"]}
    assert s["n_movies"] == 2 and {f"data/MG/{names[2]}_frames_aligned_mic_DW.mrc",
                                   f"data/MG/{names[1]}_frames_aligned_mic_DW.mrc", "data/classX_particles.star",
                                   "data/micrographs_ctf.star"} <= got
    rk = s["ranking"]
    assert rk["kept"] == 2 and rk["named"] == 5 and rk["movies"] == 6 and rk["particles_kept"] == 8 and \
        rk["particles_all"] == 11
    assert os.path.exists(p.abs(rk["table"])) and len(open(p.abs(rk["table"]), encoding="utf-8").read().splitlines()) == 7


def test_deposited_names_of_real_entries(tmp_path):
    """Movie names and the deposited particle files' micrograph names of real entries share one key:
    SerialEM's dotted times (EMPIAR-10671, -10444: cutting at the first dot gave all 5,598 movies of 10671 the key
    "ps0114"), Leginon's .frames.mrc / _st_movie / -s-DW (10025, 10097), _ali_DW (10345), _SumCorr .box files (10031),
    RELION's per-micrograph _autopick.star (10028)."""
    pairs = [("data/PS0114.RAMP1-CGRP/PS0114.RAMP1-CGRP_110-10_0000_Jan16_12.46.42.tif",
              "MotionCorr/job001/Micrographs/PS0114_RAMP1-CGRP_110-10_0000_Jan16_12_46_42.mrc"),
             ("data/Movies/Dataset0/atp_106-10_0000_Apr13_19.29.13.tif",
              "MotionCorr/job002/Movies/atp_106-10_0000_Apr13_19_29_13.mrc"),
             ("data/14sep05c_raw_196/14sep05c_00024sq_00003hl_00002es.frames.mrc",
              "Micrographs/14sep05c_00024sq_00003hl_00002es_st_movie.mrcs"),
             ("data/Raw-Frames/16nov14z_15nov08a_00002sq_00001hl_00002ed.frames.mrc",
              "16nov14z_15nov08a_00002sq_00001hl_00002ed-s-DW.mrc"),
             ("data/Movies_18jam15a/18jam15a_0007.tif", "Micrographs/18jam15a_0007_ali_DW.mrc"),
             ("data/micrographs/Falcon_2014_11_05-15_43_41_0.mrcs", "Falcon_2014_11_05-15_43_41_0_SumCorr.box"),
             ("data/Micrographs/Micrographs_part1/001_movie.mrcs", "001_autopick.star"),
             ("data/FoilHole_14961495_Data_14966722_14966723_20180615_1739_Fractions.mrc",
              "MotionCorr/job017/movies/FoilHole_14961495_Data_14966722_14966723_20180615_1739_Fractions.mrc"),
             ("a/FoilHole_1_Data_2_3_20170428_1800.tif.bz2", "123456789012345678901_FoilHole_1_Data_2_3_20170428_1800_"
              "frames_aligned_mic_DW.mrc:mrc")]
    for movie, deposited in pairs:
        assert emp.deposited_key(movie) == emp.deposited_key(deposited), (movie, deposited)
    serial = [f"x/PS0114.RAMP1_0000_Jan16_12.46.{s:02d}.tif" for s in range(3)]
    assert len({emp.deposited_key(m) for m in serial}) == 3 and len({emp._stem(m) for m in serial}) == 3
    assert emp._stem("d/a_12.46.42.frames.tif") == emp._stem("d/a_12.46.42.mdoc") == "a_12.46.42"
    # per-micrograph pick files count their rows; a .txt that is a STAR file is read as one
    (tmp_path / "Falcon_1_SumCorr.box").write_text("10 20 128 128\n30 40 128 128\n\n50 60 128 128\n", encoding="utf-8")
    (tmp_path / "Falcon_2.coord").write_text("# x y\n1.5 2.5\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("written by hand\n", encoding="utf-8")
    (tmp_path / "001_autopick.star").write_text("data_\nloop_\n_rlnCoordinateX #1\n_rlnCoordinateY #2\n1 2\n3 4\n", encoding="utf-8")
    (tmp_path / "run_data_dotstar.txt").write_text(
        "data_images\nloop_\n_rlnCoordinateX #1\n_rlnCoordinateY #2\n_rlnMicrographName #3\n"
        "1 2 Micrographs/m7_st_movie.mrcs\n3 4 Micrographs/m7_st_movie.mrcs\n5 6 Micrographs/m8_st_movie.mrcs\n", encoding="utf-8")
    meta = emp.deposited_metadata([str(tmp_path / f) for f in ("Falcon_1_SumCorr.box", "Falcon_2.coord", "notes.txt",
                                                              "001_autopick.star", "run_data_dotstar.txt")])
    assert meta["particles"] == {"falcon_1": 3, "falcon_2": 1, "001": 2, "m7": 2, "m8": 1}
    kinds = {f["kind"] for f in meta["files"]}
    assert {"coordinates", "coordinates (star)", "particles", "not coordinates"} <= kinds


def test_listing_that_is_not_an_index_is_asked_again(monkeypatch):
    """A 200 answer without a listing (EBI answered EMPIAR-10737's root so once, and the entry walked as 0 files) is
    asked for again, not taken as an empty folder; an empty folder's real page is."""
    import io
    pages = [b"", b"<html><body><table><tr><td><a href=\"data/\">data/</a></td><td>-</td></tr></table></body></html>"]
    asked = []

    class _R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake(url, headers=None, method=None, timeout=None):
        asked.append(url)
        return _R(pages[min(len(asked) - 1, len(pages) - 1)])
    monkeypatch.setattr(emp, "_urlopen", fake)
    monkeypatch.setattr(emp, "LIST_WAIT_S", 0.0)
    monkeypatch.setattr(emp, "_lists", {})
    got = emp.list_dir("99999", "")
    assert [i.path for i in got] == ["data"] and len(asked) == 2
    pages[:] = [b"<html><body><table></table></body></html>"]
    asked.clear()
    assert emp.list_dir("99998", "") == [] and len(asked) == 1


class _Page:
    """A stand-in for urlopen's answer: a context manager with read()."""

    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, *a):
        return self.body


def _index(*names):
    rows = "".join(f'<tr><td><a href="{n}">{n}</a></td><td>2019-07-09 09:12</td><td>{"-" if n.endswith("/") else "1.0K"}'
                   f'</td></tr>' for n in names)
    return f"<html><body><table>{rows}</table></body></html>".encode()


def _http_error(code):
    import urllib.error
    return urllib.error.HTTPError("https://ebi/x/", code, "error", {}, None)


@pytest.fixture
def stub_lists(monkeypatch):
    """list_dir's HTTP layer stubbed (no network): answers[] in order (an exception is raised, bytes are the page),
    the last one repeated; the waits between tries recorded instead of slept."""
    st = type("St", (), {})()
    st.answers, st.asked, st.waits, st.logs = [], [], [], []

    def fake(url, headers=None, method=None, timeout=None):
        st.asked.append(url)
        a = st.answers[min(len(st.asked) - 1, len(st.answers) - 1)]
        if isinstance(a, BaseException):
            raise a
        return _Page(a)
    monkeypatch.setattr(emp, "_urlopen", fake)
    monkeypatch.setattr(emp, "_list_sleep", lambda t, stop=None: st.waits.append(t))
    monkeypatch.setattr(emp, "_lists", {})
    return st


def test_listing_503_then_success(stub_lists):
    """A download's listing (Lister.patient) asks again after a 5xx, with one log line, and reads the folder."""
    stub_lists.answers = [_http_error(503), _index("m000.tif", "m001.tif")]
    got = emp.list_dir("99999", "data", emp.Lister.patient(log=stub_lists.logs.append))
    assert [i.path for i in got] == ["data/m000.tif", "data/m001.tif"] and len(stub_lists.asked) == 2
    assert stub_lists.waits == [20.0] and len(stub_lists.logs) == 1
    assert "HTTP 503" in stub_lists.logs[0] and "asking again in 20 s (try 2 of 6)" in stub_lists.logs[0]


@pytest.mark.parametrize("err,why", [(TimeoutError("timed out"), "no answer in time"),
                                     (ConnectionResetError(104, "reset"), "the connection was reset"),
                                     (http.client.IncompleteRead(b"<html>"), "cut short"),
                                     (_http_error(429), "HTTP 429")])
def test_listing_retries_timeouts_resets_and_cut_answers(stub_lists, err, why):
    stub_lists.answers = [err, err, _index("a.tif")]
    got = emp.list_dir("99999", "", emp.Lister.patient(log=stub_lists.logs.append))
    assert [i.path for i in got] == ["a.tif"] and stub_lists.waits == [20.0, 40.0]
    assert all(why in m for m in stub_lists.logs) and len(stub_lists.logs) == 2


def test_empty_listing_after_a_good_one(stub_lists):
    """A folder whose last good listing had entries comes back empty (a page that parses to nothing) or cut short:
    asked again like a 5xx; when it stays so, the last good listing is used, never an empty folder."""
    good = [emp.Item("data/m000.tif", False, 1024, True), emp.Item("data/m001.tif", False, 1024, True)]
    stub_lists.answers = [_index(), _index("m000.tif", "m001.tif")]
    got = emp.list_dir("99999", "data", emp.Lister.patient(known={"data": good}, log=stub_lists.logs.append))
    assert [i.path for i in got] == ["data/m000.tif", "data/m001.tif"] and stub_lists.waits == [20.0]
    assert "came back empty" in stub_lists.logs[0]
    # cut short: fewer rows than before and no end of page
    stub_lists.asked.clear(), stub_lists.waits.clear(), stub_lists.logs.clear()
    stub_lists.answers = [_index("m000.tif", "m001.tif").split(b'<tr><td><a href="m001')[0]]
    emp._lists.clear()
    got = emp.list_dir("99999", "data", emp.Lister.patient(known={"data": good}, log=stub_lists.logs.append))
    assert [i.path for i in got] == ["data/m000.tif", "data/m001.tif"] and len(stub_lists.asked) == 6
    assert "cut short" in stub_lists.logs[0] and "last good listing is used" in stub_lists.logs[-1]
    # always empty: six tries over ~10 min, then the last good listing
    stub_lists.asked.clear(), stub_lists.waits.clear(), stub_lists.logs.clear()
    stub_lists.answers = [_index()]
    emp._lists.clear()
    got = emp.list_dir("99999", "data", emp.Lister.patient(known={"data": good}, log=stub_lists.logs.append))
    assert [i.path for i in got] == ["data/m000.tif", "data/m001.tif"] and len(stub_lists.asked) == 6
    assert stub_lists.waits == [20.0, 40.0, 80.0, 160.0, 300.0] and len(stub_lists.logs) == 6
    # the page's tree: its own earlier answer in this process is the last good listing
    stub_lists.asked.clear()
    stub_lists.answers = [_index("x.tif")]
    emp._lists.clear()
    assert [i.path for i in emp.list_dir("99998", "")] == ["x.tif"]
    stub_lists.answers = [_index()]
    for e in emp._lists.values():
        e[0] = 0.0                                      # (expired)
    assert [i.path for i in emp.list_dir("99998", "")] == ["x.tif"] and len(stub_lists.asked) == 1 + emp.LIST_TRIES


def test_listing_retries_exhausted_give_a_clear_error(stub_lists):
    stub_lists.answers = [_http_error(503)]
    with pytest.raises(emp.ListingError, match="the EMPIAR file list could not be read.*the download stops and can "
                                               "be resumed") as e:
        emp.list_dir("99999", "data", emp.Lister.patient(log=stub_lists.logs.append))
    assert isinstance(e.value, emp.DownloadError) and isinstance(e.value, OSError)     # (the page: 502)
    assert len(stub_lists.asked) == 6 and stub_lists.waits == [20.0, 40.0, 80.0, 160.0, 300.0]
    assert sum(stub_lists.waits) == 600.0 and len(stub_lists.logs) == 5
    stub_lists.answers = [_http_error(404)]                # a missing folder never listed before: at once
    emp._lists.clear()
    with pytest.raises(FileNotFoundError):
        emp.list_dir("99999", "nofolder", emp.Lister.patient())


def _empty_indexes(monkeypatch, answer):
    """Every folder listing answered with `answer` (bytes: the page; an exception: raised); files still served."""
    real = emp._urlopen

    def fake(url, headers=None, method=None, timeout=emp.TIMEOUT_S):
        if url.endswith("/") and method is None and not headers:
            if isinstance(answer, BaseException):
                raise answer
            return _Page(answer)
        return real(url, headers, method, timeout)
    monkeypatch.setattr(emp, "_urlopen", fake)
    monkeypatch.setattr(emp, "_lists", {})


def test_resume_with_an_empty_listing_does_not_end_as_nothing_matches(server, tmp_path, monkeypatch):
    """A job's run that has to list again (its selection not kept) while EBI answers every folder empty: the job's
    record of its last good listings (data/jNNN_listing.json) is used and it finishes; with no record either, it
    fails with the listing error (an earlier run matched files), not "nothing matches"; an empty selection is never
    kept for a resume."""
    _entry(server, n_movies=2, size=100_000)
    monkeypatch.setattr(emp, "_list_sleep", lambda t, stop=None: None)
    p = _project(tmp_path)
    reg = jobs.registry()
    j = jobs.new_job(p, "DownloadEMPIAR", {}, dict(entry="10204", files="data/*.tif"))
    s = reg["DownloadEMPIAR"].run(p, j, log=lambda *a: None)
    assert s["files"] == 3                                   # 2 movies and the md5 file
    rec = json.load(open(j.out("listing.json"), encoding="utf-8"))
    assert rec["entry"] == EID and {"data", ""} <= set(rec["folders"])
    os.remove(j.out("selection.json"))
    _empty_indexes(monkeypatch, _index())
    logs = []
    s = reg["DownloadEMPIAR"].run(p, p.job(j.id), log=logs.append)
    assert p.job(j.id).status == "finished" and s["files"] == 3
    assert any("last good listing is used" in m for m in logs)
    # neither the selection nor the listings kept: the earlier plan's files say the listing failed
    os.remove(j.out("selection.json"))
    os.remove(j.out("listing.json"))
    monkeypatch.setattr(emp, "_lists", {})
    with pytest.raises(emp.ListingError, match="could not be read.*can be resumed"):
        reg["DownloadEMPIAR"].run(p, p.job(j.id), log=lambda *a: None)
    assert not os.path.exists(j.out("selection.json"))        # (nothing kept that a resume would take as the files)
    # a new job whose patterns match nothing still says so
    _empty_indexes(monkeypatch, _index("other.txt"))
    j2 = jobs.new_job(p, "DownloadEMPIAR", {}, dict(entry="10204", files="data/*.tif"))
    with pytest.raises(ValueError, match="nothing matches"):
        reg["DownloadEMPIAR"].run(p, j2, log=lambda *a: None)


def test_listing_that_fails_ends_the_job_with_a_clear_error(server, tmp_path, monkeypatch):
    _entry(server, n_movies=1, size=100_000)
    waits, logs = [], []
    monkeypatch.setattr(emp, "_list_sleep", lambda t, stop=None: waits.append(t))
    _empty_indexes(monkeypatch, _http_error(503))
    p = _project(tmp_path)
    j = jobs.new_job(p, "DownloadEMPIAR", {}, dict(entry="10204", files="data/*.tif"))
    with pytest.raises(emp.ListingError, match="the EMPIAR file list could not be read.*the download stops and can be "
                                               "resumed"):
        jobs.registry()["DownloadEMPIAR"].run(p, j, log=logs.append)
    assert waits == [20.0, 40.0, 80.0, 160.0, 300.0]
    assert sum("asking again" in m for m in logs) == 5


def test_image_files_without_checksums_are_read_through(server, tmp_path):
    """No published checksum: the size alone is not enough (two EMPIAR-10988 TIFFs of the right size had damaged LZW
    data). TIFF movies are decoded page by page and MRC files checked against their header; a damaged local copy of
    the right size is fetched again, and only that one."""
    import io

    import numpy as np
    import tifffile
    frames = (np.random.default_rng(0).poisson(1.0, (6, 128, 128)) * 16).astype(np.uint8)
    for k in range(2):
        b = io.BytesIO()
        tifffile.imwrite(b, frames + k, compression="zlib")
        server.put(f"data/t{k}.tif", b.getvalue())
    server.put("data/gain.mrc", _mrc_bytes())
    d = tmp_path / "d"
    r, _ = _run(server, d, files=["data"])
    assert not r["errors"]
    by = {f["path"]: f for f in r["files"]}
    assert by["data/t0.tif"]["check"] == by["data/gain.mrc"]["check"] == "decode"
    p = d / "data" / "t1.tif"                                     # the middle of one movie damaged, same size
    b = bytearray(p.read_bytes())
    b[len(b) // 2:len(b) // 2 + 400] = bytes(400)
    p.write_bytes(bytes(b))
    g = d / "data" / "gain.mrc"                                   # the gain cut short
    g.write_bytes(g.read_bytes()[:-100])
    assert emp.decode_check(str(p)) is not None and emp.decode_check(str(d / "data" / "t0.tif")) is None
    assert "bytes" in emp.decode_check(str(g))
    n = len(server.requests)
    r2, _ = _run(server, d, files=["data"])
    assert not r2["errors"]
    assert p.read_bytes() == server.body["data/t1.tif"] and g.read_bytes() == server.body["data/gain.mrc"]
    fetched = {q.rsplit("/", 1)[-1] for m, q, h in server.requests[n:] if m == "GET" and not q.endswith("/")}
    assert {"t1.tif", "gain.mrc"} <= fetched and "t0.tif" not in fetched


def test_a_checked_file_rewritten_within_the_timestamp_step_is_checked_again(server, tmp_path, monkeypatch):
    """.verified.json trusts a file by size and mtime, and file systems stamp mtimes in steps (the kernel tick, 4 ms, on
    Linux 5.15 + ext4; 1 or 2 s on others): a same-size rewrite within the step of the file's last write kept both, and
    the damaged copy passed unread (the test above: once in 24 runs). A downloaded file's check begins once its mtime is
    SETTLE_S old (its mtime is never set: an incremental scan or backup keyed on it would miss the file), so any later
    write moves it; a file found in place, written less than SETTLE_S before its check, is not remembered - its next
    pass reads it again."""
    import io

    import numpy as np
    import tifffile
    b = io.BytesIO()
    tifffile.imwrite(b, (np.random.default_rng(1).poisson(1.0, (4, 64, 64)) * 16).astype(np.uint8), compression="zlib")
    good = b.getvalue()
    server.put("data/t0.tif", good)
    bad = bytearray(good)
    bad[len(bad) // 2:len(bad) // 2 + 200] = bytes(200)

    def remembered(dest):
        f = dest / ".verified.json"
        return json.loads(f.read_text()) if f.exists() else {}
    d = tmp_path / "d"                                            # downloaded: remembered, its mtime as written
    t = time.time_ns()
    r, _ = _run(server, d, files=["data"])
    assert not r["errors"]
    p = d / "data" / "t0.tif"
    v = remembered(d)["data/t0.tif"]
    assert v[1] == os.stat(p).st_mtime_ns >= t - int(0.05e9) and v[3] == emp.SETTLED, (v, t)
    monkeypatch.setattr(emp, "SETTLE_S", 3600.0)                 # (in place, copied in "just now": within the hour)
    monkeypatch.setattr(emp, "SETTLE_WAIT_MAX", 0.1)             # (the refetch below: checked, not waited an hour for)
    e = tmp_path / "e"                                            # in place, copied in just now: checked, not remembered
    q = e / "data" / "t0.tif"
    q.parent.mkdir(parents=True)
    q.write_bytes(good)
    n = server.served
    r, _ = _run(server, e, files=["data"])
    assert not r["errors"] and server.served == n and "data/t0.tif" not in remembered(e)
    m = os.stat(q).st_mtime_ns                                    # damaged within the same step: the same mtime
    q.write_bytes(bytes(bad))
    os.utime(q, ns=(m, m))
    r, _ = _run(server, e, files=["data"])
    assert not r["errors"] and q.read_bytes() == good and server.served > n



def test_a_record_from_before_settling_is_checked_again(server, tmp_path):
    """A .verified.json record without the SETTLED field (written before SETTLE_S, when a same-size rewrite in the same
    timestamp step could share its mtime), its file written within SETTLE_S of the record file, is not trusted: the file
    is read again, a damaged one fetched again."""
    import io

    import numpy as np
    import tifffile
    b = io.BytesIO()
    tifffile.imwrite(b, (np.random.default_rng(2).poisson(1.0, (4, 64, 64)) * 16).astype(np.uint8), compression="zlib")
    good = b.getvalue()
    server.put("data/t0.tif", good)
    d = tmp_path / "d"
    q = d / "data" / "t0.tif"
    q.parent.mkdir(parents=True)
    bad = bytearray(good)
    bad[len(bad) // 2:len(bad) // 2 + 200] = bytes(200)
    q.write_bytes(bytes(bad))
    st = os.stat(q)
    (d / ".verified.json").write_text(json.dumps({"data/t0.tif": [st.st_size, st.st_mtime_ns, emp.DECODED]}))
    r, _ = _run(server, d, files=["data"])
    assert not r["errors"] and q.read_bytes() == good

def test_decode_check_takes_valid_mrc_files_a_strict_reader_refuses(tmp_path):
    """MRC files without a published checksum: damaged only when cut short or not an MRC header. A file without the
    'MAP ' label (older IMOD), with bytes after the data, or in IMOD's 4-bit mode 101 is valid (each was deleted after
    its download and fetched again on every resume)."""
    import struct
    good = _mrc_bytes(32)
    cases = {}
    b = bytearray(good)
    b[208:212] = bytes(4)                                         # no 'MAP ' id string
    cases["noid.mrc"] = bytes(b)
    cases["padded.mrcs"] = good + bytes(512)                      # trailing bytes
    b = bytearray(good[:1024]) + bytes(16 * 32)                  # 4-bit: 32 x 32 pixels, two a byte
    b[0:16] = struct.pack("<4i", 32, 32, 1, 101)
    b[92:96] = struct.pack("<i", 0)                               # (no extended header)
    cases["fourbit.st"] = bytes(b)
    for name, data in cases.items():
        (tmp_path / name).write_bytes(data)
        assert emp.decode_check(str(tmp_path / name)) is None, (name, emp.decode_check(str(tmp_path / name)))
    (tmp_path / "short.mrc").write_bytes(good[:-100])             # cut short: damaged
    assert "cut short" in emp.decode_check(str(tmp_path / "short.mrc"))
    (tmp_path / "short4.st").write_bytes(cases["fourbit.st"][:-10])
    assert emp.decode_check(str(tmp_path / "short4.st")) is not None
    b = bytearray(good)
    b[0:16] = struct.pack("<4i", -5, 32, 1, 2)                    # garbage header
    (tmp_path / "bad.mrc").write_bytes(bytes(b))
    assert emp.decode_check(str(tmp_path / "bad.mrc")) is not None
    b[0:16] = struct.pack("<4i", 32, 32, 1, 77)                   # no MRC mode
    (tmp_path / "badmode.mrc").write_bytes(bytes(b))
    assert emp.decode_check(str(tmp_path / "badmode.mrc")) is not None


def test_decode_check_catches_a_broken_page_chain(tmp_path):
    """A TIFF whose first next-page pointer points past the end reads as a one-page file without an error (tifffile
    only logs it): decode_check calls it damaged."""
    import struct

    import numpy as np
    import tifffile
    p = tmp_path / "m.tif"
    tifffile.imwrite(str(p), np.zeros((3, 32, 32), np.uint8))
    assert emp.decode_check(str(p)) is None
    with tifffile.TiffFile(str(p)) as tf:
        off, bo = tf.pages[0].offset, tf.byteorder
    b = bytearray(p.read_bytes())
    n, = struct.unpack(bo + "H", b[off:off + 2])
    b[off + 2 + 12 * n:off + 6 + 12 * n] = struct.pack(bo + "I", len(b) + 10_000)
    p.write_bytes(bytes(b))
    assert emp.decode_check(str(p)) is not None


def test_download_without_os_pwrite(server, tmp_path, monkeypatch):
    """Windows Python has no os.pwrite: every segment's first write raised AttributeError and the download failed.
    The writes fall back to seek + write on the segment's own descriptor (under the file's lock)."""
    import os as _os
    _entry(server, n_movies=2, size=200_000)
    monkeypatch.delattr(_os, "pwrite", raising=False)
    r, _ = _run(server, tmp_path / "d", files=["data"], connections=3)
    assert not r["errors"] and r["progress"]["state"] == "done"
    for rel, body in server.body.items():
        if rel.startswith("data/"):
            assert (tmp_path / "d" / rel).read_bytes() == body, rel


def test_a_file_checked_without_a_checksum_is_hashed_when_one_is_published(server, tmp_path):
    """A file fetched and checked by size (no checksum published then) and fetched again into the same destination
    once a sha256 list names it: it is hashed against that list, not recorded with the published digest unread; a file
    that differs is fetched again."""
    server.put("data/x.bin", os.urandom(90_000))
    r, _ = _run(server, tmp_path / "d", files=["data/x.bin"])
    assert not r["errors"] and {f["path"]: f for f in r["files"]}["data/x.bin"]["check"] == "size"
    new = os.urandom(90_000)                                    # (same size: the stored size and mtime still match)
    server.put("data/x.bin", new)
    server.put("sha256sum.txt", f"{hashlib.sha256(new).hexdigest()}  data/x.bin\n".encode())
    emp._lists.clear()                                          # (the root's listing again: the new sha256 list)
    r, _ = _run(server, tmp_path / "d", files=["data/x.bin"])
    assert not r["errors"], r["errors"]
    rec = {f["path"]: f for f in r["files"]}["data/x.bin"]
    local = (tmp_path / "d" / "data" / "x.bin").read_bytes()
    assert rec["check"] == "sha256" and rec["sha256"] == hashlib.sha256(local).hexdigest()
    assert local == new
    n = server.served                                           # verified once: a third run reads nothing
    r, _ = _run(server, tmp_path / "d", files=["data/x.bin"])
    assert server.served == n and {f["path"]: f for f in r["files"]}["data/x.bin"]["sha256"] == hashlib.sha256(new).hexdigest()


def test_a_checksum_list_that_fails_is_an_error_of_the_download(server, tmp_path, monkeypatch):
    """The data file arrives but the entry's checksum list cannot be fetched: the download names that failure (it is
    not done with nothing failed), and the data file is recorded as checked by size, not by a checksum."""
    _entry(server, n_movies=1, size=100_000)
    server.fail["10204/md5sum.txt"] = 10 ** 6                       # https never gives it
    monkeypatch.setattr(emp, "RETRIES", 2)
    monkeypatch.setattr(emp, "_pause", lambda stop, t: stop.is_set())
    r, _ = _run(server, tmp_path / "d", files=["data/m000.xml"], ftp_fallback=False)
    assert any("md5sum.txt" in e for e in r["errors"]), r["errors"]
    assert r["progress"]["state"] == "failed"
    assert {f["path"]: f for f in r["files"]}["data/m000.xml"]["check"] == "size"


def test_a_restart_with_one_connection_does_not_wait_for_itself(server, tmp_path, monkeypatch):
    """connections 1, a cut file resumed from a host that answers the range with the whole file, two more files queued
    behind it: the one worker starts that file again itself (it waited for room in the queue only it empties)."""
    _entry(server, n_movies=3, size=300_000)
    part = tmp_path / "d" / "data" / "m000.tif.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(server.body["data/m000.tif"][:200_000])
    (tmp_path / "d" / "data" / "m000.tif.part.json").write_text(json.dumps(dict(
        size=300_000, etag="", segments=[[0, 300_000, 200_000]], url="x")))
    server.ranges = False
    first = []
    chunks0 = emp._chunks_https

    def slow_first(f, seg, stop):                               # (the queue fills behind the first file)
        if not first and f.rel.endswith("m000.tif"):
            first.append(1)
            time.sleep(1.0)
        return chunks0(f, seg, stop)
    monkeypatch.setattr(emp, "_chunks_https", slow_first)
    out, stop = {}, threading.Event()

    def go():
        try:
            out["r"] = _run(server, tmp_path / "d", files=["data/*.tif"], connections=1, stop=stop)[0]
        except emp.Stopped:
            out["stopped"] = True
    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(HANG_S)
    stop.set()
    assert "r" in out, "the download did not end"
    assert not out["r"]["errors"], out["r"]["errors"]
    for k in range(3):
        assert (tmp_path / "d" / "data" / f"m00{k}.tif").read_bytes() == server.body[f"data/m00{k}.tif"]


def test_mcp_help_says_which_front_end_fills_the_motion_values():
    """The EMPIAR values reach the dashboard's Motion & CTF form only (/api/project/context); MCP new_job does not
    apply them, and download_empiar's help says to give them, by their setting names."""
    import ast
    import dataclasses
    from celeris.pipeline_settings import MotionSettings
    src = open(os.path.join(os.path.dirname(emp.__file__), "mcp_server.py"), encoding="utf-8").read()
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "download_empiar")
    doc = " ".join(ast.get_docstring(fn).split())
    assert "MotionCtf takes EMPIAR's values" not in doc and "new_job here does not fill them" in doc
    names = {f.name for f in dataclasses.fields(MotionSettings)}
    assert {"apix", "kv", "cs_mm", "dose_total"} <= names
    assert all(n in doc for n in ("apix", "kv", "cs_mm", "dose_total"))


def test_a_legacy_record_of_a_file_older_than_the_record_is_trusted(server, tmp_path, monkeypatch):
    """After an upgrade, .verified.json records written before SETTLED existed (three fields) were all checked again
    once: a resume read every file through (published checksums over the whole file, every TIFF page decoded) - hundreds
    of GB. A record says nothing of when it was written, but the record file's mtime is no earlier than any of its
    entries: an entry whose file's mtime is SETTLE_S or more older than that was settled when it was remembered and
    is trusted; one closer to it is read again (test above)."""
    _entry(server, n_movies=2, size=200_000)
    d = tmp_path / "d"
    r, _ = _run(server, d, files=["data/*.tif"])
    assert not r["errors"]
    vf = d / ".verified.json"
    rec = json.loads(vf.read_text())
    old = time.time_ns() - int(10e9)
    rec.pop(emp._tut.ANCHOR, None)
    rec.pop(emp.ENTRY_KEY, None)
    for k in list(rec):
        f = d / k
        os.utime(f, ns=(old, old))
        st = os.stat(f)
        rec[k] = [st.st_size, st.st_mtime_ns, rec[k][2]]               # (the three fields of an older version)
    vf.write_text(json.dumps(rec))
    checked = []
    chk0 = emp._check
    monkeypatch.setattr(emp, "_check", lambda rel, *a, **k: (checked.append(rel), chk0(rel, *a, **k))[1])
    server.requests.clear()
    r, _ = _run(server, d, files=["data/*.tif"])
    assert not r["errors"] and not [q for m, q, h in server.requests if m == "GET" and q.endswith(".tif")]
    assert not [c for c in checked if c.endswith(".tif")], checked


def test_no_file_time_is_set_back(server, tmp_path, monkeypatch):
    """A downloaded file's mtime is never changed (it was set SETTLE_S back before its check: an incremental scan with a
    cutoff missed a file published just after it, and the aspera path set back a file in place after a failed
    transfer, before its check). Its check waits until the mtime is SETTLE_S old instead; it is remembered as settled
    and not read again by a resume."""
    _entry(server, n_movies=2, size=300_000)
    touched = []
    utime0 = os.utime
    monkeypatch.setattr(emp.os, "utime", lambda p, *a, **k: (touched.append(str(p)), utime0(p, *a, **k))[1])
    t = time.time_ns()
    d = tmp_path / "d"
    r, _ = _run(server, d, files=["data/*.tif"], connections=4)
    # (the download's lock is renewed every LOCK_BEAT_S - 60 s - by design: a slow runner's download outlasts that)
    assert not r["errors"] and not [x for x in touched if str(d) in x and os.path.basename(x) != emp.LOCK], touched
    rec = json.loads((d / ".verified.json").read_text())
    for k in ("data/m000.tif", "data/m001.tif"):
        st = os.stat(d / k)
        assert st.st_mtime_ns >= t - int(0.05e9) and rec[k][1] == st.st_mtime_ns and rec[k][3] == emp.SETTLED, rec[k]
    checked = []
    chk0 = emp._check
    monkeypatch.setattr(emp, "_check", lambda rel, *a, **k: (checked.append(rel), chk0(rel, *a, **k))[1])
    r, _ = _run(server, d, files=["data/*.tif"], connections=4)
    assert not r["errors"] and not [c for c in checked if c.endswith(".tif")], checked


@NO_SH
def test_aspera_sets_no_file_time_back(server, tmp_path, monkeypatch):
    """The aspera path too: after a dropped session and its resume, no file's mtime is changed (a file in place after a
    failed transfer was set back before its check), and the files are remembered as settled."""
    _entry(server, n_movies=2, size=300_000)
    ascp, key = _ascp(tmp_path, server, monkeypatch)
    monkeypatch.setenv("FAKE_ASCP_FAIL_ONCE", str(tmp_path / "failed.flag"))
    monkeypatch.setattr(emp, "_pause", lambda stop, t: stop.is_set())
    touched = []
    utime0 = os.utime
    monkeypatch.setattr(emp.os, "utime", lambda p, *a, **k: (touched.append(str(p)), utime0(p, *a, **k))[1])
    d = tmp_path / "d"
    r, _ = _run(server, d, files=["data/*.tif"], method="aspera", ascp=ascp, aspera_key=key)
    assert not r["errors"], r["errors"]
    # (the download's lock is renewed every LOCK_BEAT_S - 60 s - by design: a slow runner's download outlasts that)
    assert not [x for x in touched if str(d) in x and os.path.basename(x) != emp.LOCK], touched
    rec = json.loads((d / ".verified.json").read_text())
    assert all(rec[k][3] == emp.SETTLED and rec[k][1] == os.stat(d / k).st_mtime_ns
               for k in ("data/m000.tif", "data/m001.tif")), rec


def test_checks_run_when_no_thread_can_be_started(server, tmp_path, monkeypatch):
    """The settled checks' pool cannot start a thread (the process at its limit): each check runs on the scheduler's
    thread instead - a failed start ended the scheduler and the download reported done with no files and no error."""
    _entry(server, n_movies=2, size=300_000)
    real = emp.ThreadPoolExecutor

    class NoThreads(real):
        def __init__(self, *a, **k):
            self.no = k.get("thread_name_prefix") == "empiar-check"
            super().__init__(*a, **k)

        def submit(self, *a, **k):
            if self.no:
                raise RuntimeError("can't start new thread")
            return super().submit(*a, **k)
    monkeypatch.setattr(emp, "ThreadPoolExecutor", NoThreads)
    d = tmp_path / "d"
    r, _ = _run(server, d, files=["data/*.tif"], connections=4)
    assert not r["errors"], r["errors"]
    for k in ("data/m000.tif", "data/m001.tif"):
        assert (d / k).read_bytes() == server.body[k]


def test_stop_drops_the_checks_not_begun(tmp_path, monkeypatch):
    """Stopped, the checks still waiting for their files to settle are dropped, not run at once (a backlog of TIFF
    checks, each decoding every page, held the stop): each file's .part and record are complete for a resume."""
    ran = []
    stop = threading.Event()
    p = tmp_path / "x.part"
    p.write_bytes(b"x")
    monkeypatch.setattr(emp, "_settle_due", lambda path, ver=None: time.time() + 5)
    s = emp._Settle(ran.append, 2, stop)
    for k in range(5):
        s.put(k, str(p))
    stop.set()
    t0 = time.perf_counter()
    s.close()
    assert ran == [] and time.perf_counter() - t0 < 2.0


def test_settling_reads_the_file_servers_clock(tmp_path):
    """A file server whose clock is 5 s behind stamps a file just written 5 s in the past: on this clock alone it
    looked settled at once. Its clock is measured once per download (a file made in the folder) and mtimes are read
    against it."""
    assert abs(emp._fs_offset_ns(str(tmp_path))) < 1e9
    assert not [x for x in os.listdir(tmp_path) if x.startswith(".celeris_clock")]
    p = tmp_path / "f.bin"
    p.write_bytes(b"x")
    behind = time.time_ns() - int(5e9)
    os.utime(p, ns=(behind, behind))
    real = emp._fs_offset_ns
    emp._fs_offset_ns = lambda d: -int(5e9)                       # (the folder's server: 5 s behind)
    try:
        ver = type("V", (), {"clock_ns": 0})()
        due = emp._settle_due(str(p), ver)
    finally:
        emp._fs_offset_ns = real
    assert due - time.time() > 0.8 * emp.SETTLE_S
    assert emp._settle_due(str(p)) <= time.time()


def test_a_check_runs_once_and_not_after_a_stop(tmp_path, monkeypatch):
    """A pool whose thread could not start may have queued the check already (CPython queues before it starts the
    thread): the check run inline then ran again from the queue, on a renamed .part. Checks queued in the pool do not
    begin after a stop."""
    p = tmp_path / "x.part"
    p.write_bytes(b"x")
    monkeypatch.setattr(emp, "_settle_due", lambda path, ver=None: time.time())
    real = emp.ThreadPoolExecutor

    class QueuedThenFailed(real):
        def submit(self, *a, **k):
            super().submit(*a, **k)
            raise RuntimeError("can't start new thread")
    monkeypatch.setattr(emp, "ThreadPoolExecutor", QueuedThenFailed)
    ran = []
    s = emp._Settle(ran.append, 2, threading.Event())
    s.put("a", str(p))
    s.close()
    assert ran == ["a"]
    monkeypatch.setattr(emp, "ThreadPoolExecutor", real)
    stop, gate, ran = threading.Event(), threading.Event(), []

    def run(f):
        ran.append(f)
        gate.wait(10)
    s = emp._Settle(run, 1, stop)
    s.put("first", str(p))
    s.put("second", str(p))
    t0 = time.time()
    while not ran and time.time() - t0 < HANG_S:
        time.sleep(0.01)
    time.sleep(0.2)                                               # (the second is queued in the pool behind the first)
    stop.set()
    gate.set()
    s.close()
    assert ran == ["first"]


def test_stale_parts_go_before_anything_is_fetched(tmp_path):
    """The space check counts the .part files a start removes as free; they are removed when the download begins,
    before the checksum list or any other file is fetched (removed only as each file came up, the first files could
    run out of the space they were counted to give)."""
    d = tmp_path / "d"
    (d / "data").mkdir(parents=True)
    a, b, c = d / "data" / "a.tif.part", d / "data" / "b.tif.part", d / "data" / "c.tif.part"
    a.write_bytes(bytes(1000))                                    # its record, another size: removed
    (d / "data" / "a.tif.part.json").write_text(json.dumps(dict(size=4000, etag="", segments=[[0, 4000, 1000]])))
    b.write_bytes(bytes(1000))                                    # its record, same size: kept (resumed)
    (d / "data" / "b.tif.part.json").write_text(json.dumps(dict(size=5000, etag="", segments=[[0, 5000, 1000]])))
    c.write_bytes(bytes(1000))                                    # no record: not Celeris's, kept
    items = [emp.Item(f"data/{n}.tif", False, 5000, False) for n in "abc"]
    assert emp.stale_part_bytes(str(d), items) >= 1000 and emp.space(str(d), items, "aspera")["reclaim_bytes"] == 0
    emp._remove_stale_parts(str(d), items)
    assert not a.exists() and not (d / "data" / "a.tif.part.json").exists()
    assert b.exists() and (d / "data" / "b.tif.part.json").exists() and c.read_bytes() == bytes(1000)


def test_every_check_runs_though_object_ids_are_reused(tmp_path, monkeypatch):
    """_Settle ran each check once by id(f); CPython gives a freed object's id to the next one, so a later file's check
    was taken as done and skipped (one of 500 in a download), and the download reported done with that file still a
    .part."""
    p = tmp_path / "x.part"
    p.write_bytes(b"x")
    monkeypatch.setattr(emp, "_settle_due", lambda path, ver=None: time.time())
    ran = []
    s = emp._Settle(lambda f: ran.append(1), 4, threading.Event())
    for k in range(200):                                          # (each made after the last one's check: freed)
        s.put(object(), str(p))                                   # (referenced by the scheduler alone)
        t0 = time.time()
        while len(ran) <= k and time.time() - t0 < HANG_S:
            time.sleep(0.001)
        if len(ran) <= k:
            break
    s.close()
    assert len(ran) == 200, len(ran)


def test_startup_cleanup_never_leaves_the_destination(tmp_path):
    """The .part files a start removes are removed only inside the download folder: data/ a link to an archive
    elsewhere, its .part there stays (the file itself is refused as outside the folder, as _File refuses it)."""
    arch = tmp_path / "archive"
    arch.mkdir()
    (arch / "m.tif.part").write_bytes(b"keep")
    d = tmp_path / "d"
    d.mkdir()
    try:
        os.symlink(str(arch), str(d / "data"), target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("no symbolic links here")
    items = [emp.Item("data/m.tif", False, 5000, False)]
    assert emp.stale_part_bytes(str(d), items) == 0
    emp._remove_stale_parts(str(d), items)
    assert (arch / "m.tif.part").read_bytes() == b"keep"


def test_a_legacy_entry_stays_unsettled_when_the_record_is_written_later(tmp_path):
    """An older version's entry whose file was written within SETTLE_S of the record file is checked again - also in a
    later run, after this run wrote the record (its mtime moved on with an unrelated file's check): the record's time
    is kept in the record as this version first found it, not read from the file again."""
    d = tmp_path / "d"
    (d / "data").mkdir(parents=True)
    f = d / "data" / "t.tif"
    f.write_bytes(b"x" * 100)
    st = os.stat(f)
    (d / ".verified.json").write_text(json.dumps({"data/t.tif": [st.st_size, st.st_mtime_ns, emp.DECODED]}))
    ver = emp._tut._Verified(str(d))
    v = ver.d["data/t.tif"]
    assert not emp._settled_then(ver, v)
    g = d / "data" / "u.tif"
    g.write_bytes(b"y")
    ver.add("data/u.tif", str(g), emp.DECODED, mark=emp.SETTLED)         # (this run's write of another entry)
    later = time.time_ns() + int(10e9)
    os.utime(d / ".verified.json", ns=(later, later))
    ver2 = emp._tut._Verified(str(d))
    assert not emp._settled_then(ver2, ver2.d["data/t.tif"])


def test_a_clock_step_back_does_not_hold_the_checks(tmp_path, monkeypatch):
    """The scheduler waits on the monotonic clock: the wall clock stepped back an hour after a file was put (NTP), its
    check waited that hour and close() / Stop with it."""
    p = tmp_path / "x.part"
    p.write_bytes(b"x")
    real = time

    class Stepped:
        offset = 0.0

        def __getattr__(self, k):
            return getattr(real, k)

        def time(self):
            return real.time() + self.offset
    fake = Stepped()
    monkeypatch.setattr(emp, "time", fake)
    monkeypatch.setattr(emp, "_settle_due", lambda path, ver=None: fake.time() + 0.2)
    ran = []
    s = emp._Settle(ran.append, 2, threading.Event())
    s.put("a", str(p))
    fake.offset = -3600.0
    t = threading.Thread(target=s.close, daemon=True)
    t.start()
    t.join(HANG_S)
    assert not t.is_alive() and ran == ["a"]


def test_settling_reads_each_folders_clock(tmp_path, monkeypatch):
    """A sub-folder on another file server whose clock is an hour ahead: its files' mtimes are read against that
    folder's clock (measured once per folder), not the destination's - each file waited the longest settling wait
    (aspera: 2 s a file after the transfer)."""
    sub = tmp_path / "data"
    sub.mkdir()
    ahead = int(3600e9)
    monkeypatch.setattr(emp, "_fs_offset_ns", lambda d: ahead if os.path.basename(d) == "data" else 0)
    p = sub / "m.tif"
    p.write_bytes(b"x")
    m = time.time_ns() + ahead - int(5e9)                         # (written 5 s ago on that server's clock)
    os.utime(p, ns=(m, m))
    ver = type("V", (), {"clock_ns": 0})()
    assert emp._settle_due(str(p), ver) <= time.time()
    m = time.time_ns() + ahead                                    # (written just now there: due SETTLE_S from now;
    os.utime(p, ns=(m, m))                                        # read on this clock it is an hour ahead: due now)
    assert emp._settle_due(str(p), ver) - time.time() > 0.8 * emp.SETTLE_S


def test_a_file_stamped_just_ahead_of_this_clock_is_remembered(tmp_path, monkeypatch):
    """A file whose mtime is a few ms ahead of now on its folder's clock (Linux 5.15 + ext4 stamps in 4 ms steps, and
    the probe of the folder's clock reads up to a step behind) waited SETTLE_S from now, short of SETTLE_S past its
    mtime: checked but not remembered (test_aspera_sets_no_file_time_back failed 4 of 16 runs on such a host). It
    waits until its mtime is SETTLE_S old; one that cannot be within SETTLE_WAIT_MAX is checked at once."""
    monkeypatch.setattr(emp, "SETTLE_S", 0.3)
    monkeypatch.setattr(emp, "_fs_offset_ns", lambda d: 0)
    p = tmp_path / "f.bin"
    p.write_bytes(b"x" * 10)
    ahead = time.time_ns() + 50_000_000                           # (50 ms: more than any delay before the wait)
    os.utime(p, ns=(ahead, ahead))
    ver = emp._tut._Verified(str(tmp_path))
    emp._settle_wait(str(p), threading.Event(), ver)
    emp._remember(ver, "f.bin", str(p), "size", emp._begin(str(p), ver))
    assert len(ver.d.get("f.bin") or []) > 3 and ver.d["f.bin"][3] == emp.SETTLED, ver.d
    far = time.time_ns() + int(3600e9)                            # (an hour ahead: never settled in the cap's time)
    os.utime(p, ns=(far, far))
    assert emp._settle_due(str(p), ver) <= time.time()


def test_a_clock_step_during_put_waits_no_longer_than_the_cap(tmp_path, monkeypatch):
    """A due an hour out (a wall-clock step while the file was looked at) is held to SETTLE_WAIT_MAX on the monotonic
    clock: the check runs and close() returns."""
    p = tmp_path / "x.part"
    p.write_bytes(b"x")
    monkeypatch.setattr(emp, "SETTLE_WAIT_MAX", 0.3)
    monkeypatch.setattr(emp, "_settle_due", lambda path, ver=None: time.time() + 3600)
    ran = []
    s = emp._Settle(ran.append, 2, threading.Event())
    s.put("a", str(p))
    t = threading.Thread(target=s.close, daemon=True)
    t.start()
    t.join(HANG_S)
    assert not t.is_alive() and ran == ["a"]


def test_a_folder_whose_clock_cannot_be_read_is_taken_as_behind(tmp_path, monkeypatch):
    """No probe file can be made in a folder (read-only mount): its clock is taken as UNKNOWN_CLOCK_S behind, not as
    the destination's, so a file just written there is never remembered as settled."""
    sub = tmp_path / "ro"
    sub.mkdir()
    monkeypatch.setattr(emp, "_fs_offset_ns", lambda d: None)
    ver = type("V", (), {"clock_ns": int(10e9)})()
    assert emp._clock_ns(ver, str(sub / "f")) <= -int(emp.UNKNOWN_CLOCK_S * 1e9)


def test_cleanup_unlinks_through_no_link(tmp_path):
    """_unlink_inside opens each folder without following links: a data/ swapped for a link after the check removes
    nothing outside the destination."""
    if not hasattr(os, "O_NOFOLLOW") or os.unlink not in os.supports_dir_fd:
        pytest.skip("folders cannot be opened without following links here")
    arch = tmp_path / "archive"
    arch.mkdir()
    (arch / "m.tif.part").write_bytes(b"keep")
    d = tmp_path / "d"
    d.mkdir()
    os.symlink(str(arch), str(d / "data"), target_is_directory=True)
    with pytest.raises(OSError):
        emp._unlink_inside(str(d), "data/m.tif.part")
    assert (arch / "m.tif.part").read_bytes() == b"keep"
    (d / "x.part").write_bytes(b"x")
    emp._unlink_inside(str(d), "x.part")
    assert not (d / "x.part").exists()


def test_the_record_anchor_is_never_a_file_name(tmp_path):
    """The record's own time is kept under a key no relative file name can be: a file named like it keeps its entry."""
    assert emp._tut.ANCHOR.startswith("/")
    d = tmp_path / "d"
    d.mkdir()
    (d / ".written_ns").write_bytes(b"x")
    st = os.stat(d / ".written_ns")
    (d / ".verified.json").write_text(json.dumps({".written_ns": [st.st_size, st.st_mtime_ns, emp.DECODED]}))
    ver = emp._tut._Verified(str(d))
    assert isinstance(ver.d[".written_ns"], list)


# ------------------------------------------------------------------------------------- further checks
def test_a_resume_never_joins_two_versions_of_a_file(server, tmp_path):
    """A partial whose bytes came from an older copy of the file: 4 bytes of AAAABBBB, then the host's copy became
    CCCCDDDD. Resumed with a range and no If-Range, AAAA + DDDD was reported complete. Partial bytes are bound to the
    validator of the answer that brought them; when none was kept, the file is fetched from the start."""
    server.put("data/meta.xml", b"AAAABBBB")
    server.put("data/meta2.xml", b"EEEEFFFF")                     # (listed now: listings are kept)
    d = tmp_path / "d"
    (d / "data").mkdir(parents=True)
    (d / "data" / "meta.xml.part").write_bytes(b"AAAA")
    (d / "data" / "meta.xml.part.json").write_text(json.dumps(dict(size=8, etag="", segments=[[0, 8, 4]], url="x")))
    server.put("data/meta.xml", b"CCCCDDDD")
    r, _ = _run(server, d, files=["data/meta.xml"])
    assert not r["errors"] and (d / "data" / "meta.xml").read_bytes() == b"CCCCDDDD"
    # bytes this version fetched carry their validator: the host's copy changed meanwhile, fetched from the start
    srv_etag = None
    f = emp._File(emp.Item("data/meta2.xml", False, 8, False), str(d), EID)
    f.plan(1, None)
    seg = f.segs[0]
    for b in emp._chunks_https(f, seg, threading.Event()):
        with open(f.part, "r+b") as fh:
            fh.write(b[:4])
        seg[2] = 4
        break
    f.save(force=True)
    srv_etag = json.loads((d / "data" / "meta2.xml.part.json").read_text())
    assert srv_etag.get("validator"), srv_etag
    time.sleep(0.01)
    server.put("data/meta2.xml", b"GGGGHHHH")
    r, _ = _run(server, d, files=["data/meta2.xml"])
    assert not r["errors"] and (d / "data" / "meta2.xml").read_bytes() == b"GGGGHHHH"


def test_a_checkpoint_taken_before_a_reset_is_never_published_after_it(server, tmp_path, monkeypatch):
    """A segment's record captured before another worker reset the file (the host ignored a range) and written after
    it: the resume took the 4 bytes it named as there - zeros in the truncated .part - and fetched only the rest."""
    body = os.urandom(200_000)
    server.put("data/blob.bin", body)
    d = tmp_path / "d"
    f = emp._File(emp.Item("data/blob.bin", False, 200_000, False), str(d), EID)
    f.plan(2, lambda: emp._head(f.https))
    assert len(f.segs) == 2
    with open(f.part, "r+b") as fh:
        fh.write(body[:4])
    f.segs[0][2] = 4
    entered, go = threading.Event(), threading.Event()
    real = emp._durable

    def slow(path, text):
        if path.endswith(".part.json") and not entered.is_set():
            entered.set()
            go.wait(HANG_S)
        return real(path, text)
    monkeypatch.setattr(emp, "_durable", slow)
    a = threading.Thread(target=f.save, kwargs=dict(force=True))
    a.start()
    assert entered.wait(HANG_S)
    b = threading.Thread(target=f.reset_single, args=(f.gen,))
    b.start()
    b.join(0.5)
    go.set()
    a.join(HANG_S)
    b.join(HANG_S)
    monkeypatch.setattr(emp, "_durable", real)
    r, _ = _run(server, d, files=["data/blob.bin"], connections=2)
    assert not r["errors"] and (d / "data" / "blob.bin").read_bytes() == body


def test_a_record_past_the_parts_length_is_not_resumed(server, tmp_path):
    """Recorded bytes beyond the .part's length (truncated after the record) are never taken as there."""
    body = os.urandom(200_000)
    server.put("data/blob.bin", body)
    d = tmp_path / "d"
    (d / "data").mkdir(parents=True)
    (d / "data" / "blob.bin.part").write_bytes(body[:1000])
    (d / "data" / "blob.bin.part.json").write_text(json.dumps(dict(
        size=200_000, etag="", segments=[[0, 100_000, 50_000], [100_000, 200_000, 0]], url="x")))
    r, _ = _run(server, d, files=["data/blob.bin"], connections=2)
    assert not r["errors"] and (d / "data" / "blob.bin").read_bytes() == body


def test_one_folder_holds_one_entrys_files(server, tmp_path):
    """Two entries into one folder: the second was answered with the first's files (same names, no published
    checksum) and no request. A folder holding one entry's download is refused for another."""
    server.put("data/metadata.xml", b"entry-A1")
    other = os.path.join(server.root, "10205", "data")
    os.makedirs(other)
    with open(os.path.join(other, "metadata.xml"), "wb") as fh:
        fh.write(b"entry-B2")
    d = tmp_path / "d"
    r, _ = _run(server, d, files=["data/metadata.xml"])
    assert not r["errors"]
    sel = emp.select("10205", ["data/metadata.xml"])
    with pytest.raises(emp.DownloadError, match="EMPIAR-10204"):
        emp.download("10205", sel["files"], str(d), _settings(entry="10205"), log=lambda *a: None)
    assert (d / "data" / "metadata.xml").read_bytes() == b"entry-A1"
    r, _ = _run(server, d, files=["data/metadata.xml"])            # (the same entry again: fine)
    assert not r["errors"]


def test_a_segment_queued_before_a_restart_is_dropped(server, tmp_path):
    """The host ignored a range: the file restarted as one segment while segments of the old plan were queued; one of
    those read segment 2 of a one-segment file (IndexError) and failed a download that went on right."""
    body = os.urandom(300_000)
    server.put("data/blob.bin", body)
    f = emp._File(emp.Item("data/blob.bin", False, 300_000, False), str(tmp_path / "d"), EID)
    f.plan(4, lambda: emp._head(f.https))
    assert len(f.segs) > 2
    f.reset_single(f.gen)
    prog = emp.Progress(1, 300_000, "https")
    assert emp._fetch_segment(f, 2, f.gen, threading.Event(), prog, False, "https") is False


def test_a_warning_of_another_files_check_does_not_fail_this_one(tmp_path, monkeypatch):
    """tifffile's warnings are global: one logged by a damaged TIFF's check on another thread failed a valid one (and
    its partial was removed)."""
    import logging

    import numpy as np
    import tifffile
    p = tmp_path / "ok.tif"
    tifffile.imwrite(str(p), np.zeros((2, 16, 16), np.uint16))
    real = tifffile.TiffFile

    class Noisy(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            t = threading.Thread(target=lambda: logging.getLogger("tifffile").warning("TiffPages: invalid page offset"))
            t.start()
            t.join()
    monkeypatch.setattr(tifffile, "TiffFile", Noisy)
    assert emp.decode_check(str(p)) is None


def test_the_disk_check_credits_only_files_a_start_keeps(tmp_path):
    """A 1,000-byte file under a rounded 800-byte listing is fetched again (its exact size differs): not credited."""
    d = tmp_path / "d"
    (d / "data").mkdir(parents=True)
    (d / "data" / "f.bin").write_bytes(b"x" * 1000)
    assert emp.present_bytes(str(d), [emp.Item("data/f.bin", False, 800, True)]) == 0
    assert emp.present_bytes(str(d), [emp.Item("data/f.bin", False, 1000, True)]) == 1000
    (d / "data" / "g.bin").write_bytes(b"x" * 1_200_000)                # ("1.1M": within its rounding)
    assert emp.present_bytes(str(d), [emp.Item("data/g.bin", False, int(1.1 * (1 << 20)), True)]) == 1_200_000


def test_a_link_below_the_folder_counts_no_partial_as_free(tmp_path):
    """data/ a link to a folder inside the destination: the cleanup follows no link, so its partials do not count as
    space a start frees either (the check passed and the first file met a full disk)."""
    d = tmp_path / "d"
    (d / "stored").mkdir(parents=True)
    (d / "stored" / "m.tif.part").write_bytes(b"x" * 100)
    try:
        os.symlink(str(d / "stored"), str(d / "data"), target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("no symbolic links here")
    assert emp.stale_part_bytes(str(d), [emp.Item("data/m.tif", False, 5000, False)]) == 0


def test_a_clock_step_during_the_probe_measures_nothing(tmp_path, monkeypatch):
    """The wall clock stepped back an hour between the probe's start and its read: the offset would be off by the
    step (a fresh file taken as settled); not measured (a folder of unknown clock)."""
    real = time.time_ns
    calls = [0]

    def stepped():
        calls[0] += 1
        return real() - (int(3600e9) if calls[0] > 1 else 0)
    monkeypatch.setattr(emp.time, "time_ns", stepped)
    assert emp._fs_offset_ns(str(tmp_path)) is None


def test_parallel_segments_only_with_a_validator(server, tmp_path):
    """Segments of one file fetched at once can come from two copies when nothing names the copy (no ETag): one
    segment then."""
    server.put("data/blob.bin", os.urandom(300_000))
    f = emp._File(emp.Item("data/blob.bin", False, 300_000, False), str(tmp_path / "d"), EID)
    f.plan(4, lambda: (300_000, ""))
    assert len(f.segs) == 1
    g = emp._File(emp.Item("data/blob.bin", False, 300_000, False), str(tmp_path / "e"), EID)
    g.plan(4, lambda: (300_000, '"v1"'))
    assert len(g.segs) == 4


def test_a_partial_from_another_url_or_without_validator(server, tmp_path):
    """A record of another URL (a mirror: ETags name versions of one resource) is not resumed; bytes without a
    validator are resumed only when a published checksum checks the whole file."""
    d = tmp_path / "d"
    (d / "data").mkdir(parents=True)
    f = emp._File(emp.Item("data/x.bin", False, 8, False), str(d), EID)
    f.size, f.etag = 8, ""
    (d / "data" / "x.bin.part").write_bytes(b"AAAA")
    side = dict(size=8, etag="", validator='"v"', segments=[[0, 8, 4]], url="https://mirror.example/x.bin")
    assert not f._resumable(side)
    assert f._resumable(dict(side, url=f.https))
    side = dict(size=8, etag="", segments=[[0, 8, 4]], url=f.https)
    assert not f._resumable(side)
    f.sum_checked = True
    assert f._resumable(side)


def test_an_older_versions_folder_is_claimed_by_its_manifest(server, tmp_path):
    """A folder written before .verified.json named its entry: its EMPIAR-<id>_manifest.json says whose it is."""
    other = os.path.join(server.root, "10205", "data")
    os.makedirs(other)
    with open(os.path.join(other, "metadata.xml"), "wb") as fh:
        fh.write(b"entry-B2")
    d = tmp_path / "d"
    d.mkdir()
    (d / "EMPIAR-10204_manifest.json").write_text(json.dumps(dict(entry="EMPIAR-10204", files=[])))
    sel = emp.select("10205", ["data/metadata.xml"])
    with pytest.raises(emp.DownloadError, match="EMPIAR-10204"):
        emp.download("10205", sel["files"], str(d), _settings(entry="10205"), log=lambda *a: None)


def test_the_disk_check_credits_a_verified_file_at_its_size(tmp_path):
    """A file .verified.json holds at its size and mtime is kept by a start whatever an older listing said."""
    d = tmp_path / "d"
    (d / "data").mkdir(parents=True)
    f = d / "data" / "f.bin"
    f.write_bytes(b"x" * 1300)
    st = os.stat(f)
    (d / ".verified.json").write_text(json.dumps({"data/f.bin": [1300, st.st_mtime_ns, "size", emp.SETTLED]}))
    assert emp.present_bytes(str(d), [emp.Item("data/f.bin", False, 1100, True)]) == 1300


# ------------------------------------------------------------------------------------- concurrency (0.4 candidate)
def test_two_entries_claim_one_empty_folder_at_once(tmp_path, monkeypatch):
    """Two jobs (two processes: each its own record and lock) start in one empty folder at the same moment: both read
    no owner and both claimed it, then wrote and removed the same .part files. One claim wins, the other is refused."""
    import contextlib
    d = tmp_path / "d"
    d.mkdir()
    v1, v2 = emp._tut._Verified(str(d)), emp._tut._Verified(str(d))
    bar = threading.Barrier(2, timeout=2)
    real = emp._tut._atomic

    def both(path, text):
        with contextlib.suppress(threading.BrokenBarrierError):
            bar.wait()
        return real(path, text)
    monkeypatch.setattr(emp._tut, "_atomic", both)
    out = {}

    def go(ver, e):
        try:
            emp._claim(ver, str(d), e)
            out[e] = "ok"
        except emp.DownloadError:
            out[e] = "refused"
    ts = [threading.Thread(target=go, args=(v1, "10204")), threading.Thread(target=go, args=(v2, "10205"))]
    for t in ts:
        t.start()
    for t in ts:
        t.join(HANG_S)
    assert sorted(out.values()) == ["ok", "refused"], out


def test_a_folder_being_written_is_refused_to_a_second_download(server, tmp_path):
    """A second download into a folder another one is writing (the same entry: the same .part files) is refused while
    the first runs, and goes on once it has ended."""
    _entry(server, n_movies=1, size=1_500_000)
    server.delay = 0.004
    d = tmp_path / "d"
    stop = threading.Event()

    def first():
        with contextlib.suppress(emp.Stopped):
            _run(server, d, files=["data/*.tif"], stop=stop)
    t = threading.Thread(target=first)
    t.start()
    t0 = time.time()
    while server.served < 100_000 and time.time() - t0 < HANG_S:
        time.sleep(0.01)
    try:
        with pytest.raises(emp.DownloadError, match="another download"):
            _run(server, d, files=["data/*.tif"])
    finally:
        stop.set()
        t.join(HANG_S)
    server.delay = 0.0
    r, _ = _run(server, d, files=["data/*.tif"])
    assert not r["errors"] and (d / "data" / "m000.tif").read_bytes() == server.body["data/m000.tif"]


def test_ftp_fallback_never_joins_https_bytes(server, tmp_path, monkeypatch):
    """Segment 0 fails over https and goes to FTP while segment 1 still writes over https: the file was AAAA + BBBB
    from two copies and passed by its size. A fallback restarts the whole file over FTP; the https segments stop."""
    a, b = b"A" * 200_000, b"B" * 200_000
    server.put("data/blob.bin", a)
    monkeypatch.setattr(emp, "RETRIES", 2)
    monkeypatch.setattr(emp, "_pause", lambda stop, t: stop.is_set())
    real = emp._chunks_https

    def chunks(f, seg, stop):
        if seg[0] == 0:
            raise OSError("dropped")
        it = real(f, seg, stop)

        def slow():
            for x in it:
                time.sleep(0.2)
                yield x
        return slow()
    monkeypatch.setattr(emp, "_chunks_https", chunks)
    monkeypatch.setattr(emp._tut, "_read_ftp", lambda url, off, size, stop: (False, iter([b[off:size]])))
    monkeypatch.setattr(emp, "_ftp_size", lambda url: len(b))
    r, _ = _run(server, tmp_path / "d", files=["data/blob.bin"], connections=2)
    got = (tmp_path / "d" / "data" / "blob.bin").read_bytes()
    assert not r["errors"] and got in (a, b), (got[:4], got[-4:])


def _bounded(server, dest, **k):
    """_run on a thread, stopped after 30 s (a download that cycles for ever must fail the test, not hang it)."""
    out, stop = {}, threading.Event()

    def go():
        try:
            out["r"] = _run(server, dest, stop=stop, **k)[0]
        except Exception as e:                                       # noqa: BLE001
            out["e"] = e
    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(HANG_S)
    if t.is_alive():
        stop.set()
        t.join(10)
        raise AssertionError("the download did not end")
    return out


def test_ftp_fallback_moves_to_ftp_and_restarts_are_bounded(server, tmp_path, monkeypatch):
    """https drops after a partial write and its range retries fail: the fallback reset the file and began over https
    again, for ever (no FTP request). It goes on over FTP; and a host whose answers restart the file every time fails
    the file after a bounded number of restarts."""
    body = os.urandom(100_000)
    server.put("data/m.bin", body)
    monkeypatch.setattr(emp, "RETRIES", 2)
    monkeypatch.setattr(emp, "_pause", lambda stop, t: stop.is_set())

    def chunks(f, seg, stop):
        if seg[2]:
            raise OSError("range refused")
        if f.size is None:                                           # (as the answer's Content-Length tells it)
            f.size = seg[1] = len(body)
        return iter([body[:1000]])                                   # (then the connection closes)
    monkeypatch.setattr(emp, "_chunks_https", chunks)
    ftp = []

    def read_ftp(url, off, size, stop):
        ftp.append(off)
        return False, iter([body[off:size]])
    monkeypatch.setattr(emp._tut, "_read_ftp", read_ftp)
    monkeypatch.setattr(emp, "_ftp_size", lambda url: len(body))
    out = _bounded(server, tmp_path / "d", files=["data/m.bin"])
    assert "r" in out and not out["r"]["errors"] and ftp and out["r"]["via_ftp"] == 1, out
    assert (tmp_path / "d" / "data" / "m.bin").read_bytes() == body

    def restarting(f, seg, stop):
        raise emp._Restart()
    monkeypatch.setattr(emp, "_chunks_https", restarting)
    out = _bounded(server, tmp_path / "e", files=["data/m.bin"], ftp_fallback=False)
    assert "r" in out and len(out["r"]["errors"]) == 1 and "m.bin" in out["r"]["errors"][0], out


def test_a_file_of_unknown_size_never_ends_short_of_its_listing(server, tmp_path, monkeypatch):
    """No size from the host (no Content-Length) and the connection closed after 1,000 bytes: the file was done at
    1,000 bytes. Its listing ("98K") says otherwise: failed, named."""
    body = os.urandom(100_000)
    server.put("data/m.bin", body)
    monkeypatch.setattr(emp, "_chunks_https", lambda f, seg, stop: iter([body[:1000]]))
    r, _ = _run(server, tmp_path / "d", files=["data/m.bin"])
    assert len(r["errors"]) == 1 and "m.bin" in r["errors"][0], r["errors"]
    assert not (tmp_path / "d" / "data" / "m.bin").exists()


def test_an_ended_lock_taken_over_by_two_starts_has_one_holder(tmp_path, monkeypatch):
    """A lock of an ended download, two starts taking it over: A found it ended and, about to set it aside, paused; B
    started meanwhile. Before the folder's gate B could take it over in that pause and A then set B's live lock aside -
    two writers. Under the gate B waits for A's takeover to end, then finds A's live lock: one holds it."""
    from celeris.catalogdb import _host
    d = tmp_path / "d"
    d.mkdir()
    lock = str(d / emp.LOCK)
    with open(lock, "w", encoding="utf-8") as fh:
        json.dump(dict(host=_host(), pid=2 ** 22 + 7, start=1, entry=EID, time=1.0), fh)   # (no such process)
    real_rename = os.rename
    out, threads = {}, []

    def start(name):
        try:
            out[name] = emp._hold(str(d), EID)
        except emp.DownloadError as e:
            out[name + "_refused"] = str(e)

    def rename(src, dst, *a, **k):
        if os.path.abspath(src) == lock and threading.current_thread().name == "A" and not threads:
            t = threading.Thread(target=start, args=("B",), name="B")
            threads.append(t)
            t.start()
            time.sleep(0.5)                                          # (A paused before its takeover; B runs)
            assert "B" not in out and "B_refused" not in out, out    # (B waits on the gate)
        return real_rename(src, dst, *a, **k)
    monkeypatch.setattr(emp.os, "rename", rename)
    a = threading.Thread(target=start, args=("A",), name="A")
    a.start()
    a.join(HANG_S)
    threads[0].join(HANG_S)
    monkeypatch.setattr(emp.os, "rename", real_rename)
    assert "A" in out and "B_refused" in out and "B" not in out, out
    assert emp._read_json(lock) == out["A"][1]


def test_without_file_locks_an_ended_lock_is_not_taken_over(tmp_path, monkeypatch):
    """A file system that cannot lock files: the gate cannot serialise takeovers, so a lock of an ended download is
    refused with what to do, never set aside; a folder without a lock is still taken (O_EXCL)."""
    from celeris.catalogdb import _host
    d = tmp_path / "d"
    d.mkdir()

    @contextlib.contextmanager
    def no_locks(dest):
        yield False
    monkeypatch.setattr(emp, "_gate", no_locks)
    path, me = emp._hold(str(d), EID)
    emp._release(path, me)
    assert not os.path.exists(path)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(host=_host(), pid=2 ** 22 + 7, start=1, entry=EID, time=1.0), fh)
    with pytest.raises(emp.DownloadError, match="cannot lock files"):
        emp._hold(str(d), EID)
    assert emp._read_json(path)["pid"] == 2 ** 22 + 7


@pytest.mark.skipif(sys.platform == "win32", reason="the test renames B's lock while B may still have it open: "
                    "POSIX rename semantics (Windows refuses with a sharing violation)")
def test_a_lock_set_aside_while_a_third_start_takes_the_folder_has_one_holder(tmp_path, monkeypatch):
    """A start setting aside a lock it had read as ended found B's live lock there instead (B had taken the folder
    over meanwhile); while it was aside, C made its own, so the put-back failed and B's lock was gone: B and C both
    held the folder. A lock made is held once it is still there a moment later: one of them holds it."""
    monkeypatch.setattr(emp, "LOCK_CONFIRM_S", 0.5)
    d = tmp_path / "d"
    d.mkdir()
    lock = str(d / emp.LOCK)
    out = {}

    def start(name):
        try:
            out[name] = emp._hold(str(d), EID)
        except emp.DownloadError as e:
            out[name + "_refused"] = str(e)
    b = threading.Thread(target=start, args=("B",))
    b.start()
    t0 = time.time()
    while emp._read_json(lock) is None and time.time() - t0 < HANG_S:
        time.sleep(0.001)
    aside = lock + ".A"
    os.rename(lock, aside)                                            # (A sets B's lock aside, C starts meanwhile)
    c = threading.Thread(target=start, args=("C",))
    c.start()
    t0 = time.time()
    while emp._read_json(lock) is None and time.time() - t0 < HANG_S:
        time.sleep(0.001)
    with contextlib.suppress(OSError):
        os.link(aside, lock)                                          # (A's put-back: C's lock is there)
    os.remove(aside)
    b.join(HANG_S)
    c.join(HANG_S)
    held = [n for n in "BC" if n in out]
    assert len(held) == 1 and f"{'C' if held == ['B'] else 'B'}_refused" in out, out
    assert emp._read_json(lock) == out[held[0]][1]


@pytest.mark.parametrize("size", [200_000, 50_000], ids=["head", "small"])
def test_a_complete_part_of_an_older_copy_is_not_published(server, tmp_path, size):
    """A file restarted from the start (its record's ETag cleared), its GET complete, then Stop before its check: the
    record held the old copy's ETag only as the validator. The host's copy replaced by another of the same size, Resume
    took the record (the empty ETag matched anything) and published the old bytes without a GET - also for a file too
    small to be asked for its size first."""
    old = os.urandom(size)
    server.put("data/blob.bin", old)
    d = tmp_path / "d"
    f = emp._File(emp.Item("data/blob.bin", False, size, False), str(d), EID)
    f.plan(1, lambda: emp._head(f.https))
    with open(f.part, "r+b") as fh:
        fh.write(old)
    f.size, f.etag, f.validator, f.segs = size, "", emp._head(f.https)[1], [[0, size, size]]
    f.save(force=True)
    time.sleep(0.01)
    new = os.urandom(size)
    server.put("data/blob.bin", new)
    assert emp._head(f.https)[1] != f.validator
    r, _ = _run(server, d, files=["data/blob.bin"])
    assert not r["errors"] and (d / "data" / "blob.bin").read_bytes() == new


def test_a_download_whose_folder_was_taken_over_stops(server, tmp_path, monkeypatch):
    """A download suspended past LOCK_STALE_S, its folder taken over by another start: on resuming it went on writing.
    It reads its lock every LOCK_CHECK_S and stops when another download's record is there."""
    monkeypatch.setattr(emp, "LOCK_CHECK_S", 0.2)
    _entry(server, n_movies=1, size=1_500_000)
    server.delay = 0.004
    d = tmp_path / "d"
    out = {}

    def go():
        try:
            out["r"] = _run(server, d, files=["data/*.tif"])
        except Exception as e:                                       # noqa: BLE001
            out["e"] = e
    t = threading.Thread(target=go)
    t.start()
    t0 = time.time()
    while server.served < 100_000 and time.time() - t0 < HANG_S:
        time.sleep(0.01)
    with open(d / emp.LOCK, "w", encoding="utf-8") as fh:
        json.dump(dict(host="elsewhere", pid=1, start=1, entry=EID, time=2.0), fh)
    t.join(HANG_S)
    assert isinstance(out.get("e"), emp.DownloadError) and "took this folder over" in str(out["e"]), out
    assert emp._read_json(str(d / emp.LOCK))["host"] == "elsewhere"   # (not removed: it is the other's)


def test_an_answer_of_an_older_plan_names_nothing(server, tmp_path):
    """An https answer arriving after the file restarted (or moved to FTP) installed its validator on the new plan:
    FTP bytes were then recorded under an https copy's name, and a resume joined the two."""
    server.put("data/v.bin", b"VVVVVVVV")
    f = emp._File(emp.Item("data/v.bin", False, 8, False), str(tmp_path / "d"), EID)
    f.plan(1, None)
    old = f.segs[0]
    f.reset_single(f.gen, "ftp")
    for _ in emp._chunks_https(f, old, threading.Event()):
        break
    assert f.validator == ""


def test_an_empty_claim_left_by_a_killed_start_is_made_again(tmp_path):
    """.celeris_entry made (O_EXCL, no links: exFAT) and its maker killed before writing: every start read it as
    another entry's, also the right one. Empty under the folder's lock: made again."""
    d = tmp_path / "d"
    d.mkdir()
    (d / emp.CLAIM).write_text("")
    ver = emp._tut._Verified(str(d))
    emp._claim(ver, str(d), EID)
    assert (d / emp.CLAIM).read_text() == EID


def test_a_short_stream_stays_known_across_a_stop(server, tmp_path):
    """A stream without a size that ended, then Stop before its check: the record kept the length but not how it was
    learnt, so Resume took that length as the host's and published a truncated file."""
    d = tmp_path / "d"
    f = emp._File(emp.Item("data/s.bin", False, 100_000, True), str(d), EID)
    f.size, f.size_at_end = 1000, True
    os.makedirs(os.path.dirname(f.part), exist_ok=True)
    with open(f.part, "wb") as fh:
        fh.write(b"x" * 1000)
    f.segs = [[0, 1000, 1000]]
    f.validator = '"e"'
    f.save(force=True)
    g = emp._File(emp.Item("data/s.bin", False, 100_000, True), str(d), EID)
    g.plan(1, lambda: (None, ""))
    assert not (g.size == 1000 and not g.size_at_end)            # (never the host's size: kept as a stream's end, or
    assert g.size_at_end or g.segs == [[0, None, 0]]             # not taken - fetched again from the start)


def test_restarts_used_up_over_https_go_on_over_ftp(server, tmp_path, monkeypatch):
    """A host whose every answer restarts the file: with the FTP fallback on, the file goes to FTP before its restarts
    are used up (it failed without one FTP request)."""
    body = os.urandom(100_000)
    server.put("data/m.bin", body)
    monkeypatch.setattr(emp, "_pause", lambda stop, t: stop.is_set())

    def restarting(f, seg, stop):
        raise emp._Restart()
    monkeypatch.setattr(emp, "_chunks_https", restarting)
    monkeypatch.setattr(emp._tut, "_read_ftp", lambda url, off, size, stop: (False, iter([body[off:size]])))
    monkeypatch.setattr(emp, "_ftp_size", lambda url: len(body))
    out = _bounded(server, tmp_path / "d", files=["data/m.bin"])
    assert "r" in out and not out["r"]["errors"] and out["r"]["via_ftp"] == 1, out


def test_a_partial_of_the_other_protocol_is_not_resumed(tmp_path):
    """method ftp, a partial whose bytes came over https (no checksum): its FTP rest was joined to them."""
    d = tmp_path / "d"
    (d / "data").mkdir(parents=True)
    f = emp._File(emp.Item("data/x.xml", False, 8, False), str(d), EID)
    f.size, f.mode = 8, "ftp"
    (d / "data" / "x.xml.part").write_bytes(b"AAAA")
    side = dict(size=8, etag="", validator='"v"', mode="https", segments=[[0, 8, 4]], url=f.https)
    assert not f._resumable(side)
    f.mode = "https"
    assert f._resumable(side)


def test_a_short_streams_length_is_not_taken_as_the_size(tmp_path):
    """A record of a short stream without a size, rejected at resume: its length still became the file's size, and a
    new stream without a size was cut to it and passed."""
    d = tmp_path / "d"
    (d / "data").mkdir(parents=True)
    (d / "data" / "s.bin.part").write_bytes(b"x" * 1000)
    (d / "data" / "s.bin.part.json").write_text(json.dumps(dict(size=1000, etag="", validator="", size_at_end=True,
                                                                segments=[[0, 1000, 1000]], url="x")))
    f = emp._File(emp.Item("data/s.bin", False, 100_000, True), str(d), EID)
    f.plan(1, lambda: (None, ""))
    assert f.size is None and f.segs == [[0, None, 0]]


def test_an_older_answer_sets_no_size(server, tmp_path):
    """An https answer of the plan before the move to FTP set the file's size (an FTP copy of another length then
    failed)."""
    server.put("data/v.bin", b"VVVVVVVV")
    f = emp._File(emp.Item("data/v.bin", False, 8, True), str(tmp_path / "d"), EID)
    f.plan(1, None)
    old = f.segs[0]
    f.reset_single(f.gen, "ftp")
    for _ in emp._chunks_https(f, old, threading.Event()):
        break
    assert f.size is None


@pytest.mark.skipif(sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="file modes do not refuse reading here")
def test_an_unreadable_claim_is_refused_not_removed(tmp_path):
    """A claim that cannot be read was taken as empty and removed: another entry then claimed the folder."""
    d = tmp_path / "d"
    d.mkdir()
    c = d / emp.CLAIM
    c.write_text("10205")
    c.chmod(0)
    try:
        with pytest.raises(emp.DownloadError):
            emp._claim(emp._tut._Verified(str(d)), str(d), EID)
        assert c.exists()
    finally:
        c.chmod(0o644)


def test_a_download_whose_lock_is_gone_stops_and_writes_no_record(server, tmp_path, monkeypatch):
    """Its lock gone (taken over and ended meanwhile): the download made it again and went on. It stops, and a file
    of a download that lost its folder writes no .part.json."""
    monkeypatch.setattr(emp, "LOCK_CHECK_S", 0.2)
    _entry(server, n_movies=1, size=1_500_000)
    server.delay = 0.004
    d = tmp_path / "d"
    out = {}

    def go():
        try:
            out["r"] = _run(server, d, files=["data/*.tif"])
        except Exception as e:                                       # noqa: BLE001
            out["e"] = e
    t = threading.Thread(target=go)
    t.start()
    t0 = time.time()
    while server.served < 100_000 and time.time() - t0 < HANG_S:
        time.sleep(0.01)
    os.remove(d / emp.LOCK)
    t.join(HANG_S)
    assert isinstance(out.get("e"), emp.DownloadError), out
    assert not (d / emp.LOCK).exists()
    f = emp._File(emp.Item("data/x.bin", False, 8, False), str(d), EID)
    f.lost = threading.Event()
    f.lost.set()
    assert not f.save(force=True)


@pytest.mark.parametrize("lastmod", [True, False], ids=["last-modified", "strong-etag"])
@pytest.mark.parametrize("changed", [True, False], ids=["replaced", "same"])
def test_a_complete_part_named_by_last_modified_is_checked_against_the_host(server, tmp_path, changed, lastmod):
    """A complete .part (Stop before its check) of a copy the host has since replaced by one of the same size was
    published as it was. It is published without a GET only when the host's strong ETag now is the one its bytes came
    with (or a checksum checks them); a weak ETag / Last-Modified (a second's resolution) is never enough: fetched
    again."""
    server.lastmod = lastmod
    size = 200_000
    old = os.urandom(size)
    server.put("data/blob.bin", old)
    path = os.path.join(server.root, EID, "data", "blob.bin")
    os.utime(path, (1_600_000_000, 1_600_000_000))
    d = tmp_path / "d"
    f = emp._File(emp.Item("data/blob.bin", False, size, False), str(d), EID)
    f.plan(1, lambda: emp._head(f.https))
    with open(f.part, "r+b") as fh:
        fh.write(old)
    lm = emp._head(f.https)[2]
    assert lm and lm.startswith('"') != lastmod
    f.size, f.etag, f.validator, f.segs = size, "", lm, [[0, size, size]]
    f._fresh_sums()                                      # (with the checksums its writes would have recorded)
    f.crc_apply(0, f.crc_ahead(0, old))
    f.save(force=True)
    want = old
    if changed:
        want = os.urandom(size)
        server.put("data/blob.bin", want)
        os.utime(path, (1_600_000_100, 1_600_000_100))
        assert emp._head(f.https)[2] != lm
    n_get = sum(1 for m, p, _ in server.requests if m == "GET" and p.endswith("blob.bin"))
    r, _ = _run(server, d, files=["data/blob.bin"])
    assert not r["errors"] and (d / "data" / "blob.bin").read_bytes() == want
    gets = sum(1 for m, p, _ in server.requests if m == "GET" and p.endswith("blob.bin")) - n_get
    assert (gets >= 1) if changed or lastmod else gets == 0               # (fetched again: in segments with an ETag)


def test_a_part_is_never_made_without_its_record(server, tmp_path, monkeypatch):
    """The record could not be written (a full disk, permissions): the .part was made anyway, and the next start
    refused it (a .part without a record is not shown to be Celeris's). Now nothing is made and the start says why."""
    server.put("data/blob.bin", os.urandom(200_000))
    f = emp._File(emp.Item("data/blob.bin", False, 200_000, False), str(tmp_path / "d"), EID)
    real = emp._durable

    def full(path, text):
        if path.endswith(".part.json"):
            raise OSError(28, "No space left on device")
        return real(path, text)
    monkeypatch.setattr(emp, "_durable", full)
    with pytest.raises(OSError, match="could not be written"):
        f.plan(1, lambda: emp._head(f.https))
    assert not os.path.exists(f.part) and not os.path.exists(f.part + ".json")


def test_a_bad_checksum_removes_the_part_before_its_record(server, tmp_path, monkeypatch):
    """A file that fails its checksum: its .part goes first, then its record. Stopped between the two, a record without
    its .part is a new start; the other order left a .part without a record, which the next start refuses."""
    _entry(server, n_movies=1, size=200_000)
    lines = server.body["md5sum.txt"].decode().replace(hashlib.md5(server.body["data/m000.tif"]).hexdigest(), "0" * 32)
    server.put("md5sum.txt", lines.encode())
    gone = []
    real = os.remove

    def remove(p, *a, **k):
        if str(p).endswith(("m000.tif.part", "m000.tif.part.json")):
            gone.append(os.path.basename(str(p)))
        return real(p, *a, **k)
    monkeypatch.setattr(emp.os, "remove", remove)
    r, _ = _run(server, tmp_path / "d", files=["data/*.tif"])
    assert len(r["errors"]) == 1 and "md5 does not match" in r["errors"][0]
    assert gone[-2:] == ["m000.tif.part", "m000.tif.part.json"], gone


def test_a_lock_of_another_computer_is_never_taken_over(tmp_path):
    """A lock of a download on another host, not renewed for longer than LOCK_STALE_S: not shown to have ended (a
    paused or cut-off writer there can go on; a gate is not shared by every network file system): refused, with what
    to do. The gate is group-writable for a folder a group shares."""
    d = tmp_path / "d"
    d.mkdir()
    lock = d / emp.LOCK
    lock.write_text(json.dumps(dict(host="elsewhere.example", pid=123, start=1, entry=EID, time=1.0)), encoding="utf-8")
    os.utime(lock, (1, 1))
    with pytest.raises(emp.DownloadError, match="remove .* by hand"):
        emp._hold(str(d), EID)
    assert json.loads(lock.read_text(encoding="utf-8"))["host"] == "elsewhere.example"
    if sys.platform != "win32":
        assert (os.stat(d / emp.GATE).st_mode & 0o777) == 0o664


def test_a_restart_whose_record_cannot_be_rewritten_keeps_its_part(server, tmp_path, monkeypatch):
    """A range restart: the new record could not be written. The old record and the .part stay as they were (the
    record removed and the .part emptied left a .part the next start refuses); the file fails, named."""
    server.put("data/blob.bin", os.urandom(200_000))
    f = emp._File(emp.Item("data/blob.bin", False, 200_000, False), str(tmp_path / "d"), EID)
    f.plan(1, lambda: emp._head(f.https))
    with open(f.part, "r+b") as fh:
        fh.write(b"x" * 1000)
    f.segs = [[0, 200_000, 1000]]
    assert f.save(force=True)
    before = open(f.part + ".json", encoding="utf-8").read()
    monkeypatch.setattr(emp, "_durable", lambda *a, **k: (_ for _ in ()).throw(OSError(28, "No space left")))
    with pytest.raises(emp.DownloadError, match="could not be rewritten"):
        f.reset_single(f.gen)
    assert os.path.getsize(f.part) >= 1000 and open(f.part + ".json", encoding="utf-8").read() == before


def test_a_part_that_cannot_be_removed_keeps_its_record(tmp_path, monkeypatch):
    """Removing a .part failed (a Windows sharing violation): its record stays, so the next start still knows it is
    Celeris's (a .part without one is refused)."""
    part = tmp_path / "m.tif.part"
    part.write_bytes(b"x")
    (tmp_path / "m.tif.part.json").write_text("{}", encoding="utf-8")
    real = os.remove

    def busy(p, *a, **k):
        if str(p).endswith(".part"):
            raise PermissionError(13, "in use")
        return real(p, *a, **k)
    monkeypatch.setattr(emp.os, "remove", busy)
    emp._remove_part(str(part))
    assert part.exists() and (tmp_path / "m.tif.part.json").exists()
    monkeypatch.setattr(emp.os, "remove", real)
    emp._remove_part(str(part))
    assert not part.exists() and not (tmp_path / "m.tif.part.json").exists()


@pytest.mark.parametrize("text", ['{"host": "x', "", "[1, 2]"], ids=["cut-short", "empty", "not-a-record"])
def test_an_unreadable_lock_is_refused_naming_its_file(tmp_path, text):
    """An empty, cut-short or non-record lock (a start killed while writing it, a full disk) is never taken over, also
    when old: refused, naming the exact file to delete by hand once no download of the folder runs on any machine."""
    d = tmp_path / "d"
    d.mkdir()
    lock = d / emp.LOCK
    lock.write_text(text, encoding="utf-8")
    old = time.time() - emp.LOCK_STALE_S - 60
    os.utime(lock, (old, old))
    with pytest.raises(emp.DownloadError) as e:
        emp._hold(str(d), EID)
    assert str(lock) in str(e.value) and "delete" in str(e.value) and "any machine" in str(e.value)
    assert lock.read_text(encoding="utf-8") == text


def test_a_lock_whose_stat_fails_is_taken_as_running(tmp_path, monkeypatch):
    """A lock of another host, old, whose stat fails (permission, I/O): its age is not measured, so it is running -
    refused and kept (a failed check made it 'ended' before)."""
    d = tmp_path / "d"
    d.mkdir()
    lock = d / emp.LOCK
    rec = dict(host="elsewhere.example", pid=123, start=1, entry=EID, time=1.0)
    lock.write_text(json.dumps(rec), encoding="utf-8")
    os.utime(lock, (1, 1))
    assert emp._lock_live(str(lock), rec) is False                     # (measured: old)
    real_stat = os.stat

    def failing(p, *a, **k):
        if os.fspath(p) == str(lock):
            raise PermissionError(13, "Permission denied", str(lock))
        return real_stat(p, *a, **k)
    monkeypatch.setattr(emp.os, "stat", failing)
    assert emp._lock_live(str(lock), rec) is True
    with pytest.raises(emp.DownloadError, match="is writing this folder"):
        emp._hold(str(d), EID)
    monkeypatch.setattr(emp.os, "stat", real_stat)
    assert json.loads(lock.read_text(encoding="utf-8")) == rec


@pytest.mark.parametrize("lstat_fails", [False, True], ids=["read-eio", "read-and-lstat-eio"])
def test_a_lock_that_cannot_be_read_is_refused_naming_its_file(tmp_path, monkeypatch, lstat_fails):
    """The lock's read fails with an I/O error (and its lstat too): it is there, not gone - refused with the lock file's
    path and what to do, not retried as missing and refused with a generic error."""
    import builtins
    import errno
    d = tmp_path / "d"
    d.mkdir()
    lock = d / emp.LOCK
    lock.write_text(json.dumps(dict(host="h", pid=1, start=1, entry=EID, time=1.0)), encoding="utf-8")
    real_open, real_lstat = builtins.open, os.lstat

    def bad_open(p, *a, **k):
        if os.fspath(p) == str(lock):
            raise OSError(errno.EIO, "Input/output error", str(lock))
        return real_open(p, *a, **k)

    def bad_lstat(p, *a, **k):
        if os.fspath(p) == str(lock):
            raise OSError(errno.EIO, "Input/output error", str(lock))
        return real_lstat(p, *a, **k)
    monkeypatch.setattr(emp, "open", bad_open, raising=False)
    if lstat_fails:
        monkeypatch.setattr(emp.os, "lstat", bad_lstat)
    with pytest.raises(emp.DownloadError) as e:
        emp._hold(str(d), EID)
    assert str(lock) in str(e.value) and "delete" in str(e.value) and "any machine" in str(e.value)
    monkeypatch.undo()
    assert json.loads(lock.read_text(encoding="utf-8"))["host"] == "h"


def test_a_lock_gone_before_it_is_read_is_made_again(tmp_path, monkeypatch):
    """Another download's lock there at the create, gone before it is read (that download ended): this start makes its
    own lock next round and holds the folder."""
    d = tmp_path / "d"
    d.mkdir()
    lock = d / emp.LOCK
    lock.write_text(json.dumps(dict(host="h", pid=1, start=1, entry=EID, time=1.0)), encoding="utf-8")
    real = emp._read_json
    gone = []

    def vanishing(p):
        if os.path.basename(p) == emp.LOCK and not gone:
            os.remove(p)                                             # (ended between the create and the read)
            gone.append(1)
            return None
        return real(p)
    monkeypatch.setattr(emp, "_read_json", vanishing)
    path, me = emp._hold(str(d), EID)
    monkeypatch.setattr(emp, "_read_json", real)
    assert gone and emp._read_json(path) == me
    emp._release(path, me)
    assert not lock.exists()


def test_an_empty_data_folder_on_a_first_listing_is_asked_again_then_refused(monkeypatch):
    """`celeris empiar 10025` once listed "1 files (0 movies), 0.00 GB" of a 2 TB entry: on a first listing (no last
    good one) a whole index page with nothing in data/ was taken as an empty folder. It is asked again, and refused
    with a sentence when it stays empty; a data/ listing that comes back on a later try is used."""
    root = _index("10025.xml", "data/")
    empty = b"<html><body><table></table></body></html>"
    data = _index("movie_0001.tif", "movie_0002.tif")
    answers = {"data": [empty, empty, empty]}

    def fake(url, headers=None, method=None, timeout=None):
        if url.rstrip("/").endswith("/data"):
            q = answers["data"]
            return _Page(q.pop(0) if len(q) > 1 else q[0])
        return _Page(root)
    monkeypatch.setattr(emp, "_urlopen", fake)
    monkeypatch.setattr(emp, "_lists", {})
    how = emp.Lister(tries=3, wait_s=0.0)
    with pytest.raises(emp.ListingError, match="data folder's listing came back empty"):
        emp.list_dir("10025", "data", how=how)
    monkeypatch.setattr(emp, "_lists", {})
    answers["data"] = [empty, data]
    got = emp.list_dir("10025", "data", how=emp.Lister(tries=3, wait_s=0.0))
    assert [i.path for i in got] == ["data/movie_0001.tif", "data/movie_0002.tif"]
