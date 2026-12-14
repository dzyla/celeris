# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""EMDB entries' maps in the Studio (voltools.emdb_files / fetch_emdb_file, studio.fetch emdb_file, the route and the
command): the archive's folders name the files (an Apache index; the API's names can differ), the API annotates them,
one chosen map is downloaded into studio/fetched/ with its contour. No network: the listing and the download are mocked.
A real check (EMD-7770) runs only with CELERIS_NET_TESTS=1."""
import json
import os

import numpy as np
import pytest

from celeris import studio, voltools

EID = "7770"
API = {
    "admin": {"title": "beta-galactosidase"},
    "map": {"file": f"emd_{EID}.map.gz", "size_kbytes": 154458, "annotation_details": "the primary map",
            "dimensions": {"col": 338, "row": 338, "sec": 338}, "pixel_spacing": {"x": {"valueOf_": "0.637"}},
            "contour_list": {"contour": [{"level": 0.52, "primary": True}]}},
    "interpretation": {
        "half_map_list": {"half_map": [{"file": f"emd_{EID}_half_map_1.map.gz", "annotation_details": "half map #1", "size_kbytes": 10},
                                       {"file": f"emd_{EID}_half_map_2.map.gz", "annotation_details": "half map #2", "size_kbytes": 10}]},
        # (the API's name of the additional map differs from the archive's: emd_7770_additional.map.gz there)
        "additional_map_list": {"additional_map": [{"file": f"emd_{EID}_additional_1.map.gz", "annotation_details": "sharpened map",
                                                    "contour_list": {"contour": [{"level": 0.9, "primary": True}]}}]},
        "segmentation_list": {"segmentation": [{"file": f"emd_{EID}_msk_1.map"}]}},
}


def _row(name, size):
    return (f'<tr><td valign="top"><img src="/icons/unknown.gif" alt="[   ]"></td><td><a href="{name}">{name}</a></td>'
            f'<td align="right">2018-05-22 14:05  </td><td align="right">{size}</td><td>&nbsp;</td></tr>\n')


INDEX = {
    "map": _row(f"emd_{EID}.map.gz", " 53M"),
    "other": _row(f"emd_{EID}_additional.map.gz", " 53M") + _row(f"emd_{EID}_half_map_1.map.gz", " 71M")
    + _row(f"emd_{EID}_half_map_2.map.gz", " 71M") + _row(f"emd_{EID}_fsc.xml", "4.2K")
    + '<tr><td><a href="sub/">sub/</a></td><td align="right">2018-05-25 17:30  </td><td align="right">  - </td></tr>',
    "masks": _row(f"emd_{EID}_msk_1.map", "147M") + _row("%2E%2E%2Fevil.map", "1K"),      # (not a plain name: left out)
}


def fake_get(fail_index=False, no_api=False, absent=False):
    import urllib.error
    seen = []

    def get(url):
        seen.append(url)
        if url == voltools.EMDB_API.format(id=EID):
            if no_api:
                raise OSError("offline")
            return json.dumps(API)
        for sub, html in INDEX.items():
            if url.endswith(f"/EMD-{EID}/{sub}/"):
                if fail_index:
                    raise OSError("no index")
                if absent:                         # (every folder answers 404)
                    raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
                return "<html><table>" + html + "</table></html>"
        raise OSError(f"unexpected {url}")
    get.seen = seen
    return get


def test_listing_from_the_archive_and_the_api():
    r = voltools.emdb_files(f"EMD-{EID}", get_text=fake_get(), log=lambda *a: None)
    keys = [f["key"] for f in r["files"]]
    assert keys == ["primary", "half1", "half2", "additional1", "mask1"], keys
    by = {f["key"]: f for f in r["files"]}
    assert by["primary"]["bytes"] == 53 << 20 and by["primary"]["unpacked"] == 154458 * 1024
    assert by["primary"]["contour"] == 0.52 and by["primary"]["apix"] == 0.637 and by["primary"]["shape"] == [338, 338, 338]
    assert by["additional1"]["name"] == f"emd_{EID}_additional.map.gz" and by["additional1"]["sub"] == "other"
    assert by["additional1"]["label"] == "sharpened map" and by["additional1"]["contour"] == 0.9     # (by its place)
    assert by["half2"]["label"] == "half map #2" and by["mask1"]["sub"] == "masks" and by["mask1"]["bytes"] == 147 << 20
    assert r["title"] == "beta-galactosidase"
    # no index anywhere: the API's names (sizes unknown)
    r = voltools.emdb_files(EID, get_text=fake_get(fail_index=True), log=lambda *a: None)
    by = {f["key"]: f for f in r["files"]}
    assert by["additional1"]["name"] == f"emd_{EID}_additional_1.map.gz" and by["primary"]["bytes"] is None
    # every folder 404: the API's names too
    r = voltools.emdb_files(EID, get_text=fake_get(absent=True), log=lambda *a: None)
    assert [f["key"] for f in r["files"]] == ["primary", "half1", "half2", "additional1", "mask1"]
    # the archive's own numbers: msk_2 is mask 2 beside msk_10 (not by the names' sorted order)
    saved = INDEX["masks"]
    INDEX["masks"] = _row(f"emd_{EID}_msk_10.map", "1M") + _row(f"emd_{EID}_msk_2.map", "1M")
    try:
        r = voltools.emdb_files(EID, get_text=fake_get(), log=lambda *a: None)
    finally:
        INDEX["masks"] = saved
    assert [(f["key"], f["name"]) for f in r["files"] if f["kind"] == "mask"] == [("mask2", f"emd_{EID}_msk_2.map"), ("mask10", f"emd_{EID}_msk_10.map")]
    # no API: the archive's names alone
    r = voltools.emdb_files(EID, get_text=fake_get(no_api=True), log=lambda *a: None)
    assert [f["key"] for f in r["files"]] == ["primary", "half1", "half2", "additional1", "mask1"]
    assert all(f["label"] == "" for f in r["files"])
    with pytest.raises(ValueError, match="no map files"):
        voltools.emdb_files(EID, get_text=fake_get(fail_index=True, no_api=True), log=lambda *a: None)
    with pytest.raises(ValueError, match="expected digits"):
        voltools.emdb_files("EMD-x1")


def test_file_keys():
    k = studio.emdb_file_key
    assert [k(x) for x in ("", "primary", "half1", "half 2", "half_map_1", "Additional 2", "additional", "mask", "mask 3")] == \
        ["primary", "primary", "half1", "half2", "half1", "additional2", "additional1", "mask1", "mask3"]
    for bad in ("half3", "fsc", "additional x"):
        with pytest.raises(ValueError):
            k(bad)


def _mrc(path, n=8):
    import mrcfile
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.ones((n, n, n), np.float32))
        m.voxel_size = 1.0


def test_fetch_a_chosen_map(tmp_path, monkeypatch):
    from test_studio import _project
    prj = _project(tmp_path)
    listing = voltools.emdb_files(EID, get_text=fake_get(), log=lambda *a: None)
    monkeypatch.setattr(voltools, "emdb_files", lambda e, log=print, **k: listing)
    monkeypatch.setattr(voltools, "_fastest_mirror", lambda eid, name, log=print, sub="map": list(voltools.EMDB_MIRRORS))
    got = []

    def get_file(eid, mirrors, sub, name, path, required, max_gb, log=print):
        got.append((sub, name))
        _mrc(path)
        return dict(url=f"https://x/{sub}/{name}", bytes=1, shape=[8, 8, 8], apix=1.0)
    monkeypatch.setattr(voltools, "_get_file", get_file)
    r = studio.fetch(prj, emdb=f"EMD-{EID}", emdb_file="half 2")
    o = r["objects"][0]
    assert o["map"]["path"] == f"studio/fetched/emd_{EID}_half_map_2.mrc" and o["name"] == f"EMD-{EID} half map 2"
    assert "level" not in o and got == [("other", f"emd_{EID}_half_map_2.map.gz")]
    r = studio.fetch(prj, emdb=EID, emdb_file="additional1")
    assert r["objects"][0]["level"] == 0.9 and got[-1] == ("other", f"emd_{EID}_additional.map.gz")
    r = studio.fetch(prj, emdb=EID, emdb_file="mask1")
    assert r["objects"][0]["level"] == 0.5 and r["objects"][0]["map"]["path"].endswith("emd_7770_msk_1.mrc")
    assert got[-1] == ("masks", f"emd_{EID}_msk_1.map")
    n = len(got)
    studio.fetch(prj, emdb=EID, emdb_file="half2")              # (there: reused, not downloaded again)
    assert len(got) == n
    with pytest.raises(ValueError, match="has no half1|no additional2"):
        monkeypatch.setattr(voltools, "emdb_files", lambda e, log=print, **k: dict(listing, files=[f for f in listing["files"] if f["key"] != "half1"]))
        studio.fetch(prj, emdb=EID, emdb_file="half1")
    assert not os.path.exists(os.path.join(prj.root, studio.FETCHED, f"emd_{EID}_half_map_1.mrc"))
    # the map object resolves (a path under studio/fetched with its contour)
    e = studio.map_entry(prj, {"path": f"studio/fetched/emd_{EID}_additional_1.mrc"})
    assert e["path"].endswith("emd_7770_additional_1.mrc")


def test_route_and_access(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from celeris import access, webapp
    from test_studio import _project
    assert access.ROUTES[("POST", "/api/project/studio/emdb_files")]
    prj = _project(tmp_path)
    monkeypatch.setattr(studio, "emdb_listing", lambda e, log=print: {"emdb_id": e, "files": [{"key": "primary"}]})
    seen = {}
    monkeypatch.setattr(studio, "fetch", lambda prj, *a, **k: (seen.update(k), {"objects": [], "notes": []})[1])
    app = webapp.create(str(tmp_path / "web"), project_dir=prj.root)
    with TestClient(app) as c:
        H = {"x-celeris-project": prj.root}
        r = c.post("/api/project/studio/emdb_files", json={"emdb": "EMD-7770"}, headers=H)
        assert r.status_code == 200 and r.json()["files"][0]["key"] == "primary", r.text
        r = c.post("/api/project/studio/fetch", json={"emdb": "7770", "emdb_file": "half1"}, headers=H)
        assert r.status_code == 200 and seen.get("emdb_file") == "half1", (r.text, seen)
        app.state.stop_loops(5.0)


@pytest.mark.skipif(os.environ.get("CELERIS_NET_TESTS") != "1", reason="network: CELERIS_NET_TESTS=1")
def test_real_listing():
    r = voltools.emdb_files("EMD-7770")
    keys = [f["key"] for f in r["files"]]
    assert {"primary", "half1", "half2", "additional1", "mask1"} <= set(keys), keys
    assert all(f["bytes"] for f in r["files"])


def test_open_command_names_the_maps():
    """`open EMD-7770 map half1 half2`, `... map additional 2 mask`, `open EMD-7770 map` (the primary map, as before) and
    a PDB entry's `map` (its EMDB map: no file words) through studiocmd's open."""
    from test_studiocmd import NODE, node
    if NODE is None:
        pytest.skip("needs node")
    got = node("""
      const out = [];
      for (const l of ['open EMD-7770 map half1 half2', 'open EMD-7770 map additional 2 mask', 'open EMD-7770 map', 'open 7A4M map',
                       'open EMD-7770 map half 1 1BRS', 'open EMD-7770 map half3', 'open EMD-7770 map half']) {
        const calls = [], c = ctxOf(scene(), calls); c.open = async (x, f, e) => { calls.push([x, f, e || null]); return 'ok'; };
        try { await C.run(l, c); out.push(calls); } catch (er) { out.push('ERR ' + er.message); } }
      return out;""")
    assert got[0] == [["EMD-7770", "map", {"files": ["half1", "half2"]}]]
    assert got[1] == [["EMD-7770", "map", {"files": ["additional2", "mask1"]}]]
    assert got[2] == [["EMD-7770", "map", None]] and got[3] == [["7A4M", "map", None]]
    assert got[4] == [["EMD-7770", "map", {"files": ["half1"]}], ["1BRS", None, None]]
    assert str(got[5]).startswith("ERR") or got[5] == [["EMD-7770", "map", None], ["half3", None, None]], got[5]
    assert str(got[6]).startswith("ERR open: half 1 or half 2"), got[6]


def test_a_short_map_is_refused(tmp_path, monkeypatch):
    """_get_file: a map shorter than its header announces (a mask, not gzipped: nothing else checks it) is refused and
    nothing is left; a whole one is kept."""
    src = tmp_path / "whole.map"
    _mrc(str(src))
    data = src.read_bytes()

    def dl(url, path, max_bytes, timeout=60.0):
        with open(path, "wb") as f:
            f.write(data[:-200] if "short" in url else data)
        return len(data)
    monkeypatch.setattr(voltools, "_download", dl)
    out = tmp_path / "m.mrc"
    with pytest.raises(ValueError, match="header announces"):
        voltools._get_file(EID, ["https://x/{sub}/short_{name}"], "masks", "emd_7770_msk_1.map", str(out), True, 1.0, log=lambda *a: None)
    assert not os.listdir(tmp_path) == [] and not out.exists() and not (tmp_path / "m.mrc.part").exists()
    r = voltools._get_file(EID, ["https://x/{sub}/{name}"], "masks", "emd_7770_msk_1.map", str(out), True, 1.0, log=lambda *a: None)
    assert out.exists() and r["shape"] == [8, 8, 8]


class _Resp:
    """A urlopen answer: bytes, Content-Length, read in chunks, a context manager."""
    def __init__(self, data):
        import io
        self._f, self.headers = io.BytesIO(data), {"Content-Length": str(len(data))}

    def read(self, n=-1):
        return self._f.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _opener(tmp_path, down=(), missing=()):
    """A fake netssl.urlopen that serves EMD-<EID>'s gzipped map and half maps from every host but those in `down`
    (an URLError), and records (host, Range header) of every request."""
    import gzip
    import urllib.error
    import urllib.parse
    _mrc(str(tmp_path / "src.mrc"))
    gz = gzip.compress((tmp_path / "src.mrc").read_bytes())
    seen = []

    def urlopen(req, timeout=None, handlers=(), data=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        host = urllib.parse.urlparse(url).netloc
        rng = req.get_header("Range") if hasattr(req, "get_header") else None
        seen.append((host, rng))
        if host in down:
            raise urllib.error.URLError("refused")
        if not url.endswith(".map.gz") or host in missing:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return _Resp(gz[:1 << 20] if rng else gz)
    urlopen.seen = seen
    return urlopen


EBI = "ftp.ebi.ac.uk"
PROBED = ("files.pdbj.org", "files.rcsb.org", "files.wwpdb.org")


def test_emdb_mirrors_reach_the_ebi_last(tmp_path, monkeypatch):
    """The EBI refuses hosts that download heavily: fetch_emdb times a 1 MB range on the PDBj / RCSB / wwPDB mirrors
    only and downloads from one of them; the EBI is never contacted while they answer, never sent a range probe, and
    is tried (last) only when all of them fail."""
    import urllib.parse
    assert [urllib.parse.urlparse(m).netloc for m in voltools.EMDB_MIRRORS] == [*PROBED, EBI]
    op = _opener(tmp_path)
    monkeypatch.setattr(voltools.netssl, "urlopen", op)
    r = voltools.fetch_emdb(EID, str(tmp_path / "out"), halves=True, log=lambda *a: None)
    assert set(r["files"]) == {f"emd_{EID}.mrc", f"emd_{EID}_half_map_1.mrc", f"emd_{EID}_half_map_2.mrc"}
    assert all(f["shape"] == [8, 8, 8] for f in r["files"].values())
    hosts = {h for h, _ in op.seen}
    assert EBI not in hosts and hosts <= set(PROBED), op.seen
    probes = [(h, rng) for h, rng in op.seen if rng]
    assert sorted(probes) == sorted((h, f"bytes=0-{voltools.PROBE_BYTES - 1}") for h in PROBED)   # (each once, 1 MB)
    # PDBj and RCSB down: wwPDB serves; still no EBI
    op = _opener(tmp_path, down=PROBED[:2])
    monkeypatch.setattr(voltools.netssl, "urlopen", op)
    r = voltools.fetch_emdb(EID, str(tmp_path / "out2"), halves=False, log=lambda *a: None)
    assert EBI not in {h for h, _ in op.seen} and r["files"][f"emd_{EID}.mrc"]["url"].startswith("https://files.wwpdb.org/")
    # every mirror down: the EBI last, without a range probe
    op = _opener(tmp_path, down=PROBED)
    monkeypatch.setattr(voltools.netssl, "urlopen", op)
    r = voltools.fetch_emdb(EID, str(tmp_path / "out3"), halves=False, log=lambda *a: None)
    assert r["files"][f"emd_{EID}.mrc"]["url"].startswith(f"https://{EBI}/")
    assert op.seen[-1] == (EBI, None) and [h for h, _ in op.seen].count(EBI) == 1
    assert all(h != EBI for h, rng in op.seen if rng)
    # a half map no mirror holds (404 on each): each wwPDB mirror is asked, the EBI is not
    op = _opener(tmp_path)
    monkeypatch.setattr(voltools.netssl, "urlopen", op)
    assert voltools._get_file(EID, voltools.EMDB_MIRRORS, "other", f"emd_{EID}_half_map_1.mrc", str(tmp_path / "h.mrc"),
                              False, 1.0, log=lambda *a: None) is None
    assert [h for h, _ in op.seen] == list(PROBED)
    # PDBj behind (404): RCSB serves it, the EBI is not asked
    op = _opener(tmp_path, missing=PROBED[:1])
    monkeypatch.setattr(voltools.netssl, "urlopen", op)
    r = voltools._get_file(EID, voltools.EMDB_MIRRORS, "other", f"emd_{EID}_half_map_1.map.gz", str(tmp_path / "h2.mrc"),
                           True, 1.0, log=lambda *a: None)
    assert r["url"].startswith("https://files.rcsb.org/") and [h for h, _ in op.seen] == list(PROBED[:2])


def test_emdb_listing_from_the_mirrors(tmp_path):
    """emdb_files reads the folders from the first mirror that answers (PDBj's preformatted index; RCSB's table with
    '53.3 MB' sizes parses too) and never lists the EBI's folders when it does."""
    pre = ('<pre><a href="?C=N;O=D">Name</a>   <a href="?C=S;O=A">Size</a><hr /><img src="/icons/back.gif" alt="[PARENTDIR]" /> '
           '<a href="/pub/emdb/structures/EMD-7770/">Parent Directory</a>                -   \n'
           + "".join(f'<img src="/icons/unknown.gif" alt="[   ]" /> <a href="{n}">{n}</a>     2018-05-22 22:05   {s}  \n'
                     for n, s in (("emd_7770_half_map_1.map.gz", "71M"), ("emd_7770_half_map_2.map.gz", "71M")))
           + "<hr /></pre>")
    assert voltools.parse_index(pre) == [("emd_7770_half_map_1.map.gz", 71 << 20), ("emd_7770_half_map_2.map.gz", 71 << 20)]
    rcsb = ('<tr><td><i class="bi bi-file-earmark me-2"></i><a href="emd_7770_additional.map.gz">emd_7770_additional.map.gz</a>'
            '</td><td>2025-09-23 12:41:14</td><td class="text-end">53.3 MB</td></tr>'
            '<tr><td><a href="emd_7770_fsc.xml">emd_7770_fsc.xml</a></td><td>2025-09-23 12:41:14</td><td class="text-end">812 B</td></tr>')
    assert voltools.parse_index(rcsb) == [("emd_7770_additional.map.gz", int(53.3 * (1 << 20))), ("emd_7770_fsc.xml", 812)]
    get = fake_get()
    r = voltools.emdb_files(EID, get_text=get, log=lambda *a: None)
    assert [f["key"] for f in r["files"]] == ["primary", "half1", "half2", "additional1", "mask1"]
    assert not any(EBI in u for u in get.seen), get.seen
    # PDBj answers 404 (a mirror behind), RCSB a page without rows, wwPDB the files: listed from wwPDB, no EBI
    import urllib.error
    seen = []

    def get2(url):
        seen.append(url)
        if url == voltools.EMDB_API.format(id=EID):
            return json.dumps(API)
        if "files.pdbj.org" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if "files.rcsb.org" in url:
            return "<html><body>maintenance</body></html>"
        sub = url.rstrip("/").rsplit("/", 1)[-1]
        return pre if sub == "other" else "<table>" + INDEX[sub] + "</table>"
    r = voltools.emdb_files(EID, get_text=get2, log=lambda *a: None)
    assert [f["key"] for f in r["files"]] == ["primary", "half1", "half2", "mask1"]
    assert not any(EBI in u for u in seen) and sum("files.wwpdb.org" in u for u in seen) == 3, seen
    # every wwPDB mirror says the folders are absent: the EBI is not asked either (the API's names)
    seen.clear()

    def get3(url):
        seen.append(url)
        if url == voltools.EMDB_API.format(id=EID):
            return json.dumps(API)
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
    voltools.emdb_files(EID, get_text=get3, log=lambda *a: None)
    assert not any(EBI in u for u in seen) and len(seen) == 1 + 3 * len(voltools.EMDB_FOLDERS)
