# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Micrograph previews on a slow disk (micpreview.py, localcache.py): the local copy served and compared with the project's file afterwards, one maker per file,
prefetch lists newest first and behind the pages' own requests, the background fill, eviction, the review's candidates
from the cache, one-micrograph reads of a kept shard; the page's loader (web/micimg.js, node): the picture stepped past
cancelled, two ahead at a time, an error tried again, a 4xx given up. CPU, a few seconds."""
import os
import shutil
import subprocess
import threading
import time

import numpy as np
import pytest

from celeris import localcache, micpreview, micview
from test_reviewpicks import _project

NODE = shutil.which("node")
JS = os.path.join(os.path.dirname(micview.__file__), "web", "micimg.js")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """The local cache in tmp_path/cache, copies on (tmp_path is no slow disk)."""
    monkeypatch.setenv(localcache.ENV_DIR, str(tmp_path / "cache"))
    monkeypatch.setenv(localcache.ENV_MODE, "on")
    micpreview.reset()
    yield tmp_path / "cache"
    assert micpreview.idle(30)
    micpreview.reset()


def test_local_copy_served_then_checked(tmp_path, cache, monkeypatch):
    prj, mc, pk = _project(tmp_path)
    data = micpreview.picture(prj, pk.id, "mic01")
    assert data[:4] == b"\x89PNG"
    src, local = micview._preview(prj, mc, "mic01", ".png"), micpreview.local_path(prj, mc.id, "mic01")
    assert os.path.exists(local) and os.stat(local).st_mtime_ns == os.stat(src).st_mtime_ns
    assert str(local).startswith(str(cache))
    real = micview._raw_png
    monkeypatch.setattr(micview, "_raw_png", lambda *a, **k: (_ for _ in ()).throw(AssertionError("read the project")))
    assert micpreview.picture(prj, pk.id, "mic01") == data          # from the copy
    # the project's file remade (newer): the copy is still served once, compared on a worker, dropped
    t = os.stat(src).st_mtime + 5
    os.utime(src, (t, t))
    micpreview._checked.clear()
    assert micpreview.picture(prj, pk.id, "mic01") == data
    assert micpreview.idle(10) and not os.path.exists(local)
    monkeypatch.setattr(micview, "_raw_png", real)
    micpreview.picture(prj, pk.id, "mic01")
    assert os.stat(local).st_mtime_ns == os.stat(src).st_mtime_ns
    # the spectrum and the CTF data the same way; a kind micview has not is refused
    with pytest.raises(ValueError):
        micpreview.get(prj, pk.id, "mic01", ".tif")


def test_no_copy_on_a_fast_disk(tmp_path, monkeypatch):
    monkeypatch.setenv(localcache.ENV_DIR, str(tmp_path / "cache"))
    monkeypatch.setenv(localcache.ENV_MODE, "auto")                # the cache on the project's own disk: no copies
    micpreview.reset()
    prj, mc, pk = _project(tmp_path, n_mics=1)
    assert not localcache.wanted(micview._preview_dir(prj, mc.id))
    assert micpreview.picture(prj, pk.id, "mic01")[:4] == b"\x89PNG"
    assert not os.path.exists(tmp_path / "cache")
    monkeypatch.setenv(localcache.ENV_DIR, "")                      # set but empty: off
    assert localcache.root() == "" and not localcache.wanted(prj.root)
    monkeypatch.setenv(localcache.ENV_DIR, str(tmp_path / "cache"))
    monkeypatch.setenv(localcache.ENV_MODE, "off")
    assert not localcache.wanted(prj.root)


def test_one_maker_per_picture(tmp_path, cache, monkeypatch):
    prj, mc, pk = _project(tmp_path, n_mics=1)
    real, calls = micview._raw_png, []

    def slow(*a, **k):
        calls.append(a[2])
        time.sleep(0.3)
        return real(*a, **k)
    monkeypatch.setattr(micview, "_raw_png", slow)
    out = []
    th = [threading.Thread(target=lambda: out.append(micpreview.picture(prj, pk.id, "mic01"))) for _ in range(3)]
    [t.start() for t in th]
    [t.join() for t in th]
    assert calls == ["mic01"] and len(out) == 3 and out[0] == out[1] == out[2]


def test_prefetch_newest_first_behind_the_page(tmp_path, cache, monkeypatch):
    prj, mc, pk = _project(tmp_path, n_mics=3)
    monkeypatch.setattr(micpreview, "FG_WAIT_S", 30.0)
    with micpreview._cv:
        micpreview._fg[0] += 1                       # a page's request reading the disk: the workers wait
    try:
        assert micpreview.prefetch(prj, pk.id, ["mic01", "mic02"]) == dict(queued=2, ready=0)
        assert micpreview.prefetch(prj, pk.id, ["mic03", "mic02"]) == dict(queued=2, ready=0)
        assert [x[3] for x in micpreview._queue] == ["mic03", "mic02", "mic01"]     # the newest list first
    finally:
        with micpreview._cv:
            micpreview._fg[0] -= 1
            micpreview._cv.notify_all()
    assert micpreview.idle(20)
    assert all(os.path.exists(micpreview.local_path(prj, mc.id, f"mic0{i}")) for i in (1, 2, 3))
    assert micpreview.prefetch(prj, pk.id, ["mic01", "mic02", "mic03"]) == dict(queued=0, ready=3)
    # the panel's kinds: the CTF data too; a micrograph with no file is given up for FAILED_S, no exception
    micpreview.prefetch(prj, pk.id, ["mic01", "nosuch"], kinds=(".png", ".json"))
    assert micpreview.idle(20)
    assert any(k[2] == "nosuch" for k in micpreview._failed)


def test_background_fill(tmp_path, cache):
    prj, mc, pk = _project(tmp_path, n_mics=3)
    assert micpreview.fill(prj, pk.id, ["mic02", "mic03", "mic01"]) == 3
    assert micpreview.idle(20)
    assert all(os.path.exists(micpreview.local_path(prj, mc.id, f"mic0{i}")) for i in (1, 2, 3))


def test_routes_etag_and_prefetch(tmp_path, cache):
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    prj, mc, pk = _project(tmp_path, n_mics=2)
    c = TestClient(create(str(tmp_path / "web"), project_dir=prj.root))
    r = c.get("/api/project/micraw.png", params={"job": pk.name, "stem": "mic01"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.headers["etag"]
    # the picture made by that request: the next answer's ETag is its file's stat (a 200 once more at most), and from
    # then on a revalidation is a 304 that reads no picture
    r1 = c.get("/api/project/micraw.png", params={"job": pk.name, "stem": "mic01"}, headers={"If-None-Match": r.headers["etag"]})
    assert r1.status_code in (200, 304)
    import celeris.micview as mv

    def no_read(*a, **k):
        raise AssertionError("read the picture for a 304")
    real = mv._raw_png
    mv._raw_png = no_read
    try:
        r2 = c.get("/api/project/micraw.png", params={"job": pk.name, "stem": "mic01"}, headers={"If-None-Match": r1.headers["etag"]})
    finally:
        mv._raw_png = real
    assert r2.status_code == 304 and not r2.content
    p = c.get("/api/project/micprefetch", params=[("job", pk.name), ("stem", "mic01"), ("stem", "mic02")]).json()
    assert p == dict(queued=1, ready=1)
    assert c.get("/api/project/micraw.png", params={"job": pk.name, "stem": "nosuch"}).status_code == 404


def test_evict_least_recently_used(tmp_path, monkeypatch):
    monkeypatch.setenv(localcache.ENV_DIR, str(tmp_path / "cache"))
    d = localcache.project_dir(str(tmp_path / "prj"))
    for i in range(5):
        p = os.path.join(d, f"{i}.png")
        assert localcache.write(p, b"x" * 1000)
        os.utime(p, (1000 + i, 1000))                 # used in order 0 .. 4
    os.utime(os.path.join(d, "0.png"), (2000, 1000))  # 0 used last
    assert localcache.evict(limit=3500) == 2          # down to 90 % of the quota: the two used longest ago
    assert sorted(os.listdir(d)) == ["0.png", "3.png", "4.png"]


def test_review_candidates_from_the_cache(tmp_path, cache, monkeypatch):
    from celeris import reviewpicks as rp
    prj, mc, pk = _project(tmp_path, n_mics=3)
    rp._cache.clear()
    a = rp.cands(prj, pk)
    saved = os.listdir(os.path.join(localcache.project_dir(prj.root), "candidates"))
    assert len(saved) == 1
    rp._cache.clear()
    monkeypatch.setattr(prj, "table", lambda *x, **k: (_ for _ in ()).throw(AssertionError("read the table")))
    b = rp.cands(prj, pk)
    assert b.n == a.n and b.seg == a.seg and b.manual is None
    for k in ("xy", "score", "keep0", "elig"):
        assert np.array_equal(getattr(a, k), getattr(b, k))
    rp._cache.clear()


def test_one_micrograph_reads_keep_their_shard(tmp_path, monkeypatch):
    from celeris import tables
    prj, mc, pk = _project(tmp_path, n_mics=3)
    monkeypatch.setattr(tables, "SHARD_CACHE", 4)
    tables._shards.clear()
    loads = []
    real = np.load
    monkeypatch.setattr(tables.np, "load", lambda *a, **k: loads.append(a[0]) or real(*a, **k))
    p1 = prj.picks(pk, 1)
    p2 = prj.picks(pk, 2)
    assert len(loads) == 1 and len(p1["xy_a"]) == len(p2["xy_a"]) == 40
    p1["keep"][:] = True                               # a copy: the kept shard is not changed
    assert not prj.picks(pk, 1)["keep"].all()
    tables._shards.clear()


RUN = r"""
class Img extends EventTarget { constructor() { super(); this.dataset = {}; this._src = ''; }
  set src(v) { this._src = v; setTimeout(() => this.dispatchEvent(new Event('load')), 0); } get src() { return this._src; } }
const calls = [], answers = {};
let open = 0, most = 0;
global.fetch = (u, o = {}) => new Promise((ok, no) => {
  calls.push(u); open++; most = Math.max(most, open);
  const sig = o.signal, t = setTimeout(() => {
    open--;
    const a = (answers[u] || []).shift() || 200;
    ok({ok: a === 200, status: a, blob: async () => new Blob([u])});
  }, 30);
  if (sig) sig.addEventListener('abort', () => { clearTimeout(t); open--; no(new DOMException('aborted', 'AbortError')); });
});
global.window = {};
const M = require(process.argv[2]);
M.conf.RETRY_MS = [10, 10, 10, 10]; M.conf.AFTER_MS = 5;
const out = {};
(async () => {
  // stepping: a, then b at once - a is cancelled (its fetch aborted), b shown
  const ia = new Img(), ib = new Img();
  let aErr = 0; ia.addEventListener('error', () => aErr++);
  M.show(ia, 'a', 'p'); M.show(ib, 'b', 'p');
  await new Promise(r => ib.addEventListener('load', r));
  out.cancelled = M.state().live.includes('a') ? 0 : 1; out.aErr = aErr; out.bShown = ib.dataset.url === 'b' && ib.src.startsWith('blob:');
  // ahead: four URLs, two at a time, cached after - not while a picture shown is on its way
  open = 0; most = 0;
  const iz = new Img(); M.show(iz, 'z', 'p'); M.ahead(['c', 'd', 'e', 'f'], 'p');
  await new Promise(r => setTimeout(r, 15)); out.waited = calls.filter(u => 'cdef'.includes(u)).length;
  await new Promise(r => iz.addEventListener('load', r));
  await new Promise(r => setTimeout(r, 300));
  out.most = most; out.cached = ['c', 'd', 'e', 'f'].every(u => M.state().cached.includes(u));
  const n = calls.length; const ic = new Img(); M.show(ic, 'c', 'p');
  await new Promise(r => ic.addEventListener('load', r));
  out.noRefetch = calls.length === n;
  // a 503 twice, then the picture: two micretry events, then load
  answers.g = [503, 503]; const ig = new Img(); let tries = 0; ig.addEventListener('micretry', () => tries++);
  M.show(ig, 'g', 'p'); await new Promise(r => ig.addEventListener('load', r)); out.retries = tries;
  // a 404: error at once, no retry
  answers.h = [404]; const ih = new Img(); let hErr = 0, hTry = 0; ih.addEventListener('micretry', () => hTry++);
  M.show(ih, 'h', 'p'); await new Promise(r => ih.addEventListener('error', () => { hErr++; r(); }));
  out.h = [hErr, hTry, calls.filter(u => u === 'h').length];
  out.around = M.around(['m1', 'm2', 'm3', 'm4', 'm5'], 2, 2);
  out.hint = M.hintUrl('094', ['x,1', 'y']);
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_page_loader_cancels_prefetches_retries(tmp_path):
    import json
    f = tmp_path / "run.js"
    f.write_text(RUN, encoding="utf-8")
    r = subprocess.run([NODE, str(f), JS], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout.strip().splitlines()[-1])
    assert o["cancelled"] == 1 and o["aErr"] == 0 and o["bShown"]       # stepped past: cancelled, no error shown
    assert o["waited"] == 0 and o["most"] == 2 and o["cached"] and o["noRefetch"]
    assert o["retries"] == 2 and o["h"] == [1, 0, 1]
    assert o["around"] == ["m4", "m5", "m2"]
    assert o["hint"] == "/api/project/micprefetch?job=094&stem=x%2C1&stem=y"


RUN2 = r"""
class Img extends EventTarget { constructor() { super(); this.dataset = {}; this._src = ''; }
  set src(v) { this._src = v; setTimeout(() => this.dispatchEvent(new Event('load')), 0); } get src() { return this._src; } }
const calls = [], opts = [], answers = {}, body = {};
global.fetch = (u, o = {}) => new Promise((ok, no) => {
  calls.push(u); opts.push(o.cache || '');
  const sig = o.signal, t = setTimeout(() => {
    const a = (answers[u] || []).shift() || 200;
    ok({ok: a === 200, status: a, blob: async () => new Blob([body[u] || u])});
  }, 5);
  if (sig) sig.addEventListener('abort', () => { clearTimeout(t); no(new DOMException('aborted', 'AbortError')); });
});
let revoked = 0; const made = [];
const cre = URL.createObjectURL; URL.createObjectURL = b => { const x = cre(b); made.push(x); return x; };
URL.revokeObjectURL = () => { revoked++; };
global.window = {};
const M = require(process.argv[2]);
M.conf.RETRY_MS = [2, 2]; M.conf.AFTER_MS = 1; M.conf.REVOKE_MS = 1;
const out = {};
const tick = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  // a prefetch answering 404: tried once, not again while it is in the list (it was restarted at once, for ever)
  answers.x = [404, 404, 404, 404, 404, 404];
  M.ahead(['x'], 'q'); await tick(150);
  out.x = calls.filter(u => u === 'x').length; out.failed = M.state().failed.includes('x');
  // A, B, A again at once: the second A keeps its entry (the first one's end took it)
  const a1 = new Img(), b = new Img(), a2 = new Img();
  M.show(a1, 'A', 'r'); M.show(b, 'B', 'r'); M.show(a2, 'A', 'r');
  await tick(1);
  out.aLive = M.state().live.includes('A');
  await new Promise(r => a2.addEventListener('load', r));
  out.aCalls = calls.filter(u => u === 'A').length;
  // a picture fetched again after FRESH_MS: asked with no-cache, the new one shown, the old blob let go
  M.conf.FRESH_MS = 0; body.R = 'v1';
  const r1 = new Img(); M.show(r1, 'R', 's'); await new Promise(r => r1.addEventListener('load', r));
  body.R = 'v2'; const before = revoked;
  const r2 = new Img(); M.show(r2, 'R', 's'); await new Promise(r => r2.addEventListener('load', r));
  await tick(10);
  out.refetched = calls.filter(u => u === 'R').length; out.noCache = opts.every(o => o === 'no-cache');
  out.newBlob = r1.src !== r2.src; out.revokedOld = revoked - before >= 1;
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_page_loader_failures_replacements_freshness(tmp_path):
    """The loader: a failed prefetch is not restarted at once, A -> B -> A keeps the second A's entry,
    a picture older than FRESH_MS is asked again (no-cache: its ETag) and its old blob revoked."""
    import json
    f = tmp_path / "run2.js"
    f.write_text(RUN2, encoding="utf-8")
    r = subprocess.run([NODE, str(f), JS], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout.strip().splitlines()[-1])
    assert o["x"] == 1 and o["failed"]
    assert o["aLive"] and o["aCalls"] == 2
    assert o["refetched"] == 2 and o["noCache"] and o["newBlob"] and o["revokedOld"]


def test_source_replaced_while_read_is_not_cached_as_new(tmp_path, cache, monkeypatch):
    """The source stat'ed after the read gave old bytes the replacement's time. The bytes cached now are
    the file's as it is after the change, with its time."""
    prj, mc, pk = _project(tmp_path, n_mics=1)
    micpreview.picture(prj, pk.id, "mic01")                       # the project's preview made
    local = micpreview.local_path(prj, mc.id, "mic01")
    localcache.remove(local)
    micpreview._checked.clear()
    src = micview._preview(prj, mc, "mic01", ".png")
    real, n = micview._raw_png, []

    def replaced_during_read(*a, **k):
        old = real(*a, **k)
        if not n:                                                 # the first read: the file replaced meanwhile
            n.append(1)
            with open(src + ".new", "wb") as f:
                f.write(old + b"\0new")
            os.replace(src + ".new", src)
        return old
    monkeypatch.setattr(micview, "_raw_png", replaced_during_read)
    micpreview.picture(prj, pk.id, "mic01")
    with open(src, "rb") as f:
        now = f.read()
    with open(local, "rb") as f:
        assert f.read() == now                                    # read again after the change: the new bytes
    assert os.stat(local).st_mtime_ns == os.stat(src).st_mtime_ns


def test_eviction_asked_during_a_pass_scans_again(tmp_path, monkeypatch):
    """Writes while an eviction pass ran escaped it (1.6x the quota left). A pass asked meanwhile scans
    again when the running one ends."""
    monkeypatch.setenv(localcache.ENV_DIR, str(tmp_path / "cache"))
    monkeypatch.setenv(localcache.ENV_GB, str(1e-6))               # 1,000 bytes
    d = localcache.project_dir(str(tmp_path / "prj"))
    gate, real, passes = threading.Event(), localcache.evict, []

    def slow(*a, **k):
        passes.append(1)
        if len(passes) == 1:
            gate.wait(5)                                          # the first pass holds while more is written
        return real(*a, **k)
    monkeypatch.setattr(localcache, "evict", slow)
    localcache.request_evict()
    for i in range(4):
        assert localcache.write(os.path.join(d, f"{i}.png"), b"x" * 400)
        localcache.request_evict()
    gate.set()
    t0 = time.time()
    while localcache._ev["running"] and time.time() - t0 < 10:
        time.sleep(0.01)
    assert len(passes) >= 2
    assert sum(os.path.getsize(os.path.join(d, x)) for x in os.listdir(d)) <= 1000


def test_write_without_statvfs(tmp_path, monkeypatch):
    """os.statvfs is not on Windows (AttributeError, not caught): the free space comes from
    shutil.disk_usage, and a free space it cannot tell does not stop the write."""
    monkeypatch.setenv(localcache.ENV_DIR, str(tmp_path / "cache"))
    monkeypatch.delattr(os, "statvfs", raising=False)
    p = os.path.join(localcache.project_dir(str(tmp_path / "prj")), "a.png")
    assert localcache.write(p, b"png") and open(p, "rb").read() == b"png"


HOOK = """(() => { window.__shown = [];
  const o = CanvasRenderingContext2D.prototype.drawImage;
  CanvasRenderingContext2D.prototype.drawImage = function (im, ...r) {
    if (im instanceof HTMLImageElement && im.dataset && im.dataset.stem) {
      const l = window.__shown; if (!l.length || l[l.length - 1] !== im.dataset.stem) l.push(im.dataset.stem); }
    return o.call(this, im, ...r); }; })();"""


def test_review_page_in_a_browser(tmp_path):
    """The review page through CelerisMicImg in headless Chromium: a picture answering 503 is tried again and shown,
    stepping quickly cancels the pictures stepped past and shows the last one, nothing is left blank."""
    import socket
    import sys
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    prj, mc, pk = _project(tmp_path, n_mics=8)
    from celeris.scheduler import queue_job
    rv = queue_job(prj, "ReviewPicks", {"picks": pk.id}, {})
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    env = dict(os.environ, CELERIS_CONFIG_DIR=str(tmp_path / "cfg"), CELERIS_DEVICE="cpu", CELERIS_WEB_NO_PASSWORD="1",
               CELERIS_TERMS_DIALOG="0", CELERIS_ACCEPT_LICENSE="1", CELERIS_PREVIEW_CACHE=str(tmp_path / "cache"),
               CELERIS_PREVIEW_COPY="on", PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", prj.root,
                          "--workdir", str(tmp_path / "w")], env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for line in p.stdout:
            if "Celeris dashboard on" in line:
                break
        time.sleep(1.0)
        with sync_playwright() as pw:
            b = pw.chromium.launch()
            ctx = b.new_context(viewport={"width": 1400, "height": 900})
            ctx.add_init_script(HOOK)
            pg = ctx.new_page()
            errors, failed = [], {"n": 0}
            pg.on("pageerror", lambda e: errors.append(str(e)))

            def flaky(route):                           # mic03's picture: 503 once, then itself
                if failed["n"] == 0:
                    failed["n"] += 1
                    return route.fulfill(status=503, body="busy")
                return route.continue_()
            pg.route("**/micraw.png?*stem=mic03*", flaky)
            pg.goto(f"http://127.0.0.1:{port}/project#{rv.name}", wait_until="domcontentloaded")
            pg.wait_for_function("window.__shown.includes('mic01')", timeout=30000)
            pg.locator("#rv-c").focus()
            for want in ("mic02", "mic03"):
                pg.keyboard.press("ArrowRight")
                pg.wait_for_function(f"window.__shown[window.__shown.length - 1] === '{want}'", timeout=20000)
            assert failed["n"] == 1                     # mic03 came after its 503 (fetched ahead, or shown)
            for _ in range(5):                          # quickly to the last one
                pg.keyboard.press("ArrowRight")
                pg.wait_for_timeout(20)
            pg.wait_for_function("window.__shown[window.__shown.length - 1] === 'mic08'", timeout=20000)
            assert pg.locator(".micgone").count() == 0 and pg.locator(".micwait").count() == 0
            assert pg.evaluate("CelerisMicImg.state().live.filter(u => u.includes('stem=mic0')).length") <= 2
            assert not errors, errors
            b.close()
    finally:
        p.terminate()
        p.wait(10)


class _Scope:
    """A stand-in for webapp's _OpenScope: the open project (name, generation) a test switches."""

    def __init__(self, name="p1"):
        self.cur, self.gen = name, 0

    def token(self):
        return (self.cur, self.gen)

    def enter(self, tok):
        from fastapi import HTTPException
        if self.token() != tok:
            raise HTTPException(409, "the open project changed")
        return f"project {self.cur} gen {self.gen}"


def test_task_endpoints_scoped_to_the_project(tmp_path):
    """Every task endpoint (webtasks.endpoint scope=) - the open project's identity in the key (two
    projects, or one made anew at the same folder: two tasks), a task finding another one open answers 409 and does not
    run, and the handler gets the project it was checked against (webtasks.bound). ReviewPicks / ManualPick / storage
    routers take the scope."""
    import asyncio
    from fastapi import HTTPException
    from celeris import manualpick_api, reviewpicks_api, storage_api, webtasks
    sc, ran, keys = _Scope(), [], []

    @webtasks.endpoint(what="probe", scope=sc)
    def probe(x: int):
        ran.append(webtasks.bound.get())
        return webtasks.bound.get()
    real = webtasks.Tasks.start
    webtasks.Tasks.start = lambda self, k, fn, *a: keys.append(k) or real(self, k, fn, *a)
    try:
        assert asyncio.run(probe(x=1)) == "project p1 gen 0"
        sc.cur = "p2"
        assert asyncio.run(probe(x=1)) == "project p2 gen 0"
        sc.gen += 1                                    # a project made anew at p2's folder
        assert asyncio.run(probe(x=1)) == "project p2 gen 1"
        assert len({k[2] for k in keys}) == 3
        # the project changes between the request (key) and the task's start: refused, not run
        sc2 = _Scope()
        toks = iter([("p1", 0)])
        sc2.token = lambda: next(toks, ("p2", 0))

        @webtasks.endpoint(what="probe late", scope=sc2)
        def late(x: int):
            ran.append("late")
        with pytest.raises(HTTPException) as e:
            asyncio.run(late(x=2))
        assert e.value.status_code == 409 and "late" not in ran
        assert webtasks.bound.get() is None                       # (not left bound)
        # the routers' task endpoints are scoped: a request's key holds the scope's token
        for mod in (manualpick_api, storage_api, reviewpicks_api):
            keys.clear()
            r = mod.router(lambda: (_ for _ in ()).throw(HTTPException(404, "no project")), scope=_Scope("p9"))
            ends = [x for x in r.routes if (("POST" in (getattr(x, "methods", None) or ()) and x.path.endswith(("/train", "/suggest", "/free")))
                                            or x.path.endswith(("/reviewpicks/state", "/reviewpicks/mic")))]
            assert ends, mod.__name__
            for route in ends:
                kw = {"body": {"job": "001"}} if "POST" in route.methods else {"job": "001", "stem": "m"}
                if route.path.endswith("/state"):
                    kw = {"job": "001", "accept_encoding": ""}
                with pytest.raises(HTTPException):
                    asyncio.run(route.endpoint(**kw))
                assert keys[-1][2] == ("p9", 0), (mod.__name__, route.path)
    finally:
        webtasks.Tasks.start = real


def _second_project(tmp_path, name):
    from celeris.project import Project
    return Project(str(tmp_path / name))


@pytest.mark.skipif(os.name == "nt", reason="Windows deletes and renames no open catalog")
def test_open_scope_binds_the_project_and_sees_a_reopen(tmp_path):
    """webapp's _OpenScope: another project opened after a task's check does not move the task:
    its handler's _prj gives A, never B; A closed (it left the served set) refuses A's token; a project made anew at
    its folder (another project.db) is a new generation, so a request then is another task and the old token is
    refused."""
    from fastapi import HTTPException
    from celeris import webtasks
    from celeris.webapp import create
    a = _second_project(tmp_path, "a")
    b = _second_project(tmp_path, "b")
    app = create(str(tmp_path / "web"), project_dir=a.root)
    sc, prj_of, serve, leave = app.state.open_scope, app.state.project_of, app.state.serve, app.state.leave
    tok = sc.token()
    seen = []

    def work():                                       # B opened between the check and the handler's lookup
        assert serve(b.root, recent=True) == "ok"
        seen.append(prj_of().root)
    webtasks._scoped(sc, tok, work)
    assert seen == [a.root]                           # the project it was checked against
    assert prj_of().root == b.root                    # (outside the task, naming none: the one opened last)
    assert sc.enter(tok).root == a.root               # A still served: its token holds
    assert leave(a.root)
    with pytest.raises(HTTPException) as e:           # A closed: refused
        sc.enter(tok)
    assert e.value.status_code == 409
    # B made anew at its folder: a new generation (its token changes; the old one is refused)
    t1 = sc.token()
    os.replace(os.path.join(b.root, "project.db"), os.path.join(b.root, "old.db"))
    _second_project(tmp_path, "b2")
    import shutil
    shutil.copy(os.path.join(tmp_path, "b2", "project.db"), os.path.join(b.root, "project.db"))
    t2 = sc.token()                                   # at once: not after _project's one-second shortcut
    assert t2[0] == t1[0] and t2[1] != t1[1]
    with pytest.raises(HTTPException):
        sc.enter(t1)
    assert sc.enter(t2).root == b.root


def test_rotational_probe_on_windows(tmp_path, monkeypatch):
    """os.major / os.minor are not on Windows; auto mode reached them through wanted() -> slow() with the
    cache and the project on different volumes. Elsewhere than Linux a disk is not known slow (a network fs still is)."""
    monkeypatch.setattr(localcache.sys, "platform", "win32")
    monkeypatch.delattr(os, "major", raising=False)
    monkeypatch.delattr(os, "minor", raising=False)
    monkeypatch.setattr(localcache, "_slow", {})
    assert localcache._rotational(12345) is False
    assert localcache.slow(str(tmp_path)) is False
    monkeypatch.setenv(localcache.ENV_DIR, str(tmp_path / "cache"))
    monkeypatch.setenv(localcache.ENV_MODE, "auto")
    real = os.stat

    class St:                                         # the project on another volume than the cache
        def __init__(self, st, dev):
            self._s, self.st_dev = st, dev

        def __getattr__(self, k):
            return getattr(self._s, k)
    monkeypatch.setattr(localcache.os, "stat", lambda p, *a, **k: St(real(p, *a, **k), 7 if "prj" in str(p) else 9))
    (tmp_path / "prj").mkdir()
    assert localcache.wanted(str(tmp_path / "prj")) is False


@pytest.mark.skipif(os.name == "nt", reason="Windows deletes and renames no open catalog")
def test_scope_entry_does_not_hold_a_switch(tmp_path, monkeypatch):
    """enter() stat'ed the disk and made the Project under switch_lock - a slow catalog check held every
    project switch. Now made outside it: another open during a slow make goes through at once, and the task then
    refuses."""
    import threading as th
    from fastapi import HTTPException
    from celeris import catalogdb
    from celeris.webapp import create
    a = _second_project(tmp_path, "a")
    b = _second_project(tmp_path, "b")
    app = create(str(tmp_path / "web"), project_dir=a.root)
    sc, serve = app.state.open_scope, app.state.serve
    tok = sc.token()
    os.replace(os.path.join(a.root, "project.db"), os.path.join(a.root, "old.db"))     # A made anew: enter makes it
    _second_project(tmp_path, "a2")
    import shutil
    shutil.copy(os.path.join(tmp_path, "a2", "project.db"), os.path.join(a.root, "project.db"))
    slow, real = th.Event(), catalogdb.check_on_open

    def slow_check(root):
        slow.set()
        time.sleep(1.5)
        return real(root)
    monkeypatch.setattr(catalogdb, "check_on_open", slow_check)
    out = {}

    def enter():
        try:
            out["prj"] = sc.enter(tok)
        except HTTPException as e:
            out["status"] = e.status_code
    t = th.Thread(target=enter)
    t.start()
    assert slow.wait(5)
    t0 = time.monotonic()
    assert serve(b.root, recent=True) == "ok"
    assert time.monotonic() - t0 < 0.5                # (not behind the slow make)
    t.join(10)
    assert out.get("status") == 409                   # A was made anew: not A's task any more


def test_every_task_route_is_scoped(tmp_path):
    """A route whose work runs as a dashboard task must name the open project it was asked from
    (webtasks.endpoint scope=webapp._OpenScope) - the model editor's /modelzone/op had none and an undo ran on another
    project after a switch. Structurally: every task endpoint of the app has a scope. At run time (every test:
    conftest's CELERIS_TASKS_STRICT) any other start of a task raises unless inside webtasks.unscoped(reason) -
    whichever helper or route starts it (test_unscoped_task_start_refused)."""
    from celeris.webapp import create
    a = _second_project(tmp_path, "a")
    app = create(str(tmp_path / "web"), project_dir=a.root)
    from celeris import access
    scoped, bad = [], []

    def walk(routes, prefix=""):
        # access.flat_routes: also inside included routers (FastAPI >= 0.13x keeps an included APIRouter as one
        # _IncludedRouter entry of app.routes: a walk of app.routes alone saw none of the routers' task endpoints)
        for path, route in access.flat_routes(routes, prefix):
            sub = getattr(route, "app", None)            # (a mounted application's own routes too)
            if sub is not None and hasattr(sub, "routes"):
                walk(sub.routes, path)
            mark = getattr(getattr(route, "endpoint", None), "celeris_task", None)
            if mark is not None:
                (scoped if mark["scope"] is not None else bad).append(path)
    walk(app.routes)
    assert not bad, bad
    for p in ("/api/project/modelzone/op", "/api/project/modelzone/open", "/api/project/reviewpicks/state",
              "/api/project/reviewpicks/mic", "/api/project/manualpick/train", "/api/project/storage/free",
              "/api/project/new", "/api/project/mics"):
        assert p in scoped, p


def test_unscoped_task_start_refused(tmp_path):
    """The route walk read only a handler's own source, so a helper or a thread starting a task escaped
    it. Now Tasks.start itself refuses (strict mode, the tests) a start outside endpoint(scope=) / unscoped(reason);
    and a thread a scoped task started may not look the open project up (it does not inherit the binding: it must be
    given the task's project)."""
    import threading as th
    from celeris import webtasks
    from celeris.webapp import create
    assert os.environ.get("CELERIS_TASKS_STRICT") == "1"

    def helper():                                         # (a route's helper starting a task by itself)
        return webtasks.tasks().start(("probe", "helper"), lambda: 1, "probe")
    with pytest.raises(RuntimeError, match="outside webtasks.endpoint"):
        helper()
    with webtasks.unscoped("test: a reason"):
        assert helper().future.result(5) == 1
    a = _second_project(tmp_path, "a")
    app = create(str(tmp_path / "web"), project_dir=a.root)
    sc, prj_of = app.state.open_scope, app.state.project_of
    out = {}

    def work():
        out["task"] = prj_of().root                       # the task's own thread: its bound project

        def in_thread():
            try:
                out["thread"] = prj_of().root
            except RuntimeError as e:
                out["thread"] = str(e)
        t = th.Thread(target=in_thread)
        t.start()
        t.join()

        def given(prj):                                   # given the task's project: fine
            out["given"] = prj.root
        t = th.Thread(target=given, args=(prj_of(),))
        t.start()
        t.join()
    webtasks._scoped(sc, sc.token(), work)
    assert out["task"] == a.root and out["given"] == a.root
    assert "looked up the open project" in out["thread"]


def test_model_editor_undo_refused_after_a_switch(tmp_path):
    """/modelzone/op (undo) asked while A was open, A -> B before it ran: 409, the editor not reached."""
    import asyncio
    from fastapi import HTTPException
    from celeris import modelzone_api
    sc = _Scope()
    toks = iter([("p1", 0)])
    sc.token = lambda: next(toks, ("p2", 0))
    reached = []
    r = modelzone_api.router(lambda: reached.append("project") or (_ for _ in ()).throw(HTTPException(404, "x")), scope=sc)
    op = [x for x in r.routes if x.path.endswith("/modelzone/op")][0]
    assert op.endpoint.celeris_task["scope"] is sc
    with pytest.raises(HTTPException) as e:
        asyncio.run(op.endpoint(body={"job": "001", "op": "undo"}))
    assert e.value.status_code == 409 and not reached


def test_revalidation_reads_the_copy_and_checks_it(tmp_path, cache):
    """The ETag is the digest of the bytes read for the answer - a 304 too - from the local copy
    on a slow disk. A copy whose access time was set (utime: Linux changes its ctime) still answers 304 (a sidecar
    vouched by ctime never matched again); bytes rewritten in place with the same inode, mtime and size get another
    ETag; a revalidation schedules the copy's overdue check like any answer (a stale copy is dropped)."""
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    prj, mc, pk = _project(tmp_path, n_mics=1)
    c = TestClient(create(str(tmp_path / "web"), project_dir=prj.root))
    q = {"job": pk.name, "stem": "mic01"}
    r = c.get("/api/project/micraw.png", params=q)
    local, src = micpreview.local_path(prj, mc.id, "mic01"), micview._preview(prj, mc, "mic01", ".png")
    assert os.path.exists(local) and r.headers["etag"] == micpreview.etag(open(local, "rb").read())
    localcache._touched.clear()                           # a new process: reading the copy sets its access time
    assert c.get("/api/project/micraw.png", params=q).status_code == 200
    r2 = c.get("/api/project/micraw.png", params=q, headers={"If-None-Match": r.headers["etag"]})
    assert r2.status_code == 304 and not r2.content
    # other bytes in place, same inode / size / mtime: another ETag
    st, data = os.stat(local), open(local, "rb").read()
    with open(local, "r+b") as f:
        f.seek(100)
        f.write(bytes(255 - x for x in data[100:110]))
    os.utime(local, ns=(st.st_atime_ns, st.st_mtime_ns))
    s2 = os.stat(local)
    assert (s2.st_ino, s2.st_size, s2.st_mtime_ns) == (st.st_ino, st.st_size, st.st_mtime_ns)
    r3 = c.get("/api/project/micraw.png", params=q, headers={"If-None-Match": r.headers["etag"]})
    assert r3.status_code == 200 and r3.headers["etag"] != r.headers["etag"]
    # the project's preview remade: a revalidation is answered from the copy once, and schedules its check
    t = os.stat(src).st_mtime + 5
    os.utime(src, (t, t))
    micpreview._checked.clear()
    r4 = c.get("/api/project/micraw.png", params=q, headers={"If-None-Match": r3.headers["etag"]})
    assert r4.status_code == 304
    assert micpreview.idle(10) and not os.path.exists(local)
