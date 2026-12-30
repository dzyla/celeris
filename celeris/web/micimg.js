// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Micrograph pictures for the pages (/api/project/micraw.png), fetched instead of set as an <img>'s src, so that:
//  - the one the user stepped past is cancelled (AbortController): its connection is free at once for the one now
//    shown (a browser has six per host; pictures of a quick run through the list queued behind each other);
//  - pictures are kept (blobs, the last MAX, reused for FRESH_MS, then asked again with the ETag: a remade micrograph
//    or a new denoised picture is not shown stale) for stepping back, and the next ones are fetched ahead (two at a
//    time; one that failed is not fetched ahead again for FAIL_MS);
//  - an error (a busy disk, a dropped connection, a 5xx) is tried again after RETRY_MS, the <img> getting 'micretry'
//    events for the page's note (dash.js micNote), and 'error' only when it is given up or final (4xx);
//  - the dashboard is told which micrographs come next (`hint`: GET /api/project/micprefetch, micpreview.py), so it
//    makes / copies them into its local cache before the page asks.
//   CelerisMicImg.show(im, url, chan)        im gets the picture (load / error as an <img>; im.dataset.url = url); the
//                                            chan's previous picture cancelled unless still wanted (shown or ahead)
//   CelerisMicImg.ahead(urls, chan)          these fetched next, in order; the chan's older ones not wanted cancelled
//   CelerisMicImg.hint(url, chan)            url: micprefetch with the stems (sent at most every HINT_MS per chan,
//                                            the newest), url from hintUrl(job, stems); around(list, i, n): next n + 1 back
//   CelerisMicImg.release(chan, im)          a page that ended: the chan's picture (im: only while it is the chan's)
//                                            and its ones ahead let go - a request or retry under way ends unless
//                                            another chan wants it
//   CelerisMicImg.state()                    {cached, live, ahead}: tests
const CelerisMicImg = (() => {
  const MAX = 32, AHEAD_AT_ONCE = 2, HINT_MS = 250;
  const conf = {RETRY_MS: [400, 1200, 3000, 6000], AFTER_MS: 150, FRESH_MS: 60000, FAIL_MS: 30000, REVOKE_MS: 60000};   // (conf: tests)
  const cache = new Map();                     // url -> {b: blob: URL, t: when fetched} (Map order = least recently used first)
  const failed = new Map();                    // url -> when it last failed (not fetched ahead again for FAIL_MS)
  const live = new Map();                      // url -> {ctl, p: Promise<blob: URL>, ahead}
  const chans = new Map();                     // chan -> {cur, im, ahead: [url]}
  const chan = c => { let s = chans.get(c); if (!s) chans.set(c, s = {cur: '', im: null, ahead: []}); return s; };
  const wanted = u => { for (const s of chans.values()) if (s.cur === u || s.ahead.includes(u)) return true; return false; };
  const drop = b => setTimeout(() => URL.revokeObjectURL(b), conf.REVOKE_MS);   // (an <img> given it just now still loads it)
  const put = (u, b, t) => {
    const old = cache.get(u);
    if (old && old.b !== b) drop(old.b);       // (a picture fetched again: its old blob let go)
    cache.delete(u); cache.set(u, {b, t});
    while (cache.size > MAX) {
      const [k, v] = cache.entries().next().value; cache.delete(k); drop(v.b);
    }
  };
  const sleep = (ms, sig) => new Promise((ok, no) => {
    const t = setTimeout(ok, ms);
    sig.addEventListener('abort', () => { clearTimeout(t); no(new DOMException('aborted', 'AbortError')); }, {once: true});
  });
  const tell = (u, n, err) => {                // the images waiting for u: a retry under way
    for (const s of chans.values()) if (s.cur === u && s.im) s.im.dispatchEvent(new CustomEvent('micretry', {detail: {n, error: String(err && err.message || err)}}));
  };
  const get = u => {
    const c = cache.get(u);
    if (c && Date.now() - c.t < conf.FRESH_MS) { put(u, c.b, c.t); return {p: Promise.resolve(c.b)}; }
    let e = live.get(u);
    if (e) return e;
    const ctl = new AbortController();
    const p = (async () => {
      for (let k = 0; ; k++) {
        try {             // (no-cache: asked with the ETag - a 304 is the browser's copy, a remade picture comes new)
          const r = await fetch(u, {signal: ctl.signal, credentials: 'same-origin', cache: 'no-cache'});
          if (r.ok) { const b = URL.createObjectURL(await r.blob()); put(u, b, Date.now()); failed.delete(u); return b; }
          const er = new Error(`HTTP ${r.status}`);
          er.final = r.status < 500 && r.status !== 408 && r.status !== 429;   // (missing file: the page says why)
          throw er;
        } catch (er) {
          if (ctl.signal.aborted || er.final || k >= conf.RETRY_MS.length) throw er;
          tell(u, k + 1, er);
          await sleep(conf.RETRY_MS[k], ctl.signal);
        }
      }
    })();
    e = {ctl, p, ahead: false};
    live.set(u, e);
    const done = () => { if (live.get(u) === e) live.delete(u); };     // (only its own entry: A, B, A again)
    p.then(done, er => { done(); if (!(er && er.name === 'AbortError')) failed.set(u, Date.now()); });
    return e;
  };
  const cancel = u => { const e = live.get(u); if (e && !wanted(u)) { e.ctl.abort(); live.delete(u); } };
  // the pictures ahead: AHEAD_AT_ONCE at a time, each chan's first first - only once the pictures shown have come and
  // AFTER_MS more (the page's own requests for them - picks, CTF - go first: on a slow link a picture ahead shared it
  // with the micrograph's picks, 0.2 -> 0.55 s a step through an 87 ms link)
  let pumpT = 0;
  const later = () => { clearTimeout(pumpT); pumpT = setTimeout(pump, conf.AFTER_MS); };
  const pump = () => {
    for (const s of chans.values()) { const e = s.cur && live.get(s.cur); if (e && !e.ahead) return; }
    let n = 0; live.forEach(e => { if (e.ahead) n++; });
    for (const s of chans.values()) for (const u of s.ahead) {
      if (n >= AHEAD_AT_ONCE) return;
      const c = cache.get(u);
      if ((c && Date.now() - c.t < conf.FRESH_MS) || live.has(u) || Date.now() - (failed.get(u) || -1e15) < conf.FAIL_MS) continue;
      const e = get(u); e.ahead = true; n++;
      e.p.then(pump, pump);
    }
  };
  const show = (im, u, c = 'main') => {
    const s = chan(c), prev = s.cur;
    s.cur = u; s.im = im; im.dataset.url = u;
    if (prev && prev !== u) cancel(prev);
    const e = get(u);
    e.ahead = false;
    e.p.then(b => { if (s.im === im && s.cur === u) im.src = b; },
      er => { if (er && er.name === 'AbortError') return; if (s.im === im && s.cur === u) im.dispatchEvent(new Event('error')); })
      .then(later);
    return im;
  };
  const ahead = (urls, c = 'main') => {
    const s = chan(c), old = s.ahead;
    s.ahead = (urls || []).filter(Boolean);
    old.forEach(u => { if (!s.ahead.includes(u)) cancel(u); });
    later();
  };
  const release = (c, im) => {
    const s = chans.get(c); if (!s || (im && s.im !== im)) return;
    const u = s.cur, a = s.ahead;
    s.cur = ''; s.im = null; s.ahead = [];
    if (u) cancel(u);
    a.forEach(cancel);
  };
  const hints = new Map();
  const hint = (u, c = 'main') => {
    let h = hints.get(c);
    if (!h) hints.set(c, h = {t: 0, want: '', timer: 0});
    h.want = u;
    const send = () => { h.timer = 0; h.t = Date.now(); if (h.want) fetch(h.want, {credentials: 'same-origin'}).catch(() => {}); h.want = ''; };
    if (h.timer) return;
    const wait = HINT_MS - (Date.now() - h.t);
    if (wait <= 0) send(); else h.timer = setTimeout(send, wait);
  };
  // the micprefetch request of a page's job for these stems (the page adds its project: wp / withProject)
  const hintUrl = (job, stems) => '/api/project/micprefetch?' + new URLSearchParams([['job', job], ...stems.map(x => ['stem', x])]);
  // the neighbours of item i of a list in the order the user goes: the next n, then the one before
  const around = (list, i, n = 8) => { const o = list.slice(i + 1, i + 1 + n); if (i > 0) o.push(list[i - 1]); return o; };
  const state = () => {
    let a = 0; live.forEach(e => { if (e.ahead) a++; });
    return {cached: [...cache.keys()], live: [...live.keys()], ahead: a, failed: [...failed.keys()]};
  };
  return {show, ahead, release, hint, hintUrl, around, state, conf};
})();
if (typeof window !== 'undefined') window.CelerisMicImg = CelerisMicImg;
if (typeof module !== 'undefined') module.exports = CelerisMicImg;
