# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Render the dashboard's job pages at several window sizes and check their layout.

    python scripts/dashboard_layout.py --url http://127.0.0.1:8765 [--jobs 044 012 ...] [--types Refine3D Pick]
        [--sizes 1280x720 1440x900 1920x1080 2560x1440] [--scales 1 1.5] [--browsers chromium firefox webkit]
        [--shots DIR] [--screens 2] [--project ROOT] [--all] [--fold-h 900] [--open-3d] [--json OUT] [--tab edit]
        [--forms Refine3D Extract ...] [--preset NAME] [--pages report] [--executable CHROME]
        [--fixture runstrip [--fixture-python PY]]

Opens /project#NNN for each job (default: the newest finished job of every type in the open project; --all: every
finished job) in each browser, window size and device scale factor (1.5 = Windows at 150 %), waits for the page to
settle and fails (exit 1) on a horizontal scroll of the page or of the job area, an element sticking out of the job
area, a figure or image taller than the window (not one marked data-tall-ok: the report route's gutter; not a Plotly
figure inside a card that scrolls on its own and fits the window), a JavaScript error or a failed request, the cards of
#stage (CARDS: a plot cut off by its card, an equal-scale plot drawn as a thin strip, a drawing or a lone picture much
smaller than its card - lone pictures only in the micrograph panel -, plot text cut off or over other text, a key-value
table's value far from its label - a right-aligned value column only in a table wider than 40rem), and - in windows at least
--fold-h px tall (900; 0: not checked) - on
  - a control of the page's head or hero (the header's actions, the key numbers, the buttons, fields, sliders and
    menus of #stage) below the window's foot: every control must be visible without scrolling the page (a control
    inside a list or panel that scrolls on its own counts as visible, as do a class gallery's cells; a part marked
    data-below-ok is left out);
  - a key number whose caption is cut short;
  - a control inside a part marked data-fit (the volume explorer, the 3D viewer's map choice and load size) that is
    not in view: below the window or scrolled out of a panel that scrolls on its own (those must fit as they are).
--open-3d also opens the class maps' 3D view where a page has one (#g3d: a classification's gallery, #lxcm: the
volume explorer's clusters) and checks that view as page "NNN 3D".
--forms TYPE ... also opens the New job form of each type (alone with --forms only) and chooses a preset in it: --preset
NAME, else its first preset (presets.js: its card then marked pressed); the form is checked as a page "form TYPE".
--pages people opens Project > People (web/people.js); --login NAME:PASSWORD logs in to a project with users first.
--pages compute opens Project > Compute & storage (web/compute.js) and also fails on an empty band taller than a quarter of
the window under one of its cards before the next part of the page, or a card that scrolls sideways (GAPS). --full saves
the whole page too.
--pages report opens the publication report (Project > Publication report, web/report.js; alone with --pages only) and
checks it as a page "report": besides the above, every route row has its node drawn in the lanes' gutter.
--fixture runstrip checks a project made for it (scripts/layout_fixtures.py, served by a dashboard of its own:
--fixture-python PY, one with Celeris' dependencies) instead of --url's: three jobs running with run strips of 3, 8
and 12 stages. Every page fails on a run strip whose stage sticks out of it, is narrower than 6rem or has its name
cut (more than two lines, or an ellipsis), or whose running stage's detail is squeezed beside its name or wraps to more
than 3 lines (RUNSTRIP).
--project opens that project in the dashboard first (the dashboard's open project changes). With --shots it also
saves screenshots (DIR/<browser>/<size>@<scale>/<NNN>_<type>[_k].png, k = the screen scrolled to); --json writes the
problems per page; --tab exemplar opens a model job's Exemplar (Open in Exemplar: every control of its header,
display bar, edit card and chips inside the window and the view, each of its four modes checked; TOPBARS_EX: the bars
over the view - location, display bar, chips, edit card - on none other, the go-to box and the residue's name whole, the
crosshair's atom line below the bars above it, every health cell whole); --tab NAME opens that
tab of a page with tabs (a model page's Edit: its bar over the view is
checked too, every control inside the view). Needs python playwright and its browsers (`playwright install chromium firefox webkit`); a running
dashboard with the project open (it only reads).
"""
import argparse
import json
import os
import re
import sys
import urllib.request

from celeris import terms as _terms
# the browser has acknowledged the current licence terms, as a user does once (web/terms.js, localStorage)
TERMS_SEEN = _terms.browser_seen()   # the licence dialog (web/terms.js) acknowledged in the checking browser

CHECK = r"""() => {
  const out = {page: 0, main: 0, stick: [], tall: []};
  const de = document.documentElement, main = document.querySelector('#main');
  out.page = Math.max(0, de.scrollWidth - de.clientWidth);
  if (!main) return out;
  out.main = Math.max(0, main.scrollWidth - main.clientWidth);
  const mr = main.getBoundingClientRect(), vh = window.innerHeight;
  const name = el => el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') +
    (typeof el.className === 'string' && el.className.trim() ? '.' + el.className.trim().split(/\s+/).slice(0, 2).join('.') : '');
  for (const el of main.querySelectorAll('*')) {
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) continue;
    const cs = getComputedStyle(el);
    if (cs.position === 'fixed' || cs.visibility === 'hidden') continue;
    let p = el.parentElement, clipped = false;          // inside a scroller of its own (a table, a strip): fine
    while (p && p !== main) { const o = getComputedStyle(p).overflowX; if (o === 'auto' || o === 'scroll' || o === 'hidden') { clipped = true; break; } p = p.parentElement; }
    if (!clipped && r.right > mr.right + 2 && out.stick.length < 8) out.stick.push(`${name(el)} +${Math.round(r.right - mr.right)}px`);
    if (/^(img|canvas|svg)$/i.test(el.tagName) && !el.closest('.js-plotly-plot, [data-tall-ok]') && r.height > vh * 1.02 && out.tall.length < 8)
      out.tall.push(`${name(el)} ${Math.round(r.height)}px`);
    // a figure in a card that scrolls on its own and fits the window (Every micrograph's #mpchartsw): never taller on screen
    let scroller = false;
    for (let q = el.parentElement; q && q !== main && !scroller; q = q.parentElement) { const o = getComputedStyle(q).overflowY; scroller = (o === 'auto' || o === 'scroll') && q.clientHeight <= vh * 1.02; }
    if (el.classList.contains('js-plotly-plot') && r.height > vh * 1.02 && !scroller && out.tall.length < 8) out.tall.push(`${name(el)} ${Math.round(r.height)}px`);
  }
  return out;
}"""

# a bar over a view (the model page's editing bar): every control inside the view's box
INVIEW = r"""() => {
  const out = [];
  for (const bar of document.querySelectorAll('.mr-edbar:not([hidden])')) {
    const v = bar.parentElement.getBoundingClientRect();
    for (const el of bar.querySelectorAll('button, input, label')) {
      const r = el.getBoundingClientRect();
      if (r.width && (r.left < v.left - 1 || r.right > v.right + 1 || r.top < v.top - 1 || r.bottom > v.bottom + 1)) out.push((el.id || el.textContent.trim()).slice(0, 20));
    }
  }
  return out.slice(0, 8);
}"""

# Exemplar (web/exemplar.js): the controls over the view inside it, the header's inside the window
INVIEW_EX = r"""() => {
  const out = [], v = document.querySelector('#exview'), vw = innerWidth, vh = innerHeight;
  if (!v) return ['no Exemplar view'];
  const V = v.getBoundingClientRect();
  for (const el of document.querySelectorAll('#exdisp button, #exdisp input, #exloc button, #exloc input, #excard button, #excard input, #excard select, #exchips button')) {
    const r = el.getBoundingClientRect(); if (!r.width || el.closest('[hidden]')) continue;
    if (r.left < V.left - 1 || r.right > V.right + 1 || r.top < V.top - 1 || r.bottom > V.bottom + 1) out.push((el.id || el.textContent.trim()).slice(0, 20));
  }
  for (const el of document.querySelectorAll('.ex-head button, .ex-modes button, .ex-left button, .ex-right .ex-tabs button')) {
    const r = el.getBoundingClientRect(); if (!r.width || el.closest('[hidden]')) continue;
    if (r.left < -1 || r.right > vw + 1 || r.top < -1 || r.bottom > vh + 1) { if (!el.closest('.ex-q, .ex-pane, .ex-wm')) out.push((el.id || el.textContent.trim()).slice(0, 20)); }
  }
  return out.slice(0, 10);
}"""

TOPBARS_EX = r"""() => {
  // Exemplar's bars over the view: the location chip, the display bar, the chips; none on another, the go-to box
  // whole, and the crosshair's atom line (drawn on the canvas at the page's _statusY) under any bar above it
  const out = [], v = document.querySelector('#exview'), root = document.querySelector('#exroot');
  if (!v || !root) return out;
  const V = v.getBoundingClientRect();
  const vis = e => e && !e.hidden && !e.closest('[hidden]') && e.getBoundingClientRect().width > 0;
  const bars = [['location', '#exloc'], ['display bar', '#exdisp'], ['chips', '#exchips'], ['edit card', '#excard']]
    .map(([k, s]) => [k, document.querySelector(s)]).filter(([, e]) => vis(e)).map(([k, e]) => [k, e.getBoundingClientRect()]);
  for (let i = 0; i < bars.length; i++) for (let j = i + 1; j < bars.length; j++) {
    const [a, A] = bars[i], [b, B] = bars[j];
    const w = Math.min(A.right, B.right) - Math.max(A.left, B.left), h = Math.min(A.bottom, B.bottom) - Math.max(A.top, B.top);
    if (w > 1 && h > 1) out.push(`${a} overlaps ${b} (${Math.round(w)} x ${Math.round(h)} px)`);
  }
  const loc = document.querySelector('#exloc'), go = loc && loc.querySelector('.mgo');
  if (vis(loc) && go) {
    const L = loc.getBoundingClientRect(), G = go.getBoundingClientRect();
    if (G.right > L.right + 1 || G.left < L.left - 1) out.push('location: the go-to box cut off');
    const b = loc.querySelector(':scope > b');
    if (b && (b.getBoundingClientRect().right > L.right + 1 || b.scrollWidth > b.clientWidth + 1)) out.push(`location: "${b.textContent.trim().slice(0, 30)}" cut short`);
  }
  const hb = document.querySelector('#exhealth');     // the health bar's cells whole: none cut by the bar or its own width
  if (vis(hb)) {
    const H = hb.getBoundingClientRect();
    for (const c of hb.querySelectorAll('.ex-hc')) {
      if (!vis(c)) continue;
      const C = c.getBoundingClientRect(), name = c.innerText.split('\n')[0].trim().slice(0, 20);
      if (C.right > H.right + 1 || C.left < H.left - 1) out.push(`health: "${name}" outside the bar`);
      else if ([...c.children].some(s => s.scrollWidth > s.clientWidth + 1)) out.push(`health: "${name}" cut short`);
    }
  }
  const y = root._statusY;
  if (typeof y === 'number') {
    const line = {l: V.left + 8, r: V.left + 8 + 420, t: V.top + y, b: V.top + y + 20};
    for (const [k, R] of bars) if (k !== 'edit card' && k !== 'chips' && R.left < line.r && R.right > line.l && R.top < line.b && R.bottom > line.t)
      out.push(`the atom line (y ${Math.round(y)}) under the ${k}`);
  }
  return out;
}"""

# the controls of the page's head and hero below the window's foot (reached only by scrolling the page), and the key
# numbers whose caption is cut short
FOLD = r"""() => {
  const out = {below: [], cut: [], unfit: []};
  const main = document.querySelector('#main');
  if (!main) return out;
  const foot = Math.min(window.innerHeight, main.getBoundingClientRect().bottom);
  const name = el => el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') +
    (typeof el.className === 'string' && el.className.trim() ? '.' + el.className.trim().split(/\s+/).slice(0, 2).join('.') : '') +
    ((el.textContent || el.value || '').trim() ? ' "' + String(el.textContent || el.value).trim().replace(/\s+/g, ' ').slice(0, 28) + '"' : '');
  const shown = el => {
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) return false;
    for (let p = el; p && p !== main; p = p.parentElement) {
      const cs = getComputedStyle(p);
      if (cs.visibility === 'hidden' || cs.display === 'none' || +cs.opacity === 0) return false;
      if (p !== el && p.tagName === 'DETAILS' && !p.open && !(el.tagName === 'SUMMARY' && el.parentElement === p)) return false;
    }
    return true;
  };
  const ownScroll = el => {                 // inside a list or panel that scrolls on its own: reachable without the page
    for (let p = el.parentElement; p && p !== main; p = p.parentElement) {
      const o = getComputedStyle(p).overflowY;
      if ((o === 'auto' || o === 'scroll') && p.scrollHeight > p.clientHeight + 2) return true;
    }
    return false;
  };
  const sel = '.jhead .acts button, .jhead .acts summary, #kpis .kc, #stage button, #stage input:not([type=hidden]), ' +
              '#stage select, #stage summary, #stage [role=slider], #stage textarea';
  for (const el of document.querySelectorAll(sel)) {
    if (!shown(el) || ownScroll(el) || el.closest('.rgrid, #jres, #jout, .tabs, .pane, .menu-list, [data-below-ok]')) continue;
    if (el.matches('.jpage.mrws #kpis .kc')) continue;      // a model page's key numbers sit below its workspace by design
    if (el.matches('.gal .cls')) continue;                   // a class gallery's cells are the items of a list (a Select of
                                                             // 42 classes: its 5th row at 1103 px of 1080): read by scrolling
    const r = el.getBoundingClientRect();
    if (r.top > foot - 4 && out.below.length < 8) out.below.push(`${name(el)} at ${Math.round(r.top)} px`);
  }
  for (const el of document.querySelectorAll(sel)) {      // data-fit parts: every control in view as the page is
    if (!el.closest('[data-fit]') || !shown(el) || el.closest('[data-below-ok]')) continue;
    const r = el.getBoundingClientRect();
    let out_of = r.bottom > foot + 1 ? 'the window' : '';
    for (let p = el.parentElement; p && p !== main && !out_of; p = p.parentElement) {
      const o = getComputedStyle(p).overflowY;
      if (o !== 'auto' && o !== 'scroll' && o !== 'hidden') continue;
      const pr = p.getBoundingClientRect();
      if (r.top < pr.top - 1 || r.bottom > pr.bottom + 1) out_of = 'its panel (' + name(p).slice(0, 30) + ')';
    }
    if (out_of && out.unfit.length < 8) out.unfit.push(`${name(el)} outside ${out_of}`);
  }
  for (const c of document.querySelectorAll('#kpis .kc .c')) {
    if (c.scrollWidth > c.clientWidth + 1 || c.scrollHeight > c.clientHeight + 2) out.cut.push(c.textContent.trim().slice(0, 40));
  }
  return out;
}"""


# pictures and text inside the job page's cards (#stage): a plot cut off by its card, an equal-scale plot drawn as a thin
# strip, a plot's drawing or a lone picture much smaller than its card, text of a plot cut off or on other text, and
# key-value rows whose value sits far from its label (the MotionCtf panel at 2576 x 902: 40 px patch grids in 830 px
# cards, a 30 A path on a -100..80 A axis, 200 px plots cut to 120 px, numbers 420 px from their labels)
CARDS = r"""() => {
  const out = {cut: [], strip: [], small: [], text: [], kv: []};
  const stage = document.querySelector('#stage');
  if (!stage) return out;
  const vw = innerWidth, vh = innerHeight;
  const name = el => el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') +
    (typeof el.className === 'string' && el.className.trim() ? '.' + el.className.trim().split(/\s+/).slice(0, 2).join('.') : '');
  const shown = el => {
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return false;
    for (let p = el; p && p !== document.body; p = p.parentElement) {
      const cs = getComputedStyle(p);
      if (cs.visibility === 'hidden' || cs.display === 'none' || +cs.opacity === 0) return false;
      if (p !== el && p.tagName === 'DETAILS' && !p.open) return false;
    }
    return true;
  };
  const box = r => ({l: r.left, t: r.top, r: r.right, b: r.bottom});
  const meet = (a, b) => ({l: Math.max(a.l, b.l), t: Math.max(a.t, b.t), r: Math.min(a.r, b.r), b: Math.min(a.b, b.b)});
  const W = a => Math.max(0, a.r - a.l), H = a => Math.max(0, a.b - a.t);
  // what of an element its card shows: its box cut by every ancestor that clips without scrolling, up to the job
  // area (#main scrolls the page) or a panel that scrolls on its own (its content is reached by scrolling it)
  const visible = el => {
    let v = box(el.getBoundingClientRect());
    for (let p = el.parentElement; p && p !== document.body && p.id !== 'main'; p = p.parentElement) {
      const cs = getComputedStyle(p);
      const cx = cs.overflowX !== 'visible', cy = cs.overflowY !== 'visible';
      if (!cx && !cy) continue;
      if (/auto|scroll/.test(cs.overflowX + cs.overflowY)) return {v, scroller: p};
      const pr = box(p.getBoundingClientRect());
      v = meet(v, {l: cx ? pr.l : -1e9, r: cx ? pr.r : 1e9, t: cy ? pr.t : -1e9, b: cy ? pr.b : 1e9});
    }
    return {v, scroller: null};
  };
  const union = rs => rs.reduce((u, r) => u ? {l: Math.min(u.l, r.l), t: Math.min(u.t, r.t), r: Math.max(u.r, r.r), b: Math.max(u.b, r.b)} : r, null);
  const cardOf = el => el.closest('figure, .panel, .vcard, .rcard, .mpplots > div, [data-card]') || el.parentElement;
  for (const gd of stage.querySelectorAll('.js-plotly-plot')) {
    if (!shown(gd) || !gd._fullLayout) continue;
    const id = name(gd), {v, scroller} = visible(gd);
    const svg = gd.querySelector('svg.main-svg');
    if (svg) {
      const s = box(svg.getBoundingClientRect()), sv = visible(svg);
      if (!sv.scroller && (s.b > sv.v.b + 2 || s.r > sv.v.r + 2) && out.cut.length < 8)
        out.cut.push(`${id} shows ${Math.round(W(sv.v))} x ${Math.round(H(sv.v))} of ${Math.round(W(s))} x ${Math.round(H(s))} px`);
    }
    const fl = gd._fullLayout;
    const equal = Object.keys(fl).some(k => /^[xy]axis\d*$/.test(k) && fl[k] && fl[k].scaleanchor);
    const areas = [...gd.querySelectorAll('.nsewdrag')].map(e => box(e.getBoundingClientRect())).filter(a => W(a) > 2 && H(a) > 2);
    const area = union(areas);
    if (equal && area && Math.max(W(area) / H(area), H(area) / W(area)) > 3 && out.strip.length < 8)
      out.strip.push(`${id} plot area ${Math.round(W(area))} x ${Math.round(H(area))} px at equal x / y scale`);
    // the drawing (lines, points, bars, images) against the card the plot fills
    const marks = union([...gd.querySelectorAll('.scatterlayer .trace path.js-line, .scatterlayer .point, .barlayer .point, .heatmaplayer image, .layer-above image, .imagelayer image')]
      .map(e => box(e.getBoundingClientRect())).filter(a => W(a) + H(a) > 0).map(a => meet(a, v)).filter(a => W(a) + H(a) > 0));
    if (marks && W(v) > 120 && H(v) > 80 && (equal || gd._fullLayout.xaxis && gd._fullLayout.xaxis.visible === false) &&
        W(marks) < 0.3 * W(v) && H(marks) < 0.3 * H(v) && out.small.length < 8)
      out.small.push(`${id} drawn ${Math.round(W(marks))} x ${Math.round(H(marks))} px in ${Math.round(W(v))} x ${Math.round(H(v))}`);
    // its text: none cut off, none on other text
    const texts = [...new Set(gd.querySelectorAll('.gtitle, .xtitle, .ytitle, .xtick text, .ytick text, .textpoint text, .legendtext, .annotation-text'))]
      .filter(t => t.textContent.trim() && shown(t)).map(t => ({t, r: box(t.getBoundingClientRect())})).filter(o => W(o.r) > 1 && H(o.r) > 1);
    for (const o of texts) {
      const tv = visible(o.t);
      if (!tv.scroller && (o.r.t < tv.v.t - 2 || o.r.b > tv.v.b + 2 || o.r.l < tv.v.l - 2 || o.r.r > tv.v.r + 2) && out.text.length < 8)
        out.text.push(`${id}: "${o.t.textContent.trim().slice(0, 30)}" cut off`);
    }
    for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++) {
      const a = texts[i], b = texts[j];
      if (a.t.contains(b.t) || b.t.contains(a.t)) continue;
      const m = meet(a.r, b.r), small = Math.min(W(a.r) * H(a.r), W(b.r) * H(b.r));
      if (W(m) * H(m) > 0.25 * small && out.text.length < 8)
        out.text.push(`${id}: "${a.t.textContent.trim().slice(0, 20)}" over "${b.t.textContent.trim().slice(0, 20)}"`);
    }
  }
  // a lone picture (img / canvas) of a micrograph panel's card (.mp: the micrograph, the spectrum): not under 30 % of
  // the card's width or height unless it fills most of the other (a picture held to its aspect by the card's height or
  // width). Other pages' thumbnails and stills sit in padded cards by design.
  for (const el of stage.querySelectorAll('.mp img, .mp canvas')) {
    if (el.closest('.js-plotly-plot') || !shown(el)) continue;
    const card = cardOf(el);
    if (!card || card === stage || [...card.querySelectorAll('img, canvas')].filter(shown).length > 1) continue;
    const r = el.getBoundingClientRect(), c = card.getBoundingClientRect();
    if (c.width < 200 || c.height < 120) continue;
    const fw = r.width / c.width, fh = r.height / c.height;
    if (((fw < 0.3 && fh < 0.6) || (fh < 0.3 && fw < 0.6)) && out.small.length < 8)
      out.small.push(`${name(el)} ${Math.round(r.width)} x ${Math.round(r.height)} px in ${name(card)} ${Math.round(c.width)} x ${Math.round(c.height)}`);
  }
  // key-value tables: the longest label's value within 160 px of it. A value column aligned right is a design of its
  // own (labels left, numbers right): checked only when the table is wider than 40rem
  const textBox = el => { const g = document.createRange(); g.selectNodeContents(el); const rs = [...g.getClientRects()].filter(q => q.width > 0); return rs.length ? union(rs.map(box)) : null; };
  for (const tb of stage.querySelectorAll('table')) {
    if (!shown(tb)) continue;
    const rows = [...tb.rows].filter(r => r.cells.length === 2 && shown(r));
    if (rows.length < 2 || rows.length < 0.8 * tb.rows.length) continue;
    const al = getComputedStyle(rows[0].cells[1]).textAlign;
    if (/right|end|center/.test(al) && tb.getBoundingClientRect().width <= 40 * parseFloat(getComputedStyle(document.documentElement).fontSize)) continue;
    let gap = Infinity;
    for (const r of rows) {
      const a = textBox(r.cells[0]), b = textBox(r.cells[1]);
      if (a && b && b.t < a.b && a.t < b.b) gap = Math.min(gap, b.l - a.r);
    }
    if (gap > 160 && gap < Infinity && out.kv.length < 8) out.kv.push(`${name(tb)}: values ${Math.round(gap)} px or more from their labels`);
  }
  return out;
}"""


OPEN_3D = "() => { const b = document.querySelector('#g3d, #lxcm'); if (b) b.click(); return !!b; }"

# a running job's run strip (dash.js runStrip, layout.css "the run strip"): every stage inside the strip and at least
# 6rem wide, its whole name readable (at most two lines, no ellipsis); the running stage's detail line not squeezed into
# a column beside the name (wrapped in a column narrower than 10rem and than its stage) nor wrapped to more than 3 lines
RUNSTRIP = r"""() => {
  const out = [], rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
  const lineH = el => { const cs = getComputedStyle(el); return parseFloat(cs.lineHeight) || 1.3 * parseFloat(cs.fontSize); };
  for (const rs of document.querySelectorAll('#main .rsteps')) {
    const strip = rs.closest('.runstrip') || rs, S = strip.getBoundingClientRect();
    if (!S.width) continue;
    [...rs.querySelectorAll('.rstep')].forEach((st, i) => {
      const r = st.getBoundingClientRect(), lab = st.querySelector('.rsh .rsn, .rsh b, .rsh .rslog');
      const nm = `stage ${i + 1} "${(lab || st).textContent.trim().slice(0, 24)}"`;
      if (r.right > S.right + 1 || r.left < S.left - 1) out.push(`${nm} outside the strip`);
      else if (r.width < 6 * rem) out.push(`${nm} ${Math.round(r.width)} px wide`);
      if (lab && (lab.getBoundingClientRect().height > 2.6 * lineH(lab) || lab.scrollHeight > lab.clientHeight + 1
                  || lab.scrollWidth > lab.clientWidth + 1)) out.push(`${nm}: its name cut`);
      const det = st.classList.contains('now') ? st.querySelector('.rsub') || st.querySelector('.rsh .muted') : null;
      if (det && det.textContent.trim()) {
        const d = det.getBoundingClientRect(), n = Math.round(d.height / lineH(det));
        if (n > 3) out.push(`${nm}: its detail in ${n} lines`);
        if (n > 1 && d.width < 10 * rem && d.width < 0.9 * r.width) out.push(`${nm}: its detail squeezed into ${Math.round(d.width)} px`);
      }
    });
  }
  return out.slice(0, 8);
}"""


def start_fixture(name: str, python: str) -> dict:
    """A project made by scripts/layout_fixtures.py NAME in a temporary folder and a dashboard serving it (CPU, its own
    config folder and password, the celeris package this script imported): {url, jobs}. Stopped and removed at exit."""
    import atexit
    import secrets
    import shutil
    import socket
    import subprocess
    import tempfile
    import threading
    import celeris
    tmp = tempfile.mkdtemp(prefix=f"celeris_layout_{name}_")
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    code = os.path.dirname(os.path.dirname(os.path.abspath(celeris.__file__)))
    os.environ["CELERIS_WEB_PASSWORD"] = pw = "layout-" + secrets.token_hex(8)   # (script_auth / browser_login use it)
    env = dict(os.environ, CELERIS_CONFIG_DIR=os.path.join(tmp, "cfg"), CELERIS_DEVICE="cpu", CELERIS_WEB_PASSWORD=pw,
               CELERIS_ACCEPT_LICENSE="1", CELERIS_GPU_LOCKS="off", CELERIS_UPDATE_CHECK="0",
               PYTHONPATH=os.pathsep.join(x for x in (code, os.environ.get("PYTHONPATH", "")) if x))
    proc = subprocess.Popen([python, os.path.join(os.path.dirname(os.path.abspath(__file__)), "layout_fixtures.py"), name,
                             os.path.join(tmp, "prj"), "--port", str(port), "--workdir", os.path.join(tmp, "web")],
                            env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def stop():
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)
    atexit.register(stop)
    out, jobs, url = [], [], ""
    for line in proc.stdout:
        out.append(line.rstrip())
        if line.startswith("jobs: "):
            jobs = line.split()[1:]
        m = re.search(r"Celeris dashboard on (https?://\S+?)\s", line)
        if m:
            url = m.group(1)
            break
    if not url:
        sys.exit(f"the {name} fixture's dashboard did not start:\n" + "\n".join(out[-30:]))
    threading.Thread(target=lambda: [None for _ in proc.stdout], daemon=True).start()     # (its output drained)
    return dict(url=url, jobs=jobs)


def assess(page, h, fold_h):
    """The layout problems of the page as it is now (CHECK; FOLD in windows at least fold_h px tall)."""
    probs = []
    res = page.evaluate(CHECK)
    if res["page"]:
        probs.append(f"page scrolls sideways by {res['page']} px")
    if res["main"]:
        probs.append(f"job area scrolls sideways by {res['main']} px")
    if res["stick"]:
        probs.append("sticks out: " + ", ".join(res["stick"]))
    if res["tall"]:
        probs.append("taller than the window: " + ", ".join(res["tall"]))
    strip = page.evaluate(RUNSTRIP)
    if strip:
        probs.append("run strip: " + "; ".join(strip))
    cards = page.evaluate(CARDS)
    for key, what in (("cut", "plot cut off by its card"), ("strip", "equal-scale plot drawn as a thin strip"),
                      ("small", "picture much smaller than its card"), ("text", "text cut off or overlapping"),
                      ("kv", "label and value far apart")):
        if cards[key]:
            probs.append(what + ": " + "; ".join(cards[key]))
    if fold_h and h >= fold_h:
        fold = page.evaluate(FOLD)
        if fold["below"]:
            probs.append("below the window (the page must scroll): " + ", ".join(fold["below"]))
        if fold["cut"]:
            probs.append("key number captions cut short: " + "; ".join(fold["cut"]))
        if fold["unfit"]:
            probs.append("data-fit controls not in view: " + ", ".join(fold["unfit"]))
    return probs


def job_list(url, picks, types, every=False):
    with urllib.request.urlopen(url.rstrip("/") + "/api/project", timeout=30) as f:
        jobs = json.load(f)["jobs"]
    if picks:
        return [j for j in jobs if any(j["name"].startswith(p) for p in picks)]
    if every:
        return sorted((j for j in jobs if j["status"] == "finished" and (not types or j["type"] in types)), key=lambda j: j["name"])
    newest = {}
    for j in jobs:                      # the newest finished job of each type
        if j["status"] == "finished" and (not types or j["type"] in types):
            newest[j["type"]] = j
    return sorted(newest.values(), key=lambda j: j["name"])


def open_project(url, root):
    req = urllib.request.Request(url.rstrip("/") + "/api/project/open", data=json.dumps({"root": root}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as f:
        return json.load(f)["root"]


PRESET = r"""async (name) => {
  if (!name) name = ((PSET.list || [])[0] || {}).name || '';
  if (name) await presetApply(name);
  return name;
}"""


def _where(err):
    """' (file.js:line)' of a page error's first stack frame in a dashboard script, '' when it has none."""
    m = re.search(r"/(?:static/)?([\w.-]+\.js)[^:\s]*:(\d+):\d+", getattr(err, "stack", "") or "")
    return f" ({m.group(1)}:{m.group(2)})" if m else ""


def open_form(page, typ, preset, wait):
    """The New job form of a job type with a preset chosen in it; problems found on the way."""
    probs = []
    page.evaluate("t => jobForm(t, {})", typ)
    try:
        page.wait_for_function("typeof PSET !== 'undefined' && PSET.loaded && document.querySelector('#psbox')", timeout=30000)
    except Exception:                   # noqa: BLE001 - reported
        return ["the form or its presets did not open"]
    page.wait_for_timeout(int(wait * 1000))
    name = page.evaluate(PRESET, preset)
    page.wait_for_timeout(800)
    if page.query_selector("#psnote .err"):
        probs.append("preset note: " + page.inner_text("#psnote")[:200])
    # the chosen preset's card is marked pressed (presets.js: a row of cards since the one pattern for every type)
    if name and name not in page.eval_on_selector_all('.pschoose[aria-pressed="true"]', "bs => bs.map(b => b.dataset.p)"):
        probs.append(f"preset {name!r} not shown as chosen")
    return probs


PAGES = {"report": ("CelerisReport.show()", '.jpage[data-page="report"] .rpfinals, .jpage[data-page="report"] .rpempty'),
         "people": ("CelerisPeople.page()", "#pplbody .pplt, #pplbody #ppladd"),
         "compute": ("computePage()", "#csstore #stgjobs, #csstore .stg .err")}
# Project > Compute & storage (compute.js, layout.css .cscols): an empty band under a card in its column taller than a
# quarter of the window (at least 200 px) before the next part of the page - the space a short card beside a tall one
# leaves, or a column shorter than the one beside it; and a card wider than its column (its content scrolls sideways)
GAPS = r"""() => {
  const page = document.querySelector('#cspage');
  if (!page) return [];
  const lim = Math.max(200, 0.25 * window.innerHeight), out = [];
  const name = el => el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') + (typeof el.className === 'string' && el.className.trim() ? '.' + el.className.trim().split(/\s+/)[0] : '');
  const els = [...page.querySelectorAll('.cssec > *')].filter(e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; });
  for (const e of els) {
    const a = e.getBoundingClientRect();
    let best = null;
    for (const f of els) {
      if (f === e || e.contains(f) || f.contains(e)) continue;
      const b = f.getBoundingClientRect(), ov = Math.min(a.right, b.right) - Math.max(a.left, b.left);
      if (ov < 0.5 * Math.min(a.width, b.width) || b.top < a.bottom - 1) continue;
      if (!best || b.top < best.top) best = b;
    }
    if (best && best.top - a.bottom > lim) out.push(`empty band of ${Math.round(best.top - a.bottom)} px under ${name(e)}`);
    if (e.scrollWidth > e.clientWidth + 2) out.push(`${name(e)} scrolls sideways (${e.scrollWidth} px in ${e.clientWidth})`);
  }
  return out;
}"""
ROUTE = r"""() => {
  const rows = document.querySelectorAll('#rproute .rprow').length, nodes = document.querySelectorAll('#rpsvg circle:not(.ring)').length;
  return rows === nodes ? '' : `route: ${rows} rows but ${nodes} nodes drawn`;
}"""


def open_page(page, name, wait):
    """A page of the dashboard that is not a job's (PAGES); problems found on the way."""
    show, ready = PAGES[name]
    page.evaluate(f"() => {show}")
    try:
        page.wait_for_selector(ready, timeout=60000)
    except Exception:                   # noqa: BLE001 - reported
        return [f"the {name} page did not open"]
    page.wait_for_timeout(int(wait * 1000))
    if name == "compute":
        return page.evaluate(GAPS)
    out = page.evaluate(ROUTE) if name == "report" else ""
    return [out] if out else []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--jobs", nargs="*", default=[], help="job numbers or name prefixes")
    ap.add_argument("--types", nargs="*", default=[], help="job types (newest finished of each)")
    ap.add_argument("--sizes", nargs="*", default=["1280x720", "1440x900", "1920x1080", "2560x1440"])
    ap.add_argument("--scales", nargs="*", type=float, default=[1.0, 1.5])
    ap.add_argument("--browsers", nargs="*", default=["chromium"])
    ap.add_argument("--shots", default="", help="folder for screenshots")
    ap.add_argument("--screens", type=int, default=1, help="screenshots per page, scrolling the job area")
    ap.add_argument("--full", action="store_true", help="also one screenshot of the whole job area (_full)")
    ap.add_argument("--wait", type=float, default=2.5, help="seconds to let a page settle")
    ap.add_argument("--idle", type=float, default=15, help="seconds to wait at most for the network to go idle (a page "
                    "that polls never does)")
    ap.add_argument("--project", default="", help="open this project in the dashboard first")
    ap.add_argument("--all", action="store_true", help="every finished job, not the newest of each type")
    ap.add_argument("--fold-h", type=int, default=900, help="in windows at least this tall every control of the head "
                    "and the hero must be visible without scrolling the page (0: not checked)")
    ap.add_argument("--open-3d", action="store_true", help="also open and check the class maps' 3D view (#g3d / #lxcm)")
    ap.add_argument("--json", default="", help="write the problems per page to this file")
    ap.add_argument("--forms", nargs="*", default=[], help="New job forms to check, a preset chosen in each")
    ap.add_argument("--preset", default="", help="the preset chosen in the --forms forms (default: the first goal / preset)")
    ap.add_argument("--pages", nargs="*", default=[], choices=sorted(PAGES), help="other pages to check (report, people, compute)")
    ap.add_argument("--login", default="", help="NAME:PASSWORD of a project user (a project with users: docs/multi-user.md)")
    ap.add_argument("--storage", nargs="*", default=[], help="KEY=VALUE pairs put in localStorage before each page loads "
                    "(a page's remembered view, e.g. celeris-tomo-view-TomoPick=tilts, celeris-tomo-tmode=ob)")
    ap.add_argument("--tab", default="", help="open this tab of pages with tabs first (e.g. structs: a model page's "
                    "Structures; exemplar: Exemplar's modes; exemplar:structs: those, then its right column's Structures tab)")
    ap.add_argument("--executable", default="", help="the browser program to launch (chromium only; e.g. a chrome "
                    "binary of another playwright install), run with software WebGL (SwiftShader)")
    ap.add_argument("--fixture", default="", help="check a project made for it instead of a running dashboard's "
                    "(scripts/layout_fixtures.py: runstrip = jobs running with run strips of 3, 8 and 12 stages); "
                    "its jobs are the pages checked unless --jobs names others")
    ap.add_argument("--fixture-python", default="", help="the python that makes the fixture and serves it (one with "
                    "Celeris' dependencies; default: this one)")
    a = ap.parse_args(argv)
    if a.fixture:
        fx = start_fixture(a.fixture, a.fixture_python or sys.executable)
        a.url, a.jobs = fx["url"], a.jobs or fx["jobs"]
        print(f"fixture {a.fixture}: {a.url}, jobs {' '.join(fx['jobs'])}", flush=True)
    from celeris import webauth
    webauth.script_auth(a.url)                      # (every dashboard has a password: webauth.py)
    from playwright.sync_api import sync_playwright
    root = open_project(a.url, a.project) if a.project else ""
    jobs = job_list(a.url, a.jobs, a.types, a.all) if (a.jobs or a.types or a.all or not (a.forms or a.pages)) else []
    jobs += [dict(name=f"form {t}", type=t, form=True) for t in a.forms]
    jobs += [dict(name=n, type=n, page=True) for n in a.pages]
    if not jobs:
        sys.exit("no jobs to show")
    bad, report = 0, []
    with sync_playwright() as pw:
        for bname in a.browsers:
            if a.executable and bname == "chromium":
                browser = pw.chromium.launch(executable_path=a.executable,
                                             args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader"])
            else:
                browser = getattr(pw, bname).launch()
            for size in a.sizes:
                w, h = (int(x) for x in size.split("x"))
                for sc in a.scales:
                    ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=sc)
                    ctx.add_init_script(TERMS_SEEN)                       # the licence dialog (web/terms.js) would cover the page
                    if not a.login:
                        webauth.browser_login(ctx, a.url)                 # (the dashboard's password: a login link)
                    page = ctx.new_page()
                    errs = []
                    page.on("pageerror", lambda e: errs.append(str(e) + _where(e)))
                    page.on("console", lambda m: errs.append(m.text) if m.type == "error" and "Failed to load resource" not in m.text else None)
                    page.on("response", lambda r: errs.append(f"HTTP {r.status} {r.url.split('?')[0].split('/', 3)[-1]}")
                            if r.status >= 400 and not any(k in r.url for k in ("favicon", "/api/project/snapshot")) else None)
                    for kv in a.storage:        # a remembered view / mode to check
                        k, v = kv.split("=", 1)
                        page.add_init_script(f"try {{ localStorage.setItem({json.dumps(k)}, {json.dumps(v)}); }} catch (e) {{}}")
                    if root:                    # the page asks for the project it shows
                        page.add_init_script(f"sessionStorage.setItem('celeris-project', {json.dumps(root)})")
                    if a.login:                 # a project with users: its login first
                        page.goto(a.url.rstrip("/") + "/login", wait_until="domcontentloaded")
                        nm, pw_ = a.login.split(":", 1)
                        page.fill("input[name=user]", nm)
                        page.fill("input[name=password]", pw_)
                        page.click("button")
                        page.wait_for_load_state("domcontentloaded")
                    page.goto(a.url.rstrip("/") + "/project", wait_until="domcontentloaded")
                    page.wait_for_timeout(1500)
                    first = list(errs)                  # errors while the dashboard loads: reported with the first page
                    for j in jobs:
                        errs[:] = first
                        first = []
                        if j.get("form") or j.get("page"):
                            probs = open_page(page, j["name"], a.wait) if j.get("page") else open_form(page, j["type"], a.preset, a.wait)
                            probs += assess(page, h, a.fold_h) + [f"js: {e[:200]}" for e in errs]
                            tag = f"{bname} {size}@{sc:g} {j['name']}"
                            print(("FAIL " if probs else "ok   ") + tag + ("".join("\n     " + p for p in probs)), flush=True)
                            bad += bool(probs)
                            report.append(dict(job=j["name"], type=j["type"], browser=bname, size=size, scale=sc, problems=probs))
                            if a.shots:
                                d = os.path.join(a.shots, bname, f"{size}@{sc:g}")
                                os.makedirs(d, exist_ok=True)
                                page.screenshot(path=os.path.join(d, f"page_{j['name']}.png" if j.get("page") else f"form_{j['type']}.png"))
                                if a.full and j.get("page"):    # the whole page: the frame let to grow for the picture
                                    page.evaluate("() => { const w = document.querySelector('.wrap'); w.dataset.h = w.style.height; w.style.height = 'auto'; document.querySelector('#main').style.overflow = 'visible'; }")
                                    page.wait_for_timeout(400)
                                    page.screenshot(path=os.path.join(d, f"page_{j['name']}_full.png"), full_page=True)
                                    page.evaluate("() => { const w = document.querySelector('.wrap'); w.style.height = w.dataset.h || ''; document.querySelector('#main').style.overflow = ''; }")
                            continue
                        page.evaluate("n => { location.hash = n; }", j["name"][:3])
                        try:
                            page.wait_for_load_state("networkidle", timeout=int(a.idle * 1000))
                        except Exception:       # noqa: BLE001 - a page that polls never goes idle
                            pass
                        probs = []
                        try:
                            page.wait_for_selector(f'.jpage[data-type="{j["type"]}"] .jhead', timeout=30000)
                        except Exception:       # noqa: BLE001 - reported below
                            probs.append("the job page did not open")
                        page.wait_for_timeout(int(a.wait * 1000))
                        if a.tab.split(":")[0] == "exemplar" and j["type"] in ("FitModel", "RefineModel", "ModelFromSequence", "Structor"):
                            b_ = page.query_selector("#mrlex") or page.query_selector("#ex5open")   # (the light first screen's)
                            if b_:
                                b_.click()
                            try:
                                page.wait_for_function("() => { const s = document.querySelector('#stage'); return s && s._ex && s._edit && s._edit.info; }", timeout=180000)
                            except Exception:       # noqa: BLE001 - reported
                                probs.append("Exemplar did not open")
                            page.wait_for_timeout(2500)
                            for mode in ("fix", "whole", "build", "deposit"):
                                page.evaluate("m => document.querySelector('#stage')._ex.setMode(m)", mode)
                                page.wait_for_timeout(1200)
                                out = page.evaluate(INVIEW_EX)
                                if out:
                                    probs.append(f"{mode}: outside the view / window: " + ", ".join(out))
                                probs += [f"{mode}: {p_}" for p_ in page.evaluate(TOPBARS_EX)]
                                if mode != "fix":
                                    probs += [f"{mode}: {p_}" for p_ in assess(page, h, a.fold_h)]
                                if a.shots:                 # each mode's screen (DIR/.../<NNN>_<type>_<mode>.png)
                                    d_ = os.path.join(a.shots, bname, f"{size}@{sc:g}")
                                    os.makedirs(d_, exist_ok=True)
                                    page.screenshot(path=os.path.join(d_, f"{j['name'][:3]}_{j['type']}_{mode}.png"))
                            page.evaluate("() => document.querySelector('#stage')._ex.setMode('fix')")
                            page.wait_for_timeout(800)
                            rt = a.tab.split(":", 1)[1] if ":" in a.tab else ""
                            if rt:                          # exemplar:structs - a tab of the right column too
                                b_ = page.query_selector(f'#exrtabs [data-exrt="{rt}"]')
                                if not b_:
                                    probs.append(f"Exemplar has no {rt} tab")
                                else:
                                    b_.click()
                                    page.wait_for_timeout(2000)
                                    out = page.evaluate(INVIEW_EX)
                                    if out:
                                        probs.append(f"{rt}: outside the view / window: " + ", ".join(out))
                                    if a.shots:
                                        d_ = os.path.join(a.shots, bname, f"{size}@{sc:g}")
                                        os.makedirs(d_, exist_ok=True)
                                        page.screenshot(path=os.path.join(d_, f"{j['name'][:3]}_{j['type']}_{rt}.png"))
                        elif a.tab:
                            lv = page.query_selector("#mrlview")    # a model job's light first screen: its 3D page first
                            if lv:
                                lv.click()
                                try:
                                    page.wait_for_selector("#stage.mr-stage [role=tab]", timeout=60000)
                                except Exception:       # noqa: BLE001 - the tab is then not found, reported below
                                    pass
                            tb = page.query_selector(f'#stage [role=tab][data-tab="{a.tab}"]')
                            if tb:
                                tb.click()
                                page.wait_for_timeout(1500)
                                out = page.evaluate(INVIEW)
                                if out:
                                    probs.append("outside the view: " + ", ".join(out))
                        probs += assess(page, h, a.fold_h)
                        probs += [f"js: {e[:200]}" for e in errs]
                        tag = f"{bname} {size}@{sc:g} {j['name'][:3]} {j['type']}"
                        print(("FAIL " if probs else "ok   ") + tag + ("".join("\n     " + p for p in probs)), flush=True)
                        bad += bool(probs)
                        stages = page.evaluate("() => document.querySelectorAll('#main .rsteps .rstep').length")
                        report.append(dict(job=j["name"], type=j["type"], browser=bname, size=size, scale=sc, problems=probs,
                                           strip_stages=stages))
                        if a.shots:
                            d = os.path.join(a.shots, bname, f"{size}@{sc:g}")
                            os.makedirs(d, exist_ok=True)
                            for k in range(a.screens):
                                if k:
                                    page.evaluate("k => { const m = document.querySelector('#main'); if (m) m.scrollTop = k * m.clientHeight * 0.9; }", k)
                                    page.wait_for_timeout(700)
                                page.screenshot(path=os.path.join(d, f"{j['name'][:3]}_{j['type']}{'_' + str(k) if k else ''}.png"))
                            page.evaluate("() => { const m = document.querySelector('#main'); if (m) m.scrollTop = 0; }")
                            if a.full:                  # the whole job area: the frame let to grow for the picture
                                page.evaluate("() => { const w = document.querySelector('.wrap'); w.dataset.h = w.style.height; w.style.height = 'auto'; document.querySelector('#main').style.overflow = 'visible'; }")
                                page.wait_for_timeout(400)
                                page.screenshot(path=os.path.join(d, f"{j['name'][:3]}_{j['type']}_full.png"), full_page=True)
                                page.evaluate("() => { const w = document.querySelector('.wrap'); w.style.height = w.dataset.h || ''; document.querySelector('#main').style.overflow = ''; }")
                        if a.open_3d and page.evaluate(OPEN_3D):    # the class maps' 3D view, checked as a page of its own
                            errs[:] = []
                            page.wait_for_timeout(int(a.wait * 1000) + 4000)
                            probs = assess(page, h, a.fold_h) + [f"js: {e[:200]}" for e in errs]
                            print(("FAIL " if probs else "ok   ") + tag + " 3D" + ("".join("\n     " + p for p in probs)), flush=True)
                            bad += bool(probs)
                            report.append(dict(job=j["name"], type=j["type"], view="3D", browser=bname, size=size, scale=sc, problems=probs))
                            if a.shots:
                                page.screenshot(path=os.path.join(a.shots, bname, f"{size}@{sc:g}", f"{j['name'][:3]}_{j['type']}_3d.png"))
                    ctx.close()
            browser.close()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(report, f, indent=1)
    print(f"{bad} page(s) with problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
