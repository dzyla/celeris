// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The project's jobs as nodes (jobgraph.py): a node per job with an input
// socket per input of its type and an output socket per kind it gives (movies, micrographs, locations, particles,
// poses, classes, maps, masks, models), a wire per stored input, coloured by what flows. A click shows the job below
// the graph (focusJob, live.js) with its page one click away; dragging a node moves it in this browser only; the
// background pans, the wheel zooms, the bar under the graph drags its height (kept in this browser). Under a node's
// title its progress (the job list's line); ⚙ opens its panel: its settings, run / start it. "Session line": only the
// Live session's jobs and the jobs wired to them.
// Wiring (phase 5, jobgraph.wire): drag from an output dot to an input - the inputs that can take it light up, one that
// cannot says why under the pointer; a job that has not started is made again with it, a stopped / failed one runs
// again with it, a finished or running one is never changed (a draft copy takes the wire). Dropped on empty space: a
// menu of the jobs that can take it (the job page's Next first) makes a draft there. A click on a wire selects it
// (Disconnect / Delete key). A draft (dashed) is a job not made yet: its ⚙ runs it once, adds it to Live or removes it.
// Triggers (phase 6, livebranch.py): a session's stage and a Live node show when they run (⏱ line; a click opens the
// node's panel: the trigger menu, ▶ ❚❚ ■, the important settings). A Live node ("b<n>", dashed blue) is a draft the
// session runs in rounds beside its stages; its rounds are folded into it, its outputs are its newest finished round.
// Tidy (jgStack, jgLayout): jobs of one type made on the same input (attempts: ended, not a stage's) fold into one
// card, "×N" (the one work went on from shown; ×N opens them, kept per browser); a node draws only its wired sockets
// as rows, the others as dots on its bottom line (Details: every socket and the important settings); columns from the
// longest path (a job without inputs next to the job it feeds), ordered within a column to cross fewer wires, a long
// line wrapped into rows where the fewest wires cross from one row to the next.
// Chains (jgStack): 3 or more jobs of one type each made from the one before (model building) fold into one card too,
// "×N in a chain" (the last link shown, or a final one). Layout (jgTB): left to right (columns, wrapped into rows) or
// top to bottom (a row per step, each job under the job it was made from, wires only downwards); kept per browser.
// Used for the result (jgResult, jgResultCut): only the jobs a final job was made from, every other job counted on the
// job it branched from ("+N not continued": a click shows them in place).
// Focus (jgFam, as the job list's Flow): a click on a job lights its flow - what it was made from and every job made
// from it, or only the jobs after it - and dims the rest; ✕ All jobs or Esc ends it.
const JG_W = 232, JG_HEAD = 28, JG_INFO = 17, JG_ROW = 18, JG_SET = 15, JG_NSET = 3;
const jgView = {x: 24, y: 16, k: 0.9, fitted: false};
let jgDrag = null, jgData = null, jgMenu = null, jgSel = null, jgGen = 0, jgFocus = null;   // (jgFocus: the node shown below)
// focus (as the job list's Flow): the clicked job's flow lit - what it was made from and every job made from it (or only
// the jobs after it), the others dimmed; ✕ All jobs ends it (the job stays shown below)
let jgFam = null, jgAfter = false, jgOnly = false, jgProj = null, jgLast = null;   // (jgOnly: the other jobs hidden;
// jgProj: the project these belong to - another project starts clear; jgLast: the last drawing's signature and layout)
const jgSocket = k => `var(--sk-${k || 'other'}, var(--line))`;
const jgProjNow = () => typeof PROJECT !== 'undefined' && PROJECT ? PROJECT : '';
const jgPosKey = (tb = jgTB(), proj = jgProjNow()) => 'celeris.jobgraph.' + (tb ? 'tb.' : '') + proj;
const jgPos = () => { try { return JSON.parse(localStorage.getItem(jgPosKey()) || '{}'); } catch (e) { return {}; } };
const jgPref = (k, d, v) => { try { if (v !== undefined) localStorage.setItem('celeris.jobgraph.' + k, v ? '1' : '0');
  const x = localStorage.getItem('celeris.jobgraph.' + k); return x === null ? d : x === '1'; } catch (e) { return d; } };
const jgDetails = v => jgPref('details', false, v), jgFold = v => jgPref('fold', true, v), jgResult = v => jgPref('result', false, v);
// the layout: top to bottom (true) or left to right (false, the default); hand-placed positions are kept per layout
const jgTB = v => { try { if (v !== undefined) localStorage.setItem('celeris.jobgraph.layout', v ? 'tb' : 'lr');
  return localStorage.getItem('celeris.jobgraph.layout') === 'tb'; } catch (e) { return false; } };
const jgOpenKey = () => 'celeris.jobgraph.open.' + (typeof PROJECT !== 'undefined' && PROJECT ? PROJECT : '');
const jgOpen = () => { try { return new Set(JSON.parse(localStorage.getItem(jgOpenKey()) || '[]')); } catch (e) { return new Set(); } };
function jgToggleOpen(key) {
  const o = jgOpen(); o.has(key) ? o.delete(key) : o.add(key);
  try { localStorage.setItem(jgOpenKey(), JSON.stringify([...o].slice(-200))); } catch (e) {}
}
const jgLine = () => { try { return localStorage.getItem('celeris.jobgraph.line') !== '0'; } catch (e) { return true; } };
// the graph's height as the user dragged it (px), null: as tall as its jobs (at most 720 px)
const jgHeight = h => { try { if (h !== undefined) h === null ? localStorage.removeItem('celeris.jobgraph.h') : localStorage.setItem('celeris.jobgraph.h', String(Math.round(h)));
  const v = +localStorage.getItem('celeris.jobgraph.h'); return v > 0 ? v : null; } catch (e) { return null; } };

// the session's jobs, every job they were made from and every job made from them
function jgLineOf(g) {
  const seed = g.nodes.filter(n => n.session).map(n => n.id);
  if (!seed.length) return null;
  const up = {}, down = {};
  g.edges.forEach(e => { (up[e.target] = up[e.target] || []).push(e.source); (down[e.source] = down[e.source] || []).push(e.target); });
  const keep = new Set();
  const walk = (start, next) => { const st = [...start]; while (st.length) { const x = st.pop(); for (const y of next[x] || []) if (!keep.has(y)) { keep.add(y); st.push(y); } } };
  seed.forEach(s => keep.add(s)); walk(seed, up); walk(seed, down);
  return keep;
}

const jgSrc = n => n.branch ? n.newest : n.id;            // what a wire from the node carries: a Live node's newest round
const JG_TRIG = 16, JG_WHY = 14;
// the settings a node shows (the panel has them all): the first few that are set
const jgShownSets = n => n.settings.filter(x => x.value !== 0 && x.value !== '' && x.value !== false && x.value != null).slice(0, JG_NSET);
// wired: {ins: Set of input names with a wire, outs: Set of kinds a wire leaves by} - the others are dots (not Details)
const JG_DOTS = 14, JG_MORE = 16;
function jgSize(n, wired) {
  const all = jgDetails() || !wired;
  if (jgTB()) {                                           // top to bottom: inputs on the top edge, outputs on the bottom
    n.tb = true; n.rowIns = []; n.rowOuts = []; n.dotIns = []; n.dotOuts = []; n.rowsH = 0;
    n.wIns = wired ? wired.ins : new Set(n.inputs.map(x => x.name)); n.wOuts = wired ? wired.outs : new Set(n.outputs);
    n.sets = all ? jgShownSets(n) : [];
    n.w = JG_W; n.h = JG_HEAD + JG_INFO + 16 + n.sets.length * JG_SET + (n.trigger ? JG_TRIG : 0) + (n.trigger && n.why ? JG_WHY : 0)
      + (n.more || n.moreOpen ? JG_MORE : 0);
    const along = (i, m) => { const g = m > 1 ? Math.min(34, (n.w - 56) / (m - 1)) : 0; return n.w / 2 - g * (m - 1) / 2 + g * i; };
    n.inX = name => { const i = n.inputs.findIndex(x => x.name === name); return along(Math.max(0, i), n.inputs.length); };
    n.inY = () => 0;
    n.outX = k => along(Math.max(0, n.outputs.indexOf(k)), n.outputs.length);
    n.outY = () => n.h;
    return;
  }
  n.tb = false;
  n.rowIns = all ? n.inputs : n.inputs.filter(x => wired.ins.has(x.name));
  n.rowOuts = all ? n.outputs : n.outputs.filter(k => wired.outs.has(k));
  n.dotIns = all ? [] : n.inputs.filter(x => !wired.ins.has(x.name));
  n.dotOuts = all ? [] : n.outputs.filter(k => !wired.outs.has(k));
  const dots = n.dotIns.length || n.dotOuts.length ? JG_DOTS : 0;
  const rows = Math.max(n.rowIns.length, n.rowOuts.length, dots ? 0 : 1);
  n.sets = all ? jgShownSets(n) : [];
  n.w = JG_W; n.h = JG_HEAD + JG_INFO + rows * JG_ROW + dots + n.sets.length * JG_SET + 12
    + (n.trigger ? JG_TRIG : 0) + (n.trigger && n.why ? JG_WHY : 0) + (n.more || n.moreOpen ? JG_MORE : 0);
  const top = JG_HEAD + JG_INFO + 4, dotY = top + rows * JG_ROW + JG_DOTS / 2;
  n.rowsH = rows * JG_ROW + dots;
  const step = m => Math.min(13, (n.w / 2 - 14) / Math.max(1, m));
  n.inY = name => { const i = n.rowIns.findIndex(x => x.name === name); return i >= 0 ? top + i * JG_ROW + JG_ROW / 2 : n.dotIns.some(x => x.name === name) ? dotY : top + JG_ROW / 2; };
  n.inX = name => { const i = n.dotIns.findIndex(x => x.name === name); return i >= 0 ? 8 + i * step(n.dotIns.length) : 0; };
  n.outY = k => { const i = n.rowOuts.indexOf(k); return i >= 0 ? top + i * JG_ROW + JG_ROW / 2 : n.dotOuts.includes(k) ? dotY : top + JG_ROW / 2; };
  n.outX = k => { const i = n.dotOuts.indexOf(k); return i >= 0 ? n.w - 8 - i * step(n.dotOuts.length) : n.w; };
}

// a node's progress line: the job list's line for its job (dash.js keyText: "120 ptcls · 360 px", "running 3 min");
// a Live node's newest round's; a draft's what it waits for
let jgJobs = {};
function jgInfo(n) {
  if (n.draft) return 'a draft: not made yet';
  const name = n.branch ? (n.rounds && n.rounds[0] ? n.rounds[0].name : null) : n.name;
  const j = name && jgJobs[name];
  const line = !j ? (n.branch ? 'no round yet' : n.status || '')
    : j.status === 'finished' ? (j.key || 'finished') : typeof keyText === 'function' ? keyText(j) : j.status;
  return n.branch && n.n_rounds ? `${n.n_rounds} round${n.n_rounds > 1 ? 's' : ''} · ${line}` : line;
}

function jgWire(e, by) {
  const a = by[e.source], b = by[e.target];
  if (!a || !b) return '';
  const x1 = a.x + a.outX(e.kind), y1 = a.y + a.outY(e.kind), x2 = b.x + b.inX(e.socket), y2 = b.y + b.inY(e.socket);
  const dx = x2 < x1 ? Math.min(120, Math.max(40, (x1 - x2) / 2)) : Math.max(40, Math.abs(x2 - x1) / 2);   // (backwards: no loop out past the edges)
  let d = `M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}`;
  if (a.tb && b.tb) {                                      // top to bottom: out of the bottom, into the top; past a row:
    const dy = Math.max(24, Math.abs(y2 - y1) / 2);          // down the gap right of its column, along above the row
    d = `M${x1},${y1} C${x1},${y1 + dy} ${x2},${y2 - dy} ${x2},${y2}`;
    const rowOf = n => jgTops.filter(t => t <= n.y + 1).length;      // (from where the cards are: moved by hand too)
    if (rowOf(b) > rowOf(a) + 1) {
      const lane = (((a.col || 0) % 5) - 2) * 5, ya = y1 + 14 + lane / 2, gy = b.y - 18 + lane / 2, r = 6;
      let gx = a.x + a.w + 18 + lane;                        // (moved right past any card in the rows between: cards moved by hand)
      for (let k = 0, hit = true; hit && k < 50; k++) {
        hit = false;
        for (const m of (jgData && jgData.nodes) || []) if (m !== a && m !== b && m.y < gy && m.y + m.h > ya && gx > m.x - 6 && gx < m.x + m.w + 6) { gx = m.x + m.w + 18 + lane; hit = true; }
      }
      const sx = gx > x1 ? 1 : -1, tx = x2 > gx ? 1 : -1;
      d = `M${x1},${y1} V${ya - r} Q${x1},${ya} ${x1 + sx * r},${ya} H${gx - sx * r} Q${gx},${ya} ${gx},${ya + r} V${gy - r} Q${gx},${gy} ${gx + tx * r},${gy} H${x2 - tx * r} Q${x2},${gy} ${x2},${gy + r} V${y2}`;
    }
    return jgWirePath(e, d);
  }
  // into a later row (either side): down the gap between the rows, each source column on its own lane there
  if (a.bandTop !== undefined && b.bandTop !== undefined && b.bandTop > a.bandTop && Math.abs(x2 - x1 - 36) > 24) {
    const gx = x1 + 18, gy = b.bandTop - JG_BAND / 2 + (((a.col || 0) % 5) - 2) * 5, lx = x2 - 18, r = 8, dir = lx < gx ? -1 : 1;
    d = `M${x1},${y1} H${gx - r} Q${gx},${y1} ${gx},${y1 + r} V${gy - r} Q${gx},${gy} ${gx + dir * r},${gy} H${lx - dir * r} Q${lx},${gy} ${lx},${gy + r} V${y2 - r} Q${lx},${y2} ${lx + r},${y2} H${x2}`;
  }
  return jgWirePath(e, d);
}
function jgWirePath(e, d) {
  return `<g class="jg-w${jgSel === e.id ? ' sel' : ''}" data-e="${esc(e.id)}"><path class="jg-hit" d="${d}"/><path class="jg-wire${e.plan ? ' plan' : ''}${e.stale ? ' stale' : ''}" d="${d}" style="stroke:${e.stale ? 'var(--serious)' : jgSocket(e.kind)}"/><title>${e.stale ? 'made again since the job after it ran: Run to here makes the jobs after it again · ' : ''}${esc(e.kind || '')} → ${esc(e.socket === '_other' ? 'other' : e.socket.replace(/_/g, ' '))}${e.folded ? ' · of a folded card: ×N opens it' : e.socket === '_other' ? '' : ' · click to select, then Disconnect'}</title></g>`;
}

const jgShort = (s, k) => s.length > k ? s.slice(0, k - 1).trimEnd() + '…' : s;

function jgNode(n) {
  const name = s => s === '_other' ? 'other' : s.replace(/_/g, ' ');
  const inTip = x => `${esc(name(x.name))}${x.kinds.length ? ': ' + esc(x.kinds.join(' or ')) : ''}${x.optional ? ' (optional)' : ''}${x.many ? ' (several)' : ''}`;
  const ins = n.rowIns.map(x => `<circle class="jg-sock jg-in${x.many ? ' many' : ''}" data-node="${n.id}" data-input="${esc(x.name)}" cx="0" cy="${n.inY(x.name)}" r="5" style="fill:${jgSocket(x.kinds[0])}"><title>${inTip(x)}</title></circle>
    <text class="jg-port" x="10" y="${n.inY(x.name) + 4}">${esc(name(x.name))}</text>`).join('')
    + n.dotIns.map(x => `<circle class="jg-sock jg-in dot${x.many ? ' many' : ''}" data-node="${n.id}" data-input="${esc(x.name)}" cx="${n.inX(x.name)}" cy="${n.inY(x.name)}" r="3.5" style="fill:${jgSocket(x.kinds[0])}"><title>${inTip(x)} · not connected</title></circle>`).join('');
  const hollow = n.draft || (n.branch && !n.newest);
  if (n.tb) return jgNodeTB(n, inTip, hollow);
  const outTip = k => `${esc(k)}${hollow ? (n.branch ? ' (once a round has finished)' : ' (once it runs)') : n.branch ? ` of its newest finished round ${jgPad(n.newest)} · drag to an input to connect` : ' · drag to an input to connect'}`;
  const outs = n.rowOuts.map(k => `<text class="jg-port" x="${n.w - 10}" y="${n.outY(k) + 4}" text-anchor="end">${esc(k)}</text>
    <circle class="jg-sock jg-out${hollow ? ' hollow' : ''}" data-node="${n.id}" data-kind="${esc(k)}" cx="${n.w}" cy="${n.outY(k)}" r="5" style="${hollow ? 'stroke' : 'fill'}:${jgSocket(k)}"><title>${outTip(k)}</title></circle>`).join('')
    + n.dotOuts.map(k => `<circle class="jg-sock jg-out dot${hollow ? ' hollow' : ''}" data-node="${n.id}" data-kind="${esc(k)}" cx="${n.outX(k)}" cy="${n.outY(k)}" r="3.5" style="${hollow ? 'stroke' : 'fill'}:${jgSocket(k)}"><title>${outTip(k)}</title></circle>`).join('');
  return jgNodeBody(n, ins, outs);
}
function jgNodeTB(n, inTip, hollow) {
  const outTip = k => `${esc(k)}${hollow ? (n.branch ? ' (once a round has finished)' : ' (once it runs)') : ' · drag to an input to connect'}`;
  const ins = n.inputs.map(x => { const on = n.wIns.has(x.name);
    return `<circle class="jg-sock jg-in${on ? '' : ' dot'}${x.many ? ' many' : ''}" data-node="${n.id}" data-input="${esc(x.name)}" cx="${n.inX(x.name)}" cy="0" r="${on ? 5 : 3.5}" style="fill:${jgSocket(x.kinds[0])}"><title>${inTip(x)}${on ? '' : ' · not connected'}</title></circle>`; }).join('');
  const outs = n.outputs.map(k => { const on = n.wOuts.has(k);
    return `<circle class="jg-sock jg-out${on ? '' : ' dot'}${hollow ? ' hollow' : ''}" data-node="${n.id}" data-kind="${esc(k)}" cx="${n.outX(k)}" cy="${n.h}" r="${on ? 5 : 3.5}" style="${hollow ? 'stroke' : 'fill'}:${jgSocket(k)}"><title>${outTip(k)}</title></circle>`; }).join('');
  return jgNodeBody(n, ins, outs);
}
function jgNodeBody(n, ins, outs) {
  const y0 = JG_HEAD + JG_INFO + 4 + n.rowsH + 2;
  const sets = n.sets.map((s, i) => { const t = `${s.label}: ${s.value}`;
    return `<text class="jg-set" x="10" y="${y0 + i * JG_SET + 10}">${esc(jgShort(t, 38))}<title>${esc(t)} · ⚙: every setting</title></text>`; }).join('');
  const badge = n.draft ? 'draft' : n.branch ? 'Live node' : '';           // (a session job: its border and ⏱ line say it)
  const ty = y0 + n.sets.length * JG_SET + (n.sets.length ? 12 : 10);
  const state = {running: '●', paused: '❚❚', stopped: '■'}[n.state] || '';
  const trig = n.trigger ? `<text class="jg-trig" data-act="panel" x="10" y="${ty}">⏱ ${esc(jgShort(n.trigger_text || '', 34))} ${state}<title>${esc(n.stage_name ? n.stage_name + ' · ' : '')}runs ${esc(n.trigger_text || '')} · ${esc(n.state || '')} · click: when it runs, ▶ ❚❚ ■</title></text>`
    + (n.why ? `<text class="jg-why${n.stall ? ' stall' : ''}" x="10" y="${ty + JG_WHY}">${esc(jgShort(n.why, 40))}<title>${esc(n.why)}</title></text>` : '') : '';
  const info = (n.groupStale || (n.group && n.stale) ? '↻ ' : '') + (n.stack && n.group.chain ? `chain of ${n.group.n} · ` : '') + (n.best ? n.best + ' · ' : '') + jgInfo(n), run = n.status === 'running' || (n.branch && n.round_status === 'running');
  const tip = `${n.title} · ${n.draft ? 'a draft: not made yet' + (n.copy_of ? `, a copy of ${String(n.copy_of).padStart(3, '0')}` : '') : n.branch ? `a Live node: ${n.n_rounds || 'no'} round${n.n_rounds === 1 ? '' : 's'}${n.rounds && n.rounds.length ? ', newest ' + n.rounds[0].name : ''}` : n.name}${n.label ? ' · ' + n.label : ''}`;
  return `<g class="jg-node st-${esc(n.status || '')}${n.stack ? ' stacked' : ''}${n.session ? ' session' : ''}${n.draft ? ' draft' : ''}${n.branch ? ' branch' : ''}${String(jgFocus) === String(n.id) ? ' on' : ''}" data-id="${n.id}" transform="translate(${n.x},${n.y})">
    ${n.stack ? `<rect class="jg-deck" x="6" y="6" width="${n.w}" height="${n.h}" rx="8"/><rect class="jg-deck" x="3" y="3" width="${n.w}" height="${n.h}" rx="8"/>` : ''}<rect class="jg-box" width="${n.w}" height="${n.h}" rx="8"/><path class="jg-head" d="M0,8 a8,8 0 0 1 8,-8 H${n.w - 8} a8,8 0 0 1 8,8 V${JG_HEAD} H0 Z"/>
    <circle class="jg-dot${run ? ' jg-pulse' : ''}" cx="13" cy="${JG_HEAD / 2}" r="4.5"><title>${esc(n.status || '')}</title></circle>
    <text class="jg-title" x="24" y="${JG_HEAD / 2 + 4}"><tspan class="jg-num">${esc(jgPad(n.id))}</tspan> <tspan class="jg-tn" data-max="${n.w - 24 - (badge || n.group || (n.stale && !badge) ? 76 : 32)}">${esc(n.title)}</tspan><title>${esc(tip)}</title></text>
    ${badge ? `<text class="jg-badge ${n.draft ? 'draft' : 'live'}" x="${n.w - 30}" y="${JG_HEAD / 2 + 4}" text-anchor="end">${badge}</text>` : ''}
    ${n.group ? `<g class="jg-act jg-stack" data-act="stack"><rect x="${n.w - 68}" y="5" width="38" height="18" rx="9"/><text x="${n.w - 49}" y="${JG_HEAD / 2 + 4}" text-anchor="middle">×${n.group.n} ${n.stack ? '▾' : '▴'}</text><title>${n.group.chain ? (n.stack ? `${n.group.n} jobs in a chain, each made from the one before: this card shows ${jgPad(n.id)} - click: show them all` : `one of ${n.group.n} jobs in a chain, each made from the one before - click: fold them into one card`) : n.stack ? `${n.group.n} jobs of this type on the same input: this card shows ${jgPad(n.id)}, the one the work went on from - click: show them all` : `one of ${n.group.n} jobs of this type on the same input - click: fold them into one card`}</title></g>` : ''}
    ${n.stale && !badge && !n.group ? `<text class="jg-stale" x="${n.w - 30}" y="${JG_HEAD / 2 + 4}" text-anchor="end">↻ out of date<title>${esc(n.stale)} · ⚙: Run to here</title></text>` : ''}
    <g class="jg-act jg-gear" data-act="panel" transform="translate(${n.w - 16},${JG_HEAD / 2})"><circle r="10"/><text y="4.5" text-anchor="middle">⚙</text><title>${n.draft ? 'its settings, run it once or with the Live session' : n.branch ? 'when it runs, ▶ ❚❚ ■, its settings, its rounds' : n.stage ? 'when it runs, ▶ ❚❚ ■, its settings' : 'its settings, change them and run it'}</title></g>
    <text class="jg-info${n.status === 'failed' ? ' bad' : ''}" x="10" y="${JG_HEAD + 13}">${esc(jgShort(info, 40))}<title>${esc(info)}</title></text>
    ${ins}${outs}${sets}${trig}${n.more || n.moreOpen ? `<g class="jg-act jg-more" data-act="more"><text x="10" y="${n.h - 7}">${n.more ? `+${n.more} not continued` : `− fold the ${n.moreOpen} not continued`}</text><title>${n.more ? `${n.more} job${n.more === 1 ? '' : 's'} made from here that the final job${jgData && jgData.finals > 1 ? 's were' : ' was'} not made from - click: show them here` : 'click: fold them again'}</title></g>` : ''}</g>`;
}

// attempts folded: plain jobs (not a stage's, a draft or a Live node) that ended, of one type, whose first wired input
// is the same job's same output - one card per group (the member most wires leave, then a finished one, then the
// newest), its members' wires leaving / entering it (folded: Disconnect refused there). A group opened (×N, kept per
// browser and project by its oldest member) or holding the job shown below stays open; each member then says ×N.
const JG_ENDED = ['finished', 'failed', 'cancelled', 'stopped'];
function jgStack(nodes, edges) {
  const main = {}, fan = {};
  edges.forEach(e => { fan[e.source] = (fan[e.source] || 0) + 1; });
  const by = Object.fromEntries(nodes.map(n => [n.id, n]));
  edges.forEach(e => {
    const n = by[e.target];
    if (!n || typeof n.id !== 'number') return;
    const at = n.inputs.findIndex(x => x.name === e.socket), cur = main[n.id];
    const key = [at < 0 ? 99 : at, typeof e.source === 'number' ? e.source : 1e9];
    if (!cur || key[0] < cur.key[0] || (key[0] === cur.key[0] && key[1] < cur.key[1])) main[n.id] = {key, src: `${e.source}|${e.socket}|${e.kind}`};
  });
  const groups = {}, chains = [];
  nodes.forEach(n => { delete n.stack; delete n.group; delete n.groupStale; delete n.best; });
  // chains first: jobs of one type, each made from the one before (a wire from it, the only job of its type that feeds
  // it), the only one of its type made from it - 3 or more one card; the jobs left are grouped as attempts below
  // (degrees from every job of the type - a running one made from a link is a branch too; members only plain ones, and
  // never a job the result view shows on request: it stays a card of its own)
  const plain = n => n && typeof n.id === 'number' && !n.draft && !n.branch && !n.stage && !n.session && !n.revealed && JG_ENDED.includes(n.status);
  const ups = {}, kids = {};
  edges.forEach(e => {
    const a = by[e.source], b = by[e.target];
    if (!a || !b || a === b || a.type !== b.type) return;
    (ups[b.id] = ups[b.id] || new Set()).add(a.id); (kids[a.id] = kids[a.id] || new Set()).add(b.id);
  });
  const nextOf = x => kids[x] && kids[x].size === 1 && ups[[...kids[x]][0]].size === 1 ? [...kids[x]][0] : null;
  const prevOf = x => ups[x] && ups[x].size === 1 && nextOf([...ups[x]][0]) === x ? [...ups[x]][0] : null;
  nodes.forEach(n => {
    const pv = prevOf(n.id);
    if (!plain(n) || (pv !== null && plain(by[pv])) || nextOf(n.id) === null) return;   // (from a chain's first link only)
    const ms = [n];
    for (let x = nextOf(n.id); x !== null && plain(by[x]) && ms.length <= nodes.length; x = nextOf(x)) ms.push(by[x]);
    if (ms.length >= 3) { const key = String(Math.min(...ms.map(m => m.id))); ms.forEach(m => { m.group = {key, n: ms.length, chain: true}; }); chains.push(ms); }
  });
  nodes.forEach(n => {
    if (n.group || n.revealed || typeof n.id !== 'number' || n.draft || n.branch || n.stage || n.session || !JG_ENDED.includes(n.status) || !main[n.id]) return;
    (groups[`${n.type}|${main[n.id].src}`] = groups[`${n.type}|${main[n.id].src}`] || []).push(n);
  });
  const open = jgOpen(), down = {};
  edges.forEach(e => { (down[e.source] = down[e.source] || []).push(e.target); });
  // a member below another through a job outside the group: folded, the card would feed a job that feeds it (a
  // loop the graph cannot draw). A member made directly on another (attempts one after the other) folds.
  const reaches = (from, ids) => {
    const seen = new Set(), st = from.flatMap(x => (down[x] || []).filter(y => !ids.has(y)));
    while (st.length) { const x = st.pop(); if (seen.has(x)) continue; seen.add(x); for (const y of down[x] || []) { if (ids.has(y)) return true; st.push(y); } }
    return false;
  };
  // the card shows: a final / starred job, then the one most wires leave, a finished one, the best map, the newest
  const rank = m => { const j = jgJobs[m.name] || {}, r = jgRes(m.name);
    return [j.final ? 1 : 0, fan[m.id] || 0, m.status === 'finished' ? 1 : 0, r === null ? -1e9 : -r, m.id]; };
  const cmp = (a, b) => { const p = rank(a), q = rank(b); for (let i = 0; i < p.length; i++) if (q[i] !== p[i]) return q[i] - p[i]; return 0; };
  const fold = [];
  for (const ms of Object.values(groups)) {
    if (ms.length < 2 || reaches(ms.map(m => m.id), new Set(ms.map(m => m.id)))) continue;
    const key = String(Math.min(...ms.map(m => m.id)));
    ms.forEach(m => { m.group = {key, n: ms.length}; });
    if (!jgFold() || open.has(key) || ms.some(m => String(m.id) === String(jgFocus) && m !== ms.slice().sort(cmp)[0])) continue;
    fold.push({key, ms, top: ms.slice().sort(cmp)[0]});
  }
  for (const ms of chains) {                                // (the last link shown, or a final one)
    const key = ms[0].group.key, top = ms.find(m => (jgJobs[m.name] || {}).final) || ms[ms.length - 1];
    if (reaches(ms.map(m => m.id), new Set(ms.map(m => m.id)))) { ms.forEach(m => { delete m.group; }); continue; }
    if (!jgFold() || open.has(key) || ms.some(m => String(m.id) === String(jgFocus) && m !== top)) continue;
    fold.push({key, ms, top});
  }
  // two cards each feeding the other (A1 -> B1, B2 -> A2): the later group stays open, until no loop is left
  let into = {};
  for (let tries = 0; tries <= fold.length; tries++) {
    into = {};
    fold.forEach(g => g.ms.forEach(m => { if (m !== g.top) into[m.id] = g.top.id; }));
    const map = x => into[x] !== undefined ? into[x] : x, nx = {};
    edges.forEach(e => { const s = map(e.source), t = map(e.target); if (s !== t) (nx[s] = nx[s] || []).push(t); });
    const state = {}, loop = new Set(), path = [];       // (every job on a loop found, not only the wire that closes it)
    const visit = x => { state[x] = 1; path.push(x);
      for (const y of nx[x] || []) { if (state[y] === 1) { for (let i = path.length - 1; i >= 0; i--) { loop.add(String(path[i])); if (String(path[i]) === String(y)) break; } } else if (!state[y]) visit(y); }
      path.pop(); state[x] = 2; };
    Object.keys(nx).forEach(x => { if (!state[x]) visit(isNaN(+x) ? x : +x); });
    const bad = fold.filter(g => loop.has(String(g.top.id)));
    if (!bad.length) break;
    fold.splice(fold.indexOf(bad[bad.length - 1]), 1);
  }
  fold.forEach(({ms, top}) => {
    top.stack = ms.map(m => ({id: m.id, name: m.name, status: m.status, key: (jgJobs[m.name] || {}).key || ''})).sort((a, b) => b.id - a.id);
    const old = ms.filter(m => m.stale && m !== top);      // (an attempt out of date: the card says so; Run to here
    if (old.length) top.groupStale = `${old.map(m => jgPad(m.id)).join(', ')} out of date`;   // stays its own job's)
    const rs = ms.map(m => jgRes(m.name)).filter(r => r !== null);
    if (rs.length > 1) top.best = `best ${Math.min(...rs).toFixed(2)} Å of ${ms.length}`;
  });
  if (!Object.keys(into).length) return {nodes, edges, into};
  const own = new Set(), seen = {}, out = [];               // (a job's own wires all kept; a folded card's wires one
  const map = x => into[x] !== undefined ? into[x] : x;     // per source / target / input / kind, stale first, none
  const keyOf = (s, t, e) => `${s}>${t}:${e.socket}:${e.kind}`;   // where the card's own job has that wire, no loop)
  edges.forEach(e => { if (map(e.source) === e.source && map(e.target) === e.target) own.add(keyOf(e.source, e.target, e)); });
  edges.forEach(e => {
    const s = map(e.source), t = map(e.target);
    if (s === e.source && t === e.target) { out.push(e); return; }
    const k = keyOf(s, t, e);
    if (s === t || own.has(k)) return;
    const w = {...e, source: s, target: t, folded: true, id: e.id + '~'};
    const tn = by[t], sn = by[s];                           // (the card shown may not have the hidden job's socket)
    if (tn && !tn.inputs.some(x => x.name === e.socket)) tn.inputs = [...tn.inputs, {name: e.socket, kinds: [e.kind], optional: true}];
    if (sn && !sn.outputs.includes(e.kind)) sn.outputs = [...sn.outputs, e.kind];
    if (seen[k] === undefined) { seen[k] = out.length; out.push(w); }
    else if (e.stale && !out[seen[k]].stale) out[seen[k]] = w;
  });
  return {nodes: nodes.filter(n => into[n.id] === undefined), edges: out, into};
}

// "Used for the result": the final jobs (a Live node: when one of its rounds is) and every job they were made from;
// each other job counted on the newest such job it was made from, shown there when that job's count is open
// (jgMoreOpen: kept ids, "*" for the jobs made from none of them; cleared with the view or another project), with
// the jobs it was made from (a Live node's path: its inputs as drawn now, not those of the round that was marked final).
// null: no final job among the shown ones. {keep / revealed: Sets of ids (strings),
// more: {id: hidden count}, moreOpen: {id: count shown by its click}, finals}
let jgMoreOpen = new Set(), jgTops = [];
let jgFinalIds = new Set();                               // (the final jobs' numbers: jobGraphDraw, from the job list)
const jgIsFinal = n => typeof n.id === 'number' ? !!(jgJobs[n.name] || {}).final
  : !!(n.branch && (n.round_ids || []).some(i => jgFinalIds.has(i)));        // (a Live node: any of its rounds final)
function jgResultCut(shown, raw) {
  const finals = shown.filter(jgIsFinal);
  if (!finals.length) return null;
  const up = {}, down = {};
  raw.forEach(e => { (up[e.target] = up[e.target] || []).push(e.source); (down[e.source] = down[e.source] || []).push(e.target); });
  const walkUp = (from, into) => { const st = [...from]; while (st.length) { const x = st.pop(); for (const y of up[x] || []) if (!into.has(String(y))) { into.add(String(y)); st.push(y); } } };
  const path = new Set(finals.map(n => String(n.id)));
  walkUp(finals.map(n => n.id), path);
  // each job left out: on the newest kept job it was made from through jobs left out (a whole walk from each kept job,
  // newest first); a job made from no kept job: on "*" (the toolbar's count)
  const num = n => typeof n.id === 'number' ? n.id : Math.max(-1, ...(n.round_ids || []));   // (a Live node: its newest round)
  const owner = {};
  for (const k of shown.filter(n => path.has(String(n.id))).sort((a, b) => num(b) - num(a))) {
    const st = [k.id];
    while (st.length) { const x = st.pop(); for (const y of down[x] || []) if (!path.has(String(y)) && owner[y] === undefined) { owner[y] = k.id; st.push(y); } }
  }
  shown.forEach(n => { if (!path.has(String(n.id)) && owner[n.id] === undefined) owner[n.id] = '*'; });
  const keep = new Set(path), more = {}, moreOpen = {}, revealed = new Set();
  for (const [y, o] of Object.entries(owner)) if (jgMoreOpen.has(String(o))) { keep.add(String(y)); revealed.add(String(y)); }
  const need = new Set(keep); walkUp([...revealed].map(x => isNaN(+x) ? x : +x), need);    // (a job shown: what it was made from too)
  need.forEach(x => { if (!keep.has(x)) { keep.add(x); revealed.add(x); } });
  for (const [y, o] of Object.entries(owner)) {             // (counted once shown, whichever count showed it)
    if (keep.has(String(y))) moreOpen[o] = (moreOpen[o] || 0) + (jgMoreOpen.has(String(o)) ? 1 : 0); else more[o] = (more[o] || 0) + 1;
  }
  for (const o of Object.keys(moreOpen)) if (!moreOpen[o]) delete moreOpen[o];
  return {keep, more, moreOpen, revealed, finals: finals.length};
}

// a job's map resolution from its list line (keyText / key: "2.94 Å C3", "3.12 → 2.92 Å"): the last "<n> Å", or null
function jgRes(name) {
  const k = (jgJobs[name] || {}).key || '', m = [...String(k).matchAll(/(\d+(?:\.\d+)?)\s*Å/g)];
  return m.length ? +m[m.length - 1][1] : null;
}

// the flow of node id on the drawn wires: {all: Set of ids (strings) lit, up, down counts}
function jgFamily(id, edges, after) {
  const up = {}, down = {};
  edges.forEach(e => { (up[e.target] = up[e.target] || []).push(e.source); (down[e.source] = down[e.source] || []).push(e.target); });
  const walk = (next) => { const seen = new Set(), st = [id]; while (st.length) { const x = st.pop(); for (const y of next[x] || []) if (!seen.has(String(y)) && String(y) !== String(id)) { seen.add(String(y)); st.push(y); } } return seen; };
  const d = walk(down), u = after ? new Set() : walk(up);
  return {all: new Set([String(id), ...d, ...u]), up: u.size, down: d.size};
}
// the focused job's flow, worked out on the jobs' own wires (jgData.raw: before folding - a folded card is lit when
// one of its jobs is in the flow, a wire when one of the wires it stands for is)
function jgApplyFam() {
  const svg = $('#jg-svg');
  if (!svg || !jgData) return;
  const raw = jgData.raw || jgData.edges, into = jgData.into || {};
  const known = jgFam !== null && (jgData.by[jgFam] || raw.some(e => String(e.source) === String(jgFam) || String(e.target) === String(jgFam)));
  const fam = known ? jgFamily(jgFam, raw, jgAfter) : null;
  const map = x => String(into[x] !== undefined ? into[x] : x);
  const litNodes = fam ? new Set([...fam.all].map(x => map(isNaN(+x) ? x : +x))) : null;
  const litKeys = new Set();
  if (fam) raw.forEach(e => { if (fam.all.has(String(e.source)) && fam.all.has(String(e.target))) litKeys.add(`${map(e.source)}>${map(e.target)}:${e.socket}:${e.kind}`); });
  svg.classList.toggle('focusing', !!fam);
  svg.querySelectorAll('.jg-node').forEach(g => g.classList.toggle('dim', !!fam && !litNodes.has(g.dataset.id)));
  const lit = {}; jgData.edges.forEach(e => { lit[e.id] = !fam || litKeys.has(`${e.source}>${e.target}:${e.socket}:${e.kind}`); });
  svg.querySelectorAll('.jg-w').forEach(w => w.classList.toggle('dim', !lit[w.dataset.e]));
  const bar = $('#jg-fam'), n = fam && (jgData.by[jgFam] || jgData.by[map(jgFam)]);
  if (!bar) return;
  bar.hidden = !fam;
  if (!fam || !n) { bar.innerHTML = ''; return; }
  bar.innerHTML = `${jgAfter ? 'After' : 'Flow of'} <b>${esc(jgPad(jgFam))} ${esc(n.title)}</b> · ${fam.down} after${jgAfter ? '' : `, ${fam.up} before`}
    <span class="seg"><button class="lv-small${jgAfter ? '' : ' on'}" data-fa="0" title="what it was made from and every job made from it">Before and after</button><button class="lv-small${jgAfter ? ' on' : ''}" data-fa="1" title="only the jobs made from it, directly or further down">After it</button></span>
    <label class="muted" title="hide the other jobs instead of dimming them"><input type="checkbox" data-fo${jgOnly ? ' checked' : ''}> only this flow</label>
    <button class="lv-small" data-fx title="show every job again (Esc)">✕ All jobs</button>`;
  const host = svg.closest('.lg-host');
  bar.querySelectorAll('[data-fa]').forEach(b => b.onclick = () => { jgAfter = b.dataset.fa === '1'; jgOnly ? jobGraphDraw(host) : jgApplyFam(); });
  bar.querySelector('[data-fo]').onchange = e => { jgOnly = e.target.checked; jgView.fitted = false; jobGraphDraw(host); };
  bar.querySelector('[data-fx]').onclick = () => jgEndFocus(host);
}
function jgEndFocus(host) {
  const was = jgOnly; jgFam = null; jgOnly = false;
  if (was && host) { jgView.fitted = false; jobGraphDraw(host); } else jgApplyFam();
}

// the layout (positions moved by hand win): a column per longest path from a job without inputs (such a job sits one
// column before the first job it feeds), each column ordered by the mean place of its neighbours (sweeps both ways:
// fewer crossings), placed at the height of its inputs when there is room; columns past the width wrap into rows of
// columns, each cut where the fewest wires cross (n.bandTop: where the row starts, for wires into the next row)
const JG_COL = 268, JG_GAP = 18, JG_BAND = 44, JG_ROWGAP = 56;
function jgLayout(nodes, edges, width, prev) {
  if (!nodes.length) return;
  const by = Object.fromEntries(nodes.map(n => [n.id, n]));
  const es = edges.filter(e => by[e.source] && by[e.target] && e.source !== e.target);
  const ups = {}, downs = {};
  es.forEach(e => { (ups[e.target] = ups[e.target] || []).push(e.source); (downs[e.source] = downs[e.source] || []).push(e.target); });
  const ord = n => typeof n.id === 'number' ? [0, n.id] : [n.id[0] === 'b' ? 2 : 1, +n.id.slice(1) || 0];
  const byOrd = (a, b) => { const p = ord(a), q = ord(b); return p[0] - q[0] || p[1] - q[1]; };
  const d = Object.fromEntries(nodes.map(n => [n.id, 0]));
  for (let it = 0; it < nodes.length; it++) {               // (longest path; a cycle stops at the count of jobs)
    let moved = false;
    es.forEach(e => { if (d[e.source] + 1 > d[e.target]) { d[e.target] = d[e.source] + 1; moved = true; } });
    if (!moved) break;
  }
  nodes.forEach(n => { if (!ups[n.id] && downs[n.id]) d[n.id] = Math.max(0, Math.min(...downs[n.id].map(t => d[t])) - 1); });
  const used = [...new Set(Object.values(d))].sort((a, b) => a - b), at = Object.fromEntries(used.map((c, i) => [c, i]));
  nodes.forEach(n => { n.col = at[d[n.id]]; });
  // (drawn before: each column starts in the order it had, and is left so when most of its jobs were there - a job
  // finishing or added does not reshuffle the graph)
  const known = prev ? nodes.filter(n => prev[n.id] !== undefined).length / nodes.length : 0;
  const cols = used.map((_, c) => nodes.filter(n => n.col === c).sort((a, b) =>
    prev && prev[a.id] !== undefined && prev[b.id] !== undefined ? prev[a.id] - prev[b.id] : byOrd(a, b)));
  const place = () => cols.forEach(col => col.forEach((n, i) => { n._r = i / Math.max(1, col.length - 1 || 1); n._i = i; }));
  place();
  const mean = (ids, k) => { const v = (ids || []).map(x => by[x]).filter(x => x && x.col === k); return v.length ? v.reduce((a, x) => a + x._i, 0) / v.length : null; };
  for (let sweep = 0; sweep < (known > 0.8 ? 0 : 6); sweep++) {
    const down = sweep % 2 === 0;
    for (let c = down ? 1 : cols.length - 2; down ? c < cols.length : c >= 0; c += down ? 1 : -1) {
      const k = c + (down ? -1 : 1);
      const key = n => { const m = mean(down ? ups[n.id] : downs[n.id], k); return m === null ? n._i : m; };
      cols[c].forEach(n => { n._k = key(n); });
      cols[c].sort((a, b) => a._k - b._k || byOrd(a, b));
      cols[c].forEach((n, i) => { n._i = i; });
    }
  }
  if (jgTB()) {                                            // top to bottom: a row per column above, each job on the column
    let top = 0;                                          // grid under the leftmost job it was made from when free, else
    const slot = {};                                      // the next free place to the right (wires down the gaps)
    cols.forEach((row, r) => {
      const want = n => { const s = (ups[n.id] || []).map(x => slot[x]).filter(x => x !== undefined); return s.length ? Math.min(...s) : null; };
      const items = row.map((n, i) => ({n, w: want(n), i}));
      items.sort((a, b) => (a.w === null ? a.i : a.w) - (b.w === null ? b.i : b.w) || a.i - b.i);
      let next = 0, tall = 0;
      items.forEach(({n, w}) => {
        const sl = Math.max(next, w === null ? next : w);
        slot[n.id] = sl; n.col = sl; n.row = r; n.x = sl * JG_COL; n.y = top; n.bandTop = top; next = sl + 1; tall = Math.max(tall, n.h);
      });
      top += tall + JG_ROWGAP;
    });
    return;
  }
  const per = Math.max(3, Math.floor((width - 48) / (JG_COL * 0.9)));
  const cut = c => es.filter(e => by[e.source].col < c && by[e.target].col >= c).length;   // wires from before c into c and on
  const bands = [];
  for (let s = 0; s < cols.length;) {
    let e = cols.length;
    if (cols.length - s > per) {
      e = s + per;
      for (let c = s + per - 1, lo = s + Math.max(2, Math.ceil(per * 0.6)); c >= lo; c--) if (cut(c) < cut(e)) e = c;
    }
    bands.push([s, e]); s = e;
  }
  let top = 0;
  bands.forEach(([s, e]) => {
    let tall = 0;
    for (let c = s; c < e; c++) {
      let y = top;
      cols[c].forEach(n => {
        const ins = (ups[n.id] || []).map(x => by[x]).filter(x => x.col >= s && x.col < c);
        const want = ins.length ? ins.reduce((a, x) => a + x.y + x.h / 2, 0) / ins.length - n.h / 2 : top;
        n.y = Math.max(y, want); n.x = (c - s) * JG_COL; n.bandTop = top;
        y = n.y + n.h + JG_GAP;
      });
      tall = Math.max(tall, y - top);
    }
    top += tall + JG_BAND;
  });
}

const jgPad = id => typeof id === 'number' || /^\d+$/.test(id) ? String(id).padStart(3, '0') : String(id);
const jgIdOf = name => { const m = /^(\d+)_/.exec(name || ''); return m ? +m[1] : null; };
let jgMsg = null;                                        // the last message: {text, bad, t} (kept across redraws)
function jgSay(text, bad) {
  jgMsg = text ? {text, bad: !!bad, t: Date.now()} : null;
  const m = $('#jg-msg');
  if (m) { m.textContent = text || ''; m.className = bad ? 'err' : 'muted'; }
}
function jgSavePos(id, xy, key = jgPosKey()) {          // (key: the project and layout the action started in)
  try { const p = JSON.parse(localStorage.getItem(key) || '{}'); p[id] = [Math.round(xy[0]), Math.round(xy[1])]; localStorage.setItem(key, JSON.stringify(p)); } catch (e) {}
}
function jgMovePos(from, to, proj = jgProjNow()) {       // a job made again under a new number keeps its place (in both
  if (to == null || String(from) === String(to)) return;  // layouts of the project the action started in)
  for (const tb of [false, true]) {
    try {
      const k = jgPosKey(tb, proj), p = JSON.parse(localStorage.getItem(k) || '{}');
      if (!p[from]) continue;
      p[to] = p[from]; delete p[from]; localStorage.setItem(k, JSON.stringify(p));
    } catch (e) { /* no storage */ }
  }
}
function jgCloseMenu() { const m = $('#jg-menu'); if (m) m.remove(); jgMenu = null; }

// a dragged wire's socket kind against an input's: off only when the job has another output socket of a kind the input
// names (drag that one). What the input takes is the server's answer (jobgraph.targets: input_refusal, the forms'
// rule) - a job whose sockets name none of the input's kinds is still asked (a refinement as an extraction's picks)
const jgKindOff = (dr, inp) => !!inp.kinds.length && !inp.kinds.includes(dr.kind) && inp.kinds.some(k => ((dr.n || {}).outputs || []).includes(k));
// what a drop does / why it cannot, for an input socket under the pointer while a wire is dragged
function jgTargetOf(dr, nodeId, input) {
  const n = jgData.by[nodeId], inp = n && n.inputs.find(x => x.name === input);
  if (!inp) return null;
  if (n.branch) return {ok: false, why: `${n.id} is a Live node: its inputs change with Edit as draft (its panel)`};
  if (n.stack) return {ok: false, why: `${n.stack.length} jobs folded into one card: open it (×${n.stack.length}) and wire one of them`};
  if (jgKindOff(dr, inp)) return {ok: false, off: true, why: `${jgPad(n.id)}'s ${input.replace(/_/g, ' ')} takes ${inp.kinds.join(' or ')}, not ${dr.kind}`};
  if (!dr.targets) return {ok: false, why: 'checking where it can go…'};
  return dr.at[nodeId + '|' + input] || {ok: false, why: `${jgPad(n.id)}'s ${input.replace(/_/g, ' ')} cannot take ${jgPad(dr.n.id)}`};
}
function jgMark(svg, dr) {
  svg.querySelectorAll('.jg-in').forEach(c => {
    const t = jgTargetOf(dr, c.dataset.node, c.dataset.input);
    c.classList.remove('ok', 'no', 'off');
    c.classList.add(!t || t.off || !dr.at[c.dataset.node + '|' + c.dataset.input] ? 'off' : t.ok ? 'ok' : 'no');
  });
}
// the input a drop lands on: the socket under the pointer, or a node with one input that can take the wire
function jgDropAt(dr, ev) {
  const el = document.elementFromPoint(ev.clientX, ev.clientY);
  const sock = el && el.closest && el.closest('.jg-in');
  if (sock) return {node: sock.dataset.node, input: sock.dataset.input, t: jgTargetOf(dr, sock.dataset.node, sock.dataset.input)};
  const node = el && el.closest && el.closest('.jg-node');
  if (!node) return null;
  const n = jgData.by[node.dataset.id];
  if (!n || String(n.id) === String(dr.n.id)) return {node: node.dataset.id, t: {ok: false, why: 'a job cannot take its own output'}};
  const ts = n.inputs.map(x => [x.name, jgTargetOf(dr, node.dataset.id, x.name)]).filter(([, t]) => t);
  const ok = ts.filter(([, t]) => t.ok);
  if (ok.length === 1) return {node: node.dataset.id, input: ok[0][0], t: ok[0][1]};
  if (ok.length > 1) return {node: node.dataset.id, t: {ok: false, why: `drop on one of its inputs: ${ok.map(([x]) => x.replace(/_/g, ' ')).join(', ')}`}};
  const cand = ts.find(([x, t]) => !t.off && dr.at[node.dataset.id + '|' + x]);
  return {node: node.dataset.id, t: {ok: false, why: cand ? cand[1].why : `${jgPad(n.id)} has no input for ${dr.kind}`}};
}

async function jgWireTo(host, dr, target, input) {
  const pj = jgProjNow();
  try {
    const r = await api('/api/project/jobgraph/wire', {source: jgSrc(dr.n), target, input});
    if (r.action === 'copy') jgSay(r.note);                // (placed by the layout: in its job's column, below it)
    else if (r.action === 'remake' || r.action === 'rerun') {
      jgMovePos(target, jgIdOf(r.job), pj);
      jgSay(`${r.job} ${r.action === 'remake' ? 'is made again with it' : 'runs again with it'}${r.note ? ' · ' + r.note : ''}`);
    } else jgSay(r.action === 'none' ? 'nothing changed' : `${target} takes ${jgPad(jgSrc(dr.n))}'s ${dr.kind}${r.note ? ' · ' + r.note : ''}`);
    if (r.job && typeof load === 'function') load();
  } catch (e) { jgSay(e.message, true); }
  jobGraphDraw(host);
}

// a wire dropped on empty space: the jobs that can take it (the job page's Next first) - one makes a draft there
function jgOpenMenu(host, dr, ev, at) {
  const t = dr.targets;
  const fits = x => (x.inputs || []).find(i => !jgKindOff(dr, i));
  const types = t.types.filter(fits), next = (t.next || []).filter(x => x.type !== 'workflow');
  const tn = x => x.title || (typeof jobTypeName === 'function' ? jobTypeName(x.type) : x.type);
  const r = host.getBoundingClientRect();
  host.insertAdjacentHTML('beforeend', `<div class="jg-menu" id="jg-menu" style="left:${Math.min(ev.clientX - r.left, r.width - 280)}px;top:${ev.clientY - r.top}px">
      <div class="jg-mh">New job on ${esc(jgPad(jgSrc(dr.n)))}'s ${esc(dr.kind)} <span class="muted">(a draft: Run makes it)</span></div>
      ${next.map((x, i) => `<button data-next="${i}">${esc(tn(x))}<span class="why">${esc(x.why || '')}</span></button>`).join('')}
      ${types.length ? `<select id="jg-type"><option value="">${next.length ? 'Another job type…' : 'Job type…'}</option>${types.map((x, i) => `<option value="${i}">${esc(x.title)}</option>`).join('')}</select>` : '<p class="muted">No job type takes it.</p>'}
      <button data-x class="muted">Cancel</button></div>`);
  jgMenu = {at};
  const menu = $('#jg-menu');
  const make = async body => {
    const key = jgPosKey();
    try {
      const d = await api('/api/project/jobgraph/draft', body);
      jgSavePos(d.draft, at, key);
      jgSay(`draft ${d.draft}: ▶ Run makes it, Settings opens every setting${d.note ? ' · ' + d.note : ''}`);
    } catch (e) { jgSay(e.message, true); }
    jgCloseMenu(); jobGraphDraw(host);
  };
  menu.querySelectorAll('button[data-next]').forEach(b => b.onclick = () => {
    const x = next[+b.dataset.next];
    const st = {...(x.settings || {})};
    (x.auto_keys || []).forEach(k => { delete st[k]; });   // (filled from the inputs: the draft follows them, jobgraph._draft_sym)
    make({type: x.type, inputs: x.inputs || {}, settings: st, label: ''});
  });
  const sel = $('#jg-type');
  if (sel) sel.onchange = () => { if (sel.value === '') return; const x = types[+sel.value]; make({type: x.type, inputs: {[fits(x).name]: String(jgSrc(dr.n))}, settings: {}, label: ''}); };
  menu.querySelector('[data-x]').onclick = () => { jgCloseMenu(); jobGraphDraw(host); };
}

async function jgDraftAct(host, n, act) {
  const pj = jgProjNow();
  try {
    if (act === 'run') {
      const r = await api('/api/project/jobgraph/draft/run', {id: n.id});
      jgMovePos(n.id, jgIdOf(r.job), pj);
      jgSay(`${r.job} made (${r.status})`);
      if (typeof load === 'function') load();
    } else if (act === 'drop') {
      await api('/api/project/jobgraph/draft/delete', {id: n.id});
      jgSay(`draft ${n.id} removed`);
    } else if (typeof jobForm === 'function') {          // every setting: the New job form, the draft's values in it
      const ins = Object.fromEntries(Object.entries(n.given || {}).map(([k, v]) => [k, Array.isArray(v) ? v.join(', ') : String(v)]));
      const vals = {...(n.values || {})};
      if (n.sym_auto) delete vals.sym;                    // (read from its inputs: the form's context fills it again)
      return jobForm(n.type, {...vals, ...ins, __graph_draft: n.id, __label: n.label || '', ...(n.lane ? {lane: n.lane} : {})});
    }
  } catch (e) { jgSay(e.message, true); }
  jobGraphDraw(host);
}

// a Live node / stage / draft change (POST /api/project/session/branch); the graph drawn again
async function jgNodeAct(host, n, body, said) {
  const pj = jgProjNow();
  try {
    const r = await api('/api/project/session/branch', body);
    if (r.draft) jgMovePos(n.id, r.draft, pj);
    if (r.node && n.draft) jgMovePos(n.id, r.node, pj);
    jgSay(said || (r.draft ? `${n.id} is draft ${r.draft} again: wire it, then ⏱ Live` : r.node && n.draft ? `${r.node}: runs with the Live session` : 'done'));
    if (typeof load === 'function') load();
  } catch (e) { jgSay(e.message, true); }
  jgCloseMenu(); jobGraphDraw(host);
}

const JG_FIELD = {n: ['N particles', 'number', ['every_n', 'n_or_t', 'once_at']], t_min: ['T minutes', 'number', ['every_t', 'n_or_t']],
  x: ['grown × (more than 1)', 'number', ['grow']], start_after: ['first round at (particles)', 'number', ['every_n', 'every_t', 'n_or_t', 'grow']],
  min_final: ['at the end: at least (particles)', 'number', ['once_at']], last_at_end: ['last round at the end of the collection', 'checkbox', ['every_n', 'every_t', 'n_or_t', 'grow']],
  min_grow: ['only if grown ×', 'number', ['every_n', 'every_t', 'n_or_t', 'grow', 'once_at', 'at_end', 'after']],
  better_than_a: ['only if better than (Å)', 'number', ['every_n', 'every_t', 'n_or_t', 'grow', 'once_at', 'at_end', 'after']],
  min_gain_a: ['only if it gained (Å)', 'number', ['every_n', 'every_t', 'n_or_t', 'grow', 'once_at', 'at_end', 'after']],
  max_rounds: ['at most N rounds (0: no limit)', 'number', ['every_n', 'every_t', 'n_or_t', 'grow', 'after']],
  during_collection: ['Run during collection', 'checkbox', ['every_n', 'every_t', 'n_or_t', 'grow', 'once_at', 'after', 'by_hand']]};
// a switch that is off until set (the others: on), and the line under a field that says what it does
const JG_OFF = ['during_collection'];
const JG_NOTE = {during_collection: 'Runs on the best refinement round so far while movies come in, and again on the final refinement, unless the round it took ended as the best. Uses GPU time beside the streams.'};

const JG_HINT = {min_grow: "a due round runs only when its input's particles grew this many times since the last round (0: off)",
  better_than_a: "a due round runs only when its input's map is better than this resolution (0: off)",
  min_gain_a: "a due round runs only when its input's map is this many Å better than the one the last round took (0: off); a round that does not is skipped",
  max_rounds: "no round after this many (0: no limit; ▶ still runs one more)"};
// the node's panel (its ⚙): for every node its settings and a way to run it - a draft runs once or joins the Live
// session; a job is changed and run as a new job, or run again once it failed or was stopped; a stage and a Live node
// also: when they run (the trigger menu), ▶ ❚❚ ■, a Live node's rounds
function jgPanel(host, n) {
  jgCloseMenu();
  const names = (jgData && jgData.modes) || {};
  const tr = n.trigger || {};
  const plain = !n.draft && !n.branch && !n.stage;
  const modes = n.draft ? ['', 'after', 'every_n', 'every_t', 'n_or_t', 'grow', 'once_at', 'at_end', 'by_hand'] : (n.modes || []);
  const fields = n.draft ? Object.keys(JG_FIELD).filter(k => k !== 'during_collection' || n.during_ok) : (n.fields || []);
  const val = (k, v) => JG_FIELD[k][1] === 'checkbox' ? `<input type="checkbox" data-f="${k}"${v || (v == null && !JG_OFF.includes(k)) ? ' checked' : ''}>` : `<input type="number" data-f="${k}" step="any" value="${v == null ? '' : esc(String(v))}"${v == null ? ' placeholder="usual"' : ''}>`;
  const trigRows = fields.filter(k => JG_FIELD[k]).map(k => `<label data-for="${(n.stage ? n.modes : JG_FIELD[k][2]).join(' ')}"${JG_HINT[k] ? ` title="${esc(JG_HINT[k])}"` : ''}><span>${esc(JG_FIELD[k][0])}</span>${val(k, tr[k])}</label>${JG_NOTE[k] ? `<div class="muted jg-note" data-note="${k}" style="font-size:11.5px">${esc(JG_NOTE[k])}</div>` : ''}`).join('');
  const lock = k => (n.locked || []).includes(k) ? ` disabled title="locked by the template ${esc(n.template || '')}"` : '';
  const sets = (n.draft || n.branch) ? n.settings.map(x => `<label><span>${esc(x.label)}${lock(x.key) ? ' 🔒' : ''}</span>${typeof x.value === 'boolean' ? `<input type="checkbox" data-s="${esc(x.key)}"${x.value ? ' checked' : ''}${lock(x.key)}>` : `<input type="${typeof x.value === 'number' ? 'number' : 'text'}" step="any" data-s="${esc(x.key)}" value="${esc(String(x.value))}"${lock(x.key)}>`}</label>`).join('')
    : n.settings.map(x => `<div class="jg-kv"><span>${esc(x.label)}</span><b>${esc(String(x.value))}</b></div>`).join('');
  const again = plain && ['failed', 'cancelled', 'stopped'].includes(n.status);
  const run = n.draft ? `<button data-run class="go" title="make this job now (queued); it runs once">▶ Run once</button><button data-form title="every setting, in the New job form">All settings…</button><button data-drop class="muted" title="remove the draft">✕ Remove</button>`
    : plain ? `${n.stale ? '<button data-tohere class="go" title="make again each job between this one and the input made again since it ran, then this one, as new jobs on the new ones">↻ Run to here</button>' : ''}<button data-change title="a new job with these inputs: every setting in the New job form, then Run">Change and run…</button>${again ? '<button data-again class="go" title="this job again, through the queue">▶ Run again</button>' : ''}<button data-open>Open its page</button>`
    : n.stage ? `<button data-stset title="the stage's settings: a new job with them, used from now on">All settings…</button><button data-open>Open its page</button>${n.stage === 'abinitio' && n.status === 'finished' ? '<button data-abagain title="a new ab initio map on the newest selection; the refinement then starts again from it">▶ Ab initio again</button>' : ''}`
    : (n.rounds || []).length ? '<button data-open>Open the newest round</button>' : '';
  const states = n.branch || n.stage ? `<div class="jg-row"><button data-jst="running"${n.state === 'running' ? ' class="on"' : ''}>▶ Start</button><button data-jst="paused"${n.state === 'paused' ? ' class="on"' : ''}>❚❚ Pause</button><button data-jst="stopped"${n.state === 'stopped' ? ' class="on"' : ''}>■ Stop</button>${n.branch ? '<button data-now title="a round at the next tick, whatever its trigger">Run a round now</button>' : ''}</div>` : '';
  const rounds = n.branch && n.rounds && n.rounds.length ? `<div class="jg-ps">Rounds (newest first)</div><div class="jg-rounds">${n.rounds.map(r => `<a data-job="${esc(r.name)}" class="st-${esc(r.status || '')}" title="${esc(r.status || '')}: show its progress below">${esc(jgPad(r.id))} ${esc(r.status || '')}</a>`).join('')}${n.n_rounds > n.rounds.length ? '…' : ''}</div>` : '';
  const attempts = n.stack ? `<div class="jg-ps">${n.group.chain ? `${n.stack.length} in a chain, each made from the one before` : `${n.stack.length} on the same input`} (newest first)</div><div class="jg-rounds">${n.stack.map(m => `<a data-job="${esc(m.name)}" class="st-${esc(m.status || '')}" title="${esc(m.name)}: show its progress below">${esc(jgPad(m.id))}${m.id === n.id ? ' (shown)' : ''} ${esc(m.status === 'finished' && m.key ? m.key : m.status || '')}</a>`).join('')}</div><div class="jg-row"><button data-unfold>Show them all</button></div>` : '';
  const head = n.draft ? `${n.id} ${n.title}` : n.branch ? `${n.id} ${n.title}${n.label ? ' · ' + n.label : ''}` : n.stage ? `${n.stage_name || n.title} (${jgPad(n.id)})` : `${jgPad(n.id)} ${n.title}${n.label ? ' · ' + n.label : ''}`;
  const liveSec = plain ? '' : `<div class="jg-ps">${n.draft ? 'Or with the Live session: when it runs' : 'When it runs'}</div>
      ${modes.length ? `<select id="jgp-mode">${modes.map(m => `<option value="${m}"${(m || '') === (n.draft ? '' : tr.mode) ? ' selected' : ''}>${esc(m ? names[m] || m : 'the usual for this job type')}</option>`).join('')}</select>` : `<div class="muted">${esc(n.trigger_text || '')} (fixed for this stage)</div>`}
      ${trigRows}`;
  const svg = $('#jg-svg'), hr = host.getBoundingClientRect(), sr = svg.getBoundingClientRect();
  const left = Math.max(4, Math.min(sr.left - hr.left + jgView.x + (n.x + n.w) * jgView.k + 8, hr.width - 340));
  const top = Math.max(4, sr.top - hr.top + jgView.y + n.y * jgView.k);
  host.insertAdjacentHTML('beforeend', `<div class="jg-menu jg-panel" id="jg-menu" style="left:${left}px;top:${top}px">
      <div class="jg-mh"><span>${esc(head)}</span>${n.state ? ` <span class="muted">${esc(n.state)}</span>` : ''}<button data-x class="jg-close" aria-label="close" title="close (Esc)">✕</button></div>
      <div class="${n.status === 'failed' ? 'err' : 'muted'}" style="font-size:11.5px">${esc(jgInfo(n))}</div>
      ${n.stale ? `<div class="jg-stale-why" style="font-size:11.5px">Out of date: ${esc(n.stale)}</div>` : ''}
      ${n.why ? `<div class="${n.stall ? 'err' : 'muted'}" style="font-size:11.5px">${esc(n.why)}</div>` : ''}
      ${states}
      ${sets ? `<div class="jg-ps">Settings${n.branch ? ' (its next rounds)' : plain ? ' (the important ones)' : ''}</div>${sets}` : ''}
      ${run ? `<div class="jg-row">${run}</div>` : ''}
      ${liveSec}
      ${rounds}${attempts}
      ${plain ? '' : `<div class="jg-row" style="margin-top:4px">${n.draft ? '<button data-add>⏱ Add to Live</button>' : modes.length || (n.branch && sets) ? '<button data-save class="go">Save</button>' : ''}${n.branch ? '<button data-redraft title="take it out of the session as a draft: wire it again, then ⏱ Live">Edit as draft</button><button data-rm title="no more rounds; its rounds stay as jobs">Remove</button>' : ''}</div>`}</div>`);
  jgMenu = {panel: n.id};
  const menu = $('#jg-menu'), sel = $('#jgp-mode'), on = (q, f) => { const b = menu.querySelector(q); if (b) b.onclick = f; };
  const fitIn = () => { const pr = menu.getBoundingClientRect(); if (pr.bottom > innerHeight - 8) menu.style.top = Math.max(4, parseFloat(menu.style.top) - (pr.bottom - innerHeight + 8)) + 'px'; };
  const showFields = () => { const m = sel ? sel.value : (tr.mode || ''); menu.querySelectorAll('label[data-for]').forEach(l => { l.hidden = !m || !l.dataset.for.split(' ').includes(m); });
    menu.querySelectorAll('[data-note]').forEach(x => { const i = menu.querySelector(`[data-f="${x.dataset.note}"]`); x.hidden = !i || i.closest('label').hidden; }); };
  if (sel) sel.onchange = () => { showFields(); fitIn(); };
  showFields(); fitIn();
  const trigger = () => {                                 // the menu's fields that differ from the node's (or all, for a mode)
    if (!sel || !sel.value) return null;
    const out = {}; let changed = sel.value !== tr.mode;
    if (changed) out.mode = sel.value;
    menu.querySelectorAll('[data-f]').forEach(i => { if (i.closest('label').hidden) return;
      const f = i.dataset.f, was = tr[f];                 // (compared with what the panel showed; an emptied number:
      if (i.validity && i.validity.badInput) throw new Error(`${JG_FIELD[f][0]}: not a number`);   // null, its usual
      const v = i.type === 'checkbox' ? i.checked : i.value === '' ? null : Number(i.value);   // value; "1e": refused)
      const shown = i.type === 'checkbox' ? (was == null ? !JG_OFF.includes(f) : !!was) : was == null ? null : was;
      if (v !== shown) { out[f] = v; changed = true; } });
    return changed ? out : null;
  };
  const settings = () => {
    const out = {};
    menu.querySelectorAll('[data-s]').forEach(i => { const o = n.settings.find(x => x.key === i.dataset.s);
      const v = i.type === 'checkbox' ? i.checked : i.type === 'number' ? (i.value === '' ? null : Number(i.value)) : i.value;
      if (o && v !== null && v !== o.value) out[i.dataset.s] = v; });
    return Object.keys(out).length ? out : null;
  };
  const close = () => { jgCloseMenu(); jobGraphDraw(host); };
  on('[data-x]', close);
  menu.querySelectorAll('[data-jst]').forEach(b => b.onclick = () => jgNodeAct(host, n, n.stage ? {action: 'stage', stage: n.stage, state: b.dataset.jst} : {action: 'state', id: n.id, state: b.dataset.jst},
    `${n.stage_name || n.id}: ${b.dataset.jst}`));
  menu.querySelectorAll('[data-job]').forEach(a => a.onclick = () => { close(); jgShowBelow(n, a.dataset.job); });
  on('[data-unfold]', () => { if (n.group) jgToggleOpen(n.group.key); close(); });
  on('[data-now]', () => jgNodeAct(host, n, {action: 'run', id: n.id}, `${n.id}: a round at the next tick`));
  on('[data-redraft]', () => jgNodeAct(host, n, {action: 'draft', id: n.id}));
  on('[data-rm]', () => { if (confirm(`Take ${n.id} out of the Live session? Its rounds stay as jobs; a round under way is stopped.`)) jgNodeAct(host, n, {action: 'drop', id: n.id}, `${n.id} removed`); });
  const proj = typeof PROJECT !== 'undefined' ? PROJECT : '';
  const call = typeof api.bound === 'function' ? api.bound() : api;   // (the panel's project, whatever the tab shows)
  const moved = () => (typeof PROJECT !== 'undefined' ? PROJECT : '') !== proj;   // (another project meanwhile)
  const keepDraft = async () => {                          // the changed settings stored, and the node holds them: a
    const s_ = settings(); if (!s_) return;                // panel opened again before the next drawing shows them
    const r = await call('/api/project/jobgraph/draft/settings', {id: n.id, settings: s_});
    const got = Object.fromEntries(Object.keys(s_).map(k => [k, r && r.settings && k in r.settings ? r.settings[k] : s_[k]]));   // (as stored)
    n.settings.forEach(x => { if (x.key in got) x.value = got[x.key]; }); n.values = {...(n.values || {}), ...got};
    if ('sym' in s_) n.sym_auto = false;                 // (the user's own now: the server no longer follows the inputs)
  };
  on('[data-run]', async () => { try { await keepDraft(); } catch (e) { jgSay(e.message, true); return close(); } jgCloseMenu(); if (!moved()) jgDraftAct(host, n, 'run'); });
  on('[data-form]', async () => { try { await keepDraft(); } catch (e) { jgSay(e.message, true); return close(); } jgCloseMenu(); if (!moved()) jgDraftAct(host, n, 'form'); });
  on('[data-drop]', () => { if (confirm(`Remove draft ${n.id}?`)) { jgCloseMenu(); jgDraftAct(host, n, 'drop'); } });
  on('[data-open]', () => { jgCloseMenu(); if (typeof showJob === 'function') showJob(n.branch ? n.rounds[0].name : n.name); });
  on('[data-change]', async () => {                         // a new job with this one's settings: the New job form
    try { const j = await api('/api/project/job?job=' + encodeURIComponent(n.name)); jgCloseMenu(); if (typeof jobForm === 'function') jobForm(j.type, typeof formParams === 'function' ? formParams(j) : j.params || {}); }
    catch (e) { jgSay(e.message, true); close(); }
  });
  on('[data-again]', async () => {
    const pj = jgProjNow();
    try { const r = await api('/api/project/rerun', {job: n.name}); jgMovePos(n.id, jgIdOf(r.job), pj); jgSay(`${r.job} runs again`); if (r.notice) jgSay(r.notice); if (typeof load === 'function') load(); }
    catch (e) { jgSay(e.message, true); }
    close();
  });
  on('[data-tohere]', async () => {
    try { const r = await api('/api/project/jobgraph/run_to_here', {job: n.name}); jgSay(`queued: ${r.queued.join(', ')}`); if (typeof load === 'function') load(); }
    catch (e) { jgSay(e.message, true); }
    close();
  });
  on('[data-abagain]', async () => { close(); if (typeof liveAbAgain === 'function') await liveAbAgain(); });
  on('[data-stset]', async () => {
    jgCloseMenu();
    try { const d = typeof liveData !== 'undefined' && liveData ? liveData : await api('/api/project/session'); if (typeof liveStageSettings === 'function') await liveStageSettings(d, n.stage); }
    catch (e) { jgSay(e.message, true); jobGraphDraw(host); }
  });
  const save = async () => {
    try {
      const s_ = settings(), t_ = trigger();
      if (n.draft) {
        await keepDraft();
        if (moved()) return jgCloseMenu();
        return jgNodeAct(host, n, {action: 'add', draft: n.id, trigger: t_});
      }
      if (n.stage) { if (t_) await call('/api/project/session/branch', {action: 'stage', stage: n.stage, trigger: t_}); }
      else if (t_ || s_) await call('/api/project/session/branch', {action: 'save', id: n.id, trigger: t_, settings: s_});
      jgSay(t_ || s_ ? `${n.stage_name || n.id}: saved` : 'nothing changed');
    } catch (e) { jgSay(e.message, true); }
    close();
  };
  on('[data-save]', save); on('[data-add]', save);
}

// a click on a node: its job's progress under the graph (live.js focusStage / focusJob), the node marked; a stage's
// node shows the stage as its card does, a Live node its newest round, a draft its panel (it has no job yet)
function jgShowBelow(n, name) {
  jgFocus = n.stack && name && jgIdOf(name) !== null ? jgIdOf(name) : n.id;   // (a folded job from the list: it opens)
  jgFam = jgFocus; jgApplyFam();
  document.querySelectorAll('#jg-svg .jg-node').forEach(g => g.classList.toggle('on', g.dataset.id === String(n.id)));
  if (n.stage && !name && typeof focusStage === 'function') focusStage(n.stage);
  else if (typeof focusJob === 'function') focusJob(name || n.name);
  const h = $('#lfhead');                                   // (in view: the graph may be tall)
  if (h && h.getBoundingClientRect().top > innerHeight - 160) h.scrollIntoView({behavior: 'smooth', block: 'start'});
}

async function jgDisconnect(host) {
  if ((typeof PROJECT !== 'undefined' ? PROJECT : '') !== jgProj) return;   // (the wire of another project's drawing)
  const e = jgData && jgData.edges.find(x => x.id === jgSel);
  if (!e) return;
  if (e.folded) { jgSay('this wire belongs to a folded card: open it (×N), then disconnect the job’s own wire', true); return; }
  if (e.socket === '_other') { jgSay('this input is not one of its type’s inputs: it cannot be taken out here', true); return; }
  try {
    if (typeof e.target === 'string' && e.target[0] === 'b') { jgSay(`${e.target} is a Live node: its inputs change with Edit as draft (its panel)`, true); return; }
    const src = typeof e.source === 'string' && e.source[0] === 'b' ? +String(e.ref).split(':')[0] : e.source;   // (a round's wire)
    const pj = jgProjNow();
    const r = await api('/api/project/jobgraph/wire', {source: src, target: e.target, input: e.socket, remove: true, ref: e.ref});
    if (r.action === 'remake' || r.action === 'rerun') jgMovePos(e.target, jgIdOf(r.job), pj);
    jgSay(r.action === 'copy' ? r.note : r.action === 'none' ? 'nothing changed' : r.job ? `${r.job} without ${jgPad(e.source)}` : `${e.target} without ${jgPad(e.source)}`);
    if (r.job && typeof load === 'function') load();
  } catch (x) { jgSay(x.message, true); }
  jgSel = null; jobGraphDraw(host);
}

async function jobGraphDraw(host) {
  if (jgMenu && !document.getElementById('jg-menu')) jgMenu = null;    // (its page left meanwhile: nothing holds it)
  if (jgDrag && !document.getElementById('jg-svg')) jgDrag = null;
  if (!host || jgDrag || jgMenu) return;
  const gen = ++jgGen, proj = typeof PROJECT !== 'undefined' ? PROJECT : '';
  let g;
  const stale = () => jgDrag || jgMenu || gen !== jgGen || !host.isConnected || (typeof PROJECT !== 'undefined' ? PROJECT : '') !== proj
    || (typeof liveView === 'function' && liveView() !== 'nodes');   // (not under the user's hand; a newer draw, another project or view wins)
  try { g = await api('/api/project/jobgraph'); } catch (e) { if (!stale()) host.innerHTML = `<p class="err" style="padding:10px">${esc(e.message)}</p>`; return; }
  if (stale()) return;
  if (jgProj !== proj) {                                   // (another project: its own job numbers - nothing carried over)
    jgProj = proj; jgFam = jgFocus = jgSel = jgLast = null; jgOnly = false; jgView.fitted = false; jgMoreOpen = new Set();
  }
  jgJobs = Object.fromEntries((typeof jobs !== 'undefined' && Array.isArray(jobs) ? jobs : []).map(j => [j.name, j]));   // (dash.js: the job list)
  jgFinalIds = new Set(Object.values(jgJobs).filter(j => j.final).map(j => jgIdOf(j.name)).filter(x => x !== null));
  const line = jgLine() ? jgLineOf(g) : null;
  let shown = line ? g.nodes.filter(n => line.has(n.id) || n.draft) : g.nodes;
  let ids = new Set(shown.map(n => n.id));
  let raw = g.edges.filter(e => ids.has(e.source) && ids.has(e.target));
  if (jgOnly && jgFam !== null) {                          // only the focused job's flow drawn
    const f = jgFamily(jgFam, raw, jgAfter).all;
    if (ids.has(jgFam) || [...ids].some(x => String(x) === String(jgFam))) {
      shown = shown.filter(n => f.has(String(n.id))); ids = new Set(shown.map(n => n.id));
      raw = raw.filter(e => ids.has(e.source) && ids.has(e.target));
    } else jgOnly = false;
  }
  // (after the focus: the counts are of the jobs this view would draw)
  const hasFinal = shown.some(jgIsFinal), total = shown.length;
  const cut = jgResult() ? jgResultCut(shown, raw) : null;
  if (!jgResult() || !cut) jgMoreOpen = new Set();
  if (cut) {
    shown = shown.filter(n => cut.keep.has(String(n.id))); ids = new Set(shown.map(n => n.id)); raw = raw.filter(e => ids.has(e.source) && ids.has(e.target));
    shown.forEach(n => { if (cut.revealed.has(String(n.id))) n.revealed = true; });
    if (jgFam !== null && !shown.some(n => String(n.id) === String(jgFam))) {   // (the focused job not used for the result)
      jgFam = null; jgOnly = false;
      if (jgFocus !== null && !shown.some(n => String(n.id) === String(jgFocus))) jgFocus = null;
    }
  }
  // nothing changed since the last drawing (the page polls every few seconds): the graph stays as it is - no layout
  // moving under the pointer, no click lost to a rebuilt toolbar
  const sig = JSON.stringify([host.clientWidth, jgDetails(), jgFold(), jgLine(), jgTB(), jgResult(), [...jgMoreOpen], total, hasFinal, cut && [cut.more, cut.moreOpen, cut.finals, [...cut.revealed]], jgOnly, jgAfter, [...jgOpen()], jgSel, jgFocus, jgFam,
    jgPos(), shown.map(n => [n.id, n.status, n.state, n.why, n.stale, n.trigger_text, n.newest, n.n_rounds, n.round_status, jgInfo(n),
      (jgJobs[n.name] || {}).key, jgIsFinal(n), n.title, n.label, n.settings, n.values, n.trigger, n.locked, n.given,   // (and
      n.sym_auto, n.rounds]), raw.map(e => [e.id, e.ref, !!e.stale])]);   // what its panel shows: a panel opens on the
  //                                                                       newest answer's node)
  if (jgLast && jgLast.sig === sig && host.querySelector('#jg-svg')) return;
  const {nodes, edges, into} = jgStack(shown, raw);
  if (cut) {                                               // (a count on a folded job: on its card)
    const at = Object.fromEntries(nodes.map(n => [n.id, n]));
    for (const [k, bag] of [['more', cut.more], ['moreOpen', cut.moreOpen]]) for (const [o, c] of Object.entries(bag)) {
      if (o === '*') continue;                             // (the toolbar's)
      const id = isNaN(+o) ? o : +o, n = at[into[id] !== undefined ? into[id] : id];
      if (n) { n[k] = (n[k] || 0) + c; (n.moreKeys = n.moreKeys || []).push(String(o)); }
    }
  }
  const wired = Object.fromEntries(nodes.map(n => [n.id, {ins: new Set(), outs: new Set()}]));
  edges.forEach(e => { if (wired[e.target]) wired[e.target].ins.add(e.socket); if (wired[e.source]) wired[e.source].outs.add(e.kind); });
  const pos = jgPos();
  nodes.forEach(n => jgSize(n, wired[n.id]));
  jgLayout(nodes, edges, host.clientWidth || 1200, jgLast && jgLast.tb === jgTB() ? jgLast.y : null);
  const tops = [...new Set(nodes.map(n => n.bandTop).filter(t => t !== undefined))].sort((a, b) => a - b);
  jgTops = tops;
  // (a job placed by hand: the row its height falls in, so wires into a later row still go down the gap)
  nodes.forEach(n => { n.pk = n.stack ? 's' + n.group.key : n.id; if (pos[n.pk]) { [n.x, n.y] = pos[n.pk]; const t = tops.filter(t => t <= n.y + 1); n.bandTop = t.length ? t[t.length - 1] : undefined; } });
  const by = Object.fromEntries(nodes.map(n => [n.id, n]));
  if (jgSel && !edges.some(e => e.id === jgSel)) jgSel = null;
  jgData = {nodes, edges, by, raw, into, modes: g.modes || {}, finals: cut ? cut.finals : 0};
  jgLast = {sig, tb: jgTB(), y: Object.fromEntries(nodes.map(n => [n.id, jgTB() ? n.x : n.y]))};
  const kinds = g.kinds.filter(k => nodes.some(n => n.outputs.includes(k)));
  const sel = jgSel && edges.find(e => e.id === jgSel);
  host.classList.add('lg-host');
  host.innerHTML = `<div class="lg-toolbar"><button class="lv-small" id="jg-fit">Fit</button><button class="lv-small" id="jg-reset" title="forget the positions you set in this browser">Reset layout</button>
      <label class="muted"><input type="checkbox" id="jg-line"${jgLine() ? ' checked' : ''}> session line only</label>
      <button class="lv-small" id="jg-lay" title="how the jobs are laid out, kept in this browser - click: ${jgTB() ? 'left to right' : 'top to bottom'}">${jgTB() ? '↓ Top to bottom' : '→ Left to right'}</button>
      <button class="lv-small${cut ? ' on' : ''}" id="jg-result"${hasFinal ? '' : ' disabled'} title="${hasFinal ? 'only the final jobs and the jobs they were made from; the others as a count where they branched off' : 'mark a job final first (its page: ☆ Mark final)'}">Used for the result${cut ? ` · ${shown.length} of ${total}` : ''}</button>${cut && (cut.more['*'] || cut.moreOpen['*']) ? `<button class="lv-small" id="jg-others" title="jobs made from none of the jobs kept: ${cut.more['*'] ? 'show them' : 'fold them again'}">${cut.more['*'] ? `+${cut.more['*']} others` : `− fold ${cut.moreOpen['*']} others`}</button>` : ''}
      <label class="muted" title="jobs of one type run on the same input (attempts), and 3 or more made one from the other (a chain), as one card: ×N opens them"><input type="checkbox" id="jg-fold"${jgFold() ? ' checked' : ''}> fold repeats</label>
      <label class="muted" title="every input and output as a row, and each job's important settings"><input type="checkbox" id="jg-details"${jgDetails() ? ' checked' : ''}> details</label>
      <span class="jg-legend">${kinds.map(k => `<span><i style="background:${jgSocket(k)}"></i>${esc(k)}</span>`).join('')}</span>
      ${sel ? `<button class="lv-small" id="jg-cut" title="take this input out (Delete key)">Disconnect ${esc(jgPad(sel.source))} → ${esc(jgPad(sel.target))} ${esc(sel.socket.replace(/_/g, ' '))}</button>` : ''}
      <span id="jg-fam" class="jg-fam" hidden></span>
      <span id="jg-msg" class="${jgMsg && jgMsg.bad ? 'err' : 'muted'}">${jgMsg && Date.now() - jgMsg.t < 15000 ? esc(jgMsg.text) : 'click a job: its progress below · ⚙: settings, run · drag from an output dot: connect, or a new job'}</span></div>
    <svg class="lg-svg" id="jg-svg" width="100%" height="200"><g id="jg-world"><g id="jg-wires">${edges.map(e => jgWire(e, by)).join('')}</g>${nodes.map(jgNode).join('')}<path id="jg-temp" class="jg-temp" d=""/></g></svg>
    <div class="jg-grip" id="jg-grip" role="separator" aria-orientation="horizontal" aria-label="graph height" title="drag: make the graph taller or shorter · double-click: as tall as its jobs"><i></i></div>
    <div class="jg-tip" id="jg-tip" hidden></div>`;
  const svg = $('#jg-svg'), world = $('#jg-world'), tip = $('#jg-tip');
  const H = () => Math.max(...nodes.map(n => n.y + n.h), 160);
  const apply = () => { world.setAttribute('transform', `translate(${jgView.x},${jgView.y}) scale(${jgView.k})`); svg.setAttribute('height', jgHeight() || Math.min(720, H() * jgView.k + 40)); };
  const fit = () => {
    const w = Math.max(...nodes.map(n => n.x + n.w), 1), r = host.getBoundingClientRect();
    jgView.k = Math.min(1, Math.max(0.3, (r.width - 64) / w, 0.3)); jgView.x = 40; jgView.y = 16;
  };
  const toWorld = ev => { const r = svg.getBoundingClientRect(); return [(ev.clientX - r.left - jgView.x) / jgView.k, (ev.clientY - r.top - jgView.y) / jgView.k]; };
  const rewire = () => { $('#jg-wires').innerHTML = edges.map(x => jgWire(x, by)).join(''); };
  const showTip = (ev, text, bad) => {
    if (!text) { tip.hidden = true; return; }
    const r = host.getBoundingClientRect();
    tip.hidden = false; tip.className = 'jg-tip' + (bad ? ' bad' : '');
    tip.textContent = text; tip.style.left = (ev.clientX - r.left + 14) + 'px'; tip.style.top = (ev.clientY - r.top + 12) + 'px';
  };
  // titles cut to the room left of the badge / gear, by their drawn width
  svg.querySelectorAll('.jg-tn').forEach(t => {
    const max = +t.dataset.max - (t.previousElementSibling ? t.previousElementSibling.getComputedTextLength() + 4 : 0), full = t.textContent;
    if (!t.getComputedTextLength || t.getComputedTextLength() <= max) return;
    let k = full.length;
    while (k > 4 && t.getComputedTextLength() > max) t.textContent = full.slice(0, --k).trimEnd() + '…';
  });
  jgApplyFam();
  if (!jgView.fitted && host.clientWidth) { fit(); jgView.fitted = true; }
  apply();
  if (!nodes.length) svg.insertAdjacentHTML('afterend', '<p class="muted" style="padding:10px">No jobs yet.</p>');
  $('#jg-fit').onclick = () => { fit(); apply(); };
  const grip = $('#jg-grip');                               // the graph's height: dragged, kept in this browser
  grip.onpointerdown = e => {
    if (e.button !== 0) return;
    e.preventDefault(); grip.setPointerCapture(e.pointerId); jgDrag = {grip: true};   // (no redraw meanwhile)
    const y0 = e.clientY, h0 = svg.getBoundingClientRect().height;
    grip.onpointermove = m => { svg.setAttribute('height', Math.max(140, Math.min(4000, h0 + m.clientY - y0))); };
    grip.onpointerup = grip.onpointercancel = grip.onlostpointercapture = () => { grip.onpointermove = grip.onpointerup = grip.onpointercancel = grip.onlostpointercapture = null; jgDrag = null; jgHeight(svg.getBoundingClientRect().height); };
  };
  grip.ondblclick = () => { jgHeight(null); apply(); };
  $('#jg-reset').onclick = () => { try { localStorage.removeItem(jgPosKey()); } catch (e) {} jobGraphDraw(host); };
  $('#jg-fold').onchange = e => { jgFold(e.target.checked); jobGraphDraw(host); };
  $('#jg-lay').onclick = () => { jgTB(!jgTB()); jgView.fitted = false; jgLast = null; jobGraphDraw(host); };
  if ($('#jg-others')) $('#jg-others').onclick = () => { jgMoreOpen.has('*') ? jgMoreOpen.delete('*') : jgMoreOpen.add('*'); jobGraphDraw(host); };
  $('#jg-result').onclick = () => { jgResult(!cut); jgMoreOpen = new Set(); jgView.fitted = false; jobGraphDraw(host); };
  $('#jg-details').onchange = e => { jgDetails(e.target.checked); jobGraphDraw(host); };
  $('#jg-line').onchange = e => { try { localStorage.setItem('celeris.jobgraph.line', e.target.checked ? '1' : '0'); } catch (x) {} jgView.fitted = false; jobGraphDraw(host); };
  if ($('#jg-cut')) $('#jg-cut').onclick = () => jgDisconnect(host);
  host._jgCut = () => jgDisconnect(host);
  svg.onwheel = e => {
    e.preventDefault();
    const k = Math.min(2.5, Math.max(0.25, jgView.k * (e.deltaY < 0 ? 1.1 : 1 / 1.1)));
    const r = svg.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    jgView.x = mx - (mx - jgView.x) * k / jgView.k; jgView.y = my - (my - jgView.y) * k / jgView.k; jgView.k = k; apply();
  };
  svg.onpointerdown = e => {
    if (e.button !== 0) return;
    const out = e.target.closest('.jg-out');
    if (out && by[out.dataset.node] && by[out.dataset.node].stack) {   // (which of the folded jobs: open it first)
      jgSay(`${by[out.dataset.node].stack.length} jobs folded into one card: open it (×${by[out.dataset.node].stack.length}) and wire from one of them`, true);
      return jobGraphDraw(host);
    }
    if (out && !out.classList.contains('hollow')) {       // a wire from this output
      const n = by[out.dataset.node], kind = out.dataset.kind;
      jgDrag = {wire: true, n, kind, x1: n.x + n.outX(kind), y1: n.y + n.outY(kind), targets: null, at: {}, sx: e.clientX, sy: e.clientY, moved: false};
      svg.setPointerCapture(e.pointerId);
      svg.classList.add('wiring');
      const dr = jgDrag;
      api('/api/project/jobgraph/targets?source=' + encodeURIComponent(jgSrc(n))).then(t => {
        if (jgDrag !== dr) return;
        dr.targets = t;
        t.targets.forEach(x => { dr.at[x.node + '|' + x.input] = x; });
        jgMark(svg, dr);
      }).catch(err => { if (jgDrag === dr) jgSay(err.message, true); });
      return;
    }
    const node = e.target.closest('.jg-node'), w = e.target.closest('.jg-w'), act = e.target.closest('.jg-act, .jg-trig');
    const n = node && by[node.dataset.id];
    jgDrag = {node, n, act: act && act.dataset.act, edge: !node && w ? w.dataset.e : null, sx: e.clientX, sy: e.clientY, moved: false, ox: n ? n.x : jgView.x, oy: n ? n.y : jgView.y};
    svg.setPointerCapture(e.pointerId);
  };
  svg.onpointermove = e => {
    if (!jgDrag) return;
    const dx = e.clientX - jgDrag.sx, dy = e.clientY - jgDrag.sy;
    if (Math.abs(dx) + Math.abs(dy) > 3) jgDrag.moved = true;
    if (jgDrag.wire) {
      const [x2, y2] = toWorld(e), x1 = jgDrag.x1, y1 = jgDrag.y1, c = Math.max(40, Math.abs(x2 - x1) / 2), cy = Math.max(24, Math.abs(y2 - y1) / 2);
      const tmp = $('#jg-temp');
      tmp.setAttribute('d', jgDrag.n.tb ? `M${x1},${y1} C${x1},${y1 + cy} ${x2},${y2 - cy} ${x2},${y2}` : `M${x1},${y1} C${x1 + c},${y1} ${x2 - c},${y2} ${x2},${y2}`);
      tmp.style.stroke = jgSocket(jgDrag.kind);
      const hit = jgDropAt(jgDrag, e);
      showTip(e, hit ? (hit.t ? (hit.t.ok ? hit.t.note : hit.t.why) : '') : jgDrag.targets ? 'drop on empty space for a new job' : 'checking where it can go…', hit && hit.t && !hit.t.ok);
      return;
    }
    if (jgDrag.n) {
      jgDrag.n.x = jgDrag.ox + dx / jgView.k; jgDrag.n.y = jgDrag.oy + dy / jgView.k;
      jgDrag.node.setAttribute('transform', `translate(${jgDrag.n.x},${jgDrag.n.y})`);
      rewire();
    } else if (!jgDrag.edge) { jgView.x = jgDrag.ox + dx; jgView.y = jgDrag.oy + dy; apply(); }
  };
  // a gesture the browser cancelled (a touch scroll, capture lost): nothing done, the graph free to redraw again
  svg.onpointercancel = svg.onlostpointercapture = () => {
    if (!jgDrag) return;
    jgDrag = null; svg.classList.remove('wiring'); tip.hidden = true;
    svg.querySelectorAll('.jg-in').forEach(c => c.classList.remove('ok', 'no', 'off'));
    if (!jgMenu) $('#jg-temp').setAttribute('d', '');
  };
  svg.onpointerup = e => {
    const dr = jgDrag; jgDrag = null;
    if (!dr) return;
    if (dr.wire) {
      const hit = dr.moved ? jgDropAt(dr, e) : null;          // (before the lit sockets shrink back)
      svg.classList.remove('wiring'); tip.hidden = true;
      svg.querySelectorAll('.jg-in').forEach(c => c.classList.remove('ok', 'no', 'off'));
      if (!dr.moved) { $('#jg-temp').setAttribute('d', ''); return; }
      if (hit && hit.input && hit.t && hit.t.ok) { $('#jg-temp').setAttribute('d', ''); return jgWireTo(host, dr, hit.node, hit.input); }
      if (hit) { $('#jg-temp').setAttribute('d', ''); jgSay(hit.t ? hit.t.why : 'not connected', true); return; }
      if (!dr.targets) { $('#jg-temp').setAttribute('d', ''); jgSay('still checking where it can go: try again', true); return; }
      const r = svg.getBoundingClientRect(), [wx, wy] = toWorld(e);    // (the new node whole in view)
      const at = [Math.max(-jgView.x / jgView.k, Math.min(wx, (r.width - jgView.x) / jgView.k - JG_W - 8)),
                  Math.max(-jgView.y / jgView.k, Math.min(wy, (r.height - jgView.y) / jgView.k - 140))];
      return jgOpenMenu(host, dr, e, at);                     // (the wire stays drawn while the menu is open)
    }
    if (dr.moved && dr.n) {
      jgSavePos(dr.n.pk !== undefined ? dr.n.pk : dr.n.id, [dr.n.x, dr.n.y]);
      apply(); return;
    }
    if (dr.moved) return;
    if (dr.edge) { jgSel = dr.edge; return jobGraphDraw(host); }
    if (!dr.n) { if (jgSel) { jgSel = null; jobGraphDraw(host); } return; }
    if (dr.act === 'stack' && dr.n.group) {
      const key = dr.n.group.key, inGroup = x => jgData.nodes.some(m => m.group && m.group.key === key && String(m.id) === String(x));
      // (open because one of its jobs is the one shown below, not by ×N: folding lets that go - nothing kept open)
      const byFocus = !dr.n.stack && !jgOpen().has(key) && jgFocus !== null && inGroup(jgFocus);
      if (!dr.n.stack && jgFocus !== null && inGroup(jgFocus)) jgFocus = null;
      if (!dr.n.stack && jgFam !== null && inGroup(jgFam)) jgEndFocus(null);
      if (!byFocus) jgToggleOpen(key);
      return jobGraphDraw(host);
    }
    if (dr.act === 'more' && dr.n.moreKeys) {
      dr.n.moreKeys.forEach(k => { dr.n.more ? jgMoreOpen.add(k) : jgMoreOpen.delete(k); });
      return jobGraphDraw(host);
    }
    if (dr.act === 'panel' || dr.n.draft || (dr.n.branch && !(dr.n.rounds || []).length)) return jgPanel(host, dr.n);
    jgShowBelow(dr.n, dr.n.branch ? dr.n.rounds[0].name : null);
  };
}

// Delete / Backspace takes the selected wire out (not while typing in a field)
document.addEventListener('keydown', e => {
  if (!jgSel || !['Delete', 'Backspace'].includes(e.key) || e.target.closest('input, textarea, select, [contenteditable]')) return;
  const svg = $('#jg-svg'), host = svg && svg.closest('.lg-host');
  if (host && host._jgCut && svg.getClientRects().length) { e.preventDefault(); host._jgCut(); }   // (only while shown)
});
// Esc ends the graph's focus - only while the graph is shown, and only that (window, capture: before the page's own
// Esc, which would also close a viewer below)
window.addEventListener('keydown', e => {
  const svg = $('#jg-svg');
  if (e.key !== 'Escape' || jgMenu || jgFam === null || !svg || !svg.getClientRects().length || (e.target.closest && e.target.closest('input, textarea, select, dialog'))) return;
  e.preventDefault(); e.stopPropagation(); jgEndFocus(svg.closest('.lg-host'));
}, true);
document.addEventListener('keydown', e => { if (e.key === 'Escape' && jgMenu) { const h = $('#jg-menu') && $('#jg-menu').closest('.lg-host'); jgCloseMenu(); if (h) jobGraphDraw(h); } });
