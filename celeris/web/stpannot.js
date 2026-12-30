// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Studio page, part 7 of studio.js: labels and interfaces (pageAnnot(page), run by studio.js) - labels, distances,
// the colour key, the measuring tools, the Interfaces tab and its labels.
window.CelerisStudioParts = window.CelerisStudioParts || {};      // the page's parts while they load (studio.js: the list)
window.CelerisStudioParts.pageAnnot = function (page) {
  'use strict';
  const {$, esc, hex6, SC, api, IFL, S, resolved, nameOf, bondTable, atomsCentre, SCol, qw, specFor, noCommand,
    chipList} = page;
  // ---------------------------------------------------------------- labels, distances, the colour key
  let lastKeyPlace = 'bottom-right';               // (the key's corner before Include colour scale turned it off)
  function renderAnn() {
    chipList($('#labs'), page.spec.labels || [], e => `${e.select}${e.text ? ' "' + e.text + '"' : ''}`, i => page.command(`label delete ${i + 1}`).catch(() => {}));
    chipList($('#dists'), page.spec.distances || [], e => {
      const a = S.atomOf(e.a), b = S.atomOf(e.b);
      return `${e.a} – ${e.b}${a >= 0 && b >= 0 ? ' · ' + S.dist(a, b).toFixed(2) + ' Å' : ''}`;
    }, i => page.command(`distance delete ${i + 1}`).catch(() => {}));
    $('#dlab').checked = page.spec.distance_labels !== false;
    $('#keypos').value = page.spec.legend === false ? 'false' : page.spec.legend || 'bottom-right';
    if ($('#rscale')) $('#rscale').checked = page.spec.legend !== false;
    if (page.spec.legend) lastKeyPlace = page.spec.legend;
  }
  $('#keypos').onchange = e => page.command(`key ${e.target.value}`).catch(() => {});
  // the Export panel's Include colour scale: the scene's colour key on (its last corner) or off - the same setting
  if ($('#rscale')) $('#rscale').onchange = e => page.command(`key ${e.target.checked ? lastKeyPlace : 'false'}`).catch(() => {});
  // a label: label <spec> [text "..."] [color c] when a specification selects what was typed, else as before (logged)
  const labelLine = (q, text, color) => { const w = specFor(q); return w ? `label ${w}${text ? ' text ' + qw(text) : ''}${color ? ' color ' + color : ''}` : null; };
  $('#labadd').onclick = () => {
    const q = $('#labq').value.trim(); if (!q) return;
    const e = {select: q}; if ($('#labt').value.trim()) e.text = $('#labt').value.trim();
    if ($('#labc').value.toLowerCase() !== '#ffffff') e.color = $('#labc').value;
    const line = labelLine(q, e.text, e.color);
    if (line) page.command(line).catch(() => {}); else noCommand('the label', sp => { sp.labels = (sp.labels || []).concat([e]); }, 'label');
  };
  function setTool(t) {
    page.tool = page.tool === t ? '' : t; page.pick1 = null;
    pickN = [];
    $('#labclick').classList.toggle('on', page.tool === 'label'); $('#measure').classList.toggle('on', page.tool === 'measure');
    if ($('#mangle')) { $('#mangle').classList.toggle('on', page.tool === 'angle'); $('#mdihed').classList.toggle('on', page.tool === 'dihedral'); }
    $('#tool').textContent = page.tool === 'label' ? 'Click residues to label them (Esc ends)' : page.tool === 'measure' ? 'Click two atoms (Esc ends)'
      : page.tool === 'angle' ? 'Click three atoms: the angle is at the second (Esc ends)' : page.tool === 'dihedral' ? 'Click four atoms (Esc ends)'
      : page.tool === 'take' ? 'Click a residue: its colour becomes the Colours tab\'s (Esc ends)' : page.tool === 'paint' ? `Click residues to colour them ${SCol ? SCol.current : ''} (Esc ends)` : '';
    $('#mnote').textContent = '';
  }
  $('#labclick').onclick = () => setTool('label');
  $('#measure').onclick = () => setTool('measure');
  let pickN = [];
  if ($('#mangle')) { $('#mangle').onclick = () => setTool('angle'); $('#mdihed').onclick = () => setTool('dihedral'); }
  function residueText(r) {
    const Rr = S.trace.residues;
    return `${Rr.obj[r] ? '#' + (Rr.obj[r] + 1) + '/' : ''}${Rr.chain0[r]}:${Rr.num[r]}`;
  }
  $('#dlab').onchange = e => page.command(`distance labels ${e.target.checked}`).catch(() => {});

  // ---------------------------------------------------------------- interfaces
  function renderIfModels() {
    const cur = $('#ifmodel').value;
    $('#ifmodel').innerHTML = page.spec.objects.map((o, i) => o.type === 'model' ? `<option value="${i}">#${i + 1} ${esc(nameOf(i))}</option>` : '').join('')
      || '<option value="">no model</option>';
    if (cur && [...$('#ifmodel').options].some(x => x.value === cur)) $('#ifmodel').value = cur;
    $('#iffind').disabled = !page.spec.objects.some(o => o.type === 'model');
  }
  $('#iffind').onclick = async () => {
    const i = +$('#ifmodel').value, o = page.spec.objects[i]; if (!o) return;
    $('#iffind').disabled = true; $('#ifnote').textContent = 'Finding the interfaces…';
    try {
      const join = $('#ifjoin').value.trim();
      const cp = (resolved() && resolved().objects[i] && resolved().objects[i].copies) || null;     // (an expanded model: its copies' interfaces)
      const d = await api('/api/project/studio/interfaces', Object.assign({source: o.source}, join ? {groups: join} : {}, cp ? {copies: cp.key} : {}));
      page.ifList = d; page.ifObj = i;
      const joined = (d.groups || []).map(g => g.join('+')).join(', ');
      $('#ifnote').textContent = d.interfaces.length ? `${d.interfaces.length} interface${d.interfaces.length > 1 ? 's' : ''} between ${d.molecules.length} molecules${joined ? ` (joined: ${joined})` : ''} (${d.seconds} s). Click one to show it.`
        : 'No interfaces: one molecule, or none touching.';
      renderIfList();
    } catch (e) { $('#ifnote').textContent = e.message; }
    $('#iffind').disabled = false;
  };
  function renderIfList() {
    const box = $('#iflist'), d = page.ifList; box.hidden = !d || !d.interfaces.length; if (box.hidden) return;
    const cur = page.spec.interface && page.spec.interface.object === page.ifObj ? [page.spec.interface.a, page.spec.interface.b].sort().join('|') : '';
    box.innerHTML = `<table><thead><tr><th>Interface</th><th title="interface area (half the buried area)">Å²</th><th title="hydrogen bonds">HB</th><th title="salt bridges">SB</th><th title="solvation energy gain (kcal/mol)">ΔG</th></tr></thead><tbody>${
      d.interfaces.map((f, k) => `<tr tabindex="0" class="click ${[...f.labels].sort().join('|') === cur ? 'on' : ''}" data-k="${k}"><td>${esc(f.label)}</td><td>${f.area}</td><td>${f.n_hbonds}</td><td>${f.n_salt_bridges}</td><td>${f.dg ?? ''}</td></tr>`).join('')}</tbody></table>`;
    box.querySelectorAll('tr[data-k]').forEach(tr => tr.onclick = async () => {
      const f = d.interfaces[+tr.dataset.k], q = w => (/\s/.test(w) ? `"${w}"` : w);
      const groups = (d.groups || []).map(g => g.join('+')).join(', ');
      try { await page.command(`interface show #${page.ifObj + 1} ${q(f.labels[0])} ${q(f.labels[1])}${groups ? ` groups "${groups}"` : ''}`); } catch (e) { return; }
      renderIfList();
      if (resolved() && resolved().interface) page.command('view interface').catch(() => {});      // (centred on it: logged)
    });
  }
  // every control of the tab runs its command (the log shows it, as for every panel)
  const ifRun = line => page.command(line).catch(() => {});
  for (const [id, k] of [['#ifres', 'residues'], ['#ifbonds', 'bonds'], ['#iflen', 'lengths']])
    $(id).onchange = () => { if (page.spec.interface) ifRun(`interface ${k} ${$(id).checked}`); };
  const ifLabels = () => Object.assign({}, IFL.DEFAULTS, (page.spec.interface && page.spec.interface.labels) || {});
  const ifLabelSet = (k, v) => ifRun(`interface label ${k} ${v}`);
  $('#ifl-on').onchange = () => ifRun(`interface label ${$('#ifl-on').checked ? 'on' : 'off'}`);
  $('#ifl-style').onchange = () => ifLabelSet('style', `"${IFL.FORMATS[$('#ifl-style').value].label}"`.replace(/^"([^ ]*)"$/, '$1'));
  $('#ifl-which').onchange = () => ifRun($('#ifl-which').value === 'bsa' ? `interface label which bsa bsa ${+$('#ifl-bsa').value || 20}` : `interface label which ${$('#ifl-which').value}`);
  $('#ifl-bsa').onchange = () => ifRun(`interface label bsa ${+$('#ifl-bsa').value || 0}`);
  $('#ifl-sides').onchange = () => ifLabelSet('sides', $('#ifl-sides').value);
  $('#ifl-atoms').onchange = () => ifLabelSet('atoms', $('#ifl-atoms').checked);
  $('#ifl-color').onchange = () => ifLabelSet('color', $('#ifl-color').value === 'one' ? $('#ifl-col').value : $('#ifl-color').value);
  $('#ifl-col').onchange = () => ifLabelSet('color', $('#ifl-col').value);
  $('#ifl-size').onchange = () => ifLabelSet('size', Math.max(6, Math.min(72, +$('#ifl-size').value || 11)));
  for (const [id, k] of [['#ifl-bold', 'bold'], ['#ifl-box', 'box'], ['#ifl-lead', 'leaders']]) $(id).onchange = () => ifLabelSet(k, $(id).checked);
  $('#ifl-reset').onclick = () => ifRun('interface label reset');
  $('#ifv-edge').onclick = () => ifRun('interface view edge');
  $('#ifv-face').onclick = () => ifRun('interface view face');
  $('#ifv-clipon').onclick = () => ifRun(`interface clip ${Math.max(1, +$('#ifv-clip').value || 16)}`);
  $('#ifv-clip').onchange = () => { if (page.spec.clip) ifRun(`interface clip ${Math.max(1, +$('#ifv-clip').value || 16)}`); };
  $('#ifv-clipoff').onclick = () => ifRun('interface clip off');
  $('#ifv-cliparound').onclick = () => ifRun('clip around interface pad 3');
  $('#ifv-fog').onchange = () => ifRun(`interface fog ${$('#ifv-fog').value}${$('#ifv-fade').value !== 'background' ? ' fade ' + $('#ifv-fade').value : ''}`);
  $('#ifv-fade').onchange = $('#ifv-fog').onchange;
  $('#ifv-fogoff').onclick = () => ifRun('interface fog off');
  $('#ifv-depth').onchange = () => ifRun($('#ifv-depth').checked ? 'interface fog depth' : 'fog off depth');
  $('#ifv-ctx').onchange = () => ifRun(`interface context ${$('#ifv-ctx').value}`);
  const sidesCmd = () => ifRun($('#ifv-sides').checked ? `interface colors ${$('#ifv-c1').value} ${$('#ifv-c2').value}` : 'interface colors off');
  $('#ifv-sides').onchange = sidesCmd; $('#ifv-c1').onchange = () => { $('#ifv-sides').checked = true; sidesCmd(); }; $('#ifv-c2').onchange = $('#ifv-c1').onchange;
  // a label key ('B:256:ARG', 'B:256:ARG@NZ') as the command line names it (/B:256, /B:256@NZ)
  const ifSpecOf = key => { const [r, at] = String(key).split('@'), p = r.split(':'); return `/${p[0]}:${p[1]}${at ? '@' + at : ''}`; };
  const ifQuote = t => (t.includes('"') ? `'${t.replace(/'/g, '')}'` : `"${t}"`);
  function renderIfDetail() {
    const f = resolved() && resolved().interface, box = $('#ifdetail');
    box.hidden = !f || !page.spec.interface; if (box.hidden) return;
    const meta = page.ifList && page.ifList.interfaces.find(x => x.label === f.label) || f;
    $('#iftitle').textContent = f.label;
    $('#ifkv').innerHTML = `<span>Interface area</span><b>${meta.area} Å²</b><span>Solvation ΔG</span><b>${meta.dg ?? '–'} kcal/mol</b>
      <span>P-value</span><b>${meta.p_value ?? '–'}</b><span>Hydrogen bonds</span><b>${meta.n_hbonds}</b><span>Salt bridges</span><b>${meta.n_salt_bridges}</b>
      <span>Residues</span><b>${meta.n_res1} + ${meta.n_res2}</b>`;
    const fi = page.spec.interface, L = ifLabels(), on = !!fi.labels && L.on !== false;
    $('#ifres').checked = fi.residues !== false; $('#ifbonds').checked = fi.bonds !== false; $('#iflen').checked = fi.lengths !== false;
    $('#ifl-on').checked = on; $('#ifl-style').value = L.format; $('#ifl-which').value = L.which; $('#ifl-bsa').value = L.min_bsa;
    $('#ifl-sides').value = L.sides; $('#ifl-atoms').checked = !!L.atoms; $('#ifl-size').value = L.size;
    $('#ifl-color').value = L.color === 'chain' || L.color === 'side' ? L.color : 'one'; if (/^#/.test(L.color)) $('#ifl-col').value = hex6(L.color, '#222222');
    $('#ifl-bold').checked = !!L.bold; $('#ifl-box').checked = !!L.box; $('#ifl-lead').checked = L.leaders !== false;
    // (the rest: the interface's own display, or the colour fade of all but the interface - fade interface)
    const fd = page.spec.coloring && page.spec.coloring.fade && page.spec.coloring.fade.select === 'interface' ? page.spec.coloring.fade : null;
    $('#ifv-ctx').value = fi.context || (fd ? (fd.to === 'desaturate' ? 'grey' : 'fade') : 'keep'); $('#ifv-sides').checked = !!fi.side_colors;
    if (fi.side_colors) { $('#ifv-c1').value = hex6(fi.side_colors[0], '#4d8ff0'); $('#ifv-c2').value = hex6(fi.side_colors[1], '#f2b33d'); }
    { const P = SC.planesOf(page.spec.clip); if (P && P.front !== null && P.back !== null) $('#ifv-clip').value = +(P.back - P.front).toFixed(1); }
    if (page.spec.focus_fog) { $('#ifv-fog').value = page.spec.focus_fog.strength; $('#ifv-fade').value = page.spec.focus_fog.fade || 'background'; }
    $('#ifv-depth').checked = !!(page.spec.depth_fog && page.spec.depth_fog.unit === 'a');
    bondTable($('#ifbondt'), f.bonds, b => { const c = atomsCentre([b.t1, b.t2]); if (c) page.command(`view center ${c.map(v => +v.toFixed(2)).join(',')}`).catch(() => {}); });
    // the residues with their labels (shown ones: the text as drawn, editable here; the box: shown or hidden)
    const rows = (f.residues || []).slice().sort((a, b) => a.side - b.side || (b.bsa || 0) - (a.bsa || 0));
    const shown = new Map(IFL.items(f, L).filter(x => !x.atom).map(x => [x.key, x])), ed = L.edits || {};
    $('#ifrest').innerHTML = `<table><thead><tr><th>Side</th><th>Residue</th><th title="buried surface area">BSA Å²</th>${on ? '<th title="the label: its text (empty: as made); the box: shown">Label</th>' : ''}</tr></thead><tbody>${
      rows.map((x, k) => { const it = shown.get(x.key), e = ed[x.key] || {};
        return `<tr tabindex="0" class="click" data-r="${k}"><td>${x.side}</td><td>${esc(x.key.replace(/:/g, ' '))}</td><td>${x.bsa}</td>${on ? `<td class="iflab">${it
          ? `<input type="checkbox" data-show="${k}" ${e.hidden ? '' : 'checked'} aria-label="label shown"><input data-t="${k}" value="${esc(e.text != null ? e.text : '')}" placeholder="${esc(it.auto)}" spellcheck="false" style="max-width:96px" aria-label="label text">`
          : '<span class="muted">–</span>'}</td>` : ''}</tr>`; }).join('')}</tbody></table>`;
    $('#ifrest').querySelectorAll('tr[data-r]').forEach(tr => tr.onclick = e => {
      if (e.target.closest('.iflab')) return;
      page.command(`view ${page.spec.objects.length > 1 ? '#' + (f.object + 1) : ''}${ifSpecOf(rows[+tr.dataset.r].key)}`).catch(() => {});
    });
    $('#ifrest').querySelectorAll('input[data-t]').forEach(inp => {
      inp.onkeydown = e => { if (e.key === 'Enter') inp.blur(); if (e.key === 'Escape') { inp.value = (ed[rows[+inp.dataset.t].key] || {}).text || ''; inp.blur(); } e.stopPropagation(); };
      inp.onchange = () => ifRun(`interface label ${ifSpecOf(rows[+inp.dataset.t].key)} text ${ifQuote(inp.value.trim())}`);
    });
    $('#ifrest').querySelectorAll('input[data-show]').forEach(cb => cb.onchange = () => ifRun(`interface label ${ifSpecOf(rows[+cb.dataset.show].key)} ${cb.checked ? 'show' : 'hide'}`));
  }
  // labels in the view: a click edits one's text in place (Enter keeps it, Esc leaves it), a drag moves it (its offset
  // from its atom kept in the scene); both through the command line
  (function ifLabelPointer() {
    const vp = $('#vp'); let drag = null, editor = null;
    const local = e => { const c = S.viewer && S.viewer.gl && S.viewer.gl.canvas; const r = (c || vp).getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const over = e => (page.applied && page.spec.interface && S.ifLabelAt ? S.ifLabelAt(...local(e)) : null);
    vp.addEventListener('pointerdown', e => {
      if (e.button !== 0 || editor) return;
      const key = over(e); if (!key) return;
      const [x, y] = local(e), b = S.ifLabelBoxes.find(q => q.key === key); if (!b) return;
      e.stopPropagation(); e.preventDefault();
      drag = {key, id: e.pointerId, x0: x, y0: y, b, moved: false, dx: 0, dy: 0};
      try { vp.setPointerCapture(e.pointerId); } catch (er) { /* synthetic */ }
    }, true);
    vp.addEventListener('pointermove', e => {
      if (!drag) { if (page.applied && page.spec.interface && S.ifLabelBoxes.length) vp.classList.toggle('iflabhover', !!over(e)); return; }
      if (e.pointerId !== drag.id) return;
      e.stopPropagation();
      const [x, y] = local(e), b = drag.b;
      if (!drag.moved && Math.hypot(x - drag.x0, y - drag.y0) < 3) return;
      drag.moved = true;
      drag.dx = Math.round(b.x + b.w / 2 + x - drag.x0 - b.ax); drag.dy = Math.round(b.y + b.h / 2 + y - drag.y0 - b.ay);
      S.ifLabelMove({key: drag.key, dx: drag.dx, dy: drag.dy});
    }, true);
    const up = e => {
      if (!drag || e.pointerId !== drag.id) return;
      e.stopPropagation();
      const d = drag; drag = null;
      if (d.moved) ifRun(`interface label ${ifSpecOf(d.key)} offset ${d.dx},${d.dy}`).then(() => S.ifLabelMove(null));
      else edit(d.key, d.b);
    };
    vp.addEventListener('pointerup', up, true); vp.addEventListener('pointercancel', up, true);
    vp.addEventListener('dblclick', e => { if (over(e) || editor) e.stopPropagation(); }, true);
    function edit(key, b) {
      const c = S.viewer && S.viewer.gl && S.viewer.gl.canvas; if (!c) return;
      const host = c.parentElement, L = ifLabels(), e0 = (L.edits || {})[key] || {};
      const it = IFL.items(resolved().interface, L).find(x => x.key === key);
      editor = document.createElement('input'); editor.className = 'iflabedit'; editor.spellcheck = false;
      editor.value = it ? it.text : ''; editor.placeholder = it ? it.auto : '';
      editor.style.cssText = `position:absolute;left:${b.x - 2}px;top:${b.y - 2}px;width:${Math.max(70, b.w + 30)}px;height:${b.h + 4}px;z-index:5;font:600 13px system-ui,sans-serif`;
      host.appendChild(editor); editor.focus(); editor.select();
      let done = false;
      const finish = keep => {
        if (done) return; done = true;
        const v = editor.value.trim(); editor.remove(); editor = null;
        if (keep && v !== (e0.text != null ? e0.text : (it ? it.auto : ''))) ifRun(`interface label ${ifSpecOf(key)} text ${ifQuote(v === (it && it.auto) ? '' : v)}`);
      };
      editor.onkeydown = ev => { ev.stopPropagation(); if (ev.key === 'Enter') finish(true); else if (ev.key === 'Escape') finish(false); };
      editor.onblur = () => finish(true);
    }
  })();
  Object.assign(page, {renderAnn, labelLine, setTool, residueText, renderIfModels, ifRun, renderIfDetail});
  Object.defineProperties(page, {
    pickN: {get: () => pickN, set: v_ => { pickN = v_; }},
  });
};
