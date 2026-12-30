// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Studio page, part 2 of studio.js: opening things (pageOpen(page), run by studio.js) - the project's sources, objects
// added, entries fetched, EMDB lists, files picked or dropped, attribute files and alignments.
window.CelerisStudioParts = window.CelerisStudioParts || {};      // the page's parts while they load (studio.js: the list)
window.CelerisStudioParts.pageOpen = function (page) {
  'use strict';
  const {withProject, hdr, $, esc, SCR, projectReady, api, status, toast, busyOn, busyOff, themeBg, S, change,
    qw} = page;
  // ---------------------------------------------------------------- the project (or the Studio's own)
  async function loadSources() {
    page.sources = await api('/api/project/studio/sources');
    $('#proj').innerHTML = page.sources.own ? '<b>Studio files</b> <span class="muted">(no project)</span>' : `<b>${esc(page.sources.name)}</b>`;
    $('#proj').title = page.sources.own ? `Files and entries are kept in ${page.sources.root}` : page.sources.root;
    $('#home').href = withProject('/project');
    const opt = (v, t) => `<option value="${esc(v)}">${esc(t)}</option>`;
    const groups = [
      ['Model jobs', page.sources.models.map(j => opt('mjob:' + j.job, `${j.name} (${j.type})`))],
      ['Map jobs', page.sources.maps.map(j => opt('vjob:' + j.job, `${j.name} (${j.type})`))],
      ['Placed molecules', (page.sources.placements || []).map(j => opt('pjob:' + j.job, `${j.name}${j.label ? '' : ' (Place molecules)'}`))],
      ['Model files', page.sources.model_files.map(f => opt('mpath:' + f.path, f.path))],
      ['Map files', page.sources.map_files.map(f => opt('vpath:' + f.path, f.path))],
    ].filter(g => g[1].length);
    $('#src').innerHTML = groups.map(([g, o]) => `<optgroup label="${g}">${o.join('')}</optgroup>`).join('');
    $('#fromprj').hidden = !groups.length;
    $('#fetch').disabled = !!page.sources.view_only; $('#scsave').disabled = !!page.sources.view_only;
    page.renderScenes(); page.renderSettings();
  }
  // a file opened by its path is named by its file name (before, its name in the scene was empty)
  const fileName = p => String(p).split(/[\\/]/).pop();
  function objectOf(v) {
    const [k, ...rest] = String(v).split(':'), x = rest.join(':');
    if (k === 'mjob') return {model: {job: x}};
    if (k === 'vjob') return {map: {job: x}};
    if (k === 'mpath') return {model: {path: x}, name: fileName(x)};
    if (k === 'vpath') return {map: {path: x}, name: fileName(x)};
    if (k === 'pjob') return placementObject(x);
    return null;
  }
  // a placement as a new object: the illustration's colours and the scene drawn as its molecules (no tomogram greys)
  const placementObject = job => ({placement: {job: String(job)}, palette: 'cellular'});
  async function add(objs) {
    const first = !page.spec.objects.some(o => o.type === 'model') && [].concat(objs).some(o => o.model);
    await change(sp => {
      if (!sp.objects.length) {                     // a new scene: its preset (blank: Crisp), the page's background
        sp.render_mode = sp.render_mode || 'soft_outline';
        sp.colors = Object.assign({bg: themeBg()}, sp.colors || {});
        if ([].concat(objs).some(o => o.placement)) { sp.render_mode = 'cellular'; delete sp.colors; }   // (placed molecules: a cellular landscape's look, its own white)
      }
      for (const o of [].concat(objs)) {
        // a second map: drawn as a mesh over the first in a scene with a model (studioscene overlays), else hidden at first
        if (o.map && sp.objects.some(e => e.type === 'map' && e.visible !== false)) {
          if (sp.objects.some(e => e.type === 'model' || e.model)) o.surface = o.surface || 'mesh'; else o.visible = o.visible ?? false;
        }
        if (o.map && !o.surface && sp.objects.some(e => e.type === 'model' || e.model)) o.surface = 'transparent';   // (the model inside it seen)
        sp.objects.push(o);
      }
    }, 'open');
    page.selObj = page.spec.objects.length - 1;
    page.renderObjects();
    if (first) await startupRun();
  }
  // the user's startup script (studioscript.js startup; studio_startup.cxc in the Celeris folder): run when a scene
  // gets its first model - a default look for every structure; its lines logged as a script's, an error said and left
  let startupInfo = null;
  async function startupRun() {
    if (!SCR) return;
    try { startupInfo = await api('/api/project/studio/startup'); } catch (e) { startupInfo = null; return; }
    page.renderScenes();
    if (!startupInfo.on) return;
    const sc = SCR.parse(startupInfo.text || '', 'startup');
    if (!sc.lines.length) return;
    page.logLine(`startup script (${startupInfo.path}): ${sc.lines.length} command${sc.lines.length === 1 ? '' : 's'} - startup off turns it off`, 'ok');
    try { await SCR.runScript(sc, line => page.command(line, {script: true}), {key: 'startup'}); }
    catch (e) { page.logLine(e.message, 'bad'); status(e.message, true); }
  }
  // the project's job or file: the command that opens it (open job:31 model, open job:12 map, open job:40, open models/x.cif)
  function openLine(v) {
    const [k, ...rest] = String(v).split(':'), x = rest.join(':');
    if (k === 'mjob') return `open job:${x} model`;
    if (k === 'vjob') return `open job:${x} map`;
    if (k === 'pjob') return `open job:${x}`;
    if ((k === 'mpath' && /\.(cif|mmcif|pdb|ent)$/i.test(x)) || (k === 'vpath' && /\.(mrc|map|ccp4)$/i.test(x))) return `open ${qw(x)}`;
    return null;
  }
  $('#add').onclick = () => { const v = $('#src').value, line = openLine(v), o = objectOf(v); if (line) page.command(line).catch(() => {}); else if (o) add(o); };
  const isEmdb = id => /^EMD-?\d{3,6}$/i.test(id) || /^\d{3}$|^\d{5,6}$/.test(id);
  const isEntry = id => isEmdb(id) || /^[0-9][A-Za-z0-9]{3}$/.test(id) || /^pdb_[A-Za-z0-9]{8}$/i.test(id) || /^AF-/i.test(id);
  // emdbFile: which of an EMDB entry's maps (primary, half1, half2, additionalN, maskN: studio.emdb_file_key)
  async function fetchEntry(id, withMap, assembly = '', emdbFile = '') {
    const emdb = isEmdb(id);
    busyOn(`Downloading ${id}${emdbFile && emdbFile !== 'primary' ? ' ' + emdbFile : ''}…`); status(`downloading ${id}…`);
    try {
      const d = await api('/api/project/studio/fetch', emdb ? Object.assign({emdb: id.toUpperCase().replace(/^EMD-?/, '')}, emdbFile ? {emdb_file: emdbFile} : {}) : Object.assign({pdb: id, with_map: withMap}, assembly ? {assembly} : {}));
      // (the Add list gains the files: refreshed beside the first picture, not before it - a project's list of jobs and
      // files is read again for it)
      loadSources().catch(() => {});
      if (d.notes && d.notes.length) status(d.notes.join(' · '));
      return d.objects;
    } catch (e) {
      const m = String(e.message).replace(new RegExp('^' + id.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ':\\s*', 'i'), '');
      throw new Error(`Could not download ${id}: ${m}`);
    } finally { busyOff(); }
  }
  // an entry id or a project path -> objects added (the command line's open, ?load=, the Fetch box)
  // flag: 'map' - an entry with its map, a job's map; 'model' - a job's model (open 7A4M map, open job:31 model)
  // extra: {assembly} - the model drawn as that biological assembly (open 1STM assembly 1)
  async function open(x, flag = null, extra = {}) {
    x = String(x).trim();
    const withMap = flag === 'map' || flag === true, asm = (extra && extra.assembly) || '';
    if (isEntry(x) && extra && extra.files && extra.files.length) {      // (an EMDB entry's chosen maps: open EMD-7770 map half1 half2)
      if (!isEmdb(x)) throw new Error(`${x}: half maps, additional maps and masks are an EMDB entry's (open EMD-7770 map half1)`);
      const objs = [];
      for (const f of extra.files) objs.push(...await fetchEntry(x, false, '', f));
      await add(objs);
      return `opened ${objs.map(o => o.name || x).join(', ')}`;
    }
    if (isEntry(x)) {
      if (asm && isEmdb(x)) throw new Error(`${x}: a map has no biological assemblies`);
      const o = await fetchEntry(x, withMap, asm); await add(o);
      // (with its map only when one came: an entry without an EMDB map opens its model alone - the server's note says why)
      const gotMap = o.some(e => e && e.map);
      return `opened ${x}${withMap ? (gotMap ? ' with its map' : ' without a map') : ''}${asm ? (o.some(e => e.assembly) ? ` as assembly ${asm}` : ` (RCSB's assembly ${asm} file)`) : ''}`;
    }
    if (/\.(mrc|map|ccp4)$/i.test(x)) { if (asm) throw new Error(`${x}: a map has no biological assemblies`); await add({map: {path: x}, name: fileName(x)}); return `opened ${x}`; }
    if (/\.(cif|mmcif|pdb|ent)$/i.test(x)) { await add(Object.assign({model: {path: x}, name: fileName(x)}, asm ? {assembly: asm} : {})); return `opened ${x}${asm ? ' as assembly ' + asm : ''}`; }
    if (asm) throw new Error(`${x}: assembly N goes with a PDB entry or a model file (open 1STM assembly 1)`);
    const jm = /^job:?\s*(\d+)$/i.exec(x);
    if (jm) {                                       // job:31 - a finished job of the project: its placed molecules, model or map
      const id = +jm[1], pl = (page.sources.placements || []).some(j => j.job === id), m = page.sources.models.some(j => j.job === id), v = page.sources.maps.some(j => j.job === id);
      if (pl && !flag) { await add(placementObject(id)); return `opened job ${id} (placed molecules)`; }
      if (flag === 'map' && v) { await add({map: {job: String(id)}}); return `opened job ${id}'s map`; }
      if (flag === 'model' && m) { await add({model: {job: String(id)}}); return `opened job ${id}'s model`; }
      if (flag) throw new Error(`job ${id}: no ${flag}`);
      if (m || v) { await add(m ? {model: {job: String(id)}} : {map: {job: String(id)}}); return `opened job ${id}`; }
      throw new Error(`job ${id}: not a finished job with placed molecules, a model or a map`);
    }
    if (/\.(fasta|fa|faa|a3m|sto|stockholm|aln)$/i.test(x)) {
      await projectReady;
      const r = await fetch(withProject('/api/project/file?path=' + encodeURIComponent(x)), {headers: hdr()});
      if (!r.ok) throw new Error(`no file ${x} in the project`);
      return addAlignment(x.split('/').pop(), await r.text());
    }
    throw new Error(`${x}: not a PDB / AlphaFold DB / EMDB id or a model, map or alignment file`);
  }
  // an EMDB id typed: the entry's maps listed (primary, half maps, additional maps, masks with their sizes; the EMDB's
  // archive - studio.emdb_listing), the ones ticked fetched - open EMD-N, or open EMD-N map half1 half2 ...
  let emdbList = null, emdbAsk = 0;
  const KIND_NAME = {primary: 'Primary map', half: 'Half map', additional: 'Additional map', mask: 'Mask'};
  const mb = b => b == null ? '' : b >= 1e9 ? (b / 1e9).toFixed(1) + ' GB' : b >= 1e6 ? Math.round(b / 1e6) + ' MB' : Math.max(1, Math.round(b / 1e3)) + ' kB';
  function emdbBox() {
    const box = $('#femdb'), L = emdbList;
    box.hidden = !L; $('#fmaprow').hidden = !!L || isEmdb($('#fid').value.trim());
    if (!L) return;
    if (L.loading || L.error) { box.innerHTML = `<div class="note">${L.loading ? `Listing EMD-${esc(L.id)}'s maps…` : esc(L.error)}</div>`; return; }
    box.innerHTML = `<div class="note">EMD-${esc(L.id)}${L.title ? ': ' + esc(L.title) : ''} - the maps to download</div>` + L.files.map(f =>
      `<label class="emf" title="${esc(f.name)}${f.unpacked ? ' · ' + mb(f.unpacked) + ' unpacked' : ''}"><input type="checkbox" data-k="${esc(f.key)}" ${L.pick.has(f.key) ? 'checked' : ''}>
        <span>${KIND_NAME[f.kind] || f.kind}${f.kind === 'primary' ? '' : ' ' + f.n}</span><span class="muted">${mb(f.bytes)}</span><span class="emd">${esc(f.label || '')}</span></label>`).join('');
    box.querySelectorAll('[data-k]').forEach(c => c.onchange = () => { if (c.checked) L.pick.add(c.dataset.k); else L.pick.delete(c.dataset.k); });
  }
  async function emdbListFor(id) {
    const n = ++emdbAsk, e = id.toUpperCase().replace(/^EMD-?/, '');
    emdbList = {id: e, loading: true, pick: new Set(['primary'])}; emdbBox();
    try {
      const d = await api('/api/project/studio/emdb_files', {emdb: e});
      if (n !== emdbAsk) return;
      emdbList = {id: e, title: d.title || '', files: d.files || [], pick: new Set(['primary'])};
    } catch (er) { if (n !== emdbAsk) return; emdbList = {id: e, error: `EMD-${e}: ${er.message}`, pick: new Set(['primary'])}; }
    emdbBox();
  }
  let fidT = null;
  $('#fid').oninput = () => {
    clearTimeout(fidT);
    const id = $('#fid').value.trim();
    if (!isEmdb(id)) { emdbAsk++; emdbList = null; emdbBox(); return; }
    if (emdbList && emdbList.id === id.toUpperCase().replace(/^EMD-?/, '')) return;
    $('#fmaprow').hidden = true;
    fidT = setTimeout(() => emdbListFor(id), 450);
  };
  $('#fetch').onclick = async () => {
    const id = $('#fid').value.trim(); if (!id) return;
    const L = emdbList && isEmdb(id) && emdbList.id === id.toUpperCase().replace(/^EMD-?/, '') && emdbList.files ? emdbList : null;
    const keys = L ? L.files.map(f => f.key).filter(k => L.pick.has(k)) : ['primary'];
    if (L && !keys.length) { status('Tick the maps to download.', true); return; }
    // (the primary map alone: open EMD-N as before; others: open EMD-N map half1 additional 1 ...)
    const what = keys.length === 1 && keys[0] === 'primary' ? '' : ' map ' + keys.map(k => k.replace(/^(additional|mask)(\d+)$/, '$1 $2')).join(' ');
    $('#fetch').disabled = true;
    try { await page.command(`open ${qw(id)}${isEmdb(id) ? what : $('#fmap').checked ? ' map' : ''}`); $('#fid').value = ''; emdbAsk++; emdbList = null; emdbBox(); } catch (e) { status(e.message, true); toast(e.message); }
    $('#fetch').disabled = !!(page.sources && page.sources.view_only);
  };
  $('#fid').onkeydown = e => { if (e.key === 'Enter') { clearTimeout(fidT); $('#fetch').click(); } };

  // ---------------------------------------------------------------- files: picker and drag and drop
  const ALN = /\.(fasta|fa|faa|a3m|sto|stockholm|aln)$/i, ATTR = /\.(csv|tsv|defattr)$/i;
  async function openFiles(list) {
    for (const f of list) {
      try {
        if (ALN.test(f.name)) { status(await addAlignment(f.name, await f.text())); continue; }
        if (SCR && SCR.SCRIPT.test(f.name)) { status(await runDropped(f)); continue; }
        if (ATTR.test(f.name)) { status(await loadAttr(f, page.spec.objects[page.selObj] && page.spec.objects[page.selObj].type === 'model' ? page.selObj : null)); continue; }
        if (!/\.(cif|mmcif|pdb|ent|mrc|map|ccp4)$/i.test(f.name)) throw new Error(`${f.name}: not a model (.cif, .pdb), map (.mrc, .map), alignment (.fasta, .a3m, .sto) or command script (.cxc, .txt) file`);
        busyOn(`Reading ${f.name}…`);
        try {
          await projectReady;
          const r = await fetch(withProject('/api/project/studio/upload?name=' + encodeURIComponent(f.name)), {method: 'POST', headers: hdr(), body: f});
          if (!r.ok) { let t = await r.text(); try { t = JSON.parse(t).detail || t; } catch (e) { /* text */ } throw new Error(`${f.name}: ${typeof t === 'string' ? t : JSON.stringify(t)}`); }
          const d = await r.json();
          await loadSources();
          // (uploaded into the project: the command that opens it from there)
          if (/\.(cif|mmcif|pdb|ent|mrc|map|ccp4)$/i.test(d.path)) await page.command(`open ${qw(d.path)}`);
          else await add(d.kind === 'map' ? {map: {path: d.path}, name: fileName(d.path)} : {model: {path: d.path}, name: fileName(d.path)});
          if (d.renamed) status(`${f.name}: another file of that name is in the project, so this one was saved as ${d.path.split('/').pop()}.`);
        } finally { busyOff(); }
      } catch (e) { status(e.message, true); toast(e.message); }
    }
  }
  // a command script dropped or picked (.cxc, .txt): read here, not uploaded; its lines run as a script's (each logged)
  async function runDropped(f) {
    if (f.size > SCR.MAX_BYTES) throw new Error(`${f.name}: larger than ${SCR.MAX_BYTES / 1024} kB - a script is a short text`);
    const sc = SCR.parse(await f.text(), f.name);
    page.logLine(`script ${f.name} (a file of this computer): ${sc.lines.length} command${sc.lines.length === 1 ? '' : 's'}`, 'ok');
    const r = await SCR.runScript(sc, line => page.command(line, {script: true}), {key: 'drop:' + f.name});
    return `${f.name}: ${r.ran} command${r.ran === 1 ? '' : 's'} run`;
  }
  $('#pick').onclick = () => $('#files').click();
  $('#pick').onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('#files').click(); } };
  $('#files').onchange = e => { const l = [...e.target.files]; e.target.value = ''; openFiles(l); };
  let dragN = 0;
  window.addEventListener('dragenter', e => { if ([...(e.dataTransfer?.types || [])].includes('Files')) { dragN++; $('#dropzone').hidden = false; e.preventDefault(); } });
  window.addEventListener('dragover', e => { if ([...(e.dataTransfer?.types || [])].includes('Files')) e.preventDefault(); });
  window.addEventListener('dragleave', () => { dragN = Math.max(0, dragN - 1); if (!dragN) $('#dropzone').hidden = true; });
  window.addEventListener('drop', e => { e.preventDefault(); dragN = 0; $('#dropzone').hidden = true; if (e.dataTransfer && e.dataTransfer.files.length) openFiles([...e.dataTransfer.files]); });

  // ---------------------------------------------------------------- attribute files (studio_attr.parse; studioattr.js)
  // the file read on the server into rows kept in the scene (spec attributes: saved with it); k: the model it is for
  // (null: each row's own model, else every model) - that model is then coloured by it
  async function loadAttr(f, k) {
    const text = await f.text();
    const r = await api('/api/project/studio/attribute/parse', {text, filename: f.name});
    const msg = await change(sp => {
      sp.attributes = (sp.attributes || []).filter(a => a.name !== r.name).concat([{name: r.name, object: k, rows: r.rows, file: f.name}]);
      if (k != null && sp.objects[k]) { const o = sp.objects[k]; o.color_by = 'attribute'; o.attribute = r.name; delete o.palette; delete o.color_range; }
      return `attribute ${r.name}: ${r.rows.length} residues from ${f.name}` + (k != null ? `, #${k + 1} coloured by it` : ' (color byattribute ' + r.name + ')');
    }, 'attribute');
    return [msg].concat(r.notes || []).join(' · ');
  }

  // ---------------------------------------------------------------- alignments (conservation)
  // name: the alignment's name (a file name's extension dropped); filename: the file it came from (its extension gives
  // the format; the name itself when not given), format: fasta | a3m | stockholm when the user chose one
  async function addAlignment(name, text, objIndex = null, {filename = null, format = ''} = {}) {
    const nm = String(name).replace(/\.(fasta|fa|faa|fas|a3m|sto|stockholm|stk|aln|clustal|clw|txt)$/i, '').replace(/[^\w .-]/g, '_').slice(0, 80) || 'alignment';
    const d = await api('/api/project/studio/alignment/save', {name: nm, text, filename: filename ?? String(name), format});
    S.invalidate();                                  // (the same name with new contents: conservation resolved again)
    await loadSources();
    const k = objIndex ?? (page.spec.objects[page.selObj] && page.spec.objects[page.selObj].type === 'model' ? page.selObj : page.spec.objects.findIndex(o => o.type === 'model'));
    if (k >= 0) await page.command(`set #${k + 1} alignment ${qw(d.name)}`);      // (the log shows it)
    return `alignment ${d.name} (${String(d.format).toUpperCase()}): ${d.sequences} sequences, ${d.columns} columns (first: ${d.reference}, ${d.reference_length} residues)` + (k >= 0 ? `; #${k + 1} coloured by conservation` : '');
  }
  function alignmentDialog(k) {
    let file = '';                                   // (the chosen file's own name: its extension gives the format)
    $('#alnerr').textContent = ''; $('#alntext').value = ''; $('#alnfile').value = ''; $('#alnname').value = ''; $('#alnfmt').value = '';
    $('#alnm').hidden = false; $('#alnname').focus();
    $('#alnfile').onchange = async e => {
      const f = e.target.files[0]; if (!f) return;
      $('#alntext').value = await f.text(); file = f.name;
      if (!$('#alnname').value) $('#alnname').value = f.name.replace(/\.[^.]+$/, '');
      // the file's format shown and kept (an edit of the text keeps it; the user may choose another)
      const ext = (f.name.match(/\.[^.]+$/) || [''])[0].toLowerCase();
      const fmt = {'.a3m': 'a3m', '.fasta': 'fasta', '.fa': 'fasta', '.faa': 'fasta', '.fas': 'fasta', '.aln': 'fasta', '.sto': 'stockholm', '.stockholm': 'stockholm', '.stk': 'stockholm', '.clustal': 'clustal', '.clw': 'clustal'}[ext];
      $('#alnfmt').value = fmt || '';                // (an extension that says nothing: back to automatic, never the last file's)
    };
    $('#alncancel').onclick = () => { $('#alnm').hidden = true; };
    $('#alnsave').onclick = async () => {
      try { status(await addAlignment($('#alnname').value.trim() || 'alignment', $('#alntext').value, k, {filename: file, format: $('#alnfmt').value})); $('#alnm').hidden = true; }
      catch (e) { $('#alnerr').textContent = e.message; }
    };
  }

  Object.assign(page, {loadSources, placementObject, add, isEmdb, isEntry, fetchEntry, open, loadAttr,
    alignmentDialog});
  Object.defineProperties(page, {
    startupInfo: {get: () => startupInfo, set: v_ => { startupInfo = v_; }},
  });
};
