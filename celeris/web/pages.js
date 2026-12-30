// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// job pages of their own (dash.js renderStage): Import (the session's movies) and Extract (the particles)
'use strict';
const kpiHtml = k => k.map(([v, c]) => `<div class="num"><div class="v">${v}</div><div class="c">${esc(c)}</div></div>`).join('');
const when = t => t ? new Date(t * 1000).toLocaleString(undefined, {year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'}) : '–';
const bytes = b => b >= 1e12 ? (b / 1e12).toFixed(2) + ' TB' : b >= 1e9 ? (b / 1e9).toFixed(1) + ' GB' : (b / 1e6).toFixed(0) + ' MB';

// Import: how many movies, what they are, when they were recorded
async function stageImport(st, j) {
  st.className = 'stage';
  st.innerHTML = '<div class="launch">reading the movies…</div>';
  let d;
  try { d = await api('/api/project/jobview?job=' + encodeURIComponent(j.name)); } catch (e) { st.innerHTML = `<div class="launch err">${esc(e.message)}</div>`; return; }
  if (current !== j.name) return;
  const h = d.header || {};
  const fmts = Object.entries(d.formats || {}).map(([k, n]) => `${k.replace('.', '').toUpperCase()}${Object.keys(d.formats).length > 1 ? ' ' + n : ''}`).join(', ');
  const k = [[d.movies.toLocaleString(), 'movies'], [bytes(d.bytes), fmts + ' files']];
  if (h.frames) k.push([h.frames, h.frames > 1 ? 'frames per movie' : 'frame per file (micrographs)']);
  if (h.nx) k.push([`${h.nx} × ${h.ny}`, 'pixels per frame']);
  if (h.apix) k.push([h.apix + ' Å', 'pixel size in the header']);
  // a collection's pace only when the files span minutes: copied / downloaded movies were all written at once
  // ("0 min from first to last file", "100000 movies per hour")
  if (d.hours >= 0.05) k.push([d.hours >= 1 ? d.hours.toFixed(1) + ' h' : Math.round(d.hours * 60) + ' min', 'from first to last file']);
  if (d.per_hour && d.hours >= 0.05) k.push([Math.round(d.per_hour).toLocaleString(), 'movies per hour']);
  setKpis(k.map(([v, c], i) => ({v: esc(v), c, lead: i === 0})), st);
  st.innerHTML = `${$('#kpis') ? '' : `<div class="kstrip local" style="--n:${k.length}">${kpiCells(k.map(([v, c]) => ({v: esc(v), c})))}</div>`}<div class="hero imhero">
      <div class="panel imtl"><div id="imtl" class="plotbox"></div></div>
      <div class="panel"><h3>The movies</h3><table class="mpt">
          <tr><td>Folder</td><td class="wrapt">${esc(d.root)}</td></tr>
          <tr><td>First movie</td><td class="wrapt">${esc(d.first || '–')}</td></tr>
          ${h.dtype ? `<tr><td>Data type</td><td>${esc(h.dtype)}${h.compression && h.compression !== 'NONE' ? ', ' + esc(h.compression) : ''}</td></tr>` : ''}
          ${h.mode != null ? `<tr><td>MRC mode</td><td>${h.mode}</td></tr>` : ''}
          <tr><td>First file written</td><td>${when(d.recorded_from)}</td></tr>
          <tr><td>Last file written</td><td>${when(d.recorded_to)}</td></tr>
          ${d.median_interval_s && d.hours >= 0.05 ? `<tr><td>Typical interval</td><td>${d.median_interval_s.toFixed(0)} s per movie</td></tr>` : ''}
          <tr><td>Imported</td><td>${when(d.created)}</td></tr>
          ${d.particles_from ? `<tr><td>Made by</td><td class="wrapt">an import of particles (${esc(d.particles_from)}): the micrographs are registered by path${d.missing ? `, ${d.missing.toLocaleString()} not on this machine (not needed: the particles' images are)` : ''}</td></tr>`
            : d.missing ? `<tr><td>Missing now</td><td class="err">${d.missing} files no longer found</td></tr>` : ''}
        </table>
        ${(d.pauses || []).length ? `<h4>Pauses (longer than 10 intervals)</h4><table class="mpt">${d.pauses.slice(0, 12).map(p => `<tr><td>after movie ${p.after}</td><td>${p.minutes} min</td></tr>`).join('')}</table>` : ''}
        ${(d.folders || []).length > 1 ? `<h4>Sub-folders (${d.folders.length})</h4><div style="max-height:14rem;overflow-y:auto"><table class="mpt">${d.folders.map(f => `<tr><td>${esc(f.name)}</td><td>${f.n}</td></tr>`).join('')}</table></div>` : ''}
        ${(d.skipped || []).length ? `<h4>Left out (truncated or unreadable)</h4><div class="muted" style="font-size:12.5px;max-height:8rem;overflow-y:auto">${d.skipped.map(esc).join(', ')}</div>` : ''}
        </div></div>${beamTiltCard(d.beam_tilt)}`;
  btControls(st, j);
  // beam-tilt groups (beamtilt.py): the figure (beam-shift positions by group) beside the groups
  const btFig = (j.files || []).find(f => /exposure_groups\.png$/.test(f.path) && !/\.(light|dark)\.png$/.test(f.path));
  if (btFig && $('#imbt')) drawFigure($('#imbt'), btFig, j, {minFont: 11});     // (a matplotlib figure's 7-8 pt text read 6-7 px in this card)
  if (!d.times || d.times.length < 2) return;
  const P = await CelerisPlots.plotly(), T = THEME();
  if (!$('#imtl')) return;
  const x = d.times.map(t => new Date(t * 1000)), y = d.times.map((_, i) => i * d.times_step + 1);
  P.react($('#imtl'), [{type: 'scatter', mode: 'lines', x, y, line: {color: css('--s1'), width: 2, shape: 'hv'}, hovertemplate: '%{x}<br>movie %{y}<extra></extra>'}],
    plotLayout(T, '<b>Movies over time</b> · ' + (d.hours >= 0.05 ? 'file times (when written: recorded, or copied)' : 'all written within a few minutes: copied, so no collection pace'), {height: Math.max(300, Math.min(440, parseInt(getComputedStyle($('#main')).getPropertyValue('--hero-h')) - 40 || 420)), showlegend: false,
      xaxis: {type: 'date', title: {text: ''}}, yaxis: {title: {text: 'movies'}}}), {displaylogo: false, responsive: true});
}

// the Import page's beam-tilt groups: how they were made, movies per group (and a RELION star's beam tilt), the figure
const BT_METHOD = {epu_name: 'EPU file names (third number of FoilHole_…_Data_…_…)', beam_shift: 'beam shifts in the .xml / .mdoc files, clustered',
  relion: 'a RELION .star file', none: 'one group'};
function btForm(again) {
  return `<div class="btform" style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-top:8px;font-size:12.5px">
    <span class="muted">${again ? 'Make them again from' : 'Make them from'}</span>
    <select id="btm"><option value="auto">Automatic</option><option value="epu_name">EPU file names</option>
      <option value="beam_shift">Beam shifts (.xml / .mdoc)</option><option value="relion">A RELION .star</option><option value="none">One group</option></select>
    <input id="btn" type="number" min="0" max="64" value="0" title="beam shifts: number of groups (0 = the smallest number of tight clusters)" style="width:4.5em;display:none">
    <input id="bts" type="text" placeholder="/path/to/particles.star (optics groups)" style="flex:1;min-width:14em;display:none">
    <button id="btgo">${again ? 'Make again' : 'Assign groups'}</button><span id="btmsg" class="muted"></span></div>`;
}
function btControls(st, j) {
  const m = st.querySelector('#btm');
  if (!m) return;
  const sync = () => { st.querySelector('#btn').style.display = m.value === 'beam_shift' ? '' : 'none'; st.querySelector('#bts').style.display = m.value === 'relion' ? '' : 'none'; };
  m.onchange = sync; sync();
  st.querySelector('#btgo').onclick = async () => {
    const msg = st.querySelector('#btmsg'); msg.textContent = 'reading the movies…'; msg.classList.remove('err');
    try {
      const r = await api('/api/project/beamtiltgroups', {job: j.name, method: m.value, n_groups: +st.querySelector('#btn').value || 0, optics_star: st.querySelector('#bts').value.trim()});
      msg.textContent = `${r.beam_tilt_groups} group(s)`; await load(); showJob(j.name, false);
    } catch (e) { msg.textContent = String(e.message || e); msg.classList.add('err'); }
  };
}
function beamTiltCard(b) {
  if (!b || !(b.groups || []).length) return `<div class="hero imhero nofig" style="margin-top:12px"><div class="panel" style="grid-column:1/-1"><h3>Beam-tilt groups</h3>
    <div class="muted" style="font-size:12.5px">None for these movies (an Import made before groups existed, or one group). CTF refinement reads EPU file names by itself when it can; groups made here also go into exports as optics groups.</div>${btForm(false)}</div></div>`;
  const tilt = b.groups.some(g => g.tilt_mrad);
  const rows = b.groups.map((g, i) => `<tr><td>${i + 1}</td><td>${esc(g.name)}</td><td>${g.movies.toLocaleString()}</td>${tilt ? `<td>${g.tilt_mrad ? g.tilt_mrad.map(v => v == null ? '–' : (+v).toFixed(3)).join(', ') : '–'}</td>` : ''}</tr>`).join('');
  // the form above the list of groups (under up to 18rem of them it ended below a 1920 x 1080 window)
  return `<div class="hero imhero" style="margin-top:12px">
    <div class="panel"><div id="imbt" class="plotbox"><div class="muted">no figure</div></div></div>
    <div class="panel"><h3>Beam-tilt groups (${b.groups.length})</h3>
      <div class="muted" style="font-size:12.5px;margin-bottom:6px">From ${esc(BT_METHOD[b.method] || b.method)}${b.source ? ': ' + esc(b.source) : ''}${b.requested === 'auto' ? ' (automatic)' : ''}. CTF refinement fits beam tilt per group; exports write them as optics groups.${b.unmatched ? ` ${b.unmatched} movies not in the file: group “unmatched”.` : ''}</div>
      ${btForm(true)}
      <div style="max-height:18rem;overflow-y:auto;margin-top:8px"><table class="bxt"><thead><tr><th>Group</th><th>Name</th><th>Movies</th>${tilt ? '<th title="rlnBeamTiltX, Y of the RELION file">Beam tilt (mrad, RELION)</th>' : ''}</tr></thead><tbody>${rows}</tbody></table></div></div></div>`;
}

// ExportParticles (exportjob.py): what was written and, per program, the exact steps to import it
function stageExportParticles(st, j) {
  st.className = 'stage';
  const s = j.summary || {}, ins = s.import_steps || {}, F = s.files || {};
  const cmd = c => `<div class="xcmd"><pre>${esc(c)}</pre></div>`;
  const prog = (k, title) => !ins[k] ? '' : `<div class="panel"><h3>${title}</h3>
    <div class="muted" style="font-size:12.5px">Run from: ${esc(ins[k].where || 'cryoSPARC (the paths below are on this file system)')}</div>
    <ol class="xsteps">${ins[k].steps.map(x => `<li>${esc(x)}</li>`).join('')}</ol>
    ${(ins[k].commands || []).map(cmd).join('')}</div>`;
  const row = (a, b) => `<tr><td>${a}</td><td class="wrapt">${b}</td></tr>`;
  st.innerHTML = `<div class="hero numhero nofig">
    <div class="panel numcard" style="grid-column:1/-1"><h3>What was written</h3>
    <table class="mpt">
      ${row('Folder', `<span class="xfile">${esc(s.folder || '')}</span>`)}
      ${Object.entries(F).map(([k, v]) => row({relion: 'RELION', cryosparc: 'cryoSPARC', cryosparc_cs: 'cryoSPARC .cs', cryosparc_group: 'cryoSPARC group'}[k] || esc(k), `<span class="xfile">${esc(v)}</span>`)).join('')}
      ${row('Image files', esc(s.stacks || ''))}
      ${row('Images from', esc(s.images_of || ''))}
      ${row('Poses', s.poses === '3d' ? `3D${s.half_sets ? ', with half sets' : ''}` : s.poses === '2d' ? '2D' : 'none')}
      ${s.classes ? row('Classes', esc(s.classes)) : ''}
      ${s.optics === undefined ? '' : row('Fitted optics', s.optics === 'none' ? 'none to write'
        : [F.relion ? `RELION: ${s.relion_optics === 'corrected' ? 'corrected images' : 'optics table'}` : '',
           F.cryosparc ? 'cryoSPARC: corrected images' : ''].filter(Boolean).join('; ') || esc(s.optics))}
    </table>
    ${(s.notes || []).filter(n => !(s.warnings || []).includes(n)).map(n => `<div class="warn" style="margin-top:8px">${esc(n)}</div>`).join('')}
    </div>
    ${prog('relion', 'Import into RELION')}${prog('cryosparc', 'Import into cryoSPARC')}</div>`;
}

// ExportPicks (exportpicks.py): the coordinate files written and, per program, the steps that import and extract them
function stageExportPicks(st, j) {
  st.className = 'stage';
  const s = j.summary || {}, ins = s.import_steps || {}, F = s.files || {};
  const cmd = c => `<div class="xcmd"><pre>${esc(c)}</pre></div>`;
  const prog = (k, title) => !ins[k] ? '' : `<div class="panel"><h3>${title}</h3>
    ${ins[k].where ? `<div class="muted" style="font-size:12.5px">Run from: ${esc(ins[k].where)}</div>` : ''}
    <ol class="xsteps">${ins[k].steps.map(x => `<li>${esc(x)}</li>`).join('')}</ol>
    ${(ins[k].commands || []).map(cmd).join('')}</div>`;
  const row = (a, b) => `<tr><td>${a}</td><td class="wrapt">${b}</td></tr>`;
  const NAMES = {source: 'as the CTF file named them (the other program\'s own names)', path: 'absolute paths', name: 'file names'};
  const LAB = {relion: 'RELION coordinate list', relion_micrographs: 'RELION micrographs', cryosparc: 'cryoSPARC (.star)', cryosparc_cs: 'cryoSPARC (.cs)'};
  st.innerHTML = `<div class="hero numhero nofig">
    <div class="panel numcard" style="grid-column:1/-1"><h3>What was written</h3>
    <table class="mpt">
      ${row('Folder', `<span class="xfile">${esc(s.folder || '')}</span>`)}
      ${Object.entries(F).map(([k, v]) => row(LAB[k] || esc(k), `<span class="xfile">${esc(v)}</span>`)).join('')}
      ${row('Picks', `${(+s.picks || 0).toLocaleString()} on ${(+s.micrographs || 0).toLocaleString()} micrographs, from ${esc(s.source || '')}`)}
      ${row('Micrograph names', esc(NAMES[s.names] || s.names || ''))}
      ${row('Coordinates', 'pixels of the micrograph files (x = column, y = row), box centres')}
    </table>
    ${(s.notes || []).map(n => `<div class="warn" style="margin-top:8px">${esc(n)}</div>`).join('')}
    </div>
    ${prog('relion', 'Extract in RELION')}${prog('cryosparc', 'Import into cryoSPARC')}</div>`;
}

// ImportPicks (importpicks.py): finished - the micrograph panel with the imported picks (stageMicPanel: per-micrograph
// counts, the list) and below it what was read, matched and checked; waiting in preview - that card alone, with
// Write the picks (POST /api/project/importpicks/confirm: queued again, the run writes them)
function stageImportPicks(st, j) {
  const s = j.summary || {}, c = s.check || {}, m = s.mapping || {};
  const row = (a, b) => `<tr><td>${a}</td><td class="wrapt">${b}</td></tr>`;
  const n = v => (+v || 0).toLocaleString();
  const LEVEL = {exact: 'same file name', normalised: 'without prefixes / suffixes', epu: 'EPU name', stem: 'longest shared name', regex: 'name pattern'};
  const by = Object.entries(s.matched_by || {}).map(([k, v]) => `${n(v)} ${LEVEL[k] || k}`).join(', ');
  const mirror = [m.transpose && 'x and y swapped', m.flip_y && 'mirrored top to bottom', m.flip_x && 'mirrored left to right'].filter(Boolean).join(', ') || 'as read';
  const off = (m.offset_a || [0, 0]).some(v => +v) ? `, offset ${(+m.offset_a[0]).toFixed(0)}, ${(+m.offset_a[1]).toFixed(0)} Å` : '';
  const verdict = {confirmed: 'confirmed', other: 'another orientation fits better', weak: 'not confirmed (the picks do not stand out)', contrast: 'the picks are brighter than their surroundings'}[c.verdict] || '';
  const rows = (s.match_rows || []).map(r => `<tr><td class="wrapt">${esc(r.source)}</td><td class="wrapt">${esc(r.micrograph || '–')}</td><td>${esc(LEVEL[r.matched_by] || r.matched_by || 'not matched')}</td><td class="n">${n(r.picks)}</td></tr>`).join('');
  const figs = (j.files || []).filter(f => /(check|overlay)\.png$/.test(f.path) && !/\.(light|dark)\.png$/.test(f.path));
  const card = `<section class="jsec" data-below-ok><h2>Imported from ${n(s.files)} file${s.files === 1 ? '' : 's'}</h2><div class="hero numhero nofig">
    <div class="panel numcard" style="grid-column:1/-1">
    ${j.status === 'waiting' ? `<div class="warn" style="margin-bottom:8px">Preview: nothing written yet. Check the matching and the orientation below, change settings if needed, then <button class="you" id="ipok">Write the picks</button></div>` : ''}
    <table class="mpt">
      ${row('Picks', `${n(s.picks)} kept of ${n(s.coordinates)} coordinates (${n(s.picks_matched)} on matched micrographs, ${n(s.outside)} outside, ${n(s.duplicates_removed)} duplicates within ${(+s.duplicate_distance_a || 0).toFixed(0)} Å); median ${s.picks_per_micrograph ?? '–'} per micrograph`)}
      ${row('Micrograph names', `${n(s.matched_micrographs)} of ${n(s.source_micrographs)} matched${by ? ` (${by})` : ''}`)}
      ${row('Micrographs', `${n(s.micrographs - s.micrographs_without_picks)} of ${n(s.micrographs)} in ${esc(s.micrographs_job || '')} have picks`)}
      ${row('Scale', `${s.scale} (from the ${esc(s.scale_from || '')})${s.apix_ratio ? `; pixel sizes give ${s.apix_ratio}` : ''}`)}
      ${row('Mapping', esc(mirror + off) + (m.recenter ? ', re-centred on the alignment' : ''))}
      ${row('Particle diameter', `${s.diameter_a} Å (${esc(s.diameter_from || '')})`)}
      ${row('Scores', esc(s.score || ''))}
      ${c.verdict ? row('Orientation check', c.verdict === 'confirmed' ? esc(c.message || '') : `<b>${esc(verdict)}</b>: ${esc(c.message || '')}`) : row('Orientation check', 'off')}
      ${s.match_table ? row('Match table', `<span class="xfile">${esc(s.match_table)}</span>`) : ''}
    </table>
    ${(s.unmatched_examples || []).length ? `<h4>Names in the file not matched (first ${s.unmatched_examples.length})</h4><div class="muted" style="font-size:12.5px">${s.unmatched_examples.map(esc).join(', ')}</div>` : ''}
    ${(s.ours_without_examples || []).length && s.micrographs_without_picks ? `<h4>Micrographs here without picks (first ${s.ours_without_examples.length} of ${n(s.micrographs_without_picks)})</h4><div class="muted" style="font-size:12.5px">${s.ours_without_examples.map(esc).join(', ')}</div>` : ''}
    ${rows ? `<h4>Match table (first ${s.match_rows.length})</h4><div style="max-height:18rem;overflow-y:auto"><table class="bxt"><thead><tr><th>In the file</th><th>Micrograph here</th><th>Matched by</th><th>Picks</th></tr></thead><tbody>${rows}</tbody></table></div>` : ''}
    </div>
    ${figs.map((f, i) => `<div class="panel nfig" style="grid-column:1/-1"><div class="vplot" id="ipfig${i}"></div></div>`).join('')}
  </div></section>`;
  if (j.status === 'finished') {
    stageMicPanel(st, j);
    st.insertAdjacentHTML('beforeend', card);
  } else {
    st.className = 'stage';
    st.innerHTML = card;
  }
  figs.forEach((f, i) => { const b = document.getElementById('ipfig' + i); if (b) drawFigure(b, f, j); });
  const ok = document.getElementById('ipok');
  if (ok) ok.onclick = async () => {
    ok.disabled = true;
    try { await api('/api/project/importpicks/confirm', {job: j.name}); await load(); showJob(j.name, false); }
    catch (e) { ok.disabled = false; alert(e.message); }
  };
}

// ImportParticles (importparticles.py): its phases as a run strip while it runs (the job's summary: phase, counts,
// seconds per phase; asked again every 1.5 s), then what it made - the Import / MotionCtf / Extract jobs - and what
// was carried over from the file
const IMPORT_PHASES = [['read', 'Reading the file'], ['check', 'Checking the image files'], ['contrast', 'Protein contrast'],
  ['write', 'Writing the tables'], ['finish', 'Finishing']];
async function stageImportParticles(st, j) {
  st.className = 'stage';
  const name = j.name;
  let timer = null;
  const draw = jj => {
    const s = jj.summary || {}, p = jj.params || {}, ph = s.phase_seconds || {};
    const failed = ['failed', 'cancelled'].includes(jj.status), done = jj.status === 'finished';
    const cur = done ? IMPORT_PHASES.length : Math.max(0, IMPORT_PHASES.findIndex(([k]) => k === s.phase));
    const steps = IMPORT_PHASES.map(([k, lab], i) => {
      const fin = done || i < cur, now = !done && i === cur, err = failed && now;
      const t = ph[k] != null ? `${(+ph[k]).toFixed(ph[k] < 10 ? 1 : 0)} s` : now && !failed ? '…' : '';
      return `<div class="rstep ${fin ? 'done' : now ? 'now' : ''}"><div class="rsh"><span class="rmark">${fin ? '✓' : err ? '!' : i + 1}</span><b>${esc(lab)}</b><span class="muted">${t}</span></div>
        <div class="bar"><div style="width:${fin ? 100 : now ? 50 : 0}%;background:${fin ? 'var(--good)' : err ? 'var(--serious)' : 'var(--you)'}"></div></div></div>`;
    }).join('');
    const sec = s.seconds != null ? `${(+s.seconds).toFixed(s.seconds < 10 ? 1 : 0)} s` : '–';
    const n = v => v == null ? '–' : (+v).toLocaleString();
    const made = [['import_job', 'Micrographs (by path)', 'Import'], ['micrographs_job', 'Their pixel size, shape and CTF', 'MotionCtf'],
      ['particles_job', 'The particles: use it like an extraction', 'Extract']].filter(([k]) => s[k]);
    const rows = [['File', `<span class="wrapt">${esc(p.path || '')}</span>`], ['Particles', n(s.particles)], ['Micrographs', n(s.micrographs)],
      ['Image files', n(s.files)], ...(s.box ? [['Box', `${s.box} px at ${(+s.apix).toFixed(3)} Å/px (${Math.round(s.box_a || s.box * s.apix)} Å)`]] : []),
      ...(s.images ? [['Images', s.images === 'read in place' ? 'read where they are (not copied)' : 'copied into the project']] : []),
      ...(s.inverted != null ? [['Protein contrast', s.inverted ? 'dark in the file: negated as read (white in every job)' : 'white in the file']] : []),
      ...(s.ctf ? [['CTF', {fit: 'the file\'s values, corrected', flip: 'the file\'s values, phase flip only', none: 'none (CTF = 1)'}[s.ctf] || s.ctf]] : []),
      ...(s.optics_groups ? [['Optics groups', n(s.optics_groups)]] : []), ...(s.phase_shift ? [['Phase shift', 'kept (phase plate)']] : []),
      ...(s.helical ? [['Helical', 'filament ids, track lengths, psi priors kept']] : []),
      ['3D poses', s.poses ? `kept in this job${s.half_sets ? ', with their half sets' : ''}${s.classes ? `, ${s.classes} classes` : ''}` : done ? 'none in the file' : '–'],
      ...(s.duplicates_dropped ? [['Repeated rows', `${n(s.duplicates_dropped)} left out (the same particle twice)`]] : [])];
    const info = done && jj.imported && jj.imported.rows ? jj.imported : null;     // importinfo.py: the same, in words
    if (info) rows.splice(0, rows.length, ...info.rows.map(([a, b]) => [a, a === 'File' ? `<span class="wrapt">${esc(b)}</span>` : esc(b)]));
    if (p.live_pose_round) {                        // a refinement round kept for Live nodes: no file, no phases
      st.innerHTML = `<div class="ipage">${info && info.lead ? `<p class="imlead ipsum">${esc(info.lead)}</p>` : ''}
        <div class="hero imhero"><div class="panel"><h3>Its particle images</h3>
          ${s.particles_job ? `<div class="ipmade"><button class="ipjob" data-job="${esc(s.particles_job)}"><b>${esc(String(s.particles_job).slice(0, 3))}</b><span class="muted">the images these poses belong to (not copied)</span></button></div>` : ''}</div>
          <div class="panel imtab"><h3>What it holds</h3><table class="mpt imrows">${rows.map(([a, b]) => `<tr><td>${esc(a)}</td><td>${b}</td></tr>`).join('')}</table></div></div></div>`;
      st.querySelectorAll('.ipjob').forEach(b => { b.onclick = async () => { await load(); showJob(b.dataset.job); }; });
      j._heroFigs = [];
      return;
    }
    st.innerHTML = `<div class="ipage">
      <div class="runstrip"><div class="rsteps">${steps}</div><div class="reta"><b>${sec}</b><span class="muted">${done ? 'start to finish' : failed ? 'failed' : 'so far'}</span></div></div>
      ${failed && s.error ? `<div class="warn err">${esc(s.error)}</div>` : ''}
      ${info && info.lead ? `<p class="imlead ipsum">${esc(info.lead)}</p>` : ''}
      <div class="hero imhero"><div class="panel"><h3>${done ? 'What it made' : 'Jobs it makes'}</h3>
        ${made.length ? `<div class="ipmade">${made.map(([k, cap, t]) => `<button class="ipjob" data-job="${esc(s[k])}"><b>${esc(t)} ${esc(String(s[k]).slice(0, 3))}</b><span class="muted">${esc(cap)}</span></button>`).join('')}</div>`
          : `<p class="muted">${failed ? 'Nothing: the file was checked before any job was made.' : 'An Import, a MotionCtf and an Extract job, once the file and its images are checked.'}</p>`}
        ${done ? '<p class="muted" style="margin:10px 0 0">The Extract job is the particle input of Class2D, Select, InitialModel, Refine3D and the other particle jobs; this job holds the 3D poses, if the file had them.</p>' : ''}</div>
        <div class="panel imtab"><h3>${info ? 'What happened' : 'From the file'}</h3><table class="mpt imrows">${rows.map(([a, b]) => `<tr><td>${esc(a)}</td><td>${b}</td></tr>`).join('')}</table></div></div></div>`;
    st.querySelectorAll('.ipjob').forEach(b => { b.onclick = async () => { await load(); showJob(b.dataset.job); }; });
    j._heroFigs = [];
    if (!done && !failed) timer = setTimeout(tick, 1500);
  };
  const tick = async () => {
    clearTimeout(timer);
    if (current !== name || !document.contains(st)) return;
    let jj;
    try { jj = await api('/api/project/job?job=' + encodeURIComponent(name)); } catch (e) { timer = setTimeout(tick, 3000); return; }
    if (current !== name || !document.contains(st)) return;
    const was = j.status;
    draw(jj);
    if (was !== jj.status) { j.status = jj.status; await load(); showJob(name, false); }     // finished: the whole page again
  };
  draw(j);
}

// What an import did (importinfo.py: the job payload's `imported`): ImportParticles, ImportMicrographs, ImportMap and
// the Import / MotionCtf / Extract jobs they make (stand-ins for work done elsewhere) - who made the job from what, what
// its rows hold, whether the micrographs it names are on this machine. A card at the top of the job's own page
// (#jimport: importNote), or the page itself when there is no micrograph to show (stageStandIn, stageImportedParticles)
const typeName = t => (types[t] || {}).name || t;
function importLinks(info) {
  const ls = [...(info.made_by ? [{...info.made_by, what: 'made this job'}] : []), ...(info.made || []),
    ...(info.poses_job && !(info.made_by && info.poses_job.name === info.made_by.name) ? [{...info.poses_job, what: 'holds the 3D poses'}] : [])];
  return ls.length ? `<div class="ipmade imlinks">${ls.map(x => `<button class="ipjob" data-job="${esc(x.name)}"><b>${esc(typeName(x.type))} ${esc(String(x.name).slice(0, 3))}</b><span class="muted">${esc(x.what || '')}</span></button>`).join('')}</div>` : '';
}
const importRows = info => `<table class="mpt imrows">${(info.rows || []).map(([a, b]) => `<tr><td>${esc(a)}</td><td class="wrapt">${esc(String(b))}</td></tr>`).join('')}</table>`;
function opticsTable(info) {                          // an imported Extract's optics groups (its params optics_groups)
  const g = info.optics_groups || [];
  if (g.length < 2) return '';
  const f = (v, k) => v == null ? '–' : (+v).toFixed(k);
  const t = `<table class="mpt imopt"><thead><tr><th>Group</th><th>Name</th><th>Particles</th><th>kV</th><th>Cs (mm)</th><th>Amp. contrast</th><th>Å/px</th><th>Box</th>${g.some(x => x.beam_tilt_mrad) ? '<th>Beam tilt (mrad)</th>' : ''}</tr></thead><tbody>
    ${g.map(x => `<tr><td>${esc(x.group ?? '')}</td><td>${esc(x.name ?? '')}</td><td>${x.particles != null ? (+x.particles).toLocaleString() : '–'}</td><td>${f(x.kv, 0)}</td><td>${f(x.cs_mm, 2)}</td><td>${f(x.q0, 2)}</td><td>${f(x.apix, 4)}</td><td>${esc(x.box ?? '')}</td>${g.some(y => y.beam_tilt_mrad) ? `<td>${x.beam_tilt_mrad ? x.beam_tilt_mrad.map(v => f(v, 3)).join(', ') : '–'}</td>` : ''}</tr>`).join('')}</tbody></table>`;
  return `<details class="imdet"><summary>${g.length} optics groups, as the file gives them</summary><div class="imscroll">${t}</div></details>`;
}
function importCardHtml(info, open = true) {
  return `<section class="panel imwhat" aria-label="what this import did"><h3>What happened</h3><p class="imlead">${esc(info.lead || '')}</p>${importLinks(info)}
    ${open ? importRows(info) : (info.rows || []).length ? `<details class="imdet"><summary>Details: ${(info.rows || []).map(r => r[0].toLowerCase()).slice(0, 6).join(', ')}${info.rows.length > 6 ? ', …' : ''}</summary>${importRows(info)}</details>` : ''}${opticsTable(info)}</section>`;
}
function wireImportLinks(el) { el.querySelectorAll('.ipjob[data-job]').forEach(b => { b.onclick = async () => { await load(); showJob(b.dataset.job); }; }); }
// the card above a job's own page (showJob, after renderStage): not on the ImportParticles page (its table is the page)
// nor where the stage drew it itself
function importNote(j) {
  const box = $('#jimport'), info = j.imported;
  if (!box) return;
  box.hidden = !info || j.type === 'ImportParticles' || !!j._importInStage;
  if (box.hidden) { box.innerHTML = ''; return; }
  box.innerHTML = importCardHtml(info, false);
  wireImportLinks(box);
  fitHero();
}
// an import's Import / MotionCtf job whose micrographs are not on this machine (or are image stacks standing in for
// them): the card, the numbers its rows hold and, for the MotionCtf, every micrograph's defocus and astigmatism
async function stageStandIn(st, j) {
  const info = j.imported, c = info.ctf || {}, d = info.on_disk || {};
  j._importInStage = true;
  st.className = 'stage';
  const k = [{v: (d.total ?? c.n ?? 0).toLocaleString(), c: j.type === 'Import' ? 'micrographs, no movies' : 'micrographs (rows)', lead: true}];
  if (c.apix) k.push({v: (+c.apix).toFixed(3), u: 'Å', c: 'pixel size'});
  if (c.defocus) k.push({v: (c.defocus[0] / 1e4).toFixed(2), u: 'µm', c: 'defocus, median'});
  if (c.astig) k.push({v: Math.round(c.astig[0]).toLocaleString(), u: 'Å', c: 'astigmatism, median'});
  if (d.checked) k.push(d.of === 'stacks' ? {v: 'stacks', c: 'stand for the micrographs'} : {v: `${d.found} / ${d.checked}`, c: 'files found here'});
  if (info.made_by) k.push({v: info.made_by.name.slice(0, 3), c: {ImportParticles: 'made by a particle import', ImportMicrographs: 'made by a micrograph import'}[info.made_by.type] || 'made by'});
  setKpis(k, st);
  const plots = j.type === 'MotionCtf' && c.defocus;
  st.innerHTML = `<div class="imstage">${$('#kpis') ? '' : `<div class="kstrip local" style="--n:${k.length}">${kpiCells(k)}</div>`}${importCardHtml(info)}
    ${plots ? '<div class="implots"><div class="panel"><div id="imdf" class="plotbox"></div></div><div class="panel"><div id="imas" class="plotbox"></div></div></div>' : ''}</div>`;
  wireImportLinks(st);
  if (!plots) return;
  let m;
  try { m = await api('/api/project/mics?job=' + encodeURIComponent(j.name)); } catch (e) { return; }
  const P = await CelerisPlots.plotly(), T = THEME();
  if (current !== j.name || !$('#imdf')) return;
  const rows = (m.rows || []).filter(r => r.defocus_a != null), x = rows.map(r => r.i);
  const cfg = {displaylogo: false, responsive: true}, h = {showlegend: false, height: 280, margin: {l: 56, r: 12, t: 34, b: 42}};
  const sc = (y, col, ht) => ({type: 'scattergl', mode: 'markers', x, y, marker: {size: 4, color: css(col)}, hovertemplate: ht + '<extra></extra>', text: rows.map(r => r.stem)});
  P.react($('#imdf'), [sc(rows.map(r => r.defocus_a / 1e4), '--data', 'micrograph %{x}<br>%{y:.2f} µm<br>%{text}')],
    plotLayout(T, '<b>Defocus</b> per micrograph · from the file (median of its particles)', Object.assign({xaxis: {title: {text: 'micrograph'}}, yaxis: {title: {text: 'defocus (µm)'}}}, h)), cfg);
  P.react($('#imas'), [sc(rows.map(r => r.astigmatism_a), '--k-ptc', 'micrograph %{x}<br>%{y:.0f} Å<br>%{text}')],
    plotLayout(T, '<b>Astigmatism</b> per micrograph', Object.assign({xaxis: {title: {text: 'micrograph'}}, yaxis: {title: {text: 'astigmatism (Å)'}}}, h)), cfg);
}
// an imported Extract whose micrographs are not here: the card (with the optics groups), the particles as the stacks
// hold them (48 at random, read at once: there is no micrograph to click), particles per micrograph and defocus
async function stageImportedParticles(st, j) {
  const info = j.imported, name = j.name;
  j._importInStage = true;
  st.className = 'stage';
  let seed = 0, lp = 10;
  try { lp = +(localStorage.getItem('celeris-ptcl-lowpass') ?? 10); } catch (e) {}
  st.innerHTML = `<div class="imstage">${importCardHtml(info)}
    <section class="jsec" data-below-ok><h2>Particles <span class="muted" id="ipgs">as the stacks hold them${info.on_disk && info.on_disk.of === 'stacks' ? '' : ' (the micrographs are not here)'}</span></h2>
      <div class="panel"><div class="gal-tools"><div class="lp"><label for="iplp">Low-pass filter</label><input type="range" id="iplp" min="0" max="30" step="1" value="${lp}"><span id="iplpv">${lp ? lp + ' Å' : 'off'}</span></div>
        <button class="quiet" id="ipmore">Other particles</button></div><div class="ptcl" id="ipgal"><div class="muted" style="padding:20px">reading 48 particles…</div></div></div></section>
    <div class="implots"><div class="panel"><div id="ipper" class="plotbox"></div></div><div class="panel"><div id="ipdef" class="plotbox"></div></div></div></div>`;
  wireImportLinks(st);
  const alive = () => current === name && document.contains(st);
  const gallery = async () => {
    let g;
    try { g = await api(`/api/project/ptcls?job=${encodeURIComponent(name)}&n=48&seed=${seed}&lowpass=${lp}`); }
    catch (e) { if (alive()) $('#ipgal').innerHTML = `<div class="err" style="padding:20px">${esc(e.message)}</div>`; return; }
    if (!alive()) return;
    if (!g.tiles.length) { $('#ipgal').innerHTML = '<div class="muted" style="padding:20px">No particles.</div>'; return; }
    $('#ipgs').textContent = `${g.tiles.length} of ${g.total.toLocaleString()} at random, as the stacks hold them (white protein) · box ${g.box} px, ${(+g.apix).toFixed(3)} Å/px`;
    $('#ipgal').innerHTML = g.tiles.map(t => `<figure title="${esc(t.stem)} · defocus ${(t.defocus_a / 1e4).toFixed(2)} µm"><img src="${t.src}" alt=""></figure>`).join('');
  };
  $('#iplp').oninput = e => { lp = +e.target.value; $('#iplpv').textContent = lp ? lp + ' Å' : 'off'; };
  $('#iplp').onchange = () => { try { localStorage.setItem('celeris-ptcl-lowpass', lp); } catch (e) {} gallery(); };
  $('#ipmore').onclick = () => { seed++; gallery(); };
  gallery();
  let d;
  try { d = await api('/api/project/jobview?job=' + encodeURIComponent(name)); } catch (e) { return; }
  if (!alive()) return;
  const mics = d.rows.length, med = mics ? d.rows.map(r => r.particles).sort((a, b) => a - b)[Math.floor(mics / 2)] : 0, s = j.summary || {};
  setKpis([{v: d.particles.toLocaleString(), c: 'particles', lead: true}, {v: mics.toLocaleString(), c: 'micrographs'}, {v: med, c: 'median per micrograph'},
    {v: `${d.box} px`, c: `box, ${d.box_a} Å`}, {v: (+d.apix).toFixed(3), u: 'Å', c: `pixel size · Nyquist ${(2 * d.apix).toFixed(2)} Å`},
    ...(s.images ? [{v: s.images === 'read in place' ? 'in place' : 'copied', c: 'images'}] : []),
    ...(s.optics_groups > 1 ? [{v: s.optics_groups, c: 'optics groups'}] : []),
    ...(s.duplicates_dropped ? [{v: (+s.duplicates_dropped).toLocaleString(), c: 'repeated rows left out'}] : [])], st);
  const P = await CelerisPlots.plotly(), T = THEME();
  if (!alive() || !$('#ipper')) return;
  const cfg = {displaylogo: false, responsive: true}, h = {showlegend: false, height: 260, margin: {l: 52, r: 12, t: 34, b: 42}};
  P.react($('#ipper'), [{type: 'scattergl', mode: 'markers', x: d.rows.map(r => r.i), y: d.rows.map(r => r.particles), text: d.rows.map(r => r.stem), marker: {size: 4, color: css('--k-ptc')}, hovertemplate: 'micrograph %{x}: %{y} particles<br>%{text}<extra></extra>'}],
    plotLayout(T, `<b>Particles</b> per micrograph · median ${med}`, Object.assign({xaxis: {title: {text: 'micrograph'}}, yaxis: {title: {text: 'particles'}}}, h)), cfg);
  if (d.defocus_a) P.react($('#ipdef'), [{type: 'histogram', x: d.defocus_a.map(v => v / 1e4), marker: {color: css('--s1')}, nbinsx: 50, hovertemplate: 'defocus %{x} µm: %{y:,} particles<extra></extra>'}],
    plotLayout(T, '<b>Defocus</b> of the particles (sampled, from the file)', Object.assign({xaxis: {title: {text: 'defocus (µm)'}}, yaxis: {title: {text: 'particles'}}}, h)), cfg);
  else $('#ipdef').closest('.panel').remove();
}

// Extract: the plots of every micrograph first (click a point: that micrograph), the micrograph with the boxes cut
// from it (dash.js stageMicPanel in its Extract mode: extractview.py), the re-centring shifts and defocus with a random
// handful of the particles read only on request (loading them on every visit cost time and told
// little - the micrograph above shows each particle on a click), and the box against the CTF spread as one line, a
// small table and Details
async function stageExtract(st, j) {
  const name = j.name;
  stageMicPanel(st, j);
  const xx = st.querySelector('#xextra'); if (!xx) return;
  xx.innerHTML = `<div class="ptst muted" id="exthr" role="status" hidden></div>
    <section class="jsec xpsec"><h2>Particles <span class="muted" id="exgs">re-centring and defocus</span></h2>
      <div class="xparts">
        <div class="panel xgal"><div class="gal-tools"><span id="exstate"></span>
          <label class="exbyl">Show <select id="exby" aria-label="which particles to show"><option value="">choose…</option>
            <option value="@random">48 at random</option></select></label>
          <div class="lp"><label for="exlp">Low-pass filter</label><input type="range" id="exlp" min="0" max="30" step="1"><span id="exlpv"></span></div>
          <button class="quiet" id="exmore" hidden>Other particles</button></div>
          <div class="exintro" id="exgal"><div class="muted exask">Click a box on the micrograph above to see that particle as
            saved. To judge a cut before making it, choose a value under <b>Show</b>: the particles with the lowest and the
            highest pick score, junk in the box, defocus and so on are shown side by side. Click one to set the cut at its
            value, then <b>Select by values</b> opens with that range.</div></div>
          <div class="excut" id="excut" hidden></div></div>
        <div class="xph"><div id="exsh" class="rcard"></div><div id="exdef" class="rcard"></div></div>
      </div></section>
    <section class="jsec xbsec"><h2>The box</h2><div class="panel xboxp" id="exbox"><div class="muted">reading the picks…</div></div></section>`;
  // shown: '' nothing read yet, '@random' a random handful, else a value: its lowest and highest particles
  let seed = 0, lp = 10, d = null, timer = null, bv = null, shown = '', cut = null, offered = null;
  try { lp = +(localStorage.getItem('celeris-ptcl-lowpass') ?? 10); } catch (e) {}
  const alive = () => current === name && document.contains(xx);
  const lpText = () => { $('#exlp').value = lp; $('#exlpv').textContent = lp ? lp + ' Å' : 'off'; };
  const fv = v => v == null ? '–' : Math.abs(v) >= 1000 ? Math.round(v).toLocaleString() : String(+(+v).toPrecision(3));
  // the values this job's particles have (filtersel.Values via valueplot/ends without col): read once, when the menu is
  // first opened or the page is idle - never before the page has drawn
  const loadOffered = async () => {
    if (offered) return offered;
    offered = [];
    try { offered = (await api('/api/project/valueplot/ends', {job: name})).columns || []; } catch (e) { return offered; }
    if (!alive()) return offered;
    const sel = $('#exby'), was = sel.value;
    sel.innerHTML = '<option value="">choose…</option><option value="@random">48 at random</option>' + (offered.length
      ? `<optgroup label="the lowest and highest 12 of">${offered.map(c => `<option value="${esc(c.name)}">${esc(c.label)}</option>`).join('')}</optgroup>` : '');
    sel.value = was;
    return offered;
  };
  const cutBar = () => {
    const b = $('#excut'); if (!b) return;
    if (!shown || shown === '@random') { b.hidden = true; return; }
    const lab = ((offered || []).find(c => c.name === shown) || {}).label || shown;
    b.hidden = false;
    b.innerHTML = cut ? `<span>Keep ${esc(lab)} ${cut.min != null ? '≥ ' + fv(cut.min) : '≤ ' + fv(cut.max)}</span>
        <button class="go" id="excutgo">Select by values…</button><button class="quiet" id="excutx">Clear</button>`
      : `<span class="muted">Click a particle above to set a cut at its value (in the lowest row: keep values from it up; in the highest: keep values up to it).</span>
        <button class="quiet" id="excutgo">Select by values…</button>`;
    $('#excutgo').onclick = () => valuesPage(name, null, cut ? {rules: [{col: shown, min: cut.min ?? null, max: cut.max ?? null}]} : null);
    if ($('#excutx')) $('#excutx').onclick = () => { cut = null; $('#exgal').querySelectorAll('figure.cut').forEach(f => f.classList.remove('cut')); cutBar(); };
  };
  const ends = async () => {                        // the particles at both ends of one value
    const col = shown, g0 = $('#exgal');
    g0.className = 'exends'; g0.innerHTML = '<div class="muted" style="padding:20px;color:#aaa">reading the particles at both ends…</div>';
    let g;
    try { g = await api('/api/project/valueplot/ends', {job: name, col, n: 12, lowpass: lp}); }
    catch (e) { g0.innerHTML = `<div class="err" style="padding:20px">${esc(e.message)}</div>`; return; }
    if (!alive() || shown !== col) return;
    if (!g.low.length) { g0.innerHTML = `<div class="muted" style="padding:20px;color:#aaa">No particle has a value of ${esc(g.label)}.</div>`; cutBar(); return; }
    const P = g.percentiles || {}, rng = t => t.length ? `${fv(t[0].value)} – ${fv(t[t.length - 1].value)}` : '';
    const row = (t, end) => `<div class="exrow">${t.map(x => `<figure data-v="${x.value}" data-end="${end}" title="${esc(x.stem)} · ${esc(g.label)} ${fv(x.value)}"><img src="${x.src}" alt=""><figcaption>${fv(x.value)}</figcaption></figure>`).join('')}</div>`;
    $('#exgs').innerHTML = `${esc(g.label)}: ${g.valid.toLocaleString()} of ${g.total.toLocaleString()} particles have it · 1 % ${fv(P.p1)}, median ${fv(P.p50)}, 99 % ${fv(P.p99)}`;
    g0.innerHTML = `<div class="exendh"><b>Lowest ${g.low.length}</b> <span class="muted">${rng(g.low)}</span></div>${row(g.low, 'low')}
      ${g.high.length ? `<div class="exendh"><b>Highest ${g.high.length}</b> <span class="muted">${rng(g.high)}</span></div>${row(g.high, 'high')}` : ''}`;
    g0.querySelectorAll('figure').forEach(f => f.onclick = () => {
      g0.querySelectorAll('figure.cut').forEach(x => x.classList.remove('cut')); f.classList.add('cut');
      const v = +f.dataset.v; cut = f.dataset.end === 'low' ? {min: v} : {max: v}; cutBar();
    });
    cutBar();
  };
  const gallery = async () => {
    if (!shown) return;
    if (shown !== '@random') { $('#exmore').hidden = true; return ends(); }
    if ($('#exgal').className !== 'ptcl') { $('#exgal').className = 'ptcl'; $('#exgal').innerHTML = ''; }
    cutBar();
    $('#exmore').hidden = false;
    if (!$('#exgal').querySelector('figure')) $('#exgal').innerHTML = '<div class="muted" style="padding:20px">reading 48 particles…</div>';
    let g;
    try { g = await api(`/api/project/ptcls?job=${encodeURIComponent(name)}&n=48&seed=${seed}&lowpass=${lp}`); } catch (e) { $('#exgal').innerHTML = `<div class="err" style="padding:20px">${esc(e.message)}</div>`; return; }
    if (!alive()) return;
    if (!g.tiles.length) { $('#exgal').innerHTML = '<div class="muted" style="padding:20px">No particles yet.</div>'; return; }
    $('#exgs').innerHTML = `${g.tiles.length} of ${g.total.toLocaleString()}, at random · box ${g.box} px, ${g.apix.toFixed(3)} Å/px (${(g.box * g.apix).toFixed(0)} Å)`;
    $('#exgal').innerHTML = g.tiles.map(t => `<figure title="${esc(t.stem)}${t.score != null ? ' · score ' + t.score.toFixed(3) : ''} · defocus ${(t.defocus_a / 1e4).toFixed(2)} µm"><img src="${t.src}" alt=""></figure>`).join('');
  };
  const plots = async () => {                       // per particle: re-centring shifts, defocus (sampled)
    const P = await CelerisPlots.plotly(), T = THEME(), cfg = {displaylogo: false, responsive: true};
    if (!alive()) return;
    const h = {showlegend: false, height: 220, margin: {l: 48, r: 12, t: 30, b: 38}};
    if (d.shift_a && $('#exsh')) P.react($('#exsh'), [{type: 'histogram', x: d.shift_a, marker: {color: css('--s1')}, nbinsx: 40, hovertemplate: '%{x} Å: %{y:,} particles<extra></extra>'}],
      plotLayout(T, `<b>Re-centring shifts</b> · median ${d.shift_a.slice().sort((a, b) => a - b)[Math.floor(d.shift_a.length / 2)].toFixed(1)} Å`, Object.assign({xaxis: {title: {text: 'shift from the pick (Å)'}}, yaxis: {title: {text: 'particles'}}}, h)), cfg);
    else if ($('#exsh')) $('#exsh').remove();
    if (d.defocus_a && $('#exdef')) P.react($('#exdef'), [{type: 'histogram', x: d.defocus_a.map(v => v / 1e4), marker: {color: css('--s1')}, nbinsx: 50, hovertemplate: 'defocus %{x} µm: %{y:,} particles<extra></extra>'}],
      plotLayout(T, '<b>Defocus</b> of the particles (sampled)', Object.assign({xaxis: {title: {text: 'defocus (µm)'}}, yaxis: {title: {text: 'particles'}}}, h)), cfg);
    else if ($('#exdef')) $('#exdef').remove();
    if (!xx.querySelector('.xph > div')) xx.querySelector('.xparts').classList.add('noph');
  };
  // the box against the CTF spread: what the box keeps at the resolution this extraction was set for (box_res_a)
  const target = () => +((j.params || {}).box_res_a) || 5;
  const boxFacts = () => {
    if (!bv || !bv.optics || !bv.defocus) return null;
    const P = +bv.particle_a || 0, boxA = bv.src_box * bv.mic_apix, wl = bv.optics.wavelength_a;
    const dfMed = bv.defocus.median_a, dfMax = bv.defocus.max_a, nyq = 2 * bv.out_apix, room = boxA / 2 - P / 2, t = target();
    const rows = P > 0 ? XBox.spreadTable({wl, dfMed, dfMax, particle: P, box: boxA, nyq}) : [];
    const sp = df => XBox.spread(wl, df, t);
    const at = P > 0 && t >= nyq * 0.999 ? {d: t, rMed: sp(dfMed), rMax: sp(dfMax), keep: sp(dfMax) <= room ? 'all' : sp(dfMed) <= room ? 'most' : 'cut'} : null;
    const need = at ? XBox.EVEN.find(b => b >= Math.ceil(XBox.boxFor(P, dfMax, t, wl) / bv.mic_apix)) : null;
    return {P, boxA, nyq, room, rows, at, need, dfMed, dfMax, t};
  };
  const f = (x, k = 0) => (+x).toFixed(k);
  const boxView = async () => {
    if (!d || !$('#exbox')) return;
    if (!bv) { try { bv = await api('/api/project/boxview?job=' + encodeURIComponent(name)); } catch (e) { $('#exbox').innerHTML = `<div class="muted">${esc(e.message)}</div>`; return; } }
    if (!alive() || $('#exbox .xbl')) return;
    const tn = x => `${String(x.id).padStart(3, '0')} · ${esc((types[x.type] || {}).name || x.type)}`;
    const rc = bv.recentred, hold = bv.holders || [], F = boxFacts();
    const word = {all: 'kept', most: 'kept at the median defocus, cut on the most defocused', cut: 'cut'};
    const warn = F && F.at && F.at.keep !== 'all' ? `<div class="xbw ${F.at.keep === 'cut' ? 'bad' : 'some'}" role="status"><b>${F.at.keep === 'cut'
        ? `The box cuts the signal at ${f(F.t, 1)} Å`
        : `The box cuts the signal at ${f(F.t, 1)} Å on the most defocused micrographs`}</b>, the resolution this extraction was set for: a point at the particle's edge spreads its ${f(F.t, 1)} Å signal
        ${f(F.at.keep === 'cut' ? F.at.rMed : F.at.rMax)} Å at ${f((F.at.keep === 'cut' ? F.dfMed : F.dfMax) / 1e4, 2)} µm defocus; the box leaves ${f(Math.max(F.room, 0))} Å beyond the particle.
        ${F.need ? `A raw box of ${F.need} px (${f(F.need * bv.mic_apix)} Å) keeps it.` : ''}</div>` : '';
    $('#exbox').innerHTML = `<div class="xbl"><b>Box ${bv.src_box} → ${bv.box} px</b><span>${f(bv.out_apix, 3)} Å/px</span><span>Nyquist ${f(2 * bv.out_apix, 2)} Å</span>
        <span class="muted">${f(bv.src_box * bv.mic_apix)} Å cut at ${f(bv.mic_apix, 3)} Å/px${F && F.P ? ` · particle ${f(F.P)} Å` : ''}${d.dtype ? ` · ${d.dtype === 'float16' ? '16' : '32'}-bit` : ''}</span></div>
      <div class="xbl muted">${rc ? `Re-centred on ${esc(rc.name)}${rc.shift_median_a != null ? ` (shift from the pick: median ${f(rc.shift_median_a, 1)} Å, 95 % ${f(rc.shift_p95_a, 1)} Å)` : ''}` : 'Centred on the picks (not re-centred)'}</div>
      ${warn}
      ${F && F.rows.length ? `<table class="bxt xbt"><thead><tr><th>Resolution</th><th>CTF spread, highest defocus</th><th>This box</th></tr></thead><tbody>${F.rows.map(r => `<tr class="bk-${r.keep}${F.at && Math.abs(r.d - F.t) < 0.01 ? ' tgt' : ''}"><td>${f(r.d, r.d < 3 ? 2 : 0)} Å${Math.abs(r.d - F.nyq) < 0.01 ? ' <span class="muted">Nyquist</span>' : ''}</td><td>${f(r.rMax)} Å</td><td><span class="bkd"></span>${word[r.keep]}</td></tr>`).join('')}</tbody></table>`
        : '<div class="muted">The CTF spread is shown once the particle size is known.</div>'}
      <details class="xbd"><summary>Details: the box on the particles, a point through the CTF, the particles as saved</summary>
        <div class="xmet muted">Aligned shifts of these particles: ${hold.length ? hold.map(x => `${tn(x)}${x.particles ? ` (${(+x.particles).toLocaleString()} particles)` : ''}`).join(', ') + ' - an Extract job re-centred on one of them cuts each particle at its aligned centre' : 'none yet (no 2D / 3D alignment of this extraction)'}</div>
        <div class="exbv"></div></details>`;
    const det = $('#exbox .xbd');
    det.addEventListener('toggle', () => { if (det.open && !det.querySelector('.bxv')) BoxView.draw(det.querySelector('.exbv'), {bv, num: {src_box: bv.src_box, box: bv.box, out_apix: bv.out_apix, box_a_used: bv.box_a_used, mic_apix: bv.mic_apix}, particle_a: bv.particle_a}); });
    kpis();
  };
  const kpis = () => {
    if (!d) return;
    const mics = d.rows.length, med = mics ? d.rows.map(r => r.particles).sort((a, b) => a - b)[Math.floor(mics / 2)] : 0;
    const F = boxFacts();
    const rate = (j.status === 'running' || (jobs.find(x => x.name === name) || {}).status === 'running') && d.mics_per_hour_recent || d.mics_per_hour;
    // no stacks in the catalog for a finished job whose summary counts particles (its MADE chip): the summary's count,
    // and the gap said, instead of zeros
    const S = j.summary || {}, lost = !mics && j.status !== 'running' && S.particles > 0;
    setKpis([...(lost ? [{v: (+S.particles).toLocaleString(), c: 'particles, by the job summary', lead: true},
        {v: 'none', c: 'particle stacks in the catalog', warn: true, title: 'The project catalog lists no particle stacks for this job, though its summary counts particles: the stacks cannot be read from here (a copy of the project without them, or rows lost). Extracting again makes them again.'}]
      : [{v: d.particles.toLocaleString(), c: 'particles', lead: true}, {v: mics.toLocaleString(), c: 'micrographs'}, {v: med, c: 'median per micrograph'}]),
      ...(rate ? [{v: Math.round(rate).toLocaleString(), c: rate === d.mics_per_hour_recent && rate !== d.mics_per_hour ? 'micrographs / h (last 15 min)' : 'micrographs / h'}] : []),
      {v: d.raw_box !== d.box ? `${d.raw_box} → ${d.box} px` : `${d.box} px`, c: d.raw_box !== d.box ? `box cut → saved, ${d.box_a} Å` : `box, ${d.box_a} Å`,
        title: d.raw_box !== d.box ? 'cut from the micrograph at the first size, saved Fourier-cropped to the second' : 'saved as cut (not binned)'},
      {v: (+d.apix).toFixed(3), u: 'Å', c: `pixel size · Nyquist ${(2 * d.apix).toFixed(2)} Å`}, ...(d.particle_a ? [{v: d.particle_a, u: 'Å', c: 'particle diameter'}] : []),
      // numbers only: re-centring as the median shift from the picks (a box centred on its pick has none: no cell)
      ...(d.recentred ? [bv && bv.recentred && bv.recentred.shift_median_a != null
        ? {v: f(bv.recentred.shift_median_a, 1), u: 'Å', c: `median shift from the picks, re-centred on ${(d.recentred_on || '').slice(0, 3)}`}
        : {v: (d.recentred_on || '').slice(0, 3) || '–', c: 're-centred on this job\'s alignment'}] : []),
      ...(d.left_out_by_limits ? [{v: d.left_out_by_limits.toLocaleString(), c: 'micrographs left out by the panel limits', title: d.left_out_note || '', warn: true}] : []),
      // kept although flagged (curate.FLAGS: astigmatism over 2,000 Å by default) - a limit on the panel leaves them out
      ...(d.flagged_micrographs ? [{v: d.flagged_micrographs.toLocaleString(), c: 'micrographs flagged, extracted', title: d.flagged_note || ''}] : []),
      ...(F && F.at ? [{v: f(F.t, 1), u: 'Å', c: F.at.keep === 'all' ? 'signal the box keeps' : F.at.keep === 'most' ? 'signal kept at the median defocus, cut on the most defocused' : 'signal the box cuts',
        title: 'the resolution the box was set for: the CTF spreads a point at the particle\'s edge this far at the defocus', warn: F.at.keep !== 'all'}] : [])], st);
  };
  const tick = async () => {
    clearTimeout(timer);
    if (!alive()) return;
    let jj;
    try { d = await api('/api/project/jobview?job=' + encodeURIComponent(name)); jj = jobs.find(x => x.name === name) || j; } catch (e) { return; }
    if (!alive()) return;
    const running = jj.status === 'running';
    $('#exstate').innerHTML = running ? '<span class="dot running pulse"></span><b>Extracting</b> <span class="muted">· updates every 10 s</span>' : '';
    // the picks' threshold changed after (or while) this job extracted: which micrographs used which (pickthreshold)
    if ($('#exthr')) { $('#exthr').hidden = !d.threshold_note; $('#exthr').textContent = d.threshold_note || ''; }
    kpis(); plots(); boxView();
    if (shown && running && (Date.now() / 1000) % 60 < 10) gallery();
    if (running) timer = setTimeout(tick, 10000);
  };
  lpText();
  $('#exlp').oninput = e => { lp = +e.target.value; lpText(); };
  $('#exlp').onchange = () => { try { localStorage.setItem('celeris-ptcl-lowpass', lp); } catch (e) {} gallery(); };
  $('#exmore').onclick = () => { seed++; gallery(); };
  $('#exby').addEventListener('focus', loadOffered);
  $('#exby').addEventListener('pointerdown', loadOffered);
  $('#exby').onchange = e => { shown = e.target.value; cut = null; gallery(); };
  setTimeout(() => { if (alive()) loadOffered(); }, 2500);   // the page drawn first, then the menu's values
  tick();
}

// Project home: where each stage stands, what runs now, what waits for you, what to do next
// The overview follows one result's ancestry. Its target is remembered per project and browser tab.
let overviewContext = null;
const homeTargetKey = () => 'celeris-overview-target|' + (PROJECT || '');
function homeTarget() { try { return +sessionStorage.getItem(homeTargetKey()) || 0; } catch (e) { return 0; } }
// The overview each project last had in this tab (a switch back draws it at once, then the fresh one if it differs),
// and the one asked for ahead (homeAsk: a switch asks for it beside the job list, not after it)
const homeSeen = new Map();                      // project|target -> overview
// The one asked ahead serves the showHome calls of one switch (before and after its job list: within HOME_ASK_MS); it
// is dropped by any action sent (api() with a body) and by a job list that changed (load), so it is never older than them
const HOME_ASK_MS = 1500;
let homeAsked = null;                            // {key, p, t}
function homeForget() { homeAsked = null; }
function homeAsk(root = PROJECT) {
  const requested = homeTarget(), key = root + '|' + requested;
  if (homeAsked && homeAsked.key === key && Date.now() - homeAsked.t < HOME_ASK_MS) return homeAsked.p;
  const p = api('/api/project/overview' + (requested ? '?target=' + requested : ''));
  p.catch(() => {});
  homeAsked = {key, p, t: Date.now()};
  return p;
}
// refresh: the home page shown already (a switch's overview drawn from homeSeen): drawn again only when its overview,
// jobs or queue changed
async function showHome(refresh = false) {
  const root = PROJECT, requested = homeTarget(), key = root + '|' + requested;
  let page = $('#homeoverview');
  if (!refresh || !page) {
    current = null; renderList(); clearTimeout(liveTimer);
    pageHash(location.pathname + location.search);
    const seen = homeSeen.get(key);
    $('#main').innerHTML = '<div class="home" id="homeoverview">' + (seen ? '' : skeleton('Reading this branch', 'page')) + '</div>';
    page = $('#homeoverview');
    if (seen) drawHome(page, seen, root, requested);
  }
  let d;
  try { d = await homeAsk(root); }
  catch (e) {
    if (!page.isConnected || page.dataset.sig) return;      // (drawn from homeSeen: it stays)
    page.innerHTML = `<div class="empty"><p>${esc(e.message)}</p><button id="home-retry">Retry overview</button></div>`;
    $('#home-retry').onclick = () => showHome(); return;
  }
  if (!page.isConnected || PROJECT !== root) return;
  homeSeen.delete(key); homeSeen.set(key, d);
  while (homeSeen.size > 16) homeSeen.delete(homeSeen.keys().next().value);
  drawHome(page, d, root, requested);
}
function homeSig(d) {
  return JSON.stringify([d, jobs.map(j => [j.id, j.status, j.key, j.label, j.final]), queue.running, queue.queued, queue.waiting]);
}
function drawHome(page, d, root, requested) {
  const sig = homeSig(d);
  if (page.dataset.sig === sig) return;
  page.dataset.sig = sig;
  overviewContext = {root, target: d.target};
  const selected = jobs.find(j => j.id === d.target), route = new Set(d.jobs);
  const run = queue.running.map(n => jobs.find(j => j.name === n)).filter(Boolean);
  const wait = queue.waiting.map(n => jobs.find(j => j.name === n)).filter(Boolean);
  const name = j => `${String(j.id).padStart(3, '0')} · ${tname(j.type)}${j.label ? ' · ' + j.label : ''}`;
  // (a bound - within 1.1 x Nyquist - is "≤ X Å", with why under it: e2e.home_overview's bound / qual)
  const value = c => c.value == null ? '–' : typeof c.value === 'number'
    ? c.unit === 'Å' ? (c.bound ? '≤ ' : '') + fixA(c.value) : c.value.toLocaleString() : esc(c.value);
  const starts = jobs.length ? [] : [
    ['Import', 'Import movies', 'Start with recorded movies.'],
    ['ImportParticles', 'Import particles', 'Continue from RELION or cryoSPARC particles.'],
    ['ImportMap', 'Start from a map and model', 'Import a map, then fit or refine an atomic model.'],
    ['ModelFromSequence', 'Build from a map and sequences', 'Choose a map and the sequences of your components.'],
  ].filter(([t]) => types[t]);
  page.innerHTML = `<div class="homehead"><div><h1>${esc($('#pname').textContent)}</h1>
      <p class="muted">${jobs.length} jobs in this project. The stages below belong to one processing branch.</p></div>
      <div class="homeactions"><button id="home-all-results">All project results</button><button id="home-chain" ${selected ? '' : 'disabled'}>View this chain</button></div></div>
    ${jobs.length ? `<div class="homebranch"><label for="home-target">Following</label><select id="home-target" title="Automatic follows the job marked final; without one, the branch that got furthest (atomic model, refined map, first 3D model, 2D classes, particles), then the best map, then the newest"><option value="0" ${!requested ? 'selected' : ''}>Automatic: final result or furthest branch</option>
      ${['Marked final', 'Maps', 'Atomic models', 'Particle selections', 'Other'].map(g => [g, d.ends.filter(j => (j.group || 'Other') === g)])
        .filter(([, js]) => js.length).map(([g, js]) => `<optgroup label="${esc(g)}">${js.map(j => `<option value="${j.id}" ${requested === j.id ? 'selected' : ''}>${j.final ? '★ ' : ''}${esc(name(j))}${typeof j.value === 'number' ? ' · ' + fixA(j.value) + ' Å' : ''}${j.status !== 'finished' ? ' (' + esc(j.status) + ')' : ''}</option>`).join('')}</optgroup>`).join('')}</select>
      <span class="muted">${selected ? esc(name(selected)) : ''}</span></div>` : ''}
    <section class="stages4">${d.stages.map(c => `<button class="stc k-${c.key}" ${c.job ? `data-n="${esc(c.job)}"` : 'disabled'}>
      <span class="sth"><span class="sq"></span><b>${esc(c.title)}</b></span><span class="stbig">${value(c)}${c.value != null && c.unit === 'Å' ? ' Å' : ''}</span>
      <span class="muted">${c.value != null && c.unit && c.unit !== 'Å' ? esc(c.unit) + ' · ' : ''}${c.value != null && c.qual ? `<b class="stqual">${esc(c.qual)}</b> · ` : ''}${c.job ? esc(c.job.slice(0, 3) + ' · ' + tname(c.type) + (c.label ? ' · ' + c.label : '')) : esc(c.note)}</span></button>`).join('')}</section>
    <div id="home-evidence"></div>
    <section class="homerow"><div class="card pad"><div class="hh"><span class="dot ${run.length ? 'running pulse' : 'finished'}"></span><b>${run.length ? 'Running now' : 'Nothing running'}</b>
      <span class="muted">${run.length ? run.map(j => esc(name(j))).join(', ') : queue.queued.length ? queue.queued.length + ' jobs queued' : 'The queue is empty'}</span>
      ${run.length ? `<button class="quiet" data-n="${esc(run[0].name)}">Open</button>` : ''}</div><div id="homerun" class="homerun"></div></div>
      ${wait.length ? `<div class="card pad youcard"><b class="you">Needs your attention</b>${wait.map(j => `<div class="wj"><span>${esc(askText(j))}: ${esc(name(j))}</span><button class="you" data-n="${esc(j.name)}">Open</button></div>`).join('')}</div>` : ''}</section>
    <section id="homenexts" hidden><h2 class="h2">Continue ${selected ? esc(name(selected)) : 'this result'}</h2><div class="jts" id="homenext"></div></section>
    ${starts.length ? `<section><h2 class="h2">Start here</h2><div class="jts">${starts.map(([t, title, why]) => `<button class="jt" data-start="${t}">${icon(t)}<span class="jtn">${title}</span><span class="jtb">${why}</span></button>`).join('')}</div>
      <button class="quiet" id="home-tutorial">Learn on a tutorial dataset…</button></section>` : ''}
    <section class="jsec" id="homeres" hidden><h2>Results on this branch</h2><div class="homecards" id="homecards"></div></section>`;
  page.querySelectorAll('[data-n]').forEach(b => b.onclick = () => showJob(b.dataset.n));
  page.querySelectorAll('[data-start]').forEach(b => b.onclick = () => jobForm(b.dataset.start));
  $('#home-all-results').onclick = () => CelerisResults.show();
  $('#home-chain').onclick = () => CelerisE2E.show(d.target);
  if ($('#home-tutorial')) $('#home-tutorial').onclick = () => CelerisLearn.page();
  if ($('#home-target')) $('#home-target').onchange = e => {
    try { sessionStorage.setItem(homeTargetKey(), e.target.value); } catch (err) {}
    showHome();
  };
  if (run.length) homeRun(run);
  if (d.suggest) homeNext(jobs.find(j => j.name === d.suggest), page);
  const stages = d.stages.map(c => c.job).filter(Boolean);
  const picks = jobs.filter(j => route.has(j.name) && ['Pick', 'DeepPick', 'ManualPick', 'ReviewPicks', 'FilamentPick', 'FilamentNet', 'TemplateMatch'].includes(j.type)).at(-1);
  if (picks) stages.splice(1, 0, picks.name);
  homeCards([...new Set(stages)], page);
  if (d.evidence) { $('#home-evidence').innerHTML = checksHtml(d.evidence, d.evidence.summary.warnings || []); wireChecks($('#home-evidence'), d.evidence); }
}
async function homeCards(names, page) {
  if (!names.length) return;
  const cs = await cardsOf(names);
  if (!page.isConnected || !cs.length) return;
  const box = page.querySelector('#homecards');
  box.innerHTML = cs.map(c => jobCard(c, 'big')).join('');
  box.querySelectorAll('.jcard').forEach(b => b.onclick = () => showJob(b.dataset.n));
  page.querySelector('#homeres').hidden = false;
}
async function homeNext(last, page) {
  if (!last) return;
  const sug = (await suggestionsFor(last)).filter(shownSuggestion);   // workflow rows too, as the job page's Next
  if (!page.isConnected || !sug.length) return;
  const box = page.querySelector('#homenext');
  page.querySelector('#homenexts').hidden = false;
  box.innerHTML = suggestionCards(sug);
  box.querySelectorAll('[data-suggestion]').forEach(b => b.onclick = () => openSuggestion(sug[+b.dataset.suggestion], last));
}
// the running jobs' progress: a movie chain per member (micrographs done of the movies), else the log's last line
async function homeRun(run) {
  const box = $('#homerun'); if (!box) return;
  const j = run[0];
  let html = '';
  try {
    if (['MotionCtf', 'Pick', 'Extract'].includes(j.type)) {
      const d = await micsOf(j.name);
      const tot = d.total || d.rows.length || 1, n = d.rows.length;
      const done = {mc: n, pick: d.rows.filter(r => r.picks != null).length, extract: d.rows.filter(r => r.particles != null).length};
      html = `<div class="chainbars">${['mc', 'pick', 'extract'].filter(k => d.family[k]).map(k => `<div><div class="cbh"><span>${{mc: 'Motion & CTF', pick: 'Pick', extract: 'Extract'}[k]}</span><span class="muted">${done[k]} / ${tot}</span></div>
        <div class="bar"><div style="width:${(100 * done[k] / tot).toFixed(1)}%;background:var(--k-${k === 'mc' ? 'mic' : 'ptc'})"></div></div></div>`).join('')}</div>`;
      const ctf = d.rows.map(r => r.ctf_fit_a).filter(x => x != null).sort((a, b) => a - b);
      if (ctf.length) html += `<div class="muted" style="margin-top:10px">median CTF fit so far <b style="color:var(--ink)">${ctf[Math.floor(ctf.length / 2)].toFixed(2)} Å</b></div>`;
    } else {
      const lg = await api(`/api/project/log?job=${encodeURIComponent(j.name)}&tail=4000`);
      const ls = (lg.text || '').trimEnd().split('\n');
      html = `<div class="muted lastl">${esc(ls[ls.length - 1].replace(/^\S+ \S+ /, ''))}</div>`;
    }
  } catch (e) { html = ''; }
  if ($('#homerun')) $('#homerun').innerHTML = html;
}

// a Pick job that has not started: measure the particle on a micrograph of its Motion correction job (drag across a
// particle; the circle of the size set follows the pointer), then Start picking (a waiting job is queued)
async function stageSize(st, j) {
  st.className = 'stage';
  const mcId = +j.params.micrographs, mc = jobs.find(x => x.id === mcId);
  if (!mc) { st.innerHTML = ''; return; }
  const waiting = j.status === 'waiting', d0 = +j.params.diameter_a > 0 ? +j.params.diameter_a : null;
  st.innerHTML = `<div class="card pad sizer">
    <h3>${waiting ? 'How big is the particle?' : 'Particle size'}</h3>
    <p class="muted">Drag across a particle to measure it. The circle that follows the pointer is the size the picker looks for: it should just hold the particle's short side.</p>
    <div class="szrow">
      <figure class="szmic"><canvas id="szc" aria-label="micrograph: drag across a particle to measure it"></canvas><figcaption id="szcap">reading the micrographs…</figcaption></figure>
      <div class="szside">
        <div class="mpnav"><button id="szp" aria-label="previous micrograph">‹</button><input type="range" id="szr" min="1" max="1" value="1" aria-label="micrograph"><button id="szx" aria-label="next micrograph">›</button></div>
        <div class="lp"><label for="szlp">Low-pass filter</label><input type="range" id="szlp" min="0" max="60" step="1" value="20"><span id="szlpv">20 Å</span></div>
        <div id="szmdc"></div>
        <label class="szl" for="szd">Particle diameter (Å)</label>
        <input type="number" id="szd" min="10" step="1" value="${d0 || ''}" placeholder="drag across a particle">
        <div class="help">The particle's short dimension. Extraction uses 1.3 × this as the particle size unless you set its own.</div>
        <p><button class="${waiting ? 'go' : ''}" id="szgo" disabled>${waiting ? 'Start picking' : 'Save the size'}</button> <span class="err" id="szerr"></span></p>
        <div class="muted" id="szhint">${waiting ? (mc.status === 'finished' ? 'Picking starts at once: the micrographs are done.' : 'Picking starts when the micrographs are done.') : ''}</div>
      </div>
    </div></div>`;
  let rows = [], i = 0, img = null, px = 1, lp = 20, diam = d0, drag = null, hover = null, stem = '';
  try { lp = +(localStorage.getItem('celeris-lowpass') ?? 20); } catch (e) {}
  const c = $('#szc'), g = c.getContext('2d', {willReadFrequently: true}), din = $('#szd'), go = $('#szgo');
  let pxKnown = false;                               // the micrograph tools (web/mictools.js): measure, zoom, save image
  if (window.CelerisMicTools) CelerisMicTools.attach({el: c, apix: () => img && pxKnown ? px : 0, key: () => mc.name + ':' + stem, name: () => [mc.name, stem],
    full: () => stem ? {job: mc.name, stem, lowpass: lp} : null});
  const lpText = () => { $('#szlp').value = lp; $('#szlpv').textContent = lp ? lp + ' Å' : 'off'; };
  let base = null, szMd = null;                      // the filtered, stretched micrograph; circles are drawn over it
  const render = () => {
    if (!img) return;
    const W = img.naturalWidth, H = img.naturalHeight, sigma = lp ? 0.1874 * lp / px : 0;
    const r = CelerisMicDisplay.draw(c, img, {width: W, height: H, sigma, flatPx: CelerisMicDisplay.flatSigma(px, 0)});  // (web/micdisplay.js)
    if (szMd) szMd.update(r);
    base = g.getImageData(0, 0, W, H); draw();
  };
  const draw = () => {
    if (!base) return;
    g.putImageData(base, 0, 0);
    g.lineWidth = Math.max(1.5, c.width / 500);
    if (drag && drag.b) {                            // the measurement: the line and the circle it makes
      const [x0, y0] = drag.a, [x1, y1] = drag.b, r = Math.hypot(x1 - x0, y1 - y0) / 2;
      g.strokeStyle = css('--you'); g.setLineDash([]); g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
      g.beginPath(); g.arc((x0 + x1) / 2, (y0 + y1) / 2, r, 0, 2 * Math.PI); g.stroke();
      const fs = Math.max(14, c.width / 50);
      g.font = `600 ${fs}px ${css('--font') || 'sans-serif'}`; g.lineWidth = fs / 4; g.strokeStyle = 'rgba(0,0,0,.75)'; g.fillStyle = css('--you');
      const t = Math.round(2 * r * px) + ' Å', tx = (x0 + x1) / 2 + r + fs / 2, ty = (y0 + y1) / 2 + fs / 3;
      g.strokeText(t, tx, ty); g.fillText(t, tx, ty);
    } else if (hover && diam) {
      g.strokeStyle = css('--data'); g.setLineDash([6, 4]); g.beginPath(); g.arc(hover[0], hover[1], diam / 2 / px, 0, 2 * Math.PI); g.stroke(); g.setLineDash([]);
    }
  };
  const at = e => { const b = c.getBoundingClientRect(); return [(e.clientX - b.left) * c.width / b.width, (e.clientY - b.top) * c.height / b.height]; };
  const setDiam = v => { diam = v > 0 ? Math.round(v) : null; din.value = diam || ''; go.disabled = !diam || diam === d0 && !waiting; };
  c.addEventListener('pointerdown', e => { drag = {a: at(e), b: null}; c.setPointerCapture(e.pointerId); });
  c.addEventListener('pointermove', e => { if (drag) drag.b = at(e); else hover = at(e); draw(); });
  c.addEventListener('pointerup', e => {
    if (drag && drag.b) { const [x0, y0] = drag.a, [x1, y1] = drag.b, d = Math.hypot(x1 - x0, y1 - y0) * px; if (d > 4 * px) setDiam(d); }
    hover = drag && drag.b ? [(drag.a[0] + drag.b[0]) / 2, (drag.a[1] + drag.b[1]) / 2] : at(e); drag = null; draw();
  });
  c.addEventListener('pointerleave', () => { if (!drag) { hover = null; draw(); } });
  din.addEventListener('input', () => { diam = +din.value > 0 ? +din.value : null; go.disabled = !diam; draw(); });
  $('#szlp').oninput = e => { lp = +e.target.value; lpText(); try { localStorage.setItem('celeris-lowpass', lp); } catch (er) {} render(); };
  szMd = CelerisMicDisplay.controls($('#szmdc'), render);
  lpText();
  const show = async k => {
    if (!rows.length) return;
    i = Math.max(1, Math.min(rows.length, k)); $('#szr').max = rows.length; $('#szr').value = i;
    const r = rows[i - 1]; stem = r.stem;
    $('#szcap').textContent = `${i} of ${rows.length} · ${r.stem}`;
    const q = `job=${encodeURIComponent(mc.name)}&stem=${encodeURIComponent(r.stem)}`;
    const im = new Image();
    const det = api('/api/project/micdetail?' + q).catch(() => null);
    im.onload = async () => {
      const d = await det;
      if (stem !== r.stem) return;
      px = (d && d.apix ? d.apix : 1) * (d && d.shape ? d.shape[1] / im.naturalWidth : 1); pxKnown = !!(d && d.apix && d.shape);
      img = im; render();
    };
    micNote($('#szc'), mc.name, r.stem, im, () => stem === r.stem);
    CelerisMicImg.show(im, withProject('/api/project/micraw.png?' + q), 'size');   // (web/micimg.js)
  };
  $('#szp').onclick = () => show(i - 1); $('#szx').onclick = () => show(i + 1); $('#szr').oninput = e => show(+e.target.value);
  const poll = async () => {                          // micrographs appear as Motion correction makes them
    if (current !== j.name || !document.body.contains(c)) return;
    let d = null;
    try { d = await micsOf(mc.name); } catch (e) {}
    if (current !== j.name || !document.body.contains(c)) return;   // (the page was left while it asked)
    const n = d && d.rows ? d.rows.length : 0;
    if (n > rows.length) { const first = !rows.length; rows = d.rows; $('#szr').max = n; if (first) show(1); }
    if (!n) $('#szcap').textContent = mc.status === 'finished' ? 'Motion correction made no micrographs.' : 'Micrographs appear here as Motion correction makes them.';
    // until Motion correction has ended: queued / waiting ones make micrographs later (only 'running' stopped the
    // page of a Pick queued on a MotionCtf not started yet at its first look)
    if (d && ['queued', 'waiting', 'running'].includes(d.status)) setTimeout(poll, 8000);
  };
  poll();
  go.onclick = async () => {
    go.disabled = true; $('#szerr').textContent = '';
    try { const d = await api('/api/project/settings', {job: j.name, settings: {diameter_a: diam}, rev: j.edit_rev}); current = d.job; await load(); showJob(d.job, false); }
    catch (e) { $('#szerr').textContent = e.message; go.disabled = false; }
  };
  setDiam(d0); if (waiting) go.disabled = !diam;
}
