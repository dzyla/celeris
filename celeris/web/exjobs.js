// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Exemplar's Jobs tab (web/exemplar.js mounts it in the right panel): long model tools started as jobs of the project's
// queue on the model as edited now (celeris/exemplarjobs.py; the worker's ops launch_job, launched_jobs, job_result,
// job_ghost, job_take, job_state), followed here while Exemplar stays open, their results brought back as layers and
// proposals: Find unexplained density -> its blobs (Go to, Build > Blobs' list) and its z map as the difference-map layer;
// Refine the whole model -> the refined model as a green ghost, taken per residue, per chain or all (one undoable edit
// each; residues edited since the start left as they are unless taken one by one); Validate -> the full report's numbers
// and its residues with problems; Build model (Structor) -> a new model built from the map alone (a dialog: the sample's
// sequences or none, resolution, GPU), its progress and stage models as they are written (each shown beside the working
// model in its colour), then the C-alpha trace, the built and the refined model loaded into Versions (show, colour,
// restore: one undoable edit). Statuses come from the page's job list (dash.js jobs); a running Structor build's stages
// are asked for every few seconds (op structor_stages, one small file read).
//   CelerisExJobs.mount(el, {job, ed: () => editor, goTi(r), jobs: () => rows, refresh() (the list again), api, mapctl: () => ctl, trace: () => T,
//                            msg(text, err), onTook(out)}) -> {refresh(), shown(v), close()}
(function () {
'use strict';
const STYLE = `
.exj { display: flex; flex-direction: column; gap: 10px; }
.exj-k { background: var(--well); border-radius: 9px; padding: 8px 10px; display: flex; flex-direction: column; gap: 5px; }
.exj-k .h { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.exj-k .h b { font-size: 12.5px; } .exj-k .w { color: var(--ink2); font-size: 11.5px; line-height: 1.35; }
.exj-k .o { display: flex; flex-wrap: wrap; gap: 4px 10px; font-size: 11.5px; color: var(--ink2); }
.exj-k .o label { display: inline-flex; gap: 4px; align-items: center; cursor: pointer; }
.exj-l { display: flex; flex-direction: column; gap: 4px; }
.exj-e { border: 1px solid var(--line); border-radius: 9px; padding: 6px 8px; display: flex; flex-direction: column; gap: 4px; }
.exj-e.sel { border-color: var(--data); }
.exj-e .t { display: flex; justify-content: space-between; gap: 6px; font-size: 12px; min-width: 0; }
.exj-e .t b { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; } .exj-e .t .s { flex: none; white-space: nowrap; }
.exj-e .s { color: var(--ink2); font-size: 11.5px; }
.exj-e .s.run { color: var(--you); } .exj-e .s.bad { color: var(--serious); } .exj-e .s.ok { color: var(--good); }
.exj-e .a { display: flex; flex-wrap: wrap; gap: 4px; } .exj-e .a button { padding: 3px 8px; font-size: 11.5px; }
.exj-r { display: flex; flex-direction: column; gap: 6px; font-size: 11.5px; }
.exj-r table { border-collapse: collapse; width: 100%; } .exj-r td, .exj-r th { padding: 1px 4px; text-align: right; font-variant-numeric: tabular-nums; }
.exj-r td:first-child, .exj-r th:first-child { text-align: left; color: var(--ink2); }
.exj-r .better { color: var(--good); } .exj-r .worse { color: var(--serious); }
.exj-r ul { margin: 0; padding: 0; list-style: none; max-height: 14em; overflow-y: auto; overscroll-behavior: contain; }
.exj-r li { display: flex; gap: 6px; align-items: baseline; padding: 1px 0; } .exj-r li a { color: var(--data); cursor: pointer; white-space: nowrap; }
.exj-r li .m { color: var(--ink3); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; flex: 1 1 auto; }
.exj-r li button { padding: 0 6px; font-size: 11px; }
.exj-r .ed { color: var(--you); }
.exj-st { display: flex; flex-direction: column; gap: 3px; font-size: 11.5px; }
.exj-st .r { display: grid; grid-template-columns: 12px minmax(0, 1fr) auto auto; gap: 6px; align-items: center; }
.exj-st .r i { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
.exj-st .r span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.exj-st .r label { display: inline-flex; gap: 3px; align-items: center; cursor: pointer; color: var(--ink2); }
.exj-st .r button { padding: 1px 7px; font-size: 11px; }
.exj-st .p { color: var(--you); } .exj-st .w { color: var(--ink2); }
.exj-dlg { position: fixed; inset: 0; background: rgba(0, 0, 0, .45); display: flex; align-items: center; justify-content: center; z-index: 60; }
.exj-dlg > div { background: var(--bg, #1b1d22); color: var(--ink, #e8e8e8); border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px;
  width: min(520px, 94vw); max-height: 88vh; overflow-y: auto; display: flex; flex-direction: column; gap: 9px; font-size: 12.5px; }
.exj-dlg h3 { margin: 0; font-size: 14px; } .exj-dlg .m { color: var(--ink2); font-size: 11.5px; line-height: 1.4; }
.exj-dlg label.o { display: flex; gap: 6px; align-items: baseline; cursor: pointer; }
.exj-dlg table { border-collapse: collapse; font-size: 11.5px; } .exj-dlg td, .exj-dlg th { padding: 1px 8px 1px 0; text-align: left; }
.exj-dlg .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.exj-dlg input[type=number], .exj-dlg input[type=text] { width: 7em; }
.exj-dlg .b { display: flex; gap: 8px; justify-content: flex-end; }
`;
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const isNum = v => typeof v === 'number' && isFinite(v);
const num = (v, d = 2) => isNum(v) ? v.toFixed(d) : '–';
const span = s => s < 90 ? `${Math.round(s)} s` : s < 3600 ? `${Math.round(s / 60)} min` : `${Math.floor(s / 3600)} h ${String(Math.floor(s % 3600 / 60)).padStart(2, '0')} min`;
const RUNNING = ['starting', 'queued', 'waiting', 'running'];
// the settings each kind offers (exemplarjobs.USER_SETTINGS): [name, label, default]
const OPTS = {unexplained: [['use_halves', 'half maps\' mean', true], ['local_filter', 'local-resolution filter', true]],
  refine: [['rotamers', 'rotamers', true], ['peptide_flips', 'peptide flips', true], ['adp', 'B factors', true]],
  validate: [['q_scores', 'Q-scores', true]]};
const VLAB = {q_mean: ['Q', 3], q_expected: ['Q expected', 3], cc_mask: ['CC_mask', 3], cc_volume: ['CC_volume', 3],
  'map_model_masked_0.5_a': ['map-model FSC 0.5 (Å)', 2], 'map_model_masked_0.143_a': ['map-model FSC 0.143 (Å)', 2],
  rama_favoured_pct: ['Rama favoured %', 2], rama_outliers_pct: ['Rama outliers %', 2], rotamer_outliers_pct: ['Rotamer outliers %', 2],
  clash_score: ['Clashscore', 2], heavy_contacts: ['Heavy-atom contacts / 1000 (no clashscore)', 2], cablam_outliers_pct: ['CaBLAM outliers %', 2],
  cablam_ca_outliers_pct: ['Cα geometry outliers %', 2], emringer_score: ['EMRinger', 2], bond_rmsd: ['Bonds rmsd (Å)', 4],
  angle_rmsd: ['Angles rmsd (°)', 2], cbeta_outliers: ['Cβ outliers', 0], cis_peptides: ['cis peptides', 0], twisted_peptides: ['twisted peptides', 0]};

function style() {
  if (document.getElementById('exj-style')) return;
  const s = document.createElement('style'); s.id = 'exj-style'; s.textContent = STYLE; document.head.appendChild(s);
}

function mount(el, o) {
  style();
  let alive = true, L = [], kinds = null, sel = null, res = {}, ghost = null, ghostFor = '', busy = false, isShown = false, timer = 0;
  const ed = () => o.ed();
  const call = (op, body = {}) => { const e = ed(); if (!e) return Promise.reject(new Error('the editor is starting')); return e.call(op, body); };
  const say = (t, err) => { if (o.msg) o.msg(t, err); };
  const row = name => ((o.jobs ? o.jobs() : []) || []).find(x => x.name === name) || null;
  // (a job just queued is not in the list until the page's next poll: 'starting', and the list asked for at once)
  const statusOf = e => { const r = row(e.job); return r ? r.status : 'starting'; };
  let askedAt = 0;
  const refreshList = () => { if (o.refresh && Date.now() - askedAt > 3000) { askedAt = Date.now(); Promise.resolve(o.refresh()).then(() => draw()).catch(() => {}); } };
  const load = async () => {
    try { const out = await call('launched_jobs'); L = (out.jobs || []).slice().reverse(); kinds = out.kinds || kinds; draw(); }
    catch (e) { if (!kinds) el.innerHTML = `<p class="ex-muted">${esc(e.message)}</p>`; }
  };
  const settingsOf = k => { const s = {}; el.querySelectorAll(`[data-exjo^="${k}:"]`).forEach(x => { s[x.dataset.exjo.split(':')[1]] = x.checked; }); return s; };
  const start = async (k, given) => {
    if (busy) return;
    if (k === 'structor' && !given) { structorDialog(); return; }
    busy = true; draw();
    try {
      const out = await call('launch_job', {kind: k, settings: given || settingsOf(k)});
      const e = out.launched; L.unshift(e); askedAt = 0; refreshList();
      say(k === 'structor' ? `${kinds[k].name}: job ${e.job} queued on the map; its stage models come here as they are written, then into Versions`
        : `${kinds[k].name}: job ${e.job} queued on the model with ${e.edits} edit${e.edits === 1 ? '' : 's'}; Exemplar stays open, its result comes back here`);
      if (k === 'structor') { sel = e.job; stagesTick(true); }
    } catch (e) { say(`${(kinds && kinds[k] && kinds[k].name) || k}: ${e.message}`, true); }
    finally { busy = false; draw(); }
  };
  const cancel = async e => {
    const r = row(e.job); if (!r) return;
    try {
      if (r.status === 'running') await o.api('/api/project/stop', {job: e.job});
      else await o.api('/api/project/cancel', {job: e.job, rev: r.edit_rev ?? r.rev});
      say(`${e.job}: stopped`);
    } catch (x) { say(`${e.job}: ${x.message}`, true); }
  };
  const setState = async (e, state) => {
    try { const out = await call('job_state', {launched: e.job, state}); Object.assign(e, out.entry); } catch (x) { say(x.message, true); }
    if (state !== 'accepted' && ghostFor === e.job) showGhost(e, false);
    draw();
  };
  const asking = new Map();                             // job -> its job_result request in flight
  const result = async e => {
    if (res[e.job]) return res[e.job];
    if (!asking.has(e.job)) asking.set(e.job, call('job_result', {launched: e.job}).finally(() => asking.delete(e.job)));
    const out = await asking.get(e.job);
    res[e.job] = out.result; return out.result;
  };
  const open = async e => {
    sel = sel === e.job ? null : e.job; draw();
    if (sel && statusOf(e) === 'finished') { try { await result(e); } catch (x) { res[e.job] = {error: x.message}; } draw(); }
  };
  // ---------------------------------------------------------------- per kind
  const showBlobs = async e => {
    const r = await result(e), E = ed(); if (!E || !r.blobs) return;
    E.setBlobs(Object.assign({}, r, {seconds: r.seconds}));
    const m = o.mapctl ? o.mapctl() : null;
    if (m && m.panel && !(m.panel.maps || []).some(x => x.key === '__diff') && m.second) m.second('__diff');
    if (r.blobs.length) E.goBlob(0);
    say(`${r.n_blobs} blobs of job ${r.from_job} (the model with ${r.edits_at_launch} edits): the difference map is a layer of the Maps tab; g goes to the next blob`);
  };
  const showGhost = async (e, on = true) => {
    const E = ed(); if (!E) return;
    if (!on) { E.jobGhost(null); ghost = null; ghostFor = ''; draw(); return; }
    try { const out = await call('job_ghost', {launched: e.job, moved_a: 0.5}); ghost = out.ghost; ghostFor = e.job; E.jobGhost(ghost); }
    catch (x) { say(x.message, true); }
    draw();
  };
  const take = async (e, body, what) => {
    if (busy) return; busy = true;
    try {
      const out = await call('job_take', Object.assign({launched: e.job}, body));
      const E = ed(); if (E && E.applied) E.applied(out);
      const sk = (out.skipped_edited || []).length;
      say(`${out.what || what}${out.entry ? '' : ': nothing changed'}${sk ? ` · ${sk} residue${sk > 1 ? 's' : ''} edited since the job started left as they are` : ''}${(out.kept || []).length ? ` · ${out.kept.length} with other atoms kept` : ''} (Ctrl+Z takes it back)`);
      if (ghostFor === e.job) await showGhost(e, true);           // (the residues taken now match: the list follows)
      if (o.onTook) o.onTook(out);
    } catch (x) { say(`${what}: ${x.message}`, true); }
    finally { busy = false; draw(); }
  };
  // ---------------------------------------------------------------- Structor: the dialog, the stages, Versions
  const SCOL = {trace: '#f5c242', built: '#c792ea', refined: '#7ee08a', pruned: '#9a9a9a'};
  const stg = {};                                       // job -> its structor_stages answer
  const loadedVer = {};                                 // job -> true once its stage models are in Versions
  const structorDialog = async () => {
    let opt;
    try { opt = await call('structor_options'); } catch (x) { say(`Build model (Structor): ${x.message}`, true); return; }
    const C = opt.components || [], has = C.length > 0;
    const d = document.createElement('div'); d.className = 'exj-dlg'; d.id = 'exjsdlg';
    d.innerHTML = `<div role="dialog" aria-label="Build model (Structor)"><h3>Build model (Structor)</h3>
      <div class="m">A new atomic model built from the map alone: networks find the C-alphas and link them into chains, the
        sequences are threaded on (or none), the backbone and side chains are built and the model refined. Your working model
        is not changed: the C-alpha trace, the built and the refined model come into Versions, to show beside it or restore.
        A built model must be checked residue by residue.</div>
      ${opt.mirrored ? '<div class="m" style="color:var(--serious)">This model sits in the mirrored map: Structor builds in the map as it is (flip the map\'s hand first).</div>' : ''}
      <div><b>Sequences</b>
        <label class="o"><input type="radio" name="exjsq" value="sample" ${has ? 'checked' : 'disabled'}><span>the sample's protein sequences${has ? '' : ' (none: Project → Sample, Add FASTA…)'}</span></label>
        <label class="o"><input type="radio" name="exjsq" value="none" ${has ? '' : 'checked'}><span>none (sequence-free): residue names are the network's guesses, marked as such</span></label></div>
      ${has ? `<table><tr><th>Component</th><th>Chains</th><th>Copies</th><th>Residues</th></tr>${C.map(c => `<tr><td>${esc(c.name)}</td><td>${esc((c.chains || []).join(', ') || '–')}</td><td>${c.copies}</td><td>${c.length}</td></tr>`).join('')}</table>` : ''}
      <div class="row" id="exjsfree"><span>Sequence-free names</span><select id="exjsty"><option value="predicted">the network's guesses</option><option value="ala">poly-Ala</option></select></div>
      <div class="row"><label>Map resolution (Å) <input type="number" id="exjsres" min="1" max="20" step="0.05" value="${isNum(opt.resolution_a) ? opt.resolution_a.toFixed(2) : ''}"></label>
        <label>GPU <input type="text" id="exjsgpu" value="auto" title="auto: a free GPU of the queue; a number (nvidia-smi's) for that one"></label></div>
      <div class="row"><label class="o"><input type="checkbox" id="exjsref" checked>refine</label><label class="o"><input type="checkbox" id="exjssc" checked>side chains</label></div>
      <div class="m">Networks: ${esc(opt.weights)} (trained on ${esc(opt.trained_on)})${opt.weights_installed ? '' : ' - downloaded when the job starts'}.</div>
      <div class="b"><button type="button" id="exjsno">Cancel</button><button type="button" class="go" id="exjsgo">Queue the build</button></div></div>`;
    document.body.appendChild(d);
    const free = () => { const v = (d.querySelector('[name=exjsq]:checked') || {}).value; d.querySelector('#exjsfree').style.display = v === 'none' ? '' : 'none'; };
    d.querySelectorAll('[name=exjsq]').forEach(x => x.onchange = free); free();
    const close = () => d.remove();
    d.querySelector('#exjsno').onclick = close;
    d.onclick = ev => { if (ev.target === d) close(); };
    d.querySelector('#exjsgo').onclick = () => {
      const sq = (d.querySelector('[name=exjsq]:checked') || {}).value || 'none';
      const S = {sequences: sq, seqfree_types: d.querySelector('#exjsty').value, refine: d.querySelector('#exjsref').checked,
        side_chains: d.querySelector('#exjssc').checked, gpus: d.querySelector('#exjsgpu').value.trim() || 'auto'};
      const r = parseFloat(d.querySelector('#exjsres').value); if (isFinite(r) && r > 0) S.resolution_a = r;
      close(); start('structor', S);
    };
  };
  const stageKey = (e, k) => `st:${e.job}:${k}`;
  const askStages = async (e, ghosts = false) => {
    const out = await call('structor_stages', {launched: e.job, ghosts});
    stg[e.job] = Object.assign({}, stg[e.job] || {}, out); return out;
  };
  const loadVersions = async e => {
    if (loadedVer[e.job]) return;
    loadedVer[e.job] = true;
    try {
      const out = await call('structor_load', {launched: e.job});
      const E = ed(); if (E && E.versionsChanged) E.versionsChanged(out.versions);
      // (the stages shown while it ran become their versions: the same colour)
      if (E) for (const v of out.added || []) if (E.overlayShown(stageKey(e, v.stage))) { E.overlayModel(stageKey(e, v.stage), null); await E.showVersion(v.id, true); }
      await askStages(e);
      const n = (out.added || []).length;
      if (n) say(`${e.job}: ${n} stage model${n === 1 ? '' : 's'} in Versions (Show beside the working model, Restore to make one the working model)`);
    } catch (x) { loadedVer[e.job] = false; say(`${e.job}: ${x.message}`, true); }
    draw();
  };
  const toggleStage = async (e, k, on) => {
    const E = ed(); if (!E) return;
    const S = stg[e.job] || {}, x = (S.stages || []).find(q => q.key === k); if (!x) return;
    if (x.version) { await E.showVersion(x.version, on); draw(); return; }
    if (!on) { E.overlayModel(stageKey(e, k), null); draw(); return; }
    const out = await askStages(e, true), y = (out.stages || []).find(q => q.key === k);
    if (y && y.ghost) E.overlayModel(stageKey(e, k), Object.assign({}, y.ghost, {color: SCOL[k] || '#f5c242'}));
    draw();
  };
  let liveOn = {};
  const toggleLive = (e, on) => { liveOn[e.job] = on; const E = ed(); if (!E) return; const lv = (stg[e.job] || {}).live;
    E.overlayModel(`live:${e.job}`, on && lv ? {xyz: lv.xyz, pairs: lv.pairs, color: '#ffffff', alpha: 0.9} : null); draw(); };
  const stagesHtml = e => {
    const S = stg[e.job], E = ed(), st = statusOf(e);
    if (!S) return RUNNING.includes(st) || st === 'finished' ? '<div class="exj-st"><span class="w">reading its stages…</span></div>' : '';
    const P = S.progress || {}, lv = S.live;
    const prog = RUNNING.includes(st) ? `<span class="p">${P.label ? `${esc(P.label)}${P.step ? ` (step ${P.step} of ${P.of})` : ''}${isNum(P.left_s) ? ` · about ${span(P.left_s)} left` : ''}` : esc(st)}</span>` : '';
    const rows = (S.stages || []).map(x => { const shown = E ? (x.version ? E.versionShown(x.version) : E.overlayShown(stageKey(e, x.key))) : false;
      return `<div class="r"><i style="background:${SCOL[x.key] || '#ccc'}"></i><span title="${esc(x.file || '')}">${esc(x.label)} · ${x.residues ?? '–'} residues${x.version ? ` · version ${x.version}` : ''}</span>
        <label><input type="checkbox" data-exjsg="${esc(x.key)}" ${shown ? 'checked' : ''}>Show</label>
        ${x.version ? `<button type="button" data-exjsr="${x.version}" ${x.key === 'trace' || x.key === 'pruned' ? 'disabled title="C-alphas only: the editor\'s restraints need a backbone"' : 'title="make this model the working model (one edit: Ctrl+Z returns)"'}>Use</button>` : '<span></span>'}</div>`; }).join('');
    const N = S.numbers || {};
    const nums = st === 'finished' && Object.keys(N).length ? `<div class="w">${N.residues_built ?? '–'} residues in ${N.chains ?? '–'} chains${isNum(N.sequence_coverage) ? ` · ${Math.round(100 * N.sequence_coverage)} % of the sequence` : S.mode === 'sequence-free' ? ' · sequence-free: names are guesses' : ''}${isNum(N.cc_mask) ? ` · CC_mask ${num(N.cc_mask, 3)}` : ''}${isNum(N.q_mean) ? ` · Q ${num(N.q_mean, 3)}` : ''}</div>` : '';
    const live = RUNNING.includes(st) && lv ? `<div class="r"><i style="background:#fff"></i><span>refining: ${esc(lv.label || '')}</span><label><input type="checkbox" data-exjsl ${liveOn[e.job] ? 'checked' : ''}>Show</label><span></span></div>` : '';
    return `<div class="exj-st">${prog}${S.mode ? `<span class="w">${esc(S.mode)}${S.mode === 'sequence-free' ? ' (residue names are the network\'s guesses)' : ''}</span>` : ''}${rows || (RUNNING.includes(st) ? '<span class="w">no stage model yet</span>' : '')}${live}${nums}
      ${st === 'finished' ? '<span class="w">A built model must be checked residue by residue before use.</span>' : ''}</div>`;
  };
  let stT = 0;
  const stagesTick = async (now = false) => {
    clearTimeout(stT);
    if (!alive) return;
    const want = L.filter(e => e.kind === 'structor' && (RUNNING.includes(statusOf(e)) || (statusOf(e) === 'finished' && (!stg[e.job] || !loadedVer[e.job]))));
    for (const e of want) {
      try {
        const S = await askStages(e);
        const E = ed();
        if (E && liveOn[e.job] && S.live) E.overlayModel(`live:${e.job}`, {xyz: S.live.xyz, pairs: S.live.pairs, color: '#ffffff', alpha: 0.9});
        if (E && !RUNNING.includes(S.status)) E.overlayModel(`live:${e.job}`, null);
        if (S.status === 'finished') await loadVersions(e);
      } catch (x) { /* asked again next time */ }
    }
    const E0 = ed();                                    // (a build stopped or failed between two polls: its live model off)
    if (E0) for (const e of L) if (e.kind === 'structor' && !RUNNING.includes(statusOf(e)) && E0.overlayShown(`live:${e.job}`)) { E0.overlayModel(`live:${e.job}`, null); liveOn[e.job] = false; }
    if (want.length && isShown) draw();
    stT = setTimeout(stagesTick, want.length ? 4000 : 8000);
  };
  const chainsOf = () => { const T = o.trace ? o.trace() : null; if (!T || !T.residues) return []; return [...new Set(T.residues.chain || [])]; };
  const keyOf = r => { const T = o.trace ? o.trace() : null; return T && T.residues ? String(T.residues.key[r] || r).replace(/:/g, ' ') : String(r); };
  const resultHtml = e => {
    const r = res[e.job];
    if (!r) return '<div class="ex-muted">reading the result…</div>';
    if (r.error) return `<div class="s bad">${esc(r.error)}</div>`;
    const since = r.edits_now !== r.edits_at_launch ? ` <span class="ed">(${r.edits_now - r.edits_at_launch > 0 ? r.edits_now - r.edits_at_launch : 'some'} edits since: the result is of the model as it was)</span>` : '';
    const warn = (r.warnings || []).length ? `<div class="ex-muted">${r.warnings.slice(0, 3).map(esc).join('<br>')}</div>` : '';
    if (r.kind === 'unexplained') {
      const B = r.blobs || [];
      return `<div class="exj-r"><div><b>${r.n_blobs} blob${r.n_blobs === 1 ? '' : 's'}</b> · ${r.counted} counted · ${r.halves ? 'tested on the half maps' : 'no half maps'}${since}</div>
        <div class="a"><button type="button" data-exja="blobs">Show blobs and the layer</button></div>
        <ul>${B.slice(0, 30).map((b, k) => `<li><a data-exjb="${k}">#${b.id}</a><span class="m">${esc(b.class)}${b.reproducible ? ', both halves' : ''} · z ${num(b.peak_z, 1)} · ${num(b.volume_a3, 0)} Å³${b.residues && b.residues.length ? ' · near ' + esc(b.residues.slice(0, 2).join(', ')) : ''}</span></li>`).join('')}</ul>${warn}</div>`;
    }
    if (r.kind === 'refine') {
      const rows = (r.numbers || []).map(n => { const d = isNum(n.after) && isNum(n.before) ? n.after - n.before : null;
        const cls = d === null || Math.abs(d) < 0.5 * Math.pow(10, -n.digits) ? '' : d * n.dir > 0 ? 'better' : 'worse';
        return `<tr><td>${esc(n.label)}</td><td>${num(n.before, n.digits)}</td><td class="${cls}">${num(n.after, n.digits)}</td></tr>`; }).join('');
      const g = ghostFor === e.job ? ghost : null, mv = g ? g.moved || [] : [], eds = new Set(g ? g.edited_since || [] : []);
      return `<div class="exj-r"><div>the edited model → refined${since}</div><table><tr><th></th><th>edited</th><th>refined</th></tr>${rows}</table>
        <div class="a"><button type="button" data-exja="ghost">${g ? 'Hide' : 'Show'} the refined model</button>
          <button type="button" data-exja="all" title="every residue as the job refined it, as one edit (Ctrl+Z takes it back); residues edited since the job started stay as they are">Take all</button>
          <button type="button" data-exja="reject" title="keep the model as it is; the job stays in the project">Reject</button></div>
        ${chainsOf().length > 1 ? `<div class="a">${chainsOf().slice(0, 24).map(ch => `<button type="button" data-exjc="${esc(ch)}" title="chain ${esc(ch)} as the job refined it (one edit)">Take ${esc(ch)}</button>`).join('')}</div>` : ''}
        ${g ? `<div>${mv.length} residue${mv.length === 1 ? '' : 's'} differ by more than ${num(g.moved_a, 1)} Å${eds.size ? ` · <span class="ed">${eds.size} edited since the start (marked)</span>` : ''}</div>
          <ul>${mv.slice(0, 80).map(x => `<li><a data-exjr="${x.residue}">${esc(String(x.key).replace(/:/g, ' '))}</a><span class="m${eds.has(x.residue) ? ' ed' : ''}">${num(x.d, 1)} Å${eds.has(x.residue) ? ' · edited since' : ''}</span><button type="button" data-exjt="${x.residue}" title="this residue as the job refined it (one edit)">Take</button></li>`).join('')}</ul>` : ''}${warn}</div>`;
    }
    if (r.kind === 'validate') {
      const N = r.numbers || {};
      const rows = Object.keys(VLAB).filter(k => N[k] !== undefined && N[k] !== null).map(k => `<tr><td>${esc(VLAB[k][0])}</td><td>${num(N[k], VLAB[k][1])}</td></tr>`).join('');
      const R = r.residues || [];
      return `<div class="exj-r"><div>the full report of the model with ${r.edits_at_launch} edits${since}</div><table>${rows}</table>
        <div>${r.n_residues} residue${r.n_residues === 1 ? '' : 's'} with problems, worst first</div>
        <ul>${R.slice(0, 80).map(x => `<li>${x.residue >= 0 ? `<a data-exjr="${x.residue}">${esc(x.key.replace(/:/g, ' '))}</a>` : `<span>${esc(x.key.replace(/:/g, ' '))}</span>`}<span class="m">${esc(x.problems.map(p => p.text).join('; '))}</span></li>`).join('')}</ul>
        <div class="a"><button type="button" data-exja="dismiss">Dismiss</button></div>${warn}</div>`;
    }
    return '';
  };
  const statusHtml = e => {
    const st = statusOf(e), t = e.time ? Date.now() / 1000 - e.time : 0;
    if (RUNNING.includes(st)) return `<span class="s run">${esc(st)}${st === 'running' || st === 'queued' ? ` · ${span(Math.max(0, t))}` : ''}</span>`;
    if (st === 'finished') return `<span class="s ok">finished${e.state && e.state !== 'open' ? ' · ' + esc(e.state) : ''}</span>`;
    return `<span class="s bad">${esc(st)}</span>`;
  };
  const draw = () => {
    if (!alive) return;
    const K = kinds || {};
    const cards = Object.entries(K).map(([k, v]) => `<div class="exj-k"><div class="h"><b>${esc(v.name)}</b><button type="button" data-exjs="${k}" ${busy || !ed() ? 'disabled' : ''}>${k === 'structor' ? 'Start…' : 'Start'}</button></div>
      <div class="w">${esc(v.what)}</div>${(OPTS[k] || []).length ? `<div class="o">${OPTS[k].map(([n, l, d]) => `<label><input type="checkbox" data-exjo="${k}:${n}" ${(window._exjOpts || {})[`${k}:${n}`] ?? d ? 'checked' : ''}>${esc(l)}</label>`).join('')}</div>` : ''}</div>`).join('');
    const list = L.map(e => `<div class="exj-e${sel === e.job ? ' sel' : ''}" data-exje="${esc(e.job)}"><div class="t"><b title="${esc(e.job)}">${esc(e.job)}</b>${statusHtml(e)}</div>
      <div class="s">${esc((K[e.kind] || {}).name || e.type)} · ${e.kind === 'structor' ? 'built from the map' : `the model with ${e.edits} edit${e.edits === 1 ? '' : 's'}`}</div>
      ${e.kind === 'structor' ? stagesHtml(e) : ''}
      <div class="a">${statusOf(e) === 'finished' && e.kind !== 'structor' ? `<button type="button" data-exjv="${esc(e.job)}">${sel === e.job ? 'Fold' : 'Result'}</button>` : ''}
        ${RUNNING.includes(statusOf(e)) && statusOf(e) !== 'starting' ? `<button type="button" data-exjx="${esc(e.job)}">${statusOf(e) === 'running' ? 'Stop' : 'Cancel'}</button>` : ''}
        <button type="button" data-exjp="${esc(e.job)}" title="the job's page (report, log, files) in a new tab">Job page</button></div>
      ${sel === e.job && statusOf(e) === 'finished' ? resultHtml(e) : ''}</div>`).join('');
    el.innerHTML = `<div class="exj"><div class="ex-muted">Each runs as a job of the project's queue on the model as it is now (your accepted edits); Exemplar stays open and the result comes back here.</div>
      ${cards}<div class="ex-sub">Started here</div><div class="exj-l">${list || '<span class="ex-muted">None yet.</span>'}</div></div>`;
    el.querySelectorAll('[data-exjo]').forEach(x => x.onchange = () => { (window._exjOpts = window._exjOpts || {})[x.dataset.exjo] = x.checked; });
    el.querySelectorAll('[data-exjs]').forEach(b => b.onclick = () => start(b.dataset.exjs));
    const E_ = n => L.find(e => e.job === n);
    el.querySelectorAll('[data-exjv]').forEach(b => b.onclick = () => open(E_(b.dataset.exjv)));
    el.querySelectorAll('[data-exjx]').forEach(b => b.onclick = () => cancel(E_(b.dataset.exjx)));
    el.querySelectorAll('[data-exjp]').forEach(b => b.onclick = () => window.open(`/project#${encodeURIComponent(b.dataset.exjp.slice(0, 3))}`, '_blank'));
    el.querySelectorAll('[data-exje]').forEach(box => { const se = E_(box.dataset.exje); if (!se || se.kind !== 'structor') return;
      box.querySelectorAll('[data-exjsg]').forEach(x => x.onchange = () => toggleStage(se, x.dataset.exjsg, x.checked).catch(y => say(y.message, true)));
      box.querySelectorAll('[data-exjsr]').forEach(b => b.onclick = () => { const E = ed(); if (E && E.restoreVersion) E.restoreVersion(+b.dataset.exjsr); });
      box.querySelectorAll('[data-exjsl]').forEach(x => x.onchange = () => toggleLive(se, x.checked)); });
    const e = sel ? E_(sel) : null;
    if (!e) return;
    const box = el.querySelector(`[data-exje="${CSS.escape(e.job)}"]`); if (!box) return;
    box.querySelectorAll('[data-exja]').forEach(b => b.onclick = () => {
      const a = b.dataset.exja;
      if (a === 'blobs') showBlobs(e).catch(x => say(x.message, true));
      else if (a === 'ghost') showGhost(e, ghostFor !== e.job);
      else if (a === 'all') take(e, {all: true}, 'Take all');
      else if (a === 'reject') setState(e, 'rejected');
      else if (a === 'dismiss') setState(e, 'dismissed');
    });
    box.querySelectorAll('[data-exjc]').forEach(b => b.onclick = () => take(e, {chains: [b.dataset.exjc]}, `Take chain ${b.dataset.exjc}`));
    box.querySelectorAll('[data-exjt]').forEach(b => b.onclick = () => take(e, {residues: [+b.dataset.exjt], include_edited: true}, `Take ${keyOf(+b.dataset.exjt)}`));
    box.querySelectorAll('[data-exjr]').forEach(a => a.onclick = () => o.goTi(+a.dataset.exjr));
    box.querySelectorAll('[data-exjb]').forEach(a => a.onclick = async () => { const E = ed(); if (!E) return; await showBlobs(e).catch(() => {}); E.goBlob(+a.dataset.exjb); });
  };
  // the statuses follow the page's job list (redrawn when one changed, while the tab is shown)
  let sig = '';
  const tick = () => {
    if (!alive) return;
    const now = L.map(e => `${e.job}:${statusOf(e)}`).join('|');
    if (L.some(e => !row(e.job))) refreshList();
    const se = sel && L.find(e => e.job === sel);        // (the open entry's job just finished: its result read)
    if (se && !res[se.job] && statusOf(se) === 'finished') result(se).catch(x => { res[se.job] = {error: x.message}; }).then(() => draw());
    if (isShown && (now !== sig || L.some(e => RUNNING.includes(statusOf(e))))) { sig = now; draw(); }
    timer = setTimeout(tick, 2000);
  };
  draw(); load().then(() => stagesTick()); tick();
  return {
    refresh: load,
    structorDialog: () => structorDialog(),
    stages: n => stg[n] || null,
    shown(v) { isShown = !!v; if (v) { draw(); if (!kinds) load(); } },
    get list() { return L.slice(); },
    result: n => res[n] || null,
    close() { alive = false; clearTimeout(timer); clearTimeout(stT); const E = ed(); if (E && E.jobGhost) E.jobGhost(null); },
  };
}
window.CelerisExJobs = {mount};
})();
