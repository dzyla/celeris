// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Project > Compute & storage (docs/clusters.md, docs/scratch.md, docs/gpu-locks.md): where jobs run and the fast disk they copy particle
// images to. This machine: its GPUs as the queue sees them, jobs per GPU, the scratch disk (scratch_api.py: one
// setting, for all projects in lanes.yaml's local lane or for this project in project.json). Project storage: storage.js. Clusters: the cluster
// lanes (lanes.py, cluster.py): add / edit / test / delete. Also a job form's "Run on" (this machine or a cluster
// lane, with the job's own resources). Uses dash.js's globals ($, api, esc, current, renderList, PATHFIELDS).
let LANES = null;                        // GET /api/project/lanes: {local, lanes, kinds, fields, kind_names, ...}
const lanesByProject = new Map();
const lanesRequests = new Map();         // The page and dashboard poll can ask before either has settings.
let lanesView = {};                      // A pending reply can outlast a switch away and back.
function lanesProjectChanged() {
  lanesView = {};
  LANES = lanesByProject.get(PROJECT) || null;
}
// a job form opened before the lanes were read (runOnHtml's placeholder): its Where it runs, now
function fillRunOn() {
  const w = typeof document !== 'undefined' && document.getElementById('runon_wait');
  if (!w || w.dataset.project !== (PROJECT || '')) return;
  if (!LANES) { w.remove(); return; }              // (the read failed: the job runs here)
  const html = runOnHtml(w.dataset.type, {lane: JSON.parse(w.dataset.lane || 'null')}, w.dataset.edit === '1');
  w.outerHTML = html;
  if (html) wireRunOn();
}
async function loadLanes({refresh = false} = {}) {
  const root = PROJECT, view = lanesView;
  // A write can change a lane every project lists (user scope): no other project's copy is used again.
  if (refresh) lanesByProject.clear();
  if (refresh && lanesRequests.has(root)) {
    // A read already in flight may have captured the settings before the save.
    await lanesRequests.get(root);
    if (PROJECT !== root || lanesView !== view) return null;
  }
  if (!lanesRequests.has(root)) {
    lanesRequests.set(root, api('/api/project/lanes').catch(() => null)
      .finally(() => lanesRequests.delete(root)));
  }
  const lanes = await lanesRequests.get(root);
  if (PROJECT !== root || lanesView !== view) return null;
  lanesByProject.delete(root);
  if (lanes) lanesByProject.set(root, lanes);
  if (lanesByProject.size > 8) lanesByProject.delete(lanesByProject.keys().next().value);
  LANES = lanes;
  fillRunOn();
  return lanes;
}
const laneField = k => ((LANES || {}).fields || {})[k] || {label: k, help: ''};
// <option>s of the lanes: this machine first (value "local")
function laneOptions(v) {
  const cur = (v && typeof v === 'object' ? v.name : v) || 'local';
  return `<option value="local" ${cur === 'local' ? 'selected' : ''}>This machine</option>` +
    ((LANES || {}).lanes || []).map(l => `<option value="${esc(l.name)}" ${l.name === cur ? 'selected' : ''}>${esc(l.name)} · ${esc((LANES.kind_names || {})[l.kind] || l.kind)}${l.queue ? ' ' + esc(l.queue) : ''}</option>`).join('');
}
const RES = ['queue', 'gpus', 'cpus', 'mem_gb', 'mem_per_cpu_gb', 'time', 'extra'];   // (and the nodes: nodePickHtml, below them)
const RES_NUM = ['gpus', 'cpus', 'mem_gb', 'mem_per_cpu_gb', 'movie_parts'];
const memWord = l => +l.mem_per_cpu_gb > 0 ? `${l.mem_per_cpu_gb} GB per core` : `${l.mem_gb} GB`;
const resOf = type => ['MotionCtf', 'Pick', 'Extract'].includes(type) ? [...RES, 'movie_parts'] : RES;   // movie chains: in parts
// the job form's "Run on" section: '' when there are no cluster lanes, or for jobs that run here only
function runOnHtml(type, params, edit) {
  // lanes not read yet for this project: a placeholder that fillRunOn replaces when they arrive
  if (!LANES) return `<section id="runon_wait" hidden data-project="${esc(PROJECT || '')}" data-type="${esc(type)}" data-edit="${edit ? 1 : 0}" data-lane="${esc(JSON.stringify(params.lane || null))}"></section>`;
  if (!(LANES.lanes || []).length || (LANES.local_only || []).includes(type)) return '';
  let pre = params.lane || null;
  if (!edit && !pre) { try { pre = JSON.parse(localStorage.getItem('celeris-runon-' + type) || 'null'); } catch (e) {} }
  if (!edit && !pre && LANES.default_lane) pre = {name: LANES.default_lane};   // lanes.default_lane: a login node's dashboard
  if (pre && !(LANES.lanes || []).some(l => l.name === pre.name)) pre = null;
  const f = laneField('run_on');
  return `<section id="runon" data-type="${esc(type)}" data-pre="${esc(JSON.stringify(pre || {}))}"><h3>Where it runs</h3>
    <div class="fr"><label for="f_runon">${esc(f.label)}</label><div><select id="f_runon">${laneOptions(pre)}</select>
      <div class="help">${esc(f.help)} <a href="#" id="runon_cfg">Compute &amp; storage…</a></div></div></div>
    <div id="runon_res"></div></section>`;
}
// a job type that uses one GPU (scheduler.ONE_GPU, or a form whose GPU field offers one only): the cluster is asked for 1
const oneGpuType = type => ((LANES || {}).one_gpu || []).includes(type) || !!document.querySelector('.gpick[data-multi="0"]');
// the cluster lane chosen in the job form's "Run on" (null: this machine), with the GPUs per job asked for now
function runOnLane() {
  const sel = $('#f_runon'), l = sel && LANES ? (LANES.lanes || []).find(x => x.name === sel.value) : null;
  if (!l) return null;
  const el = $('#ro_gpus'), n = el && el.value.trim() !== '' ? Math.max(0, Math.round(+el.value || 0)) : +l.gpus || 0;
  return Object.assign({}, l, {asked: n, type: ($('#runon') || {dataset: {}}).dataset.type || ''});
}
// what the survey says of a lane ("nodes with 4x RTX A5000 24 GB (2), ...; surveyed 2 h ago") and the warnings for n GPUs
function laneGpuText(l, n) {
  const s = l.gpu_summary || {}, warn = [], kn = ((LANES || {}).kind_names || {})[l.kind] || l.kind;
  const jh = s.job_hosts || [], when = s.time ? `surveyed ${csAgo(s.time)} ago${jh.length ? `, checked on ${jh.slice(0, 3).join(', ')}${jh.length > 3 ? ` +${jh.length - 3}` : ''} by a Test job` : ''}` : '';
  let nodes;
  if (!s.surveyed) nodes = 'Not surveyed: the GPUs of its nodes are unknown (Compute & storage: Survey GPUs, or Test).';
  else if (!s.max_per_node) nodes = `${s.nodes ? `The scheduler lists ${s.nodes} node${s.nodes > 1 ? 's' : ''} but no GPUs on them` : 'No GPU known there'}${s.error ? ` (${s.error})` : ''}: Test runs nvidia-smi on a node.`;
  else nodes = `Nodes there: ${s.text}${when ? ' · ' + when : ''}.`;
  if (s.max_per_node && n > s.max_per_node) warn.push(`No node there has more than ${s.max_per_node} GPU${s.max_per_node > 1 ? 's' : ''}: a job cannot span nodes, so the cluster would never start this one. Ask for ${s.max_per_node} or fewer.`);
  if (l.path_problem) warn.push(`This project's jobs cannot be submitted there: ${l.path_problem}.`);   // (the server refuses the job as well)
  return {where: `${l.name} (${kn}${l.queue ? `, ${((LANES.kinds || {})[l.kind] || {}).queue_word || 'queue'} ${l.queue}` : ''})`, nodes, warn};
}
// the GPU field of a job form on a cluster lane (gpupick.js): what the cluster gives the job; the one number is the lane's
// GPUs per job under "Where it runs"
function runOnGpuHtml() {
  const l = runOnLane();
  if (!l) return '';
  const t = laneGpuText(l, l.asked), one = oneGpuType(l.type);
  const head = one ? `Runs on <b>${esc(t.where)}</b>: this job uses one GPU, and the cluster is asked for ${l.asked === 1 ? '1' : `${l.asked} (set GPUs per job to 1)`}.`
    : l.asked > 1 ? `Runs on <b>${esc(t.where)}</b>: the cluster gives the job <b>${l.asked} GPUs</b> on one node, and the job uses all of them.`
    : l.asked ? `Runs on <b>${esc(t.where)}</b>: the cluster gives the job <b>1 GPU</b>. More GPUs: ask for them with GPUs per job (the job then uses all of them).`
    : `Runs on <b>${esc(t.where)}</b>: the job asks the cluster for no GPU and runs on the node's CPU.`;
  return `<div class="gpclu"><p>${head} ${l.asked > 1 || one ? 'Change it with ' : 'The number: '}<a href="#" class="gpgo">GPUs per job</a> under Where it runs.</p><p class="muted">${esc(t.nodes)}</p>${t.warn.map(w => `<p class="gpwarn">${esc(w)}</p>`).join('')}</div>`;
}
function wireRunOn() {
  if ($('#runon_wait')) { loadLanes(); return; }
  const sel = $('#f_runon');
  if (!sel) return;
  const pre = JSON.parse($('#runon').dataset.pre || '{}'), type = $('#runon').dataset.type;
  const changed = () => document.dispatchEvent(new CustomEvent('celeris-runon'));      // gpupick.js redraws
  const info = () => {                          // under GPUs per job: the cluster's nodes, a count no node has
    const l = runOnLane(), box = $('#ro_gpuinfo');
    if (!l || !box) return;
    const t = laneGpuText(l, l.asked);
    box.innerHTML = `<div class="help">${esc(t.nodes)}</div>${t.warn.map(w => `<p class="gpwarn">${esc(w)}</p>`).join('')}`;
  };
  const draw = () => {
    const l = (LANES.lanes || []).find(x => x.name === sel.value), box = $('#runon_res');
    if (!l) { box.innerHTML = ''; changed(); return; }
    if (l.approval) {                             // its commands are not approved: nothing runs there until they are
      box.innerHTML = approvalHtml(l);
      wireApprove(box, draw); changed(); return;
    }
    const v = k => pre.name === l.name && pre[k] != null ? pre[k] : l[k];
    const one = oneGpuType(type) && !((LANES.cpu_jobs || []).includes(type));
    box.innerHTML = resOf(type).map(k => { const f = laneField(k), id = 'ro_' + k;
      let val = v(k);
      if (k === 'gpus' && one && !(pre.name === l.name && pre.gpus != null)) val = Math.min(1, +val || 0) || 1;   // one GPU: ask for 1
      const inp = k === 'extra' ? `<textarea id="${id}" rows="2" spellcheck="false" placeholder="one flag per line">${esc(val || '')}</textarea>`
        : `<input id="${id}" ${RES_NUM.includes(k) ? `type="number" min="0" step="${k.startsWith('mem_') ? 'any' : '1'}"` : 'type="text"'} value="${esc(val ?? '')}">`;
      const own = k === 'gpus' ? `${one ? ' This job uses one GPU.' : ''} The lane's: ${esc(l.gpus)}.<div id="ro_gpuinfo"></div>` : k === 'queue' && l[k] ? ` The lane's: ${esc(l[k])}.` : '';
      return `<div class="fr" id="rorow_${k}"><label for="${id}">${esc(f.label)}</label><div>${inp}<div class="help">${esc(f.help)}${own}</div></div></div>`; }).join('');
    const hv = pre.name === l.name && pre.hosts != null ? pre.hosts : l.hosts;
    box.insertAdjacentHTML('beforeend', nodePickHtml('ro', l, hv));
    const nodes = wireNodePick('ro', () => l, () => (runOnLane() || {}).asked || 0);
    const g = $('#ro_gpus');
    if (g) g.addEventListener('input', () => { info(); nodes(); changed(); });
    info(); changed();
  };
  sel.onchange = draw; draw();
  $('#runon_cfg').onclick = e => { e.preventDefault(); computePage(); };
}
window.CelerisRunOn = {lane: runOnLane, gpuHtml: runOnGpuHtml};
// the form's lane value for the API: null (this machine) or {name, the resources that differ from the lane's}
function runOnValue(type) {
  const sel = $('#f_runon');
  if (!sel) return undefined;
  const l = (LANES.lanes || []).find(x => x.name === sel.value);
  let out = null;
  if (l) {
    out = {name: l.name};
    resOf(type).forEach(k => { const el = $('#ro_' + k); if (!el) return;
      const raw = el.value.trim(), v = RES_NUM.includes(k) ? (raw === '' ? null : +raw) : raw;
      if (v !== null && String(v) !== String(l[k] ?? '')) out[k] = v; });
    const np = nodePickValue('ro');                    // (null: none ticked - runOnProblem refuses the form)
    const hv = window.CelerisNodePick && np !== null ? CelerisNodePick.value(l, np) : undefined;
    if (hv !== undefined) out.hosts = hv;              // the nodes it may run on, when not the lane's own choice
  }
  try { localStorage.setItem('celeris-runon-' + type, JSON.stringify(out)); } catch (e) {}
  return out;
}
// --- the nodes a job may run on (lanes.py hosts; nodepick.js): Any node, or ticked nodes of the lane's GPU survey (by
// kind of node, with their GPUs), or typed names when the lane was never surveyed. pfx 'ro': a job form's Run on, 'le':
// the lane editor's default
function nodePickHtml(pfx, l, hosts) {
  const P = window.CelerisNodePick;
  if (!P) return '';
  const f = laneField('hosts'), h = P.parse(hosts || []), s = (l || {}).gpu_summary || {};
  const gl = P.listing(s, h), gb = n => n.memory_gb ? ` ${Math.round(n.memory_gb)} GB` : '';
  const body = (s.node_list || []).length
    ? gl.map(g => `<div class="npgrp"><div class="npglab">${esc(g.label)} <span class="muted">(${g.nodes.length})</span></div>${g.nodes.map(n =>
        `<label class="npnode" title="${esc(n.n_gpus ? `${n.n_gpus} GPU${n.n_gpus > 1 ? 's' : ''}${gb(n)}` : '')}${n.state ? ' · ' + esc(n.state) : ''}"><input type="checkbox" data-nphost="${esc(n.host)}" ${n.on ? 'checked' : ''}> ${esc(n.host)}${n.down ? ' <span class="muted">down</span>' : ''}</label>`).join('')}</div>`).join('')
    : `<input id="${pfx}_hosts_text" type="text" spellcheck="false" placeholder="node names, separated by spaces" value="${esc(h.join(' '))}">
       <div class="help">The nodes of this cluster are not known here yet: <b>Survey GPUs</b> on Compute &amp; storage lists them with their GPUs, to tick.</div>`;
  return `<div class="fr" id="${pfx}row_hosts"><label>${esc(f.label)}</label><div class="nodepick" id="${pfx}_np">
      <div class="npmodes"><label><input type="radio" name="${pfx}_npmode" value="any" ${h.length ? '' : 'checked'}> Any node</label>
        <label><input type="radio" name="${pfx}_npmode" value="pick" ${h.length ? 'checked' : ''}> Only these nodes</label></div>
      <div class="nplist" ${h.length ? '' : 'hidden'}>${body}</div>
      <div class="help">${esc(f.help)}</div><div class="npwarn"></div></div></div>`;
}
// the nodes chosen (undefined: no picker; []: any node; null: "Only these nodes" with none ticked - refused, never sent
// as [], which would mean any node)
function nodePickValue(pfx) {
  const box = $('#' + pfx + '_np');
  if (!box || !window.CelerisNodePick) return undefined;
  const pick = (box.querySelector(`input[name="${pfx}_npmode"]:checked`) || {}).value === 'pick';
  const t = $('#' + pfx + '_hosts_text');
  const c = CelerisNodePick.choice(pick, t ? t.value : [...box.querySelectorAll('[data-nphost]:checked')].map(x => x.dataset.nphost));
  return c.problem ? null : c.hosts;
}
// why the job form's Run on cannot be sent as it is ('' when it can): "Only these nodes" with none ticked
function runOnProblem() {
  if ($('#runon_wait')) return 'The compute lanes of this project are still being read: add the job again in a moment.';
  const sel = $('#f_runon');
  if (!sel || sel.value === 'local' || !$('#ro_np')) return '';
  return nodePickValue('ro') === null ? CelerisNodePick.NONE_TICKED : '';
}
// the picker's switch and its notes (what the scheduler cannot be asked for, nodes left out or down, too few GPUs); returns
// its redraw for a caller whose lane or GPU count changed
function wireNodePick(pfx, laneOf, askedOf) {
  const box = $('#' + pfx + '_np');
  if (!box || !window.CelerisNodePick) return () => {};
  const P = CelerisNodePick, list = box.querySelector('.nplist'), note = box.querySelector('.npwarn');
  const redraw = () => {
    const pick = (box.querySelector(`input[name="${pfx}_npmode"]:checked`) || {}).value === 'pick';
    list.hidden = !pick;
    const v = nodePickValue(pfx), h = v || [], l = laneOf() || {};
    note.innerHTML = (v === null ? `<p class="err">${esc(P.NONE_TICKED)}</p>` : '') + P.problems(l, h).map(w => `<p class="err">${esc(w)}</p>`).join('')
      + P.warnings(l, h, askedOf()).map(w => `<p class="gpwarn">${esc(w)}</p>`).join('');
  };
  box.addEventListener('change', redraw);
  box.addEventListener('input', redraw);
  redraw();
  return redraw;
}
// --- a project's lane with commands of its own (project.json): they run under this account only once it approved them
// (lanes.py approve: a fingerprint of exactly these fields in the user's own Celeris folder; a changed command asks again)
const CMD_LABEL = {template: 'Submit script', submit: 'Submit command', status: 'Status command', final: 'Final-state command',
  cancel: 'Cancel command', shell: 'Login shell', setup: 'Set-up lines (run on the node first)', python: 'Python on the nodes',
  extra: 'Scheduler flags', job_id: 'Job id pattern', parse: 'Status parser', scratch: 'Scratch folder'};
function approvalHtml(l) {
  const a = l.approval || {}, c = a.commands || {};
  const rows = Object.keys(c).map(k => `<div class="lnacmd"><b>${esc(CMD_LABEL[k] || k)}</b><pre>${esc(String(c[k]))}</pre></div>`).join('');
  return `<div class="lnappr" data-appr="${esc(l.name)}"><p><b>Approve this cluster's commands first.</b> This project's settings
    (<code>${esc((LANES || {}).project_file || 'project.json')}</code>) give the cluster <b>${esc(l.name)}</b> commands of its own. They run
    under your account, so nothing of this cluster runs - no job, test or survey - until you approve them. Approve them only if
    you know where they came from.</p>${rows}
    <p class="lnaacts"><button class="go" data-approve="${esc(l.name)}" data-fp="${esc(a.fingerprint || '')}">Approve these commands</button>
    <span class="muted">Asked again if they change. Or in a terminal: <code>celeris lanes approve ${esc(a.project || '.')} --lane ${esc(l.name)}</code></span></p>
    <div class="lnaerr err"></div></div>`;
}
function wireApprove(root, redraw) {
  root.querySelectorAll('[data-approve]').forEach(b => b.onclick = async () => {
    b.disabled = true;
    try { await api('/api/project/lanes/approve', {name: b.dataset.approve, fingerprint: b.dataset.fp}); }
    catch (e) { const er = b.closest('.lnappr').querySelector('.lnaerr'); if (er) er.textContent = e.message; b.disabled = false; return; }
    await loadLanes({refresh: true}); redraw();
  });
}
// "on gpu-cluster · job 1234 · pending in partition gpu (Priority)" for a job page's header / the list
function laneText(j, short = false) {
  if (!j || !j.lane) return '';
  const c = j.cluster || {};
  if (short) return j.lane;
  const live = j.status === 'running' && c.where ? ` · ${c.where}` : '';
  const nodes = (j.hosts || []).length ? ` · on node${j.hosts.length > 1 ? 's' : ''} ${j.hosts.join(', ')}${j.hosts.length > 1 ? ' (any one)' : ''}${j.hosts_default ? ' (the lane\'s default)' : ''}` : '';
  return `on ${j.lane}${nodes}${c.id ? ' · cluster job ' + c.id : ''}${live}${j.status === 'running' && c.note ? ' · ' + c.note : ''}${j.hosts_note ? ' · warning: ' + j.hosts_note : ''}`;
}

// ------------------------------------------------------------------ Project > Compute & storage
PATHFIELDS.scratch_dir = 'dir';
function csBytes(b) {
  for (const [u, s] of [['TB', 1e12], ['GB', 1e9], ['MB', 1e6], ['kB', 1e3]]) if (Math.abs(b) >= s) return (b / s).toFixed(1) + ' ' + u;
  return (b || 0) + ' B';
}
const csRow = (k, inp, id = '') => { const f = laneField(k); return `<div class="fr"><label ${id ? `for="${id}"` : ''}>${esc(f.label)}</label><div>${inp}<div class="help">${esc(f.help)}</div></div></div>`; };

async function computePage(editName = null) {
  current = null; renderList();
  const view = lanesView;
  $('#main').innerHTML = '<div class="empty">Reading this machine and the clusters…</div>';
  await loadLanes();
  if (view !== lanesView) return;
  if (!LANES) { $('#main').innerHTML = '<div class="empty err">The server did not send the compute settings.</div>'; return; }
  const L = LANES;
  $('#main').innerHTML = `<div class="head"><div class="title"><h1>Compute &amp; storage</h1>
      <div class="sub">Where jobs run (this machine's GPUs, or a cluster's queue), the fast disk they copy particle images to, and the space the project takes.
        <a href="/docs/clusters" target="_blank" rel="noopener">Guide: clusters</a> · <a href="/docs/scratch" target="_blank" rel="noopener">Guide: scratch disk</a> · <a href="/docs/gpu-locks" target="_blank" rel="noopener">Guide: GPU locks</a></div></div><div></div>
      <div class="acts"><button class="go" id="lnadd">Add a cluster</button></div></div>
    <div class="pane form2 cspage" id="cspage">
      ${L.error ? `<div class="warn err">${esc(L.error)}</div>` : ''}
      <div class="cscols">
      <section class="cssec" id="csmachine" aria-labelledby="cshmach"><h2 class="csh" id="cshmach">This machine <span class="muted" id="cshost"></span></h2>
        <div class="vcard csres" id="csmonh"><h3>Resources <span class="muted">live</span></h3><div id="csmon"><p class="muted">reading the GPUs and the CPU…</p></div></div>
        <div class="vcard"><h3>GPUs</h3><div id="csgpus"><p class="muted">reading the GPUs…</p></div></div>
        <div class="vcard"><h3>Scratch disk</h3><div id="csscratch"><p class="muted">reading the scratch disk…</p></div></div>
        <div class="vcard"><h3>Celeris version</h3><div id="csupdate"><p class="muted">reading…</p></div></div>
        <div class="vcard"><h3>Administrator's configuration</h3><div id="cssite"><p class="muted">reading…</p></div></div></section>
      <section class="cssec csproj" id="csproject" aria-labelledby="cshproj"><h2 class="csh" id="cshproj">Project storage <span class="muted" id="csroot"></span></h2>
        <div class="vcard" id="csstore"><p class="muted">measuring…</p></div>
        <div class="vcard" id="cspfmt"><h3>Particle images</h3><div id="cspfbody"><p class="muted">reading…</p></div></div></section>
      <section class="cssec cslanesec" id="csclusters" aria-labelledby="cshclu"><div class="cshrow"><h2 class="csh" id="cshclu">Clusters <span class="muted">(queueing systems)</span></h2>
          <span class="csacts"><button id="lnadd3">Add a cluster</button><button id="lnimport" title="a lanes.yaml (pasted or a file) or a cluster of another of your projects: reviewed in the editor before it is saved">Import…</button>${(L.lanes || []).length ? '<button class="quiet" id="lnexpall" title="every cluster here as lanes.yaml text, to copy or download">Export all</button>' : ''}</span></div>
        <p class="lnnote muted">A cluster here is a batch queue (Slurm, LSF, PBS / Torque, SGE) that Celeris submits jobs to through a submission
          script template. Set it up once: every job form then has <b>Run on</b>, and cluster jobs take no GPU of this machine.</p>
        <div id="lnimpbox"></div><div id="lnexpbox"></div>
        <div id="cslanes"></div>
        <h3 class="cshm">Jobs on clusters now</h3><div id="cslanemon"><p class="muted">asking…</p></div>
        <div id="lnedit"></div></section></div></div>`;
  $('#lnadd').onclick = $('#lnadd3').onclick = () => laneEditor(null);
  $('#lnimport').onclick = () => laneImport();
  if ($('#lnexpall')) $('#lnexpall').onclick = () => laneExport('', $('#lnexpbox'));
  drawLanes();
  if (window.CelerisMonitor) CelerisMonitor.page($('#csmon'), $('#cslanemon'));      // monitor.js: live resources
  csMachine();
  csScratch();
  csParticleFormat();
  if (window.CelerisUpdate) CelerisUpdate.card($('#csupdate'));
  csSite();
  if (window.CelerisStorage) CelerisStorage.card($('#csstore'));      // storage.js: sizes by kind / job, clean-ups
  if (editName === 'new') laneEditor(null);
  else if (editName) laneEditor(L.lanes.find(l => l.name === editName) || null);
}

// --- GPUs: what the queue sees (/api/project/machine), the machine's GPU ledger (gpulock.py, /api/project/gpulocks):
// slots per GPU, who holds them, jobs per GPU, GPUs left out
const csAgo = t => { const s = Math.max(0, Date.now() / 1000 - t); return s < 90 ? Math.round(s) + ' s' : s < 5400 ? Math.round(s / 60) + ' min' : (s / 3600).toFixed(1) + ' h'; };
// a job's gpu_wait for its card: "GPU 2: project X job 012, 1.0 h" (the server writes {t:<time>}: it stays right as time goes)
const gpuWaitText = w => String(w || '').replace(/\{t:(\d+)\}/g, (m, t) => csAgo(+t));
// the job form's GPU sharing section: this job's own jobs per GPU, another program's GPU ('': CPU jobs, a cluster lane has its own)
function gpuShareHtml(type, params, liveStage) {
  // no GPU section for a job that never takes one (the queue's CPU jobs; an Import, done when made) or on an
  // installation whose PyTorch has no GPU backend (/api/project/lanes cpu_install)
  if ((LANES || {}).cpu_install || ((LANES || {}).cpu_jobs || []).includes(type) || type === 'Import') return '';
  const a = laneField('job_jobs_per_gpu'), b = laneField('gpu_busy_ok'), cur = params.live_share ? 0 : +params.jobs_per_gpu || 0;
  return `<section id="gpushare"><h3>GPU on this machine</h3>
    <div class="fr"><label for="f_jpg">${esc(a.label)}</label><div><select id="f_jpg"><option value="0" ${cur ? '' : 'selected'}>${liveStage ? 'Automatic (Live session)' : "The machine's setting"}</option>${[1, 2, 3, 4, 5, 6, 8].map(n => `<option value="${n}" ${n === cur ? 'selected' : ''}>${n}</option>`).join('')}</select>
      <div class="help">${esc(a.help)} <a href="/docs/gpu-locks" target="_blank" rel="noopener">Guide</a></div></div></div>
    <div class="fr"><label for="f_busyok">${esc(b.label)}</label><div><label class="sw"><input type="checkbox" id="f_busyok" ${params.gpu_busy_ok ? 'checked' : ''}><span>${params.gpu_busy_ok ? 'on' : 'off'}</span></label>
      <div class="help">${esc(b.help)}</div></div></div></section>`;
}
function gpuShareValue() {
  if (!$('#f_jpg') || ($('#f_runon') && $('#f_runon').value !== 'local')) return undefined;
  return {jobs_per_gpu: +$('#f_jpg').value, gpu_busy_ok: $('#f_busyok').checked};
}
function wireGpuShare() {
  const sel = $('#f_runon'), box = $('#gpushare');
  if (!sel || !box) return;
  const sync = () => { box.style.display = sel.value === 'local' ? '' : 'none'; };
  sel.addEventListener('change', sync); sync();
}
async function csMachine() {
  let m;
  try { m = await api('/api/project/machine'); } catch (e) { if ($('#csgpus')) $('#csgpus').innerHTML = `<p class="err">${esc(e.message)}</p>`; return; }
  if (!$('#csgpus')) return;
  $('#cshost').textContent = m.host ? '· ' + m.host : '';
  const gb = v => v == null ? '–' : v.toFixed(1) + ' GB';
  const rows = m.kind === 'cpu' ? '<p>No GPU is used: jobs run on the CPU (CELERIS_DEVICE=cpu), one at a time.</p>'
    : !m.gpus.length ? '<p class="err">The queue sees no GPU: jobs that need one wait. Check GPU drivers and that PyTorch with GPU support (CUDA, ROCm, or Intel XPU) is installed.</p>'
    : `<table class="kv csgtab"><tr><td>#</td><td>GPU</td><td>Memory</td><td>Free now</td><td>${m.locks && m.locks.on ? 'Slots' : 'Jobs here'}</td>${m.locks && m.locks.on ? '<td>Who holds it</td><td>Left out</td>' : ''}</tr>${m.gpus.map(g => {
        const L = m.locks && m.locks.on ? (m.locks.gpus || []).find(x => x.index === g.index) : null;
        if (!L) return `<tr><td>${g.index}</td><td>${esc(g.name)}</td><td>${gb(g.total_gb)}</td><td>${gb(g.free_gb)}</td><td>${g.jobs || 0}</td></tr>`;
        const who = L.holders.map(h => `${esc(h.what)} <span class="muted">${h.pid ? 'process ' + h.pid + ', ' : ''}${csAgo(h.since)}</span>`)
          .concat(L.foreign.map(f => `<span class="err">${esc(f.name)}${f.user ? ' of ' + esc(f.user) : ''}, ${f.mem_gb.toFixed(1)} GB</span> <span class="muted">not a Celeris job: left alone</span>`));
        return `<tr><td>${g.index}</td><td>${esc(g.name)}</td><td>${gb(g.total_gb)}</td><td>${gb(g.free_gb)}</td><td>${L.excluded ? '<span class="muted">left out</span>' : `${L.used} of ${L.limit}`}</td>
          <td>${who.join('<br>') || '<span class="muted">free</span>'}</td><td><input type="checkbox" class="csexcl" data-g="${g.index}" aria-label="leave GPU ${g.index} out" ${L.excluded ? 'checked' : ''}></td></tr>`; }).join('')}</table>`;
  const f = laneField('jobs_per_gpu'), fx = laneField('exclude_gpus'), lk = m.locks || {};
  const opts = lk.on ? [1, 2, 3, 4, 6, 8] : [1, 2, 3];
  const wait = lk.on && (lk.waiting || []).length ? `<h4>Waiting for a GPU, in order</h4><ol class="cswait">${lk.waiting.map(w => `<li>${esc(w.what)} <span class="muted">${csAgo(w.since)}${w.why ? ' · ' + esc(gpuWaitText(w.why)) : ''}</span></li>`).join('')}</ol>` : '';
  const lockNote = lk.on ? `<p class="help cshelp">This machine's GPU locks are on (<code>${esc(lk.dir)}</code>): every Celeris job of every project and user on this machine holds a slot of its GPU while it runs, and a job with no free slot waits in the queue, in order. <a href="/docs/gpu-locks" target="_blank" rel="noopener">Guide: GPU locks</a></p>`
    : `<p class="help cshelp"><b>GPU locks are off</b>: <span title="${esc(lk.why || '')}">${esc(String(lk.why || '').replace('turned off (CELERIS_GPU_LOCKS)', 'turned off where the dashboard was started (its environment)').replace('turned off (lanes.yaml local gpu_locks)', 'turned off in this machine\'s settings'))}</span>. The queue counts only this project's jobs, so another project's job can land on the same GPU. <a href="/docs/gpu-locks" target="_blank" rel="noopener">Guide: GPU locks</a></p>`;
  $('#csgpus').innerHTML = `${rows}${wait}${lockNote}
    <p class="help cshelp">The queue starts a job when its inputs are finished and a GPU is free, on as many GPUs at once as it sees
      (a job's own <b>GPUs</b> setting can name them by these numbers).${m.visible != null ? ` The dashboard was started with CUDA_VISIBLE_DEVICES=${esc(m.visible)}.` : ''}</p>
    <div class="csinl"><label for="csjpg">${esc(f.label)}</label><select id="csjpg">${opts.map(n => `<option ${n === m.jobs_per_gpu ? 'selected' : ''}>${n}</option>`).join('')}</select>
      <span class="muted" id="csjpgmsg"></span></div><div class="help cshelp">${esc(f.help)}${lk.on ? ' ' + esc(fx.label) + ': ' + esc(fx.help) : ' (this dashboard only, until it restarts: the locks are off)'}</div>`;
  $('#csjpg').onchange = async e => {
    try { await api('/api/project/queue', {jobs_per_gpu: +e.target.value}); $('#csjpgmsg').textContent = 'saved'; csMachine(); } catch (x) { $('#csjpgmsg').textContent = x.message; }
  };
  document.querySelectorAll('.csexcl').forEach(c => c.onchange = async () => {
    try { await api('/api/project/gpulocks', {exclude: [...document.querySelectorAll('.csexcl:checked')].map(x => +x.dataset.g)}); csMachine(); }
    catch (x) { $('#csjpgmsg').textContent = x.message; }
  });
}

// --- the format of the particle stacks jobs write (particlestore.py, /api/project/particleformat): per project, for
// jobs made from now on; jobs already made keep theirs
// --- the administrator's machine-wide configuration (siteconfig.py, /api/project/siteconfig): the policy keys and each
// setting in effect with where it comes from (admin locked / admin default / user / built-in); read only (the file is the
// administrator's; `celeris config` shows the same)
async function csSite() {
  const box = $('#cssite');
  if (!box) return;
  let d;
  try { d = await api('/api/project/siteconfig'); } catch (e) { box.innerHTML = `<p class="err">${esc(e.message)}</p>`; return; }
  const f = d.file || {}, show = v => v === null || v === undefined ? '-' : v === '' ? '""' : String(v);
  const pol = (d.policy || []).map(p => `<tr title="${esc(p.help)}"><td><code>${esc(p.key)}</code></td><td><b>${esc(p.value)}</b></td><td class="muted">${esc(p.source)}</td></tr>`).join('');
  const set = (d.settings || []).filter(s => s.source !== 'built-in').map(s => `<tr><td><code>${esc(s.name)}</code></td><td>${esc(show(s.value))}</td><td class="muted">${esc(s.source)}${s.note ? ` (${esc(s.note)})` : ''}</td></tr>`).join('');
  box.innerHTML = `<p class="help cshelp" style="margin-top:0">${f.exists ? `Set by the administrator in <code>${esc(f.path)}</code>: locked values apply to every account, defaults until an account sets its own.`
      : `No administrator's configuration on this computer (<code>${esc(f.path)}</code> does not exist): every policy has its permissive value and each account's own settings apply.`}
      ${f.contact ? ` Contact: ${esc(f.contact)}.` : ''} <a href="/docs/admin-config" target="_blank" rel="noopener">Guide</a></p>
    ${f.problem ? `<div class="warn err">${esc(f.problem)}</div>` : ''}
    <table class="kv"><tr><th>Policy</th><th>Value</th><th>From</th></tr>${pol}</table>
    ${set ? `<table class="kv" style="margin-top:8px"><tr><th>Setting</th><th>Value</th><th>From</th></tr>${set}</table>` : '<p class="muted">No setting differs from the built-in defaults.</p>'}`;
}

async function csParticleFormat(d) {
  const box = $('#cspfbody');
  if (!box) return;
  if (!d) { try { d = await api('/api/project/particleformat'); } catch (e) { box.innerHTML = `<p class="err">${esc(e.message)}</p>`; return; } }
  const opts = d.options || (d.formats || []).map(f => ({name: f, title: (d.labels || {})[f] || f}));
  const rows = opts.map(o => `<label class="pfopt" style="display:flex;gap:8px;align-items:flex-start;margin:6px 0">
      <input type="radio" name="pfsel" value="${esc(o.name)}" ${o.name === d.particle_format ? 'checked' : ''}>
      <span><b>${esc(o.title)}</b>${o.recommended ? ' <span class="badge pfrec">recommended</span>' : ''}${o.size ? ` <span class="muted">- size vs 16-bit MRC: ${esc(o.size)}</span>` : ''}
      ${o.note ? `<br>${esc(o.note)}` : ''}
      ${o.reads ? `<br><span class="muted">Read by ${esc(o.reads)}.</span>` : ''}</span></label>`).join('');
  box.innerHTML = `<p class="help cshelp" style="margin-top:0">${esc(d.help || '')}
      <a href="/docs/guide-shared#particle-image-format" target="_blank" rel="noopener">Guide</a></p>
    <div id="pfsel">${rows}</div>
    <p class="frun" style="margin-top:10px"><button class="go" id="pfsave">Save</button><span class="muted" id="pfmsg"></span></p>`;
  $('#pfsave').onclick = async () => {
    try {
      const pick = box.querySelector('input[name="pfsel"]:checked');
      const r = await api('/api/project/particleformat', {particle_format: pick ? pick.value : d.particle_format});
      await csParticleFormat(r); $('#pfmsg').textContent = 'Saved: jobs made from now on write their particle stacks in this format.';
    } catch (e) { $('#pfmsg').textContent = e.message; }
  };
}

// --- the scratch disk: one setting (for all my projects / for this project), which one applies, use, Clear
async function csScratch(d) {
  if (!d) { try { d = await api('/api/project/scratch'); } catch (e) { if ($('#csscratch')) $('#csscratch').innerHTML = `<p class="err">${esc(e.message)}</p>`; return; } }
  const box = $('#csscratch');
  if (!box) return;
  const p = d.project || {dir: '', gb: 0}, u = d.user || {dir: '', gb: 0};
  const scope = p.dir ? 'project' : 'user', cur = p.dir ? p : u;
  const envVal = d.env ? (d.dir ? esc(d.dir) : 'empty: off') : '';
  const lvl = (on, n, title, val) => `<li class="${on ? 'on' : ''}"><span class="n">${n}</span><span><b>${title}</b> ${val}</span>${on ? '<span class="tag">applies</span>' : ''}</li>`;
  const v = s => s.dir ? `${esc(s.dir)}${s.gb ? `, at most ${s.gb} GB` : ''}` : '<span class="muted">not set</span>';
  const fF = laneField('local_scratch'), fG = laneField('local_scratch_gb'), fS = laneField('scratch_scope');
  let use;
  if (!d.configured) use = `<p class="muted">Off: jobs read the particle images where they are.${d.env ? ' (the dashboard\'s environment turns it off)' : ''}</p>`;
  else if (d.error) use = `<p class="err">${esc(d.error)}</p>`;
  else {
    const lim = Math.max(d.limit || 0, d.bytes || 0, 1), held = d.in_use_bytes || 0, other = Math.max(0, (d.bytes || 0) - held), cp = d.copying_bytes || 0;
    const pct = x => (100 * x / lim).toFixed(2) + '%';
    use = `<div class="csbar" role="img" aria-label="scratch use: ${csBytes(d.bytes)} of ${csBytes(lim)}"><span class="held" style="width:${pct(held)}"></span><span class="cached" style="width:${pct(other)}"></span><span class="copy" style="width:${pct(cp)}"></span></div>
      <div class="cslegend"><span><i class="held"></i>held by running jobs ${csBytes(held)} (${d.in_use_files} files${d.jobs ? `, ${d.jobs} job${d.jobs > 1 ? 's' : ''}` : ''})</span>
        <span><i class="cached"></i>cached ${csBytes(other)} (${d.files - d.in_use_files} files)</span>
        <span><i class="copy"></i>being copied: ${d.copying} file${d.copying === 1 ? '' : 's'}</span>
        <span><i class="room"></i>room ${csBytes(Math.max(0, lim - (d.bytes || 0)))}</span></div>
      <table class="kv"><tr><td>Folder in use</td><td>${esc(d.cache)}</td></tr>
        <tr><td>May hold</td><td>${csBytes(d.limit)} ${d.quota_gb ? `(limit ${d.quota_gb} GB)` : '(the disk\'s free space less a reserve)'}</td></tr>
        <tr><td>Disk free</td><td>${csBytes(d.disk_free)} of ${csBytes(d.disk_total)}</td></tr></table>`;
  }
  box.innerHTML = `<p class="help cshelp" style="margin-top:0">Particle images on a network or slow disk are copied once to a fast local disk and read from there by every later job
      (a scratch or cache disk). Each job's own <b>Scratch disk</b> setting (auto) copies only from another disk.</p>
    ${csRow('local_scratch', `<div class="pathin"><input id="scrdir" name="scratch_dir" value="${esc(cur.dir)}" placeholder="e.g. /scratch/celeris (empty: no copies)" spellcheck="false"><button type="button" data-browse="scratch_dir">Browse…</button></div>`, 'scrdir')}
    ${csRow('local_scratch_gb', `<input id="scrgb" type="number" min="0" step="10" value="${cur.gb || 0}" style="max-width:9em">`, 'scrgb')}
    ${csRow('scratch_scope', `<select id="scrscope"><option value="user" ${scope === 'user' ? 'selected' : ''}>All my projects on this machine</option><option value="project" ${scope === 'project' ? 'selected' : ''}>Only this project</option></select>`, 'scrscope')}
    <p class="frun" style="margin-top:10px"><button class="go" id="scrsave">Save</button><button id="scrclear" title="remove every copy no running job is reading">Clear scratch</button><span class="muted" id="scrmsg"></span></p>
    <h4>Which setting a job uses: the first that is set</h4>
    <ol class="csprec">${lvl(d.source === 'env' || (d.env && !d.configured), 1, 'CELERIS_SCRATCH', d.env ? `in the dashboard's environment: ${envVal}` : '<span class="muted">not set in the dashboard\'s environment</span>')}
      ${lvl(d.source === 'project', 2, 'This project:', v(p))}${lvl(d.source === 'user', 3, 'All my projects:', v(u))}</ol>
    <p class="help cshelp">Cluster jobs use their cluster's own scratch folder (below), never this machine's.</p>
    <h4>Use now</h4>${use}`;
  $('#scrsave').onclick = async () => {
    try {
      const r = await api('/api/project/scratch', {dir: $('#scrdir').value.trim(), gb: +$('#scrgb').value || 0, scope: $('#scrscope').value});
      await csScratch(r); $('#scrmsg').textContent = 'Saved: jobs started from now on use it.';
      loadLanes({refresh: true});
    } catch (e) { $('#scrmsg').textContent = e.message; }
  };
  $('#scrclear').disabled = !d.configured || !!d.error || !d.files;
  $('#scrclear').onclick = async () => {
    if (!await ask('Remove the copies of particle images on the scratch disk? Copies that running jobs read stay; the originals are not touched.')) return;
    try { const r = await api('/api/project/scratch/clear', {}); await csScratch(r); $('#scrmsg').textContent = `Removed ${r.removed_files} files (${csBytes(r.removed_bytes)}).`; }
    catch (e) { $('#scrmsg').textContent = e.message; }
  };
}

// --- the cluster lanes: one card each (stored where, Test / Edit / Delete)
function drawLanes() {
  const L = LANES, kn = L.kind_names || {};
  const res = l => [l.queue && `${(L.kinds[l.kind] || {}).queue_word || 'queue'} ${l.queue}`, l.account && `account ${l.account}`,
    `${l.gpus} GPU${l.gpus === 1 ? '' : 's'}`, `${l.cpus} cores`, memWord(l), l.time && `≤ ${l.time}`, (l.hosts || []).length && `node${l.hosts.length > 1 ? 's' : ''} ${l.hosts.join(', ')}`, l.scratch && `scratch ${l.scratch}`].filter(Boolean).join(' · ');
  const where = l => l.scope === 'project' ? `this project only · ${L.project_file}` : `all my projects · ${L.user_file}`;
  const card = l => `<div class="vcard lncard" data-n="${esc(l.name)}"><div class="lnh"><b>${esc(l.name)}</b>
      <span class="lnk">${esc(kn[l.kind] || l.kind)}</span></div>
    <div class="muted lnres">${esc(res(l))}</div>
    <div class="muted lnwhere" title="where this cluster's settings are saved">saved for ${esc(where(l))}</div>
    ${(l.avoid_hosts || []).length ? `<div class="lnavoid"><span class="err">Nodes left out:</span> ${l.avoid_hosts.map(h => `<span title="${esc(h.why || '')}${h.time ? ' · ' + esc(new Date(h.time * 1000).toLocaleString()) : ''}"><code>${esc(h.host)}</code> <button class="quiet" data-unavoid="${esc(l.name)}" data-host="${esc(h.host)}" title="use this node again">use again</button></span>`).join(' ')}
      <div class="help">A job sat "running" there without starting (the node may be broken); jobs go to the other nodes.</div></div>` : ''}
    ${l.path_problem ? `<div class="lnavoid"><span class="err">This project's jobs cannot be submitted here:</span> ${esc(l.path_problem)}.</div>` : ''}
    ${l.approval ? approvalHtml(l) : `<div class="lnsurvey" id="ls_${esc(l.name)}">${surveyHtml(l)}</div>`}
    <div class="lnacts">${l.approval ? '' : `<button data-test="${esc(l.name)}" title="submit one tiny job that reports what its node sees: its GPUs (nvidia-smi), Python, Celeris">Test</button>
      <button data-survey="${esc(l.name)}" title="ask the scheduler for the queue's nodes and their GPUs (one command, no job)">Survey GPUs</button>`}
      <button data-edit="${esc(l.name)}">Edit…</button><button class="quiet" data-export="${esc(l.name)}" title="this cluster's settings as lanes.yaml text: to copy, download or paste into another dashboard's Import…">Export</button><button class="quiet danger" data-del="${esc(l.name)}" data-scope="${esc(l.scope)}">Delete</button></div>
    <div class="lntest" id="lt_${esc(l.name)}"></div></div>`;
  $('#cslanes').innerHTML = (L.lanes || []).length ? `<div class="lngrid">${L.lanes.map(card).join('')}</div>`
    : `<div class="vcard csempty"><b>No cluster yet.</b> <span class="muted">Jobs run on this machine. To send them to a cluster:</span>
        <ol><li>Check that the cluster's nodes see this project folder (<code>${esc(L.project_root)}</code>) and its movies, at this path or another.</li>
          <li>Check that Celeris is installed where the nodes can run it (a conda environment, a module, or a virtual environment).</li>
          <li>Press <b>Add a cluster</b>, fill in the six steps, press <b>Test</b>, then <b>Save</b>.</li></ol>
        <button class="go" id="lnadd2">Add a cluster</button></div>`;
  if ($('#lnadd2')) $('#lnadd2').onclick = () => laneEditor(null);
  document.querySelectorAll('[data-edit]').forEach(b => b.onclick = () => laneEditor(L.lanes.find(l => l.name === b.dataset.edit)));
  document.querySelectorAll('[data-del]').forEach(b => b.onclick = async () => {
    if (!await ask(`Delete the cluster ${b.dataset.del}? Jobs that ran there keep their results.`)) return;
    try { await api('/api/project/lanes/delete', {name: b.dataset.del, scope: b.dataset.scope}); } catch (e) { alert(e.message); }
    await loadLanes({refresh: true}); drawLanes();
  });
  document.querySelectorAll('[data-test]').forEach(b => b.onclick = () => laneTest({name: b.dataset.test}, $('#lt_' + CSS.escape(b.dataset.test)), b));
  document.querySelectorAll('[data-survey]').forEach(b => b.onclick = () => laneSurvey(b.dataset.survey, b));
  document.querySelectorAll('[data-export]').forEach(b => b.onclick = () => laneExport(b.dataset.export, $('#lt_' + CSS.escape(b.dataset.export))));
  (L.lanes || []).filter(l => !(l.gpu_summary || {}).surveyed && !SURVEYED.has(l.name) && l.kind !== 'custom' && !l.approval)
    .forEach(l => { SURVEYED.add(l.name); laneSurvey(l.name); });     // never surveyed: ask the scheduler once (no job)
  wireApprove($('#cslanes'), drawLanes);
  document.querySelectorAll('[data-unavoid]').forEach(b => b.onclick = async () => {
    try { await api('/api/project/lanes/avoid', {name: b.dataset.unavoid, host: b.dataset.host}); } catch (e) { alert(e.message); }
    await loadLanes({refresh: true}); drawLanes();
  });
}
// --- the GPUs on a cluster (lanes.survey_summary): one row per kind of node, how many, which; Survey GPUs asks the scheduler
const SURVEYED = new Set();                 // lanes surveyed by this page already (a scheduler that lists nothing: once)
function surveyHtml(l) {
  const s = l.gpu_summary || {};
  if (!s.surveyed) return `<p class="muted lnsv">GPUs on the cluster: not surveyed yet.</p>`;
  const rows = (s.groups || []).map(g => `<tr><td>${esc(g.label)}</td><td>${g.nodes} node${g.nodes > 1 ? 's' : ''}${g.down ? ` <span class="muted">(${g.down} down)</span>` : ''}</td>
      <td class="muted lnhosts">${esc(g.hosts.slice(0, 6).join(', '))}${g.hosts.length > 6 ? ` +${g.hosts.length - 6}` : ''}</td></tr>`).join('');
  const most = s.max_per_node ? `A job can ask for up to ${s.max_per_node} GPU${s.max_per_node > 1 ? 's' : ''} (the most one node has).` : '';
  const none = !s.max_per_node ? `<p class="help">${s.nodes ? 'The scheduler reports no GPUs on these nodes (some sites do not count them): ' : ''}<b>Test</b> runs nvidia-smi on one node and adds what it finds.</p>` : '';
  return `<div class="lnsv"><b>GPUs on the cluster</b> <span class="muted">${s.time ? `surveyed ${csAgo(s.time)} ago` : ''}${(s.job_hosts || []).length ? ` · nvidia-smi on ${esc(s.job_hosts.slice(0, 4).join(', '))}` : ''}</span>
    ${rows ? `<table class="lntab lnsvtab">${rows}</table>` : ''}${most ? `<p class="help">${most}</p>` : ''}${s.error ? `<p class="help err">${esc(s.error)}</p>` : ''}${none}</div>`;
}
async function laneSurvey(name, btn) {
  const box = $('#ls_' + CSS.escape(name));
  if (btn) btn.disabled = true;
  if (box) box.insertAdjacentHTML('beforeend', '<p class="muted lnsvwait">asking the scheduler for its nodes…</p>');
  let r = null;
  try { r = (await api('/api/project/lanes/survey', {name})).survey; } catch (e) { if (box) box.innerHTML += `<p class="err">${esc(e.message)}</p>`; }
  if (btn) btn.disabled = false;
  const l = ((LANES || {}).lanes || []).find(x => x.name === name);
  if (r && l) l.gpu_summary = r;
  const b2 = $('#ls_' + CSS.escape(name));
  if (b2 && l) b2.innerHTML = surveyHtml(l);
}
// a lane test: submitted, then followed until the node reports (or the cluster says it ended without a report)
async function laneTest(body, box, btn) {
  btn && (btn.disabled = true);
  box.innerHTML = '<span class="muted">submitting a test job…</span>';
  let t;
  try { t = (await api('/api/project/lanes/test', body)).test; } catch (e) { box.innerHTML = `<div class="err">${esc(e.message)}</div>`; btn && (btn.disabled = false); return; }
  const t0 = Date.now();
  const tick = async () => {
    let s;
    try { s = await api('/api/project/lanes/test?id=' + encodeURIComponent(t)); } catch (e) { box.innerHTML = `<div class="err">${esc(e.message)}</div>`; btn && (btn.disabled = false); return; }
    const secs = Math.round((Date.now() - t0) / 1000);
    if (s.state === 'finished') {
      const r = s.result || {}, gp = (r.gpu_list || []).length ? r.gpu_list.map(g => `${g.name}${g.memory_gb ? ` (${Math.round(g.memory_gb)} GB)` : ''}`).join(', ')
        : (r.gpus || []).length ? r.gpus.join(', ') : (r.nvidia_smi || 'none seen');
      const vis = (r.env || {}).CUDA_VISIBLE_DEVICES, lname = (body.lane || {}).name || body.name;
      if (s.survey) {                        // the node's GPUs went into the lane's survey (a saved lane)
        const l = ((LANES || {}).lanes || []).find(x => x.name === lname);
        if (l) { l.gpu_summary = s.survey; const sb = $('#ls_' + CSS.escape(lname)); if (sb) sb.innerHTML = surveyHtml(l); }
      }
      const bad = !r.celeris || r.cuda === false || !(r.gpus || []).length;
      box.innerHTML = `<div class="lnok"><b>The node answered</b> (cluster job ${esc(s.cluster_id)}, ${secs} s)</div><table class="lntab">
        <tr><td>Node</td><td>${esc(r.host)}</td></tr><tr><td>GPUs</td><td>${esc(gp)}${vis != null ? ` <span class="muted">· the job was given ${esc(vis || 'none')}</span>` : ''}</td></tr>
        <tr><td>Python</td><td>${esc(r.python)} <span class="muted">${esc(r.executable)}</span>${r.python && !/^3\.12(\.|$)/.test(String(r.python)) ? '<p class="gpwarn">Celeris requires Python 3.12: make the node\'s environment with Python 3.12 (the setup lines, step 4).</p>' : ''}</td></tr>
        <tr><td>Celeris</td><td>${esc(r.celeris)}</td></tr><tr><td>PyTorch</td><td>${esc(r.torch)}${r.cuda === false ? ' <span class="muted">(no CUDA)</span>' : ''}</td></tr>
        ${r.scratch ? `<tr><td>Scratch</td><td>${esc(r.scratch.path)} ${r.scratch.free_gb != null ? (r.scratch.free_gb >= 1000 ? (r.scratch.free_gb / 1000).toFixed(1) + ' TB' : esc(r.scratch.free_gb) + ' GB') + ' free' : esc(r.scratch.error || '')}</td></tr>` : ''}</table>
        ${bad ? '<p class="help">Jobs need Celeris, PyTorch with CUDA and a GPU on the node: if one is missing, check the setup lines and the Python (step 4), and the GPUs the job asks for (step 3).</p>' : ''}`;
      btn && (btn.disabled = false); return;
    }
    if (s.state === 'failed') {
      box.innerHTML = `<div class="err">${esc(s.error || 'failed')}</div>${s.log ? `<pre class="lnlog">${esc(s.log.split(' | ').join('\n'))}</pre>` : ''}`;
      btn && (btn.disabled = false); return;
    }
    box.innerHTML = `<span class="muted">cluster job ${esc(s.cluster_id || '…')}: ${esc(s.where || s.state)} (${secs} s)</span>`;
    setTimeout(tick, 2000);
  };
  tick();
}

// --- Import… (lanes.import_plan, /api/project/lanes/import): a lanes.yaml pasted or read from a file, or the clusters of
// another of the user's projects. Each lane is checked as Save checks it; a lane is then opened in the editor (Review…)
// under its own name, a free name or replacing the cluster of that name here - nothing is saved or run before the
// editor's Save (and Test / Preview script there). Export (/api/project/lanes/export) gives a lane as lanes.yaml text.
const IMP = {plan: null, saved: new Set()};
async function laneImport() {
  const box = $('#lnimpbox');
  if (!box) return;
  let src = {projects: []};
  try { src = await api('/api/project/lanes/sources'); } catch (e) {}
  const projs = src.projects || [];
  box.innerHTML = `<section class="vcard lnimp" id="lnimp"><div class="cshrow"><h3>Import a cluster</h3><button class="quiet" id="lnimpclose">Close</button></div>
    <p class="help lenote">Each cluster found is checked as <b>Save</b> checks a typed one. <b>Review…</b> opens it in the editor below, where
      <b>Preview script</b> and <b>Test</b> work as usual; nothing is saved until you press <b>Save</b> there. A lanes.yaml needs no password or
      token: the cluster is reached with your own login.</p>
    <div class="lnimpsrc" role="radiogroup" aria-label="from where">
      <label><input type="radio" name="lnimpk" value="text" checked> A lanes.yaml (pasted, or a file)</label>
      <label><input type="radio" name="lnimpk" value="project" ${projs.length ? '' : 'disabled'}> Another of my projects${projs.length ? '' : ' <span class="muted">(none of them has a cluster of its own)</span>'}</label></div>
    <div id="lnimptext"><textarea rows="8" spellcheck="false" aria-label="lanes.yaml text" placeholder="lanes:&#10;- name: gpu-cluster&#10;  kind: slurm&#10;  queue: gpu"></textarea>
      <div class="lnimpbar"><label class="lnimpfile">Choose file… <input type="file" id="lnimpfile" accept=".yaml,.yml,.txt,text/yaml,text/plain"></label><span class="muted" id="lnimpfname"></span></div></div>
    <div id="lnimpproj" hidden><select id="lnimpsel" aria-label="project">${projs.map(p => `<option value="${esc(p.root)}">${esc(p.name)}: ${esc(p.lanes.join(', '))} (${esc(p.root)})</option>`).join('')}</select></div>
    <p class="frun"><button class="go" id="lnimpcheck">Read</button><span class="err" id="lnimperr"></span></p>
    <div id="lnimplist"></div></section>`;
  const kind = () => (box.querySelector('input[name=lnimpk]:checked') || {}).value;
  box.querySelectorAll('input[name=lnimpk]').forEach(r => r.onchange = () => { $('#lnimptext').hidden = kind() !== 'text'; $('#lnimpproj').hidden = kind() !== 'project'; });
  $('#lnimpclose').onclick = () => { box.innerHTML = ''; };
  $('#lnimpfile').onchange = e => {
    const f = e.target.files[0];
    if (!f) return;
    if (f.size > 256000) { $('#lnimperr').textContent = `${f.name}: larger than 256 kB, not a lanes.yaml`; return; }
    const rd = new FileReader();
    rd.onload = () => { box.querySelector('#lnimptext textarea').value = rd.result; $('#lnimpfname').textContent = f.name; $('#lnimpcheck').click(); };
    rd.readAsText(f);
  };
  $('#lnimpcheck').onclick = async () => {
    $('#lnimperr').textContent = '';
    const body = kind() === 'project' ? {project: $('#lnimpsel').value} : {text: box.querySelector('#lnimptext textarea').value};
    try { IMP.plan = await api('/api/project/lanes/import', body); IMP.saved = new Set(); }
    catch (e) { $('#lnimperr').textContent = e.message; $('#lnimplist').innerHTML = ''; return; }
    IMP.plan.label = kind() === 'project' ? `the project ${(projs.find(p => p.root === body.project) || {}).name || body.project}` : ($('#lnimpfname').textContent || 'the pasted lanes.yaml');
    drawImport();
  };
  box.scrollIntoView({block: 'start'});
  box.querySelector('#lnimptext textarea').focus({preventScroll: true});
}
function drawImport() {
  const P = IMP.plan, box = $('#lnimplist');
  if (!P || !box) return;
  const kn = (LANES || {}).kind_names || {};
  const scopeWord = s => s === 'project' ? 'this project only' : 'all my projects';
  const row = it => {
    const ln = it.lane || {}, done = IMP.saved.has(it.index);
    const head = `<b>${esc(it.name || `lane ${it.index + 1}`)}</b>${it.ok ? ` <span class="lnk">${esc(kn[ln.kind] || ln.kind)}</span> <span class="muted">${esc([ln.queue && 'queue ' + ln.queue, `${ln.gpus} GPU${ln.gpus === 1 ? '' : 's'}`, `${ln.cpus} cores`, memWord(ln)].filter(Boolean).join(' · '))}</span>` : ''}`;
    if (!it.ok) return `<div class="lnimprow bad" data-i="${it.index}"><div class="lnimphd">${head}</div><div class="err">Refused: ${esc(it.error)}</div>${(it.warnings || []).map(w => `<div class="err">${esc(w)}</div>`).join('')}</div>`;
    const notes = [];
    if ((it.kept || []).length) notes.push(`kept as given: ${it.kept.map(k => laneField(k).label || k).join(', ')}`);
    if (Object.keys(it.commands || {}).length) notes.push(`runs commands of its own: ${Object.keys(it.commands).map(k => CMD_LABEL[k] || k).join(', ')}`);
    if ((it.ignored || []).length) notes.push(`left out (not lane settings): ${it.ignored.join(', ')}`);
    const clash = it.clash ? `<div class="lnimpclash">${it.same ? `<span class="muted">The same as the cluster ${esc(it.clash.name)} saved here (${esc(scopeWord(it.clash.scope))}): nothing to import.</span>` :
      `A cluster named <b>${esc(it.clash.name)}</b> is saved here already (${esc(scopeWord(it.clash.scope))}).
       <label><input type="radio" name="lnimpact${it.index}" value="rename" checked> Add it as</label> <input class="lnimpname" value="${esc(it.suggest)}" aria-label="new name" spellcheck="false">
       <label><input type="radio" name="lnimpact${it.index}" value="replace"> Replace ${esc(it.clash.name)}</label>`}</div>`
      : it.suggest !== it.name ? `<div class="lnimpclash">The name is given twice in this file: <label>add it as <input class="lnimpname" value="${esc(it.suggest)}" aria-label="new name" spellcheck="false"></label></div>` : '';
    return `<div class="lnimprow" data-i="${it.index}"><div class="lnimphd">${head}<span class="lnimpgo">${done ? '<span class="lnok">saved</span>' : it.same ? '' : `<button data-review="${it.index}">Review…</button>`}</span></div>
      ${(it.warnings || []).map(w => `<div class="err">${esc(w)}</div>`).join('')}${clash}${notes.length ? `<div class="muted lnimpnotes">${esc(notes.join(' · '))}</div>` : ''}</div>`;
  };
  box.innerHTML = `<p class="muted">${P.lanes.length} cluster${P.lanes.length === 1 ? '' : 's'} found: ${P.lanes.filter(x => x.ok && !x.same).length} to import${P.lanes.some(x => x.same) ? `, ${P.lanes.filter(x => x.same).length} already here` : ''}${P.lanes.length > P.n_ok ? `, ${P.lanes.length - P.n_ok} refused` : ''}.</p>${P.lanes.map(row).join('')}`;
  box.querySelectorAll('[data-review]').forEach(b => b.onclick = () => {
    const it = P.lanes[+b.dataset.review], r = b.closest('.lnimprow');
    const act = (r.querySelector(`input[name=lnimpact${it.index}]:checked`) || {}).value || (it.suggest !== it.name ? 'rename' : 'add');
    const nm = act === 'replace' ? it.clash.name : act === 'rename' ? ((r.querySelector('.lnimpname') || {}).value || it.suggest).trim() : it.name;
    const old = act === 'replace' ? (LANES.lanes || []).find(x => x.name === it.clash.name) : null;
    laneEditor(Object.assign({}, it.lane, {name: nm}), {source: P.label || 'a lanes.yaml', replace: act === 'replace', oldName: act === 'replace' ? it.clash.name : null,
      scope: old ? old.scope : 'user', commands: it.commands, warnings: it.warnings, lane: it.lane, done: () => { IMP.saved.add(it.index); drawImport(); }});
  });
}
async function laneExport(name, box) {
  if (!box) return;
  let r;
  try { r = await api('/api/project/lanes/export' + (name ? '?name=' + encodeURIComponent(name) : '')); }
  catch (e) { box.innerHTML = `<div class="err">${esc(e.message)}</div>`; return; }
  const fn = (name || 'lanes') + '.yaml';
  box.innerHTML = `<div class="lnexp"><div class="muted">${esc(name ? `The cluster ${name}` : `${r.names.length} clusters`)} as lanes.yaml text: paste it into <b>Import…</b> on another dashboard, or add it to a lanes.yaml.
      The GPU survey is left out (surveyed again there).</div><textarea rows="${Math.min(16, r.yaml.split('\n').length + 1)}" readonly spellcheck="false" aria-label="lanes.yaml text">${esc(r.yaml)}</textarea>
    <div class="lnimpbar"><button data-copy>Copy</button><button class="quiet" data-dl>Download ${esc(fn)}</button><button class="quiet" data-x>Close</button><span class="muted" data-msg></span></div></div>`;
  const ta = box.querySelector('textarea'), say = t => { box.querySelector('[data-msg]').textContent = t; };
  box.querySelector('[data-copy]').onclick = async () => {
    try { await navigator.clipboard.writeText(r.yaml); say('copied'); }
    catch (e) { ta.focus(); ta.select(); let ok = false; try { ok = document.execCommand('copy'); } catch (x) {} say(ok ? 'copied' : 'selected: copy it with Ctrl+C'); }
  };
  box.querySelector('[data-dl]').onclick = () => {
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([r.yaml], {type: 'text/yaml'})); a.download = fn;
    document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  };
  box.querySelector('[data-x]').onclick = () => { box.innerHTML = ''; };
}

// --- add / edit a cluster: six numbered steps for the fields every cluster needs, the script and commands folded away
const CS_LIST = {slurm: 'sinfo -s', lsf: 'bqueues', pbs: 'qstat -Q', sge: 'qconf -sql'};      // lists the queues there
const CS_ACCT = {slurm: 'sacctmgr show assoc user=$USER', lsf: 'bugroup', pbs: '', sge: ''};
const CS_SETUP = {
  conda: ['source ~/miniconda3/etc/profile.d/conda.sh\nconda activate celeris', 'python'],
  module: ['module load cuda/12.8\nmodule load miniconda\nconda activate celeris', 'python'],
  venv: ['module load cuda/12.8\nsource ~/venvs/celeris/bin/activate', 'python'],
};
// imp (an imported lane, laneImport): {source (in words), replace (the lane of that name here is replaced), oldName,
// scope, commands (lanes.command_fields: what would run), warnings, lane (its avoid_hosts carried), done(name)}
function laneEditor(l, imp = null) {
  const L = LANES, isNew = !l || (!!imp && !imp.replace), d = Object.assign({}, L.defaults, l || {name: '', kind: 'slurm'});
  if (imp) d.scope = imp.scope || d.scope || 'user';
  const cmds = imp ? Object.entries(imp.commands || {}) : [];
  const row = (k, inp, extra = '') => `<div class="fr"><label for="le_${k}" id="ll_${k}">${esc(laneField(k).label)}</label><div>${inp}<div class="help" id="lh_${k}">${esc(laneField(k).help)}${extra}</div></div></div>`;
  const txt = (k, ph = '') => row(k, `<input id="le_${k}" value="${esc(d[k] ?? '')}" placeholder="${esc(ph)}" spellcheck="false">`);
  const num = (k, extra = '') => row(k, `<input id="le_${k}" type="number" min="0" step="any" value="${esc(d[k] ?? 0)}" style="max-width:9em">`, extra);
  const area = (k, rows, ph = '', extra = '') => row(k, `<textarea id="le_${k}" rows="${rows}" spellcheck="false" placeholder="${esc(ph)}">${esc(d[k] || '')}</textarea>`, extra);
  const step = (n, title, body, note = '') => `<div class="lestep"><h3><span class="n">${n}</span>${title}</h3>${note ? `<p class="help lenote">${note}</p>` : ''}${body}</div>`;
  const pm = (d.path_map || []).map(p => p.join(' = ')).join('\n');
  const kinds = Object.entries(L.kind_names).map(([k, n]) => `<label class="lekind"><input type="radio" name="le_kind" value="${k}" ${k === d.kind ? 'checked' : ''}><b>${esc(n.replace(/ \(.*/, ''))}</b><span class="muted">${esc({slurm: 'sbatch, squeue', lsf: 'bsub, bjobs', pbs: 'qsub, qstat', sge: 'qsub, qstat', custom: 'your own commands'}[k] || '')}</span></label>`).join('');
  const impHtml = !imp ? '' : `<div class="lnimpnote"><p><b>Imported from ${esc(imp.source)}</b>, not saved yet: check each step, <b>Preview script</b>, <b>Test</b>, then <b>Save</b>.
      ${imp.replace ? `Save replaces the cluster <b>${esc(imp.oldName)}</b> saved here.` : ''}</p>
      ${(imp.warnings || []).map(w => `<p class="err">${esc(w)}</p>`).join('')}
      ${cmds.length ? `<p><b>This lane brings commands of its own.</b> They run under your account on this machine or on the cluster's nodes. Read them before Test or Save:</p>
        ${cmds.map(([k, v]) => `<div class="lnacmd"><b>${esc(CMD_LABEL[k] || k)}</b><pre>${esc(String(v))}</pre></div>`).join('')}
        <label class="lecmdok"><input type="checkbox" id="lecmdok"> I have read these commands</label>` : ''}</div>`;
  $('#lnedit').innerHTML = `<section class="vcard lnform"><h2 class="csh" style="margin-top:0">${imp ? 'Import the cluster ' + esc(d.name) : isNew ? 'Add a cluster' : 'Cluster ' + esc(l.name)}</h2>
    ${impHtml}<p class="help lenote">Fill in the steps from top to bottom. <b>Preview script</b> shows what will be submitted; <b>Test</b> submits a tiny job and shows what the node sees; <b>Save</b> keeps it. Not sure about a value? Ask your cluster's administrators, or see the <a href="/docs/clusters#define-a-cluster-step-by-step" target="_blank" rel="noopener">step-by-step guide</a>.</p>
    ${step(1, 'Which queueing system does the cluster use?', `<div class="lekinds" role="radiogroup" aria-label="scheduler">${kinds}</div><div id="lefound" class="help"></div>`,
      'The command you submit jobs with tells: <code>sbatch</code> is Slurm, <code>bsub</code> LSF, <code>qsub</code> PBS / Torque or SGE (<code>qstat -help</code> names it).')}
    ${step(2, 'Where on the cluster', txt('queue', 'e.g. gpu') + txt('account', 'e.g. mylab (empty: your default)'), '<span id="lelist"></span>')}
    ${step(3, 'What each job asks for', num('gpus') + num('cpus') + num('mem_gb') + num('mem_per_cpu_gb') + txt('time', '24:00:00') + nodePickHtml('le', l || {}, d.hosts), 'Defaults for every job sent there; a job\'s form can change them for that job (a 3D refinement may want more time).')}
    ${step(4, 'Starting Celeris on a node', `<div class="lepresets"><span class="muted">Fill in an example:</span> <button type="button" data-pre="conda">conda environment</button><button type="button" data-pre="module">modules + conda</button><button type="button" data-pre="venv">virtual environment</button><button type="button" data-pre="here" title="${esc(L.python_here)}">this machine's Python</button></div>`
      + area('setup', 3, 'source ~/miniconda3/etc/profile.d/conda.sh\nconda activate celeris') + txt('python', 'python'),
      'The node must run the same Celeris as this dashboard. The test (below) shows the Python, Celeris and PyTorch the node finds.')}
    ${step(5, 'Paths on the nodes', area('path_map', 2, '/data/projects = /cluster/data/projects', `<br><span class="muted">This project is at <code>${esc(L.project_root)}</code> here.</span>`)
      + txt('scratch', '$TMPDIR') + num('scratch_gb'), 'Leave the mapping empty when the nodes see this project at the same path. For scratch, most clusters give each job a folder on the node\'s own disk as $TMPDIR.')}
    ${step(6, 'Name and where to keep it', txt('name', 'e.g. gpu-cluster') + row('scope', `<select id="le_scope"><option value="user" ${d.scope !== 'project' ? 'selected' : ''}>All my projects (${esc(L.user_file)})</option><option value="project" ${d.scope === 'project' ? 'selected' : ''}>Only this project (its project.json)</option></select>`))}
    <details class="adv" ${cmds.length ? 'open' : ''}><summary>Script and commands <span class="muted">built in for the scheduler; change them only if your site needs it (a login node to submit from, a GPU resource name, …)</span></summary>
      ${area('extra', 2, '--qos=high')}
      ${area('template', 14)}${txt('shell', 'ssh -T login-node bash --norc --noprofile -s')}${txt('submit')}${txt('status')}${txt('final')}${txt('cancel')}${txt('job_id')}${txt('parse')}${num('poll_s')}${num('stuck_s')}${num('chain')}${row('pack', `<select id="le_pack" style="max-width:9em"><option value="0" ${d.pack ? '' : 'selected'}>no</option><option value="1" ${d.pack ? 'selected' : ''}>yes</option></select>`)}${num('movie_parts')}${num('max_submits_day')}${row('live_long', `<select id="le_live_long" style="max-width:9em"><option value="1" ${d.live_long === false ? '' : 'selected'}>yes</option><option value="0" ${d.live_long === false ? 'selected' : ''}>no</option></select>`)}${num('live_every_s')}${num('live_batch')}</details>
    <p class="frun"><button id="leprev">Preview script</button><button id="letest" title="submit a tiny job with these settings (saved or not)">Test</button>
      <button class="go" id="lesave">Save</button><button class="quiet" id="lecancel">Cancel</button> <span class="err" id="leerr"></span></p>
    <div id="letestbox" class="lntest"></div><pre class="lnlog" id="leprevbox" hidden></pre></section>`;
  $('#le_path_map').value = pm;
  const kind = () => (document.querySelector('input[name=le_kind]:checked') || {}).value || 'slurm';
  const onKind = () => {                       // the scheduler's own words, commands found here, its script as placeholders
    const k = kind(), K = L.kinds[k] || {}, found = (L.found || {})[k] || {};
    ['template', 'submit', 'status', 'final', 'cancel', 'job_id', 'parse'].forEach(x => { const el = $('#le_' + x); if (el) el.placeholder = K[x] || ''; });
    $('#ll_queue').textContent = k === 'slurm' ? 'Partition' : 'Queue';
    const miss = Object.entries(found).filter(([, ok]) => !ok).map(([c]) => c);
    $('#lefound').innerHTML = k === 'custom' ? 'Give the submit, status and cancel commands under <b>Script and commands</b> below.'
      : !Object.keys(found).length ? '' : miss.length
        ? `<span class="err">Not found on this machine: ${miss.map(c => `<code>${esc(c)}</code>`).join(' ')}.</span> This machine must be able to run them. If only a login node can, put <code>ssh login-node</code> before each command under <b>Script and commands</b> (with a key that needs no password).`
        : `<span class="lnok">Found on this machine: ${Object.keys(found).map(c => `<code>${esc(c)}</code>`).join(' ')}</span>`;
    $('#lelist').innerHTML = CS_LIST[k] ? `On the cluster, <code>${esc(CS_LIST[k])}</code> lists the ${k === 'slurm' ? 'partitions' : 'queues'}${CS_ACCT[k] ? `, <code>${esc(CS_ACCT[k])}</code> your accounts` : ''}.` : '';
  };
  const leNodes = wireNodePick('le', () => Object.assign({}, l || {}, {kind: kind(), template: $('#le_template').value}), () => +$('#le_gpus').value || 0);
  document.querySelectorAll('input[name=le_kind]').forEach(r => r.onchange = () => { onKind(); leNodes(); }); onKind();
  $('#le_template').addEventListener('input', leNodes);
  $('#le_gpus').addEventListener('input', leNodes);
  document.querySelectorAll('[data-pre]').forEach(b => b.onclick = async () => {
    if (b.dataset.pre === 'here') { $('#le_python').value = L.python_here; return; }
    const [s, p] = CS_SETUP[b.dataset.pre];
    if ($('#le_setup').value.trim() && !await ask('Replace the setup lines with the example?')) return;
    $('#le_setup').value = s; $('#le_python').value = p;
  });
  const value = () => {
    const o = {kind: kind()};
    ['name', 'queue', 'account', 'time', 'setup', 'python', 'scratch', 'extra', 'template', 'shell', 'submit', 'status', 'final', 'cancel', 'job_id', 'parse'].forEach(k => { o[k] = $('#le_' + k).value; });
    ['gpus', 'cpus', 'mem_gb', 'mem_per_cpu_gb', 'scratch_gb', 'poll_s', 'stuck_s', 'chain', 'movie_parts', 'max_submits_day', 'live_every_s', 'live_batch'].forEach(k => { o[k] = +$('#le_' + k).value || 0; });
    o.pack = $('#le_pack').value === '1';
    o.live_long = $('#le_live_long').value === '1';
    o.name = o.name.trim() || ('my-' + o.kind);
    o.path_map = $('#le_path_map').value.split('\n').map(x => x.split('=').map(s => s.trim())).filter(p => p.length === 2 && p[0] && p[1]);
    const hv = nodePickValue('le');                      // the lane's default nodes ([]: any node)
    if (hv === null) throw new Error(CelerisNodePick.NONE_TICKED);   // (shown under the form: #leerr)
    if (hv !== undefined) o.hosts = hv;
    if (imp && (imp.lane || {}).avoid_hosts && imp.lane.avoid_hosts.length) o.avoid_hosts = imp.lane.avoid_hosts;   // (carried: the editor has no field)
    return o;
  };
  const read = () => !cmds.length || ($('#lecmdok') || {}).checked;      // an imported lane's commands ticked as read
  const impBody = () => imp ? {imported: true, commands_read: !!read()} : {};
  const needRead = () => { if (!read()) throw new Error('Read the commands this imported lane brings (above) and tick "I have read these commands" first.'); };
  $('#lesave').onclick = async () => {
    $('#leerr').textContent = '';
    try {
      const v = value(); needRead();
      await api('/api/project/lanes', Object.assign({lane: v, scope: $('#le_scope').value, old_name: isNew ? null : imp ? imp.oldName : l.name}, impBody()));
      await loadLanes({refresh: true}); $('#lnedit').innerHTML = '';
      SURVEYED.add(v.name); drawLanes();
      if (imp && imp.done) imp.done(v.name);
      if (v.kind !== 'custom') laneSurvey(v.name);       // saved (queue may have changed): its GPUs, the scheduler's list
    }
    catch (e) { $('#leerr').textContent = e.message; }
  };
  $('#letest').onclick = () => { $('#leerr').textContent = '';
    try { const v = value(); needRead(); laneTest(Object.assign({lane: v}, impBody()), $('#letestbox'), $('#letest')); } catch (e) { $('#leerr').textContent = e.message; } };
  $('#leprev').onclick = async () => {
    $('#leerr').textContent = '';
    try { const r = await api('/api/project/lanes/preview', {lane: value()}); $('#leprevbox').textContent = r.script; $('#leprevbox').hidden = false; }
    catch (e) { $('#leerr').textContent = e.message; }
  };
  $('#lecancel').onclick = () => { $('#lnedit').innerHTML = ''; };
  // the field taking the focus brought into view (a new cluster: the form from its start, step 1 near its top; Edit: step 2's
  // queue, centred - a short window or large text leaves it below the form's start), then focused without a scroll of its own.
  // At once, not smooth: the cards above still fill in (storage, GPUs, the clusters' survey) and cut a smooth scroll short -
  // the form was left 1,600 px below the window - while the scroller's anchoring keeps an instant one in place. The form itself,
  // not #lnedit: #lnedit is a flex item of the Clusters section, so the form's top margin no longer collapses through it
  const first = imp && cmds.length ? $('#lecmdok') : isNew ? document.querySelector('input[name=le_kind]:checked') : $('#le_queue');
  (isNew || imp ? $('#lnedit .lnform') : first.closest('.fr')).scrollIntoView({block: isNew || imp ? 'start' : 'center'});
  first.focus({preventScroll: true});
}
if ($('#compute')) $('#compute').onclick = () => computePage();
if ($('#logoutbtn')) $('#logoutbtn').onclick = () => { Promise.resolve(window.CelerisTomoVol && CelerisTomoVol.clear()).then(() => fetch('/logout' + (typeof PROJECT !== 'undefined' && PROJECT ? '?project=' + encodeURIComponent(PROJECT) : ''), {method: 'POST'})).finally(() => { location.href = '/login' + (typeof PROJECT !== 'undefined' && PROJECT ? '?project=' + encodeURIComponent(PROJECT) : ''); }); };
