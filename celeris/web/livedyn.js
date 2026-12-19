// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Live session's choices changed while it collects, on the stages' cards of the Live page (live.js): the pick
// stage's threshold and contamination limits with a preview from the stored candidates (livesession.set_pick_limits:
// applied to new micrographs, or to all with every micrograph extracted again), the micrograph gate's limits
// (curate.set_live_settings: applied at once to every micrograph), the particle filter's rules with what passed the
// last 2D round, and the select stage's choice of the newest round (rule by hand: carried on from your last choice,
// changed on the 2D classes' gallery). Nothing here chooses a value: every number is the user's.
let liveGal = null;                        // the 2D job whose gallery the Live page opened (dash.js stageGallery: back here)
const LiveDyn = (() => {
  const edit = {pick: {}};                 // values typed in a card, kept across the page's redraws (every 5 s)
  const open = {};                         // which card's editor is unfolded
  let prev = null, prevTimer = null, prevSeq = 0;
  const fmt = n => n == null ? '–' : (+n).toLocaleString();
  const id3 = i => String(i).padStart(3, '0');
  const det = (k, sum, body) => `<details class="lv-dyn" data-dyn="${k}" ${open[k] ? 'open' : ''}><summary>${sum}</summary>${body}</details>`;

  // ------------------------------------------------------------------ the pick stage: threshold and limits
  const PICK_FIELDS = [
    ['threshold', 'Threshold', 'the score a candidate needs to be a pick; empty: each micrograph\'s automatic threshold'],
    ['min_ice', 'P(ice) at least', 'leave out picks where the region map gives less than this probability of ice (0: no limit)'],
    ['max_std', 'Max. local contrast', 'leave out picks in regions of high local variance (carbon edges, contamination), in micrograph standard deviations'],
    ['max_mean', 'Max. local mean', 'leave out picks in very dark or bright regions (thick ice, holes), in micrograph standard deviations']];
  function prevHtml() {
    if (!prev) return 'Type a value: what it keeps is counted from the candidates the job has stored (nothing is picked again).';
    if (prev.error) return `<span class="lv-err">${esc(prev.error)}</span>`;
    const n = prev.now || {}, w = prev.new || {};
    const pm = v => v == null ? '–' : +v >= 10 ? Math.round(+v).toLocaleString() : (+v).toFixed(1);
    const same = n.picks === w.picks;
    return (same ? `<b>${fmt(n.picks)}</b> picks (${pm(n.per_mic)} per micrograph) with these values - type a value to see what it would keep`
      : `now <b>${fmt(n.picks)}</b> picks (${pm(n.per_mic)} per micrograph) → with these values <b>${fmt(w.picks)}</b> (${pm(w.per_mic)} per micrograph)`)
      + (w.estimated ? ` <span class="muted">· from ${fmt(prev.sampled)} of ${fmt(prev.micrographs)} micrographs</span>` : '')
      + (prev.score_range ? ` <span class="muted">· scores ${(+prev.score_range[0]).toPrecision(3)} to ${(+prev.score_range[1]).toPrecision(3)}</span>` : '')
      + (prev.note ? `<br><span class="muted">${esc(prev.note)}</span>` : '');
  }
  function pick(s) {
    const L = s.limits;
    if (!L) return '';
    const e = edit.pick, val = k => k in e ? e[k] : L[k] == null ? '' : L[k];
    const fields = PICK_FIELDS.filter(([k]) => k in L && !(k === 'min_ice' && L.kind === 'fil'));
    const auto = prev && prev.auto_median != null ? `automatic (median ${(+prev.auto_median).toPrecision(3)})` : 'automatic';
    return det('pick', `Threshold: ${esc(L.text || '')}${L.pending ? ' <span class="lv-wait">· being applied</span>' : ''}`,
      `<div class="lv-opts">${fields.map(([k, lab, t]) => `<label title="${esc(t)}">${lab}<input type="number" step="any" min="0" data-pt="${k}" value="${esc(String(val(k)))}" placeholder="${k === 'threshold' ? esc(auto) : k === 'min_ice' ? 'none' : ''}"></label>`).join('')}</div>
      <div class="lv-why" id="lptprev">${prevHtml()}</div>
      <div class="lv-dynb"><button class="lv-small" data-pta="new" title="${esc(s.job)} keeps the new picks on every micrograph it has picked and picks the new ones with them; the particles extracted so far stay as they are, the micrographs extracted from now on use the new picks">Apply to new micrographs</button>
        <button class="lv-small go" data-pta="all" title="as Apply to new micrographs, and every micrograph is extracted again with the new picks: a new Extract job takes the stage (the old one keeps its particles), ${s.template_route ? 'reconstruction and refinement start again on the new particles' : 'continuous 2D starts again on it from its last classes'}">Apply to all and re-extract</button></div>
      <div class="lv-why muted">The distance between picks and the particle size change the candidates themselves: they need a new picking job (⚙).</div>`);
  }
  function preview(job) {
    clearTimeout(prevTimer);
    prevTimer = setTimeout(async () => {
      const e = edit.pick, q = new URLSearchParams({job});
      q.set('threshold', !('threshold' in e) ? 'same' : e.threshold === '' ? 'auto' : e.threshold);
      for (const k of ['min_ice', 'max_std', 'max_mean']) if (k in e && e[k] !== '') q.set(k, e[k]);
      const seq = ++prevSeq;
      try { const r = await api('/api/project/pickthreshold/preview?' + q); if (seq === prevSeq) prev = r; }
      catch (er) { if (seq === prevSeq) prev = {error: er.message}; }
      if (seq === prevSeq && $('#lptprev')) $('#lptprev').innerHTML = prevHtml();
    }, 300);
  }
  async function applyPick(d, how) {
    const s = d.stages.find(x => x.stage === 'pick'), ex = d.stages.find(x => x.stage === 'extract'), e = edit.pick;
    const body = {apply: how, threshold: !('threshold' in e) ? 'same' : e.threshold === '' ? null : +e.threshold};
    for (const k of ['min_ice', 'max_std', 'max_mean']) if (k in e && e[k] !== '') body[k] = +e[k];
    if (how === 'all' && !await ask(`Extract every micrograph again with ${s.job}'s new picks? A new Extract job takes the stage once ${s.job.slice(0, 3)} has applied the change; ${ex.job || 'the extraction'} keeps its particles, and ${s.template_route ? 'reconstruction and refinement start again on the new particles' : 'continuous 2D starts again on the new particles from its last classes'}.`, {ok: 'Apply and re-extract'})) return;
    try {
      const r = await api('/api/project/session/pickthreshold', body);
      if (r.changed === false && how === 'new') alert('Nothing changed: these are the values the job has.');
      edit.pick = {}; prev = null;
    } catch (er) { alert(er.message); }
    if (document.activeElement && document.activeElement.blur) document.activeElement.blur();
    refresh();
  }

  // ------------------------------------------------------------------ a movie stage's numbers in the user's terms
  // (pipeline.live_counts: done of what its micrograph gate passes, made, left out and why; the gate's name opens it)
  function counts(s) {
    const c = s.counts;
    if (!c || !c.text) return '';
    let t = esc(c.text);
    if (c.gate) t = t.replace(esc(c.gate), `<a href="#" data-togate="1" title="the micrograph gate: its limits and verdicts (changed there, they apply at once)">${esc(c.gate)}</a>`);
    return `<div class="lv-why lv-counts">${t}</div>`;
  }

  // ------------------------------------------------------------------ the extract stage: a re-extraction asked for / made
  function extract(s) {
    const a = s.reextract, b = s.reextracted;
    return (a ? `<div class="lv-beside" title="Apply to all and re-extract on the pick card">every micrograph is to be extracted again: a new Extract job once ${id3(a.pick)} has applied its new threshold</div>` : '')
      + (b && !a ? `<div class="lv-why" title="${esc(new Date(b.t * 1000).toLocaleString())}">extracted again since ${new Date(b.t * 1000).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'})} (${esc(b.threshold || '')}): ${id3(b.new)} replaced ${id3(b.old)}, which keeps its ${fmt(b.old_particles)} particles of ${fmt(b.old_micrographs)} micrographs</div>` : '');
  }

  // ------------------------------------------------------------------ the micrograph gate: its limits
  // [setting, label, unit, scale (shown = stored / scale)] - the Curate page's LIMS (dash.js stageCurate)
  const GATE_FIELDS = [['max_ctf_fit_a', 'CTF fit worse than', 'Å', 1], ['min_defocus_a', 'defocus from', 'µm', 1e4],
    ['max_defocus_a', 'defocus to', 'µm', 1e4], ['max_astigmatism_a', 'astigmatism over', 'Å', 1], ['min_ctf_score', 'CTF score under', '', 1],
    ['min_phase_shift_deg', 'phase shift under', '°', 1], ['max_phase_shift_deg', 'phase shift over', '°', 1],
    ['min_ctf_rings', 'Thon rings under', '', 1], ['max_ctf_tilt_deg', 'ice tilt over', '°', 1], ['max_drift_a', 'drift over', 'Å', 1],
    ['max_local_rms_a', 'local motion over', 'Å', 1], ['min_ice_a', 'ice thinner than', 'Å', 1], ['max_ice_a', 'ice thicker than', 'Å', 1],
    ['max_ice_ring', 'water ring over', '%', 1]];
  function gate(s) {
    if (!s.job || !s.editable || !s.settings) return '';
    const v = k => { const x = s.settings[k]; return x == null || +x === emptyCurateLimit(k) ? '' : +(x / GATE_FIELDS.find(f => f[0] === k)[3]).toPrecision(4); };
    return det('micgate', `Limits${s.live ? ' <span class="lv-beside">● live</span>' : ''}`,
      `<div class="lv-why muted">${s.panel ? 'saved on the Motion & CTF page\'s micrograph panel' : 'kept by ' + esc(s.job)}; applied at once to every micrograph (empty: no limit) - your own verdicts win</div>
      <div class="lv-opts">${GATE_FIELDS.filter(([k]) => k in s.settings).map(([k, lab, u, sc]) => `<label title="reject micrographs with ${esc(lab)} this${u ? ' (' + u + ')' : ''}">${esc(lab)}${u ? ' (' + u + ')' : ''}<input type="number" step="any" data-gl="${k}" data-sc="${sc}" value="${esc(String(v(k)))}" placeholder="none"></label>`).join('')}</div>
      <div class="lv-dynb"><button class="lv-small" data-glgo="1" title="every micrograph with its statistics, the limits' verdict and yours: keep or reject any by hand">Go through the micrographs…</button></div>`);
  }
  async function setGate(d, inp) {
    const s = d.stages.find(x => x.stage === 'micgate');
    const v = inp.value === '' ? emptyCurateLimit(inp.dataset.gl) : +inp.value * +inp.dataset.sc;
    try { await api('/api/project/curate/limits', {job: s.job, settings: {[inp.dataset.gl]: v}}); }
    catch (er) { alert(er.message); }
    inp.blur(); refresh();
  }

  // ------------------------------------------------------------------ the particle filter: its rules on the card
  function filter(s) {
    const o = s.options, rules = o.rules || [], regs = o.regions || [];
    const chip = (r, i) => `<span class="lv-rule">${esc(r.col)} ${r.min == null ? '' : '≥ ' + (+r.min).toPrecision(3)} ${r.max == null ? '' : '≤ ' + (+r.max).toPrecision(3)}<button class="lv-x" data-rmrule="${i}" title="remove this rule (applies from the next 2D round)" aria-label="remove the rule on ${esc(r.col)}">✕</button></span>`;
    const lr = s.last_round;
    return `<div class="lv-rules">${rules.length || regs.length ? rules.map(chip).join('')
        + regs.map(r => `<span class="lv-rule">${r.op === 'sub' ? '− ' : ''}${esc(r.kind || 'region')} on ${esc(r.x)} × ${esc(r.y)}</span>`).join('')
        + (o.invert && regs.length ? '<span class="lv-rule">regions inverted</span>' : '') : '<span class="muted">no rules: every particle goes to 2D</span>'}
      <button class="lv-small" data-gate="1" title="the particles' values as histograms and plots: drag a range or draw a region; saved, it applies from the next 2D round">Set rules on histograms…</button></div>`
      + (lr && lr.of ? `<div class="lv-why" title="the rules that round used: ${esc((lr.rules || []).map(r => r.col).join(', ') || 'none')}">last 2D round (${esc(lr.job.slice(0, 3))} round ${lr.round || '?'}): <b>${fmt(lr.passed)}</b> of ${fmt(lr.of)} particles passed</div>` : '')
      + (rules.length || regs.length ? '<div class="lv-why muted">a change applies from the next 2D round on</div>' : '');
  }

  // ------------------------------------------------------------------ the select stage: the newest round's choice
  function select(s) {
    const g = s.gallery;
    if (!g || !g.round) return '';
    const by = g.carried ? `carried from your choice of round ${g.carried_round || '?'}${g.carried_from ? ' (' + esc(g.carried_from.slice(0, 3)) + ')' : ''}`
      : g.status === 'finished' && g.chosen ? (s.options.rule === 'hand' ? 'your choice' : 'by the rule') : '';
    const now = g.chosen && g.select_round != null ? `round ${g.select_round}${+g.select_round !== +g.round ? ` (round ${g.round} is done)` : ''}: <b>${g.chosen.length}</b>${g.classes ? ' of ' + g.classes : ''} classes kept${by ? ' - ' + by : ''}` : '';
    const hist = (g.rounds || []).slice(0, 4).map(r => `<span class="lv-rule" title="${esc(r.job)}">r${r.round || '?'}: ${r.classes} cls · ${fmt(r.particles)} · ${r.by}</span>`).join('');
    const can = s.options.rule === 'hand' && g.live !== false;
    return (now ? `<div class="lv-why" title="${esc(g.how || '')}">${now}</div>` : '')
      + (hist ? `<div class="lv-rules" title="the session's selections of ${esc(g.class2d)}, newest first: round, classes, particles, who chose">${hist}</div>` : '')
      + (can && !s.choose ? `<div class="lv-dynb"><button class="lv-small go" data-chg="${esc(g.class2d)}" data-cls="${esc((g.status === 'finished' && g.chosen ? g.chosen : []).join(','))}" title="the classes of ${esc(g.class2d)}'s newest round with this choice ticked: change it and save - it is carried on to the next rounds">Change the classes…</button></div>` : '')
      + (!can && s.options.rule !== 'hand' ? `<div class="lv-why muted">the rule chooses each round; set it to by hand to choose (your choice is then carried on to every new round)</div>` : '');
  }
  async function changeClasses(name, chosen) {
    const j = jobs.find(x => x.name === name);
    if (!j) return;
    liveFocus = 'select';
    document.querySelectorAll('.lv-card').forEach(c => c.classList.toggle('on', c.dataset.s === 'select'));
    $('#lfhead').innerHTML = `<h3>Select classes · ${esc(name)}, newest round</h3><span class="muted" style="font-size:12.5px">click the classes to keep, then Save selection: the session takes it and carries it on</span>`;
    galKept[name] = chosen;                  // (dash.js: the gallery opens with these ticked)
    liveGal = name; current = name;
    await stageGallery($('#stage'), j);
    $('#stage').scrollIntoView({block: 'start', behavior: 'smooth'});
  }

  function wire(d, set) {
    document.querySelectorAll('details.lv-dyn').forEach(x => x.ontoggle = () => {
      open[x.dataset.dyn] = x.open;
      if (x.open && x.dataset.dyn === 'pick') { const s = d.stages.find(y => y.stage === 'pick'); if (s && s.job) preview(s.job); }
    });
    document.querySelectorAll('[data-pt]').forEach(i => i.oninput = () => {
      edit.pick[i.dataset.pt] = i.value;
      const s = d.stages.find(y => y.stage === 'pick'); if (s && s.job) preview(s.job);
    });
    document.querySelectorAll('[data-pta]').forEach(b => b.onclick = () => applyPick(d, b.dataset.pta));
    document.querySelectorAll('[data-gl]').forEach(i => i.onchange = () => setGate(d, i));
    document.querySelectorAll('[data-glgo]').forEach(b => b.onclick = () => focusStage('micgate'));
    document.querySelectorAll('[data-togate]').forEach(a => a.onclick = ev => { ev.preventDefault(); ev.stopPropagation(); focusStage('micgate'); });
    document.querySelectorAll('[data-rmrule]').forEach(b => b.onclick = () => {
      const g = d.stages.find(y => y.stage === 'gate'), rules = (g.options.rules || []).filter((_, i) => i !== +b.dataset.rmrule);
      set({stage: 'gate', options: {rules}});
    });
    document.querySelectorAll('[data-chg]').forEach(b => b.onclick = () => changeClasses(b.dataset.chg, b.dataset.cls ? b.dataset.cls.split(',').map(Number) : []));
  }
  return {counts, pick, extract, gate, filter, select, wire};
})();
