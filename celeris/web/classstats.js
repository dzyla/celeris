// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Per-class statistics at the top of a multi-class 3D job's page (Class3D, HeteroRefine, InitialModel with several
// models, ModeMaps): each class's particles, share, resolution and how sure its assignments are (the class table),
// and how the run separated them (the iteration history: class sizes, particles changing class, the median largest
// posterior, resolution per class). From the job's summary only (class_table, class_history, history); jobs written
// before a key existed show what they have. Colours: the figures' and the 3D viewer's (class k in all).
// window.CelerisClassStats = {wants(job), mount(host, {job, plotLayout, theme, onClass(k)})}
(function () {
  'use strict';
  const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const COLORS = () => (window.CelerisVolume && CelerisVolume.MAPCOLORS) || ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#008300', '#9085e9', '#e66767'];
  const color = k => { const C = [...COLORS().slice(0, 8), '#9c755f', '#bab0ac']; return C[k % C.length]; };      // (classes 9, 10: as CAT)
  const REPRO_MIN = 0.3;     // class3d.REPRO_MIN: a class difference reproduced by the half sets on their own
  const NOT = ['Class2D', 'Select', 'StatePathway'];   // StatePathway: its page's state cards (population vs core particles)

  // the iterations: [{it, pops, share, res, changed, maxpost, reslim}], from class_history (pops, share, res) and the
  // job's own history (changed / switched, max_posterior), matched by iteration
  function iterations(s) {
    const h = Array.isArray(s.history) ? s.history : [], ch = Array.isArray(s.class_history) ? s.class_history : [];
    const byIt = new Map(h.filter(x => x && x.it != null).map(x => [x.it, x]));
    const src = ch.length ? ch : h.filter(x => Array.isArray(x.pops) && x.pops.length > 1);
    return src.map(c => {
      const o = byIt.get(c.it) || {}, pops = c.pops || o.pops || [], n = pops.reduce((a, b) => a + b, 0) || 1;
      return {it: c.it, pops, share: c.share || pops.map(p => p / n), res: c.res || o.res || [],
              changed: o.changed ?? o.switched ?? c.changed, maxpost: o.max_posterior ?? c.max_posterior, reslim: c.res_limit_a ?? o.res_limit_a};
    });
  }
  function rows(s, its) {
    const t = Array.isArray(s.class_table) ? s.class_table : [];
    if (t.length) return t.map(r => ({cls: +r.cls, n: r.particles, share: r.share, res: r.resolution_solvent_mask_a ?? r.resolution_a,
      sharp: r.sharpened_resolution_a, conf: typeof r.confident === 'number' && r.particles ? r.confident / r.particles : null,
      hist: r.max_posterior_hist || null, name: r.reference || r.label || null,
      val: r.validation && typeof r.validation === 'object' ? r.validation : null,
      // helical classes: each class's own screw (HeteroRefine: per class; Class3D: one for all), filaments, and the
      // half-set correlation of its difference from the mean map (check_halves)
      rise: r.rise_a, twist: r.twist_deg, cross: r.crossover_a, fil: r.filaments, rep: r.reproducibility_r,
      repv: typeof r.reproducibility === 'string' ? r.reproducibility : null,   // Class3D: reproduced / weak / null-like / no pair
      resNote: r.resolution_not_a_test || null}));
    const last = its[its.length - 1];                // an older job without a class table: its last iteration
    if (!last) return [];
    const n = last.pops.reduce((a, b) => a + b, 0) || 1;
    return last.pops.map((p, k) => ({cls: k + 1, n: p, share: p / n, res: last.res[k], conf: null, hist: null}));
  }
  function wants(j) {
    if (!j || NOT.includes(j.type) || !['finished', 'running'].includes(j.status)) return false;
    const s = j.summary || {};
    return (Array.isArray(s.class_table) && s.class_table.length > 1) || iterations(s).some(x => x.pops.length > 1);
  }
  // a class's posterior histogram as a small bar chart (10 bins 0..1; the bars past 0.9 are the confident ones)
  function spark(hist, col) {
    if (!hist || !hist.length) return '';
    const m = Math.max(...hist, 1), w = 4.4;
    return `<svg class="ccsh" viewBox="0 0 ${hist.length * w} 18" role="img" aria-label="largest posterior of its particles, 0 to 1">${hist.map((v, i) =>
      `<rect x="${(i * w).toFixed(1)}" y="${(18 - 17 * v / m).toFixed(1)}" width="${w - 0.8}" height="${(17 * v / m).toFixed(1)}" fill="${col}" opacity="${i >= hist.length - 1 ? 1 : 0.45}"/>`).join('')}</svg>`;
  }
  async function mount(host, {job, plotLayout, theme, onClass}) {
    const s = job.summary || {}, its = iterations(s), R = rows(s, its);
    if (!R.length) { host.remove(); return; }
    const total = R.reduce((a, r) => a + (r.n || 0), 0), maxShare = Math.max(...R.map(r => r.share || 0), 1e-9);
    const hasRes = R.some(r => typeof r.res === 'number'), hasConf = R.some(r => r.conf != null), hasHist = R.some(r => r.hist);
    // each class's own half-set record (HeteroRefine: from its own FSC crossing, validation.attach_classes)
    const hasVal = R.some(r => r.val), VW = {verified: 'kept apart, not a test of the map', unknown: 'unknown', compromised: 'compromised'};   // validation.SHORT: never the stored word
    const hasHel = R.some(r => typeof r.rise === 'number'), hasFil = R.some(r => typeof r.fil === 'number'),
          hasRep = R.some(r => typeof r.rep === 'number' || r.repv);
    // classes assigned before the half-set split (SubtomoRefine from a table's classes): the halves' r is no test
    const repNot = s.reproducibility && s.reproducibility.not_a_test ? String(s.reproducibility.not_a_test) : '';
    // reproduced: the class's difference from the mean map correlates between the half sets by r >= REPRO_MIN
    // (class3d.REPRO_MIN)
    // Class3D's stored reading (class3d.repro_verdict): weak = above size-matched random splits of the half sets, not
    // reproduced and not greyed; null-like or no pair in a half set: not reproduced
    const REPV = {reproduced: 'reproduced', weak: 'weak, above the null', 'null-like': 'like the null', 'not reproduced': 'not reproduced'};
    const repOk = r => repNot ? null : r.repv ? (r.repv === 'reproduced' ? true : r.repv === 'weak' ? null : false)
      : typeof r.rep === 'number' ? r.rep >= REPRO_MIN : null;
    const repCell = r => typeof r.rep !== 'number' ? (r.repv && !repNot ? `<span class="ccs-norep">${esc(r.repv)}</span>` : '–') : repNot
      ? `<span class="muted" title="${esc(repNot)}">${r.rep.toFixed(2)} (not a test)</span>`
      : `${r.rep.toFixed(2)} <span class="${repOk(r) ? 'ccs-rep' : repOk(r) === null ? 'muted' : 'ccs-norep'}">${r.repv ? esc(REPV[r.repv] || r.repv) : repOk(r) ? 'reproduced' : 'not reproduced'}</span>`;
    // Class3D: each half set classified alone, its classes matched to the other half's (not to these classes): the pairs'
    // r as a line under the table, and no class marked one by one; none reproduced: every class is in question
    const RP = s.reproducibility && Array.isArray(s.reproducibility.pairs) && !repNot && !hasRep ? s.reproducibility.pairs.filter(p => typeof p.r === 'number') : [];
    const repNone = RP.length > 0 && !RP.some(p => p.r >= REPRO_MIN);
    const repLine = RP.length ? `<p class="ccs-repl"><b>Half sets classified alone:</b> ${RP.filter(p => p.r >= REPRO_MIN).length} of ${RP.length} class differences reproduced (r ≥ ${REPRO_MIN}):
      ${RP.map(p => `<span class="${p.r >= REPRO_MIN ? 'ccs-rep' : 'ccs-norep'}" title="share of each half set: ${(100 * (p.share_half1 || 0)).toFixed(0)} / ${(100 * (p.share_half2 || 0)).toFixed(0)} %">r ${p.r.toFixed(2)}</span>`).join(', ')}
      <span class="muted">· each half set's classes are matched to the other half's, not to the classes above, so no class here is marked one by one${repNone ? '; with none reproduced, the classes may be one population split by noise' : ''}.</span></p>` : '';
    const greyed = r => repNone || repOk(r) === false;
    const helCell = r => typeof r.rise === 'number' ? `${r.rise.toFixed(3)} Å / ${(r.twist ?? 0).toFixed(3)}°${typeof r.cross === 'number' && isFinite(r.cross) ? ` <span class="muted" title="crossover = 180° × rise / |twist|">(${Math.round(r.cross).toLocaleString()} Å)</span>` : ''}` : '–';
    const last = its[its.length - 1] || {};
    const mmp = s.median_max_posterior ?? last.maxpost;
    const note = [its.length ? `${its.length} iterations` : '', typeof last.changed === 'number' ? `${(100 * last.changed).toFixed(1)}% changed class in the last` : '',
      typeof mmp === 'number' ? `median largest posterior ${mmp.toFixed(2)}` : '', s.converged === true ? 'converged' : s.converged === false ? 'stopped before converging' : ''].filter(Boolean).join(' · ');
    host.innerHTML = `<div class="ccs-head"><h2>Classes</h2><span class="muted">${R.length} classes · ${total.toLocaleString()} particles${note ? ' · ' + esc(note) : ''}</span></div>
      <div class="ccs-grid ${its.length > 1 ? '' : 'one'}"><div class="ccs-tab"><table><thead><tr><th>Class</th><th>Particles</th><th class="ccs-sh">Share</th>${hasRes ? '<th title="corrected solvent-masked FSC 0.143">Resolution</th>' : ''}${hasConf ? '<th title="share of its particles whose largest posterior is over 0.9 (greyed: the class is not reproduced by the half sets, so a confident assignment says little)">Assigned with P &gt; 0.9</th>' : ''}${hasHist ? '<th title="its particles by their largest posterior, 0 (left) to 1 (right)">Posterior</th>' : ''}${hasVal ? '<th title="the half-set record of this class\'s own FSC crossing">Half sets</th>' : ''}${hasHel ? '<th title="the screw symmetry imposed on this class: rise / twist (crossover)">Rise / twist</th>' : ''}${hasFil ? '<th title="filaments whose segments are mostly in this class">Filaments</th>' : ''}${hasRep ? `<th title="correlation between the half sets of this class's difference from the mean map: reproduced at r ≥ ${REPRO_MIN} (two real states read 0.6 - 0.7 in simulations, one state split by noise ~0); Class3D also reads weak (above random splits of the same half sets into groups of the same sizes) or like the null, and says when a half set has no class of these particles">Halves r</th>` : ''}</tr></thead>
        <tbody>${R.map((r, i) => `<tr data-k="${r.cls}" ${onClass ? 'tabindex="0" title="show this class"' : ''}><td><span class="ccs-dot" style="background:${color(r.cls - 1)}"></span>${r.cls}${r.name ? ` <span class="muted">${esc(r.name)}</span>` : ''}</td>
          <td>${(r.n ?? 0).toLocaleString()}</td>
          <td class="ccs-sh"><span class="ccs-bar"><span style="width:${(100 * (r.share || 0) / maxShare).toFixed(1)}%;background:${color(r.cls - 1)}"></span></span>${typeof r.share === 'number' ? (100 * r.share).toFixed(1) + '%' : ''}</td>
          ${hasRes ? `<td>${typeof r.res === 'number' ? r.res.toFixed(2) + ' Å' : '–'}${r.resNote ? ` <span class="muted" title="${esc(r.resNote)}">(not a test)</span>` : ''}${typeof r.sharp === 'number' && Math.abs(r.sharp - r.res) > 0.005 ? ` <span class="muted" title="sharpened">(${r.sharp.toFixed(2)})</span>` : ''}</td>` : ''}
          ${hasConf ? `<td${greyed(r) ? ' class="ccs-grey" title="not reproduced by the half sets"' : ''}>${r.conf != null ? (100 * r.conf).toFixed(0) + '%' : '–'}</td>` : ''}${hasHist ? `<td>${spark(r.hist, color(r.cls - 1))}</td>` : ''}${hasVal ? `<td>${r.val ? `<span class="valword ${esc(r.val.status)}" title="${esc(r.val.summary || '')}">${esc(VW[r.val.status] || r.val.status)}</span>` : '–'}</td>` : ''}${hasHel ? `<td>${helCell(r)}</td>` : ''}${hasFil ? `<td>${typeof r.fil === 'number' ? r.fil.toLocaleString() : '–'}</td>` : ''}${hasRep ? `<td>${repCell(r)}</td>` : ''}</tr>`).join('')}</tbody></table>${repLine}</div>
        ${its.length > 1 ? `<div class="ccs-plot" id="ccs1"></div><div class="ccs-plot" id="ccs2"></div><div class="ccs-plot" id="ccs3"></div>` : ''}</div>`;
    if (onClass) host.querySelectorAll('tr[data-k]').forEach(tr => { const go = () => onClass(+tr.dataset.k); tr.onclick = go; tr.onkeydown = e => { if (e.key === 'Enter') go(); }; });
    if (its.length < 2 || !window.CelerisPlots) return;
    const P = await CelerisPlots.plotly(), T = theme, x = its.map(h => h.it), K = Math.max(...its.map(h => h.pops.length));
    const cfg = {displaylogo: false, responsive: true, displayModeBar: false};
    const base = (title, extra) => plotLayout(T, title, Object.assign({height: 210, margin: {l: 44, r: 12, t: 28, b: 32}, showlegend: false,
      xaxis: {title: {text: 'iteration', standoff: 2}, dtick: its.length > 12 ? undefined : 1}}, extra));
    // 1. class sizes per iteration, stacked
    P.react(host.querySelector('#ccs1'), Array.from({length: K}, (_, k) => ({type: 'scatter', mode: 'lines', stackgroup: 'one', name: `class ${k + 1}`,
      x, y: its.map(h => 100 * (h.share[k] || 0)), line: {color: color(k), width: 1}, fillcolor: color(k) + 'aa',
      customdata: its.map(h => h.pops[k] || 0), hovertemplate: `class ${k + 1}, it %{x}: %{y:.1f}% (%{customdata:,} particles)<extra></extra>`})),
      base('Class sizes', {yaxis: {range: [0, 100], ticksuffix: '%'}}), cfg);
    // 2. how settled the assignments are: particles changing class, median largest posterior
    const tr2 = [];
    if (its.some(h => typeof h.changed === 'number')) tr2.push({type: 'scatter', mode: 'lines+markers', name: 'changed class', x, y: its.map(h => typeof h.changed === 'number' ? 100 * h.changed : null),
      line: {color: T.ink, width: 1.6}, marker: {size: 4}, hovertemplate: 'it %{x}: %{y:.2f}% changed class<extra></extra>'});
    if (its.some(h => typeof h.maxpost === 'number')) tr2.push({type: 'scatter', mode: 'lines', name: 'largest posterior', x, y: its.map(h => h.maxpost ?? null), yaxis: 'y2',
      line: {color: T.ink3 || T.ink2, width: 1.4, dash: 'dot'}, hovertemplate: 'it %{x}: median largest posterior %{y:.3f}<extra></extra>'});
    if (tr2.length) P.react(host.querySelector('#ccs2'), tr2, base('Assignments settling', {showlegend: true, legend: {orientation: 'h', x: 1, xanchor: 'right', y: 1.02, yanchor: 'bottom', font: {size: 10}},
      yaxis: {title: {text: 'changed class', standoff: 2}, ticksuffix: '%', rangemode: 'tozero'}, yaxis2: {overlaying: 'y', side: 'right', range: [0, 1.02], showgrid: false, tickfont: {size: 10}, title: {text: 'posterior', font: {size: 10}}},
      margin: {l: 44, r: 40, t: 28, b: 32}}), cfg);
    else host.querySelector('#ccs2').remove();
    // 3. resolution per class per iteration (lower is better; a dashed line: the iterations' box limit)
    const tr3 = Array.from({length: K}, (_, k) => ({type: 'scatter', mode: 'lines+markers', name: `class ${k + 1}`, x, y: its.map(h => typeof h.res[k] === 'number' ? h.res[k] : null),
      line: {color: color(k), width: 1.6}, marker: {size: 4}, hovertemplate: `class ${k + 1}, it %{x}: %{y:.2f} Å<extra></extra>`}));
    if (tr3.some(t => t.y.some(v => v != null))) {
      const lim = its.map(h => h.reslim).filter(v => typeof v === 'number');
      P.react(host.querySelector('#ccs3'), tr3, base('Resolution per class', {yaxis: {ticksuffix: ' Å'},
        shapes: lim.length ? [{type: 'line', xref: 'paper', x0: 0, x1: 1, y0: Math.min(...lim), y1: Math.min(...lim), line: {color: T.axis, width: 1, dash: 'dash'}}] : []}), cfg);
    } else host.querySelector('#ccs3').remove();
  }
  window.CelerisClassStats = {wants, mount, iterations};
})();
