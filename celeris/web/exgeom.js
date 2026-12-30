// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Exemplar's arithmetic (web/exemplar.js), no DOM: node runs it (tests/test_exemplar_page.py).
//   checklist(N, RS, extra)   the deposition targets: the live numbers N (modelstats.live's model) over the report's RS
//   columns(chain)            the sequence viewer's alignment columns: {p: reference position or null, x: residue or null}
//   motifHits(seq, pattern)   residue positions of a motif in a sequence (x / X: any residue)
//   orderQueue(L, how)        the fix queue's order: worst (summed severity of the open kinds - SEVERITY -, then lowest Q) or the sequence's
//   helps(E)                  a whole-model step kept: modelstats.effect's change of the whole model is a gain
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisExGeom = M;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const isNum = v => typeof v === 'number' && isFinite(v);
  // the report's work - free limit (modelval.work_free_limit: 0.06 up to 3 A, x (d / 3 A)^3 beyond), computed as there when absent
  const wfLimitOf = RS => isNum(RS.work_minus_free_limit) ? RS.work_minus_free_limit
    : 0.06 * Math.max(1, (isNum(RS.work_free_band_a) && RS.work_free_band_a > 0 ? RS.work_free_band_a : 3) / 3) ** 3;
  const num = (v, d = 2) => isNum(v) ? v.toFixed(d) : '–';

  // [{label, ok: true / false / null (not measured), v: text, kind: the Fix filter, seq: a sequence item, hint}]
  function checklist(N, RS, extra) {
    N = N || {}; RS = RS || {}; extra = extra || {};
    const q = (k, rk) => isNum(N[k]) ? N[k] : RS[rk ?? k];
    const out = [];
    const bond = q('bond_rmsd'), ang = q('angle_rmsd');
    out.push({label: 'Bond / angle rmsd within targets', ok: isNum(bond) && isNum(ang) ? bond <= 0.02 && ang <= 2.0 : null,
      v: `${num(bond, 4)} Å · ${num(ang, 2)}°`, hint: 'bond ≤ 0.02 Å, angle ≤ 2.0° against the restraint library', kind: 'bond'});
    // Rama-Z (Sobolev 2020) of the edited model when the fix queue has measured it (extra.model = fixqueue.model_items:
    // the whole-model items outside their range), else the report's
    const mz = (extra.model || []).find(m => m.kind === 'rama_z_whole'), rz = mz ? mz.value : RS.rama_z_whole;
    if (isNum(rz) || mz) out.push({label: 'Rama-Z within ±2', ok: extra.model ? !mz : Math.abs(rz) <= 2, v: extra.model && !mz ? 'within ±2 (edited model)' : num(rz, 2), kind: 'model',
      hint: 'Sobolev 2020: the whole Ramachandran distribution against reference structures; below −2 unusual φ / ψ, above +2 suspiciously ideal (over-restrained); not graded when refined against the same tables'});
    // the clash number and what it is: the editor's live number is MolProbity's all-atom clashscore (modeltools.Checks), a report's
    // is one too unless it is a quick or older report with heavy-atom contacts only (modelgeom.js clashNumber's rule)
    let cs, heavy = false;
    if (isNum(N.clash_score)) { cs = N.clash_score; heavy = N.clash_kind === 'heavy'; }
    else if (RS.clash_kind === 'all-atom') cs = RS.clash_score;
    else if (isNum(RS.clashscore)) cs = RS.clashscore;
    else { cs = RS.clash_score; heavy = true; }
    out.push(heavy ? {label: 'Heavy-atom contacts', ok: isNum(cs) ? cs <= 5 : null, v: num(cs, 1), hint: '≤ 5 heavy-atom contacts per 1000 atoms (no hydrogens placed, so not a clashscore)', kind: 'clash'}
      : {label: 'Clashscore', ok: isNum(cs) ? cs <= 10 : null, v: num(cs, 1), hint: '≤ 10: MolProbity\'s all-atom clashscore (hydrogens placed, atom pairs overlapping by 0.4 Å or more, per 1000 atoms)', kind: 'clash'});
    const rp = isNum(N.rama_outliers_pct) ? N.rama_outliers_pct : RS.rama_outliers_pct, rn = q('rama_outliers');
    out.push({label: 'Ramachandran outliers ≤ 0.2 %', ok: isNum(rp) ? rp <= 0.2 : null, v: `${num(rp, 2)} %${isNum(rn) ? ` · ${rn}` : ''}`, kind: 'rama'});
    const op = isNum(N.rotamer_outliers_pct) ? N.rotamer_outliers_pct : RS.rotamer_outliers_pct, on = isNum(N.rotamer_outliers) ? N.rotamer_outliers : RS.rotamer_outliers;
    out.push({label: 'Rotamer outliers ≤ 1 %', ok: isNum(op) ? op <= 1 : null, v: `${num(op, 2)} %${isNum(on) ? ` · ${on}` : ''}`, kind: 'rotamer'});
    const cc = q('cc_mask'), qq = isNum(N.q) ? N.q : RS.q_mean, qe = RS.q_expected;
    out.push({label: 'Map–model fit (CC_mask, Q vs expected)', ok: isNum(cc) ? cc >= 0.7 && (!isNum(qe) || !isNum(qq) || qq >= qe - 0.05) : null,
      v: `${num(cc, 2)} · ${num(qq, 2)}${isNum(qe) ? ` / ${num(qe, 2)}` : ''}`, hint: 'CC_mask ≥ 0.7 and Q within 0.05 of the expected Q at this resolution', kind: 'q'});
    const sq = extra.sequence;
    if (sq && sq.chains && sq.chains.length) {
      const m = sq.chains.filter(c => c.identity != null), bad = m.filter(c => c.identity < 0.99), none = sq.chains.length - m.length;
      out.push({label: 'Sequence matches the sample', ok: m.length ? !bad.length && !none : false,
        v: m.length ? `${num(100 * Math.min(...m.map(c => c.identity)), 1)} % · ${bad.reduce((s, c) => s + (c.mismatches || []).length, 0)} changes` : 'no chain matches',
        hint: none ? `${none} chain(s) match none of the sequences` : '', seq: true});
    } else out.push({label: 'Sequence matches the sample', ok: null, v: 'no sequence given', hint: 'Project > Sample (or exemplar --sequence) gives the sequences to compare with'});
    const nr = extra.residues || 0, nq = extra.outside;
    out.push({label: 'Residues outside density', ok: isNum(nq) && nr ? nq <= Math.max(1, 0.01 * nr) : null, v: isNum(nq) ? `${nq}` : '–',
      hint: 'residues whose Q is more than 0.3 below the expected; ≤ 1 % of the residues', kind: 'q'});
    if (isNum(RS.work_minus_free_mean)) out.push({label: `FSC work / free (refined against half ${RS.work_half || RS.use_half || ''})`, ok: RS.work_minus_free_mean <= wfLimitOf(RS),
      v: num(RS.work_minus_free_mean, 3), hint: `work − free mean to the resolution; above ${num(wfLimitOf(RS), 3)} (the limit at that resolution): overfitted to the work half`});
    else out.push({label: 'FSC work / free', ok: null, v: 'not tested', hint: 'a refinement against one half map (Refine model in map, use_half) tests for overfitting against the other'});
    // residues the user kept with their outlier (Fix > keep as is, fixall.py): listed for the deposition's notes
    const kept = extra.kept || [];
    if (kept.length) out.push({label: 'Intended outliers (kept as is)', ok: true,
      v: `${kept.length} residue${kept.length > 1 ? 's' : ''}: ${kept.slice(0, 6).map(k => String(k.key).replace(/:/g, ' ') + (k.kinds && k.kinds.length ? ` (${k.kinds.join(', ')})` : '')).join(', ')}${kept.length > 6 ? ' …' : ''}`,
      hint: 'residues kept with their outlier after review (the density supports them): left out of Fix all; name them in the deposition\'s validation notes'});
    return out;
  }

  // the alignment's columns, in order: each model residue at its reference position (an insertion: p null), the
  // reference positions without a residue (unmodelled: x null) where they fall
  function columns(ch) {
    const ref = ch.reference_sequence || '', out = [];
    if (!ref) { (ch.residues || []).forEach(x => out.push({p: null, x})); return out; }
    let j = 1;
    for (const x of ch.residues || []) {
      if (x.ref_pos == null) { out.push({p: null, x}); continue; }
      while (j < x.ref_pos) out.push({p: j++, x: null});
      out.push({p: j++, x});
    }
    while (j <= ref.length) out.push({p: j++, x: null});
    return out;
  }

  function motifHits(seq, pattern) {
    const hits = new Set(), p = String(pattern || '').replace(/[^A-Za-z]/g, '');
    if (!p || !seq) return hits;
    const re = new RegExp(p.replace(/x/gi, '.'), 'gi');
    let m;
    while ((m = re.exec(seq)) && m[0].length) { for (let k = m.index; k < m.index + m[0].length; k++) hits.add(k); re.lastIndex = m.index + 1; }
    return hits;
  }

  // worst first: the summed severity of a residue's open problems (a wrong backbone or chain before a strained angle,
  // the minor kinds last), then the lowest Q, then residue order
  const SEVERITY = {missing: 5, cis: 5, twisted: 4, rama: 4, cablam: 3, cbeta: 3, rotamer: 3, cageom: 2, clash: 2, q: 2, bond: 1, angle: 1,
    ramaa: 0.2, cispro: 0.2};
  const severity = e => (e.kinds || []).reduce((s, k) => s + (SEVERITY[k] ?? 1), 0);
  function orderQueue(L, how) {
    const s = (L || []).slice();
    if (how === 'seq') return s.sort((a, b) => a.r - b.r);
    return s.sort((a, b) => (severity(b) - severity(a)) || ((a.q ?? 9) - (b.q ?? 9)) || a.r - b.r);
  }

  // the fix queue by chain: a residue key is chain:number:name (fixqueue.py); the chains of every list in natural order
  // (shorter ids first: A ... Z, then AA; A0, AA, B1 by letter), each with its To fix count; inChain filters a list (and a Whole model item's residues)
  const chainOf = key => String(key == null ? '' : key).split(':')[0];
  const natural = (a, b) => (a.length - b.length) || (a < b ? -1 : a > b ? 1 : 0);
  function queueChains(QD) {
    const n = new Map();
    for (const t of ['to_fix', 'fixed', 'made_worse']) for (const e of (QD && QD[t]) || []) { const ch = chainOf(e.key); if (!n.has(ch)) n.set(ch, 0); if (t === 'to_fix') n.set(ch, n.get(ch) + 1); }
    for (const m of (QD && QD.model) || []) for (const x of m.residues || []) { const ch = chainOf(x.key); if (!n.has(ch)) n.set(ch, 0); }
    return [...n.keys()].sort(natural).map(ch => ({chain: ch, to_fix: n.get(ch)}));
  }
  const inChain = (L, ch) => ch ? (L || []).filter(e => chainOf(e.key) === ch) : (L || []);
  // the counts the tabs and kind chips show for one chain (the server's counts are of the whole model)
  function chainCounts(QD, ch) {
    const counts = {}, kinds = {};
    for (const t of ['to_fix', 'fixed', 'made_worse']) counts[t] = inChain((QD && QD[t]) || [], ch).length;
    const byc = QD && QD.kinds_by_chain;          // the server's per-chain counts (minor kinds alone are not in to_fix)
    const st = QD && QD.kinds_start_by_chain;
    if (byc) return {counts, kinds: Object.assign({}, byc[ch] || {}), start: st ? Object.assign({}, st[ch] || {}) : null};
    for (const e of inChain((QD && QD.to_fix) || [], ch)) for (const k of e.kinds || []) kinds[k] = (kinds[k] || 0) + 1;
    return {counts, kinds, start: null};
  }
  // a kind chip's number: what is open now first, the job's model's count after it - "2 (was 7)"; "8 (was 0)" = 8 new
  // ones the edits made (in Made worse); one number when nothing changed or the start is not known
  // ("Rama 0 (8)" read as 0 to fix while 8 were open)
  const kindCount = (left, start) => (start == null || start === (left || 0)) ? String(left || 0) : `${left || 0} (was ${start})`;

  // kept when 100 ΔCC_mask + 100 ΔQ - 0.5 ΔRama outliers - 0.25 Δrotamer outliers - 0.2 Δclashscore > 0 and the
  // geometry stays within bonds 0.025 Å / angles 2.5°
  function helps(E) {
    if (!E || !E.open) return false;
    const d = (E.model && E.model.change) || {}, a = (E.model && E.model.after) || {};
    const g = k => isNum(d[k]) ? d[k] : 0;
    const score = 100 * g('cc_mask') + 100 * g('q') - 0.5 * g('rama_outliers') - 0.25 * g('rotamer_outliers') - 0.2 * g('clash_score');
    return score > 0 && !(isNum(a.bond_rmsd) && a.bond_rmsd > 0.025) && !(isNum(a.angle_rmsd) && a.angle_rmsd > 2.5);
  }

  return {checklist, columns, motifHits, orderQueue, helps, SEVERITY, chainOf, queueChains, inChain, chainCounts, kindCount};
});
