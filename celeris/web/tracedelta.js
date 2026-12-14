// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The model editing page's trace changed by the worker's delta (celeris/tracedelta.py: the same rules as its apply; no
// DOM, node runs it - tests/test_tracedelta.py):
//   apply(t, d)   a new trace: t's lists with their index values shifted (sh [from, by]), rows [p, p + del) replaced by
//                 ins (w values a row), then single values at `at` (val); d.set's values put in, d.drop's taken out. t is
//                 not changed.
//   copy(t)       a copy whose lists and residues the page may change (modelreport.js retrace keeps it; the live
//                 frames move its coordinates) without changing t
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.CelerisTraceDelta = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const isRes = name => name.startsWith('residues.');
  function apply(t, d) {
    const out = Object.assign({}, t);
    if (t.residues) out.residues = Object.assign({}, t.residues);
    for (const [name, q] of Object.entries(d.lists || {})) {
      const parent = isRes(name) ? out.residues : out, key = isRes(name) ? name.slice(9) : name;
      let old = parent[key];
      const w = q.w, p = q.p, del = q.del, sh = q.sh;
      if (sh && sh[1]) { const f = sh[0], by = sh[1]; old = old.map(v => (v >= f ? v + by : v)); }
      const nw = old.slice(0, p * w).concat(q.ins, old.slice((p + del) * w));
      const at = q.at || [], val = q.val || [];
      for (let k = 0; k < at.length; k++) nw[at[k]] = val[k];
      parent[key] = nw;
    }
    for (const name of d.drop || []) { if (isRes(name)) delete out.residues[name.slice(9)]; else delete out[name]; }
    for (const [k, v] of Object.entries(d.set || {})) { if (isRes(k)) out.residues[k.slice(9)] = v; else out[k] = v; }
    return out;
  }
  function copy(t) {
    const out = {};
    for (const [k, v] of Object.entries(t)) out[k] = Array.isArray(v) ? v.slice() : v;
    if (t.residues) { out.residues = {}; for (const [k, v] of Object.entries(t.residues)) out.residues[k] = Array.isArray(v) ? v.slice() : v; }
    return out;
  }
  return {apply, copy};
});
