// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Rules on picks' values ({col, min, max}; a missing bound is open), with no DOM so node runs it too
// (tests/test_tm_filter_omit.py checks it against celeris.pickthreshold.rules_mask, the source of truth):
//   inside(rules, V, i, skip)  pick i inside every rule's range; V = {col: values} with 'score' among them; a value
//                              the pick lacks (null, NaN, a column V does not have) is out, as on the server; the rule on
//                              column skip is not applied (the Filters histogram shows that value)
//   mask(rules, V)             inside() for every pick (length of V.score)
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M; else root.CelerisPickRules = M;
})(typeof self !== 'undefined' ? self : this, function () {
  const inside = (rules, V, i, skip) => (rules || []).every(r => {
    if (r.col === skip) return true;
    const a = V && V[r.col];
    if (!a) return false;
    const v = a[i];
    if (v == null || typeof v !== 'number' || !isFinite(v)) return false;
    return (r.min == null || v >= r.min) && (r.max == null || v <= r.max);
  });
  const mask = (rules, V) => ((V && V.score) || []).map((_, i) => inside(rules, V, i));
  return {inside, mask};
});
