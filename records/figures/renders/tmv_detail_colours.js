// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

async cv => { const m = cv.model; const n = m.residues; const a = new Uint8Array(3 * n); const tgt = TARGET;
  for (let i = 0; i < n; i++) a.set(tgt.length ? (tgt.includes(i) ? [255, 0, 0] : [0, 255, 0]) : (i < 154 ? [242, 179, 61] : i < 157 ? [222, 111, 182] : [150, 150, 150]), 3 * i);
  m.customColors(a); m.set({context: 'off', nbr_a: NBR}); const r = m.state.hi; m.focus(r, {span_a: SPAN, animate: false});
  m.zone({on: true, scope: 'near', around: r, radius_a: 2.2, n: NN}); return {n, r}; }
