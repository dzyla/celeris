// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Shared by the live step, job page, gallery and 3D viewer. The server reports the actual sampled extent.
const CelerisViewFrame = (() => {
  'use strict';
  const key = 'celeris-v3-frame';
  const choices = [
    ['particle', 'particle size', 'The particle mask or the current 3D sphere, whichever is larger, plus a 10% margin'],
    ['tight', 'tight', 'Fit the density of this map'],
    ['box', 'whole box', 'Show the entire map box']
  ];
  const valid = value => choices.some(([k]) => k === value) ? value : 'particle';
  let unsaved = null;   // Private windows can deny writes. The menu still works for this page.
  function read(storage) {
    if (unsaved) return unsaved;
    try { return valid((storage || localStorage).getItem(key)); } catch { return 'particle'; }
  }
  function save(value, storage) {
    try { (storage || localStorage).setItem(key, valid(value)); unsaved = null; }
    catch { unsaved = valid(value); }
  }
  function extent(f) {
    return f && f.shown_a > 0 && f.box_a > 0 ? `showing ${Math.round(f.shown_a)} of ${Math.round(f.box_a)} Å box` : '';
  }
  return {choices, read, save, extent};
})();
if (typeof module === 'object' && module.exports) module.exports = CelerisViewFrame;
