// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The model editing page following the worker's re-checks (celeris/modelrecheck.py; no DOM, node runs it -
// tests/test_checkfollow.py). An edit's answer carries `checking` = its number; op "checked" (call(gen, since)) waits for
// that check and brings the problems put in after `since`. One request at a time; it asks again for the newest edit.
//   make({call, show, done})  call(gen, since) -> Promise of op "checked"'s answer; show(r): its problems put in the list;
//                             done(): every edit handed in is shown (the list and the numbers are current)
//   f.follow(gen)             an edit's number. A worker that ended when idle and started again numbers from 1: a number
//                             not above the last one is a new worker's - what the page showed is of the old one
//   f.pending                 an edit's check not shown yet
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.CelerisCheckFollow = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const ROUNDS = 40;
  function make({call, show, done}) {
    let gen = 0, shown = 0, epoch = 0, wait = null;
    const run = () => {
      if (wait) return;                                // (one waiting request: it asks again for the newest edit)
      if (shown >= gen) { done(); return; }
      const e0 = epoch;
      const p = (async () => {
        await null;                                    // (wait is set before any of this runs)
        let failed = false;
        try {
          for (let k = 0; k < ROUNDS && shown < gen && epoch === e0; k++) {
            const r = await call(gen, shown);
            if (epoch !== e0) break;                   // (an answer of the worker before: dropped)
            if (r.problems && r.gen > shown) { show(r); shown = r.gen; }
            if (!r.checking && r.gen >= gen) { shown = Math.max(shown, gen); break; }
          }
        } catch (err) { failed = true; }               // (the list stays as it was; the next edit asks again)
        finally {
          if (wait === p) wait = null;
          if (shown >= gen) done();
          else if (!failed || epoch !== e0) run();
        }
      })();
      wait = p;
    };
    return {
      follow(g) {
        g = +g;
        if (!(g > 0)) return;
        if (g <= gen) { epoch++; shown = 0; gen = g; wait = null; }   // (a new worker: its numbers start again)
        else gen = g;
        run();
      },
      get pending() { return shown < gen; },
      get gen() { return gen; },
      get shown() { return shown; },
      get waiting() { return !!wait; },
    };
  }
  return {make, ROUNDS};
});
