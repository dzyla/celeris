// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Studio's model tree (docs/studio.md "The model list"): objects put together under a group name (spec
// objects[i].group) are listed under one row at their first member's place, with one eye for all of them; objects
// and groups are renamed in place. The commands:
//   rename #N name            an object's name (the list, the log)
//   group #N[,M ...] name     the objects put into the group (made when new)
//   group #N none             the objects out of their group
//   group name rename new     a group renamed
//   group name delete         a group taken apart (its objects stay in the scene)
// A group's eye runs hide #a,b models / show #a,b models; its x runs close #a,b.
// Pure parts (rows, the commands' parsing) run in node (tests/test_studio_tree.py).
//   CelerisStudioTree.register(CelerisStudioCmd) (a page: at load); .rows(objects) -> [{object: k} | {group: name, members: [k ...]}]
(function (root) {
  'use strict';
  const NAME_MAX = 120, GROUP_MAX = 60;
  const clean = (s, max) => String(s == null ? '' : s).replace(/\s+/g, ' ').trim().slice(0, max);
  // the list's rows in object order: an object alone, or a group at its first member's place with all its members
  function rows(objects) {
    const out = [], at = new Map();
    (objects || []).forEach((o, k) => {
      const g = o && o.group ? clean(o.group, GROUP_MAX) : '';
      if (!g) { out.push({object: k}); return; }
      let row = at.get(g);
      if (!row) { row = {group: g, members: []}; at.set(g, row); out.push(row); }
      row.members.push(k);
    });
    return out;
  }
  const groupsOf = objects => [...new Set((objects || []).map(o => (o && o.group ? clean(o.group, GROUP_MAX) : '')).filter(Boolean))];
  // a group's name as typed: the words after it (a name of several words, quotes optional)
  const nameOf = words => clean(words.join(' ').replace(/^(['"])(.*)\1$/, '$2'), GROUP_MAX);

  function register(C) {
    C.extend('rename', {
      usage: 'rename #N name',
      help: 'Give a model or map of the scene a new name (the model list, the log). Groups: group name rename new.',
      run(args, ctx, H) {
        const [spec, rest] = H.split(args);
        const k = spec && spec.objects && spec.objects.length === 1 && !spec.chains && !spec.residues && !spec.atoms ? spec.objects[0] : null;
        if (k == null) throw new Error('rename: one model or map (rename #2 Fab), then its new name');
        const all = ctx.objects();
        if (!all[k]) throw new Error(`rename: #${k + 1} is not in the scene (it has ${all.length})`);
        const nm = clean(rest.join(' ').replace(/^(['"])(.*)\1$/, '$2'), NAME_MAX);
        if (!nm) throw new Error(`rename #${k + 1}: the new name is missing`);
        return ctx.change(sp => { sp.objects[k].name = nm; return `#${k + 1} renamed ${nm}`; }, 'rename');
      }});
    C.extend('group', {
      usage: 'group #N[,M] name | group #N none | group name rename new | group name delete',
      help: 'Put models and maps together under a name in the model list: one row and one eye for all of them.',
      run(args, ctx, H) {
        // (the scene's objects as they are: ctx.spec - ctx.objects gives each one's name and type alone, no group)
        const all = ctx.spec ? (ctx.spec().objects || []) : ctx.objects();
        if (!args.length) {
          const g = groupsOf(all);
          return g.length ? `groups: ${g.map(n => `${n} (${all.map((o, k) => (o.group === n ? '#' + (k + 1) : '')).filter(Boolean).join(', ')})`).join('; ')}` : 'no groups';
        }
        if (/^#/.test(String(args[0]))) {
          const [spec, rest] = H.split(args);
          const ks = spec && !spec.chains && !spec.residues && !spec.atoms && !spec.keyword ? spec.objects : null;
          if (!ks || !ks.length) throw new Error('group: whole models or maps (group #1,2 name)');
          for (const k of ks) if (!all[k]) throw new Error(`group: #${k + 1} is not in the scene (it has ${all.length})`);
          for (const k of ks) if (all[k].type === 'placement') throw new Error(`group: #${k + 1} is placed molecules, which stay out of groups`);
          const nm = nameOf(rest), list = ks.map(k => '#' + (k + 1)).join(', ');
          if (!nm) throw new Error(`group ${list}: a group's name (or none)`);
          if (nm.toLowerCase() === 'none') return ctx.change(sp => { for (const k of ks) delete sp.objects[k].group; return `${list} out of their group`; }, 'group');
          return ctx.change(sp => { for (const k of ks) sp.objects[k].group = nm; return `${list} in group ${nm}`; }, 'group');
        }
        const words = args.map(String), at = words.findIndex(w => /^(rename|delete)$/i.test(w));
        if (at < 1) throw new Error("group: #N name, #N none, name rename new, or name delete");
        const nm = nameOf(words.slice(0, at)), op = words[at].toLowerCase(), have = groupsOf(all);
        const g = have.find(x => x.toLowerCase() === nm.toLowerCase());
        if (!g) throw new Error(`group: no group ${nm}${have.length ? ` (groups: ${have.join(', ')})` : ''}`);
        if (op === 'delete') {
          if (words.length > at + 1) throw new Error(`group ${g} delete: nothing after delete`);
          return ctx.change(sp => { for (const o of sp.objects) if (o.group === g) delete o.group; return `group ${g} taken apart`; }, 'group');
        }
        const to = nameOf(words.slice(at + 1));
        if (!to || to.toLowerCase() === 'none') throw new Error(`group ${g} rename: the new name`);
        return ctx.change(sp => { for (const o of sp.objects) if (o.group === g) o.group = to; return `group ${g} renamed ${to}`; }, 'group');
      }});
  }
  const api = {rows, groupsOf, register};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else { root.CelerisStudioTree = api; if (root.CelerisStudioCmd) register(root.CelerisStudioCmd); }
})(typeof window !== 'undefined' ? window : globalThis);
