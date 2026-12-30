// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// What choosing a preset does to a job form (presets.js), with no DOM so node runs it too (tests/test_preset_merge.py).
// A preset is a layer over the user's form: it writes only the settings its values name, and remembers what each of
// them held before, so that another preset (or "No preset") puts back what the user had there.
//
//   layer = {base: {field: the value before the preset layer first wrote it}, set: {field: the value it wrote, as the
//            form reads it back}}  - {} before any preset
//   cur   = {field: the form's value now}  (booleans for switches, strings for the rest, "a,b" for check lists)
//   plan(layer, cur, values, defaults) -> {writes, base, mine, restored, kept}
//     values: the new preset's {field: value} (null = the field's default; {} = no preset)
//     writes: {field: value} to put into the form; mine: the fields the new preset sets; base: the new layer's base
//     restored: fields the last preset set and this one does not, back to what the user had (or their default, if the
//     user never touched them); kept: such fields the user changed after the last preset - left as the user made them
//   startOf(layer, cur, field): the value a field had before the preset layer, if the layer still holds it
//   withSpecial(list, add): a many input's values with a preset's special ones (decoys) after the chosen ones, as
//     jobpresets.apply adds them for the API and MCP
//   same(a, b): the form's notion of equal values ("10" and 10, "1.0" and "1")
//   status(presets, applied, scope, written, cur, defaults, pasted): the active preset card (below)
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.PresetMerge = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const has = (o, k) => Object.prototype.hasOwnProperty.call(o || {}, k);
  const norm = v => Array.isArray(v) ? v.map(String).join(',') : v;
  function same(a, b) {
    a = norm(a); b = norm(b);
    if (JSON.stringify(a ?? null) === JSON.stringify(b ?? null)) return true;
    if (typeof a === 'boolean' || typeof b === 'boolean') return String(a) === String(b);
    if (a === '' || b === '' || a == null || b == null) return false;
    if (!isNaN(+a) && !isNaN(+b)) return +a === +b;
    return String(a).replace(/\s+/g, '') === String(b).replace(/\s+/g, '');     // "a, b" == "a,b"
  }
  const untouched = (layer, cur, n) => has(layer.set, n) && same(cur[n], layer.set[n]);
  const startOf = (layer, cur, n) => untouched(layer || {}, cur, n) ? layer.base[n] : cur[n];

  function plan(layer, cur, values, defaults) {
    layer = layer || {}; values = values || {}; defaults = defaults || {};
    const base = {}, writes = {}, mine = [], restored = [], kept = [];
    Object.keys(layer.set || {}).forEach(n => {
      const mineStill = untouched(layer, cur, n);
      if (has(values, n)) { base[n] = mineStill ? layer.base[n] : cur[n]; return; }
      if (!mineStill) { kept.push(n); return; }                  // the user changed it after the preset: theirs
      if (!same(cur[n], layer.base[n])) writes[n] = layer.base[n];
      restored.push(n);
    });
    Object.keys(values).forEach(n => {
      const v = values[n] === null || values[n] === undefined ? defaults[n] : values[n];
      if (!has(base, n)) base[n] = cur[n];
      writes[n] = v; mine.push(n);
    });
    return {writes, base, mine, restored, kept};
  }

  function withSpecial(list, add) {
    const L = (Array.isArray(list) ? list : String(list ?? '').split(/[\s,;]+/)).map(String).filter(Boolean);
    const A = (add || []).map(String);
    return [...L.filter(x => !A.includes(x)), ...A];
  }

  // Paste settings (web/workflows.js copies a job's): the values a form of `type` takes from a copied job's settings,
  // applied by the caller as a layer through plan() (so Undo works and changed rows are marked as a preset's).
  //   clip = {type, job, settings: {name: value}}; fields = the form type's settings [{name, kind, default, choices,
  //   free, job_types}]; owned = names an input of the form stands for (never pasted)
  //   same type: every setting but those naming a job of the copied job's project, the input-owned ones and gpus
  //   another type: the settings with the same name whose value is valid here (kind, one of the choices unless free)
  //   -> {values, skipped: [{name, why}]} (settings the form does not have are left out without a word)
  // class numbers count in the copied job's inputs, not in this form's (jobinputs.CLASS_FIELDS)
  const CLASS_FIELDS = new Set(['classes', 'cls', 'reference_class', 'template_classes']);
  function pasteValues(clip, type, fields, owned) {
    const values = {}, skipped = [], own = new Set(owned || []);
    const sameType = clip && clip.type === type;
    const num = v => typeof v === 'number' ? v : typeof v === 'string' && v.trim() !== '' && !isNaN(+v) ? +v : NaN;
    (fields || []).forEach(f => {
      const n = f.name;
      if (!clip || !has(clip.settings, n)) return;
      let v = clip.settings[n];
      const skip = why => skipped.push({name: n, why});
      if (n === 'gpus') return skip('where a job runs is not copied');
      if (n === 'start_file') return skip('choose a start model file for this project');
      if (own.has(n)) return skip('an input of the form chooses it');
      if (CLASS_FIELDS.has(n) || /_class$/.test(n)) return skip("a class number of that job's input");
      const choices = (f.choices || []).map(c => String(Array.isArray(c) ? c[0] : c));
      const s = v === null || v === undefined ? '' : String(v);
      if ((f.job_types || []).length && !choices.includes(s) && (/^\d+(_\w*)?(:\d+)?$/.test(s) || /[\\/]/.test(s)))
        return skip('it names a job or file of its project');
      if (sameType) { values[n] = v; return; }
      if (f.kind === 'bool') {
        if (typeof v !== 'boolean' && !['true', 'false'].includes(s)) return skip(`${s} is not on / off`);
        v = v === true || s === 'true';
      } else if (f.kind === 'int' || f.kind === 'float') {
        const x = num(v);
        if (isNaN(x) || (f.kind === 'int' && !Number.isInteger(x))) return skip(`${s} is not ${f.kind === 'int' ? 'a whole number' : 'a number'}`);
        v = x;
      } else if (f.kind === 'list') {
        if (!Array.isArray(v) && typeof v !== 'string') return skip('not a list');
      } else if (typeof v === 'object' && v !== null) return skip('not a single value');
      if (choices.length && !f.free && !choices.includes(String(v))) return skip(`${s} is not one of its choices`);
      values[n] = v;
    });
    return {values, skipped};
  }

  // which preset card a form shows as active (presets.js):
  //   presets: [{name, scope, values}] (the job type's, as /api/project/presets lists them); applied / scope: the one
  //   chosen ('' = none); written: {field: value} it wrote, as the form read them back; cur: the form's settings;
  //   defaults: {field: default} of the settings that count (not the input-owned ones); pasted: settings pasted
  //   -> {on: name ('Default' for none), scope, how, changed}
  //   how 'applied' (chosen, untouched), 'changed' (chosen, then the user changed `changed` of its fields), 'pasted',
  //   'match' (none chosen; the preset with the most values whose every value the form holds - an edit form shows
  //   what its job was made with; `changed` = the other settings away from their defaults), 'default' (every setting
  //   at its default), 'custom' (none of these; `changed` = the settings away from their defaults)
  function status(presets, applied, scope, written, cur, defaults, pasted) {
    cur = cur || {}; defaults = defaults || {};
    if (pasted) return {on: '', scope: '', how: 'pasted', changed: []};
    if (applied) {
      const changed = Object.keys(written || {}).filter(n => has(cur, n) && !same(cur[n], written[n]));
      return {on: applied, scope: scope || '', how: changed.length ? 'changed' : 'applied', changed};
    }
    // an empty field is its default whatever that is, as jobspec.coerce reads it (the server drops a blank: Pixel
    // size 0, Class2D's classes 50)
    const atDefault = (v, d) => same(v, d) || v === '' || v == null;
    const diffs = Object.keys(defaults).filter(n => has(cur, n) && !atDefault(cur[n], defaults[n]));
    if (!diffs.length) return {on: 'Default', scope: 'default', how: 'default', changed: []};
    let best = null, nb = 0;
    (presets || []).forEach(p => {
      const ks = Object.keys(p.values || {}).filter(n => has(cur, n) && has(defaults, n));
      if (!ks.length || ks.length <= nb) return;
      const ok = ks.every(n => same(cur[n], p.values[n] === null || p.values[n] === undefined ? defaults[n] : p.values[n]));
      if (ok && ks.some(n => diffs.includes(n))) { best = p; nb = ks.length; }
    });
    if (best) return {on: best.name, scope: best.scope || '', how: 'match', changed: diffs.filter(n => !has(best.values, n))};
    return {on: '', scope: '', how: 'custom', changed: diffs};
  }

  // the symmetry field's mark (inputs.js dataset.given: '1' yours - typed, chosen, copied -, 'preset' the preset's,
  // '' following the inputs) after a preset layer: a preset that writes it marks it 'preset' and keeps the mark it had
  // (before); one that leaves it - Undo, another preset, its write skipped because the value was the same - gives the
  // mark back, as does a value put back by plan (restored). untouched: the field still holds the last preset's value,
  // even typed again - plan counts it as the preset's (its base kept), and so does its mark. -> {given, before}
  function symGiven(given, before, mine, restored, untouched) {
    given = untouched ? 'preset' : given || ''; before = before || '';
    if ((mine || []).includes('sym')) return {given: 'preset', before: given === 'preset' ? before : given};
    if (given === 'preset' || (restored || []).includes('sym')) return {given: before, before: ''};
    return {given, before: ''};
  }

  return {same, plan, startOf, withSpecial, pasteValues, status, symGiven};
});
