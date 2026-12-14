// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// "Particle stacks on disk": a job form's particle_format and, for MRC, its dtype as one choice (uimeta.PARTICLE_FORMAT
// stack_options; dtype is the field whose part_of names particle_format). Both settings are sent and stored as before:
// the select keeps id f_particle_format and the stored format as its value (two options say "mrcs": 16- and 32-bit,
// data-dtype tells them apart), dtype is a hidden input in the same row that the choice writes. A preset or a section
// switch setting either one (an untrusted change event) shows the matching row; a stored dtype under a compact format
// is shown as the compact choice and left as it is (the job ignores it, as before).
(function (root) {
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  // the option shown for stored values: the format's row, for MRC the one of its dtype (16-bit when not float32)
  function pick(opts, fmt, dtype) {
    const rows = opts.map((o, i) => [o, i]).filter(([o]) => o.format === String(fmt));
    if (!rows.length) return -1;
    const hit = rows.find(([o]) => !o.dtype || o.dtype === String(dtype));
    return (hit || rows[0])[1];
  }
  const label = o => o.detail ? `${o.title} - ${o.detail}` : o.title;
  // the short name of the project's format for "As the project (now: ...)"; dtype: the job's MRC precision
  function projectTitle(opts, fmt, dtype) {
    const i = pick(opts.filter(o => o.format !== 'project'), fmt, dtype || 'float16');
    return i < 0 ? String(fmt || '') : opts.filter(o => o.format !== 'project')[i].title.replace(/ \(.*\)$/, '');
  }
  // a setting drawn inside another's control (dtype in Particle stacks on disk): not a row of its own
  const partOf = (t, f) => !!f.part_of && (t.settings || []).some(x => x.name === f.part_of && x.stack_options);
  const partner = (t, f) => (t.settings || []).find(x => x.part_of === f.name);
  // the select (+ the hidden dtype) for field f with value v; params: the form's values (the dtype's)
  function html(t, f, v, params) {
    const opts = f.stack_options || [], dt = partner(t, f);
    const dv = dt ? (params[dt.name] === undefined ? dt.default : params[dt.name]) : '';
    let list = opts, i = pick(opts, v, dv);
    if (i < 0) { list = opts.concat([{format: String(v ?? ''), dtype: '', title: String(v ?? ''), detail: '', note: ''}]); i = list.length - 1; }
    const sel = `<select id="f_${esc(f.name)}" data-stackfmt="${esc(dt ? dt.name : '')}">${list.map((o, k) =>
      `<option value="${esc(o.format)}" data-dtype="${esc(o.dtype || '')}"${k === i ? ' selected' : ''}>${esc(label(o))}</option>`).join('')}</select>`;
    const hid = dt ? `<input type="hidden" id="f_${esc(dt.name)}" value="${esc(dv ?? '')}" data-dflt="${esc(dt.default ?? '')}">` : '';
    return `${sel}${hid}<div class="help" data-stfnote="${esc(f.name)}">${esc(list[i].note || '')}</div>`;
  }
  // after the form is drawn: keep the hidden dtype and the shown row in step; name the project's format
  function wire(t, getFormat) {
    (t.settings || []).filter(f => f.stack_options).forEach(f => {
      const sel = document.getElementById('f_' + f.name);
      if (!sel || !sel.hasAttribute('data-stackfmt')) return;
      const dt = partner(t, f), hid = dt ? document.getElementById('f_' + dt.name) : null;
      const opts = f.stack_options, note = document.querySelector(`[data-stfnote="${CSS.escape(f.name)}"]`);
      let projFmt = null;
      const show = () => {
        const o = sel.selectedOptions[0], k = opts.findIndex(x => x.format === o.value && (x.dtype || '') === (o.dataset.dtype || ''));
        // As the project: what the project's format means too (once known)
        const pk = projFmt && o.value === 'project' ? pick(opts.filter(x => x.format !== 'project'), projFmt, hid ? hid.value : '') : -1;
        if (note) note.textContent = (k >= 0 ? opts[k].note : '') + (pk >= 0 ? ' ' + opts.filter(x => x.format !== 'project')[pk].note : '');
        const po = [...sel.options].find(x => x.value === 'project');
        if (po && projFmt) po.textContent = `As the project (now: ${projectTitle(opts, projFmt, hid ? hid.value : '')})`;
      };
      const follow = () => { if (hid && sel.value === 'mrcs') { const i = pick(opts, 'mrcs', hid.value); if (i >= 0) sel.selectedIndex = i; } };
      sel.addEventListener('change', e => {
        // a script's sel.value = 'mrcs' (a preset, a section switch) lands on the first MRC row: the dtype it set picks
        // the row; a choice of a row (the user's, or a test's of the 32-bit row) sets the dtype
        const o = sel.selectedOptions[0], first = [...sel.options].find(x => x.value === o.value) === o;
        if (!e.isTrusted && first) follow();
        else if (hid) hid.value = o.dataset.dtype || hid.dataset.dflt || hid.value;
        show();
      });
      if (hid) hid.addEventListener('change', () => { follow(); show(); });
      show();
      if (getFormat) Promise.resolve().then(getFormat).then(fmt => { projFmt = fmt; show(); }).catch(() => {});
    });
  }
  const api = {pick, label, projectTitle, partOf, html, wire};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.CelerisStackFmt = api;
})(typeof window !== 'undefined' ? window : globalThis);
