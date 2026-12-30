// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// Studio page, part 3 of studio.js: the models (pageObjects(page), run by studio.js) - the object list, a model's
// cartoon / nucleotide / style rows, the settings panel and a placement's panel.
window.CelerisStudioParts = window.CelerisStudioParts || {};      // the page's parts while they load (studio.js: the list)
window.CelerisStudioParts.pageObjects = function (page) {
  'use strict';
  const {$, esc, hex6, clone, SC, AT, SY, STS, S, resolved, nameOf, fixSel, change, qw, loadAttr,
    alignmentDialog} = page;
  // ---------------------------------------------------------------- models and maps
  function swatch(o, i) {
    if (o.type === 'map') return o.color || '#3CCFE0';
    if (o.type === 'placement') { const f = placeFrame(i); const t = f && f.types[0]; return t ? placeColours(o, f)[t.key] : '#8E6BBF'; }
    const CH = SC.scheme(SC.effective(page.spec).chain_colors);
    if (o.color_by === 'single') return o.color || CH[i % CH.length];
    return o.color_by === 'element' ? '#9AA3AF' : CH[0];
  }
  // the model panel's Cartoon section: the shape of the selected model's cartoon (spec objects[i].cartoon) and its
  // secondary structure set by hand (objects[i].ss); sliders preview while dragged and are one undo step when let go
  // (the defaults of a model's look: modelgeom CARTOON_MODERN, or CARTOON for flat_band - its own style, else the scene's
  // cartoon_style, else modern)
  const MG = window.CelerisModelGeom;
  const cartLook = o => (l => MG.CARTOON_ALIASES[l] || l)((o && o.cartoon && o.cartoon.style) || page.spec.cartoon_style || 'modern');
  const cartDef = o => MG.cartoonOf({style: cartLook(o)});
  // [id, key, min, max, step, label, tip, unit, modern only]
  const CART_SLIDERS = [['cw', 'width', 0.4, 6, 0.1, 'Width', 'helices and strands, across'], ['ct', 'thickness', 0.1, 2, 0.02, 'Thickness', 'helices and strands'],
    ['cbv', 'bevel', 0, 1, 0.02, 'Bevel', "a rounded rectangle's corners: their radius", 'Å', true],
    ['cbs', 'bar_scale', 0.1, 1, 0.05, 'Bar', "a barbell's bar: its thickness, x the band's", '×', true],
    ['cc', 'coil', 0.2, 2.5, 0.02, 'Coil', "the loops' diameter"], ['cn', 'nucleic', 0.4, 4, 0.1, 'Nucleic acid', 'the tube through the phosphates: its diameter'],
    ['ctu', 'tube', 1, 8, 0.1, 'Tube', 'tube helices: their diameter'], ['caw', 'arrow_width', 0.5, 8, 0.1, 'Arrow', "a strand's arrow: its width"],
    ['csm', 'smooth', 0, 1, 0.05, 'Strands', 'strands straightened through their pleat: 0 on the C-alphas, 1 smooth', '', true]];
  const CART_XS = {modern: [['rect', 'rounded rectangle'], ['stadium', 'flat, round edges'], ['oval', 'oval'], ['barbell', 'barbell']],
    flat_band: [['stadium', 'flat, round edges'], ['oval', 'oval'], ['rect', 'rounded rectangle']]};
  // the tube look's radius (the model panel under Style, and the Cartoon section): a slider whose drag previews, its
  // end runs cartoon style #N radius r (cartoonWire: data-ck)
  function tubeRow(o, id = 'crad') {
    const r = Object.assign(cartDef(o), o.cartoon || {}).radius;
    return `<div class="row"><label for="${id}" title="the tube's radius (Å): a thin trace 0.3, the default 0.8">Radius</label><input type="range" id="${id}" data-ck="radius" data-unit="Å" min="0.1" max="3" step="0.05" value="${r}" style="flex:1"><output id="${id}v" style="min-width:44px">${(+r).toFixed(2)} Å</output></div>`;
  }
  function cartoonRows(o) {
    const look = cartLook(o), modern = look !== 'flat_band', c = Object.assign(cartDef(o), o.cartoon || {}), nss = (o.ss || []).length;
    const opt0 = (v, t, cur) => `<option value="${v}" ${cur === v ? 'selected' : ''}>${t}</option>`;
    if (look === 'tube') return `<details class="cartoon" ${o.cartoon || o.nucleotides || nss ? 'open' : ''}><summary>Cartoon shape${o.cartoon || o.nucleotides ? ' ●' : ''}</summary>
      <div class="row"><label for="clook" title="tube: one uniform tube through the C-alphas and phosphates, no helices, strands or arrows">Look</label><select id="clook">${opt0('modern', 'Bevelled (default)', look)}${opt0('flat_band', 'Flat bands', look)}${opt0('tube', 'Tube (trace)', look)}</select></div>
      <div class="note">The radius is set under Style; a worm (size #N byattribute bfactor target cartoon) follows this radius.</div>
      ${nucRows(o)}
      <div class="row"><button id="creset" ${o.cartoon ? '' : 'disabled'} title="the default shape">Default shape</button>
        <button id="cssreset" ${nss ? '' : 'disabled'} title="secondary structure as computed from the C-alpha geometry">Computed secondary structure</button></div>
    </details>`;
    const hide = k => (k === 'tube' && c.helix !== 'tube') || (k === 'arrow_width' && !c.arrows) || (k === 'bevel' && c.xsection !== 'rect')
      || (k === 'bar_scale' && c.xsection !== 'barbell');
    const rng = ([id, k, lo, hi, st, lab, tip, unit = 'Å', mod = false]) => (mod && !modern ? '' : `<div class="row" ${hide(k) ? 'hidden' : ''}><label for="${id}" title="${esc(tip)}">${lab}</label><input type="range" id="${id}" data-ck="${k}" data-unit="${unit}" min="${lo}" max="${hi}" step="${st}" value="${c[k]}" style="flex:1"><output id="${id}v" style="min-width:44px">${(+c[k]).toFixed(2)}${unit ? ' ' + unit : ''}</output></div>`);
    const opt = (v, t, cur) => `<option value="${v}" ${cur === v ? 'selected' : ''}>${t}</option>`;
    return `<details class="cartoon" ${o.cartoon || o.nucleotides || nss ? 'open' : ''}><summary>Cartoon shape${o.cartoon || o.nucleotides ? ' ●' : ''}</summary>
      <div class="row"><label for="clook" title="Bevelled: smooth frames, bevelled bands, strands straightened (the default); Flat bands: thin flat bands with linearly interpolated sides; Tube: a uniform tube through the C-alphas">Look</label><select id="clook">${opt('modern', 'Bevelled (default)', look)}${opt('flat_band', 'Flat bands', look)}${opt('tube', 'Tube (trace)', look)}</select>
        ${modern ? `<select id="cqual" aria-label="cartoon quality" title="rings per residue and points around them: auto by the model's size">${[['auto', 'auto quality'], ['low', 'low'], ['medium', 'medium'], ['high', 'high'], ['max', 'max']].map(([v, t]) => opt(v, t, c.quality)).join('')}</select>` : ''}</div>
      ${CART_SLIDERS.map(rng).join('')}
      <div class="row"><label for="cxs">Cross-section</label><select id="cxs">${CART_XS[modern ? 'modern' : 'flat_band'].map(([v, t]) => opt(v, t, c.xsection)).join('')}</select></div>
      <div class="row"><label for="chx">Helices</label><select id="chx"><option value="ribbon" ${c.helix === 'ribbon' ? 'selected' : ''}>ribbons</option><option value="tube" ${c.helix === 'tube' ? 'selected' : ''}>tubes</option></select>
        <label class="muted" style="min-width:0"><input type="checkbox" id="carr" ${c.arrows ? 'checked' : ''}> arrows</label></div>
      ${modern ? `<div class="row"><label for="ccol" title="sharp: each residue its own colour; blend: from one C-alpha to the next">Colours</label><select id="ccol">${opt('sharp', 'sharp per residue', c.colors)}${opt('blend', 'blended', c.colors)}</select></div>` : ''}
      ${nucRows(o)}
      <div class="row"><button id="creset" ${o.cartoon ? '' : 'disabled'} title="the default shape">Default shape</button>
        <button id="cssreset" ${nss ? '' : 'disabled'} title="secondary structure as computed from the C-alpha geometry">Computed secondary structure</button></div>
      ${nss ? `<div class="note">${nss} secondary-structure setting${nss === 1 ? '' : 's'} by hand: ${esc(o.ss.slice(-3).map(e => e.select + ' ' + e.type).join('; '))}${nss > 3 ? ' …' : ''}</div>` : ''}
    </details>`;
  }
  // the model's nucleotides (objects[i].nucleotides; the nucleotides command): style and colour, '' the scene's default
  const NUC_OPTS = [['', 'default'], ['slab', 'slabs'], ['slab:ring', 'rings'], ['fill', 'filled'], ['ladder', 'ladder'], ['stubs', 'stubs'],
    ['sticks', 'sticks'], ['off', 'tube only']];
  function nucRows(o) {
    const d = o.nucleotides || {}, cur = d.style ? d.style + (d.style === 'slab' && d.shape === 'ring' ? ':ring' : '') : '';
    return `<div class="row"><label for="cnuc" title="nucleic-acid bases: slabs over the backbone tube, filled rings, a ladder of base pairs (Watson-Crick and wobble, found by H-bond geometry), stubs or sticks">Nucleotides</label><select id="cnuc">${NUC_OPTS.map(([v, t]) => `<option value="${v}" ${v === cur ? 'selected' : ''}>${t}</option>`).join('')}</select>
      <select id="cnucc" aria-label="nucleotide colour" title="the bases' colour: the model's (its colour scheme) or each base its own (A, C, G, U, T)"><option value="model" ${d.color !== 'base' ? 'selected' : ''}>model</option><option value="base" ${d.color === 'base' ? 'selected' : ''}>by base</option></select></div>`;
  }
  const nucSet = (o, patch) => {
    const d = Object.assign({}, o.nucleotides, patch);
    for (const k of Object.keys(d)) if (d[k] == null || d[k] === '' || (k === 'color' && d[k] === 'model')) delete d[k];
    if (Object.keys(d).length) o.nucleotides = d; else delete o.nucleotides;
  };
  const cartSet = (o, k, v) => {
    const c = Object.assign({}, o.cartoon, {[k]: v});
    if (k === 'style') { if (v === (page.spec.cartoon_style || 'modern')) delete c.style; }
    else if (c[k] === cartDef(o)[k]) delete c[k];
    if (Object.keys(c).length) o.cartoon = c; else delete o.cartoon;
  };
  // a cartoon slider's drag: one preview per frame (the latest value; coarser for large models), the full ribbon at
  // rest - 250 ms after the last input, still dragging - and the end of the drag at whichever comes first of change,
  // pointerup / pointercancel / lostpointercapture, keyup, the window's blur (a change event does not come when the
  // slider ends where it began, or the pointer is let go outside the window): one undo step if the value changed, else the
  // scene's own cartoon again at full detail. Each step is idempotent.
  let cartRaf = 0, cartIdle = 0, cartDrag = null;
  const CART_OPT = {bar_scale: 'barScale', arrow_width: 'arrowWidth'};      // (the cartoon command's names of the spec's keys)
  const cartCmd = (k, v) => page.command(`cartoon style #${page.selObj + 1} ${k === 'style' ? v : (CART_OPT[k] || k) + ' ' + v}`).catch(() => {});
  const cartSpec = () => { const sp2 = clone(page.spec); cartSet(sp2.objects[page.selObj], cartDrag.k, cartDrag.v); return sp2; };
  function cartFinish() {
    if (!cartDrag) return;
    const d = cartDrag; cartDrag = null;
    if (cartRaf) { cancelAnimationFrame(cartRaf); cartRaf = 0; }
    clearTimeout(cartIdle);
    if (d.v !== d.v0) page.command(`cartoon style #${page.selObj + 1} ${CART_OPT[d.k] || d.k} ${d.v}`).catch(() => {});
    else S.cartoonPreview(clone(page.spec), false);
  }
  window.addEventListener('blur', cartFinish);
  function cartoonWire() {
    document.querySelectorAll('#objset input[data-ck]').forEach(el => {
      const k = el.dataset.ck, out = $('#' + el.id + 'v');
      el.oninput = () => {
        out.textContent = (+el.value).toFixed(2) + (el.dataset.unit ? ' ' + el.dataset.unit : '');
        if (!cartDrag || cartDrag.k !== k) { cartFinish(); const o = page.spec.objects[page.selObj] || {}; cartDrag = {k, v0: Object.assign(cartDef(o), o.cartoon)[k], v: +el.value}; }
        cartDrag.v = +el.value;
        if (!cartRaf) cartRaf = requestAnimationFrame(() => { cartRaf = 0; if (cartDrag) S.cartoonPreview(cartSpec(), true); });
        clearTimeout(cartIdle);
        // (the rest's full draw never before the frame's preview: a frame slower than the rest - SwiftShader on a
        // loaded machine - drew full detail, then the late preview over it; the rest waits for that frame)
        cartIdle = setTimeout(function rest() { if (!cartDrag) return; if (cartRaf) { cartIdle = setTimeout(rest, 50); return; } S.cartoonPreview(cartSpec(), false); }, 250);
      };
      for (const ev of ['change', 'pointerup', 'pointercancel', 'lostpointercapture', 'keyup']) el.addEventListener(ev, cartFinish);
    });
    if (!$('#clook')) return;
    // (each runs its command: cartoon style #N ..., set #N nucleotides ..., ss #N reset - the log shows it)
    $('#clook').onchange = e => cartCmd('style', e.target.value);
    if ($('#cxs')) $('#cxs').onchange = e => cartCmd('xsection', e.target.value);
    if ($('#chx')) $('#chx').onchange = e => cartCmd('helix', e.target.value);
    if ($('#carr')) $('#carr').onchange = e => cartCmd('arrows', e.target.checked);
    if ($('#cqual')) $('#cqual').onchange = e => cartCmd('quality', e.target.value);
    if ($('#ccol')) $('#ccol').onchange = e => cartCmd('colors', e.target.value);
    $('#creset').onclick = () => page.command(`cartoon style #${page.selObj + 1} reset`).catch(() => {});
    if ($('#cnuc')) {
      const NUC_WORD = {'': 'default', 'slab:ring': 'rings'};
      $('#cnuc').onchange = e => page.command(`set #${page.selObj + 1} nucleotides ${NUC_WORD[e.target.value] || e.target.value}`).catch(() => {});
      $('#cnucc').onchange = e => page.command(`set #${page.selObj + 1} nucleotideColor ${e.target.value}`).catch(() => {});
    }
    $('#cssreset').onclick = () => page.command(`ss #${page.selObj + 1} reset`).catch(() => {});
  }
  // the selection's secondary structure set by hand (the Selection tab, ss sel helix): one entry per model it is in
  function ssSelection(type) {
    const T = S.trace; if (!T || !page.selRes.size) throw new Error('nothing is selected');
    const R = T.residues, per = new Map();
    for (const r of page.selRes) { const o = R.obj[r]; if (!per.has(o)) per.set(o, new Set()); per.get(o).add(r); }
    return change(sp => {
      for (const [o, set] of per) {
        const x = sp.objects[o]; if (!x || x.type !== 'model') continue;
        const t = page.selText(set).replace(/#\d+\//g, '');
        x.ss = (x.ss || []).concat([{select: t, type}]).slice(-200);
      }
      return `${page.selRes.size} residue${page.selRes.size === 1 ? '' : 's'}: ${type}`;
    }, 'secondary structure');
  }
  // the molecular surface's detail (molecular_surface.spacing, A; '' the size-chosen grid, about 1 A)
  const SURF_DETAIL = [['', 'standard (about 1 Å)'], ['0.7', 'fine (0.7 Å)'], ['0.5', 'finer (0.5 Å)'], ['0.35', 'finest (0.35 Å)']];
  const STYLE_NAMES = {cartoon: 'cartoon', sticks: 'sticks', ball: 'ball and stick', spheres: 'spheres', surface: 'surface'};
  // the model list as a shallow tree (studiotree.js): an object alone, or a group's row at its first member's place
  // with its members under it (folded: the row alone); a name's double-click renames it in place (rename #N / group
  // ... rename); Ctrl- or Shift-click picks several objects for the Group row under the list (group #a,b name)
  const TR = window.CelerisStudioTree || null;
  const folded = new Set(), picked = new Set();
  let pickedFor = null;                           // (the scene the picks were made in: any change of it clears them)
  const kindOf = o => o.type === 'map' ? 'map' : o.type === 'placement' ? 'molecules' : (STYLE_NAMES[o.style] || 'cartoon');
  function objectRow(o, i, inGroup) {
    return `<li data-i="${i}" class="${i === page.selObj ? 'sel' : ''}${inGroup ? ' ingrp' : ''}${picked.has(i) ? ' picked' : ''}" tabindex="0" role="option" aria-selected="${i === page.selObj}" aria-label="${esc(nameOf(i))}, ${esc(kindOf(o))}${o.visible === false ? ', hidden' : ''}">
      <button class="eye ${o.visible === false ? 'off' : ''}" data-eye="${i}" aria-pressed="${o.visible !== false}" title="${o.visible === false ? 'Show' : 'Hide'} it">${o.visible === false ? '◌' : '●'}</button>
      <span class="sw" style="background:${esc(swatch(o, i))}"></span><span class="nm" data-ren="${i}" title="${esc(nameOf(i))} (double-click: rename)">#${i + 1} ${esc(nameOf(i))}</span>
      <span class="kd">${esc(kindOf(o))}</span><button class="x quiet" data-x="${i}" title="Remove it from the scene" aria-label="remove">×</button>${STS ? STS.rows(o, i, resolved() && resolved().objects && resolved().objects[i], esc) : ''}</li>`;
  }
  function groupRow(g) {
    const objs = page.spec.objects, on = g.members.some(k => objs[k].visible !== false), open = !folded.has(g.group);
    return `<li class="grp" data-g="${esc(g.group)}" tabindex="0" role="option" aria-expanded="${open}" aria-label="group ${esc(g.group)}, ${g.members.length} objects${on ? '' : ', hidden'}">
      <button class="eye ${on ? '' : 'off'}" data-geye="${esc(g.group)}" aria-pressed="${on}" title="${on ? 'Hide' : 'Show'} the group's objects">${on ? '●' : '◌'}</button>
      <button class="fold quiet" data-gfold="${esc(g.group)}" title="${open ? 'Fold' : 'Unfold'} the group" aria-label="${open ? 'fold' : 'unfold'}">${open ? '▾' : '▸'}</button>
      <span class="nm" data-gren="${esc(g.group)}" title="${esc(g.group)} (double-click: rename)">${esc(g.group)}</span>
      <span class="kd">group · ${g.members.length}</span><button class="x quiet" data-gx="${esc(g.group)}" title="Remove the group's objects from the scene" aria-label="remove the group">×</button></li>`;
  }
  const membersOf = name => page.spec.objects.map((o, k) => (o.group === name ? k : -1)).filter(k => k >= 0);
  const objList = ks => '#' + ks.map(k => k + 1).join(',');
  // a name edited in place: Enter or leaving the field runs the command, Esc puts it back
  function renameIn(span, value, line) {
    const inp = document.createElement('input');
    inp.type = 'text'; inp.value = value; inp.className = 'ren'; inp.setAttribute('aria-label', 'new name');
    span.replaceWith(inp); inp.focus(); inp.select();
    let done = false;
    const end = ok => {
      if (done) return; done = true;
      const v = inp.value.trim();
      if (ok && v && v !== value) page.command(line(v)).catch(() => renderObjects()); else renderObjects();
    };
    inp.onkeydown = e => { e.stopPropagation(); if (e.key === 'Enter') { e.preventDefault(); end(true); } else if (e.key === 'Escape') { e.preventDefault(); end(false); } };
    inp.onblur = () => end(true);
    inp.onclick = e => e.stopPropagation();
  }
  function renderObjects() {
    const had = document.activeElement && document.activeElement.closest && document.activeElement.closest('#objs li[data-i]');
    const hadI = had ? had.dataset.i : null;
    const objs = page.spec.objects;
    if (objs !== pickedFor) { picked.clear(); pickedFor = objs; }
    const tree = TR ? TR.rows(objs) : objs.map((o, k) => ({object: k}));
    $('#objs').innerHTML = tree.map(row => (row.group == null ? objectRow(objs[row.object], row.object, false)
      : groupRow(row) + (folded.has(row.group) ? '' : row.members.map(k => objectRow(objs[k], k, true)).join('')))).join('')
      || '<li class="muted" style="cursor:default;display:block">Nothing open yet.</li>';
    if (TR && picked.size >= 2) {
      $('#objs').insertAdjacentHTML('beforeend', `<li class="grpnew" style="cursor:default"><span class="muted">${picked.size} picked</span>
        <input type="text" id="grpname" placeholder="group name" aria-label="group name"><button id="grpmake" title="Put the picked objects into one group">Group</button><button class="quiet" id="grpclear" title="Pick none">×</button></li>`);
      const make = () => { const v = $('#grpname').value.trim(); if (!v) { $('#grpname').focus(); return; } const ks = [...picked].sort((a, b) => a - b); picked.clear(); page.command(`group ${objList(ks)} ${v}`).catch(() => {}).finally(renderObjects); };
      $('#grpmake').onclick = make;
      $('#grpname').onkeydown = e => { e.stopPropagation(); if (e.key === 'Enter') { e.preventDefault(); make(); } };
      $('#grpclear').onclick = () => { picked.clear(); renderObjects(); };
    }
    $('#objs').querySelectorAll('li[data-i]').forEach(li => {
      li.onclick = e => {
        if (e.target.closest('button') || e.target.closest('input')) return;
        const i = +li.dataset.i;
        if (TR && (e.ctrlKey || e.metaKey || e.shiftKey)) { if (picked.has(i)) picked.delete(i); else picked.add(i); if (picked.size === 1 && page.selObj !== i && !picked.has(page.selObj)) picked.add(page.selObj); renderObjects(); return; }
        page.selObj = i; renderObjects(); const x = $(`#objs li[data-i="${page.selObj}"]`); if (x) x.focus();
      };
      li.onkeydown = e => {
        if (e.target !== li) return;
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); li.click(); }
        else if (e.key === 'F2') { e.preventDefault(); const sp = li.querySelector('[data-ren]'); if (sp) sp.dispatchEvent(new MouseEvent('dblclick', {bubbles: true})); }
        else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); const n = li[e.key === 'ArrowDown' ? 'nextElementSibling' : 'previousElementSibling']; if (n) n.focus(); }
      };
    });
    $('#objs').querySelectorAll('li.grp').forEach(li => {
      li.onkeydown = e => {
        if (e.target !== li) return;
        const g = li.dataset.g;
        if (e.key === 'Enter' || e.key === ' ' || e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
          e.preventDefault(); if (e.key === 'ArrowLeft') folded.add(g); else if (e.key === 'ArrowRight') folded.delete(g); else if (folded.has(g)) folded.delete(g); else folded.add(g);
          renderObjects(); const x = [...$('#objs').querySelectorAll('li.grp')].find(y => y.dataset.g === g); if (x) x.focus();
        } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); const n = li[e.key === 'ArrowDown' ? 'nextElementSibling' : 'previousElementSibling']; if (n) n.focus(); }
      };
    });
    if (hadI != null) { const x = $(`#objs li[data-i="${hadI}"]`); if (x) x.focus(); }
    $('#objs').querySelectorAll('[data-eye]').forEach(b => b.onclick = () => {
      const i = +b.dataset.eye;
      page.command(`${page.spec.objects[i].visible === false ? 'show' : 'hide'} #${i + 1} models`).catch(() => {});
    });
    $('#objs').querySelectorAll('[data-x]').forEach(b => b.onclick = () => removeObject(+b.dataset.x));
    $('#objs').querySelectorAll('[data-geye]').forEach(b => b.onclick = () => {
      const ks = membersOf(b.dataset.geye); if (!ks.length) return;
      const on = ks.some(k => page.spec.objects[k].visible !== false);
      page.command(`${on ? 'hide' : 'show'} ${objList(ks)} models`).catch(() => {});
    });
    $('#objs').querySelectorAll('[data-gfold]').forEach(b => b.onclick = () => { const g = b.dataset.gfold; if (folded.has(g)) folded.delete(g); else folded.add(g); renderObjects(); });
    $('#objs').querySelectorAll('[data-gx]').forEach(b => b.onclick = () => {
      const ks = membersOf(b.dataset.gx); if (!ks.length) return;
      page.ifList = null;
      page.command(`close ${objList(ks)}`).then(() => { fixSel(); renderObjects(); }, () => { fixSel(); renderObjects(); });
    });
    $('#objs').querySelectorAll('[data-ren]').forEach(sp => sp.ondblclick = e => {
      e.stopPropagation(); const i = +sp.dataset.ren;
      renameIn(sp, nameOf(i), v => `rename #${i + 1} ${v}`);
    });
    $('#objs').querySelectorAll('[data-gren]').forEach(sp => sp.ondblclick = e => {
      e.stopPropagation(); const g = sp.dataset.gren;
      renameIn(sp, g, v => { if (folded.has(g)) { folded.delete(g); folded.add(v); } return `group ${g} rename ${v}`; });
    });
    // (a multi-model object's states: each control its state command; the slider shows a state while it is dragged)
    if (STS) STS.wire($('#objs'), line => page.command(line).catch(() => {}), (k, st) => { if (page.applied && S.stateShow) S.stateShow(k, st); });
    renderSettings();
  }
  // (close #N: the others' layers, labels, alignments and attribute files kept, renumbered - studiocmd removeObjects)
  function removeObject(i) {
    page.ifList = null;
    if (page.selObj >= page.spec.objects.length - 1) page.selObj = page.spec.objects.length - 2;     // (the panel drawn during the change: the one left)
    return page.command(`close #${i + 1}`).then(m => { fixSel(); renderObjects(); return m; }).catch(() => { fixSel(); renderObjects(); return ''; });
  }
  const RAMP_KEYS = ['b', 'q', 'cc', 'hydrophobicity', 'coulombic', 'conservation'];
  const COLOR_BY = [['chain', 'Chain'], ['entity', 'Entity (same sequence, same colour)'], ['ss', 'Secondary structure'], ['element', 'Element'],
    ['rainbow', 'Rainbow, N to C in each chain'], ['rainbow_model', 'Rainbow, N to C over the model'],
    ['hydrophobicity', 'Hydrophobicity (Kyte-Doolittle)'], ['coulombic', 'Charge (Coulombic potential)'], ['conservation', 'Conservation (from an alignment)'],
    ['restype', 'Residue type (charge, polarity)'], ['clustal', 'Clustal X colours'], ['resname', 'Residue name'], ['contact', 'Contacts (the partner chain)'],
    ['burial', 'Burial (relative SASA)'], ['distance', 'Distance from a part …'], ['depth', 'Distance from the centre'], ['alternate', 'Alternating residues'],
    ['b', 'B-factor'], ['q', 'Q-score'], ['cc', 'CC'], ['attribute', 'Attribute (pLDDT, deviation, a file …)'], ['copy', 'Copy (assembly, symmetry)'], ['single', 'One colour']];
  // the Colour by menu's schemes that run as commands (the log shows them)
  const COLOR_CMD = {chain: 'bychain', entity: 'bypolymer', ss: 'bysecondary', rainbow: 'rainbow', rainbow_model: 'rainbow model', hydrophobicity: 'byhydrophobicity',
    b: 'bfactor', restype: 'byrestype', clustal: 'clustal', resname: 'byresname', contact: 'bycontact', burial: 'byburial', depth: 'bydepth', alternate: 'alternate',
    copy: 'bycopy'};
  function renderSettings() {
    const box = $('#objset'), o = page.spec.objects[page.selObj];
    if (!o) { box.innerHTML = ''; return; }
    const sel = (id, opts, v) => `<select id="${id}">${opts.map(([a, b]) => `<option value="${esc(a)}" ${a === v ? 'selected' : ''}>${esc(b)}</option>`).join('')}</select>`;
    if (o.type === 'model') {
      const ramp = RAMP_KEYS.includes(o.color_by), sch = SC.RAMPS[o.color_by], rng = o.color_range || (sch && sch.range) || null;
      const ms = Object.assign({kind: 'gaussian', probe: 1.4, per_chain: false}, page.spec.molecular_surface || {});
      const alns = (page.sources && page.sources.alignments) || [];
      const fld = S.field;
      box.innerHTML = `<div class="card"><h2>#${page.selObj + 1} ${esc(nameOf(page.selObj))}</h2>
        <div class="row"><label for="ostyle">Style</label>${sel('ostyle', Object.entries(STYLE_NAMES).map(([k, v]) => [k, k === 'surface' ? 'molecular surface' : v]).concat([['tube', 'tube (trace)']]), o.style === 'cartoon' && cartLook(o) === 'tube' ? 'tube' : o.style)}</div>
        ${o.style === 'cartoon' && cartLook(o) === 'tube' ? tubeRow(o) : ''}
        <div class="row stack"><label for="ocby">Colour by</label>${sel('ocby', COLOR_BY, o.color_by)}</div>
        <div class="row" ${o.color_by === 'single' ? '' : 'hidden'}><label for="ocol">Colour</label><input type="color" id="ocol" value="${esc(hex6(o.color || swatch(o, page.selObj), '#888888'))}"></div>${AT ? AT.rows(o, page.selObj, resolved(), esc) : ''}
        <div class="row stack" ${ramp && o.color_by !== 'coulombic' || (o.color_by === 'coulombic' && o.style === 'surface') ? '' : 'hidden'}><label title="the colour ramp's ends">Range${sch && sch.unit ? ` (${esc(sch.unit)})` : ''}</label>
          <input id="olo" type="number" step="any" value="${rng ? rng[0] : ''}" placeholder="auto" style="width:66px;flex:none" aria-label="low end"><span class="muted">to</span>
          <input id="ohi" type="number" step="any" value="${rng ? rng[1] : ''}" placeholder="auto" style="width:66px;flex:none" aria-label="high end">
          <button class="quiet" id="orng" title="the scheme's own range" ${o.color_range ? '' : 'disabled'}>auto</button></div>
        <div class="note" ${o.color_by === 'coulombic' ? '' : 'hidden'}>${o.style === 'surface'
          ? `Potential 1.4 Å outside the surface from formal charges (Asp, Glu −1; Lys, Arg +1; free termini; metal and halide ions), dielectric 4r, in kT/e. Other ligands (ATP, heme, ...) carry no charge here.${fld ? ` ${fld.charges} charged atoms, net ${fld.net > 0 ? '+' : ''}${fld.net} e.` : ''}`
          : 'Cartoon and atoms show each residue\'s formal charge; the potential is drawn on the molecular surface (Style: molecular surface).'}</div>
        <div ${o.color_by === 'conservation' || o.alignment ? '' : 'hidden'}>
          <div class="row"><label for="oaln">Alignment</label>${sel('oaln', [['', alns.length ? 'choose…' : 'none yet'], ...alns.map(a => [a.name, a.name])], o.alignment || '')}<button id="oalnadd" title="Paste or upload a FASTA, A3M or Stockholm alignment">Add…</button></div>
          <div class="note">Entropy of each alignment column, with sequence weights; white: variable, purple: conserved; grey: no matching column.</div>
        </div>
        <div class="row" ${o.style === 'surface' ? '' : 'hidden'}><label for="otr">Transparency</label><input type="range" id="otr" min="0" max="0.9" step="0.05" value="${o.transparency ?? 0}" style="flex:1"></div>
        <div ${o.style === 'surface' ? '' : 'hidden'}>
          <div class="row"><label for="mskind">Surface</label>${sel('mskind', [['gaussian', 'Smooth (Gaussian)'], ['ses', 'Solvent excluded']], ms.kind)}</div>
          <div class="row" ${ms.kind === 'ses' ? '' : 'hidden'}><label for="msprobe">Probe radius</label><input id="msprobe" type="number" min="0.5" max="3" step="0.1" value="${ms.probe}" style="max-width:70px"><span class="muted">Å</span></div>
          <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="mschain" ${ms.per_chain ? 'checked' : ''}> One surface per chain</label></div>
          <div class="row"><label for="msgrid" title="the surface's grid: finer shows smaller grooves and bumps (and takes longer to make)">Detail</label>${sel('msgrid', SURF_DETAIL.concat(ms.spacing && !SURF_DETAIL.some(x => +x[0] === ms.spacing) ? [[String(ms.spacing), ms.spacing + ' Å']] : []), ms.spacing ? String(ms.spacing) : '')}</div>
        </div>${cartoonRows(o)}${SY ? SY.rows(o, page.selObj, resolved() && resolved().objects[page.selObj], esc) : ''}${page.chainRows(page.selObj)}${page.FT ? page.FT.rows(o, page.selObj) : ''}${page.finishRows(o)}</div>`;
      page.chainWire(page.selObj); cartoonWire(); if (page.FT) page.FT.wire(page.selObj);
      if (SY) SY.wire(page.selObj, $, line => page.command(line).catch(() => {}));
      if (AT) AT.wire(page.selObj, change, $, loadAttr, line => page.command(line));
      // (each runs its command: style #N stick, surface #N, color #N ..., set #N colorBy ..., set #N range ... - the log shows it)
      const N = `#${page.selObj + 1}`, run = line => page.command(line).catch(() => {});
      $('#ostyle').onchange = e => {
        const v = e.target.value;
        // (tube: the cartoon's tube look; cartoon from the tube look: the scene's look again)
        if (v === 'cartoon' && cartLook(o) === 'tube' && o.style === 'cartoon') { run(`cartoon style ${N} ${page.spec.cartoon_style && page.spec.cartoon_style !== 'tube' ? page.spec.cartoon_style : 'modern'}`); return; }
        run(v === 'surface' ? `surface ${N}` : `style ${N} ${{sticks: 'stick', spheres: 'sphere'}[v] || v}`);
      };
      $('#ocby').onchange = e => {
        const v = e.target.value;
        if (v === 'conservation' && !o.alignment) { if (alns.length === 1) run(`set ${N} alignment ${qw(alns[0].name)}`); else alignmentDialog(page.selObj); return; }
        if (COLOR_CMD[v]) { page.command(`color #${page.selObj + 1} ${COLOR_CMD[v]}`).catch(() => {}); return; }
        if (v === 'distance') { const f = (window.prompt('Distance from which atoms? (ligand, /B, :ATP)', 'ligand') || '').trim(); if (f) page.command(`color #${page.selObj + 1} bydistance from ${qw(f)}`).catch(() => renderSettings()); else renderSettings(); return; }
        run(`set ${N} colorBy ${v}`);
      };
      $('#ocol').onchange = e => run(`set ${N} color ${e.target.value}`);
      const setRange = () => { const a = parseFloat($('#olo').value), b = parseFloat($('#ohi').value); if (isFinite(a) && isFinite(b) && a !== b) run(`set ${N} range ${a},${b}`); };
      $('#olo').onchange = setRange; $('#ohi').onchange = setRange;
      $('#orng').onclick = () => run(`set ${N} range auto`);
      $('#oaln').onchange = e => { const v = e.target.value; if (v) run(`set ${N} alignment ${qw(v)}`); };
      $('#oalnadd').onclick = () => alignmentDialog(page.selObj);
      $('#otr').onchange = e => run(`set ${N} transparency ${+e.target.value}`);
      // (the molecular surface: surface #N gaussian / probeRadius / perChain / gridSpacing)
      $('#mskind').onchange = e => run(`surface ${N} gaussian ${e.target.value === 'gaussian'}`);
      $('#msprobe').onchange = e => { const p = parseFloat(e.target.value); if (p >= 0.5 && p <= 3) run(`surface ${N} probeRadius ${p}`); };
      $('#mschain').onchange = e => run(`surface ${N} perChain ${e.target.checked}`);
      $('#msgrid').onchange = e => run(`surface ${N} gridSpacing ${e.target.value ? +e.target.value : 'auto'}`);
    } else if (o.type === 'placement') {
      placePanel(box, o, sel); return;
    } else {
      page.mapPanel(box, o, sel);
    }
    page.finishWire();
  }
  // ---------------------------------------------------------------- a placement's panel (placed molecules)
  // The job's tomogram, the types' palette and colouring, each type (shown, colour, opacity, outline, smooth surface,
  // which copies - all, membrane-bound or free - and the bound ones' own colour), each membrane (shown, colour, opacity,
  // a colour per piece), the slab (axis or across the view, position, thickness, cut faces closed), the surfaces' detail
  // and the tomogram's greys; viewspec PLACEMENT_KEYS, each change one undo step (sliders: when let go)
  // (the labels of the Colours panel's library - studiocolour.js LIBRARY - for the same names)
  const PLACE_PAL = [['cellular', 'Cellular'], ['illustrative', 'Illustrative'], ['goodsell', 'Goodsell pastel'], ['okabe_ito', 'Okabe-Ito (colour-blind safe)'],
    ['tol_bright', 'Tol bright (colour-blind safe)'], ['ibm', 'IBM (colour-blind safe)'], ['pastel', 'Pastel'], ['muted', 'Tol muted (colour-blind safe)'], ['vivid', 'Vivid'], ['studio', 'Studio bright'], ['job', 'The job\'s own']];
  const PLACE_BY = [['type', 'Type'], ['class', 'Class'], ['score', 'Score'], ['depth', 'Depth (z)'], ['membrane', 'Distance to a membrane'], ['orientation', 'Orientation'], ['half', 'Half set'], ['localres', 'Local resolution']];
  const SMOOTH = [['', 'as the map'], ['10', 'smooth (10 Å)'], ['15', 'smoother (15 Å)'], ['20', 'smooth blobs (20 Å)'], ['30', 'rounded (30 Å)']];
  function placeFrame(i) { const r = resolved(); return r && r.frame && r.frame.kind === 'placement' && r.frame.object === i ? r.frame : null; }
  function placeColours(o, f) { return window.CelerisStudioPlace.typeColours(f.types, o.palette || 'job', o.types || {}, (f.edits || {}).colors || {}); }
  function placePanel(box, o, sel) {
    const f = placeFrame(page.selObj), k = page.selObj;
    if (!f) { box.innerHTML = `<div class="card"><h2>#${k + 1} ${esc(nameOf(k))}</h2><div class="note">${o.visible === false ? 'Hidden.' : 'Loading the placement…'}</div></div>`; return; }
    const cols = placeColours(o, f), hidden = new Set((f.edits || {}).hidden || []), mem = !!f.membranes, unit = f.units.find(u => u.name === f.unit) || {};
    const T = key => (o.types || {})[key] || {}, G = key => (o.segments || {})[key] || {};
    const pct = v => Math.round(100 * (v ?? 1));
    const typeRows = f.types.map(t => {
      const e = T(t.key), n = (unit.counts || {})[t.key] ?? t.n ?? 0, op = e.opacity ?? (f.edits.opacity || {})[t.key] ?? t.opacity ?? 1;
      const bad = t.check && t.check.verdict && t.check.verdict !== 'placed';
      return `<div class="ptype" data-t="${esc(t.key)}">
        <div class="row"><input type="checkbox" class="pvis" ${e.visible ?? !hidden.has(t.key) ? 'checked' : ''} aria-label="show ${esc(t.label)}">
          <input type="color" class="pcol" value="${esc(cols[t.key])}" aria-label="colour of ${esc(t.label)}"><span class="nm" title="${esc(t.label)} (${esc(t.key)})">${esc(t.label)}</span>
          <span class="muted">${Number(n).toLocaleString()}</span></div>
        ${bad ? `<div class="note warn">Placement check: ${esc(t.check.verdict)} (z ${(+t.check.z || 0).toFixed(1)}).</div>` : ''}
        <div class="row"><label>Opacity</label><input type="range" class="pop" min="0" max="100" step="5" value="${pct(op)}" style="flex:1"><output>${pct(op)} %</output></div>
        <div class="row"><label>Surface</label>${`<select class="psm">${SMOOTH.map(([a, b]) => `<option value="${a}" ${String(e.smooth_a || '') === a ? 'selected' : ''}>${b}</option>`).join('')}${e.smooth_a && !SMOOTH.some(x => +x[0] === e.smooth_a) ? `<option selected value="${e.smooth_a}">${e.smooth_a} Å</option>` : ''}</select>`}
          <label class="muted" style="min-width:0"><input type="checkbox" class="pol" ${e.outline === false ? '' : 'checked'}> outline</label></div>
        ${mem ? `<div class="row"><label>Copies</label><select class="pshow">${[['all', 'all'], ['bound', 'membrane-bound'], ['free', 'free']].map(([a, b]) => `<option value="${a}" ${(e.show || 'all') === a ? 'selected' : ''}>${b}</option>`).join('')}</select>
          <label class="muted" style="min-width:0" title="the membrane-bound copies in a colour of their own"><input type="checkbox" class="pbon" ${e.bound_color ? 'checked' : ''}> bound</label><input type="color" class="pbcol" value="${esc(e.bound_color || '#d9714a')}" ${e.bound_color ? '' : 'hidden'} aria-label="colour of the membrane-bound copies"></div>` : ''}
      </div>`;
    }).join('');
    const segRows = f.segments.map(g => {
      const e = G(g.key), op = e.opacity ?? (f.edits.opacity || {})[g.key] ?? g.opacity ?? 1, has = !!(g.units || {})[f.unit];
      const c = e.color || (o.palette && o.palette !== 'job' ? window.CelerisStudioPlace.MEMBRANE[o.palette] : null) || (f.edits.colors || {})[g.key] || g.color || '#eee4cc';
      return `<div class="ptype" data-s="${esc(g.key)}">
        <div class="row"><input type="checkbox" class="svis" ${e.visible ?? !hidden.has(g.key) ? 'checked' : ''} aria-label="show ${esc(g.label)}">
          <input type="color" class="scol" value="${esc(c)}" aria-label="colour of ${esc(g.label)}"><span class="nm">${esc(g.label)}</span><span class="muted">${has ? '' : 'not in ' + esc(f.unit)}</span></div>
        <div class="row"><label>Opacity</label><input type="range" class="sop" min="0" max="100" step="5" value="${pct(op)}" style="flex:1"><output>${pct(op)} %</output></div>
        <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" class="sbl" ${e.by_label ?? (o.palette && o.palette !== 'job' ? false : true) ? 'checked' : ''}> a colour per piece</label>
          <label class="muted" style="min-width:0"><input type="checkbox" class="sol" ${e.outline === false ? '' : 'checked'}> outline</label></div>
        <div class="row"><label>Surface</label><select class="ssm">${[['', 'as segmented'], ['10', 'smoothed'], ['30', 'smooth'], ['80', 'very smooth']].map(([a, b]) => `<option value="${a}" ${String(e.smooth || '') === a ? 'selected' : ''}>${b}</option>`).join('')}${e.smooth && ![10, 30, 80].includes(e.smooth) ? `<option selected value="${e.smooth}">${e.smooth} rounds</option>` : ''}</select></div></div>`;
    }).join('');
    const sl = o.slab || null, tm = Object.assign({mode: 'off', axis: 'z', pos: 0.5, thick_a: 40}, o.tomo || {});
    box.innerHTML = `<div class="card"><h2>#${k + 1} ${esc(nameOf(k))}</h2>
      <div class="row"><label for="ptomo">Tomogram</label>${sel('ptomo', f.units.map(u => [u.name, u.name]), f.unit)}</div>
      <div class="row stack"><label for="ppal">Colours</label>${sel('ppal', PLACE_PAL, o.palette || 'job')}</div>
      <div class="row stack"><label for="pcby">Colour by</label>${sel('pcby', PLACE_BY, o.color_by || 'type')}</div>
      <h3 class="sub">Molecules</h3>${typeRows || '<div class="note">No types.</div>'}
      ${mem ? `<div class="row"><label for="pbd" title="a copy whose centre lies within this distance of a membrane is membrane-bound">Bound within</label><input id="pbd" type="number" min="1" max="1000" step="5" value="${o.bound_a || ''}" placeholder="1.2 × radius" style="max-width:90px"><span class="muted">Å</span></div>` : ''}
      ${segRows ? `<h3 class="sub">Membranes</h3>${segRows}` : ''}
      <h3 class="sub">Slab</h3>
      <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="pslab" ${sl ? 'checked' : ''}> a slab through the scene</label></div>
      <div ${sl ? '' : 'hidden'}>
        <div class="row"><label for="psax">Across</label>${sel('psax', [['z', 'z (the tomogram\'s thickness)'], ['y', 'y'], ['x', 'x'], ['view', 'the view now']], sl && sl.normal ? 'view' : (sl && sl.axis) || 'z')}</div>
        <div class="row"><label for="pspos">Position</label><input type="range" id="pspos" min="-1" max="1" step="0.01" value="${sl ? sl.pos : 0}" style="flex:1"><output>${sl ? (+sl.pos).toFixed(2) : '0'}</output></div>
        <div class="row"><label for="psth">Thickness</label><input type="number" id="psth" min="1" max="100000" step="10" value="${sl ? Math.round(sl.thick_a) : 400}" style="max-width:90px"><span class="muted">Å</span></div>
        <div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="pscap" ${!sl || sl.caps !== false ? 'checked' : ''}> close the membranes' cut faces</label></div>
      </div>
      <h3 class="sub">Tomogram</h3>
      <div class="row"><label for="ptm">Greys</label>${sel('ptm', [['off', 'off (molecules alone)'], ['slice', 'a slice'], ['slab', 'a slab']], tm.mode)}</div>
      <div class="row" ${tm.mode === 'off' ? 'hidden' : ''}><label for="ptmpos">Position</label><input type="range" id="ptmpos" min="0" max="1" step="0.01" value="${tm.pos}" style="flex:1"></div>
      <div class="row"><label for="pdet" title="the surfaces' level of detail over what the view needs (figures: 2)">Detail</label>${sel('pdet', [['1', 'as the view needs'], ['1.5', '1.5 ×'], ['2', '2 × (figures)'], ['3', '3 ×']], String(o.detail || 1))}
        <label class="muted" style="min-width:0"><input type="checkbox" id="pbox" ${o.box ? 'checked' : ''}> box edges</label></div>
      <div class="note">${Object.values(unit.counts || {}).reduce((a, b) => a + b, 0).toLocaleString()} copies of ${f.types.length} type${f.types.length === 1 ? '' : 's'} in ${esc(f.unit)}${mem ? '' : '; no membranes (the job has no segmentation)'}.</div></div>`;
    // (each runs its command: molecules #N ..., slab #N ... - the log shows it)
    const M = `molecules #${k + 1}`, run = line => page.command(line).catch(() => {});
    $('#ptomo').onchange = e => run(`${M} tomogram ${qw(e.target.value)}`);
    $('#ppal').onchange = e => run(`${M} palette ${e.target.value}`);
    $('#pcby').onchange = e => run(`${M} colorBy ${e.target.value}`);
    box.querySelectorAll('.ptype[data-t]').forEach(row => {
      const key = row.dataset.t, q = c => row.querySelector(c), T = opt => run(`${M} type ${qw(key)} ${opt}`);
      q('.pvis').onchange = e => T(`visible ${e.target.checked}`);
      q('.pcol').onchange = e => T(`color ${e.target.value}`);
      q('.pop').oninput = e => { q('.pop + output').textContent = e.target.value + ' %'; };
      q('.pop').onchange = e => T(`opacity ${+e.target.value / 100}`);
      q('.psm').onchange = e => T(`smooth ${e.target.value ? +e.target.value : 'off'}`);
      q('.pol').onchange = e => T(`outline ${e.target.checked}`);
      if (q('.pshow')) q('.pshow').onchange = e => T(`copies ${e.target.value}`);
      if (q('.pbon')) q('.pbon').onchange = e => T(`boundColor ${e.target.checked ? q('.pbcol').value : 'off'}`);
      if (q('.pbcol')) q('.pbcol').onchange = e => T(`boundColor ${e.target.value}`);
    });
    box.querySelectorAll('.ptype[data-s]').forEach(row => {
      const key = row.dataset.s, q = c => row.querySelector(c), G = opt => run(`${M} membrane ${qw(key)} ${opt}`);
      q('.svis').onchange = e => G(`visible ${e.target.checked}`);
      q('.scol').onchange = e => G(`color ${e.target.value}`);
      q('.sop').oninput = e => { q('.sop + output').textContent = e.target.value + ' %'; };
      q('.sop').onchange = e => G(`opacity ${+e.target.value / 100}`);
      q('.sbl').onchange = e => G(`byLabel ${e.target.checked}`);
      q('.sol').onchange = e => G(`outline ${e.target.checked}`);
      q('.ssm').onchange = e => G(`smooth ${e.target.value ? +e.target.value : 'off'}`);
    });
    if ($('#pbd')) $('#pbd').onchange = e => { const v = parseFloat(e.target.value); run(`${M} boundDistance ${v >= 1 && v <= 1000 ? v : 'default'}`); };
    const SL = `slab #${k + 1}`;
    $('#pslab').onchange = e => run(e.target.checked ? SL : `${SL} off`);
    $('#psax').onchange = e => run(`${SL} axis ${e.target.value}`);
    $('#pspos').oninput = e => { $('#pspos + output').textContent = (+e.target.value).toFixed(2); };
    $('#pspos').onchange = e => run(`${SL} position ${+e.target.value}`);
    $('#psth').onchange = e => { const v = parseFloat(e.target.value); if (v >= 1) run(`${SL} thickness ${v}`); };
    $('#pscap').onchange = e => run(`${SL} caps ${e.target.checked}`);
    $('#ptm').onchange = e => run(`${M} greys ${e.target.value}`);
    $('#ptmpos').onchange = e => run(`${M} greys ${tm.mode === 'off' ? 'slice' : tm.mode} position ${+e.target.value}`);
    $('#pdet').onchange = e => run(`${M} detail ${+e.target.value}`);
    $('#pbox').onchange = e => run(`${M} box ${e.target.checked}`);
  }
  // the view's direction in the tomogram's axes (toward the viewer): a slab across the view
  function viewAxis() {
    const v = S.viewer; if (!v) return null;
    const R = v.camera().rot; return [R[6], R[7], R[8]].map(x => +x.toFixed(6));
  }
  Object.assign(page, {MG, ssSelection, renderObjects, renderSettings, placeFrame, viewAxis});
};
