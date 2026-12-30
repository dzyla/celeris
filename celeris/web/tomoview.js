// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The tomography job pages (tomoview_api.py / tomoview.py): one stage with the views a job has -
//   Tilt series   a series' tilts one by one (acquisition or angle order, play), each tilt's image (low-pass, contrast),
//                 its numbers, CTF (spectrum | fit, 1D fit) and the alignment's landmarks and the erased gold disks
//                 (erase_gold) over it; numbers vs tilt angle
//                 (click a point to go to that tilt); tilts ticked in the list or the strip (Shift: a run, several
//                 series) make a new alignment (or import) job without them; tiltchecks suggests broken-looking tilts
//   Tomogram      orthogonal slices XY / XZ / YZ linked by a crosshair (click moves the others; wheel steps through the
//                 slices, Ctrl+wheel or the buttons zoom, drag pans), slab mean, low-pass, contrast; the picks drawn as
//                 circles of the particle's section at their depth, near ones fading; a 3D view (volume.js) with the
//                 picks as oriented sticks; click a pick for its numbers and tilt images; TomoPick: score threshold
//                 -> a new pick job (tomo_pick.rethreshold)
//   Map           refinements: the dashboard's own map page (ctx.mapPage)
// window.CelerisTomo = {TYPES, wants(j), kpis(j), mount(st, ctx), liveKpis(type, series, live_series)}; ctx: {job, api, file, css, theme (fn), plotLayout,
// setKpis, alive(), open(name), jobForm, mapPage(el) | null, withProject}
(function () {
  'use strict';
  const TILTS = ['TomoImport', 'TomoMotionCtf', 'TomoAlign', 'TomoCtfRefine', 'TomoPolish'];
  const TYPES = [...TILTS, 'TomoReconstruct', 'TomoPick', 'TomoHandPick', 'TomoExtract', 'TomoReconstructParticle', 'TomoRefine3D', 'MembraneSegment', 'TomoDewedge', 'TomoImportDynamo', 'TomoCropSubvolumes', 'SubtomoRefine', 'TomoExportDynamo'];
  // key numbers only, no tomography views: an Import from Dynamo job's tomograms belong to no tilt series in general
  // (dynamo_import.py), and its picks are keyed by Dynamo's tomogram index, not a series; a Crop subtomograms job's
  // particles are keyed the same way when they came from Dynamo (subvol_job.py); a Subtomogram averaging (3D) job
  // shows the dashboard's own map page (it holds a map, half maps and FSC like a refinement)
  const NOVIEW = ['TomoImportDynamo', 'TomoCropSubvolumes', 'SubtomoRefine', 'TomoExportDynamo'];
  const MAPS = ['TomoReconstructParticle', 'TomoRefine3D'];
  const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const num = (v, d = 0) => v == null || !isFinite(v) ? '–' : (+v).toLocaleString(undefined, {minimumFractionDigits: d, maximumFractionDigits: d});
  // a series' fit in one phrase: the landmark residual where landmarks were fitted, else the held-out correlation
  // (projection matching), else that it has none - never the last shift update as a residual
  const alignFit = a => (a.landmarks > 0 && typeof a.resid_mean_a === 'number') ? `landmark residual ${a.resid_mean_a.toFixed(2)} Å`
    : typeof a.held_out_cc === 'number' ? `no landmarks, held-out correlation ${a.held_out_cc.toFixed(3)}` : 'no landmarks';
  const store = (k, v) => { try { if (v === undefined) return localStorage.getItem('celeris-tomo-' + k); localStorage.setItem('celeris-tomo-' + k, v); } catch (e) { return null; } };
  // every slider of a panel between - / + buttons: a click moves it one step (Shift: 10), held down it repeats (faster
  // after ~1 s); the slider's own input handler runs as for a drag. Sliders with data-wrap (angles) go round from
  // one end to the other, the others stop at min / max. A hold ends on any release, or when its button leaves the page
  // (a live job's panel rebuilt under a still pointer gets no pointerleave)
  const stepper = inputs => inputs.forEach(inp => {
    if (inp.parentNode.classList.contains('stp')) return;
    const box = document.createElement('span'); box.className = 'stp';
    inp.replaceWith(box);
    const btn = (txt, dir) => {
      const b = document.createElement('button'); b.type = 'button'; b.textContent = txt; b.tabIndex = -1;
      b.title = `${dir < 0 ? 'down' : 'up'} one step (Shift: 10); hold to repeat`;
      b.setAttribute('aria-label', `${inp.getAttribute('aria-label') || 'value'} ${dir < 0 ? 'down' : 'up'}`);
      let t = null;
      const once = n => {
        const lo = +inp.min, hi = +inp.max, st = +inp.step || 1, v = +inp.value;
        let x = v + dir * n * st;
        if (inp.dataset.wrap) x = ((x - lo) % (hi - lo) + (hi - lo)) % (hi - lo) + lo;
        else x = Math.min(hi, Math.max(lo, x));
        if (x !== v) { inp.value = x; inp.dispatchEvent(new Event('input')); }
      };
      const stop = () => { clearTimeout(t); clearInterval(t); t = null; window.removeEventListener('pointerup', stop); window.removeEventListener('blur', stop); };
      b.addEventListener('pointerdown', e => {
        if (e.button !== 0) return;
        e.preventDefault(); stop();
        const n = e.shiftKey ? 10 : 1; once(n);
        window.addEventListener('pointerup', stop); window.addEventListener('blur', stop);
        let k = 0;                                     // held: repeats, 5 steps a tick after ~1 s (across 360 deg in ~3 s)
        t = setTimeout(() => { t = setInterval(() => {
          if (!b.isConnected || b.closest('[hidden]')) return stop();
          once(++k > 14 ? 5 * n : n);
        }, 70); }, 380);
      });
      ['pointerup', 'pointerleave', 'pointercancel'].forEach(ev => b.addEventListener(ev, stop));
      return b;
    };
    box.append(btn('−', -1), inp, btn('+', 1));
  });
  // the oblique plane's last angles (rot, tilt, psi; web/tomoslice.js frame)
  const obAngles = () => { try { const a = JSON.parse(store('obang') || 'null'); if (Array.isArray(a) && a.length === 3 && a.every(Number.isFinite)) return a; } catch (e) {} return [0, 0, 0]; };

  // ------------------------------------------------------------------ key numbers per type (the page's strip)
  function kpis(j) {
    if (!TYPES.includes(j.type)) return null;
    const s = j.summary || {}, out = [];
    const add = (v, u, c, o = {}) => { if (v !== undefined && v !== null && v !== '' && !(typeof v === 'number' && !isFinite(v))) out.push(Object.assign({v, u, c}, o)); };
    const n0 = v => typeof v === 'number' ? v.toLocaleString() : v;
    const fx = (v, d) => typeof v === 'number' ? v.toFixed(d) : undefined;
    const per = Array.isArray(s.series) ? s.series : [];
    switch (j.type) {
      case 'TomoImport':
        add(n0(s.tilt_series), '', 'tilt series', {lead: true});
        add(s.enabled != null && s.enabled !== s.tilts ? `${n0(s.enabled)} / ${n0(s.tilts)}` : n0(s.tilts), '', s.enabled != null && s.enabled !== s.tilts ? 'tilts used / all' : 'tilts');
        if (Array.isArray(s.tilt_range)) add(`${Math.round(s.tilt_range[0])}…${Math.round(s.tilt_range[1])}`, '°', 'tilt range');
        add(n0(s.movies), '', 'tilt movies found', {warn: s.movies === 0 && !s.micrographs});
        add([s.micrographs && 'images', s.ctf && 'CTF', s.aligned && 'alignment'].filter(Boolean).join(' · ') || 'movies only', '', 'imported with');
        break;
      case 'TomoMotionCtf':
        add(n0(s.tilt_series), '', 'tilt series', {lead: true}); add(n0(s.tilts), '', 'tilts');
        add(fx(s.defocus_median_a / 1e4, 2), 'µm', 'defocus, median'); add(fx(s.ctf_fit_median_a, 1), 'Å', 'CTF fit, median');
        add(fx(s.drift_median_a, 1), 'Å', 'drift per tilt, median');
        if (s.ctf_from_series) add(n0(s.ctf_from_series), '', 'tilts given the series\' defocus', {warn: true, title: 'tilts whose own CTF fit was not trusted: they take their series\' median defocus'});
        if (s.axis && Array.isArray(s.axis.adopted_deg) && s.axis.line_known) {
          // the set's tilt axis in one cell: the angle, how it relates to the mdoc's, how many series keep their own
          const a = s.axis, own = (a.own || []).length;
          add(a.adopted_deg.map(x => fx(x, 1)).join(', '), '°', `tilt axis · ${a.turn_text}` + (own ? ` · ${own} series own` : ''),
            {warn: own > 0, title: a.note || ''});
        } else if (s.axis && s.axis.note) add('per series', '', 'tilt axis', {title: s.axis.note});
        if (s.ctf_only_of) add(s.ctf_only_of.slice(0, 3), '', 'CTF only: tilt images of', {title: `the CTF fitted again on the tilt images of ${s.ctf_only_of} (no frame alignment)`});
        break;
      case 'TomoAlign': {
        add(n0(s.tilt_series), '', 'tilt series'); add(n0(s.tilts), '', 'tilts aligned');
        // a landmark residual only where landmarks were fitted (a projection-matched series has none: its number in
        // older jobs was the last pass's shift update); else the held-out correlation of the series without landmarks
        if (typeof s.resid_mean_a === 'number' && s.landmarks > 0) add(fx(s.resid_mean_a, 2), 'Å', 'landmark residual, mean', {lead: true});
        else if (typeof s.held_out_cc === 'number') add(fx(s.held_out_cc, 3), '', 'held-out correlation, mean', {lead: true, title: 'no landmarks: each tilt against the reprojection of the others (projection matching); not a fit error'});
        else add('none', '', 'landmark residual', {lead: true, title: 'no series of this job was aligned with landmarks'});
        if (typeof s.resid_mean_a === 'number' && s.landmarks > 0 && s.series_without_landmarks) add(n0(s.series_without_landmarks), '', 'series without landmarks', {title: `held-out correlation ${fx(s.held_out_cc, 3)} (mean); they are not in the landmark residual`});
        add(n0(s.landmarks), '', 'landmarks');
        const psi = per.map(p => p.psi).filter(x => typeof x === 'number');
        if (psi.length) add(fx(psi.reduce((a, b) => a + b, 0) / psi.length, 2), '°', 'tilt axis, mean');
        const off = per.map(p => p.tilt_offset_rms).filter(x => typeof x === 'number');
        if (off.length) add(fx(Math.max(...off), 2), '°', 'tilt angle refined by (rms, max)');
        break;
      }
      case 'TomoReconstruct':
        add(n0(s.tomograms), '', 'tomograms', {lead: true}); add(fx(s.apix, 1), 'Å', 'voxel');
        if (Array.isArray(s.shape)) add(`${s.shape[2]} × ${s.shape[1]} × ${s.shape[0]}`, '', 'voxels, x × y × z');
        if (Array.isArray(s.shape) && s.apix) add(Math.round(s.shape[0] * s.apix / 10).toLocaleString(), 'nm', 'slab thickness');
        add(fx(s.half_cc_20_60, 3), '', 'half tomograms agree, cc 60–20 Å', {title: 'correlation of the even / odd half tomograms between 60 and 20 Å'});
        add(((j.params || {}).ctf || 'none').replace('none', 'no CTF').replace('deconv', 'deconvolved').replace('flip', 'phase-flipped'), '', 'CTF');
        if (s.gold) add(n0(s.gold.beads), '', `gold beads erased · ${s.gold.series_erased} of ${s.gold.series} series`, {title: 'erase_gold: beads found in 3D and their disks filled with noise of their surroundings in every tilt (the Tilt series view shows them)'});
        break;
      case 'TomoPick': {
        add(n0(s.picks), '', 'picks', {lead: true});
        if (s.candidates != null && s.candidates !== s.picks) add(n0(s.candidates), '', 'candidates');
        add(n0(s.spheres), '', 'spheres');
        add(n0(s.tilt_series), '', 'tomograms');
        if (s.tilt_series) add(Math.round(s.picks / s.tilt_series).toLocaleString(), '', 'picks per tomogram');
        add({template: 'template', blob: 'blob', spheres: 'sphere surfaces', star: 'RELION star file', annotations: 'sphere annotations', learned: 'learned network'}[s.mode] || s.mode, '', 'picked by');
        const th = per.map(p => p.threshold).filter(x => typeof x === 'number');
        if (th.length) add(fx(th.reduce((a, b) => a + b, 0) / th.length, 3), '', 'score threshold, mean');
        const sp = s.specificity;               // tomo_specificity: the template against scrambled copies of itself
        if (sp && sp.verdict) {
          const bad = sp.verdict === 'not specific' || sp.verdict === 'weak', t = sp.tomograms || {};
          add(sp.verdict, '', 'template specificity', {warn: bad, title: sp.reason || `${n0(sp.picks)} picks; test band ${(sp.test_band_a || []).join('–')} Å` + (t['not specific'] ? ` · ${t['not specific']} tomograms not specific` : '') + (t.weak ? ` · ${t.weak} weak` : '')});
          if (sp.effect != null) add(fx(sp.effect, 2), '×', 'lead over scrambled templates / their spread', {warn: bad, title: `mean test-band score lead ${fx(sp.gap, 4)} (z ${fx(sp.z, 1)}); specific needs 1× and z 3`});
          if (sp.share != null) add(Math.round(100 * sp.share), '%', `picks where the template beats every control (chance ${Math.round(100 * (sp.chance || 0))} %)`);
          if (sp.mirror && sp.mirror.effect != null) add(fx(sp.mirror.effect, 2), '×', 'lead over its mirror image / spread', {warn: !!sp.mirror_better});
          if (sp.decoy && sp.decoy.effect != null) add(fx(sp.decoy.effect, 2), '×', 'lead over the decoy / spread', {warn: sp.decoy.effect < 1});
        }
        break;
      }
      case 'TomoImportDynamo': {
        add(n0(s.picks), '', 'picks', {lead: true}); add(n0(s.tomograms), '', 'tomograms');
        add(Array.isArray(s.apix) ? s.apix.join(', ') : fx(s.apix, 2), 'Å', 'tomogram voxel');
        const ta = Array.isArray(s.table_apix) ? s.table_apix : [];
        if (ta.length && !(ta.length === 1 && Math.abs(ta[0] - s.apix) < 1e-3)) add(ta.join(', '), 'Å', 'table pixel (rescaled)', {warn: true});
        if (s.missing_tomogram) add(n0(s.missing_tomogram), '', 'rows of tomograms not in the list', {warn: true});
        if (s.missing_file) add(n0(s.missing_file), '', 'rows of tomograms not found', {warn: true});
        if (s.outside) add(n0(s.outside), '', 'rows outside their tomogram', {warn: true});
        if (s.not_aligned) add(n0(s.not_aligned), '', 'rows not aligned, left out');
        if (s.linked) add(`${n0(s.linked)} / ${n0(s.tomograms)}`, '', 'tomograms in a tilt series\' frame');
        break;
      }
      case 'TomoExportDynamo': {
        add(n0(s.picks), '', 'particles', {lead: true}); add(n0(s.tomograms), '', 'tomograms');
        add(Array.isArray(s.apix) ? s.apix.join(', ') : fx(s.apix, 2), 'Å', 'table pixel');
        if (s.carried) add(n0(s.carried), '', 'rows with the import\'s other columns');
        if (s.box) add(n0(s.box), 'px', 'data folder box');
        if (s.skipped_edge) add(n0(s.skipped_edge), '', 'particles at an edge, left out', {warn: true});
        break;
      }
      case 'TomoCropSubvolumes': {
        add(n0(s.particles), '', 'subtomograms', {lead: true}); add(n0(s.picks), '', 'picks');
        add(`${n0(s.box)} · bin ${n0(s.bin)}`, '', 'box (voxels)'); add(fx(s.apix, 2), 'Å', 'voxel');
        add(n0(s.wedges), '', 'distinct wedges'); add(n0(s.tomograms), '', 'tomograms');
        if (s.skipped_edge) add(n0(s.skipped_edge), '', 'picks within half a box of an edge, skipped', {warn: true});
        if (s.missing_tomogram) add(n0(s.missing_tomogram), '', 'picks without a tomogram', {warn: true});
        break;
      }
      case 'SubtomoRefine': {
        add(fx(s.resolution_solvent_mask_a ?? s.resolution_a, 2), 'Å',
            s.resolution_not_a_test ? `FSC 0.143, ${s.resolution_not_a_test}` : 'resolution, FSC 0.143', {lead: true, warn: !!s.resolution_not_a_test});
        const rp = s.reproducibility;       // nref > 1: the half sets' own classifications (dash.js numbers' rule)
        if (rp && rp.not_a_test) add('not a test', '', 'class reproducibility (classes assigned before the half-set split)', {warn: true});
        else if (rp && typeof rp.reproduced === 'number' && Array.isArray(rp.pairs)) add(`${rp.reproduced} of ${rp.pairs.length}`, '', 'classes reproduced by the half sets');
        add(fx(s.resolution_unmasked_a, 2), 'Å', 'unmasked');
        add(s.used != null && s.used !== s.particles ? `${n0(s.used)} / ${n0(s.particles)}` : n0(s.particles), '', s.used != null && s.used !== s.particles ? 'subtomograms averaged / all' : 'subtomograms');
        add(`${n0(s.box)}`, 'px', 'box'); add(fx(s.apix, 2), 'Å', 'voxel'); add(s.sym, '', 'symmetry');
        add(n0(s.iterations), '', 'iterations'); add(fx(s.orientation_change_deg_median, 2), '°', 'orientations moved, median');
        if (s.recropped) add(n0(s.recropped), '', 'cut again from the tomograms (shifts beyond the box)');
        if (s.at_bound) add(n0(s.at_bound), '', 'at the shift limit, last iteration', {warn: s.at_bound > 0.2 * (s.particles || 0)});
        if (s.gold_standard === false) add('off', '', 'gold standard', {warn: true});
        break;
      }
      case 'TomoDewedge': {
        add(n0(s.dewedged), '', 'tomograms filled', {lead: true}); add(fx(s.apix, 2), 'Å', 'voxel');
        const h = s.heldout || {}, lo = h.low || {}, mid = h.mid || {}, b = h.bands || {};
        const hl = ('in_sample' in h ? h.in_sample : h.internal) ? 'in-sample' : h.report_is_selection ? 'held out, also chose the network' : 'held out';
        add(fx(lo.wedge, 2), '', `${hl}: wedge cc ${(b.low || []).join('–')} Å`, {title: 'correlation of the prediction with the other half in the wedge removed from the input (the raw input has nothing there); in-sample: no strip of the tomograms could be kept out'});
        add(fx(mid.wedge, 2), '', `${hl}: wedge cc ${(b.mid || []).join('–')} Å`);
        const iso = Object.values(s.isotropy || {}).map(v => v.power_ratio_dewedged).filter(x => typeof x === 'number');
        if (iso.length) add(fx(iso.reduce((a, c) => a + c, 0) / iso.length, 3), '', 'wedge / measured power, filled (raw ~0)');
        add(s.train_seconds >= 120 ? Math.round(s.train_seconds / 60) : fx(s.train_seconds, 0), s.train_seconds >= 120 ? 'min' : 's', 'training');
        add(fx(s.seconds_per_item, 0), 's', 'per tomogram');
        break;
      }
      case 'TomoExtract':
        add(n0(s.particles), '', 'particles', {lead: true}); add(fx(s.frames_mean, 1), '', 'tilt images per particle');
        add(fx(s.apix, 2), 'Å', 'pixel'); add(s.box ? `${s.box} → ${s.crop || s.box}` : undefined, 'px', 'box → crop');
        add(n0(s.tilt_series), '', 'tomograms');
        if (s.removed) add(n0(s.removed), '', 'picks dropped (too few tilts)', {warn: true});
        add([s.warped && 'warped', s.image_shifts && 'local shifts'].filter(Boolean).join(' · ') || undefined, '', 'tilt corrections');
        if (s.gold_disks != null) add(n0(s.gold_disks), '', 'gold disks erased in the tilt images cut', {title: 'erase_gold: the beads the tomograms\' TomoReconstruct found, erased with the same pixels'});
        break;
      case 'TomoReconstructParticle': case 'TomoRefine3D': {
        const sh = s.sharpened && typeof s.sharpened === 'object' ? s.sharpened : {};
        add(fx(s.resolution_solvent_mask_a ?? s.resolution_a, 2), 'Å',
            s.resolution_not_a_test ? `FSC 0.143, ${s.resolution_not_a_test}` : 'resolution, FSC 0.143', {lead: true, warn: !!s.resolution_not_a_test});
        const rp = s.reproducibility;       // nref > 1: the half sets' own classifications (dash.js numbers' rule)
        if (rp && rp.not_a_test) add('not a test', '', 'class reproducibility (classes assigned before the half-set split)', {warn: true});
        else if (rp && typeof rp.reproduced === 'number' && Array.isArray(rp.pairs)) add(`${rp.reproduced} of ${rp.pairs.length}`, '', 'classes reproduced by the half sets');
        add(fx(s.resolution_unmasked_a, 2), 'Å', 'unmasked'); add(fx(sh.resolution_a, 2), 'Å', 'sharpened');
        add(fx(s.b_factor ?? sh.b_factor, 1), 'Å²', 'B-factor');
        const used = typeof s.particles === 'number' ? s.particles - (s.low_fit_removed || 0) - (s.duplicates_removed || 0) : undefined;
        add(used != null && used !== s.particles ? `${used.toLocaleString()} / ${s.particles.toLocaleString()}` : n0(s.particles), '', used != null && used !== s.particles ? 'particles used / all' : 'particles');
        add(n0(s.images), '', 'tilt images'); add(s.sym, '', 'symmetry');
        add(fx(s.orientation_change_deg_median, 2), '°', 'orientations moved, median');
        break;
      }
      case 'TomoCtfRefine':
        add(`${n0(s.tilts_fitted)} / ${n0(s.tilts)}`, '', 'tilts fitted / all', {lead: true});
        add(fx(s.delta_abs_median_a, 0), 'Å', '|defocus change|, median'); add(fx(s.fit_res_a, 2), 'Å', 'fitted to');
        add(n0(s.astig_tilts), '', 'tilts with new astigmatism'); add(fx(s.astig_change_median_a, 0), 'Å', 'astigmatism change, median');
        add(fx(s.bfactor_median, 0), 'Å²', 'B-factor per tilt, median'); add(fx(s.bfactor_max, 0), 'Å²', 'B-factor, max');
        if (s.at_range_edge) add(n0(s.at_range_edge), '', 'at the search range\'s edge', {warn: true});
        break;
      case 'TomoPolish': {
        add(`${n0(s.tilts_fitted)} / ${n0(s.tilts)}`, '', 'tilts fitted / all', {lead: true});
        add(fx(s.shift_median_a, 2), 'Å', 'shift change, median'); add(fx(s.shift_p90_a, 2), 'Å', 'shift change, 90 %');
        add(fx(s.warp_rms_median_a, 2), 'Å', 'warp, rms median'); add(fx(s.fit_res_a, 2), 'Å', 'fitted to');
        if (s.grids && typeof s.grids === 'object') add(Object.entries(s.grids).map(([k, v]) => `${v}×${k}²`).join(' '), '', 'tilts per warp grid');
        break;
      }
    }
    // (the run time is the header's "took", not a key number)
    return out.slice(0, 8);
  }
  // a Denoise job of tomograms (denoise.py) shows its tomograms with the raw / denoised switch (its micrographs: dash.js);
  // a TomoDewedge job (dewedge.py) with raw / denoised / wedge filled
  // while it runs (tomo_live.py: the series done so far, refreshed as more come; the run strip on top): these types
  const LIVE = ['TomoMotionCtf', 'TomoAlign', 'TomoReconstruct', 'TomoPick', 'TomoExtract'];
  const PERSERIES = ['TomoPick', 'TomoExtract'];   // live per finished series (tomo_live.LiveSeries): overview.live_series
  const wants = j => ((TYPES.includes(j.type) && !NOVIEW.includes(j.type) || (j.type === 'Denoise' && (j.params || {}).tomograms)) && j.status === 'finished')
    || (j.status === 'running' && LIVE.includes(j.type)) || (j.type === 'TomoHandPick' && j.status === 'waiting');   // (picking by hand: web/tomopick.js)
  // per job: the series, view and tilt (by row) shown last, so that the page drawn again - the job finished, a new
  // series came - stays where it was; tilt images by URL across those redraws (no black frame while one reloads)
  const MEMO = {}, IMGS = new Map();
  // the browser's copy made again under the page (409 from a brick): the page opened again on the new file, at most
  // once a STALE_MS per tomogram; a view volume made again at every call (a file dated in the future, before the server
  // compared identities) would otherwise reopen the page for ever - then the server cuts the planes
  const STALE_AT = new Map(), STALE_MS = 30000;
  const cachedImg = u => {
    if (!IMGS.has(u)) { const p = loadImg(u); p.catch(() => IMGS.delete(u)); IMGS.set(u, p); if (IMGS.size > 400) IMGS.delete(IMGS.keys().next().value); }
    return IMGS.get(u);
  };

  // ------------------------------------------------------------------ styles (this page's own; tokens of project.html)
  function injectCss() {
    if (document.getElementById('tomo-css')) return;
    const el = document.createElement('style'); el.id = 'tomo-css';
    el.textContent = `
.tomo { display: flex; flex-direction: column; gap: var(--gap, 12px); min-width: 0; }
.tomo .tbar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; font-size: 12.5px; }
.tomo .tbar select { font-size: 12.5px; padding: 3px 6px; max-width: 16rem; }
.tomo .tbar .grow { flex: 1; }
.tomo .seg button { padding: 4px 12px; font-size: 12.5px; }
.tomo .thero { display: grid; gap: var(--gap, 12px); grid-template-columns: minmax(0, 1fr); }
@container jp (min-width: 56rem) { .tomo .thero { grid-template-columns: minmax(0, 1fr) var(--side-w, 22rem); } }
.tomo .tmain { position: relative; background: #000; border-radius: var(--r-hero, 12px); overflow: hidden; min-width: 0; min-height: 300px; }
.tomo .tside { display: flex; flex-direction: column; gap: var(--gap, 12px); min-width: 0; }
.tomo .tside .panel h3, .tomo .tcard h3 { margin: 0 0 6px; font-size: 13px; font-weight: 600; display: flex; gap: 8px; align-items: baseline; }
.tomo .tside .panel h3 .muted { font-weight: 400; font-size: 12px; margin-left: auto; }
.tomo .ctl { display: grid; grid-template-columns: auto minmax(0, 1fr) 4.2em; gap: 6px 8px; align-items: center; font-size: 12.5px; }
.tomo .ctl input[type=range] { width: 100%; min-width: 0; }
.tomo .stp { display: flex; align-items: center; gap: 3px; min-width: 0; }   /* a slider between its - / + buttons (stepper) */
.tomo .stp input[type=range] { flex: 1 1 auto; }
.tomo .stp button { flex: none; padding: 0 5px; min-width: 22px; font-size: 13px; line-height: 18px; touch-action: none; user-select: none; -webkit-user-select: none; }
.tomo .v3 .ctl { display: flex; flex-direction: column; gap: 12px; grid-template-columns: none; }   /* the map viewer's panel keeps its own layout (this file's .ctl is the slider grid) */
.tomo .ctl b { font-weight: 500; text-align: right; font-variant-numeric: tabular-nums; color: var(--ink2); }
.tomo .row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.tomo .row button { padding: 3px 9px; font-size: 12.5px; }
.tomo table.tn { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
.tomo table.tn td { padding: 2px 0; } .tomo table.tn td:first-child { color: var(--ink2); padding-right: 10px; } .tomo table.tn td:last-child { text-align: right; }
.tomo table.tn td.dlt { color: var(--you); font-size: 11.5px; padding-left: 6px; width: 1%; white-space: nowrap; }
.tomo .tplot { height: clamp(170px, calc(var(--hero-h, 600px) * .3), 260px); min-width: 0; }
.tomo .psimg { width: 100%; aspect-ratio: 1; display: block; background: #000; border-radius: 6px; image-rendering: auto; }
.tomo .ctfrow { display: grid; grid-template-columns: minmax(0, 0.8fr) minmax(0, 1.2fr); gap: 10px; align-items: center; }
.tomo .ctfrow .tplot { height: clamp(150px, 16vw, 220px); }
.tomo .thero > div > .tnav, .tomo .tnav.top { order: -1; }   /* the controls above the picture: in view whatever its height */
.tomo .tnav { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; padding: 8px 10px; background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-card, 10px); font-size: 12.5px; }
.tomo .tnav input[type=range] { flex: 1 1 10rem; min-width: 6rem; }
.tomo .tnav label { display: inline-flex; gap: 6px; align-items: center; color: var(--ink2); }
.tomo .tnav label input[type=range] { width: 7rem; flex: none; }
.tomo .tnav b { font-weight: 600; font-variant-numeric: tabular-nums; min-width: 6.5em; }
.tomo .tilthost { position: relative; width: 100%; height: calc(var(--hero-h, 600px) - 150px); min-height: 260px; }   /* room for the view switch and the control bar */
.tomo .tilthost canvas { position: absolute; inset: 0; width: 100%; height: 100%; }
.tomo .tlist { max-height: clamp(9rem, calc(var(--hero-h, 600px) * .34), 22rem); overflow: auto; border-top: 1px solid var(--line); margin: 6px -14px -12px; }
.tomo .tlist table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
.tomo .tlist th { position: sticky; top: 0; background: var(--surface); color: var(--ink3); font-weight: 500; text-align: right; padding: 4px 8px; border-bottom: 1px solid var(--line); }
.tomo .tlist td { padding: 3px 8px; text-align: right; white-space: nowrap; border-bottom: 1px solid color-mix(in srgb, var(--line) 60%, transparent); }
.tomo .tlist tr { cursor: pointer; } .tomo .tlist tbody tr:hover td { background: var(--well); }
.tomo .tlist tr.on td { background: var(--data-dim); color: var(--ink); } .tomo .tlist tr.off td { color: var(--ink3); text-decoration: line-through; }
.tomo .tlist tr.mark td { color: var(--you); }
.tomo .tlist tr.pend td { color: var(--ink3); font-style: italic; }
.tomo .tstrip .tsc.pend { background: transparent; box-shadow: inset 0 0 0 1px var(--line); }
.tomo .tlist th.tck, .tomo .tlist td.tck { width: 1.6em; text-align: center; padding: 2px 4px; text-decoration: none; }
.tomo .tlist td.tck input { margin: 0; cursor: pointer; } .tomo .tlist td.tck input:disabled { cursor: not-allowed; opacity: .4; }
.tomo .tlist tr.sug td .sgi, .tomo .sgbar .sgi { color: var(--serious); }
.tomo .tstrip { display: flex; flex: 1 1 100%; gap: 2px; min-width: 0; height: 16px; align-items: stretch; }
.tomo .tstrip .tsc { flex: 1 1 0; min-width: 2px; padding: 0; border: 0; border-radius: 2px; background: color-mix(in srgb, var(--data) 45%, transparent); cursor: pointer; position: relative; }
.tomo .tstrip .tsc:hover { background: var(--data); }
.tomo .tstrip .tsc.off { background: repeating-linear-gradient(135deg, var(--ink3) 0 2px, transparent 2px 4px); opacity: .7; }
.tomo .tstrip .tsc.mark { background: var(--you); opacity: 1; }
.tomo .tstrip .tsc.mark.gone { background: repeating-linear-gradient(135deg, var(--you) 0 3px, color-mix(in srgb, var(--you) 35%, transparent) 3px 5px); }   /* removed already (this job), still marked */
.tomo .tstrip .tsc.sug::after { content: ''; position: absolute; left: 0; right: 0; top: -4px; height: 3px; border-radius: 2px; background: var(--serious); }
.tomo .tstrip .tsc.on { outline: 2px solid var(--ink); outline-offset: 1px; z-index: 1; }
.tomo .tbars { display: flex; flex-direction: column; gap: 8px; }
.tomo .lvc .lvnums { display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: 12.5px; color: var(--ink2); margin-bottom: 6px; font-variant-numeric: tabular-nums; }
.tomo .lvc .lvnums b { color: var(--ink); font-weight: 600; }
.tomo .lvc .lvbars { display: flex; align-items: flex-end; gap: 2px; height: 96px; padding: 0 0 2px; border-bottom: 1px solid var(--line); }
.tomo .lvc .lvb { flex: 1 1 0; min-width: 3px; max-width: 34px; padding: 0; border: 0; border-radius: 2px 2px 0 0; background: color-mix(in srgb, var(--data) 55%, transparent); cursor: pointer; position: relative; }
.tomo .lvc .lvb:hover { background: var(--data); }
.tomo .lvc .lvb.new { background: var(--you); }
.tomo .lvc .lvb.run { background: repeating-linear-gradient(135deg, var(--you) 0 3px, transparent 3px 6px); opacity: .8; cursor: default; }
.tomo .lvc .lvb.pend { background: transparent; box-shadow: inset 0 0 0 1px var(--line); cursor: default; }
.tomo .lvc .lvb.skip { background: transparent; cursor: default; }
.tomo .lvc .lvb.on { outline: 2px solid var(--ink); outline-offset: 1px; z-index: 1; }
.tomo .lvc .lvnames { display: flex; gap: 2px; margin-top: 3px; }
.tomo .lvc .lvnames span { flex: 1 1 0; min-width: 3px; max-width: 34px; overflow: hidden; white-space: nowrap; text-align: center; font-size: 10px; color: var(--ink3); }
.tomo .lvc .lvtip { font-size: 12px; color: var(--ink2); min-height: 1.4em; margin-top: 5px; font-variant-numeric: tabular-nums; }
.tomo .tbars:has(> div:empty + div:empty) { display: none; }
.tomo .sgbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 8px 12px; border: 1px solid var(--serious); background: color-mix(in srgb, var(--serious) 12%, transparent); border-radius: var(--r-card, 10px); font-size: 12.5px; line-height: 1.45; }
.tomo .sgbar > span:first-child, .tomo .exbar > span:first-child { min-width: 0; flex: 1 1 24rem; overflow-wrap: anywhere; }
.tomo .sgbar a { color: inherit; font-weight: 600; }
.tomo .tsugw { margin-top: 8px; padding: 6px 8px; border-left: 3px solid var(--serious); background: color-mix(in srgb, var(--serious) 10%, transparent); font-size: 12px; line-height: 1.4; border-radius: 4px; }
.tomo .tside .panel h3 .muted { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; }
.tomo .exbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 8px 12px; border: 1px solid var(--you); background: var(--you-dim); border-radius: var(--r-card, 10px); font-size: 12.5px; }
.tomo .ortho { position: relative; width: 100%; height: calc(var(--hero-h, 600px) - 8px); min-height: 320px; }
.tomo .ortho .ov { position: absolute; background: #000; outline: 1px solid #222; overflow: hidden; cursor: crosshair; touch-action: none; }
.tomo .ortho .ov canvas { position: absolute; inset: 0; width: 100%; height: 100%; }
.tomo .ortho .ov .lab { position: absolute; left: 6px; top: 4px; font-size: 11.5px; color: #ddd; text-shadow: 0 0 3px #000; pointer-events: none; }
.tomo .ortho .ov canvas.tins { inset: auto; right: 8px; bottom: 26px; width: 150px; height: 150px; pointer-events: none; }
.tomo .ortho .info { position: absolute; right: 8px; bottom: 6px; font-size: 11.5px; color: #ccc; text-shadow: 0 0 3px #000; pointer-events: none; text-align: right; }
.tomo .v3wrap { position: relative; width: 100%; height: calc(var(--hero-h, 600px) - 8px); min-height: 320px; }
.tomo .v3wrap canvas { position: absolute; inset: 0; width: 100%; height: 100%; }
.tomo .v3wrap .ovl { pointer-events: none; }
.tomo .hint { position: absolute; left: 8px; bottom: 6px; font-size: 11.5px; color: #bbb; pointer-events: none; text-shadow: 0 0 3px #000; z-index: 4; background: rgba(0, 0, 0, .55); padding: 1px 6px; border-radius: 4px; }   /* above the oblique plane's canvas (it hid behind it) */
.tomo .hint:empty { display: none; }
.tomo #tihint { left: auto; right: 8px; max-width: 60%; text-align: right; }   /* the scale bar has the lower left corner */
.tomo .ptcl img { width: 100%; display: block; border-radius: 4px; background: #000; margin-top: 6px; }
.tomo .ramp { height: 8px; border-radius: 4px; margin: 4px 0 2px; }
.tomo .counts { display: grid; grid-template-columns: repeat(auto-fill, minmax(7.5rem, 1fr)); gap: 4px; }
.tomo .counts button { text-align: left; padding: 4px 8px; font-size: 12px; background: var(--well); border: 1px solid var(--line); border-radius: 6px; color: var(--ink2); }
.tomo .counts button.on { border-color: var(--data); color: var(--ink); }
.tomo .counts button b { display: block; color: var(--ink); font-weight: 600; font-variant-numeric: tabular-nums; }
.tomo .note { font-size: 12px; color: var(--ink3); line-height: 1.4; margin: 6px 0 0; }
.tomo .mapslot { min-width: 0; }
.tomo [hidden] { display: none !important; }
.tomo .tplot > .js-plotly-plot, .tomo .tplot .plot-container { height: 100% !important; }
.tomo .tcards { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 22rem), 1fr)); gap: var(--gap, 12px); }
.tomo .tcards:empty { display: none; }
.tomo .tcards .tplot { height: clamp(170px, calc(var(--hero-h, 600px) * .28), 240px); }
.tomo .pgalw { display: flex; align-items: center; justify-content: center; min-height: calc(var(--hero-h, 600px) - 58px); }
.tomo .pgalw img { max-width: 100%; max-height: calc(var(--hero-h, 600px) - 64px); display: block; }
.tomo .pgalw img.fit { width: 100%; max-width: none; object-fit: contain; }   /* fitView: the gallery as large as the room it has */
`;
    document.head.appendChild(el);
  }

  // ------------------------------------------------------------------ small helpers
  const VIRIDIS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
  function ramp(t) {
    t = Math.min(1, Math.max(0, t)); const x = t * (VIRIDIS.length - 1), i = Math.min(VIRIDIS.length - 2, Math.floor(x)), f = x - i;
    return VIRIDIS[i].map((c, k) => Math.round(c + f * (VIRIDIS[i + 1][k] - c)));
  }
  const CAT = ['#3CCFE0', '#F2B33D', '#E5484D', '#3FB37F', '#9D7AE5', '#EC835A', '#5B8DEF', '#D16BA5', '#8BC34A', '#C0A16B'];
  const hexrgb = h => { const n = parseInt(h.replace('#', ''), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
  function loadImg(url) {
    return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = () => rej(new Error('image failed: ' + url.split('?')[0])); im.src = url; });
  }
  // fit a canvas's backing store to its box (device pixels); returns [w, h] in CSS px
  function fitCanvas(c) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2), w = c.clientWidth, h = c.clientHeight;
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
    const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    return [w, h, g];
  }
  // an image drawn with the page's low-pass (Gaussian, half amplitude at lp Å) and contrast (0..100, 50 = as sent)
  function filterOf(sigmaPx, contrast) {
    const c = Math.pow(2, (contrast - 50) / 25);
    return `${sigmaPx > 0.3 ? `blur(${sigmaPx.toFixed(2)}px) ` : ''}contrast(${c.toFixed(3)})`;
  }

  // ------------------------------------------------------------------ the page
  // the job's figures the page draws itself (interactive): left out of Results, still under All figures
  const OWNFIGS = {TomoImport: /./, TomoMotionCtf: /(^|_)ctf_/, TomoAlign: /(^|_)align_/, TomoReconstruct: /(^|_)tomo_/, TomoPick: /(^|_)picks_/,
    TomoExtract: /(^|_)stacks/, TomoCtfRefine: /ctf_refine/, TomoPolish: /polish/, TomoRefine3D: /(^|_)(fsc|map_views(_masked)?)\./, TomoReconstructParticle: /(^|_)(fsc|map_views(_masked)?)\./};
  // the per-tilt numbers drawn as cards below a tilt series (each vs tilt angle, click a point for that tilt)
  const CARDS = {TomoImport: ['defocus', 'ctf_fit_res_a', 'x_shift_a', 'y_shift_a'], TomoMotionCtf: ['defocus', 'astigmatism', 'ctf_fit_res_a', 'drift_a', 'ctf_score'],
    TomoAlign: ['jump_a', 'step_a', 'resid_a', 'last_move_a', 'x_shift_a', 'y_shift_a', 'z_rot', 'tilt_offset'], TomoReconstruct: ['defocus', 'x_shift_a', 'y_shift_a'],
    TomoCtfRefine: ['ctf_refine_delta_a', 'defocus', 'ctf_refine_astig_a', 'ctf_scale', 'ctf_bfactor', 'ctf_refine_gain'],
    TomoPolish: ['polish_shift_a', 'polish_dx_a', 'polish_dy_a', 'polish_warp_a', 'x_shift_a', 'y_shift_a'],
    TomoPick: ['defocus', 'x_shift_a'], TomoExtract: ['defocus', 'ctf_scale', 'polish_shift_a'], TomoRefine3D: ['defocus', 'x_shift_a', 'y_shift_a', 'ctf_scale'],
    TomoReconstructParticle: ['defocus', 'x_shift_a', 'y_shift_a', 'ctf_scale']};

  // ------------------------------------------------------------------ the page
  const dur = sec => sec < 90 ? `${Math.round(sec)} s` : sec < 5400 ? `${Math.round(sec / 60)} min` : `${(sec / 3600).toFixed(1)} h`;

  // the live card of a running TomoPick / TomoExtract (overview.live_series): one bar per tilt series in the job's order,
  // height = picks (particles) kept, the newest finished amber, the running ones hatched, waiting ones outlined;
  // hover = its numbers (candidates, cut-off, score sd, time), click = that series
  function liveCard(el, ls, type, series, cur, go) {
    const word = type === 'TomoPick' ? 'picks' : 'particles';
    const newest = ls.order && ls.order.length ? ls.order[ls.order.length - 1] : null;
    const val = r => r ? +(r.picks ?? r.particles ?? 0) : 0;
    const hi = Math.max(1, ...ls.rows.map(val));
    const tsOf = {}; series.forEach(s => { tsOf[s.name] = s.ts; });
    const tip = i => {
      const n = ls.names[i], r = ls.rows[i], stt = ls.state[i];
      if (stt !== 'done' || !r) return `${n}: ${stt === 'running' ? 'running now' : stt === 'skipped' ? 'left out (no tomogram)' : 'waiting'}`;
      const ss = r.score_stats || {};
      const parts = type === 'TomoPick'
        ? [`${val(r).toLocaleString()} picks of ${(+r.candidates || 0).toLocaleString()} candidates`,
          r.threshold != null ? `cut-off ${num(r.threshold, 3)}` : '', ss.sigma != null ? `score sd ${num(ss.sigma, 4)}` : '',
          ss.cutoff != null && r.threshold != null && Math.abs(ss.cutoff - r.threshold) > 1e-3 * Math.max(1, Math.abs(ss.cutoff)) ? `erfc cut-off ${num(ss.cutoff, 3)}` : '',
          r.spheres != null ? `${r.spheres} spheres` : '']
        : [`${val(r).toLocaleString()} particles of ${(+r.picks || 0).toLocaleString()} picks`, r.removed ? `${r.removed} at the edge` : '',
          r.frames_mean != null ? `${num(r.frames_mean, 1)} tilts each` : ''];
      return `${n}${n === newest ? ' (newest)' : ''}: ${parts.filter(Boolean).join(' · ')}${r.seconds != null ? ` · ${dur(+r.seconds)}` : ''}`;
    };
    const rate = ls.done && ls.elapsed_s ? ls.elapsed_s / ls.done : null;
    el.innerHTML = `<h3>${type === 'TomoPick' ? 'Picks per tomogram so far' : 'Particles per tilt series so far'}<span class="muted">${esc(word)} kept; amber: the newest, hatched: running now</span></h3>
      <div class="lvnums"><span><b>${ls.done}</b> of ${ls.total} ${type === 'TomoPick' ? 'tomograms' : 'tilt series'} done</span>
        <span><b>${ls.picks.toLocaleString()}</b> ${word}${type === 'TomoPick' && ls.candidates ? ` of ${ls.candidates.toLocaleString()} candidates` : ''}</span>
        ${ls.done ? `<span><b>${Math.round(ls.picks / ls.done).toLocaleString()}</b> per ${type === 'TomoPick' ? 'tomogram' : 'series'}</span>` : ''}
        ${rate ? `<span><b>${dur(rate)}</b> each (wall clock)</span>` : ''}
        ${ls.left ? (ls.left_s != null ? `<span>about <b>${dur(ls.left_s)}</b> left</span>` : '<span>time left: after the first one</span>') : ''}</div>
      <div class="lvbars" role="list">${ls.names.map((n, i) => {
        const stt = ls.state[i], r = ls.rows[i], t = tsOf[n];
        const cls = stt === 'done' ? (n === newest ? 'new' : '') : stt === 'running' ? 'run' : stt === 'skipped' ? 'skip' : 'pend';
        const h = stt === 'done' ? Math.max(3, 92 * val(r) / hi) : stt === 'running' ? 92 : 3;
        return `<button class="lvb ${cls}${t === cur ? ' on' : ''}" role="listitem" data-i="${i}" ${stt === 'done' && t != null ? '' : 'tabindex="-1"'} style="height:${h.toFixed(1)}px" aria-label="${esc(tip(i))}"></button>`;
      }).join('')}</div>
      ${ls.names.length <= 24 ? `<div class="lvnames" aria-hidden="true">${ls.names.map(n => `<span title="${esc(n)}">${esc(n.replace(/^TS_?/, ''))}</span>`).join('')}</div>` : ''}
      <div class="lvtip" id="lvtip">${esc(newest ? tip(ls.names.indexOf(newest)) : 'no tomogram done yet: the first one\'s picks appear here')}</div>`;
    const tipEl = el.querySelector('#lvtip'), dflt = tipEl.textContent;
    el.querySelectorAll('.lvb').forEach(b => {
      const i = +b.dataset.i;
      b.onmouseenter = b.onfocus = () => { tipEl.textContent = tip(i); };
      b.onmouseleave = b.onblur = () => { tipEl.textContent = dflt; };
      b.onclick = () => { const t = tsOf[ls.names[i]]; if (ls.state[i] === 'done' && t != null) go(t); };
    });
  }

  // a running job's key numbers (kpisLive): type, its series (overview.series), overview.live_series (TomoPick /
  // TomoExtract) or null. Values are HTML (dash.js kpiCells): a series name is escaped (one named <img ...> ran script)
  function liveKpis(type, series, ls) {
    if (ls) {
      const now = series.filter(s => s.state === 'running').map(s => s.name);
      const k = [{v: `${ls.done} / ${ls.total}`, c: type === 'TomoPick' ? 'tomograms picked' : 'tilt series extracted', lead: true},
        {v: (+ls.picks || 0).toLocaleString(), c: type === 'TomoPick' ? 'picks so far' : 'particles so far'}];
      if (ls.left_s != null && ls.left) k.push({v: dur(ls.left_s), c: 'time left (rate so far)'});
      if (now.length) k.push({v: esc(now.length > 1 ? `${now[0]} +${now.length - 1}` : now[0]), c: 'working on'});
      return k;
    }
    const done = series.filter(s => s.state === 'done').length, now = series.find(s => s.state === 'running');
    const made = series.reduce((a, s) => a + (s.state === 'done' ? s.tilts : s.state === 'running' ? s.done : 0), 0), all = series.reduce((a, s) => a + s.tilts, 0);
    const k = [{v: `${done} / ${series.length}`, c: type === 'TomoReconstruct' ? 'tomograms made' : type === 'TomoAlign' ? 'tilt series aligned' : 'tilt series done', lead: true}];
    if (type === 'TomoMotionCtf') k.push({v: `${made.toLocaleString()} / ${all.toLocaleString()}`, c: 'tilt images made'});
    if (now) k.push({v: esc(now.name), c: 'working on'});
    return k;
  }

  async function mount(st, ctx) {
    injectCss();
    const j = ctx.job, api = ctx.api, alive = ctx.alive || (() => document.contains(st));
    const re = OWNFIGS[j.type];                    // (set before the first await: the Results grid reads it next)
    if (re) j._heroFigs = (j.files || []).filter(f => /\.png$/.test(f.path) && re.test(f.path.split('/').pop().replace(/^j\d+_/, ''))).map(f => f.path);
    const q = (p, o = {}) => `/api/project/tomo/${p}?` + new URLSearchParams(Object.assign({job: j.name}, o)).toString();
    const url = (p, o) => ctx.withProject ? ctx.withProject(q(p, o)) : q(p, o);
    const running = j.status === 'running' && LIVE.includes(j.type);
    const rs = running && ctx.runStrip ? ctx.runStrip() : null;     // dash.js runStrip: progress.json's stages and time left
    const memo = MEMO[j.name] = MEMO[j.name] || {cur: {}};
    st.className = 'stage';
    if (!memo.drawn) st.innerHTML = window.skeleton ? skeleton('Loading') : '<div class="launch">loading…</div>';     // (drawn before: no flash of it)
    let ov;
    try { ov = await api(q('overview')); } catch (e) {
      // the tilt series could not be read: the error, and a refinement's map all the same (dash's map page)
      st.innerHTML = `<div class="warn err">The tilt series of this job could not be read (${esc(e.message)}): its tomogram, particle and tilt views are not available.</div>`;
      if (!running && MAPS.includes(j.type) && ctx.mapPage) { const el = document.createElement('div'); el.className = 'mapslot'; st.appendChild(el); ctx.mapPage(el); }
      return;
    }
    if (!alive()) return;
    memo.drawn = true;
    const live = () => running && !!ov.live;
    const S = () => ov.series;
    const stateText = s => !live() || !s.state || s.state === 'done' ? '' : s.state === 'pending' ? ' · waiting'
      : s.state === 'skipped' ? ' · left out' : j.type === 'TomoMotionCtf' ? ` · running, ${s.done} of ${s.tilts} tilts` : ' · running now';
    // a series TomoAlign could not align (or rejected: too many tilts that do not follow), or one left out by hand
    const failText = s => s.alignment && s.alignment.failed ? (s.alignment.excluded ? ' · left out' : ' · not aligned') : '';
    const optText = s => `${esc(s.name)} · ${s.enabled}${s.enabled !== s.tilts ? '/' + s.tilts : ''} tilts${s.picks ? ` · ${s.picks[0].toLocaleString()} ${ov.pick_kind === 'picks' ? 'picks' : 'particles'}` : ''}${failText(s)}${stateText(s)}`;
    // the series a running job's page opens on: the one it works on when it has made a tilt, else the last done
    const liveTs = () => {
      const ls = ov.live_series;
      if (ls && ls.order && ls.order.length) {                // (picks / particles: the newest series finished)
        const k = S().findIndex(s => s.name === ls.order[ls.order.length - 1]);
        if (k >= 0) return k;
      }
      const r = S().findIndex(s => s.state === 'running' && (s.micrographs || s.tomogram));
      if (r >= 0) return r;
      const d = S().map(s => s.state).lastIndexOf('done');
      return Math.max(0, d >= 0 ? d : S().findIndex(s => s.state === 'running'));
    };
    let view = memo.view, ts = memo.ts, dispose = null, timer = null, lastRev = ov.live ? ov.live.rev : null, lastProg = null;
    // (a running job follows the series it works on until one is chosen in the list)
    if (ts == null) { const k = store('ts-' + j.name); ts = live() && !memo.picked ? liveTs() : k != null ? +k : 0; }
    let tsel = null, views = [];
    const build = async () => {
      if (dispose) { try { dispose(); } catch (e) {} dispose = null; }
      const hasTomo = S().some(s => s.tomogram), hasImg = S().some(s => s.micrographs);
      views = [];
      if (MAPS.includes(j.type) && ctx.mapPage) views.push(['map', 'Map']);
      if (hasTomo) views.push(['tomo', ov.picks ? (ov.pick_kind === 'picks' ? 'Tomogram and picks' : 'Particles in the tomograms') : 'Tomogram']);
      if (['TomoExtract', 'TomoRefine3D', 'TomoReconstructParticle'].includes(j.type) && !(live() && j.type === 'TomoExtract')) views.push(['ptcl', 'Particle images']);
      views.push(['tilts', hasImg || (live() && j.type === 'TomoMotionCtf') ? 'Tilt series' : 'Per tilt']);
      const pref = {Denoise: 'tomo', TomoDewedge: 'tomo', TomoReconstruct: 'tomo', TomoPick: 'tomo', TomoHandPick: 'tomo', MembraneSegment: 'tomo', TomoExtract: 'ptcl', TomoImport: 'tilts', TomoMotionCtf: 'tilts', TomoAlign: 'tilts', TomoCtfRefine: 'tilts', TomoPolish: 'tilts'}[j.type];
      const kept = store('view-' + j.type);
      if (!views.find(([k]) => k === view)) view = views.find(([k]) => k === kept) ? kept : views.find(([k]) => k === pref) ? pref : views[0][0];
      ts = Math.min(S().length - 1, Math.max(0, ts));
      const route = j.type === 'TomoImport' ? (S().every(x => x.aligned && x.micrographs)
        ? 'already processed tilt series (images, CTF and alignment came along): no motion correction or alignment needed. Next: Reconstruct tomograms - picking works on tomograms'
        : S().every(x => x.micrographs) ? 'tilt images without an alignment: Align tilt series next, then Reconstruct tomograms'
          : 'tilt movies: Tilt motion correction & CTF next, then Align tilt series and Reconstruct tomograms') : '';
      const noTomo = ['TomoPick', 'TomoExtract', 'TomoRefine3D', 'TomoReconstructParticle'].includes(j.type) && !hasTomo
        ? 'No tomogram of these tilt series in the project yet: a Reconstruct tomograms job (from the aligned tilt series) makes one, and its slices show here with these particles.' : '';
      const liveNote = live() ? (PERSERIES.includes(j.type) ? `Running: the ${j.type === 'TomoPick' ? 'picks' : 'particles'} of each tomogram as it is done, drawn in the tomogram below; more as they come (the run log: Log below).`
        : `Running: the tilt series ${j.type === 'TomoReconstruct' ? 'reconstructed' : j.type === 'TomoAlign' ? 'aligned' : 'processed'} so far, more as they come (the run log: Log below).`) : '';
      st.innerHTML = `<div class="tomo">${rs ? rs.html : ''}
        ${route || noTomo || liveNote ? `<div class="tbar"><span class="muted">${esc(route || noTomo || liveNote)}</span></div>` : ''}
        <div class="tbar">${views.length > 1 ? `<span class="seg" role="tablist" aria-label="view">${views.map(([k, l]) => `<button role="tab" data-v="${k}">${esc(l)}</button>`).join('')}</span>` : ''}
          ${S().length ? `<label id="tsl">Tilt series <select id="tsel" aria-labelledby="tsl">${S().map(s => `<option value="${s.ts}">${optText(s)}</option>`).join('')}</select></label>` : ''}
          <span class="grow"></span><span class="muted" id="tsnote"></span></div>
        ${live() && ov.live_series ? '<div class="panel lvc" id="tlive"></div>' : ''}
        <div id="tview"></div></div>`;
      if (rs) { rs.wire(); if (lastProg) rs.progress(lastProg); rs.elapsed(); }
      tsel = st.querySelector('#tsel');
      if (tsel) { tsel.value = ts; tsel.onchange = () => { ts = +tsel.value; memo.ts = ts; memo.picked = true; store('ts-' + j.name, ts); show(); }; }
      st.querySelectorAll('.tbar .seg button').forEach(b => b.onclick = () => { view = b.dataset.v; memo.view = view; store('view-' + j.type, view); show(); });
      kpisLive();
      drawLive();
      await show();
    };
    // a running TomoPick / TomoExtract: picks (particles) per tomogram so far, the newest highlighted; click = go there
    const drawLive = () => {
      const el = st.querySelector('#tlive'), ls = ov.live_series;
      if (!el || !ls) return;
      liveCard(el, ls, j.type, S(), ts, t => st._tomoGo(view === 'ptcl' ? 'tomo' : view === 'tilts' && S()[t] && S()[t].tomogram ? 'tomo' : view, t));
    };
    // a running job's key numbers (the finished job's come from its summary: kpis)
    const kpisLive = () => {
      if (!live() || !ctx.setKpis) return;
      ctx.setKpis(liveKpis(j.type, S(), ov.live_series));
    };
    const placeholder = (s, what) => `<div class="panel"><div class="muted" style="padding:18px 6px;line-height:1.5">${esc(s.name)} is ${s.state === 'pending' ? 'waiting' : 'being processed now'}
      (tilt series ${s.ts + 1} of ${S().length}, ${s.tilts} tilts): ${esc(what)} appear${/s$/.test(what) ? '' : 's'} here when ${s.state === 'pending' ? 'the job reaches it' : 'it is done'}.
      ${S().some(x => x.state === 'done') ? 'The tilt series done so far are in the list above.' : ''}</div></div>`;
    const show = async (keep = false) => {
      if (dispose) { try { dispose(); } catch (e) {} dispose = null; }
      st.querySelectorAll('.tbar .seg button').forEach(b => { b.classList.toggle('on', b.dataset.v === view); b.setAttribute('aria-selected', b.dataset.v === view); });
      if (tsel) tsel.parentElement.style.display = view === 'map' ? 'none' : '';
      const host = st.querySelector('#tview');
      const gen = host._gen = (host._gen || 0) + 1;   // a newer show() owns the host: an older view still loading stops
      if (!keep) host.innerHTML = '';
      const s = S()[ts];
      if (!s) { host.innerHTML = `<div class="panel"><div class="muted" style="padding:18px 6px">${running ? 'The job has not written its first tilt series yet: they appear here as it makes them.' : 'No tilt series.'}</div></div>`; return; }
      st.querySelector('#tsnote').textContent = view === 'map' ? '' : [s.enabled < s.tilts ? `${s.tilts - s.enabled} of ${s.tilts} tilts left out` : '',
        s.tilt_range ? `${Math.round(s.tilt_range[0])}…${Math.round(s.tilt_range[1])}°` : '',
        s.apix ? `${(+s.apix).toFixed(2)} Å/px` : '', s.alignment ? `axis ${(+s.alignment.psi).toFixed(2)}°, ${alignFit(s.alignment)}` : ''].filter(Boolean).join(' · ');
      if (live() && s.state !== 'done') {             // a series the running job has not made yet
        if (view === 'tilts' && !s.micrographs && j.type === 'TomoMotionCtf') { host.innerHTML = placeholder(s, 'its tilt images, power spectra and CTF fits'); return; }
        if (view === 'tomo' && !s.tomogram) { host.innerHTML = placeholder(s, 'its tomogram'); return; }
      }
      try {
        if (view === 'map') { const el = document.createElement('div'); el.className = 'mapslot'; host.innerHTML = ''; host.appendChild(el); fitView(); ctx.mapPage(el); return; }
        const d = view === 'tilts' ? await tiltView(host, ctx, ov, ts, url, q, memo) : view === 'ptcl' ? await ptclView(host, ctx, ov, ts, url, q)
          : await tomoView(host, ctx, ov, ts, url, q);
        if (host._gen === gen) dispose = d; else if (typeof d === 'function') { try { d(); } catch (e) {} }
      } catch (e) { if (host._gen === gen) host.innerHTML = `<div class="warn err">${esc(e.message)}</div>`; }
    };
    // a running job: its live file's rev polled (a stat on the server); a new one -> the overview again, the open
    // series redrawn (in place while its tilts come) only when it changed, the whole page when the views change
    const liveUpdate = async () => {
      let nv;
      try { nv = await api(q('overview')); } catch (e) { return; }
      if (!alive()) return;
      const sig = o => JSON.stringify([o.series.length, o.series.some(s => s.tomogram), o.series.some(s => s.micrographs), Object.keys(o.columns || {}).sort()]);
      const before = JSON.stringify(S()[ts] || null), structural = sig(nv) !== sig(ov);
      Object.keys(nv).forEach(k => { ov[k] = nv[k]; });        // (ov's own state - marks - stays)
      const follow = !memo.picked && live() && liveTs() !== ts;  // the next series started: the page goes with it
      if (follow) { ts = liveTs(); memo.ts = ts; }
      if (structural) return build();
      if (tsel) { S().forEach(s => { const o = tsel.querySelector(`option[value="${s.ts}"]`); if (o) o.innerHTML = optText(s); }); tsel.value = ts; }
      kpisLive();
      drawLive();
      if (follow) return show();
      if (JSON.stringify(S()[ts] || null) === before) return;
      if (dispose && dispose.update && view === 'tilts' && await dispose.update()) return;
      await show(true);
    };
    // the picture (tilt image, slices, 3D, particle images) is as tall as the window below what stands above it on
    // this page (the route line, checks, the broken-tilt bar, the control bar: they vary), and the side column beside
    // it scrolls on its own - with one height for every view the 1920 x 1080 tilt image ran ~200 px below the window
    // and the side column's cards (CTF, the per-tilt plots) far below it
    const fitView = () => {
      const host = st.querySelector('#tview'), m = document.querySelector('#main');
      if (!host || !m || !document.contains(host)) return;
      const hero = parseFloat(getComputedStyle(m).getPropertyValue('--hero-h')) || 600, top0 = st.getBoundingClientRect().top;
      const room = (el, min) => Math.max(min, Math.round(hero - (el.getBoundingClientRect().top - top0) - 10));
      const set = (el, k, v) => { if (Math.abs((parseFloat(el.style[k]) || 0) - v) > 1) el.style[k] = v + 'px'; };
      host.querySelectorAll('.tilthost, .ortho, .v3wrap, #tbig').forEach(el => set(el, 'height', room(el, el.id === 'tbig' ? 220 : 280)));
      // the Map view: dash's map page sizes itself by --hero-h, the room below #stage's top - here it starts below the
      // view switch (and a running job's bars), so it gets the room below its own top (the colour map's menu under
      // the map views ended 20 - 40 px below a 1920 x 1080 window)
      host.querySelectorAll(':scope > .mapslot').forEach(el => {
        const h = Math.max(360, Math.round(hero - (el.getBoundingClientRect().top - top0)));
        if (Math.abs((parseFloat(el.style.getPropertyValue('--hero-h')) || 0) - h) > 1) el.style.setProperty('--hero-h', h + 'px');
      });
      host.querySelectorAll('.pgalw').forEach(el => { const h = room(el, 260); set(el, 'minHeight', h); const im = el.querySelector('img'); if (im) { im.classList.add('fit'); im.style.maxHeight = ''; set(im, 'height', h - 6); } });
      host.querySelectorAll('.thero').forEach(g => {
        const side = g.querySelector(':scope > .tside'); if (!side) return;
        const beside = getComputedStyle(g).gridTemplateColumns.trim().split(/\s+/).length > 1;
        if (beside) { set(side, 'maxHeight', room(side, 320)); side.style.overflowY = 'auto'; }
        else { side.style.maxHeight = ''; side.style.overflowY = ''; }
      });
    };
    const fitRO = new ResizeObserver(() => requestAnimationFrame(fitView));
    fitRO.observe(st);
    const onWin = () => setTimeout(fitView, 160);       // (after dash.js fitHero's 120 ms)
    window.addEventListener('resize', onWin);
    const obs = new MutationObserver(() => { if (!document.contains(st)) { obs.disconnect(); fitRO.disconnect(); window.removeEventListener('resize', onWin); clearTimeout(timer); if (dispose) try { dispose(); } catch (e) {} } });
    obs.observe(document.body, {childList: true, subtree: true});
    st._tomoGo = (v, t) => { if (t != null) { ts = t; memo.ts = t; memo.picked = true; if (tsel) tsel.value = t; store('ts-' + j.name, ts); } view = v; memo.view = v; show(); };
    if (running) {
      let n = 0;
      const tick = async () => {
        clearTimeout(timer);
        if (!alive()) return;
        if (!(ctx.tabHidden && ctx.tabHidden())) {            // (a hidden tab asks again once it shows)
          if (rs) rs.elapsed();
          try {
            if (n++ % 2 === 0) {                              // every ~6 s: the progress and the job's state
              const jj = await api('/api/project/job?job=' + encodeURIComponent(j.name));
              if (!alive()) return;
              if (rs) { rs.now(jj.now); if (jj.progress) { lastProg = jj.progress; rs.progress(jj.progress); } }
              if (jj.status !== 'running') { memo.ts = ts; memo.view = view; if (ctx.reload) return ctx.reload(); return; }
            }
            const lv = await api(q('live'));
            if (alive() && lv.rev !== lastRev) { lastRev = lv.rev; await liveUpdate(); }
          } catch (e) { /* the next tick tries again */ }
        }
        if (alive()) timer = setTimeout(tick, 3000);
      };
      await build();
      tick();
      return;
    }
    await build();
  }

  // a small plot of one per-tilt number vs tilt angle (and its value before a correction): click a point -> onPick(i)
  async function tiltPlot(box, ctx, tilt, ys, before, cur, off, ytitle, onPick) {
    const P = await CelerisPlots.plotly();
    if (!document.contains(box)) return;
    const T = ctx.theme(), css = ctx.css, idx = tilt.map((_, i) => i);
    // the axis says 'µm' or 'Pre-exposure (e/Å²)': the hover names the value and its unit
    const m = /^(.*?)\s*\(([^()]*)\)$/.exec(ytitle || ''), short = (ytitle || '').length < 6, what = m ? m[1] + ' ' : short ? '' : ytitle + ' ', unit = m ? ' ' + m[2] : short && ytitle ? ' ' + ytitle : '';
    const colr = idx.map(i => off(i) ? css('--ink3') : i === cur ? css('--you') : css('--s1'));
    const tr = [{x: tilt, y: ys, mode: 'markers', type: 'scatter', name: 'this job', customdata: idx, marker: {color: colr, size: idx.map(i => i === cur ? 11 : 7)}, hovertemplate: `tilt %{x:.1f}°<br>${what}%{y:.4g}${unit}<extra></extra>`}];
    if (before && before.some(v => v != null) && before.some((v, i) => v !== ys[i]))
      tr.unshift({x: tilt, y: before, mode: 'markers', type: 'scatter', name: 'before', customdata: idx, marker: {color: 'rgba(0,0,0,0)', size: 7, line: {width: 1, color: css('--ink3')}}, hovertemplate: `tilt %{x:.1f}°<br>before: ${what}%{y:.4g}${unit}<extra></extra>`});
    await P.react(box, tr, ctx.plotLayout(T, '', {height: box.clientHeight || 220, margin: {l: 50, r: 10, t: 6, b: 34}, showlegend: tr.length > 1, xaxis: {title: {text: 'tilt angle (°)'}, zeroline: false},
      yaxis: {title: {text: ytitle}}}), {displayModeBar: false, responsive: true});
    box._pick = onPick;
    if (!box._wired) { box._wired = true; box.on('plotly_click', e => { const p = e.points && e.points[0]; if (p && p.customdata != null) box._pick(p.customdata); }); }
  }

  // the alignment engines a TomoAlign job compared (tomo_engines.referee): one row each, the chosen one first
  function engines(s) {
    const a = s.alignment || {}, eng = a.engines;
    if (!eng || typeof eng !== 'object' || !Object.keys(eng).length) return '';
    const rows = Object.entries(eng).sort((x, y) => (x[0] === a.engine ? -1 : y[0] === a.engine ? 1 : (y[1].holdout ?? -1) - (x[1].holdout ?? -1)));
    const tip = 'feature hold-out: every tilt predicted at compact features from the reconstruction of all the others (correlation 80-40 Å; higher is better), ± its error from two halves of the features; offsets: how far the tilts sit from where the others put the features; common line: the profiles along the tilt axis agree; halves: two random halves of the landmarks adjusted alone, rms apart';
    return `<div class="panel"><h3>Alignment engines <span class="muted" title="${esc(tip)}">chosen: ${esc(a.engine || '')}</span></h3>
      <table class="tn"><thead><tr><th>engine</th><th title="${esc(tip)}">hold-out</th><th>offsets (Å)</th><th>common line</th><th>halves (Å)</th><th>time</th></tr></thead><tbody>
      ${rows.map(([k, v]) => `<tr${k === a.engine ? ' style="font-weight:600"' : ''}><td>${esc(k)}</td><td>${num(v.holdout, 3)}${v.holdout_se != null ? ' ± ' + num(v.holdout_se, 3) : ''}</td><td>${num(v.holdout_offset_rms_a, 1)}</td><td>${num(v.axial, 3)}</td><td>${num(v.halves_rms_a, 1)}</td><td>${num(v.seconds, 0)} s</td></tr>`).join('')}
      </tbody></table>${a.poorly_determined ? '<div class="warn" style="margin-top:6px">The chosen alignment is poorly determined (its landmark halves disagree): check the tomogram.</div>' : ''}</div>`;
  }

  // ------------------------------------------------------------------ the tilt series
  async function tiltView(host, ctx, ov, ts, url, q, memo = {cur: {}}) {
    const j = ctx.job, api = ctx.api, s = ov.series[ts];
    if (!host.children.length && !memo.tilts) host.innerHTML = '<div class="launch">loading the tilts…</div>';     // (a redraw: the last one stays until this is ready)
    memo.tilts = true;
    const [d, lm, gm] = await Promise.all([api(q('tilts', {ts})), s.landmarks ? api(q('landmarks', {ts})).catch(() => null) : Promise.resolve(null),
      s.gold && s.gold.erase && s.gold.marks ? api(q('gold', {ts})).catch(() => null) : Promise.resolve(null)]);
    const n = d.rows.length, C = d.columns, B = d.base || null;
    const tilt = C.tilt_deg;
    let order = store('order') === 'acq' ? 'acq' : 'angle';   // by angle unless chosen: acquisition order (dose-symmetric) jumps from side to side
    const seq = () => order === 'angle' ? [...Array(n).keys()].sort((a, b) => tilt[a] - tilt[b]) : [...Array(n).keys()];
    // a running job (tomo_live): tilts not made yet are pending; the newest made one (acquisition order) is followed
    const pend = i => !!(d.pending && d.pending[i]);
    const newest = () => { let k = -1; for (let i = 0; i < n; i++) if (!pend(i)) k = i; return k; };
    const lowest = () => tilt.reduce((bi, v, i) => (pend(bi) && !pend(i)) || (pend(bi) === pend(i) && Math.abs(v) < Math.abs(tilt[bi])) ? i : bi, 0);
    const keptRow = memo.cur[ts] != null ? d.rows.indexOf(memo.cur[ts]) : -1;
    const making = () => d.state === 'running' && (d.pending || []).some(Boolean);      // (TomoMotionCtf: its tilts one by one)
    let cur = keptRow >= 0 ? keptRow : making() && newest() >= 0 ? newest() : lowest();   // where it was, else the newest made / the lowest tilt
    let lp = +(store('lp') ?? 20), contrast = +(store('contrast') ?? 50), showLm = store('lm') !== '0' && !!lm, showGold = store('gold') !== '0' && !!gm, showCorr = store('corr') !== '0';
    // aligned: each tilt turned to put the tilt axis vertical and its shift taken out (an aligned stack), on by default
    let showAl = !!s.aligned && store('aligned') !== '0';
    const hasCorr = !!(d.warp || C.polish_dx_a);
    // tilts marked to remove: kept per page (ov) across the series, as {series name: Set(ZValue)}, starting from what
    // the removal job (ov.removal: the alignment, or the import, made again without them) leaves out now; Undo steps
    // back through the changes; Remove opens that job's form with them as its `exclude`
    const R = ov.removal || null;
    if (!ov._marks) {
      ov._marks = {}; ov._init = new Set(R ? R.exclude : []); ov._hist = []; ov._lab = {}; ov._sugHidden = {};
      ov._init.forEach(k => { const c = k.lastIndexOf(':'); (ov._marks[k.slice(0, c)] = ov._marks[k.slice(0, c)] || new Set()).add(k.slice(c + 1)); });
      // whole series to leave out (exclude_series of a new alignment): a Set of names, from what it leaves out now
      ov._sinit = new Set(R && R.series_ok ? R.exclude_series : []); ov._smarks = new Set(ov._sinit);
    }
    const serOk = !!(R && R.series_ok);
    const toggleSeries = () => { const before = snap(); ov._smarks.has(s.name) ? ov._smarks.delete(s.name) : ov._smarks.add(s.name); ov._hist.push(before); refresh(false); };
    const zs = i => String(d.z_value[i]), keyOf = i => `${s.name}:${zs(i)}`;
    ov._ang = ov._ang || {};
    d.rows.forEach((_, i) => { ov._lab[keyOf(i)] = `${tilt[i] >= 0 ? '+' : ''}${tilt[i].toFixed(0)}°`; ov._ang[keyOf(i)] = tilt[i]; });
    const mset = () => (ov._marks[s.name] = ov._marks[s.name] || new Set());
    const isM = i => mset().has(zs(i));
    const canMark = i => !!(R && d.removable && d.removable[i]);
    const markKeys = () => Object.entries(ov._marks).flatMap(([nm, v]) => [...v].map(z => `${nm}:${z}`));
    const snap = () => JSON.stringify([Object.entries(ov._marks).map(([nm, v]) => [nm, [...v].sort()]), [...(ov._smarks || [])].sort()]);
    const setMarks = (idx, on) => {
      const before = snap();
      idx.filter(canMark).forEach(i => on ? mset().add(zs(i)) : mset().delete(zs(i)));
      if (snap() !== before) { ov._hist.push(before); refresh(false); }
    };
    const undo = () => { const h = ov._hist.pop(); if (!h) return; const [m, sm] = JSON.parse(h); ov._marks = {}; m.forEach(([nm, v]) => { ov._marks[nm] = new Set(v); }); ov._smarks = new Set(sm); refresh(false); };
    let anchor = null;                             // the last tilt toggled: Shift-click marks the run from it
    const toggle = (i, shift) => {
      const on = !isM(i), sq = seq();
      if (shift && anchor != null && sq.includes(anchor)) { const a = sq.indexOf(anchor), b = sq.indexOf(i); setMarks(sq.slice(Math.min(a, b), Math.max(a, b) + 1), on); }
      else setMarks([i], on);
      anchor = i;
    };
    let sug = null;                                // the broken-tilt checks (tiltchecks): per tilt null or reasons
    const lab = k => (ov.columns[k] || [k, ''])[0], unit = k => { const u = (ov.columns[k] || [k, ''])[1]; return u === 'a' ? 'Å' : u; };
    const ytitle = k => `${lab(k)}${unit(k) ? ' (' + (k === 'defocus' ? 'µm' : unit(k)) + ')' : ''}`;
    // a per-tilt card's y axis: its unit only - the card's title names the number ("Jump out of line with the
    // neighbours (Å)" along a 130 px axis ran past both ends of the plot)
    const yunit = k => unit(k) ? (k === 'defocus' ? 'µm' : unit(k)) : '';
    const yvals = (k, src) => (src[k] || []).map(v => v == null ? null : k === 'defocus' ? v / 1e4 : v);
    const cards = (CARDS[j.type] || ['defocus']).filter(k => C[k] && C[k].some(v => v != null));
    const colNames = Object.keys(C).filter(k => k !== 'tilt_deg' && ov.columns[k]);
    let col = store('col-' + j.type);
    if (!colNames.includes(col)) col = cards[0] || colNames[0];
    const off = i => isM(i) || (!d.enabled[i] && !canMark(i));      // (a removed tilt unmarked comes back)
    const hasImg = d.image.some(Boolean);
    host.innerHTML = `<div class="tbars"><div id="tsug"></div><div id="texbar"></div></div><div class="thero">
      <div style="display:flex;flex-direction:column;gap:8px;min-width:0">
        ${hasImg ? `<div class="tmain"><div class="tilthost"><canvas id="tic" aria-label="tilt image"></canvas><canvas id="tio" aria-hidden="true"></canvas></div>
          <div class="hint" id="tihint"></div></div>` : `<div class="panel"><div class="muted" style="margin-bottom:6px">No tilt images in this job's tilt series (numbers only): the per-tilt numbers below.</div><div class="tplot" id="tbig" style="height:calc(var(--hero-h,600px) - 120px)"></div></div>`}
        <div class="tnav"><button id="tprev" title="previous tilt (←)">‹</button><button id="tplay" title="play through the tilts (Space)">▶</button><button id="tnext" title="next tilt (→)">›</button>${hasImg ? '<button id="tpre" title="download every tilt image of this series now, so that the slider and play show each one at once">Load all</button>' : ''}
          <b id="tcap"></b><input type="range" id="tslide" min="0" max="${n - 1}" aria-label="tilt">
          <span class="seg" role="radiogroup" aria-label="order"><button data-o="acq" title="in the order they were taken (dose)">acquired</button><button data-o="angle" title="by tilt angle">by angle</button></span>
          ${hasImg ? `<label title="Gaussian low-pass: half amplitude at this resolution">Low-pass <input type="range" id="tlp" min="0" max="80" step="2"><span id="tlpv"></span></label>
          <label>Contrast <input type="range" id="tct" min="0" max="100"></label><span id="tmdc"></span>` : ''}
          ${s.aligned && hasImg ? `<label title="each tilt turned so that the tilt axis is vertical, with the alignment's shift taken out (an aligned stack): stepping through the tilts shows what the alignment left; off: the tilt images as recorded"><input type="checkbox" id="tal"> aligned</label>` : ''}
          ${lm && hasImg ? `<label title="the alignment's landmarks: observed (circles) and the model's projections (dots), joined by their residual"><input type="checkbox" id="tlm"> landmarks</label>` : ''}
          ${gm && hasImg ? `<label title="the gold beads erased from this tilt (erase_gold): each disk is filled with noise of its surroundings in the tomograms and the particles cut from them; the image shown is the recorded one"><input type="checkbox" id="tgold"> gold</label>` : ''}
          ${hasCorr && hasImg ? `<label title="this job's correction of the tilt: the shift change (centre) and the warp at its grid nodes, as arrows magnified"><input type="checkbox" id="tcorr"> corrections</label>` : ''}
          <div class="tstrip" id="tstrip" role="group" aria-label="the tilts${R ? ': click one to show it, Ctrl-click to mark it to remove, Shift-click a run' : ''}"></div></div>
      </div>
      <div class="tside">
        <div class="panel"><h3>This tilt <span class="muted" id="tstate"></span></h3><table class="tn" id="tnums"></table>
          <div id="tsugw"></div>
          ${R ? `<div class="row" style="margin-top:8px"><button id="tmark"></button>${serOk ? '<button id="tser"></button>' : ''}</div>` : ''}</div>
        ${C.defocus && hasImg ? `<div class="panel"><h3>CTF <span class="muted">spectrum | fit</span></h3><div class="ctfrow"><img class="psimg" id="tps" alt="power spectrum beside the fitted CTF"><div class="tplot" id="tctf"></div></div></div>` : ''}
        <div class="panel"><h3>Tilts <select id="tcol" aria-label="number in the list">${colNames.map(k => `<option value="${k}" ${k === col ? 'selected' : ''}>${esc(lab(k))}</option>`).join('')}</select><span class="muted">${R ? 'tick to remove' : 'click one'}</span></h3>
          <div class="tlist"><table><thead><tr>${R ? '<th class="tck" title="tilts to remove (Shift-click: every tilt from the last one ticked)">✕</th>' : ''}<th>#</th><th>tilt</th><th id="tcolh">${esc(lab(col))}</th><th>e/Å²</th></tr></thead><tbody id="tbody"></tbody></table></div></div>
      </div></div>
      <div class="tcards">${engines(s)}${cards.map(k => `<div class="panel"><h3>${esc(lab(k))} <span class="muted">${B && B[k] ? 'now (dots) and before (rings)' : 'per tilt'}</span></h3><div class="tplot" data-k="${k}"></div></div>`).join('')}</div>`;
    const $ = sel => host.querySelector(sel);
    const cv = $('#tic'), co = $('#tio');
    let img = null, playing = null, tiMap = null;
    const getImg = i => cachedImg(url('tilt.png', showAl ? {ts, row: d.rows[i], aligned: 1} : {ts, row: d.rows[i]}));
    const fmtv = (k, v) => v == null || !isFinite(v) ? '–' : (k === 'defocus' ? (v / 1e4).toFixed(3) + ' µm' : (+v).toFixed(Math.abs(v) >= 100 ? 0 : Math.abs(v) >= 10 ? 1 : 2) + (unit(k) ? ' ' + unit(k) : ''));
    const hint = t => { if ($('#tihint')) $('#tihint').textContent = t; };
    // a tilt image low-passed and its grey levels set at its own pixel size (web/micdisplay.js: robust levels from the
    // main population - gold beads and the lamella's edge no longer set them -, Flatten, Invert; the page's Contrast),
    // once per image and choice: stepping through the tilts redraws the cached pictures
    let tMd = null; const mdLru = [];
    const tiltPic = (im, apixImg) => {
      const ms = CelerisMicDisplay.settings(), sigma = lp ? 0.1874 * lp / apixImg : 0, ctr = Math.pow(2, (contrast - 50) / 25);
      const key = [sigma.toFixed(3), ctr.toFixed(3), JSON.stringify(ms)].join('|');
      if (!im._md || im._md.key !== key) {
        let c = im._md && im._md.c;
        if (!c && mdLru.length >= 12) { const old = mdLru.shift(); c = old._md && old._md.c; old._md = null; }   // (its canvas reused)
        c = c || document.createElement('canvas');
        const r = CelerisMicDisplay.draw(c, im, Object.assign({}, ms, {sigma, contrast: ctr, flatPx: CelerisMicDisplay.flatSigma(apixImg, 0)}));
        im._md = {key, c, r};
      }
      const k = mdLru.indexOf(im); if (k >= 0) mdLru.splice(k, 1); mdLru.push(im);       // (12 pictures kept, newest last)
      if (tMd) tMd.update(im._md.r);
      return im._md.c;
    };
    const draw = () => {
      if (!cv) return;
      const [W, H, g] = fitCanvas(cv);
      g.fillStyle = '#000'; g.fillRect(0, 0, W, H);
      const [, , go] = fitCanvas(co); go.clearRect(0, 0, W, H);
      if (!img) return;
      const sc = Math.min(W / img.naturalWidth, H / img.naturalHeight), w = img.naturalWidth * sc, h = img.naturalHeight * sc, x0 = (W - w) / 2, y0 = (H - h) / 2;
      const [fy, fx] = d.shape || [img.naturalHeight, img.naturalWidth], ap = d.apix || 1;
      const apixShown = ap * fx / w;                                   // Å per CSS pixel
      tiMap = d.apix ? {k: (cv.width / W) / apixShown, x0: -x0 * apixShown - fx * ap / 2, y0: -y0 * apixShown - fy * ap / 2} : null;   // (the tools)
      g.imageSmoothingEnabled = true; g.drawImage(tiltPic(img, ap * fx / img.naturalWidth), x0, y0, w, h);
      if (off(cur)) { g.fillStyle = 'rgba(229,72,77,.16)'; g.fillRect(x0, y0, w, h); }
      const P = ([ax, ay]) => [x0 + (ax / ap + fx / 2) * (w / fx), y0 + (ay / ap + fy / 2) * (h / fy)];
      const L = showLm && !showAl && lm && lm.tilts[String(d.rows[cur])];   // landmarks are in the recorded frame
      if (L) {
        const r = Math.max(4, 0.5 * (lm.fiducial_nm || 10) * 10 / apixShown * 1.6);
        go.lineWidth = 1.4;
        L.obs.forEach((o, k) => {
          const [ox, oy] = P(o), [mx, my] = P(L.model[k]);
          go.strokeStyle = L.used[k] ? '#3CCFE0' : 'rgba(160,160,160,.7)';
          go.beginPath(); go.arc(ox, oy, r, 0, 2 * Math.PI); go.stroke();
          go.strokeStyle = '#F2B33D'; go.beginPath(); go.moveTo(ox, oy); go.lineTo(mx, my); go.stroke();
          go.fillStyle = '#F2B33D'; go.beginPath(); go.arc(mx, my, 1.8, 0, 2 * Math.PI); go.fill();
        });
      }
      const G = showGold && !showAl && gm && gm.tilts[String(d.rows[cur])];   // (the recorded frame, as the landmarks)
      if (G) {
        go.lineWidth = 1.2; go.setLineDash([4, 3]); go.strokeStyle = '#E5484D';
        G.xy.forEach((o, k) => { const [ox, oy] = P(o); go.beginPath(); go.arc(ox, oy, Math.max(3, G.r[k] / apixShown), 0, 2 * Math.PI); go.stroke(); });
        go.setLineDash([]);
      }
      let corrNote = '';
      if (showCorr && hasCorr && !showAl) {                                       // arrows: shift change at the centre, warp at its nodes
        const arrows = [];
        if (C.polish_dx_a && C.polish_dx_a[cur] != null) arrows.push([0, 0, C.polish_dx_a[cur], C.polish_dy_a[cur], '#F2B33D']);
        const wv = d.warp && d.warp[cur];
        if (wv) {
          const gd = d.warp_dims && d.warp_dims[cur], kx = gd ? gd[0] : Math.round(Math.sqrt(wv.length)), ky = gd ? gd[1] : kx;   // nodes along x, y (older payloads: square)
          wv.forEach(([dx, dy], qq) => { const yy = Math.floor(qq / kx), xx = qq % kx, u = kx > 1 ? xx / (kx - 1) - 0.5 : 0, v = ky > 1 ? yy / (ky - 1) - 0.5 : 0; arrows.push([u * fx * ap * 0.9, v * fy * ap * 0.9, dx, dy, '#3CCFE0']); });
        }
        const mx = Math.max(1e-6, ...arrows.map(a => Math.hypot(a[2], a[3])));
        const mag = 0.09 * w * apixShown / mx;                         // the longest arrow: 9 % of the image
        go.lineWidth = 2;
        arrows.forEach(([ax, ay, dx, dy, c]) => {
          const [px, py] = P([ax, ay]), ex = px + dx / apixShown * mag, ey = py + dy / apixShown * mag;
          go.strokeStyle = go.fillStyle = c; go.beginPath(); go.moveTo(px, py); go.lineTo(ex, ey); go.stroke();
          const an = Math.atan2(ey - py, ex - px);
          if (Math.hypot(ex - px, ey - py) > 4) { go.beginPath(); go.moveTo(ex, ey); go.lineTo(ex - 7 * Math.cos(an - 0.4), ey - 7 * Math.sin(an - 0.4)); go.lineTo(ex - 7 * Math.cos(an + 0.4), ey - 7 * Math.sin(an + 0.4)); go.fill(); }
          go.beginPath(); go.arc(px, py, 2.5, 0, 2 * Math.PI); go.fill();
        });
        if (arrows.length) corrNote = ` · correction arrows ×${Math.round(mag)} (longest ${mx.toFixed(2)} Å; amber: shift change, cyan: warp)`;
      }
      hint(`${s.name} · tilt ${seq().indexOf(cur) + 1} of ${n}` + (showAl ? ' · aligned (tilt axis vertical)' : '') + (L ? ` · ${L.obs.length} landmarks, residual ${(L.resid.reduce((a, b) => a + b, 0) / Math.max(1, L.resid.length)).toFixed(1)} Å` : '') + (G ? ` · ${G.xy.length} gold disk${G.xy.length === 1 ? '' : 's'} erased` : '') + corrNote);
    };
    const ro = new ResizeObserver(() => draw()); if (cv) ro.observe(cv);
    // the micrograph tools (web/mictools.js) on the tilt image: measure, zoom, scale bar, save image (landmarks included)
    if (cv && co && window.CelerisMicTools) CelerisMicTools.attach({el: co, layers: [cv], stack: [cv, co], map: () => tiMap,
      key: () => j.name + ':' + s.name + ':' + d.rows[cur], name: () => [j.name, s.name, 'tilt' + (seq().indexOf(cur) + 1)]});
    const numbers = () => {
      const keys = ['tilt_deg', 'pre_exposure', 'dose', 'defocus', 'astigmatism', 'defocus_angle', 'ctf_fit_res_a', 'ctf_score', 'ctf_scale', 'ctf_bfactor', 'ctf_refine_delta_a', 'ctf_refine_astig_a',
        'x_shift_a', 'y_shift_a', 'polish_shift_a', 'polish_warp_a', 'z_rot', 'tilt_offset', 'resid_a', 'last_move_a', 'drift_a'].filter(k => C[k] && C[k][cur] != null);
      $('#tnums').innerHTML = keys.map(k => {
        const dv = B && B[k] && B[k][cur] != null && C[k][cur] != null && Math.abs(C[k][cur] - B[k][cur]) > 1e-6 ? C[k][cur] - B[k][cur] : null;
        return `<tr><td>${esc(lab(k))}</td><td>${fmtv(k, C[k][cur])}</td>${B ? `<td class="dlt" title="change from ${esc(d.base_job || 'the input')}">${dv == null ? '' : (dv > 0 ? '+' : '') + fmtv(k, dv)}</td>` : ''}</tr>`;
      }).join('') + `<tr><td>Acquired</td><td>#${d.order[cur] + 1} (ZValue ${d.z_value[cur]})</td>${B ? '<td></td>' : ''}</tr>`;
      const why = d.left_out && d.left_out[cur];
      $('#tstate').textContent = pend(cur) ? 'not made yet' : isM(cur) ? (d.enabled[cur] ? 'marked to remove' : why || 'left out') : !d.enabled[cur] ? (canMark(cur) ? `${why || 'left out'} · back when you remove` : why || 'left out') : 'used';
      $('#tstate').title = $('#tstate').textContent;
      const sw = sug && sug[cur];
      $('#tsugw').innerHTML = sw ? `<div class="tsugw" role="note"><b>Looks broken</b> (a suggestion: check the image): ${sw.map(esc).join('; ')}.</div>` : '';
      if ($('#tmark')) {
        const b = $('#tmark');
        b.textContent = isM(cur) ? (d.enabled[cur] ? 'Keep this tilt' : 'Bring this tilt back') : 'Remove this tilt';
        b.disabled = !canMark(cur);
        b.title = canMark(cur) ? `${isM(cur) ? 'unmark' : 'mark'} this tilt (X); the marked tilts make a new ${R.type === 'TomoAlign' ? 'alignment' : 'import'} without them` : `${why || 'left out'}: not here`;
      }
      if ($('#tser')) {
        const b = $('#tser'), on = ov._smarks.has(s.name);
        b.textContent = on ? 'Keep this tilt series' : 'Leave out this tilt series';
        b.title = `${on ? 'unmark' : 'mark'} the whole series ${s.name}; a new alignment leaves the marked series out (exclude_series): no tomogram, picks or particles from it`;
      }
    };
    const plots = () => {
      host.querySelectorAll('.tcards .tplot').forEach(box => { const k = box.dataset.k; tiltPlot(box, ctx, tilt, yvals(k, C), B ? yvals(k, B) : null, cur, off, yunit(k), go).catch(() => {}); });
      if ($('#tbig')) tiltPlot($('#tbig'), ctx, tilt, yvals(col, C), B ? yvals(col, B) : null, cur, off, ytitle(col), go).catch(() => {});
    };
    const ctfPlot = async () => {
      if (!$('#tctf')) return;
      if (!d.image[cur] || pend(cur)) { $('#tps').removeAttribute('src'); if ($('#tctf')) $('#tctf').innerHTML = ''; return; }
      $('#tps').src = url('tiltps.png', {ts, row: d.rows[cur], v: ['defocus', 'astigmatism', 'defocus_angle', 'ctf_fit_res_a'].map(k => (C[k] || [])[cur] ?? '').join('_')});
      try {
        const c = await ctx.api(q('tiltctf', {ts, row: d.rows[cur]}));
        const P = await CelerisPlots.plotly();
        if (!alive(host) || !$('#tctf')) return;
        const T = ctx.theme(), css = ctx.css, k = c.res_a.map(r => 1 / r), hi = (c.ctf && c.ctf.fit_res_a) || 8;
        const m = k.map(x => x <= 1 / Math.max(3, hi * 0.8) && x >= 1 / 60);
        const tr = [{x: k.filter((_, i) => m[i]), y: c.measured.filter((_, i) => m[i]), mode: 'lines', name: 'spectrum', customdata: c.res_a.filter((_, i) => m[i]), hovertemplate: 'spectrum at %{customdata:.1f} Å: %{y:.3f}<extra></extra>', line: {color: css('--ink2'), width: 1}}];
        if (c.fit) tr.push({x: k.filter((_, i) => m[i]), y: c.fit.filter((_, i) => m[i]), mode: 'lines', name: 'CTF fit', customdata: c.res_a.filter((_, i) => m[i]), hovertemplate: 'CTF fit at %{customdata:.1f} Å: %{y:.3f}<extra></extra>', line: {color: css('--s1'), width: 1.4}});
        const kmax = Math.max(...k.filter((_, i) => m[i])), ticks = [30, 15, 10, 8, 6, 5, 4].filter(r => 1 / r <= kmax);
        await P.react($('#tctf'), tr, ctx.plotLayout(T, '', {height: $('#tctf').clientHeight || 200, margin: {l: 8, r: 6, t: 6, b: 30}, showlegend: false,
          xaxis: {tickvals: ticks.map(r => 1 / r), ticktext: ticks.map(r => r + ' Å'), zeroline: false}, yaxis: {showticklabels: false, zeroline: false}}), {displayModeBar: false, responsive: true});
      } catch (e) { if ($('#tctf')) $('#tctf').innerHTML = `<span class="muted">${esc(e.message)}</span>`; }
    };
    const list = () => {
      const tip = i => [isM(i) ? 'marked to remove' : '', !d.enabled[i] ? (d.left_out && d.left_out[i]) || 'left out' : '', sug && sug[i] ? 'looks broken: ' + sug[i].join('; ') : ''].filter(Boolean).join(' · ');
      $('#tbody').innerHTML = seq().map(i => `<tr data-i="${i}" class="${i === cur ? 'on' : ''} ${off(i) ? 'off' : ''} ${isM(i) ? 'mark' : ''} ${sug && sug[i] ? 'sug' : ''} ${pend(i) ? 'pend' : ''}" title="${esc(pend(i) ? 'not made yet' : tip(i))}">${R ? `<td class="tck"><input type="checkbox" data-i="${i}" ${isM(i) ? 'checked' : ''} ${canMark(i) ? '' : 'disabled'} aria-label="remove the tilt at ${tilt[i].toFixed(1)}°"></td>` : ''}<td>${d.order[i] + 1}</td><td>${sug && sug[i] ? '<span class="sgi" aria-label="looks broken">⚠</span> ' : ''}${tilt[i].toFixed(1)}°</td><td>${fmtv(col, (C[col] || [])[i])}</td><td>${C.pre_exposure ? (+C.pre_exposure[i]).toFixed(0) : '–'}</td></tr>`).join('');
      $('#tbody').querySelectorAll('tr').forEach(r => r.onclick = e => { if (e.target.closest('td.tck')) return; go(+r.dataset.i); });
      $('#tbody').querySelectorAll('td.tck').forEach(c => c.onclick = e => { e.stopPropagation(); e.preventDefault(); const inp = c.querySelector('input'); if (inp && !inp.disabled) toggle(+inp.dataset.i, e.shiftKey); });
      strip();
      const on = $('#tbody tr.on'); if (on) { const L = on.closest('.tlist'); if (L) L.scrollTop = Math.max(0, on.offsetTop - L.clientHeight / 2); }
    };
    const strip = () => {
      const el = $('#tstrip'); if (!el) return;
      el.innerHTML = seq().map(i => `<button type="button" class="tsc ${i === cur ? 'on' : ''} ${off(i) ? 'off' : ''} ${!d.enabled[i] ? 'gone' : ''} ${isM(i) ? 'mark' : ''} ${sug && sug[i] ? 'sug' : ''} ${pend(i) ? 'pend' : ''}" data-i="${i}" title="${esc(`${tilt[i] >= 0 ? '+' : ''}${tilt[i].toFixed(1)}° · #${d.order[i] + 1}` + (pend(i) ? ' · not made yet' : isM(i) ? ' · marked to remove' : !d.enabled[i] ? ' · ' + ((d.left_out && d.left_out[i]) || 'left out') : '') + (sug && sug[i] ? ' · looks broken: ' + sug[i].join('; ') : ''))}" aria-label="tilt ${tilt[i].toFixed(1)}°" aria-pressed="${isM(i)}"></button>`).join('');
      el.querySelectorAll('.tsc').forEach(b => b.onclick = e => { const i = +b.dataset.i; if (R && (e.shiftKey || e.ctrlKey || e.metaKey)) toggle(i, e.shiftKey); else go(i); });
    };
    const sugbar = () => {
      const box = $('#tsug'); if (!box) return;
      const k = sug ? seq().filter(i => sug[i] && d.enabled[i]) : [];
      const todo = k.filter(i => canMark(i) && !isM(i));
      if (!k.length || ov._sugHidden[s.name] || (R && !todo.length)) { box.innerHTML = ''; return; }   // (all marked: the ⚠ in the list stays)
      box.innerHTML = `<div class="sgbar" role="status"><span><b>${k.length}</b> tilt${k.length === 1 ? '' : 's'} of ${esc(s.name)} look${k.length === 1 ? 's' : ''} broken (a suggestion: check ${k.length === 1 ? 'it' : 'them'} first):
        ${k.map(i => `<a href="#" data-i="${i}">${tilt[i] >= 0 ? '+' : ''}${tilt[i].toFixed(1)}° (#${d.order[i] + 1})</a> ${esc(sug[i].join('; '))}`).join(' · ')}</span>
        <span class="grow"></span>${R && todo.length ? `<button id="tsugm">Mark ${todo.length === 1 ? 'it' : 'them'} to remove</button>` : ''}<button class="quiet" id="tsugx">Hide</button></div>`;
      box.querySelectorAll('a[data-i]').forEach(a => a.onclick = e => { e.preventDefault(); go(+a.dataset.i); });
      if ($('#tsugm')) $('#tsugm').onclick = () => setMarks(todo, true);
      $('#tsugx').onclick = () => { ov._sugHidden[s.name] = true; sugbar(); };
    };
    const exbar = () => {
      const box = $('#texbar');
      if (!R) { box.innerHTML = ''; return; }
      const now = markKeys(), nowSet = new Set(now);
      const added = now.filter(k => !ov._init.has(k)), back = [...ov._init].filter(k => !nowSet.has(k));
      const sNow = [...(ov._smarks || [])].sort(), sAdd = sNow.filter(x => !ov._sinit.has(x)), sBack = [...(ov._sinit || [])].filter(x => !ov._smarks.has(x));
      if (!added.length && !back.length && !sAdd.length && !sBack.length) { box.innerHTML = ''; return; }
      const serText = (sAdd.length ? ` <b>${sAdd.length}</b> tilt series to leave out: <b>${sAdd.map(esc).join(', ')}</b>.` : '') + (sBack.length ? ` <b>${sBack.length}</b> series brought back: ${sBack.map(esc).join(', ')}.` : '');
      const bySeries = keys => { const g = {}; [...keys].sort((a, b) => (ov._ang[a] ?? 1e9) - (ov._ang[b] ?? 1e9)).forEach(k => { const c = k.lastIndexOf(':'), nm = k.slice(0, c); (g[nm] = g[nm] || []).push(ov._lab[k] || 'ZValue ' + k.slice(c + 1)); }); return Object.entries(g).map(([nm, v]) => `${esc(nm)} <b>${v.map(esc).join(', ')}</b>`).join(' · '); };
      const what = R.type === 'TomoAlign' ? 'alignment' : 'import';
      box.innerHTML = `<div class="exbar" role="status"><span>${added.length ? `<b>${added.length}</b> tilt${added.length === 1 ? '' : 's'} marked to remove: ${bySeries(added)}.` : ''}${back.length ? ` <b>${back.length}</b> brought back: ${bySeries(back)}.` : ''}${serText}
          <span class="muted">Nothing is deleted: a new ${what} leaves ${now.length === 1 ? 'this tilt' : `these ${now.length} tilts`} out${R.job ? ` (${esc(R.job)} leaves out ${ov._init.size})` : ''}, and the tomograms and particles made from it go without them.</span></span>
        <span class="grow"></span><button class="go" id="texgo" title="the New job form: ${what} of these tilt series with the marked tilts left out">${esc(R.verb)}</button>
        <button class="quiet" id="texundo" title="undo the last change (Ctrl+Z)">Undo</button><button class="quiet" id="texclr" title="back to what ${esc(R.job || 'this job')} leaves out">Clear</button></div>`;
      box.querySelector('#texgo').onclick = () => ctx.jobForm(R.type, Object.assign({}, R.params, {exclude: now}, serOk ? {exclude_series: sNow} : {}));
      box.querySelector('#texundo').onclick = undo;
      box.querySelector('#texclr').onclick = () => {
        const before = snap(); ov._marks = {}; ov._smarks = new Set(ov._sinit);
        ov._init.forEach(k => { const c = k.lastIndexOf(':'); (ov._marks[k.slice(0, c)] = ov._marks[k.slice(0, c)] || new Set()).add(k.slice(c + 1)); });
        if (snap() !== before) ov._hist.push(before);
        refresh(false);
      };
    };
    let token = 0;
    const refresh = async (image = true) => {
      numbers(); list(); exbar(); sugbar(); plots();
      $('#tslide').value = seq().indexOf(cur);
      $('#tcap').textContent = `${tilt[cur] >= 0 ? '+' : ''}${tilt[cur].toFixed(1)}° · #${d.order[cur] + 1}`;
      if (!image || !cv) { draw(); return; }
      const my = ++token;
      ctfPlot();
      if (pend(cur)) { img = null; draw(); hint(`${s.name}: this tilt is not made yet (${d.done} of ${n} so far)`); return; }
      if (!d.image[cur]) { img = null; draw(); hint('no image of this tilt (numbers only)'); return; }
      try {
        const im = await getImg(cur);
        if (my !== token || !alive(host)) return;
        img = im; draw();
      } catch (e) { if (my === token) { img = null; draw(); hint(e.message); } }
      const sq = seq(), nx = sq[(sq.indexOf(cur) + 1) % n]; if (d.image[nx] && !pend(nx)) getImg(nx).catch(() => {});      // the next one ahead
    };
    const go = i => { cur = i; memo.cur[ts] = d.rows[i]; refresh(); };
    const step = dlt => { const sq = seq(); go(sq[(sq.indexOf(cur) + dlt + n) % n]); };
    $('#tprev').onclick = () => step(-1); $('#tnext').onclick = () => step(1);
    $('#tslide').oninput = e => go(seq()[+e.target.value]);
    // Load all: every tilt image of the series (as shown: aligned or not; aligned leaves out the tilts the alignment left
    // out - they have no aligned view) fetched ahead, 4 at a time, into the page's image
    // cache, so that sliding / playing never waits for a download; the button counts them and says when all are in
    let preTok = 0;
    const preUrls = () => seq().filter(i => d.image[i] && !pend(i) && (!showAl || d.enabled[i])).map(i => url('tilt.png', showAl ? {ts, row: d.rows[i], aligned: 1} : {ts, row: d.rows[i]}));
    const preLabel = () => { const b = $('#tpre'); if (b) { b.disabled = false; const u = preUrls(); b.textContent = u.length && u.every(x => IMGS.has(x)) ? '✓ All loaded' : 'Load all'; } };
    const preload = async () => {
      const b = $('#tpre'); if (!b) return;
      const my = ++preTok, urls = preUrls();
      let next = 0, done = 0, fail = 0;
      const live = () => my === preTok && alive(host);
      b.disabled = true; b.textContent = `Loading 0/${urls.length}`;
      const worker = async () => {
        while (next < urls.length && live()) {
          const u = urls[next++];
          try { await cachedImg(u); } catch (e) { fail++; }
          done++; if (live()) b.textContent = `Loading ${done}/${urls.length}`;
        }
      };
      await Promise.all([0, 1, 2, 3].map(worker));
      if (!live()) return;
      b.disabled = false; b.textContent = fail ? `${done - fail} of ${urls.length} loaded · retry` : '✓ All loaded';
      b.title = fail ? `${fail} tilt image${fail === 1 ? '' : 's'} could not be downloaded: click to try again` : b.title;
    };
    if ($('#tpre')) { $('#tpre').onclick = preload; preLabel(); }
    const stop = () => { clearInterval(playing); playing = null; if ($('#tplay')) $('#tplay').textContent = '▶'; };
    $('#tplay').onclick = () => { if (playing) return stop(); $('#tplay').textContent = '❚❚'; playing = setInterval(() => { if (!alive(host)) return stop(); step(1); }, 450); };
    host.querySelectorAll('[data-o]').forEach(b => { b.classList.toggle('on', b.dataset.o === order); b.onclick = () => { order = b.dataset.o; store('order', order); host.querySelectorAll('[data-o]').forEach(x => x.classList.toggle('on', x.dataset.o === order)); refresh(false); }; });
    if ($('#tlp')) {
      const lpText = () => { $('#tlp').value = lp; $('#tlpv').textContent = lp ? lp + ' Å' : 'off'; };
      lpText(); $('#tlp').oninput = e => { lp = +e.target.value; store('lp', lp); lpText(); draw(); };
      $('#tct').value = contrast; $('#tct').oninput = e => { contrast = +e.target.value; store('contrast', contrast); draw(); };
      tMd = CelerisMicDisplay.controls($('#tmdc'), draw);
    }
    if ($('#tal')) { $('#tal').checked = showAl; $('#tal').onchange = e => { showAl = e.target.checked; store('aligned', showAl ? '1' : '0'); preTok++; preLabel(); refresh(); }; }
    if ($('#tlm')) { $('#tlm').checked = showLm; $('#tlm').onchange = e => { showLm = e.target.checked; store('lm', showLm ? '1' : '0'); draw(); }; }
    if ($('#tgold')) { $('#tgold').checked = showGold; $('#tgold').onchange = e => { showGold = e.target.checked; store('gold', showGold ? '1' : '0'); draw(); }; }
    if ($('#tcorr')) { $('#tcorr').checked = showCorr; $('#tcorr').onchange = e => { showCorr = e.target.checked; store('corr', showCorr ? '1' : '0'); draw(); }; }
    $('#tcol').onchange = e => { col = e.target.value; store('col-' + j.type, col); $('#tcolh').textContent = lab(col); list(); plots(); };
    if ($('#tmark')) $('#tmark').onclick = () => toggle(cur, false);
    if ($('#tser')) $('#tser').onclick = toggleSeries;
    const key = e => {
      if (!alive(host)) { document.removeEventListener('keydown', key); return; }
      if (/^(INPUT|SELECT|TEXTAREA|BUTTON)$/.test((e.target || {}).tagName || '') && e.target.type !== 'range') return;
      if (e.key === 'ArrowLeft') { step(-1); e.preventDefault(); } else if (e.key === 'ArrowRight') { step(1); e.preventDefault(); }
      else if (e.key === ' ' && e.target === document.body) { $('#tplay').click(); e.preventDefault(); }
      else if ((e.key === 'x' || e.key === 'X') && $('#tmark') && !e.ctrlKey && !e.metaKey) $('#tmark').click();
      else if ((e.key === 'z' || e.key === 'Z') && (e.ctrlKey || e.metaKey) && ov._hist && ov._hist.length) { undo(); e.preventDefault(); }
    };
    document.addEventListener('keydown', key);
    // the series' star (web/stars.js, kind tilt_series): ★ / S on the tilt image; a Starred micrographs job lists them
    const tsStar = window.CelerisStars && hasImg ? CelerisStars.attach({host: host.querySelector('.tilthost'), stem: () => s.name, kind: 'tilt_series', job: j.name}) : null;
    await refresh();
    if ((hasImg || s.aligned) && (!d.state || d.state === 'done'))   // the broken-tilt checks: suggestions, shown when they are back
      api(q('tiltchecks', {ts})).then(c => { if (!alive(host) || !c || !c.suggest) return; sug = c.suggest; refresh(false); }).catch(() => {});
    const dispose = () => { stop(); ro.disconnect(); document.removeEventListener('keydown', key); if (tsStar) tsStar.destroy(); };
    // a running series' new tilts drawn in place (list, strip, numbers, plots; the newest tilt followed when it was on
    // the newest one): true, or false when the page must be drawn again (the series done, new cards or columns)
    dispose.update = async () => {
      let nd;
      try { nd = await api(q('tilts', {ts})); } catch (e) { return true; }
      if (!alive(host)) return true;
      const cardsOf = c => (CARDS[j.type] || ['defocus']).filter(k => c[k] && c[k].some(v => v != null)).join();
      if (nd.state !== d.state || nd.rows.length !== n || cardsOf(nd.columns) !== cards.join() || nd.image.some(Boolean) !== hasImg
        || Object.keys(nd.columns).filter(k => k !== 'tilt_deg' && ov.columns[k]).join() !== colNames.join() || !!nd.columns.defocus !== !!C.defocus) return false;
      const follow = making() && (pend(cur) || cur === newest()), was = d.rows[cur];
      Object.keys(C).forEach(k => { delete C[k]; }); Object.assign(C, nd.columns);
      Object.keys(nd).forEach(k => { if (k !== 'columns') d[k] = nd[k]; });
      if (follow && newest() >= 0) { cur = newest(); memo.cur[ts] = d.rows[cur]; }
      const moved = d.rows[cur] !== was || follow;
      await refresh(moved);
      return true;
    };
    return dispose;
  }

  // ------------------------------------------------------------------ the extracted particles: their images at each tilt
  async function ptclView(host, ctx, ov, ts, url, q) {
    const api = ctx.api;
    host.innerHTML = '<div class="launch">loading the particles…</div>';
    const d = await api(q('extract', {ts}));
    const T = d.tilts, n = T.length;
    // (none yet: a running extraction, this series not cut yet - the server's note says so)
    if (!n) { host.innerHTML = `<div class="muted">${esc(d.note ? d.note[0].toUpperCase() + d.note.slice(1) + '.' : 'No particle of this series was extracted.')}</div>`; return null; }
    let cur = T.reduce((bi, t, i) => Math.abs(t.tilt_deg) < Math.abs(T[bi].tilt_deg) ? i : bi, 0), lp = +(store('plp') ?? 20), seed = 0, playing = null;
    let stat = store('pstat') || 'particles';
    const byAngle = [...Array(n).keys()].sort((a, b) => T[a].tilt_deg - T[b].tilt_deg);   // slider / play / ‹ › by angle
    const pos = i => byAngle.indexOf(i);
    const STATS = [['particles', 'Particles seen', ''], ['defocus_mean', 'Defocus, mean (µm)', 'df'], ['pre_exposure', 'Pre-exposure (e/Å²)', '']];
    host.innerHTML = `<div class="thero">
      <div style="display:flex;flex-direction:column;gap:8px;min-width:0">
        <div class="tmain pgalw"><img id="pgal" alt="particles at this tilt"><div class="hint" id="pcap"></div></div>
        <div class="tnav"><button id="pprev" title="previous tilt (←)">‹</button><button id="pplay" title="play through the tilts">▶</button><button id="pnext" title="next tilt (→)">›</button>
          <b id="ptil"></b><input type="range" id="pslide" min="0" max="${n - 1}" aria-label="tilt">
          <label title="Gaussian low-pass of the images">Low-pass <input type="range" id="plp" min="0" max="60" step="2"><span id="plpv"></span></label>
          <button id="pnew" title="other particles, at random">Other particles</button></div>
      </div>
      <div class="tside">
        <div class="panel"><h3>This tilt <span class="muted">${esc(d.job)}</span></h3><table class="tn" id="pnums"></table>
          ${(d.left_out || []).length ? `<p class="note">Not extracted (left out of ${esc(d.series)}): ${d.left_out.map(t => `${t.tilt_deg >= 0 ? '+' : ''}${(+t.tilt_deg).toFixed(1)}° (${esc(t.why)})`).join(', ')}.</p>` : ''}</div>
        <div class="panel"><h3>Defocus against depth <span class="muted">this tilt</span></h3><div class="tplot" id="pdep"></div></div>
        <div class="panel"><h3><select id="pstat" aria-label="number per tilt">${STATS.map(([k, l]) => `<option value="${k}" ${k === stat ? 'selected' : ''}>${l}</option>`).join('')}</select><span class="muted">per tilt, click one</span></h3><div class="tplot" id="pper"></div></div>
      </div></div>`;
    const $ = sel => host.querySelector(sel);
    if (d.gone) {                                  // stacks cleared (purged): the numbers stay, the images cannot be shown
      $('#pgal').replaceWith(Object.assign(document.createElement('div'), {className: 'muted', style: 'padding:24px;max-width:38rem;text-align:center;line-height:1.5', textContent: d.gone.replace(/^\w/, c => c.toUpperCase()) + '. Their numbers per tilt are still here.'}));
      $('#pnew').hidden = true; $('#pcap').textContent = '';
    }
    const show = () => {
      const t = T[cur];
      $('#pslide').value = pos(cur);
      $('#ptil').textContent = `${t.tilt_deg >= 0 ? '+' : ''}${t.tilt_deg.toFixed(1)}°`;
      if ($('#pgal')) $('#pgal').src = url('gallery.png', {ts, tilt_uid: t.tilt_uid, n: 24, lowpass: lp, seed});
      if (!d.gone) $('#pcap').textContent = `${d.series} · ${t.particles.toLocaleString()} particles seen at ${t.tilt_deg.toFixed(1)}° · 24 of them, at random (the same at every tilt)`;
      $('#pnums').innerHTML = [['Tilt angle', t.tilt_deg.toFixed(1) + '°'], ['Particles seen', t.particles.toLocaleString()], ['Pre-exposure', t.pre_exposure.toFixed(1) + ' e/Å²'],
        ['Defocus, mean', (t.defocus_mean / 1e4).toFixed(3) + ' µm'], ['Defocus, 5–95 %', `${(t.defocus_p5 / 1e4).toFixed(3)} – ${(t.defocus_p95 / 1e4).toFixed(3)} µm`],
        ['Depth, 5–95 %', `${Math.round(t.depth_p5)} – ${Math.round(t.depth_p95)} Å`]].map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('');
      CelerisPlots.plotly().then(P => {
        if (!alive(host)) return;
        const Th = ctx.theme(), css = ctx.css;
        P.react($('#pdep'), [{x: t.sample.depth, y: t.sample.defocus.map(v => v / 1e4), mode: 'markers', type: 'scattergl', marker: {size: 3, color: css('--s1'), opacity: 0.6}, hovertemplate: '%{x:.0f} Å: %{y:.3f} µm<extra></extra>'}],
          ctx.plotLayout(Th, '', {height: $('#pdep').clientHeight || 220, margin: {l: 50, r: 10, t: 6, b: 34}, showlegend: false, xaxis: {title: {text: 'depth along the beam (Å)'}}, yaxis: {title: {text: 'defocus (µm)'}}}), {displayModeBar: false, responsive: true});
        const sk = STATS.find(x => x[0] === stat) || STATS[0];
        tiltPlot($('#pper'), ctx, T.map(x => x.tilt_deg), T.map(x => sk[2] === 'df' ? x[stat] / 1e4 : x[stat]), null, cur, () => false, sk[1], i => { cur = i; show(); });
      });
    };
    const step = k => { cur = byAngle[(pos(cur) + k + n) % n]; show(); };
    $('#pprev').onclick = () => step(-1); $('#pnext').onclick = () => step(1);
    $('#pslide').oninput = e => { cur = byAngle[+e.target.value]; show(); };
    const stop = () => { clearInterval(playing); playing = null; if ($('#pplay')) $('#pplay').textContent = '▶'; };
    $('#pplay').onclick = () => { if (playing) return stop(); $('#pplay').textContent = '❚❚'; playing = setInterval(() => { if (!alive(host)) return stop(); step(1); }, 700); };
    const lpText = v => { $('#plpv').textContent = v ? v + ' Å' : 'off'; };
    $('#plp').value = lp; lpText(lp);
    $('#plp').oninput = e => lpText(+e.target.value);
    $('#plp').onchange = e => { lp = +e.target.value; store('plp', lp); show(); };
    $('#pnew').onclick = () => { seed++; show(); };
    $('#pstat').onchange = e => { stat = e.target.value; store('pstat', stat); show(); };
    show();
    return stop;
  }

  // ------------------------------------------------------------------ the tomogram: orthogonal slices and 3D
  async function tomoView(host, ctx, ov, ts, url, q) {
    const j = ctx.job, api = ctx.api, s = ov.series[ts];
    if (!s.tomogram) { host.innerHTML = `<div class="muted" style="padding:12px 2px">No tomogram of ${esc(s.name)}: a Reconstruct tomograms job makes one.</div>`; return null; }
    host.innerHTML = '<div class="launch">opening the tomogram (the first time, for tomograms of older jobs, it is read and made into an 8-bit view volume: seconds, a minute for a large one on a network disk)…</div>';
    const t0 = performance.now();
    const gen = host._gen, stale = () => !alive(host) || host._gen !== gen;   // (show() opened something else meanwhile)
    const [info, pk] = await Promise.all([api(q('tomogram', {ts})), ov.picks ? api(q('picks', {ts})) : Promise.resolve({n: 0})]);
    if (stale()) return null;
    const tLoad = performance.now() - t0;
    // raw / denoised (a Denoise job of this tomogram: tomoview.tomograms 'denoised'); same grid, so the picks stay put
    // which copy is shown: 0 raw, 1 denoised (Denoise), 2 wedge filled (TomoDewedge); a job's own copy by default
    // (a TomoPick / TomoHandPick made on a Denoise / TomoDewedge job, or set to pick in its copies: those, first)
    const picked = {denoised: '1', wedge_filled: '2'}[(j.params || {}).tomogram] || '';
    const dnKey = j.type === 'Denoise' ? 'dn-own' : j.type === 'TomoDewedge' ? 'dw-own' : picked ? 'dn-pick' + picked : 'dn';
    const dnDef = j.type === 'Denoise' ? '1' : j.type === 'TomoDewedge' ? '2' : picked || '0';
    const have = v => v === 0 || (v === 1 && !!info.denoised) || (v === 2 && !!info.dewedged);
    let dnSel = +(store(dnKey) || dnDef);
    if (!have(dnSel)) dnSel = have(+dnDef) ? +dnDef : 0;
    const dn = dnSel > 0;
    const dnArg = dn ? {denoised: dnSel} : {};
    // planes cut in the browser (web/tomovol.js) from the view volume's bricks and coarse copy, fetched beside the panels;
    // without it (or "Cut planes in the browser" off) every plane is a picture from the server, as before
    const TV = window.CelerisTomoVol, csOn = !!TV && store('cs') !== '0';
    const csHead = csOn ? api(q('bricks', Object.assign({ts}, dnArg))).catch(() => null) : Promise.resolve(null);
    // pictures only looked at come as WebP (half PNG's bytes); PNG when chosen (localStorage celeris-tomo-fmt) and
    // for Save image (the view's server picture fetched again as PNG first: savePng)
    const FMT = {fmt: store('fmt') === 'png' ? 'png' : 'webp'}, PNG = {fmt: 'png'};
    // the three middle slices asked for now, beside the panels' requests (over a slow link: one round trip less before
    // the first picture); sliceImg finds them under its own keys
    const early = new Map();
    if (!['spec', 'ob'].includes(store('tmode'))) {
      const th = +(store('thick') || 1);
      [['z', info.shape[0]], ['y', info.shape[1]], ['x', info.shape[2]]].forEach(([axis, n]) => {
        const index = Math.round((n - 1) / 2);
        const im = loadImg(url('slice.png', Object.assign({ts, axis, index, thick: th}, dnArg, FMT)));
        im.catch(() => {}); early.set(`${axis}|${index}|${th}|false`, im);
      });
    }
    // membranes (web/tomomem.js): a panel, an overlay per slice, points in 3D
    // (asked together: one round trip, not one after the other - over a slow link each is 100 - 300 ms before the page)
    const [mem, hp] = await Promise.all([
      ov.membranes && window.CelerisTomoMem ? CelerisTomoMem.create({job: j.name, ts, api, q, url, alive: () => alive(host),
        redraw: full => { if (api2d) (full ? api2d.all() : api2d.drawAll()); if (v3) v3.redraw(); }}) : null,
      // picking by hand (web/tomopick.js, a TomoHandPick job): a panel, its shapes on each slice, clicks and keys first
      window.CelerisTomoPick ? CelerisTomoPick.create({job: j.name, type: j.type, ts, api, q, url, info, alive: () => alive(host), reload: ctx.reload,
        redraw: () => { if (api2d) api2d.drawAll(); if (v3) v3.redraw(); }}) : null]);
    if (stale()) return null;
    const [nz, ny, nx] = info.shape, f = info.bin, a0 = info.apix_file, av = info.apix;     // view voxels; file / view voxel Å
    const n3 = [nx, ny, nz];
    // positions in view voxels (x, y, z): voxel i of the view covers file voxels i f .. i f + f - 1
    const toV = (A, k) => ((A - info.origin_a[k]) / a0 - (f - 1) / 2) / f;
    const P = pk.n ? pk.xyz.map(X => [toV(X[0], 0), toV(X[1], 1), toV(X[2], 2)]) : [];
    const diam = pk.diameter_a || ov.diameter_a || 150;
    const sc = pk.score || null, scv = sc ? sc.filter(x => x != null) : [];
    const scLo = scv.length ? Math.min(...scv) : 0, scHi = scv.length ? Math.max(...scv) : 1;
    const canTh = !!(sc && pk.can_rethreshold);
    let thr = pk.threshold != null ? pk.threshold : canTh ? scLo : null;
    const st = {c: [(nx - 1) / 2, (ny - 1) / 2, (nz - 1) / 2], vc: [(nx - 1) / 2, (ny - 1) / 2, (nz - 1) / 2], zoom: 1, thick: +(store('thick') || 1), lp: +(store('tlp') ?? 0),
      contrast: +(store('tct') ?? 50), picks: store('picks') !== '0', colorBy: store('colorby') || '', fade: +(store('fade') ?? 1), sel: -1,
      ob: obAngles(), obp: [0, 0]};         // the oblique plane's angles (rot, tilt, psi) and the plane point (a, b) about st.c at the view's centre
    const colorOpts = [['score', pk.kind === 'refined' ? 'refinement fit' : 'score', !!sc], ['half', 'half set', !!pk.half], ['sphere', 'sphere / object', !!(pk.sphere && pk.sphere.some(x => x >= 0))], ['one', 'one colour', true]].filter(x => x[2]);
    if (!colorOpts.some(([k]) => k === st.colorBy)) st.colorBy = 'one';      // the shared pick colour (pickstyle.js) unless chosen
    const word = pk.kind === 'picks' ? 'picks' : 'particles';
    host.innerHTML = `<div class="thero">
      <div class="tmain" id="tmain"></div>
      <div class="tside">
        <div class="panel"><h3>View <span class="muted" id="tvstat"></span></h3>
          ${info.dewedged ? `<label class="tog" style="margin:0 0 8px" title="Raw: the tomogram. Denoised: as Denoise job ${esc(info.denoise_job || '-')} made it (Noise2Noise on the half tomograms). Wedge filled: as TomoDewedge job ${esc(info.dewedge_job)} made it (missing wedge predicted by a network trained on the half tomograms). For looking at, picking by eye and segmentation only - subtomograms are always cut from the tilt images">Show <select id="tdw"><option value="0" ${dnSel === 0 ? 'selected' : ''}>raw</option>${info.denoised ? `<option value="1" ${dnSel === 1 ? 'selected' : ''}>denoised ${esc((info.denoise_job || '').slice(0, 3))}</option>` : ''}<option value="2" ${dnSel === 2 ? 'selected' : ''}>wedge filled ${esc((info.dewedge_job || '').slice(0, 3))}</option></select></label>`
          : info.denoised ? `<label class="tog" style="margin:0 0 8px" title="the tomogram as Denoise job ${esc(info.denoise_job)} made it (Noise2Noise on the half tomograms): for looking at, picking by eye and segmentation only - subtomograms are always cut from the tilt images"><input type="checkbox" id="tdn" ${dn ? 'checked' : ''}> Denoised <span class="muted">${esc((info.denoise_job || '').slice(0, 3))}</span></label>` : ''}
          ${(info.copy_notes || []).map(n => `<div class="muted" style="margin:0 0 8px">⚠ ${esc(n)}</div>`).join('')}
          <div class="row" style="margin-bottom:8px"><span class="seg" role="radiogroup" aria-label="view"><button data-m="2d" title="orthogonal slices, linked by the crosshair">Slices</button><button data-m="3d" title="the tomogram in 3D (binned; dense matter as a surface)">3D</button><button data-m="ob" title="one plane at any angle through the crosshair: three angles, or lined up with a pick's axis">Oblique</button><button data-m="spec" title="the 2D power spectrum of each slice (slab), padded square: XZ shows the missing wedge, the used tilt range's edges in amber">Spectrum</button></span>
            <span style="flex:1"></span><span class="row" id="tzoom"><button id="tzo" title="zoom out">−</button><button id="tzf" title="the whole tomogram">fit</button><button id="tzi" title="zoom in (Ctrl+wheel)">+</button></span></div>
          <div class="ctl" id="t2dctl">
            <span>Z</span><input type="range" id="tz" min="0" max="${nz - 1}" aria-label="z slice"><b id="tzv"></b>
            <span>Y</span><input type="range" id="ty" min="0" max="${ny - 1}" aria-label="y slice"><b id="tyv"></b>
            <span>X</span><input type="range" id="tx" min="0" max="${nx - 1}" aria-label="x slice"><b id="txv"></b>
            <span title="the mean of this many slices about the crosshair, in every view">Slab</span><input type="range" id="tth" aria-label="slab thickness" min="1" max="${Math.max(1, Math.min(41, nz))}" step="2"><b id="tthv"></b>
            <span title="Gaussian low-pass: half amplitude at this resolution">Low-pass</span><input type="range" id="tlp2" aria-label="low-pass" min="0" max="${Math.round(Math.max(80, 8 * av))}" step="${Math.max(1, Math.round(av / 2))}"><b id="tlpv2"></b>
            <span>Contrast</span><input type="range" id="tct2" aria-label="contrast" min="0" max="100"><b></b>
          </div>
          <div class="ctl" id="tobctl" hidden>
            <span title="the plane's normal: its direction in the XY plane (RELION's rot of a particle whose z axis is the normal)">Direction</span><input type="range" id="tobr" data-wrap="1" min="-180" max="180" step="1" aria-label="direction of the normal"><b id="tobrv"></b>
            <span title="the normal's angle from z: 0 is the XY plane, ±90 a plane along z (RELION's tilt; negative tilts lean the other way)">Tilt</span><input type="range" id="tobt" data-wrap="1" min="-180" max="180" step="1" aria-label="tilt of the normal"><b id="tobtv"></b>
            <span title="turns the picture in its own plane (RELION's psi)">Turn</span><input type="range" id="tobp" data-wrap="1" min="-180" max="180" step="1" aria-label="turn in the plane"><b id="tobpv"></b>
            <span>Plane</span><span class="row" style="flex-wrap:wrap;gap:4px"><button data-obp="xy" title="the XY plane (as the XY view)">XY</button><button data-obp="xz" title="the XZ plane (as the XZ view)">XZ</button><button data-obp="yz" title="the YZ plane (as the YZ view)">YZ</button>${pk.axis ? `<button data-oba="across" disabled title="the plane across the chosen ${word.slice(0, -1)}'s axis (its z axis; for spheres picks the membrane normal), through its centre">across axis</button><button data-oba="along" disabled title="a plane holding the chosen ${word.slice(0, -1)}'s axis, the axis pointing up">along axis</button>` : ''}</span><b></b>
          </div>
          <div class="ctl" id="t3dctl" hidden>
            <span>Level</span><input type="range" id="t3l" min="0" max="1000"><b id="t3lv"></b>
            <span>Cut</span><select id="t3cut"><option value="surface">whole</option><option value="cut">cut open</option><option value="section">section</option></select><b></b>
            <span>Depth</span><input type="range" id="t3k" min="-1000" max="1000" value="0" aria-label="depth of the cut"><b></b>
            <span>View</span><span class="row"><button data-ax="z">z</button><button data-ax="y">y</button><button data-ax="x">x</button></span><b></b>
          </div>
          ${window.CelerisPickStyle ? `<div class="row" style="margin-top:8px">${CelerisPickStyle.guides.menu('tgls', {label: 'Slice lines', title: 'colour, width, opacity and outline of the lines marking where the other slices are'})}</div>` : ''}
          ${TV ? `<div class="row" id="tcsrow" style="margin-top:8px;flex-wrap:wrap;gap:6px"><label class="tog" style="margin:0" title="planes cut here from the tomogram's 8-bit view volume, fetched in bricks and kept by the browser (IndexedDB): a plane is drawn at once, also over a slow link (VPN, ssh tunnel). Off: every plane is a picture from the server"><input type="checkbox" id="tcson" ${csOn ? 'checked' : ''}> Cut planes in the browser</label>
            <button id="tcsall" ${csOn ? '' : 'hidden'} disabled title="fetch every brick of this tomogram now: afterwards nothing more is fetched for it (kept by the browser for the next visit too)">Load all</button><span class="muted" id="tcsst" style="font-size:12px"></span></div>` : ''}
          <p class="note" id="tvnote"></p></div>
        ${mem ? mem.html : ''}
        ${hp ? hp.html : ''}
        ${pk.n ? `<div class="panel"><h3>${pk.kind === 'picks' ? 'Picks' : 'Particles'} <span class="muted" id="tpcount"></span></h3>
          <div class="row" style="margin-bottom:6px;flex-wrap:wrap"><label class="tog" style="margin:0"><input type="checkbox" id="tpon"> show</label>
            <label>colour by <select id="tpcol">${colorOpts.map(([k, l]) => `<option value="${k}">${esc(l)}</option>`).join('')}</select></label>
            ${window.CelerisPickStyle ? CelerisPickStyle.picks.menu('tpps', {label: 'Colour', right: true, title: 'the pick colour (one colour), line width, opacity and dark outline: one setting for every page that draws picks'}) : ''}</div>
          <div id="tpramp"></div>
          <div class="ctl"><span title="${word} this far beyond their particle's edge are still drawn, fading (in particle diameters)">Depth fade</span><input type="range" id="tpf" min="0" max="4" step="0.25"><b id="tpfv"></b></div>
          ${canTh ? `<div style="margin-top:8px"><div class="muted" style="font-size:12px">score histogram (log), the threshold in amber</div><div class="tplot" id="thist" style="height:120px"></div>
            <div class="ctl"><span>Threshold</span><input type="range" id="tth2" min="0" max="1000"><b id="tthv2"></b></div>
            <div class="row" style="margin-top:6px"><span class="muted" id="tthn" style="flex:1"></span>${j.type === 'TomoPick' && window.CelerisPickThreshold ? `<button class="go" id="tthhere" disabled title="this job's threshold: every tomogram picked so far kept again from its candidates (spheres: the spheres above it, their particles laid again), and a running (Live) job applies it to the tomograms still to come">Apply to this job</button>` : ''}<button id="tthgo" disabled title="a new pick job with the candidates at or above this threshold (no matching again)">Keep these: new job</button></div>
            <div id="tthch"></div><div class="note" id="tthst"></div></div>` : ''}
          ${ov.series.length > 1 ? `<div style="margin-top:8px"><div class="muted" style="font-size:12px;margin-bottom:4px">per tomogram (click to open)</div><div class="counts">${ov.series.map(x => `<button data-ts="${x.ts}" class="${x.ts === ts ? 'on' : ''}" ${x.tomogram ? '' : 'disabled'}>${esc(x.name)}<b>${x.picks ? x.picks[0].toLocaleString() : '–'}</b></button>`).join('')}</div></div>` : ''}
        </div>
        <div class="panel" id="tppanel" hidden><h3>${pk.kind === 'picks' ? 'Pick' : 'Particle'} <span class="muted" id="tpid"></span></h3><table class="tn" id="tpnums"></table>
          ${pk.axis ? `<div class="row" style="margin-top:6px;flex-wrap:wrap;gap:4px"><span class="muted" style="font-size:12px">Oblique plane</span><button data-oba="across" title="the plane across its axis (its z axis; for spheres picks the membrane normal), through its centre">across its axis</button><button data-oba="along" title="a plane holding its axis, the axis pointing up">along its axis</button></div>` : ''}
          <div class="ptcl" id="tpimg"></div></div>` : ''}
      </div></div>`;
    const $ = sel => host.querySelector(sel);
    const main = $('#tmain');
    // ---- the browser's copy of the view volume (tomovol.js open): CS once its head is here
    let CS = null, csHd = null, csRaf = 0;
    const MB = b => (b / 1048576).toFixed(b < 10485760 ? 1 : 0);
    const csStatus = (extra = '') => {
      const el = $('#tcsst'), b = $('#tcsall'); if (!el) return;
      if (!CS) { el.textContent = csOn ? (csHd === false ? 'the server cuts the planes' : 'fetching…') : ''; return; }
      const V = CS.V, have = V.bricks.filter(Boolean).length, bad = CS.failed ? CS.failed.size : 0;
      if (!extra && bad && !CS.loading) extra = `${bad} of ${V.n} bricks could not be fetched (${CS.lastError}): the server cuts their planes · Load all tries again`;
      el.textContent = extra || (have === V.n ? `all ${MB(csHd.bytes)} MB here` : `${MB(CS.bytesHere())} of ${MB(csHd.bytes)} MB here${V.coarse ? '' : ' · coarse copy coming'}`);
      if (b && !CS.loading) { b.disabled = have === V.n; b.textContent = `Load all (${MB(csHd.bytes)} MB)`; }
    };
    const csChanged = () => {                       // a brick or the coarse copy came: the pictures not yet full again
      if (csRaf) return;
      csRaf = requestAnimationFrame(() => { csRaf = 0; if (!alive(host)) return; if (api2d && api2d.cs) api2d.cs(); csStatus(); });
    };
    const csKey = `${typeof PROJECT !== 'undefined' && PROJECT ? PROJECT : ''}|${info.job || j.name}|${s.name}|${dnSel}`;
    csHead.then(head => {
      if (stale()) return;
      if (!head || !head.n) { csHd = false; csStatus(); return; }
      csHd = head;
      try {
        CS = TV.open({head, key: csKey, onChange: csChanged,
          brickUrl: i => url('brick', Object.assign({ts, i, v: head.id}, dnArg)),
          coarseUrl: () => url('coarse', Object.assign({ts, v: head.id}, dnArg)),
          onStale: () => {
            if (!alive(host)) return;
            const t = STALE_AT.get(csKey) || 0, sg = host.closest('.stage');
            if (Date.now() - t > STALE_MS && sg && sg._tomoGo) { STALE_AT.set(csKey, Date.now()); sg._tomoGo('tomo'); return; }
            if (CS) CS.close();                    // (again so soon: the server's pictures from here on)
            CS = null; csHd = false; csStatus('the tomogram changes under the page: the server cuts the planes');
            if (api2d && api2d.cs) api2d.cs();
          }});
      } catch (e) { CS = null; csHd = false; }
      csStatus(); csChanged();
    });
    if ($('#tcson')) $('#tcson').onchange = e => { store('cs', e.target.checked ? '1' : '0'); const sg = host.closest('.stage'); if (sg && sg._tomoGo) sg._tomoGo('tomo'); };
    if ($('#tcsall')) $('#tcsall').onclick = async () => {
      if (!CS) return;
      const b = $('#tcsall');
      if (CS.loading) { CS.cancel(); return; }
      const budget = CS.budget;
      if (csHd.bytes > budget && !confirm(`This tomogram's view volume is ${MB(csHd.bytes)} MB, more than this browser's budget for one tomogram (${MB(budget)} MB): the tab may run short of memory. Load it all the same?`)) return;
      CS.loading = true; b.textContent = 'Cancel'; b.disabled = false;
      const t1 = performance.now();
      const ok = await CS.all((have, n, got) => csStatus(`loading: ${have} of ${n} bricks, ${MB(got)} MB fetched, ${((performance.now() - t1) / 1000).toFixed(0)} s`));
      CS.loading = false;
      csStatus(ok ? `all ${MB(csHd.bytes)} MB here (${((performance.now() - t1) / 1000).toFixed(1)} s): nothing more is fetched for it` : '');
      if (!ok && CS.failed && CS.failed.size) b.disabled = false;
      csChanged();
    };
    if ($('#tdn')) $('#tdn').onchange = e => { store(dnKey, e.target.checked ? '1' : '0'); const sg = host.closest('.stage'); if (sg && sg._tomoGo) sg._tomoGo('tomo'); };
    if ($('#tdw')) $('#tdw').onchange = e => { store(dnKey, e.target.value); const sg = host.closest('.stage'); if (sg && sg._tomoGo) sg._tomoGo('tomo'); };
    const PS = CelerisPickStyle.picks, GS = CelerisPickStyle.guides;   // the shared looks of picks and of the slice lines
    if (mem) mem.bind(host);
    if (hp) hp.bind(host);
    const onKey = e => {                             // the picking tools' keys (P S E F M, Esc, Enter, C, Delete, ⌫)
      if (!alive(host)) { document.removeEventListener('keydown', onKey); return; }
      if (/^(INPUT|SELECT|TEXTAREA)$/.test((e.target || {}).tagName || '') && e.target.type !== 'range') return;
      if (hp.key(e)) e.preventDefault();
    };
    if (hp) document.addEventListener('keydown', onKey);
    PS.bind(host); GS.bind(host); PS.on(() => redraw(), host); GS.on(() => redraw(), host);
    $('#tvnote').textContent = `${info.series}: ${info.file_shape[2]} × ${info.file_shape[1]} × ${info.file_shape[0]} voxels of ${a0.toFixed(1)} Å` + (f > 1 ? `, shown binned ${f}× (${av.toFixed(1)} Å)` : '') +
      ` · ${info.ctf && info.ctf !== 'none' ? 'CTF ' + info.ctf + ' · ' : ''}${info.other || !(info.job || '').startsWith(j.name.slice(0, 3)) ? 'tomogram of ' + info.job + ' · ' : ''}opened in ${(tLoad / 1000).toFixed(2)} s`;
    const colOf = i => {
      // score: viridis from a quarter up (its darkest blues vanish on a grey slice)
      if (st.colorBy === 'score' && sc) { const v = sc[i]; if (v == null) return [150, 150, 150]; return ramp(0.25 + 0.75 * (v - scLo) / Math.max(scHi - scLo, 1e-9)); }
      if (st.colorBy === 'half' && pk.half) return hexrgb(pk.half[i] === 2 ? '#F2B33D' : '#3CCFE0');
      if (st.colorBy === 'sphere' && pk.sphere) return pk.sphere[i] < 0 ? [160, 160, 160] : hexrgb(CAT[pk.sphere[i] % CAT.length]);
      return hexrgb(PS.get().color);
    };
    const kept = i => canTh && thr != null ? sc[i] != null && sc[i] >= thr : !pk.keep || pk.keep[i] === 1;
    const rampHtml = () => {
      if (!$('#tpramp')) return;
      if (st.colorBy === 'score' && sc) {
        const stops = [0, .25, .5, .75, 1].map(t => `rgb(${ramp(0.25 + 0.75 * t).join(',')}) ${t * 100}%`).join(',');
        $('#tpramp').innerHTML = `<div class="ramp" style="background:linear-gradient(90deg,${stops})"></div><div class="row muted" style="justify-content:space-between;font-size:11.5px"><span>${scLo.toPrecision(3)}</span><span>${scHi.toPrecision(3)}</span></div>`;
      } else if (st.colorBy === 'half') $('#tpramp').innerHTML = `<div class="row muted" style="font-size:11.5px"><span style="color:#3CCFE0">● half 1</span><span style="color:#F2B33D">● half 2</span></div>`;
      else $('#tpramp').innerHTML = '';
    };
    const countText = () => {
      if (!$('#tpcount')) return;
      const k = P.reduce((a, _, i) => a + (kept(i) ? 1 : 0), 0);
      $('#tpcount').textContent = `${k.toLocaleString()}${k !== pk.n ? ' of ' + pk.n.toLocaleString() : ''} in ${s.name}`;
    };
    const posA = (k, v) => Math.round((v * f + (f - 1) / 2) * a0 + info.origin_a[k]);
    // ---- 2D: three linked views, one scale; the crosshair (st.c) and the view centre (st.vc) in view voxels
    let cleanup = [], api2d = null, v3 = null;
    const imgCache = new Map(early);
    const REST_MS = 250;                             // a coarse plane rested on this long: its server picture asked for
    let spec = false;                                // Spectrum: the same three views, each slice's power spectrum
    const sliceImg = (axis, index) => {
      const key = `${axis}|${index}|${st.thick}|${spec}`;
      if (!imgCache.has(key)) {
        imgCache.set(key, loadImg(url(spec ? 'slicespec.png' : 'slice.png', Object.assign({ts, axis, index, thick: st.thick}, dnArg, FMT))));
        if (imgCache.size > 300) imgCache.delete(imgCache.keys().next().value);
      }
      return imgCache.get(key);
    };
    const AX = {xy: [0, 1, 2, 'z'], xz: [0, 2, 1, 'y'], yz: [2, 1, 0, 'x']};      // horizontal, vertical, slice axis
    // the spectra's wedge (tomoview.wedge_lines): per view the used tilts' traces, drawn where they spread (an axis
    // across the view: XZ for the usual y axis); the outermost two bound the data, the missing wedge lies outside them
    const W8 = info.wedge;
    const wedgeOf = v => {
      const a = W8 && W8[v]; if (!a || !a.length) return null;
      const m = Math.atan2(a.reduce((q, x) => q + Math.sin(2 * x * Math.PI / 180), 0), a.reduce((q, x) => q + Math.cos(2 * x * Math.PI / 180), 0)) * 90 / Math.PI;
      const rel = a.map(x => ((x - m + 90) % 180 + 180) % 180 - 90), lo = Math.min(...rel), hi = Math.max(...rel);
      return hi - lo < 5 ? null : {all: a, edge: [m + lo, m + hi]};
    };
    const specCaption = () => `spectrum of each slice (log, padded square) · edge: Nyquist ${(2 * av).toFixed(1)} Å` +
      (W8 ? ` · tilts ${W8.tilt_min.toFixed(0)}…${W8.tilt_max.toFixed(0)}° (${W8.n} used): missing wedge ${W8.wedge_deg.toFixed(0)}° about z · amber: its edges, faint: each tilt` : ' · no alignment: no tilt lines') + ' · wheel: slices';
    function build2d() {
      main.innerHTML = `<div class="ortho" id="orth">${['xy', 'xz', 'yz'].map(v => `<div class="ov" data-v="${v}" aria-label="${v} slice"><canvas></canvas><canvas class="o"></canvas><span class="lab"></span></div>`).join('')}</div>
        <div class="hint">${spec ? specCaption() : `${hp ? 'picking: the tool in the Pick by hand panel (Esc: Select, then a click moves the crosshair) · ' : ''}click: crosshair · wheel: slices (Shift ×5) · Ctrl+wheel: zoom · drag: pan · click a ${word.slice(0, -1)}: its numbers`}</div>`;
      const orth = $('#orth'), V = {};
      orth.querySelectorAll('.ov').forEach(el => { V[el.dataset.v] = {el, img: el.querySelector('canvas'), ovl: el.querySelector('canvas.o'), lab: el.querySelector('.lab'), image: null, idx: -1}; });
      let K = 1;                                     // CSS px per view voxel at zoom 1
      const layout = () => {
        const W = orth.clientWidth, H = orth.clientHeight, gap = 3;
        K = Math.min((W - gap) / (nx + nz), (H - gap) / (ny + nz));
        const wx = nx * K, hy = ny * K, dz = nz * K, x0 = Math.max(0, (W - gap - wx - dz) / 2);
        Object.assign(V.xy.el.style, {left: x0 + 'px', top: '0px', width: wx + 'px', height: hy + 'px'});
        Object.assign(V.yz.el.style, {left: x0 + wx + gap + 'px', top: '0px', width: dz + 'px', height: hy + 'px'});
        Object.assign(V.xz.el.style, {left: x0 + 'px', top: hy + gap + 'px', width: wx + 'px', height: dz + 'px'});
        // the help line in the empty corner right of XZ, under YZ (under the XZ view it ran into its scale bar)
        const hint = main.querySelector(':scope > .hint'), hl = x0 + wx + gap + 10;
        if (hint) Object.assign(hint.style, W - hl - 8 >= 150 && H - hy - gap >= 40
          ? {left: hl + 'px', right: '8px', top: hy + gap + 8 + 'px', bottom: 'auto'} : {left: '', right: '', top: '', bottom: ''});
      };
      const toScr = (v, ph, pv) => { const [h, vv] = AX[v], k = K * st.zoom; return [(ph - st.vc[h]) * k + V[v].el.clientWidth / 2, (pv - st.vc[vv]) * k + V[v].el.clientHeight / 2]; };
      const fromScr = (v, sx, sy) => { const [h, vv] = AX[v], k = K * st.zoom; return [st.vc[h] + (sx - V[v].el.clientWidth / 2) / k, st.vc[vv] + (sy - V[v].el.clientHeight / 2) / k]; };
      const drawView = v => {
        const o = V[v], [h, vv, sa, axn] = AX[v];
        const [W, H, g] = fitCanvas(o.img);
        g.fillStyle = '#000'; g.fillRect(0, 0, W, H);
        const k = K * st.zoom;
        if (spec) {                                  // square, in the middle of the view; no crosshair, picks or zoom
          const e = Math.min(W, H);
          if (o.image) { g.imageSmoothingEnabled = true; g.drawImage(o.image, (W - e) / 2, (H - e) / 2, e, e); }
          const [, , go] = fitCanvas(o.ovl); go.clearRect(0, 0, W, H);
          const L = wedgeOf(v);                      // the used tilts' traces: faint; the outermost two (the data's edge) amber
          if (L) {
            const line = (a, c, w, dash) => { const r = a * Math.PI / 180, dx = Math.cos(r) * e / 2, dy = Math.sin(r) * e / 2;
              go.strokeStyle = c; go.lineWidth = w; go.setLineDash(dash); go.beginPath(); go.moveTo(W / 2 - dx, H / 2 - dy); go.lineTo(W / 2 + dx, H / 2 + dy); go.stroke(); };
            L.all.forEach(a => line(a, 'rgba(60,207,224,.18)', 1, []));
            L.edge.forEach(a => line(a, '#F2B33D', 1.6, [7, 5])); go.setLineDash([]);
          }
          o.lab.textContent = `${v.toUpperCase()} spectrum · ${axn} ${posA(sa, st.c[sa])} Å`; o.hits = [];
          return;
        }
        if (o.image) {
          const [x0, y0] = toScr(v, -0.5, -0.5), ex = o.image.ext || [n3[h], n3[vv]];   // (a coarse plane: its own grid over ext voxels)
          g.imageSmoothingEnabled = k * ex[0] / (o.image.width || ex[0]) < 3;
          g.filter = filterOf(st.lp ? 0.1874 * st.lp / (av / k) : 0, st.contrast);
          g.drawImage(o.image, x0, y0, ex[0] * k, ex[1] * k);
          g.filter = 'none';
          if (mem && mem.on && o.mimg) { g.globalAlpha = mem.alpha(); g.imageSmoothingEnabled = false; g.drawImage(o.mimg, x0, y0, n3[h] * k, n3[vv] * k); g.globalAlpha = 1; }
        }
        const [, , go] = fitCanvas(o.ovl); go.clearRect(0, 0, W, H);
        const [cx, cy] = toScr(v, st.c[h], st.c[vv]);
        // the other slices: two-tone lines (pickstyle.js guides), left open where they cross so the point itself shows
        const gap = 10 + 2 * GS.get().width;
        go.beginPath(); go.moveTo(cx, 0); go.lineTo(cx, cy - gap); go.moveTo(cx, cy + gap); go.lineTo(cx, H);
        go.moveTo(0, cy); go.lineTo(cx - gap, cy); go.moveTo(cx + gap, cy); go.lineTo(W, cy); GS.stroke(go, 1);
        o.lab.textContent = `${v.toUpperCase()} · ${axn} ${posA(sa, st.c[sa])} Å`;
        o.hits = [];
        // the hand-picked shapes (web/tomopick.js) over the picks: positions in Å, the slice at the shown index
        const drawHp = () => { if (hp) hp.draw(go, v, A => { const p = CelerisTomoGeom.toV(A, info, f); return toScr(v, p[h], p[vv]); },
          {axis: axn, at: CelerisTomoGeom.toA([0, 1, 2].map(i => Math.round(st.c[i])), info, f)[sa], half: st.thick * av / 2, pxA: k / av}); };
        if (!st.picks || !P.length) return drawHp();
        const R = diam / 2 / av, fadeR = R * (1 + 2 * st.fade), halfSlab = (st.thick - 1) / 2;
        if (pk.spheres) {                                           // the spheres' sections (spheres picking): white / grey dashes
          pk.spheres.xyz.forEach((X, i) => {
            const p = [toV(X[0], 0), toV(X[1], 1), toV(X[2], 2)], r = pk.spheres.radius_a[i] / av, dd = Math.abs(p[sa] - st.c[sa]);
            if (dd >= r) return;
            const [px, py] = toScr(v, p[h], p[vv]);
            go.beginPath(); go.arc(px, py, Math.sqrt(r * r - dd * dd) * k, 0, 2 * Math.PI);
            if (pk.spheres.keep[i]) PS.stroke(go, 1, {color: '#FFFFFF', mult: 0.6, dash: [3, 4], alpha: 0.7}); else PS.dim(go, 1, {mult: 0.6, alpha: 0.5});
          });
        }
        for (let i = 0; i < P.length; i++) {
          const p = P[i], dd = Math.max(0, Math.abs(p[sa] - st.c[sa]) - halfSlab);
          if (dd > fadeR) continue;
          const [px, py] = toScr(v, p[h], p[vv]);
          if (px < -40 || py < -40 || px > W + 40 || py > H + 40) continue;
          const c = colOf(i);
          let r, a;
          if (dd < R) { r = Math.sqrt(R * R - dd * dd) * k; a = 1; } else { r = Math.max(1.5, 0.25 * R * k); a = 0.55 * (1 - (dd - R) / Math.max(fadeR - R, 1e-6)); }
          r = Math.max(r, 1.5);
          // the shared pick look: colour over a dark outline; below the threshold grey dashes; beyond the particle thinner, fading
          const col = `rgb(${c[0]},${c[1]},${c[2]})`, mult = i === st.sel ? 1.6 : dd < R ? 1 : 0.7;
          go.beginPath(); go.arc(px, py, r, 0, 2 * Math.PI);
          if (pk.axis && dd < R && r > 6) {                         // the particle's z axis, projected on this plane
            const ax3 = pk.axis[i];
            go.moveTo(px, py); go.lineTo(px + ax3[h] * r, py + ax3[vv] * r);
          }
          if (kept(i)) PS.stroke(go, 1, {color: col, mult, alpha: a}); else PS.dim(go, 1, {mult, alpha: 0.85 * a});
          if (i === st.sel) { go.strokeStyle = '#fff'; go.lineWidth = 1; go.beginPath(); go.arc(px, py, r + 4, 0, 2 * Math.PI); go.stroke(); }
          o.hits.push([i, px, py, Math.max(r, 5)]);
        }
        o.el._hits = o.hits;                          // (scripts clicking a pick find it here, as the oblique view's)
        drawHp();
      };
      // a plane cut here (tomovol.js) when the browser has its voxels: quality 3 from the bricks, 1 from the coarse copy
      // (rows of it); a server picture is 2 - kept over a coarse one of the same plane, replaced by a full one
      const clientPlane = (v, axn, idx) => {
        if (!CS || spec) return false;
        const o = V[v], same = o.idx === idx && o.thick === st.thick;
        if (same && o.q >= 3) return true;
        if (same && o.q >= 2 && !TV.planeReady(CS.V, axn, idx, st.thick)) return true;    // (a server picture kept: no partial cut)
        const p = TV.plane(CS.V, axn, idx, st.thick);
        if (!p) return false;
        const qv = p.full ? 3 : 1;
        if (same && o.q > qv) return true;
        o.image = TV.canvas(p); o.idx = idx; o.thick = st.thick; o.q = qv;
        return true;
      };
      const csWant = () => { if (CS && !spec) CS.want(TV.order(CS.V, st.c[2], st.zdir || 0)); };
      const load = v => {
        const [, , sa, axn] = AX[v], idx = Math.min(n3[sa] - 1, Math.max(0, Math.round(st.c[sa])));
        V[v].want = idx;
        const mp = mem && mem.image(axn, idx, st.thick);
        if (mp) mp.then(im => { if (V[v].want !== idx || !alive(host)) return; V[v].mimg = im; drawView(v); }); else V[v].mimg = null;
        clearTimeout(V[v].rest);
        const server = () => sliceImg(axn, idx).then(im => {
          if (V[v].want !== idx || !alive(host) || (V[v].idx === idx && V[v].thick === st.thick && V[v].q > 2)) return;
          V[v].image = im; V[v].idx = idx; V[v].thick = st.thick; V[v].q = 2; drawView(v);
        }).catch(() => {});
        if (clientPlane(v, axn, idx)) {
          // (coarse here, its bricks not yet: a plane the view rests on REST_MS comes from the server too - on a thin
          // link a 4 MB brick takes seconds, the plane's picture ~0.1 MB)
          if (V[v].q < 2) V[v].rest = setTimeout(() => { if (V[v].want === idx && V[v].q < 2 && alive(host)) server(); }, REST_MS);
          drawView(v); return;
        }
        if (V[v].idx === idx && V[v].thick === st.thick) { drawView(v); return; }
        server();
        drawView(v);
      };
      const all = () => { ['xy', 'xz', 'yz'].forEach(load); csWant(); syncCtl(); };
      const drawAll = () => { ['xy', 'xz', 'yz'].forEach(drawView); syncCtl(); };
      const ro = new ResizeObserver(() => { layout(); drawAll(); }); ro.observe(orth);
      cleanup.push(() => ro.disconnect());
      layout();
      Object.entries(V).forEach(([v, o]) => {
        let down = null;
        o.el.onpointerdown = e => { if (spec) return; down = {x: e.clientX, y: e.clientY, vc: st.vc.slice(), moved: false}; try { o.el.setPointerCapture(e.pointerId); } catch (er) {} };
        o.el.onpointermove = e => {
          if (!down) return;
          const dx = e.clientX - down.x, dy = e.clientY - down.y;
          if (Math.hypot(dx, dy) > 4) down.moved = true;
          if (!down.moved) return;
          const [h, vv] = AX[v], k = K * st.zoom;
          st.vc = down.vc.slice(); st.vc[h] -= dx / k; st.vc[vv] -= dy / k;
          drawAll();
        };
        o.el.onpointerup = e => {
          const dn = down; down = null;
          if (!dn || dn.moved) return;
          const r = o.el.getBoundingClientRect(), sx = e.clientX - r.left, sy = e.clientY - r.top;
          if (hp && !spec) {                                         // a picking tool takes the click (Å, at the shown slice)
            const [ph, pv] = fromScr(v, sx, sy), [h, vv, sa] = AX[v], c = st.c.map(x => Math.round(x));
            c[h] = Math.min(n3[h] - 1, Math.max(0, ph)); c[vv] = Math.min(n3[vv] - 1, Math.max(0, pv)); c[sa] = Math.min(n3[sa] - 1, Math.max(0, c[sa]));
            if (hp && hp.click(v, CelerisTomoGeom.toA(c, info, f), e)) return;
          }
          const hit = (o.hits || []).filter(([, px, py, rr]) => Math.hypot(px - sx, py - sy) <= rr).sort((a, b) => Math.hypot(a[1] - sx, a[2] - sy) - Math.hypot(b[1] - sx, b[2] - sy))[0];
          if (hit) { select(hit[0], false); return; }
          const [ph, pv] = fromScr(v, sx, sy), [h, vv] = AX[v];
          st.c[h] = Math.min(n3[h] - 1, Math.max(0, ph)); st.c[vv] = Math.min(n3[vv] - 1, Math.max(0, pv));
          all();
        };
        o.el.addEventListener('wheel', e => {
          e.preventDefault();
          if ((e.ctrlKey || e.metaKey) && !spec) {                  // zoom about the pointer
            const r = o.el.getBoundingClientRect(), sx = e.clientX - r.left, sy = e.clientY - r.top, [ph, pv] = fromScr(v, sx, sy), [h, vv] = AX[v];
            st.zoom = Math.min(24, Math.max(1, st.zoom * (e.deltaY < 0 ? 1.18 : 1 / 1.18)));
            const k = K * st.zoom;
            st.vc[h] = ph - (sx - o.el.clientWidth / 2) / k; st.vc[vv] = pv - (sy - o.el.clientHeight / 2) / k;
            if (st.zoom === 1) st.vc = [(nx - 1) / 2, (ny - 1) / 2, (nz - 1) / 2];
            drawAll(); return;
          }
          const sa = AX[v][2];
          st.c[sa] = Math.min(n3[sa] - 1, Math.max(0, Math.round(st.c[sa]) + Math.sign(e.deltaY) * (e.shiftKey ? 5 : 1)));
          if (sa === 2) st.zdir = Math.sign(e.deltaY);         // (the bricks ahead of the scroll fetched first)
          load(v); ['xy', 'xz', 'yz'].filter(x => x !== v).forEach(drawView); csWant(); syncCtl();
        }, {passive: false});
      });
      // a brick came: every view whose picture is not full yet cut again (y / x planes take its rows as it comes)
      // (the views' REST_MS timers left running: bricks coming every few ms during Load all must not keep a coarse
      // plane from its server picture); no copy any more (onStale): every view from the server
      const cs = () => {
        if (spec) return;
        if (!CS) { ['xy', 'xz', 'yz'].forEach(v => { V[v].idx = -1; V[v].q = 0; load(v); }); return; }
        ['xy', 'xz', 'yz'].forEach(v => { const o = V[v]; if (o.q >= 3 || o.want == null) return; if (clientPlane(v, AX[v][3], o.want)) drawView(v); });
        csWant();
      };
      api2d = {all, drawAll, cs, center: () => { st.vc = st.c.slice(); }};
      // the micrograph tools (web/mictools.js) on each slice: measure, scale bar, save image; this page's own zoom
      // (Ctrl+wheel, drag); Å from the view's corner (view voxel i at i av)
      if (window.CelerisMicTools && !spec) ['xy', 'xz', 'yz'].forEach(v => {
        const o = V[v], [h, vv] = AX[v], k = () => K * st.zoom;
        // Save image: a server picture shown (WebP) is fetched again as PNG and drawn first, so the file is exact
        const savePng = () => {
          if (o.q !== 2 || FMT.fmt === 'png') return null;
          const idx = o.idx, th = o.thick;
          return loadImg(url('slice.png', Object.assign({ts, axis: AX[v][3], index: idx, thick: th}, dnArg, PNG))).then(im => {
            if (o.idx === idx && o.thick === th && o.q === 2) { o.image = im; drawView(v); }
          }).catch(() => {});
        };
        const t = CelerisMicTools.attach({el: o.ovl, host: o.el, layers: [], stack: [o.img, o.ovl], beforeSave: savePng,
          noKeys: hp ? ['m', 'f', 'escape', 'backspace', 'delete'] : [],     // (the picking tools' keys: M surface, F filament)
          name: () => [j.name, s.name, v + Math.round(st.c[AX[v][2]])],
          key: () => `${j.name}:${s.name}:${v}:${Math.round(st.c[AX[v][2]])}`,
          map: () => { const W = o.el.clientWidth, H = o.el.clientHeight, d = o.ovl.width / Math.max(1, W); return W ? {k: d * k() / av, x0: (st.vc[h] - W / 2 / k()) * av, y0: (st.vc[vv] - H / 2 / k()) * av} : null; },
          zoom: {
            by: (fz, cx, cy) => {
              const r = o.el.getBoundingClientRect(), sx = (cx ?? r.left + r.width / 2) - r.left, sy = (cy ?? r.top + r.height / 2) - r.top, [ph, pv] = fromScr(v, sx, sy);
              st.zoom = Math.min(24, Math.max(1, st.zoom * fz));
              st.vc[h] = ph - (sx - o.el.clientWidth / 2) / k(); st.vc[vv] = pv - (sy - o.el.clientHeight / 2) / k();
              if (st.zoom === 1) st.vc = [(nx - 1) / 2, (ny - 1) / 2, (nz - 1) / 2];
              drawAll();
            },
            pan: (dx, dy) => { st.vc[h] -= dx / k(); st.vc[vv] -= dy / k(); drawAll(); },
            reset: () => { st.zoom = 1; st.vc = [(nx - 1) / 2, (ny - 1) / 2, (nz - 1) / 2]; drawAll(); }, level: () => st.zoom}});
        if (t) cleanup.push(() => t.detach());
      });
      all();
    }

    // ---- Oblique: one plane at any angle through the crosshair st.c (web/tomoslice.js: frame, picture, inset); the
    // server samples it from the view volume (tomoview.slice_oblique) at the pixels the page computed
    const TS = window.CelerisTomoSlice;
    const DRAG_MS = 150, SLOW_MS = 30;               // oblique: moves this close are a drag; a full cut this slow is halved then
    function buildOb() {
      if (!TS) { main.innerHTML = '<div class="warn">the oblique slicer is not loaded</div>'; return; }
      main.innerHTML = `<div class="ortho" id="orth"><div class="ov" data-v="ob" aria-label="oblique slice" style="left:0;top:0;width:100%;height:100%"><canvas></canvas><canvas class="o"></canvas><span class="lab"></span><canvas class="tins" aria-hidden="true"></canvas></div></div>
        <div class="hint">click: crosshair · wheel: along the normal (Shift ×5) · Ctrl+wheel: zoom · drag: pan · click a ${word.slice(0, -1)}: its numbers</div>`;
      const el = $('#orth .ov'), cv = el.querySelector('canvas'), ovl = el.querySelector('canvas.o'), lab = el.querySelector('.lab'), ins = el.querySelector('canvas.tins');
      let M = TS.frame(...st.ob), img = null, busy = false, want = null, seq = 0, lastMs = 0, hits = [];
      const K = () => Math.min(el.clientWidth / nx, el.clientHeight / ny);    // CSS px per view voxel at zoom 1 (as the XY plane fits)
      const scr = (a, b) => { const k = K() * st.zoom; return [el.clientWidth / 2 + (a - st.obp[0]) * k, el.clientHeight / 2 + (b - st.obp[1]) * k]; };
      const unscr = (x, y) => { const k = K() * st.zoom; return [st.obp[0] + (x - el.clientWidth / 2) / k, st.obp[1] + (y - el.clientHeight / 2) / k]; };
      const clampC = X => X.map((x, k) => Math.min(n3[k] - 1, Math.max(0, x)));
      const fetchNext = () => {
        if (busy || !want) return;
        const w = want; want = null; busy = true;
        const t1 = performance.now(), my = ++seq;
        loadImg(url('oblique.png', Object.assign({ts, cx: w.c[0].toFixed(2), cy: w.c[1].toFixed(2), cz: w.c[2].toFixed(2), rot: w.ang[0], tilt: w.ang[1], psi: w.ang[2], thick: st.thick}, w.r, dnArg, FMT)))
          // (only an answer for the plane wanted now, or one newer than the picture shown: tomovol.js accept)
          .then(im => { if (!alive(host) || !accept(img, w, cur)) return; img = {im, c: w.c, ang: w.ang, r: w.r, q: 2, key: w.key, gen: w.gen}; lastMs = performance.now() - t1; draw(); el._shown = {ang: w.ang, t: performance.now(), q: 2}; })
          .catch(() => {}).finally(() => { busy = false; if (my === seq) fetchNext(); });
      };
      // cut here (tomovol.js oblique) once a frame, the latest plane wanted: from the bricks when they hold every plane
      // it reads (quality 3), else from the coarse copy (1) while they come, nearest the centre first; a server picture
      // (2) only while the browser has neither
      let obRaf = 0, cur = null, obGen = 0, lastLoad = 0, fullMs = 0, obRest = 0;
      const accept = TV ? TV.accept : (im, w, c) => !!c && w.key === c.key;
      const client = () => {
        if (obRaf || !CS) return !!CS && !!CS.V.coarse;
        obRaf = requestAnimationFrame(() => {
          obRaf = 0;
          const w = cur; if (!w || !alive(host)) return;
          const t1 = performance.now(), F = TS.frame(...w.ang);
          const same = img && img.key === w.key;
          if (same && img.q >= 3) return;
          // while the plane moves (loads less than DRAG_MS apart) and a full cut takes long here (> SLOW_MS: thick
          // slabs, big planes - on the page's main thread), every other pixel (step x 2: a quarter of the work), then
          // the full cut once it rests
          const drag = w.moving && fullMs > SLOW_MS;
          const r = drag ? TS.rect(w.c, F, n3, 2048, w.r.step * 2) || w.r : w.r;
          if (drag && same && img.q >= 2.5) return;
          const p = TV.oblique(CS.V, w.c, F, st.thick, r);
          if (!p) { want = w; fetchNext(); return; }
          if (p.need.length) { const bc = TV.brickOf(CS.V, Math.round(w.c[2])); CS.want(p.need.slice().sort((a, b) => Math.abs(a - bc) - Math.abs(b - bc))); }
          const qv = p.full ? (r === w.r ? 3 : 2.5) : 1;
          if (same && img.q > qv) return;
          img = {im: TV.canvas(p), c: w.c, ang: w.ang, r, q: qv, key: w.key, gen: w.gen}; lastMs = performance.now() - t1;
          if (qv === 3) fullMs = lastMs;
          if (qv === 2.5) { clearTimeout(obRest); obRest = setTimeout(() => { if (cur === w && alive(host)) { w.moving = false; client(); } }, DRAG_MS + 30); }
          draw(); el._shown = {ang: w.ang, t: performance.now(), q: qv};      // (q: scripts/tomo_remote_bench.py)
          // (coarse: the server's picture asked for at once - one request out at a time, the latest plane wanted
          // (fetchNext), so a drag costs one picture per round trip - and kept until the full cut replaces it)
          if (qv < 2) { want = w; fetchNext(); }
        });
        return true;
      };
      const load = () => {
        M = TS.frame(...st.ob);
        const pxv = K() * st.zoom * Math.min(window.devicePixelRatio || 1, 2);   // device px per view voxel
        const r = TS.rect(st.c, M, n3, 2048, pxv >= 0.8 ? 1 : pxv >= 0.4 ? 2 : 4);
        if (r) {
          const key = JSON.stringify([st.c, st.ob, r, st.thick]);
          if (!cur || cur.key !== key) {
            const now = performance.now();
            cur = {c: st.c.slice(), ang: st.ob.slice(), r, key, gen: ++obGen, moving: now - lastLoad < DRAG_MS}; lastLoad = now;
          }
          if (!(CS && CS.V.coarse && client())) { want = cur; fetchNext(); }
        } else img = null;
        draw();
      };
      const drawInset = () => {
        const [W, H, g] = fitCanvas(ins); g.clearRect(0, 0, W, H);
        const I = TS.inset(n3, Math.min(W, H));
        g.fillStyle = 'rgba(0,0,0,.45)'; g.fillRect(0, 0, W, H);
        g.strokeStyle = 'rgba(220,220,220,.55)'; g.lineWidth = 1; g.beginPath();
        I.edges.forEach(([p, q]) => { const a = I.proj(p), b = I.proj(q); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); }); g.stroke();
        const poly = TS.polygon(st.c, M, n3);
        if (poly.length) {
          g.beginPath(); poly.forEach((X, i) => { const p = I.proj(X); i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]); }); g.closePath();
          g.fillStyle = 'rgba(242,179,61,.35)'; g.fill(); g.strokeStyle = '#F2B33D'; g.lineWidth = 1.4; g.stroke();
        }
        const c = I.proj(st.c), L = 0.18 * Math.max(...n3), e = I.proj(st.c.map((x, k) => x + M.n[k] * L));
        g.strokeStyle = '#3CCFE0'; g.lineWidth = 1.6; g.beginPath(); g.moveTo(c[0], c[1]); g.lineTo(e[0], e[1]); g.stroke();
        g.fillStyle = '#fff'; g.beginPath(); g.arc(c[0], c[1], 2.5, 0, 2 * Math.PI); g.fill();
        g.fillStyle = '#bbb'; g.font = '10px sans-serif';
        [['x', [n3[0] - 1, 0, 0]], ['y', [0, n3[1] - 1, 0]], ['z', [0, 0, n3[2] - 1]]].forEach(([t, X]) => { const p = I.proj(X); g.fillText(t, p[0] + 3, p[1] - 2); });
      };
      const draw = () => {
        const [W, H, g] = fitCanvas(cv);
        g.fillStyle = '#000'; g.fillRect(0, 0, W, H);
        const k = K() * st.zoom;
        if (img) {                                     // placed by its own centre (a stale picture moves with the view until the new one comes)
          const o = TS.toPlane(img.c, st.c, M), r = img.r, [x0, y0] = scr(o[0] + r.a0 - r.step / 2, o[1] + r.b0 - r.step / 2);
          g.imageSmoothingEnabled = k * r.step < 3;
          g.filter = filterOf(st.lp ? 0.1874 * st.lp / (av / k) : 0, st.contrast);
          g.drawImage(img.im, x0, y0, r.w * r.step * k, r.h * r.step * k);
          g.filter = 'none';
        }
        const [, , go] = fitCanvas(ovl); go.clearRect(0, 0, W, H);
        const [cx, cy] = scr(0, 0), gap = 10 + 2 * GS.get().width;
        go.beginPath(); go.moveTo(cx, 0); go.lineTo(cx, cy - gap); go.moveTo(cx, cy + gap); go.lineTo(cx, H);
        go.moveTo(0, cy); go.lineTo(cx - gap, cy); go.moveTo(cx + gap, cy); go.lineTo(W, cy); GS.stroke(go, 1);
        const a = st.ob.map(x => Math.round(x));
        lab.textContent = `oblique · direction ${a[0]}°, tilt ${a[1]}°, turn ${a[2]}° · centre ${posA(0, st.c[0])}, ${posA(1, st.c[1])}, ${posA(2, st.c[2])} Å` + (lastMs ? ` · ${Math.round(lastMs)} ms` : '');
        hits = [];
        if (st.picks && P.length) {
          const R = diam / 2 / av, fadeR = R * (1 + 2 * st.fade), halfSlab = (st.thick - 1) / 2;
          for (let i = 0; i < P.length; i++) {
            const q = TS.toPlane(P[i], st.c, M), dd = Math.max(0, Math.abs(q[2]) - halfSlab);
            if (dd > fadeR) continue;
            const [px, py] = scr(q[0], q[1]);
            if (px < -40 || py < -40 || px > W + 40 || py > H + 40) continue;
            const c = colOf(i);
            let r, al;
            if (dd < R) { r = Math.sqrt(R * R - dd * dd) * k; al = 1; } else { r = Math.max(1.5, 0.25 * R * k); al = 0.55 * (1 - (dd - R) / Math.max(fadeR - R, 1e-6)); }
            r = Math.max(r, 1.5);
            const col = `rgb(${c[0]},${c[1]},${c[2]})`, mult = i === st.sel ? 1.6 : dd < R ? 1 : 0.7;
            go.beginPath(); go.arc(px, py, r, 0, 2 * Math.PI);
            if (pk.axis && dd < R && r > 6) { const ax = pk.axis[i]; go.moveTo(px, py); go.lineTo(px + TS.dot(ax, M.u) * r, py + TS.dot(ax, M.v) * r); }
            if (kept(i)) PS.stroke(go, 1, {color: col, mult, alpha: al}); else PS.dim(go, 1, {mult, alpha: 0.85 * al});
            if (i === st.sel) { go.strokeStyle = '#fff'; go.lineWidth = 1; go.beginPath(); go.arc(px, py, r + 4, 0, 2 * Math.PI); go.stroke(); }
            hits.push([i, px, py, Math.max(r, 5)]);
          }
        }
        el._hits = hits;                               // (scripts/tomoslice_check.py clicks a pick by it)
        drawInset();
        syncCtl();
      };
      const setAngles = (ang, keep) => {
        st.ob = ang.map(x => Math.round(x * 100) / 100); store('obang', JSON.stringify(st.ob));
        if (!keep) st.obp = [0, 0];
        load();
      };
      const lineUp = how => {                          // the chosen pick's axis: the plane across or along it, through its centre
        if (st.sel < 0 || !pk.axis) return;
        const F = how === 'along' ? TS.along(pk.axis[st.sel], M) : TS.across(pk.axis[st.sel], M), A = TS.angles(F);
        st.c = clampC(P[st.sel]); setAngles([A.rot, A.tilt, A.psi]);
      };
      const ro = new ResizeObserver(() => draw()); ro.observe(el);
      cleanup.push(() => ro.disconnect());
      let down = null;
      el.onpointerdown = e => { down = {x: e.clientX, y: e.clientY, p: st.obp.slice(), moved: false}; try { el.setPointerCapture(e.pointerId); } catch (er) {} };
      el.onpointermove = e => {
        if (!down) return;
        const dx = e.clientX - down.x, dy = e.clientY - down.y;
        if (Math.hypot(dx, dy) > 4) down.moved = true;
        if (!down.moved) return;
        const k = K() * st.zoom; st.obp = [down.p[0] - dx / k, down.p[1] - dy / k]; draw();
      };
      el.onpointerup = e => {
        const dn = down; down = null;
        if (!dn || dn.moved) return;
        const r = el.getBoundingClientRect(), sx = e.clientX - r.left, sy = e.clientY - r.top;
        const hit = hits.filter(([, px, py, rr]) => Math.hypot(px - sx, py - sy) <= rr).sort((a, b) => Math.hypot(a[1] - sx, a[2] - sy) - Math.hypot(b[1] - sx, b[2] - sy))[0];
        if (hit) { select(hit[0], false); return; }
        const [a, b] = unscr(sx, sy), c2 = clampC(TS.fromPlane(a, b, st.c, M)), d = TS.toPlane(c2, st.c, M);
        st.c = c2; st.obp = [st.obp[0] - d[0], st.obp[1] - d[1]];        // the clicked point stays where it is on the screen
        load();
      };
      el.addEventListener('wheel', e => {
        e.preventDefault();
        if (e.ctrlKey || e.metaKey) {                  // zoom about the pointer
          const r = el.getBoundingClientRect(), sx = e.clientX - r.left, sy = e.clientY - r.top, [a, b] = unscr(sx, sy);
          st.zoom = Math.min(24, Math.max(0.4, st.zoom * (e.deltaY < 0 ? 1.18 : 1 / 1.18)));
          const k = K() * st.zoom; st.obp = [a - (sx - el.clientWidth / 2) / k, b - (sy - el.clientHeight / 2) / k];
          draw(); return;
        }
        const s = Math.sign(e.deltaY) * (e.shiftKey ? 5 : 1);
        st.c = clampC(st.c.map((x, k) => x + M.n[k] * s)); load();
      }, {passive: false});
      host.querySelectorAll('[data-obp]').forEach(b => b.onclick = () => setAngles(TS.PRESETS[b.dataset.obp]));
      [['tobr', 0], ['tobt', 1], ['tobp', 2]].forEach(([id, k]) => { $('#' + id).oninput = e => { const a = st.ob.slice(); a[k] = +e.target.value; setAngles(a, true); }; });
      const fit = () => {                              // the whole plane in view
        const R = TS.rect(st.c, M, n3, 4096, 1); if (!R) return;
        const W = el.clientWidth, H = el.clientHeight, sa = R.w * R.step, sb = R.h * R.step;
        st.zoom = Math.min(24, Math.max(0.4, Math.min(W / sa, H / sb) * 0.98 / K()));
        st.obp = [R.a0 + sa / 2, R.b0 + sb / 2]; load();
      };
      api2d = {all: load, drawAll: draw, lineUp, cs: () => {                    // (cut again once the bricks it reads are all here: a coarse one stays the same until then)
          if (cur && !CS) { if (img && img.q > 2) img.q = 2; want = cur; fetchNext(); return; }      // (no copy any more: onStale)
          if (!cur || !CS || (img && img.key === cur.key && img.q >= 3)) return;
          const [z0, z1] = TV.obliqueZ(CS.V, cur.c, TS.frame(...cur.ang), st.thick, cur.r);
          let all = true; for (let b = TV.brickOf(CS.V, z0); b <= TV.brickOf(CS.V, z1); b++) if (!CS.V.bricks[b]) all = false;
          if (all || !(img && img.key === cur.key)) client();
        }, zoomTo: z => { st.zoom = Math.min(24, Math.max(0.4, z)); load(); }, fit,
               center: () => { st.obp = [0, 0]; }};
      load();
    }
    const syncCtl = () => {
      [['tz', 2], ['ty', 1], ['tx', 0]].forEach(([id, k]) => { $('#' + id).value = Math.round(st.c[k]); $('#' + id + 'v').textContent = `${posA(k, st.c[k])} Å`; });
      $('#tth').value = st.thick; $('#tthv').textContent = st.thick > 1 ? `${Math.round(st.thick * av)} Å` : 'one';
      $('#tlp2').value = st.lp; $('#tlpv2').textContent = st.lp ? st.lp + ' Å' : 'off';
      $('#tct2').value = st.contrast;
      $('#tvstat').textContent = `${Math.round(st.zoom * 100)} %`;
      [['tobr', 0], ['tobt', 1], ['tobp', 2]].forEach(([id, k]) => { $('#' + id).value = st.ob[k]; $('#' + id + 'v').textContent = `${Math.round(st.ob[k])}°`; });
      host.querySelectorAll('#tobctl [data-oba]').forEach(b => { b.disabled = st.sel < 0; });
    };
    [['tz', 2], ['ty', 1], ['tx', 0]].forEach(([id, k]) => { $('#' + id).oninput = e => { st.c[k] = +e.target.value; if (api2d) api2d.all(); }; });
    $('#tth').oninput = e => { st.thick = +e.target.value; store('thick', st.thick); if (api2d) api2d.all(); };
    $('#tlp2').oninput = e => { st.lp = +e.target.value; store('tlp', st.lp); if (api2d) api2d.drawAll(); };
    $('#tct2').oninput = e => { st.contrast = +e.target.value; store('tct', st.contrast); if (api2d) api2d.drawAll(); };
    stepper(host.querySelectorAll('#t2dctl input[type=range], #tobctl input[type=range]'));
    ['tobr', 'tobt', 'tobp'].forEach(id => { $('#' + id).ondblclick = e => { e.target.value = 0; e.target.dispatchEvent(new Event('input')); }; });
    const zoomTo = z => { if (api2d && api2d.zoomTo) { if (z === 1 && api2d.fit) api2d.fit(); else api2d.zoomTo(z); return; } st.zoom = Math.min(24, Math.max(1, z)); if (st.zoom === 1) st.vc = [(nx - 1) / 2, (ny - 1) / 2, (nz - 1) / 2]; else if (api2d && z > 1) st.vc = st.vc.map((x, k) => x + (st.c[k] - x) * 0.5); if (api2d) api2d.drawAll(); };
    $('#tzi').onclick = () => zoomTo(st.zoom * 1.5); $('#tzo').onclick = () => zoomTo(st.zoom / 1.5); $('#tzf').onclick = () => zoomTo(1);
    const redraw = () => { if (api2d) api2d.drawAll(); if (v3) v3.redraw(); countText(); };
    // ---- one pick: its numbers, its tilt images; the slices centred on it
    function select(i, center = true) {
      st.sel = i;
      const pnl = $('#tppanel'); if (!pnl) return;
      pnl.hidden = false;
      const [x, y, z] = pk.xyz[i];
      const rows = [['Position x, y, z', `${num(x)}, ${num(y)}, ${num(z)} Å`]];
      if (sc) rows.push([pk.kind === 'refined' ? 'Refinement fit' : 'Score', sc[i] == null ? '–' : (+sc[i]).toPrecision(4)]);
      rows.push([canTh ? 'Above the threshold' : 'Kept', kept(i) ? 'yes' : 'no']);
      if (pk.angles) rows.push(['Angles rot, tilt, psi', pk.angles[i].map(v => v.toFixed(1)).join(', ') + '°']);
      if (pk.sub_angles && pk.sub_angles[i].some(v => v)) rows.push(['Subtomogram angles', pk.sub_angles[i].map(v => v.toFixed(1)).join(', ') + '°']);
      if (pk.origin_a) rows.push(['Refined origin', pk.origin_a[i].map(v => v.toFixed(1)).join(', ') + ' Å']);
      if (pk.half) rows.push(['Half set', pk.half[i] || '–']);
      if (pk.sphere && pk.sphere[i] >= 0) rows.push(['Sphere', pk.sphere[i]]);
      if (pk.frames) rows.push(['Tilt images', pk.frames[i]]);
      $('#tpnums').innerHTML = rows.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join('');
      $('#tpid').textContent = `${s.name} · ${i + 1} of ${pk.n.toLocaleString()}`;
      $('#tpimg').innerHTML = pk.kind !== 'picks' ? `<div class="muted" style="font-size:12px;margin-top:6px">its extracted tilt images (the lowest tilts; low-passed to 20 Å)</div><img alt="the particle's tilt images" src="${url('particle.png', {uid: pk.uid[i]})}" onerror="this.replaceWith(Object.assign(document.createElement('span'),{className:'muted',textContent:'no extracted images'}))">` : '';
      st.c = P[i].map((v, k) => Math.min(n3[k] - 1, Math.max(0, v)));
      if (center) { st.vc = st.c.slice(); st.obp = [0, 0]; st.zoom = Math.max(st.zoom, 3); }
      if (api2d) api2d.all(); if (v3) v3.redraw();
    }
    // ---- threshold (TomoPick): a new pick job
    if (canTh) {
      const h = await api(q('hist', {ts})).catch(() => null);
      if (stale()) return () => { cleanup.forEach(fn => fn()); };
      const toVal = x => scLo + x / 1000 * (scHi - scLo), toX = v => Math.round((v - scLo) / Math.max(scHi - scLo, 1e-12) * 1000);
      const orig = pk.threshold;
      const histPlot = async () => {
        if (!h || !h.edges) return;
        const Pl = await CelerisPlots.plotly();
        if (!alive(host) || !$('#thist')) return;
        const T = ctx.theme(), css = ctx.css, mid = h.edges.slice(0, -1).map((e, i) => (e + h.edges[i + 1]) / 2);
        await Pl.react($('#thist'), [{x: mid, y: h.kept.map((k, i) => k + h.other[i]), type: 'bar', marker: {color: mid.map(m => m >= thr ? css('--s1') : css('--ink3'))}, hovertemplate: '%{x:.3g}: %{y}<extra></extra>'}],
          ctx.plotLayout(T, '', {height: $('#thist').clientHeight || 120, margin: {l: 36, r: 6, t: 4, b: 24}, showlegend: false, bargap: 0, yaxis: {type: 'log', dtick: 1, title: {text: ''}}, xaxis: {title: {text: ''}},   // (decades only: Plotly's 2 / 5 / 6 ... between them stood on each other in 120 px)
            shapes: [{type: 'line', x0: thr, x1: thr, yref: 'paper', y0: 0, y1: 1, line: {color: css('--you'), width: 2}}]}), {displayModeBar: false, responsive: true});
      };
      const thText = () => {
        $('#tthv2').textContent = (+thr).toPrecision(3);
        const k = sc.filter(v => v != null && v >= thr).length;
        $('#tthn').textContent = `${k.toLocaleString()} of ${pk.n.toLocaleString()} in ${s.name}`;
        $('#tthgo').disabled = orig != null && Math.abs(thr - orig) < 1e-9;
        if ($('#tthhere')) $('#tthhere').disabled = $('#tthgo').disabled;
      };
      const PT = window.CelerisPickThreshold;
      if ($('#tthhere') && PT) {
        api('/api/project/pickthreshold?job=' + encodeURIComponent(j.name)).then(ts => { if (alive(host) && $('#tthst')) $('#tthst').innerHTML = PT.status(ts, 4).replace(/micrograph/g, 'tilt series'); }).catch(() => {});
        $('#tthhere').onclick = async () => {
          $('#tthhere').disabled = true;
          try {
            const r = await PT.apply(api, {job: j.name, threshold: thr}, $('#tthch'), 'TomoPick');
            if (r && ctx.open) ctx.open(r.new ? r.job : j.name);
          } catch (e) { alert(e.message); $('#tthhere').disabled = false; }
        };
      }
      $('#tth2').value = toX(thr);
      $('#tth2').oninput = e => { thr = toVal(+e.target.value); thText(); redraw(); clearTimeout($('#tth2')._t); $('#tth2')._t = setTimeout(histPlot, 100); };
      $('#tthgo').onclick = async () => {
        $('#tthgo').disabled = true;
        try { const r = await api('/api/project/tomo/rethreshold', {job: j.name, threshold: thr, label: ''}); if (ctx.open) ctx.open(r.job); }
        catch (e) { alert(e.message); $('#tthgo').disabled = false; }
      };
      thText(); histPlot();
    }
    if ($('#tpon')) {
      $('#tpon').checked = st.picks; $('#tpon').onchange = e => { st.picks = e.target.checked; store('picks', st.picks ? '1' : '0'); redraw(); };
      $('#tpcol').value = st.colorBy; $('#tpcol').onchange = e => { st.colorBy = e.target.value; store('colorby', st.colorBy); rampHtml(); redraw(); };
      const ft = () => { $('#tpfv').textContent = st.fade ? st.fade + '×' : 'off'; };
      $('#tpf').value = st.fade; ft(); $('#tpf').oninput = e => { st.fade = +e.target.value; store('fade', st.fade); ft(); redraw(); };
      host.querySelectorAll('.counts button').forEach(b => b.onclick = () => { const stg = host.closest('.stage'); if (stg && stg._tomoGo) stg._tomoGo('tomo', +b.dataset.ts); });
      rampHtml(); countText();
    }
    // ---- 3D: the binned tomogram in volume.js, the picks as sticks along their z axis
    async function build3d() {
      main.innerHTML = `<div class="v3wrap"><canvas id="t3c" aria-label="tomogram in 3D"></canvas><canvas class="ovl" id="t3o" aria-hidden="true"></canvas>
        <div class="hint">drag to rotate · shift-drag to move · wheel to zoom · double-click to reset</div><div id="t3i" style="position:absolute;right:8px;top:6px;font-size:11.5px;color:#ccc;text-shadow:0 0 3px #000"></div></div>`;
      if (!window.CelerisVolume) { main.innerHTML = '<div class="warn">the 3D viewer is not loaded</div>'; return; }
      let vw;
      try { vw = CelerisVolume.create($('#t3c')); } catch (e) { main.innerHTML = `<div class="warn">${esc(e.message)}</div>`; return; }
      v3 = {redraw: () => {}, dispose: () => { vw.onFrame = null; vw.dispose(); }};
      $('#t3i').textContent = 'loading…';
      const t1 = performance.now();
      const r = await fetch(url('volume', Object.assign({ts, size: 256}, dnArg)));
      if (!r.ok) { $('#t3i').textContent = await r.text(); return; }
      const ab = await r.arrayBuffer();
      if (!alive(host) || !$('#t3c')) return;
      const hd = await vw.load(ab);
      if (!hd) return;                 // (the view was disposed - 3D left for the slices - or lost its context meanwhile)
      vw.setStyle('default'); vw.setLighting('soft');
      $('#t3i').textContent = `${hd.shape[2]} × ${hd.shape[1]} × ${hd.shape[0]} at ${hd.apix.toFixed(0)} Å, smoothed to ${hd.smooth_a} Å · ${((performance.now() - t1) / 1000).toFixed(2)} s`;
      const lv = $('#t3l'), set = x => { vw.setLevel(hd.min + x / 1000 * (hd.max - hd.min)); $('#t3lv').textContent = (x / 10).toFixed(0) + ' %'; };
      lv.value = Math.round((hd.level - hd.min) / (hd.max - hd.min) * 1000); set(+lv.value);
      lv.oninput = e => set(+e.target.value);
      const cut = () => vw.setCut($('#t3cut').value, +$('#t3k').value / 1000);
      $('#t3cut').onchange = cut; $('#t3k').oninput = cut;
      host.querySelectorAll('[data-ax]').forEach(b => b.onclick = () => vw.view(b.dataset.ax));
      vw.view('z');
      const ovc = $('#t3o');
      let depth = null, depthKey = '';
      const drawPicks = () => {
        if (!alive(host) || !document.contains(ovc)) return;
        const [W, H, g] = fitCanvas(ovc); g.clearRect(0, 0, W, H);
        if ((!st.picks || !P.length) && !mem) return;
        const cam = vw.camera(); if (!cam || !cam.w) return;
        // behind the surface (the settled view's depth, as modeloverlay.js): drawn faint
        const key = JSON.stringify([cam.rot, cam.dist, cam.pan, cam.w, cam.h, $('#t3l').value, $('#t3cut').value, $('#t3k').value]);
        if (!cam.moving && depthKey !== key) { depth = vw.readDepth(); depthKey = key; }
        const dep = !cam.moving && depthKey === key ? depth : null;
        const behind = p => {
          if (!dep) return false;
          const x = Math.floor(p[0] * dep.w / W), y = dep.h - 1 - Math.floor(p[1] * dep.h / H);
          if (x < 0 || y < 0 || x >= dep.w || y >= dep.h) return false;
          const a = dep.data[4 * (y * dep.w + x) + 3];
          return a < 254 && p[2] > a / 255 + 0.01;
        };
        const sh = hd.shape, m = Math.max(...sh), ext = [sh[2] / m, sh[1] / m, sh[0] / m], cz = hd.crop_size, R = cam.rot, asp = cam.w / cam.h;
        const proj = X => {                                         // file voxels -> CSS px (volume.js camera)
          const px = ((X[0] + 0.5) / cz[2] - 0.5) * ext[0], py = ((X[1] + 0.5) / cz[1] - 0.5) * ext[1], pz = ((X[2] + 0.5) / cz[0] - 0.5) * ext[2];
          const c0 = R[0] * px + R[1] * py + R[2] * pz, c1 = R[3] * px + R[4] * py + R[5] * pz, c2 = R[6] * px + R[7] * py + R[8] * pz;
          const tp = (cam.dist - c2) / (cam.focal || 1.8); if (tp <= 1e-4) return null;
          const ux = (c0 + cam.pan[0]) / (tp * asp), uy = (c1 + cam.pan[1]) / tp;
          return [(ux + 1) / 2 * W, (1 - uy) / 2 * H, (tp * Math.hypot(ux * asp, uy, cam.focal || 1.8) - cam.dist + 1) / 2];
        };
        if (mem) mem.draw3d(g, X => proj(X.map((A, k) => (A - info.origin_a[k]) / a0)), behind);
        if (!st.picks || !P.length) return;
        const len = 0.6 * diam / a0;
        g.lineWidth = 1.6;
        for (let i = 0; i < P.length; i++) {
          if (!kept(i)) continue;
          const X = pk.xyz[i].map((A, k) => (A - info.origin_a[k]) / a0);
          const p = proj(X); if (!p) continue;
          const c = colOf(i);
          const col = `rgb(${c[0]},${c[1]},${c[2]})`, al = i === st.sel ? 1 : behind(p) ? 0.18 : 0.9;   // two-tone, the shared pick look
          if (pk.axis) { const a = pk.axis[i], p2 = proj([X[0] + a[0] * len, X[1] + a[1] * len, X[2] + a[2] * len]); if (p2) { g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(p2[0], p2[1]); PS.stroke(g, 1, {color: col, mult: 0.8, alpha: al}); } }
          g.beginPath(); g.arc(p[0], p[1], (i === st.sel ? 4 : 2.5) * Math.max(1, PS.get().width / 2), 0, 2 * Math.PI); PS.fill(g, 1, {color: col, alpha: al});
        }
      };
      vw.onFrame = drawPicks;
      v3.redraw = drawPicks;
      drawPicks();
    }
    const setMode = async m => {
      host.querySelectorAll('[data-m]').forEach(b => b.classList.toggle('on', b.dataset.m === m));
      $('#t2dctl').hidden = m === '3d'; $('#t3dctl').hidden = m !== '3d'; $('#tobctl').hidden = m !== 'ob'; $('#tzoom').hidden = m !== '2d' && m !== 'ob';
      if (v3) { v3.dispose(); v3 = null; }
      cleanup.forEach(fn => fn()); cleanup = []; api2d = null;
      spec = m === 'spec'; store('tmode', m === '3d' ? '2d' : m);    // (Slices, Oblique or Spectrum remembered; 3D is opened by hand)
      if (m === 'ob') buildOb(); else if (m !== '3d') build2d(); else await build3d();
      mode = m;
    };
    let mode = '2d';
    // a pick's "Oblique plane: across / along its axis" (its panel, or the oblique controls): the oblique view lined up
    host.querySelectorAll('[data-oba]').forEach(b => b.onclick = async () => { if (mode !== 'ob') await setMode('ob'); if (api2d && api2d.lineUp) api2d.lineUp(b.dataset.oba); });
    host.querySelectorAll('[data-m]').forEach(b => b.onclick = () => setMode(b.dataset.m));
    await setMode(['spec', 'ob'].includes(store('tmode')) ? store('tmode') : '2d');
    return () => { cleanup.forEach(fn => fn()); if (v3) v3.dispose(); document.removeEventListener('keydown', onKey); if (CS) CS.close(); if (hp && hp.dispose) hp.dispose(); };
  }
  function alive(el) { return el && document.contains(el); }

  window.CelerisTomo = {TYPES, wants, kpis, mount, liveKpis};
})();
