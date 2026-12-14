// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Studio's analysis tools (spec `analysis`, celeris/studio_analysis.py computes): hydrogen bonds and salt bridges
// (interfaces.py's PISA rules), contacts and clashes (ChimeraX's overlap definitions), solvent-accessible and buried
// surface area and molecular volume, of any selection, between two, or of one against the rest. Each analysis is a
// recipe in the scene (selections' texts and options); the page sends its atoms to the server whenever the scene is
// drawn (cached by atoms and options) and draws what comes back: dashed lines (H-bonds, salt bridges), lines (contacts,
// clashes), the residues' atoms, lengths and labels optional; the Analysis tab lists every result.
//   N = CelerisStudioAnalysis
//   N.commands(lib) -> {COMMANDS, run(cmd, args, ctx), words}; N.register(CelerisStudioCmd) (hbonds, contacts, clashes,
//   ~hbonds ..., analysis, and measure sasa | buried | volume through 'measure forms')
//   N.runner({api, spec(), trace(), select(text), changed()}) -> {update(), get(id), wait(id), dashes(), reveal(),
//   labels(), state()} (studioscene.js makes one); N.panel(box, host) (studio.js: the Analysis tab); N.csv(entry, result, host)
(function (root, factory) {
  const M = factory();
  if (typeof module === 'object' && module.exports) module.exports = M;
  else {
    root.CelerisStudioAnalysis = M;
    M.register(root.CelerisStudioCmd);
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const KINDS = ['hbonds', 'contacts', 'clashes', 'sasa', 'buried', 'volume'];
  const PAIRS = ['hbonds', 'contacts', 'clashes'];
  const PREFIX = {hbonds: 'hb', contacts: 'ct', clashes: 'cl', sasa: 'sasa', buried: 'bsa', volume: 'vol'};
  const COLOR = {hbonds: '#3ccfe0', salt: '#f2b33d', contacts: '#6cc070', clashes: '#e8553f'};
  const NAMES = {hbonds: 'hydrogen bonds', contacts: 'contacts', clashes: 'clashes', sasa: 'surface area', buried: 'buried area', volume: 'volume'};
  const ID = /^[A-Za-z][A-Za-z0-9_]{0,15}$/;
  const MAX = 64, DRAW_MAX = 6000;
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  const plural = (n, w, ws) => `${Number(n).toLocaleString('en-US')} ${n === 1 ? w : (ws || w + 's')}`;

  // a residue label form (the interface labels': Arg256, R256, 'B 256 ARG', 'Arg256 (B)', B:R256 or their keys)
  const FLM = () => (typeof module === 'object' && module.exports ? require('./studioiflabels.js') : (typeof self !== 'undefined' ? self : globalThis).CelerisStudioIfLabels);
  function labelStyle(v) {
    const FL = FLM(); if (!FL) throw new Error('style: the interface labels (web/studioiflabels.js) are not loaded');
    return FL.formatOf(String(v));                    // (throws with the forms when it is none of them)
  }

  // ------------------------------------------------------------------ what an analysis says
  function describe(e) {
    const a = e.a ? e.a : 'everything', b = e.b === 'rest' ? 'the rest' : e.b;
    if (e.kind === 'buried') return `${a} / ${b}`;
    if (e.kind === 'sasa' || e.kind === 'volume') return a + (e.sum ? ` (sum over ${e.sum})` : '');
    return b ? `${a} to ${b}` : `within ${a}`;
  }
  function summary(e, r) {
    if (!r) return '';
    if (e.kind === 'hbonds') return `${plural(r.n_hbonds, 'hydrogen bond')}` + (e.salt === false ? '' : `, ${plural(r.n_salt_bridges, 'salt bridge')}`);
    if (e.kind === 'contacts') return plural(r.n_contacts, 'contact');
    if (e.kind === 'clashes') return plural(r.n_clashes, 'clash', 'clashes');
    return r.text || '';
  }
  const fmtNum = (x, d = 1) => (x == null || !isFinite(x) ? '' : Number(x).toLocaleString('en-US', {minimumFractionDigits: d, maximumFractionDigits: d}));

  // ------------------------------------------------------------------ the commands (studiocmd.extend)
  function commands(lib) {
    const {parseSpec, isSpec, options, num, truthy, colourOf, selText, unknown} = lib;
    const COMMANDS = {
      hbonds: ['hbonds [spec] [to spec | rest] [salt true|false] [waters true|false] [distance] [labels] [style Arg256 | R256 | "B 256 ARG" | "Arg256 (B)" | B:R256] [atoms true] [reveal true|false] [color c] [name id]',
        'Hydrogen bonds (and salt bridges) within a selection (all without one), between two (to /B), or of one with everything else (to rest), by the Interfaces tab\'s rules (PISA\'s: donor-acceptor <= 3.89 Å, antecedent angles >= 90°, capped; salt bridges <= 4 Å; waters take part unless waters false), drawn as the Interfaces tab draws an interface\'s bonds; distance: their lengths; labels: the residues\' names (style: the interface labels\' forms; atoms: the bonded atoms\' names); listed in the Analysis tab. ~hbonds removes them.'],
      contacts: ['contacts [spec] [to spec | rest] [overlap o] [allowance a] [waters true|false] [distance] [labels] [reveal true|false] [color c] [name id]',
        'Atom pairs in contact (van der Waals overlap >= -0.4 Å, 0.4 Å allowed to donor-acceptor pairs, the definition of UCSF ChimeraX, Pettersen et al. 2021; united-atom radii; pairs in one residue or <= 4 bonds apart left out), drawn as lines; ~contacts removes them.'],
      clashes: ['clashes [spec] [to spec | rest] [overlap o] [allowance a] [waters true|false] [distance] [labels] [reveal true|false] [color c] [name id]',
        'Clashes: atom pairs overlapping by >= 0.6 Å (0.4 Å allowed to donor-acceptor pairs; the default of UCSF ChimeraX, Pettersen et al. 2021), drawn as lines; ~clashes removes them.'],
      analysis: ['analysis list | analysis delete <id | all> | analysis <id> show | hide [color c] [distance true|false] [labels true|false] [reveal true|false]',
        'List, change or remove hydrogen bonds, contacts, clashes and surface measurements (the Analysis tab).'],
    };
    const MEASURE = 'measure sasa [spec] [sum spec] [probe r] [points n] | measure buried <spec> <spec> | measure volume [spec] [probe r] [spacing d]';
    const list = sp => sp.analysis || [];
    function newId(sp, kind, asked) {
      const have = new Set(list(sp).map(e => e.id));
      if (asked != null) {
        const nm = String(asked);
        if (!ID.test(nm)) throw new Error(`name ${nm}: letters, digits and _ (a letter first, at most 16)`);
        if (have.has(nm)) throw new Error(`name ${nm}: already taken (analysis delete ${nm} first)`);
        if (isSpec(nm)) throw new Error(`name ${nm}: that word is a specification`);
        return nm;
      }
      for (let k = 1; ; k++) if (!have.has(PREFIX[kind] + k)) return PREFIX[kind] + k;
    }
    const textOf = (w, ctx, what) => {
      if (!isSpec(w)) throw new Error(`${what}: '${w}' is not a specification (/A, /A:30-60, #2, ligand, sel)`);
      return selText(parseSpec(w), ctx);
    };
    // bare flags (distance, labels) take true; distance / distances = lengths
    const FLAG = {distance: 'lengths', distances: 'lengths', lengths: 'lengths', labels: 'labels', label: 'labels', reveal: 'reveal', salt: 'salt'};
    const BOOL = /^(true|false|on|off|t|f|1|0|yes|no)$/i;
    function flags(args) {
      const out = [];
      for (let i = 0; i < args.length; i++) {
        const k = FLAG[String(args[i]).toLowerCase()];
        if (k) { const v = args[i + 1]; if (v != null && BOOL.test(v)) { out.push(k, v); i++; } else out.push(k, 'true'); }
        else out.push(args[i]);
      }
      return out;
    }
    // positional words: [spec] [to | with | restrict spec | rest | cross | both]
    function sets(rest, ctx, cmd) {
      let a = null, b = null; const left = [];
      for (let i = 0; i < rest.length; i++) {
        const w = String(rest[i]), low = w.toLowerCase();
        if (['to', 'with', 'restrict', 'against', 'and'].includes(low)) {
          const t = rest[++i]; if (t == null) throw new Error(`${cmd} ${low}: a selection, rest or both`);
          const tl = String(t).toLowerCase();
          if (['rest', 'cross', 'others', 'other', 'everything'].includes(tl)) b = 'rest';
          else if (tl === 'both' || tl === 'any') b = null;
          else b = textOf(t, ctx, cmd) || 'all';
          continue;
        }
        if (a == null && isSpec(w)) { a = textOf(w, ctx, cmd); continue; }
        left.push(w);
      }
      unknown(cmd, left);
      return {a: a || '', b};
    }
    const colour = (v, ctx) => { const c = colourOf(v, ctx); if (!c) throw new Error(`color: '${v}' is not a colour`); return c; };
    const styleOf = v => labelStyle(v);
    async function add(ctx, e) {
      const msg = await ctx.change(sp => {
        sp.analysis = list(sp).concat([e]);
        if (sp.analysis.length > MAX) throw new Error(`at most ${MAX} analyses in a scene (analysis delete ...)`);
        return `${e.id}: ${NAMES[e.kind]} ${describe(e)}`;
      }, 'analysis');
      if (!ctx.analysisResult) return msg;
      const r = await ctx.analysisResult(e.id);
      if (!r || r.state === 'pending') return msg;
      if (r.error || !r.result) throw new Error(`${e.id}: ${r.error || 'no result'}`);
      return `${e.id}: ${summary(e, r.result)} - ${describe(e)} (${r.result.seconds} s)`;
    }
    async function pairs(cmd, args, ctx) {
      const sp = ctx.spec();
      const allowed = (cmd === 'hbonds' ? ['salt', 'waters', 'lengths', 'labels', 'reveal', 'color', 'name'] : ['overlap', 'overlapCutoff', 'allowance', 'hbondAllowance', 'waters', 'lengths', 'labels', 'reveal', 'color', 'name']).concat(['style', 'atoms']);
      const [opt, rest] = options(flags(args), allowed, cmd);
      const {a, b} = sets(rest, ctx, cmd);
      const e = {id: newId(sp, cmd, opt.name), kind: cmd, a};
      if (b != null) e.b = b;
      if (opt.salt != null && !truthy(opt.salt, 'salt')) e.salt = false;
      if (opt.waters != null && !truthy(opt.waters, 'waters')) e.waters = false;
      for (const k of ['lengths', 'labels']) if (opt[k] != null && truthy(opt[k], k)) e[k] = true;
      if (opt.reveal != null && !truthy(opt.reveal, 'reveal')) e.reveal = false;
      const ov = opt.overlap ?? opt.overlapCutoff, al = opt.allowance ?? opt.hbondAllowance;
      if (ov != null) e.overlap = num(ov, 'overlap', -3, 3);
      if (al != null) e.allowance = num(al, 'allowance', 0, 2);
      if (opt.color != null) e.color = colour(opt.color, ctx);
      // the residue labels' form and the bonded atoms' names (the interface labels': web/studioiflabels.js)
      if (opt.style != null) { e.label_style = styleOf(opt.style); e.labels = true; }
      if (opt.atoms != null && truthy(opt.atoms, 'atoms')) { e.label_atoms = true; e.labels = true; }
      return add(ctx, e);
    }
    async function remove(kind, args, ctx) {
      const w = args.length ? args : ['all'];
      return ctx.change(sp => {
        const L = list(sp), all = w.length === 1 && String(w[0]).toLowerCase() === 'all';
        const gone = all ? L.filter(e => !kind || e.kind === kind) : L.filter(e => w.includes(e.id));
        if (!all) for (const x of w) if (!L.some(e => e.id === x)) throw new Error(`no analysis ${x} (${L.map(e => e.id).join(', ') || 'none'})`);
        sp.analysis = L.filter(e => !gone.includes(e));
        return gone.length ? `removed ${gone.map(e => e.id).join(', ')}` : `no ${kind ? NAMES[kind] : 'analyses'} to remove`;
      }, 'analysis');
    }
    async function analysis(args, ctx) {
      const sp = ctx.spec(), L = list(sp), sub0 = String(args[0] || 'list');
      if (sub0.toLowerCase() === 'list') {
        if (!L.length) return 'no analyses (hbonds, contacts, clashes, measure sasa, measure buried, measure volume)';
        return L.map(e => { const r = ctx.analysisNow ? ctx.analysisNow(e.id) : null;
          return `${e.id}: ${NAMES[e.kind]} ${describe(e)}${r && r.result ? ' = ' + summary(e, r.result) : ''}${e.visible === false ? ' (hidden)' : ''}`; }).join(' · ');
      }
      if (sub0.toLowerCase() === 'delete') return remove(null, args.slice(1), ctx);
      if (!L.some(e => e.id === sub0)) throw new Error(`analysis: no ${sub0} (${L.map(e => e.id).join(', ') || 'none yet'}): list, delete or an analysis' id`);
      const [opt, rest] = options(flags(args.slice(1)), ['color', 'lengths', 'labels', 'reveal', 'style', 'atoms'], 'analysis');
      const fl = rest.map(x => String(x).toLowerCase());
      for (const f of fl) if (!['show', 'hide'].includes(f)) unknown('analysis', [f], 'show, hide, color, distance, labels, reveal');
      return ctx.change(s => {
        const e = list(s).find(x => x.id === sub0);
        if (opt.color != null) { if (!PAIRS.includes(e.kind)) throw new Error(`${sub0}: a ${NAMES[e.kind]} is not drawn: no colour`); e.color = colour(opt.color, ctx); }
        for (const k of ['lengths', 'labels']) if (opt[k] != null) { if (truthy(opt[k], k)) e[k] = true; else delete e[k]; }
        if (opt.reveal != null) { if (truthy(opt.reveal, 'reveal')) delete e.reveal; else e.reveal = false; }
        if (opt.style != null) { e.label_style = labelStyle(opt.style); e.labels = true; }
        if (opt.atoms != null) { if (truthy(opt.atoms, 'atoms')) e.label_atoms = true; else delete e.label_atoms; }
        if (fl.includes('show')) delete e.visible;
        if (fl.includes('hide')) e.visible = false;
        return `${sub0} updated`;
      }, 'analysis');
    }
    // measure sasa | buried | volume (studioannot's measure keeps distance, angle, dihedral)
    async function measure(args, ctx) {
      const sp = ctx.spec(), what = String(args[0] || '').toLowerCase();
      const kind = {sasa: 'sasa', area: 'sasa', buried: 'buried', buriedarea: 'buried', bsa: 'buried', volume: 'volume'}[what];
      const allowed = kind === 'sasa' ? ['sum', 'probe', 'probeRadius', 'points', 'name'] : kind === 'buried' ? ['withAtoms2', 'probe', 'probeRadius', 'points', 'name'] : ['probe', 'probeRadius', 'spacing', 'gridSpacing', 'name'];
      const [opt, rest] = options(args.slice(1), allowed, 'measure ' + what);
      const e = {id: newId(sp, kind, opt.name), kind};
      const specs = rest.concat(opt.withAtoms2 != null ? [opt.withAtoms2] : []);
      for (const w of specs) if (!isSpec(w)) unknown('measure ' + what, [w], allowed.join(', '));
      if (kind === 'buried') {
        if (specs.length !== 2) throw new Error('measure buried: two selections (measure buried /A /B)');
        e.a = textOf(specs[0], ctx, 'measure buried') || 'all'; e.b = textOf(specs[1], ctx, 'measure buried') || 'all';
      } else {
        if (specs.length > 1) throw new Error(`measure ${what}: one selection (all without one)`);
        e.a = specs.length ? textOf(specs[0], ctx, 'measure ' + what) : '';
      }
      if (opt.sum != null) e.sum = textOf(opt.sum, ctx, 'sum') || 'all';
      const pr = opt.probe ?? opt.probeRadius, sg = opt.spacing ?? opt.gridSpacing;
      if (pr != null) e.probe = num(pr, 'probe', 0, 3);
      if (opt.points != null) e.points = Math.round(num(opt.points, 'points', 12, 2000));
      if (sg != null) e.spacing = num(sg, 'spacing', 0.1, 2);
      return add(ctx, e);
    }
    async function run(cmd, args, ctx) {
      if (PAIRS.includes(cmd)) return pairs(cmd, args, ctx);
      if (cmd.startsWith('~')) return remove(cmd.slice(1), args, ctx);
      if (cmd === 'analysis') return analysis(args, ctx);
      if (cmd === 'measure') return measure(args, ctx);
      throw new Error(`unknown command ${cmd}`);
    }
    const WORDS = {hbonds: ['to', 'rest', 'salt', 'waters', 'distance', 'labels', 'reveal', 'color', 'name'],
      contacts: ['to', 'rest', 'overlap', 'allowance', 'distance', 'labels', 'reveal', 'color', 'name'],
      clashes: ['to', 'rest', 'overlap', 'allowance', 'distance', 'labels', 'reveal', 'color', 'name'],
      analysis: ['list', 'delete', 'all', 'show', 'hide', 'color', 'distance', 'labels', 'reveal']};
    const words = (cmd, ctx) => (WORDS[cmd] || []).concat(ctx && ctx.spec ? list(ctx.spec()).map(e => e.id) : []);
    return {COMMANDS, MEASURE, run, words};
  }
  function register(C) {
    if (!C || !C.extend || Object.hasOwn(C.COMMANDS, 'hbonds')) return;
    const m = commands(C.lib);
    for (const [name, [usage, help]] of Object.entries(m.COMMANDS))
      C.extend(name, {usage, help, run: (args, ctx) => m.run(name, args, ctx), words: ctx => m.words(name, ctx),
        aliases: name === 'hbonds' ? ['hbond', 'hydrogenbonds'] : name === 'clashes' ? ['clash'] : []});
    for (const k of PAIRS) C.extend('~' + k, {hidden: true, run: (args, ctx) => m.run('~' + k, args, ctx)});
    // roving detail on | off | at | keep: claimed from roving (studiocmd's roving on | off keeps its own)
    C.extend('roving forms', {usage: DETAIL_USAGE, of: 'roving', claims: args => /^detail$/i.test(String(args[0] || '')),
      run: (args, ctx) => detail(args.slice(1), ctx, C.lib, m)});
    // measure sasa | buried | volume: claimed from measure (studioannot's command keeps its own forms)
    C.extend('measure forms', {usage: m.MEASURE, of: 'measure', claims: args => /^(sasa|area|buried|buriedarea|bsa|volume)$/i.test(String(args[0] || '')),
      run: (args, ctx) => m.run('measure', args, ctx)});
  }

  // ------------------------------------------------------------------ roving detail: a view of the page
  // roving detail on [radius r] [interactions hbonds,saltbridges,contacts] [fade true]: a middle click (logged as
  // roving detail at <residue>) and the centre's moves show the residues about the centre in atoms with their bonds;
  // never in the scene (undo, save and export of the scene leave it out) - keep writes it in as analyses
  const DETAIL_USAGE = 'roving detail on [radius r] [interactions hbonds,saltbridges,contacts] [fade true|false] [style Arg256 | R256 | "B 256 ARG" | "Arg256 (B)" | B:R256] [labels bonded | all | off] [atoms true|false] [lengths true|false] | roving detail label style R256 | labels all | atoms false | lengths false | roving detail at <residue> | roving detail keep | roving detail off';
  const INTER = {hbonds: 'hbonds', hbond: 'hbonds', hydrogenbonds: 'hbonds', salt: 'salt', saltbridges: 'salt', saltbridge: 'salt', salts: 'salt', contacts: 'contacts', contact: 'contacts'};
  async function detail(args, ctx, lib, m) {
    const {options, num, truthy, parseSpec, isSpec, toSelect, unknown} = lib;
    if (!ctx.rovingDetail) throw new Error('roving detail: not on this page (the Studio\'s view)');
    const w = String(args[0] || 'on').toLowerCase();
    if (w === 'off' || w === 'false') { unknown('roving detail off', args.slice(1)); return ctx.rovingDetail(null); }
    if (w === 'at') {
      if (args.length !== 2 || !isSpec(args[1])) throw new Error('roving detail at: one residue (roving detail at #1/A:45)');
      const p = parseSpec(args[1]);
      if (!p.chains || p.chains.length !== 1 || !p.residues || p.residues.length !== 1 || !/^-?\d+[A-Za-z]?$/.test(p.residues[0])) throw new Error('roving detail at: one residue (roving detail at #1/A:45)');
      return ctx.rovingDetail(ctx.rovingDetailNow ? ctx.rovingDetailNow() || {} : {}, toSelect(p));
    }
    if (w === 'keep') {
      unknown('roving detail keep', args.slice(1));
      const k = ctx.rovingDetailKeep ? ctx.rovingDetailKeep() : null;
      if (!k || !k.select) throw new Error('roving detail keep: no residues shown (roving detail on, then a middle click)');
      // (the residues shown as a selection's text: an analysis of their bonds, lengths and labels on - saved, undone)
      return ctx.change(sp => {
        const have = new Set((sp.analysis || []).map(e => e.id)), id = p0 => { for (let n = 1; ; n++) if (!have.has(p0 + n)) { have.add(p0 + n); return p0 + n; } };
        // (with the labels as shown: their form and the atoms' names - kept as an interface view keeps its labels)
        const add = [Object.assign({id: id('hb'), kind: 'hbonds', a: k.select}, k.lengths !== false ? {lengths: true} : {},
          k.which !== 'off' ? {labels: true, label_style: k.style || 'res3'} : {}, k.atoms && k.which !== 'off' ? {label_atoms: true} : {})];
        if (!k.salt) add[0].salt = false;
        if (k.contacts) add.push({id: id('ct'), kind: 'contacts', a: k.select});
        sp.analysis = (sp.analysis || []).concat(add);
        if (sp.analysis.length > MAX) throw new Error(`at most ${MAX} analyses in a scene`);
        return `kept in the scene: ${add.map(e => e.id + ' (' + NAMES[e.kind] + ')').join(', ')} of ${k.n} residues`;
      }, 'analysis');
    }
    // the labels and lengths alone (the site kept): roving detail label style R256 | labels all | atoms false | lengths false
    const lab = (opt, o) => {
      if (opt.style != null) o.style = labelStyle(opt.style);
      if (opt.labels != null) { const v = String(opt.labels).toLowerCase(); if (!['bonded', 'all', 'off'].includes(v)) throw new Error('labels: bonded, all or off'); o.which = v; }
      if (opt.atoms != null) o.atoms = truthy(opt.atoms, 'atoms');
      if (opt.lengths != null) o.lengths = truthy(opt.lengths, 'lengths');
      return o;
    };
    if (w === 'label' || w === 'labels') {
      const now = ctx.rovingDetailNow ? ctx.rovingDetailNow() : null;
      if (!now) throw new Error('roving detail label: the roving detail is off (roving detail on)');
      const [opt, rest] = options(args.slice(1), ['style', 'labels', 'which', 'atoms', 'lengths'], 'roving detail label');
      if (opt.which != null) opt.labels = opt.which;
      unknown('roving detail label', rest, 'style, labels, atoms, lengths');
      if (!Object.keys(opt).length) throw new Error('roving detail label: style, labels, atoms or lengths (roving detail label style R256)');
      return ctx.rovingDetail(lab(opt, Object.assign({}, now)));
    }
    if (w !== 'on' && w !== 'true') throw new Error(DETAIL_USAGE);
    const [opt, rest] = options(args.slice(1), ['radius', 'interactions', 'fade', 'style', 'labels', 'atoms', 'lengths'], 'roving detail');
    unknown('roving detail', rest, 'radius, interactions, fade, style, labels, atoms, lengths');
    const o = lab(opt, {radius: opt.radius != null ? num(opt.radius, 'radius', 3, 20) : 8, interactions: ['hbonds', 'salt'], fade: opt.fade != null ? truthy(opt.fade, 'fade') : false});
    if (opt.interactions != null) {
      const list = String(opt.interactions).toLowerCase().split(',').filter(Boolean).map(x => { const v = INTER[x]; if (!v) throw new Error(`interactions: hbonds, saltbridges or contacts, not '${x}'`); return v; });
      o.interactions = [...new Set(list)];
    }
    if (!ctx.objects().some(x => x.type === 'model')) throw new Error('roving detail: the scene has no model');
    return ctx.rovingDetail(o);
  }

  // ------------------------------------------------------------------ the page's side: atoms out, results back
  // host: {api(path, body) -> Promise, spec() (the scene drawn), trace() (its joined trace), select(text) -> per residue,
  // changed() (a result came: draw again)}
  function runner(host) {
    const cache = new Map();                          // request key -> {state, result, error, promise, waiters}
    let ids = new Map(), stamp = 0;                   // id -> {entry, key}
    function runsOf(mask, T, vis) {
      const out = []; let s = -1;
      for (let i = 0; i < T.n_atoms; i++) {
        const r = T.res[i], on = !!mask[r] && vis[T.residues.obj[r]];
        if (on && s < 0) s = i; else if (!on && s >= 0) { out.push([s, i]); s = -1; }
      }
      if (s >= 0) out.push([s, T.n_atoms]);
      return out;
    }
    function body(e, T, sp) {
      const vis = sp.objects.map(o => o.visible !== false);
      const sel = t => runsOf(host.select(t || 'all'), T, vis);
      // (a multi-model object's shown state: its atoms' places - studiostates.js)
      // (and its copies - assembly, symmetry, mates: the trace holds them, so the server builds them too)
      const objs = sp.objects.map(o => Object.assign({type: o.type, source: o.source}, o.transform ? {transform: o.transform} : {}, o.state && o.state !== 1 ? {state: o.state} : {},
        ...['assembly', 'symmetry', 'mates'].filter(k => o[k] != null && o[k] !== '').map(k => ({[k]: o[k]}))));
      const b = {spec: {objects: objs}, n_atoms: T.n_atoms, kind: e.kind, a: sel(e.a), options: {}};
      if (e.b === 'rest') { b.rest = true; b.scope = sel('all'); } else if (e.b) b.b = sel(e.b);   // (the rest: of the shown models)
      if (e.sum) b.sum = sel(e.sum);
      for (const k of ['salt', 'waters', 'overlap', 'allowance', 'probe', 'points', 'spacing']) if (e[k] != null) b.options[k] = e[k];
      return b;
    }
    // every analysis of the scene asked for (a request already answered or on its way is not sent again)
    function update() {
      const sp = host.spec(), T = host.trace();
      const next = new Map();
      if (sp && T && T.n_atoms) for (const e of sp.analysis || []) {
        let b;
        try { b = body(e, T, sp); } catch (x) { next.set(e.id, {entry: e, key: null, error: x.message}); continue; }
        const key = JSON.stringify(b);
        next.set(e.id, {entry: e, key});
        if (cache.has(key)) continue;
        const c = {state: 'pending', result: null, error: null, waiters: []};
        cache.set(key, c);
        c.promise = Promise.resolve().then(() => host.api('/api/project/studio/analysis', b)).then(r => { c.state = 'done'; c.result = r; },
          x => { c.state = 'error'; c.error = (x && x.message) || String(x); })
          .then(() => { for (const w of c.waiters) w(); c.waiters = []; stamp++; if (host.changed) host.changed(); });
      }
      // (old answers out, oldest first: never one an analysis of the scene still shows - up to MAX of them -, nor one on its way)
      const live = new Set([...next.values()].map(x => x.key).filter(Boolean));
      for (const [k0, c0] of [...cache]) { if (cache.size <= Math.max(48, live.size)) break; if (!live.has(k0) && c0.state !== 'pending') cache.delete(k0); }
      ids = next;
    }
    function get(id) {
      const x = ids.get(id); if (!x) return null;
      if (!x.key) return {entry: x.entry, state: 'error', error: x.error};
      const c = cache.get(x.key);
      return c ? {entry: x.entry, state: c.state, result: c.result, error: c.error} : {entry: x.entry, state: 'pending'};
    }
    // a result once it is here (null: no such analysis in the scene drawn)
    function wait(id) {
      const x = ids.get(id); if (!x) return Promise.resolve(null);
      if (!x.key) return Promise.resolve(get(id));
      const c = cache.get(x.key); if (!c) return Promise.resolve(null);
      if (c.state !== 'pending') return Promise.resolve(get(id));
      return new Promise(res => c.waiters.push(() => res({entry: x.entry, state: c.state, result: c.result, error: c.error})));   // (this request's answer, whatever the scene is by then)
    }
    const shown = () => [...ids.values()].map(x => get(x.entry.id)).filter(g => g && g.state === 'done' && PAIRS.includes(g.entry.kind) && g.entry.visible !== false);
    // dashed lines and lines for modelview overlay ({a, b, color, dash, width, label})
    function dashes() {
      const out = [];
      for (const g of shown()) {
        const e = g.entry, len = !!e.lengths;
        for (const p of g.result.pairs) {
          if (out.length >= DRAW_MAX) break;
          const salt = p.kind === 'salt_bridge';
          out.push({a: p.a1, b: p.a2, color: salt ? (e.color ? e.color : COLOR.salt) : (e.color || COLOR[e.kind]),
            dash: e.kind === 'hbonds' ? (salt ? [6, 3] : [3, 3]) : [], width: e.kind === 'clashes' ? 2.4 : e.kind === 'contacts' ? 1.1 : 2,
            label: len ? (p.d.toFixed(1) + ' Å') : false});
        }
      }
      return out;
    }
    // the atoms whose residues are drawn in atoms (reveal), and residue labels (labels)
    function reveal() { const out = []; for (const g of shown()) if (g.entry.reveal !== false) for (const p of g.result.pairs.slice(0, DRAW_MAX)) out.push(p.a1, p.a2); return out; }
    function labels() { const out = new Set(); for (const g of shown()) if (g.entry.labels) for (const p of g.result.pairs.slice(0, DRAW_MAX)) out.add(p.a1).add(p.a2); return [...out]; }
    return {update, get, wait, dashes, reveal, labels, results: shown, get stamp() { return stamp; }, all: () => [...ids.keys()].map(get)};
  }

  // ------------------------------------------------------------------ tables and CSV
  // host: {residueText(r), atomText(i)}
  function rowsOf(e, r, host) {
    if (!r) return {head: [], rows: []};
    if (PAIRS.includes(e.kind)) {
      const head = ['kind', 'atom 1', 'atom 2', 'distance (Å)'].concat(e.kind === 'hbonds' ? [] : ['overlap (Å)']);
      return {head, rows: r.pairs.map(p => [p.kind.replace('_', ' '), host.atomText(p.a1), host.atomText(p.a2), p.d.toFixed(3)].concat(e.kind === 'hbonds' ? [] : [p.overlap.toFixed(3)])), pairs: r.pairs};
    }
    if (e.kind === 'volume') return {head: ['volume', 'Å³'], rows: [['solvent-excluded', fmtNum(r.ses, 1)], ['van der Waals', fmtNum(r.vdw, 1)], ['atoms', String(r.atoms)], ['grid spacing (Å)', String(r.spacing)], ['probe (Å)', String(r.probe)]]};
    const per = r.per_residue || [];
    return {head: ['residue', 'name', e.kind === 'buried' ? 'buried Å²' : 'SASA Å²'], rows: per.map(([k, v]) => [host.residueText(k), host.residueName ? host.residueName(k) : '', v.toFixed(2)]), res: per.map(x => x[0]),
      chains: r.per_chain || []};
  }
  function csv(e, r, host) {
    const q = s => (/[",\n]/.test(String(s)) ? `"${String(s).replace(/"/g, '""')}"` : String(s));
    const t = rowsOf(e, r, host), lines = [[`# ${e.id}: ${NAMES[e.kind]} ${describe(e)}`], ['# ' + summary(e, r)]];
    if (r && r.truncated) lines.push([`# the first ${r.pairs.length} of ${r.n} pairs`]);
    lines.push(t.head);
    for (const row of t.rows) lines.push(row.map(x => String(x).replace(/,(?=\d{3})/g, '')));
    if (t.chains && t.chains.length) { lines.push([]); lines.push(['chain', e.kind === 'buried' ? 'buried Å²' : 'SASA Å²']); for (const [c, v] of t.chains) lines.push([c, v.toFixed(2)]); }
    return lines.map(l => l.map(q).join(',')).join('\n') + '\n';
  }

  // ------------------------------------------------------------------ the Analysis tab
  // host: {spec(), run(line), state(id) (runner.get), all() (runner.all), selection() (the selection's specification or
  // ''), residueText(r), residueName(r), atomText(i), centreOn(atoms) (logs view center), viewResidue(r), status(t, bad), open (id shown)}
  let openId = null;
  function panel(box, host) {
    if (!box) return;
    const sp = host.spec(), L = sp.analysis || [];
    if (openId && !L.some(e => e.id === openId)) openId = null;
    if (!openId && L.length) openId = L[L.length - 1].id;
    const pairs = L.filter(e => PAIRS.includes(e.kind)), areas = L.filter(e => !PAIRS.includes(e.kind));
    const stateText = e => { const g = host.state(e.id); if (!g || g.state === 'pending') return '<span class="muted">computing…</span>';
      if (g.state === 'error') return `<span class="err" title="${esc(g.error)}">${esc(g.error.slice(0, 80))}</span>`; return esc(summary(e, g.result)); };
    const row = e => `<div class="anlrow${e.id === openId ? ' on' : ''}" data-id="${esc(e.id)}" tabindex="0">` +
      (PAIRS.includes(e.kind) ? `<input type="checkbox" data-av="${esc(e.id)}"${e.visible === false ? '' : ' checked'} title="shown" aria-label="${esc(e.id)} shown">` : '<span></span>') +
      `<b>${esc(e.id)}</b><span class="anlof" title="${esc(NAMES[e.kind] + ' ' + describe(e))}">${esc(describe(e))}</span><span class="anlval">${stateText(e)}</span>` +
      (PAIRS.includes(e.kind) ? `<input type="color" data-ac="${esc(e.id)}" value="${esc(e.color || COLOR[e.kind])}" aria-label="colour of ${esc(e.id)}">` : '<span></span>') +
      `<button class="quiet" data-ax="${esc(e.id)}" title="remove ${esc(e.id)}" aria-label="remove ${esc(e.id)}">×</button></div>`;
    const cur = L.find(e => e.id === openId), g = cur ? host.state(cur.id) : null;
    let detail = '';
    if (cur) {
      const head = `<h2>${esc(cur.id)}: ${esc(NAMES[cur.kind])}</h2><div class="note">${esc(describe(cur))}${g && g.result ? ' · ' + esc(summary(cur, g.result)) + ` · ${g.result.seconds} s` : ''}</div>`;
      let opts = '';
      if (PAIRS.includes(cur.kind)) opts = `<div class="row"><label class="muted" style="min-width:0"><input type="checkbox" id="anl-len"${cur.lengths ? ' checked' : ''}> distances</label>` +
        `<label class="muted" style="min-width:0"><input type="checkbox" id="anl-lab"${cur.labels ? ' checked' : ''}> residue labels</label>` +
        `<label class="muted" style="min-width:0"><input type="checkbox" id="anl-rev"${cur.reveal === false ? '' : ' checked'}> residues as sticks</label></div>`;
      let table = '';
      if (g && g.state === 'done') {
        const t = rowsOf(cur, g.result, host), n = Math.min(t.rows.length, 400);
        const extra = cur.kind === 'buried' ? `<div class="kv"><span>buried area (interface)</span><b>${fmtNum(g.result.area)} Å²</b><span>buried in ${esc(cur.a)}</span><b>${fmtNum(g.result.buried_a)} Å²</b><span>buried in ${esc(cur.b)}</span><b>${fmtNum(g.result.buried_b)} Å²</b><span>SASA ${esc(cur.a)} / ${esc(cur.b)} / both</span><b>${fmtNum(g.result.sasa_a, 0)} / ${fmtNum(g.result.sasa_b, 0)} / ${fmtNum(g.result.sasa_ab, 0)} Å²</b></div>`
          : cur.kind === 'sasa' ? `<div class="kv"><span>SASA</span><b>${fmtNum(g.result.area)} Å²</b><span>apolar (C, S)</span><b>${fmtNum(g.result.apolar)} Å²</b><span>polar</span><b>${fmtNum(g.result.polar)} Å²</b></div>` : '';
        const chains = t.chains && t.chains.length > 1 ? `<div class="tbl"><table><thead><tr><th>chain</th><th>${cur.kind === 'buried' ? 'buried' : 'SASA'} Å²</th></tr></thead><tbody>${t.chains.map(([c, v]) => `<tr><td>${esc(c)}</td><td>${fmtNum(v)}</td></tr>`).join('')}</tbody></table></div>` : '';
        table = extra + chains + (t.rows.length ? `<div class="tbl anltbl"><table><thead><tr>${t.head.map(h => `<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>` +
          t.rows.slice(0, n).map((r, k) => `<tr tabindex="0" class="${t.pairs || t.res ? 'click' : ''}" data-k="${k}">${r.map(x => `<td>${esc(x)}</td>`).join('')}</tr>`).join('') + '</tbody></table></div>' : '') +
          (t.rows.length > n ? `<div class="note">The first ${n} of ${t.rows.length.toLocaleString('en-US')} rows (the CSV has all${g.result.truncated ? ' that were sent: ' + g.result.pairs.length.toLocaleString('en-US') + ' of ' + g.result.n.toLocaleString('en-US') : ''}).</div>` : '') +
          `<div class="row"><button id="anlcsv" title="this result as CSV">Download CSV</button><button id="anlcopy">Copy CSV</button></div>`;
      }
      detail = head + opts + table;
    }
    box.innerHTML =
      '<h2>Hydrogen bonds and contacts</h2>' +
      '<div class="btns" id="anlquick" role="group" aria-label="of the selection">' +
      '<button data-q="hbonds sel" data-need="1" title="hydrogen bonds and salt bridges within the selection">H-bonds in the selection</button>' +
      '<button data-q="hbonds sel to rest" data-need="1" title="hydrogen bonds between the selection and everything else">H-bonds to the rest</button>' +
      '<button data-q="contacts sel to rest" data-need="1" title="atoms of the rest in contact with the selection">Contacts</button>' +
      '<button data-q="clashes sel to rest" data-need="1" title="clashes of the selection with the rest">Clashes</button>' +
      '<button data-q="hbonds" title="every hydrogen bond of the scene">All H-bonds</button><button data-q="clashes" title="every clash of the scene">All clashes</button></div>' +
      '<div class="row"><input id="anl-a" placeholder="/A" aria-label="first selection" spellcheck="false" style="max-width:90px"><span class="muted">to</span><input id="anl-b" placeholder="/B or rest" aria-label="second selection" spellcheck="false" style="max-width:90px">' +
      '<select id="anl-k" aria-label="what"><option value="hbonds">H-bonds</option><option value="contacts">contacts</option><option value="clashes">clashes</option><option value="measure buried">buried area</option></select><button id="anl-go" class="go">Find</button></div>' +
      `<div id="anlpairs">${pairs.map(row).join('') || '<div class="note">None yet: <code>hbonds /A to /B</code>, <code>clashes ligand to rest</code>, <code>contacts /H,L to /A</code>.</div>'}</div>` +
      '<h2>Surface area and volume</h2>' +
      '<div class="btns" role="group" aria-label="measure"><button data-q="measure sasa sel" data-need="1" title="the solvent-accessible area of the selection on its own">SASA of the selection</button>' +
      '<button data-q="measure sasa" title="every model\'s solvent-accessible area">SASA of all</button><button data-q="measure volume sel" data-need="1" title="the selection\'s molecular volume">Volume</button></div>' +
      `<div id="anlareas">${areas.map(row).join('') || '<div class="note">None yet: <code>measure sasa /A</code>, <code>measure buried /A /B</code>, <code>measure volume protein</code>.</div>'}</div>` +
      `<div id="anldetail">${detail}</div>` +
      '<p class="note">H-bonds and salt bridges: the Interfaces tab\'s rules (PISA\'s). Contacts and clashes: overlap = r1 + r2 − d (0.4 Å allowed to donor-acceptor pairs), clashes ≥ 0.6 Å, contacts ≥ −0.4 Å, united-atom radii. Areas: Shrake-Rupley, 480 points, probe 1.4 Å; buried area = (SASA1 + SASA2 − SASA12) / 2. Waters are left out of areas; hidden models of everything.</p>';
    const run = line => host.run(line).catch(() => {});
    box.querySelectorAll('[data-q]').forEach(b => b.onclick = () => {
      if (b.dataset.need && !host.selection()) { host.status && host.status('select residues first (click, Ctrl-drag, or Select by text)', true); return; }
      run(b.dataset.q);
    });
    box.querySelector('#anl-go').onclick = () => {
      const a = box.querySelector('#anl-a').value.trim(), b = box.querySelector('#anl-b').value.trim(), k = box.querySelector('#anl-k').value;
      if (!a) { host.status && host.status('a first selection (/A, /A:30-60, ligand)', true); return; }
      if (k === 'measure buried') { if (!b || b === 'rest') { host.status && host.status('buried area: two selections (/A and /B)', true); return; } run(`measure buried ${a} ${b}`); return; }
      run(`${k} ${a}${b ? ' to ' + b : ''}`);
    };
    box.querySelectorAll('.anlrow').forEach(r => r.onclick = ev => { if (ev.target.closest('input, button')) return; openId = r.dataset.id; panel(box, host); });
    box.querySelectorAll('[data-av]').forEach(x => x.onchange = () => run(`analysis ${x.dataset.av} ${x.checked ? 'show' : 'hide'}`));
    box.querySelectorAll('[data-ac]').forEach(x => x.onchange = () => run(`analysis ${x.dataset.ac} color ${x.value.toLowerCase()}`));
    box.querySelectorAll('[data-ax]').forEach(b => b.onclick = () => run(`analysis delete ${b.dataset.ax}`));
    if (cur) {
      for (const [id, k] of [['#anl-len', 'distance'], ['#anl-lab', 'labels'], ['#anl-rev', 'reveal']]) { const x = box.querySelector(id); if (x) x.onchange = () => run(`analysis ${cur.id} ${k} ${x.checked}`); }
      if (g && g.state === 'done') {
        const t = rowsOf(cur, g.result, host);
        box.querySelectorAll('.anltbl tr[data-k]').forEach(tr => tr.onclick = () => {
          const k = +tr.dataset.k;
          if (t.pairs) host.centreOn([t.pairs[k].a1, t.pairs[k].a2]); else if (t.res) host.viewResidue(t.res[k]);
        });
        const text = () => csv(cur, g.result, host);
        const dl = box.querySelector('#anlcsv');
        if (dl) dl.onclick = () => { const u = URL.createObjectURL(new Blob([text()], {type: 'text/csv'})), a = document.createElement('a'); a.href = u; a.download = `${cur.id}_${cur.kind}.csv`; document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(u), 1000); };
        const cp = box.querySelector('#anlcopy');
        if (cp) cp.onclick = () => { try { navigator.clipboard.writeText(text()); host.status && host.status(`${cur.id} copied as CSV`); } catch (x) { host.status && host.status('the clipboard is not available here', true); } };
      }
    }
  }
  return {commands, register, runner, panel, csv, rowsOf, describe, summary, KINDS, PAIRS, COLOR, NAMES, ID};
});
