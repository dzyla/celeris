// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Studio's command line (web/studio.js; docs/studio.md lists the commands): a small set of commands in the command language of UCSF ChimeraX (Pettersen et al. 2021)
// mapped onto the scene spec, through the same functions the page's panels call (ctx below). Pure parsing at the top
// (tokens, atom specs, colours) is shared with the node tests (tests/test_studiocmd.py).
//   CelerisStudioCmd.run(line, ctx) -> Promise of a message (throws Error with a plain message when a command fails)
//   CelerisStudioCmd.result(line, ctx[, runner]) -> Promise of {status: done | warning | refused, message, warnings}
//     (never throws; a command says what it could not draw as asked by lib.warn(ctx, text), collected through ctx.warn)
//   ctx: {spec() (the scene, a copy), change(fn(spec) -> message, what) (applies, with undo), objects(), open(id or path),
//         fit(), focus(select), turn(axis, deg), exportPng(opts), saveScene(name), select(text), undo(), redo(),
//         colour(name) -> '#rrggbb' or null, setAlignment(object, name); optional: warn(text), matches(selection text)
//         -> residues drawn | null, atomOf(atom text) -> index, -1 none | null, residueName(text), volumeFrame() -> the
//         drawn volume {kind, object}}
//   CelerisStudioCmd.complete(text, ctx) -> [candidates]; .help(name) -> text; .COMMANDS
//   CelerisStudioCmd.extend(name, {usage, help, run(args, ctx, H), words, aliases, hidden}): a command of another module
//   (web/studioannot.js marker, dots, arrow, pointer, define, measure, annotation; web/studioanalysis.js hbonds,
//   contacts, clashes, analysis and measure sasa | buried | volume (of: 'measure', claims); web/studioseq.js sequence
//   align | open | fetch | close (of: 'sequence'); web/studioalign.js align;
//   web/studioattr.js size, attribute and 'color byattribute' - color ... byattribute goes to it); H = .lib (this file's
//   helpers); words: a list or words(ctx); hidden: no help entry (~measure: annotation delete); of + claims(args, ctx):
//   the forms of another command it takes (web/studiomovie.js: turn y 2 180, view NAME frames 60)
(function (root) {
  'use strict';
  const COLOURS = {black: '#000000', white: '#ffffff', red: '#ff0000', green: '#00ff00', blue: '#0000ff', yellow: '#ffff00',
    cyan: '#00ffff', magenta: '#ff00ff', orange: '#ffa500', purple: '#800080', pink: '#ffc0cb', grey: '#808080', gray: '#808080',
    lightgrey: '#d3d3d3', lightgray: '#d3d3d3', darkgrey: '#a9a9a9', darkgray: '#a9a9a9', brown: '#a52a2a', tan: '#d2b48c',
    salmon: '#fa8072', gold: '#ffd700', navy: '#000080', teal: '#008080', olive: '#808000', maroon: '#800000', lime: '#00ff00',
    violet: '#ee82ee', orchid: '#da70d6', khaki: '#f0e68c', coral: '#ff7f50', cornflowerblue: '#6495ed', hotpink: '#ff69b4',
    forestgreen: '#228b22', skyblue: '#87ceeb', steelblue: '#4682b4', slategray: '#708090', slategrey: '#708090',
    plum: '#dda0dd', wheat: '#f5deb3', crimson: '#dc143c', dodgerblue: '#1e90ff', seagreen: '#2e8b57', sienna: '#a0522d',
    chartreuse: '#7fff00', turquoise: '#40e0d0', indigo: '#4b0082', beige: '#f5f5dc', ivory: '#fffff0', silver: '#c0c0c0'};
  // color schemes -> the object's color_by
  const SCHEMES = {bychain: 'chain', chain: 'chain', bypolymer: 'entity', byentity: 'entity', entity: 'entity',
    byhetero: 'element', byelement: 'element', element: 'element', bfactor: 'b', bybfactor: 'b',
    byhydrophobicity: 'hydrophobicity', hydrophobicity: 'hydrophobicity', bysecondary: 'ss', secondary: 'ss', ss: 'ss',
    coulombic: 'coulombic', bycoulombic: 'coulombic', electrostatic: 'coulombic', conservation: 'conservation',
    byconservation: 'conservation', qscore: 'q', q: 'q', cc: 'cc',
    rainbow: 'rainbow', byrainbow: 'rainbow', spectrum: 'rainbow', ntoc: 'rainbow', rainbowmodel: 'rainbow_model', rainbow_model: 'rainbow_model',
    // residue schemes (web/studiocolour.js, studio-colours): residue type, Clustal X's colours, by name (an editable
    // table), the partner chain in contact, burial (relative SASA), distance from a selection, from the model's centre,
    // alternating residues
    byrestype: 'restype', restype: 'restype', byresiduetype: 'restype', residuetype: 'restype', clustal: 'clustal', byclustal: 'clustal',
    byresname: 'resname', shapely: 'resname', bycontact: 'contact', contact: 'contact', bypartner: 'contact', byinterface: 'contact',
    byburial: 'burial', burial: 'burial', bysasa: 'burial', sasa: 'burial', bydistance: 'distance', distance: 'distance',
    bydepth: 'depth', depth: 'depth', alternate: 'alternate', alternating: 'alternate', byalternate: 'alternate',
    // (studio-assembly: each copy of an assembly / symmetry expansion its own colour)
    bycopy: 'copy', copy: 'copy', bycopies: 'copy', byoperator: 'copy', bysymmetry: 'copy'};
  const EMDB_ID = /^(EMD-?\d{3,6}|\d{3}|\d{5,6})$/i;        // (as the page's isEmdb)
  const KEYWORDS = {all: 'all', protein: 'protein', ligand: 'ligands', ligands: 'ligands', solvent: 'waters', water: 'waters',
    waters: 'waters', nucleic: 'nucleic', sel: 'sel', ions: 'ions', ion: 'ions', glycan: 'glycans', glycans: 'glycans', sugar: 'glycans',
    sugars: 'glycans', glycosites: 'glycosites', peptide: 'peptides', peptides: 'peptides', interface: 'interface'};
  const TARGETS = {cartoon: 'cartoon', cartoons: 'cartoon', c: 'cartoon', atoms: 'atoms', atom: 'atoms', a: 'atoms',
    sticks: 'atoms', surface: 'surface', surfaces: 's', s: 's', models: 'models', model: 'models', m: 'models'};

  // ------------------------------------------------------------------ tokens
  function tokens(line) {
    // ($"a name": a saved selection's name with spaces, one word with its quotes)
    const out = [], re = /(\$"[^"]*")|"([^"]*)"|'([^']*)'|(\S+)/g;
    let m;
    while ((m = re.exec(String(line || '')))) out.push(m[1] ?? m[2] ?? m[3] ?? m[4]);
    return out;
  }
  // (a hex colour - #rrggbb, or #rgb with a letter - is a colour, not an object: color #ff0000, color #000000)
  const HEX_WORD = /^#([0-9a-f]{6}|(?=[0-9]*[a-f])[0-9a-f]{3})$/i;
  // (a word that starts a specification: #, /, :, @, ~, ( or $, or a keyword - protein, helix, backbone ...)
  const isSpec = t => (/^[#/:@~($]/.test(t) && !HEX_WORD.test(t)) || Object.hasOwn(KEYWORDS, String(t).toLowerCase())
    || (SELM() ? SELM().LEAD.has(String(t).toLowerCase()) : false);
  const truthy = (v, name) => {
    const s = String(v).toLowerCase();
    if (['true', 'on', 't', '1', 'yes'].includes(s)) return true;
    if (['false', 'off', 'f', '0', 'no'].includes(s)) return false;
    throw new Error(`${name}: true or false, not '${v}'`);
  };
  const num = (v, name, lo = -Infinity, hi = Infinity) => {
    const x = parseFloat(v);
    if (!isFinite(x) || String(v).trim() === '') throw new Error(`${name}: a number expected, not '${v ?? ''}'`);
    if (x < lo || x > hi) throw new Error(`${name}: ${x} is outside ${lo} .. ${hi}`);
    return x;
  };
  function colourOf(name, ctx) {
    const s = String(name || '').trim().toLowerCase();
    if (/^#[0-9a-f]{6}$/.test(s)) return s;
    if (/^#[0-9a-f]{3}$/.test(s)) return '#' + [...s.slice(1)].map(c => c + c).join('');
    if (Object.hasOwn(COLOURS, s)) return COLOURS[s];
    const c = ctx && ctx.colour ? ctx.colour(s) : null;
    return c || null;
  }

  // ------------------------------------------------------------------ atom specs (web/studiosel.js: the one grammar)
  // #1/A:100-120@CA, /A and helix, within 5 of :ATP, not protein ... -> the shape the commands read: {objects: [0-based] |
  // null, chains: [ids] | null, residues: ['100-120', '161', 'ATP'] | null, atoms: [names] | null, keyword: 'all' |
  // 'protein' | ... | null, not: true when it starts with ~ (everything but it: ~/A)}; a selection no such shape holds
  // (and / or / within / several parts) is {compound: true, text (its canonical text), objects: null, ...} - a part
  const SELM = () => (typeof module !== 'undefined' && module.exports ? require('./studiosel.js') : root.CelerisStudioSel);
  function shapeOf(node) {
    const L = SELM(), models = L.modelsOnly(node);
    if (models) return {objects: models, chains: null, residues: null, atoms: null, keyword: null};
    const s = L.simple(node);
    if (s) { if (!s.not) delete s.not; return s; }
    if (node.k === 'not' && node.a.k === 'kw' && node.a.name === 'all') throw new Error("'~all' names nothing");
    return {objects: null, chains: null, residues: null, atoms: null, keyword: null, compound: true, text: L.format(node), atomic: L.atomic(node)};
  }
  // (an error of the grammar as the command line says it: a spec it does not read)
  const specError = (s, e) => new Error(/specification|residues are|model numbers|models are|atom names|chains are|names nothing/.test(e.message) ? e.message
    : `'${s}' is not an atom specification this command line reads (${e.message}): use #1, #1/A, /A:100-120, :ATP, #1/A:161@NZ, /A and helix, within 5 of :ATP, protein, ligand, solvent or all`);
  function parseSpec(text) {
    const s = String(text || '').trim();
    if (!s) return null;
    let node;
    try { node = SELM().parse(s, {mode: 'command'}); } catch (e) { throw specError(s, e); }
    return shapeOf(node);
  }
  // a parsed spec -> the Studio's selection text (studioscene select: '#1/A:100-120, B, *:ATP'); '' = everything
  function toSelect(sp) {
    if (!sp) return '';
    if (sp.compound) return sp.text;
    if (sp.not) return '~' + toSelect(Object.assign({}, sp, {not: false}));    // (studioscene select: ~ before the whole text)
    if (sp.keyword) return sp.keyword === 'all' ? '' : sp.keyword;
    // (atoms named: the grammar's own form - #1/A:161@NZ - which the scene reads atom by atom)
    if (sp.atoms) return SELM().format({k: 'h', models: sp.objects, chains: sp.chains, residues: sp.residues, atoms: sp.atoms});
    const objs = sp.objects || [null], chains = sp.chains || (sp.residues ? ['*'] : [null]), out = [];
    for (const o of objs) {
      const pre = o == null ? '' : `#${o + 1}`;
      for (const c of chains) {
        if (!sp.residues) out.push(c == null ? pre : (pre ? pre + '/' : '') + c);
        else for (const r of sp.residues) out.push((pre ? pre + '/' : '') + `${c}:${r}`);
      }
    }
    return out.filter(Boolean).join(', ');
  }
  // one atom ('#1/A:161@NZ') -> the Studio's atom text ('#1/A:161:NZ')
  function toAtom(text) {
    const sp = parseSpec(text);
    if (!sp || sp.not || !sp.chains || sp.chains.length !== 1 || !sp.residues || sp.residues.length !== 1 || !sp.atoms || sp.atoms.length !== 1 || (sp.objects && sp.objects.length > 1)
        || !/^-?\d+[A-Za-z]?$/.test(sp.residues[0]))
      throw new Error(`'${text}' is not one atom: write it as /A:161@NZ or #2/A:161@NZ`);
    return `${sp.objects ? '#' + (sp.objects[0] + 1) + '/' : ''}${sp.chains[0]}:${sp.residues[0]}:${sp.atoms[0]}`;
  }
  // whole models of the scene a spec names (null: it names part of them)
  function wholeObjects(sp, nobj) {
    if (!sp || (sp.keyword === 'all')) return [...Array(nobj).keys()];
    if (sp.not || sp.keyword || sp.chains || sp.residues || sp.atoms || sp.compound) return null;
    return sp.objects;
  }

  // options after the positional words: 'name value' pairs, names matched without case
  function options(args, allowed, cmd) {
    const out = {}, rest = [];
    const names = Object.fromEntries(allowed.map(a => [a.toLowerCase(), a]));
    for (let i = 0; i < args.length; i++) {
      const k = names[String(args[i]).toLowerCase()];
      if (k) {
        if (i + 1 >= args.length) throw new Error(`${cmd}: '${args[i]}' needs a value`);
        out[k] = args[++i];
      } else rest.push(args[i]);
    }
    return [out, rest];
  }
  const unknown = (cmd, words, allowed) => {
    if (words.length) throw new Error(`${cmd}: '${words.join(' ')}' is not understood${allowed ? ` (options: ${allowed})` : ''}. Type 'help ${cmd}'.`);
  };

  // ------------------------------------------------------------------ the commands
  // the interface's labels and view (web/studioiflabels.js: its usage, about and command)
  const IFL = () => (typeof module !== 'undefined' && module.exports ? require('./studioiflabels.js') : root.CelerisStudioIfLabels)
    || {USAGE: 'interface ...', ABOUT: 'the chosen interface', command: () => { throw new Error('interface: web/studioiflabels.js is not loaded'); }};
  // clip planes (front and back clip for finer control than the slab): spec clip {mode: planes, front_a, back_a} (A from the centre of rotation along the view, negative
  // toward the viewer; null off) - ChimeraX's clip near / far. A slab is the two planes (written as them: viewspec
  // clip_of reads an older slab the same way); a section stays its own. Every control (Graphics panel, the wheel, the
  // Interfaces tab) runs these lines.
  const CLIP_GAP = 1;                                // (A: the front plane at least this far in front of the back one - viewspec CLIP_MIN_GAP)
  const r3 = v => Math.round(v * 1000) / 1000 + 0;   // (planes printed / stored to 0.001 A: no 0.30000000000000004)
  function planesNow(c) {                            // (studioscene planesOf, for node too)
    if (!c || typeof c !== 'object') return null;
    const on = v => v !== null && v !== undefined && v !== '' && isFinite(+v);
    if (c.mode === 'planes' || (!c.mode && (on(c.front_a) || on(c.back_a))))
      return on(c.front_a) || on(c.back_a) ? {front: on(c.front_a) ? +c.front_a : null, back: on(c.back_a) ? +c.back_a : null} : null;
    if (c.mode === 'slab' || (!c.mode && c.thick_a != null)) { const d = +c.depth_a || 0, t = +c.thick_a || 20; return {front: -d - t / 2, back: -d + t / 2}; }
    return null;
  }
  const planeText = P => [P.front !== null ? `front ${P.front} Å` : '', P.back !== null ? `back ${P.back} Å` : ''].filter(Boolean).join(', ');
  function setPlanes(sp, P) {
    if (P.front === null && P.back === null) { delete sp.clip; return 'clipping off'; }
    if (P.front !== null && P.back !== null && P.back - P.front < CLIP_GAP - 1e-9)
      throw new Error(`clip: the front plane (${P.front} Å) must lie at least ${CLIP_GAP} Å in front of the back plane (${P.back} Å)`);
    sp.clip = {mode: 'planes', front_a: P.front, back_a: P.back};
    return 'clip planes: ' + planeText(P);
  }
  function clipCommand(args, ctx) {
    const cmd = 'clip', sub = String(args[0] || 'off').toLowerCase();
    const plane = v => /^(off|none|false)$/i.test(String(v)) ? null : r3(num(v, 'clip', -10000, 10000));
    if (sub === 'off' || sub === 'none') return ctx.change(sp => { delete sp.clip; return 'clipping off'; }, 'clip');
    if (sub === 'slab' || sub === 'section') {
      const [opt, rest] = options(args.slice(1), ['thickness', 'depth'], cmd); unknown(cmd, rest);
      const d = opt.depth != null ? num(opt.depth, 'depth', -5000, 5000) : 0, t = opt.thickness != null ? num(opt.thickness, 'thickness', 1, 5000) : 20;
      if (sub === 'section') return ctx.change(sp => { sp.clip = {mode: 'section', depth_a: d, thick_a: t}; return `section ${t} Å`; }, 'clip');
      // (a slab: its two planes - the middle d A toward the viewer, so the planes at -d -+ t / 2 along the view)
      return ctx.change(sp => setPlanes(sp, {front: r3(-d - t / 2), back: r3(-d + t / 2)}), 'clip');
    }
    if (sub === 'around') {
      const [opt, words] = options(args.slice(1), ['pad'], cmd);
      const [spec, rest] = split(words); unknown(cmd, rest);
      if (!spec) throw new Error('clip around: name the residues (clip around interface pad 3, clip around /A:30-40)');
      const pad = opt.pad != null ? num(opt.pad, 'pad', -100, 1000) : 2, t = selText(spec, ctx);
      if (!ctx.clipExtent) throw new Error('clip around: the view is not drawn');
      const e = ctx.clipExtent(t);
      if (!e) throw new Error(`clip around: nothing of '${t}' is drawn`);
      // (planes at the residues' extent along the view now, pad outside it; they then move with the view, as any plane)
      return ctx.change(sp => setPlanes(sp, {front: r3(e.front - pad), back: r3(Math.max(e.back + pad, e.front - pad + CLIP_GAP))}), 'clip');
    }
    // clip front d | back d | front d back d (near / far: the same; each 'off' alone)
    const ALIAS = {front: 'front', near: 'front', back: 'back', far: 'back'}, set = {};
    for (let i = 0; i < args.length; i++) {
      const k = ALIAS[String(args[i]).toLowerCase()];
      if (!k) throw new Error(`clip: '${args[i]}' is not understood (front, back, around, slab, section or off). Type 'help clip'.`);
      if (i + 1 >= args.length) throw new Error(`clip ${k}: a distance in Å (negative toward you) or off`);
      if (Object.hasOwn(set, k)) throw new Error(`clip: ${k} given twice`);
      set[k] = plane(args[++i]);
    }
    return ctx.change(sp => {
      const P = Object.assign({front: null, back: null}, planesNow(sp.clip) || {}, set);
      return setPlanes(sp, P);
    }, 'clip');
  }

  const COMMANDS = {
    open: ['open <PDB id | AlphaFold DB id | EMDB id | project path | job:N> [map [primary | half1 | half2 | additional N | mask N ...]] [assembly N]', 'Fetch an entry (7A4M, AF-P00722-F1, EMD-11638), open a model / map / alignment file of the project, or a finished job of the project (job:31: its model, map or placed molecules); assembly N: the model drawn as its biological assembly N (open 1STM assembly 1; the copies made from the file\'s operators). An EMDB entry\'s other maps: open EMD-7770 map half1 half2, open EMD-7770 map additional 1, open EMD-7770 map mask 1 (the Open card lists them with their sizes).'],
    close: ['close [#N]', 'Remove models or maps from the scene (all without a specification).'],
    show: ['show [spec] [cartoons | atoms | surfaces | models]', 'Show models, or a part\'s cartoon, atoms or molecular surface - each apart, the others kept (show /A:256 atoms: its side chain on the cartoon, the backbone left to it).'],
    hide: ['hide [spec] [cartoons | atoms | surfaces | models]', 'Hide models, or a part\'s cartoon, atoms or surface (each apart; without a target: the part not drawn at all).'],
    style: ['style [spec] stick | ball | sphere | cartoon | snfg | snfgSticks | style #N tube [radius r] | style #N trace', 'Draw a part\'s atoms as sticks, ball and stick or spheres (van der Waals radii; they are shown, the cartoon kept), a whole model in that style alone, or a part as the cartoon style; snfg: sugars as 3D-SNFG symbols linked by sticks (style glycans snfg); tube: a whole model\'s cartoon as a uniform tube through the C-alphas (no helices, strands or arrows; radius in Å, 0.8 by default), trace: a thin one (radius 0.3).'],
    color: ['color [spec] <colour | bychain | bypolymer | byhetero | bysecondary | rainbow [model] | bfactor | byhydrophobicity | coulombic | conservation | byrestype | clustal | byresname | bycontact | byburial | bydistance from spec | bydepth | alternate | bycopy> [range lo,hi]', 'Colour models or a part of them by a colour name / #rrggbb, or by a scheme (a part: by chain, polymer, secondary structure, B-factor, hydrophobicity, Q or CC, residue type, Clustal X colours, residue name, the partner chain in contact, burial, distance from atoms, distance from the centre, alternating residues; coulombic on a part: its residues\' charges, the Coulombic potential on a surface over it; conservation colours whole models; bycopy: each copy of an assembly or a symmetry expansion its own colour).'],
    cartoon: ['cartoon [spec] | cartoon hide [spec] | cartoon style [#N] [modern | flat_band | tube] [radius r] [width w] [thickness t] [coil d] [nucleic d] [xsection rect | stadium | oval | barbell] [bevel r] [barScale f] [helix ribbon | tube] [tube d] [arrows true | false] [arrowWidth w] [smooth s] [colors sharp | blend] [quality auto | low | medium | high | max] | cartoon style [#N] reset | cartoon helix tube | cartoon sheet arrows off | cartoon profile barbell',
              'Draw or hide the cartoon of models or a part (the atoms kept); cartoon style: the cartoon\'s look and shape for models (all without #N): modern (bevelled: smooth frames, bevelled bands, straightened strands; the default), flat_band (thin flat bands; classic is read as flat_band) or tube (a uniform tube through the C-alphas and phosphates of the given radius, Å: no helices, strands or arrows; radius alone sets it too); the width and thickness of helices and strands, the coil\'s and the nucleic-acid tube\'s diameter (Å), the cross-section of helices and strands (a rounded rectangle with corners of radius bevel, flat with round edges, oval, or a barbell: round edges and a bar barScale × the thickness), helices as flat ribbons or as tubes along their axis (tube: its diameter), the strands\' arrows, how far strands are straightened through their pleat (smooth 0 - 1), colours sharp at each residue or blended from C-alpha to C-alpha, and the quality (rings per residue and points around; auto by the model\'s size). Short forms: cartoon helix tube, cartoon sheet arrows off, cartoon profile barbell, cartoon colors blend, cartoon quality high.'],
    nucleotides: ['nucleotides [spec] slab | tube/slab | fill | ladder | stubs | sticks | atoms | off [shape box | ring] [color base | model | <colour>] [thickness t] | nucleotides [spec] reset',
                  'Draw nucleic-acid bases: slab (a rounded box over each base, or shape ring: its own rings, with a tube from the backbone), fill (sticks with the rings filled), ladder (one rung per Watson-Crick or wobble base pair, a stub for an unpaired base), stubs, sticks (the sugar and base atoms) or off (the backbone tube alone); color base colours A, C, G, U and T each their own. Whole models (#1) or none: the model\'s setting; a part (/A, :10-40, nucleic): a layer over it; reset: the scene\'s default.'],
    roving: ['roving on | off [radius r] [style sticks | ball | spheres] [map true | false]', 'Roving detail: the residues within r Å (3 - 20, default 8) of the centre of rotation drawn in atoms, following the view as it moves; map true: a map only within that radius.'],
    ss: ['ss <spec> helix | strand | coil | ss [#N] reset', 'Set the secondary structure of residues by hand (the cartoon draws them so); reset: as computed from the C-alpha geometry again.'],
    coulombic: ['coulombic [spec] [range lo,hi]', 'Show the molecular surface coloured by the Coulombic potential (kT/e; default range -10,10).'],
    surface: ['surface [spec] [probeRadius r] [perChain true|false] [gaussian true|false] [gridSpacing d | auto]', 'Show the molecular surface of models (surface #1), or over a part of them as a layer (surface glycans, surface /B:20-40); probeRadius gives the solvent excluded surface of that probe; gridSpacing (Å, 0.3 - 2) its detail (default: about 1 Å, from the models\' size).'],
    transparency: ['transparency [spec] <percent> [target surfaces]', 'Make molecular surfaces or maps see-through (0 opaque, 90 nearly invisible); a part (transparency /A 50): a surface layer over it, see-through (each residue\'s surface part by the last layer that gives it a transparency).'],
    lighting: ['lighting simple | soft | full | flat | default | three-point | top | rim | key-light | figure [shadows true|false] [intensity x] [ambientIntensity x] [direction x,y,z] [azimuth deg] [elevation deg] [depthCue true|false] [multiShadow 0|n]', 'Set the lighting: soft (ambient occlusion), full (occlusion and shadows), simple, flat, or a preset (three-point, top, rim, studio-soft, figure); the key light\'s place: direction (the way it travels, screen axes) or azimuth (degrees from the front, negative: from the left; 180: from behind) and elevation (5 - 85 degrees above the horizon).'],
    graphics: ['graphics <setting> <value> ... | graphics preset NAME | none | graphics reset [all] | graphics silhouettes true|false [width w] [color c] [depthJump x] | graphics quality fast|auto|high|ultra | graphics floor off|catcher|floor [height h] | graphics environment dome|studio|sunset|cool|overcast|dark [strength s] | graphics tone filmic|agx|neutral|exponential | graphics bloom x | graphics gradient colour|off | graphics cloud off|surface|alone [density d] [from lo] [to hi] [color c|map] [anisotropy g] | graphics haze off|on [density d] [color c] [anisotropy g] | graphics specks off|on [amount x] [size s] [unit A | px] [glow 0-1] [brightness x] [light x | off] [color c | light | warm | cool] [spread haze | shell] [seed n]',
               'Outlines (silhouette edges), the interactive quality, and the effects: a floor or shadow catcher, the environment\'s light, the tone curve, bloom and a background gradient; with path tracing, the map\'s density as a cloud, a haze with light shafts, and specks (tiny particles about the scene that glow or catch the light: amount 0 - 4, size in Å or px, glow = the glowing share, light = the light the glowing ones cast on the scene, x their glow: 0 none, 1 as much as they would, 10 by default). Any setting of the Graphics panel by its name: graphics <setting> <value> [<setting> <value> ...] (graphics rtFill 1.5 rtRim 2, graphics ao default: the preset\'s again; names: the scene\'s graphics keys such as ao, shadow, exposure, rtEnvStrength, and lighting, material, look, outlines, depthCue, chainColors, background, mapColor, finish, aoOn); graphics preset NAME | none: a complete look.'],
    set: ['set bgColor <colour> | set #N [colorBy scheme] [color c] [range lo,hi | auto] [alignment NAME] [transparency 0-0.9] [finish matte | satin | glossy | metal | scene] [roughness r] [nucleotides default | slab | rings | fill | ladder | stubs | sticks | off] [nucleotideColor model | base] [palette NAME | default]',
           'Set the background colour, or an object\'s settings as its panel sets them (#1: a model or map): its colouring (a scheme by its key: chain, entity, ss, element, b, q, cc, coulombic, conservation, attribute, single ...), its one colour, the colour ramp\'s range (and an attribute\'s palette), its alignment, its surface\'s transparency, its finish when path traced (scene: the scene\'s), and a model\'s nucleotides.'],
    layer: ['layer N up | down | delete | layer N name "text" | layer N transparency t | layer add spec style s [color c] [transparency t] [name "text"] | layer chain #N/X [color c | none] [style keep | cartoon | sticks | ball | spheres | surface] [shown true | false] [surface true | false | default] [transparency t] [surfaceColor c | none]',
            'The display layers (the Selection tab\'s list, later over earlier): move one earlier or later, delete, name it or set its surface\'s transparency; add one (a layer of that name replaced); a chain\'s own layer (the model panel\'s chain rows): its colour, style, shown or hidden.'],
    scene: ['scene open NAME | scene delete NAME | scene list', 'Open or delete a scene saved in the project (save NAME.json saves one).'],
    export: ['export [width w] [height h] [dpi d] [fit true | false] [samples n | look] [background look | shown | white | transparent] [trace true | false]', 'The export\'s settings (the Export panel): the picture\'s pixels, the dpi written into it, the models fitted to it, path-traced samples, background, and path tracing whatever the look; save NAME.png exports.'],
    copy: ['copy image | copy export', 'Copy the view as shown, or the picture exported last, to the clipboard.'],
    sequence: ['sequence on | off', 'The sequence strip under the view (click or drag to select).'],
    camera: ['camera ortho | mono [fieldOfView degrees]', 'Orthographic or perspective projection, and the field of view.'],
    view: ['view [spec] | view reset | view top | bottom | front | back | left | right | view center x,y,z | view camera rotation qx,qy,qz,qw center x,y,z shift x,y distance d', 'Fit the drawn models in the window, or centre on a specification; reset: looking along z again, fitted; a side: the scene seen from there (the scene\'s axes: front looks down -z with y up, top looks down -y), at the same distance; center: that point (Å, the models\' coordinates) in the middle of the window and the view turning about it, the distance kept; camera: the whole view exactly (the turn as a quaternion, the centre of rotation in Å, the picture\'s shift in Å along the screen\'s x and y, the camera\'s framing distance in Å) - the mouse\'s combined moves are logged so.'],
    focus: ['focus <spec> | focus off', 'Centre on a specification (its residues\' neighbours in sticks), or leave the focus: the whole model again (Esc, Fit or Reset too).'],
    turn: ['turn x | y | z [degrees] [x | y | z degrees ...]', 'Turn the view about the screen axis (90 degrees by default); several: one after the other, in the order written (turn x 12.5 y -30 - the mouse\'s turns are logged so).'],
    move: ['move [x dx] [y dy]', 'Shift the picture along the screen\'s x (right) and y (up), Å at the centre of rotation\'s depth; the centre of rotation stays (the mouse\'s shifts - Shift or right drag - are logged so).'],
    zoom: ['zoom <factor>', 'Magnify the view by a factor (2: twice as large, 0.5: half; the camera nears or leaves the centre of rotation; the mouse wheel\'s zooms are logged so).'],
    select: ['select [spec] | select clear | select add | subtract | intersect spec | select invert | select grow | shrink [n] | select chains | entity | select within d | select bfactor | q | cc | hydrophobicity | charge > | < | >= | <= value | select save NAME | select NAME',
             'Select residues (the Selection panel and every style, colour and surface command act on them); change the selection: add, subtract or intersect a specification, invert it, grow or shrink it by residues along the chain, take whole chains or entities, the residues within d A, or by a value; save it under a name, or select a saved one.'],
    name: ['name NAME spec | name delete NAME', 'Name a selection (it is saved with the scene; select NAME selects it again), or forget one.'],
    label: ['label [spec] [text "words"] [color c] | label delete [N]', 'Label residues (a chain: one label at its centre).'],
    distance: ['distance <atom> <atom> | distance delete [N] | distance labels true | false', 'Measure a distance between two atoms, e.g. distance /A:161@NZ /B:22@OD1; delete one (its number in the list) or all; show or hide the lengths on distances and bonds.'],
    interface: [IFL().USAGE, IFL().ABOUT],
    volume: ['volume #N [level x | default | sdLevel k | rmsLevel k] [style surface | solid | transparent | mesh] [transparency x] [color c] [colorBy single | localres | model | map] [colorMap #M] [range lo,hi | auto] [colormap rdylbu | turbo] [modelRadius r] [dust true|false] [smooth auto|true|false] [size 96|160|256|384] [cut surface | cut | section] [depth -1..1] [mask true|false] [sharpen B] [lowpass A] [box true|false] [zone spec] [radius r] [show | hide]',
             'A map\'s contour level (map units or multiples of its rmsd), style, transparency, colour or colouring (by local resolution, by the model, by another map), dust, smoothing, load size, cut, mask, box outline, the zone about residues and its display-only sharpening (B, A^2; negative sharpens) and low-pass (A).'],
    key: ['key true | false | bottom-right | bottom-left | top-right | top-left', 'Show or hide the colour key, or move it.'],
    light: ['light add point | spot | area | sun [at spec] [position x,y,z] [target x,y,z] [intensity x] [color c] [temperature K] [distance d] [radius r] [cone deg] [blend b] [shape rect | disk] [size w,h] [azimuth deg] [elevation deg] [angle deg] [name "text"] | light N on | off | light N move dx,dy,dz [screen true] | light N at spec | light N [intensity x] [color c] [temperature K | off] [position x,y,z] [target x,y,z] [distance d] [radius r] [cone deg] [blend b] [shape rect | disk] [size w,h] [azimuth deg] [elevation deg] [angle deg] [name "text"] | light duplicate N | light delete N | all | light list',
            'Scene lights for path tracing: add one (in front of the view\'s centre, off the atoms named, or at a position facing a target), switch one on or off, move it (Å along the scene\'s x, y, z; screen true: the view\'s x right, y up, z toward you - it keeps facing its target), aim it at atoms, set any of its settings (a colour replaces a temperature; distance: from its target along the same line; a sun: azimuth, elevation and angle, its disc), duplicate, delete or list them. Intensity 1 = the default key light.'],
    fog: ['fog depth [start x] [end y] [density d] [falloff linear | smooth | exp] [color c | none] [unit fraction | A] | fog focus [spec] [center x,y,z] [radius r] [softness s] [strength k] [fade background | desaturate | transparent] [color c | none] | fog off [depth | focus]',
          'Fog by depth (start / end: shares of the scene\'s radius about the centre, or Å with unit A; negative toward you), or about a site so it stays sharp and its surroundings fade (residues, a point in Å, or without either the focus it has - else the selection); both renderers draw it the same way.'],
    palette: ['palette studio | pastel | goodsell | muted | okabe_ito | vivid | tol_bright | ibm | illustrative | viridis | cividis', 'The colours of chains, entities and models (okabe_ito, tol_bright, ibm, viridis and cividis are colour-blind safe; viridis and cividis run along the chains in order; illustrative is pastel, with nucleic-acid chains in rose and lilac).'],
    clip: ['clip front <d | off> | clip back <d | off> | clip front <d> back <d> | clip around <spec> [pad p] | clip slab [thickness t] [depth d] | clip section [thickness t] [depth d] | clip off',
           'Clip planes of the view, moving with it (the clip near / far of the ChimeraX command language; near and far are the same words): front removes what lies in front of a plane d Å from the centre of rotation along the view (negative: toward you), back what lies behind one; each on or off by itself. around: front and back at the residues\' extent along the view, p Å outside it (clip around interface pad 3). slab: both planes, t Å apart about a middle d Å in front of the centre. section: the map\'s plane in greys with the model cut on it. off: no clipping. Shift + wheel in the view moves the front plane, Ctrl + Shift + wheel the back one.'],
    raytrace: ['raytrace on | off [samples n] [denoise 0-1]', 'Path tracing of the view (refines while the view rests).'],
    molecules: ['molecules [#N] palette cellular | illustrative | goodsell | okabe_ito | tol_bright | ibm | pastel | muted | vivid | studio | job | molecules [#N] colorBy type | class | score | depth | membrane | orientation | half | localres | molecules [#N] tomogram NAME | molecules [#N] type <key | name | all> [color c] [opacity 0-1] [outline true|false] [smooth Å | off] [copies all | bound | free] [boundColor c | off] [level x | default] [visible true|false] | molecules [#N] membrane <key | name | all> [color c] [opacity 0-1] [byLabel true|false] [outline true|false] [smooth rounds | off] [visible true|false] | molecules [#N] boundDistance Å | default | detail 0.5-4 | box true|false | molecules [#N] greys off | slice | slab [axis z|y|x] [position 0-1] [thickness Å] [invert true|false]',
                'A placement (a Place molecules job, opened with open or from its job page): the types\' colours (a palette in their order, or one per type), colouring, tomogram, and per type its colour, opacity, outline, a smooth surface (the map low-passed to that resolution), which copies (all, those bound to a membrane - within boundDistance of one - or the free ones) and their own colour; per membrane its colour, opacity and a colour per piece; the surfaces\' detail, the box edges and the tomogram\'s greys.'],
    slab: ['slab [#N] [thickness Å] [position -1..1] [axis z | y | x | view] [caps true | false] | slab [#N] off', 'A slab through a placement: the copies whose centre lies in it, the membranes cut at its faces (caps: the cut faces closed); position: its centre along the axis as a share of the tomogram\'s half extent; axis view: across the current view.'],
    save: ['save <name>.png [width w] [height h] [supersample n] [transparentBackground true] [samples n] [trace true|false] | save <name>.json', 'Export an image (PNG; trace true: path traced whatever the look; the size, dpi, background and fit otherwise the export settings\'): export ...) or save the scene in the project.'],
    undo: ['undo', 'Undo the last change.'],
    redo: ['redo', 'Redo the change undone last.'],
    help: ['help [command]', 'List the commands, or explain one.'],
  };
  const ALIASES = {colour: 'color', '~show': 'hide', '~surface': 'hide_surface', '~cartoon': 'hide_cartoon', '~select': 'select_clear', '~label': 'label_delete',
    '~distance': 'distance_delete', sel: 'select', windowsize: null};

  // commands other modules add (extend): name -> {usage, help, run(args, ctx, H), words, aliases, hidden}; H: LIB below
  const EXT = {};
  function extend(name, def) {
    EXT[name] = def;
    if (def.hidden) { /* (no help entry) */ } else if (!name.includes(' ')) COMMANDS[name] = [def.usage, def.help];
    else COMMANDS[name.split(' ')[0]][0] += ` | ${def.usage}`;
    for (const a of def.aliases || []) if (!Object.hasOwn(ALIASES, a)) ALIASES[a] = name;
  }
  function help(name) {
    if (!name) return 'Commands: ' + Object.keys(COMMANDS).join(', ') + '. Type help <command> for one. Specifications: #1 (a model or map of the list), /A (chains), :100-120 or :ATP (residues), @CA (atoms), protein, ligand, solvent, helix, strand, coil, backbone, sidechain, element N, copy 2, b > 50, $name (a saved selection), sel, all; joined with and, or, not (or &, |, ~) and parentheses; within 5 of :ATP (residues near it; atoms within 5 of: atoms). Sentences work too: show chain A as cartoon.';
    const c = COMMANDS[String(name).toLowerCase()] || COMMANDS[ALIASES[String(name).toLowerCase()]];
    if (!c) throw new Error(`no command '${name}'. Commands: ${Object.keys(COMMANDS).join(', ')}`);
    return `${c[0]} - ${c[1]}`;
  }

  // the positional words: a spec (if any) and the rest
  // the positional words: a spec (if any: its words together - /A /B, /A and helix, within 5 of :ATP) and the rest
  function split(args) {
    let p;
    try { p = SELM().prefix(args.map(String), {mode: 'command'}); } catch (e) {
      throw Object.assign(new Error(/^'|specification/.test(e.message) ? e.message : `the selection does not read: ${e.message}`), {selection: true});
    }
    if (!p) return [null, args.slice()];
    return [shapeOf(p.node), args.slice(0, p.start).concat(args.slice(p.end))];
  }
  const objsOf = (spec, ctx, kind) => {
    const all = ctx.objects(), w = wholeObjects(spec, all.length);
    if (w) for (const k of w) if (k < 0 || k >= all.length) throw new Error(`#${k + 1}: the scene has ${all.length} model${all.length === 1 ? '' : 's'} and maps`);
    return w ? w.filter(k => !kind || all[k].type === kind) : null;
  };
  // a warning of the command running (ctx.warn: the page's result collects them - result() below; elsewhere none): the
  // command did its part, but what it asked for is not, or not all, drawn
  const warn = (ctx, text) => { if (ctx && typeof ctx.warn === 'function' && text) ctx.warn(String(text)); };
  // @atom names atoms; the commands acting on whole residues (ss, label) refuse it (before, the atom was dropped and its
  // whole residue taken); colour, select and the display commands read atoms
  function noAtoms(spec) {
    if (!spec || !(spec.atoms || spec.atomic)) return;
    if (spec.compound) throw new Error(`'${spec.text}' names atoms, and here whole residues are read: give residues, chains or models (one atom, as /A:161@NZ, is read by distance, measure, marker, arrow and pointer)`);
    const res = toSelect(Object.assign({}, spec, {atoms: null, not: false}));
    throw new Error(`'@${spec.atoms.join(',')}' names atoms, and here whole residues are read: give ${res || 'the residues'} (one atom, as /A:161@NZ, is read by distance, measure, marker, arrow and pointer)`);
  }
  const selText = (spec, ctx) => {
    if (spec && spec.keyword === 'sel') { const s = ctx.selection ? ctx.selection() : ''; if (!s) throw new Error('nothing is selected'); return spec.not ? '~' + s : s; }
    const t = spec && spec.compound ? withSel(spec.text, ctx) : toSelect(spec);
    matchCheck(spec, t, ctx);
    return t;
  };
  // a compound specification's 'sel' written out as the selection now (sel and backbone: a layer of today's selection's
  // backbone, not of whatever is selected later)
  function withSel(text, ctx) {
    const S = SELM(), n = S.parse(text, {mode: 'command'});
    let used = false;
    const sub = x => {
      if (!x || typeof x !== 'object') return x;
      if (x.k === 'kw' && x.name === 'sel') {
        used = true; const s = ctx.selection ? ctx.selection() : '';
        if (!s) throw new Error('nothing is selected');
        return S.parse(s, {mode: 'text'});
      }
      const y = Object.assign({}, x);
      if (Array.isArray(x.a)) y.a = x.a.map(sub); else if (x.a) y.a = sub(x.a);
      if (x.of) y.of = sub(x.of);
      return y;
    };
    const out = sub(n);
    return used ? S.format(out) : text;
  }
  // (a part that matches nothing in the scene: said - the command still records it, so a script runs on)
  function matchCheck(spec, t, ctx) {
    if (!t || !ctx || !ctx.matches || !spec || !(spec.compound || spec.atoms || spec.chains || spec.residues || (spec.keyword && spec.keyword !== 'all'))) return;
    if (ctx.matches(t) === 0) warn(ctx, `${t} matches no ${spec.atoms || spec.atomic ? 'atom' : 'residue'} in the scene`);
  }
  function addRep(sp, select, style, color) {
    sp.reps = (sp.reps || []).concat([Object.assign({select: select || 'all', style}, color ? {color} : {})]);
  }
  // a display layer (show / hide): cartoon, atoms or surface on or off, the others kept (a surface shown: a surface layer)
  function addShow(sp, select, what, on) {
    const e = what === 'surface' && on ? {select: select || 'all', style: 'surface'} : {select: select || 'all', [what === 'atoms' ? 'atoms' : what]: on};
    sp.reps = (sp.reps || []).concat([e]);
  }
  // a command's graphics to write into: the page's recording copy (every key set or deleted counts as touched, even
  // with the value it had: the imported raytrace layer drops it - studio.js layerRules), else a plain copy
  const gOf = (sp, ctx) => (ctx && ctx.graphics ? ctx.graphics(sp) : (sp.graphics = Object.assign({}, sp.graphics)));
  const SIDES = {top: 'top', bottom: 'bottom', front: 'front', back: 'back', left: 'left', right: 'right'};

  // ------------------------------------------------------------------ the view's mouse moves as commands
  // A gesture (a drag, a wheel burst, a click that centres) from the camera a to the camera b, as ONE command that gives b
  // again from a: {rotation [qx, qy, qz, qw] (the viewer's: a turn about the screen's axes multiplies it on the right),
  // center [x, y, z] Å, shift [x, y] Å (the picture's, screen axes), distance Å}. A turn alone: turn x A y B z C (Euler
  // angles of the screen axes in that order, the zero ones left out: one axis for a drag along it); a shift alone: move;
  // a zoom alone: zoom f; a new centre with no shift: view center; anything else: view camera with every part. Precision:
  // 0.001 deg, 1e-4 Å, 7 digits of the zoom, 6 decimals of the quaternion - replayed, the camera within 1e-5 of b.
  const qmulV = (a, b) => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
  const qaxisV = (ax, ang) => { const s = Math.sin(ang / 2); return [ax[0] * s, ax[1] * s, ax[2] * s, Math.cos(ang / 2)]; };
  const AXV = {x: [1, 0, 0], y: [0, 1, 0], z: [0, 0, 1]};
  // q = qx(a) qy(b) qz(c) (radians): R = Rx Ry Rz, R02 = sin b, R12 = -sin a cos b, R22 = cos a cos b, R01 = -cos b sin c
  function eulerXYZ(q) {
    const [x, y, z, w] = q, R02 = 2 * (x * z + w * y), R12 = 2 * (y * z - w * x), R22 = 1 - 2 * (x * x + y * y);
    const R01 = 2 * (x * y - w * z), R00 = 1 - 2 * (y * y + z * z), R21 = 2 * (y * z + w * x), R11 = 1 - 2 * (x * x + z * z);
    const b = Math.asin(Math.max(-1, Math.min(1, R02)));
    if (Math.abs(R02) > 0.9999999) return [Math.atan2(R21, R11), b, 0];        // (gimbal: x and z turn about one axis)
    return [Math.atan2(-R12, R22), b, Math.atan2(-R01, R00)];
  }
  const fmt = (v, d) => { const t = (Math.abs(v) < 0.5 * Math.pow(10, -d) ? 0 : v).toFixed(d).replace(/(\.\d*?)0+$/, '$1').replace(/\.$/, ''); return t === '-0' ? '0' : t; };
  const sig = (v, n = 7) => String(+v.toPrecision(n));
  // a focus fog follows the view's centre: the line that moves it to residues (spec, as 'view' takes them) or a point
  // (center, A), its radius, softness, strength, fade and colour kept ('' without a focus fog or when it is there
  // already). The page runs it after a middle click, the roving detail's centring, Centre on the selection and a table
  // row's 'view' - never the 'view' command itself, so a script's lines do what they say
  function focusFollowLine(ff, {spec = '', center = null} = {}) {
    if (!ff || (!spec && !center)) return '';
    if (center) {
      const c = center.map(v => fmt(+v, 2)).join(',');
      return ff.center && !ff.select && ff.center.map(v => fmt(+v, 2)).join(',') === c ? '' : `fog focus center ${c}`;
    }
    return ff.select === String(spec).replace(/^\/+/, '') || ff.select === spec ? '' : `fog focus ${spec}`;
  }
  function viewLine(a, b) {
    if (!a || !b) return '';
    const conj = q => [-q[0], -q[1], -q[2], q[3]];
    let dq = qmulV(conj(a.rotation), b.rotation); const l = Math.hypot(...dq) * (dq[3] < 0 ? -1 : 1); dq = dq.map(x => x / l);
    // (a turn about one screen axis - a drag straight across, past 90 degrees too - as that axis alone; else Euler angles)
    const one = [0, 1, 2].find(k => [0, 1, 2].every(j => j === k || Math.abs(dq[j]) < 4e-6));
    const e = (one != null ? [0, 1, 2].map(j => (j === one ? 2 * Math.atan2(dq[one], dq[3]) : 0)) : eulerXYZ(dq)).map(r => fmt(r * 180 / Math.PI, 3));
    // (a change below what the line prints is none: a click, a drag back to where it began)
    const ds = [0, 1].map(i => fmt(b.shift[i] - a.shift[i], 4));
    const turned = e.some(t => t !== '0'), shifted = ds.some(t => t !== '0'), z = sig(a.distance / b.distance), zoomed = z !== '1';
    const moved = [0, 1, 2].some(i => fmt(b.center[i] - a.center[i], 4) !== '0');
    const parts = [turned, zoomed, shifted, moved].filter(Boolean).length;
    if (!parts) return '';
    if (parts === 1 && turned) return 'turn ' + ['x', 'y', 'z'].map((k, i) => (e[i] !== '0' ? `${k} ${e[i]}` : '')).filter(Boolean).join(' ');
    if (parts === 1 && shifted) return 'move ' + ['x', 'y'].map((k, i) => (ds[i] !== '0' ? `${k} ${ds[i]}` : '')).filter(Boolean).join(' ');
    if (parts === 1 && zoomed) return `zoom ${z}`;
    if (moved && !turned && !zoomed && b.shift.every(v => fmt(v, 4) === '0')) return `view center ${b.center.map(v => fmt(v, 4)).join(',')}`;
    return cameraLine(b);
  }
  // a view as one absolute line (view camera ...: the same view typed from anywhere; the interface's edge-on / face-on)
  const cameraLine = b => `view camera rotation ${b.rotation.map(v => fmt(v, 6)).join(',')} center ${b.center.map(v => fmt(v, 4)).join(',')} shift ${b.shift.map(v => fmt(v, 4)).join(',')} distance ${sig(b.distance, 8)}`;
  // a command that is a recipe of others (interface view / focus / clip / fog / context): the underlying commands run
  // in order - the page's ctx.expand logs each ('→ line'), undoes them as one step and redraws once; elsewhere (node,
  // celeris render) one after the other
  async function runLines(lines, ctx) {
    const L = lines.filter(Boolean);
    if (ctx.expand) return ctx.expand(L, ctx);
    const out = [];
    for (const l of L) { if (ctx.say) ctx.say(l); out.push(await run(l, ctx)); }
    return out.filter(Boolean).join(' · ');
  }
  // one command's outcome: {status: 'done' | 'warning' | 'refused', message, warnings} - never throws. A refused command
  // changed nothing (its error is the message); a warning: it ran, and warn(ctx, ...) said what is not drawn as asked.
  // runner(line, ctx) -> message: how the line runs (the page: as a sentence too); default run. ctx.warn is the
  // collector's (ctx copied, so a recipe's and a sentence's commands report into the same list)
  async function result(line, ctx, runner = run) {
    const warnings = [], cx = Object.assign({}, ctx, {warn: t => { if (t && !warnings.includes(t)) warnings.push(t); }});
    try {
      const out = await runner(line, cx);
      const message = out && typeof out === 'object' ? out.message || '' : out == null ? '' : String(out);
      return Object.assign(out && typeof out === 'object' ? out : {}, {status: warnings.length ? 'warning' : 'done', message, warnings});
    } catch (e) {
      return {status: 'refused', message: (e && e.message) || String(e), warnings};
    }
  }
  // a turn line replayed on a quaternion (the tests' and the page's check): turn x A y B ... -> q x qaxis ...
  const turnQuat = (q, steps) => steps.reduce((p, [ax, deg]) => qmulV(p, qaxisV(AXV[ax], deg * Math.PI / 180)), q);

  // objects removed (close; the model panel's ×): the layers, labels, alignments and attribute files of the others kept,
  // their numbers following; the distances go (atoms named by number)
  function removeObjects(sp, ks) {
    for (const i of [...new Set(ks)].sort((a, b) => b - a)) {
      sp.objects.splice(i, 1);
      const fix = list => list.filter(e => e.object !== i).map(e => (e.object != null && e.object > i ? Object.assign(e, {object: e.object - 1}) : e));
      sp.reps = fix(sp.reps || []); sp.labels = fix(sp.labels || []);
      if (sp.interface && sp.interface.object === i) sp.interface = null;
      else if (sp.interface && sp.interface.object > i) sp.interface.object--;
      sp.distances = [];
      const keep = n => (n === i ? null : n > i ? n - 1 : n);
      sp.comparisons = (sp.comparisons || []).filter(c => keep(c.ref) != null && keep(c.mob) != null).map(c => Object.assign(c, {ref: keep(c.ref), mob: keep(c.mob)}));
      sp.attributes = (sp.attributes || []).filter(a => a.object !== i).map(a => (a.object != null ? Object.assign(a, {object: keep(a.object)}) : a));
      // the sequence viewer's models and the analyses' selections that name models (#N: the removed one drops them)
      if (sp.sequence_view && sp.sequence_view.objects) {
        sp.sequence_view.objects = sp.sequence_view.objects.map(keep).filter(n => n != null);
        if (!sp.sequence_view.objects.length) delete sp.sequence_view;
      }
      // (a selection text: its models renumbered through the grammar - #2,3/A, #1-3 -, the closed one gone from a list, a
      // part left with no model #0 (nothing); a text the grammar does not read - an atom's #1/A:161:NZ - by its #N)
      const renRe = t => String(t).replace(/#(\d+)/g, (m, d) => { const n = keep(+d - 1); return n == null ? '#0' : '#' + (n + 1); });
      const ren = t => {
        if (t == null || !/#\d/.test(String(t))) return t;
        let n;
        try { n = JSON.parse(JSON.stringify(SELM().parse(String(t), {mode: 'text'}))); } catch (e) { return renRe(t); }
        const walk = x => {
          if (!x || typeof x !== 'object') return;
          if (x.k === 'h' && x.models) { const m = x.models.map(k => (k < 0 ? null : keep(k))).filter(k => k != null); x.models = m.length ? [...new Set(m)] : [-1]; }
          if (Array.isArray(x.a)) x.a.forEach(walk); else walk(x.a);
          walk(x.of);
        };
        walk(n);
        return SELM().format(n);
      };
      if (sp.analysis) sp.analysis = sp.analysis.map(e => Object.assign(e, {a: ren(e.a)}, e.b != null ? {b: ren(e.b)} : {}, e.sum != null ? {sum: ren(e.sum)} : {}))
        .filter(e => ![e.a, e.b, e.sum].some(x => x != null && /#0\b/.test(x)));
      // every other selection naming models by number (layers, labels, annotations' places, fades, zones): a later model
      // keeps its own residues (#3 -> #2), the closed one's become #0 (nothing) - a layer or label of it alone goes
      const renAll = x => {
        if (Array.isArray(x)) { x.forEach(renAll); return; }
        if (!x || typeof x !== 'object') return;
        for (const [key, val] of Object.entries(x)) {
          if (SEL_KEYS.has(key) && typeof val === 'string') x[key] = ren(val); else if (val && typeof val === 'object') renAll(val);
        }
      };
      for (const [key, val] of Object.entries(sp)) if (key !== 'analysis' && key !== 'selections') renAll(val);
      // the selection now and the saved selections (texts: #0 in them selects nothing)
      if (typeof sp.selection === 'string' && sp.selection) sp.selection = ren(sp.selection);
      if (sp.selections && typeof sp.selections === 'object') for (const k of Object.keys(sp.selections)) sp.selections[k] = ren(sp.selections[k]);
      const only0 = e => typeof e.select === 'string' && /^\s*#0\b/.test(e.select) && !e.select.includes(',');
      sp.reps = sp.reps.filter(e => !only0(e)); sp.labels = sp.labels.filter(e => !only0(e));
      // a morph through the closed model: gone; through later ones: renumbered
      if (sp.morph && Array.isArray(sp.morph.models)) {
        if (sp.morph.models.includes(i) || (sp.morph.maps || []).includes(i)) delete sp.morph;
        else { sp.morph.models = sp.morph.models.map(keep); if (sp.morph.maps) sp.morph.maps = sp.morph.maps.map(keep); }
      }
    }
  }
  const SEL_KEYS = new Set(['select', 'model_select', 'atom']);

  // ------------------------------------------------------------------ an object's panel settings (set #N ...)
  const OBJ_FINISH = {matte: [1, 0], satin: [0.5, 0.04], glossy: [0.25, 0.08], metal: [0.3, 0.6]};
  const COLOR_BY_KEYS = ['chain', 'entity', 'ss', 'element', 'rainbow', 'rainbow_model', 'hydrophobicity', 'coulombic', 'conservation', 'restype', 'clustal',
    'resname', 'contact', 'burial', 'distance', 'depth', 'alternate', 'b', 'q', 'cc', 'attribute', 'single'];
  const NUC_STYLES = {default: null, slab: ['slab', null], rings: ['slab', 'ring'], fill: ['fill', null], ladder: ['ladder', null], stubs: ['stubs', null], sticks: ['sticks', null], off: ['off', null]};
  function setCmd(args, ctx) {
    const k = +args[0].slice(1) - 1, all = ctx.objects(), o0 = all[k];
    if (!o0) throw new Error(`set #${k + 1}: the scene has ${all.length} model${all.length === 1 ? '' : 's'} and maps`);
    const KEYS = ['colorBy', 'color', 'range', 'alignment', 'transparency', 'finish', 'roughness', 'nucleotides', 'nucleotideColor', 'palette'];
    const [opt, rest] = options(args.slice(1), KEYS, 'set'); unknown('set', rest, KEYS.join(', '));
    if (!Object.keys(opt).length) throw new Error(`set #${k + 1}: give a setting (${KEYS.join(', ')})`);
    const model = o0.type === 'model', map = o0.type === 'map';
    if (!model && ['colorBy', 'color', 'range', 'alignment', 'transparency', 'nucleotides', 'nucleotideColor', 'palette'].some(x => opt[x] != null))
      throw new Error(`set #${k + 1}: a ${o0.type}'s ${map ? 'look is the volume command\'s (volume #' + (k + 1) + ' colorBy ...)' : 'colours are the molecules command\'s'}; set takes its finish and roughness`);
    let cb = null, col = null, rng, tr, fin = null, rough = null, nuc, ncol = null;
    if (opt.colorBy != null) { cb = COLOR_BY_KEYS.find(x => x.toLowerCase() === String(opt.colorBy).toLowerCase()); if (!cb) throw new Error(`colorBy: ${COLOR_BY_KEYS.join(', ')}`); }
    if (opt.color != null) { col = colourOf(opt.color, ctx); if (!col) throw new Error(`color: '${opt.color}' is not a colour`); }
    if (opt.range != null) { if (String(opt.range).toLowerCase() === 'auto') rng = null; else { const r = String(opt.range).split(',').map(x => num(x, 'range')); if (r.length !== 2 || r[0] === r[1]) throw new Error('range: lo,hi (two different numbers) or auto'); rng = r; } }
    if (opt.transparency != null) tr = num(opt.transparency, 'transparency', 0, 0.9);
    if (opt.finish != null) { fin = String(opt.finish).toLowerCase(); if (fin !== 'scene' && !OBJ_FINISH[fin]) throw new Error('finish: matte, satin, glossy, metal or scene'); }
    if (opt.roughness != null) rough = num(opt.roughness, 'roughness', 0.04, 1);
    if (opt.nucleotides != null) { const v = String(opt.nucleotides).toLowerCase(); if (!Object.hasOwn(NUC_STYLES, v)) throw new Error('nucleotides: default, slab, rings, fill, ladder, stubs, sticks or off'); nuc = NUC_STYLES[v]; }
    if (opt.nucleotideColor != null) { ncol = String(opt.nucleotideColor).toLowerCase(); if (!['model', 'base'].includes(ncol)) throw new Error('nucleotideColor: model or base'); }
    return ctx.change(sp => {
      const o = sp.objects[k];
      if (cb != null) { o.color_by = cb; delete o.color_range; if (cb === 'attribute' && !o.attribute && ctx.defaultAttribute) o.attribute = ctx.defaultAttribute(k); }
      if (col != null) { o.color = col; o.color_by = 'single'; }
      if (opt.alignment != null) { o.alignment = String(opt.alignment); o.color_by = 'conservation'; }
      if (rng !== undefined) { if (rng) o.color_range = rng; else delete o.color_range; }
      if (opt.palette != null) { const v = String(opt.palette).toLowerCase(); if (['default', 'none'].includes(v)) delete o.palette; else o.palette = v; }   // (an attribute's palette)
      if (tr !== undefined) o.transparency = tr || null;
      if (fin === 'scene') { o.roughness = null; o.reflectivity = null; } else if (fin) [o.roughness, o.reflectivity] = OBJ_FINISH[fin];
      if (rough != null) { o.roughness = rough; if (o.reflectivity == null) o.reflectivity = 0; }
      if (nuc !== undefined || ncol != null) {          // (the model's nucleotides: style and colour; default / model: none of its own)
        const d = Object.assign({}, o.nucleotides);
        if (nuc !== undefined) { d.style = nuc ? nuc[0] : null; d.shape = nuc && nuc[0] === 'slab' ? nuc[1] : null; }
        if (ncol != null) d.color = ncol;
        for (const x of Object.keys(d)) if (d[x] == null || d[x] === '' || (x === 'color' && d[x] === 'model')) delete d[x];
        if (Object.keys(d).length) o.nucleotides = d; else delete o.nucleotides;
      }
      return `#${k + 1}: ${Object.keys(opt).map(x => x + ' ' + opt[x]).join(', ')}`;
    }, 'settings');
  }
  // the display layers (spec reps)
  function layerCmd(args, ctx) {
    const a0 = (args[0] || '').toLowerCase();
    if (a0 === 'chain') {                              // a chain's own layer 'chain #k/X' (first: later layers go over it)
      const m = /^#(\d+)\/([A-Za-z0-9]{1,4}(?:-[A-Za-z0-9]{1,10})?)$/.exec(args[1] || '');
      if (!m) throw new Error('layer chain #N/X [color c | none] [style s] [shown true | false] [surface true | false | default] [transparency t] [surfaceColor c | none] (layer chain #1/A color red)');
      const KEYS = ['color', 'style', 'shown', 'surface', 'transparency', 'surfaceColor'];
      const [opt, rest] = options(args.slice(2), KEYS, 'layer'); unknown('layer', rest, KEYS.join(', '));
      if (!Object.keys(opt).length) throw new Error(`layer chain: give a setting (${KEYS.join(', ')})`);
      const noneWord = v => ['none', 'off'].includes(String(v).toLowerCase());
      let c; if (opt.color != null) { c = noneWord(opt.color) ? null : colourOf(opt.color, ctx); if (c === null && !noneWord(opt.color)) throw new Error(`color: '${opt.color}' is not a colour`); }
      // the chain's surface apart: shown or not (default: as the model's style says), its
      // transparency (0 .. 0.9, as layer N transparency; 0: opaque) and a colour of the surface alone (none: the chain's)
      let surf, tr, sc;
      if (opt.surface != null) surf = String(opt.surface).toLowerCase() === 'default' ? null : truthy(opt.surface, 'surface');
      if (opt.transparency != null) tr = num(opt.transparency, 'transparency', 0, 0.9);
      if (opt.surfaceColor != null) { sc = noneWord(opt.surfaceColor) ? null : colourOf(opt.surfaceColor, ctx); if (sc === null && !noneWord(opt.surfaceColor)) throw new Error(`surfaceColor: '${opt.surfaceColor}' is not a colour`); }
      const st = opt.style != null ? String(opt.style).toLowerCase() : null;
      if (st != null && !['keep', 'cartoon', 'sticks', 'ball', 'spheres', 'surface'].includes(st)) throw new Error('style: keep (as the model), cartoon, sticks, ball, spheres or surface');
      const name = `chain #${m[1]}/${m[2]}`;
      return ctx.change(sp => {
        const L = sp.reps = sp.reps || []; let e = L.find(x => x.name === name);
        if (!e) { e = {select: `#${m[1]}/${m[2]}`, style: 'keep', name}; L.unshift(e); }
        if (c !== undefined) { if (c) { e.color = c; if (e.style === 'hidden') e.style = 'keep'; } else delete e.color; }
        // (a chain's style is its whole look: in sticks, ball and stick or spheres without its cartoon - as the model's own)
        if (st != null) { e.style = st; if (['sticks', 'ball', 'spheres'].includes(st)) e.cartoon = false; else delete e.cartoon; }
        if (opt.shown != null) { e.style = truthy(opt.shown, 'shown') ? (e.shown || 'keep') : 'hidden'; delete e.shown; }
        if (surf !== undefined) { if (surf === null) delete e.surface; else e.surface = surf; }
        if (tr !== undefined) { if (tr > 0) e.transparency = tr; else delete e.transparency; }
        if (sc !== undefined) { if (sc) e.surface_color = sc; else delete e.surface_color; }
        if (e.style === 'keep' && !e.color && e.cartoon == null && e.surface == null && e.transparency == null && !e.surface_color) sp.reps = L.filter(x => x !== e);
        return `${name}: ${Object.keys(opt).map(x => x + ' ' + opt[x]).join(', ')}`;
      }, 'chain ' + m[2]);
    }
    if (a0 === 'add') {                                // layer add spec style s [color c] [transparency t] [name "n"]
      const [opt, words] = options(args.slice(1), ['style', 'color', 'transparency', 'name'], 'layer');
      const [spec, rest] = split(words); unknown('layer', rest, 'style, color, transparency, name');
      const st = String(opt.style || '').toLowerCase();
      if (!['keep', 'cartoon', 'sticks', 'ball', 'spheres', 'surface', 'hidden', 'snfg', 'snfg_sticks'].includes(st)) throw new Error('layer add: style keep, cartoon, sticks, ball, spheres, surface, hidden, snfg or snfg_sticks');
      const e = {select: selText(spec, ctx) || 'all', style: st};
      if (opt.transparency != null) e.transparency = num(opt.transparency, 'transparency', 0, 0.9);
      if (opt.color != null) { e.color = colourOf(opt.color, ctx); if (!e.color) throw new Error(`color: '${opt.color}' is not a colour`); }
      if (opt.name != null) e.name = String(opt.name).trim().slice(0, 60);
      return ctx.change(sp => { sp.reps = (sp.reps || []).filter(x => !(e.name && x.name === e.name)).concat([e]); return `layer ${e.name || e.select}: ${st}`; }, 'layer');
    }
    if (!/^\d+$/.test(a0)) throw new Error('layer N up | down | delete | name "text" | transparency t, layer add ..., or layer chain #N/X ...');
    const op = (args[1] || '').toLowerCase();
    return ctx.change(sp => {
      const L = sp.reps || [], i = num(a0, 'layer', 1, Math.max(1, L.length)) - 1, e = L[i];
      if (!e) throw new Error(`layer ${a0}: the scene has ${L.length} layer${L.length === 1 ? '' : 's'}`);
      if (op === 'up' || op === 'down') { const j = i + (op === 'up' ? -1 : 1); if (j >= 0 && j < L.length) [L[i], L[j]] = [L[j], L[i]]; return `layer ${i + 1} ${op}`; }
      if (op === 'delete') { L.splice(i, 1); return `layer ${i + 1} removed`; }
      if (op === 'name') { const v = String(args[2] ?? '').trim(); if (v) e.name = v.slice(0, 60); else delete e.name; return `layer ${i + 1} named ${v || '(none)'}`; }
      if (op === 'transparency') { const v = num(args[2], 'transparency', 0, 0.9); if (v > 0) e.transparency = v; else delete e.transparency; return `layer ${i + 1}: transparency ${v}`; }
      throw new Error('layer N up | down | delete | name "text" | transparency t');
    }, 'layer');
  }

  // ------------------------------------------------------------------ scene lights (the Lights panel's fields)
  const LIGHT_FIELDS = ['name', 'intensity', 'color', 'temperature', 'azimuth', 'elevation', 'angle', 'radius', 'cone', 'blend', 'shape', 'size',
    'distance', 'position', 'target'];
  // a new light's settings as the panel makes one (studio.js newLight; its place apart)
  function lightOf(kind) {
    const L = {kind, on: true, intensity: kind === 'sun' ? 0.6 : 1, color: '#ffffff'};
    if (kind === 'sun') return Object.assign(L, {azimuth: -60, elevation: 35, angle: 3});
    if (kind === 'point') L.radius = 3;
    if (kind === 'spot') Object.assign(L, {radius: 2, cone: 40, blend: 0.3});
    if (kind === 'area') Object.assign(L, {shape: 'rect', size: [24, 24]});
    return L;
  }
  const xyz = (v, name) => { const d = String(v).split(',').map(x => num(x, name)); if (d.length !== 3) throw new Error(`${name}: three numbers x,y,z (Å)`); return d; };
  // the typed fields -> values (checked before the change)
  function lightFields(opt, ctx) {
    const f = {};
    if (opt.name != null) f.name = String(opt.name).trim().slice(0, 40);
    if (opt.intensity != null) f.intensity = num(opt.intensity, 'intensity', 0, 20);
    if (opt.color != null) { f.color = colourOf(opt.color, ctx); if (!f.color) throw new Error(`color: '${opt.color}' is not a colour`); }
    if (opt.temperature != null) f.temperature = ['off', 'none', 'false'].includes(String(opt.temperature).toLowerCase()) ? null : num(opt.temperature, 'temperature', 1000, 12000);
    for (const [k, lo, hi] of [['azimuth', -180, 180], ['elevation', -90, 90], ['angle', 0, 20], ['radius', 0, 50], ['cone', 1, 90], ['blend', 0, 1], ['distance', 0, 1000]])
      if (opt[k] != null) f[k] = num(opt[k], k, lo, hi);
    if (opt.shape != null) { const v = {rect: 'rect', rectangle: 'rect', disk: 'disk', disc: 'disk'}[String(opt.shape).toLowerCase()]; if (!v) throw new Error('shape: rect or disk'); f.shape = v; }
    if (opt.size != null) { const d = String(opt.size).split(',').map(x => num(x, 'size', 1, 1000)); if (d.length !== 2) throw new Error('size: width,height (Å)'); f.size = d; }
    if (opt.position != null) f.position = xyz(opt.position, 'position');
    if (opt.target != null) f.target = xyz(opt.target, 'target');
    return f;
  }
  // the fields onto a light, as the panel sets each: target before position, then the distance along the line
  function setLight(L, f, opt, ctx) {
    for (const k of ['name', 'intensity', 'azimuth', 'elevation', 'angle', 'radius', 'cone', 'blend', 'shape', 'size']) if (k in f) { if (k === 'name' && !f.name) delete L.name; else L[k] = f[k]; }
    if ('color' in f) { L.color = f.color; if (!('temperature' in f)) delete L.temperature; }
    if ('temperature' in f) { if (f.temperature == null) delete L.temperature; else L.temperature = f.temperature; }
    if (f.target) L.target = f.target;
    if (f.position) L.position = f.position;
    if (f.distance != null && opt.distance != null) {        // (a light at its target - distance 0 - moves out along the view)
      let d = L.position.map((p, i) => p - L.target[i]), n = Math.hypot(...d);
      if (n < 1e-6) { if (!ctx.screenAxes) throw new Error('light distance: not available here'); d = ctx.screenAxes()[2]; n = Math.hypot(...d) || 1; }
      L.position = L.target.map((t, i) => +(t + d[i] / n * Math.max(0, f.distance)).toFixed(2));
    }
  }

  // ------------------------------------------------------------------ the Graphics panel's settings by name
  // (each option has a command behind it) graphics <name> <value> [<name> <value> ...]: one
  // setting of web/studio.js's Graphics panel (RG) as the panel sets it - panelSet is the panel's own setter (studio.js
  // ctlSet calls it), so a logged line typed again gives the same spec. Names: the spec's graphics keys (numbers in
  // volume.js GRAPHICS_RANGES, words in GRAPHICS_CHOICES) and the scene's own: lighting, material, look, outlines,
  // depthCue (spec fog), chainColors, background, mapColor, finish, aoOn; the value default: the preset's again
  let VOLC = null;
  const volume = () => {
    if (root.CelerisVolume) return root.CelerisVolume;
    if (!VOLC && typeof module !== 'undefined' && module.exports) {         // (node: volume.js in a context of its own)
      // (the viewer's script is these files, in this order: webfiles.VOLUME_JS, checked by tests/test_volume_parts.py)
      const files = ['volsettings.js', 'volshaders.js', 'volpost.js', 'voltracelib.js', 'voltrace.js', 'volviewtrace.js',
        'volviewocc.js', 'volviewmesh.js', 'volviewdraw.js', 'volviewapi.js', 'volume.js'];
      const w = {}, vm = require('vm'), cx = vm.createContext({window: w});
      for (const f of files) vm.runInContext(require('fs').readFileSync(require('path').join(__dirname, f), 'utf8'), cx);
      VOLC = w.CelerisVolume;
    }
    return VOLC;
  };
  const PALETTE_NAMES = ['studio', 'okabe_ito', 'tol_bright', 'muted', 'tol_light', 'tol_vibrant', 'ibm', 'pastel', 'goodsell', 'illustrative', 'cellular',
    'named', 'primary', 'vivid', 'greys', 'viridis', 'cividis', 'magma', 'plasma'];              // (studiocolour.js LIBRARY; viewspec CHAIN_COLORS)
  const FINISHES = {soft_satin: [0.55, 0.04], matte: [1, 0], satin: [0.5, 0.04], glossy: [0.25, 0.08]};
  // renamed words (viewspec.py CHOICE_ALIASES): the old one reads as the new one
  const PANEL_ALIASES = {look: {classic: 'dim_rim'}, finish: {classic: 'soft_satin'}, chainColors: {classic: 'named'}, rtLights: {classic: 'key_dome'}};
  // where: top (spec[key]), colors (spec.colors[key]), finish, aoon, else graphics[key]; type: num [lo, hi] | int | bool |
  // words | hex | hexnone (a colour or '' - none)
  const PANEL_SCENE = {
    lighting: {where: 'top', key: 'lighting', words: ['simple', 'soft', 'full']},
    material: {where: 'top', key: 'material', words: ['flat', 'matte', 'soft', 'standard', 'full']},
    look: {where: 'top', key: 'look', words: ['bright', 'dim_rim', 'coot', 'cootchain']},
    outlines: {where: 'top', key: 'outlines', type: 'bool'},
    depthCue: {where: 'top', key: 'fog', num: [0, 1]},
    chainColors: {where: 'top', key: 'chain_colors', words: PALETTE_NAMES},
    background: {where: 'colors', key: 'bg', type: 'hex'}, mapColor: {where: 'colors', key: 'base', type: 'hex'},
    finish: {where: 'finish', key: 'finish', words: ['soft_satin', 'matte', 'satin', 'glossy']},
    aoOn: {where: 'aoon', key: 'aoOn', type: 'bool'}};
  let PANEL = null;
  function panelKeys() {
    if (PANEL) return PANEL;
    const V = volume() || {}, R = V.GRAPHICS_RANGES || {}, W = V.GRAPHICS_CHOICES || {};
    PANEL = {};
    for (const [k, r] of Object.entries(R)) PANEL[k] = {where: 'g', key: k, num: r};
    for (const [k, w] of Object.entries(W)) PANEL[k] = {where: 'g', key: k, words: w};
    Object.assign(PANEL, {rtSamples: {where: 'g', key: 'rtSamples', int: [1, 16384]}, rtSpeckSeed: {where: 'g', key: 'rtSpeckSeed', int: [0, 99999]},
      rtQmc: {where: 'g', key: 'rtQmc', type: 'bool'}, outlineColor: {where: 'g', key: 'outlineColor', type: 'hex'},
      rtHazeColor: {where: 'g', key: 'rtHazeColor', type: 'hex'}, bgGradient: {where: 'g', key: 'bgGradient', type: 'hexnone'},
      rtCloudColor: {where: 'g', key: 'rtCloudColor', type: 'hexnone'}, rtSpeckColor: {where: 'g', key: 'rtSpeckColor', type: 'hexnone'}}, PANEL_SCENE);
    return PANEL;
  }
  const panelName = name => { const P = panelKeys(), l = String(name).toLowerCase(); return Object.keys(P).find(k => k.toLowerCase() === l) || null; };
  // a value as typed -> the panel's value (null: the preset's)
  function panelValue(name, v, ctx) {
    const d = panelKeys()[name], s = String(v ?? '');
    if (['default', 'preset'].includes(s.toLowerCase())) return null;
    if (d.num) return num(s, name, d.num[0], d.num[1]);
    if (d.int) { const x = num(s, name, d.int[0], d.int[1]); if (!Number.isInteger(x)) throw new Error(`${name}: a whole number`); return x; }
    if (d.type === 'bool') return truthy(s, name);
    if (d.words) {
      const al = PANEL_ALIASES[name] || {}, s1 = Object.hasOwn(al, s.toLowerCase()) ? al[s.toLowerCase()] : s;
      const w = d.words.find(x => String(x).toLowerCase() === s1.toLowerCase());
      if (w == null) throw new Error(`graphics ${name}: ${d.words.join(', ')} or default`);
      return w;
    }
    if (d.type === 'hexnone' && ['none', 'off', 'map', 'light', ''].includes(s.toLowerCase())) return '';
    const c = colourOf(s, ctx); if (!c) throw new Error(`graphics ${name}: '${s}' is not a colour`);
    return c;
  }
  // a value -> its word in a command line (the panel's log)
  const panelWord = v => (v == null ? 'default' : v === '' ? 'none' : typeof v === 'boolean' ? String(v) : String(v));
  // the panel's change of one setting (studio.js ctlSet): the spec's own value, or none (v null: the preset's). E: the
  // effective look before it (occlusion on takes the strength shown). The raytrace layer (a scene's from render.py or a
  // file, over graphics) loses the same keys - else the change would not show; a quality takes that layer's samples /
  // bounces / denoiser with it; path tracing off drops the layer
  function panelSet(sp, name, v, E) {
    const d = panelKeys()[name]; if (!d) throw new Error(`graphics: no setting '${name}'`);
    if (d.where === 'top') { if (v == null) delete sp[d.key]; else sp[d.key] = v; return; }
    if (d.where === 'colors') { sp.colors = Object.assign({}, sp.colors); if (v == null) delete sp.colors[d.key]; else sp.colors[d.key] = v; return; }
    if (d.where === 'aoon') {                         // (on: the strength back from 0, and soft lighting when simple)
      if (v == null) return panelSet(sp, 'ao', null, E);
      if (v && E.lighting === 'simple') sp.lighting = 'soft';
      return panelSet(sp, 'ao', v ? (E.graphics.ao > 0 ? E.graphics.ao : 1) : 0, E);
    }
    const k = d.key, g = sp.graphics = Object.assign({}, sp.graphics);
    if (sp.raytrace && typeof sp.raytrace === 'object') {
      const R = sp.raytrace = Object.assign({}, sp.raytrace);
      const keys = d.where === 'finish' ? ['rtRoughness', 'rtReflectivity'] : k === 'rtQuality' ? ['rtQuality', 'rtSamples', 'rtBounces', 'rtDenoise']
        : ['rtSamples', 'rtBounces', 'rtDenoise'].includes(k) ? [k, 'rtQuality'] : [k];
      keys.forEach(x => { if (x !== 'raytrace') delete R[x]; });
      if (k === 'raytrace' && (v == null || v === 'off')) sp.raytrace = false;     // ("use the preset's" too: the layer would keep it on)
    }
    if (d.where === 'finish') {
      if (v == null) { delete g.rtRoughness; delete g.rtReflectivity; }
      else if (FINISHES[v]) [g.rtRoughness, g.rtReflectivity] = FINISHES[v];
      return;
    }
    if (v == null) { delete g[k]; if (k === 'rtQuality') ['rtSamples', 'rtBounces', 'rtDenoise'].forEach(x => delete g[x]); return; }
    g[k] = v;
    if (k === 'rtQuality' && v !== 'custom') ['rtSamples', 'rtBounces', 'rtDenoise'].forEach(x => delete g[x]);
    if (['rtSamples', 'rtBounces', 'rtDenoise'].includes(k)) g.rtQuality = 'custom';
  }
  // the command that sets one panel setting (the panel's log line): the commands of their own where they set exactly that
  // key (lighting intensity, camera ortho, palette, set bgColor, graphics silhouettes / floor / tone ...), else graphics <name>
  const PANEL_LINES = {raytrace: v => `raytrace ${v === 'progressive' ? 'on' : 'off'}`, key: v => `lighting intensity ${v}`,
    ambient: v => `lighting ambientIntensity ${v}`, azimuth: v => `lighting azimuth ${v}`, elevation: v => `lighting elevation ${v}`,
    outlines: v => `graphics silhouettes ${v}`, outlineWidth: v => `graphics silhouettes width ${v}`, outlineColor: v => `graphics silhouettes color ${v}`,
    outlineSensitivity: v => `graphics silhouettes depthJump ${v}`, projection: v => `camera ${v === 'orthographic' ? 'ortho' : 'mono'}`,
    fov: v => `camera fieldOfView ${v}`, background: v => `set bgColor ${v}`, quality: v => `graphics quality ${v}`,
    rtTone: v => `graphics tone ${v}`, bloom: v => `graphics bloom ${v}`, bgGradient: v => `graphics gradient ${v || 'off'}`, rtFloor: v => `graphics floor ${v}`,
    rtEnv: v => `graphics environment ${v}`, rtCloud: v => `graphics cloud ${v}`, rtHaze: v => `graphics haze ${v}`, rtSpecks: v => `graphics specks ${v}`};
  const panelLine = (name, v) => (v != null && PANEL_LINES[name] ? PANEL_LINES[name](v) : `graphics ${name} ${panelWord(v)}`);
  // the raytrace layer after a command's change of graphics from g0 (studio.js ctx.change): the same keys as panelSet
  // clears - every key the command set or deleted (touched: with the value it had too), and any that changed
  function layerRules(sp, g0, touched = null) {
    const R = sp.raytrace; if (!R || typeof R !== 'object') return;
    const g = sp.graphics || {}, same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
    const changed = [...new Set([...Object.keys(g), ...Object.keys(g0)])].filter(k => !same(g[k], g0[k]) || (touched && touched.has(k)))
      .concat(touched ? [...touched].filter(k => !(k in g) && !(k in g0)) : []);
    if (changed.includes('raytrace') && g.raytrace !== 'progressive') { sp.raytrace = false; return; }
    const R2 = Object.assign({}, R);
    for (const k of changed) {
      if (k === 'raytrace') continue;
      delete R2[k];
      if (k === 'rtQuality') ['rtSamples', 'rtBounces', 'rtDenoise'].forEach(x => delete R2[x]);
      if (['rtSamples', 'rtBounces', 'rtDenoise'].includes(k)) delete R2.rtQuality;
      if (k === 'rtRoughness' || k === 'rtReflectivity') { delete R2.rtRoughness; delete R2.rtReflectivity; }
    }
    sp.raytrace = R2;
  }
  // graphics <name> <value> ...: the pairs in order, one change (one undo step); the raytrace layer as panelSet leaves it
  function panelCommand(args, ctx) {
    if (!args.length || args.length % 2) throw new Error('graphics <setting> <value> [<setting> <value> ...] (graphics rtFill 1.5, graphics ao default)');
    const pairs = [];
    for (let i = 0; i < args.length; i += 2) {
      const name = panelName(args[i]); if (!name) throw new Error(`graphics: no setting '${args[i]}' (help graphics)`);
      pairs.push([name, panelValue(name, args[i + 1], ctx)]);
    }
    return ctx.change(sp => {
      for (const [name, v] of pairs) {
        const E = ctx.effective ? ctx.effective(sp) : {lighting: sp.lighting || 'simple', graphics: Object.assign({}, sp.graphics)};
        panelSet(sp, name, v, E);
      }
      return pairs.map(([n, v]) => `${n} ${panelWord(v)}${v == null ? ' (the preset\'s)' : ''}`).join(', ');
    }, 'graphics', {ownLayer: true});
  }
  // (coulombic on a part: its cartoon and atoms by their residues' formal charges, a molecular surface over them by the
  // Coulombic potential - studioscene updateField; the ligand site's pocket surface)
  const PART_SCHEMES = new Set(['chain', 'entity', 'ss', 'b', 'hydrophobicity', 'coulombic', 'q', 'cc', 'rainbow', 'rainbow_model',
    'restype', 'clustal', 'resname', 'contact', 'burial', 'distance', 'depth', 'alternate']);
  const REPSTYLE = {stick: 'sticks', sticks: 'sticks', ball: 'ball', sphere: 'spheres', spheres: 'spheres', cartoon: 'cartoon', cartoons: 'cartoon',
    snfg: 'snfg', symbols: 'snfg', snfgsticks: 'snfg_sticks', snfg_sticks: 'snfg_sticks'};
  // the tube look (cartoon style tube): style #N tube [radius r] - a whole model's cartoon as a uniform tube; trace: a thin one
  const TUBE_WORDS = {tube: null, trace: 0.3, worm: null, ribbon: null}, THIN_TRACE = 0.3;

  async function run(line, ctx) {
    const t = tokens(line);
    if (!t.length) return '';
    let cmd = t[0].toLowerCase();
    const args = t.slice(1);
    if (Object.hasOwn(ALIASES, cmd)) {
      if (ALIASES[cmd] === null) throw new Error(`'${t[0]}' is not available in the Studio: the picture's size is set at export (save image.png width 3000)`);
      cmd = ALIASES[cmd];
    }
    if (cmd === 'hide_surface') { cmd = 'hide'; args.push('surfaces'); }
    if (cmd === 'hide_cartoon') { cmd = 'hide'; args.push('cartoons'); }
    if (cmd === 'select_clear') { cmd = 'select'; args.splice(0, args.length, 'clear'); }
    if (cmd === 'label_delete') { cmd = 'label'; args.splice(0, args.length, 'delete'); }
    if (cmd === 'distance_delete') { cmd = 'distance'; args.splice(0, args.length, 'delete'); }
    const n = () => ctx.objects().length;
    if (cmd === 'color' && EXT['color byattribute'] && args.some(a => /^byattr(ibute)?$/i.test(a))) return EXT['color byattribute'].run(args, ctx, LIB);
    // the colour model's other forms (web/studiocolour.js): carbons, like, lighten / darken, palette, resname, delete, clear
    if (cmd === 'color' && EXT['color forms'] && EXT['color forms'].claims(args)) return EXT['color forms'].run(args, ctx, LIB);
    // other forms of a command that another module claims (extend with `of`: measure sasa | buried | volume -
    // studioanalysis.js; sequence align | open | fetch | close - studioseq.js)
    for (const d of Object.values(EXT)) if (d.of === cmd && d.claims && d.claims(args)) return d.run(args, ctx, LIB);
    // the map tools' forms of volume (web/studiomaps.js) and a model object's moves (web/studiofit.js: move #1 ..., turn #1 ...)
    if (cmd === 'volume' && EXT['volume forms'] && EXT['volume forms'].claims(args)) return EXT['volume forms'].run(args, ctx, LIB);
    if ((cmd === 'move' || cmd === 'turn') && EXT['object moves'] && EXT['object moves'].claims(args)) return EXT['object moves'].run([cmd, ...args], ctx, LIB);
    if (Object.hasOwn(EXT, cmd)) return EXT[cmd].run(args, ctx, LIB);
    switch (cmd) {
      case 'help': return help(args[0]);
      case 'undo': return ctx.undo();
      case 'redo': return ctx.redo();
      case 'open': {
        if (!args.length) throw new Error('open: give a PDB id (7A4M), an AlphaFold DB id, an EMDB id (EMD-11638) or a file of the project');
        // (map / model after an item: an entry with its map - open 7A4M map -, a job's map or model - open job:31 map)
        // (assembly N after an item: the model drawn as that biological assembly - open 1STM assembly 1)
        const items = [];
        for (let i = 0; i < args.length; i++) {
          const a = args[i], w = a.toLowerCase();
          if (w === 'assembly' || w === 'bioassembly') {
            if (!items.length || i + 1 >= args.length || !/^[A-Za-z0-9_.-]{1,16}$/.test(args[i + 1])) throw new Error('open: assembly N after an entry (open 1STM assembly 1)');
            items[items.length - 1][2] = args[++i]; continue;
          }
          if ((w === 'map' || w === 'model') && items.length && !items[items.length - 1][1]) {
            items[items.length - 1][1] = w;
            // (an EMDB entry's maps after 'map': primary, half1, half2, half 1, additional N, mask N - open EMD-7770 map half1 half2)
            if (w === 'map' && EMDB_ID.test(items[items.length - 1][0])) {
              const files = [];
              while (i + 1 < args.length) {
                const x = args[i + 1].toLowerCase(), m = /^(primary|half[12]|additional\d{1,2}|mask\d{1,2})$/.exec(x);
                if (m) { files.push(x); i++; continue; }
                if (['half', 'additional', 'mask'].includes(x) && /^\d{1,2}$/.test(args[i + 2] || '')) { files.push(x + args[i + 2]); i += 2; continue; }
                if (['additional', 'mask'].includes(x)) { files.push(x + '1'); i++; continue; }
                if (x === 'half') throw new Error('open: half 1 or half 2 (open EMD-7770 map half1 half2)');
                break;
              }
              if (files.some(f => /^half/.test(f) && !/^half[12]$/.test(f))) throw new Error('open: an EMDB entry has half maps 1 and 2 (open EMD-7770 map half1)');
              if (files.length) items[items.length - 1][3] = [...new Set(files)];
            }
          } else items.push([a, null, null, null]);
        }
        const out = [];
        for (const [a, f, asm, files] of items) out.push(await (asm ? ctx.open(a, f, {assembly: asm}) : files ? ctx.open(a, f, {files}) : ctx.open(a, f)));
        return out.join(' · ');
      }
      case 'close': {
        const [spec, rest] = split(args); unknown(cmd, rest);
        const k = objsOf(spec, ctx);
        if (!k) throw new Error('close: name whole models or maps (#2), not parts of them');
        return ctx.change(sp => { removeObjects(sp, k); return `closed ${k.map(i => '#' + (i + 1)).join(', ')}`; }, 'close');
      }
      case 'show': case 'hide': {
        // ChimeraX's displays, each apart (viewspec LAYERED_SINCE, version 10): show / hide a part's cartoon, atoms or surface leaves the
        // others as they are (show /A:256 atoms: its side chain on the cartoon); models: whole models on / off, a part
        // as the cartoon style (show) or not drawn at all (hide); hide without a target: a part not drawn at all
        const on = cmd === 'show', [spec, rest] = split(args);
        const tg = rest.map(w => { const x = TARGETS[w.toLowerCase()]; if (!x) throw new Error(`${cmd}: '${w}' is not cartoons, atoms, surfaces or models`); return x === 's' ? 'surface' : x; });
        // ('all' is every object, not a part: show all brings back what hide all hid - maps too - without adding atoms)
        const part = !!(spec && (spec.chains || spec.residues || spec.atoms || spec.compound || (spec.keyword && String(spec.keyword).toLowerCase() !== 'all')));
        const targets = tg.length ? [...new Set(tg)] : [on ? (part ? 'atoms' : 'models') : 'models'];
        const whole = objsOf(spec, ctx), sel = selText(spec, ctx);
        if (targets.includes('models') && targets.length > 1) throw new Error(`${cmd}: models goes alone (${cmd} #1 models)`);
        return ctx.change(sp => {
          const t = targets[0];
          if (t === 'models') {
            if (!whole) { addRep(sp, sel, on ? 'cartoon' : 'hidden'); return `${on ? 'shown' : 'hidden'}: ${sel}`; }
            for (const k of whole) sp.objects[k].visible = on;
            return `${on ? 'shown' : 'hidden'}: ${whole.map(k => '#' + (k + 1)).join(', ')}`;
          }
          const models = whole ? whole.filter(k => sp.objects[k].type === 'model') : null;
          if (models && !models.length) throw new Error(`${cmd}: ${whole.map(k => '#' + (k + 1)).join(', ')} ${whole.length > 1 ? 'are' : 'is'} not a model`);
          if (models && on) for (const k of models) sp.objects[k].visible = true;
          const where = models ? models.map(k => '#' + (k + 1)).join(', ') : sel || 'all';
          for (const x of targets) {
            if (x === 'surface' && models) {        // (a model drawn as its surface alone: hiding it brings the cartoon back)
              if (!on) for (const k of models) if (sp.objects[k].style === 'surface') sp.objects[k].style = 'cartoon';
              for (const k of models) addShow(sp, '#' + (k + 1), 'surface', on);
            } else if (models) for (const k of models) addShow(sp, '#' + (k + 1), x, on);
            else addShow(sp, sel, x, on);
          }
          return `${where}: ${targets.join(' and ')} ${on ? 'shown' : 'hidden'}`;
        }, cmd);
      }
      case 'style': {
        if (args.some(a => Object.hasOwn(TUBE_WORDS, String(a).toLowerCase()) && String(a).toLowerCase() !== 'ribbon')) {
          // (style #1 tube [radius r] / style #1 trace: the cartoon style's tube look, as cartoon style #1 tube radius r)
          const [o2, w2] = options(args, ['radius'], cmd), [sp2, r2] = split(w2), word = r2.length === 1 ? r2[0].toLowerCase() : '';
          if (!['tube', 'trace', 'worm'].includes(word)) throw new Error('style: style #1 tube [radius r] or style #1 trace (a thin tube)');
          if (word === 'worm') throw new Error("style: a worm follows an attribute - size #1 byattribute bfactor target cartoon (style #1 tube: a uniform tube)");
          const whole = sp2 ? objsOf(sp2, ctx, 'model') : ctx.objects().map((o, k) => (o.type === 'model' ? k : -1)).filter(k => k >= 0);
          if (!whole || !whole.length) throw new Error('style tube: whole models (#1), not parts of them - the tube is a model\'s cartoon look');
          const r = o2.radius != null ? num(o2.radius, 'radius', 0.05, 4) : word === 'trace' ? THIN_TRACE : null;
          return ctx.change(sp => {
            for (const k of whole) {
              const o = sp.objects[k], c = Object.assign({}, o.cartoon);
              o.style = 'cartoon'; o.visible = true;
              if ((sp.cartoon_style || 'modern') !== 'tube') c.style = 'tube'; else delete c.style;
              if (r != null) c.radius = r;
              if (ctx.cartoonDefaults && c.radius === ctx.cartoonDefaults('tube').radius) delete c.radius;
              if (Object.keys(c).length) o.cartoon = c; else delete o.cartoon;
            }
            return `${whole.map(k => '#' + (k + 1)).join(', ')} as a tube${r != null ? ` of radius ${r} Å` : ''}`;
          }, 'style');
        }
        const [spec, rest] = split(args);
        if (rest.length !== 1 || !REPSTYLE[rest[0].toLowerCase()]) throw new Error('style: stick, ball, sphere, cartoon, snfg (sugars as SNFG symbols) or snfgSticks');
        const st = REPSTYLE[rest[0].toLowerCase()], whole = objsOf(spec, ctx, 'model'), sel = selText(spec, ctx);
        return ctx.change(sp => {
          if (whole && !st.startsWith('snfg')) {
            // (style cartoon after style tube / trace: the model's tube look and its radius dropped - before, the thin
            // tube stayed while the log said cartoon; the scene's own tube look is cartoon style's to change)
            let dropped = false;
            for (const k of whole) {
              const o = sp.objects[k]; o.style = st; o.visible = true;
              if (st === 'cartoon' && o.cartoon && o.cartoon.style === 'tube') {
                const c = Object.assign({}, o.cartoon); delete c.style; delete c.radius; dropped = true;
                if (Object.keys(c).length) o.cartoon = c; else delete o.cartoon;
              }
            }
            if (st === 'cartoon' && (sp.cartoon_style || 'modern') === 'tube' && !whole.some(k => sp.objects[k].cartoon && sp.objects[k].cartoon.style))
              warn(ctx, 'the scene\'s cartoon look is the tube: cartoon style modern draws helices and strands');
            return `${whole.map(k => '#' + (k + 1)).join(', ')} as ${st}${dropped ? ' (the tube look dropped)' : ''}`;
          }
          addRep(sp, st.startsWith('snfg') && !sel ? 'glycans' : sel, st); return `${sel || 'glycans'}: ${st === 'snfg' ? 'SNFG symbols' : st === 'snfg_sticks' ? 'SNFG symbols in sticks' : st}`;
        }, 'style');
      }
      case 'cartoon': {
        // cartoon style [#N] <settings>; the short forms (as UCSF ChimeraX writes them): cartoon helix tube, cartoon sheet arrows off,
        // cartoon profile barbell, cartoon colors blend, cartoon quality high, cartoon style modern | flat_band
        const sub = (args[0] || '').toLowerCase();
        const SHORT = {helix: 'helix', sheet: null, strand: null, profile: 'xsection', xsection: 'xsection', colors: 'colors', colours: 'colors', quality: 'quality'};
        // cartoon [spec] / cartoon hide [spec] (ChimeraX's cartoon / ~cartoon): the cartoon on or off, the atoms kept
        if (sub !== 'style' && !Object.hasOwn(SHORT, sub)) {
          const off = sub === 'hide', w = off ? args.slice(1) : args;
          const [, rest0] = split(w);
          if (rest0.length) throw new Error(`cartoon: '${rest0.join(' ')}' is not understood: cartoon [spec] draws the cartoon, cartoon hide [spec] hides it; cartoon style [#N] width 3 ... sets its shape (or cartoon helix tube, cartoon sheet arrows off, cartoon profile barbell, cartoon style modern)`);
          return run(`${off ? 'hide' : 'show'} ${w.join(' ')} cartoons`, ctx);
        }
        let words0 = args.slice(1);
        if (sub !== 'style') {                   // (the short form as the long one: 'helix tube' -> helix tube; 'sheet arrows off' -> arrows off)
          const [sp0, r0] = split(words0);
          words0 = (SHORT[sub] ? [SHORT[sub]].concat(r0) : r0).concat(sp0 ? [args.slice(1).find(a => isSpec(a))] : []);
        }
        // (the tube look: 'tube' alone - not followed by a number, which is the tube helices' diameter)
        let tubeLook = false;
        const w00 = words0;
        // ('helix tube': the helices' form; 'tube 5': the tube helices' diameter)
        words0 = w00.filter((w, i) => { if (String(w).toLowerCase() === 'tube' && !(i + 1 < w00.length && isFinite(parseFloat(w00[i + 1])))
          && !(i > 0 && ['helix', 'style', 'xsection'].includes(String(w00[i - 1]).toLowerCase()))) { tubeLook = true; return false; } return true; });
        const CK = {width: [0.2, 8], thickness: [0.1, 4], coil: [0.1, 4], nucleic: [0.2, 6], tube: [1, 10], arrowWidth: [0.5, 10],
          bevel: [0, 2], barScale: [0.1, 1], smooth: [0, 1], radius: [0.05, 4]};
        const CKEY = {arrowWidth: 'arrow_width', barScale: 'bar_scale'};
        const [opt, words] = options(words0, [...Object.keys(CK), 'xsection', 'helix', 'arrows', 'colors', 'colours', 'quality', 'style'], cmd);
        const [spec, rest0] = split(words);
        // (bare words: modern / flat_band the look - classic is flat_band's old name -, reset)
        let look = opt.style != null ? String(opt.style).toLowerCase() : tubeLook ? 'tube' : null;
        const rest = rest0.filter(w => { const v = w.toLowerCase(); if (['modern', 'flat_band', 'classic', 'trace'].includes(v)) { look = v === 'trace' ? 'tube' : v; return false; } return true; });
        if (look === 'classic') look = 'flat_band';
        if (look != null && !['modern', 'flat_band', 'tube'].includes(look)) throw new Error('cartoon style: modern, flat_band or tube');
        const reset = rest.length === 1 && rest[0].toLowerCase() === 'reset';
        if (!reset) unknown(cmd, rest, 'modern, flat_band, tube, radius, width, thickness, coil, nucleic, xsection, bevel, barScale, helix, tube, arrows, arrowWidth, smooth, colors, quality, reset');
        const objs = spec ? objsOf(spec, ctx, 'model') : ctx.objects().map((o, k) => (o.type === 'model' ? k : -1)).filter(k => k >= 0);
        if (!objs || !objs.length) throw new Error('cartoon style: name whole models (#1), or none for all');
        const patch = {};
        for (const [k, [lo, hi]] of Object.entries(CK)) if (opt[k] != null) patch[CKEY[k] || k] = num(opt[k], k, lo, hi);
        if (opt.xsection != null) {
          const v = {stadium: 'stadium', flat: 'stadium', oval: 'oval', round: 'oval', ellipse: 'oval', rect: 'rect', rectangle: 'rect', square: 'rect',
            barbell: 'barbell', piping: 'barbell'}[opt.xsection.toLowerCase()];
          if (!v) throw new Error('cartoon style: xsection rect, stadium, oval or barbell'); patch.xsection = v;
        }
        if (opt.helix != null) {
          const v = {ribbon: 'ribbon', default: 'ribbon', tube: 'tube', cylinder: 'tube'}[opt.helix.toLowerCase()];
          if (!v) throw new Error('cartoon style: helix ribbon or tube'); patch.helix = v;
        }
        if (opt.arrows != null) patch.arrows = truthy(opt.arrows, 'arrows');
        const col = opt.colors != null ? opt.colors : opt.colours;
        if (col != null) {
          const v = {sharp: 'sharp', blend: 'blend', blended: 'blend', smooth: 'blend'}[String(col).toLowerCase()];
          if (!v) throw new Error('cartoon style: colors sharp or blend'); patch.colors = v;
        }
        if (opt.quality != null) {
          const v = String(opt.quality).toLowerCase();
          if (!['auto', 'low', 'medium', 'high', 'max'].includes(v)) throw new Error('cartoon style: quality auto, low, medium, high or max'); patch.quality = v;
        }
        if (!reset && !Object.keys(patch).length && look == null) throw new Error('cartoon style: give a setting (modern, width 3, helix tube, ...) or reset');
        // (a radius alone: the tube look's - a model in another look takes the tube)
        const toTube = look == null && patch.radius != null;
        return ctx.change(sp => {
          // (the look without #N: the scene's own, the models' own looks dropped; with #N: those models')
          if (look != null && !spec) sp.cartoon_style = look;
          for (const k of objs) {
            const o = sp.objects[k];
            if (reset) { delete o.cartoon; continue; }
            const c = Object.assign({}, o.cartoon, patch);
            if (look != null) { if (spec && look !== (sp.cartoon_style || 'modern')) c.style = look; else delete c.style; }
            else if (toTube && (c.style || sp.cartoon_style || 'modern') !== 'tube') c.style = 'tube';
            // (a setting at its look's default is no setting of its own: the model panel's rule; ctx.cartoonDefaults: the page's)
            if (ctx.cartoonDefaults) { const D = ctx.cartoonDefaults(c.style || sp.cartoon_style || 'modern'); for (const x of Object.keys(patch)) if (c[x] === D[x]) delete c[x]; }
            if (Object.keys(c).length) o.cartoon = c; else delete o.cartoon;
          }
          const said = Object.entries(patch).map(([k, v]) => k + ' ' + v);
          if (look != null) said.unshift(look);
          return `${objs.map(k => '#' + (k + 1)).join(', ')}: cartoon ${reset ? 'as default' : said.join(', ')}`;
        }, 'cartoon');
      }
      case 'nucleotides': {
        const STY = {slab: 'slab', 'tube/slab': 'slab', tube: 'slab', fill: 'fill', ladder: 'ladder', stubs: 'stubs', stub: 'stubs',
          sticks: 'sticks', stick: 'sticks', atoms: 'sticks', off: 'off', none: 'off'};
        const [opt, words] = options(args, ['shape', 'color', 'colour', 'thickness'], cmd);
        const [spec, rest] = split(words);
        const w = rest.map(x => x.toLowerCase()), reset = w.length === 1 && w[0] === 'reset';
        if (!reset && (w.length > 1 || (w.length === 1 && !STY[w[0]])))
          throw new Error("nucleotides: slab, fill, ladder, stubs, sticks or off (e.g. 'nucleotides ladder', 'nucleotides /A slab shape ring color base')");
        const d = {};
        if (w.length && !reset) d.style = STY[w[0]];
        if (opt.shape != null) { const v = {box: 'box', ring: 'ring', rings: 'ring'}[opt.shape.toLowerCase()]; if (!v) throw new Error('nucleotides: shape box or ring'); d.shape = v; }
        const col = opt.color != null ? opt.color : opt.colour;
        if (col != null) {
          const v = String(col).toLowerCase();
          if (v === 'base' || v === 'bybase' || v === 'bynucleotide') d.color = 'base';
          else if (v === 'model' || v === 'bychain' || v === 'chain') d.color = 'model';
          else { const c = colourOf(col, ctx); if (!c) throw new Error(`color: '${col}' is not base, model or a colour`); d.color = c; }
        }
        if (opt.thickness != null) d.thickness = num(opt.thickness, 'thickness', 0.2, 3);
        if (!reset && !Object.keys(d).length) throw new Error('nucleotides: give a style (slab, ladder ...), shape, color or thickness, or reset');
        const whole = objsOf(spec, ctx, 'model');
        if (!ctx.objects().some(o => o.type === 'model')) throw new Error('nucleotides: the scene has no model');
        const what = reset ? 'as the scene\'s default' : Object.entries(d).map(([k, v]) => (k === 'style' ? v : k + ' ' + v)).join(', ');
        return ctx.change(sp => {
          const objs = whole || (!spec ? sp.objects.map((o, k) => (o.type === 'model' ? k : -1)).filter(k => k >= 0) : null);
          if (objs) {
            for (const k of objs) {
              const o = sp.objects[k];
              if (reset) delete o.nucleotides; else o.nucleotides = Object.assign({}, o.nucleotides, d);
              // (a whole model set again: the layers over its residues go, as a new style replaces them)
              sp.nucleotides = (sp.nucleotides || []).filter(e => !(e.object === k || (e.object == null && sp.objects.length === 1)));
            }
            return `${objs.map(k => '#' + (k + 1)).join(', ')}: nucleotides ${what}`;
          }
          const sel = selText(spec, ctx);
          if (reset) { sp.nucleotides = (sp.nucleotides || []).filter(e => e.select !== sel); return `${sel}: nucleotides ${what}`; }
          sp.nucleotides = (sp.nucleotides || []).concat([Object.assign({select: sel}, d)]);
          return `${sel}: nucleotides ${what}`;
        }, 'nucleotides');
      }
      case 'roving': {
        const [opt, words] = options(args, ['radius', 'style', 'map'], cmd);
        const w = (words[0] || (Object.keys(opt).length ? 'on' : '')).toLowerCase();
        if (!['on', 'off', 'true', 'false'].includes(w) || words.length > 1) throw new Error('roving on | off [radius 8] [style sticks] [map true]');
        if (w === 'off' || w === 'false') return ctx.change(sp => { delete sp.roving; return 'roving detail off'; }, 'roving');
        if (!ctx.objects().some(o => o.type === 'model')) throw new Error('roving: the scene has no model');
        const patch = {};
        if (opt.radius != null) patch.radius = num(opt.radius, 'radius', 3, 20);
        if (opt.style != null) { const v = {stick: 'sticks', sticks: 'sticks', ball: 'ball', sphere: 'spheres', spheres: 'spheres'}[opt.style.toLowerCase()]; if (!v) throw new Error('roving: style sticks, ball or spheres'); patch.style = v; }
        if (opt.map != null) patch.map = truthy(opt.map, 'map');
        return ctx.change(sp => { sp.roving = Object.assign({radius: 8, style: 'sticks', map: false}, sp.roving || {}, patch);
          const r = sp.roving; return `roving detail: ${r.style} within ${r.radius} Å of the centre${r.map ? ', the map only there' : ''}`; }, 'roving');
      }
      case 'ss': {
        const last = (args[args.length - 1] || '').toLowerCase();
        if (last === 'reset') {
          const [spec, rest] = split(args.slice(0, -1)); unknown(cmd, rest);
          const objs = spec ? objsOf(spec, ctx, 'model') : ctx.objects().map((o, k) => (o.type === 'model' ? k : -1)).filter(k => k >= 0);
          if (!objs || !objs.length) throw new Error('ss reset: name whole models (#1), or none for all (the scene has no model)');
          return ctx.change(sp => { for (const k of objs) delete sp.objects[k].ss; return 'secondary structure as computed'; }, 'ss');
        }
        if (!['helix', 'strand', 'coil', 'sheet', 'loop'].includes(last)) throw new Error('ss: <spec> helix, strand or coil (ss /A:20-30 helix), or ss reset');
        const type = last === 'sheet' ? 'strand' : last === 'loop' ? 'coil' : last;
        const [spec, rest] = split(args.slice(0, -1)); unknown(cmd, rest);
        if (!spec) throw new Error('ss: name the residues (ss /A:20-30 helix)');
        noAtoms(spec);
        if (spec.keyword === 'sel') { if (!ctx.ssSelection) throw new Error('ss: not available here'); return ctx.ssSelection(type); }
        const objs = (spec.objects || ctx.objects().map((o, k) => k)).filter(k => (ctx.objects()[k] || {}).type === 'model');
        if (!objs.length) throw new Error('ss: no model to set (the specification names none)');
        const text = toSelect(Object.assign({}, spec, {objects: null})) || 'all';
        matchCheck(spec, toSelect(spec), ctx);
        return ctx.change(sp => {
          for (const k of objs) { const o = sp.objects[k]; if (!o || o.type !== 'model') continue; o.ss = (o.ss || []).concat([{select: text, type}]).slice(-200); }
          return `${text}: ${type}`;
        }, 'ss');
      }
      case 'color': case 'coulombic': {
        const [opt, words] = options(args, ['range', 'alignment', 'target', 'from'], cmd);
        const [spec, rest] = split(words);
        let scheme = cmd === 'coulombic' ? 'coulombic' : null, colour = null;
        for (const w of rest) {
          const lw = w.toLowerCase();
          if (lw === 'byattribute' || lw === 'by') continue;
          if (scheme === 'rainbow' && ['model', 'structure', 'whole', 'models'].includes(lw)) { scheme = 'rainbow_model'; continue; }   // (rainbow model: N -> C over the model)
          if (scheme === 'rainbow' && ['chain', 'chains', 'perchain'].includes(lw)) continue;
          if (!scheme && !colour && Object.hasOwn(SCHEMES, lw)) scheme = SCHEMES[lw];
          else if (!scheme && !colour && colourOf(w, ctx)) colour = colourOf(w, ctx);
          else throw new Error(`color: '${w}' is not a colour or a scheme (bychain, bypolymer, byhetero, bysecondary, rainbow, rainbow model, bfactor, byhydrophobicity, coulombic, conservation, byrestype, clustal, byresname, bycontact, byburial, bydistance, bydepth, alternate)`);
        }
        if (!scheme && !colour) throw new Error('color: give a colour (red, #3ccfe0) or a scheme (bychain, byhydrophobicity, coulombic, conservation ...)');
        let range = null;
        if (opt.range) {
          const p = String(opt.range).split(',');
          if (p.length !== 2) throw new Error('range: two numbers, low,high (e.g. -10,10)');
          range = [num(p[0], 'range'), num(p[1], 'range')];
          if (range[0] === range[1]) throw new Error('range: the two ends are equal');
        }
        // bydistance from <spec>: the residues' distance from those atoms (studiocolour.js)
        let from = null;
        if (opt.from != null) {
          if (scheme !== 'distance') throw new Error("from: for color bydistance (color bydistance from ligand)");
          const fs = parseSpec(opt.from); from = selText(fs, ctx);
          if (!from) throw new Error('from: name atoms (color bydistance from ligand)');
        } else if (scheme === 'distance') throw new Error('color bydistance: from what? (color bydistance from ligand, color /A bydistance from /B:100)');
        const whole = objsOf(spec, ctx, 'model'), sel = selText(spec, ctx);
        // a part by element: its atoms' heteroatoms by element already (sticks); byelement greys its carbons too, byhetero
        // keeps their colour (both: drawn as sticks where it was cartoon)
        if (scheme === 'element' && !whole) {
          const grey = rest.some(w => /^(by)?element$/i.test(w));
          return ctx.change(sp => {
            sp.reps = (sp.reps || []).concat([Object.assign({select: sel, style: 'sticks'}, grey ? {color: '#909090'} : {})]);
            return `${sel}: sticks, heteroatoms by element${grey ? ', carbons grey' : ', carbons in their colour'}`;
          }, 'colour');
        }
        // a part by a scheme: a layer with the scheme over its residues (the models' own ranges); the electrostatic
        // surface and conservation colour whole models
        if (scheme && !whole) {
          if (!PART_SCHEMES.has(scheme)) throw new Error(`${scheme === 'copy' ? 'colour by copy' : 'conservation'} colours whole models: color #1 ${Object.keys(SCHEMES).find(k => SCHEMES[k] === scheme)}`);
          // (a range on a part: the colour model's ramps - burial, distance, depth - take one per layer)
          if (range && !['burial', 'distance', 'depth'].includes(scheme)) throw new Error('range: for whole models (color #1 bfactor range 20,80), or a part by burial, distance or depth');
          // (coulombic on a part, the command coulombic: a surface layer over it too - the surface it colours)
          const surf = cmd === 'coulombic' && !(ctx.spec().reps || []).some(e => e.style === 'surface' && e.select === sel);
          return ctx.change(sp => { sp.reps = (sp.reps || []).concat(surf ? [{select: sel, style: 'surface'}] : [], [Object.assign({select: sel, style: 'keep', color_by: scheme}, from ? {color_from: from} : {}, range ? {color_range: range} : {})]); return `${sel} coloured by ${scheme}${from ? ' from ' + from : ''}${surf ? ', its molecular surface shown' : ''}`; }, 'colour');
        }
        if (whole && !whole.length) throw new Error(`${cmd}: no model in the scene`);
        if (scheme === 'conservation') {
          const objs = ctx.objects();
          for (const k of whole) if (!objs[k].alignment && !opt.alignment) throw new Error(`conservation: #${k + 1} has no alignment: add one in the model's colour settings (paste or upload FASTA, A3M or Stockholm), or open a project file (open alignment.a3m), then color #${k + 1} conservation alignment NAME`);
        }
        return ctx.change(sp => {
          if (whole) {
            for (const k of whole) {
              const o = sp.objects[k];
              if (scheme) { o.color_by = scheme; if (range) o.color_range = range; else delete o.color_range; if (opt.alignment) o.alignment = opt.alignment; if (from) o.color_from = from; else delete o.color_from; }
              else { o.color_by = 'single'; o.color = colour; }
              if (scheme === 'coulombic') { o.style = 'surface'; o.visible = true; }
            }
            // (colours given to parts before: dropped for these models - a part's colour that names no model only when
            // every model is coloured)
            const all = sp.objects.filter(o => o.type === 'model').length === whole.length;
            sp.reps = (sp.reps || []).filter(e => !(e.style === 'keep' && e.color && (e.object == null ? all : whole.includes(e.object))));
            return `${whole.map(k => '#' + (k + 1)).join(', ')} coloured ${scheme || colour}`;
          }
          addRep(sp, sel, 'keep', colour); return `${sel} coloured ${colour}`;
        }, 'colour');
      }
      case 'surface': {
        const [opt, words] = options(args, ['probeRadius', 'perChain', 'gaussian', 'gridSpacing', 'enclose', 'resolution'], cmd);
        const [spec, rest] = split(words);
        if (rest.length === 1 && ['close', 'hide'].includes(rest[0].toLowerCase())) return run('hide ' + (args.filter(a => isSpec(a))[0] || '') + ' surfaces', ctx);
        unknown(cmd, rest, 'probeRadius, perChain, gaussian, gridSpacing');
        if (opt.enclose || opt.resolution) throw new Error('surface: enclose and resolution are not available: one surface per model (perChain true: one per chain), Gaussian or solvent excluded (probeRadius)');
        const whole = objsOf(spec, ctx, 'model');
        if (!whole) {                                // a part of the models: a surface layer over it (the model's surface cut to it)
          const sel = selText(spec, ctx);
          if (opt.probeRadius != null || opt.perChain != null || opt.gaussian != null || opt.gridSpacing != null)
            throw new Error('surface: probeRadius, perChain, gaussian and gridSpacing set the whole models\' surface (surface #1 probeRadius 1.4); a part takes a surface layer of it (surface /A)');
          return ctx.change(sp => { const e = {select: sel, style: 'surface'}; sp.reps = (sp.reps || []).concat([e]); return `surface over ${sel}`; }, 'surface');
        }
        if (!whole.length) throw new Error('surface: no model in the scene');
        const ms = {};
        if (opt.probeRadius != null) { ms.probe = num(opt.probeRadius, 'probeRadius', 0.5, 3); ms.kind = 'ses'; }
        if (opt.gaussian != null) ms.kind = truthy(opt.gaussian, 'gaussian') ? 'gaussian' : 'ses';
        if (opt.perChain != null) ms.per_chain = truthy(opt.perChain, 'perChain');
        if (opt.gridSpacing != null) ms.spacing = String(opt.gridSpacing).toLowerCase() === 'auto' ? null : num(opt.gridSpacing, 'gridSpacing', 0.3, 2);
        return ctx.change(sp => {
          for (const k of whole) { sp.objects[k].style = 'surface'; sp.objects[k].visible = true; }
          if (Object.keys(ms).length) {
            const m = Object.assign({kind: 'gaussian', probe: 1.4, per_chain: false}, sp.molecular_surface || {}, ms);
            if (!m.spacing) delete m.spacing;
            sp.molecular_surface = m.kind === 'gaussian' && m.probe === 1.4 && !m.per_chain && !m.spacing ? null : m;
          }
          const m = sp.molecular_surface;
          return `surface of ${whole.map(k => '#' + (k + 1)).join(', ')}` + (m ? ` (${m.kind === 'ses' ? 'solvent excluded, probe ' + m.probe + ' Å' : 'Gaussian'}${m.per_chain ? ', per chain' : ''}${m.spacing ? ', grid ' + m.spacing + ' Å' : ''})` : '');
        }, 'surface');
      }
      case 'transparency': {
        const [opt, words] = options(args, ['target'], cmd);
        const [spec, rest] = split(words);
        if (rest.length !== 1) throw new Error('transparency: give a percentage (0 opaque .. 90), e.g. transparency #1 50');
        const pct = num(rest[0], 'transparency', 0, 100);
        const tg = String(opt.target || 's').toLowerCase();
        if (!['s', 'surfaces', 'surface', 'all', 'v', 'volume'].includes(tg)) throw new Error(`transparency: only surfaces and maps are drawn see-through here (target ${opt.target} is not)`);
        const all0 = objsOf(spec, ctx), t = pct <= 0 ? null : Math.min(0.9, pct / 100);
        // the models' surface layers (surface /A) too; a part: its surface layer (made when there is none), see-through
        // (each part of the surface by its residue's last transparency: studioscene surfaceLook, modelview surfaceOpacity)
        const layer = (sp, e) => { if (t == null) delete e.transparency; else e.transparency = t; };
        if (!all0) {
          const sel = selText(spec, ctx);
          return ctx.change(sp => {
            const L = (sp.reps || []).filter(e => e.style === 'surface' && e.select === sel);
            if (L.length) for (const e of L) layer(sp, e);
            else sp.reps = (sp.reps || []).concat([Object.assign({select: sel, style: 'surface'}, t != null ? {transparency: t} : {})]);
            return `surface over ${sel}: transparency ${pct} %`;
          }, 'transparency');
        }
        const kinds = ctx.objects(), whole = all0.filter(k => kinds[k].type !== 'placement');     // (placed molecules: their types' opacity)
        if (!whole.length) throw new Error('transparency: placed molecules take an opacity per type: molecules type all opacity 0.5');
        return ctx.change(sp => {
          for (const k of whole) {
            const o = sp.objects[k];
            o.transparency = t;
            if (o.type === 'map') o.surface = pct > 0 ? 'transparent' : 'solid';
          }
          for (const e of sp.reps || []) if (e.style === 'surface' && (e.object == null || whole.includes(e.object))) layer(sp, e);
          // (a model with no molecular surface: its cartoon and atoms are drawn opaque - said, the value kept for its surface)
          // (a surface layer counts for model k when it is its own or every model's, its selection naming no other #N)
          const ofModel = (e, k) => { const m = /^#(\d+)/.exec(e.select || ''); return (e.object == null || e.object === k) && (!m || +m[1] === k + 1); };
          const bare = whole.filter(k => sp.objects[k].type === 'model' && sp.objects[k].visible !== false && sp.objects[k].style !== 'surface'
            && !(sp.reps || []).some(e => (e.style === 'surface' || e.surface === true) && ofModel(e, k)));
          if (bare.length && t != null)
            warn(ctx, `${bare.map(k => '#' + (k + 1)).join(', ')} ${bare.length > 1 ? 'have' : 'has'} no molecular surface, and cartoons and atoms are drawn opaque: nothing is see-through until a surface is shown (surface ${bare.map(k => '#' + (k + 1)).join(' ')})`);
          return `transparency ${pct} % of ${whole.map(k => '#' + (k + 1)).join(', ')}`;
        }, 'transparency');
      }
      case 'lighting': {
        const [opt, rest] = options(args, ['shadows', 'intensity', 'ambientIntensity', 'direction', 'azimuth', 'elevation', 'depthCue', 'multiShadow', 'fillIntensity', 'quality'], cmd);
        if (opt.fillIntensity != null) throw new Error('lighting: fillIntensity is not available (the renderer has a key light and light from all around: ambientIntensity)');
        let preset = null;
        if (rest.length > 1) unknown(cmd, rest.slice(1));
        const LP = {'key-light': 'studio_soft', keylight: 'studio_soft', 'studio-soft': 'studio_soft', studiosoft: 'studio_soft', 'three-point': 'three_point', threepoint: 'three_point', top: 'top', rim: 'rim', dramatic: 'rim', figure: 'flat'};
        if (rest.length) { preset = rest[0].toLowerCase(); if (!['simple', 'soft', 'full', 'flat', 'default', 'gentle'].includes(preset) && !LP[preset]) throw new Error(`lighting: '${rest[0]}' is not simple, soft, full, flat, default, three-point, top, rim, studio-soft or figure`); }
        const rig = LP[preset] && ctx.lightPreset ? ctx.lightPreset(LP[preset]) : null;
        return ctx.change(sp => {
          const g = gOf(sp, ctx);
          if (rig) { sp.lighting = rig.light; Object.assign(g, rig.graphics); }
          if (preset === 'default' || preset === 'simple') { sp.lighting = 'simple'; delete g.key; delete g.ambient; delete g.ao; delete g.shadow; }
          else if (preset === 'soft' || preset === 'gentle') { sp.lighting = 'soft'; g.ao = g.ao || 1; }
          else if (preset === 'full') { sp.lighting = 'full'; g.ao = g.ao || 1; g.shadow = g.shadow || 0.8; }
          else if (preset === 'flat') { sp.lighting = 'simple'; g.key = 0; g.specular = 0; g.ambient = 1.5; sp.outlines = true; }
          if (opt.shadows != null) { const s = truthy(opt.shadows, 'shadows'); if (s) { sp.lighting = 'full'; g.shadow = g.shadow || 0.8; } else { if (sp.lighting === 'full') sp.lighting = 'soft'; g.shadow = 0; } }
          if (opt.intensity != null) g.key = num(opt.intensity, 'intensity', 0, 2);
          if (opt.ambientIntensity != null) g.ambient = num(opt.ambientIntensity, 'ambientIntensity', 0.25, 2);
          if (opt.multiShadow != null) { const m = num(opt.multiShadow, 'multiShadow', 0, 1024); g.ao = m > 0 ? (g.ao || 1) : 0; if (m > 0 && sp.lighting === 'simple') sp.lighting = 'soft'; }
          if (opt.depthCue != null) sp.fog = truthy(opt.depthCue, 'depthCue') ? 1 : 0;
          if (opt.direction != null) {
            const d = String(opt.direction).split(',').map(x => num(x, 'direction'));
            if (d.length !== 3 || Math.hypot(...d) < 1e-9) throw new Error('direction: three numbers x,y,z (the way the light travels, in screen axes; e.g. 1,-1,-1)');
            const L = d.map(x => -x / Math.hypot(...d));          // (toward the light)
            g.azimuth = Math.round(Math.atan2(L[0], L[2]) * 180 / Math.PI);
            g.elevation = Math.round(Math.max(5, Math.min(85, Math.asin(L[1]) * 180 / Math.PI)));
          }
          if (opt.azimuth != null) g.azimuth = Math.round(num(opt.azimuth, 'azimuth', -180, 180));
          if (opt.elevation != null) g.elevation = Math.round(num(opt.elevation, 'elevation', 5, 85));
          return `lighting ${sp.lighting || 'as the preset'}`;
        }, 'lighting');
      }
      case 'graphics': {
        const what = (args[0] || '').toLowerCase();
        if (what === 'reset') {                      // graphics reset [all]: the preset's look / every setting as a new scene's
          const all = args.length === 2 && String(args[1]).toLowerCase() === 'all';
          if (args.length > 2 || (args.length === 2 && !all)) throw new Error('graphics reset: alone (the preset\'s look) or graphics reset all (as a new scene)');
          if (!ctx.resetGraphics) throw new Error('graphics reset: not on this page');
          return ctx.resetGraphics(all);
        }
        // graphics preset NAME | none: a complete look (studioscene STUDIO_MODES); the scene's own settings dropped (the
        // Graphics panel's preset menu)
        if (what === 'preset') {
          if (args.length !== 2) throw new Error('graphics preset NAME | none (graphics preset crisp)');
          const v0 = String(args[1]).toLowerCase(), A = ctx.presetAliases ? ctx.presetAliases() : {}, names = ctx.presets ? ctx.presets() : null;
          const v = Object.hasOwn(A, v0) ? A[v0] : v0;                    // (a preset's old name: studio, cartoon, soft_studio, figure)
          const name = ['none', 'off'].includes(v) ? null : (names ? names.find(n => n.toLowerCase() === v) : args[1]);
          if (name === undefined) throw new Error(`graphics preset: ${names.join(', ')} or none`);
          if (!ctx.resetLook) throw new Error('graphics preset: not on this page');
          return ctx.change(sp => { sp.render_mode = name; ctx.resetLook(sp); return `preset ${name || 'none'}`; }, 'look');
        }
        // a setting of the Graphics panel by its name (graphics rtFill 1.5); quality and bloom keep their own forms
        if (panelName(what) && (!['quality', 'bloom'].includes(what) || ['default', 'preset'].includes(String(args[1] || '').toLowerCase()) || args.length > 2))
          return panelCommand(args, ctx);
        if (what === 'silhouettes' || what === 'silhouette') {
          const [opt, rest] = options(args.slice(1), ['width', 'color', 'depthJump'], cmd);
          if (rest.length > 1) unknown(cmd, rest.slice(1));
          return ctx.change(sp => {
            const g = gOf(sp, ctx);
            if (rest.length) sp.outlines = truthy(rest[0], 'silhouettes');
            if (opt.width != null) g.outlineWidth = num(opt.width, 'width', 0.5, 4);
            if (opt.color != null) { const c = colourOf(opt.color, ctx); if (!c) throw new Error(`color: '${opt.color}' is not a colour`); g.outlineColor = c; }
            if (opt.depthJump != null) g.outlineSensitivity = num(opt.depthJump, 'depthJump', 0.002, 0.05);
            return `outlines ${sp.outlines === false ? 'off' : 'on'}`;
          }, 'outlines');
        }
        if (what === 'quality') {
          const q = (args[1] || '').toLowerCase();
          if (!['fast', 'auto', 'high', 'ultra'].includes(q)) throw new Error('graphics quality: fast, auto, high or ultra');
          return ctx.change(sp => { gOf(sp, ctx).quality = q; return `quality ${q}`; }, 'quality');
        }
        const G1 = (patch, msg) => ctx.change(sp => { Object.assign(gOf(sp, ctx), patch); return msg; }, 'effects');
        if (what === 'floor') {
          const [opt, rest] = options(args.slice(1), ['height'], cmd), m = (rest[0] || 'catcher').toLowerCase();
          if (!['off', 'catcher', 'floor'].includes(m)) throw new Error('graphics floor: off, catcher or floor');
          const patch = {rtFloor: m}; if (opt.height != null) patch.rtFloorY = -Math.abs(num(opt.height, 'height', -3, 3));
          return G1(patch, `floor ${m} (path tracing)`);
        }
        if (what === 'environment' || what === 'env') {
          const [opt, rest] = options(args.slice(1), ['strength'], cmd), m = (rest[0] || 'dome').toLowerCase();
          if (!['dome', 'studio', 'sunset', 'cool', 'overcast', 'dark'].includes(m)) throw new Error('graphics environment: dome, studio, sunset, cool, overcast or dark');
          const patch = {rtEnv: m}; if (opt.strength != null) patch.rtEnvStrength = num(opt.strength, 'strength', 0, 4);
          return G1(patch, `environment ${m} (path tracing)`);
        }
        if (what === 'tone') {
          const m = (args[1] || '').toLowerCase();
          if (!['filmic', 'agx', 'neutral', 'exponential'].includes(m)) throw new Error('graphics tone: filmic, agx, neutral or exponential');
          return G1({rtTone: m}, `tone ${m}`);
        }
        if (what === 'bloom') return G1({bloom: num(args[1] ?? 0.3, 'bloom', 0, 1)}, 'bloom ' + (args[1] ?? 0.3));
        if (what === 'gradient') {
          const v = (args[1] || 'off').toLowerCase();
          if (['off', 'none', 'false'].includes(v)) return G1({bgGradient: ''}, 'no background gradient');
          const c = colourOf(args[1], ctx); if (!c) throw new Error(`gradient: '${args[1]}' is not a colour`);
          return G1({bgGradient: c}, `background gradient from ${c}`);
        }
        // the volumetric media (path tracing): the map's density as a cloud (from / to: fractions of the contour level;
        // color map: the map's own), a haze with light shafts
        if (what === 'cloud') {
          const [opt, rest] = options(args.slice(1), ['density', 'from', 'to', 'color', 'anisotropy'], cmd), m = (rest[0] || 'surface').toLowerCase();
          if (rest.length > 1) unknown(cmd, rest.slice(1));
          if (!['off', 'surface', 'alone'].includes(m)) throw new Error('graphics cloud: off, surface or alone');
          const patch = {rtCloud: m};
          if (opt.density != null) patch.rtCloudDensity = num(opt.density, 'density', 0, 10);
          if (opt.from != null) patch.rtCloudLo = num(opt.from, 'from', 0, 2);
          if (opt.to != null) patch.rtCloudHi = num(opt.to, 'to', 0.05, 4);
          if (opt.anisotropy != null) patch.rtCloudG = num(opt.anisotropy, 'anisotropy', -0.9, 0.9);
          if (opt.color != null) {
            if (String(opt.color).toLowerCase() === 'map') patch.rtCloudColor = '';
            else { const c = colourOf(opt.color, ctx); if (!c) throw new Error(`color: '${opt.color}' is not a colour`); patch.rtCloudColor = c; }
          }
          return G1(patch, m === 'off' ? 'no density cloud' : `density cloud ${m === 'alone' ? 'alone' : 'about the surface'} (path tracing)`);
        }
        if (what === 'haze') {
          const [opt, rest] = options(args.slice(1), ['density', 'color', 'anisotropy'], cmd), m = (rest[0] || 'on').toLowerCase();
          if (rest.length > 1) unknown(cmd, rest.slice(1));
          if (!['off', 'on'].includes(m)) throw new Error('graphics haze: off or on');
          const patch = {rtHaze: m};
          if (opt.density != null) patch.rtHazeDensity = num(opt.density, 'density', 0, 4);
          if (opt.anisotropy != null) patch.rtHazeG = num(opt.anisotropy, 'anisotropy', -0.9, 0.9);
          if (opt.color != null) { const c = colourOf(opt.color, ctx); if (!c) throw new Error(`color: '${opt.color}' is not a colour`); patch.rtHazeColor = c; }
          return G1(patch, m === 'off' ? 'no haze' : 'haze with light shafts (path tracing)');
        }
        // specks (studio-specks): tiny particles about the scene that glow or reflect the lights; color light: the
        // light's (glowing: the haze's colour, reflecting: white), warm / cool: a tint; light: what the glowing ones cast
        // on the scene, x their glow (rtSpeckLight: 0 none, 1 as much as they would - little)
        if (what === 'specks') {
          const [opt, rest] = options(args.slice(1), ['amount', 'size', 'unit', 'glow', 'brightness', 'light', 'color', 'spread', 'seed'], cmd), m = (rest[0] || 'on').toLowerCase();
          if (rest.length > 1) unknown(cmd, rest.slice(1));
          if (!['off', 'on'].includes(m)) throw new Error('graphics specks: off or on');
          const patch = {rtSpecks: m};
          if (opt.amount != null) patch.rtSpeckAmount = num(opt.amount, 'amount', 0, 4);
          if (opt.size != null) patch.rtSpeckSize = num(opt.size, 'size', 0.1, 40);
          if (opt.glow != null) patch.rtSpeckGlow = num(opt.glow, 'glow', 0, 1);
          if (opt.brightness != null) patch.rtSpeckBright = num(opt.brightness, 'brightness', 0, 20);
          if (opt.light != null) patch.rtSpeckLight = ['off', 'none', 'false'].includes(String(opt.light).toLowerCase()) ? 0 : num(opt.light, 'light', 0, 50);
          if (opt.seed != null) { const x = num(opt.seed, 'seed', 0, 99999); if (!Number.isInteger(x)) throw new Error('seed: a whole number'); patch.rtSpeckSeed = x; }
          if (opt.unit != null) {
            const u = String(opt.unit).toLowerCase(), k = {a: 'A', 'å': 'A', angstrom: 'A', px: 'px', pixels: 'px', pixel: 'px'}[u];
            if (!k) throw new Error('unit: A or px'); patch.rtSpeckUnit = k;
          }
          if (opt.spread != null) {
            const v = String(opt.spread).toLowerCase();
            if (!['haze', 'shell'].includes(v)) throw new Error('spread: haze or shell'); patch.rtSpeckSpread = v;
          }
          if (opt.color != null) {
            const v = String(opt.color).toLowerCase(), named = {light: '', warm: '#ffc98a', cool: '#a8ccff'};
            if (Object.hasOwn(named, v)) patch.rtSpeckColor = named[v];
            else { const c = colourOf(opt.color, ctx); if (!c) throw new Error(`color: '${opt.color}' is not a colour`); patch.rtSpeckColor = c; }
          }
          return G1(patch, m === 'off' ? 'no specks' : 'specks about the scene (path tracing)');
        }
        if (args.length >= 2) throw new Error(`graphics: no setting '${args[0]}' (help graphics: a Graphics panel setting by its name, or silhouettes, quality, floor, environment, tone, bloom, gradient, cloud, haze, specks, preset, reset)`);
        throw new Error('graphics: silhouettes true|false [width w] [color c], quality fast|auto|high|ultra, floor, environment, tone, bloom, gradient, cloud, haze, specks, preset, reset, or a setting by its name (graphics rtFill 1.5)');
      }
      case 'set': {
        if (args[0] && /^#\d+$/.test(args[0])) return setCmd(args, ctx);
        const k = (args[0] || '').toLowerCase();
        if (k !== 'bgcolor' && k !== 'bg_color' && k !== 'bg') throw new Error('set: bgColor <colour>, or set #N <setting> <value> (an object\'s settings)');
        const c = colourOf(args[1], ctx);
        if (!c) throw new Error(`set bgColor: '${args[1] ?? ''}' is not a colour (white, black, #1d212a)`);
        return ctx.change(sp => { sp.colors = Object.assign({}, sp.colors, {bg: c}); return `background ${c}`; }, 'background');
      }
      case 'camera': {
        const [opt, rest] = options(args, ['fieldOfView'], cmd);
        if (rest.length > 1) unknown(cmd, rest.slice(1));
        const m = (rest[0] || '').toLowerCase();
        if (m && !['ortho', 'mono', 'perspective', 'orthographic'].includes(m)) throw new Error('camera: ortho or mono');
        return ctx.change(sp => {
          const g = gOf(sp, ctx);
          if (m) g.projection = m.startsWith('ortho') ? 'orthographic' : 'perspective';
          if (opt.fieldOfView != null) g.fov = num(opt.fieldOfView, 'fieldOfView', 5, 100);
          return `camera ${g.projection || 'perspective'}${g.fov ? ', field of view ' + g.fov + '°' : ''}`;
        }, 'camera');
      }
      case 'focus': {                               // focus <spec>: centre on it (as view <spec>); focus off: leave a residue's focus
        if (args.length === 1 && ['off', 'none', 'clear'].includes(String(args[0]).toLowerCase())) {
          if (!ctx.unfocus) throw new Error('focus off: not on this page');
          return ctx.unfocus() ? 'focus left: the whole model again' : 'no residue in focus';
        }
        const [spec, rest] = split(args); unknown(cmd, rest);
        if (!spec) throw new Error('focus: what to centre on (focus /A:161), or focus off');
        return ctx.focus(selText(spec, ctx));
      }
      case 'view': {
        const side = (args[0] || '').toLowerCase();
        if (side === 'reset') { unknown(cmd, args.slice(1)); if (!ctx.resetView) throw new Error('view reset: not available here'); ctx.resetView(); return 'view reset: along z, fitted'; }
        if (side === 'center' || side === 'centre') {     // view center x,y,z: that point in the middle, turned about (the distance kept)
          if (args.length !== 2) throw new Error('view center: a point x,y,z in Å (view center 12.5,-3,40.25)');
          if (!ctx.centreView) throw new Error('view center: not available here');
          const c = xyz(args[1], 'center'); ctx.centreView(c); return `view centred on ${c.join(', ')} Å`;
        }
        if (side === 'camera') {                          // the whole view, exactly (the mouse's combined moves)
          const [opt, rest] = options(args.slice(1), ['rotation', 'center', 'shift', 'distance'], 'view camera'); unknown('view camera', rest, 'rotation, center, shift, distance');
          if (!Object.keys(opt).length) throw new Error('view camera: rotation qx,qy,qz,qw center x,y,z shift x,y distance d (any of them)');
          if (!ctx.setView) throw new Error('view camera: not available here');
          const cam = {};
          if (opt.rotation != null) {
            const q = String(opt.rotation).split(',').map(x => num(x, 'rotation', -1, 1)), l = Math.hypot(...q);
            if (q.length !== 4 || !(l > 0.5)) throw new Error('rotation: a unit quaternion qx,qy,qz,qw');
            cam.rotation = q.map(x => x / l);
          }
          if (opt.center != null) cam.center = xyz(opt.center, 'center');
          if (opt.shift != null) { const d = String(opt.shift).split(',').map(x => num(x, 'shift')); if (d.length !== 2) throw new Error('shift: two numbers x,y (Å)'); cam.shift = d; }
          if (opt.distance != null) cam.distance = num(opt.distance, 'distance', 1e-6, 1e7);
          ctx.setView(cam); return 'view set';
        }
        if (Object.hasOwn(SIDES, side)) {                 // a standard view: the scene seen from that side, the camera's distance kept
          unknown(cmd, args.slice(1));
          if (!ctx.orient) throw new Error('view top: not available here');
          ctx.orient(SIDES[side]); return `view from the ${SIDES[side]}`;
        }
        const [spec, rest] = split(args); unknown(cmd, rest);
        if (!spec || spec.keyword === 'all') { ctx.fit(); return 'view fitted'; }
        return ctx.focus(selText(spec, ctx));
      }
      case 'turn': {
        // turn y 90 | turn x 12.5 y -30.2 z 0.8: about the screen's axes, one after the other in the order written
        const steps = [];
        for (let i = 0; i < Math.max(1, args.length); i += 2) {
          const ax = String(args[i] ?? 'y').toLowerCase();
          if (!['x', 'y', 'z'].includes(ax)) throw new Error('turn: an axis x, y or z, then degrees (turn y 90, turn x 10 y -20)');
          if (args[i + 1] == null && i > 0) throw new Error(`turn: degrees after ${ax}`);
          steps.push([ax, args[i + 1] != null ? num(args[i + 1], 'degrees', -3600, 3600) : 90]);
        }
        for (const [ax, deg] of steps) ctx.turn(ax, deg);
        return steps.length === 1 ? `turned ${steps[0][1]}° about ${steps[0][0]}` : 'turned ' + steps.map(([a, d]) => `${d}° about ${a}`).join(', then ');
      }
      case 'move': {                                  // move x 4.2 y -1.5: the picture shifted (Å, screen axes)
        const [opt, rest] = options(args, ['x', 'y'], cmd); unknown(cmd, rest, 'x, y');
        if (opt.x == null && opt.y == null) throw new Error('move: x and / or y in Å (move x 10, move x 4.2 y -1.5)');
        if (!ctx.moveView) throw new Error('move: not available here');
        const dx = opt.x != null ? num(opt.x, 'x', -1e5, 1e5) : 0, dy = opt.y != null ? num(opt.y, 'y', -1e5, 1e5) : 0;
        ctx.moveView(dx, dy); return `picture moved ${dx} Å right, ${dy} Å up`;
      }
      case 'zoom': {                                  // zoom 1.25: magnified by that factor
        if (args.length !== 1) throw new Error('zoom: a factor (zoom 2: twice as large, zoom 0.5: half)');
        const f = num(args[0], 'zoom', 1e-3, 1e3);
        if (!ctx.zoomView) throw new Error('zoom: not available here');
        ctx.zoomView(f); return `zoomed ${f}×`;
      }
      case 'select': {
        const a0 = (args[0] || '').toLowerCase();
        if (a0 === 'clear') { ctx.select(''); return 'selection cleared'; }
        if (ctx.selectOp) {
          if (['add', 'subtract', 'intersect'].includes(a0)) {
            const [spec, rest] = split(args.slice(1)); unknown(cmd, rest);
            if (!spec) throw new Error(`select ${a0}: give a specification (select ${a0} /B:20-30)`);
            const t = toSelect(spec); matchCheck(spec, t, ctx);
            return ctx.selectOp(a0, t || 'all');
          }
          if (['invert', 'grow', 'shrink', 'more', 'less', 'chains', 'chain', 'entity'].includes(a0)) return ctx.selectOp(a0, args[1] != null ? num(args[1], a0, 1, 1000) : 1);
          // (select within 5: the residues near the selection now; select within 5 of :ATP is a selection of its own)
          if (a0 === 'within' && args.length <= 2) return ctx.selectOp('within', num(args[1], 'within', 0.5, 100));
          if (a0 === 'save') { if (!args[1]) throw new Error('select save NAME'); return ctx.selectOp('save', args.slice(1).join(' ')); }
          // by a value: select bfactor > 60, select q<0.5 (the operator joined or apart)
          const m = /^(bfactor|b|q|qscore|cc|hydrophobicity|hydro|charge)\s*(>=|<=|>|<|=)\s*(-?[\d.]+)$/i.exec(args.join(' '));
          if (m) return ctx.selectOp('value', {field: m[1], op: m[2], value: num(m[3], m[1])});
          if (args.length && ctx.savedSelection) { const t = ctx.savedSelection(args.join(' ')); if (t) return ctx.select(t); }
        }
        const [spec, rest] = split(args); unknown(cmd, rest);
        return ctx.select(toSelect(spec) || 'all');
      }
      case 'name': {
        if ((args[0] || '').toLowerCase() === 'delete' && args.length === 2) {      // name delete NAME: a saved selection forgotten
          const nm = String(args[1]).trim();
          if (!(ctx.spec().selections || {})[nm]) throw new Error(`name delete: no saved selection ${nm}`);
          return ctx.change(sp => { const s2 = Object.assign({}, sp.selections); delete s2[nm]; sp.selections = s2; return `selection ${nm} forgotten`; }, 'selection');
        }
        const nm = args[0] || '', [spec, rest] = split(args.slice(1)); unknown(cmd, rest);
        if (!nm || !spec) throw new Error('name NAME spec (name site /A:30-40)');
        if (!ctx.nameSelection) throw new Error('name: not available here');
        return ctx.nameSelection(nm, selText(spec, ctx));
      }
      case 'label': {
        if ((args[0] || '').toLowerCase() === 'delete') {      // label delete [N]: all, or the Nth of the Labels tab's list
          if (args[1] == null) return ctx.change(sp => { sp.labels = []; return 'labels removed'; }, 'labels');
          return ctx.change(sp => { const L = sp.labels || [], k = num(args[1], 'label', 1, Math.max(1, L.length)) - 1; if (!L[k]) throw new Error('label delete: no such label'); L.splice(k, 1); return `label ${k + 1} removed`; }, 'label');
        }
        const [opt, words] = options(args, ['text', 'color'], cmd);
        const [spec, rest] = split(words); unknown(cmd, rest, 'text, color');
        noAtoms(spec);
        const sel = selText(spec, ctx);
        if (!sel) throw new Error('label: name residues or a chain (label /A:161)');
        const c = opt.color ? colourOf(opt.color, ctx) : null;
        if (opt.color && !c) throw new Error(`label color: '${opt.color}' is not a colour`);
        return ctx.change(sp => { sp.labels = (sp.labels || []).concat([Object.assign({select: sel}, opt.text ? {text: opt.text} : {}, c ? {color: c} : {})]); return `label on ${sel}`; }, 'label');
      }
      case 'interface': return IFL().command(args, Object.assign({colourOf: v => colourOf(v, ctx), run: lines => runLines(lines, ctx)}, ctx));
      case 'distance': {
        if ((args[0] || '').toLowerCase() === 'delete') {      // distance delete [N]
          if (args[1] == null) return ctx.change(sp => { sp.distances = []; return 'distances removed'; }, 'distances');
          return ctx.change(sp => { const L = sp.distances || [], k = num(args[1], 'distance', 1, Math.max(1, L.length)) - 1; if (!L[k]) throw new Error('distance delete: no such distance'); L.splice(k, 1); return `distance ${k + 1} removed`; }, 'distance');
        }
        if ((args[0] || '').toLowerCase() === 'labels') { const v = truthy(args[1] ?? 'true', 'labels'); return ctx.change(sp => { sp.distance_labels = v; return `lengths ${v ? 'shown' : 'hidden'}`; }, 'lengths'); }
        if (args.length !== 2) throw new Error('distance: two atoms, e.g. distance /A:161@NZ /B:22@OD1');
        const a = toAtom(args[0]), b = toAtom(args[1]);
        // (atoms the drawn models do not have: refused - before, the distance was kept and drew nothing; atomOf null:
        // nothing drawn to ask)
        for (const x of [a, b]) {
          const i = ctx.atomOf ? ctx.atomOf(x) : null;
          if (i != null && i < 0) throw new Error(`distance: no atom ${x} in the scene${ctx.residueName && ctx.residueName(x) ? ` (${x.split(':').slice(0, 2).join(':')} is ${ctx.residueName(x)})` : ''}`);
        }
        return ctx.change(sp => { sp.distances = (sp.distances || []).concat([{a, b}]); return `distance ${a} – ${b}`; }, 'distance');
      }
      case 'volume': {
        const VOPTS = ['level', 'sdLevel', 'style', 'transparency', 'color', 'rmsLevel', 'colorBy', 'colorMap', 'range', 'colormap', 'modelRadius',
          'dust', 'smooth', 'size', 'cut', 'depth', 'mask', 'sharpen', 'lowpass', 'box', 'zone', 'radius'];
        const [opt, words] = options(args, VOPTS, cmd);
        const [spec, rest] = split(words);
        const flags = rest.map(w => w.toLowerCase());
        for (const f of flags) if (!['show', 'hide'].includes(f)) throw new Error(`volume: '${f}' is not understood (options: ${VOPTS.join(', ')}, show, hide)`);
        const cb = opt.colorBy != null ? String(opt.colorBy).toLowerCase().replace(/^by/, '') : null;
        if (cb != null && !['single', 'localres', 'model', 'map'].includes(cb)) throw new Error(`volume colorBy ${opt.colorBy}: single, localres, model or map`);
        let cmap = null;
        if (opt.colorMap != null) {
          const w = /^#(\d+)$/.exec(String(opt.colorMap)), all = ctx.objects();
          if (!w || !all[+w[1] - 1] || all[+w[1] - 1].type !== 'map') throw new Error(`volume colorMap ${opt.colorMap}: name a map of the scene (#2)`);
          cmap = +w[1] - 1;
        }
        if (opt.size != null && ![96, 160, 256, 384].includes(num(opt.size, 'size'))) throw new Error('volume size: 96, 160, 256 or 384');
        if (opt.cut != null && !['surface', 'cut', 'section', 'off'].includes(String(opt.cut).toLowerCase())) throw new Error('volume cut: surface (off), cut or section');
        const whole = objsOf(spec, ctx, 'map');
        if (!whole || !whole.length) throw new Error('volume: name a map of the scene (#2): no map matches');
        if (opt.style && !['surface', 'mesh', 'solid', 'transparent'].includes(String(opt.style).toLowerCase()))
          throw new Error(`volume style ${opt.style}: the Studio draws maps as a surface or a mesh (style solid, transparent, surface or mesh; image rendering is not available)`);
        // (the zone's residues as every command reads them: sel is the selection now - before, the word 'sel' was kept and
        // matched nothing; a text no specification reads, the panel's A:30-40, as it is)
        let zoneSel = null;
        if (opt.zone != null && !['off', 'none', 'false'].includes(String(opt.zone).toLowerCase())) {
          let zs = null; try { zs = parseSpec(String(opt.zone)); } catch (e) { zs = null; }
          zoneSel = zs ? selText(zs, ctx) || String(opt.zone) : String(opt.zone);
        }
        const said = Object.entries(opt).map(([k, v]) => `${k} ${v}`).concat(flags);
        const msg = await ctx.change(sp => {
          for (const k of whole) {
            const o = sp.objects[k];
            if (opt.level != null) o.level = String(opt.level).toLowerCase() === 'default' ? 'default' : num(opt.level, 'level');
            // (ChimeraX's: sdLevel k = the map file's mean + k sd, rmsLevel k = k x its rms about zero)
            if (opt.sdLevel != null) o.level = {sigma: num(opt.sdLevel, 'sdLevel')};
            else if (opt.rmsLevel != null) o.level = {rms: num(opt.rmsLevel, 'rmsLevel', 0)};
            if (opt.style) { const st = String(opt.style).toLowerCase(); o.surface = st === 'surface' ? (o.transparency ? 'transparent' : 'solid') : st; }
            if (opt.transparency != null) { const t = num(opt.transparency, 'transparency', 0, 1); o.transparency = t || null; o.surface = t > 0 ? 'transparent' : 'solid'; }
            if (opt.color != null) { const c = colourOf(opt.color, ctx); if (!c) throw new Error(`color: '${opt.color}' is not a colour`); o.color = c; if (cb == null) delete o.color_by; }
            // (a new colouring: its own range, and every model's atoms - a zone is set by volume #N color zone spec)
            if (cb != null) { if (cb === 'single') delete o.color_by; else o.color_by = cb; if (opt.range == null) delete o.color_range; delete o.model_select; }
            if (cmap != null) { o.color_map = sp.objects[cmap].source; o.color_by = 'map'; }
            if (o.color_by === 'map' && !o.color_map) throw new Error('volume colorBy map: give colorMap #M (another map of the scene)');
            if (opt.range != null) { if (String(opt.range).toLowerCase() === 'auto') delete o.color_range; else { const r = String(opt.range).split(',').map(Number); if (r.length !== 2 || !r.every(isFinite) || r[0] === r[1]) throw new Error('range: lo,hi or auto'); o.color_range = r; } }
            if (opt.colormap != null) { const c = String(opt.colormap).toLowerCase(); if (!['rdylbu', 'turbo'].includes(c)) throw new Error('colormap: rdylbu or turbo'); o.colormap = c; }
            if (opt.modelRadius != null) o.model_radius = num(opt.modelRadius, 'modelRadius', 1, 20);
            if (opt.dust != null) o.dust = truthy(opt.dust, 'dust');
            for (const b of ['mask', 'box']) if (opt[b] != null) { if (truthy(opt[b], b)) o[b] = true; else delete o[b]; }
            if (opt.smooth != null) { const v = String(opt.smooth).toLowerCase(); o.smooth = v === 'auto' ? 'auto' : truthy(v, 'smooth'); }
            if (opt.size != null) o.size = num(opt.size, 'size');
            if (opt.cut != null || opt.depth != null) {
              const m = String(opt.cut ?? (o.cut ? o.cut.mode : 'cut')).toLowerCase();
              if (m === 'surface' || m === 'off') delete o.cut; else o.cut = {mode: m, depth: opt.depth != null ? num(opt.depth, 'depth', -1, 1) : (o.cut ? o.cut.depth : 0)};
            }
            if (opt.sharpen != null) { const b = num(opt.sharpen, 'sharpen', -1000, 1000); if (b) o.sharpen = b; else delete o.sharpen; }
            if (opt.lowpass != null) { const a = num(opt.lowpass, 'lowpass', 0, 100); if (a >= 1) o.lowpass = a; else if (a) throw new Error('lowpass: 0 (none) or 1 .. 100 A'); else delete o.lowpass; }
            if (opt.zone != null) { if (zoneSel == null) o.zone = null; else o.zone = {select: zoneSel, radius: opt.radius != null ? num(opt.radius, 'radius', 0.5, 30) : 3}; }
            else if (opt.radius != null && o.zone) o.zone.radius = num(opt.radius, 'radius', 0.5, 30);
            if (flags.includes('show')) o.visible = true;
            if (flags.includes('hide')) o.visible = false;
          }
          return `map ${whole.map(k => '#' + (k + 1)).join(', ')}: ${said.join(', ') || 'as it was'}`;
        }, 'map');
        // (one map is the drawn volume; the others are meshes over it: a surface style asked of another map is said)
        const st = opt.style ? String(opt.style).toLowerCase() : opt.transparency != null ? 'transparent' : '';
        const fr = st && st !== 'mesh' && ctx.volumeFrame ? ctx.volumeFrame() : null;
        if (fr && fr.kind === 'map') {
          const now = ctx.spec().objects, over = whole.filter(k => k !== fr.object && now[k] && now[k].visible !== false);
          if (over.length) warn(ctx, `${over.map(k => '#' + (k + 1)).join(', ')} ${over.length > 1 ? 'are' : 'is'} drawn as a mesh over #${fr.object + 1}: one map at a time is drawn as a surface (hide #${fr.object + 1} to draw ${over.length > 1 ? 'them' : 'it'} so)`);
        }
        return msg;
      }
      case 'light': {
        const sub = (args[0] || 'list').toLowerCase();
        if (sub === 'list') { const L = ctx.spec().lights || []; return L.length ? L.map((l, i) => `${i + 1}: ${l.name || l.kind}${l.on === false ? ' (off)' : ''} ×${l.intensity ?? 1}`).join(' · ') : 'no scene lights (the key light and the rig light the scene)'; }
        if (sub === 'delete') {
          const w = (args[1] || '').toLowerCase();
          return ctx.change(sp => { const L = sp.lights || []; if (w === 'all') { delete sp.lights; return 'lights deleted'; }
            const k = num(w, 'light', 1, L.length) - 1; L.splice(k, 1); if (!L.length) delete sp.lights; return `light ${k + 1} deleted`; }, 'light');
        }
        // light duplicate N: a copy after it, 8 Å along x (the Lights panel's ⧉)
        if (sub === 'duplicate') {
          unknown(cmd, args.slice(2));
          return ctx.change(sp => { const L = sp.lights || [], k = num(args[1], 'light', 1, Math.max(1, L.length)) - 1;
            if (!L[k]) throw new Error(`light ${args[1]}: the scene has ${L.length} scene light${L.length === 1 ? '' : 's'}`);
            if (L.length >= 8) throw new Error('at most 8 scene lights');
            const c = JSON.parse(JSON.stringify(L[k])); delete c.name; if (c.position) c.position = c.position.map((v, i) => v + (i === 0 ? 8 : 0));
            L.splice(k + 1, 0, c); return `light ${k + 1} duplicated: light ${k + 2}`; }, 'light');
        }
        if (/^\d+$/.test(sub)) {
          const op = (args[1] || '').toLowerCase();
          const nth = sp => { const L = sp.lights || []; const k = num(sub, 'light', 1, Math.max(1, L.length)) - 1; if (!L[k]) throw new Error(`light ${sub}: the scene has ${L.length} scene light${L.length === 1 ? '' : 's'} (light list)`); return [L[k], k]; };
          // light N move dx,dy,dz [screen true]: by Å along the scene's axes (screen true: the view's x right, y up, z toward
          // you); the light keeps facing its target. light N at spec: aimed at the atoms' centre, where it is
          if (op === 'move') {
            const d = String(args[2] || '').split(',').map(x => num(x, 'move'));
            if (d.length !== 3) throw new Error('light N move dx,dy,dz (Å; add screen true for the view\'s axes): light 1 move 10,0,0');
            const [opt, rest] = options(args.slice(3), ['screen'], cmd); unknown(cmd, rest, 'screen');
            const scr = opt.screen != null && truthy(opt.screen, 'screen');
            let v = d;
            if (scr) { if (!ctx.screenAxes) throw new Error('light move screen: not available here'); const A = ctx.screenAxes(); v = [0, 1, 2].map(i => d[0] * A[0][i] + d[1] * A[1][i] + d[2] * A[2][i]); }
            return ctx.change(sp => { const [L, k] = nth(sp);
              if (!L.position) throw new Error(`light ${k + 1} is a sun: it has a direction, not a place (light ${k + 1} azimuth / elevation)`);
              L.position = L.position.map((x, i) => +(x + v[i]).toFixed(2)); return `light ${k + 1} moved ${d.join(', ')} Å${scr ? ' (screen axes)' : ''}`; }, 'light');
          }
          if (op === 'at') {
            const [spec, rest] = split(args.slice(2)); unknown(cmd, rest);
            if (!spec) throw new Error('light N at spec: light 1 at ligand');
            if (!ctx.pointOf) throw new Error('light at: not available here');
            const c = ctx.pointOf(selText(spec, ctx));
            return ctx.change(sp => { const [L, k] = nth(sp);
              if (!L.position) throw new Error(`light ${k + 1} is a sun: it lights everything from one direction`);
              L.target = c.map(x => +x.toFixed(2)); return `light ${k + 1} aimed at ${toSelect(spec) || 'all'}`; }, 'light');
          }
          if (['on', 'off', 'true', 'false'].includes(op) || !op) {
            unknown(cmd, args.slice(2));
            const v = truthy(args[1] ?? 'on', 'light');
            return ctx.change(sp => { const [L, k] = nth(sp); L.on = v; return `light ${k + 1} ${v ? 'on' : 'off'}`; }, 'light');
          }
          // light N <setting> <value> ...: the Lights panel's fields (a colour drops the temperature; temperature off: the colour)
          const [opt, rest] = options(args.slice(1), LIGHT_FIELDS, cmd); unknown(cmd, rest, LIGHT_FIELDS.join(', '));
          const f = lightFields(opt, ctx);
          return ctx.change(sp => { const [L, k] = nth(sp);
            if (!L.position && ['position', 'target', 'distance', 'radius', 'cone', 'blend', 'shape', 'size'].some(x => opt[x] != null)) throw new Error(`light ${k + 1} is a sun: its direction is azimuth / elevation, its size angle`);
            if (L.position && ['azimuth', 'elevation', 'angle'].some(x => opt[x] != null)) throw new Error(`light ${k + 1} has a place (position, target, distance), not a direction`);
            setLight(L, f, opt, ctx);
            return `light ${k + 1}: ${Object.keys(opt).map(x => x + ' ' + opt[x]).join(', ')}`; }, 'light');
        }
        if (sub !== 'add') throw new Error('light: add, duplicate, delete, list or a light\'s number');
        const kind = (args[1] || 'point').toLowerCase();
        if (!['point', 'spot', 'area', 'sun'].includes(kind)) throw new Error('light add: point, spot, area or sun');
        const [opt, rest] = options(args.slice(2), ['at', ...LIGHT_FIELDS], cmd); unknown(cmd, rest);
        const f = lightFields(opt, ctx);
        // (a place given - position and target, or a sun: no view needed; else in front of the view's centre or off the atoms)
        const placed = kind === 'sun' || (opt.position != null && opt.target != null && opt.at == null && opt.distance == null);
        const L = placed ? lightOf(kind) : ctx.newLight(kind, opt.at != null ? selText(parseSpec(opt.at), ctx) : null, f.distance != null ? f.distance : null);
        delete opt.distance;
        setLight(L, f, opt, ctx);
        return ctx.change(sp => { sp.lights = (sp.lights || []).concat([L]); if (sp.lights.length > 8) throw new Error('at most 8 scene lights'); return `${kind} light ${sp.lights.length} added`; }, 'light');
      }
      case 'fog': {
        const sub = (args[0] || '').toLowerCase();
        if (sub === 'off') { const w = (args[1] || '').toLowerCase(); return ctx.change(sp => { if (w !== 'focus') delete sp.depth_fog; if (w !== 'depth') delete sp.focus_fog; return 'fog off'; }, 'fog'); }
        if (sub === 'depth') {
          const [opt, rest] = options(args.slice(1), ['start', 'end', 'density', 'falloff', 'color', 'unit'], cmd); unknown(cmd, rest);
          return ctx.change(sp => {
            const f = Object.assign({unit: 'fraction', start: -0.5, end: 0.5, density: 0.85, falloff: 'smooth'}, sp.depth_fog || {});
            // (unit A: start / end in Å from the centre, -300 .. 300; a change of unit puts them at its defaults, as the panel does)
            if (opt.unit != null) { const u = {a: 'a', 'å': 'a', angstrom: 'a', fraction: 'fraction', share: 'fraction'}[String(opt.unit).toLowerCase()];
              if (!u) throw new Error('unit: fraction (shares of the scene\'s radius) or A'); Object.assign(f, u === 'a' ? {unit: 'a', start: -20, end: 20} : {unit: 'fraction', start: -0.5, end: 0.5}); }
            const lim = f.unit === 'a' ? 300 : 1;
            if (opt.start != null) f.start = num(opt.start, 'start', -lim, lim); if (opt.end != null) f.end = num(opt.end, 'end', -lim, lim + (f.unit === 'a' ? 1 : 0.02));
            if (opt.density != null) f.density = num(opt.density, 'density', 0, 1);
            if (opt.falloff != null) { const v = String(opt.falloff).toLowerCase(); if (!['linear', 'smooth', 'exp'].includes(v)) throw new Error('falloff: linear, smooth or exp'); f.falloff = v; }
            if (opt.color != null) { if (['none', 'off'].includes(String(opt.color).toLowerCase())) delete f.color; else { const c = colourOf(opt.color, ctx); if (!c) throw new Error(`color: '${opt.color}' is not a colour`); f.color = c; } }
            if (f.end <= f.start) throw new Error('fog depth: end must lie past start');
            sp.depth_fog = f; return `depth fog from ${f.start} to ${f.end}${f.unit === 'a' ? ' Å' : ''}`;
          }, 'fog');
        }
        // fog focus [spec | sel] [center x,y,z] ...: about residues (none named: the focus it has, else the selection) or a point (Å)
        if (sub === 'focus') {
          const [opt, words] = options(args.slice(1), ['radius', 'softness', 'strength', 'fade', 'color', 'center'], cmd);
          const [spec, rest] = split(words); unknown(cmd, rest);
          const cur = ctx.spec().focus_fog, centre = opt.center != null ? xyz(opt.center, 'center') : null;
          if (centre && spec) throw new Error('fog focus: residues or center x,y,z, not both');
          const t = centre ? null : spec ? selText(spec, ctx) : cur && (cur.select || cur.center) ? null : ctx.selection();
          if (!centre && !t && !(cur && (cur.select || cur.center))) throw new Error('fog focus: name residues (fog focus /A:30-40) or select some first');
          return ctx.change(sp => {
            const f = Object.assign({radius: 10, softness: 10, strength: 0.85, fade: 'background'}, sp.focus_fog || {});
            if (centre) { delete f.select; delete f.object; f.center = centre; } else if (t) { delete f.center; f.select = t; }
            if (opt.radius != null) f.radius = num(opt.radius, 'radius', 0, 1000); if (opt.softness != null) f.softness = num(opt.softness, 'softness', 0.5, 1000);
            if (opt.strength != null) f.strength = num(opt.strength, 'strength', 0, 1);
            if (opt.fade != null) { const v = String(opt.fade).toLowerCase(); if (!['background', 'desaturate', 'transparent'].includes(v)) throw new Error('fade: background, desaturate or transparent'); f.fade = v; }
            if (opt.color != null) { if (['none', 'off'].includes(String(opt.color).toLowerCase())) delete f.color; else { const c = colourOf(opt.color, ctx); if (!c) throw new Error(`color: '${opt.color}' is not a colour`); f.color = c; } }
            sp.focus_fog = f; return `focus fog about ${f.select || (f.center || []).join(', ') + ' Å'}`;
          }, 'fog');
        }
        throw new Error('fog: depth, focus or off');
      }
      case 'palette': {
        const v = (args[0] || '').toLowerCase().replace(/-/g, '_');
        const ok = ['studio', 'pastel', 'goodsell', 'muted', 'okabe_ito', 'vivid', 'tol_bright', 'ibm', 'illustrative', 'viridis', 'cividis'];
        if (!ok.includes(v)) throw new Error('palette: ' + ok.join(', '));
        return ctx.change(sp => { sp.chain_colors = v; return `chain colours: ${v}`; }, 'palette');
      }
      case 'clip': return clipCommand(args, ctx);
      case 'key': {
        const v = (args[0] || 'true').toLowerCase();
        const place = ['bottom-right', 'bottom-left', 'top-right', 'top-left'].includes(v) ? v : truthy(v, 'key') ? 'bottom-right' : false;
        return ctx.change(sp => { sp.legend = place; return place ? `colour key ${place}` : 'colour key hidden'; }, 'key');
      }
      case 'molecules': case 'slab': return placementCmd(cmd, args, ctx);
      case 'raytrace': {
        const [opt, rest] = options(args, ['samples', 'denoise'], cmd);
        if (rest.length > 1) unknown(cmd, rest.slice(1));
        const on = rest.length ? truthy(rest[0], 'raytrace') : true;
        return ctx.change(sp => {
          const g = gOf(sp, ctx); g.raytrace = on ? 'progressive' : 'off';
          if (opt.samples != null) g.rtSamples = Math.round(num(opt.samples, 'samples', 1, 16384));
          if (opt.denoise != null) g.rtDenoise = num(opt.denoise, 'denoise', 0, 1);
          return `path tracing ${on ? 'on' : 'off'}`;
        }, 'raytrace');
      }
      case 'save': {
        const name = args[0] || '';
        const [opt, rest] = options(args.slice(1), ['width', 'height', 'supersample', 'transparentBackground', 'samples', 'pixelSize', 'trace'], cmd);
        unknown(cmd, rest, 'width, height, supersample, transparentBackground, samples, trace');
        if (/\.json$/i.test(name)) return ctx.saveScene(name.replace(/\.json$/i, ''));
        if (!/\.png$/i.test(name)) throw new Error('save: a .png image (save figure.png width 3000) or a scene (.json); other formats are not written here');
        if (opt.pixelSize != null) throw new Error('save: pixelSize is not available; give width and height in pixels');
        return ctx.exportPng({name, width: opt.width != null ? Math.round(num(opt.width, 'width', 16, 16384)) : null,
          height: opt.height != null ? Math.round(num(opt.height, 'height', 16, 16384)) : null,
          supersample: opt.supersample != null ? Math.round(num(opt.supersample, 'supersample', 1, 4)) : 1,
          transparent: opt.transparentBackground != null ? truthy(opt.transparentBackground, 'transparentBackground') : false,
          samples: opt.samples != null ? Math.round(num(opt.samples, 'samples', 1, 16384)) : null,
          trace: opt.trace != null ? truthy(opt.trace, 'trace') : null});
      }
      case 'layer': return layerCmd(args, ctx);
      case 'scene': {
        const sub = (args[0] || 'list').toLowerCase(), name = args.slice(1).join(' ').trim();
        if (sub === 'list') return ctx.scenes ? (ctx.scenes().join(', ') || 'no saved scenes') : 'no saved scenes here';
        if (!['open', 'delete'].includes(sub) || !name) throw new Error('scene open NAME | scene delete NAME | scene list (save NAME.json saves one)');
        if (!ctx.openScene) throw new Error('scene: not on this page');
        return sub === 'open' ? ctx.openScene(name) : ctx.deleteScene(name);
      }
      // export [width w] [height h] [dpi d] [fit true|false] [samples n | look] [background look | shown | white |
      // transparent] [trace true|false]: the Export panel's settings (save NAME.png exports with them)
      case 'export': {
        const [opt, rest] = options(args, ['width', 'height', 'dpi', 'fit', 'samples', 'background', 'trace'], cmd); unknown(cmd, rest, 'width, height, dpi, fit, samples, background, trace');
        if (!Object.keys(opt).length) throw new Error('export: give a setting (export width 2400 height 1600 dpi 300)');
        const ex = {};
        if (opt.width != null) ex.width = Math.round(num(opt.width, 'width', 16, 16384));
        if (opt.height != null) ex.height = Math.round(num(opt.height, 'height', 16, 16384));
        if (opt.dpi != null) ex.dpi = Math.round(num(opt.dpi, 'dpi', 1, 4800));
        if (opt.fit != null) ex.fit = truthy(opt.fit, 'fit');
        if (opt.samples != null) ex.samples = ['look', 'default', 'none'].includes(String(opt.samples).toLowerCase()) ? null : Math.round(num(opt.samples, 'samples', 1, 16384));
        if (opt.background != null) { const v = String(opt.background).toLowerCase(); if (!['look', 'shown', 'white', 'transparent'].includes(v)) throw new Error('background: look, shown, white or transparent'); ex.background = v === 'look' ? '' : v; }
        if (opt.trace != null) ex.trace = truthy(opt.trace, 'trace');
        if (!ctx.exportSettings) throw new Error('export: not on this page');
        return ctx.exportSettings(ex);
      }
      case 'copy': {
        const w = (args[0] || 'image').toLowerCase(); unknown(cmd, args.slice(1));
        if (!['image', 'export'].includes(w)) throw new Error('copy image (the view as shown) | copy export (the picture exported last)');
        if (!ctx.copyImage) throw new Error('copy: not on this page');
        return ctx.copyImage(w);
      }
      case 'sequence': {
        const on = truthy(args[0] ?? 'on', 'sequence'); unknown(cmd, args.slice(1));
        if (!ctx.sequence) throw new Error('sequence: not on this page');
        return ctx.sequence(on);
      }
      default:
        throw new Error(`unknown command '${t[0]}'. Type help for the list.`);
    }
  }

  // ------------------------------------------------------------------ placements (molecules, slab)
  const PLACE_PALETTES = ['cellular', 'illustrative', 'goodsell', 'okabe_ito', 'tol_bright', 'ibm', 'pastel', 'muted', 'vivid', 'studio', 'job'];
  const PLACE_BY = ['type', 'class', 'score', 'depth', 'membrane', 'orientation', 'half', 'localres'];
  function placementCmd(cmd, args, ctx) {
    const objs = ctx.objects();
    let a = args.slice(), k = null;
    if (a[0] && /^#\d+$/.test(a[0])) { k = +a[0].slice(1) - 1; a = a.slice(1); if (!objs[k] || objs[k].type !== 'placement') throw new Error(`${cmd}: #${k + 1} is not a placement`); }
    else { k = objs.findIndex(o => o.type === 'placement'); if (k < 0) throw new Error(`${cmd}: the scene has no placement (open a Place molecules job: open job:31)`); }
    const P = (ctx.placement && ctx.placement(k)) || {types: [], segments: [], units: []};
    const keysOf = (list, w, what) => {
      if (!w) throw new Error(`${cmd}: name the ${what} (its key, name or all)`);
      if (w.toLowerCase() === 'all') return list.map(x => x.key);
      const low = w.toLowerCase(), hit = list.filter(x => x.key.toLowerCase() === low || String(x.label || '').toLowerCase() === low);
      const part = hit.length ? hit : list.filter(x => String(x.label || '').toLowerCase().includes(low));
      if (!part.length) throw new Error(`${cmd}: no ${what} '${w}' (${list.map(x => `${x.key} ${x.label || ''}`.trim()).join(', ') || 'none'})`);
      return part.map(x => x.key);
    };
    const col = (v, name) => { const c = colourOf(v, ctx); if (!c) throw new Error(`${name}: '${v}' is not a colour`); return c; };
    if (cmd === 'slab') {
      if ((a[0] || '').toLowerCase() === 'off') return ctx.change(sp => { sp.objects[k].slab = null; return 'slab off'; }, 'slab');
      const [opt, rest] = options(a, ['thickness', 'position', 'axis', 'caps'], cmd); unknown(cmd, rest, 'thickness, position, axis, caps');
      let normal = null, axis = null;
      if (opt.axis != null) {
        const v = String(opt.axis).toLowerCase();
        if (v === 'view') { normal = ctx.viewAxis ? ctx.viewAxis() : null; if (!normal) throw new Error('slab: axis view needs the scene drawn'); }
        else if (['x', 'y', 'z'].includes(v)) axis = v;
        else throw new Error('slab: axis z, y, x or view');
      }
      return ctx.change(sp => {
        const o = sp.objects[k], s0 = Object.assign({axis: 'z', pos: 0, thick_a: 400, caps: true}, o.slab || {});
        if (opt.thickness != null) s0.thick_a = num(opt.thickness, 'thickness', 1, 1e5);
        if (opt.position != null) s0.pos = num(opt.position, 'position', -1, 1);
        if (axis) { s0.axis = axis; delete s0.normal; }
        if (normal) s0.normal = normal.map(x => +x.toFixed(6));
        if (opt.caps != null) s0.caps = truthy(opt.caps, 'caps');
        o.slab = s0;
        return `slab ${Math.round(s0.thick_a)} Å ${s0.normal ? 'across the view' : 'along ' + s0.axis} at ${s0.pos}`;
      }, 'slab');
    }
    const sub = (a[0] || '').toLowerCase(), rest0 = a.slice(1);
    const one = (what, fn) => ctx.change(sp => fn(sp.objects[k]), what);
    switch (sub) {
      case 'palette': {
        const v = (rest0[0] || '').toLowerCase().replace(/-/g, '_');
        if (!PLACE_PALETTES.includes(v)) throw new Error('molecules palette: ' + PLACE_PALETTES.join(', '));
        return one('palette', o => { if (v === 'job') delete o.palette; else o.palette = v; return `molecule colours: ${v}`; });
      }
      case 'colorby': case 'colourby': {
        const v = (rest0[0] || '').toLowerCase();
        if (!PLACE_BY.includes(v)) throw new Error('molecules colorBy: ' + PLACE_BY.join(', '));
        return one('colour', o => { if (v === 'type') delete o.color_by; else o.color_by = v; return `molecules coloured by ${v}`; });
      }
      case 'tomogram': {
        const v = rest0[0]; if (!v) throw new Error('molecules tomogram: its name' + (P.units.length ? ` (${P.units.join(', ')})` : ''));
        if (P.units.length && !P.units.includes(v)) throw new Error(`molecules tomogram: no ${v} (${P.units.join(', ')})`);
        return one('tomogram', o => { o.tomogram = v; return `tomogram ${v}`; });
      }
      case 'bounddistance': return one('membrane-bound', o => { if (String(rest0[0]).toLowerCase() === 'default') { delete o.bound_a; return 'membrane-bound within 1.2 × the radius'; }
        o.bound_a = num(rest0[0], 'boundDistance', 1, 1000); return `membrane-bound within ${o.bound_a} Å`; });
      case 'detail': return one('detail', o => { const v = num(rest0[0], 'detail', 0.5, 4); if (v === 1) delete o.detail; else o.detail = v; return `surface detail x${v}`; });
      case 'box': return one('box', o => { if (truthy(rest0[0] ?? 'true', 'box')) o.box = true; else delete o.box; return `box edges ${o.box ? 'shown' : 'hidden'}`; });
      case 'greys': case 'grays': case 'tomo': {
        const mode = (rest0[0] || '').toLowerCase();
        if (!['off', 'slice', 'slab'].includes(mode)) throw new Error('molecules greys: off, slice or slab');
        const [opt, rest] = options(rest0.slice(1), ['axis', 'position', 'thickness', 'invert'], cmd); unknown(cmd, rest, 'axis, position, thickness, invert');
        return one('tomogram greys', o => {
          const t = Object.assign({}, o.tomo || {}, {mode});
          if (opt.axis != null) { const v = String(opt.axis).toLowerCase(); if (!['x', 'y', 'z'].includes(v)) throw new Error('axis: z, y or x'); t.axis = v; }
          if (opt.position != null) t.pos = num(opt.position, 'position', 0, 1);
          if (opt.thickness != null) { if (mode === 'slab') t.slab_a = num(opt.thickness, 'thickness', 1, 1e5); else t.thick_a = num(opt.thickness, 'thickness', 0, 2000); }
          if (opt.invert != null) t.invert = truthy(opt.invert, 'invert');
          if (mode === 'off' && Object.keys(t).length === 1) delete o.tomo; else o.tomo = t;
          return `tomogram greys: ${mode}`;
        });
      }
      case 'type': case 'types': {
        const keys = keysOf(P.types, rest0[0], 'type');
        const [opt, rest] = options(rest0.slice(1), ['color', 'colour', 'opacity', 'outline', 'smooth', 'copies', 'boundColor', 'level', 'visible'], cmd);
        unknown(cmd, rest, 'color, opacity, outline, smooth, copies, boundColor, level, visible');
        if (!Object.keys(opt).length) throw new Error('molecules type: give a setting (color, opacity, outline, smooth, copies, boundColor, level, visible)');
        return one('type', o => {
          o.types = Object.assign({}, o.types || {});
          for (const key of keys) {
            const e = Object.assign({}, o.types[key] || {});
            const c = opt.color ?? opt.colour; if (c != null) e.color = col(c, 'color');
            if (opt.opacity != null) e.opacity = num(opt.opacity, 'opacity', 0, 1);
            if (opt.outline != null) { if (truthy(opt.outline, 'outline')) delete e.outline; else e.outline = false; }     // (on: the default)
            if (opt.smooth != null) { const v = String(opt.smooth).toLowerCase(); if (['off', '0', 'none'].includes(v)) delete e.smooth_a; else e.smooth_a = num(v, 'smooth', 1, 200); }
            if (opt.copies != null) { const v = String(opt.copies).toLowerCase(); if (!['all', 'bound', 'free'].includes(v)) throw new Error('copies: all, bound or free'); if (v === 'all') delete e.show; else e.show = v; }
            if (opt.boundColor != null) { if (String(opt.boundColor).toLowerCase() === 'off') delete e.bound_color; else e.bound_color = col(opt.boundColor, 'boundColor'); }
            if (opt.level != null) { if (String(opt.level).toLowerCase() === 'default') delete e.level; else { const x = num(opt.level, 'level'); if (x === 0) throw new Error('level: not 0 (default: the job\'s)'); e.level = x; } }
            if (opt.visible != null) e.visible = truthy(opt.visible, 'visible');
            o.types[key] = e;
          }
          return `${keys.length === 1 ? 'type ' + keys[0] : keys.length + ' types'}: ${Object.keys(opt).join(', ')}`;
        });
      }
      case 'membrane': case 'membranes': case 'segment': {
        const keys = keysOf(P.segments, rest0[0], 'membrane');
        const [opt, rest] = options(rest0.slice(1), ['color', 'colour', 'opacity', 'byLabel', 'outline', 'smooth', 'visible'], cmd);
        unknown(cmd, rest, 'color, opacity, byLabel, outline, smooth, visible');
        if (!Object.keys(opt).length) throw new Error('molecules membrane: give a setting (color, opacity, byLabel, outline, smooth, visible)');
        return one('membrane', o => {
          o.segments = Object.assign({}, o.segments || {});
          for (const key of keys) {
            const e = Object.assign({}, o.segments[key] || {});
            const c = opt.color ?? opt.colour; if (c != null) e.color = col(c, 'color');
            if (opt.opacity != null) e.opacity = num(opt.opacity, 'opacity', 0, 1);
            if (opt.byLabel != null) e.by_label = truthy(opt.byLabel, 'byLabel');
            if (opt.outline != null) { if (truthy(opt.outline, 'outline')) delete e.outline; else e.outline = false; }
            if (opt.smooth != null) { const v = String(opt.smooth).toLowerCase(); if (['off', '0', 'none'].includes(v)) delete e.smooth; else e.smooth = Math.round(num(v, 'smooth', 1, 200)); }
            if (opt.visible != null) e.visible = truthy(opt.visible, 'visible');
            o.segments[key] = e;
          }
          return `${keys.length === 1 ? 'membrane ' + keys[0] : keys.length + ' membranes'}: ${Object.keys(opt).join(', ')}`;
        });
      }
      default:
        throw new Error('molecules: palette, colorBy, tomogram, type, membrane, boundDistance, detail, box or greys. Type help molecules.');
    }
  }

  // Tab completion: command names, then the command's words (targets, schemes, options) and the scene's models
  function complete(text, ctx) {
    const t = tokens(text), endsSpace = /\s$/.test(text);
    const names = [...Object.keys(COMMANDS), 'colour', 'sel', '~select', '~label', '~distance', '~surface', ...Object.entries(EXT).flatMap(([k, d]) => (d.hidden ? [k] : []).concat(d.aliases || []))];
    if (!t.length || (t.length === 1 && !endsSpace)) return names.filter(c => c.startsWith((t[0] || '').toLowerCase()));
    const cmd = t[0].toLowerCase(), cur = endsSpace ? '' : t[t.length - 1];
    const words = {show: ['cartoons', 'atoms', 'surfaces', 'models'], hide: ['cartoons', 'atoms', 'surfaces', 'models'],
      style: ['stick', 'ball', 'sphere', 'cartoon'], color: [...new Set(Object.keys(SCHEMES))].concat(['range', 'alignment', 'byattribute', 'palette', 'from', 'carbons', 'like', 'lighten', 'darken', 'desaturate', 'saturate', 'resname', 'delete', 'clear', 'red', 'white', 'grey']),
      colour: Object.keys(SCHEMES), lighting: ['simple', 'soft', 'full', 'flat', 'default', 'three-point', 'top', 'rim', 'key-light', 'studio-soft', 'figure', 'shadows', 'intensity', 'ambientIntensity', 'direction', 'azimuth', 'elevation', 'depthCue', 'multiShadow'],
      graphics: ['reset', 'all', 'silhouettes', 'quality', 'width', 'color', 'depthJump', 'true', 'false', 'fast', 'auto', 'high', 'ultra', 'cloud', 'haze', 'surface', 'alone', 'density', 'from', 'to', 'anisotropy', 'specks', 'amount', 'size', 'unit', 'glow', 'brightness', 'light', 'spread', 'seed', 'shell', 'warm', 'cool'],
      set: ['bgColor', 'white', 'black'], camera: ['ortho', 'mono', 'fieldOfView'], turn: ['x', 'y', 'z'], move: ['x', 'y'], zoom: [], view: ['top', 'bottom', 'front', 'back', 'left', 'right', 'reset', 'center', 'camera', 'rotation', 'shift', 'distance'],
      surface: ['probeRadius', 'perChain', 'gaussian', 'gridSpacing', 'close'], transparency: ['target'], key: ['true', 'false', 'bottom-right', 'bottom-left', 'top-right', 'top-left'],
      raytrace: ['on', 'off', 'samples', 'denoise'], save: ['width', 'height', 'supersample', 'transparentBackground', 'samples'],
      volume: ['level', 'sdLevel', 'rmsLevel', 'style', 'transparency', 'color', 'colorBy', 'colorMap', 'range', 'colormap', 'modelRadius', 'dust', 'smooth', 'size', 'cut', 'depth', 'mask', 'sharpen', 'lowpass', 'box', 'zone', 'radius', 'show', 'hide', 'surface', 'mesh', 'localres', 'section'], label: ['text', 'color', 'delete'],
      cartoon: ['style', 'modern', 'flat_band', 'width', 'thickness', 'coil', 'nucleic', 'xsection', 'rect', 'stadium', 'oval', 'barbell', 'bevel', 'barScale', 'helix', 'sheet', 'profile', 'ribbon', 'tube', 'arrows', 'arrowWidth', 'smooth', 'colors', 'sharp', 'blend', 'quality', 'low', 'medium', 'high', 'max', 'reset'],
      ss: ['helix', 'strand', 'coil', 'reset'],
      nucleotides: ['slab', 'tube/slab', 'fill', 'ladder', 'stubs', 'sticks', 'off', 'shape', 'box', 'ring', 'color', 'base', 'model', 'thickness', 'reset', 'nucleic'],
      roving: ['on', 'off', 'radius', 'style', 'sticks', 'ball', 'spheres', 'map'],
      distance: ['delete'], interface: ['show', 'off', 'residues', 'bonds', 'lengths', 'label', 'view', 'focus', 'clip', 'fog', 'context', 'colors', 'style', 'sides', 'which', 'bsa', 'atoms', 'size', 'bold', 'box', 'leaders', 'text', 'offset', 'hide', 'reset', 'edge', 'face', 'depth', 'strength', 'radius', 'softness', 'fade', 'keep', 'grey', 'cartoon', 'chain', 'side', 'groups', 'Arg256', 'R256', 'B:R256'], select: ['clear', 'add', 'subtract', 'intersect', 'invert', 'grow', 'shrink', 'chains', 'entity', 'within', 'save', 'bfactor', 'q', 'cc', 'hydrophobicity', 'charge'], name: [], help: Object.keys(COMMANDS), coulombic: ['range'], focus: ['off'], close: [], open: [],
      light: ['add', 'delete', 'list', 'point', 'spot', 'area', 'sun', 'at', 'intensity', 'color', 'temperature', 'distance', 'on', 'off', 'all', 'move', 'screen'],
      fog: ['depth', 'focus', 'off', 'start', 'end', 'density', 'falloff', 'color', 'radius', 'softness', 'strength', 'fade', 'background', 'desaturate', 'transparent'],
      palette: ['studio', 'pastel', 'goodsell', 'muted', 'okabe_ito', 'vivid', 'tol_bright', 'ibm', 'illustrative', 'viridis', 'cividis'], clip: ['front', 'back', 'near', 'far', 'around', 'pad', 'slab', 'section', 'off', 'thickness', 'depth'],
      molecules: ['palette', 'colorBy', 'tomogram', 'type', 'membrane', 'boundDistance', 'detail', 'box', 'greys', 'color', 'opacity', 'outline', 'smooth', 'copies', 'boundColor', 'level', 'visible', 'byLabel', 'all', 'bound', 'free', ...PLACE_PALETTES, ...PLACE_BY],
      slab: ['thickness', 'position', 'axis', 'caps', 'off', 'view', 'x', 'y', 'z']}[cmd] || [];
    const ew = Object.hasOwn(EXT, cmd) && EXT[cmd].words;
    if (ew) words.push(...(typeof ew === 'function' ? ew(ctx) : ew));
    const models = ctx && ctx.objects ? ctx.objects().map((o, i) => '#' + (i + 1)) : [];
    const pool = cur.startsWith('#') ? models : words.concat(cur ? ['protein', 'ligand', 'solvent', 'all', 'sel'] : []);
    return pool.filter(w => w.toLowerCase().startsWith(cur.toLowerCase()));
  }

  // the helpers other modules' commands get (extend: run(args, ctx, H); studioannot.js commands(lib))
  const LIB = {split, objsOf, selText, options, num, truthy, unknown, parseSpec, toSelect, toAtom, colourOf, wholeObjects, isSpec, tokens, warn, noAtoms};
  const api = {run, result, runLines, complete, help, tokens, viewLine, focusFollowLine, cameraLine, eulerXYZ, turnQuat, panelSet, panelName, panelValue, panelWord, panelLine, panelKeys, layerRules, parseSpec, toSelect, toAtom, colourOf, COMMANDS, SCHEMES, wholeObjects, extend, lib: LIB};
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
    // (in node the annotations' commands are loaded here: the tests run this file alone)
    try { require('./studioannot.js').register(api); } catch (e) { if (!/Cannot find module/.test(e.message)) throw e; }
    try { require('./studiocolour.js').register(api); } catch (e) { if (!/Cannot find module/.test(e.message)) throw e; }
    try { require('./studioanalysis.js').register(api); } catch (e) { if (!/Cannot find module/.test(e.message)) throw e; }
    try { require('./studioseq.js').register(api); } catch (e) { if (!/Cannot find module/.test(e.message)) throw e; }
    try { require('./studiosym.js').register(api); } catch (e) { if (!/Cannot find module/.test(e.message)) throw e; }
    try { require('./studiostates.js').register(api); } catch (e) { if (!/Cannot find module/.test(e.message)) throw e; }
    try { require('./studioligsite.js').register(api); } catch (e) { if (!/Cannot find module/.test(e.message)) throw e; }
    try { require('./studioscript.js').register(api); } catch (e) { if (!/Cannot find module/.test(e.message)) throw e; }
  } else root.CelerisStudioCmd = api;
})(typeof window !== 'undefined' ? window : globalThis);
