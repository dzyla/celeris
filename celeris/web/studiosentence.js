// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Studio command line's sentences (web/studio.js; docs/studio.md "The command line"): a small fixed grammar - no
// model, nothing sent anywhere - that reads a sentence (a verb, what it acts on, how) and translates it into the precise
// commands of web/studiocmd.js, which run it; the log shows the translation, so the short form is learnt by using it.
// Every word counts: a word the grammar does not know, or a sentence that reads two ways, is refused with what was
// understood and an example - never guessed. Precise commands (the command language of UCSF ChimeraX) run as they are.
//   CelerisStudioSentence.parse(text, info) -> {commands: [precise lines], read} | {error, read, unknown}
//   .isSentence(text): the line reads as a sentence (a verb first; a command's name with words no command takes)
//   .runLine(line, ctx, info, say) -> Promise {message, commands}: a precise command runs as it is (when it fails and
//     reads as a sentence, as that sentence); a sentence's translation is said ('→ style ligand stick') and run
//   .next(text, info, n) -> [{line, why, fill}]: what can come next (each line translates; why: its translation)
//   .usage(text, info) -> {cmd, sentence, syntax, about, examples, sentences, what, read, short, error} | null
//   .EXAMPLES {precise command: [sentences]} - each translates to that command and runs (tests/test_studiosentence.py)
//   info: {objects: [{type: 'model' | 'map'}], kinds: Set ('ligand', 'water', 'ion', 'sugar', 'nucleic'), chains: [ids],
//          selection: bool, colour(name) -> '#rrggbb' | null}
(function (root) {
  'use strict';
  const CMDM = () => (typeof module !== 'undefined' && module.exports ? require('./studiocmd.js') : root.CelerisStudioCmd);
  const SELM = () => (typeof module !== 'undefined' && module.exports ? require('./studiosel.js') : root.CelerisStudioSel);
  const own = (o, k) => Object.prototype.hasOwnProperty.call(o, k);

  // ------------------------------------------------------------------ words
  const SPELL = {colour: 'color', colours: 'colors', coloured: 'colored', recolour: 'recolor', centre: 'center', centred: 'centered',
    grey: 'gray', greys: 'grays', visualise: 'visualize', normalise: 'normalize', 'colour-blind': 'colorblind', 'color-blind': 'colorblind',
    'å': 'Å', angstrom: 'Å', angstroms: 'Å', 'ångström': 'Å', 'ångströms': 'Å', a2: 'Å'};
  // words that carry no meaning anywhere (prepositions are read by the phrases that need them first)
  const FILL = new Set(['the', 'a', 'an', 'please', 'now', 'just', 'also', 'kindly', 'me', 'for', 'with', 'using', 'in', 'into',
    'onto', 'to', 'on', 'at', 'of', 'from', 'as', 'some', 'its', 'their', 'is', 'are', 'be', 'so', 'that', 'thanks', 'thank', 'you',
    'whole', 'entire', 'again', 'instead', 'by', 'up', 'colored', 'shown', 'drawn', 'displayed', 'look', 'like', 'style', 'mode', 'please,']);
  const PREP = new Set(['to', 'on', 'at', 'of', 'from', 'with', 'for', 'in', 'into', 'onto', 'as', 'by', 'using']);
  const PRONOUN = new Set(['it', 'them', 'this', 'that', 'view', 'scene', 'camera', 'everything', 'all', 'model', 'models', 'structure', 'molecule']);
  const PREFIX = [['can', 'you'], ['could', 'you'], ['would', 'you'], ['will', 'you'], ['i', 'want', 'to'], ['i', 'would', 'like', 'to'],
    ["i'd", 'like', 'to'], ['let', 'us'], ["let's"], ['lets'], ['go', 'ahead', 'and'], ['please'], ['kindly'], ['now'], ['just'],
    ['also'], ['then'], ['and'], ['so'], ['ok'], ['okay']];
  // verbs -> what kind of sentence (several words for one)
  const VERB = {show: 'show', display: 'show', draw: 'show', render: 'render', hide: 'hide', conceal: 'hide', remove: 'remove',
    color: 'color', paint: 'color', recolor: 'color', make: 'make', set: 'make', change: 'make', use: 'use', apply: 'use',
    turn: 'turn', rotate: 'rotate', spin: 'rotate', roll: 'rotate', switch: 'switch', toggle: 'switch', enable: 'enable',
    activate: 'enable', disable: 'disable', deactivate: 'disable', add: 'add', put: 'add', zoom: 'view', focus: 'view',
    center: 'view', view: 'view', look: 'view', go: 'view', fit: 'view', frame: 'view', label: 'label', annotate: 'label',
    unlabel: 'unlabel', select: 'select', pick: 'select', choose: 'select', deselect: 'deselect', unselect: 'deselect',
    measure: 'measure', save: 'save', export: 'save', write: 'save', store: 'save', open: 'open', fetch: 'open', load: 'open',
    download: 'open', get: 'open', import: 'open', close: 'close', unload: 'close', undo: 'undo', redo: 'redo', help: 'help',
    surface: 'surface', contour: 'contour', threshold: 'contour', clip: 'clip', slice: 'clip', cut: 'clip', raytrace: 'raytrace',
    trace: 'raytrace', clear: 'clear', empty: 'clear', reset: 'reset', delete: 'clear', erase: 'clear', invert: 'invert',
    reverse: 'invert', grow: 'grow', expand: 'grow', extend: 'grow', shrink: 'shrink', reduce: 'shrink', name: 'name',
    outline: 'outline', move: 'move', shift: 'move', point: 'point', aim: 'point', direct: 'point', fade: 'fade', dim: 'fade',
    find: 'find', list: 'find', compute: 'find', calculate: 'find', identify: 'find', detect: 'find', search: 'find'};
  const MULTIVERB = [[['ray', 'trace'], 'raytrace'], [['path', 'trace'], 'raytrace'], [['switch', 'to'], 'use'], [['look', 'at'], 'view'],
    [['go', 'to'], 'view'], [['go', 'back'], 'undo']];
  const ONOFF = {on: true, off: false, true: true, false: false};
  // features switched on / off: [words], the command when on, when off
  const FEATURES = [
    [['shadows'], 'lighting shadows true', 'lighting shadows false'], [['shadow'], 'lighting shadows true', 'lighting shadows false'],
    [['ray', 'tracing'], 'raytrace on', 'raytrace off'], [['raytracing'], 'raytrace on', 'raytrace off'], [['ray-tracing'], 'raytrace on', 'raytrace off'],
    [['path', 'tracing'], 'raytrace on', 'raytrace off'], [['path-tracing'], 'raytrace on', 'raytrace off'], [['pathtracing'], 'raytrace on', 'raytrace off'],
    [['raytrace'], 'raytrace on', 'raytrace off'], [['ray', 'tracer'], 'raytrace on', 'raytrace off'], [['path', 'tracer'], 'raytrace on', 'raytrace off'],
    [['outlines'], 'graphics silhouettes true', 'graphics silhouettes false'], [['outline'], 'graphics silhouettes true', 'graphics silhouettes false'],
    [['silhouettes'], 'graphics silhouettes true', 'graphics silhouettes false'], [['silhouette'], 'graphics silhouettes true', 'graphics silhouettes false'],
    [['edges'], 'graphics silhouettes true', 'graphics silhouettes false'],
    [['depth', 'cueing'], 'fog depth', 'fog off depth'], [['depth', 'cue'], 'fog depth', 'fog off depth'], [['depth', 'fog'], 'fog depth', 'fog off depth'],
    [['fog'], 'fog depth', 'fog off'],
    [['color', 'key'], 'key true', 'key false'], [['key'], 'key true', 'key false'], [['legend'], 'key true', 'key false'],
    [['color', 'bar'], 'key true', 'key false'],
    [['roving', 'interactions'], 'roving detail on', 'roving detail off'],
    [['roving', 'detail'], 'roving on', 'roving off'], [['roving'], 'roving on', 'roving off'],
    [['shadow', 'catcher'], 'graphics floor catcher', 'graphics floor off'], [['floor'], 'graphics floor floor', 'graphics floor off'],
    [['haze'], 'graphics haze on', 'graphics haze off'], [['glowing', 'specks'], 'graphics specks on glow 1', 'graphics specks off'],
    [['specks'], 'graphics specks on', 'graphics specks off'], [['speckles'], 'graphics specks on', 'graphics specks off'], [['bloom'], 'graphics bloom 0.3', 'graphics bloom 0'],
    [['ambient', 'occlusion'], 'lighting multiShadow 64', 'lighting multiShadow 0'], [['occlusion'], 'lighting multiShadow 64', 'lighting multiShadow 0'],
    [['clipping'], 'clip slab', 'clip off'], [['slab'], 'clip slab', 'clip off'],
    [['perspective'], 'camera mono', 'camera ortho'], [['orthographic', 'camera'], 'camera ortho', 'camera mono'], [['orthographic'], 'camera ortho', 'camera mono'],
  ];
  const LIGHTING = [[['three', 'point'], 'three-point'], [['three-point'], 'three-point'], [['3-point'], 'three-point'], [['soft', 'key'], 'key-light'], [['key-light'], 'key-light'], [['studio', 'soft'], 'studio-soft'],
    [['studio-soft'], 'studio-soft'], [['soft'], 'soft'], [['gentle'], 'soft'], [['full'], 'full'], [['flat'], 'flat'], [['rim'], 'rim'],
    [['dramatic'], 'rim'], [['simple'], 'simple', 1], [['default'], 'default', 1], [['top'], 'top', 1], [['figure'], 'figure', 1]];
  const LIGHTNOUN = new Set(['lighting', 'light', 'lights']);
  const PALETTES = [[['okabe', 'ito'], 'okabe_ito'], [['okabe-ito'], 'okabe_ito'], [['okabe_ito'], 'okabe_ito'], [['colorblind', 'safe'], 'okabe_ito'],
    [['colorblind', 'friendly'], 'okabe_ito'], [['colorblind-safe'], 'okabe_ito'], [['colorblind-friendly'], 'okabe_ito'], [['colorblind'], 'okabe_ito'],
    [['goodsell'], 'goodsell'], [['pastel'], 'pastel'], [['muted'], 'muted'], [['vivid'], 'vivid'], [['tol', 'bright'], 'tol_bright'],
    [['tol_bright'], 'tol_bright'], [['ibm'], 'ibm'], [['illustrative'], 'illustrative'], [['viridis'], 'viridis'], [['cividis'], 'cividis']];
  const PALNOUN = new Set(['palette', 'colors', 'scheme', 'style']);
  const QUALITY = {fast: 'fast', high: 'high', ultra: 'ultra', auto: 'auto', low: 'fast', best: 'ultra'};
  // representations
  const REPS = [[['ball', 'and', 'stick'], 'ball'], [['ball-and-stick'], 'ball'], [['balls', 'and', 'sticks'], 'ball'], [['space', 'filling'], 'sphere'],
    [['space-filling'], 'sphere'], [['molecular', 'surface'], 'surface'], [['snfg', 'symbols'], 'snfg'],
    [['cartoon'], 'cartoon'], [['cartoons'], 'cartoon'], [['ribbon'], 'cartoon'], [['ribbons'], 'cartoon'], [['stick'], 'stick'], [['sticks'], 'stick'],
    [['licorice'], 'stick'], [['bonds'], 'stick'], [['ball'], 'ball'], [['balls'], 'ball'], [['sphere'], 'sphere'], [['spheres'], 'sphere'],
    [['spacefill'], 'sphere'], [['cpk'], 'sphere'], [['vdw'], 'sphere'], [['surface'], 'surface'], [['surfaces'], 'surface'], [['atoms'], 'atoms'],
    [['mesh'], 'mesh'], [['wireframe'], 'mesh'], [['wire'], 'mesh'], [['snfg'], 'snfg'], [['symbols'], 'snfg'], [['tubes'], 'tube'], [['tube'], 'tube'],
    [['cylinders'], 'tube'], [['cylinder'], 'tube']];
  const REPREAD = {cartoon: 'cartoon', stick: 'sticks', ball: 'ball and stick', sphere: 'spheres', surface: 'surface', atoms: 'atoms', mesh: 'mesh',
    snfg: 'SNFG symbols', tube: 'tubes'};
  // colour schemes after 'by': [words] -> the precise word (map: a map's colouring)
  const SCHEMES = [[['secondary', 'structure'], 'bysecondary'], [['secondary'], 'bysecondary'], [['ss'], 'bysecondary'], [['structure'], 'bysecondary'],
    [['b', 'factor'], 'bfactor'], [['b-factor'], 'bfactor'], [['b-factors'], 'bfactor'], [['bfactor'], 'bfactor'], [['bfactors'], 'bfactor'],
    [['temperature', 'factor'], 'bfactor'], [['flexibility'], 'bfactor'], [['atom', 'type'], 'byelement'], [['element'], 'byelement'],
    [['elements'], 'byelement'], [['heteroatom'], 'byhetero'], [['heteroatoms'], 'byhetero'], [['chain'], 'bychain'], [['chains'], 'bychain'],
    [['subunit'], 'bychain'], [['subunits'], 'bychain'], [['polymer'], 'bypolymer'], [['polymers'], 'bypolymer'], [['entity'], 'bypolymer'],
    [['entities'], 'bypolymer'], [['hydrophobicity'], 'byhydrophobicity'], [['hydrophobic'], 'byhydrophobicity'], [['hydropathy'], 'byhydrophobicity'],
    [['electrostatic', 'potential'], 'coulombic'], [['electrostatics'], 'coulombic'], [['electrostatic'], 'coulombic'], [['charge'], 'coulombic'],
    [['coulombic'], 'coulombic'], [['potential'], 'coulombic'], [['conservation'], 'conservation'], [['q', 'score'], 'qscore'], [['q-score'], 'qscore'],
    [['qscore'], 'qscore'], [['q-scores'], 'qscore'], [['cc'], 'cc'], [['local', 'resolution'], 'localres'], [['localres'], 'localres'],
    [['model'], 'model'], [['models'], 'model'], [['rainbow'], 'rainbow'], [['n', 'to', 'c'], 'rainbow'], [['n-to-c'], 'rainbow'],
    [['sequence', 'position'], 'rainbow'], [['residue', 'number'], 'rainbow'],
    // the colour model's residue schemes (web/studiocolour.js)
    [['residue', 'type'], 'byrestype'], [['residue', 'types'], 'byrestype'], [['amino', 'acid', 'type'], 'byrestype'], [['amino', 'acid'], 'byrestype'],
    [['residue', 'class'], 'byrestype'], [['clustal', 'x'], 'clustal'], [['clustal'], 'clustal'], [['residue', 'name'], 'byresname'], [['residue', 'names'], 'byresname'],
    [['contacts'], 'bycontact'], [['contact'], 'bycontact'], [['interface'], 'bycontact'], [['partner', 'chain'], 'bycontact'], [['partner'], 'bycontact'],
    [['burial'], 'byburial'], [['buriedness'], 'byburial'], [['solvent', 'accessibility'], 'byburial'], [['accessibility'], 'byburial'], [['sasa'], 'byburial'],
    [['depth'], 'bydepth'], [['alternating', 'residues'], 'alternate'], [['alternate', 'residues'], 'alternate']];
  // the element tables (web/studiocolour.js ELEMENT_TABLES): 'cpk element colours', 'the jmol table' ('cpk' alone: spheres)
  const ELTABLE = [[['cpk', 'element', 'colors'], 'cpk'], [['cpk', 'elements'], 'cpk'], [['cpk', 'element'], 'cpk'], [['cpk', 'colors'], 'cpk'], [['cpk', 'table'], 'cpk'],
    [['jmol', 'element', 'colors'], 'jmol'], [['jmol', 'elements'], 'jmol'], [['jmol', 'element'], 'jmol'], [['jmol', 'colors'], 'jmol'], [['jmol', 'table'], 'jmol'], [['jmol'], 'jmol'],
    [['soft', 'element', 'colors'], 'soft'], [['soft', 'elements'], 'soft'], [['default', 'element', 'colors'], 'studio'], [['default', 'elements'], 'studio']];
  // groups of residues (studiocmd KEYWORDS) and how they read
  const KW = [[['nucleic', 'acids'], 'nucleic'], [['nucleic', 'acid'], 'nucleic'], [['small', 'molecules'], 'ligand'], [['small', 'molecule'], 'ligand'],
    [['selected', 'residues'], 'sel'], [['selected', 'atoms'], 'sel'], [['ligand'], 'ligand'], [['ligands'], 'ligand'], [['water'], 'solvent'],
    [['waters'], 'solvent'], [['solvent'], 'solvent'], [['ion'], 'ions'], [['ions'], 'ions'], [['metal'], 'ions'], [['metals'], 'ions'],
    [['glycan'], 'glycans'], [['glycans'], 'glycans'], [['sugar'], 'glycans'], [['sugars'], 'glycans'], [['carbohydrate'], 'glycans'],
    [['carbohydrates'], 'glycans'], [['glycosylation'], 'glycans'], [['glycosites'], 'glycosites'], [['protein'], 'protein'], [['proteins'], 'protein'],
    [['nucleic'], 'nucleic'], [['dna'], 'nucleic'], [['rna'], 'nucleic'], [['peptide'], 'peptides'], [['peptides'], 'peptides'],
    [['selection'], 'sel'], [['selected'], 'sel'], [['sel'], 'sel'], [['everything'], 'all'], [['anything'], 'all']];
  const KWREAD = {ligand: 'the ligands', solvent: 'waters', ions: 'ions', glycans: 'glycans', glycosites: 'glycosylation sites', protein: 'protein',
    nucleic: 'nucleic acids', peptides: 'peptides', sel: 'the selection', all: 'everything'};
  const KWKIND = {ligand: 'ligand', solvent: 'water', ions: 'ion', glycans: 'sugar', nucleic: 'nucleic'};
  const AMINO = {alanine: 1, arginine: 1, asparagine: 1, aspartate: 1, cysteine: 1, glutamate: 1, glutamine: 1, glycine: 1, histidine: 1,
    isoleucine: 1, leucine: 1, lysine: 1, methionine: 1, phenylalanine: 1, proline: 1, serine: 1, threonine: 1, tryptophan: 1, tyrosine: 1,
    valine: 1, ala: 1, arg: 1, asn: 1, asp: 1, cys: 1, glu: 1, gln: 1, gly: 1, his: 1, ile: 1, leu: 1, lys: 1, met: 1, phe: 1, pro: 1,
    ser: 1, thr: 1, trp: 1, tyr: 1, val: 1};
  const UNIT = new Set(['chain', 'chains', 'subunit', 'subunits', 'residue', 'residues', 'res', 'resid', 'atom', 'model', 'models', 'map', 'maps',
    'structure', 'structures', 'volume']);
  const AND = new Set(['and', ',', 'or', 'plus', '&']);
  const EXCEPT = [['except'], ['but'], ['excluding'], ['besides'], ['apart', 'from'], ['other', 'than'], ['except', 'for'], ['but', 'not']].map(x => [x]);
  // words that are never a chain id or an atom name
  const RESERVED = new Set([...FILL, ...AND, ...UNIT, 'then', 'only', 'alone', 'by', 'except', 'but', 'within', 'near', 'around', 'off',
    'true', 'false', 'red', 'blue', 'tan', 'all', 'it', "'s"]);
  const COLWORD = new Set(['light', 'dark', 'pale', 'deep', 'medium', 'hot', 'sky', 'sea', 'forest', 'steel', 'slate', 'dodger', 'cornflower',
    'indian', 'lawn', 'navajo', 'royal', 'midnight', 'olive', 'cadet', 'rosy', 'sandy', 'spring', 'yellow', 'lime', 'misty', 'powder']);

  // ------------------------------------------------------------------ the lexer
  // tokens {o: as typed, w: lower case, spelled the US way, q: quoted}; 's, % and units are tokens of their own,
  // commas and semicolons too (a list, a new clause)
  function lex(text) {
    const out = [], re = /"([^"]*)"|“([^”]*)”|(?:^|(?<=\s))'([^']*)'(?=\s|$)|(\S+)/g;
    let m;
    const push = (o, q) => { const l = o.toLowerCase(); out.push({o, w: q ? l : (own(SPELL, l) ? SPELL[l] : l), q: !!q}); };
    while ((m = re.exec(String(text || '')))) {
      const q = m[1] ?? m[2] ?? m[3];
      if (q != null) { push(q, true); continue; }
      let t = m[4], tail = [];
      while (/[,;!?]$/.test(t) || (/\.$/.test(t) && !/\.\w+\.$/.test(t))) { if (/[,;]$/.test(t)) tail.unshift(t.slice(-1)); t = t.slice(0, -1); }
      if (!t) { for (const x of tail) push(x); continue; }
      const ps = /^(.+?)(?:'s|’s)$/i.exec(t);
      const nu = /^(-?\d+(?:\.\d+)?)(%|°|º|px|Å|å|deg)$/i.exec(t);
      if (ps && !/^[#/:@~]/.test(t)) { push(ps[1]); push("'s"); }
      else if (nu) { push(nu[1]); push(nu[2] === 'º' ? '°' : nu[2]); }
      else push(t);
      for (const x of tail) push(x);
    }
    return out;
  }
  const matchAt = (T, i, words) => words.every((w, k) => T[i + k] && !T[i + k].q && T[i + k].w === w);
  // the longest entry of a table [[words], value, ...] at token i
  function longest(T, i, table) {
    let best = null;
    for (const e of table) if (matchAt(T, i, e[0]) && (!best || e[0].length > best[0].length)) best = e;
    return best;
  }
  const isNum = t => !!t && !t.q && /^[-+]?\d*\.?\d+$/.test(t.w);
  const hexOf = s => (/^#(?=[0-9a-f]*[a-f])[0-9a-f]{3}$|^#[0-9a-f]{6}$/i.test(s) ? s.toLowerCase() : null);
  const prec = t => !!t && !t.q && /^[#/:@~]/.test(t.o) && !hexOf(t.o);
  const studioTok = t => (t && !t.q ? /^([A-Za-z0-9]{1,4}):(-?\d+[A-Za-z]?(?:-{1,2}\d+[A-Za-z]?)?|[A-Za-z][A-Za-z0-9]{0,3})(?:[@:]([A-Za-z0-9'*]{1,4}))?$/.exec(t.o) : null);
  const atomName = t => !!t && !t.q && /^[A-Z][A-Z0-9']{0,3}$/.test(t.o) && !RESERVED.has(t.w);

  // ------------------------------------------------------------------ the scene
  const objsOf = (info, type) => ((info && info.objects) || []).map((o, k) => (o.type === type ? k : -1)).filter(k => k >= 0);
  const hasKind = (info, kw) => !info || !info.kinds || !own(KWKIND, kw) || (info.kinds.has ? info.kinds.has(KWKIND[kw]) : true);

  // ------------------------------------------------------------------ what: chains, residues, models, groups
  class Refusal extends Error {}
  const refuse = m => { throw new Refusal(m); };
  // a unit at token i: {b: {obj, chains, res, atom, kw, raw, maps}, n, read} or null
  function unitAt(T, i, info) {
    const t = T[i]; if (!t || t.q) return null;
    if (prec(t)) {
      try { CMDM().parseSpec(t.o); } catch (e) { refuse(e.message); }
      return {b: {raw: t.o}, n: 1};
    }
    const st = studioTok(t);
    if (st) {
      let atom = st[3] || null, n = 1;
      if (!atom && atomName(T[i + 1]) && !studioTok(T[i + 1])) { atom = T[i + 1].o; n = 2; }
      return {b: {chains: [st[1]], res: [st[2].replace(/--/, '-')], atom}, n};
    }
    const w = t.w;
    if (w === 'chain' || w === 'chains' || w === 'subunit' || w === 'subunits') {
      const ids = []; let j = i + 1;
      // an id: upper case or digits (A, B2), or a word the grammar has no use for (chain x)
      const idOk = (x, first) => !!x && !x.q && /^[A-Za-z0-9]{1,4}$/.test(x.o) && (/^[A-Z0-9]+$/.test(x.o) && (first || !AND.has(x.w)) ||
        (!RESERVED.has(x.w) && !longest(T, T.indexOf(x), KW) && (first || !isColourWord(x, info))));
      if (!idOk(T[j], true)) refuse(`'${t.o}': which one? (chain A, chains A and B)`);
      ids.push(T[j].o); j++;
      while (T[j] && AND.has(T[j].w) && idOk(T[j + 1])) { ids.push(T[j + 1].o); j += 2; }
      return {b: {chains: ids}, n: j - i};
    }
    if (w === 'residue' || w === 'residues' || w === 'res' || w === 'resid' || (own(AMINO, w) && isNum(T[i + 1]))) {
      const res = []; let j = i + 1;
      const item = () => {
        const x = T[j]; if (!x || x.q) return false;
        let r = /^(-?\d+[A-Za-z]?)(?:[-–](-?\d+[A-Za-z]?))?$/.exec(x.o);
        if (r) {
          j++;
          if (!r[2] && T[j] && ['to', 'through', 'thru', 'until', '-', '–'].includes(T[j].w) && T[j + 1] && /^-?\d+[A-Za-z]?$/.test(T[j + 1].o)) { res.push(`${r[1]}-${T[j + 1].o}`); j += 2; }
          else res.push(r[2] ? `${r[1]}-${r[2]}` : r[1]);
          return true;
        }
        if (/^[A-Z][A-Z0-9]{0,3}$/.test(x.o) && !RESERVED.has(x.w) && w !== 'res') { res.push(x.o); j++; return true; }
        return false;
      };
      if (!item()) {
        if (own(AMINO, w)) return null;
        return {b: {bare: true}, n: 1};                 // 'residues' alone: of whatever follows (residues of chain A)
      }
      while (T[j] && AND.has(T[j].w) && T[j + 1] && /^-?\d/.test(T[j + 1].o)) { j++; item(); }
      return {b: {res}, n: j - i};
    }
    if (/^(ala|arg|asn|asp|cys|glu|gln|gly|his|ile|leu|lys|met|phe|pro|ser|thr|trp|tyr|val)(-?\d+[A-Za-z]?)$/i.test(t.o))
      return {b: {res: [/(-?\d+[A-Za-z]?)$/.exec(t.o)[1]]}, n: 1};
    if (w === 'atom' && atomName(T[i + 1])) return {b: {atom: T[i + 1].o}, n: 2};
    if (['model', 'models', 'map', 'maps', 'structure', 'structures', 'volume'].includes(w)) {
      const isMap = w.startsWith('map') || w === 'volume', nums = []; let j = i + 1;
      const NOTNUM = new Set(['%', 'percent', 'per', 'degrees', 'degree', '°', 'deg', 'pixels', 'px', 'Å', 'sigma', 'σ', 'times']);
      while (T[j] && /^#?\d+$/.test(T[j].o) && !(T[j + 1] && NOTNUM.has(T[j + 1].w))) { nums.push(+T[j].o.replace('#', '') - 1); j++; if (T[j] && AND.has(T[j].w) && T[j + 1] && /^#?\d+$/.test(T[j + 1].o)) j++; }
      const all = objsOf(info, isMap ? 'map' : 'model');
      if (nums.length) {
        if (isMap && info && info.objects) for (const k of nums) if (!info.objects[k] || info.objects[k].type !== 'map') refuse(`#${k + 1} is not a map of the scene${all.length ? ` (the maps: ${all.map(x => '#' + (x + 1)).join(', ')})` : ''}`);
        return {b: {obj: nums, maps: isMap}, n: j - i};
      }
      if (isMap) {
        if (!info || !info.objects) refuse(`'${t.o}': name it by number (map #2)`);
        if (!all.length) refuse('the scene has no map');
        if (all.length > 1 && (w === 'map' || w === 'volume')) refuse(`which map: the scene has ${all.length} (${all.map(x => '#' + (x + 1)).join(', ')}): say map #${all[0] + 1}`);
        return {b: {obj: all, maps: true}, n: 1};
      }
      if (!info || !info.objects) return {b: {kw: 'all'}, n: 1};
      if (!all.length) refuse('the scene has no model');
      return {b: {obj: all, models: true}, n: 1};
    }
    if (w === 'all') {                                       // 'all ligands', 'all chains', 'all residues': the group named
      const nx = T[i + 1];
      if (nx && ['chains', 'residues', 'atoms', 'models', 'things'].includes(nx.w)) return {b: {kw: nx.w === 'models' ? null : 'all', ...(nx.w === 'models' ? unitAt(T, i + 1, info).b : {})}, n: nx.w === 'atoms' ? 1 : 2};
      if (nx && longest(T, i + 1, KW)) { const u = unitAt(T, i + 1, info); return {b: u.b, n: u.n + 1}; }
      return {b: {kw: 'all'}, n: 1};
    }
    const k = longest(T, i, KW);
    if (k) return {b: {kw: k[1]}, n: k[0].length};
    return null;
  }
  // a unit starts at token i (articles skipped)
  const startsUnit = (T, i) => { while (T[i] && (T[i].w === 'the' || T[i].w === 'a')) i++; const t = T[i];
    return !!t && !t.q && (prec(t) || !!studioTok(t) || UNIT.has(t.w) || !!longest(T, i, KW) || t.w === 'all'); };
  const container = (T, i) => { while (T[i] && T[i].w === 'the') i++; const t = T[i];
    return !!t && !t.q && (['chain', 'chains', 'subunit', 'residue', 'residues', 'model', 'models', 'map', 'maps', 'structure', 'volume'].includes(t.w) || (prec(t) && /^[#/]/.test(t.o))); };
  function merge(a, b, read) {
    if (a.raw || b.raw) refuse(`${read}: write it as one specification (#2/A:100-120) or in words (residues 100 to 120 of chain A of model 2)`);
    if (a.kw && a.kw !== 'all' || b.kw && b.kw !== 'all') refuse(`${read}: a group (the ligands, waters ...) does not combine with chains or residues; name residues by name instead (residue ATP of chain A)`);
    const out = Object.assign({}, a);
    for (const f of ['obj', 'chains', 'res', 'atom']) if (b[f] != null) { if (out[f] != null) refuse(`${read}: two ${f === 'obj' ? 'models' : f === 'res' ? 'residue lists' : f}`); out[f] = b[f]; }
    if (b.maps) out.maps = true; if (b.models) out.models = true;
    delete out.bare; delete out.kw;
    return out;
  }
  function specOf(b) {
    if (b.raw) return b.raw;
    if (b.kw && !b.obj && !b.chains && !b.res && !b.atom) return b.kw;
    if (b.bare && !b.obj && !b.chains) return 'all';
    const s = (b.obj ? '#' + b.obj.map(k => k + 1).join(',') : '') + (b.chains ? '/' + b.chains.join(',') : '') + (b.res ? ':' + b.res.join(',') : '') + (b.atom ? '@' + b.atom : '');
    if (!s) return 'all';
    try { CMDM().parseSpec(s); } catch (e) { refuse(e.message); }
    return s;
  }
  function readOf(b) {
    if (b.raw) return b.raw;
    if (b.kw && !b.obj && !b.chains && !b.res) return KWREAD[b.kw];
    const parts = [];
    if (b.atom) parts.push(`atom ${b.atom}`);
    if (b.res) parts.push((b.res.length === 1 && !/\d-/.test(b.res[0]) ? 'residue ' : 'residues ') + b.res.map(r => r.replace(/(\d)-/, '$1 to ')).join(', '));
    if (b.chains) parts.push((b.chains.length > 1 ? 'chains ' : 'chain ') + b.chains.join(', '));
    if (b.obj) parts.push(b.models ? `the model${b.obj.length > 1 ? 's' : ''} (${b.obj.map(k => '#' + (k + 1)).join(', ')})` : b.maps ? `the map${b.obj.length > 1 ? 's' : ''} (${b.obj.map(k => '#' + (k + 1)).join(', ')})` : `model ${b.obj.map(k => '#' + (k + 1)).join(', ')}`);
    return parts.join(' of ') || 'everything';
  }
  // what at token i: units joined by and / , / or, each with its qualifiers (of chain A, in model 2) -> {parts, n, read}
  function atomsAt(T, i, info) {
    const parts = []; let j = i;
    for (;;) {
      let k = j; while (T[k] && (T[k].w === 'the' || T[k].w === 'a')) k++;
      if (parts.length && !startsUnit(T, k)) break;
      const u = unitAt(T, k, info); if (!u) break;
      let b = u.b; j = k + u.n;
      // qualifiers: of / in / on / from + a chain or model; or a unit of another kind right after (chain A residues 5 to 9)
      for (;;) {
        if (T[j] && ['of', 'in', 'on', 'from'].includes(T[j].w) && container(T, j + 1)) {
          let k2 = j + 1; while (T[k2].w === 'the') k2++;
          const v = unitAt(T, k2, info); if (!v) break;
          b = merge(b, v.b, T.slice(i, k2 + v.n).map(x => x.o).join(' ')); j = k2 + v.n; continue;
        }
        if (T[j] && !b.raw && !b.kw && startsUnit(T, j) && !AND.has(T[j].w)) {
          const v = unitAt(T, j, info);
          if (v && !v.b.kw && !v.b.raw && !['obj', 'chains', 'res', 'atom'].some(f => b[f] != null && v.b[f] != null)) { b = merge(b, v.b, T.slice(i, j + v.n).map(x => x.o).join(' ')); j += v.n; continue; }
        }
        break;
      }
      if (T[j] && T[j].w === "'s") j++;
      parts.push({spec: specOf(b), read: readOf(b), b});
      if (T[j] && AND.has(T[j].w) && startsUnit(T, j + 1)) { j++; continue; }
      break;
    }
    return parts.length ? {parts, n: j - i, read: parts.map(p => p.read).join(' and ')} : null;
  }

  function isColourWord(t, info) { return !!t && !t.q && !!colourAt([t], 0, info); }
  // a colour at token i: '#ff8800', 'orange', 'light blue' -> {name, n}
  function colourAt(T, i, info) {
    const t = T[i]; if (!t || t.q) return null;
    const C = CMDM(), cx = info && info.colour ? {colour: info.colour} : null;
    if (hexOf(t.o)) return {name: hexOf(t.o), n: 1};
    if (COLWORD.has(t.w) && T[i + 1] && !T[i + 1].q && C.colourOf(t.w + T[i + 1].w, cx) && !C.colourOf(t.w, cx)) return {name: t.w + T[i + 1].w, n: 2};
    if (COLWORD.has(t.w) && T[i + 1] && !T[i + 1].q && ['gray', 'grey'].includes(T[i + 1].w) && C.colourOf(t.w + 'gray', cx)) return {name: t.w + 'gray', n: 2};
    if (/^[a-z]+$/.test(t.w) && t.w.length > 2 && !FILL.has(t.w) && !UNIT.has(t.w) && !AND.has(t.w) && C.colourOf(t.w, cx)) return {name: t.w, n: 1};
    return null;
  }

  // ------------------------------------------------------------------ the phrases of a clause
  // each: {k: kind, ...values, read}; verb: the clause's kind (some phrases only mean something to some verbs)
  function scan(T, verb, info) {
    const out = [];
    try { return scan1(T, verb, info, out); }
    catch (e) { if (e instanceof Refusal) e.partial = out.map(p => p.read).filter(Boolean).join(' '); throw e; }
  }
  function scan1(T, verb, info, out) {
    let i = 0;
    const add = (p, n) => { out.push(p); i += n; };
    while (i < T.length) {
      const t = T[i], w = t.w, nx = T[i + 1];
      let e;
      if (t.q) { add({k: 'text', text: t.o, read: `"${t.o}"`}, 1); continue; }
      // lights: light 2, the key light; where a light goes (up, to the left); how bright
      if ((w === 'light' || w === 'lamp') && nx && /^\d+$/.test(nx.w)) { add({k: 'lightref', n: +nx.w, read: `light ${nx.w}`}, 2); continue; }
      if (w === 'key' && nx && ['light', 'lamp'].includes(nx.w)) { add({k: 'keylight', read: 'the key light'}, 2); continue; }
      if (verb === 'move' && own(WAYS, w)) { add({k: 'way', way: w, v: WAYS[w], read: w}, 1); continue; }
      if (verb === 'move' && ['along', 'on'].includes(w) && nx && /^([xyz])(?:-axis)?$/.test(nx.w)) { let n = 2; if (T[i + 2] && T[i + 2].w === 'axis') n++; add({k: 'axis', axis: nx.w[0], read: `along ${nx.w[0]}`}, n); continue; }
      if (['brighter', 'stronger', 'dimmer', 'weaker', 'darker', 'fainter'].includes(w)) { add({k: 'bright', f: ['brighter', 'stronger'].includes(w) ? 1.5 : 1 / 1.5, read: w}, 1); continue; }
      if (['intensity', 'brightness', 'strength'].includes(w) && (isNum(nx) || (nx && nx.w === 'to' && isNum(T[i + 2])))) { const n = nx.w === 'to' ? 3 : 2; add({k: 'intensity', n: +T[i + n - 1].w, read: `intensity ${T[i + n - 1].w}`}, n); continue; }
      if ((verb === 'view' || verb === 'show') && (e = sideAt(T, i))) { add(e.p, e.n); continue; }
      if ((verb === 'turn' || verb === 'rotate') && matchAt(T, i, ['upside', 'down'])) { add({k: 'upside', read: 'upside down'}, 2); continue; }

      if (AND.has(w)) { add({k: 'and', read: ''}, 1); continue; }
      if (w === 'only' || w === 'alone') { add({k: 'only', read: 'only'}, 1); continue; }
      if ((verb === 'save' || (verb === 'use' && out.some(p => p.k === 'theme'))) && ['as', 'called', 'named', 'to'].includes(w) && nx && !nx.q && !FILL.has(nx.w) && !longest(T, i + 1, [[['a']], [['high']]])) { add({k: 'name', name: nx.o, read: `as ${nx.o}`}, 2); continue; }
      if ((verb === 'save' || verb === 'name') && /\.(png|json)$/i.test(t.o)) { add({k: 'name', name: t.o, read: t.o}, 1); continue; }
      if (verb === 'name' && out.some(p => p.k === 'atoms') && !FILL.has(w) && /^[\w.-]{1,40}$/.test(t.o)) { add({k: 'name', name: t.o, read: `as ${t.o}`}, 1); continue; }
      if (w === 'off' || ((w === 'on' || w === 'true' || w === 'false') && ['turn', 'switch', 'make', 'add'].includes(verb) && !startsUnit(T, i + 1))) { add({k: 'onoff', on: ONOFF[w], read: w}, 1); continue; }
      // within d of (select residues within 5 Å of the ligand)
      if (verb === 'select' && (['residues', 'atoms', 'everything', 'anything', 'all'].includes(w) && nx && ['within', 'near', 'around'].includes(nx.w) || ['within', 'near', 'around'].includes(w))) {
        let j = i + (['within', 'near', 'around'].includes(w) ? 1 : 2), d = null;
        if (T[j] && T[j].w === 'close' && T[j + 1] && T[j + 1].w === 'to') j += 2;
        if (isNum(T[j])) { d = +T[j].w; j++; if (T[j] && ['Å', 'a', 'ang'].includes(T[j].w)) j++; }
        add({k: 'within', d: d ?? 5, read: `within ${d ?? 5} Å${d == null ? ' (the default)' : ''} of`}, j - i); continue;
      }
      if (verb === 'select' && (e = valueAt(T, i))) { add(e.p, e.n); continue; }
      if ((e = longest(T, i, EXCEPT))) {
        const a = atomsAt(T, i + e[0].length, info);
        if (!a) refuse(`'${e[0].join(' ')}' what? (hide everything except chain A)`);
        add({k: 'except', parts: a.parts, read: `except ${a.read}`}, e[0].length + a.n); continue;
      }
      // by distance from / to <atoms> (bydistance), from the centre (bydepth)
      if (w === 'by' && nx && nx.w === 'distance') {
        let j = i + 2; if (T[j] && ['from', 'to'].includes(T[j].w)) j++;
        let c = j; if (T[c] && T[c].w === 'the') c++;
        if (T[c] && ['center', 'centre', 'middle', 'core'].includes(T[c].w)) { add({k: 'scheme', scheme: 'bydepth', read: 'by distance from the centre'}, c + 1 - i); continue; }
        const a = atomsAt(T, j, info);
        if (!a || a.parts.length !== 1) refuse("by distance from what? (color everything by distance from the ligand)");
        add({k: 'scheme', scheme: 'bydistance', from: a.parts[0].spec, read: `by distance from ${a.read}`}, j - i + a.n); continue;
      }
      if (w === 'by' && nx && (e = longest(T, i + 1, SCHEMES))) {
        let n = 1 + e[0].length; if (T[i + 1].w === 'the') n++;
        add({k: 'scheme', scheme: e[1], read: 'by ' + e[0].join(' ')}, n); continue;
      }
      if (w === 'by' && nx && nx.w === 'the' && (e = longest(T, i + 2, SCHEMES))) { add({k: 'scheme', scheme: e[1], read: 'by ' + e[0].join(' ')}, 2 + e[0].length); continue; }
      if ((e = longest(T, i, ELTABLE))) { add({k: 'eltable', t: e[1], read: `the ${e[1]} element colours`}, e[0].length); continue; }
      if (['carbons', 'carbon'].includes(w)) { add({k: 'carbons', read: 'carbons'}, 1); continue; }
      // like / the same as <atoms>: its colour (color chain A like chain B)
      if (['color', 'make', 'fade'].includes(verb) && (w === 'like' || matchAt(T, i, ['the', 'same', 'as']) || matchAt(T, i, ['same', 'as']))) {
        const n = w === 'like' ? 1 : w === 'the' ? 3 : 2, a = atomsAt(T, i + n, info);
        if (!a || a.parts.length !== 1) refuse("like what? (color chain A like chain B)");
        add({k: 'like', spec: a.parts[0].spec, read: `like ${a.read}`}, n + a.n); continue;
      }
      if (['theme', 'themes'].includes(w) || matchAt(T, i, ['color', 'theme'])) { add({k: 'theme', read: 'the colour theme'}, w === 'color' ? 2 : 1); continue; }
      // near / within d of (show waters near the ligand)
      if (verb === 'show' && ['within', 'near', 'around'].includes(w)) {
        let j = i + 1, d = null;
        if (T[j] && T[j].w === 'close' && T[j + 1] && T[j + 1].w === 'to') j += 2;
        if (isNum(T[j])) { d = +T[j].w; j++; if (T[j] && ['Å', 'a', 'ang'].includes(T[j].w)) j++; }
        add({k: 'within', d: d ?? 5, read: `within ${d ?? 5} Å of`}, j - i); continue;
      }
      if (/^by(chain|polymer|hetero|element|secondary|hydrophobicity|bfactor|entity|coulombic|conservation|restype|resname|contact|burial|depth|clustal)$/.test(w)) { add({k: 'scheme', scheme: w === 'byentity' ? 'bypolymer' : w === 'bybfactor' ? 'bfactor' : w, read: w}, 1); continue; }
      // a number and what it counts
      if (isNum(t)) {
        const x = +t.w, u = nx && !nx.q ? nx.w : '';
        if (['%', 'percent'].includes(u) || (u === 'per' && T[i + 2] && T[i + 2].w === 'cent')) {
          let n = u === 'per' ? 3 : 2; if (T[i + n] && ['transparent', 'transparency', 'see-through', 'translucent'].includes(T[i + n].w)) n++;
          add({k: 'percent', n: x, read: `${x}%`}, n); continue;
        }
        if (['degrees', 'degree', 'deg', '°'].includes(u)) { add({k: 'degrees', n: x, read: `${x}°`}, 2); continue; }
        if (['pixels', 'pixel', 'px'].includes(u)) { let n = 2; if (T[i + 2] && ['wide', 'across'].includes(T[i + 2].w)) n++; add({k: 'width', n: x, read: `${x} pixels wide`}, n); continue; }
        if (['sigma', 'σ', 'rmsd', 'rms', 'sd'].includes(u)) { add({k: 'sigma', n: x, read: `${x} σ`}, 2); continue; }
        if (u === 'Å' || (u === 'a' && verb === 'clip')) { let n = 2; if (T[i + 2] && ['thick', 'wide'].includes(T[i + 2].w)) n++; add({k: 'dist', n: x, read: `${x} Å`}, n); continue; }
        if (u === 'by' && isNum(T[i + 2])) { let n = 3; if (T[i + 3] && ['pixels', 'px'].includes(T[i + 3].w)) n++; add({k: 'size', w: x, h: +T[i + 2].w, read: `${x} × ${T[i + 2].w} pixels`}, n); continue; }
        if (['times', 'residues', 'residue'].includes(u)) { add({k: 'number', n: x, read: `${x} ${u}`}, 2); continue; }
        add({k: 'number', n: x, read: String(x)}, 1); continue;
      }
      if (['width', 'wide'].includes(w) && isNum(nx)) { add({k: 'width', n: +nx.w, read: `${nx.w} pixels wide`}, 2); continue; }
      if (['height', 'high', 'tall'].includes(w) && isNum(nx)) { add({k: 'height', n: +nx.w, read: `${nx.w} pixels high`}, 2); continue; }
      if (['level', 'threshold', 'contour'].includes(w) && verb !== 'contour') { add({k: 'level', read: w}, 1); continue; }
      if (matchAt(T, i, ['transparent', 'background'])) { add({k: 'tbg', read: 'a transparent background'}, 2); continue; }
      if (['transparent', 'see-through', 'translucent', 'transparency'].includes(w)) { add({k: 'percent', n: 50, read: `${w} (50%)`}, 1); continue; }
      if (w === 'opaque') { add({k: 'percent', n: 0, read: 'opaque'}, 1); continue; }
      if ((w === 'high' || w === 'higher') && nx && ['resolution', 'res', 'quality'].includes(nx.w) && verb === 'save') { add({k: 'hires', read: 'high resolution'}, 2); continue; }
      if (['high-resolution', 'hi-res', 'highres'].includes(w)) { add({k: 'hires', read: 'high resolution'}, 1); continue; }
      if (own(QUALITY, w) && nx && nx.w === 'quality') { add({k: 'quality', q: QUALITY[w], read: `${w} quality`}, 2); continue; }
      if (verb === 'turn' || verb === 'rotate') {
        let j = i; if (['around', 'about', 'along', 'on', 'in'].includes(T[j].w)) j++; if (T[j] && T[j].w === 'the') j++;
        const ax = T[j] && /^([xyz])(?:-axis)?$/.exec(T[j].w);
        if (ax) { j++; if (T[j] && T[j].w === 'axis') j++; add({k: 'axis', axis: ax[1], read: `about ${ax[1]}`}, j - i); continue; }
      }
      if (verb === 'view' && ['out', 'in', 'fit', 'reset'].includes(w)) { add({k: 'dir', dir: w, read: w}, 1); continue; }
      if (verb === 'reset' && w === 'view') { add({k: 'dir', dir: 'reset', read: 'the view'}, 1); continue; }   // (reset the view)
      if (['background', 'bg', 'backdrop', 'backgroundcolor', 'bgcolor'].includes(w)) { let n = 1; if (nx && nx.w === 'color') n++; add({k: 'bg', read: 'the background'}, n); continue; }
      if (['image', 'picture', 'figure', 'png', 'screenshot', 'snapshot'].includes(w) && !(w === 'figure' && nx && LIGHTNOUN.has(nx.w))) { add({k: 'image', read: 'the image'}, 1); continue; }
      if (w === 'scene' && (verb === 'save')) { add({k: 'scene', read: 'the scene'}, 1); continue; }
      if (['labels', 'label'].includes(w) && verb !== 'label') { add({k: 'labels', read: 'the labels'}, 1); continue; }
      if (['distances', 'distance', 'measurements', 'measurement'].includes(w)) { add({k: 'distances', read: 'the distance'}, 1); continue; }
      if (['angle', 'dihedral', 'angles', 'dihedrals'].includes(w)) {
        // (web/studioannot.js measure angle / dihedral: of atoms here; between axes and planes by their names, measure angle fab her2)
        const C = CMDM(), kind = w.replace(/s$/, '');
        if (C && Object.hasOwn(C.COMMANDS, 'measure')) {
          if (verb === 'measure') { add({k: 'mkind', kind, read: `the ${kind}`}, 1); continue; }
          refuse(`${kind}s: measure the ${kind} of ${kind === 'angle' ? 'A:10 CA, A:11 CA and A:12 CA' : 'A:10 N, A:10 CA, A:10 C and A:11 N'} (between axes or planes: measure angle fab her2)`);
        }
        refuse(`${w}s are not measured here yet: measure the distance from A:161 NZ to B:22 OD1`);
      }
      if (verb === 'make' && ['helix', 'strand', 'sheet', 'coil', 'loop'].includes(w)) { add({k: 'sstype', t: w === 'sheet' ? 'strand' : w === 'loop' ? 'coil' : w, read: `a ${w}`}, 1); continue; }
      if (['helices', 'helix'].includes(w)) { add({k: 'helices', read: 'helices'}, 1); continue; }
      if (verb === 'add' && ['sun', 'point', 'spot', 'area'].includes(w) && nx && ['light', 'lamp'].includes(nx.w)) { add({k: 'light', kind: w, read: `a ${w} light`}, 2); continue; }
      if (COLWORD.has(w) && (e = colourAt(T, i, info)) && e.n === 2) { add({k: 'colour', name: e.name, read: e.name}, 2); continue; }
      if ((e = longest(T, i, LIGHTING)) && (!e[2] || (T[i + e[0].length] && LIGHTNOUN.has(T[i + e[0].length].w)) || (i > 0 && LIGHTNOUN.has(T[i - 1].w)))) {
        let n = e[0].length; if (T[i + n] && LIGHTNOUN.has(T[i + n].w)) n++;
        add({k: 'lighting', mode: e[1], read: `${e[1]} lighting`}, n); continue;
      }
      if (LIGHTNOUN.has(w)) { add({k: 'lightnoun', read: 'the lighting'}, 1); continue; }
      if ((e = longest(T, i, PALETTES)) || (w === 'studio' && nx && PALNOUN.has(nx.w) && (e = [['studio'], 'studio']))) {
        let n = e[0].length; if (T[i + n] && PALNOUN.has(T[i + n].w)) n++;
        add({k: 'palette', name: e[1], read: `the ${e[1]} palette`}, n); continue;
      }
      if (w === 'palette') { add({k: 'palnoun', read: 'the palette'}, 1); continue; }
      if ((e = longest(T, i, FEATURES))) { add({k: 'feature', on: e[1], off: e[2], read: e[0].join(' ')}, e[0].length); continue; }
      if (verb !== 'turn' || !['around', 'about'].includes(w)) {
        const a = atomsAt(T, i, info);
        if (a) { add({k: 'atoms', parts: a.parts, read: a.read}, a.n); continue; }
      }
      if ((e = longest(T, i, REPS))) { add({k: 'rep', rep: e[1], read: 'as ' + REPREAD[e[1]]}, e[0].length); continue; }
      if ((e = colourAt(T, i, info))) { add({k: 'colour', name: e.name, read: e.name}, e.n); continue; }
      if (w === 'camera' || w === 'projection') { add({k: 'camnoun', read: w}, 1); continue; }
      if (w === 'quality' && nx && own(QUALITY, nx.w)) { add({k: 'quality', q: QUALITY[nx.w], read: `${nx.w} quality`}, 2); continue; }
      if (FILL.has(w) && !(t.o === 'A') && PREP.has(w) && (i === T.length - 1 || (T.slice(i + 1).every(x => FILL.has(x.w) && x.o !== 'A')))) refuse(`'${t.o}' what? (the sentence stops there)`);
      if ((FILL.has(w) && t.o !== 'A') || w === "'s" || (PRONOUN.has(w) && ['turn', 'rotate', 'view', 'undo', 'redo', 'raytrace', 'render'].includes(verb))) { i++; continue; }
      if (['last', 'change', 'command', 'step'].includes(w) && (verb === 'undo' || verb === 'redo')) { i++; continue; }
      const e2 = new Refusal(`'${t.o}' is not understood here`); e2.unknown = true; throw e2;
    }
    return out;
  }
  // where a light moves on the screen (x right, y up, z toward you)
  const WAYS = {up: [0, 1, 0], upward: [0, 1, 0], upwards: [0, 1, 0], higher: [0, 1, 0], down: [0, -1, 0], downward: [0, -1, 0], lower: [0, -1, 0],
    left: [-1, 0, 0], right: [1, 0, 0], forward: [0, 0, 1], forwards: [0, 0, 1], closer: [0, 0, 1], nearer: [0, 0, 1], toward: [0, 0, 1],
    back: [0, 0, -1], backward: [0, 0, -1], backwards: [0, 0, -1], away: [0, 0, -1], farther: [0, 0, -1], further: [0, 0, -1], behind: [0, 0, -1],
    front: [0, 0, 1], top: [0, 1, 0], bottom: [0, -1, 0]};
  // the key light's place for a way (lighting azimuth / elevation)
  const KEYWAY = {left: 'azimuth -60', right: 'azimuth 60', up: 'elevation 70', upward: 'elevation 70', upwards: 'elevation 70', higher: 'elevation 70',
    top: 'elevation 70', down: 'elevation 15', downward: 'elevation 15', lower: 'elevation 15', bottom: 'elevation 15', front: 'azimuth 0',
    forward: 'azimuth 0', forwards: 'azimuth 0', closer: 'azimuth 0', back: 'azimuth 180', behind: 'azimuth 180', backward: 'azimuth 180',
    backwards: 'azimuth 180', away: 'azimuth 180'};
  // a standard view: (from) (the) top | above | ... (view | side)
  const SIDEW = {top: 'top', above: 'top', bottom: 'bottom', below: 'bottom', underneath: 'bottom', front: 'front', back: 'back', behind: 'back',
    rear: 'back', left: 'left', right: 'right'};
  function sideAt(T, i) {
    let j = i; if (T[j] && T[j].w === 'from') j++; if (T[j] && T[j].w === 'the') j++;
    const t = T[j]; if (!t || t.q || !own(SIDEW, t.w)) return null;
    j++; if (T[j] && ['view', 'side'].includes(T[j].w)) j++;
    return {p: {k: 'side', side: SIDEW[t.w], read: `from the ${SIDEW[t.w]}`}, n: j - i};
  }
  // select by a value: (residues) with / whose (a) b-factor above 60 -> {p, n}
  function valueAt(T, i) {
    let j = i;
    if (T[j] && ['residues', 'atoms'].includes(T[j].w)) j++;
    if (T[j] && ['with', 'whose', 'where', 'having'].includes(T[j].w)) j++; else if (j === i) return null;
    if (T[j] && ['a', 'an', 'the'].includes(T[j].w)) j++;
    const F = [[['b', 'factor'], 'bfactor'], [['b-factor'], 'bfactor'], [['bfactor'], 'bfactor'], [['b-factors'], 'bfactor'], [['q', 'score'], 'q'],
      [['q-score'], 'q'], [['q'], 'q'], [['cc'], 'cc'], [['hydrophobicity'], 'hydrophobicity'], [['charge'], 'charge']];
    const f = longest(T, j, F); if (!f) return null;
    j += f[0].length; if (T[j] && ['is', 'of'].includes(T[j].w)) j++;
    const OPS = [[['greater', 'than'], '>'], [['more', 'than'], '>'], [['higher', 'than'], '>'], [['above'], '>'], [['over'], '>'], [['>'], '>'],
      [['less', 'than'], '<'], [['lower', 'than'], '<'], [['below'], '<'], [['under'], '<'], [['<'], '<'], [['at', 'least'], '>='], [['>='], '>='],
      [['at', 'most'], '<='], [['<='], '<='], [['equal', 'to'], '='], [['='], '=']];
    const o = longest(T, j, OPS); if (!o) return null;
    j += o[0].length;
    if (!isNum(T[j])) return null;
    return {p: {k: 'value', field: f[1], op: o[1], n: +T[j].w, read: `${f[0].join(' ')} ${o[1]} ${T[j].w}`}, n: j + 1 - i};
  }

  // ------------------------------------------------------------------ verbs -> precise commands
  const PRECISE_SCHEME = s => s;
  const allSpec = p => p.spec === 'all';
  const whole = p => p.spec === 'all' || /^#[\d,]+$/.test(p.spec);
  const chainOnly = p => !!p.b && !!p.b.chains && !p.b.res && !p.b.atom && !p.b.raw;
  const isMapPart = (p, info) => !!p.b && !!p.b.obj && !p.b.chains && !p.b.res && (p.b.maps || (info && info.objects && p.b.obj.every(k => (info.objects[k] || {}).type === 'map')));
  // the parts named ('residues' alone beside another part: that part - select residues of the ligand)
  const parts = (L, k = 'atoms') => { const x = L.filter(p => p.k === k).flatMap(p => p.parts), nb = x.filter(p => !(p.b && p.b.bare && !p.b.obj && !p.b.chains));
    return nb.length ? nb : x; };
  const one = (L, k) => { const x = L.filter(p => p.k === k); if (x.length > 1) refuse(`two ${k === 'colour' ? 'colours' : k + 's'} (${x.map(p => p.read).join(', ')}): one at a time, or join two parts with and (color chain A red and chain B blue)`); return x[0] || null; };
  const has = (L, ...k) => L.some(p => k.includes(p.k));
  const notAllowed = (L, allowed, verb) => { const x = L.find(p => !allowed.includes(p.k) && p.k !== 'and'); if (x) refuse(`'${x.read}' does not go with ${verb}`); };
  const q = s => (/\s/.test(s) ? `"${s.replace(/"/g, "'")}"` : s);
  // groups: what + a value (show the ligand as sticks and chain A as cartoon); a new group after 'and'
  function groups(L, valueKinds) {
    const out = []; let g = null, joined = true;
    for (const p of L) {
      if (p.k === 'and') { joined = true; continue; }
      const isV = valueKinds.includes(p.k);
      if (p.k !== 'atoms' && !isV) continue;
      if (!g || (isV ? g.v : g.atoms) || (g.v && g.atoms)) {
        if (g && !joined && (g.v && g.atoms)) refuse(`'${p.read}': join a second part with and (color chain A red and chain B blue)`);
        if (g && (isV ? g.v : g.atoms) && !(g.v && g.atoms)) {
          if (isV) refuse(`two ways for ${g.atoms ? g.atoms.map(x => x.read).join(' and ') : 'it'}: ${g.v.read} and ${p.read} - one at a time`);
          refuse(`'${p.read}': join it with and`);
        }
        g = {atoms: null, v: null}; out.push(g);
      }
      if (isV) g.v = p; else g.atoms = p.parts;
      joined = false;
    }
    if (out.length > 1) for (const x of out) if (!x.atoms) refuse(`'${x.v.read}' of what? (one way at a time: show the ligand as sticks and chain A as cartoon)`);
    return out;
  }
  // what a group acts on: 'everything except X' -> ~X; nothing named -> everything
  const targets = (atoms, ex, dflt) => (ex && (!atoms || atoms.every(allSpec)) ? [ex] : atoms || dflt);
  const exceptSpec = (L, main) => {
    const ex = L.filter(p => p.k === 'except'); if (!ex.length) return null;
    if (ex.length > 1 || ex[0].parts.length > 1) refuse('except one thing (except chain A, except chains A and B)');
    if (main && main.length && !(main.length === 1 && allSpec(main[0]))) refuse(`except: of everything only (hide everything except ${ex[0].parts[0].read})`);
    const s = ex[0].parts[0].spec; if (s.startsWith('~')) refuse('except: not of a ~ specification');
    return {spec: '~' + s, read: 'everything except ' + ex[0].parts[0].read, b: null};
  };
  // a feature on or off (turn shadows on, enable outlines)
  function toggles(L, on, verb) {
    const F = L.filter(p => p.k === 'feature'), oo = L.filter(p => p.k === 'onoff');
    if (oo.length > 1) refuse('on or off: once');
    const v = oo.length ? oo[0].on : on;
    if (v == null) refuse(`${F.map(f => f.read).join(' and ')}: on or off? (${verb} ${F[0].read} on)`);
    return F.map(f => (v ? f.on : f.off));
  }
  function showOne(p, rep, info) {
    const s = p.spec, all = allSpec(p);
    if (!rep) return all ? 'show' : chainOnly(p) ? `show ${s} cartoons` : `show ${s}`;
    switch (rep.rep) {
      case 'cartoon': return all ? 'show cartoons' : `show ${s} cartoons`;
      case 'atoms': return all ? 'show atoms' : `show ${s} atoms`;
      case 'stick': case 'ball': case 'sphere': return all ? `style ${rep.rep}` : `style ${s} ${rep.rep}`;
      case 'snfg': return `style ${all ? 'glycans' : s} snfg`;
      case 'surface': return all ? 'surface' : `surface ${s}`;
      case 'mesh': if (!isMapPart(p, info)) refuse(`mesh: maps are drawn as a mesh (show the map as mesh), not ${p.read}`); return `volume ${s} style mesh`;
      case 'tube': if (!all && !whole(p)) refuse('tubes: the helices of whole models (show helices as tubes)'); return all ? 'cartoon style helix tube' : `cartoon style ${s} helix tube`;
    }
    return null;
  }
  function mapLevel(p, v) { return v.k === 'sigma' ? `volume ${p.spec} sdLevel ${v.n}` : `volume ${p.spec} level ${v.n}`; }
  function mapsOrRefuse(ps, info, what) { for (const p of ps) if (!isMapPart(p, info)) refuse(`${what}: for maps (the map, map #2), not ${p.read}`); }
  // a settings sentence (make / set / use / change / turn ... ): whatever it names
  const GLOBAL = new Set(['lighting', 'palette', 'quality', 'feature', 'onoff', 'camnoun', 'lightnoun', 'bg']);
  const LOCAL = new Set(['atoms', 'except', 'scheme', 'percent', 'rep', 'sigma', 'level', 'number', 'helices', 'only', 'sstype']);
  function settings(L, info, verb, opt = {}) {
    const out = [];
    // one kind of thing: the scene's settings (lighting, background ...) or a part's look - not both in one sentence
    const g = L.find(p => GLOBAL.has(p.k)), l = L.find(p => LOCAL.has(p.k) || (p.k === 'colour' && !has(L, 'bg')));
    if (g && l) refuse(`'${g.read}' and '${l.read}': one at a time (separate them with then)`);
    if (has(L, 'bg')) { const x = L.find(p => !['bg', 'colour', 'and', 'percent'].includes(p.k)); if (x) refuse(`'${x.read}' does not go with the background`); }
    if (!g && !has(L, 'atoms', 'except') && L.some(p => ['colour', 'scheme'].includes(p.k) || (p.k === 'rep' && p.rep !== 'surface' && p.rep !== 'tube')))
      refuse(`${verb} what ${L.find(p => ['colour', 'scheme', 'rep'].includes(p.k)).read}? (${verb} chain A red, ${verb} the ligand sticks)`);
    if (has(L, 'lighting')) {
      const m = one(L, 'lighting'), sh = L.filter(p => p.k === 'feature' && /shadows/.test(p.on));
      out.push(`lighting ${m.mode}${sh.length ? ' shadows true' : ''}`);
      L = L.filter(p => !sh.includes(p));
    }
    if (has(L, 'palette')) out.push(`palette ${one(L, 'palette').name}`);
    if (has(L, 'quality')) out.push(`graphics quality ${one(L, 'quality').q}`);
    if (has(L, 'bg')) {
      const c = one(L, 'colour');
      if (has(L, 'percent')) refuse('a transparent background is for the exported image: save the image with a transparent background');
      if (!c) refuse(`the background: which colour? (${verb} the background white)`);
      out.push(`set bgColor ${c.name}`);
      L = L.filter(p => p.k !== 'colour');
    }
    if (has(L, 'feature')) {
      const on = opt.on != null ? opt.on : (verb === 'use' || verb === 'add' || verb === 'show') ? true : null;
      out.push(...toggles(L, on, verb));
    } else if (has(L, 'onoff') && !has(L, 'atoms')) refuse(`on or off: what? (${verb} shadows on, ${verb} ray tracing off)`);
    if (has(L, 'camnoun') && !has(L, 'feature')) refuse('the camera: orthographic or perspective? (use an orthographic camera)');
    const at = parts(L), ex = exceptSpec(L, at), what = ex ? [ex] : at;
    if (has(L, 'percent')) {
      const pc = one(L, 'percent');
      if (!what.length) out.push(`transparency ${pc.n}`);
      for (const p of what) out.push(allSpec(p) ? `transparency ${pc.n}` : `transparency ${p.spec} ${pc.n}`);
    }
    if (has(L, 'sigma') || (has(L, 'level') && has(L, 'number'))) {
      const v = one(L, 'sigma') || one(L, 'number'), ms = what.length ? what : (() => { const m = objsOf(info, 'map'); if (m.length !== 1) refuse(m.length ? 'which map? (the map #2)' : 'the scene has no map'); return [{spec: '#' + (m[0] + 1), b: {obj: m, maps: true}, read: 'the map'}]; })();
      mapsOrRefuse(ms, info, 'a contour level'); for (const p of ms) out.push(mapLevel(p, v));
    }
    if (has(L, 'colour') && !has(L, 'percent')) out.push(...colourCmds(L, info));
    else if (has(L, 'scheme')) out.push(...colourCmds(L, info));
    if (has(L, 'rep')) {
      if (has(L, 'percent')) { if (one(L, 'rep').rep !== 'surface') refuse(`see-through: surfaces and maps (make chain A's surface 50% transparent)`); }
      else for (const g of groups(L, ['rep'])) for (const p of (targets(g.atoms, ex, [{spec: 'all'}]))) out.push(showOne(p, g.v, info));
    }
    if (has(L, 'helices') && !has(L, 'rep')) refuse('helices as what? (show helices as tubes)');
    if (has(L, 'sstype')) {                               // make residues 20 to 30 of chain A a helix: the secondary structure by hand
      if (!at.length || at.some(allSpec)) refuse('which residues? (make residues 20 to 30 of chain A a helix)');
      for (const p of at) out.push(`ss ${p.spec} ${one(L, 'sstype').t}`);
    }
    if (!out.length) {
      if (at.length) refuse(`${at.map(p => p.read).join(' and ')}: ${verb} it how? (a colour, as sticks, 50% transparent)`);
      refuse(`${verb} what? (${verb === 'use' ? 'use soft lighting, use the okabe ito palette' : 'make the background white, make chain A red'})`);
    }
    return out;
  }
  function colourCmds(L, info) {
    if (has(L, 'bg')) return [];
    const out = [], ex = exceptSpec(L, parts(L));
    const surf = L.some(p => p.k === 'rep' && p.rep === 'surface');
    const carbons = has(L, 'carbons');
    for (const g of groups(L, ['colour', 'scheme', 'like'])) {
      if (!g.v) refuse(`${g.atoms.map(p => p.read).join(' and ')}: which colour? (color chain A red, color chain A by hydrophobicity)`);
      const ps = targets(g.atoms, ex, [{spec: 'all', read: 'everything'}]);
      for (const p of ps) {
        const s = p.spec, all = allSpec(p);
        if (g.v.k === 'like') { if (all) refuse('like: colour a part like another (color chain A like chain B)'); out.push(`color ${s} like ${g.v.spec}`); continue; }
        if (carbons) {                                   // (make the ligand's carbons yellow; colour the carbons grey)
          if (g.v.k !== 'colour') refuse('carbons: one colour (color the carbons grey, make the ligand\'s carbons yellow)');
          out.push(all ? `color carbons ${g.v.name}` : `color ${s} carbons ${g.v.name}`); continue;
        }
        if (isMapPart(p, info)) {
          if (g.v.k === 'colour') out.push(`volume ${s} color ${g.v.name}`);
          else if (['localres', 'model', 'bychain'].includes(g.v.scheme)) out.push(`volume ${s} colorBy ${g.v.scheme === 'localres' ? 'localres' : 'model'}`);
          else refuse(`a map: by local resolution or by the model (color the map by local resolution), not ${g.v.read}`);
          continue;
        }
        if (g.v.k === 'colour') { out.push(all ? `color ${g.v.name}` : `color ${s} ${g.v.name}`); continue; }
        const sc = g.v.scheme;
        if (sc === 'rainbow') { out.push(all ? 'color rainbow' : `color ${s} rainbow`); continue; }   // (N to C in each chain)
        if (sc === 'bydistance') { out.push(all ? `color bydistance from ${g.v.from}` : `color ${s} bydistance from ${g.v.from}`); continue; }
        if (sc === 'localres' || sc === 'model') refuse(`${g.v.read}: for maps (color the map ${g.v.read})`);
        if (sc === 'coulombic' && surf) { out.push(all ? 'coulombic' : `coulombic ${s}`); continue; }
        out.push(all ? `color ${PRECISE_SCHEME(sc)}` : `color ${s} ${PRECISE_SCHEME(sc)}`);
      }
    }
    return out;
  }

  // a scene light named by number: its current values from the scene (info.lights)
  function lightOf(L, info) {
    const r = one(L, 'lightref'); if (!r) return null;
    const ls = (info && info.lights) || null;
    if (ls && !ls[r.n - 1]) refuse(`light ${r.n}: the scene has ${ls.length} scene light${ls.length === 1 ? '' : 's'} (add a sun light, light list)`);
    return {n: r.n, light: ls ? ls[r.n - 1] : null};
  }
  function lightCmds(verb, L, info, verbWord) {
    notAllowed(L, ['lightref', 'keylight', 'way', 'dist', 'number', 'axis', 'atoms', 'bright', 'intensity', 'colour', 'onoff'], verbWord);
    if (has(L, 'lightref') && has(L, 'keylight')) refuse('one light at a time (light 1, or the key light)');
    const lr = lightOf(L, info), key = has(L, 'keylight');
    if (has(L, 'atoms') && verb !== 'point') refuse(`${parts(L)[0].read}: point a light at it (point light 1 at the ligand)`);
    if (key) {
      if (has(L, 'bright')) { const k = (info && info.key != null) ? info.key : 1; return [`lighting intensity ${+Math.min(2, Math.max(0, k * one(L, 'bright').f)).toFixed(2)}`]; }
      if (has(L, 'intensity')) return [`lighting intensity ${one(L, 'intensity').n}`];
      const w = one(L, 'way');
      if (w && own(KEYWAY, w.way)) return [`lighting ${KEYWAY[w.way]}`];
      refuse('the key light: move it (move the key light to the left | up), or make it brighter or dimmer');
    }
    const n = lr.n, out = [];
    if (verb === 'move') {
      const d = one(L, 'dist') || one(L, 'number'), w = one(L, 'way'), a = one(L, 'axis'), x = d ? d.n : 10;
      if (w && a) refuse('a way on the screen (up, left ...) or an axis (along x): one');
      if (a) return [`light ${n} move ${['x', 'y', 'z'].map(c => (c === a.axis ? x : 0)).join(',')}`];
      if (!w) refuse(`move light ${n} which way? (move light ${n} up 20 Å, move light ${n} 10 Å along x)`);
      return [`light ${n} move ${w.v.map(c => c * x).join(',')} screen true`];
    }
    if (verb === 'point') {
      const at = parts(L); if (at.length !== 1) refuse(`point light ${n} at what? (point light ${n} at the ligand)`);
      return [`light ${n} at ${at[0].spec}`];
    }
    if (verb === 'clear' || verb === 'remove') return [`light delete ${n}`];
    if (has(L, 'onoff') || verb === 'enable' || verb === 'disable') {
      const on = has(L, 'onoff') ? one(L, 'onoff').on : verb === 'enable';
      out.push(`light ${n} ${on ? 'on' : 'off'}`);
    }
    if (has(L, 'bright')) {
      if (!lr.light) refuse(`light ${n}: how bright is it now? (light ${n} intensity 2)`);
      out.push(`light ${n} intensity ${+Math.min(20, (lr.light.intensity ?? 1) * one(L, 'bright').f).toFixed(2)}`);
    }
    if (has(L, 'intensity')) out.push(`light ${n} intensity ${one(L, 'intensity').n}`);
    if (has(L, 'colour')) out.push(`light ${n} color ${one(L, 'colour').name}`);
    if (!out.length) refuse(`light ${n}: on or off, brighter or dimmer, a colour, move it or point it at something`);
    return out;
  }
  const SINGLE = ['theme', 'eltable', 'carbons', 'like', 'bg', 'lighting', 'palette', 'quality', 'percent', 'degrees', 'axis', 'side', 'upside', 'name', 'width', 'height', 'dist', 'onoff',
    'way', 'lightref', 'keylight', 'within', 'value', 'text', 'only', 'image', 'scene', 'hires', 'tbg', 'bright', 'intensity', 'size'];
  function clauseCommands(verb, L, info, verbWord) {
    for (const k of SINGLE) one(L, k);                   // (twice: refused)
    const at = parts(L);
    if (has(L, 'lightref', 'keylight')) return lightCmds(verb, L, info, verbWord);
    if (verb === 'move' || verb === 'point') refuse(`${verbWord}: a light (${verbWord} light 1 ${verb === 'move' ? 'up 10 Å' : 'at the ligand'}, ${verb} the key light to the left); the view turns with turn`);
    if (has(L, 'side')) { notAllowed(L, ['side'], verbWord); return [`view ${one(L, 'side').side}`]; }
    if (has(L, 'upside')) { notAllowed(L, ['upside', 'atoms'], verbWord); return ['turn z 180']; }
    switch (verb) {
      case 'render': if (!has(L, 'atoms', 'rep')) { notAllowed(L, [], 'render'); return ['raytrace on']; }   // falls through: render X as Y
      // eslint-disable-next-line no-fallthrough
      case 'show': {
        if (has(L, 'feature') && !has(L, 'atoms', 'rep')) return toggles(L, true, verbWord);
        if (has(L, 'labels')) refuse('label what? (label chain A, label residues 100 to 120 of chain A)');
        if (has(L, 'within')) {                          // show waters near the ligand -> waters near ligand within 5
          notAllowed(L, ['atoms', 'within'], verbWord);
          const wi = L.findIndex(p => p.k === 'within'), a = L.slice(0, wi).filter(p => p.k === 'atoms').flatMap(p => p.parts), b = L.slice(wi + 1).filter(p => p.k === 'atoms').flatMap(p => p.parts);
          if (a.length !== 1 || a[0].spec !== 'solvent' || b.length !== 1) refuse('near: the waters near a part (show waters within 4 Å of the ligand); other residues: select residues within 5 Å of the ligand');
          return [`waters near ${b[0].spec} within ${one(L, 'within').d}`];
        }
        notAllowed(L, ['atoms', 'rep', 'only', 'except', 'sigma', 'helices'], verbWord);
        const out = [], ex = exceptSpec(L, at), gs = groups(L, ['rep', 'sigma']);
        if (!gs.length) gs.push({atoms: null, v: null});
        if (has(L, 'only')) {
          if (at.length !== 1 || allSpec(at[0])) refuse('only one thing at a time (show only chain A)');
          out.push(`hide ~${at[0].spec}`);
        }
        for (const g of gs) {
          if (g.v && g.v.k === 'sigma') {
            const ps = g.atoms || objsOf(info, 'map').map(k => ({spec: '#' + (k + 1), b: {obj: [k], maps: true}, read: 'the map'}));
            mapsOrRefuse(ps, info, 'a contour level'); for (const p of ps) out.push(mapLevel(p, g.v)); continue;
          }
          if (has(L, 'helices') && (!g.v || g.v.rep !== 'tube')) refuse('helices as what? (show helices as tubes)');
          for (const p of targets(g.atoms, ex, [{spec: 'all', read: 'everything'}])) out.push(showOne(p, g.v, info));
        }
        return out;
      }
      case 'hide': {
        if (has(L, 'feature') && !has(L, 'atoms', 'rep')) return toggles(L, false, verbWord);
        if (has(L, 'labels') || has(L, 'distances')) return [...(has(L, 'labels') ? ['label delete'] : []), ...(has(L, 'distances') ? ['distance delete'] : [])];
        notAllowed(L, ['atoms', 'rep', 'except'], verbWord);
        const ex = exceptSpec(L, at), out = [];
        for (const g of (groups(L, ['rep']).length ? groups(L, ['rep']) : [{atoms: null, v: null}])) {
          for (const p of targets(g.atoms, ex, [{spec: 'all'}])) {
            const s = p.spec, all = allSpec(p), r = g.v ? g.v.rep : null;
            if (!r) out.push(`hide ${s}`);
            else if (r === 'surface') out.push(all ? 'hide surfaces' : `hide ${s} surfaces`);
            else if (r === 'cartoon') out.push(all ? 'hide cartoons' : `hide ${s} cartoons`);
            else if (['atoms', 'stick', 'ball', 'sphere'].includes(r)) out.push(all ? 'hide atoms' : `hide ${s} atoms`);
            else refuse(`hide ${REPREAD[r]}: hide the surface, the cartoon or the atoms`);
          }
        }
        return out;
      }
      case 'remove': {
        const sel = at.filter(p => p.spec === 'sel'), other = at.filter(p => p.spec !== 'sel');
        if (sel.length && other.length) return other.map(p => `select subtract ${p.spec}`);
        if (has(L, 'feature') && !at.length) return toggles(L, false, verbWord);
        if (has(L, 'labels') || has(L, 'distances')) return clauseCommands('hide', L, info, verbWord);
        if (has(L, 'light')) refuse('lights: light delete N (light list numbers them)');
        return clauseCommands('hide', L, info, verbWord);
      }
      case 'color': {
        if (has(L, 'bg')) return settings(L, info, verbWord);
        if (has(L, 'eltable')) { notAllowed(L, ['eltable'], verbWord); return [`elements table ${one(L, 'eltable').t}`]; }
        notAllowed(L, ['atoms', 'colour', 'scheme', 'except', 'rep', 'carbons', 'like'], verbWord);
        if (L.some(p => p.k === 'rep' && p.rep !== 'surface')) refuse(`colour and style: one at a time (color the ligand red; show the ligand as sticks)`);
        if (!has(L, 'colour', 'scheme', 'like')) refuse(`${at.length ? at.map(p => p.read).join(' and ') : verbWord}: which colour? (color chain A red, color everything by chain)`);
        return colourCmds(L, info);
      }
      case 'make': case 'use':
        if (has(L, 'eltable')) { notAllowed(L, ['eltable'], verbWord); return [`elements table ${one(L, 'eltable').t}`]; }
        if (has(L, 'carbons', 'like')) { notAllowed(L, ['atoms', 'colour', 'carbons', 'like', 'except'], verbWord); return colourCmds(L, info); }
        if (verb === 'use' && has(L, 'theme')) {          // (use the theme figure)
          const nm = L.find(p => p.k === 'name') || null; if (!nm) refuse('which theme? (use the theme called figure)');
          return [`theme apply ${q(nm.name)}`];
        }
        return settings(L, info, verbWord);
      case 'fade': {                                     // fade everything except chain A -> fade /A (the part keeps its colours)
        notAllowed(L, ['atoms', 'except', 'percent', 'onoff'], verbWord);
        if (has(L, 'onoff')) { if (one(L, 'onoff').on) refuse('fade what? (fade everything except chain A)'); return ['fade off']; }
        const ex = L.filter(p => p.k === 'except'), pc = one(L, 'percent'), am = pc ? ` amount ${+(pc.n / 100).toFixed(2)}` : '';
        if (ex.length) { if (ex.length > 1 || ex[0].parts.length > 1) refuse('except one thing (fade everything except chain A)'); return [`fade ${ex[0].parts[0].spec}${am}`]; }
        if (at.length === 1 && !allSpec(at[0])) return [`fade ${at[0].spec.startsWith('~') ? at[0].spec.slice(1) : '~' + at[0].spec}${am}`];   // (fade chain A: everything but A keeps its colours)
        if (!at.length && info && info.selection) return [`fade sel${am}`];
        refuse('fade what? (fade everything except chain A, fade chain B)');
      }
      case 'turn': case 'rotate': {
        if (has(L, 'feature') && verb === 'turn') { notAllowed(L, ['feature', 'onoff', 'lighting'], verbWord); return toggles(L, null, verbWord); }
        if (verb === 'turn' && has(L, 'colour', 'scheme', 'rep', 'percent', 'bg')) return settings(L, info, verbWord);
        notAllowed(L, ['degrees', 'number', 'axis', 'atoms'], verbWord);
        const part = at.find(p => !allSpec(p) && !(p.b && p.b.models));      // (the model / the models: the view)
        if (part) refuse(`turn rotates the view, not ${part.read} (turn 90 degrees around y)`);
        const d = one(L, 'degrees') || one(L, 'number'), a = one(L, 'axis');
        if (has(L, 'onoff')) refuse('turn what on or off? (turn shadows on, turn ray tracing off)');
        return [`turn ${a ? a.axis : 'y'} ${d ? d.n : 90}`];
      }
      case 'switch': case 'enable': case 'disable': {
        if (verb === 'switch' && !has(L, 'feature')) return settings(L, info, verbWord);
        notAllowed(L, ['feature', 'onoff'], verbWord);
        if (!has(L, 'feature')) refuse(`${verbWord} what? (${verbWord} shadows, ${verbWord} ray tracing)`);
        return toggles(L, verb === 'enable' ? true : verb === 'disable' ? false : null, verbWord);
      }
      case 'add': {
        const sel = at.filter(p => p.spec === 'sel'), other = at.filter(p => p.spec !== 'sel');
        if (sel.length && other.length) return other.map(p => `select add ${p.spec}`);
        if (has(L, 'light')) return [`light add ${one(L, 'light').kind}`];
        if (has(L, 'labels')) { if (!at.length) refuse('a label to what? (add a label to residue 161 of chain A)'); return at.map(p => `label ${p.spec}`); }
        return settings(L, info, verbWord, {on: true});
      }
      case 'view': {
        notAllowed(L, ['atoms', 'dir'], verbWord);
        const d = one(L, 'dir');
        if (d && d.dir === 'in') refuse('zoom in: scroll or pinch in the view; zoom to the ligand centres on it');
        if (at.length > 1) refuse(`one thing to centre on (zoom to ${at[0].read}); or select them and zoom to the selection`);
        if (!at.length || allSpec(at[0])) return ['view'];
        return [`view ${at[0].spec}`];
      }
      case 'label': {
        notAllowed(L, ['atoms', 'text', 'colour', 'except'], verbWord);
        const tx = one(L, 'text'), c = one(L, 'colour'), ex = exceptSpec(L, at), ps = targets(at.length ? at : null, ex, []);
        if (!ps.length) refuse('label what? (label residues 396 to 405 of chain A, label the ligand)');
        return ps.map(p => `label ${p.spec}${tx ? ' text ' + q(tx.text) : ''}${c ? ' color ' + c.name : ''}`);
      }
      case 'unlabel': return ['label delete'];
      case 'select': {
        notAllowed(L, ['atoms', 'within', 'except', 'value'], verbWord);
        if (has(L, 'value')) { const v = one(L, 'value'); if (at.length) refuse('select by a value: of all residues (select residues with b-factor above 60)'); return [`select ${v.field} ${v.op} ${v.n}`]; }
        const ex = exceptSpec(L, at), ps = ex ? [ex] : at;
        if (!ps.length) refuse('select what? (select chain A, select residues within 5 Å of the ligand)');
        const out = [`select ${ps[0].spec}`, ...ps.slice(1).map(p => `select add ${p.spec}`)];
        if (has(L, 'within')) {
          const wi = L.findIndex(p => p.k === 'within');
          if (L.slice(0, wi).some(p => p.k === 'atoms')) refuse('within: of what? (select residues within 5 Å of the ligand)');
          out.push(`select within ${one(L, 'within').d}`);
        }
        if (out[0] === 'select all' && out.length === 1) return ['select all'];
        return out;
      }
      case 'deselect': {
        notAllowed(L, ['atoms'], verbWord);
        const ps = at.filter(p => p.spec !== 'sel' && !allSpec(p));
        return ps.length ? ps.map(p => `select subtract ${p.spec}`) : ['select clear'];
      }
      case 'clear': case 'reset': {
        if (verb === 'reset' && !L.length) refuse('reset what? (reset the view, reset the lighting)');
        const out = [];
        // (delete / erase the selection: in the command language that deletes atoms, which the Studio does not do - refused,
        // not read as clearing the selection)
        if (at.some(p => p.spec === 'sel') && ['delete', 'erase'].includes(String(verbWord).toLowerCase()))
          refuse(`the Studio does not delete atoms: hide sel hides them, select clear clears the selection`);
        if (at.some(p => p.spec === 'sel')) out.push('select clear');
        if (has(L, 'labels')) out.push('label delete');
        if (has(L, 'distances')) out.push('distance delete');
        if (has(L, 'feature')) out.push(...toggles(L, false, verbWord));
        if (verb === 'reset' && has(L, 'lightnoun')) out.push('lighting default');
        if (verb === 'reset' && L.some(p => p.k === 'rep' && p.rep === 'cartoon')) out.push('cartoon style reset');
        if (verb === 'reset' && (has(L, 'dir') || L.every(p => p.k === 'and'))) out.push('view');
        const left = at.filter(p => p.spec !== 'sel');
        if (left.length) refuse(`the Studio does not delete atoms: hide ${left[0].read} hides them`);
        if (!out.length) refuse(`${verbWord} what? (clear the selection, delete the labels)`);
        return out;
      }
      case 'invert': if (!at.some(p => p.spec === 'sel')) refuse('invert the selection'); return ['select invert'];
      case 'grow': case 'shrink': {
        if (!at.some(p => p.spec === 'sel')) refuse(`${verbWord} the selection (by 2 residues)`);
        const n = one(L, 'number'); return [`select ${verb} ${n ? n.n : 1}`];
      }
      case 'name': {
        const nm = one(L, 'name'); if (!nm) refuse('name it what? (name the selection site)');
        if (at.length === 1 && at[0].spec === 'sel') return [`select save ${nm.name}`];
        if (at.length === 1) return [`name ${nm.name} ${at[0].spec}`];
        refuse('name what? (name the selection site)');
        break;
      }
      case 'measure': {
        notAllowed(L, ['atoms', 'distances', 'mkind'], verbWord);
        const mk = one(L, 'mkind');
        if (mk) {
          const need = mk.kind === 'angle' ? 3 : 4, eg = mk.kind === 'angle' ? 'A:10 CA, A:11 CA and A:12 CA' : 'A:10 N, A:10 CA, A:10 C and A:11 N';
          if (at.length !== need || at.some(p => !/@/.test(p.spec)))
            refuse(`${need} atoms (measure the ${mk.kind} of ${eg}; between axes or planes: measure angle fab her2)${at.length ? `; understood ${at.map(p => p.read).join(' and ')}` : ''}`);
          return [`measure ${mk.kind} ${at.map(p => p.spec).join(' ')}`];
        }
        if (at.length !== 2 || at.some(p => !/@/.test(p.spec))) refuse(`two atoms (measure the distance from A:161 NZ to B:22 OD1)${at.length ? `; understood ${at.map(p => p.read).join(' and ')}` : ''}`);
        return [`distance ${at[0].spec} ${at[1].spec}`];
      }
      case 'save': {
        if (has(L, 'theme')) {                            // save the colour theme as figure
          notAllowed(L, ['theme', 'name'], verbWord);
          const t = one(L, 'name'); if (!t) refuse('save the theme as what? (save the colour theme as figure)');
          return [`theme save ${q(t.name)}`];
        }
        notAllowed(L, ['image', 'scene', 'name', 'width', 'height', 'size', 'hires', 'tbg', 'atoms', 'number'], verbWord);
        const nm = one(L, 'name');
        if (at.length && at.every(p => p.spec === 'sel')) { if (!nm) refuse('save the selection as what? (save the selection as site)'); return [`select save ${nm.name}`]; }
        if (at.length) refuse(`save: the image or the scene, not ${at[0].read}`);
        if (has(L, 'image') && has(L, 'scene')) refuse('the image or the scene: one at a time');
        const scene = has(L, 'scene') || (nm && /\.json$/i.test(nm.name));
        if (scene) {
          if (!nm) refuse('save the scene as what? (save the scene as figure1)');
          return [`save ${/\.json$/i.test(nm.name) ? nm.name : nm.name + '.json'}`];
        }
        if (!has(L, 'image') && !nm) refuse('save what? (save the image as figure.png at 3000 pixels, save the scene as figure1)');
        const name = nm ? (/\.png$/i.test(nm.name) ? nm.name : nm.name.replace(/\.\w+$/, '') + '.png') : 'figure.png';
        if (nm && /\.(?!png$)\w+$/i.test(nm.name)) refuse(`${nm.name}: images are saved as .png here`);
        const w = one(L, 'width') || (has(L, 'number') ? one(L, 'number') : null), h = one(L, 'height'), sz = one(L, 'size');
        let o = '';
        if (sz) o += ` width ${sz.w} height ${sz.h}`;
        else { if (w) o += ` width ${w.n}`; if (h) o += ` height ${h.n}`; }
        if (has(L, 'hires')) o += (w || sz ? '' : ' width 3000') + ' supersample 3';
        if (has(L, 'tbg')) o += ' transparentBackground true';
        return [`save ${name}${o}`];
      }
      case 'surface': {
        notAllowed(L, ['atoms', 'except'], verbWord);
        const ex = exceptSpec(L, at), ps = ex ? [ex] : at;
        return ps.length ? ps.map(p => (allSpec(p) ? 'surface' : `surface ${p.spec}`)) : ['surface'];
      }
      case 'contour': {
        notAllowed(L, ['atoms', 'sigma', 'number', 'level'], verbWord);
        return settings(L.concat(has(L, 'level') ? [] : [{k: 'level', read: ''}]), info, verbWord);
      }
      case 'clip': {
        notAllowed(L, ['dist', 'number', 'onoff', 'feature', 'rep'], verbWord);
        if (has(L, 'onoff') && !one(L, 'onoff').on) return ['clip off'];
        const d = one(L, 'dist') || one(L, 'number');
        return [`clip slab${d ? ' thickness ' + d.n : ''}`];
      }
      case 'raytrace': notAllowed(L, ['number'], verbWord); { const n = one(L, 'number'); return [`raytrace on${n ? ' samples ' + n.n : ''}`]; }
      case 'outline': notAllowed(L, ['atoms'], verbWord); return ['graphics silhouettes true'];
      case 'undo': case 'redo': notAllowed(L, [], verbWord); return [verb];
      case 'close': {
        notAllowed(L, ['atoms'], verbWord);
        if (!at.length || at.some(allSpec)) return ['close'];
        if (at.some(p => !whole(p))) refuse(`close: whole models or maps (close model 2), not ${at.find(p => !whole(p)).read}`);
        return at.map(p => `close ${p.spec}`);
      }
    }
    refuse(`'${verbWord}' is not understood`);
    return null;
  }

  // ------------------------------------------------------------------ a sentence
  function stripPrefix(T) {
    let i = 0, moved = true;
    while (moved && i < T.length) { moved = false; for (const p of PREFIX) if (matchAt(T, i, p) && T.length > i + p.length) { i += p.length; moved = true; break; } }
    let j = T.length;
    while (j > i + 1 && ['please', 'thanks'].includes(T[j - 1].w)) j--;
    if (j > i + 2 && T[j - 2].w === 'for' && T[j - 1].w === 'me') j -= 2;
    if (j > i + 2 && T[j - 2].w === 'thank' && T[j - 1].w === 'you') j -= 2;
    return T.slice(i, j);
  }
  function verbOf(T) {
    for (const [ws, v] of MULTIVERB) if (matchAt(T, 0, ws)) return {verb: v, n: ws.length, word: ws.join(' ')};
    if (T[0] && !T[0].q && own(VERB, T[0].w)) return {verb: VERB[T[0].w], n: 1, word: T[0].o.toLowerCase()};
    return null;
  }
  const VERBLIST = 'show, hide, color, make, use, turn, zoom, center, label, select, measure, save, open';
  // hydrogen bonds, contacts, clashes, surface areas, volume and the sequence alignment (web/studioanalysis.js,
  // studioseq.js): show hydrogen bonds between chain A and chain B, find clashes, show the contacts of the ligand with
  // the rest, hide the hydrogen bonds, measure the surface area of chain A, measure the buried area between chain A and
  // chain B, measure the volume of the protein, show the sequence alignment. null: not one of these
  const ANALYSIS_NOUNS = [[['hydrogen', 'bonds'], 'hbonds'], [['hydrogen', 'bond'], 'hbonds'], [['h-bonds'], 'hbonds'], [['h-bond'], 'hbonds'], [['hbonds'], 'hbonds'],
    [['h', 'bonds'], 'hbonds'], [['salt', 'bridges'], 'hbonds'], [['polar', 'contacts'], 'hbonds'], [['interactions'], 'hbonds'], [['contacts'], 'contacts'], [['contact'], 'contacts'],
    [['clashes'], 'clashes'], [['clash'], 'clashes'], [['steric', 'clashes'], 'clashes'],
    [['solvent', 'accessible', 'surface', 'area'], 'sasa'], [['solvent', 'accessible', 'area'], 'sasa'], [['solvent-accessible', 'surface', 'area'], 'sasa'], [['solvent-accessible', 'area'], 'sasa'],
    [['accessible', 'surface', 'area'], 'sasa'], [['accessible', 'area'], 'sasa'], [['surface', 'area'], 'sasa'], [['sasa'], 'sasa'],
    [['buried', 'surface', 'area'], 'buried'], [['buried', 'area'], 'buried'], [['interface', 'area'], 'buried'], [['bsa'], 'buried'],
    [['molecular', 'volume'], 'volume'], [['volume'], 'volume']];
  function analysisSentence(T, info) {
    const v = verbOf(T); if (!v) return null;
    const W = T.map(t => t.w), rest = T.slice(v.n);
    if (W.some(w => ['symmetry', 'copies', 'mates', 'assembly', 'packing'].includes(w))) return null;   // (the copies' sentences: copiesClause)
    // the sequence viewer
    if (['show', 'view'].includes(v.verb) && W.some(w => w === 'sequence' || w === 'sequences') && W.some(w => w === 'alignment' || w === 'aligned')) {
      const nums = rest.filter(t => /^\d+$/.test(t.w)).map(t => '#' + t.w);
      return {commands: ['sequence align' + (nums.length ? ' ' + nums.join(' ') : '')], read: 'the sequences aligned' + (nums.length ? ' of ' + nums.join(', ') : '')};
    }
    let at = -1, len = 0, kind = null;
    for (let i = 0; i < rest.length && at < 0; i++) {
      let j = i; if (['the', 'all', 'any', 'every'].includes(rest[j].w)) j++;
      for (const [ws, k] of ANALYSIS_NOUNS) if (ws.every((w, n) => rest[j + n] && !rest[j + n].q && rest[j + n].w === w)) { at = i; len = j - i + ws.length; kind = k; break; }
    }
    if (at < 0) return null;
    if (at > 0 && !rest.slice(0, at).every(t => ['the', 'all', 'me', 'some'].includes(t.w))) return null;
    const area = ['sasa', 'buried', 'volume'].includes(kind);
    if (area && !['measure', 'find'].includes(v.verb)) return null;      // (show the volume ...: the map's)
    const make = ['show', 'find', 'display', 'add', 'render', 'measure', 'label'].includes(v.verb) || (v.verb === 'turn' && false);
    const drop = ['hide', 'remove', 'clear', 'unlabel'].includes(v.verb);
    if (!make && !drop) return null;
    if (drop && !area) { const left = rest.slice(at + len).filter(t => !['the', 'all'].includes(t.w)); if (left.length) refuse(`hide the ${kind === 'hbonds' ? 'hydrogen bonds' : kind}: all of them (analysis delete <id> for one)`); return {commands: ['~' + kind], read: `remove the ${kind === 'hbonds' ? 'hydrogen bonds' : kind}`}; }
    if (drop) return null;
    let tail = rest.slice(at + len);
    const flags = [];
    // with distances / lengths / labels (at the end)
    for (let k = tail.length - 1; k >= 0; k--) {
      if (['distances', 'distance', 'lengths', 'labels', 'labelled', 'labeled'].includes(tail[k].w)) {
        let j = k; while (j > 0 && ['and', 'with', ',', 'their', 'the', 'its'].includes(tail[j - 1].w)) j--;
        flags.unshift(/^label/.test(tail[k].w) ? 'labels' : 'distance');
        const before = tail.slice(0, k).filter((t, n) => n < j || !['and', 'with', ',', 'their', 'the', 'its'].includes(t.w));
        tail = before.concat(tail.slice(k + 1));
        k = tail.length;
      }
    }
    while (tail.length && ['with', 'and', ','].includes(tail[tail.length - 1].w)) tail.pop();
    const isRest = ts => { const x = ts.map(t => t.w).filter(w => !['the', 'of', 'model', 'molecule', 'structure', 'protein', 'scene'].includes(w)).join(' '); return ['rest', 'everything else', 'everything', 'all else', 'others', 'other chains', 'the rest'].includes(x); };
    const specOf = ts => {
      if (!ts.length) refuse(`${kind}: of what? (chain A, residues 10 to 20 of chain B, the ligand)`);
      const p = parse('select ' + ts.map(t => (t.q ? '"' + t.o + '"' : t.o)).join(' '), info);
      if (!p.commands || p.commands.length !== 1 || !/^select \S+$/.test(p.commands[0])) refuse(`'${ts.map(t => t.o).join(' ')}': not a part of the scene (chain A, residues 10 to 20 of chain B, the ligand)`);
      return p.commands[0].slice(7);
    };
    let a = null, b = null;
    const w0 = tail.length ? tail[0].w : null;
    const splitAnd = ts => {                         // X and Y: the first 'and' where both sides are parts
      for (let k = 1; k < ts.length - 1; k++) if (ts[k].w === 'and' || ts[k].w === 'with' || ts[k].w === 'to') {
        try { const x = specOf(ts.slice(0, k)), y = isRest(ts.slice(k + 1)) ? 'rest' : specOf(ts.slice(k + 1)); return [x, y]; } catch (e) { if (!(e instanceof Refusal)) throw e; }
      }
      return null;
    };
    if (w0 === 'between' || w0 === 'from') {
      const xy = splitAnd(tail.slice(1)); if (!xy) refuse(`${kind}: between what and what? (between chain A and chain B)`);
      [a, b] = xy;
    } else if (['of', 'in', 'within', 'for', 'inside', 'on'].includes(w0)) {
      const body = tail.slice(1), k = body.findIndex(t => ['with', 'to', 'against'].includes(t.w));
      if (k > 0) { a = specOf(body.slice(0, k)); b = isRest(body.slice(k + 1)) ? 'rest' : specOf(body.slice(k + 1)); }
      else a = specOf(body);
    } else if (tail.length) refuse(`${kind}: '${tail.map(t => t.o).join(' ')}' (between chain A and chain B, of the ligand with the rest, in chain A)`);
    if (kind === 'buried') {
      if (!a || !b || b === 'rest') refuse('buried area: between two parts (measure the buried area between chain A and chain B)');
      return {commands: [`measure buried ${a} ${b}`], read: `the buried area between ${a} and ${b}`};
    }
    if (area) {
      if (b) refuse(`${kind === 'sasa' ? 'the surface area' : 'the volume'} of one part (of chain A)`);
      return {commands: [`measure ${kind}${a ? ' ' + a : ''}`], read: `the ${kind === 'sasa' ? 'surface area' : 'volume'}${a ? ' of ' + a : ''}`};
    }
    const line = [kind].concat(a ? [a] : []).concat(b ? ['to', b] : []).concat(flags).join(' ');
    return {commands: [line], read: `${kind === 'hbonds' ? 'hydrogen bonds' : kind}${a ? (b ? ` between ${a} and ${b === 'rest' ? 'the rest' : b}` : ` of ${a}`) : ''}`};
  }
  // the copies of a model (web/studiosym.js: assembly, symexp, cell, symmetry) and the tube look (style #N tube / trace):
  // 'show the biological assembly', 'show assembly 2', 'show the asymmetric unit', 'show symmetry mates within 6 Å',
  // 'show the crystal packing', 'show the unit cell', 'hide the unit cell', 'expand by D2 symmetry', 'apply C3 symmetry
  // about 120,120,120', 'remove the symmetry copies', 'show as a thin tube', 'draw it as a tube of radius 0.5 Å',
  // 'color each copy'. Null when the clause is none of these.
  function copiesClause(v, rest, info) {
    const W = rest.filter(t => !t.q).map(t => t.w), has = w => W.includes(w), at = w => W.indexOf(w);
    const objs = (info && info.objects) || [], models = objs.map((o, k) => (o.type === 'model' ? k : -1)).filter(k => k >= 0);
    const tok = rest.find(t => /^#\d+$/.test(t.o)), mi = at('model');
    const target = tok ? tok.o : mi >= 0 && /^\d+$/.test(W[mi + 1] || '') ? '#' + W[mi + 1] : models.length === 1 ? '#' + (models[0] + 1) : '';
    const need = () => { if (!target) refuse(models.length ? 'which model? (show the biological assembly of #1)' : 'there is no model in the scene'); return target; };
    const numAfter = i => { for (let k = i + 1; k < W.length; k++) if (/^-?\d+(\.\d+)?$/.test(W[k]) && W[k - 1] !== 'model' && W[k - 1] !== 'assembly') return +W[k]; return null; };
    const off = ['hide', 'remove', 'clear', 'disable'].includes(v.verb) || has('off') || has('without');
    const say = (cmd, read) => ({commands: [cmd], read});
    if (has('cell') && (has('unit') || has('crystal') || W.length <= 3)) return say(`cell ${need()} ${off ? 'hide' : 'show'}`, `${v.word} the unit cell`);
    if (has('mates') || has('packing') || (has('crystal') && has('neighbours')) || has('symexp')) {
      if (off) refuse('symmetry mates are an object of their own: close it (close #2)');
      const wi = at('within'), d = wi >= 0 ? numAfter(wi) : numAfter(-1);
      return say(`symexp ${need()} within ${d != null && d > 0 ? d : 6}`, `${v.word} the symmetry mates within ${d != null && d > 0 ? d : 6} Å`);
    }
    if (has('asymmetric') && has('unit')) return say(`assembly ${need()} asymmetric`, `${v.word} the asymmetric unit (as deposited)`);
    if (has('assembly') || has('bioassembly') || has('oligomer') || (has('biological') && has('unit'))) {
      if (off) return say(`assembly ${need()} asymmetric`, `${v.word} the assembly (as deposited)`);
      const ai = Math.max(at('assembly'), at('bioassembly')), n = ai >= 0 && /^[A-Za-z0-9]{1,8}$/.test(W[ai + 1] || '') && /\d/.test(W[ai + 1]) ? W[ai + 1] : '1';
      return say(`assembly ${need()} ${n}`, `${v.word} biological assembly ${n}`);
    }
    const g = W.find(w => /^(c\d{1,3}|d\d{1,3}|t|o|i)$/.test(w) && w !== 'i');
    if (has('symmetry') || has('copies')) {
      if (off) return say(`symmetry ${need()} off`, `${v.word} the symmetry copies`);
      if (has('check') || has('clash') || has('clashes')) return say(`symmetry ${need()} check`, 'check the symmetry copies');
      const grp = g || (W.includes('icosahedral') ? 'i' : W.includes('octahedral') ? 'o' : W.includes('tetrahedral') ? 't' : null);
      if (!grp) refuse('which symmetry? (expand by D2 symmetry, apply C3 symmetry, icosahedral symmetry)');
      const ci = Math.max(at('about'), at('around'), at('center'));
      const xyz = ci >= 0 ? rest.slice(ci + 1).map(t => t.o).find(x => /^-?\d+(\.\d+)?,-?\d+(\.\d+)?,-?\d+(\.\d+)?$/.test(x)) : null;
      return say(`symmetry ${need()} ${grp.toUpperCase()}${xyz ? ' center ' + xyz : ' center map'}`, `${v.word} by ${grp.toUpperCase()} symmetry about ${xyz || "the map's centre"}`);
    }
    if ((has('tube') || (has('trace') && v.verb !== 'raytrace')) && !has('helix') && !has('helices')) {
      if (has('worm')) return null;
      const ri = Math.max(at('radius'), at('of')), r = ri >= 0 ? numAfter(ri) : (W.some(w => w === 'Å') ? numAfter(-1) : null);
      const thin = has('thin') || has('thinner') || (has('trace') && !has('tube'));
      const line = r != null && r > 0 ? `style ${need()} tube radius ${r}` : thin ? `style ${need()} trace` : `style ${need()} tube`;
      return say(line, `${v.word} as a ${thin && r == null ? 'thin ' : ''}tube${r != null ? ` of radius ${r} Å` : ''}`);
    }
    if (v.verb === 'color' && (has('copy') || has('copies'))) return say(`color ${need()} bycopy`, 'colour each copy its own colour');
    return null;
  }
  // the ligand-site preset (web/studioligsite.js): 'show the ligand site', 'show the binding site of ATP', 'show the ATP
  // binding pocket within 4 Å with a surface', 'show the active site with an electrostatic surface', 'hide the ligand
  // site'. Null when the clause names no ligand / binding / active site or pocket.
  const SITE_WORDS = new Set(['the', 'a', 'an', 'ligand', 'ligands', 'binding', 'active', 'drug', 'site', 'sites', 'pocket', 'pockets', 'of', 'for', 'with',
    'within', 'surface', 'its', 'and', 'å', 'a', 'angstrom', 'angstroms', 'electrostatic', 'electrostatics', 'coulombic', 'charge', 'hydrophobic',
    'hydrophobicity', 'in', 'chain', 'model', 'around', 'residues', 'off', 'show', 'me', 'please', 'it', 'bound', 'small', 'molecule']);
  function ligandSiteClause(v, rest) {
    const W = rest.filter(t => !t.q).map(t => t.w), has = w => W.includes(w);
    if (!(has('site') || has('sites') || has('pocket') || has('pockets'))) return null;
    if (!(has('ligand') || has('ligands') || has('binding') || has('active') || has('drug') || has('pocket') || has('pockets'))) return null;
    if (['hide', 'remove', 'clear', 'disable'].includes(v.verb) || has('off')) return {commands: ['ligand site off'], read: `${v.word} the ligand site`};
    if (!['show', 'view', 'render', 'make', 'find', 'add', 'enable'].includes(v.verb)) return null;
    const parts = ['ligand site'];
    // a residue name or a residue (/A:355, A:ATP, ATP) among the words; a chain after 'chain'
    const ci = W.indexOf('chain'), chain = ci >= 0 && /^[A-Za-z0-9]{1,4}$/.test((rest[ci + 1] || {}).o || '') ? rest[ci + 1].o : '';
    const named = rest.find((t, i) => !t.q && i !== ci + 1 && (/^[#/:]/.test(t.o) || (/^[A-Z0-9]{2,4}$/.test(t.o) && /[A-Z]/.test(t.o) && !SITE_WORDS.has(t.w))));
    if (named) parts.push(/^[#/:]/.test(named.o) ? named.o : `${chain ? '/' + chain : ''}:${named.o}`);
    else if (chain) refuse(`ligand site: which ligand of chain ${chain}? (show the binding site of ATP in chain ${chain})`);
    const wi = W.indexOf('within');
    if (wi >= 0) { const d = parseFloat(W[wi + 1]); if (!(d > 0)) refuse('ligand site: within how many Å? (within 4 Å)'); parts.push(`within ${d}`); }
    if (has('surface')) parts.push(`surface ${has('electrostatic') || has('electrostatics') || has('coulombic') || has('charge') ? 'coulombic' : 'hydrophobicity'}`);
    return {commands: [parts.join(' ')], read: `${v.word} the ligand site${named ? ' of ' + named.o : ''}${wi >= 0 ? ` within ${parseFloat(W[wi + 1])} Å` : ''}${has('surface') ? ' with its pocket surface' : ''}`};
  }
  function clause(T, info) {
    T = stripPrefix(T);
    if (!T.length) return {commands: [], read: ''};
    const an = analysisSentence(T, info);
    if (an) return an;
    const v = verbOf(T);
    if (!v) { const e = new Refusal(`'${T[0].o}': a sentence starts with what to do (${VERBLIST} ...)`); e.unknown = true; throw e; }
    const rest = T.slice(v.n);
    // (a save names a file: 'save the scene as tube' saves a scene called tube - its words are no style, site or copies)
    const ls = v.verb === 'save' ? null : ligandSiteClause(v, rest);   // (the ligand-site preset: studioligsite.js)
    if (ls) return ls;
    const cp = v.verb === 'save' ? null : copiesClause(v, rest, info);                // (assemblies, symmetry mates, point groups, the unit cell, the tube)
    if (cp) return cp;
    if (rest.some(t => t.w === 'symmetry')) refuse('symmetry is stated, never found: expand by D2 symmetry (symmetry #1 D2 center map), show the symmetry mates within 6 Å, or view top / turn 90 degrees around x');
    if (v.verb === 'open') {                               // open 7A4M and 1BRS: ids and paths, the words around them dropped
      const DROP = new Set(['the', 'pdb', 'entry', 'entries', 'structure', 'structures', 'map', 'maps', 'model', 'models', 'emdb', 'alphafold',
        'file', 'files', 'id', 'ids', 'from', 'and', ',', 'database', 'project', 'for', 'me', 'of', 'please', 'a', 'an', 'db', 'afdb', 'code']);
      const ids = rest.filter(t => t.q || !DROP.has(t.w)).map(t => t.o);
      if (!ids.length) refuse('open what? (open 7A4M, open EMD-11638, open models/x.cif)');
      return {commands: ['open ' + ids.map(q).join(' ')], read: `${v.word} ${ids.join(', ')}`};
    }
    if (v.verb === 'help') {
      const w = rest.filter(t => !FILL.has(t.w) && !['with', 'about', 'on'].includes(t.w)).map(t => t.w)[0];
      const C = CMDM(), name = w && (own(C.COMMANDS, w) ? w : own(VERB, w) ? ({color: 'color', show: 'show', hide: 'hide', select: 'select', label: 'label', save: 'save', open: 'open', make: null}[VERB[w]] || null) : null);
      return {commands: [name ? `help ${name}` : 'help'], read: `help${name ? ' with ' + name : ''}`};
    }
    let L;
    try { L = scan(rest, v.verb, info); }
    catch (e) { if (e instanceof Refusal && e.read == null) e.read = [v.word, e.partial || ''].filter(Boolean).join(' '); throw e; }
    const read = [v.word, ...L.map(p => p.read).filter(Boolean)].join(' ');
    let cmds;
    try { cmds = clauseCommands(v.verb, L, info, v.word); }
    catch (e) { e.read = read; throw e; }
    return {commands: cmds.filter(Boolean), read};
  }
  // clauses: split at ';' and 'then' ("show the ligand as sticks, then zoom to it")
  function parse(text, info) {
    const T = lex(text), out = [], reads = [];
    let cur = [];
    const cl = [];
    for (const t of T) { if (!t.q && (t.w === ';' || t.w === 'then')) { if (cur.length && cur[cur.length - 1].w === ',') cur.pop(); if (cur.length && cur[cur.length - 1].w === 'and') cur.pop(); cl.push(cur); cur = []; } else cur.push(t); }
    cl.push(cur);
    for (const c of cl) {
      if (!c.length) continue;
      try { const r = clause(c, info); out.push(...r.commands); if (r.read) reads.push(r.read); }
      catch (e) {
        if (!(e instanceof Refusal)) throw e;
        const read = [...reads, e.read || ''].filter(Boolean).join('; ');
        return {error: e.message, read, unknown: !!e.unknown};
      }
    }
    if (!out.length) return {error: `say what to do (${VERBLIST} ...)`, read: '', unknown: true};
    return {commands: out, read: reads.join('; ')};
  }

  // ------------------------------------------------------------------ is it a sentence
  const MARK = new Set(['the', 'a', 'an', 'as', 'of', 'to', 'from', 'between', 'everything', 'except', 'but', 'chain', 'chains', 'residue',
    'residues', 'degrees', 'degree', 'around', 'about', 'pixels', 'px', 'percent', '%', 'transparent', 'opaque', 'Å', 'please', 'and',
    'into', 'model', 'models', 'map', 'me', 'it', 'only', "'s", 'then', ';', ',', 'with', 'for', 'that']);
  function startsWithVerb(text) { const T = stripPrefix(lex(text)); return !!(T.length && verbOf(T)); }
  // the words of a precise command outside its selections (web/studiosel.js: and / or / not / of inside a selection are
  // the selection's - select /A and /B, color within 5 of :ATP red); broken: the line ends inside a selection (select /A
  // and, show (/A or /B: the command's refusal says why, no sentence reading of it)
  function outsideSelections(text) {
    const C = CMDM(), S = SELM(); if (!C || !S || !C.tokens || /;/.test(text)) return null;      // (; joins two commands: a sentence)
    const W = C.tokens(text).slice(1), out = [];
    for (let i = 0; i < W.length;) {
      let p = null;
      try { p = S.prefix(W.slice(i), {mode: 'command'}); } catch (e) { return {broken: /ends too early|no closing/.test(e.message), words: out.concat(W.slice(i))}; }
      if (!p) { out.push(...W.slice(i)); break; }
      out.push(...W.slice(i, i + p.start)); i += p.end;
    }
    return {broken: false, words: out};
  }
  function bySelection(text, T = stripPrefix(lex(text))) {
    const os = outsideSelections(text), mark = w => MARK.has(String(w).toLowerCase());
    return !!(os && (os.broken || (T.slice(1).some(t => !t.q && mark(t.w)) && !os.words.some(mark))));
  }
  const SHAPED = {move: /^move( [xy] [-+]?(\d+\.?\d*|\.\d+)(e-?\d+)?)+$/, zoom: /^zoom [-+]?(\d+\.?\d*|\.\d+)(e-?\d+)?$/};
  function isSentence(text) {
    const T0 = lex(text), T = stripPrefix(T0);
    if (!T.length) return false;
    const v = verbOf(T); if (!v) return false;
    const C = CMDM(), first = T[0].w;
    const precise = C && (own(C.COMMANDS, first) || first === 'colour' || first === 'sel');
    if (!precise || T.length !== T0.length || v.n > 1) return true;
    // (a precise command whose mark words are all inside its selections, or whose selection does not read: no sentence)
    if (bySelection(text, T)) return false;
    // (a verb that is also a precise command of a narrow shape - move x 4 y -2, zoom 1.5 - is a sentence otherwise: move light 1 up)
    if (own(SHAPED, first)) return !SHAPED[first].test(T.map(t => t.w).join(' '));
    // (open's own words map / model - open 7A4M map, open EMD-7770 map half1 - and clip's around - clip around interface
    // pad 3 - are no sentence's marks)
    return T.slice(1).some(t => !t.q && MARK.has(t.w) && !(first === 'open' && (t.w === 'map' || t.w === 'model')) && !(first === 'clip' && t.w === 'around'));
  }
  async function runLine(line, ctx, info, say) {
    const C = CMDM(), text = String(line || '').trim();
    if (!text) return {message: '', commands: []};
    if (!isSentence(text)) {
      try { return {message: await C.run(text, ctx), commands: [text]}; }
      catch (e) {
        // (a line read as a command for its selections - select /A and /B - is not read again as a sentence when it fails)
        if (!startsWithVerb(text) || e.selection || bySelection(text)) throw e;
        const p = parse(text, info);
        if (!p.commands || (p.commands.length === 1 && p.commands[0] === text)) { if (p.error && !p.unknown) throw new Error(explain(p)); throw e; }
        return runAll(p, ctx, say);
      }
    }
    const p = parse(text, info);
    if (p.error) {
      // (a line that begins with a command but reads as a sentence - 'color rainbow model' has 'model' - and is no sentence:
      // the precise command, when it runs)
      const first = (stripPrefix(lex(text))[0] || {}).w;
      if (first && C && own(C.COMMANDS, first)) { try { return {message: await C.run(text, ctx), commands: [text]}; } catch (e) { /* the sentence's error */ } }
      throw new Error(explain(p));
    }
    return runAll(p, ctx, say);
  }
  const explain = p => (p.read ? `${p.error} (understood: ${p.read})` : p.error);
  async function runAll(p, ctx, say) {
    const C = CMDM();
    if (say) say('→ ' + p.commands.join(' ; '));
    const msgs = [];
    for (const c of p.commands) {
      try { const m = await C.run(c, ctx); if (m) msgs.push(m); }
      catch (e) { throw new Error(p.commands.length > 1 ? `${c}: ${e.message}` : e.message); }   // (the commands before it stay done)
    }
    return {message: msgs.join(' · '), commands: p.commands};
  }

  // ------------------------------------------------------------------ what comes next, usage
  // continuations, by kind (filled from the scene: {chain}, {chain2}); each is offered only where the line then reads
  const POOL = [
    ['what', ['chain {chain}', 'chains {chain} and {chain2}', 'the ligand', 'waters', 'ions', 'glycans', 'protein', 'nucleic acids', 'the map',
      'everything', 'the selection', 'residues 100 to 120 of chain {chain}', 'residue 161 of chain {chain}', 'everything except chain {chain}']],
    ['how', ['as cartoon', 'as sticks', 'as balls', 'as spheres', 'as surface', 'as mesh', 'sticks', 'cartoon', 'spheres', 'surface',
      'at 3 sigma']],
    ['colour', ['red', 'orange', 'yellow', 'green', 'blue', 'purple', 'white', 'gray', 'cyan', 'pink']],
    ['scheme', ['by chain', 'by hydrophobicity', 'by secondary structure', 'by b-factor', 'by polymer', 'by element', 'by electrostatics',
      'by conservation', 'by local resolution', 'by the model']],
    ['of', ['only', 'of chain {chain}', 'of the ligand', 'and chain {chain2}', 'and the ligand', 'except chain {chain}']],
    ['setting', ['the background white', 'the background black', "chain {chain}'s surface 50% transparent", '50% transparent', 'opaque', 'red', 'sticks', 'white', 'black',
      'soft lighting', 'full lighting', 'flat lighting', 'three-point lighting', 'the okabe ito palette', 'goodsell colors', 'an orthographic camera',
      'ray tracing', 'high quality']],
    ['clear', ['the selection', 'the labels', 'the distances', 'the surface', 'the view', 'the lighting']],
    ['switch1', ['the color key', 'outlines', 'shadows']],
    ['switch', ['shadows on', 'shadows off', 'ray tracing on', 'ray tracing off', 'outlines on', 'outlines off', 'fog on', 'fog off',
      'the color key on', 'on shadows', 'on ray tracing', 'off ray tracing', 'on', 'off']],
    ['turn', ['90 degrees around y', '90 degrees around x', '-90 degrees around y', '180 degrees around y', 'around x', 'around y', 'around z']],
    ['view', ['to the ligand', 'to the selection', 'to chain {chain}', 'on residue 161 of chain {chain}', 'out', 'from the top', 'from the front', 'from the left', 'upside down']],
    ['light', ['light 1 up 20 Å', 'light 1 10 Å along x', 'light 1 at the ligand', 'light 1 brighter', 'light 1 dimmer', 'light 1 off', 'light 1 on',
      'the key light to the left', 'the key light up', 'up 20 Å', 'left 10 Å', '10 Å along x', 'at the ligand', 'brighter', 'dimmer', 'off', 'on']],
    ['select', ['residues within 5 Å of the ligand', 'residues within 5 Å of the selection', 'residues with b-factor above 60', 'chain {chain}',
      'the ligand', 'everything except chain {chain}']],
    ['save', ['the image as figure.png', 'the image as figure.png at 3000 pixels', 'at 3000 pixels', 'at high resolution',
      'with a transparent background', 'the scene as scene1']],
  ];
  // the continuations each verb is offered
  const POOLFOR = {show: ['what', 'how', 'of', 'switch1'], render: ['what', 'how', 'of'], hide: ['what', 'how', 'of', 'clear'], remove: ['what', 'clear'],
    color: ['what', 'colour', 'scheme', 'of'], make: ['what', 'colour', 'setting', 'how', 'light'], use: ['setting'], turn: ['turn', 'switch', 'light'],
    rotate: ['turn'], switch: ['switch'], enable: ['switch'], disable: ['switch'], add: ['switch'], view: ['view'], label: ['what', 'of', 'colour'],
    select: ['select', 'of'], deselect: ['what'], clear: ['clear'], reset: ['clear'], save: ['save'], move: ['light'], point: ['light'],
    surface: ['what', 'of'], measure: [], close: ['what'], invert: ['clear'], grow: ['clear'], shrink: ['clear']};
  const NEEDS = [[/ligand/, 'ligand'], [/water/, 'water'], [/\bions\b/, 'ion'], [/glycan/, 'sugar'], [/nucleic/, 'nucleic']];
  const careful = cmds => cmds.some(c => /^(save|open|close)\b/.test(c) || /\b(delete|clear|reset)\b/.test(c));
  function next(text, info, n = 5) {
    const raw = String(text || '');
    const ends = /\s$/.test(raw), T = stripPrefix(lex(raw)), v = T.length ? verbOf(T) : null;
    if (!v || ['open', 'help', 'undo', 'redo'].includes(v.verb) || (T.length === v.n && !ends) || (T.length > v.n && !isSentence(raw))) return [];
    const now = parse(raw, info);
    const chains = (info && info.chains && info.chains.length) ? info.chains : ['A', 'B'];
    const fill = s => s.replace(/\{chain\}/g, chains[0]).replace(/\{chain2\}/g, chains[1] || chains[0]);
    const okScene = c => {
      if (info && info.kinds) for (const [re, k] of NEEDS) if (re.test(c) && !(info.kinds.has && info.kinds.has(k))) return false;
      if (info && info.objects && /map|mesh|sigma|local resolution|by the model/.test(c) && !objsOf(info, 'map').length) return false;
      if (info && info.objects && /conservation/.test(c) && !info.objects.some(o => o.alignment)) return false;
      if (info && 'selection' in info && /selection/.test(c) && !info.selection && !/(to|from) the selection/.test(c)) return false;
      return true;
    };
    const cur = ends ? '' : (raw.match(/\S+$/) || [''])[0], base = ends ? raw : raw.slice(0, raw.length - cur.length);
    const cats = [], seen = new Set([raw.trim()]), allow = new Set(POOLFOR[v.verb] || []), started = T.length > v.n;
    for (const [cat, list] of POOL) {
      const lw = ((ends ? raw : base).trim().match(/\S+$/) || [''])[0].toLowerCase();
      if (!allow.has(cat) || (cat === 'of' && (!started || PREP.has(lw) || lw === 'residues'))) continue;
      const got = [];
      for (const c0 of list) {
        let c = fill(c0); if (!okScene(c)) continue;
      const lastw = ((ends ? raw : base).trim().match(/\S+$/) || [''])[0].toLowerCase();
      if (lastw && c.split(' ')[0].toLowerCase() === lastw) { c = c.split(' ').slice(1).join(' '); if (!c) continue; }   // (show the ligand as | as sticks)
        const lines = [];
        if (cur && c.toLowerCase().startsWith(cur.toLowerCase()) && c.toLowerCase() !== cur.toLowerCase()) lines.push(base + c);
        if (ends || (cur && !now.commands)) lines.push((ends ? raw : raw + ' ') + c);
        for (const line of lines) {
          if (seen.has(line.trim())) continue;
          const p = parse(line, info);
          if (p.commands) { seen.add(line.trim()); got.push({line: line.trim(), why: '→ ' + p.commands.join(' ; '), fill: careful(p.commands), score: 10, sentence: true}); }
        }
      }
      if (got.length) cats.push(got);
    }
    const per = Math.max(1, Math.ceil(n / Math.max(1, cats.length))), out = [];
    for (const g of cats) out.push(...g.slice(0, per));
    return out.slice(0, n);
  }
  // sentences that do what a precise command does (usage examples; each translates to that command and runs: tests)
  const EXAMPLES = {
    open: ['open 7A4M'], close: ['close model 2'],
    show: ['show chain A as cartoon', 'show the surface of chain A', 'show only chain A'],
    hide: ['hide waters', 'hide everything except chain A', 'hide the surface'],
    style: ['show the ligand as sticks', 'show the ions as spheres', 'show the glycans as SNFG symbols', 'show model 1 as a thin tube',
      'show model 1 as a tube of radius 0.5 Å'],
    color: ['color chain B by hydrophobicity', 'colour residues 100 to 120 of chain A orange', 'color everything by chain',
      'colour the carbons grey', 'make the ligand\'s carbons yellow', 'colour chain A like chain B', 'colour everything by residue type',
      'colour everything by distance from the ligand', 'colour waters blue'],
    // (studio-assembly: the copies of a model and the tube look - a scene of one model needs no 'model 1')
    assembly: ['show the biological assembly of model 1', 'show assembly 2 of model 1', 'show the asymmetric unit of model 1'],
    symexp: ['show the symmetry mates of model 1 within 6 Å', 'show the crystal packing of model 1'],
    cell: ['show the unit cell of model 1', 'hide the unit cell of model 1'],
    symmetry: ['expand model 1 by D2 symmetry', 'apply C3 symmetry to model 1 about 120,120,120', 'remove the symmetry copies of model 1'],
    ligand: ['show the ligand site', 'show the binding site of ATP within 4 Å', 'show the ligand site with a surface', 'hide the ligand site'],
    elements: ['use the cpk element colours', 'use jmol element colours'], waters: ['show waters near the ligand', 'show waters within 4 Å of the ligand'],
    fade: ['fade everything except chain A', 'fade everything but the ligand by 80%'], theme: ['save the colour theme as figure'],
    cartoon: ['show helices as tubes'], ss: ['make residues 20 to 30 of chain A a helix', 'make residues 40 to 45 of chain B a strand'], coulombic: ['color the surface by electrostatics'],
    surface: ['show the surface of chain A', 'surface everything'],
    transparency: ["make chain A's surface 50% transparent", 'make the map 50% transparent'],
    lighting: ['use soft lighting', 'turn shadows on', 'use three-point lighting', 'move the key light to the left', 'make the key light brighter'],
    graphics: ['turn outlines on', 'use high quality'], set: ['make the background white'],
    camera: ['use an orthographic camera'], view: ['zoom to the ligand', 'center on residue 161 of chain A', 'zoom out', 'view from the top', 'look from the left'],
    light: ['move light 1 10 Å along x', 'move light 1 up 20 Å', 'point light 1 at the ligand', 'make light 1 brighter', 'turn light 1 off', 'make light 1 orange'],
    turn: ['turn 90 degrees around y', 'rotate 45 degrees about x', 'turn upside down'],
    select: ['select residues within 5 Å of the ligand', 'select chain A and the ligand', 'add chain B to the selection', 'clear the selection',
      'select residues with b-factor above 60'],
    name: ['name the selection site'], label: ['label residues 396 to 405 of chain A', 'label residue 161 of chain A "active site"', 'remove the labels'],
    distance: ['measure the distance from A:161 NZ to B:22 OD1', 'delete the distances'],
    measure: ['measure the angle of A:10 CA, A:11 CA and A:12 CA', 'measure the dihedral of A:10 N, A:10 CA, A:10 C and A:11 N',
      'measure the surface area of chain A', 'measure the buried area between chain A and chain B', 'measure the volume of the protein'],
    hbonds: ['show hydrogen bonds between chain A and chain B', 'show the hydrogen bonds of the ligand with the rest', 'show hydrogen bonds in chain A with distances', 'hide the hydrogen bonds'],
    contacts: ['show the contacts between chain A and chain B', 'find contacts of the ligand with the rest'], clashes: ['find clashes', 'find clashes between chain A and chain B', 'remove the clashes'],
    sequence: ['show the sequence alignment', 'show the sequences of models 1 and 2 aligned'],
    volume: ['show the map at 3 sigma', 'show the map as mesh', 'color the map by local resolution'],
    key: ['show the color key', 'turn the legend off'], fog: ['turn fog on', 'turn fog off'], palette: ['use the okabe ito palette', 'use goodsell colours'],
    clip: ['clip a 10 Å slab', 'turn clipping off'], roving: ['turn roving on'], raytrace: ['turn ray tracing on', 'turn ray tracing off'],
    save: ['save the image as figure.png at 3000 pixels', 'save the image with a transparent background', 'save the scene as figure1'],
    undo: ['undo that'], redo: ['redo that'], help: ['help with color'],
  };
  // a sentence verb's forms (usage when the line starts with one)
  const FORMS = {
    show: ['show <what> [as cartoon | sticks | balls | spheres | surface] · show only <what> · show the surface of <what> · show the map at 3 sigma | as mesh',
      'Show a part, or draw it in a style.'],
    render: ['render <what> as sticks | ... · render (path tracing on)', 'Draw a part in a style; alone, path trace the view.'],
    hide: ['hide <what> · hide everything except <what> · hide the surface | the labels | the distances', 'Hide a part, or everything but it.'],
    remove: ['remove <what> · remove the labels | distances | outlines · remove <what> from the selection', 'Hide, delete labels or distances, or change the selection.'],
    color: ['color <what> <colour> · color <what> by chain | polymer | element | secondary structure | b-factor | hydrophobicity | electrostatics | residue type | clustal | contacts | burial | depth | distance from <what> · color <what>\'s carbons <colour> · color <what> like <what> · color the background <colour> · color the map by local resolution',
      'Colour a part by a colour or a scheme (several: color chain A red and chain B blue).'],
    fade: ['fade everything except <what> [by 80%] · fade <what> · fade off', 'Fade everything but a part toward the background (the part keeps its colours).'],
    make: ['make <what> <colour> · make <what> 50% transparent · make <what> sticks | cartoon · make the background <colour> · make the lighting soft',
      'Change how something looks.'],
    use: ['use soft | full | flat | three-point | soft key lighting · use the okabe ito | goodsell palette · use an orthographic camera · use ray tracing | high quality',
      'Choose the lighting, the palette, the camera or the renderer.'],
    turn: ['turn 90 degrees around x | y | z · turn upside down · turn shadows | ray tracing | outlines | fog | the color key | roving | light N on | off', 'Turn the view, or switch a feature on or off.'],
    rotate: ['rotate 90 degrees around x | y | z', 'Turn the view about a screen axis.'],
    switch: ['switch shadows | ray tracing | outlines | fog on | off · switch to soft lighting', 'Switch a feature on or off.'],
    enable: ['enable shadows | ray tracing | outlines | fog | the color key', 'Switch a feature on.'],
    disable: ['disable shadows | ray tracing | outlines | fog | the color key', 'Switch a feature off.'],
    add: ['add outlines | shadows | fog · add <what> to the selection · add a sun | point | spot light · add a label to <what>', 'Switch on, add to the selection, add a light or a label.'],
    view: ['zoom to <what> · center on <what> · focus on <what> · zoom out · view from the top | bottom | front | back | left | right', 'Centre the view on a part, fit everything, or look from a side (at the same distance).'],
    label: ['label <what> ["text"] [<colour>] · remove the labels', 'Label residues or chains.'],
    unlabel: ['unlabel', 'Remove the labels.'],
    select: ['select <what> · select residues within 5 Å of <what> · select residues with b-factor above 60 · add | remove <what> to | from the selection',
      'Select residues (the Selection panel and the selection commands act on them).'],
    deselect: ['deselect [<what>]', 'Clear the selection, or take a part out of it.'],
    clear: ['clear the selection · delete the labels | the distances', 'Clear the selection, or remove labels or distances.'],
    reset: ['reset the view | the lighting | the cartoon', 'Back to the default.'],
    invert: ['invert the selection', 'Select everything not selected.'], grow: ['grow the selection [by 2]', 'Extend the selection along the chains.'],
    shrink: ['shrink the selection [by 2]', 'Shrink the selection along the chains.'], name: ['name the selection NAME', 'Save the selection under a name.'],
    move: ['move light N up | down | left | right | closer | away [20 Å] · move light N 10 Å along x | y | z · move the key light to the left | right | up | down | behind',
      'Move a scene light: up, left, closer ... are the screen\'s (x right, y up, z toward you), along x is the scene\'s axis; it keeps facing its target. The key light moves around the scene (azimuth, elevation).'],
    point: ['point light N at <what>', 'Aim a scene light at the centre of atoms.'],
    measure: ['measure the distance from <atom> to <atom>   (an atom: A:161 NZ, /A:161@NZ, atom NZ of residue 161 of chain A) · measure the surface area | volume of <what> · measure the buried area between <what> and <what>', 'Measure a distance between two atoms, a surface area, a buried area or a volume.'],
    find: ['find | show hydrogen bonds | salt bridges | contacts | clashes [between <what> and <what> | of <what> with the rest | in <what>] [with distances] [and labels] · hide the hydrogen bonds', 'Hydrogen bonds, contacts or clashes of parts of the scene (the Analysis tab lists them).'],
    save: ['save the image [as figure.png] [at 3000 pixels] [at high resolution] [with a transparent background] · save the scene as NAME', 'Export an image or save the scene.'],
    open: ['open 7A4M · open EMD-11638 · open models/x.cif', 'Fetch an entry or open a project file.'],
    close: ['close model 2 · close everything', 'Remove models or maps.'], surface: ['surface <what>', 'The molecular surface over a part.'],
    contour: ['contour the map at 3 sigma', 'A map\'s contour level.'], clip: ['clip a 10 Å slab · turn clipping off', 'A slab of the view.'],
    raytrace: ['ray trace · path trace', 'Path tracing on.'], outline: ['outline', 'Outlines on.'], undo: ['undo', 'Undo the last change.'],
    redo: ['redo', 'Redo.'], help: ['help [command]', 'The commands.'],
  };
  const VERB_EXAMPLES = {show: EXAMPLES.show.concat(EXAMPLES.style.slice(0, 1)), hide: EXAMPLES.hide, remove: ['remove the labels', 'remove chain B from the selection'],
    color: EXAMPLES.color, make: ['make the background white', "make chain A's surface 50% transparent", 'make chain A red'], use: ['use soft lighting', 'use the okabe ito palette', 'use an orthographic camera'],
    turn: ['turn 90 degrees around y', 'turn shadows on', 'turn ray tracing on'], rotate: ['rotate 45 degrees about x'], switch: ['switch shadows on'],
    enable: ['enable outlines'], disable: ['disable shadows'], add: ['add outlines', 'add chain B to the selection'], view: EXAMPLES.view,
    label: EXAMPLES.label.slice(0, 2), select: EXAMPLES.select.slice(0, 3), deselect: ['deselect'], clear: ['clear the selection', 'delete the labels'],
    reset: ['reset the view'], invert: ['invert the selection'], grow: ['grow the selection by 2'], shrink: ['shrink the selection'], name: ['name the selection site'],
    measure: EXAMPLES.distance.slice(0, 1).concat(['measure the surface area of chain A']), find: ['find clashes', 'show hydrogen bonds between chain A and chain B'], save: EXAMPLES.save, open: ['open 7A4M'], close: EXAMPLES.close, surface: ['surface chain A'],
    contour: ['contour the map at 3 sigma'], clip: EXAMPLES.clip, move: ['move light 1 up 20 Å', 'move the key light to the left'], point: ['point light 1 at the ligand'], raytrace: ['ray trace'], undo: ['undo that'], redo: ['redo']};
  const WHAT = 'chain A · chains A and B · residue 161 · residues 100 to 120 of chain B · A:161 · the ligand · waters · ions · glycans · protein · nucleic acids · ' +
    'model 2 · the map · the selection · everything · everything except chain A · or a specification (#1/A:100-120)';
  // [sentence, its translation] for usage; sentences that are their own translation are left out
  function pairs(list, info) {
    const out = [];
    for (const s of list || []) { const p = parse(s, info); if (p.commands && p.commands.join(' ; ').toLowerCase() !== s.toLowerCase()) out.push([s, p.commands.join(' ; ')]); }
    return out;
  }
  function usage(text, info) {
    const T = stripPrefix(lex(text)); if (!T.length) return null;
    const v = verbOf(T); if (!v) return null;
    const f = FORMS[v.verb] || ['', ''];
    const u = {cmd: v.word, sentence: true, syntax: f[0], about: f[1], examples: [], sentences: pairs(VERB_EXAMPLES[v.verb], info), what: WHAT};
    if (T.length > v.n) Object.assign(u, translation(text, info));
    return u;
  }
  // what a line reads as: {read, short} or {read, error}
  function translation(text, info) {
    const p = parse(text, info);
    return p.commands ? {read: p.read, short: p.commands.join(' ; ')} : {read: p.read, error: p.error};
  }

  // precise commands with no sentence form yet (placements, studio-place)
  // commands with no sentence form (precise only; usage shows the command's own examples): placements (studioplace),
  // nucleotide styles, annotations (studioannot.js; measure has sentences), align and attributes (studioalign / studioattr.js)
  const NO_SENTENCE = ['molecules', 'slab', 'focus', 'move', 'zoom', 'nucleotides', 'marker', 'dots', 'arrow', 'pointer', 'define', 'annotation', 'align',
    'size', 'attribute', 'interface', 'ions', 'layer', 'scene', 'export', 'copy', 'analysis', 'state', 'split', 'run', 'script', 'startup'];   // (state, split: studiostates.js; run, script, startup: studioscript.js; interface: the Interfaces tab's commands, precise only; layer ... sequence: the panels' commands, studio-panel-commands)
  const api = {NO_SENTENCE, parse, isSentence, startsWithVerb, runLine, next, usage, translation, pairs, lex, EXAMPLES, FORMS, WHAT, VERB};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.CelerisStudioSentence = api;
})(typeof window !== 'undefined' ? window : globalThis);
