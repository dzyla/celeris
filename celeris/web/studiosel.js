// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Studio's selection language (docs/studio.md "Selections"): one grammar for the command line, every panel field and
// the selections the scene spec stores, evaluated to a set of atoms (a bitset over the scene's atoms, read per object).
// Pure: no page, no WebGL (tests/test_studiosel.py runs it in node).
//   CelerisStudioSel.parse(text, {mode}) -> node (throws Error with a plain message); mode 'text' (panel fields, the
//     spec: bare chains A, A:30-40 as before) or 'command' (the command line: chains need their /)
//   .prefix(words, {mode}) -> {node, start, end} | null: the first selection in a command's words (end: one past it)
//   .format(node) -> the node's canonical text (parse(format(n)) selects the same atoms)
//   .evaluate(textOrNode, M, {object}) -> AtomSet; M: the scene's atoms (fromTrace builds it from a joined trace)
//   .residuesOf(textOrNode, M, {object}) -> Uint8Array per residue (1: at least one atom selected)
//   .fromTrace(T, {kinds, flags, ss, iface, attr, named, current, objects}) -> M
//   .broaden(set, M) -> {set, level}: the next level up (atoms -> residues -> chains -> models -> all)
//   .levelOf(set, M) -> 'none' | 'atom' | 'residue' | 'chain' | 'model' | 'all'
//   .textOf(set, M, {models}) -> a selection text naming exactly those atoms (whole residues as runs, the rest by atom)
//   .simple(node) -> the command line's older shape {objects, chains, residues, atoms, keyword, not} or null
// Grammar, lowest binding first:
//   expr  := and (('or' | '|') and)*
//   and   := unary (('and' | '&') unary)*
//   unary := ('not' | '~') unary | list           (~A, B: everything but A and B - the spec's older form)
//   list  := item ((',' | a structural word next) item)*
//   item  := ('not' | '~') item | zone | primary
//   zone  := ['atoms' | 'residues'] 'within' D ['of'] item | 'near' D ['of'] item    (residues by default)
//   primary := '(' expr ')' | #1-3/A,B:30-40,ATP@CA,C* | keyword | 'element' N,O | 'copy' 2,3 | NAME op VALUE |
//              $name | 'sel' | (text mode) A | A:30-40 | *:ATP | #1/A:30
(function (root) {
  'use strict';
  // residue kinds: modelgeom.js PROTEIN .. LIGAND (the scene passes its own per residue)
  const K = {PROTEIN: 0, NUCLEIC: 1, WATER: 2, ION: 3, SUGAR: 4, LIGAND: 5};
  const PROTEIN_BB = new Set(['N', 'CA', 'C', 'O', 'OXT']);
  const NUCLEIC_BB = new Set(['P', 'OP1', 'OP2', 'OP3', 'O1P', 'O2P', 'O3P', "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'",
    'O5*', 'C5*', 'C4*', 'O4*', 'C3*', 'O3*', 'C2*', 'O2*', 'C1*']);
  // the keywords: the command line's older ones (studiocmd KEYWORDS) and the scene's (studioscene select) as one table
  const KEYWORDS = {all: 'all', protein: 'protein', nucleic: 'nucleic', ligand: 'ligands', ligands: 'ligands', solvent: 'waters',
    water: 'waters', waters: 'waters', ion: 'ions', ions: 'ions', glycan: 'glycans', glycans: 'glycans', sugar: 'glycans',
    sugars: 'glycans', glycosites: 'glycosites', glycosylation: 'glycosites', peptide: 'peptides', peptides: 'peptides',
    interface: 'interface', sel: 'sel', selected: 'sel', helix: 'helix', helices: 'helix', strand: 'strand', strands: 'strand',
    sheet: 'strand', coil: 'coil', loop: 'coil', backbone: 'backbone', mainchain: 'backbone', sidechain: 'sidechain',
    sidechains: 'sidechain'};
  // the keywords a command may start a selection with (the rest only after and / or / not: 'cartoon helix tube' stays the
  // cartoon's own form)
  const LEAD = new Set(['all', 'protein', 'ligand', 'ligands', 'solvent', 'water', 'waters', 'nucleic', 'sel', 'ions', 'ion', 'glycan',
    'glycans', 'sugar', 'sugars', 'glycosites', 'peptide', 'peptides', 'interface', 'helix', 'helices', 'strand', 'strands', 'coil',
    'backbone', 'mainchain', 'sidechain', 'sidechains']);
  // attributes a comparison reads: the scene's per-residue values by any of their names (more come from M.attr)
  const ATTR_NAMES = {b: 'b', bfactor: 'b', q: 'q', qscore: 'q', cc: 'cc', hydro: 'hydro', hydrophobicity: 'hydro', charge: 'charge',
    resnum: 'resnum', number: 'resnum'};
  const CMP = new Set(['<', '>', '<=', '>=', '=', '==', '!=']);
  const fail = m => { throw new Error(m); };

  // ------------------------------------------------------------------ atom sets
  const POP = new Uint8Array(256);
  for (let i = 1; i < 256; i++) POP[i] = (i & 1) + POP[i >> 1];
  const pop32 = v => POP[v & 255] + POP[(v >>> 8) & 255] + POP[(v >>> 16) & 255] + POP[v >>> 24];
  class AtomSet {
    constructor(n, bits) { this.n = n; this.bits = bits || new Uint32Array((n + 31) >>> 5); }
    static none(n) { return new AtomSet(n); }
    static all(n) { const s = new AtomSet(n); s.bits.fill(0xffffffff); s.trim(); return s; }
    static of(n, list) { const s = new AtomSet(n); for (const i of list) s.add(i); return s; }
    trim() { const r = this.n & 31; if (r && this.bits.length) this.bits[this.bits.length - 1] &= (1 << r) - 1 >>> 0; return this; }
    has(i) { return (this.bits[i >>> 5] >>> (i & 31)) & 1; }
    add(i) { this.bits[i >>> 5] |= 1 << (i & 31); }
    remove(i) { this.bits[i >>> 5] &= ~(1 << (i & 31)); }
    copy() { return new AtomSet(this.n, this.bits.slice()); }
    count() { let c = 0; const b = this.bits; for (let k = 0; k < b.length; k++) if (b[k]) c += pop32(b[k]); return c; }
    empty() { const b = this.bits; for (let k = 0; k < b.length; k++) if (b[k]) return false; return true; }
    or(o) { const a = this.bits, b = o.bits; for (let k = 0; k < a.length; k++) a[k] |= b[k]; return this; }
    and(o) { const a = this.bits, b = o.bits; for (let k = 0; k < a.length; k++) a[k] &= b[k]; return this; }
    andNot(o) { const a = this.bits, b = o.bits; for (let k = 0; k < a.length; k++) a[k] &= ~b[k]; return this; }
    not() { const a = this.bits; for (let k = 0; k < a.length; k++) a[k] = ~a[k]; return this.trim(); }
    equals(o) { if (o.n !== this.n) return false; for (let k = 0; k < this.bits.length; k++) if (this.bits[k] !== o.bits[k]) return false; return true; }
    // the atoms' indices in order
    atoms() {
      const out = new Int32Array(this.count()), b = this.bits; let j = 0;
      for (let k = 0; k < b.length; k++) { let w = b[k]; while (w) { const t = w & -w, i = 31 - Math.clz32(t); out[j++] = (k << 5) + i; w ^= t; } }
      return out;
    }
    forEach(fn) { const b = this.bits; for (let k = 0; k < b.length; k++) { let w = b[k]; while (w) { const t = w & -w; fn((k << 5) + 31 - Math.clz32(t)); w ^= t; } } }
    // residues with at least one atom in the set (1 each), or with all of their atoms (full)
    residues(M, full = false) {
      const out = new Uint8Array(M.nRes), R = M.atomRes;
      if (!full) { this.forEach(i => { out[R[i]] = 1; }); return out; }
      const have = new Int32Array(M.nRes); this.forEach(i => { have[R[i]]++; });
      const tot = M.resAtomCount();
      for (let r = 0; r < M.nRes; r++) out[r] = have[r] && have[r] === tot[r] ? 1 : 0;
      return out;
    }
    // per object: {object, atoms: AtomSet over that object's own atoms (index - atom0), count}
    objects(M) {
      const out = [];
      for (const g of M.objectRanges()) {
        const s = new AtomSet(g.n); let c = 0;
        for (let i = 0; i < g.n; i++) if (this.has(g.atom0 + i)) { s.add(i); c++; }
        if (c) out.push({object: g.object, atoms: s, count: c});
      }
      return out;
    }
  }
  const fromResidues = (M, mask) => {
    const s = new AtomSet(M.nAtoms), R = M.atomRes;
    for (let i = 0; i < M.nAtoms; i++) if (mask[R[i]]) s.add(i);
    return s;
  };

  // ------------------------------------------------------------------ the scene's atoms
  // T: a joined trace (studio.py join_traces: n_atoms, xyz in voxels, apix, res, name, element, residues {key, obj, chain0,
  // num, name, copy, b, q, cc, hydro, charge}); o: kinds (per residue, K's codes), flags {sugar, peptide, site} (per residue),
  // ss() (0 coil, 1 helix, 2 strand per residue), iface() (residues of the chosen interface | null), attr(name) ({values,
  // level: 'residue' | 'atom'} | null), named(name) (a saved selection's text | null), current() (the selection: text or
  // AtomSet), objects (the scene's object count: #N of a map selects nothing)
  function fromTrace(T, o = {}) {
    const R = T.residues, nRes = R.key ? R.key.length : (R.num || []).length;
    let counts = null, ranges = null, byChain = null, resRange = null;
    const M = {
      nAtoms: T.n_atoms, nRes, atomRes: T.res, atomName: T.name || [], atomElement: T.element || [], xyz: T.xyz, apix: T.apix || 1,
      resObj: R.obj || new Uint8Array(nRes), resChain: R.chain0 || R.chain || [], resNum: R.num || [], resName: R.name || [],
      resCopy: R.copy || null, kinds: o.kinds || null, flags: o.flags || {}, nObjects: o.objects,
      ss: o.ss || (() => null), iface: o.iface || (() => null), named: o.named || (() => null), current: o.current || (() => null),
      attr(name) {
        const f = ATTR_NAMES[name];
        if (f === 'resnum') return {level: 'residue', values: Array.from(M.resNum, v => parseInt(v, 10))};
        if (f && R[f] && R[f].some(v => v != null)) return {level: 'residue', values: R[f]};
        return o.attr ? o.attr(name) : null;
      },
      resAtomCount() {
        if (counts) return counts;
        counts = new Int32Array(nRes); for (let i = 0; i < T.n_atoms; i++) counts[T.res[i]]++;
        return counts;
      },
      // each chain's residues (a term naming chains reads only theirs: a long text of many chains stays quick)
      chainIndex() {
        if (byChain) return byChain;
        byChain = new Map();
        for (let r = 0; r < nRes; r++) { const c = String(M.resChain[r]); let l = byChain.get(c); if (!l) byChain.set(c, l = []); l.push(r); }
        return byChain;
      },
      // each residue's atoms first .. end - 1 when every residue's atoms lie together (null otherwise)
      residueAtoms() {
        if (resRange !== null) return resRange || null;
        const first = new Int32Array(nRes).fill(-1), end = new Int32Array(nRes);
        let ok = true;
        for (let i = 0; i < T.n_atoms; i++) { const r = T.res[i]; if (first[r] < 0) first[r] = i; else if (end[r] !== i) { ok = false; break; } end[r] = i + 1; }
        resRange = ok ? {first, end} : false;
        return resRange || null;
      },
      // each object's run of atoms (join_traces keeps an object's atoms together)
      objectRanges() {
        if (ranges) return ranges;
        ranges = [];
        for (let i = 0; i < T.n_atoms; i++) {
          const k = M.resObj[T.res[i]], g = ranges[ranges.length - 1];
          if (g && g.object === k) g.n++; else ranges.push({object: k, atom0: i, n: 1});
        }
        return ranges;
      },
    };
    return M;
  }

  // ------------------------------------------------------------------ tokens
  // a word -> tokens: ( ) ~ & | , and comparisons split off; a comma inside a word belongs to it (/A,B:10,20) unless a
  // space follows it; $"a name" quoted
  function lexWord(w, out, wi) {
    let i = 0, cur = '';
    const push = () => { if (cur) { out.push({t: 'w', v: cur, w: wi}); cur = ''; } };
    while (i < w.length) {
      const c = w[i], two = w.slice(i, i + 2);
      if (c === '$' && !cur && (w[i + 1] === '"' || w[i + 1] === "'")) {
        const q = w[i + 1], j = w.indexOf(q, i + 2);
        if (j < 0) fail(`'${w}': the name after $ has no closing quote`);
        out.push({t: 'w', v: '$' + w.slice(i + 2, j), w: wi, quoted: true}); i = j + 1; continue;
      }
      if (c === '(' || c === ')' || c === '&' || c === '|') { push(); out.push({t: c, w: wi}); i++; continue; }
      if (c === '~' && !cur) { out.push({t: '~', w: wi}); i++; continue; }
      if (two.length === 2 && CMP.has(two)) { push(); out.push({t: 'cmp', v: two, w: wi}); i += 2; continue; }
      if (c === '<' || c === '>' || c === '=') { push(); out.push({t: 'cmp', v: c, w: wi}); i++; continue; }
      if (c === ',' && (i === w.length - 1 || !cur)) { push(); out.push({t: ',', w: wi}); i++; continue; }
      cur += c; i++;
    }
    push();
  }
  // a text -> words (spaces; "quoted" kept together) -> tokens
  function wordsOf(text) {
    const out = [], re = /\$"[^"]*"|\$'[^']*'|\S+/g;
    let m;
    // (a residue range written with spaces, A:30 - 40, as the scene's older reader took it)
    const s = String(text || '').replace(/:(-?\d+[A-Za-z]?)(?:\s+-\s*|\s*-\s+)(-?\d+[A-Za-z]?)/g, ':$1-$2');
    while ((m = re.exec(s))) out.push(m[0]);
    return out;
  }
  function lex(words) { const out = []; words.forEach((w, i) => lexWord(w, out, i)); return out; }

  // ------------------------------------------------------------------ parser
  const isNum = v => /^-?\d+(\.\d+)?$/.test(String(v));
  const STRUCT = /^[#/:@]/;
  const HEX_WORD = /^#([0-9a-f]{6}|(?=[0-9]*[a-f])[0-9a-f]{3})$/i;       // (#ff0000: a colour, not a model)
  const CHAIN_RE = /^[A-Za-z0-9*?]{1,4}(?:-[A-Za-z0-9*?]{1,10})?$/;
  const ATOM_RE = /^[A-Za-z0-9'"*?]{1,6}$/;
  const RES_NUM = /^(-?\d+)([A-Za-z]?)$/;
  const RES_RANGE = /^(-?\d+|start)([A-Za-z]?)-(-?\d+|end)([A-Za-z]?)$/i;
  const RES_NAME = /^[A-Za-z*?][A-Za-z0-9*?]{0,3}$/;
  function residueItem(x, where) {
    if (RES_NUM.test(x) || RES_RANGE.test(x) || RES_NAME.test(x)) return x;
    return fail(`'${where}': residues are numbers (161, 100A), ranges (100-120, 188-end) or names (ATP)`);
  }
  // one structural word: [#models][/chains][:residues][@atoms]; a comma before # or / starts another (#1/A,#2/B)
  function hierWord(word, mode) {
    const parts = word.split(/,(?=[#/])/);
    if (parts.length > 1) return {k: 'list', a: parts.map(p => hierWord(p, mode))};
    const m = /^(?:#([^/:@]*))?(?:\/([^:@]*))?(?::([^@]*))?(?:@(.*))?$/.exec(word);
    if (!m || !(m[1] != null || m[2] != null || m[3] != null || m[4] != null))
      fail(`'${word}' is not a selection: use #1, #1/A, /A:100-120, :ATP, #1/A:161@NZ, protein, helix or all`);
    const list = (x, name) => { if (x == null) return null; const l = x.split(',').filter(Boolean); if (!l.length) fail(`'${word}': ${name} are missing after its sign`); return l; };
    let models = null;
    if (m[1] != null) {
      models = [];
      for (const p of list(m[1], 'model numbers')) {
        if (p === '*') { models = null; break; }
        const r = /^(\d+)(?:-(\d+))?$/.exec(p);
        if (!r) fail(`'#${m[1]}': model numbers are 1, 2, ... or ranges 1-3`);
        const a = +r[1], b = r[2] ? +r[2] : a;
        // (#0: a closed model's in the scene's texts - it selects nothing; typed, it is refused)
        if (a < 1 || b < 1) { if (mode === 'text' && a === 0 && b === 0) { models.push(-1); continue; } fail(`'#${m[1]}': models are numbered from 1`); }
        for (let k = Math.min(a, b); k <= Math.max(a, b); k++) models.push(k - 1);
      }
    }
    // (#1/protein: the scene's older form - that model's protein)
    if (m[2] != null && m[3] == null && m[4] == null && Object.hasOwn(KEYWORDS, m[2].toLowerCase()) && m[1] != null)
      return {k: 'and', a: [{k: 'h', models, chains: null, residues: null, atoms: null}, {k: 'kw', name: KEYWORDS[m[2].toLowerCase()]}]};
    const chains = list(m[2], 'chain names');
    for (const c of chains || []) if (!CHAIN_RE.test(c)) fail(`'/${m[2]}': chains are names such as A, AB or A-2 (a copy)`);
    const residues = list(m[3], 'residues');
    for (const r of residues || []) residueItem(r, ':' + m[3]);
    const atoms = list(m[4], 'atom names');
    for (const a of atoms || []) if (!ATOM_RE.test(a)) fail(`'@${m[4]}': atom names such as CA, NZ, O5' or C*`);
    return {k: 'h', models, chains, residues, atoms};
  }
  // a bare word of the older text form: chain[:residues][@atoms] items, commas between them (A, A:30-40, *:ATP, A:ATP)
  function legacyWord(word) {
    const items = [];
    for (const raw of word.split(',')) {
      const it = raw.trim(); if (!it) continue;
      const last = items[items.length - 1];          // (A:161@NZ,CE: CE another atom of the item before)
      if (last && last.atoms && !/[:/#]/.test(it) && ATOM_RE.test(it)) { last.atoms.push(it); continue; }
      const kw = it.toLowerCase();                   // (protein,water: the older reader's items, keywords too)
      if (kw === '*' || kw === 'all') { items.push({k: 'kw', name: 'all'}); continue; }
      if (Object.hasOwn(KEYWORDS, kw)) { items.push({k: 'kw', name: KEYWORDS[kw]}); continue; }
      const m = /^([A-Za-z0-9*?]{1,4}(?:-[A-Za-z0-9*?]{1,10})?)(?::([^@]+))?(?:@(.+))?$/.exec(it);
      if (!m) fail(`'${it}' is not a selection: use A (a chain), A:30-40, A:ATP, protein, ligand or all`);
      const res = m[2] != null ? [residueItem(m[2], it)] : null;
      items.push({k: 'h', models: null, chains: m[1] === '*' ? null : [m[1]], residues: res, atoms: m[3] != null ? m[3].split(',').filter(Boolean) : null,
        any: m[1] === '*' && !res && m[3] == null});
    }
    if (!items.length) fail(`'${word}' is not a selection`);
    return items.length === 1 ? items[0] : {k: 'list', a: items};
  }

  function Parser(toks, mode) {
    let p = 0;
    const peek = (o = 0) => toks[p + o], low = t => (t && t.t === 'w' ? t.v.toLowerCase() : null);
    const isWord = (t, ...ws) => t && t.t === 'w' && ws.includes(t.v.toLowerCase());
    function expr() {
      const a = [and()];
      while (peek() && (peek().t === '|' || isWord(peek(), 'or'))) { p++; a.push(and()); }
      return a.length === 1 ? a[0] : {k: 'or', a};
    }
    function and() {
      const a = [unary()];
      while (peek() && (peek().t === '&' || isWord(peek(), 'and'))) { p++; a.push(unary()); }
      return a.length === 1 ? a[0] : {k: 'and', a};
    }
    function unary() {
      if (peek() && (peek().t === '~' || isWord(peek(), 'not'))) { p++; return {k: 'not', a: unary()}; }
      return list();
    }
    // a structural word next (#, /, :, @ - not a colour such as #ff0000), with no operator before it: another item - in a
    // panel's field or the scene's text only; on the command line it is the command's next argument (interface show #1
    // /A /B, volume #1 color zone #2/A)
    const structNext = () => { const t = peek(); return mode !== 'command' && t && t.t === 'w' && !t.quoted && STRUCT.test(t.v) && !/^#([0-9a-f]{3}|[0-9a-f]{6})$/i.test(t.v); };
    function list() {
      const a = [item()];
      for (;;) {
        if (peek() && peek().t === ',') { p++; if (!peek()) break; a.push(item()); continue; }
        if (structNext()) { a.push(item()); continue; }
        break;
      }
      return a.length === 1 ? a[0] : {k: 'list', a};
    }
    function number(what) {
      const t = peek();
      if (!t || t.t !== 'w' || !isNum(t.v)) fail(`${what}: a distance in Å expected${t && t.t === 'w' ? `, not '${t.v}'` : ''}`);
      p++; return +t.v;
    }
    function item() {
      const t = peek();
      if (!t) fail('the selection ends too early');
      if (t.t === '~' || isWord(t, 'not')) { p++; return {k: 'not', a: item()}; }
      const lw = low(t);
      if (lw === 'within' || lw === 'near' || ((lw === 'atoms' || lw === 'residues') && isWord(peek(1), 'within'))) {
        let level = 'residue';
        if (lw === 'atoms' || lw === 'residues') { level = lw === 'atoms' ? 'atom' : 'residue'; p++; }
        p++;
        const d = number(lw === 'near' ? 'near' : 'within');
        if (d < 0 || d > 200) fail(`within: ${d} Å is outside 0 .. 200`);
        if (isWord(peek(), 'of')) p++;
        if (!peek()) fail(`within ${d}: of what? (within ${d} of :ATP)`);
        return {k: 'zone', d, level, of: item()};
      }
      return primary();
    }
    function primary() {
      const t = peek();
      if (t.t === '(') {
        p++; const e = expr();
        if (!peek() || peek().t !== ')') fail('a ( has no closing )');
        p++; return e;
      }
      if (t.t !== 'w') fail(`'${t.v || t.t}' cannot start a selection here`);
      const v = t.v, lw = v.toLowerCase();
      // NAME op VALUE: an attribute compared (b > 50, q<0.5, resnum >= 100)
      if (peek(1) && peek(1).t === 'cmp' && !STRUCT.test(v)) {
        const op = peek(1).v, val = peek(2);
        if (!val || val.t !== 'w' || !isNum(val.v)) fail(`${v} ${op}: a number expected after it`);
        if (!/^[A-Za-z_][\w.]*$/.test(v)) fail(`'${v}' is not an attribute's name`);
        p += 3; return {k: 'attr', name: lw, op: op === '==' ? '=' : op, value: +val.v};
      }
      if (v.startsWith('$')) {
        const nm = v.slice(1);
        if (!nm) fail("'$': a saved selection's name after it ($site)");
        p++; return {k: 'named', name: nm};
      }
      if (STRUCT.test(v) && !HEX_WORD.test(v)) { p++; return hierWord(v, mode); }
      if (lw === 'element' || lw === 'elements') {
        const n = peek(1);
        if (!n || n.t !== 'w' || !/^[A-Za-z]{1,2}(,[A-Za-z]{1,2})*$/.test(n.v)) fail('element: one or more element symbols after it (element N,O)');
        p += 2; return {k: 'elem', list: n.v.split(',').map(x => x.toUpperCase())};
      }
      if (lw === 'copy' || lw === 'copies') {
        const n = peek(1);
        if (!n || n.t !== 'w' || !/^\d+(-\d+)?(,\d+(-\d+)?)*$/.test(n.v)) fail('copy: copy numbers after it (copy 2, copy 2-5)');
        const list = [];
        for (const x of n.v.split(',')) { const [a, b] = x.split('-').map(Number); for (let k = Math.min(a, b ?? a); k <= Math.max(a, b ?? a); k++) list.push(k); }
        p += 2; return {k: 'copy', list};
      }
      if (lw === '*') { p++; return {k: 'kw', name: 'all'}; }
      if (Object.hasOwn(KEYWORDS, lw)) { p++; return {k: 'kw', name: KEYWORDS[lw]}; }
      if (mode === 'text') { p++; return legacyWord(v); }
      return fail(`'${v}' is not an atom specification: chains need their / (/A), residues their : (:100-120), atoms their @ (@CA)`);
    }
    return {
      all() { const e = expr(); if (p < toks.length) { const t = toks[p]; fail(`'${t.v || t.t}' is not understood here: join selections with and, or, not`); } return e; },
      // the longest selection from here that ends at a word's end (a command's words follow)
      prefix() { const e = expr(); return {e, p}; },
      get pos() { return p; },
    };
  }
  const PARSED = new Map();          // (text -> node: the scene asks for the same few texts at every draw)
  function parse(text, {mode = 'text'} = {}) {
    const key = mode + '\u0001' + text, hit = PARSED.get(key);
    if (hit) return hit;
    const words = wordsOf(text);
    if (!words.length) fail('the selection is empty');
    const node = Parser(lex(words), mode).all();
    if (PARSED.size > 500) PARSED.clear();
    PARSED.set(key, node);
    return node;
  }
  // can a command's word start a selection? (the older rule - #, /, :, @, ~ or a keyword - with ( $ not and the new keywords)
  function leads(w, words, i) {
    const s = String(w), lw = s.toLowerCase();
    if (HEX_WORD.test(s)) return false;
    if (/^[#/:@~($]/.test(s)) return true;
    if (LEAD.has(lw) || lw === 'not') return true;
    if (lw === 'within' || lw === 'element' || lw === 'copy') return true;
    if (lw === 'atoms' || lw === 'residues') return String(words[i + 1] || '').toLowerCase() === 'within';
    const nx = String(words[i + 1] || '');
    // (an attribute of the model by its name - plddt > 80 - when an operator other than = follows it)
    return /^[A-Za-z_]\w*$/.test(s) && (Object.hasOwn(ATTR_NAMES, lw) ? /^(<|>|<=|>=|=|==|!=)/.test(nx) : /^(<|>|<=|>=|==|!=)-?[\d.]*$/.test(nx))
      || /^[A-Za-z_]\w*(<|>|<=|>=|==|!=|=)-?[\d.]+$/.test(s) && Object.hasOwn(ATTR_NAMES, s.split(/[<>=!]/)[0].toLowerCase());
  }
  // the first selection in a command's words: {node, start, end} (words start .. end - 1), or null. A word that starts with
  // #, /, : or @ and does not read is an error; a keyword that does not read is a word of the command (color element).
  function prefix(words, {mode = 'command'} = {}) {
    for (let i = 0; i < words.length; i++) {
      if (!leads(words[i], words, i)) continue;
      const toks = [];
      for (let j = i; j < words.length; j++) lexWord(String(words[j]), toks, j);
      let r = null, err = null;
      try { r = Parser(toks, mode).prefix(); } catch (e) { err = e; }
      const structural = /^[#/:@~($]/.test(String(words[i]));
      // (a keyword's selection left open - protein and, (protein: an error too, not a word of the command)
      if (err) { if (structural || /ends too early|no closing/.test(err.message)) throw err; continue; }
      // (the selection ends at a word's end: the next token is the first of a word)
      let end;
      if (r.p >= toks.length) end = words.length;
      else {
        const t = toks[r.p], prev = toks[r.p - 1];
        if (prev && prev.w === t.w) {
          if (structural) fail(`'${words[t.w]}' is not understood here`);
          continue;
        }
        end = t.w;
      }
      return {node: r.e, start: i, end, text: words.slice(i, end).join(' ')};
    }
    return null;
  }

  // ------------------------------------------------------------------ canonical text
  function format(n, top = true) {
    switch (n.k) {
      case 'or': return (top ? '' : '(') + n.a.map(x => format(x, false)).join(' or ') + (top ? '' : ')');
      case 'and': return (top ? '' : '(') + n.a.map(x => format(x, false)).join(' and ') + (top ? '' : ')');
      case 'list': return (top ? '' : '(') + n.a.map(x => format(x, false)).join(', ') + (top ? '' : ')');
      case 'not': return 'not ' + format(n.a, false);
      case 'zone': return `${n.level === 'atom' ? 'atoms ' : ''}within ${n.d} of ${format(n.of, false)}`;
      case 'kw': return n.name;
      case 'elem': return 'element ' + n.list.join(',');
      case 'copy': return 'copy ' + n.list.join(',');
      case 'attr': return `${n.name} ${n.op} ${n.value}`;
      case 'named': return /^[\w.-]+$/.test(n.name) ? '$' + n.name : `$"${n.name}"`;
      case 'h': {
        if (n.any) return 'all';
        let s = '';
        if (n.models) s += '#' + n.models.map(k => k + 1).join(',');
        if (n.chains) s += '/' + n.chains.join(',');
        if (n.residues) s += ':' + n.residues.join(',');
        if (n.atoms) s += '@' + n.atoms.join(',');
        return s || 'all';
      }
    }
    return fail('not a selection');
  }

  // ------------------------------------------------------------------ evaluation
  const wild = s => (/[*?]/.test(s) ? new RegExp('^' + s.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*').replace(/\?/g, '.') + '$', 'i') : null);
  // a residue item -> test of (num, name): 100 (with its insertions), 100A, 100-120, 188-end, ATP, LY*
  function residueTest(x) {
    const up = v => String(v || '').toUpperCase(), TOP = '\uffff';
    let m = RES_NUM.exec(x);
    if (m) { const a = +m[1], ic = up(m[2]); return num => { const t = /^\s*(-?\d+)\s*([A-Za-z]?)/.exec(String(num)); return !!t && +t[1] === a && (!ic || up(t[2]) === ic); }; }
    m = RES_RANGE.exec(x);
    if (m) {
      const lo = m[1].toLowerCase() === 'start' ? [-Infinity, ''] : [+m[1], up(m[2])];
      const hi = m[3].toLowerCase() === 'end' ? [Infinity, TOP] : [+m[3], up(m[4]) || TOP];
      const le = (p, q) => p[0] < q[0] || (p[0] === q[0] && p[1] <= q[1]);
      const [A, B] = le(lo, hi) ? [lo, hi] : [[hi[0], hi[1] === TOP ? '' : hi[1]], [lo[0], lo[1] || TOP]];
      return num => { const t = /^\s*(-?\d+)\s*([A-Za-z]?)/.exec(String(num)); if (!t) return false; const k = [+t[1], up(t[2])]; return le(A, k) && le(k, B); };
    }
    const w = wild(x), nm = up(x);
    return (num, name) => (w ? w.test(String(name)) : up(name) === nm);
  }
  function evalH(n, M, scope) {
    const nR = M.nRes, picked = [];
    const models = n.models ? new Set(n.models) : null;
    const chainT = n.chains ? n.chains.map(c => { const w = wild(c); return w ? (x => w.test(x)) : (x => x === c); }) : null;
    const resT = n.residues ? n.residues.map(residueTest) : null;
    const test = r => {
      const o = M.resObj[r];
      if (models ? !models.has(o) : (scope != null && o !== scope)) return false;
      if (chainT) { const c = String(M.resChain[r]); if (!chainT.some(t => t(c))) return false; }
      if (resT) { const nu = M.resNum[r], nm = M.resName[r]; if (!resT.some(t => t(nu, nm))) return false; }
      return true;
    };
    // (chains named without wildcards: only their residues are read)
    if (n.chains && M.chainIndex && !n.chains.some(c => wild(c))) {
      const idx = M.chainIndex(), seen = new Set();
      for (const c of n.chains) if (!seen.has(c)) { seen.add(c); for (const r of idx.get(c) || []) if (test(r)) picked.push(r); }
    } else for (let r = 0; r < nR; r++) if (test(r)) picked.push(r);
    const tests = n.atoms ? n.atoms.map(a => { const w = wild(a); return w ? (x => w.test(x)) : (x => x === a); }) : null;
    const s = new AtomSet(M.nAtoms), N = M.atomName, RR = M.residueAtoms ? M.residueAtoms() : null;
    const take = i => { if (!tests) s.add(i); else { const nm = String(N[i] || ''); if (tests.some(t => t(nm))) s.add(i); } };
    if (RR && picked.length < nR / 4) { for (const r of picked) for (let i = RR.first[r]; i >= 0 && i < RR.end[r]; i++) take(i); return s; }
    const mask = new Uint8Array(nR); for (const r of picked) mask[r] = 1;
    const R = M.atomRes;
    for (let i = 0; i < M.nAtoms; i++) if (mask[R[i]]) take(i);
    return s;
  }
  function scopeMask(M, scope) {
    if (scope == null) return AtomSet.all(M.nAtoms);
    const m = new Uint8Array(M.nRes); for (let r = 0; r < M.nRes; r++) if (M.resObj[r] === scope) m[r] = 1;
    return fromResidues(M, m);
  }
  function kindMask(M, name) {
    const nR = M.nRes, out = new Uint8Array(nR), Kd = M.kinds, F = M.flags || {};
    const need = () => { if (!Kd) fail(`${name}: the scene's residue kinds are not known`); return Kd; };
    const flag = f => { const a = F[f]; if (a) for (let r = 0; r < nR; r++) out[r] = a[r] ? 1 : 0; return out; };
    switch (name) {
      case 'protein': { const k = need(); for (let r = 0; r < nR; r++) out[r] = k[r] === K.PROTEIN ? 1 : 0; return out; }
      case 'nucleic': { const k = need(); for (let r = 0; r < nR; r++) out[r] = k[r] === K.NUCLEIC ? 1 : 0; return out; }
      case 'waters': { const k = need(); for (let r = 0; r < nR; r++) out[r] = k[r] === K.WATER ? 1 : 0; return out; }
      case 'ions': { const k = need(); for (let r = 0; r < nR; r++) out[r] = k[r] === K.ION ? 1 : 0; return out; }
      case 'ligands': { const k = need(), sg = F.sugar; for (let r = 0; r < nR; r++) out[r] = k[r] === K.LIGAND || k[r] === K.ION || k[r] === K.SUGAR || (sg && sg[r]) ? 1 : 0; return out; }
      case 'glycans': { if (F.sugar) return flag('sugar'); const k = need(); for (let r = 0; r < nR; r++) out[r] = k[r] === K.SUGAR ? 1 : 0; return out; }
      case 'glycosites': return flag('site');
      case 'peptides': return flag('peptide');
      case 'interface': { const m = M.iface(); if (m) for (let r = 0; r < nR; r++) out[r] = m[r] ? 1 : 0; return out; }
      case 'helix': case 'strand': case 'coil': {
        const ss = M.ss(), k = need(), want = name === 'helix' ? 1 : name === 'strand' ? 2 : 0;
        for (let r = 0; r < nR; r++) out[r] = k[r] === K.PROTEIN && (ss ? ss[r] : 0) === want ? 1 : 0;
        return out;
      }
    }
    return null;
  }
  function evaluateNode(n, M, scope, depth) {
    if (depth > 40) fail('the selection nests too deeply (a saved selection naming itself?)');
    switch (n.k) {
      case 'or': case 'list': { const s = AtomSet.none(M.nAtoms); for (const x of n.a) s.or(evaluateNode(x, M, scope, depth + 1)); return s; }
      case 'and': { let s = null; for (const x of n.a) { const v = evaluateNode(x, M, scope, depth + 1); s = s ? s.and(v) : v; } return s; }
      case 'not': return scopeMask(M, scope).andNot(evaluateNode(n.a, M, scope, depth + 1));
      case 'h': return n.any ? scopeMask(M, scope) : evalH(n, M, scope);
      case 'zone': return zone(evaluateNode(n.of, M, scope, depth + 1), M, n.d, n.level);
      case 'elem': {
        const want = new Set(n.list), s = new AtomSet(M.nAtoms), E = M.atomElement, sc = scopeMask(M, scope);
        for (let i = 0; i < M.nAtoms; i++) if (want.has(String(E[i] || '').trim().toUpperCase())) s.add(i);
        return s.and(sc);
      }
      case 'copy': {
        const want = new Set(n.list), C = M.resCopy, m = new Uint8Array(M.nRes);
        for (let r = 0; r < M.nRes; r++) m[r] = want.has(C && C[r] != null ? +C[r] : 1) ? 1 : 0;
        return fromResidues(M, m).and(scopeMask(M, scope));
      }
      case 'attr': {
        const a = M.attr(n.name);
        if (!a) fail(`${n.name}: no such attribute in this scene (b, q, cc, hydrophobicity, charge, resnum or an attribute of the model)`);
        const v = a.values, c = {'<': (x, y) => x < y, '>': (x, y) => x > y, '<=': (x, y) => x <= y, '>=': (x, y) => x >= y,
          '=': (x, y) => x === y, '!=': (x, y) => x !== y}[n.op];
        if (a.level === 'atom') {
          const s = new AtomSet(M.nAtoms);
          for (let i = 0; i < M.nAtoms; i++) if (v[i] != null && c(+v[i], n.value)) s.add(i);
          return s.and(scopeMask(M, scope));
        }
        const m = new Uint8Array(M.nRes);
        for (let r = 0; r < M.nRes; r++) m[r] = v[r] != null && isFinite(v[r]) && c(+v[r], n.value) ? 1 : 0;
        return fromResidues(M, m).and(scopeMask(M, scope));
      }
      case 'named': {
        const t = M.named(n.name);
        if (t == null) fail(`$${n.name}: no saved selection of that name`);
        return evaluateNode(typeof t === 'string' ? parse(t) : t, M, scope, depth + 1);
      }
      case 'kw': {
        if (n.name === 'all') return scopeMask(M, scope);
        if (n.name === 'sel') {
          const c = M.current();
          if (c == null || c === '') return AtomSet.none(M.nAtoms);
          return c instanceof AtomSet ? c.copy() : evaluateNode(parse(String(c)), M, null, depth + 1);
        }
        if (n.name === 'backbone' || n.name === 'sidechain') {
          const Kd = M.kinds, s = new AtomSet(M.nAtoms), R = M.atomRes, N = M.atomName, bb = n.name === 'backbone';
          if (!Kd) fail(`${n.name}: the scene's residue kinds are not known`);
          for (let i = 0; i < M.nAtoms; i++) {
            const k = Kd[R[i]], nm = String(N[i] || '');
            if (k === K.PROTEIN) { if (PROTEIN_BB.has(nm) === bb) s.add(i); }
            else if (k === K.NUCLEIC) { if (NUCLEIC_BB.has(nm) === bb) s.add(i); }
          }
          return s.and(scopeMask(M, scope));
        }
        const m = kindMask(M, n.name);
        if (!m) fail(`'${n.name}' is not a keyword`);
        return fromResidues(M, m).and(scopeMask(M, scope));
      }
    }
    return fail('not a selection');
  }
  function evaluate(x, M, {object = null, mode = 'text'} = {}) {
    const n = typeof x === 'string' ? parse(x, {mode}) : x;
    return evaluateNode(n, M, object, 0);
  }
  // the residues a selection takes (1: at least one atom), worked per residue when the selection never names atoms -
  // every set in it is then whole residues, and the residue algebra gives the same residues as the atoms' (a capsid's
  // 2.4 M atoms: one pass per residue, not per atom); else from the atoms
  const readsSel = n => !!n && ((n.k === 'kw' && n.name === 'sel') || n.k === 'named' || readsSel(n.of)
    || (n.a && (Array.isArray(n.a) ? n.a.some(readsSel) : readsSel(n.a))));
  function residuesOf(x, M, {object = null, mode = 'text'} = {}) {
    const n = typeof x === 'string' ? parse(x, {mode}) : x;
    if (atomic(n) || readsSel(n)) return evaluateNode(n, M, object, 0).residues(M);
    return resNode(n, M, object);
  }
  function resScope(M, scope) {
    const m = new Uint8Array(M.nRes);
    for (let r = 0; r < M.nRes; r++) m[r] = scope == null || M.resObj[r] === scope ? 1 : 0;
    return m;
  }
  function resNode(n, M, scope) {
    const nR = M.nRes;
    switch (n.k) {
      case 'or': case 'list': { const m = new Uint8Array(nR); for (const x of n.a) { const v = resNode(x, M, scope); for (let r = 0; r < nR; r++) m[r] |= v[r]; } return m; }
      case 'and': { let m = null; for (const x of n.a) { const v = resNode(x, M, scope); if (!m) m = v; else for (let r = 0; r < nR; r++) m[r] &= v[r]; } return m; }
      case 'not': { const m = resScope(M, scope), v = resNode(n.a, M, scope); for (let r = 0; r < nR; r++) if (v[r]) m[r] = 0; return m; }
      case 'h': {
        if (n.any) return resScope(M, scope);
        const m = new Uint8Array(nR), models = n.models ? new Set(n.models) : null;
        const chainT = n.chains ? n.chains.map(c => { const w = wild(c); return w ? (x => w.test(x)) : (x => x === c); }) : null;
        const resT = n.residues ? n.residues.map(residueTest) : null;
        for (let r = 0; r < nR; r++) {
          const o = M.resObj[r];
          if (models ? !models.has(o) : (scope != null && o !== scope)) continue;
          if (chainT) { const c = String(M.resChain[r]); if (!chainT.some(t => t(c))) continue; }
          if (resT) { const nu = M.resNum[r], nm = M.resName[r]; if (!resT.some(t => t(nu, nm))) continue; }
          m[r] = 1;
        }
        // (a residue without atoms is never selected: the atoms' sets have none of it)
        const c = M.resAtomCount(); for (let r = 0; r < nR; r++) if (!c[r]) m[r] = 0;
        return m;
      }
      case 'kw': {
        const m = n.name === 'all' ? new Uint8Array(nR).fill(1) : kindMask(M, n.name);
        if (!m) fail(`'${n.name}' is not a keyword`);
        const sc = resScope(M, scope), c = M.resAtomCount();
        for (let r = 0; r < nR; r++) m[r] = m[r] && sc[r] && c[r] ? 1 : 0;
        return m;
      }
    }
    return evaluateNode(n, M, scope, 0).residues(M);        // (zones, copies, attributes: from the atoms)
  }
  // atoms within d A of the set (atoms), or residues with such an atom (residue)
  function zone(src, M, d, level) {
    const out = new AtomSet(M.nAtoms), X = M.xyz, dv = d / (M.apix || 1), cell = Math.max(dv, 1e-3), list = src.atoms();
    if (!list.length) return out;
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const i of list) for (let a = 0; a < 3; a++) { const v = X[3 * i + a]; if (v < lo[a]) lo[a] = v; if (v > hi[a]) hi[a] = v; }
    for (let a = 0; a < 3; a++) { lo[a] -= dv; hi[a] += dv; }
    const nx = Math.floor((hi[0] - lo[0]) / cell) + 1, ny = Math.floor((hi[1] - lo[1]) / cell) + 1, nz = Math.floor((hi[2] - lo[2]) / cell) + 1;
    const grid = new Map(), key = (x, y, z) => (x * ny + y) * nz + z, ci = (v, a) => Math.floor((v - lo[a]) / cell);
    for (const i of list) { const k = key(ci(X[3 * i], 0), ci(X[3 * i + 1], 1), ci(X[3 * i + 2], 2)); const L = grid.get(k); if (L) L.push(i); else grid.set(k, [i]); }
    const d2 = dv * dv;
    for (let i = 0; i < M.nAtoms; i++) {
      if (src.has(i)) { out.add(i); continue; }
      const x = X[3 * i], y = X[3 * i + 1], z = X[3 * i + 2];
      if (x < lo[0] || x > hi[0] || y < lo[1] || y > hi[1] || z < lo[2] || z > hi[2]) continue;
      const gx = ci(x, 0), gy = ci(y, 1), gz = ci(z, 2);
      search: for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) {
        const u = gx + a, v = gy + b, w = gz + c;
        if (u < 0 || v < 0 || w < 0 || u >= nx || v >= ny || w >= nz) continue;
        const L = grid.get(key(u, v, w)); if (!L) continue;
        for (const j of L) { const dx = x - X[3 * j], dy = y - X[3 * j + 1], dz = z - X[3 * j + 2]; if (dx * dx + dy * dy + dz * dz <= d2) { out.add(i); break search; } }
      }
    }
    return level === 'atom' ? out : fromResidues(M, out.residues(M));
  }

  // ------------------------------------------------------------------ levels
  const LEVELS = ['atom', 'residue', 'chain', 'model', 'all'];
  function groupOf(M, level) {         // residue -> group id at that level
    const g = new Int32Array(M.nRes), ids = new Map();
    for (let r = 0; r < M.nRes; r++) {
      const k = level === 'residue' ? r : level === 'chain' ? M.resObj[r] + '/' + M.resChain[r] : level === 'model' ? M.resObj[r] : 0;
      let id = ids.get(k); if (id == null) { id = ids.size; ids.set(k, id); } g[r] = id;
    }
    return {g, n: ids.size};
  }
  // every group the set touches, whole?
  function whole(set, M, level) {
    const {g, n} = groupOf(M, level), have = new Int32Array(n), tot = new Int32Array(n), R = M.atomRes;
    for (let i = 0; i < M.nAtoms; i++) { const k = g[R[i]]; tot[k]++; if (set.has(i)) have[k]++; }
    for (let k = 0; k < n; k++) if (have[k] && have[k] !== tot[k]) return false;
    return true;
  }
  function grow(set, M, level) {
    const {g, n} = groupOf(M, level), hit = new Uint8Array(n), R = M.atomRes, out = new AtomSet(M.nAtoms);
    set.forEach(i => { hit[g[R[i]]] = 1; });
    for (let i = 0; i < M.nAtoms; i++) if (hit[g[R[i]]]) out.add(i);
    return out;
  }
  function levelOf(set, M) {
    if (set.empty()) return 'none';
    if (set.count() === M.nAtoms) return 'all';
    for (const l of ['model', 'chain', 'residue']) if (whole(set, M, l)) return l;
    return 'atom';
  }
  // the next level up: a set of partial residues -> those residues whole -> their chains -> models -> everything
  function broaden(set, M) {
    const now = levelOf(set, M);
    if (now === 'none' || now === 'all') return {set: set.copy(), level: now};
    for (let k = LEVELS.indexOf(now) + 1; k < LEVELS.length; k++) {
      const l = LEVELS[k], s = l === 'all' ? AtomSet.all(M.nAtoms) : grow(set, M, l);
      if (!s.equals(set)) return {set: s, level: l};
    }
    return {set: set.copy(), level: now};
  }

  // ------------------------------------------------------------------ a set as text
  // whole residues as runs per chain (A:30-40 - #N/ when the scene has several models), residues in part by their atoms
  // (/A:161@NZ,CE); the text selects exactly the set
  function textOf(set, M, {models = 2} = {}) {
    if (set.empty()) return '';
    if (set.count() === M.nAtoms) return 'all';
    const R = M.atomRes, N = M.atomName, nR = M.nRes, have = new Int32Array(nR), tot = M.resAtomCount();
    const names = new Map();                          // (residue -> its selected atoms' names, in the atoms' order)
    set.forEach(i => { const r = R[i]; have[r]++; if (!names.has(r)) names.set(r, []); names.get(r).push(String(N[i])); });
    const key = r => (models > 1 ? `#${M.resObj[r] + 1}/` : '') + M.resChain[r];
    // (r follows o in a run: the next number, or the same number with a later insertion code - 10, 10A, 10B, 11; a
    // range runs through the numbers in that order, so residues out of it - 10B before 10A - end the run)
    const idOf = r => { const t = /^\s*(-?\d+)\s*([A-Za-z]?)/.exec(String(M.resNum[r])); return t ? [+t[1], t[2].toUpperCase()] : null; };
    const num = r => String(M.resNum[r]).trim(), next = (o, r) => {
      const a = idOf(o), b = idOf(r); if (!a || !b) return false;
      return (b[0] === a[0] && b[1] > a[1]) || (b[0] === a[0] + 1 && (b[1] === '' || a[1] === ''));
    };
    // residues taken in part: by their atoms' names, neighbours in a chain with the same names as one range - a whole
    // residue between them whose atoms all have those names joins it (/A:1-300@N,CA,C,O: a chain's backbone, glycines
    // too, in one term)
    const pruns = [], popen = new Map(), absorbed = new Uint8Array(nR);
    for (let r = 0; r < nR; r++) {
      const k = key(r);
      if (!have[r]) { popen.delete(k); continue; }
      const whole = have[r] === tot[r], nm = names.get(r), o = popen.get(k);
      if (o && o[1] === r - 1 && next(o[1], r) && (whole ? nm.every(x => o[4].has(x)) : nm.join(',') === o[3])) { o[1] = r; if (whole) absorbed[r] = 1; continue; }
      if (whole) { popen.delete(k); continue; }
      const x = [r, r, k, nm.join(','), new Set(nm)]; popen.set(k, x); pruns.push(x);
    }
    // whole residues: runs in each chain's own order, their ends as numbered
    const out = [], open = new Map();
    for (let r = 0; r < nR; r++) {
      const k = key(r);
      if (have[r] && have[r] === tot[r] && !absorbed[r]) {
        const o = open.get(k);
        if (o && next(o[1], r)) o[1] = r; else { const x = [r, r, k]; open.set(k, x); out.push(x); }
      } else open.delete(k);
    }
    const text = out.map(([a, b, k]) => `${k}:${a === b ? num(a) : num(a) + '-' + num(b)}`);
    for (const [a, b, k, nm] of pruns) {
      const kk = k.startsWith('#') ? k : '/' + k;
      text.push(`${kk}:${a === b ? num(a) : num(a) + '-' + num(b)}@${nm}`);
    }
    return text.join(', ');
  }

  // ------------------------------------------------------------------ the command line's older shape
  // a node that the command line's earlier parser could have made: {objects, chains, residues, atoms, keyword, not}; else null
  function simple(n) {
    let not = false;
    if (n.k === 'not') { not = true; n = n.a; }
    if (n.k === 'kw') {
      if (not && n.name === 'all') return null;
      return {objects: null, chains: null, residues: null, atoms: null, keyword: n.name, not};
    }
    if (n.k === 'h' && !n.any) {
      if (n.not) return null;
      return {objects: n.models ? n.models.slice() : null, chains: n.chains ? n.chains.slice() : null, residues: n.residues ? n.residues.slice() : null,
        atoms: n.atoms ? n.atoms.slice() : null, keyword: null, not};
    }
    return null;
  }
  // the whole models a node names (#1, #1-3, #1 #2 - and nothing more), or null
  function modelsOnly(n) {
    if (n.k === 'h' && n.models && !n.chains && !n.residues && !n.atoms) return n.models.slice();
    if (n.k === 'list' || n.k === 'or') {
      const out = [];
      for (const x of n.a) { const m = modelsOnly(x); if (!m) return null; for (const k of m) if (!out.includes(k)) out.push(k); }
      return out;
    }
    return null;
  }
  // does the node name atoms below the residue (an @ list, atoms within, element, backbone / sidechain)?
  function atomic(n) {
    if (!n) return false;
    if (n.k === 'h') return !!n.atoms;
    if (n.k === 'elem' || (n.k === 'zone' && n.level === 'atom') || (n.k === 'kw' && (n.name === 'backbone' || n.name === 'sidechain'))) return true;
    if (n.k === 'zone') return false;
    if (n.k === 'not') return atomic(n.a);
    return !!(n.a && n.a.some && n.a.some(atomic));
  }

  const api = {K, KEYWORDS, LEAD, ATTR_NAMES, AtomSet, parse, prefix, leads, format, evaluate, residuesOf, readsSel, fromTrace, fromResidues, zone, broaden, levelOf,
    grow, textOf, simple, modelsOnly, atomic, wordsOf, LEVELS};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.CelerisStudioSel = api;
})(typeof window !== 'undefined' ? window : globalThis);
