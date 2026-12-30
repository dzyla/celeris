// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The ligand-site preset of the Studio (docs/studio.md "Ligand sites"; after PyMOL's ligand-site preset):
// `ligand site [spec] [within d]` draws a ligand's binding site as one recipe of the Studio's own commands - each logged
// ('→ line'), undone together in one step, the scene drawn once (studiocmd runLines -> the page's ctx.expand), so the
// Graphics, Selection and Analysis tabs show what it set and the lines typed again give the same scene:
//   select L                                  the ligand (several: select add ...)
//   layer add sel style ball name "ligand site: ligand"
//   hbonds sel to rest distance name site_hb  hydrogen bonds and salt bridges with their lengths (studioanalysis.js)
//   contacts sel to rest waters false labels name site_ct   the other contacts as lines, their residues labelled
//   select within d                           the ligand and every residue with an atom within d Å of it
//   layer add ~sel style cartoon name "ligand site: rest"   the rest as cartoon (its atoms hidden) ...
//   fade sel amount 0.62 to background        ... and faded (studiocolour's one fade)
//   view center x,y,z                         the site's centre (at once: clip around measures about it)
//   clip around sel pad 2                     front and back planes at the site's extent along the view, 2 A out
//   view sel                                  framed on the site (the same centre)
//   export fit false                          (an export keeps the view: the slab is about the centre of rotation)
//   volume #M zone L radius d                 with a map shown: the map about the ligand
//   select subtract L
//   layer add sel style sticks name "ligand site: pocket"   the pocket residues' side chains on the cartoon (an
//                                             analysis' bond to a backbone atom shows that residue's backbone too)
//   layer add sel style surface transparency 0.55 name "ligand site: surface" + color sel byhydrophobicity | coulombic
//                                             (surface hydrophobicity | coulombic: the pocket's molecular surface)
//   select clear
// `ligand site off` removes what the preset set (its layers, analyses, fade, clip and map zone) and puts the view back
// as it was before the site (a saved view the recipe's first line keeps: view name before-ligand-site) - the removal
// also runs first when a site is drawn again (the view kept is the first site's). A ligand: a residue of the kind 'ligands' that is no ion and no water (glycans only with glycans
// true) - studioscene select's kinds, through the page's ctx.ligands().
//   CelerisStudioLigSite.register(CelerisStudioCmd, CelerisStudioSuggest?); .lines(opts, ctx) (the recipe, pure);
//   .offLines(spec, mapIdx); .match(parsed, ligands); .RECIPES
(function (root) {
  'use strict';
  const NAME = 'ligand site', HB = 'site_hb', CT = 'site_ct', FADE = 0.62, SURF_T = 0.55;
  // the view before the site, kept as a saved view (studiomovie.js: view name / view NAME / view delete - logged like the
  // recipe's other lines): 'before-ligand-site', '.fit' when the export framed the scene before (export fit false is
  // the site's); off goes back to it. Without the named views (a page without studiomovie.js) the view is not kept
  const VIEW = 'before-ligand-site';
  // (named views: the movie module's; not while a movie plays or renders - its own camera moves then)
  const namedViews = () => { const M = root.CelerisStudioMovie; return !!M && (M.mode == null || M.mode === 'idle'); };
  const savedView = sp => Object.keys((sp && sp.views) || {}).find(k => k === VIEW || k === VIEW + '.fit');
  const USAGE = 'ligand site [spec] [within d] [surface off | hydrophobicity | coulombic] [contacts true | false] [labels true | false] [glycans true | false] | ligand site list | ligand site off';
  const HELP = 'A ligand\'s binding site drawn by one recipe of commands (logged, one undo step): the ligand as ball and stick, the residues with an atom within d Å (5 by default) as sticks, its hydrogen bonds and salt bridges with their lengths, its other contacts as lines with their residues labelled, the rest as faded cartoon, the view centred and clipped about the site, a shown map only about the ligand, and on request the pocket\'s molecular surface coloured by hydrophobicity or the Coulombic potential (see-through). Without a spec: the scene\'s only ligand, else its largest (the reply names the others). list: the ligands; off: what the preset set removed and the view as it was before the site. Ligands are residues that are no polymer, ion or water (glycans with glycans true).';
  const fmt = x => String(+(+x).toFixed(1));
  const truth = (v, name) => {
    const s = String(v).toLowerCase();
    if (['true', 'on', '1', 'yes'].includes(s)) return true;
    if (['false', 'off', '0', 'no'].includes(s)) return false;
    throw new Error(`ligand site: ${name}: true or false, not '${v}'`);
  };

  // which ligands a parsed spec names ({objects, chains, residues, keyword} of studiocmd parseSpec)
  function match(ps, ligs) {
    if (!ps || ps.keyword === 'ligands' || ps.keyword === 'all') return ligs.slice();
    if (ps.not || ps.keyword || ps.atoms) return null;
    const resOk = (L, it) => {
      if (/^[A-Za-z]/.test(it) || L.name.toUpperCase() === String(it).toUpperCase()) return L.name.toUpperCase() === String(it).toUpperCase();   // (1PE: a name that starts with a digit)
      const m = /^(-?\d+)[A-Za-z]?(?:-(-?\d+)[A-Za-z]?)?$/.exec(it); if (!m) return false;
      const n = parseInt(L.num, 10), a = +m[1], b = m[2] != null ? +m[2] : a;
      return n >= Math.min(a, b) && n <= Math.max(a, b);
    };
    return ligs.filter(L => (!ps.objects || ps.objects.includes(L.object)) && (!ps.chains || ps.chains.includes(L.chain))
      && (!ps.residues || ps.residues.some(it => resOk(L, it))));
  }
  const ligText = L => `${L.name} ${L.spec}`;

  // the lines that remove a site drawn before (its named layers, the pocket's colour layer, the analyses, the fade,
  // the clip and the map zone it set): `all` false keeps the view's clip (the site drawn again sets it anew)
  function offLines(sp, all = true) {
    const reps = sp.reps || [], mine = e => typeof e.name === 'string' && e.name.startsWith(NAME + ':');
    const named = n => reps.find(e => e.name === `${NAME}: ${n}`);
    const surf = named('surface'), lig = named('ligand'), rest = named('rest');
    const del = [];
    reps.forEach((e, i) => { if (mine(e) || (surf && !e.name && e.style === 'keep' && e.color_by && e.select === surf.select)) del.push(i); });
    const out = del.sort((a, b) => b - a).map(i => `layer ${i + 1} delete`);
    const an = (sp.analysis || []).map(e => e.id).filter(id => id === HB || id === CT);
    if (an.length) out.push(`analysis delete ${an.join(' ')}`);
    const f = sp.coloring && sp.coloring.fade;
    if (f && rest && rest.select === '~' + f.select) out.push('fade off');
    if (all && sp.clip && (lig || rest)) out.push('clip off');
    // (several ligands: the zone is about the first of them, one item of the ligand layer's selection)
    const ligItems = lig ? String(lig.select).split(/,\s*/) : [];
    if (all && lig) (sp.objects || []).forEach((o, k) => { if (o.type === 'map' && o.zone && (o.zone.select === lig.select || ligItems.includes(o.zone.select))) out.push(`volume #${k + 1} zone off`); });
    // (the view as it was before the site, and the export's framing)
    const v = all && namedViews() ? savedView(sp) : null;
    if (v) out.push(`view ${v}`, `view delete ${v}`);
    if (v && v.split('.').slice(1).includes('fit')) out.push('export fit true');
    return out;
  }
  const hasSite = sp => (sp.reps || []).some(e => typeof e.name === 'string' && e.name.startsWith(NAME + ':')) || (sp.analysis || []).some(e => e.id === HB || e.id === CT);

  // the recipe for ligands `ligs` (the page's ctx.ligands() entries) with options o {within, surface, contacts, labels}
  // ctx: spec(), objects(), siteOf(text) -> {center, reach} (the site's atoms: Å), around (the clip command has around)
  function lines(ligs, o, ctx, around = false) {
    const sp = ctx.spec(), d = o.within, out = hasSite(sp) ? offLines(sp, false) : [];
    const one = ligs.length === 1, L = one ? ligs[0].spec : 'sel';
    const pick = ['select ' + ligs[0].spec].concat(ligs.slice(1).map(x => 'select add ' + x.spec));
    if (namedViews() && !savedView(sp) && Object.keys(sp.views || {}).length < 64) out.push(`view name ${VIEW}${sp.export && sp.export.fit === false ? '' : '.fit'}`);   // (a site drawn again keeps the first one's)
    out.push(...pick);
    out.push(`layer add ${L} style ball name "${NAME}: ligand"`);
    const lab = o.labels !== false;
    out.push(`hbonds ${L} to rest distance${lab && o.contacts === false ? ' labels' : ''} name ${HB}`);
    if (o.contacts !== false) out.push(`contacts ${L} to rest waters false${lab ? ' labels' : ''} name ${CT}`);
    out.push(`select within ${fmt(d)}`);
    out.push(`layer add ~sel style cartoon name "${NAME}: rest"`, `fade sel amount ${FADE} to background`);
    // the view centred on the site at once (view center: no flight - view sel flies 280 ms on a GPU, and clip around
    // measures the site along the view about the centre of rotation as it is when it runs), the clip planes at the whole
    // site's extent (the ligand and its residues within d, whole residues) 2 A outside it, then view sel frames it (its
    // centre the same point: the planes stay)
    const g = ctx.siteOf ? ctx.siteOf(ligs.map(x => `within ${fmt(d)} of ${x.text}`).join(', ')) : null;   // (select reads one item per within)
    if (g && g.center) out.push(`view center ${g.center.map(v => +(+v).toFixed(2)).join(',')}`);
    if (around) out.push('clip around sel pad 2');
    else out.push(`clip slab thickness ${fmt(g ? Math.max(8, 2 * g.reach + 6) : 2 * d + 16)} depth 0`);   // (a clip command without around)
    out.push('view sel', 'export fit false');
    const maps = (ctx.objects() || []).map((x, k) => (x.type === 'map' && (sp.objects[k] || {}).visible !== false ? k : -1)).filter(k => k >= 0);
    for (const k of maps.slice(0, 1)) out.push(`volume #${k + 1} zone ${ligs[0].spec} radius ${fmt(d)}`);
    out.push(...ligs.map(x => 'select subtract ' + x.spec));
    out.push(`layer add sel style sticks name "${NAME}: pocket"`);
    if (o.surface && o.surface !== 'off') {
      out.push(`layer add sel style surface transparency ${SURF_T} name "${NAME}: surface"`);
      out.push(`color sel ${o.surface === 'coulombic' ? 'coulombic' : 'byhydrophobicity'}`);
    }
    out.push('select clear');
    return out;
  }

  function parse(args, H) {
    const [opt, words] = H.options(args, ['within', 'surface', 'contacts', 'labels', 'glycans', 'distance'], 'ligand site');
    const [spec, rest] = H.split(words);
    H.unknown('ligand site', rest, 'within, surface, contacts, labels, glycans');
    const o = {within: H.num(opt.within ?? opt.distance ?? 5, 'within', 1, 15)};
    if (opt.surface != null) {
      const s = String(opt.surface).toLowerCase();
      const m = {off: 'off', none: 'off', false: 'off', hydrophobicity: 'hydrophobicity', byhydrophobicity: 'hydrophobicity', hydrophobic: 'hydrophobicity',
        kd: 'hydrophobicity', coulombic: 'coulombic', electrostatics: 'coulombic', electrostatic: 'coulombic', charge: 'coulombic', true: 'hydrophobicity', on: 'hydrophobicity'}[s];
      if (!m) throw new Error('ligand site: surface off, hydrophobicity or coulombic');
      o.surface = m;
    }
    for (const k of ['contacts', 'labels', 'glycans']) if (opt[k] != null) o[k] = truth(opt[k], k);
    return [spec, o];
  }

  function register(C, SUG) {
    if (!C || !C.extend || Object.hasOwn(C.COMMANDS, 'ligand')) return;      // (once)
    C.extend('ligand', {
      usage: USAGE, help: HELP, aliases: ['ligandsite'],
      words: ['site', 'list', 'off', 'within', 'surface', 'hydrophobicity', 'coulombic', 'contacts', 'labels', 'glycans'],
      run: async (args0, ctx, H) => {
        const args = args0.slice();
        if (String(args[0] || '').toLowerCase() === 'site') args.shift();
        else if (args.length && !/^(list|off)$/i.test(args[0])) throw new Error(`ligand: ${USAGE}`);
        const sub = String(args[0] || '').toLowerCase();
        if (sub === 'off' || sub === 'none') {
          if (args.length > 1) throw new Error('ligand site off: nothing after it');
          const L = offLines(ctx.spec());
          if (!L.length) return 'no ligand site drawn';
          return C.runLines(L, ctx);
        }
        if (!ctx.ligands) throw new Error('ligand site: not available here (the Studio page)');
        if (sub === 'list') {
          const gl = args.length > 1 ? parse(args.slice(1), H)[1].glycans : false, ls = ctx.ligands({glycans: !!gl});
          if (!ls.length) return 'no ligands in the scene (residues that are no polymer, ion or water' + (gl ? '' : '; glycans with glycans true') + ')';
          return `${ls.length} ligand${ls.length === 1 ? '' : 's'}: ` + ls.map(x => `${ligText(x)} (${x.atoms} atoms)`).join(', ');
        }
        const [spec, o] = parse(args, H);
        const all = ctx.ligands({glycans: !!o.glycans});
        if (!all.length) throw new Error('ligand site: no ligand in the shown models (residues that are no polymer, ion or water' + (o.glycans ? '' : '; glycans with glycans true') + ')');
        let ligs, note = '';
        if (spec) {
          ligs = match(spec, all);
          if (ligs == null || !ligs.length)
            throw new Error(`ligand site: ${args.find(a => H.isSpec(a)) || 'that'} names no ligand (the ligands: ${all.slice(0, 12).map(ligText).join(', ')}${all.length > 12 ? ' …' : ''})`);
        } else {
          const best = all.slice().sort((a, b) => b.atoms - a.atoms || a.order - b.order)[0];
          ligs = [best];
          if (all.length > 1) note = ` (the largest of ${all.length} ligands; another: ${all.filter(x => x !== best).slice(0, 4).map(x => 'ligand site ' + x.spec).join(', ')})`;
        }
        if (ligs.length > 20) throw new Error(`ligand site: ${ligs.length} ligands named - at most 20 at once (name one: ligand site ${ligs[0].spec})`);
        const around = /clip around/.test((C.COMMANDS.clip || [''])[0]);
        const msg = await C.runLines(lines(ligs, o, ctx, around), ctx);
        return `ligand site of ${ligs.map(ligText).join(', ')} within ${fmt(o.within)} Å${note}` + (msg ? ` · ${msg}` : '');
      }});
    if (SUG && SUG.extend) SUG.extend({verbs: ['ligand'], recipes: RECIPES,
      examples: {ligand: ['ligand site', 'ligand site /A:ATP within 4', 'ligand site surface hydrophobicity', 'ligand site list', 'ligand site off']}});
  }
  const RECIPES = [
    {line: 'ligand site', when: ['ligand'], words: 'ligand site binding pocket active site drug inhibitor preset ligplot contacts'},
    {line: 'ligand site surface hydrophobicity', when: ['ligand'], words: 'ligand pocket surface hydrophobic binding site cavity'},
    {line: 'ligand site off', when: ['ligand'], words: 'ligand site off remove pocket preset'},
  ];
  const api = {NAME, USAGE, RECIPES, VIEW, match, lines, offLines, register};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else { root.CelerisStudioLigSite = api; register(root.CelerisStudioCmd, root.CelerisStudioSuggest); }
})(typeof window !== 'undefined' ? window : globalThis);
