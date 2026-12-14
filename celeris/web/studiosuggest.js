// Copyright (c) 2026 Dawid Zyla. Part of Celeris.
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
// terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

// The Studio command line's suggestions (web/studio.js draws them under #cmd): a small model that learns in the browser,
// with nothing sent anywhere. It ranks command lines - built-in recipes (RECIPES, each a valid command: tests/
// test_studiosuggest.py runs every one through web/studiocmd.js) and the user's own commands - by
//   - the command before (a bigram model over command keys: counts from the user's commands plus SESSIONS, short
//     figure-making sequences, as a prior),
//   - the scene (its features: a map, a model, ligands, glycans, nucleic acids, a selection, path tracing; a recipe
//     whose `when` is not met is never offered; learned feature -> command counts),
//   - what is typed: a command prefix (lines that start with it), or plain words ("white background", "ligand as sticks")
//     matched to the recipes' words (idf-weighted, light stemming, synonyms) and to words the user typed before
//     accepting a suggestion (learned word -> command counts).
// API (UMD; node for the tests): CelerisStudioSuggest.suggest(text, model, info, n) -> [{line, why, score, arg, fill}]
//   (fill: only into the line - a command that saves, opens or removes runs with Enter again);
//   .learn(model, line, info, query) -> model (counts updated in place); .empty() -> a new model; .usable(m); .keyOf(line);
//   .features(info) -> [feature names]; .prune(model) -> model (size-capped for storage); RECIPES; SESSIONS.
//   info: {objects: [{type: 'model' | 'map'}], kinds: Set of residue kinds ('ligand', 'sugar', 'nucleic', 'ion',
//   'water'), selection: bool, raytrace: bool, prev: the last command line run (or '')}.
(function (root) {
  'use strict';
  // when: features all required; words: what a user might type for it. {map} = the scene's first map (#k), {aln} = its
  // first model with an alignment
  const RECIPES = [
    {line: 'interface label style Arg256 sides both', when: ['interface'], words: 'label interface residues names residue labels contacts'},
    {line: 'interface label style R256 which all', when: ['interface'], words: 'label every interface residue one letter short labels'},
    {line: 'interface view edge', when: ['interface'], words: 'interface edge on view centre both sides'},
    {line: 'interface view face', when: ['interface'], words: 'interface face on view through plane'},
    {line: 'interface clip 16', when: ['interface'], words: 'interface slab clip cut plane thin'},
    {line: 'clip around interface pad 3', when: ['interface'], words: 'clip planes front back around interface fit binding site epitope paratope'},
    {line: 'interface fog 0.6', when: ['interface'], words: 'interface fog fade surroundings focus'},
    {line: 'interface context fade', when: ['interface'], words: 'fade rest context pale background interface only'},
    {line: 'interface context hide', when: ['interface'], words: 'hide rest only interface residues interaction figure'},
    {line: 'open ', arg: true, words: 'open fetch load download pdb emdb alphafold entry file structure'},
    // hydrogen bonds, contacts, clashes, areas (web/studioanalysis.js), the sequence viewer (studioseq.js)
    {line: 'hbonds', when: ['model'], words: 'hydrogen bonds hbonds h-bonds polar contacts all interactions'},
    {line: 'hbonds sel to rest distance', when: ['model', 'sel'], words: 'hydrogen bonds of the selection to the rest with distances interactions'},
    {line: 'hbonds /A to /B distance', when: ['model'], words: 'hydrogen bonds salt bridges between two chains interface interactions distances'},
    {line: 'clashes', when: ['model'], words: 'clashes steric clash overlap bad contacts find clashes'},
    {line: 'contacts sel to rest', when: ['model', 'sel'], words: 'contacts van der waals touching neighbours of the selection'},
    {line: 'measure sasa', when: ['model'], words: 'surface area sasa solvent accessible area measure'},
    {line: 'measure sasa sel', when: ['model', 'sel'], words: 'surface area of the selection sasa solvent accessible'},
    {line: 'measure buried /A /B', when: ['model'], words: 'buried surface area interface area bsa between chains'},
    {line: 'measure volume', when: ['model'], words: 'molecular volume solvent excluded van der waals volume'},
    {line: 'sequence align', when: ['model'], words: 'sequence alignment align sequences viewer conservation identity msa'},
    {line: 'roving detail on', when: ['model'], words: 'roving detail interactions around a residue middle click pymol neighbours'},
    {line: 'color bychain', when: ['model'], words: 'color chain chains distinguish subunits'},
    {line: 'color bypolymer', when: ['model'], words: 'color entity entities polymer polymers'},
    {line: 'color byhetero', when: ['model'], words: 'color element elements heteroatom heteroatoms atom types'},
    {line: 'color bysecondary', when: ['model'], words: 'color secondary structure helix helices strand strands sheet'},
    {line: 'color bfactor', when: ['model'], words: 'color bfactor b factor temperature flexibility mobile'},
    {line: 'color byhydrophobicity', when: ['model'], words: 'color hydrophobic hydrophobicity greasy apolar'},
    {line: 'coulombic', when: ['model'], words: 'electrostatic electrostatics charge charged potential coulombic surface'},
    {line: 'color {aln} conservation', when: ['alignment'], words: 'color conservation conserved alignment'},
    {line: 'surface', when: ['model'], words: 'surface molecular solvent accessible'},
    {line: 'transparency 50 target surfaces', when: ['model'], words: 'transparent see through transparency translucent surface'},
    {line: 'hide surfaces', when: ['model'], words: 'hide remove surface surfaces'},
    {line: 'show ligand atoms', when: ['ligand'], words: 'show ligand ligands small molecule drug compound sticks atoms'},
    {line: 'style ligand stick', when: ['ligand'], words: 'ligand ligands stick sticks style'},
    {line: 'style ligand ball', when: ['ligand'], words: 'ligand ligands ball balls stick style'},
    {line: 'color ligand byhetero', when: ['ligand'], words: 'color ligand ligands element elements heteroatom'},
    {line: 'label ligand', when: ['ligand'], words: 'label labels name names ligand ligands annotate'},
    {line: 'select ligand', when: ['ligand'], words: 'select ligand ligands pick'},
    {line: 'style glycans snfg', when: ['sugar'], words: 'glycan glycans sugar sugars carbohydrate snfg symbols'},
    {line: 'hide solvent atoms', when: ['water'], words: 'hide remove water waters solvent'},
    {line: 'style ions sphere', when: ['ion'], words: 'ion ions metal metals sphere spheres'},
    {line: 'select within 5', when: ['sel'], words: 'select within around near nearby neighbourhood binding site pocket residues contact'},
    {line: 'show sel atoms', when: ['sel'], words: 'show selection selected atoms sticks side chain chains'},
    {line: 'hide sel cartoons', when: ['sel'], words: 'hide selection selected cartoon ribbon backbone'},
    {line: 'hide sel atoms', when: ['sel'], words: 'hide selection selected atoms sticks side chain chains'},
    {line: 'surface /A', when: ['model'], words: 'surface one chain part transparent chain'},
    {line: 'color sel orange', when: ['sel'], words: 'color highlight selection selected'},
    {line: 'view sel', when: ['sel'], words: 'view zoom focus centre center selection selected'},
    {line: 'view', words: 'view fit zoom all reset centre center whole'},
    {line: 'turn y 90', words: 'turn rotate spin side'},
    {line: 'zoom 1.5', words: 'zoom magnify closer larger bigger in'},
    {line: 'zoom 0.7', words: 'zoom out smaller farther away'},
    {line: 'move x 10', words: 'move shift pan slide picture right left'},
    {line: 'lighting full', words: 'lighting light full shadows ambient occlusion nice realistic'},
    {line: 'lighting soft', words: 'lighting light soft gentle'},
    {line: 'lighting flat', words: 'lighting light flat no shading'},
    {line: 'lighting figure', words: 'lighting light figure publication paper'},
    {line: 'graphics silhouettes true', words: 'outline outlines silhouette silhouettes edge edges contour'},
    {line: 'graphics silhouettes false', words: 'no remove outline outlines silhouette silhouettes edges off'},
    {line: 'set bgColor white', words: 'white background'},
    {line: 'set bgColor black', words: 'black dark background'},
    {line: 'palette goodsell', words: 'goodsell illustrative illustration style painting palette'},
    {line: 'palette okabe_ito', words: 'colour blind colorblind safe accessible palette'},
    {line: 'palette pastel', words: 'pastel soft colours palette'},
    {line: 'camera ortho', words: 'orthographic ortho perspective camera flat projection'},
    {line: 'raytrace on', words: 'ray trace raytrace raytracing path tracing photorealistic render realistic'},
    {line: 'raytrace off', when: ['rt'], words: 'ray trace raytrace off stop fast'},
    {line: 'graphics floor catcher', words: 'floor shadow catcher ground'},
    {line: 'fog depth', words: 'fog depth cue haze far'},
    {line: 'graphics haze on', words: 'light shafts rays god volumetric haze beams sunbeams'},
    {line: 'graphics specks on', words: 'specks speckles speck dust motes particles floating sparkle sparkles sparkling glitter'},
    {line: 'graphics specks glow 1 brightness 2 color warm', words: 'glowing glow emissive specks speckles fireflies stars bokeh lights add'},
    {line: 'graphics specks glow 1 brightness 3 light 20', words: 'specks light cast lit lighting illuminate glow onto molecule bounce emit emitting light sources'},
    {line: 'graphics specks light off', when: ['rt'], words: 'specks cast no light unlit dark speck light off'},
    {line: 'graphics specks off', when: ['rt'], words: 'no remove specks speckles dust off'},
    {line: 'clip slab thickness 10', words: 'clip slab slice section cut thin'},
    {line: 'clip front -8', words: 'clip front near plane cut away remove in front closer nearer'},
    {line: 'clip back 20', words: 'clip back far plane cut away remove behind farther'},
    {line: 'roving on', when: ['model'], words: 'roving detail residues near centre center atoms around'},
    {line: 'nucleotides ladder', when: ['nucleic'], words: 'nucleotide nucleotides base bases pair pairs ladder rungs dna rna nucleic'},
    {line: 'nucleotides slab color base', when: ['nucleic'], words: 'nucleotide nucleotides base bases slab slabs colour color dna rna nucleic'},
    {line: 'cartoon style helix tube', when: ['model'], words: 'tube tubes cylinder cylinders helix helices cartoon'},
    {line: 'cartoon style modern', when: ['model'], words: 'modern cartoon ribbon smooth bevel bevelled rounded nicer look'},
    {line: 'cartoon style flat_band', when: ['model'], words: 'flat band bands thin classic cartoon ribbon look'},
    {line: 'cartoon profile barbell', when: ['model'], words: 'barbell piping cartoon profile cross section edges'},
    {line: 'cartoon colors blend', when: ['model'], words: 'blend blended gradient smooth cartoon colours colors'},
    {line: 'key true', words: 'key legend scale colour bar'},
    {line: 'volume {map} sdLevel 3', when: ['map'], words: 'map threshold contour level sigma rmsd density'},
    {line: 'volume {map} style mesh', when: ['map'], words: 'map mesh wire wireframe density'},
    {line: 'volume {map} style surface', when: ['map'], words: 'map solid surface density'},
    {line: 'transparency {map} 50', when: ['map'], words: 'map transparent see through transparency density'},
    {line: 'volume {map} colorBy localres', when: ['map'], words: 'map local resolution colour color localres density'},
    {line: 'volume {map} colorBy model', when: ['map', 'model'], words: 'map colour color model chains zone density'},
    {line: 'save figure.png width 3000 supersample 3', words: 'save export image png figure picture high resolution publication'},
    {line: 'save figure.png transparentBackground true', words: 'save export transparent background png image'},
    {line: 'save scene.json', words: 'save scene session keep'},
    // placed molecules (a placement: a Place molecules job)
    {line: 'slab thickness 400', when: ['placement'], words: 'slab slice cut section thin cross cellular tomogram membranes molecules'},
    {line: 'slab axis view', when: ['placement'], words: 'slab across view facing camera screen cut'},
    {line: 'slab off', when: ['placement'], words: 'slab off whole all tomogram uncut'},
    {line: 'molecules palette cellular', when: ['placement'], words: 'cellular illustration illustrative landscape colours colors molecules types palette'},
    {line: 'molecules palette okabe_ito', when: ['placement'], words: 'colour blind colorblind safe accessible molecules types palette'},
    {line: 'molecules colorBy membrane', when: ['placement'], words: 'membrane distance bound colour color molecules ramp'},
    {line: 'molecules type all smooth 15', when: ['placement'], words: 'smooth blobby rounded simple low resolution molecules surfaces illustration'},
    {line: 'molecules type all copies bound', when: ['placement'], words: 'membrane bound attached molecules only copies'},
    {line: 'molecules type all outline false', when: ['placement'], words: 'molecules no outline outlines edges'},
    {line: 'molecules membrane all color ivory', when: ['placement'], words: 'membrane membranes colour color cream ivory'},
    {line: 'molecules greys slice', when: ['placement'], words: 'tomogram greys grey gray grayscale slice density show raw'},
    {line: 'molecules greys off', when: ['placement'], words: 'tomogram greys hide off no density'},
    {line: 'molecules detail 2', when: ['placement'], words: 'detail finer fine surfaces quality figure molecules'},
    {line: 'define axis sel', when: ['sel'], words: 'axis vector direction principal orientation approach angle chain domain antibody fab rod'},
    {line: 'define plane sel', when: ['sel'], words: 'plane disc fit flat membrane sheet'},
    {line: 'define centroid sel', when: ['sel'], words: 'centroid centre center middle point'},
    {line: 'marker sel', when: ['sel'], words: 'marker sphere ball point mark'},
    {line: 'pointer sel text "site"', when: ['sel'], words: 'pointer arrow callout label point annotate'},
    {line: 'dots glycosites', when: ['sugar'], words: 'dots glycan glycosylation sites markers spheres sequons'},
    {line: 'measure distance ', arg: true, words: 'measure distance length far apart separation'},
    {line: 'measure angle ', arg: true, words: 'measure angle approach between axes tilt'},
    {line: 'measure dihedral ', arg: true, words: 'measure dihedral torsion twist'},
    {line: 'annotation list', words: 'annotations measurements list values axes planes markers'},
    {line: 'undo', words: 'undo revert back mistake'},
    {line: 'help', words: 'help commands list how'},
  ];
  // short figure-making sessions: the bigram prior (each consecutive pair counts PRIOR_W)
  const SESSIONS = [
    ['open ', 'color bychain', 'lighting full', 'graphics silhouettes true', 'set bgColor white', 'save figure.png width 3000 supersample 3'],
    ['open ', 'show ligand atoms', 'style ligand stick', 'color ligand byhetero', 'select ligand', 'select within 5', 'show sel atoms', 'view sel'],
    ['open ', 'volume {map} sdLevel 3', 'volume {map} colorBy model', 'transparency {map} 50', 'lighting soft', 'save figure.png width 3000 supersample 3'],
    ['lighting full', 'raytrace on', 'graphics floor catcher', 'save figure.png width 3000 supersample 3'],
    ['surface', 'coulombic', 'lighting soft', 'save figure.png width 3000 supersample 3'],
    ['open ', 'style glycans snfg', 'palette goodsell', 'graphics silhouettes true', 'lighting full'],
    ['color bychain', 'palette okabe_ito', 'key true'],
    ['select ligand', 'select within 5', 'label ligand', 'view sel'],
    ['interface label style Arg256 sides both', 'interface view edge', 'interface clip 16', 'interface fog 0.6'],
    ['molecules palette cellular', 'slab thickness 400', 'molecules detail 2', 'raytrace on'],
    ['define axis sel', 'define axis sel', 'measure angle ', 'annotation list'],
  ];
  // usage shown when the line starts with a command: its syntax and description (studiocmd's COMMANDS, passed in),
  // examples (each runs: tests/test_studiosuggest.py; {map} = the scene's first map), sentences that do the same
  // (studiosentence EXAMPLES, shown first with their translation) and, for commands that take a specification, its forms
  const EXAMPLES = {
    open: ['open 7A4M', 'open AF-P00722-F1', 'open EMD-11638', 'open 1STM assembly 1'], close: ['close #2', 'close'],
    // (studio-assembly, web/studiosym.js: a model's copies)
    assembly: ['assembly #1 1', 'assembly #1 list', 'assembly #1 asymmetric'], symexp: ['symexp #1 within 6', 'symexp #1 within 4 select /A'],
    cell: ['cell #1 show', 'cell #1 hide'],
    // (studio-states, web/studiostates.js: a multi-model file's states)
    state: ['state #1 3', 'state #1 next', 'state #1 all', 'state #1 1-5 frames 8', 'state #1 play fps 10', 'state stop'], split: ['split states #1', 'split states #1 1-2'],
    // (the ligand-site preset, web/studioligsite.js)
    ligand: ['ligand site', 'ligand site :ATP within 4', 'ligand site surface hydrophobicity', 'ligand site list', 'ligand site off'],
    // (command scripts, web/studioscript.js)
    run: ['run demo', 'run studio/scripts/demo.cxc', 'run startup'], script: ['script list', 'script show demo', 'script stop'],
    startup: ['startup show', 'startup add lighting soft', 'startup off', 'startup on', 'startup run'],
    symmetry: ['symmetry #1 D2 center map', 'symmetry #1 C3 center 120,120,120', 'symmetry #1 helical rise 4.75 twist -1.2 copies 5', 'symmetry #1 check', 'symmetry #1 off'],
    show: ['show ligand atoms', 'show /A:100-120 atoms', 'show /B surface', 'show surfaces'], hide: ['hide solvent atoms', 'hide /B cartoons', 'hide /A:30 atoms', 'hide /B:20-40 surfaces'],
    style: ['style ligand stick', 'style /A:161 ball', 'style ions sphere', 'style #1 tube', 'style #1 tube radius 0.5', 'style #1 trace'],
    color: ['color bychain', 'color /A red', 'color ligand byhetero', 'color bfactor range 20,80', 'color rainbow', 'color rainbow model', 'color /B rainbow', 'color #1 bycopy'],
    cartoon: ['cartoon /A:10-50', 'cartoon hide /A:30-35', 'cartoon style helix tube', 'cartoon style width 2 thickness 0.4', 'cartoon style modern', 'cartoon style flat_band',
      'cartoon helix tube', 'cartoon sheet arrows off', 'cartoon profile barbell', 'cartoon style xsection barbell barScale 0.4',
      'cartoon style bevel 0.2 quality high', 'cartoon colors blend', 'cartoon style smooth 0.5', 'cartoon style reset', 'cartoon style #1 tube radius 1.2'],
    roving: ['roving on radius 8', 'roving off', 'roving detail on radius 8 interactions hbonds,saltbridges', 'roving detail at /A:45', 'roving detail keep', 'roving detail off'],
    nucleotides: ['nucleotides ladder', 'nucleotides slab shape ring color base', 'nucleotides /A fill', 'nucleotides stubs', 'nucleotides reset'], ss: ['ss /A:10-25 helix', 'ss reset'],
    coulombic: ['coulombic', 'coulombic range -5,5'], surface: ['surface', 'surface ligand'],
    transparency: ['transparency 50 target surfaces'], lighting: ['lighting full', 'lighting soft shadows true'],
    graphics: ['graphics silhouettes true', 'graphics quality high', 'graphics haze on density 0.6',
      'graphics specks amount 0.5 size 2 glow 0.7 color warm', 'graphics specks on spread shell size 3 unit px seed 4', 'graphics specks light 20', 'graphics rtFill 1.5 rtRim 2', 'graphics ao default', 'graphics exposure 0.3',
      'graphics finish satin', 'graphics preset crisp', 'graphics reset all'], set: ['set bgColor white', 'set #1 colorBy coulombic', 'set #1 finish glossy', 'set #1 nucleotides ladder'],
    camera: ['camera ortho', 'camera mono fieldOfView 30'], view: ['view', 'view ligand', 'view center 12.5,-3,40', 'view camera rotation 0,0.258819,0,0.965926 center 0,0,0 shift 0,0 distance 120'], focus: ['focus ligand', 'focus off'],
    turn: ['turn y 90', 'turn x -45', 'turn x 12.5 y -30'], move: ['move x 10', 'move x 4.2 y -1.5'], zoom: ['zoom 1.5', 'zoom 0.8'],
    select: ['select /A:100-120', 'select :ATP', 'select ligand', 'select within 5', 'select bfactor > 60'],
    name: ['name site /A:100-120'], label: ['label ligand', 'label /A:161 text "K161"', 'label delete'],
    distance: ['distance /A:161@NZ /B:22@OD1', 'distance delete'],
    volume: ['volume {map} sdLevel 3', 'volume {map} style mesh', 'volume {map} colorBy localres'],
    key: ['key true', 'key bottom-left'], light: ['light add sun', 'light list', 'light add point position 10,0,40 target 0,0,0', 'light add spot position 0,30,30 target 0,0,0 intensity 2 cone 30 temperature 4500'],
    fog: ['fog depth', 'fog depth start -0.2 end 0.6 color none', 'fog depth unit A', 'fog focus ligand', 'fog focus center 10,20,30 radius 12'],
    palette: ['palette okabe_ito', 'palette goodsell'], clip: ['clip front -8', 'clip back 20', 'clip front off', 'clip slab thickness 10', 'clip off'],
    raytrace: ['raytrace on samples 256', 'raytrace off'],
    save: ['save figure.png width 3000 supersample 3', 'save figure.png transparentBackground true', 'save scene.json'],
    undo: ['undo'], redo: ['redo'], help: ['help color', 'help select'],
    molecules: ['molecules palette cellular', 'molecules type all smooth 15', 'molecules type ribosome color purple', 'molecules membrane all color ivory',
                'molecules colorBy membrane', 'molecules greys slice'],
    interface: ['interface label style Arg256 sides both', 'interface label /B:22 text "Asp22*"', 'interface label /B:22 offset 30,-20', 'interface view edge',
                'interface clip 12', 'interface fog 0.6', 'interface context fade', 'interface colors #4d8ff0 #f2b33d'],
    slab: ['slab thickness 400', 'slab position 0.2 axis z', 'slab axis view', 'slab off'],
    marker: ['marker /A:161', 'marker /A:161@NZ radius 2 color gold', 'marker 10,20,30'],
    dots: ['dots glycosites', 'dots /A atoms ca radius 0.6'],
    arrow: ['arrow /H,L /A', 'arrow /A:161@NZ /B:22@OD1 color red'], pointer: ['pointer /A:161 text "K161"'],
    define: ['define axis /H,L', 'define axis /A style arrow toward /B', 'define plane /A:30-60', 'define centroid ligand'],
    measure: ['measure distance /A:161@NZ /B:22@OD1', 'measure distance /H,L /A', 'measure angle /A:10@CA /A:11@CA /A:12@CA',
      'measure dihedral /A:10@N /A:10@CA /A:10@C /A:11@N', 'measure sasa /A', 'measure sasa protein sum /A:30-60', 'measure buried /A /B', 'measure volume protein'],
    annotation: ['annotation list', 'annotation delete all'],
    layer: ['layer add glycans style snfg name "glycans as symbols"', 'layer add ligands style sticks color #e0302a', 'layer chain #1/A color #4d8ff0', 'layer chain #1/B style sticks', 'layer chain #1/A surface true transparency 0.5', 'layer chain #1/B surface false', 'layer chain #1/A surfaceColor white'],
    scene: ['scene list'], export: ['export width 2400 height 1600 dpi 300', 'export samples 512 background white', 'export fit false'],
    copy: ['copy image'], sequence: ['sequence on', 'sequence off', 'sequence align #1 #2', 'sequence align #1/A #2/A by structure', 'sequence open kinases', 'sequence close'],
    hbonds: ['hbonds /A to /B distance', 'hbonds ligand to rest labels', 'hbonds sel', 'hbonds /A waters false', 'hbonds'],
    contacts: ['contacts /H,L to /A', 'contacts ligand to rest distance'], clashes: ['clashes', 'clashes /A to /B', 'clashes ligand to rest overlap 0.4'],
    analysis: ['analysis list', 'analysis delete all'],
  };
  const SPEC_FORMS = '#1 a model or map · /A a chain · :100-120 residues · :ATP residues by name · @CA an atom · ' +
    '#1/A:100-120 combined · ~/A everything but it · protein ligand solvent nucleic ions glycans sel · in a sentence: chain A, residues 100 to 120 of chain B, the ligand';
  const SPEC_CMDS = new Set(['show', 'hide', 'style', 'color', 'select', 'label', 'surface', 'transparency', 'view',
    'coulombic', 'ss', 'name', 'close', 'distance', 'fog', 'marker', 'dots', 'arrow', 'pointer', 'define', 'measure', 'nucleotides',
    'hbonds', 'contacts', 'clashes']);
  // a command's options from its syntax text: [name value] groups ('probeRadius r', 'perChain true|false', 'xsection
  // stadium | oval | rect'); a group whose 'value' starts with | is a choice of words (show's [cartoons | atoms ...])
  const VALUE_HINTS = {r: 'a radius in Å', d: 'a distance in Å', w: 'a width', t: 'a thickness', x: 'a number', h: 'a height',
    s: 'a number', k: 'a number', n: 'a whole number', g: 'a number', c: 'a colour (red, #ff8800)', 'lo,hi': 'two numbers lo,hi',
    'x,y,z': 'three numbers x,y,z', degrees: 'degrees', K: 'kelvin', '#M': 'a map (#2)', spec: 'atoms (/A:10, ligand)',
    '"words"': 'text in quotes', '0-1': 'a number 0 to 1', lo: 'a number', hi: 'a number', y: 'a number', N: 'a whole number'};
  function optionsOf(syntax) {
    const opts = {}, words = [];
    for (const m of String(syntax).matchAll(/\[(\w+)\s+([^\]\[]+)\]/g)) {
      const name = m[1], val = m[2].trim();
      if (val.startsWith('|')) { words.push(name, ...val.split('|').map(s => s.trim()).filter(Boolean)); continue; }
      if (Object.prototype.hasOwnProperty.call(opts, name)) continue;
      const parts = val.split('|').map(s => s.trim()).filter(Boolean);
      const choices = parts.length > 1 && parts.every(s => /^[A-Za-z][\w-]*$/.test(s) && !Object.prototype.hasOwnProperty.call(VALUE_HINTS, s)) ? parts : null;
      opts[name] = {value: val, choices, hint: choices ? choices.join(' | ') :
        parts.map(s => (Object.prototype.hasOwnProperty.call(VALUE_HINTS, s) ? VALUE_HINTS[s] : s)).join(' or ')};
    }
    return {opts, words};
  }
  const isNumberish = s => /^[-+]?\d*\.?\d+(?:[,][-+]?\d*\.?\d+)*$/.test(s);
  // where the typing is in a command line: the options given, the one waiting for its value, the token being typed
  function paramState(text, cmd, commands) {
    const c = commands && Object.prototype.hasOwnProperty.call(commands, cmd) ? commands[cmd] : null;
    if (!c) return null;
    const {opts, words} = optionsOf(c[0]);
    const raw = String(text), t = tok(raw), ends = /\s$/.test(raw);
    const done = ends ? t.slice(1) : t.slice(1, -1), cur = ends ? '' : (t.length > 1 ? t[t.length - 1] : '');
    const lower = Object.fromEntries(Object.keys(opts).map(k => [k.toLowerCase(), k]));
    const used = [], unknown = [];
    let expect = null;
    for (const w of done) {
      const k = lower[w.toLowerCase()];
      if (expect) { expect = null; continue; }                      // (this word is the last option's value)
      if (k) { used.push(k); expect = k; continue; }
      const lit = new RegExp('(^|[^\\w])' + w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '($|[^\\w])', 'i').test(c[0]);
      if (lit || isSpecTok(w) || isNumberish(w) || words.some(x => x.toLowerCase() === w.toLowerCase()) ||
          Object.prototype.hasOwnProperty.call(COLOURISH, w.toLowerCase()) || /^".*"$/.test(w)) continue;
      if (!STOP.has(w.toLowerCase()) && !/^(sel|all|protein|ligand|ligands|solvent|nucleic|ions|glycans|water|waters)$/i.test(w)) unknown.push(w);
      else if (STOP.has(w.toLowerCase())) unknown.push(w);
    }
    return {opts, words, used, expect, cur, unknown, remaining: Object.keys(opts).filter(k => !used.includes(k))};
  }
  const COLOURISH = {red: 1, white: 1, black: 1, grey: 1, gray: 1, blue: 1, green: 1, yellow: 1, orange: 1, purple: 1, cyan: 1, magenta: 1};
  // suggestions for the next parameter: the waiting option's values, else the options not given yet (filled, not run)
  function paramSuggestions(text, cmd, commands) {
    const st = paramState(text, cmd, commands);
    if (!st || st.unknown.length) return [];
    const base = String(text).replace(/\S*$/, ''), out = [];
    const pre = st.cur.toLowerCase();
    if (st.expect) {
      const o = st.opts[st.expect];
      for (const ch of o.choices || []) if (ch.toLowerCase().startsWith(pre)) out.push({line: base + ch + ' ', why: `${st.expect}: ${o.hint}`, arg: true, fill: true, score: 9});
      return out;
    }
    for (const k of st.remaining) if (k.toLowerCase().startsWith(pre)) {
      const o = st.opts[k];
      out.push({line: base + k + ' ' + (o.choices ? '' : ''), why: `then ${o.choices ? o.choices.join(' | ') : o.hint}`, arg: true, fill: true, score: 8});
    }
    return out;
  }

  // the sentence grammar (web/studiosentence.js; loaded before this file in the page, required in node)
  let SENT0 = null;
  const SENT = () => SENT0 || (SENT0 = typeof module !== 'undefined' && module.exports ? (() => { try { return require('./studiosentence.js'); } catch (e) { return null; } })()
    : root.CelerisStudioSentence || null);
  // {cmd, syntax, about, examples, sentences: [[sentence, its translation]], spec, read / short / error (a sentence)} for
  // a line whose first word is a command (aliases: colour, sel, ~show ...), or a sentence's verb (make, use, zoom ...)
  function usage(text, commands, info) {
    const t = tok(text); if (!t.length || !commands) return null;
    const S = SENT();
    if (S && S.startsWithVerb(text) && (S.isSentence(text) || !Object.prototype.hasOwnProperty.call(commands, Object.prototype.hasOwnProperty.call(ALIAS, t[0].toLowerCase()) ? ALIAS[t[0].toLowerCase()] : t[0].toLowerCase()))) {
      const su = S.usage(text, info);
      if (su) {                                          // a sentence: its verb's forms; a precise command's name: its syntax too
        const v0 = t[0].toLowerCase(), v = Object.prototype.hasOwnProperty.call(ALIAS, v0) ? ALIAS[v0] : v0;
        if (Object.prototype.hasOwnProperty.call(commands, v)) su.sentences = S.pairs(S.EXAMPLES[v] || [], info).concat(su.sentences.filter(x => !(S.EXAMPLES[v] || []).includes(x[0]))).slice(0, 4);
        return Object.assign({examples: [], spec: null, used: [], expect: null, remaining: []}, su);
      }
    }
    const NEG = {'~show': 'hide', '~surface': 'hide', '~select': 'select', '~label': 'label', '~distance': 'distance'};
    let v = t[0].toLowerCase();
    v = Object.prototype.hasOwnProperty.call(NEG, v) ? NEG[v] : Object.prototype.hasOwnProperty.call(ALIAS, v) ? ALIAS[v] : v;
    if (!Object.prototype.hasOwnProperty.call(commands, v)) return null;
    const c = commands[v], typed = String(text).trim().toLowerCase();
    const ex = (Object.prototype.hasOwnProperty.call(EXAMPLES, v) ? EXAMPLES[v] : []).map(e => render(e, info))
      .filter(e => e != null && e.toLowerCase() !== typed);
    const st = paramState(text, v, commands);
    return {cmd: v, syntax: c[0], about: c[1], examples: ex, spec: SPEC_CMDS.has(v) ? SPEC_FORMS : null, sentences: S ? S.pairs(S.EXAMPLES[v] || [], info) : [],
      used: st ? st.used : [], expect: st && st.expect ? {name: st.expect, hint: st.opts[st.expect].hint} : null,
      remaining: st ? st.remaining : []};
  }

  const PRIOR_W = 0.6;
  const ALIAS = {colour: 'color', sel: 'select'};
  const SYN = {colour: 'color', colours: 'color', colors: 'color', coloured: 'color', colored: 'color', grey: 'gray',
    centre: 'center', bg: 'background', backdrop: 'background', outlines: 'outline', edges: 'edge', sticks: 'stick',
    spheres: 'sphere', balls: 'ball', ligands: 'ligand', glycans: 'glycan', sugars: 'sugar', waters: 'water',
    ions: 'ion', helices: 'helix', strands: 'strand', surfaces: 'surface', shadows: 'shadow', residues: 'residue',
    picture: 'image', render: 'raytrace', rendering: 'raytrace', export: 'save', snapshot: 'image', png: 'image',
    rotate: 'turn', spin: 'turn', zoom: 'view', fit: 'view', electrostatics: 'electrostatic', hydrophobic: 'hydrophobicity'};
  const STOP = new Set(['a', 'an', 'the', 'to', 'as', 'by', 'in', 'of', 'on', 'and', 'with', 'make', 'it', 'please', 'me',
    'my', 'show', 'set', 'use', 'want', 'like', 'look', 'i', 'can', 'you', 'all', 'some', 'more', 'be', 'is', 'this', 'that']);
  // the command line's words: every command of studiocmd.js (loaded before this file; node: required), its aliases and
  // negations - a line starting with one is a command (Enter runs it), not words to match (without
  // this, molecules and slab were missing, and Enter replaced such a line by a suggestion)
  const CMD_NAMES = (() => {
    try {
      const C = typeof module !== 'undefined' && module.exports ? require('./studiocmd.js') : root.CelerisStudioCmd;
      return C && C.COMMANDS ? Object.keys(C.COMMANDS) : [];
    } catch (e) { return []; }
  })();
  // (has(): also a command a module loaded after this file registered - studiomovie's movie / wait, studioscript's
  // run / script / startup, studiocolour's ...: the page's Enter must run such a line, not replace it)
  class Verbs extends Set {
    has(k) {
      if (super.has(k)) return true;
      let C = null; try { C = typeof module !== 'undefined' && module.exports ? require('./studiocmd.js') : root.CelerisStudioCmd; } catch (e) { C = null; }
      return !!(C && C.COMMANDS && Object.hasOwn(C.COMMANDS, k));
    }
  }
  const VERBS = new Verbs([...CMD_NAMES, 'open', 'close', 'show', 'hide', 'style', 'color', 'colour', 'cartoon', 'roving', 'ss', 'coulombic',
    'surface', 'transparency', 'lighting', 'graphics', 'set', 'camera', 'view', 'turn', 'select', 'sel', 'name', 'label',
    'distance', 'interface', 'volume', 'key', 'light', 'fog', 'palette', 'clip', 'raytrace', 'molecules', 'slab', 'save', 'undo', 'redo', 'help',
    'assembly', 'symexp', 'cell', 'symmetry', 'state', 'split', 'ligand',
    '~show', '~select', '~label', '~distance', '~surface', 'hbonds', 'contacts', 'clashes', 'analysis', '~hbonds', '~contacts', '~clashes', ...Object.keys(ALIAS)]);

  const tok = s => String(s || '').trim().split(/\s+/).filter(Boolean);
  const syn = w => (Object.prototype.hasOwnProperty.call(SYN, w) ? SYN[w] : w);
  const stem = w => { w = syn(w); if (w.length > 4 && w.endsWith('ies')) w = w.slice(0, -3) + 'y';
    else if (w.length > 3 && w.endsWith('s') && !w.endsWith('ss')) w = w.slice(0, -1); return syn(w); };
  const words = s => String(s || '').toLowerCase().replace(/[^a-z0-9_\s-]/g, ' ').split(/[\s-]+/).filter(w => w && !STOP.has(w)).map(stem);
  const isSpecTok = t => /^[#/:@]/.test(t);
  // a command's key: its verb (aliases resolved) and words, specifications as '*' (so "color /A red" and "color /B red"
  // are one command to learn from); a recipe's {map} is a specification too
  function keyOf(line) {
    const t = tok(String(line).replace(/\{(map|aln)\}/g, '#0'));
    if (!t.length) return '';
    const v = t[0].toLowerCase();
    return [Object.prototype.hasOwnProperty.call(ALIAS, v) ? ALIAS[v] : v, ...t.slice(1).map(x => (isSpecTok(x) ? '*' : x.toLowerCase()))].join(' ');
  }
  function features(info) {
    info = info || {};
    const objs = info.objects || [], f = [];
    const nm = objs.filter(o => o.type === 'model').length, nmap = objs.filter(o => o.type === 'map').length;
    if (nm) f.push('model'); if (nmap) f.push('map'); if (!objs.length) f.push('empty');
    if (objs.some(o => o.type === 'placement')) f.push('placement');
    if (nm > 1) f.push('models');                      // (two models or more: align, web/studioalign.js)
    for (const k of ['ligand', 'sugar', 'nucleic', 'ion', 'water']) if (info.kinds && info.kinds.has && info.kinds.has(k)) f.push(k);
    if (objs.some(o => o.type === 'model' && o.alignment)) f.push('alignment');
    if (info.selection) f.push('sel');
    if (info.raytrace) f.push('rt');
    if (info.interface) f.push('interface');
    return f;
  }
  const empty = () => ({v: 1, uni: {}, trans: {}, ctx: {}, phrase: {}, lines: {}, n: 0});
  // a stored model of the right shape (else a new one: storage edited or from another version)
  const usable = m => !!m && m.v === 1 && ['uni', 'trans', 'ctx', 'phrase', 'lines'].every(k => m[k] && typeof m[k] === 'object' && !Array.isArray(m[k])) && Number.isFinite(m.n);
  // suggestions that write a file, open something or remove things only fill the line (Enter again runs them)
  const careful = line => { const t = tok(line), v = (t[0] || '').toLowerCase();
    return ['save', 'open', 'close'].includes(v) || t.some(w => /^(delete|clear|reset)$/i.test(w)); };
  // the count tables are plain objects keyed by typed words and commands: a key such as __proto__ or constructor would
  // reach Object.prototype, so those are never counted and every read is of own properties only
  const UNSAFE = new Set(['__proto__', 'constructor', 'prototype']);
  const own = (o, k) => (o && Object.prototype.hasOwnProperty.call(o, k) ? o[k] : undefined);
  const inc = (o, k, d = 1) => { if (!UNSAFE.has(k)) o[k] = (own(o, k) || 0) + d; };
  const inc2 = (o, a, b, d = 1) => {
    if (UNSAFE.has(a) || UNSAFE.has(b)) return;
    if (!own(o, a)) o[a] = {};
    o[a][b] = (own(o[a], b) || 0) + d;
  };

  // the prior's bigram counts (from SESSIONS), built once
  const PRIOR = (() => { const t = {}, u = {};
    for (const s of SESSIONS) for (let i = 0; i < s.length; i++) { inc(u, keyOf(s[i]), PRIOR_W); if (i) inc2(t, keyOf(s[i - 1]), keyOf(s[i]), PRIOR_W); }
    return {t, u}; })();
  // idf of recipe words
  const IDF = {}, RWORDS = [];
  function index() {
    const df = {}; for (const r of RECIPES) for (const w of new Set(words(r.words + ' ' + r.line))) inc(df, w);
    for (const k of Object.keys(IDF)) delete IDF[k];
    for (const [w, n] of Object.entries(df)) IDF[w] = Math.log(1 + RECIPES.length / n);
    RWORDS.length = 0; for (const r of RECIPES) RWORDS.push(new Set(words(r.words + ' ' + r.line)));
  }
  index();
  // another module's commands (web/studioalign.js, studioattr.js): their verbs, recipes and usage examples
  function extend({verbs = [], recipes = [], examples = {}} = {}) {
    for (const v of verbs) VERBS.add(v);
    for (const r of recipes) if (!RECIPES.some(x => x.line === r.line)) RECIPES.push(r);
    for (const [k, v] of Object.entries(examples)) EXAMPLES[k] = (EXAMPLES[k] || []).concat(v.filter(e => !(EXAMPLES[k] || []).includes(e)));
    index();
  }

  function mapRef(info) { const k = ((info && info.objects) || []).findIndex(o => o.type === 'map'); return k >= 0 ? '#' + (k + 1) : null; }
  function alnRef(info) { const k = ((info && info.objects) || []).findIndex(o => o.type === 'model' && o.alignment); return k >= 0 ? '#' + (k + 1) : null; }
  function render(line, info) {
    for (const [ph, ref] of [['{map}', mapRef(info)], ['{aln}', alnRef(info)]]) if (line.includes(ph)) { if (!ref) return null; line = line.split(ph).join(ref); }
    return line;
  }

  function learn(model, line, info, query) {
    const m = model || empty(), k = keyOf(line);
    if (!k) return m;
    const prev = keyOf((info && info.prev) || '');
    if (UNSAFE.has(k)) return m;
    m.n++; inc(m.uni, k); m.lines[k] = String(line).trim();
    if (prev) inc2(m.trans, prev, k);
    for (const f of features(info)) inc2(m.ctx, f, k);
    if (query) for (const w of new Set(words(query))) inc2(m.phrase, w, k);
    return m;
  }
  // storage cap: the most used 300 commands, counts of the rest dropped
  function prune(model, max = 300) {
    const m = model; const keep = new Set(Object.entries(m.uni).sort((a, b) => b[1] - a[1]).slice(0, max).map(x => x[0]));
    for (const k of Object.keys(m.uni)) if (!keep.has(k)) { delete m.uni[k]; delete m.lines[k]; }
    for (const tbl of [m.trans, m.ctx, m.phrase]) for (const a of Object.keys(tbl)) {
      for (const b of Object.keys(tbl[a])) if (!keep.has(b)) delete tbl[a][b];
      if (!Object.keys(tbl[a]).length || (tbl === m.trans && !keep.has(a))) delete tbl[a];
    }
    // the words: the 2000 most counted
    const wt = Object.entries(m.phrase).map(([w, o]) => [w, Object.values(o).reduce((a, b) => a + b, 0)]).sort((a, b) => b[1] - a[1]);
    for (const [w] of wt.slice(2000)) delete m.phrase[w];
    m.n = Object.values(m.uni).reduce((a, b) => a + b, 0);
    return m;
  }

  // ranked suggestions for what is typed (text) in this scene (info) by the learned model
  function suggest(text, model, info, n = 5) {
    const S = SENT(), q0 = String(text || '');
    // a sentence: the words that can come next first (each with its translation), then what the words match
    const ns = S && q0.trim() ? S.next(q0, info, n) : [];
    if (ns.length) { const more = suggest1(q0, model, info, n).filter(s => !ns.some(x => x.line === s.line.trim())); return ns.concat(more).slice(0, n); }
    return suggest1(q0, model, info, n);
  }
  function suggest1(text, model, info, n) {
    const q = String(text || ''), qt = tok(q), qv = (qt[0] || '').toLowerCase();
    const commandLike = qt.length > 0 && (VERBS.has(qv) || [...VERBS].some(v => v.startsWith(qv) && qt.length === 1 && !/\s$/.test(q) && qv.length >= 2));
    const cmdName = qt.length ? (Object.prototype.hasOwnProperty.call(ALIAS, qv) ? ALIAS[qv] : qv) : '';
    const commands = info && info.commands;
    if (commandLike && commands && Object.prototype.hasOwnProperty.call(commands, cmdName) && (qt.length > 1 || /\s$/.test(q))) {
      const ps = paramSuggestions(q, cmdName, commands);
      const st = paramState(q, cmdName, commands);
      if (st && !st.unknown.length) {                       // a command being written: its parameters, then lines that continue it
        const more = rank(q, true, model, info, n).filter(s => !ps.some(p => p.line.trim() === s.line.trim()));
        return ps.concat(more).slice(0, n);
      }
    }
    const r = rank(q, commandLike, model, info, n);
    // a phrase that starts with a command's word ("show the ligand as sticks"): its words when no line starts with it
    return r.length || !commandLike || qt.length < 2 ? r : rank(q, false, model, info, n);
  }
  function rank(q, commandLike, model, info, n) {
    const m = model || empty(), feats = features(info), fs = new Set(feats);
    const prevKey = keyOf((info && info.prev) || '');
    // candidates: the recipes the scene allows, and the user's own commands
    const cand = new Map();
    RECIPES.forEach((r, i) => { if ((r.when || []).every(f => fs.has(f))) { const line = render(r.line, info); if (line != null) cand.set(keyOf(r.line), {line, i, arg: !!r.arg}); } });
    for (const [k, line] of Object.entries(m.lines)) if (!cand.has(k)) cand.set(k, {line, i: -1, arg: false});
    const qw = commandLike ? [] : words(q);
    const out = [];
    const N = m.n + Object.values(PRIOR.u).reduce((a, b) => a + b, 0) + 1, K = cand.size + 1;
    for (const [k, c] of cand) {
      // sequence: P(k | previous) with add-one smoothing backed off to the unigram
      const uni = ((own(m.uni, k) || 0) + (own(PRIOR.u, k) || 0) + 0.5) / (N + 0.5 * K);
      const tr = Object.assign({}, own(PRIOR.t, prevKey) || {}), utr = own(m.trans, prevKey) || {};
      for (const [b, x] of Object.entries(utr)) tr[b] = (tr[b] || 0) + x;
      const ttot = Object.values(tr).reduce((a, b) => a + b, 0);
      const pSeq = prevKey ? ((own(tr, k) || 0) + 2 * uni) / (ttot + 2) : uni;
      let s = Math.log(pSeq), why = '';
      if (prevKey && (own(tr, k) || 0) > 0) why = `often after ${prevKey.split(' ')[0]}`;
      if (c.arg && !fs.has('empty')) s -= 1;                  // (open: first in an empty scene, not over a loaded one)
      // scene: learned feature -> command counts (relative to how often the command is used at all)
      let sc = 0;
      for (const f of feats) { const cf = own(own(m.ctx, f), k) || 0; sc += Math.log((cf + 0.5) / ((own(m.uni, k) || 0) + 1)); }
      s += 0.3 * sc;
      if (c.i >= 0 && (RECIPES[c.i].when || []).length) { s += 0.4; if (!why) why = `for the ${RECIPES[c.i].when.join(' and ')}`; }
      if ((own(m.uni, k) || 0) >= 3 && !why) why = 'you use it often';
      // what is typed
      if (commandLike) {
        if (!c.line.toLowerCase().startsWith(q.toLowerCase()) || c.line.trim().toLowerCase() === q.trim().toLowerCase()) continue;
        s += 2;
      } else if (qw.length) {
        const rw = c.i >= 0 ? RWORDS[c.i] : new Set(words(c.line));
        let t = 0, hit = 0;
        for (const w of qw) {
          const learned = own(own(m.phrase, w), k) || 0;
          if (rw.has(w)) { t += own(IDF, w) || 1; hit++; }
          if (learned) { t += Math.log(1 + learned) * 2; hit++; }
        }
        if (!hit) continue;
        s += 3 * t / Math.max(1, qw.length) + (hit === qw.length ? 1 : 0);
        why = `matches "${qw.filter(w => rw.has(w) || own(own(m.phrase, w), k)).join(' ')}"`;
      } else if (prevKey && k === prevKey) continue;               // the command just run
      out.push({line: c.line, why, score: s, arg: c.arg, fill: c.arg || careful(c.line)});
    }
    out.sort((a, b) => b.score - a.score || a.line.localeCompare(b.line));
    return out.slice(0, n);
  }

  const api = {suggest, learn, empty, usable, prune, keyOf, features, words, careful, usage, optionsOf, paramState, paramSuggestions, extend, RECIPES, SESSIONS, VERBS, EXAMPLES};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.CelerisStudioSuggest = api;
})(typeof window !== 'undefined' ? window : globalThis);
