# Studio

The Studio is a page of the Celeris dashboard for pictures of atomic models and maps, and of molecules placed in their
tomograms (a **Place molecules** job). It opens from the dashboard's header (*Studio*), from the menu of a finished model,
map or **Place molecules** job (*Open in Studio*), or from the shell with
`celeris studio` (a project folder, a model or map file, or a PDB, AlphaFold DB or EMDB id). It also works without a
project: entries that are fetched and files that are opened are then kept in the Studio's own folder
(studio-project in the user's Celeris folder).

The page has three parts: the models and maps on the left, the picture with a command line under it in the middle,
and the settings on the right (Graphics, Colours, Selection, Export, Labels, Interfaces, Analysis, Compare, Scenes and Movie).

## Opening models and maps

- **Fetch** downloads a PDB entry (for example 1BRS), an AlphaFold DB prediction (AF-P00722-F1) or an EMDB map
  (EMD-11638, opened at the entry's recommended contour level). With *with the entry's map*, a PDB entry's associated
  EMDB map is fetched too.
- An **EMDB id** typed into the box lists the entry's maps under it, as the EMDB archive holds them: the primary map,
  the half maps, additional maps (often a sharpened or unsharpened map) and masks, each with its download size and
  the depositors' description (from the EMDB's entry record). The primary map is ticked; Fetch downloads the ticked
  maps, each into the project's studio/fetched folder (emd_7770_half_map_1.mrc, emd_7770_additional_1.mrc,
  emd_7770_msk_1.mrc; a file already there is reused) and adds it to the scene - an additional map at its recommended
  contour level where the entry gives one, a mask at 0.5. The command is `open EMD-7770 map half1 half2`
  (`primary`, `half1`, `half2`, `additional N`, `mask N`; `open EMD-7770` alone opens the primary map as before).
- **Open files** (or dropping files on the window) adds model files (.cif, .pdb), map files (.mrc, .map) and sequence
  alignments (.fasta, .a3m, .sto). Models and maps are copied into the project's uploads folder; a file never
  replaces another one there: the same file opened again is reused, and a different file with a name already taken is
  saved under a numbered name (model_2.pdb) and the status line says so.
- Jobs and files of the project are listed under the Fetch box when the project has any.
- Each model or map has a number (#1, #2, ...), a visibility switch and its own settings: the style (cartoon, sticks,
  ball and stick, spheres or molecular surface), the colouring, the colour ramp's range and, for a surface, its
  transparency. A model's settings also list its chains (below), and a map's settings are described under Maps.

A new scene starts in the Crisp look: occlusion of each part by the rest of the molecule from 64 directions, a key
light from the upper right that casts shadows, thin outlines in each surface's own darker colour, the cartoon coloured
by chain and a background that matches the page (white on the light page, near black on the dark page).

## Maps

A map's settings (click it in the list) hold every setting of the dashboard's map viewer, for each map separately:

- **Threshold**: a slider over the map's histogram (log counts of its values) with the recommended level (the map's
  clean level, or its job's contour) and 1, 3 and 5 σ (σ = the rmsd of the shown map) marked, and boxes for the level
  in map units and in σ. The view follows the slider while it is dragged; the scene records the level once, when the
  slider is let go, so one undo brings back the level before the drag. Dragging on the histogram does the same. While a
  mesh's level is dragged, the view draws the mesh by ray marching and makes the mesh's lines once the level has rested
  for a quarter of a second (making the lines takes about 0.2 s for a 256³ map). *auto* goes back to the recommended
  level.
- **Style**: solid surface, transparent surface (with its transparency) or mesh.
- **Colour by**: one colour; local resolution (the job's local-resolution map); the model (each point of the surface
  takes the colour of the nearest atom within a reach, 5 Å by default, so a map coloured this way follows the chains'
  colours; *Atoms of* limits it to some models or chains - a colour zone, the rest of the surface keeps the map's own
  colour); the values of another map of the scene on the surface (both maps must have the same box and pixel size);
  the distance from a centre (radial: the map's box centre, the models' centre, the centre of some atoms or a point
  in Å), the distance from an axis through that centre (cylindrical: x, y, z or any direction), the height along an
  axis; or the models' electrostatic potential at the surface (the Coulombic potential of their formal charges with a
  distance-dependent dielectric 4r, in kT/e, 1.4 Å outside the surface at the drawn level, as the molecular surfaces'
  Coulombic colouring; hidden models count, so the model can be hidden to see the map; it is computed again, about
  4 s for β-galactosidase, when the level changes). Every colouring but one colour and the model's has a palette
  (rainbow, red-white-blue, cyan-maroon, viridis, magma, turbo, red-yellow-blue or greys, each also reversed) and a
  range (by default the values over the drawn surface; −10 to 10 kT/e for the potential), and the colour key shows
  it. The geometric colourings are made in the page on a grid of at most 128 voxels across the shown box (they are
  smooth), so a new centre, axis or palette shows at once.
- **Where**: the map only near some residues (a zone of a given radius), cut open or a section at a depth, hide dust,
  smoothing (automatic, on or off), the detail of the shown map (96 to 384 voxels across), the job's solvent mask as a
  see-through shell, and the outline of the map's box (drawn into exported images too).
- **Display filter** (marked *display only*): a B-factor (negative values sharpen; Å²), a Gaussian blur (σ in Å, the
  same as B = 8π²σ²) and a low-pass filter (Å) applied to the map as shown. The B and blur sliders are live: while
  one is dragged the shown grid is filtered again on the server from its Fourier transform, kept per map (0.2 - 0.4 s
  per step for a 256³ grid, about 1 s for the first; EMD-7770 on a 24-core workstation), and the map's own payload
  follows when the slider is let go (one undo step, recorded as `volume #2 sharpen -60` or `volume #2 blur 1.5`). The
  map file is not changed; an exported image says so in the export panel's note, in a Comment in the PNG file and in
  the warnings of `celeris render`.
- **Segments**: the drawn map cut into regions at its level (`segment #2`), after Segger (Pintilie et al. 2010): each
  voxel at or above the level climbs to its highest neighbour until it reaches a local maximum of the density, one
  region per maximum, and regions are then joined across their saddles (the highest density on the boundary between
  two regions), the region with the lower peak into the other, least separated first - until the number of regions
  asked for is left, or (no number) every join whose separation (peak minus saddle) is under half of the range from
  the level to the map's peak. *smooth* blurs the map first by a Gaussian (Å): fewer, larger regions. Each region
  has a colour and the key lists the largest. A click on the surface selects a region (Shift-click adds or takes
  one away), the list shows them all with their volumes; regions can be hidden and shown, and the selected ones saved
  as a mask on the map's own grid (`studio/masks/`, each map voxel taking its shown voxel's region) for a masked
  refinement or a subtraction. The segmentation is made on the shown grid: EMD-7770 (β-galactosidase, 1.9 Å) at
  256³ in 2.0 s - 1,702 regions by its peaks alone, 24 with `regions 24` (about six per subunit).
- **New map**: this map minus another (scaled by the factor that leaves the least: the minimum rms of the
  difference, unless *scale automatically* is off), plus, the maximum, the minimum or the product of the two, or a
  copy of this map within a radius of some atoms (*Copy within*; the rest set to 0). The other map is sampled in Å
  on this map's grid when the two grids differ. The new map is written into `studio/maps/` (never over another
  file), added to the scene and drawn in place of the maps it came from (they are hidden). EMD-7770 (338³): 0.6 s
  for two maps on the same grid, 1.5 - 2.5 s when the second is resampled or scaled, 1.3 s for a copy within 3 Å of
  6CVM chain A.

Several maps can be shown at once. The first visible map is drawn as set; every other visible map is drawn as a mesh
over it, with its own level and colour (up to four), sampled in Å on the first map's grid, so maps of different boxes,
pixel sizes and origins line up. This works with or without a model in the scene.

## Fitting a model into a map

A model's panel has a *Fit into a map* group when the scene has a map:

- **Move model** turns the view's mouse into a mover of that model: a drag turns it
  about its atoms' centre, Shift-drag or the right button shifts it in the screen's plane, the wheel moves it toward
  or away from the viewer; the map stays. Each move is the model object's transform (undo puts it back) and is
  logged as a command in the scene's axes and Å - `turn #1 axis 0.12,0.98,0.15 angle 12.5 center 10,20,30` or
  `move #1 by 1.2,-0.4,3.0` - so a line typed again repeats it whatever the view. Esc or the button again: the mouse
  moves the view. *Reset* puts the model back where its file puts it.
- **Fit** refines the model as it is placed now as one rigid body in the map (`fitmap #1 in #2 [resolution r]`) with
  the **Fit model** job's own engine and settings for a local search: the model map at the map's resolution, its
  correlation with the map about the means inside the model map's envelope (ChimeraX fitmap's measure), six
  parameters refined coarse to fine. It runs in a process of its own on a GPU when one is free (else the CPU), with
  its progress shown and a *Cancel*. It reports the correlation, the atoms' mean map value, the share of atoms inside
  the drawn contour, and how far the model moved and turned; the model is moved by it (one undo step). From the same
  start the Studio's fit and a **Fit model** job (search local) move every atom alike: 6CVM in EMD-7770 from 6° and
  3.1 Å off, the largest difference between the two 0.00007 Å; the fit put the model 0.014 Å from its deposited
  place (correlation 0.864 at 4 Å; 6.1 s on an RTX 5080, 11.7 s with the process's start).
- **Fit globally** queues a **Fit model** job (global search over every orientation and position, the hand test,
  copies 1, no full report; `fitmap #1 in #2 global [resolution r] [symmetric | sym D2]`) in the project's queue,
  where it has its own page. When it finishes its placements are listed in the panel with their correlation and
  z-score: a click shows the model there, *Place* keeps it (`fitmap #1 in #2 global job N pick K`, one undo step).
  A placement of the mirrored map cannot be placed in this one: it is marked, and the map's hand should be flipped
  first (**Volume tools**). With *symmetric* a map of a job is searched with its point group (one placement per set
  of symmetry copies); a map file needs the group given (`sym D2`). 6CVM (the tetramer, 37,062 atoms) in EMD-7770 at
  8 Å: 121 s on an RTX 5080, placement 1 at the deposited place (0.0°, 0.2 Å; correlation 0.888, 23 σ above the
  wrong placements, confidence unique); each placement's model centre as the Studio places it lies within 0.005 Å
  of the job's own record of it.

## Placed molecules

A finished **Place molecules** job on tomograms opens as one object of the scene: its molecule types at their poses in
one of its tomograms, and its segmentations (the membranes of a **Segment membranes** job, or label maps) as surfaces.
It opens from the job's page (*Open in Studio*), from the project's list under the Fetch box (Placed molecules) or with
`open job:31`. A placement is drawn alone: models and maps of the same scene are listed and left out (the status line
says so). Jobs that placed single particles on micrographs stay on their own page.

A new scene with a placement starts in the *Cellular (illustration)* look (below) with the *Cellular* colours: one flat
colour per type in the order of the job's types (purple, gold, teal, dark green, pink, blue, orange, olive, ...) and the
membranes in cream, on white, without the tomogram's greys. The placement's settings (click it in the list):

- **Tomogram**: which tilt series of the job is shown.
- **Colours**: the types' colours in their order - Cellular, Illustrative, Goodsell (after D. S. Goodsell's palettes), the colour-blind safe sets
  (Okabe-Ito, Tol bright, IBM), pastel, muted, vivid, Studio, or the job's own (those of its page). A type's own colour
  wins. **Colour by** colours the copies by type, class, score, depth, distance to a membrane (with a colour key),
  orientation, half set or local resolution, as the job's page does.
- **Each type**: shown or not, its colour, its opacity, whether it is outlined, and its surface: the map as it is or
  low-passed to 10, 15, 20 or 30 Å (*smooth* ... *rounded*), for an illustration's simple forms. The low-passed surface
  encloses the same volume as the map at the type's level, so the copies keep their size. With membranes, a type's
  **copies** are all of them, the membrane-bound ones or the free ones, and the membrane-bound copies can take a colour
  of their own. A copy counts as membrane-bound when its centre lies within *Bound within* of a membrane (by default
  1.2 times the type's radius, the distance from its map's centre to its surface).
- **Each membrane**: shown or not, its colour (or a colour per piece), its opacity, its outline and its surface as
  segmented or smoothed: 10, 30 or 80 rounds of Taubin smoothing (Taubin 1995), which evens out the steps of the
  segmentation's voxels without shrinking the surface. A smoothed surface also leaves out its small pieces (under 300
  vertices and 0.2 % of the surface): specks, and the small closed bubbles inside a segmented membrane that would show
  as pits where the slab cuts it open.
- **Slab**: a slab through the scene, across the tomogram's z (its thickness), y or x, or across the current view, at
  a position (its centre as a share of the tomogram's half extent along that direction) and of a thickness in Å. The
  slab keeps the molecules whose centres lie in it, whole, and cuts the membranes at its faces; where a membrane is cut,
  its cut face is closed (*close the membranes' cut faces*), so a membrane shows as a solid wall with a clean rim. A face
  is drawn where the line of view enters the slab inside a membrane: the first crossing of the membrane's surface past
  that point is one from inside (its outward normal points away from the viewer). Both renderers draw the slab and the
  closed faces the same way.
- **Tomogram**: the tomogram's greys as a slice or a slab, or off (the default), with the position.
- **Detail**: the surfaces' level of detail over what the view needs (2 x for figures), and the tomogram's box edges.

Every setting of the look (lights, occlusion, outlines, fog, depth of field, background, path tracing, scene lights)
applies to the placement as to models and maps. The outlines of a placement are drawn by molecule (where the copy
changes and the depth steps), in each molecule's own darker colour by default, and laid over the path-traced picture
as well. The path tracer traces every copy in the slab (a tree over the copies, one over each type's surface) with
shadows, occlusion and light between them; a picture is exported at its size after every surface it needs has loaded.
A click on a copy names its type, particle, place and distance to a membrane in the status line.

Times on an NVIDIA RTX PRO 4000 Blackwell (Chromium, a 1280 x 873 px view): a scene of 20,000 copies of one type
(the 2,000 copies of a job on a virus-like-particle tomogram, repeated ten times at shifted places; 19.5 million
triangles drawn) turned at the display's 60 frames a second in the interactive renderer; path traced, it refined at
about 100 ms a sample (the trees over 20,000 copies built in 0.32 s). A 3000 x 2000 px export path traced at 256 samples
a pixel took 60 s for the whole scene and 22 s for the 5,500 copies in a 500 Å slab. With the tracer's program compiled,
turning path tracing on gave the first sample after 0.36 s; the longest task on the page meanwhile was 0.33 s (building
the trees).

## Colour schemes

| Scheme | What it shows |
|---|---|
| Chain, Entity | One colour per chain; Entity gives chains with the same sequence the same colour. |
| Secondary structure, Element | Helix, strand and coil; carbon grey with the other elements in their colours. |
| Hydrophobicity | The Kyte-Doolittle hydropathy of each residue, from -4.5 (Arg, teal) to 4.5 (Ile, amber) (Kyte & Doolittle 1982). |
| Electrostatic potential | On the molecular surface: the Coulombic potential 1.4 Å outside the surface, in kT/e at 298 K, red at -10, white at 0 and blue at +10 by default. On the cartoon and atoms: each residue's formal charge. |
| Conservation | The conservation of the alignment column of each residue, from white (variable) to purple (conserved); grey where a residue has no column. |
| B-factor, Q-score, CC | The per-residue values of the model file (B-factor) or of a Model validation job's report (Q-score, CC). |
| Attribute | Any per-residue value through a palette of its own: pLDDT, deviation after an alignment, a file's values and others (Colour and size by attribute, below). |
| One colour | A colour chosen by the user. |
| Residue type | Positive (Lys, Arg, His) blue, negative (Asp, Glu) red, polar (Ser, Thr, Asn, Gln) green, hydrophobic (Ala, Val, Leu, Ile, Met) grey, aromatic (Phe, Trp, Tyr) purple, special (Gly, Pro, Cys) orange; other residues grey. |
| Clustal X colours | The residue colours of Clustal X (Thompson et al. 1997), per residue, without the alignment's conservation rule. |
| Residue name | A colour per residue name (RasMol's shapely colours for amino acids and nucleotides); `color resname ARG blue` edits the table for the scene. |
| Contacts | A residue with a heavy atom within 4.0 Å of another chain takes that chain's colour (the nearest one); the others a paler shade of their own chain's colour. |
| Burial | 1 − the residue's relative solvent-accessible area (below), from white (exposed) to dark blue (buried). |
| Distance | The residue's nearest distance to the atoms named (`color bydistance from ligand`), red near (0 Å) through white to blue far (20 Å by default). |
| Distance from the centre | The distance of the residue's atom centre from its model's centre, from purple (core) to yellow (outside). |
| Alternating residues | The chain's colour and a shade of it in turn along the chain (the register of a strand or helix). |

Schemes with a range draw a colour key on the picture and in exported images (bottom right by default; the Labels
panel moves or hides it). The range of each model's ramp can be set in its settings, for each model separately (also
the Coulombic potential's). A scene saved by an earlier version of the Studio opens with the look it was saved with (its colour ramps,
depth fog, nucleotide and cartoon styles and speck lighting); what that version did not have is off.

**Chain colours.** The Colour section of the Graphics panel (or `palette NAME`) sets the colours of chains, entities
and models: the Studio's own, pastel, Goodsell (after D. S. Goodsell's palettes), muted (Tol), vivid, and the sets that stay distinguishable with
colour-vision deficiencies - Okabe-Ito, Tol's bright set and IBM's - and two sequential palettes, viridis and
cividis, that run along the chains (or entities) in their order (more palettes, their order and a model's own:
Colours, below). Illustrative gives protein chains pastel mint, blue,
green and lavender, close together in lightness, and nucleic-acid chains their own rose and lilac, counted apart, so
DNA and RNA stand out from the proteins they bind. Entity colouring gives chains with the same sequence
the same colour. Each model's settings list its chains (identifier, entity, kind and residue count) with a colour, a
visibility switch and a style for each, and below them the chain's molecular surface: shown or not, its colour and
its transparency (Molecular surfaces, below); these are layers named *chain #1/A* (see Layers). *Copy colours* and *Paste
colours* (Selection panel) carry the chain palette, the colour layers and each object's colouring from one scene to
another. In sticks, heteroatoms take their element's colour and carbons the colour of their residue (its chain's, or a
colour given to it); `color ligand byelement` makes those carbons grey.

**Electrostatic potential.** The charges are the formal charges of the ionisable groups: -1 for Asp and Glu (shared by
the two carboxyl oxygens), +1 for Lys (NZ) and Arg (shared by NH1 and NH2), 0 for His, -1 for each nucleic acid
phosphate, the charge of common ions by their PDB names (Mg, Ca, Zn, Mn, Co, Ni, Cu, Cd and FE2: +2; FE: +3; Na, K:
+1; Cl, Br, I: -1), and the chain termini where they are evidently the chain's own ends: +1 on the first nitrogen of a
protein chain when that residue has its amine hydrogens (H1, H2, H3) or is numbered 1 or lower, and -1 on the last
carboxyl group when the model has its terminal oxygen OXT; in both cases only when nothing is bonded to the terminus
(a cap such as ACE, FOR, NME or NH2, or any residue within a peptide bond's length). A chain that starts at a later
residue or ends without OXT is taken as cut short (a model of part of the protein) and its ends are left neutral.
Other ligands (ATP, heme, cofactors) carry no charge. The potential at a point is
φ = Σ 332.06 q_i / (ε r_i) kcal/(mol e) with the distance-dependent dielectric ε = 4 r (r in Å), divided by
kT = 0.5925 kcal/mol. It is evaluated on a grid of at most 128 cells across the surface's box: for each cell next to
the surface, the surface is found along the density's gradient through the cell (the crossing nearest the cell,
refined by bisection) and the potential is taken 1.4 Å outside it along the surface's normal; every point of the
surface takes the value of its cell. (A unit charge at the centre of one carbon's surface gives 14.6 kT/e there, as
Coulomb's law with ε = 4 r gives at 3.1 Å.) The
computation runs on the server's CPU, a block of cells at a time: 0.5 s for PDB 1BRS (six chains, 242 charged atoms, 77,000 surface points) and 7 s with about 75 MB in use besides the surface map itself (127 MB on a 322³ grid) for a 50,000-atom test structure (2,500 charges, 490,000 points), once per surface.

**Conservation.** An alignment is pasted or uploaded in a model's colour settings (*Conservation*, *Add…*), opened as a
file, or opened from the project with `open path/to/alignment.a3m`. The format is taken from the file's extension
(.a3m; .fasta, .fa, .faa, .aln; .sto), else from the text: Stockholm by its header, aligned FASTA when every row has
the same length (lower-case letters are then residues), else A3M. FASTA alignments must be aligned (rows of equal
length with '-' for gaps); in A3M files the lower-case letters (insertions relative to the first sequence) are left
out; Stockholm files are read without their annotation lines and must hold one alignment (one record ended by //). An alignment holds at most 50 million residues and
gaps, and its first sequence at most 50,000 residues. Each chain of the model is aligned to the alignment's
first sequence (Needleman & Wunsch 1970; BLOSUM62, Henikoff & Henikoff 1992, gap penalty 4, free end gaps); a chain
under 30 % identical to it, or with fewer than 10 aligned residues, is left grey and named in the status line. For
each column, the residue frequencies are weighted by position-based sequence weights (Henikoff & Henikoff 1994) and
the conservation is 1 - H / ln 20 (ln 4 for nucleic acids), where H is the Shannon entropy of the column's residues
(Shannon 1948), the entropy-based measure of AL2CO (Pei & Grishin 2001) with position-based weights instead of its
independent counts. An alignment is read as nucleic acids when at least 90 % of its letters are A, C, G, T, U or N,
else as protein (an alignment whose letters are all nucleotides or IUPAC codes, matched to a nucleic chain, is read
as nucleic acids too). Letters outside its alphabet (X, B, Z ... in proteins; N, R, Y ... in nucleic acids) count as gaps
and never as identities when a chain is matched to the first sequence, and columns where more than half of the weight is in gaps have no value. An alignment saved again under its name
replaces the earlier one and the colours follow it. The alignment is kept in the project (studio/alignments/) and is not sent to any other
service.

## Colours

The Colours tab and the commands below are one colour model. Each model has a base: its scheme (*Colour by*) and, for
chains and entities, a palette. The scene adds an element table, the carbons' colour, the waters' and ions' display
and their colours. Colour layers then apply in order (a colour, a scheme, the carbons of a part, lighten or darken),
and a fade comes last. The tab lists this stack in words, each entry with a button that removes it. Every control of
the tab runs a command, which the command line's log shows, and undo takes it back. The scene file holds all of it
(the keys `coloring` and `themes`, a model's `chain_colors`, `palette_order` and `color_from`, a layer's `carbon`,
`adjust` and `color_from`); exports and `celeris render` draw it the same way. A colour layer of waters or ions alone (`color solvent blue`, `color :ZN grey`) colours their atoms; a chain's colour leaves its waters and ions by element.

**Chains and palettes.** The palettes are the Studio's own, Okabe-Ito, Tol's bright, muted, light and vibrant sets and
IBM's (all told apart with colour-vision deficiencies), pastel, Goodsell pastel (after D. S. Goodsell's illustrations),
illustrative, cellular, named colours (`named`; CSS named colours: tan, sky blue, plum, light green, salmon ...; `classic`
is read as `named`), primary, vivid, greys (dark and light in turn), and the sequential viridis, cividis, magma and plasma, which run along the chains in their order. A
click on a palette gives it to the scene (`palette tol_light`); a palette dragged onto the chain table gives it to that
model alone (`color #1 palette okabe_ito`). *Reverse* and *Shuffle* change the order (`palette tol_bright reverse`,
`palette shuffle 7`: a seed repeats a shuffle). Each chain has a swatch: a click picks its colour (`color #1/A #rrggbb`)
and a swatch dragged onto another chain copies its colour (`color #1/B like #1/A`, the colour as drawn before a fade).

**Elements.** In sticks, balls and spheres the heteroatoms take their element's colour from a table: the Studio's own,
CPK as RasMol draws it (nitrogen #8F8FFF, oxygen #F00000, sulfur #FFC832), Jmol's (nitrogen #3050F8, oxygen #FF0D0D,
sulfur #FFFF30) or soft (muted tones for figures) - `elements table cpk`. Each element's colour can be set (the tab
shows N, O, S, P, Se, Fe, Zn, Mg, Ca, Mn, Cu, Na, K, F, Cl, Br and I; the command takes any symbol:
`elements color N #3050f8 FE #e06633`). Carbons take their residue's colour by default; `color carbons grey`, `color
carbons element` (the table's) or a colour set them for the scene, and `color ligand carbons yellow` for a part.
The Studio's models are drawn without hydrogens.

**Waters and ions.** `waters all`, `waters none`, `waters near ligand within 5` (only the waters with an atom within
5 Å of the part) or `waters layers` (as `show` / `hide solvent` say); `waters style spheres | ball | dots | sticks`
with `size` (a factor) and `color`. Spheres are drawn at 0.35 × the van der Waals radius (0.53 Å for oxygen), balls at
0.25 ×, dots at 0.11 ×. `ions size ionic` draws ions as spheres of their six-coordinate ionic radius (Shannon 1976:
Na⁺ 1.02 Å, K⁺ 1.38, Mg²⁺ 0.72, Ca²⁺ 1.00, Mn²⁺ 0.83, Fe²⁺ 0.78, Zn²⁺ 0.74, Cl⁻ 1.81 ...), `vdw` as van der Waals
spheres, `ball` as small balls; `ions color` gives them one colour (else their element's).

**Ligands and glycans.** A ligand keeps its own colour separate from the protein: `color ligand carbons yellow` (the
tab's *Carbons*) or `color ligand #e0a52b` (the whole ligand's residue colour; its heteroatoms stay by element).
Glycans are drawn as SNFG symbols (`style glycans snfg`) or as sticks in their chain's colour.

**Selection.** *Colour it* gives the selection the tab's colour; *Take colour* turns the pointer into an eyedropper
(a click on a residue makes its colour the tab's), and *Paint* colours each residue clicked (`color /A:45 #rrggbb`
per click). *Lighten*, *Darken*, *Desaturate* and *Saturate* change the selection's colours by 30 % (`color sel
lighten 0.3`: toward white, toward black, or the saturation in HSL), over the layers before them. *Fade the rest*
keeps the selection's colours and fades everything else toward the background, grey or white (`fade sel amount 0.7
to background`; atoms too); `fade off` ends it.

**Themes.** `theme save NAME` keeps the scene's colours under a name, in the scene and in the user's themes (the file
studio-themes.json in the Celeris folder, CELERIS_CONFIG_DIR; at most 100). `theme apply NAME` gives them to the scene
open now: the palette and its order, the element table, carbons, waters, ions, the residue-name table, each model's
scheme by order (model 1 takes the theme's model 1; conservation without an alignment and attributes are left as they
were) and the colour layers, which replace the scene's (the display layers stay). The scene's fade stays its own.
*Copy colours* and *Paste colours* (Selection panel) carry the same theme through the clipboard.

**What is computed.** Burial is 1 − SASA / max per residue: the solvent-accessible area by dots (Shrake & Rupley
1973; 48 points per atom, 24 above 100,000 atoms and 12 above 400,000; van der Waals radii + a 1.4 Å probe; each
model alone; waters left out) over the largest area of that residue type (Tien et al. 2013); residues without a
maximum (ligands, and modified residues not mapped to their parent as MSE, SEP, TPO and PTR are) have none (grey). On PDB 1ATP (chains E and I,
354 residues, with ATP, the Mn ions and the phosphorylated residues; waters removed) the total area is 15,476 Å²
against 15,402 Å² from Biopython 1.84's ShrakeRupley (200 points per atom); per residue r = 0.996, mean absolute
difference 2.8 Å². In Node.js 22 on one workstation CPU, burial took 30 ms for PDB 1AKE (3,816 atoms),
0.22 s for 6CVM (37,062 atoms) and 1.0 s for 7K00 (149,338 atoms; 24 points); contacts 16 ms, 0.10 s and 0.61 s; the
distance from chain A of 7K00 (3,678 residues) 0.38 s. Each is computed once per model and kept while the scene is
open.

## Colour and size by attribute

An attribute is one value per residue. A model's settings (*Colour by: Attribute*) or `color #1 byattribute NAME`
colour a whole model by one, through a palette, with a colour key; `size #1 byattribute NAME` sizes its atoms (balls
or spheres) or draws its cartoon as a tube whose diameter follows the value. Residues without a value are grey (and
keep their usual size). The Compare panel lists each model's attributes; `attribute list` gives them with their range.

| Attribute | Where it comes from |
|---|---|
| `bfactor`, `occupancy` | The model file: the mean over each residue's heavy atoms. |
| `plddt` | Predicted models: the B-factor column, which holds the predicted lDDT (0 - 100; a file on 0 - 1 is scaled). A model is taken as predicted when its file is named as an AlphaFold DB entry (AF-P69441-F1), is a ModelCIF file with local pLDDT, names AlphaFold, ColabFold, ESMFold, OpenFold, Boltz, Chai-1 or RoseTTAFold in its header, or has confidence files beside it. Drawn in the AlphaFold DB's palette: dark blue at 90 and above, light blue from 70 to 90, yellow from 50 to 70 and orange below 50 (Jumper et al. 2021; Varadi et al. 2022). |
| `pae_domain` | Domains of the predicted aligned error (PAE), found by clustering a graph of the residues whose mutual PAE is below 5 Å (Oeffner et al. 2022), when the model's PAE file is beside it: an AlphaFold DB entry fetched in the Studio brings its PAE, and AlphaFold 2 and 3, ColabFold and Boltz confidence files are read with pdb_align. |
| `q`, `cc` | A Model validation job's report: the Q-score and the map-model correlation of each residue. |
| `localres` | The local-resolution map of a map in the scene, sampled at each residue's Cα (P for nucleotides), in Å. |
| `deviation`, `lddt`, `domain` | An alignment (Align and compare): the distance of each matched Cα from its partner after the superposition drawn (Å), its lDDT-Cα, and the rigid domain it belongs to in a flexible fit. Both models get them. |
| a file's name | *Load attribute file* (a model's colour settings or the Compare panel) or dropping the file on the window: CSV or TSV with the columns chain, residue, value (a header row is optional; its value column names the attribute; an optional first column `model` gives #1, #2 ...), or a file in ChimeraX's defattr format: `attribute: NAME`, `recipient: residues` (or `atoms`: each residue takes the mean of its atoms' values) and data lines of a tab, a residue (`/A:12`, `#2/A:12`, `/A:10-20`) and a value. A file with an unreadable line is refused with the lines at fault; its values are kept in the scene, so a saved scene carries them. |

Palettes: alphafold (the four bins above), bfactor and bluered (blue - white - red), q and redblue (red - white -
blue), deviation, localres, viridis, cividis, magma, rainbow (turbo), grey and domains (one colour per domain). Each
attribute has its own by default; `palette NAME` and `range lo,hi` on the command, or the model's settings, change them.
Fetching an AlphaFold DB entry colours it by pLDDT.

## Molecular surfaces

A model in the molecular surface style is drawn as one surface of all its heavy atoms, coloured like the model: each
point of the surface takes the colour of the nearest atom. The surface settings of a model offer:

- **Smooth (Gaussian)**: the Gaussian surface the Interfaces job draws (the default).
- **Solvent excluded**: the surface a probe ball of the given radius (0.5 - 3 Å, 1.4 Å by default) cannot enter
  (Connolly 1983), computed as a distance map on a grid of at most 224 points across (0.6 Å spacing or finer for
  small models).
- **One surface per chain**: each chain's own surface; where chains touch, the surfaces meet instead of merging.
- **Transparency**: 0 (opaque) to 90 %.
- **Per chain** (the chain rows of a model's settings, `layer chain #1/A surface true | false | default`,
  `layer chain #1/A transparency 0.5`, `layer chain #1/A surfaceColor white | none`): each chain's surface shown or
  hidden, see-through by its own amount and coloured apart from its cartoon (none: the chain's colour). A surface part
  takes the transparency of its nearest atom's residue, so one chain can be drawn as glass over its cartoon while the
  next stays opaque; in the interactive renderer an opaque part keeps the solid surface's shading, and in path tracing
  opaque parts cast shadows and see-through parts do not. When every residue of the surface has the same
  transparency, the surface is drawn as before (one transparency). A hidden chain (its visibility switch off) hides its
  surface too. The kind of surface (Gaussian or solvent excluded), the probe radius, one surface per chain and the
  detail stay settings of the whole scene: the surface is one map computed on one grid for all models, so they cannot
  differ between chains.
- **Detail**: the spacing of the grid the surface is computed on. By default it follows the models' size: 1 Å for
  boxes up to 320 Å across (the solvent excluded surface: 0.6 Å up to 134 Å), coarser beyond. Fine (0.7 Å), finer (0.5 Å) and
  finest (0.35 Å) show smaller grooves and bumps; the grid is kept to 384 points across (320 for the solvent excluded
  surface), so a large complex gets the finest spacing that fits. On barnase-barstar (PDB 1BRS, 4,638 heavy atoms), the
  Gaussian surface as drawn lies within 0.15 Å (median) and 0.49 Å (95th percentile) of the surface computed at 0.2 Å
  at the default spacing, 0.04 and 0.12 Å at 0.5 Å, and 0.02 and 0.06 Å at 0.35 Å; it is made in 0.1, 0.6 and 1.5 s on
  one CPU.

## Cartoon shape and secondary structure

The cartoon follows the C-alpha atoms (the phosphates of nucleic acids) on a spline through them. A scene has one of
three looks, chosen in the Look row of a model's Cartoon shape section or with `cartoon style modern` / `cartoon style
flat_band` / `cartoon style tube` (`classic` is read as `flat_band`):

- **modern**, labelled Bevelled (the default for new scenes): helices and strands are bands 2.4 Å wide and 0.7 Å thick
  with a rounded-rectangle cross-section (corners of 0.3 Å radius, the bevel), the coil a tube of 0.7 Å. Each residue's
  side (its peptide plane) is placed in a rotation-minimising frame along the spline (double reflection; Wang et al.
  2008) and turned smoothly from one residue to the next, so a band does not flip or twist faster between residues.
  Strands are straightened through their pleat: each strand residue's control point is averaged with its neighbours
  (1-2-1), the strand's inner residues once more, and the sides of a strand are averaged likewise; Strands (0 - 1) sets
  how far (0: on the C-alphas). Helix, strand and coil share one ring of points, so the band narrows into the coil
  through blended rings with no cap or crack inside, and the normals lean with the change of width. A strand ends in an
  arrowhead 4 Å wide with a flat back face and a crisp edge.
- **flat_band**, labelled Flat bands: bands 2.3 Å wide and 0.44 Å thick with round edges, a coil of 0.48 Å, the side of
  each residue interpolated linearly, a strand straightened once over its inner residues. Scenes of spec version 12 and
  earlier are drawn with it.
- **tube** (a trace): the backbone as one smooth tube of constant radius through the C-alphas (the phosphates of nucleic
  acids), without helices, strands or arrows - the modern look's coil, every residue drawn as coil. The radius is 0.8 Å
  by default (0.05 - 4 Å); a thin trace is 0.3 Å. The model panel's Style has *tube (trace)* with a Radius slider
  (`style #1 tube`, `style #1 tube radius 0.5`, `style #1 trace`; `cartoon style #1 tube radius 1.2` sets the same
  look). The tube is coloured residue by residue as the cartoon is, drawn by both renderers and outlined like the
  cartoon. A worm (`size #1 byattribute bfactor target cartoon`) on a model in the tube look takes the tube's diameter
  at factor 1, so the two agree; on another look it starts from 1.4 Å as before.

The Cartoon shape section (and `cartoon style`) also sets, for that model:

- **Width** and **Thickness** of helices and strands, the **Coil** and **Nucleic acid** tubes' diameters (Å).
- **Cross-section** of helices and strands: modern - a rounded rectangle (its **Bevel**: the corners' radius), flat with
  round edges, oval, or a barbell (round edges and a thinner bar between them, **Bar** × the thickness); flat bands - flat
  with round edges (the default), oval, or a rounded rectangle (a superellipse of power 6).
- **Helices** as ribbons or as tubes: a cylinder (4 Å across by default) along the helix's axis. The axis is found by
  moving each C-alpha along the bisector of its two bonds to its neighbours by the helix's radius, measured from
  consecutive bisectors (2.3 Å for an alpha helix, 1.9 Å for a 3-10 helix), then smoothing; where fewer than three
  quarters of a helix's residues have a helical C-alpha angle (residues set to helix by hand on an extended chain), the
  tube follows the C-alphas instead. Helices shorter than four residues stay ribbons.
- **Arrows** on strands or not, and the arrow's width.
- **Colours** (modern): sharp - each residue its own colour, changing at the middle between two C-alphas - or blended
  from one C-alpha to the next.
- **Quality** (modern): rings per residue and points around each ring - auto (by the model's size: 10 × 16 below 3,000
  residues, 6 × 12 to 10,000, 4 × 10 to 30,000, 3 × 8 above), low (4 × 8), medium (6 × 12), high (10 × 16) or max
  (16 × 24). Triangles = residues × rings × points × 2: on a 70S ribosome (PDB 7K00, 10,101 C-alpha and P atoms) auto
  makes 807,000 triangles, low 645,000, medium 1.45 million, high 3.2 million and max 7.7 million.

Short forms: `cartoon helix tube`, `cartoon sheet arrows off`, `cartoon profile barbell`, `cartoon colors blend`,
`cartoon quality high`. A slider previews the shape while it is dragged, once per frame (models of more than 3,000
residues with a coarser ribbon); letting it go draws the full ribbon and is one undo step. The shape is kept with the
scene; a scene without one draws with its look's defaults. The same cartoon is drawn in the dashboard's model viewer
and in Exemplar (modern by default), and path traced as part of the scene.

Made on one CPU core (node, best of five, the machine otherwise loaded) at auto quality, the modern cartoon takes about
as long as the flat bands and has as many triangles: adenylate kinase (PDB 1AKE, 428 residues) 56 ms against 39 ms,
137,000 triangles each; beta-galactosidase (PDB 6CVM, 4,084 residues) 196 ms against 198 ms, 593,000 triangles; the 70S
ribosome (PDB 7K00) 223 ms against 240 ms, 807,000 triangles. In the Studio on an RTX 5080 (headless Chromium through
ANGLE / D3D12, 600 × 809 px view) the ribosome turns at the display's 60 frames per second with either look (median
frame 16.7 ms, 90th percentile 19.8 - 20.3 ms).

Secondary structure is assigned from the C-alpha geometry (P-SEA; Labesse et al. 1997). Residues can be set to helix,
strand or coil by hand, from the Selection tab (Draw as Helix, Strand or Coil) or with `ss`; later settings override
earlier ones, the settings are kept with the scene, and Computed secondary structure in the model's panel (`ss reset`)
removes them. The sequence strip marks helices and strands as drawn.

## Assemblies and symmetry

A model can be drawn with its copies: as one of its biological assemblies, with its crystal symmetry mates, or expanded
by the point group of the map it was built into. The copies are generated in the Studio from the model's own file - the
asymmetric unit is read once and copied by each operator - so nothing more is downloaded and the copies follow the
model's colours, styles and settings. Copy *k* of chain A is named A-*k* (an assembly's copies take their operator's
number, as RCSB's assembly files name them: A, A-11, A-16 ...); the identity keeps A. The model panel's *Assembly and
symmetry* section holds the controls; *Colour by: Copy* (`color #1 bycopy`) gives each copy its own colour from the
chain palette, with a key of its first copies; *Chain* gives every chain of every copy its own colour, and *Entity* the
copies of one sequence the same colour.

- **Biological assemblies** (the *Assembly* select, `assembly #1 1`, `assembly #1 list`, `assembly #1 asymmetric`,
  `open 1STM assembly 1`): the assemblies the deposited mmCIF file lists (pdbx_struct_assembly, _gen and
  pdbx_struct_oper_list; REMARK 350 of a PDB file), with their description, oligomeric state and chain count.
  Operator expressions such as `(1-60)`, `(1,6,11)` and products `(X0)(1-60)` are read as the PDBx/mmCIF dictionary
  defines them. On satellite panicum mosaic virus (PDB 1STM, 5 chains and 5,633 atoms in the asymmetric unit),
  assembly 1 is 12 operators on the 5 chains: 60 chains and 67,596 atoms, the chain names and coordinates as in RCSB's
  file 1stm-assembly1.cif (largest difference 0.0007 Å). An entry whose file names no such assembly is opened from
  RCSB's assembly file instead (`open ID assembly N`).
- **Symmetry mates** (*Mates within* in the Crystal row, `symexp #1 within 6`, `symexp #1 within 4 select /A`): the
  copies of a crystal structure by every operator of its space group and the cell shifts around it whose atoms come
  within the given distance (Å; 6 by default, at most 30) of the model or of a selection of chains and residue ranges.
  They become one new object, *symmetry mates of #1*, coloured by copy; each copy is tagged with its
  operator (as x, y, z), its cell shift and its closest approach. The cell and space group come from CRYST1 or _cell
  and _symmetry. On trypsin - BPTI (PDB 2PTC, I 2 2 2), 5 mates lie within 6 Å; gemmi's neighbour search finds the
  same 5 operators and cell shifts.
- **The unit cell** (*unit cell* in the Crystal row, `cell #1 show`): the cell's 12 edges, in the model's frame.
  Cryo-EM entries carry a placeholder cell of 1 × 1 × 1 Å; symexp and the cell refuse it and say so.
- **Point-group and helical expansion** (the *Symmetry* field, `symmetry #1 D2 center map`, `symmetry #1 C3 center
  120,120,120`, `symmetry #1 helical rise 4.75 twist -1.2 copies 5`, `symmetry #1 off`): a model of one asymmetric unit
  copied by Cn, Dn, T, O or I about a centre - the map's centre (its origin plus half its box, voxel n / 2 on each axis,
  as RELION reconstructs) or a point in Å. The axes are RELION's, as Celeris's maps use them: Cn about z, the 2-fold of
  Dn about x, T, O and I as in RELION's symmetry library (I = I2: a 2-fold on z and a 5-fold in the x - z plane). A
  helical expansion adds the screw copies -n .. n (twist in degrees, rise in Å along z), alone or with a point group.
  On beta-galactosidase (PDB 6CVM in EMD-7770, 338³ voxels of 0.637 Å), chain A expanded by D2 about the map's
  centre lands on the deposited chains B, C and D (C-alpha RMSD 0.007 - 0.013 Å). A model moved in the scene (by a
  fit, an alignment or a drag) is expanded about the scene's axes and centre: the operators are turned with the model,
  so the copies sit where they would around the map. An expansion whose atoms would exceed the scene's limit is refused
  before any copy is made.

Each expansion is checked: the closest approach between heavy atoms of copy 1 and the other copies (waters and ions on
symmetry axes left out), the atoms closer than 2.2 Å (a clash), and copies whose C-alphas mostly lie within 1 Å of copy
1 (the model has this symmetry already, or the centre is not the map's) - the command's reply and the panel say it
(`symmetry #1 check`), and the scene's notes warn of a clash or an overlap. An expansion that cannot be made (no map for
`center map`, an assembly the file does not list) draws the model as deposited and says why.

Large assemblies: the copies' trace is made from the asymmetric unit's (its bonds, residues and values computed once
and copied), so a capsid is ready in about the time of one copy plus the copying, and keeps its bonds at any size.
Measured on an RTX 5090 workstation (32 hardware threads; the 1-minute load average below 6 for the 5 minutes before
and no process on the GPU other than open desktop windows (a browser, two ChimeraX windows and a launcher, 220 - 280 MiB each)), each scene the first request of a new server process: the 60-mer of PDB 1STM (67,596
atoms, 60 chains) in 1.1 s, its answer 3.8 MB (0.8 MB compressed); human rhinovirus 14 (PDB 4RHV assembly 1, 60
copies of 4 chains: 392,520 atoms, 240 chains) in 1.3 s, 24 MB (4.7 MB compressed); the T = 4 capsid of Nudaurelia
capensis omega virus (PDB 1OHF assembly 1: 1,071,060 atoms, 480 chains) in 1.9 s, 66 MB (13 MB compressed). Its
cartoon is 8.8 million triangles, built in 1.7 s (node, one core; the tube look 8.7 million in 1.1 s). For comparison,
the HIV-1 capsid deposited as one model (PDB 3J3Q, 2,440,800 atoms) takes 67 s to read and prepare without copies, and
has no bonds (over 120,000 atoms a model's bonds are not computed).

The copies' cartoon is drawn as instances: each set of copies (the copies of the same atoms) has its cartoon made once,
from its first copy, and every copy draws it moved to its place, with its own colours, shown residues and picking (a
residue picked or selected in copy 37 is that copy's). A copy that is drawn differently from the others - residues in
sticks or with atoms over its cartoon, its cartoon hidden inside a chain, another secondary structure set by hand or
another cartoon shape - is made in full and drawn as before, while the other copies stay instances; colours alone
(colour by copy, a chain coloured red) never take a copy out. The copies share their first copy's computed secondary
structure. Atoms (sticks, balls, spheres) and nucleotide slabs are still made for every copy: 1OHF's 1,071,060 atoms as
spheres are on screen 5.7 s after the scene changes (28.3 s before instances: the hidden cartoon was made for every copy
too), turning at 60 frames per second. The occlusion and the
key light's shadow draw the instances, and a slab or clip cuts them as it cuts the rest (their cut faces too); the path tracer takes every copy's triangles (its bounding volume hierarchy has
no instance level), which adds the expanded copies' time to its preparation (1OHF: 43.5 million triangles listed in
3.8 s before its BVH is built).

In the Studio on an RTX 5080 (headless Chromium through ANGLE / D3D12, the Studio look), the view turns at the display's
60 frames per second with or without instances - median frame 16.6 - 16.7 ms, 90th percentile 19 - 21 ms - for 1STM's
60-mer (2.7 million cartoon triangles), 4RHV's (15.4 million) and 1OHF's (1,071,060 atoms, 43.5 million). The time to the
first picture after the scene changes, the server's copies ready (expanded / instances / the asymmetric unit alone): 1STM
2.0 / 1.0 / 0.2 s, 4RHV 11.0 / 1.7 / 0.5 s, 1OHF 37.1 / 5.2 / 1.4 s; 1OHF on a fresh page 3.9 s, of which the server's
answer is 1.8 s (cold: 4.4 s more). Drawn with instances, the picture is the expanded drawing's within rounding: the
copies' coordinates are rounded to 0.01 voxel in the trace, so a pixel at an edge or where two surfaces meet can differ
(1OHF at 800 × 600 px: 963 pixels by more than 8 of 255, mean difference 0.09). A scene draws at most 3 million atoms; a larger
assembly is refused with its atom count.

The command line reads these as sentences too: `show the biological assembly`, `show assembly 2`, `show the asymmetric
unit`, `show the symmetry mates within 6 Å`, `show the crystal packing`, `show the unit cell`, `expand by D2 symmetry`,
`apply C3 symmetry about 120,120,120`, `remove the symmetry copies`, `show as a thin tube`, `show it as a tube of radius
0.5 Å` (with more than one model in the scene: `... of model 2`).

## Nucleotides

Nucleic acids are drawn as a tube through their phosphates with each base as a slab: a rounded box over the base's
ring atoms (0.6 Å beyond them, 1 Å thick), joined to the tube by a short tube through C1'. The base's plane is that of
its six-membered ring, so the slabs show how the bases stack and pair, and a ribosome or a protein - DNA complex stays
readable where every atom as a stick did not. The Nucleotides row of a model's Cartoon shape section (and
`nucleotides`) chooses the style:

- **slabs**: a rounded box per base (the default); **rings**: the base's own five- and six-membered rings as slabs, so
  purines and pyrimidines differ in shape.
- **filled**: the sugar and base atoms as sticks, with the base's rings and the sugar's ring filled.
- **ladder**: one rung per base pair, from the tube to the pair's middle on either side, and a stub for an unpaired base.
  Pairs are found from the geometry: Watson-Crick G-C (N1-N3 with O6-N4 or N2-O2), A-U and A-T (N1-N3 and N6-O4) and
  G-U wobble pairs (N1-O2 and O6-N3), each donor - acceptor distance at most 3.6 Å, the C1' atoms 8 - 12.5 Å apart and
  the two base planes within 45°; a base pairs once, the pair with more hydrogen bonds first. On the 1BNA dodecamer
  this finds its twelve pairs; on a 70S ribosome (PDB 7K00) 1,314 pairs among 4,543 nucleotides.
- **stubs**: one rod from the tube to the base's pairing edge (N1 of a purine, N3 of a pyrimidine).
- **sticks**: the sugar and base atoms as sticks beside the tube (the look before version 9 of the scene format);
  **tube only**: no bases.

The colour is the model's (its colour scheme, e.g. by chain) or **by base**: A red, C yellow, G green, U cyan and T blue,
listed in the colour key. A modified base takes its parent's colour by its atoms (pseudouridine as U, 7-methylguanosine
as G). `nucleotides` with a part of a model (`nucleotides /A:1-20 ladder`) adds a layer over the model's own setting;
`thickness` sets a slab's thickness (0.2 - 3 Å). A residue in focus, or one drawn in atoms, sticks or spheres, keeps
that representation. The same shapes are drawn in the dashboard's model viewer and in Exemplar, and are path traced as
part of the scene. Scenes saved before this version keep the look they were saved with (the sticks, or the
Illustrative preset's rungs).

On a 70S ribosome (PDB 7K00: 149,338 atoms, 4,543 nucleotides; RTX 5080 through ANGLE / D3D12) the slabs are made in
about 130 ms, against 920 ms for the cartoon, and the view turns at the display's 60 frames per second (median frame
18 ms).

## Graphics

A preset is a complete look; every setting of both renderers can be changed over it, and every setting is saved with
the scene. Settings of the screen and the lights change the picture as they are moved; while the path tracer refines
the view, changes that only its screen pass reads (exposure, contrast, saturation, tone, outlines, denoiser, samples)
keep the samples already traced. A setting changed by hand is marked (●) and goes back to the preset's value with a
click on the mark, or all together with *Reset to preset*. Undo takes back each change.

The side panels can be widened by dragging their inner edges (a double-click on the edge restores the page's width).
The settings' names take a share of the panel's width: in a narrow panel a long name wraps onto a second line, in a
wide one it stands on one line; names are not cut off. Every colour field opens the browser's colour picker. A colour
whose setting is off (the background gradient, the cloud and speck colours, a fog's own colour, a light coloured by
its temperature) is shown dimmed; choosing a colour there turns the setting on with that colour.

- **Look**: the preset, in three groups. Drawn at once: Crisp (default; a new scene's look: pastel chain colours,
  occlusion from 64 directions, a key light with a light shadow and thin outlines in each surface's own darker colour;
  chosen over the Studio's bright chain colours, Tol muted and Okabe-Ito on five test scenes - a map with its model,
  a membrane protein, a protease with its ligand, a nucleosome and a map alone - as the instant look closest to the
  path-traced Matte preset, at the same drawing cost; a saved scene keeps the values stored in it), Soft with outlines (ambient
  occlusion, a soft key light and dark outlines on the page's background), Flat colours, black outlines (no shading:
  an illustration) and Illustrative (matte, rounded forms - the model's occlusion at full strength and a key light from
  the upper left, no cast shadows - with thin outlines in each object's own darker tone, thicker oval ribbons, the
  illustrative pastel chains with every atom in its residue's colour, nucleic acids in rose and lilac with each base as
  one rung (a ladder), glycans as SNFG symbols, and a light depth fog over the back third of the scene into a
  near-white gradient). Path traced: Matte, Publication: even light, thin outlines, Satin on grey, Dark background,
  Glossy, Backlit haze and cloud (decorative: covers and talks, not data figures), Cellular (placed molecules as an
  illustration: flat colours, soft occlusion and a soft key light, outlines in each molecule's own darker colour) and
  Manuscript, path traced. Then the dashboard viewer's looks (Fast: one light, Soft occlusion, Manuscript: soft,
  outlines on white, Path traced: studio lights, Model building (dark), Coot, Coot, by chain). Renamed presets keep
  their earlier names as aliases in saved scenes, view specs and commands: studio (now soft_outline), cartoon
  (flat_outline), soft_studio (satin_grey) and figure (manuscript_traced); likewise the light rig classic (key_dome),
  the finish classic (soft_satin), the model look classic (dim_rim), the cartoon look classic (flat_band) and the chain
  colours classic (named). In a browser drawing with a software renderer (SwiftShader, llvmpipe: no GPU), the
  interactive quality Ultra of Crisp and the other looks is drawn as Auto (12 occlusion cones instead of 24, no
  supersampling), and a path-traced look is traced only for exports: the view itself is drawn by the interactive
  renderer, and the Graphics panel reads *traced on export: no GPU* (one sample takes several seconds there, and every
  change of the view or a setting would start the trace again). A map shown together with a model is the slowest case
  there: with SwiftShader, a whole frame of a 37,000-atom model in its map at 800 x 709 pixels takes 8 to 14 s, nearly
  all of it in the pass that draws the map against the model's depth.
- **Lighting**: five lighting presets (Soft key light, Three-point, Top light, Dramatic rim, Flat for figures), the key
  light's direction on a dome seen from above (drag the dot; the centre is straight above the scene, the bottom edge
  toward the viewer; *from the viewer* puts it at the camera) or as angles, the interactive renderer's light (simple,
  soft with ambient occlusion, full with shadows), the key and ambient light strengths and the highlights; for the path
  tracer the light rig (key, fill and rim; overcast; sun; one key light and a sky dome), the fill and rim lights relative to the key,
  the light size (soft or hard shadows) and the environment light. The lights stay fixed to the camera, and both
  renderers use the same key light direction.
- **Material**: how the interactive renderer shades models (flat, matte, soft, standard, full) and their light
  balance; the path tracer's finish (matte, satin, glossy), roughness and reflectivity. A model or map can have its own
  finish (its settings on the left).
- **Ambient occlusion & shadows**: occlusion on or off, its strength and reach, the key light's shadows and their
  softness; the path tracer's occlusion reach (Å) and strength.
- **Outlines**: on or off, width, the depth step that makes an edge, colour.
- **Camera**: perspective or orthographic projection, field of view, depth of field (focus depth and range), *Focus
  at a click* (the lens's focus on the point clicked: on the residue drawn under the pointer, nothing where nothing is
  drawn; `graphics focusA`), blur.
- **Atmosphere**: the models' depth cue and a fog over the picture with its start.
- **Colour**: the background, the colour of maps, the chain colour scheme (see Chain colours), exposure, contrast,
  saturation and the tone curve of the path tracer (filmic keeps bright colours from clipping; soft highlights rolls the
  highlights off toward white; neutral clips at white; exponential follows a plain exponential curve).
- **Effects**: the path tracer's environment light (a neutral dome, studio - bright above, dark below -, sunset, cool, overcast or dark)
  and its strength; a floor under the scene (a shadow catcher keeps the background and adds the scene's shadow and
  contact shading; a floor is a pale surface), at a height below the centre in units of the scene's radius; bloom (a
  glow about the brightest parts, both renderers, added as light: never past white, so it shows on dark backgrounds
  and fades on light ones; on a transparent image it raises the alpha with it, so the glow keeps its colour where the
  picture is placed). Bloom takes the light above a soft threshold (about 73 % of white) in linear values - with path
  tracing, the radiance before the tone curve, so a glowing speck brighter than white glows more than a white surface -
  and spreads it over a chain of half-size images (Jimenez 2014, the method of *Call of Duty: Advanced Warfare*):
  the glow falls off smoothly from every bright point, with no ring or blocks, and spreads the light without adding to
  it. Its size is set in screen pixels of the view, so an export or a movie frame at any size, and any display pixel
  ratio, shows the glow of the view. And a background gradient from a chosen colour at the bottom to
  the background colour at the top. Each is off unless set.
- **Volumetric** (shown while path tracing is on): the map's density as a scattering cloud and a haze with light
  shafts, both drawn only by the path tracer and off unless set. The *density cloud* shows the density between two
  levels, given as fractions of the contour level (from 0.4 to 1 by default: the weaker density about the surface), as a
  cloud about the surface or as the cloud alone without it; its density is the optical depth of 10 Å of density at the
  top of that range; its colour is the map's own (or the map's colouring, such as local resolution) unless one is
  chosen; its anisotropy sets how it scatters light (above 0 it glows when lit from behind). *Light shafts* fill a slab
  about the scene with a thin haze lit by the lights, so that the scene's shadows in it show as shafts; the haze fades out
  sideways away from the particle, so the background keeps its colour toward the picture's edges, and it dims the light
  that passes through it. Its density is the optical depth across the particle at the centre. The shafts are clearest
  with the sun light rig, a small light (0.015) and the key light just behind the particle, about 10° from the line of
  view, with a forward-scattering haze (anisotropy 0.8): its glow then lies behind the particle, whose shadow cuts dark
  lanes through it. The *Backlit haze and cloud (decorative)* preset combines both. A 1000 x 1000 picture of a 256³ map with both
  media needs about 256 - 512 samples (128 with the denoiser for a preview). *Specks* are tiny particles
  floating about the scene, like dust in a light beam: a share of them glow (*speck glow*: 0 none, 1 all), the others
  reflect the lights through a forward-scattering phase function, so they sparkle when lit from behind and are dark in
  the scene's shadow. Their number is set by *speck amount* (1 is about 3000 in the region), their mean diameter by
  *speck size*, in pixels of the view (the same on screen at any depth and in either projection; an export keeps the
  view's proportions) or in Å (nearer specks look larger), each between 0.5 and 1.5 times it and of varying brightness.
  Each is a soft glow: brightest at its centre, at half its peak at the size's radius and fading to nothing at twice
  it, so it covers about as much of the view as a sharp disc of that size would. Specks too large for their spacing
  (large sizes at high amounts) are spread more thinly rather than cut down in size. They float in the haze's
  layer across the view, fading sideways as the haze does (whether the haze is on or not), or in a shell of 0.7 - 1.2 box
  radii about the centre; they are fixed to the camera, so the molecule turns behind them. Their colour is the light's
  unless one is chosen (glowing specks take the haze's colour, reflecting ones are white); *speck brightness* scales
  the glow; a *seed* gives another arrangement, and the same seed the same specks. With depth of field, specks out of
  focus become soft discs. The glowing specks light the scene (*speck light*, `graphics specks light x`): what they cast
  is their glow times this factor, so *speck brightness* scales both what the camera sees and what they cast; 1 is as
  much light as specks that bright would cast (little: they are small), 20 the default, 0 none. The specks within about
  one grid cell of a surface point are sampled directly, with a shadow ray, so a speck close to the molecule lights a
  spot of it; the many specks farther away add their mean glow along each bounce ray (the two parts blend smoothly with
  distance, so the light shows no steps at the grid's cells), which keeps the picture
  free of the bright single pixels that rays meeting a speck now and then would leave. The reflecting specks light
  nothing, and no speck casts a shadow. A scene saved before this setting (version 13 or older) keeps its look: its
  specks cast no light. With glow 1, brightness 4, amount 1 and speck light 20 the molecule is lit
  clearly; with the defaults (glow 0.5, brightness 1) the lift is slight.
  These effects are decorative; data figures should not use them. The interactive renderer draws none of them.
- **Path tracing**: on or off for the view (it refines while the view rests), the quality (samples, bounces,
  denoising), samples, denoiser, bounces, stratified sampling and the interactive renderer's detail.

The lighting presets, the key light dome and the fill and rim controls are also in the *Advanced lighting* and *Ray
tracing* sections of the dashboard's map and model viewer.

**Scene lights.** The *Scene lights* list starts with the key, fill and rim lights the lighting presets set (each can
be switched off or made stronger), followed by the scene's own lights, at most eight: a sun (a direction, as the key's,
and a disc whose size softens its shadows), a point light (a ball of a given radius), a spot (its cone and the softness
of its edge) or an area light (a rectangle or a disc of a given size). Each has a colour or a colour temperature
(1000 - 12000 K), an intensity (1 = as bright where it points as the default key light; a point, spot or area light
falls off with the square of the distance from what it lights), a name, and can be switched off, duplicated or
removed. *Add* puts a point, spot or area light in front of the view's centre; *Add at click* puts it 30 Å off the
surface clicked along the surface's normal, facing it (nearer when it would otherwise leave the view); *Place at
click* moves the selected light there. The lights' handles are drawn over the view (never into pictures) and a handle
can be dragged: a point, spot or area light moves across the screen at its depth, a sun's handle turns its direction.
Path tracing draws these lights with their shadows; the interactive renderer shows their handles and lights the scene
with the key light alone (the panel says so). A change to a light starts the path tracer's samples again.

**Fog.** Both renderers draw the fog in the screen pass from each pixel's depth, so a path-traced picture fades
exactly as the interactive one and the fog adds no noise. *Depth fog* starts and is complete at depths given as a
share of the drawn scene's radius about the centre of rotation (negative toward the viewer) or in Å, with a density,
a falloff (linear, smooth or exponential) and the background's colour or one of its own. *Focus fog* keeps a site
sharp and fades its surroundings with the distance from it: the site is the current selection or a point clicked,
within a radius, over a softness, with a strength, and the fade goes to the background, to grey (desaturated and
lightened) or to transparency (in an image with a transparent background); with an interface chosen, *on the
interface* makes its residues the site (`fog focus interface`).

**Clip planes.** The same group holds the clipping: a front and a back plane of the view, or a section. *Front*
removes what lies in front of its plane and *Back* what lies behind its plane; each has its own on/off box, a slider
and a number, and each sits at its own distance from the centre of rotation along the line of view, in Å, negative
toward the viewer (`clip front -8`, `clip back 25`, `clip front off`; `near` and `far` are the same words). The planes
move with the view: they stay at their depths as the view turns, so a turn shows other atoms between them. The sliders
span the drawn atoms' depth along the view and 10 Å past it; while a slider moves, a small gauge in the corner of the
view shows the line of view from the eye (left) to behind (right), the atoms' depth along it in grey, the centre of
rotation, the two planes and what they keep. In the view, Shift + wheel moves the front plane and Ctrl + Shift + wheel
(or Alt + Shift + wheel) the back one, 1 Å a wheel notch, the wheel turned toward you moving the plane away from you; a
plane that is off starts at the near (front) or far (back) side of the drawn atoms. The wheel alone still zooms.
*around the selection* and *around the interface* put the two planes at the residues' extent along the view, 2 or 3 Å
outside it (`clip around sel pad 2`, `clip around interface pad 3`). A slab is both planes at once, given by its
thickness and its middle (`clip slab thickness 16 depth 0` puts the planes at -8 and 8 Å); a scene saved with a slab
opens as its two planes and draws exactly as before. A section (`clip section thickness 4 depth 0`) shows the map's
plane in greys with the model cut on it. Every control runs its command: a slider or a burst of the wheel is logged as
one `clip front d` or `clip back d` when it stops, and one Undo takes it back. Clipped atoms are not drawn, picked,
labelled or path traced; maps (solid, transparent and mesh) and molecular surfaces are cut by the same planes.

**One setting, one place.** The view, the lens's focus, the fogs, the clipping and the fade of the rest of a scene each
have one setting, which the Graphics panel (the fade: the Colours panel) shows and changes. The Interfaces panel's
controls are recipes of these settings' own commands, with values taken from the interface: *Edge-on* is `view camera
...` (the camera as one line) and `export fit false`; *Focus* is that view, `clip front -T/2 back T/2` (T: twice
the interface's reach plus 8 Å), `fog focus center x,y,z radius r softness s strength 0.8 fade background` and, with
depth of field on, `graphics focusA 0`; its slab is `view center x,y,z` (its centre) and `clip front ... back ...`; its
*Fit* is `clip around interface pad 3`; its fog is `fog
focus center ...`; its depth fog is `view center` and `fog depth unit A ...`; the faded or greyed rest is `fade interface
amount 0.62 to background` or `fade interface amount 1 to desaturate` (interface: the chosen interface's residues, a
selection like any other). The command log shows each command under the panel's (`→ clip front -16 back 16`),
one Undo takes the whole step back, and the commands typed again give the same scene. Scenes saved before keep their
look: an interface's faded or greyed rest opens as that fade.

**Clipping.** The clip planes (`clip front`, `clip back`, a slab: the Graphics panel's Fog and clipping group, the
Interfaces panel's clip), the near plane of a residue in focus and a map cut open (`volume #N cut cut`) are path traced as they are drawn interactively. What the planes cut away is removed from
the scene for every ray of the path tracer, so it neither casts shadows on what is kept nor reflects light onto it; the
map's density drawn as a cloud is cut in the same way. Cut faces are closed: a solid map or molecular surface shows its
section at the plane in its own colours (a chain's colour on a molecular surface), sticks show flat ends and a cut
cartoon shows its cross-section, in the interactive picture and in the path-traced one alike. The interactive picture's
occlusion and key-light shadows leave out what the planes remove, as the path tracer does. Only the front plane
opens cut faces (behind the back plane nothing is seen from the front). The floor and the haze are
not clipped, and a transparent or mesh surface is left open at the cut. A section (`clip section`) and the side-by-side
view still use the interactive renderer. On a GeForce RTX 5080, a 1600 x 1100 px export of the antibody-antigen
interface of PDB 1N8Z (cartoon with the interface residues in sticks, a 16 Å slab) took 5.8 - 6.4 s at 256 samples,
against 7.6 - 8.8 s for the whole scene; the cryo-EM map EMD-7770 cut open at its centre took 1.7 s.

## Selecting, labels and interfaces

Clicking a residue in the view selects it, Shift-click adds residues, Ctrl-click (Cmd-click on a Mac) adds or
removes one, a double-click selects the residue's whole chain, and a click on empty space or Esc clears the selection.
Ctrl-drag selects the drawn residues inside a box and Alt-drag inside a freehand outline (lasso); with Shift held as
well, either adds to the selection. A residue counts as inside when its C-alpha (or, without one, its first atom) is.
The Sequence button in the view's toolbar shows the sequence of each protein and nucleic-acid chain under the view, helices and
strands marked by a coloured underline; a click or a drag along a row selects residues, and a chain's name selects
the chain. The status line at the bottom of the view names what is selected, and the Selection panel counts its
residues, atoms and chains. The panel grows or shrinks the selection by one residue along each chain, extends it to
whole chains or to every chain of the same entity, inverts it, and selects by a value (B-factor, Q-score, CC,
hydrophobicity or charge, above or below a threshold). A selection can be saved under a name; the names are kept with
the scene (`selections`) and selected again from the panel or with `select NAME`. The Selection panel selects by kind (protein, nucleic
acid, ligands, ions, waters, glycans, glycosylation sites - protein residues bonded to a sugar, N- or O-linked - and
peptides - protein chains shorter than 30 residues) or the residues near the selection, and draws the selection as
cartoon, sticks, ball and stick, spheres, molecular surface or glycan symbols (each over the others: see below), hides
its atoms, its cartoon or all of it, colours it, centres the view
on it, labels it, or shows the visible map only near it. A selection can also be typed: a chain (A), a range
(A:30-40), a residue (A:161), a residue name in a chain (A:ATP), the kinds above, all, or `within 5 of A:ATP`,
separated by commas; #2/ before an item restricts it to model #2. *One click* gives common looks: glycans as symbols,
glycans as a surface, symbols inside a transparent glycan surface, peptides in red, ligands as sticks by element and
the interface residues as sticks. The Labels panel adds labels and distances (typed, or by clicking residues and
atoms), and the Interfaces panel lists the interfaces of a model as the Interfaces job computes them (found when the
panel is first opened; *Find interfaces* finds them again, for instance with chains joined).

**Interface figures.** In the Interfaces panel, *Labels* names the chosen interface's residues in one of five forms
(Arg256, R256, B 256 ARG, Arg256 (B) or B:R256): the residues with a hydrogen bond, salt bridge or disulfide across
the interface, all its residues, or those that bury at least a given area; on both sides or one; optionally with each
bonded atom's name (NZ, OD1). A label takes its residue's colour as drawn, a colour per side, or one colour; its size,
bold type and a background box are set for all labels and for each one. Labels are placed off their atoms where they
cover no other label, bond or atom, further out when the space is taken, with a line back to the atom when they sit
away from it. A click on a label in the view, or on its text in the residue table, edits the text in place; a drag
moves it (its offset from the atom is kept with the scene); the table's box hides or shows one label, and *Reset
labels* returns every text, place and style to the one made. With labels on, the interface's bonds and their lengths
are drawn on the same layer, and an export draws all of them at the picture's resolution, interactive or path traced.
**Showing an antibody-antigen interface.** A binding interface is usually buried between the two partners, so the
atoms in front of it and behind it have to go. Choose the interface (Interfaces panel, or `interface show H+L A`),
then *Edge-on* (`interface view edge`) to look along the interface plane with the antibody on one side and the antigen
on the other. *Fit* under View (`clip around interface pad 3`) puts the front clip plane just in front of the
interface residues and the back plane just behind them, so everything else along the line of view is cut away; the
Graphics panel's Front and Back sliders (or Shift + wheel and Ctrl + Shift + wheel in the view) then move each plane by
itself, for example the front plane a few Å deeper to open the paratope's side chains (`clip front -4`) while the
epitope's back stays whole. *Focus fog* on the interface (`fog focus interface`, or the Interfaces panel's Fog) keeps
the interface residues sharp and fades what the planes leave of the surroundings; labels (`interface label on`) are
hidden with the atoms the planes remove. A turn of the view keeps the planes at their depths, so after turning, *Fit*
again (or `clip around interface pad 3`) puts them back about the interface. The planes, the fog and the labels are
saved with the scene and drawn the same in exports, path traced or not.

The panel's View part turns the view so the interface is seen edge-on (its long side along the picture's: the two sides above and below in a landscape picture, left and right in a portrait one) or face-on, centred
and framed for the export's shape; cuts a slab of a given thickness through the interface's centre (front and back
clip planes; with the face-on view, a slab about the interface plane), or fits the two planes to the interface
residues' extent (*Fit*); puts focus fog about it (the scene's fog settings, centred on the interface)
or depth fog behind it; draws the rest of the model faded, greyed, hidden or as cartoon; and gives each side one
colour. Every control runs an `interface` command, shown in the command log with the Graphics settings' commands it
runs (One setting, one place, under Graphics): the Graphics panel then shows the slab, the fog and the focus it set.
A click in the interface list, the bond table or the residue table centres the view by a command too (`view
interface`, `view center x,y,z`, `view /B:256`).

**Roving detail.** With Atoms near the centre (Selection panel, or `roving on`), the residues with an atom within a
radius (3 - 20 Å, 8 Å by default) of the centre of rotation show their atoms in sticks, ball and stick or spheres over
the scene's own styles (on the cartoon: their side chains), and the set follows the view: it is made again when the centre has moved 0.5 Å (at most ten times
a second), so centring on a residue (middle click, Centre, `view /A:30`) shows its surroundings in atoms. Residues
already drawn in atoms, hidden models and waters keep their own style. With The map only near the centre, a map drawn
with the model is shown only within the same radius. On a model of 16,931 atoms one update takes 2 ms (median; 5 ms at
most) in a browser with a software renderer. The setting is kept with the scene (`roving`).

**Model looks.** The Graphics panel's *model look* is bright, classic, Coot (Coot's colours: flat shading, thin bonds,
yellow carbons and a black background; Emsley et al. 2010) or Coot, by chain (the same with carbons in each chain's
colour).

**Cartoon, atoms and surface.** As in UCSF ChimeraX (Pettersen et al. 2021), each residue has three displays that are shown or hidden
independently of one another: its cartoon, its atoms (as sticks, ball and stick or spheres) and its molecular surface.
A protein can therefore be drawn as a cartoon with the side chains of a binding site as sticks and a transparent
surface over one chain, all at once. Where a residue's atoms are shown on a drawn cartoon, the cartoon stays continuous
and the residue's backbone is left to it: the side chain is drawn from
the C-alpha (proline also with its N, which closes the ring; glycine shows nothing), and the C-alpha is joined to the
cartoon's centre line by a stick where the cartoon runs off the atom (smoothed strands, helices drawn as tubes).
Nucleotides leave their phosphate backbone to the tube. A residue whose cartoon is hidden shows its whole backbone in
its atom style, and the cartoon is closed with a flat cap where it ends. Carbons take the residue's cartoon colour,
other atoms their element's colour. Scenes saved before this model (before version 12), in which a style given to
residues replaced their piece of the cartoon, are drawn as they were: their layers are read with the cartoon hidden on
those residues.

**The selection** is marked by a green outline around the selected residues (and their piece of the cartoon); their
colours do not change. Exported pictures carry no outline.

**Layers.** Each style, display or colour given to a selection is a layer of the scene; the panel lists them in order,
and where layers overlap the later one wins (▲ ▼ move a layer). A layer can be named, and a surface layer has its own
transparency. A surface layer draws the molecular surface of the selected residues only (the model's surface where it
is nearer to them than to other atoms), in their colours. The Selection panel's buttons run commands, so the command
log shows each one: *Cartoon* (`show sel cartoons`), *Sticks*, *Ball and stick*, *Spheres* (`style sel stick` ...),
*Surface*, *Hide atoms*, *Hide cartoon* and *Hide all*.

**Glycans.** Sugars can be drawn as their symbols of the Symbol Nomenclature for Glycans (SNFG; Varki et al. 2015,
updated by Neelamegham et al. 2019) in three dimensions (3D-SNFG; Thieker et al. 2016): each sugar residue becomes a
solid at the centre of its ring, turned with the ring and sized to it - a sphere for a hexose (Glc blue, Man green,
Gal yellow ...), a cube for an N-acetylhexosamine (GlcNAc blue, GalNAc yellow), a cube half white for a hexosamine, a
diamond half white for a uronic acid, a cone for a deoxyhexose (Fuc red), a flat box for a dideoxyhexose, a star for
a pentose (Xyl orange), a diamond for a sialic acid (Neu5Ac purple, Neu5Gc light blue), a hexagonal prism for the
unassigned class (Kdo, MurNAc) and a pentagonal one for ketoses (Fru) - in the SNFG colours. Sugars are recognised by
their PDB chemical component codes (about 70, both anomers). *SNFG symbols* draws the symbols linked by sticks
(sugar to sugar, and to the protein at the glycosylation site); *Symbols + sticks* keeps the sugars' sticks with
smaller symbols in their rings; a transparent surface layer over the glycans shows the symbols inside it. The colour
key lists the sugar types present. The path tracer draws the symbols and the surfaces as the interactive view does.

## Annotations and measurements

Shapes and measurements can be added to a scene: markers, dots, arrows, pointers, axes, planes and centroids, and
distances, angles and dihedrals between them. Each is defined by what it is attached to - an atom, the centre of a
residue or selection, another annotation, or a point given in Å in the models' coordinates - and not by a fixed
position, so it is computed again whenever the scene is drawn and follows the models when they change. Each has an
identifier (axis1, plane1, c1 ... or a name given with `name`) by which other annotations and measurements refer to it.
They are kept with the scene (`annotations`, scene version 8) and undone like any other change.

- **Marker**: a sphere at an atom, at the centre of a residue or selection, at another annotation or at a point, with a
  radius (1.5 Å by default) and a colour.
- **Dots**: spheres of one radius (0.8 Å) at many places: the C-alpha atom of each selected residue (for residues
  without one, its centre: glycans, ions and ligands), the centre of each residue, or every atom; for example the glycosylation sites
  (`dots glycosites`).
- **Arrow**: from one place to another, with a shaft radius (0.4 Å) and a head length (2 Å, or five shaft radii if
  larger); a text given with it is written at its tail. A **pointer** is a label with an arrow to an atom or the centre
  of a selection, at a given distance (12 Å) outward from the centre of the scene's C-alpha atoms.
- **Axis**: the principal axis of a selection: the line through the centre of its C-alpha atoms (or of all its atoms)
  along the eigenvector of the largest eigenvalue of their covariance matrix, the least-squares line through them, as
  the `define axis` command of UCSF ChimeraX (Pettersen et al. 2021) computes it without mass weighting. It is drawn over the extent of the atoms along it, 2
  Å longer at each end by default, as a rod or an arrow. The eigenvector has no sign of its own; the axis points from the
  first half of the atoms (in the order of the chains and residues: N- to C-terminal) toward the second, toward a place
  given with `toward`, or the other way with `reverse`. An antibody's approach can thus be drawn as the axis of its
  heavy and light chains pointing toward the antigen.
- **Plane**: the least-squares plane of a selection's atoms (the normal is the eigenvector of the smallest eigenvalue),
  drawn as a disc 0.5 Å thick whose radius reaches the farthest atom within the plane plus 1.5 Å, or a radius given.
- **Centroid**: the centre (unweighted mean) of a selection's atoms, drawn as a small sphere, to measure from.

The shapes are drawn by both renderers as the models are: lit, shaded, outlined and path traced with the scene. They are
opaque (a transparency of their own is not available).

Measurements are drawn over the picture as dashed lines with their values, and an arc for angles:

| Measurement | Between | Value |
|---|---|---|
| distance | two places (atoms, centres, markers) | their distance |
| | a place and an axis, or a place and a plane | the perpendicular distance |
| | two axes | their closest approach (the distance between the two lines) |
| | a plane and an axis or plane | the distance of the axis' or plane's centre from the plane |
| angle | three places | the angle at the second, 0 - 180° |
| | two axes | the angle between their directions, 0 - 180°, with the closest approach of the two lines |
| | an axis and a plane | the angle between the line and the plane, 0 - 90° |
| | two planes | the angle between their normals, 0 - 180° |
| dihedral | four places | the dihedral about the second and third, -180 to 180° (IUPAC sign convention) |

The angle between two axes depends on the directions the axes are given; an axis' direction is set as described above.
As an example, for PDB 1N8Z (the trastuzumab Fab, chains A and B, bound to the HER2 extracellular domain, chain C), the
axis of the C-alpha atoms of chains A and B pointed toward chain C and the axis of chain C (N- to C-terminal) are at 74.8° and pass within
2.3 Å of each other; the centres of the Fab and of chain C are 61.4 Å apart.

The Labels panel lists the shapes (shown or hidden, colour, size, removal) and the measurements with their values, and
writes the measurements as CSV (identifier, kind, what is measured, value, unit and, for two axes, their closest
approach in Å). Its buttons make an axis, a plane, a centre, a marker or dots of the current selection. Exported images
carry the shapes, lines and values; *Fit the models to the picture* keeps them in the frame.

Distances, angles and dihedrals can also be measured by clicking atoms in the Labels panel: *Measure on click* takes
two atoms (`distance`), *Angle* three (the angle at the second; `measure angle`) and *Dihedral* four (`measure
dihedral`). The command each makes is written to the log, so the same measurement can be typed again or saved with a
scene.

## Hydrogen bonds, contacts and surface areas

The Analysis panel and the commands `hbonds`, `contacts`, `clashes` and `measure sasa | buried | volume` analyse any
part of the scene: within one selection, between two selections, or one selection against everything else (`to rest`).
Each analysis is kept with the scene as a recipe (the selections and options, `analysis` in the scene file), is
computed again whenever the scene is drawn, and is listed in the panel with its result; a row of a result's table
centres the view on that pair or residue (the command `view center` or `view` is logged), and each result is written
as CSV. Selections are residues (atom names in a specification are not used); hidden models are left out.

- **Hydrogen bonds and salt bridges** (`hbonds`) use the Interfaces panel's rules, which reproduce PISA (Krissinel and
  Henrick 2007): a donor and an acceptor heavy atom at most 3.89 Å apart, every covalently bonded neighbour of either
  at 90° or more from the other, neither coordinating a metal, each donor and acceptor used at most as often as its
  hydrogens and lone pairs allow (closest pairs first); salt bridges are Arg, Lys or His nitrogens within 4.0 Å of Asp or
  Glu oxygens. Waters take part (their oxygen donates and accepts); `waters false` leaves them out. For the same two
  molecules the pairs are exactly those of the Interfaces panel (every interface of PDB 1BRS and 4HHB, 6 and 13); a
  chain's selection (`/E`) also holds the chain's ligands and waters, which the Interfaces panel treats apart. They are drawn as dashed lines (salt bridges in
  orange), the residues at their ends in atoms over the cartoon; `distance` writes each length and `labels` the residue
  names.
- **Contacts and clashes** (`contacts`, `clashes`) follow the definition of UCSF ChimeraX (Pettersen et al. 2021): the
  overlap of two atoms is r1 + r2 − d, less 0.4 Å for a pair that could form a hydrogen bond; a clash is an overlap of at
  least 0.6 Å, a contact at least −0.4 Å (both changed with `overlap` and `allowance`); pairs within one residue or
  four or fewer covalent bonds apart are not counted. The radii are the united-atom radii of the surface calculations
  (Chothia 1976; carbon 1.76 or 1.87 Å, nitrogen 1.65 Å, oxygen 1.40 Å, sulfur 1.85 Å), since models carry no
  hydrogens. They are drawn as solid lines.
- **Solvent-accessible surface area** (`measure sasa`) is the area of the selection's atoms on their own (atoms not
  selected neither cover nor count), by the Shrake and Rupley (1973) method with 480 points per atom and a probe of
  1.4 Å, with the same radii; waters are left out. `sum` reports the area of a part of the selection within its
  surface. The panel gives the total, its apolar part (carbon and sulfur) and the areas per residue and chain.
- **Buried surface area** (`measure buried /A /B`) is (SASA1 + SASA2 − SASA12) / 2, the interface area of PISA; for two
  chains it equals the Interfaces panel's area. The panel also gives the area each side buries.
- **Volume** (`measure volume`) is computed on a grid of 0.2 Å (coarser for large selections): the van der Waals
  volume (the union of the atoms' spheres) and the solvent-excluded volume (inside the surface left by a probe of 1.4 Å
  rolled over the atoms; a cavity the probe fits in counts as solvent).

Checks against independent programs (PDB 1CRN, 1BRS and 4HHB, waters left out of
areas): the SASA agrees with FreeSASA's Lee-Richards calculation on the same atoms and radii within 0.13 % (1CRN
2,989.7 against 2,989.6 Å², 1BRS 26,890.9 against 26,889.8 Å², 4HHB 24,219.1 against 24,188.4 Å²), per residue with a
correlation above 0.9998; with Biopython's Shrake-Rupley and its van der Waals radii within 0.5 %. Given UCSF
ChimeraX 1.11's own radii, the clashes found are ChimeraX's (1BRS 14 of 14, 4HHB 5 of 5) and the contacts nearly so
(1BRS 4,808 of 4,810, the difference two histidine nitrogens ChimeraX does not count as acceptors); with the radii
above the counts differ by the radii alone (1BRS: 12 clashes against ChimeraX's 14). ChimeraX's `hbonds` uses other
criteria, so its hydrogen bonds overlap Celeris's only in part (1BRS: 1,539 by ChimeraX, 1,798 by PISA's rules, 1,399 in
both). The solvent-excluded volume with ChimeraX's radii is within 2 % of the volume ChimeraX encloses with its
molecular surface for 1CRN and 1BRS (4,874 and 73,523 against 4,964 and 74,559 Å³) and 3.3 % above it for 4HHB.

## Sequence viewer

*Sequence* (or `sequence on`) shows each chain's sequence under the view. `sequence align` turns it into an alignment
viewer: the protein and nucleic acid chains of the models named (`sequence align #1 #2`, or `#1/A #2/A`: a chain named with its model is taken from
that model alone; all models without a specification) are grouped into blocks of one entity each - a chain joins a block when at least 30 % of the
shorter sequence is identical in a global alignment and that is at least 12 points above the same chain with its
residues shuffled - and the chains of a block are aligned to its first by the Needleman and Wunsch (1970) method
(BLOSUM62, no penalty for end gaps) and merged on it, a residue inserted in one chain getting a column of its own.
With `by structure`, a model's residues are placed by the residue pairs of the superposition the Compare panel computes
(pairs that would run backwards are dropped), so a column holds residues that lie on each other.

`sequence open NAME` shows an alignment kept in the project (one added in a model's colour settings, or a file of the
project: FASTA, A3M, Stockholm or Clustal) with each model chain placed on the row it matches best (the first 500 rows
are compared; at least 30 % of the shorter sequence identical); `sequence fetch PF00406` saves a Pfam family's seed
alignment from InterPro (Mistry et al. 2021; Paysan-Lafosse et al. 2023) into the project and shows it. The first 200
sequences are drawn. Under each block two bars show per column the conservation (one minus the entropy of the weighted
residue frequencies, as the conservation colouring) and the identity (the share of sequences with the column's most
common residue). The pointer on a column marks its residues in the view and shows the residue, the conservation and
the identity; a click or drag on a model's row selects those residues, on the ruler or the bars the residues of every
model row; Shift adds and Ctrl / Cmd toggles. A selection made in the view or with a command marks its cells and
brings its first column into view. `sequence close` shows the plain sequences again.

## Roving detail

`roving on` draws the residues near the centre of rotation in atoms while the view moves. The roving detail (Selection
panel, *Roving detail*, or `roving detail on [radius 8] [interactions hbonds,saltbridges,contacts] [fade true]`) adds
their interactions: a middle click on a residue centres the view on it (logged as
`roving detail at /A:45`) and the residues within the radius are drawn in atoms over the cartoon with their hydrogen
bonds, salt bridges and disulfides (the rules above; contacts on request) presented as the Interfaces panel presents a
chosen interface: the same dashed lines, colours and widths with their lengths in Å, the residues taking part labelled in
the interface label forms (Arg256 by default; `roving detail label style R256`, `B 256 ARG`, `Arg256 (B)`, `B:R256`;
`labels all` labels every residue shown, `labels off` none), the bonded atoms' names at the bonds' ends (NZ, OD1; `atoms
false` leaves them out) and the lengths (`lengths false`), all in the interface labels' overlap-free layout and at print
size in exports. The Selection panel lists the site's bonds as the Interfaces panel lists an interface's (kind, the two
atoms, the length; a row centres the view on it, logged as `view center`) and follows the site; as the centre moves (a drag with the middle button, or a command) the set follows
within a quarter of a second, and with `fade true` the rest of the scene is faded toward the background. It is a view of
the page, not a change of the scene: undo, saved scenes and the scene file do not hold it, and Esc (or `roving detail
off`) returns the scene exactly as it was. `roving detail keep` writes the residues shown and their bonds into the scene
as an analysis (`hbonds` with its lengths, label form and atom names as shown), which is saved and undone like any other
change. The analyses' own bonds are drawn the same way: `hbonds /A to /B labels style R256 atoms true`.

## Ligand sites

`ligand site` (or, in the Selection panel, a ligand chosen under *Ligand site* and *Show the ligand site*; a ligand
selected in the view or the sequence is the one chosen there) draws the
binding site of a ligand for a figure: the ligand as ball and stick; the residues with any atom within 5 Å of any of
its atoms (`within d`, 1 - 15 Å) as sticks over the cartoon (their side chains; a residue whose backbone takes part in
a hydrogen bond or contact with the ligand also shows its backbone); the ligand's hydrogen bonds and salt bridges with
their lengths and its other contacts as lines (the Analysis panel's `hbonds` and `contacts`, waters left out of the
contacts), the residues in contact labelled in the interface label form (Arg256); the rest of the scene as cartoon
(atoms hidden) faded toward the background; the view centred on the site (the mean position of its atoms: the
ligand's and those of the residues within the distance) and framed on it, with front and back clip planes 2 Å outside
the site's extent along the view (`clip around`: the planes then move with the view, so a turn keeps the slab's
thickness, not its fit); and, with a map shown, the map only within the distance of the ligand. A ligand is a residue that is neither part of a
protein or nucleic-acid chain nor an ion or a water; sugars count with `glycans true`. Without a specification the
scene's only ligand is chosen, or with several its largest, and the reply names the others with the command for each
(`ligand site /A:355`); a specification may name several ligands (`ligand site :NAG glycans true`), and
`ligand site list` lists them with their atom counts.

`surface hydrophobicity` or `surface coulombic` adds the molecular surface of the pocket residues (the ligand left
out), 55 % see-through, coloured by hydrophobicity (Kyte and Doolittle 1982) or by the Coulombic potential of the
models' atoms as the model's own Coulombic surface is; the pocket residues' cartoon and carbons take the same colours.
`contacts false` leaves out the contacts (the residues of the hydrogen bonds are labelled instead) and `labels false`
the labels.

The preset is a recipe of the Studio's own commands, run in order, each shown in the log (`→ ...`) and undone together
by one Undo; the Graphics panel then shows the clip planes and the fade it set, the Selection panel its layers (named *ligand
site: ligand*, *rest*, *pocket* and *surface*) and the Analysis panel its two analyses (site_hb, site_ct). For the ATP
of protein kinase A (PDB 1ATP; the tests' fragment of it: the 105 residues within 9 Å of the ATP - of the kinase, the
PKI peptide, Mn²⁺ ions and waters -, 678 atoms) it runs:

```
select /E:355
layer add /E:355 style ball name "ligand site: ligand"
hbonds /E:355 to rest distance name site_hb
contacts /E:355 to rest waters false labels name site_ct
select within 5
layer add ~sel style cartoon name "ligand site: rest"
fade sel amount 0.62 to background
view center 10.77,8.38,1.68
clip around sel pad 2
view sel
export fit false
select subtract /E:355
layer add sel style sticks name "ligand site: pocket"
select clear
```

The view is centred by `view center` before `clip around` measures the site, since `view sel` moves the view over a
quarter of a second; `view sel` then frames the site about the same centre. The lines typed one by one give the same
scene. On that fragment 39 residues lie within 5 Å of the ATP (29 amino acids
of the kinase and the peptide, its two Mn²⁺ ions and 8 waters - the same set as a distance calculation on the file's
coordinates), the ATP makes 9 hydrogen bonds (waters included) and 111 atom contacts, and the 26 residues in contact
(24 amino acids and the two ions) are labelled. Contacts are drawn without their
lengths: over a hundred lengths at one site cover each other. Running `ligand site` again replaces the site drawn
before; `ligand site off` removes what the preset set - its layers, the colour of the pocket surface, the two analyses,
the fade, the clip and the map's zone - and keeps the view.

The command line also reads `show the ligand site`, `show the binding site of ATP`, `show the ATP binding pocket within
4 Å with a surface`, `show the active site with an electrostatic surface` and `hide the ligand site`.

## Align and compare

The Compare panel (or `align #2 to #1`, also `matchmaker` and `mm`) superposes one model on another: the model chosen
to move is turned and shifted onto the reference in the scene (Undo puts it back; *Reset position* or
`align #2 reset` returns it to where its file puts it), and the move is saved with the scene. The file itself is not
changed. Chains are matched automatically, or as named (`align #2/A to #1/B`, a part: `/A:10-150`); the residue
correspondence is automatic (the better of a sequence alignment and a sequence-free structural one), sequence-guided,
sequence-free, or flexible: rigid domains are found about hinges, each fitted on its own, and the model is moved by the
fit of the largest domain, so the motion of the others shows. With *colour it by deviation* (`color true`) the moved
model is coloured by its per-residue deviation.

The alignment and its numbers come from pdb_align (github.com/dzyla/pdb_align, an optional dependency:
`pip install "pdb_align @ git+https://github.com/dzyla/pdb_align"`) when it is installed. Each number is listed with
what it is normalised by:

| Metric | Definition |
|---|---|
| RMSD | Root-mean-square Cα deviation over the matched residues after the least-squares fit (Kabsch 1976); in a flexible fit, the domains' fits combined over their residues. |
| TM-score | Over the best superposition for the matched residues, normalised by the reference's length (Zhang & Skolnick 2004); for a complex the value covers all chains and the chain mapping lists each chain's own. The p-value is that of an unrelated pair of structures scoring as high (Xu & Zhang 2010). |
| GDT_TS | The mean fraction of the reference's residues within 1, 2, 4 and 8 Å after one superposition; unmatched residues count as outside (Zemla 2003). |
| lDDT-Cα | Superposition-free: the share of Cα-Cα distances within 15 Å in the reference kept within 0.5, 1, 2 and 4 Å, over the matched residues (Mariani et al. 2013); read it with the coverage. |
| Coverage | Matched residues over the reference's residues. |
| DockQ | For a complex: the fraction of native interface contacts kept (fnat), the interface backbone RMSD (iRMSD) and the ligand's RMSD after the receptor's fit (LRMSD), combined into one score with the CAPRI class (Basu & Wallner 2016). A reference of two chains is scored without naming the sides; otherwise *receptor* and *ligand* name them. |
| CDR RMSD | With the antibody's chains named: the backbone RMSD of each IMGT CDR after the framework's superposition, with ANARCI (Dunbar & Deane 2016) and HMMER 3.3 installed; with the antigen named too, epitope and paratope precision, recall and F1. |

The chain mapping lists each matched pair of chains with their sequence identity, matched residues, RMSD and
TM-score. On adenylate kinase in its open (PDB 4AKE) and closed (PDB 1AKE) states, chain A on chain A, the rigid
alignment gives an RMSD of 7.13 Å over 214 Cα, a TM-score of 0.684, a GDT_TS of 32.9 and an lDDT-Cα of 0.844
(pdb_align 0.4.1; the same numbers as pdb_align's own command line). Without pdb_align the Studio pairs residues by a
sequence alignment of the same scheme (BLOSUM62, gap opening -10, extension -0.5, free end gaps) and reports the RMSD of
one least-squares fit only, and says so; the per-residue deviation is still drawn.

## States

A file of several models of one molecule - an NMR ensemble, or conformations written as MODEL / ENDMDL records (PDB) or
by `pdbx_PDB_model_num` (mmCIF) - opens as one object with one state per model. The models share the
first model's atoms (its residues, names, bonds and per-residue values); each later model gives only the places of
those atoms, matched by chain, residue number, atom name and alternate location. An atom of the first model missing
from a later model keeps the first model's place there, and an atom found only in a later model is left out; the
scene's notes count both.

The object's row in the list shows its state: ◀ and ▶ step through the states, the slider picks one (the atoms
follow it while it is dragged, and the state is set when it is let go), *all* overlays every state, and ⏵ plays them
in turn. Each control runs its command:

- `state #1 3` shows state 3; `state #1 next`, `prev`, `first` and `last` step (next after the last state is the
  first). Without `#1` the command acts on every model with states. `state #1` alone says which state is shown.
- `state #1 all` draws every state at once, each as a thin trace (`style #1 trace`, run by the command and shown in
  the log; `state #1 all thin false` keeps the model's style); `state #1 1` returns to one state. In this overlay
  each state's chains are named apart for drawing (A, A-s2, A-s3 ...), so the ribbon breaks between states, but a
  specification such as `/A` selects chain A of every state and colouring by chain gives chain A one colour in all
  of them.
- `state #1 play [fps 10] [bounce]` shows the states in turn until `state stop` (`bounce`: forwards and back). Playing
  adds no undo step for each state shown; one `undo` afterwards returns to the state shown before playing.
- `state #1 1-20 [frames 40]` steps from state 1 to state 20, one state a frame unless `frames` is given (`rate
  sinusoidal` eases its start and end). It is a timed command: recorded in a movie it runs over its frames on the
  timeline, as `turn y 2 180` does (Movies); `state play` is not recorded and is refused while recording.
- `split states #1 [1-10]` adds each state (or those given) to the scene as an object of its own, named after the
  model and the state, with the model's style and colours; the model itself is hidden. A scene holds at most 32
  objects.

Colours, styles, layers, labels, distances and selections belong to the object and stay as the state changes; labels,
distances and annotations follow the atoms. Hydrogen bonds, contacts, clashes and surface areas (the Analysis panel),
the roving detail, the Interfaces panel, a molecular surface, `align` and a morph all use the state shown; the
interfaces and the molecular surface are made again by the server for another state, the rest on the page. The
state shown is kept with the scene (`state` of the object in the scene file; absent: the first), so a saved scene
reopens at it and `cel.render` draws it. An object drawn with copies (an assembly or a symmetry expansion) shows its
first state with them, a molecular surface of an object showing all its states is the first state's, and fitting into a map (`fitmap`) and a map coloured by the models' electrostatic potential
take the first state.

**Morphs between states.** `morph #1.1 #1.10 frames 60` morphs the model from its state 1 to its state 10 (`#1.5` is
model 1 at state 5; `morph #1 #1.4` starts from the state shown). The Movie panel's *Morph between states* row picks
the model and the two states. The morph treats the two states as two conformations of the same atoms, so no residue
fades in or out (Morphs). On 1D3Z (models 1 and 5, 602 heavy atoms, the corkscrew method)
the morph's ends are the two states' coordinates exactly, apart from the symmetric oxygens of Asp 32 and Asp 39,
which take the nearer of their two names.

**Sets of coordinates from Python.** `modelval.write_states(path, model, coords)` writes coordinate arrays on one
topology ((S, n, 3) or a list of (n, 3) arrays in the model's atom order, Å) as one multi-model mmCIF, and
`studio.states_file(prj, name, model, coords)` saves such a file in the project (studio/states/NAME.cif, never over
another file) and returns its path, which a scene opens as one object of S states: `{"objects": [{"model": {"path":
"studio/states/NAME.cif"}, "state": 3}]}`. `modelval.read_model_states(path)` reads a file back as its first model
and its states.

Measured on an RTX 5090 workstation (the server and the page in headless Chromium, ANGLE on OpenGL ES, a 1200 × 800
px window; the 1-minute load average below 6 for the 5 minutes before and no process on the GPU other than open desktop windows (a browser, two ChimeraX windows and a launcher, 220 - 280 MiB each)), each scene in
a new server process and a new browser: PDB 2K39 (ubiquitin, 116 NMR models of 1,231 atoms with hydrogens, 602
without) is read and prepared in 1.6 s, its answer to the page holds every state's places in 1.3 MB (0.43 MB
compressed), and the page shows it 1.0 s after the scene is applied; `state #1 next` returns in 8 ms and its picture
follows two frames later (33 ms at 60 Hz); all 116 states overlaid (69,832 atoms) are drawn 1.1 s after the command.
Fifty states of adenylate kinase chain A (PDB 1AKE, 1,661 atoms; coordinates perturbed by 0.5 Å, written with
`studio.states_file`): prepared in 1.2 s, 1.6 MB (0.54 MB compressed), shown 0.9 s after applying, `state #1 next`
10 ms (33 ms to the picture), all states (83,050 atoms) 0.8 s. Twenty states of beta-galactosidase chain A (PDB 6CVM,
8,193 atoms): prepared in 1.8 s, 3.3 MB (1.2 MB compressed), shown 1.5 s after applying, `state #1 next` 29 ms (77 ms
to the picture, median of ten), all states (163,860 atoms) 1.4 s. The page's JavaScript heap after these steps (the
overlay of all states included) was 286 MB for 2K39, 410 MB for the 50 states of 1AKE and 1,000 MB for the 20 states
of 6CVM.

## Morphs

`morph #1 #2 frames 120` moves the first model's atoms through the conformation of the second (and of a third, a
fourth ... in turn: `morph #1 #2 #3`). Chains are paired by their sequences (each chain of the first model with the
chain of the other whose global alignment, Needleman & Wunsch 1970, is the most identical; `same true` pairs chains
by their ids and residues by their numbers), residues by that alignment and atoms by their names. Each later model is
superposed on the conformation before it by the half of its matched Cα atoms that fit best, found by repeated
least-squares fits (Horn 1987), as ChimeraX's morph does by default (Goddard et al. 2018; `core 0.7` takes another
share, `align false` keeps the models where they are drawn - as `align #2 to #1` placed them, a flexible fit
included). `#1/A #2/A` morphs only those chains; the other chains of
the first model stay where they are.

Two methods give the path between two conformations:

| Method | Path |
|---|---|
| `corkscrew` (default) | Each residue's rigid motion, the least-squares fit of the backbone atoms of the residues within two of it along the chain, is a screw motion (a turn about an axis with a shift along it); every atom follows a blend of the screws of the residues about it (weights falling to zero three residues away) plus the small part of its motion that no screw gives, in proportion to the position, so the ends are the two conformations exactly. Peptide planes (Cα, C, O, N, Cα) are then placed as rigid units on their two Cα atoms, turned about the Cα-Cα line by a growing share of their own turn, so a peptide that flips turns over instead of folding up; neighbouring Cα atoms are held at their distances by a few rounds of projection (as SHAKE, Ryckaert et al. 1977); side chains are rebuilt from their bond lengths, angles and torsions (NeRF, Parsons et al. 2005), each torsion turning the shorter way, and a side chain that would pass through another residue (heavy atoms closer than 2.6 Å) is pushed out of it, with its bonds put back at their lengths. After ChimeraX's corkscrew method (rigid segments interpolated as screws, from the Morph Server, Krebs & Gerstein 2000), here per residue instead of found rigid segments. |
| `linear` | Every atom on the straight line between its two places (Cartesian). Fast; bonds that turn shorten on the way. |

Measured on adenylate kinase chain A, open (PDB 4AKE; Müller et al. 1996) to closed with the inhibitor Ap5A (PDB 1AKE;
Müller & Schulz 1992), 214 residues, 1,656 atoms, 40 steps (computed in Node.js): 214
residues matched, the core superposition 1.03 Å; the largest change of any bond along the path beyond the lengths the
two structures themselves give it is 1.4 % by the corkscrew method (mean 0.002 %) and 87 % by the linear one (mean
1.8 %); neighbouring Cα atoms keep their distances within 0.01 % of the two structures' against 18 % (linear); no two heavy atoms of residues
two or more apart come closer than 2.2 Å on any step by either method; one step takes about 14 ms (linear: about 1 ms)
on one CPU core. On Cα traces of the same chains the corkscrew method keeps neighbouring Cα atoms within
0.01 % of their lengths in the two structures, the linear one within 18 %.

Residues found in only one model fade: a residue of the first model missing from a later one fades out as the morph
approaches it, and a residue only in a later model (Ap5A of 1AKE) fades in toward it, carried with the matched residue
beside it; fading residues are coloured toward the background and hidden below 2 %. Atoms missing from a matched
residue follow the residue's own fit. The later models are not drawn while the morph is set (their residues follow
the morph out of sight, so bonds the trace gives to a fading ligand stay short). Styles, colours, layers, labels,
distances and annotations follow the atoms, and the cartoon is made again for each position. With `maps #3,#4` the
maps given (on the first map's grid) crossfade with the position, as the frames of a motion do; a molecular surface
is not remade during a morph (it stays the surface of the models as opened).

The Movie panel's Morph slider and `morph position 0.4` put the morph at any position (0: the first model, 1: the
last); `frames 0` sets a morph up without playing it, `rate sinusoidal` eases its start and end, and `morph off`
returns the models to their own coordinates. A morph is saved with the scene (`morph` in the scene file), so
`cel.render` draws a scene at its morph's position.

## Export, scenes and undo

The Export panel writes a PNG at a journal width (single column 89 mm, 1.5 columns 120 mm or double column 183 mm, at
300 or 600 dpi), at 2 or 4 times the view's size on the screen (its pixels and shape at the time of the export), or in
pixels, in the view's shape or a ratio; the dpi is written into the PNG. *Save PNG* in the view's toolbar exports with
the panel's settings without opening the panel. The path tracer runs the
look's samples or the number asked for (*Path trace the export* traces it even when the look draws the view
interactively; the choice is saved with the scene, so `celeris render` traces it too), on the look's background, white or transparent. After the export the page states whether the tracer
itself reports that it ran the picture to all its samples, or why the interactive renderer drew it instead, and the
picture's size in pixels as written (with the size asked for when the GPU's limit made it smaller); a movie states
how many of its frames were path traced. *Fit the
models to the picture* frames the drawn models for the picture's shape with 5 % margins. *Copy* and *Copy image* (the
view's toolbar) put the last export or the picture as shown on the clipboard. Labels, dashed lines and the colour key
are drawn into the exported image. The look and the export settings are part of the scene, so `celeris render` draws a
saved scene at its export size with the same look.

Scenes (Scenes panel) save the camera and every setting in the project's studio/scenes folder or as a JSON file; a
saved scene renders from Python or the shell (`cel.render(prj, "studio/scenes/NAME.json", width=3000)`,
`celeris render PROJECT studio/scenes/NAME.json`). Undo (Ctrl+Z) and redo (Ctrl+Shift+Z) step through the changes of
the scene.

The View section of the Scenes panel gives the camera, field of view, centre of rotation and clip planes (`front a`,
`back b`) as one line of text
in the structure's own coordinates (Copy view, Copy for ChimeraX, Copy link) and sets a view from such a line (Set
view); the same structure opened elsewhere then shows the same picture at any window size. A view set this way is
exported as it is shown (the export's fitting is turned off).

## Command scripts

A command script is a text file of Studio commands, one a line, as they are typed on the command line (precise
commands and sentences alike). A line whose first character is `#` is a comment, and so is the rest of a line after a
`#` that stands between spaces (`color /A red # the receptor`); `#1`, `#ff0000` and a `#` inside quotes are not
comments. Blank lines are skipped. The lines run in order through the command line, each logged (`› line`) and undone
on its own, so the log shows everything a script set. A timed command (`turn y 2 180`, `morph #1 #2 frames 120`) starts
and the next line runs while it plays, as in the ChimeraX command language; `wait` waits until the timed commands have ended and `wait 30`
waits 30 frames at the live frame rate. A line that fails stops the script, and the error names the file and the line
before the command's own message (`demo.cxc line 7: unknown command 'colr' ...`); the lines before it keep their
effect. Scripts run only Studio commands: the
command line knows no shell or Python command, so a script can change the scene, open entries and files of the
project, and save pictures, scenes and scripts in the project, and nothing else.

- `run demo`, `run studio/scripts/demo.cxc` or `open demo.cxc` runs a script of the project. Scripts are read from the
  project's studio/ folder only (studio/scripts/NAME.cxc for a bare name; any .cxc or .txt file below studio/ by its
  path): a path with `..`, an absolute path, a link or a file larger than 256 kB (or longer than 5,000 lines) is
  refused. A script may run another (`run` in a script), at most four deep; a script that would run itself again is
  refused. `script stop` stops the scripts running before their next line. While a movie is recorded, a script's
  lines are recorded one by one as they run (its `run` line is not, so playing the movie runs them once).
- A .cxc or .txt file dropped on the window (or chosen with Open files) runs as a script. It is read in the browser and
  not copied into the project; the log lists its lines. (Sequence alignments use .fasta, .a3m, .sto or .aln.)
- `save script NAME` (or `save NAME.cxc`, the Scenes panel's *Save the log*) writes the session's log as
  studio/scripts/NAME.cxc: the commands run so far in this page - typed, from the panels' controls, and the view's
  mouse lines - in order, without the commands that failed. A script that ran to its end stands in the log as its `run`
  line; the lines of the startup script and of a dropped file are kept themselves. Running the saved script in a new
  page from the same start gives the same scene.
- The Scenes panel lists the scripts of the project's studio/ and studio/scripts/ folders with *Run* and delete
  buttons (`run PATH`, `script delete NAME`); `script list` and `script show NAME` list them and show one's lines.

**Startup script.** Each user can keep a startup script, studio_startup.cxc in the user's Celeris folder
(~/.config/celeris, or CELERIS_CONFIG_DIR), as a default look for every structure. It runs when a scene gets its first
model - a model opened, fetched or dropped into a page with no model - after the model is drawn, and its lines are
logged as a script's. It does not run when a saved scene is opened (the scene has its own look), or when a second
model joins a scene. The Scenes panel's *Startup script* box turns it on or off (`startup on`, `startup off`; off is
kept as a file studio_startup.off beside it), *Use the log* saves the session's log as the startup script (`startup
save`) and *Clear* empties it (`startup clear`); `startup add lighting soft` adds a line, `startup from demo` copies a
project's script, `startup show` lists its lines and `startup run` (or `run startup`) runs it now. The file is plain
text and can be edited with any editor.

## Movies

A movie is a script of commands on a timeline of frames, its timed commands in the form of the UCSF ChimeraX command
language (Pettersen et al. 2021): `movie record` keeps every
command run from then on - typed, from a panel, and the mouse's view lines - at the frame the timeline has reached. A
timed command runs over its frames from there, side by side with the others, and `wait N` moves the timeline on N
frames (`wait` alone: to the end of the timed commands running). Typed without recording, a timed command plays at the
movie's frame rate.

| Command | Over its frames |
|---|---|
| `turn y 2 180` | 2 degrees a frame about the screen's y, 180 frames (`turn x 3 frames 60`) |
| `rock y 30 60 [cycles 2]` | to and fro over 30 degrees, one cycle in 60 frames, ending where it began |
| `roll y 120 [turns 1]` | a whole turn in 120 frames at an even pace (a loop that repeats seamlessly) |
| `move x 0.5 40`, `zoom 2 frames 60` | 0.5 Å a frame along the screen's x; twice as large over 60 frames |
| `view name top`, `view top frames 60 [rate linear]` | the view saved under a name (kept with the scene); to it in 60 frames: the turn by spherical interpolation of the quaternions (Shoemake 1985), the centre and the shift in proportion, the distance geometrically, eased at both ends by default; `view top` jumps there |
| `morph #1 #2 frames 120 [rate sinusoidal]` | the morph from its first to its last model (see Morphs) |
| `state #1 1-20 frames 40` | a multi-model object's states from 1 to 20 (see States) |
| `fade #2 out frames 30`, `fade #2 in frames 30` | a model's colours toward the background and then hidden, or a map more and more see-through and then hidden; `in` shows a hidden object from nothing |
| `wait 30`, `wait` | the timeline moved on |
| any other command | at its frame (`color /A orange`, `show :ATP atoms`, `lighting soft`) |

`movie stop` ends the recording, `movie play` shows the movie from its start, `movie frame 40` goes to a frame (the
panel's slider), `movie script` lists it and `movie clear` drops it. The Movie panel shows the script, which can be
edited there, buttons that add the common commands, the Morph slider, and the render settings. `movie encode
turn.mp4 width 1920 height 1080 framerate 30 quality high` renders every frame from the movie's start at that size
and encodes them: H.264 in an MP4 (quality high, medium or low: constant rate factor 16, 21 or 27; lossless: 4:4:4 at
QP 0) or VP9 in a WebM (`turn.webm`). The movie is written to the project's studio/movies folder and offered as a
download.

Frames are drawn by the interactive renderer, or by the path tracer when the scene is path traced or with `trace true
samples 64` (each frame its samples, with the denoiser; `supersample 2` draws each at twice the size and averages
down). The tracer's random numbers depend only on the pixel and the sample's number (scrambled Sobol points), so every
frame uses the same ones and the noise that remains stays in place instead of flickering from frame to frame;
`denoise temporal` adds ffmpeg's adaptive temporal averaging filter (atadenoise), which averages each pixel with the
neighbouring frames' where they agree and leaves moving edges. While a movie plays in a path-traced scene, each frame
is shown after a few samples (`movie play previewSamples 8`; `preview interactive`: the interactive renderer) and the
picture refines once paused. A movie is saved with the scene (`movie`: the script, its start and the settings).

Encoding uses ffmpeg on the server: the one on the PATH, else the one the optional imageio-ffmpeg package installs
(`pip install imageio-ffmpeg`). Without either, or on a view-only server, the browser encodes a WebM itself
(WebCodecs: VP9, else VP8; else MediaRecorder in real time), and the panel says which was used. From Python,
`cel.render.movie(prj, scene, script=..., out="morph.mp4", width=1280, height=720, trace=True, samples=128)` renders a
scene's movie (its own script, or the lines given) in headless Chromium and encodes it with ffmpeg; the result says
which renderer drew it. On Linux under WSL, Chromium reaches the GPU through Mesa's D3D12 driver
(GALLIUM_DRIVER=d3d12), which cel.render sets.

Measured on an RTX 5090 workstation (headless Chromium, ANGLE on OpenGL ES; the 1-minute load average below 6 for the
5 minutes before and no process on the GPU other than open desktop windows (a browser, two ChimeraX windows and a launcher, 220 - 280 MiB each); the adenylate kinase morph above, chain A, as cartoons with Ap5A in
sticks, Crisp look, 30 frames): path traced at 1920 × 1080 with 64 samples, 0.65 s a frame; at 1280 × 720 with 128
samples, 0.64 s a frame; the interactive renderer at 1280 × 720, 18 ms a frame (means over the 30 frames). A frame's
time includes the morph's step (the atoms, the cartoon made again and the tracer's scene built again), the PNG and its
upload. The same frame rendered twice gives the same picture. Encoding the 30 frames took 0.1 - 0.2 s.

## Mouse and keys

| Action | Effect |
|---|---|
| Drag | turn the view |
| Right-drag or Shift-drag | move the view |
| Wheel, pinch | zoom |
| Shift + wheel | move the front clip plane (1 Å a notch; turned on at the atoms' near side if off) |
| Ctrl + Shift + wheel, Alt + Shift + wheel | move the back clip plane |
| Click, Shift-click, Ctrl-click | select a residue, add one, add or remove one |
| Double-click | select the residue's chain |
| Middle click | centre on a residue |
| Ctrl-drag, Alt-drag | select in a box, in a lasso (Shift: add) |
| Click on empty space | clear the selection |
| `?` | the help |
| `/` | the command line (opened again when it was closed) |
| `L`, Shift+`L` | the command log shown or collapsed to the input line; large (half the page's height) or as before |
| `F` | fit the models in the window |
| Ctrl+Z, Ctrl+Shift+Z | undo, redo |
| Esc | clear the selection, end a click tool, close a dialog |

Each change of the view made with the mouse, a touchpad or a touch screen is written into the command log as one
command, as a typed command would be: a drag that turns the view, one that moves it, a burst of wheel steps (ended by
300 ms without one), a pinch, or a middle click that centres on a residue. The command gives the net change from the
view before the gesture to the view after it, not each step: `turn y -30.2` for a drag straight across, `turn x 12.5
y -30.2` for a drag in another direction (about the screen's x, then its y), `move x 4.2 y -1.5` (Å) for a move,
`zoom 1.25` for a zoom, `view center 12.5,-3,40.25` (Å) for a centring, and `view camera rotation ... center ...
shift ... distance ...` when several of these change at once. Typed from the view the gesture started at, the line
gives the view it ended at (the camera within 1e-4: angles to 0.001 degrees, lengths to 1e-4 Å); the lines are in the
command history, so a sequence of views can be replayed or put into a script. A click that moves nothing logs
nothing, and changes of the view made by commands (`view`, `turn`, `F`) log only the command.

## The command line

The command line and its log sit under the picture. The log has a fixed height (about five lines) from the start:
lines coming in scroll inside it, so the picture keeps its size while commands run. Dragging the panel's top edge
changes the log's height (double-click: the default height again), kept in this browser with the panel's state. The
buttons beside the input line collapse the log to the input line alone (`L`), make it large - half the page's height,
for reading a long session (Shift+`L`) - or close the panel; the view's *Log* button, `L` or `/` bring it back.

The command line takes plain sentences and precise commands. A sentence names what to do, what it
acts on and how: `show chain A as cartoon`, `colour residues 100 to 120 of chain A orange`, `hide everything except
chain A`. The Studio translates each sentence with a small fixed grammar (no language model, nothing is sent
anywhere) into one or more of the precise commands listed below and runs them; the log shows the sentence and its
translation (`→ style ligand stick`), so the short form can be learnt by using the long one. A sentence that the
grammar cannot read in exactly one way is refused with what was understood and an example, and nothing is changed.
Up and Down step through earlier lines and Tab completes command names, options and model numbers. Each change can
be undone; a sentence that becomes several commands is undone command by command.

Sentences start with a verb: show, hide, colour (color, paint), make (set, change), use, turn, rotate, switch, enable,
disable, add, remove, zoom (focus, center, look, view), label, select, deselect, clear, measure, find (list, compute),
save (export), open (fetch, load), close, move, point, undo, redo. Analyses read as `show hydrogen bonds between chain A
and chain B`, `show the hydrogen bonds of the ligand with the rest`, `find clashes`, `hide the hydrogen bonds`,
`measure the surface area of chain A`, `measure the buried area between chain A and chain B`, `measure the volume of
the protein` and `show the sequence alignment`. Words such as "the", "please" and "for me" are ignored; British and
American spellings, singular and plural, and the usual synonyms (cartoon / ribbon, stick / licorice, sphere /
spacefill) are read alike. What a sentence acts on is written in words or as a specification anywhere in it:

| In words | Specification |
|---|---|
| chain A, chains A and B | `/A`, `/A,B` |
| residue 161, residues 100 to 120 (of chain B), lysine 161 of chain A, A:161 | `:161`, `/B:100-120`, `/A:161` |
| atom NZ of residue 161 of chain A, A:161 NZ | `/A:161@NZ` |
| the ligand, waters, ions, glycans, protein, nucleic acids, peptides | `ligand`, `solvent`, `ions`, `glycans`, `protein`, `nucleic`, `peptides` |
| model 2, the model, the map | `#2`, the models' or the map's number |
| the selection | `sel` |
| everything, all | `all` |
| everything except chain A | `~/A` |

Two parts joined by "and" act together (`show chain A and the ligand as sticks`) or each with its own value (`color
chain A red and chain B blue`); "then" or a semicolon starts another sentence (`show the ligand as sticks, then zoom to
the ligand`).

| Sentence | Translation |
|---|---|
| show chain A as cartoon | `show /A cartoons` |
| show the ligand as sticks | `style ligand stick` |
| show the surface of chain A | `surface /A` |
| show only chain A | `hide ~/A` ; `show /A cartoons` |
| hide waters | `hide solvent` |
| hide everything except chain A | `hide ~/A` |
| color chain B by hydrophobicity | `color /B byhydrophobicity` |
| colour residues 100 to 120 of chain A orange | `color /A:100-120 orange` |
| color everything by chain | `color bychain` |
| colour the carbons grey | `color carbons gray` |
| make the ligand's carbons yellow | `color ligand carbons yellow` |
| colour chain A like chain B | `color /A like /B` |
| colour everything by residue type | `color byrestype` |
| colour everything by distance from the ligand | `color bydistance from ligand` |
| show waters near the ligand | `waters near ligand within 5` |
| use the cpk element colours | `elements table cpk` |
| fade everything except chain A | `fade /A` |
| save the colour theme as figure | `theme save figure` |
| make chain A's surface 50% transparent | `transparency /A 50` |
| make the background white | `set bgColor white` |
| zoom to the ligand | `view ligand` |
| center on residue 161 of chain A | `view /A:161` |
| view from the top | `view top` |
| turn 90 degrees around y | `turn y 90` |
| turn upside down | `turn z 180` |
| label residues 396 to 405 of chain A | `label /A:396-405` |
| select residues within 5 Å of the ligand | `select ligand` ; `select within 5` |
| select residues with b-factor above 60 | `select bfactor > 60` |
| measure the distance from A:161 NZ to B:22 OD1 | `distance /A:161@NZ /B:22@OD1` |
| use soft lighting | `lighting soft` |
| turn shadows on | `lighting shadows true` |
| turn ray tracing on | `raytrace on` |
| move light 1 up 20 Å | `light 1 move 0,20,0 screen true` |
| move light 1 10 Å along x | `light 1 move 10,0,0` |
| point light 1 at the ligand | `light 1 at ligand` |
| make light 1 brighter | `light 1 intensity 1.5` (from its intensity now) |
| move the key light to the left | `lighting azimuth -60` |
| show the map at 3 sigma | `volume #3 sdLevel 3` |
| save the image as figure.png at 3000 pixels | `save figure.png width 3000` |
| open 7A4M | `open 7A4M` |

Directions for moving a light: up, down, left, right, closer and away are the screen's (x to the right, y up, z
toward the viewer); "along x" is the scene's axis. A moved light keeps facing its target. The standard views (top,
bottom, front, back, left, right) look at the scene along its own axes (front: down -z with y up; top: down -y) and
keep the camera's distance. Symmetry axes are not found by the Studio, so "look down the symmetry axis" is refused.

The precise commands below follow the command language of UCSF ChimeraX (Pettersen et al. 2021): a command from
that language works here when it is in this subset; anything else that does not read as a sentence is refused with
a message that says what is available. Each command calls the same function as the matching panel control, and each
panel control runs its command: a change in a side panel, a toolbar button, a click in the view that adds a light or
a label, and the keys that change the scene show in the log the line that does the same (a slider: one line when it
is let go), so typing that line again gives the same scene. The few panel actions no command expresses (a scene file
read from this computer, colours pasted from the clipboard, a label or zone whose text no specification names) say so
in the log.

Atom specifications: `#1` (a model or map, numbered as listed; `#1,3`, `#1-2`), `/A` (chains; `/A,B`), `:100-120`
or `:161` or `:ATP` (residues by number, range or name), `@CA` (an atom name, for distances), and combinations such
as `#1/A:100-120` or `/B:22@OD1`; the words `protein`, `ligand`, `solvent`, `nucleic`, `ions`, `glycans`,
`glycosites`, `peptides`, `all` and `sel` (the current selection); `~` before one of them is everything but it (`~/A`,
`~ligand`).

| Command | What it does |
|---|---|
| `open 7A4M`, `open EMD-11638`, `open models/x.cif`, `open aln.a3m`, `open job:31` | Fetch an entry, open a project file (model, map or alignment) or a finished job (its model, map or placed molecules). |
| `open 1STM assembly 1`, `assembly #1 2`, `assembly #1 list`, `assembly #1 asymmetric` | A model drawn as one of its biological assemblies (copies from the file's operators), listed, or as deposited (Assemblies and symmetry). |
| `symexp #1 within 6 [select /A]`, `cell #1 show\|hide` | The crystal symmetry mates within d Å as a new object; the unit cell's edges. |
| `symmetry #1 D2 [center map\|x,y,z]`, `symmetry #1 helical rise 4.75 twist -1.2 copies 5`, `symmetry #1 check`, `symmetry #1 off` | A point-group or helical expansion about the map's centre or a point (RELION's axes); the copies' closest approach. |
| `color #1 bycopy` | Each copy of an assembly or expansion its own colour. |
| `close #2` | Remove models or maps. The models after it take the numbers one lower, and selections, labels, styles and morphs that name them follow; those that named only the closed model are removed. |
| `show [spec] cartoons\|atoms\|surfaces\|models`, `hide ...` | Show or hide models, or a part's cartoon, atoms or molecular surface; each is shown or hidden apart, the others kept (`show /A:256 atoms` adds the side chain to the cartoon). `hide /A:60` without a target: the part not drawn at all. |
| `style [spec] stick\|ball\|sphere\|cartoon` | A part's atoms shown in that style (the cartoon kept), or a whole model in that style alone; `cartoon`: the part as the cartoon style. |
| `style #1 tube [radius r]`, `style #1 trace` | A whole model's cartoon as a uniform tube through the C-alphas (0.8 Å; trace: 0.3 Å). |
| `cartoon [spec]`, `cartoon hide [spec]`, `~cartoon [spec]` | The cartoon of models or a part drawn or hidden, the atoms kept. |
| `color [spec] <colour>` | A colour name or #rrggbb, for whole models or a part. |
| `color /B byhydrophobicity` | A part by a scheme: bychain, bypolymer, bysecondary, bfactor, byhydrophobicity, qscore, cc (each model's own range), coulombic (the residues' formal charges on the cartoon and atoms, the Coulombic potential on a molecular surface over them); conservation colours whole models. |
| `color #1 bychain\|bypolymer\|byhetero\|bysecondary\|bfactor\|byhydrophobicity\|coulombic\|conservation [range lo,hi] [alignment NAME]` | A colour scheme of whole models. |
| `color #1 byattribute plddt [palette alphafold] [range lo,hi]` | Whole models coloured by a per-residue attribute (Colour and size by attribute). |
| `size #1 byattribute bfactor [target atoms\|cartoon] [range lo,hi] [scale 0.5,2]`, `size #1 reset` | Atoms, or the cartoon as a tube, sized by an attribute (scale: the sizes at the range's ends, times the usual). |
| `attribute list` | Each model's attributes and their ranges. |
| `align #2 to #1`, `align #2/A to #1/B mode flexible color true`, `align #2 to #1 receptor A ligand B`, `align #2 to #1 antibody H,L antigen G`, `align #2 reset` | Superpose a model on another (`matchmaker`, `mm`); mode auto, sequence, structure or flexible; the numbers in the Compare panel. |
| `coulombic #1 [range -10,10]` | The molecular surface coloured by the Coulombic potential (kT/e); a part (`coulombic /A:30-60`): a surface layer over it, coloured so. |
| `ligand site [spec] [within 5] [surface off\|hydrophobicity\|coulombic] [contacts true\|false] [labels true\|false] [glycans true\|false]`, `ligand site list`, `ligand site off` | A ligand's binding site (Ligand sites): the ligand as ball and stick, the residues within the distance as sticks, its hydrogen bonds with lengths and its contacts, the rest faded cartoon, the view centred and clipped, optionally the pocket's surface; one recipe of logged commands, one undo step; off removes it. |
| `surface #1 [probeRadius 1.4] [perChain true] [gaussian true] [gridSpacing 0.5]` | The molecular surface; probeRadius gives the solvent excluded surface, gridSpacing its detail (Å). `~surface` hides it. |
| `transparency #1 50`, `transparency /A 50` | See-through surfaces or maps (percent); a part: a surface layer over it, see-through. |
| `lighting simple\|soft\|full\|flat\|default\|three-point\|top\|rim\|key-light\|figure [shadows true] [intensity x] [ambientIntensity x] [direction x,y,z] [azimuth -60] [elevation 40] [depthCue false] [multiShadow 0]` | Lighting: a mode or a preset (key-light is the Soft key light preset; studio-soft is read as it), and its strengths; direction is the way the key light travels in screen axes, azimuth (degrees from the front, negative from the left) and elevation its place. |
| `graphics silhouettes true [width 2] [color black] [depthJump 0.01]`, `graphics quality high` | Outlines and the shading detail. |
| `set bgColor white` | The background. |
| `camera ortho\|mono [fieldOfView 30]` | Orthographic or perspective projection. |
| `view`, `view /A:161`, `view top\|bottom\|front\|back\|left\|right` | Fit the models, centre on a specification, or look from a side of the scene at the same distance. |
| `turn y 90`, `turn x 12.5 y -30.2 z 0.8` | Turn the view about a screen axis; several: one after the other, in the order written. |
| `move x 4.2 y -1.5` | Shift the picture along the screen's x (right) and y (up), in Å at the depth of the centre of rotation. |
| `zoom 1.25` | Magnify the view by a factor (below 1: smaller). |
| `view center 12.5,-3,40.25` | Put that point (Å, the models' coordinates) in the middle of the window and turn the view about it. |
| `view camera rotation qx,qy,qz,qw center x,y,z shift x,y distance d` | The whole view exactly: the turn as a quaternion, the centre of rotation (Å), the picture's shift (Å) and the camera's framing distance (Å). |
| `select /A:30-40`, `select clear` | The selection the Selection panel acts on. |
| `select add /B`, `select subtract A:35`, `select intersect protein` | Change the selection by a specification. |
| `select grow 2`, `select shrink`, `select chains`, `select entity`, `select invert`, `select within 5` | Grow or shrink it along the chains, extend it to whole chains or entities, invert it, or take the residues within 5 Å. |
| `select bfactor > 60`, `select q < 0.5`, `select hydrophobicity > 1`, `select charge < 0` | Select by a value. |
| `select save site`, `select site`, `name site /A:30-40` | Save the selection (or a specification) under a name, kept with the scene; select it again. |
| `cartoon style modern`, `cartoon style #1 flat_band`, `cartoon style #1 tube radius 1.2`, `cartoon style width 3 thickness 0.6`, `cartoon style #1 xsection barbell barScale 0.4 helix tube`, `cartoon style bevel 0.2 smooth 0.5 colors blend quality high`, `cartoon style arrows false`, `cartoon helix tube`, `cartoon sheet arrows off`, `cartoon profile barbell`, `cartoon style reset` | The cartoon's look (modern, flat_band or tube: without #N the scene's) and shape for models. |
| `nucleotides ladder`, `nucleotides #1 slab shape ring color base`, `nucleotides /A:1-20 fill`, `nucleotides reset` | How nucleic-acid bases are drawn (Nucleotides): slab, fill, ladder, stubs, sticks or off; shape, colour, thickness. |
| `ss /A:20-30 helix`, `ss sel strand`, `ss reset` | Secondary structure set by hand, or as computed again. |
| `roving on [radius 8] [style sticks] [map true]`, `roving off` | Residues near the centre of rotation in atoms, following the view; map true: the map only there. |
| `label /A:161 [text "words"]`, `label delete` | Labels. |
| `distance /A:161@NZ /B:22@OD1`, `distance delete` | Distances. |
| `interface show [#1] A+B C [groups "A+B"]`, `interface off`, `interface residues\|bonds\|lengths false` | Choose an interface (sides as the Interfaces panel lists them; joined chains A+B) and what it shows. |
| `interface label [style Arg256\|R256\|"B 256 ARG"\|"Arg256 (B)"\|B:R256] [sides both\|1\|2] [which bonded\|all\|bsa] [bsa 20] [atoms true] [color chain\|side\|c] [size 11] [bold true] [box true] [leaders true]`, `interface label on\|off`, `interface label reset` | The interface's labels: their form, which residues, colour, size, type and box. |
| `interface label /B:256 [text "words"] [offset 30,-20] [color red\|auto] [size 16] [bold false] [box true] [hide\|show\|reset]`, `interface label /B:256@NZ hide` | One label (a residue, or a bonded atom): its text (`text ""`: as made), place (view pixels from its atom), style, visibility. |
| `interface view edge\|face`, `interface focus`, `interface clip 16 [depth 0]`, `interface clip off`, `interface fog 0.6 [radius r] [softness s] [fade desaturate]`, `interface fog depth [density 0.8]`, `interface fog off`, `interface context fade\|grey\|hide\|cartoon\|keep`, `interface colors #4d8ff0 #f2b33d`, `interface colors off` | The view of the interface: edge-on or face-on, a slab through it, fog about or behind it, the rest of the model, a colour per side - each a recipe of `view camera`, `view center`, `clip slab`, `fog focus`, `fog depth`, `graphics focusA`, `fade interface`, `export fit` (logged under it, one undo step). |
| `marker /A:161 [radius 2] [color gold]`, `marker 10,20,30` | A sphere at an atom, a centre or a point (Å). |
| `dots glycosites [atoms ca\|residue\|all] [radius 0.8]` | Spheres of one size at the selected residues or atoms. |
| `arrow /H,L /A [radius 0.4] [head 2] [text "words"]`, `pointer /A:161 text "K161" [length 12]` | An arrow between two places; a label with an arrow to a place. |
| `define axis /H,L [atoms ca\|all] [style rod\|arrow] [toward /A] [reverse true] [extend 2] [name fab]`, `define plane /A:30-60`, `define centroid ligand` | An axis, a plane or a centre of a selection. |
| `measure distance A B`, `measure angle A B C`, `measure angle fab axis2`, `measure dihedral A B C D` | Measurements between atoms, centres and annotations. |
| `annotation list`, `annotation fab hide [color red] [radius 2]`, `annotation delete fab\|all` | List, change or remove annotations. |
| `hbonds [/A] [to /B\|rest] [salt false] [waters false] [distance] [labels] [reveal false] [color c] [name id]`, `~hbonds` | Hydrogen bonds and salt bridges within, between or against the rest (Analysis). |
| `contacts /H,L to /A [overlap -0.4] [allowance 0.4]`, `clashes [ligand to rest] [overlap 0.6]`, `~contacts`, `~clashes` | Contacts and clashes. |
| `measure sasa [/A] [sum /A:30-60] [probe 1.4] [points 480]`, `measure buried /A /B`, `measure volume [protein] [spacing 0.2]` | Surface area, buried area, volume. |
| `analysis list`, `analysis hb1 hide [color red] [distance true] [labels true]`, `analysis delete hb1\|all` | List, change or remove analyses. |
| `sequence align [#1 #2/A] [by structure]`, `sequence open NAME\|file`, `sequence fetch PF00406`, `sequence close` | The sequence viewer. |
| `roving detail on [radius 8] [interactions hbonds,saltbridges,contacts] [fade true]`, `roving detail at /A:45`, `roving detail keep`, `roving detail off` | Interactions about a middle-clicked residue (not saved with the scene unless kept). |
| `volume #2 [level 0.02] [sdLevel 3] [style surface\|mesh] [transparency 0.5] [color #3ccfe0] [colorBy single\|localres\|model\|map] [colorMap #3] [range lo,hi] [colormap rdylbu\|turbo] [modelRadius 5] [dust true] [smooth auto] [size 256] [cut section] [depth 0.2] [mask true] [box true] [sharpen -50] [lowpass 4] [zone /A:30-40] [radius 3] [show\|hide]` | Every setting of a map (Maps); sharpen and lowpass are for display only. |
| `volume #2 color radial [center map\|models\|x,y,z\|spec] [palette rainbow] [range lo,hi\|auto] [reverse]`, `volume #2 color cylindrical [axis x\|y\|z\|x,y,z]`, `volume #2 color height [axis z]`, `volume #2 color zone #1 [radius 3]`, `volume #2 color electrostatic [range -10,10]`, `volume #2 palette viridis_r` | A map's colouring by the distance from a centre or an axis, the height along an axis, the nearest atom of some models, or the models' potential at the surface; its palette (rainbow, redwhiteblue, cyanmaroon, viridis, magma, turbo, rdylbu, greys; `_r` or `reverse`: reversed) and range (Maps). |
| `volume #2 sharpen -60`, `volume #2 blur 1.5` | The display filter's B (Å²) and Gaussian (σ, Å). |
| `volume subtract #2 #3 [scale auto\|s] [name n]`, `volume add\|maximum\|minimum\|multiply #2 #3`, `volume copy #2 zone #1/A [radius 3] [invert true]` | A new map of two (studio/maps/), or a copy within a zone of atoms; drawn in place of the maps it came from. |
| `segment #2 [regions 12] [smooth 2]`, `segment #2 hide 3,4`, `segment #2 show 3\|all`, `segment #2 select 1,2\|none`, `segment #2 mask 1,2 [name n]`, `segment #2 off` | The drawn map cut into regions; regions hidden, shown, selected, saved as a mask (studio/masks/). |
| `mousemode move #1`, `mousemode off` | The mouse moves model #1 relative to the maps (drag: turn; Shift-drag: shift; wheel: depth), or the view again. |
| `turn #1 axis ax,ay,az angle deg [center x,y,z]`, `turn #1 x 30`, `move #1 by dx,dy,dz`, `move #1 x 5`, `move #1 reset` | Move a model object (its transform; scene axes, Å; the centre: its atoms' unless given). |
| `fitmap #1 in #2 [local] [resolution r]`, `fitmap #1 in #2 global [resolution r] [symmetric\|sym D2]`, `fitmap #1 in #2 global job N pick K`, `fitmap cancel` | Fit a model into a map (Fitting a model into a map). |
| `style glycans snfg`, `style glycans snfgSticks` | Sugars as SNFG symbols linked by sticks, or symbols in the sugars' sticks. |
| `surface glycans`, `surface /B:20-40` | A surface layer over a part of the models. |
| `color peptide red`, `color ligand byelement` | A selection's colour; byelement: carbons grey, heteroatoms by element (byhetero keeps the carbons' colour). |
| `palette okabe_ito\|tol_bright\|tol_light\|greys\|viridis\|magma\|... [reverse\|shuffle [seed]\|listed]` | The chain colours and their order. |
| `color #1 palette tol_vibrant [reverse]` | A model's own palette for its chains. |
| `color byrestype\|clustal\|byresname\|bycontact\|byburial\|bydepth\|alternate`, `color /A bydistance from ligand [range 0,15]` | The residue schemes (Colours). |
| `color carbons grey`, `color ligand carbons yellow`, `color /B like /A`, `color sel lighten 0.3` | Carbons, a colour copied, a part's colours made lighter, darker, less or more saturated. |
| `color resname ARG blue`, `color delete 2`, `color clear` | The residue-name table; remove a colour layer, or all of them. |
| `elements table cpk\|jmol\|soft\|studio`, `elements color N #3050f8`, `elements reset` | The element colours. |
| `waters near ligand within 5 [style dots] [size 0.8] [color #7fb2e5]`, `waters all\|none\|layers`, `waters reset` | The waters' display and colour. |
| `ions size ionic\|vdw\|ball\|default [color c]`, `ions reset` | The ions' size and colour. |
| `fade /A [amount 0.7] [to background\|grey\|white\|desaturate]`, `fade interface`, `fade off` | Everything but a part faded (interface: the chosen interface's residues; the one fade - the Interfaces panel's faded or greyed rest is this). |
| `theme save NAME`, `theme apply NAME`, `theme list`, `theme delete NAME` | Colour themes (Colours). |
| `light add point\|spot\|area\|sun [at glycans] [intensity 2] [color orange] [temperature 3200] [distance 30]`, `light 2 off`, `light delete 1\|all`, `light list` | Scene lights for path tracing. |
| `light 1 move 10,0,0`, `light 1 move 0,20,0 screen true`, `light 1 at ligand`, `light 1 intensity 2 color orange` | Move a scene light by Å along the scene's axes (screen true: the view's x right, y up, z toward you; it keeps facing its target), aim it at atoms, set its intensity, colour or temperature. |
| `fog depth [start -0.5] [end 0.5] [density 0.85] [falloff smooth] [color c]`, `fog focus /A:30-40 [radius 10] [softness 10] [strength 0.85] [fade desaturate]`, `fog off [depth\|focus]` | Depth and focus fog. |
| `clip front -8`, `clip back 25`, `clip front -3 back 4`, `clip front off`, `clip near -8` / `clip far 25` | Front and back clip planes of a scene with a model, each on or off by itself: Å from the centre of rotation along the view, negative toward the viewer; they move with the view. |
| `clip around interface pad 3`, `clip around sel pad 2` | Both planes at the residues' extent along the view, pad Å outside it. |
| `clip slab [thickness 20] [depth 0]`, `clip section [thickness 4] [depth 0]`, `clip off` | A slab (both planes, thickness apart about a middle depth Å toward the viewer), a section, or no clipping. |
| `graphics floor catcher [height 1]`, `graphics environment sunset [strength 1.2]`, `graphics tone agx`, `graphics bloom 0.3`, `graphics gradient #202838` | Effects. |
| `graphics cloud surface [density 0.8] [from 0.3] [to 1] [color map] [anisotropy 0.3]`, `graphics haze on [density 0.4] [color #fff0dc] [anisotropy 0.6]` | The path tracer's density cloud (surface, alone or off) and haze with light shafts (on or off). |
| `graphics specks [on\|off] [amount 0.5] [size 2] [unit px\|A] [glow 0.7] [brightness 1] [light 20\|off] [color warm\|cool\|light\|c] [spread haze\|shell] [seed 1]` | The path tracer's specks: tiny glowing or reflecting particles about the scene; light: what the glowing ones cast on it (x their glow). |
| `key true\|false\|bottom-left\|...` | The colour key. |
| `raytrace on\|off [samples 256] [denoise 0.5]` | Path tracing of the view. |
| `save figure.png [width 3000] [height 2000] [supersample 3] [transparentBackground true] [samples 512]`, `save NAME.json` | Export an image (supersample renders at n times the size and scales it down), or save the scene in the project. |
| `molecules [#N] palette cellular\|okabe_ito\|...\|job`, `molecules colorBy membrane`, `molecules tomogram TS_026` | A placement's colours, colouring and tomogram. |
| `molecules type <key\|name\|all> [color c] [opacity 0.5] [outline false] [smooth 15\|off] [copies all\|bound\|free] [boundColor c\|off] [level x\|default] [visible false]` | A molecule type's settings (by its key, its name or all). |
| `molecules membrane <key\|name\|all> [color ivory] [opacity 1] [byLabel false] [outline true] [smooth 30\|off]`, `molecules boundDistance 150`, `molecules detail 2`, `molecules box true`, `molecules greys off\|slice\|slab [axis z] [position 0.5]` | Membranes, the membrane-bound distance, the surfaces' detail, the box and the tomogram's greys. |
| `slab [#N] [thickness 400] [position 0] [axis z\|y\|x\|view] [caps true\|false]`, `slab off` | A slab through a placement: the molecules in it, the membranes cut and their cut faces closed. |
| `undo`, `redo`, `help [command]` | Undo, redo, help. |
| `run demo`, `run studio/scripts/demo.cxc`, `open demo.cxc`, `run startup` | Run a command script of the project's studio/ folder, or the startup script (see Command scripts). |
| `save script NAME`, `save NAME.cxc` | The session's log as a script (studio/scripts/NAME.cxc). |
| `script list`, `script show NAME`, `script delete NAME`, `script stop` | The project's scripts; stop the scripts running. |
| `startup [show]`, `startup run\|on\|off\|save\|clear`, `startup add COMMAND`, `startup from SCRIPT` | The user's startup script, run when a scene gets its first model. |
| `movie record`, `movie stop`, `movie play`, `movie frame 40`, `movie script`, `movie clear`, `movie encode NAME.mp4 [width 1920] [height 1080] [framerate 30] [quality high\|medium\|low\|lossless] [trace true] [samples 64] [supersample 2] [denoise temporal] [format mp4\|webm]` | Movies: record commands on a timeline, play it, go to a frame, render and encode it (see Movies). |
| `turn y 2 180`, `rock y 30 60`, `roll y 120`, `move x 0.5 40`, `zoom 2 frames 60`, `wait 30`, `wait` | Timed commands: over their frames, side by side; wait moves the timeline on. |
| `view name top`, `view top frames 60`, `view top`, `view list`, `view delete top` | Views saved under names; a transition to one over frames, or at once. |
| `morph #1 #2 [#3] [frames 120] [method corkscrew\|linear] [same true] [core 0.5] [align false] [rate sinusoidal] [maps #3,#4]`, `morph #1/A #2/A`, `morph #1.1 #1.10`, `morph position 0.5`, `morph off` | A morph between conformations, or between two states of one model (see Morphs, States). |
| `state #1 3\|next\|prev\|first\|last\|all [thin false]`, `state #1`, `state #1 1-20 [frames 40] [rate sinusoidal]`, `state #1 play [fps 10] [bounce]`, `state stop` | The state shown of a model from a multi-model file (an NMR ensemble); every state overlaid; stepping through them as a timed command; playing them (see States). |
| `split states #1 [1-10]` | Each state of a multi-model file as an object of its own; the model hidden. |
| `fade #2 out frames 30`, `fade #2 in frames 30` | An object faded out (then hidden) or in. |
| `graphics exposure 0.3`, `graphics rtFill 1.5 rtRim 2`, `graphics ao default`, `graphics lighting soft`, `graphics finish satin`, `graphics aoOn true`, `graphics depthCue 0.4`, `graphics background #202838` | Any setting of the Graphics panel by its name (the scene's graphics keys, and lighting, material, look, outlines, depthCue, chainColors, background, mapColor, finish, aoOn); several in one line; `default`: the preset's value again. |
| `graphics preset crisp`, `graphics preset none` | A complete look (the Graphics panel's preset menu): the scene's own settings dropped. |
| `light add point position 10,0,40 target 0,0,0 [radius 3]`, `light 1 intensity 2 temperature 4500`, `light 1 temperature off`, `light 1 distance 30`, `light 1 position 1,2,3 target 0,0,0`, `light 1 cone 30 blend 0.5`, `light 1 shape disk size 20,10`, `light 1 azimuth 20 elevation 40 angle 5`, `light 1 name "rim"`, `light duplicate 1` | A scene light's every setting, as the Lights panel sets it (a colour replaces a temperature; distance: from its target along the same line; a sun: azimuth, elevation and angle). |
| `fog depth unit A [start -20] [end 20]`, `fog depth color none`, `fog focus center 10,20,30 [radius 12]`, `fog focus radius 12` | The fog in Å or as shares of the scene, without a colour of its own, about a point; options alone keep the focus. |
| `set #1 colorBy coulombic\|single\|element\|attribute\|...`, `set #1 color #4d8ff0`, `set #1 range 0,100\|auto`, `set #1 alignment kin`, `set #1 transparency 0.5`, `set #1 finish glossy\|scene`, `set #1 roughness 0.4`, `set #1 nucleotides ladder\|rings\|default`, `set #1 nucleotideColor base`, `set #1 palette alphafold` | A model's settings as its panel sets them (a map's finish too). |
| `layer chain #1/A color #4d8ff0\|none`, `layer chain #1/A style sticks`, `layer chain #1/A shown false` | A chain's own layer (the model panel's chain rows). |
| `layer chain #1/A surface true\|false\|default`, `layer chain #1/A transparency 0.5`, `layer chain #1/A surfaceColor white\|none` | A chain's molecular surface: shown or hidden (default: as the model's style), its transparency (0 - 0.9), its own colour (none: the chain's). |
| `layer 2 up\|down\|delete`, `layer 2 name "site"`, `layer 2 transparency 0.5`, `layer add glycans style snfg name "glycans as symbols"` | The display layers (Selection tab): order, name, a surface layer's transparency; a layer added (one of the same name replaced). |
| `volume #2 level default`, `volume #2 style solid\|transparent\|mesh`, `volume #2 range auto` | A map's recommended level, its surface style, its colours' own range. |
| `label delete 2`, `distance delete 1`, `distance labels false`, `name delete site` | One label or distance of the lists, the lengths on distances and bonds, a saved selection forgotten. |
| `export width 2400 height 1600 dpi 300 [fit false] [samples 512\|look] [background white\|transparent\|shown\|look] [trace true]` | The Export panel's settings; `save figure.png [trace true]` exports with them. |
| `open 7A4M map`, `open EMD-7770 map half1 half2`, `open EMD-7770 map additional 1`, `open EMD-7770 map mask 1`, `open job:31 map\|model`, `scene open NAME`, `scene delete NAME`, `scene list` | An entry with its map; an EMDB entry's chosen maps (primary, half maps, additional maps, masks); a job's map or model; the project's saved scenes. |
| `view reset`, `copy image\|export`, `sequence on\|off` | The view along z again, fitted; the picture as shown (or exported last) to the clipboard; the sequence strip. |

Not available: image (volume rendering) styles for maps, per-atom transparency of cartoons and atoms, a probe
radius, surface kind or detail per chain (one surface for the scene), the scene
lights in the interactive renderer (path tracing draws them), and colouring part of a model by an attribute (attributes
colour whole models).

Usage. When the line starts with a verb or a command's name, the box above it shows the forms it takes, what it does,
sentences that do it with their translations, a few precise examples (a click puts one into the line) and the ways to
name atoms; while a sentence is typed, the box shows what it translates to, or what was understood and what is
missing.

Suggestions. A list above the command line suggests commands while you type, and what usually comes next when the
line is empty. Inside a sentence it lists the words that can come next, each with its translation: after "color
chain A" colours and "by ..." schemes, after "show the ligand as" sticks, balls, spheres and surface. Plain words work too: "white background", "ligand as sticks" or "export a high resolution picture" list
the commands that do it; Enter puts the best one into the line, and Enter again runs it (Down and Enter, or a click,
run another one). The list is ranked by a small model that learns in the browser from the commands run there: the
command before (a model of which command follows which, started from a few figure-making sequences), the scene
(a map, ligands, glycans or a selection: a command the scene cannot use is not offered) and the words typed before a
suggestion was taken. It is stored in the browser's local storage and nothing is sent anywhere; each suggestion says
why it is offered ("often after color", "for the map", "matches ...").

## References

- Basu S, Wallner B (2016) DockQ: a quality measure for protein-protein docking models. *PLoS ONE* 11:e0161879. doi:10.1371/journal.pone.0161879
- Connolly ML (1983) Solvent-accessible surfaces of proteins and nucleic acids. *Science* 221:709-713. doi:10.1126/science.6879170
- Dunbar J, Deane CM (2016) ANARCI: antigen receptor numbering and receptor classification. *Bioinformatics* 32:298-300. doi:10.1093/bioinformatics/btv552
- Emsley P, Lohkamp B, Scott WG, Cowtan K (2010) Features and development of Coot. *Acta Crystallographica Section D* 66:486-501. doi:10.1107/S0907444910007493
- Goddard TD, Huang CC, Meng EC, Pettersen EF, Couch GS, Morris JH, Ferrin TE (2018) UCSF ChimeraX: meeting modern challenges in visualization and analysis. *Protein Science* 27:14-25. doi:10.1002/pro.3235
- Henikoff S, Henikoff JG (1992) Amino acid substitution matrices from protein blocks. *PNAS* 89:10915-10919. doi:10.1073/pnas.89.22.10915
- Henikoff S, Henikoff JG (1994) Position-based sequence weights. *Journal of Molecular Biology* 243:574-578. doi:10.1016/0022-2836(94)90032-9
- Horn BKP (1987) Closed-form solution of absolute orientation using unit quaternions. *Journal of the Optical Society of America A* 4:629-642. doi:10.1364/JOSAA.4.000629
- Jumper J, Evans R, Pritzel A, et al. (2021) Highly accurate protein structure prediction with AlphaFold. *Nature* 596:583-589. doi:10.1038/s41586-021-03819-2
- Krissinel E, Henrick K (2007) Inference of macromolecular assemblies from crystalline state. *Journal of Molecular Biology* 372:774-797. doi:10.1016/j.jmb.2007.05.022
- Chothia C (1976) The nature of the accessible and buried surfaces in proteins. *Journal of Molecular Biology* 105:1-12. doi:10.1016/0022-2836(76)90191-1
- Lee B, Richards FM (1971) The interpretation of protein structures: estimation of static accessibility. *Journal of Molecular Biology* 55:379-400. doi:10.1016/0022-2836(71)90324-X
- Mistry J, Chuguransky S, Williams L, et al. (2021) Pfam: The protein families database in 2021. *Nucleic Acids Research* 49:D412-D419. doi:10.1093/nar/gkaa913
- Paysan-Lafosse T, Blum M, Chuguransky S, et al. (2023) InterPro in 2022. *Nucleic Acids Research* 51:D418-D427. doi:10.1093/nar/gkac993
- Kabsch W (1976) A solution for the best rotation to relate two sets of vectors. *Acta Crystallographica A* 32:922-923. doi:10.1107/S0567739476001873
- Krebs WG, Gerstein M (2000) The morph server: a standardized system for analyzing and visualizing macromolecular motions in a database framework. *Nucleic Acids Research* 28:1665-1675. doi:10.1093/nar/28.8.1665
- Kyte J, Doolittle RF (1982) A simple method for displaying the hydropathic character of a protein. *Journal of Molecular Biology* 157:105-132. doi:10.1016/0022-2836(82)90515-0
- Mariani V, Biasini M, Barbato A, Schwede T (2013) lDDT: a local superposition-free score for comparing protein structures and models using distance difference tests. *Bioinformatics* 29:2722-2728. doi:10.1093/bioinformatics/btt473
- Müller CW, Schulz GE (1992) Structure of the complex between adenylate kinase from Escherichia coli and the inhibitor Ap5A refined at 1.9 Å resolution. *Journal of Molecular Biology* 224:159-177. doi:10.1016/0022-2836(92)90582-5
- Müller CW, Schlauderer GJ, Reinstein J, Schulz GE (1996) Adenylate kinase motions during catalysis: an energetic counterweight balancing substrate binding. *Structure* 4:147-156. doi:10.1016/S0969-2126(96)00018-4
- Neelamegham S, Aoki-Kinoshita K, Bolton E, Frank M, Lisacek F, Lütteke T, O'Boyle N, Packer NH, Stanley P, Toukach P, et al. (2019) Updates to the Symbol Nomenclature for Glycans guidelines. *Glycobiology* 29:620-624. doi:10.1093/glycob/cwz045
- Labesse G, Colloc'h N, Pothier J, Mornon JP (1997) P-SEA: a new efficient assignment of secondary structure from Cα trace of proteins. *Bioinformatics* 13:291-295. doi:10.1093/bioinformatics/13.3.291
- Needleman SB, Wunsch CD (1970) A general method applicable to the search for similarities in the amino acid sequence of two proteins. *Journal of Molecular Biology* 48:443-453. doi:10.1016/0022-2836(70)90057-4
- Oeffner RD, Croll TI, Millán C, Poon BK, Schlicksup CJ, Read RJ, Terwilliger TC (2022) Putting AlphaFold models to work with phenix.process_predicted_model and ISOLDE. *Acta Crystallographica D* 78:1303-1314. doi:10.1107/S2059798322010026
- Parsons J, Holmes JB, Rojas JM, Tsai J, Strauss CEM (2005) Practical conversion from torsion space to Cartesian space for in silico protein synthesis. *Journal of Computational Chemistry* 26:1063-1068. doi:10.1002/jcc.20237
- Pei J, Grishin NV (2001) AL2CO: calculation of positional conservation in a protein sequence alignment. *Bioinformatics* 17:700-712. doi:10.1093/bioinformatics/17.8.700
- Pintilie GD, Zhang J, Goddard TD, Chiu W, Gossard DC (2010) Quantitative analysis of cryo-EM density map segmentation by watershed and scale-space filtering, and fitting of structures by alignment to regions. *Journal of Structural Biology* 170:427-438. doi:10.1016/j.jsb.2010.03.007
- Pettersen EF, Goddard TD, Huang CC, Meng EC, Couch GS, Croll TI, Morris JH, Ferrin TE (2021) UCSF ChimeraX: structure visualization for researchers, educators, and developers. *Protein Science* 30:70-82. doi:10.1002/pro.3943
- Ryckaert JP, Ciccotti G, Berendsen HJC (1977) Numerical integration of the cartesian equations of motion of a system with constraints: molecular dynamics of n-alkanes. *Journal of Computational Physics* 23:327-341. doi:10.1016/0021-9991(77)90098-5
- Shannon RD (1976) Revised effective ionic radii and systematic studies of interatomic distances in halides and chalcogenides. *Acta Crystallographica A* 32:751-767. doi:10.1107/S0567739476001551
- Shoemake K (1985) Animating rotation with quaternion curves. *ACM SIGGRAPH Computer Graphics* 19:245-254. doi:10.1145/325165.325242
- Shrake A, Rupley JA (1973) Environment and exposure to solvent of protein atoms. Lysozyme and insulin. *Journal of Molecular Biology* 79:351-371. doi:10.1016/0022-2836(73)90011-9
- Shannon CE (1948) A mathematical theory of communication. *Bell System Technical Journal* 27:379-423. doi:10.1002/j.1538-7305.1948.tb01338.x
- Taubin G (1995) A signal processing approach to fair surface design. *Proceedings of SIGGRAPH 95*:351-358. doi:10.1145/218380.218473
- Thompson JD, Gibson TJ, Plewniak F, Jeanmougin F, Higgins DG (1997) The CLUSTAL_X windows interface: flexible strategies for multiple sequence alignment aided by quality analysis tools. *Nucleic Acids Research* 25:4876-4882. doi:10.1093/nar/25.24.4876
- Tien MZ, Meyer AG, Sydykova DK, Spielman SJ, Wilke CO (2013) Maximum allowed solvent accessibilites of residues in proteins. *PLoS ONE* 8:e80635. doi:10.1371/journal.pone.0080635
- Thieker DF, Hadden JA, Schulten K, Woods RJ (2016) 3D implementation of the symbol nomenclature for graphical representation of glycans. *Glycobiology* 26:786-787. doi:10.1093/glycob/cww076
- Varadi M, Anyango S, Deshpande M, et al. (2022) AlphaFold Protein Structure Database: massively expanding the structural coverage of protein-sequence space with high-accuracy models. *Nucleic Acids Research* 50:D439-D444. doi:10.1093/nar/gkab1061
- Varki A, Cummings RD, Aebi M, Packer NH, Seeberger PH, Esko JD, Stanley P, Hart G, Darvill A, Kinoshita T, et al. (2015) Symbol Nomenclature for Graphical Representations of Glycans. *Glycobiology* 25:1323-1324. doi:10.1093/glycob/cwv091
- Wang W, Jüttler B, Zheng D, Liu Y (2008) Computation of rotation minimizing frames. *ACM Transactions on Graphics* 27:1-18. doi:10.1145/1330511.1330513
- Xu J, Zhang Y (2010) How significant is a protein structure similarity with TM-score = 0.5? *Bioinformatics* 26:889-895. doi:10.1093/bioinformatics/btq066
- Zemla A (2003) LGA: a method for finding 3D similarities in protein structures. *Nucleic Acids Research* 31:3370-3374. doi:10.1093/nar/gkg571
- Zhang Y, Skolnick J (2004) Scoring function for automated assessment of protein structure template quality. *Proteins* 57:702-710. doi:10.1002/prot.20264
