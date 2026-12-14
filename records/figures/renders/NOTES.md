# Render figures: what each image shows

All 3D pictures come from the dashboard's own viewer, rendered in headless Chromium on the RTX 5080. The viewer is
web/view.html + volume.js + modelview.js, or the Fit model page (modelreport.js). On WSL Chromium reaches the GPU only
with `GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA`; without it, it falls back to llvmpipe.

The renders used a scratch copy of the project, never the original: the catalog plus jobs 094, 095, 103, 104 and
data/104. The job's unsaved model-edit draft was left out of the copy, so the page shows the saved job's numbers. The
user's project was only read.

Scripts in this folder:
- `viewshot.py`: standalone view of a view spec, with optional path tracing.
- `model_page.py`: the Fit model page, posed.
- `model_sheet.py`: orientation contact sheets.
- `compose_bgal.py`: lays out figure 1.
- `tm_ribosomes.py`: figure 2.

## Data for figures 1 and 3

Beta-galactosidase from EMPIAR-10204 (the RELION tutorial movies), processed in Celeris (the project of the
RELION-tutorial run).

- **Map:** Refine3D job 094, then DensityModify 103.
  - 094: D2, 4,317 particles (3,885 used), box 256 at 1.2445 A/px, corrected masked FSC 0.143 = 2.95 A.
  - Sharpen 095 on 094: B -95 A^2, local resolution median 2.75 A.
  - 103: cross-validated FSC 2.77 A, from 2.98 A for the input.
- **Model:** FitModel 104. PDB 6DRV (4 chains, 4,096 residues, 32,888 atoms), global search, then `morph: refine`
  against the full map.

Numbers from job 104's summary:
- **Hand.** The fit cc is 0.736 in the map's mirror image and 0.088 in the map as it is: maps 094 / 103 have the wrong
  hand. The model sits in the hand-flipped map the job writes (map_fitted_into.mrc), and that is the map the images
  show. The fit is "unique" (the next solution is 41.3 sigma below).
- **Map-model FSC:**
  - 0.5: 2.84 A (masked 2.84 A).
  - 0.143: 2.77 A (masked 2.70 A).
  - Half maps, corrected 0.143: 2.84 A in the model mask.
- **CC and Q:**
  - CC_mask 0.856 (0.778 for the rigid fit before refinement), CC_volume 0.839, CC_peaks 0.820.
  - Mean Q 0.571 (median per residue 0.590; expected at 2.77 A: 0.564). 87 residues have Q < 0.3.
  - Atom inclusion 0.993.
- **Geometry:**
  - Ramachandran favoured 99.0 %, outliers 0.10 % (4 residues).
  - Rotamer outliers 0; clashscore 0.
  - Bond RMSD 0.0045 A, angle RMSD 0.98 deg.
  - EMRinger 4.66; CaBLAM outliers 2.1 %.
- **Cross-validation** of the procedure (a fit to half map 1): FSC_work 0.5 = 2.98 A, FSC_free = 3.01 A.
- **Time:** FitModel took 185 s on one RTX 5080, of which the search took 86 s.

## bgal_fit.png (figure 1, two panels)

**(a)** The map as a solid surface coloured by per-residue Q-score.
- Map: job 104's map_fitted_into (DM map 103, mirrored), at 3 sigma (rmsd over the shown cube), view load size 384.
- Colouring: `map_by_model` (each point takes the colour of the nearest atom), with the model coloured by Q.
- Look: viewer style "paper", simple lighting.
- Colour bar: Q 0.1 (red) to 0.45 (amber) to 0.8 (blue), the viewer's fixed Q range (modelgeom.js RANGE.q / ramp).
- What it shows: the core of the tetramer is blue-grey (high Q), surface loops are amber, the most mobile loops red.
- Spec: spec_bgal_q.json.

**(b)** Close-up of chain A residues Phe61-Ala62-Trp63, part of a beta strand.
- Per-residue scores: Q 0.611 / 0.617 / 0.615, CC 0.90 / 0.92 / 0.88.
- Model: these three residues in sticks, element colours; the rest of the model hidden.
- Map: mesh at 4.5 sigma (rmsd over the shown cube), unsmoothed, size 384, zoned to 2.4 A of these residues.
- Spec: spec_bgal_close.json. Run viewshot.py with
  `--js "async cv => { const m = cv.model; m.set({context: 'off', nbr_a: 0}); const r = m.state.hi; m.focus(r, {span_a: 20, animate: false}); m.zone({on: true, scope: 'near', around: r, radius_a: 2.4, n: 1}); }" --turns '[[0,240,0]]'`.
- The left 22 % of the close-up is cropped to frame the residues; this also removes one stray mesh fragment.

## viewer.png (figure 3, the model viewer)

A screenshot of the dashboard's Fit model page for job 104. Dark theme, 1800 x 1100 CSS px at 2x, cropped to the job's
area. Features visible:

**3D scene (modelview.js)**
- Ribbon of the model.
- The residue in focus (A Trp63, labelled) and its neighbours in sticks, coloured by per-residue Q.
- The map as a mesh (the viewer's Coot look) within a 10 A map radius of the view's centre, at 2 sigma of the map's rmsd (0.0343).

**Bar above the scene**
- Model style (Ribbon / Sticks / Trace / Off) and density style (Solid / Transparent / Mesh).
- Map radius, Slab, go to residue, Back, Show all.
- Map chooser (this job's map), with a B-factor sharpen / blur slider and "refine in it".
- "+ Map" to overlay a second map, with its own level in sigma.
- Markers for cis peptides, Ramachandran outliers and rotamer outliers (cis 32, Rama 4, rotamers 0).
- Threshold slider with the clean level, two rows of sigma buttons (the cube's and the map's), and the enclosed volume
  and mass (316 k A^3 = 261 kDa).

**Per-residue strip under the view**
- Q and CC along the sequence for the four chains, with the chosen residue marked (A 63 TRP: Q 0.61, CC 0.88, B 11).
- Chain chooser and stepping.

**Right panel**
- Inspect and edit model (opens Exemplar).
- Numbers, including:
  - the warning that the model fits the mirrored map;
  - fit correlation 0.736 against 0.088 for the other hand;
  - confidence "unique", rotation / shift and time;
  - map-model FSC 0.5 = 2.84 A.
- Buttons: Explain, Interfaces, Ligands, Unexplained.
- Tabs: Solutions 12, To check 214, Display, Plots. "To check" is open, showing:
  - categories: Whole model 3, Rama 4, Rama allowed 36, CaBLAM 84, C-alpha geometry 44, cis 12, cis-Pro 20, Angle 20,
    Density 75;
  - the whole-model Rama-Z items (whole 3.76, sheet 2.68, loop 2.61), each with its suggested fix.

Not shown: half maps and difference maps. The page can overlay a second map through "+ Map", and an Unexplained density
job (105) exists for this model, but neither is open in this picture.

## viewer_rt.png (figure 3, path traced)

The viewer's progressive path tracer: volume.js's ray tracer with modelview.js's sceneTracer, so the map and the model
are traced as one scene.
- How it was made: `viewer.setGraphics({raytrace: 'progressive'})`, then exported with `snapshotAsync` after 512 samples.
  12 s on the RTX 5080 at 3000 x 2000 px; the result is trimmed.
- Map: job 104's map_fitted_into as an opaque surface at 3 sigma, zoned to chain A (3 A about its atoms).
- Model: chains B, C and D of the fitted 6DRV model as ribbons in the viewer's chain colours.
- Look: style "paper", white background.
- Spec: spec_rt.json, plus the zone `{scope: 'chain', chain: 'A', radius_a: 3}` set through `--js`.

## tm_ribosomes.png (figure 2)

**Source.** No TemplateMatch *job* for EMPIAR-11544 was available to render from. The figure is drawn from a run of the same
search code outside a project (`scripts/tm2d_audit.py run`, low-rank sieve), so the caption should not call it a
"TemplateMatch job". It was rendered on the workstation that holds the data (CPU, matplotlib, Celeris light theme), and
only the PNG was brought here. Script: tm_ribosomes.py.

**Data.** EMPIAR-11544 (Lucas & Grigorieff 2023), image 111: a yeast lamella, 5,760 x 4,092 px at 1.06 A, 300 kV,
with the CTF from Celeris's MotionCtf.

**Search.** 2D template matching (TemplateMatch defaults, fast mode) with the cisTEM 60S template from PDB 6Q8Y:
- 3.5 A, angular steps 2.5 deg / 1.5 deg, 13 defocus planes over +-1,200 A, C1.
- Diameter 341.7 A, sieve_energy 0.98.
- 20,592,000 orientation x defocus trials per pixel.

**Result.**
- Automatic threshold z >= 7.724 (one expected false pick per micrograph).
- 585 picks kept of 2,610 candidates; z 7.73 - 14.11 (median 9.73).
- Depth about the ice plane fitted to the picks: -589 to +546 A (5-95 %), -1,119 to +1,240 A overall. The plane is
  tilted 6.3 deg.
- 45.1 s for this image on an RTX PRO 4000 Blackwell.

**Panels.**
- (a) The whole micrograph (binned 8x, 30 A low-pass) with all 585 picks as dots coloured by depth. Blue is higher in
  the ice (toward the source), red is lower (nearer the objective). The colour bar runs from -700 to +700 A; picks
  beyond that take the end colours. The amber box marks panel b.
- (b) A 136 x 165 nm zoom (binned 2x, 12 A low-pass). Each of its 66 picks is drawn as the outline of the 60S template
  projected at the pick's refined pose, in the same colours. It shows a dense field of ribosomes at different depths,
  overlapping in projection.
