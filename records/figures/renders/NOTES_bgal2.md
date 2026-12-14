# beta-galactosidase, a new Celeris run (2026-11-17): numbers, figures and how they were made

Rerun (2026-11-27): the chain was run again at bf535b1b, after the 2026-11-25 change of the refinement mask (1767a42a):
"Rerun (bf535b1b, 2026-11-27)" at the end (records/benchmarks/postfix-rerun.md). The figures and the
numbers below describe the 2026-11-17 run that they show and stay as recorded. The Celeris times are being re-measured
on current code.

## Data and run

- Data: the RELION tutorial movies (EMPIAR-10204 subset): 24 K2 TIFF movies, 24 frames, 0.885 A/px, 200 kV, Cs 1.4 mm,
  30.6 e/A^2, gain reference. Downloaded afresh on the workstation (no copy was found there), checked by SHA-256 against
  celeris/tutorial.py.
- A new project of our own, Celeris commit 2397d41, driven through the Python API (one job after the other from the
  project queue, GPUs from the machine's GPU ledger; the machine was shared with other jobs).
- GPUs: RTX PRO 4000 Blackwell (24 GB) for jobs 002-012; RTX PRO 6000 Blackwell Max-Q for 013, 015-017; RTX PRO 4000 for
  014 (whichever slot the ledger gave). The README row was measured on one RTX 5080.
- Recipe: the job chain of the README / docs/results.md end-to-end row (docs/benchmark-bgal-movies.md, the reference
  project's jobs 002-010 and 038-042), with the settings that run named, everything else the current defaults:
  MotionCtf (preset "Match RELION (TIFF, flip y)") -> Pick blob 150 A, threshold 0.15 -> Extract 384 px -> 96 px
  (3.54 A/px) -> Class2D K 50 -> Select -> InitialModel D2 -> Extract re-centred on the initial model, 360 px -> 256 px
  (1.2445 A/px, 319 A box) -> Refine3D D2, mask auto -> Polish -> Refine3D -> CtfRefine -> Refine3D -> DensityModify ->
  FitModel 6CVM (morph refine).
- Differences from the reference run, not tuned:
  - Select mode auto (autoselect.py, 15 of 44 classes, 5,753 particles). The reference run's 19 classes were chosen by
    hand; class numbers of a new Class2D do not carry over.
  - The picker at threshold 0.15 now keeps 11,195 picks (8,731 in the reference run): the picker changed since.
  - Current defaults: Refine3D local regularisation on, drop_frac 0 (0.1 then), CtfRefine with the optics fits (beam tilt
    0.038 mrad, magnification anisotropy 0.38 %, applied: held-out gain 0.38 %, z 16.8) where the reference run fitted
    defocus only.

## Jobs, times, numbers

Times are each job's own run time (job.json run_started -> run_finished); waits for a free GPU are not included (the
first Pick waited about 2.5 min for a ledger slot).

| job | type | time (s) | result |
|---|---|---|---|
| 001 | Import | 0.1 | 24 movies |
| 002 | MotionCtf | 52.4 | 24 micrographs |
| 004 | Pick | 11.3 | 11,195 picks |
| 005 | Extract | 5.5 | 11,195 particles, 96 px |
| 006 | Class2D K 50 | 76.6 | 44 classes kept, best 7.8 A |
| 007 | Select auto | 2.4 | 5,753 particles (009: the rejected classes, made by the Select) |
| 008 | InitialModel D2 | 159.5 | 7.08 A (Nyquist of its working box) |
| 010 | Extract re-centred | 12.5 | 5,126 particles, 256 px, 1.2445 A/px |
| 011 | Refine3D | 82.0 | 3.01 A (2.995 A interpolated), unmasked 3.98 A |
| 012 | Polish | 63.9 | median track rms 0.42 A |
| 013 | Refine3D | 50.1 | 3.01 A (2.979 A interpolated), unmasked 3.89 A |
| 014 | CtfRefine | 33.0 | 5,106 particles, median abs. defocus change 18.9 A; optics applied |
| 015 | Refine3D | 47.8 | **2.90 A (2.882 A interpolated)**, unmasked 3.84 A, 5,105 particles |
| 016 | DensityModify | 64.7 | 2.63 A cross-validated (input 2.90 A) |
| 017 | FitModel 6CVM | 177.3 | cc 0.776, unique, hand correct, morph refine |

- Movies to the final map (002-015): 597 s = 10.0 min of job time.
- With density modification and the fitted, validated model: 839 s = 14.0 min.
- README / docs/results.md: 2.92 A (2.90 A interpolated), 13.3 min on one RTX 5080. This run: 2.90 A (2.88 A
  interpolated), 10.0 min of job time on RTX PRO 4000 / 6000 Blackwell cards, so it reaches the README's number. The
  unmasked crossing is 3.84 A here against 3.70 A in the benchmark record, with 5,105 particles against 4,317 / 3,885.
  This is one run; differences of about 0.05 A are FSC noise.

Job 015 (Refine3D, final):
- corrected masked FSC 0.143 = 2.90 A (2.896 A shell, 2.882 A interpolated, RELION's rule); tight mask 2.90 A, loose
  mask 3.15 A, spherical mask 3.54 A, no mask 3.84 A.
- Sharpened: B -52.8 A^2 (automatic; the job warns that the Guinier plot is curved: -19 A^2 over the lower half, -74 A^2
  over the upper half); FSC 0.5 at 3.43 A.
- Local resolution (windowed FSC): median 2.90 A, 5-95 % 2.57-5.87 A.
- Directional FSC: cFAR 0.73, sphericity 0.975, 2.77-3.16 A by direction.
- Half sets verified independent (references shared only to 10.0 A).

Job 016 (DensityModify on 015): cross-validated FSC 0.143 = 2.63 A (input 2.90 A); B -51.9 A^2.

Job 017 (FitModel, PDB 6CVM, 4 chains, 37,062 atoms, global search, then morph refine against the full map):
- **Hand:** correct. Fit cc 0.776 in the map as it is, 0.135 in its mirror image (hand z 28.0); the map was not flipped.
  (flip_y in MotionCtf makes the TIFF frames match RELION's; the ab initio hand is still arbitrary in general.)
- Fit unique: the next distinct solution is 28.6 sigma below; search 47.6 s.
- Map-model FSC (model mask): 0.5 at 2.66 A; 0.143 at 2.63 A (masked 2.57 A). Half maps in the model mask: corrected
  0.143 = 2.49 A.
- CC_mask 0.870 (0.770 for the rigid fit before morph), CC_volume 0.861, CC_peaks 0.854, CC_box 0.868.
- Mean Q 0.592 (expected at 2.63 A: 0.591; per-residue median 0.572; 1,406 of 8,298 residues, waters included, below
  0.3). Atom inclusion 99.9 %, backbone 100.0 %.
- EMRinger 4.59 (79.6 % of 2,604 scanned side chains rotameric at the peak).
- Geometry (Celeris's own validation, modelval; the MolProbity criteria, not the MolProbity program):
  Ramachandran favoured 99.12 %, outliers 0 (0.00 %); rotamer outliers 3 of 3,492 (0.09 %); all-atom clashscore 3.23
  (207 clashes, 31,192 H placed); CaBLAM outliers 1.94 %; C-beta outliers 0; bond / angle rmsZ 0.26 / 0.49 (bond RMSD
  0.0043 A, angle RMSD 0.98 deg after the morph); cis peptides 12 (+20 cis-Pro); Rama-Z whole 3.94 +- 0.15.
- Cross-validation of the morph procedure (a fit to half map 1): FSC 0.5 work 2.82 A, free 2.87 A; CC_mask work 0.885,
  free 0.871.

## Figures

All 3D pictures come from Celeris's own viewer (web/view.html + volume.js + modelview.js, or the Fit model / Refine3D
job pages), served read-only by celeris.render's view-only server on the workstation that holds the data, in headless
Chromium over ANGLE / EGL on the NVIDIA driver. Only the PNGs were brought back. Colours: the dashboard's palette
(web/project.html, plotstyle.py); type: Atkinson Hyperlegible Next. Everything set per page (spec, setGraphics, model
calls, init-script hooks); no code default was changed.

The matte material used by every path-traced picture (bgal2_shot.py MATTE): rtRoughness 1, rtReflectivity 0, specular 0,
rtLightSize 0.35, rtEnvironment 1.15, rtBounces 2; 512 samples. The tracer renders at most 4 Mpx.

### bgal_map.png

Caption: **beta-galactosidase from 24 movies, drawn by Celeris's path tracer.** (a) The density-modified map (job 016,
2.63 A cross-validated) coloured by chain of the fitted 6CVM model (each surface point takes the colour of the nearest
atom): chains A-D in the dashboard's job-kind colours (#2fb8a8, #a2c548, #4d8ff0, #9d7ff2). (b) The sharpened map of
the final refinement (job 015, 2.90 A, B -52.8 A^2) seen from nearly the same direction, coloured by local resolution from 2.6 A
(dark ice cyan) through ice cyan and amber to 3.5 A and coarser (coral). Both at 3 sigma (rmsd over the shown cube),
smoothed by one voxel by the viewer, isolated pieces hidden, matte material, soft light, silhouette edges, white
background. D2 symmetry. 3,697 x 1,813 px.

- Specs: spec_bgal2_chains.json (with `--chain-colors '#2fb8a8,#a2c548,#4d8ff0,#9d7ff2'`) and spec_bgal2_localres.json
  (with `--ramp '#0b6f7a,#3ccfe0,#f2b33d,#ee6267'`); `bgal2_shot.py PROJECT SPEC OUT --rt 512 --width 1600 --height 1100`
  (2,412 x 1,658 px each). Panel b's camera is the spec's; panel a's view turns differently with the model attached
  (map_by_model), so the two panels are not the same orientation exactly.
- Layout: `compose_bgal2_map.py CHAINS.png LOCALRES.png OUT.png`.

### bgal_detail_final.png (the close-ups; bgal_detail.png is an earlier, rejected version)

Caption: **Side chains in the density-modified map (job 016) with the refined 6CVM model, chain A, drawn in the style of
the TMV close-ups.** (a) Arg166 and Tyr392, a cation-pi contact (the guanidinium CZ 3.6 A from the ring's centre;
Q 0.70 / 0.68, CC 0.86 / 0.91); (b) Trp695 with
Leu694 and Leu696 (Trp Q 0.71, CC 0.91); (c) Tyr538 with Glu537 and Ala539 (Tyr Q 0.69, CC 0.92); (d) Trp456 with
Ile455 and Ser457 (Trp Q 0.71, CC 0.94). The map as a transparent ice-cyan (#3CCFE0) surface (transparency 0.8) at
0.0473 = 5 sigma of the map's rmsd over the shown cube (1.22 x its standard deviation within 2.5 A of the model),
zoned 2.0 A around the shown residues (the viewer's smooth zone weights), with silhouette edges; inside the zone,
surface pieces smaller than 5 % of the zone's largest piece are hidden (the same value in every panel: `--dust 0.05`); the model in sticks,
element colours with amber (#F2B33D) carbons, path traced by Celeris's path tracer (256 samples, matte). Aromatic rings
about 35 deg from face-on (Tyr392 50 deg, so the guanidinium beside its face stays visible). 3,200 x 3,520 px.

How it was made (the method of tmv_detail.png, NOTES_tmv.md), per panel with one camera:
- pass 1: the transparent zoned surface with the sticks, the viewer's regular renderer (the path tracer draws a map only
  as an opaque surface, as for TMV): spec_bgal2_site.json;
- pass 2: the sticks alone, path traced, against an empty map of the same box (one voxel 1, the rest 0; level 0.5;
  transparent background): spec_bgal2_site_sticks.json, graphics exposure 0.6, rtEnvironment 1.8 (so the amber reads
  as bright as in tmv_detail.png: median 220/183/75 vs 246/187/71 there);
- pass 2 alpha-composited over pass 1, untouched (no pixel edits); compose_bgal2_detail.py --tmv;
- locator: the same view, regular renderer, the sticks alone (empty map) with each residue in its own flat colour
  (spec_bgal2_site_locate.json, bgal2_site.py --locate); labels (Atkinson Hyperlegible Next, thin white halo) at the
  free spot nearest each residue's outer pixels, Tyr538 placed by hand beside its ring (`Tyr538@1190:470`).
- Script: `bgal2_site.py PROJECT SPEC OUT --res A:694,A:695,A:696 --focus A:695 --orient ring --span 16 --zone 2.0`
  (a: `--res A:166,A:392 --focus A:392 --orient ring --tilt 50 --span 22`). The view search
  (every turn about x then y in 10 deg steps, then a roll) prints `replay`; passes 2 and the locator take `--replay`.
  Turns used: a 330,340,-1.304; b 310,150,-0.008; c 320,350,-3.134; d 210,240,-2.220.
- Hide dust (`--dust 0.05`, surface pass only): the density as the zone shows it (zero + (v - zero) x zone weight, as
  modelview.js's shader) is split into 6-connected pieces above the level on the viewer's grid; pieces under 5 % of
  the largest are set to the map's zero in the page's copy of the map (the viewer's data texture), so they are not
  drawn; no image pixels are edited. Removed: a 1 of 3 pieces (1 voxel), b 5 of 6 (1 voxel each), c 7 of 8 (1-3
  voxels), d 4 of 5 (1-2 voxels); the largest pieces 34 / 72 / 64 / 79 voxels (two pieces of 34 and 32 in a, one per
  residue).
- Only the shown residues are in sticks and in the zone (bgal2_site.py replaces modelgeom.js nearResidues' answer with
  the --res list in the page; no code default changed).

Checked at 100 %: rings enclosed by the surface, no isolated specks left in any panel, no mesh or grid lines, no
overlapping atoms in the chosen views, each panel's content filling its panel, labels next to their residues and
legible at print width (Tyr538's placed by hand left of its ring: `Tyr538@560:400`), sticks in full colour on top of
the surface, white background, no shine. Left: the zone's cut edge shows where a residue meets a neighbour not shown
(bottom of d). The level was compared at 4 and 6 sigma and zone 2.0 / 2.4 A on panel c: 6 sigma loses the Glu537
carboxylate, 2.4 A adds neighbour density; 5 sigma / 2.0 A kept.

Earlier versions (rejected): sticks path traced with a ray-marched mesh multiplied over them (dotted mesh, grid-line
artifacts; bgal2_detail.py, compose two-image mode), then one regular render of the page's Coot mesh at half-voxel
sampling (bgal2_closeup.py, compose --single; a dense triangle wireframe, cluttered helix): figures/bgal_detail.png.
Also tried: the Na+ site A2005 (the ion sphere hides its density), the Mg2+ site A2002 (next to the absent 6CVM
ligand), helices 467-475 and 438-446 (side chains lost in the surface), the antiparallel strand pair 58-60 / 123-125
(too crowded), and the parallel strand pair Ala386-Arg388 / Tyr408-Val410 (mean Q 0.67): seen face-on its side
chains point out of the page and the pair fills a third of the panel; turned 45-90 deg about the strand axis the two
strands overlap. Replaced by the cation-pi pair (the best-ordered aromatic / Arg-Lys contact in chain A by the lower
Q of the two).

### viewer_light.png

Caption: **The Fit model page of job 017 (light theme).** The model (refined 6CVM) as a ribbon with the residues around
Trp695 in sticks coloured by per-residue Q, the map (job 016) as a mesh at 3.4 sigma within 8 A of the view's centre;
the per-residue strip (Q and CC along chains A-D, Trp695 marked: Q 0.71, CC 0.91); the Numbers panel (map-model FSC 0.5
2.66 A, CC_mask 0.870, mean Q 0.592, EMRinger 4.59, Ramachandran favoured 99.1 %, outliers 0.00 %, CaBLAM 1.94 %,
clashscore 3.23, rotamer outliers 0.09 %).

- The dashboard has only a dark theme. This picture is the page with its CSS tokens set to plotstyle.py's light theme
  in this page only (bgal2_page.py LIGHT_CSS, added as the page loads), the 3D view's background white (viewer
  setColors), the strip's chain colours swapped for the map figure's in the traces given to Plotly, and the mesh colour
  "cyan" through the page's own stored mesh setting. The Numbers panel was enlarged (the tabs below it hidden) and
  scrolled to "Fit to the map".
- The 3D view in this page is the regular renderer: a mesh cannot be path traced.
- `bgal2_page.py URL OUT.png --job 017 --residue "A 695" --sigma 3 --radius 8 --height 1100 --numbers "Fit to the map"
  --crop 274,113,1118,954`: 1,400 x 1,100 CSS px at 2x, cropped to 2,236 x 1,908 px.

### dashboard_refine3d.png (figure 3b, recaptured)

The Refine3D job page of job 015, made with dash3b.py exactly as NOTES_dash3b.md describes (dark theme, path traced on
black, matte, ice cyan), with this job's map and level:
`dash3b.py DIR full.png --job 015 --map j015_sharpened.mrc --scale 2 --height 1180 --smooth 0 --level 0.0317 --zoom 0.8
--dust 0.002 --rt 512 --pan '[0, 0.055]' --graphics (as NOTES_dash3b.md) --js HIDE`, ANGLE gl-egl on the workstation;
HIDE = `() => document.querySelectorAll('.vcard').forEach(c => { if (/Directional FSC|Angular distribution/.test(c.textContent.slice(0, 60))) c.style.display = 'none'; })`
(the evidence column then ends with the FSC card instead of a half-cut cFAR card). Cropped to x 538-2800, y 104 to
16 px below the 3D view's bottom edge = 2,262 x 2,149 px.

- Level 0.0317 = 3 x the map's rmsd over the box (0.01057); the page's own 3 sigma button reads 0.0205 (cube rmsd).
- Dust: 783 of 787 pieces, 1,366 voxels hidden.
- 512 samples in 9.1 s.
- The page shows: 2.90 A (FSC 0.143), 3.84 A unmasked, 2.90 A sharpened, B -52.8 A^2, 5,105 particles, D2; Checks:
  "Half sets verified independent. Half sets kept apart; references shared only to 10.0 A." (no more "Half-set record
  unavailable"); FSC curves (corrected 2.90, tight 2.90, loose 3.15, spherical 3.54, no mask 3.84 A). Not shown (card
  hidden): directional FSC cFAR 0.73, sphericity 0.975, 2.77-3.16 A.
- Caption numbers for docs/screenshots.md if this image replaces docs/assets/dashboard_refine3d.jpg: 5,105 particles,
  2.90 A (the old caption: 5,143 particles, 2.87 A; the previous panel: 3,885 particles, 2.95 A).

## Re-render with the rt-quality tracer (2026-11-17, main 9f08fcf5)

Made on the workstation from the same project (p/), code at main 9f08fcf5, ANGLE over EGL on an RTX PRO 4000 Blackwell.
Look everywhere: the tracer's default studio lights and filmic tone, matte (rtRoughness 1, rtReflectivity 0, specular 0),
the "poster" quality (2 bounces, denoiser 0.5). **Traced: yes** in every picture below: the scripts exit 3 unless the
export reports every sample and no fallback reason (viewshot.py, bgal2_site.py; dash3b.py prints TRACED from the page's
raytrace state).

- **bgal_map.png**: specs and colours unchanged (spec_bgal2_chains.json, spec_bgal2_localres.json), `viewshot.py --rt 1024
  --rt-quality poster --width 1600 --height 1100 --scale 2` (+ `--chain-colors` / `--ramp` as before); 1024 samples each,
  24.9 s / 63.1 s; compose_bgal2_map.py (now Celeris Figure Sans, plain zero). Improved: the old tracer drifted dark with
  samples (half-precision sums) and drew a bluish cast; the new one keeps the chain and ramp colours and the crevices.
- **bgal_detail_final.png** (reworked: longer stretches, a lower contour): three panels, **one
  traced render each** (transparent surface + sticks in the same trace; the old two-pass composite is gone):
  (a) the alpha-helix Ala466-Val478; (b) the beta-strand pair Thr120-Phe127 / Asn182-Leu189; (c) Gly548-Arg557
  (Phe549, Tyr552, Trp553, Phe556). The same settings in every panel: map job 016 at 3 sigma (0.0284; rmsd over the
  shown cube), zone 2.5 A around the shown residues, dust 0.2 inside the zone, transparency 0.8, no outlines (with a
  see-through surface the outlines come from the raster depth and ran beside the traced silhouette), carbons amber, 512 samples,
  1300 x 1000 CSS px at scale 2. `bgal2_site.py ... --res <list> --focus centre --zone 2.5 --dust 0.2 --rt 512
  --replay ax,ay,roll`; replays a 270,50,-0.7906; b 110,0,1.2350 (span 30 A); c 170,350,0.6613 (spans a 25, c 24 A).
  New in bgal2_site.py: `--focus centre` (the residue nearest the stretch's CA centroid), `--orient helix` (the
  stretch's ends farthest apart, horizontal), `--rt-graphics`, the trace check. Layout compose_bgal_stretches.py.
  Residue Q (job 017): helix 0.56-0.66 (mean 0.626), strands 0.52-0.67, c mean 0.636. Checked at 100 %: carbonyl bumps
  and the strand separation in b, rings enclosed in c; left: a few small isolated pieces of density at the zone's edge
  (the dust filter works on the viewer's grid; they are density within 2.5 A of the atoms) and the tracer's stochastic
  transparency gives slightly ragged silhouettes at 512 samples. Compared: 2.5 / 3.5 sigma (3.5 broke the main chain of
  the helix's ends), zone 2.8 A (more neighbour density).
- **dashboard_refine3d.png**: dash3b.py as before (job 015, level 0.0317, dust 0.002, zoom 0.8, pan) with `--angle
  gl-egl --rt 1024 --rt-quality poster --graphics '{"azimuth": 55, "elevation": 50, "exposure": 0.7, "key": 1.2}'`;
  1024 samples in 27 s; same crop (x 538-2800, y 104-2253). Exposure 0.7 because the studio rig on black left the map
  dark teal; the map now reads ice cyan.
- **viewer_light.png: kept.** Recaptured at 2 sigma with the page's zone 2.5 A around A 472 (helix 466-478; "Sticks
  within" 3, 4, 8 A), mesh colour Coot blue, four view turns: the page's zone carves around the residues within the
  sticks radius of the chosen one, not around a sequence stretch, so a buried helix at 2 sigma came out as a dense
  wireframe over its neighbours, less clear than the current Trp695 picture at 3.4 sigma. A longer-stretch version needs
  the page to take a residue range for its zone (modelview zone scope 'list' exists; the page has no input for it).
  The current page also lets the per-residue strip run under the Numbers column at this size.

### Last fixes (after a full-size check)

- **Dust rule, bgal_detail_final.png and tmv_detail.png (one rule, all five panels):** inside the zone, pieces of the
  surface (6-connected voxels of the zoned density above the level, on the viewer's grid) smaller than **50 A^3** are set
  to the map's zero in the page's copy, and so is every density voxel in the zone's box not within one voxel of a kept
  piece (the surface is density x zone weight, both interpolated, so voxels beside a cut edge still made detached specks
  between samples: the cause of the specks left at "5 % of the largest"). bgal2_site.py `--dust 0.2 --dust-a3 50`
  (`--dust-a3` overrides the share). Grid voxels 1.928 A^3 (beta-gal: limit 25.9 voxels) and 0.763 A^3 (TMV: 65.6
  voxels). Removed: helix 35 of 36 pieces, strands 35 of 37 (kept 186 + 178 voxels, the two strands), panel c 29 of 30;
  TMV a 66 of 67, b 36 of 38. Re-rendered at the same cameras: beta-gal 512 samples, TMV 1,024; traced: yes in all five.
  No pixel edits. tmv_detail.png now comes from bgal2_site.py (which took tmv_site.py's `--carbons`), wrapper
  tmv/site3.sh, same replays / spans / zone 2.8 A / 1.8 sigma as the earlier version; compose_tmv2.py unchanged.
- **viewer_light.png = Fig. 4, re-captured in the Studio** (main 8992cad1; studioshot.py, scene spec_fig4_studio.json,
  applied through window.celerisStudio.apply, not saved to the project): the Fit model job 017's model hidden except the
  helix Ala466-Val478 in sticks (carbons amber), the density-modified map 016 as a mesh (Coot blue #2563d0) at 2 sigma
  (rmsd over the shown cube), zoned 2.5 A around A:466-478 (the Studio's map zone), the view focused on the selection
  (the Selection tab's Focus) and turned 90 deg about y (helix side-on). Light page theme, the Studio's Load / Objects /
  Selection panels visible. The 3D view path traced in the page: 512 of 512 samples, poster preset, matte, no fallback
  (TRACED). 1,500 x 1,000 CSS px at scale 2 (3,000 x 2,000 px). Served from a neutral link to the project so the page's
  header shows "<tmp>/beta-galactosidase" instead of the workstation path. Helix 466-478 in job 017's report: mean Q
  0.626, mean CC 0.882 (the Studio page itself shows no Q / CC). Caveat: the Studio's mesh is contour lines across
  voxel planes (not a triangle mesh); traced, the lines are slightly stippled at 100 %.
- **viewer_light.png, second Studio capture (the mesh version was rejected: long straight mesh segments)**: the same scene with the map as a transparent ice-cyan surface (#3CCFE0, transparency 0.8) instead
  of the mesh: spec_fig4_studio.json. Map 016 at 2 sigma, zone 2.5 A around A:466-478, the figures' dust rule applied in
  the page (studioshot.py `--dust-a3 50 --dust-select A:466-478 --dust-radius 2.5`: 10 of 11 pieces removed, kept 888
  voxels; voxel 1.928 A^3), helix Ala466-Val478 in sticks (amber carbons), the rest of model 017 hidden, Focus on the
  selection, turned 90 deg about y, view distance x 1.2 (the density's left end had touched the view's edge). Light
  page, Load / Objects / Selection panels visible. Traced in the page: 512 of 512 samples, poster preset, matte, no
  fallback (TRACED, 9.1 s). 3,000 x 2,000 px. Job 017's report for 466-478: mean Q 0.626, mean CC 0.882.
- **viewer_light.png, third version (the one in use)**: the Fit model page of job 017 (light theme, as bgal2_page.py),
  not the Studio: it shows the viewer with its validation - the Numbers panel ("Fit to the map", model geometry) and the
  per-residue Q / CC strip. mrpage_shot.py (new): the beta-strand pair **Thr833-Trp842 / Phe850-Asp859** (His840,
  Trp842, Phe850, Tyr856; not used in Fig. 9) in sticks (element colours, amber carbons), the rest of the model hidden
  (modelview reps), the density-modified map 016 as a transparent ice-cyan surface (transparency 0.8) at 0.0284 = 3 sigma
  (rmsd over the shown cube; the page's 3 sigma button; its slider reads 3.4 sigma on its own rmsd), zoned 2.5 A around
  exactly those 20 residues (zone scope 'list'), the figures' dust rule (50 A^3 + one-voxel shell: 39 of 41 pieces
  removed, the two strands kept, 258 + 215 voxels). View: face-on to the sheet, strands horizontal (search over turns
  for the largest strand length x separation on screen, then a roll), the stretch centred (pan), span 34 A; Mark
  overlays off, the residue name tag hidden. Path traced in the page: 512 of 512 samples, poster preset, matte, key 1,
  ambient 1, exposure 0.6, no fallback (TRACED, 9.1 s). Page 1,600 x 1,150 CSS px at scale 2, cropped to the job area
  (CSS x 304-1600, y 44-1150: no top bar, no job list, so no path) = 2,592 x 2,212 px. The project is served from a
  link named beta-galactosidase. Region (job 017's report): mean Q 0.613, mean CC 0.881; local resolution (job 015's
  map at the CAs) median 2.74 A, as chain A (2.74 A). Tried: 2 sigma (one envelope), tilts of 40 deg about the strand
  axis (strands overlap), the Studio mesh (straight-line artefact).
  Final framing: span 30 A and the stretch's CA centroid 15 px right / 50 px above the view's
  centre (`--span 30 --shift 15,-50`): the carved density spans 82 % of the 3D view's width, centred (bbox centre at
  0.48 / 0.51 of the view). Same camera direction, level, carve, dust, 512 samples (TRACED). Contour labels: 0.0284 =
  3.0 x 0.00947, the rmsd of the map's values over the shown 198^3 cube (246 A) when the 3 sigma button is pressed
  (modelreport.js sigmaOf, from the page's 8-bit copy); the slider's "3.4 sigma" divides the same level by the rmsd
  recomputed from that copy at capture time, 0.00824, after the figure's dust rule set 7,613 voxels of the copy to the
  map's zero.

### Fourth round (2026-11-17): sharper panels, the density-modified map

- **bgal_map.png**: the same specs with `"smooth": false` (the page smoothed both maps by one voxel before; smooth_a 0
  now), each panel the overview above a close-up from the same direction (zoom x2.5, orthographic, 1,100 x 1,100 CSS px;
  compose_gallery.py, then compose_bgal2_map.py). 1024 samples, traced: yes (all four renders). (a) DM map 016 by chain;
  (b) sharpened 015 by local resolution, 3 sigma as before.
- **bgal_detail_final.png = sharpened vs density-modified**: the three stretches of the previous version, each in the
  sharpened refinement map (job 015, 2.90 A; left) and the density-modified map (job 016, 2.63 A cross-validated;
  right), same cameras, both at 3 sigma of their own map (rmsd over the shown cube: 0.0335 for 015, 0.0284 for 016),
  zone 2.5 A, the 50 A^3 dust rule, transparency 0.8, smoothing off (smooth_a 0 in the page). 512 samples each, traced:
  yes (all six). Specs site_015.json / site_016.json (the model 017 placed on each map); compose_bgal_compare.py (right header "Density-modified map, 2.63 A (cross-half FSC)", the paper's term; recomposed from the same renders, only the header pixels changed).
- **viewer_light.png**: the same page and region, the 3D view larger: the Numbers column narrowed to 19 rem (page CSS),
  page 1,500 x 1,350 CSS px, cropped to the job area (2,414 x 2,600 px); sticks radius 0.5 A (modelview.js stickR 0.35
  replaced in the served script for this page), surface transparency 0.65, span 30 A. 512 samples, TRACED.

### Round 5: bgal_detail_final.png = where density modification changes the map (2026-11-17)

Rule: per-residue Q-score (modelval.q_scores, the model reports' scorer, all heavy atoms) of model 017 chain A in the
sharpened refinement map 015 and the DM map 016 (scripts on the workstation: <work>/bgal/qcmp.py -> qcmp.json); every
continuous 8-10 residue window ranked by mean Q(DM) - Q(sharpened), non-overlapping, top first. Over chain A the gain
is small (median per residue +0.006, 5-95 % -0.042 to +0.046; median Q 0.603 -> 0.606); by local resolution (015's
localres at the CA): < 2.8 A +0.007 (686 res.), 2.8-3.2 A -0.003 (318), > 3.2 A +0.020 (17). Top windows: Leu730-Ile737
0.266 -> 0.312 (3.44 A), Glu684-Gln693 0.442 -> 0.481 (3.06 A), Val244-Arg251 0.527 -> 0.567 (2.92 A), Trp570-Lys577
0.612 -> 0.644 (2.58 A). Rendered all three top windows in both maps at 3 sigma (each map's own rmsd over the cube) and
730 / 244 also at 2 sigma: a visible difference only in 684-693 (3 sigma: the main chain of Gln687-Ser690 has no
density in the sharpened map and continuous density in the DM map) and, weaker, 730-737 (2 sigma: both maps broken in
the middle; the sharpened map's density is in more and smaller pieces). 244-251: no visible difference at either level.
Figure: (a) 684-693 at 3 sigma (0.0335 / 0.0284), (b) 730-737 at 2 sigma (0.0224 / 0.0190); zone 2.5 A, 50 A^3 dust
rule, transparency 0.8, smoothing off, 512 samples, traced: yes (all four). The helix row is dropped.
Headers (compose_bgal_compare.py): "Sharpened refinement map, 2.90 A" / "Density-modified map, 2.63 A (cross-half FSC)"
(the paper's term for DensityModify's resolution); row labels give the range, contour, Q sharpened -> DM and the local
resolution.

### Round 6: panel b replaced (2026-11-19; the earlier panel b looked worse and its fit was doubtful)

**Leu730-Ile737, the fit.** Not a misplaced model: the morph moved it 0.2-0.4 A from the deposited 6CVM coordinates
(chain A median 0.45 A), the deposited model placed rigidly has the same low Q there (0.02-0.46 per residue, both maps),
and the four chains agree (the map is D2-symmetrised, so the copies sample the same density). It is a weakly ordered
surface loop: deposited B 96-111 A^2 (733 / 735 the highest in chain A; chain median 66.5), the fewest neighbours in
the chain (CA atoms within 10 A: 8-11 against a median of 20, lowest 1-4 %), local resolution 3.1-4.3 A (chain A median
2.74 A); at the DM map's 3 sigma 0-50 % of the backbone atoms of 731-735 lie inside the density (at 2 sigma 25-100 %).
Ranking windows by the Q gain alone picked it because a small change on a low Q is a large share; neither map supports
a model there, so the panel showed backbone in empty density.

Rule (written before any render; scripts on the workstation: <work>/bgal/qall.py -> qall.json, rank.py): per-residue Q
(modelval.q_scores, heavy atoms) of model 017 in maps 015 and 016, all four chains; the share of each residue's heavy
and backbone atoms at or above 3 sigma of each map (0.0335 / 0.0284, rmsd over the shown cube as in round 5). Windows
of 8-10 consecutive residues in any chain with mean Q(DM) >= 0.5, every residue's Q(DM) >= 0.4, every backbone atom
(N, CA, C, O) and >= 75 % of each residue's heavy atoms inside the DM map's 3 sigma surface; ranked by mean
Q(DM) - Q(sharpened), non-overlapping by residue number (the copies are the same density) and not overlapping panel a
(684-693); the top 3 rendered in both maps at 3 sigma with panel a's conventions. Pass: at 100 % a visible
improvement (a broken main chain or side chain continuous in the DM map) with the model in density in the DM map;
otherwise the figure keeps panel a only. 595 windows pass the filter; top (non-overlapping):

| window | Q sharpened -> DM | dQ | backbone in 015's 3 sigma (mean / lowest residue) | local res. (median) |
|---|---|---|---|---|
| A Trp570-Lys577 | 0.612 -> 0.644 | +0.032 | 0.94 / 0.75 | 2.58 A |
| D Met603-Asp610 | 0.612 -> 0.635 | +0.023 | 0.97 / 0.75 | 2.54 A |
| A Glu619-Phe626 | 0.626 -> 0.645 | +0.019 | 0.94 / 0.75 | 2.58 A |
| B Ala541-Ala550 | 0.600 -> 0.618 | +0.019 | 0.93 / 0.75 | 2.61 A |

Where the model fits well the gain is small (+0.02-0.03; panel a's 684-693, mean Q(DM) 0.481, would not pass the
filter itself).

Renders (bgal2_site.py through site2.sh, code 8992cad1, as round 5): span 26 A (panel a's span, matched by its bounding
box), `--focus centre --orient helix` in the DM map, the same `--replay` in the sharpened map; zone 2.5 A, `--dust 0.2
--dust-a3 50`, transparency 0.8, smoothing off, 1300 x 1000 CSS px at scale 2, levels 0.0335 / 0.0284 (3 sigma), 512
samples, traced: yes (all six). Replays: 570-577 0,40,2.0750; D 603-610 320,300,1.5754; 619-626 230,60,0.1922.
Judged at 100 %:
- A Trp570-Lys577: main chain and every side chain enclosed in both maps; the DM surface is slightly smoother, nothing
  broken in the sharpened map becomes continuous. No visible improvement.
- D Met603-Asp610: both continuous over Met603-Phe608; at the C-terminal turn (Ala609-Asp610) the DM map is split into
  two pieces where the sharpened map is one. Not better.
- A Glu619-Phe626: main chain continuous and Phe626's ring enclosed in both; the DM map lacks one detached piece of
  neighbouring density below the helix that the sharpened map shows. No change a reader would read as improvement.
Verdict: none passes. Where the model fits well (Q ~0.6, local resolution ~2.6 A) both maps already show it and the Q
gain (+0.02-0.03) does not show at 3 sigma. **bgal_detail_final.png = panel a only** (Glu684-Gln693, the round-5
renders unchanged): compose_bgal_compare.py, which now writes no panel letter for a single row; row label
"Glu684-Gln693, chain A, 3 sigma (Q 0.442 -> 0.481; local resolution 3.06 A)"; 3,830 x 1,204 px.

## Rerun (bf535b1b, 2026-11-27)

Why: 1767a42a (2026-11-25) gives each half reference the dynamic mask of its own map and adds a second leakage
correction to the corrected masked FSC; the maps above (jobs 015-017) predate it. The recorded driver ran the chain
again at bf535b1b on one RTX PRO 6000 Blackwell Max-Q (quality only). Q by the round-5 rule (modelval.q_scores, heavy
atoms, mean of per-residue means, chain A 684-693), which gives 0.4416 / 0.4815 on the recorded files. The new map came
out in the other hand (FitModel hand_flipped; the ab initio hand is arbitrary), so Q is computed in the mirrored maps.

| Value | 2026-11-17 run (shown in the figures) | bf535b1b |
|---|---|---|
| Select auto | 5,753 | 5,199 |
| Refine3D final (corrected masked FSC 0.143) | 2.90 A (2.882 interpolated), 5,105 particles | 2.92 A (2.914), 4,637 particles |
| DensityModify, cross-validated FSC 0.143 | 2.63 A | 2.68 A |
| Q, chain A Glu684-Gln693, DM / sharpened | 0.481 / 0.442 | 0.460 / 0.437 |
| FitModel cc / CC_mask after morph | 0.776 / 0.870 | 0.769 / 0.877 |

Control before that change (1ca9d6be, RTX PRO 4000): Select 5,439, 4,841 particles, Refine3D 2.92 (2.914), DM 2.66 A, Q 0.459 /
0.415: the particle count depends on the card and run as well as on the code. A text that reports this map as a result
gives these values beside the run drawn; captions and alt texts keep the 2026-11-17 numbers. Details:
records/benchmarks/postfix-rerun.md (section E).
