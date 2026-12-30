# Map gallery (figure 1, maps.pdf): what each panel shows

Five Celeris maps of public data, drawn by the dashboard viewer (web/view.html + volume.js) with its progressive path
tracer, through `viewshot.py`, in headless Chromium on an RTX 5090 (ANGLE over EGL, `--angle gl-egl`). Each map was
rendered on the workstation that holds it, from a scratch copy of the project catalog and the one job folder (the
original projects were only read); only the PNGs were brought here. They replace the ChimeraX renders of
docs/assets/fig/maps_strip.webp (same maps, same order). make_figures.py `fig_maps` lays them out from gallery/*.png.

## Common settings

- Material: matte. `--graphics '{"rtRoughness": 1, "rtReflectivity": 0, "specular": 0, "rtBounces": 2,
  "ambient": 0.6, "key": 1.3, "rtEnvironment": 0.8, "rtLightSize": 0.25}'` (a large soft key light; occlusion from the
  traced bounces). No outlines. Style clay, lighting soft, white background, load size 384.
- Path tracing: `--rt 1024` (1024 samples per pixel), canvas 2000 x 2000 px (1400 CSS px x 2, clamped by the viewer),
  then trimmed to the object with a 3 % margin. Panels are 1233 - 1962 px wide.
- Level: in sigma = the map's rmsd over the shown cube (the model page's sigma buttons).
- Dust: `--hide-dust F` removes pieces of the surface (6-connected voxels above the shown level) smaller than F x the
  largest, in the page's copy of the map. The server's own dust removal works at the map's clean level only.
- Local resolution: the viewer's local-resolution colouring (the job's localres map), with the ramp replaced in the page
  by `--ramp '#3ccfe0,#f2b33d,#ee6267'` (ice cyan = finest, amber, red = coarsest; linear over the range given).
- Single-colour maps: dashboard job-kind / accent colours (2D #4d8ff0, amber #f2b33d, map #de6fb6).
- Specs: spec_gallery_<short>.json (job references are the job numbers of each map's own project).

Command (one panel):
`python viewshot.py PROJECT spec_gallery_X.json X.png --angle gl-egl --width 1400 --height 1400 --scale 2
 --ramp '#3ccfe0,#f2b33d,#ee6267' --hide-dust F --rt 1024 --graphics '<above>'`

## Panels

| short | data set | Celeris job | particles | resolution (job summary, corrected masked FSC 0.143) | map drawn | level | colouring | dust F |
|---|---|---|---|---|---|---|---|---|
| cb1 | CB1-Gi, EMPIAR-10288 | Refine3D 042 (after polishing), C1 | 90,959 | 3.75 A | sharpened | 3.0 sigma | local resolution 3.2 - 5.2 A | 0.05 |
| t20s | 20S proteasome, EMPIAR-10025 | Refine3D 026, D7 | 10,063 | 3.29 A (3.10 A in the solvent mask) | map | 3.0 sigma | #4d8ff0 | 0.02 |
| mavs | MAVS filament, EMPIAR-10031 | helical Refine3D 008 | 10,847 segments | 4.26 A | sharpened | 3.0 sigma | local resolution 3.8 - 6.0 A | 0.01 |
| hiv | HIV-1 capsid lattice, EMPIAR-10164 (RELION 5 tutorial) | TomoRefine3D 094, C6 | 21,346 | 3.60 A | map | 2.6 sigma | #f2b33d | 0.02 |
| ribo | 70S ribosome in FIB-milled E. coli lamellae, EMPIAR-11983 | TomoRefine3D 241, C1 | 12,703 | 4.61 A | map | 2.6 sigma | #de6fb6 | 0.02 |

Views (spec camera): cb1 turned -90 deg about y (micelle up, G protein down), zoom 1.6; t20s -90 about x (side view),
zoom 1.2; mavs 90 about y then 60 about z (the filament on a diagonal), zoom 1.3; hiv -25 about x (the lattice face,
tilted), zoom 1.15; ribo as loaded, zoom 1.35.

Notes:
- cb1: maps 042 are in the other hand (as for the ChimeraX render, which mirrored them); the scratch copy's sharpened
  and local-resolution maps were mirrored in z before rendering. At 3.0 sigma the detergent micelle shows (red, 5 A and
  coarser); at 3.6 sigma it is gone but the receptor's helices break up.
- t20s, hiv, ribo: these jobs have no sharpened map; the refined map is drawn.
- The local-resolution colours are those of the job's localres map on the drawn surface; the colour bar range is the
  caption's.

## Re-render with the rt-quality tracer (2026-11-17, main 9f08fcf5), after feedback

Every panel was re-made so that the molecule is named from the thumbnail: colours by the fitted model's chains
(`map_by_model`, radius 3 A: each surface point takes its nearest atom's chain colour; density with no atom within 3 A
keeps the base colour). Each fitted model is a FitModel job in a scratch copy of the map's project (global search, hand
checked); the original projects were only read.

Tracer: `viewshot.py ... --rt 1024 --rt-quality poster --graphics '{"rtRoughness":1,"rtReflectivity":0,"specular":0}'`
(studio lights, filmic tone, Sobol, denoiser 0.5, 2 bounces; matte), 1400 x 1400 CSS px at scale 2, trimmed with a 3 %
margin. **Traced: yes**, every panel: viewshot.py now exits 3 unless the export reports all samples and no fallback
reason; each printed "TRACED: 1024 samples, denoised True" (RTX 5090, ANGLE over EGL, 16-32 s per panel). Scripts on the
workstation: gallery/rt2.sh (the call above), specs spec/<panel>_final*.json; `--chain-colors` (new in viewshot.py:
modelgeom.js CHAIN replaced in the page, as bgal2_shot.py).

| panel | run (job, particles, resolution) | model fitted (scratch job) | map drawn, contour | colours | view |
|---|---|---|---|---|---|
| cb1 | Refine3D 042, 90,959 particles (8 duplicates removed), C1, 3.75 A corrected masked FSC 0.143 (unmasked 4.27 A) | 6N4B, the project's own FitModel 043 (cc 0.796; the map is mirrored, so 042's maps were flipped in z with a one-voxel roll, matching 043's map_hand_flipped.mrc: cc 0.9995) | unsharpened map, 4 sigma (0.00886), dust 0.05 | receptor amber, Galpha ice cyan, Gbeta #4d8ff0, Ggamma #9d7ff2, scFv16 #b8bec6, micelle (no atom) #eef0f2 | turn [0, 90, -30], zoom 1.25: G protein in front, receptor helices up |
| t20s | Refine3D 026, D7, 10,063 particles (50 duplicates removed), 3.29 A (3.10 A in the solvent mask; unmasked 3.64 A) | 1PMA, FitModel 044 (cc 0.844, unique) | map, 3 sigma (0.0190), dust 0.02 | alpha rings amber, the two beta rings #4d8ff0 / #9dbff7 | side view [-90, 0, 0], orthographic |
| mavs | helical Refine3D 008, 10,847 segments, 4.26 A corrected masked (4.255 interpolated; unmasked 6.3 A) | - | sharpened, 3 sigma (0.0168), dust 0.01 | local resolution 3.8-6.0 A, ramp ice cyan / amber / coral | [0, 90, 90], orthographic: filament on a diagonal, grooves visible |
| hiv | TomoRefine3D 094, 21,346 particles, C6, 3.60 A corrected masked FSC 0.143 in Celeris's mask (3.575 interpolated; 3.38 A in RELION's mask_fsc.mrc, docs/guide-sta.md) | 5L93, FitModel 102 (6 copies, cc 0.740, hand as is: other hand 0.184; "another placement nearly as good" = the lattice's symmetric copies) | map x a disc about the six-fold axis (1 inside 88 A, cosine to 0 at 102 A, figs/j094_disc.mrc in the scratch copy): the central hexamer and its six neighbours, no box edges; contour 0.020 = 3.16 sigma of the unmasked map | central hexamer (the six fitted chains A) amber, the rest #dfe2e7 | down the six-fold axis, turned 190 deg about x (10 deg tilt) |
| ribo | TomoRefine3D 241, 12,703 particles, C1, 4.61 A corrected masked (4.604 interpolated) | 7K00, FitModel 242 (cc 0.611, unique; one tRNA chain without density) | map, 3.2 sigma (0.00348), dust 0.02 | 50S ice cyan, 30S amber, tRNAs / mRNA #de6fb6, density with no atom (L1 stalk ...) #dfe2e7 | [0, 0, -50]: 50S above, 30S below, interface edge-on |

- The figure's caption numbers must come from this table (a check found 90,959 / 10,063 / 4.26 A in the caption against
  other runs in the tables: these five panels are the jobs above).
- cb1: the sharpened map was asked for; at 4 sigma the sharpened map's micelle breaks into fragments that read as
  protein, while on the unsharpened map the micelle is one pale belt and the receptor's seven helices separate. Compared
  at 3, 4 and 5 sigma: 3 sigma hides the receptor in the micelle, 5 sigma removes the micelle.
- hiv: the disc mask is a figure mask only (the map multiplied by a smooth radial weight about the box's z axis = the
  six-fold axis); the deposited lattice beyond the neighbours is cut by it, not by the box.
- sta_hiv_map.png (figure sta_hiv, panel b) = the hiv panel (same render, traced 1024 samples).

## Fourth version (2026-11-17, feedback: "very blurry, no details"): sharpened maps, smoothing off, a close-up per panel

Every map is a sharpened map, the viewer's smoothing is off (spec `"smooth": false`; the page reports smooth_a 0 for
every render, now printed by viewshot.py), and each panel is the overview above a close-up of the same map from the same
direction (camera zoom x3 - x3.5, x2.6 for the ribosome; compose_gallery.py, a thin grey frame; layout only). Colours,
views and contours otherwise as the third version. 1024 samples, poster preset, matte; traced: yes, every overview and
close-up (TRACED 1024 samples, denoised, RTX 5090). Specs on the workstation: spec/g_<panel>.json, spec/z_<panel>.json.

| panel | map drawn | contour |
|---|---|---|
| cb1 | Refine3D 042 sharpened (mirrored as before) | 4 sigma = 0.01574 |
| t20s | Sharpen 045 on Refine3D 026 (new, in the scratch copy: B -108.5 A^2, 3.13 A) | 3 sigma = 0.0470 |
| mavs | Refine3D 008 sharpened | 3 sigma = 0.0210 |
| hiv | Sharpen 103 on TomoRefine3D 094 (new: B -47.3 A^2, the job warns that its Guinier plot is curved), the same disc mask | 3 sigma = 0.0427 |
| ribo | Sharpen 243 on TomoRefine3D 241 (new: B -32 A^2, curved Guinier plot warned) | 3.2 sigma = 0.00672 |

The new Sharpen jobs ran in the scratch copies (half maps copied from the original projects, which were only read); the
caption's resolutions remain those of the refinements (the Sharpen jobs' own FSC: 3.13 / 3.81 / 4.73 A, measured in
their automatic masks).
- sta_hiv_map.png = the hiv overview of this version (sharpened 103, disc mask, 3 sigma, 1024 samples, traced).

## localreg_uniform.png / localreg_local.png (the local-regularisation figure, 2026-11-17)

Data: CB1-Gi Refine3D 058 (std_noposes30; 90,992 particles, 4.20 A masked FSC; box 240 at 1.032 A), the three files
prepared by the other session (lrex_uniform: half map 1 with one FSC weight per shell; lrex_local: the same half map
locally regularised; lrex_resmap: per voxel the finest band with gain >= 0.5). 058 is in the other hand like 042: all
three were mirrored in z with the one-voxel roll used for Fig. 1 (cc of the mirrored local map with Fig. 1's map
0.870) and placed in a scratch copy as a job's map / sharpened / localres files so the viewer finds the companion.
Same view as the Fig. 1 CB1 panel (turn [0, 90, -30], zoom 1.25), the same contour **0.0055** for both maps (3.1 sigma
of lrex_uniform's rmsd over the box, 0.00178; 3.4 sigma of lrex_local's, 0.00162; compared 0.0045 / 0.0055 / 0.0065:
the uniform map's micelle is speckled at all three, the local map's smooth). (a) one neutral colour #c9cdd3; (b) coloured
by lrex_resmap, ramp 4.5 A ice cyan -> amber -> 12.5 A coral. Smoothing off (smooth_a 0), no dust filter, white
background, 1400 x 1400 CSS px at scale 2 (2,800 x 2,800 px), 1024 samples, poster preset, matte; traced: yes (both).
lrex_resmap medians inside the refinement's solvent mask (042's mask, mirrored): all 8.84 A (5-95 % 4.4-12.5);
micelle (> 8 A from every atom of the fitted 6N4B) 8.84 A (5.3-12.5); receptor (within 3 A of chain R) 6.25 A;
G protein (chains A, B, C) 4.42 A; scFv16 5.26 A.

## localreg_refine.png: the refinement with and without local regularisation (2026-11-18)

Scratch copy of the CB1-Gi guard project (Extract 004, 90,992 particles; ImportMap 005 start) on the workstation,
<work>/lrcb1/p. Refine3D, preset "Membrane or flexible", identical except local_reg: job 193 on, job 194 off, both on
GPU 0 (the cross-GPU race behind the illegal-memory crashes of 174 / 179 / 183 / 184 cannot happen there), main 010d5e6f.
Results: corrected masked FSC 0.143 3.54 A (on) vs 3.70 A (off); auto B -86.8 / -86.7 A^2 (the jobs' own sharpened
maps used: the same B to 0.1 A^2). Map-model vs the guard's docked 6N4B (scripts/soft_insert_eval.py score, bands
4.5-3.6 and 6-4.5 A): in each job's own mask 0.634 vs 0.610 (4.5-3.6), 0.783 vs 0.788 (6-4.5), FSC 0.5 3.69 vs 3.78 A;
in one common mask (job 193's) 0.577 vs 0.557; cc_mask 0.746 vs 0.752. Renders: equal enclosed volume, the level for
193 at 3 sigma (0.00863, 142 nm^3) / 4 sigma (0.01151, 83 nm^3) and for 194 the level enclosing the same volume (0.00852
/ 0.01152); smoothing off; whole map turned 90 deg about x (micelle up); close-ups bgal2_site.py on the same cameras
(zone 2.5 A, 50 A^3 dust rule, transparency 0.8): TM helix R340-353, G-alpha helix A331-344. 512 samples each, traced:
yes (all six). At print size the two maps look the same: the close-ups differ only in small surface bumps, the micelle
reads alike; the difference is in the numbers (+0.16 A, +0.024 band mean), not in the pictures.
