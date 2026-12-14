# Lead pictures (website gallery, README gallery, preprint candidates)

The earlier six panels showed too little detail (TMV a smooth tube, CB1 without features, a flat HIV render, a lamella
hard to read, a weak close-up). All new panels drawn by the Studio path tracer (`cel.render` / still.py; the lamella by the Place
molecules page through tm3d_scene2.py), on render copies of the projects (catalog backup + the jobs named; the
originals only read). Render code: main with a map fade / dust change.

## Look (one for the Studio panels)

spec/*.json `graphics` (look_L3): progressive tracer, lights `sun`, roughness 0.55, reflectivity 0.03, specular 0.25,
light size 0.3, environment 0.95, AO radius 20 / strength 1.0, 2 bounces, denoiser 0.5, filmic, exposure 0.45,
contrast 1.10, saturation 1.05, perspective fov 24; render_mode soft_studio; transparent background (alpha kept by the
tracer, so one file serves the light and dark site themes). Compared on beta-gal / TMV at 100 %: studio / sun / classic
rigs; sun gave the clearest relief. Every final 2400 x 2400 px, 512 samples, renderer "gpu", no warnings
(a scene the tracer cannot trace warns). Lamella: the Place molecules tracer is darker under sun / studio (60S
dark teal at 0.6-1.0 exposure); rig `soft`, exposure 0.6, contrast 1.15, AO 1.0, orthographic, 512 of 512 samples
traced (tm3d_scene2.py report).

post.py trims each render to its alpha box + 3 % (no panel touches the frame), writes web (long side 1400, webp + png,
transparent) and print (full size on white, 600 dpi tag). gallery.py: 3 x 2 grid (web 1600 x 1000 transparent; print
4200 x 2700 = 7 in at 600 dpi, white).

## Panels (job numbers of each project)

| Panel | Data, job | Numbers (job summaries) | Drawn |
|---|---|---|---|
| beta-gal | EMPIAR-10204: Refine3D 015, DensityModify 016, FitModel 017 (6CVM) | 5,105 particles, D2, 2.90 A; DM 2.63 A; fit cc 0.776 | DM map 3 sigma, colour by model (3 A): A #9D7FF2, B #4D8FF0, C #A2C548, D #2FB8A8 = the old panel's colours and view |
| TMV | EMPIAR-13339 tutorial route: Refine3D 060 (helical), Sharpen 061, FitModel 063 (6SAE, made here) | 8,944 segments, 2.12 A (unmasked 2.60); B -31.7; fit cc 0.699 (other hand 0.15), Q mean 0.70, median 0.715 | sharpened map 3 sigma inside a zone of whole subunits: tmv_helix_model.py (rise 1.39912 A, twist 22.03641 deg; 229 copies) -> subset_helix.py z +-60 A (86 copies); subunits alternate #3CCFE0 / #A6E8F0, RNA #DE6FB6 |
| TRPV1 | EMPIAR-10059: Refine3D 016; VolumeTools 035 (flip_hand of the sharpened map); FitModel 036 (3J5P, made here) | 311,070 particles (228 duplicates removed), C4, 2.76 A (unmasked 3.15); fit cc 0.47 on the flipped hand | flipped sharpened map 4 sigma, colour by model: A-D #3CCFE0 #F2B33D #DE6FB6 #4D8FF0; down the four-fold axis (alt: 30 deg tilt) |
| HIV-1 lattice | EMPIAR-10164: TomoRefine3D 094, FitModel 102 (5L93, 6 copies) | 21,346 particles, C6, 3.60 A in RELION's alignment mask | 094 map x a mask 4-7 A about the central hexamer's atoms (chains A D G J M P of 102) = one hexamer; pasted (paste_vlp.py = placemol.paste_volume's math on placemol.sta_instances poses) at the poses of one virus-like particle: single-linkage 110 A clusters per tilt series, the fourth largest (774 particles, radius 527 +- 34 A, TS_54), its half z >= centre (378 copies), 3 A voxels; 2.5 sigma, #F2B33D. Clusters at 160 A merged touching particles; the largest at 110 A (1,530, radius 860 +- 306 A) is likely two touching |
| HIV-1 average | same 094 / 102 | same | the old tomography-page view (disc mask about the six-fold axis, down the axis), new look only |
| lamella | EMPIAR-11544: TemplateMatch 006, Reconstruct 010, ImportMap 029 / 030 (010 split 60S / 40S), PlaceMolecules 031 | 2,462 picks on 5 images (z >= 7.724), image 113: 249; 010 from 2,228 picks, 4.93 A; 031 placement check 60S z 7.24, 40S z 3.89, both "placed" | all 249 copies of image 113, heights about the fitted ice plane, every copy raised 1,300 A (the image an opaque floor below the lowest copy), no drop lines; camera turn 180 / tilt 52 deg, zoom 1.9, orthographic; floor 20 A low-pass, contrast 0.1-0.9 |
| detail | TMV 061 / 063 | Phe35 Q 0.738, Phe48 Q 0.735 (j063_residues.csv); local resolution there 1.90 / 1.99 A | residues 35-48 of chain A in sticks (carbons #F2B33D), sharpened map 4 sigma within 2.2 A of them, transparent surface #4D8FF0 0.5 (alt: mesh) |

## Tried and dropped

- TMV: side views of 6-8 turns (the old "tube"); cross-sections; lateral sectors (cut subunits); the unsharpened map
  (smoother, fewer side chains). The end-on oblique segment shows the subunits' side chains and the RNA ring together.
- Detail: TMV residues 49-54 / 69-73 (Trp52, Tyr70 / 72) and 8-19 (Phe10 / 12: ring outside density, surface residue);
  contour 6-8 sigma does not open ring holes at 2.12 A (the rings go before the backbone); mesh lines are one pixel at
  2400 px and look scratchy, so the transparent surface is the main version.
- HIV: side and oblique views of the 192 px average (curvature ~14 A over 260 A, not visible); whole spheres (front and
  back lattices overlap); a cut through the sphere (cuts hexamers). PlaceMolecules needs tomograms, which were purged
  from the project (TomoReconstruct 061 has no data), hence the paste.
- Lamella: every oblique view of a lifted scene puts the copies at one image edge past that edge (height x sin(tilt));
  turn 0 / tilt -45 / smaller tilt / lift 900 with a 0.85 floor did not remove it. Kept: the crowd at the far edge.
- Light rigs studio / classic; soft at exposure 0.9 (flat).

## Round 2: looks A and B (the traced look of round 1 too artificial, the earlier beta-gal picture better)

Site files and README back to the old pictures and captions until one look is picked. Renders of both candidate
looks are kept outside the release (print/: full size on white,
600 dpi; web/: long side 1400, transparent webp). Specs: spec/V_<panel>_<A|B>.json, spec/look_A.json, look_B.json;
the lamella by tm3d_scene2.py with the same graphics and orthographic projection (look ao on, shadows off, outlines on).

- A, raster: raytrace off, quality ultra, AO 1.0 / radius 1.6, softness 1.5, ambient 1.1, key 0.55, shadow 0,
  specular 0, outlines 1.25 px #1a1f26; exposure 0, contrast 1, saturation 1; style paper, lighting soft.
- B, traced matte: lights studio, roughness 1, reflectivity 0, specular 0, light size 0.35, environment 1.15,
  rtAoRadius 0 (full reach: 14 A filled the HIV lattice's holes), 2 bounces, denoiser 0.5, tone neutral, exposure 0.4;
  outlines as A drawn over the trace (the tracer keeps them); 512 samples, all traced. The old beta-gal tile was this
  recipe with the filmic tone.
- beta-gal: the old tile's chain colours (A #2FB8A8, B #A2C548, C #4D8FF0, D #9D7FF2) and view, registered on the old
  tile's silhouette: alpha masks centred and scaled to equal area, IoU and chain-label agreement against the old
  tile. Turns over [-60..80] x [-60..60] x [-30..30] deg at fov 24 peaked at IoU 0.86; the old tile was drawn at the
  viewer's default fov 58.1 deg (viewshot.py), and at fov 58.1, zoom 1.75, a 1600 x 1100 canvas, turn [0, 20, 0]
  (spec_bgal2_chains.json's own camera) gives IoU 0.984 / labels 0.908 (+-5 deg on any axis: <= 0.943 / 0.815).
  Finals 2400 x 1650: A 0.978 / 0.908, B 0.981 / 0.913. beta-gal is the only panel at fov 58.1.
- Density outside the coloured chains: #D9D3C9 (soft warm neutral) instead of grey.
- TRPV1: VolumeTools 038 (render copy) = flip_hand of Refine3D 016's localres_filtered map, at 2 sigma: the outer
  ankyrin repeats continuous; the sharpened map at 4 sigma (round 1) broke them into hooks, at 1.5 sigma the
  filtered map is too fat at the rim.
- Detail: no outlines (on a see-through surface they draw a second edge beside it).
- Checked at 100 %: no spikes, dust or cut faces; the CB1-Gi map is not used in any public picture.

## Round 3: the picks

beta-gal B, TMV B, TRPV1 A, HIV-1 lattice B, HIV-1 average B, lamella B; detail: neither,
so no model-in-map picture is shown anywhere until a new one is made.

- docs/assets/fig: map_bgal / map_tmv / map_trpv1 / map_hiv_lattice / map_tm_ribosomes = web/<pick>.webp;
  map_hiv (tomography page) = web/hiv_avg_B.webp; maps_gallery.webp = gallery5.py (five panels, three over two, the
  lamella in a double-width cell; web 1600 x 1000 transparent). map_cb1.webp and model_bgal_detail.webp deleted.
- docs/index.html: five tiles, the lamella `wide` (two columns, site.css `.maps .wide`); the note names the TRPV1
  tile's raster renderer. README gallery: five panels, captions as the site.
- The preprint's lead pictures: lead_*.png = print/<pick>.png; lead_gallery.png = gallery5.py at 4200 x 2700 on
  white; lead_trpv1_tilted and both lead_tmv_detail pictures deleted. variants/ kept as the record of both looks.
- Launch site (docs/website-launch): stills spa / sta / helical / cells = the picks (trpv1_A, hiv_avg_B, tmv_B, tm_B),
  white plate, captions to these maps; the reel loops and their posters unchanged (local-resolution colouring, other
  TMV refinement).
