# dashboard_refine3d.png (figure 3b): the Refine3D job page, path traced

A screenshot of the dashboard's job page for a 3D refinement. Replaces docs/assets/dashboard_refine3d.jpg (a different
project's job 025, 2.87 A, whose map was shown at too low a threshold). That project is not on this machine.

**Data.** Beta-galactosidase from EMPIAR-10204 (RELION tutorial movies), processed in Celeris: the RELION-tutorial
project, the same as figures 1 and 3 (NOTES.md). Job 094, Refine3D D2 (label D2_wiener2):
- 4,317 particles, 3,885 used; box 256 at 1.2445 A/px (319 A).
- Corrected masked FSC 0.143 = 2.95 A, unmasked 3.66 A, sharpened 2.95 A, B -95.7 A^2.
- The job's map has the wrong hand (FitModel 104 found this). A surface without a model does not show it.

**Served.** A scratch copy holding only project.db, project.json, jobs 094 + 095 and data/094 + 095, served by
celeris.render's view-only dashboard. The original project was only read.

**Page.** Dark theme (the default). Viewport 1400 x 1180 CSS px at device scale 2. Cropped to the job area
(2262 x 2158 px): the header, the key numbers, the inputs / made / used-by card, the 3D view, and the evidence column
(Checks, FSC, angular distribution). The sidebar and the top bar are cut away; the top bar would show the scratch path.

**3D view.**
- The Rendering panel is closed (its button), so the evidence column stays beside the view at this width.
- Map: j094_sharpened.mrc (sharpened, unmasked), Load size standard (256: the 198 px cube at the file's pixel size).
- Smooth off. The page smooths sharpened maps by 1.24 A by default.
- Level 0.036, about 3 sigma of the map (rmsd over the box 0.0120). In the page's own units that is about 6.3x the
  noise at the box edge; the page's clean level is 0.0172.
- Dust hidden at the shown level: pieces under 0.2 % of the largest are removed in the page's copy (viewshot.py's
  filter). That removed 300 of 305 pieces, 316 voxels.
- Colours through the page's colour inputs: map ice cyan #3ccfe0, background #000000.
- Camera: the default orientation, distance x 0.8, pan [0, 0.055].
- Graphics (viewer.setGraphics):
  - matte: specular 0, rtRoughness 1, rtReflectivity 0;
  - lighting: key 1.7, ambient 0.5, rtEnvironment 0.6, rtLightSize 0.06, rtBounces 2, light azimuth 55 deg,
    elevation 50 deg.
- Progressive path tracer, 512 samples (10 s on the RTX 5080, WSL with GALLIUM_DRIVER=d3d12).

**Command.** Run with a view-only server of the scratch copy whose address is in DIR/url.txt:

    GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA python dash3b.py DIR full.png --scale 2 --height 1180 \
      --smooth 0 --level 0.036 --zoom 0.8 --dust 0.002 --rt 512 --pan '[0, 0.055]' \
      --graphics '{"key": 1.7, "ambient": 0.5, "rtEnvironment": 0.6, "rtLightSize": 0.06, "rtBounces": 2, "azimuth": 55, "elevation": 50}'

Then crop full.png to (538, 104, 2800, 2262).

**Caption numbers have changed.** The old caption (docs/screenshots.md) gives 5,143 particles and 2.87 A; this panel
shows 3,885 particles and 2.95 A.

2026-11-17: re-captured with the rt-quality tracer (job 015, 1024 samples, poster quality, exposure 0.7, key 1.2, traced
verified): NOTES_bgal2.md, "Re-render with the rt-quality tracer".

## Retake on current main (2026-11-18, 40528243: half-set card "Half sets kept apart")

- **dashboard_refine3d.png (3b)**: the Refine3D page of job 015, the same call as the 2026-11-17 recapture (dash3b.py,
  dark theme as recorded, level 0.0317, dust 0.002, zoom 0.8, pan, exposure 0.7, key 1.2, 1,024 samples, poster
  preset; TRACED 1024 samples), served by a view-only dashboard of main 40528243. The project is shown from a scratch
  view named beta-galactosidase (catalog copy + project.json renamed, the job folders linked; the project itself only
  read). Crop x 538-2800, y 104-2252 (the page now has a strip of class / projection images under the 3D view: cut
  away). Checked at 100 %: the Checks card reads "Half sets kept apart."; build 4052824 · 2026-11-18 is outside the crop;
  no path or host on the cropped page.
- **dashboard_project.jpg (3a)**: the project page of the same scratch view (dashshot.py, 960 x 600 CSS px at scale 2
  = 1,920 x 1,200 px as the previous file, dark theme, licence notice acknowledged in the page), main 40528243. It shows
  the header (project name beta-galactosidase, build 4052824 · 2026-11-18), the job list, the stage cards (24
  micrographs, 5,126 particles, 5,753 kept particles, 2.63 A map, 37,062-atom model) and the "1 warning · 1 note" row.
  No path is visible (the header's path is truncated away at this width). It replaces the copy of
  docs/assets/dashboard_project.jpg (a different project); make_figures.fig_screens copies that asset over this file.

## Second retake (2026-11-18, main 326929f1: the card no longer says "gold-standard")

Job 015's stored record keeps its old summary, so in the SCRATCH view only (<home>/projects/beta-galactosidase on the
workstation: catalog copy, job folders linked, job 015 a real copy - the dashboard does not follow job folders linked
out of the project) the record was made again with current main (dash4/revalidate.py, run with main 326929f1):
- the evidence as _refine3d_round passes it: refinecore.load(project, job 015, its Refine3DSettings, pj = 014, qj = 013,
  with_img) for src / img / half / history; resolution_a = summary resolution_solvent_mask_a; box_a = apix x box;
  own_half_start (start "half maps"); start = validation.start_info(project, 013, src, "", "own_half_maps");
  shared = refinecore.half_start_record(start, res_start_a, box_a, bmax)["shared"];
- the band-edge check, which the current record requires before a crossing past a shared band is verified and which
  job 015 (run before it existed) lacks: fscset._band_edge_entry(half1_unfil, half2_unfil, mask.mrc, apix, box_a,
  corrected crossing, "cpu") - crossing at 2.896 A, shell 110 = the reported shell; stored as summary["band_edge"];
- validation.attach(project, job, summary, ...) -> status verified, record version 1 -> 4, the checks unchanged except
  the new band-edge entry; written with Project.write_summary(job, summary, audited=False). Nothing else changed.
Then dash3b.py exactly as the previous retake (1,024 samples, TRACED), crop x 538-2800, y 104-2252. Checked at 100 %:
the Checks card reads "Half sets kept apart. Half sets kept apart; references shared only to 10.0 A. This is about the
half sets' history: what both halves still share (the mask, the filter, the noise model) is not tested, and it does not
say that the map is right." - no "gold-standard"; no path or host in the crop.

Third retake (2026-11-18, main 4f9cd6bc, which holds 783c33c4: the summary no longer repeats the headline): the same
revalidate.py call again, on the CPU this time (CELERIS_DEVICE=cpu: refinecore.load only builds the evidence, and the
workstation's GPUs were all held), record text now "References shared only to 10.0 A. This is about the half sets'
history: ...", the rest of the record unchanged; then dash3b.py as before (1,024 samples, TRACED), same crop. Checked at
100 %: the card reads "Half sets kept apart. References shared only to 10.0 A. This is about ...", no repeat, no
"gold-standard".

## Interface figure (dashboard_figure.png, 2026-11-18; replaces Figs. 3 and 4)

One light-theme figure for a 183 mm column, from a view-only dashboard of origin/main dc0bccad on the workstation,
serving the scratch view <home>/projects/beta-galactosidase (catalog copy, project.json named beta-galactosidase, job folders
linked, job 015 a real copy; the project itself only read). Job 015's half-set record made again with dc0bccad
(dash4/revalidate.py as above, on the CPU): "References shared only to 10.0 A. This is about the half sets' history:
...". Light theme: the dashboard's CSS tokens set to plotstyle's light theme in the page only (bgal2_page.py LIGHT_CSS,
through the new light_page.py). Hidden in every panel by page CSS: the header's project path (#ppath).
- (a) the project page (light_page.py, 560 x 1100 CSS px at scale 2), cropped to y 0-782: header, the stage cards
  (24 micrographs, 5,126 particles, 5,753 kept particles, 2.63 A map, 37,062-atom model), the warning / note row.
- (b) the Refine3D page of job 015 (560 CSS px wide, scale 2) without the 3D map (the still picture, #v3host, and the
  projection / section strip, .vstrip, hidden by page CSS; the map is Fig. 7), the job's action buttons hidden, the
  inputs / made / used-by card collapsed by its own Hide button; cropped to y 0-866: header, key numbers (2.90 A, 3.84 A
  unmasked, 2.90 A sharpened, B -52.8 A^2, 5,105 particles, D2), the Checks card ("Half sets kept apart. References
  shared only to 10.0 A. ..."), the FSC card (corrected 2.90 A, tight 2.90, loose 3.15, spherical 3.54, no mask 3.84,
  regularised halves 2.82 A).
- (c) the Fit model page of job 017 (mrpage_shot.py, 1,380 x 806 CSS px at scale 2, Numbers column 17 rem, the header's
  action row hidden), the region of Fig. 4: strand pair Thr833-Trp842 / Phe850-Asp859 at 3 sigma (0.0284), zone 2.5 A,
  50 A^3 dust rule, transparency 0.65, sticks 0.5 A, smoothing off (the page says "Not smoothed"), orthographic lens set
  before the view search (new mrpage_shot.py step), span 18 A; path traced in the page, 512 samples, TRACED; cropped to
  CSS x 262-1380, y 44-780: the 3D view, the per-residue Q / CC strip, the Numbers panel (fit to the map and model
  geometry).
Layout: compose_dashboard.py (a and b side by side, c below at the full width, letters in a band above each row):
2,264 x 3,342 px; at 183 mm the 13 CSS px body text of the page prints at 6.0 pt (314 dpi). Checked at 100 %: card
text as above, no path, no host, no build text beyond the version stamp in the page header (not in the crops).
Fix (2026-11-18): panel c recaptured (same call, TRACED 512 samples) with the Numbers rows after "Bond / angle outliers"
hidden in the page (mrpage_shot.py --js: the "Clashscore (all-atom)" row and the 3 rows after it), cropped to CSS
y 44-777, so the column ends after a full row and the per-residue strip keeps its chain labels A-D; figure 2,264 x 3,336 px.
Panel b retaken on origin/main 2cee5273 (the FSC legend now reads "regularised halves (secondary) 2.82 A"), same page
and settings, captured with the software renderer (SwiftShader: no GPU used, the workstation was running timing
benchmarks; panel b shows no 3D view); recomposed, 2,264 x 3,336 px.
