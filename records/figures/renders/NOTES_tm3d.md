# tm_ribosomes3d.png: TemplateMatch picks as 3D ribosomes in a lamella

Made on the workstation that holds the data (a new project of its own, 2026-11-17). Only the PNG was brought here.
Scripts:
- tm3d_jobs.py: the jobs.
- tm3d_segment.py: the 60S / 40S split of the maps.
- tm3d_scene.py: path-traced PlaceMolecules scenes (panels a and c).
- tm3d_figure.py: the layout, panels b and d, and the FSC.
- tm_ribosomes.py: its template projector, used for panel b.

## Data

- **Images:** EMPIAR-11544 (Lucas & Grigorieff 2023), yeast lamellae.
  - 5 of the 30 images were used: 105, 111, 113, 138 and 139.
  - 5,760 x 4,092 px at 1.06 A, 300 kV, Cs 2.7 mm.
  - Image 140 was left out: its CTF fit failed (no Thon rings agree).
- **Template:** the deposited cisTEM 60S template, simulated from PDB 6Q8Y (384 px at 1.06 A).
- **Drawn map:** EMD-4474 (yeast 80S), aligned onto the reconstruction from the TemplateMatch poses.

## Jobs (job numbers of that project)

| Job | What | Numbers |
|---|---|---|
| 001-003 | ImportMicrographs (makes Import 002 + MotionCtf 003), Celeris CTF fit, micrographs copied | 5 micrographs; patch defocus planes applied on 4 of 5 (113: tilt not significant) |
| 004 | ImportMap, 60S template | box 384, 1.060 A/px |
| 006 | TemplateMatch, all defaults | see below |
| 009 | Extract of the picks | 2,462 particles, 512 px cut, 384 px saved (1.413 A/px) |
| 010 | Reconstruct at the TM poses (duplicates removed) | 2,228 particles, 4.93 A |
| 013 | Reconstruct at the TM poses, keep_duplicates | 2,462 particles, 4.72 A (corrected masked FSC 0.143), 35.7 s |
| 020 | the same Reconstruct again (013's twin) | 4.72 A. A job's particles connect only once, so the second subunit type needs a second job |
| 007 | ImportMap EMD-4474 | box 400, 1.084 A/px |
| 011 | VolumeTools align EMD-4474 onto 010 | rotation 174.5 deg, score 0.56 (other hand 0.47), FSC 0.5 = 11.1 A, 18.1 s |
| 023-026 | ImportMap of the subunit maps (tm3d_segment.py, folder seg2) | 011 split into 60S / 40S; 013 split into 60S / 40S |
| 027 | PlaceMolecules: 013 + 020 with 023 (60S, #3CCFE0) and 024 (40S, #F2B33D), all 5 micrographs | 2 x 2,462 copies, 42.5 s. Placement check: 60S z = 4.97, all sampled poses above the 95th percentile of random rotations ("placed"); EMD-4474's 40S part z = 1.67, 52 % ("not better than the controls") |
| 028 | PlaceMolecules: 013 + 020 with 025 (60S) and 026 (40S) | the reconstruction's own parts: 60S z = 6.78 (100 %), 40S z = 3.96 (92 %), both "placed"; 37.8 s |
| 014 | PlaceMolecules with the whole aligned 80S (first version of the figure) | 2,462 copies, z = 8.41 |

TemplateMatch 006 used the defaults:
- Fast mode: the cascade with the low-rank sieve, sieve_energy 0.98.
- 3.5 A; angular steps 2.5 / 1.5 deg; 13 defocus planes over +-1,200 A; C1; diameter 342 A.
- 1,584,000 orientations x 13 planes = 20,592,000 trials.

Results of 006:
- Threshold z >= 7.724 (automatic: one expected false pick per micrograph).
- 2,462 picks on 5 micrographs, from 13,191 candidates; 2 picks dropped at the same position (within 1 A).
- 51.0 s per micrograph, 280 s for the job, on one RTX PRO 4000 Blackwell (24 GB); GPU peak 8.7 GB.

| Image | Picks | z (min / median / max) | Depth spread 5-95 % | Ice tilt | Time |
|---|---|---|---|---|---|
| 105 | 198 | 7.73 / 9.14 / 12.83 | 876 A | 4.0 deg | 53.6 s |
| 111 | 585 | 7.74 / 9.69 / 14.00 | 1,131 A | 6.2 deg | 50.6 s |
| 113 | 249 | 7.74 / 8.65 / 11.97 | 1,368 A | 9.2 deg | 48.9 s |
| 138 | 728 | 7.76 / 10.09 / 13.58 | 1,334 A | 8.6 deg | 51.0 s |
| 139 | 702 | 7.74 / 10.32 / 14.66 | 1,244 A | 8.5 deg | 51.1 s |

Image 111 gives 585 picks, the same count as the earlier search used for tm_ribosomes.png.

## Subunit maps (tm3d_segment.py, folder seg2)

- **60S region:** the 60S template resampled onto the reconstruction's grid (384 px at 1.413 A; same frame and centre),
  low-passed to 15 A, the voxels above the level enclosing 2.6 x 10^6 A^3, grown by 8 A. Result: 4.6 x 10^6 A^3.
- **Each map:** low-passed (EMD-4474 aligned: 12 A; reconstruction 013: 7 A, after multiplying it by Reconstruct's own
  mask), then drawn at the level that encloses 4.3 x 10^6 A^3.
- **Split:** 40S = the largest connected piece of that surface outside the 60S region, grown by 2 voxels; 60S = the
  rest (expansion segments and stalks the template lacks stay with the 60S).
- **Results:**
  - EMD-4474: level 0.01339; 60S 59.6 % of the enclosed volume, 40S piece 1.74 x 10^6 A^3.
  - Reconstruction 013: level 0.00164; 60S 59.2 %.

## The figure (image 113)

Image 113 was chosen because it shows a boundary: cytoplasm full of ribosomes, the nucleus without them, and a
pocket of cytoplasm enclosed by the nuclear envelope (double membranes, visible in a and b).

**Region** of a and b: x 3,150-5,650 A, y 750-3,250 A of image 113 (250 x 250 nm, y measured as image rows). It holds
74 of the image's 249 picks.

**(a)** PlaceMolecules job 027 on image 113, path traced by the dashboard's renderer (placescene.js through volume.js's
progressive tracer).
- Render: 512 samples, 2,300 x 1,740 px, 70 s on an RTX PRO 4000 Blackwell (headless Chromium, ANGLE over EGL).
- Molecules: each pick is an 80S copy at its TemplateMatch pose: EMD-4474 (aligned, 12 A) with the 60S in ice cyan
  and the 40S in amber.
- Surfaces: the scene's finest mesh (level of detail 0: the map on a 128-voxel grid, 4.2 A voxels), 41 M triangles in view.
- Heights: each copy's z comes from its pick's own best defocus plane (z = -(defocus - median)).
  - It is taken about the plane fitted to image 113's 249 depths (tm2d.depth_stats); the ice tilt of 9.2 deg is removed.
  - The micrograph is drawn at that plane (height 0). Copies keep their true heights above and below it, each directly
    over its pick.
- The micrograph plane:
  - Drawn at 55 % opacity, so copies below the plane show through it.
  - Low-passed to 15 A: the page's own volume request with its lowpass parameter.
  - Display contrast 0.1-0.9.
- Camera: about 48 deg above the plane, looking from the image's low-y side.
  - Near-orthographic: the renderer's focal constant was raised from 1.8 to 8, a field of view of about 14 deg. The
    figure script replaces the constant in the served scripts (page.route); no code was changed.
- Look:
  - Matte: specular 0, rtRoughness 1, rtReflectivity 0.
  - Key light at elevation 75 deg, light size 0.15, environment 0.9, exposure +0.3.
  - White background.
  - No outlines: the path tracer draws none.

**(b)** The same region of image 113.
- Display: binned 2x, 12 A low-pass, drawn with y up as the 3D view shows the plane.
- Each pick of Reconstruct 013 is drawn as the 60S template's outline (contour at 25 % of the projection's maximum, 10 A
  smoothing), projected at the pick's RELION Euler angles (image = A @ map).
- Scale bar 50 nm.

**(c)** Reconstruct 013, the map from the 2,462 TemplateMatch poses.
- PlaceMolecules job 028, one copy at the identity rotation (its own frame), the plane hidden.
- Path traced at 512 samples, 1,200 x 1,200 px, 11 s.
- Split into 60S / 40S as above (7 A low-pass, mask 013).
- Below it, 013's corrected masked FSC: 0.143 at 4.72 A, with 2,462 particles.

**(d)** Heights above the fitted ice plane: a histogram for all 249 picks on image 113, with the 74 picks of the region
in a and b on top.
- 5-95 %: -664 to +704 A, a 1,368 A range (marked).
- All picks: -1,236 to +929 A. Region 5-95 %: -855 to +691 A.

Figure: 3,150 x 3,573 px (7.0 in at 450 dpi), Atkinson Hyperlegible Next, white background.

### Checks made

- **Copies over their picks.** A top-down view (job 021, the same poses) with the plane opaque and then at 45 %
  opacity: the copies below the plane appear exactly over dark ribosome blobs that the opaque plane shows. Panel b's
  template outlines sit on the dark blobs.
- **100 % crops of a:** a dense cluster, a single copy and the nuclear-envelope arc, before and after layout.
  - Subunits, the L1 / P stalks and 60S expansion segments read; no noise at 512 samples.
  - The brightest cyan and the darkest amber keep their surface detail.
- **Final figure** read at full size; labels do not overlap.

## Issues found on the way (not fixed; code unchanged)

- **ImportMicrographs read in place:** TemplateMatch fails on these files. The EMPIAR images read as (1, ny, nx), and
  `pipeline._load_mic` keeps the axis ("too many values to unpack" in tm2d.whiten). Worked around with copy_micrographs.
- **API on a TemplateMatch job:** `JobResult.picks()` refuses it; `JobResult.particles()` raises KeyError 'slice'.
- **PlaceMolecules inputs:**
  - It does not take a TemplateMatch job as particles (it needs Extract + Reconstruct).
  - One particles job cannot be connected twice (two types at the same poses need a second identical Reconstruct).
- **PlaceMolecules default surface level:** 4.4e-5 for the aligned 80S map (the payload's "5 sigma" of a masked map,
  near zero), so the copies drew as the mask's sphere. Levels were set by enclosed volume.
- **volume.js snapshotAsync on this machine (traced PlaceMolecules scene):**
  - It returned an all-transparent picture now and then (also at 128 samples).
  - Above 256 samples, or with a 2,048 px micrograph texture, it hung.
  - It failed with "the scene target is incomplete" at scale 2.
  - Worked around by letting the page's interactive progressive trace reach 512 samples and taking the canvas as shown
    (`--capture screen`).
- **The renderer's 58 deg field of view** is fixed (constant 1.8 in placescene.js and volume.js). A figure needs a
  narrower one; patched at load time here.
- **VolumeTools align of the 80S map directly onto the 60S template fails** (score 0.26, other hand). Onto a
  reconstruction from the TM poses it works.
- **EMD-4474's 40S part does not beat its placement controls on image 113's picks** (z 1.67), while the reconstruction's
  own 40S does (z 3.96). The deposited 80S may differ from the in-situ ribosomes in the 40S (rotation state).

## Second version (2026-11-17, the rt-quality tracer; replaces the figure described above)

Changes made to the figure. Scripts: tm3d_scene2.py (scene), tm3d_figure2.py (layout);
work folder on the workstation separate from the first version's; the project was only read except two jobs added
(ImportMap 029 / 030 and PlaceMolecules 031, below).

- **Tracer:** the viewer's export (volume.js snapshotAsync) now works on these scenes (the first version had to read
  the canvas off the screen). Every export checked from its own report: (a) 512 of 512 samples, (c) 1,024 of 1,024,
  denoised, no fallback (tm3d_scene2.py exits 3 otherwise). Preset poster (2 bounces); matte (specular 0, roughness 1,
  reflectivity 0); light rig "soft", exposure +0.9: ice cyan reads at full saturation (the studio rig left the 60S dark
  teal). Lens: the viewer's own orthographic projection (graphics projection: orthographic) instead of the patched
  focal constant. Headless Chromium, ANGLE over EGL, RTX PRO 4000 Blackwell; (a) 3,000 x 2,000 px, 75 s.
- **(a)** a tilted view of the ribosomes, each with a line projecting it onto the micrograph at the bottom
  PlaceMolecules 034 (the same TemplateMatch poses and subunit maps as 027, plus a third type: a rod; residual and
  placement check off, 9 s) on image 113, only the 74 copies whose picks lie in the region of b (--region; no copy cut
  by the panel edge). Heights about the fitted ice plane as before (--level-ice), every copy raised by 1,450 A (--lift):
  the micrograph (15 A low-pass, contrast 0.1-0.9) is an opaque floor 1,450 A below the fitted ice plane, 214 A below the
  lowest copy's centre; no copy shows through it.
  - Drop lines are scene geometry, traced and occluded with the copies: rod.mrc (a soft cylinder, radius 8 A, 500 A
    long, box 384 at 1.41333 A; ImportMap 032) placed by the third type (its particles: Reconstruct 033, a third twin of
    013, since a job's particles connect once), and re-placed in the page by tm3d_scene2.py --droplines t3:0.5: one rod
    per copy, at the copy's x, y, centred halfway between the plane (box z 0) and the copy's centre, scaled along z to
    that height and to half thickness (radius 4 A, ~2.4 px). Each line ends at its pick's spot on the plane, directly
    below its copy; colour ink #52514E.
  - Camera (round 5, a larger angle): perspective, field of view 30 deg, 60 deg from the plane's normal,
    looking along the image's -x axis from beyond its right edge (q = [0.3536, 0.3536, 0.6124, 0.6124] = 60 deg about
    x after 90 deg about the plane's normal), centred on (4,400, 2,000, 1,000) A, zoom 3.6; the floor recedes behind the
    copies, the nuclear envelope's arcs in front of them. 60 / 65 / 70 deg were rendered at 256 samples and compared at
    100 % (scratchpad tm_angles/): 60 deg shows the most of the image with the copies equally separated. Lift 1,450 A
    (the floor 214 A below the lowest copy's centre). 3,000 x 2,000 px, 512 of 512 samples, denoised, no fallback (export
    report), 63 s. All 74 region copies (no sub-region: b and d count the same 74); heights as recorded.
  - Scale bar 50 nm on the floor, in the front right: a 500 A segment along the image's y axis at (5,550, 3,300-3,800) A
    (tm3d_scene2.py --scalebar X,Y,L,y; 302 px). In perspective the bar holds at its own depth only.
- **(c)** the reported reconstruction: Reconstruct 010 (2,228 picks after duplicate removal, 4.93 A corrected masked FSC
  0.143), split as before (tm3d_segment.py, folder seg010: 7 A low-pass in 010's own mask, level 0.001363 enclosing
  4.3 x 10^6 A^3, 60S 59.0 %), imported (029 60S, 030 40S) and placed once (PlaceMolecules 031 on 013 + 020's poses,
  --single: one copy at the identity rotation). 1,400 x 1,400 px, 1,024 of 1,024 samples, 32 s. Below it 010's corrected
  FSC as a full plot (1.0 in tall; ticks 20 / 10 / 6 / 5 / 4 A, the 0.143 line labelled, 4.93 A marked; the fonts of d).
- **(d)** unchanged numbers; the 5-95 % label along its arrow, the legend inside the top right.
- **Layout:** Celeris Figure Sans (plain zeros) throughout; bottom row 2.7 in tall (b 2.7, c 2.2, d 1.24 in wide).
  3,150 x 3,745 px (7.0 x 8.32 in at 450 dpi; the first version 7.9 in tall).
- **Template-bias check:** no omit-template run exists for this project (TemplateMatch's `omit_sphere`, the baited
  reconstruction, was not run here); c shows the plain reconstruction from the TemplateMatch poses.
- Checked at 100 %: drop lines straight, unbroken, each ending on the plane (many on a dark ribosome spot), hidden
  behind copies in front of them; no smudges or cut copies in a, every copy's subunits and stalks resolved, no noise at 512 samples;
  c's 60S / 40S boundary clean; labels do not overlap; zeros plain.
