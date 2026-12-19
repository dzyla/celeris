# Tomography and sub-tomogram averaging: a step-by-step guide

This guide describes the processing of tilt series to a sub-tomogram average (STA) in the Celeris dashboard. The worked
example is the RELION 5 subtomogram tutorial data set (EMPIAR-10164): HIV-1 Gag virus-like particles (VLPs), five tilt
series (TS_01, TS_03, TS_43, TS_45, TS_54), recorded on a Krios with a K2 camera as 0.675 Å super-resolution movies of
8 frames at 3 e⁻/Å² per tilt. Celeris follows RELION 5's geometry and file layout, so its jobs read and write RELION 5
tilt-series and particle files.

Every tomography job type is marked *experimental* in the dashboard (on the New job list and on each form). The route
has been measured against RELION on one public data set, the tutorial above, and on ribosomes in cells; no second data
set has been scored against RELION. Check each step's result on the page before going on.

Masks, sharpening, the 3D viewer and presets are described in [the shared guide](guide-shared.md). How each job
computes its result, with the equations, is on the job's wiki page (linked in each section below).

## Concepts

- *Tilt series.* A tomogram is reconstructed from images of one area recorded while the stage is tilted, for example
  from −60° to +60° in 3° steps. Each tilt is a short low-dose movie, so the total dose (about 120 e⁻/Å² in the
  tutorial) is spread over 41 images. The tilts are usually recorded in a dose-symmetric order (0°, then alternately
  further out on each side), so the low tilts get the least-damaged images. The dose a tilt received before it was
  recorded (its pre-exposure) sets how strongly its high-resolution signal is down-weighted.
- *Missing wedge.* The stage cannot tilt to ±90°, so the directions near the beam are never seen. In Fourier space
  this leaves a wedge of components around the beam axis (z) unmeasured: tomograms are smeared along z, and membranes
  that face the beam are missing. A subtomogram average fills the wedge by combining particles that lie in different
  orientations; the [wedge filling](/docs/wiki/tomodewedge) job instead predicts it for viewing.
- *Tilt-series alignment.* Between tilts the stage moves by tens to hundreds of Å, and the specimen can bend or
  shrink under the beam. Before a tomogram can be computed, every tilt's shift, the tilt axis and the actual tilt
  angles must be found ([tilt-series alignment](/docs/wiki/tomoalign)). An alignment error blurs the tomogram and every
  average made from it, and later jobs (Tilt alignment polishing) can only correct small errors.
- *CTF per tilt.* Each tilt image has its own defocus ([the CTF](/docs/wiki/ctf)). In a tilted image the specimen
  is higher on one side of the tilt axis than on the other, so the defocus changes across the image, and particles at
  different depths in the ice have different defocus. Celeris fits the CTF of every tilt
  ([tilt motion correction and CTF](/docs/wiki/tomo-preprocess)) and applies it at each particle's own depth when the
  particle is cut. The defocus *hand* states which side of the tilt axis is closer to focus; a wrong hand applies
  the defocus gradient the wrong way.
- *Tilt stacks.* Celeris averages particles from the tilt images, not from the tomogram: each particle is cut from
  every tilt at its projected position as a stack of 2D images (RELION 5's stack2d layout;
  [extraction](/docs/wiki/tomoextract), [refinement](/docs/wiki/tomorefine)). The tomogram is used to look at the data
  and to find the particles. The **Subtomogram averaging (3D)** job aligns 3D cubes cut from tomograms instead, for
  data from other programs.
- *Bin levels.* Binning by n multiplies the pixel size by n, and the finest detail a map can hold (the Nyquist
  limit) is twice the pixel size. The tutorial's tilts are 1.35 Å per pixel after motion correction (the
  super-resolution movies binned by 2). The route works coarse to fine: tomograms at 10 Å voxels for looking and
  picking, a first map at bin 6 (8.1 Å pixels), refinement at bin 2 (2.7 Å pixels, Nyquist 5.4 Å), then bin 1
  (Nyquist 2.7 Å). Coarse steps are fast and robust; fine steps need the poses that the coarse ones found.
- *Half sets and held-out data.* Refinements split the particles into two half sets that are processed apart, and
  the resolution is where the two half maps stop agreeing ([the FSC](/docs/wiki/fsc)). Several jobs test a fit in the
  same spirit: part of the data (some tilts, landmarks or particles) is *held out*, that is, left out of the fit, and
  the fit is kept only when it also predicts that part better.

## The route at a glance

1. **Import tilt series** (`TomoImport`): SerialEM .mdoc files and their tilt movies, or a RELION 5
   `tilt_series.star`.
2. **Tilt motion correction & CTF** (`TomoMotionCtf`): motion correction and CTF (contrast transfer function)
   estimation per tilt.
3. **Align tilt series** (`TomoAlign`): with gold fiducials or with patches and features of the specimen.
4. **Reconstruct tomograms** (`TomoReconstruct`): binned tomograms for inspection and picking.
5. **Pick in tomograms** (`TomoPick`): template matching, spheres (vesicles, VLPs), filaments, blobs, or RELION picks.
6. **Extract tilt stacks** (`TomoExtract`): each particle as a stack of 2D tilt images (RELION 5 stack2d).
7. **Reconstruct subtomograms** (`TomoReconstructParticle`) for a first map, then **Subtomogram refinement**
   (`TomoRefine3D`) at bin 2.
8. **Tilt CTF refinement** (`TomoCtfRefine`) and **Tilt alignment polishing** (`TomoPolish`), then a second extraction
   at bin 1 with the corrected tilt series, and refinement.
9. Local motion, and exclusion of the worst-fitting particles, in the last refinement.

Every tilt-series job writes `tilt_series.json` with a per-tilt table. RELION 5 files come from the jobs that change
what RELION reads: TomoAlign and TomoReconstruct write `relion/tilt_series.star` (TomoReconstruct's with the tomogram
columns), and TomoCtfRefine, TomoPolish, TomoExtract and TomoPick write `relion/tomograms.star`. TomoImport reads a
RELION 5 `tilt_series.star` in place of the mdoc files, so a chain can start from RELION's files and its results can be
returned to RELION.

### The straight route: one workflow

*New job* → *Workflows* → **Tilt series to a refined map** queues the whole route as ordinary jobs, each queued on the
one before it: import, motion correction and CTF, alignment, tomograms, sphere picks, a first map without a reference
at bin 6, refinement at bin 2, tilt CTF refinement and polishing, two rounds at bin 1 and a last refinement with local
motion. It asks only for what cannot be read from the files:

- the .mdoc files (`mdoc`), the tilt movies (`frames`) and the dose per tilt (`dose_per_tilt`; the tutorial's .mdoc
  files hold no ExposureDose);
- the binning of the motion-corrected tilts (`bin`: 2 for super-resolution movies);
- the sphere radii to search (`radius_min_a`, `radius_max_a`: the tutorial's VLPs have radii of ~330–530 Å);
- the particle diameter (`diameter_a`) and the symmetry (`sym`, C6 for the tutorial). Symmetry is never applied unless the user states it: it is the
  user's statement about the sample (jobs use only a symmetry the user states; **Suggest symmetry** and the helical searches only suggest one).

The movie pixel size is read from the .mdoc (see [Import tilt series](#import-tilt-series)); give `apix` when the
import's summary says it was inferred and the value is wrong. **Picks to a refined map** is the same route from 3D
picks made any other way (template matching, learned picking, blobs, RELION picks). Each job's settings can be changed
on the workflow's page before queueing, and every job's page is the usual one, so the route can be stopped, inspected
and continued by hand at any step.

Sphere picks carry the membrane normal as their tilt but no angle about it. The workflow's first map therefore comes
from preset **De novo from picks (bin 6)**: four short starts (`denovo_starts`) on one random subset of a quarter of the
particles (at most `denovo_particles`, 5,000), each from its own random in-plane angles, run 5 iterations that search
every angle about the normal and axis directions within 30° of it in 7.5° steps, with origins within 40 Å, starting at
60 Å, the two half sets sharing their reference below 40 Å, then 3 local ones. The start whose half maps agree best
above 40 Å becomes the reference of a run on every particle (one such search, then local refinement). No reference
map is needed. On EMPIAR-10164 (six tilt series not used during development, six pick seeds each) one start reached a fully
registered map in 7 of 12 runs, four starts in 12 of 12, at 1.2-1.3 times the time.

### Which route: raw movies or processed tilt series

- *Raw tilt movies* (.mdoc + movies): Import → Tilt motion correction & CTF → Align tilt series → Reconstruct
  tomograms → Pick in tomograms.
- *Already processed tilt series* (a RELION 5 `tilt_series.star` after MotionCorr, CtfFind and AlignTiltSeries, for
  example the tutorial's tomograms.star): Import reads the tilt images together with their CTF and alignment, so
  motion correction and alignment are skipped. The route is Import → Reconstruct tomograms → Pick in tomograms. The
  Import page states which route its series follow.
- Picking requires tomograms: a Pick in tomograms job reads a Reconstruct tomograms job. RELION picks (mode star) can
  be imported without one, but there is then no tomogram on which to inspect them. Reconstruct at ~10 Å voxels for
  inspection and picking. The later extraction cuts the particles from the tilt images at full resolution regardless.

### A fast route from raw tilt series to picks

The defaults of the first five jobs make a route that runs without settings beyond the import's:

1. **Import tilt series**: `mdoc` + `frames` (or `stacks`), `apix` of the movies, `dose_per_tilt`.
2. **Tilt motion correction & CTF**: `bin` 2 for super-resolution movies (the default is 1), `gain` if the movies are
   not gain-corrected.
3. **Align tilt series** with the defaults: gold is detected and tracked when present, patches and features of the
   specimen otherwise. Check the landmark halves, the *Jumps* and the tilts left out (below).
4. **Reconstruct tomograms**: `apix` 10 (the default). The even / odd half tomograms (`halves`, on) take two thirds of
   the time; turn them off when no denoising, wedge filling or half-map check is wanted.
5. **Pick in tomograms**: spheres for vesicles and VLPs; template matching (the default mode) for complexes such as
   ribosomes. Template matching bins the tomogram to 12.8 Å by default (`pick_apix` 0); on ribosomes in cellular
   lamellae this found far more of the annotated particles than 19.2 Å (F1 0.73 vs 0.38 on one tomogram) and nearly
   as many as 9.6 Å in a sixth of the time.

From the picks, sub-tomogram averaging continues with Extract tilt stacks at bin 2, Subtomogram refinement, then
rounds of Tilt CTF refinement + Tilt alignment polishing, extraction and refinement (described below).

### Results on the tutorial

All values below are from the five tutorial tilt series (EMPIAR-10164), C6, and are the corrected masked FSC 0.143
crossing, interpolated between shells unless stated. The mask in which the FSC is measured changes the number by
about 0.4 Å, so the table states it for each row. RELION's FSC mask is the tutorial's mask_fsc.mrc, in RELION's frame.
When comparing with RELION, read a job's *Phase randomisation only* number (the phase-randomisation correction alone, which relion_postprocess applies);
the reported resolution also removes the correlation a tight mask carries and reads the same or coarser, by 0.01 to
0.15 Å on these maps in RELION's FSC mask ([FSC wiki page](/docs/wiki/fsc)).

| Route | Particles | FSC measured in | Resolution |
| --- | --- | --- | --- |
| Workflow **Picks to a refined map** from RELION's sphere picks (30,596 picks), defaults | 18,360 kept | RELION's FSC mask | 3.50 Å (3.55 Å by RELION's shell rule) |
| the same map | 18,360 | the job's own automatic mask | 3.79 Å |
| Step by step as in this guide, two rounds of tilt fits, aligned in RELION's alignment mask, `ref_denmod` off | 21,346 | RELION's FSC mask | 3.57 Å |
| the same with `ref_denmod` (the default) | 21,346 | RELION's FSC mask | 3.51 Å |
| Step by step, each job in its automatic mask, last refinement with local motion and 20 % of each series left out | 21,346 | the job's automatic mask | 3.93 Å |
| RELION 5 tutorial's final map | 9,038 | RELION's FSC mask | 3.28 Å (3.32 Å by RELION's shell rule, the tutorial's value) |

A Celeris refinement of the best 9,000 of the 21,346 particles by fit to the map reads 3.31 Å in RELION's FSC mask,
but a selection by fit raises the half-map FSC more than the agreement with an independent model: the FSC 0.5 against
the deposited model (PDB 5L93) is 3.82 Å, against 3.86 Å for RELION's final map. Judge a selection by a model, not by
the half-map FSC alone. More measured results are in [the results table](https://github.com/dzyla/celeris/blob/main/docs/results.md).

## Looking at the data

Every tomography page has the same views, selected with a switch above the result, with the tilt series chosen beside
it:

- **Tilt series** (Import, motion correction, alignment, the tilt fits): the tilts one at a time, in acquisition or
  angle order (‹ ›, ← →, ▶ plays), with low-pass filter and contrast controls. For each tilt the view shows its values,
  its CTF (the spectrum beside the fitted CTF, and the 1D fit), and the alignment's landmarks over the image (observed
  positions, the model's projections and their residuals). Per-tilt plots against the tilt angle show the residual,
  shifts, tilt axis and defocus, and for the tilt fits the changes relative to the previous values. Clicking a point
  opens that tilt. Tilt alignment polishing draws its shift change and warp on the tilt as arrows.
- Removing tilts (a defective tilt: blank, cut off, or unlike its neighbours): tick tilts in the *Tilts* list
  (Shift-click ticks a range), Ctrl-click them in the strip of tilts above the image, or use *Remove this tilt* (X).
  The marks are kept when switching between series, so several series can be edited at once. The bar above the image
  lists the marked tilts with *Undo* and *Clear*. *Align again without them…* opens a new alignment of the alignment's
  own input with these tilts in `exclude` (for series imported already aligned: *Import again without them…*, a new
  import). Nothing is deleted. Tomograms, picks and particles made from the new job omit those tilts, and their pages
  show them as left out. Tilts that appear defective are flagged ⚠ with the reason and a *Mark them to remove*
  button. The criteria are a large flat area, a mean intensity far from the trend with tilt angle, an image unlike
  both neighbouring tilts, a failed CTF fit at a low tilt, and a jump in the alignment's shifts. The flag is only a
  suggestion: inspect the tilt before removing it.
- **Tomogram** (Reconstruct tomograms, and every later page with the series' tomogram): XY / XZ / YZ slices of the
  whole tomogram linked by a crosshair (click to move it; the mouse wheel steps through the slices, Ctrl+wheel zooms,
  dragging pans; Z / Y / X sliders), slab thickness (the mean of several slices), low-pass filter and contrast. *3D*
  shows the tomogram as a surface (dense material bright) with a threshold level, cut and section. *Spectrum* shows
  the 2D power spectrum of each of the three slices (padded square). In XZ (the tilt axis runs along y) the missing
  wedge is the dark wedge about the z axis; dashed amber lines mark its expected edges at the lowest and highest tilt
  used, faint lines each used tilt, and the caption gives the tilt range and the wedge's width. The first view
  creates an 8-bit copy of the tomogram in the job's data folder (binned to at most 1024 voxels across). Slices are
  read from this copy, never from the whole tomogram.
  *Oblique* shows one plane at any angle through the crosshair, as IMOD's Slicer does (Kremer et al. 1996). Three
  sliders set it: Direction and Tilt give the plane's normal (Tilt 0 is the XY plane, 90 a plane along z), Turn rotates
  the picture within the plane. *XY*, *XZ* and *YZ* return to the orthogonal planes. A click moves the crosshair within
  the plane, the mouse wheel moves the plane along its normal (Shift: 5 voxels a step), Ctrl+wheel zooms and dragging
  pans. The slab, low-pass and contrast settings apply as in the slices. A small box in the corner shows where the
  plane lies in the tomogram, with its normal. For picks or particles that carry an orientation (template matching,
  spheres, a refinement), *across its axis* and *along its axis* in a selected particle's panel turn the plane
  perpendicular to that particle's z axis or through it (axis pointing up), centred on the particle. For spheres picks
  the axis is the membrane normal, so these give a top view and a side view of the membrane at that point. The plane
  is sampled trilinearly from the 8-bit copy.
- **Picks / particles** on the slices: each particle is drawn as the circle of its cross-section at the slice's depth
  (particles farther from the slice fade), coloured by score, refinement fit, half set or sphere, with its axis as a
  line. In 3D the particles are drawn as sticks along their axes. Clicking a particle shows its values (position,
  score, angles, origin) and its extracted tilt images. Pick in tomograms also shows the score histogram with a
  threshold slider. *Apply to this job* changes the job's own threshold (template, blob, spheres and imported picks):
  every tomogram picked so far is kept again from its stored candidates, with no matching (spheres: the spheres above
  the threshold, and their surface particles laid again), and a running job, such as a Live session's, applies the
  change to the tomograms picked so far before its next tomogram and uses it for every later one. An extraction that
  follows the job cuts again only the tomograms whose picks changed. When a finished extraction has already used the
  picks, the page asks whether to change this job or make a new one. *Keep these: new job* creates a new pick job on
  the same candidates.
- While a pick or extraction job runs, a card above the view shows the picks (Extract tilt stacks: the particles) of
  each tomogram as it is finished, one bar per tilt series in the job's order. The newest is amber, the ones in
  progress are hatched and the waiting ones are outlined. Hovering over a bar gives its numbers (candidates, cut-off,
  score standard deviation, time), and clicking it opens that tomogram. The key numbers give the tomograms done, the
  picks so far and the time left estimated from the rate so far. The Tomogram view draws the picks of each finished
  tomogram before the job ends; the threshold slider appears when the job has finished.
- **Particle images** (Extract tilt stacks, refinements): 24 particles at each tilt (the same particles at every
  tilt), the tilt's defocus against depth, and the number of particles seen, the defocus and the pre-exposure per tilt.
- **Map** (refinements): the map page shared with single-particle analysis, with the FSC (Fourier shell correlation)
  curve, map viewer and projections.

## Import tilt series

**Import tilt series** has three sources:

- **From .mdoc files**: *mdoc files* (`mdoc`) is a folder or a file pattern, and *Tilt movies folder* (`frames`)
  contains the movies the .mdoc files name. Set:
  - *Movie pixel size* (`apix`). 0 (the default) reads it from the .mdoc: the PixelSpacing there is that of
    SerialEM's binned preview (5.4 Å in the tutorial), so it is divided by the .mdoc's Binning and by the power of two
    that relates the preview's ImageSize to the movies' frame width (tutorial: 5.4 / 4 / 2 = 0.675 Å, super-resolution).
    The import's summary states the value and how it was found; give the pixel size when it is wrong.
  - *Dose per tilt* (`dose_per_tilt`): 3 e⁻/Å² for the tutorial. 0 takes the .mdoc's ExposureDose; an .mdoc without
    one causes the import to fail.
  - *Tilt-axis angle* (`tilt_axis_deg`): empty takes the value from the .mdoc.
  - *Defocus handedness* (`hand`, default −1): −1 for the tutorial (Krios + K2). The CTF fit checks that the defocus
    gradient agrees with it, but this check cannot detect mirrored images (see *Flip frames in y* below); the hand
    check of template picking can (`hand_check`).
- **From RELION 5** (`star`): a `tilt_series.star` of any RELION step (Import, MotionCorr, CtfFind,
  ExcludeTiltImages, AlignTiltSeries, Denoise …). Its micrographs, CTF and alignment are imported, together with the
  pixel size and hand.
- **From tilt stacks** (`stacks`): stacks of one tilt per image (.st, .mrc or .mrcs, as IMOD writes them), a folder or
  a file pattern. Each stack needs its tilt angles in a file of the same name beside it (.rawtlt or .tlt). The
  acquisition order, which sets each tilt's pre-exposure for dose weighting, is read from a .order file (tilt angle and
  accumulated dose per line, as in RELION's sub-tomogram tutorial, EMPIAR-10045) or from an .mdoc beside the stack;
  otherwise the dose-symmetric order from 0° is assumed. Set the *Tilt-axis angle* when no .mdoc gives it: the
  alignment searches the half circle and starts from the axis it finds when the nominal one is clearly wrong. *Tilt
  motion correction & CTF* then fits the CTF of each stack image (there are no frames to align).

The page lists the tilt series, their tilt ranges and any missing tilt movies. *Leave out tilts* (`exclude`, for
example "TS_01:39") disables individual tilts.

A tilt series is named after its .mdoc, star entry or stack file. A name that ends in ".g" followed by three digits
(for example pos.g123) is refused: the extraction names a series' later cuts that way, so such a series could not be
told apart from a cut of another one. A Live session lists such a series as waiting, with the reason; rename its
files to import it.

### Alignments made by other programs

*Alignments of another program* (`alignments`) gives tilt series an alignment made elsewhere: a folder (searched with
its subfolders) or a file pattern of AreTomo / AreTomo3 .aln files, IMOD .xf files (with the .tlt, .xtilt, tilt.com and
newst.com beside them) or Warp / WarpTools tilt-series .xml or .tomostar files. Each file is matched to a tilt series by
name (TS_01.aln, TS_01.xf, TS_01_st.xf, TS_01.xml); series without a file stay unaligned and are listed. The tilts are
matched to the file's rows by the section of the stack (for a stack import), by movie name (Warp) or by tilt angle, and
tilts the file leaves out (AreTomo's dark frames, IMOD's EXCLUDELIST) are disabled. The alignment can be given while
the series are imported (with `mdoc`, `stacks` or `star`), or later: choose the earlier import or motion-correction job
as *Tilt series imported before* (`tilts`) and leave the other sources empty. The series are then aligned as imported,
and **Reconstruct tomograms** follows directly.

What is read, per tilt: the in-plane rotation (tilt axis), the tilt angle used for the alignment (refined angles,
AreTomo's alpha offset, IMOD's OFFSET), the x-axis tilt (IMOD's XTILTFILE value minus XAXISTILT, Warp's LevelAngleX),
the shifts (with IMOD's tilt-axis offset, the DELXX of OFFSET) and, where the file has them, the magnification (IMOD; applied as a per-tilt image warp) and the defocus (Warp's
GridCTF, AreTomo3's _CTF.txt beside the .aln). Shifts in pixels are scaled by the image size the file records (AreTomo
RawSize, the IMOD stack beside the .xf or tilt.com FULLIMAGE) against the tilt images, so an alignment made on binned
images can be used; set *Alignment pixel size* (`alignment_apix`) when nothing records it. The alignment must describe
these tilt images in the same orientation: an alignment of transposed images is refused. IMOD's transform is applied
about its image centre at (n − 1) / 2. Warp's geometry was measured on WarpTools 2.0.0 as a black box (simulated tilt
series, 112 cases reproduced to 0.005 Å): its image centre is pixel n / 2 (half a pixel from Celeris's on an odd axis),
and its tomogram frame is Celeris's mirrored in z (Warp's tilt angles keep the stage tilt's sign).

A Warp .xml also records each tilt's accumulated dose (Dose: the pre-exposure Warp weights with and exports as
rlnMicrographPreExposure). With *Dose from the alignment* (`alignment_dose`) auto, these replace the pre-exposures of
the tilt series; a *Dose per tilt* (`dose_per_tilt`) given with *Tilt series imported before* sets them again in
acquisition order instead, and keep leaves the series' own. Warp's local model (M's per-tilt image grid GridMovement
and its sample deformation over the exposure, GridVolumeWarp) is left out by default; *Warp local model*
(`alignment_grids`) image fits both, tilt by tilt, as an image warp on the node counts of Warp's own image grid (6 x 4
for M; *Warp local model grid* `alignment_grid_nodes`, at most 8 per axis; jobs made before this setting keep 3 x 3).
The volume deformation needs the size of the Warp tomogram, *Warp tomogram size* `alignment_volume_a` (the tomogram
size of the Warp processing settings times their pixel size); the image grid is scaled to the tilt images' size. What the fit cannot hold is left out and reported in the summary (the rms of the model and of what
the fit leaves): the change of the volume deformation with depth, and Warp's per-tilt angle grids (GridAngle), which
turn each particle's projection about its own centre and have no equivalent here. On a reference tube data set (25
tilt series, M round 1), M's displacement at the particles is 3.42 Å rms over the tilts used; a 3 x 3 fit leaves
1.92 Å and the 6 x 4 fit 1.24 Å.

Measured on EMPIAR-10164 (the RELION 5 tutorial, tilt series TS_01 and TS_03, tomograms at 10 Å voxels): a Celeris
alignment exported as .aln and as .xf and imported again gives the same tomogram (correlation 0.99997, FSC at least
0.9998 in every shell to Nyquist; the files keep three decimals of a pixel), and through a Warp .xml the identical one.
On EMPIAR-10988 TS_026 (a lamella; its stack, deposited .xf and deposited tomogram; tomograms at 13.48 Å voxels,
compared after a 40 Å low-pass and by FSC after registration), the tomogram reconstructed here from the deposited .xf
correlates with IMOD's own back-projection of the same alignment at 0.72 (FSC above 0.5 to 38 Å, where IMOD's radial
filter ends) and with the deposited tomogram at 0.67 (FSC above 0.5 to 49 Å), in the same orientation. An AreTomo2
alignment of the same stack, imported as its .aln, gives a tomogram that correlates with AreTomo2's own reconstruction
at 0.86 (FSC above 0.5 to 32 Å). For comparison, **Align tilt series** on this stack gives a tomogram that correlates
with the deposited one at 0.51 (FSC above 0.5 to 77 Å): on this lamella the imported alignments are the better start.

## Motion correction and CTF of the tilts

**Tilt motion correction & CTF** aligns the frames of each tilt movie, sums them with dose weighting and fits each
tilt's CTF ([wiki page](/docs/wiki/tomo-preprocess)). Set *Binning* (`bin`) to 2 for super-resolution movies. Leave
*Local motion patches* (`patches`) at 0, because tilt movies have too little dose for local motion. The gain reference
(`gain`) can be an MRC, TIFF or Gatan .dm4 file (the CountRef_*.dm4 of K2 / K3 data sets is read directly).

The CTF (`ctf` fit) is fitted per tilt on a strip along the tilt axis, where the defocus is nearly constant, from
50 to 6 Å (`res_lo_a`, `res_hi_a`), and tilts whose defocus disagrees with the rest of their series by more than
`df_consistency_a` (5000 Å) are fitted again. With *Use the movies* (`use_movies`) off, the micrographs of a RELION
import are used as they are, and `ctf` keep retains their CTF.

The page shows the CTF fits per tilt, the median defocus, the fit resolution and the drift. The summary's **hand from
the CTF** tests the defocus gradient across tilted images; on TS_01 it gave a slope of +0.60 ± 0.06, which corresponds
to hand −1. If the result disagrees with the hand given at import, set `hand` and import again.

*Flip frames in y* (`flip_y`, auto): TIFF movies are read y-flipped, as RELION reads them; MRC and EER movies as
stored. The setting applies to movies only: tilt images imported without movies (or with *Use the movies* off) are
used as they are. Images that are the mirror image of the .mdoc's camera frame still align (with the mirrored tilt
axis) and still agree with the defocus gradient, but the tomograms are then mirror images of the specimen. On
EMPIAR-11983 (FIB-milled *E. coli* lamellae; Powell et al. 2025), with the TIFF movies read as stored, a ribosome
template found 8–17 particles on several lamellae and its mirrored copy 145–465. The job warns when the set's tilt axis
is a mirror of the .mdoc's. Tilt stacks imported without movies can be mirrored as well, and the defocus gradient then
sets the mirrored geometry as well: in the TomoAlign benchmark, 5 of 13 tilt series from the CZ cryoET Data
Portal, all from data sets 10004 and 10301, came out mirrored with the default `hand` −1 and need `hand` +1.
**Pick in tomograms** in template mode checks the hand of every tomogram (`hand_check`, on): it repeats the search with
the template's mirror image and warns when the particles match the mirror better. On the bench it called 23 of 26
tomograms right and none wrong (3 unclear); its threshold was set on the same series, so this is not a held-out
test. When it warns, import the tilt series again with the other `hand` and
repeat the processing from **Tilt motion correction & CTF**.

*Check the tilt axis* (`axis_search`, on): movies are often stored turned or mirrored against the camera frame in
which SerialEM wrote the .mdoc's tilt axis, the same way for a whole session. The job therefore decides one turn or
mirror for the whole set, from two pieces of evidence per series: the axis line that the tilt images show (the
stretch correlation described under [Align the tilt series](#align-the-tilt-series)) and the defocus gradient across
the axis, whose sign fixes the direction (axis or axis + 180°). Once two series agree on the line and on the
direction, later series are fitted along that axis from the start and only checked; at the end the decision is made
again from all series, and the CTF of series fitted along another axis is fitted again from the tilt images already
written (no frame alignment). A series whose images clearly show another line, or whose gradient clearly says the
other direction, keeps its own axis and is named in a warning. The page shows the decision in one line (*tilt axis*).
On 9 lamella series of EMPIAR-11983 (.mdoc 84.4°, movies stored mirrored), checking each series alone gave four
different axes; the set-wide decision gave −84.4° to all 9 and matched a run with −84.4° given at import.

With `sample_tilt` on, each tilt's sample tilt is also measured from its defocus plane, following CTFFIND5
(Elferich et al. 2024), with an upper bound on the sample's thickness from where its Thon rings fade. The summary gives
the median tilt and the tightest bound normal to the sample: the sample is at most that thick (see the wiki page
[Motion correction and CTF](/docs/wiki/motionctf)).

To refit only the CTF of an existing job (for example after a wrong tilt axis), choose that *Tilt motion correction &
CTF* job as the input of a new one: its tilt images are used as they are, and the CTF is fitted along the set's axis,
or along *Tilt-axis angle* (`tilt_axis_deg`) when given. This takes a fraction of a full rerun (no frames are read)
and gives the same defocus. *Align tilt series* takes the new job like any other.

The astigmatism angle of a tilt fitted on a strip (above about 10-20° of tilt, depending on the field of view) is
stored in the image's frame, the frame every later job reads. A RELION tilt-series star written by Celeris says which
frame its angles are in, in a comment line before its table (`celeris_ctf_angle_frame image`, or `strip` with each
row's turn); RELION skips comment lines and does not write them back. **Import tilt series** reads a star's angles by
*Astigmatism-angle frame of the star* (`ctf_angle_frame`): auto (the default) follows that comment; in a star without
it, tilts whose tilt images and astigmatism are those of a Celeris *Tilt motion correction & CTF* job that stored
strip-frame angles (found by the images' paths) are turned by the tilt axis they were fitted along, and all other
angles are read as written, as for a star of RELION or another program. `strip` also turns the tilts that cannot be
followed by the strip rule and the star's tilt axis; `image` reads every angle as written.

## Align the tilt series

**Align tilt series** finds each tilt's shift, the tilt axis and the tilt angles ([wiki page](/docs/wiki/tomoalign)).
With the defaults it needs no settings: it looks for gold beads, runs several alignment methods (*engines*) and keeps
the one that an independent measure scores best. What to check on the page:

- the *Alignment engines* card: every engine's scores and the one chosen;
- the *landmark halves* (*halves* in the series' summary): the landmarks are split into two random halves, each half
  is adjusted alone, and the two alignments are compared. This is roughly twice the alignment's own error where the
  landmarks determine it. Above 6 Å the job warns that the alignment is poorly determined, because a low residual then
  means little;
- the *Jumps* in the tilt table and the tilts left out (below).

For a thick lamella, align once, reconstruct, pick, and then run *Align tilt series* again with the picks as
`picks` (a Pick in tomograms job on a tomogram of the same tilts, made with any earlier alignment). Every engine is
then scored at the particles you will average, and half of them move the features and sharpness engines; repeat once
or twice. The strongest objects of a lamella are often not its particles, so the automatic features alone can rank
alignments differently from the particles.

### Alignment engines and how they are scored

`engine` chooses the alignment method:

- auto (the default): runs the engines of `auto_engines` (empty, the default: gold, contours, xcorr, grouped, features,
  sharpness, also from the xcorr start, bundle, and input when the input series carries an alignment), and on a series
  without gold beads also progressive (`auto_progressive`), scores each by the feature hold-out and keeps the best. Of the engines whose score lies within the score's error of the best, the
  first in the order gold, contours, grouped, features, bundle, sharpness, xcorr, input is kept.
- gold: gold beads of `fiducial_nm` (10 nm) tracked against their mean image at `apix` (8 Å per pixel), then the tilt
  axis, the shifts and each bead's 3D position solved together by bundle adjustment, with a per-tilt axis and tilt-angle
  offsets refined afterwards. Without beads on the grid it aligns by patches.
- contours: texture patches placed on the tilt nearest 0°, followed from tilt to tilt with a forward-backward check,
  seeded again where they thin out, cut into pieces of `contour_len` tilts (16, overlapping by `contour_overlap` 4),
  each piece a 3D landmark, and bundle-adjusted as beads are.
- xcorr: the coarse alignment alone: each tilt cross-correlated with its neighbour after stretching by the cosine of the
  tilt, chained from the tilt nearest 0° outwards. Under auto it is a second starting point for sharpness.
- grouped: the landmarks of gold or contours adjusted again with robust weights, with rotation, tilt angle,
  magnification and skew solved in groups of neighbouring tilts, then local alignments in areas of the image, following
  IMOD's tiltalign (Mastronarde and Held 2017).
- features: compact dense objects of the tomogram measured in every tilt against their reconstruction from all other
  tilts and adjusted as landmarks of known depth, repeated from the new geometry until the shifts settle.
- sharpness: each tilt's shift moved to where the reconstruction of the other tilts puts compact objects (an autofocus),
  round after round; a round is kept only while other objects, not used to move the tilts, are predicted better. Shifts
  only.
- bundle: the landmarks adjusted with per-tilt magnification, skew and rotation and a deformation that varies smoothly
  over the image and with the accumulated dose; its strength is chosen by held-out landmarks.
- reproject: contours, then up to 4 rounds in which each tilt's shift is measured patch by patch against a reprojection
  of the tomogram; the number of rounds is chosen by the feature hold-out. Not run by auto.
- projection: coarse shifts, then each tilt matched against the reprojection of the tomogram made without it. Not run by
  auto.
- input: the input's own alignment, for example a RELION import's or a Tilt alignment polishing job's particle-refined
  one.
- progressive: projection matching after AreTomo (Zheng et al. 2022): from the coarse shifts, each tilt from 0° outwards
  matched against the reprojection of the already aligned tilts near it in angle, back-projected into a slab of the
  specimen's thickness (`specimen_thickness_a`, 0: estimated), the pass repeated as `prog_control` says. The tilt axis
  comes from the landmarks when they fit one; the tilt angles are the nominal ones. Under auto it is a candidate on
  series without gold beads. It never runs on a series where the bead check finds gold (beads on two of the three
  tilts nearest 0°; `bead_gate`), whichever engines are asked for: the auto engines run instead. It takes about three
  times as long as the other engines together.
- classic: one route set by `fiducial_nm`, `patch_method` (landmarks or projection), `tracker`, `reproject_rounds` and
  `warp_grid`, without other engines or a referee.

The *feature hold-out* is the referee: each tilt is predicted, at compact 3D objects of the tomogram that none of the
engines aligned by, from the reconstruction of all the other tilts, and correlated with its own image (80–40 Å). An
engine's own residual cannot serve, because each engine minimises its own residual: on a thick sample a set of
landmarks can fit one rigid geometry to 1 Å while the tomogram is still wrong by a smooth pattern of tens of Å. Given
`picks`, the hold-out is measured at half of the particles instead (the other half move the features and sharpness
engines).

Without gold on the grid (lamellae, in situ samples), the job first searches the tilt nearest 0° for beads
(`find_beads`). Gold produces dozens of dark blobs far above the image's intensity spread, with nearly identical
shapes (TS_01 of the tutorial: 59 blobs, shape agreement 0.96); a lamella gives a few dissimilar ones (EMPIAR-10988
*S. pombe* lamellae, de Teresa-Trueba et al. 2023: 1–4, agreement 0.64). Without beads the job aligns as with
`fiducial_nm` 0 and reports this in a warning. When patches are tracked on a grid with gold (`fiducial_nm` 0), beads
found on the 0° tilt (`bead_seeds_nm`, 10 nm) are followed as well, each kept whole as one landmark.

Settings of the engines:

- `tracker` (contours): seeded instead follows patches seeded once on the 0° tilt to the ends of the series; it loses
  most of its patches on lamellae.
- `warp_grid` (0, off): a smooth image warp per tilt (2 × 2 or 3 × 3 control values; −1 chooses by held-out
  landmarks), solved with the landmarks; tomograms and particle extraction apply it.
- `reproject_rounds` (0, off) acts in the classic route only: rounds of reprojection matching after the landmarks
  (the reproject engine chooses its own number of rounds). `landmark_angles` (off) adds, to projection matching, each
  tilt's own axis and tilt angle from patches tracked at the matched shifts. `thickness_a` (3000 Å) is the thickness
  of the slab that reprojections and the referee use.
- `prog_control` (aretomo) and `prog_reslab` (on) set the progressive engine's pass control and re-measure its slab
  after the first pass; they are described on the wiki page. `auto_progressive` (on) makes progressive a candidate of
  auto on series without gold beads; jobs made before it keep auto without progressive.

The job refuses an alignment in which a quarter of the tilts have fewer than 3 observations, and falls back to
projection matching (with a warning) where too few patches can be followed.

*Find the tilt axis in the images* (`axis_search`, on): the nominal tilt axis is compared with the axis that the tilt
images show, searched over the whole half circle. When the nominal axis fits clearly worse and differs by more than
`psi_range_deg` (5°), the alignment starts from the axis found in the images. Its direction (axis or axis + 180°,
which determines the hand) is taken from the defocus gradient across the axis. The TIFF movies of EMPIAR-10988, for
example, are the transpose of the .mdoc's camera frame rotated by 180°, so the axis in them is at 185°, not at the
.mdoc's 84.7°, and every alignment started from 84.7° failed. *Tilt motion correction & CTF* performs the check first
(`axis_search`, see the previous section), so the alignment normally starts from the right axis.

Every alignment is also checked in the way that stepping through the aligned tilts would reveal errors. The tilt table
contains a *Jump* per tilt, the distance by which that tilt is out of line with its two neighbours in tilt angle (Å,
at 40 Å resolution), next to the *Step* between neighbours. A smooth slide from tilt to tilt (material at several
heights, gold on both ice surfaces) appears in the steps but is not a jump. A smooth drift does not appear in the
jumps either; the landmark halves and the hold-out catch it. On the Tilt series page the tilts are shown aligned by
default (tilt axis vertical, shifts removed). Untick *aligned* to show the recorded images.

*Leave out tilts that do not follow* (`reject_tilts`, auto) removes tilts that the alignment cannot place and
aligns the series again without them, for at most three rounds. A tilt is left out when it matches none of its
neighbours in the coarse correlation (a blank or streaked image), when it shows less than *Least area in view*
(`reject_coverage`, 0.5) of the area that a tilt near 0° shows (the stage moved the area out of the field), or when
it remains more than *Largest jump kept* (`reject_jump_a`, 150 Å) out of line with its neighbours. Each tilt left out
is listed with its reason in the run log, the job's warnings and, on the Tilt series page, the tilt's state ("does
not follow the series"). When more than *Most tilts left out* (`reject_max_share`, 0.5) of a series would go, the
series is reported as not aligned instead. On the 48 lamella series of EMPIAR-11983, 25 series kept every tilt, 22
lost 1–18 tilts (mostly the highest tilts, or tilts at which the stage had moved the area out of view), and one was
reported as not aligned; the tutorial's TS_01 and TS_03 lost only their blank −60° tilt.

*Leave out tilt series* (`exclude_series`, names or patterns such as `NAV_*`) removes whole series; Reconstruct
tomograms and Pick in tomograms have the same setting. On the Tilt series page, *Leave out this tilt series* marks the
series shown, and *Align again without them…* opens a new alignment with the marked series (and tilts) left out. A
series left out by hand and one that could not be aligned are shown and passed on in the same way: no tomogram, no
picks.

## Reconstruct tomograms

**Reconstruct tomograms** back-projects the aligned tilts into tomograms ([wiki page](/docs/wiki/tomoreconstruct)).
Its `tilts` input takes any job holding a tilt series: an alignment (**Align tilt series**, or an import that carries
one) or the corrected series of **Tilt CTF refinement** or **Tilt alignment polishing**. Only finished jobs are chosen
by default. From a corrected series the tomogram uses the refined per-tilt shifts, image warp and tilt rotations and
the tilts the series leaves out; the refined defocus and astigmatism are used only when `ctf` is flip or deconv (the
job suggested after **Tilt CTF refinement** opens with `ctf` flip). The tomogram then has the geometry and CTF of an
extraction from the same series, and picks made in it fall where that extraction cuts. Per-tilt amplitude scales and
B-factors and per-particle motion apply to particles only and are not used; the job's log and summary list the
corrections the series records and which of them were applied.

The defaults give 10 Å voxels (`apix`) without CTF correction (`ctf` none); the slab is `thickness_a` thick (3000 Å),
centred on the alignment's centre. Preset **For looking and picking (10 Å, deconvolved)** sets `ctf` deconv, for
visual contrast: use it for looking at tomograms and for picking spheres. For template matching keep `ctf` none:
template matching applies the CTF to the template, and was measured on such tomograms (on a deconvolved tomogram the
matcher leaves the CTF out of the template, a combination that has not been measured). Even / odd half tomograms
(`halves`, on) are reconstructed for denoising, wedge filling and a resolution estimate (`half_cc_20_60` in the
summary).

`weighting` sets the filter each tilt gets before back-projection: sirt_like (the default), ramp (weighted
back-projection) or none (a plain back-projection). sirt_like is one back-projection with the filter that
`sirt_iterations` (30) iterations of SIRT (simultaneous iterative reconstruction) would apply (Zeng 2012). It keeps the
ramp at low resolution and weights finer detail less, which gives more contrast and smoother noise at the cost of a
ramp reconstruction. On 12 public tilt series with annotated ribosomes (CryoET Data Portal; 10 Å, the deposited
alignment, picks within 140 Å), the best F1 score of template matching changed by -0.007 to +0.105 from the ramp to
sirt_like with 30 iterations, that of the pretrained picker by -0.037 to +0.072 and that of blob picking by +0.034 to
+0.240, and the tomograms deposited for those series were closest to 20 to 100 iterations. **Pick in tomograms** takes the cut-off for such tomograms from a
phase-randomised copy (see [Pick in tomograms](#pick-in-tomograms)). Extract tilt stacks cuts particles from the tilt
images, so the weighting does not change the averages made from its stacks. **Crop subtomograms** cuts its cubes out of
the tomograms, so they keep the filter (its log names it); the effect on **Subtomogram averaging (3D)** has not been
measured, and `weighting` ramp gives weighted back-projections for it.

*Erase gold beads* (`erase_gold`, off; `gold_nm` the bead diameter, 10 nm) removes the streaks that gold fiducials
leave across a tomogram. Each bead is found as a 3D point, the same dark, round disk in every tilt at the projection
of that point, and its disk (with the bright Fresnel fringe) is filled with noise of its surroundings in every tilt
before the back-projection; the recorded tilt images are not changed. Auto erases where the gold check of Align tilt
series finds beads; on erases wherever beads are found. The *gold* switch of the *Tilt series* view draws the erased
disks over each tilt. On the tutorial's series nearly every tracked bead was erased, picking was unchanged, and the
half tomograms agreed less (the beads' streaks are the same in both halves, so they had raised the agreement). Erasing
is therefore a choice for looking at tomograms, not a default.

### Denoise tomograms

**Denoise micrographs / tomograms** (`Denoise`) on a Reconstruct tomograms job trains a 3D network on the two half
tomograms (Noise2Noise, as cryoCARE does; Buchholz et al. 2019) at the tomogram's voxel size and denoises every
tomogram ([wiki page](/docs/wiki/denoise)). The defaults train for 300 s (`time_s` 0) on the first 20 tomograms
(`train_items`, at most those that exist), 2 of them held out (`held_out`), and denoise each full tomogram
(`inference` auto). The tomogram view's *Denoised* switch shows the denoised tomogram in the slices and in 3D, with the
picks in the same places. Started beside a running Reconstruct tomograms job, it denoises each tomogram as it is
written. Denoised tomograms are for looking at, picking (by eye, or **Pick in tomograms** on the Denoise job itself or with `tomogram`
denoised) and segmentation: subtomograms are always cut from the tilt images.

Half tomograms made from the even and odd tilts (`half_split` tilts) are refused for training: each holds every other
plane of the tilt series, so they share signal only at the lowest resolutions, and the held-out score would reward
deleting the rest. A network trained on frame halves (**Trained network from**) can denoise such tomograms, at its own
voxel size or a finer one.

### Fill the missing wedge

**Fill the missing wedge (tomograms)** (`TomoDewedge`) on a Reconstruct tomograms job with half tomograms trains a 3D
network that fills the missing wedge and denoises at the same time, by the DeepDeWedge method (Wiedemann and Heckel
2024; [wiki page](/docs/wiki/tomodewedge)): sub-tomograms of both halves are turned at random, the input is given the
missing wedge once more, and the output is compared with the other half only on the Fourier components that half
measured. The defaults train one network for 1200 s (`time_s`) on the first 4 tomograms (`train_items`, fewer when
they do not fit in half the free host memory), on cubes of 64 voxels (`patch_px`, smaller in thin tomograms), keeping
a strip of each tomogram out for the held-out scores (`hold_out`). The paper's missing-wedge updates of the inputs
(`n_updates`) are off by default: they gave no measurable gain on the data sets tested. Every tomogram is then filled
from its two halves (`inference`).

Tilt series without movies (imported stacks) get half tomograms from the even and odd tilts (Reconstruct tomograms
with `half_split` tilts); such halves agree only at low resolution, so the job trains and fills only the band where
they agree and keeps the raw tomogram above it. On EMPIAR-10045 this left the tomograms nearly unchanged at
100–40 Å: halves from movie frames are needed for a useful result.

The tomogram view's *Show* menu switches between raw, denoised and wedge-filled tomograms on the same grid, picks in
place. Filled tomograms are for looking at, picking and segmentation; **Segment membranes** takes them and marks its
areas and meshes as including predicted density, and **Pick in tomograms** searches them with `tomogram` wedge_filled
(positions only). Every particle job reads the tilt images, because the filled wedge is a prediction, not data. On
EMPIAR-10988 neither template matching nor the learned picker found ribosomes better in filled tomograms than in
denoised or raw ones.

### Segment membranes

**Segment membranes** (`MembraneSegment`) on a Reconstruct tomograms job, or on a Denoise job of one (its denoised
tomograms are segmented), finds sheet-shaped density of a given thickness without a trained network
([wiki page](/docs/wiki/membranesegment)): a Hessian sheet measure at scales set by `thickness_a`, plate voting along
each sheet (`bridge_a`, 40 Å: gaps up to about this long close), thinning to the middle of each sheet (`thin`), and a
two-level threshold with connected membranes kept by area (`min_area_nm2`, 2000 nm²). Its outputs per tomogram are a
label map on the tomogram's grid, one surface mesh (.obj, in Å) per membrane and a table of areas.

The default `thickness_a` of 45 Å suits a lipid bilayer in a tomogram of 10–14 Å voxels. A membrane carrying a
protein layer is thicker: the tutorial's VLPs (bilayer plus Gag lattice) need about 90 Å (19 of 47 annotated shells
found at 90 Å, 1 of 47 at 45 Å). The automatic `threshold` is 1.5 times the value that 0.02 % of the voxels of a
phase-randomised copy of the tomogram's centre exceed. On the tomogram page the *Membranes* panel shows the labels
over the slices and as points in the 3D view, and changes the threshold for one tomogram or all of them in seconds
(the stored response is labelled again; 0 returns to the automatic value). Raise the threshold when pieces of crowded
cytoplasm are labelled, lower it when membranes break into pieces. Membranes whose normals face the beam lie in the
missing wedge and are missing from the labels as from the tomogram: a vesicle appears as two arcs in an xz section.
Denoised tomograms as input gave about as many VLP shells with half the false membranes.

## Pick in tomograms

**Pick in tomograms** finds particles in the tomograms ([wiki page](/docs/wiki/tomopick)). *Picking mode* (`mode`,
default template):

- **spheres**, preset **Spheres: virus-like particles**: spherical shells with radii between `radius_min_a` and
  `radius_max_a` (preset 300–650 Å) and a shell thickness of 120 Å (`shell_width_a`). Particles are placed on the
  sphere surfaces every 60 Å (`spacing_a`), with the surface normal as a tilt prior. Spheres whose best radius lies at
  a limit of the range are discarded, so the range must bracket the spheres in the sample. Tutorial: 32 of 47
  annotated VLPs found, 0.5 s per tomogram.
- **template**, preset **Template matching (15°)**: a reference map (`reference`, dense material bright, any pixel
  size) searched over rotations (`angle_step_deg`), with the missing wedge and the CTF applied to the template. Set
  the symmetry and the diameter (`diameter_a`). With `angle_step_deg` 0 (the default) the step is chosen from the low-pass and the diameter (the step that moves the particle's edge by
  one resolution element). `search` cascade (the default) first searches a binned tomogram on a coarser rotation grid
  (`sieve_apix`, `sieve_step_deg`), then refines every position scoring more than `site_z` standard deviations above
  that search's mean at the full angular step; its threshold is the score expected for `fp_ratio` false picks in the
  full search it replaces. When the coarse search would save little, the job runs the exhaustive search, which scores
  every rotation at every voxel and keeps the automatic threshold: the median plus 4 robust spreads (`threshold_k`) of
  the candidates' scores. On EMPIAR-10988 TS_027 (ribosomes, 13.48 Å voxels, 7° steps, one RTX PRO 6000 GPU) the
  cascade took 87 s, the exhaustive search 20 min and pytom-match-pick 34 min, with best F1 scores against the DeePiCt
  annotations (match distance 135 Å) of 0.75, 0.76 and 0.75. At the default cut-off the cascade kept more picks than
  pytom-match-pick (2,103 against 1,705; F1 0.72 against 0.75); raise the threshold or lower `fp_ratio` for fewer. On
  the tutorial (C6 reference, 200 Å) the best F1 against RELION's refined particles was 0.26–0.50 per tomogram with
  15° steps and 0.29–0.53 with 7° steps (cascade); it is a lower bound, as RELION's refined set holds only part of each
  lattice. Several GPUs in `gpus` match one tomogram per GPU.
  - Membrane proteins on vesicles: give a spheres pick of the same tomograms as `surface`. Only positions between
    `surface_min_a` and `surface_max_a` outside its fitted membranes are then searched. `normal_cone_deg` keeps the
    template's z axis (its symmetry axis) within that angle of the membrane normal (`normal_sign` +1 pointing away
    from the membrane, −1 towards it, 0 either). `local_norm` scores each candidate against the other positions on its
    own vesicle, because membranes raise every correlation near them. Assess such picks against a phase-randomised
    template and random surface points processed in the same way, not against the mirrored template: at template
    matching resolution the mirrored template is nearly the same map (EMD-42593 and its mirror image correlate at 0.80
    at 20 Å). Spheres picks keep two shells fitted to one vesicle (or to touching vesicles) in the same half set.
  - `tm_statistics` replaces the threshold with that of pytom-match-pick: the score expected for `fp_ratio` false
    picks per tomogram, computed from the spread of the scores over every voxel and rotation. `tophat` discards
    candidates that are not sharp peaks. `phase_random_template` subtracts the scores of a phase-randomised template.
    On EMPIAR-10988 (20 Å voxels) `tm_statistics` gave the same F1 as the default threshold, while `tophat` and
    `phase_random_template` lost picks; leave both off on binned tomograms. Both are left out of the New job form for
    this reason; the Python API and MCP still set them.
  - Controls: `null_tomogram` phase-randomises every tomogram before matching (same amplitudes, no particles), so its
    picks estimate the false picks that noise alone gives at the cut-off. A template's mirror image is a second
    control for chiral complexes: on the real particles the right hand scores higher.
  - `specificity` (off) checks whether the picks are the template's complex or only dense objects of its size, which
    the cut-off cannot tell apart. At every kept pick, scrambled copies of the template (same size, radial density
    profile and power spectrum, no shape), its mirror image and an optional `specificity_decoy` map find their own
    orientation, and all of them are then scored in the band between the search's low-pass and the reconstructed
    tomogram's resolution, which the search did not use. The job reports, per tomogram and for all picks, how far the
    template leads the scrambled copies in units of their own spread and at what share of the picks it scores best;
    it warns ("weak" below 1, "not specific" when the lead is not significant) and drops nothing. It needs a
    reconstructed tomogram at least three times finer than `lowpass_a`; at the tomogram's own voxel size with the
    default low-pass there is no band left, and the check reports "not assessed". On 7 lamella tomograms of
    EMPIAR-13735 with annotated ribosomes (search at 12.8 Å, low-pass 32 Å, test band 32–21 Å) the ribosome template
    led by 1.13 to 1.60 on 6 and by 0.93 on the seventh, and the picks that match an annotated ribosome led by more
    than those that do not (on one tomogram 1.40 against 0.55). In 8 tomograms of a sample from our laboratory, where a sphere
    and a proteasome map as templates gave about as many picks as the ribosome template, the ribosome template's
    picks led by 0.52 (weak). The limits were chosen on these data, so this is not a held-out test. The check took 3
    to 9 % of the search's time.
  - `tomogram` chooses what template, blob, spheres and filament picking search: the reconstructed tomograms (raw,
    the default), or the copies made by the newest finished **Denoise micrographs / tomograms** job (denoised) or
    **Fill the missing wedge (tomograms)** job (wedge_filled) of the same Reconstruct tomograms job, at the copy's
    voxel size. A Denoise or Fill the missing wedge job chosen as the `tomograms` input picks in that job's own copies
    (the job's Next list offers it; **Pick by hand in tomograms** on such a job shows its copies). The picks are
    positions in Å and are cut from the tilt images like any others.
  - `cutoff`: the noise of a denoised, wedge-filled or SIRT-weighted tomogram is correlated over many voxels, so a
    cut-off computed from the search size (every voxel and rotation an independent trial) keeps almost nothing there.
    `cutoff` null runs the same search on a phase-randomised copy of each tomogram and puts the cut-off where about
    `fp_ratio` of that search's peaks would pass, from an exponential fit to its highest peaks, never above the
    search-size cut-off; the search then runs twice. `cutoff` auto (the default) does this for denoised, wedge-filled
    and sirt_like tomograms, and for other tomograms wherever the cut-off would otherwise come from the search size
    (the cascade search, or `tm_statistics`); an exhaustive search keeps its candidate-noise threshold. In control runs
    on EMPIAR-10988 (`fp_ratio` 1) the copy's cut-off let 0–2 picks of noise through per tomogram. An existing
    Pick in tomograms job whose settings predate this rule keeps the cut-off it was made with when it is run again or
    re-thresholded: the search-size (erfc) cut-off on raw tomograms. To use the rule above on such a job, set `cutoff`
    to auto or null explicitly.
- **learned**: a small 3D network trained on the user's own picks (`positives`: a pick job, for example **star** or
  picks kept by hand, or a RELION particles.star), then applied to every tomogram of the job. Give the particle
  diameter (`diameter_a`). If only a small fraction of the particles were picked, also give the approximate number of
  particles in one training tomogram (`expected`); the network then treats the unpicked particles as unlabelled rather
  than as background, and too low a count makes it learn them as background. The default threshold keeps the picks
  whose false discovery rate (FDR), estimated by running the network on phase-randomised tomograms, is below `fdr_q`
  (0.1; `threshold_rule` fdr). This null model contains no membranes, gold, carbon or ice, so hits on such features are
  not counted as false: the estimate is a lower bound, and the true FDR can exceed `fdr_q` on tomograms that contain
  many such features. `threshold_rule` heldout keeps 95 % of the picks held back from training (high recall, but three
  to four times too many picks). The trained network is saved with the job, and another job can reuse it (`network`)
  without training. On EMPIAR-10988 (ribosomes, trained on one tomogram and applied to another), F1 was 0.57–0.70 from
  50 positives and 0.68–0.78 from 100 (template matching 0.73); training took about 2 minutes and picking 20 s per
  tomogram on one GPU.
  Candidates rejected by hand in a **Pick by hand in tomograms** job (`negatives`: that job) are certain background
  for the training: the network is penalised for any response near a rejected candidate that is not near a labelled
  pick, and a quarter of the training crops are centred near one. The option is used only when such a job is given,
  and needs hand-picked positives (`positives`). On EMPIAR-10988 retraining on a review of 300 candidates did not
  raise F1 by at least 0.02 in every run, so it is not applied unless asked for.
- **pretrained**: a 3D network trained in advance by Celeris on annotated tomograms of the CryoET Data Portal (CC0
  data: the simulated and phantom tomograms of the CZII object-identification challenge, simulated cellular
  tomograms and cellular tomograms with annotated ribosomes and other complexes), shipped with Celeris (9.1 MB). It is
  an option and never the default. It reads each tomogram resampled to 10 Å and gives one heatmap per particle class
  it was trained on and a generic heatmap for any particle; `pretrained_class` chooses the heatmap to pick from
  (generic needs `diameter_a`; a named class has its own diameter). The network's input is fixed, so `pick_apix`,
  `lowpass_a` and `highpass_a` are refused.
  Its picks are meant to be generous: pick most particles together with false ones, then sort them by
  classification. With `pretrained_threshold` auto (the default) and no picks given, each class keeps the
  candidates above its validation threshold. That threshold, shipped with the network, is the one with the best
  F-beta 4 (recall weighted 16 times precision) on validation tomograms it was not trained on: 24 runs of the CZII
  challenge's public test set for its classes, and 6 cellular tomograms with hand-annotated ribosomes for the
  ribosome and generic classes. The generic class also keeps at least as many candidates per tomogram as particles
  of `diameter_a` would fill a tenth of its volume, because its scores shift between data sets. On the validation
  tomograms this floor raised the share of ribosomes picked within one radius from 0.82 to 0.93. The false
  discovery rate rule of learned picking (`pretrained_threshold` fdr) keeps too few generic picks, because that
  heatmap scores phase-randomised copies as highly as the tomogram: on one 70S-ribosome test tomogram it kept 298
  picks for 353 annotated ribosomes.
  Picks given as `positives` fine-tune the network for `finetune_steps` (500), and the fine-tuned network is saved
  for `network`; the threshold then keeps 95 % of the picks held back from fine-tuning. In tests this did not help
  (F1 at the best threshold, picks matched one-to-one within 135 Å): on cellular validation tomograms, fine-tuning the
  generic class on 30 ribosome picks gave 0.51, against 0.54 without it; on three test sets of ribosomes, fine-tuning
  on 300 picks changed F1 by +0.02 and 0.00 on two of them and lowered it from 0.86 to 0.75 on the third.
  The test tomograms below are the depositors' reconstructions. On 12 public tilt series reconstructed by
  **Reconstruct tomograms** at 10 Å, the default weighting sirt_like (30 iterations) instead of ramp changed the
  ribosome class's best F1 (picks within 140 Å) by -0.037 to +0.072, mean +0.028, higher on 9 of the 12.
  What it was measured to do well and badly, on test tomograms from portal depositions it was not trained on, with
  no references, matched one-to-one when the cubes of the class diameter overlap with an intersection over union
  above 0.6, F1 at the best threshold:
  - Ribosomes in cells: F1 at the best threshold 0.553 on a set of 70S ribosomes (TomoTwin's own workflow with five
    reference particles: 0.581), 0.600 and 0.256 on two sets of 80S ribosomes (defocus and phase-plate data). At the
    automatic threshold (`pretrained_threshold` auto), a pick counted when within one radius of an annotated ribosome:
    the ribosome class kept 0.89 of the 70S ribosomes and 0.80 and 0.92 of the 80S ribosomes (F1 0.73, 0.76 and 0.72,
    against 0.74, 0.77 and 0.86 at the best threshold; on a fourth set of three tomograms 0.78, F1 0.37, against 0.49 at
    the best threshold); the generic class, with its over-pick floor, kept 0.87, 0.78 and 0.91 of them (F1 0.44, 0.68
    and 0.68). These sets also informed the automatic threshold rule (a shortfall of the false discovery rate rule showed
    on one of them), so the numbers at the automatic threshold are development results, not an independent test. With
    the candidates of the ribosome class kept at five times the number of annotated ribosomes, 0.97 of the 70S ribosomes
    had a candidate within half a radius and 0.98 within one radius.
  - Centring: on the two 80S sets the same over-picking found 0.72 and 0.66 of the ribosomes within half a radius but
    0.90 and 0.95 within one radius, so there many centres are off by about a quarter of the diameter. Refinement
    corrects such offsets, but a small box or a tight `min_distance_a` can lose particles.
  - Smaller proteins and proteins it was not trained on, F1 at the best threshold: RuBisCO in cells 0.155 (TomoTwin's
    own workflow: 0.053); fatty acid synthase, ATP synthase and V-ATPase 0.03 or less, as for TomoTwin. At the
    automatic threshold the generic class kept 0.10 of the RuBisCO complexes within one radius. Use template matching
    or learned picking for them.
  - The CZII challenge's private test set (364 phantom runs, the challenge's weighted F-beta 4 at the
    per-class thresholds set on validation runs): 0.732, against
    0.789 for the winning entry. The gap is in the two classes weighted double, beta-galactosidase (0.56 against
    0.69) and thyroglobulin (0.62 against 0.67); ribosomes (0.89 against 0.91), apo-ferritin (0.92 against 0.93) and
    virus-like particles (0.95 for both) are close.
- **membrane**, preset **Membrane surface (60 Å spacing)**: particles on membranes, with the membrane normal as their
  pose prior (tilt prior 90°). Give the surfaces as `surfaces`: a **Segment membranes** job (each of its labels, or
  those listed in `membrane_labels`, is meshed and put back on the label's edge) or a **Pick by hand in tomograms** job
  (its surface, sphere and ellipsoid models). Particles sit on the face chosen by `membrane_side` (out, in or both; the
  inside is the filled cavity of a closed vesicle, and an open sheet has no inside), at `membrane_offset_a` from the
  membrane along its normal, about one per `spacing_a` squared of area; with `min_distance_a`, a particle closer than
  that to an earlier label's is left out. Samples outside the tomogram are dropped in this mode even at `margin_a` 0.
  The in-plane settings of a hand-picked model (`inplane`) are not used here: the in-plane angle is random. The missing
  wedge removes the tops and bottoms of vesicles, so many labels are open sheets, whose both faces count as out, and a
  label is thicker than the bilayer. On the tutorial (90 Å thickness) picks lay about 60 Å inside or outside the
  membrane, and 43 % of their normals pointed inwards: check the open-label warning and the side of the picks before
  using their normals as priors.
- **blob**: solid spheres of a given diameter. In a crowded cell most blob candidates are dense objects, and the
  automatic threshold, which takes the candidates as mostly noise, does not suit them; `blob_threshold` split sets
  it between the background and particle scores instead (ribosomes in 7 public cellular tilt series: mean F1 0.13 to
  0.32 on the 5 series the rule was chosen on, 0.17 to 0.22 on 2 others). It keeps far too many picks in a sparse
  sample, so it is not the default.
- **filament**: filaments traced in 3D (actin, microtubules, amyloid fibrils in cells), with segments placed along
  them. Give the filament's diameter (`filament_width_a`; actin about 70 Å, a microtubule about 250 Å); the tomogram
  is binned to a sixth of it for tracing. An oriented line filter (a Gaussian elongated along each of about 130
  directions) gives the line evidence; traces follow it from strong seeds in steps of a quarter width, turning at most
  `filament_bend_deg` (20°) per width, and crossing filaments are kept as two. Each filament's score is the median of
  its line evidence in standard deviations of a phase-randomised copy of the tomogram, so a threshold keeps or drops
  whole filaments; the automatic threshold expects about one filament of that copy above it. Three things are dropped:
  stretches lying on membranes (a sheet test), traces steeper than `filament_max_elevation_deg` (50°) out of the
  specimen plane (the missing wedge stretches noise along the beam), and filaments running nearly perpendicular to the
  tilt axis, whose height the tilts do not measure. Segments are placed every `filament_step_a` (0: half the width; use
  the helical rise or a multiple of it when it is known). Each segment's subtomogram frame has its z axis along the
  filament, so the particle pose starts at tilt 90°, psi 0° with those values as priors (RELION 5's convention for
  filaments), and the filament id is written as `rlnHelicalTubeID` in the RELION picks. A filament, and every filament
  touching or crossing it, is kept in one half set, because neighbouring segments share images. Refine with
  `sigma_tilt_deg` and `sigma_psi_deg` (Subtomogram refinement) to keep the helical axis along the trace; `psi_flip`
  allows either polarity.
  For dense bundles (stress fibres, filopodia) set `filament_bundles`: the missing wedge merges filaments stacked along
  z into what looks like a membrane, and the sheet test then looks only within the specimen plane. Membranes standing
  across the specimen plane are then traced too, and the automatic threshold is too strict (a phase-randomised bundle
  keeps its parallel texture), so set the threshold from the picks. The two parts of `filament_bundles` can also be set
  apart: `filament_sheet_test` (plane keeps flat tubes lying side by side under a second layer in a thick lamella, off
  drops the test) and `filament_seed_z` (0 for the default, else at least 2.5; the automatic threshold still keeps only
  filaments with a median z of at least 4). Under plane a membrane lying flat in the specimen plane is still dropped,
  but a membrane standing across it (the sides of a vesicle) is traced like a filament. The specimen plane is the
  tomogram's xy plane, and the plane test moves at most 40° out of it, so a lamella tilted further than that needs a
  tomogram turned onto the lamella before picking. On simulated tomograms the defaults traced 90–99 % of isolated,
  bent and crossing filaments and nothing in noise; on a stress fibre of the CZ cryoET Data Portal (dataset 10002) the
  strongest traces were chains of dense particles above the bundle, not actin. Look at the top-scoring filaments before
  trusting a threshold, and use `null_tomogram` as a control.
- **filament_net**: filaments found by a small 3D network trained on filaments you already trust, then traced as in
  the **filament** mode. Use it when the automatic tracer misses filaments, for example in dense parallel arrays and
  bundles. Give the trusted filaments as `positives` (job numbers, separated by commas): a **filament** pick, a **Pick
  by hand in tomograms** job with drawn filaments, or a subtomogram refinement of filament segments, whose kept
  segments are the filaments that refined well. `filament_label_score` and `filament_label_min_segments` (3) restrict
  them further (a drawn filament is always trusted, however short). The width comes from the filament pick (or the
  hand-picking job's diameter) unless `filament_width_a` is given. Downstream of a hand-picking job only the rows of
  its filament models count; a hand-picking job without filament models is refused.
  The network learns the filament axes: voxels within 0.15 widths of a trusted axis are positive and the rest of the
  filament's body is background. Every filament the automatic tracer found (`filament_left_out` auto), including those
  under its threshold, is left out of the training wherever it is not a trusted filament, so that filaments nobody
  marked are not learned as background; candidates rejected by hand (`negatives`, a hand-picking job) are background
  even there. When the filament pick ran with `filament_sheet_test` off, the stretches of its candidates that lie on
  sheets (membranes) stay unlabelled. All other voxels are unlabelled (positive-unlabelled learning). Up to 15 % of
  the trusted filaments (at least one of five or more) are held back from training for the held-out threshold, as
  whole filaments: the same filament given twice (a refinement and its filament pick, a filament drawn on a traced
  one) is held back or trained on as one; filaments that only cross stay separate. With fewer than five per tomogram
  they are held back across the tomograms; with fewer than five in all none are. Without a held-out threshold
  (nothing held back, or fewer than three held-back filaments covered by a trace that follows no trained filament)
  `threshold_rule` heldout falls back to 0.5, with a warning that gives the reason.
  The network is then applied to every tomogram of the job, and the tracer follows the ridges of its output. A
  filament's score is the median probability along it, and the automatic threshold (`threshold_rule` fdr) keeps the
  filaments whose false discovery rate, counted against the same network and tracer on phase-randomised tomograms, is
  at most `fdr_q`. As in learned mode the estimate is a lower bound: filaments traced on membranes, lamella or carbon
  edges are not counted as false. The held-out rule (`threshold_rule` heldout) keeps 95 % of the held-back filaments
  that a trace covers (a trace that also follows a trained filament is not counted); held-back filaments that no
  trace covers cannot be kept by any threshold and only lower the reported held-back recall. The probability maps are saved with the job, and another job can pick with the
  trained network (`network`) without training, at the voxel size and contrast it was trained with (a different
  `invert` or a tomogram too coarse for that voxel size gives a warning). The classical tracer's
  `filament_sheet_test`, `filament_seed_z`, `filament_bundles`, `null_tomogram` and `membranes` are not used in this
  mode and are refused when set. On simulated parallel arrays and bundles the network found most filaments only when
  a few filaments the tracer had missed were drawn by hand in the training tomograms: it learns only the kinds of
  filament it is shown. To teach it packed arrays, draw a few filaments of an array in a **Pick by hand in
  tomograms** job and give that job together with the other trusted filaments (`positives` "12, 15", for
  example); the drawn filaments are trusted however short. The trusted filaments are often the isolated ones
  (filaments in arrays refine less well), so the filaments of an array are unlabelled and the network learns them as
  background: in a test tomogram with an array of tubes packed side by side, the network trained without hand-drawn
  array filaments gave a probability near zero on all but two of the array's stripes. `filament_arrays` (on by
  default; off for jobs made before it) follows tubes of an array that the network does mark: it reads each
  filament's direction at 0.4 of the width instead of the full width, which treats a packed array as a sheet, and
  keeps a weaker parallel trace at least 0.75 widths from a stronger one when it belongs to a regular array (a third
  parallel trace beyond it, on the side away from the stronger one, at the same spacing within 25 %), instead of
  dropping it as a side lobe. Two unequal walls of a single hollow tube stay one filament when the weaker wall's
  median probability is under 0.6 of the stronger wall's and nothing parallel lies beyond it at the walls' spacing
  that it could belong to; walls of more nearly equal strength are two filaments under either rule set.
  Tubes lie closer than one width only when `filament_width_a` is set below their outer diameter. On simulated
  probability maps with ten parallel tubes (peak values 0.5-0.9, eight maps, threshold 0.15) it followed 9-10 of 10
  tubes 0.84 widths apart against 6-8 with the old rules, and 10 against 6-8 at 1.1 widths; with equal peak values
  1.1 widths or more apart both follow all ten. On 25 tomograms of hollow tubes (width 330 Å, outer diameter about
  455 Å, 21 tubes marked by hand) it raised the precision of the picks by 0.02-0.04 at thresholds 0.15-0.7; it found
  20 of the 21 marked tubes at threshold 0.15 as the old rules did, 19 at 0.5 against the old rules' 20, and 19 at 0.7
  as they did, and it found no additional tube in a packed array, where the network's probability was the limit.
- **star** / **annotations**: a RELION 5 particles.star / optimisation_set.star (refined origins applied), or RELION's
  sphere annotations (`spacing_a` 60 reproduces the tutorial's sphere picks exactly). With a RELION trajectory set
  (`trajectories`: the motion.star of RELION's Polish, or empty for the one an optimisation set names), each
  particle's per-tilt displacement is imported as well, and Extract tilt stacks cuts every image at the moved
  position. On the tutorial's polished tilt series and final particles (box 512, crop 192, C6) the reconstruction of
  the extracted stacks read 3.28 Å in RELION's FSC mask, the same as RELION's own reconstruction from the same files;
  without the trajectories it read 3.31 Å.

The page shows the picks on the tomogram's slices and in 3D (see [Looking at the data](#looking-at-the-data)).
Candidates keep their scores, so a new threshold requires no new matching: move the threshold, then use *Keep these:
new job*.

## Pick by hand in tomograms

**Pick by hand in tomograms** places particles by hand on the slices of a **Reconstruct tomograms** job
(`tomograms`), with geometric models in the manner of Dynamo's model catalogue (Castaño-Díez et al. 2017;
[wiki page](/docs/wiki/tomohandpick)). Each model is fitted when it is saved, kept in the job, and can be opened and
changed until the job is confirmed:

- a point: one click; a second click sets a direction (a dipole), which becomes the particle's pose prior;
- a sphere: four or more clicks on its rim (a circle when every click lies in one slice);
- an ellipsoid: six or more clicks on its rim (nine or more for an ellipsoid turned against the tomogram's axes);
- a filament: a path of clicks, joined by a smooth 3D curve;
- a surface: contours drawn in two or more parallel slices of one orientation, joined into a surface, and one click
  on the side the particles sit on.

On confirm, each model is sampled into particles. Spheres are sampled as the spheres of **Pick in tomograms**: the same
sphere gives the same number of particles at the same spacing (`spacing_a`, default 60 Å). Ellipsoids and surfaces get
about one particle per `spacing_a` squared of their area, filaments one every `spacing_a` along the curve. Every
particle's direction (the surface normal, the filament's axis or the point's direction) is its pose prior (tilt prior
90°); a point without a direction has no pose. The angle about the direction (`inplane`) is random (the default),
fixed, or, for filaments, helical: steps of `twist_deg` from one segment to the next. Particles outside the tomogram
are counted and kept, as in **Pick in tomograms**, so that **Extract tilt stacks** decides which of them it can cut;
with `min_distance_a`, a later model's particles that come closer than that to an earlier model's are left out. Half
sets are assigned by object: models whose particles lie within the particle diameter (`diameter_a`, required to
confirm) of each other are kept in one half set, so that neighbouring particles, which share background, are never
split between the two half maps.

On the tutorial (tomograms at 10 Å), each of the 47 annotated VLPs was fitted as a sphere from five clicks on its rim
in two slices, with the clicks moved at random by 10 Å; the centres came within 15.2 Å of the annotated centres
(median) and the radii within 0.5 %, and the spheres gave the same particles as **Pick in tomograms** in annotations
mode.

With a picking job in the same tomograms as `candidates`, its picks are gone through as well: each candidate is
accepted, rejected or left to the score threshold (`threshold`). The output is a picks table of the same form as that
of **Pick in tomograms**, with three more columns (the model, its kind, and the review decision), so **Extract tilt
stacks** and the other jobs that read 3D picks take it as they take automatic picks. Rejected candidates are kept with
their decision and are not extracted. A confirmed job can be opened again until a job that uses its picks has started.

### The page: tools and keys

The tools are in the *Slices* view of the tomogram page (XY, XZ and YZ); the shapes are drawn there only, not in
*Oblique* or *3D*, where the picks are shown but not edited. Each tool has a key, and the same keys act as the buttons:

| Tool | Key | What it does |
|---|---|---|
| *Point* | P | A click places a point, a click on a point removes it, Shift-click sets the direction of the last point (Shift-click a point first to choose another). |
| *Sphere* | S | Clicks on the rim in any slices; the fit is drawn from the fourth click. |
| *Ellipsoid* | E | Clicks on the rim in any slices; the fit is drawn from the sixth click (ninth for a turned ellipsoid). |
| *Filament* | F | Clicks along the filament in any slices (at least two). |
| *Surface* | M | Clicks around the contour in this slice, C closes it, then the next slice; Alt-click sets the side the particles sit on. |
| *Select* | Esc | A click selects a shape, Delete removes it; with a shape selected, its tool key edits its clicks. |

Enter saves the shape being drawn and Backspace takes back the last click. A saved shape is listed under the slices
with its fit (the radius and rms of a sphere, the radii of an ellipsoid, the length of a filament, the area of a
surface); selecting it opens its spacing, in-plane angle, angle and twist, which can be changed without redrawing.
*Accept* and *Reject* keep or leave out a shape, *Remove the shape* deletes it. On the slices of this job the keys M and
F do not start the measuring tool (they are the surface and filament tools); the measure button of the tomogram page
still works.

### Review of candidates

With a picking job of the same tomograms as `candidates` (**Pick in tomograms** or another **Pick by hand in
tomograms** job), the page shows its picks as circles on the slices and the *Review* card:

- *Threshold*: the candidates scoring at least this are kept on this tomogram. *Apply to all* sets it on every
  tomogram (their own thresholds are removed) and *Input's picks* removes it, so that the input's own picks stand.
- A click on a candidate (with *Select* or *Point*) toggles it between accepted and rejected; these decisions stay as
  set, whatever the threshold. A click on empty space with *Point* adds a point. The spheres of a spheres pick are
  shapes: select one to accept or reject it, or edit it with S.
- *Next unseen tomogram* opens the next tomogram of the list that has not been opened. The card counts the candidates
  accepted, rejected and left to the threshold.

Candidates rejected by hand stay in the output table with their decision and are not extracted; give the job as
`negatives` of a learned **Pick in tomograms** job to train against them.

On confirm (*Confirm picks*), the models are sampled and the picks written as described above. A confirmed job is shown
read-only until it is opened again (*Reopen*), which is possible until a job that uses its picks has started.

## Import from Dynamo

**Import from Dynamo** reads a Dynamo particle table (`table`, a .tbl file) and the tomogram list its tomogram indices
refer to (`tomograms`: a .doc file, a .vll file or a Dynamo catalogue folder that holds one) and writes them as picks
in 3D ([wiki page](/docs/wiki/tomoimportdynamo)). Only the tomograms' headers are read; the tomograms must be on this
computer. Each pick keeps the particle's refined centre (the position in columns 24–26 plus the shift in columns 4–6),
its orientation (Dynamo's tdrot, tilt and narot, converted to Celeris's convention), its tomogram index, tag, class,
cross-correlation score and missing-wedge columns. The original table and list are copied into the job folder.

- Pixel size. A table may refer to its tomograms at another binning. The table's pixel size is `apix` when it is set,
  else column 36 of the table, else the .vll file's apix, else the tomogram's. The tomogram's pixel size is
  `tomogram_apix` when it is set (it wins over the header, and a header that differs is named in the warnings: the
  header of EMPIAR-10045's tomogram 05 gives 2.2764 Å where the entry gives 2.17 Å), else the one in its header; when
  the header gives none either (0 or 1.0 Å in an MRC header, and every .em file), the tomogram is assumed to be at the
  table's pixel size, which the job states in its warnings. Positions are rescaled to the tomogram's pixel size and the
  job says so in its warnings (for example a table at 2.7 Å/px over a tomogram at 10.8 Å/px: positions divided by 4).
  A tomogram none of whose particles fall inside it is refused; when the tomogram's pixel size is known, the message
  gives the table pixel size that would place them, and otherwise it asks for `tomogram_apix`.
- Swapped axes. A tomogram written with IMOD's -flipyz or -rotx has its y and z axes exchanged relative to one written
  without. When more than half of a table's positions lie outside a tomogram and all of them fit it with y and z
  exchanged, the job stops and says so: list the tomogram the table was made on, or turn the tomogram (trimvol -yz or
  -rx). A few rows just outside a tomogram whose y and z sizes are close are only left out and counted.
- Rows that cannot be placed are left out and counted, never moved: rows whose tomogram index is not in the list, rows
  of listed tomograms whose file is not found, rows whose centre lies outside their tomogram, and, with
  `only_aligned`, rows whose aligned flag (column 2) is 0. The counts are key numbers of the job page.
- Frame. Positions are stored in Å about each tomogram's central voxel, as for picks made in Celeris. With `series` (a
  **Reconstruct tomograms** job), a tomogram whose file name (without extension) is the name of one of its tilt series
  is linked to that series and its positions go into the series' alignment frame. What the link checks depends on the
  file:
  - A tomogram that a **Reconstruct tomograms** job of this project wrote (the same file, as recorded by that job: the
    series' own tomogram, or one reconstructed at another voxel size or z offset) keeps that job's own frame: its
    central voxel at the origin and that job's z offset. That job must have reconstructed the same alignment as the
    series' set (the same tilt matrices and shifts); otherwise the job refuses.
  - Any other file (a tomogram from IMOD or AreTomo, or a copy) is mapped corner to corner: a particle's distance from
    the outer corner of the tomogram's first voxel is kept, as Dynamo does when it rescales a table and as IMOD's
    binvol bins a tomogram. The file must be the series' tomogram's size (at the same voxel size, the same number of
    voxels on each axis; at another, the same extent in Å within one voxel of the series' tomogram on each axis), and
    its content must match the series' tomogram. Each file is read once, slab by slab and block-averaged, so memory
    does not grow with the tomogram. Both are resampled on a coarse grid (twice the coarser voxel, at most 256 points
    across) over their common field of view and correlated over shifts as linked, mirrored in z (the other hand), and
    with y and z exchanged. The job refuses a file that a mirrored or exchanged reading matches better (by more than
    0.05) and one whose correlation is below 0.35. The offset of the best match is measured below the coarse voxel and
    reported for each tomogram (key numbers, per-tomogram table); it is never applied to the positions. Above 2 voxels
    of the finer tomogram the job warns, above 3 voxels it refuses (both bounds at least a quarter and a half of the
    coarse voxel, above the measurement's error of about a tenth of the coarse voxel). When the series' tomogram file
    is not found, the link rests on the header sizes alone and the job warns. For a tomogram known to be the series'
    that compares badly (denoised, missing-wedge corrected, a lamella of very low contrast), set `link_check` to
    header: the sizes are still checked, and a failed content comparison becomes a warning.

  Tomograms without such a name keep their own frame.

## Download from the CryoET Data Portal

**Download from the CryoET Data Portal** fetches runs of a dataset of the CryoET Data Portal (cryoetdataportal.czscience.com;
Ermel et al. 2024) into the project: *Dataset* (`dataset`, its id, for example 10000) and either *Runs* (`runs`, by name
or id) or *Number of runs* (`max_runs`, the first runs by name). For each run the job fetches its tomogram (MRC):
only reconstructions of the kind named in *Reconstruction* (`processing`, raw by default; any: every kind) are
considered, and among them the one nearest *Voxel size* (`voxel_spacing`), or with `voxel_spacing` 0 the portal-standard
one, else the finest. With the default raw, a run whose portal-standard tomogram is a denoised one gets a raw
tomogram that is not portal-standard, and a run with only denoised tomograms gets none (named in the warnings). It also
fetches its tilt series with the tilt angles when *Tilt series* (`tiltseries`) is on, and the annotations of the
objects named in *Annotations* (`annotations`: parts of object names separated by commas, all or none;
`ground_truth_only` keeps the annotations the portal marks as ground truth). Points and oriented points become picks in
the run's tomogram, with the oriented points' orientations as poses: the job then holds picks as **Import from
Dynamo** does, so **Crop subtomograms**, **Subtomogram averaging (3D)** and **Export to Dynamo** take them. Points of
several objects share one picks table (with the object as a column); name one object to average it. Segmentation masks
are fetched as label volumes beside the tomogram (data/NNN/Labels, listed in the job's labels.json) for use as known
answers and training labels; meshes, instance segmentations and the OME-Zarr copies are listed in the warnings, not
fetched. The selection is refused when it is larger than *Largest download* (`max_gb`, 20 GB by default): one run's
tomogram is often 1 to 2 GB.

Every item's portal id, address, licence and citation (the dataset's title, authors and publications) are kept in the
job's portal/ folder, and the job's summary names the licence. Portal data are released under CC0 1.0; an item whose
metadata names a licence that is not an open one is refused unless *Accept other licences* (`accept_licence`) is set.
Annotation files made on another alignment than the fetched tomogram's, or on a tomogram that is an offset part of
the annotated volume, are left out and named in the warnings; the tilt series fetched is the one of the tomogram's
alignment. Only https addresses are fetched, run and object names are used only as safe folder names, files are
checked against the size the portal gives, and a download is stopped once it passes `max_gb`. The job runs on the
computer of the dashboard (the downloads go to the project's disk); Stop ends it. A stopped download does not resume:
running it again (Restart, which moves the stopped run's files to Trash, or a copy) fetches every file again.

Measured on portal dataset 10000 (S. pombe lamellae; run TS_026, its 13.48 Å tomogram and its 838 cytosolic ribosome
points, 3.6 GB in 55 s): cubes cut at the annotated positions and averaged without alignment give a density whose radial
profile follows that of a published 80S average of the same sample (EMD-14413; correlation −0.99, negative because the
protein is dark in the tomogram; random positions 0.47), with a centre 17 standard deviations of the random averages
darker than at random positions and two random halves of the picks agreeing at 0.94 (random positions −0.03).

## Crop subtomograms

**Crop subtomograms** cuts a cube out of the tomogram around every pick, for 3D alignment and averaging with
**Subtomogram averaging (3D)** ([wiki page](/docs/wiki/tomocropsubvolumes)). It takes the picks of an **Import from
Dynamo** job (each Dynamo tomogram as listed), of a **Pick in tomograms** job or of a **Subtomogram refinement** job
(the tomogram of the picks' tilt series; when that job has none, the newest finished **Reconstruct tomograms** job with
the series' name). The cubes keep the tomograms' back-projection filter (**Reconstruct tomograms** `weighting`,
sirt_like by default).

- Box and binning. Each cube is `box_px` (64) × `bin` (1) tomogram voxels wide and is Fourier-cropped to `box_px`
  voxels, so the subtomograms' voxel size is the tomogram's multiplied by `bin`. Cut a box of 1.5 to 2 times the
  particle's diameter. All tomograms of one job must have the same voxel size.
- Position. The crop is never interpolated: the tomogram voxel nearest to the particle's centre becomes the cube's
  centre voxel (`box_px` / 2, counted from 0), as Dynamo's dtcrop does. The remaining fraction of a voxel (at most half
  a voxel on each axis) is stored in Å as the particle's starting shift, and the alignment starts from it.
- Edges. A particle closer to a tomogram edge than half the cut box is skipped, never padded. The job page gives the
  number skipped, and the log names the tomograms they were in.
- Values. Each cube's mean is removed; with `normalise` (default) the values are then scaled to zero mean and unit
  standard deviation in the box-edge shell, the voxels within max(2, `box_px` / 16) of a face. `invert` (off) turns
  the sign. The cubes are stored at half precision (float16).
- Missing wedge. Each particle keeps the wedge of its tomogram: the ftype and tilt ranges of its row of the Dynamo table
  (single axis about y, about x, or both; cone and mask-file wedges are refused), or the measured tilt directions of
  its tilt series for picks made in Celeris. Each distinct wedge is stored once, in the job's wedges.json.
- Memory. One tomogram is read at a time, through a memory map: only the cubes' regions are copied.

## Subtomogram averaging (3D)

**Subtomogram averaging (3D)** aligns the subtomograms of a **Crop subtomograms** job to a reference and averages
them, in rounds of iterations as Dynamo does (Castaño-Díez et al. 2012; [wiki page](/docs/wiki/subtomorefine)). The
alignment scores each orientation and shift by a locally normalised correlation restricted to the Fourier components
that both the particle and the turned reference have measured, so the missing wedge does not pull particles towards
one view; the average weights each particle's components by its own wedge. Use it for data that come as 3D cubes
(Dynamo tables, tomograms from other programs); for tilt series processed in Celeris, the refinement on tilt stacks
(**Subtomogram refinement**) reaches finer detail, and [From 3D subtomograms to the tilt
images](#from-3d-subtomograms-to-the-tilt-images) moves a 3D result there.

- Rounds. `rounds` lists the rounds in order, each with Dynamo's parameters: cone range and sampling (the tilt of the
  particle's axis away from its current direction), in-plane range and sampling (the turn about that axis), refine
  (the number of finer levels about the best orientation, each at half the previous sampling over refine factor times
  the previous sampling), a low-pass and a high-pass in Å, a shift limit in voxels with its mode (0 no limit, 1 about
  the box centre, 2 about the particle's previous position), a separation and the number of iterations. A range of 360
  degrees is a global search. The default is a global round (360 degrees in steps of 15, two finer levels) followed by
  a local one (30 degrees in steps of 5), three iterations each. From poses that are already close, such as an
  imported Dynamo table, one local round is enough.
- Shift limit of the global round. A round's shift limit may be given as "auto", the default of the global round: the
  radius of the particle, taken as the radius of a sphere with the volume of the job's `mask` when one is given, and
  otherwise of the starting map's solvent mask. The limit is at least 4 voxels and at most a quarter of the box. A
  pick can lie about a particle radius from the particle's centre, and the global round decides each particle's
  orientation in its first iterations, so a limit of the particle's size matters there: on EMPIAR-10045 (2,974
  ribosomes, bin 4) the share of particles within 10° of RELION's orientation rose from 90.3 % with a fixed 4-voxel
  limit to 98.2 % with "auto". For an elongated particle, such as a filament segment, this volume-equivalent radius
  lies between the radius of its cross-section and half its length, so picks that are off along the long axis by more
  than that need a number instead. The run log and the job's summary give the radius, where it was measured and the
  limit; a starting map in which no particle is found gives 4 voxels and a warning. With shift mode 2 the limit applies
  in each iteration about the particle's previous position, with mode 1 it is the limit about the first crop's centre,
  and mode 0 ignores it. "auto" stays in the job's settings and is resolved each time the job runs. The local round
  keeps its fixed limit of 4 voxels.
- Particles that end on one another. A wider shift limit lets a particle move onto its neighbour, and two picks of one
  particle converge on the same density. After every iteration the job counts the pairs of particles of one half set
  that lie closer than 0.3 times the particle's diameter and logs how far the particles have moved from their picks
  (median, 90th percentile and maximum, in voxels). The job's summary keeps both, and a warning names the pairs that
  are both averaged: their density counts twice in that half set's average (with several references, only pairs in
  one class count). The diameter is twice the particle radius above, at most half the box; the check of pairs across
  the two half sets uses 0.15 times the alignment mask's diameter instead. `separation_px` leaves the particle with the
  lower score of each such pair out of the averages. A round whose shift limit is "auto", that sets no separation
  itself (a written 0 turns it off) and that is followed by another round separates at 0.3 times the particle's
  diameter when no `separation_px` is set for the job. It does not when the mask the radius came from reaches within
  2 voxels of a face of the box: that mask then holds neighbours of a lattice or a membrane, not one particle, and a
  separation would leave real neighbours out; the log names the mask. Later rounds without a separation average every
  particle again, and the last round's selection is the one the job keeps, so a job whose final map should leave such
  pairs out needs its own `separation_px`.
- Low-pass. A round's low-pass of 0 (the default) follows the data: each iteration aligns at the resolution where the
  previous iteration's half-map FSC fell below `fsc_threshold` (0.143), minus `pushback_a` (positive values align at
  finer detail than the FSC supports). The first iteration uses the starting reference's resolution, or 40 Å when it
  is not known.
- Gold standard. The particles keep the half sets of their picks (a refinement's), or else each tomogram is split at
  the median x of its particles, so that neighbours whose boxes overlap stay in one half. With `gold_standard`
  (default) each half set is aligned only to its own half's average, so the FSC between the two half maps tests the
  alignment done in this job. It does not test what came before: poses imported from Dynamo or found by template
  matching were aligned against one reference for all particles, and the record notes the band their averages share
  (unknown when the resolution lies in or near that band), also when the first round searches globally. An independent
  number needs a start that does not carry the shared band: a reference low-passed to 40 Å (an .mrc file as
  `reference_map`) with a wide first round, or poses from an earlier gold-standard run. Off, both half sets align to
  the joint average, as Dynamo does by default, and the reported FSC overstates the resolution; the job's half-set
  record says so.
  A start without features along a free direction - the own-half averages of filament segments whose turn about the
  axis is not known, which are cylinders - lets each half set settle at its own turn about the axis and its own slide
  along it: two good maps in two frames, whose FSC is near zero or negative. `join_halves_a` (for example 60 Å) gives
  both half sets' references their average at resolutions coarser than that, as RELION's low-resolution join does, so
  the halves stay in one frame; the record then notes that the halves share that band. It works with one reference
  (`nref` 1) only: with several, the half sets would classify against class maps that share that band.
- Start. Without a `reference`, each half set starts from its own average at the input poses. A reference (any job
  holding a map, `reference_class` for a class of one, or an .mrc file as `reference_map`) is low-passed to its
  resolution, or to 40 Å, and both half sets start from it; the half-set record then names it as a shared start.
- Shifts. Shifts are kept within the box (the turned mask must stay inside it). A particle whose shift passes half of
  that bound on an axis is cut again from its tomogram about its new centre, so particles can move further than the
  first cube allows; the job page counts the particles at the shift limit and those cut again in each iteration. With
  shift mode 1 (about the box centre) particles are not cut again.
- Mask and symmetry. `mask` is a soft sphere of 3/8 of the box by default, or a **Create mask** job on the reference's
  frame. `sym` imposes the point group the user gives; nothing is detected.
- Resolution. The final solvent mask is made from the average with a soft edge at least 3 voxels and as wide as the
  resolution, from the map low-passed no finer than the resolution: at the 4–10 Å voxels of subtomograms the
  single-particle edge of 6 Å is about one voxel, and such a mask correlates the half maps by itself. When the
  corrected FSC in that mask lies more than 0.3 above the loose-mask FSC over 3 or more shells before its crossing, the
  job reports the loose-mask crossing instead and warns. This can happen with genuine data too: the loose mask is the
  tight one grown by a fixed 19 Å plus a 15 Å edge, and about a small particle it holds several times the tight mask's
  volume and noise (at 5 times, the two curves of a perfect half-map pair differ by up to 0.38). The number is then
  conservative; a mask of your own (**Create mask**) gives the tight-mask number back. The map is weighted by the
  reported curve up to the reported crossing and not past it.
- CTF. With `ctf_model` off (the default) the job applies no CTF correction, as Dynamo does: on tomograms that are not
  CTF-corrected the half-map FSC can fall to zero at the first CTF zero and rise again past it, and the warning about a
  curve that rises again says so. `ctf_model` raw is for tomograms reconstructed from tilt images as recorded (not
  CTF-corrected, for example by weighted back-projection in IMOD or AreTomo): the job then models each particle's 3D
  CTF, the sum of the tilts' CTFs on their central slices at the particle's own depth with each tilt's dose weight, as
  RELION's subtomogram averaging does. The reference is filtered by that CTF for the alignment, and the half maps are
  Wiener averages that restore the signal between the CTF zeros. `ctf_model` flipped is for tomograms of phase-flipped
  tilt images (**Reconstruct tomograms** with its CTF set to flip). Choose by how the tomograms were made; the job does
  not guess. The defocus comes from the picks' tilt series when it holds CTF fits; otherwise give `defocus_um` (one
  value in µm, or one per tomogram) with `tilt_step_deg` and `dose_per_tilt_e` for the tilts, or a `ctf_file` of
  per-tilt values (lines of tomogram number, tilt angle, defocus in µm and, optionally, the pre-exposure in e/Å²), with
  `kv`, `cs_mm` and `amp_contrast`. Without any of them the job is refused. With `dose_per_tilt_e` the dose accumulates
  in order of increasing tilt angle, the positive tilt first: an approximation of a dose-symmetric scheme; the file's
  fourth column gives exact pre-exposures. The tilt series' per-tilt B-factors (from **Tilt CTF refinement**'s
  `dose_bfactor`) and a phase-plate phase shift are not part of the model. A tilt angle θ in the file is a rotation
  Ry(θ) of the tomogram, with the beam along (−sin θ, 0, cos θ), the sign of Dynamo's ytilt; a file whose tilt range is
  the mirror of the table's wedge is warned about, because the opposite sign mirrors the CTF's defocus gradient across
  the tomogram and its support. Both half maps carry the same stated CTF model and defocus, so the half-map FSC past
  the first CTF zero does not test them: a wrong model, defocus or tilt sign gives both halves the same error and can
  still raise the FSC. Only an independent map or model checks the resolution there, and every job with a CTF model
  carries this as a warning. The automatic low-pass follows the first shell where the half-map FSC falls below
  `fsc_threshold`; with one defocus per tomogram the FSC still dips at the first CTF zero, so the alignment stays below
  it. To align past the first zero, give the round a fixed low-pass (`lowpass_a` in `rounds`) finer than the zero.
- Several references. With `nref` above 1 the job does multireference alignment, as Dynamo's nref does: each half set
  keeps that many references, every particle is aligned against all references of its own half set, and each class map
  is averaged from its particles. With `swap` (default) each particle moves every iteration to the reference it scores
  best against, which makes the run a classification; without it each particle stays in its starting class. The
  starting classes are a random split of each half set drawn with `seed`, or the Dynamo class column of the input
  table when it holds exactly the numbers 1 to `nref`. After each iteration the class maps of a half set are fitted by
  rigid-body alignment onto their particle-weighted mean, and the particles' poses move with their class, so that all
  classes of a half set share one frame; without this step, classes of one population drift apart along the
  particle's least-constrained rotation and the split follows that drift rather than the particles. The classes of the
  second half set are then numbered to match those of the first. The low-pass follows the coarsest resolution among
  classes holding at least 5 % of the particles. The job page shows the class table, one map, FSC and half-set record
  per class; the job's main map is the largest class, and the poses table carries each particle's class (`cls`,
  counted from 0; Dynamo's reference column in the tables, counted from 1).
- Are the classes real? With `check_halves` (default) the job correlates, for each class, the difference between the
  class map and its half set's mean in one half set with the same difference in the other half set. Each half set was
  classified only against its own references, so a difference between particles comes back in both (r well above
  0.3), while a split of one population by noise does not (r near 0). Below two reproduced classes the job warns. On
  simulated data (600 subtomograms at a signal-to-noise ratio of 0.3, poses 10 degrees off, 2 references) two states
  that differ by two blobs were separated without error with r 0.99 for both classes, and one state split into two
  classes gave r 0.00. Without `gold_standard` both half sets share their references and the test is not run. When
  the starting classes come from the input table, they were assigned before the half-set split against references made
  from both half sets; neither the class reproducibility nor the per-class FSC then tests independence, and the job
  marks both as not a test. A random start (a table whose class column does not hold exactly 1 to `nref`) is needed
  for an independent check.
- Priors. The picks written by this job have the subtomogram frame Ms = I and the refined orientation as the particle
  pose, so the input's tilt and psi priors (angles in the old subtomogram frame) have no counterpart there: the new
  priors are the refined pose's own tilt and psi, near which a later **Subtomogram refinement** (after **Extract tilt
  stacks**) with `sigma_tilt_deg` / `sigma_psi_deg` keeps the poses.
- Outputs. The map (weighted by the half-map FSC and masked), the half maps (unfiltered too), the solvent mask, the FSC
  curves, a figure of each iteration's resolution, the low-pass aligned to, the mean FSC in a fixed band, the share of
  particles whose orientation moved by more than the round's finest step, and the time per iteration. The poses are
  written as a Dynamo table after every iteration (dynamo/refined_table_ref_001_ite_NNNN.tbl, the start as 0000); for an
  Import from Dynamo the table's other columns are kept. The refined positions and orientations are picks that
  **Extract tilt stacks** cuts again as 2D tilt stacks (for **Subtomogram refinement** in the tilt images) and **Crop
  subtomograms** cuts again as cubes, for instance at a smaller binning.

Compared with Dynamo 1.1.582 on the ribosomes of EMPIAR-10045 (all seven tomograms, matched rounds, every map scored by
the same code), the maps agreed equally well with the model PDB 4V88. With a fixed shift limit of 4 voxels in both
programs, Dynamo's global search left fewer particles more than 10° from RELION's orientations (6.8 % against 9.9 %);
with the automatic limit (on phase-flipped tomograms of the same data, one run; the limit was set on these data),
98.2 % were within 10° against Dynamo's 93.8 %. Run times are not compared: the two programs were not timed under
the idle protocol. The comparison is on the
[SubtomoRefine wiki page](/docs/wiki/subtomorefine) and in [the results table](https://github.com/dzyla/celeris/blob/main/docs/results.md).

### From 3D subtomograms to the tilt images

A subtomogram average cannot be finer than twice the tomogram's voxel, and the tomogram's interpolation and missing
wedge limit it before that. The refined picks of **Subtomogram averaging (3D)** are therefore the input of **Extract
tilt stacks**, which cuts each particle from every tilt image at the tilt images' own pixel size, and **Subtomogram
refinement** then refines the poses in those images. Each pose goes on unchanged: the refined centre (Å, in the frame
of the picks) and the refined rotation as the particle's rotation, with the subtomogram rotation the identity.

- Picks made in this program (**Pick in tomograms**) are in the alignment frame of their tilt series, and nothing more
  is needed.
- A Dynamo table must be imported with `series`, the **Reconstruct tomograms** job of its tilt series (see
  [Import from Dynamo](#import-from-dynamo)): its tomograms are then linked to the series and its positions are in the
  series' alignment frame, which the tilt images' geometry uses. An **Import from Dynamo** job is also an input of
  **Extract tilt stacks** directly, at the table's poses. Without `series`, or when none of its tomograms is named after
  one of the series, **Extract tilt stacks** refuses the picks with "link the tomograms to a tilt-series set (setting
  series) to refine from the tilt images". When only some tomograms are linked, the picks of the others are left out
  and named in the job's warnings. The link is checked again when the job runs: a tomogram of a **Reconstruct
  tomograms** job must still be that job's (same shape and z offset) and of the series' alignment; for any other
  linked file, a series whose tomogram has changed since the import (another shape, field of view or z offset) is
  refused.
- One model. The picks of a multireference **Subtomogram averaging (3D)** (`nref` above 1) belong to several classes,
  and **Subtomogram refinement** refines one model: **Extract tilt stacks** refuses them. Use the picks of a
  single-reference run.
- Half sets. **Extract tilt stacks** keeps the half set of each pick of **Subtomogram averaging (3D)**, and a
  **Subtomogram refinement** without a reference starts each half map from its own particles at those poses. The FSC of
  a tilt-stack refinement is not covered by the half-set record (it says "not assessed"); the record of the
  **Subtomogram averaging (3D)** job states whether its own split was independent (for poses imported from Dynamo it is
  "unknown").

## Export to Dynamo

**Export to Dynamo** writes the picks and poses of a **Pick in tomograms**, **Subtomogram refinement**, **Import from
Dynamo** or **Subtomogram averaging (3D)** job as Dynamo files, in the job's dynamo/ folder
([wiki page](/docs/wiki/tomoexportdynamo)): particles.tbl (the particle table), tomograms.doc (the tomogram list:
Dynamo's index and the path of each tomogram file) and, when the input holds a map, average.em and mask.em (the map and
its mask, with no pixel size: a .em file has none). With `particles` the folder also has data/particle_<tag>.em, one
cube per particle, and crop.tbl, the table of exactly the particles cut; `dynamo_average('data', 'table',
'particles.tbl')` in Dynamo then averages them at the table's poses (on a synthetic project, Dynamo's average and the
one of this program at the same poses correlate above 0.99).

- Positions and pixel size. A table's positions are at the pixel size `apix`: 0 writes each tomogram's own, a larger
  whole multiple writes the table of a binned tomogram (and, with `particles`, Fourier-binned cubes about the voxel
  nearest to each particle, as Dynamo's dtcrop picks it, with the fraction of a voxel in the shifts dx, dy, dz). A
  refinement made on subtomograms binned by 2 is matched by `apix` equal to twice the tomograms' pixel size and
  `box_px` 0, which takes the input's map in Å and writes it at that pixel size. A table whose pixel size is not a
  whole multiple of the tomograms' is written with rescaled positions but without a data folder.
- Angles and the tomogram index. Each pose is written as Dynamo's tdrot, tilt and narot. The tomogram index is Dynamo's
  own for an imported table and the tilt series' number plus one for picks made here.
- Columns of an imported table. For an **Import from Dynamo** job, or a **Subtomogram averaging (3D)** job refining
  one, every other column of the table's row (the class, the wedge columns, user columns past 41) is written back,
  and so are complex entries ("0+1.2e-06i"), which the import stores as their real part but whose imaginary part stays
  in the import's copy of the table. A particle whose position or orientation is what was imported is written as it
  was, digit for digit (the angles recomputed from stored matrices would differ by about 1e-5 degree), so importing
  and exporting again gives the table back at its own pixel size: EMPIAR-10702's deposited table (19,254 rows in 5
  tomograms, 35 columns, 2,198 rows with complex entries) came back with every row identical as text in its 35
  columns; the export adds columns 36–41 as zeros. Rows the import left out (outside their tomogram, not listed, not
  aligned) are not in the picks and so not in the export. Picks that did not come from an import have no such columns:
  the export writes Dynamo's defaults (aligned and averaged 1, class 1) and the wedge of the tomogram, as ftype 1 with
  the tilt range of the series for a measured wedge.
- Not averaged. For a **Subtomogram averaging (3D)** job, particles left out of the averages by `separation_px` stay in
  the table with `averaged` (column 3) 0.
- Edges. With `particles`, a particle whose cube would leave its tomogram is left out of both tables and counted.

## Export to Warp and M

**Export to Warp / M** writes picks or refined particles of aligned tilt series (`picks`: a **Pick in tomograms**,
**Pick by hand in tomograms** or subtomogram refinement job) as a WarpTools project, in the job's warp/ folder:
tomostar/ (one .tomostar per tilt series), warp_tiltseries/ (each series' .xml: tilt angles, tilt axis, shifts, dose,
the per-tilt defocus, the tomogram's size), warp_frameseries/average/ (links to the tilt images, or the slices of an
imported stack, where Warp reads a tilt's image), warp_tiltseries.settings (the processing settings that M's tools
read) and particles.star (each particle's tilt series as <name>.tomostar, its position in pixels from the volume's
corner and its orientation). Warp's tomogram is the mirror image in z of the one Celeris reconstructs from the same
alignment, so the positions and orientations are written in Warp's frame; the tilt angles keep the stage tilt's sign.
*Coordinate pixel size* (`apix`, 0: the tilt images') sets the coordinates' pixel size, *Tomogram thickness*
(`thickness_a`, 0: the reconstructed tomogram's) the volume Warp is given. Per-tilt image warps and particle motion are
not exported. When the input is a refinement, its half maps and mask are written to warp/species mirrored in z, because
the orientations in particles.star are those of the mirrored reference; give M those, not the refinement's own maps.
The defocus handedness goes into Warp's AreAnglesInverted (True for +1), and each tilt's defocus is given at the
volume's centre. M then starts from these files: MTools create_source reads the settings file, and MTools
create_species reads particles.star with the mirrored half maps and mask. The folder holds absolute paths and links
to the tilt images, so it is read on the computer where it was written; a new run replaces only the files it wrote.

Measured on EMPIAR-10164 (the RELION 5 tutorial, tilt series TS_01 and TS_03 imported with their alignment, 2,307
particles with poses from a refinement): WarpTools (version 2.0.0dev34) reconstructs both tilt series from the exported
files, and its tomograms match the ones reconstructed here from the same alignment once mirrored in z (correlation 0.81
and 0.85 after a 40 Å low-pass, FSC 0.91 to 0.98 between 200 and 31 Å; beyond the first CTF zero the two differ
because Warp's tomogram is CTF-corrected); MTools create_source reads both tilt series and their images, and MTools create_species matches all 2,307 particles of particles.star to them (this check covers the file formats only, not the mirrored maps).

## Extract tilt stacks

**Extract tilt stacks** cuts each particle from every tilt at its projected position, multiplies it by its CTF (at
the particle's depth) and dose weight, then bins and crops it ([wiki page](/docs/wiki/tomoextract)). This is RELION 5's
stack2d procedure. The defaults (`bin` 6, `box` 192, `crop` 96, `max_dose` 50 e⁻/Å²) are the settings of the RELION
tutorial's first extraction.

| preset | settings | use |
| --- | --- | --- |
| **Bin 6 for a first map** | bin 6, box 192, crop 96, `layout` series | the first map from picks without poses (8.1 Å pixels in the tutorial) |
| **Bin 2 for refinement** | bin 2, box 256, crop 128, `layout` series | the first refinement (2.7 Å pixels) |
| **Bin 1 for high resolution** | bin 1, box 384, crop 192, `layout` series | after a bin-2 refinement; with corrected tilts |

The pixel size sets the finest detail the stacks can hold (Nyquist, twice the pixel), not the resolution a refinement
reaches. Subtomogram refinement with `max_res_a` 0 iterates on a smaller box whose Nyquist is about half the current
resolution and makes its last reconstruction, the FSC and the maps on the stacks' box ([the working
box](/docs/wiki/tomorefine#the-working-box)), so fine stacks cost less refinement time, but they still cost disk and
extraction time. When the picks come from a refinement
that was not limited by its own pixel, and even a map three times finer than it would not reach the new stacks'
Nyquist, the extraction notes a pixel of about a sixth of that resolution (in the summary, with the binning factor and
the box and crop for the same field of view); the settings stay as given. A map at its own stacks' Nyquist, as the
first map from bin-6 stacks, gives no note: its resolution says nothing about the pixel the next stacks need.

The *box* must contain the CTF delocalisation at the tilts' defocus, and the *crop* is the part that is kept. `layout`
series writes one stack per tilt series (far fewer files than the default relion layout), and larger stacks are then
read memory-mapped instead of being loaded into RAM. RELION 5 reads only one stack file per particle, so a series job and the
refinements of it write no RELION 5 files of their own; their summary says how to make them. An **Export particles**
job on the extraction or on a refinement of it (in Python also `prj.job(N).export("relion")`, over MCP `export_job`)
writes the per-particle stacks, about as much disk again as the series stacks, and then `relion/particles.star` and
the other RELION 5 files. Without room on
the disk (its free space less the scratch disk's reserve) nothing is written and the answer gives the space needed.
A job extracted with `layout` relion writes its RELION 5 files itself. Stacks weighted with `ctf` flip or none
are not given to RELION 5 (it reads tilt stacks as premultiplied by the fitted CTF): such jobs write no RELION 5 files,
in either layout, and their export is refused with that reason. A `hand` set on the job (+1 or -1) is the
`rlnTomoHand` of every tomogram in its RELION 5 files. A B-factor per tilt from a tilt CTF refinement is written as
`rlnCtfBfactor`, but RELION 5's refinement builds its CTF without it, and its dose weighting has no voltage term:
stacks weighted with either (a tilt CTF refinement's B-factors, data below 300 kV) are not reproduced exactly by
RELION, and the export answer says so in a sentence. *Tilts* (an optional input) takes a corrected tilt series from
Tilt CTF refinement or Tilt alignment polishing.

*CTF in the weight* (`ctf`) is fitted by default. Phase flip (only the CTF's sign) and none (the dose weight alone)
test whether a resolution limit comes from the CTF: refine or reconstruct at the same poses from each and compare the
FSC curves. Their maps are not CTF-corrected, and Tilt CTF refinement, Tilt alignment polishing and 2D classification
refuse such stacks. *Defocus hand* (`hand`) is auto (each tilt series' own); +1 or −1 overrides it, to test the hand.
A Tilt CTF refinement or Tilt alignment polishing of particles extracted with a hand override writes that hand into
the tilt series it makes, so an extraction from it with *Defocus hand* auto keeps it. A re-extraction of a
refinement's particles does not inherit `ctf` or `hand` from the extraction behind them: it uses its own settings and
warns when the earlier extraction had a non-default one that it does not repeat.

*Erase gold beads* (`erase_gold`) is off by default: the tilt images are cut as recorded. With auto, the gold disks of
the tomograms the picks were made on are erased with the same pixels. Erasing removes the particle signal under each
disk together with the bead.

## First map and refinement at bin 2

1. **Reconstruct subtomograms** (`TomoReconstructParticle`): a map at the particles' poses (from sphere picks, the
   surface normal; from template matching, the template's pose), with half maps and their FSC. Set the symmetry and
   the particle diameter (`diameter_a`). The solvent mask (`mask`) is made from the map by default, or is the soft
   sphere (none), a **Create mask** job or an .mrc file. At the poses of a helical refinement the map and its
   resolution use the automatic mask; the FSC in that refinement's helical tube mask is reported beside it for
   comparison. Picks whose poses are not known well enough for a map (spheres, blobs) take preset **De novo from picks
   (bin 6)** of Subtomogram refinement instead (see [The straight route](#the-straight-route-one-workflow)).
2. **Subtomogram refinement** (`TomoRefine3D`, [wiki page](/docs/wiki/tomorefine)), preset **Bin 2 from picks**:
   *Stacks* = the bin-2 extraction, *Reference* = a Reconstruct subtomograms or earlier Subtomogram refinement job, or
   `reference_map` = an .mrc file (for example RELION's map or an EMDB map). Set the symmetry (tutorial: C6). The
   preset sets a tilt prior of 10° about the picks' tilt (`sigma_tilt_deg`) and removes duplicates closer than 30 Å
   before the refinement and at the end (`duplicate_distance_a`; without it, 0.15 × the particle diameter, or half the particles' spacing on their
   spheres, surfaces or filaments when that is less: [Duplicates](guide-shared.md#duplicates)). All tilt images of a particle are scored together, and the 3D orientation
   and origin are refined locally, starting at 20 Å (`res_start_a`).

On the tutorial, starting from the initial poses of RELION's refinement, the bin-2 refinement reached the Nyquist limit
(5.4 Å) in 11.6 min on one RTX 4500 Ada GPU and kept 21,346 particles after duplicate removal (RELION's selection:
21,659).

The map keeps its place in the box from one refinement to the next (`hold_centre`, on by default). Where the map sits is
a translation the data cannot fix: the map and all particle positions can move together without changing any image.
Without the hold, small biases of each iteration accumulate, and on one tube data set every refinement moved the map
0.7 - 0.9 Å along the spike axis, so a mask made once for the series of refinements slid off the density. The
same refinement with the hold moved its map by at most 0.14 Å, at the same resolution (10.03 Å in one mask). With the hold,
each half set's mean particle position is moved back after every search, along the axes the symmetry leaves free (C1:
all three, Cn: its axis, Dn and higher: none). From a reference map of another job, the particles first register to that
map, and the hold begins once the poses settle. Jobs made before the setting existed keep the map free, as they ran;
the job's summary records the shift the hold took out of each half set.

The refinement page shows the resolution (FSC 0.143 within the solvent mask), the FSC curve, the map, the pose changes
and the particles' fit. With an automatic mask the resolution is measured in a mask made from the whole final map
(fsc_mask.mrc); the job's mask.mrc is the last iteration's alignment mask, not the mask of that resolution, and its
curve is shown as a secondary one. The automatic mask is made from the map low-passed at its own resolution (1.5 x
the resolution, at most a quarter of the box). It is then checked for cutting the particle: when more than 2 % of the
low-passed density lies outside it (1 % for a mask that holds less than 8 % of the box or falls into five or more
pieces), it is made again with a wider low-pass and lower thresholds until the density is inside, or else the soft
sphere is used; the job's summary and a warning record what was done. A mask that cuts the particle correlates the
strongest density of the two half maps only, and its corrected FSC reads finer than the map's.

A tight mask given for the refinement can also raise the resolution without any structure behind it. Both half sets
align their particles' noise to the edge of the same masked reference, so both half maps carry an imprint of that
edge, which the mask correction does not remove. The job therefore measures the corrected FSC in the mask's core and
in its edge shell (key number *Mask core / edge*, two curves in the FSC card) and warns when the edge shell holds a
resolution that the core does not reach. On a tomography sub-particle set refined in a tight mask of 6 % of the box,
the refinement read 7.16 Å, its core 14.33 Å and its edge shell 5.93 Å, and the same refinement at sites without
particles read 6.88 Å: the reported number came from the mask's edge. Read the core's number in that case, refine with
a looser mask, and compare with a refinement at sites without particles ([the mask-edge
check](/docs/wiki/fsc#the-mask-edge-check-core-and-edge-shell)).

There is no subtomogram ab initio reconstruction: the first map comes from the picks' poses, from the preset **De novo
from picks (bin 6)**, or from a reference map.

## Tilt fits and bin 1

Once the bin-2 map is at its Nyquist limit, the remaining errors are in the tilt series themselves: each tilt's
defocus and shift, which the particles measure more precisely than the tilt-series alignment could
([wiki page](/docs/wiki/tomoctfrefine)).

1. **Tilt CTF refinement** (`TomoCtfRefine`): *Stacks* = the refinement. Each tilt's defocus offset (±2000 Å,
   `defocus_range_a`) and amplitude scale (`fit_scale`) are fitted from all particles in that tilt against their half
   map. For this fit the particles are cut again in the full box without CTF. The output is a corrected tilt series.
   When the extraction cropped its stacks, the half maps the fit compares with are reconstructed again from these
   full-box cut-outs (`fit_reference`), and they are masked by a sphere around the particle rather than the refinement's
   solvent mask (`reference_mask`). On simulated tilt series whose defocus was already right, the refinement's cropped
   half maps in its solvent mask put the fitted offsets about 90 Å low at low dose and rising by about 190 Å over
   90 e/Å²; the remade references kept them at about +30 Å at every dose.
   The defocus is fitted only when the refinement's resolution passes the tilts' first CTF zero (about 26 Å at
   3.5 µm, 300 kV) and the two half sets agree on the offset; other tilts keep their defocus and scale, and the job
   warns how many. A shift of a whole tilt that the alignment left uncorrected would be read as a defocus change, by
   both half sets alike: it blurs the references the job reconstructs and changes the sign of the correlation at
   high frequency. The job therefore finds each tilt's own shift first (within `shift_range_a`, 20 Å), cuts the
   particles and makes its references at it, and does not change the tilt series' shifts; it reports the shifts it
   found and, when their median exceeds half a pixel of the fit, says to run *Tilt alignment polishing* next. On
   simulated tilt series (49 particles, 4 Å pixels, fit to 8.5 Å, every tilt's defocus off by 700 Å rms, true poses,
   three seeds) with alignment shifts off by 4 Å rms per axis, the defocus error after the fit was 835, 646 and
   893 Å rms without this step (no better than the input) and 108, 344 and 280 Å with it, the same as when
   *Tilt alignment polishing* was run first and given as *Tilts* (109, 344 and 279 Å). Two options are off by default: per-tilt astigmatism (`astigmatism`) and dose-dependent B-factors
   (`dose_bfactor`). The B-factors are fitted for every tilt with enough particles, by default as one slope per tilt
   series times the dose (`dose_bfactor_model`; ssnr instead fits a B-factor per dose group, `dose_groups`, from
   each group's signal-to-noise ratio against the half maps), and weight the tilts in the next extraction and
   refinement. On
   simulated tilt series the slope was recovered, but whether the map improved depended on the simulation; compare
   the map with and without them.
2. **Tilt alignment polishing** (`TomoPolish`): *Stacks* = the same refinement, *Tilts* = the CTF refinement. The job
   fits per-tilt shift corrections (up to 20 Å, `max_shift_a`) and, with `max_grid` 2–3 (default 1: shifts only), an
   image warp per tilt, which is kept only where held-out particles improve. Each tilt's correction is also tested by
   the two half sets (fitted on one half set, the other must fit better with it than without it, both ways) and the
   job reports how many tilts pass. The half sets occupy different parts of each tilt image (they are split by
   position or by object), so a displacement that varies over the image also makes them disagree; the job repeats the
   test on a random split of the tilt's particles and, when that split confirms the shifts, says so. A tilt that
   fails is not therefore wrong: small corrections that no single tilt's test can show still improve the map
   together, so judge a round by its map. `confirm_shifts` applies only the tilts that a random split of their
   particles confirms; it is off because applying every fitted tilt gave the better maps on EMPIAR-13735 and
   EMPIAR-10164 (numbers in [how it works](/docs/wiki/tomoctfrefine)). On the tutorial at bin 1 (fixed poses, RELION's FSC mask) the warp moved the map from 3.80
   to 3.78 Å.
   Further options are off by default, except `motion` (below), which is on:
   - `warp_grid`: image warp grids beyond 3×3 and not square, given as the largest grid's nodes along x and y (for
     example `6x4`, the grid M uses per tilt on 4k × 6k images; up to 8×8; `auto` puts 6 nodes along the image's longer
     side). The job fits a ladder of grids from one shift up to that grid, both axes growing in proportion, and each
     tilt keeps the grid its held-out particles gain most on. Empty: square grids up to `max_grid`, as before.
   - `warp_halves`: each half set's image warp fitted from its own particles only. Without it, one field per tilt is
     fitted from both half sets together, so the two half maps share the tilts' alignment parameters. With it, the
     fields are kept per particle image. The extraction that takes this job as *Tilts* cuts each particle at its own
     half set's field only when `local_shifts` is on and *Picks* is the refinement this job polished, or a later
     refinement of particles extracted at these fields (their shifts are carried); otherwise it warns and cuts at
     the input alignment. The tilt series and its tomograms keep their input's alignment. The summary reports how well
     the two half sets' fields agree and how much each gains on the other half set's particles. That test assumes
     the two half maps are in one frame: half maps refined independently can differ by a small rotation or shift,
     each half set's field then holds that difference, and the two fields disagree although each improves its own
     half. With `confirm_shifts`, each half set keeps its field where its own held-out particles gain with it; the
     same held-out particles also chose the grid, so this test is weaker than the one-field path's half-set test,
     and a half set with too few particles in a tilt for a held-out set keeps no field there. Not with
     `tilt_rotation` or `joint_defocus`.
   - `warp_reference`: `own` (default) compares each particle with its own half map; `other` with the other half's.
     A particle's own noise is part of its own half map, so `own` pulls the fit towards where the particle was cut and
     the fitted field comes out smaller than the true one. With `other` the halves are no longer independent: each
     half set's positions depend on the other half's map, so a refinement or reconstruction from them has no
     gold-standard FSC (the job warns, and its summary records the half sets as not independent). It is refused together with
     `motion` or `volume_warp`. With `other`, every tilt goes through the warp fit, so with `max_grid` 1 each tilt's
     shift is fitted by the warp's optimiser rather than taken from the plain correlation peak.

   On the tutorial at bin 1 (24,598 particles at fixed poses after the CTF refinement, 85 tilts, maps in C6, RELION's
   FSC mask, corrected masked FSC 0.143 interpolated), the default polishing (`max_grid` 2) gave 4.07 Å (mean FSC
   4.5-3.5 Å 0.100); `warp_halves` alone 4.07 Å (0.100); `warp_grid` `6x4` 4.05 Å (0.105); both 4.04 Å (0.106). Both
   with `warp_reference` `other` read 4.03 Å (0.114), but that FSC is between half maps that are not independent and
   is not a gold-standard measure. The differences are of the size of the FSC's spread between runs, and the half
   sets' fields did not agree (correlation 0.04-0.18), so these options stay off by default.
   - `volume_warp`: a deformation of each tilt series' sample over the exposure, shared by all its particles (M's
     volume warp; Tegunov et al. 2021). It is a smooth 3D field on a grid over the particles' x, y and depth and over
     the dose, so particles at different depths can move differently, which no field over the tilt image can do. The
     parts a tilt's shift or angles already hold are removed from it (the rotation of the whole sample also when
     `tilt_rotation` is off). Each half set of each series has its own field, fitted to its own images only, against
     its own half map (`warp_reference` `other` is refused with it).
     `auto` tries grids up to 5×5×3×6 (x, y, z, dose nodes) on 80 % of each series' half set's particles; each keeps
     the grid its other 20 % fit best with, or none when no grid gains by at least 3 standard errors or it has fewer
     than 50 particles. A grid such as `4x4x3x5` tries the same ladder up to it. The extraction that takes this job as
     *Tilts* cuts each particle where the field moved it; when no series keeps a field and `motion` is off, the job
     writes no per-particle positions and the extraction cuts where the refinement's shifts say. With `motion` on as
     well, the particles' own paths are fitted on top of the field.
   - `motion` (on by default; a polishing job made before this default keeps it off): each particle's own path over
     the tilt series in dose order, as velocities with a prior under which neighbouring particles move alike (Zivanov
     et al. 2019, 2022), fitted after the per-tilt shifts and warp (each half set's particles by their own images
     only). The prior's strengths (`motion_sigma_vel`, `motion_sigma_div_a`, `motion_sigma_acc`; 0 = chosen) are
     chosen by tilts left out of the fit (every second tilt in dose order); when no choice predicts the left-out tilts
     better than no motion, by at least 3 standard errors, nothing moves. It adds about 140 s to a polishing job on
     the tutorial at bin 1. On the tutorial (8,997 particles, RELION's FSC mask, measured by relion_postprocess) the
     refined map went from 3.327 to 3.302 Å (mean FSC 4.5-3.5 Å 0.580 to 0.592; the map-model FSC against 5L93 did not
     gain: 0.541 to 0.538); on EMPIAR-13735 ribosomes (11,716 particles at fixed poses) from 7.28 to 6.82 Å. It is
     refused together with `warp_reference` `other`: turn it off there. RELION's `--s_vel` and `--s_div` (scaled by the dose of
     one tilt, its default) correspond to `motion_sigma_vel` = s_vel / √2 and `motion_sigma_div_a` = s_div x the dose
     of one tilt: RELION's tutorial values 0.2 and 5000 at 3 e/Å² per tilt are 0.141 and 15000.
   - `frame_motion`: the frames of every tilt movie aligned again against the refined map, from all the particles in
     that tilt (one shift per frame group, or a smooth field over the image that changes over the exposure; Tegunov et
     al. 2021), each kept only where held-out particles gain. The tilts are then summed again into the job's folder,
     and the extraction that takes this job as *Tilts* cuts the particles from the new images. It needs the tilt
     movies of the motion-correction job and is slow (on EMPIAR-11983, 12,703 ribosomes: 4.58 → 4.49 Å, 36 min
     against 5 min). The motion-correction job is found up the job's inputs; tilt images imported from a RELION star
     of a motion-correction job of the same project are matched to it by their files, and `motion_job` names it
     where neither applies.
   - `joint_defocus`: each tilt's defocus fitted together with its shift or warp on the same particles (Tegunov et al.
     2021), kept only where held-out particles gain (`defocus_sigma_a`, 200 Å, bounds the change). It replaces step 1
     rather than adding to it.
3. **Extract tilt stacks**, preset **Bin 1 for high resolution**: *Picks* = the refinement (its refined positions),
   *Tilts* = the polishing job. Positions follow the warp and, with `local_shifts` (on by default), the refinement's
   per-image shifts, or the polishing job's per-particle positions when it fitted `motion` or `volume_warp`. Shifts that a stack was
   already cut at are carried into later extractions. When the images were cut at such shifts, the job's
   relion/motion.star holds them as a RELION trajectory set (named in its optimisation_set.star), so RELION's own
   programs place each particle where Celeris cut it; refinements add their own local shifts to it in their export.
4. **Subtomogram refinement**, preset **Bin 1 from a bin-2 refinement**: *Stacks* = the new extraction, *Reference* =
   the bin-2 refinement. It starts at 8 Å with a 1° angular step, refined down to 0.25°. Set the symmetry and the
   particle diameter (tutorial: 230 Å).
5. A second round of steps 1–4 at a larger crop (224), with `max_grid` 2 in the polishing.
6. Finally, preset **Bin 1 with local motion**. From the middle iteration onwards, each tilt image receives its own
   shift, estimated from its neighbours within 500 Å (`local_radius_a`), and the worst-fitting 20 % of each series are
   excluded (`drop_frac`). The excluded particles keep their poses: an extraction from this refinement cuts them again
   (`include_dropped`), so a later refinement with `drop_frac` chooses from all particles rather than removing a further
   20 %. With `max_offset_a` set, local motion moves origins no further than that limit (`absorb_within_limit`).
7. Optional: `particle_scale` gives every particle one amplitude scale, shared by its tilts and fitted against its own
   half set's map, so particles with weak contrast count less in the score and the reconstruction; `particle_weight`
   fit additionally weights each particle by how well it fits, a soft alternative to `drop_frac`. Both are off by
   default. On the tutorial at bin 1 (24,598 particles, one refinement each from the same poses, RELION's FSC mask)
   the resolution went from 4.11 Å to 3.87 Å with `particle_scale` and to 3.81 Å with both, against 4.05 Å with
   `drop_frac` 0.2; the mean map-model FSC between 4.5 and 3.5 Å against 5L93 rose from 0.224 to 0.342 and 0.350
   (0.255 with `drop_frac`). The scales and weights are in the poses table and in the figure particle_scale.png.

What to expect on the tutorial (21,346 particles, each job's automatic mask): 5.40 Å after the bin-2 refinement (its
Nyquist limit), 4.47 Å with the tilt fits, 4.25 Å after refinement at bin 1, 4.11 Å after a second round of tilt fits
at crop 224 and refinement, 3.99 Å with local motion and 3.93 Å with 20 % of the particles excluded. The same maps read
about 0.4 Å finer in RELION's FSC mask ([Results on the tutorial](#results-on-the-tutorial)).

A refinement continued from an earlier one (its poses, the same half sets) can start each half set from that job's
own half map with `half_start`, instead of both half sets from its merged map; the job refuses when a particle is in
the other half set there, or when fewer than 90 % of its particles are found there (another extraction with other
particle ids). A Live refinement's later rounds always start from their own half maps.

### Local search from a good start

A refinement from poses that are already good (another program's refinement, or an earlier refinement at a finer
pixel) can move them away. The local grid's step (1° and half a pixel at the start) is close to the precision
of a single particle's pose, so most particles take the best of 27 x 27 grid points in every iteration, which is
partly their own noise, and the rule that halves the step (fewer than 30 % of the particles moving) is not met.
Four options of **Subtomogram refinement**, all off by default, change this:

- `step_rule` heldout: each particle's tilt images are split in two by dose rank; the best grid point of each half
  is scored on the other half, and the particle moves only when the other half confirms the move. The step halves
  once fewer than 30 % move so. `heldout_from_a` scores the confirmation on the finer resolutions only. A particle
  with a single tilt image keeps its pose.
- `sigma_angle_deg` / `sigma_origin_a`: Gaussian priors on how far each particle turns and moves from its pose at
  the start of the refinement (not with a global search, `global_iters`, nor in helical refinements).
- `align_lo_a`: the search, the fit, the particle scales and local motion use only resolutions finer than this;
  iterations whose band ends coarser keep the poses.
- `subpixel_rotation`: the best rotation is refined between the grid's points, as positions are.

Measured from good starts, each arm with the job's other settings unchanged (corrected masked FSC 0.143,
interpolated crossing):

- A C1 data set of tubular assemblies (28,183 particles; start: poses refined in another program, map 8.94 Å in the
  reference's mask). The plain local search ends at 9.38 Å; the same job with the poses kept (`align_lo_a` 4 Å, so
  that no iteration searches) reproduces 8.94 Å, so the loss is the pose moves alone. Priors of 0.25° / 0.5 Å end at
  9.04 Å (in a tighter core mask 8.22 Å, the start 8.29 Å there), 0.5° / 1 Å at 9.49 Å, 1° / 2 Å at 9.32 Å;
  held-out moves at 9.88 Å; `align_lo_a` 20 Å at 9.99 Å; the four options together (held-out moves, priors,
  `subpixel_rotation`, `align_lo_a` 20 Å) at 9.24 Å. None kept the start in the reference's mask.
- HIV CA (24,819 particles after tilt fits, C6, RELION's FSC mask, a refinement from 8 Å): the plain search 3.90 Å
  (mean FSC 4.5-3.5 Å 0.191); priors 1° / 2 Å 3.90 Å (0.173), with `align_lo_a` 20 Å 3.92 Å (0.186); priors
  0.25° / 0.5 Å 3.98 Å (0.144); held-out moves 3.99 Å (0.129); all four with `align_lo_a` 20 Å 4.01 Å (0.150). Here
  the poses still improve, and the small moves that priors damp, or that the held-out test rejects one particle at a
  time, add up in the map.

The options therefore stay off. When a start is better than what the local search reaches from the same images,
reconstruct at its poses instead, or refine with small priors (0.25° / 0.5 Å) and compare the result with the start.

### Pose marginalisation

**Subtomogram refinement** searches each particle on a small local grid (27 rotations x 27 origins at `n_local` 1) and
by default keeps the best grid point. With `marginalize` 27 every particle's images are instead inserted at every grid
point, weighted by the particle's posterior over the grid (its score summed over its tilts), and `marginal_pose` sets the
pose the next iteration searches about: mean (the posterior mean, default) or map (the best grid point). A smaller value
keeps that many rotations of most posterior mass. The poses table and the summary report the posterior's width per
particle; each iteration's log line gives its median ("posterior sd").

The option is off by default and has not been found to help. On a tube set refined from another program's poses (start
8.94 Å in a fixed mask, eight iterations from 30 Å with a 1° start step), the posterior mean halved how far the origins
walked (median 3.3 Å against 7.4 Å) but the map still lost as much as with the best grid point (9.31 Å against 9.38 Å;
in a tighter mask 8.77 Å against 8.73 Å from 8.29 Å). Neither the best grid point (9.29 Å, tighter mask 9.42 Å), four
rotations (9.37 Å), the untempered posterior (9.29 Å, tighter mask 8.89 Å) nor a 0.25° start step (9.84 Å, tighter mask 8.58 Å) kept the
start. From a Celeris refinement (9.91 Å) it ties (9.93 Å). On HIV CA (RELION's mask, mean FSC 4.5-3.5 Å) the
posterior mean lost (0.175 against 0.196) and the best grid point gained a little (0.204, 3.88 Å against 3.90 Å). A
marginalised iteration takes 2.4-2.7 times as long (1.2 times with 4 rotations). To keep a good start, reconstruct at
its poses (**Reconstruct subtomograms**) instead of refining.

Pose marginalisation does not combine with `step_rule` heldout (the held-out rule confirms one move, the posterior
replaces the move) nor, with `marginal_pose` mean, with `subpixel_rotation`; the job refuses both. An iteration that
`align_lo_a` holds keeps the poses and inserts the images at them, without a posterior.

### Density-modified references

**Subtomogram refinement** has the reference options of **3D refinement**, applied to the alignment references only;
the half maps, their FSC and the reported resolution still come from the images at the poses found:

- `ref_denmod` (on by default): each half set aligns against its own half map after density modification (the prior
  of **Density modification**, with its local signal scale), every iteration once the map is finer than
  `ref_denmod_from_a` (6 Å). Each half is modified from its own data (its noise from two groups of its own particles,
  at the level the two halves' FSC gives), so no map is fitted against the other half.
- `local_reg` (off): each half's reference is weighted region by region and band by band by its local
  signal-to-noise ratio, measured from that half map alone (below 15 Å).
- `wiener` (0, off): above 0, the half maps are solved with the previous iteration's FSC as the regulariser (RELION's
  T, here a factor on it) instead of a fixed small one.

On the tutorial at bin 1 (21,346 particles, scored against the deposited model 5L93, mean map-model FSC between 4.5
and 3.5 Å), `ref_denmod` raised the agreement with the model to 0.504 (one refinement from the same start, with RELION's
alignment mask), against 0.467 in an earlier refinement without it from that start; `local_reg` gave 0.484. A `wiener` run read the Nyquist limit (2.70 Å) by its
half-map FSC while its map agreed less with the model (0.373): judge these options by a model, not by the half-map
FSC.

## Helical subtomogram averaging

Filament segments (from **Pick in tomograms** in filament mode, or RELION picks with `rlnHelicalTubeID`) can be
refined with a screw symmetry, as helical refinement does for single particles. The rise and twist are the user's
values: nothing in the job takes them from the data. The map's z axis is the filament axis; twist > 0 is right-handed
(RELION's sign). Keep `sym` at C1 and give any rotational symmetry about the axis as `helical_sym`.

1. Compare hypotheses at fixed poses (**Reconstruct subtomograms**). With `helical_rise_a` and `helical_twist_deg`
   set, the half maps are made at the particles' poses and the screw is imposed on each. More symmetries are compared
   at the same poses: a list in `helical_hypotheses` ("rise / twist [/ sym]; ...", for example a groove alone as
   "85 / 0") and a grid of `helical_scan_rise` x `helical_scan_twist` ("first:last:step"); `helical_scan_hands` both
   (the default) also scores every twist with the other sign. For each hypothesis the job reports, in a table
   (helical_hypotheses.csv), a figure and the summary:
   - the cross-validated FSC: each half with the screw imposed against the other half without it, in the helical
     mask, as a mean over the band from 60 Å to the C1 halves' resolution. This is the number to compare. Its two
     factors (half 1 imposed against half 2, half 2 imposed against half 1) are listed too; their difference is the
     noise each comparison is judged against;
   - the symmetry score of each half map alone (the map against its screw-moved copies over the central
     `helical_z_percentage` of the box), for the shape of the landscape only: it favours screws with fewer steps;
   - the FSC of the two imposed halves, which is not a comparison: averaging more copies raises it whether the screw
     is right or not;
   - the relation of each hypothesis to the best one: a subgroup (every k-th subunit of the best screw) or a
     supergroup (the best is its subgroup). A subgroup holds the map of its supergroup too and scores close to it.
   Before anything is imposed, the helical axis is placed (`helical_axis_fit`): its tilt and its offset across the
   axis are fitted by the symmetry correlation of the screw in `helical_axis_screw`, for example the groove alone,
   which every lattice on that groove shares (a screw without twist fixes the tilt only: the axis keeps its position
   across). With hypotheses to compare, only `helical_axis_screw` places the axis (the job's own rise and twist would
   favour that hypothesis); without it the axis is not fitted and the job says so. Each half map's own axis is fitted
   and reported, but one move (the fit of the two halves' mean map) is applied to the poses of both half sets, or to
   neither, so that the halves stay in one frame; the halves are then made again at the moved poses, and a
   disagreement between the two halves' own fits is warned about. The summary records how the axis was placed.
   The summary gives the best hypothesis, its margin over the runner-up and over the best hypothesis that is neither
   its subgroup nor its supergroup, each with the noise beside it. The job warns when a margin lies within the noise,
   when the cross-validated FSC varies less over the hypotheses than three times the median noise, or when the best
   hypotheses of the two factors differ by more than the noise. The comparison runs on the half maps Fourier-cropped
   to a pixel of a third of their C1 resolution, and the job's own map always uses `helical_rise_a` and
   `helical_twist_deg`. Use the poses of a C1 refinement: poses refined with one screw favour that screw, and the job
   warns when the poses come from a helical refinement.
2. Refine (**Subtomogram refinement**) with the chosen rise and twist. Each iteration the screw is imposed on
   each half map after it is solved, before the masks and the FSC; references are masked by a cylinder over the whole
   box (`helical_outer_a`, `helical_inner_a` for a lumen; 0: the filament width of the picks), and the FSC by the
   cylinder times a taper beyond the central `helical_z_percentage`. Origins are kept within half a rise along the
   axis (a move by one subunit with the matching turn about the axis is the same pose). `helical_search` refines the
   rise and twist on each half map alone within `helical_search_rise_frac` and `helical_search_twist_deg` of the
   last values, never outside `helical_rise_min_a` – `helical_rise_max_a` and `helical_twist_min_deg` –
   `helical_twist_max_deg`; a value on a bound is warned about. Set `sigma_tilt_deg` and `sigma_psi_deg` to keep
   segments near their traced axis (both are 0 by default, and a helical run warns then). The solvent mask setting,
   local regularisation and density-modified references (`ref_denmod`) are not used in a helical refinement, and the
   job says so.
3. Start. A reference map, or the map at the particles' poses, has its axis placed as in step 1 (with
   `helical_axis_screw`, else `helical_rise_a` / `helical_twist_deg`; one move for both half sets) and the poses are
   moved with it; a lattice or cylinder start is on z by construction. From a reference map the halves start apart.
   Without one, or with `helical_start` lattice (a cylinder carrying the given lattice) or cylinder, the half sets align
   to their joint map for `helical_lock_iters` (8) iterations at `helical_lock_res_a` (12 Å) and then go on alone (at
   most `n_iter` − 2 iterations are joined, so the half maps are measured apart); stacks that carry a refinement's poses
   start apart without a reference too. Use searched iterations (`global_iters`) then, since the segments' phases about
   the axis are unknown. In the searched iterations each segment is also scored with its axis reversed, and each
   filament takes the direction its segments' summed scores favour (`helical_polarity`; each half set's segments of a
   filament vote apart, and with `psi_flip` off the traced direction is kept); local iterations keep the polarity. Dn
   symmetries find their 2-fold axes in each half map.

One filament stays in one half set (with the filaments touching it), and duplicates are counted within half the
segment spacing of one filament. On simulated tubes (300 Å diameter, 85 Å pitch, 12 subunits per turn, 10 Å pixels,
tilts ±60°, 100 segments), the mean FSC against the true map between 60 and 25 Å was 0.77 in C1 and 0.96 with the
screw imposed; started 2.5 % and 2 % off in rise and twist and searched, it reached 0.96 again. In the hypothesis
comparison at the true poses the cross-validated FSC read 0.78 for the true lattice, 0.72 for the groove alone (a
subgroup), 0.68 for C1 and below 0.05 for every twist of the other hand. A subgroup can score within the noise of the
true screw; the job names it as a subgroup, and the true screw is the one that imposes more.

## 2D classification of subtomograms

**2D classification** (`Class2D`) also takes subtomogram particles: choose an **Extract tilt stacks** job (or a
Subtomogram refinement) as *Particles*. Each particle enters as one 2D image, its tilt image nearest 0° (among equal
tilts the one acquired first, which has the least dose), with that image's own CTF at the particle's depth and its
dose weight. The class averages are ordinary 2D classes of the particles' views; good and junk classes are chosen in
the gallery as for single particles, and **Select classes** keeps them.

The selection is a *Stacks* input for **Subtomogram refinement** and **Reconstruct subtomograms**, and a *Picks* input
for **Extract tilt stacks** (only the selected particles are cut again). These jobs take the selected particles with
the poses of the tilt-stack job behind the classification; the 2D alignments are not used. Single-particle jobs refuse
such a selection, and tomography jobs refuse a selection of single particles.

*Tilt images per particle* (`tilt_images`, default 1) sums each particle's n tilt images nearest 0°, within 10° of the
nearest one. The sum has more signal, but the tilts show slightly different views of the particle, and the CTF of the
sum is approximated by one CTF at the mean defocus.

A tilt image is a projection through the whole specimen, so where particles lie above one another along the beam (the
top and the bottom of a VLP at 0°, for example), the image at one position also holds the particles above and below
it. The 2D classification of tilt images is meant for isolated particles (thin ice, lamellae with separated
complexes); in crowded samples in which particles overlap along the beam, its classes reflect those neighbours as well
as the particle.

The 2D images are tilt images, not projections of reconstructed subtomograms. A subtomogram lacks a wedge of
directions along the beam (the missing wedge), so a projection of it lacks information in a direction set by how the
particle lies relative to the beam, and its 2D classes would sort the particles by the orientation of the wedge as
much as by their structure. A tilt image near 0° has no missing wedge: it is a projection of the particle, as in
single-particle cryo-EM.

## Subtomogram 3D classification

**Subtomogram 3D classification** (`TomoClass3D`, [wiki page](/docs/wiki/tomoclass3d)): *Refinement* = a Subtomogram
refinement. The particles keep the refinement's poses and are sorted into *Classes* (`n_classes`, default 3) by
comparing their tilt images with each class's map up to `res_a` (0: twice the refinement's resolution), inside the
refinement's mask. Set the symmetry as in the refinement. Each class gets its own map, half maps and FSC; classes.png
shows them side by side.

*Start from* (`init`) defaults to *Random classes*. Each particle starts in a random class determined by `seed`.
The *Variability* option fits a Gaussian mixture to the particles' coordinates along the main directions of
variability. All tilt images of a particle share the same coordinates.

On EMPIAR-10164 (7,395 particles, three classes, seeds 0 and 1), both starts gave the same main split. Only
*Random classes* reproduced the third class in both half sets. It held 413 or 922 particles with *Random classes*
and 223 or 38 with *Variability*. With the half-set check, 25 iterations on one RTX 4500 Ada took 80 – 83 s per
job with *Random classes* and 136 – 161 s with *Variability*.

On simulated tilt series at low
signal (noise three times the projections' standard deviation per pixel, two states), *Variability* recovered a
minority of one quarter in both half sets in 9 of 9 runs, against 1 of 9 for *Random classes*. The wiki page
gives the full comparison.

With *Check against the half sets* (`check_halves`, on by default) each half set is also classified on its own, and
the job reports whether the classes come back from independent particles. A classification always produces classes
that look different, even of one population; when they do not come back in both halves the job warns that they may
split one population by noise.

The poses stay those of the refinement unless *Local search step* (`local_step_deg`) is above 0: each particle's pose
is then also searched near its current one under every class (origins within `local_offset_a`), each half set
against class maps of its own particles, which helps when the refinement's poses were blurred by the mixture of
states. The search starts at the third iteration, so `n_iter` must be above 2. On simulated tilt series with poses off by 4° and 4 Å it
recovered the classes as at fixed poses and brought the median angle error to 1.6°.

To go on with some classes: **Subtomogram refinement** with *Stacks* = the classification and *Classes* (`classes`) =
the classes to keep, for example "1,3", or choose a class card of the classification as *Stacks*. The refinement
starts from those particles' poses.

## Modes of variation of subtomograms

**Modes3D (modes of variation)** (`Modes3D`, [wiki page](/docs/wiki/modes3d)) with *Particles* = a **Subtomogram
refinement**, a **Reconstruct subtomograms** job, a **Subtomogram 3D classification** or a Select of one finds the main
ways the density differs between the particles at their refined poses (the poses are that job's). Each tilt image of a
particle is compared with the mean map at its own orientation, CTF and dose weight, and all images of a particle share
one coordinate along each mode: the covariance of the density is estimated from the products of the particle's image
coefficients, those between two different tilt images included, whose noise is independent. The modes are the
covariance's leading eigenvectors, and each particle's coordinates follow from one least-squares solve on them, as for
single particles. *Tilt images per particle* (`tilt_images`, default 0 = all) keeps each particle's n images nearest 0°
instead; 1 treats each particle as one image.

Set `n_modes`, `filter_res_a` (coarser than the refinement: differences between particles are found at low resolution)
and the symmetry as for single particles; keep `half_check` on: each half set is solved alone and a mode counts only
when it comes back in both (half-set |cc| at or above 0.5). A finished job opens like a single-particle Modes3D: the
volume explorer (its lasso makes a Select that a **Subtomogram refinement** or **Reconstruct subtomograms** takes),
**Variability maps & clusters** (bins and clusters reconstructed from the tilt stacks with half maps), and the
artefact check, which compares each mode with the tilt series, defocus, depth, number of tilt images, viewing direction
at the lowest tilt (where the missing wedge lies), pose fit, contrast scale and half set.

On simulated tilt series (121 particles × 31 tilts at 6 Å per pixel, a domain moved by up to ±18 Å, noise three times
the projections' standard deviation per pixel) the coordinates of mode 1 correlated with the true displacement at
0.978 – 0.983 and the mode reproduced between the half sets (|cc| 0.66 – 0.75) with all tilts; from each particle's
image nearest 0° alone the correlation was 0.45 – 0.65 and the mode did not reproduce (|cc| ≤ 0.07). Particles without
heterogeneity gave no reproducible mode (largest |cc| 0.04 – 0.24 at noise 1 to 6). The wiki page lists the full
set of measurements, and those on EMPIAR-10164 (the tutorial data), whose particles vary reproducibly with all their
tilt images and not with one image each, part of it following the viewing geometry, which the artefact check reports.

## Place molecules

**Place molecules** (`PlaceMolecules`, [wiki page](/docs/wiki/placemolecules)) draws the maps of particle sets at their
poses in the tomograms they came from, as one 3D scene. *Particle sets* (`particles`) takes one or more jobs with
poses: a **Subtomogram refinement**, a **Reconstruct subtomograms** job, a **Subtomogram 3D classification** (one
molecule type per class, each with its class map; a class card gives one class) or 3D picks with poses. *Maps*
(`maps`) replaces a set's own map, in the same order (a map job, a class of one, or a file). *Tomograms* (`tomograms`)
chooses a **Reconstruct tomograms** job; empty, the job takes the tomograms of the particles' lineage, else the
project's newest reconstruction of each tilt series.

Each type's map is triangulated at the 3D viewer's default level of that map (or the level given in *Surface levels*,
`levels`) at four levels of detail, and every particle is an instance of that surface. The page draws the copies with
ambient occlusion, a shadow from a light above the viewer and outlines, and the tomogram as a slice of any thickness
along x, y or z, or as a slab; with *molecules only near the slice* it shows the copies that the slice cuts. Copies can
be coloured by type, class, score, depth, orientation (the direction of the map's z axis in the tomogram), half set or
the map's local resolution. A click on a copy names its particle. Each type's level, colour, opacity and visibility are
changed on the page, as are each segmentation's colour and opacity and the tomogram's opacity (0 % hides a type, a
segmentation or the tomogram). See-through copies show only their surfaces that face the viewer, so a copy's far side
does not show through it, and a slice between copies covers those behind it. *Save view* keeps these settings with the
camera; new levels, colours and opacities also re-make the exports (ChimeraX transparency, glTF material alpha with
blending; a fully transparent type has no copies in the glTF file and is hidden in ChimeraX). *Image* saves a PNG at
twice the screen's resolution, *Movie* a turn of the scene as WebM; both show the opacities as set.

The job checks each placement (*Placement check*, `check`): the map, low-passed to the tomogram's voxel size, is
correlated with the tomogram around each of up to 300 poses, and again at random rotations (same positions) and at
random positions (same rotations). On the tutorial (TS_01, tomogram at 10 Å per voxel) the refined poses of 5,051
particles gave a median r of 0.29 against 0.02 at random rotations. A **Subtomogram 3D classification** of these
particles into two classes split them into 3,749 particles at r 0.38 and 1,302 particles at r 0.03, no better than
random rotations: the second class holds particles that do not sit on the lattice. A type whose poses do not beat
random rotations is drawn where its poses put it; the job warns, and the page marks that type's row and the check line
above the scene with the verdict, since its copies may look like correctly placed molecules in random orientations.

A finished job also opens in the Studio (*Open in Studio* on its page) for figures: the molecules in one flat colour per
type (*Cellular* colours, or colour-blind safe sets), smooth surfaces (each map low-passed to 10–30 Å at the level
that keeps its volume), smoothed membranes, the membrane-bound or the free copies of a type, and a slab of any direction
that keeps the copies whose centres lie in it and closes the membranes where it cuts them; the *Cellular
(illustration)* look path traces the scene on white with soft occlusion and outlines in each molecule's own darker
colour. The [Studio guide](studio.md) (section Placed molecules) describes the controls and the commands.

The exports are in the job folder's exports/: scene.cxc opens the tomograms and maps in ChimeraX and places every copy
(one model per type with a position per copy, drawn instanced); a RELION star per tomogram with coordinates in its
voxels and the angles of each copy, which ArtiaX opens; the surfaces as OBJ and each tomogram's scene as glTF (glb: one
mesh per type, a node per copy) for Blender or other renderers. *Pasted volume* (`paste_volume`) also writes the maps
summed at their poses on each tomogram's grid and a label map with the type number where a copy is above its level.

*Segmentation* (`segmentation`) adds surfaces of segmented structures: the membranes of a **Segment membranes** job, or
label maps, masks and probability maps as .mrc files on a tomogram's grid (named after their tilt series; a probability
map is cut at *Probability level*, `seg_level`). Each connected piece gets its own colour (or one colour per
segmentation), and every copy gets its distance to the nearest segmented voxel, which *colour by distance to membrane*
shows. On the tutorial (five tomograms, the membranes of a **Segment membranes** job) the lattice class sat at a median
of 75 Å from a membrane and the other class at 394 Å. scene.cxc opens the segmentation surfaces too (OBJ in ChimeraX's
frame of the tomogram).

Single particles. **Place molecules** also takes 3D poses of single particles (a **3D refinement**, a **3D
classification**, a **CTF refinement** (its per-particle defocus gives each copy a depth), **High-resolution template
matching** or a selection of these) and puts each particle's map back on its micrograph: at its pick plus its refined
shift, turned by its pose, at the depth its own defocus gives (higher in the ice for less underfocus; 0 without
per-particle defocus), with the micrograph as a plane under the copies. The placement check projects the map at each
pose with the particle's CTF and correlates it with the micrograph against the same projection shifted the other way,
mirrored, with the rotation transposed, with the other hand of the map and at random rotations. *Residual micrographs*
(`residual`, on at most `residual_max` micrographs, at the pixel size `work_apix`) subtract every placed particle's
projection, scaled to the micrograph, and the page shows the micrograph or its residual: particles that were not
placed, and those never picked, stand out in the residual. On the RELION β-galactosidase tutorial (EMPIAR-10204, 24
micrographs, 2,857 refined particles) the projections at the poses had a median r of 0.147 against at most 0.034 for
every control.

Which micrographs or tilt series a job uses is set by *Which micrographs / tilt series* (`series`): a number N takes the
N with the most copies (all types counted, ties by name), names take those, empty or `all` takes every one. The default
is 20, so that a job on a data set of thousands of micrographs stays quick; the scene, the placement check, the residuals
and the exports use only the micrographs chosen. For single particles the *Micrographs* input narrows the choice first
to a **Curate micrographs**, **Starred micrographs** or **Best micrographs** job's set (a selection on a micrograph panel
becomes such a job with *Review with these limits...*). The job runs on the CPU by default and starts at once beside GPU
jobs; with *GPU* (`gpus`) set to auto or a GPU number it waits for that GPU and computes the projections, residuals and
checks there.

The same scene is drawn from Python (`r.scene("TS_01")`: camera, look, render to PNG, movie through ffmpeg) and from the
MCP tools for rendering molecule scenes, by the job's page in headless Chromium: on the GPU when the browser
reaches it, otherwise on its software renderer (slower, without ambient occlusion and shadows).

## Live: processing during collection

The **Live** page (the ⋯ menu of the top bar) also runs subtomogram averaging while the microscope collects. The
selector next to the page's title switches the session between single particles and subtomogram averaging; it can be
changed only while no stage runs. A session of subtomogram averaging has seven stages: Import tilt series, Motion &
CTF, Align, Tomograms, Pick, Extract and Refine. Each stage is one ordinary job of its type (**Import tilt series**,
**Tilt motion correction & CTF**, **Align tilt series**, **Reconstruct tomograms**, **Pick in tomograms**,
**Extract tilt stacks** and **Subtomogram refinement**) that keeps running for the whole session: when the job
before it has more tilt series, it processes the new series and keeps the results of the series it has already done.
The ⚙ of a stage opens that job's form; with no job chosen, the settings given there are used for the job the session
makes. Each stage has ▶ / ❚❚ / ■ controls and an *auto* switch, as in a single-particle session.

- **Import tilt series**: the stage's settings give the .mdoc folder (`mdoc`), the movie folder (`frames`), the pixel
  size (`apix`), the dose per tilt (`dose_per_tilt`), the tilt axis (`tilt_axis_deg`) and the defocus hand (`hand`).
  A tilt series is taken in once it is complete: its .mdoc and every movie it names have not changed for *Settled
  after (s)* (60 s by default). A series whose .mdoc names movies that are not there is taken in, with those tilts
  marked as missing, once its .mdoc has not changed for *Movies missing: take after (s)* (0: three times the settled
  time). Series are numbered in the order they complete, and a series once taken in keeps its number. When the .mdoc
  of a series taken in later names more tilts (the collection paused longer than the settled time within a series,
  then went on), the series is taken in again with all its tilts, under the same number, and every later stage does
  it again. The card lists the series that are not complete yet and why (tilts so far, a movie still being written).
- Motion & CTF: while the stage's job waits for the import, it already corrects the tilts of the series being
  collected, each as its movie arrives, and fits their CTF. When the series is complete and imported, the job reads
  those tilts back and only does what needs the whole series (the tilt-axis check, the second CTF pass, the
  consistency pass). The first series is not done ahead: the stage's job is made once a series is imported.
- **Pick**: the picking mode is the user's choice. Without a chosen job, the stage waits until its settings give
  the mode (`mode`: spheres or blob with their sizes, or template with a map as `reference`). The automatic threshold
  is set per tomogram from its own candidates, so the number of objects kept can differ widely between series. A
  fixed threshold set on the pick job's page with *Apply to this job* (the value the page shows for a good series)
  keeps them comparable: the tomograms picked so far are kept again at once, every later one is picked with it, and
  the extraction cuts again the tomograms whose picks changed. No job is made again.
- **Extract**: half sets are fixed per particle by the pick job, which records each pick's half when it is first
  picked (by object for spheres; for template and blob picks by the side of the tomogram's median x, as in a batch
  extraction) and keeps it when a threshold change keeps the pick again. The card warns when one half holds less than
  half as many particles as the other, and names the most unequal series. A series that is cut again (its picks
  changed) is written as a new set of stack files; a refinement round that started before reads the files it started
  with until it ends. The earlier set is removed once no round reads it any more (after the round, at the latest when
  the extraction or the refinement ends).
- A job run again (a resumed session, a batch job run again in place) keeps every series whose input and settings
  have not changed. Settings are compared by the values that differ from their defaults.
- Changing a stage's job: when a stage is given another job, or its job is cleared after its settings were changed
  (the session then makes a new one with them), the former job stops and keeps what it made. Each later stage then
  makes a job like its own (same settings, the stage's settings over them) on the new job and stops its former one;
  the refinement starts again from its reference. A job that has already run (finished, failed or stopped) and is
  chosen for a stage is not run again: the session makes a new job with its settings and inputs, and the chosen job
  keeps its results.
- **Refine**: the reference and the symmetry are the user's. The stage makes no job until its settings give a
  reference map (`reference_map`) and the symmetry (`sym`, C1 if not given), or a **Subtomogram refinement** job made
  with them is chosen. The first round runs once *Start at (particles)* subtomograms have been extracted (1,000 by
  default), from the reference. Each later round runs once the particles have grown by *Again when ×* (0.5: by half),
  on every particle extracted so far, from the poses and half maps of the best round so far (low-passed to 1.5 times
  its resolution). A particle keeps the half set of the round it was refined in, also when a threshold change lays
  its tomogram's picks again with another split. Each new round is compared with the best round in one fixed mask
  (the refinement's `mask` when it names a mask, otherwise no mask), because each round's own automatic mask differs
  and can rank the rounds the wrong way. A round whose crossing in that mask is more than 1 % coarser than the best
  round's does not replace it: its half maps are kept in the job's data folder (live/rNN), and the next round starts
  from the best round again. The card shows the number of rounds and the best one.
- End of the collection: when no new tilt series has been complete for *End after (s)* (1,800 s by default) and
  none is being written, the collection counts as over. Each job then ends once the job before it has ended and it has
  processed every series. The refinement first runs a final round on all particles from the reference, as a refinement
  started after the collection would; it becomes the job's result, and the best round of the collection is kept in
  live/rNN. When tilt series arrive after that and the collection ends again, or a pick threshold is changed after
  the end, the extraction and the refinement run again, and the refinement makes a new final round; a final round
  that failed three times on one extraction is tried again only when the extraction changes. With *Auto* off on the
  import stage, complete series wait for ▶ (one press takes in what is complete then), and the collection can still
  count as over.
- The reference's contrast follows the conventions: a map has the matter white, and so do subtomograms extracted
  with `invert` on (the default, as RELION), so the reference is used as it is; with `invert` off it is inverted, and
  `invert_reference` turns a reference whose matter is dark. The images do not decide the contrast at the start: at a
  few hundred particles the sign of the reference's fitted scale is not reliable, and a refinement started from an
  inverted reference can converge to an inverted map. A clearly negative scale is reported as a warning.
- A job that fails is started again up to three times in a row when the failure may pass (out of memory, a process
  that ended); otherwise the card shows the error and the stage waits for ▶. A refinement round that fails (out of
  memory, for example) is tried again after 60 s, then after 120 s; after three failures in a row the next round waits
  until the particles have grown by *Again when ×*, or, after the end, until the extraction changes. A failed round
  gives back its memory before it waits. The card shows the error and the time to the next try. A job stopped on its
  own page pauses its stage. The header shows the tilt series taken in, the tilts per series, the series being
  written, the last tomogram and the best map so far.
- All the session's GPU jobs share the queue's GPUs: on one GPU, the six jobs share it. Each holds a place on the GPU
  while it waits for new series. At most two of them compute on one GPU at a time: each pass over new series, each
  tilt corrected as it arrives and each refinement round first takes one of two work places of its GPU, and a job
  that finds both taken waits, holding no GPU memory (its card says "waiting for a GPU slot"; pausing it then stops
  the wait). Jobs made for different numbers of GPUs share one set of places per GPU, at the smallest number any of
  them allows. The places are files in the project's .live/work folder, one folder per computer and GPU, writable by
  every user of the project; where the file system has no file locks, or on the CPU, jobs compute without them. Each
  job may therefore use half of the card's memory. A refinement round that keeps its images in host memory records
  them in the host-memory ledger, so that the other jobs size their memory around it.

What to expect: on a replay of four tutorial tilt series (41 tilts each, one tilt every 10 s, one RTX 5090 shared by
all jobs; motion correction at bin 2, tomograms at 10 Å, spheres picked at a fixed threshold, subtomograms at bin 2,
C6 from the tutorial's reference) the first map came about 10 min after the first tilt, and a map on all 24,447
particles about 4 min after the last tilt; the final round from the reference took about 3 min more. The final round
agreed better with the deposited map EMD-4015 than the chained rounds of the collection (mean FSC between 25 and 12 Å
0.33–0.40 against 0.15 in two replays). With *Settled after (s)* 30 s, a series' tomogram was ready 1–2 min after its
last tilt.

## When it goes wrong

| symptom | look at / fix |
| --- | --- |
| import fails: no dose, no tilt axis | set *Dose per tilt* and *Tilt-axis angle* |
| everything is at the wrong scale | the .mdoc's pixel size was that of a preview: set *Movie pixel size* |
| CTF hand check disagrees | set `hand` (−1 / 1) and import again; with the wrong hand the defocus gradient across a tilted image is applied the wrong way |
| tomograms are mirror images (a chiral template finds more picks mirrored) | the movies were read with the wrong y orientation: check *Flip frames in y* (`flip_y`) |
| few landmarks / large landmark halves | `fiducial_nm` (bead size), `search_a`; without gold, align again with picks (`picks`) |
| tilts jump or show another area (lamellae) | the run log lists the tilts left out (`reject_tilts`); a series with more than half of its tilts left out is not aligned: check it, or leave it out (`exclude_series`) |
| spheres missed | widen `radius_min_a` / `radius_max_a` so that the range brackets them; `shell_width_a` |
| template matching finds few particles | finer `angle_step_deg` (10°); check the reference's symmetry and hand; reconstruct with `ctf` none |
| almost no picks in denoised or SIRT-weighted tomograms | `cutoff` auto or null (the cut-off from the search size assumes independent noise per voxel) |
| a local refinement from good poses (another program's refinement) ends worse than its start | the local grid's step is close to one particle's precision, so the poses walk: reconstruct at the poses, or refine with small `sigma_angle_deg` / `sigma_origin_a` ([Local search from a good start](#local-search-from-a-good-start)) |
| workstation runs out of RAM | extract with `layout` series (stacks read memory-mapped) |
| one half set drifts as a whole | small data sets: compare poses within each half set |
| particles lost after re-extraction | duplicates are left out of later extractions from a refinement; particles it rejected by `drop_frac` are cut again with `include_dropped` (on by default; off, the rejections compound, and the next refinement's summary warns) |

## Python

The same routes from Python ([Python API](python-api.md)). From raw tilt movies:

```python
ti = prj.tomo_import(mdoc="/data/session/mdoc", frames="/data/session/frames", dose_per_tilt=3.0)
mc = prj.tomo_motion_ctf(tilts=ti, bin=2)
al = prj.tomo_align(tilts=mc)
rec = prj.tomo_reconstruct(tilts=al, preset="For looking and picking (10 Å, deconvolved)")
```

From tilt series already processed in RELION 5 (motion correction, CTF and alignment are read with them, so the
reconstruction takes the import directly):

```python
ti = prj.tomo_import(star="/data/relion5/tomograms.star")
rec = prj.tomo_reconstruct(tilts=ti, preset="For looking and picking (10 Å, deconvolved)")
```

Then, on either:

```python
pk = prj.tomo_pick(tomograms=rec, preset="Spheres: virus-like particles")
ex = prj.tomo_extract(picks=pk, preset="Bin 2 for refinement")
r2 = prj.tomo_refine3d(stacks=ex, reference_map="/data/ref.mrc", preset="Bin 2 from picks", sym="C6")
ct = prj.tomo_ctf_refine(stacks=r2)
po = prj.tomo_polish(stacks=r2, tilts=ct)
ex1 = prj.tomo_extract(picks=r2, tilts=po, preset="Bin 1 for high resolution")
r1 = prj.tomo_refine3d(stacks=ex1, reference=r2, preset="Bin 1 from a bin-2 refinement", sym="C6", diameter_a=230)
```

## References

Buchholz et al. 2019 (Noise2Noise for cryo-ET, cryoCARE); Castaño-Díez et al. 2012 (Dynamo); Castaño-Díez et al. 2017
(Dynamo's model catalogue); de Teresa-Trueba et al. 2023 (DeePiCt, EMPIAR-10988); Kremer et al. 1996 (IMOD);
Mastronarde and Held 2017 (IMOD's tilt-series alignment); Powell et al. 2025 (EMPIAR-11983); Tegunov et al. 2021 (M);
Wiedemann and Heckel 2024 (DeepDeWedge); Zeng 2012 (a back-projection filter that approximates SIRT); Zheng et al. 2022 (AreTomo); Zivanov et al.
2022 (RELION 4 subtomogram averaging); Zivanov et al. 2019 (Bayesian polishing). The full entries are in docs/references.md in the repository.
