# Align tilt series: the geometry of every tilt

## In plain words

To see a piece of a cell in three dimensions, the microscope photographs it many times while tilting it. The sample
never turns perfectly: it shifts, drifts and sometimes jumps. Before the pictures can be combined, the program must
know exactly how each was taken.

Imagine walking around a sculpture and taking photographs. If you find the same few spots on the sculpture in all of
them, you can work out where you stood each time. Here the spots are tiny gold beads in the sample or, if there are
none, small patches of its texture. Small errors matter, because they blur everything that follows.

## The problem

*Align tilt series* (TomoAlign) finds, for every image of a tilt series, how a point of the specimen maps onto it: the
direction of the tilt axis, the tilt angle and the image shift. It follows gold beads, or patches of image texture
where there is no gold, through the series and solves their 3D positions together with the geometry. The result is
written in RELION 5's convention (Burt et al. 2024), so that RELION reads it as it is. Like every tomography job,
TomoAlign is marked experimental in the dashboard.

A tilt series is a set of projections of one specimen, recorded while the stage turns from about -60° to +60°. The
stage does not turn about a perfect axis, the specimen drifts between exposures, and the stage can jump by hundreds or
thousands of Å when it tilts. Before a tomogram can be computed ([[tomoreconstruct]]), every image has to be placed in
one common frame. What can be measured is where recognisable features appear in each image; what is wanted is the one
geometry that explains all those positions at once. An error of a few Å per tilt blurs every later step: picking,
subtomogram averaging and the resolution of the final map.

## The idea in simple terms

Think of photographing a sculpture while walking around it. If you mark a few distinctive spots on the sculpture and
find them in every photograph, the positions of those spots tell you, for each photograph, where the camera stood and
how it was turned. Each spot is seen many times, so its 3D position and the camera positions can be solved together,
and a spot misplaced in one photograph is outvoted by the others. In a tilt series the spots are gold beads or small
patches of texture, the photographs are the tilt images, and the joint solution is called a **bundle adjustment**.

Two things make tomography harder than this picture. Some motions cannot be measured at all: moving the whole volume,
or turning it slightly about the tilt axis, moves every spot consistently, so the data cannot distinguish them from
the true geometry. And without gold, the texture patches are not rigid points: in a thick specimen a patch seen at
-50° and at +50° is not the same piece of material. The sections below deal with both.

## The model

A landmark at 3D position $P_m$ (Å, from the tomogram's centre) is seen in tilt $t$ at the image position

$$u_{mt} = \left[ R_z(\psi_t)\, R_y(\theta_t)\, P_m \right]_{xy} + s_t$$

with $\psi_t$ the tilt-axis angle (degrees; the axis runs along $R_z(\psi_t)\, e_y = (-\sin\psi_t, \cos\psi_t)$ in the
image, so $\psi_t$ = 0 puts it along the image $y$ axis), $\theta_t$ the tilt angle, $s_t$ the tilt's shift
(Å from the image centre, the pixel of index $n/2$ rounded down, as in RELION 5; an odd-sized image is
moved half a pixel when it is binned so that this holds) and $[\cdot]_{xy}$ the first two coordinates. This is RELION 5's geometry,
$x = [R_z(\mathrm{ZRot})\, R_y(\mathrm{YTilt})\, R_x(\mathrm{XTilt})\, X]_{xy} + \mathrm{shift}$, with XTilt = 0.
Figure 1 (left) shows the beam directions of such a series.

With the angles fixed, $u$ is linear in the unknowns $(P_m, s_t)$, and the bundle adjustment is a weighted linear
least-squares problem, nested inside a one-dimensional search for the tilt-axis angle $\psi$:

$$\min_{P, s} \sum_{m,t} w_{mt} \left| A_t^{xy} P_m + s_t - u_{mt} \right|^2$$

$A_t^{xy}$ is the top two rows of $R_z(\psi) R_y(\theta_t)$. The weights are Huber weights,
$w = \min(1, 1.5\,\sigma / r)$, from the residual distance $r$ and its robust spread $\sigma$ (1.4826 times the median
residual); observations beyond $4\sigma$ are dropped.

**The gauge.** A 3D shift $d$ of the whole volume changes every shift by $-A_t^{xy} d$ and leaves every residual
unchanged; a common offset of all tilt angles is a rotation of the volume. These undetermined directions are fixed by
convention: the landmarks' mean height is the tomogram's centre ($z = 0$), and the shift of the tilt nearest 0° is
zero. Two alignments of the same series can only be compared after this gauge is taken out.

**Per-tilt angles.** A real stage turns the image slightly as it tilts. After the global solution, each tilt gets its
own corrections $\delta\psi_t$ and $\delta\theta_t$ (and a new shift) by Gauss-Newton steps with the landmarks fixed
and a Gaussian prior of $\sigma_0$ = 0.25° on both angles:

$$\min \sum_{m,t} \frac{w_{mt}}{\hat{\sigma}^2} \left| u^{model}_{mt}(\delta\psi_t, \delta\theta_t) - u_{mt} \right|^2 + \sum_t \frac{\delta\psi_t^2 + \delta\theta_t^2}{\sigma_0^2}$$

$\hat{\sigma}$ is the observations' own scatter. The $\delta\theta_t$ are kept at zero mean, and the mean of the
$\delta\psi_t$ goes into $\psi$. Tilts with fewer than 6 landmarks keep the global angles.

**Coarse shifts.** Before any landmark can be followed, the large stage jumps are found by correlating each tilt with
its neighbours in angle, after stretching it perpendicular to the tilt axis so that points at height 0 coincide:

$$S = R_z(\psi)\, \mathrm{diag}\left(\frac{\cos\theta_{to}}{\cos\theta_{from}},\ 1\right) R_z(-\psi)$$

The correlation is normalised over the area the two images share at each shift (masked registration, Padfield 2012).

## A worked example

Take a series from -60° to +60° in 3° steps (41 tilts), aligned at 8 Å per pixel with 60 landmarks.

- **Why stretch.** A feature at height 0, 2000 Å from the tilt axis, appears 2000 cos 57° = 1089 Å from the axis at 57°
  and 2000 cos 60° = 1000 Å at 60°: 89 Å, or 11 pixels, apart in two neighbouring images. Without the stretch a
  correlation of the two images would be smeared by that amount at the edges of the field.
- **How well the bundle is determined.** The unknowns are 2 shifts per tilt, 3 coordinates per landmark and the axis:
  $2 \cdot 41 + 3 \cdot 60 + 1$ = 263. A landmark seen in every tilt gives $2 \cdot 41$ = 82 numbers, so 60 such
  landmarks give 4,920 observations, about 19 per unknown. The job fails a series with fewer than 1.5 observations per
  unknown, or with more than a quarter of its tilts seen by fewer than 3 landmarks: a small residual means nothing when
  the geometry is fitted exactly by too few points.
- **What the gauge hides.** Moving the volume 100 Å up ($d$ = (0, 0, 100) Å) shifts the 60° image by
  $-100 \sin 60°$ = -87 Å across the tilt axis (along $x$ for $\psi$ = 0) and the 0° image not at all. Two alignments that differ in exactly this way are the
  same alignment.

{{figure tomo-missing-wedge "Left: the beam directions of a single-axis tilt series at five of its tilts, seen along the tilt axis, and the central sections in Fourier space that the 41 tilts from −60° to +60° sample. Right: an object constant along the tilt axis, and its weighted back-projection from those 41 tilts (computed with `celeris.tomo_reconstruct.project_volume` and `reconstruct`). The alignment's job is to make every tilt's projection consistent with this geometry."}}

## The algorithm

For each series (tilts beyond `max_tilt_deg` and those in `exclude` left out):

1. **Tilt axis from the images** (`axis_search`). The tilt nearest 0° is correlated with up to 8 tilts between 15° and
   48°, each stretched for a candidate axis, at 24 Å per pixel, on a 2° grid over the half circle refined to 0.1°. When
   the nominal axis is more than `psi_range_deg` off and clearly worse, the alignment starts from the axis found. Of
   $\psi$ and $\psi$ + 180°, the defocus gradients measured by [[tomo-preprocess]] choose the one that agrees with the
   hand.
2. **Gold or not** (`find_beads`). On the tilt nearest 0°, gold is accepted when at least 6 dark blobs of the bead
   diameter stand out (robust z above 8) and look alike (median correlation with their mean of at least 0.8).
   Otherwise the series is aligned as one without fiducials, with a warning. On the RELION 5 tutorial data
   (EMPIAR-10164) TS_01 passes this check; the *S. pombe* lamellae of EMPIAR-10988 do not.
3. **Coarse shifts.** Every tilt is binned to `apix` and band-passed, then correlated with the next 4 tilts in angle
   by the stretched, masked correlation, weighted by the square root of the shared area. A peak is a link when it
   stands at least 8 robust standard deviations above the map, or at least 5 when a triangle of links closes on it.
   The tilts are placed outwards from the tilt nearest 0° and the shifts solved by weighted least squares over every
   agreeing link; a tilt without a link is reported as *unlinked*.
4. **Seed landmarks** on the tilt nearest 0°. Beads: a Laplacian-of-Gaussian filter at the bead size, minima at least
   a diameter apart, refined against their mean image. Patches (`tracker` contours): one per cell of a grid of about
   1.5 × `n_landmarks` cells, at the cell's highest corner score (Shi and Tomasi 1994), the smaller eigenvalue of the
   structure tensor. It is high where the image varies in two directions and low along an edge, where a match would
   slide.
5. **Track** outwards on both sides. Each landmark's position is predicted from the model fitted so far and searched
   within `search_a` by normalised cross-correlation: beads against the mean bead, patches against their own latest
   patch stretched to this tilt. Matches below `min_ncc` are not observations. A patch must also match back to within
   1.5 pixels of where it started, and is given up after 2 tilts in a row without a match. Where fewer than three
   quarters of `n_landmarks` patches are still followed, new ones are seeded in the empty cells. Each followed patch is
   cut into pieces of `contour_len` tilts overlapping by `contour_overlap`, each piece a landmark of its own: in a thick
   specimen a patch is not one rigid point over a hundred degrees of tilt. Gold beads found on a grid
   (`bead_seeds_nm`) are followed too, each as one whole landmark.
6. **Bundle adjustment** of $\psi$, shifts and points, outliers dropped; then again with the per-tilt angles.
7. **Measure again** (beads): every landmark is re-measured at the model's prediction in a smaller window and the
   bundle adjusted again. A narrower search that loses most landmarks is not taken.
8. **Landmark halves** (patches): the followed patches are split at random into two halves, each adjusted alone, and
   the two solutions' shifts compared after the gauge. Their rms distance is about twice the alignment's own error
   where the landmarks determine it; above 6 Å the job warns.
9. **Quality checks**, as in the worked example. Tilts without landmarks get their coarse shift plus the correction
   of their neighbours.
10. **Projection matching** when there are too few patches (or with `patch_method` projection): each tilt's shift
    against the reprojection of the tomogram made without it, low tilts first, at 32 Å then 16 Å.
11. Optional, both off by default: a **local warp** per tilt (`warp_grid`, below) and **reprojection rounds**
    (`reproject_rounds`): each tilt's shift measured patch by patch at 16 Å against the reprojection of the tomogram
    made without it.
12. **Jumps.** The views of the $z = 0$ plane of consecutive tilts are cross-correlated; a tilt out of line with its
    two neighbours by more than 50 Å is reported.
13. **Tilts that do not follow** (`reject_tilts` auto). A tilt is left out and the series aligned again, for at most
    3 rounds, when it is unlinked in step 3, when it shows less than `reject_coverage` of the area a reference tilt
    shows (of the 5 tilts nearest 0°, the one whose field the others share most), or when its jump exceeds
    `reject_jump_a` and is the largest among it and its two neighbours. When more than `reject_max_share` of the tilts
    would be left out, the series is reported as not aligned. Each tilt left out is listed with its reason in the run
    log, the summary and the *Tilt series* page. When leaving tilts out only moves the large jumps elsewhere, the round
    with the smallest largest jump is kept.

**Local warp** (`warp_grid` 2 or 3; -1 chooses by held-out patches). Each tilt gets a smooth image displacement, a
natural cubic spline through $n \times n$ control values $c_{tj}$ over the image, solved together with the landmarks:

$$u_{mt} = \left[ A_t P_m \right]_{xy} + s_t + \sum_j w_j(u_{mt})\, c_{tj}$$

The model stays linear in $(P, s, c)$; a Gaussian prior of 15 Å on every control value keeps a smooth deformation of
the whole volume out of the warp. Reconstruct tomograms and Extract tilt stacks apply the warp. It is off by default:
on EMPIAR-10988 TS_026 and TS_027, ribosome subtomogram averages agreed equally well with and without a 2 × 2 warp.

## Engines and the referee

The route above is one **engine**. With `engine` auto the job runs several and keeps the one a **referee** scores
best; every engine's scores are in the job's summary and on the page (*Alignment engines*). A residual cannot be the
referee: each engine minimises its own residual, and a poorly determined alignment can have a small one. On the thick
lamella EMPIAR-10988 TS_027, tracked patches had a residual of about one ångström yet lay far from IMOD's alignment
(Mastronarde and Held 2017), whose subtomogram average was clearly better.

The referee uses three measures.

**(a) Feature hold-out.** Compact dense features of the alignment's own tomogram (local maxima of the 60 to 300 Å band
energy at 20 Å, inside the specimen slab, at least half a box apart) are each reconstructed in a box of 32 voxels at
10 Å from every tilt but $k$, masked by a sphere, and projected into tilt $k$:

$$\hat{I}_{nk} = \mathcal{P}_k \left( S \cdot \sum_{t \neq k} \mathcal{B}_t\, W I_t \right)$$

with $W$ the ramp filter, $\mathcal{B}_t$ back-projection into the box, $S$ the sphere and $\mathcal{P}_k$ the
projection along tilt $k$'s beam. $\hat{I}_{nk}$ is correlated with tilt $k$'s image at the feature; the score is the
mean over features and tilts in the 80 to 40 Å band. Why compact features: a tilt image is a central section in Fourier
space, and an object of thickness $D$ couples sections within about $1/(Dk)$ radians. For a lamella of 1600 Å at 40 Å
that is 1.4°, so a reconstruction of the whole slab predicts tilt $k$ from its immediate neighbours and cannot see an
error the neighbours share. A feature of 256 Å couples sections within about 9°, and its reconstruction from the other
tilts is sharp only where they agree on one 3D position.

**(b) Landmark halves** (step 8), for engines with landmarks.

**(c) Common line.** With parallel projections about one axis, every image row along the axis integrates the same
plane of the specimen in every tilt (the epipolar consistency of Aichert et al. 2015). The profile along the axis of
each aligned image, summed across it over the specimen's extent, is compared with the mean of the others in three
strips. It checks the shifts along the axis and the axis angle without a reconstruction; it cannot see shifts across
the axis.

**The tilt axis from the common line** (`axis_common_line`, series without gold). The landmarks fit the tilt-axis angle
together with the shifts; on a series whose patches are followed only over short runs of tilts, few landmarks decide it
and it can be a degree off. Before the engines run, the axis is turned in steps of 0.5° up to 4° (at most
`psi_range_deg`) either way, with the landmark alignment's shifts held, and (c) is computed at each angle; the peak is
placed by a parabola. The same score on each half of the field along the axis gives two independent peaks. When the peak
lies at least 0.4° from the landmarks' axis, inside the range, and the two halves agree within 0.5°, the patches are
aligned again with the axis held at the peak; if (c) of that new alignment peaks within 0.5° of it, every engine starts
from that axis, otherwise the landmarks' axis is kept. On a crowded nucleus lamella series without gold
(EMPIAR-11969), the landmarks' axis lay more than a degree from the common line's, and the tomogram aligned near the
common line's axis registered onto the deposited one far better than the tomogram aligned at the landmarks' axis. On a
simulated series without gold (2500 Å thick, truth known; development data) the released axis rule left the axis
0.69° off; the automatic choice placed the positions 7.9 Å (median) from the true ones and the single engines 8.5 to
15.5 Å, against 6.6 Å for AreTomo2, and at the true axis the engines came no closer than 8.8 Å, so that the axis is
not what limits them ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tomo-ctf-align-2026-12.md)).

The highest (a), scored on features none of the engines aligned by, wins; of the engines whose (a) lies within the
standard error of the best (from the features' two halves), the first in the order gold, contours, grouped, features,
bundle, sharpness, xcorr, reproject, projection, input, progressive is kept, so that an alignment is preferred to the
refinements built on it. When some engines have no (a) at all (no features left once those they aligned by are set
aside), the common line (c), which every engine has, decides in the same way. The engines:

| Engine | What it does |
|---|---|
| gold | Beads tracked against their mean image, bundle adjustment (the route above with fiducials). |
| contours | Texture patches followed from tilt to tilt, cut into pieces, bundle adjustment. |
| xcorr | The coarse alignment alone: neighbouring tilts cross-correlated after stretching, chained from 0° outwards (the idea of IMOD's cumulative correlation, Mastronarde and Held 2017); a second start for sharpness. |
| grouped | The landmarks adjusted again by a robust bundle in the manner of IMOD's tiltalign: Tukey weights, rotation, tilt offset, magnification, stretch and skew solved at nodes every few views and interpolated between them, then local alignments on a 3 × 3 grid. The grouping (15, 8 or 4 views, one value, or rigid) is chosen by (a) on every second feature. |
| features | Compact features measured in every tilt as in (a), against the reconstruction of the other tilts, and bundle-adjusted as landmarks of known depth; repeated from the new geometry (at most 4 rounds). |
| sharpness | Each tilt moved by its offset in (a), measured against the reconstruction of the other tilts with those within 8° left out, round after round while (a) on the other half of the features rises; then per-tilt angles the same way. It runs from the landmark alignment and, as a second candidate (sharpness@xcorr), from the xcorr alignment. The criterion follows the entropy-focus idea of Atkinson et al. (1997) for motion correction in MRI. |
| bundle | The landmarks adjusted with a per-tilt linear image term (magnification, skew, rotation) and a deformation smooth over the image and the accumulated dose; the regularisation is chosen from six settings by held-out landmarks. |
| reproject | contours, then rounds of patch-wise matching against whole-slab reprojections, the number of rounds chosen by (a). |
| projection | Each tilt against the reprojection of the tomogram without it. |
| input | The input series' own alignment (an imported one, or Tilt alignment polishing's particle-refined shifts and warp). |
| progressive | Projection matching after AreTomo (Zheng et al. 2022): from the coarse shifts, two passes of leave-one-out matching at 16 Å; the specimen's thickness estimated from that tomogram (or `specimen_thickness_a`); then passes outwards from 0° in which each tilt is matched against the reprojection of the already placed tilts within 20.5° of it (at most 10), back-projected into the specimen slab; passes repeat as `prog_control` says (aretomo: the first pass kept, stop under 2 pixels, a pass whose largest move grew undone; settle: until the largest move is under half a pixel, at most 10), and with `prog_reslab` the slab is measured again after the first pass. Tilt axis from the landmarks, nominal tilt angles. The slab volumes are built a few planes at a time when they do not fit in the GPU's free memory (the same result); if it still runs out of memory, the job warns that the engine was skipped. |
| classic | The single route that `fiducial_nm` and `patch_method` choose, without engines or referee. |

`engine` auto runs gold (when beads are found), contours, xcorr, grouped, features, sharpness, bundle and input, and
on a series without gold beads also progressive (`auto_progressive`); `auto_engines` narrows the list. With `engine`
progressive its alignment is the result. Progressive never runs on a series with gold beads, whichever engines are
asked for (`bead_gate`): the auto engines run instead. Whether a series has beads is decided once per job by the bead
check at `fiducial_nm` (at `bead_seeds_nm` when `fiducial_nm` is 0) on the three tilts nearest 0°: beads on two of them
make the series gold, and it stays gold when tilts are left out and it is aligned again. One blank or noisy image near
0° therefore neither hides beads nor makes them; if two of the three images are blank, very noisy or show no beads in
their field, a gold series is taken as bead-free.

**Measured on gold-free lamellae.** On the 48 FIB-milled *E. coli* lamella series of EMPIAR-11983 (Powell et al. 2025)
at 5.47 Å per pixel, each series was aligned on one fold of stripes across the tilt axis and scored by the feature
hold-out (a) on the other fold. The progressive engine aligned all 48 series, and the progressive engine and AreTomo2
1.1.3 (Zheng et al. 2022), given each lamella's thickness, had the same median, 0.0479, with no difference detected
(progressive higher on 28 of 48; Wilcoxon signed-rank p 0.28). AreTomo2 scored above auto without the progressive
engine (its contour and feature engines) on 40 of 47 series; with the progressive engine among its candidates, auto
kept it on 21 of the 96 folds and scored below AreTomo2 on 35 of 48 series (medians 0.0435 and 0.0479,
p $4 \cdot 10^{-5}$), whereas the progressive engine alone was level with it
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tilt-alignment-progressive.md)).

**Progressive as a candidate of auto, judged by the average.** On the gold-free lamellae TS_026 (44 tilts) and TS_027
(49 tilts, about 160 nm thick) of EMPIAR-10988, picks made once by template matching against EMD-3228 in the tomogram
of IMOD's deposited alignment were placed in each alignment's frame, extracted at bin 2 (6.74 Å per pixel) and refined
without symmetry from EMD-3228 (971 particles on TS_026, 964 on TS_027), under a protocol written before the runs. On
TS_026 auto kept the cross-correlation alignment refined by sharpness, and the average reached 21.57 Å with a mean
corrected FSC over 60–20 Å (band FSC) of 0.451, against 25.88 Å and 0.298–0.309 from IMOD's alignments; the progressive
engine alone gave 25.88 Å and 0.328. On TS_027 auto kept the progressive engine: 23.11 Å and 0.493, against 23.11 Å
and 0.551 for IMOD's alignment with per-view magnification and 0.529 for IMOD's rigid alignment
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tilt-alignment-progressive-vs-imod-2026-11.md)); swapping one part at a time placed the difference in the
per-tilt shifts ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tilt-alignment-thick-lamella.md)). The gold series of the RELION tutorial (TS_01, TS_03)
do not run the progressive engine. With its defaults, TomoAlign took 166.5 s on TS_026 and 149.7 s on TS_027 (one run
each on one RTX A5000 GPU).

**Speed and reproducibility of progressive.** Each tilt is matched against tilts already placed, so an error in one
match is passed on to the tilts after it. The matches' correlation peaks are broad (a standard deviation of about 6
pixels across the tilt axis and 10 along it) and tilted; their sub-pixel position is taken from a quadratic in both
directions fitted to the 3 x 3 pixels around the maximum. A parabola through the maximum's row and column instead is
biased by a fraction of a pixel and jumps when the maximum moves to another row or column; with it, a start moved by a
hundredth of a pixel changed the final shifts of a series by about an ångström, and the passes did not settle. With
the quadratic the same perturbation moves the final shifts by a small fraction of that. The slab back-projections and
reprojections run as fused GPU kernels (Triton) where the GPU supports them, and as PyTorch operations otherwise; the
kernels are several times faster and give the same alignments where progressive's passes settle. Where they do not
settle (a largest move of the last pass of more than half a pixel), the alignments of the two paths can differ by
several Å; such a last-pass move is a sign that the alignment of that series is not reproducible to better than a few
Å.

**Particles** (`picks`, a Pick in tomograms job on a tomogram of the same tilts): the referee measures (a) at half of
the particles, placed in each engine's frame, and the other half move the features and sharpness engines. On
EMPIAR-10988 TS_027 (ribosome picks, alignments refined from the same start), (a) ranked the alignments as their
subtomogram averages did when it was measured at the ribosomes, and not when it was measured at automatically found
features: the densest objects of a lamella are not its ribosomes.

A limitation of the referee: the features of the engines that align by features are left out of its scoring, but the
landmarks of gold, contours, grouped and bundle are 2D patches, not 3D positions, and are not; where the referee's
features coincide with tracked patches, those engines are scored partly on their own data.

## In the code

The corner score that seeds the patches:

{{code celeris.tomo_align.corner_score}}

The masked correlation of a pair of tilts, scored over the area they share, and the coarse link graph built from it:
`stretch_matrix` maps the later tilt onto the earlier one, and a link reads $s_j = M (s_i + \tau)$.

{{code celeris.tomo_align.masked_ncc}}

{{code celeris.tomo_align.coarse_shifts}}

The linear least squares for points and shifts at fixed angles, each landmark's three unknowns eliminated first (a
3 × 3 block each, the Schur complement), leaving a $2T \times 2T$ system for the shifts:

{{code celeris.tomo_align.solve_linear}}

The bundle adjustment around it: a golden-section search on $\psi$ in three narrowing brackets, Huber reweighting,
outliers dropped, then the per-tilt angles and the gauge.

{{code celeris.tomo_align.bundle_adjust}}

The gauge, and the landmark halves:

{{code celeris.tomo_align.regauge}}

{{code celeris.tomo_align.halves_check}}

The rule that leaves tilts out:

{{code celeris.tomo_align.reject_candidates}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `engine` | auto | auto (several engines and the referee), one engine by name (gold, contours, xcorr, grouped, features, sharpness, bundle, reproject, projection, input, progressive), or classic. |
| `auto_engines` | (empty) | With auto: the engines run and compared; empty means gold, contours, xcorr, grouped, features, sharpness, bundle and input. |
| `auto_progressive` | on | With auto: on a series without gold beads, progressive is one more candidate of the referee. |
| `bead_gate` | on | Progressive never runs on a series where the bead check finds gold (two of the three tilts nearest 0°), whether it is auto's candidate, listed in `auto_engines` or chosen as `engine`. |
| `apix` | 8.0 | Pixel size (Å) of the images the alignment works on; a 10 nm bead is then 12 pixels. A bead should be at least about 8 pixels across. |
| `fiducial_nm` | 10.0 | Gold bead diameter (nm); 0: no fiducials, texture patches are tracked. |
| `find_beads` | on | Check the 0° tilt for gold first; with none found (lamellae, cells) the series is aligned without fiducials. On EMPIAR-10988 lamellae, tracking as if they had beads placed the alignment much farther from IMOD's than tracked patches did. |
| `n_landmarks` | 60 | Landmarks seeded on the tilt nearest 0° (at most). |
| `patch_a` | 0 | Landmark patch size (Å); 0: 2.5 bead diameters, or 640 Å for texture patches. |
| `search_a` | 160 | Search radius (Å) around a landmark's predicted position. Raise it for series with large jumps. |
| `patch_method` | landmarks | Without fiducials: tracked patches (too few: projection matching instead), or projection matching. Read by the classic engine only; the automatic engine's candidates set their own. |
| `tracker` | contours | Patches: followed with a forward-backward check, seeded again where they thin out and cut into pieces (contours), or seeded once on the 0° tilt and followed to the ends (seeded). Read by the classic engine without fiducials and by projection matching's tilt-axis landmarks (engine projection, or the automatic engine's projection candidate, with `fit_psi`); the automatic engine's classic candidate always uses contours. |
| `contour_len` | 16 | Tilts per landmark piece; 0: a followed patch is one landmark. |
| `contour_overlap` | 4 | Tilts shared by consecutive pieces of one patch. |
| `bead_seeds_nm` | 10.0 | Contours: gold beads of this diameter found on the 0° tilt are followed too, each as one landmark; 0: patches only. |
| `reproject_rounds` | 0 | Rounds of patch-wise matching against reprojections after the landmarks. Read where `tracker` is; the automatic engine's classic candidate uses none. |
| `warp_grid` | 0 | Local warp per tilt: 2 or 3 (grid size), -1 (chosen by held-out patches), 0 (none). |
| `thickness_a` | 3000 | Projection matching: the thickness (Å) of the volume reprojected. |
| `specimen_thickness_a` | 0 | Progressive engine: the specimen's thickness (Å); 0: estimated from a 16 Å tomogram. |
| `prog_control` | aretomo | Progressive engine: aretomo (AreTomo2's pass control, peaks searched over the whole image) or settle (passes until the largest move is under half a pixel, peaks within 200 Å). |
| `prog_reslab` | on | Progressive engine: measure the slab's centre and thickness again after the first pass. |
| `landmark_angles` | off | Projection matching: also fit each tilt's axis and tilt angle from patches tracked from the matched shifts. |
| `fit_psi` | on | Solve the tilt-axis angle; off keeps the nominal one. |
| `axis_search` | on | Look for the tilt axis in the images over the half circle (movies stored turned or mirrored against the .mdoc). |
| `axis_common_line` | on | Without gold (with `fit_psi`): check the landmarks' tilt axis against the common line of the aligned images and start every engine from the common line's axis when it lies at least 0.4° away, both halves of the field agree on it within 0.5° and the alignment at the new axis puts it there again. |
| `psi_range_deg` | 5.0 | How far around the nominal axis it is refined. |
| `axis_consensus` | off | Treat the tilt axis as the microscope's, one per session: series whose own axis stayed at the nominal, or lies far from the median of the fitted ones, are aligned again from that median. |
| `min_ncc` | 0.25 | Weakest match counted as an observation. |
| `min_ncc_retry` | 0 | Above 0: patch tracking that leaves too few landmarks is tried once more with matches down to this value before projection matching. |
| `min_fraction` | 0.5 | Gold beads and the seeded tracker: landmarks seen in fewer than this share of the tilts (and in fewer than 3) are dropped. |
| `retrack` | off | Tilts whose beads or patches the trackers lose because the coarse shift is off by more than `search_a` are tracked again in wider windows, and engine auto keeps a gold alignment with at least 4 beads and at least 3 bead observations on every tilt, whatever the referee scores. |
| `exclude` | (none) | Tilts left out, as "TS_01:39" (series:ZValue) or a ZValue for every series. |
| `max_tilt_deg` | 0 | Tilts beyond this angle left out (0: none). |
| `exclude_series` | (none) | Whole series left out, by name or pattern (`TS_046`, `NAV_*`); they are passed on as not aligned. |
| `reject_tilts` | auto | Leave out tilts that do not follow the series (step 13); off keeps every tilt and only warns. |
| `reject_jump_a` | 150 | A tilt further out of line with its neighbours (Å) is left out. Good series stay well below it. |
| `reject_coverage` | 0.5 | A tilt showing less than this share of the reference tilt's area is left out. |
| `reject_max_share` | 0.5 | More tilts than this share to leave out: the series is not aligned. |
| `gpus` | auto | auto: one free GPU; "all", "any:n" or a list share the series among GPUs, one series at a time on each. |

## Reading the results

- **Residual** (`resid_mean_a`): the mean distance between where the model puts the landmarks and where they were
  found. With gold, 2 to 4 Å at 8 Å pixels is good. It means something only with enough observations per unknown.
  A series aligned without landmarks (projection matching, an input alignment) has no residual: its page shows the
  held-out correlation (`held_out_cc`: each tilt against the reprojection of the others) and the figure the last
  pass's shift update per tilt (`last_move_a`), which says how far the passes had settled and nothing of the fit.
- **Against an independent alignment.** On the gold series TS_01 of EMPIAR-10164, the per-tilt shifts were 1.6 Å rms
  from those of RELION's alignment of the tutorial (IMOD fiducials) after the gauge, and the tilt axes were 85.12° and
  85.26° ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/sta-public-2026-12.md)). Without gold, tracked patches came closer to an independent alignment
  than projection matching did (EMPIAR-10988 TS_026 against IMOD's patch alignment; EMPIAR-10164 TS_01 and TS_03
  against IMOD's fiducial alignment, with the beads treated as texture).
- **The alignment figure**: shifts per tilt (coarse and final), residual per tilt and the landmarks' 3D positions. A
  smooth shift curve with a few hundred Å of travel is normal; a tilt with a residual far above the others, or listed
  as jumping, is a candidate for `exclude`.
- **Alignment engines**: each engine's (a), (b) and (c), and which was kept.
- **Warnings** to act on: "no gold beads found" (expected on lamellae); tilts with fewer than 3 landmarks (their
  shifts are poorly measured; tilts with none get their neighbours' correction); landmark halves more than 6 Å apart (the alignment is poorly determined); "the nominal
  tilt axis is far from the one the images show" (check the movies' orientation against the .mdoc).
- The alignment shows best downstream: in the half tomograms' correlation ([[tomoreconstruct]]) and in the
  subtomogram resolution, where [[tomoctfrefine]] (Tilt alignment polishing) corrects what is left per tilt from the
  particles.

## Pitfalls

- **Trusting a small residual.** On EMPIAR-10988 TS_027 tracked patches fitted to about one ångström, yet the landmark
  halves lay several Å apart and the ribosome average from IMOD's alignment had the higher half-set agreement. Read the
  landmark halves and, for thick specimens, give the job particle picks (`picks`) so that the referee scores the
  alignment where it matters.
- **Choosing an engine for gold-free series.** auto compares engines on features of the tomogram itself; on thin
  specimens it ranks alignments reliably, on thick lamellae only with picks. On the lamellae of EMPIAR-11983 AreTomo2
  scored above auto's engines without progressive on 40 of 47 series; progressive, a candidate of auto on gold-free
  series (`auto_progressive`), had no difference detected from AreTomo2 (higher on 28 of 48, p 0.28), while auto with
  it among its candidates stayed below AreTomo2 on 35 of 48 series (above, *Measured on gold-free lamellae*). With `auto_progressive` off, or on thick
  lamellae in general, compare alignments through the subtomogram average or the half tomograms' correlation.
- **Large stage jumps.** A series whose stage moved by kÅ between tilts can put tilts on wrong correlation peaks.
  `reject_tilts` auto leaves out what does not follow; raise `search_a` when many landmarks are lost.
- **A turned or mirrored camera frame.** `axis_search` finds the axis in the images; when the job warns that the
  nominal axis is far off, check the movies' orientation rather than the alignment.
- **Refinement from the particles is a later step.** M's multi-particle refinement (Tegunov et al. 2021) and RELION 5's
  frame alignment correspond here to [[tomoctfrefine]] (Tilt alignment polishing), run after subtomogram averaging.

## References

{{refs burt2024 powell2025 mastronarde_held2017 padfield2012 shi_tomasi1994 aichert2015 atkinson1997 zheng2022 tegunov2021}}
