# Reconstruct tomograms: weighted back-projection

## In plain words

To see a piece of a cell in 3D, the microscope takes pictures of the same spot while the sample is tilted step by
step. From these pictures a 3D image is computed, a **tomogram**. It works like a CT scan in a hospital, with one
difference: the sample cannot be turned all the way round. At high tilt the ice becomes too thick for the beam, so the
pictures usually stop at about 60° to each side.

The directions that were never seen leave a gap in the data. Because of it, round things look stretched along the
beam, and flat membranes lying across the beam fade or disappear. The membranes are there in the cell; the microscope
could not see them. Keep this in mind when you look at any tomogram.

{{demo wedge "A drawn piece of a cell, 2D and without noise, cut open so that the beam comes from above: a vesicle with particles, a flat membrane lying across the beam at the bottom, and upright ones at the sides. Middle: the directions and detail sizes that the tilted pictures measure, blue where there is data. Right: the tomogram computed from them."}}

Three things to try:

1. **Look at the flat membrane at ±60°.** It is almost gone, while the upright ones are sharp. The top and the bottom
   of the vesicle are open for the same reason.
2. **Tilt up to 90°.** The gap closes and everything comes back. Real samples do not allow this.
3. **Take larger steps between the tilts.** The lines in the middle picture move apart, first at the rim, and streaks
   appear: fine detail needs many tilts.

## What the job does

*Reconstruct tomograms* (TomoReconstruct) computes a 3D tomogram of each aligned tilt series by weighted
back-projection (Radermacher 1988), and even and odd half tomograms from the even and odd frame sums. The tomograms are
for looking at, segmenting and picking; subtomogram averages are not cut from them but computed from the tilt images
directly ([[tomoextract]], [[tomorefine]]). Optionally each tilt is phase-flipped or deconvolved for contrast at the
local defocus of the tilted specimen. TomoReconstruct is marked experimental in the dashboard.

## The problem

Each tilt image is a projection of the specimen along one beam direction. By the central slice theorem
([[projection]]) its 2D spectrum is one central plane of the specimen's 3D spectrum, perpendicular to that direction.
A tilt series fills a fan of planes that all contain the tilt axis. Putting the images back along their beams
(**simple back-projection**) adds those planes, but they overlap near the axis and spread apart further out: low
frequencies are counted many times, high ones few, and the tomogram comes out blurred. And the planes never reach
beyond the highest tilt: the unsampled region of Fourier space is the **missing wedge**, which stretches every object
along the beam and erases surfaces that lie parallel to the specimen plane. The job has to undo the uneven counting
without amplifying noise, and the reader has to know what the missing wedge does to the result.

## The idea in simple terms

Imagine reconstructing a city from its shadows: one photograph of its shadow for each position of the sun across the
sky. Smearing each shadow back across the ground along the sun's direction and adding them up gives a rough map, but
broad shapes are reinforced by every shadow and fine detail only by a few, so the map is blurred. Weighted
back-projection sharpens each shadow before smearing it back, boosting fine detail by exactly as much as it is
under-counted. That boost also boosts the noise; a gentler boost (the SIRT-like filter below) gives a smoother, more
contrasted tomogram at the cost of fine detail. And because the sun never stands below the horizon, shapes that only a
low sun would reveal stay unseen: that is the missing wedge.

## The model

The geometry is RELION 5's ([[tomoalign]]): a voxel at $X$ (Å from the tomogram's centre, raised by `z_offset_a` in
$z$) is seen in tilt $t$ at

$$x_t(X) = \left[ A_t X \right]_{xy} + s_t \qquad A_t = R_z(\psi_t)\, R_y(\theta_t)\, R_x(0)$$

and the tomogram is the mean over the $T$ tilts of the filtered tilt images $\tilde{I}_t$ sampled there (bilinear):

$$V(X) = \frac{1}{T} \sum_t \tilde{I}_t(x_t(X))$$

**The ramp.** The planes' density in Fourier space falls as $1/|k_\perp|$, with $k_\perp$ the frequency perpendicular
to the tilt axis, so each tilt's spectrum is multiplied by a ramp in $|k_\perp|$, floored at the frequency spacing of
the slab so that the lowest frequencies are not lost:

$$w(k) = D\, \max\left(|k_\perp|,\ \frac{1}{D}\right) \qquad k_\perp = k_x \cos\psi_t + k_y \sin\psi_t$$

with $D$ the slab thickness (`thickness_a`, Å) and $k$ in Å⁻¹. A cosine roll-off from 0.8 to 1 times the highest
frequency kept (Nyquist of the voxel, or `lowpass_a`) follows. Each tilt is first Fourier-binned to about the voxel
size (exact downsampling, each axis's own pixel size kept) and its edges tapered, so that the ramp does not ring at the
border.

**The SIRT-like filter** (`weighting` sirt_like; Zeng 2012). The iterative method SIRT updates
$x \leftarrow x + \alpha_L A^T (p - A x)$ from $x = 0$, with $A$ the projection, $A^T$ the back-projection and $p$ the
tilt images. Where $A^T A$ is a convolution with the transfer $c / |k|$, the sum of $n$ iterations is one
back-projection of the tilts filtered by

$$H_n(k) = |k| \left[ 1 - \left( 1 - \frac{\alpha}{|k|} \right)^n \right] \qquad \alpha = c\, \alpha_L$$

with $n$ = `sirt_iterations`. Below about $n \alpha$ the filter equals the ramp: those frequencies have converged.
Above it, it tends to the constant $n \alpha$, so finer detail is weighted by $n \alpha / |k|$ of the ramp. The step
follows the usual SIRT normalisation (each ray's residual divided by its path length through the slab,
$D / \cos\theta_t$, each voxel's update by the number of tilts):

$$\alpha_t = \min\left(\frac{\cos\theta_t}{\Theta D},\ \frac{1}{D}\right)$$

with $\Theta$ the tilt range in radians (the number of tilts times the step). $|k_\perp|$ is floored at $1/D$ as for
the ramp. With a missing wedge $A^T A$ is not a convolution, and the filter matches SIRT only approximately. On a
simulated tomogram tilted from -60° to +60° in 3° steps, the one-pass filter's transfer relative to SIRT's varied by a
factor of 1.15 to 1.33 across bands from 400 to 25 Å for 2 to 20 iterations, against 1.26 to 1.91 for the ramp.

**Compared with deposited tomograms.** Eleven public tilt series from the CryoET Data Portal (lamellae, plunge-frozen
cells, a lysate and unroofed membranes; K2, K3, Falcon 4 and Falcon 4i detectors) were reconstructed at 10 Å from the
same tilt images under the deposited alignment (`scripts/tomo_recon_weighting.py`). With the ramp, the share of the
600-25 Å power that lies in 600-200 Å was 0.002 to 0.050, against 0.008 to 0.090 in the deposited tomograms (1.8 to 12
times less), and the median ribosome contrast-to-noise at the annotated particles was 1.2 to 4.0 times lower. The same
reconstructions under TomoAlign's alignment gave shares within 10 % and contrast-to-noise within 0.02 of these. A ramp
floored at 1 / 500 Å, on the three series where it was tried, raised the share from 0.0020-0.0032 to 0.0056-0.0078,
still 3.1 to 4.6 times below the deposited tomograms, and a CTF phase flip left it unchanged: the difference is the
ramp itself. Of the SIRT-like iteration counts tried (10, 30 and 100 on eight series; 5, 10 and 20 on three), the
closest to the deposited tomogram was the same by both measures on each series: 20 on three series, 30 on three and
100 on five. On five of them (the three where 20 was the largest count tried, and two at 100) the deposited values lay
between that count and the ramp, so more iterations would come closer.

**Picking on the two weightings.** Twelve public series with annotated ribosomes were reconstructed at 10 Å from the
deposited alignment with the ramp and with the SIRT-like filter, and picked by template matching (EMD-3228, or
EMD-11650 for the two bacterial series), the pretrained picker and blob picking; picks within 140 Å of an annotation
counted, one to one, and the F1 score is the best over the score threshold (`scripts/tomo_pick_weighting.py`). With 30
iterations the score changed from the ramp's by -0.007 to +0.105 for template matching (higher on 10 of 12 series),
-0.037 to +0.072 for the pretrained picker (9 of 12) and +0.034 to +0.240 for blob picking (12 of 12). The five lower
values lie within one binomial standard deviation of an F1 score over 72 to 451 annotations. Reconstruction and template matching
took the same time with either filter. The SIRT-like filter with 30 iterations is therefore the default. TomoExtract
cuts particles from the tilt images, so the filter does not change averages made from its stacks; TomoCropSubvolumes
cuts its cubes from the tomograms, which keep the filter (not measured for subtomogram averaging).

**Dose weighting between tilts.** Tilt $t$ was recorded after a pre-exposure $N_t$ (e/Å²); radiation damage has taken
its high-frequency signal. When the tilts carry their pre-exposures and these differ, each tilt's spectrum is
weighted by

$$q_t(k) = \frac{\exp(-N_t / 2N_e(k))}{\frac{1}{T} \sum_{t'} \exp(-N_{t'} / 2N_e(k))}$$

with $N_e(k)$ the critical exposure of Grant and Grigorieff (2015) ([[tomo-preprocess]]), scaled for the voltage as
in [[tomoextract]]. The weights average 1 over
the tilts at every frequency: the tomogram's overall spectrum stays as it was, but late tilts count less where they
have little signal left.

**CTF at the local defocus** (`ctf` flip or deconv). In a tilted image the specimen plane is closer to the lens on one
side of the tilt axis than on the other, so the defocus changes linearly across the image (Xiong et al. 2009;
[[tomoctfrefine]] has a figure). The specimen plane seen at image position $p$ (from the image centre, where the CTF was
fitted) lies at height $z(p) = A_{2,xy} A_{xy,xy}^{-1} p$, and in RELION's convention its defocus is
$\Delta f_0 + h\, z(p)$, with $h$ the hand. The image is filtered at a few defocus nodes spaced so that the CTF phase
changes by at most $\pi/4$ between neighbours at the highest frequency kept,

$$\Delta(\Delta f) = \frac{1}{4 \lambda k_{max}^2}$$

($\lambda$ the electron wavelength), and the filtered images are blended pixel by pixel with hat-function weights of
each pixel's own defocus. Flip multiplies by $\mathrm{sign}(c)$, with $c$ the CTF ([[ctf]]). Deconv multiplies by
the Wiener-type filter of Tegunov and Cramer (2019), as also used by Liu et al. (2022):

$$\frac{c}{c^2 + 1/\mathrm{SNR}(k)} \qquad \mathrm{SNR}(k) = 10^{3s}\, e^{-100 f x / a} \left(1 - \cos(\pi \min(1, x/0.02))\right)$$

with $x$ the frequency as a fraction of Nyquist, $a$ the voxel size (Å), $s$ = `deconv_strength` and
$f$ = `deconv_falloff`.

**The missing wedge.** A series from $-\theta_{max}$ to $+\theta_{max}$ leaves a double wedge of half-angle
$90° - \theta_{max}$ around the beam axis unsampled. Its effect on a small round object is an elongation along $z$ by
the factor (Radermacher 1988)

$$e = \sqrt{\frac{\theta_{max} + \sin\theta_{max} \cos\theta_{max}}{\theta_{max} - \sin\theta_{max} \cos\theta_{max}}}$$

($\theta_{max}$ in radians), and surfaces parallel to the specimen plane, whose spectra lie along $k_z$, vanish.
[[tomodewedge]] fills the wedge with a learned prior; this job does not.

## A worked example

A tilt series from -60° to +60° in 3° steps (41 tilts), a 3000 Å slab at 10 Å voxels.

- **Missing wedge.** $\theta_{max}$ = 60° leaves a wedge of half-angle 30°, a third of every plane through the tilt
  axis (Figure 1, centre left). The elongation factor is $e$ = 1.55: a 100 Å particle looks 155 Å tall. In Figure 1
  the particles are stretched along $z$ (3), and the top and bottom of the vesicle (1) and the flat sheet (2) are lost.
- **The ramp.** Towards the voxel's Nyquist frequency, 1/20 Å⁻¹, the ramp alone would reach $3000 / 20$ = 150 times
  its value at the floor $1/D$: fine detail is boosted over a hundredfold against the coarsest, and so is its noise.
  The cosine roll-off from 25 Å then brings every weighting to zero at 20 Å (Figure 2); the ramp peaks at about 120
  near 25 Å.
- **The SIRT-like filter.** $\Theta$ = 41 × 3° = 2.15 rad gives $\alpha$ = 1 / (2.15 × 3000 Å) = 1 / 6,440 Å⁻¹ for the
  untilted image. With 10 iterations the filter follows the ramp down to about $1/(n\alpha)$ = 644 Å and levels off
  at $n \alpha D$ = 4.7 above that frequency: at 25 Å, before the roll-off, it weights detail at 4.7 / 120, about 4 % of
  the ramp. At tilt $\theta$ the step is smaller by the factor $\cos\theta$, so a tilted image's filter levels off lower. The
  tomogram has more contrast at the scale of whole particles and much less fine-grained noise (Figure 3).

{{figure tomo-missing-wedge "Left: the beam directions of a single-axis tilt series at five tilts, seen along the tilt axis, and the central sections in Fourier space that 41 tilts from −60° to +60° sample, with the missing wedge. Right: an object constant along the tilt axis (a vesicle, two 100 Å particles and a sheet parallel to the specimen plane) and its weighted back-projection at 10 Å voxels, without noise: (1) the vesicle's top and bottom and (2) the sheet are lost, (3) the particles are elongated along z. Computed with `celeris.tomo_reconstruct.project_volume` and `reconstruct`."}}

{{figure tomo-wbp-filters "The weight applied to the untilted image's spectrum across the tilt axis at 10 Å voxels: none (simple back-projection), the ramp of weighted back-projection floored at 1 / thickness, and the SIRT-like filter for 10 and 3 iterations, each times the cosine roll-off from 25 Å to Nyquist (20 Å), at TomoReconstruct's default thickness of 3000 Å and 41 tilts from −60° to +60°. For a tilted image the SIRT-like step $\alpha$ is smaller by the factor $\cos\theta$. Computed with `celeris.tomo_reconstruct.sirt_like_filter`, `sirt_alpha` and `filter_tilt`'s roll-off."}}

{{figure tomo-wbp-slices "The object of Figure 1, its tilt series with Gaussian noise added, reconstructed at 10 Å voxels with `weighting` none, ramp and sirt_like (10 iterations). Each slice is scaled from its median to its 99.5th percentile."}}

## Which tilt series it takes

The `tilts` input takes any job that holds a tilt series: TomoAlign, a TomoImport or TomoMotionCtf whose series carry
an alignment (a RELION 5 import), and the corrected series that [[tomoctfrefine]] (TomoCtfRefine, TomoPolish) writes
from a subtomogram refinement. A corrected series keeps its values in the same columns and files as any other, so the
reconstruction is the same and uses all of them:

- the per-tilt shifts $s_t$ (the image warp's mean included) and, where fitted, the tilt rotations in $A_t$;
- the image warp $d_t$ of each tilt, which moves the sampling point, $x_t(X) = [A_t X]_{xy} + s_t + d_t([A_t X]_{xy}
  + s_t)$: the same displacement that [[tomoextract]] adds to each particle's position in that tilt;
- the refined defocus and astigmatism, with the extraction's hand, for `ctf` flip or deconv;
- the tilts the series leaves out, and tilt images summed again by frame-motion correction.

A tomogram made from such a series therefore has the geometry and CTF that an extraction from the same series uses,
and picks made in it are cut at matching positions. Per-tilt amplitude scales and B-factors (`ctf_scale`,
`ctf_bfactor`) weight particles in subtomogram averaging and are not applied to a tomogram; per-particle motion moves
particles, not tilt images, and is not in it either. The job's log and its summary (`tilt_corrections`) list the
corrections the series records (its own and those of the corrections it descends from) and which were applied. On a simulated series with shifts 30 Å rms off in the base alignment and a 2 × 2 warp per tilt (40 Å control
values), the correlation of the 25 Å low-passed tomogram with the phantom was 0.65 from the base series, 0.82 from the
corrected shifts alone and 0.86 from the corrected shifts and warp.

## The algorithm

For each aligned series (series in `exclude_series` and those the alignment could not align are passed on without a
tomogram):

1. With `erase_gold` auto (where [[tomoalign]]'s gold check passes) or on: find the gold beads in 3D and fill their
   disks in every tilt (below).
2. Set the tomogram's shape: `thickness_a` / `apix` voxels in $z$, the tilt images' field of view (or `size_a`) in
   $x$ and $y$.
3. Per tilt: read the image, taper its edges, Fourier-bin it to the voxel size, multiply by the ramp (or the
   SIRT-like filter), the roll-off, the dose weight (whenever the tilts' pre-exposures differ) and, with `ctf` flip or
   deconv, the local-defocus CTF filter; transform back.
4. Back-project on the GPU slab by slab in $z$: every voxel projected into every filtered tilt, sampled (zero outside
   the image), summed and divided by the number of tilts. A tilt's image warp from [[tomoalign]] or
   [[tomoctfrefine]], when there is one, moves the sampling point.
5. With `halves`: the same from the even and the odd frame sums (`half_split` frames), or from the even and odd tilts
   in angle order (`half_split` tilts, for series without frames).
6. Correlate the half tomograms between 60 and 20 Å in the central 70 % of the volume (`half_cc_20_60`).
7. Write the tomograms (`dtype`) and a RELION 5 `relion/tilt_series.star` that also holds the tomogram columns.

**Gold erasure.** A colloidal gold bead scatters far more than the specimen; back-projected, its dark disk leaves
streaks along every tilt's beam. A bead is a sphere, so it is the same dark, round disk in every tilt, at the
projection of one 3D point; texture, ice and lamella edges are not. Candidates are minima of a band-pass of each tilt
(Gaussians of 0.25 and 0.75 bead diameters); along each candidate's line of sight, the depth is found whose projections
meet candidates in the most other tilts. A 3D blob is gold when it is dark in the tilts it is seen in, round, of
half-depth radius 0.25 to 0.6 bead diameters, and takes away at least 10 % of the beam,

$$c = \frac{\ell - m}{\bar I + \ell}$$

with $m$ the mean within 0.2 diameters of its centre, $\ell$ the median of the ring 0.8 to 1.2 diameters out and
$\bar I$ the tilt's mean intensity. For the 10 nm gold of EMPIAR-10164, $c$ is 0.28 to 0.66; a protein of that size
takes a few percent. A series with fewer than three such blobs has none. Each disk is filled with noise of the power
spectrum of the ring around it, seeded by the tilt and image kind, so that every job erasing the same file gets the
same pixels and the even and odd images independent noise. The recorded tilts are kept; the marks go with the tilt
series, and [[tomoextract]] can erase the same pixels.

## In the code

One tilt's weighting: `kp` is the frequency across the axis, `w` the ramp or SIRT-like filter, then the roll-off and,
at the end, the local-defocus branch (`nodes`, the hat weights `b`).

{{code celeris.tomo_reconstruct.filter_tilt}}

The SIRT-like filter and its step from the slab thickness and the tilt range:

{{code celeris.tomo_reconstruct.sirt_like_filter}}

{{code celeris.tomo_reconstruct.sirt_alpha}}

The defocus gradient of a tilted plane, from the tilt matrix and the hand, and the dose weights, normalised to mean 1
at every frequency:

{{code celeris.tomo_reconstruct.defocus_slope}}

{{code celeris.tomo_reconstruct.dose_filter}}

The back-projection itself: each slab of voxels projected into each tilt, sampled and summed.

{{code celeris.tomo_reconstruct.backproject}}

The gold test of a 3D blob:

{{code celeris.goldmask.is_gold}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `apix` | 10.0 | Voxel size (Å). Tomograms for looking and picking are binned; memory grows as the cube of 1 / voxel. |
| `thickness_a` | 3000 | Slab thickness (Å), centred on the alignment's centre (the landmarks' mean height). Thicker than the ice wastes memory; thinner cuts the specimen off. Also the ramp's floor $1/D$. |
| `size_a` | (empty) | Extent (Å) in $x$ and $y$; empty: the tilt images' field of view. |
| `field` | axis | With `size_a` empty: axis lays the tilt images' extents out in the tomogram's frame, in which the tilt axis runs along $y$ (width and height are swapped when the axis lies nearer the images' $x$); image takes the images' $x$ and $y$ as they are. |
| `z_offset_a` | 0 | Moves the slab's centre in $z$ (Å). |
| `halves` | on | Also the even and odd half tomograms, for denoising and a quality check. |
| `half_split` | frames | frames: halves from the even and odd frame sums; tilts: from the even and odd tilts in angle order. Tilt halves have the same missing wedge but share signal only at low resolution, roughly below 1 / (thickness × twice the tilt step); beyond it they hold different planes, not one signal with independent noise. |
| `ctf` | none | none, flip (phase flip at each tilt's local defocus) or deconv (Wiener-type deconvolution, more contrast for looking and picking). Particles are not averaged from these tomograms, so this changes what is seen and what [[tomopick]] matches against. |
| `deconv_strength` | 1.0 | Deconv: the low-resolution SNR assumed, $10^{3s}$. Higher: more low-resolution contrast. |
| `deconv_falloff` | 1.0 | Deconv: how fast the assumed SNR falls with resolution. Higher: smoother. |
| `lowpass_a` | 0 | An extra low-pass (Å) on top of the roll-off to Nyquist; 0: none. |
| `weighting` | sirt_like | sirt_like (the filter of `sirt_iterations` SIRT iterations: more contrast, less noise), ramp (weighted back-projection) or none (simple back-projection). On 12 public series with annotated ribosomes, the best F1 of template matching, the pretrained picker and blob picking was higher with sirt_like (30 iterations) than with the ramp on 31 of 36 series and pickers, the other 5 lower by at most 0.037 (below). |
| `sirt_iterations` | 30 | sirt_like: the iterations the filter stands for; more come closer to the ramp. 30 is the middle of the range the deposited tomograms of the same series matched (20 to 100). |
| `dtype` | float16 | Tomograms on disk: float16 (half the space) or float32. |
| `exclude_series` | (none) | Whole series left out, by name or pattern (`TS_046`, `NAV_*`); passed on as not aligned. |
| `gpus` | auto | auto: one free GPU; "all", "any:n" or a list share the series among GPUs, one series at a time on each. |
| `erase_gold` | off | Gold beads erased before back-projection: off, auto (where the alignment's gold check passes) or on. |
| `gold_nm` | 10.0 | Gold bead diameter (nm). |

`erase_gold` is off by default because no gain was measured downstream. On three series of EMPIAR-10164, template
matching scored RELION's particles the same with and without erasure (median ratio 0.997 to 1.000) and picked nothing
within a bead diameter of a bead either way, and the job took 1.8 times as long with half tomograms.

## Reading the results

- **The tomogram figure** shows central slices. Dense matter is dark in a tomogram of untreated micrographs
  ([[tomopick]]'s `invert` assumes so). Objects look elongated along $z$: that is the missing wedge, not a fault.
- **`half_cc_20_60`**: the correlation of the even and odd half tomograms between 60 and 20 Å. Shot noise is
  independent between them, so it measures the signal at those scales. Use it to compare alignments or settings of
  the same series; its absolute value depends on the specimen and the ice. On EMPIAR-10164 TS_01 at 10 Å voxels, the
  dose weighting raised the half tomograms' correlation between 25 and 20 Å from 0.125 to 0.145.
- **Gold** (summary `gold`: series erased, beads, disks; the *gold* switch of the *Tilt series* view draws the disks).
  On the five tutorial series of EMPIAR-10164, the 180 beads [[tomoalign]] tracked were marked in 99.9 % of their 7,290
  positions; on the gold-free lamellae of EMPIAR-10988 and EMPIAR-11983 nothing was marked. `half_cc_20_60` is lower
  on erased half tomograms (0.256 against 0.357 on three EMPIAR-10164 series), because the beads and their streaks are
  the same in both halves and the noise filling the disks is not: compare it only between jobs with the same
  `erase_gold`.
- **Local defocus.** On one simulated 60° tilt 768 Å wide, filtering at each strip's defocus raised the correlation
  with the truth beyond 8 Å from 0.74 to 0.86 (0.40 with the wrong hand). On EMPIAR-10164 TS_01 at 5 and 10 Å voxels
  the gain is under 0.002: its high tilts carry little high-resolution signal. It matters for fine-voxel tomograms of
  thin specimens.

## Pitfalls

- **A slab off centre or too thick.** A side view with an empty band at one end means the slab is too thick or off
  centre: change `thickness_a` or `z_offset_a`.
- **Streaks from the edges** come from tilts whose field of view ends inside the volume; they are worst at the corners
  of the tomogram and are not a reconstruction error.
- **Comparing half-tomogram correlations across settings** that change the halves (`erase_gold`, `half_split`) is
  meaningless: compare like with like.
- **Expecting a better average from a better-looking tomogram.** `weighting`, `ctf` and `erase_gold` change the
  tomogram, not the subtomogram averages, which [[tomoextract]] computes from the tilt images.
- **Thresholds that depend on the weighting.** Template-matching scores differ between ramp and sirt_like tomograms;
  [[tomopick]]'s automatic cut-off on a sirt_like tomogram therefore comes from a search on a phase-randomised copy.

## References

{{refs radermacher1988 zeng2012 grant_grigorieff2015 xiong2009 tegunov_cramer2019 liu2022 burt2024}}
