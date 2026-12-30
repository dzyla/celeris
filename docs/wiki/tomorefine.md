# Subtomogram reconstruction and refinement on tilt stacks

## In plain words

A protein inside a cell is photographed some 30 to 40 times while the sample is tilted. Every photograph is very
noisy, and some directions are never seen. One copy of the protein alone gives a poor picture, but there are often
thousands of copies, each lying in a different way.

This step finds out exactly how each copy is turned and where it sits, and combines all photographs of all copies into
one map. The better the map, the better the copies can be lined up, so the two steps are repeated in turn. As with
single particles ([[refine3d]]), two halves of the data are kept apart, and the detail on which both agree is the
detail you can trust.

## The problem

Two jobs work on the 2D tilt stacks that [[tomoextract]] cuts. *Reconstruct subtomograms* (TomoReconstructParticle)
builds the two gold-standard half maps at the particles' current poses: every tilt image of every particle is inserted
into the 3D spectrum with its CTF and dose weight. *Subtomogram refinement* (TomoRefine3D) refines each particle's 3D
orientation and position against those maps, scoring all its tilt images together, and rebuilds the maps every
iteration. This is subtomogram averaging in the form of RELION 4 and 5 (Zivanov et al. 2022; Burt et al. 2024): a
particle is a set of 2D images with one shared 3D pose, not a 3D subvolume. Both jobs are marked experimental in the
dashboard.

A particle in a tomogram is seen in 30 to 40 tilt images, each a projection along a different direction, each with its
own CTF (the defocus at the particle's depth), its own amount of radiation damage and its own small alignment error.
No single image shows the particle clearly, and the tilts never cover the missing wedge, so one particle on its own
gives an elongated, noisy and incomplete view. Averaging thousands of copies in different orientations fills in what
each one lacks, but only if each copy's orientation and position are known to a fraction of the target resolution.
The quantities estimated are each particle's pose and the two half maps.

## The idea in simple terms

Each particle has measured its own slices of Fourier space: one plane per tilt, all sharing the tilt axis, with an
empty wedge in between. A particle lying in another orientation has measured other slices. Turned into a common frame,
the particles' slices together fill Fourier space, and the average is complete even though no particle is (Figure 1).
Refinement alternates two steps: with the current map, find for each particle the orientation and position whose
projections best match all its tilt images at once; with the new poses, insert every image again and rebuild the map.
Two halves of the data are kept apart throughout, so that the resolution measured by their agreement is honest
([[fsc]]).

The picture leaves out the noise and the CTF; the model below weights every image by how much signal it carries.

## The model

**Geometry.** Particle $p$ has a subtomogram matrix $M_s$ (from picking: the template's rotation, or a sphere's normal
frame), a particle matrix $M_p$ (what refinement changes) and an origin $o$ (Å, subtomogram frame, RELION's
rlnOrigin). Its image in tilt $t$ (tilt matrix $A_t$, [[tomoalign]]) is a projection of the map at the composite
orientation, shifted:

$$C_{pt} = A_t\, M_s\, M_p \qquad \tau_{pt} = -\left[ A_t M_s o \right]_{xy} + \delta_{pt}$$

The image frequency $k$ samples the map's spectrum at $C^T k$ ([[projection]]). The particle sits at $X - M_s o$, with
$X$ its picked position; $\delta_{pt}$ is the image's own shift from local motion (zero unless `local_radius_a` is on).

**Premultiplied images.** With $w_{pt}(k)$ the CTF at the particle's depth times the dose weight and the tilt's scale,
an extracted image is

$$x = w^2\, e_\tau P + w\, n$$

with $P$ the projection, $e_\tau$ the phase ramp of the shift and $n$ noise of power $\sigma^2(k)$ per shell. Hence:

- **Reconstruction**, each half on its own: the image, shifted back, is added to a numerator grid at $C$ and $w^2$ to a
  weight grid; the map is numerator / (weight + regulariser) voxel by voxel, as [[reconstruct]] does for single
  particles. The weight grid is where the missing wedges show: a frequency no particle measured has weight 0.
- **Score** of a pose, summed over the particle's tilts and frequencies:

$$L = \sum_t \sum_k \frac{\mathrm{Re}\left(\bar{x}\, e_\tau P\right) - \frac{1}{2} w^2 |P|^2}{\sigma^2(k)}$$

  This is the Gaussian $-|x - w^2 e_\tau P|^2 / (2 w^2 \sigma^2)$ up to a constant, so a high tilt or a CTF zero, whose
  $w$ is small, weighs little in both the score and the map.
- **Noise**: $\sigma^2(k) = \sum |x - w^2 e_\tau P|^2 / \sum w^2$ per shell at the best poses (at the start
  $\sum |x|^2 / \sum w^2$, the images being mostly noise).

**Priors on the angles.** With $\sigma^2$ the power of complex noise, $L$ is half the log-likelihood, as the
single-particle score is. A Gaussian prior on the particle's tilt about its prior direction (`sigma_tilt_deg`, for
example a membrane normal) therefore enters halved too,

$$\log \pi(\Delta t) = -\frac{1}{4} \left(\frac{\Delta t}{\sigma}\right)^2$$

so that $\sigma$ keeps its meaning. The prior on psi (`sigma_psi_deg`) has the same form, with the difference wrapped to
±90° when `psi_flip` is on: a traced filament's direction has no sign. Filament segments from [[tomopick]] start at
tilt 90°, psi 0°, so the two priors keep the map's $z$ axis (the helical axis) near the traced filament while the angle
about it is searched freely. A prior on rot (`sigma_rot_deg`, the same form) keeps sub-particles of a helical lattice
on their element instead of sliding round the tube onto the next one. Its difference is the turn about the map's $z$
axis in the move from the particle's pose at the start of the run, $R = M_0^T M$: the twist of a swing-twist split,
$\arctan2(R_{01} - R_{10}, R_{00} + R_{11})$. Measured on the move, it is defined at any pose, also at tilt 0° or 180°
where Euler rot is not (template picks start there). With $C_n$ or $D_n$ symmetry the turn is taken modulo 360° / $n$,
the range the global search samples, so a small turn either way pays the same; a move that turns the axis over (more
than 90° from the start's, for every symmetry copy) counts as the farthest turn, 180°. A helical refinement does not
use the prior, since its axial moves change rot by the twist.

**References.** Each half's map is weighted shell by shell by $\sqrt{2\,\mathrm{FSC} / (1 + \mathrm{FSC})}$, low-passed
a little beyond the current resolution (1.15 times, plus 3 shells) and masked (the automatic solvent mask once finer
than 15 Å, else the soft sphere). A half's particles only ever meet their own half's map. With `ref_denmod` (on by
default), once the resolution is finer than `ref_denmod_from_a`, each half's reference is density-modified from that
half's own data, as in [[refine3d]]: the noise of the half is estimated from two fixed groups of its own particles,
each inserted by the half map's own operator, and the only quantity taken from the other half is the per-shell FSC,
which sets the noise level as $(1 - \mathrm{FSC})$ times the half's own power. No map is fitted against the other
half. With `local_reg`, finer than 15 Å, each half's reference is also weighted region by region from that half's own
map ([[localreg]]). Both change only the alignment references; neither runs in a helical refinement. With `wiener`
above 0 the half maps are solved with the previous FSC as the regulariser and are not weighted by the FSC a second
time.

**Local motion** (`local_radius_a` above 0, from the middle iteration on). One particle's tilt image is too noisy to give
its own shift, but neighbouring particles in the same tilt move together. Each image's cross-correlation with its model
near zero shift (±3 pixels) is summed with those of the same-half particles within the radius in that tilt (Gaussian
weights of $\sigma$ = radius / 2); the peak, refined by a parabola, is the image's shift $\delta_{pt}$. The 3D
translation per particle that best explains its images' shifts, $\delta_{pt} \approx [A_t M_s u]_{xy}$, then moves into
its origin, so that origin and shifts do not drift together. With `max_offset_a` set, the origin moves only as far as
that limit from its start and the rest of $u$ is rejected (removed from the shifts as well), so the limit holds for the
particle's position as a whole, not only for the search (`absorb_within_limit`; off, the shifts stay per image
under a limit). With `local_motion` bayesian, each particle instead gets
one 3D trajectory over the tilts in dose order with the Gaussian-process prior of Bayesian polishing (Zivanov et al.
2019): velocities correlated between particles $r$ apart as $e^{-r / \sigma_d}$ (`local_sigma_div`), of scale
`local_sigma_vel` per e/Å², with an acceleration prior (`local_sigma_acc`); each half set is solved alone. This model has
been checked on simulated series only.

**The map's place in its box** (`hold_centre`). A map moved by $d$ and every origin moved to $o + M_p d$ give the same
images, so the likelihood does not fix where the map sits: whatever small bias one iteration has (interpolation, a fixed
mask, the sub-pixel fit) carries the map and the particles' origins along together, iteration after iteration. The map
then drifts in its box while the particles' centres in the map frame move by the same amount, and a mask made once
drifts off the density. With the hold, each half set $h$ keeps the mean
of its own particles' pick points in the map frame,
$$c_h = \frac{1}{|h|} \sum_{i \in h} P \, M_{p,i}^{T} o_i, \qquad P = \frac{1}{|G|} \sum_{g \in G} R_g,$$
at its value at the start: after every search each origin of that half moves by $-M_{p,i}(c_h - c_h^0)$, and the next
reconstruction is made there. $P$ is the group average of the symmetry operators, the projector onto the translations
the symmetry leaves free: the identity for C1, the $z$ axis for Cn, zero for Dn, T, O and I (a 2-fold across the axis
pins the map). From a start map of another job the particles register to that map first, so $c_h^0$ is taken again
after every iteration until the poses settle (fewer than 30 % of the particles off the centre of the search grid), and
held from then on. Helical refinements are held by their screw symmetry and axial wrap instead. The mean is taken over
the particles of the next reconstruction (those `drop_frac` leaves out do not count), and in a Live round over the
particles that came with the best round's refined poses only: the new particles register to that round's map without
moving it (a simulated round with half its particles new and 9 Å off along $z$: the map moved 0.08 Å, 4.4 Å with every
particle in the mean). Every particle, and the centre of its `max_offset_a` limit, moves with the hold.

### Per-particle scales and weights

Per-tilt scales ([[tomoctfrefine]]) cover what changes from tilt to tilt; what changes from particle to particle -
the ice above and below it, its depth, its local contrast - is left over. With `particle_scale` the model of every
tilt image of particle $p$ is $a_p\, w^2 e_\tau P$ with one amplitude $a_p$ for all its tilts, so the score becomes

$$L = \sum_t \sum_k \frac{a_p\, \mathrm{Re}\left(\bar{x}\, e_\tau P\right) - \frac{1}{2} a_p^2 w^2 |P|^2}{\sigma^2(k)}$$

in the local and the global search, the noise and local-motion terms use the model $a_p w^2 e_\tau P$, and the
reconstruction adds $a_p$ times the image to the numerator and $a_p^2 w^2$ to the weight grid. After every search,
at each particle's best pose and against its own half's reference, the score's maximum over $a$ gives the least-squares
scale $\hat a_p = N_p / D_p$ with

$$N_p = \sum_t \sum_k \frac{\mathrm{Re}(\bar{x}\, e_\tau P)}{\sigma^2(k)}, \qquad D_p = \sum_t \sum_k \frac{w^2 |P|^2}{\sigma^2(k)}$$

over the alignment band, with variance $v_p = 1 / (2 D_p)$ ($L$ is half the log-likelihood). Each half set is treated
alone: the scales are divided by the half's median, and shrunk toward 1 by the normal-normal posterior mean
$1 + (\hat a_p - 1)\, \tau^2 / (\tau^2 + v_p)$, with $\tau^2$ the spread of the true scales (the robust variance of
the $\hat a_p$ less their median $v_p$, at least $0.02^2$). A particle with few or noisy tilts (large $v_p$) therefore
stays near 1. The result is clipped to 0.2 - 5, the range of the single-particle `particle_scale` ([[refine3d]]). The
first search uses 1; each later reconstruction and search uses the scales of the search before it.

With `particle_weight` fit, each particle's reconstruction weight $o_p$ follows from its fit $f_p$ (the normalised
correlation with its model at the best pose, the measure `drop_frac` ranks by): within its tilt series and half set,
$z_p = (f_p - \mathrm{median}) / (1.4826\, \mathrm{MAD})$ and

$$o_p = \frac{1}{1 + e^{-(z_p + 1) / s}}, \qquad s = \frac{1}{\ln 19}$$

so 0.5 one robust standard deviation below the median, 0.95 at the median and 0.05 two below; better fits are not
weighted up. The reconstruction adds $o_p a_p x$ and $o_p a_p^2 w^2$, the weighted least-squares map of the model, so
a particle that fits poorly counts less instead of being cut out as `drop_frac` does. Both are written to the poses
table (columns `particle_scale`, `particle_weight`), the summary (median, 5 - 95 % range, share clipped) and the
figure particle_scale.png (histogram, scale against fit and against the particle's mean defocus). A
**Reconstruct subtomograms** at these poses applies the scales and weights, so it remakes this job's map; a
refinement continued from these poses starts from them when `particle_scale` is on and does not use them when it is
off. Subtomogram 3D classification and the tilt fits do not apply them; their logs say so. With
`join_halves_a` the scales are fitted only in the shells finer than it, where each half set's reference is its own,
and helical segments that the polarity vote turns keep the scale and weight they had.

Both settings are off by default: on the HIV-1 capsid data of the RELION 5 tutorial (EMPIAR-10164) at bin 1 the scales
raised the map-model FSC against 5L93 more than `drop_frac` did and the weights added little to them, but the settings
have been tried on this one data set only, and the scales add time to every refinement.

### Pose marginalisation

The local search scores each particle at the $J$ rotations and $S$ origins of its grid (27 x 27 at `n_local` 1) and,
by default, keeps the best point. When the grid's step is about one standard error of a single particle's pose, the
best point is mostly the particle's own noise: every particle moves in every iteration, and the moves follow the noise
in the half map the particle itself is part of. With `marginalize` $K$ the score $L_{js}$ (half the log-likelihood,
priors included) is turned into a posterior over the grid,

$$p_{js} = \frac{e^{L_{js}}}{\sum_{j's'} e^{L_{j's'}}},$$

which is the full likelihood's posterior at temperature 2, as the single-particle `marginalize` ([[refine3d]]). The $K$
rotations of most mass $p_j = \sum_s p_{js}$ are kept, each with all $S$ origins, and the weights renormalised to 1.
The next reconstruction inserts every image of the particle at each kept rotation $j$ once, with its $S$ shifts
$\tau_s$ combined into one phase factor and the weight grid scaled by the rotation's mass:

$$\Delta\mathrm{num} = x \sum_s p_{js}\, e^{2\pi i k \cdot \tau_s}, \qquad \Delta\mathrm{den} = w^2 \sum_s p_{js},$$

the M step of the expectation-maximisation algorithm on that support (the weight grid does not depend on the shift).
The pose the next iteration searches about, and the one written (`marginal_pose`), is the posterior mean (the
rotation vectors and origins averaged over the whole grid) or the best grid point. With the mean, a particle counts as
moved for the step schedule when its mean moves more than half a step. The posterior's width per particle (rotation
in degrees, the root mean square over the three axes; origin in Å) and the kept share of the posterior are written to
the poses table (`pose_sd_deg`, `origin_sd_a`, `marginal_mass`) and their medians to the summary (`marginal`). Noise
spectrum, fit and particle scales are taken at the best grid point; local shifts are measured against the model at the
origin carried on. With `step_rule` heldout, with `subpixel_rotation` and the mean carried on, or in a helical
refinement (whose axial wrap moves the poses after every search), the job refuses `marginalize`; an iteration that `align_lo_a` holds has no posterior, and its reconstruction inserts the images at the
kept poses.

On simulated particles with noise 25 times the signal, started at their true poses with a 2° step (the posterior's
standard deviation on the grid between 1° and 2°): the hard search ends more than 4° from the truth (median, in each
half set's frame), the whole-grid posterior with its mean carried on within 2°, and the best grid point carried on or
a support of 4 rotations more than twice as far as the mean (measured by
tests/test_tomo_refine_marginal.py::test_noisy_true_start_kept_by_marginalisation). Only the whole grid with the mean
both reconstructs from the posterior and keeps the pose at its centre.

On real data it did not help. On HIV CA (EMPIAR-10164), where the
refinement from 8 Å still improves the poses, the mean lost (mean FSC 4.5-3.5 Å in RELION's mask 0.175 against 0.196
for the hard search), while the best grid point carried on gained a little (0.204;
[record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tomorefine-marginalize.md)). The shrinkage of the mean towards the grid's centre is what keeps the phantom's poses and what holds
back HIV's; the setting stays off.

## A worked example

Figure 1 simulates the principle with 300 copies of a small protein (a map of bovine pancreatic trypsin inhibitor, 58
residues, at 1.5 Å voxels), each measured over -60° to +60° about its own tomogram's $y$ axis, at random orientations, with
white noise of three times the signal's standard deviation per voxel. In its own frame each particle lacks a double
wedge, a third of Fourier space (A and B). Turned into the reference frame, the 300 wedges point in 300 directions:
every frequency beyond the lowest was measured by 173 to 231 particles (right), and the average divided by that count per voxel
reproduces the model without the elongation that each particle alone shows (bottom). Divided by the plain particle
count instead, frequencies measured by fewer particles would be damped and the map anisotropic.

In TomoRefine3D the count per voxel is the weight grid $\sum w^2$, built from the inserted tilt images. Two numbers set
the search. For a 300 Å particle at a starting resolution of 20 Å (`res_start_a`), the first angular step is
20 / 300 rad = 3.8°; `n_local` 1 tries 27 rotations around the current pose and 27 origins on a grid of
max(0.5, 3.8 / 3) = 1.3 pixels. The step halves once fewer than 30 % of the particles move, down to `min_step_deg`
(0.5°).

{{figure tomo-sta-wedge "Top: the measured Fourier components (white) in the $k_y$ = 0 section of two of 300 simulated subtomograms, each tilted from −60° to +60° about its own tomogram's y axis and turned into the reference frame, and the number of the 300 that measured each component. Bottom: x-z slabs (7.5 Å thick) of the model (bovine pancreatic trypsin inhibitor at 1.5 Å voxels, B-factor 60 Å²), of particle A with noise and its missing wedge, and of the average of all 300, each frequency divided by the number of particles that measured it plus 2 % of the mean count. Computed with `celeris.subvolumes.wedge_mask`."}}

## The algorithm

TomoReconstructParticle loads the stacks, inserts every image into its half's 2× padded volume, applies the symmetry
`sym` to the accumulators, solves, and reports the FSC in the mask (`mask`) with the FSC-weighted average.

TomoRefine3D:

1. **Load** the stacks (float16; on the GPU when they take less than a third of its free memory, else in host memory,
   or memory-mapped when larger than a quarter of the free host memory), sorted by half set; poses from the extraction
   or the earlier refinement; duplicates removed ([[tomoextract]]: of centres closer than `duplicate_distance_a`, only
   the best-fitting).
2. **Start**: a reference map scaled to the data by the least-squares scale $a$ of its projections against the images
   and low-passed to `res_start_a`, the same for both halves; without one, the half maps at the current poses. The
   reference's contrast follows the convention, not $a$: maps and the stacks of [[tomoextract]] (with `invert` on) have
   the matter white, so the reference is used as it is; `invert_reference` turns a reference with the matter dark. At
   the picks' poses $a$ cannot decide the sign: on the sphere picks of the RELION 5 tutorial data (EMPIAR-10164)
   it changed sign between runs on a few hundred particles, and an inverted start converged to a map anti-correlated
   with EMD-4015. A scale three standard errors against the sign used is reported as a warning.
3. **Each iteration**:
   1. references from the half maps. With `ref_denmod` each half's alignment reference is density-modified from that
      half's own data once the resolution is finer than `ref_denmod_from_a` (the estimator of [[refine3d]], with the
      density prior of [[densitymodify]]; the other half enters only through the per-shell FSC); with `local_reg` it is
      weighted region by region by its own local signal-to-noise ratio ([[localreg]]). Both change only the alignment
      references: the reconstructions, their FSC and the reported resolution come from the images at the poses found.
      With `wiener`
      above 0 the half maps are solved with the previous FSC as the regulariser instead of a fixed 2 % of each shell's
      mean weight;
   2. for every particle a local grid: $(2n+1)$ in-plane times $(2n+1)^2$ out-of-plane rotations of the current step
      ($n$ = `n_local`), applied in the subtomogram frame, times a $3^3$ grid of origins; $L$ summed over the particle's
      tilts with the angle priors, the optional priors about the start (`sigma_angle_deg`, `sigma_origin_a`) and
      `max_offset_a`; the best kept (with `step_rule` heldout only when the other dose-rank half of the particle's
      tilts confirms it) and its origin, with `subpixel_rotation` also its rotation, refined by a parabola per axis
      (with `marginalize`, the posterior over the grid instead: [Pose marginalisation](#pose-marginalisation));
   3. the new noise power and each particle's fit (normalised correlation with its model);
   4. local motion from the middle iteration on; with `hold_centre`, each half set's mean centre moved back to its
      start; with `drop_frac`, the worst-fitting share of each series is left out of the next reconstruction (scored
      again every iteration, so particles can come back); with `particle_scale`, each particle's amplitude scale is
      fitted at its best pose; with `particle_weight` fit, each particle's weight in the next reconstruction is set
      from its fit (both under [Per-particle scales and weights](#per-particle-scales-and-weights));
   5. the halves reconstructed at the new poses, the solvent mask, the FSC, and the next alignment resolution, never
      closer than 2.2 pixels to Nyquist; with `max_res_a` 0 the working box first grows with the resolution (below).
4. **Global search** (`global_iters`, a first map from picks without orientations). Instead of step 3.2, every rotation
   $M_p \leftarrow M_p G$ with $G = R_z(\varphi) R_y(\theta) R_z(-\varphi) R_z(\omega)$ is tried: axis directions
   $(\theta, \varphi)$ on a Fibonacci cap within `global_cone_deg` of the current axis, spins $\omega$ over the whole
   circle (360° / n for Cn and Dn), both every `global_step_deg`; origins on a ball of radius `global_offset_a` (0: two
   steps of a quarter of the alignment band's resolution) about the current origin, kept within that distance of the
   starting one. For one rotation the score of all shifts of an image is one small inverse
   Fourier transform, evaluated only on the window of shifts the origins reach, so the cost is the projections, not the
   origins. Below `join_halves_a` both halves align against their average, so that the two halves settle on one hand
   and one frame. This is the exhaustive search of RELION's refinement (Scheres 2012b) in the subtomogram frame.
5. **Step schedule**: the first local step is `res_start_a` / diameter radians, at least 1° (after a global search:
   half of `global_step_deg`), unless `step_start_deg` is given;
   once fewer than 30 % of the particles move it halves every iteration down to `min_step_deg`; at the finest step a
   pass with fewer than 15 % moving ends the run.
6. **Output**: half maps, the FSC-weighted map (sharpened with `sharpen`), masks, the FSC set, poses, refined picks
   ($X - M_s o$, for re-extraction) and per-image shifts. Of centres closer than `duplicate_distance_a` only the
   best-fitting particle goes on; the job warns when more than 2 % of the particles have one of the other half set
   within the duplicate distance (0.15 diameters unless set).

**Continuous rounds.** In a Live session of subtomogram averaging, the same refinement runs as rounds while the
extraction grows: round $k+1$ starts once the particles have grown by a set factor, from the best round's poses and each
half set's own half map. Rounds are compared by the corrected FSC 0.143 crossing of their half maps in one fixed mask
(the user's `mask` when it is a mask job or file, else no mask), and a round
worse than the best by more than 1 % does not become a start. At the end of the collection a final round refines every
particle from the user's reference and becomes the result.

### The working box

The images are cut at the extraction's pixel size, but a refinement at a coarse resolution uses only the inner part of
their Fourier transform: each iteration inserts frequencies up to its band of $1.3\,k_r + 6$ shells, with
$k_r = L / d$ the current resolution $d$ in shells of the box of $L$ Å. Every computation in 3D (the padded volumes, their
Fourier transforms, masks, FSC) costs as the cube of the working box $b$, and the Fourier grid's spacing $1/L$ does not
depend on $b$: a smaller box over the same field of view holds the same frequencies up to its own Nyquist $b/2$. With
`max_res_a` 0 the working box therefore follows the resolution. Before every reconstruction it is the smallest
FFT-friendly box (no prime factor above 7) with

$$\frac{b}{2} - 1 \geq 1.5\,(1.3\,k_r + 6),$$

about twice the resolution's frequency plus nine shells, at most the stacks' box; it grows as the resolution improves and
never shrinks. Inside its band each iteration is then the full box's: the same frequencies are inserted and searched,
and the origin grid, the 2.2-pixel floor of the alignment resolution and the local-shift window keep the stacks' pixel
size. The last reconstruction, whose FSC is reported and whose maps are written, is made on the stacks' box. A
measurement on the working box would depend on that box: the half maps of the stacks' box hold noise up to its Nyquist,
which the box's real-space edge spreads into every shell, so their unmasked FSC is lower, and the corrected masked FSC
takes its randomisation shells from the unmasked FSC. At the same poses the masked FSC of a small working box can agree with the stacks'
box while the corrected FSC differs at single shells. The summary's `working_box` lists the box of every reconstruction. A field of view of 481 Å (224
pixels of 2.149 Å) at 13.4 Å iterates at 162 px (2.97 Å per pixel) instead of 224
(tests/test_tomo_auto_box.py::test_auto_box_numbers). A `max_res_a` above 0 fixes the
working box for the whole run at Nyquist there, and the maps are written at that pixel size; `box_mode` full keeps the
stacks' box throughout.

### Helical symmetry

With `helical_rise_a` above 0 the map is a helix about its $z$ axis, $V(R_z(\phi)\, r + \Delta z\, e_z) = V(r)$, for the
twist $\phi$ and rise $\Delta z$ the user gives (never taken from the data). After each half map is solved, the screw
(and `helical_sym` about the axis) is imposed on it in real space over the central `helical_z_percentage` of the box, as
in helical [[refine3d]]. References are masked by a cylinder, the FSC by the cylinder with a cosine taper beyond the
central part. A helical refinement runs without density-modified references, local regularisation, the rot prior,
the priors about the start pose, the centre hold and pose marginalisation: the start priors and `marginalize` are
refused when the job is made, and the others are left unused.

A segment's pose is defined only up to the screw: with $a = M_p e_z$ the axis in the subtomogram frame,
$(M_p, o)$ and $(M_p R_z(k\phi), o - k \Delta z\, a)$ give the same projections for every integer $k$. After each
iteration $k = \mathrm{round}((o - o_0) \cdot a / \Delta z)$ is taken out, so origins stay within half a rise of where
they were extracted. `helical_search` refines each half's rise and twist by its own cylindrical autocorrelation over the
central part of the box ([[helicalsearch]]). In the global iterations each segment is also scored with its axis reversed,
and each filament takes the direction its segments' summed scores favour (`helical_polarity`). Before the screw is first
imposed, the map's helical axis is placed by two tilts and two offsets that maximise the correlation with its own
screw-symmetrised copy (`helical_axis_fit`), applied to both half sets alike, with the poses moved so that the
projections stay the same.

Screw hypotheses at fixed poses (TomoReconstructParticle `helical_hypotheses`, `helical_scan_rise`,
`helical_scan_twist`) are compared by the cross-validated FSC in the helical mask,

$$\mathrm{FSC}_{cv} = \frac{\mathrm{FSC}(S h_1, h_2)\, \mathrm{FSC}(S h_2, h_1)}{\mathrm{FSC}(h_1, h_2)}$$

with $h_1, h_2$ the unsymmetrised half maps and $S$ the screw: the imposed half meets only the other half's independent
noise, so a wrong screw that merely smooths gains nothing. A screw $(k\Delta z, k\phi)$ is a subgroup of
$(\Delta z, \phi)$ and scores close to it; the job names such pairs rather than ranking them by a margin within the
noise.

## In the code

The per-image weight $w$: the CTF at the particle's depth, the scale and the dose weight.

{{code celeris.tomo_refine_set.TomoSet.weights}}

The model shift of each image from the particle's origin and its own local shift:

{{code celeris.tomo_refine_set.TomoSet.shifts}}

The reconstruction: images shifted back and inserted with weight $w^2$ into their half's volume.

{{code celeris.tomo_refine_set.backproject}}

The refinement: the local grid `Rc` (in-plane `dpsi` times out-of-plane `Rl`) and origins `sg`; the score
`cross - 0.5 * pw` gathered over each particle's tilts by `index_add_`; `tilt_log_prior`; the parabola; the noise update;
and the step schedule at the end of the loop.

{{code celeris.tomo_refine_run.refine}}

Pose marginalisation: the posterior on the local grid, and the insertion of an image at its support.

{{code celeris.tomo_refine_terms.local_posterior}}

{{code celeris.tomo_refine_set._insert_support}}

The automatic working box:

{{code celeris.tomo_refine_set.auto_box}}

Local motion, and the gauge that moves each particle's best 3D translation into its origin:

{{code celeris.tomo_refine_terms.local_shifts}}

{{code celeris.tomo_refine_terms.absorb_local_shifts}}

The screw taken out of the poses, and the comparison of screw hypotheses:

{{code celeris.tomo_refine_terms.helical_wrap}}

{{code celeris.tomo_refine.compare_hypotheses}}

## Settings

TomoRefine3D:

| Setting | Default | What it changes |
|---|---|---|
| `sym` | C1 | Point group imposed on the reconstruction (Cn, Dn, T, O, I; the user's choice, [[symmetry]]). |
| `n_iter` | 10 | Most iterations; the run stops earlier once the poses settle at the finest step. |
| `res_start_a` | 20 | The reference's low-pass and the first alignment resolution (Å). Too fine a start from a template-matching reference feeds template bias. |
| `max_res_a` | 0 | Finest resolution loaded (Å): the working box's Nyquist for the whole run, maps at that pixel size; 0: the box `box_mode` sets. |
| `box_mode` | auto | With `max_res_a` 0: auto - the iterations on a box that follows the resolution, the last reconstruction on the stacks' box ([the working box](#the-working-box)); full - the stacks' box throughout. |
| `step_start_deg` | 0 | First angular step; 0: `res_start_a` / diameter in radians, at least 1°. |
| `min_step_deg` | 0.5 | Finest angular step (°). |
| `n_local` | 1 | Search half-width in steps (1: 27 rotations and 27 origins). |
| `marginalize` | 0 | Pose marginalisation: each particle's images inserted at this many rotations of its local grid with the most posterior mass, each with all its origins, weighted by the posterior; 27: the whole grid at `n_local` 1; 0: the best grid point only. Not in helical refinements. |
| `marginal_pose` | mean | With `marginalize`: the pose carried on and written, the posterior mean over the grid (mean) or the best grid point (map). |
| `global_iters` | 0 | First iterations searched exhaustively (a start from picks without orientations); 0: local only. |
| `global_step_deg` | 7.5 | Global search: the step of axis directions and spins (°). |
| `global_cone_deg` | 30 | Global search: axis directions within this angle of the current axis. |
| `global_offset_a` | 0 | Global search: origins within this distance (Å) of the starting origin; 0: two origin steps of a quarter of the alignment band's resolution. |
| `join_halves_a` | 0 | Below this resolution (Å) both halves align against their average (0: never). |
| `denovo_starts` | 1 | From picks without orientations (`global_iters` > 0, no reference): this many short starts on a subset of the particles, each half set goes on from the start its own particles fit best above `join_halves_a` in the run on all particles; 1: one start. |
| `denovo_particles` | 5000 | Particles of each de novo start (one random subset, the same for every start; at most the particles divided by `denovo_starts`). |
| `seed` | 0 | The de novo starts' particle subset and in-plane start angles. |
| `half_start` | off | Each half set starts from its own half map of the reference job (a continued refinement stays gold standard). |
| `diameter_a` | 0 | The soft sphere's diameter (Å; 0: 0.8 × the box). |
| `mask` | auto | Solvent mask: auto (made from the map every iteration below 15 Å), none (the soft sphere), or a mask job or file (fixed; placed by its origin against the reference map or reference job and resampled to the working box). |
| `sigma_tilt_deg` | 0 | Gaussian prior (°) on the tilt about its prior direction; 0: none. |
| `sigma_psi_deg` | 0 | Gaussian prior (°) on psi about its prior; 0: none. |
| `psi_flip` | on | The psi prior also about psi + 180° (filaments). |
| `sigma_rot_deg` | 0 | Gaussian prior (°) on rot (the turn about the map's $z$ axis) since each particle's pose at the start of the run, modulo the symmetry's in-plane copies: sub-particles of a helical lattice keep their element; not used in helical refinements; 0: none. |
| `max_offset_a` | 0 | Hard limit (Å) on how far origins move from the run's start, local motion included; 0: none. |
| `step_rule` | moved | moved: each particle takes the best point of its local grid. heldout: each particle's tilt images are split by dose rank into two sets, the best point of each set is scored on the other set, and the particle moves only when the summed gain $s_B(j_A) - s_B(c) + s_A(j_B) - s_A(c)$ over the centre $c$ is positive; the step halves once fewer than 30 % move so; a particle with images in one set only keeps its pose. |
| `heldout_from_a` | 0 | With `step_rule` heldout: the held-out scores use only the alignment band finer than this (Å); 0, or while the band ends coarser than it: the whole band. |
| `sigma_angle_deg` | 0 | Gaussian prior (°) on the angle each particle turns from its pose at the start of the run, $-\frac{1}{4}(d/\sigma)^2$ on the half log-likelihood as the tilt prior; not in helical refinements nor with `global_iters`; 0: none. |
| `sigma_origin_a` | 0 | The same prior (Å) on the distance each origin moves from the start; 0: none. |
| `align_lo_a` | 0 | The local search's band starts at this resolution (Å): a high-pass of the alignment band (the fit, particle scales and local motion on it too; the noise model's coarser shells keep their values); while the band ends coarser than it, the poses are kept and the step does not change; 0: from the lowest shell. |
| `subpixel_rotation` | off | The best rotation refined between grid points by a parabola along each of the grid's three rotation axes, where the best point is inside the grid along that axis; needs `n_local` 1 or more. |
| `absorb_within_limit` | on | With `max_offset_a` set, the rigid part of the local shifts still moves into the origins, cut at the limit (off: the shifts stay per image). |
| `hold_centre` | on | Each half set's mean particle centre (map frame, along the axes the symmetry leaves free) held at its start, so the map stays in place; not in helical refinements, which the screw holds. |
| `local_radius_a` | 0 | Local motion: each tilt image's own shift from the particles within this radius (Å); 0: off. |
| `local_motion` | neighbours | neighbours (summed correlations) or bayesian (one trajectory per particle). |
| `local_sigma_vel` | 0.2 | Bayesian: velocity prior (Å per e/Å²). |
| `local_sigma_div` | 5000 | Bayesian: correlation distance of neighbours' motion (Å). |
| `local_sigma_acc` | 2.0 | Bayesian: acceleration prior. |
| `drop_frac` | 0 | Share of each series' worst-fitting particles left out of the reconstructions. |
| `particle_scale` | off | One amplitude scale $a_p$ per particle, shared by its tilts, fitted after every search and used in the score and the reconstruction (below). |
| `particle_weight` | off | fit: each particle's reconstruction weight a logistic of its fit's robust $z$ within its series and half set (a soft `drop_frac`). |
| `ref_denmod` | on | Each half's alignment reference density-modified from that half's own data (its noise from two groups of its own particles at the level the two halves' FSC gives; [[refine3d]]); not in helical refinements. On EMPIAR-10164 at bin 1 (HIV-1 capsid, C6, 21,346 particles, RELION's alignment mask, from the same start), the map-model FSC against PDB 5L93 between 4.5 and 3.5 Å was 0.506 with it and 0.469 without it ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/fscadd-rerun.md)). |
| `ref_denmod_from_a` | 6.0 | ... once the refinement is finer than this (Å). |
| `local_reg` | off | Local regularisation of the references below 15 Å ([[localreg]]); not in helical refinements. |
| `wiener` | 0 | Above 0: half maps solved with the previous FSC as the regulariser (1 = as published, Scheres 2012a). It can drive the half-map FSC towards Nyquist without a better map: judge it by the map-model FSC. |
| `duplicate_distance_a` | 0 | Of centres closer than this (Å) in one series only the best-fitting is used and passed on; 0: 0.15 × the diameter, or half the particles' spacing on their spheres, surfaces or filaments when that is less. |
| `invert_reference` | off | The reference has the matter dark; its contrast is turned. |
| `keep_duplicates` | off | Keep the duplicates (counted and logged); pairs in different half sets inflate the FSC. |
| `classes` | (all) | Stacks from a [[tomoclass3d]] job: only the particles of these 1-based classes. |
| `reference_map` | (none) | Start from this map instead of the reference job's; neither: the half maps at the particles' poses. |
| `sharpen` | on | Sharpen the final half maps with the job's own mask ([[masks-sharpening]]). |
| `local_res` | on | Also the local resolution, when the job sharpens (`sharpen`). |
| `mtf`, `mtf_apix` | (none), 0 | The detector MTF for sharpening (RELION .star, auto, ideal) and the pixel size it refers to (0: the map's). |
| `scratch` | auto | Copy the stacks to the scratch disk (auto: when they are on another file system). |
| `gpus` | auto | The GPU the queue runs it on. |

TomoReconstructParticle has `sym`, `max_res_a`, `diameter_a`, `mask`, `classes`, `keep_duplicates`, `scratch` and `gpus`
with the same meaning and defaults (its `mask` auto is made once from the map, widened when it would cut the particle,
and is the tube mask at a helical refinement's poses), and the helical settings below except those of the refinement.

Helical settings (both jobs unless stated):

| Setting | Default | What it changes |
|---|---|---|
| `helical_rise_a` | 0 | Rise per subunit (Å); 0: no helical symmetry. |
| `helical_twist_deg` | 0 | Twist per subunit (°; positive right-handed). It fixes the hand. |
| `helical_sym` | C1 | Point group about the helical axis (Cn, Dn). |
| `helical_z_percentage` | 0.3 | Central part of the box the symmetry is imposed from, also the length of the FSC mask. |
| `helical_outer_a` | 0 | Outer diameter (Å) of the cylinder masks; 0: the picking job's filament width, else the particle diameter, else 0.9 × the box. |
| `helical_inner_a` | 0 | Inner diameter (Å) of a hollow tube's lumen, left out of the masks. |
| `helical_search` | off | Refine rise and twist, each half on its own map, within the bounds below. |
| `helical_rise_min_a`, `helical_rise_max_a` | 0, 0 | Rise bounds (Å); 0: the start's rise ±3 %. |
| `helical_twist_min_deg`, `helical_twist_max_deg` | 0, 0 | Twist bounds (°); 0: the start's twist ±3°. With one bound given, the other at 0 is 3° from the twist but never beyond 0°. |
| `helical_search_rise_frac` | 0.02 | Each search's window about the last rise (fraction). |
| `helical_search_twist_deg` | 1.0 | Each search's window about the last twist (°). |
| `helical_axis_fit` | on | Fit the map's helical axis before the screw is first imposed. |
| `helical_axis_screw` | (empty) | "rise / twist" whose symmetry places the axis; empty: each half's own. |
| `helical_start` | map | TomoRefine3D: the start, map (the reference), lattice (a cylinder carrying the helical lattice) or cylinder. |
| `helical_lock_iters` | 8 | TomoRefine3D: from a start without the segments' phases, the first iterations align both halves against one joint reference. |
| `helical_lock_res_a` | 12 | TomoRefine3D: the resolution (Å) of that joint reference. |
| `helical_polarity` | on | TomoRefine3D: each filament's direction decided by its segments' summed scores. |
| `helical_hypotheses` | (empty) | TomoReconstructParticle: screws to compare at fixed poses. |
| `helical_scan_rise`, `helical_scan_twist` | (empty) | TomoReconstructParticle: rise and twist ranges to scan. |
| `helical_scan_hands` | both | TomoReconstructParticle: the hands scanned. |

## Reading the results

- **Resolution** is the solvent-masked FSC of the two independently refined halves (Scheres and Chen 2012), corrected
  by phase randomisation (Chen et al. 2013), at the 0.143 threshold (Rosenthal and Henderson 2003; [[fsc]]); the report
  also gives the sphere and unmasked values. Judge changes with one fixed mask: the automatic mask changes from run to run, and a difference of a shell
  can come from the mask alone.
- **A measured comparison.** On the HIV-1 capsid data of the RELION 5 tutorial (EMPIAR-10164, C6), the workflow from
  the movies with Celeris's own sphere picks and the shipped preset (two runs, per-particle motion on, its default) gave
  final half maps of 3.37 Å in both runs (3.327 and 3.338 Å with the 0.143 crossing interpolated; 28,808 and 28,777
  particles) in relion_postprocess of RELION 5.0.1 with the tutorial's FSC mask, one Fourier shell coarser than the
  tutorial's final RELION 5 map measured the same way (3.32 Å; 3.300 Å interpolated; 9,038 particles). With PDB 5L93
  docked once into the deposited RELION 5 map (EMD-50672), the map-model FSC 0.5 lay at 3.98 Å in both runs against
  4.01 Å for EMD-50672 ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/sta-public-2026-12.md)).
  On 21,346 particles, Tilt alignment polishing's `motion` changed the refined map by less than 0.01 Å (3.364 to
  3.358 Å; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tomoctfrefine-measured.md)).
- **Duplicates across halves inflate the FSC.** In the tutorial's particle set before its duplicate removal, about a
  third of the particles lay within 30 Å of a particle of the other half set; refined without removing them, the
  corrected FSC stayed above the threshold beyond the true resolution. Heed the cross-half
  warning.
- **Objects split between the halves.** Segments of one filament overlap, and particles on one vesicle share its
  membrane: [[tomopick]] keeps each filament or sphere in one half set. The report counts the objects with particles in
  both halves (`objects_in_both_halves`) and warns when there are any.
- **The progress figure** shows the pose change, the share of particles moving and the resolution per iteration. A pose
  change that does not fall, or a resolution that stalls far above Nyquist, means the poses are not settling.

## Pitfalls

- **Template bias.** From template-matching poses, an average reproduces the template from noise alone;
  TomoReconstructParticle warns when its poses come from template matching. The FSC and the likeness to the template
  prove nothing: compare with the picks of a control template, or start from a featureless map with `global_iters`.
- **Half-set drift.** On small sets one half can slide as a whole relative to the other. Compare the two half maps in
  the figures, not only the FSC.
- **A start that is too fine or too narrow.** If the poses do not settle, start coarser (`res_start_a`) or search wider
  (`n_local`).
- **A dark reference.** An average of a tomogram that was not inverted has the matter dark; set `invert_reference`, as
  the images cannot decide the sign at the picks' poses.

## References

{{refs zivanov2022 burt2024 scheres2012a scheres2012b zivanov2019 scheres_chen2012 rosenthal_henderson2003 chen2013}}
