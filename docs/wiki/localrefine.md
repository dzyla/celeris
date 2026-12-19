# LocalRefine: a focused refinement of one region

## In plain words

Proteins are not rigid. If one part swings while the rest stays still, lining up the pictures by the whole protein
makes the still part sharp and the moving part blurred.

A **local refinement** looks at one part only. You mark the part with a mask, and the program lines up the pictures by
that part alone, starting from the directions it already knows and allowing only small corrections. The part becomes
clearer, usually at the cost of the rest. It works when the part is large enough to be recognised in a single noisy
picture. Very small parts do not hold enough signal to be lined up on their own.

{{demo moving "The spike of the coronavirus SARS-CoV-2 with the receptor of a human cell bound to its arm (PDB 7A94), seen from the side. The arm is the domain that binds the receptor. It is flexible in reality; here it swings in the plane by a simulated 12° (the standard deviation). Computed in your browser from 200 simulated pictures. The yellow circle is the mask, the yellow dot the hinge. For each picture, the resting spike is subtracted and the arm is swung until it fits best. The figure subtracts the spike exactly, because it is simulated; the job subtracts what the map predicts outside the mask, which is never perfect. The job also works in three dimensions, with all three angles and the position."}}

Five things to try:

1. **Compare the arm in motion with the average beside it.** All pictures are lined up by the large spike. It is
   sharp, and the arm is smeared over all its positions.
2. **Press "Watch one picture".** The program already knows how the spike lies. It changes only the swing of the arm,
   by small steps near the known position, and each step gets a score. The highest point of the curve is the swing of
   this picture.
3. **Press "Line up all pictures".** Each picture is turned back by its own swing. The arm becomes clear, and now the
   spike is blurred. This is why you keep both maps.
4. **Choose "Nothing" bound, and line up again.** Without the receptor, the arm is only a quarter as large. The arm
   is lined up in about 70 % of the pictures, and with strong noise for fewer than half. A part must be large enough to
   be recognised in a single picture.
5. **Now untick "Remove the spike first".** For the small arm nothing is gained at all: the program follows the bright
   spike instead. With the receptor bound, the arms are still lined up with one another, but all are turned too far by the
   same angle. This is why the rest is subtracted from the pictures first ([[subtract]]).

## The problem

A consensus refinement ([[refine3d]]) aligns every particle on the whole molecule. Where one region (a domain, a
subunit, a flexible arm) moves relative to the rest, its density is averaged over many positions and comes out
blurred, while the rest of the map is sharp. **Local refinement** refines that region on its own: it starts from the
consensus poses, removes the rest of the particle from the images, and searches small rotations and shifts of the
region alone about a rotation centre inside it, the **fulcrum**. It estimates, for every particle, the small change of
pose that brings the region into register, and gives back a map of the region at the resolution its own signal
supports.

## The idea in simple terms

Picture a group photograph in which everyone stood still except one person, who turned their head. Aligning all the
photographs on the group makes the group sharp and the head a blur. To see the head, cover the rest of the group in
each photograph, centre on the neck, and turn each photograph a little until the heads line up. Three things matter:
the rest must be covered (it is much brighter and would pull the alignment back to the group), the reference must show
only the head, and the turns must be about the neck, not about the centre of the photograph, or a small turn of the
head would look like a large shift.

The picture leaves out that the region also changes the images through the microscope's CTF ([[ctf]]) and that the
"covering" is a subtraction of a model of the rest, which is only as good as the consensus map.

## The model

In the consensus frame, particle $i$ was aligned with rotation $A_i$ and shift $t_i$ against the whole map. If a region
$R$ of the particle is rigid in itself but turns by a small, particle-specific rotation $\Delta R_i$ relative to the
rest, the image holds the rest of the particle at $(A_i, t_i)$ and the region at a slightly different pose
$(\Delta R_i A_i, t_i + \Delta t_i)$.

**Signal subtraction.** With the focus mask $m$ (1 in the region), each particle loses the projection of its own half
map outside the mask ([[subtract]] has the full description; Bai et al. 2015, Ilca et al. 2015):

$$x_i^{\prime}(k) = x_i(k) - a_i\, g(|k|)\, c_i(k)\, e^{-2\pi i\, k \cdot t_i}\, \mathcal{P}_{A_i}\left[ V_{h(i)} (1 - m) \right](k)$$

$V_{h(i)}$ is the consensus half map of the half set particle $i$ was refined in (solvent-masked, FSC-weighted and cut
at the consensus resolution, so that noise beyond it is not subtracted), $c_i$ its CTF ([[ctf]]) and $\mathcal{P}_A$
the central-slice projection ([[projection]]). The map's units are not the data's, so two scales are fitted on a
sample of 2,000 particles: $g(|k|)$ per shell, and $a_i$ per particle (ice and dose change the contrast), the latter
shrunk toward the median by its own reliability:

$$g(k) = \frac{\sum_i \mathrm{Re}(\bar{x}_i M_i)}{\sum_i |M_i|^2}$$

$$a_i = \bar{a} + \frac{\tau^2}{\tau^2 + v_i}\,(\hat{a}_i - \bar{a})$$

where $M_i$ is the CTF-modulated projection of the whole half map, $\hat{a}_i$ the noise-weighted least-squares scale of
particle $i$ over 40 Å to the map's resolution, $v_i$ its variance, $\bar{a}$ the median and $\tau^2$ the spread of the
true scales (the variance of the $\hat{a}_i$ minus their mean noise variance). The spectra are changed in memory; no new
stack is written.

**The focus frame.** Let $c$ be the fulcrum, in Å from the box centre. The map and the mask are moved by $-c$ on the
voxel grid, so that the fulcrum becomes the origin, and every pose is rewritten for the moved map. A point $r$ of the
moved map is the point $r + c$ of the original and projects to $(A(r + c))_{xy} + t$, so the same image is explained by

$$A^{\prime} = A, \qquad t^{\prime} = t + (A\, c)_{xy}$$

exactly. In this frame a rotation hypothesis $\Delta R\, A$ turns the region about the fulcrum, and $t^{\prime}$ is where
the fulcrum lands in the image. Under a point group the symmetry axes pass through the box centre, so a fulcrum off the
axes is moved onto them (the mean of its images under the group) and the log says by how much.

**Limits and priors.** Around the starting pose $(A_0, t_0)$, a hypothesis $(A, t)$ is searched only if

$$\theta(A, A_0) \leq \theta_{max}, \qquad |t - t_0| \leq s_{max}, \qquad \cos\theta = \frac{\mathrm{tr}(A A_0^T) - 1}{2}$$

and, with `prior` on, its score gets a Gaussian log-prior on the change:

$$\log p(A, t) = -\frac{w}{2} \left( \frac{\theta^2}{\sigma_\theta^2} + \frac{|t - t_0|^2}{\sigma_t^2} \right), \qquad w = \frac{1}{2f}$$

The factor $w$ puts the prior in the units of the refinement's score, which is half the Gaussian log-likelihood of the
spectrum over the alignment window; $f$ is the share of the box inside the circle the images are masked with. The prior
and the limits are centred on the input poses, or, with `recentre_angles` / `recentre_shifts`, on the poses at the start
of each iteration; the poses may then travel further than the limits over the run.

**Step sizes.** The first angular step turns the region's farthest point (its reach $r$ from the fulcrum) by a quarter
of the starting resolution $d_0$,

$$\Delta\theta_0 = \frac{180°}{\pi} \frac{d_0}{4 r}$$

kept between 0.5° and a quarter of `max_angle_deg`. The shift step follows the angular step, so that one angular step
and one shift step move the region's edge by the same amount ($\pi r / 180$ Å per degree). The step halves once fewer
than 30 % of the particles move, down to `min_step_deg`. Its auto value is 0.3°; the rule by which Refine3D's auto goes
one halving finer is not applied here, because the limits and priors of a focused refinement narrow the pose
posterior for reasons other than the data's precision (the summary's `step_min` says so).

A worked example: for a domain of reach $r$ = 30 Å from the fulcrum, starting at $d_0$ = 8 Å, the first step is
$\frac{180}{\pi} \cdot \frac{8}{120}$ = 3.8°. The same 3.8° turn about the box centre of a region whose centre lies 60 Å
away would move the region by about 4 Å, mostly a shift: the reason for the fulcrum.

## How it differs from Refine3D

LocalRefine runs the same refinement engine as [[refine3d]], with its own start, limits and frame, and with its own
defaults where they differ: `n_iter` 8 (Refine3D 10, and without the early stop), `mask` static (Refine3D auto),
`particle_scale` off (on), `drop_frac` 0.1 (0), `local_reg` on with its gain exponent chosen by
held-out particles (Refine3D: on, exponent 1), and `min_step_deg` auto at 0.3° without the finer halving. It has no
global or rescue searches: the search is local about the input pose by design. With `local_reg`, the noise of each
band is measured outside the particle's sphere, since the rest of the particle lies outside the focus mask and the
FSC-based estimate inside it does not apply ([[localreg]]).

## The local regularisation's strength, chosen by held-out particles

Local regularisation weights each region of a half's reference band by band by its local signal-to-noise ratio $s$,
with the gain $\left(\frac{2s}{1+2s}\right)^p$ ([[localreg]]). In a focused refinement the best exponent $p$ differs from
region to region: on the HCN1 cytoplasmic domain $p$ = 9 scored 0.034 above no regularisation and $p$ = 1 0.015, while
on one half of beta-galactosidase $p$ = 9 scored 0.016 below the reference without local regularisation and $p$ = 1
0.001 above it (map-model FSC in the focus region, density-modified references on). With `local_reg_choose` heldout,
each half chooses $p$ from its own data.

In each half set a tenth of the particles (at most 1,500 and at least 100 when the half holds 200 or more - on a small
set more than a tenth; chosen by a hash of the particle's identity, so the same
particles in every run of the same input; every symmetry copy of a particle with it) are left out of that half's
reconstructions while $p$ is being chosen: out of the half maps, of the half maps' noise groups and of the particle-weight
fit. Each of these free images also keeps one of four 45° sectors of its spectrum out of its own pose search, its
contrast scale and its noise residual. Every read of a free image while $p$ is being chosen - by any search, fit
or noise estimate of the run - has that sector set to zero, before the alignment circle (a soft real-space circle 1.5
times the particle radius), which would otherwise mix neighbouring frequencies into the searched ones; the noise
spectrum measured before the first search (`noise_start`) leaves the free particles out, and each half's start map is
scaled by least squares to its own kept particles at their poses (no scale is fitted on all particles first).
Active sets (`active_set`) and coarse sampling (`coarse_sample`) stay off while the exponent is chosen. Every iteration with local regularisation, each candidate $p \in \{1, 4, 6, 9\}$
gives a reference, made as the E-step's reference (masked, padded, low-passed at the alignment band), and the half's
free images are scored against it by the half log-likelihood of the E-step,

$$l_{js} = \sum_k \sum_{f \in k} \frac{a\, \mathrm{Re}(\bar{x}_f\, e_s(f)\, c_f\, P_j(R)_f) - a^2 c_f^2 |P_j(R)_f|^2 / 2}{\sigma^2_k},$$

over the E-step's own local grid of rotations $j$ and shifts $s$ about each image's current pose, with its pose priors
added and its angle, shift and view limits applied ($a$ the contrast scale, $c$ the CTF, $\sigma^2_k$ the noise power
of shell $k$ from the residuals of that half's own particles). The posterior over $(j, s)$ comes from the kept
coefficients, the score is the expected $l$ over the held-out sector's interior (2 pixels inside its edges), averaged
over the free images. Nothing of the other half enters the choice. The exponent with the highest score makes that
half's reference; scores that are not finite or do not differ are no evidence. Each half keeps its exponent once
it chose the same one in two successive iterations, whatever the other half's scores; once a half has kept one,
that half's free particles go back into its reconstructions and their sectors into their searches, and only then: the
other half's choice, scores and timing do not enter. A half whose choice is still open before the run's last search keeps
its last choice (the run's exponent if it never had evidence) and its free particles go back in then (also when the run
would stop early), so the last search reads their whole spectra and every particle is eligible for the final reconstruction again (`drop_frac` rejects the worst-fitting ones of all
particles, as always). The summary's `local_reg_heldout` lists the scores, the choices and the iteration after which they were kept.
The choice runs with local searches only (LocalRefine has no global or rescue searches). `local_reg_choose` auto (the
default) is heldout while `local_reg_power` is -1 (LocalRefine's default): a job that names an exponent, 0 and 1
included, keeps it.

What "held out" means here: from the first iteration that chooses, the free particles are in none of the
reconstructions the candidate references are made from, and the coefficients that are scored were read by no search
of the run. They were not independent of everything before it: a LocalRefine starts from a consensus refinement that
held them, from poses refined against it and, with subtraction, from images whose subtraction model was fitted to all
particles; the first search of the run aligns every particle against the starting map or half maps, which hold the free
particles' data. The images are also stored quantised (8-bit particle stacks; the 8-bit spectra store with one scale
per image and shell), so a free image's kept coefficients depend weakly on its held-out ones through the rounding; on
simulated data this moved the held-out scores no more than a second rounding of the same images did (tests/test_heldout.py).
The pure-noise and phantom checks of tests/test_refine_honesty.py measure what this leaves.

Two other schedules were measured and left out. A free set kept to the end costs its data: on the beta-galactosidase
half the choice was $p$ = 1 and the map scored 0.0025 below $p$ = 1 without a free set. A free set drawn again every
iteration chose $p$ = 1 nearly everywhere (its images had been in earlier references, which then predict them better),
gained less on HCN1 (0.020 against 0.035) and reported 13.3 Å on one pure-noise case.

{{code celeris.heldout.free_loglik}}

Measured with this code (four regions; three half splits each, drawn at random from the same particles with both
halves started from the consensus map, each split run with and without the option; map-model FSC mean in the top band
against the deposited model in the focus region; mean time per job in parentheses; the exponent kept in each split,
per half where the halves differ):

| Region | Neither | `local_reg` held-out (default) | per split | kept |
|---|---|---|---|---|
| HCN1 cytoplasmic domain (C4, PDB 5U6O, 4.5-3.6 Å) | 0.415 (34 s) | +0.034 (42 s) | +0.031 / +0.037 / +0.034 | 9, 9, 9 |
| CB1 receptor (PDB 6N4B, 4.5-3.6 Å) | 0.386 (47 s) | +0.011 (53 s) | +0.021 / +0.007 / +0.006 | 9, 9, 9 |
| beta-galactosidase chains A + B (PDB 6CVM, 4.0-3.2 Å) | 0.511 (18 s) | +0.007 (18 s) | +0.005 / +0.007 / +0.009 | 1, 1, 1 |
| Plasmodium falciparum 80S ribosome, small subunit (fitted model, 4.5-3.6 Å) | 0.416 (861 s) | +0.008 (846 s) | +0.004 / +0.011 / +0.010 | 1, 4 / 1, 1 / 4 |

On the ribosome's small subunit the exponent kept depends on the split and the run: in the first iteration that chooses, the
scores of exponents 1 and 4 differ by less than 0.001, and repeated runs on one split kept 9 in some and 1 in others.

The pure-noise and phantom checks of tests/test_refine_honesty.py, with local searches only and the alignment circle as
LocalRefine runs, passed 12 of 12 on three seeds for the held-out choice and for neither option. With density-modified
references as well (measured on one half split: HCN1 +0.036, CB1 receptor +0.019, beta-galactosidase +0.027, ribosome
+0.016 over neither) they passed 8 of 12 (density-modified references alone: 11 of 12; pure noise read 14.8-14.9 Å
against the 15 Å bar), so `ref_denmod` stays off by default in LocalRefine.

## The algorithm

1. Read the starting poses and half sets (from a SymExpand job: one row per symmetry copy, each image loaded once),
   load the particles and Fourier-crop them to the working box.
2. Choose the reference map (`reference_class`, else the class most particles are in), resample it and the focus mask
   to the working pixel size, compute the mask's centre of mass and radius, and the fulcrum.
3. Subtract the consensus outside the mask from the loaded spectra (`subtract`; skipped for the particles of a Subtract
   job, which are already subtracted, and for symmetry-expanded rows, which share one image).
4. Move to the focus frame: map and mask rolled by $-c$ and cut to the working box around the fulcrum; shifts
   $t + (A c)_{xy}$. Warn if more than 1 % of the mask falls outside that box.
5. Start from the map times the focus mask, scaled to the data by least squares; or, when the poses come with the half
   maps they were refined against, each half set from its own half map.
6. Refine for `n_iter` iterations: local search on the grid around each pose within the limits, the priors added to
   every hypothesis' score, sub-pixel shifts, optional marginalisation and contrast scales; reconstruction of each
   half; references masked by the focus mask (static) or by a mask made from the region's map every iteration finer
   than 15 Å, inside the focus mask (dynamic); optional density-modified references and local regularisation.
7. Measure the FSC of the region's halves in the focus mask, corrected by phase randomisation (Chen et al. 2013;
   [[fsc]]) from the first
   shell where the masked FSC drops below 0.95, and the same FSC of the consensus half maps cut and masked the same
   way: the region's resolution before and after. The phase randomisation starts at a masked threshold here, not where
   the unmasked FSC falls to 0.8: the unmasked FSC is that of the whole particle, and with a focus mask the corrected
   curve would dip for a few shells past that point and could cross 0.143 early.
8. Roll the maps back into the consensus frame and box (they overlay the input map; VolumeTools `composite_map`
   stitches several regions), write the poses in the consensus frame, and sharpen in the focus mask.

## In the code

The fulcrum, from the setting: the mask's centre of mass, the box centre, a point measured from the map's corner, or
another mask's centre. A point's convention is voxel $i$ at $i$ times the pixel size from the corner, as ChimeraX
places a map at the origin.

{{code celeris.subtract.fulcrum_centre}}

The move to the focus frame is a roll on the voxel grid (whole voxels, so it is exact) and a cut; the inverse puts the
maps back into the consensus box at the end.

{{code celeris.subtract._roll_crop}}

{{code celeris.subtract.RecentredFrame.shifts}}

The in-memory subtraction: three passes over the 2,000 sample particles (the per-shell scale $g$ with a three-shell
running mean, the residual noise per shell, the spread of the per-particle scales), then the pass that shrinks each
$\hat{a}_i$ toward the median and subtracts in place.

{{code celeris.subtract.subtract_loaded}}

The Gaussian pose priors: the angle from the trace of $A A_0^T$, the shift distance, and the recentring of both the
prior and the hard limits. `self.w` is the $1/2f$ of the model.

{{code celeris.abinitio.PosePrior}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `fulcrum` | mask | The rotation centre: mask (the focus mask's centre of mass), box (the box centre), a point `x, y, z` in Å (or `x, y, z px`) from the map's corner, or `mask NNN` (the centre of another MaskCreate job's mask, for example a hinge between two domains). A turn about the wrong point is mostly a shift. |
| `max_angle_deg`, `max_shift_a` | 20°, 10 Å | Hard limits on the change from the input pose; the shift limit applies to the fulcrum's projected position. |
| `prior`, `prior_angle_deg`, `prior_shift_a` | on, 1°, 1 Å (0.5°, 0.5 Å for symmetry-expanded copies) | Gaussian priors on the change (0: a third of the limit). On expanded copies of one subunit of four symmetric assemblies 0.5° scored above 1° in every case ([[symmetry-relaxation]]). Wide priors let a rigid region's poses scatter: for the lower domain of INX-6 (EMPIAR-10291) the map-model FSC against PDB 6KFH (4.5 to 3.5 Å) was 0.449 at the consensus poses, 0.343 with a 2° prior and 0.304 with 6.7°. Raise it to the motion expected of a flexible region (for a simulated hinge turning up to 25°, 10°). |
| `recentre_angles`, `recentre_shifts` | off, off | Centre the priors and limits on each iteration's start instead of the input pose. |
| `subtract` | on | Subtract the consensus outside the mask first. Without it the region's references are fitted to whole particles: the cytoplasmic domain of HCN1 (EMPIAR-10081) fell from 4.1 Å to 8 to 10 Å. |
| `mask` | static | static (the focus mask as given) or dynamic (made from the region's map every iteration finer than 15 Å, inside the focus mask). |
| `mask_tighten` | off | With `mask` dynamic, how that mask follows the resolution, as in [[refine3d]]. |
| `sym` | C1 | The point group imposed on the region (C1 for symmetry-expanded copies). |
| `n_iter` | 8 | Iterations; there is no early stop. |
| `res_start_a` | 0 | The first alignment resolution (0: the input map's, at least 8 Å). |
| `max_res_a` | 0 | The finest resolution loaded (0: Nyquist). |
| `step_deg`, `min_step_deg`, `n_local` | 0, auto, 1 | The first angular step (0: from the starting resolution and the region's reach), the finest step (auto: 0.3°) and the local grid's half-width. |
| `limit_tilt_deg`, `limit_tilt_min_deg`, `limit_tilt_max_deg` | 0, 0, 0 | The views searched, as in [[refine3d]]; a starting pose outside moves to the nearest edge and the angle limit applies about it. |
| `diameter_a` | 0 | The mask diameter for the particle images (0: from the particles; the region's size for a re-centred Subtract job). |
| `ref_denmod`, `ref_denmod_from_a`, `ref_denmod_strength` | off, 6 Å, 1 | Density-modified alignment references of the region ([[densitymodify]]), with the focus mask (or the dynamic mask inside it) as the envelope, from this resolution on, each half from its own data ([[refine3d]]; the noise level from the two halves' FSC in the focus region). Map-model FSC in the region, HCN1 cytoplasmic domain (C4, PDB 5U6O, 4.5-3.6 Å, three half splits): 0.422 with it, 0.415 without it. |
| `local_reg` | on | Local regularisation of the region's references, with the noise measured outside the particle's sphere ([[localreg]]). The `local_reg_*` options of [[localreg]] (among them `local_reg_rho_max` with `ref_denmod`) apply except `local_reg_noise`, which this rule replaces. |
| `local_reg_choose` | auto | heldout: the gain exponent chosen among 1, 4, 6 and 9 by held-out particles of each half (above); fixed: `local_reg_power`; auto: heldout while `local_reg_power` is -1 (its LocalRefine default; with fixed, -1 means 1), else that exponent. |
| `insertion`, `marginalize`, `soft_final` | best, 0, 0 | How each particle goes into the map, as in [[refine3d]]: the best pose, its K best poses weighted, or soft final iterations. |
| `particle_scale` | off | A contrast scale per particle, fitted every iteration. The **High resolution** preset sets it with `marginalize` 4 and `ref_denmod`, at about 1.4 times the time. |
| `particle_weights`, `particle_weights_from_a` | off, 4 Å | A relative B-factor per particle, as in [[refine3d]]. |
| `subpixel` | on | Shifts between grid points. |
| `prior_centre` | origin | The priors' centre: the poses the first local refinement of a chain started from (each local refinement records them), or this job's input poses. A local refinement restarted from another one's poses keeps the same priors; with the priors about each job's input, poses wandered further every time. HCN1 (EMPIAR-10081) copies of subunit A refined four times in a row, half-map FSC 4.5 - 3.6 Å in the subunit: 0.480, 0.462, 0.444, 0.430 about the input; 0.480 every time about the origin. |
| `height_defocus`, `height_sign` | off, 1 | Each particle's defocus moved by the height of the focus mask's centre along the beam at its pose, as localized reconstruction does ([[subparticles]]); symmetry-expanded copies then read their image once per copy. On expanded copies, map-model FSC of one subunit: beta-galactosidase (EMPIAR-10204, 6CVM, 3.5 - 2.8 Å) 0.523 off, 0.536 on, 0.518 with the sign reversed; HCN1 (EMPIAR-10081, 5U6O, 4.5 - 3.6 Å) 0.555 off, 0.546 on. Not better on every case, so off. `height_sign` −1 reverses the sign of the height, which fits better on a map of the wrong hand. |
| `drop_frac` | 0.1 | The share of worst-fitting particles left out of each reconstruction. |
| `noise_model`, `noise_start`, `noise_groups` | residual, off, off | The noise spectrum, as in [[refine3d]]. |
| `regulariser`, `wiener`, `pad`, `grid_correct` | fixed, 0, 0, off | How the half maps are solved and padded ([[reconstruct]]). |
| `align_res_factor`, `local_reg_mask_floor` | 1, 1 | A wider alignment band; the micelle weighting of the reference (with `local_reg`). |
| `pose_fine`, `pose_window`, `soft_mass`, `soft_max`, `pose_temperature` | 1, 1, 0, 1024, 0 | Experimental search and insertion options, as in [[refine3d]]. |
| `ewald` | off | Ewald sphere correction of the last reconstruction: off, +1, −1, both, auto ([[reconstruct]]). |
| `sharpen`, `local_res`, `mtf`, `mtf_apix` | on, on, empty, 0 | Sharpening in the focus mask and local resolution ([[sharpen]]). |
| `reference_class` | 0 | Which class map to start from when the reference job has classes (0: the largest). |
| `save_iterations`, `keep_duplicates`, `gpus`, `scratch` | off, off, auto, auto | Per-iteration records, duplicate handling, GPUs and the scratch copy, as in [[refine3d]]. |

The refinement settings `prior_deg`, `prior_a` and `relax_sym` of the other refinements are refused here: LocalRefine
has its own priors and limits (above), and a pose's symmetry copies lie outside them. For a mask over a whole symmetric
assembly, symmetry relaxation is Refine3D's `sym_relax`; for one subunit, a SymExpand job gives the copies.

## Reading the results

- **Focused against consensus.** The key number is the region's corrected FSC in the focus mask (`resolution_a`)
  against the consensus half maps measured in the same frame, box and mask (`consensus_region_resolution_a`);
  focus_fsc.png draws both curves. `focus_fsc_band_mean` is the mean FSC from 1.5 times the consensus region's
  resolution up to it: one number for small differences, steadier than the 0.143 crossing.
- **Did the region move?** `angle_change_deg_median`, its 90th percentile and `shift_change_a_median` say how far the
  poses went. A region that is rigid with the rest moves a fraction of a degree. A large share at the limits
  (`at_angle_limit`, `at_shift_limit`) means the limits or priors hold the poses back, or that the poses wander in
  noise, which a focused FSC worse than the consensus's would show.
- **"The consensus FSC in the focus mask rises again"**: the mask's edge cuts through density of the consensus map;
  that correlation is not removed by phase randomisation, so the consensus number reads too good. A softer edge, or a
  mask that follows the density, gives a fair comparison.
- **Fulcrum warnings**: the fulcrum was moved onto the symmetry axes, or part of the mask lies outside the box around
  the fulcrum (the region is cut; choose a fulcrum nearer the mask's centre, or a larger box).
- The poses are written in the consensus frame, so the job's particles can go on to Class3D, CtfRefine or another
  refinement; `fulcrum_x_a` / `fulcrum_y_a` hold the fulcrum's projected position in each image.

## Pitfalls

- **A focused map worse than the consensus** usually means too little signal in the region for its own alignment,
  priors that are too wide, or subtraction turned off.
- **A mask that cuts density.** The subtraction removes what lies outside the mask; a mask edge through the region
  leaves part of it subtracted. Make the focus mask with a soft edge around the whole region ([[maskcreate]]).
- **The wrong fulcrum.** A fulcrum far from the region makes turns into shifts that the shift limit then stops.
- **Comparing with Refine3D's numbers.** The region's resolution is measured in the focus mask with its own
  correction rule; compare it with `consensus_region_resolution_a`, not with the consensus refinement's global number.

## References

{{refs bai2015 ilca2015 chen2013}}
