# Refine3D: gold-standard 3D refinement

## In plain words

This is the step that makes the detailed 3D map. It begins with a coarse map and a stack of particle pictures, and it
needs to find out, for every picture, from which side it was taken and where exactly the protein lies in it.

It does so in rounds. Each picture is compared with views of the current map from many sides, and the best match gives
its direction. With all directions a new and slightly better map is computed ([[reconstruct]]), and the next round
starts from it. The better the map, the more exactly the pictures can be placed. Throughout, the pictures are kept in
two separate halves that never see each other's map, so that the program cannot fool itself: only what both halves
find on their own counts as real ([[fsc]]).

{{demo sides "A refinement in three steps. The 100 pictures of beta-galactosidase (PDB 5A1A) are simulated with little noise, and everything is computed in your browser. The rough map is the true one blurred to about 100 Å. Each picture is also turned within its plane, which the program finds at the same time. Left out here: the two separate halves of the data, the position of the protein in the picture, and the defocus."}}

Three steps:

1. **Find the side.** Choose the view that looks like the picture. The program does the same, only with thousands of
   views instead of six.
2. **Build a new map.** Every picture is put on the side from which it was taken. One picture says nothing about the
   depth; many together fix the shape.
3. **Repeat.** The new map has more detail, so the next comparison is more exact. With the rough map a picture is
   typically 10° off its true direction, and after three rounds 4°.

### In more depth: the search and the slices

Real pictures are much noisier, and often several directions fit almost equally well. The next figure shows this, and
how the program puts pictures together: it takes each apart into waves, which fill a slice through a ball ([[fourier]],
[[reconstruct]]).

{{demo refine "How one picture finds its place in a 3D refinement. The 600 pictures of beta-galactosidase (PDB 5A1A) are simulated, and everything is computed in your browser. The globe holds every direction from which the map can be seen: the brighter, the better the map looks like the picture from there. The colours are softened, so that directions with a score close to the best one stay visible. Click the globe to try a direction yourself, or drag it to turn it. Below, the picture is taken apart into waves and becomes a slice through the centre of a ball; the yellow pin is the same direction as the ring on the globe. The start is a map blurred to about 100 Å. Refine3D also searches for the position and takes the defocus into account, and it mostly searches near the direction it already knows."}}

Five things to try:

1. **Press "Watch one picture".** The map is turned to one direction after another and compared with the picture, and
   the globe fills with the scores. The best direction then decides how the slice lies in the ball: at a right angle
   to the pin.
2. **Press "All pictures: one round".** Every picture finds its direction in the same way and adds its slice. When the
   ball is full, it is turned back into a map ([[reconstruct]]), and the next round compares with that.
3. **Watch the globe from round to round.** The first map is a blob that looks much the same from many sides: about 21
   of the 183 directions score close to the best one for a typical picture. After one round 5 are left, and after three rounds 2. A better map
   gives clearer directions, and clearer directions give a better map.
4. **Show the picture "As compared".** In the first round only the coarsest detail counts, and the noise is mostly
   gone. Finer detail is added only when the two halves of the data agree on it.
5. **Choose strong noise, and then 60 pictures.** With strong noise about three in ten pictures never find their
   direction, and the map stops near 32 Å. With only 60 such pictures it stops near 51 Å.

## The problem

Every particle image is a noisy projection of the same 3D map at an unknown orientation $A_i$ (a rotation) and an
unknown in-plane shift $t_i$. If the map were known, each pose could be found by comparing the image with the map's
projections; if the poses were known, the map would follow by back-projection ([[reconstruct]]). Neither is known, so
**3D refinement** improves the two in turn: the poses against the current map, a new map from the new poses, and
again, until they no longer change. It turns an ab initio model ([[initialmodel]]) or a 3D class ([[class3d]]) into a
high-resolution map, and the poses it finds are reused by CtfRefine, Polish, LocalRefine, Subtract and every job after.
Three dangers come with the alternation. Noise can build up into the map when each image is aligned to a map that
already contains that image (overfitting; in the extreme, structure "found" in pure noise, Henderson 2013). A pose can
sit in the wrong place on the sphere of orientations and never get out by small steps. And the search is expensive: a
few degrees over the whole sphere, times all in-plane angles, times shifts, is millions of hypotheses per image, for
$10^5$ to $10^6$ images. This page describes how Refine3D estimates the poses and the map, keeps the two half sets
independent, and controls the cost of the search.

## The idea in simple terms

Think of a sculptor who has many blurred photographs of an object, each taken from an unknown direction. With a rough
model in hand, the sculptor holds each photograph up to the model and turns the model until its silhouette matches
best; that gives every photograph a direction. From all the photographs at their directions a sharper model is
carved, and the photographs are matched again against it. Early on, only the coarse shape is trusted, so the
comparison uses only coarse detail and the turns are large; as the model sharpens, finer detail enters the
comparison and the turns become smaller. Two sculptors each work from half of the photographs and never look at each
other's model, so that where their models agree, the agreement comes from the photographs and not from a shared
guess ([[fsc]]).

The picture leaves out three things the sections below add: the photographs are mostly noise, so each match is a
probability rather than a certainty; every photograph is blurred differently by the microscope ([[ctf]]); and the
search is local, around each particle's current direction, with occasional searches over the whole sphere for the
particles that fit worst.

## The model

### Image formation and the score

In Fourier space ([[fourier]], [[projection]]), image $i$ is a CTF-modulated central slice $P_A V$ of the map, scaled
by a per-particle contrast $a_i$, shifted, plus Gaussian noise of variance $\sigma^2(k)$ per frequency shell:

$$X_i(k) = a_i\, c_i(k)\, e^{-2\pi i\, k \cdot t_i}\, (P_{A_i} V)(k) + N_i(k)$$

Here $k$ is a 2D spatial frequency (Å⁻¹), $c_i(k)$ the CTF of image $i$ ([[ctf]]), $V$ the 3D Fourier transform of the
map and $P_A$ the central slice of $V$ perpendicular to the viewing direction of $A$. A pose hypothesis $(A, t)$ is
scored by

$$s_i(A, t) = a_i \sum_k w(k)\, \mathrm{Re}\left( \bar{X}_i\, c_i\, e^{-2\pi i k \cdot t}\, P_A V \right) - \frac{a_i^2}{2} \sum_k w(k)\, c_i^2\, |P_A V|^2$$

with $w(k) = 1/\sigma^2(k)$, summed over the alignment band, the coefficients on the $k_x = 0$ column of the half
spectrum counted with half weight. This is **half** the complex-Gaussian log-likelihood ([[likelihood]]; Celeris's 2D
classification uses the full one). It does not change which pose wins, but it changes any probability made from it:
the pose weights are $\exp(2 s / T)$ at a temperature $T$ against the full likelihood, so $T = 1$ is the posterior of
the full likelihood and the default, $\exp(s)$, is the posterior tempered at $T = 2$ (`pose_temperature`, experimental,
sets $T$; 0 keeps 2). The thresholds "better by 3" below are in these half units.

**Noise.** $\sigma^2(k)$ is the mean residual power $|X_i - a_i c_i e^{-2\pi i k \cdot t_i} P_{A_i} V|^2$ at the best
poses, per shell, updated every iteration (`noise_model` residual). The first iteration has no residual yet and uses
$\sigma^2 = 1$ (white).

### Hard and soft poses

By default each particle takes its best pose on the local grid around its current one, and each half map is built
from those poses alone, one insertion per particle and iteration (**hard** poses). Maximum-likelihood refinement in the
full sense integrates over all poses with their posterior weights (Scheres 2012a). Refine3D's soft forms, chosen
through `insertion`, integrate only over the hypotheses the local search evaluates, the grid around each particle's
current pose: each image inserted at its K best grid points (top4: `marginalize` 4), or one final iteration in which
each particle is inserted at the fewest grid points that hold 99 % of its posterior on that grid (final: `soft_final`
1), with the weights

$$\gamma_{ik} = \frac{\exp s_i(A_k, t_k)}{\sum_{k^{\prime}} \exp s_i(A_{k^{\prime}}, t_{k^{\prime}})}$$

where $k$ runs over the evaluated grid points only, renormalised over those kept, at the default temperature $T = 2$
above. Posterior mass at orientations or shifts outside the grid is not represented: a posterior wider than the grid
is cut at its edge (the iteration history records the share of mass on the grid's outermost rotations and shifts,
`edge_mass`).

### Per-particle contrast and weights

**Contrast.** With `particle_scale` (on), $a_i$ is the least-squares scale of the image to its best projection,
re-estimated every iteration, normalised to median 1 and kept within 0.2 to 5. Ice thickness and dose change a
particle's contrast; without $a_i$ a faint particle prefers views whose projections are weak.

**Weights.** With `particle_weights` (off), each particle also carries a relative B-factor $B_i$ (Å²): its signal is
modelled as $a_i e_i c_i P_A V$ with the envelope $e_i(k) = \exp(-B_i |k|^2 / 4)$. A particle whose high-resolution
signal fades early (pose error, motion, thick ice) then adds little at high frequency, in the reconstruction and in the
pose scores alike. $B_i$ is fitted against a reference that never holds the particle: each half set is split into two
random quarters, each quarter is reconstructed alone, and a particle is scored against the other quarter of its own
half. With per-shell sums

$$X_{is} = \sum_{k \in s} \frac{\mathrm{Re}(\bar{x}_i c_i P)}{\sigma^2_s}, \qquad W_{is} = \sum_{k \in s} \frac{|c_i P|^2}{\sigma^2_s}$$

over shells $s$ finer than 30 Å, the log-likelihood gain of $(a, B)$, maximised over the scale $a \geq 0$, is

$$L_i(B) = \frac{\max(0, \sum_s e_s(B) X_{is})^2}{\sum_s e_s(B)^2 W_{is}}$$

evaluated on a grid of B from −200 to 600 Å². One particle's curve is flat over a wide range, so $B_i$ is shrunk toward
the population: the distribution of B over all particles is estimated as a nonparametric maximum-likelihood prior
(Kiefer and Wolfowitz 1956) and $B_i$ is the posterior mean, relative to the median particle. Each half set estimates
its own noise and prior, so the halves stay independent. A particle of pure noise has a flat curve and keeps the
population's value: the weights do not remove junk.

### The map: back-projection and regularisation

Each half map is solved per Fourier voxel $q$ as in [[reconstruct]]:

$$\hat{V}(q) = \frac{\sum_i w_{iq}\, a_i\, c_i\, X_i^{\prime}}{\sum_i w_{iq}\, a_i^2\, c_i^2 + \lambda(|q|)}$$

with $X_i^{\prime}$ the image with its shift removed and $w_{iq}$ the interpolation weight of image $i$ at voxel $q$.
`regulariser` fixed (default) sets $\lambda$ to 2 % of the shell's mean weight, a small damping of poorly sampled
voxels; `wiener` above 0 uses the maximum a posteriori term of Scheres (2012a) with that value as its regularisation
parameter ([[reconstruct]] has both). Refine3D and
the other single-particle refinements solve their maps this way: numerator and weight accumulated by trilinear back-projection into a padded grid,
then divided voxel by voxel. With the fixed regulariser (the default) the FSC enters only after the solve, in the
per-shell weighting of the references and of the final map (or in local regularisation, below); with `wiener` it
also sets $\lambda$ in the solve. An iterative least-squares solver with a matched projector
(`celeris/reconstruction_cg.py`) exists for experiments only; no job uses it.

### References: what each half aligns against

The solved half maps are not yet filtered by their signal-to-noise ratio. By default (`local_reg` on) each half map is
regularised region by region before it becomes an alignment reference: every band of every region is weighted by its
own local signal-to-noise ratio, estimated from that half alone ([[localreg]]). With `local_reg` off, each half is
weighted per shell by the figure of merit

$$C(k) = \sqrt{\frac{2\, \mathrm{FSC}(k)}{1 + \mathrm{FSC}(k)}}$$

(Rosenthal and Henderson 2003; [[fsc]]). Either way the reference is masked and cut at the alignment shell. With the
dynamic mask (`mask` auto) each half's reference is masked by a mask made from that half's own map, its soft edge at
least 1.5 times the current resolution wide. One mask from both halves, multiplied into both references, gives them
shared content past their own FSC: refined that way, simulated pure-noise particles from a 15 Å start report a finer
resolution than the start allows. Two measures together remove this: the mask per half, and a second
phase-randomisation of the corrected FSC from the shell where the unmasked FSC falls below 0.143, which takes out the
correlation a tight mask carries past that crossing ([[fsc]]). With both, the same particles (box 64) report no
resolution finer than 14 Å, with and without local regularisation (measured by
tests/test_refine_honesty.py::test_noise_with_the_dynamic_mask_reports_nothing_past_the_start). A static or user
mask is shared by both halves as given. The cut is at

$$k_{al} = 1.15\, \frac{L}{d} + 3$$

in cycles per box, with $L$ the box in Å and $d$ the current resolution: somewhat past the resolution, because a band
that stopped exactly at it would keep the resolution from improving. Each half set aligns only against its own half's
reference, so no image ever sees the other half's noise.

## Gold-standard halves

Each particle keeps one half set for its whole history ([[fsc]], "Gold-standard half sets"; Scheres and Chen 2012).
When the poses come from a refinement that made half maps, the particles keep that refinement's halves and each half
starts from its own half map. Otherwise both halves start from the one reference, low-passed to `res_start_a`; they then
share signal up to that band, and the job's half-set record says so (the FSC is independent only past it). When the
halves have to be made again at the poses (pieces of one filament in both inherited halves, a SymExpand that split
its copies anew), the poses were aligned against references holding both new halves: both halves then start from the
one reference low-passed to 18 Å, or to `res_start_a` if coarser, and the record says that the resolution is
measured from that coarse common start. Filament
segments put a whole filament in one half, and duplicates (particle centres closer than the duplicate distance) are
removed before the split: one particle picked twice into both halves would correlate them.

### Why the halves are kept apart: a smiley made of noise

{{demo bias "Every image is turned and moved until it fits the reference best, and all are averaged. This is one step of a refinement, in two dimensions. Set to only noise, the images come from a random number generator and hold nothing else."}}

This is the best-known trap in cryo-EM. Three things to try:

1. **Add images of pure noise.** The smiley appears, although it is in none of them. Each image was placed where its
   noise happened to look most like a smiley, and the average collects these accidents.
2. **Take the protein as the reference, still with noise.** The average now looks like a protein. A map that looks
   like what you expected proves nothing by itself.
3. **Put the protein into the images.** Now the average is real, and the likeness to the reference alone could not
   have told you. What can is detail that was not in the reference. This is why a refinement starts from a blurred map
   and why its two halves are kept apart.

## The search

### The local grid and the step schedule

Around each particle's current pose the local search scores a small grid: rotations of $-1, 0, +1$ steps about the
$x$ and $y$ axes of the image (tilts of the viewing direction) times three in-plane angles, 27 rotations for `n_local`
1, each with a $3 \times 3$ grid of shifts whose spacing follows the angular step (one pixel per 3° of step, at least a
quarter pixel). With `subpixel` the shift moves between grid points to the peak of a quadratic fitted to the nine
scores. The first step is

$$\Delta\theta_0 = \max\left(1°, \frac{180°}{\pi} \frac{d_0}{D}\right)$$

with $d_0$ the starting resolution and $D$ the particle diameter: the angle by which a turn moves the particle's edge by
one resolution element. Once fewer than 30 % of the particles move off their grid centre the poses have **settled**,
and the step halves every iteration down to `min_step_deg`. At the finest step, an iteration in which fewer than 15 %
of the particles move ends the refinement early, unless a global or rescue iteration is still to come.

{{figure angular-sampling "The two grids of the orientation search. Left: the viewing directions of a global search, near-uniform on the sphere (a Fibonacci grid), at steps of 15° (183 directions) and 7.5° (733 directions), upper half; each direction is combined with in-plane angles at the same step. Right: the out-of-plane tilts of the local search about the current pose for `n_local` 1 (−1, 0 and +1 steps about the image's x and y axes) at steps of 4°, 2° and 1°, as the step halves once the poses settle; each tilt is combined with three in-plane angles and a 3 × 3 grid of shifts. Computed with `celeris.abinitio.sphere_directions` and `celeris.abinitio.local_rotations`."}}

**The finest step.** With `min_step_deg` auto the finest step is 0.5°, unless a pass at it shows the poses to be more
precise than the grid. The precision is read from the median particle's posterior over the local grid, as a standard
deviation per rotation axis in grid steps,

$$\sigma_g = \sqrt{\frac{1}{3}\sum_{a} \left(E[g_a^2] - E[g_a]^2\right)}$$

which is 0.82 for a flat posterior over the $3 \times 3 \times 3$ grid. Below 0.4 the finest step is halved once more,
to 0.25°. On apoferritin (EMPIAR-10216, 15,514 particles, O) the posterior at 0.5° was 0.29 steps, and 0.25°
raised the map-model FSC (PDB 7A4M, 2.4 to 1.9 Å) from 0.696 to 0.701; on beta-galactosidase (EMPIAR-10204, 4,452
particles, D2, 2.95 Å) it was 0.52, and a finer step lost 0.003 to 0.005. The ratio $d/D$ was 0.71° on both sets, so
a rule on it could not have separated them ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refine3d-runs.md)). Search limits, pose priors, view limits and several models narrow the
posterior for reasons other than the data's precision; with any of them auto keeps 0.5° and the summary says why.

### Searches over all orientations

A local search cannot leave a wrong basin: a particle placed at a symmetry-related or neighbouring view stays there.
Two searches cover one asymmetric unit of the point group ([[symmetry]]) instead:

- **Rescue** (`rescue_iters`, iterations 2 and 4): the worst-fitting share `rescue_frac` of the particles (all, by
  default; fit judged against particles of similar defocus) is searched over all orientations at `rescue_res_a` (30 Å)
  and shifts of ±`rescue_shift_a` (30 Å). The 16 best distinct hypotheses (`rescue_topk`) are polished at about 12 Å,
  the best 3 at 8 Å or the current resolution, and the pose found replaces the current one only when it scores better
  by 3 than the current pose polished the same way. On HCN1 (EMPIAR-10081, 39,352 particles, C4) the share of particles
  more than 20° from cryoSPARC's poses was 13 % with the rescue against 29 % without it, and the resolution 4.38 Å
  against 4.62 Å ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refine3d-runs.md)). The
  search over all orientations computes its cross terms on the GPU's TF32 tensor cores (inputs rounded to a 10-bit
  mantissa, sums in single precision). It only lists candidates: the polish scores them again in single precision
  before any pose is taken. On EMPIAR-10489 at 30 Å the best candidate was the same as with single
  precision throughout for 99.98 % of the particles, at 1.11 instead of 1.81 ms per particle ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refine3d-runs.md)).
- **Late rescue** (`late_rescue_iters`): the same search over all orientations at 12 Å with shifts of ±6 Å, but the 16
  best hypotheses are polished and decided at the current resolution rather than at 8 Å, where close views tie. A
  refinement from a map alone (no poses job, not helical) runs late rescues at iterations 5 and 7 over every particle
  when `late_rescue_iters` is empty and `late_rescue_auto` is on (off by default); a refinement from poses runs none
  unless they are set.
- **Global search** (`global_iters`, off unless the start has no poses): every particle is compared with every
  orientation of the asymmetric unit at `global_res_a` (12 Å) and takes the global pose only when it scores better by 3.

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

## The algorithm

1. **Inputs.** The particle images, the poses job (orientations, shifts, half sets) and the reference map. Without a
   poses job and without a reference, a start map is made ab initio from `start_particles` (50,000) random particles,
   as InitialModel does. With `search_new`, particles that have no pose search all orientations first: when each half
   set starts from its own half map, each such particle is searched against its own half set's map, so the two half
   sets stay independent from the first iteration.
2. **Load.** The images are loaded once for all iterations at the working box (Nyquist, or `max_res_a`), with a soft
   window at the box edge rather than a mask at the particle: the CTF spreads high-resolution signal outside the
   particle. Alignment reads them
   through a soft circle of 1.5 times the particle radius.
3. **Start.** The reference is resampled to the working grid, scaled to the particles by least squares (another job's
   map has other intensity units), its symmetry axes put on the group's convention when `sym` differs from the start's
   (`align_symmetry`), and low-passed to `res_start_a` (default: the reference job's resolution, at least 8 Å; at
   least 18 Å when the half sets were made again at the poses; 30 Å without poses, or from a map reconstructed from particles whose resolution is at least 1.5 x that start, the particle diameter divided by
   `search_res_elements`, between 8 and 30 Å).
4. **Poses from a map alone.** Without a poses job every particle is searched over one asymmetric unit of
   orientations and a grid of shifts around the extraction centre (`global_shift_a`); the 8 best distinct hypotheses
   per particle are polished at the first iteration's band and the best kept.

Then the iterations, each in this order:

5. **Reconstruct** both halves by back-projection, each GPU with its own accumulators; symmetry is applied once to the
   accumulators, not by inserting every image $|G|$ times. Solve them with the regulariser.
6. **Mask and FSC.** From 15 Å on, a solvent mask is made from each iteration's map (`mask` auto: the halves' average,
   low-passed, thresholded at 5 noise standard deviations measured from the halves' difference); the FSC in it is
   corrected by phase randomisation (Chen et al. 2013; [[fsc]]). Its 0.143 crossing sets the next alignment band.
7. **References**: each half locally regularised (or FSC-weighted), cut at $k_{al}$ and masked (with `mask` auto, by
   a mask of that half's own map); optionally density-modified (`ref_denmod`).
8. **Global and rescue searches** in the iterations that have them.
9. **Local search** around each particle's pose on the grid above.
10. **Bookkeeping.** New poses, the fit (normalised correlation at the best pose), the contrast scales, the noise
    spectrum from the residuals, and how far the poses moved.
11. **Step.** Settle, halve, stop, as in "The search".
12. **Final reconstruction** to one Fourier pixel below Nyquist; the map is the halves' average, FSC-weighted, in the final mask. The job then
    reports the FSC set ([[fsc]]: corrected, tight, loose, spherical, unmasked), the directional FSC, the view
    distribution, and by default sharpens the map and computes its local resolution with its own mask ([[sharpen]],
    [[masks-sharpening]]).

## Options for difficult data

### Local regularisation and micelles

A single FSC filter treats a rigid core and a flexible loop or a detergent belt alike: the reference keeps the
disordered region's noise. Local regularisation ([[localreg]]) weights every band of every region by its own local
signal-to-noise ratio, from each half alone. On five public data sets, with the same particles and start, the defaults
with `local_reg` against without it raised the map-model FSC (mean over the top band) on HCN1 from 0.525 to 0.641, on
CB1 (EMPIAR-10288) from 0.481 to 0.579, on beta-galactosidase from 0.521 to 0.529, on T20S (EMPIAR-10025) from 0.614 to
0.624 and on INX-6 (EMPIAR-10291) from 0.470 to 0.474, at 1 to 14 % more time ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/localreg-development.md)).

A micelle or nanodisc holds low-resolution density that pulls the alignment toward itself. `local_reg_mask_floor`
below 1 multiplies the reference's mask by $f + (1 - f)\,\phi$, with $f$ the floor and $\phi$ each region's signal
fraction (the mean local gain of the bands between twice the resolution and the resolution), so that the micelle weighs
less in the pose search. Each reference uses its own half's signal fraction. `align_res_factor` above 1 widens the
alignment band.

At the first iteration finer than 6 Å with a solvent mask, `membrane` auto measures each half map on its own: the
share of the mask whose signal fraction in that half is below 0.25. A half with at least 20 % gives its own alignment
reference a floor of 0.6 and its own particles the wider alignment band of the **Membrane or flexible** preset
(`align_res_factor` 2, also the band its reconstruction is inserted to) for the rest of the run. The other half's map
does not enter that decision, so the two halves stay independent. When the halves decide differently, the pose search
runs once per half, each in its own band (all particles are scored in each pass and each half keeps its own
particles' results), which roughly doubles its time. `membrane` on sets the floor and the band from the first
iteration. Only settings left at their defaults change.

With an earlier rule that averaged the two halves' fractions and switched the floor and the band together, HCN1, CB1
and INX-6 (in a nanodisc) were detected (27.5 to 30.3 % of the mask at 5.4 to 5.6 Å), beta-galactosidase and T20S were
not (2.6 % and 0.0 %); on the detected sets the map-model FSC rose from 0.641 to 0.669 (HCN1) and from 0.579 to 0.590
(CB1) and was unchanged on INX-6, at 1.4 to 1.9 times the time
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/localreg-development.md)).

The detection does not tell whether the weighting will help. On EMPIAR-10309 (a 137 kDa receptor - G protein complex
in a detergent micelle, 128,002 particles, C1, refined from one 30 Å start; band-1 map-model FSC against PDB 6GDG over
5.14-4.11 Å, one mask, the model docked once) `membrane` auto detected the micelle (48-57 % of the mask) and the map
read 0.237 to 0.276 in three runs, against 0.304 to 0.318 with `membrane` off. A second refinement from the same start
with `membrane` off and a fixed mask from the first refinement's map (the map low-passed to 15 Å, threshold 0.34 times
its maximum, 3 Å of ones and an 8 Å soft edge) read 0.325 and 0.309, close to RELION 5 with a solvent mask (0.315 to
0.326). With `membrane` auto the same mask read 0.224. On HCN1 a mask made the same way kept the weighting's gain
(`membrane` auto 0.696, off 0.662, 4.5-3.6 Å), so this route is a check for small micelle proteins, not a default
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refine3d-micelle-mask-route.md)).

The weight the graded mask gives a region is measured between twice the resolution and the resolution, and by
default it scales the region at every frequency. `membrane_mask_band` $m > 0$ (off by default, experimental) adds back
at low frequencies part of what the weight removes: the reference is $x\,M\,w + L_{m d}[x\,M\,(1 - w)]$, with $M$ the
mask, $w = f + (1 - f)\,\phi$, $d$ the current resolution and $L_{m d}$ a Gaussian low-pass whose amplitude is 1/2 at
$1/(m d)$. This is a gradual roll-off, not a cutoff: below $1/(m d)$ most of the removed part returns, above it a
falling share (at 4 Å with $m = 2$ and $w = 0.6$, 86 % of the unweighted amplitude at 0.10 Å$^{-1}$, 80 % at 0.125
Å$^{-1}$), and $m$ does not change the interval in which $w$ is measured. A micelle thus keeps part of its outline in
the reference. It was developed on two data sets. On EMPIAR-10309 (a 137 kDa receptor - G protein complex in a
detergent micelle, 128,002 particles), refined from one 30 Å start, the graded mask at every frequency stopped the
particles' move into the right orientation at the iteration it started: 41 % of the particles ended more than 30° from
the deposited poses, 29 % with $m = 2$, and the band-1 map-model FSC (three seeds) rose from 0.265 - 0.277 to 0.303 -
0.319. On TMEM16F in digitonin (EMPIAR-10279) it fell from 0.554 to 0.541 (0.519 without the graded mask). Two of the
three rules fixed before the runs on other sets failed: on the 26S proteasome (EMPIAR-10166, a set not used to develop it, detected at
23 %) the band-1 map-model FSC fell from 0.560 to 0.544, and on HCN1 in the regression set from 0.690 to 0.680. CNGA1 and RNA
polymerase (not used to develop it) and CB1 in the regression set were unchanged ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refine3d-membrane-mask-band.md)).

{{code celeris.abinitio.graded_reference}}

### Density-modified references

`ref_denmod` density-modifies each half's alignment reference every iteration once the refinement is finer than
`ref_denmod_from_a` (6 Å), with the density prior of [[densitymodify]] (Terwilliger et al. 2020). Each half is
modified from its own data: no map is fitted against the other half. For half map $y$ with noise $n$ and its
modification $D(y)$, the combination $w_0 y + w_1 D$ per region (the half's own protein mask and the rest of its solvent
mask) and Fourier shell solves $S w = (\hat P, \hat g_D)$, with $S$ the Gram matrix of $(y, D)$ in that region and
shell and

$$\hat P = L(y, y) - E\,L(n, n), \qquad \hat g_D = L(D, y) - E\,L(z, J_D z),$$

$L$ the shell's inner product in the region, $z$ draws of the half's noise and $J_D z$ the modification's response to
them, measured by recomputing the whole modification at $y + \epsilon z$ (a Monte Carlo Stein estimate, Ramani et al.
2008). The noise comes from the half's own particles: they are split into two fixed groups of physical particles
(symmetry copies of one particle stay together), each group is back-projected by the half map's own operator (its
poses or marginalised pose weights, reconstruction weights, band and Ewald side bands), and a combination of the two in
which the signal cancels is a noise map with no signal. The groups' particle scales are shrunk towards 1 by each
scale's reliability (its estimate's variance against the spread of its half set's scales beyond it): the scales are fitted per
image against the half's own reference, and on pure noise they weight up the images that resemble it, noise that both
groups share and that a split weighted by the raw scales cannot see. On the CB1 receptor (EMPIAR-10288, three half splits) the
shrunk scales lower the map-model FSC by 0.007 against the raw ones ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refine3d-runs.md)). Each group also accumulates the squared weights of
what it inserted (with the trilinear weights squared), so the combination,
$\sqrt{(V_1 + V_2)/(V_1/d_1^2 + V_2/d_2^2)}\,(u_1/d_1 - u_2/d_2)$, has the half's own noise variance $V_1 + V_2$
at every frequency when the inserted points are independent. One image coefficient inserted more than once
(overlapping marginalised poses, symmetry copies) is correlated and $V$ under-counts it; the factor is unchanged by
an under-count common to both groups, which a random split of particles gives in expectation (on simulated noise
images with identical poses, D2 and C4 symmetry in a 24-voxel box, the sample's variance stayed within −12 % to +15 %
of the half's in shells 3 to 10; tests/test_refdenmod.py::test_noise_sample_variance_with_correlated_insertions). A frequency only one group sampled is filled with noise of the measured level (the two groups are
inserted in the same pass as the half maps, which are their sum, when the GPU has room for them, else in a
back-projection of their own; a helical half map's screw symmetry is imposed on the sample too, and a half map holding
insertions kept from earlier reconstructions (active sets) gets no sample: its noise is then measured outside the
particle). Its
spatial profile and spectrum define the draws; its level in each shell is raised, where it reads lower, to the global
gold-standard noise level $(1 - \mathrm{FSC}_k)\,L(y, y)_k$ in the particle sphere (in a local refinement, the focus
region), one number per shell from the two halves' FSC (Scheres 2012b). The split of one half's particles cannot see
noise that all of them share - the reference's own noise written back through the poses - and the gold-standard FSC
does. A shell where the combination does not beat the raw half keeps the raw half in the protein region and the raw
half times its own signal fraction in the rest of the envelope (the estimate without a modification); past the half's
own signal the map is the raw half. The trace is conditional on the noise model, masks and prefilter, which it holds
fixed. The reference is weighted per shell by the signal-to-noise ratio of the images' FSC plus the
modification's own gain, $\mathrm{odds}(q) - \mathrm{odds}(q_{\mathrm{in}})$ with $q$ and $q_{\mathrm{in}}$ the signal
fractions of the combination and of the raw half, $\mathrm{odds}(q) = q / (1 - q)$.

Only the references change: the reconstructions, their FSC and the reported resolution remain those of the images. The
gain is in the phases, so judge it against a model rather than by the half-map FSC. Against deposited models (mean map-model FSC in the model's mask; the same particles, start and settings with
`ref_denmod` off and on; three half splits of the same particles, means; pad 2, RTX PRO 4000) it raised the agreement on
beta-galactosidase (EMPIAR-10204, 4,452 particles, D2) from 0.545 to 0.553 (3.5-2.8 Å, PDB 6CVM) and on HCN1 (39k
particles, C4) from 0.691 to 0.709 (4.5-3.6 Å, PDB 5U6O). On the
cytoplasmic domain of HCN1 refined locally (C4, PDB 5U6O, 4.5-3.6 Å, three half splits; the noise level read in the
focus mask) it read 0.422 against 0.415 without it ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refine3d-runs.md)). On pure noise refined from a 15 Å start without a solvent mask the halves report no resolution past the start
(tests/test_refine_honesty.py).

### Limiting the views searched

`limit_tilt_deg` restricts the viewing directions every search may score. A pose $A$ looks along
$\mathbf{d} = A^{T} \mathbf{e}_z$ in the map's frame; its tilt $\theta$ (RELION's second Euler angle) is the angle
between $\mathbf{d}$ and the map's $z$ axis, $\cos\theta = A_{33}$. With edges $0 \leq \theta_1 < \theta_2 \leq 180°$
the allowed sets are

$$\Omega_{side} = \{\theta_1 \leq \theta \leq \theta_2\}, \qquad \Omega_{top} = \{\theta \leq \theta_1\} \cup \{\theta \geq \theta_2\}$$

A value $X > 0$ keeps side views, $(\theta_1, \theta_2) = (X, 180° - X)$; $X < 0$ keeps top and bottom views with
$(|X|, 180° - |X|)$; `limit_tilt_min_deg` and `limit_tilt_max_deg` set $\theta_1$ and $\theta_2$ separately. With a
point group a pose is allowed when any of its symmetry copies is, so the limit never excludes the symmetry mate of an
allowed view. The limit enters every score as a log prior of 0 inside $\Omega$ and $-\infty$ outside; a starting pose
outside $\Omega$ is moved along its meridian to the nearest edge and searched again over the allowed views.

### Global searches: grid and beam

The grid search scores every orientation of the asymmetric unit against every particle over the whole band: with $H$
orientations and $F$ frequencies, $HF$ products per particle. `global_method` beam searches the same objective as a
multiresolution beam search, a hierarchical alignment that keeps several candidates at each level (as in Galaz-Montoya
et al. 2016): every orientation of a grid twice as coarse is screened on the band to 12 Å, and the best 32 distinct
orientations per particle are kept. Their neighbours, at half the angular step, are scored with their best shift on
the band to 6 Å, then 4.5 Å, keeping the best 16 and then 8; a local polish at the alignment resolution keeps 2 and
then 1, and the final candidates are scored again. At each level a diversity filter keeps only candidates that are
more than an angle or a shift apart, so that the beam holds distinct poses rather than neighbours of one. Candidates
are kept by rank alone, and a pose that leaves the beam is not recovered. The number kept per level was chosen by how
often the result matched an exhaustive search. Every particle takes the pose found. `global_method` stays grid by
default.

### Annealed multi-basin marginalisation

The local marginalisation spreads a particle over poses a degree or two apart, not over distant ones; a particle in a
wrong basin (another view, a pseudo-symmetric mate, another centre) adds its density there, and the next reference
favours that basin. With `anneal_iters` $n > 0$, the first $n$ iterations finer than 6 Å give every particle up to
`anneal_k` (6) distinct candidate poses from a beam search over all orientations and shifts within
`anneal_shift_a` (30 Å), each half set against its own reference, and insert the particle at each candidate with the
weight

$$w_k = \frac{\exp\left(2(\ell_k - \ell_{\max})/T\right)}{\sum_j \exp\left(2(\ell_j - \ell_{\max})/T\right)}$$

where $\ell_k$ is candidate $k$'s score and $T$ falls geometrically from `anneal_t_start` to `anneal_t_end` (both 4).
This is the M-step of expectation-maximisation with a multi-modal pose posterior (Scheres 2012a), taken at a
temperature (deterministic annealing, Rose 1998). With `anneal_hold` (on) every later iteration scores the kept
candidates again and the particle stays inserted at each, into the final map. The option turns itself off when a
sample of 4,000 particles shows that the candidates other than the best hold less than 0.05 of a particle's weight on
average, or when the weights are nearly equal at the search (no information to share). Map-model FSC (mean over the
top band), Refine3D defaults otherwise ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refine3d-runs.md)):

| Data, start | Off | `anneal_iters` 1 |
|---|---|---|
| Beta-galactosidase (PDB 6CVM), from a map | 0.5293 | 0.5281 |
| Beta-galactosidase, from poses | 0.5287 | 0.5265 |
| CB1 (PDB 6N4B), from a map | 0.5907 | 0.6041 |
| CB1, from poses | 0.5978 | 0.6030 |
| HCN1 (PDB 5U6O), from a map | 0.6718 | 0.6945 |
| HCN1, from poses | 0.6610 | 0.6695 |

On simulated particles of a pseudo-two-fold map, with 30 % of the start poses at the two-fold mate
(scripts/anneal_truth_eval.py), the map was closer to the truth with the option at every noise level where it ran, and
the half-map FSC was at most about 0.01 more optimistic than the FSC with the truth implied. The particle table holds each particle's best candidate; for
undecided particles that best pose is often not the true one, so a job that inserts each particle once at those poses
(Reconstruct, CtfRefine, Polish) does not reproduce the weighted map.

#### Starts from a map whose poses are not decided

A refinement from a map alone begins with one global search at the start's resolution (30 Å for an imported map).
For a small particle that search can leave most poses in wrong basins, and with one pose per particle the next
reference is made from them and holds them there: later global searches find the same poses. With `anneal_iters` 0,
Refine3D therefore runs the annealed iterations by itself from the second iteration to the one before the last, the
temperature falling from 4 to 2, when the second iteration's candidate search shows the poses undecided: the median
particle's best candidate holds less than 0.2 of the way from equal weights to one pose at $T = 2$ (in a sample of
4,000 particles, or at the first search of a smaller set); at the default `n_iter` (10) the run then has 14 iterations,
annealed to the 13th, and says so in one line. Otherwise the option turns itself off there. At the second
iteration, from a map: beta-galactosidase 0.96, T20S 0.79, HCN1 0.49, CB1 0.36.

EMPIAR-10309, a set used to develop this recovery (adenosine A2A receptor, mini-Gs and Nb35 in a detergent micelle,
137 kDa, C1, 128,002 particles, box 160 Å at 1.07 Å/px, particle diameter 144 Å, start EMD-4390 low-passed to 30 Å; map-model FSC against PDB 6GDG,
mean over 5.14-4.11 Å in the model's mask; three random seeds; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refine3d-runs.md)):

| Run | Reported resolution | Map-model FSC | Time per run |
|---|---|---|---|
| One pose per particle throughout | 10.03 Å, all seeds | -0.027 / -0.025 / -0.026 | 104-144 s |
| Annealed from the second iteration, 14 iterations (the default; seed 1, twice) | 4.46 Å | 0.371 | 578-644 s |
| Annealed from the second iteration, 10 iterations | 4.72 Å, all seeds | 0.268 / 0.270 / 0.265 | 353-369 s |
| RELION 5.0.1, GUI defaults, two GPUs | 5.35 / 5.73 / 5.02 Å | 0.318 / 0.300 / 0.326 | 2,969-5,038 s |
| Reconstruction at the deposited poses | 4.59 Å | 0.633 | |

In one mask common to all maps the corrected half-map FSC crossed 0.143 at 4.62-4.64 Å for the annealed runs and
4.63-4.64 Å for RELION's at 10 iterations; the map-model FSC, which the multi-pose insertion cannot inflate, stays
below RELION's there and passes it at 14. The test keeps the annealing off on the six cases of the regression guard,
so their maps and times are unchanged.

Without the option the poses were unrelated to the deposited ones (median angular distance 135° after the best global
rotation) and other remedies left the run there: a global search in every iteration (grid or beam), no rescues, a
start at 15 or 20 Å, no solvent mask, no local regularisation, soft insertion in every iteration and 25 iterations.
From the deposited poses the same refinement held them (4.01 Å, median 3.6°). RELION 5 left the same start over 14
iterations whose global searches weigh every orientation by its posterior (its poses after the first iteration were as
far from the deposited ones as Celeris's).

### Active sets and large sets

Once the poses have settled at the finest step, further passes over every particle may or may not improve the map; the
share of particles that leave their grid centre does not tell which. With `active_set` (a share, e.g. 0.25; 0 off) each
further pass first searches a random block of that share of the particles, replaces their insertions in kept
accumulators (incremental expectation-maximisation, Neal and Hinton 1998), and measures the half maps' FSC over one
band before and after. If the gain divided by the share is above 0.001, the other particles are searched too;
otherwise the poses have converged and the hard refinement ends after the block. It runs only with one model and hard
model choice, on sets of 30,000 particles or more, and not with helical symmetry, the Ewald correction, `soft_mass`,
search or view limits, pose priors, `anti_trap` or `particle_weights` (its kept insertions would keep the old
weights). `large_set` auto turns it on at a share of 0.25 for sets of 50,000 particles or more; when one of these
excludes it, the refinement runs as without it, and the summary's `large_set` entry and the log say why. On the
153,345 beta-galactosidase particles of EMPIAR-10204 (box 320, D2) on one RTX PRO 4000 Blackwell, the defaults took a
median of 492.8 s against 514.6 s with `large_set` off (three runs each, 4.2 % less), all at 2.65 Å, with a mean
map-model FSC against PDB 6CVM (3.2 to 2.6 Å) lower by 0.0004 in the model's mask and 0.0006 in a common mask; on
90,992 CB1 particles (EMPIAR-10288) the mode re-scored no subset, since the poses did not converge before the iteration
limit ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/large-refine-speed.md)). The options
alone, in development runs on the same two sets refined from a map on one RTX 5090 (map-model FSC against PDB 6CVM,
3.2 to 2.6 Å, and 6N4B, 4.5 to 3.6 Å, in the model's mask; medians of one to four runs per arm; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/large-refine-speed.md)):

| Setting | Beta-galactosidase: time, FSC | CB1: time, FSC |
|---|---|---|
| none | 197 s, 0.6145 | 80 s, 0.5964 |
| `active_set` 0.25 | 180 s, 0.6137 | 79 s, 0.5968 (no probe ran) |
| `coarse_sample` 30,000 | 187 s, 0.6143 | 74 s, 0.5950 |

`coarse_sample` makes the iterations before the last rescue search and reconstruct from a random sample; it cost CB1
more than the spread of repeated runs and is off by default.

### Helical refinement

With `helical_rise_a` and `helical_twist_deg` set, each half map is screw-symmetrised after every reconstruction
([[filaments]]), every pose is kept within tilt, in-plane and shift priors, and whole filaments (with any filaments
they touch) stay in one half set. Symmetrisation applies the same operations to both halves, so what it adds that is not
in the data (interpolation and edge artefacts) is shared and counted as signal by the FSC; the symmetrised slab
therefore has a soft edge, the last reconstruction is symmetrised from a finer grid, and a corrected FSC that rises
again past its 0.143 crossing has its shells after the crossing left out of every resolution.

From a featureless cylinder (`helical_start` cylinder) the lattice the segments settle into depends on their random
starting rotations, and a wrong lattice can reach the same resolution as the right one. Refine3D therefore runs
`helical_start_seeds` starts (0: three from a cylinder, one from a lattice) and continues the one whose segments fit
their projections best; on a simulated filament of 600 segments in 40 filaments a single cylinder start can end in a
wrong map that fits its segments clearly worse, and the run continues from a start that solves the filament (FSC with
the truth above 0.9; measured by tests/test_helical_refine.py::test_helical_seed_starts_continue_the_best). The other starts' maps are aligned to
the chosen one (a turn about the axis, a slide along it within one rise, a flip of polarity) and compared by the FSC
in the helical mask. When the two best fits lie within 1 % of each other and their maps agree below a mean FSC of
0.8, the data do not decide the lattice, and the job warns. Several candidate symmetries (`helical_candidates`) are
compared the same way, each refined in a trial from its own lattice start on at most 5,000 segments drawn as whole
filaments; the half-map resolution does not decide, since a wrong screw of the same pitch keeps it. On TMV
(EMPIAR-13339) the true lattice fitted 0.309 against 0.281 for two wrong ones ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refine3d-runs.md)). Fits within 2 % of the best do not
decide either: the first candidate in the order given then continues, and the job warns that the others should be
refined to the end too and the maps compared with a known structure. [[helicalsearch]] and
[[filaments]] describe the helical settings.

## In the code

The out-of-plane part of the local grid: small rotations about $x$ and $y$, composed with in-plane turns and applied on
the left, $A^{\prime} = R\, A$.

{{code celeris.abinitio.local_rotations}}

The alignment band, past the current resolution:

{{code celeris.validation.align_shell}}

The asymmetric unit that global and rescue searches cover: a grid orientation is kept when the identity is the group
element that brings it closest to a fixed generic rotation, so every orbit keeps exactly one member.

{{code celeris.abinitio.asymmetric_unit}}

The fixed and the FSC (Wiener) regularisers; refinements pass a fraction of 0.02:

{{code celeris.abinitio._regularise_solve}}

Whether a pose lies in the allowed views of `limit_tilt_deg`, any symmetry copy counting:

{{code celeris.viewlimit.ViewLimit.allowed}}

One level of the beam search: every candidate's neighbours scored with their best shift.

{{code celeris.fastsearch._level}}

The weights of one particle's candidates in the annealed marginalisation:

{{code celeris.annealmarg.basin_weights}}

The choice among helical starts or symmetries by the segments' fit:

{{code celeris.jobs_refine3d.choose_candidate}}

## Settings

The helical settings (`helical_rise_a`, `helical_twist_deg`, `helical_sym`, `helical_z_percentage`, `helical_outer_a`,
`helical_search` and its bounds, the priors `helical_tilt_range_deg` 15, `helical_psi_range_deg` 10, `helical_shift_a`
5, `helical_start` map, `helical_lock_iters` 8, `helical_lock_res_a` 12, `helical_start_seed`, `helical_start_seeds`,
`helical_candidates`, `helical_register`, `helical_sigma_*`, `helical_smooth`) and `helix` (a HelicalIndex or
HelicalSearch job that fills them) are described on [[helicalsearch]] and [[filaments]]; all are off or empty by
default. The local regularisation settings (`local_reg_window` 1, `local_reg_power` 1, `local_reg_kappa` 3,
`local_reg_noise` fsc, `local_reg_rho_max` 20, `local_reg_stats` raw, `local_reg_gain` wiener) are described on
[[localreg]].

| Setting | Default | What it changes |
|---|---|---|
| `sym` | C1 | The point group imposed on the map (C1, Cn, Dn, T, O, I). The user's choice; it is never applied unless the user states it. |
| `n_iter` | 10 | The upper limit on iterations; the run usually stops earlier when the poses converge at the finest step. |
| `res_start_a` | 0 | The first alignment resolution, to which the reference is low-passed (0: the reference job's resolution, at least 8 Å; 30 Å without poses). Halves made again at existing poses start from at least 18 Å whatever the value. Too fine shares noise between the halves through the common start; too coarse costs iterations. |
| `search_res_elements` | 10 | Without poses, from a map reconstructed from particles (a refinement, InitialModel, Class3D or HeteroRefine class, Reconstruct, Sharpen or DensityModify job) whose reported resolution is 1.5 times finer, and with a known particle size: the search and the first iteration at the particle diameter divided by this number (8 to 30 Å); 0, a map file, an ImportMap, ModelMap or VolumeTools map: 30 Å. The reported resolution is a weak guard: an InitialModel reported 4.77 Å for a map at 10.6 Å against the model. At 30 Å a 64 kDa particle (hemoglobin, EMPIAR-10250, 80 Å mask) has under three resolution elements across: its map against the 6NBC model 7.56 Å from a 30 Å start, 4.25 Å from 8 Å (both set with `res_start_a`, from the same ab initio map), and 9.86 Å against 7.99 Å from a poorer InitialModel job with this setting off and on. A model map low-passed to 20 Å refined best from 30 Å (6.63 Å, 7.11 Å from 8 Å), which is why map files keep 30 Å. Beta-gal and CB1 (179 Å masks, 17.9 Å start) were unchanged ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refine3d-runs.md)). |
| `max_res_a` | 0 | The finest resolution loaded (0: Nyquist). Coarser saves GPU memory at large boxes. |
| `n_local` | 1 | The local grid's half-width in steps: $(2n + 1)^3$ rotations. |
| `prior_deg`, `prior_a` | 0, 0 | A Gaussian prior (standard deviation in degrees, and in Å for the shift) on each particle's orientation and shift about its starting pose, added to every local-search score; 0: none. |
| `min_step_deg` | auto | The finest angular step: auto (0.5°, or 0.25° when the pose posterior at 0.5° is narrower than 0.4 steps; summary `step_min`) or a number of degrees. |
| `diameter_a` | 0 | The particle diameter for the masks and the first step (0: from the extraction). |
| `mask` | auto | auto (dynamic from 15 Å), static (made once from the start), none (the soft particle sphere; the resolution is then measured in a mask made from the final map), or a MaskCreate job or .mrc. |
| `mask_tighten` | off | With `mask` auto, how the dynamic mask follows the resolution: edges, peak or peak_edges. Against deposited models of HCN1, CB1 and beta-galactosidase every tighter mode improved the reported resolution more than the map (gains at most 0.013, of mixed sign; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-spa-runs.md)). |
| `drop_frac` | 0 | Leave the worst-fitting share out of each reconstruction. 0.1 gave the same resolution on INX-6 (3.61 Å) and beta-galactosidase (2.87 Å) and silently removed 10 % of the particles ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-spa-runs.md)). |
| `limit_tilt_deg`, `limit_tilt_min_deg`, `limit_tilt_max_deg` | 0, 0, 0 | The views searched ("Limiting the views searched"); 0: the whole sphere. |
| `global_iters`, `global_res_a` | 0, 12 Å | The first iterations that also search all orientations, and their resolution (not finer than the current one). |
| `global_method`, `global_low_weight` | grid, 1 | grid or beam ("Global searches"); the weight of the band coarser than 10 Å in the beam search's final choice (1: the likelihood). |
| `global_shift_a` | 0 | Without a poses job, the range of shifts the first search tries around the extraction centre (0: a tenth of the particle diameter). |
| `rescue_frac`, `rescue_iters` | 1, (2, 4) | The share of worst-fitting particles searched again over all orientations, and the iterations that do it (0: off). |
| `rescue_res_a`, `rescue_shift_a`, `rescue_topk` | 30 Å, 30 Å, 16 | The rescue's resolution, shift range and the number of hypotheses polished (1: the single best on a finer shift grid, slower). |
| `late_rescue_iters`, `late_rescue_frac` | (), 1 | Rescues that search at 12 Å and decide at the current resolution (share 0: none). One at iteration 7 with share 0.5 raised the map-model FSC by 0.01 on HCN1 and CB1 at 1.2 to 1.4 times the time, and changed beta-galactosidase and T20S by 0.003 or less ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refine3d-runs.md)). |
| `late_rescue_auto` | off | When on, with `late_rescue_iters` empty, a start from a map alone (no poses, not helical) rescues late at iterations 5 and 7 over every particle; refinements from poses do not. With the soft final iteration, from the start map, the map-model FSC rose by 0.012 to 0.059 on 12 of 14 public data sets with docked models (one unchanged, an RNA cage −0.003) at 1.5 to 2 times the time (up to 2.7 times on one; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refine-po-small.md)). Off by default because the late rescues took 1.4 to 3.1 times the time for a median gain of 0.006 (soft final iteration alone: 0.014). |
| `anneal_iters`, `anneal_k`, `anneal_t_start`, `anneal_t_end`, `anneal_hold`, `anneal_shift_a` | 0, 6, 4, 4, on, 30 Å | Annealed multi-basin marginalisation (0: off): iterations with a candidate search, candidates per particle, first and last temperature, whether particles stay at their candidates to the final map, the candidates' shift range. |
| `anneal_policy` | 2 | The inner settings of the annealing. 2: the other candidates' insertions kept between reconstructions, no rescues during the annealed iterations, a cheaper last search level, the converging pass as a soft iteration, and the sample test that turns the option off; 1: every candidate inserted again at each reconstruction, rescues beside the search, no sample test. |
| `active_set` | 0 | The share searched as a probe before each further pass at the finest step (0: off). |
| `large_set` | auto | auto: `active_set` 0.25 for sets of 50,000 particles or more when `active_set` is 0; on: at any size; off: as set. The summary's `large_set` says whether it ran, and why not. |
| `coarse_sample` | 0 | The iterations before the last rescue use a random sample of this many particles (0: off). |
| `local_reg` | on | Local regularisation of the references ([[localreg]]). |
| `local_reg_mask_floor`, `align_res_factor` | 1, 1 | The micelle weighting of the alignment mask (below 1) and a wider alignment band (above 1); `membrane` on sets 0.6 and 2, auto both, half by half. |
| `membrane` | auto | auto, on or off: the micelle weighting and the wider band (auto: each half decides for itself), for micelles, nanodiscs and flexible domains. |
| `membrane_mask_band` | 0 | Above 0: what the graded mask `membrane` turns on removes is added back through a Gaussian low-pass with amplitude 1/2 at 1 / (this x the resolution) - a roll-off, not a cutoff; 0: the weight at every frequency. Experimental. |
| `noise_groups` | off | micrograph: each particle's shells weighted by its micrograph's noise spectrum (shrunk toward the global one). |
| `ref_denmod`, `ref_denmod_from_a`, `ref_denmod_strength` | off, 6 Å, 1 | Density-modified alignment references, from this resolution on, moved this far (0 to 1) from the raw map toward the modified one. Each iteration with it takes longer than without, mostly for the estimator of the two halves; the noise groups are the half maps' own insertions, split in two. |
| `insertion` | final | best (the best pose), final (one soft final iteration: `soft_final` 1), top4 (`marginalize` 4), every (`soft_mass` 0.99, experimental). A detailed setting changed from its default wins over the choice. |
| `marginalize` | 0 | Insert each image at its K best local poses, weighted (0: the best only). 4 raised the map-model FSC on beta-galactosidase (0.639 to 0.645) and HCN1 (0.476 to 0.491) and changed nothing on INX-6 at 1.4 times the time ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-spa-runs.md)). |
| `soft_final` | 0 (1 through `insertion` final) | Iterations with soft insertion after the hard refinement ends. One raised the map-model FSC by 0.001 to 0.026 on eleven data sets, among them EMPIAR-10204, -10025, -10081, -10288 and -10291, at 1.2 to 1.8 times the time ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/soft-insertion.md)). |
| `soft_mass`, `soft_max`, `pose_temperature` | 0, 1024, 0 | Experimental: soft insertion in every iteration (the share of each posterior kept, at most this many poses, at this temperature; 0: 2). Worse than off against the truth on simulated data. |
| `pose_fine`, `pose_window` | 1, 1 | Experimental: the local grid subdivided this many times, or its width multiplied by this. Several times the time per iteration. |
| `particle_scale` | on | A contrast scale per particle. |
| `particle_weights`, `particle_weights_from_a` | off, 4 Å | A relative B-factor per particle, from the first iteration finer than this resolution. Not with several models. |
| `subpixel` | on | Shifts between grid points: beta-galactosidase at box 240, 3.030 to 3.014 Å ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/guide-spa-runs.md)). |
| `noise_model`, `noise_start` | residual, off | The noise spectrum from the residual (white: unweighted, a diagnostic); experimental: the first iteration's noise measured on the images. |
| `regulariser`, `wiener` | fixed, 0 | fixed (2 %, the only regulariser), or the FSC Wiener term with this parameter ([[reconstruct]]). |
| `pad`, `grid_correct` | 0, off | Padding of the 3D spectra (0: 2 if it fits the GPU, else 1); gridding correction. An iteration that runs out of GPU memory is repeated at pad 1, then with the images in host memory, then with smaller batches (summary `memory_fallback`). |
| `ewald` | off | Ewald sphere correction of the last reconstruction: off, +1, −1, both (the best of flat, +1 and −1), auto (the sign a CtfRefine measured). The wrong sign is worse than none ([[reconstruct]]). |
| `refocus_a` | 0 | Experimental: the images multiplied by their CTF, then cut to a compact box of this size (Å) and whitened. |
| `rebalance`, `anti_trap` | 0, 0 | Experimental: reconstruction weights against crowded views, and a prior against poses in crowded views. Both measured worse than off on simulated preferred orientation; [[rebalanceviews]] is the measured route. |
| `sharpen`, `local_res`, `mtf`, `mtf_apix` | on, on, empty, 0 | Sharpen the result with the job's own mask and compute local resolution; the detector MTF (a RELION .star, auto, ideal) and the pixel size it refers to ([[sharpen]]). |
| `anisotropic_sharpen` | off | Experimental: sharpening cone by cone from the directional FSC; neutral to worse against the truth. |
| `align_symmetry` | on | When `sym` differs from the start's, rotate the map and poses so that the group's axes lie on the map's. |
| `symmetry_check` | on | With `align_symmetry`, centre the start map and check the axes. If an axis fails, repeat the search after two C1 iterations. Impose the chosen group in the best frame found and warn if the check still fails ([[symmetry]]). |
| `sym_relax`, `relax_iters`, `relax_to` | off, 6, C1 | Symmetry relaxation in the same job: after the refinement with `sym`, `relax_iters` more iterations reconstruct with `relax_to` only while each local search also tries every copy of the pose under `sym`, so a part that breaks the symmetry takes each particle to the copy that fits it ([[symmetry]]). |
| `relax_folds` | −1 | With `sym_relax` or `helical_relax_k`: from the second relaxed iteration each particle's copy (or each segment's register) is chosen against references made without its own fold of the particles, in this many folds, so that its own noise in the reference cannot hold it where it was first put; 0: off; −1: 4 for `helical_relax_k`, off for `sym_relax`. |
| `helical_relax_k`, `helical_relax_vote` | 0, filament | Helical sub-symmetry relaxation: after the helical refinement, `relax_iters` iterations with the screw of every $k$-th subunit only, each segment placed at the register its filament's segments agree on ([[symmetry-relaxation]]). |
| `search_new` | off | Particles without a pose join by searching all orientations first (off: they are left out). At the poses of an ab initio job (`InitialModel`) that was given a subset of the particles job (a random draw of `max_particles`, the particles of a refinement or of chosen classes), only that subset joins. |
| `classes`, `reference_class`, `reference_map` | (), 0, empty | Only these classes of a multi-class poses job; which class map of a multi-class reference to start from (0: the largest); an external .mrc start. |
| `start_particles` | 50,000 | Without poses or reference: the number of random particles the ab initio start map is made from (0: all). |
| `save_iterations` | off | Keep every iteration's FSC curves and each particle's angle change, shift change and fit per iteration. |
| `split_seed` | 0 | The half-set split of a refinement from a map without poses: 0, the same split on every run of one particle set; N > 0, a split drawn with seed N (independent replicates). Refinements from poses keep the poses' half sets unless they have to be made again (filaments in both halves). |
| `keep_duplicates` | off | Keep particles picked twice; pairs in different half sets inflate the FSC. |
| `gpus`, `scratch` | auto, auto | The GPUs used; whether the stacks are copied to the scratch disk first. |

## Reading the results

- **Resolution** is the corrected masked FSC at 0.143 in the refinement's mask, by the shell rule ([[fsc]]). The FSC
  card also shows the loose, spherical and unmasked curves: a tight curve far ahead of the loose one means the mask
  does the work. Compare runs by the interpolated crossing or the mean FSC over a band.
- **The half-set record** says whether the halves were independent: "verified" (shown as "Half sets kept apart, not a test of the map") only
  when they never shared a reference past the stated band. Both halves from one map at `res_start_a` share signal to
  about 1.15 times that band. The record is about the half sets only and does not test whether the map is right: pure
  noise refined at the default settings from its ab initio poses and a 9.40 Å start reported 8.14 Å with this record
  reading "verified" (images of EMPIAR-10059 replaced by noise; scripts/refine_controls.py,
  [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refine-controls-2026-12.md)).
- **A curve that rises again** past its 0.143 crossing is warned about, and the resolutions come from the shells
  before it.
- **The run log per iteration**: `align` (the band), `step`, the median pose change and its 90th percentile, and the
  share off the grid centre. A healthy run settles in a few iterations, then the step halves to the finest step. Rescue
  lines say how many particles took a new pose; much more than a few percent late in a run means the start had many
  wrong poses.
- **Directional FSC, cFAR and the view plot**: a narrow range of views smears the map along the missing directions
  whatever the global FSC says ([[fsc]]).
- **Per-particle columns**: `fit` (normalised correlation at the best pose), `scale`, `half`, `used`, and with
  `particle_weights` `weight_b`. Very low fits cluster junk; a bimodal scale can mean two ice regimes.
- **The contrast check**: the summary's `contrast` is the share of the strongest voxels of the unmasked half-map
  average that are negative. Maps with white protein read 0.000 to 0.002 (15 maps of 11 data sets); at 0.25 or more the job warns that the
  protein is dark in the images. The start is checked too: from poses the reference's scale to the particles must be
  positive, and from a map alone a sample of 2,000 particles is searched against the map and against its negative. On
  AAV2 (EMPIAR-10202) imported with its stack negated, the scale read −5.14 and 93 % of the sample fitted the negated
  map better ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refine3d-runs.md)).

## Pitfalls

- **Judging a change by the half-map FSC alone.** Density-modified references and tight masks raise the half-map FSC
  more than the map improves. When a model exists, judge by the FSC against it ([[modelvalidate]]).
- **A box too small, or too large.** The CTF spreads signal beyond the particle: beta-galactosidase (EMPIAR-10204, 7,418
  particles) read 2.83 Å at a 212 Å box and 2.75 Å at 283 Å, and no better in larger boxes ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/refine3d-box-size.md)). On crowded micrographs a larger box takes in neighbours (INX-6: neutral
  to worse).
- **The hand.** An ab initio map's hand is arbitrary and refinement keeps it. A mirrored map fits a model badly; flip it
  with [[volumetools]].
- **A start too fine.** Both halves start from one map; a `res_start_a` finer than the start deserves lets the halves
  share its noise.
- **Wrong basins.** If the rescue lines keep moving many particles, or the map shows a smeared mixture of views, add
  global iterations or try `anneal_iters` 1, and check the map against a model.
- **Symmetry.** Jobs use only a symmetry the user states; [[symmetryhint]] and the helical searches only suggest one. A wrong point group gives a confident, wrong map; refine in C1 first when in
  doubt ([[symmetry]]).

## References

{{refs scheres2012a scheres_chen2012 rosenthal_henderson2003 chen2013 punjani2017 kiefer_wolfowitz1956 terwilliger2020 ramani2008 scheres2012b rose1998 neal_hinton1998 henderson2013 galaz_montoya2016}}
