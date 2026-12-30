# RebalanceViews: preferred orientation and thinning the crowded views

## In plain words

Proteins often prefer to lie on one side in the ice, as a coin rarely stands on its edge. Then there are many pictures
from one direction and few or none from the others. This is called **preferred orientation**, and it stretches and
distorts the map.

This step removes some of the pictures from the crowded directions, so that all directions count about equally. It
cannot bring back views that were never photographed; only new data can, for example from a tilted sample. Its use is
to find out whether the uneven views are what spoils your map. Compare the result with a map from the same number of
particles picked at random.

## The problem

*Balance viewing directions* takes particles with 3D poses, bins their viewing directions on the sphere and caps every
bin, so the over-full views give up particles and the rare ones keep all of theirs. Nothing is refined: each kept
particle keeps its pose and its half set, and the job makes a Select job of them for a [[reconstruct]] or a
[[refine3d]]. This page is also about **preferred orientation** in general: what it does to a map, what Celeris
measures, and why no reweighting or thinning can put back information the images do not hold.

Particles often lie on the grid or the air-water interface in a few favoured orientations. By the central slice
theorem ([[projection]]) an image viewed along the unit direction $v$ measures the plane of the map's Fourier space
perpendicular to $v$, the frequencies $k$ with $k \cdot v = 0$. A Fourier direction is therefore measured only by the
views whose planes contain it, the views perpendicular to it:

- only top views ($v$ near $z$): every plane is near the $k_x k_y$ plane, nothing measures the frequencies along $z$,
  and the map is smeared along $z$;
- views within 60° of $\pm z$: no plane comes closer than 30° to the $z$ axis, so a **missing cone** of half-angle 30°
  about $z$ stays unmeasured;
- 80 % of the particles in one view, the rest spread out: every direction is measured, but unevenly; the dense planes
  have many images, the other directions few.

The first two lose information outright. The third has it all, at a lower signal-to-noise ratio in the thin
directions. A map from such data has a resolution that depends on direction; the global FSC averages over directions
and hides it.

## The idea in simple terms

Imagine a survey in which 800 of 1,000 answers come from one town. The other towns are not described better if most
of the 800 answers are thrown away: their own answers stay as few as they were. What thinning does give is a fair
comparison: if a survey of 200 answers spread evenly over the towns tells a different story from 200 answers picked at
random, the imbalance was the cause. RebalanceViews makes the evenly spread set; the map it gives is for that
comparison, not a better map.

The picture leaves out one effect that is real: when a map is computed, a few rarely measured Fourier voxels can have
their noise amplified by the regulariser. That is fixed by the right regulariser (below), not by removing particles.

## The model

### Measuring the anisotropy

Every 3D refinement in Celeris reports it ([[fsc]], which defines the numbers): the directional FSC in 300 cones of
20°, the cFAR and the sphericity from it, and the **sampling compensation factor** (SCF) from the poses. Here the SCF
counts, for each Fourier direction $\hat{k}$, the views whose plane passes within 2° of it, as $S(\hat{k})$ scaled to 1
for uniform views (with a floor of 0.02), and

$$\mathrm{SCF} = \frac{1}{\langle S \rangle\, \langle 1/S \rangle}$$

which is 1 for uniform sampling and falls as the sampling gets uneven. Below 0.5, or with more than 1 % of the
directions nearly empty, the job warns. The angular distribution plot (views.png) adds the occupied share of about
10° bins (a bin counts when it holds a quarter of what uniform views would put there) and the share of particles in
the busiest 10 % of bins.

The plot itself is the same for every job that has poses (refinements, 3D classification, ab initio models,
symmetry expansion, this job, and the template orientations of the picks of high-resolution template matching). The
viewing directions, RELION rot and tilt, are counted in bins of equal solid angle: 72 equal steps of rot times 36
equal steps of cos(tilt), so each of the 2,592 bins covers $4\pi / 2592$ steradians and a bin at a pole is as large as
one at the equator. The colour is the count of a bin divided by the count a uniform distribution would put in every
bin, so 1 means uniform; bins without a particle are hatched, since no view is not the same as few views. The bins
are drawn on a Mollweide map, which is equal-area as well: rot runs across from −180° to 180° and tilt runs down from
0° at the top to 180° at the bottom. With a point group each particle is drawn at the pose it was given, one of its
symmetry-equivalent views, and is not copied to the others; because the searches cover one asymmetric unit, a
symmetric particle fills only part of the map. Uniform always refers to the whole sphere, so views spread evenly over
the asymmetric unit of a group with $n$ rotations read $n$ times uniform (4 for C4, 14 for D7), and the figure says so
for the job's group. A particle whose tilt is within 0.05° of 0° or 180° has no defined rot; it is counted in equal
shares over the bins that meet at that pole, so the same direction is never split by its rot. In a job with classes
that stores class probabilities, each particle counts by its probability of the class (a particle that is 51 % in a
class counts 0.51 there), so the numbers under the maps can be fractions.

On the job page the map is drawn from the saved counts, so the colour map (the default cyan, grey and amber scale
about uniform, or viridis, cividis, magma, inferno, plasma, turbo, greys), a logarithmic or linear scale, the density
shown (relative to uniform, or particles per steradian) and the bin size (5° to 30° of rot, always equal in solid
angle) can be changed there, and the choice is kept for the next job. The fixed logarithmic scale runs from 1/8 to 8
times uniform so that two jobs compare by eye; *full range* extends it to the busiest bin. *Save figure for a paper*
writes the map with its colour bar, axis labels and an optional caption as a PNG of a chosen width (85, 120 or
180 mm) and resolution (150 to 1200 dpi), or as SVG or PDF, on a white or a dark page. A figure may hold at most 64
million pixels in any format (two columns at 1200 dpi for one map, at 600 dpi for a grid of 24 classes); a larger
request is refused with the highest resolution that fits. A job whose figure was drawn before the counts were saved
gets the same map: the page then counts the job's stored poses.

### Why weights and thinning add nothing

At fixed poses a map voxel $q$ is the weighted least-squares solution of the images that pass through it
([[reconstruct]]). Give each image $i$ a weight $u_i$ (a reweighting; thinning is $u_i \in \{0, 1\}$). With each
image one measurement $c_i \hat{V} + n_i$ of the voxel ($c_i$ its CTF value), with the same noise variance $\sigma^2$
for every image:

$$\hat{V}_u(q) = \frac{\sum_i u_i c_i X_i}{\sum_i u_i c_i^2}$$

$$\mathrm{Var}\,\hat{V}_u = \sigma^2 \frac{\sum_i u_i^2 c_i^2}{\left(\sum_i u_i c_i^2\right)^2} \geq \frac{\sigma^2}{\sum_i c_i^2}$$

The bound (Cauchy-Schwarz) is reached at equal weights. With unequal noise the best weights are $u_i \propto
1/\sigma_i^2$: weights set by each image's noise, not by its viewing direction. So:

- a voxel in a thin direction, reached only by the few rare-view images, gets the same estimate and the same noise
  whatever their common weight: it gains nothing;
- a voxel reached by crowded and rare views alike only gets noisier when the crowded ones are down-weighted or
  dropped;
- a direction no image measured stays unmeasured. Only new views fill it: tilted collection, another grid, a
  detergent or additive.

Thinning evens the directional FSC by bringing the good directions down to the bad ones: the thin directions do not
gain, the good ones fall. What RebalanceViews is good for is the comparison: if a thinned set's map is far more even
than a random subset of the same size, the anisotropy came from the view distribution and not from something else
(flexibility, a mis-posed subset).

### The bins

The bins are Fibonacci points on the whole sphere, about `bin_deg` apart (10°: 413 bins of equal area). A direction
and its opposite give the same central section, and with point group $G$ (`sym`, the user's choice, never applied unless the user states it)
the $|G|$ symmetry-related directions are the same view ([[symmetry]]). So every particle is counted at all $2|G|$ of
its equivalent directions: the counts are symmetric over the sphere and a bin at the edge of an asymmetric unit sees
its neighbours across the edge. Counting only one copy per particle would give bins of unequal effective area, and a
cap would then remove uniform data unevenly by view.

The **cap** is the `cap_percentile`-th percentile of the occupied bins' counts (or `cap_count`). A particle whose own
bin is over the cap is kept with the share

$$f_i = \min\left(1,\ \frac{\mathrm{cap}}{\bar{n}_i}\right)$$

where $\bar{n}_i$ is the mean count over the bins of its $2|G|$ copies (the Fibonacci bins do not line up with the
symmetry copies, so one bin also holds copies of particles from emptier or fuller bins). Each own bin keeps
$\lfloor \sum_i f_i \rfloor$ particles, split over the two half sets in proportion to their counts in the bin, the
best by fit or posterior first (`keep` best) or at random.

## A worked example

6,000 particles were simulated from a known map (box 64 at 3 Å per pixel), 80 % of them within 12° of one view, and
reconstructed at their true poses. Each arm's map was compared with the truth: the mean FSC from 20 to 8 Å, the
real-space correlation, and the mean FSC to two thirds of Nyquist in the cones within 30° of the crowded view's axis
("thin") and in the others ("rest"); scripts/preferred_orientation_eval.py (mode recon, set pref) computes every
number of the table ([record](https://github.com/dzyla/celeris/blob/main/records/data/rebalanceviews-044.json)).

| arm | particles | mean FSC 20-8 Å to the truth | cc to the truth | thin / rest | cFAR reported |
|---|---|---|---|---|---|
| all | 6,000 | 0.523 | 0.958 | 0.779 / 0.801 | 0.600 |
| reweighted, exponent 0.5 / 1 | 6,000 | 0.514 / 0.508 | 0.951 / 0.947 | 0.776 / 0.793, 0.776 / 0.787 | 0.591 / 0.585 |
| RebalanceViews, percentile 85 | 1,179 | 0.495 | 0.938 | 0.773 / 0.776 | not measured |
| random, same size | 1,179 | 0.400 | 0.872 | 0.674 / 0.716 | not measured |

All particles give the best map. The thinned set is slightly worse than all particles and clearly better than a random
subset of its size: the comparison the job is for. The reweighted maps (each particle weighted by the median view
density over its view's, to the power given) fall between the two, as the variance bound predicts. The two maps of
1,179 particles report no cFAR: at box 64 and about 11 Å each cone's FSC is a noisy number, and for more than half
of the cones its predicted noise is above the limit a cone is measured at, so the directional FSC is "not
measured".

Three settings of other jobs reweight by view instead of thinning: Reconstruct `reweight` (with `reweight_gamma`) and
Refine3D `rebalance` weight each particle by the median view density over its view's, raised to a power, and Refine3D
`anti_trap` adds a prior against poses in crowded views to the search. All three are off by default. The first two
behave as the reweighted arm above: they even the directional numbers at a small cost in agreement with the truth. The
prior moves poses away from crowded views, which helps only when particles were wrongly assigned to them. The jobs
warn when these settings are on.

## The algorithm

1. Read the particles' poses (one row per particle; symmetry-expanded rows: the best copy), their half sets and a
   score (fit, else maxprob; none: random choice). A Select input keeps only its uids.
2. Bin every particle's $2|G|$ equivalent viewing directions; count copies per bin.
3. The cap from the percentile of the occupied bins; each particle's keep share from the mean count of its copies'
   bins; the quota per own bin.
4. In every own bin over its quota: keep the quota, halves in proportion (largest remainders), best first.
5. A last pass drops the worst kept particles from any bin whose copies still exceed the cap after the rounding.
6. Angular statistics (SCF, occupied share, top-10 % share) before and after, two figures, and a Select job of the
   kept particles made from the poses job (so it holds the poses, shifts and half sets).

## In the code

The job's core: the copies' bins, the cap, the per-particle share and the exact-cap pass.

{{code celeris.rebalance.rebalance_views}}

The quota per bin: sorted by bin, half and score, then each over-full bin cut with the halves in proportion.

{{code celeris.rebalance.rebalance}}

The view density with every equivalent direction counted (the cap, the reweighting settings and the class-view
matching use it):

{{code celeris.rebalance._view_density}}

The sampling compensation factor: the views' planes counted per Fourier direction.

{{code celeris.diagnostics.scf}}

Matching 2D class averages to the views of a map (see Pitfalls):

{{code celeris.classviews.match}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `bin_deg` | 10 | Bin spacing on the sphere (degrees; 10° gives 413 bins). Smaller bins follow the distribution more closely and count fewer particles each (more Poisson noise in the cap). |
| `cap` | percentile | percentile: each bin keeps at most a percentile of the occupied bins' counts; count: at most `cap_count`. |
| `cap_percentile` | 70 | The percentile: lower is flatter and keeps fewer particles; 50 is the median bin. |
| `cap_count` | 0 | The fixed cap per bin (with `cap` count). |
| `keep` | best | best: a full bin keeps its best-fitting particles (by fit or posterior; random when the poses have neither); random: a seeded random set. |
| `sym` | C1 | The map's point group: symmetry-related views count as one. Give the group the map was refined in. |
| `classes` | empty | Poses from a classification: only these classes (1-based). |
| `seed` | 0 | The random choice (`keep` random, and ties). |

## Reading the results

- **rebalance.png**: the viewing directions before and after; **rebalance_bins.png**: the bin counts before and after
  with the cap. The summary has `kept` / `particles`, the cap, the busiest bin before and after, SCF, occupied share
  and top-10 % share before and after.
- The job's own numbers only describe the view distribution. Its effect on a map needs the map: reconstruct the
  Select (Reconstruct from poses keeps the poses and halves) and compare its directional FSC and resolution with the
  full set's **and with a random subset of the same size**. The random subset shows what the smaller number alone
  costs; only the gap between the two is the view distribution's doing.
- Judge the maps against something independent (a deposited model, a map from tilted data), not by cFAR: thinning
  and weighting can raise cFAR by lowering the good directions, and on a small, noisy map cFAR is set by noise.
- "only N % kept": the map may lose more in signal than it gains in evenness; raise `cap_percentile`.
- "nothing was removed": no bin is over the cap.

## Pitfalls

- **Expecting a better map.** Thinning removes data; it cannot fill a direction no image measured. Use the thinned
  map for the comparison with a random subset.
- **Views missing from the selection, not from the data.** A map refined from a 2D selection of one view family is
  smeared along the missing directions, and it can no longer recall the missing views: their particles, added back,
  settle at the views the smeared map fits best. Comparing a map with its own reprojections is circular, so check the
  rejected 2D classes against an independent map (a fitted model's map, an [[initialmodel]] from all classes). The
  class-view matching above projects a map over the sphere in 4° steps, searches the in-plane angle (5°) and shift
  (±4 px), and gives each class average its best view and correlation of the low-passed (18 Å), masked images. A
  rejected class that matches a view far from the crowded one with a high correlation is a candidate for the missing
  views. Rebalancing cannot help in that case: the side views are not over-full, they are missing from the
  selection. Put those classes back and start their poses from an independent map.
- **The wrong symmetry.** `sym` is never applied unless the user states it; a group the map was not refined in merges views that differ.

## References

{{refs tan2017 baldwin_lyumkis2020}}
