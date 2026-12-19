# Subtomogram 3D classification

## In plain words

Copies of a protein found in a cell are not all the same. Some are in a different shape, some lack a partner, and some
are not the protein at all. Averaged together, they blur the map.

This step sorts them into a few groups and makes a map of each. Every copy is compared with the map of every group and
goes to the ones it resembles; then the maps are made again, and so on. The direction of each copy is already known
and is not searched again, which makes the sorting fast. Groups can also form from noise alone, so the program sorts
two halves of the data separately and checks whether both find the same differences.

## The problem

*Subtomogram 3D classification* (TomoClass3D) sorts refined subtomograms into several 3D classes at the poses a
subtomogram refinement ([[tomorefine]]) gave them. It is RELION's 3D classification without alignment (Scheres 2012b) applied to
pseudo-subtomograms: each particle is its stack of 2D tilt images (Zivanov et al. 2022), and every tilt image of a
particle is scored together. The single-particle counterpart is [[class3d]]. The job is marked experimental in the
dashboard.

A refinement averages every particle into one map. Some particles are not the structure: a lattice edge, a
membrane patch without the protein, a neighbour that took the pick, or a second conformation. They blur the map and
cost resolution. Their poses are usually right where the particle is right, so the question is only which map each
particle's images look like, given its pose. A classification at fixed poses answers that at a fraction of the cost
of a search, because the projections of each class are needed once per image, not once per candidate pose.

## The idea in simple terms

Imagine sorting photographs of cars, all taken from known angles, into a few piles by model. For each pile there is a
current average car; each photograph is compared with every pile's average seen from the photograph's own angle, and
goes, in proportion to how well it fits, to the piles it resembles. Then the averages are rebuilt from their piles and
the sorting is repeated. Because the angles are known, only the comparison is needed, not a search over angles. The
picture leaves out a danger: with noisy data, a random first sorting can hold itself in place. The job therefore sorts
the two half sets separately and checks that they agree on what makes the piles different.

## The model

The particles keep their poses: for image $t$ of particle $p$ the composite orientation $C_{pt} = A_t M_s M_p$ and
the model shift (the phase factor $e_{pt}$), as in [[tomorefine]]. The images are premultiplied, $x = w^2 P + w n$, with
$w$ the CTF times the dose weight at the particle's depth. Under class $k$ (map $V_k$, projection $P_k = $ the slice
of $V_k$ at $C_{pt}$) the score of particle $p$ is

$$\ell_{pk} = \sum_t \sum_{\mathbf{k}} \frac{\mathrm{Re}(\bar{x}\, e\, P_k) - w^2 |P_k|^2 / 2}{\sigma^2(|\mathbf{k}|)}$$

over the frequencies of the band (to the resolution compared, `res_a`), the same score [[tomorefine]] maximises,
half the Gaussian log-likelihood. The class posteriors are

$$\gamma_{pk} = \frac{\pi_k \exp(\beta\, \ell_{pk})}{\sum_j \pi_j \exp(\beta\, \ell_{pj})}$$

with $\pi_k$ the class's share and $\beta$ = 1: since $\ell$ is half the log-likelihood, these posteriors are tempered,
at a temperature of 2 against the full likelihood, as in the other 3D jobs. Each class map is the posterior-weighted
reconstruction from all particles,

$$V_k = \frac{\sum_p \gamma_{pk} \sum_t x_{pt}}{\sum_p \gamma_{pk} \sum_t w_{pt}^2}$$

(inserted at $C_{pt}$, shifted back, regularised), low-passed to `res_a`, symmetrised with the user's point group,
and multiplied by the comparison mask. The noise power $\sigma^2$ per shell is the residual at each particle's most
likely class.

## A worked example

The scale of $\ell$ explains why the posteriors are sharp. Suppose two classes differ by a domain whose projection carries
a signal-to-noise ratio of 0.01 per Fourier component in each tilt image, over 2,000 components in the band and 35 tilts:
the difference of the scores between the right and the wrong class is about half of
$0.01 \cdot 2000 \cdot 35 / 2$ = 350, so $\gamma$ of the wrong class is $e^{-175}$. Each particle sits firmly in one
class, and the classes cannot correct a poor random start on their own; the half-set check does the testing.

On a [[placemolecules]] check of EMPIAR-10164 TS_01 (the RELION 5 tutorial data, HIV-1 capsid), a two-class
classification of 5,051 refined particles gave one class of 3,749 particles whose placed copies agreed with the
tomogram ($z$ = 3.3 against random rotations) and one of 1,302 that did not ($z$ = 0.4): particles on the capsid lattice
and the rest.

## The algorithm

1. Load the particles at their poses (and local per-image shifts) from the refinement; working box with Nyquist a
   little beyond `res_a`.
2. The first classes (`init`). The default, *random*, assigns each particle to a random class using `seed`.
   The *variability* option first finds the main directions of variability as in [[class3d]], with
   $\min(K - 1, 4)$ components from a power
   iteration (3 passes) on the debiased second-moment operator of the whitened residuals against the consensus map,
   every tilt image of a particle in one group so that the particle has one coordinate per component ([[modes3d]],
   section Subtomogram particles; the moment fit's steps are left out). The posterior means $E[z_p]$ and variances
   $s_p^2$ become least-squares coordinates $E[z_p] / (1 - s_p^2)$ with noise variance $s_p^2 / (1 - s_p^2)$, cut into
   $K$ classes by a Gaussian mixture whose rows carry that noise and whose classes share one spread (the mixture of
   [[class3d]]); a class with fewer than max(20, 1 %) of the particles (at most $N / 2K$ of the $N$ particles), or
   half of that in a half set, takes the particles nearest its centre.
3. Iterate: reconstruct the $K$ maps from the posteriors, compute every particle's $\ell_{pk}$, the new posteriors and
   $\sigma^2$. A class that falls below max(20, 0.5 %) of the particles is refilled with a random half of the largest.
   Stop when fewer than 0.2 % of the particles change class (from the fifth iteration on), or after `n_iter`; the
   last scored posteriors are kept, with no refill after them.
4. Each class's half maps from the particles whose most likely class it is, at the full box, and their corrected FSC
   in the mask.
5. `check_halves`: each half set is classified alone, from its own start (random, or its own variability start), and each half's class maps minus
   their weighted mean are correlated with the other half's in the mask (classes matched by the Hungarian assignment;
   a class difference with r of at least 0.3 counts as reproduced, and the job warns when fewer than two do). Classes are kept in one
   map of both halves while they are made, so their FSC does not test them: with sharp posteriors any first partition
   freezes, because each particle sits in the class reference it is compared with. A split of one population by noise
   gives classes that differ, with posteriors near 1, but the differences of the two halves' classes do not
   correlate. On simulated tilt series (121 particles, two states, one with an extra domain): r = 0.87 for both
   classes; one state split in two: r = 0.00, and the job warns.

By default the poses stay fixed, because the classes are meant to separate states at the refinement's alignment.
With `local_step_deg` above 0, each particle's pose is also searched under every class from the third iteration on (the
first references of a random start are mixtures of the states): TomoRefine3D's local grid of in-plane and out-of-plane
turns of that step about the class's current pose, times 3 × 3 × 3 origins spaced by the working pixel times
max(0.5, step / 3), origins within `local_offset_a` of the refinement's. The class's score $\ell_{pk}$ is that of its best candidate, each class keeps its own pose of each
particle, and the class maps are reconstructed at those poses; the poses written are those of each particle's most
likely class. Each half set's particles are searched against class maps made from that half set's particles alone: the
poses go into the classes' half maps and their FSC, and references pooled from both halves would let one half's noise
steer the other's alignment. The class scores at fixed poses use the maps of both halves. With `n_iter` at or below 2
the search would never start, and such a job is refused. On simulated tilt series (121 particles, two states, poses off by 4° and 4 Å, CPU) the classes were
recovered as at fixed poses (all particles right), the median angle error fell from 4.0° to 1.6° and the position
error from 4.0 to 2.1 Å, each half set searched against its own class maps.

The start (step 2) matters at low signal. On simulated tilt series (121 particles × 31 tilts at 6 Å per pixel, the particles
at their true poses, 2 classes compared to 15 Å; three simulations × three class seeds = 9 runs per cell; noise as a
multiple of the projections' standard deviation per pixel; CPU), the share of particles in the right class (mean of
the 9 runs) and the runs whose two class differences came back in both half sets:

| Set | noise | random: right, reproduced | variability: right, reproduced |
|---|---|---|---|
| extra domain 1.5 (half the particles) | 1 | 1.00, 9 of 9 | 1.00, 9 of 9 |
| extra domain 1.5 | 3 | 0.95, 0 of 9 | 1.00, 9 of 9 |
| extra domain 0.8 | 1 | 0.95, 1 of 9 | 1.00, 9 of 9 |
| extra domain 0.8 | 3 | 0.57, 0 of 9 | 1.00 (0.98 – 1.00), 0 of 9 |
| a quarter without a third of the density (196 particles) | 1 | 1.00, 5 of 9 | 1.00, 9 of 9 |
| a quarter without a third of the density | 3 | 0.89, 1 of 9 | 1.00, 9 of 9 |
| one population | 1 and 3 | -, 0 of 18 | -, 0 of 18 |

(the domain's number is its blob's height against the particle's blobs, 0.6 – 1.0). With the half-set check, these
simulations took 7 – 11 s per job from *variability* and 1.5 – 2 s from *random*.

EMPIAR-10164 (the RELION 5 tutorial data, HIV-1 CA lattice; 7,395 particles of a C6 subtomogram refinement at bin 2,
2.7 Å per pixel, 7.2 Å; 3 classes, C6, compared to 14.4 Å, 25 iterations, one RTX 4500 Ada; seeds 0 and 1). Both
starts give the same main split, 2,936 – 3,022 particles at 6.2 Å against 3,477 – 4,331 at 8.9 – 9.1 Å, and it comes
back in both half sets (r 0.93 – 0.95). From random classes the third class holds 413 or 922 particles (22 or 10 Å)
and its difference recurs in both half sets (r 0.94 – 0.95). With *variability*, the mixture put 96 % of the
particles in one component. The third class held 223 or 38 particles and did not reproduce. Each match paired
a class of under 2 % of one half with one of over 40 % of the other. With the half-set check, *variability* took
about twice as long as *random* (136 – 161 s against 80 – 83 s per job, including 30 – 44 s for the variability start).

## In the code

{{code celeris.tomo_class3d.classify}}

{{code celeris.tomo_class3d.half_reproducibility}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `n_classes` | 3 | Number of classes. |
| `n_iter` | 25 | Most iterations at the fixed poses. |
| `res_a` | 0 | Finest resolution compared (Å; 0: twice the refinement's, at least 3 pixels). Classes differ at low resolution; noise beyond it only blurs them. |
| `sym` | C1 | Point group imposed on every class (the user's choice; [[symmetry]]). |
| `diameter_a` | 0 | Particle diameter for the soft sphere (Å; 0: 0.8 × the box). |
| `mask` | auto | Where the classes are compared: auto (the refinement's mask, else the sphere), none (the sphere), or a mask job or file (a focus mask compares one part). |
| `seed` | 0 | The random start. |
| `init` | random | Assign particles at random, or choose variability to fit a mixture to their coordinates along the main directions of variability. |
| `check_halves` | on | The half-set check (twice the time). |
| `local_step_deg` | 0 | Above 0: a local pose search under every class from the third iteration on, with this angular step (°); 0: fixed poses. |
| `local_offset_a` | 0 | With the local search: origins at most this far from the refinement's (Å; 0: two origin steps). |
| `scratch` | auto | Copy the stacks to the scratch disk when they are on another file system. |
| `gpus` | auto | The GPU the queue runs it on. |

A later Subtomogram refinement or Reconstruct subtomograms takes some classes with its `classes` setting (1-based class
numbers), or a class chosen on the classification's page.

## Reading the results

The class table gives each class's particles, share, the median of its largest posteriors and its resolution; the
figure classes.png shows three projections of every class map. The summary's `reproducibility` lists the half-set
check, each pair tied to the class it stands for (`cls`; the class table's `reproducibility_r`, shown as Halves r):
a class whose difference does not come back (r below 0.3), or with no pair tied to it, is not evidence of a second
state, however different its map looks. A junk class is usually small, featureless and of poor resolution; refine the good classes
again from their own poses.

Each class has its map (`classNN_map.mrc` in the mask, `classNN_map_nomask.mrc`), its unfiltered half maps and its
FSC; `map.mrc` is the largest class. The particle table carries each particle's class and its largest posterior. The
summary records the start (`init`, with `variability_start` for the variability start), the resolution compared
(`res_compared_a`), the iterations (`class_history`: class sizes, share that changed class, median largest posterior)
and, with a local search, how far the poses moved (`local_search`: median and 90th percentile of the angle, median
origin shift).

## Pitfalls

- **Classes of noise.** A class whose difference does not come back in the two half sets (reproducibility below 0.3) is
  not evidence of a second state, however different its map looks.
- **Comparing at too fine a resolution.** Noise beyond the differences only blurs the classes; leave `res_a` at its
  default or coarser.
- **A heterogeneous region diluted by the whole particle.** A focus mask (`mask`) on the part that varies compares only
  that part.
- **Per-particle scales of the refinement.** The classes count every particle once; a refinement's per-particle
  scales or weights are not applied, and the log says so.

## References

{{refs scheres2012b zivanov2022 burt2024}}
