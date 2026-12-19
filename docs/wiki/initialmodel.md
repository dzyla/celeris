# InitialModel: an ab initio 3D map

## In plain words

To find out from which side each picture was taken, the program compares it with a 3D map. But at the beginning there
is no map. This step makes the first one, from the pictures alone.

It begins with a shapeless cloud and lets small groups of pictures reshape it again and again. A shape that only a few
pictures agree with does not last, while the right shape fits one group after another and grows clearer. The result is
coarse, like a figure seen through fog, but it is enough for the refinement to start from ([[refine3d]]). Compare it
with your 2D classes before you go on: a wrong first map can lead the later steps astray. It may also come out as the
mirror image of the real protein, which can be corrected later.

{{demo abinitio "The inside of one ab initio round, with 300 simulated, noisy pictures of beta-galactosidase (PDB 5A1A). Computed in your browser. Top row: one picture is compared with the map from 127 directions, and the rings mark where it is inserted, the larger the more of it. Bottom row: what the slices of this round do to the map; in the first rounds negative values in the new map are also set to zero. The curve shows how many pictures are placed right (within 15° of their true direction, relative to each other), which only a simulation can tell. Switch the method to see what a refinement does differently with the same pictures."}}

What the two methods do differently:

| In each round | Ab initio | Refinement |
|---|---|---|
| Compares with | random blobs at first | a map with about the right shape |
| Uses | a small random group of pictures | every picture |
| Inserts each picture | at several directions, by probability | at its best direction |
| Makes the new map from | half the old map, half the new slices | the new slices alone |
| Is good at | finding the shape | the fine detail |

Five things to try:

1. **Press "One round" a few times.** The map of the round (B) comes from 30 to 80 random pictures only. It is mixed
   half and half with the map so far (A), so no single group decides the shape.
2. **Look at the rings on the globe.** A map of random blobs gives no reliable answer. The program therefore does not
   trust a single direction. It shares the picture among up to eight, by their probability, and each share becomes a
   slice of its own.
3. **Press "Run".** Shapes that only a few pictures support are washed out by the next groups. What many groups agree
   on stays and grows, until the protein appears.
4. **Change the method to "Refinement" and run it from the same blobs.** Every picture now gets one direction only,
   and the new map replaces the old one. This start was chosen because the refinement gets stuck: about 30 % of the
   pictures are placed right, against more than 80 %. From the other five starts here it works as well (75 to 90 %,
   against 63 to 85 % for ab initio), but you cannot know beforehand which start you have.
5. **Keep "Refinement" and start from "A rough map".** Now it reaches almost 90 %. This is the usual order: ab initio
   finds the shape, and the refinement makes it exact ([[refine3d]]).

## The problem

Refinement ([[refine3d]]) improves a map by small steps, so it needs a start in the right basin: a map at 10-20 Å
that has the right shape, and an orientation for every particle. Without one, the space to search is every possible
3D density, and the images are too noisy to align to each other. *Ab initio 3D* makes that first map from nothing but
the particles, or from the particles and their 2D classes. With several models it also sorts the particles among
different structures. The map's hand is arbitrary: nothing in projection images tells a structure from its mirror
image ([[symmetry]]).

## The idea in simple terms

Two facts make the problem solvable. First, by the central slice theorem ([[projection]]) every image is a plane
through the centre of the map's 3D Fourier transform, and any two such planes cross along a common line; a set of
images at different angles therefore constrains the structure. Second, a wrong map is not a stable answer for
thousands of particles: if the map is refined against small random batches of particles, each batch pushes it a
little, and only a map that every batch agrees with stops moving. Starting from a random map of blobs, the batches
shape it into the structure, much as a sculptor's many small cuts, each guided by a different view, converge on a
shape. The noise of small batches is what lets a wrong start escape.

Celeris uses both routes. The **particle route** grows a map from a random start by stochastic projection matching on
the particles themselves; the **class route** first fits a map to the 2D class averages, which hold far more signal
than single images, and then lets the particles correct it. The picture leaves out symmetry and several structures in
one sample; the sections below add them.

## The model

### Stochastic projection matching

Each round takes a random batch of particles. Every particle is compared with projections of the current map $V$
over a grid of orientations (and, in the particle route, shifts), its best $k$ = 8 orientations get posterior weights
from the likelihood of [[likelihood]] (the noise spectrum estimated once from a sample of particles), and the particles are
back-projected at those orientations into a batch map $V_{batch}$. The map moves part of the way towards it:

$$V \leftarrow (1 - \eta)\, V + \eta\, V_{batch}, \qquad \eta = 0.5$$

This is minibatch projection matching: the running map is updated by exponential averaging with the default step
$\eta = 0.5$ throughout, which follows the averaging principle of online (stepwise) expectation maximisation (Cappé
and Moulines, 2009), applied here to reconstructed maps rather than to sufficient statistics. With `band` high, the
second stage instead solves each round's map from Fourier accumulators whose earlier contents are multiplied by 0.9
before the new batch is added (step 4 below). Ab initio reconstruction from random batches of particles and a random
start was described by Punjani et al. (2017);
Kimanius et al. (2021) describe a gradient-driven variant. The resolution rises over the rounds, and real-space
constraints (inside the particle's sphere, centred, positive in the first rounds) keep the map physical.

### The particle route (start particles)

A random map of 40 Gaussian blobs of random size and weight inside the particle's sphere (Figure 1, left), then
`sgd_rounds` (80) rounds whose batches grow from `sgd_batch_start` (300) to `sgd_batch_end` (1,000) particles, from
the diameter / 8 (between 25 and 40 Å) to `sgd_res_end_a` (10 Å). Every particle is searched over orientations and a
grid of shifts within `sgd_shift_a` of the box centre (nothing has centred the particles yet). This runs from
`sgd_starts` (3) random starts. In C1 the starts are compared with each other: every pair is aligned at 15 Å in either
hand, the start with the highest mean correlation with the others (the medoid) and every start within 0.05 of the
medoid's mean are averaged on the medoid's frame. With a group above C1, the start that 2,000 held-out particles fit
best is kept instead, because there wrong starts can agree with each other: on apoferritin (EMPIAR-10216, O) two of
three starts found the same wrong map, correlation 0.958 with each other, and the held-out fit chose the third, right
one. In C1 the agreement rule did better: on EMPIAR-10671 (7 runs of 3 starts, scored against the deposited map) the
start the held-out fit chose correlated 0.772 with the deposited map on average, the medoid 0.810 and the mean of the
agreeing starts 0.818.

### Symmetry: C1 first, and the fallback

For a group Cn or Dn the particle route first solves in C1, finds the axes of the chosen group in that map, puts the
map in the group's frame and continues with the symmetry imposed (T, O and I are imposed from the random start). The
group is the user's choice. If the $n$-fold or the perpendicular 2-fold fails the [[symmetry]] check, the job
still imposes the group in the best frame found for this trial. The log and summary report the scores and
controls measured on the C1 intermediate. If two starts compete, the warning names the one that won. A Refine3D
continued from this map in the same group shows the warning again.

A C1 map may not show the group at all. When every particle looks alike (near-top views of a channel, for example),
the C1 search can end in a featureless shell. The test is the correlation $\rho(\alpha)$ of the C1 map with itself
turned by $\alpha$ about the axis that best shows the $n$-fold (searched over all directions), compared at the
$n$-fold angle and at 5/12 of it, the control:

$$\Delta = \rho(360°/n) - \rho(150°/n)$$

The control is not half the $n$-fold angle because a turn by $180°/n$ is itself a symmetry of any map with a true or
pseudo $2n$-fold; 5/12 lies at least 1/12 of a turn from the symmetries of a $2n$-, $3n$-, $4n$- or $6n$-fold.

A map that holds the group scores high at the $n$-fold angle and lower at the control; a shell scores the same at
both. The search compares the turned maps at the C1 stage's last resolution, or at 12 Å when that is coarser. When
$\Delta < 0.02$ for a Cn group (`sgd_sym_fallback`, on by default) and there are at least twice as many particles as
the 2,000 held out, the route runs a second time with the group imposed from the first round, on a finer schedule
(0.6 and 0.7 times the first and last resolution) and from up to 3 random starts, on the same training particles.
The held-out particles then choose between the two maps. When the second run would not fit in the GPU's free memory,
its last resolution is made coarser; when even the job's own last resolution does not fit, the second run is skipped
and the job warns.

{{figure abinitio-symmetry "The particle route's random start and the symmetry test. Left: a 13.5 Å slab of the random start of 40 blobs (box 64 at 1.5 Å per voxel). Middle: two C1 maps, a C4 assembly of four copies of a small protein and a featureless shell. Right: each map's correlation with itself turned about the axis, computed as the symmetry search computes it; the assembly scores 0.98 at the 4-fold angle and 0.65 at the 37.5° control, the shell 1.00 at both, so its difference is below 0.02 and the fallback runs."}}

### The class route (start classes)

Each class average $C_j$ is taken as a projection of the map at an unknown orientation $A_j$. Starting from random
orientations, the class stage alternates:

- **Match**: every class, at every in-plane angle, against projections $P_d V$ of the current map over a near-uniform
  sphere of directions $d$, by the normalised correlation over a band of frequencies,
  $\rho_{jd} = \mathrm{Re} \langle C_j, P_d V \rangle / (\| C_j \|\, \| P_d V \|)$.
- **Weigh**: each class enters the map at its 16 best orientations with weights
  $w \propto \exp(\beta\, (\rho - \rho_{max}) / (\rho_{max} - \rho_{med}))$, the inverse temperature rising as
  $\beta = 3 + 60 f^2$ ($f$ the fraction of the run done) and hard (the best orientation only) in the last third; each
  class also weighs by its particle count.
- **Reconstruct** by back-projection with the point group imposed, low-pass to the current resolution, and impose the
  real-space constraints.

The resolution goes from 40 to 15 Å over 30 iterations, from 8 random starts; the start whose classes agree best with
their projections is kept. The particles' poses then come from their classes, $A_i = R_z(\psi_i)\, A_{j(i)}$ with
$\psi_i$ the particle's 2D in-plane angle, and 30 rounds of stochastic projection matching on batches of 2,000
particles (at most a quarter of them), from 30 to 12 Å, let the particles correct the class-stage map.

### The gold-standard finish

Both routes end the same way: every particle is placed in the map, and the particles are refined locally with
gold-standard half sets (the engine of [[refine3d]]) for 12 iterations from 15 Å, the first 3 also with a global
orientation search at 12 Å or coarser. When the refinement starts at 8 Å or coarser and the working box is larger
than one whose Nyquist is near 5 Å, all but the last 4 iterations run on that smaller box, and each half set then
goes on at the full box from its own half map. The worst-fitting 10 % of the particles are left out of each reconstruction.

### Several models

With `n_models` > 1, `seeds` chooses how the maps start:

- **independent** (default): the class stage builds each model from its own random share of the 2D classes; then,
  twice, each model is refined by stochastic projection matching on its particles and every particle moves to the
  model it fits best; then a soft refinement of all models (each particle in every model, weighted by its posterior).
- **consensus**: one map, then a 3D classification of the particles at its poses ([[class3d]]), every class starting
  from the same structure.

On simulated mixtures of two structures, independent sorted 94, 56 and 59 % of the particles correctly (three seeds)
against 55, 52 and 55 % for consensus, where 50 % is chance. The spread between seeds is large; it comes from how the
class stage splits the classes.

## The algorithm

1. Read the input. From a Class2D job (or a Select of its classes), the chosen classes and their particles, with
   their classes, in-plane angles and offsets, without classifying again; from particles alone, at most
   `max_particles` at random. The particles may come from any particle job (an extraction, a selection, a refinement,
   a 3D classification or one of its classes): the job's own particles are read, their poses are not used. Duplicates (centres closer than the duplicate distance) are dropped before any half
   split.
2. Choose the route: `start` auto takes the particle route, except for filament segments and for several models with
   `seeds` independent or consensus, which take the class route.
3. Choose the working box (the largest that fits; `max_box`).
4. Particle route: the random starts, the C1 stage and, for a group, its continuation and the fallback. Class route:
   the class stage (8 starts), then stochastic projection matching of the particles; with `start_check`, also a map
   from the particle route, and the particles decide between the two after a short refinement of each. With `band`
   high the particle route runs twice: the standard band to 10 Å first (it finds the fold), then from its map at 5 to
   3.5 Å in equal frequency steps, each round's map solved from the decayed sums of the batches' accumulators
   (weight 0.9 per round) instead of the running average, the orientations searched coarse to fine in the last fifth of
   the rounds, and 40 rounds more at 3.5 Å; every particle is then placed coarse to fine at 3.5 Å, and the refinement
   starts there without global searches. The particles are loaded to 3.5 / 1.2 Å and aligned without the alignment
   circle.
5. Several models: the independent rounds before step 6, or a 3D classification after it (consensus).
6. The gold-standard local refinement: small box, then the full box, each half from its own half map.
7. Write the map (masked by the automatic solvent mask), the unmasked map, the mask, the half maps, per-particle poses,
   the FSC set and the views; for the class route also the map of the class stage alone (from_classes.mrc) and a
   figure of the class averages beside the map's reprojections.

## In the code

The particle route from a random start: the shift grid, the growing batches and the step `V.ft = (1 - eta) * V.ft +
eta * Vb.ft`.

{{code celeris.sgd3d.sgd_from_random}}

The random start itself:

{{code celeris.sgd3d.random_blobs}}

The class stage. `rotate_images` makes every class at every in-plane angle once, the projections run over
`sphere_directions`, the soft weights are `w = torch.softmax((top - top[:, :1]) / spread * beta, dim=1)`, and `hard`
switches on after two thirds.

{{code celeris.abinitio.classes_to_volume}}

How a 2D pose becomes a 3D one: the particle is its class turned in plane.

{{code celeris.abinitio.particle_poses}}

Stochastic projection matching from the class-stage map: the batch's soft poses (`topk`), its reconstruction `Vb`, and
the step.

{{code celeris.abinitio.particle_sgd}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `sym` | C1 | The point group imposed (your choice; never applied unless the user states it). A wrong group gives a symmetric but wrong map. |
| `classes` | all | Which 2D classes (1-based; empty: all populated classes). Include classes of every view you have: missing views leave the map smeared along them, and junk classes can pull the class stage into a wrong model. |
| `start` | auto | particles: the particle route; classes: the class route; auto: particles, except classes for filament segments and for several models with `seeds` independent or consensus. With its defaults the particle route found PfCRT with a Fab in a nanodisc (EMPIAR-10330, 16,905 particles) where the class start gave a wrong map, and a map from raw T20S proteasome picks before any 2D cleaning (EMPIAR-10025); on T20S, apoferritin and INX-6 (EMPIAR-10291) it gave the same refined maps as the class route. At very low signal-to-noise ratio the class averages can find a fold that the particles alone do not: use classes for such data. |
| `start_check` | off | Class route, one model: also make a map by the particle route and let the particles decide between the two (cross-validated fit after a short refinement of each). The class averages can agree with a wrong map when there are few views, junk classes or a near-spherical particle. |
| `n_models` | 1 | > 1: that many maps, the particles classified among them (3D classes). |
| `seeds` | independent | With several models: independent or consensus (above). |
| `max_box` | 0 | Largest map in pixels (0: the 2D run's box). Smaller: less GPU memory, faster, Nyquist coarser. |
| `mask` | auto | auto: a dynamic solvent mask in the refinement once better than 15 Å, as in Refine3D; none: the particle sphere only (the reported resolution is then the corrected FSC in a mask made from the final map). |
| `seed` | 0 | Random seed: run a second seed to see whether the answer repeats. |
| `keep_duplicates` | off | Keep particles picked twice. Off removes them before the half split, since duplicates in different halves inflate the FSC. |
| `gpus` | auto | auto (one free GPU), any:2, all, or a list such as 0,2. |
| `scratch` | auto | Copy the particle stacks to the scratch disk: auto, on, off. |
| `diameter_a` | 0 | Particle route: the particle diameter for the mask and the schedule (0: from the extraction). |
| `band` | standard | Particle route: the resolution band the map is grown in. standard: from diameter / 8 to `sgd_res_end_a`; high: the standard band first, then 5 to 3.5 Å from its map (step 4), for small particles (about 30-100 kDa) whose low-resolution shape does not fix their orientation. One model only. On simulated 41.9 kDa kinase images (20,000 particles at 1.117 Å/px, signal-to-noise ratio 0.01, three random starts per run) the map agreed with the true map to 3.1-3.2 Å (FSC 0.143, five seeds) against 5.5 Å with the standard band (three seeds); at 0.005, 4.3-4.5 Å (three of three seeds) against 6.2-6.8 Å; at 0.003 neither band found the fold. |
| `max_res_a` | 0 | Particle route: the finest resolution loaded (0: Nyquist, but not finer than 6 Å; `band` high: the band's last resolution / 1.2, and a value coarser than that last resolution is refused). |
| `max_particles` | 100,000 | Particle route: at most this many particles at random; enough for a first map, and faster to load. A Refine3D from this job still refines all of the input. |
| `sgd_rounds` | 80 | Particle route: rounds of stochastic projection matching. |
| `sgd_batch_start`, `sgd_batch_end` | 300, 1,000 | Particles per round at the start and at the end. A small batch is the noise that leaves a wrong basin. |
| `sgd_res_start_a`, `sgd_res_end_a` | 0, 10 Å | The resolution of the first round (0: diameter / 8, between 25 and 40 Å) and of the last. |
| `sgd_shift_a` | 0 | How far from the box centre particles are looked for (0: a tenth of the diameter). |
| `sgd_starts` | 3 | Random starts, combined by agreement (C1) or chosen by the held-out fit (above C1). |
| `sgd_positive` | 0.1 | Share of the first rounds in which each batch map is clamped to positive values. Some clamping early helps a random start; on noisy data a long clamp adds positive density everywhere inside the mask and pulls the map towards a round blob. |
| `sgd_center` | mass | How the map is kept centred: mass (each batch map rolled to its centre of mass), shift (moved to where the particles' fitted shifts put it; C1 and Cn only) or none. |
| `sgd_sym_fallback` | on | If the C1 score is close to or below the control, also try Cn from the first round. Held-out particles choose the start (above). |

## Reading the results

- **The map** is a starting model, not a result: expect 8-20 Å.
- **The resolution** is the FSC of two half maps that both grew from one start: the particle route's map at its last
  resolution (`sgd_res_end_a`, 10 Å by default; `band` high: 3.5 Å, and the refinement starts there from that one map,
  so the shared band reaches past it, to 1.15 times its frequency plus three Fourier shells: 2.9 Å at a 143 Å box) or
  the class stage's map. The record takes the resolutions that ran, not the settings. When the FSC crossing lies in
  that shared band, the job says so ("not a test: the halves share the start") and keeps the number for reference
  only: on 6,000 simulated images of pure noise the job reported 10.7-14.8 Å while the maps matched nothing (FSC 0.5
  against the simulated structure at 101-111 Å). The refinement after it ([[refine3d]]) inherits that shared band: its
  half maps are independent only at resolutions finer than the band, and its validation record checks the new
  crossing against it. A refinement that reaches well past the shared band, with a record that does not flag it, is
  the test. With `band` high the band reaches 2.9 Å, so a refinement continued from the job's orientations cannot pass
  it; a refinement of the particles without poses, with the job's map as its reference, searches the orientations
  again and starts a record of its own (EMPIAR-10250, hemoglobin, 20,000 particles: the continued refinement reported
  4.1 Å with the status "unknown", the searched one 9.3 Å, "verified").
- **Reprojections against class averages** (class route): each class average beside the map's projection at its
  orientation. They should match class by class; a class that matches nothing is junk or a view the map gets wrong.
- **The class check** (summary `class_check`, also on every 3D refinement): each 2D class the job used is compared with
  the map's projections over the sphere, after the part that a ball of the particle's size would match is taken out.
  Below 0.6, weighted by particles, the job warns that the map may be wrong. A right map is expected to reach
  $\sqrt{a_p / a_c}$, with $a_p$ and $a_c$ the shares of the matched projection's and of the class's power that are
  angular structure; when that expectation is below 0.6, the check abstains and the job notes that it could not judge
  the map. Near-spherical particles in crowded classes read low on right maps too (apoferritin, EMPIAR-10216, classes
  made during collection: 0.43 measured, 0.38 expected).
- **from_classes.mrc** (class route) is the class stage's map alone: if it already looks like the final map, the
  particles confirmed it; if they differ a lot, the particles corrected it.
- **The symmetry record**: for a Cn run, the log and the summary give the $n$-fold and control scores of the C1 map and,
  when the fallback ran, the held-out fit of both maps and which one was kept.
- **The view distribution** and its warning: under 30 % of directions occupied, or the busiest 10 % of directions
  holding over 60 % of the particles, means a narrow range of views, and the map is smeared along the missing ones.

## Pitfalls

- **A wrong map can look plausible.** Check that a second `seed` gives the same structure, that the symmetry is right
  (a C1 run should show it), and that the refinement after it reaches the resolution the data should allow.
  Pseudo-symmetric particles are the classic trap: solved with the symmetry imposed, they look fine while the
  asymmetric part is averaged away.
- **The hand** is arbitrary; a model or a known feature decides it later ([[volumetools]] flips it).
- **Junk in the input** pulls both routes towards blobs. Clean the particles in 2D first, or choose good classes.
- **Missing views** cannot be invented: add classes or particles with other views if there are any.

## References

{{refs punjani2017 kimanius2021 cappe_moulines2009 scheres2012b scheres_chen2012 rosenthal_henderson2003}}
