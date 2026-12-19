# Gains by step: which correction improved the map

## In plain words

Between the first map and the final one, many corrections are made: for the lens, for the motion, for the directions
of the particles. The map gets better, but which correction did it?

This step repeats the calculation with one change at a time and judges every map by the same measure. It also works
out how large a difference could be by chance. The result is a short table that says what each correction gained, and
which gains are too small to be real. It helps you decide which steps are worth their time on your next data set.

## The problem

*Gains by step* (AttributeGains) takes a chain of 3D refinements with particle corrections between them (for example
Refine3D, CTF refinement ([[ctfrefine]]), Refine3D, polishing ([[polish]]), Refine3D) and measures how much each step
changed the map. Every step is evaluated at fixed poses, in one mask, over fixed resolution bands, with a standard error
measured from the data. The result is a table of steps and one sentence of the form "CTF refinement gained +0.012 in
the mean FSC over 3.5-2.8 Å; polishing +0.002 (within noise); realignment +0.020".

A refinement chain ends with a better map, but the refinements' own numbers mix several effects. Each refinement
re-estimates the poses, changes its mask as the map improves, and reconstructs with its own settings; the reported
resolution is a single crossing of a noisy curve. Comparing the refinement before and after CTF refinement therefore
measures the CTF correction, the new poses, the new mask and the reconstruction noise together. To decide whether a
step is worth its time on a data set, each step has to be measured alone, and its gain compared with the noise of the
measurement.

## The idea in simple terms

Think of a recipe improved in three changes at once: a new oven, a new flour and a new baker. Tasting only the first
and the last cake cannot say which change helped. Baking a cake after each single change, with everything else held
fixed, can, as long as every cake is judged by the same taster. Here the "cakes" are maps reconstructed from the same
particles, the "single changes" are one correction or one realignment, and the "taster" is one FSC in one mask over
fixed resolution bands. To know whether a difference between two cakes is real, the tasting is repeated with a
different eighth of the ingredients left out each time; how much the difference wobbles is its error.

The picture leaves out interaction: the order of the changes matters when one change alters what the next can do, so
the result is stated with its order.

## The model

### States

A **state** is one set of particle images at one set of poses. The chain defines a sequence of states $S_0, S_1, \ldots,
S_n$; a **step** is the change from $S_{k-1}$ to $S_k$, and only one thing changes in a step: either the images (a CTF
refinement or a polishing, at the same poses) or the poses (a realignment, with the same images). Two orders are
available (`order`):

- *Corrections first* (default): $S_0$ = the starting images at the starting poses; then the images after each
  correction, in the order they were made, still at the starting poses; the last state = the final images at the final
  poses. This is the decomposition "original images at original poses, corrected images at original poses, corrected
  images at refined poses".
- *As run*: each correction at the poses it was fitted against, and each refinement's realignment where it happened.
  For a chain of several rounds (a **Refinement rounds** job) this follows the rounds: every realignment is its own
  state, and each later correction is measured at the poses of the refinement before it. The two orders give the same
  states only for a single round (the corrections made on the starting refinement, then one refinement); with more
  rounds, *corrections first* keeps every correction at the starting poses and merges the realignments into one step.

### One measurement for every state

Every state is reconstructed in the same way: the same particles (those present in every state, each in the half set
its poses carry in every state), hard poses, the same working box and padding, the same symmetry and the same per-volume
regulariser as [[reconstruct]]. Every pair of half maps is measured with the corrected masked FSC ([[fsc]]) in **one**
mask, with the phase-randomisation shell $k_r$ fixed from the first state, so the correction cannot move between states
(and without the unmasked fallback a refinement uses when its corrected curve dips right past $k_r$; a dip of this kind
is warned). When a refinement of the chain imposed its point group in a new frame after its symmetry check
([[symmetry]]), the poses of the earlier states, the starting mask and the refinements' own half maps are first moved
into the final refinement's frame, so every state is reconstructed in one frame. Helical refinements are reconstructed
with their point group only, without the screw symmetry, and the job warns that its resolutions are then coarser than
the refinements' own. From each state's curve $F(k)$:

- the mean FSC over a top band $B_{top}$ (by default from $1.25\, d^\ast$ to $d^\ast$, where $d^\ast$ is the finest
  interpolated 0.143 crossing among the states and the refinements' own maps) and over a middle band (from $2\, d^\ast$
  to $1.25\, d^\ast$),

$$\bar F_B = \frac{1}{n_B} \sum_{k\ \in\ B} F(k)$$

- the interpolated 0.143 and 0.5 crossings,
- with an atomic model, the map-model FSC averaged over the same bands. The model is placed once on the first state's
  map (as given, mirrored, or docked by a rotation search when neither fits) and moved by a sub-voxel shift onto each
  state's map, so a slide of the map does not count as a loss.

The gain of step $k$ in a metric $m$ is $g_k = m(S_k) - m(S_{k-1})$. The steps telescope: their sum equals the
change from the first to the last state exactly.

### The noise of a gain

The micrographs are dealt into $G$ groups (`groups`, by default 8). Every state's maps are made again with group $j$
left out, giving leave-one-out values $m_{(j)}(S)$. Because the same particles leave both states, the difference of a
step is paired, and its delete-one-group jackknife standard error (Efron and Stein 1981) is

$$\mathrm{SE}_J(g_k)^2 = \frac{G - 1}{G} \sum_{j=1}^{G} \left( g_{k,(j)} - \bar g_k \right)^2 \qquad g_{k,(j)} = m_{(j)}(S_k) - m_{(j)}(S_{k-1})$$

Grouping by micrograph keeps particles that share a micrograph's errors (defocus, motion, ice) in one group, so the
error is not underestimated. With fewer micrographs than `groups`, each micrograph is a group; with a single
micrograph the groups are random particles, and the job warns. For FSC metrics, the gain is also computed for `draws` seed sets of the phase
randomisation; the standard error of its mean over the draws, $\mathrm{SE}_D$, is added in quadrature:
$\mathrm{SE} = \sqrt{\mathrm{SE}_J^2 + \mathrm{SE}_D^2}$. A gain with $|g| < z\, \mathrm{SE}$ (`z_noise`, by default
2) is reported as within noise. This is a plain rule, not an exact test: with the default 8 groups the jackknife error
has 7 degrees of freedom, for which the two-sided 95 % point of Student's t is 2.36, not 2, so a gain just above
$2\,\mathrm{SE}$ is weaker evidence than the normal approximation suggests. The jackknife suits smooth statistics such
as the band-mean FSC; the error of a 0.143 crossing, which moves in steps, is less reliable.

### What the residual means

The refinements' own half maps, measured in the same mask and bands, give the chain's own gain. The difference between
the chain's own gain and the sum of the steps is the **residual**. It contains what the refinements' reconstructions add
beyond the fixed-pose reconstruction used here: marginalisation over poses, their own padding and Ewald correction, and
the noise of the pose search. A residual within the noise means the steps account for the whole improvement.

### Order and interaction

The steps interact: a CTF correction changes the signal against which the poses are refined, and better poses change
what a polishing can fit. Another order splits the same total differently, so the order is part of the result and is
stated with it. Comparing *corrections first* with *as run* on the same chain shows how large the interaction is.

### Gold standard

Each particle is inserted only into the half set its poses carry, in every state; a particle whose half set differs
between two states' poses is left out of every state, and the number left out is reported. The corrections themselves
(CTF refinement, polishing) were fitted against each particle's own half map, so no state mixes the halves.

## The algorithm

1. Follow the final refinement back: its poses came from a refinement (through a Reconstruct job when the chain made
   one), and its images from that refinement's images through CTF refinement and polishing jobs only. Stop at `start`,
   or, without it, at the last refinement before the first correction.
2. Build the states in the chosen order; read each state's particles, poses and half sets; keep the particles that are
   in every state with the same half set.
3. Deal the micrographs into the jackknife groups.
4. For each set of images (states that share images are loaded once): load the particles to the working Nyquist
   (`max_res_a`, by default 0.85 × the finest resolution reported by the chain's refinements), insert every particle into
   running accumulators at that state's poses, and solve the two half maps. For each group, copy the accumulators,
   take the group out (insertion with weight −1), and solve the leave-one-out half maps.
5. On the first state: make or read the mask, fix the phase-randomisation shell, and place the model.
6. Measure every map (each draw, each leave-out, the model) and the refinements' own half maps in the mask.
7. Set the bands from the finest crossing, compute every metric per state, the gains per step with their standard
   errors, the total, the chain's own gain and the residual, and the sentence.

## In the code

The chain: each refinement's poses followed back, the images connected through CTF refinement and polishing only.

{{code celeris.gainattr.find_chain}}

The states in either order:

{{code celeris.gainattr.chain_states}}

A step's gain and its standard error: the jackknife of the paired leave-out differences and the spread over the
phase-randomisation draws, in quadrature.

{{code celeris.gainattr.step_gain}}

The delete-one-group jackknife:

{{code celeris.gainattr.jackknife_se}}

The steps, the total and the residual against the refinements' own maps:

{{code celeris.gainattr.attribution}}

Taking a group out of the running sums uses the same accumulators as [[particlecurve]] and [[sieve]]:

{{code celeris.particlecurve._Curve.insert}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `order` | corrections_first | corrections_first (every correction at the starting poses, then the realignment) or as_run (each step where it happened). |
| `mask` | start | The one mask of every FSC: start (the starting refinement's mask, else one made from its half maps), a mask job or file, or none (the soft particle sphere). |
| `band_lo_a` | 0 | The coarse end of the top band of the mean FSC (Å); 0: 1.25 × the finest interpolated 0.143 crossing. |
| `band_hi_a` | 0 | The fine end of the top band (Å); 0: that finest crossing. The middle band runs from twice to 1.25 times it. |
| `model` | empty | An atomic model (PDB id or file) for the map-model FSC; or the Atomic model input. |
| `groups` | 8 | Micrograph groups of the jackknife. More groups give a more stable standard error and cost one reconstruction per group and state. |
| `draws` | 3 | Seed sets of the phase randomisation (4 draws each) the FSC gains are averaged over. |
| `z_noise` | 2 | Gains within this many standard errors of zero are reported as within noise. |
| `max_res_a` | 0 | Images and maps to Nyquist at this resolution (Å); 0: 0.85 × the finest resolution reported by the chain. |
| `pad` | 0 | Padding of the 3D spectra, the same in every state (0: 2 when it fits the GPU, else 1). |
| `particle_scale` | on | Use the per-particle contrast scales each state's poses carry. |
| `sym` | empty | Point group of every state's map; empty: the final refinement's. It is never applied unless the user states it. |
| `diameter_a` | 0 | Particle diameter for the sphere (Å); 0: from the extraction. |
| `save_maps` | off | Also write every state's half maps. |
| `seed` | 0 | The micrographs' assignment to the groups. |
| `gpus` | auto | The GPUs: auto, or a list such as 0,2. |
| `scratch` | auto | Copy the particle stacks to the scratch disk: auto, on, off. |

The inputs: the last refinement of the chain, optionally the refinement to `start` from, and optionally an atomic
model job.

## A worked example

**Beta-galactosidase** (EMPIAR-10204, 24 micrographs, 4,604 particles, D2): a refinement (3.07 Å), CTF refinement,
a second refinement, polishing and a third refinement (2.87 Å), all in the first refinement's mask (2.0 % of the box),
top band 3.58-2.86 Å, 8 groups of 3 micrographs, model 6CVM.

| step | corrections first | as run | map-model FSC (corrections first) |
|---|---|---|---|
| CTF refinement | +0.053 ± 0.008 | +0.053 ± 0.008 | +0.055 ± 0.009 |
| first realignment | | +0.003 ± 0.003 (within noise) | |
| polishing | +0.029 ± 0.003 | +0.030 ± 0.003 | +0.027 ± 0.002 |
| realignment: both rounds (corrections first) / second round (as run) | +0.007 ± 0.003 | +0.003 ± 0.002 (within noise) | +0.006 ± 0.001 |
| sum (fixed poses) | +0.089 ± 0.009 | +0.089 ± 0.009 | +0.088 ± 0.010 |

The refinements' own half maps gained +0.100 in the same mask and band (0.248 to 0.347), a residual of +0.011 within
the noise of the sum. Most of the gain is the CTF refinement's, then the polishing's; the two realignments together add
less than a hundredth. The two orders split the total in the same way here because each correction changed the poses
little.

**T20S proteasome** (EMPIAR-10025, 20 micrographs, 10,059 particles, D7, box 288 at 1.315 Å/px): a refinement
(3.11 Å at fixed poses), CTF refinement, a second refinement, polishing and a third refinement (2.75 Å), in the first
refinement's mask (3.4 % of the box), top band 3.43-2.75 Å (3.44-2.75 Å as run), 8 groups of micrographs, model 6BDF.

| step | corrections first | as run | map-model FSC (corrections first) |
|---|---|---|---|
| CTF refinement | +0.171 ± 0.013 | +0.171 ± 0.013 | +0.148 ± 0.013 |
| first realignment | | +0.012 ± 0.004 | |
| polishing | +0.068 ± 0.006 | +0.063 ± 0.005 | +0.036 ± 0.004 |
| realignment: both rounds (corrections first) / second round (as run) | +0.013 ± 0.005 | +0.007 ± 0.003 | +0.011 ± 0.003 |
| sum (fixed poses) | +0.252 ± 0.014 | +0.252 ± 0.013 | +0.195 ± 0.015 |

The refinements' own half maps gained +0.251 (0.160 to 0.411): a residual of -0.001. The same chain continued without
polishing (refinement, CTF refinement, two more refinements; its own band 3.54-2.84 Å) measured CTF refinement +0.172
± 0.012 and realignment +0.016 ± 0.004, a sum of +0.187 ± 0.008 against +0.186 for its own half maps. On both data
sets the CTF refinement gave most of the gain, polishing 40-55 % of the CTF refinement's gain (0.029 / 0.053 on
beta-galactosidase, 0.068 / 0.171 on T20S), and the realignments a few hundredths at most.

## Reading the results

- **The sentence and the table**: one row per step with its gain ± one standard error in the top-band mean FSC, the
  middle-band mean FSC, the 0.143 crossing (negative = finer) and, with a model, the map-model FSC. Grey values are
  within noise. The sum row is the change from the first to the last state; the last two rows compare it with the
  refinements' own half maps.
- **A step within noise** did not change the map measurably on this data set. It may still matter later (a polishing
  whose gain appears only after a second CTF refinement): run the job on the longer chain to see.
- **A large residual** means the refinements did something the fixed-pose reconstruction does not: often the
  refinement's own mask or marginalisation. Compare the own and fixed values of the first and last refinement in the
  summary (`chain`).
- **The states table** gives every state's top-band FSC, crossing and map-model FSC, for checking the arithmetic.
- **gains.png** shows the step gains with their error bars and the FSC curves of the states with the bands.
- A **Refinement rounds** job runs this measurement at the end of its chain (`attribute`, on by default) on the
  rounds from its start to its best round, as run, in its starting mask and band, and shows the same card.

## Pitfalls

- **Small data sets.** With few micrographs the jackknife groups are small and the standard errors large; most steps
  then read as within noise. That is the honest answer, not a failure of the step.
- **Reading one order as the truth.** The split of the total between steps depends on the order; compare the two
  orders when steps may interact.
- **Particles left out.** Particles whose half set differs between states are left out of every state, and more than
  2 % of them is warned; a large number means the chain was not refined with stable half sets, and the measurement covers fewer particles than the chain.

## References

{{refs efron_stein1981 scheres_chen2012 chen2013}}
