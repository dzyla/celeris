# StatePathway: free-energy landscape and pathway

## In plain words

**Experimental.** The populations, free energies and barriers of this job are not yet calibrated. On two or three
coordinates (the default takes up to three reproducible modes) the measurement noise is modelled axis by axis,
whereas the noise of one particle's coordinates is correlated between the modes; and the rate of false states and
the coverage of the error bars have not been measured on sets with known populations. Until both are measured, read
the states and barriers as leads and check a state with a 3D classification at fixed poses ([[class3d]]).

A protein at work changes between several shapes. If you know the shape of each of many thousand particles, you can
count how many are in each one. Shapes that are comfortable for the protein are common, and those on the way between
them are rare.

This step draws the counts as a landscape with valleys and ridges. The valleys are the common shapes. The step joins
the valleys that lie closest to each other and reads how high the ground rises on the way between them. Each single particle is measured with much
noise, so the step takes that blur into account and gives every count an error. The landscape does not show in which
direction the protein walks; that you have to know from elsewhere.

## The problem

A variability analysis ([[modes3d]]) places every particle at a point $z_i$ of a low-dimensional space
in which the map changes. **StatePathway** (*Landscape and pathway*) reads those coordinates as a population and asks
what the population says: where the particles crowd (the **states**), how deep the dips in particle density between
them are, which states are neighbours and along which route, what the states look like as maps and atomic models, and
what changes from one state to the next. The quantity it measures is the **population** of each state, with an error.
Under an assumption stated below, a ratio of populations is a free-energy difference,
$\Delta G = -k_B T \ln (P_a / P_b)$, and the job also reports it, in $k_BT$ and kcal/mol. The job gives an order of
the states; it gives a direction only when the user states which end comes first.

Two problems stand between the coordinates and the populations. Each $z_i$ is a measurement with noise: one particle
image says little about where the particle lies along a mode, so a histogram of the measurements is the true density
blurred by that noise, with dips too shallow, minima too wide, and two states possibly merged into one. And a
population without an error is not a result: the error must come from the units that are actually independent, the
micrographs (particles of one micrograph share ice, defocus and drift) and the two gold-standard half sets.

## The idea in simple terms

Picture a valley with two lakes, seen from an aeroplane through haze. Count the houses on the ground: where they are
dense the ground is low and habitable; between the lakes, where few houses stand, there is a ridge. The haze blurs
every house's position by a different amount, so the counts smear across the ridge and make it look lower than it is.
StatePathway first removes the haze (each particle's known measurement noise), then reads the depth of each lake (a
state's population), the height of the ridge between them (the dip), and joins the lakes that lie closest to each
other by straight lines, reading the height of the ground along each line.

The picture assumes that the houses stand where people chose to live, at equilibrium. For particles that means the
ensemble in the vitrified ice reflects the ensemble in solution; the next section states what that rests on.

## The model

**From populations to free energy.** If the particles were in thermal equilibrium before vitrification, and the
cooling froze that ensemble without letting it relax, the density of particles at $z$ is the Boltzmann weight of the
free energy there (Fischer et al. 2010; Dashti et al. 2014):

$$G(z) = -k_B T \ln p(z) + \mathrm{const}$$

How far plunge cooling can shift an ensemble before it freezes has been estimated by simulation (Bock and Grubmüller
2022). The job states this **equilibrium-quench assumption** on its page and in its report; it does not test it. Each
of the following can move a population beyond its reported error, and the job measures none of them:

- *Equilibrium before vitrification*: the ensemble must be at equilibrium at a known temperature, and cooling must be
  fast compared with the transitions between states. The temperature (`temperature_k`) is an assumption, so values in
  kcal/mol scale with it; values in $k_BT$ do not.
- *Selection*: picking, 2D and 3D cleaning, and adsorption to the air-water interface can enrich or deplete states.
  The populations are those of the particles that reached this job, not of the sample.
- *The coordinates*: $p(z)$ is the density along the coordinates of one model fitted to these particles. A coordinate
  that misses the motion that separates two states merges them; one that mixes motions can split a state or move a
  dip. Other modes, another latent model or another mask give another landscape.
- *Particles left out*: particles whose coordinate is hardly determined (below) are not counted. If they belong more
  to one state, its population is underestimated.

**Each particle's measurement noise.** Modes3D's coordinate solve gives, for each particle, the posterior of $z_i$ under the prior
$\mathcal{N}(0, I)$: $\Sigma_i = (I + M_i)^{-1}$ and $E[z_i] = \Sigma_i b_i$, where $M_i$ is the precision the image
carries about $z_i$. The stored coordinate $E[z_i]$ is shrunk towards the prior mean. The job undoes the shrinkage per
dimension, with $s_i^2$ the posterior variance of that dimension:

$$\hat z_i = \frac{E[z_i]}{1 - s_i^2}$$

$$\mathrm{Var}(\hat z_i) = \frac{s_i^2}{1 - s_i^2}$$

This is exact when $M_i$ is diagonal, and a diagonal approximation otherwise: the coordinate solve inverts a full $K \times K$
precision, and only the diagonal of the posterior covariance is used here. For example, with a precision $M$ of rows
(2, 1) and (1, 2), a maximum-likelihood coordinate (1, 0) gives the posterior mean (0.625, 0.125) and the diagonal variances 0.375, and the formula returns (1, 0.2), not (1, 0).
Where the modes are correlated in a particle's image, the coordinates and their noise are therefore approximate.

Modes3D stores $s_i$ (columns `mode_k_sd`); where a Modes3D job lacks them, the job computes the posterior once more with that
job's own mean and modes and checks that the recomputed coordinates agree with the stored ones (`pass_check` in the
summary). Particles whose posterior variance exceeds 0.9 of the prior carry almost no information and are left out.
Only reproducible coordinates are used: by default the landscape spans the Modes3D modes whose half-set correlation
is at least 0.5 (at most three). A mode named in `modes` that does not reproduce is refused unless
`allow_unreproducible` is set, and then carries a warning; the modes not used are listed with the reason in the
summary's `left_out`.

**Removing the noise.** The density of the true coordinates is estimated on a grid by expectation-maximisation with
Gaussian noise of a different size per particle (the noisy-measurement model of Bovy et al. 2011). The particles are
grouped by noise level (12 groups); each group's measurements are binned onto the grid, and one EM step is a
Richardson-Lucy update over the groups,

$$w \leftarrow w \cdot \sum_g K_g * \frac{h_g}{K_g * w}$$

with $w$ the density on the grid, $K_g$ the Gaussian of group $g$'s noise (plus the binning's own blur, $\Delta^2 / 6$
per axis for a grid step $\Delta$), $h_g$ the group's histogram and $*$ a convolution, followed by a small Gaussian
smoothing of $w$ (the smoothed EM of Silverman et al. 1990), which keeps the iteration from fitting noise spikes.

**States and dips.** A basin of $G$ is a state when it holds at least `min_population` of the particles and its dip,
$G_{\mathrm{saddle}} - G_{\min}$, is at least `min_barrier_kt` and at least twice its error. The dip is a dip in the
density of particles along the coordinates, not a kinetic barrier: a rate needs a pre-factor (diffusion along the
coordinate) that these data do not measure.

## A worked example

Figure 1 runs the job's landscape function on 20,000 simulated one-dimensional coordinates: two states, 65 % and
35 %, each particle measured with noise whose standard deviation is drawn between 0.25 and 0.8 of the prior's. The
free energy of the raw measurements shows dips of 0.86 and 0.36 $k_BT$; the deconvolved one shows 2.13 and 1.70
$k_BT$, near the true landscape (2.55 $k_BT$ at the saddle from the deeper side), and the states' populations come out
as 64.7 ± 0.5 % and 35.3 ± 0.5 % against the 65.1 / 34.9 % drawn (computed by scripts/wiki_figures/hetero.py, figure
statepathway-deconvolution). A histogram-based reading would have called the second state's dip insignificant.

{{figure statepathway-deconvolution "Deconvolution of the measurement noise, computed with `celeris.statepath.landscape` on 20,000 simulated particles in two states. a: the true and the measured coordinates. b: the free energy of the true density (dashed), of the measurements (orange) and after deconvolution (green, with its bootstrap standard deviation as a band), with the states the job finds and their populations."}}

## The algorithm

1. **Coordinates.** Read the chosen modes (`modes`, or every reproducible mode, at most three), with each particle's
   measurement noise (`noise`: the stored posterior or a recomputed one).
2. **Grid.** 160 points in 1D, 64 per axis in 2D, 32 in 3D (`grid` 0).
3. **Smoothing width.** First by cross-validation between the half sets: the density is fitted on one half and the
   other half's measurements are scored under it, convolved with their own noise, in both directions; the smoothest
   width within one standard error of the best score is taken. Then the least smoothing at which the two halves, each
   fitted alone, find as many basins as all particles together, with minima within 6 % of the grid's length. Both
   rules are heuristics, not hypothesis tests; no false-state rate has been measured on simulated one-state sets.
4. **Deconvolution** (`deconvolve`) at that width; the bootstrap replicas and the half-set fits start from a flat
   density, so they cannot inherit the full fit's fine structure.
5. **Basins** by persistence (Chazal et al. 2013): grid points are taken in order of rising $G$, and two basins that
   meet merge when the dip of the shallower one is below `min_barrier_kt`. A basin is kept as a state by the rule
   above. The states' boundaries are drawn by flooding $G$ from their minima (a seeded watershed: every grid point
   joins the minimum it reaches by the lowest route).
6. **Route.** The states are connected by their positions in the latent space: the minimum spanning tree of the
   Euclidean distances between the states' centres, or the order given in `route_order`. When the tree is a chain,
   the states have a linear order. Between two connected states the route is the straight line between their
   centres, sampled at one point per grid step. $G$ is read along that line and reported (its highest value, where it
   lies, and its rise above each state's minimum); it does not decide which states are connected or where the line
   runs. The saddles between touching basins are reported beside it.
7. **Errors.** A bootstrap over micrographs (`bootstrap` rounds) and the two half sets fitted separately (with Modes3D's
   half check, each particle at its coordinate in its own half's model). Every replica and each half draws its own
   boundaries, flooded from the full fit's minima on its own landscape. An error is the larger of the bootstrap
   standard deviation and half the difference between the halves. The summary records how many replicas, and whether
   each half alone, find the same states (`uncertainty`).
8. **Sensitivity** to the job's own choices (`sensitivity` in the summary): the number of states at dip floors of
   0.25, 0.5, 0.75 and 1 $k_BT$; the number of states and populations at each candidate smoothing width; and, per
   saddle, the populations if the boundary lay anywhere where $G$ is within 0.25 or 0.5 $k_BT$ of the saddle.
9. **Maps.** The latent model's map at each state's centre and at the highest point of $G$ on each straight
   connection of the route; the difference of each
   state's map from the mean; with `reconstruct`, a gold-standard reconstruction of each state's core particles (the
   particles whose probability of that basin is at least `core_probability`) at their poses, with half maps and FSC.
10. **Presence** (with `model`, or a Fit model or Refine model job as input): the model is docked once into the mean
    map ([[fitmodel]]'s global search, or placed by its fit job) and that one placement is put into every state's map
    (its own reconstruction, else the latent model's map at its centre), low-passed to the latent maps' resolution so
    that a chain which moves by a few Å stays in its zone. When the model fits the mirrored map better, the mirrored
    maps are measured ([[symmetry]], "The hand").
11. **Models of the states**: with a model and two states or more, the job queues a [[modelmorph]] job on its own
    states (their reconstructions in the route's order, with `elastic_weight`, `iters` and `rigid_bodies`), which runs
    when the pathway has finished. That job fits the model into each state's half map 1 with half map 2 free, measures
    what fitting alone changes (its noise floor) and reports bodies, hinges, interfaces and the bonds and contacts that
    change from state to state. It is the one place where models are fitted to states; the pathway itself keeps only
    the input model as docked into the mean map. A pathway run without a model gets that job from *Models of the
    states* on its page.
12. **Direction**, only from `anchor_state` or `anchor_chain`.

## What changes from state to state

- **Presence**: each chain's mean density in its zone of the docked input model (heavy atoms within 3 Å, each voxel
  to its nearest chain), in each state's map, divided by the median over chains of the same map (level 1: a typical
  chain). A chain is absent from a state when its level is below `occupancy_threshold` (0.5) of its highest level over
  the states, or below a quarter of the typical chain. Beside the level, the share of the chain's atoms inside the
  state map's contour (the level enclosing the volume of the supported chains) and its CC, as [[fitmodel]]'s chain
  support measures them. The same placement is used for every state: a chain absent in a state reads as absent,
  while one that only moves keeps most of its low-passed density.
- For a linear latent model the map at $z$ is the mean plus $\sum_j z_j \sigma_j v_j$, so each chain zone's density
  is exactly linear in $z$, and every chain's level is drawn along the whole route without making maps. Where a level
  falls below zero, or outside the 1 to 99 % range of the measured coordinates, the map is extrapolated: it shows the
  direction of the change, not a structure.
- **Between consecutive states** (the [[modelmorph]] job on the states): bodies and hinges, interfaces, and the
  hydrogen bonds, salt bridges and contacts that change, each against what fitting the same state's two half maps
  changes, and each step labelled with the two states' populations and the free-energy difference.
- **Comparison with 3D classes**: with a Class3D input, each class's particles are tabulated over the states' cores,
  with the normalised mutual information between classes and states, $I(C; S) / \frac{1}{2}(H(C) + H(S))$ (0:
  independent, 1: the same partition). Agreement is reported, not imposed: a discrete classification of a continuum
  can cut it anywhere.

**No arrow of time.** The order along the route comes from the distances between the states (or from
`route_order`). An equilibrium ensemble has no arrow of time: the same populations arise whichever way the reaction
runs, so nothing in the data says which end is the start. The job reports a direction only from the user: `anchor_state` (the state that comes first; it must be
an end of the route), or `anchor_chain` (a chain such as a tRNA or a factor whose density is present in exactly one
end state; that end comes first or last by `anchor_chain_end`). Changing the anchor on the job page recomputes the
direction without running the job again.

## Symmetry copies

A Modes3D job solved at the poses of a [[symexpand]] job (or of a refinement of one) has one coordinate per symmetry
copy: copy $k$ of a particle is the same image at the pose $A S_k$, so with a mask on one subunit the coordinate of
copy $k$ describes subunit $k$. StatePathway then makes one landscape point per copy, and the populations are shares
of the copies (of the subunits), not of the particles. The copies of one particle are not independent: they come from
one image, with one defocus, one ice layer and one noise realisation. Two choices keep the error estimates honest:

- every copy of a particle is in that particle's half set (the Modes3D job's own split, else the poses job's, else a
  random split drawn per particle), so the two half-set landscapes share no image;
- the bootstrap resamples micrographs, and all copies of a particle lie on one micrograph, so they enter or leave a
  replica together and their correlation is carried into the error. Without micrograph numbers the resampled unit is
  the particle, never the single copy.

The core reconstructions take each copy's image (loaded once per particle) at the copy's expanded pose, so a state's
map shows the subunit inside the mask in that state; the other subunits of the same particles are averaged over their
own states. The job's table holds one row per (particle, copy) with a copy column, as a Class3D of copies does: a
Select of a state records the copies it keeps, Class3D and LocalRefine take exactly those copies at their expanded
poses, and Reconstruct or Refine3D at the job's poses take one copy per particle.

The mask decides what the coordinates measure. With a mask on the whole symmetric particle the copies of one particle
are the same density in rotated frames, so the landscape counts every particle once per operator instead of measuring
each subunit. The job measures the overlap of the Modes3D mask $m$ with its own symmetry-rotated copies,

$$o = \frac{1}{|G| - 1} \sum_{S \neq I} \frac{\sum_x m(x)\, m(S^{-1} x)}{\sum_x m(x)^2},$$

about 0 for a mask on one subunit away from the symmetry axes and about 1 for a mask on the whole particle, and
warns (it never refuses) when $o > 0.5$. A mask that sits on a symmetry axis covers its own copies under the rotations
about that axis and reads high for that reason.

## In the code

The measurement noise from a posterior:

{{code celeris.statepath.unshrink}}

The deconvolution, a Richardson-Lucy update per noise group followed by the smoothing:

{{code celeris.statepath.deconvolve}}

The whole landscape with its states, saddles, route and errors:

{{code celeris.statepath.landscape}}

The connections between the states by their distances, and the straight route between two of them:

{{code celeris.statepath.distance_tree}}

{{code celeris.statepath.straight_path}}

The boundaries every replica draws for itself, and the direction from the anchors:

{{code celeris.statepath.seeded_basins}}

{{code celeris.statepath.direction}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `modes` | (reproducible) | Modes3D: the modes whose coordinates span the landscape ("1" or "1, 2"); empty: every mode that reproduces between the half sets, at most 3. |
| `allow_unreproducible` | off | Also use coordinates that do not reproduce between the half sets. |
| `deconvolve` | on | Remove each particle's measurement noise from the density; off: the density of the measurements, with lower dips. |
| `noise` | auto | The measurement noise: auto (the stored posterior; recomputed for a Modes3D job without it), posterior (always recomputed), stored (the stored posterior only; without one nothing is deconvolved). |
| `grid` | 0 | Grid points per dimension; 0: 160 in 1D, 64 in 2D, 32 in 3D. |
| `min_barrier_kt` | 0.5 | Least dip of a state ($k_BT$); it must also be twice its error. |
| `min_population` | 0.02 | Least share of the particles in a state. |
| `bootstrap` | 50 | Bootstrap rounds over micrographs. |
| `core_probability` | 0.8 | A particle belongs to a state's core (its reconstruction and table class) at this probability of the basin or more. |
| `temperature_k` | 277 | The sample's temperature before plunging (K); used only for kcal/mol. |
| `reconstruct` | on | Gold-standard reconstruction of each state's core particles. Refused for a Modes3D job over subtomogram particles (tilt stacks): set it off there; a state's map from its tilt stacks: a Select of its class, then TomoReconstructParticle. |
| `state_res_a` | 0 | Resolution limit of those reconstructions (Å; 0: twice the particles' pixel size). |
| `sym` | C1 | Symmetry of the reconstructions. |
| `model` | (none) | An atomic model for the states: a PDB ID or a .pdb / .cif file; empty: the model input's, or none. |
| `chains` | (all) | Only these chains of the model. |
| `compare_models` | (none) | Other models docked into the mean map the same way and scored: which model the map supports. |
| `elastic_weight` | 1.0 | Passed to the Model along a motion job on the states: weight of its elastic network. |
| `iters` | 200 | ... its L-BFGS iterations per blur level and frame. |
| `rigid_bodies` | 2,4 | ... its levels of structural domains moved as rigid bodies first in each frame; empty: off. |
| `occupancy_threshold` | 0.5 | A chain is present in a state when its level is at least this share of its highest level over the states (and at least a quarter of the typical chain's). |
| `route_order` | (none) | The states' order along the route (state numbers, e.g. 2, 1, 3); empty: the states are connected by the minimum spanning tree of their distances in the latent space. |
| `anchor_state` | 0 | The state that comes first (its number in the states table); 0: no direction. |
| `anchor_chain` | (none) | Or: the chain whose density marks one end of the route. |
| `anchor_chain_end` | first | Whether the end state holding that chain comes first or last. |
| `seed`, `gpus` | 0, auto | Seed of the bootstrap and random half sets; the GPUs used. |

## Reading the results

The page reads from the top. The first panel gives one sentence with the states, their populations and ratio, the
dips between them, whether the half sets and the bootstrap find them and whether the job's choices change their
number; "How to read this page" (folded) explains the quantities below.

- Landscape: $G$ along the coordinate (1D) with its bootstrap band, the states' basins shaded and numbered, the
  saddles marked and, dashed, the measurements' own density without deconvolution (its dips are the ones a histogram
  would show); stretches outside 1 to 99 % of the measured coordinates are shaded grey. A 2D landscape is a surface
  with contours 1 kT apart and the route; a 3D one is shown as the lowest $G$ over the third coordinate. Beside it, a
  linear latent model's map at the point under the pointer: moving along the coordinate shows what it changes (By
  change colours the surface by the change from the mean). A click pins the point; a click inside a basin also shows
  that state below.
- States: each state's map (its core reconstruction, else the latent map at its centre) with the input model as
  docked into the mean map in the 3D viewer, shown mirrored when the model fits the other hand; its population, core particles, resolution,
  files, and a Select job of its core particles (two states or more). The table lists every state's population with
  the half-set values and the bootstrap's 5 to 95 % range, $\Delta G$, core particles, map and model.
- With one state there is no route, order or comparison between states: the page says so, and the sensitivity table
  shows whether any dip floor or smoothing width tried would have split it.
- Order and anchor, the models of the states (the queued Model along a motion job), chains whose density changes,
  route.png ($G$ along the route and, for a linear latent model, the chains' densities; two states or more), how
  reliable it is (half sets, bootstrap, sensitivity, the 3D classes), symmetry copies, assumptions, details and files.
- The models of the states, their validation (CC_mask and Q-score against each state's half map 1 and the free half
  map 2, so overfitting shows as a difference between the halves) and the changes from state to state (bodies,
  hinges, interfaces, bonds, each step against the fit alone) are results of that [[modelmorph]] job and are read on
  its page.
- Files: report.json, landscape.json (the grid, $G$, its standard deviation, the path), path.cxc (the latent model's
  maps along the route in ChimeraX), models/docked.cif (the input model docked into the mean map), and the figures
  landscape.png, states.png and route.png (the last two only with two states or more).

## Pitfalls

- **The hand of the maps in ChimeraX**: when the docked model fits the mirrored map, the chains' density is measured
  in the mirrored states' maps and the page shows them mirrored (a warning says so), but the files keep their own
  hand: the reconstructions, the frames and path.cxc. Flip those maps' hand ([[volumetools]]) before comparing them
  with models/docked.cif.
- **States from a choice, not the data**: read the sensitivity line first. A state that disappears at the next dip
  floor or smoothing width, or that one half set does not find, is not established.
- **Models lag large motions**: the restrained fit into maps at the latent model's resolution follows a motion only
  part of the way. On a simulated linear model of PDB 6CVM with a domain turned by 0, 7.5 and 15° (8 Å; the mean = the
  7.5° map, one mode = the difference of the end states' maps; 30,000 particles' coordinates in three states with
  their noise, no images), the job found the populations of the 0, 7.5 and 15° states (29.7 ± 0.3, 60.2 ± 0.2 and
  10.1 ± 0.2 % against 29.8, 60.1 and 10.1 % drawn), and the states' models reached 3.2, 3.0 and 6.9° from the
  linear-mode maps: the 0° state's model stayed with the middle state's (scripts/statepath_eval.py, mode model). A
  linear mode represents a rotation only to first order. Read the models'
  domain angles as approximate, and larger turns as underestimated.
- **A series moves more than the states**: a Modes3D series spans $-2$ to $+2$ standard deviations of a mode, which
  can be farther than the distance between the states.
- **Selection-dependent maps**: the state cores come from coordinates fitted on both half sets together, so their
  FSC is that of a selection (`validation`); the route's frames are maps from all particles and are not
  cross-validated.
- **Direction**: the order of states is a result; their direction in time is an input.
- **Symmetry copies with a whole-particle mask**: on a SymExpand job's copies the landscape measures each subunit only
  when the Modes3D mask covers one subunit. The summary's copies record gives the mask's overlap with its rotated
  copies, and a warning says when it is above 0.5; solve the modes again with a mask on one subunit (a MaskCreate
  job) in that case.

## References

{{refs fischer2010 dashti2014 bock_grubmuller2022 bovy2011 silverman1990 chazal2013 hayward_berendsen1998 atilgan2001 shrake_rupley1973}}
