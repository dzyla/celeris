# MultiBody: rigid parts of a flexible particle, refined apart

## In plain words

Take many photographs of a person who is waving, and line them up on the body. The average shows a sharp body and a
blurred arm. The same happens to a protein with a moving part.

This step treats the protein as a few solid parts that move against each other. For each picture it removes all parts
but one, lines up what is left, and then does the same for the next part. Every part gets a map of its own, and you
learn how the parts move. A part that is too small cannot be lined up by itself, because too little of it can be seen
in a single noisy picture.

## The problem

A consensus refinement ([[refine3d]]) gives every particle one pose. If part of the particle moves, the pose fits the
largest, best-defined part, and the moving part is averaged over all its positions: it is blurred, and its resolution
is far worse than the rest. Masking that part and refining it alone ([[localrefine]]) helps only if the rest of the
particle does not dominate the alignment, which it does when the moving part is small. **Multi-body refinement**
(Nakane et al. 2018) treats the particle as a few rigid bodies, a domain on a hinge or a subcomplex on a flexible
linker, and gives each body its own orientation and shift in every image, found against that body's own map on the
image with the other bodies subtracted. It returns a sharper map of each body, a composite map of the whole particle,
and the principal motions of the bodies relative to each other, written as series of maps.

MultiBody is experimental: on EMPIAR-10180 (a pre-catalytic spliceosome with four bodies), the most mobile body stays
below the consensus map by half-map FSC between 8 and 20 Å.

## The idea in simple terms

Picture a photograph of a person waving, taken many times from different directions. Averaging the photographs, each
aligned on the torso, gives a sharp torso and a blurred arm. Aligning on the arm instead would blur the torso, and the
arm is too small to align on while the torso is in the picture. Multi-body refinement erases the torso from each
photograph, using the torso map at the torso's pose, aligns the arm on what remains, and then does the same the other
way round. Each body is aligned on its own signal, and the set of poses tells how the arm moves relative to the torso.

The picture leaves out two things: where the masks of two bodies overlap, the density there must be assigned to one
of them; and a body too small to carry signal on its own cannot be aligned at all, which the job tests and reports.

## The model

Body $b$ is a map $V_b$ held centred on its mask's centre $c_b$ (the mask-weighted centre, rounded to a voxel), so its
rotations turn about $c_b$. In particle $i$ it has a pose $(A_{ib}, t_{ib})$, a rotation and an image shift in Å, and
the image is the sum of the bodies' projections ([[projection]]), each multiplied by the particle's CTF $c_i$
([[ctf]]), plus noise $N_i$:

$$X_i(k) = c_i(k) \sum_b e^{-2\pi i\, k \cdot t_{ib}}\, P[V_b](A_{ib})(k) + N_i(k)$$

At the start every body sits where the consensus put it: $A_{ib} = A_i$ and $t_{ib} = t_i + (A_i c_b)_{xy}$. What is
estimated is how each body departs from that, in the map frame:

$$Q_{ib} = A_i^T A_{ib}$$

$$\Delta_{ib} = t_{ib} - t_i - (A_i c_b)_{xy}$$

$Q_{ib}$ is the body's turn about its own centre (a map point $p$ goes to $c_b + Q (p - c_b)$), $\Delta_{ib}$ the move
of its centre in the image.

**Subtracting the other bodies.** To score a candidate pose of body $b$, the other bodies are subtracted at their
current poses. Where two masks overlap, the density there would otherwise be removed with the neighbour and missing
from body $b$'s image. By default (`overlap` exclusive, the rule of Nakane et al. 2018) each other body $b^{\prime}$ is
subtracted only where it lies outside body $b$'s mask $M_b$:

$$r_{ib} = X_i - c_i \sum_{b^{\prime} \neq b} e^{-2\pi i\, k \cdot t_{ib^{\prime}}}\, P\left[V_{b^{\prime}} M_{b^{\prime}} (1 - M_b)\right](A_{ib^{\prime}})$$

The overlap's density then stays in the image body $b$ is scored on, and body $b$'s map, rebuilt from those
residuals, holds all the density inside its mask. With `overlap` shared, the other bodies' whole masked maps
$V_{b^{\prime}} M_{b^{\prime}}$ are subtracted and the overlap's density is split between the bodies, a split the data
do not determine and each half set makes differently.

**The score.** The residual is compared with the body's model $m = c_i\, e^{-2\pi i\, k \cdot t}\, P[V_b](A)$ by the
Gaussian log-likelihood ([[likelihood]]) plus priors on the departure from the consensus:

$$L(A, t) = s \sum_k \frac{w_k}{\sigma^2(|k|)} \left(2\, \mathrm{Re}(\bar{r}_k m_k) - |m_k|^2\right) - \frac{\theta^2}{2 \sigma_{ang}^2} - \frac{|\Delta|^2}{2 \sigma_{shift}^2}$$

Here $\theta$ is the angle of $Q$ (degrees) and $|\Delta|$ the centre's move (Å). $w_k$ counts each independent
Fourier coefficient once ($\frac{1}{2}$ on the $k_x = 0$ column of the half spectrum, which holds each coefficient and
its mate, and 1 elsewhere). $\sigma^2$ is the noise power per shell, measured from the residual of the whole model in
the previous iteration, and $s$ the share of the box inside the soft circle (1.5 times the particle radius) that
windows the residual: the window correlates neighbouring Fourier components, and $s$ keeps the likelihood from
counting them as independent. $\sigma_{ang}$ and $\sigma_{shift}$ are the prior widths.

**The maps.** Each body's map is reconstructed from the images with the other bodies subtracted at the new poses, the
back-projection of [[reconstruct]] with $r_{ib}$ in place of $X_i$.

**The composite map.** The bodies' maps are stitched into one map of the whole particle. With exclusive overlaps every
body's map holds all the density in its mask, so in an overlap the maps are not added but shared out, each voxel taken
mostly from the body whose mask is strongest there:

$$w_b = \frac{M_b^4}{\sum_{b^{\prime}} M_{b^{\prime}}^4} \min\left(1, \sum_{b^{\prime}} M_{b^{\prime}}\right)$$

$$V_{comp} = \max\left(0, 1 - \sum_b M_b\right) V_{cons} + \sum_b w_b V_b$$

$V_{cons}$, the consensus map at the consensus poses, fills the box where the masks leave room. A plain average over an
overlap would mix a body's sharp density with its blurred copy in the neighbour's map. With shared overlaps each body's
map holds only its share, and the composite adds the masked maps: $\max(0, 1 - \sum_b M_b) V_{cons} + \sum_b M_b V_b$.

{{figure multibody-overlap "Two bodies on a line, with soft masks that overlap by 20 Å (shaded). a: the map and the two masks. b: the image body A is scored on, after body B is subtracted: with exclusive overlaps (the default) only the part of B outside A's mask is removed, so the joint density stays whole; with shared overlaps half of it is removed with B. c: the weights of the composite map (exclusive overlaps): each body's map where its mask dominates, both halves in the overlap, the consensus map where the masks leave room."}}

## A worked example

Simulated particles show what the job recovers when the answer is known: 2,000 particles in a box of 64 pixels, with
CTF and noise, of a two-body particle in which body B turns about a hinge axis 30 Å from its centre by a known angle
per particle, uniform between $-20°$ and $20°$. After MultiBody on its defaults except `res_start_a` 12 Å (the
default would start at 10 Å here; measured by tests/test_wph_multibody.py::test_multibody_recovers_hinge;
[record](https://github.com/dzyla/celeris/blob/main/records/data/multibody-sim-044.json)):

- the recovered angle about the hinge against the true one: correlation 0.990, slope 0.95, median error 1.07° (1.59°
  for the turn off the hinge axis);
- the first principal motion is the hinge: 97 % of the variance, its scores correlating 0.99 with the true angle;
- body B's map against the true B, mean FSC between 12 and 8 Å: 0.96, against 0.48 for the consensus map;
- body A, which does not move, is left at its consensus poses (its own poses did not explain the held-out image
  frequencies better; median turn 0.0°), and its masked resolution is 8.7 Å against 8.0 Å for the consensus in the
  same mask.

On a pair of bodies whose masks overlap by about 4 Å, the default exclusive overlaps gave a hinge correlation of
0.987, a median error of 1.42° and body B's map against the truth 0.952 (measured by
tests/test_wph_multibody.py::test_multibody_overlapping_masks). Figure 1 shows why shared overlaps are not the default:
with them the joint's density is split between the bodies by the poses.

## Gold-standard halves

Every particle keeps its half set from the consensus refinement ([[fsc]]): it is compared with and reconstructed into
its own half's body maps only, from the start (the consensus is reconstructed per half at the consensus poses) to the
end. Each body's resolution is the corrected masked FSC of its two half maps in its own mask. A common move of one
body in all particles of a half set is not a motion (it moves the body's map instead), so after every iteration the
mean turn and the mean displacement of each body are taken out of each half set's poses; left in, the two half maps
of a mobile body drift apart.

With the class-seeded start (`seed` latent) the particles are first grouped by a latent job's coordinates, which were
fitted to both half sets together. Each half set's bodies are fitted into that half set's own group maps, but the
grouping is shared, so the job's half-set record says unknown instead of verified.

## The algorithm

1. Read the consensus poses and half sets; load the particle images (unmasked, as every 3D job: [[refine3d]]); put
   each body mask on the working box and find its centre and radius.
2. Reconstruct the whole particle per half at the consensus poses and cut each body out with its mask (with shared
   overlaps, with the partition-of-unity weights $M_b / \max(1, \sum_{b^{\prime}} M_{b^{\prime}})$, so that the
   overlap is not counted twice). Weight the references by $\sqrt{2F / (1 + F)}$ of their FSC $F$ and low-pass them at
   the starting resolution: `res_start_a`, or the consensus resolution, at least 10 Å. The first noise spectrum comes
   from the residual of this model on the first four batches of particles.
3. Set the first angular step: `step_deg`, or the angle that moves the largest body's edge by half the starting
   resolution, between 1° and 5°. It halves every iteration from the second, down to `min_step_deg`.
4. **E-step**, every body against the others' poses of the previous iteration: $(2n+1)^3$ candidate rotations around
   $A_{ib}$ ($2n + 1$ in-plane steps times a $(2n + 1)^2$ grid of tilts, $n$ = `n_local`) times a 5 x 5 grid of
   shifts. The shift step is the move of the body's median radius under one angular step, at most a quarter of the
   alignment resolution; the $\pm 2$ steps cover a turn about a hinge away from the centre, which also moves the
   centre. Each candidate's likelihood is multiplied by the prior. The new pose is the posterior mean over the grid
   (`pose` mean): where the images do not determine a body's pose it stays put, where they do it lies between grid
   points. With `prior` learned the prior widths start narrow (1.5° and 1.5 Å, about the accuracy of the consensus
   poses) and are re-estimated every iteration from the particles' posteriors, up to `sigma_ang_deg` and
   `sigma_shift_a`.
5. **M-step**, every body: back-project the images minus the other bodies at the new poses into the body's half maps,
   each particle at its `marginalize` most probable rotations weighted by their probability (the marginalised update
   of Nakane et al. 2018) or, with 0, at the one pose that `pose` selects (the posterior mean by default). Solve with the Wiener regulariser from the body's last
   FSC ([[reconstruct]]); compute the corrected masked FSC; mask, FSC-weight and low-pass the new references at the
   finest body's resolution, each body weighted by its own FSC below it. A mobile body's own FSC crossing jumps
   between iterations and is not a stable place to cut.
6. **Held-out test** (`accept` held_out, with `motion_check`): every body's poses are found again from each half of
   the image frequencies and scored on the other half against the consensus pose. A body whose own poses do not
   explain the held-out frequencies better than the consensus pose (z below 3 over the particles) is put back at the
   consensus poses, and every body is rebuilt once. The half-map FSC cannot make this decision: a motion-blurred body
   agrees with itself between its halves. The z of 3 is a fixed threshold on the mean held-out gain over its standard
   error, with no correction for the number of bodies tested.
7. After the last iteration: the relative poses $Q_{ib}$ and $\Delta_{ib}$, lifted into the map frame as
   $d_{ib} = A_i^T (\Delta_{ib}, 0)$; the composite map; the set of FSC curves of every body.
8. **Principal motions**: per particle a vector of 6 numbers per body (the rotation vector of $Q_{ib}$ in degrees and
   $d_{ib}$ in Å), centred, and its principal components by singular value decomposition. For each of the first
   `n_modes` components, `n_frames` maps from $-2$ to $+2$ standard deviations of its scores: every body at the mean
   pose plus the motion, turned and moved ($V_b(Q^T (x - c_b - d))$), and summed.

## In the code

The refinement is one function with its steps as inner functions. Look for `_models` (each body's CTF-modulated,
shifted projection), `_others` and `make_sub` (the other bodies as body $b$ sees them: outside its mask with exclusive
overlaps), the candidate grid `Rl` and shift grid `so`, `regauge` (the mean move of each half set taken out),
`reconstruct` (the M-step from the residuals) and `make_refs`:

{{code celeris.multibody.multibody_refine}}

The principal motions of the relative poses, a plain SVD of the centred 6B-vectors:

{{code celeris.multibody.principal_motions}}

The motion check: each motion's scores correlated between the two pose estimates from disjoint halves of the image
frequencies (alternate 22.5° sectors of the half spectrum):

{{code celeris.multibody.motion_reliability}}

The maps along a motion: each body placed at the mean pose plus $z$ standard deviations of the component. An image
shows only the part of a body's displacement across the viewing direction, so the stored displacements average to a
share of the true one (two thirds for uniformly distributed views); the maps use the displacement divided by that
share, direction by direction:

{{code celeris.multibody.motion_series}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `body_masks` | (none) | The bodies: two or more MaskCreate jobs ([[maskcreate]]) or .mrc masks made on the consensus map. Together they should cover the particle and overlap a little at the joints. |
| `overlap` | exclusive | Where masks overlap: exclusive subtracts, for each body, only the other bodies' parts outside its mask, so the overlap's density belongs to the body being refined; shared subtracts their whole masked maps and splits the overlap. |
| `n_iter` | 6 | Iterations of local search and reconstruction. |
| `res_start_a` | 0 | First alignment resolution (Å); 0 = the consensus resolution, at least 10 Å. |
| `step_deg` | 0 | First angular step (°); 0 = from the starting resolution and the bodies' size (1° to 5°). Halves every iteration from the second. |
| `min_step_deg` | 1.0 | Finest angular step (°). |
| `n_local` | 2 | Steps searched on each side of the current orientation per rotation axis: $(2n+1)^3$ rotations per body and particle. Larger finds wider motions and is slower. |
| `sigma_ang_deg` | 10 | Largest prior width on each body's turn from the consensus (°). Smaller holds bodies near the consensus. |
| `sigma_shift_a` | 0 | Largest prior width on a body centre's move in the image (Å); 0 = 3 pixels. A body turning by $\theta$ about a hinge at distance $\ell$ moves its centre by about $\ell\theta$: allow for it. |
| `prior` | learned | learned: each body's prior widths start narrow and follow the data, up to the two widths above; fixed: the two widths as given, for every body and iteration. With fixed 10° and a body the images hardly determine, the poses spread over the whole search grid and the body's map collapsed (EMPIAR-10180). |
| `pose` | mean | mean: the posterior mean over the searched grid; max: the best candidate. |
| `marginalize` | 8 | Rotations per particle and body in the reconstruction, weighted by probability; 0: one pose. Inserted at one noisy pose per particle, a mobile body blurred further every iteration (EMPIAR-10180, SF3b: 8.8 to 14.7 Å in two iterations). |
| `accept` | held_out | held_out: a body keeps its own poses only if they explain held-out frequencies better than the consensus pose (needs `motion_check`); always: every body keeps them. |
| `motion_check` | on | Find every body's pose again on two disjoint halves of the image frequencies and test each principal motion against pose noise; about doubles the run time. |
| `n_modes` | 3 | Principal motions written as map series. |
| `n_frames` | 7 | Maps per motion, from $-2$ to $+2$ standard deviations. |
| `pivot` | centre | Experimental. centre: the search turns a body about its mask's centre; interface: about the centroid of its mask's overlap with the other masks, so a body hinged on its neighbour needs no centre shift. |
| `boot_iters` | 0 | Experimental wide start: that many first iterations at `boot_res_a` (15 Å) with the step held at `boot_step_deg` (4°), $\pm$ `boot_local` (4) steps per axis, the pose taken by `boot_pose` (mean), and the priors starting at the two widths. For bodies that move further than the fine search reaches. 0: off. |
| `seed` | off | Experimental class-seeded start: latent groups the particles along the coordinates of a Modes3D or ModeMaps job of the same particles (the `latent` input) into `seed_groups` (8) groups of equal size, reconstructs each group's half maps at the consensus poses to `seed_res_a` (15 Å), fits every body rigidly into each group's map, and starts each particle's bodies at their group's fit. The half-set record then reads unknown. |
| `local_reg`, `ref_denmod`, `particle_scale` | off | The refinement core's reference options ([[localreg]], [[densitymodify]]) and one contrast scale per particle. They act on the references each body is scored against, never on the maps subtracted for the other bodies. With `ref_denmod` a body's noise model comes from its half map outside the particle (no noise sample from two groups of particles, as the other refinements have), and a body whose particle nearly fills the box keeps its plain reference. |
| `max_res_a` | 0 | Finest resolution loaded (Å; 0: Nyquist). A coarser value gives a smaller working box $b$: memory is about $450\, b^3$ bytes per body, 3.6 GB per body at $b$ = 200 and 7.5 GB at 256. |
| `diameter_a` | 0 | Particle diameter for the image window (Å); 0 = from the extraction. |
| `gpus`, `scratch` | auto | The GPUs used and whether the particle stacks are copied to the scratch disk ([[refine3d]]). |

The other settings of the refinement core (symmetry, solvent mask, global search, insertion and pose options) do not
apply: the bodies are searched jointly and locally, in C1.

## Reading the results

- **Body resolutions** (`body_resolution_a`) against `consensus_body_resolution_a`, the consensus map's resolution in
  the same body mask. A moving body should gain clearly; a body that does not move may read a little worse than the
  consensus in its mask (body A of the worked example: 8.7 against 8.0 Å, at its consensus poses).
- A body's FSC in its own mask can flatter or mislead when the mask's soft edge reaches a neighbour's sharp density;
  judge the moving body by its map, by its FSC against a model, or by the composite map.
- **Turn from the consensus** (multibody.png, left; `turn_median_deg`): the spread of each body's rotation. A body that
  barely moves (well under a degree) was not flexible, or its signal is too weak to align alone. A body put back at
  the consensus by the held-out test is listed in `bodies_left_at_consensus` and in the log.
- **Principal motions** (middle: variance share per component; right: the scores of motions 1 and 2). A first
  component far above the rest is one dominant motion; a flat spectrum is noise or many small motions. The files
  motionNN_frameNN.mrc play the motion; motions.json holds each component's weights (which body, which axis).
- **Motion or pose noise** (`motion_split_r`, `motion_status`; the r over each bar, grey bars for noise). Pose noise
  has a covariance of its own, shaped by the bodies, so a variance share, or agreement between the two half sets'
  analyses, does not tell a motion from noise. Each particle's poses are therefore found twice, from independent
  halves of its image frequencies: image noise moves the two estimates apart, a motion the particle has is in both. A
  motion whose scores correlate below $\max(0.3, 5/\sqrt{n})$ between the two estimates ($n$ particles; pose noise
  alone reads $0 \pm 1/\sqrt{n}$) is marked noise, with a warning.

  On the hinge of the worked example the first motion reads r 0.98 (tests/test_wph_multibody.py::test_multibody_recovers_hinge);
  shaped pose noise of one state reads below 0.3 while the half sets' analyses of it agree
  (tests/test_multibody_null.py::test_pose_noise_reads_zero_and_a_hinge_reads_high). Both estimates share the references, the search grid and the
  consensus pose, so a bias of the search or an error of the consensus pose (all bodies turning together) is not
  excluded. A body centre's displacement is measured in the image plane only; its part along each particle's viewing
  direction is filled from a low-rank model of all the poses before the components are computed. Left at zero, that
  part made one motion look different from every view, and the view-dependent rest appeared as further components
  that the two estimates reproduced (tests/test_multibody_null.py::test_one_motion_seen_from_many_views_is_one_motion).
  With the fill, the second motion of the worked example (one simulated motion) reads r 0.14 and the first motion holds
  97 % of the variance (tests/test_wph_multibody.py::test_multibody_recovers_hinge). The
  0.3 limit is an empirical rule set from simulations, not a calibrated significance test, and a real motion
  with weak per-particle signal can read near or below it.
- The per-particle table holds every body's pose, its rotation vector, displacement and the motion scores. Select
  particles along a motion and refine or reconstruct them apart; [[modes3d]] is the density-based alternative.

## Pitfalls

- **A body with too little signal** to align on its own wanders: its turns spread towards the prior width and its map
  does not improve over the consensus. The held-out test puts it back at the consensus poses; give it a larger mask
  that includes a rigid neighbour, or merge it with one.
- **Masks that do not cover the particle**: density outside every mask is never subtracted and stays in every body's
  residual as noise. Make the masks together cover the particle, with a few ångströms of overlap at each joint.
- **Large motions**: a body that turns by more than $n \times$ the step from the consensus is outside the first search.
  Try `boot_iters` or a class-seeded start, or classify the states first ([[class3d]]) and refine each class.
- **Memory**: each body holds two padded reference volumes; with many bodies at a large box, set `max_res_a` to the
  resolution the bodies can reach.

## References

{{refs nakane2018 scheres_chen2012 rosenthal_henderson2003}}
