# Modes3D and ModeMaps: modes of variation at fixed poses

## In plain words

A map is an average of many thousand particles. If the protein moves, the average is blurred where it moves, and the
movement itself is lost.

This step asks in which ways the particles differ from each other. Think of photographs of a crowd in which each
person is seen once, from one side. No single photograph shows a whole movement, but if many people raise an arm, the
photographs taken together reveal it. The result is a few main changes, and for each particle how far along each
change it is. A change appears as density that fades in one place and grows in another, so a large movement looks like
a cross-fade and not like a film.

## The problem

A consensus refinement averages every particle into one map. If the particles differ (a domain that swings, a
subunit that is present in some and absent in others), the map blurs where they differ, and the refinement says
nothing about how. 3D classification ([[class3d]]) asks for a fixed number of discrete states; a continuous motion has
none. **Modes3D** asks a weaker question that has an exact answer: which few density changes explain most of the
differences between the particles, given that each particle is seen only once, in one direction, through its CTF and
in noise. The particles keep the orientations and shifts of a consensus refinement; what is fitted is a mean map, $K$
**modes** (difference maps) and $K$ coordinates per particle. It is probabilistic principal component analysis (PCA) of
the density, solved by expectation-maximisation in Fourier space, as described by Tagare et al. (2015) and Punjani and
Fleet (2021), with the probabilistic PCA of Tipping and Bishop (1999). **ModeMaps** (*Variability maps & clusters*)
turns a finished Modes3D job into maps: a volume series along a mode, reconstructions of the particles in bins along a
mode or in clusters of their coordinates, or a series along a path drawn in the volume explorer.

## The idea in simple terms

Each particle image is a single noisy projection, so the density of one particle cannot be reconstructed. The
statistics of many particles can: a change that many particles share shows as a direction in which their images vary
together, and PCA finds those directions. Think of a crowd photographed one person at a time, each from one side
only. No single photograph shows a person's whole posture, but if half the people raise an arm, the photographs taken
from the side vary together in the region of the arm, and the average of those variations is a picture of the arm
going up.

The picture leaves out one thing that matters for reading the result: a mode is a difference map, a straight line in
the space of maps. A motion larger than the resolution is described by a mode that removes density in one place and
adds it in another, not by density that moves (Figure 1).

## The model

Particle $i$ is imaged at its refined orientation $A_i$ and shift $t_i$, with CTF $c_i$ ([[ctf]]) and noise of power
$\sigma^2(k)$ per Fourier shell $k$. Its density is the mean $\mu$ plus a combination of $K$ modes $W_j$ with
coordinates $z_{ij}$, $j = 1 \ldots K$:

$$X_i = a_i\, c_i\, e^{-2\pi i k \cdot t_i}\, P_{A_i}\left(\mu + \sum_j z_{ij} W_j\right) + N_i$$

with the coordinates $z_i \sim \mathcal{N}(0, I)$. $P_A$ is the central slice at orientation $A$ ([[projection]]) and
$a_i$ a contrast scale per particle (ice thickness, normalisation), fitted against the mean's projection so that a
pure change of contrast is not taken for a mode:

$$a_i = \frac{\sum_k d_k\, \mathrm{Re}(\overline{c_i P_{A_i}\mu}\, X_i)}{\sum_k d_k\, |c_i P_{A_i}\mu|^2}$$

clamped to 0.2 to 5, with the weight $d_k = 2/\sigma^2(k)$ times the half-plane weight (the $k_x = 0$ column of a half
spectrum holds each frequency and its Friedel mate: half weight there). The prior on the coordinates is isotropic, so
the modes are defined only up to a rotation among themselves; Celeris rotates them to their principal axes after every
M-step (orthogonal, ordered by variance, which changes nothing in the model) and makes the largest-magnitude voxel of
each mode positive.

**E-step.** With $B_i = a_i c_i P_{A_i} [W_1 \ldots W_K]$ (the $K$ modes' slices, frequencies of the band only), $D$ the
diagonal matrix of the weights $d_k$, and the residual against the mean $r_i = X_i - a_i c_i P_{A_i}\mu$, the posterior
of $z_i$ is Gaussian:

$$\Sigma_i = \left(I + \mathrm{Re}(B_i^H D B_i)\right)^{-1}$$

$$E[z_i] = \Sigma_i\, \mathrm{Re}(B_i^H D r_i)$$

$$E[z_i z_i^T] = \Sigma_i + E[z_i] E[z_i]^T$$

These are $K \times K$ problems per particle, done as batched matrix products.

**M-step.** Mean and modes are solved together. With $\hat{z} = (1, z)$ and $V(q) = (\mu(q), W_1(q), \ldots, W_K(q))$
the values of the $K + 1$ maps at Fourier voxel $q$, every voxel has its own $(K + 1) \times (K + 1)$ linear system:

$$\left(\sum_i \omega_{iq}\, a_i^2 c_i^2 D\, E[\hat{z}_i \hat{z}_i^T] + \Lambda\right) V(q) = \sum_i \omega_{iq}\, a_i c_i D\, E[\hat{z}_i]\, X_i^{\prime}$$

$X_i^{\prime}$ is the image with its shift removed and $\omega_{iq}$ the trilinear weight of its slice at $q$: the same
back-projection as a reconstruction ([[reconstruct]]), with $K + 1$ complex right-hand sides and $(K + 1)(K + 2)/2$
weights per voxel instead of one of each. $\Lambda$ is the regulariser: 0.02 times the shell's mean weight on the mean
(as in Refine3D), `reg_lambda` times that weight on the modes. Then, in real space, the modes are multiplied by the mask
and low-passed to `filter_res_a`, the mean is cut to the particle sphere, and the noise $\sigma^2(k)$ is re-estimated per
shell from the residuals $r_i - B_i E[z_i]$.

The model is band-limited: only frequencies from the high-pass (`highpass_a`, none by default) to 1.1 times the filter
frequency enter, and the particles are loaded Fourier-cropped to a box whose Nyquist frequency is just past that band
(8 Å on a 340 Å box: 98 pixels). This is why the method is fast, and why it says nothing about differences finer than
the filter.

## A worked example

Figure 1 runs PCA on 2,000 one-dimensional "particles": a fixed domain and a second domain that slides by a random
shift between $-6$ and $+6$ Å, in strong white noise. The first mode is negative where the domain sits when it is to
the left and positive where it sits when it is to the right: a difference map, the derivative of the domain's density
along the motion. Each particle's coordinate along it correlates 0.94 with the true shift, although the mode holds only
5 % of the variance of these noisy images, the rest being noise spread over all directions. The series along the mode
(the mean plus and minus two standard deviations of the mode's own spread) does not move the domain: it fades it out
on one side and in on the other, and goes negative between. For motions comparable to the domain's size, bins of the
particles along the mode, reconstructed from the images, show the motion better than the series.

{{figure modes3d-pca-1d "Principal component analysis of 2,000 simulated one-dimensional particles with a domain that slides by up to 6 Å, in white noise. a: the particle with the domain at its two extremes, and one noisy image. b: the mean and the first mode (scaled by 3). c: the mean plus and minus two standard deviations along mode 1, against a particle at $-6$ Å: a cross-fade, not a movement."}}

## Half-set reproducibility

The noise in the data has structure too: a PCA of pure noise still returns $K$ modes with non-zero variance. Celeris
therefore solves the model again on each gold-standard half set on its own (each from its own random start), matches
the halves' modes to the full solve's (Hungarian assignment on $|cc|$, Kuhn 1955, signs aligned) and reports, per mode,
the correlation $|cc|$ of the two half modes, overall and per Fourier shell ([[fsc]]). Noise does not reproduce
between independent halves; a real change does. A mode with $|cc| \geq 0.5$ is called reproducible. The limit is an
empirical rule: noise-only modes read $|cc|$ 0 to 0.4 in the tests that set it, and a hinge motion in 40,000 simulated
particles (SNR 0.11, 8 Å) read 0.98. It is not a calibrated significance test. A per-mode $|cc|$ can also be low for
real modes: two modes of similar variance can rotate into each other inside their shared subspace from one half to the
other. The run log reports the overlap of the two halves' subspaces, which stays high in that case.

## The algorithm

1. Read the consensus refinement's poses, shifts and half sets, matched to the particles by uid (duplicates within a
   distance dropped; optionally only some classes of a classification, or a random subset).
2. Load the particles once, Fourier-cropped to the band's box (the loader of the 3D jobs: images unmasked for the
   accumulation, the alignment window for the E-step).
3. The mean from the data alone: one back-projection pass with unit weights and the 2 % regulariser. The mask: the
   mask input, else the refinement's solvent mask, else an automatic one from this mean.
4. One pass against the mean for the per-particle scales and the noise per shell.
5. Start the $K$ modes as smooth random noise in the mask, orthogonalised, each at 0.1 times the mean's norm.
6. Iterate `n_iter` times: one pass over all particles doing the E-step and accumulating the M-step's voxel systems
   (each image inserted once; with symmetry the accumulators are resampled over the operators once per pass,
   [[symmetry]]); solve them voxel by voxel; mask, low-pass and orthogonalise the modes; re-estimate the noise. The
   average scale of the pass is moved into the maps ($a(\mu + Wz)$ is unchanged by $a \to ca$, $\mu \to \mu / c$,
   $W \to W / c$), so the scales stay at mean 1. The log reports the subspace overlap with the previous iteration
   (1: converged).
7. A final E-step on the ordered basis: every particle's coordinates $E[z_i]$, in units of the prior's standard
   deviation.
8. `half_check`: steps 3 to 7 on each half set alone, compared with the full solve's modes.
9. Write mean.mrc, mask.mrc, mode_NN.mrc (unit norm), the series along each mode (the mean plus $\alpha\, s_j u_j$ for
   $\alpha$ from $-$`series_range` to $+$`series_range`, $s_j$ the mode's standard deviation and $u_j$ its unit map),
   the figures and the per-particle columns mode_1 to mode_K and scale; then the artefact check (each mode's
   coordinates against defocus, ice, micrograph, view and more).

ModeMaps, from a finished Modes3D job:

1. *series*: the same series, reading only the Modes3D job's maps; *path*: the mean plus $\sum_j z_j s_j u_j$ at
   `n_frames` points spaced evenly along a path through the coordinates (no particles read).
2. *bins*: the particles split into `n_bins` bins of equal size along one mode (quantiles); *clusters*: a Gaussian
   mixture with full covariances fitted by EM to the coordinates of the chosen modes (k-means++ starts, the best of 5
   by log-likelihood), each particle to its most probable component.
3. For bins and clusters, each group reconstructed at fixed poses with gold-standard halves (back-projection, 2 %
   regulariser, FSC-weighted map, solvent mask from the map, corrected masked FSC), written as classNN_ maps that
   Select and Refine3D take like 3D classes.

## The covariance method

With `method` covariance the same model is fitted another way: the covariance of the density is estimated first, as a
low-rank matrix $UU^T$ fitted to the off-diagonal second moments of the whitened residuals $\rho_i$ (the method of
moments of Katsevich et al. 2015; Andén and Singer 2018), with $Q_i$ the projection of particle $i$:

$$L(U) = \sum_i \sum_{p \neq q} \left(\rho_{ip}\rho_{iq} - (B_i B_i^T)_{pq}\right)^2$$

with $B_i = Q_i U$. It is then refitted with each image's residual matrix weighted by the first fit's covariance (a
generalised method of moments), both by preconditioned conjugate gradients with an exact quartic line search, stopped
where the marginal log-likelihood of 10 % held-out particles is highest and repeated on all particles with those
numbers of steps. The modes are the eigenvectors of $U^TU$; the coordinates are the posterior means and variances on
that fixed basis, in one pass. No per-particle coordinates are estimated while the modes are found and no per-voxel
systems are solved. The outputs are the same files, summary and per-particle columns.

{{code celeris.covmodes.quartic_min}}

## Subtomogram particles

With a subtomogram refinement (TomoRefine3D, TomoReconstructParticle, TomoClass3D, or a Select of one of them) as the
particles, the same model is fitted to the tilt stacks that TomoExtract cut ([[tomoextract]], [[tomorefine]]). Particle
$p$ has one image per tilt $t$ of its tilt series, seen at the composite orientation $C_{pt} = A_t M_s M_p$ (the tilt's
projection geometry, the subtomogram frame and the particle's refined pose) with the model shift $e_{pt}$. The stacks
are premultiplied as RELION 5 writes them: each image holds its weight $w_{pt}$ (the CTF at the particle's depth times
the dose weight times a scale) once, so

$$x_{pt} = w_{pt}^2\, a_p\, e_{pt}\, P_{C_{pt}}\left(\mu + \sum_j z_{pj} W_j\right) + w_{pt} N_{pt}$$

with one coordinate vector $z_p \sim \mathcal{N}(0, I)$ shared by all tilt images of the particle. In the E-step the
terms of the particle's images are summed before the $K \times K$ problem is solved:

$$\Sigma_p = \left(I + \sum_t \mathrm{Re}(B_{pt}^H D\, \Omega_{pt} B_{pt})\right)^{-1}$$

$$E[z_p] = \Sigma_p \sum_t \mathrm{Re}(B_{pt}^H D\, r_{pt})$$

where $B_{pt} = a_p P_{C_{pt}}[W_1 \ldots W_K]$, $\Omega_{pt}$ is the diagonal matrix of $w_{pt}^2$, and
$r_{pt} = x_{pt} - w_{pt}^2 a_p P_{C_{pt}}\mu$. The contrast scale $a_p$ is fitted over all of the particle's images.
The M-step accumulates $D x_{pt}$ and $D w_{pt}^2$ at each image's own orientation with its particle's moments, and
the noise per shell is $\sigma^2 = \sum |x - w^2 \cdot \mathrm{model}|^2 / \sum w^2$, as in the subtomogram
refinement.

The images of a particle cover the tilt range (typically ±60°), so the change of a particle is seen from 20 to 40
directions instead of one: the posterior of $z_p$ is narrower and its mean less shrunk. The images at high tilt carry
small weights and count little. A single tilt image is a projection with no missing wedge, but it is one view; the
missing wedge of a whole tilt series is not a hole in the model, because every particle contributes the views it has
and the particles lie in different orientations. `tilt_images` $n$ uses only each particle's $n$ tilt images nearest
0° ($n = 1$: the particles as single 2D images).

The images are read once: every image's spectrum on the band is kept, moved to the volume frame, in half precision (on
the GPU when it takes less than 30 % of the free memory), and every EM pass, the half solves included, works from that
copy:

{{code celeris.tomo_modes.TiltData.batches}}

The artefact check uses the tomography covariates: tilt series (one value per series, permuted among series),
collection order, defocus of the lowest tilt, depth in the tomogram, number of tilt images, the viewing direction at
the lowest tilt (the orientation of the missing wedge relative to the particle), the pose fit, scale and half set.
ModeMaps bins and clusters are reconstructed from the tilt stacks at the refinement's poses with gold-standard halves.

## In the code

The whole solve. The E-step is the block under `if Ks:` in `one_pass` (posterior precision `I + Mt`, `Ez`, `Ezz`);
the M-step's right- and left-hand sides are `cv` and `rv` before `_splat`; the voxel systems are `m_solve` (note the
0.02 on the mean and `lam` on the modes); `orthogonalise` is the rotation to principal axes:

{{code celeris.modes.solve}}

The back-projection of the M-step's channels: every band frequency of every image at its 3D position, trilinear
weights, points with negative $x$ stored as their Friedel mate so that only half the grid is kept:

{{code celeris.modes._splat}}

The half-set check: the halves' modes matched to the full solve's, their $|cc|$ and per-shell correlation:

{{code celeris.modes.half_reproducibility}}

ModeMaps' clusters: the Gaussian mixture on the coordinates (its BIC is reported):

{{code celeris.modes.gmm}}

Each bin or cluster reconstructed with gold-standard halves at its particles' poses:

{{code celeris.modes.reconstruct_groups}}

## Settings

Modes3D:

| Setting | Default | What it changes |
|---|---|---|
| `n_modes` | 3 | $K$, the number of modes solved together. More modes catch more kinds of change, but each is weaker; 3 to 5 is usual. |
| `filter_res_a` | 8 | The finest resolution of the modes (Å). The particles are loaded only to it, so it also sets speed and memory. Changes finer than it are invisible. |
| `highpass_a` | 0 | Frequencies coarser than this are left out (Å; 0: none). 50 Å helps when ice or normalisation gradients take the first mode. |
| `method` | ppca | ppca: expectation-maximisation; covariance: the covariance fit described above. |
| `n_iter` | 20 | EM iterations; with method covariance the most conjugate-gradient steps per stage (0: 12). A warning says when the modes still changed at the last one. |
| `reg_lambda` | 0.01 | The modes' regulariser, times the shell's mean weight: larger makes the modes weaker where few views sample them. Values far larger (30) zero the modes. |
| `sym` | C1 | Symmetry imposed on the mean and the modes. C1 allows motions that break the consensus symmetry. |
| `per_particle_scale` | on | The contrast scale $a_i$; without it, ice-thickness and normalisation differences tend to become a mode. |
| `half_check` | on | Solve each half set alone and report each mode's reproducibility (twice the time). Leave it on. |
| `classes` | (all) | With poses from a classification: only these classes' particles (1-based). |
| `max_particles` | 0 | A random subset of this many particles (0: all). |
| `n_frames`, `series_range` | 20, 2 | The volume series written per mode: frames from $-$range to $+$range standard deviations. |
| `diameter_a` | 0 | Particle diameter for the mean's sphere mask (Å; 0: from the extraction). |
| `tilt_images` | 0 | Subtomogram particles only: 0 every tilt image of a particle, $n$ its $n$ tilt images nearest 0°. |
| `seed` | 0 | Random seed of the starting modes and the subset. |
| `gpus`, `scratch` | auto | The GPUs used (the solve runs on the first) and whether the particle stacks are copied to the scratch disk. |

The mask is an input, not a setting: a MaskCreate job on the consensus map, or else the refinement's solvent mask.

ModeMaps:

| Setting | Default | What it changes |
|---|---|---|
| `kind` | clusters | series, bins, clusters or path. |
| `modes` | (all) | The modes used: for clusters their coordinates, for bins the first one listed. |
| `n_clusters` | 3 | Number of mixture components. |
| `n_bins` | 5 | Number of equal-size bins. |
| `n_frames`, `series_range` | 20, 2 | Frames of a series or path, and the series' range in standard deviations. |
| `max_res_a` | 0 | Resolution of the group reconstructions (Å; 0: Nyquist for clusters, the filter resolution for bins). |
| `sym` | (empty) | Symmetry of the reconstructions; empty: the Modes3D job's. |
| `path` | (empty) | The path's points in mode coordinates, "z1 z2 z3; z1 z2 z3; ..." (usually drawn in the explorer). |
| `seed`, `gpus` | 0, auto | Seed of the mixture's starts; the GPUs used. |

## Reading the results

- **Half-set $|cc|$ first.** Every mode gets a standard deviation (`sd_rel_mean`: the model's spread along the mode as
  a share of the masked mean's norm), but on real data that number is not informative by itself: noise gives every
  mode a spread of its own (the dashed noise floor in variance.png). Read the half-set $|cc|$: a mode under 0.5 is
  labelled *noise*, its GIF and MP4 are named `mode<k>_noise.gif` / `.mp4`, and it is shown only at the filter resolution, while a
  reproducible mode is shown low-passed to where its halves agree.
- **What can be found.** On synthetic particles (3,000, box 64, SNR about 0.4) a domain moving with a uniform
  parameter came back with $|r|$ 0.98 between coordinate and truth, two discrete states were separated completely by
  a two-cluster mixture, and particles without motion gave modes with a half-set $|cc|$ of 0.04 or less. On simulated
  states of beta-galactosidase that differ only inside a mask (views and noise of EMPIAR-10204, 50,000 particles per
  case; [[class3d]], "Which tool for which difference"), ModeMaps clusters of 3 modes at 8 Å in the focus mask agreed
  with the true states as well as masked Class3D: adjusted Rand index 0.434 for a domain of 5 % of the mass absent,
  0.651 for 10 %, 0.845 for 30 %, 0.492 for a domain turned by 15°. Small changes of small parts need many particles.
- **Clusters can split one population.** On a one-state control of the same simulation, ModeMaps clusters (K 2) split
  off 0.1 % and 5.7 % of the particles with two seeds; on EMPIAR-10180 (pre-catalytic spliceosome, 139,715 particles)
  the clusters of each half set alone agreed with those of the full set at an adjusted Rand index of only 0.30. A
  cluster is a result only if it comes back from independent particles.
- **Coordinates are shrunk.** `mode_k` per particle is the posterior mean, pulled towards 0 by the noise; its
  standard deviation (`z_sd`) is below 1. The latent.png scatter and the volume explorer show them in prior standard
  deviations.
- **A linear mode is a difference map.** A series along it fades density out in one place and in at another (Figure
  1); a motion larger than the resolution looks like a cross-fade, not a movement. Bins along the mode, or a path
  through the particles' own coordinates, show such motions better; [[manifold3d]] (experimental) and [[multibody]]
  model them directly, and [[modelmorph]] fits an atomic model along them.
- **Reproducible is not real.** An artefact present in every particle (a defocus-dependent CTF envelope, ice, a
  view-dependent anisotropy) reproduces between halves as well as a motion. The artefact check on the job page tests
  each mode's coordinates against defocus, ice, micrograph, collection order, viewing direction and more (permutation
  tests at the micrograph level where the value is one per micrograph, corrected for the number of tests): a mode that
  *tracks* a value needs a hard look before it is trusted.
- **Clusters and bins have selection-dependent FSCs.** Their groups come from coordinates fitted on both halves
  together, so their resolution is that of a subset chosen by a model of the same particles. Compare a cluster with a
  random subset of its size, or refine it, before reading its resolution as a gain. The mixture's BIC and the number
  of particles with a component probability above 0.9 (`confident`) say how separated the clusters are.

## Pitfalls

- **A mode of ice or contrast**: the first mode follows defocus, ice or the image scale. Keep `per_particle_scale` on,
  try `highpass_a` 50, and check the artefact table.
- **Too fine a filter**: the particles are loaded to `filter_res_a`, so a finer filter costs memory and time and adds
  noisier frequencies to every mode; the motions of domains show at the default 8 Å.
- **No mask**: solvent and detergent vary as much as protein; a mask on the particle, or on the moving region, keeps
  the modes on the protein.
- **Reading a series as a movie**: see the worked example; use bins, a path or MultiBody for large motions.

## References

{{refs tagare2015 punjani_fleet2021 tipping_bishop1999 kuhn1955 katsevich2015 anden_singer2018}}
