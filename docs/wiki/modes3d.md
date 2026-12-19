# Modes3D and ModeMaps: modes of variation at fixed poses

## In plain words

A map is an average of many thousand particles. If the protein moves, the average is blurred where it moves, and the
movement itself is lost.

This step asks in which ways the particles differ from each other. Think of photographs of a crowd in which each
person is seen once, from one side. No single photograph shows a whole movement, but if many people raise an arm, the
photographs taken together reveal it. The result is a few main changes, and for each particle how far along each
change it is. A change appears as density that fades in one place and grows in another, so a large movement looks like
a cross-fade and not like a film.

An [interactive explanation](/docs/explain/modes3d) shows, step by step on a small simulated molecule, what this job computes.

## The problem

A consensus refinement averages every particle into one map. If the particles differ (a domain that swings, a
subunit that is present in some and absent in others), the map blurs where they differ, and the refinement says
nothing about how. 3D classification ([[class3d]]) asks for a fixed number of discrete states; a continuous motion has
none. **Modes3D** asks a weaker question that has an exact answer: which few density changes explain most of the
differences between the particles, given that each particle is seen only once, in one direction, through its CTF and
in noise. The particles keep the orientations and shifts of a consensus refinement; what is fitted is a mean map, $K$
**modes** (difference maps) and $K$ coordinates per particle. It is principal component analysis (PCA) of the density:
the covariance of the density across the particles is estimated from the second moments of the images by the method
of moments (Katsevich et al. 2015; Andén and Singer 2018), its leading eigenvectors are the modes, and each particle's
coordinates follow from one weighted least-squares solve on those modes. **ModeMaps** (*Variability maps & clusters*)
turns a finished Modes3D job into maps: a volume series along a mode, reconstructions of the particles in bins along a
mode or in clusters of their coordinates, or a series along a path drawn in the volume explorer.

## The idea in simple terms

Each particle image is a single noisy projection, so the density of one particle cannot be reconstructed. The
statistics of many particles can: a change that many particles share shows as a direction in which their images vary
together, and PCA finds those directions. Think of a crowd photographed one person at a time, each from one side
only. No single photograph shows a person's whole posture, but if half the people raise an arm, the photographs taken
from the side vary together in the region of the arm, and the average of those variations is a picture of the arm
going up.

The noise of an image varies too, but each Fourier coefficient's noise is independent of every other's. A change of
the density, in contrast, moves many coefficients of an image together. Modes3D therefore fits only the products of
different coefficients of each image (the off-diagonal second moments), in which the noise averages to zero.

The picture leaves out one thing that matters for reading the result: a mode is a difference map, a straight line in
the space of maps. A motion larger than the resolution is described by a mode that removes density in one place and
adds it in another, not by density that moves (Figure 1).

## The model

Particle $i$ is imaged at its refined orientation $A_i$ and shift $t_i$, with CTF $c_i$ ([[ctf]]) and noise of power
$\sigma^2(k)$ per Fourier shell $k$. Its density is the mean $\mu$ plus a change $d_i$ that differs from particle to
particle:

$$X_i = a_i\, c_i\, e^{-2\pi i k \cdot t_i}\, P_{A_i}\left(\mu + d_i\right) + N_i$$

with $E[d_i] = 0$ and covariance $\mathrm{Cov}(d_i) = \Sigma = UU^T$, of rank $K$: $U$ holds $K$ maps. $P_A$ is the
central slice at orientation $A$ ([[projection]]) and $a_i$ a contrast scale per particle (ice thickness,
normalisation), fitted against the mean's projection so that a pure change of contrast is not taken for a mode: the
least-squares coefficient of the whitened image on the whitened projection of the mean, clamped to 0.2 to 5.

The residual against the mean, $r_i = X_i - a_i c_i P_{A_i}\mu$, is whitened per shell (divided by its noise level)
and written as $2P$ real numbers $\rho_i$, the real and imaginary parts of the band's $P$ frequencies (of the $k_x = 0$
column only the half with $k_y > 0$, whose Friedel mates hold the same numbers, so that no coefficient appears twice).
With $Q_i$ the whitened, CTF-weighted projection of particle $i$ and $B_i = Q_i U$ (the projections of the $K$ maps),
the second moments of a residual are

$$E[\rho_i \rho_i^T] = B_i B_i^T + I$$

The identity is the white noise. It sits on the diagonal only, so the fit leaves the diagonal out and the noise level
does not enter it:

$$L(U) = \sum_i \sum_{p \neq q} \left(\rho_{ip}\rho_{iq} - (B_i B_i^T)_{pq}\right)^2$$

Every gradient of $L$ needs, per image, the $K$ projections of $U$, $K \times K$ products and one back-projection of
$K$ values per frequency; no per-particle coordinates are estimated while $U$ is fitted. The residual is made
orthogonal to the mean's projection by the scale fit, so the modes' projections are taken orthogonal to it as well
(otherwise the scale would absorb the part of every mode that overlaps the mean).

$L$ treats every cross product as equally reliable, but the products of strong low-frequency coefficients vary more.
A second fit weights each image's off-diagonal residual matrix $E_i$ by the first fit's covariance
$\Sigma_{0i} = I + B_{0i} B_{0i}^T$:

$$L_w(U) = \sum_i \mathrm{tr}\left(E_i\, \Sigma_{0i}^{-1}\, E_i\, \Sigma_{0i}^{-1}\right)$$

(a generalised method of moments, Hansen 1982: the efficient weighting of a covariance fit; the diagonal stays out).

The modes are the eigenvectors of $U U^T$ (from the small $K \times K$ matrix $U^T U$) in real space: unit maps $u_j$ ordered by their variance $\lambda_j$, with
standard deviation $s_j = \sqrt{\lambda_j}$, and the largest-magnitude voxel of each mode positive. With the fixed basis
$W = (s_1 u_1, \ldots, s_K u_K)$, $B_i = Q_i W$ and the prior $z_i \sim \mathcal{N}(0, I)$, each particle's
coordinates and their posterior variances are

$$E[z_i] = \left(I + B_i^T B_i\right)^{-1} B_i^T \rho_i$$

$$\mathrm{Var}(z_i) = \mathrm{diag}\left(I + B_i^T B_i\right)^{-1}$$

a $K \times K$ ridge solve per particle, done once.

The model is band-limited: only frequencies from the high-pass (`highpass_a`, none by default) to 1.1 times the filter
frequency enter, and the particles are loaded Fourier-cropped to a box whose Nyquist frequency is just past that band
(8 Å on a 340 Å box: 98 pixels). This is why the method is fast, and why it says nothing about differences finer than
the filter. The maps of $U$ are parametrised through the solvent mask, the low-pass to `filter_res_a` and the symmetry
(`sym`), so the modes stay in the mask, in the band and in the symmetry.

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
empirical rule: on 3,000 synthetic particles without motion (box 64 at 4 Å per pixel, signal-to-noise ratio about 0.4
per pixel, 3 modes at 12 Å) the largest half-set $|cc|$ was 0.028, and with a domain translated by up to 24 Å in the
same particles the first mode read 0.964. It is not a calibrated significance test. A per-mode $|cc|$ can also be low
for real modes: two modes of similar variance can rotate into each other inside their shared subspace from one half
to the other (on a simulated scene of 50,000 particles with six assembly states and a swinging arm, two modes of
nearly equal variance read 0.76 and 0.78). The run log reports the overlap of the two halves' subspaces, which stays
high in that case.

## The algorithm

1. Read the consensus refinement's poses, shifts and half sets, matched to the particles by uid (duplicates within a
   distance dropped; optionally only some classes of a classification, or a random subset).
2. Load the particles once, Fourier-cropped to the band's box (the loader of the 3D jobs).
3. The mean from the data alone: one back-projection pass with unit weights, Wiener-regularised per shell (0.02 times
   the shell's mean weight), cut to the particle sphere. The mask: the mask input, else the refinement's solvent mask,
   else an automatic one from this mean.
4. The contrast scales and the noise per shell from passes against the mean (unit weights first, then whitened).
5. The start: a block power iteration (3 passes) on the second-moment operator with its diagonal removed, from $K + 4$
   smooth random maps in the mask, preconditioned by the 3D sampling density, reduced to the best $K$
   (Rayleigh-Ritz) and scaled by an exact line search.
6. The plain fit of $L$: conjugate-gradient steps, preconditioned on the left by the sampling density per shell and on
   the right by $(\sum_i B_i^T B_i)^{-1}$, so that the rate does not depend on the modes' relative variances. Along a
   step $\Delta$, $L(U - \alpha \Delta)$ is a quartic polynomial in $\alpha$ whose coefficients one pass gives (on
   16,384 random particles), so each step has an exact line search. 10 % of the particles are held out of the fit,
   and the fit stops where their marginal log-likelihood under $\mathcal{N}(0, I + B_i B_i^T)$ is highest (after two
   steps without a gain); fitted to convergence, the moment fit takes up noise. `n_iter` caps the steps per stage
   (0: 12).
7. The weighted fit of $L_w$, stopped the same way.
8. The whole fit (steps 5 to 7) again on all particles, from the same start, with the numbers of steps the held-out
   particles chose.
9. The modes from the eigenvectors of $U U^T$ (through the $K \times K$ matrix $U^T U$); the noise per shell re-estimated as the residual power less the
   model's; one pass for every particle's coordinates $E[z_i]$ and their posterior variances, in units of the prior's
   standard deviation.
10. `half_check`: steps 3 to 9 on each half set alone, compared with the full solve's modes.
11. Write mean.mrc, mask.mrc, mode_NN.mrc (unit norm), the series along each mode (the mean plus $\alpha\, s_j u_j$ for
    $\alpha$ from $-$`series_range` to $+$`series_range`), the figures and the per-particle columns mode_1 to mode_K,
    their posterior standard deviations and scale; then the artefact check (each mode's coordinates against defocus,
    ice, micrograph, view and more).

ModeMaps, from a finished Modes3D job:

1. *series*: the same series, reading only the Modes3D job's maps; *path*: the mean plus $\sum_j z_j s_j u_j$ at
   `n_frames` points spaced evenly along a path through the coordinates (no particles read).
2. *bins*: the particles split into `n_bins` bins of equal size along one mode (quantiles); *clusters*: a Gaussian
   mixture with full covariances fitted by EM to the coordinates of the chosen modes (k-means++ starts, the best of 5
   by log-likelihood), each particle to its most probable component.
3. For bins and clusters, each group reconstructed at fixed poses with gold-standard halves (back-projection, 2 %
   regulariser, FSC-weighted map, solvent mask from the map, corrected masked FSC), written as classNN_ maps that
   Select and Refine3D take like 3D classes.

## Subtomogram particles

A subtomogram refinement (TomoRefine3D, TomoReconstructParticle, TomoClass3D, or a Select of one) is taken as its tilt
stacks: image $t$ of particle $p$ at its composite orientation $C_{pt} = A_t M_s M_p$, its model shift and its weight
$w_{pt}$ = CTF × dose weight × scale ([[tomorefine]]). The stacks are premultiplied: $x_{pt} = w_{pt}^2 P_{pt}\mu$
plus noise. The extraction multiplies by $w_{pt}$ and then masks and crops each image in real space, which mixes
neighbouring Fourier coefficients, so the stored noise does not vanish where $w_{pt}$ does, and dividing by $w_{pt}$
would amplify it without bound near the CTF's zeros. Each image's shell $k$ is instead scaled by its root-mean-square
weight $\bar w_{pt}(k)$: the image $x_{pt} / \bar w_{pt}$ with the CTF $w_{pt}^2 / \bar w_{pt}$, whose noise is taken as
white per shell (the stored noise is the raw image's times a local average of $w_{pt}^2$). Shells whose $\bar w_{pt}$ is
below $10^{-4}$ are not observed: they are left out of the noise counts and of the likelihood. Every image of a
particle shows the same density, so the images share one $d_p$:

$$x_{pt} / \bar w_{pt} = a_p\, (w_{pt}^2 / \bar w_{pt}) P_{pt} (\mu + d_p) + n_{pt}, \qquad \mathrm{Cov}(d_p) = U U^T,$$

with one contrast scale $a_p$ per particle, fitted over all its images. The whitened residuals of the particle's $T_p$
images, concatenated into one vector $\rho_p$, have the second moments

$$E[\rho_p \rho_p^T] = B_p B_p^T + I, \qquad B_p = (B_{p1}; B_{p2}; \ldots; B_{pT_p}), \quad B_{pt} = Q_{pt} U,$$

$B_p$ being the projections of the modes stacked image under image (each less its component along the particle's
whitened mean projection $c_p$, a unit vector over all its images). The fit is the same off-diagonal least squares,
over each particle's concatenation:

$$L(U) = \sum_p \sum_{a \neq b} \left(\rho_{pa} \rho_{pb} - (B_p B_p^T)_{ab}\right)^2,$$

$a$ and $b$ running over every coefficient of every image of particle $p$. The products of two coefficients in
different tilt images carry the covariance, because the noise of two images is independent; the diagonal left out is
the particle's own ($a = b$). In the expansion of $L$ the data enter through sums over the particle's images,

$$G_p = B_p^T B_p = \sum_t B_{pt}^T B_{pt}, \qquad b_p = B_p^T \rho_p = \sum_t B_{pt}^T \rho_{pt},$$

and $|G_p|_F^2$ couples the images: $\mathrm{tr}(G_p^2)$ holds the products $B_{pt}^T B_{pt} B_{ps}^T B_{ps}$ of every
pair of tilts. The diagonal terms $\sum_a \rho_{pa}^2 |B_{pa}|^2$ and $\sum_a |B_{pa}|^4$ run over the coefficients of
all images; the noise's term after the scale, $c_p (N c_p)^T + (N c_p) c_p^T - (c_p^T N c_p) c_p c_p^T$, couples the
images through $c_p$. The gradient $dL/dB_p = 4 [B_p G_p - \rho_p b_p^T + \mathrm{diag}(\rho_{pa}^2 - |B_{pa}|^2) B_p]$
is cut back into its blocks $B_{pt}$, each back-projected at its own orientation. In the code the particle's images are
concatenated (zero-padded to the longest particle of a batch: a zero coefficient with a zero row of $B_p$ adds
nothing), so the single-image objective, its gradient, the quartic line search, the weighted refit and the held-out
likelihood apply unchanged; the held-out particles, the line search's subset and the scale are per particle. The
coordinates on the fixed basis are one per particle,

$$E[z_p] = \left(I + \sum_t B_{pt}^T B_{pt}\right)^{-1} \sum_t B_{pt}^T \rho_{pt}.$$

Before the start a mean offset $e$ in the modes' parametrisation (masked, low-passed, symmetrised) is fitted to the
residuals by least squares in the whitened metric, $\min_e \sum_p |\rho_p - B_p(e)|^2$ (conjugate gradients with
exact steps, 6 steps), and taken out of every residual; the written mean is $\mu + e$. With 31 images per particle a
difference between the images and the back-projected mean that every particle shares is visible in the second moments,
and the fit takes it as a mode whose coordinates are all alike: on a simulated set without heterogeneity (121
particles × 31 tilts, noise 1) such a mode reproduced between the half sets ($|cc|$ 0.66 – 0.74) with coordinates of
mean $-0.92$ and standard deviation 0.16; with the offset the largest $|cc|$ was 0.17 – 0.24 (three simulations). A diagonal correction of
the mean (back-projected residuals divided by the CTF² weights, three passes) did not remove it.

`tilt_images` $n > 0$ keeps each particle's $n$ tilt images nearest 0° (smallest |tilt|, then least dose); 1 treats
each particle as one image, for comparison.

Measured on simulated tilt series (tests/test_tomo_modes.py's projects: 121 particles × 31 tilts from −60° to +60°,
box 28 at 6 Å, a two-blob domain moved by up to ±18 Å or present at a share of its density set by a uniform $u$ per
particle; 2 modes at 18 Å, CPU, three simulations each; noise as a multiple of the projections' standard deviation per
pixel). Each cell: the correlation of the best mode's coordinates with $u$ (absolute value), then that mode's half-set
$|cc|$, lowest – highest of the three:

| Set, noise | all 31 tilts | 5 tilts nearest 0° | 1 tilt |
|---|---|---|---|
| motion, 1 | 0.978 – 0.984; 0.94 – 0.95 | 0.958 – 0.977; 0.82 – 0.85 | 0.87 – 0.94; 0.55 – 0.64 |
| motion, 3 | 0.978 – 0.983; 0.66 – 0.75 | 0.85 – 0.89; 0.33 – 0.45 | 0.45 – 0.65; 0.04 – 0.07 |
| motion, 6 | 0.934 – 0.954; 0.35 – 0.38 | 0.58 – 0.72; 0.02 – 0.13 | 0.02 – 0.19; 0.02 – 0.07 |
| occupancy, 1 | 0.989 – 0.991; 0.91 – 0.92 | 0.949 – 0.960; 0.70 – 0.75 | 0.79 – 0.85; 0.40 – 0.44 |
| occupancy, 3 | 0.953 – 0.962; 0.49 – 0.59 | 0.76 – 0.84; 0.18 – 0.33 | 0.08 – 0.13; 0.02 – 0.11 |
| occupancy, 6 | 0.80 – 0.86; 0.22 – 0.25 | 0.20 – 0.49; 0.01 – 0.05 | 0.03 – 0.08; 0.03 – 0.09 |

Without heterogeneity the largest half-set $|cc|$ of any mode was 0.17 – 0.24 at noise 1, 0.04 – 0.12 at noise 3 and
0.04 – 0.08 at noise 6 with all tilts, and no mode's coordinates had a mean beyond 0.08 of their standard deviation.
The tilt images of a particle are the measurement: at noise 3 the motion reproduces between the half sets from all 31
tilts ($|cc|$ 0.66 – 0.75) and not from the image nearest 0° ($|cc|$ ≤ 0.07). Dividing the stacks by $w_{pt}$
instead of the shell scaling gave similar numbers on these simulations ($|cc|$ 0.71 – 0.76 for the same cell), whose
extraction also crops after premultiplying (box 48 to 28); the shell scaling is used because the division is
unbounded near the CTF's zeros. One job (with the half check) took 15 – 25 s on 12 CPU threads
(all tilts) and 5 – 7 s (one tilt).

EMPIAR-10164 (the RELION 5 tutorial data, HIV-1 CA lattice): 7,395 particles of a C6 subtomogram refinement at bin 2
(2.7 Å per pixel, box 346 Å, 7.2 Å), 16.7 tilt images per particle, 4 modes at 15 Å, one RTX 4500 Ada (about 400 s
with the half check). The half-set $|cc|$ of modes 1 – 4:

| Symmetry, tilt images | half-set cc per mode (absolute) | artefact check |
|---|---|---|
| C6, all | 0.84, 0.59, 0.40, 0.32 | mode 1 follows the view's tilt angle (18 % of its variance), mode 2 too (11 %) |
| C6, 5 nearest 0° | 0.66, 0.32, 0.54, 0.21 | up to 6 % viewing direction at the lowest tilt |
| C6, 1 nearest 0° | 0.01, 0.06, 0.01, 0.16 | nothing |
| C1, all | 0.65, 0.43, 0.14, 0.11 | nothing above 1 % |

This set is not a one-state control. Its particles vary reproducibly with all their tilt images and not with one;
Subtomogram 3D classification ([[tomoclass3d]]) of the same particles splits them into about 2,950 particles at 6.2 Å
and 3,500 – 4,300 at 8.9 – 9.1 Å, a split that comes back in both half sets (r 0.93 – 0.95); and part of the C6 modes follows the viewing geometry (the view's tilt angle, where the missing
wedge lies), which the artefact check reports as likely an artefact. Mode 1 of the C6 job holds 74 % of its squared
amplitude more than 20 Å below the box centre along the symmetry axis, where the mean holds 26 %.

## In the code

The per-image objective and its gradient, written out without automatic differentiation: `Gm` is $B_i^T B_i$, `TB`
the target's product with $B_i$, and the last term the diagonal that the fit leaves out:

{{code celeris.covmodes.plain_grad}}

The weighted objective's gradient (the first fit's covariance on both sides):

{{code celeris.covmodes.weighted_grad}}

The exact line search: the minimum of the quartic polynomial along a step:

{{code celeris.covmodes.quartic_min}}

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
| `method` | covariance | The covariance fit described above (the only method). |
| `n_iter` | 0 | The most least-squares steps per stage of the fit (0: 12); the held-out particles usually stop it earlier. |
| `reg_lambda` | 0.01 | Not used by the covariance fit. |
| `sym` | C1 | Symmetry imposed on the mean and the modes. C1 allows motions that break the consensus symmetry. |
| `per_particle_scale` | on | The contrast scale $a_i$; without it, ice-thickness and normalisation differences tend to become a mode. |
| `half_check` | on | Solve each half set alone and report each mode's reproducibility (twice the time). Leave it on. |
| `classes` | (all) | With poses from a classification: only these classes' particles (1-based). |
| `max_particles` | 0 | A random subset of this many particles (0: all). |
| `tilt_images` | 0 | Subtomogram particles only: the tilt images used per particle, all sharing its one coordinate (0: every one; $n$: the $n$ nearest 0°; see "Subtomogram particles"). Not used on single-particle images. |
| `n_frames`, `series_range` | 20, 2 | The volume series written per mode: frames from $-$range to $+$range standard deviations. |
| `diameter_a` | 0 | Particle diameter for the mean's sphere mask (Å; 0: from the extraction). |
| `seed` | 0 | Random seed of the starting maps, the held-out particles and the subset. |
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
| `path` | (empty) | The path's points in mode coordinates, "z1 z2 z3; z1 z2 z3; ..." (usually drawn in the explorer); a path moves along every mode its points give, so `modes` stays empty with kind path. |
| `seed`, `gpus` | 0, auto | Seed of the mixture's starts; the GPUs used. |

## Reading the results

- **Half-set $|cc|$ first.** Every mode gets a standard deviation (`sd_rel_mean`: the model's spread along the mode as
  a share of the masked mean's norm), but on real data that number is not informative by itself: noise gives every
  mode a spread of its own. Read the half-set $|cc|$: a mode under 0.5 is
  labelled *noise*, its GIF and MP4 are named `mode<k>_noise.gif` / `.mp4`, and it is shown only at the filter resolution, while a
  reproducible mode is shown low-passed to where its halves agree.
- **What can be found.** On synthetic particles (3,000, box 64 at 4 Å per pixel, SNR about 0.4 per pixel, 3 modes at
  12 Å) a domain translated with a uniform parameter came back with $|r|$ 0.982 between coordinate and truth, two
  discrete states were separated completely by a two-component mixture, and particles without motion gave modes with
  a half-set $|cc|$ of 0.028 or less. On EMPIAR-10076 (87,327 ribosome assembly intermediates at their published
  poses, 8 modes at 8 Å) the 20 nearest neighbours of each particle's coordinates predicted the published major and
  minor classes with accuracy 0.932 and 0.660, against 0.932 and 0.664 for cryoDRGN's published latent coordinates of
  the same particles (Zhong et al. 2021); 4 of the 8 modes were reproducible.
- **The weaker modes reproduce less.** In the same EMPIAR-10076 run modes 5 to 8 read a half-set $|cc|$ below 0.25,
  and on EMPIAR-10180 (139,710 spliceosome particles, 8 modes at 10 Å) 2 of 8 modes were reproducible. Read the modes
  in order and stop at the first that does not reproduce.
- **Clusters can split one population.** A Gaussian mixture returns the number of clusters it is asked for, also on
  particles of one state. A cluster is a result only if it comes back from independent particles: compare the
  clusters with those of each half set's coordinates.
- **Coordinates are shrunk.** `mode_k` per particle is the posterior mean, pulled towards 0 by the noise; its
  standard deviation (`z_sd`) is below 1. The latent.png scatter and the volume explorer show them in prior standard
  deviations.
- **A linear mode is a difference map.** A series along it fades density out in one place and in at another (Figure
  1); a motion larger than the resolution looks like a cross-fade, not a movement. Bins along the mode, or a path
  through the particles' own coordinates, show such motions better; [[multibody]] models them directly, and
  [[modelmorph]] fits an atomic model along them.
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

{{refs katsevich2015 anden_singer2018 hansen1982 kuhn1955 zhong2021}}
