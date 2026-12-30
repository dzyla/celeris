# Modes3D and ModeMaps: modes of variation at fixed poses

## In plain words

A map is an average of many thousand particles. If the protein moves, the average is blurred where it moves, and the
movement itself is lost.

This step asks in which ways the particles differ from each other. Think of photographs of a crowd in which each
person is seen once, from one side. No single photograph shows a whole movement, but if many people raise an arm, the
photographs taken together reveal it. The result is a few main changes, and for each particle how far along each
change it is. A change appears as density that fades in one place and grows in another, so a large movement looks like
a cross-fade and not like a film.

{{demo modes "Modes of variation found in 400 simulated pictures of the SARS-CoV-2 spike with one receptor bound (PDB 7A94), seen from the side. In each picture the receptor-binding domain with its receptor is turned about its hinge by a different angle, between −20° and +20° of the deposited position, and noise is added. Computed in your browser with two steps of the covariance fit for one mode: its start (the power iteration on the second moments without their diagonal) and the solve for the coordinates. The contrast scales, the least-squares fits that follow the start and their held-out stopping are left out. Further simplifications: every picture shows the same side and has no CTF, so a mode is compared with the pictures directly; the noise level is known; the pictures are compared on half as many pixels as they are drawn with."}}

Four things to try:

1. **Move the slider.** *Average ± mode 1* fades the arm out in one place and in at another: the mode is a difference
   between pictures, not a moving object. Beside it, the average of the 40 pictures whose coordinates are nearest the
   slider shows the arm itself, at another angle.
2. **Press "Another picture".** No single picture shows where its arm is. Its coordinate on the mode does: the blue
   dot lies where the picture's true swing puts it, and over all 400 pictures the coordinates follow the true swing
   with a correlation above 0.9.
3. **Choose "Nothing moves".** A mode is found all the same, with coordinates for every picture. Solved again on each
   half of the pictures, the two results agree with a correlation below 0.5, against above 0.85 when the arm moves:
   this mode is noise.
4. **Choose strong noise, with the arm swinging.** The mode still comes back in both halves, and the
   coordinates follow the swing less closely.

The pictures are drawn from fixed random seeds, so the figure shows the same numbers on every visit
(tests/test_wiki_demo.py::test_modes_are_the_covariance_start_and_coordinates checks the bounds given here).

An [interactive explanation](/docs/explain/modes3d) follows the computation step by step on a small simulated molecule.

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
least-squares coefficient of the whitened image on the whitened projection of the mean, clamped to 0.2 to 5; the
scales are then divided by their mean, which goes into the mean map.

The residual against the mean, $r_i = X_i - a_i c_i P_{A_i}\mu$, is whitened per shell (divided by its noise level)
and written as $2P$ real numbers $\rho_i$, the real and imaginary parts of the band's $P$ frequencies (of the $k_x = 0$
column only the half with $k_y > 0$, whose Friedel mates hold the same numbers, so that no coefficient appears twice).
Let $Q_i$ be the whitened projection of particle $i$ with its CTF and its scale $a_i$, and $B_i = Q_i U$ the
projections of the $K$ maps. Without contrast scales (`per_particle_scale` off) the second moments of a residual are

$$E[\rho_i \rho_i^T] = B_i B_i^T + I$$

The identity is the white noise. It sits on the diagonal only, so the fit leaves the diagonal out and the noise level
does not enter it:

$$L(U) = \sum_i \sum_{p \neq q} \left(T_{i,pq} - (B_i B_i^T)_{pq}\right)^2$$

with the target $T_i = \rho_i \rho_i^T$.

With the contrast scales (the default) the scale fit makes the residual orthogonal to the mean's projection: with
$c_i$ the whitened projection of the mean as a unit vector, $\rho_i$ is the whitened image less its component along
$c_i$ (the whole component, also for a particle whose scale $a_i$ was clamped). The projections of the modes are then taken orthogonal to $c_i$ as well (otherwise the scale would absorb the
part of every mode that overlaps the mean), so $B_i$ stands for $(I - c_i c_i^T) Q_i U$. The projection also acts on
the noise, whose second moment $(I - c_i c_i^T) N (I - c_i c_i^T)$ is no longer diagonal ($N$ the diagonal noise
covariance in the whitened units, the identity at the start). Its off-diagonal part is taken out of the target:

$$T_i = \rho_i \rho_i^T + c_i (N c_i)^T + (N c_i) c_i^T - (c_i^T N c_i)\, c_i c_i^T$$

Both fits use this target.

Every gradient of $L$ needs, per image, the $K$ projections of $U$, $K \times K$ products and one back-projection of
$K$ values per frequency; no per-particle coordinates are estimated while $U$ is fitted.

$L$ treats every cross product as equally reliable, but the products of strong low-frequency coefficients vary more.
A second fit weights each image's off-diagonal residual matrix $E_i$ by the first fit's covariance
$\Sigma_{0i} = N + B_{0i} B_{0i}^T$, in which the noise $N$ is estimated again at every step: per shell the whitened
power of the data less that of the model, kept between 30 and 100 % of the data's:

$$L_w(U) = \sum_i \mathrm{tr}\left(E_i\, \Sigma_{0i}^{-1}\, E_i\, \Sigma_{0i}^{-1}\right)$$

(a generalised method of moments, Hansen 1982: the efficient weighting of a covariance fit; the diagonal stays out).

The modes are the eigenvectors of $U U^T$ (from the small $K \times K$ matrix $U^T U$) in real space: unit maps $u_j$ ordered by their variance $\lambda_j$, with
standard deviation $s_j = \sqrt{\lambda_j}$, and the largest-magnitude voxel of each mode positive. With the fixed basis
$W = (s_1 u_1, \ldots, s_K u_K)$, $B_i = Q_i W$ and the prior $z_i \sim \mathcal{N}(0, I)$, each particle's
coordinates and their posterior variances are

$$E[z_i] = \left(I + B_i^T B_i\right)^{-1} B_i^T \rho_i$$

$$\mathrm{Var}(z_i) = \mathrm{diag}\left[\left(I + B_i^T B_i\right)^{-1}\right]$$

a $K \times K$ ridge solve per particle, done once (the diagonal is taken of the inverse matrix).

### The working box and its shells

The model is band-limited, and the particles are loaded for it only once. They are Fourier-cropped to a **working
box**: the smallest box the loader offers whose Nyquist frequency lies past 0.9 times `filter_res_a` (and never past
the Nyquist frequency of the particles themselves). Cropping a spectrum is exact downsampling, so nothing inside the
band is changed; 8 Å on a 340 Å box gives a working box of 100 pixels (two pixels per 7.2 Å, rounded up to an even
number, plus 4), or fewer when the GPU memory does not hold that box. This is why the method is fast, and why it says
nothing about differences finer than the filter.

A Fourier coefficient at index $(k_x, k_y)$ of the working box has the radius
$k_r = \sqrt{k_x^2 + k_y^2}$,
counted in cycles per box: radius $k_r$ is the resolution $L / k_r$ for a box of edge $L$ in Å. The fit uses the
coefficients whose radius lies between $k_{lo}$ and $1.1\, k_{hi}$, with

$$k_{hi} = L / r_f$$

$$k_{lo} = \max(1, L / r_h)$$

Here $r_f$ is the filter resolution `filter_res_a` and $r_h$ the high-pass `highpass_a` in Å; $k_{lo} = 1$ when no
high-pass is set, and the band never passes radius $b/2 - 1$ of a working box of $b$ pixels. The band is cut by the
radius itself; for the statistics per **shell**, a coefficient of the band belongs to shell $\mathrm{round}(k_r)$. The margin
of 10 % lets the low-pass of the modes fall off inside the band: the low-pass is a cosine edge from 0.9 to 1.1 times
$k_{hi}$, so the filter resolution is the middle of a transition and not a sharp limit. When $k_{hi}$ would lie within two shells of the
Nyquist frequency of the working box, the filter is moved to radius $b/2 - 2$ and the run log states the resolution
used. Two things are counted per shell: the noise variance $\sigma^2(k)$ that whitens the residuals, and the sampling
density that preconditions the fit (how often the particles' slices, weighted by their squared CTF, pass through the
shell). The job stops with a message when the working box has fewer than 6 pixels, or when no frequency of it lies
between the high-pass and the filter (a high-pass finer than the filter).

The maps of $U$ are parametrised through the solvent mask, the low-pass to `filter_res_a` and the symmetry (`sym`), each map being the low-pass of a masked map, symmetrised: the modes are limited to the filter and symmetric, and lie in the mask up to the spread of the low-pass. The high-pass limits the frequencies that are fitted; the mode maps themselves are not high-passed. The written maps (mean, mask, modes, series) are
interpolated to voxels of about a third of `filter_res_a`, at most the particles' own box, so that their surfaces are
smooth; this adds no detail.

### What a mode and a coordinate mean

A mode $u_j$ is a map of unit norm with positive and negative regions: where it is positive, particles with a positive
coordinate hold more density than the mean, and where it is negative, less. Its standard deviation $s_j$ says how far
the particles spread along it, and the job reports it as a share of the norm of the masked mean (`sd_rel_mean`). The
density that the model assigns to particle $i$ is

$$\mu + \sum_j z_{ij}\, s_j\, u_j$$

so a coordinate $z_{ij}$ is counted in standard deviations of mode $j$: a particle at $z = +1$ lies one standard
deviation from the mean map along that mode. The coordinate written per particle (`mode_k`) is the posterior mean
$E[z_i]$ above. A single image measures it with noise, and the prior $\mathcal{N}(0, 1)$ pulls a noisy measurement
towards 0: for one mode the coordinate is the measurement multiplied by $g / (1 + g)$, with $g = B_i^T B_i$ the
signal-to-noise ratio of the mode in that image, and its posterior variance is $1 / (1 + g)$ (`mode_k_sd` is its
square root). A particle seen along the direction in which a domain moves has a small $g$: its coordinate is near 0
with a posterior standard deviation near 1, which says that the image does not determine it. The spread of the written
coordinates (`z_sd`) is therefore expected to be below 1; nothing in the solve enforces it.

## A worked example

Figure 1 runs PCA on 2,000 one-dimensional "particles": a fixed domain and a second domain that slides by a random
shift between $-6$ and $+6$ Å, in strong white noise. The first mode is negative where the domain sits when it is to
the left and positive where it sits when it is to the right: a difference map, the derivative of the domain's density
along the motion. Each particle's coordinate along it correlates 0.94 with the true shift, although the mode holds only
5 % of the variance of these noisy images (computed by scripts/wiki_figures/hetero.py, figure modes3d-pca-1d), the rest being noise spread over all directions. The series along the mode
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
empirical rule (scripts/covmodes_eval.py, scenes noise and cont): on 3,000 synthetic particles without motion (box 64 at 4 Å per pixel, signal-to-noise ratio about 0.4
per pixel, 3 modes at 12 Å) the largest half-set $|cc|$ was 0.028, and with a domain translated by up to 24 Å in the
same particles the first mode read 0.964. It is not a calibrated significance test. A per-mode $|cc|$ can also be low
for real modes: two modes of similar variance can rotate into each other inside their shared subspace from one half
to the other. The run log reports the overlap of the two halves' subspaces, which stays
high in that case.

How the half sets are kept apart: the modes and the coordinates `mode_k` come from the solve on all particles, so
they are not gold-standard quantities, and neither are groups of particles chosen by them. Each half solve repeats the
whole computation on its own particles (its mean, contrast scales, noise, held-out particles, start and fit), from a
random start of its own that differs from the start of the full solve. The two half solves share the mask, and the particle sphere when the full solve has widened it to the mean's density;
no modes, coordinates or noise estimates pass between them. Besides the correlation per mode, the job writes for every particle its coordinate in the model of its own half
set (`mode_k_half`, with `mode_k_half_sd`), expressed in the units of the full solve through the matched half mode, and
the half set of each row (`half`); [[statepathway]] fits its half-set estimates on these columns. Poses without half
sets get a random split by image, in which the symmetry copies made of one image stay in one half; copies that were
written as separate images are not grouped by it. With `half_check` on, the job stops before loading when one of the
half sets holds no particle.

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
   16,384 random particles), so each step has an exact line search. With at least 200 particles, 10 % of them are
   held out of the fit, and the fit stops where their marginal log-likelihood under $\mathcal{N}(0, N + B_i B_i^T)$
   ($N$ the noise estimate of that step) is highest (after two steps without a gain); fitted to convergence, the
   moment fit takes up noise. The held-out particles are left out of the fit of $U$ only: the mean, the contrast scales and the first noise estimate use every particle. A stage also ends when the subspace of the modes no longer changes. `n_iter` caps the
   steps per stage (0: 12).
7. The weighted fit of $L_w$, stopped the same way.
8. When particles were held out: steps 6 and 7 again on all particles, from the start already computed in step 5 (it is not recomputed), with the
   numbers of steps the held-out particles chose.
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
   mixture fitted by EM to the coordinates of the chosen modes (k-means++ starts, the best of 5 by log-likelihood),
   each particle to its most probable component. With `deconvolve` (opt-in) each particle's coordinates carry their
   own measurement noise: the posterior mean $E$ and variance $s^2$ of each coordinate give the measurement
   $\hat z = E / (1 - s^2)$ with noise variance $s^2 / (1 - s^2)$, and a particle of cluster $c$ is
   $N(\mu_c, V_c + \mathrm{diag}(\sigma_i^2))$ with a diagonal spread $V_c$ per cluster (extreme deconvolution, Bovy et al.
   2011). A particle measured poorly (low contrast, a view that shows the mode little) has its posterior mean pulled
   towards 0; without its noise in the model, such particles form a cluster of their own near the centre or widen
   the others. Without `deconvolve` (the default), or for a Modes3D job without the posterior sd columns, the mixture
   has full covariances on the posterior means. In the measurements the noise-aware mixture separated three or more
   states better, and two states equally well (within 0.006 ARI) or worse (docs/covariance-modes.md).
3. For bins and clusters, each group reconstructed at fixed poses with gold-standard halves (back-projection, 2 %
   regulariser, FSC-weighted map, solvent mask from the map, corrected masked FSC), written as classNN_ maps that
   Select and Refine3D take like 3D classes. A group is reconstructed only when it has particles in both half sets and at least 20 particles (subtomograms: at least 2); for subtomograms the mask is the Modes3D mask, or the particle sphere, and the written map is the average of the half maps.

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

$$x_{pt} / \bar w_{pt} = a_p\, (w_{pt}^2 / \bar w_{pt}) P_{pt} (\mu + d_p) + n_{pt}$$

with $\mathrm{Cov}(d_p) = U U^T$ and one contrast scale $a_p$ per particle, fitted over all its images. The whitened residuals of the particle's $T_p$
images, concatenated into one vector $\rho_p$, have the second moments

$$E[\rho_p \rho_p^T] = B_p B_p^T + (I - c_p c_p^T) N (I - c_p c_p^T)$$

$$B_p = (B_{p1}; B_{p2}; \ldots; B_{pT_p})$$

with $B_{pt} = Q_{pt} U$, $B_p$ being the projections of the modes stacked image under image (each less its component along the particle's
whitened mean projection $c_p$, a unit vector over all its images; $N$ the diagonal noise covariance in the whitened units). The fit is the same off-diagonal least squares,
over each particle's concatenation, with the target of the single-particle fit, the noise's off-diagonal part after the scale taken out:

$$L(U) = \sum_p \sum_{a \neq b} \left(T_{p,ab} - (B_p B_p^T)_{ab}\right)^2$$

$$T_p = \rho_p \rho_p^T + c_p (N c_p)^T + (N c_p) c_p^T - (c_p^T N c_p)\, c_p c_p^T$$

with $a$ and $b$ running over every coefficient of every image of particle $p$. The products of two coefficients in
different tilt images carry the covariance, because the noise of two images is independent; the diagonal left out is
the particle's own ($a = b$). In the expansion of $L$ the data enter through sums over the particle's images,

$$G_p = B_p^T B_p = \sum_t B_{pt}^T B_{pt}$$

$$b_p = B_p^T \rho_p = \sum_t B_{pt}^T \rho_{pt}$$

and $|G_p|_F^2$ couples the images: $\mathrm{tr}(G_p^2)$ holds the products $B_{pt}^T B_{pt} B_{ps}^T B_{ps}$ of every
pair of tilts. The diagonal terms $\sum_a T_{p,aa} |B_{pa}|^2$ and $\sum_a |B_{pa}|^4$ run over the coefficients of
all images; the noise's term of $T_p$ couples the
images through $c_p$. The gradient $dL/dB_p = 4 [B_p G_p - T_p B_p + \mathrm{diag}(T_{p,aa} - |B_{pa}|^2) B_p]$ ($T_p$ is never formed: it is three rank-one terms)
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
and the fit takes it as a mode whose coordinates are all alike.
A diagonal correction of the mean (back-projected residuals divided by the CTF² weights, three passes) does not remove it.

`tilt_images` $n > 0$ keeps each particle's $n$ tilt images nearest 0° (smallest |tilt|, then least dose); 1 treats
each particle as one image, for comparison.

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

ModeMaps' clusters: the mixture with each particle's measurement noise (its BIC is reported):

{{code celeris.modes.deconvolved_gmm}}

and, without `deconvolve`, the Gaussian mixture on the posterior means:

{{code celeris.modes.gmm}}

Each bin or cluster reconstructed with gold-standard halves at its particles' poses:

{{code celeris.modes.reconstruct_groups}}

## Settings

Modes3D:

| Setting | Default | What it changes |
|---|---|---|
| `n_modes` | 3 | $K$, the number of modes solved together. More modes catch more kinds of change, but each is weaker; 3 to 5 is usual. |
| `filter_res_a` | 8 | The finest resolution of the modes (Å). The particles are loaded only to it, so it also sets speed and memory. Changes finer than it are not seen (the filter falls from 0.9 to 1.1 times this frequency). |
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
| `kind` | clusters | series, bins, clusters, path or kernel (one map per particle of `kernel_uids`). |
| `modes` | (all) | The modes used: for clusters their coordinates, for bins the first one listed. |
| `n_clusters` | 3 | Number of mixture components. |
| `deconvolve` | off | Clusters: on, each particle's coordinate noise (its posterior sd) in the mixture; off, a mixture of the posterior means. |
| `n_bins` | 5 | Number of equal-size bins. |
| `n_frames`, `series_range` | 20, 2 | Frames of a series or path, and the series' range in standard deviations. |
| `max_res_a` | 0 | Resolution of the group reconstructions (Å; 0: Nyquist for clusters, the filter resolution for bins). |
| `sym` | (empty) | Symmetry of the reconstructions; empty: the Modes3D job's. |
| `path` | (empty) | The path's points in mode coordinates, "z1 z2 z3; z1 z2 z3; ..." (usually drawn in the explorer); a path moves along every mode its points give, so `modes` stays empty with kind path. |
| `seed`, `gpus` | 0, auto | Seed of the mixture's starts; the GPUs used. |
| `kernel_uids` | (empty) | Kernel maps: the particle UIDs to reconstruct, one map each; they are left out of every fit. |
| `kernel_method` | ranked | ranked: the map chosen by held-out prediction (below); legacy (experimental): the local kernel map. A job that ran legacy reads as legacy. |
| `rank_cap` | 32 | Kernel maps: the rank of a second fit beside the Modes3D rank (0: none; otherwise at least the Modes3D rank); the held-out images choose the rank among both fits' prefixes. |

## Reading the results

- **Half-set $|cc|$ first.** Every mode gets a standard deviation (`sd_rel_mean`: the model's spread along the mode as
  a share of the masked mean's norm), but on real data that number is not informative by itself: noise gives every
  mode a spread of its own. Read the half-set $|cc|$: a mode under 0.5 is
  labelled *noise*, its GIF and MP4 are named `mode<k>_noise.gif` / `.mp4`, and it is shown only at the filter resolution, while a
  reproducible mode is shown low-passed to where its halves agree.
- **What can be found.** On synthetic particles (3,000, box 64 at 4 Å per pixel, SNR about 0.4 per pixel, 3 modes at
  12 Å; scripts/covmodes_eval.py, scenes cont, states and noise) a domain translated with a uniform parameter came back
  with $|r|$ 0.982 between coordinate and truth, two discrete states were separated completely by a two-component
  mixture, and particles without motion gave modes with a half-set $|cc|$ of 0.028 or less.
- **The weaker modes reproduce less.** Later modes hold less of the variance and are the first to fall below the
  half-set limit. Read the modes in order and stop at the first that does not reproduce.
- **Clusters can split one population.** A Gaussian mixture returns the number of clusters it is asked for, also on
  particles of one state. A cluster is a result only if it comes back from independent particles: compare the
  clusters with those of each half set's coordinates.
- **Coordinates are shrunk.** `mode_k` per particle is the posterior mean, pulled towards 0 by the noise; its
  standard deviation over the particles (`z_sd`) is expected below 1. The latent.png scatter and the volume explorer show them in prior standard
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

## Kernel maps of single particles

ModeMaps `kind` kernel answers a different question from bins and clusters: what does this one particle look like?
The particles named in `kernel_uids` (the targets) are left out of every fit. The covariance model is fitted three
times on the remaining particles: on both half sets together (the union) and on each half alone. For each fit the
rank is chosen by held-out images: the smallest number of modes whose mean held-out log-likelihood lies within one
paired standard error of the best, zero modes included.

The local map is the local constant reconstruction of Gilles and Singer: in each half the images of the target's
nearest neighbours in mode coordinates, weighted by $w_j = \exp(-2 d_j^2 / d_{\max}^2)$, are back-projected into one
map, the neighbourhood size chosen by held-out images; the two half maps are combined by their FSC. With
`kernel_method` legacy (experimental) this local map is the result.

With `kernel_method` ranked (policy M, the default) each target gets one complete map, one of three:

- $S$, the selected linear map: the union mean plus the target's posterior coordinates on the selected modes;
- $I$, the innovation: $I = S + \mathcal{F}^{-1}[G\,\mathcal{F}(aR - C)]$, where $R$ is the mean of the two halves'
  local raw maps, $C$ the linear map at the neighbourhood's centre, $a$ a scale matched on the low shells, and $G$ a
  shell-wise Wiener gain from the two halves' residuals, each half against its own centre;
- $W$, the direct local map above.

The choice never sees the target's own image. Held-out particles near the target (in union coordinates) are split
into a screening fold and an audit fold, each with both half sets. For every candidate the score is the mean excess
prediction error $E = \langle |s x|^2 - 2\,\mathrm{Re}(y^* s x) \rangle$ over a band of frequencies above those
used for the coordinates, $x$ the candidate projected at the image's pose with its CTF, $s \geq 0$ the image's
contrast fitted below that band; $E < 0$ means the candidate predicts the image better than a zero prediction. The
screen picks the lowest $E$ ($S$ wins a tie); a local winner is kept only if it is also lower than $S$ in both
halves of the audit; $W$ in addition only if its $E$ is negative in all four groups. Otherwise the target gets $S$.
When the union rank is zero every target gets the same map, the upsampled training mean, written once as
shared_mean.mrc: a sample without supported variability shows none.

The rank caps of the fits are the Modes3D rank and `rank_cap` (32 by default). The maps are made on the output
grid (the working box at the loaded resolution, Nyquist by default), the coordinates and fits on the Modes3D job's box
and band; the held-out band runs from 1.1 times the band's edge to just below Nyquist of the output grid, and 96
held-out neighbours per half set and fold are scored at any box. When that band is empty (a Modes3D band at or near
Nyquist) the job stops and asks for a coarser Modes3D band or a finer grid.

Ranked maps were compared on CryoBench (simulated data sets with published poses and true states, signal-to-noise
ratio 0.01) by the masked FSC-AUC between each target's map and its true state, against the linear map of the union
fit at its first rank cap; the ranked maps were closer to the true states on most targets. On EMPIAR-10076, scored
by the error of predicting held-out images, 79 of 100 targets improved and 21 were worse; the gains summed to
$520 \times 10^{-9}$ and the losses to $39 \times 10^{-9}$. Eighteen of those losses exceeded the noise threshold; on
images from other films such losses did not carry over ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/modes3d-ranked-maps.md)). Clusters, lasso
selections and paths are not kernel targets: their maps come from kinds clusters and path and from the explorer's
selection, and ranked maps have not been measured for them. The half maps of a kernel job describe the local map
only, not the resolution of the chosen map.

## Pitfalls

- **A mode of ice or contrast**: the first mode follows defocus, ice or the image scale. Keep `per_particle_scale` on,
  try `highpass_a` 50, and check the artefact table.
- **Too fine a filter**: the particles are loaded to `filter_res_a`, so a finer filter costs memory and time and adds
  noisier frequencies to every mode; the motions of domains show at the default 8 Å.
- **No mask**: solvent and detergent vary as much as protein; a mask on the particle, or on the moving region, keeps
  the modes on the protein.
- **Reading a series as a movie**: see the worked example; use bins, a path or MultiBody for large motions.

## References

{{refs katsevich2015 anden_singer2018 hansen1982 kuhn1955 gilles_singer2025}}
