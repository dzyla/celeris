# Modes3D by covariance estimation

> For developers: this page describes the implementation. Users find the job's description in the guides and the wiki.

Modes3D (`celeris/covmodes.py`, method `covariance`) estimates the covariance of the density first, takes its
eigenvectors as the modes and then computes every particle's coordinates in one weighted least-squares solve on that
fixed basis. No particle coordinates are estimated while the modes are found and no per-voxel systems are solved. The
job writes mean.mrc, mode_NN.mrc, the series along each mode, the figures, the summary keys and the per-particle
columns (mode_k, mode_k_sd, mode_k_half, mode_k_half_sd) that ModeMaps, the volume explorer, StatePathway, the mode
check and MaskCreate's variability input read. Subtomogram particles are fitted from their tilt stacks, the images
of a particle grouped so that they share one coordinate (covmodes.Groups; docs/wiki/modes3d.md "Subtomogram
particles").

## Model and estimator

Particle $i$ at its refined pose, shift, contrast transfer function (CTF) and contrast scale $a_i$:
$x_i = a_i C_i P_i(\mu + d_i) + n_i$, $\mathrm{Cov}(d_i) = \Sigma = UU^T$ with $U$ the voxels x K matrix of the
(unnormalised) modes and $n_i$ white noise per Fourier shell. With the residual $r_i = x_i - a_i C_i P_i \mu$
whitened per shell and written as $2P$ real numbers $\rho_i$ (of the kx = 0 column only ky > 0, so no coefficient
appears twice), $E[\rho_i \rho_i^T] = B_i B_i^T + I$, $B_i = Q_i U$, $Q_i$ the whitened CTF-weighted projection.

1. The mean is an ordinary reconstruction (each image back-projected once, Wiener-regularised per shell); $a_i$ is
   the least-squares coefficient of the whitened image on the whitened projection of the mean, so the residual is
   orthogonal to that projection, and the modes' projections are taken orthogonal to it as well.
2. The covariance is fitted to the off-diagonal second moments (method of moments; Katsevich, Katsevich & Singer
   2015; Andén & Singer 2018), in low-rank form: $L(U) = \sum_i \sum_{p \ne q} (\rho_{ip}\rho_{iq} - (B_iB_i^T)_{pq})^2$.
   White noise has no off-diagonal second moment, so the noise level does not enter the fit. The gradient needs,
   per image, the K projections of $U$, K x K products and one back-projection of K values per frequency.
3. A block power iteration on the debiased second-moment operator (preconditioned by the 3D sampling density) gives
   the start; conjugate-gradient steps preconditioned on the left by the sampling density per shell and on the right
   by the data Gram matrix $(\sum_i B_i^TB_i)^{-1}$ fit $L$; each step has an exact line search, since
   $L(U - \alpha \Delta)$ is a quartic polynomial in $\alpha$ whose coefficients one pass over the particles gives.
4. A second, weighted fit: each image's off-diagonal residual matrix weighted by the first fit's covariance,
   $\mathrm{tr}(E_i \Sigma_{0i}^{-1} E_i \Sigma_{0i}^{-1})$ (generalised method of moments, Hansen 1982; the
   efficient weighting of a covariance fit). The unweighted fit counts the variance of the strong low-frequency signal
   into every cross product; the weighting removes it. The diagonal stays out.
5. Both fits stop where the marginal log-likelihood of 10 % of the particles, held out of the fit, is highest (fitted
   to convergence the moment fit takes up noise); then the whole fit is repeated on all particles, from the same
   start, with the numbers of steps the held-out particles chose. `n_iter` caps the steps per stage (0: 12).
6. The modes are the eigenvectors of $UU^T$ (through the $K \times K$ matrix $U^TU$) in real space (unit norm, sd = square root of the eigenvalue); the noise
   per shell is re-estimated as the residual power less the model's; the coordinates are the posterior means and
   variances under $z \sim N(0, I)$ on the fixed basis $W = (\mathrm{sd}_k u_k)$.

## Measurements

### Synthetic

Synthetic particles at their true poses (`scripts/covmodes_eval.py`; one RTX PRO 4000 Blackwell, 24 GB; at most 12
steps per stage). Scenes: *cont* / *states* / *noise* / *c5* are tests/test_modes.py's (3,000 particles, box 64 at
4 Å/px, signal-to-noise ratio about 0.4 per pixel, 3 modes, 12 Å): a domain translated by u x 24 Å with u uniform,
the same domain in two states 40 / 60 %, no motion, a C5 particle whose five domains move together (solved in C5).
*easy* and *hard* are scripts/hetero_scenes.py's (easy: 20,000 particles, SNR 0.1, three states with a continuous
motion, 3 modes, 10 Å; hard: 50,000 particles, SNR 0.05, six assembly states and an arm swinging 50 degrees, 8 modes,
10 Å). Held-out log-likelihood: each half set's model scored on the other half's particles (nats per particle, mean
of both ways; higher is better). Variance captured: share of the top-K variance of the true covariance (population of
true maps, masked and low-passed as the modes) along the solved modes.

| Scene | Score | Modes3D |
|---|---|---|
| cont | \|r(z1, u)\| | 0.982 |
| cont | half-set \|cc\| modes 1 / 2 / 3 | 0.964 / 0.860 / 0.009 |
| cont | variance captured | 0.952 |
| cont | held-out log-likelihood | 4643.80 |
| states | mixture accuracy | 1.000 |
| states | held-out log-likelihood | 4648.19 |
| noise | half-set \|cc\| (max) | 0.028 |
| noise | noise floor sd / \|mean\| | 0.037 |
| noise | held-out log-likelihood | 4652.53 |
| c5 | \|r(z1, u)\| | 0.982 |
| easy | k-NN state accuracy / ARI | 0.988 / 0.967 |
| easy | motion R^2 | 0.849 |
| easy | half-set \|cc\| modes 1 / 2 / 3 | 0.945 / 0.830 / 0.115 |
| easy | held-out log-likelihood | 4784.57 |
| easy | time (one solve) / peak GPU memory | 11.9 s / 2.6 GB |
| hard | k-NN state accuracy / ARI | 0.957 / 0.190 |
| hard | motion R^2 / map dcc | 0.938 / 0.942 |
| hard | variance captured | 0.895 |
| hard | half-set \|cc\| modes 1-8 | 0.76 0.78 0.90 0.86 0.66 0.63 0.31 0.03 |
| hard | held-out log-likelihood | 3924.69 |
| hard | time (one solve) / peak GPU memory | 89.8 s / 4.2 GB |

The solve times in this table are those of a slower implementation; the synthetic hard scene takes 32.0 s per solve
with the implementation described under "Solver implementation and timing".

The hard scene's modes 1 and 2 have nearly equal variance (sd 0.215 / 0.213 of |mean|; true 0.235 / 0.220), so each
is defined only up to a rotation within their plane, which lowers their matched per-mode half-set |cc|. Ablations on
the same scenes: the unweighted fit alone, iterated to its optimum, overfits (cont: training log-likelihood 4674.6,
held-out 4640.0; variance captured 0.908); stopped at the held-out likelihood's maximum it reaches 4642.9, the
weighted refit 4643.3, the refit on all particles 4643.8. On the hard scene the refit on all particles raised the
held-out log-likelihood from 3924.51 to 3924.69 (`refit` False keeps the first fit).

### EMPIAR-10076 and EMPIAR-10180

Public benchmarks through a Celeris project (`scripts/hetero_real.py`; particles imported in place with their
published poses and CTF; Modes3D, 8 modes, half check on, everything else default; one RTX 4500 Ada (24 GB) per job).
The times in the two tables of this section are those of a slower implementation of the solver; the times of the
implementation described here are under "Solver implementation and timing".

EMPIAR-10076 (bacterial large ribosomal subunit assembly; cryoDRGN's filter of 87,327 particles, cryoSPARC poses; 8 Å,
box 122 at 3.44 Å/px). k-NN: held-out accuracy of the 20 nearest neighbours' majority label on the coordinates; ARI:
a Gaussian mixture with as many components as labels vs the published major (5) / minor (14) classes. cryoDRGN:
its published latent coordinates (Zhong et al. 2021) on the same particles.

| | Modes3D | cryoDRGN (published z) |
|---|---|---|
| k-NN accuracy, major / minor classes | 0.9319 / 0.6592 | 0.9319 / 0.6643 |
| mixture ARI, major / minor | 0.535 / 0.442 | 0.660 / 0.376 |
| mixture clusters vs cryoDRGN's, ARI major / minor | 0.600 / 0.439 | - |
| half-set \|cc\| modes 1-8 | 0.94 0.91 0.79 0.62 0.50 0.01 0.03 0.08 | - |
| reproducible modes (\|cc\| >= 0.5) / halves' subspace overlap | 4 / 0.40 | - |
| sd / \|mean\| of modes 7-8 (noise floor) | 0.109 / 0.107 | - |
| job time (load, full solve, two half solves, outputs) | 4,283 s | - |
| full solve | 2,517 s | - |

EMPIAR-10180 (pre-catalytic spliceosome; cryoDRGN's filter of 139,722, RELION consensus poses; 10 Å):

Scores against cryoDRGN's published latent coordinates of the same particles (matched by image name): R^2 of each of
cryoDRGN's first three principal components predicted from the 8 Modes3D coordinates by 20-nearest-neighbour regression on
held-out particles, the reverse, and the canonical correlations.

| | Modes3D |
|---|---|
| cryoDRGN's PCs 1-3 from Modes3D's, R^2 | 0.749 / 0.683 / 0.282 |
| Modes3D's PCs 1-3 from cryoDRGN's, R^2 | 0.726 / 0.529 / 0.553 |
| canonical correlations 1-5 | 0.843 0.795 0.591 0.523 0.417 |
| half-set \|cc\| modes 1-8 | 0.85 0.80 0.65 0.65 0.47 0.46 0.11 0.06 |
| reproducible modes / halves' subspace overlap | 4 / 0.35 |
| job time / full solve | 6,630 s / 3,510 s |

139,710 particles were imported. On the synthetic hard scene the solver peaks at 4.2 GB of GPU memory.

## Solver implementation and timing

The projections and their adjoint run as a multi-channel Triton kernel on the half Fourier grid (`splat.slices` /
`slices_adjoint`, `covmodes.ft_half`; `grid_sample` fallback). The plain and weighted gradients are written out by
hand (checked against autograd in tests), the per-image target is held as three vectors and a 3 x 3 matrix, the line
search's quartic is computed on 16,384 random fitted particles (`LINE_SUBSET`), the Gram matrix is accumulated in
float64, held-out likelihoods are computed on the held-out rows only, and small eigen-decompositions go through
`modes.stable_eigh` (float64, symmetrised, jitter then SVD fallback; a non-finite input names its source).

The same benchmarks with this implementation (one RTX 4500 Ada; 8 modes, half check):

| | EMPIAR-10076 | EMPIAR-10180 |
|---|---|---|
| job time | 1,277 s | 1,992 s |
| full solve | 763 s | 1,124 s |
| k-NN accuracy major / minor | 0.932 / 0.660 | - |
| mixture ARI major / minor | 0.558 / 0.419 | - |
| clusters vs cryoDRGN ARI major / minor | 0.605 / 0.432 | - |
| canonical correlations with cryoDRGN 1-3 | - | 0.842 0.795 0.591 |
| half-set \|cc\| modes 1-8 | 0.94 0.91 0.79 0.62 0.07 0.22 0.02 0.07 | 0.85 0.80 0.48 0.46 0.44 0.44 0.11 0.08 |
| reproducible modes (\|cc\| >= 0.5) | 4 | 2 |

Synthetic hard scene (one RTX PRO 4000): 32.0 s per solve (k-NN 0.957, held-out 3924.69, variance captured 0.895).
`pilot_weight` 0.2 on EMPIAR-10076 was mixed (mode 6 |cc| 0.18 to 0.31, minor ARI 0.447 to 0.417), so it is not the
default. The deposited EMPIAR-10180 stacks hold six corrupt particle images (values up to ~1e34); the loader blanks
such images (`engine.NORM_MAX`).

## Summary

On EMPIAR-10076 the coordinates separate the published classes about as well as cryoDRGN's published latent
coordinates of the same particles (k-NN 0.932 / 0.660 against 0.932 / 0.664 major / minor; mixture ARI 0.558 / 0.419
against 0.660 / 0.376); on EMPIAR-10180 the first canonical correlation with cryoDRGN's coordinates is 0.842. On the
synthetic scenes a translated domain is recovered with |r| 0.982, two states are separated completely by a two-component
mixture, and particles without motion give modes with a half-set |cc| of 0.028 or less. Limitations: the weaker modes
reproduce poorly between half sets (4 of 8 modes reproducible on EMPIAR-10076, 2 of 8 on EMPIAR-10180; the third
synthetic mode of the cont scene 0.009), partly because the weighted fit's pilot down-weights the directions it
already holds, including its noise modes (`pilot_weight` 0.2 helped on the synthetic scenes and was mixed on
EMPIAR-10076); and each weighted step costs two passes with the pilot's projections recomputed, while the refit on all
particles doubles the fit.
