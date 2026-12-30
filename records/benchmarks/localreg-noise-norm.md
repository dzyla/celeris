# Local regularisation: the band noise level N_j and its bias

`localreg.local_regularise` (noise `fsc`, the default) sets the band noise level as
N_j = sum_x m^2 y^2 / sum_x m^2 with y = F^-1[phi_j sqrt(1 - FSC) F(m h)] (divided by the gridding variance v where
given). The masked map already carries m, so the soft edge enters the numerator as m^4.

Derivation (stationary white noise of variance s2, noise share 1): E y(x)^2 = s2 (b_j^2 * m^2)(x), b_j the band kernel.
With B_j = b_j^2 / sum b_j^2, E N_j / N_j(true) = <m^2, B_j * m^2> / sum m^2 <= sum m^4 / sum m^2 (Cauchy-Schwarz;
B_j's spectrum lies in [0, 1]); the bound is reached only in bands much finer than the mask edge, coarser bands read
lower. The significance margin kappa and the membrane threshold were selected on development data with this estimator.

## Size of the bias: white noise through real solvent masks

`scripts/localreg_noise_bias.py` at ecf3711c9 (localreg is unchanged through the final code), CPU, 8 threads: unit
white noise (two realisations) through each mask, FSC 0, all bands to Nyquist, run through `local_regularise` itself
(released cropped grids); ratio of N_j to the true band power (mean over bands, min-max). Masks: the solvent masks of the
R2 rerun's on-arm seed-0 refinements (H1-H5) and of the R1 rerun's seed-1 refinements of the nine-set comparison
(N1-N9); three spheres (radius, raised-cosine edge in A, 1 A pixels).

| Mask | box (px) | pixel (A) | sum m^4 / sum m^2 | m2 (released): band mean (min-max) |
|---|---|---|---|---|
| sphere r50 edge15 box160 | 160 | 1 | 0.918 | 0.827 (0.639-0.914) |
| sphere r30 edge15 box160 | 160 | 1 | 0.872 | 0.733 (0.439-0.869) |
| sphere r80 edge6 box256 | 256 | 1 | 0.978 | 0.896 (0.743-0.975) |
| H1 | 288 | 1.2156 | 0.956 | 0.849 (0.688-0.951) |
| H2 | 320 | 0.996 | 0.947 | 0.820 (0.630-0.943) |
| H3 | 380 | 1.4 | 0.957 | 0.848 (0.684-0.951) |
| H4 | 360 | 1.34 | 0.965 | 0.879 (0.759-0.961) |
| H5 | 240 | 1.5 | 0.951 | 0.807 (0.620-0.940) |
| N1 | 150 | 1.07 | 0.944 | 0.802 (0.594-0.938) |
| N2 | 288 | 0.844 | 0.965 | 0.881 (0.734-0.962) |
| N3 | 320 | 1.06 | 0.941 | 0.828 (0.680-0.935) |
| N4 | 240 | 1.07 | 0.953 | 0.837 (0.636-0.946) |
| N5 | 336 | 1.27 | 0.960 | 0.869 (0.749-0.956) |
| N6 | 312 | 0.83 | 0.950 | 0.846 (0.672-0.947) |
| N7 | 400 | 1.29 | 0.947 | 0.831 (0.673-0.939) |
| N8 | 320 | 0.765 | 0.941 | 0.815 (0.559-0.938) |
| N9 | 256 | 1.059 | 0.957 | 0.852 (0.682-0.956) |

The finest bands approach sum m^4 / sum m^2; on the 14 solvent masks the coarse bands (25-10 A) read 0.56-0.86 of the truth.

Data: `records/data/localreg-noise-norm-2026-12-21.json`.
