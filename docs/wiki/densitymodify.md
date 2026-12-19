# DensityModify: half-map density modification

## In plain words

A finished map still holds noise, but much is known about how a protein looks. The water around it is flat
and featureless, and the protein has dense places where the atoms are.

This step uses that knowledge to remove noise from the map, much as you would clean a faded page of text knowing that
the paper is white and the ink is black. The danger is seeing what one expects to see. The program therefore works on
two halves of the data separately, and judges each improved half against the untouched other half. Look at that
checked number, not at how clean the map looks.

## The problem

A half map is signal plus noise. Sharpening and FSC weighting ([[sharpen]]) scale whole shells: they cannot tell the
signal from the noise within a shell, so they change no phase. Real-space knowledge can: a voxel in the solvent should
be near zero, and inside the protein a value the size of the noise is more likely noise than density. Changing voxel
values by such a rule changes the phases of every shell. **Density modification** improves a map from its two half
maps in this way, and estimates how much better the result is with a cross-validated FSC. The danger is that the rule
invents what it expects. Because the same rule is applied to both halves, whatever it makes up is common to both, so
the plain FSC of the two modified halves counts it as signal: on beta-galactosidase (EMPIAR-10204) the modified halves
read 2.53 Å by their own FSC against 2.83 Å cross-validated. The method follows Terwilliger et al. (2020), with the
density prior fitted by extreme deconvolution (Bovy et al. 2011); the cross-validated FSC is described below.

## The idea in simple terms

Think of restoring a faded, noisy photograph of a page of text when one knows that the paper is white and the ink is
black. A grey pixel in a blank margin is noise and can be set to white; a pixel inside a letter is pulled toward black.
Protein maps have the same kind of regularity: solvent is flat, and the values inside a protein follow a skewed
distribution (many near-average voxels and a tail of atoms) that noise does not have. Each half map is pulled toward
that distribution on its own, the result is mixed with the original half shell by shell in the proportion that the data
support, and the improvement is measured against the other half's untouched map, which the modification never saw.

The picture leaves out that a prior can be wrong: a weakly ordered domain looks like low density and would be pulled
toward the solvent. The local signal scale below deals with that.

## The model

For each half $i$ alone:

**1. A filtered estimate.** $x_i = F A_i$, the half map through a per-shell filter: the half maps' B-factor (Guinier
fit, as Sharpen's) times their FSC to the power $p$ (`filter_power`, 0.5). With $p = 1$, the half's Wiener filter,
a voxel is mostly signal where there is signal, but the shells near the resolution limit are damped so much that the
prior has little high-resolution density to work on; $p = 0.5$ keeps more of it (the combination in step 3 decides,
shell by shell, how much of the result to keep). Its noise is measured from the half difference,
$F(A_1 - A_2)/\sqrt{2}$: one standard deviation $\sigma$ inside the protein, one outside.

**2. A prior for the voxel values.** Inside the protein, a mixture of $K$ Gaussians (`components`, 3) for the noise-free
value $y$, fitted to the half's own voxels with the noise deconvolved (each component seen with variance
$v_k + \sigma^2$):

$$p(y) = \sum_k \pi_k\, \mathcal{N}(y;\, \mu_k, v_k)$$

and the observed value is $x = y + n$ with noise $n \sim \mathcal{N}(0, \sigma^2)$.

In the solvent, one Gaussian. The modified map is the posterior mean of every voxel,

$$E[y \mid x] = \sum_k r_k(x) \left( \mu_k + \frac{v_k}{v_k + \sigma^2}(x - \mu_k) \right)$$

with the responsibilities $r_k(x) \propto \pi_k\, \mathcal{N}(x;\, \mu_k, v_k + \sigma^2)$,

blended by a soft protein mask $M_i$: $d_i = M_i E_{\mathrm{protein}} + (1 - M_i) E_{\mathrm{solvent}}$.

One prior for the whole protein treats a weaker domain (more mobile, lower local resolution) as low density and pulls
it toward the solvent. Inside the protein the prior therefore works on $z = x / s$, with $s$ the local signal scale
(`local_scale_a`, 8 Å):

$$s^2(r) = \frac{\max\left(V_x(r) - \sigma^2,\; f\,(V_x - \sigma^2)\right)}{V_x - \sigma^2}$$

$V_x(r)$ the variance of $x$ in a Gaussian window about $r$ (weighted by the protein mask), $V_x$ that of the whole
protein, $f$ = `local_scale_floor` (0.1). Each voxel's noise is then $\sigma / s$ (the mixture is fitted with that
noise voxel by voxel), and the posterior mean is multiplied by $s$ again. For a single
Gaussian this is just a scale factor (no information); the skewed mixture makes it non-linear: noise-sized values are
lowered and the atoms kept, and the solvent is flattened. $M_i$ is half $i$'s own (that half low-passed to
max(6 Å, twice the resolution), thresholded at the half difference's noise level, +1 Å, 4 Å soft edge, inside the
solvent mask), so no voxel of one half shapes the other's prior.

**The shape of the protein prior** (`prior`, auto). A mixture fitted to the half's own values describes the half at
its own, blurred resolution. With the noise deconvolved voxel by voxel, its components can shrink to nearly single
values; the posterior mean then snaps voxels toward a few levels. On the aldolase map of the benchmark below
(EMD-76791, X-ray model 1ZAH) the modified half then correlated less with the model than its input from 3.5 Å on,
and negatively past 2.7 Å. The library prior instead takes its shape from the density histogram of protein model maps
(12 public X-ray structures, the values within 3.5 Å of an atom, standardised, `scripts/denmod_histograms.py`) at
`target_ratio` × the resolution (0.8). Histograms of known structures are the classic density prior (Zhang and Main
1990) and the default of Terwilliger et al. (2020). The histogram is placed on the half's own deconvolved signal mean
and standard deviation, so only its shape comes from the table. Because the table is sharper than the half, the
posterior mean raises the atoms. With `prior` auto, three candidates are run: library at 0.8 and 0.65 × the
resolution, and the self-fitted mixture. The one kept is the one whose modified halves agree best with the other,
untouched half over the input resolution to 0.6 Å finer, the mean of $\mathrm{FSC}(U_1, A_2)$ and
$\mathrm{FSC}(U_2, A_1)$ there. No model enters the choice. The library won on 12 of 15 development maps. The
self-fitted mixture won on a 2.2 Å map, where it was also better against the model (0.149 against 0.075). It also won
on two maps where the library was better against the model: EMD-53561, 0.296 against 0.316, and EMD-55132, 0.315
against 0.339.

The statistic the choice maximises is the numerator of the reported cross-validated FSC in the same shells, so the
reported FSC is the best of three. Each half's choice also uses the other half. Choosing on shells coarser than the
reported crossing (6 Å to the resolution, or 0.6 Å before it) was tried and picked worse: the mean loss against the
best candidate was 0.009 against 0.004 on the development maps. The optimism of the choice was therefore measured
instead, on the simulated half maps of the tests: 8 noise draws at two noise levels. Over the resolution to 0.6 Å finer,
the cross-validated FSC minus the true FSC averaged -0.026 ± 0.037 with the choice. Each candidate alone gave
-0.025 to -0.029. The reported crossing was on average 0.023 Å coarser than the true one with the choice, and 0.010 to
0.041 Å coarser for single candidates. No optimism from the choice was measurable at this sample size.

Optionally, `local_center_a > 0` first removes each half's own smooth local protein background
$b_i = G(M_i x_i) / G(M_i)$, fits and scales the residual $x_i - b_i$, and adds $b_i$ back after the posterior mean.
Residual noise is measured after the same centering operation; the solvent posterior still works on $x_i$.
The setting is the Gaussian smoothing standard deviation in Å, not a resolution cutoff. It defaults to 0 (off) and
is experimental.

**3. Combination by shell.** Write the masked spectra of the input half $A_i$ and the modified half $D_i$ as
$\alpha S + $ error, with $S$ the true signal. Products with the *other* half's input give the signal power
$P = \langle A_1 \bar{A}_2 \rangle$ and the modified map's signal scale; products within a half give the total
covariance $\Sigma$ of $(A_i, D_i)$, signal and error together, per shell. The best linear estimate of $S$ from the
pair has weights

$$w = \Sigma^{-1} g, \qquad g = (P,\; \langle D_i \bar{A}_{3-i} \rangle)$$

$$q = \frac{w \cdot g}{P}$$

and $U_i = w \cdot (A_i, D_i) / q$ is an unbiased half map again (signal scale 1); $q$ is its predicted squared
correlation with the truth. A shell where $q$ would not beat the input's, or where the modified map's covariance with
the other half reads negative (noise, past the input's FSC), keeps the input.

The weights are measured twice (`split_weights`): in the spectra masked to the protein ($M_i$) and in those masked to
the rest of the solvent mask (detergent, a nanodisc, disordered parts), and each region gets its own,
$U_i = M_i U_{\mathrm{protein}} + (1 - M_i) U_{\mathrm{rest}}$. In the rest the estimate $w \cdot (A_i, D_i)$ is left
as it is (signal scale $q$): divided by $q$ a region without signal ($q \approx 0$) would have its noise multiplied;
where it keeps the input, the input is multiplied by its own Wiener weight.
One set of weights for the whole mask let the detergent decide how much of the modified map the protein got.

**The cross-validated FSC.** $\mathrm{FSC}(U_1, A_2)$ compares modified half 1 with half 2's untouched map. The prior
and the protein mask of half 1 come from half 1 alone, but two steps use half 2: the noise level the prior is
deconvolved with is measured from the two halves' difference, and the combination weights use products with half 2's
input ($P$ and $\langle D_1 \bar{A}_2 \rangle$). $U_1$ therefore depends weakly on half 2's noise. Fitting the
weights on one checkerboard parity of voxels and applying them to the other (`cv_split`) gave the same
cross-validated FSC (beta-galactosidase 2.553 against 2.569 Å), so no in-sample bias from the weights was found.
If $\rho_X$ is a map's correlation with the truth, $\mathrm{FSC}(U_1, A_2) = \rho_{U_1} \rho_{A_2}$ and $\mathrm{FSC}(A_1, A_2) = \rho_A^2$, so the FSC two independent halves of the modified
quality would have is

$$\mathrm{FSC}_{cv} = \frac{\mathrm{FSC}(U_1, A_2)\; \mathrm{FSC}(U_2, A_1)}{\mathrm{FSC}(A_1, A_2)}$$

(all corrected masked FSCs in the solvent mask, Chen et al. 2013). For unmodified halves it is their own FSC. In the
implementation the ratio is clamped to [−1, 1] with the denominator at least 0.001; where the input FSC is 0.02 or
less (noise) the input FSC is reported as it is; and when any of the three curves had to fall back to the unmasked
FSC (a mask too tight for the correction, [[fsc]]), all three are measured unmasked. Its 0.143 crossing is the job's
resolution.

How far the ratio can be trusted was measured on simulated half maps of three structures, five noise draws each,
against the FSC of the modified map with the truth. With equal noise in both halves and an input resolution of 3.6 or
4.8 Å, the crossing was within 0.03 Å of the truth on average; at 7.0 Å the error was +0.63 ± 1.16 Å (conservative on
average, but single runs ranged from 16 shells too conservative to 11 shells too optimistic). When 10 % of the noise
power was shared by the two halves, the crossing was 0.31 ± 0.09 Å too optimistic in every run: like any FSC, the
cross-validated one assumes independent halves. The final map is the average of $U_1$ and $U_2$, scaled shell by shell
to the amplitude the input map has after Sharpen's filter, within the mask (`final_filter` match_input), cut at the
input's resolution. With `final_filter_extend` on, it continues past the input's resolution up to the cross-validated
crossing with Sharpen's filter with $\mathrm{FSC}_{cv}$: the input's B-factor and the weight
$\sqrt{2\,\mathrm{FSC}_{cv}/(1 + \mathrm{FSC}_{cv})}$ (Rosenthal and Henderson 2003). The
modification therefore changes the map's content, not its sharpening, and a per-residue Q-score compares like with
like. With `final_filter` cv the whole map goes through the $\mathrm{FSC}_{cv}$ filter; on a 4.8 Å map
(EMD-73503) that lowered Q by 0.021 against the input map, against 0.001 with the default.

**Statistics where the signal is weak** (`adaptive_stats`, on). Each shell's covariances are averaged over a window
of shells. The window widens from ± `smooth_shells` until the signal power between the halves is `adaptive_z`
standard errors above zero, up to ± `adaptive_max` shells. Near and past the resolution a single shell's signal is a
small part of its noise. A fixed ± 2 window there kept the input even where the modified half was better: on GroEL
(EMD-84326, 2.6 to 2.3 Å) the modified half correlated 0.13 to 0.15 with the X-ray model, the input 0.05. Terwilliger
et al. (2020) handle this regime by fitting the FSC and carrying error ratios over from lower shells. The prior's input
is also continued past the input FSC's end to `reach_ratio` × the resolution (0.8). There it is weighted by the FSC's
exponential tail, fitted over the shells below 0.2 as in that paper.

## Measured against independent X-ray models

The development entries of the study were the E6 benchmark entries (X-ray models docked into the input map
only), nine EMDB entries with deposited models, and CB1-Gi. Scores are the mean map-model FSC from the input's
resolution to 0.6 Å finer. "Self-fitted" is DensityModify with the self-fitted prior and `final_filter` cv, "defaults" its defaults, and
`resolve_cryo_em` is Phenix 2.1 with the reported resolution and the sequence, on the same half maps:

| Entry | Input resolution | Input | Self-fitted | Defaults | resolve_cryo_em |
|---|---|---|---|---|---|
| aldolase, EMD-76791 (vs 1ZAH) | 3.24 Å | 0.339 | 0.342 | 0.499 | 0.474 |
| AcrB, EMD-18782 (vs 4DX5) | 4.04 Å | 0.389 | 0.437 | 0.444 | 0.474 |
| haemoglobin, EMD-76804 (vs 2DN1) | 4.01 Å | 0.135 | 0.179 | 0.200 | 0.203 |
| GroEL, EMD-84326 (vs 1SS8) | 3.15 Å | 0.138 | 0.189 | 0.258 | 0.270 |
| catalase, EMD-17962 (vs 1DGF) | 3.58 Å | 0.324 | 0.350 | 0.428 | 0.427 |

On the nine EMDB entries and CB1-Gi, the defaults were at or above the self-fitted settings on all ten, and above
`resolve_cryo_em` on six. Phenix stayed ahead on four maps coarser than 3.6 Å: a 160-pixel box, two micelle-embedded
receptors, and a 4.8 Å map. The development numbers are recorded with the script
`scripts/denmod_gap.py`. The held-out test is pre-registered in
`records/data/e8-denmod-heldout-protocol.json`. The haemoglobin map's per-residue Q stays 0.011
below the input map's; with the self-fitted settings it was 0.015 below, and Phenix's was 0.013 below.

The held-out test used four EMDB entries chosen and pre-registered before download, with the method frozen first.
Scores are M1 for the input / self-fitted / defaults / `resolve_cryo_em`:

| Entry | Input | Self-fitted | Defaults | `resolve_cryo_em` |
|---|---|---|---|---|
| SHMT2, EMD-18436 (vs 8AQL) | 0.183 | 0.249 | 0.252 | 0.320 |
| alpha-hemolysin, EMD-67646 (vs 7AHL) | 0.299 | 0.279 | 0.365 | 0.421 |
| CTP synthase, EMD-42611 (vs 4ZDJ) | 0.270 | 0.330 | 0.329 | 0.379 |
| GAPDH, EMD-27579 (vs 6YND) | 0.225 | 0.336 | 0.360 | 0.350 |

On all four, the defaults were at or above the self-fitted settings (within 0.01 on two). Per-residue Q was within
0.006 of the input map. The data-omit test showed no density restored where data were removed. Phenix
`resolve_cryo_em` stayed ahead on three of the four entries, by 0.05 to 0.07. Where it is ahead, the gap lies in the
shells finer than about 0.4 Å past the input's resolution. There the other half map holds too little signal to verify
the modified map, so DensityModify keeps the input.

## A worked example with the self-fitted prior

These numbers were measured with the self-fitted prior and the final filter `cv`, not with the defaults; for the
defaults, see the section above. Mean map-model
FSC from the input's resolution to 0.6 Å finer, for the input half maps, this job, and Phenix
`resolve_cryo_em` (Terwilliger et al. 2020; Phenix 2.1, default settings, a sequence file with all copies) on the same
half maps, each against a deposited model:

| Data set | Input resolution | Model | Input | DensityModify | resolve_cryo_em |
|---|---|---|---|---|---|
| beta-galactosidase (EMPIAR-10204) | 2.98 Å | PDB 6CVM | 0.266 | 0.424 | 0.428 |
| INX-6 (EMPIAR-10291) | 3.48 Å | PDB 6KFH | 0.137 | 0.230 | 0.250 |
| HCN1 (EMPIAR-10081) | 3.70 Å | PDB 5U6O | 0.274 | 0.361 | 0.317 |
| CB1-Gi (EMPIAR-10288) | 3.81 Å | PDB 6N4B | 0.296 | 0.376 | 0.431 |

The model of INX-6 was built into a map from the same images, so it is not fully independent. DensityModify then took
about 1 s per map on one GPU, and `resolve_cryo_em` 0.7 to 1.8 min on 16 CPU cores. With the defaults
(`prior` auto: three candidates) a job takes 0.6, 1.7 and 6.3 s at boxes 128, 200 and 300 on an RTX 5090, and a single
library candidate about 10 % more than the refinement hook's call. A prior taken from deposited density, a
protein volume from the sequence, more modification cycles and region weights by local resolution were neutral or
worse on these sets.

## The algorithm

1. Run Sharpen's post-processing on the input halves in the solvent mask: corrected FSC, B-factor, resolution.
2. Build each half's own protein mask.
3. Filter both halves by $F$; make the noise map from their difference.
4. Per half: the local signal scale; fit the protein prior (EM with the noise deconvolved, on up to 400,000 voxels)
   and the solvent prior; take posterior means; blend by the protein mask.
5. Per half and region (protein, rest of the mask): the per-shell covariances (smoothed over $\pm$ `smooth_shells`),
   the weights and the combined half; the two regions blended by the protein mask. Past the input FSC's end (its first
   shell at or below 0.01) a shell is combined only where the modified half's covariance with the other half beats the
   same covariance with that other half's phases randomised from the end on: a mask-only null, built as for the
   corrected masked FSC. In a shared mask both maps carry the mask's imprint of the lower shells; without the null,
   halves of a simulated 9.1 Å refinement came out anti-correlated with the truth past the end (FSC −0.14 on average),
   with it +0.06.
6. The cross-validated FSC, the modified halves' own FSC beside it, the final map; a directional FSC, cross-validated
   cone by cone the same way. A cone's cross-validated value is a measurement only while the input halves' FSC in that
   cone stands above three times its predicted noise (and above 0.02); past that shell the cone has no value, and a
   cone that has not crossed 0.143 by then has no crossing of its own. Where density modification extends the
   resolution, the crossings of most cones lie past that shell: the cross-validated directional FSC is then reported
   as not measured (no cFAR, sphericity or anisotropy), and the page shows the input halves' directional FSC, corrected
   for the mask, in its place.

## In the code

The noise-deconvolved Gaussian mixture (look for `tot = v + s2`: each component is seen through the noise):

{{code celeris.denmod.fit_prior}}

The posterior mean that modifies the voxels:

{{code celeris.denmod.posterior_mean}}

The local signal scale:

{{code celeris.denmod.local_scale}}

The per-shell maximum-likelihood weights and the "keep the input where it is not beaten" rule:

{{code celeris.denmod.combine}}

The whole: filter, modify each half, combine against the other half, and the cross-validated FSC (`f_cv`).

{{code celeris.denmod.density_modify}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `mask` | auto | The solvent mask: auto (from the half maps, as Sharpen's `halves`; a helical refinement: its own mask), input (the input job's mask), a MaskCreate job or an .mrc file. |
| `cls` | 0 | For an input with classes: the class (1-based); 0 = the class with the most particles. |
| `components` | 3 | Gaussians in the protein prior (5 gave the same on beta-galactosidase and INX-6). |
| `b_factor` | 0 | The B-factor (Å²) of the prior's input filter and of the final map; 0 = the half maps' Guinier fit, as in Sharpen. |
| `fit_from_a` | 10 | The Guinier fit starts at this resolution (Å). |
| `smooth_shells` | 2 | Per-shell statistics averaged over ± this many shells. |
| `filter_power` | 0.5 | The exponent of the FSC in the prior's input filter; 1 = the half's Wiener filter. Against the deposited models above, 0.5 raised the map-model FSC in the top 0.6 Å band by 0.002 to 0.035 over 1; 0.25 and 0.7 were worse on average. |
| `local_scale_a` | 8 | The window (Gaussian standard deviation, Å) of the local signal scale; 0 = off. |
| `local_scale_floor` | 0.1 | The local signal variance is at least this share of the protein's. |
| `local_center_a` | 0 | Experimental: remove each half's smooth local protein background (Gaussian standard deviation, Å) before the prior and add it back after; 0 = off. |
| `extend_to` | 0 | Continue the prior's input past the input FSC's end up to this multiple of the resolution, so that the prior can extrapolate into those shells; 0 = off. Off because the gain changed sign between data sets and with `extend_weight`. |
| `extend_weight` | 0.1 | The weight of those extended shells. |
| `split_weights` | on | Separate combination weights in the protein and in the rest of the solvent mask; off = one set of weights. |
| `protein_lowpass_a` | 0 | Each half's protein mask is made from that half low-passed to this resolution (Å); 0 = max(6 Å, twice the resolution); negative = the solvent mask instead. |
| `protein_extend_a` | 1 | The protein mask is grown by this much (Å). |
| `protein_soft_a` | 4 | The protein mask's soft edge (Å). |
| `prior` | auto | The protein density prior: self (a mixture fitted to the half itself), library (the histogram table at `target_ratio` × the resolution), or auto (both kinds tried; the one that agrees best with the other untouched half is kept). |
| `target_ratio` | 0.8 | The library histogram's resolution as a multiple of the input's, for prior library and for `auto_candidates` entries without a ratio. The default auto candidates are fixed: library at 0.8 and 0.65, and the self-fitted prior. |
| `target_envelope_a` | 3.5 | The table's region: values within this distance of an atom (1.5, 2.5 or 3.5 Å). |
| `adaptive_stats` | on | Combination statistics over a window that widens where a shell's signal is weak. |
| `adaptive_z` | 3 | ... until the window's signal power is this many standard errors above zero. |
| `adaptive_max` | 12 | ... at most ± this many shells. |
| `reach_ratio` | 0.8 | The prior's input continued past the input FSC's end to this multiple of the resolution, weighted by the FSC's fitted tail; 0 = off. |
| `final_filter` | match_input | The final map's filter: match_input (the input map's own amplitude per shell), cv (Sharpen's filter with the cross-validated FSC), cv_input_cut, input. |
| `final_filter_extend` | off | With match_input: past the input's resolution, Sharpen's filter with the cross-validated FSC. Chosen by a pre-registered rule over 19 entries: with it, 4 entries had more than 10 % of residues losing more than 0.05 in Q, against 1 without it (mean Q change +0.0006 with, −0.0023 without; map-model FSC the same). |
| `auto_candidates` | (empty) | With `prior` auto: the candidates, such as library:0.8,library:0.65,self; empty = those three. |
| `target_gain` | 1 | The library histogram's spread relative to the half's signal (1.2 and 1.5 were worse). |
| `target_local` | off | A library model per region at its local resolution, blended between `target_levels` levels; within ±0.004 of one model on 15 development maps. The local resolution is measured from both half maps, so each half's choice of model per region depends on the other half. That makes it a shared statistic, like the solvent mask, not each half's own. |
| `target_levels` | 3 | The number of those levels. |
| `band_levels` | 0 | A library model per resolution band (2 to 4 nested low-passes); within ±0.005 of one model; 0 = off. |
| `extrapolate` | off | Experimental. Past the shells the other half can verify, weights from the trend of the modified half's gain over the input (a lower confidence bound), up to `extrapolate_ratio` × the resolution; shells whose measured weights were accepted keep them. On the 15 development maps it raised the map-model FSC by 0.018 and 0.056 on the two 2.2 Å maps, by 0.003 to 0.008 on three others and by at most 0.0002 on the rest; scored with every map on the same amplitude profile, it was never more than 0.0002 below off. A variant that also replaced accepted measured weights raised the map-model FSC of a held-out map (TRAP, EMD-44468) by 0.008 while the amplitude-matched score fell by 0.009; a gain that can be partly a change of amplitude, not of content, is why it is off by default. The delivered map's Q-score does not change, because the final filter cuts those shells (`extrapolate_filter` carries them into the map, but it lowered Q on four maps and is off). The cross-validated FSC measures those shells against the other half like any others; where that half holds no signal (phase-randomised controls) its crossing did not move past the randomisation edge. Because the mask spreads each shell into its neighbours, the crossing can still move by one shell (EMD-43827: 3.51 against 3.56 Å, the curve 0.144 against 0.141 there). |
| `extrapolate_filter` | off | With `extrapolate`: the final map's filter continued into the extrapolated shells with their modelled FSC. It lowered the delivered map's Q-score on four development maps (by up to 0.087 on a 4.8 Å map). |
| `protein_mass_kda` | 0 | Optional: the protein's mass, from its sequence for example. Each half's protein region is set to hold that volume (1.21 Å³ per Da). With the models' masses on the development maps it was not uniform: −0.079 to +0.039. |
| `aniso_prior` | off | Remove the half maps' direction-dependent fall-off before the prior. It lowered the map-model FSC on most development maps. |
| `box_margin_a` | 0 | Experimental: modify only the cube around the solvent mask plus this margin. At 5 and 10 Å it was not uniform on the development maps (−0.015 to +0.025). |
| `extrapolate_ratio` | 0.7 | ... how far, as a multiple of the resolution. |
| `extrapolate_z` | 1 | ... standard errors below the fitted trend. |
| `cycles` | 1 | Modification cycles; 2 and 3 were worse on 4 of 5 benchmark maps. |
| `cv_split` | off | Fit the combination weights on one checkerboard parity of Fourier voxels and apply them to the other. Off because it changed nothing: beta-galactosidase read 2.553 Å with it and 2.569 Å without. |

## Reading the results

- `resolution_a` is the cross-validated 0.143 crossing; `resolution_input_a` the input's;
  `resolution_modified_halves_a` the modified halves' own FSC, which is optimistic by construction. The gap between the
  last two near the crossing (`fsc_gap_modified_vs_cv`) is what the prior made alike in both halves.
- `denmod.png`: the FSC curves (input, cross-validated, modified halves, each modified half against the other input
  half) and slices before and after. A warning appears when the cross-validated resolution is not better than the
  input's.
- `map_unsharpened.mrc` is the average of the modified halves before the final sharpening and FSC weighting, for
  filtering of one's own. It is still density-modified, not a raw reconstruction.
- The test that matters is a map-model FSC against an independent model, as in the worked example.

## Pitfalls

- **Detail the data do not hold.** A prior applied to both halves makes them alike. Judge the result by the
  cross-validated FSC and by a map-model FSC against an independent model, never by the modified halves' own FSC.
- **The modified half maps are not independent.** `half1_unfil.mrc` and `half2_unfil.mrc` must not be sharpened,
  mask-corrected or compared as half maps. Sharpen and a second DensityModify refuse this job as input; start from the
  half maps it came from.
- **A weak domain.** With `local_scale_a` 0 a mobile domain is pulled toward the solvent; keep the local scale on.
- **Density modification inside refinement.** Refine3D's `ref_denmod` applies density modification to the alignment
  references only, never to the reported half maps ([[refine3d]] has its measurements). It uses this job's prior
  (self-fitted, fixed ± 2 shell statistics, no reach, one candidate) but not its combination: this job weighs each
  modified half against the other, untouched half and reports the cross-validated FSC, which inside a refinement would
  make the two half sets depend on each other. There each half is combined with its own modification from its own
  data (its noise from a split of its own particles at the global per-shell FSC level, the modification's covariance
  with the signal by a Monte Carlo Stein estimate). The earlier `ref_denmod` estimator of that kind, which combined each half's modified map with the other half's map, is retired and replaced by the within-half estimator; the other half enters only through the global per-shell FSC.

## References

{{refs terwilliger2020 zhang_main1990 bovy2011 rosenthal_henderson2003 chen2013}}
