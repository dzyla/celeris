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
the plain FSC of the two modified halves counts it as signal and reads a finer resolution than the halves support. The
method follows Terwilliger et al. (2020), with the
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
and negatively past 2.7 Å ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/denmod-heldout.md)). The library prior instead takes its shape from the density histogram of protein model maps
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
against 0.339 ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/denmod-heldout.md)).

The statistic the choice maximises is the numerator of the reported cross-validated FSC in the same shells, so the
reported FSC is the best of three. Each half's choice also uses the other half. Choosing on shells coarser than the
reported crossing (6 Å to the resolution, or 0.6 Å before it) was tried and picked worse candidates on the development
maps. The optimism of the choice was therefore measured
instead, on simulated half maps at two noise levels: the cross-validated FSC with the choice was no further from the
true FSC than with any single candidate
([record](https://github.com/dzyla/celeris/blob/main/records/data/denmod-ml-review.json)). No optimism from the choice
was measurable at that sample size.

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
weights on one checkerboard parity of voxels and applying them to the other (`cv_split`) did not change the
cross-validated FSC on a beta-galactosidase refinement, so no in-sample bias from the weights was found.
If $\rho_X$ is a map's correlation with the truth, $\mathrm{FSC}(U_1, A_2) = \rho_{U_1} \rho_{A_2}$ and $\mathrm{FSC}(A_1, A_2) = \rho_A^2$, so the FSC two independent halves of the modified
quality would have is

$$\mathrm{FSC}_{cv} = \frac{\mathrm{FSC}(U_1, A_2)\; \mathrm{FSC}(U_2, A_1)}{\mathrm{FSC}(A_1, A_2)}$$

(all corrected masked FSCs in the solvent mask, Chen et al. 2013, the three randomised on the same shells: those the
input halves' own unmasked FSC picks). For unmodified halves it is their own FSC. A modified half's flattened solvent
changes its unmasked FSC with the other half, so its own randomisation shells would differ from the input's, and the
first randomised shell's dip then fell on the crossing in one shell (EMD-58671: 4.24 Å against an input of 4.01 Å with
the curve above the input in every other shell; 3.81 Å on shared shells). In the
implementation the ratio is clamped to [−1, 1] with the denominator at least 0.001; where the input FSC is 0.02 or
less (noise) the input FSC is reported as it is; and when any of the three curves had to fall back to the unmasked
FSC (a mask too tight for the correction, [[fsc]]), all three are measured unmasked. Its 0.143 crossing is the job's
resolution.

How far the ratio can be trusted was measured on simulated half maps of three structures, five noise draws each, against
the FSC of the modified map with the truth (scripts/denmod_calibration.py, the self-fitted prior). With equal noise in
both halves, the crossing lay a median of one shell coarser than the true crossing at an input resolution of 3.63 Å
and zero shells from it at 4.62 Å (mean differences +0.04 and −0.01 Å); at 6.75 Å, and with unequal halves, it was
conservative on average (+0.74 ± 0.99 and +0.79 ± 0.85 Å), the curves running close to 0.143 over many shells.
When 10 % of the noise power was shared by the two halves, the crossing was 0.32 Å finer than the truth (median),
against 0.60 Å for the input half maps: like any FSC, the cross-validated one assumes independent halves
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/denmod-calibration.md), section on
denmod-calibration-044). The final map is the
average of $U_1$ and $U_2$, scaled shell by shell to the amplitude the input map has after Sharpen's filter, within the
mask (`final_filter` match_input), cut at the input's resolution. With `final_filter_extend` on, it continues past the
input's resolution up to the cross-validated crossing with Sharpen's filter with $\mathrm{FSC}_{cv}$: the input's
B-factor and the weight $\sqrt{2\,\mathrm{FSC}_{cv}/(1 + \mathrm{FSC}_{cv})}$ (Rosenthal and Henderson 2003). The
modification therefore changes the map's content, not its sharpening, and a per-residue Q-score compares like with like.
With `final_filter` cv the whole map goes through the $\mathrm{FSC}_{cv}$ filter; on a 4.8 Å map (EMD-73503) that
lowered Q by 0.021 against the input map, against 0.001 with the default
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/denmod-heldout.md)).

**Statistics where the signal is weak** (`adaptive_stats`, on). Each shell's covariances are averaged over a window
of shells. The window widens from ± `smooth_shells` until the signal power between the halves is `adaptive_z`
standard errors above zero, up to ± `adaptive_max` shells. Near and past the resolution a single shell's signal is a
small part of its noise. A fixed ± 2 window there kept the input even where the modified half was better: on GroEL
(EMD-84326, 2.6 to 2.3 Å) the modified half correlated 0.13 to 0.15 with the X-ray model, the input 0.05 ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/denmod-heldout.md)). Terwilliger
et al. (2020) handle this regime by fitting the FSC and carrying error ratios over from lower shells. The prior's input
is also continued past the input FSC's end to `reach_ratio` × the resolution (0.8). There it is weighted by the FSC's
exponential tail, fitted over the shells below 0.2 as in that paper.

## Measured against independent X-ray models

**Held-out test.** Eight EMDB entries were selected under a protocol committed before any half map was downloaded
(test H2: entries in a fixed order, every entry and protein used before in the development of DensityModify excluded;
each entry with two unmasked deposited half maps and an independent X-ray structure docked into the input map only;
input resolutions 2.84-3.98 Å; of 55 entries checked, 27 failed for masked half maps and 20 for an X-ray structure
covering only part of the map). DensityModify ran at its defaults, and Phenix `resolve_cryo_em` 2.1-6048 at its
defaults with the reported resolution and the sequence of every chain. The score M1 is the mean map-model FSC from the
input resolution to 0.6 Å finer (DensityModify: the map before the final filter, map_unsharpened.mrc); one map counts
as higher or lower than the other when M1 differs by more than 0.01
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/denmod-heldout-2.md)):

| Entry (X-ray) | Reported / input resolution | Input | DensityModify | `resolve_cryo_em` | DensityModify, amp | `resolve_cryo_em`, amp |
|---|---|---|---|---|---|---|
| EMD-62942 (6HZW) | 2.87 / 3.13 Å | 0.295 | 0.395 | 0.402 | 0.400 | 0.401 |
| EMD-13470 (3PVN) | 2.80 / 2.84 Å | 0.186 | 0.408 | 0.364 | 0.434 | 0.367 |
| EMD-28896 (5KDO) | 3.10 / 3.29 Å | 0.144 | 0.195 | 0.215 | 0.217 | 0.220 |
| EMD-15786 (5VRH) | 3.00 / 3.20 Å | 0.234 | 0.355 | 0.353 | 0.372 | 0.357 |
| EMD-75216 (4Z4D) | 3.60 / 3.83 Å | 0.193 | 0.269 | 0.284 | 0.316 | 0.287 |
| EMD-45064 (6CGM) | 3.82 / 3.51 Å | 0.178 | 0.276 | 0.232 | 0.301 | 0.242 |
| EMD-27264 (8D58) | 3.72 / 3.98 Å | 0.360 | 0.419 | 0.471 | 0.463 | 0.464 |
| EMD-41800 (1TZY) | 3.80 / 3.81 Å | 0.447 | 0.541 | 0.569 | 0.563 | 0.566 |

DensityModify raised M1 above the input's on all eight entries (by 0.051 to 0.222). Against `resolve_cryo_em` it was
higher on two, level on two and lower on four; with both maps on the input map's amplitude profile ("amp") it was
higher on four and level on four, so the differences of the delivered maps come from their amplitude profiles and not
from the modified content. The mean per-residue Q-score of the delivered map (map.mrc) was 0.003-0.015 below the input
map's, and Phenix's map had the higher Q-score on 7 of the 8 entries. The protocol's omit test (a composite of maps
with 20 segments of the data left out, compared with the omitted segments' model maps) flagged one entry. On fine maps
the gap to Phenix lies in the shells past about 0.2 Å finer than the input resolution: there the other half map holds
too little signal to verify the modified map, so DensityModify keeps the input, while Phenix keeps those terms on an
error model carried over from coarser shells.

**Development entries.** The method and its defaults were developed on the E6 benchmark entries (X-ray models docked
into the input map only), nine EMDB entries with deposited models, CB1-Gi, and the entries of earlier held-out tests,
which were afterwards used to choose the default of the final filter and are development data for the test above.
Scores are M1 of the method as frozen for that study. "Self-fitted" is DensityModify with the self-fitted prior and
`final_filter` cv, "defaults" the defaults of that study, and `resolve_cryo_em` Phenix 2.1 with the reported resolution
and the sequence, on the same half maps
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/denmod-heldout.md)):

| Entry | Input resolution | Input | Self-fitted | Defaults | resolve_cryo_em |
|---|---|---|---|---|---|
| aldolase, EMD-76791 (vs 1ZAH) | 3.24 Å | 0.339 | 0.342 | 0.499 | 0.474 |
| AcrB, EMD-18782 (vs 4DX5) | 4.04 Å | 0.389 | 0.437 | 0.444 | 0.474 |
| haemoglobin, EMD-76804 (vs 2DN1) | 4.01 Å | 0.135 | 0.179 | 0.201 | 0.203 |
| GroEL, EMD-84326 (vs 1SS8) | 3.15 Å | 0.138 | 0.189 | 0.258 | 0.270 |
| catalase, EMD-17962 (vs 1DGF) | 3.58 Å | 0.324 | 0.350 | 0.427 | 0.427 |
| SHMT2, EMD-18436 (vs 8AQL), first held-out test | 3.04 Å | 0.183 | 0.249 | 0.252 | 0.320 |
| alpha-hemolysin, EMD-67646 (vs 7AHL), first held-out test | 3.90 Å | 0.299 | 0.279 | 0.365 | 0.421 |
| CTP synthase, EMD-42611 (vs 4ZDJ), first held-out test | 4.05 Å | 0.270 | 0.330 | 0.329 | 0.379 |
| GAPDH, EMD-27579 (vs 6YND), first held-out test | 3.30 Å | 0.225 | 0.336 | 0.360 | 0.350 |

On the nine EMDB entries and CB1-Gi, the defaults were at or above the self-fitted settings on all ten, and above
`resolve_cryo_em` on six. Phenix stayed ahead on four maps coarser than 3.6 Å: a 160-pixel box, two micelle-embedded
receptors, and a 4.8 Å map. The development numbers are recorded in that record and in
[records/data/denmod-ml-gap.json](https://github.com/dzyla/celeris/blob/main/records/data/denmod-ml-gap.json), scored by the
script `scripts/denmod_gap.py`.

On the nine public EMDB entries of a further comparison (2.2-4.8 Å, four membrane proteins; development data for the
held-out test above), DensityModify at its defaults minus `resolve_cryo_em` averaged +0.021 (95 % $t$ interval −0.034
to +0.076; higher on six), so no difference was shown at $n = 9$: DensityModify scored higher on the four maps finer
than 3.3 Å and Phenix on three of the five coarser ones, by up to 0.071 (EMD-73503)
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/denmod-vs-phenix.md)). On CB1-Gi (EMPIAR-10288,
a refinement at 3.81 Å, PDB 6N4B) the gap lay in Phenix's working resolution, not in its prior, mask or sharpening:
given 3.81 Å, `resolve_cryo_em` modified the shells to 3.07 Å (0.8 times the resolution) and scored 0.460 in the band
3.81-3.21 Å, against 0.428 for DensityModify at its defaults and 0.319 for the input; with the working resolution that
DensityModify effectively uses (3.39 Å) it scored 0.380-0.381 (same record).

## Time

On the eight held-out entries above DensityModify took a median of 10.6 s per entry (95 % confidence interval
2.8-25.5 s) on one RTX 4500 Ada GPU that no other process used, and `resolve_cryo_em` a median of 60 s (27-216 s) on a
CPU node with eight cores allotted; per entry, `resolve_cryo_em` took a median of 6.9 times as long (4.5-14.1 times)
([record](https://github.com/dzyla/celeris/blob/main/records/data/denmod-timing-044.json)). More modification cycles and region weights by local resolution were neutral or worse on the development entries
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/denmod-heldout.md)).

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
| `filter_power` | 0.5 | The exponent of the FSC in the prior's input filter; 1 = the half's Wiener filter. 0.25 and 0.7 were worse on average. |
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
| `cycles` | 1 | Modification cycles; 2 and 3 lowered the map-model FSC on the aldolase map (0.498 to 0.482 and 0.462). |
| `cv_split` | off | Fit the combination weights on one checkerboard parity of Fourier voxels and apply them to the other. Off because it did not change the cross-validated FSC on a beta-galactosidase refinement. |

The measurements quoted in this table are in the
[record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/denmod-heldout.md) (development entries,
sections 2, 5 and 6).

## Reading the results

- `resolution_a` is the cross-validated 0.143 crossing of the modified half maps; `resolution_input_a` the input's;
  `resolution_modified_halves_a` the modified halves' own FSC, which is optimistic by construction. The gap between the
  last two near the crossing (`fsc_gap_modified_vs_cv`) is what the prior made alike in both halves.
- `denmod.png`: the FSC curves (input, cross-validated, modified halves, each modified half against the other input
  half) and slices before and after. A warning appears when the cross-validated resolution is not better than the
  input's.
- `map_lowpass_a` is where `map.mrc` ends. With the default final filter (match_input, `final_filter_extend` off) the
  delivered map holds no Fourier terms finer than the input's resolution, so `resolution_a` describes the modified
  half maps and `map_unsharpened.mrc`, not `map.mrc`; the job page, its figure and the job list say so when the two
  differ. Phenix `resolve_cryo_em` instead keeps its density-modified map up to its working resolution (about 0.8 x the
  resolution given), weighted per shell by its estimated FSC_ref, and its reported resolution (FSC_ref 0.5) is that of
  the delivered map.
- `map_unsharpened.mrc` is the average of the modified halves before the final sharpening and FSC weighting, for
  filtering of one's own. It is still density-modified, not a raw reconstruction, and it is not low-passed.
- The test that matters is a map-model FSC against an independent model, as in the measurements above.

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
  with the signal by a Monte Carlo Stein estimate). The other half enters only through the global per-shell FSC.

## References

{{refs terwilliger2020 zhang_main1990 bovy2011 rosenthal_henderson2003 chen2013}}
