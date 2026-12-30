# Sharpen: B-factor, FSC weighting and local resolution

## In plain words

The map that comes out of a refinement is blurred, although the fine detail is in it. Movement, damage and small
errors have weakened the fine detail more than the coarse shape. **Sharpening** turns it back up, so that the side
chains of the protein become visible.

The program measures from the map how much was lost, and how fine a detail can still be trusted, and it stops there.
It also shows which regions of the map are sharper than others. Every refinement already sharpens its own map, so this
step is for when you want another mask or another strength. If the map looks grainy and full of small disconnected
dots, it has been sharpened too much.

{{demo sharpen "An 18 Å thick layer of a simulated map of beta-galactosidase (PDB 5A1A) from 200,000 particles, blurred with a B-factor of 150 Å². The plot shows how strong each detail size is, on a logarithmic scale, in your map and in the real protein. How much is noise can be told exactly here because the protein is known."}}

Three things to try:

1. **Sharpen slowly.** The blue curve lifts towards the dashed one and the chain becomes clearer. Soon the noise grows
   faster than the protein, because the finest waves hold nothing else.
2. **Tick the box.** The two half maps tell the program which detail is real ([[fsc]]). With the rest left out, the
   map can be sharpened by the full 150 Å² without drowning in noise. Celeris does this too.
3. **Go on to 400 Å².** Even with the box ticked the map breaks up into dots. This is what an oversharpened map looks
   like.

## The problem

A reconstruction's amplitudes fall with resolution much faster than the structure's: the image envelope, the detector,
beam-induced motion, alignment errors and flexibility all multiply the signal by something close to
$\exp(-B s^2/4)$. The map is then correct but blurred: the side chains are in the phases but invisible. Boosting the
high frequencies brings them out; the question is by how much. Too little leaves the map blurred, too much amplifies
noise into false detail, and past the resolution where the half maps stop agreeing there is only noise to boost. The
*Sharpen and local resolution* job (post-processing) turns two half maps into the map one looks at and the numbers one
reports: the resolution from the mask-corrected FSC ([[fsc]]), a B-factor from a Guinier plot, a map corrected for the
detector, sharpened and weighted shell by shell by its FSC, and a local-resolution map with a locally filtered map.
Every refinement already sharpens its own map with the same code; this job is for another mask, another B-factor, or a
map imported with its half maps.

## The idea in simple terms

Picture a photograph taken through frosted glass: the outlines are there, the fine texture is faded. Sharpening turns
the fine detail back up, by a factor that grows with how fine it is. The B-factor sets how fast the factor grows; it is
read from the map itself, from how fast its amplitudes fall off. A second factor, the FSC weight, turns each resolution
back down by how much of it is signal, so that the boost stops where the half maps stop agreeing. The page on
[[masks-sharpening]] explains B-factors, masks and local resolution in general; this page describes what the job
computes.

## The model

**Resolution.** The FSC of the masked half maps, corrected for the mask's own correlation by phase randomisation from
the shell where the unmasked FSC falls below 0.8 (Chen et al. 2013), and by a second randomisation for the leakage of
the shells the halves share, crosses 0.143 at the reported resolution ([[fsc]] explains both corrections and the
threshold). Shells past the last one the half maps hold data in (a band-limited reconstruction is empty beyond its
limit) get no FSC, and the low-pass is never finer than that shell.

**B-factor (Guinier plot).** With $A(s)$ the amplitude of the shell at spatial frequency $s$ (Å⁻¹), the plot of
$\ln A$ against $s^2$ is close to a straight line at high resolution,

$$\ln A(s) = c - \frac{B}{4} s^2$$

and the applied B-factor is $b = -B$ (Å², negative: it sharpens). Two ways to measure $A$: *empirical* (the default),
the RMS amplitude of the masked map, fitted from `fit_from_a` (10 Å) to the measured resolution; *relion*, the mean
amplitude of the unmasked map, FSC-weighted, fitted from `fit_from_a` to Nyquist. The *relion* method is the procedure
of relion_postprocess's automatic B-factor at its defaults (RELION 5.0: from 10 Å to Nyquist, `--autob_highres` 0,
the weights ending at the first shell with an FSC below 10⁻⁴); the FSC that weighs the amplitudes is this job's
corrected FSC. On the same half maps and masks, the fitted B (empirical) agreed with that of relion_postprocess
(RELION 5.0.1, `--auto_bfac`) within 6 Å² on two pairs of EMPIAR-10204 half maps and within 13 Å² on EMPIAR-10291
(−145 against −157 Å²); with the detector MTF applied in both programs it was −33 and −36 Å² on the two EMPIAR-10204
pairs, against −27 and −35 Å² from relion_postprocess, and without the MTF the fit on the same maps read −61 and
−64 Å², since the B then also makes up for the detector ([record](https://github.com/dzyla/celeris/blob/main/records/data/sharpen-vs-relion-postprocess-044.json)). Both divide by
the detector's MTF first. The fit is repeated on the two halves of its range: a curved plot (membrane
proteins, flexible parts) has two B-factors, $b_{lower}$ and $b_{upper}$.

**The filter.** Each Fourier coefficient of the average of the halves at $|k| = s$ is multiplied by

$$H(s) = \frac{1}{\mathrm{MTF}(s)}\; e^{-b s^2 / 4}\; \sqrt{\frac{2\,\mathrm{FSC}(s)}{1 + \mathrm{FSC}(s)}}\; L(s)$$

The square root is the expected correlation of the full map with the truth (Rosenthal and Henderson 2003), the
figure-of-merit weight that keeps noisy shells down (zero past the FSC's first zero); $L$ is a cosine low-pass at the
resolution over `edge_shells` shells. Without an MTF correction the B-factor also has to make up for the detector, and
the middle resolutions are over-weighted.

**Local resolution.** At grid points inside the mask, and outside it wherever the average of the halves low-passed to
15 Å (or to 3 times the global resolution, if coarser) stands above the solvent noise, both half maps are cut out in a cube of about 7 times the global resolution,
multiplied by a Hann sphere, and their FSC crosses 0.143 at the local resolution (a windowed FSC, Cardone et al. 2013).
The locally filtered map blends maps low-passed at a ladder of resolutions, choosing per voxel by its smoothed local
resolution, and never filters a voxel finer than the global resolution. [[masks-sharpening]] describes the method and
its limits.

## A worked example

With $b$ = −53.5 Å² (an example value), the factor
$e^{-b s^2/4}$ is $e^{53.5 / (4 \times 36)}$ = 1.45 at 6 Å and $e^{53.5 / (4 \times 9)}$ = 4.42 at 3 Å: detail at 3 Å
is raised three times as much as detail at 6 Å. At the resolution the FSC weight is
$\sqrt{2 \times 0.143 / 1.143}$ = 0.50, so the net gain there is about 2.2, and it falls to zero within `edge_shells`
shells past it.

Figure 1 shows the whole procedure on simulated half maps: the Guinier plot and its fit, the amplitudes after
sharpening, and the map at no B, at the fitted B and at twice it.

{{figure sharpen-guinier "Sharpening simulated half maps (box 64 at 1 Å per voxel, resolution 3.0 Å in a soft mask). Left: the Guinier plot of the masked average of the halves, its straight-line fit from 10 Å to the resolution (applied B = 4 × slope = −106 Å²), and the amplitudes after sharpening. Right: a 7 Å slab of the map filtered with the FSC weight at B = 0, at the fitted B, and at twice it. Computed with `celeris.sharpen.postprocess`."}}

## The algorithm

1. Read the half maps and take the mask: `auto`, the input job's own mask file (a refinement's is the mask its
   resolution is reported in, so the B is the one the refinement reported; an imported map's is the one imported with
   it), else as `halves` (with a warning for a job that should have written a mask, a note for an imported map);
   `halves`, made from the half maps (low-passed to 15 Å, thresholded at 5 noise standard deviations of the half
   difference and at least 5 % of the low-passed map's peak, pieces under 5 % of the largest dropped, grown by 3 Å,
   with a soft edge of max(8 Å, 6 px)); `refine`, the input job's mask; or a MaskCreate job or an .mrc file. A helical refinement whose mask
   is on another grid than its half maps is refused with `auto`.
2. Find the last shell with data; compute the unmasked, masked, randomised and corrected FSCs; read the resolution.
3. Measure the shell amplitudes, divide by the MTF, fit the Guinier line, and take $b$ (or the given `b_factor`).
4. Build $H(s)$ and filter the average of the halves: `sharpened.mrc` (whole box) and `sharpened_masked.mrc`.
5. Check the share of the 15 Å low-passed density outside the mask, the randomised FSC at the resolution (the mask's
   own correlation), the quality and curvature of the Guinier fit, and single-shell FSC dips.
6. Local resolution and the locally filtered map, unless the corrected FSC never falls below 0.143 before Nyquist.
   Local values finer than 1.1 times Nyquist are reported as bounds (`at_bound`, their share of the mask).
7. With `local`: the locally sharpened map (`sharpened_local.mrc`, [Local sharpening](#local-sharpening)), from the
   local resolution of step 6 (measured for it alone when `local_res` is off).

## Local sharpening

**The problem.** One B-factor fits the average falloff of the whole mask. A well-ordered core falls more slowly than
the average and a flexible domain faster, so the global map over-sharpens the core's noise and leaves the flexible
domain blurred; its Guinier plot is then curved (the `b_lower` / `b_upper` warning). With `local` model_free or model,
the job also writes `sharpened_local.mrc`, in which each region is sharpened by its own falloff and cut at its own
local resolution, in the manner of LocScale (Jakobi et al. 2017) and its model-free mode (Bharadwaj et al. 2026).

**The model.** The average of the halves (divided by the MTF) is split into bands $y_j$ a quarter octave apart from
10 Å up (the partition of unity of [[localreg]]); the band below 10 Å is kept as it is. In each band the
local power $P_j(x)$ is $y_j^2$ averaged in a Gaussian window of 1.5 wavelengths of the band, the local noise $N_j(x)$
is the same average of the band of half the halves' difference, and the signal is $S_j = \max(P_j - N_j, 0)$. Each
voxel's falloff is a weighted straight-line fit of $\ln \sqrt{S_j / (n_j R_j^2)}$ against $s_j^2$ over the bands up
to its local resolution (weights $S_j / P_j$, $n_j$ the number of Fourier terms in band $j$), whose slope gives the
local B-factor $b(x)$ relative to the reference $R$. Model-free, $R$ is a generic atomic profile: the mean squared
electron scattering factor of randomly placed atoms of average protein composition (Wilson 1949; Peng et al. 1996;
Bharadwaj and Jakobi 2022 describe the profile of real proteins). Model-based, the reference is the model map's own
local band amplitude (one fit of $\ln \sqrt{S_j / P^{model}_j}$, so map and model share weights and bands), and each
region falls as the model map does there. The field
$b(x)$ is smoothed (a Gaussian of twice the global resolution). Only its differences are kept: each voxel's value
minus the median inside the mask, limited to $\pm 4 r^2 \ln 1.5$ Å² (14.6 Å² at $r$ = 3 Å: at the global
resolution $r$ a region's band is raised or lowered at most 1.5 times against the global B, less the part below the
10 Å anchor, so two regions differ by at most $1.5^2$), added to the global B of the Guinier fit
expressed against the same reference (model-free) or to that median (model-based). Fits that end at 5-6 Å read the
falloff steeper than a fit to the global resolution, because a protein's profile between 10 and 5 Å is not the
reference's; without the global centre a receptor-G protein complex (EMD-53561) read −382 Å² against the global
−133 Å² and its map-model FSC fell by 0.075 at 8-5.9 Å. The output is

$$\hat{\rho}(x) = y_0(x) + \sum_j e^{-b(x)(s_j^2 - s_0^2)/4}\, \sqrt{S_j(x) / P_j(x)}\, L_j(x)\, y_j(x)$$

with $\sqrt{S_j / P_j}$ the local figure-of-merit weight (Rosenthal and Henderson 2003 at the local SNR) and $L_j$ a
cosine edge from the voxel's local resolution to one band beyond it. The local resolution is the job's own
(localres.mrc), smoothed in log by a Gaussian of the global resolution and never finer than it.

**Measured** on eleven public data sets with models: five Celeris refinements used for development
(beta-galactosidase EMPIAR-10204, T20S EMPIAR-10025, HCN1 EMPIAR-10081, CB1 EMPIAR-10288 and INX-6 EMPIAR-10291, scored
against their fitted models) and six EMDB entries with deposited half maps and models (mask from the halves), chosen
before any result in two groups of three. The first group (EMD-42593, EMD-53561, a receptor-G protein complex, and
EMD-55132) was held out for a first version without the centring on the global B and then used to check the centring
(EMD-53561 is the failure case described above); the second (EMD-45780, EMD-64756, EMD-73503) was chosen before the
centring was evaluated and run once with the final method. Scores against
the model: map-model FSC in the model mask averaged over 8 Å to 1.5 r (low), 1.5 r to 1.15 r (mid) and 1.15 r to r
(high), r the global resolution; Q-score (Pintilie et al. 2020); EMRinger (Barad et al. 2015); and the map-model
correlation over the quarter of the residues with the worst local resolution. Differences from the global map
(`sharpened.mrc`):

| Data set | r (Å) | map-model FSC low / mid / high | Q | EMRinger | CC, worst quarter | locally filtered: FSC high / Q | LocScale 2.0: FSC high / Q | Phenix: FSC high / Q |
|---|---|---|---|---|---|---|---|---|
| EMPIAR-10204 | 3.03 | +0.001 / +0.001 / +0.026 | +0.003 | -0.182 | +0.072 | +0.037 / +0.009 | -0.002 / -0.091 | +0.025 / -0.014 |
| EMPIAR-10025 | 2.96 | +0.002 / +0.002 / +0.031 | +0.009 | -0.176 | +0.066 | +0.037 / +0.010 | -0.024 / -0.066 | +0.005 / -0.010 |
| EMPIAR-10081 | 3.78 | -0.006 / +0.002 / +0.036 | +0.004 | +0.192 | +0.097 | +0.024 / +0.008 | +0.015 / -0.012 | -0.068 / -0.044 |
| EMPIAR-10288 | 3.81 | -0.003 / -0.001 / +0.022 | +0.005 | +0.087 | +0.056 | +0.022 / +0.008 | +0.010 / -0.013 | -0.061 / -0.048 |
| EMPIAR-10291 | 3.48 | -0.002 / +0.005 / +0.011 | +0.004 | -0.249 | +0.056 | +0.007 / +0.001 | +0.008 / -0.028 | +0.012 / -0.023 |
| EMD-42593 | 2.17 | -0.001 / -0.008 / -0.006 | +0.005 | +0.062 | +0.097 | +0.010 / +0.001 | -0.012 / -0.078 | +0.040 / +0.002 |
| EMD-53561 | 3.93 | +0.001 / +0.005 / +0.022 | +0.006 | +0.124 | +0.054 | +0.022 / +0.008 | -0.079 / -0.101 | +0.019 / -0.010 |
| EMD-55132 | 4.12 | -0.000 / -0.001 / +0.002 | -0.003 | +0.064 | +0.032 | +0.005 / +0.000 | +0.009 / +0.000 | +0.000 / -0.002 |
| EMD-45780 | 3.25 | -0.001 / +0.001 / +0.012 | -0.002 | +0.036 | +0.073 | +0.010 / +0.005 | +0.000 / -0.036 | +0.014 / +0.006 |
| EMD-64756 | 3.86 | -0.005 / -0.004 / +0.013 | -0.000 | +0.500 | +0.059 | +0.017 / +0.006 | -0.027 / -0.076 | -0.036 / -0.086 |
| EMD-73503 | 4.82 | +0.005 / -0.003 / +0.017 | +0.029 | -0.237 | +0.105 | +0.028 / +0.021 | -0.033 / +0.002 | -0.116 / +0.010 |

Local sharpening raised the high band on ten of eleven sets (EMD-42593 at 2.2 Å: −0.006) and the correlation in the
worst-resolved quarter on all eleven (+0.03 to +0.10); the low and mid bands moved by −0.008 to +0.005 and the Q-score
by −0.003 to +0.029. EMRinger rose on seven sets and fell on four (by up to 0.25). The locally filtered map
(`localres_filtered.mrc`, global B, each voxel low-passed to its local resolution) gained as much or more in the high
band on eight sets and more Q on eight; local sharpening gained more in the correlation. LocScale 2.0 (version 2.4.1,
its default model-free mode, which predicts the reference with a trained network; Bharadwaj et al. 2026) lost Q on
nine sets; its maps had the highest correlations (smoother). Phenix: map_sharpening 2.1 (the successor of
local_aniso_sharpen) with local_sharpen=True and the resolution given. It gained more than local sharpening on EMD-42593 (+0.040 in the
high band) and lost map-model FSC at every band on four sets (HCN1, CB1, EMD-64756, EMD-73503). Model-based local sharpening (`local` model, the deposited or fitted model with its
B-factors) is not in the table: it used the model it is scored against. Each map took 0.1-1.0 s on one RTX 4500 Ada
after the local resolution ([record](https://github.com/dzyla/celeris/blob/main/records/data/local-sharpen-044.json)). Because the
method is not better than the global map on every set and every score, `local` is off by default.

**Limits.** Wider local B ranges sharpened the poorly ordered regions of the two membrane proteins more and lowered
their map-model FSC on the membrane protein HCN1 (before the global centre). A locally sharpened map is for interpretation, like the locally filtered one: its FSC is
not a resolution. Model-based local sharpening scales each region towards the model's map, so the map leans towards
that model where its density is weak: it shows the density the model expects, it cannot validate the model, and its
map-model scores are not independent (the job says so). Trained enhancers (LocScale 2.0's default network,
DeepEMhancer) are for viewing in the same way.

## In the code

The whole post-processing: look for `halves_content_end`, the call to the corrected FSC, `amplitude` (RMS or mean per
shell), the `np.polyfit` of the Guinier line, and the filter `weight` with the FSC term and the cosine edge.

{{code celeris.sharpen.postprocess}}

The B-factor and the weights combined in log space:

{{code celeris.mapfilter.sharpening_gain}}

The automatic mask from the two halves:

{{code celeris.masks.auto_mask}}

Local sharpening, both passes (the falloff fit, then the gains):

{{code celeris.localsharpen.local_sharpen}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `b_factor` | 0 | A given B-factor (Å², negative sharpens); 0 with `auto_b` fits it. |
| `auto_b` | on | Fit the B-factor when `b_factor` is 0; off allows a manual B of zero. |
| `fit_from_a` | 10 | The Guinier fit starts at this resolution (Å). |
| `fit_to_a` | 0 | The Guinier fit ends here (Å); 0 = the measured resolution (empirical) or Nyquist (relion). |
| `fit_method` | empirical | empirical: RMS amplitude of the masked map; relion: mean amplitude of the unmasked map, FSC-weighted. The empirical B-factor agreed with relion_postprocess within 6 Å² on two EMPIAR-10204 half-map pairs and within 13 Å² on EMPIAR-10291 (see the B-factor paragraph). |
| `fit_weighted` | off | Also weight the empirical fit by the FSC (relion's amplitudes already are when `fsc_weight` is on). |
| `resolution_a` | 0 | The low-pass (Å); 0 = the corrected FSC's 0.143 crossing. |
| `mask` | auto | auto, halves, refine, a MaskCreate job or an .mrc file (algorithm step 1). |
| `edge_shells` | 2 | The width of the low-pass's cosine edge (Fourier shells). |
| `fsc_weight` | on | Weight each shell by $\sqrt{2\,\mathrm{FSC}/(1 + \mathrm{FSC})}$. |
| `mtf` | (empty) | The detector MTF: a RELION .star file; auto = the detector from the movies' frame size, with RELION's curve when RELION is installed; ideal = an ideal counting detector's pixel MTF (an upper bound); empty = no correction. |
| `mtf_apix` | 0 | The pixel size (Å) the MTF refers to, the detector's before binning; 0 = the half maps' (auto / ideal: the movies' physical pixel). |
| `cls` | 0 | A job with classes: the class (1-based) to sharpen. |
| `local_res` | on | Compute local resolution: `localres.mrc`, `localres_filtered.mrc` and a figure. |
| `local_window_a` | 0 | The local-resolution window (Å); 0 = about 7 times the resolution. |
| `local_memory_mb` | 512 | The working-memory budget of the local resolution (MB), also limited by the free device memory. |
| `anisotropic` | off | Experimental: filter cone by cone from the directional FSC instead of one global curve. Against a known truth it was worse (normalised error 0.0124 against 0.0116 without it at B −100 Å², 0.0186 against 0.0166 at −300 Å²; [record](https://github.com/dzyla/celeris/blob/main/records/data/rebalanceviews-044.json)). |
| `local` | off | Also write `sharpened_local.mrc`: model_free (each region's falloff brought to a generic atomic profile) or model (to the falloff of the model's map, `local_model`), cut at each region's local resolution ([Local sharpening](#local-sharpening)). |
| `local_model` | (empty) | For `local` model: the atomic model in the half maps' frame, a job holding one (its number) or a .pdb / .cif file. |
| `pocs` | off | Experimental: fill a missing cone of the half maps by projection onto convex sets (mask support, positivity, symmetry). The halves share those constraints, so their FSC is no longer a valid resolution and can read finer than the map is. |
| `pocs_iters` | 50 | Iterations of `pocs`. |
| `pocs_cone_angle` | 35 | The missing cone's half-angle (degrees) for `pocs`; 0 = estimated from the directional FSC. |

## Reading the results

- `resolution_a` is the corrected masked FSC at 0.143, with `resolution_masked_uncorrected_a`,
  `resolution_unmasked_a` and `resolution_fsc05_a` beside it. A large gap between masked and corrected means the mask
  creates correlation; a gap between unmasked and corrected is normal (solvent noise).
- `postprocess.png`: the FSC curves, the Guinier plot before and after sharpening with the fit range, and central
  slices with the mask outline. A straight Guinier plot with `r2` near 1 means the B-factor is well defined. A warning
  with `b_lower` / `b_upper` means the plot is curved: one B over-sharpens one range and under-sharpens the other. Use
  the locally filtered map, or a B between the two.
- `density_outside_mask` above 2 %: the mask cuts the particle; make it larger ([[maskcreate]]). A randomised FSC above
  0.2 at the resolution: the mask's edge is too sharp.
- `sharpened_local.mrc` and `local_b.mrc` (with `local`): the locally sharpened map and its local B-factor (Å²,
  relative to the reference); the summary's `local_sharpen` gives the median and the 5-95 % range inside the mask.
- `localres.mrc` and `localres_filtered.mrc`: colour the sharpened map by the first, or look at the second. A local
  resolution at Nyquist over much of a map that is not near Nyquist warns of half maps that share noise.

## Pitfalls

- **Comparing runs by the sharpened map.** The sharpened map is for looking and model building; compare runs by the
  corrected FSC of the half maps, or against a model.
- **Over-sharpening.** A B-factor fitted over a curved Guinier plot, or a manual B that is too negative, turns noise
  into speckle. Check the map at a lower contour level and compare with the locally filtered map.
- **A mask that cuts density** both lowers the B-factor fit and inflates the FSC; grow or soften it.
- **No MTF.** Without the detector's MTF the B-factor absorbs it; set `mtf` to auto when the movies came from a known
  detector.

## References

{{refs rosenthal_henderson2003 chen2013 cardone2013 jakobi2017 bharadwaj2026 bharadwaj_jakobi2022 wilson1949 peng1996 pintilie2020 barad2015}}
