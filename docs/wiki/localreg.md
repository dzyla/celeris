# Local regularisation of refinement references

## In plain words

Not every part of a protein map is equally good. The core is often sharp, while a loop at the surface or the detergent
around a membrane protein is vague. During a refinement the pictures are compared with the current map, and the noise
in its vague parts can pull them into the wrong position.

**Local regularisation** goes through the map region by region and keeps only as much detail as each region really
has. Sharp parts stay sharp and vague parts are smoothed. The pictures are then lined up by what is reliable, which
can give a better map from the same data.

{{demo localreg "A simulated layer of a small protein (one chain of PDB 5A1A) in a belt that has only coarse detail, like the detergent around a membrane protein. Click anywhere in the pictures. The plot shows how much of each detail size is kept at that place. The steps are those of the job, in two dimensions and with its default settings; only half map 1 and the one curve of agreement between the halves are used, never the truth."}}

What it does, for one size of detail at a time:

1. **Measure.** How strong is detail of this size around each place in the map?
2. **Compare with the noise.** How strong would it be if there were only noise?
3. **Keep what stands out.** Where the detail is clearly stronger than noise, it is kept. Where it is not, it is
   removed.

Three things to try:

1. **Look at the belt, then at the core.** One filter keeps the same detail everywhere, so it fills the belt with
   noise. Region by region, the belt keeps its coarse shape and loses the noise, and the core keeps its detail.
2. **Compare the two middle pictures.** A refinement lines up its particles to such a map. Grain in the belt is
   something a particle can be lined up to by mistake.
3. **Add noise.** Less and less detail stands out, first in the weak places.

## The problem

A 3D refinement aligns each particle image against projections of a reference: the current half map of the particle's
half set, filtered. How that reference is filtered decides what the pose search fits. The **uniform reference** weights
every Fourier shell $k$ of a half map by one number, $\sqrt{2F(k)/(1+F(k))}$, with $F$ the FSC between the half maps
in the solvent mask ([[fsc]]). That weight is right where the map's signal-to-noise ratio (SNR) equals the mask's
average, and wrong elsewhere. In a membrane protein the ordered core holds signal to 3.5 Å while the detergent micelle
around it holds signal only to 10-15 Å: at 4 Å the uniform weight keeps the micelle's reconstruction noise at the
strength appropriate to the core, and the pose search partly aligns that noise.

**Local regularisation** weights each frequency band region by region, by a local SNR estimated from each half map
alone. It is applied to the references of [[refine3d]] (`local_reg`, on by default there) and of [[localrefine]] (on by default; off in its High resolution and
Keep every particle presets), as an option to those of HeteroRefine (in the per-class refinement after the classification) and TomoRefine3D, and to the half
maps of [[reconstruct]]. A refinement uses it with one model and without helical symmetry.

## The idea in simple terms

Think of the half map as a photograph in which some regions are in focus and others are not. A single sharpening
setting for the whole picture either leaves the sharp regions soft or turns the blurred regions into grain. Local
regularisation measures, region by region and for each scale of detail, whether the detail stands above the noise
level, and keeps it only where it does.

The local SNR is not known, and it must be estimated from each half map alone: a reference regularised with
information from the other half would share that half's noise, and the two half maps would no longer be independent.
Only one curve, the global FSC, is shared between the halves.

## The model

Write a half map as $h = s + n$, structure plus reconstruction error. Split it into band-pass components with a
partition of unity in $\log |k|$ (raised-cosine bands a quarter octave apart; Burt and Adelson 1983):

$$h_j = \mathcal{F}^{-1}\left[\phi_j(k)\, \mathcal{F}h\right], \qquad \sum_j \phi_j(k) = 1$$

Within band $j$ the error is modelled as zero-mean Gaussian with one variance $N_j$ inside the mask, and the signal as
having a local power $S_j(x)$ that varies over the map. The local power of the band,

$$P_j(x) = (G_j * h_j^2)(x)$$

averaged over a normalised Gaussian window $G_j$ whose width is a fixed number of the band's wavelengths
(`local_reg_window`), has expectation $S_j(x) + N_j$. Its relative standard deviation under noise alone is
$\sqrt{2 / K_j}$, where $K_j$ is the effective number of independent samples in the window,

$$\frac{1}{K_j} = \sum_r (G_j * G_j)(r)\, \rho_j(r)^2$$

with $\rho_j$ the band's autocorrelation. Because the window scales with the wavelength, $K_j$ is the same in every
band, about 100 for a window of one wavelength.

**Noise level.** $N_j$ is the band's error power inside the mask, from the masked half map's band power and the noise
share $1 - F(k)$ of the global FSC:

$$N_j = \frac{\sum_x m(x)^2 \left(\mathcal{F}^{-1}\left[\phi_j \sqrt{1 - F}\, \mathcal{F}(m h)\right]\right)^2}{\sum_x m(x)^2}$$

The solvent outside the mask gives the reconstruction noise of the half map, but not its error inside the particle: on
HCN1 (EMPIAR-10081) at fixed poses, the half-map difference had more power in the particle's region than in the
solvent in every band from 8 to 4.4 Å, since pose errors and particle-to-particle variability add error where the
density is. `local_reg_noise` solvent keeps the solvent estimate, $N_j = \mathrm{median}(h_j^2) / 0.4549$ over the
solvent, for comparison. When the masked FSC is the unmasked fallback of a mask too tight for the mask correction
([[fsc]]), its $1 - F$ is the noise share of the whole box rather than of the masked half, and the solvent estimate is
used instead.

**Local SNR.** The method-of-moments estimate $P_j / N_j - 1$, less $\kappa$ standard errors of its fluctuation under
noise alone, and clipped at zero, so that noise alone gets an SNR of about 0:

$$s_j(x) = \max\left(\frac{P_j(x)}{N_j} - 1 - \kappa \sqrt{2 / K_j},\ 0\right)$$

This soft-thresholded moment estimate is related to, but not the same as, the positive-part shrinkage estimators of
Stein (1981) and Efron and Morris (1973), which scale an estimate by a data-dependent factor rather than subtract a
threshold.

**Gain.** A half map of SNR $s$ has FSC $s / (1+s)$; the average of the two halves has SNR $2s$ and the Wiener weight

$$q_j(x) = \frac{2 s_j(x)}{1 + 2 s_j(x)}, \qquad g_j(x) = q_j(x)^p$$

with $p$ = `local_reg_power` (1: the Wiener weight; 0.5: the form of the uniform reference's weight). This is the local
Wiener filter of image restoration with a known noise level (Lee 1980), applied band by band. `local_reg_gain` hard
instead keeps each band whole where $q \geq 0.5$, drops it below 0.143 and scales it linearly in between.

**Reference.** $x_{ref}(x) = w_0 * h_0 + \sum_j g_j(x)\, h_j(x)$, with $h_0$ the band below 25 Å weighted by the global
FSC; then masked and low-passed at the alignment limit, as the uniform reference is.

**Density-modified references** (Refine3D's `ref_denmod`). The modified map $u$ has less noise than $h$, so by default
(`local_reg_stats` raw) the gains are measured on $h$, where the noise model holds, and its SNR is scaled by the
modification's per-shell gain $\rho_j = \mathrm{SNR}_{w}(k_j) / \mathrm{SNR}(k_j)$ (the modified reference's weight - the
images' SNR plus the modification's own gain, measured from that half alone ([[refine3d]]) - over the images' FSC, at
most `local_reg_rho_max`) before $g_j$ is applied to $u_j$. `local_reg_stats` modified measures the gains on the
modified map itself, its noise from that weight.

**Micelle weighting in the alignment** (`local_reg_mask_floor`). The micelle and other disordered parts also hold
low-resolution density that dominates the low shells of the alignment score. With a floor $f$ the reference is masked
by $m(x) [f + (1 - f)\, \sigma(x)]$, $\sigma(x)$ the mean gain of the bands between twice the resolution and the
resolution, smoothed: regions without signal in those bands are attenuated in the alignment, not removed.

Each graded reference uses the signal fraction of its own half. Refine3D's `membrane` auto (the default) also decides
half by half, at the first iteration finer than 6 Å with a solvent mask: half $h$ uses $f = 0.6$ for the rest of the
run when $\sigma_h(x) < 0.25$ in at least 20 % of the mask, from its own map alone, and its particles are aligned and
inserted in the wider band of `align_res_factor` 2 from then on.

[[refine3d]] gives the data sets on which the micelle weighting was measured.

## A worked example

Figure 1 builds a phantom of the membrane-protein problem: the density of a small protein (the ordered core, with the
signal fall-off of the [[fsc]] page's simulation) inside a ring of density 10 Å thick that holds only signal coarser
than 15 Å (the belt), in a 64 Å box at 1 Å per voxel. Two half maps get independent white noise, so that the core's
FSC crosses 0.143 near 3.5 Å. The uniform reference keeps the noise in the belt at the strength the core supports; the
local reference removes it there and keeps the core's detail. Measured against the truth, the power of the error finer
than 8 Å falls 3.5-fold in the belt (0.054 to 0.015) and by a quarter in the core (0.091 to 0.070). The local
resolution map (the finest band whose gain is at least 0.5) reads 3.7 Å in the core's best 5 %, 6.3 Å as the median
and 8.8 Å in the worst 5 % of the mask.

{{figure localreg-micelle "Local regularisation on a phantom of an ordered core in a disordered belt (box 64 at 1 Å per voxel). From left: 7 Å slabs of the truth, of half map 1, of the uniform reference (one FSC weight per shell) and of the locally regularised reference, both from half map 1 alone, inside the mask; then the local resolution map of the same slab. Computed with `celeris.localreg.local_regularise` at its defaults."}}

## The algorithm

Every refinement iteration finer than 15 Å (the resolution from which the dynamic mask is made), with one model and
without helical symmetry, for each half set alone:

1. take the solved half map $h$ (and, with `ref_denmod`, its density-modified version $u$);
2. one forward FFT; per band, the band-passed map, its squared values smoothed by the band's window, the band's noise
   level in the mask, $s_j$, $g_j$, and the gain times the band of the map the reference is made from;
3. sum over the bands; mask (times the micelle weighting) and low-pass at the alignment limit to give the reference.

The cost is about 4 FFTs of the box per band and half (13-15 bands): 0.2-0.3 s per half and iteration at box 240-256 on
one GPU. It needs no extra back-projections and no cross-validation folds, and the regulariser itself has no
candidate filters. In LocalRefine the gain exponent is by default chosen among 1, 4, 6 and 9 for each half and iteration
by the likelihood of a held-out tenth of that half's own particles ([[localrefine]]): the candidate references are
scored within one half and never compared with the other half's map. Other programs address
the same problem differently: non-uniform refinement (Punjani et al. 2020) chooses a low-pass filter for each region of
each half by cross-validation, and SIDESPLITTER (Ramlaul et al. 2020) filters the half maps during refinement by a local
signal-to-noise estimate.

## In the code

The whole regulariser: bands, local power, noise level, SNR, gain and the sum.

{{code celeris.localreg.local_regularise}}

The effective number of samples of a band's window:

{{code celeris.localreg.effective_samples}}

## Settings

These settings belong to Refine3D, LocalRefine and HeteroRefine. Reconstruct has `local_reg` and the first four options (window, kappa, power, noise); TomoRefine3D has `local_reg` only.

| Setting | Default | What it changes |
|---|---|---|
| `local_reg` | on in Refine3D and LocalRefine; off in HeteroRefine, Reconstruct | Local regularisation on or off. In LocalRefine its `local_reg_power` is chosen by held-out particles by default (`local_reg_choose`, [[localrefine]]). |
| `local_reg_window` | 1 | Window width (standard deviation) in wavelengths of each band. |
| `local_reg_kappa` | 3 | Standard errors of the local power removed before the SNR: noise alone gets a gain near 0. |
| `local_reg_power` | 1 | Exponent of the gain (1: the Wiener weight; 0.5: the form of the uniform weight). |
| `local_reg_noise` | fsc | fsc: the error inside the mask from the FSC; solvent: the half map outside the mask. LocalRefine always measures the noise outside the particle's sphere. |
| `local_reg_gain` | wiener | wiener: the gain above; hard: each band kept whole where the local SNR supports it, dropped where it does not (experimental). |
| `local_reg_stats` | raw | With `ref_denmod`: gains from the raw half, its SNR scaled by $\rho$ (raw), or from the modified map itself (modified). |
| `local_reg_rho_max` | 20 | With `ref_denmod`: the largest SNR gain credited to the modified map. |
| `local_reg_mask_floor` | 1 | Below 1: the micelle weighting in the alignment (1: off; the **Membrane or flexible** preset and Refine3D's `membrane` set 0.6). |

## Reading the results

On five public data sets that were not used to develop local regularisation or to select its settings, each refined
three times with it off and three times at the defaults from the same three slightly varied starting poses, the
defaults raised the mean map-model FSC with the deposited model by more than the protocol's threshold (twice the
standard error of the gain and at least 0.004) on all five, with a median gain of +0.034
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/localreg-heldout-rc.md)).

The job summary's `local_reg` lists, for the last iteration, the 5, 50 and 95 % points of a local resolution map in the
mask (the finest band whose gain is at least 0.5) and the correlation of the two halves' maps (each made from its own
half: a value near 1 means the regions are real), and writes that map as local_reg_res.mrc. The measurements on HCN1,
CB1 and beta-galactosidase are in [the local regularisation benchmark](https://github.com/dzyla/celeris/blob/main/docs/local-regularisation.md).

The same regulariser, at its defaults, also gives every refinement's secondary *regularised halves* FSC: each final half
map regularised alone and the pair scored in the job's mask, for comparison with programs that report the FSC of
regularised half maps. It is not the resolution ([[fsc]], "The regularised-halves FSC").

## Pitfalls

- **Judge by a model, not by the half-map FSC.** Regularisation changes the references, and so the poses; its effect
  shows in the map's agreement with an independent model more than in the FSC.
- **A mask that leaves out real density** puts it in the noise region of `local_reg_noise` solvent, and its gain falls;
  the default fsc noise level is measured inside the mask.
- **The regularised-halves FSC is not a resolution**: report the corrected FSC of the raw halves.

## References

{{refs burt_adelson1983 stein1981 efron_morris1973 lee1980 punjani2020 ramlaul2020}}
