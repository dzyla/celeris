# Preferred orientation: what Celeris has, and what its experimental settings did

Preferred orientation (most particles in a few views) leaves some directions of Fourier space thinly sampled, or
not sampled at all. No processing step adds information along a direction no image measured: only more views do
(tilted collection, other grids, detergents / additives). What Celeris has for it:

- **Diagnosis.** Every 3D refinement writes the directional FSC (`diagnostics.write_directional_fsc`: 300 cones of
  20°, each corrected for the mask's own correlation; sphericity, cFAR, worst / best direction; files
  `fsc_directional.*`) and the angular distribution (`views.png`, SCF, occupied share).
- **Thinning** (RebalanceViews, `rebalance.py`): over-full view bins capped, a Select of the rest. It evens the
  directional FSC (cFAR up) by losing particles from the full views. Against the truth all particles stay best, but
  it beats a random subset of the same size by a wide margin (numbers below). Use it to see how much of an anisotropy
  is the view distribution, not as a better map.
- **`AbinitioParams.rebalance`** (ab initio's refinement, `abinitio._view_weights`): the same cap as a weight inside
  the reconstruction (no ~10° bin counts more than rebalance x the median bin; bins under it keep weight 1). Off
  by default.
- **Experimental settings** (off by default, marked "(experimental)" in the forms; every job run with one says so in
  its warnings): Reconstruct `reweight` / `reweight_gamma`, Refine3D `rebalance` / `anti_trap` /
  `anisotropic_sharpen`, Sharpen `anisotropic` / `pocs` / `pocs_iters` / `pocs_cone_angle`.
  None made the map closer to the truth on the synthetic sets below; two make the reported numbers better while the
  map gets worse. They are kept for experiments.

## How they were measured

`scripts/preferred_orientation_eval.py`: synthetic sets with known poses, box 64 at 3 Å, 4 defocus groups, a
small asymmetric test particle. **pref** = 80 % of 6,000 particles within 12° of one view, the rest uniform
(RebalanceViews' test set); **cone** = views only within 60° of +-z, a true missing cone of half-angle 30° about
z in Fourier space. Every number is against the truth: FSC (0.5 crossing; mean over 20-8 Å), real-space cc and
least-squares NMSE in a sphere, and the directional FSC to the truth ("thin cones" = cones within 30° of z, the
thin / missing directions). "Reported" = what the job reports from its own half maps.

    python scripts/preferred_orientation_eval.py recon ROOT pref        # fixed poses: all / RebalanceViews / random,
                                                                        # reweight, POCS, anisotropic sharpening
    python scripts/preferred_orientation_eval.py refine ROOT pref base: rb:rebalance=0.5 at:anti_trap=1

No real preferred-orientation set was run.

## Thinning and reweighting at fixed poses (pref, true poses)

| arm | particles | mean 20-8 Å | cc | NMSE | thin cones / rest | cFAR (reported) |
|---|---|---|---|---|---|---|
| all | 6,000 | 0.523 | 0.958 | 0.082 | 0.779 / 0.801 | 0.600 |
| Reconstruct reweight, gamma 0.5 | 6,000 | 0.514 | 0.951 | 0.097 | 0.776 / 0.793 | 0.591 |
| Reconstruct reweight, gamma 1 | 6,000 | 0.508 | 0.947 | 0.104 | 0.776 / 0.788 | 0.585 |
| RebalanceViews p85 | 1,179 | 0.495 | 0.938 | 0.121 | 0.773 / 0.776 | not measured |
| RebalanceViews p60 | 1,028 | 0.485 | 0.930 | 0.136 | 0.765 / 0.768 | not measured |
| random, same size | 1,179 / 1,028 | 0.400 / 0.371 | 0.872 / 0.860 | 0.24 / 0.26 | 0.674 / 0.716, 0.669 / 0.696 | not measured |

Data: [rebalanceviews-044.json](../records/data/rebalanceviews-044.json) (one RTX 4500 Ada).

The table uses cFAR as cryoSPARC defines it (r^2-weighted area to each cone's 0.143 crossing,
`diagnostics.cfar_of`), and images without the 3D loader's box-edge window, which the loader leaves out when the box
is under 1.8 x the particle (here 192 / 140 Å = 1.37 x). With the window every map was closer to the truth: cc 0.968 / 0.963 / 0.960 / 0.953 / 0.947 / 0.899 / 0.889 in the
order above, mean 20-8 Å 0.535 for all particles. These images are simulated in the box itself, so the CTF's
delocalised signal wraps round instead of leaving the box: the window then only removes noise from the corners, and at
11 Å that gain is all there is (the measurements behind the 1.8 x rule are at 4 Å on real images and on images
projected in a larger box and cropped). With the unweighted area to Nyquist as cFAR, the column reads
0.757 / 0.756 / 0.759 / 0.829 / 0.817 / 0.715, 0.701.

- **Reweighting** (Reconstruct `reweight`, `rebalance.orientation_weights`): each particle weighted by (median view
  density / its view's density) ^ gamma in the back-projection, numerator and CTF^2 denominator alike, mean 1. At
  fixed poses the unweighted sum is the least-squares estimate, so weights below 1 in the crowded views throw away
  measured signal and a thin direction gains nothing (its voxels see the same few images, each scaled alike in
  numerator and denominator). Worse at every gamma; the reported cFAR fell a little (0.600 -> 0.591 / 0.585). On the cone set (where thinning cannot help) it
  was within noise: cc 0.943 -> 0.943 / 0.943, mean 0.566 -> 0.564 / 0.561.
- **RebalanceViews** loses to all particles, but at its size it is far better than a random subset (cc 0.938 vs
  0.872). Against the truth its directional FSC is the most even (thin cones / rest 0.996 vs 0.973 for all
  particles) because the good directions lose particles (0.776 vs 0.801), not because the thin ones gain (0.773 vs
  0.779). The reported cFAR does not show this on this set: all particles 0.600, the rebalanced and the random maps none
  ("not measured": the FSC of more than half of their cones is too noisy; with a cFAR from every cone,
  as the directional FSC gave it when the 12-seed numbers below were measured, 0.588 against 0.502 / 0.516 and
  0.379 / 0.220). At box 64
  and ~11 Å a 20° cone's FSC is a noisy number and cFAR is set by the extreme cones' crossings: isotropic half maps
  at these shells read ~0.45 (`diagnostics.isotropic_null`). Over 12 noise seeds of a set of the same kind (p60)
  the rebalanced map's cFAR was the higher of the two in 7 (mean 0.51 vs 0.49; with the window 9, 0.52 vs 0.48) and
  above a random subset of its size in 11 (12; mean 0.33); against the truth the rebalanced map's cones were the most
  even in all 12 (lowest / highest cone of the 20-8 Å band-mean FSC 0.84 vs 0.74 for all particles, 0.56 random). An
  unweighted cFAR (sum of the curve to Nyquist) ranked rebalanced above all in 10 of 12: it sums the mid-band FSC,
  which the crowded directions raise.
- The density behind reweighting and the anti_trap prior counts every particle at all 2 |G| of its equivalent
  directions (`rebalance._view_density`), so density near the edge of an asymmetric unit does not read low: uniform
  poses get weights within 0.85-1.15 in C1, C4 and D2.
- `_view_weights` (`AbinitioParams.rebalance`) is the cap described above, not a power.

## In refinement (Refine3D from the truth map alone, 30 Å, global search)

| set | arm | share > 10° off (dominant views / rest) | median error | mean 20-8 Å | cc | cFAR (reported) |
|---|---|---|---|---|---|---|
| pref, noise 2 | plain | 0.00 % | 1.25° | 0.530 | 0.965 | |
| pref, noise 2 | anti_trap 0.5 / 1 / 2 | 0.02-0.05 % | 2.66° | 0.504 / 0.502 / 0.500 | 0.957 | |
| pref, noise 2 | rebalance 0.5 / 1 | | | 0.522 / 0.515 | 0.963 / 0.960 | |
| pref 12k, noise 5 | plain | 0.22 % (0.25 / 0.12) | 2.56° | 0.441 | 0.912 | 0.778 |
| pref 12k, noise 5 | anti_trap 0.5 | 6.0 % (7.1 / 1.3) | 4.62° | 0.394 | 0.902 | |
| pref 12k, noise 5 | anti_trap 1 | 9.7 % (11.4 / 2.7) | 4.78° | 0.384 | 0.899 | |
| pref 12k, noise 5 | rebalance 0.5 | | | | 0.898 | 0.818 |
| pref 12k, noise 5, cryoSPARC's cFAR, no window | plain | 0.28 % (0.30 / 0.21) | 2.61° | 0.429 | 0.889 | 0.307 |
| pref 12k, noise 5, cryoSPARC's cFAR, no window | rebalance 0.5 | 0.29 % (0.31 / 0.21) | 2.27° | 0.426 | 0.871 | 0.508 |

The rows above the last two were measured with the box-edge window and an unweighted cFAR (area to Nyquist); the last
two without the window (this box is 1.37 x the particle) and with cryoSPARC's cFAR. The conclusion holds under both:
the reported cFAR rose (0.778 to 0.818 with the unweighted cFAR, 0.31 to 0.51 with cryoSPARC's) while the map against
the truth got worse (cc 0.912 to 0.898, 0.889 to 0.871).

- **anti_trap** (`rebalance.OrientationPrior`): alpha x log(median density / density) of the current poses' views
  added to every pose score (global search, rescue, local search), annealed to 0.2 x over the iterations. The true
  distribution IS preferred, so it pushes particles away from their true views - in both groups, the sparse views
  it meant to protect included. It is built from the same particles' current poses (both halves), and the 3D scores
  are half the log-likelihood, so the prior acts at twice alpha.
- **rebalance** in Refine3D = the reweighting above inside each reconstruction: the reported cFAR rose while the map
  against the truth fell.

## POCS missing-cone fill (Sharpen `pocs`)

Alternating projections onto the solvent mask, positivity inside it, the user's point group and the measured Fourier
data outside the cone, on each half map; Sharpen then computes its FSC, resolution and cFAR on the filled halves.

The cone is found from the halves' directional FSC (`rebalance.missing_cone`): each cone scored by its mean FSC over
the band k143 / 2 - k143, the worse half of the scores' range = the cone's directions, axis = their principal
direction, half-angle = `pocs_cone_angle` or the 90th percentile of their angles (`pocs_cone_angle` 0). It refuses
when no direction is clearly worse or the worse ones are not one cone (90 % within 45°): on the cone set it finds
(0.02, 0.05, 1.00) at 25°; on pref, which has no missing cone, it refuses.

| set | arm | FSC 0.5 to truth | mean 20-8 Å | cc | thin cones | half maps' FSC 0.143 crossing |
|---|---|---|---|---|---|---|
| cone | half maps as they are | 10.57 Å | 0.566 | 0.943 | 0.550 | 10.29 Å |
| cone | POCS 50 iterations, cone found (25°) | 10.93 Å | 0.543 | 0.940 | 0.544 | **8.14 Å** |
| cone | POCS 200 iterations, cone found | 11.23 Å | 0.529 | 0.937 | 0.543 | **6.45 Å** |
| cone | POCS 50 iterations, 35° (the default angle) | 11.56 Å | 0.501 | 0.940 | 0.482 | **8.78 Å** |
| pref | - | refused: no single missing cone | | | | |

- The map gets worse against the truth, the thin cones included, while the half maps' corrected masked FSC crosses
  0.143 at a resolution finer by 1.5-4 Å (interpolated crossings; images without the box-edge window, as in the
  table of the pref set): the two halves share the mask, the positivity and the symmetry, so what those constraints put into the
  unmeasured region correlates between them by construction. That number is not a gold-standard resolution: a job
  run with `pocs` says so in its warnings and in its FSC card ("Half-set separation not assessed", with the reason).
- Positivity does not hold for reconstructed maps: in a T20S Refine3D half map 56 % of the voxels inside its
  mask are negative, carrying 12 % of the power (CTF-corrected maps with an unknown F000).
- With symmetry the cone is found the same way; the C2 step turns the map about voxel n // 2 (`rebalance.rot180_z`).

## Anisotropic sharpening (Sharpen `anisotropic`, Refine3D `anisotropic_sharpen`)

A per-voxel low-pass at the nearest directional-FSC cone's resolution (a hard nearest-cone assignment), weighted by
that cone's FSC, instead of the global FSC weighting and cut-off. Neutral to worse against the truth, and worse the
stronger the sharpening: pref NMSE 0.0116 -> 0.0124 at B -100, 0.0166 -> 0.0186 at B -300 (rebalanceviews-044; cone set 0.0853 ->
0.0856, 0.0891 -> 0.0902), with 0.1-0.3 % of the map's power let through past the reported resolution (0 for the
plain filter). Sharpen's default is the plain global sharpening.

## Measuring a preferred-orientation fix

Judge by the map against something independent - the truth on a synthetic set, a deposited model (map-model FSC) or
a map from tilted data - never by the half maps' own directional FSC or cFAR after the change: thinning and weighting
raise cFAR by lowering the good directions, and any constraint shared by both halves correlates them where nothing
was measured.
