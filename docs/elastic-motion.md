# Elastic motion and the motion-compensated map (Manifold3D `model` = elastic)

> For developers: this page describes the implementation. Users find the job's description in the guides and the wiki.

The neural deformation model (`model` = deform, a neural displacement field) is not offered for new jobs, on the
strength of the comparison below; `flex.py` reads its finished jobs and the decoder format elastic exports. Code: `celeris/elastic.py`; job wiring: `celeris/manifold.py` (`elastic_outputs`);
evaluation: `scripts/elastic_eval.py`; tests: `tests/test_elastic.py`.

## What it is

Each particle's map is one canonical map $T$ deformed by a linear combination of $K$ (`latent_dim`, 1-6) smooth
displacement fields, $V_i(r) = T(r + \sum_k z_{ik} D_k(r))$, with one amplitude per field and particle. Nothing is
trained by gradient descent on the images:

1. **Fields from registered reconstructions.** Particles are grouped (k-means of Modes3D's coordinates, later of
   the amplitudes), each group is reconstructed at the consensus poses, and each group's map is registered to a
   template - the group in the middle of the motion first, the average of the registered groups later - by maximum
   a posteriori with a smoothness prior (L-BFGS through the warp, coarse to fine). The principal fields of the
   groups are the basis $D_k$.
2. **Amplitudes from the images.** Around anchor points on a grid of amplitudes, the deformed map is expanded to
   first order, so each particle's log-likelihood is a quadratic form computed in one projection pass; the MAP
   amplitude near each anchor and its Laplace evidence select the anchor. The prior sd follows by EM.
3. **The motion-compensated map.** Particles are grouped by their amplitudes (`map_bins`), each group's two half
   maps are reconstructed at the full box, and per half set the groups are registered to a template with one field
   per polynomial term of the groups' amplitudes, carried by pseudo-atoms on the density under an elastic-network
   prior (stretching costs, rigid rotation of a domain does not). Each group's half map is brought back by its
   inverse field and the groups are averaged; where the fields move less than 1-3 Å the plain reconstruction of all
   particles is kept. The groups are averaged by particle count. The two compensated halves give the FSC and share
   nothing: each half's map comes from a model fitted on that half alone (fields, template, amplitudes, groups,
   pseudo-atoms, its own mask unless one is given), which `tests/test_elastic.py` checks by changing half 2's images
   above the model band, refitting, and comparing half 1's map (identical).

Outputs: map.mrc / half1_unfil.mrc / half2_unfil.mrc / mask.mrc and fsc.json (the compensated map), consensus_map.mrc
and consensus_half1_unfil.mrc / consensus_half2_unfil.mrc (all particles reconstructed at their poses, no correction),
modeK_fNN.mrc + modeK_series.cxc (the compensated map moved along each field), model.pt (read by the volume explorer
and StatePathway as a deformation model), z_1 .. z_K per particle in the table (amplitudes in units of each field's sd; the sds in Å in the summary,
`elastic.amplitude_sd_a`), and Manifold3D's clusters.

## How it differs from the neural deformation model

`model` = deform (flex.py, finished jobs only) trained a neural network that maps a latent point to a displacement field, with per-particle
latent variables optimised jointly (an auto-decoder), and its maps are the network's output at the model's resolution.
`model` = elastic has no network and no per-particle gradient optimisation of a generator: the fields are linear in the
amplitudes and are estimated by registering reconstructions; the amplitudes are fitted per particle by a closed-form
quadratic expansion; the map is a back-projection reconstruction, motion-compensated afterwards, at the data's
resolution with gold-standard halves.

## Measured

The tables in this section were measured with half sets that were not fully independent; the numbers with
independent halves (next section), which differ by at most a few hundredths in FSC, are listed there.

Synthetic hinge (`scripts/elastic_eval.py --scene hinge`): a body and an arm of small blobs, the arm turning ±30° about
a hinge; 20,000 particles, box 128 at 2 Å/px, SNR 0.05, true poses; one RTX PRO 6000. Elastic: `latent_dim` 2, 10 Å
model, 16 groups, 3 rounds, 14 control points, 24 map groups. Deform: `latent_dim` 1, 2 modes, 15 epochs (the arm
setting that worked best for it). FSC to the truth, mean over the band, in a mask on the arm and on the rest of
the particle; motion R^2 = held-out k-NN prediction of the true angle from the latent coordinates.

| | motion R^2 | arm 20-10 Å | arm 10-6 Å | arm 6-4.5 Å | rest 10-6 Å | rest 6-4.5 Å | time |
|---|---|---|---|---|---|---|---|
| consensus (all particles at their poses) | - | 0.687 | 0.273 | 0.127 | 0.981 | 0.643 | - |
| elastic, motion-compensated map | 0.993 | 0.924 | 0.733 | 0.433 | 0.968 | 0.643 | 70 s |
| deform (its map at the mean latent point, 10 Å) | 0.935 | 0.871 | - | - | - | - | 777 s |
| reference: the 1,265 particles nearest the canonical state alone | - | 0.980 | 0.809 | 0.183 | 0.851 | 0.230 | - |

The models' maps at the mean latent point of five groups along the motion against the truth at the group's mean angle
(arm cc, 10 Å): elastic 0.961, deform 0.890.

Null test (`--deg 0`: the same particles without motion): the groups' fields came out 0.2-0.7 Å rms (noise), the
compensated map equalled the plain one (arm FSC to the truth 10-6 Å 0.986 both, rest 0.984 vs 0.986, half-map FSC
6.74 Å both): nothing is invented and the halves' FSC is not raised where nothing moves.

Synthetic arm (`--scene arm`: the hard scene's base with its arm of four 10 Å blobs swinging ±50°; 50,000 particles,
box 64 at 4 Å/px, SNR 0.05): arm FSC to the truth 20-10 Å consensus 0.778, elastic
0.913, deform 0.859; motion R^2 0.935 vs 0.870; the groups' model maps' arm cc 0.990 vs 0.976; 57 s vs 204 s.

EMPIAR-10180 (pre-catalytic spliceosome; the SF3b and helicase arms move continuously), all 139,520 particles of cryoDRGN's filtered set at the deposited RELION consensus poses (box 320 at
1.7 Å loaded at 2.21 Å/px; one RTX 4500 Ada; `latent_dim` 3, the defaults, half check off): 53 min. Corrected FSC
0.143 of the job's two halves in the deposited multi-body masks (Mask-and-Ref, resampled), mean FSC in bands, median
local resolution in each mask; "consensus" = the job's own plain reconstruction of the same particles (same poses, box,
mask):

| mask | consensus | compensated | FSC 12-8 Å | FSC 8-6 Å | FSC 6-4 Å | local res. (median) |
|---|---|---|---|---|---|---|
| whole (job's mask) | 4.53 Å | 4.49 Å | 0.908 -> 0.928 | 0.590 -> 0.639 | 0.275 -> 0.327 | 10.3 -> 9.5 Å |
| SF3b | 7.06 Å | 6.63 Å | 0.506 -> 0.609 | 0.130 -> 0.174 | 0.038 -> 0.058 | 10.3 -> 9.4 Å |
| helicase | 4.61 Å | 4.42 Å | 0.888 -> 0.921 | 0.573 -> 0.642 | 0.242 -> 0.320 | 7.8 -> 7.6 Å |
| core | 4.46 Å | 4.46 Å | 0.976 -> 0.975 | 0.844 -> 0.848 | 0.575 -> 0.584 | 4.9 -> 4.9 Å |
| foot | 4.49 Å | 4.46 Å | 0.958 -> 0.958 | 0.764 -> 0.775 | 0.425 -> 0.450 | 6.5 -> 6.5 Å |

Agreement with cryoDRGN's published z of the same 139,520 particles (first canonical correlations): elastic 0.813 /
0.723, Modes3D 4 modes 0.862 / 0.790, deform (`latent_dim` 8) 0.859 / 0.793 (the last two from separate runs on this
set).

Half of that set, 69,403 particles, same poses, box and card; `latent_dim` 3, `n_ctrl` 8, half check on.
Corrected FSC 0.143 of the job's two halves in the deposited multi-body masks (Mask-and-Ref, resampled), mean FSC in
bands, median local resolution inside each mask; "consensus" = the job's own reconstruction of all particles at their
poses (consensus_half1/2_unfil.mrc), so both sides have the same particles, poses, box and mask:

| mask | consensus | compensated | FSC 12-8 Å | FSC 8-6 Å | local res. (median) |
|---|---|---|---|---|---|
| whole (job's mask) | 4.90 Å | 4.73 Å | 0.860 -> 0.880 | 0.445 -> 0.484 | 10.8 -> 9.9 Å |
| SF3b | 8.24 Å | 7.55 Å | 0.395 -> 0.484 | 0.077 -> 0.102 | 11.0 -> 9.7 Å |
| helicase | 5.08 Å | 4.73 Å | 0.834 -> 0.869 | 0.424 -> 0.480 | 8.3 -> 7.9 Å |
| core | 4.49 Å | 4.49 Å | 0.957 -> 0.957 | 0.730 -> 0.735 | 5.5 -> 5.5 Å |
| foot | 4.57 Å | 4.57 Å | 0.930 -> 0.932 | 0.627 -> 0.641 | 7.0 -> 7.0 Å |

Half-model agreement 0.60 (per particle median 0.73). Agreement of the latent coordinates with cryoDRGN's published
z of the same particles (first canonical correlations): elastic (3 amplitudes) 0.794 / 0.679, Modes3D 4 modes 0.855 /
0.783, deform (`latent_dim` 8) 0.854 / 0.772: the elastic amplitudes describe the motion only (no composition) and
agree less with cryoDRGN's latent space. Time: elastic 18 min fit + 19 min half check + 26 min compensated map
(61 min); deform 41 min without its half check; Modes3D 8 min. The deform model has no reconstruction of its own (its
maps are its network's at 10 Å).

With the defaults (`n_ctrl` 0 = 14, anchors pruned to the prior's sphere, no half check) on the same particles:
4.73 Å overall, SF3b 7.77 Å (FSC 12-8 Å 0.482, local 9.6 Å), helicase 4.69 Å, core 4.49 Å, cryoDRGN canonical
correlations 0.810 / 0.719, 34 min. With 6 fields (`latent_dim` 6, the anchor grid then coarse: 19-33 anchors)
SF3b 7.77 Å but FSC 12-8 Å 0.453, helicase 4.85 Å, cryoDRGN 0.769 / 0.583: 3 fields are the better default.

The bins of the compensated map come from amplitudes fitted against a model made from both halves at 10 Å (the fields
at 6 Å), so the FSC of the SF3b arm at 12-8 Å may carry some of that selection; the gains at 8-6 Å and in local
resolution are beyond it.

## Independent half sets

The two compensated half maps are made independently, so that information shared between them does not raise their
FSC. What was tested is the isolation of the fits listed below, under a change of one half's data above the model band:

- each half's registration noise level, fields, template, amplitudes, groups and pseudo-atoms come from a model fitted
  on that half alone; changing only half 2's Fourier coefficients above the model band leaves half 1's map exactly
  unchanged (`tests/test_elastic.py`);
- groups are weighted by particle count only (per-shell weights from a group's own half-map FSC would favour groups
  whose halves correlate by chance);
- the template is low-passed to `filter_res_a`, as are the pseudo-atoms built from it, and `map_res_a` sets the
  loading, the map's box and the maps' low-pass;
- every fit starts from the job's state and leaves it unchanged (a half fit after a full fit equals the half fit
  alone), and a half fit receives only a mask the user chose, never a mask made from both halves;
- `highpass_a` and `per_particle_scale` act on the elastic fit, `ppca_particles` is refused, and too few groups for the
  requested fields are refused before the PCA.

The table and model file give amplitudes in units of each field's prior sd. The resolution and the FSC weighting use
the corrected FSC cut after the last shell with data, as fsc.json does. The half agreement streams its maps.

Numbers with independent halves, against those in the tables above:

| | tables above | independent halves |
|---|---|---|
| hinge, arm FSC to the truth 20-10 / 10-6 / 6-4.5 Å | 0.924 / 0.733 / 0.433 | 0.928 / 0.737 / 0.452 |
| hinge, rest of the particle 10-6 / 6-4.5 Å (plain 0.981 / 0.643) | 0.968 / 0.643 | 0.984 / 0.653 |
| null test (no motion): half-map FSC plain / compensated | 6.74 / 6.74 Å | 6.74 / 6.74 Å |
| hinge time, model / half models / map (one RTX 4500 Ada) | - | 66 / 56 / 122 s |
| beta-gal (4,604 particles, C1, map box 282 = 2.8 Å Nyquist, 24 GB card): compensated / plain, half agreement, time | - | 3.24 / 3.24 Å, 0.04 (warns: nothing moves), 626 s |
| EMPIAR-10180, 69,403 particles: SF3b / helicase / core, compensated (plain) | 7.77 (8.24) / 4.69 (5.08) / 4.49 Å | 7.77 (8.24) / 4.65 (5.08) / 4.49 (4.49) Å |
| EMPIAR-10180, 69,403: SF3b FSC 12-8 / 8-6 Å, median local resolution, compensated (plain) | 0.482 / 0.089, 9.6 Å | 0.460 / 0.095, 10.5 Å (0.399 / 0.078, 11.5 Å) |
| EMPIAR-10180, 69,403: whole map; cryoDRGN canonical correlations; time (RTX 4500 Ada, no half check) | 4.73 Å (plain 4.90); 0.810 / 0.719; 34 min | 4.73 Å (plain 4.85); 0.811 / 0.731; 49 min |

On all 139,520 particles of EMPIAR-10180 with independent half models (measured before the last two items of the list
above; one RTX 4500 Ada, 79 min), the compensated map reached 4.53 / 6.80 / 4.42 / 4.46 Å (whole / SF3b / helicase /
core; plain with the fitted contrast scales 4.53 / 7.06 / 4.53 / 4.46 Å). SF3b FSC 12-8 / 8-6 / 6-4 Å 0.601 / 0.167 /
0.061 (plain 0.508 / 0.132 / 0.041), helicase 0.918 / 0.644 / 0.346 (plain 0.889 / 0.577 / 0.255), median local
resolution SF3b / helicase 9.7 / 7.6 Å (plain 10.8 / 7.8 Å), cryoDRGN canonical correlations 0.809 / 0.736. With
independent halves the whole map's crossing is that of the plain map (4.53 Å), while its bands still rise (8-6 Å
0.595 to 0.642, 6-4 Å 0.282 to 0.332, median local resolution 10.4 to 9.7 Å); the arms keep their gains.

## Defaults and the alternatives measured

- First template = the middle group, not the mean map (mean as template: arm FSC to the truth 10-6 Å 0.38; middle
  group 0.66).
- One field per polynomial term for all groups instead of a field per group (per group 0.55, joint 0.66).
- Field carrier for the compensated map: pseudo-atoms with an elastic-network prior, spacing = the registration
  resolution (6 Å for a 10 Å model), stretch sd 0.3 (0.05: 0.68, 0.15: 0.73, 0.3: 0.73, 0.6: 0.70); the control grid
  with a smoothness prior gave 0.66 at 14 control points and 0.65 at 20.
- Registration to 0.6 x the model's resolution; groups 24 (16: same within 0.01); model resolution 6-7 Å instead of
  10 Å changed the motion R^2 from 0.993 to 0.995 and the map by < 0.01.
- Where nothing moves the plain reconstruction of all particles is kept (`still_a` 1-3 Å): an average of 24 groups'
  reconstructions, each regularised with its own particles, lost 0.02 in the body's FSC to the truth 10-6 Å.
- References on the same synthetic set: groups by the true motion with exact rotation fields reach 0.86 at 10-6 Å; the
  job's groups with exact fields 0.78; the remaining gap is the registered fields (0.74).
