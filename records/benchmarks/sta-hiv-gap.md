# Subtomogram averaging, HIV-1 CA: the gap to RELION 5 decomposed one factor at a time (2026-11-18)

Status: closed by later work. With per-particle motion over dose (Tilt alignment polishing `motion`, now on by
default), 8,997 particles read 3.302 Å interpolated in relion_postprocess with RELION's mask, RELION's job078 3.300 Å,
and the mean FSC from 1.3 times RELION's crossing to the crossing is higher (0.474 vs 0.428; docs/wiki/fsc.md, table of
the phase-randomisation-only curve). The decomposition below is kept as the
record of how the remaining differences were found.

Question: Celeris TomoRefine3D 094 (bin-1 chain, all 21,346 particles, C6) reports 3.60 Å; RELION 5's tutorial result on
the same tilt series is 3.28 Å. Which factors make the 0.1-0.3 Å? Case `case_01` = the preprint's subtomogram data set
(EMPIAR-10164, RELION 5 tutorial, 5 tilt series, 85 tilts kept at max_dose 50, bin 1 at 1.35 Å/px, box 384 crop 192).
All runs are on project copies (a GPU cluster, RTX 4500 Ada; the original projects untouched). Code: `celeris` at this
branch's base (main 282eee5b) for every new run. Record: records/data/sta-hiv-gap-2026-11-18.json. Scorer:
`scripts/tomo_gap_score.py` (new; one scoring for every arm, old and new maps alike).

Labels: HIV is the development case of every tomography default (it chose them); EMPIAR-11983 (70S in situ, Fig. 1) is
the held-out check for any default change proposed here.

## Scoring (the same for every arm)

- Half-map: corrected masked FSC (RELION PostProcess correction) in RELION's mask_fsc.mrc (776 nm^3 at > 0.5: the
  central hexamer), the map first aligned (local rigid, <= 5 deg / 15 Å) onto RELION job078's half-map average (the map
  the mask was made for; our maps sit 1.4-1.8 Å along the six-fold axis from it - gauge). The computed curve, never
  bridged (`bridge_would_fire` is recorded per arm: false for every arm here). Reported: interpolated 0.143 (Å), RELION's
  shell rule (Å, comparable with RELION's printed 3.32), mean FSC 4.5-3.5 Å. In place (no move) agrees within 0.01 Å.
- Map-model: 5L93 docked once into job 085 (FitModel, C6), each map aligned onto 085's average, FSC of the half-map
  average vs the model map in the model mask (3 Å): FSC 0.5 crossing and mean FSC 4.5-3.5 Å ("model" below).
- Rerun noise: the 094 settings rerun with this code (gap_ctl) vs 094: 3.374 / 3.369 Å, model 0.5121 / 0.5125.

Columns below: half-map 0.143 interpolated / shell / mean FSC 4.5-3.5 | model FSC 0.5 / mean 4.5-3.5.

## The starting point

| map | particles | half-map | model |
|---|--:|---|---|
| RELION job078 (Reconstruct of Select/job077 at Polish/job070, the tutorial's final map) | 9,038 | 3.282 / 3.323 / 0.5453 | 3.859 / 0.5396 |
| Celeris 094 | 21,346 | 3.369 / 3.411 / 0.4769 | 3.943 / 0.5125 |

094's own number, 3.60 Å (interpolated 3.575), is in its job mask, which is RELION's mask_align.mrc (094 aligned in it;
j094_mask.mrc is that file, 3,520 nm^3), not an automatic mask. Mask for the report alone: 3.575 -> 3.369 Å. In one
mask and one rule the gap is 3.411 vs 3.323 Å (shell), 3.369 vs 3.282 Å (interpolated), model 0.5125 vs 0.5396 (-0.027).
In mask_align for both (the same scorer, `--mask` mask_align.mrc): RELION 3.520 / 3.551 / 0.3561, 094 3.574 / 3.600 /
0.3565 - the "3.60 vs 3.28" set a wide mask against RELION's tight one; in one mask the gap is 0.05 Å (wide) or 0.09 Å
(tight), and in the wide mask the mean FSC 4.5-3.5 is equal. The model numbers move by up to 0.003 with the mask the
alignment onto the docking map is scored in (078 0.5416 / 094 0.5091 in mask_align): differences below ~0.003 are
scorer noise.

## One factor at a time

Same start as 094 unless stated (083's stacks, 072's map, 094's settings: C6, 8 iterations from 6 Å, step 0.5 -> 0.2
deg, RELION's mask_align.mrc, ref_denmod, duplicates kept). "Old" rows are earlier jobs of the same chain re-scored here
(their history is not part of the release); every number in this file is from the scorer
above.

| # | factor | arm | particles | half-map | model | vs its control |
|---|---|---|--:|---|---|---|
| 0 | rerun (current code) | gap_ctl | 21,346 | 3.374 / 3.411 / 0.4763 | 3.938 / 0.5121 | 094: 3.369 / 0.4769 / 0.5125 |
| 1 | reconstruction, pose swap | Celeris at RELION's final poses (job070 tilts, job077, box 512), no trajectories (old) | 9,038 | 3.314 / 3.323 / 0.4959 | 3.882 / 0.5262 | RELION, same: 3.318 / 0.4973 / 0.5240 |
| 1b | | the same with RELION's motion.star (old) | 9,038 | 3.275 / 3.281 / 0.5449 | 3.855 / 0.5411 | RELION job078: 3.282 / 0.5453 / 0.5396 |
| 1c | | Celeris reconstruction at 094's poses | 21,346 | 3.369 / 3.411 / 0.4769 | 3.943 / 0.5125 | = 094 (its own halves) |
| 1d | | RELION reconstruction at 094's poses (094's export + the extraction's trajectories) | 21,346 | 3.376 / 3.411 / 0.4785 | 3.947 / 0.5128 | 1c: +0.007 Å, +0.0003 |
| 2 | alignment, same start | Celeris refinement from RELION's final state, with / without RELION's motion.star (old) | 9,038 | 3.238 / 0.6277; 3.273 / 0.5850 | 3.754 / 0.5586; 3.816 / 0.5509 | RELION job078 |
| 3 | alignment mask | `mask` auto (the default) instead of mask_align | 21,346 | 3.431 / 3.456 / 0.4223 | 4.021 / 0.4804 | row 0: +0.057 Å, -0.0317 |
| 3b | | auto mask at threshold 20 sigma (experiment; default 5) | 21,346 | 3.417 / 3.456 / 0.4336 | 3.972 / 0.4894 | row 0: +0.043 Å, -0.0227 |
| 4 | duplicates (545 within 34.5 Å, 2.6 %) | removed before reconstruction, fixed poses | 20,801 | 3.373 / 3.411 / 0.4785 | 3.944 / 0.5117 | 1c: -0.0008 |
| 4b | | removed before refinement (507; current default) | 20,839 | 3.382 / 3.411 / 0.4837 | 3.960 / 0.5097 | row 0: -0.0024 |
| 5 | iterations | 4 more after row 0 (from 4 Å, step 0.2 -> 0.1 deg) | 21,346 | 3.379 / 3.411 / 0.4828 | 3.937 / 0.5109 | row 0: -0.0012 |
| 6 | particle set, fixed poses (094's) | matched to RELION's Select/job077 (refined centres <= 20 Å, one to one) | 8,682 | 3.386 / 3.411 / 0.5263 | 3.865 / 0.5323 | 1c: +0.0198 |
| 6b | | best 8,682 by the refinement's fit (6,908 of them RELION's) | 8,682 | 3.371 / 3.411 / 0.5236 | 3.857 / 0.5342 | 1c: +0.0217 |
| 6c | | random 8,682 | 8,682 | 3.607 / 3.651 / 0.3256 | 4.075 / 0.4292 | 1c: -0.0833 |
| 7 | one more CtfRefine + Polish + extraction round, all particles (old 113 fixed / 114 refined) | | 21,346 | 3.376 / 0.4954; 3.364 / 0.5132 | 3.921 / 0.5180; 3.915 / 0.5186 | 089 (= 094 rerun): 0.5126 |
| 8 | tilt series, on RELION's particles and poses (old) | our per-tilt CTF in RELION's tilt series: fixed / refined | 9,038 | 3.375 / 0.4756; 3.317 / 0.5609 | 3.899 / 0.5205; 3.822 / 0.5456 | RELION's CTF: 0.5262; 0.5509 |
| 8b | | our whole tilt chain (round 5 from 089) on RELION's 8,682 (old 145) | 8,682 | 3.286 / 3.323 / 0.5706 | 3.873 / 0.5348 | RELION job078 0.5396 |
| 9 | selection + one more round (old 136: best 9,000 by fit, CtfRefine, Polish, extraction, RefineX) | | 9,000 | 3.308 / 3.323 / 0.5830 | 3.822 / 0.5410 | RELION job078: 3.282 / 0.5453 / 0.5396 |

Factors that are the same in both programs here (no arm): half sets (RELION's rlnRandomSubset carried through the chain,
tomo-split-overlap.md), symmetry (C6 imposed in both), Ewald sphere (neither corrects it), pixel size / binning (bin 1,
1.35 Å/px), dose weighting (pre-exposure, critical exposure at 300 kV in both; RELION's reconstruction at max_dose 50 and
at all tilts gave the same map, tomography.md), box (384 vs 512 extraction: 3.622 / 3.619 Å, tomography.md), B-factor /
FSC weighting (the scores are on unfiltered half maps; sharpening does not enter).

## What the gap is made of

- Reported mask: 0.21 Å of the 0.3 Å (3.575 Å in mask_align, 3.369 Å in mask_fsc for the same 094 halves). Celeris's
  own automatic mask, as TomoReconstructParticle draws it at 094's poses, reads 3.759 Å for the same halves.
- Reconstruction: none. At RELION's poses Celeris's reconstruction equals RELION's (rows 1, 1b: half-map within
  0.007 Å, model +0.002 / +0.0015); and RELION's relion_tomo_reconstruct_particle at
  094's poses (094's particles, tilt series, CTF and the extraction's image shifts as trajectories, box 384 crop 192)
  equals Celeris's 094 map (row 1d: +0.007 Å, model +0.0003). Both directions of the pose swap agree.
- Alignment: none at the same start (row 2: from RELION's final state Celeris's refinement passes RELION's map, model
  0.5509-0.5586 vs 0.5396).
- Duplicates, iterations, half sets: none (rows 4, 4b, 5: |model change| <= 0.0024, half-map within 0.013 Å).
- Particle set: the largest part of the remaining 0.087 Å / 0.027 model. At 094's own poses the 8,682 particles RELION
  kept (or the best 8,682 by fit) give the same 0.143 crossing as all 21,346, mean FSC 4.5-3.5 +0.047, model +0.020
  (74 % of the model gap); a random 8,682 lose 0.24 Å: the other 12,664 particles carry no 3.5 Å signal and add noise.
  RELION kept 42 % of the sphere picks (Class3D + Select); 094 kept all.
- Tilt-series refinement rounds: RELION ran four CtfRefine / Polish cycles after the last selection; 094 is one round
  behind. One more round on all particles (row 7) +0.006 model; on RELION's particles our tilt chain ends 0.005 below
  RELION's (row 8b; our per-tilt CTF fit costs ~0.005, row 8; RELION's per-particle trajectories +0.015 at fixed poses
  vs none, which our image warp recovers to within 0.003, tomography.md).
- Selection + one more round (row 9) closes the model gap (0.5410 vs 0.5396) and leaves 0.026 Å on the half map
  (3.308 vs 3.282; shell rule 3.323 both).

So 094's 0.087 Å (0.027 model) in one mask = particle selection (~0.020) + tilt-series refinement (~0.006 for the
round 094 lacks; on equal particles our per-tilt CTF fit leaves ~0.005 of it); the reconstruction, alignment,
duplicates, iterations and half split contribute nothing measurable. A "3.45 Å aligned in RELION's mask" is not one of
these maps: 094 was aligned in RELION's mask already; the nearest arm, alignment in the auto mask (row 3), reads 3.431 Å.

## Alignment mask: the largest factor of a default run

094 was aligned in RELION's hand-made mask_align.mrc (3,520 nm^3, z -41..63 Å about the centre: the CA layer). The
default `mask` "auto" (row 3) makes a 5,704 nm^3 mask from the map (z -105..69 Å: it takes in the layer below the CA
lattice too) and costs +0.057 Å / -0.032 model - more than the whole gap of 094 to RELION. The workflow *Picks to a
refined map* runs with the auto mask (its final map 3.504 Å / model 0.4827 in this scoring, old 157).

Threshold scan of the auto mask on the final halves (k noise sigmas above solvent; default 5): HIV 5,510 / 5,065 / 4,463
/ 2,550 / 2,064 nm^3 at k 5 / 8 / 12 / 20 / 30 (overlap with mask_align 0.85 -> 0.55, share outside it 0.46 -> 0.06):
the layer below drops out between k 12 and 20. The 70S of EMPIAR-11983 at the same thresholds: 5,651 / 4,987 / 3,782 /
1,131 / 1 nm^3 - k 20 keeps 20 % of its own mask. A fixed threshold is not portable across specimens.

## Default-change rule (stated before the EMPIAR-11983 runs) and the check

A tomography default changes only if (a) on HIV (development) at 094's start it raises the model mean FSC 4.5-3.5 by
>= 0.005 without worsening the interpolated 0.143 in mask_fsc by > 0.02 Å, and (b) on EMPIAR-11983 (held-out for the
change: 12,703 particles, job 303's stacks, 244's map, 304's settings, scored as tomography.md: VolumeTools onto
EMD-44152, ModelValidate with 7K00 as FitModel 022 placed it, mean map-model FSC in 12-8 / 8-6 / 6-5 Å) no band drops by
> 0.003 (reruns agree to 1e-4) and the interpolated 0.143 does not worsen by > 0.02 Å.

| EMPIAR-11983 arm | interpolated 0.143 (job mask) | map-model 12-8 / 8-6 / 6-5 | half-map 12-8 / 8-6 / 6-5 |
|---|---|---|---|
| control, this code (304's settings) | 4.576 Å | 0.5552 / 0.3519 / 0.2143 | 0.8459 / 0.5771 / 0.3700 |
| auto mask at 20 sigma | 4.105 Å (its own, tighter mask: not comparable) | 0.5348 / 0.3277 / 0.1966 | 0.8332 / 0.5490 / 0.3417 |

Candidate tested: the auto alignment mask at 20 sigma (k_sigma 5 -> 20; the HIV scan's value - fitted on the
development case). HIV (a): +0.009 model over the default auto mask (row 3b vs 3), but still 0.023 below RELION's mask
and 0.014 Å finer only - it fails (a) against the hand mask and passes it only against the default. (b) fails: on
EMPIAR-11983 every map-model band drops (-0.020 / -0.024 / -0.018) while the job's own 0.143 reads 0.47 Å finer (the
tighter mask, not the map). Not adopted; `mask` stays "auto" with k_sigma 5.

## Most likely reason, and what would close it

On the same data, the 0.09 Å / 0.027 model gap of 094 to RELION's 3.28 Å is the particle set and one tilt-refinement
round, not the refinement or the reconstruction; with a selection by fit and one more round Celeris reaches RELION's
map-model FSC (0.5410 vs 0.5396) and 3.31 vs 3.28 Å. For a default run the alignment mask matters more (0.03 model): a
hand-made mask on the ordered layer (MaskCreate from the map, as RELION's tutorial does) is worth more than any setting
measured here. A selection rule was not proposed as a default (HIV alone measures it: its sphere picks over-sample the
lattice, tomography.md); the one automatic-mask rule tested failed the held-out check. No default is changed.

## relion_postprocess on the final half maps (2026-12-04; data file records/data/sta-hiv-relion-postprocess.json)

The comparison quoted in the Status line, as a data file. relion_postprocess 5.0.1 (commit f6d3ad), `--mask` the
tutorial's FSC mask (mask_fsc, the mask of its PostProcess job079), `--angpix 1.35 --auto_bfac --autob_lowres 10`, no
ad hoc B-factor, no MTF, half maps in place as written; the FSC curves (corrected, masked, unmasked,
phase-randomised) are in the file. Interpolated = linear 0.143 crossing between shells of the corrected curve; band =
mean corrected FSC from 1.3 times that crossing to the crossing (4.29-3.30 Å).

| half maps | particles | final resolution (shell rule) | interpolated 0.143 | band mean | B-factor used | randomised from |
|---|---|---|---|---|---|---|
| RELION job078 (tutorial final: Select job077 at Polish job070) | 9,038 | 3.323 Å | 3.300 Å | 0.428 | -82.7 Å² | 7.01 Å |
| Celeris TomoRefine3D 139 (round 5, per-particle motion) | 8,997 | 3.323 Å | 3.302 Å | 0.474 | -69.2 Å² | 7.20 Å |

The tutorial's own PostProcess job079 output (RELION 5.0-beta-2, commit a0b145) reads the same 3.323 Å, B-factor
-82.7 Å². 139's half maps after a local rigid fit onto job078 (1.71 Å along the six-fold axis, 0.3 deg) read
3.323 / 3.299 Å. Celeris' own FSC on the same pairs and mask: job078 3.323 / 3.284 Å with the leakage correction off,
3.323 / 3.311 Å with it; 139 3.323 / 3.300 Å and 3.323 / 3.313 Å. Job 139 in its own job mask (RELION's alignment
mask, Celeris FSC): 3.50 Å (3.476 interpolated), 152,187 images. Fields: `d['relion']` / `d['celeris']`
`['postprocess_final_resolution_a']`, `['fsc0143_interpolated_a']`, `['fsc_band_mean']`.
