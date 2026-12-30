# Structor at low resolution: retrained arms against the shipped weights

Question: does adding low-resolution training data, blurred high-resolution crops, a resolution input or a wider
detector make Structor build more of the deposited model at 4-8 A than the shipped weights, beyond what a
retraining of the shipped recipe gives by itself?

Answer: no arm is better than the shipped weights, so the shipped weights stay. The retraining of the shipped recipe
(arm A0) lies 0.04 below the shipped weights in recall at 5-8 A, and two independent retrainings agree with that
(-0.039 and -0.043). The best arm (B2: blurred high-resolution crops, plus more of the shipped training maps for the
detector) lies within the noise of the shipped weights on the sealed test (-0.002, interval -0.025 to +0.025), about
0.04 above its own control.

## Protocol

- Data: public EMDB maps with a fitted PDB model only. Shipped lists: 650 train, 25 validation, 40 test maps, plus
  2,315 `train_ext` maps. Low-resolution pool: 2,160 single-particle maps at 4.4-8 A; after the rules (release before
  2024, 250 MB, one cluster limit) 543 train, 14 validation (`val_sealed.json`) and 30 sealed test maps (10 per
  resolution bin); 438 train maps remain after the map-model correlation filter (>= 0.5). No map of the sealed
  test shares an EMDB entry, a PDB entry or a 30 % sequence cluster with any training list.
- Arms (one GPU each; the same recipe as the shipped weights: detector 60k iterations, fine-tune 10k, graph network
  40k steps): A0 retrain on the shipped lists; A + low-resolution lists (share 0.25); A50 share 0.5; B = A + 50 % of
  high-resolution crops blurred to 4.5-8 A with noise; B2 = B + every second shipped `train_ext` map for the
  detector; BR = B + resolution as an input (FiLM); C = detector widths doubled; A0s1 / A0s2 = A0 again with
  different seeds and a moving average (EMA 0.9995); FT / FT0 = fine-tune of the shipped detector with / without
  the low-resolution lists. Low-resolution train maps were split 2:1 into detector maps and maps seen only by the
  graph network.
- Scoring: trace level (the detector, the arm's graph network, the shipped linker), not the released builder.
  Recall = share of deposited C-alpha atoms with a built one within 3 A. Resolution bands from the map's reported
  resolution (no local resolution). Failed maps count as zero (none failed). Paired bootstrap, 2,000 draws, 95 %
  intervals over maps.
- Choice of the arm to carry forward: by the 14 validation maps; the sealed test is read for that arm and the
  controls only.

## Deviations and facts to know

- Arms read on the sealed test: 13 runs (shipped; shipped with test-time augmentation; A0; A; A50; B; FT0; FT;
  A0s2; A0s2 EMA; B2; BR; C). Test-time augmentation was dropped (lower recall).
- A0s1 and A0s2 are independent reruns; their seeds were not applied to the network start (fixed afterwards), so they
  are not reproducible. A0s1's graph network was stopped twice by the card's memory on one validation map with
  950,000 candidates and was rerun with that map scored on one fixed crop; its results are not part of this table.
- Fine-tune arms ran 10k iterations (4k planned) and use the shipped graph network.
- Hardware differed between arms (RTX A5000, RTX 4500 Ada); one torch build (2.14.1, cu130).
- The shipped weights' own training run is not reproduced by the recipe: same lists, same settings, only the draw
  differs. The 0.04 gap is therefore a property of the training run, not of the data.
- Not run: the check below 3.5 A on the 40 shipped test and 25 shipped validation maps (needed only for a candidate);
  trace -> RefineModel -> second trace.

## Results: sealed test, 30 maps, recall within 3 A, difference to the shipped weights (paired 95 %)

| arm | 4-5 A | 5-6 A | > 6 A | 5-8 A pooled |
|---|---|---|---|---|
| shipped (absolute) | 0.290 | 0.323 | 0.158 | 0.198 |
| A0 | -0.014 [-0.031, +0.007] | -0.048 [-0.075, -0.030] | -0.036 [-0.052, -0.020] | -0.039 [-0.051, -0.027] |
| A0s2 | -0.032 [-0.056, -0.015] | -0.040 [-0.069, -0.014] | -0.043 [-0.061, -0.020] | -0.043 [-0.057, -0.025] |
| A0s2 EMA | -0.028 [-0.060, 0.000] | -0.033 [-0.062, -0.006] | -0.030 [-0.045, -0.010] | -0.031 [-0.044, -0.015] |
| A | -0.030 [-0.056, -0.014] | -0.050 [-0.080, -0.021] | -0.043 [-0.058, -0.024] | -0.045 [-0.057, -0.030] |
| A50 | -0.031 [-0.042, -0.021] | -0.047 [-0.077, -0.014] | -0.016 [-0.035, +0.009] | -0.024 [-0.040, -0.005] |
| B | -0.008 [-0.038, +0.019] | -0.018 [-0.038, -0.004] | -0.013 [-0.031, +0.005] | -0.014 [-0.027, -0.001] |
| B2 | -0.013 [-0.026, +0.002] | -0.014 [-0.043, +0.009] | +0.001 [-0.029, +0.039] | -0.002 [-0.025, +0.025] |
| BR | -0.028 [-0.051, -0.003] | -0.052 [-0.086, -0.026] | -0.040 [-0.056, -0.026] | -0.043 [-0.056, -0.031] |
| shipped + test-time augmentation | | | | -0.022 [-0.032, -0.011] |
| FT0 (shipped detector, shipped lists) | | | | -0.008 [-0.014, -0.002] |
| FT (+ low-resolution lists) | | | | -0.022 [-0.030, -0.015] |
| C (wide detector) | see below | | | |

Sequence coverage (right residue type) is below 0.005 in every arm at these resolutions.

## Reading

- Noise floor: A0, A0s2 and A (low-resolution lists added) differ by 0.006 or less from each other at 5-8 A; the
  retrained recipe lies 0.04 below the shipped weights. Averaging the weights over training (EMA) adds about 0.012.
- Real low-resolution maps (A, A50) add nothing measurable at share 0.25 and a little (+0.015 over A0, interval
  +0.001 to +0.033) at share 0.5. Blurring high-resolution crops (B) adds +0.025 over A0 (+0.010 to +0.041); more
  detector maps on top (B2) adds about +0.04 over A0. The resolution input (BR) does not help beyond B.
- Data, capacity or method: the curve with respect to real low-resolution maps is flat to slightly rising; the
  synthetic arms help more. Capacity (arm C) is read below. A larger model is not trained on this evidence.
- Validation (14 maps) pointed to B2 as the best arm (5-8 A pooled +0.083 over shipped, interval -0.004 to +0.160), in
  line with the sealed test ordering of the blurred arms; the sealed test places B2 at the level of the shipped
  weights.

Decision: the shipped weights stay. No candidate was prepared, `structor-w2.pt` and NOTICE are unchanged.
