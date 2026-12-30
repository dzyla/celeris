# RefineModel: geometry against free-half FSC, and rotamer recovery

Data: `records/data/refinemodel-geometry-pareto.json` (case IDs E01 - E19 as in `refinemodel-servalcat-gap.md`). Scripts:
`scripts/geometry_pareto.py`, `scripts/rotamer_recovery.py`, `scripts/heldout_pairs.py`. Scorer: Phenix 2.1-6048 (molprobity, mtriage on both
half maps); refinement against half map 1, free FSC on half map 2; B per atom (`adp_atom` 30) in every arm.

## Geometry, 16 half-map cases (medians; paired differences to the first row in brackets, 95 % bootstrap of the median)

| angle limit / Rama weight | free FSC | bonds A | angles deg | Rama out % | Rama Z | rot out % | clash | MolProbity |
|---|---|---|---|---|---|---|---|---|
| 0.8 / 4 | 0.651 | 0.0047 | 0.85 | 0.065 | -0.28 | 1.3 | 3.1 | 1.19 |
| 0.7 / 4 (defaults) | 0.649 (-0.0011, -0.0021 to -0.0007) | 0.0038 | 0.80 | 0.065 | +0.08 | 0.9 | 2.9 | 1.11 |
| 0.7 / 8 | 0.642 (-0.0029, -0.0053 to -0.0022; -0.0011 vs 0.7 / 4) | 0.0038 | 0.79 | 0 | +2.0 | 0.9 | 2.8 | 1.07 |
| 0.7 / 16 | 0.649 (-0.0053, -0.0099 to -0.0040) | 0.0037 | 0.79 | 0 | +3.7 | 0.8 | 2.6 | 1.04 |
| 0.6 / 4 | 0.648 (-0.0052, -0.0079 to -0.0042) | 0.0033 | 0.73 | 0.055 | +1.0 | 0.5 | 2.4 | 1.02 |
| 0.6 / 8 | 0.646 (-0.0077 vs 0.7 / 4) | 0.0033 | 0.71 | 0 | +2.5 | 0.5 | 2.5 | 1.06 |
| 0.5 / 4 | 0.644 (-0.0112, -0.0154 to -0.0085) | 0.0030 | 0.67 | 0.025 | +1.4 | 0.4 | 2.3 | 1.01 |

phenix.real_space_refine on these starts (`e4-matched-geometry-rc2.md`): free FSC 0.53, bonds 0.0037, angles 0.83, Rama out 0, Rama Z +0.43, clash 9.9, MolProbity 1.9.
No effect: bond limit 0.006 / 0.005 A on top of the angle limit; `restraint_sigma_scale` 0.7 (bonds 0.0046, Rama Z -0.66, free FSC -0.0016).
Rotamer search also at the 1.4 d level on these (real, not turned) starts: free FSC -0.0002 (-0.0008 to +0.0002), geometry unchanged.

## Held-out pairs, set A (half 1, AlphaFold DB start), 23 pairs scored when this was written (0.7 / 8 against 0.8 / 4)

Free FSC -0.0013 (-0.0029 to +0.0008); free CC_mask -0.0025 (-0.0031 to -0.0018); free Q -0.0053 (-0.0065 to -0.0027, lower in 12 of 23);
bonds 0.0048 -> 0.0039 A; angles 0.86 -> 0.78 deg; Rama out 0.105 -> 0 %; Rama Z +2.6 (lower never); rotamer outliers -0.32 %; MolProbity -0.11.
Against Phenix's recorded runs: free FSC +0.099, free Q +0.034, clash -6.9, MolProbity -0.58, bonds / angles within the interval of equal.
Set B and the remaining set A pairs were still running; not in this record.

Rama Z per model in these 23 pairs: 0.8 / 4 median +0.15, none above 2; 0.7 / 8 median +2.43, 17 above 2 and 6 above 3 (validation
programs flag such values: the backbone is more regular than in high-resolution structures).

Held-out check of the chosen defaults (the same 23 pairs, 0.7 / 4, scored as above), medians, and paired difference with
0.8 / 4 [95 % bootstrap interval]: Rama Z +0.73 (+0.60 [+0.24, +0.87]; 1 of 23 above 2, none above 3); free FSC 0.5936
(-0.0006 [-0.0018, +0.0014]); free CC_mask 0.7991 (-0.0017 [-0.0024, -0.0013]); free Q 0.377 (-0.004 [-0.005, -0.001]);
bonds 0.0040 A, angles 0.78 deg (-0.0005, -0.08); MolProbity score 1.20 (-0.10 [-0.16, -0.04]); Ramachandran outliers
0.12 % (0.00). Against 0.7 / 8: Rama Z -1.75 [-1.84, -1.60], free FSC +0.0006 [0.0000, +0.0012], free Q +0.001.

Choice of the defaults: 0.7 / 4, on the 16 cases above. Weight 8 bought 0.065 % fewer outliers for a Rama Z of +2.0 and a lower free FSC.

## Rotamer recovery (side chains turned 120 deg about chi1; deposited model refined against half map 1; 16 cases, 526 turned, 5,617 controls = favoured side chains of Q >= 0.6 not turned; within 30 deg of the deposited chi counts)

| search | turned restored | controls kept |
|---|---|---|
| previous | 31.6 % | 96.0 % |
| also at the 1.4 d level (new default) | 43.7 % | 95.7 % |
| same, margin 0.1 | 49.4 % | 94.9 % |

Eight cases only: margin 0 35.6 / 93.5; top_k 4 36.4 / 93.8; two passes (margin 0) 41.8 / 92.6; search at the 2 d level 40.0; both levels no better;
clash weight 1.5 / 6, overlap 0.5 / 1.0 no gain (42.5 - 43.3 vs 44.4). On 7 cases against phenix.real_space_refine from the same starts: previous 30.2 %, new 45.0 %, margin 0.1 48.1 %, Phenix 53.5 % (controls 94.8 / 94.8 / 94.5 / 93.1 %).
Losses of the previous search: 129 of 526 stayed turned, 231 moved to another rotamer; new: 107 and 189.
