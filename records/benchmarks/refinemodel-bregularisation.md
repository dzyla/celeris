# RefineModel: regularising the B per atom

Follows `refinemodel-servalcat-gap.md`. Same protocol (refined against half map 1 from the same starts, free FSC = Phenix mtriage masked FSC
against half map 2, molprobity), RefineModel with its weight trials, `adp_atom` 30 as the paired control (`base`, re-run on this code).
Cases: the 16 half-map cases of that record (2.6 - 3.6 A) and ten lower-resolution public half-map cases (3.4 - 4.5 A, anonymous IDs
L1 - L10; the set of an earlier held-out run, starts from AlphaFold DB). Medians of paired differences to `base`, 95 % interval from 5,000
bootstrap resamples of the cases; "up / down" counts differences beyond +-0.003. Run on a shared GPU cluster (the run times
are not comparable between arms). dev = median over atoms of |log(B atom / B residue mean)|.

## Options (all off by default; `refine_adp(opts=)`, RefineModel settings)

| setting | what it does |
|---|---|
| `adp_neighbour` w | pulls the log B of bonded and spatial neighbours (< 5 A, weight exp(-(d / 2.5 A)^2), main chain with main chain and side chain with side chain) together: w x weighted mean squared difference |
| `adp_group` n, `adp_group_pen` | one B per n consecutive residues of a chain, each residue deviating from it (penalty) |
| `adp_slope` s | penalty `adp_atom` x (resolution / 3 A)^s |
| `adp_dev_fold` f | an atom's B within a factor f of its residue's (tanh cap on the log deviation) |

The summary carries `b_spread` (atom deviation median / 95th percentile, B range inside residues, residues with a range above 3).

## Free FSC (half 2), difference to `base` (`adp_atom` 30)

| arm | n | 16 cases (2.6 - 3.6 A) | low resolution (3.4 - 4.5 A) |
|---|---|---|---|
| `adp_neighbour` 30 | 16 / 10 | +0.0000 [-0.0027, +0.0013]; up 0 / down 3 | -0.0028 [-0.0105, +0.0010]; up 2 / down 5 |
| `adp_neighbour` 100 | 14 / 10 | -0.0048 [-0.0093, -0.0027]; 0 / 9 | -0.0182 [-0.0379, -0.0057]; 1 / 8 |
| `adp_atom` 100 | - / 10 | not run | -0.0082 [-0.0221, -0.0002]; 2 / 6 |
| `adp_atom` 10 | - / 10 | not run | -0.0007 [-0.0054, +0.0044]; 3 / 3 |
| `adp_atom` 0 (B per residue) | - / 10 | (earlier record: -0.028) | -0.0599 [-0.0899, -0.0368]; 0 / 10 |
| `adp_slope` 2 | - / 10 | not run | -0.0036 [-0.0095, +0.0014]; 1 / 6 |
| `adp_group` 15 (penalty 30) | - / 9 | not run | +0.0036 [-0.0070, +0.0140]; 5 / 2 |
| `adp_dev_fold` 2 | - / 10 | 1 case so far | -0.0117 [-0.0242, -0.0027]; 0 / 8 |

`adp_neighbour` 30 over all 26 cases: median -0.0010 [-0.0030, +0.0010].
`dev_fold` 2 on the 16 cases, `adp_neighbour` 30 + `dev_fold` 3 and `adp_group` on the 16 cases were not finished at the time of writing.

## B values, work - free, warnings (medians; control in brackets)

| arm | dev, 16 | dev, low res | work - free, 16 | work - free, low res | overfitting warnings, 16 | low res |
|---|---|---|---|---|---|---|
| `base` | 0.361 | 0.283 | 0.046 | 0.104 | 2 of 16 | 6 of 10 |
| `adp_neighbour` 30 | 0.244 | 0.231 | 0.037 | 0.081 | 0 of 16 | 4 of 10 |
| `adp_neighbour` 100 | 0.202 | 0.199 | 0.026 | 0.062 | 0 | 3 |
| `adp_atom` 100 | - | 0.153 | - | 0.084 | - | 5 |
| `adp_slope` 2 | - | 0.205 | - | 0.097 | - | 6 |

Residues whose B range inside the residue exceeds a factor 3 (sum over the cases): 722 against 1127 (`adp_neighbour` 30, 16 cases).
Geometry (bonds, angles, Ramachandran outliers, clashscore) and Q-score are unchanged within noise in every arm (dQ median |<= 0.0014|).

## Readings

- Every regularisation that tightens the B (neighbour 100, atom 100, slope, residue B) lowers the free FSC; the free FSC rewards the B freedom,
  and the work - free gap is not a measure of harm: at low resolution `base` has the largest gap (0.104) and a higher free FSC than the
  tighter arms. The gap warning fires on 6 of the 10 low-resolution cases for a model whose free FSC is the best of the arms.
- `adp_neighbour` 30 keeps the free FSC on the 16 cases (+0.0000, interval -0.0027 .. +0.0013), makes the B values saner (dev 0.36 -> 0.24,
  fewer residues with a B range above 3 by 36 %) and removes the two gap warnings there. At low resolution it is -0.0028 (interval includes 0,
  5 cases lower, 2 higher): not a clear gain, and not shown free of a loss. It is therefore not made the default; it stays available and off.
- Group B (n = 15, penalty 30): no gain beyond noise at 3.4 - 4.5 A (+0.0036 [-0.0070, +0.0140]); stays off.
- `adp_atom` 10 equals 30 in free FSC at low resolution but with looser B (dev 0.35, 95th percentile 1.8); 30 stays the default, no resolution slope.
- TLS: not tested. No map of the case sets is better than 2.5 A (best 2.6 A), the condition set for the exploratory arm.
- Warning wording: the work - free message no longer says "overfitting"; it says the model fits the work half better than the free half and
  points to FSC_free for comparing refinements.
