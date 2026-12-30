# RefineModel vs Servalcat on the E4 half-map cases, at the defaults and at Servalcat's geometry

Post hoc comparison: designed after the E4 results (`e4-matched-geometry-rc2.md`) had been seen and not part of the E4
pre-registration. Every case and every loss is reported. Data: `records/data/e4-servalcat-matched-geometry.json`.

## Setup

- Cases: the 16 half-map cases of E4 (case IDs as in `e4-matched-geometry*.json`), the archived E4 starts (13 AlphaFold
  DB starts, 3 perturbed deposited models), refined against half map 1 and scored against half map 2.
- Celeris (the code of the run's date; the data file records no commit): RefineModel with `use_half` 1, `build_side_chains` false, `validate` false
  (as in E4). Defaults: its own weight search. Weight scan: map weight fixed at every blur level, 30, 45, 65, 95, 140, 210.
- Servalcat 0.4.142, CCP4 7.1 monomer library, two threads per case:
  `servalcat refine_spa_norefmac --map <half map 1> --model <start> -d <d> --monlib <monomers> -o model`, ten cycles
  (default). Half map 1 only, as for the other programs: Servalcat's mode that uses both half maps was not tested.
  Weight scan: `--weight w --no_weight_adjust`, w = 0.00001, 0.002, 0.02, 0.06, 0.2, 0.45, 0.8.
- Scoring as in E4 (Phenix 2.1-6048): free FSC = `phenix.mtriage` masked model-map FSC against half map 2, mean over
  1/(2d) - 1/d; work FSC the same against half map 1; CC_mask (`phenix.map_correlations`) and cctbx Q against half map 2;
  `phenix.molprobity` geometry.
- Matching rule as in E4, one-sided: a model is within a reference geometry when bonds <= reference + 0.001 A, angles <=
  + 0.10 deg, Ramachandran outliers <= + 0.10 points and clashscore <= the reference's; the largest tested weight within it
  is taken, chosen on geometry only.
- Statistic: median of paired differences (Celeris - Servalcat), 95 % percentile bootstrap over cases (10,000
  resamples, seed 20261130); per case +-0.005 band.
- Hardware: Celeris on cluster GPUs, Servalcat and the scorers on cluster CPU nodes (AMD EPYC 9174F); times not
  compared.

## Comparisons

| comparison | what is compared | cases |
|---|---|---|
| defaults | both programs as shipped | 16 |
| at Servalcat's geometry | Celeris at the largest weight within Servalcat's default geometry vs Servalcat at its defaults | 16 of 16 matched |
| at Celeris's geometry | Servalcat at the largest weight within Celeris's default geometry | 0 of 16: all 112 Servalcat runs exceeded the angle limit, also at w = 0.00001, by 0.08 - 0.43 deg (median 0.125) |

## Results (medians over cases; difference = median paired Celeris - Servalcat, 95 % interval; Celeris higher / lower)

| measure | defaults: Celeris / Servalcat | difference | H / L | at Servalcat's geometry: Celeris / Servalcat | difference | H / L |
|---|---|---|---|---|---|---|
| free FSC (half 2) | 0.621 / 0.630 | -0.030 (-0.039 to -0.023) | 3 / 13 | 0.626 / 0.630 | -0.026 (-0.032 to -0.016) | 3 / 13 |
| FSC work - free | 0.022 / 0.059 | -0.031 (-0.038 to -0.026) | 0 / 16 | 0.034 / 0.059 | -0.025 (-0.029 to -0.017) | 0 / 16 |
| CC_mask (half 2) | 0.750 / 0.733 | -0.014 (-0.021 to +0.017) | 6 / 10 | 0.755 / 0.733 | -0.001 (-0.016 to +0.019) | 8 / 8 |
| Q (half 2) | 0.499 / 0.493 | -0.010 (-0.014 to +0.001) | 5 / 11 | 0.513 / 0.493 | -0.001 (-0.003 to +0.011) | 8 / 8 |
| bond rmsd (A) | 0.0047 / 0.0150 | -0.0097 | 0 / 16 | 0.0113 / 0.0150 | -0.0033 | 1 / 15 |
| angle rmsd (deg) | 0.85 / 1.64 | -0.82 | 0 / 16 | 1.47 / 1.64 | -0.22 | 1 / 15 |
| Ramachandran outliers (%) | 0.05 / 2.30 | -2.27 | 0 / 16 | 0.56 / 2.30 | -1.97 | 0 / 16 |
| clashscore | 3.3 / 14.7 | -10.8 | 0 / 16 | 7.3 / 14.7 | -6.9 | 0 / 16 |
| Rama-Z (whole) | -0.27 / -5.99 | +5.31 | 16 / 0 | -2.73 / -5.99 | +2.77 | 16 / 0 |
| rotamer outliers (%) | 1.37 / 8.88 | -7.96 | 0 / 16 | 7.52 / 8.88 | -3.49 | 2 / 14 |
| MolProbity score | 1.20 / 2.99 | -1.80 | 0 / 16 | 2.32 / 2.99 | -0.85 | 0 / 16 |

Free FSC: Servalcat higher on 13 of 16 cases at both points; Celeris higher on E04, E08 and E18 (at Servalcat's
geometry +0.057, +0.138, +0.004; E18 within the +-0.005 band). Largest loss at Servalcat's geometry: E19 (-0.057).
Celeris's weights at Servalcat's geometry: 30 (2 cases), 45 (2), 65 (7), 95 (5); per-case values in the data file.

Reading: at the defaults and at Servalcat's geometry, Servalcat's models fit the free half map better (-0.030 / -0.026,
intervals below 0). Celeris's work - free gap is smaller on every case at both points; CC_mask and Q against the free
half show no difference the intervals resolve at Servalcat's geometry. At Celeris's geometry no comparison exists.

## One case, decomposition (E12, perturbed start, 3.11 A)

Servalcat's default weight in all ten cycles: 1.2465. Celeris at weight 65 (its point at Servalcat's geometry): free
FSC 0.5460, Servalcat 0.5697 (-0.0237).

| model | free FSC | work - free | CC_mask | Q |
|---|---|---|---|---|
| Celeris, weight 65 | 0.5460 | 0.0652 | 0.7101 | 0.4728 |
| Servalcat, defaults | 0.5697 | 0.1021 | 0.7049 | 0.4621 |
| Servalcat, B per atom replaced by its residue mean (coordinates fixed) | 0.5565 | 0.0908 | 0.6963 | 0.4621 |
| Servalcat, `--no_sharpen_before_mask --blur 0` | 0.5697 | 0.1021 | 0.7049 | 0.4621 |
| Servalcat, weight 0.62325 (half), all cycles | 0.5484 | 0.0816 | 0.6877 | 0.4519 |

Per-atom B variation (-0.013) and the map weight (-0.021) each account for part of the difference on this case; the
two overlap and are not additive. Celeris refines one bounded, smoothed B per residue.
