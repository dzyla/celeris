# Density modification past the stated resolution: a within-half extension (experiment, not adopted)

Question: can DensityModify offer an opt-in second output map that carries modified content past the cross-validated
resolution N, with each half modified only from its own data, scored against independent models? Result: no. On the
development set, the extension loses to the validated map's own content past N on 13 of 15 entries. On a phantom with
nothing to predict past N, its calibration is optimistic. The held-out sets of record denmod-heldout were not run: the
development result already fails the adoption rule. Nothing reached `main`.

Code: commit `632d32410` (an experiment, not merged), based on `58243de72`:
- `celeris/denmod_extend.py`, not wired into any job;
- `scripts/denmod_extend_eval.py`, with the protocol in its docstring.

Data files: `records/data/denmod-extend-dev.json` and `records/data/denmod-extend-phantoms.json`. Both have anonymous
case IDs and no paths, and per-shell curves are dropped.

## Design

Constraints, fixed before any run:
1. Each half is modified only from its own data. The other half enters only as per-shell FSC curves and masks. Nothing
   is fitted or chosen by agreement between the halves.
2. The extension is a separate output labelled "extended past N A, not validated by the half maps". The validated map
   and its resolution do not change.
3. The extended shells support no resolution claim. Their agreement past N is reported only after a phase-randomised
   mask correction, and only as agreement.

Notation: N = DensityModify's cross-validated resolution (FSC_cv 0.143). For each half i:

- **Prediction.** D_e is the modification (`modify`, library histogram prior at 0.8 x the input resolution) of that
  half's input with every shell at or past edge e removed.
- **Calibration.** It uses edges at 1.6, 1.4, 1.25 and 1.12 x the input resolution, a gap of 2 shells, and only
  shells the half's input still measures (FSC >= 0.05).
  - On these shells, rho_k is the correlation of D_e with the half's own unseen terms, less a phase-randomised mask
    null, divided by sqrt(FSC_k):
    `rho_k = (L(D_e, A) - L(D_e, A_null)) / sqrt(L(D, D) f_k L(A, A))`.
  - rho is tabulated by relative distance past the edge (k / e - 1) and by shell distance (k - e), each as mean - 1 SE
    and made monotone. Past N the smaller of the two tables is used, and rho = 0 beyond the measured range.
  - The other half enters only through the per-shell FSC f_k.
  - This compares a half's prediction with the same half's withheld shells. It is not a fold or quarter-map
    comparison, and no filter is chosen by agreement between the halves.
  - The calibration assumes that predictive power at a given distance past an edge below N carries over past N.
    Phantom test (b) checks this directly.
- **Combination past N** (N to 0.8N; elsewhere the validated half): `E_i = A_i w_A + D_i w_D`. This is the Wiener
  estimate of two terms with SNRs rho^2 / (1 - rho^2) and f_A / (1 - f_A):
  - f_A is the FSC of the two input halves high-passed at N before the mask, less 2 standard errors;
  - D is rescaled to signal units by rho sqrt(P_D / S).
- **Output.** The final filter is the validated map's below the input's cut, the cross-validated filter up to N, and
  B only past N, because the halves are already Wiener estimates.

Variants tried on development:
- z 2; target_ratio 0.65; 2 cycles (the prediction fed back);
- `reach` 0.8: the half's own terms past N, weighted by the FSC's fitted tail, placed inside the prior's input rather
  than combined afterwards.

A "fill" variant (extend only where the validated half left its input unmodified) was written and removed without a
run. Its region would follow the pair combination's acceptance, which is chosen against the other half.

Scoring:
- map-model FSC against the deposited model, with the `denmod_vs_phenix.Scorer` model mask (3 A + 3 A edge);
- bands as means of per-shell values: p05 = N .. N - 0.5 A, p08 = N .. 0.8 N, b6n = 6 A .. N;
- past N, amplitude-matched scoring: each map takes the model map's shell amplitude. Without it, the fine model mask
  spreads strong shells into weak ones, and a low-amplitude band reads its neighbours.

Adoption rule, set before the runs: a gain past N on development and held-out without a loss below N (b6n) on any
entry, and clean hallucination tests (a)-(c). For (b), the predicted reliability past N must not exceed the true one.

## Hallucination tests (phantoms)

Set-up:
- Truth S = model maps of 3 development X-ray structures, box 144 at 1.0 A/px. Target N 3.5 and 4.5 A, 2 seeds each:
  6 runs per condition and target. Conditions are as in the script's docstring.
- "Calibration error" is predicted minus true: positive is optimistic. It is reported for rho (the prediction D's
  reliability against its true correlation with S past N) and for sqrt(q) (the combined half's predicted correlation
  against its true one).
- Columns are means over the 6 runs. Correlations are per-shell means over the band N .. 0.8 N, on one amplitude
  profile.

Main arm (`records/data/denmod-extend-phantoms.json` `main_arm`):

| Condition | N (A) | Skipped | Extended vs truth | Validated vs truth | Extended vs wrong model | Cal. error rho, mean / max | Cal. error sqrt(q), mean / max | Trust depth past N (A) |
|---|---|---|---|---|---|---|---|---|
| (a) noise only | 3.5 / 4.5 | 6 / 6, 6 / 6 | - | - | - | - | - | 0 |
| (a) random field | 3.5 | 0 | 0.045 | 0.038 | 0.001 | +0.040 / +0.075 | +0.038 / +0.074 | 0.67 |
| (a) random field | 4.5 | 0 | 0.016 | 0.014 | 0.003 | +0.019 / +0.039 | +0.021 / +0.033 | 0.70 |
| (b) truncated at N | 3.5 | 0 | 0.394 | 0.322 | 0.002 | -0.173 / -0.166 | -0.053 / +0.048 | 0.69 |
| (b) truncated at N | 4.5 | 0 | 0.169 | 0.097 | 0.004 | -0.179 / -0.140 | -0.053 / -0.005 | 0.88 |
| (b) realistic | 3.5 | 0 | 0.385 | 0.421 | -0.003 | -0.078 / -0.059 | -0.085 / -0.049 | 0.62 |
| (b) realistic | 4.5 | 3 | 0.407 | 0.412 | -0.020 | -0.016 / +0.020 | -0.030 / +0.018 | 1.22 |
| (c) wrong-model bias | 3.5 | 0 | 0.335 | 0.179 | 0.069 | -0.173 / -0.145 | -0.048 / +0.111 | 0.69 |
| (c) wrong-model bias | 4.5 | 0 | 0.213 | 0.120 | 0.051 | -0.158 / -0.126 | -0.078 / +0.079 | 0.88 |

(The "realistic" rows at 4.5 A: N came out at 7-13 A on three runs, and they were skipped.)

Reading:
- (a) Pure noise is always skipped: the calibration finds no predictive correlation and nothing is added.
  - On the random field, the extended map's correlation with the truth equals the validated map's, and the wrong model
    reads 0.
  - The calibration is optimistic there: rho by +0.040 on average and up to +0.075. The predicted rho is about 0.1
    while the true correlation falls from 0.03 to 0.
  - The input's weight was cut twice (the high-passed FSC, then less 2 SE). At 3.5 A, the second cut took the mean / max
    sqrt(q) error from +0.069 / +0.100 to +0.038 / +0.074, but it did not change rho.
  - No cut of rho was found that removes the optimism on the field without removing the gains on the atomic phantoms.
    By the rule set for this test, the arm fails here.
- (b) On atomic phantoms, rho is conservative by 0.14-0.18.
  - Past N, the extended halves correlate with the truth at 0.39 / 0.17 against the validated map's 0.32 / 0.10 when
    the data hold nothing past N. The wrong model reads about 0.
  - On realistic phantoms, the extension is at or below the validated map (0.385 vs 0.421).
- (c) The wrong model's share past N (wrong / truth 0.25 at 3.5 A, 0.19 at 4.5 A) is below the input's own share below
  N (0.39 / 0.38). The prior does not amplify a shared wrong component.
- Trust depth (how far past N rho stays above 0): 0.6-0.9 A, i.e. to about 0.8 N.

The `reach` variant (`reach_arm`) changes this little:
- random field: rho error -0.004 / +0.067 (3.5 A) and +0.030 / +0.058 (4.5 A);
- truncated: 0.364 / 0.159 vs the validated map's 0.237 / 0.087;
- realistic 4.5 A: 0.15 vs 0.457 on the 4 runs not skipped, a loss.

## Development (15 entries of record denmod-heldout's development set)

Cells are amplitude-matched p05 / amplitude-matched p08 / b6n. "Validated" is the default DensityModify result's
combined halves (`r["full"]`) with its own content past N. Amplitude matching makes their filter irrelevant, so this
is a fair content comparison. "Phenix" is resolve_cryo_em's map from record denmod-heldout. The predictions-only
columns are a diagnosis (see below). Trust is the depth past N where rho > 0 in both halves.

| Case | Input res. (A) | N (A) | Input | Validated | Extension | Extension, reach | Predictions only | Predictions only, reach | Phenix | Trust past N (A) |
|---|---|---|---|---|---|---|---|---|---|---|
| e6_01 | 3.24 | 2.98 | 0.214 / 0.190 / 0.736 | 0.412 / 0.401 / 0.774 | 0.378 / 0.341 / 0.774 | 0.387 / 0.347 / 0.775 | 0.377 / 0.372 / 0.770 | 0.400 / 0.392 / 0.772 | 0.382 / 0.347 / 0.768 | 0.57 |
| e6_03 | 4.04 | 3.58 | 0.185 / 0.141 / 0.605 | 0.266 / 0.223 / 0.625 | 0.225 / 0.164 / 0.626 | 0.241 / 0.175 / 0.626 | 0.244 / 0.216 / 0.636 | 0.280 / 0.244 / 0.638 | 0.289 / 0.244 / 0.641 | 0.69 |
| e6_04 | 4.01 | 3.88 | 0.125 / 0.099 / 0.353 | 0.193 / 0.146 / 0.372 | 0.167 / 0.131 / 0.371 | 0.179 / 0.140 / 0.371 | 0.169 / 0.127 / 0.371 | 0.182 / 0.148 / 0.371 | 0.181 / 0.144 / 0.378 | 0.71 |
| r1 | 3.15 | 2.90 | 0.060 / 0.051 / 0.509 | 0.156 / 0.131 / 0.544 | 0.124 / 0.105 / 0.545 | 0.121 / 0.102 / 0.545 | 0.229 / 0.226 / 0.533 | 0.214 / 0.215 / 0.533 | 0.205 / 0.196 / 0.542 | 0.27 |
| e6_02 | 3.58 | 3.30 | 0.135 / 0.098 / 0.739 | 0.263 / 0.195 / 0.765 | 0.166 / 0.120 / 0.765 | 0.172 / 0.124 / 0.765 | 0.353 / 0.324 / 0.776 | 0.343 / 0.320 / 0.778 | 0.250 / 0.198 / 0.775 | 0.56 |
| EMD-42593 | 2.17 | 2.13 | 0.056 / 0.056 / 0.688 | 0.300 / 0.300 / 0.750 | 0.358 / 0.358 / 0.751 | 0.315 / 0.315 / 0.751 | 0.428 / 0.428 / 0.764 | 0.379 / 0.379 / 0.765 | 0.241 / 0.241 / 0.721 | 0.28 |
| EMD-66565 | 2.24 | 2.35 | 0.155 / 0.172 / 0.857 | 0.331 / 0.359 / 0.876 | 0.439 / 0.480 / 0.876 | 0.414 / 0.455 / 0.876 | 0.527 / 0.552 / 0.882 | 0.450 / 0.479 / 0.883 | 0.292 / 0.318 / 0.869 | 0.46 |
| EMD-45780 | 3.25 | 3.02 | 0.181 / 0.181 / 0.753 | 0.397 / 0.397 / 0.801 | 0.295 / 0.295 / 0.802 | 0.280 / 0.280 / 0.802 | 0.382 / 0.382 / 0.796 | 0.400 / 0.400 / 0.798 | 0.361 / 0.361 / 0.787 | 0.38 |
| EMD-43827 | 3.68 | 3.51 | 0.144 / 0.111 / 0.603 | 0.268 / 0.217 / 0.641 | 0.213 / 0.163 / 0.640 | 0.217 / 0.165 / 0.641 | 0.287 / 0.260 / 0.683 | 0.266 / 0.231 / 0.683 | 0.257 / 0.194 / 0.675 | 0.35 |
| EMD-47879 | 3.21 | 3.02 | 0.121 / 0.105 / 0.663 | 0.248 / 0.226 / 0.707 | 0.160 / 0.135 / 0.708 | 0.153 / 0.130 / 0.708 | 0.277 / 0.263 / 0.702 | 0.282 / 0.267 / 0.704 | 0.075 / 0.066 / 0.690 | 0.59 |
| EMD-64756 | 3.86 | 4.01 | 0.437 / 0.328 / 0.682 | 0.501 / 0.418 / 0.700 | 0.381 / 0.335 / 0.697 | 0.368 / 0.326 / 0.696 | 0.369 / 0.315 / 0.719 | 0.511 / 0.422 / 0.728 | 0.470 / 0.345 / 0.726 | 0.58 |
| EMD-53561 | 3.93 | 3.59 | 0.165 / 0.128 / 0.533 | 0.230 / 0.194 / 0.559 | 0.155 / 0.110 / 0.558 | 0.162 / 0.114 / 0.558 | 0.237 / 0.212 / 0.576 | 0.274 / 0.242 / 0.578 | 0.263 / 0.193 / 0.579 | 0.69 |
| EMD-73503 | 4.82 | 5.50 | 0.372 / 0.321 / 0.454 | 0.372 / 0.334 / 0.445 | 0.285 / 0.186 / 0.423 | 0.271 / 0.127 / 0.418 | 0.215 / 0.135 / 0.495 | 0.317 / 0.296 / 0.431 | 0.399 / 0.359 / 0.503 | 1.06 |
| EMD-55132 | 4.12 | 4.05 | 0.242 / 0.206 / 0.697 | 0.318 / 0.283 / 0.707 | 0.259 / 0.244 / 0.705 | 0.262 / 0.246 / 0.705 | 0.273 / 0.247 / 0.705 | 0.324 / 0.291 / 0.708 | 0.281 / 0.251 / 0.710 | 0.36 |
| cb1 | 3.81 | 3.35 | 0.109 / 0.080 / 0.616 | 0.238 / 0.175 / 0.671 | 0.182 / 0.138 / 0.672 | 0.180 / 0.136 / 0.672 | 0.280 / 0.267 / 0.673 | 0.283 / 0.269 / 0.674 | 0.181 / 0.134 / 0.670 | 0.65 |

Extension (main arm), amplitude-matched p05:
- **Against the validated map:** higher on 2 of 15, the two 2.2 A maps where N is about the input resolution (+0.058,
  +0.108). Lower on 13, from -0.024 (e6_04) to -0.120 (EMD-64756).
- **Against the input's own terms past N:** higher on 13, lower on 2 (EMD-64756 -0.056, EMD-73503 -0.087).
- **Against Phenix:** higher on EMD-42593, EMD-66565 and EMD-47879, equal within 0.004 on e6_01 and cb1, lower on 10.
- **Below N (b6n):** within 0.002 of the validated map on 14 entries, -0.022 on EMD-73503.

The `reach` variant: higher than the validated map on the same 2 entries (+0.015, +0.083), lower on 13.

Development variants (z 2, target 0.65, 2 cycles; earlier run, same code apart from the input weight) gave the same
pattern on every entry.

Trust past N on development: 0.27-1.06 A, median 0.58 A.

## Diagnosis: the predictions alone

The "predictions only" columns score the average of the two halves' predictions D_1, D_2 as whole maps: each half's
own modification, with no combination and no validated content below N.
- Past N they are above the validated map on 11 of 15 entries (reach variant; e.g. e6_02 0.343 vs 0.263, cb1 0.283 vs
  0.238) and below on 4 (EMD-73503 -0.055, e6_01 -0.012, e6_04 -0.011, EMD-43827 -0.002).
- Their content below N also differs from the validated map's (b6n EMD-43827 0.683 vs 0.641; r1 0.533 vs 0.544).
- The model-mask score mixes neighbouring shells, so this is not a past-N gain that can be separated from the below-N
  content.
- When the validated map is kept below N and the same prediction is put past N (the "Extension, reach" column), the gain
  is gone (e6_02 0.172; cb1 0.180).
- The extension columns, whose content below N is the validated map's, are the paired comparison this record judges by.

## Reading

The validated halves already carry better content past N than any within-half estimate built here.
- The pair combination's output past N is filtered out of the delivered map, but present in its halves.
- Delivering it is the `final_filter_extend` option, which was rejected on Q in record denmod-heldout.
- An extension that starts from the validated halves past N would need weights for them from the other half's map.
  That is the pair estimator's cross-half weighting, which constraint 1 forbids, so it was not built.

Within-half content past N reaches about 0.6 A past N (0.27-1.06 A on development). On 13 of 15 development entries it
is less faithful to the model than the content already in the validated halves. On a phantom with nothing to predict,
its reliability estimate is optimistic. Not adopted. The held-out sets were not run.
