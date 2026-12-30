# Density modification: calibration of the cross-validated FSC (experiment C1)

Question: does the reported FSC of DensityModify, FSC_cv = FSC(U1, A2) FSC(U2, A1) / FSC(A1, A2) (U = modified half,
A = input half; `denmod.py`), and its 0.143 crossing match the true FSC of the modified maps against a known truth?
Script `scripts/denmod_calibration.py` (protocol in its docstring); record
`records/data/denmod-calibration-2026-11-17.json` (anonymous IDs, no paths). Code: main `2397d412`,
`density_modify` default settings (`DensityModifySettings()`, listed in the record), solvent mask "auto" unless stated.
Nothing in `celeris/` was changed or tuned.

## Set-up

- Truth S = model map of a deposited model (`modelval.model_map`, the model's B-factors + 10 apix^2, waters removed),
  sd 1. phantom_01: 8,453 atoms, box 160, 1.0 A/px, B 5/50/95 % = 72/95/146 A^2 (membrane complex); phantom_02:
  20,840 atoms, 160, 1.0, B 24/50/86 (C8 channel); phantom_03: 32,868 atoms, 176, 1.3, B 53/66/84 (D2 enzyme).
- A_i = S + e_i, white Gaussian noise; power set so the masked half-map FSC crosses 0.143 near 3.5 / 4.5 / 6.5 A
  (measured input crossings 3.63 / 4.78 / 6.97 A). 5 noise seeds x 3 phantoms = 15 runs per condition (null: 6, below).
- True curves (plain masked FSC with S, in the case's auto mask): true half = c(U1) c(U2) (what FSC_cv estimates);
  true full = C^2 / (2 - C^2), C = FSC(avg(U1, U2), S) (the averaged map's half-map equivalent; inverse of
  2F / (1 + F)); input truth = c(A1) c(A2). Also in the model mask (3 A + 3 A edge, the region map-model FSC scores).
- Bias in shells = crossing shell of the estimate - of the truth (positive: optimistic, claims finer). One shell at
  4.5 A is ~0.13 A (box 160 A).

## Phantom results (15 runs each, mean over runs)

| condition | input FSC / its truth (A) | FSC_cv / true half / true full (A) | FSC_cv - true half: shells median (within +-1) | A mean +- sd | per shell cv - true half | input - its truth: shells median | own FSC(U1,U2) - true: shells median |
|---|---|---|---|---|---|---|---|
| equal noise, input ~3.6 A | 3.63 / 3.63 | 3.02 / 2.99 / 3.02 | +0 (73 %) | +0.03 +- 0.07 | -0.001 +- 0.006 | +0 | +2 |
| equal noise, input ~4.8 A | 4.78 / 4.52 | 4.22 / 4.23 / 4.25 | +0 (93 %) | -0.01 +- 0.09 | -0.001 +- 0.006 | +0 | +1 |
| equal noise, input ~7.0 A | 6.97 / 6.16 | 6.84 / 6.21 / 6.38 | -1 (47 %) | +0.62 +- 1.16 | -0.003 +- 0.011 | -3 | +0 |
| half 2 with 2x noise power | 5.82 / 5.52 | 5.97 / 5.30 / 5.61 | -1 (53 %) | +0.67 +- 0.85 | -0.002 +- 0.009 | +0 | +0 |
| 10 % of noise power common to both halves | 3.94 / 4.52 | 3.97 / 4.28 / 4.32 | +3 (0 %) | -0.31 +- 0.09 | +0.049 +- 0.006 | +6 | +6 |
| false feature in both halves (3 % of atoms moved 4 A, x0.5) | 4.54 / 4.53 | 4.19 / 4.23 / 4.26 | +0 (87 %) | -0.04 +- 0.06 | +0.007 +- 0.007 | +0 | +1 |
| signal only to 8 A, truth full | 8.32 / 8.34 | 7.97 / 8.20 / 8.25 | +1 (100 %) | -0.22 +- 0.19 | +0.018 +- 0.019 | +0 | +1 |
| tight mask (model mask 2 A + 2 A edge) | 4.30 / 4.52 | 4.56 / 4.24 / 4.28 | +0 (87 %) | +0.32 +- 0.74 | -0.053 +- 0.027 | +2 | -16 |
| loose sphere (max radius + 10 A, 6 A edge) | 9.31 / 4.52 | 4.61 / 4.33 / 4.34 | +0 (73 %) | +0.27 +- 0.67 | -0.008 +- 0.009 | -18 | +1 |

(Per-shell differences: 8 A to 3 shells past the true crossing. The mask rows' truth is in the auto mask; in their own
mask the true half crossings are 4.17 / 4.34 A, FSC_cv median +1 / 0 shells conservative, the input 0 / 0 shells.)

- Independent half noise, equal or unequal: per-shell FSC_cv - truth -0.001 to -0.003 (sd <= 0.011; loose mask
  -0.008); crossing median
  0 shells at 3.6 / 4.8 A input. At ~7 A input and for unequal halves the FSC curves run near 0.143 for many shells
  (phantom_03: 0.14-0.17 from 7.4 to 4.7 A), so the crossing jumps: mean +0.6 A conservative, sd ~1 A, median -1
  shell; the input's own gold-standard crossing jumps the same way (median -3 shells at ~7 A).
- The averaged map: true full is 0.02-0.03 A from true half at 3.6 / 4.8 A input (the modified halves' errors are
  nearly independent; the final map's filter, which assumes so, holds here); 0.17 A at ~7 A input and 0.31 A with
  unequal halves (a plain average of unequal halves is worse than c1 c2 implies; FSC_cv describes the halves).
- In the model (atom) mask: FSC_cv - true half per shell 0.000 / 0.000 (3.6 / 4.8 A input), crossing median 0
  shells; the input FSC there under-reads its own atom-region truth by 0.03-0.06 (the solvent-mask noise it includes).
- Shared component (10 % of the noise power common): every half-map FSC counts it as signal. Input FSC +6 shells
  (-0.58 A), FSC_cv +3 shells (-0.31 +- 0.09 A), own FSC +6 shells. FSC_cv inherits the input's bias, at about half of
  it; it cannot detect correlated errors.
- False feature in both halves: its amplitude, least squares in its region, input average 1.02 +- 0.02, modified
  average 0.98 +- 0.03 (neither removed nor amplified); 0.7 % of the truth's power, FSC_cv crossing unaffected (median
  0 shells).
- Signal only to 8 A: past 8 A (7.3-4.0 A) FSC_cv mean 0.001 +- 0.008, truth 0.000: no false extension; at the
  sharp cut-off FSC_cv reads one shell too fine in 15 / 15 runs (-0.22 A).
- Tight mask: FSC_cv per shell 0.053 below the truth (conservative, median 0, mean +0.32 A); the modified halves' own
  corrected FSC collapses (-16 shells, 6.3 A vs 4.2 A true). Loose mask: input FSC 9.3 A (true in that mask too);
  FSC_cv 4.61 A vs 4.33-4.34 A true (median 0 shells).
- The modified halves' own FSC(U1, U2) is optimistic by +1 / +2 shells at 4.8 / 3.6 A input (+0.015 / +0.027 per
  shell), and is unusable with a tight mask: FSC_cv is the right number to report.

## Null data (no signal)

A_i = e_i (noise of the 4.5 A level), auto mask of the matching signal case. 9 of 15 runs (seeds 1, 3, 4 of every
phantom) end in `RuntimeError: quantile() input tensor must be non-empty`: the halves' own protein masks (5 sigma
threshold) are empty, `modify` takes `noise[inside].std()` of no voxels and `fit_prior` calls `torch.quantile` on an
empty tensor (`denmod.py` `modify` -> `fit_prior`, line ~236). Not fixed here (an open finding). The 6 runs that
completed: reported FSC_cv resolution = the box size (no shell >= 0.143) in 5, 80 A (shell 2) in 1; shells >= 4 above
0.143: FSC_cv 0.33 /
~80 (max 1), input 0.17 (max 1), own 0.33; max FSC_cv 0.11 mean (0.27 max), input 0.09 (0.20), mean |FSC_cv| 0.02.

Re-run 2026-11-17 after a fix (record key `null_rerun_2026_11_17`; `scripts/denmod_calibration.py --only null`,
the same three phantoms, seeds and masks; Celeris 48ac5b70 plus the denmod fix of that commit: a half whose protein mask
holds < `MIN_PROTEIN_VOXELS` voxels is returned as its input, kept out of the combination, and its cross-half FSC is the
input's; RTX 5090 on a workstation, GPU ledger). All 15 complete (before: 9 raised). One half without a protein region in
8 runs, both in 3 (phantom_03 seeds 0, 1, 4: FSC_cv = the input curve exactly), none in 4. Reported FSC_cv resolution
= the input's in all 15: the box size (no shell >= 0.143) in 12, 114 / 76 / 76 A (shells 2-3) in the three
both-skipped runs, where the input reads the same. Shells >= 4 above 0.143: FSC_cv 5 in total (max 2 in a run), input 7
(max 2); max FSC_cv from shell 4 0.116 mean (0.263 max), input 0.128 (0.275); mean |FSC_cv| 0.017. On pure noise the
reported number is the input's and claims nothing the input does not.

The same 15 null runs at main e90d2248, before that fix was merged (record
`records/data/denmod-calibration-null-2026-11-17.json`, every run's curves; RTX 5090, ledger hold, PyTorch
2.14.1+cu130, 5.5 s). There `modify` left a half without protein voxels unmodified (b5cc9b4d) but `density_modify`
still combined and solvent-weighted it. 15 / 15 complete; halves without a protein region (0 voxels each time): none
in 4 runs, one in 8, both in 3 (phantom_03 seeds 0, 1, 4), as above.
- FSC_cv: no shell >= 0.143 after shell 1 in any run (reported = box size, 160 / 228.8 A); finer than 20 A max 0.024-0.118
  (mean 0.063), 0 / 15 runs >= 0.143. Input there: max 0.033-0.135 (mean 0.067), 0 / 15.
- Own FSC(U1, U2) finer than 20 A: max 0.029-0.155 (mean 0.077); 1 / 15 >= 0.143: phantom_03 seed 0, 6 shells, finest
  9.5 A, dm resolution 57.2 A, although BOTH halves were "unmodified" (input max 0.034 there). The combination of a
  skipped half changed it; FSC_cv was unaffected. In the both-skipped runs FSC_cv read the box size where the input read
  114 / 76 / 76 A; after the fix FSC_cv = the input exactly (above).
- Per run (phantom, seed: resolution input / cv / dm A; max finer than 20 A cv / dm / input; halves unmodified):
  01,0 160/160/160; .056/.071/.071; 1 | 01,1 160/160/80; .085/.069/.063; 1 | 01,2 160/160/160; .118/.105/.099; 0 |
  01,3 160/160/160; .075/.081/.094; 1 | 01,4 160/160/160; .040/.037/.033; 1 | 02,0 160/160/160; .092/.081/.135; 1 |
  02,1 160/160/160; .036/.071/.033; 1 | 02,2 160/160/160; .028/.029/.082; 0 | 02,3 160/160/160; .051/.069/.079; 1 |
  02,4 160/160/160; .086/.065/.044; 1 | 03,0 114.4/228.8/57.2; .037/.155/.034; 2 | 03,1 76.3/228.8/228.8;
  .103/.106/.079; 2 | 03,2 228.8/228.8/228.8; .042/.041/.036; 0 | 03,3 228.8/228.8/228.8; .070/.055/.071; 0 |
  03,4 76.3/228.8/228.8; .024/.120/.050; 2

## Real maps against an independent model

Map-model FSC in the model mask (`modelval.validate`) of the input average and the modified average, against the
full-map correlation each half-map FSC predicts, sqrt(2F / (1 + F)). rel_cv = (measured / predicted from FSC_cv,
modified map) / (measured / predicted from the input FSC, input map), per shell where the input FSC >= 0.05.
rel_cv = 1 would mean FSC_cv predicts the modified map as the gold standard predicts the input; but the input FSC
includes solvent-mask noise the atom region does not have, so on the phantoms, where FSC_cv is calibrated, rel_cv
(truth as a perfect model, equal-noise runs, mean per phantom) is 0.91-0.98 from 6 A to the input's crossing and
0.79-0.98 past it (phantom_01: 0.93 / 0.91 and 0.79 / 0.87; phantom_03: 0.93 / 0.95 and 0.86 / 0.95, at 3.6 / 4.8 A
input).

| case | input / FSC_cv / own (A) | map-model FSC 0.5 input -> modified (A) | rel_cv 6-3.5 A | 3.5 A - input res | input res - input FSC 0.05 |
|---|---|---|---|---|---|
| case_01 (D2, 1.24 A/px, box 256; model docked) | 3.12 / 2.72 / 2.57 | 3.03 -> 2.79 | 0.98 | 0.89 (3.46-3.12) | 0.92 (3.12-2.84) |
| case_02 (membrane complex in micelle, 1.03 A/px, box 240; model already in the map frame) | 3.81 / 3.44 / 3.44 | 3.81 -> 3.64 | 0.91 (5.9-3.54) | - | 0.76 (3.81-3.54) |

Within or slightly below the phantom range of a calibrated FSC_cv (case_01 vs phantom_03, built from the same model:
0.89 vs 0.93-0.95 below the crossing, 0.92 vs 0.86-0.95 past it; case_02 vs phantom_01, same model: 0.76 vs
0.79-0.87 past it): no sign of a large over-statement, but a few percent cannot be excluded on real data. The
comparison cannot test the crossing itself: the input FSC is < 0.05 past 2.84 / 3.54 A, before FSC_cv's 2.72 /
3.44 A. Map-model FSC 0.5 improves in the same direction, by about half of FSC_cv's change (-0.24 / -0.17 A vs
-0.40 / -0.37 A; a 0.5 crossing of a full map, not comparable in size).

## What can be stated

"On synthetic half maps with independent noise (three deposited models, input resolutions 3.6-7 A, 75 runs including
unequal half-map noise and a loose mask), the cross-validated FSC of the density-modified halves agreed with their
true FSC against the known structure to within 0.01 per shell on average (with a tight mask it read 0.05 low), and
its 0.143 crossing matched the true crossing (median 0 shells at 3.6 and 4.8 A input; conservative by about one shell
where the FSC curve runs close to 0.143); the modified halves' own FSC overstated it by one to two shells. Like any
half-map FSC, it cannot detect errors common to both halves: with 10 % of the noise power shared, it reported 0.3 A
finer than the truth (the input half-map FSC 0.6 A). Where the data held no signal past 8 A it reported none there
(its crossing one shell too fine at that sharp cut-off), and on pure noise it reported no resolution."

## Commands

Versions: Celeris main `2397d412` (2026-11-17) with `scripts/denmod_calibration.py` (uncommitted at the run); Python
3.12.16, PyTorch 2.11.0+cu128 (CUDA 12.8), NumPy 2.5.4; one NVIDIA RTX PRO 6000 Blackwell Max-Q (GPU held through the
Celeris GPU ledger); 66 s for all 150 phantom runs and both real maps. No other program was used.

```
PYTHONPATH=. python scripts/denmod_calibration.py \
    --model <MODEL_1>,160,1.0 --model <MODEL_2>,160,1.0 --model <MODEL_3>,176,1.3 --seeds 5 \
    --real <CASE01_HALF1>,<CASE01_HALF2>,<CASE01_MODEL> \
    --real <CASE02_HALF1>,<CASE02_HALF2>,<CASE02_MODEL>,nodock \
    --record denmod-calibration-2026-11-17.json
# defaults used: --targets 3.5,4.5,6.5 --shared-fraction 0.1; density_modify(h1, h2, mask, apix) with
# DensityModifySettings() defaults and mask = masks.auto_mask(h1, h2, apix) (the DensityModify job's mask "auto")
```

Equivalent job on one pair of half maps: `DensityModify` with default settings (`mask auto`), e.g.
`cel.open(<PROJECT>).density_modify(maps=<REFINE3D_JOB>)`; its reported resolution is FSC_cv's 0.143 crossing.

## Repeat on the three phantoms and the two real cases (the values the paper cites)

Record `records/data/denmod-calibration-044.json`: the command above unchanged (three phantoms, 5 noise seeds, the
two real cases) at commit ecf3711c9, run through `<paper campaign>/bundles/amc/TBC-maps/rowB_prior.py
self`, which sets `DensityModifySettings()`'s default `prior` to self (the self-fitted prior, as in the first run; the
job's default is `prior` auto) and changes nothing else; PyTorch 2.12.0+cu130, one NVIDIA RTX 4500 Ada (cluster job 96523),
234 s. The noise draws differ from the first run's (other GPU and PyTorch), so the input crossings differ slightly.
150 phantom runs; values from the json's `summary` (mean over 15 runs unless stated) and `real`.

| condition | input FSC (A) | FSC_cv - true half: shells median / A mean +- sd | per shell cv - true half | own FSC(U1,U2) - true: shells median |
|---|---|---|---|---|
| equal noise, target 3.5 A | 3.63 | -1 / +0.04 +- 0.06 | -0.005 | +2 |
| equal noise, target 4.5 A | 4.62 | 0 / -0.01 +- 0.05 | -0.001 | +1 |
| equal noise, target 6.5 A | 6.75 | -3 / +0.74 +- 0.99 | +0.003 | -2 |
| half 2 with 2x noise power | 5.98 | -2 / +0.79 +- 0.85 | -0.004 | 0 |
| loose mask | 9.32 | -1 / +0.19 +- 0.18 | -0.007 | +1 |
| tight mask (2 A + 2 A edge) | 4.29 | -1 / +0.22 +- 0.55 | -0.060 | -17 |
| 10 % noise shared | 3.99 | +3 (median -0.32 A; input -0.60 A) / -0.32 +- 0.08 | +0.046 | +5 |
| false feature in both | 4.54 | 0 / -0.03 +- 0.10 | +0.003 | +1 |
| signal only to 8 A | 8.20 | 0 (every run within one shell: +0 x 8, +1 x 7) / -0.17 +- 0.19 | +0.016 | +1 |

(Shells: crossing shell of the estimate minus that of the truth, negative = coarser = conservative.)

- Tight mask: the modified halves' own corrected FSC 6.56 A against the true half 4.24 A (means).
- False feature (3 % of the atoms moved by 4 A at half weight): its amplitude (`feature_amplitude_*_avg`, mean of 15
  runs) 0.96 in the modified average, 1.00 in the input average.
- Pure noise (15 runs): FSC_cv equal to the input's crossing in 15 of 15.
- Real maps: case_01 (D2 enzyme, docked) input 3.12 A, FSC_cv 2.72 A (0.40 A finer), map-model FSC 0.5 3.03 -> 2.77 A
  (0.26 A finer); case_02 (membrane complex in a detergent micelle, model not docked) input 3.81 A, FSC_cv 3.35 A
  (0.46 A finer), map-model FSC 0.5 3.81 -> 3.59 A (0.22 A finer).

## Automatic prior choice: selection optimism at the release code (the value the paper cites)

Record `records/data/denmod-prior-auto-044.json` (SN19, the sentence on `prior` auto): the protocol of the review
follow-up record denmod-ml-review-2026-11-30 (key `optimism_phantoms`) repeated at commit c1b648145 by
`<paper campaign>/bundles/amc/R94601_DMPA/prior_auto.py` (cluster job 97780, one NVIDIA RTX 4500 Ada,
PyTorch 2.12.0+cu130, 39 s). The simulated half maps of the tests (tests/test_denmod.py `_phantom`: 64^3 box,
1 A/px, 950 atoms, noise rising with resolution), 8 noise draws (seeds 0-7) at two noise levels (25 and 40), the
phantom's own solvent mask; DensityModify with the job's defaults (`prior` auto: the best of library 0.8, library 0.65
and self by `denmod.selection_score`) and with each candidate forced. Per run: the mean over res .. res - 0.6 A (res =
the input FSC 0.143 crossing, the shells of `selection_score`) of FSC_cv minus the true half FSC c(U1) c(U2) (plain
masked FSC of each modified half with the truth), and the 0.143 crossings of both curves. 16 runs per arm. Two of the
November runs repeated with the November code (a4a22713b) on a CPU gave that record's crossings and choices exactly and
its band means within 0.002 (protocol check). The same script at c1b648145 on an RTX 2080 Ti (LSF 97774, repeated only
to make the record's protocol field path-free) and on a CPU gave the same values within 1e-6.

| arm | FSC_cv - true half, mean +- sd (16 runs) | crossing of FSC_cv - true crossing, mean (A) |
|---|---|---|
| auto (default) | -0.0052 +- 0.0400 | +0.025 |
| library 0.8 | -0.0045 +- 0.0370 | +0.019 |
| library 0.65 | -0.0061 +- 0.0395 | +0.018 |
| self | -0.0061 +- 0.0393 | +0.034 |

- The automatic choice kept the self-fitted prior on 10 of the 16 runs and library 0.65 on 6.
- Paired, auto minus the mean of the three candidates on the same run: +0.0003 +- 0.0026 (range -0.0059 to +0.0050).
- sd: population sd over the 16 runs, as in the November record (sample sd 0.041 for auto). Positive crossing
  difference = the reported crossing coarser than the true one.
- The automatic choice lies within the range of the single candidates on the band mean and on the crossing: it adds
  no measurable optimism at this sample size. Against the November run (-0.026 +- 0.037 with the choice, -0.025 to
  -0.029 per candidate, crossing 0.023 A coarser) FSC_cv lies closer to the true curve on these phantoms; the
  DensityModify code changed between the two runs (among other changes, FSC_cv's curves randomised on the input pair's
  shells, 667ec0321), and which change moved the level was not tested. The spread over noise draws is unchanged.
