# RefineModel against phenix.real_space_refine: an early comparison

**A development comparison with settings other than the job's defaults.** This page records an early development
comparison. Its RefineModel settings differ from the RefineModel job's defaults in several respects, among them: the
job takes backbone angle and bond targets from the conformation-dependent library (setting `cdl`; here geostd's fixed
targets), bounds the B factors at 999 Å² (`b_max`; 300 Å² here), fits per-atom B factors (`adp_atom`), limits the
weight trials' angle deviation to 0.7°, and moves a model's domains and chains as rigid bodies before the refinement
(`morph` auto; not used here). Its numbers describe those settings. The comparisons of RefineModel at its
defaults with Phenix and Servalcat in the Celeris 0.4.4 manuscript (Supplementary Note 5) are summarised at the top of
[model-refine-benchmark.md](model-refine-benchmark.md); the method is described on the wiki page RefineModel
(docs/wiki/refinemodel.md). The record of this comparison is this page.

Same start files for both programs. Evaluated only by `phenix.molprobity` (`keep_hydrogens=False`, so its clashscore is
all-atom), `phenix.map_model_cc` (CC_mask), the Q-score of Celeris's model report and the Cα (P for RNA) RMSD to the
deposited model. Phenix 1.21.2-5419 ran at its defaults with `nproc=8` on 8 CPU cores; Celeris on one RTX 5090. Wall
times therefore compare two machines; the same 33k-atom case took 91.5 s in Celeris on an RTX A5000.

**The cases.** bgalA = β-galactosidase 6CVM / EMD-7770 (1.9 Å) chain A, bgalfull = its four chains, bgallig = all its
atoms with the ligand PTQ and waters; inx6 = INX-6 6KFH / EMD-9973 (3.6 Å); slc = SLC19A3 8S4U / EMD-19716 (3.09 Å);
gdh = 5K12 (1.8 Å); spike = 6VXX (2.8 Å, 63 sugars); ribozyme = 7EZ0 (RNA, 3.14 Å). Suffixes: dep = the deposited
model; p1.0 / p2.0 = a smooth perturbation of about 1 / 2 Å, which also breaks bonds, unlike real errors; af = a fitted
AlphaFold model; afsplit = the same with its domains fitted separately.

## Summary

- **Map fit:** median CC_mask 99.2 % of Phenix and Q 98.6 % on the 21 held-out cases both programs ran. The range is wide: CC_mask 96.8 - 112 %, Q 95.9 - 111 %.
  "99 % of Phenix" holds for the median, not for every case. Celeris is behind at high resolution (beta-gal 1.9 Å: 97-98 %) and ahead on the poor starts at low resolution.
- **Geometry as MolProbity scores it:** better overall. MolProbity score lower in all 21 (median 1.11 vs 1.73), clashscore lower in all 21 (2.3 vs 7.0), rotamer outliers worse in only 1 of 19
  (median 0.00 vs 1.37 %; the exception is slc_af). Ramachandran favoured about equal (97.8 vs 97.1 %).
- **Worse than Phenix:** Ramachandran outliers in 15 of 19 (median 0.20 vs 0.00 %, up to 1.41 %, INX-6 worst), rms bonds and angles (median 0.0059 Å / 1.01° vs 0.0039 Å / 0.75°, inside
  the 0.01 Å / 1.2° limits), and convergence at high resolution (Cα to deposited worse in 14 of 21; beta-gal perturbed 1 Å 0.32 vs 0.15 Å).
- **Speed:** 15 - 42 s per case in Celeris on one RTX 5090.
- **Acceptance criteria set before the runs: not all met**, see below. It fails on CC_mask (beta-gal, SLC19A3), Ramachandran outliers (INX-6), perturbation recovery (2 of 6, needs 5) and, on the A5000, the 60 s limit.
- **Celeris followed by Phenix:** Celeris, then `phenix.real_space_refine` from the Celeris output, matched or exceeded Phenix alone on CC_mask in 9 of 12 cases and on MolProbity in 8 of 12, and it ran on the one start Phenix refused. It is not reliably faster: 5 of 12 finished sooner, 2 much later, the rest about equal. Details below.

## How it was run

- **Tuning set:** aldolase 5VY5 / EMD-8743 (2.6 Å), HCN1 5U6O / EMD-8511 (3.5 Å), TRPV1 3J5P / EMD-5778 (3.3 Å). Every default (Ramachandran term shape and weight, weight trials, ADP low-pass) was
  chosen on these with these evaluators. Their numbers are below, labelled, and should not be read as results.
- **Held out:** everything else. Defaults were frozen first; each case ran once. Two checks used held-out entries before that: rms deviations of the deposited 8S4U and 6CVM against
  the library, and speed profiling on 6CVM (neither ran a refinement). Phenix's own numbers on them were visible during tuning, Celeris's were not.
- **Starts:** generated with a fixed seed. The start files planned before the runs
  were regenerated with the same generator and seed; atom counts and the split point match the plan, and Phenix's results
  on them differ slightly from the plan's (beta-gal 2 Å 0.52 vs 0.64 Å, SLC19A3 1 Å 0.28 vs 0.24 Å). "p1.0" / "p2.0" = smooth perturbation of about 1 / 2 Å, which also breaks bonds, unlike real errors (case names above).
- **Deposited models are not independent truth**, they were often refined with Phenix. Cα to deposited is a fair comparison of the programs, not accuracy.

## Per metric (held-out, both programs ran)

Rows where ratios mean nothing (zero values, or a target rather than a score) show the worst case's two values. Ramachandran and rotamer rows leave out the RNA.

| Metric | Cases | Median Celeris | Median Phenix | Median Celeris / Phenix | Worst Celeris / Phenix (case) | Cases Celeris is worse |
|---|---|---|---|---|---|---|
| CC_mask | 21 | 0.837 | 0.835 | 99.2 % | 96.8 % (bgalA_p2.0) | 13 |
| Q | 21 | 0.510 | 0.532 | 98.6 % | 95.9 % (ribozyme_p1.0) | 15 |
| Cα (Å) | 21 | 0.44 | 0.44 | 105.6 % | 221.9 % (bgalA_p1.0) | 14 |
| Rama fav | 19 | 97.8 | 97.1 | 100.5 % | 98.5 % (gdh_dep) | 4 |
| Rama out | 19 | 0.20 | 0.00 | - | 1.41 / 0.04 (inx6_p2.0) | 15 |
| Rot out | 19 | 0.00 | 1.37 | - | 1.40 / 0.28 (slc_af) | 1 |
| Clash | 21 | 2.3 | 7.0 | 34.3 % | 57.9 % (bgalA_dep) | 0 |
| Bonds | 21 | 0.0059 | 0.0039 | - | 0.0080 / 0.0028 (inx6_dep) | - |
| Angles | 21 | 1.01 | 0.75 | - | 1.18 / 0.60 (bgallig_dep) | - |
| MolProbity | 21 | 1.11 | 1.73 | 71.6 % | 90.7 % (gdh_dep) | 0 |

## Every case: Celeris / Phenix (held-out)

Bold: Celeris is worse at the printed precision. Bonds and angles are not bolded: both are targets, not scores (limits 0.01 Å / 1.2°). spike_p1.0: Phenix failed (below).

| Case | Wall s | CC_mask | Q | Cα (Å) | Rama fav | Rama out | Rot out | Clash | Bonds | Angles | MolProbity | B max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bgalfull_dep | 40 / 1438 | **0.915 / 0.935** | **0.700 / 0.710** | **0.14 / 0.10** | 98.0 / 97.7 | **0.20 / 0.00** | 0.00 / 0.54 | 2.0 / 3.6 | 0.0064 / 0.0038 | 1.13 / 0.62 | 0.97 / 1.21 | 151 / 136 |
| bgalA_dep | 35 / 830 | **0.916 / 0.935** | **0.699 / 0.710** | **0.14 / 0.10** | 97.9 / 97.5 | **0.20 / 0.00** | 0.00 / 0.69 | 2.1 / 3.6 | 0.0064 / 0.0039 | 1.13 / 0.62 | 0.99 / 1.24 | 192 / 134 |
| inx6_dep | 26 / 534 | 0.837 / 0.818 | 0.489 / 0.487 | **0.21 / 0.17** | **93.5 / 93.7** | **1.05 / 0.00** | 0.00 / 2.36 | 3.5 / 7.0 | 0.0080 / 0.0028 | 1.02 / 0.66 | 1.57 / 2.09 | 116 / 127 |
| slc_dep | 20 / 348 | **0.823 / 0.835** | **0.576 / 0.580** | **0.17 / 0.16** | 98.0 / 97.0 | **0.20 / 0.00** | 0.00 / 2.13 | 1.6 / 5.7 | 0.0067 / 0.0053 | 0.97 / 0.66 | 0.92 / 1.73 | 141 / 110 |
| bgalA_p1.0 | 22 / 539 | **0.904 / 0.933** | **0.681 / 0.706** | **0.32 / 0.15** | 97.2 / 97.1 | **0.20 / 0.00** | 0.00 / 1.03 | 1.8 / 5.0 | 0.0047 / 0.0046 | 1.07 / 0.78 | 1.08 / 1.44 | 195 / 134 |
| bgalA_p2.0 | 29 / 529 | **0.886 / 0.915** | **0.644 / 0.668** | **0.64 / 0.52** | 97.2 / 96.4 | **0.20 / 0.00** | 0.11 / 1.15 | 2.2 / 8.2 | 0.0050 / 0.0048 | 1.11 / 0.89 | 1.14 / 1.73 | 204 / 158 |
| inx6_p1.0 | 30 / 577 | 0.826 / 0.794 | 0.476 / 0.463 | 0.44 / 0.57 | 93.7 / 92.0 | **1.25 / 0.00** | 0.09 / 2.40 | 3.4 / 8.8 | 0.0061 / 0.0033 | 0.95 / 0.88 | 1.54 / 2.25 | 129 / 123 |
| inx6_p2.0 | 34 / 366 | 0.798 / 0.752 | 0.443 / 0.420 | 0.89 / 1.13 | 94.1 / 90.7 | **1.41 / 0.04** | 0.23 / 2.81 | 3.4 / 12.6 | 0.0060 / 0.0054 | 0.99 / 1.03 | 1.53 / 2.48 | 211 / 167 |
| slc_p1.0 | 27 / 362 | **0.812 / 0.827** | **0.564 / 0.569** | **0.37 / 0.28** | 97.6 / 97.0 | **0.20 / 0.00** | 0.00 / 1.89 | 1.9 / 6.9 | 0.0059 / 0.0039 | 0.98 / 0.79 | 1.04 / 1.77 | 151 / 91 |
| slc_p2.0 | 28 / 371 | **0.753 / 0.771** | **0.481 / 0.494** | **1.14 / 1.00** | 98.2 / 96.2 | **0.40 / 0.00** | 0.00 / 0.95 | 1.3 / 12.2 | 0.0045 / 0.0043 | 0.92 / 0.93 | 0.85 / 1.86 | 261 / 147 |
| bgal_af | 35 / 1658 | **0.908 / 0.936** | **0.689 / 0.708** | **0.32 / 0.25** | 98.2 / 97.9 | **0.05 / 0.00** | 0.11 / 0.40 | 1.6 / 3.7 | 0.0058 / 0.0043 | 1.12 / 0.65 | 0.91 / 1.17 | 158 / 142 |
| inx6_af | 37 / 654 | 0.745 / 0.672 | 0.341 / 0.314 | 1.76 / 1.88 | 98.6 / 97.6 | **0.26 / 0.07** | 0.29 / 1.61 | 3.2 / 10.6 | 0.0055 / 0.0038 | 0.98 / 0.77 | 1.11 / 1.79 | 291 / 201 |
| slc_af | 32 / 330 | 0.573 / 0.511 | 0.321 / 0.289 | **6.46 / 6.43** | 99.3 / 98.3 | 0.00 / 0.00 | **1.40 / 0.28** | 3.5 / 7.8 | 0.0058 / 0.0031 | 1.09 / 0.68 | 1.25 / 1.43 | 291 / 156 |
| slc_afsplit | 34 / 346 | 0.798 / 0.796 | 0.491 / 0.482 | **1.82 / 1.81** | 98.5 / 96.8 | **0.49 / 0.00** | 0.56 / 1.40 | 2.3 / 11.0 | 0.0059 / 0.0038 | 0.98 / 0.67 | 1.00 / 1.87 | 293 / 174 |
| gdh_dep | 33 / 585 | **0.876 / 0.883** | **0.602 / 0.612** | 0.19 / 0.21 | **97.2 / 98.7** | 0.00 / 0.00 | 0.00 / 0.68 | 3.4 / 7.2 | 0.0063 / 0.0038 | 0.98 / 0.61 | 1.27 / 1.40 | 221 / 173 |
| gdh_p1.0 | 32 / 598 | **0.864 / 0.865** | **0.577 / 0.587** | **0.47 / 0.44** | **97.8 / 98.7** | 0.00 / 0.00 | 0.00 / 1.37 | 2.8 / 8.2 | 0.0056 / 0.0029 | 0.95 / 0.75 | 1.11 / 1.55 | 246 / 191 |
| gdh_p2.0 | 33 / 974 | **0.816 / 0.831** | **0.510 / 0.532** | **1.17 / 1.05** | 97.5 / 97.1 | 0.00 / 0.00 | 0.14 / 2.05 | 3.8 / 14.3 | 0.0055 / 0.0062 | 1.00 / 1.06 | 1.26 / 2.06 | 284 / 240 |
| spike_dep | 42 / 1751 | 0.802 / 0.771 | **0.506 / 0.513** | 0.21 / 0.21 | **97.0 / 97.4** | **0.11 / 0.00** | 0.67 / 1.64 | 1.8 / 6.0 | 0.0077 / 0.0037 | 1.15 / 0.68 | 1.10 / 1.61 | 272 / 204 |
| spike_p1.0 | 38 / 39 | 0.781 / - | 0.476 / - | 0.58 / - | 96.9 / - | 0.11 / - | 0.74 / - | 2.0 / - | 0.0053 / - | 1.05 / - | 1.16 / - | 282 / - |
| ribozyme_dep | 16 / 287 | 0.864 / 0.859 | **0.471 / 0.483** | 0.46 / 0.56 | 0.0 / 0.0 | 0.00 / 0.00 | 0.00 / 0.00 | 2.4 / 6.1 | 0.0050 / 0.0081 | 1.01 / 0.79 | 2.17 / 2.48 | 298 / 264 |
| ribozyme_p1.0 | 15 / 423 | **0.861 / 0.863** | **0.462 / 0.482** | 0.78 / 0.86 | 0.0 / 0.0 | 0.00 / 0.00 | 0.00 / 0.00 | 2.1 / 7.0 | 0.0048 / 0.0074 | 1.01 / 0.93 | 2.13 / 2.53 | 298 / 292 |
| bgallig_dep | 42 / 1519 | **0.914 / 0.931** | **0.711 / 0.713** | **0.14 / 0.11** | 97.9 / 97.5 | **0.10 / 0.00** | 0.00 / 0.49 | 2.5 / 4.5 | 0.0081 / 0.0029 | 1.18 / 0.60 | 1.06 / 1.33 | 157 / 140 |

**Failures**

- **Phenix refused spike_p1.0** (`Sorry: Unable to determine the linking chiral atoms`, a glycan in the perturbed start). Celeris ran, and Phenix accepted the Celeris output. The perturbation is artificial, so this is a fragile case rather than a fair verdict on Phenix.
- **slc_af, both failed:** Cα 6.46 (Celeris) and 6.43 Å (Phenix), another conformation. Neither program moves it without a domain split; slc_afsplit reaches 1.82 and 1.81 Å. The settings of this comparison did not split a model into domains by the map (the job's `morph` does: see the note at the top).
- **inx6_af, both poor:** 1.76 and 1.88 Å.
- **Ramachandran outliers on INX-6:** 1.05 - 1.41 % against Phenix's 0.00 - 0.04 %.

## What the restraints did

**Bond and angle targets.** With geostd values, the rmsds of the deposited 8S4U and 6CVM starts computed by Celeris equal MolProbity's (0.006 / 0.99 vs 0.006 / 0.98; 0.011 / 1.24 vs 0.012 / 1.25), and refined models read 0.005 - 0.008 Å / 0.92 - 1.18° in MolProbity (targets from the CCD gave 0.014 - 0.019 Å and about 2°).
A smaller gap remains. On spike_dep, Phenix's model reads angles 0.68° in MolProbity but 1.16 against plain geostd targets for protein, the same as Celeris's (1.15). So Phenix and MolProbity seem to share targets that differ from geostd's, possibly conformation-dependent ones.
Phenix's code was not read, so that cause is an inference. These runs used no conformation-dependent library (the job's default `cdl` does: see the note at the top).

**Nucleic acids and glycans**, by leaving their library entries out (`no_library`: those residues restrained only to their own input geometry, links gone). Bonds and angles per kind are against the library.

| Case | Restraints | CC_mask | P or Cα (Å) | MolProbity | Clash | Kind's bonds (Å) / max / angles (°) | Other |
|---|---|---|---|---|---|---|---|
| ribozyme_dep | library | 0.864 | 0.46 | 2.17 | 2.4 | 0.005 / 0.04 / 0.99 | delta outliers 0.0 % |
| | none | 0.858 | 1.05 | 3.12 | 30.5 | 0.301 / 2.36 / 11.38 | 2.3 % |
| ribozyme_p1.0 | library | 0.861 | 0.78 | 2.13 | 2.1 | 0.005 / 0.04 / 0.97 | 0.3 % |
| | none | 0.835 | 1.19 | 4.06 | 286.7 | 0.429 / 4.09 / 17.78 | 18.9 % |
| spike_dep | library | 0.802 | 0.21 | 1.10 | 1.8 | 0.005 / 0.03 / 2.09 | links 48 NAG-ASN, 15 BETA1-4 |
| | none | 0.798 | 0.20 | 1.07 | 1.7 | 0.032 / 0.07 / 2.22 | no links |
| spike_p1.0 | library | 0.781 | 0.58 | 1.16 | 2.0 | 0.005 / 0.04 / 1.90 | |
| | none | 0.784 | 0.56 | 1.78 | 12.9 | 0.426 / 2.80 / 15.65 | sugars left broken |

The library entries decide the chemistry of these residues while barely changing the map fit, and without them a broken start stays broken. Phenix on the same RNA: ribozyme_dep MolProbity 2.48, clash 6.1, P 0.56 Å. Phenix's spike_dep sugars read 0.004 Å / 1.62° against the Celeris library, tighter on angles than Celeris's (2.09).

## Overfitting: half maps

Refined against half map 1; FSC against each half to the map's resolution. Same perturbed starts. EMDB half maps; 6KFH / EMD-9973 has none, so INX-6 was not tested. Aldolase is a tuning case.

| Half-map case | Work - free Celeris / Phenix | FSC half 1 Celeris / Phenix | FSC half 2 Celeris / Phenix |
|---|---|---|---|
| slc_half1_dep | +0.0194 / +0.0255 | 0.696 / 0.693 | 0.677 / 0.667 |
| slc_half1_p1.0 | +0.0248 / +0.0350 | 0.680 / 0.687 | 0.656 / 0.652 |
| bgalA_half1_dep | +0.0032 / +0.0060 | 0.648 / 0.666 | 0.645 / 0.660 |
| bgalA_half1_p1.0 | +0.0033 / +0.0072 | 0.628 / 0.658 | 0.625 / 0.651 |
| aldolase_half1_dep | -0.0015 / +0.0025 | 0.778 / 0.785 | 0.779 / 0.783 |
| aldolase_half1_p1.0 | -0.0006 / +0.0042 | 0.759 / 0.772 | 0.760 / 0.768 |

Work minus free is smaller than Phenix's in all 6. This is partly because Celeris fits less at high resolution: on beta-gal both FSCs are lower than Phenix's (free 0.645 vs 0.660), so a smaller gap there is not a better model. On SLC19A3 deposited, free is higher too (0.677 vs 0.667).

## Celeris, then Phenix, vs Phenix alone

`phenix.real_space_refine` defaults from the Celeris output. Wall s = Celeris + Phenix / Phenix alone. Bold: the workflow is worse than Phenix alone.

| Case | Wall s | CC_mask | Q | Cα (Å) | Rama fav | Rama out | Rot out | Clash | Bonds | Angles | MolProbity | B max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bgalA_dep | 541 / 830 | **0.933 / 0.935** | **0.708 / 0.710** | **0.11 / 0.10** | 97.9 / 97.5 | 0.00 / 0.00 | **1.15 / 0.69** | **4.2 / 3.6** | 0.0033 / 0.0039 | 0.63 / 0.62 | **1.27 / 1.24** | 136 / 134 |
| slc_dep | 261 / 348 | 0.836 / 0.835 | **0.578 / 0.580** | **0.18 / 0.16** | 98.4 / 97.0 | 0.00 / 0.00 | 1.18 / 2.13 | 4.9 / 5.7 | 0.0048 / 0.0053 | 0.64 / 0.66 | 1.31 / 1.73 | 101 / 110 |
| inx6_dep | 382 / 534 | 0.822 / 0.818 | 0.490 / 0.487 | **0.23 / 0.17** | 94.8 / 93.7 | 0.00 / 0.00 | 1.81 / 2.36 | 6.3 / 7.0 | 0.0031 / 0.0028 | 0.66 / 0.66 | 1.90 / 2.09 | 125 / 127 |
| bgalA_p2.0 | 859 / 529 | 0.933 / 0.915 | 0.704 / 0.668 | 0.20 / 0.52 | 97.5 / 96.4 | 0.00 / 0.00 | 0.80 / 1.15 | 4.1 / 8.2 | 0.0032 / 0.0048 | 0.63 / 0.89 | 1.28 / 1.73 | 132 / 158 |
| slc_p2.0 | 383 / 371 | 0.797 / 0.771 | 0.530 / 0.494 | 0.89 / 1.00 | 98.2 / 96.2 | 0.00 / 0.00 | **1.65 / 0.95** | 6.8 / 12.2 | 0.0029 / 0.0043 | 0.64 / 0.93 | 1.54 / 1.86 | 125 / 147 |
| inx6_p2.0 | 585 / 366 | 0.797 / 0.752 | 0.459 / 0.420 | 0.77 / 1.13 | 94.1 / 90.7 | **0.24 / 0.04** | 2.45 / 2.81 | 7.8 / 12.6 | 0.0033 / 0.0054 | 0.75 / 1.03 | 2.12 / 2.48 | 136 / 167 |
| inx6_af | 686 / 654 | 0.741 / 0.672 | 0.366 / 0.314 | 1.68 / 1.88 | 98.5 / 97.6 | 0.00 / 0.07 | 1.50 / 1.61 | 6.9 / 10.6 | 0.0029 / 0.0038 | 0.66 / 0.77 | 1.51 / 1.79 | 210 / 201 |
| slc_af | 383 / 330 | 0.567 / 0.511 | 0.344 / 0.289 | **6.44 / 6.43** | **96.8 / 98.3** | 0.00 / 0.00 | **1.68 / 0.28** | **9.3 / 7.8** | 0.0037 / 0.0031 | 0.68 / 0.68 | **1.86 / 1.43** | 162 / 156 |
| slc_afsplit | 390 / 346 | 0.820 / 0.796 | 0.504 / 0.482 | 1.78 / 1.81 | 98.0 / 96.8 | **0.25 / 0.00** | **2.23 / 1.40** | 7.2 / 11.0 | 0.0031 / 0.0038 | 0.66 / 0.67 | 1.66 / 1.87 | 180 / 174 |
| gdh_p2.0 | 958 / 974 | 0.866 / 0.831 | 0.585 / 0.532 | 0.82 / 1.05 | 98.0 / 97.1 | 0.00 / 0.00 | 1.57 / 2.05 | 7.0 / 14.3 | 0.0044 / 0.0062 | 0.69 / 1.06 | 1.53 / 2.06 | 230 / 240 |
| spike_dep | 1101 / 1751 | **0.765 / 0.771** | **0.512 / 0.513** | **0.28 / 0.21** | 97.5 / 97.4 | 0.00 / 0.00 | **1.92 / 1.64** | **6.2 / 6.0** | 0.0039 / 0.0037 | 0.77 / 0.68 | **1.65 / 1.61** | 202 / 204 |
| spike_p1.0 | 1076 / 39 | 0.762 / - | 0.500 / - | 0.50 / - | 97.4 / - | 0.04 / - | 1.80 / - | 6.6 / - | 0.0037 / - | 0.78 / - | 1.67 / - | 208 / - |
| ribozyme_p1.0 | 282 / 423 | **0.855 / 0.863** | 0.487 / 0.482 | 0.81 / 0.86 | 0.0 / 0.0 | 0.00 / 0.00 | 0.00 / 0.00 | **7.9 / 7.0** | 0.0080 / 0.0074 | 0.76 / 0.93 | **2.58 / 2.53** | 273 / 292 |

- **Quality:** the workflow gained most from poor starts at this resolution range (bgalA_p2.0 Cα 0.20 vs 0.52 Å, INX-6 p2.0 0.77 vs 1.13 Å, gdh_p2.0 0.82 vs 1.05 Å, Q up to +0.05). From deposited models it changes little and is sometimes slightly worse (bgalA_dep, spike_dep).
- **Worse:** slc_af (a wrong conformation either way): clash 9.3 vs 7.8, MolProbity 1.86 vs 1.43. ribozyme_p1.0: clash 7.9 vs 7.0, CC_mask 0.855 vs 0.863.
- **Celeris's better geometry does not survive Phenix:** clashscore goes from 2 - 3 back to Phenix's 4 - 9, MolProbity from about 1.1 to 1.3 - 2.6.
- **Time:** Phenix ran 240 - 1060 s on the Celeris output.

## Acceptance criteria set before the runs, deposited cases

| Criterion | beta-gal (bgalfull) | INX-6 | SLC19A3 |
|---|---|---|---|
| bonds <= 0.01, angles <= 1.2 | pass 0.0064 / 1.13 | pass 0.0080 / 1.02 | pass 0.0067 / 0.97 |
| Rama out <= Phenix + 0.2 | pass 0.20 vs 0.00 | **fail 1.05 vs 0.00** | pass 0.20 vs 0.00 |
| rotamer out <= 3 % | pass 0.00 | pass 0.00 | pass 0.00 |
| clash <= Phenix + 2 | pass 1.97 vs 3.63 | pass 3.49 vs 7.01 | pass 1.64 vs 5.67 |
| MolProbity <= Phenix + 0.25 | pass 0.97 vs 1.21 | pass 1.57 vs 2.09 | pass 0.92 vs 1.73 |
| CC_mask >= Phenix - 0.01 | **fail 0.915 vs 0.935** | pass 0.837 vs 0.818 | **fail 0.823 vs 0.835** |
| Q >= Phenix - 0.01 | pass 0.700 vs 0.710 | pass 0.489 vs 0.487 | pass 0.576 vs 0.580 |
| work - free <= Phenix | pass (bgalA) | not tested, no half maps | pass |

- **Recovery:** fails, 2 of 6 at or below Phenix (needs 5). INX-6 1 Å and 2 Å are better; beta-gal 0.32 / 0.64 vs 0.15 / 0.52 Å and SLC19A3 0.37 / 1.14 vs 0.28 / 1.00 Å are worse. With 1000 iterations per level the same tight geometry reaches 0.194 Å (bonds 0.0057 Å), so the larger part of the gap is the number of iterations ([model-refine-benchmark.md](model-refine-benchmark.md), "Where the test run trailed Phenix").
- **60 s at 33k atoms on 12 GB:** 39.8 s on the 5090 limited to 12 GB by `CELERIS_VRAM_GB`, 91.5 s on an RTX A5000 under the same limit. It fits in memory; the time passes only on the fast card. No real 12 GB card was tried.

## Tuning set (not results): Celeris / Phenix

| Case | Wall s | CC_mask | Q | Cα (Å) | Rama fav | Rama out | Rot out | Clash | Bonds | Angles | MolProbity | B max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| aldolase_dep | 36 / 407 | 0.884 / 0.884 | **0.625 / 0.644** | 0.14 / 0.16 | 98.3 / 96.5 | 0.00 / 0.00 | 0.36 / 1.98 | 3.2 / 4.2 | 0.0059 / 0.0055 | 1.05 / 0.66 | 1.11 / 1.66 | 136 / 144 |
| aldolase_p1.0 | 30 / 413 | **0.863 / 0.874** | **0.574 / 0.621** | **0.61 / 0.44** | 98.5 / 96.4 | 0.00 / 0.00 | 0.18 / 1.80 | 2.2 / 6.1 | 0.0042 / 0.0057 | 0.97 / 0.85 | 1.00 / 1.77 | 270 / 159 |
| aldolase_p2.0 | 28 / 653 | 0.859 / 0.850 | **0.544 / 0.557** | **1.21 / 1.20** | 98.7 / 95.8 | 0.00 / 0.07 | 0.36 / 1.44 | 3.2 / 9.1 | 0.0058 / 0.0040 | 1.07 / 0.84 | 1.11 / 1.89 | 290 / 210 |
| hcn1_dep | 36 / 316 | 0.839 / 0.825 | 0.473 / 0.471 | **0.24 / 0.22** | 98.1 / 97.8 | **0.42 / 0.00** | 0.00 / 1.72 | 2.9 / 6.8 | 0.0079 / 0.0026 | 0.96 / 0.61 | 1.08 / 1.59 | 210 / 142 |
| hcn1_p1.0 | 51 / 324 | 0.834 / 0.818 | 0.465 / 0.463 | 0.50 / 0.54 | 97.3 / 97.1 | **0.42 / 0.05** | 0.00 / 2.84 | 3.2 / 10.5 | 0.0077 / 0.0039 | 0.97 / 0.82 | 1.24 / 2.05 | 215 / 141 |
| hcn1_p2.0 | 50 / 505 | 0.800 / 0.751 | 0.415 / 0.389 | 1.12 / 1.36 | **97.0 / 97.4** | **0.53 / 0.00** | 0.22 / 2.01 | 3.5 / 12.0 | 0.0058 / 0.0037 | 0.89 / 0.87 | 1.32 / 1.94 | 290 / 181 |
| trpv1_dep | 54 / 399 | **0.743 / 0.789** | **0.315 / 0.316** | 0.38 / 0.38 | 97.4 / 95.1 | **0.17 / 0.04** | 0.00 / 3.60 | 4.3 / 16.4 | 0.0058 / 0.0037 | 0.98 / 0.88 | 1.34 / 2.48 | 299 / 1000 |
| trpv1_p1.0 | 34 / 598 | **0.736 / 0.792** | **0.305 / 0.321** | **0.86 / 0.85** | 97.5 / 93.8 | **0.35 / 0.17** | 0.25 / 3.50 | 4.3 / 18.1 | 0.0059 / 0.0049 | 1.01 / 1.05 | 1.32 / 2.58 | 299 / 1000 |
| trpv1_p2.0 | 52 / 628 | **0.725 / 0.771** | **0.289 / 0.298** | 1.50 / 1.52 | 97.6 / 93.9 | **0.48 / 0.09** | 0.10 / 3.04 | 4.7 / 17.7 | 0.0059 / 0.0040 | 1.01 / 1.04 | 1.32 / 2.52 | 299 / 1002 |

TRPV1's CC_mask gap (94 %) is the B bound: the same coordinates with B allowed to 1000 read CC_mask 0.788 against Phenix's 0.789 (Phenix's B reaches 1000 there, Celeris's stopped at the bound of 300 used here; the job's default `b_max` is 999).
Aldolase perturbed: 0.61 vs 0.44 Å and Q 92 % show the same convergence gap as the held-out high-resolution cases.

## The clashscore Celeris reports against phenix.clashscore

The clash columns above are MolProbity's. ModelValidate, the RefineModel page and the model editor report the clashscore of `modelh` (hydrogens by Reduce's rules, contacts by Probe's). Phenix 2.1-6048 (Reduce 4.16.250520, Probe 2.26.021123) was run on the same files with `phenix.clashscore` defaults.

- **Against phenix.molprobity 2.1 on 1,050 released cryo-EM models** (at most 6 Å and 150,000 atoms; 600 drawn at random
  and 150 each with nucleic acid, glycans or a metal, fixed seed; record
  [hydrogen-check-em.json](../records/data/hydrogen-check-em.json)): with each program's own hydrogens the clashscore
  differs from Phenix's by +0.004 ± 0.125 (r 0.9999; within 0.5 for 99.2 % of the models, largest difference 1.87); on
  Reduce's hydrogens the two clash lists share 474,168 pairs, with 40 pairs only in the Celeris list and 16 only in
  Phenix's.
- **On the 19 entries of the model benchmark** ([model-benchmark](../records/benchmarks/model-benchmark.md)),
  ModelValidate's clashscore agreed with MolProbity's within tolerance on all 19 (largest difference 0.11; the Celeris
  0.4.4 manuscript, Supplementary Note 20).
- **Against `phenix.clashscore`** on a further 160 deposited cryo-EM entries (1.5 - 4.5 Å; `scripts/hydrogen_check.py
  select` strata) and on RefineModel's outputs for 3J5P, 5VY5 and 6CVM chain A, the remaining differences were hydroxyl
  and NH3+ orientations and His tautomers that Reduce's search chooses otherwise, and hydrogen counts on a few ligands.

## What these runs did not validate

- Only NAG-ASN, BETA1-4 and disulfide links and RNA were exercised on real maps. **DNA, O-links, alpha links, sialic acid, fucose, modified residues were not** (library entries exist; the tests check that they load). No DNA case was run.
- In these runs a ligand with no library entry kept only its input geometry (PTQ in bgallig), and the geostd library used here had no entry for 1MG, T6A, MAL, TRE, SUC, GTP, GDP, GSP, CMP, DGT, HEM, HEC, B12 or the link ACE_C-N. The RefineModel job restrains such a residue to a dictionary supplied with the job (`ligand_restraints`) or to the ideal geometry of its PDB Chemical Component Dictionary entry when that entry is available and at least half of its heavy atoms carry the entry's atom names, and otherwise to its input geometry (wiki page RefineModel).
- Sugar quality was judged only by bonds and angles against the library: no check of ring conformations (Cremer-Pople puckering) or of anomeric configuration and linkage chemistry. RNA by bonds, angles and delta range: no RNA suite or MolProbity pucker numbers.
- The contact and Ramachandran counts of `restraints.validate` are the refinement's own: its contact count (`contact_score_riding`: pairs of heavy atoms and riding hydrogens overlapping by 0.4 Å or more with the restraints' radii, per 1000 positions) is not a clashscore. On 11 deposited models it read a median 1.23 times MolProbity's clashscore (r 0.993; 6.27 for 1CRN, whose clashscore is 0.00), and in the runs above it read 0 where MolProbity read 2-4. It guides the weight trials only, as a difference between trials of one model. Judge by MolProbity.
- No NCS or symmetry restraints: copies were refined independently (the job's `ncs` and `symmetry` settings are off by default; [model-refine-ncs.md](model-refine-ncs.md)). No hydrogens written, input hydrogens dropped. Waters and ions are only tethered to their input positions, with no coordination chemistry.
- The numbers above call the refinement function directly, not through the RefineModel job.
- Only NVIDIA cards.

## Library provenance (these runs)

`celeris/restraint_data/`, no dependency at run time: geostd (BSD-style LBNL; upstream revision f4d21cc) and Top8000 grids from rlabduke/reference_data (CC-BY-4.0; upstream revision 5ee6875), with `SOURCES.json` and both licences. Nothing was taken from the Phenix install.
