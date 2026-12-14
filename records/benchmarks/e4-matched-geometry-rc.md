# RefineModel vs phenix.real_space_refine at matched geometry, and from a predicted model, at the release candidate (R9)

The E4 protocol (`e4-matched-geometry-2026-11.md`, pre-registration e4-matched-geometry-prereg-2026-11-30.json with its two
amendments) run again with the release branch's code, the 0.4.0 release candidate d69c56e0b: every Celeris arm again, the Phenix arms
(Phenix 2.1-6048) as E4 ran them. Data: `records/data/e4-matched-geometry-rc-2026-12-13.json` (the analyze record, same
structure as E4's; cases by anonymous ID) and `records/data/e4-matched-geometry-rc-calibration-2026-12-13.json` (the calibration entry's scores).

## Results

### (a) Matched geometry, half-map arm (primary)

| Reading (16 cases) | E4 (348ada74) | Release candidate (d69c56e0b) |
|---|---|---|
| Cases matched (protocol) | 14 of 16, every one in the cdl-off scan | **5 of 16** (4 cdl off, 1 cdl on) |
| Verdict (pre-registered rule) | ahead: free FSC +0.019 (+0.004 to +0.086), 11 / 3 | **not decided** (11 of 16 unmatched, more than a third); on the 5: -0.006 (-0.016 to +0.308), 2 / 3 |
| Tolerances doubled (sensitivity) | 15 matched, +0.021 (+0.0157 to +0.0975), ahead | 8 matched, +0.017 (+0.009 to +0.099), 7 / 1, ahead |
| Matched or nearest geometry (post hoc, 16) | +0.019 (+0.003 to +0.072), ahead | +0.002 (-0.016 to +0.055), 8 / 8, tied |
| Both programs at their defaults (16) | +0.040 (+0.026 to +0.084), 16 / 0, ahead | +0.042 (+0.026 to +0.083), 16 / 0, ahead |
| MolProbity at the matched points (medians, Celeris vs Phenix) | bonds 0.0041 / 0.0040 A, angles 0.835 / 0.840 deg, clashscore 2.7 / 11.3 | (5 cases) bonds 0.0032 / 0.0043, angles 0.970 / 0.870, clashscore 2.4 / 15.5 |

Per case (cdl-off lowest weight 1.8 shown; "lowest angle" = the lowest MolProbity angle RMSD of any weight of either scan;
matched point = weight, free FSC, difference to Phenix, entry reading):

| EMDB | PDB | class | Phenix bond / angle / clash | Celeris cdl off w1.8 bond / angle / clash | lowest angle | E4 matched point | RC matched point |
|---|---|---|---|---|---|---|---|
| 55790 | 9TCC | symmetric | 0.0034 / 0.83 / 11.5 | 0.0052 / 0.92 / 2.83 | 0.92 | w7 0.5178 (+0.0116, ahead) | none |
| 59280 | 32ZB | symmetric | 0.0036 / 0.87 / 17.9 | 0.0031 / 0.94 / 1.49 | 0.94 | w10 0.4100 (+0.0218, ahead) | w3.5 0.3788 (-0.0094, behind) |
| 78594 | 37XD | symmetric | 0.0043 / 0.87 / 15.5 | 0.0031 / 0.95 / 1.31 | 0.95 | w10 0.4242 (+0.0157, ahead) | w2.5 0.4029 (-0.0056, behind) |
| 66161 | 9WQ7 | protein-DNA | 0.0094 / 0.82 / 11.2 | 0.0032 / 1.01 / 2.31 | 1.01 | w7 0.6030 (+0.0720, ahead) | none |
| 65908 | 9WDW | protein-DNA | 0.0048 / 0.91 / 8.4 | 0.0077 / 1.17 / 2.02 | 1.17 | w3.5 0.6807 (-0.0032, tied) | none |
| 69684 | 24ND | protein-RNA | 0.0276 / 0.85 / 14.8 | 0.0031 / 0.92 / 2.55 | 0.92 | w10 0.5915 (+0.0034, tied) | w2.5 0.5725 (-0.0156, behind) |
| 73296 | 9YPF | protein-RNA | 0.0031 / 0.67 / 13.7 | 0.0031 / 0.90 / 2.67 | 0.90 | w5 0.6264 (+0.0944, ahead) | none |
| 63852 | 9U4O | glycoprotein | 0.0028 / 0.66 / 6.2 | 0.0030 / 0.91 / 1.48 | 0.91 | w2.5 0.6624 (+0.0421, ahead) | none |
| 62474 | 9KOF | modified residue + ligand | 0.0038 / 0.89 / 14.1 | 0.0031 / 0.98 / 2.77 | 0.98 | w10 0.4756 (+0.1007, ahead) | w2.5 0.4541 (+0.0792, ahead) |
| 65205 | 9VNA | membrane | 0.0350 / 1.93 / 46.4 | 0.0031 / 0.92 / 2.14 | 0.92 | w10 0.6768 (+0.3088, ahead) | w10 0.6764 (+0.3084, ahead) |
| 59066 | 32QB | membrane | 0.0027 / 0.64 / 7.8 | 0.0031 / 0.87 / 0.90 | 0.87 | w3.5 0.6020 (+0.0994, ahead) | none |
| 54064 | 9RMK | membrane | 0.0031 / 0.61 / 5.6 | 0.0031 / 0.91 / 2.13 | 0.91 | none | none |
| 67627 | 21FJ | soluble | 0.0290 / 0.98 / 3.2 | 0.0031 / 0.90 / 3.84 | 0.90 | w1.8 0.5732 (-0.0582, behind) | none |
| 66675 | 9XA3 | soluble | 0.0033 / 0.81 / 7.8 | 0.0030 / 0.92 / 2.62 | 0.92 | w7 0.4990 (+0.0163, ahead) | none |
| 72099 | 9Q0M | soluble | 0.0049 / 0.77 / 6.2 | 0.0031 / 1.02 / 2.03 | 1.02 | w5 0.7723 (-0.0184, behind) | none |
| 53967 | 9RHE | soluble | 0.0027 / 0.61 / 8.6 | 0.0030 / 0.99 / 0.34 | 0.99 | none | none |
Why cases no longer match: at this commit RefineModel's MolProbity angle RMSD is 0.15-0.28 deg higher than at E4's for
the same case, scan and weight (lowest over both scans 0.87-1.17 deg; Phenix's 0.61-0.98 deg, 9VNA 1.93), while bonds are lower (0.0030-0.0032 A on most cases); 21FJ fails on the clashscore (3.84 vs
3.2), 9TCC and 9WDW on bonds. The free-half-map FSC at the same weight is 0.006-0.013 higher than at E4. Cause: the
amino-acid restraint library changed between the two commits (39af1bd73: Celeris's own entries measured in PDB entries, sigma 1.5 x
the measured spread, in place of geostd's).

Times (one cluster GPU, half-map arm): per run median 94 s with cdl on and 83 s with cdl off (E4 80 / 80 s); the
six-weight cdl-off scan median 501 s over the 16 cases (E4 476 s over 16; 514 s over its 14 matched); at the 5 matched
points median 165 s, and the scan over those 5 cases 1001 s (not comparable with E4's 14).

### (a) Full-map arm (secondary)

2 of 14 matched (E4 8): not decided. The three cases with ligands that have no library entry are still unmatched (bond
RMSD 0.012-0.062 A at every weight). Doubled tolerances: 6 matched, +0.015 (-0.005 to +0.043), tied (E4: 11, ahead).

### (b) From a predicted model (15 entries)

| 15 entries | E4 | Release candidate |
|---|---|---|
| Within 3 A, Celeris (ModelFromSequence + RefineModel) / Phenix | 0.907 / 0.795; +0.021 (0.000 to +0.828), 10 / 4, tied | 0.907 / 0.795; +0.021 (0.000 to +0.835), 10 / 4, tied |
| Within 1 A | 0.847; +0.296 (+0.152 to +0.691), 12 / 2 | 0.844; +0.286 (+0.155 to +0.702), 12 / 2 |
| ModelFromSequence placed nothing | 2 of 15 | 2 of 15 (the same) |
| Both built (8): median difference within 3 A | +0.010 | +0.010 |
| Secondary route (FitModel + RefineModel), within 3 A | 0.941; +0.032 (0.000 to +0.366), tied; 3 placed wrongly | 0.941; +0.032 (0.000 to +0.366), tied; 3 placed wrongly |
| CC_mask on the 7 entries with Phenix's refined dock_and_rebuild model | 0.854 (Phenix 0.780) | 0.860 |
| MolProbity / clashscore / Ramachandran outliers (8 entries) | 1.01 / 2.3 / 0.00 % | 0.98 / 2.1 / 0.00 % |
| Wall time, 13 entries both timed (Celeris one GPU) | 289 s | 241 s |

### Calibration entry (SN 5 "Calibration"; one public entry outside the list)

cdl on: the angle RMSD stays >= 1.08 deg at weights 0.6-10 (E4 1.00). cdl off: 0.0031 A / 1.02 deg at weight 2.5,
0.0034 A / 1.09 deg at weight 5 (E4 0.0028 / 0.82 and 0.0033 / 0.87; Phenix 0.0036 / 0.85): at this commit no weight
of the calibration scan comes within the matching tolerances (E4: weight 5 did).

## Reading

- From predicted models nothing changed: the same fractions within 3 A (tied by the rule), Celeris closer within 1 A,
  the same failures.
- At the defaults Celeris's models still fit the free half map better than Phenix's on all 16 cases (+0.042).
- The matched-geometry comparison as pre-registered gives no result at the release: with the release's restraint
  library RefineModel's MolProbity angles stay above Phenix + 0.10 deg on 11 of 16 cases at every weight, so the
  protocol's matching fails there. With doubled tolerances (sensitivity) Celeris is ahead on 8 cases (+0.017). The
  E4 statement "at matched geometry +0.019, 14 of 16" holds for the E4 code, not for this one.
- Outside the protocol, the same library with sigma 1.0 x the measured spread brought the angles to E4's level on three
  of these cases and the calibration entry, and lowered the free FSC at the same weight by 0.013-0.023: the sigma trades
  MolProbity angles against the fit to the half map not used in refinement.

## How the release-candidate run was made (R9)

- Code: the 0.4.0 release candidate d69c56e0b (release branch). Harness scripts/model_matched_geometry.py and the scorer
  scripts/modelrefine_heldout.py at that commit; they equal the E4 run's but for comments and the `--bench-record`
  argument (the record that says which entries' half maps have the other hand, now given explicitly).
- Inputs: the E4 run's own files, unchanged: the 19-entry list, maps and half maps, deposited models, AlphaFold DB
  starts, perturbed starts, the predicted-model inputs (prediction, PAE, sequence). Phenix arms (real_space_refine,
  process_predicted_model + dock_and_rebuild, the post hoc real_space_refine of its models) are E4's models and scores,
  not run again (Phenix 2.1-6048, protocol).
- Celeris arms: every RefineModel of the protocol again - 30 cases (16 evaluable half-map cases, 14 full-map cases) x
  the cdl-on scan (default weight trials and 2.5, 3.5, 5, 7, 10, 14) and the cdl-off scan (1.8, 2.5, 3.5, 5, 7, 10); the
  15 predicted-model entries through ModelFromSequence + RefineModel and FitModel + RefineModel. One project per case and
  scan (so no two runs share a project). Same scorer, same matching rule, same bootstrap (seed 20261130, 10,000).
- GPUs: half-map arm and predicted arm on the cluster's RTX 4500 Ada (5 GPUs) and RTX PRO 4500 Blackwell (2 GPUs) -
  the card types of E4 (which also used RTX A5000); the full-map arm (start p1.0, secondary, its times not reported)
  partly also on RTX 2080 Ti (3 GPUs) and one RTX PRO 4000 Blackwell. Each run's card is in its run record (`gpu`).
- Scoring: Phenix 2.1-6048 (mtriage, molprobity, Q-score) on cluster nodes without timed GPU runs, one workstation for
  a part (scores checked identical to the cluster's on the same model, every field).
- Timing conditions: for the first 10 min, scoring processes ran on two cluster GPU nodes beside timed runs (then moved
  to a node without timed runs). Run times are as measured; the per-case table of run times is in the data file.
- Observed, not a deviation: full-map (p1.0) runs take 2-2.6x longer at this commit than at E4's (e.g. 9tcc cdl on
  default 413 vs 169 s); half-map runs take E4's times (32zb 85 vs 80 s, 9tcc 158 vs 150 s).

## Restraint library (why the geometry differs from E4)

Between E4's code (348ada74) and this commit, RefineModel's amino-acid restraint library was replaced (39af1bd73: own
entries measured in 1602 PDB entries, sigma 1.5 x the measured spread, instead of geostd's). At the same case, start,
scan and weight, MolProbity's angle RMSD of the refined models is 0.15-0.28 deg higher and the free-half-map FSC
0.006-0.013 higher than at E4. Calibration entry (SN 5): with cdl on the angle RMSD stays >= 1.08 deg at weights
0.6 - 10 (E4 1.00); with cdl off 0.0031 A / 1.02 deg at weight 2.5 and 0.0034 A / 1.09 deg at weight 5 (E4 0.0028 /
0.82, 0.0033 / 0.87; Phenix 0.0036 / 0.85): no weight of the calibration scan comes within the matching tolerances.
