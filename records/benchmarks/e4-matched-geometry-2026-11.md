# RefineModel vs phenix.real_space_refine at matched geometry, and from a predicted model (E4)

> FSC note: Celeris resolutions here from jobs with the job param `fsc_leakage` 1 / 2 are the leakage-corrected FSC (the headline); relion_postprocess reads up to 0.15 A finer in tight masks (its number: `resolution_relion_a` of the jobs that record it). Numbers below are as measured.

Response to an external review, point E4: (a) the earlier comparisons (records model-refine-heldout and
model-benchmark) set Celeris's models at looser geometry than Phenix's (bonds about 2x, angles about 1.6x);
compare at matched geometry. (b) a Phenix predicted-model route (process_predicted_model, dock_and_rebuild) against
Celeris's from the same prediction. Script `scripts/model_matched_geometry.py` (with `scripts/modelrefine_heldout.py
score`); pre-registration `records/data/e4-matched-geometry-prereg-2026-11-30.json` (committed a141f256
before any listed run, amendment 1 in 44d77e78); records `records/data/e4-matched-geometry-armA-2026-11-30.json` (arm A) and
`records/data/e4-matched-geometry-2026-11-30.json` (both arms, when arm B ends).

## Protocol (summary; the pre-registration is the full text)

- Entries: the 19 of `records/data/model-benchmark-list-2026-11-21.json` as they are (36 were expected; this list holds 19), case IDs
  E01 - E19 (seeded permutation, mapping private). Classes = the list's categories.
- Code: tag bench-2026-11-27 (348ada74); no later commit on main touches the model code. Phenix 2.1-6048.
- Arm A: the benchmark's start files. Primary: the half-map start (AlphaFold DB start where one exists, else the
  perturbed deposited model) refined against half map 1, scored against half map 2; secondary: the perturbed start
  against the full map. Phenix real_space_refine at its defaults (nproc 8). Celeris RefineModel at its defaults except
  the map weight, fixed at every blur level, scanned twice: cdl off (1.8, 2.5, 3.5, 5, 7, 10) and cdl on (2.5, 3.5, 5, 7,
  10, 14), plus the default weight trials for reference.
- Matching (phenix.molprobity): bonds <= Phenix + 0.001 A, angles <= + 0.10 deg, clashscore <= Phenix's, Ramachandran
  outliers <= + 0.10 points; the largest matching weight of the cdl-off scan, else of the cdl-on scan. Chosen on
  geometry only. Sensitivity: tolerances doubled.
- Verdict: median paired difference of free FSC (mtriage vs half map 2, mean over 1/(2d) - 1/d), 95 % bootstrap over
  entries; ahead / behind when the interval excludes 0, else tied. Per entry +-0.005; per class descriptive.
- Arm B: the AlphaFold DB model of one protein entity per entry (15 entries), its PAE, the prediction's sequence, the
  full map. Phenix: process_predicted_model then dock_and_rebuild. Celeris: ModelFromSequence (copies = the entity's
  deposited copies) then RefineModel (primary); FitModel then RefineModel (secondary). Primary metric: fraction of the
  deposited chain's residues with the model's C-alpha within 3 A (map frame, no superposition).

## Calibration (one entry outside the list)

With the job's default restraints (cdl on), MolProbity's angle RMSD did not fall below 1.00 deg at any map weight from
0.6 to 10 (Phenix 0.85 deg on the same start); with cdl off (geostd's fixed backbone targets) bonds and angles reached
Phenix's at weight 5 (0.0033 A / 0.87 deg vs 0.0036 A / 0.85 deg). The angle gap of the earlier comparisons is
therefore in large part the conformation-dependent targets, as MolProbity measures angles, not the map weight.

## Results

Celeris jobs on cluster GPUs (RTX 4500 Ada, RTX PRO 4500 Blackwell, RTX A5000; 4 CPU cores each), Phenix
real_space_refine on the 32-thread workstation (2 runs at once, nproc 8), external scoring on cluster CPU nodes and the
workstation (same Phenix version). Per-case values, curves and every summary: `records/data/e4-matched-geometry-2026-11-30.json` (arm A also
alone in `e4-matched-geometry-armA-2026-11-30.json`).

### (a) Matched geometry

**Half-map arm (primary).** 16 cases (19 entries less 2 with mirrored half maps and 1 that Phenix refused). 14 matched,
every one in the cdl-off scan (weights 1.8 - 10), which the protocol takes first. The cdl-on scan's MolProbity angles
stayed >= 0.90 deg: it matched 6 of the 16 cases (each with Phenix's angles >= 0.85 deg, each also matched with cdl off)
and neither unmatched case, so 8 of the 14 matches need cdl off. At the matched points Celeris's MolProbity geometry is
Phenix's within the tolerances: bonds 0.0041 vs 0.0040 A, angles 0.835 vs 0.840 deg (medians; paired, Celeris's angles
are higher by a median 0.055 deg, on 10 of 14), clashscore 2.7 vs 11.3.

| Matched cases (14) | Celeris | Phenix | Median difference | 95 % CI | C higher / lower |
|---|---|---|---|---|---|
| Free FSC (half 2), primary | 0.597 | 0.519 | +0.019 | +0.004 to +0.086 | 11 / 3 |
| Free CC_mask | 0.721 | 0.688 | +0.021 | -0.003 to +0.067 | 8 / 6 |
| Free Q | 0.483 | 0.449 | +0.015 | -0.006 to +0.031 | 8 / 6 |
| FSC work - free | 0.018 | 0.016 | -0.000 | -0.002 to +0.002 | 6 / 8 |
| CC_mask (full map) | 0.803 | 0.721 | +0.058 | +0.030 to +0.095 | 13 / 1 |
| MolProbity score | 1.06 | 1.96 | -0.835 | -1.10 to -0.64 | 0 / 14 |
| Rotamer outliers % | 0.31 | 2.005 | -1.585 | -2.040 to -1.155 | 0 / 14 |
| Wall time (s), one run | 85 | 285 | -211 | -305 to -128 | 0 / 14 |

Verdict (pre-registered rule): **ahead** on free FSC. The other free metrics point the same way but their intervals
reach 0. With the tolerances doubled: 15 matched, free FSC +0.021 (+0.0157 to +0.0975), free CC_mask +0.024 (+0.007 to
+0.067), free Q +0.017 (+0.005 to +0.036), all ahead. Matched or nearest (post hoc, 16 cases): +0.019 (+0.003 to
+0.072). At the defaults (geometry not matched): +0.040 (+0.026 to +0.084), 16 / 0; matching the geometry halves the
margin and removes the larger work - free gap (default +0.005, matched -0.000).

By class (descriptive, entry band +-0.005): ahead in symmetric (3 / 3), membrane (2 / 2), glycoprotein (1), modified
residue + ligand (1), protein-DNA (ahead, tied), protein-RNA (tied, ahead); **soluble mixed**: one ahead (+0.016), two
behind (-0.018; -0.058, the latter matched only at weight 1.8 because Phenix's clashscore there is 3.2 and Celeris's
exceeded it at every larger weight). Unmatched (2, membrane and soluble): angles 0.73 / 0.86 deg at the lowest weight vs
Phenix 0.61 / 0.61.

Time (the 14 matched cases, medians): Celeris's run at the matched weight 85 s (one GPU) against Phenix's 285 s wall /
581 s CPU; finding the weight took a scan, 514 s for the 6 cdl-off runs. Phenix's own weight search is inside its 285 s.

**Full-map arm (secondary, CC_mask).** 14 cases, 8 matched: verdict **not decided** (6 unmatched > 1/3). Unmatched:
three perturbed starts whose ligands Celeris's restraint library lacks (a sterol, inositol hexakisphosphate, Fe4S4
clusters): the perturbation broke their bonds and Celeris restrains such a ligand to its input geometry, so their bond
RMSD stays at 0.012 - 0.057 A at every weight (MolProbity's worst bonds are all in those ligands); three others just
over the limits (largest excess 0.4, 0.6 and 1.0 tolerance). With doubled tolerances (11 cases) CC_mask +0.019 (+0.001 to +0.039),
ahead; matched or nearest (post hoc, 14): +0.0115 (-0.0046 to +0.0185), tied; at the defaults +0.029 (+0.012 to +0.044), 14 / 0.

### (b) From a predicted model

15 entries have an AlphaFold DB model of one protein entity covering >= 50 % of its deposited chain (4 have none). Same
inputs for both programs: the prediction, its PAE, its own sequence, the full map and its resolution.

| 15 entries | Celeris (ModelFromSequence + RefineModel) | Phenix (process_predicted_model + dock_and_rebuild) | Median difference | 95 % CI | C higher / lower |
|---|---|---|---|---|---|
| Deposited-chain residues with C-alpha within 3 A, primary | 0.907 | 0.795 | +0.021 | 0.000 to +0.828 | 10 / 4 |
| Within 1 A | 0.847 | 0.460 | +0.296 | +0.152 to +0.691 | 12 / 2 |
| Wall time (s), 13 entries both timed | 289 | 7,099 | -6,705 | -19,591 to -5,095 | 0 / 13 |

Verdict (pre-registered rule): **tied (no detectable difference)** on the primary metric - the interval's lower bound
is 0.000, not above it. Per entry (band +-0.02): Celeris ahead on 8, behind on 3, tied on 4. Failures count 0:
- Phenix wrote no model on 5 of 15: three runs stopped at the 6 h limit (one of them the retry of a run that had
  crashed, exit 139, at 205 GB), one was killed after 323 GB of memory and again on its retry, one crashed (exit 139)
  and was killed on its retry; dock_and_rebuild placed one more model
  entirely wrong (0 within 3 A). Its runs took 1,635 - 21,600 s (median 6,618 s wall; CPU on 8 cores median 11,092 s over the 12 runs that ended, the
  3 timeouts' CPU time not recorded).
- Celeris's ModelFromSequence placed nothing on 2 of 15 (both single-copy maps: "another site fits them about as
  well"); one of them is the entry where Phenix also failed, on the other Phenix placed 0.979 within 3 A.
On the 8 entries where both programs built a model (post hoc) the median difference is +0.010 (3 ahead, 2 behind).

The secondary Celeris route (FitModel + RefineModel, the guide's route for a predicted model) gives within 3 A 0.941,
+0.032 (0.000 to +0.366), 10 / 2, also tied by the rule; it placed the prediction wrongly (0 within 3 A) on 3 entries.

Map fit and geometry: dock_and_rebuild's models carry B factors in the thousands, so their CC_mask is about 0 (median
-0.015); after real_space_refine of each (post hoc, amendment 2; 9 entries) CC_mask 0.780, against Celeris's 0.854 on
the 7 of them with a ModelFromSequence model (dock_and_rebuild's refined models: 0.780 on those 7 too). MolProbity 1.01 vs 1.61, clashscore 2.3 vs 6.3, Ramachandran outliers 0.00 vs 0.93 % (8 entries with
both models).

## Reading

- (a) At matched MolProbity geometry (bonds, angles, clashscore, Ramachandran outliers), from AlphaFold DB or perturbed
  starts refined against half map 1, Celeris's models fit the other half map better than phenix.real_space_refine's:
  free FSC +0.019 (95 % CI +0.004 to +0.086) on 14 of 16 cases, about half the margin at the defaults (+0.040), and no
  larger work - free gap. It holds in 6 of 7 structure classes; soluble proteins are mixed (2 of 3 behind).
- Matching needed `cdl` off on 8 of the 14 matched cases: with the conformation-dependent targets RefineModel's MolProbity angle RMSD does not fall
  below about 0.9 deg at any weight, while Phenix reads 0.6 - 0.9 on most cases. With `cdl` off Celeris's MolProbity angles track the
  weight and reach Phenix's. The earlier comparisons' looser angles were mostly that target choice.
- On the full map from perturbed starts no verdict: 6 of 14 cases could not be matched, 3 because ligands without a
  library entry stay broken (Celeris restrains them to the perturbed input geometry).
- (b) From a predicted model the two routes place about the same fraction of residues within 3 A (tied by the rule);
  Celeris's models are closer within 1 A, fit the map better and took minutes instead of hours; dock_and_rebuild
  failed on 5 of 15 entries at its defaults with 8 cores, ModelFromSequence on 2.

What the preprint can say: at matched geometry RefineModel's models still fit the free half map better (median free
FSC +0.019, 14 matched cases of 16, 95 % CI +0.004 to +0.086), with the angle targets (`cdl` off) as the condition;
from AlphaFold DB predictions no difference was detected in residues placed within 3 A, with both programs failing on
some entries.

## Run notes

- The cluster was unreachable for about an hour (its jobs kept running). Meanwhile a copy of the scans was
  started on the second workstation's RTX 5090 (5 cases finished there, the first workstation's GPUs being needed for
  another benchmark); the cluster's complete set arrived first and every Celeris number of arm A is from it. The second
  workstation's duplicate runs are not used.
- The Phenix real_space_refine runs shared their workstation with other users' jobs (load average 5 - 130 during the
  runs); each record has wall time, CPU time and the load average before and after.
- dock_and_rebuild ran on cluster CPU nodes (8 slots, one host) after the first calibration run was killed on the
  shared workstation; the first attempts peaked at 323 GB and 205 GB of memory on two multi-copy maps. Three runs whose
  6 h limit had passed kept their cluster slots (the limit stopped the wrapper, not Phenix's children) until stopped by
  hand hours later; their records say timeout.
- Amendment 2 (its text gives a time a few minutes after its commit) states that it was recorded before the
  dock_and_rebuild retries ran. Two of the three retries were submitted 14 s before that commit; the third (the entry
  whose first attempt crashed, exit 139, and whose retry was killed, exit 137) about 1.5 h before it. All three wrote no model on
  either attempt, so the primary metric (0 within 3 A for each) does not depend on the retry rule; only their wall times
  (the retry's) do.
- Not done: Phenix with its weight scanned to Celeris's geometry (the other direction of matching); a predicted-model
  run of Phenix with more cores or memory than the 8-core nodes; arm A from the AlphaFold DB start against the full map.
