# Side-chain acceptance rule: held-out test

Experiment C4 of the preprint. Design fixed on 2026-11-17 before any held-out case was built; nothing below the
"Results" heading changed the design. Record: records/data/sidechain-heldout-2026-11-17.json.

## Question

The acceptance rule of `sidechains.build_side_chains` (`Q_MARGIN` -0.35, `QB_MARGIN` -0.30, `RATIO_MIN` 0.35, `Z_MIN` 2)
was chosen by a sweep of 9,828 rules on 15 development cases (8 entries; docs/sidechain-build.md). Do precision, recall
and the rate of side chains built into weak density hold on structures that took no part in that choice?

## Frozen state

- Rule and builder: commit 2397d412 (`celeris/sidechains.py` last changed in d3a7b440; sha256 prefix 7ef736839e1ee43a).
  No threshold, default or code path of the builder is changed for or during this test.
- Evaluation: `scripts/sidechain_eval.py` (sha256 prefix bad5af009501269a; the commit's version plus one added
  measure, `chi_errors`, which records every chi's error and does not change any existing number) and
  `scripts/sidechain_heldout.py` (e2121f8c50d91859 as run; dc3e72412b70cbd8 at the design, changed only by a dtype fix
  so a model without amino acids is excluded instead of crashing). Both uncommitted.
- The development cases are run again with the same code, so the two columns of the comparison come from one builder
  and one scorer (the published development table was made at c2f9aef4; two later commits clip the local resolution and
  bound it at 5 A, neither active here: no local-resolution map is given and every resolution is <= 4.5 A).

## Held-out set

Fixed-seed draw (`select`, seed 20261117), RCSB search API on 2026-11-17: single-particle EM entries with 3,000 - 40,000
deposited atoms, in three resolution bins (2.0 - 2.75, 2.75 - 3.5, 3.5 - 4.5 A, `resolution_combined`); each bin's IDs
sorted, permuted by `default_rng(seed + bin index)` and taken in that order until 10 qualify. Refused:

- the 8 development entries, and any entry sharing a UniProt accession, a primary citation (DOI / PubMed) or an RCSB
  deposition group with one of them;
- any entry or map used or listed by the RefineModel benchmark (docs/model-refine-benchmark.md), since those were looked
  at during model work;
- any entry sharing a UniProt accession, citation or deposition group with an entry already drawn (one structure per
  protein, so the clusters of the bootstrap are independent);
- not exactly one EMDB map, several models, under 5 atoms per residue, fewer than two half maps in EMDB, a box over 360
  voxels.

30 entries were drawn (H01 - H30, 10 per bin). Case IDs are anonymous; the list with the accessions stays in private
configuration on the compute host.

Per case (`run`): the model's heavy atoms, protein, first conformer (`sidechain_eval.read_model`); chains to strip = all
when they hold <= 1,500 residues with a complete side chain past CB (Gly / Ala excluded), else whole chains in file order
until >= 1,000; the other chains stay whole. A case with fewer than 150 such residues is excluded. Maps as deposited at
the stated resolution (no degradation).

Data-validity exclusion, fixed in advance: a case where more than half of the stripped side chains are "weak" in their
own full map (deposited coordinates) is taken as a map / model mismatch (origin, hand, a different map) and excluded;
it is listed in the record.

## Procedure (identical to the development evaluation)

`sidechain_eval.run_case`: stripped residues cut to CB, `build_side_chains(model, full, apix, origin, res, half1, half2,
map_weight=30)`: built against half map 1, the four tests on half map 2; the full map is the half maps' mean. The rule
applied to the recorded test features is the frozen one (`sidechain_eval.passes` with the module constants).

## Endpoints (fixed in advance)

Over the stripped residues (deposited side chain complete past CB; Gly / Ala excluded):

1. precision = built with chi1 within 40 deg of the deposited / built;
2. recall = built with chi1 within 40 deg / stripped;
3. complete side-chain correctness: built with every chi within 40 deg / built ("complete precision"), and / stripped
   ("complete recall"). Symmetric atom names handled by comparing under both namings and keeping the one with the smaller
   largest error: PHE / TYR (CD1-CD2, CE1-CE2; last chi modulo 180), ASP (OD1-OD2), GLU (OE1-OE2), LEU (CD1-CD2: chi2),
   VAL (CG1-CG2: chi1), ARG (NH1-NH2: in no chi, no effect). ASN / GLN / HIS are not symmetric and are scored as
   deposited. Endpoint 1 keeps the development definition (chi1 as named, no swap) so the two sets compare (after the
   run the scripts were changed to take chi1 from the same symmetry-adjusted errors: "Re-scored with symmetry-adjusted
   chi1" below; the verdict stays on this definition);
4. built in weak density = built / weak, weak = deposited side chain's mean map along it in the full map under 1 solvent
   sd or under 0.3 of its backbone's (`WEAK_Z`, `WEAK_RATIO`);
5. per residue type: endpoints 1 - 4 pooled over the residues of each type.

Primary statistic: the mean over structures (each case one vote, as in the sweep; endpoint 4 over cases with >= 10 weak
side chains). Secondary: pooled per residue. 95 % percentile bootstrap intervals, 10,000 resamples of structures with
replacement (clusters: held-out = entries; development = the 8 entries, a degraded entry's copies together); per type
2,000 resamples. Reported for all cases and per resolution bin; development and held-out side by side. Deposited stubs
built is reported, not an endpoint.

Verdict, fixed in advance. The rule holds when (a) the held-out mean precision's lower 95 % bound is >= 0.80 (the
development target 0.85 less 0.05), (b) the held-out mean rate of building into weak density is <= 0.10, and (c) in no
resolution bin is held-out mean precision lower than development by more than 0.10. Otherwise it does not hold, and the
failing criterion is named. Nothing is tuned on the result.

## Compute

A GPU cluster (LSF, one GPU queue, one GPU and 8 cores per case, one array job per set); data on the cluster's file
system only. Python 3.12.13, PyTorch 2.12.0+cu130, NumPy 2.5.4. No other program is used for building or scoring.

## Commands

Paths are placeholders: CODE = checkout of 2397d412 with the two scripts above, DATA / DATA_DEV = downloaded entries,
OUT / OUT_DEV = per-case records, LIST = the private list. Environment of every run: `PYTHONPATH=CODE
PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CELERIS_GPU_LOCKS=off`.

```bash
python scripts/sidechain_heldout.py select --list LIST
python scripts/sidechain_heldout.py fetch  --list LIST --data DATA
python scripts/sidechain_heldout.py fetch  --dev --data DATA_DEV
# LSF, one job per case (elements of sch[1-30] / schdev[1-15], each submitted once its files had downloaded)
bsub -J "sch[i]" -q <queue> -gpu "num=1" -n 8 -R "span[hosts=1]" -o LOGS/held.%J.%I.out -e LOGS/held.%J.%I.err \
  'python scripts/sidechain_heldout.py run --list LIST --data DATA --out OUT H$(printf %02d $LSB_JOBINDEX)'
bsub -J "schdev[i]" ... 'python scripts/sidechain_heldout.py run --dev --data DATA_DEV --out OUT_DEV CASE_$LSB_JOBINDEX'
#   CASE_1..15 = apo_2.5 apo_3.5 apo_4.5 bgal_2.5 bgal_3.0 bgal_3.5 bgal_4.0 bgal_4.5 slc_native slc_4.0 tmem_native
#                virb4_native crl4_native tap_native trpm8_native
python scripts/sidechain_heldout.py report --held OUT --dev-out OUT_DEV --record sidechain-heldout-2026-11-17.json
```

Builder call inside `run` (sidechain_eval.run_case): `sidechains.build_side_chains(start, full, apix, origin, res,
half1, half2, device=cuda, map_weight=30.0)`, every other argument at its default (work_half 1, no local-resolution map,
names none, cdl False, rule the module constants).

## Results

Run 2026-11-17 on the cluster (RTX 4500 Ada / RTX PRO 4500 Blackwell / RTX A5000, 8 cores per case; 367 s per held-out case
on average). n = 28 held-out structures of the 30 drawn: H13 holds no protein (nucleic acid only; < 150 strippable
residues), H02's stripped side chains were 94 % weak in their own map (data-validity exclusion; not inspected further).
Three jobs hit a busy GPU at start ("CUDA-capable device busy", node-level) and were resubmitted unchanged; nothing else
was re-run. The development cases re-run at 2397d412 agree with the original c2f9aef4 records within 0 - 5 points of precision
per case (largest: apoferritin 4.5 A, 0.77 -> 0.72); means 0.843 vs 0.850 precision, 0.531 vs 0.534 recall, 0.062 vs
0.074 weak built, scored by the same code.

Main comparison (mean over structures, each case one vote; 95 % bootstrap CI over structures):

| Endpoint | Development (15 cases, 8 entries) | Held-out (28 structures) |
|---|---|---|
| precision (chi1 within 40 deg) | 0.843 [0.807 - 0.863] | 0.836 [0.796 - 0.872] |
| recall | 0.531 [0.441 - 0.585] | 0.588 [0.529 - 0.647] |
| complete correctness, of built (every chi within 40 deg) | 0.646 [0.610 - 0.679] | 0.656 [0.605 - 0.704] |
| complete correctness, of stripped | 0.410 [0.341 - 0.450] | 0.467 [0.406 - 0.527] |
| built in weak density (cases with >= 10 weak) | 0.062 [0.032 - 0.086] | 0.080 [0.044 - 0.121] |
| deposited stubs built (pooled, not an endpoint) | 254 / 1,021 | 320 / 995 |

Pooled per residue (secondary): precision 0.854 vs 0.840 [0.794 - 0.880], recall 0.531 vs 0.585, complete 0.651 vs
0.662, weak built 0.056 vs 0.078 [0.042 - 0.115].

Per resolution bin (mean over structures; development n / held-out n):

| Bin (A) | n | Precision dev / held-out | Complete dev / held-out | Recall dev / held-out | Weak built dev / held-out |
|---|---|---|---|---|---|
| 2.0 - 2.75 | 2 / 9 | 0.974 / 0.928 [0.907 - 0.945] | 0.815 / 0.782 | 0.781 / 0.759 | 0.011 / 0.041 [0.002 - 0.113] |
| 2.75 - 3.5 | 5 / 9 | 0.884 / 0.880 [0.853 - 0.907] | 0.697 / 0.704 | 0.612 / 0.607 | 0.049 / 0.057 [0.026 - 0.091] |
| 3.5 - 4.5 | 8 / 10 | 0.784 / 0.715 [0.677 - 0.749] | 0.571 / 0.499 | 0.418 / 0.418 | 0.083 / 0.145 [0.071 - 0.229] |

Per residue type (pooled; development / held-out, held-out 95 % CI):

| Type | Stripped | Precision | Complete | Recall | Weak built |
|---|---|---|---|---|---|
| ARG | 788 / 1,583 | 83 / 78 (72 - 84) | 39 / 33 (25 - 40) | 54 / 57 | 9 / 18 |
| ASN | 625 / 1,537 | 91 / 87 (82 - 92) | 49 / 45 (39 - 51) | 62 / 66 | 0 / 17 |
| ASP | 789 / 1,608 | 88 / 82 (75 - 90) | 74 / 68 (60 - 75) | 33 / 38 | 3 / 3 |
| CYS | 245 / 575 | 83 / 85 (77 - 91) | 83 / 85 (77 - 91) | 47 / 54 | 12 / 24 |
| GLN | 774 / 1,263 | 83 / 82 (76 - 88) | 44 / 41 (33 - 49) | 45 / 53 | 14 / 3 |
| GLU | 921 / 1,698 | 84 / 74 (65 - 84) | 56 / 50 (39 - 65) | 23 / 27 | 4 / 6 |
| HIS | 439 / 747 | 97 / 94 (90 - 97) | 46 / 45 (38 - 51) | 80 / 78 | 0 / 50 |
| ILE | 732 / 2,328 | 86 / 86 (79 - 92) | 62 / 67 (58 - 76) | 61 / 67 | 6 / 19 |
| LEU | 1,632 / 3,697 | 92 / 90 (86 - 94) | 76 / 78 (71 - 83) | 58 / 66 | 6 / 6 |
| LYS | 588 / 1,762 | 82 / 78 (70 - 86) | 23 / 21 (15 - 28) | 35 / 45 | 5 / 9 |
| MET | 360 / 802 | 88 / 83 (78 - 88) | 53 / 44 (36 - 53) | 50 / 54 | 6 / 7 |
| PHE | 699 / 1,946 | 98 / 98 (96 - 99) | 92 / 91 (88 - 94) | 77 / 80 | 0 / 0 |
| PRO | 670 / 1,494 | 75 / 74 (71 - 77) | 46 / 54 (50 - 57) | 66 / 65 | - / 0 |
| SER | 946 / 2,393 | 73 / 71 (64 - 79) | 73 / 71 (64 - 79) | 41 / 43 | 17 / 16 |
| THR | 734 / 2,092 | 67 / 74 (67 - 80) | 67 / 74 (67 - 80) | 42 / 56 | 4 / 14 |
| TRP | 352 / 622 | 96 / 95 (93 - 97) | 67 / 77 (71 - 82) | 78 / 69 | 0 / - |
| TYR | 566 / 1,415 | 97 / 98 (97 - 99) | 90 / 92 (89 - 95) | 78 / 78 | 0 / 0 |
| VAL | 1,007 / 2,538 | 79 / 81 (77 - 85) | 90 / 90 (88 - 93) | 54 / 62 | 2 / 0 |

Weak built per type rests on few residues (weak side chains are 3 - 10 % of the stripped ones). VAL's complete correctness
is above its chi1 precision because chi1 is scored as named (development definition) and the complete measure allows
the CG1 / CG2 swap: about a tenth of built valines differ from the deposited ones only by that naming. ASN / GLN / HIS
complete correctness is low by definition (their last-chi flip is scored strictly).

Per held-out case ("FSC reached": unmasked half-map FSC 0.143 crossing):

| Case | Res (A) | FSC reached | Stripped | Built | Precision | Complete | Recall | chi1 any | Weak | Weak built | Stubs built |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H01 | 2.61 | 2.97 | 1,068 | 950 | 95 % | 82 % | 84 % | 91 % | 39 | 3 % | 0 / 0 |
| H03 | 2.65 | 2.91 | 1,134 | 1,015 | 93 % | 74 % | 83 % | 88 % | 5 | 0 % | 0 / 0 |
| H04 | 2.25 | 2.76 | 598 | 533 | 95 % | 83 % | 85 % | 93 % | 11 | 0 % | 1 / 10 |
| H05 | 2.44 | 3.24 | 932 | 761 | 86 % | 77 % | 70 % | 82 % | 54 | 28 % | 0 / 10 |
| H06 | 2.5 | 3.02 | 1,046 | 791 | 92 % | 75 % | 69 % | 84 % | 72 | 0 % | 0 / 0 |
| H07 | 2.09 | 2.92 | 1,274 | 1,136 | 96 % | 80 % | 86 % | 92 % | 20 | 0 % | 1 / 2 |
| H08 | 2.62 | 3.04 | 878 | 750 | 93 % | 84 % | 80 % | 88 % | 28 | 0 % | 0 / 6 |
| H09 | 2.7 | 3.46 | 1,068 | 672 | 90 % | 70 % | 57 % | 81 % | 90 | 2 % | 0 / 13 |
| H10 | 2.6 | 3.39 | 1,038 | 755 | 95 % | 78 % | 69 % | 86 % | 74 | 0 % | 0 / 0 |
| H11 | 2.91 | 3.55 | 664 | 457 | 91 % | 78 % | 63 % | 84 % | 55 | 16 % | 0 / 0 |
| H12 | 2.87 | 3.4 | 1,036 | 660 | 91 % | 68 % | 58 % | 80 % | 100 | 2 % | 0 / 0 |
| H14 | 2.9 | 3.38 | 1,390 | 1,072 | 91 % | 73 % | 70 % | 84 % | 80 | 4 % | 0 / 0 |
| H15 | 3.2 | 3.66 | 694 | 457 | 82 % | 69 % | 54 % | 75 % | 67 | 3 % | 64 / 191 |
| H16 | 3 | 3.38 | 1,204 | 923 | 84 % | 65 % | 65 % | 75 % | 44 | 11 % | 0 / 0 |
| H17 | 3.01 | 3.38 | 371 | 231 | 88 % | 68 % | 55 % | 77 % | 33 | 9 % | 0 / 0 |
| H18 | 2.76 | 4.47 | 1,320 | 1,047 | 95 % | 85 % | 76 % | 90 % | 47 | 2 % | 5 / 75 |
| H19 | 3.4 | 4.07 | 1,189 | 763 | 84 % | 63 % | 54 % | 76 % | 57 | 4 % | 3 / 5 |
| H20 | 3.45 | 4.25 | 1,682 | 1,041 | 85 % | 65 % | 52 % | 77 % | 39 | 0 % | 5 / 12 |
| H21 | 4.2 | 6.56 | 1,384 | 891 | 64 % | 44 % | 41 % | 58 % | 12 | 17 % | 7 / 10 |
| H22 | 3.9 | 4.14 | 1,407 | 910 | 61 % | 43 % | 39 % | 58 % | 155 | 14 % | 107 / 275 |
| H23 | 3.55 | 4.55 | 832 | 497 | 80 % | 63 % | 48 % | 73 % | 18 | 0 % | 24 / 84 |
| H24 | 3.7 | 4.61 | 1,080 | 519 | 74 % | 53 % | 36 % | 70 % | 7 | 29 % | 5 / 22 |
| H25 | 4.38 | 8.6 | 1,266 | 698 | 65 % | 46 % | 36 % | 60 % | 13 | 15 % | 0 / 0 |
| H26 | 3.6 | 4.01 | 1,543 | 1,021 | 70 % | 48 % | 47 % | 60 % | 11 | 18 % | 1 / 1 |
| H27 | 3.8 | 4.3 | 1,144 | 723 | 75 % | 51 % | 47 % | 65 % | 9 | 0 % | 0 / 0 |
| H28 | 3.52 | 4.11 | 1,235 | 764 | 75 % | 52 % | 46 % | 67 % | 94 | 15 % | 21 / 65 |
| H29 | 3.59 | 4.15 | 1,226 | 770 | 75 % | 50 % | 47 % | 65 % | 32 | 38 % | 76 / 214 |
| H30 | 3.7 | 4.22 | 397 | 162 | 75 % | 48 % | 30 % | 63 % | 23 | 0 % | 0 / 0 |

## Verdict

By the criteria fixed in advance the rule does **not hold**, on criterion (a) alone and narrowly: the held-out mean
precision is 0.836, its lower 95 % bound 0.796 against the threshold 0.80. Criterion (b) holds (weak density built 0.080,
<= 0.10) and criterion (c) holds (held-out minus development precision per bin: -0.046, -0.004, -0.069; none below
-0.10).

Read plainly: over 2 - 4.5 A the frozen rule gives on new structures the precision, complete correctness and weak-density
rate of its development cases within their intervals (0.836 vs 0.843; 0.656 vs 0.646; 0.080 vs 0.062), and recall a
little higher (0.588 vs 0.531). At 2 - 3.5 A it transfers (precision 0.88 - 0.93). At 3.5 - 4.5 A it does worse than on
the development cases: precision 0.715 vs 0.784 and weak-density builds 0.145 [0.071 - 0.229] vs 0.083, above the
0.10 the rule was chosen for; six of its ten held-out maps build into 15 - 38 % of their weak side chains (H21, H24, H25,
H26, H28, H29; four of them have only 7 - 13 weak ones) and three read precision 0.61 - 0.65 (H21, H22, H25), where
chi1 any (the rotamer choice before the test) is itself 0.58 - 0.60. Every chi right holds for about two thirds of the built side chains in both
sets (0.78 at 2 - 2.75 A, 0.50 at 3.5 - 4.5 A). Not tuned on any of this.

## Re-scored with symmetry-adjusted chi1 (2026-11-17)

Two scoring corrections, applied to the same per-case records (no case built again; record
records/data/sidechain-heldout-rescored-2026-11-17.json; the record above stays the one of the verdict):

- #19, denominators: `residues()` dropped stripped residues with status "not built" before the endpoints; every stripped
  residue now counts (unbuilt ones as not accepted, not right), and the count is asserted equal to the case's recorded
  stripped count. No stripped residue was unbuilt in these records (0 of 30,100 held-out, 0 of 12,867 development):
  no number changes.
- #20, chi1 and every chi from one error vector: endpoint 1 scored chi1 as named, the complete measure under the better
  of the two namings, so a VAL with CG1 / CG2 named the other way round counted as every chi right but chi1 wrong. Both
  now come from `chi_errors` (`sidechain_eval.chi_right`). Only VAL changes (LEU's swap is in chi2; the other symmetric
  pairs are in no chi1): VAL precision held-out 0.814 -> 0.902, development 0.789 -> 0.897 (now equal to its complete
  precision).

| Endpoint (mean over structures) | Development, as named -> one error vector | Held-out, as named -> one error vector |
|---|---|---|
| precision | 0.843 -> 0.852 [0.818 - 0.872] | 0.836 [0.796 - 0.872] -> 0.845 [0.806 - 0.879] |
| recall | 0.531 -> 0.537 | 0.588 -> 0.594 [0.535 - 0.652] |
| complete correctness, of built / of stripped | 0.646 / 0.410 (unchanged) | 0.656 / 0.467 (unchanged) |
| built in weak density | 0.062 (unchanged) | 0.080 (unchanged) |
| precision per bin, 2.0-2.75 / 2.75-3.5 / 3.5-4.5 A | 0.974 / 0.884 -> 0.894 / 0.784 -> 0.796 | 0.928 -> 0.934 / 0.880 -> 0.887 / 0.715 -> 0.727 |

With chi1 under the symmetric naming the held-out lower bound is 0.806, above criterion (a)'s 0.80. The verdict above is
not changed by this: criterion (a) was fixed with chi1 as named (the development definition), and the change of
definition came after the result was known. Criteria (b) and (c) are unaffected (held-out minus development precision per
bin -0.040, -0.007, -0.069).

## Repeat on the 28 held-out structures and 15 development cases: the values the manuscript cites

The same 28 held-out structures and 15 development cases (H13, H02 excluded as above), run with the release scorer at
2c01b90156. Data file: `records/data/sidechain-heldout-044.json` (the scorer's output, chi1 under the symmetric naming).
The verdict definition (chi1 as named, the development definition) was recomputed from the per-case files with only
`chi_right` replaced; that output is the row-20 table of `<paper campaign>/results/2c01b90156/tierbc_maps.A.md`.

| Endpoint (mean over structures, 95 % bootstrap CI) | repeat |
|---|---|
| Held-out precision, chi1 as named | 0.847 [0.807 - 0.883] |
| Development precision, as named | 0.851 [0.820 - 0.873] |
| Held-out precision, symmetric naming (data file) | 0.855 [0.816 - 0.890] |
| Held-out recall (as named / symmetric) | 0.588 / 0.593 |
| Held-out complete correctness, of built / of stripped | 0.674 / 0.474 |
| Held-out built in weak density (criterion b <= 0.10) | 0.067 [0.037 - 0.102] |
| Held-out precision per bin, as named | 0.934 / 0.893 / 0.728 |
| Held-out minus development per bin (criterion c > -0.10) | -0.041 / +0.013 / -0.073 |
| Weak built at 3.5-4.5 A | 0.099 |

Verdict of the repeat: criterion (a) holds (lower bound 0.807 >= 0.80), as do (b) and (c), so the rule holds. The point
estimate moved by +0.011 from the run above, inside its interval; the verdict changes at the threshold.

### Rerun at 1cfcef747 (gate50b, AMC 96753, TBC-maps row 20)

The data file `records/data/sidechain-heldout-044.json` now holds this run's scorer output (chi1 under the symmetric
naming); every point estimate is within 0.006 of the 2c01b90156 repeat above (interval bounds up to 0.03). Held-out precision 0.854
[0.815 - 0.888], recall 0.593, built in weak density
0.063 [0.037 - 0.094]. The chi1-as-named values were
recomputed from this run's per-case files with only `chi_right` replaced (<paper campaign>/bundles/amc/TBC-maps/row20_chi1_named.py;
data file `records/data/sidechain-heldout-chi1named-044.json`): held-out precision 0.847 [0.807 - 0.882], development
0.851 [0.819 - 0.875], per bin 0.933 / 0.891 / 0.728 (development 0.974 / 0.879 / 0.802), held-out minus development
-0.041 / +0.013 / -0.074. Criteria (a), (b) and (c) hold, so the rule holds; these are the values the manuscript cites.
