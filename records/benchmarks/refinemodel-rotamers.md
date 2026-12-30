# RefineModel: rotamer outliers and residues without library restraints

Two weaknesses of the second blind RefineModel benchmark (`blind-refinemodel-2.md`, branch exp/blind-refinemodel-2):
full-map models had more rotamer outliers than the deposited models on 39 of 40 entries (+1.85 points median), and a
residue the restraint library lacks was restrained to its own input geometry (C38, S-palmitoyl-cysteine P1L: bonds up
to 4.2 A after refinement from a perturbed start).

Branch `fix/refinemodel-rotamers` on `review/models` (8b85a5cc4). Development harness `scripts/refinemodel_rotamers_dev.py`
(entries D01 - D19 from the E4 / R9 lists, none in either blind list; light scorer: phenix.molprobity / rotalyze, mtriage
model-map FSC against the free half, Q-score). Starts as in the blind harness: p = deposited model smoothed 1 A + 0.15 A
noise with a fifth of the chi1 angles turned 120 deg (not Pro / Cys), n = noise only. Arms on `full_p` (full map) and
`h1_n` (half map 1; free = half map 2). Screen on the 11 entries under 15,500 atoms (D01 D02 D04 D05 D06 D07 D11 D12
D14 D17 D19; 2.6 - 3.5 A, 3,900 - 15,200 atoms). Paired differences arm - base, median (higher / lower of n, min).
GPUs: RTX PRO 4500 / A5000 (a compute cluster, LSF), times not comparable across cards.

## 1. Residues without library restraints (shipped, default)

Root cause: `ligandcif.from_ccd` refused every polymer-linking CCD type, so P1L (L-PEPTIDE LINKING) fell back to
`_self_restrain` (bonds found by distance at the input's values): from a perturbed start a stretched bond was never
found. Now `ccd_monomer` takes such entries (polymer=True) without their leaving atoms (OXT, H2, HXT, OP3), grouped by
type (peptide / nucleotide linking), so `restraints.build` links them in the chain with the library's peptide or
phosphodiester blocks; saccharides and other types restrain as before. D-amino acids get no ideal C-beta term. The run
log lists every residue taken from the CCD or kept on its own geometry (`[restraints] ...`, summary `ccd_restrained`).
Test: synthetic P1L in the protein fragment, palmitoyl pulled to S-C7 2.8 A: back to 1.77 A with the entry, 4.5 A on
its own geometry. Residues atoms of which are not in their entry (e.g. a ligand with an extra atom) keep those atoms
on their input geometry, now named apart in the run log.

Blind starts (both sets, 80 entries, restraint build only, no refinement): under review/models 3 entries have whole
residues on their own geometry (C38 P1L x4, B02 2DA x1, B25 23G x1); with the change none (all from the CCD). Residues
with extra atoms on their own geometry: 14 entries before and after (unchanged by this change).

C38 (8ct2), P1L bonds (96, within or linking the four residues) against the CCD ideal values, default settings:

| model | rms (A) | max (A) | worst |
|---|---|---|---|
| deposited | 0.017 | 0.04 | SG-C7 1.73 |
| p start | 0.234 | 0.75 | CA-CB 2.28 |
| review/models, half map 1 (this run) | 0.385 | 2.61 | C20-C21 4.14 |
| blind 2 records, full map / half map 1 | 0.352 / 0.390 | 2.15 / 2.69 | C20-C21 3.68 / 4.22 |
| this change, full map | 0.003 | 0.009 | C-N 1.34 |
| this change, half map 1 | 0.003 | 0.010 | N-CA 1.43 |

B02 / B25: section 4.

## 2. Rotamer outliers: where they come from

Base (review/models + section 1), full_p, 19 entries: rotamer outliers median +1.36 points above the deposited models
(17 of 19 worse; the 11-entry subset: +1.71, 10 of 11). Of 496 outliers in the full_p models (old base), 285 sit on
residues whose chi1 the p start turned, 28 are outliers in the deposited model too, 183 other; h1_n: 160 (20 / 140).

Turned residues left in the wrong rotamer (3 entries, 57 / 59 / 87 residues; true rotamer = library rotamer nearest the
deposited chis): the density scan of the rotamer search ranks the true rotamer first for 17 / 8 / 13, in the top two
for 29 / 20 / 36; relaxed with the search's own shell, its energy is lower than the incumbent's for 13 / 8 / 18 and its
density higher for 28 / 25 / 25; both, with the 0.25 z margin, for 4 / 2 / 3. Outliers among them: 3 / 6 / 10; for
all but one the true rotamer's relaxed energy is above the outlier's (+15 to +24,000: the pose collides with what
moved into its place), and so is the best other candidate's for all but one per entry. Relaxing the neighbours' side
chains with the proposal changed none of these counts by more than 2.

## 3. Arms

Rotamer search variants (old base = main f1e9ba52a, 19 / 11 entries, `refs/archive/refinemodel-rotamers-exp1`), versus
an unchanged repeat (rep):

| arm | rot out full_p | rot out h1_n | full Q | free FSC | other |
|---|---|---|---|---|---|
| rep | 0.00 (2+/3-) | 0.00 (3+/3-) | -0.0001 | -0.0000 | |
| chi offsets -20..20 deg around each library rotamer | 0.00 (5+/5-) | 0.00 (5+/3-) | +0.0021 | +0.0006 | +24 s |
| neighbours relax with the proposals | 0.00 (5+/2-) | 0.00 (5+/2-) | +0.0007 | -0.0000 | +51 s |
| same + margin 0.1 | +0.01 (3+/2-) | -0.04 (2+/3-) | +0.0015 | -0.0005 | chi1 same as deposited -0.012 (0+/6-) |
| full search after the last level | +0.09 (5+/2-) | 0.00 (2+/3-) | +0.0019 | +0.0000 | turned restored +0.022 (8+/0-), +33 s |

None lowers the outliers. Also queued and dropped unrun when the term below worked: rotamer weight 2 / 4, final
outlier slack 0.3, top_k 4, a wider mixture component.

Rotamer-outlier term (new base = review/models, 11 entries; `refs/archive/refinemodel-rotamers-exp2`):
`max(0, ln F - ln P)` per side chain, P = Top8000 validation percentile, grid smoothed one cell, weight K; "t" = left
out of the weight trials.

| arm | rot out full_p | rot out h1_n | MolProbity full_p | full Q (min) | free FSC (min) | free Q | turned restored | time |
|---|---|---|---|---|---|---|---|---|
| rep | 0.00 (5+/3-) | 0.00 (5+/2-) | +0.01 | +0.0002 (-0.0026) | +0.0000 (-0.0002) | +0.0001 | 0.000 | -12 s |
| K 2, F 0.02 | -0.73 (0+/11-) | -0.62 (0+/10-) | -0.14 | -0.0016 (-0.0166) | +0.0001 (-0.0007) | +0.0000 | -0.004 | +18 s |
| K 5, F 0.02 | -1.71 (0+/11-) | -0.87 (0+/11-) | -0.32 | -0.0037 (-0.0129) | -0.0004 (-0.0017) | -0.0005 | -0.003 | +20 s |
| K 5, F 0.02, t | -1.71 (0+/11-) | -0.94 (0+/11-) | -0.29 | -0.0018 (-0.0120) | -0.0001 (-0.0018) | -0.0003 | -0.003 | -5 s |
| K 3, F 0.02, t | -1.44 (0+/11-) | -0.73 (0+/11-) | -0.20 | -0.0017 (-0.0129) | -0.0003 (-0.0011) | -0.0004 | | |
| K 10, F 0.005 | -2.20 (0+/11-) | -0.87 (0+/11-) | -0.33 | -0.0047 (-0.0182) | -0.0004 (-0.0020) | -0.0005 | -0.010 | +40 s |
| K 5, F 0.005 | -1.71 (0+/11-) | -0.87 (0+/11-) | -0.22 | -0.0010 (-0.0170) | -0.0001 (-0.0013) | -0.0000 | -0.025 | +18 s |
| K 3, F 0.005, t | -1.09 (0+/11-) | -0.73 (0+/10-) | -0.16 | -0.0019 (-0.0042) | +0.0000 (-0.0005) | -0.0003 | -0.004 | -6 s |
| **K 5, F 0.005, t** | **-1.58 (0+/11-)** | **-0.87 (0+/10-)** | **-0.21** | **-0.0006 (-0.0072)** | **-0.0002 (-0.0012)** | **+0.0005** | -0.026 | -5 s |

(+20 s arms: the per-type lookup; the "t" arms ran the batched lookup that shipped - same values, 5e-7.)

K 5, F 0.005, t: median rotamer outliers 2.44 -> 0.90 % (full_p; deposited models' median of the same 11: 0.36 %) and
1.09 -> 0.22 % (h1_n), lower on 21 of 22 refinements (one equal). The map weight chosen by the trials differs between
two unchanged runs on 8 of 22 refinements (by 1.4x or more on 5) (the last level's weight is not reproducible, review/models); where the arm
and the base ended at the same weight, the arm lowered full-map Q on 4 of 11 by 0.003 - 0.007 (21fj -0.0033, 32zb
-0.0072, 9pu5 -0.0052, 9rhe -0.0064) and the free-half FSC on 5 of 11 by 0.0003 - 0.0012 (37xd -0.0012), where an
unchanged repeat at the same weight moves them by at most 0.001 and 0.0003. Turned side chains restored fell by 2.6
points (8 of 11 lower): the term holds a side chain in the nearest allowed rotamer, not the right one.

Decision under the min-across-cases rule: rotamer and MolProbity improve on every entry, Q and free FSC are worse
beyond the same-weight noise on some entries, so the term ships OFF: RefineModel setting `rotamer_outlier_weight`
(0 = none; 5 = the arm above), weight trials without it. Time cost at 5: none measured (-5 s median).

## 4. Blind confirmation (run once, after the decision above)

Both blind sets (blind-refinemodel 1 and 2, 40 entries each, same starts / maps / light scorer), weight 5 against
review/models, otherwise default; full_p and h1_n. Paired differences, median (higher / lower of n, min):

| set | case | rot out | MolProbity | full Q | free FSC | free Q | time |
|---|---|---|---|---|---|---|---|
| 1 | full_p | -1.54 (0+/40-) | -0.26 (1+/39-) | -0.0011 (11+/29-, -0.0364) | | | +1.0 s |
| 1 | h1_n | -0.83 (0+/40-) | -0.05 | | -0.0002 (13+/23-, -0.0063) | -0.0000 (20+/20-, -0.0029) | +1.7 s |
| 2 | full_p | -1.30 (0+/40-) | -0.24 (1+/39-) | -0.0020 (4+/35-, -0.0150) | | | +2.7 s |
| 2 | h1_n | -0.62 (1+/38-) | -0.02 | | +0.0000 (13+/18-, -0.0209) | -0.0001 (16+/23-, -0.0021) | +1.7 s |

Base minus deposited, rotamer outliers: +2.04 points (37 of 40 worse, set 1), +1.83 (39 of 40, set 2). Refinements that
ended at the same map weight (both sets): full Q -0.0015 median, lower on 53 of 61 (min -0.0048); free FSC -0.0001,
lower on 36 of 66 (min -0.0063); free Q -0.0001, lower on 38 of 67 (min -0.0017). The large minima (-0.036 Q, -0.021
free FSC) are refinements whose chosen weight differed (4.9 vs 9.8, 14 vs 9.8). One entry (6gyo; and free FSC of
8hxc) has no map scores in the light scorer. Confirms the development result: fewer outliers on every entry for a
small, consistent loss of full-map Q, so the term stays off by default.

CCD residues, default settings (this branch) against review/models, half map 1 from the p start and full map:

| entry | residue | CCD bonds rms, this / base (A) | bond rmsd (model) | clashscore | MolProbity | free FSC | free Q | weight |
|---|---|---|---|---|---|---|---|---|
| C38 8ct2 full_p | P1L x4 | 0.003 / 0.35 | 0.0037 / 0.0405 | 0.8 / 6.6 | 1.16 / 1.72 | (full Q 0.656 / 0.655) | | 9.8 / 9.8 |
| C38 8ct2 h1_p | | 0.003 / 0.385 | 0.0036 / 0.0436 | 1.5 / 6.4 | 1.38 / 1.84 | 0.656 / 0.652 | 0.491 / 0.487 | 10 / 7 |
| B02 9cay full_p | 2DA x1 | 0.006 / - | 0.0045 / 0.0045 | 4.8 / 4.5 | 1.90 / 1.86 | (full Q 0.478 / 0.475) | | 9.8 / 9.8 |
| B02 9cay h1_p | | 0.008 / 0.173 | 0.0049 / 0.0048 | 8.2 / 8.1 | 2.20 / 2.14 | 0.484 / 0.476 | 0.386 / 0.388 | 14 / 14 |
| B25 7xg0 full_p | 23G x1 | 0.004 / - | 0.0046 / 0.0047 | 3.8 / 4.0 | 1.59 / 1.61 | (full Q 0.575 / 0.575) | | 14 / 14 |
| B25 7xg0 h1_p | | 0.004 / 0.223 | 0.0044 / 0.0066 | 3.5 / 4.1 | 1.53 / 1.62 | 0.657 / 0.669 | 0.538 / 0.553 | 14 / 20 |

(base full_p rows: the h1_n-paired blind runs; "-": not measured.) Without the CCD entry the residue keeps the start's
noise (bonds rms = the p start's 0.17 / 0.22 A). B25 h1_p: lower free FSC / Q at a lower chosen weight (14 vs 20; the
weight choice is not reproducible, review/models), the same weight on the full map gives equal Q.
