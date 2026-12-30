# Structor on top of a start model: docked domains completed by Structor

Question: does Structor with a start model (the `start` input: the domains Model from sequence docked, completed by
Structor's trace with the sample's sequences) give a better model than Model from sequence alone (docking, then Refine
model in map) and than Structor alone, map by map? And does Structor without a start model behave exactly as before?
Goal: C at least as good as the better of A and B on every map in coverage and CC_mask,
and much faster than the first code.
Script `scripts/structor_start_eval.py`; code `celeris/structor_start.py`; data file `records/data/structor-start.json`.

## Protocol

Ten EMDB entries with deposited models and half maps, 2.58-3.5 Å, four with point-group symmetry (C6, D5, D2 and C1
for the others), 628-3896 deposited protein C-alphas (cases case_ss01 - case_ss10). The records keep the entries as
anonymous case IDs. The sample of each project is the deposited entry's protein entities (FASTA, copies as deposited).
The ten were chosen before the runs from the benchmark set used for Model from sequence, as the entries at 2.5-3.5 Å
with a FASTA and an AlphaFold DB entry for at least one entity.

Arms, each a job of one project per map on the imported map, one job at a time on an NVIDIA RTX PRO 4000 Blackwell:

- A: Model from sequence (AlphaFold DB structures found by sequence, pLDDT >= 70 runs, PAE domains, placed and morphed,
  `refine` off), then Refine model in map on its model (what `refine` on queues).
- B: Structor alone, defaults, the sample's sequences.
- C: Structor with the `start` input = A's Model from sequence job, defaults (`start_trim` 0.4, `start_fill` on,
  `start_hold` 1), with the code of 2026-12-12 (below: what changed) and, for comparison, the first code (2026-12-11).
- C without hold: as C with `start_hold` 0 (two maps, first code).

For the final table, A, B, the first code's C and the final C of one map ran back to back on one GPU (case_ss02, 04,
06, 08 and 10 on one card, case_ss03, 05, 07 and 09 on a second card of the same model), the machine's 1-minute load
average logged before each (column load; other users' jobs on the machine). C's start is the Model from sequence job
of the same run, so A and both C arms start from one docking.

Measures against the deposited model (all protein chains, one conformer): coverage = deposited C-alphas with a model
C-alpha of the same entity position within 3 Å (any chain of the entity; a model chain belongs to the entity its
residues align to); register = of the model residues placed in a sequence that lie within 3 Å of a deposited C-alpha,
the share whose nearest deposited C-alpha is the same entity position; in density = deposited C-alphas with any model
C-alpha within 3 Å; C-alpha rmsd of the model C-alphas within 3 Å of a deposited one; map-model FSC 0.5 (masked),
CC_mask, MolProbity clashscore and Ramachandran outliers from the model report (modelval.report on the full map at
the stated resolution); seconds = the jobs' own times (A and C include the Model from sequence job). The unmasked
map-model FSC is not reported: on five of the maps its 0.5 crossing falls in the first shells (61-279 Å) for every
arm (on a sixth for one arm), because the full box holds solvent and density no model covers, so it measures the box
rather than the model.
A places only the domains its AlphaFold DB models predict confidently (pLDDT >= 70 runs, PAE domains), so the few
residues it places are mostly in register: its register is high where its coverage is low.

Plain mode (a requirement): Structor without a start model must give the trace, built model and statistics of the
code before the start model existed (ffc564332). Tested on the CPU on the synthetic map of tests/test_structor_start.py
and on case_ss01 on the GPU (structor.build, `plain` in the script) for the code before and after (section Plain
mode).

## Results (code of 2026-12-12)

| case | res (Å) | sym | deposited Cα | arm | coverage | register | in density | Cα rmsd (Å) | FSC 0.5 masked (Å) | CC_mask | clashscore | Rama out (%) | seconds | load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| case_ss02 | 3.3 | C1 | 718 | A | 0.880 | 0.992 | 0.894 | 0.430 | 3.40 | 0.847 | 1.69 | 0.00 | 287 | 8.07 |
| case_ss02 | 3.3 | C1 | 718 | B | 0.990 | 0.993 | 0.999 | 0.533 | 3.43 | 0.831 | 2.65 | 0.14 | 105 | 8.07 |
| case_ss02 | 3.3 | C1 | 718 | C, first code | 0.989 | 0.992 | 0.999 | 0.529 | 3.43 | 0.809 | 2.06 | 0.56 | 509 | 6.75 |
| case_ss02 | 3.3 | C1 | 718 | C | 0.988 | 0.992 | 0.994 | 0.455 | 3.40 | **0.853** | 2.44 | 0.28 | 362 | 10.73 |
| case_ss03 | 2.77 | C1 | 788 | A | 0.755 | 1.000 | 0.755 | 0.394 | 2.98 | 0.906 | 1.04 | 0.00 | 204 | 8.07 |
| case_ss03 | 2.77 | C1 | 788 | B | 0.999 | 1.000 | 0.999 | 0.453 | 2.95 | 0.892 | 1.73 | 0.51 | 87 | 8.07 |
| case_ss03 | 2.77 | C1 | 788 | C, first code | 1.000 | 1.000 | 1.000 | 0.438 | 2.95 | 0.885 | 1.37 | 0.25 | 318 | 6.55 |
| case_ss03 | 2.77 | C1 | 788 | C | **1.000** | 1.000 | 1.000 | 0.412 | 2.95 | 0.903 | 1.37 | 0.25 | 248 | 6.94 |
| case_ss04 | 3.24 | C6 | 1350 | A | 0.443 | 0.988 | 0.448 | 0.731 | 3.67 | 0.770 | 3.45 | 0.00 | 110 | 12.01 |
| case_ss04 | 3.24 | C6 | 1350 | B | 0.687 | 0.843 | 0.942 | 1.118 | 3.76 | 0.729 | 8.06 | 4.02 | 99 | 12.01 |
| case_ss04 | 3.24 | C6 | 1350 | C, first code | 0.813 | 0.913 | 0.948 | 0.982 | 3.76 | 0.717 | 4.28 | 2.21 | 745 | 9.69 |
| case_ss04 | 3.24 | C6 | 1350 | C | **0.810** | 0.911 | 0.949 | 0.959 | 3.71 | 0.742 | 7.20 | 2.95 | 276 | 9.87 |
| case_ss05 | 3.5 | C1 | 1566 | A | 0.992 | 0.998 | 0.996 | 0.589 | 3.65 | 0.880 | 2.64 | 0.13 | 118 | 11.47 |
| case_ss05 | 3.5 | C1 | 1566 | B | 0.887 | 0.977 | 0.927 | 0.731 | 3.65 | 0.842 | 2.93 | 0.15 | 101 | 11.47 |
| case_ss05 | 3.5 | C1 | 1566 | C, first code | 0.990 | 0.997 | 0.992 | 0.654 | 3.65 | 0.842 | 1.55 | 0.52 | 377 | 10.90 |
| case_ss05 | 3.5 | C1 | 1566 | C | **0.992** | 0.995 | 0.997 | 0.593 | 3.65 | 0.877 | 2.63 | 0.45 | 165 | 8.21 |
| case_ss06 | 2.62 | D5 | 1890 | A | 0.942 | 0.936 | 0.968 | 0.874 | 3.25 | 0.792 | 4.64 | 0.00 | 121 | 9.31 |
| case_ss06 | 2.62 | D5 | 1890 | B | 0.876 | 0.931 | 0.962 | 0.901 | 3.25 | 0.787 | 2.66 | 0.54 | 106 | 9.31 |
| case_ss06 | 2.62 | D5 | 1890 | C, first code | 0.934 | 0.928 | 0.971 | 0.917 | 3.30 | 0.749 | 1.89 | 0.40 | 747 | 13.02 |
| case_ss06 | 2.62 | D5 | 1890 | C | **0.942** | 0.939 | 0.973 | 0.855 | 3.25 | **0.793** | 3.65 | 0.19 | 182 | 8.92 |
| case_ss07 | 2.68 | C1 | 3054 | A | 0.939 | 0.999 | 0.942 | 0.323 | 2.85 | 0.883 | 1.45 | 0.21 | 258 | 9.27 |
| case_ss07 | 2.68 | C1 | 3054 | B | 0.993 | 0.996 | 0.997 | 0.380 | 2.88 | 0.875 | 1.15 | 0.29 | 131 | 9.27 |
| case_ss07 | 2.68 | C1 | 3054 | C, first code | 0.991 | 0.995 | 0.995 | 0.381 | 2.88 | 0.853 | 0.95 | 0.32 | 934 | 9.80 |
| case_ss07 | 2.68 | C1 | 3054 | C | **0.993** | 0.995 | 0.997 | 0.328 | 2.85 | **0.884** | 1.37 | 0.32 | 389 | 9.95 |
| case_ss08 | 3.1 | D2 | 2780 | A | 0.909 | 0.996 | 0.915 | 0.362 | 2.93 | 0.901 | 1.22 | 0.00 | 157 | 12.02 |
| case_ss08 | 3.1 | D2 | 2780 | B | 0.953 | 0.979 | 0.977 | 0.446 | 2.97 | 0.878 | 1.24 | 0.49 | 108 | 12.02 |
| case_ss08 | 3.1 | D2 | 2780 | C, first code | 0.964 | 0.979 | 0.986 | 0.470 | 2.97 | 0.860 | 1.51 | 0.11 | 821 | 9.47 |
| case_ss08 | 3.1 | D2 | 2780 | C | **0.967** | 0.979 | 0.989 | 0.396 | 2.93 | 0.899 | 0.82 | 0.15 | 267 | 12.70 |
| case_ss09 | 3.25 | C1 | 3056 | A | 0.833 | 0.892 | 0.908 | 1.011 | 3.34 | 0.819 | 2.73 | 0.00 | 517 | 8.11 |
| case_ss09 | 3.25 | C1 | 3056 | B | 0.715 | 0.866 | 0.901 | 0.914 | 3.34 | 0.803 | 3.50 | 0.44 | 122 | 8.11 |
| case_ss09 | 3.25 | C1 | 3056 | C, first code | 0.829 | 0.877 | 0.944 | 1.025 | 3.37 | 0.768 | 1.69 | 0.03 | 1193 | 9.19 |
| case_ss09 | 3.25 | C1 | 3056 | C | 0.831 | 0.873 | 0.945 | 0.951 | 3.34 | **0.820** | 2.22 | 0.08 | 695 | 12.39 |
| case_ss10 | 2.58 | C1 | 3896 | A | 0.889 | 0.976 | 0.912 | 0.592 | 2.81 | 0.895 | 2.78 | 0.00 | 669 | 12.98 |
| case_ss10 | 2.58 | C1 | 3896 | B | 0.936 | 0.963 | 0.974 | 0.651 | 2.86 | 0.850 | 1.72 | 0.46 | 104 | 12.98 |
| case_ss10 | 2.58 | C1 | 3896 | C, first code | 0.959 | 0.968 | 0.985 | 0.633 | 2.81 | 0.875 | 2.04 | 0.36 | 1294 | 3.48 |
| case_ss10 | 2.58 | C1 | 3896 | C | **0.962** | 0.970 | 0.986 | 0.579 | 2.76 | 0.895 | 2.61 | 0.41 | 785 | 3.84 |

Bold: C at least the better of A and B. Seconds: A and both C arms include the Model from sequence job (50-588 s);
load: the 1-minute load average before the arm.

- Against the better of A and B per map: coverage at least as high on 7 of 9 maps (case_ss02 0.3 and case_ss09 0.2
  percentage points below; up to 12.3 points above on the C6 map case_ss04, 2.6 on case_ss10, 1.4 on case_ss08);
  CC_mask at least as high on 4 of 9 (case_ss02, 06, 07, 09), 0.0004-0.0023 below on 4 (case_ss03, 05, 08, 10) and
  0.028 below on case_ss04, where Structor alone and C trace many residues that the docking leaves out; clashscore
  within max(A, B) + 0.5 on all 9 and below both on 3 (case_ss05, 08, 09). All three on 2 maps (case_ss06, 07).
  **C did not meet the goal on every map.**
- Register (reported, not part of the rule): C 0.873-1.000; below A by 0.003-0.019 on 5 maps and by 0.077 on
  case_ss04, where A placed 2.6 of 6 copies and C traced the rest, partly out of register (B 0.843).
- Against the first code: CC_mask higher on all 9 maps (by 0.018-0.052), coverage within -0.3 to +0.8 percentage
  points, clashscore higher on 7 (by up to 2.9, case_ss04), equal on 1 and lower on 1 (case_ss08). C's own time fell
  1.9-5.3 fold (79-242 s against 150-755 s), the whole C including Model from sequence 1.3-4.1 fold (248-785 s
  against 318-1294 s).
- Time against the other arms: C took 1.2-1.7 times as long as A (2.5 times on case_ss04) and 1.6-7.5 times as long
  as B; Model from sequence was 50-588 s of it.

## What each change did

The changes of 2026-12-12 were made one at a time, each run on the nine maps with a start model before the next
(the C arm only; A and B as in the first evaluation).

### Step 1: fill only the parts with unbuilt density

The first code built every gap and chain end left after the combination with the editor's Build missing parts, under
one limit of 600 s (`FILL_BUDGET_S`). It reached the limit on 6 of 9 maps and built 7-24 residues of 40-124 parts. A
profile on case_ss07: 25 gaps of 1-4 residues took 879 s for 19 residues (30-36 s each, mostly the editor's own
state handling); gaps longer than 4 residues and chain ends rarely gave a residue.

The new fill (`structor_start.fill`) first lists the parts with unbuilt density (`parts_to_build`): a gap is built
only when its anchors' C-alphas are at most 4.3 Å per missing residue plus one apart and map density above half the
anchors' level lies outside 2.75 Å of the built atoms between them; a chain end only when 8 Å^3 of such density lie
within 5 Å of its last residue. A gap of up to 4 residues (`PATH_MAX`) is closed by a path of C-alphas through that
density (`density_path`: beam search, C-alpha steps 3.3-4.3 Å, C-alpha (i - 1) to (i + 1) 4.6-7.4 Å, 4 Å clearance,
scored by the map at the C-alphas and between them), the backbone placed through the path and the sequence's residues
added up to CB (`close_gaps`). Longer gaps and chain ends are left to the trace. The editor phase for them (Structor
on the corridor for long gaps, Build here's steps for ends, 60 s per part) built 2 residues of 133 parts in 1-150 s on
four maps plus 10-60 s to start the editor engine, so it is off (`EDITOR_PARTS`).

Accuracy of the filled residues against the deposited models (C-alpha within 3 Å of the deposited residue at the same
position; "no deposited residue": positions the deposited model leaves out), gaps up to 6 residues:

| case | residues filled | within 3 Å | no deposited residue |
|---|---|---|---|
| case_ss02 | 6 | 4 | 0 |
| case_ss04 | 7 | 5 | 0 |
| case_ss06 | 33 | 11 | 8 |
| case_ss07 | 26 | 15 | 5 |
| case_ss09 | 150 | 7 | 118 |
| case_ss10 | 34 | 10 | 17 |

Per gap on case_ss09, a fill was right (0.7-1.4 Å) where both anchors were within 1.5 Å of their deposited
positions and wrong where an anchor was 3 Å or more off; gaps of 5 and 6 residues were 5-13 Å off in every copy. With
up to 10 residues per gap, only residues at positions without a deposited residue were added (case_ss07: 66 filled,
15 within 3 Å, 45 at positions without one; case_ss09: 242 filled, 8 within 3 Å). Hence `PATH_MAX` 4.

Step 1 with the first code's refinement (one refinement pass held as before), C's own seconds, load average 23-30
(other users' jobs on the machine; these times are not compared with the timing table below):

| case | coverage | CC_mask | clashscore | seconds | fill parts / filled / fill seconds | first code: coverage | CC_mask | clashscore | seconds | fill parts / filled / fill seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| case_ss03 | 1.000 | 0.885 | 1.29 | 138 | 4 / 1 / 0.1 | 1.000 | 0.885 | 1.37 | 128 | 4 / 1 / 24 |
| case_ss04 | 0.801 | 0.715 | 4.90 | 178 | 48 / 7 / 11 | 0.808 | 0.714 | 4.29 | 747 | 48 / 20 / 601 |
| case_ss05 | 0.991 | 0.843 | 1.60 | 129 | 22 / 17 / 0.7 | 0.989 | 0.842 | 1.59 | 582 | 22 / 17 / 480 |
| case_ss06 | 0.940 | 0.749 | 1.60 | 121 | 59 / 33 / 0.3 | 0.936 | 0.749 | 1.75 | 714 | 59 / 10 / 604 |
| case_ss07 | 0.993 | 0.852 | 0.89 | 191 | 40 / 21 / 1.1 | 0.992 | 0.852 | 0.97 | 804 | 40 / 16 / 623 |
| case_ss08 | 0.967 | 0.860 | 1.56 | 149 | 45 / 33 / 2.8 | 0.960 | 0.860 | 1.42 | 748 | 45 / 7 / 609 |
| case_ss09 | 0.830 | 0.763 | 1.68 | 173 | 124 / 99 / 21 | 0.829 | 0.768 | 1.72 | 751 | 124 / 7 / 617 |
| case_ss10 | 0.962 | 0.875 | 1.83 | 188 | 76 / 29 / 34 | 0.960 | 0.875 | 2.01 | 732 | 76 / 24 / 619 |

(case_ss02 was run with step 1 only inside the step 2 variants below.) Step 1 cut C's own time 4-6 fold on the seven
maps where the old fill had run long, with coverage within -0.7 to +0.7 percentage points of the first code and
CC_mask within 0.005. CC_mask stayed below the better of A and B on all eight maps.

### Step 2: the refinement

Replays of the first code's combined models of case_ss05, case_ss06 and case_ss08 through refinement variants
(CC_mask / clashscore): the first code (start residues held in both refinements, Structor's refinement settings)
0.842 / 1.59 on case_ss05 (the first evaluation's numbers exactly) and 0.861 / 1.63 on case_ss08; with Refine model in
map's settings (CDL, peptide flips, map blurring 0.15, B factors up to 999) and the hold in both, 0.859 / 1.79 and
0.884 / 1.09; with the hold in the first refinement only, 0.880 / 3.69, 0.899 / 0.85 and on case_ss06 0.797 / 4.84;
without any hold, 0.879 / 4.05 on case_ss05. The CC_mask gap came from holding the start residues to the docked shape
in the final refinement, and from Structor's refinement settings. The hold in the second refinement at a fraction of
the first (`HOLD_SECOND`) was then run on all nine maps with 0 and 0.1 (C's own seconds; load average 12-30):

| case | `HOLD_SECOND` 0: coverage / CC_mask / register / clashscore | 0.1: coverage / CC_mask / register / clashscore | better of A and B: coverage / CC_mask / register; max(A, B) clashscore + 0.5 |
|---|---|---|---|
| case_ss02 | 0.986 / 0.855 / 0.992 / 2.81 | 0.986 / 0.852 / 0.992 / 2.45 | 0.990 / 0.848 / 0.993; 3.45 |
| case_ss03 | 1.000 / 0.904 / 1.000 / 1.20 | 1.000 / 0.904 / 1.000 / 1.60 | 0.999 / 0.906 / 1.000; 2.32 |
| case_ss04 | 0.805 / 0.744 / 0.916 / 7.68 | 0.806 / 0.741 / 0.915 / 6.91 | 0.687 / 0.769 / 0.990; 9.03 |
| case_ss05 | 0.991 / 0.879 / 0.994 / 3.87 | 0.992 / 0.877 / 0.995 / 2.79 | 0.991 / 0.879 / 0.998; 3.60 |
| case_ss06 | 0.941 / 0.797 / 0.941 / 4.70 | 0.942 / 0.793 / 0.941 / 3.94 | 0.942 / 0.792 / 0.934; 5.22 |
| case_ss07 | 0.993 / 0.885 / 0.995 / 1.40 | 0.993 / 0.884 / 0.995 / 1.39 | 0.993 / 0.883 / 0.999; 1.95 |
| case_ss08 | 0.967 / 0.899 / 0.979 / 0.94 | 0.967 / 0.899 / 0.979 / 0.94 | 0.953 / 0.900 / 0.996; 1.69 |
| case_ss09 | 0.831 / 0.822 / 0.873 / 3.13 | 0.831 / 0.821 / 0.872 / 2.66 | 0.836 / 0.817 / 0.894; 4.32 |
| case_ss10 | 0.962 / 0.896 / 0.969 / 3.21 | 0.962 / 0.895 / 0.970 / 2.71 | 0.936 / 0.896 / 0.976; 3.16 |

Rule set before the pick: coverage and CC_mask at least the better of A and B, clashscore
at most max(A, B) + 0.5, on most maps; register reported, not deciding. With 0, coverage met on 6 maps, CC_mask on 6,
clashscore on 7, all three on 1 (case_ss07). With 0.1, coverage on 7, CC_mask on 4, clashscore on 9, all three on 2
(case_ss06, 07). The CC_mask misses with 0.1 are 0.0003-0.002 below the better arm except case_ss04 (0.028), the
coverage misses 0.4 and 0.6 percentage points (case_ss02, 09); with 0 the clashscore misses are case_ss05 (3.87
against 3.60) and case_ss10 (3.21 against 3.16).
`HOLD_SECOND` 0.1 was kept. Neither value met the goal on every map.

## Defaults and behaviour changed on 2026-12-12

- `start_fill`: builds only the parts with unbuilt density and closes gaps of up to 4 residues through the density
  (`PATH_MAX` 4, `PATH_LEVEL` 0.5, `END_REACH_A` 5, `END_MIN_A3` 8); the 600 s limit (`FILL_BUDGET_S`) and the editor's
  Build missing parts in the job are gone (`EDITOR_PARTS` off).
- `start_hold`: the weight of the hold in the first refinement only (before: both); the second refinement holds the
  start residues at `HOLD_SECOND` 0.1 x `start_hold`.
- With a start model both refinements use Refine model in map's settings (`FINISH_REFINE`: CDL, peptide flips, map
  blurring 0.15, B factors up to 999) instead of Structor's (no CDL, no flips, blurring 0.225, B up to 300). Without a
  start model nothing changed.
- Hand: the setting `hand` first (before: the start model's hand overrode it); under auto the start job's hand only
  when it placed its model in this map (map input, map_path, class) or the target is its fit's mirrored map (before:
  for any target map); otherwise the hand in which the start model's backbone reads the map better.
- A start model whose median backbone reads under 1 z of the map (`FIT_MIN_Z`) is refused; a start model without
  protein residues is refused when the job is made and when it runs.
- Atoms without an alternate conformer keep their occupancy (before: every atom set to 1).
- A start chain whose protein reads under 1 z (median over residues of the map at whichever backbone atoms they have)
  loses its protein before trimming, whatever `start_trim`, and the run log and the job's warnings name it; its waters
  and ligands stay where they read 1 z themselves (fixes, below).
- Gap closing: both anchors must read at least 1 z; a gap longer than `PATH_MAX` is not searched at all; the gaps are
  closed one after the other, each one's new atoms excluding their zone for the next; an anchor without its carbonyl O
  gets one (fixes, below).
- A gzipped model file is inflated in passes and refused past 1 GiB (`modelval.MODEL_GZ_MAX`; every reader of model
  files). The job submission checks a start file for protein by a line scan (`has_protein`), never parsing it in the
  dashboard's process; the job reads it whole.

## Later corrections

A check of the branch's first version found six faults and three smaller points; each fault has a test
in tests/test_structor_start.py:

- With several copies, a traced run that repeats no start chain took the first copy within reach, so two runs beside
  copies A and B both chose A and the second was dropped; each run now tries the copies within reach nearest first
  (test_homomer_runs_go_to_the_nearest_copy).
- Residue numbers were joined with the chain into fixed-width strings: renumbering cut 12-16 to one character and A:12
  and A1:2 became one residue (test_residue_ids_kept_apart_and_renumbered_in_full).
- A start residue was removed before its replacement's reach was checked, leaving a hole where the replacement was
  then refused; the check now comes first (test_swap_kept_when_the_replacement_is_out_of_reach).
- The hand and the fit (rules above; test_start_hand_fit_and_loading,
  test_job_refuses_a_start_off_the_map_or_in_the_other_hand).
- A chain trimmed away whole no longer reserved its name, and residues 10A and 10B shared one key; chain names and
  insertion codes are kept (test_restore_keeps_trimmed_chain_ids_and_insertion_codes).
- The hold matched atoms by chain, number and atom name, so a water O numbered as a protein residue became the carbonyl
  O's reference; atoms are now matched by chain, number, residue name, HETATM flag, altloc, atom name and repeat index
  (test_hold_keys_tell_a_water_from_a_carbonyl).
- `start_file` has Browse and Upload on the form, accepts .mmcif.gz and .ent.gz, and takes a stored path through the
  lane's folders as the other model settings do.

The final C runs, the timing table and the AlphaFold DB arms ran on the code with these fixes; the `HOLD_SECOND`
variants and step 1 ran before them.

A second check of the fixed branch reproduced six more faults and two smaller points; each fault has a
test that fails on the code before the fix:

- Gap closing searched every gap against the atoms present before the first was closed, so two copies' gaps could put
  their new C-alphas on the same coordinates; and anchors reading 0 z set the path level to 0, so a gap was closed
  through a flat map. The gaps are now closed one after the other with each one's new atoms excluding the next, and a
  gap whose anchors read under 1 z is not closed
  (test_close_gaps_two_copies_never_share_density_and_flat_corridors_stay_open).
- A replaced start residue and a water of the same chain and number: merge dropped the replacement as a clash with
  the water, leaving a hole. Residues are now matched by chain, number with insertion code and amino acid or not, in
  combine, the restoration and merge; within a chain amino acids sort before other residues
  (test_swap_not_lost_to_a_water_of_the_same_number).
- A chain renumbered by the sequence (here because a kept residue carried an insertion code) never got its trimmed
  residues back. Their numbers are now mapped through the renumbering (the chain's kept and trimmed residues aligned
  to the sequence; a trimmed residue's place kept only between its kept neighbours')
  (test_renumbered_chain_trimmed_residues_put_back).
- The fit check took one median over the whole model, so a 30-residue copy outside the box beside a 45-residue chain
  in the map passed at 11.65 z and, with `start_trim` 0, stayed. Each chain is now scored and a chain under 1 z left
  out (test_chains_in_density_leave_out_a_copy_off_the_map, test_job_leaves_out_a_start_chain_off_the_map).
- The density test of a long gap searched a box spanning the gap's reach (for 120 residues in a 512^3 map, several
  full-box arrays) before the 4-residue limit applied. The limit now comes first, the box is the ellipsoid's, and the
  voxels are taken in passes of 2^20 (test_long_gaps_are_not_searched_and_points_come_in_bounded_passes).
- Job submission reads the start file, and a gzipped file was inflated whole in memory while the upload limit counts
  compressed bytes; it is now inflated in passes and refused past 1 GiB
  (test_gzipped_model_refused_past_its_inflated_cap).
- `start_file` ../models/a.cif on a cluster node is resolved as Project.abs resolves any recorded path (from the
  dashboard's project folder through the lane's pairs) (test_start_file_leaving_the_project_follows_the_lane); an
  anchor without its carbonyl O no longer blocks its gap (test_close_gaps_rebuilds_a_missing_anchor_oxygen).

Spot check of these fixes on two maps (RTX PRO 4000, load 5-9): Model from sequence was run once per map, and the
start arm was run on it with the code before the fixes and then with them.

| case | code | coverage | register | CC_mask | clashscore | Rama out % | gaps closed (residues) | seconds |
|---|---|---|---|---|---|---|---|---|
| ss04 | before | 0.8089 | 0.9135 | 0.7433 | 6.84 | 2.52 | 6 | 179.8 |
| ss04 | after | 0.8089 | 0.9144 | 0.7419 | 6.87 | 2.95 | 6 | 178.3 |
| ss06 | before | 0.9413 | 0.9393 | 0.7929 | 3.89 | 0.29 | 14 (21) | 109.3 |
| ss06 | after | 0.9429 | 0.9389 | 0.7933 | 3.75 | 0.15 | 8 (11) | 116.0 |

On ss04 the merged model before refinement has the same residues in both runs, and its coordinates differ by at most
0.001 Å, as the two traces do (run-to-run differences of the GPU trace); the differences in the scores come from
the refinement of these models. On ss06 the 6 gaps whose anchors read under 1 z are no longer closed; nothing else
in the merged model moved (2,107 common residues, largest shift 0.000 Å). None of the 10 residues these gaps had
added lay within 3 Å of the deposited C-alpha at its position: 6 of them were 7.1-11.9 Å off, and the deposited
model has no residue at the positions of the other 4. Without them coverage rose by 0.0016, CC_mask by 0.0004, and
the clashscore fell from 3.89 to 3.75. The measured tables above (code of 2026-12-12) were not rerun.

A third check reproduced five variants of these faults and three smaller points; each has a test that
fails on the code before the fix:

- The residue kind went by name alone, so an incomplete HETATM GLY numbered A:21 still made merge drop the swapped-in
  A:21. A residue is now a polymer residue when it is an amino acid with N, CA and C and no HETATM record, in every
  place the key is used (combine, the restoration, merge, the sort, the OXT rule)
  (test_swap_not_lost_to_an_incomplete_hetatm_gly_of_the_same_number).
- In a repeat (nine alanines numbered 1, 2A, 3-9, residue 5 trimmed) the kept residues' alignment shifted the
  register and 5 was lost. A renumbered chain is now aligned whole, kept and trimmed residues in the start model's own
  order, and a trimmed residue's position is checked against its kept neighbours before and after in that order
  (or counted from them) (test_renumbered_repeat_chain_trimmed_residue_put_back).
- A C-alpha-only copy outside the box was kept unscored, and leaving out a copy also deleted an in-map water of the
  same chain name. Residues are now scored at whichever backbone atoms they have, and only the protein of a chain
  goes, its other residues staying where they read 1 z
  (test_chains_in_density_scores_ca_only_chains_and_keeps_waters_of_the_name).
- Only the new residues entered the zone later gaps keep out of; a later C-alpha landed 2.15 Å from a rebuilt O. The
  rebuilt O and the anchors' moved C, O and N now enter it too (as atoms of their residue, excepted where that residue
  is an anchor); the rebuilt O takes its anchor's occupancy (test_close_gaps_add_rebuilt_and_moved_atoms_to_the_tree).
- Job submission parsed the start file in the dashboard's process (a 0.97 MB mmCIF took 11.4 MB to parse). It now
  scans the file line by line for a protein C-alpha and stops at the first one
  (test_submission_scans_the_start_file_without_parsing_it).
- Smaller points: ./../models/a.cif follows the lane as ../models/a.cif does (Project.abs normalises a relative path
  first); `_Free.points` takes passes of a fixed number of voxels and returns at most 2^21; the gzip cap of
  entity_names no longer applies to plain files (test_lane_paths_normalised_points_capped_and_plain_entity_names).

These fixes leave ss04 and ss06 as they were. In a check, Model from sequence was run once per map, and the start arm
was run on it with the code before and after the fixes. In both runs the merged model handed to refinement had the
same residues and atoms, and the coordinates differed by at most 0.001 Å, as the two GPU traces did; the same gaps
were closed (6 on ss04, 11 residues on ss06). CC_mask was 0.7410 vs 0.7414 on ss04 and 0.7931 vs 0.7932 on ss06.

## AlphaFold DB starts

`afdb_fit`, `afdb_ref` and `afdb_start` in the script, with the final code (2026-12-12). Each protein entity's
AlphaFold DB model (the one Model from sequence downloaded; sequence identity at least 0.5) was placed by Fit model into
map (global search, one placement per copy, morph off, hand check off), the placements merged into one start file;
then Refine model in map on it (morph auto) and Structor with `start_file` = it. Seconds include the fit (17-68 s). The
AlphaFold DB models keep their UniProt numbering, so these two arms are scored with each model chain's numbering
offset (the most common residue number minus aligned sequence position) removed; the other arms of the same projects
scored identically with and without it. Run on an NVIDIA RTX PRO 6000 Blackwell Max-Q, load average 7-14.

| case | arm | coverage | register | in density | CC_mask | clashscore | seconds (fit + job) |
|---|---|---|---|---|---|---|---|
| case_ss01 | AlphaFold DB fit + Refine model | 0.217 | 1.000 | 0.217 | 0.838 | 1.31 | 40 |
| case_ss01 | AlphaFold DB fit + Structor | 0.997 | 1.000 | 0.997 | 0.865 | 0.89 | 106 |
| case_ss02 | AlphaFold DB fit + Refine model | 0.668 | 0.743 | 0.785 | 0.613 | 16.86 | 169 |
| case_ss02 | AlphaFold DB fit + Structor | 0.865 | 0.819 | 0.964 | 0.716 | 15.67 | 283 |
| case_ss03 | AlphaFold DB fit + Refine model | 0.749 | 0.997 | 0.750 | 0.809 | 22.27 | 126 |
| case_ss03 | AlphaFold DB fit + Structor | 0.994 | 1.000 | 0.996 | 0.884 | 1.11 | 142 |
| case_ss04 | AlphaFold DB fit + Refine model | 0.000 | 0.000 | 0.007 | 0.422 | 6.10 | 303 |
| case_ss04 | AlphaFold DB fit + Structor | refused: the docked model reads no density (median backbone 0.38 z) | | | | | |
| case_ss05 | AlphaFold DB fit + Refine model | 0.995 | 0.997 | 0.996 | 0.869 | 3.18 | 87 |
| case_ss05 | AlphaFold DB fit + Structor | 0.828 | 0.856 | 0.957 | 0.839 | 4.87 | 167 |
| case_ss06 | AlphaFold DB fit + Refine model | 0.936 | 0.934 | 0.970 | 0.792 | 4.25 | 146 |
| case_ss06 | AlphaFold DB fit + Structor | 0.943 | 0.939 | 0.977 | 0.804 | 3.56 | 190 |
| case_ss07 | AlphaFold DB fit + Refine model | 0.980 | 0.985 | 0.994 | 0.878 | 1.78 | 121 |
| case_ss07 | AlphaFold DB fit + Structor | 0.993 | 0.995 | 0.997 | 0.885 | 1.21 | 237 |
| case_ss08 | AlphaFold DB fit + Refine model | 0.945 | 0.985 | 0.956 | 0.884 | 1.52 | 116 |
| case_ss08 | AlphaFold DB fit + Structor | 0.966 | 0.977 | 0.989 | 0.894 | 1.49 | 215 |
| case_ss09 | AlphaFold DB fit + Refine model | 0.833 | 0.877 | 0.922 | 0.800 | 3.05 | 213 |
| case_ss09 | AlphaFold DB fit + Structor | 0.754 | 0.805 | 0.927 | 0.804 | 3.91 | 441 |
| case_ss10 | AlphaFold DB fit + Refine model | 0.893 | 0.919 | 0.949 | 0.875 | 3.54 | 230 |
| case_ss10 | AlphaFold DB fit + Structor | 0.696 | 0.772 | 0.905 | 0.834 | 4.91 | 515 |

- Structor on top of the fitted model covered more than its refinement on 6 of 9 maps (case_ss01 0.997 against 0.217:
  only 22 % of the deposited residues lay within 3 Å of the refined fit; case_ss03 0.994 against 0.749; case_ss02,
  06, 07, 08 by 0.7-19.7 points) and less on 3 (case_ss05 0.828 against 0.995, case_ss09 0.754 against 0.833,
  case_ss10 0.696 against 0.893). On those three the rigid full-length model is off its density in parts that Refine model's morphing moves
  into place; Structor keeps the start residues that still read density, holds them in the first refinement and
  takes traced residues only where the start model leaves a position free, so a misplaced part stays misplaced.
- On case_ss04 the fit placed the model off the density (Refine model coverage 0.000); Structor refused the start
  model (median backbone 0.38 z, under 1).
- With the AlphaFold DB model as start, C does not reach the Model from sequence start (C above) on the three maps
  that need domain motion; Model from sequence's PAE domains, docked and morphed, are the start the defaults are
  measured with.

## First evaluation (code of 2026-12-11)

| case | res (Å) | sym | deposited Cα | arm | coverage | register | in density | Cα rmsd (Å) | FSC 0.5 masked (Å) | CC_mask | clashscore | Rama out (%) | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| case_ss01 | 2.85 | C1 | 628 | A | - | - | - | - | - | - | - | - | no fragment placed |
| case_ss01 | 2.85 | C1 | 628 | B | 0.992 | 1.000 | 0.992 | 0.345 | 3.08 | 0.864 | 0.92 | 0.0 | 221 |
| case_ss01 | 2.85 | C1 | 628 | C | - | - | - | - | - | - | - | - | no start model (A failed) |
| case_ss02 | 3.3 | C1 | 718 | A | 0.880 | 0.992 | 0.895 | 0.428 | 3.4 | 0.848 | 1.69 | 0.0 | 332 |
| case_ss02 | 3.3 | C1 | 718 | B | **0.990** | 0.993 | 0.999 | 0.537 | 3.43 | 0.832 | 2.95 | 0.14 | 150 |
| case_ss02 | 3.3 | C1 | 718 | C | 0.988 | 0.990 | 0.999 | 0.556 | 3.43 | 0.809 | 1.62 | 0.57 | 601 |
| case_ss03 | 2.77 | C1 | 788 | A | 0.755 | 1.000 | 0.755 | 0.394 | 2.98 | 0.906 | 0.93 | 0.0 | 212 |
| case_ss03 | 2.77 | C1 | 788 | B | 0.999 | 1.000 | 0.999 | 0.452 | 2.98 | 0.891 | 1.82 | 0.51 | 91 |
| case_ss03 | 2.77 | C1 | 788 | C | **1.000** | 1.000 | 1.000 | 0.437 | 2.95 | 0.885 | 1.37 | 0.25 | 317 |
| case_ss04 | 3.24 | C6 | 1350 | A | 0.444 | 0.990 | 0.449 | 0.733 | 3.67 | 0.769 | 3.66 | 0.0 | 97 |
| case_ss04 | 3.24 | C6 | 1350 | B | 0.687 | 0.843 | 0.941 | 1.116 | 3.76 | 0.729 | 8.53 | 3.48 | 100 |
| case_ss04 | 3.24 | C6 | 1350 | C | **0.808** | 0.914 | 0.945 | 0.979 | 3.82 | 0.714 | 4.29 | 2.3 | 814 |
| case_ss05 | 3.5 | C1 | 1566 | A | **0.991** | 0.998 | 0.996 | 0.593 | 3.65 | 0.879 | 2.96 | 0.13 | 134 |
| case_ss05 | 3.5 | C1 | 1566 | B | 0.887 | 0.977 | 0.926 | 0.726 | 3.65 | 0.846 | 3.1 | 0.22 | 135 |
| case_ss05 | 3.5 | C1 | 1566 | C | 0.989 | 0.994 | 0.992 | 0.675 | 3.65 | 0.842 | 1.59 | 0.58 | 648 |
| case_ss05 | 3.5 | C1 | 1566 | C, `start_hold` 0 | 0.985 | 0.994 | 0.996 | 0.618 | 3.65 | 0.871 | 3.36 | 0.0 | 1199 |
| case_ss06 | 2.62 | D5 | 1890 | A | **0.942** | 0.934 | 0.968 | 0.874 | 3.25 | 0.792 | 4.72 | 0.0 | 176 |
| case_ss06 | 2.62 | D5 | 1890 | B | 0.875 | 0.932 | 0.962 | 0.898 | 3.25 | 0.786 | 2.66 | 0.54 | 132 |
| case_ss06 | 2.62 | D5 | 1890 | C | 0.936 | 0.937 | 0.968 | 0.907 | 3.39 | 0.749 | 1.75 | 0.35 | 782 |
| case_ss06 | 2.62 | D5 | 1890 | C, `start_hold` 0 | 0.935 | 0.944 | 0.971 | 0.860 | 3.25 | 0.779 | 4.66 | 0.2 | 858 |
| case_ss07 | 2.68 | C1 | 3054 | A | 0.939 | 0.999 | 0.942 | 0.322 | 2.85 | 0.883 | 1.45 | 0.21 | 275 |
| case_ss07 | 2.68 | C1 | 3054 | B | **0.993** | 0.996 | 0.997 | 0.380 | 2.88 | 0.876 | 1.08 | 0.36 | 138 |
| case_ss07 | 2.68 | C1 | 3054 | C | 0.992 | 0.995 | 0.995 | 0.383 | 2.9 | 0.852 | 0.97 | 0.35 | 991 |
| case_ss08 | 3.1 | D2 | 2780 | A | 0.909 | 0.996 | 0.915 | 0.361 | 2.93 | 0.900 | 1.12 | 0.0 | 282 |
| case_ss08 | 3.1 | D2 | 2780 | B | 0.953 | 0.979 | 0.977 | 0.455 | 2.97 | 0.874 | 1.19 | 0.46 | 181 |
| case_ss08 | 3.1 | D2 | 2780 | C | **0.960** | 0.979 | 0.983 | 0.457 | 2.97 | 0.860 | 1.42 | 0.11 | 933 |
| case_ss09 | 3.25 | C1 | 3056 | A | **0.836** | 0.894 | 0.909 | 1.007 | 3.34 | 0.817 | 2.54 | 0.0 | 626 |
| case_ss09 | 3.25 | C1 | 3056 | B | 0.716 | 0.865 | 0.902 | 0.920 | 3.34 | 0.806 | 3.82 | 0.44 | 177 |
| case_ss09 | 3.25 | C1 | 3056 | C | 0.829 | 0.877 | 0.945 | 1.024 | 3.37 | 0.768 | 1.72 | 0.09 | 1247 |
| case_ss10 | 2.58 | C1 | 3896 | A | 0.889 | 0.976 | 0.912 | 0.592 | 2.81 | 0.895 | 2.66 | 0.0 | 591 |
| case_ss10 | 2.58 | C1 | 3896 | B | 0.936 | 0.963 | 0.976 | 0.696 | 2.88 | 0.847 | 2.21 | 0.4 | 137 |
| case_ss10 | 2.58 | C1 | 3896 | C | **0.960** | 0.968 | 0.985 | 0.634 | 2.81 | 0.875 | 2.01 | 0.33 | 1238 |

Bold: the highest coverage of the map. These seconds were measured without the machine's load logged; the timing
comparison is the final table.

- Coverage: C was highest on 4 of the 9 maps where it could run (case_ss03, 04, 08, 10; by 0.1-12 percentage points),
  within 0.3 points of the highest on 3 (case_ss02 and 07 below Structor alone, case_ss05 below Model from sequence),
  and below Model from sequence on 2 (case_ss06 0.936 vs 0.942, case_ss09 0.829 vs 0.836). On case_ss01 Model from
  sequence placed no fragment, so there was no start model. C did not beat both other arms on every map.
- C was never far from the better of the two: its coverage was at most 0.7 points below the better arm and up to 12
  points above it (case_ss04, a C6 map where Model from sequence placed 2.6 of 6 copies and Structor alone traced
  many residues out of register).
- Clashscore: C was lowest of the three on 6 of 9 maps. CC_mask was lower for C than for the better of A and B on
  all 9 maps (by 0.020-0.055), and its register on case_ss09 (0.877) was below Model from sequence's (0.894) while
  more of its residues lay in density (0.945 vs 0.909): traced residues added there were partly out of register.
- Time: C took 3.5-9 times as long as Structor alone (317-1247 s against 91-221 s, including Model from sequence's
  97-626 s). Build missing parts (`start_fill`) took most of C's own time: 24-480 s on case_ss02, 03 and 05 (1-17
  residues built), its 600 s limit on the other six, where it built 7-24 residues of 40-124 missing parts.
- `start_hold` 0: on case_ss06 coverage 0.935 against 0.936 with hold, register 0.944 against 0.937, clashscore 4.66
  against 1.75; on case_ss05 coverage 0.985 against 0.989, clashscore 3.36 against 1.59. The hold is kept at 1.

Not a default next step: because C does not beat both arms on every map, Model from sequence does not suggest it.

## Trimming and replacement of misplaced start residues

`trimsim` and `swapsim` in the script, on the deposited model of each of the ten maps (seed 0): 20 runs of 8 residues
each moved 2, 4 or 6 Å (one random direction per run).

Trimming alone (`start_trim`; share of the moved residues dropped / share of the others dropped, mean over the ten maps):

| trim | moved 2 Å | moved 4 Å | moved 6 Å | others |
|---|---|---|---|---|
| 0.2 | 0.117 | 0.327 | 0.437 | 0.0035 |
| 0.3 | 0.228 | 0.483 | 0.569 | 0.014 |
| 0.4 | 0.349 | 0.644 | 0.701 | 0.030 |
| 0.5 | 0.487 | 0.778 | 0.821 | 0.055 |
| 0.6 | 0.623 | 0.871 | 0.905 | 0.097 |

A residue moved by a few Å often lies in other density, so the map value alone finds about two thirds of them at 0.4.
The comparison with the trace finds more: with the deposited model so damaged as the start model and the case's
Structor-alone trace, trimming at 0.4 plus the replacement of start residues more than 3 Å from the traced residue at
their position (where the traced backbone reads the map better) gave way to the trace for 1483 of 1538 residues moved
4 Å (0.964) and 1417 of 1528 moved 6 Å (0.927), and for 733 of 1525 moved 2 Å (0.481; 2 Å is within the 3 Å at which
a start residue counts as agreeing with the trace). Of the residues not moved, 513 of 18333 (0.028) gave way, mostly
trimmed weak residues at chain ends and loops where the trace has a residue at the same position.

On the Model from sequence start models of case_ss02 - 04, few residues were more than 3 Å off (5, 1 and 3); trimming at
0.4 dropped 2, 0 and 4 residues that were not off and none of those that were (`trim` in the script).

## Design changes during the evaluation

The first design took the start model's density out of the detector's candidates before tracing and forced the
register of the new fragments into the sequence ranges the start model lacked. On case_ss02 it traced 55 residues
where Structor alone placed 716, coverage 0.947 against 0.990 for Structor alone (case_ss03: 1.000). Tracing the map as
without a start model and combining afterwards gave 0.989 on case_ss02 (this design). Matching whole traced chains to
start chains replaced 224 start residues with residues of other subunits on case_ss04 (C6; a traced chain can join
pieces of different copies); matching linked runs, 7. Trimming without putting residues back left 81 residues of
case_ss05's docked model missing (coverage 0.950 against 0.991 for Model from sequence); with trimmed residues put back
where the trace puts nothing in their place, 0.989. The table above is the final code (cases 7-10 run once with it,
cases 2-6 run again with it).

## Plain mode

CPU, synthetic map: tests/test_structor_start.py::test_plain_mode_unchanged passes on the final code (fingerprints
taken at ffc564332). Exact fingerprints (the float64 coordinates hashed without rounding) of the trace, the built and
the refined models, the rows and the statistics were identical for the code before the start model (ffc564332) and
the final code on each of two CPUs (AMD Zen 5 and Zen 2 workstations). Between the two CPUs the trace was identical
and the built and refined models differed in the last bits, so the stored cross-commit check keeps its tolerance
(1e-4 Å for the built model, 1e-2 Å for the refined model); the test also runs the build a second time with the start
model's settings changed and no start model and requires bit-identical coordinates. The four start settings that plain
jobs now store (`start_file`, `start_trim`, `start_fill`, `start_hold`) are read only when a start model is given.

GPU, case_ss01, structor.build without a start model, two runs of the code before (ffc564332) and three of the code
after (the branch before and after merging the final Build here base): the trace and built models agree to 1.5e-5 Å
and 2e-4 Å between any two runs, the same as between the two runs of the code before; the statistics (candidates,
fragments, residues 659, placed 645, copies) are identical in all five. The refined models' atom counts differ run to
run on the GPU for both codes (code before 4713 and 4714; code after 4694, 4688 and 4681): the side-chain build and
refinement are not bit-reproducible on the GPU, while the steps the start model touches (trace, combination,
refinement restraints) are not run without one.

## Deviations

- case_ss01 has no C result: Model from sequence placed no fragment (best z 4.4 under its z_min 5).
- The hold ablation (`start_hold` 0) ran on case_ss05 and case_ss06 only, with the first code.
- The first evaluation pass ran with the first design; its numbers are given above only where they explain a change.
- Step 1 was not run alone on case_ss02 (only within the `HOLD_SECOND` variants). The step 1 and `HOLD_SECOND` runs
  were made with the code before these corrections, under load average 12-30; their seconds are not used for timing.
- The AlphaFold DB arms ran on a different GPU (NVIDIA RTX PRO 6000 Blackwell Max-Q) from the timing table, on copies
  of the case projects.

## Repeat on the ten entries at bd66951354 (its data file was replaced by the repeat at 1cfcef747, next section)

The ten entries of this record (case_ss01 - 10), every arm at its defaults, rerun with the code of bd66951354 (one job
at a time per GPU; RTX 4500 Ada / RTX A5000, so times are not comparable with the runs above). Data file:
`records/data/structor-start-044.json` (the per-case result files, keyed by case); per case and arm against the run
above: `<paper campaign>/results/bd66951354/sstart.md`. On the C6 assembly (case_ss04) Structor with the
Model from sequence start covered 0.813 of the deposited residues, against 0.692 for Structor alone and 0.444 for the
docked and refined start.

## Repeat at 1cfcef747: the values the manuscript cites (records/data/structor-start-044.json)

The ten entries, every arm at its defaults, at 1cfcef747 (0.4.4): cluster job 96752, all ten entries in turn in one job on
one RTX 4500 Ada, on a node shared with other jobs (1-min load 6.8 - 27 at the entries' starts, in the data file);
bundle <paper campaign>/bundles/amc/SSTART. A = mfs_ref (docked domains refined with RefineModel),
B = structor, C = start (Structor with A's docked model as the start).

| Statement | Value |
|---|---|
| Coverage of C at least the better of A and B | 6 of 10 (case_ss03 +0.0, ss04 +12.3, ss06 +0.1, ss08 +0.7, ss09 +0.8, ss10 +2.4 points); lower on 4 by 0.1 - 0.7 |
| C6 assembly (case_ss04) | C 0.814, B 0.691, A 0.444; register C 0.917, A 0.990 |
| CC_mask, C - B | -0.001 to +0.041 on all ten |
| CC_mask, C against A | lower on 6 (0.009 - 0.035; 0.114 on ss04), higher on 4 (ss01 +0.063, ss03 +0.015, ss06 +0.019, ss10 +0.017) |
| Clashscore, C - higher of A and B | at most 0.5 on 9 of 10; ss06 (D5) +0.57 |
| Time C / A | 1.1 - 1.4 (1.8 on ss04); C / B 1.3 - 5.2; docking 66 - 564 s |
| Whole AlphaFold DB model start, ss04 | rejected, median backbone z 0.70 |
| Whole start, other nine: Structor against RefineModel on the same fitted model | higher on 5 (e.g. ss02 0.843 vs 0.680, ss03 0.994 vs 0.755), lower on 4 |

Against bd66951354 the CC_mask of A is lower on ss01, ss03, ss06 and ss10 (0.882 -> 0.806, 0.936 -> 0.889,
0.846 -> 0.772, 0.932 -> 0.877) with C and B nearly unchanged; RefineModel's B fit at 1cfcef747 weights the shells by
the start model's FSC (`adp_shells` fsc, `adp_neighbour` 30; record refinemodel-adp-shells).

