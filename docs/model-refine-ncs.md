# NCS restraints and strict symmetry in RefineModel: measured on public fibril and symmetric maps

RefineModel's `ncs` (copies restrained to each other) and `symmetry` (copies generated from one reference copy by a
stated point group and helical screw) are off by default ([refinemodel](wiki/refinemodel.md), "Copies and symmetry").
They were measured on nine deposited amyloid fibril maps and one D2 enzyme map from the EMDB, each with its deposited
model (scripts/ncsrestr_eval.py).

## Design of the test

- Entries (PDB / EMDB, resolution in Å): 6SDZ / 10150 (2.97), 7Q4B / 13800 (2.5), 6A6B / 6988 (3.07), 6HRE / 3741 (3.2),
  6SSX / 10307 (2.98), 6MST / 9232 (2.7), 6GK3 / 14 (3.98), 5OQV / 3851 (4.0), 7NRQ / 12549 (2.76), and the D2
  enzyme 6CVM / 7770 (1.9; not a fibril, no rise). Rise, twist and point group are those the EMDB entry states for its
  reconstruction. Protein chains of the deposited model, one conformer.
- Start: the deposited model with a smooth random displacement (1.0 Å rms), the first side-chain torsion of every
  residue turned by up to ±15°, and for the fibrils one chain moved along the axis by one rise. The same start for every
  arm; 3 seeds per fibril entry (2 for 6CVM, 6GK3, 5OQV and 7NRQ; 6MST: 1 - 2, the run was stopped).
- Arms: `off` (both settings off, the job's default), `ncs` (`ncs` auto, 0.2 Å, cutoff 1 Å), `sym` (`ncs` auto and `symmetry` as
  stated, `symmetry_tol_a` 6 Å).
- Refined against half map 1 (the full map where the entry has no half maps: 6A6B in this draw, 6SSX, 6GK3); scored by
  the C-alpha and heavy-atom rms to the deposited model, the map-model FSC against half map 2 over 2 r to r (free half; 16
  of 24 paired runs), CC_mask and Q against the full map, MolProbity-type geometry, and the spread of the copies (rms of
  the paired atoms from the group's mean after the best rigid fit).
- The deposited models are not an independent truth (they were refined with the same symmetry in most entries).

## Paired differences against `off` (median, 95 % bootstrap interval, runs better)

24 paired runs per arm (entry and seed), no failures in either arm.

| measure | `ncs` | `sym` |
|---|---|---|
| C-alpha rms to deposited (Å) | -0.035 (-0.048, -0.020), 19 of 24 | -0.032 (-0.098, +0.088), 14 of 24 |
| heavy-atom rms (Å) | -0.060 (-0.094, -0.055), 20 | -0.040 (-0.229, +0.118), 13 |
| free-half FSC | +0.0065 (+0.0021, +0.0108), 12 of 16 | +0.0053 (-0.0089, +0.0292), 11 of 16 |
| CC_mask | +0.0046 (-0.0009, +0.0057), 16 | +0.0038 (-0.0089, +0.0109), 14 |
| Q-score | +0.0054 (-0.0020, +0.0099), 14 | +0.0009 (-0.0357, +0.0130), 12 |
| copies' spread (Å) | -0.204 (-0.235, -0.146), 23 | -0.668 (-0.882, -0.332), 24 |
| clashscore | 0 (-0.65, +0.03) | 0 (-0.75, +0.84) |
| Ramachandran outliers (%) | -0.01 (-0.17, 0) | 0 (-0.14, 0) |
| rotamer outliers (%) | 0 (-0.55, +0.30) | 0 (-0.60, +1.24) |
| rms bonds (Å) | +0.0001 | 0 |
| rms angles (°) | +0.010 | +0.026 |

(The table is all 24 paired runs; the evaluation is `scripts/ncsrestr_eval.py`, and this page is its record.)

## What it shows

- **`ncs` is a small, consistent gain.** Copies end 0.2 Å closer to each other, the free-half FSC rises on 12 of 16
  runs, the geometry is unchanged. Per entry it never costs more than 0.01 in CC_mask.
- **`symmetry` is a large gain where the stated symmetry fits the model, and a loss where it does not.** On 6SDZ (all
  ten copies reproduced by the stated screw within 1.3 Å) the C-alpha rms to the deposited model fell from 1.66 to 0.44 Å,
  the free FSC rose from 0.629 to 0.664 and CC_mask from 0.790 to 0.820; on 7Q4B and 7NRQ the free FSC rose by 0.010 and
  0.005 and the rms fell. On 6SSX, 6A6B and 5OQV the deposited copies follow the EMDB's rise and twist only near the
  reference (the rms to the stated operator grows from 1.2 to 3.5 - 5 Å at the far copies): strict symmetry then cost
  CC_mask 0.10 on 6SSX (0.809 to 0.703) and 5OQV rose in rms from 1.30 to 2.43 Å. The refinement says so: each tied copy
  that differs from the stated operator by more than 1.5 Å is named in the summary (`ncs`), with the advice to check the
  rise, the twist's sign and the symmetry. The stated values must be the map's own, refined to a few hundredths of a
  degree and Å; a short fibril model reproduces them, a long one needs them exact.
- **A chain one register off.** Without the symmetry the displaced chain also pushes its neighbour away (6SDZ: the
  neighbour 0.9 Å to 3.6 Å from the deposited position). With it, the displaced chain is regenerated from the
  reference copy (the copy in the highest density) and the whole fibril is repaired (the rms of 6SDZ above); the
  copy is within `symmetry_tol_a` of its place, which is why that default is 6 Å (4.7 - 4.8 Å = one rise).
- **The D2 enzyme (6CVM, 1.9 Å, 2 seeds)**: the copies' spread fell from 0.22 to 0.06 Å (`ncs`) and 0 (`sym`), C-alpha
  rms 0.26 to 0.19 and 0.21 Å, free FSC 0.665 to 0.667 and 0.665: neutral at this resolution, where each copy has enough
  density.
- **Hard cases.** On 6HRE (two protofilaments, one chain moved) and 5OQV all arms fit the map poorly (CC_mask 0.19 - 0.24)
  and the restraints change little; the starts there are not recovered by any arm.

## What was not done

- The inter-chain backbone hydrogen bonds of the cross-beta ladder carry no restraint of their own: in `sym` they follow
  from the symmetry; in `ncs` they come from the copies' agreement and the contact term. The summary reports the number and
  mean N···O distance of cross-chain contacts at the start and the end (`ladder_start`, `ladder_final`).
- No per-atom down-weighting by the map: the robust form (the restraint stops growing beyond `ncs_cutoff_a`) is the only
  protection where copies really differ.
- No Phenix, Servalcat or Refmac comparison was run (none installed for this test).
- No benchmark of RefineModel at its defaults was run with these settings on; with both off, the refinement is the
  job's default.
- 6MST: one seed only, and its two protofilaments are one NCS group by sequence but not by the stated screw (5 of 11
  copies tied): reported, not part of the table.

## Follow-up: the tolerance `symmetry_tol_a`

- **`symmetry_tol_a` 3 Å against 6 Å** (18 paired runs, 9 entries x 2 seeds, same starts): C-alpha rms +0.008 Å
  (-0.006, +0.070), free FSC +0.0004 (-0.008, +0.031; 12 runs), CC_mask -0.007 (-0.026, -0.0004; 3 of 18 runs higher), Q
  -0.005. At 3 Å the chain moved by a register stays free (on 6SDZ 9 of 10 copies tied, 6SSX 7 - 8 of 9, 5OQV 6 - 7 of 8);
  at 6 Å it is tied to its place. The difference is small and favours 6 Å on CC_mask; the default stays 6 Å. The summary
  counts the tied copies that differ from the stated operator by more than 1.5 Å (`tied_over_1_5_a`).

## Fitting the screw from the model's own copies (`symmetry_fit`, off)

`symmetry_fit` fits the operators once, before the refinement, from the model's own copies. The stated type
and values are the start and are never replaced silently: from the copies the stated operators tie, a robust (soft-L1) least
squares over all their C-alpha atoms finds the rise, the twist and the axis (a point group: the rotation and shift of its
frame); the copies are then tied with those operators. A change below the noise of a model's own copies (a rise of 0.1 Å,
a twist of 0.5°, an axis moved 3° or 3 Å) is not adopted, because a start that is an Ångström off makes the fit follow its own
error: without that floor the fit lost to the stated values on every fibril whose stated values were right (the same
18 pairs: C-alpha rms +0.067 Å, CC_mask -0.016 against `symmetry` with the stated values). The floors were set
from that run, so the numbers below are not independent of them. The summary (`ncs.symmetry.fit`) reports stated and fitted
rise, twist, differences, the copies' median C-alpha rms under each and per copy, whether the screw and the axis were adopted,
and names a difference of more than 0.05 Å or 0.1° in a note. It refuses (the job fails with a message, nothing is tied) when
no copy matches the stated symmetry, when the copies' median rms after the fit is above 3 Å, or when the fitted rise or twist
is more than 10 % or 3° from the stated one.

Same 18 starts as above (9 fibrils + the D2 enzyme, 2 seeds, smooth field 1 Å rms, chi1 ±15°, one chain a rise off), paired
differences of medians (95 % bootstrap interval; runs with a higher value):

| `symmetry_fit` against | C-alpha rms (Å) | free FSC (12 runs) | CC_mask | Q | copies' spread (Å) |
|---|---|---|---|---|---|
| no restraints | -0.063 (-0.293, -0.013); 4 higher | +0.008 (-0.002, +0.022); 9 | +0.015 (+0.002, +0.023); 14 | +0.008 (+0.001, +0.018); 13 | -0.67 (-0.88, -0.41) |
| `symmetry` with the stated values | -0.025 (-0.105, +0.014); 6 | +0.002 (-0.007, +0.014); 7 | +0.005 (-0.002, +0.024); 12 | +0.005 (-0.001, +0.042); 12 | 0 |

Where the stated values do not fit the model the fit decides it: 6SSX (stated 4.8 Å, 0.8°; fitted rise -0.14 and -0.27 Å, twist
-2.1° and -1.6° from it) CC_mask 0.711 and 0.695 with the stated values, 0.796 and 0.787 fitted (no restraints: 0.793 and 0.809);
5OQV (twist -1.4° and -1.3°, rise +0.09 and +0.10 Å) C-alpha rms 2.64 and 2.23 Å stated, 0.74 and 0.88 fitted (no restraints
1.34 and 1.26), free FSC 0.055 and 0.045 stated, 0.212 and 0.161 fitted (no restraints 0.160 and 0.142). Where the stated
values were right the floor kept them: 7Q4B, 7NRQ, 6A6B, 6GK3, 6CVM (screw not adopted; differences from `symmetry` are
those of two GPU runs: C-alpha rms up to 0.12 Å, CC_mask up to 0.05, both signs). On 6SDZ the axis lies 27 - 37 Å off the map's centre and 6 - 7° off z, and the
fit moved it again by more than the floor: C-alpha rms 0.73 and 0.48 Å against 0.44 and 0.36 Å with the stated values (no
restraints 1.66 and 1.37). The poorly fitting 6HRE (CC_mask 0.2) stays poor on every arm.

Strongly perturbed starts (smooth field 3 Å rms, chi1 ±30°, one chain a rise off, one seed, 6 entries; `off`, `symmetry`,
`symmetry_fit`): 4 of 6 fits were refused (median rms of the copies after the fit 3.7 - 4.0 Å, above 3 Å: 7Q4B, 6SSX, 6CVM,
7NRQ), with the message that the copies do not follow one symmetry; the stated-value tie of `symmetry` still ran on those and
was better than no restraints on three of those four (6SSX: worse, CC_mask 0.591 against 0.657). Of the two fits that ran, 5OQV improved (C-alpha rms 1.82 Å against 2.36 stated
and 2.86 off, free FSC 0.115 against 0.048 and 0.042) and 6SDZ did not (1.61 Å against 0.83 stated; the fit moved the rise by
-0.65 Å, 13 %, and the twist by 0.3°: it followed the perturbation). The bounds on the change of the rise (10 %, 0.48 Å)
and of the twist (3°) refuse such a fit; they were set after these runs, and no strongly perturbed start was run again
with them. A start that far off
is better served by `symmetry` with values the map's refinement reported, or by a first refinement without restraints.

## Independent confirmation: six further fibril entries, with the per-atom B (`adp_atom` 30)

Six public entries that were not among the nine used for the floors and bounds, each refined against half map 1 and scored
against the other half (same protocol: smooth field 1 Å rms, chi1 ±15°, one chain a rise off; two seeds; `adp_atom` 30; the
floors and bounds were not changed). Two hamster / mouse prion fibrils (rise 4.79 Å, twist -0.85° and -0.70°), a
transthyretin fibril (4.84 Å, -1.23°), a peptide amyloid (4.76 Å, -2.3°), an alpha-synuclein fibril with a 4.79 Å screw and one with a
2.39 Å, 179.65° screw. Paired differences of medians (95 % bootstrap interval; runs with a higher value), 12 runs each unless said:

| arm against | C-alpha rms (Å) | free FSC | CC_mask | Q | copies' spread (Å) |
|---|---|---|---|---|---|
| `symmetry` (stated) vs no restraints | -0.033 (-0.238, +0.004); 4 | +0.006 (-0.029, +0.017); 8 | +0.006 (-0.014, +0.014); 8 | +0.008 (-0.031, +0.015); 7 | -0.40 (-0.43, -0.31) |
| `symmetry_fit` vs no restraints (10 runs) | -0.067 (-1.44, +0.018); 3 | -0.006 (-0.044, +0.061); 3 | -0.006 (-0.041, +0.096); 3 | -0.004 (-0.068, +0.117); 4 | -0.40 |
| `symmetry_fit` vs `symmetry` (10 runs) | +0.015 (-0.026, +0.075); 6 | -0.010 (-0.021, -0.003); 1 | -0.010 (-0.028, -0.004); 1 | -0.011 (-0.026, -0.003); 1 | 0 |

Here the fit does not help. Two of twelve fits were refused: the model's copies fit a rise of 4.08 Å against the stated 4.79 Å on one
alpha-synuclein start and 1.99 Å against 2.39 Å on a 2.39 Å-screw start, both starts with a chain a rise off. On the transthyretin entry the fit
moved the rise by -0.48 Å (seed 1) and +0.17 Å (seed 2) while the stated values were right (EMDB's): CC_mask 0.82 and 0.84 with the stated
values, 0.78 and 0.82 fitted; with only two copies tied the chain a rise off pulls the fitted rise (a likely cause, not isolated). The fit
adopted a changed screw on 6 of 10 runs and in none was it better than the stated values on CC_mask by more than 0.03 (the best, +0.027, kept the stated screw). On these entries
the stated EMDB values reproduce the model; `symmetry_fit` is for a stated screw that does not, as on the first set. Two of the six entries
(a peptide amyloid and one alpha-synuclein fibril) have chains that the stated screw does not
reach: 2 of 5 and 4 of 9 copies were tied, the rest stay free and are named.

### With the per-atom B

`adp_atom` (the job's default 30) and `ncs` / `symmetry` / `symmetry_fit` work together. With strict symmetry the B of a tied copy is its reference
atom's: each copy's B is fitted, then the reference atom and its copies take the mean (`SymmetryTie.share`), so tied copies carry one B.
With `ncs` restraints alone each copy keeps its own fitted B. Three entries, seed 1, `symmetry_fit` and `ncs` (B values in Å^2; the
mean absolute B difference of a tied copy and its reference before sharing, then after):

| entry | arm | mean B | mean abs B difference of tied copies, fitted | shared |
|---|---|---|---|---|
| transthyretin | `ncs` | 310 (start displaced; as without restraints) | 383 (all copies) | - |
| transthyretin | `symmetry_fit` | 54 | 20 | 0 |
| alpha-synuclein 2.39 Å screw | `ncs` | 44 | 9.7 | - |
| alpha-synuclein 2.39 Å screw | `symmetry_fit` | 44 | 5.2 | 0 |
| prion | `ncs` | 22 | 8.4 | - |
| prion | `symmetry_fit` | 20 | 6.2 | 0 |

The written model's B was read back for five of the confirmation runs: the tied copies' B equal the reference's (difference 0.00).
CC_mask and C-alpha rms of the runs with both on are those of the table above. When the side-chain stage after the refinement
(`build_side_chains`, the job's default) builds a side chain, the copies' side chains and B are made one copy at a time, so they differ again; the log
says so, and `build_side_chains` off keeps them identical. When that stage builds none, the tied copies share one B as without it.
