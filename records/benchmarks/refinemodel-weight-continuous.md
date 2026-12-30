# RefineModel: the map weight chosen continuously from the weight trials

Data: `records/data/refinemodel-weight-continuous.json` (every run below, with each level's trials; the timing runs). Harness:
`scripts/refinemodel_weight_eval.py` (one `refine_model` with the RefineModel job's defaults; the models review's
`evalrep.py` with a mode switch and an optional perturbation of the input coordinates). Development entries only (the
models review's panel); neither blind set was read.

## Why

At each blur level RefineModel runs short whole-model trials at a grid of map weights and took the best trial: the largest
weight whose rms bonds / angles and Ramachandran / rotamer / contact numbers stay within limits relative to the smallest
weight's trial. A trial whose rms angles sit on the limit (3J5P: 0.700 against 0.7 deg) falls on either side of it from one
run to the next (the GPU's sums over repeated indices are added in an order that differs between processes), and the
level's weight moves by a whole grid step (x 1.4 - 2). A second step of the same kind: later levels try 0.5 - 2 x the
previous level's weight, so the trial positions move with that weight and the largest trial within the limits is a
sawtooth of it (a 7 % lower weight at one level can give a 20 % higher one at the next).

## What changed (`modelrefine._pick_weight`, `_soft_largest`, `_near_grid`; `WEIGHT_CONTINUOUS`)

- A trial that keeps its rms limits by less than `WEIGHT_BAND` (0.01 of the limit: 0.007 deg of a 0.7 deg angle limit,
  0.0001 A of a 0.01 A bond limit) counts in part, from fully at that margin to not at all at the limit; the weight lies
  between that trial's and the next smaller one's in proportion. Outside the band the weight is the best trial's, as
  before, and it is never above it. The Ramachandran, rotamer and contact counts move by whole residues and stay limits a
  trial meets or misses.
- Later levels try 0.5 x the previous weight itself (the old rule's lowest trial) and the points of a fixed ladder
  10 x 2^(i/2) (5, 7.07, 10, 14.1, 20, 28.3, 40, ...) above it up to the last below one ladder step past 2 x; that last
  point counts in proportion to how far the window reaches it. The limits (rms and counts) are relative to the trial at
  0.5 x, as in the old rule. Only that trial moves with the previous weight; a ladder point enters or leaves at 0.5 x with
  an interval of length zero, so the weight is continuous in the previous weight. When the previous weight is 10, 20 or 40
  these are the old trials to 1 %. A level has 5 or 6 trials (a refinement 16 - 18, before 16).
- The weight is never above the old rule's choice on the same trials (with a free map: the best free fit among the trials
  within the limits, the old rule's choice), nor below 0.5 x at later levels. Earlier versions of this rule, the limits
  relative to the trials interpolated at 0.5 x or to the ladder point below it, either loosened a count limit or tightened
  it by up to one ladder step against the old rule (review findings, fuzzed); both were dropped.
- A trial with a non-finite number is out of the limits; the limits are then relative to the lowest finite trial and the
  old rule's choice is taken among the finite trials. No finite trial: the old rule. The level's fallback
  (`weight_checkpoint`, always set) holds one trial's own coordinates, weight and geometry; the geometry check after the
  level's refinement takes its limits from that same trial's own geometry, as the old rule from its chosen trial's: the
  fallback always passes its own check. That trial is at or below the old rule's, so the rms limits are not looser in
  practice; the count limits can be (its counts may be higher than the old rule's trial's). Blends of the trials around
  the weight (interpolated geometry, or the stricter of an interpolation and the old trial's) jumped when a trial crossed
  its limit and could fail the fallback's own check; dropped. A weight within 1e-9 (log) of a trial is that trial's
  weight. With feasibility not monotone in the weight (a trial out of the limits between two within them), the weight
  can lie between trials out of the limits; the fallback and its check then come from a trial within them.
- With a free map the weight is a choice among trials (the best free fit within the limits), not continuous in the free
  fit; no job passes a free map today.
- `WEIGHT_CONTINUOUS = False` is the old rule exactly (choice, returned type, trace rows, non-finite numbers scored as
  before); the "old" arm below.

## Development panel (base d6610723d; 9 entries x 6 runs per arm)

Runs: 3 plain runs and 3 with the input coordinates perturbed by N(0, 0.001 A) (seeds 1 - 3) per entry and arm, RefineModel
job defaults, RTX 5090 shared with other work (seconds not comparable). Free FSC = mean FSC to the stated resolution between
the refined model's map and half map 2 in a soft mask 3 A around the atoms, for the three entries refined against half map 1.
Mean +- range (max - min) over the 6 runs; geometry as `refine_model` reports it (geostd targets; rotamer / Ramachandran
outliers in %, contacts per 1000 atoms).

| entry | arm | n | weight | free FSC | bonds A | angles deg | Rama out % | rot out % | contacts |
|---|---|---|---|---|---|---|---|---|---|
| 8S4U | old | 6 | 12.0 ± 0.0 | 0.7792 ± 0.0002 | 0.0028 ± 0.0000 | 0.943 ± 0.003 | 0.00 ± 0.00 | 0.47 ± 0.47 | 0.0 ± 0.0 |
| 8S4U | new | 6 | 12.0 ± 0.0 | 0.7792 ± 0.0001 | 0.0028 ± 0.0000 | 0.942 ± 0.003 | 0.00 ± 0.00 | 0.39 ± 0.47 | 0.0 ± 0.0 |
| 5VY5 | old | 6 | 22.7 ± 8.0 | 0.8638 ± 0.0008 | 0.0038 ± 0.0009 | 1.003 ± 0.068 | 0.00 ± 0.00 | 0.36 ± 0.00 | 0.0 ± 0.0 |
| 5VY5 | new | 6 | 20.0 ± 0.0 | 0.8635 ± 0.0000 | 0.0035 ± 0.0000 | 0.981 ± 0.001 | 0.00 ± 0.00 | 0.36 ± 0.00 | 0.0 ± 0.0 |
| 6CVM | old | 6 | 14.0 ± 0.0 | 0.8217 ± 0.0001 | 0.0033 ± 0.0000 | 1.054 ± 0.001 | 0.00 ± 0.00 | 0.11 ± 0.00 | 0.0 ± 0.0 |
| 6CVM | new | 6 | 14.1 ± 0.0 | 0.8218 ± 0.0000 | 0.0033 ± 0.0000 | 1.055 ± 0.001 | 0.00 ± 0.00 | 0.11 ± 0.00 | 0.0 ± 0.0 |
| 3J5P | old | 6 | 20.0 ± 0.0 | - | 0.0031 ± 0.0000 | 0.932 ± 0.003 | 0.23 ± 0.13 | 4.48 ± 0.20 | 0.0 ± 0.0 |
| 3J5P | new | 6 | 20.0 ± 0.0 | - | 0.0031 ± 0.0000 | 0.931 ± 0.005 | 0.23 ± 0.13 | 4.13 ± 0.61 | 0.0 ± 0.0 |
| 5K12 | old | 6 | 20.0 ± 0.0 | - | 0.0036 ± 0.0000 | 0.971 ± 0.001 | 0.00 ± 0.00 | 0.14 ± 0.00 | 0.0 ± 0.0 |
| 5K12 | new | 6 | 20.0 ± 0.0 | - | 0.0036 ± 0.0000 | 0.971 ± 0.001 | 0.00 ± 0.00 | 0.14 ± 0.00 | 0.0 ± 0.0 |
| 5U6O | old | 6 | 25.8 ± 8.8 | - | 0.0043 ± 0.0011 | 0.969 ± 0.081 | 0.00 ± 0.00 | 0.31 ± 0.75 | 0.0 ± 0.0 |
| 5U6O | new | 6 | 28.3 ± 0.0 | - | 0.0046 ± 0.0001 | 0.991 ± 0.001 | 0.00 ± 0.00 | 0.45 ± 0.30 | 0.0 ± 0.0 |
| 6KFH | old | 6 | 19.6 ± 0.0 | - | 0.0036 ± 0.0000 | 0.977 ± 0.001 | 0.71 ± 0.08 | 0.51 ± 0.05 | 0.0 ± 0.0 |
| 6KFH | new | 6 | 20.0 ± 0.0 | - | 0.0036 ± 0.0000 | 0.981 ± 0.002 | 0.71 ± 0.04 | 0.54 ± 0.05 | 0.0 ± 0.0 |
| 6VXX | old | 6 | 20.0 ± 0.0 | - | 0.0036 ± 0.0000 | 0.992 ± 0.007 | 0.09 ± 0.04 | 1.03 ± 0.12 | 0.0 ± 0.0 |
| 6VXX | new | 6 | 20.0 ± 0.0 | - | 0.0036 ± 0.0000 | 0.991 ± 0.003 | 0.08 ± 0.04 | 1.04 ± 0.12 | 0.0 ± 0.0 |
| 7EZ0 | old | 6 | 29.4 ± 0.0 | - | 0.0026 ± 0.0000 | 0.628 ± 0.003 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.0 ± 0.0 |
| 7EZ0 | new | 6 | 28.0 ± 0.0 | - | 0.0025 ± 0.0000 | 0.612 ± 0.002 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.0 ± 0.0 |

Reading, against the rule set for this change (free FSC and geometry equal or better on every entry beyond run-to-run noise,
spread smaller, time no worse than +10 %):

- The chosen weight has a range of 0 over the 6 runs on 9 of 9 entries; the old rule's spans a whole grid step on 2
  (5VY5 20 / 28, 5U6O 20.6 / 28; in earlier runs of the old rule also 3J5P 20 / 28 at the last level and 3 / 10 / 20 at
  the first). Ranges of the final numbers are equal or smaller on every entry except 3J5P's rotamer outliers (0.61 against
  0.20 %) and 6VXX / 8S4U's equal ones, at an unchanged weight (the rotamer search's own margins, not the weight).
- Equal within the runs' ranges: 8S4U, 6CVM, 3J5P, 5K12, 6VXX. Better geometry: 7EZ0 (28.0 instead of 29.4: angles 0.628 ->
  0.612, the old 29.4 was 42 backed off by 0.7). 5VY5 takes the lower of the old rule's two weights (free FSC 0.8638 ->
  0.8635, inside the old range 0.0008; bonds / angles lower) and 5U6O the upper one (angles 0.969 -> 0.991, inside the old
  range 0.081). 6KFH: 20.0 instead of 19.6, angles +0.004 deg (ranges 0.001 / 0.002), bonds and the counts equal.
- No entry is worse beyond the runs' ranges with a floor for differences no run can resolve (free FSC 0.0002, bonds 0.0001 A,
  angles 0.005 deg - two runs at one weight differed by up to 0.005 deg in the models review -, Ramachandran 0.1 %, rotamers
  0.2 %, contacts 0.5). Without the floor 6KFH's angles (+0.004) would count as worse.
- On the merge base af30263c0 (the polymer-linking CCD restraints and the opt-in rotamer-outlier term, off by default,
  added) one plain run per entry and arm repeats these weights on 9 of 9 entries and its numbers lie within the ranges
  and floors above (the old rule's 5U6O and 5VY5 runs took 20.6 and 20.0 that time).
- Time: the table below (one exclusive GPU): 0.97 x over the panel.

Time: one exclusive GPU of the cluster (RTX-class workstation node, one job, the two arms interleaved entry by entry,
two rounds; code before the merge base's CCD restraint change, same weight code). Seconds of `refine_model` as it
reports them; "after level 1" = total minus the end of the first blur level (the start-up and the first level's trials
are the same in both arms; the start-up alone varied 2 - 5 x between rounds on this node).

| entry | old: total s | new: total s | old: after level 1, s | new: after level 1, s | trials old / new | new / old, total | new / old, after level 1 |
|---|---|---|---|---|---|---|---|
| 8S4U | 70 (60, 80) | 64 (68, 61) | 30 (29, 31) | 34 (36, 33) | 16 / 18 | 0.92 | 1.13 |
| 5VY5 | 81 (113, 48) | 72 (100, 44) | 31 (34, 28) | 31 (35, 26) | 16 / 16 | 0.90 | 0.99 |
| 6CVM | 105 (136, 75) | 99 (118, 80) | 58 (63, 53) | 60 (63, 56) | 16 / 16 | 0.94 | 1.02 |
| 3J5P | 80 (81, 79) | 77 (78, 75) | 50 (53, 47) | 48 (47, 49) | 16 / 16/17 | 0.96 | 0.97 |
| 5K12 | 62 (70, 53) | 61 (70, 52) | 38 (42, 34) | 38 (43, 32) | 16 / 16 | 0.99 | 0.99 |
| 5U6O | 92 (136, 48) | 107 (133, 81) | 32 (37, 28) | 37 (38, 36) | 16 / 16 | 1.16 | 1.13 |
| 6KFH | 148 (185, 110) | 143 (166, 120) | 52 (54, 51) | 55 (55, 54) | 16 / 16 | 0.97 | 1.04 |
| 6VXX | 132 (146, 118) | 108 (116, 99) | 58 (58, 57) | 54 (54, 55) | 16 / 16 | 0.82 | 0.95 |
| 7EZ0 | 75 (80, 70) | 89 (96, 83) | 29 (25, 33) | 33 (35, 31) | 16 / 17 | 1.19 | 1.13 |
| all 9 | 844 | 820 | 379 | 389 | | 0.97 | 1.03 |

Over the panel the refinement took 0.97 x the old rule's time (after level 1: 1.03 x). Per entry the totals lie between
0.82 and 1.19 x, inside the node's round-to-round spread (5VY5 113 / 48 s for one arm); after level 1, where the change
acts, 8S4U (18 trials instead of 16), 7EZ0 (17) and 5U6O are 1.13 x, the others 0.95 - 1.04 x.

## Variants measured and dropped (base 51b6c05ac, plain runs)

| variant | what it did | result |
|---|---|---|
| crossing (no band) | each level's weight where the trials' margin, linear in log weight, meets the limits | weights up at every level (first level 10 -> 15 - 20): angles beyond the old range on 5K12 (0.971 -> 1.017), 6CVM (1.054 -> 1.097), 6VXX (0.990 -> 1.014), 7EZ0 (0.627 -> 0.720), 8S4U (0.942 -> 0.986) |
| 0.845 x the crossing | the crossing scaled to the old rule's mean | 5K12 angles 1.002, 7EZ0 0.671, 8S4U 1.002: still above |
| two-sided band 0.02, every limit | trials just over a limit counted in part | 8S4U (a Ramachandran count 0.003 over its limit at two trials) 12 -> 18.6, angles 0.942 -> 1.017 |
| two-sided band 0.02, counts as steps | as above for rms limits only | 5K12 20 -> 22.6, 6VXX 20 -> 22.3: angles +0.02 where a trial sat 0.004 - 0.016 over the limit in every run |
| one-sided band 0.01 on the moving NEAR grid | the shipped band without the ladder | equal to the old rule on 6 entries, but 3J5P 20 / 24.5 and 5U6O 21 / 28 from run to run: the first level's weight 17.5 instead of 20 moved the later trials past the limit (the sawtooth) |

Trial margins (in the limits' units) of one trial differed from run to run by 0.002 (median over the old rule's repeated
trials; 90th percentile 0.011).
