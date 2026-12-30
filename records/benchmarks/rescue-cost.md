# Refine3D late rescues: what they buy and cost

`late_rescue_auto` (an option, off by default): late rescues at iterations 5 and 7 search every particle for a better
pose in another minimum, only in refinements started from a map (SN 3). This record measures, at the code of the
release, what turning them on buys in map-model FSC and what it costs in compute.

## Protocol

- Code: ecf3711c9 for both arms. Arms (settings only): off = Refine3D defaults (`late_rescue_auto` false), on =
  `late_rescue_auto` true. Seed 1 / the fixed half split.
- Sets (eight, all started from a map): four Refine3D cases of the regression guard (beta-gal 4.4k D2, T20S D7, HCN1
  C4, CB1 C1); three held-out sets of the nine-set comparison (sir C1, cnga1 C4, rool D4); beta-gal 153k D2 (the GPU
  set-up comparison's case C, its refinement input and settings).
- Scorers: the guard's (scripts/regression_guard.py: map-model FSC band in the model mask against the fixed docked
  model); the held-out comparison's quick scorer for sir / cnga1 / rool (band-1 map-model FSC in its common mask, one
  placement); for beta-gal 153k scripts/csbench_score.py `--no-refine --dock-once` (6CVM band 3.2-2.6 Å, model mask).
- Card: one NVIDIA RTX 4500 Ada Generation (24 GB) on a cluster node, both arms of a set one after the other (LSF job
  96682). Not the idle protocol: times compare the two arms of a set, not cards.
- Compute = the job's seconds minus the time it waited for its particle stacks to be read; late rescues = the two
  rescue passes' own seconds from the run log.

## Results

| set | map-model off | on | gain (on - off) | compute s off | on | late rescues s | share of on's compute | moved % at iterations 5 / 7 | resolution off / on (Å) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| beta-gal 4.4k (guard, D2) | 0.5441 | 0.5455 | +0.0014 | 72 | 81 | 9 | 12 % | 3.7 / 0.4 | 3.01 / 2.98 |
| T20S (guard, D7) | 0.6435 | 0.6446 | +0.0011 | 117 | 147 | 19 | 21 % | 1.8 / 0.1 | 2.96 / 2.96 |
| HCN1 (guard, C4) | 0.6847 | 0.6920 | +0.0073 | 225 | 281 | 59 | 20 % | 3.7 / 2.4 | 3.74 / 3.70 |
| CB1 (guard, C1) | 0.5961 | 0.6075 | +0.0114 | 389 | 464 | 79 | 16 % | 2.5 / 1.2 | 3.70 / 3.75 |
| sir (E1, C1) | 0.2197 | 0.2582 | +0.0385 | 468 | 562 | 93 | 17 % | 13.2 / 4.5 | 3.40 / 3.31 |
| cnga1 (E1, C4) | 0.5061 | 0.5186 | +0.0125 | 617 | 710 | 91 | 13 % | 19.1 / 1.4 | 2.83 / 2.79 |
| rool (E1, D4) | 0.2357 | 0.2367 | +0.0010 | 442 | 606 | 138 | 27 % | 0.7 / 0.2 | 3.69 / 3.69 |
| beta-gal 153k (gpu-scaling case C, D2) | 0.5959 | 0.5971 | +0.0012 | 867 | 1448 | 470 | 40 % | 4.4 / 1.2 | 2.65 / 2.65 |

Gain on - off over the eight sets: median 0.0043, smallest 0.0010, largest 0.0385.
Share of the job's compute taken by the late rescues on the four sets with dihedral symmetry (beta-gal 4.4k, T20S,
rool, beta-gal 153k): 12 - 40 %.

Data: `records/data/rescue-cost.json` (per set and arm: map-model, resolution, job / compute / late-rescue seconds,
each rescue's moved share; the beta-gal 153k jobs).
