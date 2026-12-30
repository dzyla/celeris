# E1 addendum: Celeris Refine3D at the released defaults on the nine E1 sets (2026-12)

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

Question: how do the Refine3D defaults that Celeris ships now do on the nine sets of the held-out refinement test
(E1)? E1 ran Celeris at the tag bench-2026-11-27 (348ada74; the Celeris arm as rerun with `split_seed`, a36a548f, E1
amendment 10). After E1 the Refine3D defaults changed: one soft
final iteration (`insertion` "final") and, in a refinement started from a map without poses, two further rescue
passes over all particles at iterations 5 and 7 (`late_rescue_auto`). Only the Celeris arm is run again; the RELION
and cryoSPARC maps are E1's and the RELION-mask addendum's, reused as they are.

E1: records/benchmarks/heldout-refine.md (protocol, amendments, results), data
records/data/heldout-refine.json. RELION-mask addendum: records/benchmarks/heldout-refine-relion-mask.md,
data records/data/heldout-refine-relion-mask.json. Driver: scripts/heldout_refine.py (runs and scoring) and
scripts/heldout_current.py (setup, table, record). Data of this addendum: records/data/heldout-refine-current.json.

## 1. Protocol (written and committed before any run of this addendum)

### Status of the sets

None of the nine sets is held-out for the released defaults.
- Development data: EMPIAR-12180 (sulfite reductase, "sir") and EMPIAR-11797 (RNA polymerase, "rnap0"). The changes
  were chosen on these two sets, the ones on which cryoSPARC was furthest ahead in E1. They are reported apart.
  refine-po-small-2026-11 recorded three seeds of the adopted defaults on them: sir 0.258 / 0.258 / 0.256 and rnap0
  0.157 / 0.154 / 0.154 (band 1, E1 common mask, docked once; its quick scorer, code cc7d7ee1 plus the change). These
  are reproduced here as a check: the new three-seed values are reported beside them, and any difference larger than
  0.005 in a seed's value is stated with what is known of its cause (code since then, the scorer). The check does not
  gate anything.
- The other seven sets were not used to choose the changes, but each was scored with one seed at the adopted defaults
  while the change was evaluated (refine-po-small "Before / after"; the small loss on 12708 was seen and accepted).
  They are therefore not held-out for these defaults either; they are reported as "not used to choose the change".

### Code and environment

- Celeris: origin/main at c354d7f178dfa116ed2d290d1662157192f721f3 (2026-12-08), cloned on the cluster and not
  changed during the study. Its Refine3D defaults include `insertion` "final" and `late_rescue_auto` on (Refine3D
  settings in celeris/jobs_refine3d.py). No package code is changed to improve a result; a failure of the package is
  recorded as a failure.
- Python: a fixed environment on the cluster (Python 3.12.13, PyTorch 2.12.0, CUDA 13.0). E1 ran in another
  environment on the same cluster (the dashboard's, since updated; its PyTorch version at the time was not recorded). This changes no setting; it can change floating-point order and the time.
- Scorer: E1's scorer exactly as in the RELION-mask addendum: scripts/heldout_refine.py `score` and
  scripts/csbench_score.py at bf89342f (a separate checkout of that commit), with relion_postprocess of RELION 5.0.1
  (the cluster's build). The run command and the table are from c354d7f1's scripts.

### Inputs, runs, seeds

- Inputs: E1's prep files, read through links and never written: the same particles.star (the rows after E1's
  duplicate, degenerate-image and missing-stack rules), the same start map (deposited EMDB map on the particle grid,
  low-passed to 30 A), the same symmetry and particle diameter.
- Run: E1's Celeris command (`heldout_refine.py celeris SET SEED --split-seed`, i.e. ImportParticles, ImportMap,
  `prj.run("Refine3D", particles, reference=start, sym, split_seed=SEED)`), with `--arm current`, so the runs have their
  own projects and rows ("Celeris current"). Every other Refine3D setting is the default of c354d7f1.
- Seeds: 1, 2, 3 on every set, as E1's Celeris arm (`split_seed` = the seed; the half split is drawn by the same
  function, refinecore.seeded_halves, unchanged since a36a548f).
- Compute: the cluster's LSF GPU queue, one GPU per refinement, as E1. Each run goes to the GPU type its E1
  run had (E1 rows: RTX 4500 Ada on three nodes, RTX PRO 4500 Blackwell on one), so that each new run has an
  old run of the same seed on the same card type. The 27 runs are bundled into 8 LSF jobs (each runs its refinements
  one after the other), named `heldout_cur_*`. Other users' jobs may run on the same nodes (not idle-protocol,
  as E1).

### Scoring (E1's scorer, unchanged)

- All maps of a set are scored again together, as in the RELION-mask addendum: E1's 27 protocol maps, E1's extra arm
  "Celeris main" (10309), the addendum's RELION mask and RELION mask + Blush maps, and the 3 new maps. The run folder
  is a copy for this study: its rows are the RELION-mask addendum's rows file (which holds E1's rows) with the new rows
  added; E1's and the addendum's folders are only read.
- The common scoring mask and the docked-once placement are made from E1's 27 protocol maps only (`mask_from`); the new
  arm is scored in that mask and with that placement, as the addendum's arms were. The reference frame stays E1's (the
  first RELION map); the new maps are moved into it by the scorer's own rule (E1 amendment 9).
- Control: the rescored band-1 values (docked once and per map) of E1's 27 protocol maps and the addendum's 18 RELION
  maps are compared with the addendum's record; every difference above 0.002 is reported. The tables use this rescoring
  for every arm.
- Primary score: band-1 map-model FSC (band [1.25 d, d], d = the EMDB entry's resolution) in the common mask, docked
  once; with it the per-map placement (E1 amendment 11), band 2, map-model FSC 0.5 and relion_postprocess in the
  common mask.

### Reading

- Per set: old Celeris (the tag), new Celeris (released defaults), RELION at GUI defaults, RELION mask, RELION mask +
  Blush and cryoSPARC NU, three seeds each, from this rescoring.
- Verdicts by E1's frozen rule (rule 1): A is ahead of B when A's worst seed is above B's best seed in band 1, common
  mask, under both placements (docked once and per map); otherwise "within the spread". With it, the RELION-mask
  addendum's rule 2 (the same and both median differences at least 2 x the larger seed spread). Pairs: new Celeris vs
  old Celeris, vs cryoSPARC NU, vs RELION at GUI defaults, vs RELION best configured (per set the configured RELION arm
  with the higher median, as the addendum chose it). 10722 cryoSPARC stays "not read" (E1 amendment 8).
- Across sets: counts per pair, the two development sets apart from the other seven. The unit is the set.
- Time: Refine3D job seconds (summary `seconds`, as E1). Per set, the ratio new / old of the median over the seeds
  whose new and old runs had the same GPU type, and the per-seed ratios. Not idle-protocol.

### Failures

- A run that fails is reported with its error and run again once with the same seed; a second failure stays in the
  table as a failure. A failure of the cluster (a GPU busy or unavailable at start, a host out-of-memory kill) is run
  again on another node of the same GPU type and recorded. A set that cannot run is reported with the reason.

### Amendments

1. (2026-12-08 14:15, during the first runs, before any result) Environment, a correction of section 1: E1's Celeris
   runs record their environment in their run logs: Python 3.12.15, PyTorch 2.14.1 (CUDA 13.0). The new runs use
   Python 3.12.13, PyTorch 2.12.0 (CUDA 13.0), as stated. The import of every set and the loader's storage (int8
   spectra with per-shell scales, the same size in host memory) read the same in both run logs.
2. (2026-12-29, after all results) E1 amendment 13: 10722's cryoSPARC NU with the deposited optics terms converted,
   scored in this study's mask and placement; section 3.

## 2. Results

All 27 runs (9 sets x seeds 1, 2, 3) finished at the first attempt; no run failed and no set was left out. Every run
went to the GPU type of its E1 run of the same seed. All maps were scored by E1's scorer (bf89342f) with no skipped
postprocess. Data: records/data/heldout-refine-current.json (rows and scores),
records/data/heldout-refine-current_summary.json (per-set values, verdicts, times, tallies, control).

### Summary

Band-1 map-model FSC in the common mask, docked once, range over seeds 1-3 (per-seed values, the per-map placement,
band 2, FSC 0.5 and relion_postprocess in the per-set tables below). Verdicts by rule 1; where rule 2 differs it is
given in brackets. "RELION best configured" = the configured RELION arm with the higher median on that set. Time =
ratio new / old of the median Refine3D job seconds on the same GPU type.

| EMPIAR | Sample | Celeris tag (E1) | Celeris released defaults | cryoSPARC NU | RELION GUI defaults | RELION best configured | New vs old | New vs cryoSPARC | New vs RELION best configured | Time new / old |
|---|---|---|---|---|---|---|---|---|---|---|
| 10470 | yeast fatty acid synthase | 0.660-0.660 | 0.671-0.671 | 0.652-0.655 | 0.622-0.626 | 0.652-0.660 (mask + Blush) | new ahead | within the spread | within the spread | x1.74 |
| 12708 | ROOL RNA nanocage | 0.225-0.226 | 0.222-0.222 | 0.233-0.233 | 0.171-0.172 | 0.231-0.232 (mask + Blush) | within the spread | cryoSPARC ahead | RELION ahead | x2.01 |
| 10722 | human CNGA1 channel | 0.460-0.461 | 0.518-0.520 | not read | 0.390-0.392 | 0.405-0.420 (mask) | new ahead | not read | new ahead | x1.68 |
| 10309 | adenosine A2A receptor - mini-Gs - Nb35 | 0.002-0.010 | 0.265-0.273 | -0.005-0.036 | 0.236-0.252 | 0.315-0.327 (mask) | new ahead | new ahead | RELION ahead | x4.41 |
| 10166 | human 26S proteasome with oprozomib | 0.515-0.516 | 0.559-0.560 | 0.480-0.493 | 0.284-0.296 | 0.448-0.472 (mask + Blush) | new ahead | new ahead | new ahead (rule 2: within the floor) | x1.69 |
| 10482 | ISWI - nucleosome | 0.398-0.399 | 0.433-0.434 | 0.362-0.374 | 0.318-0.320 | 0.391-0.394 (mask + Blush) | new ahead | new ahead | new ahead | x2.11 |
| 10253 | TRPV5 W583A in nanodiscs | 0.237-0.239 | 0.294-0.299 | 0.185-0.193 | 0.036-0.053 | 0.074-0.084 (mask) | new ahead | new ahead | new ahead | x3.16 |
| 12180 (development) | sulfite reductase minimal dimer | 0.201-0.210 | 0.257-0.259 | 0.258-0.267 | 0.043-0.047 | 0.120-0.136 (mask + Blush) | new ahead | within the spread | new ahead | x1.86 |
| 11797 (development) | E. coli RNA polymerase elongation complex | 0.144-0.147 | 0.160-0.167 | 0.182-0.196 | 0.118-0.133 | 0.147-0.155 (mask) | new ahead | cryoSPARC ahead (rule 2: within the floor) | within the spread | x1.63 |

### Across sets

The seven sets not used to choose the change (10470, 12708, 10722, 10309, 10166, 10482, 10253):

- New vs old Celeris: new ahead 6, within the spread 1 (12708), under both rules.
- New vs cryoSPARC NU: new ahead 4, cryoSPARC ahead 1 (12708), within the spread 1 (10470), not read 1 (10722), under
  both rules. The tag, rescored here: ahead 3, behind 1, within the spread 2, not read 1.
- New vs RELION at GUI defaults: rule 1 new ahead 7; rule 2 new ahead 6, within the floor 1 (10309).
- New vs RELION best configured: rule 1 new ahead 4, RELION ahead 2 (12708, 10309), within the spread 1 (10470);
  rule 2 new ahead 3, RELION ahead 2, within the floor 1 (10166), within the spread 1. The tag: ahead 2, behind 2,
  within the spread 3.

The two development sets (12180, 11797): new ahead of old on both; vs cryoSPARC within the spread on 12180 and
cryoSPARC ahead on 11797 by rule 1 (within the floor by rule 2); vs RELION best configured new ahead on 12180, within
the spread on 11797.

All nine: new ahead of old on 8, within the spread on 1 (12708); vs cryoSPARC NU ahead 4, behind 2 (12708; 11797 by
rule 1 only), within the spread 2, not read 1.

### Time

The new defaults take 1.6-2.1 x the tag's Refine3D time on seven sets (same GPU type, ratio of medians), 3.2 x on 10253
and 4.4 x on 10309. On 10253 and 10309 the map-start recovery (annealed multi-basin search, gated on undecided poses)
ran; it is a released default that came after the tag. The tag's 10309 runs ended early on a wrong map (97-140 s, band 1
0.002-0.010); E1's extra arm "Celeris main" 1dd9c9fb, which already had the recovery, took 596-627 s against 604-618 s
here, so on 10309 the ratio measures the recovery running at all, not a slower recovery.

### Reproduction check (development sets)

- 12180: 0.259 / 0.257 / 0.258 against 0.258 / 0.258 / 0.256 in refine-po-small-2026-11 (differences +0.001 / -0.001
  / +0.002): reproduced.
- 11797: 0.160 / 0.167 / 0.166 against 0.157 / 0.154 / 0.154 (+0.003 / +0.013 / +0.012): seeds 2 and 3 are above the
  earlier numbers by more than 0.005. The earlier numbers came from the quick scorer at an earlier commit (cc7d7ee1);
  the cause (code changed since, mainly the map-start recovery and its gate, or the scorer) was not traced. The
  difference is in Celeris's favour and does not change any verdict on this set against the earlier record's numbers.

### Control

E1's 27 protocol maps and the addendum's 18 RELION maps rescored here against the RELION-mask addendum's record: 276
band-1 values. Outside 10470 the largest difference is 0.0013. On 10470 the docked-once values differ by up to 0.0041
and the per-map values by up to 0.022 from the addendum's record, and reproduce E1's own record: the docked-once
placement here has E1's correlation (0.7818; the addendum's was 0.7798). The tables use this rescoring for every arm,
so the arms of a set are scored in one placement. Per-value list in the summary JSON (`control`).

### Notes

- Premature scoring: before the last runs had finished, three scoring jobs were started by mistake (from a false
  completion signal) and stopped; their output was set aside and the scoring was run again from the start after every
  run had finished. Nothing from them enters the tables.
- One run (10482 seed 1, RTX PRO 4500 Blackwell) shared its node with those scoring jobs; its time ratio to the tag's
  seed 1 (x1.65) is below the set's other two (x2.08, x2.11), and its band 1 (0.433) is that of the other seeds.
- For the paper: the released Refine3D defaults differ from the tag by more than the soft final iteration and the late
  rescues; the map-start recovery (annealing, gated) is also a default now, and it is what ran on 10253 and 10309.

### Per set

Rescored values of every arm (rule 1 = E1's frozen rule / rule 2 = with the 2 x seed-spread floor). "Celeris current"
= released defaults, "Celeris" = the tag.

### 10470 yeast fatty acid synthase, 2.6 MDa (D3; band 1 3.62-2.9 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.660 / 0.660 / 0.660 | 0.660 | 0.000 | 0.656 / 0.657 / 0.657 | 0.883 / 0.883 / 0.883 | 3.00 / 3.00 / 3.00 | 2.95 / 2.95 / 2.95 | 532 / 319 / 316 |
| Celeris, released defaults (c354d7f1) | 0.671 / 0.671 / 0.671 | 0.671 | 0.000 | 0.670 / 0.669 / 0.669 | 0.884 / 0.884 / 0.884 | 2.98 / 2.98 / 2.98 | 2.95 / 2.95 / 2.95 | 1064 / 549 / 554 |
| cryoSPARC NU (E1) | 0.653 / 0.655 / 0.652 | 0.653 | 0.003 | 0.651 / 0.653 / 0.671 | 0.874 / 0.876 / 0.874 | 3.00 / 3.00 / 3.00 | 2.95 / 2.95 / 2.95 | 1032 / 1092 / 1088 |
| RELION 5, GUI defaults (E1) | 0.624 / 0.626 / 0.622 | 0.624 | 0.004 | 0.627 / 0.631 / 0.627 | 0.874 / 0.875 / 0.872 | 3.03 / 3.03 / 3.03 | 2.98 / 3.00 / 3.00 | 3354 / 3372 / 3252 |
| RELION 5 mask (addendum) | 0.640 / 0.636 / 0.637 | 0.637 | 0.004 | 0.641 / 0.653 / 0.650 | 0.880 / 0.880 / 0.880 | 3.00 / 3.03 / 3.00 | 2.98 / 2.98 / 2.98 | 9649 / 5739 / 7789 |
| RELION 5 mask + Blush (addendum) | 0.652 / 0.656 / 0.660 | 0.656 | 0.007 | 0.651 / 0.678 / 0.658 | 0.885 / 0.885 / 0.886 | 3.00 / 3.00 / 3.00 | 2.98 / 2.98 / 2.98 | 8458 / 13281 / 14453 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / Celeris current ahead (median difference +0.011 once, +0.013 per map, floor 0.000); Celeris current vs cryoSPARC: within the spread / within the spread (median difference +0.018 once, +0.016 per map, floor 0.006); Celeris current vs RELION: Celeris current ahead / Celeris current ahead (median difference +0.047 once, +0.043 per map, floor 0.007); Celeris current vs RELION best configured: within the spread / within the spread (median difference +0.015 once, +0.011 per map, floor 0.015); Celeris vs cryoSPARC: within the spread / within the spread (median difference +0.007 once, +0.004 per map, floor 0.006); Celeris vs RELION: Celeris ahead / Celeris ahead (median difference +0.036 once, +0.030 per map, floor 0.007); Celeris vs RELION best configured: within the spread / within the spread (median difference +0.003 once, -0.001 per map, floor 0.015)

Best configured RELION arm on this set (higher median): RELION mask Blush.

Time, new / old (Refine3D job seconds): seed 1 532 -> 1064 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x2.00); seed 2 319 -> 549 s (RTX PRO 4500 Blackwell -> RTX PRO 4500 Blackwell, x1.72); seed 3 316 -> 554 s (RTX PRO 4500 Blackwell -> RTX PRO 4500 Blackwell, x1.75); ratio of medians over the 3 seeds on the same card type: x1.74.

### 12708 ROOL RNA nanocage, 1.7 MDa (D4; band 1 3.88-3.1 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.225 / 0.226 / 0.225 | 0.225 | 0.001 | 0.224 / 0.226 / 0.225 | 0.583 / 0.583 / 0.583 | 3.88 / 3.88 / 3.88 | 3.69 / 3.71 / 3.74 | 257 / 248 / 251 |
| Celeris, released defaults (c354d7f1) | 0.222 / 0.222 / 0.222 | 0.222 | 0.001 | 0.225 / 0.225 / 0.225 | 0.584 / 0.584 / 0.584 | 3.88 / 3.88 / 3.88 | 3.77 / 3.77 / 3.79 | 505 / 476 / 505 |
| cryoSPARC NU (E1) | 0.233 / 0.233 / 0.233 | 0.233 | 0.001 | 0.232 / 0.233 / 0.233 | 0.589 / 0.589 / 0.590 | 3.85 / 3.85 / 3.85 | 3.69 / 3.69 / 3.69 | 2227 / 1242 / 2531 |
| RELION 5, GUI defaults (E1) | 0.172 / 0.171 / 0.171 | 0.171 | 0.002 | 0.177 / 0.175 / 0.175 | 0.553 / 0.550 / 0.552 | 4.13 / 4.13 / 4.13 | 3.88 / 3.91 / 3.91 | 1592 / 1764 / 1729 |
| RELION 5 mask (addendum) | 0.204 / 0.203 / 0.204 | 0.204 | 0.001 | 0.207 / 0.205 / 0.206 | 0.568 / 0.567 / 0.569 | 3.91 / 3.91 / 3.91 | 3.85 / 3.82 / 3.85 | 6453 / 5445 / 3092 |
| RELION 5 mask + Blush (addendum) | 0.231 / 0.232 / 0.232 | 0.232 | 0.001 | 0.230 / 0.230 / 0.231 | 0.595 / 0.595 / 0.595 | 3.85 / 3.85 / 3.85 | 3.69 / 3.71 / 3.69 | 7218 / 5768 / 13988 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: within the spread / within the spread (median difference -0.004 once, -0.000 per map, floor 0.003); Celeris current vs cryoSPARC: cryoSPARC ahead / cryoSPARC ahead (median difference -0.011 once, -0.008 per map, floor 0.001); Celeris current vs RELION: Celeris current ahead / Celeris current ahead (median difference +0.051 once, +0.049 per map, floor 0.004); Celeris current vs RELION best configured: RELION best configured ahead / RELION best configured ahead (median difference -0.010 once, -0.006 per map, floor 0.001); Celeris vs cryoSPARC: cryoSPARC ahead / cryoSPARC ahead (median difference -0.007 once, -0.008 per map, floor 0.003); Celeris vs RELION: Celeris ahead / Celeris ahead (median difference +0.054 once, +0.049 per map, floor 0.004); Celeris vs RELION best configured: RELION best configured ahead / RELION best configured ahead (median difference -0.006 once, -0.005 per map, floor 0.003)

Best configured RELION arm on this set (higher median): RELION mask Blush.

Time, new / old (Refine3D job seconds): seed 1 257 -> 505 s (RTX PRO 4500 Blackwell -> RTX PRO 4500 Blackwell, x1.96); seed 2 248 -> 476 s (RTX PRO 4500 Blackwell -> RTX PRO 4500 Blackwell, x1.93); seed 3 251 -> 505 s (RTX PRO 4500 Blackwell -> RTX PRO 4500 Blackwell, x2.01); ratio of medians over the 3 seeds on the same card type: x2.01.

### 10722 human CNGA1 channel, apo (C4; band 1 3.25-2.6 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.460 / 0.461 / 0.461 | 0.461 | 0.001 | 0.468 / 0.470 / 0.470 | 0.847 / 0.846 / 0.847 | 2.76 / 2.76 / 2.73 | 2.86 / 2.86 / 2.89 | 305 / 564 / 560 |
| Celeris, released defaults (c354d7f1) | 0.519 / 0.520 / 0.518 | 0.519 | 0.001 | 0.527 / 0.528 / 0.527 | 0.856 / 0.855 / 0.855 | 2.73 / 2.73 / 2.70 | 2.79 / 2.76 / 2.76 | 487 / 954 / 938 |
| cryoSPARC NU (E1) | -0.074 / -0.074 / -0.074 | -0.074 | 0.000 | -0.074 / -0.074 / -0.073 | 0.112 / 0.111 / 0.111 | 4.26 / 4.26 / 4.26 | 3.24 / 3.24 / 3.24 | 916 / 805 / 827 |
| RELION 5, GUI defaults (E1) | 0.391 / 0.390 / 0.392 | 0.391 | 0.002 | 0.396 / 0.392 / 0.392 | 0.827 / 0.830 / 0.833 | 2.83 / 2.79 / 2.83 | 2.96 / 2.96 / 2.96 | 7668 / 7046 / 8525 |
| RELION 5 mask (addendum) | 0.420 / 0.412 / 0.405 | 0.412 | 0.015 | 0.424 / 0.416 / 0.412 | 0.838 / 0.836 / 0.831 | 2.76 / 2.79 / 2.83 | 2.96 / 2.96 / 2.89 | 17527 / 9410 / 18438 |
| RELION 5 mask + Blush (addendum) | 0.403 / 0.392 / 0.404 | 0.403 | 0.012 | 0.442 / 0.439 / 0.434 | 0.810 / 0.799 / 0.818 | 2.86 / 2.86 / 2.83 | 2.89 / 2.93 / 2.89 | 20053 / 15228 / 27591 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / Celeris current ahead (median difference +0.058 once, +0.057 per map, floor 0.003); Celeris current vs cryoSPARC: not read / not read; Celeris current vs RELION: Celeris current ahead / Celeris current ahead (median difference +0.128 once, +0.135 per map, floor 0.004); Celeris current vs RELION best configured: Celeris current ahead / Celeris current ahead (median difference +0.106 once, +0.111 per map, floor 0.029); Celeris vs cryoSPARC: not read / not read; Celeris vs RELION: Celeris ahead / Celeris ahead (median difference +0.070 once, +0.077 per map, floor 0.004); Celeris vs RELION best configured: Celeris ahead / Celeris ahead (median difference +0.049 once, +0.054 per map, floor 0.029)

Best configured RELION arm on this set (higher median): RELION mask.

Time, new / old (Refine3D job seconds): seed 1 305 -> 487 s (RTX PRO 4500 Blackwell -> RTX PRO 4500 Blackwell, x1.60); seed 2 564 -> 954 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x1.69); seed 3 560 -> 938 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x1.68); ratio of medians over the 3 seeds on the same card type: x1.68.

### 10309 adenosine A2A receptor - mini-Gs - Nb35, 137 kDa (C1; band 1 5.14-4.11 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.010 / 0.007 / 0.002 | 0.007 | 0.008 | 0.004 / 0.007 / 0.002 | 0.042 / 0.036 / 0.028 | 12.35 / 12.35 / 12.35 | 10.03 / 10.03 / 8.92 | 97 / 140 / 139 |
| Celeris, released defaults (c354d7f1) | 0.267 / 0.273 / 0.265 | 0.267 | 0.008 | 0.414 / 0.424 / 0.402 | 0.372 / 0.361 / 0.354 | 8.92 / 8.92 / 8.92 | 4.34 / 4.22 / 4.22 | 604 / 611 / 618 |
| cryoSPARC NU (E1) | 0.036 / -0.005 / 0.007 | 0.007 | 0.041 | 0.044 / -0.003 / 0.010 | 0.129 / 0.046 / 0.059 | 11.46 / 13.38 / 13.38 | 7.29 / 9.44 / 9.44 | 301 / 160 / 140 |
| RELION 5, GUI defaults (E1) | 0.238 / 0.236 / 0.252 | 0.238 | 0.016 | 0.337 / 0.336 / 0.362 | 0.442 / 0.467 / 0.457 | 7.64 / 7.64 / 7.30 | 4.72 / 4.72 / 4.72 | 3762 / 5038 / 2968 |
| RELION 5 mask (addendum) | 0.327 / 0.325 / 0.315 | 0.325 | 0.011 | 0.468 / 0.462 / 0.462 | 0.497 / 0.499 / 0.493 | 6.98 / 6.17 / 6.98 | 4.46 / 4.46 / 4.46 | 20873 / 17427 / 13218 |
| RELION 5 mask + Blush (addendum) | 0.031 / 0.033 / 0.023 | 0.031 | 0.009 | 0.024 / 0.032 / 0.029 | 0.062 / 0.060 / 0.057 | 16.05 / 16.05 / 16.05 | 3.82 / 3.73 / 3.65 | 34156 / 76897 / 79908 |
| Celeris main 1dd9c9fb (E1 extra arm; not read) | 0.245 / 0.240 / 0.256 | 0.245 | 0.016 | 0.378 / 0.372 / 0.400 | 0.313 / 0.311 / 0.328 | 9.44 / 9.44 / 8.92 | 4.22 / 4.34 / 4.34 | 626 / 627 / 596 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / Celeris current ahead (median difference +0.259 once, +0.410 per map, floor 0.017); Celeris current vs cryoSPARC: Celeris current ahead / Celeris current ahead (median difference +0.260 once, +0.404 per map, floor 0.081); Celeris current vs RELION: Celeris current ahead / within the floor (median difference +0.029 once, +0.077 per map, floor 0.032); Celeris current vs RELION best configured: RELION best configured ahead / RELION best configured ahead (median difference -0.058 once, -0.048 per map, floor 0.022); Celeris vs cryoSPARC: within the spread / within the spread (median difference +0.001 once, -0.006 per map, floor 0.081); Celeris vs RELION: RELION ahead / RELION ahead (median difference -0.230 once, -0.333 per map, floor 0.032); Celeris vs RELION best configured: RELION best configured ahead / RELION best configured ahead (median difference -0.317 once, -0.458 per map, floor 0.022)

Best configured RELION arm on this set (higher median): RELION mask.

Time, new / old (Refine3D job seconds): seed 1 97 -> 604 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x6.25); seed 2 140 -> 611 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x4.37); seed 3 139 -> 618 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x4.45); ratio of medians over the 3 seeds on the same card type: x4.41.

### 10166 human 26S proteasome with oprozomib (C1; band 1 4.75-3.8 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.515 / 0.516 / 0.515 | 0.515 | 0.000 | 0.511 / 0.514 / 0.511 | 0.681 / 0.681 / 0.681 | 4.10 / 4.10 / 4.10 | 4.03 / 4.06 / 4.03 | 1066 / 590 / 583 |
| Celeris, released defaults (c354d7f1) | 0.560 / 0.559 / 0.559 | 0.559 | 0.002 | 0.560 / 0.559 / 0.559 | 0.694 / 0.693 / 0.693 | 4.06 / 4.06 / 4.06 | 3.92 / 3.92 / 3.95 | 2027 / 989 / 998 |
| cryoSPARC NU (E1) | 0.493 / 0.480 / 0.481 | 0.481 | 0.012 | 0.493 / 0.481 / 0.481 | 0.677 / 0.672 / 0.671 | 4.18 / 4.22 / 4.22 | 4.06 / 4.10 / 4.10 | 868 / 672 / 672 |
| RELION 5, GUI defaults (E1) | 0.284 / 0.291 / 0.296 | 0.291 | 0.012 | 0.352 / 0.354 / 0.351 | 0.524 / 0.534 / 0.541 | 6.47 / 6.37 / 6.37 | 4.45 / 4.35 / 4.45 | 27218 / 26944 / 29342 |
| RELION 5 mask (addendum) | 0.422 / 0.418 / 0.414 | 0.418 | 0.008 | 0.450 / 0.449 / 0.451 | 0.621 / 0.618 / 0.614 | 4.31 / 4.31 / 4.35 | 4.18 / 4.18 / 4.14 | 62994 / 105035 / 112297 |
| RELION 5 mask + Blush (addendum) | 0.455 / 0.472 / 0.448 | 0.455 | 0.025 | 0.536 / 0.530 / 0.535 | 0.617 / 0.633 / 0.612 | 4.27 / 4.18 / 4.27 | 4.03 / 4.03 / 4.03 | 166166 / 136662 / 138281 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / Celeris current ahead (median difference +0.044 once, +0.048 per map, floor 0.003); Celeris current vs cryoSPARC: Celeris current ahead / Celeris current ahead (median difference +0.078 once, +0.078 per map, floor 0.025); Celeris current vs RELION: Celeris current ahead / Celeris current ahead (median difference +0.268 once, +0.207 per map, floor 0.024); Celeris current vs RELION best configured: Celeris current ahead / within the floor (median difference +0.105 once, +0.024 per map, floor 0.049); Celeris vs cryoSPARC: Celeris ahead / Celeris ahead (median difference +0.035 once, +0.030 per map, floor 0.025); Celeris vs RELION: Celeris ahead / Celeris ahead (median difference +0.224 once, +0.160 per map, floor 0.024); Celeris vs RELION best configured: within the spread / within the spread (median difference +0.061 once, -0.024 per map, floor 0.049)

Best configured RELION arm on this set (higher median): RELION mask Blush.

Time, new / old (Refine3D job seconds): seed 1 1066 -> 2027 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x1.90); seed 2 590 -> 989 s (RTX PRO 4500 Blackwell -> RTX PRO 4500 Blackwell, x1.68); seed 3 583 -> 998 s (RTX PRO 4500 Blackwell -> RTX PRO 4500 Blackwell, x1.71); ratio of medians over the 3 seeds on the same card type: x1.69.

### 10482 ISWI - nucleosome, ADP-BeF (crosslinked) (C1; band 1 4.21-3.37 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.398 / 0.399 / 0.398 | 0.398 | 0.002 | 0.396 / 0.398 / 0.396 | 0.784 / 0.784 / 0.784 | 3.83 / 3.83 / 3.83 | 3.89 / 3.83 / 3.89 | 177 / 256 / 252 |
| Celeris, released defaults (c354d7f1) | 0.433 / 0.434 / 0.434 | 0.434 | 0.001 | 0.431 / 0.432 / 0.432 | 0.793 / 0.793 / 0.794 | 3.78 / 3.78 / 3.78 | 3.78 / 3.78 / 3.78 | 292 / 533 / 531 |
| cryoSPARC NU (E1) | 0.362 / 0.363 / 0.374 | 0.363 | 0.011 | 0.363 / 0.363 / 0.374 | 0.784 / 0.784 / 0.792 | 3.89 / 3.89 / 3.89 | 3.89 / 3.89 / 3.89 | 332 / 316 / 373 |
| RELION 5, GUI defaults (E1) | 0.319 / 0.318 / 0.320 | 0.319 | 0.002 | 0.318 / 0.319 / 0.318 | 0.741 / 0.739 / 0.744 | 3.95 / 3.95 / 3.95 | 4.01 / 4.01 / 4.01 | 2611 / 2361 / 1884 |
| RELION 5 mask (addendum) | 0.365 / 0.367 / 0.367 | 0.367 | 0.002 | 0.367 / 0.368 / 0.367 | 0.766 / 0.766 / 0.768 | 3.89 / 3.89 / 3.89 | 3.89 / 3.89 / 3.95 | 8683 / 15009 / 13002 |
| RELION 5 mask + Blush (addendum) | 0.394 / 0.391 / 0.393 | 0.393 | 0.002 | 0.401 / 0.403 / 0.400 | 0.776 / 0.771 / 0.776 | 3.83 / 3.83 / 3.83 | 3.83 / 3.83 / 3.83 | 17872 / 7292 / 20168 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / Celeris current ahead (median difference +0.036 once, +0.036 per map, floor 0.004); Celeris current vs cryoSPARC: Celeris current ahead / Celeris current ahead (median difference +0.071 once, +0.069 per map, floor 0.023); Celeris current vs RELION: Celeris current ahead / Celeris current ahead (median difference +0.116 once, +0.114 per map, floor 0.004); Celeris current vs RELION best configured: Celeris current ahead / Celeris current ahead (median difference +0.041 once, +0.031 per map, floor 0.005); Celeris vs cryoSPARC: Celeris ahead / Celeris ahead (median difference +0.036 once, +0.033 per map, floor 0.023); Celeris vs RELION: Celeris ahead / Celeris ahead (median difference +0.080 once, +0.078 per map, floor 0.004); Celeris vs RELION best configured: within the spread / within the spread (median difference +0.005 once, -0.005 per map, floor 0.005)

Best configured RELION arm on this set (higher median): RELION mask Blush.

Time, new / old (Refine3D job seconds): seed 1 177 -> 292 s (RTX PRO 4500 Blackwell -> RTX PRO 4500 Blackwell, x1.65); seed 2 256 -> 533 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x2.08); seed 3 252 -> 531 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x2.11); ratio of medians over the 3 seeds on the same card type: x2.11.

### 10253 TRPV5 W583A in nanodiscs (C1; band 1 3.5-2.8 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.237 / 0.239 / 0.237 | 0.237 | 0.002 | 0.252 / 0.253 / 0.253 | 0.712 / 0.713 / 0.711 | 3.39 / 3.39 / 3.39 | 3.35 / 3.35 / 3.39 | 352 / 352 / 270 |
| Celeris, released defaults (c354d7f1) | 0.294 / 0.298 / 0.299 | 0.298 | 0.005 | 0.306 / 0.308 / 0.308 | 0.740 / 0.739 / 0.741 | 3.31 / 3.31 / 3.31 | 3.31 / 3.27 / 3.31 | 1131 / 1112 / 1109 |
| cryoSPARC NU (E1) | 0.193 / 0.190 / 0.185 | 0.190 | 0.007 | 0.195 / 0.192 / 0.194 | 0.666 / 0.661 / 0.654 | 3.52 / 3.52 / 3.52 | 3.39 / 3.39 / 3.39 | 472 / 452 / 420 |
| RELION 5, GUI defaults (E1) | 0.053 / 0.036 / 0.036 | 0.036 | 0.017 | 0.061 / 0.067 / 0.065 | 0.307 / 0.266 / 0.252 | 7.97 / 8.22 / 8.22 | 3.99 / 3.99 / 3.99 | 9877 / 9609 / 11308 |
| RELION 5 mask (addendum) | 0.084 / 0.074 / 0.079 | 0.079 | 0.010 | 0.124 / 0.118 / 0.124 | 0.417 / 0.396 / 0.400 | 6.61 / 6.95 / 6.78 | 3.62 / 3.62 / 3.66 | 25225 / 25682 / 17383 |
| RELION 5 mask + Blush (addendum) | 0.080 / 0.079 / 0.078 | 0.079 | 0.003 | 0.121 / 0.125 / 0.123 | 0.451 / 0.444 / 0.445 | 6.78 / 6.95 / 6.78 | 3.62 / 3.62 / 3.62 | 22528 / 31194 / 28954 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / Celeris current ahead (median difference +0.060 once, +0.055 per map, floor 0.011); Celeris current vs cryoSPARC: Celeris current ahead / Celeris current ahead (median difference +0.107 once, +0.114 per map, floor 0.015); Celeris current vs RELION: Celeris current ahead / Celeris current ahead (median difference +0.261 once, +0.243 per map, floor 0.034); Celeris current vs RELION best configured: Celeris current ahead / Celeris current ahead (median difference +0.219 once, +0.184 per map, floor 0.019); Celeris vs cryoSPARC: Celeris ahead / Celeris ahead (median difference +0.047 once, +0.058 per map, floor 0.015); Celeris vs RELION: Celeris ahead / Celeris ahead (median difference +0.201 once, +0.188 per map, floor 0.034); Celeris vs RELION best configured: Celeris ahead / Celeris ahead (median difference +0.158 once, +0.129 per map, floor 0.019)

Best configured RELION arm on this set (higher median): RELION mask.

Time, new / old (Refine3D job seconds): seed 1 352 -> 1131 s (RTX PRO 4500 Blackwell -> RTX PRO 4500 Blackwell, x3.21); seed 2 352 -> 1112 s (RTX PRO 4500 Blackwell -> RTX PRO 4500 Blackwell, x3.16); seed 3 270 -> 1109 s (RTX PRO 4500 Blackwell -> RTX PRO 4500 Blackwell, x4.11); ratio of medians over the 3 seeds on the same card type: x3.16.

### 12180 sulfite reductase minimal dimer, 124 kDa (C1; band 1 3.47-2.78 A) - development data (the change was chosen on this set)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.210 / 0.209 / 0.201 | 0.209 | 0.009 | 0.209 / 0.211 / 0.199 | 0.782 / 0.779 / 0.783 | 3.45 / 3.45 / 3.45 | 3.35 / 3.35 / 3.40 | 366 / 367 / 431 |
| Celeris, released defaults (c354d7f1) | 0.259 / 0.257 / 0.258 | 0.258 | 0.002 | 0.256 / 0.255 / 0.256 | 0.817 / 0.816 / 0.816 | 3.35 / 3.35 / 3.35 | 3.35 / 3.26 / 3.35 | 714 / 679 / 683 |
| cryoSPARC NU (E1) | 0.267 / 0.259 / 0.258 | 0.259 | 0.009 | 0.269 / 0.267 / 0.265 | 0.834 / 0.819 / 0.820 | 3.31 / 3.35 / 3.35 | 3.18 / 3.18 / 3.18 | 822 / 812 / 807 |
| RELION 5, GUI defaults (E1) | 0.043 / 0.047 / 0.047 | 0.047 | 0.004 | 0.052 / 0.053 / 0.050 | 0.476 / 0.477 / 0.476 | 4.08 / 4.08 / 4.08 | 3.83 / 3.89 / 3.83 | 5531 / 4319 / 5813 |
| RELION 5 mask (addendum) | 0.111 / 0.107 / 0.113 | 0.111 | 0.005 | 0.145 / 0.145 / 0.140 | 0.580 / 0.577 / 0.607 | 3.82 / 3.82 / 3.77 | 3.60 / 3.55 / 3.55 | 5642 / 9597 / 9246 |
| RELION 5 mask + Blush (addendum) | 0.132 / 0.120 / 0.136 | 0.132 | 0.016 | 0.165 / 0.162 / 0.164 | 0.672 / 0.637 / 0.683 | 3.60 / 3.65 / 3.55 | 3.45 / 3.45 / 3.45 | 6737 / 7842 / 7193 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / Celeris current ahead (median difference +0.049 once, +0.046 per map, floor 0.019); Celeris current vs cryoSPARC: within the spread / within the spread (median difference -0.001 once, -0.012 per map, floor 0.019); Celeris current vs RELION: Celeris current ahead / Celeris current ahead (median difference +0.211 once, +0.203 per map, floor 0.007); Celeris current vs RELION best configured: Celeris current ahead / Celeris current ahead (median difference +0.126 once, +0.091 per map, floor 0.031); Celeris vs cryoSPARC: cryoSPARC ahead / cryoSPARC ahead (median difference -0.050 once, -0.058 per map, floor 0.019); Celeris vs RELION: Celeris ahead / Celeris ahead (median difference +0.162 once, +0.157 per map, floor 0.019); Celeris vs RELION best configured: Celeris ahead / Celeris ahead (median difference +0.077 once, +0.045 per map, floor 0.031)

Best configured RELION arm on this set (higher median): RELION mask Blush.

Time, new / old (Refine3D job seconds): seed 1 366 -> 714 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x1.95); seed 2 367 -> 679 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x1.85); seed 3 431 -> 683 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x1.58); ratio of medians over the 3 seeds on the same card type: x1.86.

Check against refine-po-small-2026-11 (adopted defaults, quick scorer): 0.258 / 0.258 / 0.256; here 0.259 / 0.257 / 0.258 (differences +0.001 / -0.001 / +0.002).

### 11797 E. coli RNA polymerase elongation complex, untilted collection (C1; band 1 3.88-3.1 A) - development data (the change was chosen on this set)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.146 / 0.147 / 0.144 | 0.146 | 0.003 | 0.148 / 0.162 / 0.154 | 0.343 / 0.364 / 0.359 | 10.36 / 9.25 / 10.36 | 3.75 / 3.75 / 3.87 | 317 / 276 / 276 |
| Celeris, released defaults (c354d7f1) | 0.160 / 0.167 / 0.166 | 0.166 | 0.006 | 0.168 / 0.176 / 0.168 | 0.368 / 0.387 / 0.380 | 9.25 / 8.35 / 8.35 | 3.70 / 3.75 / 3.70 | 486 / 443 / 450 |
| cryoSPARC NU (E1) | 0.182 / 0.196 / 0.185 | 0.185 | 0.013 | 0.184 / 0.195 / 0.188 | 0.397 / 0.399 / 0.401 | 8.09 / 9.25 / 8.09 | 3.55 / 3.45 / 3.55 | 461 / 363 / 444 |
| RELION 5, GUI defaults (E1) | 0.133 / 0.121 / 0.118 | 0.121 | 0.014 | 0.135 / 0.121 / 0.120 | 0.302 / 0.290 / 0.289 | 10.79 / 10.79 / 10.79 | 3.70 / 3.70 / 3.75 | 5329 / 3904 / 3888 |
| RELION 5 mask (addendum) | 0.147 / 0.151 / 0.155 | 0.151 | 0.008 | 0.176 / 0.182 / 0.184 | 0.346 / 0.339 / 0.352 | 10.36 / 10.36 / 10.36 | 3.65 / 3.60 / 3.65 | 6024 / 9264 / 6014 |
| RELION 5 mask + Blush (addendum) | 0.138 / 0.142 / 0.148 | 0.142 | 0.010 | 0.177 / 0.177 / 0.179 | 0.324 / 0.336 / 0.332 | 10.36 / 10.36 / 10.36 | 3.65 / 3.65 / 3.65 | 15329 / 16408 / 15101 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / Celeris current ahead (median difference +0.020 once, +0.014 per map, floor 0.012); Celeris current vs cryoSPARC: cryoSPARC ahead / within the floor (median difference -0.019 once, -0.020 per map, floor 0.026); Celeris current vs RELION: Celeris current ahead / Celeris current ahead (median difference +0.045 once, +0.047 per map, floor 0.029); Celeris current vs RELION best configured: within the spread / within the spread (median difference +0.015 once, -0.014 per map, floor 0.017); Celeris vs cryoSPARC: cryoSPARC ahead / cryoSPARC ahead (median difference -0.039 once, -0.034 per map, floor 0.026); Celeris vs RELION: Celeris ahead / within the floor (median difference +0.025 once, +0.033 per map, floor 0.029); Celeris vs RELION best configured: RELION best configured ahead / within the floor (median difference -0.005 once, -0.028 per map, floor 0.017)

Best configured RELION arm on this set (higher median): RELION mask.

Time, new / old (Refine3D job seconds): seed 1 317 -> 486 s (RTX PRO 4500 Blackwell -> RTX PRO 4500 Blackwell, x1.53); seed 2 276 -> 443 s (RTX PRO 4500 Blackwell -> RTX PRO 4500 Blackwell, x1.60); seed 3 276 -> 450 s (RTX PRO 4500 Blackwell -> RTX PRO 4500 Blackwell, x1.63); ratio of medians over the 3 seeds on the same card type: x1.63.

Check against refine-po-small-2026-11 (adopted defaults, quick scorer): 0.157 / 0.154 / 0.154; here 0.160 / 0.167 / 0.166 (differences +0.003 / +0.013 / +0.012).

### Tallies of every pair (table script output)

not used to choose the change (7 sets):
- Celeris current vs Celeris: rule 1 Celeris current ahead 6, within the spread 1; rule 2 Celeris current ahead 6, within the spread 1
- Celeris current vs cryoSPARC: rule 1 Celeris current ahead 4, cryoSPARC ahead 1, not read 1, within the spread 1; rule 2 Celeris current ahead 4, cryoSPARC ahead 1, not read 1, within the spread 1
- Celeris current vs RELION: rule 1 Celeris current ahead 7; rule 2 Celeris current ahead 6, within the floor 1
- Celeris current vs RELION best configured: rule 1 Celeris current ahead 4, RELION best configured ahead 2, within the spread 1; rule 2 Celeris current ahead 3, RELION best configured ahead 2, within the floor 1, within the spread 1
- Celeris vs cryoSPARC: rule 1 Celeris ahead 3, cryoSPARC ahead 1, not read 1, within the spread 2; rule 2 Celeris ahead 3, cryoSPARC ahead 1, not read 1, within the spread 2
- Celeris vs RELION: rule 1 Celeris ahead 6, RELION ahead 1; rule 2 Celeris ahead 6, RELION ahead 1
- Celeris vs RELION best configured: rule 1 Celeris ahead 2, RELION best configured ahead 2, within the spread 3; rule 2 Celeris ahead 2, RELION best configured ahead 2, within the spread 3
development (sir, rnap0):
- Celeris current vs Celeris: rule 1 Celeris current ahead 2; rule 2 Celeris current ahead 2
- Celeris current vs cryoSPARC: rule 1 cryoSPARC ahead 1, within the spread 1; rule 2 within the floor 1, within the spread 1
- Celeris current vs RELION: rule 1 Celeris current ahead 2; rule 2 Celeris current ahead 2
- Celeris current vs RELION best configured: rule 1 Celeris current ahead 1, within the spread 1; rule 2 Celeris current ahead 1, within the spread 1
- Celeris vs cryoSPARC: rule 1 cryoSPARC ahead 2; rule 2 cryoSPARC ahead 2
- Celeris vs RELION: rule 1 Celeris ahead 2; rule 2 Celeris ahead 1, within the floor 1
- Celeris vs RELION best configured: rule 1 Celeris ahead 1, RELION best configured ahead 1; rule 2 Celeris ahead 1, within the floor 1

Control (earlier maps rescored against the RELION-mask addendum's record): 276 band-1 values; largest difference 0.0220; 22 above 0.002: fas RELION seed 1 docked once -0.0040; fas RELION seed 1 per map -0.0108; fas RELION seed 2 docked once -0.0039; fas RELION seed 2 per map -0.0092; fas RELION seed 3 docked once -0.0041; fas cryoSPARC seed 1 docked once +0.0023; fas cryoSPARC seed 1 per map -0.0080; fas cryoSPARC seed 2 docked once +0.0032; fas cryoSPARC seed 3 per map +0.0200; fas Celeris seed 1 docked once -0.0035; fas Celeris seed 3 docked once -0.0034; fas Celeris seed 2 docked once -0.0035; fas RELION mask Blush seed 1 docked once -0.0030; fas RELION mask Blush seed 1 per map -0.0163; fas RELION mask Blush seed 2 docked once -0.0031; fas RELION mask Blush seed 2 per map +0.0220; fas RELION mask seed 1 docked once -0.0036; fas RELION mask Blush seed 3 docked once -0.0030; fas RELION mask seed 2 docked once -0.0036; fas RELION mask seed 2 per map +0.0154; fas RELION mask seed 3 docked once -0.0037; fas RELION mask seed 3 per map +0.0094

## 3. E1 amendment 13 (2026-12-29): 10722 cryoSPARC with the deposited optics converted

Written after the results. E1 amendment 8 tabled cryoSPARC NU on 10722 but did not read it: cryoSPARC's Import
Particles left the deposited optics terms at their defaults, while Celeris (ImportParticles) and RELION read them from
the .star. Amendment 8's list of those fields (anisomag, tilt_A, trefoil_A, tetra_A) missed the even terms' isotropic
s^4 part, which lowers the effective Cs from the deposited 2.7 mm to 0.3675 mm, and their s^2 and constant parts (a
defocus and phase change). E1's cryoSPARC run therefore also refined with a wrong effective Cs (2.7 mm) and defocus.
This arm was planned and run on 2026-12-28/29, after every E1, addendum and rc-044 result had been seen, so that
cryoSPARC gets the same inputs as Celeris and RELION on this set; nothing else in the protocol changes. Data:
records/data/heldout-cnga1-cs-optics-044.json (conversion, jobs, fits, scores, check points, control, verdicts).

### Conversion

The deposited optics group (300 kV, Cs 2.7 mm, 0.844 A/px) carries a magnification matrix, a beam tilt of
(-0.134, 0.245) mrad and odd and even Zernike terms up to fourth order. Their model (Zivanov, Nakane & Scheres 2020,
IUCrJ 7:253, doi:10.1107/S2052252520000081): the CTF phase is evaluated at q = M k (M the magnification matrix), with
defocus, Cs and the Zernike sums at q, frequencies in 1/A and unnormalised radial polynomials; the beam tilt tau adds
the axial coma -2 pi Cs lambda^2 |q|^2 (tau . q). Celeris's reader (celeris/optics.py: relion_import,
even_from_relion, odd_from_relion, add_defocus) reads the terms the same way. cryoSPARC's particle fields are written
by our own black-box measured model of them (celeris/optics.py, the comment above `CS_OPTICS` and
`relion_row_from_cryosparc`; scripts/cryosparc_optics_blackbox.py, scripts/cryosparc_anisomag_blackbox.py, record
records/data/cryosparc-anisomag-blackbox.json): tilt_A the coma = Cs x tilt, trefoil_A the threefold astigmatism with
1/3, cs_mm the whole spherical aberration, tetra_A the star aberration pair (S3) then the fourfold astigmatism pair
(A3) with 1/4, anisomag = M - I with the projection and the CTF at q = M k. Each term was written into J82's particles
(every other field unchanged) and compared with cryoSPARC's own measurements on these data: its Global CTF Refinement
(GCR: J410 against E1's map, J413 / J414 against J412's) and NU maps.

| Deposited term | cryoSPARC field | Written (E1) | Measured in cryoSPARC on these data |
|---|---|---|---|
| Cs and the isotropic s^4 even term (6 z(4,0) = -279.6 rad A^4 against the Cs term (pi/2) Cs lambda^3 = 323.6 rad A^4) | cs_mm | 0.3675 mm (2.7) | NU on the set with Cs, magnification and defocus converted (J412): half-map FSC 0.143 2.86 A, as Celeris's E1 maps (E1 cryoSPARC 3.24 A); the GCR even fits print a Cs of 0.357 / 0.349 mm (not applied) |
| magnification matrix | anisomag (M - I) | 0.018467, -0.00554, -0.00566, 0.000001 (0) | J410, fitted from zero: axis -15.7 deg (deposited -15.65 deg), off-diagonal signs as deposited, 70 % of the size after 2 iterations |
| s^2 parts of the even terms | df1_A, df2_A, df_angle_rad of each particle | mean -74.6 A, astigmatism cos 2t -27.8 A, sin 2t +27.5 A (unchanged) | J412, as above |
| constant of the even terms (+0.053 rad of the phase) | phase_shift_rad | -0.053 rad (0) | GCR even fits: -0.055 rad (J413, J414; not applied) |
| beam tilt (coma; Z(3,+-1) = 0) | tilt_A | -Cs tau = (3626, -6620) A (0) | units: cryoSPARC's printed Tilt (A) over Tilt (rad) is the particles' Cs (J410: about 27,000 A per mrad, Cs 2.7 mm); sign: y component negative in every fit. Converged fit (J414, 3 iterations): (905, -4576) A, 0.62 of the length, 17.5 deg away |
| trefoil Z(3,+-3) | trefoil_A (cos 3t, sin 3t) | 3 x coefficient / (2 pi lambda^2) = (4495, 5916) A (0) | J414: (3614, 4730) A, 0.80 of the length, direction within 0.2 deg (in 3t); a factor 1 is excluded (the fits are 2.4-2.6 x its length: J410 2.61 / 2.44, J413 2.41, J414 2.40); the factor 3 is our measured model's |
| anisotropic s^4 even terms Z(4,+-2), Z(4,+-4) | tetra_A (S3 cos 2t, sin 2t; A3 cos 4t, sin 4t) | (296284, 114138, 191042, 75702) A (0) | J414: (73023, 16634, -54213, 24941) A: S3 pair 0.24 of the length, 8 deg away (in 2t); A3 pair 0.29, 134 deg away (in 4t) |
| Z(1,+-1) | - | not written | a shift of 0.02-0.07 A, absorbed by the particle shifts |

cryoSPARC's own converged fits of the odd and anisotropic s^4 terms are shorter than the deposited values: the coma 0.62
of the deposited length and 17.5 deg away, the trefoil 0.80 at the same direction, the S3 and A3 pairs 0.24 and 0.29.
The coma difference is a phase of 0.24 rad at 3.25 A and 0.47 rad at 2.6 A; the written tetra terms are 0.14-0.33 rad
(S3) and 0.02-0.05 rad (A3) in band 1 (3.25-2.6 A). The deposited values are written, as they are the inputs Celeris
and RELION used; the fits may be biased low, and the two are not chosen between by the held-out score.

### Runs and scoring

- J421 (J82 with every term above) -> NU (nonuniform_refine_new; J422 / J423 / J424) at its defaults except refine_symmetry C4
  and random_seed 1 / 2 / 3, from J83's volume (E1's start map), as E1's arm; half maps taken as E1's driver takes
  them. cryoSPARC v5.0.6, one run at a time on an RTX PRO 4000 Blackwell shared with other work, so run times are not
  compared. The convention checks (J410-J414) are listed in the data file; a first build without the constant phase
  (J415) and its NU seed 1 (J416, stopped after 3 min) are not results.
- Check points on the way, not the arm: J412 (Cs, magnification and defocus converted; seed 1) and arm (a), the arm's
  terms with tetra_A at zero (J417; NU J418 / J419 / J420), run before the tetra layout was taken from our measured model.
- E1's scorer at bf89342f, run on the rc-044 rows of 10722's 9 protocol maps plus the new maps. The common mask and
  the docked-once placement come from the 9 protocol maps only (`mask_from`); the new maps are scored in that mask and
  with that placement, as the addendum's arms were.
- Control: all 9 protocol maps reproduce rc-044 exactly (largest band-1 difference 0.0000, docked once and per map); mask 2029.2 nm^3 (fraction 0.1413) and docked-once cc 0.6555, as in rc-044; arm (a), scored again with the arm, gives its first values exactly (0.0000).

### Result

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) |
|---|---|---|---|---|---|---|---|
| cryoSPARC NU, optics converted (this amendment) | 0.469 / 0.453 / 0.470 | 0.469 | 0.017 | 0.468 / 0.466 / 0.469 | 0.867 / 0.850 / 0.868 | 2.76 / 2.76 / 2.76 | 2.86 / 2.86 / 2.86 |
| check point: the same with tetra at zero (arm (a)) | 0.468 / 0.452 / 0.469 | 0.468 | 0.017 | 0.467 / 0.465 / 0.468 | 0.866 / 0.850 / 0.867 | 2.76 / 2.76 / 2.76 | 2.86 / 2.86 / 2.86 |
| check point: J412 (Cs, magnification, defocus only; seed 1) | 0.452 | 0.452 | - | 0.451 | 0.865 | 2.76 | 2.89 |
| cryoSPARC NU (E1; terms left at their defaults) | -0.074 / -0.074 / -0.074 | -0.074 | 0.000 | -0.074 / -0.074 / -0.073 | 0.112 / 0.111 / 0.111 | 4.26 / 4.26 / 4.26 | 3.24 / 3.24 / 3.24 |
| Celeris current (rc-044) | 0.506 / 0.506 / 0.506 | 0.506 | 0.000 | 0.514 / 0.514 / 0.513 | 0.852 / 0.852 / 0.852 | 2.73 / 2.73 / 2.73 | 2.83 / 2.83 / 2.79 |
| RELION 5, GUI defaults (E1) | 0.391 / 0.390 / 0.392 | 0.391 | 0.002 | 0.396 / 0.392 / 0.392 | 0.827 / 0.830 / 0.833 | 2.83 / 2.79 / 2.83 | 2.96 / 2.96 / 2.96 |
| RELION 5 mask (addendum) | 0.420 / 0.412 / 0.405 | 0.412 | 0.015 | 0.424 / 0.416 / 0.412 | 0.838 / 0.836 / 0.831 | 2.76 / 2.79 / 2.83 | 2.96 / 2.96 / 2.89 |
| RELION 5 mask + Blush (addendum) | 0.403 / 0.392 / 0.404 | 0.403 | 0.012 | 0.442 / 0.439 / 0.434 | 0.810 / 0.799 / 0.818 | 2.86 / 2.86 / 2.83 | 2.89 / 2.93 / 2.89 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current (rc-044) vs cryoSPARC optics: Celeris current ahead / Celeris current ahead (median difference +0.037 once, +0.046 per map, floor 0.033); RELION best configured (mask) vs cryoSPARC optics: cryoSPARC optics ahead / cryoSPARC optics ahead (median difference -0.057 once, -0.052 per map, floor 0.033); RELION vs cryoSPARC optics: cryoSPARC optics ahead / cryoSPARC optics ahead (median difference -0.078 once, -0.076 per map, floor 0.033); Celeris released defaults (c354d7f1) vs cryoSPARC optics: Celeris released defaults (c354d7f1) ahead / Celeris released defaults (c354d7f1) ahead (median difference +0.050 once, +0.059 per map, floor 0.033); cryoSPARC (E1) vs cryoSPARC optics: cryoSPARC optics ahead / cryoSPARC optics ahead (median difference -0.543 once, -0.542 per map, floor 0.033); check point arm (a) vs cryoSPARC optics: within the spread / within the spread (median difference -0.001 once, -0.001 per map, floor 0.035)

With its inputs converted, cryoSPARC NU on 10722 has a band-1 median of 0.469 (E1: -0.074). It is ahead of RELION at GUI defaults and of the best configured RELION arm (mask) under both rules, and behind Celeris current under both rules; Celeris current's lead (+0.037 docked once, +0.046 per map) is just above the floor (0.033), which seed 2's spread sets. Seed 2 sits 0.3 deg from the docked-once placement (seeds 1 and 3: 0.2 deg) and scores 0.453 docked once and 0.466 per map (E1 amendment 11); its half-map FSC in band 1 equals seed 3's (0.233). The converted tetra terms change the median by +0.001 (arm (a): 0.468, within the spread); J412, with the odd terms, the constant and tetra at zero, scored 0.452 docked once and 0.451 per map (half-map FSC in band 1 0.215 against 0.233).

For 10722 this section replaces the "not read" of the cryoSPARC pairs in section 2 and in the rc-044 summary; the
tables of section 2 are left as they were made.
