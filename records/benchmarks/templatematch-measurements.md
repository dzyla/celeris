# TemplateMatch: stage cuts, depth aliases and the false-discovery rate

**Provenance.** Transcribed, not recomputed, from the messages of the commits named in each section. Every number
here is stated in a commit message, except the mean projection correlations of `stage_expect`, which are stated in the
code comment that commit 8df1f4ac4 added; no archived run output. No shipped script reproduces the real-data numbers;
the planted-particle cases come from the simulations of tests/test_tm_filter_omit.py and tests/test_tm2d_ghosts.py,
which assert bounds, not these values.

Values copied from the messages of the commits that measured them (hashes below); no value was recomputed for this
page. Other TemplateMatch measurements are in tm2d-audit, tm2d-betagal-current (data file) and benchmark-e2e.

## Stage cuts scaled with the search (commits 8df1f4ac4, 2026-12-02, and fd7acf079, 2026-12-13)

3.5 Å searches. Planted particles: simulated micrographs, 192 particles per noise level.

| case | fixed cuts | scaled cuts |
|---|---|---|
| 60 Å particles, found at noise 1.0 / 1.5 / 2.0 | 15 / 1 / 0 | 22 / 4 / 0 |
| 60 Å particles, the default cascade before scaling against the exhaustive mode (noise 1.0 / 1.5 / 2.0) | 11 / 4 / 1 of 36 / 17 / 10 | - |
| 112 Å and 164 Å particles | the cuts as set | the same search |
| EMPIAR-10644 beta-galactosidase (205 Å), 40 micrographs: search time | 22.1 s | 94.6 s (cuts lowered about 13 %, 5 - 13 x the sites) |
| the same: recall of 3,029 independently refined particles | 0.9696 | 0.9736 (+12 particles) |
| EMPIAR-11544 lamellae (60S, 342 Å), images 105 and 138: recall of the deposited peaks / of the deposited peaks the statistic detects when evaluated at them ("exhaustive set" in the commit message; see tm2d-audit) | 0.9312 / 0.9667 | 0.9312 / 0.9667, the same time |

Mean correlation between projections at 8 Å (`stage_expect`, from the code comment of commit 8df1f4ac4): 0.02 for the
60S ribosome, 0.74 for a 60 Å pseudo-atomic test particle. A threshold of 4 set by hand (three 480 x 480 px simulated
micrographs, tests/test_tm_filter_omit.py's rules case): 1,753 candidates stored instead of 71.

## Depth aliases (commits 5e7f3b9d6, 98262a873 and d81d13c5d, 2026-11-08)

Simulated beta-galactosidase micrographs.

| case | before the rules | after |
|---|---|---|
| D2 particle searched with D2: second picks within 4 Å of a true particle at a depth alias (160 - 840 Å above or below it, at its pose up to D2) | 22 and 26 (two runs) | 0 and 0, recall and precision 1.0 |
| the same particle searched as C1 | 1 duplicate | 1 duplicate |
| nearly symmetric particle (beta-galactosidase without one quarter) searched as C1: aliases at about 180 deg | 43 | 25 (recall 1.0) |
| EMPIAR-11544, 10,751 picks (C1) | - | none dropped |

## False-discovery rate against decoys (commits f5d322e4a and f9aa36b60, 2026-12-07)

Cascade defaults; `fdr` 0.05 against the $z$ threshold.

| data | picks, z / FDR 5 % | other values, z / FDR 5 % |
|---|---|---|
| EMPIAR-11544, 30 lamella images | 10,751 / 13,549 | recall of the deposited peaks 0.924 / 0.954; of the deposited peaks the statistic detects when evaluated at them ("exhaustive" in the commit message) 0.968 / 0.968; phase-randomised images 23 / 0 picks (commit message only) |
| beta-galactosidase, 48 micrographs, D2, a map of the same data as template | 13,720 / 15,396 | precision 0.607 / 0.546; reconstruction at the TM poses 2.839 / 2.955 Å |
| the same, an earlier run (commit f5d322e4a) | 13,719 / 15,311 | recall of the refined particles 0.829 / 0.837; pose error 0.50 deg both; reconstruction 2.897 / 2.887 Å |
| a small-protein data set, 2,439 micrographs | 628 (estimated FDR 0.28) / 9,615 | - |
