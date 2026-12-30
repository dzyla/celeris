# Subtomogram de novo start: several starts against one (held out, 2026-12-05)

**Provenance.** Transcribed, not recomputed, from the pre-registered development note of the change (an internal
benchmark note, not part of the release; protocol committed before the runs, results appended after them; commit
c57ccceb8 set the preset from it). No archived run output is released. No shipped script reproduces the whole
comparison; the runs were TomoRefine3D jobs on the public data named.

Question: does TomoRefine3D's de novo start from sphere picks (preset *De novo from picks (bin 6)*) land on the right
lattice register more reliably with four short starts (`denovo_starts` 4, `denovo_particles` 5000) than with one, and
at what cost in time?

Source: copied from the pre-registered development record of the change (protocol committed before the runs, results
appended after them; commit c57ccceb8 set the preset from it). Nothing was re-run for this page.

Cases (held out: never used by an earlier Celeris record): EMPIAR-10164, tilt series TS_02 / TS_04 / TS_05 (A) and
TS_06 / TS_07 / TS_08 (B), from the movies through Celeris' own chain (TomoMotionCtf bin 2, TomoAlign, TomoReconstruct,
TomoPick spheres with radii 330-530 Å and pick seeds 0-5, TomoExtract bin 6, de novo C6, then bin 2); EMPIAR-10499
(10 tilt series, template picks) as a regression check. Score: bin-2 map-model mean FSC 8-6 Å against PDB 5L93
(EMPIAR-10499: 12-8 Å against PDB 8P7X); success = score >= 0.40. Base and four starts of a seed in one process on one
GPU (RTX PRO 4000 Blackwell).

| case | one start, per seed 0-5 | four starts, per seed 0-5 | success one / four | median one / four | time ratio (median) |
|---|---|---|---|---|---|
| A: TS_02/04/05 | .382 .405 -.047 .454 .379 .258 | .568 .573 .559 .578 .566 .563 | 2 / 6, 6 / 6 | .381 / .567 | 1.21-1.37 (1.22) |
| B: TS_06/07/08 | .476 .508 .357 .528 .496 .519 | .589 .569 .589 .582 .586 .586 | 5 / 6, 6 / 6 | .502 / .586 | 1.30-1.36 (1.32) |
| EMPIAR-10499 (12-8 Å) | .200 | .199 .205 .214 .197 .195 .195 | - | .200 / .198 | 1.12-1.19 (1.16) |

De novo seconds: A one start 770-860, four starts 1,001-1,052; B 706-744 and 927-975; EMPIAR-10499 802 and 895-951.

## Each half set chooses its own start (2026-12-23)

From this date `select_start` no longer keeps one start for both half sets by the agreement of its half maps above
`join_halves_a`: each half set keeps the start whose last search fits its own images best (per shell the correlation
of the half's images with their own half map's projections at their best poses, averaged over the same band), and the
run on all particles starts from those two half maps. Check: the held-out pair of the 2026-12-05 study (EMPIAR-10164
TS_45 / TS_54, pick seeds 0-5, the same picks and bin-6 particles), four starts of 5,000 particles, then preset *Bin 2
from picks*; same scorer (bin-2 map-model mean FSC 8-6 Å against PDB 5L93). Earlier column: the four-start arm of
2026-12-05, when one start was kept by the half maps' agreement.

| pick seed | start(s) kept, half 1 / half 2 | start the earlier rule keeps (same runs) | bin-2 8-6 Å | 2026-12-05 |
|---|---|---|---|---|
| 0 | 2 / 2 | 2 | .486 | .512 |
| 1 | 2 / 3 | 3 | .220 | .471 |
| 2 | 2 / 2 | 2 | .460 | .492 |
| 3 | 2 / 2 | 2 | .504 | .499 |
| 4 | 3 / 3 | 3 | .471 | .513 |
| 5 | 3 / 3 | 3 | .495 | .515 |

Registered (>= 0.40): 5 of 6 (2026-12-05: 6 of 6); median .478 (.506). In five seeds both half sets kept the start the
earlier rule keeps, and those maps score .00-.04 below the 2026-12-05 maps of the same choice. In seed 1 the half sets'
fits differ by about 1 % between starts 2 and 3 and each kept a different one; the run on all particles then starts
from half maps of two starts (their FSC: 24.3 Å, against 17.8-18.5 Å in the other seeds) and does not register.
De novo jobs ran on an RTX 2080 Ti shared with a second job: times are not compared.
Seed 1 again with one start for both half sets (evaluation-only code, not shipped; the same four starts): start 3 (the
higher sum of the two half sets' fits) .493, start 2 (half set 1's choice) .509: both register, so the failure comes
from the half sets continuing from different starts, not from either start.
