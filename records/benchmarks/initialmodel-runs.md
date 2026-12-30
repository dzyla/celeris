# InitialModel: measured runs cited by the wiki page

**Provenance.** The first five sections are transcribed, not recomputed, from the messages of commits 2ba6b377e,
1e194d203, 0dfdfc066, d3292989e and bf1de360d (one per section); no archived run output. The simulated kinase arms can be
re-run with scripts/abinitio_small_eval.py (suite, models pka, arms band-standard / band-high); those real-data sections
have no shipped script. The last section (the shift range, 44a067e5b) is read from the runs' own outputs (job
summaries, run logs, score files), whose small files are archived; its runs used scripts/e2_panel.py (Live),
scripts/panel_run.py (the ab initio panel and its score) and scripts/autochain_run.py / autochain_rescore.py (the
workflow without 2D selection).

The wiki page docs/wiki/initialmodel.md cites the runs below. The first five sections copy the numbers from the commit
that measured them (the commit's message holds the run's results); nothing was recomputed. Data sets are public EMPIAR
entries; maps were compared with the deposited map or model named in each section.

## The particle start against the class start (commit 2ba6b377e)

InitialModel with `start` classes and with `start` particles (80 SGD rounds to 10 Å, three starts), each map refined
by Refine3D; one RTX PRO 4500 Blackwell.

| Data set | Particles | Class start | Particle start |
|---|---|---|---|
| PfCRT + Fab in a nanodisc (EMPIAR-10330) | 16,905 | wrong map (map-model FSC 0.5 against PDB 6UKJ 8.87 Å after refinement) | 3.74 Å in 3 of 3 seeds |
| T20S subset, apoferritin, INX-6 | 6,158 / 2,384 / 81,691 | map-model 3.35 / 3.40 / 3.62 Å | the same either way |
| raw T20S picks before 2D cleaning | 9,604 | FSC 0.5 against the final map 54 Å | 9.5 Å in 3 of 3 seeds |

## How the random starts are combined (commit 1e194d203)

Refine3D from each InitialModel map, scored by the correlation with the deposited map (aligned, 15 Å); the agreement
choice (medoid and agreeing starts) against the start chosen by the held-out fit, same code otherwise.

| Data set | Seeds | Agreement choice | Held-out fit |
|---|---|---|---|
| EMPIAR-10671 (C1) | 5 | 0.753 / 0.766 / 0.762 / 0.772 / 0.759 | 0.744 / 0.763 / 0.665 / 0.727 / 0.749 |
| EMPIAR-10345 (C1) | 3 | 0.767 / 0.656 / 0.696 | 0.761 / 0.626 / 0.609 |
| EMPIAR-10028 (C1) | 3 | 0.871 in every run | 0.871 in every run |
| EMPIAR-10216 (O), one seed of five | 1 | 0.559 (two of three starts the same wrong map, correlation 0.958 with each other) | 0.902 |

## The symmetry route, the band and the shift range on the ab initio panel (commit 0dfdfc066)

Ab initio panel: 29 public particle sets, two seeds, each map refined from the job's poses; right = fold-check
correlation at 8 Å against the deposited map at the set's right level. Defaults (`sym_route` auto, `band` auto,
`sgd_shift_a` 0) against the direct route in the standard band.

| Sets | Runs right, defaults | Runs right, direct route, standard band |
|---|---|---|
| All | 39 / 57 | 23 / 58 |
| C1 | 15 / 25 | 7 / 26 |
| Cn | 7 / 12 | 6 / 12 |
| Dn | 13 / 16 | 6 / 16 |
| O | 4 / 4 | 4 / 4 |

Streptavidin (EMPIAR-10335 and EMPIAR-10641): 2 / 2 runs right each, against 0 / 2. The high band costs 5 to 50 times
the time of the standard band.

## Band high on hemoglobin, and which refinement measures it (commit d3292989e)

EMPIAR-10250 (hemoglobin, 64 kDa, 20,000 blob-picked particles from 165 movies, 1.117 Å/px, C1, RTX PRO 4000
Blackwell); maps against PDB 6NBC, masked FSC 0.5 / 0.143, better hand.

| Run | Reported resolution, validation status | Map against model, FSC 0.5 / 0.143 |
|---|---|---|
| Refine3D continued from the band high map's poses | 4.12 Å, "unknown" | 12.0 / 3.8 Å |
| Refine3D searching all orientations again, the band high map as reference | 9.32 Å, "verified" | 11.9 / 7.4 Å |

## The class check on near-spherical particles (commit bf1de360d)

The class check's measured correlation against the expectation for a right map, $\sqrt{a_p / a_c}$, on a map made
during collection (Live) of apoferritin, EMPIAR-10216: projections' angular share 1.93 % against a floor of 0.12 %;
expected 0.38, measured 0.43 (the check abstains). EMPIAR-13508 (Live): expected 0.49, measured 0.56 (abstains).
On the maps of the wrong-map study with a Class2D behind them, wrong-map warnings: wrong maps 3 of 46 before and after;
right maps 2 of 38 before, 0 of 38 after.

## The shift range when 2D classes are centred off their particles (commits 9e17496fc to c8b76a85c, in 44a067e5b)

With `sgd_shift_a` 0, InitialModel searches particles up to 1.25 x the 90th percentile of the input particles' 2D
offsets, at least 0.1 x the mask diameter (0dfdfc066). From 44a067e5b a 2D class counts as centred off its particles
when its median offset is above 0.15 x the mask and its particles' box centres lie mostly on one side of the class image
(the vectors u = -R(-psi) t, summed, longer than half the sum of their lengths). The particles of such classes are left
out of the percentile when they hold more than 10 % (and less than all) of the particles and the other particles' 90th
percentile is within 0.1 x the mask. Numbers in this section are from the runs' own outputs (job summaries, run logs and score files).

### EMPIAR-13508 apoferritin during collection (Live, unattended)

The first 120 movies, Live's defaults, 2D selection by the `resolution` rule, no person in the loop; two RTX A6000
48 GB; maps scored against PDB 7A4M assembly 1. At 1cfcef747 the kept classes (30 of 50, 29,552 particles) included
eight classes centred between touching particles, 26 % of the particles, whose offsets set the range.

| Code | InitialModel range | InitialModel map, map-model FSC 0.5 | Duplicates left out by InitialModel | Refine3D, reported | Refine3D, map-model FSC 0.5 | Correct | Wall time |
|---|---|---|---|---|---|---|---|
| 1cfcef747 | 59.9 Å | 22 Å (wrong map) | 6,612 | 2.82 Å | 22.12 Å | no (InitialModel and Refine3D flagged) | - |
| 9e17496fc | 21.1 Å | 5.78 Å | - | 1.67 Å | 1.675 Å | yes | about 35 min |
| f2f2fdd67 | 21.1 Å | 5.78 Å | - | 1.66 Å | 1.671 Å | yes | 34.5 min |
| 946cd4323 | 21.1 Å | 5.78 Å | 731 | 1.68 Å | 1.671 Å | yes | 34.5 min |
| 44a067e5b | 21.1 Å | 5.78 Å | 731 | 1.68 Å | 1.672 Å | yes | 33.8 min |
| c1b648145 | 21.1 Å | 5.78 Å | 728 | 1.67 Å | 1.675 Å | yes | 33.8 min |

Every run after 1cfcef747 had 0 interventions and no warning; 5.78 Å is the Nyquist limit of the binned ab initio
(2.89 Å/px). The run of record is the one at c1b648145 (the 0.4.4 code; workstation, two RTX A6000, 2026-12-28; run again
because MotionCtf's handling of this data set's refused gain changed after 44a067e5b): InitialModel logged "without the 8
classes centred off their particles (7,574 of 29,552 particles ...)" and searched up to 21.1 A; Refine3D kept 29,167
particles (385 duplicates left out), CC_mask 0.885, 3DFSC sphericity 0.997; the session took 33.8 min (2,026 s; final map
at 1,966 s). The model leg on that map (FitModel of 7A4M assembly 1, Structor, RefineModel on one RTX A6000 of the same
workstation; MolProbity from Phenix 1.21.2 on a cluster CPU node): FitModel correlation 0.745 (one copy, the map's own
hand); C-alpha RMSD of the built and refined model to 7A4M 0.227 Å over 4,126 pairs, sequence identity 1.0; RefineModel
CC_mask 0.859, Q-score 0.852; MolProbity score 0.61, clashscore 0.29, Ramachandran favoured 98.7 % and outliers 0.44 %,
rotamer outliers 0 %. At 44a067e5b the same session gave 29,163 particles (389 duplicates), 3DFSC sphericity 0.996,
FitModel 0.746, RefineModel CC_mask 0.860 / Q-score 0.851, MolProbity 0.58 (clashscore 0.21, favoured 98.6 %, outliers
0.48 %). The same leg on the wrong map of
an earlier commit (2c01b9015) gave FitModel 0.43 on the other hand, 191 residues built at sequence identity 0.27.

The same 2D selection with the range set by hand (InitialModel at 1cfcef747, seed 0):

| Range | 21.1 Å | 32.5 Å | 42.2 Å | 50 Å | 59.9 Å |
|---|---|---|---|---|---|
| Map | right | right | wrong | wrong | wrong |
| Map-model FSC 0.5 | 5.78 Å | 5.78 Å | 22.5 Å | 22.6 Å | 22.1 Å |
| Duplicates | 730 | 970 | 2,078 | 6,104 | 6,612 |

The sets that the 2D-offset range of 0dfdfc066 helped need 37-48 Å (EMPIAR-10507 47.5 Å, EMPIAR-11673 41.1 Å,
EMPIAR-11675 37.1 Å), so no cap on the range alone separates them from this one.

### Which inputs the rule changes

A dry run of the rule on the jobs' own inputs covered 200 unique 2D-derived InitialModel inputs of the 0.4.4 benchmark
runs and the route-study panel. Three change: the EMPIAR-13508 run above (59.9 -> 21.1 Å) and two EMPIAR-10444 inputs (below);
none of the 25 route-study sets changes. The class-start check (`start_check`) takes the range over every particle of
the 2D run, rejected classes included: of 124 such InitialModels none changes (where off-centre classes hold more than
10 % of the particles, the other particles' 90th percentile is 0.114-0.172 x the mask).

Without the condition on the other particles (f2f2fdd67) the rule also cut sets whose particles are off-centre in every
class, and two lost: a ring set picked on one spot of the rim (EMPIAR-11842; ab initio fold check 0.555 / 0.577 against
0.716 / 0.730 at its old range, 58.6 against 67.2 Å) and a Live session of EMPIAR-11347 (0 of 2 seeds right at
41.1 Å against 1 of 2 at 46.1 Å).

### EMPIAR-10444 (CALHM1, C8, 179 Å mask)

The off-centre classes of this set sit between crowded particles. Arms run on the same input with the old and the new
range; the InitialModel and Refine3D maps scored by the route study's fold check (correlation at 8 Å with the deposited
model's map) and the Refine3D map by the ab initio panel's score (map-model FSC 0.5 against PDB 6LMT; right when at most
twice the reported resolution and at most 12 Å). One RTX A5000 per arm unless stated. The panel run refines the
InitialModel's particles; the arms on the 1cfcef747 selection used the route study's harness (Refine3D of the selected
particles from the InitialModel's poses), those on the 44a067e5b selection the panel's.

The 2D selection of the panel's run from movies at 1cfcef747 (23 of 50 classes, 47,867 particles; old range 56.0 Å,
new 18.9 Å; arms at f2f2fdd67, which gives this input the shipped range):

| Run | Range | Seed | InitialModel fold check | Refine3D, reported | Refine3D fold check | Map-model FSC 0.5 | Right by the panel's rule |
|---|---|---|---|---|---|---|---|
| panel run (RTX 4500 Ada) | 56.0 Å | 0 | 0.671 | 3.18 Å | 0.687 | 3.19 Å | yes |
| arm | 56.0 Å | 0 | 0.680 | 3.43 Å | 0.700 | 3.19 Å | yes |
| arm | 56.0 Å | 1 | 0.693 | 3.05 Å | 0.711 | 6.25 Å | no |
| arm | 18.9 Å | 0 | 0.676 | 3.21 Å | 0.685 | 3.16 Å | yes |
| arm | 18.9 Å | 1 | 0.676 | 3.32 Å | 0.690 | 6.47 Å | yes |

The 2D selection of the panel's run from movies at 44a067e5b (16 of 50 classes, 32,874 particles: the run's Class2D
differed from 1cfcef747's; old range 53.3 Å, new 17.9 Å; arms at 44a067e5b):

| Run | Range | Seed | InitialModel fold check | Refine3D, reported | Refine3D fold check | Map-model FSC 0.5 | Right by the panel's rule |
|---|---|---|---|---|---|---|---|
| panel run | 17.9 Å | 0 | 0.617 | 3.36 Å | 0.631 | 7.04 Å | no |
| arm | 17.9 Å | 1 | 0.618 | 3.18 Å | 0.638 | 7.11 Å | no |
| arm | 53.3 Å | 0 | 0.606 | 3.40 Å | 0.616 | 6.51 Å | yes |
| arm | 53.3 Å | 1 | 0.623 | 3.32 Å | 0.646 | 7.17 Å | no |

On both selections the map-model FSC 0.5 of a Refine3D map falls near 3.2 Å or at 6.2-7.2 Å whatever the range, and the
rule then turns on the reported resolution; on the 44a067e5b selection every run reads 6.5-7.2 Å and its InitialModel
starts saw a narrower range of views (50-58 % of directions occupied, against 59-75 % on the 1cfcef747 selection at
either range). The new range left out fewer duplicates (248-260 against 2,404-2,632 on the 44a067e5b selection; 1,831-2,833
against 10,023-10,467 on the 1cfcef747 one), and its InitialModel took 2,233-3,068 s against 3,061-11,629 s at the old
range (two old-range arms fell back to the direct route after their C1 map did not hold the C8 axes). Over the two
selections (the 44a067e5b panel run counted as the new range's seed 0 there) the panel's rule finds 2 of 4 runs right
at either range. The panel's entry for this set was already not right at b593e6df (3.32 Å, map-model 6.69 Å).

The workflow without 2D selection, its route R (InitialModel on the particles of the selected 2D classes, 52,233
particles, the same selection at 1cfcef747 and 44a067e5b; old range 56.2 Å, new 17.9 Å); arms at f2f2fdd67 on the
1cfcef747 input, route study's harness:

| Range | Seed | InitialModel fold check | Duplicates | Refine3D, reported | Refine3D fold check | Map-model FSC 0.5 (panel's score) |
|---|---|---|---|---|---|---|
| 56.2 Å | 0 | 0.690 | 9,708 | 3.15 Å | 0.694 | 3.09 Å |
| 56.2 Å | 1 | 0.691 | 10,347 | 3.15 Å | 0.706 | 3.13 Å |
| 17.9 Å | 0 | 0.678 | 1,864 | 3.18 Å | 0.688 | 3.11 Å |
| 17.9 Å | 1 | 0.683 | 1,569 | 3.15 Å | 0.693 | 3.10 Å |

The InitialModels took 11,375 / 3,624 s at the old range and 2,745 / 3,165 s at the new one.

The workflow rerun at 44a067e5b (routes R, A and B3; one RTX A5000; 0 interventions), against its run at 1cfcef747;
map-model FSC 0.5 by the workflow study's score against PDB 6LMT, and the correlation at 8 Å with the deposited map in
the model's mask:

| Route | 1cfcef747: reported / map-model FSC 0.5 / correlation | 44a067e5b: reported / map-model FSC 0.5 / correlation |
|---|---|---|
| R (InitialModel range 56.2 -> 17.9 Å) | 3.15 Å / 6.40 Å / 0.935 | 3.11 Å / 3.19 Å / 0.924 |
| A (InitialModel on all 84,395 particles; range unchanged) | 3.21 Å / 7.54 Å / 0.882 | 3.18 Å / 6.46 Å / 0.877 |
| B3 (HeteroRefine of A's particles from R's map) | 3.25 Å / 6.41 Å / 0.938 | 3.25 Å / 6.56 Å / 0.927 |

Route R's map-model FSC 0.5 is now within 1.03 x its reported resolution (2.03 x before), and the route took 3,419 s
against 4,374 s. Against twice the reported resolution, route R now passes (it did not at 1cfcef747), route A fails at
both commits, and route B3 sits at the boundary (6.41 Å before, 6.56 Å now, against 6.50 Å). By the later rescore of the
workflow study (no comparator map for this set) every route passes at both commits.
