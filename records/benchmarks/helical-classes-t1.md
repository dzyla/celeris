# Helical classes of two polymorphs: class references at one power per shell (case t1)

Question: why does a two-class helical HeteroRefine of the two tau polymorphs (paired and straight filaments) put
fewer segments in their deposited list's class than a RELION 4 helical Class3D of the same segments, and does matching
the class references' power per shell close the gap?

Data: case t1 - the segments of the deposited per-filament lists, rebuilt by `tau_hetero_eval.py setup` (a development script, not shipped)
(71,325 segments on 2,501 filaments, 78 % in list 1, Fourier-binned to 1.725 A/px). References: the two deposited
maps, each class with its own rise / twist (5.253 A / -1.10 deg and 5.264 A / -1.04 deg at the data's pixel size).
The lists come from a 2D classification, so they are a reference, not the truth. Metric: segments in their list's
class (classes per filament, as the job assigns them), balanced over the two lists in brackets; filaments right.
Cards: RTX A5000 / RTX 4500 Ada / RTX 2080 Ti, shared with other jobs (times are not comparable between rows).
Development data: simulated segments of the two polymorphs made from the same maps (`synth`; sets synA - synE, 8,000
segments on 400 filaments each, known classes); t1 is the evaluation case.

## Diagnosis

1. Start: from the deposited maps the first class choice carries almost no information (98 % of segments in the
   straight-filament class; per-filament AUC of the class-score margin 0.52, per segment 0.60). RELION's first
   iteration is no better (segments in their list's class after a per-filament vote 34.1 %).
2. Drift: started from the lists themselves (oracle start; poses of a consensus refinement with the paired screw,
   5.54 A), the classes hold 86.6 % after the first iteration and lose it over the next ten (74.0 % after 12; class
   sizes 51.8k / 19.5k -> 41.2k / 30.1k, lists 55.8k / 15.6k; these first oracle runs joined the two halves at
   iteration 0, a research-path bug since fixed - with the halves kept: 77.0 %, sizes 43.7k / 27.6k). The minority class's map then holds 0.33 - 0.47 of
   the majority class's power at 15 - 10 A (its half-map FSC 0.67 - 0.31 there, the other's 0.94): a washed-out
   class with a smaller power term wins the low-contrast segments, takes more of them and washes out further.
   At iteration 1 the margins already favour the second class: the best constant offset would give 91.5 % instead
   of 81.6 % (SF-screw poses).

## Change: `class_power` "match" (HeteroRefine helical classes)

Before every pose search and class choice each half's class references are scaled per shell to the classes'
geometric-mean power in that half (phases unchanged; nothing from the other half).

| start | own (before) | match (after) |
|---|---|---|
| lists, consensus poses (oracle; halves joined at iteration 0 by a bug since fixed) | 74.0 % (78.8 %), filaments 73.1 % | 83.7 % (84.1 %), filaments 80.3 % |
| lists, consensus poses (oracle; halves kept) | 77.0 % (80.3 %), filaments 75.4 % | 85.2 % (85.8 %), filaments 80.9 % |
| deposited maps, no poses (the job's default use), seed 1 | 58.2 % (66.3 %), filaments 56.4 % | 66.0 % (73.7 %), filaments 65.3 % |
| the same, seed 2 | 60.9 % (69.5 %), filaments 58.4 % | 68.3 % (75.1 %), filaments 67.1 % |
| deposited maps, no poses, start maps matched per shell (HETERO_START_POWER shells) | 68.5 % (75.3 %) | 68.9 % (75.5 %) |

Simulated segments (own -> match): synA (SNR 0.05) 1.000 -> 1.000; synC (SNR 0.02, contrast and noise varying per
micrograph) 0.9975 -> 1.000; synD (maps matched in power first, SNR 0.02) 0.990 -> 0.9875; synE (the same, SNR 0.01)
0.970 -> 0.975.

RELION 4.0.2 helical Class3D on t1 (K 2, both classes from the straight filaments' map and screw, 20 iterations,
HEALPix order 3, sigma tilt 5 deg / psi 3.33 deg, tau2_fudge 4, first iteration by cross-correlation; classes per
segment, compared after a per-filament vote, which is how our classes are assigned): segments in their list's class
after the vote 34.1 % (iteration 1), 72.4 % (5), 83.4 % (10), 87.2 % (20, still rising); per segment 72.5 %, filaments
right 83.0 % (balanced 75.0 %); about 11 min per iteration on one card. With class_power match our no-pose run
reaches 66.0 % (69.5 % with a tilt range of 5 deg, RELION's sigma): the start from two maps without poses, not the
class step, is the remaining gap.

## Tried and not kept (t1, no poses unless stated)

| variant | segments |
|---|---|
| per-particle contrast scale (particle_scale) | 64.4 % |
| soft classes | 64.5 % |
| Wiener-filtered class references (wiener 4) | 44.3 % |
| class_diff | 58.1 % |
| first pass scored at each class's own contrast scale | 67.2 %; every pass, oracle start: 74.6 % (own 79.1 %) |
| class shares as a prior once per filament | 52.3 % |
| class evidence summed over poses instead of the best pose (oracle start) | 70.6 % (own 74.0 %) |
| data loaded to 8 A (oracle start) | 76.9 % (own 74.0 %) |
| Class2D, 50 classes, helical, filament_groups 2 | 72.0 % (the small group is not the straight filaments: their recall 0.4 %) |

Further settings with match (no poses): tilt range 5 deg 69.5 % (filaments 67.7 %; with own: 55.9 %, both classes at 22 A); noise_start 67.7 %;
soft classes 65.2 %; 25 iterations 66.4 %; start resolution 12 A 38.0 %; classes per segment 60.8 % (after a
per-filament vote 67.6 %). A tilt range of 5 deg is RELION's setting measured on this evaluation case only: not a
default until a second case confirms it.

Tools: `tau_hetero_eval.py` (a development script, not shipped; setup, run, score, relion, score-relion, synth). Code: branch
gap/gaphelical (class_power in `abinitio.match_class_power`, `jobs_hetero.HETERO_CLASS_POWER`).
