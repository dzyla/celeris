# Refine3D on a small particle and on preferred orientation: why cryoSPARC NU was ahead in E1, and the change (2026-11-30)

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

> FSC note (12-04): Celeris resolutions here from jobs made since 11-25 are the leakage-corrected FSC (job params `fsc_leakage` 1 / 2, the headline); relion_postprocess reads up to 0.15 A finer in tight masks (its number: `resolution_relion_a` of jobs made since 12-04). Numbers below are as measured.

In the E1 held-out benchmark (records/benchmarks/heldout-refine.md) cryoSPARC NU refinement was ahead of Celeris Refine3D (defaults) on two sets by band-1
map-model FSC in the common mask (median of 3 seeds): EMPIAR-11797 (E. coli RNA polymerase, untilted, strong preferred
orientation; "rnap0") 0.185 vs 0.143, EMPIAR-12180 (sulfite reductase dimer, 124 kDa; "sir") 0.259 vs 0.209. These two
sets are now development data: a claim on unseen data needs a fresh pre-registered set.

Inputs, start maps, masks and scorer are E1's (scripts/heldout_refine.py, csbench_score.py). Map numbers below:
band-1 map-model FSC (the half-map average against the deposited model) in the E1 common mask, with one placement of the
model per set (docked once into the mean of the E1 protocol maps, as csbench_score --dock-once). They come from a quick
scorer that repeats that measurement for new maps. On sir, rnap0, cnga1, iswi, p26s and rool it reproduces the
recorded protocol values to 0.0013; on fas its placement reads 0.006 below the record for every map (Celeris 0.6638 vs
0.6701, cryoSPARC 0.6657 vs 0.6711), so arms of one set are compared with each other and with the protocol maps scored
the same way. Celeris at main cc7d7ee1 ("main"); the E1 tag reads the same on sir, rnap0, fas, cnga1, iswi, p26s, rool
(main moved trpv5 0.237 -> 0.277 and a2a 0.011 -> 0.247: changes made after the tag; E1's extra arm "Celeris main"
at 1dd9c9fb read a2a 0.256 / 0.250 / 0.268 in this scorer, cc7d7ee1 0.253 / 0.247 / 0.246, so a2a is compared at
cc7d7ee1).

## Diagnosis

1. Poses. Per-particle angles after removing the frame (the deposited poses are of the other hand):

   | | sir > 10 / > 30 deg | rnap0 > 10 / > 30 deg |
   |---|---|---|
   | cryoSPARC seed 1 vs deposited | 9.1 / 6.5 % | 33 / 30 % |
   | Celeris main vs deposited | 41 / 35 % | 48 / 46 % |
   | cryoSPARC seed 1 vs seed 2 | 2.4 % > 10 | 18 % > 10 |
   | Celeris seed 1 vs seed 2 | 2.9 % > 10 | 0.0 % > 10 |

   Celeris lands on a consistent wrong pose for a third of the sir particles (15 % at > 150 deg: a flip of the elongated
   particle), whatever the view; on rnap0 in the densest 60 % of the views 26-34 % (cryoSPARC 9-13 %), and both
   programs disagree with the deposited poses in the sparsest views. Celeris moves rnap0 particles out of the dominant
   views (top 10 % of 600 view bins: 61.5 % of the particles; cryoSPARC 71.8 %, deposited 70.5 %). The wrong poses come
   from the first global search at 30 A from the 30 A start map: with no rescues 48 % (sir) and 67 % (rnap0) are > 30
   deg off; the two 30 A rescues bring this to 35 / 46 %. cryoSPARC searches every orientation again at each iteration
   at the current resolution (10.5 -> 3.1 A on sir), with marginalisation over poses in the backprojection.
2. Reconstruction at the same poses. Celeris Reconstruct at cryoSPARC seed 1's poses and half split (one option at a
   time), band 1:

   | | sir | rnap0 |
   |---|---|---|
   | cryoSPARC's own map | 0.267 | 0.183 |
   | Reconstruct at cryoSPARC poses | 0.229 | 0.132 |
   | + cryoSPARC's per-particle scale (alpha as rlnCtfScalefactor) | 0.241 | 0.133 |
   | + soft final iteration (soft_final 1) | 0.248 | 0.151 |
   | pad 1 (cryoSPARC: no padding) | 0.218 | 0.135 |
   | local_reg on | 0.229 | 0.132 |
   | scale + soft final + local_reg | 0.248 | 0.146 |
   | Reconstruct at Celeris main's poses | 0.197 | 0.157 |
   | Celeris main (Refine3D) | 0.210 | 0.143 |

   On sir about 0.03 of the 0.057 gap is poses and the rest the reconstruction; soft insertion recovers 0.019 of it and
   the per-particle scale 0.012 (not additive). On rnap0 cryoSPARC's poses do not help Celeris's reconstruction (0.132
   vs 0.157 at Celeris's own poses): the rnap0 gap is the reconstruction, of which soft insertion recovers 0.019. Padding
   is not it. Soft insertion also makes the half-difference noise outside the mask as low, relative to inside, as
   cryoSPARC's (band-1 power out / in, sir / rnap0: cryoSPARC 0.42 / 0.38, Celeris best pose 0.79 / 0.66, Celeris soft
   0.45 / 0.46).
3. Other checks. local_reg was on in the defaults arm on both. rnap0 trips the membrane / flexible check (42.7 % of the
   mask without signal at 5.8 A): mask_floor 0.6 and align_factor 2 from iteration 4; with membrane off, main 0.143 ->
   0.148 and the adopted defaults 0.157 -> 0.166, at about half the time (RTX 5090: 138 -> 69 s, 229 -> 148 s). Not
   changed here (the check is the guard sets' gain on HCN1 / CB1 / INX-6). Anisotropy is the same for both programs
   (cFAR sir 0.65 / 0.70, rnap0 0.003 / 0.005; sphericity 0.96 / 0.96 and 0.74 / 0.74); per-cone map-model band means
   are lower for Celeris in every direction (sir median cone 0.209 vs 0.267), not only in the sparse ones. The
   alignment band reaches past cryoSPARC's (1.15 x + 3 shells: 2.8 A on sir; cryoSPARC 3.14 A). Each half regularised
   alone (fscset.regularised_halves in the common mask) raises both programs (sir Celeris 0.210 -> 0.307, cryoSPARC
   0.267 -> 0.378): cryoSPARC's output halves are not regularised to that degree, and the difference between the
   programs is not output filtering.

## Arms (seed 1 unless stated; band 1, quick scorer)

| Arm | sir | rnap0 | sir > 30 deg vs deposited | rnap0 > 30 deg |
|---|---|---|---|---|
| main | 0.210 | 0.143 | 35 % | 46 % |
| rescue off | 0.149 | 0.143 | 48 % | 67 % |
| global search every iteration (global_iters 10, bounded) | 0.192 | 0.133 | | 44 % |
| late rescue (7,) at share 0.5 | 0.231 | 0.145 | 29 % | 40 % |
| late rescue (5, 7) at share 1 | 0.246 | 0.143 | 25 % | 39 % |
| insertion final | 0.224 | 0.153 | 35 % | 46 % |
| final + late (7,) share 0.5 | 0.243 | 0.156 | 29 % | 40 % |
| final + late (7,) share 1 (seeds 1 / 2 / 3) | 0.251 / 0.250 / 0.248 | 0.159 / 0.152 / 0.154 | | |
| final + late (5, 7) share 1, adopted (seeds 1 / 2 / 3) | 0.258 / 0.258 / 0.256 | 0.157 / 0.154 / 0.154 | 25 % | 39 % |
| final + late (4, 5, 6, 7) share 1 | 0.250 (seed 2 0.249) | 0.165 | | 41 % |
| adopted + soft_final 2 / + particle_weights / + noise_groups micrograph | | 0.157 / 0.157 / 0.167 | | |
| map-start annealing forced on (CELERIS_ANNEAL_OPTS max_decided 1) | 0.262 | 0.170 | 24 % | 39 % |
| annealing at iterations 2-5 only | 0.248 | | 26 % | |
| cryoSPARC NU (E1 seeds 1 / 2 / 3) | 0.267 / 0.259 / 0.258 | 0.183 / 0.196 / 0.185 | 6.5 % | 30 % |

Forced annealing is the closest to cryoSPARC on both, but it cost sir 2,465 s against 212 s (100k particles, extended
to 14 iterations; shared node) and rnap0 3.9x on the RTX 5090; not proposed. It would need MAP_START_DECIDED raised (its
gate read 0.21 on sir, 0.34 on rnap0; threshold 0.2), which is our decision.

## Change

Refine3D defaults (jobs.Refine3DSettings, VERSION 11): `insertion` "final" (one soft final iteration) and
`late_rescue_auto` on: a start from a map alone (no poses job, not helical) rescues late at iterations 5 and 7
(jobs.MAP_START_LATE_RESCUE, within n_iter) over every particle; refinements from poses (continuations, RefineChain
rounds, Live rounds) have no late rescues, which were measured only from a map and would hold off their convergence
(2026-12-01). With symmetry relaxation the soft final iteration runs once, after the relaxed pass (and never
in the two symmetry-check iterations). Every arm below from a map ran late_rescue_iters (5, 7) explicitly, which is
what late_rescue_auto gives there. LocalRefine / HeteroRefine are unchanged. The built-in Refine3D presets keep what
they were measured with (late_rescue_auto off, and insertion "best" where they did not set it).

## From poses (2026-12-01)

A continuation of a finished refinement: Refine3D from the poses and map of a map-start refinement at the former
defaults (best pose, no late rescues) of the guard cases, same particles, settings and scorer as the guard (RTX A5000,
one job after the other):

| Case | best pose | soft final | soft final + late rescues (5, 7) |
|---|---|---|---|
| beta-gal (3.5-2.8 A) | 0.5280 (63 s) | 0.5447 (60 s) | 0.5452 (94 s) |
| HCN1 (4.5-3.6 A) | 0.6461 (168 s) | 0.6557 (214 s) | 0.6550 (435 s) |
| CB1 (4.5-3.6 A) | 0.5971 (220 s) | 0.5998 (315 s) | 0.6067 (548 s) |

The soft final iteration gains from poses too (+0.003 to +0.017 at up to 1.4x the time). The late rescues add +0.0005
(beta-gal), -0.0007 (HCN1) and +0.007 (CB1) there at 1.6-2x the time, and hold off a converged run's end, so they run
only from a map alone (late_rescue_auto); a user can set late_rescue_iters for a continuation. A continuous Live refinement's
rounds go on from the previous round's poses: no late rescues, the soft final iteration at about 1.3-1.4x per round.

## Before / after (seed 1 unless stated; band 1, E1 common mask, quick scorer; cryoSPARC seed 1 scored the same way)

| Set | main | insertion final only | adopted | adopted - main (seed 1; a2a: medians of 3) | cryoSPARC s1 |
|---|---|---|---|---|---|
| sir (C1, 124 kDa) | 0.210 | 0.224 | 0.258 / 0.258 / 0.256 (3 seeds) | +0.048 | 0.267 |
| rnap0 (C1, preferred orientation) | 0.143 | 0.153 | 0.157 / 0.154 / 0.154 (3 seeds) | +0.014 | 0.183 |
| fas (D3) | 0.664 | 0.675 | 0.675 | +0.012 | 0.666 |
| rool (D4, RNA) | 0.226 | 0.236 | 0.222 / 0.222 / 0.222 (3 seeds) | -0.003 | 0.233 |
| trpv5 (C1, nanodisc) | 0.277 | 0.294 | 0.294 | +0.017 | 0.193 |
| cnga1 (C4) | 0.460 | 0.505 | 0.519 | +0.059 | (not read) |
| a2a (C1, micelle, 137 kDa) | 0.253 / 0.247 / 0.246 (3 seeds) | 0.248 | 0.255 / 0.248 / 0.240 (3 seeds) | +0.001 (medians) | 0.037 |
| p26s (C1, flexible) | 0.515 | 0.552 | 0.560 | +0.045 | 0.493 |
| iswi (C1, flexible) | 0.399 | 0.421 | 0.434 | +0.035 | 0.362 |

rool: the late rescue at iteration 5 (decided at 5.7 A) moved 42 % of the particles, mostly well-fitting ones (4 / 19
/ 41 % among the worst 10 / 30 / 50 %); late rescue (5, 7) alone 0.203, (7,) with final 0.223, final alone 0.236.
The loss with the adopted defaults is 0.0034, inside the guard tolerance 0.004, and the same in all 3 seeds (Celeris
seeds are deterministic here): a real, small loss on this set. "insertion final only" has no loss on any set and gains
less on the targets (sir +0.013, rnap0 +0.010). a2a runs with map-start annealing (gate 0.08), which skips the
rescues; its seed spread is 0.007-0.015, and late rescue (5, 7) alone read 0.240 / 0.256 / 0.247, the adopted
defaults with the annealing's soft_confirm off 0.248 / 0.251 / 0.247: no change.

E1 reading after the change (worst seed against the other program's best): sir was "cryoSPARC ahead" (median
difference -0.050), now within the spread (Celeris 0.256-0.258, cryoSPARC 0.258-0.267; median -0.001). rnap0 stays
"cryoSPARC ahead" (Celeris 0.154-0.157, cryoSPARC 0.183-0.196; median difference -0.042 -> -0.031).

## Regression guard (scripts/regression_guard.py, the six cases, one RTX A5000 type, tolerance 0.004)

| Case | base (main) | insertion final | late (7,) 0.5 | adopted | adopted - base |
|---|---|---|---|---|---|
| beta-gal Refine3D (3.5-2.8 A) | 0.5275 | 0.5445 | 0.5300 | 0.5452 | +0.0177 |
| T20S Refine3D (3.5-3.0 A) | 0.6253 | 0.6436 | 0.6276 | 0.6447 | +0.0194 |
| HCN1 Refine3D (4.5-3.6 A) | 0.6772 | 0.6831 | 0.6782 | 0.6909 | +0.0137 |
| HCN1 LocalRefine (band 1) | 0.4117 | 0.4113 | 0.4117 | 0.4119 | +0.0002 (code path unchanged) |
| CB1 Refine3D (4.5-3.6 A) | 0.5903 | 0.5939 | 0.6004 | 0.6087 | +0.0184 |
| INX-6 Refine3D (4.0-3.3 A) | 0.4753 | 0.4800 | 0.4813 | 0.4881 | +0.0128 |

Honesty checks (tests/test_refine_honesty.py) with the new defaults on a GPU: all pass (the opt-in "external" prior arm
skipped).

## Time

1.5 to 2 times the time of the former defaults from a map (2.7 times on one guard case, INX-6, on a shared node).

Same card, one run after the other: rnap0 on an RTX 5090 138 -> 229 s (1.66x); sir on an RTX PRO 4000 Blackwell 232
-> 476 s (2.05x). Shared cluster nodes (RTX PRO 4500 Blackwell): cnga1 326 -> 496 s (1.52x), fas 306 -> 569 s (1.86x).
Guard (RTX A5000, several guard arms on the same nodes at once, so only indicative): beta-gal 90 -> 112 s, T20S 116 ->
205, HCN1 236 -> 464, CB1 437 -> 759, INX-6 389 -> 1043. The soft final iteration is most of it on large sets.
