# Refine3D: measured runs cited by the wiki page

**Provenance.** Transcribed, not recomputed, from the messages of the commits named in each section. Every number
here is stated in a commit message; no archived run output. Reproduction: the simulated pseudo-two-fold anneal
arms with scripts/anneal_truth_eval.py; the real-data sections have no shipped script (they were Refine3D jobs on
the public data named).

The wiki page docs/wiki/refine3d.md cites the runs below. Each section copies the numbers from the message of the
commit that measured them; nothing was recomputed. Data sets are public EMPIAR entries; map-model FSC = the mean FSC
between the map and the deposited model's map over the stated band, the model docked once.

## Rescue of the worst-fitting particles (commit e62031cc8)

HCN1 (EMPIAR-10081, 39,352 particles, C4), Refine3D without and with the top-K rescue (all particles, the best 16 of a
search at 30 Å with ±30 Å shifts polished); resolution scored with relion_postprocess in one mask recipe.

| | Without rescue | With rescue |
|---|---|---|
| Particles more than 20° from cryoSPARC's poses | 29.4 % | 13.1 % |
| Resolution | 4.62 Å | 4.38 Å |

## The rescue's search on TF32 (commit ef96314a4)

EMPIAR-10489 (mitoribosome, 85,733 particles, C1, RTX PRO 4000). The rescue's search over all orientations with the
grid's projections kept: 1.81 ms a particle in single precision, 1.11 ms a particle with the cross terms on TF32; the
best candidate the same for 99.98 % of the particles (top 64: 99.97 %).

## Noise groups: particle scales shrunk by their reliability (commit b29ce63de)

CB1 (EMPIAR-10288), three splits, map-model FSC against the noise groups made with the raw scales: unit scales -0.0083,
shrunk scales -0.0065.

## Annealed multi-basin marginalisation (commits eb2a9eab5, f50028dde)

Map-model FSC, top band, Refine3D defaults otherwise; Off from commit eb2a9eab5, `anneal_iters` 1 from commit
f50028dde (the option's final form).

| Data, start | Off | `anneal_iters` 1 |
|---|---|---|
| Beta-galactosidase (PDB 6CVM), from a map | 0.5293 | 0.5281 |
| Beta-galactosidase, from poses | 0.5287 | 0.5265 |
| CB1 (PDB 6N4B), from a map | 0.5907 | 0.6041 |
| CB1, from poses | 0.5978 | 0.6030 |
| HCN1 (PDB 5U6O), from a map | 0.6718 | 0.6945 |
| HCN1, from poses | 0.6610 | 0.6695 |

Simulated truth (scripts/anneal_truth_eval.py, commit eb2a9eab5, 8 seeds): the FSC with the truth at 12-7 Å was higher
with the option at every noise level where it ran; the half-map FSC was about 0.01 more optimistic at high SNR.

## The search start from a reference job (commits 64ad02da, 238f6afa0)

Hemoglobin (EMPIAR-10250, 64 kDa, 20,000 particles, 80 Å mask, C1); FSC 0.143 with the 6NBC model map, better hand.

| Run | FSC 0.143 against 6NBC |
|---|---|
| from one ab initio map, `res_start_a` 30 Å | 7.56 Å |
| from the same map, `res_start_a` 8 Å | 4.25 Å |
| from InitialModel 029 (reported 4.77 Å, 10.6 Å against the model), `search_res_elements` off / on | 9.86 / 7.99 Å |
| 6NBC low-passed to 20 Å as a map file, from 30 Å / from 8 Å | 6.63 / 7.11 Å |

Beta-galactosidase (3,980 particles, D2, 179 Å mask, against 6CVM) at a 17.9 Å start and at 30 Å: 3.31 Å both, from its
refined map and from it low-passed to 20 Å (3.32 Å both). Binned CB1 (from a 17.9 Å start): 7.74 Å against EMD-0339
either way.

## Late rescue (commit 58c2f6b1f)

One late rescue at iteration 7, share 0.5, against none; map-model FSC (guard bands); 1.2-1.4 times the time.

| Data set | Off | On |
|---|---|---|
| CB1 | 0.590 | 0.600 |
| HCN1 | 0.627 | 0.639 |
| T20S | 0.624 | 0.627 |
| beta-galactosidase (about 4,400 particles) | 0.5292 | 0.5295 |
| INX-6 | 0.475 | 0.481 |

## The finest angular step, `min_step_deg` auto (commit 282281006)

Each arm continued from the same poses and half maps (RTX 4500 Ada, pad 2), High resolution preset; map-model FSC
in the model mask.

| Data set | Pose posterior sd at 0.5°, in steps | Finest step | Map-model FSC |
|---|---|---|---|
| apoferritin (EMPIAR-10216, 15,514 particles, O; PDB 7A4M, 2.4-1.9 Å) | 0.29 | 0.5° / 0.25° / 0.125° | 0.6963 / 0.7012 / 0.7004 |
| beta-galactosidase (EMPIAR-10204, 4,452 particles, D2, 2.95 Å; PDB 6CVM, 3.5-2.8 Å) | 0.52 | 0.5° / 0.25° / 0.125° | 0.5541 / 0.5516 / 0.5487 |

The ratio of resolution to diameter, in degrees, was 0.71 on both sets.

## Density-modified references, `ref_denmod` (commits eab62f45f, 7e9ed7ba6)

Map-model FSC band means, the same particles, start and settings with `ref_denmod` off and on, three half splits,
pad 2.

| Data set | Band, model | Off | On |
|---|---|---|---|
| beta-galactosidase (EMPIAR-10204, 4,452 particles, D2) | 3.5-2.8 Å, PDB 6CVM | 0.5447 | 0.5526 |
| HCN1 (39k particles, C4) | 4.5-3.6 Å, PDB 5U6O | 0.6907 | 0.7085 |
| HCN1 cytoplasmic domain, LocalRefine (noise level read in the focus mask; commit 7e9ed7ba6) | 4.5-3.6 Å, PDB 5U6O | 0.4150 | 0.4241 / 0.4171 / 0.4241 |

## Starts from a map whose poses are not decided (commits a9bffb00a, 72e6cc0e2, 42f73b19f)

EMPIAR-10309 (adenosine A2A receptor - mini-Gs - Nb35 in a detergent micelle, 137 kDa, 128,002 particles, box 160 Å,
start EMD-4390 low-passed to 30 Å); map-model FSC against PDB 6GDG at 5.14-4.11 Å in the model's mask; three seeds.

| Run | Reported resolution | Map-model FSC | Time |
|---|---|---|---|
| one pose per particle throughout | 10.03 / 10.03 / 10.03 Å | -0.027 / -0.025 / -0.026 | 104-144 s |
| annealed from the second iteration, 10 iterations | 4.72 / 4.72 / 4.72 Å | 0.268 / 0.270 / 0.265 | 353-369 s |
| annealed, 14 iterations (seed 1; before and after the kept-insertion fix of commit 42f73b19f) | 4.46 Å | 0.371 | 644 s, 578 s |
| RELION 5.0.1, two GPUs | 5.35 / 5.73 / 5.02 Å | 0.318 / 0.300 / 0.326 | 2,969-5,038 s |
| reconstruction at the deposited poses | 4.59 Å | 0.633 | |

In one common mask: 9.75-9.76 Å before, 4.62-4.64 Å after (RELION 4.63-4.64 Å). Without the annealing the poses were
unrelated to the deposited ones (median 135° after the best global rotation); from the deposited poses the same
defaults held 4.01 Å (median 3.6°). The share decided at the second iteration, by which the test keeps the option off:
beta-galactosidase 0.96, T20S 0.79, HCN1 0.49, CB1 0.36.

## The contrast check (commit fb47ca4be)

The share of the strongest voxels of the unmasked half-map average that are negative: 0.000-0.002 on 15 maps of 11
data sets with white protein; AAV2 (EMPIAR-10202) imported with its stack negated: its reconstruction and four
refinements 0.98-1.00. The start's sign, AAV2 negated against a white map at 8 Å: the reference's scale to the
particles (route from poses) -5.14; from a map alone, 93 % of the 2,000-particle sample fitted the negated map better.

## Helical candidate symmetries decided by trials (commit aa6c32f99)

TMV (EMPIAR-13339): three candidate lattices refined in trials of at most 5,000 segments; mean segment fit 0.281 /
0.309 / 0.281, the true lattice (0.309) continued and refined to 1.3999 Å / 22.036°.
