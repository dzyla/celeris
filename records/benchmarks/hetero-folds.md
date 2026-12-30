# HeteroRefine on mixtures of different proteins, and its starting maps (2026-12-20)

Question: when a particle set holds different proteins (different folds or complexes, or a contaminant), does
HeteroRefine (multi-model refinement) sort the particles by protein when it starts from $K$ different maps and does not
use input poses? How much does the result depend on where the $K$ maps come from (the true maps, or an InitialModel
with $K$ classes)? And which aligned FSC between two starting maps marks them as maps of one structure, the check
behind HeteroRefine's and InitialModel's warning (`startmaps.SIMILAR_FSC` = 0.9)?

Data file: `records/data/hetero-folds.json` (every run's scores per true state, the consensus pose errors, the
starting maps against the true maps and against each other, and every map pair of the threshold table; no paths, cases
by ID). It was read from the finished run tree by `scripts/hetero_folds_record.py`; the run harness itself is an
internal script, not part of the release. The protocol (cases, arms and pass rules) was written before the runs, in
an internal note that is not part of the release; its amendments are summarised under Results. Celeris development
version of 2026-12-20 (the HeteroRefine that ships: $K$ different maps, no input poses). GPUs: RTX 4500 Ada,
RTX A5000 and RTX PRO 4500 nodes of a GPU cluster, one GPU per run.

## Cases

Fold mixtures (simulated; per-particle truth):
- Maps: the 50S ribosomal subunit assembly intermediate (EMD-8445), the SARS-CoV-2 spike ectodomain, closed
  (EMD-21452), and TRPV1 without ligand (EMD-5778), on one 128^3 grid at 3.275 Å/px. Each map was centred on its own
  protein mask and scaled to mean 1 inside it (constant protein density, so the signal grows with the volume; mask
  volumes 1.98, 1.06 and 0.77 million Å^3).
- Particles: 50,000 per case; EMPIAR-10076's measured spectral SNR, views, shifts and per-micrograph defoci; CTF at
  300 kV, Cs 2.7 mm, amplitude contrast 0.07; B 50 Å^2; 2° pose jitter; noise per shell set from the largest protein's
  signal, so a smaller protein has its physically lower SNR. Particle diameter 300 Å.

| case | proteins (populations) | K | data seed |
|---|---|--:|--:|
| f50 | 50S / TRPV1 (0.50 / 0.50) | 2 | 21 |
| f80 | 50S / TRPV1 (0.80 / 0.20) | 2 | 22 |
| f95 | 50S / TRPV1 (0.95 / 0.05) | 2 | 23 |
| f3 | 50S / spike / TRPV1 (0.60 / 0.30 / 0.10) | 3 | 24 |

Two states of one fold (same simulator and grid, 50,000 particles, $K$ 2; the first state is the majority):
s90, 50S assembly intermediates EMD-8445 / EMD-8450 (extra density), 90:10; t90, TRPV1 without ligand / with DkTx and
resiniferatoxin (EMD-5778 / EMD-5776), 90:10; r90 / r97, E. coli 70S ribosome non-rotated / rotated (EMD-21421 /
EMD-21420), 90:10 and 97:3; a90 / a97, ABC exporter TmrAB inward-facing / outward-facing occluded (EMD-4773 /
EMD-4776), 90:10 and 97:3; h95, spike closed / one receptor-binding domain open (EMD-21452 / EMD-21457), 95:5. And
e10076x: 80,511 particles of EMPIAR-10076 with published labels of five classes (a published classification, not a
ground truth), $K$ 5.

Consensus: Refine3D C1 on defaults from the population-weighted mean of the true maps low-passed to 25 Å (a user would
start from an ab initio map). Its poses of the smaller proteins are wrong:

| case | 50S median pose error | other proteins' median pose error (share > 20° off) |
|---|--:|---|
| f50 | 0.63° | TRPV1 123.1° (98.4 %) |
| f80 | 0.58° | TRPV1 130.2° (99.8 %) |
| f95 | 0.58° | TRPV1 130.8° (99.8 %) |
| f3 | 0.61° | spike 129.2° (99.9 %), TRPV1 131.0° (99.9 %) |

## Arms and scores

Every arm but the last runs HeteroRefine on defaults on all particles without poses (each particle searches all
orientations and shifts against every reference, then refines in the class it fits best); three seeds (0, 1, 2)
unless stated, the seed moves the half split and the InitialModel.
- **HRt**: the true maps low-passed to 30 Å as the $K$ references.
- **HRi**: the class maps of an InitialModel with $K$ classes on the same particles.
- **HRi-k1 / HRi-k2**: an InitialModel with $K + 1$ / $K + 2$ classes, the $K$ most different maps kept (classes with
  at least max(500, 1 %) of the particles; greedy lowest aligned FSC 20 - 8 Å between maps). **HRi-ms**: the same pick
  over the three seeds' InitialModel maps (one start for every seed).
- **-bf**: the alignment band from the best class FSC instead of the worst (`align_rule` best_fsc).
- **HRt at the consensus poses** (f3 only, global search on): the earlier route, for comparison.

Scores: adjusted Rand index (ARI) of the classes against the truth; per true state, F1 of its best-matching class.
Starting maps and class maps are compared with an aligned FSC (rotation, shift and hand searched, `voltools.align_maps`)
averaged over 20 - 8 Å, in the soft mask of both maps for a map pair, in the true map's mask for a map against the truth
(`celeris/startmaps.py`, `map_similarity`).

## Results

### From the true maps (HRt)

| case | ARI, seeds 0 / 1 / 2 | F1 of the smallest population |
|---|---|---|
| f50 | 0.988 / 0.988 / 0.988 | TRPV1 1.00 |
| f80 | 0.990 / 0.990 / 0.990 | TRPV1 0.99 |
| f95 | 0.969 / 0.969 / 0.969 | TRPV1 0.97 |
| f3 | 0.975 / 0.975 / 0.975 | TRPV1 0.943 / 0.943 / 0.943 (spike 0.98) |
| f3, from the true maps at the consensus poses | 0.679 (seed 0) | TRPV1 0.53 (spike 0.73) |
| s90 | 0.973 x 3 | 0.98 |
| a90 | 0.952 x 3 | 0.96 |
| t90 | 0.821 x 3 | 0.87 |
| r90 | 0.579 / 0.578 / 0.578 | 0.68 |
| r97 | 0.066 x 3 | 0.12 |
| h95 | 0.319 / 0.319 / 0.318 | 0.43 |
| a97 | 0.921 x 3 | 0.93 |
| e10076x | 0.831 / 0.831 (seeds 0, 1) | 1.8 % class 0.90 |

Every fold mixture is sorted by protein (smallest population F1 >= 0.94); the seeds agree to 0.001. Starting the
three-protein set at the consensus poses, whose spike and TRPV1 poses are wrong (table above), gave 0.679 instead of
0.975. Two states of one fold read 0.973, 0.952, 0.821 and 0.578 with a 10 % minority (s90, a90, t90, r90), 0.921
and 0.066 with 3 % (a97, r97) and 0.319 with 5 % (h95); this record does not test Class3D, the job for states of one
fold at the consensus poses. The best-FSC band rule moved ARI by at most 0.001 from the true maps (f3 / f95 0.974 /
0.969) and by at most 0.016 from InitialModel maps (f95 0.935 / 0.004 / 0.937; f3 seeds 1 and 2 0.834 / 0.830, seed 0
not recorded); it was not adopted (its rule asked for a gain above max(tolerance, 0.05) in worst-class F1 or map FSC).

### From InitialModel's maps (HRi)

| case | ARI, seeds 0 / 1 / 2 | worst true-state F1 per seed |
|---|---|---|
| f50 | 0.992 / 0.984 / 0.991 | 1.00 / 1.00 / 1.00 |
| f80 | 0.980 / 0.980 / 0.987 | 0.99 / 0.99 / 0.99 |
| f95 | 0.934 / 0.001 / 0.937 | 0.94 / 0.10 / 0.95 |
| f3 | 0.823 / 0.818 / 0.814 | TRPV1 0.26 / 0.38 / 0.34 (spike 0.67 / 0.68 / 0.65) |
| s90 | 0.713 / 0.723 / 0.351 | 0.79 / 0.80 / 0.46 |
| a90 | 0.621 / 0.620 / 0.312 | 0.73 / 0.73 / 0.51 |
| t90 | 0.966 / 0.966 / -0.000 | 0.97 / 0.97 / 0.17 |
| r90 | 0.793 / 0.604 / 0.046 | 0.85 / 0.71 / 0.32 |
| r97 | 0.000 / 0.001 / 0.011 | 0.06 / 0.06 / 0.08 |
| h95 | 0.000 x 3 | 0.10 / 0.09 / 0.10 |
| a97 | 0.523 / 0.070 / 0.066 | 0.57 / 0.17 / 0.16 |
| e10076x | 0.694 / 0.663 / 0.652 | 1.8 % class 0.02 / 0.00 / 0.17 |

The starting maps are the weak point. Aligned FSC 20 - 8 Å of the InitialModel maps against the true maps (best match
per map) and between the maps:

| case | seed | maps against the truth | between the maps |
|---|--:|---|---|
| f50 | 0 / 1 / 2 | one map 50S (0.992 - 0.993); the other matches neither protein (TRPV1 0.257 / 0.004 / 0.115) | 0.008 / 0.417 / 0.007 |
| f95 | 0 / 1 / 2 | both maps 50S (0.989 - 0.990 with 50S, 0.016 - 0.025 with TRPV1) | 0.9747 / 0.9745 / 0.9743 |
| f80 | 0 / 1 / 2 | one map 50S (0.995); the other 50S-like (0.574 / 0.648 / 0.532 with 50S, <= 0.018 with TRPV1) | 0.569 / 0.644 / 0.527 |
| f3 | 0 | maps 1 and 3 50S (0.991, 0.959); map 2 matches no protein (< 0.01) | 0.947 (maps 1 and 3) |
| f3 | 1 / 2 | one map 50S (0.992 / 0.994); two match no protein (<= 0.018) | 0.275 - 0.556 |

No InitialModel with $K$ classes gave a spike or TRPV1 map (aligned FSC <= 0.26 with TRPV1 on f50, below 0.04 with
either on f80, f95 and f3). From these starts HeteroRefine found TRPV1 on every seed of f50 and f80 (ARI
0.984 - 0.992, 0.980 - 0.987); from two 50S maps it found TRPV1 on f95 seeds 0 and 2 (0.934 / 0.937) and lost it on
seed 1 (0.001). On f3 the spike was recovered in part (F1 0.65 - 0.68) and TRPV1 not (0.26 - 0.38).

### More InitialModel classes than references (amendments 4 and 5)

ARI / worst true-state F1, seeds 0 / 1 / 2:

| case | HRi-k1 | HRi-k2 | HRi-ms |
|---|---|---|---|
| f50 | 0.992 / 0.992 / 0.992; 1.00 | 0.990 / 0.991 / 0.987; 1.00 | 0.860 / 0.860 (seeds 0, 1); 0.96 |
| f80 | 0.984 / 0.983 / 0.981; 0.99 | 0.988 / 0.978 / 0.984; 0.99 | 0.987 x 3; 0.99 |
| f95 | 0.949 / 0.932 / 0.933; 0.96 / 0.94 / 0.94 | 0.930 / 0.075 / 0.921; 0.94 / 0.21 / 0.93 | 0.937 x 3; 0.95 |
| f3 | 0.819 (seed 0); TRPV1 0.43 | 0.543 (seed 0); TRPV1 0.01 | stopped |
| s90 | 0.663 / 0.753 / 0.665; 0.75 / 0.82 / 0.76 | 0.742 / 0.739 / 0.706; 0.81 / 0.81 / 0.79 | 0.713 x 3; 0.79 |
| a90 | 0.626 / 0.704 / 0.616; 0.73 / 0.79 / 0.72 | 0.741 / 0.713 / 0.687; 0.81 / 0.79 / 0.77 | 0.669 x 3; 0.76 |
| t90 | 0.976 / 0.977 / 0.958; 0.98 / 0.98 / 0.97 | 0.976 / 0.973 / 0.976; 0.98 | 0.966 x 3; 0.97 |

Pass rule (amendment 5, fixed while the f95, f80, f3, s90 and a90 runs were running and before any f50 / t90 run): on
every seed every true state F1 >= 0.5, and on no case a mean ARI below HRi's by more than max(2 x the larger seed
range of the two arms, 0.005). HRi-k1 fails on f3 seed 0 (TRPV1 F1 0.43; its three maps held 50S and two
maps matching neither small protein), HRi-k2 on f95 seed 1 and f3 seed 0, HRi-ms on f50 (0.860 against HRi's mean
0.989). The remaining f3 / f50 seeds of these arms were stopped once the arm had failed. No arm passed, so the start
was not changed. HRi-k1 raised the mean ARI of every two-structure case (f95 seed 1 0.001 -> 0.932; the worst seeds of
s90, a90 and t90), though single seeds also dropped (f80 seed 2 0.987 -> 0.981), but not of the three-protein set: of its picks only HRi-k2 seed 0 held a spike map (0.713 with the spike), and none
a TRPV1 map (<= 0.03).

### When two starting maps are maps of one structure: the threshold

Instead of a different start, HeteroRefine and InitialModel compare their starting maps pair by pair with the measure
above and warn when a pair reaches 0.9 (never a refusal). Every start-map pair of the HRi, HRi-k1, HRi-k2 and HRi-ms
runs of f50, f80, f95, f3, s90, a90 and t90 (the cases with a recorded start check) was labelled by the truth: **duplicate** when both maps match the same true map at >= 0.5, **distinct** when they
match different ones, else unmatched. True-map pairs and each true map against its decoy (phases randomised beyond 30 Å)
were measured the same way.

| pairs | n | aligned FSC 20 - 8 Å |
|---|--:|---|
| two maps of one protein in a fold mixture (f95, f3; duplicate) | 12 | 0.910 - 0.975 |
| f80's 50S-like second map against the 50S map (duplicate) | 7 | 0.527 - 0.644 |
| two start maps of one state (s90, a90, t90; duplicate) | 21 | 0.620 - 0.992 |
| true maps of different proteins (f3, f50) | 4 | 0.014 - 0.036 |
| start maps of different proteins (f3, f50; distinct) | 4 | 0.010 - 0.026 |
| true maps of two states of one fold (s90, a90, t90, r90, r97, h95, a97) | 7 | 0.286 - 0.933 |
| start maps of two states of one fold (t90; distinct) | 4 | 0.706 - 0.894 |
| a true map and its decoy | 19 | -0.014 - 0.039 |
| start maps matching no true map at >= 0.5, or only one of them (unmatched) | 36 | -0.002 - 0.556 |

At 0.9 the check flags all 12 pairs of two 50S maps (f95, f3) and no pair of different proteins or decoy. It flags
none of f80's seven pairs of the 50S map and its 50S-like second map (0.53 - 0.64), from which HeteroRefine found
TRPV1 on every seed; 18 of the 21 pairs of two start maps of one state of s90, a90 and t90; and the true h95 pair of
two states (0.933, one receptor-binding domain open).

## Limits

Simulated particles at one SNR model and box; one consensus route (from the mean of the true maps) where a user would
start from an ab initio map. The three-protein set has one data set; seeds vary the run, not the particles. The
published labels of e10076x are a classification, not a truth. The threshold rests on the pairs above (40 start-map
pairs labelled duplicate, 8 distinct, 36 unmatched, 11 true-map pairs, 19 decoys).
