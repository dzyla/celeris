# HeteroRefine: half-set check of the final classes on known mixtures

Question: when HeteroRefine (multi-model refinement) ends with classes from a 3D classification at fixed poses,
does its half-set check confirm the classes of real states and decline a split of a single population?

## Protocol

Cases, particles, consensus map, references and scores are those of the heterogeneity benchmark
(records/benchmarks/heterogeneity.md): synthetic mixtures m1 (50 / 50), m2 (80 / 20), m3 (95 / 5), m4 (60 / 30 / 10),
the null control m0 (one state, K 2), the held-out mixtures h1 (90 / 10, a hinged domain) and h2 (95 / 5), all
40,000 particles at SNR 0.01; and e10076 (EMPIAR-10076, 80,509 particles, the five published major classes, K 5).
HeteroRefine ran on its defaults with K copies of the consensus map and its poses: the start is then a Class3D
classification at those poses (8 A), and the final classes are that classification's classes. Seeds 0, 1 and 2.

The half-set check (setting `check_halves`, on by default) classifies each half set on its own with the same start
and resolution (8 A), correlates each half's class-difference maps (class map minus that half's weighted mean)
between the halves, and pairs the half classes by the Hungarian rule on these correlations. A pair is reported for
a final class only when both of its half classes are tied to that class: the Hungarian rule on the contingency table
of the half's own classes against the final classes, with more than half of each class's particles shared, in both
directions. A class counts as reproduced when its pair's correlation r is at least 0.3. When fewer than two final
classes keep a pair, the job writes that the split is unconfirmed. The check is skipped, with a note, when a half set
holds fewer rows than max(K, 40).

Scores: adjusted Rand index (ARI) of the final classes against the states (published classes for e10076); for the
check, the number of reproduced classes, the number of pairs reported and each pair's r.

Hardware: one NVIDIA RTX 4500 Ada Generation per run, on a cluster node shared by three such jobs. Code: Celeris
0.4.2 release candidate (development commit b21f5df90).

## Results

| Case (states) | ARI mean [min, max] | Check, seed 0 | Seed 1 | Seed 2 |
|---|--:|---|---|---|
| m1 (50 / 50) | 0.811 [0.809, 0.812] | 2 of 2, r 0.49 | 2 of 2, r 0.49 | 2 of 2, r 0.49 |
| m2 (80 / 20) | 0.827 [0.826, 0.828] | 2 of 2, r 0.44 | 2 of 2, r 0.43 | 2 of 2, r 0.43 |
| m3 (95 / 5) | 0.822 [0.817, 0.825] | 2 of 2, r 0.37 | 2 of 2, r 0.36 | 2 of 2, r 0.38 |
| m4 (60 / 30 / 10) | 0.643 [0.641, 0.644] | 2 of 3, r 0.32 / 0.28 / 0.39 | 2 of 3, r 0.32 / 0.28 / 0.40 | 2 of 3, r 0.32 / 0.28 / 0.39 |
| m0 (one state, K 2) | 0.000 | 0 of 1, r 0.02; unconfirmed | 0 of 1, r 0.02; unconfirmed | 0 of 1, r 0.00; unconfirmed |
| h1 (90 / 10, held out) | 0.613 [0.607, 0.617] | 0 of 2, r 0.24 | 0 of 2, r 0.24 | 0 of 2, r 0.24 |
| h2 (95 / 5, held out) | 0.792 [0.790, 0.794] | no pair; unconfirmed | 2 of 2, r 0.36 | 2 of 2, r 0.37 |
| e10076 (5 classes) | 0.709 [0.683, 0.725] | 4 of 4, r 0.67-0.79 | 5 of 5, r 0.61-0.79 | 4 of 4, r 0.65-0.79 |

m4: r of the 60 % / 30 % / 10 % states' classes in that order; the 30 % (hinged) class stays below 0.3 in every seed.
Job times per run: 109-186 s on the synthetic cases and 535-546 s on e10076, of which the check took 8-43 s and
69-77 s.

## Reading

- On the synthetic two-state mixtures (m1-m3) every seed reproduces both classes, down to a 5 % state (r 0.36-0.38).
  On the three-state mixture m4 two of three classes reproduce; the 30 % hinged state's class reads r 0.28.
- The null control m0 reproduces no class in any seed: one of the two noise classes has no tie to a final class in
  both halves, and the job reports the split as unconfirmed (r 0.00-0.02).
- The held-out 10 % hinged state (h1) is recovered by the classification (ARI 0.61, minority recall 0.62 at
  precision 0.76) but is not confirmed by the check (r 0.24). The held-out 5 % state (h2) is confirmed in two of three
  seeds; in seed 0 the half sets' own classifications do not tie to the final classes and the split is reported as
  unconfirmed.
- On e10076 the classes that receive a pair reproduce in every seed (r 0.61-0.79). In seeds 0 and 2 one class of
  ~11 % has no pair: its two half classes (13 % / 10 % and 10 % / 14 % of their halves) do not share a majority of
  particles with one final class in both halves. Such a class is left out of the count rather than reported as not
  reproduced; the count (4 of 4) then covers four of the job's five classes.

## What is left

- A class left out by the tie rule is listed nowhere in the check's result; the job writes a note only when fewer
  than two pairs remain. The class table shows it without a reproducibility value.
- Repeated runs of the same classification on the same GPU model differ slightly in the start classification (ARI
  of one run's labels against another's 0.96-1.0 on the real-state cases, 0.64-0.82 on the null control m0; ARI
  against the states within 0.006 per run); the correlations of the reproduced classes agree to within 0.005 between
  such runs.
