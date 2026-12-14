# 3D junk sorting from uncleaned picks (HeteroRefine, Class3D)

This page holds the part of the 3D junk-sorting benchmark that the release notes cite (known issue "3D junk sorting from
uncleaned picks"): the protocol, the results of the protocol routes, and the rerun of the default route after a
review of the code. The full record (the diagnosis experiments and their run notes) is kept with the project's
internal records.

## Question

Can Celeris obtain a map as good as the clean reference from picks that never went through 2D cleaning, by 3D
classification alone, and does its chosen class hold as many of the real particles as cryoSPARC's heterogeneous
refinement? The protocol was fixed before any run.

## Protocol

Data: the default blob picks of five public data sets of the single-particle panel (100 movies per entry, the picks
extracted at full resolution, no 2D). Truth: a pick is "real" when it lies within a quarter diameter of a deposited
particle placed on the micrograph; only picks on micrographs that hold deposited particles are scored. The deposited
sets are the authors' final selections, so precision is a lower bound for every program alike.

| Case | Role | Kind | Labelled picks | Real |
|---|---|---|--:|--:|
| j2 | development | complex with Fabs, junk-heavy, C1 | 36,943 | 27 % |
| j4 | development | membrane channel, C8 | 86,845 | 10 % |
| j5 | development | rigid D7 control | 62,510 | 34 % |
| j3 | held out | 150 kDa trimer, C3, preferred orientation | 96,780 | 31 % |
| j1 | stress (reported, not used for decisions) | 77 kDa membrane protein in a micelle, C1 | 95,427 | 11 % |

Routes, two seeds each, K 4:
- (a1) InitialModel C1 on all picks, then HeteroRefine with K copies of its map (start auto, the defaults).
- (a2) multi-class InitialModel (K 3) on all picks, then HeteroRefine from those maps plus one decoy.
- (b) Refine3D C1 consensus on all picks, then Class3D K 4 at those poses.
- (c) the 2D route: Class2D K 50 and a Select.
- Ceiling: the deposited-matched picks alone.

Every route ends with the same Refine3D (defaults, the case's symmetry) of the chosen particles. The chosen class is
the class with the best own half-set resolution among classes holding at least 10 % of the particles. Scores: the
chosen class's precision P (share of its scored picks that are real) and recall R (share of all real picks); the
final map's resolution and its map-model FSC 0.5 against the deposited model.

Comparators (same picks, same K): RELION 4.0.2 Class3D from route (b)'s consensus map low-passed to 30 Å (K 4, T 4,
25 iterations); and cryoSPARC v5.0.6 Heterogeneous Refinement (the instance of the program comparison,
records/benchmarks/program-compare.md), two arms: (i) one good ab initio map plus three junk maps from a short
multi-class ab initio, (ii) ab initio K 4 then heterogeneous refinement. cryoSPARC's classes were scored by its
exported per-particle assignments against the same labels.

## Results (protocol routes, seeds 0 and 1; cryoSPARC seed 0)

P / R of the chosen class; "A": the common Refine3D finish; "mm": map-model FSC 0.5 (Å).

| Case (real share) | 2D route (c) | Ceiling | Celeris 3D, best route | Celeris 3D, other routes | RELION Class3D | cryoSPARC, arm (i) / (ii) |
|---|---|---|---|---|---|---|
| j5 (34 %) | 0.39 / 0.96, 2.69 A, mm 2.78 | 2.83 A, mm 2.86 | a1: 0.41 / 0.97, 2.74 A, mm 2.81 | b: 0.38 / 0.87, 2.71 A, mm 2.81 | 0.43 / 0.52, 2.76 A | 0.41 / 0.98, 2.69 A; 0.41 / 0.99, 2.69 A |
| j2 (27 %) | failed: 2,362 picks, 10.5 A | 6.15 A, mm 6.11 | a2 seed 0: 0.65 / 0.74, 5.16 A, mm 5.96 | a1 0.61 / 0.65, 7.3 A; b 0.64 / 0.62, 6.9 A; seed 1: 11-18 A | 0.68 / 0.64, 9.7 A | 0.56 / 0.86, 8.1 A; 0.65 / 0.87, 8.8 A |
| j4 (10 %) | 0.21 / 0.78, 3.54 A | 3.50 A, mm 3.39 | a2 seed 1: 0.22 / 0.76, 7.2 A | a1 / b: 0.10-0.12 / 0.95-0.99, 7.6-10.6 A | 0.22 / 0.64, 12.3 A | 0.21 / 0.99, 10.0 A; 0.21 / 0.99, 10.3 A |
| j3, held out (31 %) | 0.39 / 0.71, 6.99 A, mm 7.52 | 6.84 A, mm 7.73 | b: 0.32 / 0.98, 6.58 / 6.45 A, mm 6.86 / 6.95 | a1 7.0-7.5 A; a2 0.40 / 0.37, 6.84 A | 0.41 / 0.51, 6.71 A, mm 7.22 | 0.34 / 0.64, 6.33 A; 0.34 / 0.46, 6.58 A |
| j1, stress (11 %) | 0.24 / 0.62, 9.6 A | 13.0 A | a1 0.11 / 1.00, 9.3 A | b 13.0 A; a2 13.6 A | (not scored) | 0.16 / 0.49; 0.17 / 0.48 (classes only, no finish) |

RELION's and cryoSPARC's classes were refined from the Celeris ab initio map of all picks (route a1 / b), so their final
resolutions are not those programs' own finishes; their P / R are. The chosen-class rule picked the class of highest
precision in 26 of 30 Celeris runs. A second seed of cryoSPARC repeated its separation (j2 P 0.64 / R 0.89 and 0.64 /
0.87; j4 0.21 / 0.99 in both arms).

## Rerun of the default route (a1, start auto) after corrections

The final classes keep the start classification with the input poses (the comparison of partitions chose worse
partitions on 7 of 22 runs of the heterogeneity benchmark and was made a research switch). Route a1 at that code: j5
2.69 / 2.71 A; j3 7.14 / 6.99 A; j2 P 0.67 / R 0.58, 7.6 A and P 0.57 / R 0.77, 10.8 A.

## Reading

- Where real particles are about a third of the picks (j5; j3 held out), the 3D routes reach the clean reference
  without 2D, the own rule choosing the right class, level with cryoSPARC within the finish's spread.
- On the junk-heavy complex (j2, 27 % real) the 2D route failed; the chosen 3D class holds 0.58-0.77 of the real picks
  at precision 0.57-0.67, against 0.86-0.89 at 0.56-0.65 for cryoSPARC in both seeds, although the best Celeris map
  (5.16 A) is finer than cryoSPARC's finishes (8.1-8.8 A) and than the deposited picks' (6.15 A).
- At 10 % real (j4) no Celeris 3D route or setting tried separates the junk (P 0.10-0.12 for most routes; the best
  seed 0.22 / 0.76), against P 0.21 / R 0.99 for cryoSPARC; the 2D route reaches 3.5 A.
- The documented route for cleaning picks is Class2D and Select.
