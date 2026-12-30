# 3D junk sorting from uncleaned picks (HeteroRefine, Class3D)

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

This page holds the part of the 3D junk-sorting benchmark that the release notes cite (known issue "3D junk sorting from
uncleaned picks"): the protocol and the results of routes (a1) and (b) at a later code version than the protocol's, of route (a2), the 2D route, the ceiling and
the comparators. The full
record (the diagnosis experiments and their run notes) is kept with the project's internal records.

HeteroRefine since December 2026: it takes $K$ different maps, refuses one map given $K$ times, does not use input
poses and has no `start` or `final_classes` modes. The HeteroRefine routes below that start from copies of one map, or
from a classification at the poses, describe the versions they name, not the current job.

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
- (a1) InitialModel C1 on all picks, then HeteroRefine with K copies of its map (start auto, the defaults). With
  copies of one map and poses, the default start classifies the particles at those poses with Class3D's start and
  E-step (to `start_res_a`, 8 Å) and keeps these classes and the input poses at the end, so routes a1 and b both sort
  by a 3D classification at fixed poses (a1: the ab initio poses; b: a C1 consensus refinement's).
- (a2) multi-class InitialModel (K 3) on all picks, then HeteroRefine from those maps plus one decoy.
- (b) Refine3D C1 consensus on all picks, then Class3D K 4 at those poses.
- (c) the 2D route: Class2D K 50 and a Select.
- Ceiling: the deposited-matched picks alone.

Every route ends with the same Refine3D (defaults, the case's symmetry) of the chosen particles. The chosen class is
the class with the best own half-set resolution among classes holding at least 10 % of the particles. Scores: the
chosen class's precision P (share of its scored picks that are real) and recall R (share of all real picks); the
final map's resolution and its map-model FSC 0.5 against the deposited model.

Comparators (same picks, same K): RELION 4.0.2 Class3D from the Refine3D C1 consensus map of all picks, low-passed to
30 Å (K 4, T 4,
25 iterations); and cryoSPARC v5.0.6 Heterogeneous Refinement (the instance of the program comparison,
records/benchmarks/program-compare.md), two arms: (i) one good ab initio map plus three junk maps from a short
multi-class ab initio, (ii) ab initio K 4 then heterogeneous refinement. cryoSPARC's classes were scored by its
exported per-particle assignments against the same labels.

## Results (seeds 0 and 1; routes a1 and b with the later code named above, a2 and c at the protocol's code; cryoSPARC seed 0)

P / R of the chosen class; "A": the common Refine3D finish; "mm": map-model FSC 0.5 (Å).

| Case (real share) | 2D route (c) | Ceiling | Celeris 3D, best route | Celeris 3D, other routes | RELION Class3D | cryoSPARC, arm (i) / (ii) |
|---|---|---|---|---|---|---|
| j5 (34 %) | 0.39 / 0.96, 2.69 A, mm 2.78 | 2.83 A, mm 2.86 | a1 and b, both seeds: 0.39-0.41 / 0.98-0.99, 2.69 A, mm 2.77-2.79 | a2 0.37 / 0.61, 4.5 A; 0.41 / 0.48, 2.81 A | 0.43 / 0.52, 2.76 A | 0.41 / 0.98, 2.69 A; 0.41 / 0.99, 2.69 A |
| j2 (27 %) | failed: 2,362 picks, 10.5 A | 6.15 A, mm 6.11 | a2 seed 0: 0.65 / 0.74, 5.16 A, mm 5.96 | a1 0.66 / 0.70, 7.45 A, mm 9.74; 0.29 / 0.98, 10.5 A; b 0.64 / 0.65, 7.75 A, mm 10.4; 0.68 / 0.64, 7.60 A, mm 11.2; a2 seed 1 12.9 A | 0.68 / 0.64, 9.7 A | 0.56 / 0.86, 8.1 A; 0.65 / 0.87, 8.8 A |
| j4 (10 %) | 0.21 / 0.78, 3.54 A | 3.50 A, mm 3.39 | a2 seed 1: 0.22 / 0.76, 7.2 A | a1 / b: 0.10-0.11 / 0.96-0.99, 12.8-19.9 A (finish without the 8-fold axis, C1) | 0.22 / 0.64, 12.3 A | 0.21 / 0.99, 10.0 A; 0.21 / 0.99, 10.3 A |
| j3, held out (31 %) | 0.39 / 0.71, 6.99 A, mm 7.52 | 6.84 A, mm 7.73 | b: 0.32 / 0.98 (one class), 6.58 / 6.58 A, mm 7.17 / 6.88 | a1 0.32 / 0.99 (one class), 7.45 / 7.29 A, mm 7.52 / 7.39; a2 0.40 / 0.37, 6.84 A | 0.41 / 0.51, 6.71 A, mm 7.22 | 0.34 / 0.64, 6.33 A; 0.34 / 0.46, 6.58 A |
| j1, stress (11 %) | 0.24 / 0.62, 9.6 A | 13.0 A | b seed 0: 0.11 / 1.00, 10.3 A | a1 0.11 / 1.00, 10.7 / 13.6 A; b seed 1 13.6 A; a2 13.6 A | (not scored) | 0.16 / 0.49; 0.17 / 0.48 (classes only, no finish) |

On j3, routes a1 and b kept every pick in one class (Class3D: "no heterogeneity found at 8 A"; its half-set check one
class per half). On j5 the chosen classes of routes a1 and b hold 84-88 % of the classified particles (12-16 % set aside), and their
finishes reached 1.02 times the Nyquist resolution of the extracted
particles (2.63 A at 1.315 A/px). On j4 the final refinements of routes a1 and b found no 8-fold axis in the map and ran
in C1; the consensus refinement of all picks read 19.92 A. The chosen-class rule picked the class of highest precision
in all 20 runs of routes a1 and b and in 7 of the 10 runs of route a2. Routes a1 and b ran on one RTX PRO 4500
Blackwell GPU per case; a route took 377-711 s from the ab initio job to the final refinement (the classification job
81-171 s).

RELION's and cryoSPARC's classes were refined from the Celeris InitialModel C1 map of all picks, so their final
resolutions are not those programs' own finishes; their P / R are. In a second seed of cryoSPARC its classes of highest
precision repeated the separation (j2 P 0.64 / R 0.89 and 0.64 / 0.87; j4 0.21 / 0.99 in both arms), but its own rule
chose a junk class on j2 in both arms (P 0.03-0.04) and on j4 in arm (i) (P 0.007).

## Reading

- Where real particles are about a third of the picks (j5; j3 held out), the 3D routes reach the clean reference
  without 2D: on j5 routes a1 and b set 12-16 % of the particles aside in both seeds (2.69 A, as the 2D route and
  cryoSPARC); on j3 the classification keeps all picks in one class and the refinement of all picks in route b reaches the
  cleaned particles' map.
- On the junk-heavy complex (j2, 27 % real) the 2D route failed; the chosen class of route (a2), seed 0, holds 0.74 of
  the real picks at precision 0.65 (5.16 A, finer than cryoSPARC's finishes, 8.1-8.8 A, and than the deposited picks'
  6.15 A); the chosen 3D classes of routes a1 and b hold 0.64-0.70 of the real picks at precision 0.64-0.68 in three of
  four runs (7.45-7.75 A), against 0.86-0.87 at 0.56-0.65 for cryoSPARC's chosen classes (seed 0).
- At 10 % real (j4) no Celeris 3D route of the protocol separates the junk (P 0.10-0.11 for routes a1 and b, whose
  finishes find no 8-fold axis; route (a2) P 0.22 / R 0.76, seed 1, 7.2 A), against P 0.21 / R 0.99 for cryoSPARC; the
  2D route reaches 3.5 A.
- On the stress case (j1, 11 % real) routes a1 and b keep nearly all picks (P 0.11, R 1.00; 10.3-13.6 A); the 2D route
  gives the finest map (9.6 A).
- The documented route for cleaning picks is Class2D and Select.

## Rerun at commit ecf3711c9 (data: records/data/hetero-junk.json)

The same five cases, picks, labels and rule, run again at commit ecf3711c9 (<paper campaign>/bundles/ws/SN13/
hetero_junk_044.py; one NVIDIA RTX A6000 per case on a shared workstation). Route a1 (HeteroRefine from one map given
K times) does not run at this commit: HeteroRefine refuses one map given K times; route a3 (InitialModel with 4 classes
in C1, then HeteroRefine from its 4 maps) takes its place. RELION's and cryoSPARC's class assignments are this record's
(not rerun); their common final refinements ran again. P / R of the chosen class; final Refine3D resolution; mm =
map-model FSC 0.5 (A). Seeds 0 / 1.

| Case | c | ceil | a2 s0 / s1 | a3 s0 / s1 | b s0 / s1 | RELION | cryoSPARC (i) / (ii) |
|---|---|---|---|---|---|---|---|
| j5 (D3) | 0.39 / 0.96, 2.67 A, mm 2.79 | 2.81 A, mm 2.86 | 0.31 / 0.33, 2.85 A, mm 2.95; 0.41 / 0.46, 2.78 A, mm 2.87 | 0.39 / 0.26, 2.89 A, mm 2.97; 0.41 / 0.32, 2.91 A, mm 2.98 | 0.41 / 0.96, 2.69 A, mm 2.79; 0.41 / 0.96, 2.67 A, mm 2.78 | 0.43 / 0.52, 2.76 A, mm 2.87 | 0.41 / 0.98, 2.69 A, mm 2.78; 0.41 / 0.99, 2.69 A, mm 2.78 |
| j3 (N1) | 0.39 / 0.71, 6.99 A, mm 7.56 | 6.71 A, mm 7.76 | 0.40 / 0.34, 6.99 A, mm 7.34; 0.40 / 0.36, 6.84 A, mm 7.21 | 0.40 / 0.27, 6.99 A, mm 7.36; 0.38 / 0.30, 6.84 A, mm 7.26 | 0.32 / 0.99, 6.99 A, mm 7.16; 0.32 / 0.98, 6.99 A, mm 6.94 | 0.41 / 0.51, 6.84 A, mm 7.23 | 0.34 / 0.64, 6.45 A, mm 6.65; 0.34 / 0.46, 6.58 A, mm 6.75 |
| j2 (D1) | 0.06 / 0.01, 12.11 A, mm 32.3 | 5.03 A, mm 4.76 | 0.64 / 0.81, 4.72 A, mm 4.61; 0.50 / 0.70, 7.91 A, mm 7.86 | 0.60 / 0.75, 7.75 A, mm 10.1; 0.69 / 0.60, 6.05 A, mm 6.09 | 0.58 / 0.63, 8.07 A, mm 10.7; 0.30 / 0.95, 9.93 A, mm 12.4 | 0.68 / 0.64, 7.31 A, mm 9.85 | 0.56 / 0.86, 7.75 A, mm 10.1; 0.65 / 0.87, 8.8 A, mm 10.9 |
| j4 (D2) | 0.21 / 0.78, 3.54 A, mm 21.2 | 3.39 A, mm 3.22 | 0.20 / 0.29, 7.97 A, mm 16.4; 0.23 / 0.33, 3.75 A, mm 7.81 | 0.09 / 0.42, 17.71 A, mm 40.4; 0.02 / 0.09, 18.75 A, mm 35.2 | 0.11 / 0.95, 6.93 A, mm 43.3; 0.11 / 0.96, 7.08 A, mm 23.5 | 0.22 / 0.64, 9.37 A, mm 16.6 | 0.21 / 0.99, 3.58 A, mm 12.6; 0.21 / 0.99, 3.5 A, mm 12.2 |
| j1 (S1) | 0.24 / 0.62, 5.98 A, mm 10.7 | 8.08 A, mm 12.4 | 0.14 / 0.26, 13.58 A, mm 13.5; 0.13 / 0.22, 13.58 A, mm 13.4 | 0.13 / 0.28, 15.73 A, mm 13.7; 0.13 / 0.22, 15.73 A, mm 16.7 | 0.11 / 1.00, 8.79 A, mm 14.0; 0.11 / 1.00, 9.34 A, mm 13.6 | 0.15 / 0.40, 8.3 A, mm 13.4 | 0.16 / 0.49, 8.08 A, mm 13.2; 0.17 / 0.48, 8.08 A, mm 13.3 |

j2's 2D route again kept 2,362 picks (failed). The chosen-class rule picked the class of highest precision among classes
of >= 10 % in 10 of 10 runs of route b, 7 of 10 of a3 and 6 of 10 of a2.

j4 (D2): every final refinement ran in C8 and, except the deposited picks' (refined from an InitialModel of their own),
gave a map that disagrees with the deposited model (mm 7.81-43.3 A at half-map 3.50-18.75 A; the 2D route and both
cryoSPARC set-ups 3.50-3.58 A with mm 12.2-21.2 A). In each of the 18 C8 frame searches of these refinements (two per
refinement; the 2D route's refinement starts from a C8 InitialModel and runs none) the start map's correlation under the
C8 operators (0.651-0.879) was below that under a 19 deg control turn (0.832-0.917): the start maps show no clear
8-fold features (d2_frame_search in the data file; the scorer's own docking, with its own masks, in
d2_docking_diagnostic as supporting evidence).

Reading at this commit: on j5 and the held-out j3 route b reaches the cleaned particles' map in both seeds (j5: 17-18 %
of the particles set aside, P 0.41 / R 0.96; j3: one class); route a3 chooses classes of P 0.38-0.41 at R 0.26-0.32 on
these sets. On j2 the best route (a2 seed 0, P 0.64 / R 0.81) reaches 4.72 A (mm 4.61), finer than the deposited
picks (5.03 A, mm 4.76). On j4 no route separates the junk (best precision a2 seed 1, P 0.23 / R 0.33).
