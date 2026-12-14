# Symmetry relaxation, symmetry expansion, localized reconstruction (2026-11)

Question: do Celeris's symmetry relaxation, symmetry expansion and localized reconstruction work
at the level of RELION and cryoSPARC on public data with a known answer; fix what falls short. Layout:
relaxation = a setting of Refine3D (stated `sym`, relaxed in the same job); expansion = SymExpand, then LocalRefine
of one subunit in a mask; localized reconstruction = SubParticles.

Compute: a cluster (RTX A5000; RELION 4.0.2 there, 3 MPI ranks, 2 GPUs), cryoSPARC 5.0.6 on
one workstation GPU (daytime slot). Scoring: map-model FSC of the half-map average against a model docked once into
the consensus, in that model's mask (3 A, soft 3 A) - one chain (or one alpha-beta pair) for the focused runs -,
band means as in the regression guard. Case IDs are anonymous.

## Audit (code on origin/main, 2026-11-26)

- Relaxation: RefineCore `relax_sym` (local search also over every copy A S; half 2 registered to half 1 after each
  relaxed iteration, `abinitio.relax_half_operator`, on every shell to the current resolution). Refine3D symmetrised
  the maps with `sym` whatever `relax_sym` said, so relaxing in one job was impossible (sym = relax_sym = D2: |G| x
  the search, no effect, nothing refused); the route was two jobs (refine in G, then C1 + relax_sym G). LocalRefine:
  UNSUPPORTED; MultiBody refuses; InitialModel none (Session ab initio `relax_from` only). No end-to-end test of
  Refine3D relaxation, no measured record.
- SymExpand: rows (uid, copy) at A S_k, shift kept, copies in their particle's half. Tests: 7 GPU sim tests. No
  record on real data. Next after a symmetric Refine3D offered SubParticles only; after SymExpand, LocalRefine
  "(add a mask)".
- SubParticles: Ilca et al. 2015 geometry, unique / random_copy, subtraction, height defocus, own reconstruction.
  Record: one public adenovirus set, hexon 1, 3,000 particles, 3.87 A (height sign +1); no RELION comparison.
- Operators: identical sets to `relion_refine --print_symmetry_ops` (RELION 5.0) for C4, D2, D7, T, O, I1, I2 (max
  deviation 5e-6); I3 / I4 refused. cryoSPARC: Dn 2-fold on y (odd n: our frame turned 90 deg about z), its I = our I1.

## Changes

- I3 / I4 (RELION's generators); tests pin two printed RELION operators per group.
- Refine3D `sym_relax` / `relax_iters` (6) / `relax_to` (C1): the symmetric refinement, then relax_iters iterations
  reconstructing with relax_to while each local search covers one copy per coset (`jobs.relaxed_pass`,
  `jobs.relax_copies`); Refine3D's `relax_sym` UNSUPPORTED. Summary record `sym_relax` (copies, symmetric pass's
  resolution, seconds, `asymmetry`: the halves' correlation of their asymmetric parts).
- Registration of the relaxed halves on the shells coarser than res_start only (`relax_register_res`): the shells
  the halves' common start shared.
- Next: SymExpand (group preset) and the relaxed refinement after a symmetric Refine3D; after SymExpand,
  LocalRefine with a mask made on its consensus (or MaskCreate first); a mask of the consensus offers the
  LocalRefine of the expansion. LocalRefine refuses a symmetry on expanded copies; its relax_sym refusal says why.

- relax_to C_n with several candidate axes (I, O, T; D2 -> C2): relax_iters // 2 (>= 3) iterations relaxed to C1
  first, the n-fold whose own C_n keeps most of the asymmetric part turned onto z (`sym_relax.located`, LOCATE_CLEAR
  1.3 warns); turned starts are the mean over the group of the map turned by R S (`jobs.turned_symmetric`).
- LocalRefine on expanded copies: priors 0.5 deg / 0.5 A where the settings keep 1 / 1 (`subtract.EXPANDED_PRIORS`).
- Helical: Refine3D `helical_relax_k` / `helical_relax_vote` (engine `helical_registers`; helical.screw_move_poses,
  screw_map, register_vote).

## M1 relaxation, known answer (RTX A5000 / RTX 4500 Ada)

Blob pseudo-C4 (tests/test_symrelax.py; 2,400 particles, 3 A/px, starts at random C4 copies): consistency with the
truth (within 10 deg up to one rotation) C4 only 0.26; relaxed 3 iterations 0.63, 6: 0.84 - 1.00 (5 runs), 10: 1.00.

m1 (model-based): C4 channel model docked in its consensus frame, residues 470-586 of one chain deleted, 16,000
particles 160 px at 2.08 A/px, defocus 0.8-2.5 um, starts = truth x random C4 copy x ~1.5 deg:

| arm | consistency | empty-site density | mm 8-5 | mm 12-8 | s |
|---|---|---|---|---|---|
| C4 (n_iter 8) | 0.257 | 1.002 | 0.939 | 0.989 | 43 |
| C4 + sym_relax (6) | 1.000 | 0.134 | 0.900 | 0.997 | 95 (relaxed 55) |
| RELION 4 --sym C1 --relax_sym C4, healpix 4, 2 GPUs | 0.9995 | 0.132 | 0.860 | 0.979 | 706 |
| cryoSPARC 4 homo_refine_new C4, relax none (+6 final iterations), 1 RTX PRO 4000 | 0.253 | 1.002 | 0.934 | 0.987 | 104 |
| ... refine_relax_symmetry maximization | 0.816 | 0.294 | 0.892 | 0.992 | 111 |
| ... marginalization | 0.893 | 0.225 | 0.895 | 0.993 | 117 |

RELION's map frame checked: best of the 4 C4 frames fits the truth at 0.996. Its own resolution 6.8 A vs ours 4.8 A.

m1ico: icosahedral shell (blobs, 60 x 4) with a portal (3 + 5 blobs) at one 5-fold, 4,000 particles 96 px at 4 A/px,
noise 2.0, starts = truth x random I copy, I map: share with the portal at the right vertex (up to its C5):

| route | runs | share |
|---|---|---|
| I only | 3 | 0.09 (1/12) |
| relax straight to C5 about the 5-fold nearest z, start turned once | 5 | 0.25 - 0.37 |
| ... start turned symmetrically (turned_symmetric) | 2 | 0.51, 1.00 |
| same particle refined as I3 (no turn), straight C5 | 3 | 0.997 - 0.999 |
| C1 stage first, then C5 (relax_iters 6 and 12) | 8 | 0.997 - 0.999 in 7; 0.15 in 1 (locate score 1.24: warns) |

Time (relax_iters 6): job 17 s vs 12 s for I only; relaxed part 4.5 s.

Controls on truly symmetric particles (whole-model mask, from the M2 consensus, n_iter 10 + 6 relaxed):

| case | sym | relaxed | plain C1 from the same poses | asymmetry r | time sym / relaxed |
|---|---|---|---|---|---|
| s02 D2 4,452 (3.5-2.8) | 0.528 | 0.295 | 0.283 | 0.001 | 46 / 76 s |
| s01 C4 39,352 (4.5-3.6) | 0.648 | (4.16 vs 3.83 A) | | 0.001 | 152 / 417 s |
| s03 D7 10,113 | 0.626 | (3.75 vs 2.96 A) | | 0.004 | 119 / 589 s |

## M2 expansion + LocalRefine of one subunit (model mask of that subunit)

Cases: s01 C4 channel 39,352 (256 px, 1.3 A/px), s02 D2 enzyme 4,452 (1.24 A/px), s03 D7 protease 10,113 (one
alpha/beta pair), s04 C8 channel 100,639. Consensus = Refine3D with the group (defaults).

| arm | s01 4.5-3.6 | s02 3.5-2.8 | s03 3.5-3.0 | s04 4.5-3.6 |
|---|---|---|---|---|
| consensus | 0.577 | 0.533 | 0.647 | 0.675 |
| Reconstruct of the expansion at the consensus poses | 0.572 | 0.524 | 0.634 | 0.669 |
| LocalRefine, defaults then (1 deg / 1 A priors) | 0.511 | 0.502 | 0.580 | 0.628 |
| ... drop_frac 0 | 0.513 | 0.498 | 0.584 | |
| ... drop_frac 0 + local_reg | 0.494 | 0.509 | 0.587 | |
| ... marginalize 4 | 0.526 | 0.520 | | |
| ... soft_final 2 | 0.531 | 0.506 | | |
| ... High resolution preset (marg 4, particle_scale, ref_denmod) | 0.554 | 0.555 | 0.631 | |
| ... priors 0.5 deg / 0.5 A (now the default for expanded copies) | 0.555 | 0.523 | 0.629 | 0.672 |
| SymExpand -> Subtract per copy -> LocalRefine | 0.504 | 0.520 | 0.585 | |
| LocalRefine of the consensus, not expanded | 0.412 | 0.274 | 0.177 | |
| RELION 4 expand + local auto-refine, sigma_ang 1, healpix 4 | 0.537 | 0.317 | 0.272 | |
| RELION 4, sigma_ang 0.5, healpix 5 | | 0.404 | | |
| cryoSPARC 4 sym_expand + new_local_refine (mask centre fulcrum, defaults) | 0.325 | 0.427 | | |
| ... with the alignment prior (sigma 3 deg / 2 A) | 0.551 | 0.516 | | |
| RELION 4 relion_reconstruct: consensus star (D2) / expanded star (C1) / its refined poses | | 0.521 / 0.521 / 0.307 | | |

Times (LocalRefine defaults): s01 445 s, s02 82 s, s03 652 s, s04 1,620 s; RELION s02 1,828 s, s01 2,493 s;
cryoSPARC (one RTX PRO 4000 Blackwell) s02 295 / 215 s (prior), s01 1,378 / 740 s; RELION
s03 16,328 s (141,582 copies, 2 GPUs).
Verdict: on these rigid assemblies expanded local refinement does not beat the consensus in either program; with the
0.5 deg priors it reaches the fixed-pose level. The RELION arm's setup was checked (its expanded star reconstructs to
the consensus); its loss comes from its own pose changes (median 1.84 deg, 90 % 4.24 deg).

## M4 helical sub-symmetry (engine level, simulated)

800 segments on 40 filaments, 22 A / 60 deg, segments every 3 subunits, every 2nd subunit an extra blob, 4 A/px;
alternation kept = |even - odd| / (even + odd) of the extra blob's density (truth 1, full screw 0.01):

| extra amplitude, noise | vote filament | vote segment | from the true map: right register (filament / segment) |
|---|---|---|---|
| 2.5, 0.8 | 0.983 (halves r 0.74) | 0.987 (0.75) | 1.00 / 0.86 |
| 2.5, 1.2 | 0.755 (0.37) | 0.564 (0.26) | 1.00 / 0.84 |
| 1.0, 1.2 | 0.24 (0.03) | 0.10 (0.02) | 0.90 / 0.67 |

A feature too weak per segment does not grow from a symmetric start (each half locks onto its random first
assignment); 12 iterations or a 20 A register band did not change that.

Helical control m6 (case h01: public rod virus, 13,186 segments, true helix; RTX A5000, Refine3D helical 4 iterations,
then helical_relax_k 2, relax_iters 6, filament vote, 4 folds): helical alone 72 s, 3.70 A; relaxed 73 s total (the
6 relaxed iterations 24 s; the runs were separate jobs, so the helical part differs by run noise), 3.70 A at both
screws. Registers: 44 % moved per iteration, 41 % by the filament vote against the segment's own best (no signal:
the vote follows the tracks). The first diagnostic (halves' alternating parts correlated in register) read 0.45:
the full-screw symmetrisation's resampling is alike in both halves. Now measured against a control (half 2 moved
one subunit): 0.454 in register, 0.397 control, r 0.057 -> warns (RELAX_SHARED_MIN 0.1). Helix sim with the control
(as M4, 4 folds): 2.5 / 1.2 r 1.18 / 1.12 (in register 0.57, control -0.61; filament / segment); 1.0 / 1.2 0.08 /
0.09. Point groups (projection-based, control = half 2 through each other copy): D2 enzyme r 0.001 (in copy 0.000,
control -0.000), blob pseudo-C4 1.16 (in copy 0.87, control -0.29). The point-group form never read the shared
resampling (D2 0.001 before), the helical form did.

## Regression guard (branch at 09705c0b, RTX A5000; baselines 7b86d1e2)

beta-gal 0.5275 (0.5292), T20S 0.6253 (0.6242), HCN1 0.6752 (0.6707), HCN1 LocalRefine 0.4116 (0.4126), CB1 0.5895
(0.5841), INX-6 0.4754 (0.4741): all ok. To be repeated on the final code.

## Held-out scoring (relax_folds)

Helix sim (as M4), with 4 folds by filament: amplitude 2.5 / noise 0.8: 0.989 / 0.990 (filament / segment); 2.5 / 1.2:
0.986 / 0.956 (halves r 0.57 / 0.54; without folds 0.755 / 0.564); 1.0 / 1.2: 0.28 / 0.12 (8 folds 0.29 / 0.11);
relaxed time ~2x. Point groups: blob pseudo-C4 1.00 with and without (3 runs each); portal I -> C5 (relax_iters 6)
0.998 - 0.999 in 3 of 4, 0.44 in 1 (locate 1.01, warned) with folds, 4 of 4 without. Default: 4 folds for helical,
off for point groups.

## M3 localized reconstruction (case l01: public adenovirus set, deposited particles with RELION I1 poses, hexon 1
marker file; RTX A5000)

8,636 of 8,684 particles (48 on 3 stacks did not download), 1200 px at 1.31 A/px. Capsid Reconstruct I1 box 590
(2.66 A/px): 5.35 A (Nyquist). SubParticles (hexon-1 vector from the marker file, diameter 140 A, box 192, from the
particle images, subtracted): 518,160 sub-particles (60 per particle), localized reconstruction 3.87 A, 657 s;
Refine3D C1 of the sub-particles (n_iter 8): 3.40 A, 815 s. The earlier 3,000-particle record: 3.87 A / 3.65 A.
Export check: the job's RELION star (first 60,000 rows) reconstructed by relion_reconstruct --ctf per half vs the
job's own map: FSC 0.90 / 0.92 / 0.87 / 0.71 / 0.66 at 20 / 12 / 8 / 6 / 5 A, the same map mirrored 0.01.
Map-model (2026-11-27): the deposited capsid model (PDB 5TX1, coordinates centred on the capsid as EMD-8471) fits the
I1 capsid map as deposited (asymmetric unit vs map in its mask: cc 0.80 with the map negated; turned 90 deg about z
0.04, mirrored 0.22) - same frame, same hand. The hexon-1 marker is the centroid of hexon trimer A/B/C (0.0 A). Placed
by the geometry alone (y = R (x - v), R = rotation_to_z(v)), maps negated back: localized reconstruction FSC 0.5
3.86 A, mean 0.832 at 6-4.5 A, 0.600 at 4.5-3.6 A; Refine3D C1 of the sub-particles 3.57 A, 0.844 / 0.699 (R^T or a
mirror: ~0). The earlier failure was the docking search (scripts/denmod_eval.dock: voltools.align_maps, check_hand)
on this target, not the frame, hand or origin; not investigated further. Import note: ImportParticles' auto contrast negated these stacks
(strongest ring of the 1,500 A capsid average); every map then warned that its strongest density is negative.

I -> C5 cost on these particles (Refine3D from the imported poses, n_iter 4, max_res_a 8, box 398 at 3.95 A/px):
I1 alone 640 s (7.94 A, Nyquist); I1 + sym_relax relax_to C5 (relax_iters 6: 3 C1 iterations over 60 copies, 3 C5
over 12) 1,491 s, relaxed part 856 s (2.3x the job); locate score 1.00 (warned: no axis stands out - the capsid has
no unique vertex in this data), halves' asymmetric parts r 0.88 (all shells to 8.7 A; no band finer than the 8 A
registration).

Rerun with the controlled diagnostic (same settings): 1,537 s, relaxed 854 s, locate 1.00 (warned); asymmetry in copy
0.882, control -0.079, r 0.961 - but registration 8 A = the refinement's limit, so every shell measured chose the
halves' copy (r_finer none): not an independent check. The job now says so (`independent` false). The run also
warned 90 % of poses moved > 10 deg and negative density (the import's contrast flip, M3 note).
Limit: on the blob pseudo-C4 sim (registration 12 A, band to 7.4 A) r 1.17 but r_finer -0.005 - its odd part is
coarse. A high r is therefore mostly evidence from the registration band; the dependable direction is the low r of a
symmetric particle (D2 0.001, TMV 0.06), which the warning uses.

## Expansion + focused classification route (2026-11-27; our cryoSPARC route; RTX A5000)

Route: consensus -> SymExpand -> LocalRefine in a subunit mask -> Class3D in the mask (no alignment, K 4) -> Select
(stand-in rule: resolution within 1 A of the best class, share >= 5 %) -> LocalRefine -> ... -> High resolution.
Cases: c3h (in-house C3 set, 24,227 particles x 3, subunit = F1 + F2 + two Fabs of our model, which is
built into these data: secondary), h1u (HCN1 39,352 x 4, subunit A, 5U6O), h1d (h1u's images with subunit A's CNBD
470-586 - its consensus density times a model mask, at each copy's pose with CTF and shift - subtracted from a random
30 % of the 157,392 copies; truth per copy).

Links: every job ran; the Select of a classification of copies kept particles, not copies (17,808 -> 17,632 rows
after a class of 16,707), fixed (copies.npz, any job of copies decides which copies a later job takes); round 2+
LocalRefine took 1 deg priors (fixed: the expanded-copy priors along the route); Next chained wrong (fixed).

Whole subunit, half maps in the subunit mask (c3h 4.5-3.6 / h1u, h1d 4.5-3.6):

| arm | c3h | h1u | h1d |
|---|---|---|---|
| consensus | 0.748 | 0.512 | 0.474 |
| LocalRefine round 0 (all copies) | 0.716 | 0.480 | 0.442 |
| chained rounds 1 / 2 / 3 (from the previous round's poses) | 0.691 / 0.670 / 0.655 | 0.461 / 0.443 / 0.428 | 0.411 / 0.387 / 0.365 |
| chained, final High resolution | 0.721 | 0.470 | 0.406 |
| Reconstruct, consensus poses: all / round-1 / round-3 copies | 0.736 / 0.731 / 0.725 | 0.498 / 0.496 / 0.497 | 0.462 / 0.457 / 0.452 |
| High resolution LocalRefine from the consensus poses: all / round 1 / round 3 | 0.778 / 0.775 / 0.767 | 0.543 / 0.542 / 0.541 | 0.507 / 0.498 / 0.492 |

The region that varies (h1d: the CNBD; map-model 6-4.5 A vs 5U6O in its mask, density relative to the rest of the
chain - undamaged 1.10 - 1.16):

| arm | CNBD map-model | CNBD half maps | density |
|---|---|---|---|
| consensus | 0.641 | 0.342 | 0.78 |
| chained final | 0.622 | 0.375 | 0.96 |
| Reconstruct all / round 1 | 0.621 / 0.655 | 0.316 / 0.385 | 0.78 / 0.89 |
| High resolution from consensus poses: all / round 1 / round 3 | 0.674 / 0.691 / 0.679 | 0.436 / 0.489 / 0.466 | 0.89 / 0.98 / 0.95 |
| undamaged h1u: all / round 1 | 0.664 / 0.663 | 0.733 / 0.731 | 1.16 / 1.15 |

Classification on h1d: round 1 kept 143,240 of 157,376 copies; of the 14,136 dropped 87 % were damaged (damaged
share 30.0 % -> 24.4 % kept; recall of good copies 0.98); rounds 2 / 3 dropped mostly good copies (24.9 / 24.6 %).
c3h: round 1 class 3 (2,588 copies, 3.6 %) has no density at the top Fab (chains Q,R: 0.04 of F1/F2's, other classes
1.00 - 1.16) - copies without that Fab; dropping them: Fab Q,R density 1.040 -> 1.064, its half maps 4.5-3.6 A 0.794 ->
0.796, whole subunit 0.778 -> 0.775. The model's second Fab (O,P) has no density in any map or class (ratio ~0).

Chained route after the LocalRefine fixes (whole-map subtraction, prior_centre origin, Class3D carrying the origin;
fresh jobs, head after merge b143cad3), half maps in the subunit (4.5-3.6 A) lr0 / lr1 / lr2 / lr3 / final High
resolution: h1d 0.442 / 0.432 / 0.428 / 0.426 / 0.491 (CNBD map-model 6-4.5 A 0.620 / 0.642 / 0.625 / 0.620 / 0.668,
density 0.81 / 0.92 / 0.88 / 0.87 / 0.93); c3h 0.716 / 0.715 / 0.712 / 0.707 / 0.769 (map-model 3.6-3 A final 0.504;
copies 72,681 -> 69,611 -> 66,693 -> 64,056). Before the fixes the same chain lost 0.02 a round (h1d final CNBD
0.622). The anchored arms (High resolution of round 1's copies from the consensus poses) stay ahead: CNBD 0.691 /
0.98, c3h 0.775.

Findings: (1) the gain over the consensus is the High resolution local refinement of the copies from the consensus's
poses (all copies: c3h +0.030, h1u +0.031); chaining local refinements drifts every round, even without damage.
(2) Dropping copies by focused classification helps the region that varies (CNBD map-model +0.017, density 0.89 ->
0.98) and costs the rest a little (~0.003); one round is best. Workflow and Next now: one round, every refinement
from the SymExpand's poses, High resolution.

height_defocus (LocalRefine, expanded copies; median |dz| 7 - 22 A): bgal map-model 3.5-2.8 A off 0.5232, +1 0.5356,
-1 0.5183; round 0 c3h 0.7196 -> 0.7167, h1u 0.5548 -> 0.5457, h1d 0.5177 -> 0.5097; with High resolution on round 3
copies c3h 0.7320 -> 0.7303, h1u 0.5719 -> 0.5743, h1d 0.5348 -> 0.5351. Not better everywhere: stays off.

c3h model trimmed (2026-11-27; the chains that do not fit the map removed): our model holds a second
Fab per protomer with no density. Per-chain check in the consensus map (job 43; correlation with the chain's model
map in its 2 A mask / mean density relative to the median chain): the F1, F2 and first-Fab chains 0.66 - 0.74 /
1.02 - 1.13; the second Fab's three copies O,P / U,V / W,X -0.07 to -0.03 / -0.04 to 0.00 (removed); the small chains
G, I, K (39 - 61 atoms, glycans) 0.25 - 0.34 / 0.71 - 0.87 (weak, kept). A copy without O,P,U,V,W,X
(a trimmed copy beside the inputs; the original untouched) and the subunit as D,C,Q,R (F1, F2, first Fab)
score c3h from now on. Rescored (half maps / map-model in the D,C,Q,R mask, 4.5-3.6 A; 3.6-3.0 A map-model):
consensus 0.780 / 0.765 (0.523); LocalRefine of every copy 0.762 / 0.759 (0.512); High resolution from the consensus
poses, every copy 0.803 / 0.768 (0.550), round 1's copies 0.801 / 0.766 (0.545); chained route (fresh, fixed engine)
final 0.795 / 0.764 (0.539); before the LocalRefine fixes 0.771 / 0.744 (0.509). The focus mask the refinements and
classifications used still held the empty Fab's volume (it came from the full model); not rerun - the cryoSPARC arm
takes the same mask.

cryoSPARC 4 route on c3h (old import; rerun on the checked import below) (2026-11-27, RTX PRO 4000 Blackwell; the same star / consensus map / focus mask;
import of the CTF-refined consensus export, sign -1): sym_expand C3 -> new_local_refine (fulcrum mask centre) ->
[class_3D, 4 classes, focus mask, target 8 A -> keep by the stand-in rule -> new_local_refine from the previous
round] x 3 -> final new_local_refine with non-uniform regularisation. Every class_3D split the copies into four equal
classes (17,000 - 19,600 each), all at 8.1 A (the target resolution caps the class FSC) and all with the top Fab
(density 0.94 - 1.05 of F1/F2's): the rule kept every copy, and no class isolated the 3.6 % of copies without the Fab
that Celeris's round 1 found. Its maps turn off the model's frame round by round (rigid fit onto the consensus map:
0.9 / 1.6 / 2.7 / 3.3 / 4.2 deg, 0.4 - 2.0 A); scored after that fit, D,C,Q,R mask (half maps / map-model 4.5-3.6 A;
map-model 3.6-3.0 A): defaults lr0 0.541 / 0.567 (0.281), rounds 1 - 3 0.513 / 0.567, 0.507 / 0.568, 0.514 / 0.562,
final 0.533 / 0.561 (0.276); with the alignment prior (3 deg / 2 A) lr0 0.741 / 0.666 (0.398), after one round
0.699 / 0.695 (0.401). Times: local refinements 15 - 34 min each (prior 15 / 20 min), class_3D 5 - 7 min. Celeris on
the same particles (A5000): consensus 0.780 / 0.765 (0.523), High resolution from the consensus poses 0.803 / 0.768
(0.550), chained route final 0.795 / 0.764 (0.539).
Input check: reconstruction at the exported consensus poses, no refinement, D,C,Q,R mask (half maps / map-model
4.5-3.6 A; 3.6-3.0 A): cryoSPARC homo_reconstruct 0.735 / 0.749 (0.247 / 0.441), Celeris Reconstruct 0.779 / 0.765
(0.343 / 0.521) - the same poses read differently, so part of the gap is the import: the RELION export carried the
CtfRefine's beam tilt / even Zernike / magnification as optics columns, which cryoSPARC's import likely ignores. The
rigid fit onto the consensus costs about 0.02 itself (reconstruction unfitted 0.749 vs fitted 0.727 map-model).
Redone 11-28 with the .cs export of main (ExportParticles cryosparc: images with the CtfRefine's beam tilt / even
Zernike / magnification applied, star for Import Particle Stack): cryoSPARC homo_reconstruct at those poses, sign -1,
unfitted: 0.768 / 0.760 (0.325 / 0.512); sign +1 gives the inverted map (map-model -0.760), so -1 is right. After
cryoSPARC's own Global CTF Refinement of that import (defaults, mask of the reconstruction) and a reconstruction:
0.769 / 0.761 (0.331 / 0.518). Celeris Reconstruct at the same poses 0.779 / 0.765 (0.343 / 0.521). So the import
was most of the 11-27 gap (0.735 -> 0.768 half maps); what is left at fixed poses is 0.01 (half maps) / 0.005
(map-model) at 4.5-3.6 A. Route rerun on that import (11-28, one round, D,C,Q,R mask; half maps / map-model
4.5-3.6 A unfitted, fitted onto the consensus in brackets): with the alignment prior (3 deg / 2 A) lr0 0.762 / 0.741
(0.763 / 0.675), after one round of class 3D + local refinement 0.732 / 0.682 (0.733 / 0.700); defaults lr0 0.583 /
0.586 (0.587 / 0.605), after one round 0.564 / 0.380 (moved 1.8 deg; fitted 0.573 / 0.598). Celeris on the same
particles: consensus 0.780 / 0.765, High resolution from the consensus poses 0.803 / 0.768, chained route final
0.795 / 0.764. With the inputs checked, the c3h route numbers above are no longer provisional: cryoSPARC's local
refinement of the copies stays 0.04 (half maps) / 0.03 (map-model) under Celeris's at its best (prior), and its
default and chained arms drift.

## TRPV5 with calmodulin (EMPIAR-10256; one CaM per C4 tetramer; RTX A5000, main 2026-11-28)

The authors' 66,071 particles with their poses (the deposited particle file; 65,922 whose stacks downloaded whole), 1.059
A/px, box 256; PDB 6O20 fitted by FitModel into the C1 reconstruction at those poses (cc 0.81; calmodulin chain F
0.58, its peptide E 0.47). Scored: calmodulin (F,E) density at each of the four sites relative to the channel (A-D),
and map-model / half maps in its mask. The deposited poses smear calmodulin over the four sites (as cryoSPARC's case
study says): C1 reconstruction at them 3.39 A, calmodulin 0.52 at one site, map-model 6-4.5 A 0.476; C4 refinement
3.19 A, 0.52, 0.551.

| route | calmodulin at its site / the other three | CaM map-model 8-6 / 6-4.5 / 4.5-3.6 A | resolution |
|---|---|---|---|
| C1 at the deposited poses | 0.52 (all four alike) | 0.535 / 0.476 / 0.380 | 3.39 |
| Refine3D C4 | 0.52 | 0.562 / 0.551 / 0.493 | 3.19 |
| Refine3D C4 + sym_relax (C1, 6 iterations) | 0.52, no shared asymmetry (warned) | 0.492 / 0.444 / 0.370 | 3.43 |
| ... aligning to 10 A only | 0.42 | | 9.35 |
| SymExpand C4 + Class3D of the copies in a mask of one calmodulin site (K 4) | one class of 98.8 % - no split | | |
| Class3D of the particles in a mask over the four sites (K 4, variability start; as cryoSPARC's case study) | classes of 21 - 29 %, each with calmodulin at its own site: 0.94 - 0.98 there, 0.36 - 0.42 at the others | | |
| ... random start | 57 / 14 / 28 / 1 % (one mixed class) | | |
| the four classes turned into one frame (A S_j^T), Reconstruct C1 | 0.955 / 0.41, 0.37, 0.38 | 0.736 / 0.747 / 0.623 | 3.39 |

So the per-particle focused classification over all four sites, then each class turned into one frame, gives the
single-calmodulin map (CaM map-model 0.747 vs 0.476 / 0.551 smeared). Symmetry relaxation does not find calmodulin
(about 5 % of the mass, near the axis), nor does focused classification of the expanded copies with one site's mask
(diagnosed below). Turning classes into one frame: Reconstruct `align_classes` C4 (job 46 on the K 4
classes): operators 1 / 4 / 2 / 3 for classes 1 - 4 (19,128 / 14,040 / 16,029 / 16,725 particles), masked map cc
after / before the turn 0.950 / 0.688, 0.953 / 0.694, 0.953 / 0.730; calmodulin 0.955 / 0.409, 0.371, 0.377; CaM
map-model 6-4.5 A 0.747; 3.39 A - the numbers of the earlier turn by hand. After review (operators chosen on maps cut to 10 A,
each half set from its own class half maps, maps centred inside the focus mask; job 49): the same operators in both
halves (1 / 4 / 2 / 3), cc after / before 0.966 / 0.558, 0.968 / 0.562, 0.969 / 0.619; the map unchanged (calmodulin
0.955 / 0.409, 0.371, 0.377; map-model 0.747; 3.39 A). Next offers it after a focused C1 Class3D of a symmetric
refinement's particles (tests/test_job_inputs.py::test_partner_at_one_site_next).

cryoSPARC 5.0.6 on the same particles (one RTX PRO 4000 Blackwell, 2026-11-28; import of the deposited particles
with their poses; one image of them is corrupt - values to 1e34 - and cryoSPARC's 3D classification stops on NaN with
it in, so 65,921 particles; class3D_use_scales none; 4 A target, "simple" start, no input volume, defaults
otherwise). Calmodulin per site scored on the class maps as above (cryoSPARC writes them at 1.88 A/px, box 144):

| cryoSPARC | classes | calmodulin at its site / the other three | time |
|---|---|---|---|
| 3D Classification of the particles in the four-site mask, K 4 | 16,330 - 16,599 each (25 %) | 0.91 - 0.92 / 0.35 - 0.39 | 2.3 min |
| Symmetry Expansion C4 + 3D Classification of the copies in one site's mask, K 4 | 62,113 / 65,549 / 66,683 / 69,339 | the 69,339 class 0.923 / 0.42, 0.42, 0.43; the others 0.29 - 0.74 spread over the other sites | 6 min |

So cryoSPARC's copy route splits it: one class of 26 % of the copies with calmodulin at the masked site at 0.923
(oracle copies 0.955), where Celeris's copies classification drains (98.8 %; best variant 0.76 precision; the finer
E-step band alone does not close it, table below). Annealed assignment from balanced random subsets (cryoSPARC's
scheme) was tried: no gain (table below). The oracle is the limit of the precision numbers, not the classes: scored
like cryoSPARC's, on its maps, the equal-priors K 4 class (job 39, 73,087 copies, 27 %) has calmodulin at 0.964 at
the masked site and 0.42 - 0.46 at the others - above cryoSPARC's 0.923 and the oracle copies' 0.955 - and it holds 2
copies of 11,669 particles and 3 of 934 (44,875 with one, 8,421 with none): calmodulin at two sites of some
particles, which the particle classification's labels (one site per particle) cannot have. Equal priors is the
default for symmetry copies (Class3D class_priors auto) since 2026-11-28: simulated calmodulin copies K 4 0.994 / 1.0
and K 2 0.904 / 1.0 (populations as priors 0.994 / 1.0, 0.924 / 1.0); HCN1 copies with a damaged CNBD in 30 %
(route round 1, K 4): equal priors 39,268 / 41,442 / 42,724 / 33,942 copies, 13.6 / 75.2 / 12.0 / 16.5 % damaged -
the damaged class holds 66 % of the damaged copies, the other three 13.9 % damaged; populations as priors 12,885 copies
93 % damaged (25 % of them) beside 143,497 at 24.5 %. Through the job's default (class_priors auto, TRPV5 copies K 4):
0.758 / 0.817, as with the setting off. Regression guard on this code (RTX A5000): beta-gal 0.5275, T20S 0.6253, HCN1
0.6754 (better), HCN1 LocalRefine 0.4112, CB1 0.5889 (better), INX-6 0.4752: ok; refine-honesty tests pass. The
four-site particle route is matched by both programs (Celeris 0.94 - 0.98 at 1.06 A/px, cryoSPARC 0.91 - 0.92 at
1.88 A/px).

### Why the copies' classification fails on TRPV5 (RTX A5000, 2026-11-28)

Known answer, simulated: 30,000 particles projected from the fitted 6O20 (calmodulin at one site of
each), noise 3, 2.118 A/px box 128, refined C4. All three routes find it: particle Class3D over the four sites K 4
purity 1.0 (7,480 - 7,525 per class); SymExpand + copies Class3D in one site's mask K 2: best class 92.4 % right copies
at 100 % recall, K 4: 99.4 % / 100 %; sym_relax copy consistency 1.0; oracle copies (truth as the classes) calmodulin
0.95.

Real: oracle labels from the particle classes above (each particle's class gives the copy with
calmodulin in the masked site: 263,688 copies, 25 % "here"). Reconstructing the oracle "here" copies: calmodulin 0.955
(job 30) - the signal is in the copies; the classification does not hold it. Best class's precision / recall of the
"here" copies, mask of one site (job 12), 25 iterations unless said:

| copies Class3D | precision | recall | time |
|---|---|---|---|
| K 4, defaults (variability start) | 0.253 | 1.000 (drained: 98.8 %) | 9 min |
| K 4 random start / res 12 A / no subtraction | 0.253 / 0.251 / 0.252 | 1.0 | |
| K 2 | 0.986 | 0.138 | 4 min |
| K 4 / K 2, reference FSC shared by the classes | 0.253 / 0.986 | 1.0 / 0.138 | |
| K 4 / K 2, class priors held equal (not updated) | 0.758 / 0.527 | 0.817 / 0.956 | 6 / 3 min |
| K 4 / K 2, soft assignment | 0.614 / 0.569 | 0.930 / 0.938 | 8 min |
| K 4 / K 2, soft + equal priors | 0.754 / 0.506 | 0.832 / 0.966 | 9 min |
| K 6, equal priors | 0.821 | 0.710 | 8 min |
| K 4, equal priors, 40 iterations | 0.758 | 0.817 (converged as at 25) | 6 min |
| K 4, E-step to 4.5 A (cryoSPARC's 4 A target) | 0.958 | 0.286 | |
| K 4, equal priors, E-step to 4.5 / 6 A | 0.741 / 0.751 | 0.807 / 0.813 | |
| K 4, random start, equal priors (annealing as built: start T 1.0 on these copies - no annealing) | 0.744 | 0.825 | |
| ... start T 4 falling to 1 over half / 0.8 of 25 / 40 iterations | 0.738 / 0.649 | 0.816 / 0.609 | |
| K 4, random start, populations as priors, T 4 over 0.8 of 40 | 0.250 (drained) | 1.0 | |
| K 4, equal priors, no subtraction (E-step 8 / 4.5 A) | 0.705 / 0.691 | 0.790 / 0.780 | |

Equal priors move the drained K 4 from 0.25 to 0.76 precision against the oracle; at first (before the class maps
were scored) that read as short of the particle route (asked: >= 0.9 precision at >= 0.8 recall) and equal priors
and soft assignment were dropped. Scored on the maps (above: 0.964, cryoSPARC 0.923) and with two-site particles in
the class, the oracle is what caps the precision: equal priors became the default for copies (class_priors auto);
soft assignment and the shared reference FSC stay dropped. The drain is the class sizes (log prior) on a lopsided
problem - a quarter of the copies, weak per copy - at the real data's signal; the simulation at higher signal does
not show it. Also offered for a partner at one of n sites: the particles over all sites (K n) + Reconstruct
align_classes; Next offers it when the copies' classes drain (largest >= 90 %).

## Regression guard on the final engine (93836683, RTX A5000)

beta-gal 0.5275, T20S 0.6253, HCN1 0.6750 (better), HCN1 LocalRefine 0.4118, CB1 0.5892 (better), INX-6 0.4753: ok.

PENDING: cryoSPARC arms (11-27 13:30); route: TRPV5 (EMPIAR-10256, downloading), cryoSPARC route arms (11-28).
