# 3D heterogeneity on known mixtures: Celeris vs cryoSPARC and RELION

Post-fix status (2026-11-27): the HeteroRefine rows predate the 2026-11-25 refinement mask fix (1767a42a); not
rerun (record postfix-rerun, section J).

Question (2026-11-21): on particle sets whose classes are known, does Celeris's 3D classification (Class3D, fixed
poses) and multi-model refinement (HeteroRefine) recover the states - including a minority state - as well as
cryoSPARC's Heterogeneous Refinement / 3D Classification and RELION's Class3D, on their defaults?

Code: `scripts/hetero_bench.py` (maps, simulation, EMPIAR-10076 subset, Celeris arms, RELION command, RELION output,
scores, record), `scripts/hetero_cs.py` (cryoSPARC arms, cryosparc-tools). Record
`records/data/heterogeneity.json` (no paths; cases by ID). This protocol was committed before any
scored run (commit named under Results). A harness smoke test ran before it on a separate pilot set (4,000 particles,
SNR 0.05, data seed 99; not a case below) to check that every arm runs and is read back; its numbers are not results.

## Cases

Synthetic (all from PDB 6CVM, E. coli beta-galactosidase tetramer, protein atoms, 465 kDa; maps by
`modelval.model_map` on a 128^3 grid at 2.0 A/px, one common scale):
- states: **present** (the deposited model), **hinged** (chain A domain 5, residues 737-1023, 7.0 % of the atoms,
  turned 15 deg about the axis through residue 736's C-alpha that makes the fewest new contacts with the tetramer;
  displacement mean 7.8 A, max 15.8 A), **absent** (chain A domain 5 removed).
- particles: 40,000 per case; orientations uniform; shifts N(0, 3 A) per axis; CTF per micrograph of 200 particles
  (defocus U 1.0-2.5 um, astigmatism 0-400 A, 300 kV, Cs 2.7 mm, amplitude contrast 0.07), B 50 A^2 on the signal;
  white Gaussian noise at SNR 0.01 (variance ratio of the present state's images after CTF over the box); random half
  sets in the star (rlnRandomSubset). One data set per case (data seed = the case number); the arms' seeds vary.
- SNR choice (before any arm ran on a case): pilot sets at SNR 0.005 / 0.01 / 0.02 / 0.05 scored only by the oracle
  (each particle assigned with the TRUE maps, poses, CTF and noise level: the Bayes classifier, the ceiling of any
  method). 0.01 was taken: the oracle reaches 0.96-0.99 there, so the states are separable, while the noise still
  costs an estimated map most of that margin.

| case | states (populations) | oracle accuracy, full band / to 8 A | oracle recall of the minority to 8 A |
|---|---|---|---|
| m1 | absent / present (0.50 / 0.50) | 0.964 / 0.962 | 0.963 |
| m2 | absent / present (0.80 / 0.20) | 0.975 / 0.973 | 0.922 |
| m3 | absent / present (0.95 / 0.05) | 0.992 / 0.992 | 0.882 |
| m4 | present / hinged / absent (0.60 / 0.30 / 0.10) | 0.930 / 0.922 | 0.889 |
| m0 | absent only (1.00), classified with K 2: null control | - | - |

Held out (made and scored only to confirm a fix, never looked at while diagnosing): **h1** present / hinged 0.90 /
0.10 (a conformational minority), **h2** absent / present 0.95 / 0.05 with another data seed. (Made after the protocol
commit, on a cluster node; oracle accuracy full band / to 8 A and minority recall to 8 A: h1 0.968 / 0.966 / 0.759, h2
0.991 / 0.990 / 0.858.)

EMPIAR-10076 (**e10076**; bacterial 50S assembly intermediates, Davis et al. 2016): the 87,327 particles of
cryoDRGN's filter (Zhong et al. 2021) that carry one of the five published major classes (labels as distributed in
the cryoDRGN deposit, published_labels_major 0-4; the -1 and the 30-particle class 5 left out): 80,511 particles,
populations 0.018 / 0.112 / 0.246 / 0.254 / 0.370 (counts 1,449 / 9,041 / 19,815 / 20,412 / 29,794). Poses and CTF: the
deposit's cryoSPARC consensus refinement. Images Fourier-cropped 320 -> 128 px (3.275 A/px, Nyquist 6.55 A), one
stack for every arm. K 5. The labels are a published classification, not a ground truth: agreement says how closely an
arm reproduces it. The class of 1,449 (1.8 %) is the minority test on real data.

## Arms (each on its defaults; 3 seeds: 0, 1, 2)

Every arm gets the same particles (one RELION star per case: true / published poses, CTF, half sets), the same
consensus map (Celeris Reconstruct of all particles at those poses, unmasked) where a map is taken, and K = the
number of states (m0: 2). Mask / particle diameter where a program asks: 230 A synthetic, 280 A e10076.

Fixed poses (classification without alignment):
- **C-class3d**: Celeris Class3D, defaults (res_a 8 A, T 4, at most 25 iterations, variability start, hard
  classes, check_halves on); poses = the Reconstruct job.
- **R-noalign**: RELION 4.0.2 relion_refine Class3D `--skip_align` with its GUI's defaults (T 4, 25 iterations,
  initial low-pass 60 A, reference not on the absolute grey scale, flatten solvent, zero mask; CPU, 6 threads: RELION
  runs no accelerator without alignment).
- **S-class3d**: cryoSPARC v5.0.6 3D Classification, defaults; its required filter resolution set to 8 A (Celeris
  Class3D's res_a); no initial volumes (its "simple" start).

With alignment:
- **C-hetero**: Celeris HeteroRefine, references = the consensus map K times (noise added to repeats), defaults
  (global search in the first iteration, 12 iterations, from 20 A).
- **R-align**: RELION Class3D with its GUI's defaults (7.5 deg global sampling, offsets 5 px in steps of 1 px), the
  consensus map as reference; one GPU.
- **S-hetero**: cryoSPARC Heterogeneous Refinement, the consensus map K times, defaults (box 128).

Hardware: Celeris and cryoSPARC on a workstation's RTX PRO 4000 Blackwell (one GPU per run, held through the GPU
ledger); RELION on a cluster node's RTX 4500 Ada or RTX A5000 (the GPU arm) / 6 CPU cores. Times are each program's
job time on that hardware: Celeris against cryoSPARC is like for like, RELION is not.

## Scores

Per run, over all particles: the adjusted Rand index (ARI) of the classes against the states; classes matched
one-to-one to states (Hungarian rule on the overlap); per state its class's precision and recall; the minority =
the smallest state. Map quality of each matched class map (unmasked output map as the program writes it) against its
truth: the state map (synthetic) or, for e10076, the reconstruction of that published class at the published poses
(Celeris Reconstruct, the same for every arm); FSC in a soft mask of the truth maps' union (dilated 6 A, 6 A cosine
edge), mean over 20-8 A and over 8-5 A (e10076: 8 A to Nyquist), and the 0.5 crossing. cryoSPARC's 3D Classification
writes its class maps filtered at its filter resolution (8 A): its map scores above 8 A say nothing. m0: the larger
class's share, Class3D's half-set reproducibility.

## Rule (fixed before the runs)

Per case c and Celeris arm T (C-class3d, C-hetero): B = the external arm (of the four) with the highest mean ARI on c.
spread = the larger of the two arms' seed ranges (max - min over 3 seeds). T is **behind** on c when mean ARI(T) <
mean ARI(B) - spread, **ahead** when above mean ARI(B) + spread, else **level**. The same for the minority state's
recall on m2, m3, m4, e10076. Secondary: each Celeris arm against the best external arm of its own kind (fixed poses /
with alignment).

W6 is met when C-class3d is not behind on any case (m1-m4, e10076) in ARI or minority recall. A fix is kept (and a
default changed) only when: on m1-m4 and e10076 it is not behind the best external arm and not below the current
default by more than the seed spread on any case, it raises the failing case beyond the spread; on m0 it does not
make a split reproduce (check_halves) or move the larger class's share below the current default's; it passes on h1
and h2 (scored once); and the regression guard (`scripts/regression_guard.py`) shows no REGRESSION. Old jobs keep
their behaviour (settings version + migrate). One change at a time; a change that does not move the cases is recorded
here, not kept.

## Results

Protocol commit 52b3248d (before any scored run); harness 942567c2; record
`records/data/heterogeneity.json` (every run: ARI, per-state precision / recall, map FSC to the
truth, time, hardware; the rule's verdicts), tables by `scripts/hetero_tables.py`. Celeris arms on the defaults ran at
52b3248d (celeris/ as main 1ca1c416; the held-out cases' arms with the harness branch's code). Changes made while running, none touching a score:
- cryoSPARC numbers GPUs in CUDA's order (fastest first), not nvidia-smi's: the jobs of m2 and four of m3 were queued
  on the number of the GPU held but ran on the workstation's RTX PRO 6000 (their times are that card's; labels and
  maps are not affected). Fixed in hetero_cs.py (CS_GPU_ORDER) for the rest.
- e10076: two images of the deposited stack hold values ~1e33 (slices 32,612 and 80,348 of the subset); RELION's
  normalisation diverged on them (every posterior = the prior). They were left out for every arm (80,509 particles);
  every e10076 arm was run again on that set.
- RELION's GPU jobs that landed on one cluster node failed at start ("CUDA-capable device busy": a GPU held outside the
  scheduler); they were submitted again to the other nodes. RELION reads a copy of each stack divided by one constant
  (its background sd), the scale its normalised extraction gives (`scripts/hetero_relion_norm.py`); the other programs
  normalise images themselves.

### Every arm

| case | arm | ARI mean [min, max] | minority recall / precision | minority map FSC 20-8 / 8-5 A | job time (s) |
|---|---|--:|--:|--:|--:|
| m1 | R-noalign | 0.783 [0.780, 0.785] | - | 0.941 / 0.022 | 999 |
| m1 | S-class3d | 0.807 [0.805, 0.809] | - | 0.967 / 0.002 | 46 |
| m1 | C-hetero | 0.021 [-0.000, 0.055] | - | 0.949 / 0.652 | 62 |
| m1 | R-align | 0.198 [0.188, 0.208] | - | 0.451 / 0.007 | 2751 |
| m1 | S-hetero | 0.516 [0.463, 0.554] | - | 0.865 / 0.311 | 333 |
| m2 | R-noalign | 0.765 [0.760, 0.771] | 0.820 / 0.908 | 0.783 / 0.003 | 1006 |
| m2 | S-class3d | 0.760 [0.760, 0.761] | 0.952 / 0.799 | 0.940 / 0.003 | 59 |
| m2 | C-hetero | 0.004 [-0.000, 0.010] | 0.547 / 0.224 | 0.935 / 0.659 | 68 |
| m2 | R-align | 0.001 [-0.001, 0.003] | 0.521 / 0.209 | 0.467 / 0.004 | 2779 |
| m2 | S-hetero | 0.123 [0.073, 0.188] | 0.910 / 0.372 | 0.831 / 0.374 | 367 |
| m3 | R-noalign | 0.337 [0.008, 0.527] | 0.371 / 0.396 | 0.444 / 0.009 | 1785 |
| m3 | S-class3d | 0.002 [0.000, 0.004] | 0.657 / 0.066 | 0.916 / 0.003 | 49 |
| m3 | C-hetero | -0.000 [-0.000, 0.000] | 0.517 / 0.052 | 0.930 / 0.711 | 60 |
| m3 | R-align | -0.000 [-0.001, -0.000] | 0.460 / 0.047 | 0.410 / 0.002 | 3329 |
| m3 | S-hetero | 0.003 [0.001, 0.005] | 0.659 / 0.067 | 0.795 / 0.424 | 341 |
| m4 | R-noalign | 0.344 [0.220, 0.540] | 0.371 / 0.592 | 0.410 / 0.011 | 1835 |
| m4 | S-class3d | 0.336 [0.302, 0.400] | 0.537 / 0.183 | 0.904 / 0.004 | 54 |
| m4 | C-hetero | 0.001 [0.000, 0.001] | 0.315 / 0.104 | 0.919 / 0.600 | 75 |
| m4 | R-align | 0.048 [0.040, 0.056] | 0.304 / 0.553 | 0.237 / 0.009 | 3647 |
| m4 | S-hetero | 0.012 [0.005, 0.026] | 0.345 / 0.109 | 0.807 / 0.323 | 845 |
| e10076 | R-noalign | 0.779 [0.727, 0.824] | 0.298 / 0.332 | 0.441 / 0.038 | 3919 |
| e10076 | S-class3d | 0.585 [0.518, 0.693] | 0.618 / 0.088 | 0.733 / 0.054 | 93 |
| e10076 | C-hetero | 0.671 [0.628, 0.712] | 0.034 / 0.005 | 0.592 / 0.294 | 280 |
| e10076 | R-align | 0.392 [0.388, 0.395] | 0.410 / 0.038 | 0.290 / 0.034 | 6754 |
| e10076 | S-hetero | 0.718 [0.660, 0.768] | 0.008 / 0.002 | 0.437 / 0.125 | 738 |
| h1 | R-noalign | 0.068 [-0.032, 0.258] | 0.178 / 0.160 | 0.556 / 0.008 | 1634 |
| h1 | S-class3d | 0.098 [0.089, 0.108] | 0.862 / 0.217 | 0.909 / 0.003 | 50 |
| h1 | C-hetero | 0.000 [-0.000, 0.001] | 0.495 / 0.102 | 0.905 / 0.668 | 98 |
| h1 | R-align | -0.000 [-0.000, -0.000] | 0.475 / 0.099 | 0.528 / 0.001 | 2681 |
| h1 | S-hetero | 0.001 [-0.000, 0.002] | 0.500 / 0.105 | 0.822 / 0.468 | 422 |
| h2 | R-noalign | -0.027 [-0.044, -0.017] | 0.095 / 0.024 | 0.727 / 0.013 | 1648 |
| h2 | S-class3d | -0.000 [-0.000, 0.000] | 0.566 / 0.056 | 0.910 / 0.003 | 58 |
| h2 | C-hetero | 0.000 [0.000, 0.001] | 0.547 / 0.056 | 0.927 / 0.683 | 94 |
| h2 | R-align | -0.000 [-0.000, -0.000] | 0.472 / 0.048 | 0.475 / 0.001 | 3099 |
| h2 | S-hetero | 0.001 [-0.000, 0.002] | 0.567 / 0.057 | 0.784 / 0.384 | 380 |
| m0 | C-hetero | 0.000 [0.000, 0.000] | - | 0.965 / 0.715 | 61 |

Minority = the smallest state (m2, m3: present 20 % / 5 %; m4: absent 10 %; e10076: major class 0, 1.8 %; h1: hinged
10 %; h2: present 5 %). Map FSC = the matched class map against its truth map (see Scores); cryoSPARC's 3D
Classification and RELION write class maps filtered at their resolution, so their 8-5 A values are not comparable.
Times: Celeris and cryoSPARC per job on one RTX PRO 4000
Blackwell (the held-out Celeris runs on a cluster node's RTX 4500 Ada / A5000), RELION on a cluster
node (alignment on one RTX 4500 Ada / A5000, without alignment on 6 CPU cores).

### Verdict (the pre-registered rule)

Per case, the best external arm by mean ARI, the difference and the larger seed range (`spread`), as the rule reads
them (all four external arms; the record also has each kind against its own kind), for HeteroRefine (C-hetero):

| case | best external (ARI) | HeteroRefine default | verdict | minority recall: default vs best external | verdict |
|---|---|--:|---|--:|---|
| m1 | S-class3d 0.807 | 0.021 (-0.786, spread 0.055) | behind | - | - |
| m2 | R-noalign 0.765 | 0.004 (-0.761, spread 0.011) | behind | 0.547 vs S-class3d 0.952 (spread 0.141) | behind |
| m3 | R-noalign 0.337 | -0.000 (-0.337, spread 0.519) | level | 0.517 vs S-hetero 0.659 (spread 0.203) | level |
| m4 | R-noalign 0.344 | 0.001 (-0.344, spread 0.321) | behind | 0.315 vs S-class3d 0.537 (spread 0.494) | level |
| e10076 | R-noalign 0.779 | 0.671 (-0.107, spread 0.097) | behind | 0.034 vs S-class3d 0.618 (spread 0.917) | level |
| h1 (held out) | S-class3d 0.098 | 0.000 (-0.098, spread 0.018) | behind | 0.495 vs S-class3d 0.862 (spread 0.056) | behind |
| h2 (held out) | S-hetero 0.001 | 0.000 (-0.001, spread 0.003) | level | 0.547 vs S-hetero 0.567 (spread 0.250) | level |

HeteroRefine on its defaults is behind on m1, m2, m4, e10076 and h1 (ARI 0.000 - 0.021 on every synthetic case;
e10076 0.671).

Minority recall rewards a class that takes too many particles: cryoSPARC's 3D Classification reaches 0.952 on m2 at
precision 0.799 and 0.862 on h1 at precision 0.217 (ARI 0.098). No external arm recovers the held-out minorities: best
ARI 0.098 (h1) and 0.001 (h2). RELION with alignment from the consensus map and cryoSPARC's Heterogeneous Refinement
from K copies of it do not separate the synthetic states (means <= 0.20 and <= 0.52, mostly ~0); on these sets the
fixed-pose arms are the ones that classify.

### Class3D from given starts

Development runs (seed 0; `scripts/hetero_diag.py`):
- Started from the true states (z0), Class3D's 25 iterations end at ARI 0.964 on m3 (minority recall 0.999, precision
  0.94) and 0.933 on m2; one E-step from them gives 0.992 (m3) and 0.964 (m2).
- A random-subset start (`init` random) gave m2 0.065, m3 0.000, m4 0.117.

### HeteroRefine

HeteroRefine from K copies of the consensus splits every synthetic set by noise (ARI 0.00 - 0.06): the first
iteration's global search sends each particle to the noisy copy it happens to fit, and the classes then hold their
particles (it reports this itself: "0 of 2 reproduced"). On e10076 it reaches ARI 0.671.

## What is left

- The rule's minority-recall clause should weigh precision too (a recall-only score is won by over-assignment);
  changing it needs a new protocol.
- HeteroRefine: its start (one global search against K noisy copies of one map) splits by noise and then freezes.
- One SNR (0.01) and one particle size; the protocol's other dimensions (K > number of states, preferred orientation,
  pose errors) are not covered. Times: RELION ran on other hardware than Celeris / cryoSPARC; cryoSPARC's m2 jobs and
  four m3 jobs ran on the workstation's larger card (see the notes above).
