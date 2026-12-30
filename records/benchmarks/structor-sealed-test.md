# Structor and ModelAngelo on 40 held-out EMDB maps (sealed test)

Question: how much of a deposited protein model does Structor build from the map and the sequences, and how does
that compare with ModelAngelo on maps that neither the networks' training nor any choice of settings has seen?
This record fixes the protocol before the test maps are run; the results are added below after the single run.

## Protocol (committed before any run on the test maps)

Nothing below is changed after results are seen. A map that cannot be run stays in every table with its reason and
scores 0 (below). Only a pure input / output bug of the harness (a reader or writer that loses or corrupts data) may
be fixed during the run; it is then recorded under "Run notes" and the affected maps are run again.

### Frozen code and weights

- Protocol: the commit that adds this record (its hash is given with the results).
- Weights: `structor-w2.pt` (`celeris.structor.WEIGHTS`), 17,690,220 bytes, SHA-256
  `49bd54e96fc68cd841710aab1256944d08e324ed95afba5a27ab26942063bd5e`: the detector, the second-stage graph network
  and the linker used by the hand check, with the run settings stored in the file (builder `stage2`, keep cut 0.04,
  link end bias `u` 0.75, pruning `min_len` 3, copies regrouped by continuity). The training code and data lists are
  in `training/structor/` (README.md there).
- Builder: the `celeris` package at the same commit (the frozen commit), used unchanged for every test map; Structor at the defaults of
  that commit.
- ModelAngelo 1.0.13 (git commit `c826faddba01e478845671162a0dc4a11992be2b`, `v1.0.13-4-gc826fad`), weights
  `model_angelo_v1.0` (checkpoints `nucleotides` for `build` and `nucleotides_no_seq` for `build_no_seq`), at its
  default settings (3 graph-network rounds, language model `esm1b_t33_650M_UR50S`), one GPU.

### How the 40 test maps were chosen

The test maps are the `test` list of `training/structor/manifest/split.json`, made by `training/structor/fetch.py
list` + `split` (rule in `manifest/rule.json`):

- EMDB search: single-particle maps between 2.0 and 4.5 Å with a fitted PDB entry. Kept: exactly one fitted PDB
  entry, a map of at most 250,000 kB, a protein entity in the RCSB 30 % sequence-identity clusters.
- The kept entries are shuffled (`random.Random(0)`) and picked in five resolution bins (2.0-2.5, 2.5-3.0, 3.0-3.5,
  3.5-4.0, 4.0-4.5 Å), 8 per bin, at most one entry per 30 % cluster.
- Test entries were released from 2025-06-01 on (after ModelAngelo 1.0's release) and share no 30 % cluster with any
  of the 650 training entries (released before 2024). The 25 validation entries (released in 2024) share no cluster
  with the training or the test entries. The extended training list of the second stage (`train_ext`, 2,315 entries
  released before 2024) excludes every cluster of the validation and test entries.

### Withholding and the tuning rule

- No test map entered the training of any network: the detector and the linker were trained on the 650 training
  entries, the second stage on `train_ext`; every checkpoint was chosen on the 25 validation maps.
- Every setting of the builder (keep cut, link end bias, pruning, register, copy regrouping, refinement and
  side-chain settings, the hand check) was chosen on the 25 validation maps only. No setting, threshold or code path
  was chosen, changed or kept because of a result on a test map.
- The test maps are run once, with the frozen code and weights above.

### Inputs

Per map: the deposited map, its two half maps, its reported resolution and the sequences of the deposited model's
entities (RCSB), downloaded from EMDB / RCSB. A map whose files cannot be fetched counts as a failure of every arm.

### Arms

| Arm | What runs |
|---|---|
| Structor, with sequence | the Structor job's pipeline with the entry's sequences: detector, second stage, register, pruning, backbone, our refinement against the full map with side chains, copies regrouped |
| Structor, sequence-free | the same without sequences (reported beside; not one of the comparisons with ModelAngelo below) |
| ModelAngelo, sequence | `model_angelo build -v MAP -pf protein.fasta [-rf rna.fasta] [-df dna.fasta] -o OUT --device 0` |
| ModelAngelo, no sequence | `model_angelo build_no_seq -v MAP -o OUT --device 0` |
| ModelAngelo, sequence, refined | ModelAngelo's sequence model through our refinement (the same refinement, side-chain and B-factor steps as Structor's output) |
| ModelAngelo, no sequence, refined | the same for the sequence-free model |

Our full-map refinement is part of Structor's pipeline, so the raw ModelAngelo rows compare the two programs as
each user would run them, and the refined ModelAngelo rows are the like-for-like comparison of the building alone.

### Metrics

Every model is moved into the deposited model's frame and its residues are matched one-to-one to deposited C-alphas
within 3 Å (most pairs, then least total distance). Bands: local resolution at the deposited C-alpha (< 3, 3-3.5,
3.5-4, 4-5, > 5 Å; the map's reported resolution where no local value exists), and map resolution bins (< 3, 3-3.5,
3.5-4.5 Å). Band metrics are pooled sums over maps.

- **Sequence coverage (headline): `seq_cov_any`** = deposited residues matched by a model residue with the right
  entity and residue number, any copy / deposited residues with a sequence label. Beside it the strict `seq_cov`,
  which also requires the right copy (chain). Also the accuracies `seq_acc_any` / `seq_acc` (the same over matched
  residues).
- **Recall** `rec_3` = deposited residues matched within 3 Å / deposited residues; **chained** = deposited residues
  in runs of at least 3 residues joined by right links / deposited residues.
- **Precision** `prec_3` = model residues matched within 3 Å / model residues, each model residue binned by the local
  resolution of its nearest deposited C-alpha.
- **Q-score per band**: the mean Q-score of each arm's own built residues that lie within 3 Å of a deposited C-alpha,
  in that C-alpha's band (each arm averages its own residues, so the arms' residue sets differ).
- C-alpha lDDT (inclusion radius 15 Å, thresholds 0.5 / 1 / 2 / 4 Å; a residue the model lacks scores 0) and the share
  of deposited C-alphas within 1 Å, per band.
- Per map: CC_mask (in the arm's own molecular mask, and in the union of every arm's mask), mean Q; geometry by
  `phenix.molprobity` (MolProbity score, clashscore, Ramachandran outliers / favoured, rotamer outliers, Rama-Z) as the
  mean over the maps where the arm has a scored model, with that count.
- Intervals: 95 % percentile bootstrap over maps (2,000 draws, seed 0), per arm and for each paired difference
  (Structor with sequence vs each ModelAngelo arm with sequence; sequence-free vs sequence-free).

### Failures count as zero

Every test map stays in every arm's denominators. An arm with no model on a map (a crash, no output, an empty model,
a run that did not finish) scores 0 there: nothing right, nothing predicted, every deposited residue counted, CC_mask
and mean Q 0. Known before the run from the harness check: on EMD-80335 ModelAngelo's sequence mode ended with exit
code 0 but its pruning removed every residue (an empty model); it is counted as 0 in the ModelAngelo sequence arms
and the map is kept in every summary.

## The released builder against the development arm on validation maps

The settings were chosen with the development implementation of the builder (an evaluation harness around the same
networks); the released `celeris` package was checked against it on 6 of the 25 validation maps before the test run.
Sequence coverage in any copy and recall within 3 Å agree within 0.004 on every map (mean any-copy coverage 0.932
released, 0.933 development). Strict coverage (right copy as well) is lower for the release: mean 0.797 against
0.808 (EMD-18397 0.949 / 0.958, EMD-36569 0.714 / 0.758, EMD-42797 0.868 / 0.885; equal on the other three maps). The
copy regrouping is not the cause: the development regrouping applied to the released models changes none of their
scores. The two implementations write slightly different models (1 - 3 residues apart per map) whose chains start
from different groupings, and the regrouping keeps a fragment of fewer than 30 residues in the chain it was written
in; on EMD-18397, a monomer, a 14-residue fragment that the register assigned to a second copy stays a chain of its
own. The released builder is the one tested; nothing was tuned to close this gap.

## Results

The single run used the frozen commit `f53a36c6962ba3b386356d1d0c49d34ca15df379` (code, weights and settings as in
"Frozen code and weights"; the builder was not changed after the first test result). Every value of this section, per
band, per map and per arm, is in the data file `records/data/structor-sealed-test-2026-12-11.json`. All 40 maps are in
every arm's denominators. Structor produced a model on all 40 maps in both modes. ModelAngelo produced a model on all
40 maps without sequence; in sequence mode its model of EMD-80335 is empty and scores 0 there in both of its sequence
arms (protocol, "Failures count as zero"). Geometry was scored by phenix.molprobity (Phenix 1.21.2); after the chain
identifiers of EMD-67098's models were shortened it read every model (run notes).

### Summary

- **Sequence coverage, any copy (headline).** Over all deposited residues, Structor with sequence covered 0.661
  [0.509, 0.794] and ModelAngelo with sequence 0.661 [0.518, 0.788]; paired difference -0.000 [-0.020, +0.018].
  Below 3 Å local resolution Structor covered 0.942 against 0.928 (+0.014 [+0.006, +0.027]); at 3-3.5 Å 0.660 against
  0.628 (+0.032 [-0.001, +0.062]). At 3.5 Å and coarser ModelAngelo covered more: 0.292 against 0.325 (-0.033 [-0.070,
  +0.008]), with 0.057 against 0.080 above 5 Å (-0.023 [-0.038, -0.002]).
- **Strict sequence coverage (right copy).** 0.594 [0.442, 0.728] for Structor and 0.582 [0.437, 0.718] for
  ModelAngelo; difference +0.012 [-0.026, +0.058].
- **Trace.** With sequence, Structor placed a C-alpha within 3 Å of 0.810 of the deposited residues against 0.677 for
  ModelAngelo (+0.133 [+0.084, +0.190]), and C-alpha lDDT was 0.682 against 0.599 (+0.083 [+0.049, +0.121]); the
  difference grows with local resolution, from +0.032 in recall below 3 Å to +0.301 at 4-5 Å. ModelAngelo's sequence
  mode removes residues it cannot assign: its precision within 3 Å was 0.929 against Structor's 0.597 (-0.333 [-0.503,
  -0.017]). Precision is binned by the nearest deposited C-alpha, so residues built where the deposited model has none
  count as wrong; at 3.5-5 Å Structor's precision (0.283, 0.252) equals ModelAngelo's without sequence (0.292, 0.285).
- **Without sequence.** ModelAngelo placed more of the trace: recall within 3 Å 0.897 against 0.810 (-0.086 [-0.133,
  -0.052]) and lDDT 0.792 against 0.679 (-0.112 [-0.154, -0.080]); sequence coverage in any copy 0.374 against 0.349
  (-0.026 [-0.062, +0.007]).
- **Map fit and geometry.** CC_mask was 0.791 [0.770, 0.810] for Structor, 0.628 [0.579, 0.670] for ModelAngelo's
  sequence model as written and 0.776 [0.725, 0.810] for the same model through Celeris' refinement (Structor minus the
  refined model +0.015 [-0.006, +0.049]). Mean Q was 0.502, 0.451 and 0.465. MolProbity scores were 1.69, 3.54 and
  1.19 (clashscore 5.1, 74.3 and 3.6; Ramachandran outliers 1.73 %, 3.11 % and 0.12 %; rotamer outliers 1.53 %, 10.8 %
  and 0.94 %; Rama-Z -0.16, -3.91 and +1.07); the refined ModelAngelo model had the better geometry.

### Reading the tables

- Q per band averages each arm's own built residues within 3 Å of a deposited C-alpha, in that C-alpha's band, so the
  arms' residue sets differ.
- Precision is binned by the local resolution of each model residue's nearest deposited C-alpha; a residue built
  where the deposited model has none counts as wrong.
- The refined ModelAngelo rows (ModelAngelo's model through Celeris' refinement, side-chain and B-factor steps) are
  the like-for-like comparison for map fit and geometry; the raw rows compare the two programs as each user runs them.
- Intervals are 95 % percentile bootstrap intervals over maps (2,000 draws, seed 0), per arm and for each paired
  difference. CC_mask in the union of masks is not given for the sequence-free Structor arm (its models were not part of the union).

### Per local-resolution band

Pooled over the 40 maps; value [95 % interval]. The last row gives the denominator of the Structor sequence arm (deposited residues; matched residues for the
accuracies, model residues for precision).

**Sequence coverage, any copy (headline)** (`seq_cov_any`)

| Arm | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor, sequence | 0.942 [0.904, 0.961] | 0.660 [0.518, 0.767] | 0.500 [0.233, 0.704] | 0.216 [0.055, 0.382] | 0.057 [0.002, 0.262] | 0.292 [0.117, 0.521] | 0.661 [0.509, 0.794] |
| ModelAngelo, sequence | 0.928 [0.882, 0.952] | 0.628 [0.488, 0.746] | 0.525 [0.264, 0.714] | 0.270 [0.076, 0.440] | 0.080 [0.007, 0.297] | 0.325 [0.149, 0.532] | 0.661 [0.518, 0.788] |
| ModelAngelo, sequence, refined | 0.928 [0.883, 0.953] | 0.629 [0.490, 0.747] | 0.525 [0.265, 0.714] | 0.270 [0.076, 0.441] | 0.081 [0.007, 0.300] | 0.325 [0.149, 0.535] | 0.661 [0.518, 0.789] |
| Structor, sequence-free | 0.658 [0.497, 0.762] | 0.159 [0.069, 0.262] | 0.038 [0.011, 0.093] | 0.019 [0.004, 0.043] | 0.012 [0.000, 0.064] | 0.025 [0.007, 0.063] | 0.349 [0.207, 0.499] |
| ModelAngelo, no sequence | 0.682 [0.553, 0.766] | 0.202 [0.107, 0.308] | 0.077 [0.024, 0.123] | 0.028 [0.008, 0.058] | 0.012 [0.000, 0.064] | 0.044 [0.012, 0.089] | 0.374 [0.238, 0.516] |
| ModelAngelo, no sequence, refined | 0.683 [0.554, 0.767] | 0.202 [0.107, 0.307] | 0.077 [0.024, 0.125] | 0.029 [0.008, 0.058] | 0.011 [0.000, 0.061] | 0.045 [0.012, 0.089] | 0.375 [0.239, 0.517] |
| n (Structor, sequence) | 32378 | 10727 | 10535 | 7049 | 7056 | 24640 | 67745 |

**Sequence coverage, right copy (strict)** (`seq_cov`)

| Arm | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor, sequence | 0.879 [0.828, 0.913] | 0.548 [0.405, 0.678] | 0.422 [0.175, 0.630] | 0.158 [0.040, 0.331] | 0.048 [0.002, 0.244] | 0.239 [0.080, 0.463] | 0.594 [0.442, 0.728] |
| ModelAngelo, sequence | 0.851 [0.751, 0.914] | 0.480 [0.360, 0.604] | 0.450 [0.185, 0.643] | 0.220 [0.050, 0.374] | 0.062 [0.005, 0.228] | 0.273 [0.105, 0.476] | 0.582 [0.437, 0.718] |
| ModelAngelo, sequence, refined | 0.851 [0.751, 0.915] | 0.480 [0.360, 0.606] | 0.452 [0.185, 0.646] | 0.221 [0.050, 0.375] | 0.062 [0.005, 0.229] | 0.274 [0.105, 0.479] | 0.583 [0.437, 0.719] |
| Structor, sequence-free | 0.406 [0.322, 0.483] | 0.101 [0.044, 0.169] | 0.025 [0.007, 0.053] | 0.014 [0.003, 0.025] | 0.001 [0.000, 0.008] | 0.015 [0.005, 0.031] | 0.216 [0.139, 0.302] |
| ModelAngelo, no sequence | 0.392 [0.297, 0.483] | 0.097 [0.049, 0.162] | 0.038 [0.013, 0.060] | 0.017 [0.005, 0.034] | 0.001 [0.000, 0.004] | 0.022 [0.006, 0.041] | 0.210 [0.132, 0.298] |
| ModelAngelo, no sequence, refined | 0.392 [0.298, 0.483] | 0.097 [0.048, 0.162] | 0.039 [0.013, 0.060] | 0.017 [0.005, 0.034] | 0.001 [0.000, 0.004] | 0.022 [0.006, 0.041] | 0.211 [0.132, 0.298] |
| n (Structor, sequence) | 32378 | 10727 | 10535 | 7049 | 7056 | 24640 | 67745 |

**Sequence accuracy, any copy** (`seq_acc_any`)

| Arm | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor, sequence | 0.987 [0.980, 0.990] | 0.919 [0.885, 0.947] | 0.867 [0.715, 0.920] | 0.715 [0.385, 0.867] | 0.524 [0.033, 0.799] | 0.802 [0.571, 0.898] | 0.941 [0.903, 0.966] |
| ModelAngelo, sequence | 0.990 [0.981, 0.994] | 0.963 [0.942, 0.979] | 0.954 [0.891, 0.973] | 0.925 [0.844, 0.951] | 0.929 [0.897, 0.974] | 0.945 [0.892, 0.966] | 0.977 [0.966, 0.985] |
| ModelAngelo, sequence, refined | 0.990 [0.981, 0.994] | 0.961 [0.939, 0.978] | 0.951 [0.882, 0.972] | 0.917 [0.824, 0.946] | 0.930 [0.861, 0.965] | 0.941 [0.881, 0.964] | 0.976 [0.965, 0.985] |
| Structor, sequence-free | 0.961 [0.937, 0.988] | 0.878 [0.782, 0.931] | 0.654 [0.326, 0.814] | 0.362 [0.129, 0.642] | 0.389 [0.000, 0.862] | 0.515 [0.209, 0.752] | 0.933 [0.903, 0.960] |
| ModelAngelo, no sequence | 0.949 [0.921, 0.981] | 0.933 [0.862, 0.965] | 0.778 [0.457, 0.882] | 0.575 [0.254, 0.798] | 0.421 [0.000, 0.830] | 0.689 [0.337, 0.854] | 0.933 [0.906, 0.959] |
| ModelAngelo, no sequence, refined | 0.950 [0.922, 0.981] | 0.931 [0.861, 0.963] | 0.787 [0.470, 0.887] | 0.590 [0.259, 0.812] | 0.408 [0.000, 0.815] | 0.697 [0.340, 0.859] | 0.934 [0.908, 0.960] |
| n (Structor, sequence) | 30905 | 7704 | 6079 | 2126 | 765 | 8970 | 47579 |

**Sequence accuracy, right copy** (`seq_acc`)

| Arm | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor, sequence | 0.921 [0.885, 0.949] | 0.763 [0.654, 0.858] | 0.731 [0.506, 0.831] | 0.525 [0.280, 0.795] | 0.441 [0.028, 0.741] | 0.658 [0.390, 0.810] | 0.846 [0.779, 0.894] |
| ModelAngelo, sequence | 0.908 [0.830, 0.961] | 0.736 [0.619, 0.844] | 0.818 [0.611, 0.887] | 0.752 [0.532, 0.872] | 0.716 [0.630, 0.796] | 0.795 [0.618, 0.874] | 0.861 [0.790, 0.912] |
| ModelAngelo, sequence, refined | 0.907 [0.830, 0.961] | 0.734 [0.617, 0.843] | 0.818 [0.607, 0.890] | 0.749 [0.523, 0.869] | 0.713 [0.621, 0.789] | 0.794 [0.612, 0.875] | 0.860 [0.789, 0.911] |
| Structor, sequence-free | 0.594 [0.517, 0.721] | 0.559 [0.452, 0.631] | 0.423 [0.184, 0.552] | 0.262 [0.108, 0.401] | 0.047 [0.000, 0.106] | 0.306 [0.138, 0.448] | 0.578 [0.509, 0.680] |
| ModelAngelo, no sequence | 0.545 [0.467, 0.668] | 0.447 [0.322, 0.600] | 0.390 [0.233, 0.456] | 0.342 [0.154, 0.484] | 0.030 [0.000, 0.062] | 0.335 [0.178, 0.421] | 0.524 [0.453, 0.624] |
| ModelAngelo, no sequence, refined | 0.545 [0.467, 0.668] | 0.447 [0.324, 0.599] | 0.393 [0.240, 0.459] | 0.346 [0.155, 0.488] | 0.031 [0.000, 0.063] | 0.338 [0.181, 0.424] | 0.525 [0.454, 0.625] |
| n (Structor, sequence) | 30905 | 7704 | 6079 | 2126 | 765 | 8970 | 47579 |

**Recall within 3 Å** (`rec_3`)

| Arm | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor, sequence | 0.970 [0.941, 0.983] | 0.851 [0.724, 0.917] | 0.799 [0.654, 0.892] | 0.594 [0.409, 0.721] | 0.248 [0.128, 0.466] | 0.583 [0.455, 0.746] | 0.810 [0.706, 0.899] |
| ModelAngelo, sequence | 0.938 [0.896, 0.961] | 0.654 [0.515, 0.769] | 0.551 [0.296, 0.734] | 0.293 [0.090, 0.469] | 0.087 [0.008, 0.322] | 0.344 [0.167, 0.553] | 0.677 [0.535, 0.804] |
| ModelAngelo, sequence, refined | 0.939 [0.897, 0.962] | 0.657 [0.517, 0.772] | 0.552 [0.299, 0.736] | 0.295 [0.092, 0.472] | 0.088 [0.008, 0.323] | 0.346 [0.168, 0.555] | 0.678 [0.536, 0.805] |
| Structor, sequence-free | 0.970 [0.941, 0.983] | 0.850 [0.724, 0.917] | 0.799 [0.656, 0.891] | 0.593 [0.408, 0.720] | 0.250 [0.133, 0.469] | 0.583 [0.455, 0.746] | 0.810 [0.706, 0.899] |
| ModelAngelo, no sequence | 0.991 [0.981, 0.996] | 0.948 [0.865, 0.986] | 0.932 [0.851, 0.965] | 0.840 [0.702, 0.908] | 0.389 [0.234, 0.740] | 0.750 [0.612, 0.905] | 0.897 [0.811, 0.967] |
| ModelAngelo, no sequence, refined | 0.990 [0.978, 0.995] | 0.942 [0.858, 0.980] | 0.922 [0.838, 0.958] | 0.822 [0.686, 0.890] | 0.383 [0.232, 0.724] | 0.739 [0.603, 0.891] | 0.891 [0.805, 0.962] |
| n (Structor, sequence) | 32378 | 10727 | 10535 | 7049 | 7056 | 24640 | 67745 |

**Chained recall** (`chained`)

| Arm | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor, sequence | 0.960 [0.927, 0.976] | 0.775 [0.636, 0.857] | 0.670 [0.475, 0.813] | 0.396 [0.203, 0.553] | 0.127 [0.040, 0.358] | 0.436 [0.282, 0.633] | 0.740 [0.615, 0.853] |
| ModelAngelo, sequence | 0.935 [0.892, 0.958] | 0.643 [0.504, 0.756] | 0.538 [0.283, 0.722] | 0.279 [0.082, 0.452] | 0.084 [0.007, 0.310] | 0.334 [0.158, 0.540] | 0.670 [0.528, 0.797] |
| ModelAngelo, sequence, refined | 0.937 [0.895, 0.959] | 0.647 [0.508, 0.762] | 0.540 [0.286, 0.725] | 0.284 [0.085, 0.457] | 0.084 [0.007, 0.311] | 0.336 [0.160, 0.546] | 0.672 [0.530, 0.800] |
| Structor, sequence-free | 0.960 [0.927, 0.976] | 0.778 [0.639, 0.860] | 0.672 [0.477, 0.816] | 0.394 [0.198, 0.550] | 0.126 [0.041, 0.351] | 0.436 [0.280, 0.634] | 0.741 [0.614, 0.854] |
| ModelAngelo, no sequence | 0.958 [0.924, 0.974] | 0.774 [0.637, 0.857] | 0.668 [0.484, 0.799] | 0.443 [0.265, 0.583] | 0.147 [0.075, 0.356] | 0.455 [0.311, 0.636] | 0.746 [0.625, 0.854] |
| ModelAngelo, no sequence, refined | 0.958 [0.925, 0.975] | 0.774 [0.636, 0.859] | 0.673 [0.491, 0.803] | 0.442 [0.266, 0.581] | 0.146 [0.075, 0.352] | 0.456 [0.311, 0.639] | 0.747 [0.625, 0.855] |
| n (Structor, sequence) | 32378 | 10727 | 10535 | 7049 | 7056 | 24640 | 67745 |

**Precision within 3 Å** (`prec_3`)

| Arm | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor, sequence | 0.981 [0.953, 0.994] | 0.784 [0.531, 0.971] | 0.283 [0.176, 0.951] | 0.252 [0.099, 0.933] | 0.900 [0.850, 0.936] | 0.297 [0.158, 0.938] | 0.597 [0.346, 0.974] |
| ModelAngelo, sequence | 0.991 [0.979, 0.997] | 0.947 [0.871, 0.991] | 0.751 [0.674, 0.981] | 0.701 [0.451, 0.983] | 0.982 [0.944, 1.000] | 0.751 [0.636, 0.982] | 0.929 [0.845, 0.993] |
| ModelAngelo, sequence, refined | 0.992 [0.980, 0.998] | 0.950 [0.873, 0.996] | 0.753 [0.676, 0.983] | 0.706 [0.453, 0.987] | 0.987 [0.983, 1.000] | 0.754 [0.639, 0.984] | 0.931 [0.847, 0.994] |
| Structor, sequence-free | 0.981 [0.954, 0.994] | 0.784 [0.531, 0.971] | 0.284 [0.176, 0.953] | 0.251 [0.099, 0.928] | 0.906 [0.855, 0.931] | 0.297 [0.158, 0.938] | 0.597 [0.346, 0.974] |
| ModelAngelo, no sequence | 0.939 [0.897, 0.964] | 0.725 [0.529, 0.874] | 0.292 [0.182, 0.828] | 0.285 [0.118, 0.797] | 0.748 [0.624, 0.841] | 0.318 [0.173, 0.804] | 0.572 [0.352, 0.891] |
| ModelAngelo, no sequence, refined | 0.940 [0.898, 0.964] | 0.722 [0.524, 0.870] | 0.288 [0.181, 0.814] | 0.280 [0.116, 0.778] | 0.730 [0.590, 0.827] | 0.313 [0.172, 0.786] | 0.568 [0.350, 0.886] |
| n (Structor, sequence) | 32027 | 11655 | 29685 | 16687 | 1937 | 48309 | 91991 |

**C-alpha lDDT** (`lddt`)

| Arm | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor, sequence | 0.914 [0.877, 0.935] | 0.673 [0.552, 0.752] | 0.574 [0.396, 0.712] | 0.352 [0.196, 0.477] | 0.119 [0.046, 0.304] | 0.380 [0.247, 0.559] | 0.682 [0.558, 0.792] |
| ModelAngelo, sequence | 0.891 [0.836, 0.922] | 0.511 [0.374, 0.634] | 0.418 [0.171, 0.600] | 0.202 [0.045, 0.344] | 0.060 [0.004, 0.252] | 0.254 [0.097, 0.446] | 0.599 [0.456, 0.732] |
| ModelAngelo, sequence, refined | 0.888 [0.834, 0.919] | 0.508 [0.372, 0.632] | 0.411 [0.168, 0.590] | 0.200 [0.046, 0.342] | 0.061 [0.004, 0.256] | 0.251 [0.096, 0.441] | 0.596 [0.453, 0.729] |
| Structor, sequence-free | 0.911 [0.874, 0.933] | 0.671 [0.550, 0.750] | 0.573 [0.395, 0.710] | 0.351 [0.196, 0.474] | 0.119 [0.046, 0.305] | 0.379 [0.246, 0.558] | 0.679 [0.557, 0.790] |
| ModelAngelo, no sequence | 0.953 [0.929, 0.965] | 0.818 [0.711, 0.875] | 0.763 [0.652, 0.827] | 0.609 [0.489, 0.688] | 0.238 [0.133, 0.542] | 0.569 [0.441, 0.728] | 0.792 [0.688, 0.882] |
| ModelAngelo, no sequence, refined | 0.936 [0.909, 0.952] | 0.770 [0.662, 0.832] | 0.715 [0.594, 0.788] | 0.555 [0.435, 0.638] | 0.217 [0.122, 0.485] | 0.526 [0.404, 0.682] | 0.761 [0.654, 0.854] |
| n (Structor, sequence) | 32378 | 10727 | 10535 | 7049 | 7056 | 24640 | 67745 |

**Deposited C-alphas within 1 Å** (`within_1`)

| Arm | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor, sequence | 0.919 [0.880, 0.941] | 0.593 [0.467, 0.700] | 0.470 [0.258, 0.649] | 0.229 [0.086, 0.359] | 0.064 [0.018, 0.198] | 0.284 [0.147, 0.476] | 0.637 [0.497, 0.762] |
| ModelAngelo, sequence | 0.917 [0.873, 0.942] | 0.560 [0.422, 0.685] | 0.457 [0.200, 0.658] | 0.218 [0.047, 0.372] | 0.052 [0.002, 0.212] | 0.273 [0.107, 0.474] | 0.626 [0.480, 0.759] |
| ModelAngelo, sequence, refined | 0.913 [0.867, 0.938] | 0.545 [0.407, 0.671] | 0.435 [0.181, 0.634] | 0.203 [0.038, 0.351] | 0.054 [0.001, 0.222] | 0.260 [0.097, 0.456] | 0.617 [0.470, 0.749] |
| Structor, sequence-free | 0.916 [0.876, 0.939] | 0.591 [0.465, 0.697] | 0.461 [0.248, 0.641] | 0.225 [0.093, 0.349] | 0.061 [0.015, 0.190] | 0.279 [0.144, 0.470] | 0.633 [0.492, 0.758] |
| ModelAngelo, no sequence | 0.948 [0.918, 0.964] | 0.709 [0.585, 0.810] | 0.614 [0.409, 0.770] | 0.388 [0.219, 0.522] | 0.123 [0.071, 0.297] | 0.408 [0.273, 0.592] | 0.714 [0.589, 0.828] |
| ModelAngelo, no sequence, refined | 0.922 [0.883, 0.944] | 0.615 [0.487, 0.721] | 0.517 [0.306, 0.684] | 0.303 [0.147, 0.435] | 0.094 [0.050, 0.256] | 0.335 [0.200, 0.520] | 0.660 [0.528, 0.778] |
| n (Structor, sequence) | 32378 | 10727 | 10535 | 7049 | 7056 | 24640 | 67745 |

**Q-score per band** (`q`)

| Arm | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor, sequence | 0.584 [0.566, 0.599] | 0.459 [0.441, 0.478] | 0.437 [0.393, 0.465] | 0.394 [0.368, 0.435] | 0.385 [0.357, 0.441] | 0.418 [0.379, 0.453] | 0.519 [0.486, 0.549] |
| ModelAngelo, sequence | 0.556 [0.540, 0.570] | 0.436 [0.409, 0.462] | 0.417 [0.353, 0.444] | 0.370 [0.295, 0.427] | 0.377 [0.237, 0.428] | 0.403 [0.340, 0.439] | 0.509 [0.480, 0.533] |
| ModelAngelo, sequence, refined | 0.574 [0.555, 0.590] | 0.440 [0.410, 0.468] | 0.410 [0.349, 0.436] | 0.367 [0.314, 0.419] | 0.381 [0.243, 0.429] | 0.397 [0.339, 0.431] | 0.520 [0.487, 0.549] |
| Structor, sequence-free | 0.581 [0.563, 0.595] | 0.457 [0.437, 0.479] | 0.427 [0.382, 0.456] | 0.382 [0.355, 0.422] | 0.374 [0.335, 0.439] | 0.407 [0.367, 0.444] | 0.514 [0.480, 0.546] |
| ModelAngelo, no sequence | 0.541 [0.525, 0.553] | 0.433 [0.415, 0.451] | 0.407 [0.373, 0.430] | 0.360 [0.334, 0.390] | 0.329 [0.286, 0.388] | 0.380 [0.345, 0.412] | 0.470 [0.439, 0.500] |
| ModelAngelo, no sequence, refined | 0.549 [0.524, 0.566] | 0.379 [0.346, 0.413] | 0.344 [0.282, 0.393] | 0.272 [0.224, 0.315] | 0.254 [0.190, 0.317] | 0.307 [0.252, 0.362] | 0.445 [0.398, 0.486] |

### Paired differences per band

Paired bootstrap over maps; difference [95 % interval].

**Sequence coverage, any copy (headline)** (`seq_cov_any`)

| Pair | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor − ModelAngelo, sequence | +0.014 [+0.006, +0.027] | +0.032 [-0.001, +0.062] | -0.025 [-0.090, +0.015] | -0.054 [-0.122, +0.017] | -0.023 [-0.038, -0.002] | -0.033 [-0.070, +0.008] | -0.000 [-0.020, +0.018] |
| Structor − ModelAngelo refined, sequence | +0.013 [+0.005, +0.026] | +0.031 [-0.004, +0.063] | -0.025 [-0.092, +0.015] | -0.054 [-0.121, +0.015] | -0.024 [-0.041, -0.003] | -0.033 [-0.071, +0.007] | -0.001 [-0.020, +0.017] |
| Structor − ModelAngelo, no sequence | -0.025 [-0.097, +0.030] | -0.043 [-0.111, +0.029] | -0.039 [-0.071, +0.000] | -0.009 [-0.028, +0.004] | -0.000 [-0.001, +0.001] | -0.019 [-0.049, +0.001] | -0.026 [-0.062, +0.007] |
| Structor − ModelAngelo refined, no sequence | -0.025 [-0.098, +0.030] | -0.043 [-0.112, +0.029] | -0.040 [-0.071, -0.001] | -0.009 [-0.029, +0.004] | +0.000 [-0.001, +0.003] | -0.019 [-0.049, +0.001] | -0.026 [-0.062, +0.006] |
| Structor sequence − sequence-free | +0.284 [+0.187, +0.423] | +0.501 [+0.394, +0.580] | +0.463 [+0.213, +0.666] | +0.196 [+0.047, +0.354] | +0.045 [+0.002, +0.198] | +0.267 [+0.108, +0.482] | +0.312 [+0.226, +0.420] |

**Sequence coverage, right copy (strict)** (`seq_cov`)

| Pair | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor − ModelAngelo, sequence | +0.028 [-0.015, +0.093] | +0.068 [-0.023, +0.177] | -0.028 [-0.119, +0.043] | -0.061 [-0.156, +0.023] | -0.014 [-0.026, +0.016] | -0.034 [-0.083, +0.025] | +0.012 [-0.026, +0.058] |
| Structor − ModelAngelo refined, sequence | +0.028 [-0.015, +0.092] | +0.068 [-0.023, +0.176] | -0.030 [-0.121, +0.042] | -0.062 [-0.157, +0.022] | -0.014 [-0.026, +0.014] | -0.035 [-0.085, +0.024] | +0.011 [-0.027, +0.057] |
| Structor − ModelAngelo, no sequence | +0.015 [-0.029, +0.067] | +0.004 [-0.035, +0.054] | -0.014 [-0.026, +0.002] | -0.003 [-0.015, +0.005] | +0.001 [-0.001, +0.004] | -0.007 [-0.018, +0.002] | +0.005 [-0.018, +0.033] |
| Structor − ModelAngelo refined, no sequence | +0.015 [-0.029, +0.067] | +0.004 [-0.035, +0.054] | -0.014 [-0.026, +0.002] | -0.003 [-0.015, +0.005] | +0.001 [-0.001, +0.004] | -0.007 [-0.018, +0.002] | +0.005 [-0.018, +0.032] |
| Structor sequence − sequence-free | +0.472 [+0.408, +0.530] | +0.447 [+0.349, +0.542] | +0.397 [+0.164, +0.604] | +0.144 [+0.036, +0.312] | +0.046 [+0.002, +0.236] | +0.225 [+0.074, +0.441] | +0.378 [+0.282, +0.469] |

**Sequence accuracy, any copy** (`seq_acc_any`)

| Pair | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor − ModelAngelo, sequence | -0.003 [-0.009, +0.004] | -0.044 [-0.066, -0.027] | -0.086 [-0.193, -0.048] | -0.210 [-0.466, -0.075] | -0.405 [-0.927, -0.132] | -0.143 [-0.336, -0.062] | -0.036 [-0.068, -0.016] |
| Structor − ModelAngelo refined, sequence | -0.003 [-0.009, +0.004] | -0.042 [-0.064, -0.025] | -0.084 [-0.185, -0.047] | -0.202 [-0.450, -0.070] | -0.406 [-0.921, -0.137] | -0.139 [-0.327, -0.060] | -0.035 [-0.067, -0.015] |
| Structor − ModelAngelo, no sequence | +0.012 [-0.001, +0.019] | -0.055 [-0.118, -0.003] | -0.125 [-0.328, +0.047] | -0.212 [-0.384, +0.028] | -0.033 [-0.170, +0.119] | -0.174 [-0.362, +0.004] | +0.001 [-0.019, +0.014] |
| Structor − ModelAngelo refined, no sequence | +0.011 [-0.001, +0.018] | -0.053 [-0.118, -0.000] | -0.133 [-0.338, +0.030] | -0.228 [-0.406, +0.023] | -0.019 [-0.162, +0.143] | -0.181 [-0.371, -0.002] | -0.000 [-0.021, +0.013] |
| Structor sequence − sequence-free | +0.026 [-0.004, +0.050] | +0.041 [-0.002, +0.111] | +0.214 [+0.055, +0.435] | +0.353 [+0.035, +0.524] | +0.136 [-0.091, +0.435] | +0.287 [+0.058, +0.508] | +0.007 [-0.029, +0.035] |

**Sequence accuracy, right copy** (`seq_acc`)

| Pair | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor − ModelAngelo, sequence | +0.013 [-0.029, +0.076] | +0.027 [-0.132, +0.203] | -0.087 [-0.243, +0.020] | -0.227 [-0.383, -0.034] | -0.275 [-0.766, +0.031] | -0.137 [-0.311, -0.014] | -0.015 [-0.068, +0.046] |
| Structor − ModelAngelo refined, sequence | +0.013 [-0.029, +0.076] | +0.029 [-0.129, +0.204] | -0.087 [-0.244, +0.020] | -0.224 [-0.379, -0.028] | -0.273 [-0.757, +0.029] | -0.136 [-0.310, -0.011] | -0.014 [-0.067, +0.047] |
| Structor − ModelAngelo, no sequence | +0.049 [-0.009, +0.145] | +0.112 [-0.035, +0.240] | +0.034 [-0.089, +0.122] | -0.080 [-0.197, +0.026] | +0.017 [-0.035, +0.050] | -0.028 [-0.105, +0.047] | +0.053 [-0.001, +0.137] |
| Structor − ModelAngelo refined, no sequence | +0.049 [-0.010, +0.145] | +0.112 [-0.035, +0.239] | +0.030 [-0.094, +0.119] | -0.084 [-0.210, +0.022] | +0.017 [-0.035, +0.049] | -0.032 [-0.110, +0.044] | +0.053 [-0.002, +0.137] |
| Structor sequence − sequence-free | +0.327 [+0.200, +0.408] | +0.204 [+0.092, +0.324] | +0.308 [+0.169, +0.437] | +0.263 [+0.096, +0.478] | +0.393 [+0.028, +0.650] | +0.351 [+0.193, +0.465] | +0.268 [+0.139, +0.355] |

**Recall within 3 Å** (`rec_3`)

| Pair | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor − ModelAngelo, sequence | +0.032 [+0.019, +0.056] | +0.197 [+0.126, +0.277] | +0.248 [+0.146, +0.394] | +0.301 [+0.210, +0.409] | +0.162 [+0.075, +0.279] | +0.238 [+0.164, +0.340] | +0.133 [+0.084, +0.190] |
| Structor − ModelAngelo refined, sequence | +0.032 [+0.018, +0.055] | +0.194 [+0.124, +0.275] | +0.246 [+0.144, +0.392] | +0.299 [+0.207, +0.407] | +0.161 [+0.073, +0.278] | +0.237 [+0.162, +0.339] | +0.132 [+0.083, +0.189] |
| Structor − ModelAngelo, no sequence | -0.021 [-0.040, -0.011] | -0.098 [-0.144, -0.067] | -0.133 [-0.222, -0.062] | -0.247 [-0.373, -0.159] | -0.139 [-0.388, -0.024] | -0.167 [-0.287, -0.087] | -0.086 [-0.133, -0.052] |
| Structor − ModelAngelo refined, no sequence | -0.019 [-0.037, -0.011] | -0.091 [-0.136, -0.061] | -0.123 [-0.204, -0.058] | -0.229 [-0.348, -0.147] | -0.133 [-0.371, -0.020] | -0.156 [-0.270, -0.081] | -0.081 [-0.124, -0.049] |
| Structor sequence − sequence-free | +0.000 [-0.000, +0.001] | +0.001 [-0.002, +0.003] | -0.001 [-0.005, +0.002] | +0.001 [-0.003, +0.005] | -0.002 [-0.006, +0.000] | -0.000 [-0.002, +0.001] | +0.000 [-0.000, +0.001] |

**Chained recall** (`chained`)

| Pair | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor − ModelAngelo, sequence | +0.025 [+0.014, +0.044] | +0.132 [+0.073, +0.192] | +0.132 [+0.074, +0.213] | +0.117 [+0.075, +0.169] | +0.043 [+0.026, +0.063] | +0.102 [+0.067, +0.148] | +0.070 [+0.044, +0.102] |
| Structor − ModelAngelo refined, sequence | +0.024 [+0.013, +0.042] | +0.128 [+0.067, +0.189] | +0.130 [+0.070, +0.212] | +0.112 [+0.070, +0.164] | +0.043 [+0.026, +0.063] | +0.100 [+0.065, +0.146] | +0.068 [+0.042, +0.100] |
| Structor − ModelAngelo, no sequence | +0.003 [-0.001, +0.007] | +0.004 [-0.011, +0.018] | +0.004 [-0.041, +0.034] | -0.050 [-0.079, -0.027] | -0.021 [-0.055, -0.000] | -0.018 [-0.046, +0.006] | -0.005 [-0.016, +0.005] |
| Structor − ModelAngelo refined, no sequence | +0.002 [-0.002, +0.006] | +0.004 [-0.013, +0.019] | -0.001 [-0.044, +0.028] | -0.048 [-0.077, -0.025] | -0.020 [-0.056, +0.003] | -0.020 [-0.047, +0.003] | -0.006 [-0.017, +0.004] |
| Structor sequence − sequence-free | +0.000 [-0.001, +0.001] | -0.003 [-0.007, +0.001] | -0.002 [-0.007, +0.005] | +0.003 [-0.002, +0.009] | +0.001 [-0.004, +0.006] | +0.000 [-0.002, +0.003] | -0.000 [-0.002, +0.001] |

**Precision within 3 Å** (`prec_3`)

| Pair | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor − ModelAngelo, sequence | -0.010 [-0.026, -0.003] | -0.162 [-0.350, -0.012] | -0.468 [-0.531, -0.026] | -0.449 [-0.493, -0.044] | -0.082 [-0.140, -0.040] | -0.454 [-0.510, -0.039] | -0.333 [-0.503, -0.017] |
| Structor − ModelAngelo refined, sequence | -0.011 [-0.027, -0.003] | -0.166 [-0.354, -0.016] | -0.470 [-0.533, -0.028] | -0.454 [-0.498, -0.048] | -0.087 [-0.150, -0.048] | -0.457 [-0.512, -0.042] | -0.334 [-0.505, -0.019] |
| Structor − ModelAngelo, no sequence | +0.042 [+0.026, +0.067] | +0.059 [-0.004, +0.163] | -0.008 [-0.026, +0.198] | -0.035 [-0.057, +0.230] | +0.157 [+0.075, +0.278] | -0.021 [-0.043, +0.202] | +0.025 [-0.010, +0.152] |
| Structor − ModelAngelo refined, no sequence | +0.041 [+0.026, +0.064] | +0.063 [-0.002, +0.170] | -0.004 [-0.022, +0.208] | -0.029 [-0.050, +0.247] | +0.176 [+0.086, +0.313] | -0.016 [-0.038, +0.214] | +0.029 [-0.008, +0.158] |
| Structor sequence − sequence-free | +0.000 [-0.000, +0.001] | +0.000 [-0.003, +0.002] | -0.001 [-0.002, +0.002] | +0.001 [-0.003, +0.006] | -0.005 [-0.014, +0.009] | -0.000 [-0.002, +0.002] | +0.000 [-0.000, +0.000] |

**C-alpha lDDT** (`lddt`)

| Pair | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor − ModelAngelo, sequence | +0.023 [+0.008, +0.046] | +0.161 [+0.089, +0.234] | +0.157 [+0.091, +0.240] | +0.151 [+0.104, +0.202] | +0.059 [+0.025, +0.101] | +0.127 [+0.088, +0.178] | +0.083 [+0.049, +0.121] |
| Structor − ModelAngelo refined, sequence | +0.026 [+0.012, +0.049] | +0.164 [+0.093, +0.239] | +0.163 [+0.095, +0.242] | +0.152 [+0.105, +0.202] | +0.058 [+0.023, +0.101] | +0.130 [+0.091, +0.179] | +0.086 [+0.052, +0.124] |
| Structor − ModelAngelo, no sequence | -0.042 [-0.059, -0.030] | -0.147 [-0.179, -0.120] | -0.191 [-0.288, -0.113] | -0.259 [-0.339, -0.195] | -0.120 [-0.290, -0.050] | -0.190 [-0.289, -0.125] | -0.112 [-0.154, -0.080] |
| Structor − ModelAngelo refined, no sequence | -0.025 [-0.037, -0.018] | -0.099 [-0.123, -0.077] | -0.142 [-0.226, -0.074] | -0.204 [-0.273, -0.151] | -0.098 [-0.226, -0.038] | -0.147 [-0.229, -0.093] | -0.081 [-0.115, -0.055] |
| Structor sequence − sequence-free | +0.003 [+0.002, +0.004] | +0.002 [-0.000, +0.004] | +0.002 [-0.001, +0.004] | +0.001 [-0.002, +0.005] | +0.000 [-0.001, +0.001] | +0.001 [-0.000, +0.002] | +0.002 [+0.002, +0.003] |

**Deposited C-alphas within 1 Å** (`within_1`)

| Pair | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor − ModelAngelo, sequence | +0.002 [-0.005, +0.013] | +0.033 [-0.008, +0.075] | +0.013 [-0.044, +0.082] | +0.010 [-0.034, +0.061] | +0.012 [-0.017, +0.031] | +0.012 [-0.020, +0.052] | +0.011 [-0.005, +0.029] |
| Structor − ModelAngelo refined, sequence | +0.007 [-0.000, +0.018] | +0.048 [+0.009, +0.088] | +0.034 [-0.028, +0.103] | +0.026 [-0.013, +0.071] | +0.010 [-0.026, +0.031] | +0.025 [-0.010, +0.063] | +0.020 [+0.003, +0.039] |
| Structor − ModelAngelo, no sequence | -0.032 [-0.046, -0.022] | -0.117 [-0.146, -0.096] | -0.152 [-0.217, -0.114] | -0.163 [-0.203, -0.108] | -0.062 [-0.112, -0.040] | -0.129 [-0.161, -0.106] | -0.081 [-0.103, -0.059] |
| Structor − ModelAngelo refined, no sequence | -0.006 [-0.011, -0.001] | -0.024 [-0.043, +0.001] | -0.056 [-0.097, -0.032] | -0.077 [-0.101, -0.048] | -0.033 [-0.065, -0.020] | -0.056 [-0.074, -0.041] | -0.027 [-0.039, -0.015] |
| Structor sequence − sequence-free | +0.003 [+0.001, +0.006] | +0.002 [-0.005, +0.010] | +0.008 [+0.003, +0.015] | +0.003 [-0.008, +0.012] | +0.003 [+0.001, +0.007] | +0.005 [+0.001, +0.008] | +0.004 [+0.001, +0.006] |

**Q-score per band** (`q`)

| Pair | < 3 Å | 3-3.5 Å | 3.5-4 Å | 4-5 Å | > 5 Å | ≥ 3.5 Å | all |
|---|---|---|---|---|---|---|---|
| Structor − ModelAngelo, sequence | +0.028 [+0.021, +0.034] | +0.023 [+0.013, +0.034] | +0.020 [+0.010, +0.047] | +0.024 [+0.001, +0.080] | +0.008 [-0.021, +0.129] | +0.015 [+0.003, +0.046] | +0.010 [-0.002, +0.020] |
| Structor − ModelAngelo refined, sequence | +0.011 [+0.005, +0.015] | +0.019 [+0.005, +0.034] | +0.028 [+0.015, +0.052] | +0.028 [+0.003, +0.060] | +0.004 [-0.021, +0.123] | +0.021 [+0.006, +0.048] | -0.001 [-0.015, +0.010] |
| Structor − ModelAngelo, no sequence | +0.040 [+0.035, +0.046] | +0.024 [+0.016, +0.033] | +0.020 [+0.001, +0.030] | +0.021 [+0.000, +0.044] | +0.044 [-0.002, +0.081] | +0.027 [+0.007, +0.044] | +0.044 [+0.035, +0.052] |
| Structor − ModelAngelo refined, no sequence | +0.033 [+0.026, +0.042] | +0.078 [+0.061, +0.100] | +0.082 [+0.060, +0.107] | +0.109 [+0.082, +0.144] | +0.120 [+0.074, +0.176] | +0.100 [+0.074, +0.127] | +0.070 [+0.053, +0.089] |
| Structor sequence − sequence-free | +0.003 [+0.002, +0.005] | +0.002 [-0.002, +0.006] | +0.010 [+0.006, +0.016] | +0.013 [+0.007, +0.024] | +0.011 [-0.001, +0.025] | +0.011 [+0.006, +0.017] | +0.005 [+0.003, +0.007] |

### Per map: map fit and geometry

Mean over maps [95 % interval] (n maps). Geometry by phenix.molprobity.

| Arm | CC_mask (own mask) | CC_mask (union of masks) | mean Q | MolProbity score | Clashscore | Rama outliers % | Rama favoured % | Rotamer outliers % | Rama-Z |
|---|---|---|---|---|---|---|---|---|---|
| Structor, sequence | 0.791 [0.770, 0.810] (40) | 0.720 [0.677, 0.755] (40) | 0.502 [0.474, 0.530] (40) | 1.687 [1.502, 1.872] (40) | 5.144 [4.082, 6.227] (40) | 1.730 [1.123, 2.448] (40) | 92.143 [89.775, 94.374] (40) | 1.529 [1.097, 2.027] (40) | -0.158 [-0.613, 0.277] (40) |
| ModelAngelo, sequence | 0.628 [0.579, 0.669] (40) | 0.465 [0.407, 0.519] (40) | 0.451 [0.414, 0.485] (40) | 3.541 [3.433, 3.650] (39) | 74.272 [64.649, 85.639] (39) | 3.108 [2.515, 3.807] (39) | 91.252 [89.915, 92.408] (39) | 10.844 [9.440, 12.245] (39) | -3.913 [-4.262, -3.562] (39) |
| ModelAngelo, sequence, refined | 0.776 [0.725, 0.810] (40) | 0.631 [0.559, 0.699] (40) | 0.465 [0.425, 0.503] (40) | 1.193 [1.109, 1.282] (39) | 3.578 [2.918, 4.334] (39) | 0.118 [0.073, 0.169] (39) | 98.393 [98.098, 98.674] (39) | 0.937 [0.752, 1.133] (39) | 1.072 [0.847, 1.287] (39) |
| Structor, sequence-free | 0.790 [0.770, 0.807] (40) | - | 0.493 [0.464, 0.522] (40) | 1.756 [1.551, 1.961] (40) | 5.375 [4.129, 6.686] (40) | 2.211 [1.494, 2.997] (40) | 92.262 [89.844, 94.489] (40) | 2.096 [1.650, 2.557] (40) | 0.099 [-0.275, 0.460] (40) |
| ModelAngelo, no sequence | 0.514 [0.480, 0.548] (40) | 0.516 [0.484, 0.547] (40) | 0.440 [0.415, 0.464] (40) | 4.253 [4.071, 4.432] (40) | 202.280 [164.874, 240.549] (40) | 12.284 [9.082, 16.079] (40) | 78.096 [72.928, 82.529] (40) | 15.379 [13.060, 17.866] (40) | -4.866 [-5.349, -4.404] (40) |
| ModelAngelo, no sequence, refined | 0.783 [0.758, 0.805] (40) | 0.762 [0.729, 0.788] (40) | 0.399 [0.357, 0.439] (40) | 2.106 [1.853, 2.358] (40) | 11.178 [8.582, 13.918] (40) | 1.163 [0.725, 1.657] (40) | 93.193 [90.879, 95.314] (40) | 3.962 [2.859, 5.233] (40) | -0.570 [-1.154, -0.032] (40) |

| Pair | CC_mask (own mask) | CC_mask (union of masks) | mean Q | MolProbity score | Clashscore | Rama outliers % | Rama favoured % | Rotamer outliers % | Rama-Z |
|---|---|---|---|---|---|---|---|---|---|
| Structor − ModelAngelo, sequence | +0.163 [+0.130, +0.203] (40) | +0.255 [+0.215, +0.294] (40) | +0.051 [+0.035, +0.077] (40) | -1.865 [-1.994, -1.728] (39) | -69.171 [-80.354, -59.679] (39) | -1.334 [-2.141, -0.516] (39) | +1.230 [-1.096, +3.232] (39) | -9.276 [-10.581, -8.019] (39) | +3.845 [+3.455, +4.227] (39) |
| Structor − ModelAngelo refined, sequence | +0.015 [-0.006, +0.049] (40) | +0.088 [+0.034, +0.142] (40) | +0.037 [+0.020, +0.063] (40) | +0.483 [+0.347, +0.622] (39) | +1.523 [+0.784, +2.292] (39) | +1.657 [+1.042, +2.383] (39) | -5.911 [-8.281, -3.829] (39) | +0.630 [+0.243, +1.080] (39) | -1.140 [-1.559, -0.737] (39) |
| Structor − ModelAngelo, no sequence | +0.276 [+0.245, +0.307] (40) | - | +0.053 [+0.042, +0.065] (40) | -2.497 [-2.598, -2.391] (40) | -196.905 [-234.036, -160.589] (40) | -10.073 [-13.390, -7.234] (40) | +14.165 [+10.845, +17.965] (40) | -13.283 [-15.465, -11.240] (40) | +4.965 [+4.610, +5.311] (40) |
| Structor − ModelAngelo refined, no sequence | +0.006 [-0.002, +0.016] (40) | - | +0.094 [+0.078, +0.113] (40) | -0.350 [-0.485, -0.222] (40) | -5.803 [-7.526, -4.278] (40) | +1.048 [+0.408, +1.760] (40) | -0.931 [-2.776, +0.844] (40) | -1.866 [-2.985, -0.948] (40) | +0.669 [+0.259, +1.101] (40) |
| Structor sequence − sequence-free | +0.001 [-0.001, +0.004] (40) | - | +0.009 [+0.005, +0.012] (40) | -0.069 [-0.140, -0.004] (40) | -0.230 [-0.733, +0.197] (40) | -0.480 [-0.857, -0.191] (40) | -0.118 [-0.341, +0.080] (40) | -0.567 [-1.109, -0.079] (40) | -0.257 [-0.464, -0.050] (40) |

### Per map-resolution bin (8 maps each)

**CC_mask (own mask)** (`cc_mask`)

| Arm | 2.0-2.5 Å | 2.5-3.0 Å | 3.0-3.5 Å | 3.5-4.0 Å | 4.0-4.5 Å |
|---|---|---|---|---|---|
| Structor, sequence | 0.831 [0.797, 0.862] (8) | 0.840 [0.826, 0.853] (8) | 0.746 [0.678, 0.792] (8) | 0.779 [0.749, 0.811] (8) | 0.758 [0.711, 0.794] (8) |
| ModelAngelo, sequence | 0.643 [0.525, 0.745] (8) | 0.664 [0.589, 0.728] (8) | 0.518 [0.334, 0.652] (8) | 0.641 [0.565, 0.707] (8) | 0.674 [0.646, 0.702] (8) |
| ModelAngelo, sequence, refined | 0.836 [0.800, 0.867] (8) | 0.844 [0.831, 0.856] (8) | 0.681 [0.456, 0.799] (8) | 0.781 [0.742, 0.823] (8) | 0.740 [0.704, 0.777] (8) |
| Structor, sequence-free | 0.824 [0.785, 0.858] (8) | 0.833 [0.820, 0.844] (8) | 0.747 [0.688, 0.789] (8) | 0.781 [0.752, 0.812] (8) | 0.763 [0.720, 0.800] (8) |
| ModelAngelo, no sequence | 0.525 [0.418, 0.622] (8) | 0.546 [0.481, 0.603] (8) | 0.413 [0.372, 0.450] (8) | 0.539 [0.466, 0.606] (8) | 0.547 [0.477, 0.622] (8) |
| ModelAngelo, no sequence, refined | 0.814 [0.766, 0.856] (8) | 0.831 [0.821, 0.841] (8) | 0.717 [0.628, 0.782] (8) | 0.795 [0.767, 0.828] (8) | 0.759 [0.717, 0.799] (8) |

**CC_mask (union of masks)** (`cc_mask_union`)

| Arm | 2.0-2.5 Å | 2.5-3.0 Å | 3.0-3.5 Å | 3.5-4.0 Å | 4.0-4.5 Å |
|---|---|---|---|---|---|
| Structor, sequence | 0.792 [0.731, 0.844] (8) | 0.781 [0.725, 0.815] (8) | 0.655 [0.522, 0.744] (8) | 0.693 [0.574, 0.773] (8) | 0.678 [0.616, 0.732] (8) |
| ModelAngelo, sequence | 0.577 [0.462, 0.679] (8) | 0.600 [0.553, 0.649] (8) | 0.400 [0.253, 0.514] (8) | 0.477 [0.384, 0.565] (8) | 0.270 [0.171, 0.364] (8) |
| ModelAngelo, sequence, refined | 0.801 [0.757, 0.840] (8) | 0.808 [0.790, 0.826] (8) | 0.560 [0.349, 0.714] (8) | 0.636 [0.524, 0.739] (8) | 0.351 [0.235, 0.452] (8) |
| Structor, sequence-free | - | - | - | - | - |
| ModelAngelo, no sequence | 0.512 [0.408, 0.607] (8) | 0.543 [0.491, 0.598] (8) | 0.424 [0.383, 0.465] (8) | 0.554 [0.500, 0.605] (8) | 0.548 [0.483, 0.621] (8) |
| ModelAngelo, no sequence, refined | 0.800 [0.749, 0.847] (8) | 0.820 [0.811, 0.828] (8) | 0.692 [0.570, 0.768] (8) | 0.782 [0.754, 0.816] (8) | 0.717 [0.644, 0.778] (8) |

**mean Q** (`q_mean`)

| Arm | 2.0-2.5 Å | 2.5-3.0 Å | 3.0-3.5 Å | 3.5-4.0 Å | 4.0-4.5 Å |
|---|---|---|---|---|---|
| Structor, sequence | 0.613 [0.588, 0.640] (8) | 0.578 [0.559, 0.597] (8) | 0.486 [0.458, 0.516] (8) | 0.447 [0.425, 0.469] (8) | 0.385 [0.356, 0.421] (8) |
| ModelAngelo, sequence | 0.565 [0.547, 0.585] (8) | 0.531 [0.510, 0.550] (8) | 0.402 [0.268, 0.485] (8) | 0.410 [0.373, 0.444] (8) | 0.345 [0.310, 0.382] (8) |
| ModelAngelo, sequence, refined | 0.597 [0.571, 0.627] (8) | 0.553 [0.534, 0.574] (8) | 0.412 [0.273, 0.497] (8) | 0.411 [0.365, 0.455] (8) | 0.352 [0.324, 0.382] (8) |
| Structor, sequence-free | 0.607 [0.584, 0.631] (8) | 0.573 [0.556, 0.590] (8) | 0.483 [0.453, 0.515] (8) | 0.438 [0.411, 0.467] (8) | 0.364 [0.341, 0.396] (8) |
| ModelAngelo, no sequence | 0.534 [0.509, 0.555] (8) | 0.508 [0.485, 0.529] (8) | 0.408 [0.384, 0.431] (8) | 0.407 [0.371, 0.440] (8) | 0.343 [0.308, 0.381] (8) |
| ModelAngelo, no sequence, refined | 0.551 [0.503, 0.586] (8) | 0.508 [0.471, 0.545] (8) | 0.332 [0.261, 0.396] (8) | 0.346 [0.296, 0.398] (8) | 0.257 [0.213, 0.316] (8) |

**MolProbity score** (`molprobity`)

| Arm | 2.0-2.5 Å | 2.5-3.0 Å | 3.0-3.5 Å | 3.5-4.0 Å | 4.0-4.5 Å |
|---|---|---|---|---|---|
| Structor, sequence | 1.064 [0.873, 1.265] (8) | 1.117 [0.957, 1.298] (8) | 1.850 [1.594, 2.114] (8) | 1.944 [1.744, 2.137] (8) | 2.461 [2.265, 2.689] (8) |
| ModelAngelo, sequence | 3.281 [3.081, 3.496] (8) | 3.244 [2.960, 3.465] (8) | 3.707 [3.516, 3.891] (7) | 3.791 [3.619, 3.962] (8) | 3.704 [3.558, 3.847] (8) |
| ModelAngelo, sequence, refined | 0.990 [0.897, 1.094] (8) | 0.991 [0.898, 1.086] (8) | 1.136 [1.050, 1.219] (7) | 1.278 [1.113, 1.451] (8) | 1.565 [1.410, 1.730] (8) |
| Structor, sequence-free | 1.093 [0.912, 1.296] (8) | 1.143 [1.000, 1.295] (8) | 1.830 [1.591, 2.082] (8) | 2.000 [1.750, 2.281] (8) | 2.715 [2.493, 2.868] (8) |
| ModelAngelo, no sequence | 3.768 [3.514, 4.047] (8) | 3.717 [3.418, 3.974] (8) | 4.572 [4.275, 4.896] (8) | 4.410 [4.140, 4.700] (8) | 4.798 [4.533, 5.010] (8) |
| ModelAngelo, no sequence, refined | 1.326 [1.088, 1.639] (8) | 1.482 [1.230, 1.745] (8) | 2.575 [2.185, 2.982] (8) | 2.308 [1.728, 2.912] (8) | 2.840 [2.496, 3.128] (8) |

### Per map

Sequence coverage in any copy, recall within 3 Å and CC_mask for the two sequence arms (raw ModelAngelo); every arm's values are in the data file.

| EMDB | PDB | Resolution (Å) | seq_cov_any Structor / ModelAngelo | rec_3 Structor / ModelAngelo | CC_mask Structor / ModelAngelo |
|---|---|---|---|---|---|
| EMD-66500 | 9X3I | 2.10 | 0.966 / 0.938 | 0.982 / 0.942 | 0.757 / 0.490 |
| EMD-73276 | 9YOS | 2.37 | 0.787 / 0.747 | 0.858 / 0.771 | 0.865 / 0.738 |
| EMD-66871 | 9XHA | 2.39 | 0.912 / 0.899 | 0.946 / 0.915 | 0.770 / 0.366 |
| EMD-53221 | 9QKT | 2.40 | 0.975 / 0.971 | 0.979 / 0.972 | 0.822 / 0.596 |
| EMD-65448 | 9VY1 | 2.40 | 0.891 / 0.878 | 0.959 / 0.895 | 0.865 / 0.811 |
| EMD-52475 | 9HXG | 2.43 | 0.978 / 0.978 | 0.991 / 0.985 | 0.866 / 0.744 |
| EMD-70246 | 9O9D | 2.44 | 0.976 / 0.968 | 0.994 / 0.987 | 0.880 / 0.767 |
| EMD-65409 | 9VXI | 2.47 | 0.989 / 0.981 | 0.991 / 0.981 | 0.824 / 0.636 |
| EMD-64056 | 9UCZ | 2.61 | 0.862 / 0.862 | 0.877 / 0.865 | 0.853 / 0.485 |
| EMD-73803 | 9Z4H | 2.64 | 0.968 / 0.958 | 0.979 / 0.962 | 0.867 / 0.642 |
| EMD-53226 | 9QLF | 2.65 | 0.734 / 0.706 | 0.823 / 0.718 | 0.837 / 0.733 |
| EMD-65611 | 9W3W | 2.67 | 0.951 / 0.956 | 0.978 / 0.973 | 0.851 / 0.615 |
| EMD-65528 | 9W1E | 2.74 | 0.973 / 0.955 | 0.988 / 0.961 | 0.850 / 0.771 |
| EMD-62170 | 9K8E | 2.84 | 0.983 / 0.999 | 0.987 / 1.000 | 0.809 / 0.585 |
| EMD-67634 | 21FY | 2.85 | 0.862 / 0.868 | 0.942 / 0.873 | 0.820 / 0.738 |
| EMD-71558 | 9PED | 2.90 | 0.917 / 0.880 | 0.976 / 0.893 | 0.835 / 0.743 |
| EMD-52983 | 9QB2 | 3.00 | 0.943 / 0.943 | 0.968 / 0.947 | 0.804 / 0.505 |
| EMD-53159 | 9QH9 | 3.00 | 0.680 / 0.616 | 0.863 / 0.638 | 0.772 / 0.659 |
| EMD-52874 | 9IHN | 3.06 | 0.821 / 0.783 | 0.914 / 0.790 | 0.807 / 0.710 |
| EMD-51668 | 9GXN | 3.14 | 0.947 / 0.858 | 0.980 / 0.951 | 0.783 / 0.542 |
| EMD-63245 | 9LOD | 3.16 | 0.758 / 0.715 | 0.898 / 0.740 | 0.787 / 0.640 |
| EMD-76216 | 11ZJ | 3.29 | 0.199 / 0.152 | 0.794 / 0.168 | 0.686 / 0.401 |
| EMD-80335 | 25RZ | 3.43 | 0.000 / 0.000 (empty model) | 0.041 / 0.000 | 0.564 / 0.000 |
| EMD-48794 | 9N0U | 3.46 | 0.580 / 0.526 | 0.805 / 0.532 | 0.763 / 0.686 |
| EMD-74502 | 9ZON | 3.50 | 0.813 / 0.843 | 0.922 / 0.864 | 0.776 / 0.652 |
| EMD-64072 | 9UDV | 3.60 | 0.866 / 0.818 | 0.918 / 0.843 | 0.794 / 0.702 |
| EMD-72368 | 9XZQ | 3.63 | 0.378 / 0.505 | 0.649 / 0.527 | 0.776 / 0.418 |
| EMD-82550 | 44EZ | 3.66 | 0.589 / 0.539 | 0.877 / 0.547 | 0.705 / 0.580 |
| EMD-64733 | 9V2M | 3.67 | 0.421 / 0.372 | 0.756 / 0.409 | 0.752 / 0.683 |
| EMD-67114 | 9XQF | 3.82 | 0.892 / 0.915 | 0.948 / 0.925 | 0.849 / 0.747 |
| EMD-76280 | 12BJ | 3.85 | 0.799 / 0.789 | 0.916 / 0.817 | 0.828 / 0.730 |
| EMD-51397 | 9GJM | 3.90 | 0.176 / 0.123 | 0.576 / 0.169 | 0.754 / 0.616 |
| EMD-67098 | 9XPH | 4.02 | 0.874 / 0.836 | 0.963 / 0.855 | 0.821 / 0.738 |
| EMD-56390 | 9TX7 | 4.10 | 0.560 / 0.841 | 0.819 / 0.857 | 0.783 / 0.682 |
| EMD-54355 | 9RX1 | 4.20 | 0.118 / 0.250 | 0.760 / 0.278 | 0.747 / 0.620 |
| EMD-65114 | 9VJI | 4.20 | 0.189 / 0.184 | 0.619 / 0.199 | 0.728 / 0.696 |
| EMD-64242 | 9UKK | 4.24 | 0.032 / 0.035 | 0.352 / 0.061 | 0.759 / 0.650 |
| EMD-71824 | 9PS6 | 4.29 | 0.098 / 0.250 | 0.594 / 0.265 | 0.790 / 0.653 |
| EMD-71771 | 9PNT | 4.30 | 0.034 / 0.030 | 0.539 / 0.034 | 0.630 / 0.639 |
| EMD-71523 | 9PD1 | 4.50 | 0.181 / 0.269 | 0.441 / 0.286 | 0.803 / 0.713 |

## Run notes

- **ModelAngelo raw rows scored again.** The harness's first scoring pass was given ModelAngelo's model folder
  instead of its parent folder, did not find the raw models and recorded the two raw ModelAngelo arms as failed on all
  40 maps. The sealed models were scored again with the right folder; no model was rebuilt or changed. This is an
  input path fix of the harness (protocol: "Only a pure input / output bug of the harness ... may be fixed").
- **Table code.** The table script stopped on an empty map set and on a CC_mask pair without finite values; both were
  fixed in the table code only (development branch commit `bdaf3df61`).
- **Empty models in the per-map means.** The table script dropped a map with an empty model from the per-map CC_mask
  and mean-Q averages instead of counting it 0, as the protocol states. Only ModelAngelo's raw sequence arm on
  EMD-80335 was affected; the script now counts an empty model as a failure (commit `f4ee4b133`), and the tables above
  are from the corrected script (n = 40 for every per-map fit value; geometry n = 39 for the two ModelAngelo sequence
  arms, which have no model on EMD-80335).
- **EMD-67098 geometry.** phenix.molprobity refused the models of EMD-67098 with three-character chain identifiers
  ("Bad sense in SHEET record"). The models of all six arms of this map were written again with one- or two-character
  chain identifiers and without helix / sheet records (coordinates unchanged); these records do not enter the geometry
  scores. All six then parsed, so geometry is reported on 40 maps.
- **EMD-80335.** ModelAngelo's sequence mode ended without error and wrote an empty model (known before the run, see
  "Failures count as zero"); both ModelAngelo sequence arms score 0 there. Structor built 0.041 of the deposited
  residues within 3 Å on this map.
- Run times are not reported for this run.

## Repeat at 1cfcef747 (the 0.4.4 code)

The manuscript cites this repeat. The 40 test maps are those of the protocol (released from 2025-06-01 on):
the 40 test maps share no 30 % sequence-identity cluster with a training entry. The whole builder was run once more on the same 40 test maps at commit
`1cfcef74755ed6aa78f756fd84a2f3601617fb1f` (the 0.4.4 code), with the weights shipped there (`structor-w2.pt`,
17,690,220 bytes, SHA-256 `ab9c84310be394ca1f6051d17f00a8c3ece16a8ed57037505cb771f1de2490df`; it differs from the
protocol's file only in the provenance text stored with the tensors, commit `eafb49ebc`). No setting was chosen on the
test maps. One NVIDIA RTX 4500 Ada of a shared GPU cluster node (LSF job 96750); the harness, metrics, bootstrap (2,000
draws, seed 0) and failure rule are those of the protocol above. ModelAngelo was not run again: its models are those of
the first run, and Celeris refined its sequence models again at this commit. Every value is in
`records/data/structor-sealed-test-044.json` (per arm, per band, per pair and per map).

| | first run | repeat at 1cfcef747 |
|---|---|---|
| sequence coverage, any copy: Structor / ModelAngelo | 0.661 / 0.661 | 0.664 / 0.661 |
| paired difference [95 % interval] | -0.000 [-0.020, +0.018] | +0.003 [-0.018, +0.021] |
| strict coverage (right copy): Structor / ModelAngelo | 0.594 / 0.582 | 0.620 / 0.582 |
| recall within 3 Å: Structor / ModelAngelo | 0.810 / 0.677 | 0.810 / 0.677 |
| precision within 3 Å: Structor / ModelAngelo | 0.597 / 0.929 | 0.597 / 0.930 |
| C-alpha lDDT: Structor / ModelAngelo | 0.682 / 0.599 | 0.683 / 0.599 |
| without sequences, recall: Structor / ModelAngelo | 0.810 / 0.897 | 0.811 / 0.897 |
| CC_mask: Structor / ModelAngelo / ModelAngelo refined | 0.791 / 0.628 / 0.776 | 0.794 / 0.628 / 0.776 |
| Structor minus refined ModelAngelo, own mask | +0.015 [-0.006, +0.049] | +0.017 [-0.004, +0.051] |
| Structor minus refined ModelAngelo, common mask | +0.088 [+0.034, +0.142] | +0.091 [+0.035, +0.145] |
| MolProbity: Structor / ModelAngelo / refined (maps) | 1.69 / 3.54 / 1.19 (40, 39, 39) | 1.60 / 3.54 / 1.14 (39, 38, 38) |
| clashscore | 5.1 / 74.3 / 3.6 | 3.2 / 75.1 / 2.3 |
| Ramachandran outliers, % | 1.73 / 3.11 / 0.12 | 1.47 / 3.10 / 0.17 |
| rotamer outliers, % | 1.53 / 10.8 / 0.94 | 1.89 / 10.8 / 1.22 |
| Rama-Z | -0.16 / -3.91 / +1.07 | -1.05 / -3.93 / +0.20 |

By local resolution, Structor covered more below 3 Å (0.943 against 0.928, +0.015 [+0.007, +0.028]) and, unlike in the
first run, also at 3-3.5 Å (0.664 against 0.629, +0.036 [+0.004, +0.062]; first run +0.032 [-0.001, +0.062]). At 3.5 Å
and coarser no difference was detected (0.296 against 0.325, -0.029 [-0.069, +0.013]); above 5 Å Structor covered less
(0.057 against 0.080, -0.024 [-0.038, -0.004]).

Notes of the repeat:

- **Empty model of EMD-80335.** ModelAngelo's sequence model of EMD-80335 has no atoms, as in the first run. The table
  script of this harness counted it as a built model without CC_mask or Q (n 39). By the protocol ("Failures count as
  zero") it scores 0: the per-map entry and the CC_mask / mean Q / common-mask statistics of ModelAngelo's sequence arm
  and of the pair Structor minus ModelAngelo were recomputed with the table script's own bootstrap (same seed and
  draws); ModelAngelo's CC_mask is then 0.628 over 40 maps, as in the first run. The band counts were not affected.
- **Geometry on 38-40 maps.** phenix.molprobity returned no score for EMD-67098's models of Structor with and without
  the sequences and of ModelAngelo's refined sequence model ("Bad sense in SHEET record", "strands with different chain
  IDs"), nor for ModelAngelo's raw sequence model there (exit 0, no summary), and none for ModelAngelo's empty model of
  EMD-80335. The first run's rewrite of the EMD-67098 models (shorter chain identifiers, no helix / sheet records) was
  not repeated, so the geometry means are over 39 maps (Structor's two arms), 38 (ModelAngelo's two sequence arms) and
  40 (ModelAngelo without the sequences). Scoring the rewritten EMD-67098 models would restore 40 / 39.
- Run times are not reported for this run.

## Rerun at 2f49dd1b7 (the 0.4.4 release code)

The manuscript cites this rerun; it replaces the repeat at 1cfcef747 above as the 0.4.4 result. Commit
`2f49dd1b733477054cc0e8422728fe3a201b335c` is the release code with the RefineModel defaults of the model-refinement
rows (flat B factors) and the fix of non-finite weights of riding hydrogens (`restraints.ride_weights`); Structor's
networks and weights are those of 1cfcef747 (`structor-w2.pt`, SHA-256
`ab9c84310be394ca1f6051d17f00a8c3ece16a8ed57037505cb771f1de2490df`, and the five `structor-v2-*.pt` files, byte for
byte). Only the code changed: the same 40 test maps, sequences, settings, cache and harness (the builder's evaluation
harness at commit 30308fd44, the commands of the repeat at 1cfcef747 per map), the same bootstrap (2,000 draws, seed 0)
and failure rule. ModelAngelo was not run again: its models are those of the first run, and Celeris refined its models
again at this commit. Four NVIDIA RTX 4500 Ada of one shared GPU cluster node, one map at a time per card (LSF job
97999, 40 maps), then phenix.molprobity 1.21.2 and the table (LSF job 98000). The table script with the protocol's
failure rule (`m22_record.py`, which applies it with the harness's own functions) reproduces
`records/data/structor-sealed-test-044.json` exactly from the run directory of the 1cfcef747 repeat. Every value is in
`records/data/structor-sealed-test-gate66.json` (per arm, per band, per pair and per map).

| | repeat at 1cfcef747 | rerun at 2f49dd1b7 |
|---|---|---|
| sequence coverage, any copy: Structor / ModelAngelo | 0.664 / 0.661 | 0.664 / 0.661 |
| paired difference [95 % interval] | +0.003 [-0.018, +0.021] | +0.003 [-0.017, +0.021] |
| strict coverage (right copy): Structor / ModelAngelo | 0.620 / 0.582 | 0.621 / 0.582 |
| recall within 3 Å: Structor / ModelAngelo | 0.810 / 0.677 | 0.810 / 0.677 |
| precision within 3 Å: Structor / ModelAngelo | 0.597 / 0.930 | 0.597 / 0.930 |
| C-alpha lDDT: Structor / ModelAngelo | 0.683 / 0.599 | 0.683 / 0.599 |
| without sequences, recall: Structor / ModelAngelo | 0.811 / 0.897 | 0.810 / 0.897 |
| CC_mask: Structor / ModelAngelo / ModelAngelo refined | 0.794 / 0.628 / 0.776 | 0.794 / 0.628 / 0.776 |
| Structor minus refined ModelAngelo, own mask | +0.017 [-0.004, +0.051] | +0.017 [-0.005, +0.050] |
| Structor minus refined ModelAngelo, common mask | +0.091 [+0.035, +0.145] | +0.091 [+0.033, +0.145] |
| Structor minus refined ModelAngelo, mean Q | +0.040 [+0.024, +0.064] | +0.039 [+0.023, +0.064] |
| MolProbity: Structor / ModelAngelo / refined (maps) | 1.60 / 3.54 / 1.14 (39, 38, 38) | 1.66 / 3.54 / 1.14 (39, 38, 38) |
| clashscore | 3.2 / 75.1 / 2.3 | 3.4 / 75.1 / 2.3 |
| Ramachandran outliers, % | 1.47 / 3.10 / 0.17 | 1.53 / 3.10 / 0.16 |
| rotamer outliers, % | 1.89 / 10.8 / 1.22 | 2.12 / 10.8 / 1.21 |
| Rama-Z | -1.05 / -3.93 / +0.20 | -1.04 / -3.93 / +0.20 |

By local resolution, Structor covered more below 3 Å (0.943 against 0.928, +0.015 [+0.007, +0.028]) and at 3-3.5 Å
(0.665 against 0.629, +0.036 [+0.004, +0.063]). At 3.5 Å and coarser no difference was detected (0.296 against 0.325,
-0.028 [-0.068, +0.013]); above 5 Å Structor covered less (0.058 against 0.080, -0.023 [-0.037, -0.004]). Every
conclusion of the repeat at 1cfcef747 holds; the largest change is in the geometry of Structor's own models (MolProbity
score 1.60 to 1.66, rotamer outliers 1.89 to 2.12 %), which Structor finishes with the model-refinement code that
changed between the two commits.

Notes of the rerun:

- **Failures as in the repeat.** ModelAngelo's sequence model of EMD-80335 has no atoms and scores 0 by the protocol's
  failure rule (CC_mask 0.628 over 40 maps); its refined model of EMD-80335 does not exist and scores 0 likewise.
- **Geometry on 38-40 maps.** phenix.molprobity returned no score for EMD-67098's models of Structor with and without
  the sequences and of ModelAngelo's raw and refined sequence models (the same messages as in the repeat) and none
  for ModelAngelo's empty model of EMD-80335: the geometry means are over 39 maps (Structor's two arms), 38
  (ModelAngelo's two sequence arms) and 40 (ModelAngelo without the sequences).
- Run times are not reported for this run (four maps ran at once on one node).
