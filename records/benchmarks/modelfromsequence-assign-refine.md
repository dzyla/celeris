# Model from sequence: refinement, order assign, the end-to-end job and the failure cases

Provenance. Every number on this page was transcribed, not recomputed:
- **Refinement after joint + morph**: the benchmark page docs/model-from-sequence.md as committed in 2a0e98b7e, checked
  against the archived per-entry run outputs of that benchmark (`result_refine.json`, one per entry, written by
  `scripts/seqmodel_eval.py`); every value agrees after rounding.
- **Orders compared** (the table in records/benchmarks/modelfromsequence-orders.md): the archived first-run outputs
  (`result.json`) and rerun outputs (`result_v2.json`) agree with its correct counts, residues within 3 Å and CC_mask
  after rounding. The committed page's TFIIH joint row mixed the two runs: the rerun's 18 of 21 and 0.801 with the
  first run's 141 s (the first run had 19 of 21 and 0.802; the rerun took 171 s); that record now gives the rerun's
  171 s. The runs shared GPUs, so the seconds are upper bounds.
- **Order assign**: the benchmark page as committed in 7821acf5d (message: "Six EMDB pairs: assign = joint (TFIIH one
  placement 3.0 A, borderline)"). No archived output of these runs was found; the values rest on that page only.
- **The job end to end**: the message of commit 2a0e98b7e ("126 s, 5 of 5 fragments, then CC_mask 0.68 -> 0.80, Q 0.39
  -> 0.46 in 65 s") and the benchmark page of the same commit (79 % of the sequence, Ramachandran outliers 0.08 -> 0.00
  %). No archived output of this run was found.
- **What fails** and the joint-step observations: the benchmark page as committed in 2a0e98b7e. No archived output was
  checked for these values.

To reproduce: `scripts/seqmodel_eval.py` (one run per EMDB map, PDB model and order; `--search-cache` keeps the
searches for a second order) and `scripts/seqmodel_table.py` (the tables), with the public EMDB maps and PDB models
named below; usage is in each script's docstring. RTX PRO 4000 and RTX PRO 6000 Blackwell GPUs.

Measures as defined in records/benchmarks/modelfromsequence-orders.md.

## Joint step

The joint step placed small domains next to their placed sequence neighbours: TFIIH (EMD-0452) +1 (two p62 pieces of
38 and 25 residues by link searches), RNA polymerase (EMD-8586) +1, γ-secretase (EMD-3061) +1 (a 37-residue nicastrin
piece), TRPV1 (EMD-5778) +2.

## Refinement after joint + morph (RefineModel at its defaults)

| entry | res < 3 Å | chains | CC_mask | Q | refinement s |
|---|---|---|---|---|---|
| TFIIH 6NMI | 0.809 | 6 / 8 | 0.776 | 0.416 | 125 |
| RNA polymerase 6ALH | 0.951 | 5 / 5 | 0.802 | 0.347 | 188 |
| γ-secretase 5A63 | 0.925 | 4 / 4 | 0.795 | 0.462 | 59 |
| Arp2/3 6UHC | 0.932 | 7 / 9 | 0.840 | 0.413 | 90 |
| β-galactosidase 3J7H | 0.989 | 4 / 4 | 0.853 | 0.519 | 81 |

## Order assign against order joint (same searches; 24 candidates per search for assign, 12 for joint)

| entry | order | correct (3 Å) | within 6 Å | elsewhere | res < 3 Å | chains | CC_mask | Q | CC_mask morphed | Q morphed | FSC 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TFIIH 6NMI (3.7 Å) | joint | 19 / 21 | 20 | 0 | 0.802 | 6 / 8 | 0.640 | 0.337 | 0.647 | 0.341 | 4.15 |
|  | assign | 18 / 21 | 20 | 0 | 0.802 | 6 / 8 | 0.640 | 0.337 | 0.647 | 0.341 | 4.15 |
| RNA polymerase 6ALH (4.4 Å) | joint | 12 / 12 | 12 | 0 | 0.938 | 5 / 5 | 0.658 | 0.273 | 0.675 | 0.282 | 4.62 |
|  | assign | 12 / 12 | 12 | 0 | 0.938 | 5 / 5 | 0.658 | 0.273 | 0.675 | 0.282 | 4.62 |
| γ-secretase 5A63 (3.4 Å) | joint | 5 / 5 | 5 | 0 | 0.920 | 4 / 4 | 0.676 | 0.380 | 0.682 | 0.387 | 3.82 |
|  | assign | 5 / 5 | 5 | 0 | 0.920 | 4 / 4 | 0.676 | 0.380 | 0.682 | 0.387 | 3.82 |
| Arp2/3 6UHC (3.9 Å) | joint | 6 / 7 | 7 | 0 | 0.874 | 7 / 9 | 0.616 | 0.305 | 0.641 | 0.325 | 4.25 |
|  | assign | 6 / 7 | 7 | 0 | 0.874 | 7 / 9 | 0.616 | 0.305 | 0.641 | 0.325 | 4.25 |
| TRPV1 3J5P (3.3 Å) | joint | 8 / 12 | 12 | 0 | 0.873 | 4 / 4 | 0.451 | 0.251 | 0.464 | 0.254 | 7.24 |
|  | assign | 8 / 12 | 12 | 0 | 0.873 | 4 / 4 | 0.451 | 0.251 | 0.464 | 0.254 | 7.24 |
| β-galactosidase 3J7H (3.2 Å) | joint | 4 / 4 | 4 | 0 | 0.989 | 4 / 4 | 0.723 | 0.472 | 0.727 | 0.475 | 3.55 |
|  | assign | 4 / 4 | 4 | 0 | 0.989 | 4 / 4 | 0.723 | 0.472 | 0.727 | 0.475 | 3.55 |

On TFIIH one placement lies 3.0 Å from the deposited chain in assign and just under in joint. The assignment took
11 - 51 s per entry (registration of 4 - 32 candidates).

## The job end to end

γ-secretase on a new project (FASTA into the sample, structure lookup per component, the job with refine on, then the
queued RefineModel job): placement and report 126 s, 5 of 5 fragments, 79 % of the sequence; the refinement then took
CC_mask 0.68 -> 0.80 and Q 0.39 -> 0.46 in 65 s, Ramachandran outliers 0.08 -> 0.00 %.

## What fails

- TFIIH p62/4 (26 residues) is never searched on its own; the Arp2/3 NPF fragments (N-WASP, 129 and 72 residues) had
  best z 0.6 and 1.5.
- TRPV1's second fragment (203 residues) fits each of the 4 copies at z 18 but 5.4 Å RMSD from the deposited chain;
  the whole prediction fitted rigidly has CC_mask 0.541 against 0.518 for joint + morph.
- TFIIH's MAT1 / p62 periphery: best z 1.8 - 2.5, not placed.
- With modularity resolution 1, APH-1A split into 4 domains and nicastrin into 3 or more; a 26-residue piece of APH-1A
  was placed 50 Å from its place at z 6.2, gap 3.8.
