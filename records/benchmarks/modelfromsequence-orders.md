# Model from sequence: placement orders and the search resolution

**Provenance.** Transcribed, not recomputed, from the benchmark page docs/model-from-sequence.md as committed in
2a0e98b7e (2026-11-07), which was written from that commit's re-run of six EMDB / PDB pairs, and checked against the
archived per-entry outputs of the first run and the rerun (`result.json`, `result_v2.json`; see
modelfromsequence-assign-refine). The committed page's TFIIH joint row combined the rerun's counts with the first
run's 141 s; here it holds the rerun's 171 s from those outputs. Reproduction: ModelFromSequence jobs on the public
entries listed (scripts/seqmodel_eval.py and scripts/seqmodel_table.py evaluate such runs).

Question: how many fragments of AlphaFold DB predictions does ModelFromSequence place correctly in a deposited EMDB map
with each placement order (`order` sequential / pursuit / joint), and at which search resolution are small domains
found?

Source: the benchmark run committed as docs/model-from-sequence.md in commit 2a0e98b7e (message: "Rerun of six EMDB /
PDB pairs with this code"); the table and the observation below are copied from that page at that commit. Settings and
the definition of each measure are on that page: correct = fragment placements within 3 Å C-alpha RMSD of the same
residues of a deposited chain (each deposited chain used once per fragment); wrong = placements that match no
deposited chain within 3 Å; res < 3 Å = share of the deposited C-alphas with the model's C-alpha of the same sequence
position within 3 Å. RTX PRO 4000 and RTX PRO 6000 Blackwell GPUs.

## Orders compared

| entry (map, resolution) | fragments | order | correct | wrong | res < 3 Å | chains | CC_mask | Q | s |
|---|---|---|---|---|---|---|---|---|---|
| TFIIH core 6NMI (EMD-0452, 3.7 Å), 8 entities | 23 | sequential | 14 / 21 | 1 | 0.649 | 6 / 8 | 0.608 | 0.309 | 102 |
| | | pursuit | 17 / 21 | 1 | 0.783 | 6 / 8 | 0.631 | 0.325 | 124 |
| | | joint | 18 / 21 | 2 | 0.801 | 6 / 8 | 0.643 | 0.337 | 171 |
| | | joint + morph | | | 0.806 | 6 / 8 | 0.650 | 0.341 | +8 |
| | | whole rigid | | | 0.689 | 6 / 8 | 0.475 | 0.238 | 19 |
| E. coli RNA polymerase 6ALH (EMD-8586, 4.4 Å), 4 entities, 5 chains | 11 | sequential | 10 / 12 | 0 | 0.849 | 4 / 5 | 0.657 | 0.266 | 108 |
| | | pursuit | 11 / 12 | 0 | 0.906 | 5 / 5 | 0.649 | 0.258 | 116 |
| | | joint | 12 / 12 | 0 | 0.938 | 5 / 5 | 0.674 | 0.273 | 131 |
| | | joint + morph | | | 0.946 | 5 / 5 | 0.689 | 0.282 | +10 |
| | | whole rigid | | | 0.879 | 5 / 5 | 0.624 | 0.246 | 25 |
| γ-secretase 5A63 (EMD-3061, 3.4 Å), membrane, 4 entities | 5 | sequential | 4 / 5 | 0 | 0.890 | 4 / 4 | 0.668 | 0.380 | 72 |
| | | pursuit | 4 / 5 | 0 | 0.890 | 4 / 4 | 0.668 | 0.380 | 71 |
| | | joint | 5 / 5 | 0 | 0.920 | 4 / 4 | 0.671 | 0.380 | 84 |
| | | joint + morph | | | 0.922 | 4 / 4 | 0.676 | 0.386 | +9 |
| | | whole rigid | | | 0.774 | 3 / 4 | 0.474 | 0.306 | 17 |
| Arp2/3 complex with NPFs 6UHC (EMD-20770, 3.9 Å), 8 entities, 9 chains | 9 | sequential | 6 / 7 | 1 | 0.877 | 7 / 9 | 0.622 | 0.291 | 65 |
| | | pursuit | 6 / 7 | 1 | 0.877 | 7 / 9 | 0.626 | 0.294 | 63 |
| | | joint | 6 / 7 | 1 | 0.872 | 7 / 9 | 0.642 | 0.306 | 75 |
| | | joint + morph | | | 0.929 | 7 / 9 | 0.670 | 0.327 | +11 |
| | | whole rigid | | | 0.887 | 7 / 9 | 0.528 | 0.261 | 21 |
| TRPV1 3J5P (EMD-5778, 3.3 Å), membrane homo-tetramer | 3 | sequential | 6 / 12 | 4 | 0.803 | 4 / 4 | 0.494 | 0.242 | 72 |
| | | pursuit | 6 / 12 | 4 | 0.801 | 4 / 4 | 0.493 | 0.241 | 69 |
| | | joint | 8 / 12 | 4 | 0.873 | 4 / 4 | 0.504 | 0.251 | 117 |
| | | joint + morph | | | 0.865 | 4 / 4 | 0.518 | 0.254 | +14 |
| | | whole rigid | | | 0.810 | 4 / 4 | 0.541 | 0.204 | 5 |
| β-galactosidase 3J7H (EMD-5995, 3.2 Å), homo-tetramer | 1 | sequential | 4 / 4 | 0 | 0.989 | 4 / 4 | 0.746 | 0.468 | 29 |
| | | pursuit | 4 / 4 | 0 | 0.989 | 4 / 4 | 0.746 | 0.468 | 27 |
| | | joint | 4 / 4 | 0 | 0.989 | 4 / 4 | 0.750 | 0.472 | 34 |
| | | joint + morph | | | 0.989 | 4 / 4 | 0.755 | 0.476 | +5 |
| | | whole rigid | | | 0.996 | 4 / 4 | 0.732 | 0.470 | 4 |

The two TFIIH placements counted wrong after the joint step lie at 3.01 and 3.86 Å RMSD (MAT1 / p62 domains next to
their places).

## Search resolution

At FitModel's 8 Å a helical membrane subunit of γ-secretase (APH-1A, 204 residues, 7 helices) had no search peak at
its place in the 3.4 Å map (EMD-3061): z ~0 everywhere. At 5 Å its placement scored z 34.7 and the next one 5.3.
