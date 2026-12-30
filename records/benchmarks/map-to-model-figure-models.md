# Map to model: the two models of the wiki figures

**Provenance.** Counted, not recomputed: the numbers are the lengths of arrays in the stored Structor models that the
wiki figures are drawn from (tests/data/structor_emd36723.npz.gz and structor_emd42797.npz.gz, commit 60fd1c090;
read by `mtm_data` in scripts/wiki_figures/models.py). These files are the archived output of the two builds;
the builds themselves were not re-run. Reproduction of the counts: read those arrays; of the builds: Structor on
the two public maps.

Question: how many residues and chains do the Structor models of the map-to-model wiki figures hold, how many are
placed in the sequence, and how many were pruned?

Data: EMD-36723 (2.45 Å, PDB 8JY8) and EMD-42797 (3.72 Å, PDB 8UYA), each built by Structor with the shipped weights,
its sequence and its half maps (wiki page map-to-model). The built models are stored as the figure data
`tests/data/structor_emd36723.npz.gz` and `tests/data/structor_emd42797.npz.gz` (commit 60fd1c090; regrouped names
in f53a36c69), read by `mtm_data` in `scripts/wiki_figures/models.py`.

The counts below are the lengths of the stored arrays: `refined_ca` (residues of the refined model), the distinct
`refined_chain` values (chains), the residues with `refined_named` 0 (placed in the sequence; the figure legend's
"built, placed in the sequence"), and `pruned_ca` (residues pruned).

| | EMD-36723 | EMD-42797 |
|---|---|---|
| residues in the model | 1,053 | 1,735 |
| chains | 17 | 21 |
| residues placed in the sequence | 972 | 1,688 |
| residues pruned | 84 | 198 |
| deposited C-alphas stored for the figure | 968 | 1,796 |
