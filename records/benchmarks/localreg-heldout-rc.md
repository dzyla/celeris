# Local regularisation off / on, held-out sets H1-H5, at the 0.4.0 release candidate

Protocol C6 of `localreg-heldout.md` (design P, data N), scripts unchanged: `scripts/localreg_heldout.py` on slim copies
of the benchmark projects, the fixed placements of that protocol, three paired jittered starts (seeds 0, 1, 2) per arm;
arms off (`local_reg` off), on (defaults: `local_reg` on, `membrane` auto) and lr (`local_reg` on, `membrane` off).
Commit 6b68eb8ee (the release candidate's refinement code), run on the GPU cluster as two LSF jobs (H1, H4 and H2, H3,
H5), one RTX 4500 Ada per case, four cases at a time on one node. Data: `records/data/localreg-heldout-rc.json`
(the two jobs' records merged; verdict recomputed by the script's `verdict`).

Score: mean map-model FSC of the docked deposited model over the set's band, model mask. D = mean paired difference
(on - off), T = max(0.004, 2 s / sqrt 3).

| Set | EMPIAR | Off (seeds 0 / 1 / 2) | On | D | T | Reading | lr - off | Membrane switch |
|---|---|---|---|---|---|---|---|---|
| H1 TRPV1 | 10059 | .4943 / .4942 / .4937 | .5273 / .5287 / .5285 | +0.0341 | 0.0040 | improved | +0.0341 | off |
| H2 GLP-1R | 10673 | .3610 / .3624 / .3615 | .4609 / .4559 / .4577 | +0.0965 | 0.0040 | improved | +0.0764 | on |
| H3 tri-snRNP | 10073 | .2901 / .2904 / .2894 | .3274 / .3274 / .3272 | +0.0374 | 0.0040 | improved | +0.0327 | on |
| H4 Pf80S | 10028 | .3957 / .3948 / .3961 | .4077 / .4069 / .4076 | +0.0119 | 0.0040 | improved | +0.0119 | off |
| H5 apoferritin | 10146 | .4876 / .4890 / .4951 | .5028 / .5031 / .5200 | +0.0181 | 0.0069 | improved | +0.0180 | off |

Verdict (held-out): 5 improved, 0 unchanged, 0 reduced, median D +0.0341: local regularisation improves refinement.
Seed-order rule: the worst on start scored above the best off start on all five.
lr vs on: within 0.0005 at every start where the switch stayed off (H1, H4, H5); 0.0201 (H2) and 0.0046 (H3) lower
on average where it turned on.
Half-map resolution (corrected FSC 0.143 in a common mask, mean of the three starts), off -> on: H1 3.04 -> 2.79 A,
H2 3.98 -> 3.39 A, H3 3.87 -> 3.68 A, H4 3.13 -> 3.11 A, H5 3.07 -> 3.07 A.
Time per refinement (median, off / on): H1 1467 / 1496 s, H2 201 / 363 s, H3 1748 / 2187 s, H4 1311 / 1330 s,
H5 99 / 113 s.

Not run again: the development sets D1-D5 and EMPIAR-10330; their values stay those of `benchmark-tag.md`, section H
(development median D 0.0154, EMPIAR-10330 +0.0511).
