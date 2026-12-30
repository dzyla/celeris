# Local regularisation off / on, held-out sets H1-H5, at the final code (R2)

Protocol C6 of `localreg-heldout.md` (design P, data N), scripts unchanged: `scripts/localreg_heldout.py` on slim copies
of the benchmark projects, the fixed placements of that protocol, three paired jittered starts (seeds 0, 1, 2) per arm;
arms off (`local_reg` off), on (defaults: `local_reg` on, `membrane` auto) and lr (`local_reg` on, `membrane` off).
Commit 3ba277f267, run on the GPU cluster as one LSF job (2026-12-22), one RTX 4500 Ada
per case on one four-GPU node. Data: `records/data/localreg-heldout-rc.json` (verdict computed by the script's
`verdict`).

Score: mean map-model FSC of the docked deposited model over the set's band, model mask. D = mean paired difference
(on - off), T = max(0.004, 2 s / sqrt 3).

| Set | EMPIAR | Off (seeds 0 / 1 / 2) | On | D | T | Reading | lr - off | Membrane switch |
|---|---|---|---|---|---|---|---|---|
| H1 TRPV1 | 10059 | .4932 / .4929 / .4919 | .5267 / .5280 / .5283 | +0.0350 | 0.0040 | improved | +0.0349 | off |
| H2 GLP-1R | 10673 | .3610 / .3610 / .3609 | .4577 / .4567 / .4556 | +0.0957 | 0.0040 | improved | +0.0769 | on |
| H3 tri-snRNP | 10073 | .2904 / .2903 / .2892 | .3273 / .3274 / .3271 | +0.0373 | 0.0040 | improved | +0.0328 | on |
| H4 Pf80S | 10028 | .3956 / .3948 / .3960 | .4078 / .4069 / .4077 | +0.0120 | 0.0040 | improved | +0.0119 | off |
| H5 apoferritin | 10146 | .4909 / .4925 / .5044 | .5123 / .5010 / .5184 | +0.0146 | 0.0075 | improved | +0.0146 | off |

Verdict (held-out): 5 improved, 0 unchanged, 0 reduced, median D +0.0350: local regularisation improves refinement.
Seed-order rule: the worst on start scored above the best off start on four (H1-H4); on H5 the on start of seed 1
(.5010) is below the off start of seed 2 (.5044) (paired differences +0.0214, +0.0085, +0.0140).
lr vs on: within 0.0005 at every start where the switch stayed off (H1, H4, H5); 0.0188 (H2) and 0.0045 (H3) lower
on average where it turned on.
Half-map resolution (corrected FSC 0.143 in a common mask, mean of the three starts), off -> on: H1 3.03 -> 2.78 A,
H2 3.97 -> 3.40 A, H3 3.87 -> 3.67 A, H4 3.13 -> 3.11 A, H5 3.08 -> 3.07 A.
Time per refinement (median, off / on): H1 1570 / 1576 s, H2 239 / 367 s, H3 1983 / 2406 s, H4 1431 / 1475 s,
H5 36 / 42 s.

Not run again: the development sets D1-D5 and EMPIAR-10330; their values stay those of `benchmark-tag.md`, section H
(development median D 0.0154, EMPIAR-10330 +0.0511).

## Repeat at ecf3711c9 (rerun campaign bundle R2)

The same arms, seeds, placements and scripts at commit ecf3711c914684011a2e6d34d3b124bfb5891be9 (= the release code for
Refine3D; release_runs.tsv header), on the GPU cluster. Data: `records/data/localreg-heldout-rc-044.json`.

| Set | EMPIAR | Off (seeds 0 / 1 / 2) | On | D | T | Reading | lr - off |
|---|---|---|---|---|---|---|---|
| H1 TRPV1 | 10059 | .4940 / .4939 / .4929 | .5267 / .5277 / .5281 | +0.0339 | 0.0040 | improved | +0.0338 |
| H2 GLP-1R | 10673 | .3614 / .3612 / .3602 | .4594 / .4571 / .4565 | +0.0967 | 0.0040 | improved | +0.0775 |
| H3 tri-snRNP | 10073 | .2903 / .2903 / .2892 | .3274 / .3274 / .3272 | +0.0374 | 0.0040 | improved | +0.0329 |
| H4 Pf80S | 10028 | .3956 / .3948 / .3960 | .4078 / .4069 / .4076 | +0.0120 | 0.0040 | improved | +0.0120 |
| H5 apoferritin | 10146 | .4909 / .4925 / .4977 | .5122 / .5010 / .5130 | +0.0150 | 0.0074 | improved | +0.0150 |

Verdict (held-out): 5 improved, median D +0.0339.
Half-map resolution (mean of the three starts), off -> on: H1 3.03 -> 2.78 A, H2 3.98 -> 3.39 A, H3 3.87 -> 3.68 A, H4 3.13 -> 3.11 A, H5 3.07 -> 3.07 A.
