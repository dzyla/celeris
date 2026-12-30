# DensityModify time per entry on a free card (release commit)

Record: `records/data/denmod-timing-044.json`. Commit 44a067e5b. Harness `<development scripts>/spa044/dmtime/`
(`time_dm.py`, `job.sh`, `submit.sh`). Entries: the eight held-out EMDB entries of `denmod-heldout-2` (box 144-360).
Call: the record's own (`scripts/denmod_independent.py score`): halves read, `masks.auto_mask` outside the timer,
`denmod.density_modify` with `DensityModifySettings()` (prior "auto": all three candidates run and counted), its own
`seconds`. One untimed warm-up call, then three passes over the entries in the record's order; pass 1 is the number.

| LSF job | card (exclusive) | node | pass 1 per entry | median | per-entry median of 3 passes | Phenix / Celeris |
|---|---|---|---|---|---|---|
| 97172 | RTX 4500 Ada (the record's card) | other jobs on the node's other three cards, load 41-46 | 1.5-28.6 s | 10.6 s | 10.0 s (1.5-28.5) | 6.9 (4.4-14.4) |
| 97151 | GeForce RTX 2080 Ti | other jobs on the other three cards, load 3-4 | 3.2-51.4 s | 17.9 s | 17.3 s | 4.0 (2.6-7.6) |

Phenix `resolve_cryo_em` 2.1-6048: the record's wall times (21.7-226.1 s, median 59.8 s), measured on AMD EPYC 9174F
CPU nodes with nproc 8 - another machine than the GPU node, so not re-timed here; the ratio is per entry, Phenix wall
over Celeris pass 1.

## Median with 95 % confidence interval (text headline)

Field `runs["97172"].median_ci` (Celeris pass 1 and the Phenix / Celeris ratio) and `phenix.median_ci` (Phenix wall),
written by `<development scripts>/spa044/dmtime/median_ci.py` from the values above (no new run). Unit: the entry (n = 8).
Headline (owner 12-28; field `hettmansperger_sheather`, `headline` names it): the interpolated distribution-free 95 %
confidence interval of the median of Hettmansperger and Sheather (1986). The order-statistic interval
[x_(k), x_(n+1-k)] covers the median with probability 1 - 2 P(Bin(n, 1/2) <= k - 1); with n = 8, x_(1)-x_(8) covers
0.992 and x_(2)-x_(7) 0.930, and the headline interpolates between them to reach 0.95. Checks, in the record only: the
exact order-statistic interval x_(1)-x_(8) and the percentile bootstrap of the median (100,000 resamples, seed 0).

| quantity | median | 95 % CI, Hettmansperger-Sheather (headline) | order statistics x_(1)-x_(8) (0.992) | bootstrap percentile | x_(2)-x_(7) (0.930) |
|---|---|---|---|---|---|
| DensityModify pass 1 per entry | 10.55 s | 2.83-25.47 s | 1.51-28.61 s | 7.27-14.89 s | 7.27-14.89 s |
| Phenix / Celeris per entry | 6.88 | 4.49-14.08 | 4.37-14.37 | 4.89-13.08 | 4.89-13.08 |
| Phenix wall per entry (comparator) | 59.75 s | 27.37-216.06 s | 21.7-226.1 s | 46.5-182.2 s | 46.5-182.2 s |

With n = 8 the bootstrap falls on x_(2)-x_(7), whose exact coverage is 0.930, below 0.95.

Context (same DensityModify code: no change in celeris/denmod.py between ecf3711c9 and 44a067e5b):
- cluster job 96881 at ecf3711c9, a whole RTX 4500 Ada node (no other process on any card, load ~1), each call timed inside the
  record's scoring loop (Q-scores and omit maps between the calls): 2.95-44.4 s, median 16.5 s.
- cluster job 96523 at ecf3711c9, shared node (the values now in denmod-heldout-2.json): 2.98-42.65 s, median 15.3 s.
- The text's 1.5-24 s, median 9.1 s, about 8x came from a run at bd66951354 inside the scoring loop.

The back-to-back run on a free card of the record's class reads 10.6 s; the in-loop run on an idle node of the same
class read 16.5 s. The in-loop node was not loaded, so the protocols differ in more than load; which factor accounts for
it (the card idling between calls, clocks, memory state) was not tested.
