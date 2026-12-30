# Structor sequence-free Cα tracing at 5–8 Å

Prospective comparison. No change to the default builder.

The frozen rule failed. Every required case must be preserved. The result uses the single scoring pass under the recorded lock.

All methods used the same whole maps without sequences. Predicted links require adjacent consecutive residues in one chain and 2.8–4.5 Å spacing. Reference peptide bonds determine direction. Each radius uses its own one-to-one assignment. Coverage counts the share of reference sites in directed runs of at least three or nine residues at 3 Å. Site F1 at 3 Å is secondary.

Controls use the same site count as the trace. Peaks use greedy density suppression at 2.8 Å. Random sites use 4.5 Å balls around these peaks and 2.8 Å minimum separation. Neither control has edges.

Differences are Structor minus each named comparator in percentage points. Intervals use 10,000 paired map bootstrap medians with seed 20261222. Failures count as empty predictions. The data file includes success subsets where available, all settings, raw counts and secondary outcomes.

| Comparator | Measure | Median [95% interval] | Higher / tied / lower | Worst case |
|---|---|---:|---:|---:|
| disconnected | Directed coverage | +3.28 [+0.27, +9.34] | 10 / 1 / 0 | R04 +0.00 |
| disconnected | F1 at 1 Å | +0.00 [+0.00, +0.00] | 0 / 11 / 0 | R01 +0.00 |
| disconnected | F1 at 2 Å | +0.00 [+0.00, +0.00] | 0 / 11 / 0 | R01 +0.00 |
| disconnected | Runs ≥9 | +0.00 [+0.00, +2.38] | 5 / 6 / 0 | R02 +0.00 |
| density | Directed coverage | +3.28 [+0.27, +9.34] | 10 / 1 / 0 | R04 +0.00 |
| density | F1 at 1 Å | +0.53 [+0.16, +2.36] | 10 / 1 / 0 | R04 +0.00 |
| density | F1 at 2 Å | +0.47 [+0.05, +3.35] | 9 / 1 / 1 | R06 -0.38 |
| density | Runs ≥9 | +0.00 [+0.00, +2.38] | 5 / 6 / 0 | R02 +0.00 |
| random | Directed coverage | +3.28 [+0.27, +9.34] | 10 / 1 / 0 | R04 +0.00 |
| random | F1 at 1 Å | +0.88 [+0.19, +4.18] | 10 / 1 / 0 | R04 +0.00 |
| random | F1 at 2 Å | +1.94 [+1.07, +12.38] | 10 / 1 / 0 | R04 +0.00 |
| random | Runs ≥9 | +0.00 [+0.00, +2.38] | 5 / 6 / 0 | R02 +0.00 |
| W2 | Directed coverage | +1.86 [+0.26, +2.88] | 10 / 1 / 0 | R04 +0.00 |
| W2 | F1 at 1 Å | +0.35 [+0.00, +2.25] | 8 / 1 / 2 | R05 -0.16 |
| W2 | F1 at 2 Å | +2.50 [+0.00, +6.03] | 8 / 1 / 2 | R01 -0.05 |
| W2 | Runs ≥9 | +0.00 [+0.00, +2.38] | 5 / 6 / 0 | R02 +0.00 |
| ModelAngelo | Directed coverage | +0.82 [+0.00, +6.15] | 8 / 1 / 2 | R07 -1.27 |
| ModelAngelo | F1 at 1 Å | +0.08 [-0.86, +1.12] | 7 / 1 / 3 | R07 -4.65 |
| ModelAngelo | F1 at 2 Å | +0.97 [+0.00, +6.36] | 8 / 1 / 2 | R07 -16.91 |
| ModelAngelo | Runs ≥9 | +0.00 [+0.00, +1.31] | 4 / 6 / 1 | R09 -0.09 |
| CryoAtom2 | Directed coverage | +0.27 [-6.63, +9.34] | 7 / 1 / 3 | R07 -17.53 |
| CryoAtom2 | F1 at 1 Å | +0.40 [-1.98, +1.12] | 7 / 1 / 3 | R03 -7.34 |
| CryoAtom2 | F1 at 2 Å | +2.25 [-13.75, +6.36] | 7 / 1 / 3 | R03 -16.05 |
| CryoAtom2 | Runs ≥9 | +0.00 [-1.65, +2.38] | 4 / 4 / 3 | R03 -13.17 |

## Build status

* CryoAtom2 completed 3 of 11 with 3 nonempty predictions.
* ModelAngelo completed 4 of 11 with 4 nonempty predictions.
* W2 completed 9 of 11 with 9 nonempty predictions.
* density completed 11 of 11 with 10 nonempty predictions.
* disconnected completed 11 of 11 with 10 nonempty predictions.
* random completed 11 of 11 with 10 nonempty predictions.
* v2 completed 10 of 11 with 10 nonempty predictions.

[Counts and paired differences](../data/structor-v2-prospective.json)
