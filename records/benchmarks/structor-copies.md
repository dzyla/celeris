# Structor: copies by the junction test and under a stated point group (25 validation maps)

**Provenance.** Transcribed, not recomputed, from the messages of commits 1aabb1a50, 128e81b4c and 9cc5715ad and
the code texts named below. The per-map run files were not kept; no archived run output. Each number is stated in a
commit message, except the absolute coverages of the junction-test table (from the code comment above `place` in
`celeris/structor_trace.py` at 1aabb1a50) and the corrected replay interval (from the module docstring of
`celeris/structor_sym.py` at 9cc5715ad). No shipped script reproduces them.

Question: how often does Structor put a residue in the right copy of its sequence, with the junction test and with
copies built as operator images under a stated point group?

Sources (the per-map run files were not kept; the numbers below are copied from these texts, nothing was recomputed):
- the junction test: the message of commit 1aabb1a50 (2026-12-12) and the code comment above `place` in
  `celeris/structor_trace.py` at that commit;
- copies under a point group, replay on the saved traces: the message of commit 128e81b4c (2026-12-12) and the module
  docstring of `celeris/structor_sym.py` as corrected by commit 9cc5715ad;
- the same, end to end on refined models: the message of commit 9cc5715ad (2026-12-12).

The 25 validation maps are the Structor validation split (training/structor/manifest). 95 % intervals are bootstrap
intervals over maps.

## Junction test (3.8 g + 3 A with 2 shared end labels, against 3.8 g + 1 A with none)

Structor end to end on the 25 validation maps, same detector / stage-2 traces for both arms:

| Band | right copy, strict test -> this test | difference (95 % interval) |
|---|---|---|
| < 3 A | 0.869 -> 0.889 | +0.020 (+0.001 .. +0.043) |
| 3 - 3.5 A | 0.587 -> 0.591 | +0.004 (-0.007 .. +0.020) |
| 3.5 - 4 A | 0.191 -> 0.195 | +0.004 (+0.001 .. +0.014) |
| 4 - 5 A | 0.038 -> 0.038 | +0.001 |

Coverage in any copy unchanged (-0.001 to +0.000); precision at 3 A within 0.002; recall, chained, Q within 0.001;
CC_mask +0.0002 (-0.0005 .. +0.0009).

## Copies under a stated point group: replay on the saved traces (before refinement)

The 8 maps whose deposited model is symmetric about the box centre (4 with a point group stated in EMDB); the group
given as the setting, the deposited chain counts as the sample's copies.

- Sequence coverage in the right copy, all bands: 0.788 (junction test) -> 0.893 (+0.105, 95 % interval +0.035 ..
  +0.212; no map lower); the deposited copies placed by an oracle 0.886. (The message of 128e81b4c gives +0.106,
  +0.036 .. +0.212; the docstring was corrected to +0.105, +0.035 in 9cc5715ad.)
- Any copy 0.886 -> 0.903; residues placed right of those placed 0.968 -> 0.964 (the transferred labels).
- All 25 maps: right copy 0.552 -> 0.569 with the 4 EMDB-stated groups, 0.585 with all 8.
- Six groups the maps do not hold were refused (mate share 0.09 - 0.17).

## Copies under a stated point group: end to end (refined models)

The same 8 maps, against the same build without a group:

| | < 3 A | 3 - 3.5 A | 3.5 - 4 A |
|---|---|---|---|
| right copy, no group -> group | 0.851 -> 0.959 | 0.726 -> 0.820 | 0.517 -> 0.654 |
| difference (lower bound of the 95 % interval) | +0.108 (+0.006) | +0.094 (+0.058) | +0.137 (+0.089) |
| any copy, difference | +0.003 | +0.034 | +0.083 |
| residues placed right of those placed, difference | -0.002 | -0.008 | -0.006 |
| Q, difference | -0.001 | -0.004 | -0.009 |

- No map lower in either coverage; labels taken from mates about 3 in 4 right; precision at 3 A within 0.002; CC_mask
  -0.002 (at most -0.005).
- All 25 maps, right copy: +0.048 / +0.039 / +0.017 with the 8 groups, +0.030 / +0.013 / +0.005 with the 4 stated ones.
- Without a stated group against the junction test: every coverage difference 0.000.
