# Gain estimated from the movies: Celeris vs relion_estimate_gain, at the 0.4.4 code (c1b648145)

What: the comparison of records/benchmarks/gain-vs-relion.md (protocol, cases, selection and verdict rule fixed there),
run again with the Celeris arms at c1b648145, the 0.4.4 code, whose MotionCtf gain estimate differs from that of the
earlier runs. The gain made from the movies by MotionCtf `gain` "estimate" is compared with the one made by RELION's
`relion_estimate_gain` from the same movies, and both are compared with the deposited gain and with no gain: directly
(the fixed pattern left on 30 held-out movies) and downstream (the same Celeris pipeline per arm, scored by Refine3D
resolution and map-model FSC against the case's model).

Code: c1b648145 for every Celeris-arm job (MotionCtf with the estimate, set and all movies; Pick / Extract / Refine3D of
the celeris and celeris_all arms and the celeris split_seed 2 repeat) and for the scoring and the held-out pattern. The
deposited, none, relion and relion_all arms (their MotionCtf, picks, particles and refinements, and the reference arm's
split_seed 2 repeat) are those of the run at 44a067e5b, copied into each case's project by
`<development scripts>/tierc/m41_copy.py`; their inputs do not depend on the gain estimate. RELION 5.0.1
(commit f6d3ad): the `relion_estimate_gain` outputs (set and all) of the first run, reused on all eight cases (movie lists
byte-identical, checked by `m41_relion.py`). Driver `<development scripts>/tierc/m41_celeris.sh` (one case per
LSF job: cluster jobs 97700 - 97707, 97872 for apof_f4's scoring after an out-of-memory stop on an 11 GB card, 97936 for calhm1's
Celeris arms on a 24 GB card, see below), scripts
`scripts/gain_eval.py vsrelion` and `record-vsrelion`. Data file: `records/data/gain-vs-relion-044.json` (+ `.npz`:
central gain crops, held-out spectra). Cards: RTX 2080 Ti / TITAN RTX (one node), RTX 4500 Ada (a second node) and RTX A5000
(a third node) of a shared GPU cluster, one GPU per job; not a controlled speed test.

Cases: bgal EMPIAR-10204, t20s EMPIAR-10025, calhm1 EMPIAR-10444, apof EMPIAR-10216 (null case: movies already
gain-corrected), apof_k3 EMPIAR-10559, bgal_k3 EMPIAR-10446, apof_eer EMPIAR-10424, apof_f4 EMPIAR-10568. Set sizes
68 - 200 movies, pools 70 - 569 movies; the same set and held-out movies and particle counts as the first run.

## Maps

Each cell: interpolated FSC 0.143 in Å, then the mean of the primary-band map-model FSC. Old = gain-vs-relion.md
(2ce0de61).

| case | primary band | floors res / band (repeat spread) | deposited | none | celeris | relion | celeris_all | relion_all |
|---|---|---|---|---|---|---|---|---|
| bgal | 3.5-3 Å | 0.05 / 0.01 (0.02 / 0.0004) | 2.731 0.828 | 2.874 0.784 | 2.720 0.833 | 2.726 0.830 | 2.723 0.833 | 2.727 0.832 |
| old | | 0.05 / 0.01 (0.015 / 0.0006) | 2.729 0.828 | 2.874 0.782 | 2.722 0.832 | 2.726 0.830 | 2.724 0.832 | 2.724 0.833 |
| t20s | 3.5-3 Å | 0.126 / 0.01 (0.063 / 0.0009) | 2.714 0.747 | 2.694 0.752 | 2.701 0.751 | 2.750 0.751 | - | - |
| old | | 0.136 / 0.01 (0.068 / 0.0008) | 2.746 0.749 | 2.693 0.752 | 2.700 0.751 | 2.752 0.752 | - | - |
| calhm1 | 5-4 Å | 0.242 / 0.0102 (0.121 / 0.0051) | 3.230 0.784 | 3.340 0.789 | 3.288 0.778 | 3.363 0.779 | 3.276 0.778 | 3.323 0.787 |
| old | | 0.25 / 0.01 (0.125 / 0.0048) | 3.245 0.817 | 3.220 0.818 | 3.195 0.815 | 3.153 0.814 | 3.202 0.820 | 3.271 0.815 |
| apof (null) | 3-2.6 Å | 0.05 / 0.01 (0.007 / 0.0013) | - | 2.089 0.852 | 2.087 0.852 | 2.076 0.850 | 2.080 0.852 | 2.083 0.851 |
| old | | 0.05 / 0.01 (0.005 / 0.0006) | - | 2.089 0.866 | 2.087 0.866 | 2.076 0.867 | 2.080 0.866 | 2.071 0.867 |
| apof_k3 | 2.6-2.2 Å | 0.05 / 0.01 (0.004 / 0.0001) | 2.043 0.906 | 2.042 0.906 | 2.056 0.899 | 2.060 0.898 | 2.051 0.899 | 2.055 0.898 |
| old | | 0.05 / 0.01 (0.009 / 0.0001) | 2.033 0.910 | 2.039 0.909 | 2.052 0.904 | 2.048 0.902 | 2.052 0.904 | 2.047 0.903 |
| bgal_k3 | 4-3.5 Å | 0.05 / 0.01 (0.023 / 0.0004) | - | 2.960 0.909 | 2.964 0.909 | 2.970 0.908 | 2.959 0.909 | 2.972 0.908 |
| old | | 0.05 / 0.01 (0.006 / 0.0002) | - | 2.958 0.910 | 2.972 0.909 | 2.982 0.908 | 2.963 0.909 | 2.980 0.909 |
| apof_eer | 3-2.6 Å | 0.054 / 0.0428 (0.027 / 0.021) | 2.095 0.864 | 2.096 0.868 | 2.096 0.862 | 2.095 0.866 | 2.099 0.862 | 2.094 0.866 |
| old | | 0.066 / 0.01 (0.033 / 0.0009) | 2.143 0.855 | 2.126 0.857 | 2.126 0.856 | 2.124 0.856 | 2.125 0.856 | 2.126 0.856 |
| apof_f4 | 2.6-2.2 Å | 0.05 / 0.01 (0.005 / 0.001) | 1.950 0.872 | 1.842 0.900 | 1.838 0.899 | 1.837 0.898 | 1.840 0.899 | 1.836 0.899 |
| old | | 0.05 / 0.01 (0.006 / 0.0012) | 1.940 0.881 | 1.831 0.905 | 1.833 0.905 | 1.831 0.904 | 1.830 0.904 | 1.829 0.904 |

calhm1's Celeris arms (celeris, celeris_all and the celeris split_seed 2 repeat) first ran on an 11 GB RTX 2080 Ti
(cluster job 97702), where Refine3D reduced its padding to 1, while the reused arms had run at padding 2 on 24 GB cards (both
logged in the jobs' run logs). The three refinements were replaced by the same driver at the same code on a 24 GB card
(cluster job 97936, RTX 4500 Ada, padding 2); the table holds the replacement. The padding-1 run gave primary-band means 0.761 /
0.756 and "RELION better" on all three pairs. On the other seven cases the Celeris and the reused arms ran at the same
padding (padding 1: apof, apof_k3, bgal, apof_eer, apof_f4; padding 2: bgal_k3, t20s).

## Head-to-head and held-out fixed pattern

relion side minus celeris side: interpolated FSC 0.143 in Å / primary band, then the verdict by the rule. Held-out:
rms % per pixel of the fixed pattern on the 30 held-out movies, at the micrographs' pixel.

| case | relion vs celeris | relion_all vs celeris_all | relion_all vs celeris | held-out relion vs celeris | held-out relion_all vs celeris_all |
|---|---|---|---|---|---|
| bgal | +0.006 / -0.003 similar | +0.004 / -0.001 similar | +0.007 / -0.001 similar | 1.04 vs 1.02 the same | 0.60 vs 0.58 the same |
| t20s | +0.049 / -0.001 similar | - | - | 1.54 vs 1.43 the same | - |
| calhm1 | +0.075 / +0.001 similar | +0.047 / +0.009 similar | +0.035 / +0.009 similar | 1.26 vs 0.89 RELION leaves more | 1.08 vs 0.82 RELION leaves more |
| apof | -0.011 / -0.002 similar | +0.003 / -0.001 similar | -0.004 / -0.000 similar | 1.48 vs 0.12 RELION leaves more | 1.46 vs 0.12 RELION leaves more |
| apof_k3 | +0.004 / -0.001 similar | +0.004 / -0.001 similar | -0.001 / -0.001 similar | 1.23 vs 1.04 RELION leaves more | 1.07 vs 0.94 RELION leaves more |
| bgal_k3 | +0.006 / -0.001 similar | +0.013 / -0.001 similar | +0.008 / -0.000 similar | 1.18 vs 0.98 RELION leaves more | 1.02 vs 0.91 RELION leaves more |
| apof_eer | -0.001 / +0.004 similar | -0.005 / +0.004 similar | -0.002 / +0.004 similar | 2.70 vs 0.72 RELION leaves more | 2.34 vs 0.70 RELION leaves more |
| apof_f4 | -0.001 / -0.001 similar | -0.004 / +0.000 similar | -0.002 / -0.000 similar | 2.44 vs 0.88 RELION leaves more | 2.10 vs 0.88 RELION leaves more |

Held-out (as read / deposited / celeris / relion / celeris_all / relion_all): bgal 6.82 / 2.09 / 1.02 / 1.04 / 0.58 / 0.60; t20s 2.19 / 4.24 / 1.43 / 1.54 / - / -; calhm1 1.58 / 1.14 / 0.89 / 1.26 / 0.82 / 1.08; apof 0.12 / - / 0.12 / 1.48 / 0.12 / 1.46; apof_k3 2.89 / 1.25 / 1.04 / 1.23 / 0.94 / 1.07; bgal_k3 1.35 / - / 0.98 / 1.18 / 0.91 / 1.02; apof_eer 0.75 / 0.78 / 0.72 / 2.70 / 0.70 / 2.34; apof_f4 1.81 / 0.58 / 0.88 / 2.44 / 0.88 / 2.10.

Defects of Celeris's rule in its own estimate (new / old): bgal 2,606 / 2,606, t20s 354 / 354, calhm1 12,471 / 12,470, apof 0 / 0, apof_k3 163,694 / 163,694, bgal_k3 12 / 12, apof_eer 12 / 12, apof_f4 13,541 / 13,535.
Estimate times (s, celeris set / all): bgal 678 / 2,000, t20s 1,118 / -, calhm1 652 / 924, apof 283 / 281, apof_k3 2,339 / 2,661, bgal_k3 2,869 / 2,866, apof_eer 475 / 338, apof_f4 342 / 468.

As good as the reference (part 2 rule): bgal: none; t20s: ; calhm1: none, celeris, relion, relion_all; apof: ; apof_k3: ; bgal_k3: ; apof_eer: ; apof_f4:  (arms listed = not as good).


apof_eer, celeris_all split_seed 2 (cluster job 97707, job 040): 2.114 Å, primary band 0.840 (first run 2.099 Å, 0.862), within
the case's floors (0.054 Å / 0.043).

## Reading

- Held-out fixed pattern (the gains alone; RELION's gains are the same files as before): RELION's gain leaves more pattern
  than Celeris's on 6 of 8 cases (calhm1, apof, apof_k3, bgal_k3, apof_eer, apof_f4; 1.18 - 12.7 x) and the same on bgal
  and t20s, as in the earlier runs. From all movies: 6 of 7 more, bgal the same. On the null case and both EER sets
  RELION's gain leaves more pattern than no correction (apof 0.12 -> 1.48 %, apof_eer 0.75 -> 2.70 %, apof_f4 1.81 ->
  2.44 %); Celeris's leaves the null case at 0.12 % and lowers both EER sets (0.72, 0.88 %).
- Maps, relion vs celeris: similar on all 8 cases and on all three pairs of each (|d_res| 0.001 - 0.075 Å against
  floors 0.05 - 0.242 Å, |d_band| <= 0.009 against floors 0.01 - 0.043).
- As good as the reference (the case's floors, as gain-vs-relion.md applies them): every estimate on every case; no gain
  fails on bgal (+0.143 Å, band -0.043). By part 2's fixed rule (0.05 Å / 0.01) on calhm1 only celeris_all passes, as
  the deposited arm (3.230 Å) is 0.06 - 0.13 Å finer than the other arms there.
