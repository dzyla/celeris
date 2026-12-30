# FSC parity with relion_postprocess, at the release commit

What: the FSC-parity part of the correctness suite (records/benchmarks/correctness-suite.md, "FSC parity")
measured again on refinements made at the release commit: the job's unfiltered half maps and its mask, relion_postprocess
with three random seeds, against Celeris's RELION-style curve and resolution. Rule: within one shell of RELION's
resolution.

Code: 44a067e5b (release) for every map and for the measurement. Scripts:
`<development scripts>/tierc/parity.sh` (driver), `fsc_parity.py`. RELION 5.0.1 (commit f6d3ad),
`relion_postprocess --auto_bfac --autob_lowres 10 --random_seed 1|2|3` (randomisation from FSC 0.8, default). Data file:
`records/data/tierc-m19-fsc-parity.json` (both curves per case).

Cases (public data): p1 and p2, Refine3D on EMPIAR-10204 (beta-galactosidase, the 24 movies of the RELION tutorial, D2;
p1 box 256 at 1.2445 Å, p2 box 384 at 0.885 Å; record tierc-r52-optics); p3, Refine3D at defaults and p4, Reconstruct
at p3's poses, on EMPIAR-10081 (HCN1, C4; box 256 at 1.3 Å); p5, helical Refine3D from C1 poses on TMV (box 180 at
1.8272 Å; record tierc-r74-helical-starts).

| Case | RELION, 3 seeds (Å) | Celeris, RELION style (Å) | Celeris, reported (Å) | Mean difference of the curves | |
|---|---|---|---|---|---|
| p1 | 2.896 - 2.923 | 2.923 | 2.92 | 0.0019 | pass |
| p2 | 2.905 | 2.905 | 2.90 | 0.0024 | pass |
| p3 | 3.739 | 3.739 | 3.74 | 0.0034 | pass |
| p4 | 3.782 | 3.782 | 3.78 | 0.0030 | pass |
| p5 | 3.654 | 3.654 | 3.70 (interpolated 3.654) | 0.0000 | pass |

Five of five pass. On p5 the two curves agree to four decimals in every shell (the map's FSC stays high to Nyquist, so
neither program randomises inside the band that sets the crossing). The earlier suite's fifth case was an older helical
map with a small mask whose crossing RELION itself placed at 6.85-8.66 Å over ten seeds; the release-commit helical map
has no such ambiguity.

Old -> new (correctness-suite table): p1 3.01 / 3.01 / 3.01 / 0.0013 -> 2.896-2.923 / 2.923 / 2.92 / 0.0019;
p2 2.90 / 2.90 / 2.90 / 0.0019 -> 2.905 / 2.905 / 2.90 / 0.0024; p3 3.78-3.83 / 3.78 / 3.78 / 0.0014 -> 3.739 / 3.739 /
3.74 / 0.0034; p4 3.96 / 3.96 / 3.96 / 0.0016 -> 3.782 / 3.782 / 3.78 / 0.0030; p5 8.02-8.22 / 6.71 / 9.14 / 0.0194 fail
-> 3.654 / 3.654 / 3.70 / 0.0000 pass; summary "4 of 5 pass" -> "5 of 5 pass".
