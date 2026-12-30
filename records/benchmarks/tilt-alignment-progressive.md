# Tilt-series alignment: progressive projection matching against AreTomo2 (split held-out test, 2026-11-14)

Record of the comparison quoted in the preprint (supplement Table reimpl, row "Progressive tilt-series alignment"; S6
"In development"), docs/wiki/tomoalign.md and docs/results.md. Artifact:
`records/data/tilt-alignment-progressive-2026-11-14.json` (arguments through
`scripts/public_record.public_arguments`; no paths). Nothing was rerun for this record: the per-series values are read
from the score file of the original runs (2026-11-14 / 15), which is now also in the project archive.

Case ID (public data cited by the preprint): T1 = EMPIAR-11983 (FIB-milled lamellae, no gold), 48 tilt series, stacks
at 5.47 A/px.

## What was compared

- **Split held-out test.** Each series' tilt images are cut into two folds of stripes across the tilt axis. Every arm
  aligns each fold on its own stripes only (the images outside them filled with the kept pixels' mean) and is scored by
  the feature hold-out (tomo_quality.feature_holdout) on the features in the other fold's stripes: each tilt predicted at
  compact 3D objects (480 found in the arm's own tomogram) from the reconstruction of the other tilts and correlated
  with its own image, band 80-40 A. Series score = mean of the two folds; higher is better.
- **Arms.** progressive = TomoAlign `engine` progressive with the thickness it estimates (slab FWHM + 300 A);
  given = progressive with the thickness AreTomo2 was given; AreTomo2 = AreTomo2 on each fold (`-AlignZ` the lamella's
  thickness, `-TiltAxis 84.4 1`, `-Sart 20 5`, `-Patch 0 0`); auto = TomoAlign `engine` auto with the project
  alignment job's settings (the contours / features engines).
- **Code.** The progressive arms ran a Celeris working tree of 2026-11-14 19:52, between b9b44931 and 69ca5df3
  (69ca5df3 commits the engine change; the snapshot's files match neither commit exactly). The auto arm ran an earlier
  working tree of the same day. The AreTomo2 version was not recorded in the run files; the one AreTomo2 build on the
  cluster (<work dir>/software/aretomo2_src, binary built 2026-11-14 00:20 from git 01e7219 = v1.1.2-3-g01e7219,
  unchanged since) prints "AreTomo2 version 1.1.3" (`--version`); checked 2026-12-27.

## Summary (paired over the series both arms scored)

| comparison | n | medians | first higher | Wilcoxon signed-rank p (normal / exact) | sign test p |
|---|---|---|---|---|---|
| progressive vs AreTomo2 | 47 | 0.0494 / 0.0485 | 24 | 0.4212 / 0.4278 | 1.0 |
| AreTomo2 vs auto | 47 | 0.0485 / 0.0424 | 43 | 2.3e-7 / 7.0e-9 | 2.8e-9 |
| progressive vs given thickness | 47 | 0.0494 / 0.0500 | 31 (1 tie) | 0.0327 / - | 0.0259 |

- No difference was detected between the progressive engine and AreTomo2 (p 0.42). Both are well above auto's engines.
- The estimated thickness scored above the given one on 31 of 47 series, although the median of the given arm is higher.
- TS_046 has no score in the progressive and auto arms (one fold was not aligned); it is left out of their pairs. Over
  all scored series the medians are AreTomo2 0.0479 (48), given 0.0488 (48), progressive 0.0494 (47), auto 0.0424 (47). The
  preprint's 0.0485 is AreTomo2's median over the 47 paired series.

## Per series

Tilts per fold and AreTomo2's `-AlignZ` (px at 5.47 A) for each fold; scores are the two-fold means.

| series | tilts (f0 / f1) | AlignZ (f0 / f1) | progressive | AreTomo2 | given thickness | auto |
|---|---|---|---|---|---|---|
| NAV_189 | 24 / 24 | 219 / 219 | 0.0805 | 0.0827 | 0.0804 | 0.0772 |
| NAV_195 | 22 / 22 | 201 / 201 | 0.0418 | 0.0398 | 0.0458 | 0.0382 |
| TS_041 | 41 / 41 | 365 / 365 | 0.0313 | 0.0350 | 0.0318 | 0.0231 |
| TS_042 | 38 / 38 | 272 / 272 | 0.0445 | 0.0464 | 0.0433 | 0.0393 |
| TS_043 | 41 / 41 | 214 / 214 | 0.0922 | 0.0895 | 0.0927 | 0.0865 |
| TS_044 | 41 / 41 | 308 / 308 | 0.0395 | 0.0373 | 0.0367 | 0.0272 |
| TS_045 | 26 / 26 | 288 / 288 | 0.0262 | 0.0379 | 0.0361 | 0.0249 |
| TS_046 | 30 / 29 | 365 / 365 | - | 0.0132 | 0.0202 | - |
| TS_047 | 41 / 41 | 365 / 365 | 0.0302 | 0.0289 | 0.0244 | 0.0273 |
| TS_048 | 38 / 38 | 306 / 306 | 0.0367 | 0.0318 | 0.0316 | 0.0271 |
| TS_049 | 41 / 41 | 333 / 333 | 0.0528 | 0.0492 | 0.0500 | 0.0524 |
| TS_050 | 41 / 41 | 358 / 358 | 0.0453 | 0.0474 | 0.0456 | 0.0424 |
| TS_051 | 37 / 37 | 252 / 252 | 0.0816 | 0.0783 | 0.0783 | 0.0733 |
| TS_052 | 40 / 40 | 281 / 281 | 0.0722 | 0.0731 | 0.0688 | 0.0715 |
| TS_053 | 41 / 41 | 365 / 365 | 0.0376 | 0.0381 | 0.0352 | 0.0236 |
| TS_054 | 37 / 37 | 312 / 312 | 0.0449 | 0.0468 | 0.0476 | 0.0382 |
| TS_055 | 41 / 41 | 343 / 343 | 0.0360 | 0.0392 | 0.0356 | 0.0327 |
| TS_056 | 40 / 40 | 391 / 391 | 0.0389 | 0.0377 | 0.0403 | 0.0316 |
| TS_057 | 36 / 36 | 374 / 374 | 0.0365 | 0.0360 | 0.0329 | 0.0320 |
| TS_058 | 36 / 36 | 365 / 365 | 0.0301 | 0.0346 | 0.0278 | 0.0252 |
| TS_059 | 34 / 34 | 365 / 365 | 0.0227 | 0.0271 | 0.0238 | 0.0215 |
| TS_060 | 32 / 32 | 297 / 297 | 0.0433 | 0.0411 | 0.0408 | 0.0360 |
| TS_061 | 36 / 36 | 365 / 365 | 0.0410 | 0.0418 | 0.0400 | 0.0389 |
| TS_062 | 37 / 37 | 259 / 259 | 0.0584 | 0.0590 | 0.0584 | 0.0562 |
| TS_063 | 27 / 27 | 274 / 274 | 0.0625 | 0.0627 | 0.0621 | 0.0600 |
| TS_065 | 32 / 32 | 368 / 368 | 0.0404 | 0.0453 | 0.0446 | 0.0421 |
| TS_067 | 40 / 40 | 302 / 302 | 0.0849 | 0.0994 | 0.0881 | 0.0866 |
| TS_068 | 41 / 41 | 356 / 356 | 0.0819 | 0.1122 | 0.0727 | 0.0488 |
| TS_069 | 37 / 37 | 365 / 365 | 0.0314 | 0.0330 | 0.0299 | 0.0162 |
| TS_079 | 41 / 41 | 213 / 213 | 0.0638 | 0.0624 | 0.0630 | 0.0561 |
| TS_080 | 41 / 41 | 263 / 263 | 0.0507 | 0.0498 | 0.0501 | 0.0444 |
| TS_081 | 41 / 41 | 258 / 258 | 0.0520 | 0.0485 | 0.0517 | 0.0448 |
| TS_082 | 41 / 41 | 291 / 291 | 0.0565 | 0.0583 | 0.0561 | 0.0558 |
| TS_083 | 41 / 41 | 297 / 297 | 0.0502 | 0.0499 | 0.0508 | 0.0491 |
| TS_084 | 41 / 41 | 356 / 356 | 0.0404 | 0.0384 | 0.0401 | 0.0338 |
| TS_085 | 41 / 41 | 229 / 229 | 0.1119 | 0.1165 | 0.1119 | 0.1159 |
| TS_086 | 41 / 41 | 272 / 272 | 0.0945 | 0.0943 | 0.0940 | 0.0976 |
| TS_087 | 39 / 39 | 231 / 231 | 0.0619 | 0.0600 | 0.0595 | 0.0647 |
| TS_090 | 36 / 36 | 307 / 307 | 0.0553 | 0.0528 | 0.0542 | 0.0472 |
| TS_092 | 36 / 36 | 296 / 296 | 0.0283 | 0.0273 | 0.0282 | 0.0260 |
| TS_094 | 35 / 35 | 332 / 332 | 0.0494 | 0.0532 | 0.0500 | 0.0324 |
| TS_095 | 38 / 37 | 365 / 365 | 0.0291 | 0.0307 | 0.0294 | 0.0191 |
| TS_096 | 38 / 38 | 287 / 287 | 0.0341 | 0.0333 | 0.0340 | 0.0314 |
| TS_098 | 36 / 36 | 228 / 228 | 0.1052 | 0.1082 | 0.1032 | 0.0995 |
| TS_099 | 41 / 41 | 247 / 247 | 0.1006 | 0.1004 | 0.1003 | 0.1003 |
| TS_100 | 41 / 41 | 279 / 279 | 0.0570 | 0.0549 | 0.0566 | 0.0584 |
| TS_101 | 41 / 41 | 232 / 232 | 0.0883 | 0.0873 | 0.0876 | 0.0862 |
| TS_102 | 41 / 41 | 223 / 223 | 0.0856 | 0.0853 | 0.0859 | 0.0811 |

## Repeat at 1cfcef747: the values the manuscript cites (records/data/tilt-alignment-split-044.json)

The split held-out test of this record (its harness, folds and scorer; AreTomo2's fold alignments of this record
re-scored) at 1cfcef747 (0.4.4): cluster job 96956, one RTX A5000 on a node shared with other jobs; bundle
TBC-tomo3d/tomo (row100.sh). p values: Wilcoxon signed-rank, normal
approximation (the exact values are in the data file).

| Statement | Value |
|---|---|
| Progressive engine | aligned all 48 series (no failed fold); median 0.0479 |
| Progressive against AreTomo2, 48 series | medians 0.0479 / 0.0479, progressive higher on 28 of 48, p 0.28 |
| Same, the 47 series compared above (TS_046 left out) | 0.0486 / 0.0485, higher on 27 of 47, p 0.39 |
| AreTomo2 against the automatic choice without the progressive engine | higher on 40 of 47, medians 0.0485 / 0.0427, p 1.3e-7 (TS_046 failed in that arm) |
| AreTomo2 against the automatic choice at its defaults | higher on 35 of 48, medians 0.0479 / 0.0435, p 3.7e-5; progressive kept on 21 of 96 folds |

No difference between the progressive engine and AreTomo2 is detected, as above; the automatic choice at its defaults
stays behind AreTomo2.
