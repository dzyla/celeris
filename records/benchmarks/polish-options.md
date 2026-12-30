# Polish: options measured and left off

**Provenance.** Transcribed, not recomputed, from the messages of commits 0eef4ae0c, 7a56ad8a6 and c3316458e
(one per section). Every number here is stated in a commit message; no archived run output. No shipped script
reproduces them; they were Polish and Refine3D jobs on the public data named.

The wiki page docs/wiki/polish.md cites these runs. The numbers are copied from the messages of the commits that
measured them; nothing was recomputed. Map-model FSC = the mean FSC between the map and the deposited model's map over
the stated band.

## Bayesian motion model against the default tracks (commit 0eef4ae0c)

Beta-galactosidase tutorial subset (EMPIAR-10204: 24 movies, 5,126 particles, Refine3D at 3.0 Å, D2, RTX PRO 6000).
Each arm: Polish on the same refinement, then Refine3D from the same poses; map-model FSC against PDB 6CVM docked once,
mean over 4 - 2.95 Å.

| Arm | Refine3D resolution | Map-model FSC, 4 - 2.95 Å | Polish time |
|---|---|---|---|
| tracks (default) | 2.979 Å | 0.7212 | 22 s |
| bayesian | 2.962 Å | 0.7231 | 47 s |

## Frame warp (commit 7a56ad8a6)

Polish with a smooth displacement field per micrograph (warp) against Polish without it, each followed by Refine3D;
map-model mean FSC.

| Data set | Polish without warp | Polish with warp |
|---|---|---|
| beta-galactosidase (EMPIAR-10204) | 0.7390 | 0.7388 |
| T20S proteasome (EMPIAR-10025) | 0.8547 | 0.8546 |

## Per-frame defocus, `defocus_frames` (commit c3316458e)

Polish with and without per-frame defocus surfaces, then Refine3D from the same poses; map-model FSC.

| Data set | Surfaces kept | Median change over the movie | Half sets' changes, r | Map-model FSC with / without |
|---|---|---|---|---|
| apoferritin (EMPIAR-10216, 15,514 particles, Refine3D 1.95 Å; PDB 7A4M) | 73 of 190 half sets | 99 Å | 0.90 (27 micrographs) | 0.7468 / 0.7475 |
| beta-galactosidase (EMPIAR-10204, 79,066 particles, Refine3D 2.75 Å; PDB 6CVM) | 274 of 1,081 half sets | 199 Å | 0.93 (113 micrographs) | 0.6346 / 0.6346 |
