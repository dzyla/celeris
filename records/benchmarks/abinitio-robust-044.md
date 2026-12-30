# Held-out InitialModel start test (Table S1 row 88) at the release code

Record: `records/data/abinitio-robust-044.json` (development record: `abinitio-robust`). Harness
`scripts/abinitio_robust_dev.py run / runrefine / score`; arm N bundle `<development scripts>/spa044/s88/` (`job.sh`,
`submit.sh`, `collect.py`).

Test: 17 cases (anonymous case IDs as in the development record; none used to develop the start) x two arms x seeds 0 / 1.
InitialModel, then Refine3D from it (Live's settings), both scored by map-model FSC against the deposited model (panel
scoring; the better hand). Correct = Refine3D map-model FSC 0.5 <= 2 x its reported resolution and <= 12 A.

- Arm P: start `particles` (the default). Run at ecf3711c9 (cluster jobs 96582-96598, one job per case): InitialModel and
  Refine3D only, no Class2D and no RefineModel, so ecf3711c9 is an accepted commit for it.
- Arm N: start `classes` + `start_check` (the start chosen on development data). Its 2D classes are each case copy's
  existing Class2D / Select, an input: no Class2D runs in the test. Run at 44a067e5b: cluster job 97161 (bgal; the job was
  stopped by its owner during t20s before any t20s job was made), then 97207-97210 (`agent:spa_s88_g1`-`g4`, the
  other 16 cases, t20s again in 97210), every case copied fresh at the commit. Cards: RTX PRO 4500 Blackwell (97161,
  97209, 97210), TITAN RTX (97207), GeForce RTX 2080 Ti (97208); shared nodes, the seconds are not timings. Every case
  and seed finished (logs `S88_DONE ... fail 0`).

## Result

| | correct runs |
|---|---|
| arm P (ecf3711c9) | 18 of 34 |
| arm N (44a067e5b) | 16 of 34 |

- Cases with P wrong in both seeds: 7 (10345, 10671, 10728a, 10728r, 11884a, 12034, 12620a); N gave a correct
  map for one seed of one of them (10345 seed 1, 6.81 A).
- Correct in all four runs: 7 cases; in none: 6 (10671, 10728a, 10728r, 11884a, 12034, 12620a).

Arm N at 44a067e5b against its earlier run at ecf3711c9 (same harness and inputs): the same 16 runs correct, the same
case rescued (10345 seed 1: 6.81 A against 6.95 A), start_check's choice the same in 33 of 34 runs (11884a seed 1:
classes, before particles; wrong both times). The text's numbers (17 cases; 18 and 16 of 34; seven; seven; six) are
unchanged.

## Per run (Refine3D map-model FSC 0.5 / reported resolution in A, correct)

| case | P s0 | P s1 | N s0 | N s1 | N start chosen (s0 / s1) |
|---|---|---|---|---|---|
| bgal | 3.01 / 3.03 yes | 3.00 / 3.03 yes | 3.01 / 3.01 yes | 3.00 / 3.01 yes | classes / classes |
| hcn1 | 3.75 / 3.83 yes | 3.76 / 3.87 yes | 3.72 / 3.92 yes | 3.66 / 3.74 yes | classes / classes |
| t20s | 3.36 / 3.10 yes | 3.32 / 3.10 yes | 3.37 / 3.10 yes | 3.37 / 3.10 yes | particles / particles |
| 10025 | 2.78 / 2.69 yes | 2.78 / 2.69 yes | 2.78 / 2.69 yes | 2.78 / 2.69 yes | particles / particles |
| 10028 | 4.42 / 4.16 yes | 4.42 / 4.16 yes | 4.42 / 4.19 yes | 4.42 / 4.16 yes | particles / classes |
| 10097 | 3.55 / 3.35 yes | 3.36 / 3.26 yes | 3.40 / 3.26 yes | 3.40 / 3.22 yes | classes / classes |
| 10216 | 2.12 / 2.13 yes | 2.13 / 2.12 yes | 2.13 / 2.13 yes | 2.12 / 2.13 yes | particles / classes |
| 10345 | 22.38 / 19.37 no | 13.41 / 19.37 no | 21.93 / 18.45 no | 6.81 / 6.15 yes | particles / particles |
| 10444 | 6.57 / 3.43 yes | 6.97 / 3.32 no | 25.81 / 3.71 no | 96.25 / 3.62 no | classes / classes |
| 10671 | 13.35 / 7.86 no | 33.82 / 6.36 no | 35.42 / 12.99 no | 35.08 / 17.58 no | classes / classes |
| 10728a | 30.79 / 4.13 no | 32.98 / 4.13 no | 26.07 / 9.74 no | 17.23 / 9.43 no | classes / classes |
| 10728r | 29.40 / 4.25 no | 29.60 / 5.12 no | 14.12 / 8.16 no | 13.01 / 8.62 no | classes / classes |
| 11675r | 6.47 / 4.26 yes | 6.20 / 4.38 yes | 12.84 / 9.43 no | 20.74 / 9.15 no | classes / classes |
| 11884a | 32.79 / 18.32 no | 32.42 / 17.41 no | 48.25 / 17.41 no | 30.17 / 17.41 no | particles / classes |
| 12034 | 29.29 / 8.89 no | 15.30 / 10.99 no | 15.30 / 8.52 no | 23.06 / 8.35 no | particles / particles |
| 12620a | 28.60 / 15.73 no | 26.23 / 13.76 no | 26.99 / 14.36 no | 22.66 / 13.76 no | particles / particles |
| 12916 | 15.08 / 7.85 no | 9.12 / 6.31 yes | 23.50 / 6.64 no | 11.61 / 7.55 yes | particles / particles |
