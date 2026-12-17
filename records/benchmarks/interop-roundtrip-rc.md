# Interoperability round trips at the release candidate (R18)

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

The three real-data arms of `interop-roundtrip-2026-12.md` run again, unchanged, with the release branch's code
(the 0.4.0 release candidate d69c56e0b): same inputs, same arguments, same pass rules (the amended reconstruction rule included).
Script `scripts/interop_roundtrip.py` at that commit; RELION 5.0.1 `relion_reconstruct` as the RELION oracle.
Machine: the workstation, one RTX PRO 4000 Blackwell (the arm c03 on the CPU, as in the first run). Data:
`records/data/interop-roundtrip-rc-2026-12-13.json` (the three records; paths not kept, anonymous cases).

## Results

Every measured value is the first run's, to the digits recorded, except one maximum (cryoSPARC export of i01, rotation
2.37e-5 -> 2.43e-5 deg). The checks all pass as before.

| Arm | Check | First run | Release candidate |
|---|---|---|---|
| c03 (RELION origin, 5,245 particles) | exports paired | 5,245 / 5,245 | 5,245 / 5,245 |
| | .star: rotation max, shift, defocus, images | 1.4e-5 deg, 0, 0, identical | 1.41e-5 deg, 0, 0, identical |
| | .cs: rotation max, shift max, defocus max | 2.8e-5 deg, 3e-7 A, 5e-7 A | 2.80e-5 deg, 2.8e-7 A, 5.0e-7 A |
| | relion_reconstruct of the export vs of the original | cc 0.99997, outer FSC 0.9999 | cc 0.99997, outer FSC 0.9999 |
| | vs RELION's half-map sum: relion_reconstruct / Celeris Reconstruct | 0.888 / 0.895 | 0.888 / 0.895 |
| | Celeris vs relion_reconstruct; oracle mirrored | 0.945; 0.392 | 0.945; 0.392 |
| i01 3D (cryoSPARC origin, 4,000 of 47,846) | exports paired | 4,000 / 4,000 | 4,000 / 4,000 |
| | .star: rotation max, shift max, defocus max | 1.6e-5 deg, 2.4e-6 A, 5e-7 A | 1.56e-5 deg, 2.4e-6 A, 5.0e-7 A |
| | .cs: rotation max | 2.37e-5 deg | 2.43e-5 deg |
| | per-shell FSC to cryoSPARC's half maps, Celeris vs relion_reconstruct of the export | within 0.01 in every shell | the same values |
| | real-space cc vs the half-map sum: Celeris / relion_reconstruct of the export | 0.695 / 0.779 | 0.695 / 0.779 |
| i01 2D (49 cryoSPARC classes; Celeris K 20, 15,000 particles) | cryoSPARC's averages vs evaluate_cs rebuild, median cc | 0.778 | 0.778 |
| | Celeris classes vs rebuild of its .cs / .star export, median cc | 0.850 / 0.880 | 0.850 / 0.880 |
| | FRC 0.143 of the rebuilt halves (.cs / .star) | 9.9 / 8.2 A | 9.86 / 8.17 A |

Times (workstation, not controlled): c03 267 s on the CPU (first run 742 s), i01 3D 300 s (721 s), i01 2D 743 s
(625 s; Celeris Class2D 344 s vs 299 s).

## Reading

The round trips are unchanged at the release candidate: poses within 3e-5 deg, shifts and defocus within 5e-7 A
(the main text's bounds; largest values 2.80e-5 deg and 5.0e-7 A, c03's cryoSPARC export), images identical, and the
exported .star reconstructs in relion_reconstruct to the original's map (cc 0.99997).
