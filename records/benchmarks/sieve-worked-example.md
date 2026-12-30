# Sieve: kept sets against all particles and random subsets

**Provenance.** Transcribed, not recomputed, from the message of commit 689028581 (cherry-picked from a
development-branch commit). The per-run files were not kept: every number here is stated in a commit message;
no archived run output. Reproduction: scripts/sieve_eval.py runs these arms (one run per arm).

The comparison behind the worked example of the Sieve wiki page ("Keep the particles that carry the map"). Each set
was refined by the same Refine3D from the input refinement's poses and half maps and scored against a deposited model
by the mean map-model FSC in the top band. A random subset of the kept size shows what fewer particles alone do.

Source: the message of commit 689028581, which added the Sieve job and the script
`scripts/sieve_eval.py` that runs these arms (all particles, the sieve's kept set, a random set of the same size and
half counts, and MapScore's kept set). The values below are copied from that message; the per-run files were not kept.
One run per arm, no repeats. Runs on a GPU cluster.

## Data

| Data set | Particles in | Input resolution | Model |
|---|---|---|---|
| beta-galactosidase, EMPIAR-10204 | 30k | 2.82 Å | PDB 6CVM |
| CB1-Gi, EMPIAR-10288 | 91k | 4.23 Å (cFAR 0.45) | PDB 6N4B, placed by a FitModel docking |

## Values stated in the commit message (resolution / mean map-model FSC in the top band)

| Data set | Arm | Particles | Resolution | Map-model FSC |
|---|---|---|---|---|
| beta-galactosidase | all | 30k | 2.775 Å | 0.739 |
| | sieve (`choose` best) | 18,424 | 2.745 Å | 0.749 |
| | random | 18,424 | 2.842 Å | 0.680 |
| | MapScore | 24,550 | 2.789 Å | 0.732 |
| | sieve (`choose` smallest) | 11,314 | 2.810 Å | 0.728 |
| | random | 11,314 | 2.954 Å | 0.616 |
| CB1-Gi | all | 91k | 4.171 Å | 0.375 |
| | sieve (`choose` best) | 40,370 | 4.175 Å | 0.372 |
| | sieve, `keep_views` | 29,362 | 4.165 Å | 0.381 |
| | random | 40,370 | 4.338 Å | 0.292 |
| | random | 29,362 | 4.468 Å | 0.239 |
| | MapScore | 76,629 | 4.256 Å | 0.337 |

The message also states that the real-space correlation in the mask (CC_mask) of the sieved maps is lower:
0.938 against 0.951 (beta-galactosidase) and 0.806 against 0.857 (CB1-Gi).
