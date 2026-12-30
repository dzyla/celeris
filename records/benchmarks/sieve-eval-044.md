# Sieve against random subsets and MapScore (row 46, gate50 code)

Record: `records/data/sieve-eval-044.json` (built by `<development scripts>/recw/sieve_record.py` from the
run's own files; nothing recomputed). Commit ecf3711c9 (jobs Sieve, MapScore, Select, Refine3D; no RefineModel or
Class2D job). LSF 96519, one RTX A5000, 2026-12-24 13:00-15:12 (7,917 s). Bundle
`<development scripts>/R49_STALE1` (part sieve: `scripts/sieve_eval.py` and `cc_score.py`).

Protocol: an input refinement (Refine3D defaults from the case's start map at the run's commit); Sieve with `choose`
best (default), `choose` smallest and `keep_views`; each kept set, a random set of the same size and half counts, and
MapScore's kept set refined by the same Refine3D from the input's poses and half maps; mean map-model FSC in the band
(model docked into each arm's own map, model mask) and CC_mask (whole-box correlation of the masked maps). One run per
arm. Every set passes the duplicate rule before its half split.

| case | arm | particles | FSC 0.143 (interp.) | map-model, band | CC_mask |
|---|---|---|---|---|---|
| EMPIAR-10204 (30,000; 6CVM; 3.5-2.8 A) | input | 30,000 | 2.891 | 0.674 | 0.960 |
| | all | 29,995 | 2.887 | 0.675 | 0.960 |
| | Sieve, best (round 3) | 18,421 | 2.844 | 0.692 | 0.947 |
| | random | 18,420 | 2.925 | 0.605 | 0.956 |
| | Sieve, smallest (round 7) | 9,614 | 2.852 | 0.673 | 0.929 |
| | random | 9,614 | 3.069 | 0.513 | 0.946 |
| | Sieve, keep views (round 3) | 18,395 | 2.851 | 0.690 | 0.948 |
| | random | 18,394 | 2.978 | 0.601 | 0.956 |
| | MapScore | 23,771 | 2.894 | 0.668 | 0.957 |
| EMPIAR-10288 (90,992; 6N4B fitted; 4.5-3.6 A) | input | 90,992 | 3.684 | 0.600 | 0.859 |
| | all | 90,979 | 3.759 | 0.611 | 0.867 |
| | Sieve, best / smallest / keep views (round 0) | 90,979 | 3.757 / 3.759 / 3.757 | 0.611 | 0.867 |
| | random | 90,966 | 3.754 | 0.611 | 0.867 |
| | MapScore | 74,538 | 3.852 | 0.572 | 0.850 |

Reading: on EMPIAR-10204 the default round kept 61 % of the particles and its map agreed slightly better with the
model than that of all particles (0.692 against 0.675, one run each), whereas random subsets of the kept sizes scored
lower (0.605, 0.513, 0.601); the set of `choose` smallest (32 %) was level with all particles (0.673). On EMPIAR-10288
every rule kept all particles: the first round (77,332 particles) lowered the band mean of the half maps (0.4292
against 0.4435). MapScore kept 23,771 and 74,538 particles with lower agreement on both sets. CC_mask of the sieved map
was lower than that of all particles on EMPIAR-10204 (0.947 against 0.960) and equal on EMPIAR-10288.
