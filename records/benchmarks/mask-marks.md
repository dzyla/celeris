# mask-marks: MaskCreate domain marks against the Fab of three deposited models

`scripts/maskmarker_eval.py` on the deposited half maps of EMD-46600 (PDB 9D72), EMD-37137 (8KDI) and EMD-44734 (9BOF):
MaskCreate's mask with marks placed at fixed positions (a remove click near the Fab, one beyond its far end, both, keep
marks on each other domain, and their combinations), scored by the intersection over union (IoU) of the density the
marks took out of the mask with the density nearest the Fab chains' atoms; "domain left" = share of the Fab density
still in the mask, "rest lost" = share of the other density taken out. Two oracle rows give the best of 12 segments and
the best exclusion sphere. One run per map, CPU.

## Repeat at 1cfcef747 (mask-marks-044.json)

Cluster job 96958 (CPU, 47 s for the three maps), Table S1 row 60.

| Arm | EMD-46600 | EMD-37137 | EMD-44734 |
|---|---|---|---|
| remove far | 0.548 | 0.503 | 0.909 |
| remove near | 0.950 | 0.503 | 0.447 (marker on the main body: ignored, with a warning) |
| remove far + near | 0.983 | 0.503 | 0.890 |
| remove far + keep each | 0.548 | 0.974 | 0.911 |
| remove far + near + keep each | 0.978 | 0.975 | 0.847 |
| keep each | 0.553 | 0.000 | 0.913 |
| oracle: best 12 segments | 0.946 | 0.913 | 0.795 |
| oracle: best exclusion sphere | 0.967 (54 Å) | 0.957 (64 Å) | 0.533 (68 Å) |

Every IoU that SN19 and SN11 state (0.950, 0.548, 0.983; 0.503, 0.974; 0.909, 0.911; keep marks alone 0.000-0.913) is
reproduced to the third decimal. The editor's preview times are those of record untraced-044 (not repeated here).
