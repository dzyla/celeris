# TomoPick: measurements on public data from the development commits

**Provenance.** Transcribed, not recomputed, from the messages of commits c618acaa8 and d540adfb2 (one per
section). Every number here is stated in a commit message; no archived run output. No shipped script reproduces them.

Source: the values below are copied from the messages of the development commits that measured them (commit hash per
section). Nothing was re-run for this page.

## Filament tracing on an actin stress fibre (commit c618acaa8)

Question: how much of a manually segmented actin bundle does TomoPick's filament mode trace?

Data: CZ cryoET Data Portal dataset 10002 (RPE1 cell, stress fibre), tomogram 00004, a crop of 170 x 400 x 400 voxels at
13.48 Å, scored against its manual actin segmentation.

| settings | recall of the segmentation |
|---|---|
| defaults (automatic threshold) | 0.02 |
| `filament_bundles`, threshold 3.5 | 0.24 (segments within half a filament width: 0.43) |
| `filament_bundles`, automatic threshold (6.2) | 0.01 |

Chains of dense particles beside the bundle scored highest.

## Half sets kept through a threshold change (commit d540adfb2)

Data: the RELION 5 tutorial tilt series (EMPIAR-10164), sphere picks, TS_03's threshold changed (0.0793 to 0.08) between
two rounds. All 10,468 picks the two rounds shared had the same position, subtomogram frame and sphere, but the split
into half sets by object, made again, moved 2,611 of them to the other half set; the next refinement round, started
from the other half's poses and map, then held their images in both half maps. Since that commit a pick keeps its half
set through a threshold change.
