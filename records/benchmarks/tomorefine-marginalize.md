# Subtomogram refinement with pose marginalisation (`marginalize`): HIV-1 CA

**Provenance.** Transcribed, not recomputed, from the message of commit 51a003711. Every number here is stated in a
commit message; no archived run output. No shipped script reproduces them; they were TomoRefine3D jobs on EMPIAR-10164.

Question: does inserting each particle over its local pose posterior (TomoRefine3D `marginalize`) improve a refinement
on real data?

Source: the values below are copied from the message of the development commit that measured them (commit 51a003711).
Nothing was re-run for this page.

Data: EMPIAR-10164 (HIV-1 CA-SP1, the tilt series of the RELION 5 tutorial), refined at bin 1 from 8 Å, scored by the
mean half-map FSC between 4.5 and 3.5 Å in RELION's FSC mask (mask_fsc.mrc).

| arm | mean FSC 4.5-3.5 Å |
|---|---|
| hard search (default) | 0.196 |
| whole-grid posterior, mean carried on (`marginalize` 27) | 0.175 |
| whole-grid posterior, best grid point carried on (`marginal_pose` map) | 0.204 |

Time per iteration with `marginalize`: 2.4 to 2.7 times that of the hard search.
