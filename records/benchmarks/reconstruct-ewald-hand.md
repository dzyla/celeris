# Reconstruct: Ewald sphere correction of both signs on a real data set

**Provenance.** Transcribed, not recomputed, from the message of commit f502e05a7. Every number here is stated in a
commit message; no archived run output. No shipped script reproduces them; they were Reconstruct jobs on EMPIAR-10204.

The wiki page docs/wiki/reconstruct.md cites this run. The numbers are copied from the message of the commit that
measured them (f502e05a7); nothing was recomputed.

Data: beta-galactosidase (EMPIAR-10204), 5,143 particles, D2, a refinement at 2.87 Å whose map has the mirrored hand.
Reconstruct at the refinement's poses, flat (no correction) and with the Ewald correction of either sign; map-model
mean FSC against PDB 6CVM over 3.5-2.8 Å.

| Arm | Resolution | Map-model mean FSC, 3.5-2.8 Å |
|---|---|---|
| flat | 2.882 Å | 0.639 |
| +1 | 2.904 Å | 0.619 |
| −1 | 2.867 Å | 0.647 |

Refine3D with `ewald` off: 2.874 Å, map-model 0.645; with `ewald` both (it chose −1, 9 s more): 2.855 Å, 0.653.
CtfRefine's Ewald check on the same particles chose −1 at a gap of 3.3 errors (`hand_z`).
