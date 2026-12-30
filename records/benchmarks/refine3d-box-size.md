# Refine3D: the extraction box of beta-galactosidase

**Provenance.** Transcribed, not recomputed, from the result table of the run's development note (an internal
benchmark note, not part of the release; the code at commit ead41b4b), whose per-chain result file is archived
in the development repository. No shipped script reproduces the chain; it was a sequence of Extract, Reconstruct,
CtfRefine, Polish and Refine3D jobs on EMPIAR-10204.

The wiki page docs/wiki/refine3d.md cites this test. The numbers are copied from the result table of the run (code
at commit ead41b4b); nothing was recomputed.

Data: EMPIAR-10204 (beta-galactosidase, the RELION tutorial's 24 movies, 0.885 Å per pixel, D2), 7,418 particles; one
processing chain per extraction box: Extract (re-centred), Reconstruct, CtfRefine, Reconstruct, Polish, Refine3D (D2,
from the same poses and start reference). Half-map FSC 0.143 in one common mask; map-model FSC against the deposited
model docked once, over 3.6-2.9 Å; the original half sets / re-split half sets.

| Box (pixels) | Box (Å) | Half-map FSC 0.143 | Map-model FSC 0.5 | Map-model FSC, 3.6-2.9 Å | Refine3D time |
|---|---|---|---|---|---|
| 240 | 212 | 2.83 / 2.83 Å | 2.863 / 2.869 Å | 0.7140 / 0.7128 | 48 s |
| 320 | 283 | 2.75 / 2.78 Å | 2.796 / 2.798 Å | 0.7623 / 0.7627 | 90 s |
| 384 | 340 | 2.72 / 2.76 Å | 2.787 / 2.786 Å | 0.7620 / 0.7625 | 147 s |
| 450 | 398 | 2.71 / 2.75 Å | 2.783 / 2.782 Å | 0.7660 / 0.7653 | 198 s |
