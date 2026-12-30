# Refine3D: the automatic mask of a small particle grown until the mask correction no longer sets the crossing

**Provenance.** Transcribed, not recomputed, from the messages of commits 0d3481d44 and 15ff57692. Every number
here is stated in a commit message; no archived run output. No shipped script reproduces them; they were Refine3D
jobs on EMPIAR-10250.

The wiki page docs/wiki/masks-sharpening.md cites this run. The numbers are copied from the messages of the commits
that measured them (0d3481d44, which added the growth, and 15ff57692, which fixed its trigger); nothing was recomputed.

Data: EMPIAR-10250 (haemoglobin, 64 kDa, 20,000 particles, box 192 at 1.117 Å per pixel, a 214 Å box, C1). Refine3D at
its defaults, started from the deposited model PDB 6NBC low-passed to 20 Å; three replicates, identical to 0.02 Å. The
dynamic automatic mask holds about 2 % of the box. Map-model FSC against 6NBC.

| Mask | Reported resolution | Map against 6NBC, FSC 0.5 / 0.143 |
|---|---|---|
| automatic mask, not grown | 11.29 Å | 10.23 / 8.52 Å |
| automatic mask, grown (commit 15ff57692) | 7.94 Å | 10.07 / 6.68 Å |

Controls (commit 15ff57692; default Refine3D): beta-galactosidase (EMPIAR-10204, 3,980 particles, box 450, D2) 3.11 Å
with and without the growth, which never triggered; CB1 (EMPIAR-10288, binned to box 64 at 3.87 Å per pixel, 101,000
particles) 7.99 Å, never triggered.
