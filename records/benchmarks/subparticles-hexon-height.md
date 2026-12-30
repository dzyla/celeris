# SubParticles: the height correction on the adenovirus hexon

**Provenance.** Transcribed, not recomputed, from the message of commit fa80cc764. Every number here is stated in a
commit message; no archived run output. No shipped script reproduces them; they were SubParticles jobs on EMPIAR-10455.

The wiki page docs/wiki/subparticles.md cites this run. The numbers are copied from the message of the commit that
measured them (fa80cc764); nothing was recomputed. The full localized-reconstruction run on every downloaded particle
of the entry is in record symmetry-tools (records/benchmarks/symmetry-tools.md, section M3).

Data: EMPIAR-10455 (human adenovirus type 26, box 1,200 pixels at 1.31 Å per pixel, imported RELION poses in I1,
EMD-8471 binned 2 as the map), hexon 1 as the part, 3,000 particles: 180,000 sub-particles in a 192-pixel box; one
RTX 5090. Corrected masked FSC 0.143 of the localized reconstruction (interpolated value in brackets).

| Height correction | Subtracted | FSC 0.143 |
|---|---|---|
| $s = +1$ | yes | 3.87 Å (3.815) |
| none | yes | 4.12 Å (4.09) |
| $s = -1$ | yes | 4.49 Å (4.47) |
| $s = +1$ | no | 3.87 Å (3.814) |
