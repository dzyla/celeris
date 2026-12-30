# AmyloidInitialModel on tau paired helical filaments (EMPIAR-10230)

**Provenance.** Transcribed, not recomputed, from the development note on the AmyloidInitialModel job (an internal
note, not part of the release) and the messages of commits 38f9bc44f (the job and its first tau run) and 68a07e47c
(the re-run after the held-out crossover fix), 2026-11-08. The commit messages state only the 150 micrographs, the
crossover (780 Å; EMD-0259 776 Å), the pseudo-2<sub>1</sub> screw (2.375 Å / 179.452°), the first refinement's 4.39 Å
and the re-run's 780 Å and −1.0962°; every other value is from the development note. The run projects were not kept;
no archived run output. No shipped script reproduces them; the runs were AmyloidInitialModel and Refine3D jobs on
the data below.

Question: does the amyloid initial model from 2D class averages (AmyloidInitialModel) find the crossover and
cross-section of a public amyloid, and does a helical refinement from it reach the deposited fold?

Data: EMPIAR-10230 (tau filaments, 507 dose-weighted micrographs at 1.15 Å/px, with the authors' PHF and SF segment
lists); the 150 micrographs with the most deposited segments. Reference: EMD-0259 (PHF; deposited screw 2.37 Å /
179.45°, crossover 776 Å), read at its header pixel size (1.04 Å). Truth for the picks: our segments within 30 Å of a
deposited PHF segment. Code: the development version of 2026-11-08 that introduced the job, and its re-run on the same
day after the held-out crossover search was changed (each half of the classes fitted alone from three starts, the same
at every crossover). One GPU.

## Steps and results (first run)

1. Picking. The bar tracer at a 120 Å width kept 15 % of the deposited PHF segments and 77 % of the SF ones (a PHF is
   80 Å wide at its crossover and about 150 Å between). At 160 Å with the threshold lowered to 3: PHF 59 %, SF 86 %
   (77,111 segments; 31,170 within 30 Å of a deposited PHF segment).
2. Layer lines (Class2D of 38,038 short segments, 30 classes, spectra at 3.5 Å): the meridional line at 1 / 4.77 Å
   stands out (z 554); the index lists rises of 4.75 - 4.79 Å with twists of 20 - 27° (C5 / C6). The PHF twist (−1.1°,
   or 179.45° at 2.37 Å) is not among the candidates: its layer lines lie at multiples of 1 / 1,550 Å, finer than the
   1 / 589 Å sampling.
3. The C1 route (workflow *Filament segments to helical symmetry*) on the PHF-like short classes (23,688 segments):
   ab initio C1 14.0 Å, C1 refinement 10.9 Å, the symmetry search's best 2.683 Å / 179.94°; the refinement queued from
   the index's best lattice (1.017 Å / 111.6°) reached a nominal 9.2 Å without an amyloid in the map.
4. AmyloidInitialModel on the long-box Class2D of the 31,170 PHF segments (24 classes, 23 used; segments
   extracted in 768-pixel boxes binned to 256 pixels, 3.45 Å/px): crossover 780 Å, twist −1.096° per 4.75 Å, pseudo-2<sub>1</sub> 2.375 Å / 179.452° (deposited 2.37 Å /
   179.45°: 776 Å), 2 min. The in-sample score was flat from 750 to 850 Å; the held-out score peaked at 780 Å. The
   cross-section against EMD-0259's central 12 Å slab: correlation 0.39 / 0.57 at 12 / 20 Å (phase-randomised control
   0.22 / 0.33), an elongated two-lobed density. The class averages fit the deposited cross-section's projections
   worse than this one's (0.66 vs 0.75 at 15 Å).
5. Helical Refine3D of the 31,170 short PHF segments from step 4's map, no poses, screw fixed: C1 4.75 Å / −1.096°
   5.35 Å in 4.6 min; pseudo-2<sub>1</sub> 2.375 Å / 179.452° 4.39 Å in 4 min. The central section of both maps shows
   the two C-shaped protofilaments of EMD-0259 (correlation 0.42 / 0.47 at 8 Å, best over turns, shifts and mirror).
   Against EMD-0259: FSC 0.143 at 5.3 / 4.9 Å, 0.5 at 20 / 19 Å. With `helical_search` on, the rise walked along
   rise / twist = constant (4.75 → 1.2 Å in the C1 round, 2.375 → 1.41 Å in the pseudo-2<sub>1</sub> round).

## Re-run with the changed held-out search

Crossover 780 Å, twist −1.0962° (held-out score 0.9614 / 0.9617 / 0.9615 at 750 / 780 / 800 Å, 0.952 / 0.954 at
650 / 950 Å; spread over the starts 0.0002), 7.5 min. Cross-section against EMD-0259 0.39 / 0.57 at 12 / 20 Å
(control 0.22 / 0.33). Refinement from it, screw fixed: C1 5.35 Å, pseudo-2<sub>1</sub> 4.91 Å; against EMD-0259 FSC
0.143 at 5.2 / 4.9 Å and 0.5 at 20 / 19 Å; central-section correlation 0.43 / 0.47 at 8 Å.

Not done: CTF refinement, polishing and a refinement to the published resolution.
