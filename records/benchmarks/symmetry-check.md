# Refine3D symmetry check: centring a C1 start map before the frame search (T20S picks)

**Provenance.** Transcribed verbatim, not recomputed, from the messages of commits e83e4a0a3 and d5b200028. Every
number here is stated in a commit message; no archived run output. Reproduction: the false-alarm check with
scripts/symframe_eval.py; the T20S runs were Class2D / Refine3D jobs.

The symmetry wiki page quotes these runs. Their numbers are copied verbatim from the text recorded with the code that
produced them (development commits e83e4a0a3 and d5b200028, 2026-11-26; abbreviations as written: A = Å). Data: T20S
proteasome picks (public tutorial data) classified in C1 and refined in D7; the false-alarm check used
scripts/symframe_eval.py on maps of public benchmark data sets.

## The failure (e83e4a0a3)

> A C1 class map 4.6 - 8.5 px off the box centre (T20S picks classified in C1, then refined in D7) was framed about a
> wrong axis by the rotation-only search (n-fold 0.58 - 0.62 below its control 0.64 - 0.69) and refined to 3.9 - 4.5 A,
> map-model FSC 0.5 at 13 - 17 A, against 2.7 A / 2.8 A for the runs whose maps were centred.

## With the check (e83e4a0a3)

> [The] three failed refinements, rerun: 2.71 / 2.69 / 2.76 A, map-model FSC 0.5 2.79 / 2.79 / 2.85 A (the good runs
> 2.69 - 2.74 / 2.79 - 2.81). False alarms (scripts/symframe_eval.py, 13 good maps - D2, D7, C4, C8, C3 starts and
> refined maps - each as is and turned / moved up to 4 px three times): 0 of 52; smallest margins 0.66 (n-fold) and
> 0.38 (2-fold); rotation-only would have failed 15 of 52.

## Re-checked after fixes (d5b200028)

> [The] three failed D7 refinements 2.71 / 2.69 / 2.76 A, map-model FSC 0.5 2.785 / 2.789 / 2.851 A (as before the
> fixes); false alarms 0 of 96 (24 good maps x as is + 3 turns: 52 before + 44 on 11 more maps, C4 / D2, margins >=
> 0.86 / 0.89); the 3 bad maps hold after centring.
