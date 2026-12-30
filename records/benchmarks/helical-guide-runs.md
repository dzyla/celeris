# Helical guide: runs on TMV, MAVS and a type IVb pilus, as recorded at the time

**Provenance.** Transcribed verbatim, not recomputed, from the messages of the development commits named in each
section and one code comment (f9b45d54c, celeris/jobs_refine3d.py). The projects were not kept: every number here is
stated in a commit message, with two exceptions: the section "Pose search of a helical start from C1 poses" is that
code comment, and the 1,000-movie pilus map's values come from the shipped data file
records/data/pilus-vs-emd60902-rc.json; no other archived run output. No shipped script reproduces them; scripts/helical_rerun_chain.py
re-runs a chain of finished jobs of a kept project, which these runs no longer have. The reproducible high-resolution
TMV run is records/figures/renders/NOTES_tmv.md.

The helical user guide quotes these runs. Their projects are not kept; what is left is the text recorded with the code
that produced them. Each section below copies that text verbatim (abbreviations as written: A = Å, deg = °), with the
development commit and its date. Public data sets: TMV EMPIAR-13339 (deposited map EMD-55006), MAVS EMPIAR-10031
(EMD-6428), type IVb pilus EMPIAR-13411 (EMD-60902). The reproducible high-resolution TMV run is recorded separately in
records/figures/renders/NOTES_tmv.md.

## Helical refinement, C1 and lattice starts (48f48aad0, 2026-11-01)

> TMV (EMPIAR-13339, 11.6k segments): at 1.83 A/px from the C1 poses (22 s) FSC vs EMD-55006 0.5 at Nyquist, 0.92 at
> 4 A with the refined symmetry (1.3997 A / 22.036 deg from three starts; the deposited map's own 1.399 / 22.035) vs
> 4.28 A for the C1 map symmetrised by hand; from the lattice start 0.84 at 4 A; a featureless cylinder does not
> converge.

## Helical 2D classification (43a610f5e, 2026-11-03)

> TMV K30, 14,078 segments, RTX 5090: class axes 0.8 deg from x (median; 13.3 without the prior), 23 A layer line
> 333x / 425x (median / weighted, same 200 A mask) vs 332x / 379x, 71 s vs 76 s.

## Refinement from a featureless cylinder (81905d78a, 2026-11-02)

> Refine3D helical_lock_iters 8 (12 A) from a cylinder or lattice start. FSC vs deposited map at 4 A: TMV 11,582
> segments cylinder 0.06 -> 0.83, twice (17 -> 3.65 A), lattice 0.815 -> 0.825 (n_iter 15 -> 22, 165 -> 335 s). MAVS,
> 100 movies: cylinder 30 A without the join; 72,796 segments 3.83 A (Nyquist 3.78), + CtfRefine x 2 3.25 A, EMD-6428
> FSC 0.5 4.2 A, 3J6J map-model 4.2 A, refined 5.05 A / -101.20 deg.

## Several random starts (388d1a0a4, 2026-11-08)

> TMV EMPIAR-13339 (14,071 segments, micrographs' CTF, RTX PRO 4000): 3 starts (seeds 0-2 / 3-5) gave one map each
> (FSC 0.99-1.00 among the starts), EMD-55006 masked FSC at 4 A 0.836 / 0.824 vs 0.852 for one start; 740-860 s vs
> 282 s for one start (the joined phase is most of a run).

## Symmetry from scratch: index, search, workflow (ca6aa14a6 and 8e51d9a9e, 2026-11-07)

ca6aa14a6:

> Measured on TMV (EMPIAR-13339, 13,186 segments): 82-87 s from the 2D classes; the 8 A C1 map's lattice point
> 22.41 A / -7.56 deg (16 x the screw) refined, then 1.399 / 22.05 chosen of 253 fine candidates, refined to 1.3998 A /
> 22.036 deg; FSC vs EMD-55006 at 8 / 6 / 4 A 0.77 / 0.75 / 0.76 (helical refinement after 3 CTF refinement rounds:
> 0.76 / 0.74 / 0.75). MAVS (EMPIAR-10031, 11,711 segments): C1 map 14.9 A, lattice route from the index's 5.02 A /
> 101.3 deg -> 5.04 / 101.25, 5.2 A in 225-229 s; FSC vs EMD-6428 0.86 / 0.61 at 8 / 6 A. Index: TMV truth ranked 2nd
> (same pitch as the 1st), MAVS 1st on the classification's spectra.

8e51d9a9e:

> The 8 A C1 search is not deterministic run to run (1.856 / 29.18 or 11.51 / 0.53 deg); the second had passed "the
> map resolves the rise" and refined a wrong map.

## Candidate symmetries decided by trials (aa6c32f99, 2026-11-13)

> An index of layer lines does not always rank the true lattice first: on TMV the 50 / 3 lattice (1.3696 A / 21.604
> deg) came before the true 49 / 3 one, and a refinement from it reported the same 3.65 A (FSC to EMD-55006 0.10 at
> 8 A). [...] TMV trials: mean fit 0.281 / 0.309 / 0.281, the true lattice continued and refined to 1.3999 A / 22.036
> deg. [...] Six TMV route repeats ended at the deposited symmetry.

## The wrong-screw warning (cf509ecad, 2026-11-27)

> The warning "the helical symmetry may be wrong" (plain cFAR < 0.5, beyond the isotropic null) fired on right maps:
> the panel's MAVS map (EMPIAR-10031, 6,060 segments, 4.38 A, correct by the docked model) at cFAR 0.33, and every TMV
> refinement of the [high-resolution TMV] rerun chain at 2.18 - 2.42 A (FSC 0.5 to 6SAE 2.19 A) at 0.36 - 0.49 (13 maps).
>
> Every helical Refine3D of the TMV / MAVS / type IVb pilus reruns and the panel's MAVS (read-only), cFAR about the
> axis: wrong lattices 0.00 - 0.27 (pilus 92 deg 0.09 - 0.27, plain 0.07 - 0.26; TMV 50 / 3 0.18, plain 0.18; two
> wrong coarse screws 0.00) - all still warned; right lattices that refined 0.57 - 0.99 (panel MAVS 0.57, TMV [high-resolution rerun] chain
> 0.84 - 0.87, MAVS 91,725 segments 0.81 - 0.95, pilus 0.94 - 0.98, TMV null controls at 7 A 0.70 - 0.89) - none
> warned [...]. Lost: one wrong pilus map, symmetry held 1 deg off (plain 0.47, about the axis 0.59); missed by both: a
> 93.3 deg one (0.57 / 0.68) and wrong lattices at 6 - 7 A.

## Type IVb pilus refinements (e9f3698bc, 2026-11-11; db291c59b, 2026-12-11)

e9f3698bc:

> Starts within 1 deg of the twist reach 8.001 A / 94.571 deg (deposited 8.014 / 94.553), 2.48 A, FSC 0.5 vs
> EMD-60902 2.59 A; 2.5 deg off and the 86 deg lattice stay on their own lattice at 2.80 A (cFAR 0.22 / 0.35 vs 0.70,
> vs EMD 43 / 25 A); the symmetry held at the index's 93.61 deg reports 2.56 A but agrees with EMD-60902 only to 13 A.

db291c59b:

> the pilus lattice-start result was not reproduced by a rerun on a copy of its segments (92.15 deg, 2.86 Å); the
> 1,000-movie run from the layer-line index's start (8.001 Å / 94.574°, 2.06 Å, FSC 0.5 against EMD-60902 at 2.24 Å)
> stated beside it

That is, a rerun on a copy of its segments did not reproduce the lattice-start result. The guide states the 1,000-movie
run from the layer-line index's start beside it.

The 1,000-movie map: records/data/pilus-vs-emd60902-rc.json (2.06 Å, 809,282 segments; its FSC 0.5 against EMD-60902 in the job's mask is stated there as 2.09 Å).

## Limiting the views searched, TMV (9735b2dcc, 2026-11-08)

> TMV helical (11,557, earlier branch of this code, RTX 5090): tilt range 15 2.328 A; range 30 + sigma 5 2.326; + limit
> 75 2.328; limit 80 2.326 A, FSC vs EMD-55006 at 4 A 0.753 / 0.753 / 0.753 / 0.756.

## Pose search of a helical start from C1 poses (f9b45d54c, 2026-12-09; code comment in celeris/jobs_refine3d.py)

> from the poses as they were, the first iteration's halves held 21.604 deg (50 subunits in 3 turns instead of 49),
> refined to 1.374 A / 21.604 deg, 2.43 A reported, FSC 0.5 against EMD-55006 at 27 A in the helical mask; with the
> screw held at the stated values 8.9 A; with this search (first iteration at 30 A) 1.3993 A / 22.036 deg, 3.45 A
> (Nyquist at 1.71 A/px), FSC 0.5 against EMD-55006 3.4 A in the helical mask, 209 s vs 165 s

## FilamentNet on TMV (e36bd03d1, 2026-12-02)

> TMV (EMPIAR-13339), 236 micrographs, 12,284 segments of a helical refinement made from the bar tracer's own picks
> (its recall against them is 1 by construction, its precision at most ~0.66), 58 filaments checked by eye on 17
> micrographs; FilamentNet trained on 21 of that refinement's filaments on 6 other micrographs, ten random seeds:
> default settings 0.89 (0.86 - 0.92) of the refined segments, 0.91 (0.84 - 0.96) of the checked filaments at
> precision 0.94, 6.2 of 7 crossings; trace_positives off 0.91, 0.93 (0.89 - 0.97) at 0.94, 6.5; the bar tracer 0.92 at
> 0.97, 7 of 7.
