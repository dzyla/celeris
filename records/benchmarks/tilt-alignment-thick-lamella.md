# Tilt-series alignment of a thick lamella without gold: TomoAlign against IMOD (EMPIAR-10988 TS_027)

This page holds the measurement that the release notes cite for the known issue "Tilt-series alignment of a thick
lamella without gold". It follows records/benchmarks/tilt-alignment-progressive-vs-imod.md (same series, same
downstream chain) with the alignment that TomoAlign `auto` chooses in this release. The full record is kept with the
project's internal records.

## Set-up

Series: EMPIAR-10988 TS_027, a thick lamella without gold beads (49 tilts). One project: TomoMotionCtf; IMOD's deposited
alignment (.xf) imported rigid and with per-view magnification; TomoAlign `auto` (its choice here: the progressive
engine); template-matching picks made in the frame of IMOD's alignment with magnification. Each arm is one alignment;
the same picks are triangulated into its frame, extracted (bin 2, box 192, crop 96) and refined (TomoRefine3D C1 from
EMD-3228, 8 iterations), 964 particles. Score: mean half-map FSC 60-20 Å (the earlier record's band; its noise is about
0.03 between reruns). The deposited TS_027 has an .xf only, so IMOD's tilt angles are the nominal ones.

## Results

| Arm (Celeris with one part of IMOD's alignment) | Band FSC 60-20 Å | Δ vs Celeris | Interpolated resolution (Å) |
|---|---|---|---|
| TomoAlign `auto` (progressive) | 0.4949 | 0 | 23.11 |
| IMOD rigid (deposited .xf) | 0.5282 | +0.033 | 22.58 |
| IMOD with per-view magnification | 0.5515 | +0.057 | 22.41 |
| IMOD's shifts, Celeris's angles | 0.5409 | +0.046 | 22.52 |
| IMOD's angles and rotations, Celeris's shifts | 0.4847 | -0.010 | 22.92 |
| IMOD's across-axis shift component | 0.5247 | +0.030 | 22.71 |
| IMOD's along-axis shift component | 0.5010 | +0.006 | 22.96 |
| IMOD's shifts at abs(tilt) < 20° | 0.5308 | +0.036 | 22.64 |
| IMOD's shifts at 20-40° | 0.4996 | +0.005 | 22.74 |
| IMOD's shifts beyond 40° | 0.4964 | +0.002 | 22.93 |
| Celeris + IMOD's magnification as a warp | 0.5123 | +0.017 | 22.78 |

Per-tilt difference, Celeris minus IMOD rigid, after the gauge (the best 3D shift of the volume removed): rms along /
across the tilt axis 2.31 / 2.67 Å at |tilt| < 20°, 2.63 / 2.64 Å at 20-40°, larger beyond 40°; a smooth function of
the tilt angle (across the axis -4.5 to -5 Å at -2° to +4°, +6 to +7 Å at -42° to -36°). The in-plane rotations differ
by at most 0.054°.

## Reading

TomoAlign is behind IMOD with per-view magnification by 0.057 in band FSC (about twice the record's noise) and behind
IMOD rigid by 0.033, on one series. All of the loss is in the per-tilt shifts, across the tilt axis and at low tilts
(the images with the lowest dose and the most high-resolution signal); with IMOD's shifts the Celeris angles do
slightly better than IMOD's own rigid alignment (0.541 against 0.528). Per-view magnification is a smaller, separate
gain (+0.017), and TomoAlign does not fit it. A global pass over all tilts after the progressive engine, measured as a
research arm (not part of this release), closed the gap on this series (0.5803-0.5819) while keeping the other lamella
of the earlier record (TS_026) at its value.

## Repeat at 1cfcef747 (records/data/tilt-alignment-thick-lamella-044.json)

Two runs of the same chain on TS_027 at 1cfcef747 (0.4.4): LSF 96959, one RTX A5000 on a node shared with other
jobs; campaign rows 104 and 105 (`tomo_align_engines.py` with `--engines auto,progressive` and with
`--engines contours,features,bundle,auto`). The picks (TomoPick's null cut-off, 964 particles) are those of the TS_027
run of record tilt-alignment-progressive-vs-imod at the same commit. The IMOD-part exchange arms of the table above
(IMOD's shifts or angles with Celeris's, the shift components, the tilt ranges, the magnification warp) were not run, nor
were the gold-bead arms of Table S1 row 105.

| Arm | Band FSC 60-20 Å | Resolution (Å; interpolated) |
|---|---|---|
| TomoAlign `auto` (progressive), both runs | 0.4933 | 23.11 (23.00) |
| IMOD rigid (deposited .xf) | 0.5294 | 23.11 (22.59) |
| IMOD with per-view magnification | 0.5514 | 23.11 (22.36) |
| contours engine alone (row 105 run) | 0.1711 | 35.95 (35.07) |
| features engine alone | 0.1635 | 38.06 (36.32) |
| bundle engine alone | 0.1794 | 32.35 (32.30) |

The three arms shared with the table above agree with it within 0.002 in band FSC (0.4949 / 0.5282 / 0.5515) and equal
the TS_027 column of tilt-alignment-progressive-vs-imod's repeat; the patch-based engines alone are far behind on this
thick lamella. The exchange arms (rows of the table above after the first three) remain those of this page's run.

## Exchange arms at 44a067e5b (0.4.4; records/data/tilt-alignment-thick-lamella-swaps-044.json)

The whole table above, the exchange arms included, rerun at the release code 44a067e5b: two fresh runs (a, b) of
`scripts/tomo_align_engines.py --engines auto --swaps auto` on TS_027 (LSF 97160, one RTX 4500 Ada on a node shared
with other jobs; bundle <development scripts>/tomo044/lamella.sh). Each run makes its own TomoMotionCtf, TomoAlign `auto`, IMOD
imports, template-matching picks in the frame of IMOD with magnification (964 particles in every arm), and the same
extraction and refinement for every arm as above. The exchange arms are made by `--swaps`: IMOD's rigid shifts taken
into Celeris's gauge (best 3D shift of the volume removed) and swapped in whole, by component (across / along the tilt
axis, the axis being the image of the volume's y axis under Celeris's matrices) or by |tilt| range; the angles arm
takes IMOD's tilt and in-plane angles with Celeris's shifts in IMOD's gauge; the magnification arm adds imod_mag's
per-view warps to Celeris's alignment.

| Arm (Celeris with one part of IMOD's alignment) | Band FSC 60-20 Å, run a / b | Δ vs Celeris | Interpolated resolution (Å), a |
|---|---|---|---|
| TomoAlign `auto` (progressive) | 0.4916 / 0.4916 | 0 | 23.06 |
| IMOD rigid (deposited .xf) | 0.5295 / 0.5295 | +0.038 | 22.58 |
| IMOD with per-view magnification | 0.5510 / 0.5514 | +0.059 | 22.39 |
| IMOD's shifts, Celeris's angles | 0.5414 / 0.5414 | +0.050 | 22.48 |
| IMOD's angles and rotations, Celeris's shifts | 0.4819 / 0.4819 | -0.010 | 22.93 |
| IMOD's across-axis shift component | 0.5323 / 0.5323 | +0.041 | 22.60 |
| IMOD's along-axis shift component | 0.5042 / 0.5046 | +0.013 | 23.01 |
| IMOD's shifts at abs(tilt) < 20° | 0.5330 / 0.5330 | +0.041 | 22.58 |
| IMOD's shifts at 20-40° | 0.5008 / 0.5008 | +0.009 | 22.76 |
| IMOD's shifts beyond 40° | 0.4899 / 0.4899 | -0.002 | 23.06 |
| Celeris + IMOD's magnification as a warp | 0.5081 / 0.5081 | +0.017 | 22.89 |

All arms: 964 particles, 23.11 Å at the shell crossing. The two runs agree within 0.0004 in band FSC (the earlier
record's "about 0.03 between reruns" was measured on an older code; at this commit the chain repeats to 0.0004).
Per-tilt difference, IMOD rigid minus Celeris, after the gauge: rms across / along the tilt axis 2.67 / 2.31 Å at
|tilt| < 20° (19 tilts), 2.64 / 2.63 Å at 20-40° (20), 4.05 / 5.14 Å beyond 40° (10); in-plane rotations differ by at
most 0.054°. Celeris against IMOD with magnification after the gauge: 4.61 Å rms, 9.14 Å at most (rigid IMOD: 4.38 /
8.78 Å). TomoAlign `auto` chose the progressive engine in both runs (166.0 / 171.7 s on this card, shared node).

Reading at this commit: as in the first table, the loss sits in the per-tilt shifts (IMOD's shifts with Celeris's
angles +0.050; IMOD's angles with Celeris's shifts -0.010), in the across-axis component (+0.041 against +0.013 along)
and in the low tilts (+0.041 below 20°, +0.009 at 20-40°, -0.002 beyond 40°); the magnification warp adds +0.017.
