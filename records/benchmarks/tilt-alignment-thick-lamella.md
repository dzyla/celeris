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
