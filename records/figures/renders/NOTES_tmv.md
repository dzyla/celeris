# TMV at ~2 A: reproduction attempt and figures (2026-11-17)

Data: EMPIAR-13339 (TMV), 242 motion-corrected micrographs at 0.9136 A/px (MotionCtf bin 2 of the deposited
0.4568 A/px images), held on the workstation only. References: EMD-55006 (0.642 A/px, 512^3) and PDB 6SAE (one coat
protein subunit + 3 nt RNA, TMV in water, 1.9 A; a different data set). Code: repository HEAD 2397d412. All compute in
a copy of an existing project (the original projects untouched); jobs below are numbered in that copy.

## Verdict

In one sentence: the earlier 2.06 A map came from half sets that put overlapping segments of one filament in
both halves (the InitialModel split before the 2026-11-07 fix); with filament-wise half sets the same data and route
give 2.18 A, the reproducible result. (The earlier run's own inputs are gone, so this rests on the same route
and data reproducing 2.06 A exactly with the leaked split and 2.18 A without it; see the caveat below.)

**Not reproduced as a gold-standard number.** The documented route (re-extract, helical Refine3D, CtfRefine x 3,
Ewald, CtfRefine with fitted optics, Refine3D) on the same data set reaches **2.18 A** (corrected masked FSC 0.143,
shell rule; 2.165 A interpolated) and stays there through every later step. The earlier **2.06 A (2.05 A
interpolated)** is reached exactly - 2.06 A / 2.047 A - when the same particles and poses are refined with half sets
split per segment instead of per filament, i.e. overlapping segments of one filament in both halves. That is how
InitialModel split filament segments before 2026-11-07 (jobs.filament_half_of docstring: "TMV: 298 filaments", the FSC
inflated, every downstream refinement inherited it). The earlier 2.06 A run is dated 2026-11-04, before that fix; in
the arm here Celeris's validation reports exactly "compromised: 298 groups of touching filaments ... have segments in
both half sets". So the most likely explanation of the 2.06 A is a leaked half-set split, not Ewald or the optics.

Caveat on the explanation: the inputs of the earlier run no longer exist (its project was deleted by 2026-11-06; commit
aab77bcb says so), so this is the same pipeline on the same data, not on the same segments or poses. The earlier run
had 11,557 segments from an older tracer; this one has 13,125 (13,186 picked, duplicates removed). The 2026-11-05 repeat
(2.333 / 2.318 / 2.428 A, same project, so the same leaked halves) is not explained by this; it is reported here as
recorded.

Best reproducible map: job 100 (Refine3D, Ewald -1, 2.18 A, gold standard verified). The figures show it.

## What produced 2.06 A (from the commit history; the project is gone)

- f16f54b5 (2026-11-04): "the Ewald + fitted-optics route (... 108: 11,557 segments, 2.06 A corrected masked FSC, 2.05
  interpolated; FSC 0.5 vs EMD-55006 2.30 A, vs 6SAE 2.29 A)".
- ae02ee2f (2026-11-04): chain 083 -> 084 (CtfRefine) -> 085 (helical Refine3D, 2.33 A); Reconstruct at 085's poses
  flat 2.32 -> `ewald` +1 2.24 A (first side-band weights, ctf^2 / 2); Refine3D with ewald +1 2.24 A.
- a071625f (2026-11-04): CtfRefine on the TMV chain, in-sample optics gain 0.069 % (0.084 % with fit_even), held out
  z 5.9 / 4.7 - below the then 0.1 % rule, applied in the 2.06 A run.
- Order: binned helical Refine3D (1.83 A/px) -> Extract 0.91 A/px box 360 -> helical Refine3D (7.3 A, micrograph
  CTF) -> CtfRefine +-6000 A -> 2.95 -> CtfRefine -> 2.34 -> CtfRefine -> 2.33 -> Refine3D ewald +1 2.24 -> CtfRefine
  with beam tilt / trefoil / anisotropic magnification / even aberrations, applied -> Refine3D ewald +1 2.06 A. A round
  fitting defocus only stayed at 2.24 A. pad 1, ~2 min per refinement.
- Recorded checks: mean FSC vs EMD-55006 over 3-2.3 A 0.668 -> 0.690 -> 0.699; vs 6SAE over 2.3-2.0 A 0.327 -> 0.382
  -> 0.404 (flat 2.33 / Ewald 2.24 / optics 2.06).
- 2026-11-05 repeat in the same project (f502e05a, new side-band weights): off / +1 / -1 2.333 / 2.318 / 2.428 A.

## This run (scripts: tmv_route.py, tmv_arms.py, tmv_fits.py, tmv_eval.py)

Start: binned helical Refine3D of the copied project (1.83 A/px, 3.70 A, rise 1.39953 A, twist -22.03619 deg: this
map has the mirrored hand, so the Ewald sign that fits it is -1, the earlier run's +1). Every Refine3D: preset
"Helical refinement from C1 poses" (helical_start map, helical_search on), rise / twist from the job before, pad 1,
C1 about the axis, n_iter 10. CtfRefine rounds 1-3 with `optics_apply` threshold (the 0.1 % in-sample rule the earlier
chain ran with); round 1 with the preset "Wide defocus search (micrograph CTF far off)".

| job | step | FSC 0.143 (interp.) A | EMD 3-2.3 | EMD 2.3-2.0 | 6SAE 3-2.3 | 6SAE 2.3-2.0 | 6SAE FSC 0.5 A | Q |
|---|---|---|---|---|---|---|---|---|
| 087 | Extract 0.9136 A/px, box 360, 13,186 segments (23 duplicates) | | | | | | | |
| 088 | Refine3D from the binned poses | 2.42 (2.411) | 0.747 | 0.305 | 0.555 | 0.236 | 2.47 | 0.648 |
| 089 | CtfRefine wide (micrographs moved 89 A rms; optics applied: in-sample 0.168 %, held out z -1.36) | | | | | | | |
| 090 | Refine3D | 2.18 (2.167) | 0.837 | 0.528 | 0.636 | 0.418 | 2.22 | 0.688 |
| 091 | CtfRefine (21 A rms; optics applied 0.106 %, held out z -2.78) | | | | | | | |
| 092 | Refine3D | 2.18 (2.165) | 0.831 | 0.530 | 0.635 | 0.425 | 2.22 | 0.689 |
| 094 | CtfRefine (15 A rms; optics 0.065 %, not applied); ewald_check: -1 (C1 recs flat / +1 / -1 3.055 / 3.077 / 3.046 A) | | | | | | | |
| 095 | Refine3D (= the earlier 2.33 A step) | 2.18 (2.164) | 0.825 | 0.523 | 0.634 | 0.426 | 2.22 | 0.689 |
| 096 | Refine3D ewald -1 (the check's sign) | 2.18 (2.164) | 0.829 | 0.550 | 0.649 | 0.460 | 2.19 | 0.695 |
| 097 | Refine3D ewald +1 (wrong sign for this hand) | 2.19 (2.190) | 0.757 | 0.399 | 0.578 | 0.310 | 2.42 | 0.669 |
| 098 | Refine3D ewald off (same inputs) | 2.18 (2.166) | 0.814 | 0.515 | 0.633 | 0.425 | 2.22 | 0.689 |
| 099 | CtfRefine + fit_spherical / astig4 / tetrafoil on 096: in-sample 0.095 %, held out -0.34 % z -3.20: not applied | | | | | | | |
| 100 | Refine3D ewald -1 (route's last map; the figures) | 2.18 (2.165) | 0.826 | 0.554 | 0.647 | 0.459 | 2.19 | 0.695 |
| 103 | defocus-only CtfRefine 102 -> Refine3D ewald -1 | 2.18 (2.165) | identical to 100 (099's optics were not applied either) | | | | | |
| 113 | arm: 099's optics forced on (optics_apply threshold, min gain 0) -> Refine3D ewald -1 | 2.18 (2.167) | 0.824 | 0.556 | 0.648 | 0.463 | 2.18 | 0.695 |
| 115 | arm: 100 again with pad 2 | 2.18 (2.165) | | | | | | |
| 105 / 107 | arm: Reconstruct (C1, no screw) at 100's poses, halves by filament / random | 3.02 (2.996) / 2.91 (2.901) | | | | | | |
| 109 | arm: Refine3D ewald -1 from 107's random halves (validation: compromised, 298 filament groups in both halves) | **2.06 (2.047)** | 0.850 | 0.594 | 0.668 | 0.502 | 2.11 | 0.712 |

Times: ~75-80 s per Refine3D, 85-96 s per CtfRefine (with its ewald_check) on an RTX PRO 6000 Blackwell (shared
machine, GPU ledger); the whole route 37 min wall.

Columns: EMD = mean FSC of the half-map average against EMD-55006 after voltools.align_maps (hand checked: flipped in
every case), resampled to the deposited grid, in a soft cylinder of radius 90 A over the central 60 % of the box.
6SAE = FitModel (global search, one copy, hand checked; cc 0.68-0.71 mirrored vs 0.15-0.17 as is) into each map; FSC of
the mirrored half-map average against the model map inside a 3 A model mask; Q = FitModel's mean Q. These are my
measurements; the earlier records' masks are not recorded, so compare the columns between rows here, not with the
earlier 0.668-0.699 / 0.327-0.404. EMD-55006 comes from the same EMPIAR images, so its FSC is not independent of the
images' noise; 6SAE is.

Findings:
- The micrographs' CTF is now close to right: the first unbinned refinement reached 2.42 A (earlier 7.3 A), and the
  CtfRefine rounds moved micrographs by 89 / 21 / 15 A rms (earlier median |ddf| 1022 / 135 / 28 A).
- Resolution plateaus at 2.18 A from the second refinement on; the corrected FSC is ~0.1 over 2.1-2.0 A (noisy).
  Directional FSC 1.85-2.40 A (median 2.17 A); local resolution median 2.28 A.
- Ewald with the right sign (-1 for this hand) does not move the 0.143 crossing but raises the model band 2.3-2.0 A
  0.425 -> 0.460 and the EMD band 0.515 -> 0.550; the wrong sign lowers them to 0.310 / 0.399. The earlier Ewald
  finding holds; the earlier 2.33 -> 2.24 A shift does not appear here.
- Fitted optics: the held-out test rejects them in every round here (z -1.4 to -3.2); forcing them on changes nothing
  (113 vs 100). The earlier run's optics step (+0.18 A) does not reproduce.
- Random (per-segment) half sets: 2.06 A, and the half-map average also scores higher against 6SAE (0.459 -> 0.502)
  and EMD-55006 (0.554 -> 0.594). So the leaked split changed the refinement itself (presumably by aligning to the
  inflated resolution), not only the reported number; but its FSC is not a valid resolution, and the map was not used.
  Not pursued further (the alignment band would be tuning on this test case).
- FitModel `morph: refine` into 100 (job 122): cross-validation flagged overfitting (free CC 0.747 -> 0.716, Q 0.695
  -> 0.688), so the figures use the rigid fit (job 118): cc 0.695, CC_mask 0.862, Q 0.695 (expected 0.688), map-model
  FSC 0.5 2.24 A (masked), 0.143 1.89 A, atom inclusion 0.95, Ramachandran favoured 97.4 %, clashscore 3.6 (the
  deposited model, rigid).
- viewshot.py was used unchanged except, on the workstation copy, its sys.path line reads the code folder from
  CELERIS_CODE (the script sat outside the repository there).

## Figures

Both rendered with the dashboard viewer (viewshot.py, headless Chromium, ANGLE over EGL on the workstation's GPU),
progressive path tracing (256 samples), matte: graphics `{rtRoughness: 1, rtReflectivity: 0, specular: 0,
rtEnvironment: 1.3, rtLightSize: 0.35}` (+ `exposure: 0.15` for the map), outlines `#0E1014`, white background. Only
PNGs were brought back; compose_tmv.py lays them out with Atkinson Hyperlegible Next.

**tmv_map.png** - map of job 100, mirrored to the right hand (voltools.flip_hand on z, as FitModel's
map_fitted_into), unsharpened (map_nomask), level 2 sigma, size 384.
- Shown: the 100 subunits whose centres lie within +-70 A of the box centre (about six turns), cut out with a 3.5 A
  mask around the rigidly fitted 6SAE subunit copied by the refined screw (rise 1.39842 A, twist +22.036 deg in the
  right hand; the sign chosen by correlation with the map: cc 0.237 vs 0.035). The cut along subunits avoids loose
  pieces at a planar cut.
- Colour: ice cyan #3CCFE0; RNA in the map kind colour #de6fb6 through `map_by_model` (radius 2.5 A) with an RNA-only
  model (236 copies of the 3 nt) coloured per residue (customColors).
- (a) side view; (b) end-on view: the RNA spiral at ~40 A radius between the subunits.
- Specs: spec_tmv_f_side2.json, spec_tmv_f_end2.json; colours through `--js` (customColors to #de6fb6 for every
  residue), `--rt 256`, 1000 x 1000 CSS px at scale 2, trimmed.

**tmv_detail.png** - the sharpened map of 100 (B -32.8 A^2), mirrored, as a transparent surface (transparency 0.8)
at 2.4 sigma, zoned 2.2 A around the shown residues; the 6SAE subunit (rigid fit 118) moved by the helical screw to the
box centre (its fitted copy sat at the box edge), Mg and waters left out.
- Carbons: protein amber #F2B33D, RNA pink #de6fb6 (tmv_detail_colours.js; residues 0-153 protein, 154-156 RNA).
- (a) Trp17 (residues 16-18; Q 0.73). (b) the RNA G4-A5-A6 with the protein residues within 3.5 A of A5 (Val119,
  Ala120; RNA Q 0.71-0.72). Camera: residue R:5, span 21 A, turn [0, 225, 0].
- Specs: spec_tmv_fd2_trp.json, spec_tmv_fd2_rna.json (model path = the centred subunit file in the project's figs/),
  with transparency 0.8.
- Two path-traced passes per panel, same camera (framed on the residue, independent of the map), alpha-composited
  untouched, no pixel edits: (1) surface + sticks (spec_tmv_fd2_*.json, transparency 0.8); (2) the same model alone
  against an empty map of the same box (one voxel 1, rest 0; level 0.5; transparent background;
  spec_tmv_fd2_*_sticks3.json), laid over (1) so the carbons keep their full colour. Pass (2) is drawn against an
  empty map because with the real map, at any level, the viewer drew a thin line from the map beside the A6 sugar (gone
  with the empty map); the sticks' footprint is otherwise pixel-identical (Trp panel: same 124,149 px; RNA panel: the
  same minus that line's 601 px).
- Label positions from locator renders of the same view (non-traced): the labelled residue green, all others magenta,
  its pixels' extent; labels set beside them (compose_tmv.py LAB, in the renders' 1800 px coordinates). tmv_detail
  locator colours: tmv_detail_colours.js with TARGET = residue indices (17 Trp17; 154 / 155 / 156 G4 / A5 / A6; 119
  Val119).

Caption numbers to use: 13,125 segments, helical Refine3D with Ewald correction, 2.18 A (corrected masked FSC 0.143);
map-model FSC 0.5 against 6SAE 2.19 A (in the 3 A model mask), Q 0.695.

## Second version (2026-11-17, the rt-quality tracer)

**tmv_map.png** - the same specs, colours, level and views, re-rendered with the current tracer (viewshot.py `--rt 1024
--rt-quality poster`, graphics matte only: rtRoughness 1, rtReflectivity 0, specular 0; studio lights, filmic tone,
denoised), 1,000 x 1,000 CSS px at scale 2, RNA pink through `--js` customColors as before; laid out by compose_tmv.py
unchanged. Traced: yes, 1,024 of 1,024 samples in each panel (viewshot.py's check of the export's report), 42-45 s on an
RTX PRO 4000 Blackwell. Against the first version: the same picture with a more even light (no blown flat faces, the
grooves between subunits shaded by the key light's shadow rather than darkened overall).

**tmv_detail.png** - reworked (longer stretches, contour where the main chain is continuous): one path-traced render
per panel, the transparent surface and the sticks in the same render (the tracer now draws a transparent map; the
first version was two passes composited).
- Map: the sharpened map of 100 (B -32.8 A^2), mirrored, at 1.8 sigma (0.01182; rmsd over the shown cube), transparency
  0.7, zoned 2.8 A around the shown residues (the viewer's smooth zone weights), pieces inside the zone smaller than 5 %
  of its largest removed in the page's copy (`--dust 0.05`); no outlines (with outlines the see-through surface's
  silhouette lines came from the raster depth and doubled the torn edges). Same settings in both panels: spec_tmv_site.json.
- Model: the rigid 6SAE fit (job 118) moved to the box centre (as before); carbons amber (protein) / #de6fb6 (RNA),
  element colours otherwise.
- (a) the helix Leu76-Thr89 (14 residues, mean Q 0.73), seen side-on (tmv_site.py `--orient strands` search, replay
  250,30,2.090), span 30 A. (b) the RNA G4-A5-A6 with Asp116 and Val119 between the bases (both within 3.5 A of the
  RNA), replay 0,190,1.434 (the `spread` search), span 26 A. Mean Q of 115-127 in this fit 0.76.
- Tracer: poster preset (2 bounces, denoiser 0.5), studio lights, 1,024 samples; traced: yes, 1,024 of 1,024 in both
  panels (tmv_site.py prints TRACED from the export's report and exits 3 otherwise). 2,000 x 2,000 px each.
- Script: tmv_site.py (bgal2_site.py with `--carbons`: carbon colour per residue index range) through a wrapper:
  `tmv_site.py PROJECT spec_tmv_site.json OUT --res LIST --focus RES --replay AX,AY,ROLL --span S --zone 2.8 --rt 1024
  --dust 0.05 --carbons "154:#f2b33d,999:#de6fb6"`; labels from `--locate` renders of the same views, laid out by
  compose_tmv2.py (Celeris Figure Sans, thin leader lines).
- Checked at 100 %: main chain continuous along the helix, side chains enclosed, carbonyls visible; at 1.8 sigma and a
  2.8 A zone the see-through surface's silhouettes are slightly ragged (the tracer's stochastic transparency), much
  less than at 5 sigma / 2.0 A on beta-gal, so the single traced render was kept rather than the two-pass composite.
  Tried and dropped: the RNA with all 8 residues within 3.5 A (Gln36, Thr89, Arg112, Asp115, Asp116, Val119, Ala120,
  Ser123) - too crowded in every view; a 14-residue helix seen down its axis (side chains overlap).
- Caption numbers unchanged (2.18 A, 13,125 segments, map-model FSC 0.5 2.19 A, Q 0.695).


2026-11-17, last fix: tmv_detail.png re-rendered with the dust rule shared with bgal_detail_final.png (pieces under
50 A^3 removed inside the zone plus the one-voxel rule; NOTES_bgal2.md "Last fixes"), bgal2_site.py `--dust 0.05
--dust-a3 50 --carbons "154:#f2b33d,999:#de6fb6"`, same cameras, 1,024 of 1,024 samples in both panels (traced: yes).
