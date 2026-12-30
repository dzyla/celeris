# CtfRefine against cryoSPARC's Global / Local CTF Refinement and RELION's CtfRefine

Question: are Celeris CtfRefine's per-particle defocus and optics fits (beam tilt, trefoil, anisotropic magnification,
per exposure group) as good as those of cryoSPARC (Global CTF Refinement + Local CTF Refinement, or the per-particle
defocus and global CTF options of its Non-uniform Refinement) and of RELION 5's CtfRefine, judged by the map they give
after the same downstream processing?

Harness: `scripts/ctfrefine_compare.py` (subcommands sim / star / arms / relion / hybrid / score / refine / resample /
collect). Record data: `records/data/ctfrefine-vs-others.json`. Anonymous case IDs; no paths.

## Protocol (written 2026-12-22 before any run of this comparison; nothing below is changed after results are seen)

### Cases and their use

- **syn** (development and recovery test): simulated particles of a synthetic atom model (no symmetry), 6,000
  particles on 60 "micrographs" of 100, box 128 at 1.0 Å/px, 300 kV, Cs 2.7 mm, white noise. Planted: beam tilt
  (0.6, -0.4) mrad, trefoil, anisotropic magnification (1.2 % along 30°, isotropic part 1.000), a defocus error per
  micrograph (sd 250 Å) and per particle about its micrograph (sd 80 Å, plus a plane across the micrograph). The star
  file carries the nominal values (the micrograph's defocus without the planted errors, no optics). Poses and half sets
  are the true ones, so only the CTF differs between arms.
- **b1** (development, real): the 24-movie tutorial chain of the cryoSPARC arm of the controlled speed comparison
  (records/benchmarks/speed-controlled-cryosparc.md, arm B): its first Non-uniform Refinement (3,657 particles, D2) is
  the common start; its Global CTF Refinement (beam tilt, trefoil; defaults) followed by Local CTF Refinement
  (per-particle defocus; defaults) is the cryoSPARC arm. Independent deposited model, band 4.0-3.0 Å. b1's protein is a
  CtfRefine development data set: b1 is used to diagnose, not to confirm. (Names removed after writing: anonymous IDs.)
- **H5, H2** (held out; IDs of records/benchmarks/localreg-heldout.md): the common start is cryoSPARC's Non-uniform
  Refinement without CTF refinement (seed 1) of the existing E1 runs; the cryoSPARC arm takes the CTF of its
  Non-uniform Refinement with per-particle defocus and global CTF refinement on (seed 1, same particles and start).
  Models and bands as that record (H5 3.7-3.2 Å, H2 4.6-3.6 Å). **H4** the same if time allows (105k particles).
  Neither set took part in choosing a CtfRefine setting.

No setting of any program is tuned on b1, H5, H2 or H4. Celeris CtfRefine runs at its defaults. cryoSPARC is not run
(existing outputs only). RELION 5.0 CtfRefine runs as its tutorial does, in three passes on the same input: (1)
anisotropic magnification; (2) beam tilt + trefoil (odd Zernike to n = 3) and 4th-order aberrations; (3) per-particle
defocus with per-micrograph astigmatism (fit_mode fpmfm, kmin 30 Å); half maps, mask and FSC from relion_postprocess
of the common start's half maps and mask.

### Arms (all at the common start's poses and half sets, in one Celeris project per case)

- R0: the start's particles as imported (no CTF refinement).
- RX: Celeris CtfRefine (defaults) on a Reconstruct of R0.
- RC: the cryoSPARC CTF (per-particle defocus and the fitted exposure-group fields), imported (relion_optics apply).
- RR: RELION CtfRefine's output star (from an export of R0's Reconstruct), imported (relion_optics apply).
- R0s (control of the export / import path): R0's export imported back unchanged; must equal R0.
- Diagnostic arms (only if Celeris is behind, run on syn / b1 first): hybrids (one program's defocus with the other's
  optics), Celeris with single families switched off.

### Downstream and metrics

1. Fixed poses: a Reconstruct per arm (no sharpening) at the common poses. Primary metric: map-model FSC band mean
   against the model docked once into R0's half-map average, in the one common mask of R0 (`soft_insert_eval.py
   score`'s cm_ columns), plus the half-map corrected FSC band mean in that mask.
2. Refinement: one Celeris Refine3D per arm, identical settings (local refinement from the common poses, symmetry
   as the start, otherwise defaults), scored the same way.
3. syn only: FSC against the true map 6-2.4 Å; per-particle defocus error against truth (rms, after removing the
   common mean); beam tilt (mrad), trefoil and magnification error against the planted values.
4. cryoSPARC's own refinements are tabled too (its no-CTF and with-CTF half maps, scored in the same mask), for
   context only: those differ in poses and regularisation.

Decision rule: Celeris is "behind" on a case when RX's map-model band mean is below RC's (or RR's) by more than 0.004
(the regression guard's tolerance) at fixed poses or after refinement. A change made to close a gap is developed on
syn / b1 only, and confirmed once on H5 / H2 at the end; a 3D default-path change also has to pass the regression
guard on all six cases.

## Results

Run 2026-12-22 / 23 on a compute cluster (LSF; CPU nodes, 8 threads; Celeris at origin/main f1e9ba52a plus this harness),
RELION 5.0 on CPU. Fixed poses: a Reconstruct per arm at the common poses and half sets. Band means of per-shell FSC;
"truth" = FSC against the true map (unmasked, synthetic case); "mm" = map-model FSC in R0's mask (real cases); "half"
= corrected half-map FSC in the same mask. Repeat noise of these Reconstructs: the export / import control R0s equals
R0 to 0.0001 on every case.

### Protocol deviations and corrections (said here, not hidden)

- **Harness error, found by the external review and corrected before any number below:** the faked start refinement
  that CtfRefine reads took its mask by the pattern `*mask.mrc`, which also matched the Reconstruct's `map_nomask`
  file; on syn, synC, b1 and H2 CtfRefine multiplied its reference halves by the unmasked map instead of the mask
  (RELION, cryoSPARC's arm and the scoring used the right mask). The first round of results (RX and every Celeris
  variant) is void. The mask is now copied by its exact name, the start jobs were repaired, and every Celeris arm below
  is a new run (label ctfm). The first synthetic band means were also a pooled band correlation, not a mean of shell
  FSCs; every number below is the shell mean.
- RELION's arm differs from its tutorial: the passes ran in the order magnification; beam tilt, trefoil and 4th-order
  aberrations; defocus, and the defocus pass used fit_mode fpmfm, which also fits a CTF B-factor and scale per
  micrograph (the tutorial's default leaves the B-factor off). The arm RRnoB (RELION's output star without its
  rlnCtfBfactor / rlnCtfScalefactor columns) is the tutorial-like reading of the same run.
- The synthetic case as first written (**syn**: each image formed periodically in its 128 px box) penalises image
  resampling, which is how Celeris applies a magnification correction (check below). **synC** (same planted values and
  seed; images formed in a 256 px box and cut to 128 px, as particles are cut from micrographs) was added and is the
  synthetic case the conclusions rest on. syn's map numbers are not reported (they came from the void first round).
- H5: the common start (cryoSPARC's Non-uniform Refinement without CTF refinement) is not usable for a fixed-pose
  comparison (below).
- H2 (held out) and the refinement-level arms of b1 did not run: after the mask correction their jobs waited for
  GPUs past this comparison's time box and were stopped. H4 was not run.
- Diagnostic arms (hybrids, oracle defocus, Celeris variants) go beyond the planned "single families off"; each is
  named where it is used.

### synC (synthetic, particles cut from a larger image): behind by default; the gap is the per-micrograph B-factor

True poses and half sets; FSC against the true map:

| arm | truth 6-4 | truth 4-3 | truth 3-2.4 | half 4-3 |
|---|---|---|---|---|
| R0 (nominal CTF, no optics) | 0.805 | 0.166 | 0.003 | 0.093 |
| RX Celeris CtfRefine (defaults) | 0.910 | 0.518 | 0.110 | 0.475 |
| RR RELION CtfRefine (fpmfm: B-factor and scale per micrograph) | 0.924 | **0.599** | **0.155** | **0.579** |
| RRnoB: RR without its per-micrograph B-factor and scale | 0.911 | 0.523 | 0.113 | 0.484 |
| Celeris, `bfactor` micrograph (z 7.9, scale z 8.9: applied; images in the box window) | 0.924 | 0.593 | 0.146 | 0.571 |
| Celeris, `image_window` box only (control of the line above) | 0.910 | 0.514 | 0.104 | 0.470 |
| Celeris, the planted optics put in place of its fit | 0.911 | 0.528 | 0.125 | 0.489 |
| Celeris, magnification without its isotropic part | 0.910 | 0.517 | 0.110 | 0.474 |
| R0 at the true defocus (no optics) | 0.893 | 0.395 | 0.019 | 0.341 |
| RR at the true defocus | 0.924 | 0.602 | 0.157 | 0.583 |
| RR at the true defocus, even aberrations zeroed | 0.925 | 0.603 | 0.164 | 0.582 |
| RRnoB at the true defocus | 0.911 | 0.527 | 0.115 | 0.489 |

("At the true defocus": the planted defocus and astigmatism taken into the star's magnification frame; with RELION's
even aberrations present their quadratic terms add to it, so only the zeroed-even row has exactly the true defocus.)

Recovery of the planted values (beam tilt (0.6, -0.4) mrad, trefoil 0.8 / -0.5 rad at 3 Å, anisotropy 1.2 % along
30°, isotropic scale 1, defocus 271 Å rms off at the start): Celeris beam tilt (0.405, -0.280) mrad, rms phase error
at 3 Å coma 0.395 rad and trefoil 0.096 rad, anisotropy 1.13 % along 30°, isotropic +0.06 %, defocus 40 Å rms about
the truth; RELION (0.452, -0.303) mrad, 0.305 / 0.072 rad, 1.12 % along 29°, defocus 38 Å rms. Both underestimate the
odd terms from a single pass against a reference reconstructed from the aberrated images (Celeris by 32 % in beam-tilt
magnitude, RELION by 25 %).

Reading: by default Celeris is 0.081 behind RELION's run at 4-3 Å. RELION's per-micrograph B-factor and scale account
for 0.076 of it (RR vs RRnoB, same run, same defocus and optics), and Celeris's own `bfactor` micrograph option (off by
default) closes the same amount (0.593; the box window alone gives 0.514, so the gain is the B-factor, not the
window). What remains (0.006 at 4-3 Å, 0.009 at 3-2.4 Å with both B-factors on; RX vs RRnoB 0.005) matches the
difference in optics recovery: Celeris with the planted optics gains 0.010. The defocus estimates are equal (40 vs 38
Å rms; the true defocus adds 0.003 to RELION's map). In this simulation the high-defocus micrographs lose more of
their delocalised high-resolution signal outside the 128 Å box; a per-micrograph B-factor down-weights them at high
resolution.

### syn (periodic images): image resampling, a simulation artefact

`ctfrefine_compare.py resample`: 300 noise-free copies of the simulated particles (3 micrographs), correlation of
spectra at 4-2.5 Å / 8-4 Å:

| | periodic (syn) | cut from a 2x box (synC) |
|---|---|---|
| resampled image vs the exact corrected image | 0.743 / 0.959 | 0.909 / 0.998 |
| CTF taken to the corrected frame vs the exact one | 1.000 / 1.000 | 1.000 / 1.000 |
| corrected image vs projection x corrected-frame CTF (Celeris's model) | 0.743 / 0.959 | 0.582 / 0.869 |
| raw image vs projection at M k x detector CTF x odd phase (magnification in the model, no resampling) | 1.000 / 1.000 | 0.585 / 0.870 |
| raw image, odd phase taken out, vs projection x detector CTF (no magnification correction) | 0.982 / 0.993 | 0.575 / 0.864 |

Resampling a box whose content wraps is not the undistorted image, so periodic images penalise correction by
resampling. For particles cut from a larger image every model fits less well (the box loses delocalised signal);
resampling then fits 0.003 below the magnification in the model and 0.007 above no correction at 4-2.5 Å for a 1.2 %
anisotropy (real data: 0.3-0.6 %). Limits of this check: the exact image keeps the particle's shift t while
resampling moves it to M^-T t (for the few-Å shifts of the simulation a phase error below 0.2 rad at 2.5 Å), and 300
particles from 3 micrographs.

### b1 (real, 3,656 particles, D2; development case)

Common start: cryoSPARC's first Non-uniform Refinement; map-model FSC against an independent deposited model.

| arm | mm 6-4 | mm 4-3 | half 6-4 | half 4-3 |
|---|---|---|---|---|
| R0 | 0.8666 | 0.6072 | 0.8453 | 0.3780 |
| RX Celeris CtfRefine (defaults) | 0.8683 | 0.6331 | 0.8578 | 0.4101 |
| RC cryoSPARC Global + Local CTF Refinement | 0.8685 | 0.6341 | 0.8579 | 0.4096 |
| RR RELION CtfRefine (fpmfm) | 0.8691 | **0.6376** | 0.8592 | **0.4165** |
| RRnoB: RR without its per-micrograph B-factor and scale | 0.8689 | 0.6369 | 0.8592 | 0.4162 |
| Celeris, `bfactor` micrograph (z 12.7, scale z 3.5: applied; box window) | 0.8685 | 0.6343 | 0.8580 | 0.4102 |
| Celeris, `image_window` box only | 0.8682 | 0.6324 | 0.8577 | 0.4089 |
| R0s (export / import control) | 0.8665 | 0.6071 | 0.8453 | 0.3780 |
| context: cryoSPARC's own refinements before / after its CTF jobs (own poses) | 0.8693 / 0.8706 | 0.6205 / 0.6474 | 0.8591 / 0.8646 | 0.3890 / 0.4278 |

Fitted values: Celeris beam tilt (-0.026, -0.107) mrad, trefoil 0.05 rad at 3.12 Å, anisotropy 0.37 % along 160°,
isotropic -0.01 %, held-out z 12.3; RELION (-0.026, -0.132) mrad, anisotropy 0.37 %; cryoSPARC (-0.043, -0.151) mrad.
Celeris is level with cryoSPARC's CTF jobs (-0.001) and 0.0045 below RELION's run at 4-3 Å (0.0038 below RRnoB):
just past the 0.004 rule against RELION on this development case. The B-factor option, applied here, adds 0.001.
Celeris's beam tilt is the smallest of the three (in magnitude 0.110 mrad vs 0.134 RELION and 0.157 cryoSPARC), as on
synC, where it underestimated the planted value most.

### H5 (real, held out): the common start is not usable at fixed poses; the B-factor gain holds

At fixed poses the common start (cryoSPARC's Non-uniform Refinement without CTF refinement of a set imaged with a
large beam tilt) gives a map-model FSC of 0.072 at 3.7-3.2 Å (0.378 at 6-3.7 Å), and its Reconstruct's corrected FSC
crosses 0.143 at 12.9 Å. CtfRefine took that 12.9 Å as the fine end of its fit band (20-12.9 Å), fitted a large odd
phase, passed its held-out test in that band (z 15.8) and applied it; the map fell to 0.000 / 0.033. RELION's
CtfRefine on the same start fell to -0.001 / 0.001. cryoSPARC's CTF values at the start's poses gave 0.092 / 0.379
(its own refinement, which re-aligned the particles, 0.543 / 0.738). (This Celeris arm ran before the mask
correction; RELION's collapse alone shows that the start, not the mask, is the cause.) A CtfRefine whose band ends
far coarser than the resolutions the optics act at should not apply them; this guard does not exist yet.

At the refinement level (2,384 particles; Celeris Refine3D from the common start, 3.08 Å; same model and mask):

| arm | mm 6-3.7 | mm 3.7-3.2 | half 3.7-3.2 |
|---|---|---|---|
| Celeris CtfRefine (defaults) on that refinement, Reconstruct at its poses | 0.7271 | 0.5200 | 0.5078 |
| the same with `bfactor` micrograph (z 4.5: applied; scale z 1.4: not applied) | 0.7327 | **0.5296** | 0.5137 |
| context: Celeris Refine3D with cryoSPARC's CTF values (own poses) | 0.7376 | 0.5378 | 0.4978 |
| context: Celeris Refine3D without CTF refinement | 0.7355 | 0.5289 | 0.4468 |
| context: cryoSPARC's refinement with its CTF refinement | 0.7377 | 0.5425 | 0.5431 |

Only the first two rows are a paired comparison (same poses, same Reconstruct): the per-micrograph B-factor adds
0.010 at 3.7-3.2 Å on this held-out set. The context rows differ in poses and in the refinement's map processing
(a refinement's half maps are not a plain Reconstruct's), so they do not rank the CTF programs.


### An observation from the void first round (a lead, not a result)

In the void round CtfRefine's reference halves were each multiplied by the unmasked full map (which also carries the
other half's data). Its odd-term estimates were then much closer to the planted values (synC: beam tilt (0.558, -0.381)
mrad, coma error 0.079 rad, against 0.395 rad with the right mask; RELION 0.305) and on b1 larger (beam tilt (-0.034,
-0.175) mrad) with a better map (0.6380 vs 0.6331 at 4-3 Å). That reference is not admissible (half 2's data in half
1's reference; a non-linear map), but the pattern says that with a proper gold-standard reference CtfRefine's single
pass under-recovers the odd aberrations more than RELION's. Not pursued here: whether the cause is the reference's
own residual aberrations (a second pass against a reference reconstructed with the first pass's correction would show
it), the reference weighting, or the fit.

### Summary

| case | RX vs RC (cryoSPARC) | RX vs RR (RELION, fpmfm) | RX vs RRnoB (RELION, no B-factor) | Celeris `bfactor` micrograph vs RR |
|---|---|---|---|---|
| synC (4-3 Å truth FSC) | (no cryoSPARC arm) | -0.081 | -0.005 | -0.006 |
| b1 (4-3 Å map-model) | -0.001 | -0.0045 | -0.0038 | -0.003 |
| H5 (3.7-3.2 Å map-model; CtfRefine on Celeris's own refinement) | (not paired) | (not paired) | (not paired) | B-factor +0.010 over RX |

- Per-micrograph CTF B-factor: the largest single difference. RELION's fpmfm run fits it; Celeris has it (`bfactor`
  micrograph, held-out tested) but off by default. On synC it is worth 0.076-0.079 to either program; on b1 +0.001
  (Celeris) and +0.0007 (RELION); on held-out H5 +0.010 (Celeris, paired). Making it the default is a separate decision
  (the setting's comment records an earlier pair of data sets that disagreed) and needs the regression guard; this
  comparison adds synC, b1 and H5, all non-negative.
- Odd aberrations: Celeris under-recovers them relative to RELION in one pass (synC coma error 0.395 vs 0.305 rad;
  b1 the smallest beam tilt of the three programs). Worth 0.005-0.010 at 4-3 Å on synC (planted optics +0.010).
- Magnification and defocus: equal (synC anisotropy 1.13 vs 1.12 %, defocus 40 vs 38 Å rms; b1 anisotropy 0.37 vs
  0.37 %). The isotropic magnification part is neutral (synC -0.001).
- Robustness: on a start whose resolution is 12.9 Å both Celeris and RELION fit and applied optics that destroyed the
  map (H5); Celeris has no guard on the fit band.
- No change to CtfRefine is made on this branch: the B-factor default needs the owner and the regression guard; the
  odd-term under-recovery and the band guard need their own work (above).

## Follow-up 2026-12-23: the changes made after this comparison

Decisions of 2026-12-23, one commit each: `bfactor` micrograph is the default; optics fitted in a band that
ends far coarser than where they act are reported, not applied; a second CtfRefine pass for the odd aberrations is
measured and shipped only as an opt-in route if it does not lose on the held-out case. Runs on a compute cluster (CPU
nodes, 8 threads, host memory capped at 40 GB), Celeris at origin/main eb273a28d plus these commits; same harness
(`ctf_variants` with `second`, a second pass on a refinement holding the first pass's particles at the start's poses,
half sets and particle scales with the maps of the first pass's Reconstruct; `start_job`, an existing refinement of
the project as the common start). Fixed poses throughout; band means as above.

### The B-factor default, re-scored

| case | earlier default (particle window, no B-factor) | new default (`bfactor` micrograph) | band |
|---|---|---|---|
| synC (truth FSC) | 0.5176 | **0.5926** | 4-3 Å |
| synC (truth FSC) | 0.110 | **0.146** | 3-2.4 Å |
| H5 (held out, map-model; CtfRefine on Celeris's Refine3D, 3.08 Å) | 0.5200 | **0.5296** | 3.7-3.2 Å |
| b1g (development, map-model; see below) | 0.5226 | **0.5248** | 3.5-2.8 Å |
| b1g | 0.7415 | **0.7424** | 4-3.2 Å |

synC and H5 reproduce the numbers above (synC to the three decimals given there, H5 to 0.0001). b1 itself could not be re-run: its cryoSPARC files were removed
from the cluster after the comparison (only the catalogs and stars are archived). b1g stands in for it: the same
beta-galactosidase data family (4,452 particles, D2, development), started from a Celeris Refine3D (3.01 Å) of the
nightly regression guard's particles, scored against the guard's docked model in R0's mask. The B-factor passed its
held-out test on all three (synC z 7.9, H5 z 4.5, b1g z 12.6); the scale per micrograph passed on synC (z 8.9), not
on H5 (z 1.4) or b1g (z 1.9). On synC the default recovers the planted coma less well than the earlier one (rms phase error at 3 Å
0.458 against 0.395 rad; trefoil 0.111 against 0.096): with `bfactor` on, the fits read the box-edge window.

Regression guard (scripts/regression_guard.py, six cases, one RTX A5000, origin/main then the branch on the same GPU;
none of the six runs CtfRefine): bgal 0.5441 / 0.5441, T20S 0.6435 / 0.6435, HCN1 0.6822 / 0.6849, HCN1 local
0.4427 / 0.4428, CB1 0.5926 / 0.5929, INX-6 0.4814 / 0.4816; every difference within 0.004, honesty checks 21 / 21.

A test of CtfRefine on a LocalRefine of re-centred Subtract images (simulated two-domain particle, 28 px box at 3 Å/px,
defocus 0.9-2.4 µm) failed with the new default: the box-edge window put 100 % of the per-particle defocus searches at
the search edge (origin/main with `image_window` box: the same 100 %; the particle mask: 26 %). `image_window` auto now
keeps the particle mask for a re-centring Subtract's images (and CtfRefines of them); why the box window fails on
such tight boxes is not established.

### The coarse-band guard

Rule (ctfrefine.coarse_band): a family of radial order $n$ fitted up to the band's fine end $d$ is not applied when
$(d / 3\,Å)^n > 27$ (beam tilt and trefoil need 9 Å or finer, `odd_zernike` 5 5.8 Å, the even families 6.8 / 5.2 Å,
the magnification 15.5 Å); the fit is reported and nothing is applied. H5 at its 12.86 Å start (band 20-12.86 Å):
the optics passed the held-out test (t +8.08 on 17 df) and are now refused (growth 79.5). The CtfRefine's
Reconstruct no longer collapses (map-model 0.000 / 0.033 at 3.7-3.2 / 6-3.7 Å before), but it is still below the
start: 0.0648 / 0.3131 against R0's 0.0721 / 0.3782. What remains is the defocus and the per-micrograph B-factor
fitted in that band (B z 8.7, applied; per-particle offsets kept 49 % of their distance from the micrograph planes),
which the guard does not judge (both are of order 2, like the magnification, and 12.86 Å passes the order-2 limit).
The 12.86 Å itself is the corrected FSC's "mask too tight" fallback (the tight mask reads 5.37 Å, the spherical
6.32 Å). On the 3.08 Å refinement the guard does not act.

### A second pass for the odd aberrations

| case | first pass (default) | second pass on it | first pass, `bfactor` off | second pass on it | band |
|---|---|---|---|---|---|
| synC (truth FSC) | 0.5926 | **0.6093** | 0.5176 | 0.5276 | 4-3 Å |
| synC coma error at 3 Å (rad) | 0.458 | **0.280** | 0.395 | 0.198 | (planted optics put in: 0.6088 at 4-3 Å) |
| b1g (map-model) | 0.5248 | **0.5275** | 0.5226 | 0.5247 | 3.5-2.8 Å |
| H5 (held out, map-model) | **0.5296** | 0.5291 | 0.5200 | 0.5167 | 3.7-3.2 Å |

Second-pass optics: synC held out +0.32 % (z 10.1) and +0.16 % (z 9.9), applied; b1g +0.07 % (t +13.0 / +13.4),
applied; H5 +0.06 % (t +1.5) and +0.07 % (t +2.0), not applied (there the second pass changes only the defocus and,
on the default arm, the B-factor). On the default arm the second pass fits a second per-micrograph B-factor on top
of the first and applies it (synC z 4.6 with the scale z 6.1, b1g z 17.6, H5 z 7.1); whether that double fit is
right is not examined here. The second pass at the default reaches the
planted-optics level on synC (RELION's run: 0.599) and is within FSC noise on held-out H5 (-0.0005), so it is
documented as an opt-in route (a Reconstruct of the first CtfRefine's particles at the refinement's poses, then a
CtfRefine of that Reconstruct; docs/wiki/ctfrefine.md) and tested (tests/test_optics_on_the_fly.py). Not the default:
it costs a Reconstruct and a second CtfRefine, and with `bfactor` off it lost 0.003 on H5.

Correction: a first round of the second-pass arms reconstructed the second pass without the start refinement's
particle scales (the harness's fake refinement dropped the column) where the first pass's reconstruction had them;
on H5 and b1g it read 0.5185 / 0.5047 and 0.5203 / 0.5165. Those rows are void (synC's start has no scales: its rows
stand); the table above is the rerun with the scales.
