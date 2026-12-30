# Phase contrast and phase plates

## In plain words

A protein in ice changes the timing of an electron wave much more than it changes the number of electrons
that reach the detector. The camera records brightness, so a protein can almost disappear in a sharply
focused picture. A **phase plate** changes how the waves combine, making the outline of the protein visible
even close to focus.

The effect can change during a recording session. Each picture contains a pattern of rings that helps
distinguish a change in the plate from a change in focus. Getting that distinction right matters when
combining pictures of the same protein.

{{demo phase-contrast "The curve shows the signed contrast transfer function (CTF). The image shows its square for a specimen with uniform power, without noise or astigmatism. Frequency increases from the centre to each edge midpoint over the same range as the curve. The dot and dashed circle mark the first zero away from the origin. Low-frequency transfer is the model value as frequency approaches zero."}}

- Move *Phase shift* from 0° to 90°. The centre of the ring image brightens and the first dark ring moves inward.
- Compare 0° with 180°. The curve changes sign everywhere. The rings look identical.
- Increase *Defocus* and then the *B-factor envelope*. Defocus moves the rings. The envelope fades the outer rings while leaving their positions unchanged.

## The problem

A phase plate shifts the positions of the **Thon rings**, the alternating bright and dark bands in the
power spectrum of a micrograph. A fit that attributes the entire displacement to defocus can match a few
rings at the wrong defocus. The quantity to estimate alongside defocus and astigmatism is the relative
phase shift between the direct beam and the scattered electrons.

## The idea in simple terms

The direct beam and the much weaker scattered waves overlap at the detector. Their relative phase determines
whether they reinforce or cancel each other. For a weakly scattering specimen in focus, the scattered wave
is nearly a quarter of a cycle out of step with the direct beam. A further quarter-cycle shift can therefore
produce strong intensity contrast. Defocus changes this relative phase more for fine detail than for broad
features. A phase plate can also give strong contrast to broad features.

A **Volta phase plate** places a thin carbon film near the back focal plane of the objective lens, where the
direct beam comes to a small spot. Irradiation changes the local electric potential of the film. The phase
shift generally grows with accumulated exposure at that spot and drops when the beam moves to a fresh
position, as measured by Danev and colleagues. A **laser phase plate** uses a focused light field to shift
the phase of electrons passing through it. Schwartz and colleagues show how the optical field controls the
shift without placing a film in the beam.

## The model

For the weak phase object described in [[ctf]], let $s$ be spatial frequency in Å⁻¹, $\lambda$ the electron
wavelength in Å, $\Delta f$ the underfocus in Å along the direction being examined, and $C_s$ the spherical
aberration coefficient in Å. The lens contributes the phase

$$\chi_{\mathrm{lens}}(s)=\pi\lambda\Delta f\,s^2-\frac{\pi}{2}C_s\lambda^3s^4.$$

The amplitude contrast fraction $Q_0$ contributes a constant phase $\alpha=\arcsin Q_0$. This is the
same angle as $\arctan(Q_0/\sqrt{1-Q_0^2})$ in the Celeris CTF. The phase plate contributes a further
shift $\varphi$. Both angles in the formula are in radians. With unit scale and envelope parameter $B$
in Å², the signed transfer is

$$C(s)=\sin\!\left(\chi_{\mathrm{lens}}(s)+\alpha+\varphi\right)\exp(-Bs^2/4).$$

At low frequency the lens terms vanish, so $C(0)=\sin(\alpha+\varphi)$. Without a plate this gives
$Q_0$. At a shift of 90° it gives $\sqrt{1-Q_0^2}$. A real plate has a finite spot size and can shift
some of the small-angle scattered electrons as well. The constant-shift model in the figure omits that
transition near the direct beam.

A dark ring occurs where the total phase is an integer multiple of $\pi$. The power spectrum contains
$C(s)^2$, so adding 180° to the shift leaves every ring in place while reversing the sign of $C(s)$.
The plate convention places the shift between 0° and 180°. Near either end, a small fitting error
can reverse the inferred sign even when many rings agree with the model.

## A worked example

Set the figure to 300 kV, 1.00 µm underfocus, $C_s$ of 2.70 mm, $Q_0$ of 0.10 and $B$ of 30 Å².
Solving the equation above for the first positive zero gives the following values. Spacing is the
reciprocal of frequency.

| Plate shift | Low-frequency transfer | First zero (Å⁻¹) | Spacing (Å) |
|---:|---:|---:|---:|
| 0° | 0.100 | 0.0702 | 14.2 |
| 60° | 0.912 | 0.0568 | 17.6 |
| 90° | 0.995 | 0.0488 | 20.5 |
| 180° | −0.100 | 0.0702 | 14.2 |

The stronger transfer of coarse detail at 90° comes with a gap at a coarser spacing. Images taken at
different defocus or phase shift can supply information at that spacing.

## The algorithm

1. *Motion correction & CTF* (MotionCtf) selects a model for each micrograph. In `auto`, an explicit
   indication of use or insertion in EPU XML or SerialEM MDOC enables the fit. Examples include
   `PhasePlateUsed` set to true in XML and `PhasePlate = 1` in MDOC. Comments, plate names,
   positions and an enable flag alone do not establish that the plate was in the beam.
   A matching RELION STAR or cryoSPARC CS sidecar can also indicate a plate through a positive
   `rlnPhaseShift` or `ctf/phase_shift_rad` value. Rows are matched to the movie by file name alone, because
   sidecars written on another computer name other folders. A row with another movie file name cannot select a fit.
   A table without a phase column, or without a row for the movie, states nothing about the plate and casts no
   vote.
2. Celeris does not infer a phase plate from the micrographs: the user states it with `phase_shift` *fit*, or the
   acquisition metadata of step 1 state it. With absent, malformed, negative or conflicting evidence, `auto` runs
   the same zero-shift fit as `off`, value for value. If the acquisition used a plate and the metadata are
   incomplete, select `fit`. A failed plain fit can prompt a phase-plate suggestion in the job summary; it changes
   no fit. A better spectrum score alone never activates the correction.
3. MotionCtf fits the selected model on all usable tiles. The phase search scans mean defocus and phase
   together, then alternates refinement of the astigmatic defocus with joint steps in mean defocus and
   phase. The fit masks sharp spots and uses the double-precision least-squares score and the ring
   checks against decoy defoci described in [[ctf]].
   If fewer than two ring windows pass (`NULL_WINDOWS`), MotionCtf retries from distinct candidates with
   astigmatism included from the start of refinement. A phase fit whose ring-window lead (the windows from the
   band's low end until two in a row fail the decoy test) is below six is fitted again with the band extended to
   3 Å or 2.2 pixels, whichever is coarser, whatever the end of the job's band; this fit replaces it only when its
   lead is at least one higher and it passes every check, the two halves' null test included. Otherwise the
   default-band fit stays, with its own verdict. Near focus the default band, which ends at 4.2 Å, holds only a few rings, and the rings between 4.2 and
   3 Å separate defocus from phase. Stats record the band end as `ctf_band_hi_a`. A zero-shift fit is never
   fitted again this way.
4. A shift within 10° of 0° or 180°, including the limit, triggers a sign warning and a fresh
   zero-shift fit. This margin (`PHASE_SIGN_MARGIN_DEG` in the estimator) stays fixed even when
   a narrower search uses smaller grid steps. The defocus from the rejected solution is discarded.
5. A fitted shift whose defocus and phase rest on fewer than three ring windows that pass the decoy
   test (`PHASE_MIN_WINDOWS`) is kept with a warning. Near focus a change in defocus and a change in phase
   move the rings in nearly the same way, so a few windows cannot separate the two. The threshold is one
   more than `NULL_WINDOWS`, for the additional free parameter. It was chosen on one synthetic sweep
   (252 fits: 300 to 3,000 Å, 0° to 170°, three noise and ice levels, two seeds, tiles of 512 pixels on
   2,048 × 2,048 images at $C_s$ 2.7 mm). In that sweep the wrong pairs that passed the other checks had
   one or two such windows and the correct pairs that passed them had three to eight, so the threshold
   sits at the lowest correct pair with no margin. In two further sweeps that were not used to choose it
   (126 fits with other defoci, phases and seeds), the warning was the only check against 2 fits, both
   wrong with one window each, and it flagged no correct fit. These are too few decisive cases to
   establish the threshold beyond these synthetic conditions; the other checks reject most wrong pairs
   before this one applies.

## In the code

The metadata reader checks structured acquisition fields and ignores free-text notes.

{{code celeris.optics.phase_plate_metadata}}

The sign check applies to the final joint solution. The margin guards against crossing a sign
boundary. It also applies when equal search bounds constrain the shift to a known value.

{{code celeris.preprocess.ambiguous_phase}}

The phase grid omits the repeated endpoint when the interval spans a half-cycle.

{{code celeris.preprocess._phase_grid}}

The refinement moves both defocus axes together when testing a change of phase. This follows the
combinations of defocus and phase that place a ring at nearly the same frequency.

{{code celeris.preprocess._search_phase}}

A weak phase fit near focus is fitted again with a finer band (step 3).

{{code celeris.pipeline_movie.phase_fit_finer}}

## Settings

These are the phase settings of [[motionctf]]. The other CTF and microscope settings are described there.

| Setting | Default | What it changes |
|---|---|---|
| `phase_shift` | auto | *auto* fits only when movie metadata indicate a phase plate. *fit* searches every micrograph, including weak images from a known phase-plate acquisition: the user states the plate. *off* fixes the additional shift at zero. |
| `phase_min_deg` | 0° | Lower end of the search interval. |
| `phase_max_deg` | 180° | Upper end. Both bounds must lie within the positive half-cycle from 0° to 180°. |

## Reading the results

The *Every micrograph* panel plots *Phase shift* against micrograph number. If the images are in
acquisition order, a gradual rise followed by a drop can indicate a change of Volta plate position.
Compare isolated jumps with the ring overlay and the fitted defocus. A plain fit has no measured
phase. An imported zero is a measurement and appears at zero. Stats record an accepted shift in
`phase_shift_deg`. The panel median excludes failed fits. The `phase_shift_source` field identifies
the deciding metadata, a conflict or an explicit fit. An imported CTF retains the supplied phase.
The `ctf_phase_test` field records selection by metadata or an ambiguous candidate
that was discarded. Check the plate history and ring positions before using a flagged image.
The *Phase shifts not resolved* count on the panel lists fits kept with the warning of step 5.

Select a range on the plot or choose *Phase shift* under *+ limit* in [[curate]]. The lower and upper
limits are in degrees. A blank end is open, a zero limit is a real bound, and an unknown phase passes
the phase check. Extraction assigns the micrograph's shift to its particles. [[ctfrefine]] can refine
that starting value by adding a residual in radians converted to degrees. Both exports preserve the
sign. RELION `rlnPhaseShift` is in degrees and cryoSPARC `ctf/phase_shift_rad` is in radians.

### Recovery on simulated and recorded images

**Simulation.** Independent noisy images of 1,024 × 1,024 pixels at 1.05 Å per pixel were generated with
a mean defocus of 8,500 Å, astigmatism of 150 Å at 30°, 300 kV, $C_s$ of 2.7 mm and $Q_0$ of 0.10.
The simulation of `tests/test_phase_plate_ctf.py::test_motion_phase_recovery` uses 256-pixel tiles, *auto*
without metadata for the zero-shift control and *fit* for the plate images, at input shifts of 0°, 45°, 90° and
120°. For each, the test requires the fitted mean defocus within 50 Å of the input, the astigmatism within 50 Å and
its angle within 10°, and the fitted shift within 5°; the zero-shift control must report no shift.

Closer to focus, fewer rings constrain the two parameters. In
`tests/test_phaseshift_review.py::test_r2_near_focus_fit_has_a_better_in_range_candidate` (an image simulated at
1,500 Å and 90°), the test requires only that the fit holds at least as many ring windows against decoys as the
planted solution, not that it recovers it.

**Public micrographs.** For [EMPIAR-10269](https://doi.org/10.6019/EMPIAR-10269) (streptavidin),
the comparison uses the deposited final-refinement STAR file `run_data_23991_final_refine.star`. Sorting
205 matching motion-corrected micrographs by deposited phase and taking every 30th starting with the
first gives seven images spanning the observed range. The fit uses 1.05243 Å per pixel, 300 kV,
$C_s$ of 0.01 mm and $Q_0$ of 0.07, with the region mask and local defocus plane disabled.

On these images *fit* agrees far more closely with the deposited defocus than *off*. On the weakest image few ring
windows hold, and the fit lands far from the deposited defocus and phase: the endpoint check alone cannot establish
that the defocus is correct. These differences measure agreement with a refinement on a selected subset. They do not
estimate accuracy across the full acquisition.

**All 235 micrographs.** The movies of this entry carry no acquisition file, so *auto* fits them as *off*. The stored
micrographs at 1.053 Å per pixel were fitted by MotionCtf's CTF step with the job's defaults ($Q_0$ 0.10) and
compared with CTFFIND 4.1.14 (phase search 0° to 180°, $Q_0$ 0.07, 30 to 3 Å) and with the per-micrograph median of
the deposited values. A fit agrees when its mean defocus lies within 300 Å or 5 %, whichever is larger, and its total
phase (amplitude contrast plus shift) within 15° ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/phase-contrast-plate-fits.md)).

| Fit | Failed | Warned | Median fit resolution (Å) | Agree with CTFFIND (of 170 with fits finer than 8 Å) | Agree with the deposited values (of 205) | Of these, deposited defocus below 0.5 µm (41) |
|---|---:|---:|---:|---:|---:|---:|
| Zero shift (*off*; *auto* on these movies) | 80 | 143 | 5.84 | 0 | 0 | 0 |
| *fit* | 17 | 7 | 3.60 | 118 | 160 | 25 |

Without a shift, 155 micrographs gave a defocus near 1,700 Å whose rings matched the first two Thon rings and
then drifted out of phase; these fits passed with a warning about too few rings. CTFFIND agreed with the deposited
values on 121 of 154 micrographs by the same rule. With the default band alone (no finer band of step 3), *fit* agrees
with the deposited values on 149 micrographs, 15 of them below 0.5 µm.

**EMPIAR-10084, close to focus.** Haemoglobin recorded with a Volta plate, 300 kV, $C_s$ 2.6 mm; 32 movies (22 with a
deposited defocus below 0.5 µm) were motion corrected here (1.05 Å per pixel, $Q_0$ 0.07). Without a shift 7 fits
failed and 1 agreed with CTFFIND 4.1.14 on the same micrographs; *fit* agreed on 29. The deposited CTF table places
21 of the close-to-focus micrographs near 2,900 Å and 130°, where the rings hold 0 or 1 window against decoys, while
CTFFIND and *fit* both place them near 5,800 Å and 55°, so the deposited values were not used as the reference there
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/phase-contrast-plate-fits.md)).

## Pitfalls

- An incorrect amplitude contrast can be absorbed into the fitted phase because only their sum enters
  the sine. Check the microscope settings before interpreting small shifts.
- A high score on a few rings can hide a large defocus error. Inspect the ring overlay and the
  number of supported windows before interpreting a large phase change as plate drift.
- If the first dark ring reaches the centre, the next ring becomes the first positive zero. The jump in
  its displayed spacing follows from the definition of the marker.

## References

{{refs danev2017 schwartz2019}}
