# CtfRefine: per-particle defocus and the microscope's optics

## In plain words

Early in the processing, the focus is measured for a whole micrograph. But the particles float at different heights in
the ice, so each is out of focus by a slightly different amount. For coarse detail this does not matter, for fine
detail it does.

Now that a good map exists, the program knows what each particle should look like, and it can adjust the focus for
every particle until picture and map match best. In the same way it can detect small faults of the microscope, such as
a beam that was not perfectly straight. A fault is corrected only when particles left out of its fit confirm it, and
each particle's focus is pulled toward its micrograph's value as far as it is poorly measured, so the step can be tried
after a refinement at any resolution. It is followed by another refinement with the corrected values.

## The problem

The defocus of a micrograph is fitted to its power spectrum ([[motionctf]], [[ctf]]): one value and an astigmatism for
the whole field, at best a plane. Particles sit at different heights in the ice, often hundreds of Å apart, and the
phase of the contrast transfer function (CTF) depends on the defocus. A comparison of each particle with a good map
also measures what a power spectrum cannot show: aberrations that change only the phase of the image (beam tilt makes
an odd, comatic phase error that the power spectrum, symmetric in $k$, does not see) and a magnification that differs
by direction. **CTF refinement** estimates, after a 3D refinement, the defocus of every particle and the optics of the
data set: beam tilt and trefoil per exposure group, the even aberrations and the anisotropic magnification. Each
particle is compared with the projection of its own half map at its refined pose, and only the CTF changes. The method
follows Zivanov et al. (2018, 2020), with a held-out test that decides whether a fitted aberration is applied.

## The idea in simple terms

With the map and the particle's orientation known, the projection the particle should look like is known too, apart
from the CTF. Trying a range of defocus values and keeping the one under which the projection matches the image best
is a measurement of that particle's height in the ice. One particle carries little signal, so its value is noisy; the
particles of one micrograph share its ice, which is close to a tilted plane, and a noisy value is pulled toward that
plane. Aberrations are measured in the same way, but summed over thousands of particles, because each particle sees
them only as a tiny phase shift.

The picture leaves out one danger: a model with more parameters always fits a little better. Every optical correction
is therefore fitted on one half of the particles and tested on the other.

## The model

The CTF of particle $i$ at spatial frequency $s$ (Å⁻¹, direction $\theta$), in RELION's convention:

$$\mathrm{CTF}_i(s) = E_i(s)\, \sin\chi_i(s)$$

$$\chi_i = \pi \lambda\, \Delta f_i(\theta)\, s^2 - \frac{\pi}{2} C_s \lambda^3 s^4 + \phi_0$$

with $\lambda$ the electron wavelength (Å), $\Delta f > 0$ for underfocus (Å), $C_s$ the spherical aberration (Å),
$E_i$ the envelope, and $\phi_0 = \arctan\left(Q / \sqrt{1 - Q^2}\right)$ plus any phase-plate shift, $Q$ the
amplitude-contrast fraction.

**Per-particle defocus.** A defocus offset $D$ adds $\pi \lambda D s^2$ to $\chi$. With $P_i$ the CTF-free projection
of the particle's half map at its pose ([[projection]]), $x_i$ the particle's spectrum in the fit band and $w(k)$ the
inverse noise power of its shell, the score of $D$ is the noise-weighted normalised correlation

$$\rho_i(D) = \frac{\sum_k w\, \mathrm{Re}(\bar{x}_i P_i)\, c_D}{\sqrt{\sum_k w\, |P_i|^2 c_D^2 \; \sum_k w\, |x_i|^2}}$$

where $c_D = E_i \sin(\chi_i + \pi \lambda D s^2)$. The astigmatism (difference and angle) stays the micrograph's: only
the mean defocus moves.

**Pulling noisy offsets to the plane.** On each micrograph a robust plane is fitted to the offsets by iteratively
reweighted least squares with Huber weights (Huber 1964; residuals beyond 1.5 robust standard deviations are
down-weighted): the ice's tilt and thickness gradient. The residual
$r_i = D_i - \mathrm{plane}_i$ is real variation of variance $\tau^2$ plus measurement noise $n_i = c / \kappa_i$,
where $\kappa_i$ is the curvature of the particle's score peak. The constant $c$ is calibrated by fitting each particle
twice, on two halves of the band: alternating blocks of rings with a guard ring between them. Neighbouring Fourier
pixels share noise (the window the images are read in correlates them), so a random split of pixels would make two
fits agree on noise. Then

$$D_i^{\prime} = \mathrm{plane}_i + \frac{\tau^2}{\tau^2 + n_i}\, r_i$$

that is, the plane where the variation is noise and the particle's own value where it is measured sharply (an
empirical-Bayes shrinkage).

**The optics.** The full model of a particle's spectrum at detector frequency $k$ is

$$m_i(k) = E \sin(\chi_i + \phi_{even})\; e^{i \phi_{odd}}\; \hat{V}(A_i^T M k)\; e^{-2\pi i\, k \cdot t_i}$$

with $\hat{V}$ the map's spectrum, $A_i$ and $t_i$ the particle's rotation and shift, $M$ the 2×2 magnification matrix
(the projection is sampled at $Mk$), and the aberration phases polynomials in $u = s / s_{max}$ and $\theta$:

$$\phi_{odd} = u^3 (o_2 \cos\theta + o_3 \sin\theta) + u^3 (o_4 \cos 3\theta + o_5 \sin 3\theta)$$

$$\phi_{even} = e_3 u^4 + u^4 (e_4 \cos 2\theta + e_5 \sin 2\theta) + u^4 (e_6 \cos 4\theta + e_7 \sin 4\theta)$$

The $u^3 \cos\theta$, $u^3 \sin\theta$ pair is the coma of a beam tilt $\tau$, whose phase is
$2\pi C_s \lambda^2 s^2 (s \cdot \tau)$ with $\tau$ in radians, $C_s$ and $\lambda$ in Å; the tilt reported in mrad is
therefore $\tau_x = 1000\, o_2 / (2\pi C_s \lambda^2 s_{max}^3)$. RELION's `rlnBeamTiltX` / `rlnBeamTiltY` for the
same images have the opposite sign: the export writes $-\tau$, the import reads $-$`rlnBeamTiltX`, and a beam tilt given
with a RELION file appears in the tables of this job with the sign changed. On 5,678 particles of EMPIAR-10204 from 24 micrographs, this job found
a beam tilt of 0.061 mrad and a magnification anisotropy of 0.358 % (held-out $z$ 14.7), and RELION 5.0.1's
CtfRefine on the same particles 0.108 mrad and 0.42 %; after the correction, Refine3D reached 2.86 Å against 2.90 Å,
with a map-model FSC 0.5 against PDB 6CVM of 2.841 against 2.966 Å
([record](https://github.com/dzyla/celeris/blob/main/records/data/tierc-r52-optics.json)). The two estimators
weight the frequencies differently (this job each pixel by its noise, RELION by the FSC), so a tilt of this size is
not determined to better than a fraction of a milliradian by such data. At $C_s = 0$ there is no coma and no tilt to
report. The $\cos 3\theta$ pair is trefoil; $e_3$ is a $C_s$ error, the $\cos 2\theta$ pair
fourth-order astigmatism and the $\cos 4\theta$ pair tetrafoil. Terms in $u$ (a shift) and $u^2$ (defocus and
astigmatism) are fitted as nuisances and never applied. The odd terms are fitted per **exposure group**, because beam
tilt changes with the beam-image shift of multi-shot collection; the even terms and $M$ once for the data set.

**The held-out test.** The optics are fitted on the particles of half set 1 against half map 1 and scored on the
particles of half set 2 against half map 2, which neither the fit nor its map has seen, and the other way round. Per
held-out particle the score gain is $\delta_i$ = score(fit) − score(no optics), and

$$z = \frac{\bar{\delta}}{\mathrm{SE}(\bar{\delta})}$$

with the standard error clustered by micrograph (the particles of one micrograph share its ice and its defocus error).
By default $z$ is read as Student's $t$ on (micrographs − 1) degrees of freedom, and the optics are applied when its
one-sided p value is at most that of a normal $z$ of `optics_min_z` (3, p = 0.00135). A fit to noise does not pass on
held-out particles: on simulated particles without aberrations the in-sample score still rises, while $z$ stays below 3
and the optics are not applied (measured by tests/test_optics_heldout.py::test_noise_fit_is_not_applied).

**Coarse fit bands.** A fitted term of radial order $n$ (3 for beam tilt and trefoil, 5 with `odd_zernike` 5, 4 or 6
for the even families, 2 for the magnification, whose CTF error is the defocus term times twice the anisotropy) is
fitted up to the band's fine end $d_{hi}$ and applied at every finer resolution, where its phase and the error of its
fit grow as $(d_{hi} / d)^n$. The optics act at high resolution: at 300 kV and Cs 2.7 mm a beam tilt of 0.1-1 mrad
shifts the phase by 0.24-2.4 rad at 3 Å and by 27 times less at 9 Å. When $(d_{hi} / d_0)^n$, with $d_0$ = 3 Å, exceeds 27 for any family
that would be applied, the fit is reported and not applied, whatever the held-out test says: beam tilt and trefoil need
a band that ends at 9 Å or finer, the magnification 15.5 Å. On a held-out data set whose starting map reached 12.9 Å
(case H5 of the [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/ctfrefine-vs-others.md)), a fit
in the band 20-12.9 Å passed the held-out test at $z$ 15.8, and the applied correction took the map-model FSC at
3.7-3.2 Å from 0.072 to 0.000; such a fit is refused (the summary's `optics.band_guard` says why).

**The Ewald sphere.** A projection is the central plane of the map's spectrum only for a thin specimen; the curved
Ewald sphere and the sign of its curvature are explained on [[reconstruct]]. With `ewald` +1 or −1 every fit here
scores against the curved model, and the Ewald check (algorithm step 7) measures which sign the maps support.

## A worked example

At 300 kV ($\lambda$ = 0.0197 Å) a defocus error of 100 Å turns the CTF phase by
$\pi \lambda D s^2 = \pi \times 0.0197 \times 100 / 3^2 = 0.69$ rad at 3 Å, and by 0.17 rad at 6 Å. The error grows
with $s^2$: harmless at low resolution, it flips the sign of part of every CTF ring near 3 Å, and those rings then
subtract from the reconstruction instead of adding to it (Figure 1).

{{figure ctfrefine-defocus-error "A defocus error of 100 Å at 300 kV (Cs 2.7 mm, amplitude contrast 0.1). Top: the CTF at 1.00 µm and at 1.01 µm defocus, from `celeris.engine.ctf_2d`; the rings drift apart with resolution. Bottom: the phase error $\pi \lambda \Delta f s^2$, 0.17 rad at 6 Å and 0.69 rad at 3 Å."}}

**Is the per-particle defocus real?** If the particles' own defocus differs from the plane, both halves of the band see
it, so the split-band correlation over particles

$$r = \mathrm{corr}_i\left(a_i - \mathrm{plane}_i,\; b_i - \mathrm{plane}_i\right)$$

of the offsets $a_i$, $b_i$ fitted on the two ring sets is positive; if the scatter about the plane is noise, $r$ is
near 0. Simulated particles without any per-particle spread, at noise 10 times the signal, read $r$ near 0 (below 0.1 in
absolute value; measured by tests/test_ctf_local.py::test_defocus_verdict_without_a_particle_spread). Beside
$r$ the job reports the micrographs' change (rms of their median offsets) against its own standard error, and the mean
score gain of the applied offsets over none.

## The algorithm

1. Load the refinement's particles, poses and half sets; build both half maps, solvent-masked and FSC-weighted to the
   top of the fit band (the refinement's resolution by default).
2. Optics, when fitted: exposure groups from the particles' optics groups, the Import job's groups or the movies' beam
   shifts. On up to `optics_particles` random particles, the stages that are switched on run in the order odd, even,
   magnification, odd again. Each stage reads sufficient statistics in one pass over the particles while the others
   are held: the odd stage sums $z(k) = \sum_i w\, x_i \bar{m}_i$ per detector pixel and finds the odd phase by Newton
   steps; the even stage fits per pixel the 2×2 normal equations of $x \approx P(a \sin\chi + b \cos\chi)$ and runs
   L-BFGS with one amplitude per shell; the magnification stage takes Gauss-Newton steps on the four entries of $M$.
   Then the held-out test, and a report of every aberration, also of those measured but not applied.
3. Noise per shell from the residual at the starting defocus, on 2,000 particles.
4. Per particle, under the optics that will be applied: the score on a coarse grid of offsets (−`range_a` to
   `range_a`, step `step_a`), a fine grid of step/10 around the best, and a parabola through the best three; also the
   two split-band fits and the peak's curvature.
5. Per micrograph: the robust plane of the offsets, leaving out offsets at the search edge.
6. The final offset: shrunk to the plane (`shrink`, the default), the plane itself (`plane`), or the particle's own
   value; a particle at the search edge gets the plane.
7. With `ewald_check` (on by default): reconstruct the particles at their poses with the fitted defocus three times,
   flat and with Ewald sphere sign +1 and −1, and measure each by the corrected FSC in one mask. A sign is stored only
   when it gains over flat, the other sign loses against flat, and the two signs are at least 3 standard errors of the
   band-mean FSC apart (a sign chosen at random gains nothing on average, so the difference between the signs is the
   test). Refine3D and Reconstruct with `ewald` auto use the stored sign.
8. Local terms (`astigmatism`, `phase_shift` and `bfactor`; only `bfactor` is on by default): per micrograph, the CTF phase and envelope get
   $\pi \lambda s^2 (\Delta D + a_1 \cos 2\phi + a_2 \sin 2\phi) + p$ and $e^{-B s^2 / 4}$, fitted by
   Levenberg-Marquardt steps on the profiled likelihood of the micrograph's particles. Each family is fitted on one half
   set of every micrograph and scored on the other, both ways, and applied when the held-out gain per micrograph passes
   `optics_min_z`. Per particle (the *particle* option), a Gaussian prior about the micrograph's value whose width is
   the particles' spread less their measurement noise, applied when a fit on one ring set improves the other.
9. Write the particle table with the per-particle `defocus_u` / `defocus_v` (both moved by the offset), `ctf_delta_a`,
   `ctf_cc_gain`, the optics groups and, with the local terms, the changed astigmatism, `phase_shift`, `ctf_bfactor`
   and `ctf_scale`; point at the input's stacks, or write corrected ones.

**Applying the optics.** The odd phase and $M$ change the image: $Y(k) = X^{\prime}(M^{-1} k)$ with
$X^{\prime} = X e^{-i \phi_{odd}}$, resampled exactly by a Taylor series of the spectrum in the image's moments, and the
defocus moves to the corrected frame ($D \to M^{-T} D M^{-1}$ as a quadratic form). The even phase goes into the CTF.
By default (`optics_images` on_the_fly) nothing is written: every job that reads these particles corrects the images
as it loads them. A CtfRefine of particles that an earlier CtfRefine corrected fits what is left, and the two
corrections compose exactly: one correction with $M = M_2 M_1$ and odd phase $\phi(k) = \phi_1(k) + \phi_2(M_1 k)$,
since an odd polynomial of one order stays one under a linear map. A RELION beam tilt given with imported particles
(rlnBeamTiltX / Y or rlnOddZernike) is the start of the odd fit, or applied as given (`given_tilt`).

## In the code

The robust plane of a micrograph's offsets, by iteratively reweighted least squares with Huber weights:

{{code celeris.ctfrefine._plane_fit}}

The empirical-Bayes pull toward each micrograph's plane, calibrated by the split band:

{{code celeris.ctfrefine._shrink}}

The odd stage: one complex sum per detector pixel, then Newton steps on its phase.

{{code celeris.optics.fit_odd}}

The held-out test that decides whether the fitted optics are applied:

{{code celeris.optics.heldout_gain}}

The verdict on the per-particle defocus (split-band $r$, micrograph change, score gain):

{{code celeris.ctflandscape.judge}}

The composition of corrections down a chain of CtfRefine jobs, and the image correction itself:

{{code celeris.optics.compose}}

{{code celeris.optics.correct_images}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `range_a` | 1500 | Defocus offsets searched, ± this many Å. Raise it if many particles hit the edge. |
| `step_a` | 25 | The coarse grid step (Å); a fine grid of step/10 and a parabola follow. |
| `res_lo_a` | 20 | The fit band starts at this resolution (Å). |
| `res_hi_a` | 0 | The fit band ends here (Å); 0 = the refinement's resolution (sphere-masked FSC 0.143). |
| `shrink` | on | Pull each offset toward its micrograph's plane by how well it is measured. Without it, offsets far from the plane that are poorly measured are kept as fitted. |
| `plane` | off | Use the plane alone, for few or small particles per micrograph. |
| `fit_tilt` | on | Fit beam tilt (axial coma) per exposure group. |
| `fit_trefoil` | on | Fit trefoil per exposure group. |
| `fit_mag` | on | Fit the anisotropic magnification. |
| `fit_spherical` | off | Fit a spherical aberration error. |
| `fit_astig4` | off | Fit fourth-order astigmatism. |
| `fit_tetrafoil` | off | Fit tetrafoil. |
| `odd_zernike` | 3 | Highest radial order of the odd terms: 3 = coma and trefoil; 5 adds the fifth-order terms (RELION's maximum Zernike order). |
| `even_zernike` | 4 | Highest radial order of the even terms: 4, or 6 to add the $u^6$ terms. |
| `optics_apply` | heldout | heldout: apply the optics when they pass the held-out test; threshold: apply when the in-sample fit rises by `optics_min_gain_pct`. |
| `optics_min_z` | 3 | The least held-out gain, in standard errors. |
| `optics_heldout_test` | t | How that $z$ is read: t = Student's $t$ on (micrographs − 1) degrees of freedom; normal = against the normal distribution, which with few micrographs passes noise more often than its nominal rate. |
| `optics_min_gain_pct` | 0.1 | The in-sample gain (%) that `optics_apply` threshold requires. |
| `optics_images` | on_the_fly | on_the_fly: nothing written, jobs downstream correct the images as they load them; stacks: corrected images written. |
| `exposure_groups` | 0 | 0 = exposure groups from the movies' beam and image shifts (EPU .xml, SerialEM .mdoc); N = N groups by k-means of the shifts. |
| `groups_from` | auto | Where the exposure groups come from: the particles' own optics groups, else their Import job's groups, else the EPU file names, else the beam shifts (`exposure_groups` above 0: that many clusters of the beam shifts directly); or only one of particles / import / epu_name / beam_shift; one = a single group. |
| `given_tilt` | start | A beam tilt given with the particles: start = the odd fit starts from it; apply = applied as given; ignore. |
| `optics_particles` | 20000 | Particles used for the optics fits, drawn at random. |
| `reset_tilt`, `reset_trefoil`, `reset_spherical`, `reset_astig4`, `reset_tetrafoil`, `reset_mag` | off | Drop that family of earlier corrections (earlier CtfRefine jobs, an import's RELION optics) before fitting, here and downstream; images whose stacks carry it are corrected back first. |
| `ewald_check` | on | Reconstruct flat, +1 and −1 at the refinement's poses and store the Ewald sphere sign that passes the test (ewald_fsc.png). |
| `ewald` | off | The fits' image model: off = flat; +1 / −1 = the two signs of the Ewald sphere; auto = the refinement's sign, else a stored check's, else this job's own check before the fits. |
| `astigmatism` | off | off / micrograph / particle: refine the astigmatism, each level behind its held-out test, into `defocus_u` / `defocus_v` / `defocus_angle`. |
| `phase_shift` | off | off / micrograph / particle: refine a phase plate's phase shift (degrees). Keep it off without a phase plate: it then absorbs a mismatch of the amplitude contrast. |
| `bfactor` | micrograph | off / micrograph: a B-factor and a scale per micrograph relative to the median one, each behind its held-out test, into `ctf_bfactor` (Å²) and `ctf_scale`; with it on, the fits read the box-edge window (`image_window` auto). Against the particle window without a B-factor, at fixed poses: simulated particles cut from larger images (case synC), FSC against the true map at 4-3 Å 0.518 to 0.593; development case b1, map-model FSC at 4-3 Å 0.6331 to 0.6343; held-out case H5, 0.5200 to 0.5296 at 3.7-3.2 Å ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/ctfrefine-vs-others.md)). |
| `image_window` | auto | The images the fits read: particle = in the particle mask; box = in the box-edge window the 3D jobs use; auto = box when a local term is on, except for the re-centred images of a Subtract job (a box cut to the region), which auto reads in the particle mask. The particle mask cuts the CTF-delocalised signal in proportion to the defocus, which a B-factor fit then mistakes for a real one. In a simulated two-domain case re-centred into a 28-pixel box (3 Å/px, defocus 0.9-2.4 µm), the box-edge window put every per-particle defocus search at the edge of its range, against 26 % in the particle mask. |
| `cls` | 0 | For a refinement with classes: the class (1-based) whose particles and half maps are used. The job then passes on only that class's particles it fitted; on symmetry copies a particle belongs to the class of its best-fitting copy and goes on once. |
| `batch` | 256 | Particles per GPU batch (fewer if memory is short). |
| `gpus` | auto | The GPUs to use. |
| `scratch` | auto | Copy the particle stacks to the scratch disk first. |

**Presets.** *Default* (defocus, optics and the B-factor per micrograph); *Defocus only (fast)* (no optics fits, no
B-factor); *Report even aberrations*
(the three even families on); *Fit every measured term* (every optics family, `astigmatism` micrograph and `ewald`
auto, each applied only when it passes its held-out test, with the default `bfactor`; not the per-particle
astigmatism, refused on both measured data sets; phase shift off); *Wide defocus search* (±6000 Å
in steps of 50 Å, with the band from 25 Å, for micrographs whose CTF fits are far off; run the default range after the next
refinement). A preset that also sets `astigmatism` particle (*Fit everything*) is not offered; the built-in preset that fits every measured term finds and applies a planted per-micrograph astigmatism on simulated
particles, and applies nothing on particles with nothing planted (measured by
tests/test_ctf_local.py::test_fit_everything_preset and ::test_fit_everything_preset_nothing_planted).

## Reading the results

- `ctfrefine.png`: the offsets against the micrograph planes and per micrograph. `delta_median_a` is the median
  defocus correction (a large one says the micrograph fits are biased); `per_particle_scatter_about_plane_a` is the
  ice's roughness plus noise; with `shrink`, `tau_a` is the real spread against the median particle's
  `noise_median_a`.
- `at_search_edge`: the share of particles whose best offset was at ±`range_a`. More than a few per cent means bad
  poses for those particles or a range too small.
- `cc_improved_share` / `cc_gain_mean`: the share of particles that fit better at their own searched defocus than at the old one, and by how much. Both come from the raw search on the same images, so the share is close to 1 by construction. They do not test the offsets applied after shrinking or the plane fit; a refinement after the job does.
- `aberrations.png` and `optics.json`: beam tilt per group (mrad), trefoil, $C_s$ error, magnification anisotropy (%)
  and its axis, and whether they were applied (`apply_why`, `optics_heldout_z`). Fitted but not applied means not
  shown to be real.
- `ctf_local.png` and the summary's `ctf_local`: per micrograph the applied astigmatism change, phase shift, B-factor
  and scale, with the $z$ of every held-out test (`astigmatism_heldout_z`, `phase_shift_heldout_z`,
  `bfactor_heldout_z`, `scale_heldout_z`).
- `ewald_fsc.png` and the summary's `ewald`: the three arms' FSC, the best sign, its gain over flat with its error,
  and `use_sign`, the sign that `ewald` auto takes downstream (0: none measured).
- `defocus_landscapes.png` and the summary's `landscape` / `defocus_verdict`: the split-band $r$, the micrographs'
  change against its error and the score gain, with one sentence on what they say.

The real test is the next refinement on this job's particles. Compare by the interpolated FSC, the mean FSC over a
band near the resolution, or a map-model FSC; a 0.143 number read by the shell rule moves in steps ([[fsc]]).

## Pitfalls

- **Poor poses give poor defocus.** CtfRefine trusts the refinement's poses and map. Run it after a refinement that is
  close to its final resolution, and refine again afterwards.
- **Many particles at the search edge.** The micrograph CTF fits are far off (thick or tilted ice, filaments). Use the
  *Wide defocus search* preset, then a default run after the next refinement.
- **A phase shift without a phase plate.** It passes its test by absorbing other errors and helps nothing; leave
  `phase_shift` off.
- **A flipped hand.** The Ewald sign belongs to the map's hand; after the hand of the map is flipped, check the sign
  again.
- **A second round.** It usually finds little (in-sample gains under 0.1 % on the three data sets above); one round
  after each large improvement of the map is enough. One round under-recovers the odd aberrations, because its
  reference is reconstructed from the aberrated images. A second round against a reference made with the first
  round's correction recovers more (opt-in): a Reconstruct job of the first CtfRefine's particles at the
  refinement's poses, then a CtfRefine with that Reconstruct as its refinement. Measured at fixed poses: on simulated
  case synC the coma phase error at 3 Å fell from 0.458 to 0.280 rad and the FSC against the true map at 4-3 Å rose
  from 0.593 to 0.609; on development case b1g the map-model FSC at 3.5-2.8 Å rose from 0.5248 to 0.5275; on
  held-out case H5 it was 0.5296 before and 0.5291 after (the second round's optics did not pass the held-out test
  there) ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/ctfrefine-vs-others.md)).

## References

{{refs zivanov2018 zivanov2020 huber1964}}
