# Simulate particles: a data set with a known answer

## In plain words

With real data nobody knows the true answer, so it is hard to tell whether a method has found it. With made-up data
the answer is known.

This step takes a map and makes pictures of it as a microscope might: seen from many sides, slightly out of focus and
buried in noise. It also writes down the truth about every picture. You can then process the pictures like real ones
and compare the result with the truth. Real data are harder, because real proteins move, get damaged and lie close
together, so success here does not guarantee success there.

## The problem

*Simulate particles* makes a stack of particle images from a map at orientations, shifts and defocus values that are
known, with noise at a chosen signal-to-noise ratio. The set is imported like particles from another program, with
its true orientations, so a refinement, a classification or another program can be checked against the answer.

On real data the orientations of the particles are unknown, so a refinement can be judged only indirectly: by its
half-map FSC, or by the fit of an independent atomic model. A simulated set removes that uncertainty. Every particle's
orientation, shift and defocus is recorded, so the error of a recovered pose can be measured directly, and the effect
of a setting can be studied at a controlled signal-to-noise ratio.

## The idea in simple terms

A particle image is a shadow of the molecule seen through an imperfect lens and recorded with a noisy camera. The
simulation makes each part of that picture on purpose: it turns the map to a chosen orientation and takes its
projection (the shadow), moves it off the box centre, passes it through the contrast transfer function of a microscope
at a chosen defocus (the lens, [[ctf]]), and adds random noise until the signal is as weak as asked. Because each step
is chosen, each is known afterwards.

The picture leaves out what makes real data harder: beam-induced motion, radiation damage, conformational spread,
neighbouring particles and the structure of real ice. Gaussian noise passed through the CTF stands in for the ice.

## The model

The noise-free image of particle $i$ is, in Fourier space,

$$C_i(\mathbf{k}) = s_i\, \mathrm{CTF}_i(\mathbf{k})\, E(\mathbf{k})\, e^{-2 \pi i\, \mathbf{k} \cdot \mathbf{t}_i}\, P_{A_i}(\mathbf{k})$$

with $P_{A_i}$ the central slice of the map's transform at rotation $A_i$ (RELION's Euler convention, image $= A \cdot$
volume; [[projection]]), $\mathbf{t}_i$ the shift (Å), $\mathrm{CTF}_i$ the contrast transfer function at the
particle's defocus, $E(\mathbf{k}) = \exp(-B |\mathbf{k}|^2 / 4)$ the fall-off of the signal with B-factor $B$ (Å²),
and $s_i = \exp(z_i)$, $z_i \sim N(0, \sigma_s^2)$, the particle's contrast. The recorded image is

$$y_i = c_i / \sigma + \sqrt{1 - q}\, w_i + \sqrt{q}\, n_i$$

with $c_i$ the noise-free image in real space, $w_i$ white Gaussian noise of unit variance, $n_i$ Gaussian noise
filtered by $\mathrm{CTF}_i$ and scaled to unit variance, and $q$ the ice share. The noise level $\sigma$ is one value
for the set:

$$\mathrm{SNR} = \frac{\langle \mathrm{var}_{\mathrm{circle}}(c_i) \rangle}{\sigma^2}$$

the variance of the noise-free images (at $s_i = 1$) inside a circle of the particle's diameter, averaged over the
particles, divided by the noise variance. The images are therefore in units of the noise, and the mean of the
background outside the circle is subtracted from each.

Random orientations are uniform over the rotations: rot and psi uniform in $[-180°, 180°)$ and $\cos(\mathrm{tilt})$
uniform in $[-1, 1]$, so every viewing direction is equally likely.

## A worked example

A map of 14 Gaussian blobs with no symmetry (box 48 at 3.0 Å/px) gave 2,000 particles at SNR 0.3, shifts of 2 Å
standard deviation, B-factor 20 Å² and defocus 0.8 to 2.5 µm. A 3D refinement started from the map alone, with no
poses, found orientations with a median error of 4.7° against the truth, a common rotation between the found and the
true orientations of 0.06° (no convention error) and a median shift error of 0.97 Å, with no mean shift bias
(0.00 and −0.01 Å). The blobs hold little detail finer than about 10 Å, which limits how precisely an orientation can
be found. Measured on the simulated images themselves, the variance inside the circle minus the unit noise variance
equals the SNR asked for within 15 %.

A deposited map gives the same picture at a realistic SNR: the PRC2 map EMD-7335 (no symmetry), resampled to box 120
at 2.0 Å/px, gave 10,000 particles at SNR 0.05 with B-factor 50 Å², shifts of 3 Å, ice share 0.3 and contrast spread
0.1. A 3D refinement from the map alone found the orientations with a median error of 0.83° (90 %
within 1.53°, none beyond 10°), a common rotation of 0.07° and a median shift error of 0.44 Å, and reached 4.07 Å
(Nyquist 4.0 Å).

## The algorithm

1. Read the map (one class of a multi-class job when asked) and resample it exactly to the particles' pixel size and
   box.
2. Draw every particle's parameters from `seed`: the orientation, the shift, the micrograph (`per_micrograph`
   particles each), each micrograph's defocus (uniform between `defocus_min_um` and `defocus_max_um`, astigmatism
   `astigmatism_a` at a random angle), each particle's defocus offset and contrast.
3. Project the map at the orientations and shifts with the projector of the 3D jobs, multiply each projection's
   spectrum by its CTF and by $E$, and set $\sigma$ from the first 512 particles.
4. Add the noise (each particle's drawn on the CPU from a generator seeded by the seed, its micrograph and its place
   in the micrograph, so it depends neither on how many particles are processed at once, which follows the free GPU
   memory, nor on the device), subtract the mean of the background ring, and write one .mrcs stack per simulated
   micrograph.
5. Write particles.star (RELION 3.1 optics and particles: image and micrograph names, coordinates on a grid two boxes
   apart, defocus, true angles, origins $= -\mathbf{t}$) and truth.csv, then import the star file as an *Import
   particles* job, which holds the particles with their true poses.

## In the code

The parameters of every particle, drawn from the seed:

{{code celeris.simulate.draw}}

The noise-free images and the noisy ones; the noise level is set once for the set:

{{code celeris.simulate.Simulator.clean}}

{{code celeris.simulate.Simulator.images}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `n_particles` | 10000 | How many particles are made. With listed orientations, 0 makes one particle per orientation; a larger number repeats the list. |
| `poses` | random | random (uniform over the rotations) or list (`angles`). |
| `angles` | empty | list: rot tilt psi triples in degrees separated by ";" or new lines, or a .star (rlnAngleRot / Tilt / Psi) or .csv (rot, tilt, psi) file. |
| `cls` | 0 | For a map input with classes: the class (1-based); 0 takes the class with most particles. |
| `box_px` | 0 | The particles' box (px, even); 0: the map's box, or its field of view at a new pixel size. |
| `apix` | 0 | The particles' pixel size (Å); 0: the map's. The map is resampled exactly. |
| `particle_a` | 0 | The particle's diameter (Å): the circle in which the signal's variance is measured, and the imported set's particle size; 0: twice the largest distance from the box centre of a voxel above 10 % of the map's maximum. |
| `snr` | 0.1 | The signal-to-noise ratio defined above, at contrast 1; with `scale_sd` the set's mean is $\mathrm{SNR} \cdot e^{2 \sigma_s^2}$. |
| `ice_share` | 0 | The share of the noise variance that passes through the particle's CTF (0 to 0.9); the rest is white. |
| `bfactor` | 0 | The B-factor of the signal's fall-off (Å²); 0: none, so every resolution is as strong as in the map. |
| `scale_sd` | 0 | The standard deviation of the log contrast per particle; 0: every particle at contrast 1. |
| `shift_a` | 2 | The standard deviation of each particle's x and y shift (Å). |
| `defocus_min_um`, `defocus_max_um` | 0.8, 2.5 | The range each micrograph's defocus is drawn from (µm, underfocus positive). |
| `astigmatism_a` | 200 | Defocus U − V of every micrograph (Å), at a random angle. |
| `defocus_spread_a` | 0 | The standard deviation of each particle's defocus about its micrograph's (Å); four times it plus half `astigmatism_a` must stay below the smallest defocus, so no particle is overfocused. |
| `per_micrograph` | 100 | Particles per simulated micrograph (a defocus group). |
| `kv`, `cs`, `amp_contrast` | 300, 2.7, 0.1 | The optics of the CTF (kV, mm, fraction). |
| `seed` | 0 | The random seed: the same settings and seed give the same particles on every device, to floating-point rounding (the parameters and the noise are drawn on the CPU). |

## Reading the results

- **particles.png**: eight particles noise-free (top) and as simulated (bottom), with their angles.
- The summary names the *Import particles* job (`import_job`) and its extraction (`particles_job`), and reports the
  noise level in the units of the map's projections.
- truth.csv lists every particle's image name, micrograph, rot, tilt, psi, shift (Celeris's sign: the particle is the
  projection moved by the shift; RELION's origin is minus the shift), defocus and contrast.

## Pitfalls

- **SNR depends on the circle.** The same `snr` with a larger `particle_a` or box measures the variance over more
  background and gives a weaker signal per pixel. Report the SNR with the circle it was measured in.
- **No fall-off.** With `bfactor` 0 the high-resolution signal is as strong as the low; real particles fall off with a
  B-factor of roughly 50 to 150 Å² at the detector.
- **No micrographs.** Only particle images are made. Jobs that read micrographs or movies (picking, re-extraction,
  polishing) cannot run on the simulated set.
- **The map's symmetry.** A symmetric map gives particles whose orientation is defined only up to the group; compare
  recovered orientations with the truth modulo the group's operators.
