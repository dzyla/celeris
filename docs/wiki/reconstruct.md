# Reconstruct: a 3D map from images at known poses

## In plain words

Once it is known from which direction every picture was taken, the 3D map can be computed. Imagine shining each picture
back through an empty block, from the direction it was taken. Where the beams of many pictures agree, the protein
appears; everywhere else they cancel. This is the same principle as a CT scan in a hospital, except that the scanner
does not move around one patient: thousands of copies of the protein happen to lie in the ice in different ways.

Two things decide how good the map gets: how many pictures there are, and whether they come from enough different
directions. More pictures cannot replace a missing direction. If all proteins lie on the same side, the map is stretched
along the beam, however many of them there are.

## How the slices fit together

The program does this with waves ([[fourier]]). Written as waves, each picture is a flat slice through the centre of a
ball, and the ball is the map written as waves ([[projection]]). Any two slices cross in a line, the **common line**.
Both pictures have measured the same waves there, so along this line they must agree.

{{demo slices "Two simulated pictures of one chain of beta-galactosidase (PDB 5A1A), written as waves, and their slices in the ball. Bright: strong waves; the broad ones are in the centre. The yellow line is where the two slices cross, and it is marked in both pictures. The plot shows the waves of both pictures along their marked lines, each size of wave relative to its usual strength, because fine waves are much weaker than broad ones. One chain is used because the whole protein is symmetric, which would add more lines that agree."}}

Four things to try:

1. **Turn picture 2.** The yellow line moves in both pictures, and the two curves stay on top of each other.
2. **Compare another line instead.** The curves no longer match. Only the crossing is shared.
3. **Insert more pictures.** Each new slice crosses all the others, always through the centre. The middle of the ball
   fills first and the outside last, which is why fine detail needs many pictures.
4. **Add noise.** In two noisy pictures the line can hardly be recognised. So the program does not search for single
   lines: it compares each picture with a map made of all of them ([[refine3d]], [[initialmodel]]).

## From slices to a map

{{demo reconstruct "A reconstruction computed in your browser from simulated pictures of beta-galactosidase (PDB 5A1A, 64 pixels of 4 Å). Left: a dot for the direction of every picture, on a globe seen from a fixed place. Middle: the map from these pictures. Right: the protein at the same coarse detail. Both surfaces enclose the same volume. The directions are known exactly and no symmetry is used; real particles need far more pictures, because their noise is much stronger."}}

Four things to try:

1. **Start with one picture and turn the map.** It is a rod that runs in the direction the picture was taken from: one
   picture says nothing about depth.
2. **Add pictures from every direction.** The shape appears first, and detail follows as the noise averages out. Switch
   the noise off to see how much detail it still hides at 400 pictures.
3. **Choose "One side only" with 400 pictures, and turn the map.** From the front, where you start, the outline is
   right. From the side the map is stretched. This is the **preferred orientation** problem of many real samples.
4. **Choose "A ring around it".** No picture was taken from the top, and still the map is complete, because the
   slices of a full ring leave no gap ([[projection]]).

## The problem

Each particle image $x_i$ is a noisy, CTF-blurred projection of an unknown map $V$ at a known orientation $A_i$ and
shift $t_i$, known from a refinement, a 3D classification, template matching or another program. **Reconstruction**
estimates the $V$ that explains all the images best. Nothing is searched: it is the reconstruction step of a
refinement on its own. It is the job for the map of a subset, of other images of the same particles (a re-extraction, a
polished set), or of the same particles with other reconstruction settings. Done naively in real space it is a linear
problem with millions of unknowns; in Fourier space it splits into one small problem per Fourier voxel.

## The idea in simple terms

By the central slice theorem ([[projection]]), the 2D Fourier transform of each image is a plane through the centre of
the map's 3D Fourier transform, at the image's orientation. Reconstruction is therefore a filling-in: every image
paints its plane into a 3D grid, and where many planes cross a grid point, their values are averaged. Points near the
centre of Fourier space (coarse detail) are crossed by every plane; points far out (fine detail) by few, so the fine
detail is the noisiest and needs care where no plane passes.

The picture leaves out two things that the model adds: each image's plane is multiplied by its CTF ([[ctf]]), which
has zeros, so the average must be weighted; and the planes are not exactly planes, because the electron's wavelength
curves them into the Ewald sphere, which matters for thick particles at high resolution.

## The model

With the CTF $c_i(k)$ of image $i$ and noise $N_i$ of variance $\sigma^2(k)$ at the 2D frequency $k$ (Å⁻¹):

$$X_i(k) = c_i(k)\, e^{-2\pi i\, k \cdot t_i}\, \hat{V}(A_i^T k) + N_i(k)$$

Every image frequency $k$ lands at the 3D point $A_i^T k$ of the map's spectrum $\hat{V}$. Gathering the equations of
all images that pass near a 3D voxel $q$ gives a weighted least-squares problem for that voxel alone:

$$\hat{V}(q) = \frac{\sum_i w_{iq}\, c_i\, X_i^{\prime}}{\sum_i w_{iq}\, c_i^2 + \lambda(|q|)}$$

where $X_i^{\prime}$ is the image with its shift removed and $w_{iq}$ the interpolation weight of image $i$'s slice at
voxel $q$. The numerator and the denominator are accumulated by **back-projection**: every image is inserted once into
a numerator grid (image times CTF) and a weight grid (CTF squared). With a per-particle contrast scale $a_i$ (from a
refinement with `particle_scale`), $c_i$ becomes $a_i c_i$ in both.

The term $\lambda$ is the **regulariser**. Where many images reach a voxel it hardly matters; where few do, it stops
the noise there from being divided by a small weight and amplified. Three choices exist:

- **fixed** (the default, as in Refine3D): 2 % of the shell's mean weight.
- **FSC Wiener term** (`wiener` > 0): $\lambda = \bar{d}\,(1 - \mathrm{FSC}) / (T\, \mathrm{FSC})$ per shell from the
  half maps' FSC, with $\bar{d}$ the shell's mean weight: the maximum a posteriori term of Scheres (2012a) with
  regularisation parameter $T$ = `wiener`. It assumes the views sample Fourier space evenly.
- **sampling** (the Wiener filter measured from the data): with $x_1, x_2$ the two half maps' estimates $num / den$ of
  a voxel and $d_1, d_2$ their weights,

$$\tau^2 = E\,[\mathrm{Re}(x_1 \bar{x}_2)], \qquad c = E\left[\frac{|x_1 - x_2|^2}{1/d_1 + 1/d_2}\right], \qquad \lambda = c / \tau^2$$

  per shell: the signal power from the cross term (noise does not correlate between independent halves) and the noise
  constant from the difference. It stays right however unevenly the views sample Fourier space, which matters under
  preferred orientation ([[fsc]], [[rebalanceviews]]). On simulated particles with 85 to 97 % of the views within 20°
  of one direction, at true poses, the real-space correlation with the truth rose from 0.66 to 0.77 (fixed) to 0.76 to
  0.81 (sampling); with uniform views the two were the same.

All three are direct solves of the gridded numerator and weight, voxel by voxel; Reconstruct and the single-particle
refinements (Refine3D, LocalRefine, HeteroRefine) use one of them. An iterative least-squares solver with a matched projector
(`celeris/reconstruction_cg.py`, an explicit real-space prior) exists for experiments only; no job uses it.

## Gold-standard halves

The particles are split into two half sets, each reconstructed alone; their agreement per shell, the Fourier shell
correlation, is the resolution measure ([[fsc]]; Scheres and Chen 2012). With `halves` auto a particle keeps the half it was refined in, so
the halves stay independent from the refinement on; random makes a new split (`seed`). Particles whose centres are
closer than the duplicate distance are removed before the split.

## Ewald sphere correction

The central slice theorem holds for a thin specimen. An electron of wavelength $\lambda$ records the frequencies on the
Ewald sphere, which leaves the central plane by

$$\zeta(k) = \frac{\lambda\, k^2}{2}$$

at the 2D frequency $k$ (DeRosier 2000; Russo and Henderson 2018). Under the weak-phase approximation each image
frequency then holds two **single side bands**, one from each cap of the sphere:

$$X_i(k) = a_i(k)\, \hat{V}(A_i^T (k, +\zeta)) + \bar{a}_i(k)\, \hat{V}(A_i^T (k, -\zeta)), \qquad a_i = \frac{c_i - i\, q_i}{2}$$

with $q_i$ the CTF with its phase turned by 90° ($c_i = \sin\chi$, $q_i = \cos\chi$ up to the envelope). For
$\zeta \to 0$ the two terms add up to the flat model $c_i \hat{V}(A_i^T k)$. The correction inserts every image twice,
$X_i \bar{a}_i$ at $(k, +\zeta)$ and $X_i a_i$ at $(k, -\zeta)$, each with the weight

$$w_i(k) = A\, \frac{c_i^2}{2} + (1 - A)\, \frac{c_i^2 + q_i^2}{4}$$

where $A$ is the share of the particle's two delocalised side-band images that overlap: discs of the particle's
diameter $D$ whose centres lie $s = 2\, |\lambda\, \Delta f\, k - C_s \lambda^3 k^3|$ apart (Russo and Henderson 2018,
eq. 6). Where they overlap, the two insertions add up to the flat one ($c^2$); where they are apart, each side band is
its own measurement of its cap and gets its matched weight $|a|^2$. Wolf et al. (2006) and Zivanov et al. (2018)
describe related corrections.

**The hand.** Which cap gets which side band depends on the direction of the curvature in the map's frame, and so on
the map's hand: the right sign for a map is the wrong one for its mirror image, and the wrong sign is worse than none.
`ewald` both reconstructs flat, +1 and −1 at the same poses, measures the three in one mask and keeps the best
corrected FSC in the band from 1.25 times the resolution to the resolution. A real curvature shows as an
antisymmetric signature: one sign gains and the other loses against flat. The band means carry an error of
$(1 - \mathrm{FSC}^2) / \sqrt{n}$ per shell, $n$ the independent Fourier voxels of the shell in the mask; a sign counts
as measured when the gap between the two signs is at least 3 errors (`hand_z`). On beta-galactosidase (EMPIAR-10204,
5,143 particles, D2, 2.87 Å) −1 gained 0.010 over flat while +1 lost 0.021, a gap of 3.1 errors, and the −1 map also
agreed better with the deposited model (PDB 6CVM). On simulated images without curvature both signs lost against flat
and alike (gaps of 0.001 to 0.010 at an error of 0.017).

**When it matters: a worked example.** The curvature matters once $\zeta$ approaches the particle's own Fourier
resolution $1/D$. At 300 kV, $\lambda$ = 0.0197 Å. DeRosier (2000) gives the thickness to which a projection still
matches the image to resolution $d$ as $D = 2p\, d^2 / \lambda$, with $p$ set by the phase error tolerated; the
commonly used $p \approx 0.7$ gives $d = \sqrt{\lambda D / 1.4}$, which is 1.6 Å for a 180 Å particle and 2.9 Å for a
600 Å one. The depth of field for a phase shift of at most 90° (Downing and Glaeser 2018), $D = d^2 / (2\lambda)$,
gives the coarsest of the limits, $d = \sqrt{2 \lambda D}$: 2.7 Å for a 180 Å particle and 3.8 Å for a 360 Å one. The
job states where its map stands against this last limit; "no gain expected" means the map is coarser than all of them.

## The algorithm

1. Read the poses (rotation, shift, half set, optional per-particle defocus and contrast scale) of the poses job,
   matched to the particle images by particle id; keep only `classes` or particles with a fit of at least `min_fit`
   when set; remove duplicates.
2. Load the images and Fourier-crop them to the working box (`max_res_a` or `box_px`).
3. Back-project: each image times its CTF, shifted, inserted at its orientation into its half's accumulators with
   trilinear weights on a padded grid (`pad`); symmetry (`sym`) is applied once to the accumulators at the end.
4. Solve every voxel (numerator over weight plus regulariser) for each half.
5. Mask, FSC corrected for the mask by phase randomisation ([[fsc]]), the map weighted by $\sqrt{2F/(1+F)}$ (Rosenthal and Henderson 2003; unless
   `wiener` already filtered it), and sharpened ([[sharpen]]).

## In the code

The back-projection of the particles, shared among the GPUs:

{{code celeris.reconstruct.backproject}}

One batch of images into a volume: the trilinear insertion on the padded half grid.

{{code celeris.abinitio.Volume.insert}}

The fixed and FSC regularisers, and the one measured from the halves:

{{code celeris.abinitio._regularise_solve}}

{{code celeris.abinitio.sampling_wiener}}

The side bands' weights and the choice between the signs:

{{code celeris.ewald.sideband_weight}}

{{code celeris.ewald.compare}}

## Settings

The inputs are the particles, the poses job and, optionally, `compare`: a job with a map on the same grid to compute
the FSC against.

| Setting | Default | What it changes |
|---|---|---|
| `sym` | C1 | The point group imposed on the map; the poses job's own symmetry is not taken over. |
| `classes` | () | With poses from a job with classes (HeteroRefine, Class3D, ModeMaps): only the particles of these 1-based classes. |
| `max_res_a`, `box_px` | 0, 0 | The working box, as a resolution limit or in pixels (0: the particles' Nyquist). Finer means larger, slower volumes. |
| `halves`, `seed` | auto, 0 | auto keeps each particle in its refinement half; random makes a new split with this seed. |
| `min_fit` | 0 | Only particles whose pose score (the poses job's fit; for TemplateMatch the z-score) is at least this. |
| `pose_defocus` | on | Use a per-particle defocus the poses job carries (TemplateMatch: each pick's best defocus plane). |
| `particle_scale` | on | Insert each image with the contrast scale the poses job holds, as the refinement did; without it a Reconstruct at a refinement's poses does not reproduce its map. |
| `particle_weights` | off | A relative B-factor per particle, fitted from the other quarter of its own half set ([[refine3d]]). At Refine3D poses, map-model FSC: beta-galactosidase 0.5378 to 0.5421 (weights given to random particles: 0.5352), apoferritin (EMPIAR-10216) 0.6933 to 0.6980. |
| `mask` | auto | The solvent mask of the FSC and map.mrc: auto (from the map), none (the soft particle sphere), or a MaskCreate job or .mrc. |
| `diameter_a` | 0 | The particle diameter for the sphere and the mask (0: from the extraction). |
| `regulariser`, `wiener` | fixed, 0 | fixed, sampling, or the FSC Wiener term with this parameter (see the model). |
| `pad` | 0 | Padding of the 3D spectra (0: 2 if it fits the GPU, else 1). |
| `soft_final`, `soft_step_deg` | 0, 0.5° | 1: after the reconstruction, one iteration in which each half is searched locally (at this step) against its own half map and each particle inserted at the local poses holding 99 % of its posterior; the written poses stay the input's. Not with the Ewald correction, per-particle defocus, `reweight` or `wiener`. |
| `ewald` | off | Ewald sphere correction: off, +1, −1, both (the best of flat, +1 and −1; ewald_fsc.png), auto (the sign a CtfRefine measured). |
| `refocus_a` | 0 | Experimental: the images multiplied by their CTF, cut to a compact box of this size (Å) and whitened. |
| `sharpen`, `local_res`, `mtf`, `mtf_apix` | on, off, empty, 0 | Sharpen with the job's mask; local resolution; the detector MTF and its pixel size ([[sharpen]]). |
| `local_reg` | off | Also write each half regularised from its own map (half1_lr.mrc, half2_lr.mrc, [[localreg]]); a refinement continued from the job starts from them. The FSC and map.mrc stay those of the raw halves. |
| `local_reg_window`, `local_reg_power`, `local_reg_kappa`, `local_reg_noise` | 1, 1, 3, fsc | The local regularisation's options ([[localreg]]). |
| `reweight`, `reweight_gamma` | off, 0.5 | Experimental: weight each particle by (median view density / its view's density) to this power. Measured worse than off on simulated preferred orientation; [[rebalanceviews]] is the measured route. |
| `compare_class` | 0 | When the comparison job has classes: compare with this class's map (0: the largest). |
| `omit_composite` and `omit_*` | off | With TemplateMatch poses: the omit composite map (below). |
| `keep_duplicates`, `gpus`, `scratch` | off, auto, auto | Keep particles picked twice (they inflate the FSC); GPUs; the scratch copy of the stacks. |

## Omit composite maps (template-matching poses)

A map made at the poses of template matching ([[templatematch]]) carries the template's bias within the search band:
noise aligned to a template reproduces the template. With `omit_composite` the job asks, region by region, whether the
particles hold a region without the template's help (Lucas et al. 2023; Zhang et al. 2026).

The atomic model the template was made from (`omit_model`, in the template map's frame; `omit_chains`,
`omit_residues`) is cut into segments of `omit_segment` (10) consecutive residues, sharing `omit_overlap` (0), at most
`omit_max_segments` (40). For segment $k$ the omit template is the template with the density within `omit_radius_a`
(3 Å) of the segment's atoms removed, at every symmetry copy, before its low-pass. The picks' poses are refined against
it on the micrographs at their known positions, each start first turned by `omit_jitter_deg` (0: the search's angular
step) and moved up to a pixel, so that the pose is found again rather than kept. A control arm refines the same starts
against the full template. With $V_k$ the map of arm $k$, $V_F$ the full-template arm's map, each less its solvent
level, and $m_k$ the soft mask of the segment's region,

$$\Omega_k = \frac{\sum m_k V_F - \sum m_k V_k}{\sum m_k V_F}$$

is 0 when the omitted region's density comes back in full and 1 when none of it does. The composite is
$C = \sum_k w_k V_k$ with weights $w_k = m_k / \max(1, \sum_j m_j)$, for each half set. Its masks correlate the halves
by themselves, so the same composite is made from half maps whose phases are randomised past `omit_control_a` (0: where
the unmasked FSC of the template-match map falls below 0.8; Chen et al. 2013), and the mask-corrected FSC is reported.

The job first checks that the model sits in the template (correlation of the blurred model with the template at least
0.6). On beta-galactosidase (EMPIAR-10204 micrographs, 7,903 template-match picks, deposited map EMD-7770 as the
template, PDB 6CVM fitted into it) nine segments of 20 residues, omitted at all four D2 copies, read $1 - \Omega$ of
0.997 to 1.001; the omit arms' poses moved 0.01 to 0.04° from the full arm's. In a simulation, a protrusion present
only in the template read 0.12 among picks that were mostly fits to noise, and a protrusion present in the particles
read 0.99.

What it does not show: the picks are those the full template found (detection bias stays: Zhang et al. searched again
with each omit template); the low-passed omit template still carries part of the region's density from neighbouring
atoms (`template_leak`, 0.18 to 0.28 on beta-galactosidase); the composite's FSC is regional and can be finer than the
whole map's; and on large particles a small omission does not move real poses, so $\Omega$ near 0 is expected whether
or not the region was biased.

{{code celeris.tmomit.region_numbers}}

## Reading the results

- **Resolution** is the corrected masked FSC at 0.143. A map made at the poses of a refinement should match that
  refinement's number; a subset's better number means a better subset (or, if worse, a smaller, noisier one).
- **The directional FSC and the view plot** say whether all directions are measured. A narrow range of views gives a
  map smeared along the missing directions, whatever its global FSC says ([[fsc]]).
- **`compare`**: the FSC of this map against another one on the same grid (a deposited map, another job's map): an
  independent check.
- **Ewald**: with both, ewald_fsc.png shows flat, +1 and −1 and the summary which was kept and whether the hand test
  passed.
- **Template-matching poses**: a resolution within the search band is warned about (the half maps share the
  template's bias there). The omit table (omit_segments.csv) lists per segment `density_ratio` ($1 - \Omega$ against
  the full-template arm), `ratio_tm` (against the map at the template-match poses), `template_leak`, the correlation with
  the full-template map in the region and its phase-randomised control. A region the particles hold reads near 1; one
  only the template held reads near 0.

## Pitfalls

- **New random halves after a refinement.** `halves` random puts particles that were aligned against one half's map
  into the other half; the FSC is then no longer gold-standard. Keep auto.
- **The wrong Ewald sign** makes the map worse than no correction. Use both or auto, not a fixed sign, unless the hand is
  known.
- **Template-matching maps** report the template's resolution within the search band, not the particles'.

## References

{{refs scheres2012a scheres_chen2012 rosenthal_henderson2003 chen2013 derosier2000 russo_henderson2018 wolf2006 downing2018 zivanov2018 lucas2023 zhang2026}}
