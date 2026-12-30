# Extract: cutting particle images out of the micrographs

## In plain words

Once the particles are found, each is cut out of the micrograph as a small square picture. From here on the program
works with this stack of small pictures and no longer with the large ones.

Two choices matter. The first is the size of the square. It must be clearly larger than the protein, because taking
the picture out of focus spreads the fine detail beyond the protein's outline ([[ctf]]). The second is how finely the
picture is stored. Small, coarse pictures make the first rounds of sorting fast, and the full detail is needed only
for the final map. It is normal to extract twice: coarse first, and fine once the good particles are known.

## The problem

*Extract particles* (Extract) cuts a box around every kept pick of a picking job ([[pick]], [[deeppick]],
[[templatematch]], [[filaments]]), centres it to a fraction of a pixel, optionally bins it by Fourier cropping, makes
the protein white and normalises it on the background. The result is a particle stack plus a table (position,
defocus, score, filament columns) that every 2D and 3D job reads. It can also re-extract the particles of a 2D or 3D
alignment at their *aligned* centres. Two numbers decide most of what comes after: the box size and the pixel size.

A particle's image is not confined to the particle. The CTF spreads every point of the object into rings
([[ctf]]): in real space, signal at resolution $d$ is displaced sideways by about $\lambda \Delta f / d$. A box that
holds only the particle cuts that spread signal off at high resolution, and the lost part cannot be recovered by any
later CTF correction. A box much larger than needed costs memory and time in every later job (3D volumes grow as the
cube of the box) and, on crowded micrographs, brings neighbours in. Binning trades resolution (Nyquist $2 \times$ the
pixel size) for speed, which is right for early 2D and ab initio work and wrong for the final refinement.

## The idea in simple terms

Out of focus, a sharp point becomes a set of faint rings, like the ripples around a pebble dropped into water: the
finer the detail, the wider its rings spread. To keep the fine detail of a particle, the box must hold those rings
too, not only the particle. The box is cut a little larger than the particle plus the spread of the finest detail you
want to keep, and the image is then scaled so that its noise, measured in the empty ring around the particle, has a
standard deviation of one. The picture leaves out that the spread depends on defocus and resolution (the next section
gives the formula), and that a larger box also takes in neighbouring particles.

## The model

**Box size.** For a particle of longest dimension $L$ (`particle_a`; 0 means 1.3 times the picker's diameter, which
is the short dimension), the automatic box edge in Å is

$$B = \max\left(1.5 L,\ L + \frac{2 \lambda \Delta f}{d}\right)$$

with $\Delta f$ the 90th percentile of the fitted micrographs' defocus (the larger of the two axes), at most 2 µm (2 µm
until 30 micrographs are fitted), and $d$ = `box_res_a` (5 Å): the particle plus its CTF-delocalised signal up to $d$ on both
sides ($\lambda$ the electron wavelength, [[ctf]]). At 300 kV ($\lambda$ = 0.0197 Å) and 2 µm the delocalisation term is about 158 Å, so a 160 Å particle gets a box of
about 318 Å. The box in micrograph pixels is the next FFT-friendly even size ($2^a 3^b 5^c$). With a negative-stain job
without CTF (`ctf` none) nothing is delocalised and the box is 1.5 $L$.

The measured cost of a small box at about 3 Å: on beta-galactosidase (EMPIAR-10204, 5,132 particles of the 24
tutorial movies at 0.885 Å per pixel, Refine3D at its defaults with D2 from the same start) Refine3D reached 2.95 Å
instead of 3.03 Å (corrected FSC at 0.143) when the box grew from 212 to 283 Å, and 2.96 Å at 340 Å
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/untraced-044.md)). On crowded micrographs a larger box was
neutral to worse (INX-6, EMPIAR-10291, 296 to 394 Å: the neighbours came in). The automatic box is a balance; the
Extract job warns when its box is under 1.5 times the particle.

**Fourier cropping.** A box of $n$ pixels at pixel size $a$, Fourier-cropped to $m < n$ pixels, has pixel size
$a\, n / m$ exactly: keeping the low frequencies of the spectrum (rows $0 \ldots \lceil m/2 \rceil - 1$ and the last
$\lfloor m/2 \rfloor$, columns up to $m/2$) is exact downsampling, with no aliasing and no interpolation blur
([[fourier]]). `raw_box` is $n$ (micrograph pixels), `box_px` is $m$; the particles' pixel size follows.

**Sub-pixel centring.** A pick at $(x, y)$ Å lies between pixels. The box is cut at the nearest pixel and moved by the
remaining fraction $(\delta_x, \delta_y)$ by a phase ramp,

$$P(\mathbf{k}) \leftarrow P(\mathbf{k})\, e^{2\pi i\, (k_x \delta_x + k_y \delta_y)}$$

before cropping, so no pick is left off-centre by up to half a pixel.

**Contrast and normalisation.** The images are not CTF-corrected or phase-flipped: every later job models the CTF
itself. Dark particles (cryo-EM) are inverted so the protein is white. Each image is set to zero mean and unit
standard deviation over its *background*: the pixels farther than 0.55 times the pick diameter from the centre (and
always those beyond 0.9 of the box radius),

$$x \leftarrow \frac{x - \mu_{bg}}{\sigma_{bg}}$$

so the noise level, not the particle, sets the scale. With `junk_mask` on, only the ring's ice pixels (by the region
map) are used where they are at least 30 % of the ring. Filament segments are normalised on the background beside the
tube (more than 0.6 width from the axis, inside the box's inscribed circle), because a ring around the box centre
would hold the filament itself where it leaves the box.

**Per-particle defocus.** When the MotionCtf job applied a local-defocus plane to a micrograph, each particle gets the
micrograph's defocus plus the plane at its position; otherwise the micrograph's. A phase plate's shift is carried too.

**CTF refocusing (experimental).** With `refocus` 2 or 3, each particle is cut in a window of 2 or 3 times the box,
normalised there, multiplied by its CTF, and only the centre box is stored. The product $c^2 s$ holds a part of the
signal that lies on the particle whatever the defocus, so a compact box keeps signal that the CTF had spread beyond it
([[ctf]]). The CTF in the product is the one the particle's table row gets. For an extraction from picks it is the
MotionCtf job's, as above. For an extraction from the particles of a refinement, a CtfRefine or a Polish job
(re-centred on them, or a Select job's particles), it is each particle's own refined defocus, astigmatism and phase
shift; a particle without a refined value takes the MotionCtf job's. A CTF B-factor and scale, where the particles
carry them, are copied into the table and applied by the later jobs, not multiplied into the image. Because the CTF is
part of the stored image, jobs with an image model of their own (CtfRefine, Subtract and others) do not take refocused
particles: extract with `refocus` 0, refine and run CtfRefine or Polish on those particles, then extract again with
`refocus` from them. Particles whose images CtfRefine corrects for beam tilt, trefoil, magnification or even
aberrations are refused, because the window is cut from the uncorrected micrograph and those corrections would be
lost.

**Re-centring.** A 2D or 3D alignment models each particle as its class or map shifted by $t$ inside the box, so the
particle's true centre is the old box centre plus $t$. Re-extracting at $c + t$ puts the particle in the middle of the
new box (needed before a larger box or a finer pixel size, where an off-centre particle wastes the box). Particles
whose new centres (or picked centres) come closer than `dedup_a` keep only the best-scoring one: two picks of one
particle converge on the same centre. The default is the duplicate distance every 3D job uses: half the pick diameter,
half the pick spacing for TemplateMatch picks, half the segment step for filaments. Re-centred particles whose new
centre lies outside the micrograph are not extracted; a window that only partly leaves the micrograph is filled by
reflection, as for any pick near the edge.

## A worked example

A particle 160 Å long, picked on micrographs of 1.0 Å per pixel at 300 kV whose 90th percentile defocus is 2 µm or
more: the automatic box is
$\max(240, 160 + 158)$ = 318 Å, which becomes 320 pixels, the next even size of the form $2^a 3^b 5^c$. For a first 2D
classification `box_px` 160 crops it to 2.0 Å per pixel (Nyquist 4.0 Å), a quarter of the pixels and of the memory.
For the final refinement the same picks, re-centred, are extracted again without cropping: 1.0 Å per pixel, Nyquist
2.0 Å. Aiming at 3 Å, `box_res_a` 3 gives a box of 450 pixels, because the spread at 3 Å is
$2 \cdot 0.0197 \cdot 20000 / 3$ = 263 Å.

Figure 1 shows why. A small protein (adenylate kinase, about 60 Å, from PDB 1AKE) imaged at 2 µm defocus, without
noise and low-passed to about 4 Å, rings far beyond its edge (left); the automatic box of 240 Å holds those rings.
Phase flipping (middle) gathers much of the signal back onto the particle, but not what the CTF's zeros removed. The
right panel is the automatic box against particle size: for small particles the spread dominates, and the box grows
with defocus more than with the particle.

{{figure extract-box "Left: the projection of a 60 Å particle imaged at 300 kV and 2 µm defocus (noise-free, low-passed to about 4 Å) in its automatic box of 240 Å, with the particle and the start of the background ring on which the image is normalised. Middle: the same image phase-flipped. Right: the automatic box edge from `celeris.picking.box_for` against the particle's longest dimension, for 1, 2 and 3 µm defocus and signal up to 5 Å; the dashed line is the lower limit of 1.5 times the particle."}}

## The algorithm

1. Fix the boxes when the job is made (or when its Pick job gets a diameter): `raw_box` or the automatic box, `box_px`
   or no binning, the pixel size from them.
2. Per micrograph: the picking job's kept picks (only a Select's particles with `select`; only micrographs within the
   MotionCtf panel's limits with `micrograph_limits` panel), or, with `recenter`, the aligned particles' new centres
   de-duplicated.
3. Gather all boxes of a chunk from the dose-weighted micrograph (reflect-padded at the edges) in one indexed read.
4. FFT, sub-pixel phase shift, Fourier crop to `box_px`, inverse FFT, invert for dark particles.
5. Normalise on the background (filaments: beside the tube).
6. Write the stack (float16 by default) and the particles' rows: position, pick position, score, local standard
   deviation, defocus columns, phase shift, filament columns; optionally RELION / cryoSPARC files at the end.

## In the code

The automatic box from the particle and its CTF delocalisation:

{{code celeris.picking.box_for}}

The job's box arithmetic in pixels (the Extract form runs the same arithmetic in JavaScript):

{{code celeris.pipeline_jobs.box_numbers}}

Exact Fourier cropping of a half spectrum (note the odd-size middle row):

{{code celeris.preprocess.crop_half}}

The extraction itself: one gather per chunk, the phase-ramp centring, the crop, the background normalisation.

{{code celeris.picking.extract}}

Re-centring: the aligned centre is the centre in the extraction the alignment used plus its shift.

{{code celeris.pipeline_jobs._aligned_centres}}

Filament segments' normalisation beside the tube:

{{code celeris.filament.normalize_segments}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `particle_a` | 0 | Longest particle dimension (Å): the automatic box and the 2D particle mask. 0: 1.3 times the picking job's diameter. |
| `raw_box` | 0 | Box in micrograph pixels (moved to the nearest FFT-friendly even size); 0: automatic. |
| `box_px` | 0 | Box saved after Fourier cropping (at most `raw_box`): binning. The pixel size is the micrograph's times `raw_box` / `box_px`; 0: no cropping. Binned for 2D and ab initio, unbinned (or nearly) for the final refinement. |
| `box_res_a` | 5 | The resolution (Å) whose delocalised signal the automatic box holds. Lower it for a refinement aiming beyond 5 Å. |
| `dark` | pick | pick: as the picking job found the particles (cryo-EM: inverted to white protein; stain: kept); on: invert; off: keep. |
| `select` | 0 | Extract only a Select job's particles (by uid). |
| `recenter`, `dedup_a` | 0, -1 | Re-extract a 2D / 3D alignment's particles at their aligned centres; the de-duplication distance (Å; -1: the distance every 3D job uses; 0: keep all). |
| `refocus` | 0 | Experimental: 2 or 3 cuts each particle in a window of that many boxes, multiplies it by its CTF and stores the box; 0: off. |
| `micrograph_limits` | panel | panel: leave out micrographs outside the MotionCtf page's limits or rejected there by hand (micrographs only flagged are extracted and counted); none: every picked micrograph. |
| `junk_mask` | auto | columns: per-particle `junk_box` (the share of the box on thick ice, edges or contamination by the region map) and `junk_dist_a` (Å to the nearest such region) for filters; on: also normalise on the ice of the background ring only; off: neither. auto: columns on cryo-EM (filament segments too), off on negative stain. A region map that calls more than 75 % of its micrograph junk is not believed: its particles get no values (NaN), and a range rule that keeps the clean side (`junk_box` up to a value, `junk_dist_a` from a value) keeps particles without a value, while a rule that keeps the junk side does not. A column to look at and to filter on (ParticleSets rules, the Live gate), not a rule. |
| `membrane_subtract` | off | Subtract traced membranes (vesicles, enveloped particles) from the micrograph before cutting, so that the bilayer, much denser than the proteins on it, does not drive their alignment. |
| `particle_format`, `dtype` | project, float16 | Particle stacks on disk: as the project's setting, MRC, compact int8 (half the size of float16) or int8 with zstd (about 2.6 times smaller); `dtype` (float16 or float32) applies to MRC only. |
| `export` | none | Also write particles.star (RELION) and / or particles.cs (cryoSPARC) at the end. |
| `gpus` | auto | GPUs the queue runs the job on; several share the micrographs. |

## Reading the results

- The form's preview shows averaged picked particles with the box drawn and the CTF spread around them: the box
  should hold the particle with room to spare, and the averages should be centred. Off-centre averages after a 2D
  classification are what re-centring fixes.
- The summary gives particles, the boxes (raw and saved), the pixel size and its Nyquist ($2 \times$ the pixel size):
  no job after this can resolve finer than that Nyquist.
- An Extract warns when the box is under 1.5 times the particle: CTF-delocalised signal is lost at high resolution.
- Re-centring reports how far the aligned centres moved from the picks (median and 95th percentile): a few Å is
  normal; tens of Å mean the picks were systematically off (or picked on a neighbour) and re-centring was worth it.
- Next: [[class2d]] on a binned extraction; later re-extract a selection, re-centred and with a larger, finer box, for
  [[refine3d]].

## Pitfalls

- **A box that is too small** for the resolution you aim at loses the delocalised signal for good; no later job can
  recover it. Lower `box_res_a` before the final extraction.
- **Binning for the final refinement.** Nyquist is twice the pixel size: a 2 Å pixel cannot give a map better than
  4 Å. Re-extract from the micrographs, not from a binned stack, when you need the high frequencies.
- **The wrong contrast.** `dark` pick follows the picking job; negative-stain picks treated as dark give inverted
  particles. Check the averages in the form's preview.
- **Duplicates after re-centring.** Two picks of one particle converge on one centre; `dedup_a` removes them, and the
  3D jobs remove them again before any half split.
