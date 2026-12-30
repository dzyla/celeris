# Fourier transforms, sampling and filters

## In plain words

Any picture can be taken apart into waves: broad, gentle waves that carry the overall shape, and narrow, rapid waves
that carry the fine detail. Adding all the waves together gives the picture back. Nothing is lost on the way; it is
the same picture written in another form, called its **Fourier transform**.

This form is used everywhere in cryo-EM because it sorts a picture by the size of its details. Questions that are hard
to ask of pixels become easy: how fine is the detail that can still be trusted, which detail sizes did the microscope
weaken, how much smaller can the picture be made before something is lost. When another page speaks of "low
resolution" or "high resolution", it means the broad waves or the narrow ones.

{{demo fourier "A simulated picture of a 24 Å thick layer of beta-galactosidase (PDB 5A1A), without noise. Middle: the strength of its waves on a logarithmic scale, the broadest in the centre and finer ones further out; the waves that are left out are dark. Right: the kept waves added up."}}

Three things to try:

1. **Keep the broader waves and move the slider to the right.** First there is a blob, then a shape, then the chain.
   This is what happens to a map as its resolution improves.
2. **Look at the share of the waves.** The whole outline of the protein is held by a very small part of them. This is
   why the first steps of processing can work with small pictures and be fast.
3. **Keep the finer waves instead.** The edges and the texture stay, the body disappears.

## The problem

Almost every computation in Celeris happens on the Fourier transforms of the images and maps, not on their pixels.
Reading the other pages needs a few conventions: how a transform is laid out and scaled, what sampling and Nyquist
mean for your pixel size and box, how Fourier cropping (binning) works, which filters the jobs use, and why 3D volumes
live on a grid twice the size of the map. This page gives them, with the reasons.

## The idea in simple terms

A Fourier transform writes an image as a sum of waves, the way a chord is a sum of notes: each wave has a direction,
a spacing (its spatial frequency, how many cycles fit across the image) and a strength and phase. Coarse features are
long waves near the centre of the transform; fine detail is short waves far from it. "Resolution" is then simply how
far out from the centre the waves are still right. The picture leaves out that the image is a finite grid of pixels:
only a finite set of waves exists, and the finest one, the Nyquist frequency, is set by the pixel size.

Four facts make Fourier space the natural place for cryo-EM:

- **Blurring is multiplication.** The microscope's contrast transfer function ([[ctf]]), the detector, dose damage
  and every low-pass filter act on an image as a convolution in real space, which is a product, frequency by
  frequency, in Fourier space.
- **A shift is a phase ramp.** Moving an image by $t$ multiplies each Fourier coefficient by a phase; a search over
  shifts needs no resampling, and sub-pixel shifts are exact.
- **A projection is a central slice.** The 2D transform of a projection of a map is a plane through the centre of the
  map's 3D transform ([[projection]]). Reconstruction becomes filling a 3D grid with planes.
- **Resolution is a radius.** Detail of size $d$ lives at spatial frequency $s = 1/d$, so "the map is good to 3 Å"
  means "its Fourier coefficients are right out to radius $1/3\ \mathrm{\AA}^{-1}$" ([[fsc]]).

## The discrete transform, as Celeris scales it

An image is $b \times b$ pixels of size $p$ (Å), so its box edge is $L = b\,p$ (called `box_a` in the code). Its
discrete Fourier transform, with frequencies $k = (k_x, k_y)$ in **cycles per box** (integers), is

$$X(k) = \frac{1}{b^2} \sum_{r} x(r)\, e^{-2\pi i\, k \cdot r / b}$$

The $1/b^2$ on the forward transform is PyTorch's `norm="forward"`, used everywhere (images, class averages, 3D
volumes). With it $X(0)$ is the image's mean, and, more usefully, the value of a coefficient does not depend on the box
for a fixed field of view: a 256-pixel and a 128-pixel sampling of the same 300 Å area have the same $X(k)$ at every
frequency both have. Cropping or padding a spectrum changes which frequencies exist, never the values of those kept.
That is why the engine can store each particle's spectrum once at its working box and cut out smaller boxes for the
early, low-resolution iterations without any rescaling.

A frequency $k$ in cycles per box is a spatial frequency $s = |k| / L$ (in Å⁻¹) and a resolution $d = L / |k|$ (Å).
Frequencies at the same rounded radius $\mathrm{round}(|k|)$ form a **shell**; noise spectra, signal power, FSC curves
and B-factor fits are all per shell.

**A worked example.** Particles in a box of $b$ = 256 pixels of 1.2 Å have $L$ = 307.2 Å. Shell $|k|$ = 10 is
resolution $307.2 / 10$ = 30.7 Å, shell 100 is 3.07 Å, and the last shell, $|k| = b/2$ = 128, is the Nyquist
resolution 2.4 Å. Figure 1 shows an image, its amplitude spectrum with three such shells drawn, and the half of the
spectrum that is stored.

Images are real, so $X(-k) = \overline{X(k)}$ (Friedel symmetry) and only half of the plane is stored: the real FFT
`rfft2` keeps columns $k_x = 0 \ldots b/2$ and all rows, $b \times (b/2+1)$ numbers. Rows are in FFT order
($0, 1, \ldots, b/2-1, -b/2, \ldots, -1$); every spectrum in the code is indexed this way.

One consequence matters for anything summed over a half spectrum (a log-likelihood, a power): the $k_x = 0$ column
holds each frequency together with its Friedel mate, so it must count half, in the 3D scores and in 3D insertion
alike. The 2D engine also halves the Nyquist column $k_x = b/2$ of an even box, which is its own mate in the same way.
Counted twice, that column made the pose errors of a simulated particle slightly larger, with no bias.

{{figure fourier-spectrum "Left: a projection of adenylate kinase (PDB 1AKE, Cα atoms as a density map) with a little noise, 128 pixels of 1.5 Å. Middle: the logarithm of its amplitude spectrum, zero frequency in the centre, with the shells of 20 Å, 6 Å and the Nyquist resolution of 3 Å. Right: the half plane `rfft2` stores for a box of 8: columns $k_x$ = 0 to 4, rows in FFT order; the columns $k_x$ = 0 and $b/2$ (second colour) count half in sums over the half plane."}}

## Shifts are phase ramps

Moving an image by $t$ (Å) multiplies its transform by a phase:

$$x(r - t) \;\longleftrightarrow\; X(k)\, e^{-2\pi i\, k \cdot t / L}$$

The 2D classifier evaluates a whole grid of translations this way: the ramp factorises into an $x$ part and a $y$
part, so all shifts of all rotated references against a batch of particles are two batched complex matrix products
([[likelihood]]). Shifts are exact at any sub-pixel value; nothing is interpolated.

## Sampling and Nyquist

A pixel size $p$ can represent frequencies up to $1/(2p)$: the **Nyquist** frequency, at $|k| = b/2$, resolution
$2p$. Anything finer in the specimen is either lost (if the detector integrated it) or aliased (folded back to a
lower frequency, if it was sampled without a filter). Two choices follow:

- The **pixel size of the particles** (the micrograph's pixel times Extract's `raw_box` / `box_px`, [[extract]]) must
  put Nyquist beyond the resolution you hope for, with margin: a map at 3 Å needs particles at 1.5 Å/px or finer, and it usually helps to
  have the last few shells beyond the target.
- The **working box** of a job only needs the frequencies it uses. The 2D engine keeps every particle at a box
  $b_{max} = 2\,\lceil L / d_{max} \rceil + 4$ (rounded to even, `max_res_a` = $d_{max}$), Nyquist a couple of shells
  past the finest resolution it will ever use, and smaller boxes in the early iterations; 3D refinements likewise
  load at `max_res_a`. Fewer frequencies are less memory and less time; frequencies beyond the data's signal only add
  noise to the comparisons.

## Fourier cropping is binning

Keeping only the frequencies $|k_x|, |k_y| < b'/2$ of a spectrum and transforming back gives the same field of view
sampled on $b' < b$ pixels: the pixel grows to $L / b'$. With `norm="forward"` the kept values need no rescaling. This
is exact downsampling, the band-limited (sinc) interpolation of the image, with no aliasing and no blur below the new
Nyquist. Real-space binning (averaging 2 × 2 pixels) instead multiplies the spectrum by a cosine-shaped curve that
damps the frequencies near the new Nyquist, and lets the frequencies above it alias in. Figure 2 measures both on white
noise: Fourier cropping keeps every kept frequency at full amplitude and folds nothing in (apart from the Nyquist row
itself), while the 2 × 2 average keeps about 0.7 of the amplitude at the new Nyquist and folds in about half as much
power from above it. (The average also shifts the image by half an original pixel; that phase ramp is transfer, not
loss, and the figure counts it as such.) Celeris bins in Fourier space everywhere: MotionCtf's `bin` (super-resolution movies to physical
pixels, or coarser), the picker's binned micrograph, Extract's saved box, the engine's working box, the masks' working
grid. MotionCtf's `mode` laptop and screen are the exception: they bin the frames in real space, for speed, and the job
says so.

{{figure fourier-binning "Binning 64 images of white noise from 256 to 128 pixels, by Fourier cropping (`celeris.engine.ft_resize`) and by averaging 2 × 2 pixels (the real-space binning of MotionCtf's fast modes). Left: the magnitude of the transfer of each kept frequency, per shell. Right: the power left after the complex transfer of the left panel (amplitude and phase) is taken out, that is, power aliased in from above the new Nyquist, relative to the signal's."}}

{{code celeris.engine.ft_resize}}

`ft_resize` crops (or zero-pads) half spectra: the first and last $h$ rows and the first $h+1$ columns of the old
spectrum go to the same frequencies of the new one. The micrograph version below also handles odd sizes (an odd
number of rows keeps its middle row).

{{code celeris.preprocess.crop_half}}

Zero-padding is the reverse: a spectrum padded with zeros to $2b$ is the same image sampled twice as finely, its sinc
interpolation. The 2D engine rotates its class images this way: each reference is Fourier-upsampled 2x
(`celeris.engine.upsample2`) and then rotated with bilinear interpolation, which on the oversampled image is far more
accurate than on the original grid.

## Filters

A filter is a function $f(k)$ the spectrum is multiplied by. The ones the jobs use:

- **Hard low-pass**: $f = 1$ inside a radius, 0 outside. Its sharp edge rings in real space (Gibbs ripples, Figure 3),
  so the jobs soften it: the 2D classes with a raised cosine over the last 3 shells, the masks' low-pass with a cosine
  edge from 0.9 to 1.1 of the cutoff frequency, Sharpen with a cosine edge of `edge_shells` shells. A narrow edge damps
  the far ripples but leaves the first overshoot (about 9 %); only a smooth filter removes it, at the cost of damping
  frequencies below the cutoff.
- **Gaussian low-pass**, $f = \exp(-\ln 2\, (|k| / k_0)^2)$, half amplitude at $k_0$: smooth, no ringing; ab initio's stages and
  the refinements' starting references are low-passed with it.
- **B-factor** filters, $f = \exp(-B s^2 / 4)$: negative $B$ sharpens, positive blurs ([[masks-sharpening]]).
- **Wiener filters** weight each frequency by its signal-to-noise ratio: the CTF correction of class averages and
  reconstructions ([[ctf]]). The FSC weighting $\sqrt{2\,\mathrm{FSC}/(1+\mathrm{FSC})}$ of a map is the related
  figure-of-merit weight, the square root of the Wiener gain ([[fsc]]).
- **Dose weighting**: each movie frame $i$ weighted per frequency by how much signal survives its accumulated exposure
  $N_i$ (e/Å²), with the critical exposure $N_e(s) = 0.245\, s^{-1.665} + 2.81$ measured by Grant and Grigorieff (2015)
  at 300 kV (Celeris scales it to other voltages by $\beta^2(V) / \beta^2(300\ \mathrm{kV})$, an extrapolation; [[motionctf]]):

$$w_i(s) \propto \exp\left(-\frac{N_i}{2 N_e(s)}\right)$$

  normalised so that $\sum_i w_i^2$ is the number of frames at every frequency (the summed micrograph keeps the noise
  level of a plain sum).

{{figure fourier-filters "Left: a hard low-pass, a cosine edge from 0.9 to 1.1 of the cutoff, and a Gaussian with half its amplitude at the cutoff, against frequency over the cutoff. Right: a sharp step (an edge in an image) after each filter, at a cutoff of 32 cycles in 512 pixels: the hard and the narrow cosine filters overshoot by about 9 % and ripple; the Gaussian does not ring but is softer."}}

## The padded 3D grid

A 3D map of box $b$ is kept as its spectrum on a grid of $G = 2b$ points per axis (`celeris.abinitio.Volume`,
`pad = 2`): the map is placed in the middle of a $2b$ box of zeros before the transform. Zero-padding in real space
samples the spectrum twice as finely, and that matters because a projection reads the spectrum at the points
$A^T k$ of a tilted plane ([[projection]]), which fall between grid points. Interpolating there (trilinearly) is
accurate only when the grid is fine compared with how fast the spectrum varies, and the spectrum of an object that
fills half its box varies on a scale of two grid steps of the unpadded grid.

The scaling is chosen so that the central slice of the padded spectrum *is* a projection's `rfft2` with
`norm="forward"`, so projections and particle images can be compared without any rescaling. The cost: a complex $G^3$
grid is $64\, b^3$ bytes (2 numbers of 4 bytes on $8 b^3$ points), 1.1 GB at box 256, 8.6 GB at box 512;
reconstruction accumulators add more. When pad 2 does not fit, refinements fall back to pad 1 with gridding
correction. Measured against a direct Fourier transform (box 48, 24 random orientations, gridding-corrected, relative
error per band below 0.9 of Nyquist), the projection error is 7 to 13 % at pad 1 and 1.5 to 2.7 % at pad 2
(`scripts/projection_accuracy.py`), and it grows with the particle's extent in its box.

## In the code

The frequencies of a half spectrum, in cycles per box, in the order every spectrum in the code uses:

{{code celeris.engine.freqs}}

The exposure filter of dose weighting:

{{code celeris.preprocess.dose_weights}}

The Gaussian low-pass, applied axis by axis to a padded 3D spectrum (note the $r / \mathrm{pad}$: grid index to cycles
per box):

{{code celeris.abinitio.lowpass}}

The padded 3D spectrum is made from a map by `set_real`: the 3D transform is multiplied by $b \cdot \mathrm{pad}^3$,
and the image centre at pixel $b/2$ is restored by a checkerboard $(-1)^{k_x + k_y}$ on each slice.

{{code celeris.abinitio.Volume.set_real}}

`set_real` transforms one axis at a time in slabs (the whole padded grid at once held about four complex $G^3$ arrays)
and writes the centred map into the padded grid by index (`pos`: the map's voxel $i$ goes to $(i - b/2)\ \mathrm{mod}\ G$, so
the origin of the transform is the map's centre). With `grid_correct` it first divides the map by the interpolation's
real-space profile ([[projection]] explains that correction).

## Pitfalls

- A pixel size that is wrong by 1 % moves every frequency by 1 %: the map looks fine but every distance in it is 1 %
  off, and a model will not fit at high resolution. The pixel size comes from the microscope's calibration, not from
  the processing.
- Fourier cropping to a coarse pixel throws away the high frequencies for good; re-extract from the micrographs (not
  from the cropped stack) when you need them back.
- "Resolution" numbers are shell-quantised: with box $L$ the shells are $L/k$ Å, and near 3 Å neighbouring shells
  of a 300 Å box differ by 0.03 Å. The jobs also report the interpolated crossing.

## References

{{refs grant_grigorieff2015}}
