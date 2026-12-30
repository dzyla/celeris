# MotionCtf: from movies to micrographs with a fitted CTF

## In plain words

The microscope does not take single photographs. It records a short movie of each spot, because the sample moves a
little when the electron beam hits it. Added up as they are, the frames of the movie would give a smeared picture.

This step goes through every movie, finds out how the sample moved, shifts the frames back into place and adds them up
to one sharp picture, a **micrograph**. The beam also damages the protein as it goes on, so the later frames are used
for the coarse shape and hardly at all for the fine detail. Finally it measures how far out of focus the picture was
taken, which all later steps need ([[ctf]]). It is the first step for every data set, and its numbers are the first
sign of whether the data are good.

{{demo motion "A simulated movie of 24 frames, 512 Å wide, with copies of beta-galactosidase (PDB 5A1A). The sample moves fast at first and then slower. The path is drawn five times larger than it is: dark, how the sample really moved; yellow, what was found from the noisy frames. The plot shows how much of each detail size is left after adding the frames. Here the whole picture moves as one; Celeris also follows how its parts move differently."}}

Three things to try:

1. **Play the movie.** In a single frame there is almost nothing to see. The program finds the path all the same, by
   sliding each frame over the sum of the others until they match best.
2. **Let the sample move further.** The plain sum becomes smeared and its fine detail is gone, while the corrected sum
   stays as it was.
3. **Set the movement to zero.** Both sums look the same, yet the blue curve is slightly lower at the finest detail: a
   path found from noisy frames is never quite exact.

## The problem

The detector records each exposure as a movie of tens of frames. The electron beam moves and warps the specimen while
it is imaged: the whole field drifts (stage, charging), and regions of the ice bend and swell differently
(beam-induced motion), most in the first frames. Summing the frames as they are blurs the image by that motion, and
the blur removes high frequencies first. At the same time every electron damages the specimen: the first frames hold
the finest detail, later ones only low-resolution signal on top of the same shot noise. And the microscope does not
record the object itself but a phase-contrast image modulated by the contrast transfer function ([[ctf]]), which
depends on the defocus at that place. *Motion correction & CTF* (MotionCtf) turns each movie into one micrograph and
measures that micrograph's CTF. Per movie it applies the gain reference, replaces defective pixels, measures how the
specimen moved (whole frames, then a smooth local field), adds the frames back in register, weights each frame by how
much high-resolution signal radiation damage has left in it, fits defocus and astigmatism to the Thon rings of the
power spectrum, and records how thick the ice is likely to be. Everything after it (picking, extraction, every
reconstruction) reads these micrographs and this CTF, so its numbers are the first quality check of a data set.

## The idea in simple terms

Think of a long-exposure photograph taken from a boat: each short frame is sharp but dim, and the boat rocks between
them. Lining the frames up before adding them gives a bright, sharp picture. Motion correction finds how far each frame
moved by sliding it against the others until they agree best. Dose weighting then adds the frames unequally: for fine
detail the first frames count most, because later frames have lost that detail to radiation damage; for coarse detail
every frame counts. The CTF fit reads the defocus from the rings in the micrograph's power spectrum, as a lens maker
reads a lens from its interference rings.

The picture leaves out two things the model adds: the ice does not move as one piece (each region gets its own smooth
motion), and the detector itself imprints a fixed pattern that must be removed before frames can be compared.

## The model

**Detector and gain.** A frame is counts times the gain reference $g$, the inverse of each pixel's sensitivity. A gain
in the wrong orientation prints its fixed pattern into the sum instead of removing it, so MotionCtf finds the
orientation itself, among the 8 flips and rotations of the gain, each also inverted (some files hold the reciprocal).
On the job's first movie its frames are dealt into three parts by frame number. The first part chooses: the
orientation whose relative pixel deviations (from a 33-pixel local mean) correlate most negatively with the part's,
since a gain that flattens the frames is the reciprocal of the detector's sensitivity. The other two parts judge: their
counting noise is independent, so the covariance of their relative deviations is the movie's fixed pattern, measured
once without the gain and once with it. The gain is applied only when it lowers that fixed-pattern variance by at least
5 standard errors, and by at least 5 standard errors more than every other distinct orientation would. Otherwise it is
not applied, and the job records the orientation as *unmatched*: the file is another detector's gain, the frames are
gain-corrected already, the gain adds more pattern than it removes, or one movie's pattern is too weak to judge. The
run log, the summary and the gain card say so.

The gain's defect map is judged on its own. A gain that adds pixel noise of its own can still mark the detector's
defective columns correctly, so when the gain is not applied MotionCtf compares, in each of the 8 orientations, the
squared relative deviations of the frame sum (from the 33-pixel local mean) at the gain's defect pixels with those of
all pixels. When one orientation's defect map stands out by at least 5 standard errors, and by at least 5 more than
every other distinct orientation's map (and holds at least 256 judged pixels), its pixels are replaced in every frame
as the movie's own defects are (below). The gain's line structure is then judged on its own: its column profile (each
column's median gain over the running median of 33 columns, every factor shrunk by the gain's own estimation noise,
measured from the difference of the even and the odd pixels' medians) and its row profile are applied when the
movie's column (row) means correlate with them by at least 5 standard errors (counting neighbouring lines that vary
together as fewer independent ones) and the line pattern that two frame parts share is lower with them. The frames are not multiplied by the gain's pixels, and the job records what was
used, as *unmatched, defects as is* or *unmatched, defects + columns + rows as is*. A defect map the movies do not
show, or one that covers more than 2 % of the pixels, is not used.

On EMPIAR-13097 (Falcon 4 EER, 0.72 Å/px, 60 e/Å², two movies) the gain was not applied (it added 1.9 % rms of pixel
pattern, z −98.5), its defect map (two dead columns and their two bright neighbours, 16,384 pixels) matched as is at
z 949, and its column and row profiles at z 36 and 34, and 6.0 and 7.8. The micrographs' column streak in the power
spectrum (the power on the horizontal line through the origin over that of the neighbouring lines) fell from 30.1
and 2.5 without a gain to 1.04 and 1.05, against 0.97 and 1.01 with the whole gain multiplied; away from the edges the
columns' spread was the same as with the whole gain, 0.33 and 0.32 %.

Defective pixels are replaced by the mean of the good ones: hot pixels have more counts over the movie than the
Poisson spread allows ($n > \mu + 10\sqrt{\mu} + 10$), dead pixels and columns far fewer than their own neighbourhood
($n \leq \mu_{loc} - 10\sqrt{\mu_{loc}}$, judged against the local mean so that a grid bar stays), plus the gain's own
defects: zero or non-finite pixels, pixels more than 100 times above or below the gain's median, pixels far from
the mean of their neighbourhood, and every pixel of a defect line: a row or column (or a long stretch of one) whose
gain is off its neighbours' throughout.

**Motion.** Frame $i$ is the specimen shifted by $s_i(x, y)$. In Fourier space a shift is a phase ramp ([[fourier]]),
so the aligned sum is

$$S(\mathbf{k}) = \sum_i F_i(\mathbf{k})\, e^{2\pi i\, \mathbf{k} \cdot s_i}$$

The whole-frame shift $s_i$ is found by cross-correlating each frame with the sum of all *other* frames (leave-one-out:
a frame's own shot noise would otherwise pull it towards zero shift), low-passed by a B-factor filter
$e^{-B k^2 / 4}$ ($B$ = 1,500 Å² on a copy binned to about 4 Å per pixel; the peak found to sub-pixel accuracy by a
parabola). The shifts are kept zero-mean over the frames: positions refer to the frame average. (RELION anchors frame
1 instead, so positions differ from RELION's by the mean drift.)

Local motion is then measured on a grid of patches (`patches` per side, 5 by default) of the globally aligned frames,
the same way ($B$ = 500 Å², at about 2.6 Å per pixel, within 40 Å). The residual shifts are fitted by a smooth
polynomial model, as in MotionCor2 (Zheng et al. 2017), which RELION also implements (Zivanov et al. 2018); Warp fits
a spatio-temporal grid of shifts instead (Tegunov and Cramer 2019). With $(x, y)$ the position scaled to $-1 \ldots 1$
and $t$ the frame time scaled to $0 \ldots 1$, per axis

$$s(x, y, t) = \sum_{p=1}^{6} \sum_{j=0}^{3} c_{pj}\, \phi_p(x, y)\, t^j \qquad \phi = (1, x, y, x^2, xy, y^2)$$

24 coefficients per axis, solved by least squares in float64, twice, the second time without the patch shifts beyond 3
robust standard deviations of the first fit. The model is made exactly zero-mean over the frames at every position.
The sums are then built from overlapping 512-pixel tiles (half-tile steps, $\sin^2$ weights that add up to 1), every
frame of a tile shifted by the global shift plus the model at the tile's centre.

**Dose weighting.** Grant and Grigorieff (2015) measured how fast the signal at spatial frequency $k$ (Å⁻¹) fades
with exposure: amplitudes fall as $e^{-N / 2N_e(k)}$ with the critical exposure

$$N_e(k) = 0.245\, k^{-1.665} + 2.81 \quad \mathrm{e^-/\AA^2} \qquad (300\ \mathrm{kV})$$

For other voltages MotionCtf scales $N_e$ by $\beta^2(V) / \beta^2(300\ \mathrm{kV})$, on the assumption that damage
follows the scattering cross-section: 0.802 at 200 kV, 0.571 at 120 kV. This is an extrapolation, not a measurement;
Grant and Grigorieff expect the critical exposure to be about 25 % lower at 200 kV. Frame $i$, which starts after
$N_i = i\, D_f$ of exposure ($D_f$ the dose per frame), gets the weight

$$w_i(k) = e^{-N_i / 2 N_e(k)} \sqrt{\frac{n}{\sum_j e^{-N_j / N_e(k)}}}$$

normalised so that $\sum_i w_i^2 = n$ at every frequency: the dose-weighted sum has the noise level of a plain sum,
only its signal is reweighted. A pre-exposure (frames left out with `first_frame`) multiplies every weight at a
frequency by the same number and cancels in that normalisation. Two sums are written: the plain aligned sum (used to
fit the CTF: dose weighting would flatten the Thon rings it fits) and the dose-weighted sum (the micrograph every later
job reads). The dose-weighted sums of the even and of the odd frames are kept too: they share the signal but not the
noise, so their Fourier ring correlation measures how well the frames were aligned.

**CTF.** The amplitude spectrum is modelled as a smooth background plus a smooth envelope times the squared CTF, the
polynomials solved exactly for each candidate defocus and the candidates searched on grids ([[ctf]] gives the model,
the search and a simulated example). The fit band is `ctf_res_lo_a` to `ctf_res_hi_a` (30 to 4.2 Å), and sharp peaks
(layer lines, crystalline-ice spots) are left out.

**Fit resolution** says how far out the fitted CTF really matches rings. The background-subtracted spectrum is
correlated with $\sin^2 \chi$ in windows of two rings (following the fitted, astigmatic phase at every pixel), and the
fit resolution is where two consecutive windows stop being significant: their correlation is below $3/\sqrt{N}$ ($N$
pixels in the window) or below 3 times the correlation that eight *decoy* CTFs (defocus times 0.55 to 2) find in what
the fit leaves over. Structure the fit misses (filament layer lines, the edge of the ice ring) correlates with any ring
pattern; after a right fit only noise is left. The estimate also stops where the fitted envelope stops behaving like
one (falls below 1 % of its low-resolution value, or rises again).

**When a fit is not trusted.** A fit is marked failed for one of four reasons: no ring agrees with it (its fit
resolution is the band's low end); its defocus lies within 3 % of a bound of the search range (or a fitted phase shift
at the end of a narrowed phase window, [[phase-contrast]]); no ring window holds against the decoys; or two halves of
the micrograph do not reproduce it. Fewer than 2 Thon rings in the band (data close to focus) is a warning: the smooth
background can then absorb the broad CTF hump. A fitted phase shift that rests on fewer than three decoy-tested ring
windows is also kept with a warning (*Phase shifts not resolved* on the micrograph panel). [[curate]] leaves out the
first two kinds by default and keeps the other two as warnings.

**Local defocus.** The micrograph is cut into $3 \times 3$ regions (`patch_ctf_grid`), each region's spectrum scored
for defocus offsets within ±2,000 Å of the global fit, and a plane $\delta(x, y) = a + b_x x + b_y y$ fitted to the
offsets, weighted by each region's score (Mindell and Grigorieff 2003). Its tilt is $\arctan \sqrt{b_x^2 + b_y^2}$; it
is *significant* when the slope exceeds 3 standard errors. With `patch_ctf` auto the particles get the plane when it
is significant and its tilt is between 5° and 30°. The 5° limit comes from HCN1 (EMPIAR-10081, 300 micrographs), whose
micrographs hold both: against CtfRefine's per-particle defocus, the planes of 5° or more cut the rms difference from
180 to 71 Å, while significant planes under 5° made it worse (60 to 66 Å without the plane, 74 to 93 Å with it).

A plane steeper than 30° is not believed on its own. Its significance $z = |b| / \sigma_b$ measures how well the
regions agree on a plane, not that its tilt is right, and with few regions its null distribution has a heavy tail: on
pure noise $P(z > 12)$ is 8.4 % with 4 regions, 1.5 % with 5, 0.3 % with 6 and 0.1 % with 7. Untilted data read up to
$z$ = 7.2 (tobacco mosaic virus, EMPIAR-13339). With `steep_planes` tilted (the default) a steep plane is used only when
the collection itself is tilted: at least 10 micrographs, and at least half of the micrographs measured on 7 or more
regions, read a plane between 30° and 65° at $z \geq 12$, and 80 % of these lie within 6° of their median tilt and 20°
of their mean direction. A micrograph's own steep plane is then used when it meets the same limits. The verdict is
taken again as micrographs arrive; when it changes, an Extract job re-extracts its earlier micrographs with their
planes at the same picks (the particles keep their ids). On EMPIAR-10097 (influenza haemagglutinin on grids tilted by
40°, 100 micrographs), 86 micrographs got a steep plane (median 42°); reconstructed at the poses of one refinement, the
map went from 4.72 to 4.59 Å, and its map-model FSC at 0.5 against PDB 6WXB from 8.53 to 7.66 Å.

The verdict holds for the whole job. A session that collects untilted and tilted micrographs together is read as
tilted only while at least half of its measured micrographs are steep; below that its tilted micrographs get their
central defocus. When the verdict is lost after particles were cut with steep planes, those particles are left as they
are, and the Extract summary and the Live card warn; a new Extract job on the same picks gives them the central
defocus. For such sessions a separate MotionCtf job per tilt keeps each verdict apart.

**Ice.** Two indices, neither needing a vacuum image. Electrons scattered outside the objective aperture or the energy
filter's slit are lost, $I = I_0 e^{-t / \Lambda}$, so relative to the brightest micrographs of the job (the 98th
percentile of the recorded counts per Å², $I_{ref}$)

$$t - t_{ref} = \Lambda \ln \frac{I_{ref}}{I}$$

with $\Lambda$ = `ice_mfp_a` = 1,770 Å by default. Rice et al. (2018) measured two coefficients on a Titan Krios at
300 kV: 395 nm, the inelastic mean free path for an energy-filter slit of 15 eV, and 322 nm for the intensity lost
outside a 100 µm objective aperture on that energy-filtered instrument. The default combines the two as
$1/\Lambda = 1/(3950\ \mathrm{\AA}) + 1/(3220\ \mathrm{\AA})$. The paper gives no such combination: it is this
program's assumption, and the result is a relative thickness for comparing the micrographs of one data set, not a
calibrated one. Without an energy filter only scattering outside the aperture removes electrons, and the coefficient
Rice et al. measured there is far longer (3,329 nm with a 100 µm aperture). With the default constant such data read
too thin by a factor of about 19; set `ice_mfp_a` to the value for the instrument. The second index is the water
ring: vitreous ice scatters into a diffuse ring at 3.7 Å, and its excess over the background (in %) grows with
thickness, but also with how well 3.7 Å is transferred, so it too is a relative index within one data set.

**The detector's fixed pattern.** Pixel $p$ records $s_p I_p$ electrons on average, with a sensitivity $s_p$ that is
the same in every frame of every movie; the gain reference is $g_p = 1 / s_p$. Over a set of movies $M$ the per-pixel
sum is

$$S_p = \sum_{m \in M} n_{mp} \approx s_p\, b_p \sum_m c_{mp} + \epsilon_p$$

with $b_p$ the beam's smooth profile, $c_{mp}$ the specimen (different in every movie) and $\epsilon_p$ counting
noise. Dividing $S_p$ by its mean $\bar S_p$ over a box around $p$ removes the beam; the relative deviation
$d_p = S_p / \bar S_p - 1$ holds the pattern $\delta_p = s_p / \bar s_p - 1$ plus noise. With two independent halves
$A$ and $B$ of the movies (alternate movies),

$$\mathrm{cov}(d^A, d^B) = \mathrm{var}(\delta) + \mathrm{cov}(\epsilon^A, \epsilon^B) = \mathrm{var}(\delta)$$

since the halves' noise is independent: the fixed pattern's rms $\sqrt{\mathrm{cov}(d^A, d^B)}$ needs no noise model.
The check multiplies the sums by the job's gain first: what remains is the pattern the gain leaves. Its standard error
comes from a jackknife over 16 strips of the frame.

**Estimating the gain** (`gain` *estimate*). The same sums estimate $s$. Split $d$ into column means $c_x$, row means
$r_y$ and the rest $e_{xy}$, and do the same for the halves. For each part the halves give its signal variance
$\sigma_s^2 = \mathrm{cov}(A, B)$ and the noise variance of the full sum $\sigma_n^2 = \mathrm{var}(A - B) / 4$; the
posterior mean under a Gaussian pattern weights the part by $w = \sigma_s^2 / (\sigma_s^2 + \sigma_n^2)$:

$$\hat s_{xy} = 1 + w_c\, c_x + w_r\, r_y + w_e\, e_{xy}, \qquad \hat g = 1 / \hat s$$

scaled to a mean of 1 (Afanasyev et al. 2015 estimate a gain from the images in a related way). An estimate from few
movies is weighted towards no gain and is never worse than none in expectation. A detector that changes during the
session shows in the time-ordered chunks of the sample: across a change the chunks' deviations correlate less than
within either side. With $\bar C_{LR}$ the mean covariance of chunk pairs across a boundary and $\bar C_{LL}$,
$\bar C_{RR}$ those within the left and the right side,

$$\rho = \frac{\bar C_{LR}}{\sqrt{\bar C_{LL}\, \bar C_{RR}}}$$

is about 1 for one pattern. The boundary with the lowest $\rho$ is a change point when $\rho$ is below 0.9 and five
jackknife standard errors below 1; one gain is written per segment, and each movie near the change is put on the side
its own deviation map matches.

The estimate's box (129 frame pixels) leaves out detector lines: a column or row whose sensitivity differs strongly
from its neighbours' but which still records counts would otherwise lower or raise the mean $\bar S_p$ of every pixel
within half a box of it. In two movies of EMPIAR-13097 (Falcon 4 EER, 4096 × 4096 pixels, no gain applied), columns
2620 and 2621 lowered that mean by 0.6 %, and the estimated gain corrected the 129 columns around them 0.6 % too low.
The mean is therefore taken without the columns and rows whose mean deviation differs from the median of the 17
columns (rows) of the same parity around them by more than six robust standard deviations, and without pixels that
far out; comparing like with like keeps the alternate columns of a super-resolution sensor apart. The lines themselves
stay in $d$ and enter the estimate unshrunk ($w = 1$): far above the noise, they would otherwise take the weight of the
bulk. On the same two movies the band in the gain-corrected frame sum went from −0.61 % to −0.03 %, the value of the
frame sum without any gain (−0.03 %), and in each movie's micrograph from −0.59 and −0.66 % to −0.03 and −0.08 %.

**Sample tilt (lamellae).** With `sample_tilt` on, the tilt of the sample is measured as CTFFIND5 does (Elferich et
al. 2024): the defocus plane of $4 \times 4$ regions (as for the local defocus) gives the tilt angle, $\arctan$ of its
slope, and the tilt axis, perpendicular to its gradient. On 25 tilt images of lamellae (EMPIAR-11854, ER-HoxB8 cells,
2.087 Å/px) the tilt angle differed from CTFFIND5's by 2.8° on average and the axis by 3.5° (median, 18 images tilted
more than 8°) ([data](https://github.com/dzyla/celeris/blob/main/records/data/ctf-thickness-eval-2026-11.json)).

The same option gives an upper bound on the sample's thickness. A sample of thickness $t$ holds scatterers at every
defocus from $\Delta f - t/2$ to $\Delta f + t/2$, so its power spectrum is the thin-sample $\mathrm{CTF}^2$ averaged
over that range (McMullan et al. 2015):

$$\mathrm{CTF}_t^2(k) = \frac{1}{2} \left[1 - \mathrm{sinc}(\xi)\, \cos 2\chi(k)\right], \quad \xi = \pi \lambda t k^2$$

with $\chi$ the CTF's phase and $\mathrm{sinc}(x) = \sin x / x$. The Thon rings fade towards the first node,
$|k|^2 = 1 / (\lambda t)$ (for 200 nm at 300 kV: 6.3 Å). Each tile's spectrum is read at
$k \sqrt{\Delta f / \Delta f_{tile}}$ so that its rings fall on those of the mean defocus (the tilt-corrected spectrum),
and $t$ is fitted to it with the CTF fit's model, the envelope linear in $|k|$ so that the fading of the rings places
the node. Rings also fade for other reasons (a low exposure, motion), and then before the node; the node therefore
lies at or beyond where it was placed, and the sample is at most that thick. This bound (the beam's path, and times the
cosine of the tilt the thickness normal to the sample) is what is reported; on the 28 images above it lay above the
thickness measured in the series' tomograms on every image. Reading the fitted thickness as a measurement is a research
option (environment `CELERIS_THICKNESS_FIT=1`, off by default) until a data set with a known thickness validates it.

## A worked example

Figure 1 is a simulated 40-frame movie. The whole frame drifts 22 Å (path length over the 40 frames), fast in the first frames and then steadily; the
shifts are drawn relative to the frame average, the convention MotionCtf uses. On a $5 \times 5$ patch grid the ice
also domes outward by up to 2 Å after the global drift is removed, and each patch's measured shift carries 0.35 Å of
noise per axis. The smooth model, 24 coefficients per axis, follows the doming and leaves a residual of 0.50 Å rms,
the noise that was added (the movie and the fit are computed by scripts/wiki_figures/movies.py, figure motion-drift,
which prints the drift's path length and the residual).

{{figure motion-drift "Left: the whole-frame drift of a simulated 40-frame movie, relative to the frame average, coloured from the first frame (dark) to the last. Right: local motion on a 5 × 5 patch grid after the global drift is removed (magnified; scale bar 2 Å): measured shifts with 0.35 Å of noise per axis (grey points, every fourth frame) and the smooth model fitted by `celeris.preprocess.MotionModel` (lines, ending at the last frame)."}}

Figure 2 is dose weighting for a movie of 50 e⁻/Å² in 40 frames. At 20 Å the critical exposure is 39 e⁻/Å² and the
weights fall only from 1.3 to 0.7 over the movie. At 3 Å it is 4.3 e⁻/Å²: the first frame gets a weight of 3.2, the tenth 0.9, and the
last frames almost nothing, because their 3 Å signal is gone while their noise is not.

{{figure dose-weights "Left: the critical exposure $N_e$ of Grant and Grigorieff (2015) at 300 kV against resolution; an amplitude halves after an exposure of $2 N_e \ln 2$. Right: the weights of the 40 frames of a 50 e⁻/Å² movie at 20, 6 and 3 Å, from `celeris.preprocess.dose_weights`; at every frequency the squared weights add up to the number of frames."}}

## The algorithm

For each movie (several movies at once on several GPUs, decoding in worker processes):

1. Read the frames (TIFF, MRC, or EER fractions of `eer_grouping` hardware frames), keep `first_frame` to
   `last_frame`, mirror in y with `flip_y`. A movie with fewer frames than the job's first is refused as truncated.
   On a spinning disk (`movie_read`) one thread reads the files one after another, whole, and the decoding processes
   decode the bytes from memory, so that the disk head does not alternate between files.
2. Find the gain's orientation on the first movie, and the defective pixels (with `gain` *none*: neither, and no
   fixed-pattern check). With `gain` *estimate*, before the first
   movie: read the sample (`gain_movies`, evenly over the session), group it by frame size, look for change points,
   write one gain per segment. Every movie's raw frame sum also goes into the fixed-pattern check, evaluated at 6
   movies, at every doubling and every 200 movies.
3. Correct each frame (gain, defects) and Fourier-crop it by `bin` (2 for super-resolution frames to physical
   pixels: exact Fourier binning, [[fourier]]).
4. Whole-frame shifts on a copy cropped to about 4 Å per pixel: up to 10 rounds of leave-one-out correlation, stopping
   when no frame moves by more than 0.05 pixel.
5. With `patches` > 0: residual shifts of the patches, the smooth model fitted to them, the plain, dose-weighted, even
   and odd sums built tile by tile. Without: the sums from the whole-frame shifts.
6. CTF of the plain sum in the fit band, sharp peaks left out: a log-spaced scan of 400 defoci without astigmatism,
   then astigmatism, then small steps in $\Delta f_U$, $\Delta f_V$, $\alpha$; the fit resolution and the checks.
7. A fit that is not trusted is flagged; with `ctf` flip such a micrograph is not phase-flipped at all (defocus stored
   as 0), because flipping by a wrong defocus inverts whole bands of every particle on it.
8. Local defocus plane, ice indices, exposure; the dose-weighted sum written (float16 by default), its statistics and
   CTF into the catalog.

**Refit CTF (keep motion correction)** (RefitCtf) runs steps 6 to 8 again on the micrographs of an existing MotionCtf
job, with new CTF settings and the same fitting code, and keeps the source's motion values. The plain sum of step 5 is
not kept, so a refit fits the dose-weighted sum. Dose weighting keeps the zero frequency and damps the high
frequencies, so the defocus agrees with the source's to tens of Å and the ice-ring index reads a few percent lower:
compare ice values within one job.

## In the code

Frame alignment: the leave-one-out correlation (`tot - fi`), the B-factor filter, the zero-mean shifts. The same
function aligns all patches of a micrograph in one batch.

{{code celeris.preprocess.align_frames}}

The local motion model: the basis $\phi_p(x, y)\, t^j$, the two rounds with outliers dropped, and the zero-mean
correction of the $t^0$ terms.

{{code celeris.preprocess.MotionModel}}

The exposure filter and its normalisation (the closed-form geometric series `q2` is $\sum_j e^{-N_j / N_e}$):

{{code celeris.preprocess.dose_weights}}

The CTF model's least squares and the search over defocus, astigmatism and angle:

{{code celeris.preprocess._fit_score}}

{{code celeris.preprocess.estimate_ctf}}

When a fit is not trusted:

{{code celeris.pipeline_movie.ctf_fit_failed}}

The ice thickness from the counts:

{{code celeris.preprocess.relative_thickness}}

The fixed-pattern statistic of two halves, the verdicts, one segment's gain and the change points:

{{code celeris.gainest.pattern_stats}}

{{code celeris.gainest.verdict}}

{{code celeris.gainest.segment_gain}}

{{code celeris.gainest.change_points}}

The refit of one micrograph:

{{code celeris.pipeline_movie.process_movie_refit}}

## Settings

MotionCtf:

| Setting | Default | What it changes |
|---|---|---|
| `apix`, `bin` | required, 1 | The movie's pixel size (Å) and the Fourier binning; the micrographs are at `apix` times `bin`. Super-resolution movies: the super-resolution pixel size and `bin` 2. |
| `dose_total` | 0 | Exposure over all frames (e⁻/Å²); it sets every dose weight. 0 only for single images; movies need it. Too high cuts high resolution early. |
| `kv`, `cs_mm`, `amp_contrast` | 300, 2.7, 0.1 | The optics of the CTF model, and the voltage of the dose model. |
| `gain` | empty | Gain reference file (empty: the movies are gain-corrected already); *estimate*: estimated from the movies; *none*: no gain at all, a quick run (no gain applied, no orientation search, no fixed-pattern check and no gain defect report; the summary says the gain was off). Its orientation is found on the first movie; when no orientation clearly removes fixed pattern, the gain is not applied and a warning says so. |
| `gain_movies` | 200 | With *estimate*: movies read, evenly over the session. On EMPIAR-10288, 200 movies left 0.45 % of fixed pattern, and maps at fixed poses gained nothing further from 285. |
| `gain_base` | empty | With *estimate*: a gain the estimate corrects (the gain used is it times the correction). |
| `patches` | 5 | Local motion grid per side (0: whole frames only). On T20S (EMPIAR-10025), same particles and poses: whole-frame 3.47 Å, 5 × 5 patches 3.27 Å; cryoSPARC's patch motion micrographs 3.43 Å. |
| `align_bfactor_final` | 1 | Below 1, the alignment B-factors step down over the first iterations. On beta-galactosidase (EMPIAR-10204, 24 movies) 1, 0.5 and 0.3 gave 3.010, 3.012 and 3.014 Å: no measurable difference. |
| `mode` | default | default (Fourier binning); laptop (real-space binning, local motion); screen (real-space binning, whole frames only, fastest). Real-space binning aliases signal above the new Nyquist ([[fourier]]): use default for final processing. |
| `first_frame`, `last_frame` | 0, 0 | Frames kept, from 0 (`last_frame` 0: to the end); the dropped first frames count as pre-exposure, which leaves the normalised dose weights unchanged. |
| `ctf` | fit | fit (cryo-EM), flip (phase-flip only: negative stain, low resolution), none (CTF = 1 everywhere). |
| `ctf_res_lo_a`, `ctf_res_hi_a` | 30, 4.2 | The CTF fit band (Å). On TMV close to focus, ending at 4.2 Å and masking spots raised the micrographs fitted within 300 Å of CtfRefine from 40 % to 73 % ([[ctf]]). Negative stain: end it at 10 to 15 Å. |
| `defocus_min_a`, `defocus_max_a` | 1,000, 50,000 | The defocus search range (Å); a fit at a bound is marked failed. |
| `phase_shift` | auto | Fit a phase shift only when the movie metadata indicate a phase plate. Use *fit* for every micrograph or *off* for zero shift. See [[phase-contrast]]. |
| `phase_min_deg`, `phase_max_deg` | 0, 180 | The search interval must lie within 0° to 180°. The power repeats after 180° with the opposite CTF sign. |
| `patch_ctf` | auto | auto: the local defocus plane is given to the particles only when it is significant and tilted 5° or more; apply; measure (recorded only); off. On flat ice (INX-6, EMPIAR-10291; beta-galactosidase) every plane was worse than the central value against CtfRefine (rms 43 to 52 Å, 32 to 34 Å). |
| `patch_ctf_grid` | 3 | Regions per side for the local defocus. |
| `sample_tilt` | off | Also measure each micrograph's sample tilt and an upper bound on its thickness (above): lamellae; a few seconds per micrograph. |
| `steep_planes` | tilted | Planes steeper than 30° are used only when the whole collection is tilted (above); off: never. |
| `junk_mask` | auto | map: a region map of each micrograph (ice, film, thick ice, edge, contamination) for Pick's region filter and Extract's junk columns; on: also leave junk out of the CTF fit's spectrum and the ice indices; off: neither. auto: map on cryo-EM, off on negative stain. |
| `ice_mfp_a` | 1,770 | The mean free path behind the relative ice thickness (Å; 0: not shown). |
| `stain` | off | A negative-stain sample: the jobs after this one start from stain defaults (bright particles, no CTF-fit limit in Curate, no automatic class choice). |
| `flip_y` | off | Mirror the frames in y, as RELION reads TIFF movies: needed to match RELION's coordinates, astigmatism angles and map hand. |
| `eer_grouping`, `eer_upsampling` | 40, 1 | EER movies: hardware frames summed into one fraction; 1 physical pixels, 2 the sub-pixel grid (then give that grid's pixel size and `bin` 2). |
| `movie_read` | auto | How the movie files are read (the frames are identical either way): sequential (one file at a time, whole), parallel (each decoding process reads its own file), auto (sequential on a spinning disk). |
| `keep_halves` | 64 | The dose-weighted even and odd sums of the first this many micrographs are kept, at 2 Å per pixel, for [[denoise]] to train on (-1: all; 0: none). |
| `dtype` | float16 | Micrographs on disk: float16 (half the space) or float32. |
| `figures` | sample | Control figures: sample (micrographs 1, 2, 5, 10, 20, 50, then every 100th, plus outliers), all, outliers, none, or a number. |
| `gpus` | auto | GPUs: one worker per GPU, the movies shared among them. |

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

RefitCtf takes `ctf`, `ctf_res_lo_a`, `ctf_res_hi_a`, `defocus_min_a`, `defocus_max_a`, `kv`, `cs_mm`, `amp_contrast`,
`phase_plate` (the source’s `phase_shift`), `phase_min_deg`, `phase_max_deg`, `patch_ctf`, `patch_ctf_grid`, `junk_mask`, `ice_mfp_a` and `sample_tilt` as above, each empty by default (the source's value), and
`figures` (sample) and `gpus` (auto).

## Reading the results

- **Drift** (total path length of the whole-frame shifts) and **local motion residual** (rms of the patch shifts about
  the smooth model). Large drift is not bad in itself if it was corrected; the CTF fit resolution tells whether it cost
  resolution. A large local residual means the model could not follow the motion (cracks, very thin ice).
- **CTF fit resolution** is the most useful number per micrograph: good ice and focus give 3 to 5 Å, thick ice, drift
  or carbon 6 to 10 Å and worse. A micrograph flagged "CTF FIT FAILED" had no rings the fit could trust.
- **The 1D fit** on the micrograph panel shows the spectrum averaged along equal CTF phase against the fitted model:
  the rings should line up out to the fit resolution. Rings that line up only in the inner region, with a wrong
  defocus, are the typical failure close to focus.
- **The even/odd FRC** (in the per-movie figure) stays high to high resolution when the frames are well aligned; it
  measures alignment and dose, not the specimen.
- **Ice**: the relative thickness is in Å above the job's thinnest micrographs, which are often empty or broken holes;
  with counts normalised elsewhere (imported micrographs) it is not available, and the water ring stands in.
- **The gain card**: the fixed pattern per window of movies, as read and with the gain (rms in % of the mean at the
  micrographs' pixel size), and the counting noise expected from the dose. As read, the uncorrected counting
  detector of EMPIAR-10204 carried 6.82 % in 30 held-out movies; the deposited gain left 2.09 % and gains estimated
  from 200 other movies by this job and by `relion_estimate_gain` 1.02 and 1.04 %
  ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/gain-vs-relion.md)). A
  pattern above 4 % without a gain, or above 3 % left by a gain, is flagged.
- **Sample tilt** (`sample_tilt`): the tilt angle and axis per micrograph, and the thickness bound in nm, labelled
  *upper bound*: the sample is at most that thick.
- Next: [[curate]] to set limits on these numbers, then [[pick]].

## Pitfalls

- **A wrong `dose_total`** weights every frame wrongly: too high, and high resolution is cut early; too low, and late
  frames add noise. Take it from the microscope session, not from the file.
- **The gain's orientation** is found automatically; an *unmatched* gain (warning) means the file does not fit the
  movies. Do not force it: check that it belongs to the same detector and session. Its defect pixels are still
  replaced when the movies show them (*unmatched, defects ...* in the run log and the summary).
- **TIFF movies and RELION.** Without `flip_y`, coordinates, astigmatism angles and the map's hand differ from
  RELION's for the same movies; set it before picking if you will exchange particles with RELION.
- **Super-resolution movies** need the super-resolution pixel size in `apix` and `bin` 2; the physical pixel size with
  `bin` 1 gives micrographs at the wrong scale.
- **The thickness bound is not a thickness.** It says how thick the sample can be at most; take the thickness from a
  tomogram.
- **Ice thickness without an energy filter** reads too thin with the default `ice_mfp_a`; compare micrographs within
  one job only.

## References

{{refs zheng2017 zivanov2018 tegunov_cramer2019 grant_grigorieff2015 rohou_grigorieff2015 mindell_grigorieff2003 rice2018 afanasyev2015 elferich2024 mcmullan2015}}
