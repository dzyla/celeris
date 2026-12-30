# Tilt motion correction and CTF: from tilt movies to tilt images

## In plain words

To see a piece of a cell in three dimensions, the microscope photographs it many times while tilting it step by step.
Each photograph is a short film with very little light, because all of them together must not destroy the sample.

This step turns each film into one sharper picture by lining up its frames and adding them. It also measures how far
out of focus each picture is. That is harder here than for a flat sample: when the sample is tilted, one side is
closer to the lens than the other. Every later step builds on these pictures and numbers.

## The problem

*Tilt motion correction & CTF* (TomoMotionCtf) turns each tilt movie of a tilt series into one tilt image: the frames
aligned and summed with dose weighting, an even and an odd frame sum beside it (for half tomograms), and the CTF of
the tilt fitted. It uses the single-particle movie code ([[motionctf]]) as it is; what is particular to tomography is
the dose (each tilt has a little of it, and all the tilts before it have already damaged the specimen) and the tilt
itself, which changes the defocus across the image. The job also checks that the tilt axis written in the .mdoc files
is the one the images actually show. Like every tomography job it is marked experimental in the dashboard.

A tilt series is 30 - 60 short movies of the same area, one per stage tilt, recorded in a dose-symmetric order. Each
movie has ~3 e/Å² in a few frames: enough to follow the whole frame's drift, too little for the local patches
single-particle movies use. Every later step needs, per tilt:

- one sum of the frames, weighted so that frequencies already destroyed by radiation damage count less;
- the defocus, to correct the CTF later (extraction, reconstruction);
- a correct tilt-axis direction, without which the alignment cannot start.

Two things make the CTF harder than on a flat micrograph. The signal is weak (little dose per tilt, high tilts see
through more ice), so the Thon rings fade early and a ring alias can fit as well as the true defocus. And the specimen
plane is tilted: across a 0.5 µm field of view at 60°, one side is ~0.87 µm (8,700 Å) further from focus than the
other, so a power spectrum of the whole image averages rings of very different defoci into a blur.

## The idea in simple terms

Each tilt movie is a short, dim film of the same scene; aligning and adding its frames gives one sharper picture, with
the late frames, already damaged by the beam, counting less at fine detail. The CTF's rings in that picture tell its
defocus, but on a tilted specimen the rings drift from one side of the image to the other, because one side is closer to
the lens. Measuring the rings only in a narrow strip along the tilt axis, where the height barely changes, gives a clean
fit; the change of defocus across the image, measured separately, checks the whole tilt geometry. The picture leaves out
the radiation damage between tilts, which the later jobs weight by each tilt's pre-exposure.

## The model

**Dose weighting.** Frame $i$ of tilt $t$ has received the exposure $N = N_t + i\,\Delta N$, with $N_t$ the tilt's
pre-exposure (all the tilts recorded before it) and $\Delta N$ the dose per frame. Following Grant and Grigorieff (2015),
the signal at spatial frequency $k$ (1/Å) decays as $\exp(-N / 2N_e(k))$ with the critical exposure

$$N_e(k) = 0.245\, k^{-1.665} + 2.81$$

(measured at 300 kV; Grant and Grigorieff expect it to be about 25 % lower at 200 kV). Celeris scales it to other
voltages by the ratio $\beta^2(V) / \beta^2(300\ \mathrm{kV})$, which is 0.80 at 200 kV and 0.57 at 120 kV ($\beta$ the
electrons' speed relative to light: 0.78 at 300 kV, 0.70 at 200 kV, 0.59 at 120 kV), an extrapolation of that remark. The weights are normalised
so that $\sum_i q_i(k)^2 = n$ at every frequency: the dose-weighted sum keeps the noise level of a plain sum. Within
one tilt the pre-exposure multiplies every weight at a frequency by the same factor and cancels in that
normalisation; it matters between tilts, where the reconstruction and the extraction use it.

**Defocus across a tilted image.** In RELION 5's convention (Burt et al. 2024), which Celeris follows, the defocus at image position $p$
is the central defocus plus the hand times the height of the specimen plane there:

$$\Delta f(p) = \Delta f_0 + h\, z(p) \qquad z(p) \approx p_\perp \tan\theta$$

with $p_\perp$ the distance from the tilt axis, $\theta$ the tilt and $h = \pm 1$ (rlnTomoHand). The CTF is fitted on
a **strip** along the tilt axis, the micrograph resampled with the axis vertical, whose width $W$ keeps the defocus
spread small (Xiong et al. 2009 and Tegunov and Cramer 2019 handle the tilted plane by strips or tiles in the same way):

$$W = \frac{s}{\tan\theta}$$

with $s$ = `strip_spread_a` (at least one 512-pixel tile). The fitted defocus is then that of the axis, the image
centre. The strip is the image turned by the tilt-axis angle $\psi$ (its columns run along $R_z(\psi)\,\hat x$, a
rotation without mirror), so an astigmatism angle $\alpha_s$ fitted on it is $\alpha = \alpha_s + \psi$ (mod 180°)
in the image, the frame every later job reads. A series that holds strip-frame angles $\alpha_s$ carries
no `ctf_angle_model` record (or record 1), and the jobs that read it turn those angles by $\psi$ (the tilts that were
fitted on a strip are found by the width rule above). Tilt-series stars note the frame of their angles in a header
comment; TomoImport's `ctf_angle_frame` auto follows the note, and in a star without it turns the tilts whose tilt
images and astigmatism are those of a job that stored $\alpha_s$ (strip_frame_turns of that job). An angle is followed to the job that last changed it: an astigmatism equal to its input's
as a CTF (the angle modulo 180°, or $U$ and $V$ swapped with the angle $\pm 90°$) was carried. Because the defocus plane and
the thickness fit start from that angle, their slopes, and with them the hand vote of the tilt-axis check, use the
image-frame astigmatism too. A defocus plane through 3 × 3 regions of each tilt above 10° measures the slope perpendicular to the axis;
regressed on $\tan\theta$ it should be about $\pm 1$, with the sign of the hand (positive for hand $-1$). That
regression, `slope_vs_tan`, is a check of the whole geometry.

**Whole-series fit** (`ctf_method` series). Instead of one strip per tilt, every half-overlapping tile of every tilt
is used: tiles are grouped into strips parallel to the axis (300 Å of defocus each at most), and each strip's mean
spectrum is fitted at the defocus the geometry gives it, $\Delta f_t - h \tan(\theta_t + \delta)\, p_\perp$, with one
smooth background and envelope per tilt. A specimen of thickness $t$ and a tile or strip of width $w$ average
$CTF^2$ over a range of defocus; with uniform ranges

$$\langle CTF^2 \rangle = \frac{1}{2}\left[1 - \cos 2\chi \; \mathrm{sinc}\left(\frac{\pi \lambda k^2 t}{\cos\theta}\right) \mathrm{sinc}(\pi \lambda k^2 |g| w)\right]$$

(McMullan et al. 2015; the thickness model CTFFIND5 fits, Elferich et al. 2024), $g$ the defocus gradient. The series
shares the astigmatism (the objective lens', fixed in the camera frame), the specimen's tilt offset $\delta$ and its
thickness (fitted on the tilts from 30°); each tilt's defocus is the maximum a posteriori under a broad prior (500 Å)
around the series' trend $a + b \sin\theta$ fitted to the tilts within 30°, so a noisy high tilt keeps the series'
defocus unless its rings say otherwise. The fit band ends at `res_hi_a` $/ \sqrt{\cos\theta}$: past it the rings of
steep tilts are too faint and biased the fit. The gradient's sign is the set's hand (the tilt-axis check below).

**Tilt axis from the images.** The .mdoc's tilt axis belongs to the camera frame SerialEM displayed; frames saved to
disk can be stored turned or mirrored against it (EMPIAR-10988's TIFFs: the axis at ~5° in the images, 79° from the
.mdoc's 84.7°). Two tilts at angles $\theta_a$, $\theta_b$ show points at height 0 at the same place once one is
stretched perpendicular to the true axis by $\cos\theta_a / \cos\theta_b$; the right axis line maximises their
correlation ([[tomoalign]] has the function).

**One axis for the set.** A session stores its movies one way, so the true axis of every series is one of the eight
turns and mirrors of its nominal one, $\psi = s\,\psi_\mathrm{mdoc} + c$ with $s = \pm 1$ and
$c \in \{0, 90, 180, 270\}$ (EMPIAR-11983, FIB-milled *E. coli*: $-\psi_\mathrm{mdoc}$; EMPIAR-10988: $-90 - \psi_\mathrm{mdoc}$). Each
series gives two votes: a **line vote**, the candidate line (the turns' lines, 0 and 90° from the nominal one) that leads
the others in its stretch-correlation scores by at least 0.1 of the peak's height above the median of all directions,
weighted by that lead; and a **hand vote**, the defocus gradient across the axis as a $z$ score,

$$z = \frac{\hat{k}}{\mathrm{se}(\hat{k})}, \qquad \hat{k} = \frac{\sum_i \tan\theta_i\, (\mathbf{g}_i \cdot \mathbf{u}_\perp)}{\sum_i \tan^2\theta_i},$$

with $\mathbf{g}_i$ tilt $i$'s fitted defocus plane gradient and $\mathbf{u}_\perp$ the direction across the axis,
signed so that $z > 0$ agrees with the hand. The turn chosen has the largest summed line vote, then the largest summed
$z$ (each clipped at 10, only $|z| \geq 3$ counted), then the angle nearer the nominal one. The clipping keeps one series
with a steep, well-fitted gradient from outvoting the others, and the thresholds leave out votes within the noise. It is adopted for every
later series once two more series agree than disagree on the line and on the hand, and decided again from all series
at the end. The same gradient also tells the axis line from the line turned by 90° (the axis is perpendicular to
it): when $|z|$ along one of the two is at least 3 and twice that along the other, the line across which it rises
gains 1 in the summed line score (not in the counts that adopt a turn), and a series' own rule keeps its nominal line
against an image line 90° from it that its gradient contradicts. On a simulated series at 1.5 µm defocus the image
vote alone, by a small lead, chose the turned line and the alignment failed; with the gradient the nominal line is kept
(tests/test_tomo_axis.py::test_gradient_keeps_the_line_a_weak_image_vote_turns).

**Frame convention and hand.** A tilt series stored as the mirror image of the .mdoc's camera frame can be aligned
with the mirrored tilt axis, $\psi \to -\psi$, and then fits every image and every defocus plane: with $M$ the mirror
of $y$ in the image and in the specimen,

$$M\,[R_z(\psi) R_y(\theta) \mathbf{x}]_{xy} = [R_z(-\psi) R_y(\theta)\, M\mathbf{x}]_{xy},$$

and each point keeps its depth. The reconstruction is then the mirror image of the specimen, and neither the axis
search nor the hand vote (the defocus gradient) can tell; only a chiral reference can, for example template matching
with a template and with its mirror. SerialEM stores TIFF rows top-down while its MRC files and the .mdoc's tilt axis run bottom-up, and RELION reads
TIFF movies y-flipped; `flip_y` automatic does the same. Template matching with a template and with its mirror image
shows which hand a tomogram has: on EMPIAR-10988 TS_026 with the ribosome template EMD-14408, the mirrored template won
at most of the high-scoring positions with the TIFF movies read as stored, and at few with them read y-flipped, as for
the depositors' own tomograms; about half would be expected for achiral density. When the set's axis is a mirror of the .mdoc's, the job
warns that its tomograms will be mirrored.

## The algorithm

For each tilt series, tilt by tilt:

1. Read the movie, mirror it in y when `flip_y` says so (automatic: TIFF movies, as RELION reads them; see *Frame
   convention and hand* above), find the gain's orientation once per job, Fourier-bin by `bin`.
2. Motion correction and dose weighting (`preprocess.motion_correct`): defects replaced (sparse counting movies, 93 %
   zero pixels, use their own hot-pixel rule: mean + 20 standard deviations), frames aligned (whole frame unless
   `patches` > 0), summed with the dose weights from the tilt's pre-exposure; even and odd frame sums written too.
   A tilt without a movie keeps an imported micrograph (a RELION MotionCorr star), or a slice of the .mdoc's image
   stack; with neither it is left out.
3. CTF (`ctf` fit): the strip along the axis, the defocus searched within `df_search_a` of the .mdoc's nominal
   defocus (when it has one; the window may extend above `df_max_a`), the fit band `res_lo_a` - `res_hi_a`; a fit in
   that window that cannot be trusted (defocus at the window's bound, no Thon ring agreeing, or no ring window
   holding against decoy defoci) is repeated over the whole range and replaced when the new fit can be trusted; that
   fit is kept only when the tilt image's rotationally averaged spectrum shows the CTF zeros it puts inside the band
   (on five real tilt series binned to 8.1 and 10.8 Å/px, the wide fits were 1.4 - 4.2 times the defocus of a
   particle-based refinement when the true defocus lay outside the nominal window, and the spectrum did not show
   their zeros; at 5.4 Å/px the wide fits that agreed with it did); from
   10° on, the 3 x 3 defocus plane (`measure_gradient`), and with `sample_tilt` the sample's tilt and thickness bound.
   A defocus is read off the CTF's zeros, so a fit whose defocus puts no zero inside the band it read (at the highest
   defocus within the fitted image) is no measurement: the tilt gets no CTF values (unless the consistency pass in
   step 5 gives it the series' defocus), and the reconstruction and extraction that correct the CTF refuse it. With
   one zero in the band, the image's rotationally averaged spectrum
   has to show it. Without such a check, tilt images binned so far that the first zero lies near Nyquist
   can be fitted to defoci scattered far from the true one; at a finer pixel the same tilts fit consistently. Before any movie is read, the job is refused when no tilt can be measured at the pixel its fit uses
   and warns about the tilts that cannot.
4. Tilt-axis check (`axis_search`): the tilts within 50° are kept in memory at 24 Å while the series is processed;
   from them and the defocus planes, the series' votes. Before the set's axis is adopted, a series follows its own
   evidence (a clearly better line, the direction from its gradient, else nearer the nominal one); after it, the set's.
   A series keeps its own axis only when the set's line scores no better than the median direction in its images
   (with a clear peak), or its gradient says the other direction at $|z| \geq 6$. When the axis line changes, the CTF
   strips are fitted again along it from the written micrographs; when only the direction changes (180°), the fit
   stays and only the axis and the slopes across it are turned. At the end, the same for the series fitted before
   the decision. With an earlier TomoMotionCtf job as input, steps 1 and 2 are skipped: its tilt images are read as
   they are and only the CTF is fitted (along the set's axis, or `tilt_axis_deg`).
5. Consistency pass (`df_consistency_a`): the median defocus of the tilts within 30°; a tilt further from it is fitted
   again within that distance of the median. A tilt still far off and fitted only to low resolution (coarser than
   1.5 x the median fit resolution, at least 15 Å) gets the series' median defocus and the flag `ctf_from_series`, to
   be corrected later by [[tomoctfrefine]]. An enabled tilt whose fit measured no defocus is fitted again within that
   distance of the median of the tilts that have one (those within 30°, or all of them when fewer than three within
   30° have one); when that measures nothing either, it gets the median and `ctf_from_series` too, provided at least
   half of the enabled tilts have a defocus and the median puts a CTF zero inside the tilt's fit band. Neither
   happens when the fits of at least half of the enabled tilts put their defocus where the pixel measures none: the
   series' defocus is then likely too low for the pixel, and its measured tilts may be ring aliases. A refit that
   measures nothing never replaces a defocus that was measured. When most fits of a series land at a
   defocus the pixel cannot measure, the few tilts measured may sit at a ring alias (about twice the true defocus), and
   fitted again near their median every tilt would be "measured" there; such a series therefore keeps its tilts
   without CTF values.
6. Write the tilt images (float16 by default), the per-tilt table (defocus, fit resolution, drift, slopes) and the
   figures; the summary gets the geometry check.
A job run again on a grown input keeps every series of its previous output whose input is unchanged and processes
only the new or changed ones; in a Live session, tilts are also corrected and fitted as their movies arrive, and only
the steps that need the whole series (the axis check and the consistency pass) wait for the series to be complete.

## A worked example

At the default `strip_spread_a` of 1200 Å, the strip at 60° is $1200 / \tan 60°$ = 693 Å wide, about one 512-pixel
tile at 1.35 Å per pixel; at 10° it is 6,800 Å, most of the image. Across a 6000 Å field at 60° the defocus changes by
$6000 \tan 60°$ = 10,400 Å (Figure 1, left), and the CTFs of the two edges are in opposite phase near 14 Å (right): a
fit over the whole image would average those rings away. On the RELION 5 tutorial data (EMPIAR-10164) the slope of the
defocus planes regressed on $\tan\theta$ for TS_01 (hand -1, TomoMotionCtf at bin 2) is $+0.884 \pm 0.064$: the right
sign, diluted by the noise of the 3 × 3 regions' fits ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/untraced-rel-044.md)).

{{figure tomo-ctf-tilt "Left: the defocus across a tilt image 6000 Å wide, with 3.0 µm at the tilt axis, at tilts of 0°, 30° and 60° (from `celeris.tomo_reconstruct.defocus_slope`). Right: the CTF at 60° tilt at the tilt axis and at the two edges of the image, 300 kV, $C_s$ 2.7 mm, amplitude contrast 0.1 (from `celeris.engine.ctf_2d`); the edges are in opposite phase near 14 Å."}}

## In the code

The strip: the micrograph resampled along the tilt axis, its width from the allowed defocus spread.

{{code celeris.tomo_preprocess.strip}}

The CTF of one tilt on that strip, using the single-particle CTF fit unchanged:

{{code celeris.tomo_preprocess.tilt_ctf}}

The defocus plane on tilts above 10°: look for `slope_perp`, the plane's gradient projected on the direction
perpendicular to the axis.

{{code celeris.tomo_preprocess.fit_tilt}}

The geometry check: a weighted regression of those slopes on $\tan\theta$; `hand_from_ctf` is only set when the slope
is more than 3 standard errors from zero.

{{code celeris.tomo_preprocess.gradient_check}}

The dose weights of the frames (shared with MotionCtf): the critical exposure, then the normalisation $\sum q^2 = n$
computed as a geometric series.

{{code celeris.preprocess.dose_weights}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `bin` | 1 | Fourier binning of the frames; 2 turns super-resolution movies into physical pixels. |
| `gain` | (none) | Gain reference (.mrc or .tif); its orientation is found automatically. Empty: the movies are gain-corrected. |
| `flip_y` | auto | Mirror the frames in y: auto flips TIFF movies (RELION's convention) and reads MRC and EER as stored. The wrong value gives mirrored tomograms. |
| `patches` | 0 | Local motion grid; 0 (whole frame) suits tilt movies, which have too little dose for patches. |
| `use_movies` | on | Off: use tilt images imported from a RELION star as they are. |
| `ctf` | fit | fit every tilt, keep an imported RELION CTF where there is one, or none (the alignment does not need it; reconstruction with CTF correction and extraction do). |
| `res_lo_a` | 50 | Coarse end of the CTF fit band (Å). |
| `res_hi_a` | 6.0 | Fine end of the CTF fit band (Å): tilt images have little dose, their rings fade early. |
| `df_min_a`, `df_max_a` | 5000, 60000 | Defocus search range (Å). |
| `df_search_a` | 15000 | With a nominal defocus in the .mdoc, only ± this around it (Å), above `df_max_a` too; an untrusted fit is repeated over the whole range. |
| `df_consistency_a` | 5000 | How far a tilt may be from the series' median before it is fitted again near it; tilts without a measured defocus are fitted again too and otherwise get the median when most tilts have one (Å; 0: no second pass). |
| `strip_spread_a` | 1200 | Defocus spread allowed across the CTF strip (Å): smaller is a narrower, sharper but noisier strip. |
| `ctf_method` | strip | strip: each tilt on a strip along the axis; series: the whole series in one fit (above). |
| `measure_gradient` | on | The 3 × 3 defocus planes and the `slope_vs_tan` check. |
| `sample_tilt` | off | Also each tilt's sample tilt from its defocus plane, and an upper bound on the sample's thickness from where its Thon rings fade (the thickness model above); meant for lamellae. The summary gives the median sample tilt and the tightest bound, normal to the sample. |
| `axis_search` | on | Compare the .mdoc's tilt axis with the images and the defocus gradient; one turn or mirror of it for the set. |
| `tilt_axis_deg` | (empty) | The nominal axis of every series instead of the input's (still checked with `axis_search`). |
| `dtype` | float16 | Tilt images on disk: float16 or float32. |
| `gpus` | auto | The GPU the queue runs it on. |

## Reading the results

- **Defocus per tilt** (the ctf figure of each series): in a dose-symmetric series the defocus should vary smoothly
  and stay near the target. Isolated jumps of several µm are ring aliases; the consistency pass catches most of them,
  and `ctf_from_series` counts the tilts given the median instead.
- **Fit resolution**: worse at high tilts and late in the series (thicker ice in projection, more dose). That is
  expected; the extraction and the refinement weight those tilts down anyway.
- **`slope_vs_tan`**: about $+1$ for hand $-1$, $-1$ for hand $+1$; its size is diluted by the 3 x 3 regions' noisy fits
  (EMPIAR-10164 TS_01 at bin 2, hand $-1$: $+0.884 \pm 0.064$). A clearly wrong sign means the hand or the axis direction is
  off by 180°: the defocus at a particle's depth will then be wrong in extraction.
- **Tilt axis** (one line on the page, `axis` in the summary): the set's axis, how it relates to the .mdoc's (for
  example "mirrored: psi = -mdoc"), the series voting for and against its line and hand, after how many series it
  was adopted, and the series refitted, turned or keeping their own axis. A series named as keeping its own axis
  disagreed clearly with the rest; look at its tilts before aligning it. "Decided per series" means that no turn or
  mirror of the nominal axis explains the images: the nominal angle itself is off, so check the .mdoc.
- **Frames** (`frames` in the summary): whether the frames were read y-flipped. A warning that the tilt images are
  mirrored against the .mdoc's frame means the tomograms will have the wrong hand: run the job again with the other
  `flip_y`, or check the hand of the picks with a template and its mirror.
- **Drift** per tilt: a few Å is normal; tens of Å on one tilt usually mean a stage that had not settled.

## Pitfalls

- **Mirrored tomograms.** A wrong `flip_y` gives tomograms of the wrong hand, and neither the axis search nor the defocus
  gradient can tell. Check with a chiral template and its mirror, or a known map, before averaging.
- **Ring aliases.** With little dose a ring alias can fit as well as the true defocus; keep `df_search_a` around the
  nominal defocus and the consistency pass on.
- **Patches on tilt movies.** A few e/Å² per tilt cannot support local patches; keep `patches` 0.
- **A series that keeps its own axis** disagreed clearly with the rest of the session; look at its tilts before aligning
  it.

## References

{{refs grant_grigorieff2015 xiong2009 tegunov_cramer2019 burt2024}}
