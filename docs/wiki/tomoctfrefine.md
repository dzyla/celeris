# Per-tilt CTF refinement and tilt polishing

## In plain words

To see a piece of a cell in three dimensions, it is photographed many times while it is tilted. For every photograph
the program has estimated how far out of focus it is and how it is shifted. These first estimates are good, but not
perfect.

Once there is a map of the protein, they can be improved. The map says how each copy should look in each photograph.
If all copies appear a little too far to the left, the photograph is shifted. One copy alone is too noisy to show
this, but hundreds together do. Each correction is tested on data that were not used to find it. Then the particles
are cut out again and the map is computed anew, which can show finer detail.

## The problem

Two jobs correct each tilt of each series from the particles seen in it, after a subtomogram refinement
([[tomorefine]]). Both are RELION 5's per-tilt refinements in their simplest forms (Zivanov et al. 2022; Burt et al.
2024), and both write a corrected tilt series that [[tomoextract]] cuts the particles from again. The single-particle
counterparts are [[ctfrefine]] and [[polish]]. Both jobs are marked experimental in the dashboard.

| Job | What it fits per tilt | Options |
|---|---|---|
| *Tilt CTF refinement* (TomoCtfRefine) | a defocus offset and an amplitude scale | astigmatism, a dose B-factor |
| *Tilt alignment polishing* (TomoPolish) | a shift, or a smooth shift field over the image (a warp) | a small rotation of the tilt, a joint defocus change, motion within a tilt's frames, a deformation of the sample over the exposure (volume warp), each particle's motion over the tilts |

The defocus of a tilt image was fitted from the image alone ([[tomo-preprocess]]), and its shift from a few dozen
landmarks ([[tomoalign]]). After a refinement both are the limit. A tilt whose defocus is 300 Å off flips the CTF's
sign at high frequency, so its particles' images subtract signal; a tilt that sits 2 Å off moves every particle in it
by 2 Å. A refined map and refined poses turn every particle seen in a tilt into a measurement of that tilt's CTF and
position. One tilt is seen by all particles of its series, so its correction is well determined even where a single
particle's image is pure noise. The quantities estimated are each tilt's defocus offset, amplitude scale and shift (or
warp).

## The idea in simple terms

The refined map predicts what each particle should look like in each tilt image. Comparing hundreds of these
predictions with what the tilt actually recorded shows how the whole tilt is off: if every particle appears 2 Å to the
left of where the map puts it, the tilt is shifted; if the predicted and observed rings of the CTF drift out of step,
the defocus is wrong. No single particle could show this, but their sum can. Each correction is tested on data it was
not fitted to (the other half set, or held-out particles) before it is kept.

The defocus is not one number per image: in a tilted image the specimen is closer to the lens on one side of the tilt
axis than on the other (Figure 1). Every particle's CTF is computed at its own depth, and the fitted offset is one
change common to all of them.

## The model

**The data of one tilt.** Every particle $p$ seen in tilt $t$ is cut from the tilt image afresh at its refined position
(with the warp and the refinement's local shifts), in a large box, white and without the CTF applied, giving spectra
$x_p$. Its model is the projection $m_p$ of its own half map at its refined pose (gold standard), times the tilt's CTF
and dose weight $w_p$ at the particle's depth:

$$x_p \approx a\, w_p(d)\, m_p$$

with $a$ the tilt's amplitude scale and $d$ the defocus offset being fitted. The large box matters: the extraction's
stacks are cropped after the CTF is applied, which cuts off the CTF's delocalised signal and biases a defocus fitted on
them. The noise power $s^2$ per tilt and shell is the mean $|x|^2$ of its particles. The Gaussian log-likelihood
maximised over $a$ in closed form is the **profile likelihood**

$$\ell(d) = \frac{C(d)^2}{2 P(d)} \qquad C = \sum_p \sum_k \frac{\mathrm{Re}(\bar{x}_p\, w_p(d)\, m_p)}{s^2} \qquad P = \sum_p \sum_k \frac{|w_p(d)\, m_p|^2}{s^2}$$

for $C > 0$; the scale is $a = C/P$ at the best $d$.

**The references** (settings version 3; jobs made earlier run as they ran). Any difference in shape between the data's
amplitude spectrum and the model's is partly absorbed by the defocus, because $a$ absorbs only a constant factor, and
which frequencies carry a tilt's information changes with its dose. Three choices keep the model's spectrum that of the
data:

- `fit_reference` auto: when the extraction cropped its stacks below the fit's box, the half maps are reconstructed again
  from the particles cut at the fit's box (the same cut-outs the fit compares, each times its CTF and dose weight,
  inserted at its pose into its half set's map). The refinement's own half maps come from the cropped stacks, whose
  transfer oscillates with frequency where the crop cuts the CTF's delocalised signal. This reconstruction runs on
  the job's first GPU alone before the fits are shared among its GPUs; its accumulators, and the references made from
  it, are 2x padded and unpadded (gridding-corrected) when that does not fit in the GPU's memory.
- `reference_mask` sphere: the references are masked by a sphere 1.2 times the particle's radius, not by the
  refinement's solvent mask. A tight solvent mask removes part of the particle's low-resolution density from the
  reference; the data then hold more low-frequency signal than the model (1.5 times at 32 Å in the simulation below),
  and the defocus moves to compensate, more for the high-dose tilts, whose information lies at low frequencies.
- `signal_power` halves: $P(d)$ from the product of the two half maps' projections,
  $\sum w^2 \mathrm{Re}(m_1 \bar{m}_2)$, which contains none of their noise, with $C(d)$ against the other half map
  and weighted by the references' own filter, so that $C$ and $P$ weigh every frequency alike. $|m|^2$ of one half
  map contains that map's noise, whose share rises with frequency. The astigmatism fit uses the same sums. In this
  mode the two half sets' scans that the check of a tilt's offset compares are less independent than with one half
  map each: each half set's images are compared with the other half set's map, so both scans contain both maps.

On simulated tilt series whose star defocus is the truth (36 particles 320 Å apart, so no neighbour enters the 192 Å
fit box at any tilt; 4 Å pixels, 1.5 µm, 31 tilts over 0–90 e/Å², stacks cropped to 112 Å, noise 0.5 of the image's
standard deviation; tests/test_tomo_sta_fixes.py), the fitted offsets averaged over tilts with less than 30 e/Å² and with
60 e/Å² or more were:

| References | Mask | Low dose (Å) | High dose (Å) | Linear trend over 0–90 e/Å² (Å) |
|---|---|---|---|---|
| refinement's half maps | solvent | −88 | +45 | +192 |
| refinement's half maps | sphere | −55 | +47 | +153 |
| made again at the fit's box | solvent | +47 | +181 | +191 |
| made again at the fit's box | sphere | +27 | +32 | −7 |
| refinement's half maps, stacks not cropped | sphere | +38 | +43 | +2 |

(rows 2 and 5 two seeds, the others three; the scatter of single tilts about these means was 50–70 Å). With
little noise the last row gave +14 Å at every dose. With the signal power from one half map instead of both, the last
row was the same on these series (mean +24 Å, trend +11 Å); with references whose FSC fell to 0.143 at 11 Å (one tilt,
49 particles, exact images), one half map's power put the offset at −143, +301, +633 and +845 Å at 0, 30, 60 and
90 e/Å², both half maps' at +17, −36, +67 and +7 Å (±80 Å). Particles closer together than the box enter each other's
cut-outs at high tilt (the projected spacing shrinks with the cosine of the tilt); 208 Å apart in the same simulation,
their neighbours moved the high tilts' offsets by about +100 Å even without noise.

**Defocus and scale** (TomoCtfRefine). $d$ is searched on a grid of `defocus_step_a` within ±`defocus_range_a`, the
best point refined by a parabola. An offset is fitted only where the band can determine it: the band's fine end
$d_{hi}$ must pass the tilt's first CTF zero, $1/d_{hi}^2 \geq 1/(\lambda \Delta f)$. Inside the first lobe a defocus
change is nearly a change of scale, which $a$ absorbs, so $\ell(d)$ has no maximum there. The offset must also be
confirmed by the half sets: each half's best offset lies inside the range, scores above both range ends in the other
half with $z = C/\sqrt{V/2} \geq 3$, and the two agree within $\max(4\,\delta,\ R/4)$, with $\delta$ = `defocus_step_a`
and $R$ = `defocus_range_a`. $V/2$ is the variance of $C$ under noise. With `signal_power` halves, $C$ correlates the
particles with the other half's map weighted by the maps' filter $c_k = \sqrt{2F_k/(1+F_k)}$, and $V = \sum_k w_k^2 c_k^2 |m_k|^2/\sigma_k^2$
holds that map's noise, which $P$ (a product of the two half maps) does not; $z = C/\sqrt{P/2}$, used by jobs made
before settings version 6, had a standard deviation of $\sqrt{2/(1+\mathrm{FSC})}$ on noise (1.22 at an FSC of 0.2 in
a simulation), so its bar of 3 acted as about 2.5. A tilt that fails keeps
its input defocus and scale, and the summary counts these tilts. The offset is added to $U$ and $V$; the particles'
depths stay. Scales are made relative (median 1 in each series) and, with `scale_norm` all, multiplied by each series'
level over the median of all series, so that a series with weaker signal weighs less.

**Astigmatism** (`astigmatism`), in Cartesian form, without a singularity at $U = V$:

$$\Delta f(\varphi) = z_0 + A_1 \cos 2\varphi + A_2 \sin 2\varphi$$

with $z_0 = (U+V)/2$, $A_1 = \frac{U-V}{2}\cos 2\alpha$, $A_2 = \frac{U-V}{2}\sin 2\alpha$ and $\varphi$ the frequency's
direction. $(z_0, A_1, A_2)$ are fitted per tilt by L-BFGS on 80 % of each half set's particles and kept only when the
held-out 20 % gain likelihood.

**Dose B-factor** (`dose_bfactor`): per tilt and shell the ratio of data to model is modelled as
$c(k)\, s_t\, e^{-B_t k^2/4}$, relative within each series. With `dose_bfactor_model` dose (default) $B_t = \beta\,
D_t$, one slope $\beta$ per series ($D_t$ the tilt's pre-exposure; $\beta$ on a grid, $s_t$ in closed form, $c(k)$
alternated); with tilt, a free $B_t$ per tilt by alternating weighted least squares. The data are compared with the
projection of the other half map, since the particle's own half map contains the image's own noise and biases the
ratio upwards where the tilt's weight is small. The other half map is first registered onto the particle's own: the
translation of half map 2 against half map 1 (cross-correlation peak in the mask, sub-pixel) is taken out of its
projections as an image shift $(C d)_{xy}$, since gold-standard halves can drift apart as a whole and a drift reads as
signal lost with tilt; summary `half_offset_a`, and a warning above half a pixel. Every tilt seen by `min_particles` particles is fitted, whether or not
its defocus was determined. $B_t$ and $s_t$ go into the weights of the extraction ($w$) and of the 3D jobs ($w^2$).
On simulated tilt series with an extra $B$ rising from 0 to 720 Å² over 90 e/Å², the dose model found it with
$r$ = 1.000 (657 Å² at 90 e/Å², 121 particles), the free model with $r$ = 0.93. Whether such weights improve the map
depended on the simulation: the mean FSC to the truth over 8.6–16 Å, with the dose weighting alone, the fitted $B$ and
the true $B$, was 0.301, 0.359 and 0.359 for 144 particles 120 Å apart, and 0.400, 0.376 and 0.371 for 121 particles
208 Å apart.

With `dose_bfactor_model` ssnr, the tilts of all series are pooled into `dose_groups` groups by pre-exposure, as
RELION's Bayesian polishing weights frames by their own signal-to-noise ratio. Per group $g$ and shell, with $Y$ the
CTF-weighted correlation of the images with the other half map's projections, $W$ the model's power from the product
of the two half maps' projections (which contains neither map's noise) and $N_g$ the group's noise power per sample,
$$y_g(k) = \frac{Y_g}{W_g} \sqrt{\frac{\bar{N}}{N_g}}$$
is the square root of the group's signal-to-noise ratio relative to what its present weights assume ($\bar{N}$: the
noise power of all tilts; the 3D jobs weigh every tilt with one noise power per shell). It is fitted as
$c(k)\, s_g\, e^{-B_g k^2/4}$ with a free $B_g$ per group, the $B_g$ are made non-decreasing with the dose (weighted
pool-adjacent-violators; unconstrained, the highest-dose group, with little signal left beyond 20 Å, fitted $B$ about
100 Å² below the lowest-dose group), and $c(k)$ and the $s_g$ are fitted again at these $B_g$. Each tilt takes $B$
at its dose, linear between the groups' mean doses and along the end segments beyond them, and its own scale, fitted
to its sums in the same normalisation: $Y/W$ against the product of the two half maps, times the factor
$\sqrt{\bar{N}/N_g}$ taken at the tilt's dose as its $B$ (log-linear between the groups). In a simulation with the
tilts from 45 e/Å² on noisier at high frequency, the relative scales (true 1) were within 0.03 of 1 with that
factor and up to 0.23 off without it; against one half map's $|m|^2$, whose noise share rises with frequency, they
were 0.81, 1.00 and 1.11 at 0, 45 and 90 e/Å². On simulated series (extra $B$ 0–720 Å² over 0–90 e/Å², noise equal
to the image's standard deviation, two seeds) the group $B$ correlated with the truth at $r$ = 0.94 and 0.94 but
stayed low at high dose (382 and 463 Å² at 85 e/Å² for 680; the scales of the last tilts fall to 0.7 instead); the
mean FSC to the truth over shells 3–13 and 8–13 was 0.582 / 0.392 and 0.588 / 0.405, against 0.582 / 0.391 and
0.589 / 0.404 for the dose model and 0.592 / 0.400 and 0.588 / 0.391 without a fitted $B$.

**The tilt's own shift** (`shift_range_a`, 20 Å). The scan assumes that the particles of a tilt lie where the
alignment puts them. A tilt whose alignment shift is off by $t$ has spectra turned by $e^{-2\pi i k\cdot t}$ against the
model, so $C(d)$ carries $\cos(2\pi k\cdot t)$, which is negative beyond $|k| = 1/(4|t|)$: the scan then prefers a
defocus whose CTF changes sign there, and both half sets agree, because they share the tilt. The references the job
reconstructs from the cut-outs are also blurred by the shifts of all tilts. The job therefore finds each tilt's shift
first, as TomoPolish does (the peak of the summed correlation of the tilt's particles with the refinement's half maps,
accepted when it stands 4 robust standard deviations above the correlation map outside the search range), cuts the
particles and reconstructs its references at these shifts, and removes what is left from each tilt's spectra before
its scan. The shifts are reported and not written to the tilt series; when the `tilts` input is a TomoPolish of the
same refinement the search is skipped. On simulated tilt series (49 particles, 31 tilts, 4 Å pixels, fit to 8.5 Å,
every tilt's defocus off by 700 Å rms, three seeds) with shifts off by 4 Å rms per axis, the defocus error after the
fit was 835, 646 and 893 Å rms without this step and 108, 344 and 280 Å with it (109, 344 and 279 Å with TomoPolish
run first); with shifts off by 2 Å, 260, 459 and 591 Å against 109, 344 and 289 Å; with exact shifts the result did
not change. Removing the shift from the scan alone, with the references as before, did not repair the fit at 4 Å
(982, 698 and 1164 Å).

**Defocus with an envelope** (`defocus_envelope`, off): the defocus scan's sums are kept per shell and, for every
offset, the envelope $e^{-B k^2/4}$ ($B$ from −600 to 3000 Å²) that maximises $C_B^2/2P_B$ is chosen. For one tilt of
300 particles at 1.5 µm with an extra $B$ of 720 Å² it moved the best offset from +89 Å to −3 Å (true 0); on whole
simulated series the map's FSC to the truth went from 0.378 to 0.396 in one case and from 0.290 to 0.276 in another.

**Shift** (TomoPolish, `max_grid` 1). The correlation of all the tilt's particles with their models,

$$c(\tau) = \sum_p \sum_k \frac{\overline{w_p m_p}\, x_p}{s^2}\, e^{2\pi i k \cdot \tau}$$

peaks where the particles really are relative to where the alignment puts them; the peak within `max_shift_a`, refined
by a parabola, is added to the tilt's shift.

**Image warp** (`max_grid` 2 or 3). A displacement field $d_t(x, y)$ over the tilt image, a natural cubic spline through
$n \times n$ control values $V_j$ ($n$ = 2: bilinear, 3: one bend). The displacements enter as exact phase ramps,
$C_p(d) = \mathrm{Re} \sum_k G_{pk}\, e^{-2\pi i k \cdot d}$ with $G = \bar{x}\, w m / s^2$, and the control values
maximise

$$\frac{\left(\sum_p C_p(d_t(x_p))\right)^2}{\sum_p P_p} - \sum_j \frac{|V_j - \bar{V}|^2}{2\sigma_w^2}$$

by L-BFGS ($\sigma_w$ = `warp_sigma_a`). Grids of 1, 2 and 3 are fitted on 80 % of the particles and a finer grid is
kept only when the held-out 20 % gain. With `warp_grid` the field has $n_x \times n_y$ control values (for example
6 × 4, M's per-tilt grid), and the ladder of grids $1, \ldots, (n_x, n_y)$ grows both axes in proportion; every rung is
fitted from the best one so far and the tilt keeps the rung with the largest held-out gain (the square ladder
stops at the first grid that does not gain). The fit uses frequencies up to $\max(d_{0.2},\ 1.15\, d_{0.143})$ of the half
maps' FSC; beyond that the references are mostly noise. The field's mean goes into the tilt's shift, the rest into a
warp that [[tomoextract]] and [[tomoreconstruct]] apply.

**Fields per half set** (`warp_halves`). The objective above sums over both half sets' particles, so one field per
tilt is shared by the two half maps. With `warp_halves` the sum runs over one half set's particles at a time, each half
set chooses its own grid by its own held-out particles, and the field of half set $h$ is scored on the particles of the
other half set ($\Delta \ell$ against no field, as in the confirmation below). The agreement of the two fields,
$r = \sum_p d^{(1)}_p \cdot d^{(2)}_p / \sqrt{\sum_p |d^{(1)}_p|^2 \sum_p |d^{(2)}_p|^2}$ over every particle about
the tilt's mean, is reported as `image_field.halves_r`. With `confirm_shifts` each half set keeps its field only where its own held-out
particles gain with it; the cross scores are a report, not a gate. The held-out particles that pick the grid (the
largest gain over the ladder) are the ones that confirm it, so this gate is selection-biased: on noise it passes more
often than the one-field path's test against the other half set, whose pass rate on noise is the figure given above.
A half set with too few particles in a tilt for a held-out set is not tested and keeps no field there. The fields are written per image (ishifts/, with their part in
`fx_a`, `fy_a`); the tilt series is not changed.

**Reference** (`warp_reference`). With `own` each particle is compared with its own half map $m_p$, which contains the
particle's own image as it was cut: the correlation then has a term that favours no displacement, and the fitted field is
biased towards zero. With `other` the particle is compared with the other half map (after the offset between the two
maps is removed), which has no such term. Each half set's positions then depend on the other half's map, so the next
refinement's half maps are not independent (summary `image_field.halves_independent` false); the option is refused
with motion and the volume warp.
The summary key `image_field` reports the field this job fitted, the input tilt series' warp and their sum at the
particles (rms about each tilt's mean), and data/jNNN_image_field.npz holds the per-image values.

**Half-set confirmation.** Every tilt's shift or warp is fitted on one half set's particles and scored on the other's as
the log-likelihood gained against no correction, both ways; both gains must be positive. The result is recorded per
tilt (`polish_confirmed`, `polish_half_gain`) and in the summary; by default every fitted correction is applied. When
more than half of the tilts fail and the median gain is not positive, the job warns that the test cannot show these
corrections and that the map with and without the job should be compared: a failed test is not evidence that a
correction is noise (measured below). The half sets are split by position or by
object, so the two halves lie in different parts of the tilt image: where the displacement varies over the image each
half set fits another shift and neither gains on the other, although a shift is present. For every tilt that fails, the
same test is therefore repeated on a random split of the tilt's particles (`mixed_split_confirmed`,
`mixed_gain_median`); when that split confirms most of the failed tilts, the warning states that the displacement varies
over the image and that a warp grid can follow it (simulated tilts of 200 particles, 1 Å shift plus ±3 Å across the
image: half sets split at the median x confirmed 0 of 8 tilts, the random split 7 of 8). On noise alone (40 simulated particles per
tilt, 200 draws) 21.5 % of tilts pass, against 50 % for the uncrossed peak; a 3 × 2 Å shift at a signal-to-noise ratio
of 0.3 passed in every draw.

**Applying only confirmed tilts** (`confirm_shifts`). With it, a tilt keeps its input shift and warp unless the test
on a random split of its particles confirms the correction (jobs made before settings version 4 used the half-set
test; the tilts kept are in `polish_applied`). It is off by default because applying every fitted correction gave
the better maps. Measured with `max_grid` 3 and `motion` on, the map reconstructed at fixed poses and then refined,
scored in one fixed mask (mean FSC in a band) and, for EMPIAR-13735, against EMD-5592:

| data set | tilts kept: all / random split / half sets | mean FSC at fixed poses | after refinement | vs EMD-5592, mean FSC 12-8 Å (last map) |
|---|---|---|---|---|
| EMPIAR-13735, first round (11,716 ribosomes, 9-7 Å) | 308 / 295 / 70 | 0.265 / 0.264 / 0.226 | - | 0.523 / 0.523 / 0.500 |
| EMPIAR-13735, second round | 308 / 144 / 45 | 0.334 / 0.328 / 0.326 | 0.384 / 0.341 / 0.338 | 0.593 / 0.579 / 0.578 |
| EMPIAR-10164 (24,598 particles, 4.5-3.5 Å, RELION's FSC mask) | 85 / 76 / 3 | 0.119 / 0.120 / 0.118 | 0.169 / 0.167 / 0.151 | - |

The half-set test confirmed 3 of 85 tilts on EMPIAR-10164 and 23 % on the EMPIAR-13735 first round, while a random
split confirmed 89-96 %: the two half sets lie in the two halves of each image, and a correction that varies over
the image fails across them. Its pass rate did not rise with the number of particles in a tilt (200 to 3,000 on
EMPIAR-13735). In the second round the corrections were small (0.2 Å median) and a random split confirmed fewer than
half of them, yet applying them all was best: corrections too small for one tilt's test to show still add up over
the tilts.

**Tilt rotation** (`tilt_rotation`). With the warp, a small rotation $w$ (three components) of the tilt's projection
matrix, $A_t \leftarrow R(w) A_t$. A particle at $Y = A_t X$ then moves in the image by $[w \times Y]_{xy}$: unlike a
field over the image, a rotation moves particles by their depth. It is fitted with the control values under a Gaussian
prior (`rotation_sigma_deg`) and kept only when the held-out particles gain.

**Joint defocus** (`joint_defocus`). With the shift or warp, a change $\delta z$ of the tilt's defocus is fitted in the
same optimisation. A defocus change adds $\pi \lambda\, \delta z\, s^2$ to the CTF's phase $\chi$, so

$$\sin(\chi + \pi\lambda\,\delta z\, s^2) = \sin\chi\, \cos(\pi\lambda\,\delta z\, s^2) + \cos\chi\, \sin(\pi\lambda\,\delta z\, s^2)$$

and the cross term becomes a combination of $G$ and $G^q$, the same sum with $\cos\chi$ in place of $\sin\chi$. $\delta z$
has a Gaussian prior (`defocus_sigma_a`) and is kept when the held-out particles gain.

**Motion within a tilt** (`frame_motion`). A tilt image is the sum of its movie's frames, each moved by one whole-frame
shift. With `frame_motion` the frames are grouped (at most 12 groups) and the displacement of group $f$ at image
position $(x, y)$ is modelled as

$$d_f(x, y) = u_f + \sum_j \sum_\tau B_j(x, y)\, T_\tau(f)\, V_{j\tau}$$

with $\sum_f d_f = 0$, $u_f$ one shift per group, $B_j$ a spline over `frame_grid` × `frame_grid` points and $T_\tau$ a
spline over the groups' times. Each particle is cut from every group and compared with its half map's projection at that
group's exposure. The models none, shifts and grid are fitted on 80 % of the particles, and the one the held-out 20 %
gain most on is kept; a tilt that changed is summed again from its frames into new tilt images. The movies are those
of the TomoMotionCtf job that made the tilt images: `motion_job`, else the one up the inputs, else (tilt images imported
from a RELION star) the project's TomoMotionCtf job with the same tilt-image files; each tilt is matched to its movie
by its image file, else, in the series of the same name, by nominal tilt angle within 0.25° where pre-exposure (within
0.5 e/Å²) and frame count agree as well. The angle match is used for a series none of whose images, or most of whose
images, matched by file; tilts left unmatched (never matched by acquisition order alone) are not motion-corrected
again.

**Per-particle motion** (`motion`). Each particle's own path over the tilt series, the Bayesian motion model of
Zivanov et al. (2019) as Zivanov et al. (2022) apply it to tilt series. The tilts sorted by pre-exposure
$e_0 \leq e_1 \leq \dots$ are the frames $f$; particle $p$ is displaced in frame $f$ by

$$D_{pf} = T_{pf} - \sum_g w_{pg} T_{pg} \qquad T_{pf} = \sum_{j < f} (e_{j+1} - e_j)\, u_{pj}$$

with $u_{pj}$ its velocity (Å per e/Å²) and $w_p$ uniform over the frames the particle is seen in, so that the refined
centre stays the particle's mean position. In tilt $t$ its image moves by $[A_t D_{pf(t)}]_{xy}$. The velocities of one
half set in one series have the prior $u_j \sim N(0,\ \sigma_v^2 K)$ per step and axis, with

$$K_{pq} = e^{-\|X_p - X_q\| / \sigma_d}$$

so that neighbours move alike (the exponential kernel of Zivanov et al. 2019), and optionally a prior on the change of
velocity ($\sigma_a$). The prior's strengths are chosen by **held-out tilts**: every second frame in dose order is left
out, the trajectories are fitted on the others, and the left-out images' likelihood is compared with no motion. The best
choice stands only when its gain is at least 3 standard errors above zero over the particles; otherwise nothing moves.
This test applies to the automatic choice: when `motion_sigma_vel` and `motion_sigma_div_a` are both given, they are
used as given and the held-out gain is only reported. Each half set's trajectories come from an optimisation of their
own (its particles, its images, its prior blocks), so that they depend on nothing the other half set holds.

*Compared with RELION 5* (`relion_tomo_align --motion`). RELION fits, in one optimisation per tomogram, three angles
and a 2D shift per tilt, a free 3D offset $\Delta_p$ per particle and the velocities $v_{pm}$ between consecutive
frames, so that particle $p$ is at $X_p + \Delta_p + \sum_{m < f} v_{pm}$ in frame $f$. The velocities of all particles
of the tomogram, both half sets together, have the covariance

$$\mathrm{cov}(v_{pm}, v_{qm}) = (\sigma_v \epsilon)^2\, e^{-\|X_p - X_q\| / (\sigma_d \epsilon)}$$

with $\epsilon$ the dose of one tilt (both parameters are scaled by it unless `--abs_params` is given), and the cost
$\sum_m \|x_m\|^2$ on their basis coefficients beside the whitened cross-correlation of each image with its own half
map's projection. Celeris differs in four ways: the tilts' shifts and fields are fitted first and then kept fixed; no
separate offset is fitted (the refined centre stays the mean position); the prior couples only particles of the same
half set; and the prior on the coefficients is $N(0, 1)$, a cost of $\frac{1}{2}\|c\|^2$. RELION's $\sigma_v$ therefore
corresponds to $\sigma_v / \sqrt{2}$ here and RELION's $\sigma_d$ to $\epsilon \sigma_d$
(`tomo_motion.relion_equivalent`): the tutorial's 0.2 Å per e/Å² and 5,000 Å at 3 e/Å² per tilt are 0.141 Å per e/Å²
and 15,000 Å. RELION's optional 2D deformation is one field for all tilts unless `--per_frame_deformation` is given; the
image warp here is one field per tilt.

**Volume warp** (`volume_warp`). The sample of a tilt series deforms as the dose accumulates: it bends, swells or
shears, and the motion of a point depends on its depth as well as on its position in the image. A field over the tilt
image cannot follow this, because particles at the same image position but at different depths move differently. The
volume warp of M (Tegunov et al. 2021) models the deformation as one smooth field per series, shared by all its
particles:

$$F(X, e) = \sum_j \sum_k b_j(X)\, c_k(e)\, V_{jk}$$

with $b_j$ a natural cubic spline over an $n_x \times n_y \times n_z$ grid spanning the particles, $c_k$ a
natural cubic spline over $n_t$ nodes spanning the series' doses, and $V_{jk}$ a 3D displacement (Å) at each node. Three
parts of a displacement belong to other parameters and are removed from $F$: the part common to all particles in a
frame (the tilt's shift), a rotation of the whole sample in a frame (the tilt's angles) and the part constant over the
frames (the particle's refined position):

$$D_{pf} = F(X_p, e_f) - (t_f + \omega_f \times (X_p - X_c)) - m_p$$

where the rigid motion $t_f$, $\omega_f$ of each frame and the constant $m_p$ of each particle are fitted to $F$
together by least squares over the frames in which each particle is seen (the rigid motions from the fitted particles,
$X_c$ their centroid). When every particle is seen in every frame this is the rigid fit in each frame followed by each
particle's mean over the frames; when particles are seen in different frames, the two are coupled and are solved
together. The rotation of the whole sample is removed also when `tilt_rotation` is off: the tilts' angles then stay as
the alignment left them, and the field holds no rotation of the sample either. Particle $p$'s image in tilt $t$ moves
by $[A_t D_{pf(t)}]_{xy}$, read from the same correlation surfaces as the per-particle motion, and the control values
have the prior $V_{jk} \sim N(0, \sigma^2)$ (`volume_warp_sigma_a`).

Each half set of each series is a block with its own field: its grid spans that half set's particles, its control
values are fitted to its own images against its own half map in a separate optimisation, and its grid is chosen by
its own held-out particles, so the two half sets share no field parameter and no choice of grid. The correlation
surfaces themselves are centred on the per-tilt shift or warp, and each tilt's amplitude is fitted, from all particles
before the field is fitted (as for the per-particle motion). The grid is chosen by **held-out particles**, block by
block: the grids 2×2×1×2, 2×2×2×2, 3×3×2×2, 3×3×2×3, 3×3×2×4, 3×3×3×4, 4×4×3×5 and 5×5×3×6 (written
$n_x \times n_y \times n_z \times n_t$; up to the one asked for, and no further once two grids in a row gain less than
the block's best) are fitted on 80 % of each block's particles, and the other 20 % are scored at the field evaluated at
their own positions. A block keeps, among the grids whose held-out gain over no field is at least 3 standard errors
above zero (paired over its particles), the one with the largest gain; otherwise it gets no field, as does a block of
fewer than 50 particles, which is too small to fit or to test a field (5×5×3×6 has 1,350 parameters). The chosen grids
are then fitted on all particles. With `motion` on as well, the particles' own tracks are fitted on top of the field;
the held-out tilts that choose the motion's prior are then scored on top of a field fitted without them.

## A worked example

In a series tilted to 60° with the CTF fitted at 3.0 µm on the tilt axis, the specimen 3000 Å either side of the axis
lies 3000 tan 60° = 5,200 Å nearer to or further from the lens: the defocus runs from 2.48 to 3.52 µm across the image
(Figure 1, left). The two edges' CTFs drift apart with frequency; their phases differ by $\pi$ where
$\pi \lambda\, \Delta(\Delta f)\, s^2 = \pi$, at $d = \sqrt{\lambda\, \Delta(\Delta f)}$ = 14 Å at 300 kV (right). One
defocus for the whole image would subtract signal beyond about 14 Å on one side of it. The particles' CTFs are therefore
computed at their own depths, and the refinement fits one offset common to all of them.

The first-zero rule sets which tilts can be fitted: at 3.5 µm and 300 kV, $\sqrt{\lambda \Delta f}$ = 26 Å, so a fit
band that stops at 30 Å cannot fit a defocus, and one that reaches the refinement's 8 Å resolution can.

{{figure tomo-ctf-tilt "Left: the defocus across a tilt image 6000 Å wide, with 3.0 µm at the tilt axis, at tilts of 0°, 30° and 60° (from `celeris.tomo_reconstruct.defocus_slope`). Right: the CTF at 60° tilt at the tilt axis and at the two edges of the image, 300 kV, $C_s$ 2.7 mm, amplitude contrast 0.1 (from `celeris.engine.ctf_2d`); the edges are in opposite phase near 14 Å."}}

## The algorithm

Both jobs:

1. Load the refinement's poses and its two half maps at the fit's box; the base tilt series is the `tilts` input (an
   earlier correction, then corrected again) or the extraction's.
2. Tilt by tilt, for tilts seen by at least `min_particles` particles: read the tilt image, cut its particles (`bin`,
   `box`), project their own half maps at their poses, and use the band from `min_res_a` to the refinement's resolution
   (or `max_res_a`).
3. TomoCtfRefine: the defocus grid, the best offset and scale, the half-set tests; then astigmatism and B-factor if
   asked. TomoPolish: the shift peak or the warp fit, with the half-set confirmation; with `motion`, every image's
   correlation surface about its position.
4. TomoPolish `volume_warp`: the grid of each series and half set by its own held-out particles, then its field; `motion`:
   the prior's strengths by held-out tilts, then the trajectories on top of the field. Both are written per image.
5. Write the corrected tilt series and the per-tilt figure. Nothing is re-extracted here: run [[tomoextract]] with the
   refinement as picks and this job as tilts, then [[tomorefine]], and repeat.

## In the code

The particles of one tilt, cut afresh: positions moved by the warp and the local shifts, cut without the CTF in the
large box, and the models projected from each particle's own half.

{{code celeris.tomo_ctfrefine_core.tilt_particles}}

The astigmatism fit with its held-out check:

{{code celeris.tomo_ctfrefine.fit_astigmatism}}

The warp: one tilt's control values by L-BFGS on the profile likelihood with the spread prior, and the choice of grid by
held-out particles.

{{code celeris.tomo_warp.fit_grid}}

{{code celeris.tomo_warp.fit_field}}

Per-particle motion: the prior's strengths by held-out tilts, with the test on the best gain.

{{code celeris.tomo_motion.choose}}

The volume warp: one series' half set as a block, its displacements with the gauge removed, and the choice of each
block's grid by its held-out particles.

{{code celeris.tomo_volwarp.Block.displacements}}

{{code celeris.tomo_volwarp.choose}}

## Settings

TomoCtfRefine:

| Setting | Default | What it changes |
|---|---|---|
| `defocus_range_a` | 2000 | Offsets searched per tilt (± Å). A tilt whose best offset is at the edge keeps its value; widen the range if many are. |
| `defocus_step_a` | 50 | Grid step (Å), refined between points. |
| `fit_scale` | on | Fit the tilts' amplitude scales. |
| `scale_norm` | all | Scales relative to all series (as RELION's rlnCtfScalefactor) or to each series. |
| `astigmatism` | off | Also each tilt's astigmatism, kept where held-out particles agree. |
| `dose_bfactor` | off | A B-factor per tilt on top of the dose weighting, for every tilt with particles. |
| `dose_bfactor_model` | dose | dose: $B$ proportional to the pre-exposure, one slope per series; ssnr: a $B$ per dose group from the group's signal-to-noise ratio; tilt: a free $B$ per tilt. |
| `dose_groups` | 8 | With ssnr: the number of dose groups (all series pooled). |
| `fit_reference` | auto | The fits' references: made again from the particles cut at the fit's box when the stacks were cropped smaller (auto), always (recut), or the refinement's half maps. |
| `reference_mask` | sphere | The references' mask: a sphere 1.2 times the particle's radius, or the refinement's solvent mask. |
| `signal_power` | halves | The model's power from the product of the two half maps (halves) or from one half map (reference). |
| `defocus_envelope` | off | Fit the defocus with each tilt's own envelope profiled out. |
| `shift_range_a` | 20 | Each tilt's own image shift is found first within this range (Å); the particles are cut and the references made at it. The tilt series' shifts are not changed. 0: not looked for. |
| `max_res_a` | 0 | Fine end of the fit band (Å); 0: the refinement's resolution. |
| `min_res_a` | 30 | Coarse end of the fit band (Å). |
| `bin` | 0 | Binning of the fresh cut-outs; 0: the extraction's. |
| `box` | 0 | Box of the fresh cut-outs (pixels); 0: the extraction's box before its crop. It must hold the CTF's delocalisation. |
| `min_particles` | 20 | Tilts seen by fewer particles keep their values. |
| `local_shifts` | on | Cut at the refinement's per-image shifts too. |
| `holdout` | 0.2 | The held-out share for the astigmatism check. |
| `scratch` | auto | Not used: the job reads the tilt-series images directly, so nothing is copied to the scratch disk. The setting is not on the form, and values other than auto are refused. |
| `gpus` | auto | The GPU the queue runs it on. |

TomoPolish:

| Setting | Default | What it changes |
|---|---|---|
| `max_shift_a` | 20 | Largest correction looked for per tilt (Å). |
| `confirm_shifts` | off | Apply only the tilts whose correction a random split of their particles confirms; off applies every fitted tilt, which gave the better maps (the half-set test is recorded either way). |
| `max_grid` | 1 | 1: one shift per tilt; 2 or 3: an image warp, a finer grid kept only where held-out particles gain. |
| `warp_sigma_a` | 10 | Prior on the warp's control values' spread (Å). |
| `warp_grid` | "" | Largest warp grid as nodes along x and y (`6x4`, `auto`); empty: square grids up to `max_grid`. |
| `warp_halves` | off | Each half set's warp from its own particles; written per image, the tilt series unchanged. |
| `warp_reference` | own | `own` or `other` half map as each particle's reference in the warp fit. |
| `holdout` | 0.2 | The held-out share that chooses the grid and the options below. |
| `max_res_a` | 0 | Fine end of the band (Å); 0: the refinement's resolution. |
| `min_res_a` | 40 | Coarse end of the band (Å). |
| `bin`, `box` | 0, 0 | As for TomoCtfRefine. |
| `min_particles` | 20 | Tilts seen by fewer particles keep their values. |
| `local_shifts` | on | Cut at the refinement's per-image shifts too. |
| `tilt_rotation` | off | A small rotation of each tilt fitted with the warp. |
| `rotation_sigma_deg` | 0.5 | Its prior's standard deviation per component (°). |
| `joint_defocus` | off | A defocus change per tilt fitted with the shift or warp. |
| `defocus_sigma_a` | 200 | Its prior's standard deviation (Å). |
| `frame_motion` | off | Align the tilt movies' frames again against the half maps and write new tilt images (needs the movies). |
| `frame_grid` | 3 | Control points per side of the within-tilt field. |
| `frame_sigma_a` | 2.0 | Its prior's standard deviation (Å). |
| `frame_range_a` | 5.0 | Largest frame displacement looked for (Å). |
| `motion_job` | 0 | The TomoMotionCtf job whose movies are read (0: up the inputs, else by the tilt-image files). |
| `motion` | on | Each particle's trajectory over the dose-ordered tilts (off for jobs made before settings version 3). |
| `motion_sigma_vel` | 0 | Velocity prior (Å per e/Å²); 0: chosen by held-out tilts. |
| `motion_sigma_div_a` | 0 | Distance (Å) over which neighbours move alike; 0: chosen by held-out tilts. |
| `motion_sigma_acc` | 0 | Prior on the change of velocity; 0: chosen by held-out tilts. |
| `motion_range_a` | 6.0 | Largest displacement of a particle in one tilt (Å), for the per-particle motion and the volume warp. |
| `volume_warp` | off | A deformation of each series' sample over the exposure: `auto` (grids up to 5×5×3×6), a grid such as `4x4x3x5`, or empty (off). |
| `volume_warp_sigma_a` | 5.0 | Prior standard deviation of the volume warp's control values (Å). |
| `scratch` | auto | Not used, as for TomoCtfRefine. |
| `gpus` | auto | The GPU the queue runs it on. |

The options other than `motion` are off by default because none improved the map clearly on the test sets: EMPIAR-10164 (HIV-1 capsid at
bin 1) and the *E. coli* lamellae of EMPIAR-11983 (12,703 ribosomes; Powell et al. 2025), judged by the map-model FSC
against PDB 5L93 and PDB 7K00. Each option was tried on the data set its row names; the EMPIAR-10164 particle set
differs by row, as stated:

| Option | Data set | Result |
|---|---|---|
| `tilt_rotation` | EMPIAR-10164 | the tutorial's 8,682 particles and mask, 4.5 to 3.5 Å: 0.5348 to 0.5322 (lower) |
| `tilt_rotation` | EMPIAR-11983 | 8 to 4.5 Å: about +0.003 |
| `joint_defocus` | EMPIAR-11983 | 192 of 781 tilts changed by a median 15 Å; map 4.578 against 4.576 Å |
| `frame_motion` | EMPIAR-11983 | 4.576 to 4.489 Å; 8 to 6 Å: 0.3519 to 0.3531; 7 times the run time |
| `motion` | EMPIAR-10164 | 21,346 particles, 3.364 to 3.358 Å after refinement (tutorial's FSC mask); 8,997 particles, 3.327 to 3.302 Å (relion_postprocess), map-model 0.541 to 0.538 |
| `motion` | EMPIAR-13735 | 11,716 ribosomes at fixed poses, 7.28 to 6.82 Å; on by default (about 140 s per job on EMPIAR-10164) |

## Reading the results

- **The per-tilt figure** (ctf_refine.png, polish.png): offsets, scales and shifts against tilt angle. Defocus offsets
  of a few hundred Å scattered about zero, growing at high tilt, are typical; a whole series offset by thousands of Å
  points to a wrong hand or pixel size upstream. Shifts of a few Å, larger late in the series, are typical.
- **Counts in the summary**: tilts whose defocus the half sets did not confirm, and tilts whose shift was not confirmed
  (`shift_not_confirmed`, `half_gain_median`). Many unconfirmed tilts with a median gain at or below zero mean the
  tilts have given what they had, unless a random split of the same particles confirms them (`mixed_split_confirmed`):
  then the displacement varies over the image and the two half sets, which lie in different parts of it, disagree.
- **Measured.** On EMPIAR-10164 (21,346 particles at bin 1, the tutorial's FSC mask), after the first round of
  TomoCtfRefine the map at fixed poses reached 3.80 Å with one shift per tilt and 3.78 Å with the warp (map-model FSC
  against 5L93 between 4.5 and 3.5 Å, 0.395 to 0.406); the warp fields stay small (rms 0.35 Å in the first round, 0.05
  Å in the second). The full chain of two rounds and refinement reached 3.37 Å in the same mask, where RELION 5's final
  map reads 3.28 Å (the tutorial reports 3.32 Å); [[tomorefine]] gives the same comparison.
- **Against RELION 5's own refinements** on the same data: per-tilt defocus changes correlate with RELION's at r 0.83 in
  round 1 and 0.96 cumulatively over two rounds (slope 0.91); relative scales at r 0.84; per-tilt shifts at r 0.99 to
  1.00. Signs, units and frames agree.
- **Per-particle motion** (`motion`): the summary lists the chosen strengths, the held-out gain and its z, every tried
  combination, and the displacements by dose; an automatic choice with z below 3 is listed as rejected, and nothing
  moves (strengths given by hand are used as given). On
  simulated particles drifting ±5 Å in a smooth field, the trajectories were recovered to 0.7 Å rms (one image alone:
  2.1 Å), and particles that did not move got no motion. On EMPIAR-10164 (HIV CA, 20,795 particles at bin 1, after
  two rounds of tilt fits and the image warp, the tutorial's FSC mask) the held-out choice (0.05 Å per e/Å², 10,000 Å,
  z 8.1; displacements 0.1 Å rms) moved the map at fixed poses from 3.397 to 3.394 Å, the mean FSC between 4.5 and 3.5
  Å from 0.467 to 0.473 and the mean map-model FSC against 5L93 from 0.518 to 0.519; after refinement 3.385 to 3.373 Å.
  RELION's tutorial prior in these units (0.141 Å per e/Å², 15,000 Å) gave the same map (3.398 Å, 0.474, 0.520) with
  a held-out z of 1.6 only. On EMPIAR-13735 (ribosomes, 11,716 particles at 2.4 Å per pixel, after the
  tilt fits and the image warp) the held-out choice (0.2 Å per e/Å², 1,000 Å, z 45; displacements 1.1 Å rms) moved
  the map at fixed poses from 7.28 to 6.82 Å in one fixed mask (mean FSC 12-9 Å 0.533 to 0.582), and the FSC 0.143
  against the deposited EMD-5592 from 9.65 to 9.32 Å.
- **Volume warp** (`volume_warp`): the summary lists, for every series and half set, the grid chosen (or why none:
  too few particles, or no grid gaining by 3 standard errors) with the held-out gain and its z for every grid tried;
  for the blocks with a field together, the held-out gain and z, the number of particles with a field and the field's
  displacements by dose, frame and depth. volume_warp.png shows the field of the largest block at three depths and
  three doses (arrows in the plane, colour along z) and the rms of every block's field by dose. volume_warp.npz holds
  every field (grid, control values, spans, the rigid motions removed). On simulated surfaces with a field that
  depends on depth and grows with dose, the image displacements were recovered to within a fifth of one image's error,
  a grid with depth nodes was chosen, and a sample that did not deform, or that only drifted and rotated as a whole,
  got no field; series of 10 and 150 particles that did not move, beside a deforming series of 300, got none (with
  one grid chosen for all series together, the 10-particle series received 0.42 Å rms of noise). On one of our data
  sets of 19,280 particles in 25 tilt series (33 series half sets of 1 to 2,575 particles; 2.94 Å pixels, already
  corrected by per-tilt warps), at fixed poses: 15 half sets kept a field (5×5×3×6 in the ten largest; 16,431
  particles; held-out gain 3,780 nats, z 24.3; image displacements 0.91 Å rms about each tilt's mean), and the mean FSC
  between 15 and 12 Å rose from 0.491 to 0.511 (0.143 crossing 10.15 to 10.07 Å), and to 0.520 (10.04 Å) with the
  per-particle motion fitted on top of the field (held-out gain 1,030 nats, z 15.7); the per-particle motion alone gave
  0.512 and 10.05 Å. On EMPIAR-10164 (24,598 particles at 1.35 Å, C6, after one round of TomoCtfRefine and
  TomoPolish), at fixed poses: 9 of the 10 half sets kept a field (2×2×2×2 to 5×5×3×6, z 4.0 to 7.1 each; held-out
  gain 1,640 nats, z 15.6; 0.37 Å rms in the images), the 0.143 crossing moved from 4.44 to 4.35 Å and the mean FSC
  between 6 and 5 Å rose from 0.263 to 0.274; the per-particle motion alone gave 4.34 Å and 0.279, and on top of the
  field it was not kept. One grid chosen for all half sets together had given 4.31 Å and 0.279 there (and 0.515 at
  15 to 12 Å on our set): each half set's own held-out particles test less data than all of them together,
  so a half set with a weak gain keeps a coarser grid or none. Each frame is a single tilt image, which shows a displacement only in its own image plane: the
  part along that tilt's beam is determined only through the field's smoothness over the neighbouring frames, which
  were recorded at other angles, and the prior keeps what remains undetermined small. The arrows of volume_warp.png
  therefore show one of several fields that move the images alike; the image displacements are what was measured.

## Pitfalls

- **A narrow band.** A fit band that does not pass the first CTF zero of a tilt cannot determine its defocus; the tilt
  keeps its value. Extend `max_res_a` only as far as the refinement's resolution supports.
- **A small box.** The fresh cut-outs must hold the CTF's delocalised signal; a box too small biases the defocus.
- **Too few particles per tilt.** Tilts seen by fewer than `min_particles` are not fitted; small series and high tilts
  at the field's edge keep their values.
- **Expecting the next round to help.** Most of the gain comes in the first round. Whether a later round helped is
  read from the maps, not from how many tilts the half sets confirm: on EMPIAR-13735 a second round with 262 of 308
  tilts unconfirmed still improved the map over the same round with only the confirmed tilts applied.
- **Forgetting to re-extract.** These jobs write tilt series, not particles: the gain appears only after
  [[tomoextract]] and [[tomorefine]] run on them.

## References

{{refs zivanov2022 burt2024 zivanov2019 tegunov2021 powell2025}}
