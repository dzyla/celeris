# TemplateMatch: high-resolution 2D template matching

## In plain words

Particles are usually found by their rough shape, as dark blobs of the right size. Dirt and neighbouring proteins can
look like that too. If the structure of your protein is already known, you can search for its fine pattern instead,
which hardly anything else shares.

The program compares the known structure, turned in every possible way, with every place in the picture. A match gives
the position and also the direction of the particle. With so many attempts some matches happen by chance, so only
those that are clearly better than chance are kept. It takes much more computing than the usual search.

## The problem

Picking by shape ([[pick]]) uses only low resolution, where a particle is a blob and so are its neighbours, ice and
aggregates. At high resolution a projection of a known structure is a very specific pattern: it matches the particle
and almost nothing else, but only at the right orientation (within a degree or two) and at the right defocus. *High-resolution template matching* (TemplateMatch) searches every micrograph with projections of a known 3D map at every
orientation of a fine grid and several defocus planes, at 3.5 Å by default. Where a projection fits far better than
chance, there is a particle, and the search has found its position, its 3D orientation and its height in the ice (from
the defocus) at once. The method is that of Rickgauer et al. (2017), as implemented in the `match_template` program of cisTEM
(Grant et al. 2018; Lucas et al. 2021): the same whitening, per-pixel statistics and false-positive threshold, with a faster cascade as
the default mode. The picks feed [[extract]], and their poses start a [[refine3d]] or a [[reconstruct]] without any
search. The difficulty is the size of the search: for beta-galactosidase (EMPIAR-10204, D2 symmetry) 395,760
orientations times 13 defocus planes at every pixel, and with that many trials the best match on pure noise is high
too.

## The idea in simple terms

Imagine sliding a transparency of the particle, in every possible orientation, over a very noisy photograph, and
recording at every position the best agreement. Noise alone produces some agreement everywhere, and the more
orientations you try, the higher the best accidental agreement becomes. If the noise is made white and every template
has the same total energy, the agreement on noise follows a known distribution, so the height that one accidental
match per micrograph reaches can be computed in advance. Anything well above that height is a particle.

The picture leaves out that the trials are not independent (neighbouring orientations look alike), which makes the
computed threshold conservative, and that the full search is too slow for routine use; the default mode finds
candidate sites at low resolution first and searches only there at full resolution.

## The model

**Whitening.** The micrograph is Fourier-binned to `res_a` / 2 per pixel, divided by the square root of its radially
averaged power spectrum $P(k)$ (lightly smoothed over shells), and scaled to unit variance:

$$\hat{f}(k) = \frac{F(k)}{\sqrt{P(|k|)}}$$

The noise is then white, the same at every frequency. Dark particles are negated (white protein).

**Templates.** For an orientation $A$ and a defocus offset $\delta z$, the template is the map's central slice
([[projection]]) times the micrograph's CTF at defocus $\Delta f + \delta z$ ([[ctf]]), times the same whitening curve,
low-passed to `res_a`; back in real space it is set to zero mean and unit norm:

$$t_{A, \delta z} = \mathcal{F}^{-1}\left[ \frac{\mathrm{CTF}_{\Delta f + \delta z}(k)\, \hat{V}(A^T k)}{\sqrt{P(|k|)}} \right], \qquad \sum_u t = 0, \quad \sum_u t^2 = 1$$

**The template's B-factor.** A particle's signal in the micrograph falls off with resolution faster than the map's
(dose, motion, the detector, radiation damage), and the matched filter is the template with the same fall-off. With
`bfactor` -1 (the default; 0 uses the template as it is) the search measures it on each micrograph: the power spectrum on the working grid between
10 Å and `res_a` (at least 4.2 Å) is fitted as

$$E|F(k)|^2 = N(|k|) + A\, T(|k|)\, e^{-B |k|^2 / 2}\, \mathrm{CTF}^2_t(k)$$

with $N$ a smooth background, $T$ the template's own radially averaged power and $\mathrm{CTF}^2_t$ the CTF at the
micrograph's fit (a defocus offset of up to 600 Å is fitted too), averaged over a specimen thickness $t$ (McMullan et
al. 2015). $B$ is chosen by the likelihood of the power, and the templates are multiplied by $e^{-B |k|^2 / 4}$ with
$B$ clamped to 0 - 400 Å²: a template is never sharpened. Where a thick specimen explains the fading rings (lamellae,
cells) or the template is blurred already, $B$ is 0 and the template stays as it is; without rings above the
background it is 0 too. Neither picks nor scores enter the fit. On 16 held-out images of apoferritin the cascade found
0.519 of the deposited particles against 0.405 with the template as it is (precision 0.845 against 0.854). The
**Fast search** preset found 0.255 against 0.192 at the same speed. With `near_misses` on, more candidates then fall
within the near-miss step's band below the threshold; the step searches them nearest the threshold first, in blocks, and ends when the gains
found so far say that fewer than half a candidate of the rest would reach the threshold (below). On 8 images with a
475 kDa particle planted (C1, 12 per image) the cascade with `near_misses` on found 0.615 against 0.396 with the template as it is, at
32 against 29 s per micrograph; the step on every candidate took 133 s for the same picks
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tm2d-template-envelope.md)).

The map is solvent-masked and low-passed first. With a unit-norm template on white, unit-variance noise, the
cross-correlation $c(x) = \sum_u t(u)\, \hat{f}(x + u)$ at a position without a particle is close to
$\mathcal{N}(0, 1)$.

**The z-score.** For every pixel $x$ the search keeps, over all $N_T$ trials (orientations times planes), the maximum
$c_{max}(x)$, the trial that gave it, and the mean and standard deviation of $c$ over all trials:

$$z(x) = \frac{c_{max}(x) - \mu(x)}{\sigma(x)}$$

Dividing by the pixel's own trial statistics removes what all templates share (local contrast, ice); this map is
cisTEM's scaled maximum intensity projection.

**The threshold.** If the $N_{pix} N_T$ values were independent $\mathcal{N}(0, 1)$, the expected number above $z$
would be $N_{pix} N_T \cdot \frac{1}{2} \mathrm{erfc}(z / \sqrt{2})$. Setting it to $n_{fp}$ = `false_positives` (1 per
micrograph) gives

$$z^{*} = \sqrt{2}\ \mathrm{erfc}^{-1}\left( \frac{2\, n_{fp}}{N_{pix}\, N_T} \right)$$

7.0 to 7.65 for $10^{12}$ to $10^{14}$ trials (7.35 for $10^{13}$, the 7.34 of Rickgauer et al. 2017; 7.43 for
beta-galactosidase). The expected number of trials above $z^*$ is a sum over the trials, so it needs no independence
between them; and since each pick carries the score of one trial, the expected number of false picks is at most
$n_{fp}$. What the threshold does assume is the null distribution of each score: $\mu$ and $\sigma$ are estimated from a
sample of trials, and the tail of the score need not be Gaussian, so $z^*$ is a nominal threshold, and its
false-positive rate is measured. At $z^*$ = 7.724 the default cascade made 0.47 picks per image on 30 phase-randomised
images of yeast lamellae (EMPIAR-11544; 13, 15 and 14 picks with three random seeds of the phase randomisation, 0.43 to
0.50 per image) against the nominal 1 (scripts/tm2d_audit.py; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tm2d-audit-044.md)). In a
separate run, 15 real lamella images searched with an unrelated template (beta-galactosidase) gave no pick
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tm2d-audit.md)).

**Depth.** The best plane's offset $\delta z$ (refined by a parabola through the planes' scores) is the particle's
height in the ice. Defocus is underfocus-positive (the RELION convention), so $\delta z > 0$ means *lower* in the ice,
nearer the objective lens. Per micrograph a plane is fitted to the kept picks' depths: the ice's tilt, and the spread
of the depths about it (the thickness the particle centres fill, plus each pick's defocus error: a median of 58 Å for
particles injected into micrographs of EMPIAR-10644 at known depths; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tm-absolute.md)).

**Statistics of each pick.** Besides $z$, every pick stores the numbers the search has at its pixel: its best
correlation $c_{max}$, the mean $\mu$ and standard deviation $\sigma$ of the correlation over the sampled orientations
and planes (`search_mean`, `search_sd`), and the signal-to-noise ratio

$$\mathrm{SNR} = c_{max} / \sigma_0, \qquad \sigma_0 = 1$$

the best correlation over the noise level of one correlation (the micrograph is whitened to unit variance and every
template has unit norm, so a correlation on noise is $\mathcal{N}(0, 1)$; cisTEM's SNR divides by the standard
deviation over the whole search instead). At a particle the spread over orientations is large, which lowers $z$ but
not the SNR: strong particles can have a modest $z$, and peaks beside a particle can reach the particles' $z$ with a
third of their SNR. Zhang, Grant and Grigorieff (2026) used both numbers. Celeris combines them into one score: with
$Q$ the upper tail of the standard normal,

$$p_N(t) = 1 - (1 - Q(t))^{N_T}, \qquad p = \max(p_N(z),\ p_N(\mathrm{SNR})), \qquad \mathrm{log\_p} = -\log_{10} p$$

$p_N(t)$ is the chance that the best of $N_T$ independent $\mathcal{N}(0, 1)$ correlations at one pixel reaches $t$.
Taking the larger of the two is an intersection-union test, valid at its level whatever the dependence between $z$
and the SNR: a pick counts only when both are improbable under noise. Like $z^*$, $p_N$ assumes standard normal scores
under noise; positive correlation between the trials only makes it conservative. This is Celeris's own score, not
the 2D template-matching p-value of Zhang, Cossio, Rangan, Lucas and Grigorieff (2025), which models the joint noise
distribution of the two statistics. The expected number of false picks per micrograph at a score is
$N_{pix}\, p$. Each pick also carries its micrograph's CTF fit resolution, whether that fit is trusted, the water-ring
index, the ice share of the region map and the relative ice thickness (Å above the thinnest micrograph of the MotionCtf
job).

**Filters.** `rules` keeps a pick only inside every given range of these values, besides the threshold, for example
`snr >= 6`, `log_p >= 8`, `search_mean >= 0`, `search_sd <= 1.1` or `ice_a 0..800`. `ice_a` is relative to the
thinnest micrograph of the job, not an absolute thickness: the 100 to 800 Å range of Zhang et al. (2026) does not carry
over. The job's page changes the rules on the same job, like the threshold. On two simulated micrographs of nine
particles each, the peaks around each particle reached $z$ 6.6 to 7.8, as high as the particles' own 6.8 to 8.8, but
their SNR was 8 to 18 against the particles' 30 to 37 and their mean correlation over orientations 0 to 3 against 6 to
9: `snr >= 20` or `search_mean >= 3` kept every particle and no other peak.

**Picks kept by a false-discovery rate.** With `decoy_share` above 0 the job also searches a phase-randomised copy of
a share of its micrographs (every micrograph whose movie number is a multiple of $1 / s$, at least one): the copy keeps
the micrograph's Fourier amplitudes, so the whitening and every stage of the search see the same noise level, and
holds no particle. Only the area the micrograph's own search covers is randomised (a padded border stays as it is),
and the copy is searched over that area. The phases are those of white noise, so every Fourier amplitude is kept
exactly. Its candidates are decoys, kept in the job's `decoys` table with every value a pick carries and never
extracted. With $T(t)$ the job's candidates with SNR $\geq t$, $D(t)$ the decoys with SNR $\geq t$ and $\pi$ the
pixels searched on the micrographs over the pixels searched on their decoy copies (about $1 / s$), the estimated
false-discovery rate of the picks above $t$ is

$$\widehat{\mathrm{FDR}}(t) = \pi\, D(t) / T(t)$$

With `threshold_by` fdr the job keeps the largest set of candidates for which the conservative bound $\pi\, (D(t) + 1) /
T(t)$ stays at or below `fdr`. No cut holds unless at least $\pi\, (D + 1) / \mathrm{fdr}$ candidates lie at or above
it, $D$ the decoys there: $\pi / \mathrm{fdr}$ when there are none. The candidates are ranked by SNR, not by $z$; the
$z$ gates of the search stay as they are, so only candidates stored by the search (`min_z`) can be kept. The job's
limits (`rules`, the P(ice) limit at the source micrograph's position) apply to the decoys as to the picks; a rule on a
value the decoys lack is refused rather than applied to the picks alone. While the job runs, every micrograph is kept by
$z$, and the cut is applied when it ends (or when a stopped job is finalized). When another job takes the picks as they
are made (an Extract following the job, a Live session), the job keeps them by $z$ at its end, says so, and the cut can
be applied on the finished job. A job keeping by $z$ with decoys reports the FDR of its $z$ picks the same way. What the
decoys cannot model is structure (ice contamination, carbon edges, other molecules the template matches) that phase
randomisation removes: false picks on it count as particles, so the estimate is the rate on unstructured noise and a
lower bound of the false share. With particles planted in phase-randomised micrographs the estimate follows the true
share of false picks; on the real micrographs of a small protein the picks at 5 % held many more false picks than
estimated. Keeping by $z$ is therefore the default and the FDR an option; a decoy with structure (the mirrored-hand
template, or another fold of similar size, searched on the same micrographs) would measure the structured part and is
not implemented.

## A worked example

Figure 1 is a search on a simulated micrograph of 672 × 672 Å at 1.75 Å per pixel: twelve copies of adenylate kinase
(a 214-residue protein; its Cα atoms from PDB 1AKE as a density map), each at an orientation of the search grid, imaged
at 300 kV and 1.0 µm defocus with white noise 12.5 times the particles' signal variance per pixel. The search tries
8,580 orientations (12° out of plane, 12° in plane) at one defocus plane. With 112,896 searchable pixels the threshold
for one expected false pixel is $z^*$ = 5.99. On a copy of the micrograph with random phases, which has the same power
spectrum but no particles, the number of pixels above each $z$ follows the prediction for independent trials closely,
slightly below it, and one pixel reaches 6.01. On the micrograph twelve pixels lie above the threshold, one at each
particle, at $z$ 7.3 to 8.4; there are no false picks. The micrograph, its copy and the search are computed by
scripts/wiki_figures/movies.py (figure templatematch-z).

{{figure templatematch-z "Left: the $z$ of the best orientation at every pixel of a simulated micrograph with twelve copies of adenylate kinase (circles: their true positions), each pixel shown as the maximum of its 5 × 5 neighbourhood. Right: the number of pixels whose $z$ reaches each value, on the micrograph and on a phase-randomised copy of it, against the prediction for the best of $N_T$ independent normal trials per pixel; the dotted line is the threshold $z^*$, ticks mark the particles' $z$. Computed with `celeris.tm2d.search_full` and `celeris.tm2d.threshold_for`."}}

## The algorithm

**Exhaustive** (`mode` exhaustive): every orientation of the asymmetric unit (directions `angle_step` apart, reduced
to one asymmetric unit of `sym`, times in-plane angles every `psi_step`) and every defocus plane against the whole
micrograph. Each template is zero-padded to the micrograph and correlated by FFT, in batches reduced in one pass into
the running maximum, sum and sum of squares per pixel. This is the reference statistic; it takes minutes per
micrograph for beta-galactosidase and many hours for images of cell lamellae (12.3 h for one lamella image of
EMPIAR-11544, 20,592,000 trials, on one RTX 5090 used by no other compute process;
[data](https://github.com/dzyla/celeris/blob/main/records/data/tm2d-exhaustive-whole-image-044.json)).

**Fast** (`mode` fast, the default): a cascade in which each stage costs less per candidate than the last did per
pixel.

1. **Sieve** at `sieve_res_a` (8 Å) over the whole micrograph, at an angular step from the particle's size (half a step
   moves its edge by 0.75 times the sieve's resolution: 4° for the 60S ribosome, 6.5° for beta-galactosidase), keeping
   per pixel the best orientation and the best one at least `sieve_second_deg` (20°) from it. Sites are maxima in
   position *and* orientation: a pixel is suppressed only by a better one within 0.2 diameters at an orientation
   within `site_alpha_deg` (15°), so particles overlapping in projection keep their own sites.
2. **The sieve's low-rank basis** (part of step 1; `sieve_energy` 0.98). The sieve's templates go through a basis. In
   the coordinates $y_j$ of their band-limited spectra, the eigenvectors $e_k$ of $G = \sum_j y_j y_j^T$ with the
   largest eigenvalues $\lambda_k$ hold a share $f = \sum_{k \leq K} \lambda_k / \sum_k \lambda_k$ of the templates'
   energy (the 60S ribosome at 8 Å: 232,380 orientations; $K$ = 1,366 to 1,776 for $f$ = 0.98 on the 30 lamella images
of EMPIAR-11544, median 1,547). Each template is
   $t_j \approx \sum_k a_{jk} u_k$, so its correlation map is $c_j(p) \approx \sum_k a_{jk} U_k(p)$, with $U_k$ the
   correlation of basis image $u_k$ with the micrograph: $K$ FFTs instead of one per template, then a matrix product
   that keeps only each pixel's running maximum. The mean and variance over the templates follow from the coefficients,
   $\sum_j c_j(p) = \bar{a} \cdot U(p)$ and $\sum_j c_j(p)^2 = \sum_k \lambda_k U_k(p)^2$ (exact for the approximate
   scores; the discarded share of the energy is not modelled). The basis keeps $f$ of the templates' *summed* energy; a
   single template can lose more or less than that. The sieve uses these approximate scores only to propose sites, with
   its site threshold scaled by $\sqrt{f}$, and every site is scored again with the exact templates. On the 30 lamella
   images of EMPIAR-11544 the cascade with the basis made 10,773 picks and with the exact sieve 10,790, of which 10,699
   were common (99.2 % of the exact sieve's picks); they recovered 0.9233 and 0.9238 of the 10,082 deposited peaks
   ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tm2d-phase3-044.md)).
3. **Screen** at the sieve's resolution: both orientations of each site are perturbed by half a step within 2
   pixels, and sites with $z \geq$ `screen_z` (5) go on.
4. **Middle stage** at `mid_res_a` (6 Å): a local search a quarter step about the best (`mid_levels`), over the depth
   planes of that resolution (3 planes for ±1,200 Å), $z$ from 4,096 random orientations at that pixel; sites with
   $z \geq$ `mid_z` (6.25) go on, at most `max_sites` (5,000) per micrograph.
5. **Refinement** at `res_a`: every plane at the best orientation, perturbations within one grid step, every plane
   again, half a step; sub-pixel position and defocus by parabolas (the role of cisTEM's `refine_template`).
6. **Statistics**: the exhaustive search's $\mu$ and $\sigma$ at each final pixel, from `stats_orientations` (40,000)
   random orientations of the full grid times every plane, and the grid's best value there, not the refined one (a
   maximum over a continuum of orientations is higher for noise too). That best trial is then correlated once more
   with its template made as the exhaustive mode makes it (`unwrapped_score`): the stages work with templates cut to
   the template box, in which the signal the CTF spreads beyond the box is lost, while the exhaustive mode applies the
   CTF on the micrograph's grid. With `unwrapped_score` the sampled trials of $\mu$ and $\sigma$ are made the same
   way, in a box that holds the CTF's spread: with templates cut to the box, every trial at a particle reads lower and
   $z$ falls below the exhaustive search's at the same place. On image 113 of EMPIAR-11544, searched whole by both
   modes, $z$ of the cascade minus the exhaustive $z$ at the 242 matched detections had a median of +0.001 (5th to 95th
   percentile -0.049 to +0.056; [data](https://github.com/dzyla/celeris/blob/main/records/data/tm2d-exhaustive-whole-image-044.json)).
   $z$ is then compared with the full search's threshold. When one of the sampled trials scores higher than the grid
   trial at the refined orientation (by more than 0.05 in $z$), the score is that trial's, and the pick is reported
   at its orientation, defocus plane and pixel.
7. **Near misses** (`near_misses`, off by default), only on a micrograph whose gates are scaled (below): a candidate
   up to 2 below the threshold is searched again exhaustively, every orientation of the full grid times every plane at the 3 x 3 pixels about it, and
   takes that score where it is higher. The refinement of a small or featureless particle can end in another
   orientation and a pixel away; this step takes the exhaustive search's trials (its orientations, planes and pixels),
   scored in the cascade's box. The candidates are searched
   nearest the threshold first, in blocks: the first 128, then up to 512, 2048 and so on in all. After each block,
   every candidate not yet searched counts the share of the gains found so far (exhaustive minus cascade score) that
   are at least its distance below the threshold; the step ends when that sum is below one half. The time of the step
   grows with the number of orientations and planes of the full grid: for a symmetric particle searched at fine
   resolution it can take most of the search time for little gain. The step is therefore off by default; switch it
   on when small or featureless particles are missed.

The gates of stages 2 to 4 (`site_z`, `screen_z`, `mid_z`) were set on a 342 Å particle. With `stage_cuts` scaled each
is multiplied by the score a particle at this search's threshold is expected to show at that stage, over 0.9 times the
same for that particle, and never raised. The default, auto, scales the gates for particles up to about 100 Å across
(the `diameter_a` given, else twice the largest distance of the template's mask from its own centroid, to within a voxel
or two); for larger ones and for a template whose mask is empty it decides per micrograph (below); a job decides once, when it first
runs, and keeps that rule when it is resumed (`SCALED_MAX_DIAMETER_A`). On EMPIAR-10644 beta-galactosidase (205 Å, 40
micrographs at 3.5 Å) scaled gates were lower by about 13 %, so that the cascade carried 5 to 13 times as many sites through
its stages: 4.3 times the search time (94.6 s against 22.1 s) for 2,949 against 2,937 of 3,029 particles refined
independently (+0.4 %); on the EMPIAR-11544 lamellae (60S ribosome, images 105 and 138) both gave the same recall (0.931
of the deposited peaks, 0.967 of those the job's own statistic detects at them) in the same time
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/templatematch-measurements.md)). The expected
score follows from the template: at the particle's pixel the matching template correlates $S$, another orientation's $S
\rho$ plus noise, so $z = S (1 - \bar{\rho}) / \sqrt{1 + S^2 \sigma_\rho^2}$, with $\bar{\rho}$ and $\sigma_\rho$ the
mean and spread of the correlation between projections in the stage's band and $S$ the stage's share of the full band's.
Projections of a large particle are unlike each other at 8 Å; those of a small particle are alike, so fixed gates set on
a large particle drop small particles the full search detects. A threshold set below the automatic one keeps the fixed
gates: scaled to it, they fell to their floor and the cascade stored near-duplicates of one particle. For a particle
larger than 100 Å, auto scales the gates on each micrograph where the expected score at the sieve is below the
reference times `EXPECT_SCALED_SHARE` (0.75) and keeps all three gates fixed elsewhere (the rule reads the sieve alone,
so a micrograph above that share keeps the fixed middle gate too). Featureless particles such as apoferritin read
well below the reference and the ribosomes above it. Scaled gates pass more candidates through the cascade and take
more time. `stage_cuts` scaled sets the scaled gates for a particle of any size.

**Choosing the search.** The default is the cascade above with `stage_cuts` auto and without the near-miss step
(`near_misses` off). The preset **Fast search** (`stage_cuts` size, `near_misses` off) keeps the gates fixed for
particles larger than 100 Å; the preset **Full search (exhaustive)** runs the exhaustive mode. For the ribosomes the
gates stay fixed under every rule, so the default and **Fast search** are one search. The fast search loses featureless
particles because their score at the 8 Å sieve and the 6 Å middle stage lies below the fixed gates; lowering the gates
to keep them passes many more places through the sieve and the screen, and the statistics on those places take most
of the time. On three micrographs per entry of seven public entries, run with a development build whose
default search included the near-miss step ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tm2d-size-limit.md), part B), the
default search found 0.986 of the deposited 80S ribosomes (EMPIAR-10028), 0.816 of the T20S proteasomes (EMPIAR-10025)
and 0.708 of the apoferritin particles (EMPIAR-10216), against 0.368 with the fixed gates; the exhaustive statistic at
the deposited positions detected 0.850 and 0.870 of the last two. Particles of 296 kDa were found at about a tenth, and
those of 245 kDa and below at most 1.3 % in every search, the exhaustive one included: at these sizes the particles lie
below what a full search detects at this threshold, and no setting of the cascade recovers them.

**Final picks** (both modes). Picks closer than `min_dist_frac` times the diameter keep only the best when their
orientations are within 15°; within half that distance only the best, unless their centres (image position and depth)
are more than `depth_sep_frac` times the diameter apart in 3D (two particles above each other in a thick sample).
The duplicate rule of the jobs that use the particles (Reconstruct, refinements, classifications, ParticleSets) applies
the same 3D separation: of two template-matched particles closer than half the minimum distance in the image, both stay
only when their centres with their depths are `depth_sep_frac` times the diameter apart or more. Of two picks closer
than `ghost_xy_a` (5 Å) in the image with poses within `ghost_deg` (30°), up to the template's symmetry, the weaker is
dropped whatever their depths: the same particle found again at a depth alias. Of two picks closer than `ghost_any_xy_a`
(1 Å), whatever their poses, the weaker is dropped too: a nearly symmetric particle searched without its symmetry has
aliases at the rotation of the symmetry it nearly has (tests/test_tm2d_ghosts.py checks both rules and the pose
comparison up to the symmetry). Searched without its symmetry, a particle keeps aliases that the pose rule cannot
recognise, so give the template's symmetry in `sym` when it has one. On the 30 lamella images (EMPIAR-11544, 10,751
picks) the rules dropped no pick, because the close pairs there are ribosomes above each other at unrelated poses
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/templatematch-measurements.md)). Candidates down
to `min_z` are stored, so the threshold can move later. In exhaustive mode they are every candidate; in fast mode they
are the sites that passed the screen and the middle stage, so below the automatic threshold the list is incomplete (on
30 phase-randomised lamella images the counts below $z \approx 7.0$ were incomplete at a threshold of 7.724, measured
by scripts/tm2d_audit.py; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tm2d-audit.md)). A threshold lowered afterwards
keeps what is stored and cannot bring back a site the middle stage dropped: for a much lower threshold, lower `mid_z`
and `screen_z` and search again.

**Baited reconstruction** (`omit_sphere`; Lucas et al. 2023): a sphere of the template is set to zero (at every symmetry
copy) before the search; the picks are reconstructed at their poses and the density in the sphere is compared with the
full map's. Density that comes back came from the micrographs, not from the template. Zhang et al. (2026) used this
route for a 41 kDa kinase complex (EMPIAR-10252): reconstructed directly at the template-matching poses of about 8,000
stringently selected picks, it recovered ATP and a deleted helical turn left out of the template. On 268 micrographs of
EMPIAR-10644 (beta-galactosidase, 281 movies, one RTX 5090), with 12 residues of each copy and the ligand absent from
the template, the workflow from the TemplateMatch poses reached a map-model FSC 0.5 of 2.227 Å in 1,186.2 s of summed
job wall time from the movies, and the workflow of blob picking, 2D classification and an initial model 2.288 Å in
1,008.2 s; the ratios of the mean Q-score of the omitted residues and of the ligand to that of the whole protein were
0.999 and 1.013, against 0.999 and 1.018 in the map made without a template. TemplateMatch took 162 s (164 s with the
preparation of its template) against 119 s for the steps it replaces (one run per workflow;
[protocol](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tm2d-vs-classical.md)). Weak second picks
close to a strong particle at another pose carry the template into the map: on synthetic micrographs, the default score
(`unwrapped_score`) let such picks through beside the particles found, and a region absent from the template regained
part of the plain map's density in the omit composite (with the box-cut score it did not), so check close pairs of picks
before reading density in an omitted region.

## During data collection

In a [[live]] session the Pick stage can run TemplateMatch continuously on either route. It searches each
micrograph that passes the micrograph gate, saves its candidates and poses, and waits for more micrographs.
[[extract]] can read the picks as soon as each micrograph is complete. Pausing suspends new work. Resuming keeps
the completed micrographs, and at the end of collection the picker finishes the remaining input.

A threshold change updates the kept picks on the same job from stored candidates. Subsequent micrographs use
the changed threshold. Choose *Apply to all and re-extract* if the particles already extracted should also reflect
the change. The Pick card shows the latest pick overlay and the counts as the search progresses.

Choose *Template poses* to use the matching poses directly in [[reconstruct]]. The first continuous refinement
starts from the best reconstruction's map and poses. Density in the search template is expected at these poses.
The card warns of template bias and the session continues. Use the baited reconstruction above to test a feature.

## In the code

The continuous search checks the current micrograph gate and skips completed micrographs on each pass.

{{code celeris.tm2d._search_batches}}

The false-positive threshold:

{{code celeris.tm2d_search.threshold_for}}

Whitening the micrograph: the radial power spectrum (half weight on the $k_x = 0$ column, which holds each frequency
and its mate), its smoothing and the curve the templates reuse.

{{code celeris.tm2d_search.whiten}}

Making the templates: projection, CTF times whitening times band filter, zero mean and unit norm in real space.

{{code celeris.tm2d_search.Templates.make}}

The exhaustive search: the template's FFT on the padded grid, the correlation, the per-pixel reduction and $z$ at the
end.

{{code celeris.tm2d_search.search_full}}

The low-rank sieve: the basis, and the basis maps with the fused maximum and the statistics from the coefficients.

{{code celeris.tm2d_search.svd_basis}}

{{code celeris.tm2d_search.search_svd}}

The sieve's angular step from the particle's size:

{{code celeris.tm2d_search.cascade_step_for}}

The final de-duplication with depth:

{{code celeris.tm2d_search.final_picks}}

The statistics of each pick and their combined score:

{{code celeris.tm2d_search.log_p_max}}

{{code celeris.tm2d_search.match_statistics}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `template`, `template_class`, `template_file` | 0, 0, empty | The map: a job's map before masking (a class of a HeteroRefine / Class3D job; 0: the largest), or an .mrc file, such as an EMDB entry. It must match the data's hand and pixel size closely: align a deposited map onto your own first ([[volumetools]]). |
| `sym` | C1 | The template's point group: only its asymmetric unit is searched (D2: a quarter of the orientations). |
| `diameter_a` | 0 | The particle's longest dimension (Å): spacing of picks, sieve step, Extract's box. 0: from the template's solvent mask. |
| `res_a` | 3.5 | Resolution of the search (Å); the micrographs are binned to `res_a` / 2. Higher resolution: more specific, slower, more sensitive to defocus and pose errors. |
| `angle_step`, `psi_step` | 2.5, 1.5 | The orientation grid (degrees): its size sets $N_T$ and with it the threshold. |
| `defocus_range_a`, `defocus_step_a` | 1,200, 200 | Defocus planes from -range to +range about the micrograph's fit (Å). Thick samples need the range. |
| `mode` | fast | fast (the cascade), exhaustive (the reference, very slow), sieve (the sieve, then a search at its candidate sites). |
| `threshold`, `false_positives` | 0, 1 | 0: per micrograph, the $z$ at which `false_positives` noise peaks are expected. |
| `threshold_by`, `fdr`, `decoy_share` | z, 0.05, 0 | How picks are kept: by the $z$ threshold (z), or by SNR at the false-discovery rate `fdr` against the decoys of a `decoy_share` of the micrographs (fdr, above; a rate on noise only). A decoy search takes as long as the micrograph's own, so 0.25 adds about a quarter to the search time; 0: no decoys. |
| `min_z` | 5 | Candidates stored down to this $z$ (the threshold slider's lower end; in fast mode incomplete below the automatic threshold, see Final picks). |
| `bfactor` | -1 | B-factor applied to the template (Å²); -1 measures it on each micrograph's power spectrum, 0 uses the template as it is. |
| `template_box_a` | 0 | Template box (Å); 0: the diameter plus a quarter of the CTF delocalisation at 1.2 µm. |
| `min_dist_frac`, `depth_sep_frac` | 0.4, 0.6 | Spacing of picks (times the diameter), and when two close picks at different depths both stay. |
| `ghost_xy_a`, `ghost_deg`, `ghost_any_xy_a` | 5, 30, 1 | The two alias rules above: picks closer than `ghost_xy_a` (Å) with poses within `ghost_deg`, and picks closer than `ghost_any_xy_a` whatever their poses. `ghost_xy_a` or `ghost_any_xy_a` 0: that rule off; `ghost_deg` 0: no pose condition, so every pair closer than `ghost_xy_a` is suppressed by position alone. |
| `sieve_res_a`, `sieve_step`, `sieve_second_deg` | 8, 0, 20 | fast: the sieve's resolution (Å), its angular step (0: from the size, at most 6.5°) and the distance of the second orientation kept per pixel. The step sets the recall: a coarser step finds fewer of the exhaustive search's detections. |
| `sieve_energy` | 0.98 | fast: the share of the sieve templates' energy its basis keeps; 0 (or no GPU with Triton): every template correlated by FFT. |
| `stage_cuts` | auto | fast: auto = scaled for particles up to 100 Å across (`diameter_a`, else the template's span); above that or when the size is unknown, scaled on micrographs where the expected score at the sieve is below 0.75 times the reference (`EXPECT_SCALED_SHARE`) and fixed on the others; size = scaled up to 100 Å across, fixed above on every micrograph (the preset **Fast search**); `site_z`, `screen_z` and `mid_z` as given (fixed), or scaled to the search: each times $z / z_{ref}$, never above the setting nor below 3. $z$ is the score a particle at this search's threshold is expected to show at the stage's resolution, from the template alone: the share of its whitened, CTF-modulated power in the stage's band, and how alike its projections are there (their correlation enters every trial's mean); $z_{ref}$ = 5.6 (8 Å) and 6.2 (6 Å) is 0.9 times the same for the 60S ribosome on the lamella images the gates were tuned on (6.25 and 6.86). A small or featureless particle lowers the gates; a threshold below the automatic one keeps the fixed gates. |
| `site_z`, `site_alpha_deg`, `second_z` | 4.5, 15, 0 | fast: the sites the sieve passes on, their suppression angle, and where the second orientation is followed (0: at every site). |
| `screen_z` | 5 | fast: the screen's gate. |
| `mid_res_a`, `mid_z`, `mid_levels`, `mid_planes` | 6, 6.25, 0.25:1, 0 | fast: the middle stage's resolution, gate, local search ("fraction of the sieve step : steps either side") and depth planes (0: from its resolution). |
| `depth_planes` | 1 | fast and sieve: defocus planes of the sieve (sieve mode: and of its site searches); 0: from the resolution, for thick samples. |
| `near_misses` | off | fast: on a micrograph with scaled gates, candidates up to 2 below the threshold are searched again with every orientation and plane at their 3 x 3 pixels (step 7). On: more small or featureless particles, at a cost that can reach many times the search time for symmetric particles searched at fine resolution. |
| `unwrapped_score` | on | fast and sieve: the final score is the best grid trial's correlation with its template made as the exhaustive mode makes it (the projection times the CTF in a box that holds the CTF's spread), not cut to the template box, and the mean and spread of the score come from trials made the same way. Off: the box-cut correlation and statistics. |
| `sieve_score` | grid | sieve: a site's score is the exhaustive statistic there, as the cascade's last stage (grid); refined: the refined maximum over the site search's mean and standard deviation (above the threshold's false-pick rate when the pre-screen is off). |
| `stats_orientations` | 40,000 | fast: orientations sampled for each final pixel's mean and standard deviation (0: all). |
| `max_sites` | 5,000 | fast and sieve: at most this many sites per micrograph (fast: after the middle stage). |
| `sieve_z`, `site_radius`, `prescreen_z`, `site_search`, `local_z` | 4.5, 2, 6, full, 4 | sieve mode only: the sieve peaks taken as sites, the pixels searched around each, a coarse pre-screen on a grid of twice the steps (0: off), and at each site every orientation of the grid (full) or a coarse grid and a local refinement (local) for sites whose coarse $z$ reaches `local_z`. The default fast mode does not use them. |
| `dark` | on | Particles darker than the background (cryo-EM); off for negative stain. |
| `membrane` and its settings | off | edge / face / both: search only near traced membranes, with the template's axis along the membrane normal (`membrane_offset_a` 100, `membrane_band_a` 40, `membrane_cone_deg` 15, `membrane_face_r` 0.5, `membrane_bilayer_a` 37). Far fewer trials, so a lower threshold. |
| `rules` | none | Ranges on each pick's values that a pick must be inside besides the threshold; changed later on the page. |
| `omit_sphere` | none | (x, y, z, radius) Å from the map centre: baited reconstruction. |
| `save_zmaps` | off | Write each micrograph's $z$-map (the exhaustive search's, or the sieve's) for comparison with another program. |
| `curate` | 0 | A Curate job: only the micrographs it accepts are searched. |
| `figures`, `gpus` | sample, auto | Control figures; GPUs (micrographs shared among them). |

## Reading the results

- **The z histogram** (summary figure): kept picks above the dashed threshold, candidates below it. Real particles
  stand well above it (beta-galactosidase, EMPIAR-10204, threshold 7.43: median $z$ 11.5 of the kept picks at a
  curated particle, 10.7 of the others;
  [data](https://github.com/dzyla/celeris/blob/main/records/data/tm2d-betagal-current.json)); a pile-up just above the
  threshold suggests a threshold too low or a template that matches something systematic.
- **The survival curve** of every pixel's $z$ against the threshold, as in Figure 1: for noise it falls like a
  Gaussian tail; a slow fall means structure the template matches everywhere.
- **Orientations**: the template orientations of the kept picks as an angular distribution, the map every 3D job
  draws (bins of equal solid angle, coloured by the picks per bin relative to a uniform distribution; see
  [[rebalanceviews]] for the bins). The summary figure shows all kept picks of the job, and the job page shows the
  picks of the open micrograph, as the threshold and rules on the page keep them, beside those of the whole job as
  the job keeps them (an applied threshold updates them; the summary figure itself stays as the run drew it). With
  a point group the search covers one asymmetric unit, so the picks lie in that part of the map. A strongly uneven
  map on a sample without preferred orientation suggests picks that follow a feature of the template, not particles.
  The colour map, scale and bin size can be chosen, and the map saved as PNG, SVG or PDF.
- **Depth histogram and the 3D view**: picks at plausible heights in a plane are particles in one ice layer; the
  spread gives the ice the particles fill (with the defocus error of each pick, a median of 58 Å on injected particles;
  see Depth above).
- **Poses** (beta-galactosidase, EMPIAR-10204, 24 micrographs): with a template made from a map of the same data the
  poses differed from those of the RELION refinement by 0.60° (median). With the independent template EMD-7770 they
  differed by 1.18°, or 0.69° after a single rotation of 1.05° between the aligned template's frame and the
  refinement's was removed ([data](https://github.com/dzyla/celeris/blob/main/records/data/tm2d-betagal-current.json)). Picks on phase-randomised micrographs reach a
  masked FSC of 0.143 at 3.70 Å with the same template, so the FSC above about 3.6 Å is no evidence against template
  bias ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tm2d-audit.md)).
- **Recall and speed**: beta-galactosidase (crowded) 93 % of the 4,452 curated RELION particles found with a template
  from the same data, 1.3 s per micrograph on an RTX PRO 4000 Blackwell; 92 % with EMD-7770, 1.5 s
  ([data](https://github.com/dzyla/celeris/blob/main/records/data/tm2d-betagal-current.json)). Yeast lamellae
  (EMPIAR-11544, 30 images, the deposited 60S template; the cascade's gates were set on three of them): 92.4 % of the
  10,082 peaks of the deposited cisTEM maximum-intensity projections ($z$ of at least 7.85, matched one to one within
  20 Å), 92.2 % on the 27 images not used to set the gates, in 16.1 s per image on one RTX 5090 (median of the 30
  images; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tm2d-audit-044.md),
  [data](https://github.com/dzyla/celeris/blob/main/records/data/tm2d-audit-044-gate58.json)). On image 113, searched whole by both modes, the cascade
  matched 242 of the exhaustive search's 247 detections in 15.5 s against 12.3 h
  ([data](https://github.com/dzyla/celeris/blob/main/records/data/tm2d-exhaustive-whole-image-044.json)). In a
  separate run on the beta-galactosidase micrographs (EMD-7770 low-passed to 6 Å with a 20 Å sphere left out, 7,201
  picks) the omitted density came back at 0.947 of the rest
  ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/benchmark-e2e.md)).
- **The false-discovery rate** (with decoys): the summary and the page give the decoy micrographs and candidates, the
  SNR cut, the decoys above it and the estimated FDR of the picks against the decoys (noise only, see above), and the
  picks at FDR 0.5 to 50 %; the page's slider moves the rate on the same job, with Undo. On the 30 lamella images
  (EMPIAR-11544, 7 decoy images) FDR 5 % kept 13,549 picks against 10,751 for the $z$ threshold, and found 0.954 of the
  deposited peaks against 0.924 (about 300 of its 2,798 additional picks are deposited peaks); either way 0.968 of the
  deposited peaks that the job's own statistic, evaluated at those peaks, detects. Beta-galactosidase (48 micrographs, a map
  of the same data as template, D2): 15,396 against 13,720 picks, precision 0.546 against 0.607, and the TM-pose reconstructions 2.96 and 2.84 Å; a second run
  of the same comparison (15,311 against 13,719 picks) found 0.837 against 0.829 of the refined particles, with a pose
  error of 0.50° in both, and reconstructions of 2.89 and 2.90 Å. The $z$ picks of a job with decoys get their own
  estimate. On a small-protein data set (2,439 micrographs) the $z$ threshold near its default kept 628 picks with an
  estimated FDR of 28 %, FDR 5 % kept 9,615
  ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/templatematch-measurements.md)); there the
  picks at 5 % held many more false picks than estimated (above): read the rate as one against noise.
- **map.mrc**: the template map, solvent-masked at its own pixel size; a Refine3D on the job's poses starts from it.
  A deposited map whose box is not a cube (EMD-21920, 188 × 188 × 166 voxels) is first padded with its edge value to a
  cube of its largest side, and the job says so in its log and summary.

## Pitfalls

- **Template bias.** A template finds what it is, and a map made from its picks looks like the template. The baited
  check is the control: a region left out of the template that comes back in the reconstruction is in the data.
- **Hand and pixel size.** A template of the wrong hand, or with a pixel size off by a percent or two, matches far
  worse at 3.5 Å. Align a deposited map onto a map of your data, and check the hand, before searching.
- **Small particles.** The SNR of a match grows with the particle's mass, so small particles reach the threshold less
  often, and peaks beside particles then compete with them: use `rules` on the SNR or the search mean.
- **Thick samples.** Particles far from the micrograph's defocus are judged at the wrong defocus by a one-plane sieve:
  set `depth_planes` 0 for lamellae and thick ice.
- **A threshold changed by hand** loses the false-positive meaning: use `false_positives` to move it in units of
  expected false picks per micrograph.

## References

{{refs rickgauer2017 lucas2021 grant2018 lucas2023 zhang2025 zhang2026 mcmullan2015}}
