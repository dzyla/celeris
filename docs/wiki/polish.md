# Polish: per-particle motion and frame weighting

## In plain words

At the very beginning, the movies were corrected for the movement of the sample as a whole. But each particle also
moves a little in its own way, by about the size of an atom. That is enough to blur the finest detail.

Now that there is a good map, the program can go back to the original movies and follow each particle from frame to
frame. It undoes each particle's own movement, and it finds out which frames still hold fine detail and which were
spoiled by movement or by damage from the beam. The result is a new, sharper picture of every particle. **Polishing**
comes late, after a refinement to about 4.5 Å or better, and it needs the original movies, so do not delete them too
early.

## The problem

Motion correction ([[motionctf]]) aligns whole frames and patches of them: it removes the drift of the stage and the
smooth part of the beam-induced motion, but a particle can still move by an ångström or so relative to that field
during the exposure. Summed without correction, that motion blurs the particle like a B-factor. Nor are all frames
worth the same: the first frames are blurred by the fastest motion, the last ones by radiation damage, which destroys
high-resolution detail first, yet a plain sum gives each frame the same weight at every frequency. **Particle
polishing** goes back to the movies after a 3D refinement. For every particle it fits a smooth track of its motion
against its own half map, moves the frames back along that track, and sums them with per-frame, per-frequency weights
that favour the frames and frequencies with the most signal. The sums are new particle images for another refinement.
By default each particle's track is fitted on its own, with per-frame B-factor weighting (Scheres 2014); `motion`
bayesian uses the motion model of Bayesian polishing instead, with tracks correlated between neighbouring particles
(Zivanov et al. 2019).

## The idea in simple terms

A refined map tells what each particle should look like, so each frame of a movie can be compared with that
expectation. Two things are measured. First, where the particle is in each frame: a handful of noisy frames cannot
locate a particle on their own, but a smooth path through all of them can be fitted, much as a ship's course is
plotted from many uncertain position fixes. Second, how much of the expected signal each frame still holds at each
resolution: averaged over thousands of particles this is precise, and it shows the early frames' motion blur and the
late frames' loss of fine detail to radiation damage. The polished image is the sum of the realigned frames, each
weighted by how much signal it holds at each resolution.

The picture treats every particle on its own. The optional Bayesian model below lets neighbouring particles share
information about their motion.

## The model

Frame $f$ of particle $i$, cut at the particle's position in that raw frame (its refined centre minus the frame's
motion-correction shift there), is the CTF-modulated projection of its half map, attenuated by the frame's signal curve
and moved by the particle's residual motion $d_i(\tau_f)$ (Å):

$$X_{if}(k) = a_f(k)\, R_i(k)\, e^{-2\pi i\, k \cdot d_i(\tau_f)} + N_{if}(k)$$

with $R_i = c_i\, P_{A_i} V_{h(i)}$ the reference (CTF $c_i$ times the projection of half map $V_{h(i)}$ at the
particle's pose, [[projection]]), $N_{if}$ noise, and $\tau_f$ running from 0 to 1 over the frames. The track is a
quadratic in a basis with zero mean over the movie, so that the coefficients mean offset, drift and curvature:

$$d_i(\tau) = c_0 + c_1 (\tau - \frac{1}{2}) + c_2 \left( (\tau - \frac{1}{2})^2 - \frac{1}{12} \right)$$

each of $c_0, c_1, c_2$ a 2D vector with a Gaussian prior of width `sigma_c0_a` (1 Å), `sigma_c1_a` (2 Å) and
`sigma_c2_a` (4 Å). For Gaussian noise of power $\sigma_f^2(k)$ the log posterior of the track is, up to constants,

$$\log p(c \mid X) = \sum_f \sum_k \frac{a_f(k)}{\sigma_f^2(k)} \mathrm{Re}\left( X_{if}\, \bar{R}_i\, e^{2\pi i\, k \cdot d_i(\tau_f)} \right) - \sum_j \frac{|c_j|^2}{2 \sigma_j^2}$$

It is maximised per particle by Adam steps on the coefficients with the exact gradient: 50 steps at low resolution
(below max(10 Å, twice the resolution)), then 70 over the whole band, so that the low frequencies pull the track into
the right basin before the high ones refine it.

**The frame weights.** On `stats_movies` random movies a first pass measures, per frame and shell $s$, the signal
relative to the reference and the noise power:

$$\hat{a}_f(s) = \frac{\sum_i \sum_{|k| = s} \mathrm{Re}(X_{if} \bar{R}_i)}{\sum_i \sum_{|k| = s} |R_i|^2}$$

$$\sigma_f^2(s) = \frac{\sum_i \sum_{|k| = s} |X_{if}|^2}{n_p\, n_s}$$

with $n_p$ particles and $n_s$ Fourier coefficients in the shell (at the signal-to-noise ratio of one frame, the total
power is the noise power). The measured curves are fitted by a scale $s_f$ and a B-factor $B_f$ per frame and one
curve $c(s)$ common to all frames:

$$a_f(s) = c(s)\, s_f\, \exp(-B_f s^2 / 4)$$

$c(s)$ absorbs how the FSC-weighted reference differs from the data; without it, every frame's B-factor would bend to
follow that difference. The $B_f$ are relative (a B common to all frames moves into $c(s)$), so the best frame is put
at 0. The weight of frame $f$ is the matched filter $w_f(s) = a_f(s) / \sigma_f^2(s)$, rescaled at every frequency so
that the weighted sum has the noise power of a plain sum. The first pass cuts every frame at the motion-corrected
position of its micrograph, before any particle track is fitted, so residual particle motion lowers the late frames'
high-frequency signal and their $B_f$ come out larger than on aligned frames. RELION's `relion_motion_refine` measures
its B-factors after its own alignment, so the late frames' $B_f$ of the two programs can differ on the same movies.
The polished particle is

$$Y_i(k) = \sum_f w_f(|k|)\, X_{if}(k)\, e^{2\pi i\, k \cdot d_i(\tau_f)}$$

cut to the output box, corrected for CtfRefine optics if its particles carry them, and normalised by the background
outside the particle. Moving the frames back along the whole track, its mean included, puts the particle at the box
centre, so the recorded centre is the refined centre the frames were cut at, and the poses of the refinement apply to
the polished particles with zero shifts. The gain in signal-to-noise ratio over a plain sum, per shell, is

$$G(s) = \frac{\sum_f a_f^2 / \sigma_f^2}{(\sum_f a_f)^2 / \sum_f \sigma_f^2}$$

**Bayesian motion** (`motion` bayesian). The model of Zivanov et al. (2019): each particle $p$ of a micrograph gets a
displacement per frame,

$$d_p(f) = m_p + Q_p(f) - \frac{1}{n}\sum_{g} Q_p(g)$$

with $Q_p(f) = \sum_{g < f} v_p(g)$, a mean offset $m_p$ with the prior of `sigma_c0_a` and a velocity $v_p(g)$ per frame
interval. The velocities of the particles of one micrograph and one half set have a Gaussian-process prior,
$\mathrm{cov}(v_p(g), v_q(g)) = (\sigma_v D)^2\, e^{-r_{pq} / \sigma_d}$, with $r_{pq}$ the particles' distance (Å) and
$D$ the dose per frame (`bayes_sigma_vel`, `bayes_sigma_div`); a change of velocity between intervals has the prior
$|v(g+1) - v(g)|^2 / (2 (\sigma_a D)^2)$ (`bayes_sigma_acc`). Neighbouring particles therefore move alike, which helps
small particles whose own signal constrains their track weakly. The two half sets of a micrograph are separate
problems: a half's trajectories depend only on its own particles and its own half map. With `bayes_fit` the three
hyperparameters are cross-validated on the movies of `bayes_particles` particles (trajectories fitted on low shells
against the particle's own half map, scored on higher shells against the other half map), and the result is kept only
when it also predicts left-out frames (odd frames from a fit to the even ones) at least as well as the starting values.

## A worked example

On beta-galactosidase (EMPIAR-10204, box 340 Å), a refinement at 2.952 Å reached 2.848 Å after CtfRefine and 2.829 Å
after Polish, each followed by a Refine3D (interpolated FSC 0.143, [[fsc]]; mean map-model FSC over 4-2.95 Å against
PDB 6CVM in one mask 0.717, 0.750 and 0.763; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/untraced-044.md)). The per-frame B-factors have the usual shape: the first frame or two higher (fast initial motion), a
minimum early in the movie, then a steady rise from radiation damage, so that at high resolution the late frames get
almost no weight.

**Options measured and left off.** On the beta-galactosidase tutorial subset (EMPIAR-10204: 24 movies, 5,126 particles, Refine3D at 3.0 Å), each Polish
followed by a Refine3D from the same poses and scored against the deposited model PDB 6CVM: the default tracks gave a
mean map-model FSC of 0.7212 between 4 and 2.95 Å (2.979 Å), the Bayesian model 0.7231 (2.962 Å), at about twice the time; a
small gain on one data set, so tracks stay the default ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/polish-options.md)). A frame warp (a smooth displacement field per micrograph,
Tegunov et al. 2021) was neutral on beta-galactosidase and on T20S proteasome (EMPIAR-10025): 0.7388 against 0.7390
and 0.8546 against 0.8547 ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/polish-options.md)). **Per-frame defocus** (`defocus_frames`) models the specimen moving along the beam during
the exposure (Brilot et al. 2012; Naydenova et al. 2020): a surface over the micrograph whose defocus changes smoothly
over the movie, fitted per half set and kept only when left-out particles gain from it, with each frame's CTF corrected
to the particle's defocus before the sum. On apoferritin (EMPIAR-10216, 15,514 particles at 1.95 Å) it found a median
change of 99 Å over the movie on 73 of 190 half sets of micrographs, the two half sets' changes correlated 0.90, yet the
map after Refine3D was unchanged (map-model FSC against PDB 7A4M 0.7468 with, 0.7475 without); beta-galactosidase
(79,066 particles) behaved the same way ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/polish-options.md)). It is off by default.

## The algorithm

1. Refuse subtracted particles (the movies hold the whole particle), particles without movies, single-frame
   micrographs and, when `min_resolution_a` is set, a refinement worse than it. A refinement coarser than 4.5 Å is
   accepted with a warning (log and job page) that polishing gains have not been established on maps this coarse.
2. Plan the GPU memory: the half maps' padding (2 when it fits, else 1.75, 1.5, 1.25 or 1, gridding-corrected) and the
   batch size; all GPUs take the smallest padding any of them needs. Refuse the job when even padding 1 with one
   particle per batch does not fit.
3. Build both half maps, masked and FSC-weighted, cut at the band's top.
4. Pass 1, on `stats_movies` movies: decode the frames, cut every particle from every frame (an integer cut plus a
   sub-pixel phase ramp) at the micrographs' pixel size, crop each cut's spectrum to the working grid, and add the sums
   $\mathrm{Re}(X \bar{R})$, $|X|^2$ and $|R|^2$ per frame and shell.
5. Fit $c(s)$, $s_f$ and $B_f$; make the weights.
6. Pass 2, every movie: fit the tracks (or the Bayesian trajectories, or the warp field and residual tracks), move,
   weight and sum the frames, and write the polished stack, Fourier-cropped to the output box, with the table
   (`track_rms_a`, `track_mean_a`, the coefficients, the half set). With `defocus_frames`, the per-frame CTF correction
   comes before the sum.
7. Write `frame_weights.npz`, `polish.png`, the track examples and the summary.

## In the code

Cutting a particle from every frame: the integer box and the sub-pixel rest as a phase ramp.

{{code celeris.polish._cut}}

The track basis: constant, linear and curvature terms with zero mean over the frames.

{{code celeris.polish._basis}}

The gradient of the track's log posterior on the band's box. The phase ramp factors into a column ramp times a row
ramp, $e^{2\pi i (k_x d_x + k_y d_y)} = e^{2\pi i k_x d_x} e^{2\pi i k_y d_y}$, so each step needs a cosine and a sine per
row and per column instead of per frequency:

{{code celeris.polish._ramp_grad}}

The per-frame scale and relative B-factor, with the common curve $c(s)$:

{{code celeris.polish._frame_bfactors}}

The Bayesian model's maximum a posteriori trajectories (L-BFGS in the eigenbasis of the prior's kernel, low
frequencies first):

{{code celeris.bayesmotion.solve}}

The maximum a posteriori track on the band's box: Adam steps, 50 at low resolution and 70 over the whole band, with
the Gaussian prior's gradient added:

{{code celeris.polish._fit_tracks_box}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `max_res_a` | 0 | The finest frequency used for tracks and weights (Å); 0 = the refinement's resolution. |
| `sigma_c0_a` | 1 | Prior on the track's mean offset from the refined centre (Å). |
| `sigma_c1_a` | 2 | Prior on the linear drift over the whole movie (Å). |
| `sigma_c2_a` | 4 | Prior on the curvature coefficient (Å; about 0.17 times this at the first and last frames). Larger priors let tracks follow the noise. |
| `stats_movies` | 100 | Movies used to fit the frame weights, drawn at random. |
| `box_a` | 0 | The polished particles' box (Å); 0 = the extraction's. Polishing cuts the particles again, so it can widen a box too small for the CTF-delocalised signal. |
| `box_px` | 0 | The polished box in pixels after Fourier cropping (pixel size = box in Å / `box_px`); 0 = the extraction's pixel size. The run warns when the Nyquist frequency is within 1.2 times the refinement's resolution. |
| `refocus_box_a` | 0 | Experimental CTF refocusing: the compact box stored after each polished particle is multiplied by its CTF (Å); 0 = off unless the input extraction was refocused, −1 = off even then. |
| `min_resolution_a` | 0 | Refuse unless the refinement reaches this resolution (Å); 0 = no check. |
| `cache_gb` | 0 | Host memory (GB) to keep pass 1's cuts for pass 2; −1 = a third of the free memory. Off by default: reading those movies again was faster. |
| `batch` | 24 | Particles per GPU batch. |
| `dtype` | float16 | Precision of the polished stacks. |
| `particle_format` | project | Stack format: the project's setting, mrcs, int8 or int8-zstd. |
| `seed` | 0 | Random seed for the movies used for the weights. |
| `cls` | 0 | For a refinement with classes: the class (1-based) whose particles and half maps are used. |
| `motion` | tracks | tracks: a smooth track per particle; bayesian: the coupled per-frame model above. |
| `bayes_sigma_vel` | 0.5 | Bayesian velocity prior (Å per e⁻/Å² of dose); the search's start. |
| `bayes_sigma_div` | 5000 | Distance (Å) over which neighbours' velocities decorrelate. |
| `bayes_sigma_acc` | 2 | Bayesian acceleration prior (Å per e⁻/Å²); 0 = none. |
| `bayes_fit` | on | Cross-validate the three hyperparameters; off = use the values as given. |
| `bayes_particles` | 4000 | Particles whose movies the hyperparameter search uses. |
| `bayes_fit_fraction` | 0.5 | The share of the shift information in the shells the search fits on. |
| `bayes_refit_weights` | off | Measure the frame weights again along the trajectories (neutral on beta-galactosidase). |
| `warp` | off | A smooth displacement field per micrograph fitted to its particles, the tracks becoming residuals about it (neutral on two data sets, above). |
| `warp_max_grid` | 3 | The largest spatial grid tried (n × n nodes); 0 = no field. |
| `warp_knots` | 3 | The largest number of time knots tried over the movie. |
| `warp_sigma_a` | 2 | Prior on the field's spread over the micrograph (Å per node). |
| `warp_per_half` | on | One field per half set, each from its own particles. |
| `warp_folds` | 3 | Folds of left-out particles that decide the grid. |
| `warp_min_gain` | 0 | A finer grid is kept when left-out particles gain more than this (nats). |
| `warp_track_scale` | 1 | The residual tracks' priors as a multiple of the `sigma_c*` priors; 0 = the field alone. |
| `warp_range_a` | 6 | The largest displacement the correlation surfaces hold (Å). |
| `joint_rounds` | 0 | Experimental: rounds of a joint fit of small pose changes, track, defocus and field per micrograph and half set; needs `warp`. |
| `joint_sigma_rot_deg` | 0.5 | The joint fit's prior on a pose change (degrees). |
| `joint_sigma_df_a` | 100 | The joint fit's prior on a defocus change (Å). |
| `defocus_frames` | off | Per-frame defocus: off; plane (a surface per micrograph and half set changing over the movie); particle (also each particle's own change). Needs `warp` or `motion` bayesian. |
| `defocus_frames_degree` | 2 | The largest surface tried: 0 = the micrograph moves as a whole, 1 = a plane, 2 = a curved dome. |
| `defocus_frames_knots` | 3 | The largest number of time knots (2 = a change linear in time). |
| `defocus_frames_sigma_a` | 200 | Prior on the surface's coefficients (Å of defocus per knot). |
| `defocus_frames_sigma_particle_a` | 30 | Prior on a particle's own change (Å). |
| `defocus_frames_range_a` | 400 | The largest per-frame change the likelihood curves hold (Å). |
| `defocus_frames_min_gain` | 2 | A finer surface is kept when left-out particles gain more than this many nats per parameter it adds. |
| `gpus` | auto | The GPUs; with several, the movies are shared among them. |

## Reading the results

- `polish.png`: the relative B-factor and scale per frame, the weights per frame against resolution, the measured and
  modelled signal curves, the gain of the weighted sum by resolution (`snr_gain_by_res_a`) and the track sizes.
- `track_rms_a_median`: the typical motion left after motion correction, about each particle's mean position;
  `centre_moved_a_median`: how far the mean position moved from the refined centre. Tracks pinned at the prior's size
  everywhere mean too little signal per particle (a small particle, or a map that is not good enough).
- The test is a Refine3D on the polished particles. Compare polishing runs by the interpolated FSC or a mean FSC over a
  band near the resolution, not by the 0.143 number read by the shell rule.
- `defocus_frames.png` and the summary's `defocus_frames` (with `defocus_frames`): the change at each micrograph's centre
  over the movie for every half set with a kept surface, and the left-out gain; per particle, the columns
  `defocus_change_a` (last frame minus first, Å, positive = more underfocus at the end) and `defocus_frames_rms_a`.

## Pitfalls

- **A map that is not good enough.** Tracks and frame weights are fitted against the half maps, so they need
  high-resolution signal. A refinement continued on polished particles was better than the same refinement without
  polishing at 3.97 - 4.41 Å (mean map-model FSC near the resolution +0.033 to +0.062 on EMPIAR-12929 and EMPIAR-12034),
  and not at 6.8 - 8.9 Å (EMPIAR-12034 subsets, EMPIAR-10507, EMPIAR-11673; one map at 8.6 Å became worse in a fixed
  mask; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/polish-coarse-maps.md)). These gains were measured in the frequency band the tracks were fitted on. On frames of pure noise the track fit can pull each particle toward its half-set reference and reproduce that reference within the fitted band, so part of these gains may be reference bias. Polishing applies its result without a held-out test, and Polish sets no resolution limit by default
  (`min_resolution_a` 0). On a coarse map, improve the map first (classes, symmetry, CtfRefine), and after polishing
  compare the next refinement with the current one in the same mask; keep the polished particles only when it
  improves.
- **Imported particles or micrographs.** Polish needs the raw movies; particles imported from RELION or cryoSPARC, or
  micrographs imported as motion-corrected images, are refused (CtfRefine works on them).
- **Movies with different numbers of frames.** There is one weight per frame for all movies, so only the micrographs
  with the most common frame count are polished; the particles of the others are left out, and the log names them.
  Remaining mismatches stop the job.
- **Movies processed in a speed mode.** Motion & CTF's fast modes bin in real space (and the screening mode corrects
  whole-frame motion only), which keeps less high-resolution signal; Polish rebuilds the frames the same way, and the
  job warns. For the best map, run Motion & CTF again in the Default mode before Polish and the final refinement.
- **A box too small.** The CTF spreads high-resolution signal outside the particle by $\lambda \Delta f / d$ on each
  side; use `box_a` to cut a wider box from the movies.

## References

{{refs zivanov2019 scheres2014 tegunov2021 brilot2012 naydenova2020}}
