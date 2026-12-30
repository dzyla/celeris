# Class2D: maximum-likelihood 2D classification

## In plain words

After picking there are thousands of small pictures, each so noisy that a person can hardly see anything in it. Some show
the protein from the front, some from the side, and some show no protein at all. **2D classification** sorts them into
groups that look alike, turns the pictures in each group the same way round, and averages them.

There is a catch: to sort the pictures one needs to know what the groups look like, and to know that, the pictures must
be sorted first. The program starts with a poor guess and improves it in rounds. It compares every picture with every
guess at every angle, and averages again with what it learned. Each round makes the averages a little sharper, and
sharper averages make the next comparison more reliable. The result shows at a glance whether the data are good, and
lets you throw away what is not protein.

{{demo piles "A 2D classification in three steps: 80 simulated pictures of beta-galactosidase (PDB 5A1A), 40 from the front and 40 from the side, turned at random, with little noise. Computed in your browser. Steps 1 and 2 show the third round; step 3 begins with the first. Shifts and the defocus are left out."}}

Three steps:

1. **Find group and angle.** Turn the two guesses until one of them looks like the picture. This answers two questions at
   once: which group, and which way round.
2. **Turn back and add.** Each picture is turned back and added to its group. The noise cancels, and the protein adds up.
3. **Repeat.** The averages are the next guesses. At the very start they are only blurs. After one round the two
   views are still mixed, and from the second round on they are separate.

### In more depth: noise, angles and shares

With more noise one often cannot say for certain which group and angle are right. The program then does not decide. It
gives every class and angle a probability and shares the picture out in these parts.

{{demo class2d "How a 2D classification works inside: 300 simulated pictures (48 pixels of 4.5 Å) of beta-galactosidase (PDB 5A1A), a hundred each from the front, the side and the top, turned at random. Computed in your browser. Top: one picture is compared with every class at 72 angles, and the curves show how well each class explains it at each angle. Bottom: the new averages. The figure draws the picture turned back by its best angle only; in the averages it counts at every class and angle with its probability. Shifts and the defocus are left out, and the strength of the noise is known; Class2D handles all three."}}

Five things to try:

1. **Press "Watch one picture".** The classes turn, and each draws its curve. The highest point says which class the
   picture most probably belongs to and how it is turned. The sentence below gives the probability of each class, and the
   picture is shared out between them.
2. **Press "All pictures: one round".** The new averages fill up. Noise differs from picture to picture and cancels;
   the protein is the same and adds up. The averages are then the classes of the next round.
3. **Press "Run to the end" and compare the curves.** At first they are ragged and nearly alike, because the classes
   are only blurs. At the end there are clear peaks. Some views show two, half a turn apart, because the protein looks
   almost the same upside down.
4. **Choose two classes.** There are three views, so two of them have to share a class, and the average shows a
   mixture that does not exist. With three classes, 5 of 16 first guesses still ended like this here ("New first
   guess" tries another), and with four classes 4 of 16. This is why one asks for more classes than there are views.
5. **Choose "Too much" noise.** The highest point of the curves is now mostly an accident of the noise. The averages
   still look like something, but they no longer separate the views.

## The problem

A particle image is a noisy, CTF-modulated projection of one of a few different things (views of the molecule, ice,
aggregates, carbon edges), at an unknown in-plane angle and an unknown small offset from the box centre. The
signal-to-noise ratio of one image is far below 1, so two images cannot be aligned to each other reliably. An image can
be aligned to an *average* of many, if the averages already exist. **2D classification** solves both problems at once:
it finds $K$ class averages $A_1 \ldots A_K$ and, for every image, which class it belongs to, at which in-plane angle
$\psi$ and with which shift $t$, so that the images are explained best. The class averages show the views of the
molecule and the junk side by side, so the good particles can be chosen; the alignments are also what an ab initio
3D model starts from ([[initialmodel]]).

## The idea in simple terms

Imagine a thousand photographs of the same coin, each taken in the dark, rotated at random and blurred by heavy grain.
No single photograph shows the coin. Guess what the coin looks like (at first, the average of a few photographs),
then ask of every photograph how likely each rotation of the guess is to have produced it, and add the photograph to
a new average turned back by each rotation, weighted by that probability. The new average is sharper than the guess;
repeat, and the coin emerges. With several coins (several classes), each photograph is also shared among the guesses
by how well it fits each one.

This is **expectation-maximisation** (EM) on a **maximum-likelihood** model ([[likelihood]]; Sigworth 1998, Scheres et
al. 2005). The picture leaves out the CTF, the shifts and the fact that the noise power differs between frequencies;
the model below adds them.

## The model

Work in Fourier space ([[fourier]]). Image $i$ with spectrum $X_i(k)$ is class $j$ turned by $\psi$ and shifted by $t$,
times the image's CTF $c_i(k)$ ([[ctf]]), plus Gaussian noise:

$$X_i(k) = c_i(k)\, e^{-2\pi i\, k \cdot t}\, (R_\psi A_j)(k) + N_i(k), \qquad N_i(k) \sim \mathcal{N}(0, \sigma^2(k))$$

The noise variance $\sigma^2(k)$ is *coloured*: by default one value per Fourier pixel of the particle frame (one per
shell is the alternative), so that detector and extraction artefacts that sit at fixed pixels are weighted down. The
log-likelihood of a hypothesis $h = (j, \psi, t)$ is, up to a constant that does not depend on $h$,

$$\log p(X_i | h) = \sum_k w(k) \left[ 2\, \mathrm{Re}\left( \bar{X}_i\, c_i\, e^{-2\pi i k \cdot t} R_\psi A_j \right) - c_i^2\, |R_\psi A_j|^2 \right]$$

with $w(k) = 1 / \sigma^2(k)$ (half weight on the columns of the half spectrum that stand for their Friedel mates).
The first term is a noise-weighted cross-correlation $CC$, the second the power $d$ the class would put into this
image: $\log p = 2\,CC - d$. The posterior probability of each hypothesis is

$$\gamma_{ih} = \frac{\pi_j\, p(X_i | h)}{\sum_{h^{\prime}} \pi_{j^{\prime}}\, p(X_i | h^{\prime})}$$

with class priors $\pi_j$ (the class populations, or uniform). Given the posteriors, the classes that maximise the
expected log-likelihood, with a Gaussian prior on the class spectra (Scheres 2012), are Wiener-filtered averages
computed in the class frame (every image rotated and shifted back by each hypothesis):

$$A_j(k) = \frac{\sum_{i,h} \gamma_{ih}\, c_i\, X_i^{\prime}(k)}{\sum_{i,h} \gamma_{ih}\, c_i^2 + \sigma^2(k) / \tau_j^2(k)}$$

$\tau_j^2$ is the class's signal power per shell. Celeris measures it from the agreement of the class's two half sets
(particles with even and odd index; for filament segments, whole filaments, because overlapping segments share
pixels): their Fourier ring correlation (FRC, the 2D form of [[fsc]]) gives the
signal-to-noise ratio of the full class,

$$\mathrm{SSNR}_j = \frac{2\, \mathrm{FRC}_j}{1 - \mathrm{FRC}_j} \qquad \tau_j^2 = \mathrm{SSNR}_j\, \sigma^2 / \bar{d}_j$$

($\bar{d}_j$ is the shell mean of the denominator's data term), held non-increasing outward from shell 2. The
alternative, $\tau^2$ from the class's own power, includes the noise the particles were aligned to: that power rises
again in the band of the CTF zeros of empty ice, and the Wiener filter then turns it into a lattice ("honeycomb")
class. The half-set agreement does not rise there. The noise is re-estimated every iteration as the expected
residual power $E\,|X_i - c_i R_\psi A_j|^2$ under the posterior.

### Hard and soft poses

With **soft** poses every image contributes to every class at every pose, weighted by $\gamma_{ih}$. With **hard**
poses each class takes only the image's best pose for that class, and the image is shared among the classes by the
likelihoods of those best poses (the maximum over poses). Hard poses cost less, because most of the posterior of a
good particle sits on a few poses. `hard_pose` auto takes hard poses from 20,000 particles on; from 100,000 particles
the class prior is also uniform, which keeps classes from collecting only noise on large sets of low signal-to-noise
ratio.

## A worked example

Figure 1 runs the model on a toy: 1,000 copies of one projection of bovine pancreatic trypsin inhibitor (a 58-residue
protein; the public model in the repository) in a 64 Å box at 1 Å per pixel, each turned by a random in-plane angle,
with white noise at a pixel signal-to-noise ratio of 0.01. The search covers 72 angles 5° apart; there are no shifts
and no CTF, and the noise variance is known. Started from the average of 12 random images, a blob, EM finds the view
within three iterations; after 12 the class correlates 0.95 with the noise-free view. One image's posterior over the
angle puts 77 % of its weight within 10° of the true angle. The same view with four times the noise power (and that
noise variance in the likelihood) gets a broad posterior: its largest value is 0.09, only 7 % of its weight lies within
10° of the true angle, and 90 % of it is spread over 41 of the 72 angles. Such an image hardly constrains its angle on
its own, yet it still adds to the class at every angle in proportion to the posterior; this is what soft poses do
that a single best angle would not.

{{figure ml2d-posterior "Maximum-likelihood alignment of a simulated view. Top: the view without noise and three of the 1,000 images (pixel signal-to-noise ratio 0.01). Middle: the class at the start (12 images averaged without alignment) and after iterations 1, 3 and 12 of expectation-maximisation over 72 in-plane angles. Bottom: the posterior over the angle of image 1, and of the same view with four times the noise power, against the final class. The angles are in the frame of the noise-free view (EM finds the class up to one overall turn, removed here); the log-likelihood is $(2\,CC - d)/2\sigma^2$ of real-space pixels."}}

## The algorithm

1. **Load once.** The particles are read in the background, normalised by the mean and standard deviation of their
   background, masked with a soft circle of `diameter_a`, Fourier-transformed and cropped to the working box (Nyquist at
   `max_res_a`; never at the data's own Nyquist, whose last shells carry only interpolation artefacts).
   Classification starts after the first 20,000 particles (400 per class when that is more); only full passes wait for the rest.
2. **Start.** Each class is the CTF-corrected, unaligned average of a random subset of particles, low-passed to 30 Å;
   the noise starts as the particles' mean power spectrum. Fixed-pixel artefacts (Fourier pixels with more than 2.5
   times their shell's mean power) are zeroed. With `init_refs`, chosen classes start from given images instead.
3. **Schedule**, every iteration. The alignment resolution rises from 30 Å to `max_res_a` over the first 60 % of the
   iterations, but never past the resolution the classes currently support (where their SSNR falls to 1, plus
   `march_margin` shells). The class averages may go 10 shells further, where the Wiener filter decides what survives:
   the alignment and reconstruction limits are separate on purpose. The in-plane step is `psi_factor` × (resolution /
   diameter) in radians, kept between `psi_step_min` and `psi_step_max` (2° and 15°); the shift step is the resolution
   / `trans_div` (4), at most `max_trans_half` (4) steps each way, so 9 × 9 positions around each image's previous
   offset.
4. **Online EM** (Cappé and Moulines 2009). Early iterations each use a fresh random subset of 500 particles per class,
   drawn from a pool of the first particles in load order that grows by a quarter of a subset per draw, so that the same
   seed gives the same classes however fast the stacks are read. The last iterations are full passes over every
   particle: 6 for up to 50,000 particles, 3 up to 500,000, 2 above (on the largest sets a third while more than 10 %
   still change class). A Class2D job makes 25 iterations unless `n_iter` says otherwise (preset **More iterations (40)**). On
   the filament segments of EMPIAR-10031, 40 iterations left the alignment at a coarser class resolution estimate than
   25 iterations did, with fewer classes finer than 20 Å, in each of three seeds.
5. **E-step**, one thread per GPU pulling batches from a queue, the two half sets one after the other. The rotated
   classes are made once per iteration on 2× upsampled images. For a batch, the cross-correlation with every rotated
   class at every shift is two complex matrix products, because the shift phase is separable,
   $e^{-2\pi i (k_x t_x + k_y t_y)/L} = E_x(k_x, t_x)\, E_y(k_y, t_y)$: the sum over $k_y$ is done for all $t_y$ in
   the first product, the sum over $k_x$ for all $t_x$ in the second. Then the posteriors, soft or hard.
6. **Local refinement** (hard poses). The global search runs at twice the angular step; for each image's 2 best
   classes a local search follows at a quarter of that step over ±1 coarse step and half-step shifts, and the class
   sums are made by rotating each image directly at its fine pose. With `preserve_rare`, more candidate classes are
   refined, up to 4, until they cover 99 % of the coarse class posterior; the other classes still receive their
   contributions at the coarse pose.
7. **M-step.** Each image, times its CTF, is accumulated per rotation (half-precision products, single-precision
   sums), the accumulators are rotated back into the class frame, and the classes are solved by the Wiener formula
   above, with a raised-cosine roll-off over the last 3 shells. The noise model is updated from the residual power.
8. **Post-process.** Classes are masked by the circle and re-centred on their density's centre of mass (after a
   background plane fitted on the mask's outer ring is removed, so that a class of an ice gradient does not walk out of
   the box); the images' offsets move with them.
9. **Reseed.** During most of the run a class holding under a quarter of the mean population is a candidate for
   replacement: the largest class is split along the first principal component of its members' images. With
   `preserve_rare`, a candidate first gets three small visits to develop. It survives when references made from the
   other half of its particles explain them better than phase-randomised copies do, and when its particles prefer it
   over competing classes; such classes can add up to two full passes while they still change.
10. **Repeats.** With `seeds` > 1 the whole run is repeated from other random starts on the same loaded spectra; the
    later runs' classes are matched to the first run's by shared members (Hungarian assignment), which gives each
    particle a reproducibility score, the idea of ISAC (Yang et al. 2012).

## In the code

The schedule of one iteration: alignment and reconstruction limits, angular and shift grids, online subset or full
pass. `res` (alignment) and `res_rec` (reconstruction) are computed apart, and `align_cap` keeps a full pass from
aligning finer than the online batches did.

{{code celeris.engine.Classifier2D._iter_settings}}

The E-step and M-step of one batch. `q` is the noise- and CTF-weighted conjugate image, `z` it times the $y$ shift
phases; the two `torch.matmul` calls are the separable cross-correlation, `ll = 2 CC - d` the log-likelihood, and the
`hard_pose` branch takes the best pose per class. The last loop is the M-step as transposed products (`numer`, `dm2`).

{{code celeris.engine.Classifier2D._batch_all}}

The rest of an iteration: the noise from the residual, the half-set FRC turned into $\tau^2$ (`ssnr0`, then the
running minimum `cummin`), the Wiener solve `ft = num_k * tau2f / (den_k * tau2f + sig)`, re-centring and reseeding.

{{code celeris.engine.Classifier2D.iterate}}

How a small class is reseeded by splitting the largest one along its first principal component:

{{code celeris.engine.Classifier2D._split_class}}

## Subtomogram particles

A TomoExtract job (or a tomography refinement, TomoReconstructParticle or TomoClass3D job, or a selection of one) can be the *Particles* of a 2D
classification. Each particle then enters as one 2D image: its tilt image nearest 0° (the lowest $|\mathrm{tilt}|$;
among equal tilts the first acquired, so the least dose), with that image's own CTF at the particle's depth. With
`tilt_images` $n > 1$ the $n$ tilt images nearest 0° (within 10° of the nearest one) are summed.

TomoExtract writes the premultiplied stacks of RELION 5: tilt image $t$ is $x_t = w_t^2 P_t + w_t n_t$, where
$w_t = s_t\, c_t\, d_t$ is the scale, the CTF and the dose weight. For such images the CTF of the model above is
$w^2$, which is never negative:

$$c_i(k) = s_i^2\, \sin^2\chi_i(k)\, e^{-B_i |k|^2 / 4}$$

where $B_i$ is the B-factor fitted by least squares to $\ln d_i^2$ up to Nyquist. Class averages are then
$\sum w^2 x / \sum w^4$ per frequency, which is the particle and not a CTF²-filtered average. For $n$ summed tilts the
table holds one CTF at the scale-weighted mean defocus, with scale $\sum s^2$ and the B-factor of the summed dose
weights. This is exact for one tilt and approximate for several, whose defoci differ by the depth term times
$\sin(\mathrm{tilt})$.

Projections of reconstructed subtomograms are not used. A subtomogram's missing wedge lies along the beam in the
tomogram frame, so a projection of it carries the wedge in a direction set by how the particle sits relative to the
beam, and 2D classes of such projections would sort the particles by wedge orientation as much as by structure. A
tilt image near 0° has no wedge: it is an ordinary projection of the particle.

The particle table keeps the tomography identifiers, so a Select of good classes is a particle input for TomoRefine3D,
TomoReconstructParticle and TomoExtract. Those jobs take the selected particles with the poses of the tomography job
behind the classification; the 2D alignments are not used.

{{code celeris.tomo_class2d.TomoSource._read}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `n_classes` | 50 | $K$. More classes split views (and junk) more finely, each with fewer particles; 50-200 is usual. A class needs a few hundred particles to average out of the noise. |
| `min_per_class` | 250 | A small set gets fewer classes: $K$ = min(`n_classes`, particles / 250), at least 2; 0 always uses `n_classes`. On the crowded apoferritin set EMPIAR-10146 (2,658 picks), 50 and 20 classes sorted the particles by their neighbours (ring classes) while 10 classes gave a right ab initio map. |
| `max_res_a` | 0 | The finest resolution used in alignment and averages (0: the particles' Nyquist, but not finer than 6 Å). Finer is slower and on noisy data lets the alignment chase noise; 2D classes rarely need better than 6-8 Å. |
| `diameter_a` | 0 | The circular mask (0: 1.25 × the extraction's particle size; filament segments: 0.86 × the box, so the lattice stays in; particles imported without a particle size: 75 % of the box, with a warning). Too small cuts the particle, too large lets neighbours and noise into the alignment: on a 10,113-particle set (a particle of about 165 Å, 379 Å box) a 284 Å mask gave classes at 8.5 Å, a 160 Å mask at 6.5 Å. |
| `seeds` | 1 | > 1: independent repeats; each particle then gets the probability of landing in a good class across them (after a selection). |
| `n_iter` | 0 | Iterations (0: 25). The last full passes are counted in them. |
| `hard_pose` | auto | on: each particle counts at its best pose per class only; off: weighted over every pose; auto: on from 20,000 particles. |
| `keep_duplicates` | off | Keep particles picked twice (centres closer than half the picking diameter on one micrograph). Off removes them, since duplicates in different half sets inflate the class resolution. |
| `gpus` | auto | auto (one free GPU), any:2 (two free), all, or a list such as 0,2. |
| `scratch` | auto | Copy the particle stacks to the scratch disk: auto (when they are on another file system), on, off. |
| `stream` | off | Classify while Extract still runs: rounds on the particles so far (from 5,000 particles, or 100 per class when that is more), each starting from the last round's classes, the final round on all particles. |
| `one_way` | off | Write the classes turned in plane to match the largest class, whose long axis is put horizontal; the particles' angles change by the same amount. |
| `invert` | auto | Contrast. auto: a project's stack as written (Extract stores protein white); particles from outside a project are judged from their unaligned average; no: as stored; yes: inverted. |
| `particle_scale` | off | Fit a contrast per particle for each hypothesis ($\max_a 2a\,CC - a^2 d = CC^2/d$), for variable stain or ice thickness. Off by default: on negative-stain data scored against a curated selection, full runs separated good from bad particles worse with it. |
| `helical`, `helical_psi_sigma_deg`, `helical_tube_a` | auto, 5°, 0 | Filament segments: a Gaussian prior (5°, cut at 3 standard deviations) on the in-plane angle about the traced direction, either polarity, and an optional band mask of this width along the filament ([[filaments]]). |
| `membrane_psi_sigma_deg` | 0 | Particles picked on a membrane: a Gaussian prior on the in-plane angle that turns each particle's membrane normal straight up, so every class comes out upright with the outside up (10° for side views); 0: free. |
| `filament_groups` | 0 | > 1: filaments sorted into this many groups by how their segments spread over the classes (polymorphs; Pothula et al. 2019). |
| `tilt_images` | 1 | Subtomogram particles only: 1 = each particle's tilt image nearest 0°; $n$ = the sum of its $n$ tilts nearest 0° (within 10°). |
| `preserve_rare` | off | Validate small classes before replacing them, and keep the coarse class contributions outside the fine shortlist. Slower; for minority views or particle types (below). |
| `align_cap` | on | The final full passes align no finer than the online batches did. Off: they follow the classes' resolution, which gives sharper averages on binned data at about 40 % more time, but not better-separated classes. |
| `align` | both | What is aligned: both (every in-plane angle and shift); rotation (no shifts: every particle stays at its pick, the classes are not re-centred); shift (the in-plane angle fixed at 0); shift_membrane (the angle fixed so each particle's membrane normal points up, to the nearest angle of the search step; particles picked along a membrane, refused without the normals). A restricted search is cheaper and keeps the classes on the geometry the picks share. |
| `max_shift_a` | 16 Å | How far a particle may move per iteration: shifts are searched around its last offset, at most this far. |
| `max_trans_half` | 4 | At most this many shift steps each way (4: a 9 × 9 grid; the time grows with (2 × this + 1)²). |
| `trans_div` | 4 | The shift step is the alignment resolution divided by this. |
| `max_offset_a` | -1 | The total distance a particle may move from its pick (-1: a quarter of the mask diameter). |
| `trans_far_a` | 0 | Also search a sparse ring of shifts (every second step) out to this distance, so every class can reach its own best shift for the particle, not only the class that set the offset (-1: 0.12 × the mask diameter; 0: off). For look-alike classes whose centres sit apart on the same particle. |
| `precenter_a` | 0 | On its first visit, centre each particle within this distance on the rotational average of all classes (-1: 0.15 × the mask diameter; 0: off). For picks well off their particles' centres. |
| `psi_step_min`, `psi_step_max` | 2°, 15° | The finest and coarsest in-plane step. |
| `psi_factor` | 1 | The in-plane step relative to the resolution / diameter rule (below 1: finer). |
| `march_margin` | 0 | Align this many Fourier shells past each class's resolution estimate. Classes of few particles keep the estimate, and with it the alignment, coarse; a margin helps them but costs time and can fit noise on data of low signal-to-noise ratio. |
| `init_refs` | empty | Start chosen classes from images instead of averages of random particles: another job's class averages (119 for all, 119:10 or 119:10,9 for some) or an .mrc / .mrcs file (refs.mrcs:2,5, counted from 1). They are resampled, low-passed, power-matched and masked like the random starts. |
| `init_hold_iter` | 0 | Hold those starting classes for this many iterations: each stays its image, scaled per shell to what its particles support. 0: they evolve from the first iteration. |

The engine has more parameters, each with the measurement that set its default in a comment (`Params` in
celeris/engine.py); the job type does not expose them.

## Reading the results

- **The gallery**, sorted by size: each class shows its particle count, its mean largest posterior ("confidence")
  and its resolution (the first shell where its SSNR falls below 1). Good classes show secondary structure or at least
  sharp domains at a resolution near the alignment limit; junk classes are blobs, rings, stripes (carbon edges) or
  noise.
- **Predicted quality.** The gallery can sort the classes by a predicted quality, a score from 0 to 1 shown on each
  class with its reason in a few words ("sharp; centred; stands out from the background"). It is a logistic model on
  23 features of each class: its resolution, confidence and signal over noise, its particles' assignments (posteriors,
  in-plane angles, offsets) and its image (contrast against the ring outside the mask, straight edges, a single bright
  spot, size and centring at the mask, power at fine detail). Each feature is compared with the run's other classes.
  It was trained on 13,041 labelled classes. 10,006 classes came from 258 Class2D runs, where a class was good when
  enough of its particles lay on reference particle coordinates: 37 sets, public EMPIAR / CryoPPP entries and one
  unpublished set. 3,035 classes came from 75 runs labelled by hand, on public and unpublished sets; the two
  sources weigh half each. Trained the same way with each set left out of both sources, it ranks the classes
  labelled good by hand above those labelled bad with an AUC of 0.97 (the median over 29 sets of each set's mean per-run AUC). Sorting by
  it, the user needs a median of 2 changes (90th percentile 7) to reach their own selection from the best cut through the
  sorted gallery, against 4 (90th percentile 14) from the automatic Select's classes (66 runs;
[record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/class2d-quality-sort.md)). It is an order to look at,
  not a decision. The cut is the user's, and the Select job's automatic mode does not use it. A class of real
  particles the user does not want (a contaminant protein, the wrong complex) looks like a good class to the score
  and is not recognised as unwanted. Scores are computed when a Class2D finishes (seconds, on the CPU) and for an older
  job when its gallery is first opened; the API's `classes(sort="quality")` and the agent tools return them.
- **Class facts.** For a Class2D finished with this version, the gallery can also sort the classes by three measured
  numbers and write them on the class pictures (the facts switch). Signal is the class's gain, in nats, over
  phase-randomised copies of its own particles (highest first). Neighbouring picks is the share of the class's particles
  with another particle of the same job within 0.6 mask diameters on the same micrograph (lowest first), which is high for aggregates,
  carbon edges and doubled picks. It is not measured for filament segments, which overlap by design. Straight edge is the share of the average's outer ring explained by one straight line,
  as the R² of the fit (lowest first). The numbers are shown without a score or a rule: they say what was measured, and
  the classes to keep are the user's choice. They are written when the job finishes (`class_evidence.json`) and read from
  that file; a job made before has none, and its gallery shows no such columns. The API's `classes(sort="signal")`,
  `"neighbours"` and `"edge"` return them.
- **The log line per iteration** reports the alignment and reconstruction resolutions, the grids, the classes'
  resolution estimate, $\langle P_{max} \rangle$ (the mean largest posterior; near 1 = confident assignments) and the
  share of particles that changed class, which should settle to a few percent in the full passes.
- **The classes are a sorting tool, not a measurement.** Their resolution is an internal SSNR estimate, not a
  gold-standard FSC. Judge a selection by what it gives in 3D ([[refine3d]]).
- **The noise null and the signal column.** Images of pure noise also make classes, and their resolution estimate looks like
  that of real classes, because each half of a class was aligned to the same reference (Henderson 2013). At the end of a run the last iteration is therefore
  repeated on up to 20,000 particles: each image, and a copy with its Fourier phases randomised and the particle mask
  applied again (the same power, no structure), is scored against the classes made from the other half of the
  particles. The per-class median of the difference in log-likelihood is the class's *signal* column (nats): near
  zero for classes of pure noise, and larger for classes with structure.
  When every class stays below 10 nats, the job warns that no class holds signal, and so does an automatic Select of
  its classes. The check costs three passes over at most 20,000 particles.
- **Repeats** (`seeds`) answer "is this particle reproducibly in a good class?" better than one run's posterior: a
  particle whose class changes between seeds is limited by noise.
- **With `preserve_rare`** the noise-null sample covers the small classes and both halves first, and reports a sample
  count and a lower signal estimate per class (diagnostics, not calibrated confidence intervals). An automatic Select
  then asks for an absolute support of 20 particles instead of the larger of 20 particles and 0.2 % of the stack, and marks classes below it for
  review: a low count alone is not evidence of junk. Measurements are in
  [the rare-particle benchmark](https://github.com/dzyla/celeris/blob/main/docs/class2d-rare-particles.md).

## Pitfalls

- **Small classes are not automatically junk**: a rare view is small. Big, blurry classes often collect the particles
  that fit nothing well.
- **A honeycomb or lattice pattern** around a compact class is noise the particles were aligned to. Use a smaller
  mask, a coarser `max_res_a`, or fewer classes.
- **Too many classes for the data**: with few particles per class, the classes sort particles by their neighbours or
  by noise. `min_per_class` lowers $K$ for small sets; set it to 0 only on purpose.
- **A mask that cuts the particle** (`diameter_a` too small) gives sharp-looking but truncated classes and poor 3D
  starts; one far too large lets neighbouring particles drive the alignment.
- **Confident is not correct**: a high maxprob says the particle fits its class, not that the class is right; a junk
  particle can be very sure of a junk class. A noise variance that is underestimated also makes every posterior too
  sharp.

## References

{{refs sigworth1998 scheres2005 scheres2012a cappe_moulines2009 yang2012 pothula2019 henderson2013}}
