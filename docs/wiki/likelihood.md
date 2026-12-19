# Maximum likelihood and expectation-maximisation

## In plain words

The pictures are so noisy that the program is rarely sure about a single one. Was this particle seen from the front or
from the side? Was it turned by 30° or by 35°? Forcing a yes or no for every picture would build many wrong answers
into the result.

Instead, the program keeps track of how sure it is. A picture that fits two answers about equally well counts partly
for each, and a picture that clearly fits one counts for that one. From all these weighted answers it makes a better
average, and with the better average it asks again. Doubt is largest at the beginning and shrinks from round to round.
This way of working is called **maximum likelihood**, and it is behind both 2D classification and 3D refinement in
Celeris.

## The problem

A single particle image is too noisy to say with certainty which class it belongs to, at which angle and where in its
box. Deciding anyway, and then averaging the images by those decisions, builds the errors into the classes or the map.
Maximum-likelihood methods do not decide too early: they compute, for every hypothesis, how probable the image would
be if that hypothesis were true, and build the classes or the map from all hypotheses weighted by those probabilities.
Iterating that is **expectation-maximisation** (EM). This page derives the likelihood from the noise model, shows what
the 2D classifier and the 3D refinements compute from it, explains marginalisation against hard assignment, and
describes the per-particle posterior numbers the jobs report.

## The idea in simple terms

Suppose an image could have come from one of two orientations of a reference. Neither fits perfectly, because of the
noise; but one leaves a smaller residual than the other. The likelihood turns "smaller residual" into odds: each unit
of the score (a nat) the better hypothesis wins multiplies its odds by $e \approx 2.7$. When the scores differ by a
lot, the image goes almost entirely to one hypothesis; when they differ little, it is shared. EM then rebuilds the
reference from the images placed by those odds, and asks the question again with the better reference.

The picture leaves out how the noise differs between frequencies; the model below weights every frequency by its own
noise.

## The noise model

In Fourier space ([[fourier]]) an image is its model plus noise:

$$X_i(k) = c_i(k)\, e^{-2\pi i\, k \cdot t / L}\, P_{\theta}(k) + N_i(k)$$

where $\theta$ is the hidden pose (a class $j$ and an in-plane angle $\psi$ in 2D; an orientation $A$ in 3D, with $P$
the projection of [[projection]]), $t$ the shift in a box of $L$ Å and $c_i$ the particle's CTF ([[ctf]]). The noise is
taken as complex Gaussian, independent between Fourier pixels, with a variance $\sigma^2(k)$ that depends on the
frequency (the ice, the detector and the structural noise of neighbouring particles make it far from white). The
probability of the image given the hypothesis is then a product over frequencies, and its logarithm is

$$\log p(X_i \mid \theta, t) = -\sum_k \frac{|X_i(k) - c_i(k)\, e^{-2\pi i k \cdot t / L} P_\theta(k)|^2}{\sigma^2(k)} + \mathrm{const}$$

Expanding the square:

$$\log p = \sum_k \frac{2\,\mathrm{Re}\left(\overline{X_i}\, c_i\, e^{-2\pi i k \cdot t / L} P_\theta\right) - c_i^2 |P_\theta|^2}{\sigma^2} - \sum_k \frac{|X_i|^2}{\sigma^2} + \mathrm{const}$$

The last sum does not depend on the hypothesis, so comparing hypotheses needs two terms: a **cross-correlation** $CC$
of the image with the CTF-modulated, shifted reference, weighted by $1/\sigma^2$, and the reference's own CTF-weighted
**power** $d$. The 2D classifier computes exactly $2\,CC - d$. The sums run over the stored half spectrum, with the
$k_x = 0$ and Nyquist columns at half weight (they stand for their Friedel mates), and only over the current alignment
band.

Where the noise variance comes from:

- **2D**: at the start, the mean power spectrum of up to 20,000 particles; then, every iteration, the expected residual
  power $E|X - cP|^2$ under the posterior. By default one value per Fourier pixel in the particle frame, which
  down-weights fixed detector or extraction artefacts; one value per shell is the alternative.
- **3D**: the residual spectrum at the best poses of the last iteration. The first search uses a white noise model
  unless Refine3D's experimental `noise_start` is on, which measures the first noise spectrum from the images'
  background outside the particle.

## Hidden variables and the posterior

The pose is unknown, so the probability of an image under the current model is a sum over all hypotheses
$\phi = (j, \psi, t)$, each with a prior $\pi_\phi$ (the class populations; uniform over angles and shifts):

$$p(X_i) = \sum_\phi \pi_\phi\, p(X_i \mid \phi)$$

and Bayes' rule gives each hypothesis its **posterior** probability, the share of the image it explains:

$$\gamma_{i\phi} = \frac{\pi_\phi\, p(X_i \mid \phi)}{\sum_{\phi^{\prime}} \pi_{\phi^{\prime}}\, p(X_i \mid \phi^{\prime})}$$

It is computed in log space (a log-sum-exp), since the log-likelihoods of one image differ by hundreds between
hypotheses.

**A worked example.** Take one Fourier coefficient, $X = 3$, unit noise variance and unit CTF, and two hypotheses that
predict $P_A = 2$ and $P_B = 1$. Then $2\,CC - d$ is $2 \cdot 3 \cdot 2 - 4 = 8$ for $A$ and $2 \cdot 3 \cdot 1 - 1 = 5$
for $B$. With equal priors, $\gamma_A = e^8 / (e^8 + e^5) = 1 / (1 + e^{-3}) = 0.95$: three nats are odds of 20 to 1.
A real image sums such terms over thousands of coefficients, which is why its posterior is often very sharp. The
noise variance sets the scale: a variance that is too small makes every posterior too sharp, one that is too large too
broad.

## Expectation-maximisation

EM alternates two steps until the classes stop changing.

1. **E-step**: for every particle, the posterior $\gamma_{i\phi}$ of every hypothesis, given the current classes.
2. **M-step**: new classes that maximise the expected log-likelihood under those posteriors. For the noise model above
   that is a weighted least-squares problem per class and frequency, with the solution

$$A_j(k) = \frac{\sum_i \sum_{\psi, t} \gamma_{i, j\psi t}\, R_\psi^{-1} T_t^{-1} (c_i X_i)}{\sum_i \sum_{\psi, t} \gamma_{i, j \psi t}\, R_\psi^{-1} c_i^2 + \sigma^2 / \tau_j^2}$$

   every image multiplied by its own CTF (which may be astigmatic) and then rotated and shifted back into the class
   frame by each hypothesis, weighted by its posterior, and divided by the summed CTF² (rotated the same way). This is
   the exact solution when the noise variance depends only on the frequency's magnitude; with the per-pixel noise of
   the particle frame that the 2D classifier uses by default, the same form is an approximation. The last term is the Wiener regulariser of
   [[ctf]]: $\tau_j^2$ is the class's signal power per shell (the regularised likelihood of Scheres 2012). The noise
   variance and the class populations are updated from the same posteriors.

An iteration of exact (batch) EM, with soft posteriors over all hypotheses and all particles, cannot lower the
likelihood (Dempster et al. 1977), or the regularised likelihood with the prior term. Celeris's classifier departs from
exact EM in ways that lose this guarantee: online EM on random subsets of particles in the early iterations (Cappé and
Moulines 2009), hard pose assignment on large data sets, and a resolution limit that rises over the run. Its
likelihood is therefore not monotone from iteration to iteration, although it settles in practice. Either way EM climbs
to a local optimum, which is why Celeris starts each class from the CTF-corrected, unaligned average of a random subset
of particles, reseeds empty or tiny classes early on, and lets you run several seeds and compare them.

Figure 1 shows EM at work on simulated images of one view at a pixel signal-to-noise ratio of 0.01: from a start that
is only a blob, the class takes shape within three iterations, and one image's posterior over the in-plane angle is
concentrated near its true angle (77 % of it within 10°). The same view with four times the noise power, scored with
that noise variance, has a broad posterior: 7 % of it within 10° of the true angle, and 90 % spread over 41 of the 72
angles. The image is then shared over many angles rather than forced onto one.

{{figure ml2d-posterior "Expectation-maximisation over the in-plane angle on 1,000 simulated images of one view (box 64 at 1 Å per pixel, pixel signal-to-noise ratio 0.01, 72 angles 5° apart, no shifts or CTF, known noise variance). Top: the view and three images. Middle: the class at the start and after iterations 1, 3 and 12. Bottom: the posterior over the angle of image 1, and of the same view with four times the noise power (scored with four times the variance), against the final class, in the frame of the noise-free view."}}

## What the 2D classifier computes

Class2D ([[class2d]]; after Sigworth 1998 and Scheres et al. 2005) searches every class, every in-plane angle and a
window of shifts around each particle's previous offset. The rotations are applied to the references (2× upsampled in
Fourier space, then rotated), the shifts as phase ramps, separable in $x$ and $y$, so the whole E-step for a batch is two
batched complex matrix products; the M-step is the same products transposed. A few of its choices:

- **Alignment and reconstruction resolutions are separate.** The alignment limit rises from 30 Å towards `max_res_a`,
  but never past what the classes' signal currently supports; the reconstruction goes a little further. Aligning to
  noise at frequencies without signal is how classes go wrong.
- **The signal power $\tau^2$** comes from the agreement of the odd- and even-numbered particles of each class:
  $\mathrm{SSNR} = 2\,\mathrm{FRC} / (1 - \mathrm{FRC})$, not from the class's own power, which includes the noise the
  particles were aligned to. It is not allowed to rise again once it has fallen with frequency.
- **Online EM**: the early iterations use a fresh random subset of 500 particles per class; the last few are full
  passes over every particle.

## Marginalising or taking the best pose

Summing over every hypothesis is exact **marginalisation**. It matters most when the data cannot pin the pose: small or
featureless particles, early iterations. But most of the posterior mass of a good particle sits on a few hypotheses,
and with hundreds of thousands of particles the sums cost more than they gain. The 2D classifier therefore switches
automatically:

- **Soft poses** (under 20,000 particles): the full posterior over class × angle × shift.
- **Hard poses** (Class2D's `hard_pose`, automatic at 20,000 or more particles): each class takes only its best pose for
  the particle, and the particle is still shared softly among the classes by those best scores (the maximum over
  poses). The search is then coarse first (twice the angular step), then fine around the best poses of each particle's
  best two classes.
- **Class prior** (automatic): the class populations are the prior $\pi_j$ under 100,000 particles; from 100,000 on the
  prior is uniform.

The 3D refinements search with hard poses: each particle has one orientation and shift per iteration, refined by a
local search ([[refine3d]]). Refine3D's default insertion (`insertion` final, which sets `soft_final` 1, below) keeps
these hard poses until the refinement has converged and then makes its final map from one iteration of soft
insertion; LocalRefine and the other refinements insert each particle at its best pose unless set otherwise.
`marginalize` $n$ inserts each particle at its best $n$ local poses instead, weighted
by their posteriors; 4 poses moved the corrected FSC crossing of beta-galactosidase (EMPIAR-10204) from 3.030 to 3.020 Å
at box 240 and from 2.987 to 2.963 Å at box 320, and left INX-6 (EMPIAR-10291) unchanged, at 1.4 times the time.
`soft_mass` $q$ keeps, for each particle, the fewest local poses that hold the share $q$ of its local posterior;
`soft_final` $N$ keeps hard poses until the refinement has converged and then runs $N$ more iterations with that soft
support, so the final map is the soft one while the search that led to it is unchanged. These forms integrate over the
hypotheses the local search evaluates, the grid around each particle's current pose, not over the posterior of all
orientations and shifts: mass outside the grid is not represented. 3D classification ([[class3d]]) shares each
particle softly among the models.

## The 3D score is half the log-likelihood

In 3D, the pose scores are

$$\mathrm{score} = \sum_k \frac{\mathrm{Re}\left(\overline{X}\, c\, e^{-2\pi i k \cdot t / L} P\right) - \frac{1}{2} c^2 |P|^2}{\sigma^2(k)}$$

which is exactly half of $2\,CC - d$. Choosing the best pose is unaffected, but the posteriors made from it (the
marginalisation weights and the soft multi-model assignments) are tempered: they are the posteriors at temperature 2
against the full likelihood, broader than the true ones, so a marginalised map weights more poses than it would at the
full likelihood. The marginalisation and the rescue thresholds of the refinements were tuned at this scale. Refine3D's
experimental `pose_temperature` $T$ multiplies the score by $2/T$ before the weights are formed, so $T = 1$ gives the
posterior of the full likelihood and 0 keeps the default $T = 2$. Compare 3D posterior numbers with those of programs
that use the full likelihood knowing this.

## In the code

The 2D scores: `ll = ll * 2 - d[...]` is $2\,CC - d$; the class log-prior is added, and with `particle_scale` the
contrast of each particle is fitted per hypothesis, $\max_a (2 a\, CC - a^2 d) = CC^2 / d$.

{{code celeris.engine.Classifier2D._coarse_scores}}

The full batch function shows both modes and the M-step accumulation: `q` is $\overline{X} c\, w$ (with
$w = 1/\sigma^2$ times the half-plane weights), `z` its products with every shift, `ll` the scores, `wts` the
posteriors, `numer` and `dm2` the M-step sums (the CTF² accumulated on a 2× oversampled grid so that it can be rotated
back accurately), and `sumx2` the data for the noise update.

{{code celeris.engine.Classifier2D._batch}}

The scoring the 3D searches share: the image times its CTF and shift ramp, weighted by the inverse noise and the
half-plane weight (`X`), against the projections `P`; `pw` is the half power term, and every shift is scored in one
batched product.

{{code celeris.abinitio.score_poses}}

## Reading the posterior numbers

- **maxprob** (2D, per particle; `rlnMaxValueProbDistribution` in the exports): the largest posterior. With soft poses
  it is that of the best single (class, angle, shift); with hard poses the best class's share. Values near 1 mean the
  particle is assigned with confidence; a set whose median maxprob stays low is either noisy or has classes that look
  alike.
- **Number of significant hypotheses**: how many of the best hypotheses together make up 99.9 % of the posterior.
- **ENC**, the effective number of classes per particle, $1 / \sum_j \gamma_j^2$, logged every 2D iteration: 1 means
  every particle sits firmly in one class.
- **Changed class**: the share of particles that moved class since the last iteration; the classification has converged
  when it is small and flat.
- **Log-likelihood** per particle, without the hypothesis-independent term: comparable between particles of one run
  only, since it depends on each image's noise.

## Pitfalls

- **A high maxprob does not mean the class is right**: a particle of junk can be very sure of the junk class, and an
  underestimated noise variance makes every posterior too sharp. The posteriors say how well the current classes explain the
  images, not whether the classes are true.
- **Local optima**: EM climbs to the nearest optimum. Run a second seed and compare.
- **Posteriors from different programs** are not on one scale: the 3D scores here are half log-likelihoods, and the
  noise model and band differ between programs.

## References

{{refs sigworth1998 scheres2005 scheres2012a dempster1977 cappe_moulines2009}}
