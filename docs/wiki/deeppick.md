# DeepPick: learned particle picking

## In plain words

A simple picker looks for spots of the right size. A person does more: they recognise what a particle looks like, and
they notice the edge of the support film or a clump and ignore it. A **neural network** can learn to do the same from
examples.

Celeris comes with a network that has already seen many proteins and can be used at once. If it misses your particles,
you can train one on your own data: give it particles that you trust, for example those of good 2D classes, and it
looks for more like them. The network is only as good as its examples. If one view of the protein is missing from
them, it may be missing from the picks too.

## The problem

Blob and template pickers ([[pick]]) score how much a position looks like one fixed shape. Real micrographs hold
particles that look different from each other (different views, partial complexes) next to things that also correlate
with a shape: ice, aggregates, carbon edges, the gap between two particles. A network can learn the difference from
examples, including the context around a position (it sees the carbon edge beside a pick). *Learned picking*
(DeepPick) maps a micrograph to the probability, per pixel, that a particle is centred there. It can run the general
model that ships with Celeris as it is (no picks needed), or learn a new network in one to three minutes from
particles you trust: a selection of good 2D classes, whose rejected classes then teach it what to avoid, the particles
of a refinement, or hand picks. The quantity estimated is the same as Pick's, the set of particle centres; the catch is
the labels, because nobody has a complete list of the particles on a micrograph.

## The idea in simple terms

Show the network a micrograph with some particles marked, and ask it to mark the rest. Wherever a particle is marked,
the network is rewarded for a high probability; wherever a rejected 2D class's particle lies, for a low one. Every other
pixel is **unlabelled**: it is background, or a particle nobody marked. Calling all of it background teaches the
network that unmarked particles are background, which is wrong when only a few hundred particles are marked.
**Positive-unlabelled** learning treats the unlabelled pixels as a mixture with a known share of particles and
corrects for it (Kiryo et al. 2017; Topaz, Bepler et al. 2019, picks this way). Other trained pickers frame the task
differently: crYOLO (Wagner et al. 2019) trains an object detector on boxes.

The picture leaves out how the network sees the micrograph (binned so that a particle always spans the same number
of pixels, CTF phase-flipped), and how its output becomes picks (the local maxima of the probability map, kept above a
threshold set from particles held back from training).

## The model

**Input.** The micrograph is Fourier-binned so that the particle diameter $D$ (`diameter_a`) spans 24 pixels, the
general model's training scale, phase-flipped with its CTF ([[ctf]]), inverted for dark particles, high-passed beyond
four diameters, and normalised by its median and robust standard deviation (1.4826 times the median absolute
deviation), clipped to ±8. Unlike Pick, there is no low-pass: the network uses the detail. The general model's best
scale differs by data set, so when it runs as it is it scores the micrograph at 16, 20, 24 and 28 pixels per
diameter and averages the four probability maps (`multiscale` auto).

**Network.** A U-Net (Ronneberger et al. 2015) with residual blocks and group normalisation, widths 32, 48, 64, 96 and
128 channels, four poolings: a receptive field of about 180 pixels, 7.5 diameters. It gives one logit $f(x)$ per pixel;
the probability is $p(x) = \sigma(f(x)) = 1/(1 + e^{-f(x)})$ after a Gaussian smoothing of one pixel, so that one
speckle pixel makes no pick.

**Labels.** On the binned grid, around every trusted particle centre:

| Region | Label |
|---|---|
| within $0.2 D$ of a centre | positive |
| $0.2 D$ to $0.5 D$ (the particle's body) | left out of the loss |
| within $0.25 D$ of a known non-particle (a rejected class's particle) | negative |
| half a diameter from the edge, padded borders | outside |
| everything else | unlabelled |

10 % of the positives on each micrograph are held back from training (left out of the loss, not called background)
to set the threshold afterwards.

**Losses.** With $\ell(f) = \log(1 + e^{-f})$, the logistic loss of calling a pixel positive, and $E_p$, $E_u$, $E_n$
the means over the positive, unlabelled and negative pixels, the cross-entropy (`loss` bce) is

$$L = \frac{1}{2} E_p[\ell(f)] + \frac{1}{2} E_u[\ell(-f)] + \frac{1}{2} E_n[\ell(-f)]$$

that is, unlabelled pixels count as background. The non-negative positive-unlabelled risk (`loss` nnpu; Kiryo et al.
2017) uses the **class prior** $\pi$, the share of pixels that are particle centres:

$$R_{pu} = \pi\, E_p[\ell(f)] + \max\left(0,\ E_u[\ell(-f)] - \pi\, E_p[\ell(-f)]\right)$$

The unlabelled pixels are background mixed with unlabelled particles; subtracting $\pi E_p[\ell(-f)]$ removes the
particles' share from the background term, and the max keeps that estimate from going negative (when it would, the
step descends on minus it instead). The known negatives add their term $E_n[\ell(-f)]$ at full weight (in $L$ it has weight one half). $\pi$ per training micrograph is
`expected_per_micrograph` times the pixels of one positive disk over the micrograph's usable pixels. The general model
was trained with $R_{pu}$.

The two losses fail in opposite directions. With a few hundred labelled particles nnPU is better, because bce calls
the many unlabelled particles background. With every particle labelled bce is better, because $\pi$ then counts
particles that are already labelled, and $R_{pu}$ subtracts them a second time. `loss` auto therefore takes nnPU only
when 100 to 1,000 particles are labelled and they cover less than half of the particles on their micrographs; a 2D
selection of every pick is nearly complete on its micrographs and trains with bce.

**How many particles per micrograph?** Without `expected_per_micrograph`, the count is estimated (Elkan and Noto
2008). A bce network is trained first. Trained with labelled against unlabelled pixels, its logit minus
$\ln(N_u / N_l)$ (unlabelled over labelled pixels) estimates the logit of $P(\mathrm{labelled} \mid x)$, and its mean
$c$ at the held-back positives, true particles it never saw, is the share of particles that are labelled. On up to 20
micrographs it was not trained on, each local maximum then counts $\min(1, P(\mathrm{labelled}) / c)$. nnPU follows
only if the coverage computed with this count is below one half; otherwise the bce network is kept. Because $c$ rests
on the held-back positives (about 10 of every 100 given), the job also reports a 95 % interval of the count from a
bootstrap over them; an interval wider than a factor of 2, or fewer than 5 held-back particles, is reported with the
advice to give `expected_per_micrograph`.

**Training.** Random crops of 128 pixels, turned by any angle, scaled by up to ±20 %, mirrored, with random contrast
(0.7 to 1.3 times) and added noise. AdamW with a one-cycle learning rate: 3,000 steps at $10^{-3}$ for a new network,
1,500 at $3 \cdot 10^{-4}$ to fine-tune the general one (`steps` 0).

**Threshold.** With positives: the probability that 95 % of the held-back positives reach (each at its best value
within $0.2 D$), at most 0.5 when no negatives were given (the background then also scores high), and within 0.02 to
0.95. For the general model as it is: 0.3.

## A worked example

Figure 1 runs the shipped general model on the simulated micrograph of the [[pick]] page (150 different random
particles of 160 Å at 2 Å per pixel, 1.5 µm defocus, per-pixel signal-to-noise ratio 0.01). At the threshold of 0.3 it keeps 169
picks, 141 of them on a particle: precision 0.83 and recall 0.94, against 0.54 and 0.98 for the blob picker on the same
micrograph. The probabilities of the candidates on particles and on background overlap only between about 0.25 and
0.35. These are simulated particles with smooth, compact domains; on real data the comparison depends on the data set
(next section).

{{figure deeppick-score "The general model on a simulated micrograph (one quarter of the field shown). Left: the network's input, binned to 24 pixels per particle diameter, phase-flipped and normalised. Middle: the probability map, averaged over four scales, with the picks at the threshold 0.3, coloured by whether a true particle lies within half a diameter. Right: the probability at every candidate peak, on a particle or not. Computed with `celeris.picknet.score_map_multi`."}}

## How well the general model picks

On 100 micrographs of each of seven public data sets, with the stated particle diameter and every other setting at its
default, the general model's kept picks were matched one to one to the deposited particle coordinates within half a
diameter (the deposited sets are the authors' final selections, so precision is a lower bound). The region filter
ran with its ice limit alone, without the junk rule of [[pick]]. Precision / recall, general model against the blob
picker:

| Data set | DeepPick, general model | Pick, automatic blob |
|---|---|---|
| EMPIAR-10025, T20S proteasome | 0.37 / 0.97 | 0.37 / 0.79 |
| EMPIAR-10216, apoferritin | 0.95 / 0.98 | 0.65 / 0.91 |
| EMPIAR-10028, 80S ribosome | 0.82 / 1.00 | 0.78 / 0.99 |
| EMPIAR-10097, haemagglutinin, grids tilted 40° | 0.30 / 0.86 | 0.34 / 0.96 |
| EMPIAR-10671, CGRP receptor in a micelle | 0.10 / 0.99 | 0.12 / 0.90 |
| EMPIAR-10345, integrin with Fabs | 0.30 / 0.95 | 0.29 / 0.95 |
| EMPIAR-10444, CALHM1 | 0.15 / 1.00 | 0.10 / 0.99 |

The general model is the better first choice for crowded, large or symmetric particles: it finds far more of the T20S
particles at the same precision, and on apoferritin few of its picks are false; after Extract and a 2D
classification with 50 classes, 0.99 of its apoferritin particles were in good classes, against 0.65 of the blob's.
It is weak on two kinds of data. On the tilted collection (EMPIAR-10097) it misses particles on every micrograph: its
candidates reach a recall of 0.89 at most, so no threshold recovers them, and none of the inference variants tried
(no phase flip, one scale, a different diameter) reached the blob's recall at a usable precision. On the small
receptor in a micelle (EMPIAR-10671) it keeps more picks than the blob at a lower precision, and its 2D classes held
0.31 of the picks in good classes against 0.42 for the blob's. Neither picker gave a correct map from the first route
on EMPIAR-10671 or EMPIAR-10345. It is also about twice as fast as the blob picker with its random-phase copies (0.25
to 0.43 s against 0.59 to 0.80 s per micrograph). Training on your own particles changes these numbers; the trained
network is what to use once good 2D classes exist.

## The algorithm

1. Positions of the positives (a picking job's kept picks, or a particle job's particles traced back to their
   extraction) and, for a Select, of the particles it rejected.
2. `start` auto: the general model when there are no positives, a new network when there are; general: fine-tune the
   general model; scratch: a new network; picker: fine-tune the network of the DeepPick job whose picks the positives
   are.
3. Training (on the first GPU): prepare the micrographs with positives (at most `train_micrographs`), label them with
   10 % of the positives held back, choose the loss, train; the threshold from the held-back positives. The network is
   saved with the job.
4. Picking (shared among the job's GPUs): prepare each micrograph, compute the probability map, take local maxima at
   least `min_dist_frac` $\times D$ apart with the blob picker's features, inside the micrograph's real area.
5. Kept: probability at least the threshold, the contamination filters `max_std` / `max_mean`, and the region map's
   probability of ice at least 0.05 (`region_filter`; the region map is saved for the page's overlay either way). As
   in Pick, a pick that the junk network finds on an ice crystal, contamination, an edge, a small dark speck or the
   carbon film gets a probability of ice of 0 and is left out ([[pick]], "Picks on junk").

**Retraining from a 2D selection.** The route most users repeat: a DeepPick job picks, Extract and Class2D sort its
picks, you select the good classes, and a new DeepPick job trains on that selection (*Retrain picker from this
selection*, on the Select's page and on the picker's page). The kept classes are the positives, the rejected classes'
particles the negatives. With `carry_negatives` on, the particles rejected in the picker's earlier rounds stay
negatives too: a clean round's 2D classes reject few particles, and without the earlier negatives later rounds lost
average precision. Earlier rounds are carried only when their particles lie on the same micrographs (the same motion
correction job, or one that read the movies the same way, with `flip_y` and the pixel size unchanged); a round that
does not qualify is left out, and the summary says why (`negatives_skipped`). Choose the classes for a retrain
yourself: Select's automatic mode agreed with classes judged against the deposited particles on only 0.70 of the
classes on HCN1 (EMPIAR-10081), too little to train on. A retrain starts a new network (`start` auto);
fine-tuning the picker's network (`start` picker) trains in about half the time and was slightly worse.

**Which particles a retrain trains on** (`retrain_route`, with `start` auto). *selection* (the default) trains a new
network on the kept classes, with the rejected classes as negatives. *kept_top* fine-tunes the general model (1,500
steps at a learning rate of $10^{-4}$) on the kept classes at or better than their median class resolution, leaving
out the particles the picker scored below 0.5; the rejected classes are the negatives and the other kept classes are
unlabelled. *top* runs the same fine-tuning on the classes at or better than the median resolution of all classes
holding at least 0.5 % of the particles, kept or not, so that classes you rejected can become positives. *top* helped
most where the general model is weak, but it overrides your class choice; *kept_top* was not better on every set it was
tried on. A selection whose classes have no resolutions, or a picker without scores, falls back to *selection*, and the
summary says so (`route_fallback`).

**A network used again.** With `network` set to an earlier DeepPick job, steps 1 to 3 are skipped: the job loads the
network of the job that trained it, picks at its diameter and contrast, and takes as its automatic threshold that job's
threshold as last set on its page. A job that is run again (resumed, or queued again on another machine) loads its own
saved network instead of training a new one, and skips the micrographs it has already picked.

**Beside a running job, and in Live.** A DeepPick job started beside its running motion-correction job, or made by
a Live session's pick stage, picks the micrographs already made and then checks for new ones every few seconds. Each
micrograph's picks are written as soon as they are done, so an Extract job can follow in turn. A threshold changed on
the page while the job runs is applied by the job itself.

## In the code

The input: binning to 24 pixels per diameter, the high-pass, the robust normalisation.

{{code celeris.picknet.prepare}}

The label map; note the order the regions are stamped in (left-out ring first, then negatives only on unlabelled
pixels, positives last):

{{code celeris.picknet.label_map}}

The two risks, and the rule that chooses between them:

{{code celeris.picknet.pu_risk}}

{{code celeris.picknet.bce_risk}}

{{code celeris.picknet.choose_loss}}

The threshold from the held-back positives:

{{code celeris.picknet.held_back_threshold}}

The particles rejected in a picker's earlier rounds, carried as negatives into a retrain:

{{code celeris.deeppick.earlier_negatives}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `diameter_a` | 0 | The particle's short dimension (Å); it sets the binning (24 pixels per diameter). 0: the diameter of the positives' picking job. |
| `start` | auto | auto: the general model without positives, a new network with them; general: fine-tune the general model (on T20S, EMPIAR-10025, from 2D-selected picks: average precision 0.59, against 0.78 for a new network); scratch: a new network; picker: fine-tune the network of the DeepPick job that picked the positives. |
| `loss` | auto | auto: nnPU for 100 to 1,000 labelled particles covering less than half of their micrographs' particles, else bce; bce; nnpu. |
| `expected_per_micrograph` | 0 | Particles per micrograph: nnPU's class prior and the auto rule's coverage. 0: estimated when needed. |
| `train_micrographs` | 0 | Train on at most this many of the micrographs with positives (0: all). |
| `steps` | 0 | Training steps; 0: 1,500 fine-tuning the general model, 3,000 for a new network. |
| `retrain_route` | selection | A retrain from a 2D selection with `start` auto: selection, kept_top or top (above). |
| `carry_negatives` | on | A retrain keeps the particles rejected in the picker's earlier rounds as negatives. |
| `network` | 0 | An earlier DeepPick job whose network is used as it is: no training, its threshold and diameter. |
| `threshold` | empty | Empty: automatic (95 % of the held-back positives kept, or 0.3 for the general model). Changeable on the Pick page without picking again. |
| `multiscale` | auto | auto: the general model as it is scores at 16, 20, 24 and 28 pixels per diameter and averages (about three times the scoring time); on: also a trained network; off: one scale. |
| `min_dist_frac` | 0.5 | Picks closer than this times the diameter keep only the best. |
| `max_std`, `max_mean` | 2, 3 | Contamination filters, as Pick's. |
| `region_filter` | on | Leave out candidates off pickable ice and picks on junk, as Pick's. |
| `pick_on_carbon` | off | Keep picks on the carbon film beyond a hole edge, for a sample that adsorbs to the film, as Pick's. |
| `dark` | on | Particles darker than the background (cryo-EM); off for negative stain. |
| `seed` | 0 | The training's random choices: the same seed gives the same picker. |
| `curate` | 0 | A Curate job: only the micrographs it accepts are picked (and extracted). |
| `pick_on` | raw | raw: the motion-corrected micrographs; denoised: the copies of the newest finished [[denoise]] job, for training and picking, fixed when the job is made; positions on the raw micrographs, Extract from them ([[pick]]). |
| `gpus` | auto | GPUs: training on the first, picking shared among all. |

## Reading the results

- The summary gives the route (general, fine-tuned, new, retrained), the positives and negatives trained on (with
  `negatives_carried`, `carried_from` and `negatives_skipped` for a retrain), the loss used and why (`loss_why`), the
  particles per micrograph used or estimated (`expected_interval`), the threshold and the picks per micrograph.
- Probabilities are not calibrated across networks: compare picks per micrograph and the 2D classes, not the scores of
  two jobs.
- A good picker shows in 2D: the share of its picks in good classes, and classes that hold the views the blob picker
  found too.

## Pitfalls

- **Training without negatives.** A network trained only on positives cannot tell junk that resembles particles from
  particles, and its threshold is capped at 0.5. A Select of 2D classes is the best training set: its rejected classes
  become negatives.
- **Tilted collections** (EMPIAR-10097 above): the general model misses particles. Use the blob picker, or train on
  the blob picks' good classes.
- **Small particles in detergent or nanodiscs** (EMPIAR-10671 above): the general model keeps many picks of low
  precision. Raise the threshold (0.5 kept 2D quality there), or train on your particles.
- **A wrong diameter** changes the binning, and with it what the network sees; give the short dimension, as for Pick.
- **Retraining on a careless selection** teaches the network the mistakes: keep only classes you would refine.

## References

{{refs ronneberger2015 kiryo2017 elkan2008 bepler2019 wagner2019}}
