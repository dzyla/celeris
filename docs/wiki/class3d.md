# Class3D and HeteroRefine: sorting particles into 3D classes

## In plain words

A refinement treats all particles as copies of the same thing. Often they are not. Some have a partner bound and
others do not, a part of the protein is open in some and closed in others, and some are damaged. Averaged together,
the parts that differ become blurred or fade away.

**3D classification** makes several maps at once and lets every particle go to the map it fits best. This can separate
the different states, so that each can be seen clearly, and it can remove bad particles. A warning belongs to it: the
program always returns as many groups as you asked for, even when all the particles are the same. Two classes are a
discovery only if they differ in a way that makes sense and that appears again when the sorting is repeated.

{{demo sorting "A 3D classification in three steps. In the sample, half of the 200 simulated pictures show the whole beta-galactosidase (PDB 5A1A), and half show one in which half a chain is missing. Computed in your browser. Step 1 shows a sorting after five rounds, so the two maps already differ. The pictures are shown without their finest detail, as they are compared. A picture that fits both maps is shared between them; its dot lies in the more probable group."}}

Three steps:

1. **Compare one picture.** The side is known, so both maps are shown from that side. The question is only which of them
   explains the picture better.
2. **Sort all pictures.** The start is a random split. A small accidental difference between the groups grows from round to
   round, because each map attracts the pictures that are like it.
3. **Check it.** The program returns two groups even when all pictures show the same protein. Sort twice: real groups come
   back, accidental ones mostly do not. Between any two of 12 starts, 88 to 100 % of the pictures ended up together again
   with two states, and 50 to 89 % (typically 62 %) with one. One repetition can mislead, so repeat more than once.

### In more depth: how the pixels vote

{{demo classes3d "How a 3D classification decides. In the sample, half of the 300 simulated pictures show the whole beta-galactosidase (PDB 5A1A) and half show one in which half a chain is missing. Computed in your browser. Both maps are viewed from the direction of the picture. Where the two views differ, every pixel of the picture votes: blue for map 1, orange for map 2. The sum of the votes decides how much of the picture goes into each map; in the first rounds the votes count for less, so that chance does not decide. The picture is shown without its coarsest and finest detail, as it is compared. The directions are known to within a few degrees, as after a refinement. Class3D starts by default from the main differences it finds between the pictures, which works better than the random split used here."}}

The figure keeps every picture at its direction and only chooses the map, as **Class3D** does. **HeteroRefine** also
adjusts the direction for each map before it counts the votes. That helps when the states differ so much that the
directions from one common map are wrong.

Five things to try:

1. **Look at the first row, then press "Another picture" a few times.** Most of the picture does not matter for the
   decision. Only the places where the two maps differ count. At the start these are just noise.
2. **Press "One round" several times and watch the bars.** By chance, one map has a few more pictures of one state. It
   therefore shows that state a little more strongly, attracts more of its pictures, and the difference grows. The
   bars move apart into two groups, and "Where they differ" shows the missing piece.
3. **Tick "Show which state each picture is".** The two groups are the two states, with a few mistakes.
4. **Choose "One state only" and sort.** The bars split into two groups again, although all pictures show the same
   protein. Each picture recognises its own noise in the map that it is part of. The votes are weaker here (a typical
   sum is about 14, against 38), but with real data you have nothing to compare them with.
5. **Press "Sort from another random start", for both samples.** This is the test. With two real states, typically
   97 % of the pictures end up together again; 2 of 12 starts got stuck half way. With one state it is typically 61 %.

## The problem

A consensus refinement assumes every particle is the same structure. Most samples are not: a ligand is bound or not,
a domain sits in two places, some particles are damaged or not particles at all. **3D classification** (Class3D) and
**multi-model refinement** (HeteroRefine) fit several 3D maps at once and give every particle to the map that explains
it best. Class3D keeps each particle at its consensus pose and only chooses the class (the maximum-likelihood
classification of Scheres 2012, without alignment); HeteroRefine also refines each particle's pose in every class
(heterogeneous refinement, Punjani et al. 2017). Each image $x_i$ is a projection of one of $K$ unknown maps $V_1 \ldots V_K$, which one being
unknown. With the labels known, each class would be an ordinary reconstruction ([[reconstruct]]); with the maps
known, each label would be a comparison. Neither is known, so both are estimated by expectation-maximisation
([[likelihood]]): compare every particle with every map (E-step), rebuild every map from the particles it got
(M-step), repeat.

## The idea in simple terms

Imagine sorting thousands of blurred photographs of two kinds of car that differ only in their wing mirrors. If the
photographs are compared as wholes, the sorting follows whatever differs most between them: the angle of the front
wheels, the lighting, the noise. A card with a hole cut out over the wing mirror, laid on every photograph, makes the
sorting follow the mirrors. That card is the **focus mask** of a focused classification, and removing the rest of the
car from each photograph first (**signal subtraction**) keeps the rest from leaking through the hole's soft edge.

Two difficulties make 3D classification harder than it looks:

- **The start.** The classes must begin different. If they start as random subsets of one population, their maps
  differ only by noise, and the iterations have to amplify that noise into the real difference. At low signal they
  often amplify the noise instead and split by it.
- **Self-attraction.** A particle in class $k$ is part of class $k$'s reference, so it agrees with that reference a
  little more than with the others. Hard classification therefore freezes any first partition: a population with no
  heterogeneity at all still ends in $K$ stable, plausible-looking classes with confident posteriors (about 0.8). The
  main run cannot tell; a test on independent particles can (`check_halves` below).

## The model

**Likelihood at a fixed pose.** In Class3D the pose $(A_i, t_i)$ of every particle is the consensus one. Over the
frequencies $f$ up to the E-step resolution `res_a`, with the particle's CTF $c_i$ ([[ctf]]), its projection operator
$\mathcal{P}_{A_i}$ ([[projection]]) and a noise power $\sigma^2(f)$ per shell:

$$\ell_{ik} = -s \sum_f h_f\, \frac{|x_i(f) - c_i(f)\, e^{-2\pi i f \cdot t_i}\, \mathcal{P}_{A_i}[V_k](f)|^2}{\sigma^2(f)}$$

$h_f$ is the half-plane weight (the $k_x = 0$ column holds each frequency and its mate, so it counts half) and $s$ the
share of the box inside the particles' soft circular mask: masked images hold only that share of independent Fourier
coefficients, and without $s$ the posteriors would be far too confident. The posterior over the classes, with class
priors $\pi_k$ and a temperature $\tau$:

$$p_{ik} = \frac{\pi_k\, \exp(\ell_{ik} / \tau)}{\sum_l \pi_l\, \exp(\ell_{il} / \tau)}$$

The noise spectrum $\sigma^2$ is the residual power against each particle's best class, re-estimated every iteration.

**The references.** Each class is reconstructed as two half maps from the particles' gold-standard halves ([[fsc]]);
the reference is their average, filtered shell by shell with the class's own half-map FSC and a regularisation
parameter $T_{reg}$ (`reg_t`; Scheres 2012):

$$\hat{V}_k(q) \leftarrow \hat{V}_k(q)\, \frac{T_{reg}\, \mathrm{SSNR}}{1 + T_{reg}\, \mathrm{SSNR}}$$

$$\mathrm{SSNR} = \frac{2\, \mathrm{FSC}}{1 - \mathrm{FSC}}$$

$T_{reg} = 1$ is the Wiener filter; larger values trust the data more, with more detail and more overfitting of small
classes. The default is 4, the value RELION uses for 3D classification. The reference is then multiplied by the
particle sphere, and by the focus mask when one is given.

**Hard or soft.** By default (`soft` off) each particle goes into its best class only; soft assignment weights it into
every class by $p_{ik}$. On a simulated two-state mixture (30 / 70 %) hard assignment put 0.93 and 0.85 of the
particles in the right class at two noise levels, soft assignment 0.91 and 0.81. From starts whose classes differ by
noise only (random subsets, consensus plus noise) the first iterations are kept soft by the temperature: $\tau_0$ is
chosen so the typical particle is about 60 / 40 between its two best classes, and $\tau = \tau_0^{1 - u}$ falls to 1
over the first half of the iterations ($u$ the fraction of that half done).

**The variability start** (`init` variability, the default). Instead of random subsets, the classes start from the
main directions in which the particles differ from the consensus map $C$, found by EM-PCA over all particles at once
(probabilistic PCA of the density; Tagare et al. 2015, Punjani and Fleet 2021). Every particle's residual against the
consensus, with a least-squares scale $s_i$,

$$r_i = x_i - s_i\, c_i\, e^{-2\pi i f \cdot t_i}\, \mathcal{P}_{A_i}[C]$$

is computed once, and a component $D$ is found by alternating the coefficient of each particle and the
reconstruction from the coefficient-weighted residuals, a power iteration on the covariance of the residuals:

$$a_i = \frac{\langle r_i,\, c_i \mathcal{P}_{A_i}[D] \rangle}{|c_i \mathcal{P}_{A_i}[D]|^2}$$

$$D \leftarrow \frac{\sum_i a_i\, \mathcal{P}^T_{A_i}[c_i\, r_i]}{\sum_i a_i^2\, \mathcal{P}^T_{A_i}[c_i^2]}$$

Up to $\min(K - 1, 4)$ components are found, each orthogonal to the consensus and the earlier ones and Wiener-filtered
like the consensus (a component cannot be finer than the map it varies); each residual is deflated by a component
once found, so the images are read only twice. The coordinates $a_i$ of all particles are then cut into $K$ groups by
a Gaussian mixture in which every row carries its own measurement noise $N_i$ (from its CTF and the noise; extreme
deconvolution, Bovy et al. 2011):

$$a_i \sim \sum_k \pi_k\, \mathcal{N}(\mu_k,\, V + N_i)$$

with one intrinsic spread $V$ shared by the classes. k-means on such coordinates cuts a single round cloud into $K$
equal pieces whatever the data hold; the mixture lets the classes keep the sizes the coordinates show. Any starting
class below $\max(20, 1\,\%)$ of the rows, or below half that in either half set, is refilled with the rows nearest
its centre, so no class starts with an empty half map.

The components are found from the frequencies to `var_res_a` (20 Å) only; the E-step compares the particles to
`res_a`. A state held by few particles adds a variance $p(1-p)|\Delta|^2$ ($p$ its share, $\Delta$ its difference
from the mean map) that falls below the main directions of the noise when many frequencies are included, so the
first component found over the whole E-step band can be a direction of noise alone. On simulated two-state mixtures
of 40,000 particles at SNR 0.01 with a 5 % minority, the start over 8 Å split the particles 50 / 50 by noise (adjusted
Rand index 0.000, 3 seeds) and the start over 20 Å found the minority (0.643). The **adjusted Rand index** (ARI)
measures the agreement of two partitions: 1 for identical, 0 for the agreement of chance.

**References without the particle** (`loo_folds`, `diff_filter`, `split_merge`; without a focus mask). A particle
that is part of the reference it is compared with fits that reference by its own noise as well: with a class of
20,000 particles that favours the particle's current class by 1.7 - 2.9 nats, enough to hold whatever partition the
first E-step makes. The particles are therefore split into `loo_folds` random folds (every copy of one image, such
as a symmetry copy, in the same fold), and a particle of fold $f$ is compared with references reconstructed without
fold $f$ (its half set's map without the fold, averaged with the other half set's map). Each class reference is then the classes' mean $\bar{V}$ (filtered by its half-set FSC as above)
plus the class's difference from it, filtered by the half-set FSC of that difference:

$$V_k^{ref} = F_{\bar{V}} \bar{V} + \frac{2 FSC_{\Delta k}}{1 + FSC_{\Delta k}} (V_k - \bar{V})$$

Noise that one class reference has and the others have not enters every comparison at every frequency, while the
classes differ at few of them; the filter keeps a difference only where its two half sets agree. On simulated
two-state mixtures (40,000 particles, SNR 0.01, at the true poses) one E-step against the true maps classifies as the
Bayes classifier does (ARI 0.855 against 0.854), one against references rebuilt from the true labels with the particle
inside them 0.938 (its own noise), without it 0.755, and without it with the filtered differences 0.816. After the
EM, `split_merge` (off by default) tries up to that many moves: the two classes that cost least to merge become one and the class whose own
variability coordinates hold two populations (by BIC) is split in two; the EM runs again from there and the move is
kept only when the particles' log-likelihood against references without them rises.

**Focused classification.** With a focus mask $m$, only the masked region of the references is compared, and
(`subtract`, on by default) every particle first loses the projection of the consensus outside the mask, at its pose:
the signal subtraction of [[subtract]], on the fly. The class maps are always reconstructed from the original, whole
particles. Figure 1 shows why the mask matters when the particles vary in more than one place.

{{figure class3d-masked "Why a focus mask chooses the difference that is classified. 3,000 simulated 2D particles (64 pixels, white noise): a fixed core, an arm at a random position, and in half of them (state B) a small domain inside the mask (orange). Middle and right: the coordinate of every particle along the first principal component of the particles' variability, computed over the whole image and inside the mask only, by true state, and the share of particles right when that coordinate is cut in two. Over the whole image the main variability is the arm; inside the mask it is the domain."}}

**Symmetry expansion** (`sym_expand`, for example D2). Every particle is classified once per symmetry-related pose
$A_i S_j$ ($S_j$ in the group), each copy on its own and in C1 ([[symexpand]]). With a focus mask on one subunit, each
copy looks at a different subunit, so the classes say which subunits are in which state; the table has one row per
copy (column `copy`). A SymExpand job's poses give the same rows. Symmetry, imposed or expanded, is always the user's
choice: it is never applied unless the user states it.

**HeteroRefine** ([[refine3d]] with $K$ models). Every particle has a pose in every class; each iteration searches the
pose locally in every class, and the particle goes to the class whose best pose scores best. All classes are compared
at the same resolution, that of the worst live class, so a class with more particles (a cleaner reconstruction) does
not win particles just for being less noisy. A class left with fewer than $\max(50, 1\,\%)$ of the particles is merged
into the others (its particles go to the class that fits them best next). The references come from the user: maps (a
job, or "job:class"), a map repeated (each copy gets 5 % independent noise so the copies can separate), or `decoy`:
the first map with its phases randomised beyond `decoy_res_a` and each shell's amplitude restored, which has the
map's size and power but no structure, a bin for particles that fit no structure. Every reference is scaled to the
data at low resolution.

**Without poses** (particles from a 2D selection, `poses` none; `global_search` on). Nothing is known about the
orientations, so every particle searches all orientations $R$ and, around its extraction centre, shifts $t$ up to a
tenth of the particle diameter (step `global_res_a` / 2) against every reference at `global_res_a`, and starts in the
class $k$ with the highest $\max_{R,t} \log p(x_i \mid V_k, R, t)$ - the start of cryoSPARC's heterogeneous refinement
for 2D-selected particles. The search scores each hypothesis at the reference's own scale, so the references' scales
decide which one a particle prefers. The first reference is scaled to the data from the poses that 2,000 particles
find in the same search (no poses to scale it by), the others to its amplitudes; then, twice, those 2,000 particles
search every reference, each goes to the reference it fits best, and each reference is scaled again on its own
particles at the poses they found (`scales_by_members`). A repeated reference takes the scale of its first
occurrence (copies of one map tie on every particle), and a decoy the scale of the map it is made from. Matching the amplitudes alone leaves the choice to the power
each object has in the search band: on a simulated set of 300 particles, an object and the same object with an extra
domain (60 / 40, `global_res_a` 16 Å, `res_start_a` 8 Å), the domain's class was emptied in all of 6 simulated data
sets (class accuracy 0.61 on average); with the scales fitted on each class's particles its share was within 0.01 of
the true share (0.35 - 0.42) in every data set (accuracy 0.99), and over 36 such conditions (two pairs of objects,
`res_start_a` 8 / 10 / 12 Å, 6 data sets) the mean accuracy was 0.962, and 0.881 with the amplitudes matched
alone. The half sets are split at random, as a
[[refine3d]] from a map alone, after duplicate picks are removed; both halves are searched against the same
references, so the half-set record lists that search's resolution as shared. The classes start from the references:
the start from a classification at the poses (`start` classes) and `final_classes` need input poses.
The search grid is the costly part: on EMPIAR-10076 (80,511 particles, box 128 at 3.27 Å/px, five references from
[[initialmodel]], one RTX 4500 Ada GPU) it took 1,501 s of the job's 1,856 s with 69 shifts up to 34 Å, and the
classes agreed with the published five-class assignment with an adjusted Rand index (ARI) of 0.38; the same
references started at the ab initio job's own poses gave 0.11, with two classes emptied. The shift step is
`global_res_a` / 2: on simulated mixtures of 40,000 particles (two states 50/50, three states 60/30/10) a step of
`global_res_a` / 4 gave ARI 0.603 and 0.261 against 0.578 and 0.273, at 2.2-2.3 times the run time. The search runs
once: further whole-sphere searches in every class at iterations 2 and 3 changed the ARI by +0.010 and +0.001 on the
simulated mixtures and lowered it from 0.38 to 0.34 on EMPIAR-10076. Without poses the classes reach ARI 0.58 and
0.27 on the simulated mixtures, against 0.59 and 0.22 at the true poses with the same reference start, and 0.81 and
0.64 when the classes start from a classification at the true poses: where a refinement has poses, the start from
classes at them is the better route.

**Start from classes** (`start` auto, the default). When every reference is the same map and the
poses come from a job, the references only set $K$: the classes start from a Class3D classification at those poses
(its variability start and E-step at `start_res_a`, 8 Å), the refinement begins at that resolution without a global
search, each particle's class is chosen with the classes' populations as the prior (`class_prior`), and at the end
the start classification's classes and the input poses are kept (`final_classes`). A Class3D partition at the
refined poses, scored against the start's at the input poses with the same rule (one E-step, references without each
particle's fold, each partition's own class shares as the prior), was chosen on 7 of 22 benchmark runs (the 10 % class
of h1 on 3 seeds, h2 on 2 of 3, EMPIAR-10076 on 2 of 4) and was worse on every one (h1 ARI 0.612 / 0.609 / 0.602 ->
0.585 / 0.579 / 0.589, EMPIAR-10076 0.811 -> 0.761 and 0.798 -> 0.735), so it is not used. $K$ copies of one map
differ by noise only, and the first comparison
against them sorts the particles by that noise: on simulated mixtures at the true poses (40,000 particles, SNR 0.01)
the start from copies gave ARI 0.000 - 0.006, the start from classes 0.81 (50 / 50), 0.83 (80 / 20), 0.82 (95 / 5) and 0.64
(60 / 30 / 10), and EMPIAR-10076 0.603 against 0.747 (4 seeds) - the start classification's numbers. Its half sets
were assigned against shared references to `start_res_a`, so the class FSCs are selection-dependent and the half-set
check cannot confirm classes that differ only at lower resolution. The start from classes with a comparison of the
start classification and the final partition took 7 - 27 % longer than the start from copies (median of 3 runs on an
idle RTX PRO 4000, copies / classes with the comparison: 58.1 / 66.6 s on the 50 / 50 mixture, 71.9 / 77.2 s on the
60 / 30 / 10 one, 278.9 / 353.5 s on the EMPIAR-10076 subset); the job keeps the start classification and does not run
that comparison's two classifications.

## Which tool for which difference

The tools were compared on cases with a known answer (simulated) and on two public data sets with published classes.
The simulated particles carry the views, defocus values and per-frequency signal-to-noise ratio of a refinement of
EMPIAR-10204 (beta-galactosidase, 4,452 particles); their states are built from the deposited model PDB 6CVM and
differ only inside a mask; 50,000 particles per case; every method starts from one C1 Refine3D consensus of the
particles, so the poses carry realistic errors. Scores are the ARI against the true states, mean of two seeds:

| States (50 / 50 unless noted) | Class3D, no mask | Class3D, mask (subtract on) | Class3D, mask, `sym_expand` D2 | HeteroRefine | Modes3D clusters | Bayes classifier with the true maps, at the consensus poses |
|---|---|---|---|---|---|---|
| a domain of 5 % of the mass absent | 0.193 | 0.405 | 0.536 | 0.002 | 0.434 | 0.449 |
| 10 % absent | 0.575 | 0.641 | 0.774 | 0.005 | 0.651 | 0.679 |
| 30 % absent | 0.917 | 0.921 | 0.953 | 0.842 | 0.845 | 0.941 |
| a 3 % partner, bound in 20 % | -0.001 | 0.248 | 0.230 | 0.001 | 0.238 | 0.281 |
| a 3 % partner, bound in 50 % | 0.014 | 0.214 | 0.302 | 0.000 | 0.207 | 0.258 |
| a 7 % domain turned by 10° | 0.001 | 0.240 | 0.569 | 0.000 | 0.237 | 0.241 |
| a 7 % domain turned by 15° | 0.382 | 0.496 | 0.765 | 0.006 | 0.492 | 0.493 |

With `sym_expand` a particle is counted in a state when any of its copies is classed so. What the comparison shows:

- **Masked Class3D with subtraction is the tool for a small, known region.** It is within 0.05 of the Bayes
  classifier given the true maps at the same poses on every case: what limits it is the precision of the consensus
  poses, not the classifier. With the true poses the same Bayes classifier reaches 0.78 to 0.92 on the domain cases;
  a sub-degree pose error of the whole particle is large next to the difference of a 3 to 7 % region.
- **Subtraction matters.** With the mask but `subtract` off the scores fall and the runs become unstable (partner in
  20 %: $-0.002$ against 0.248; turned by 10°: 0.000 to 0.226 between seeds against 0.240).
- **A particle of higher symmetry refined in C1** may have its odd region aligned at another symmetry copy (8 to 62 %
  of the asymmetric state's particles here). Classifying the copies (`sym_expand`) recovers most of it.
- **HeteroRefine does not find small masked differences.** Started from $K$ copies of the consensus, it stayed at
  ARI 0.006 or below on every case but the 30 % domain (0.842), and also on a 5° turn of the domain. Given the focus
  mask as its refinement mask it does no better (0.009 to 0.668), because the same mask then also drives the
  alignment, and the region alone cannot align the particle. Its own half-set check reports these splits as noise.
  Use HeteroRefine for large differences, for junk removal with decoy references, and for states that need their own
  poses; use masked Class3D for a region.
- **No heterogeneity**: on a one-state control (K 2), masked Class3D split off 2 to 3 % of the particles as a false
  class; classified again from each half set alone with its own consensus, the split did not come back (ARI 0.002).
  RELION 4.0's masked classification without alignment (Kimanius et al. 2021) on the same particles, mask and
  consensus was level with masked Class3D where the region was large or moved far (10 % domain 0.601, 30 % 0.941,
  15° 0.477) and emptied one class to 0.6 to 1.5 % of the particles on the 5 % domain, both partner cases, the 5° turn
  and the control.

On public data:

- **EMPIAR-10076** (bacterial ribosome assembly intermediates; 80,509 particles with five published classes of 1.8 to
  37 %, published consensus poses, K 5): Class3D without a mask agreed best with the published classes (ARI 0.759),
  with a mask on the varying region 0.720, Modes3D clusters 0.671, HeteroRefine 0.658, RELION 4.0 with the mask 0.711.
  The 1.8 % class was found (recall 0.92) but merged with others by Class3D, and missed by HeteroRefine (recall 0.01).
  Where the classes differ by whole regions, the mask adds little.
- **EMPIAR-10180** (pre-catalytic spliceosome, 139,715 particles, K 3, a mask on the SF3b region): no per-particle
  labels are published. Class3D's classes reproduced in both half sets and followed the published latent coordinates
  of the particles best (unmasked); HeteroRefine with the mask gave classes that carry no more of that information
  than their sizes.

## The algorithm

Class3D:

1. Read the consensus poses and half sets and load the particles (the images of every 3D job: [[refine3d]]); the
   alignment reads them through a soft circle 1.5 times the particle radius. The poses of a re-centring Subtract job
   are moved into its region's frame, as LocalRefine does ([[localrefine]]).
2. Iterate on a small box whose Nyquist frequency is just beyond `res_a`: the E-step uses nothing finer.
3. Start: variability labels (above), random subsets, or the consensus map low-passed to `res_a` with independent
   noise per class. A start from labels begins with one M-step; a start from maps begins with a first noise estimate.
4. Iterate up to `n_iter` times: E-step (log-likelihoods against the references without each particle's fold, fold by
   fold; posteriors, noise spectrum, class priors $\pi_k$ = the mean assignment), M-step (two half maps per class, a few classes per pass so the GPU holds one or two classes at a time,
   references filtered with $T_{reg}$ and masked). Stop when fewer than 1 % of the particles change class (0.5 % without `loo_folds`), the
   temperature is 1 and at least 3 iterations ran.
5. Final half maps of every class at the working box; the corrected FSC in a sphere, the map FSC-weighted; per class a
   solvent mask, the set of FSC curves, the directional FSC and, with `sharpen`, sharpening and local resolution.
6. `split_merge`: merge / split moves, each a new EM from the moved labels, kept when the held-out log-likelihood
   rises.
7. `check_halves`: classify each half set again on its own and correlate their class differences (below).

HeteroRefine:

1. Read particles and poses; build the references (maps resampled to the working box, decoys, amplitudes matched
   between 2 and 1 times `res_start_a`, without poses then each scaled on the particles it wins, repeated maps with
   noise), each low-passed to `res_start_a`. With `start`
   classes (auto: $K$ copies of one map with poses from a job), the classes instead start from a Class3D
   classification at the poses, its maps low-passed to `start_res_a`, and the refinement begins there.
2. `global_search` (on; start references only): every particle searches all orientations against every class at
   `global_res_a` and starts in the class it fits best; this is needed when the references are in different frames
   (separate ab initio runs).
3. Refine with $K$ models for `n_iter` iterations: local search per class, class choice (hard; or soft, with a
   temperature that starts where the typical particle is about 60 / 40 and falls over the first half of the
   iterations to 2 against the full log-likelihood), merging of tiny classes, per-class solvent masks (`mask`).
4. With start classes and `final_classes`, the start classification's classes, maps and the input poses are kept
   (a Class3D partition at the refined poses, chosen by held-out fit, was worse on every benchmark run where it won).
   Its half sets were assigned against shared references to `start_res_a`, so the record calls the class FSCs
   selection-dependent; with `drop_frac`, a view limit or a set `mask` the step is not applied.
5. Per class: half maps, the corrected FSC in its mask, the set of FSC curves, and the half-set reproducibility of the
   class differences. With `class_refine_iters`, each class is then refined alone at its own resolution.

## In the code

The reference filter: look for the factor 2 of the full set's SSNR (a half-set reference would use 1).

{{code celeris.class3d._ssnr_filter}}

The whole classification. The nested functions carry the steps: `variability_labels` (the residual store in half
precision, the power iteration with `ci` the coefficients and `acc` the reconstruction from them), `estep` (the
log-likelihood `-ll_scale * d2` per class with the half-plane weight in `isig`), `mstep` and `backproject` (half maps
per class, solved, `make_ref`), and the loop with the temperature `T` and the stopping rule.

{{code celeris.class3d.classify}}

The mixture that cuts the variability coordinates: `fit` is the EM of extreme deconvolution, `Sv` is $V + N_i$, `b`
the posterior mean of a row's true coordinate, `V` the shared spread. The first start is k-means' best partition;
another replaces it only when it is better by `TIE_NATS` (10) in log-likelihood, so near-tied optima of a cloud
without groups do not flip with GPU rounding.

{{code celeris.class3d.mixture_starts}}

Starting classes that are too small, or empty in one half set, are filled from the nearest rows:

{{code celeris.class3d.reseed_small}}

The test that the classes are in the data: each half set classified on its own, each half's class maps minus their
mean, correlated with the other half's and matched by the Hungarian assignment.

{{code celeris.class3d.half_reproducibility}}

HeteroRefine's decoy reference: phases randomised beyond `res_a`, the soft sphere, then each shell's amplitude put
back (without that step the decoy's core came out 1.7 times too strong and caught the strongest particles).

{{code celeris.jobs_hetero.decoy_map}}

## Settings

Class3D:

| Setting | Default | What it changes |
|---|---|---|
| `n_classes` | 4 | $K$. More classes than states gives classes split by noise; check them with `check_halves`. |
| `res_a` | 8 | E-step resolution (Å). Finer compares more detail but more noise per particle; the maps are reconstructed to the full resolution regardless. |
| `init` | variability | variability (above), random (random subsets) or consensus (the consensus map plus independent noise per class). On a simulated 30 / 70 mixture at three noise levels, variability put 0.98 / 0.93 / 0.85 of the particles in the right class, against 0.97 / 0.83 / 0.59 for random subsets and 0.98 / 0.94 / 0.90 for an E-step against the true maps (3 seeds). |
| `var_res_a` | 20 | The variability start finds its components from the frequencies to this resolution only (Å), so a state held by few particles is not lost among the noise's directions; the E-step stays at `res_a`. 0, or a value not coarser than `res_a`: the start over `res_a`. Simulated mixtures of 40,000 particles at SNR 0.01, ARI (mean of 3 seeds), 0 against 20: 50 / 50 0.755 against 0.799, 80 / 20 0.605 against 0.815, 95 / 5 0.000 against 0.643, 60 / 30 / 10 0.208 against 0.596; EMPIAR-10076 against its five published classes 0.687 against 0.740, in the same job time. |
| `loo_folds` | 8 | Each particle compared with references made without its fold of the particles (0: with every particle). With `diff_filter`, ARI mean of 3 seeds on simulated mixtures at the true poses, before / after: 50 / 50 0.799 / 0.811, 80 / 20 0.815 / 0.827, 95 / 5 0.643 / 0.822, 60 / 30 / 10 0.596 / 0.645; two held-out mixtures 0.448 / 0.607 and 0.347 / 0.793; EMPIAR-10180's classes follow cryoDRGN's latent coordinates more closely (held-out kNN accuracy above the largest class's share 0.41 -> 0.48, 2 seeds); EMPIAR-10076 against its five published classes 0.758 -> 0.747 (4 seeds: two starts merge its 1.8 % class). With the folds the classification stops when fewer than 1 % of the particles change class. Not with a focus mask. |
| `diff_filter` | on | Class references as the classes' mean plus each class's difference filtered by that difference's half-set FSC (above). Not with a focus mask. |
| `split_merge` | 0 | Up to this many merge / split moves after the EM (3 or more classes), each kept only when the particles fit better held out. EMPIAR-10076 with 2: 0.825 (3 seeds; the merged 1.8 % class recovered); EMPIAR-10180 with 2: further from cryoDRGN's latent coordinates (0.37 against 0.49) at about twice the time. |
| `reg_t` | 4 | $T_{reg}$: larger keeps more detail in the references and overfits small classes more. |
| `n_iter` | 25 | At most this many iterations; a run usually stops earlier, when fewer than 1 % of the particles change class (0.5 % without `loo_folds`). |
| `soft` | off | Off: each particle in its best class; on: weighted by its posterior. Posteriors are written either way. |
| `mask` | (none) | Focus mask (a MaskCreate job or .mrc): only that region is compared. Empty: the whole particle in a soft sphere. |
| `subtract` | on | With a mask: the consensus outside the mask is removed from each particle first. Turn it off for particles that are already subtracted (a Subtract job). |
| `sym` | C1 | Point group imposed on every class map. |
| `sym_expand` | (none) | Classify every symmetry copy of every particle in C1 (then `sym` must be C1): one row per copy. |
| `check_halves` | on | Classify each half set alone too and test whether the class differences come back (about twice the time). |
| `classes` | (all) | From a classification job: only the particles of these classes (1-based). |
| `reference_class` | 0 | When the reference job has several class maps: which is the consensus (1-based); 0: the class most particles are in. |
| `max_res_a` | 0 | Finest resolution loaded and of the final maps (Å; 0: Nyquist of the particles). |
| `diameter_a` | 0 | Particle diameter for the sphere mask (Å; 0: from the extraction). |
| `seed` | 0 | Random seed of the start, the noise and the half split when the poses have none. |
| `sharpen`, `local_res`, `mtf`, `mtf_apix` | on, on, (none), 0 | Sharpen each class's half maps with the job's own mask and compute their local resolution ([[sharpen]]); the detector MTF and its pixel size for the sharpening. |
| `keep_duplicates` | off | Keep particles picked twice. Pairs in different half sets inflate the FSC. |
| `helix`, `helical_rise_a`, `helical_twist_deg`, `helical_sym`, `helical_outer_a`, `helical_z_percentage`, `helical_classes`, `helical_class_window_a` | 0, 0, 0, C1, 0, 0.3, filament, 0 | Classification of filament segments with a helical symmetry imposed on every class (the user's, or that of a HelicalIndex or HelicalSearch job given as `helix`); `helical_classes` sets the unit that gets a class: a whole filament, a window along it, or a segment ([[helicalsearch]]). |
| `gpus`, `scratch` | auto | The GPUs used and whether the particle stacks are copied to the scratch disk. |

HeteroRefine (the refinement core's other settings are those of [[refine3d]]):

| Setting | Default | What it changes |
|---|---|---|
| `references` | (none) | One map per class (`12`, `25:2`); repeat a map for several classes; `decoy` adds a junk class. |
| `start` | auto | classes (start from Class3D at the poses), references (the maps as given) or auto (classes when every reference is the same map and the poses come from a job). |
| `start_res_a` | 8 | With start classes: the classification's E-step resolution and the refinement's first resolution (Å). |
| `class_prior` | on | With start classes: the classes' populations as the prior of each particle's class. |
| `final_classes` | on | With start classes: the start classification's classes and the input poses are kept at the end (not the refinement's). |
| `global_search` | on | The first iteration searches all orientations per class (needed for references in different frames). |
| `global_res_a` | 15 | Resolution of that search (Å). |
| `res_start_a` | 20 | First alignment and comparison resolution (Å). |
| `n_iter` | 12 | Iterations. |
| `n_local` | 1 | Local search half-width: $(2n+1)^2$ tilts times $(2n+1)$ in-plane angles per iteration. |
| `min_step_deg` | auto | Finest angular step ([[refine3d]]). With several models the pose posterior is not measured, so auto keeps 0.5° in the classification; it can go finer only in the per-class refinement (`class_refine_iters`). |
| `soft` | off | Posterior-weighted classes, tempered: the final posteriors are proportional to $\exp(\ell / 2)$ of the log-likelihood $\ell$, softer than the full likelihood would make them. |
| `mask` | auto | auto (a dynamic solvent mask per class), static, none, or one mask job for all classes. This mask is also the alignment mask: a focus mask here makes the region align the particle. |
| `decoy_res_a` | 30 | The resolution beyond which a decoy's phases are randomised (Å). |
| `check_halves` | on | Half-set reproducibility of the class differences, from the job's own half maps. |
| `class_refine_iters` | 0 | After the classification, refine each class alone for this many iterations at its own resolution. 0: off. |
| `search_new` | off | Particles without a pose in the poses job join, with poses from the global search. |
| `sym`, `drop_frac`, `seed` | C1, 0, 0 | Point group; share of worst-fitting particles left out of each reconstruction; seed of the noise added to repeated references. |
| `particle_scale`, `subpixel` | off, off | Off here: with decoy classes a per-particle scale let the decoys take a real class's particles. |
| `helix`, `helical_*` | (none) | Helical classification: every class its own screw symmetry ([[helicalsearch]]). |

## Reading the results

- **The class table**: particles and share per class, `confident` (posterior above 0.9), the histogram of the largest
  posterior, and the corrected solvent-masked resolution. A small class reads worse simply because it has fewer
  particles: compare classes by their maps and by the resolution at equal particle numbers.
- **Reproducibility** (`check_halves`): for each class the correlation $r$ between the two half sets' own class
  differences. A real difference comes back in both halves; a split of one population by noise does not. Simulated
  30 / 70 two-state sets gave $r$ 0.72 ($K = 2$), or 0.68 plus three noise splits at 0.11 to 0.13 ($K = 4$); without
  a second state 0.00 to 0.06. Classes with $r$ below 0.3 are flagged; when fewer than two classes pass, or when the
  job keeps two classes but a half set on its own keeps only one, the job warns that the classes are noise. The limit
  0.3 is an empirical rule placed between these simulated one-state and two-state values; it is not a calibrated
  significance test, and weak real differences can read below it.
- **The check and the mask.** With a focus mask and `subtract` on, both half runs subtract the same consensus, made
  from all particles, so their agreement is not fully independent and can read high for a split that a truly
  independent test rejects. To test a masked result, refine and classify each half set from its own consensus, or
  repeat the job with another seed and compare.
- **HeteroRefine's check** is computed from its own half maps (each half set is classified against its own
  references) beyond the start resolution, with no extra run; decoys are left out of it. On a simulated C4 particle
  (8,000 particles, 30 % without its four ligands) it read $r$ 0.61 at SNR 0.1 and 0.33 at SNR 0.02, and 0.00 on a
  one-state set of the same size, where the job warned.
- **Median largest posterior** below 0.6 means the classes are hardly distinguishable at this resolution or in this
  mask. High posteriors alone prove nothing: hard classification makes them high even for noise splits.
- **Figures**: map_views.png (projections and sections per class, not masked, with each class's mask outlined;
  map_views_masked.png the class maps multiplied by their masks), progress.png (populations per iteration, changes,
  posterior histogram), fsc.png (the largest classes), views_classes.png and classNN_angdist.bild (views per class: a
  class made of one view direction is a view, not a state).
- **Cleaning or splitting.** On INX-6 (EMPIAR-10291, C8, 99.6k particles), Class3D at fixed poses ($K = 4$, 6 Å) split
  off two weaker classes; refining without them (26 % of the particles) gained 0.15 Å in the map-model FSC at 0.5
  against PDB 6KFH, while the best class alone was worse than all particles. HeteroRefine with alignment on the same
  set gave no useful classes. Keep good classes together and refine them; drop the bad ones.

## Pitfalls

- **Classes from noise**: every classification returns $K$ classes. Trust a class when it reproduces in the half sets,
  when its map shows a difference that makes sense, and when it is not one view direction.
- **The class FSC is selection-dependent**: both half sets were assigned against one reference per class, so a
  class's half maps are not fully independent of that choice. Refine the chosen particles again ([[refine3d]]) for
  the resolution to report.
- **A `mask` in HeteroRefine** is used for alignment too; for a small region, use Class3D with the mask instead, or
  the experimental `focus_mask` (below).
- **A small region without a mask, or without subtraction**: the classification follows larger variability elsewhere
  (Figure 1) and can freeze on a split of the noise.

## Focused multi-model refinement

This mode is experimental. Its classification passed an acceptance on simulated and EMPIAR data (below); its in-job
half-set check is a diagnostic, not a validation, and is not measured when symmetry copies are registered between the
half sets (`relax_sym`).

Class3D with a focus mask keeps every particle at its consensus pose. Two errors of that pose then decide the class
for it: a particle aligned to another symmetry copy of a nearly symmetric complex has its region outside the mask,
and a particle left in a wrong orientation by the consensus refinement is compared with the wrong part of the map.
Multi-model refinement with a `focus_mask` re-aligns the particles while it classifies them and still compares the
classes only inside the mask. Each class's reference is its own map inside the focus mask and the classes' mean
outside it, so the whole particle sets the pose while the region alone sets the class; `mask` stays the alignment
mask. Start it from the classes of a focused Class3D (`references` such as `12:1`, `12:2`), with `global_search` off,
`res_start_a` near the Class3D's resolution, `prior_deg` and `prior_a` to keep the poses near the consensus,
`relax_sym` set to the symmetry the complex nearly has (the user's choice, never applied unless the user states it), and `rescue_iters` to
search the worst-fitting particles again over all orientations.

On particles simulated from PDB 6CVM (a D2 tetramer, 465 kDa) and PDB 4YG2 (an asymmetric complex, 374 kDa), 50,000
per set with the spectral SNR and views of EMPIAR-10204 and poses from a consensus refinement, it raised the adjusted
Rand index over a focused Class3D (with `sym_expand` D2 where the complex is D2) on every set: a domain of 5 % of the
mass absent in half the particles 0.536 to 0.563, 10 % 0.774 to 0.848, a 3 % partner bound in half 0.302 to 0.396,
a 7 % domain turned 10° 0.569 to 0.687 and 15° 0.765 to 0.817, 10 % absent from the asymmetric complex 0.835 to 0.947
(there the rescue searches re-aligned most of the 7 % of particles the consensus had left more than 20° off). On
EMPIAR-10076 against its five published classes it reached 0.732 against 0.720 for the focused Class3D; the Class3D
without a mask reached 0.759 there, because those classes differ in whole regions.

Its run takes 4 to 7 times as long as the focused Class3D it starts from, measured on the same GPU model (simulated
sets 3.7 to 5.2 times, EMPIAR-10076 7.0, EMPIAR-10180 4.7): the copies of the symmetry are searched, and the rescues.
It needs the whole data set: on each half of the simulated sets alone (25,000 particles) it was no better than the
focused Class3D (5 % domain 0.508 against 0.539, 10° turn 0.530 against 0.569).

On data with one state it still splits the particles: on a simulated set of the D2 tetramer alone (50,000
particles, two classes asked for) it made classes of 60 % and 40 %, and of 64 % and 36 % (two seeds; a focused
Class3D: 98 % and 2 %). The job's half-set check, a diagnostic, can tell such a split from a real one only in the
shells where the two half sets share nothing but the data. Both half sets start from the same references, and the first iteration
compares the particles with them out to $1.15 \cdot f \cdot box / res + 3$ shells ($f$: `align_res_factor`, $res$:
`res_start_a`); a `global_search` compares them out to $box / res$ at its resolution; and with `relax_sym` each
iteration turns the second half set into the first one's frame by the symmetry copy under which the two agree best,
compared over every shell to the classes' resolution. A split by noise inherits the shared pattern, or is selected
for agreement, at every frequency so compared. The check cuts each half set's classes, less the mean of that half's
classes (decoys left out), to the shells beyond all of these (2 shells of margin) up to the classes' resolution,
multiplies them by the focus mask grown by 2 pixels with a soft edge, and correlates them with the other half's.
Masking before cutting the band would carry a shared coarse difference into the band: in a simulation with a
difference shared below `res_start_a`, the correlation read 0.96 to 0.97 with the mask applied first and −0.02 to 0.02
with the band cut first (a real difference: 0.83 to 0.86).

With `relax_sym` no shell is left, so the summary reads "not measured, symmetry registered between halves" with no
verdict (`split_reproduced` empty), and the job's first warning says that the split may be noise; on the simulated D2 sets, the one-state set among them, the check measures
nothing. Without `relax_sym`, on the simulated asymmetric complex at 2 Å per pixel from a 6 Å start (a band of 4.7 to
4.2 Å), it read $r$ 0.59 on both seeds; below 0.3 the summary says the split is not reproduced (`split_reproduced`
false) and the first warning says that the split may be noise. A one-state control without `relax_sym` has not been
measured. The split is likewise not measured when the particles hold nothing beyond those shells (EMPIAR-10076,
6.55 Å Nyquist), when a class ends with almost no particles, or when no iteration ran after the start (`n_iter` 0:
both half maps are still the starting references). The half-set check of the focused Class3D the
`references` come from is then quoted as that job's verdict on its own partition, not as one on this result: the
refinement may change the partition (on EMPIAR-10076 the focused Class3D reproduced all five classes on both seeds).
In every case the classes are kept as they are. Images re-centred on a region away from the box centre by a
re-centring Subtract are refused in this mode; Class3D classifies those.

## References

{{refs scheres2012a scheres2012b punjani2017 tagare2015 punjani_fleet2021 bovy2011 kimanius2021}}
