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

{{demo classes3d "How a 3D classification decides. In the sample, half of the 300 simulated pictures show the whole beta-galactosidase (PDB 5A1A) and half show one in which half a chain is missing. Computed in your browser. Both maps are viewed from the direction of the picture. Where the two views differ, every pixel of the picture votes: blue for map 1, orange for map 2. The sum of the votes decides how much of the picture goes into each map; in the first rounds the votes count for less, so that chance does not decide. The picture is shown without its coarsest and finest detail, as it is compared. The directions are known to within a few degrees, as after a refinement. Class3D starts by default from the main differences it finds between the pictures; the figure uses a random split."}}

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
it best. Class3D keeps each particle at the pose it comes with, the pose of a consensus refinement, and only chooses
the class (the maximum-likelihood classification of Scheres 2012, without alignment); HeteroRefine also refines each
particle's pose in every class (heterogeneous refinement, Punjani et al. 2017). This page describes Class3D step by
step; what HeteroRefine does with the same machinery, and when to use it, is in its own section below. Each image $x_i$ is a projection of one of $K$ unknown maps $V_1 \ldots V_K$, which one being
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
  little more than with the others. Hard classification can therefore freeze a first partition: a population with no
  heterogeneity at all can still end in $K$ stable, plausible-looking classes with confident posteriors. References
  made without the particle reduce this (`loo_folds` below), and since the main run cannot tell, a test on separate
  particles is run (`check_halves` below).

## The model

### The score of one particle against one class

In Class3D the pose $(A_i, t_i)$ of every particle is the consensus one. Over the
frequencies $f$ up to the E-step resolution `res_a`, with the particle's CTF $c_i$ ([[ctf]]), its projection operator
$\mathcal{P}_{A_i}$ ([[projection]]) and a noise power $\sigma^2(f)$ per shell:

$$\ell_{ik} = -s \sum_f h_f\, \frac{|x_i(f) - c_i(f)\, e^{-2\pi i f \cdot t_i}\, \mathcal{P}_{A_i}[V_k](f)|^2}{\sigma^2(f)}$$

$h_f$ is the half-plane weight (the $k_x = 0$ column holds each frequency and its mate, so it counts half) and $s$ the
share of the box inside the particles' soft circular mask: masked images hold only that share of independent Fourier
coefficients, and without $s$ the posteriors would be far too confident. The posterior over the classes, with class
priors $\pi_k$ and a temperature $\tau$:

$$p_{ik} = \frac{\pi_k\, \exp(\ell_{ik} / \tau)}{\sum_l \pi_l\, \exp(\ell_{il} / \tau)}$$

### One particle through an iteration

Figure 1 follows one particle image through a small simulated classification with three classes. In every iteration
the same five steps are applied to every particle:

1. **Project.** Each class reference is projected in the direction of the particle, shifted to where the particle
   sits in its image and multiplied by the particle's CTF (panel a: the image, and the three references seen from its
   direction).
2. **Score.** The squared difference between the image and each projection, summed over the frequencies up to `res_a`
   and divided by the noise power of each frequency, is the log-likelihood $\ell_{ik}$ above. Only the differences
   between the scores of the classes matter: whatever is equal for all classes cancels in the posterior (panel b
   shows each score less the best one).
3. **Weigh.** The scores, the class priors and the temperature give the class probabilities $p_{ik}$. The weight of
   the particle in the next map of class $k$ is $p_{ik}$ while the temperature is above 1, or always with `soft`;
   otherwise it is 1 for the class with the largest $\ell_{ik} + \log \pi_k$ and 0 for the others (panel c).
4. **Insert.** The image, multiplied by its CTF and shifted back, is inserted at its pose into the half map of every
   class in which its weight is above 0.001, with that weight, in the half set the particle belongs to
   ([[reconstruct]]).
5. **Rebuild.** The two half maps of each class are solved and combined into the reference of the next iteration
   (next section), and the noise spectrum and the class priors are updated.

{{figure class3d-estep "One particle through the iterations of a 3D classification. Simulated: 3,000 projections of three maps (a core with a small domain, without it, with the domain elsewhere; 50, 30 and 20 % of the particles) at random orientations, box 32 at 6 Å per pixel, white noise with the standard deviation of the projections, no CTF, poses known, compared to 16 Å, started from random subsets, each class compared as its own filtered map (no held-out folds, no difference form). The projections, the half-map reconstructions and the reference filter are the program's; the classes are numbered by the state they end with. a: the particle, of the third state, low-passed to 16 Å as it is compared, and the final class references seen from its direction, with its final log-likelihood $\ell$ for each class less the best. b: these scores at every iteration. c: its weight in the next map of each class. d: the share of the particles in each class (dotted: the true shares) and the share in the class of their state (dashed)."}}

In the figure the particle belongs to the smallest state. At the first iteration the three references are averages of
random thirds of the particles and differ by noise, so its scores differ by little, and with the temperature of a
random start (2.0 here) it is shared: 30 % goes into class 1, 64 % into class 2 and 6 % into class 3, the class that
will hold its state. As the references sharpen from one iteration to the next, its score for class 3 becomes the best;
from the fourth iteration on practically all of it goes into class 3, and at the end its log-likelihoods for classes 1 and
2 are 30.0 and 24.7 below that of class 3. Panel d shows the same for all particles: after 11 iterations the class
sizes are those of the three states, and 99.1 % of the particles are in the class of their state. The figure starts
from random subsets so that the iterations have work to do. One of seven random starts of this set ended with two
states mixed in one class (67 % of the particles in the class of their state): the start decides more than the
iterations do, which is why Class3D does not start from random subsets by default (below).

### The class prior, the temperature, hard and soft

The **class prior** $\pi_k$ is the share of the particles (of their weights) that class $k$ received in the previous
iteration; all classes start equal, and a small constant keeps an emptied class above zero. With the prior, a particle
whose scores hardly differ goes to the larger class, which is right when the classes are populations of whole
particles: a class that holds 2 % of the particles should receive few of the undecided ones. It is wrong for symmetry
copies: a partner bound at one of $n$ sites is present in one copy in $n$, and the populations then pull the rare
copies into the large class. `class_priors` therefore has three values: on, off (every class equally likely before
the data) and auto, the default, which is off when the rows are symmetry copies (`sym_expand`, the poses of a
symmetry expansion job, or the copies written by a symmetry-expanding Subtract) and on otherwise.

**Hard or soft.** By default (`soft` off) each particle goes into its best class only; soft assignment weights it into
every class by $p_{ik}$ (weights of 0.001 or less are not inserted). From starts whose classes differ by
noise only (random subsets, consensus plus noise) the first iterations are kept soft by the temperature: $\tau_0$ is
chosen so the typical particle is about 60 / 40 between its two best classes, and $\tau = \tau_0^{1 - u}$ falls to 1
over the first half of the iterations ($u$ the fraction of that half done). From the variability start the temperature is 1 from the first iteration: the starting classes already
differ by more than noise. The probabilities written for every particle (`prob_1` to `prob_K`) and its final class are computed from the
scores of the last E-step at temperature 1, with the class priors as updated after that E-step, whether the maps were
made hard or soft.

The noise spectrum $\sigma^2$ is the residual power against each particle's best class, re-estimated every iteration.

### The class references

Three forms of reference are used, each built from the two half maps of a class.

**The class's own map.** Each class is reconstructed as two half maps from the particles' gold-standard halves ([[fsc]]);
the reference is their average, filtered shell by shell with the class's own half-map FSC and a regularisation
parameter $T_{reg}$ (`reg_t`; Scheres 2012), the FSC clipped to the range from 0 to 0.999:

$$\hat{V}_k(q) \leftarrow \hat{V}_k(q)\, \frac{T_{reg}\, \mathrm{SSNR}}{1 + T_{reg}\, \mathrm{SSNR}}$$

$$\mathrm{SSNR} = \frac{2\, \mathrm{FSC}}{1 - \mathrm{FSC}}$$

$T_{reg} = 1$ is the Wiener filter; larger values trust the data more, with more detail and more overfitting of small
classes. The default is 4, the value RELION uses for 3D classification. The reference is then multiplied by the
particle sphere, and by the focus mask when one is given.

**References without the particle** (`loo_folds`, 8 folds by default; without a focus mask). A particle
that is part of the reference it is compared with fits that reference by its own noise as well, which favours the
particle's current class. The particles are therefore split into `loo_folds` random folds (every copy of one image, such
as a symmetry copy, in the same fold), and a particle of fold $f$ is compared with references reconstructed without
fold $f$ (its half set's map without the fold, averaged with the other half set's map). Only the reconstruction
leaves the fold out: the FSC filters and the class weights with which the reference is composed are those of all
particles, and a start from given maps has no fold references in its first E-step.

**The class-difference form** (`diff_filter`, on by default; without a focus mask). Each class reference is the classes' mean $\bar{V}$, weighted by their particles and filtered by its half-set FSC as above,
plus the class's difference from that mean, filtered by the half-set FSC of the difference:

$$V_k^{ref} = F_{\bar{V}} \bar{V} + \frac{2 FSC_{\Delta k}}{1 + FSC_{\Delta k}} (V_k - \bar{V})$$

Here $FSC_{\Delta k}$ is clipped to the range from 0 to 0.999 (a negative or undefined value counts as 0, so the
weight is never negative), and a class whose reconstruction weights sum to less than 1 has no reference. Noise that one class reference has and the others have not enters every comparison at every frequency, while the
classes differ at few of them; the filter keeps a difference only where its two half sets agree. On a simulated
two-state mixture (40,000 particles, SNR 0.01, at the true poses; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/hetero-testbed.md)) one E-step against the true maps classifies as the
Bayes classifier does (the **adjusted Rand index**, ARI, measures the agreement of two partitions: 1 for
identical, 0 for the agreement of chance; ARI 0.855 against 0.854), one against references rebuilt from the true labels with the particle
inside them 0.938 (its own noise), without it 0.755. With a focus mask both forms are off and the reference is the class's own map: inside a small mask a particle's
share of its own reference is small.

**Merge and split moves.** After the
EM, `split_merge` (off by default) tries up to that many moves: the two classes that cost least to merge become one and the class whose own
variability coordinates hold two populations (by BIC) is split in two; the EM runs again from there and the move is
kept only when the particles' log-likelihood against references without them rises.

### The start: classes from the main directions of variability

The classes must begin different, and how they begin decides much of the result (Figure 1). With `init` variability,
the default, the starting classes come from the data: the particles are clustered along the main directions in which
they differ from the consensus map $C$. Those directions are the leading eigenvectors of the covariance of the
density, estimated from the second moments of the particle images (Katsevich et al. 2015, Andén and Singer 2018), as
in [[modes3d]]. The start has seven steps.

**Step 1: Residuals.** Every particle's residual against the consensus, with a least-squares scale $s_i$, is computed
once:

$$r_i = x_i - s_i\, c_i\, e^{-2\pi i f \cdot t_i}\, \mathcal{P}_{A_i}[C]$$

It is whitened by the noise spectrum $\sigma^2$; the real and the imaginary part of each frequency count as two
coordinates. Only the frequencies to `var_res_a` (20 Å) are used, on a small box of their own, while the E-step
later compares the particles to `res_a`. A state held by few particles adds a variance $p(1-p)|\Delta|^2$ ($p$ its
share, $\Delta$ its difference from the mean map) that falls below the main directions of the noise when many
frequencies are included, so the first component found over the whole E-step band can be a direction of noise
alone.

**Step 2: One component by power iteration.** A component $D$ is a map. Each pass applies the second-moment operator of all
particles to $D$, without its diagonal (white noise adds to the diagonal only), and divides the result by one
number per Fourier shell, the mean sampling weight $w(k)$ of that shell. With
$m_i = c_i\, e^{-2\pi i f \cdot t_i}\, \mathcal{P}_{A_i}[D]$
(the component at the particle's pose and shift, with its CTF) and
$u_i = \langle r_i, m_i \rangle / \sigma^2$
(the real inner product, each frequency weighted by $h/\sigma^2$, $h$ the half-plane weight of the $k_x = 0$ column, which the insertion applies as well),

$$D \leftarrow \frac{1}{w(k)} \sum_i \mathcal{P}^T_{A_i}\left[\frac{c_i\, e^{2\pi i f \cdot t_i}}{\sigma^2} \left(u_i\, r_i - \frac{1}{\sigma^2} \left(\mathrm{Re}(r_i)^2\, \mathrm{Re}(m_i) + j\, \mathrm{Im}(r_i)^2\, \mathrm{Im}(m_i)\right)\right)\right]$$

Without its diagonal the operator can have negative eigenvalues; when a pass's result points against its
direction, the iteration is shifted by the size of the result, which keeps it from settling on a direction of
negative variance. Each component starts from several random directions, and the one with the largest variance
beyond the noise runs the remaining passes.

**Step 3: Coefficients.** Each particle's coefficient along a finished component is computed once, by least squares in the
same noise-weighted inner product (pose, shift and CTF in $m_i$ as above):

$$a_i = \frac{u_i}{\langle m_i,\, m_i \rangle / \sigma^2}$$

Its precision, which gives the measurement noise of the clustering below, is the denominator
$\langle m_i, m_i \rangle / \sigma^2$
in the units of the log-likelihood: the half-plane weights count each frequency with its mate, and the factor of
the likelihood that accounts for the masked images' correlated pixels is applied.

**Step 4: Twelve components.** Twelve components are found one after the other. Each is made orthogonal to the consensus
and to the earlier components and is Wiener-filtered like the consensus (a component cannot be finer than the map
it varies), and each residual is deflated by a component once it is found, so the images are read only twice
however many components are computed. A finished component is kept as a real-space map on the small box of the
start, since it is needed only to keep the later ones orthogonal, so the twelve cost little memory.

**Step 5: Which components are clustered.** The first $\min(K - 1, 4)$ components are always used. A later one is used only
when the skewness of its coefficients, of either sign, is more than 5 standard errors ($\sqrt{6 / N}$) from zero: a state held by few particles
puts its particles on one side of the centre, while a direction without a state has a nearly symmetric
distribution. Past the first few components the covariance has many directions of nearly equal variance, so a rare
state need not be among the first $K - 1$: on EMPIAR-10076 (below) the state of 1.8 % of the particles lies on a
later component, and with the first four components only it was split over the other classes (ARI 0.68 to 0.73
against 0.83; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/class3d-variability-components.md)). The rule is a screen, not a significance test: $\sqrt{6 / N}$ is the standard error for
coefficients of one variance, whereas each particle's coefficient carries its own noise (its CTF and view), so on
simulated sets with a focus mask or a realistic spread of defocus some components without a state pass it. On real
data the start can therefore use most of the twelve components, and the results below were measured with that start
(on EMPIAR-10076 the classifications were not worse than with the first components only, above).

**Step 6: Clustering.** The coordinates $a_i$ of all particles are cut into $K$ groups by a Gaussian mixture in which every
row carries its own measurement noise $N_i$ (from its CTF and the noise; extreme deconvolution, Bovy et al. 2011):

$$a_i \sim \sum_k \pi_k\, \mathcal{N}(\mu_k,\, V + N_i)$$

with one intrinsic spread $V$ shared by the classes; $V$ and $N_i$ are diagonal (one variance per component), and
each coordinate is first divided by its standard deviation over the particles. k-means on such coordinates tends
to cut a single round cloud into $K$ pieces of similar size whatever the data hold; the mixture lets the classes
keep the sizes the coordinates show.

**Step 7: No starting class too small.** Any starting class below 40 rows (two half maps of 20; at most the rows
divided by $2K$, at least 2), or below half that in either half set, takes the rows nearest its centre from the
classes that can spare them, so that a class does not start with an empty half map. The floor is a count, not a
share of the rows: a share filled the start of a real state of 0.5 % from its neighbours, so that half of its rows
were wrong. When no class can spare
rows, the class stays as it is. A class that gives rows is protected by its total size only, so it can itself be left
short in one half set, and the classes already refilled are not visited again. The first references are one M-step from these labels.

The other starts are `init` random (random subsets) and consensus (the consensus map low-passed to `res_a`, with
independent noise per class). Their first classes differ by noise only, so their first iterations are kept soft by the
temperature.

**Symmetry copies.** The copies of one particle share the noise of its image, and a screen over rows then passes
components without a state. When the rows are symmetry copies (`sym_expand`, or the poses of a symmetry expansion
job), or when the copies were written as images of their own (a symmetry-expanding Subtract), the start therefore
uses only the first $\min(K - 1, 4)$ components, and such images stay together in one held-out fold (and in one half
set when the poses carry none). With the later components the classifications of the masked test bed below were worse
(two of four cases beyond the spread of the seeds).

### Focused classification

With a focus mask $m$, only the masked region of the references is compared, and
(`subtract`, on by default) every particle first loses the projection of the consensus outside the mask, at its pose:
the signal subtraction of [[subtract]], on the fly. The class maps are always reconstructed from the original, whole
particles. Figure 2 shows why the mask matters when the particles vary in more than one place.

{{figure class3d-masked "Why a focus mask chooses the difference that is classified. 3,000 simulated 2D particles (64 pixels, white noise): a fixed core, an arm at a random position, and in half of them (state B) a small domain inside the mask (orange). Middle and right: the coordinate of every particle along the first principal component of the particles' variability, computed over the whole image and inside the mask only, by true state, and the share of particles right when that coordinate is cut in two. Over the whole image the main variability is the arm; inside the mask it is the domain."}}

### Symmetric particles: copies as rows, or the copy marginalised

**Symmetry expansion** (`sym_expand`, for example D2). Every particle is classified once per symmetry-related pose
$A_i S_j$ ($S_j$ in the group), each copy on its own and in C1 ([[symexpand]]). With a focus mask on one subunit, each
copy looks at a different subunit, so the classes say which subunits are in which state; the table has one row per
copy (column `copy`). A SymExpand job's poses give the same rows, and a symmetry-expanding Subtract gives the copies as images of their own;
in all three cases the start, the folds, the half sets and the class priors treat the rows as copies (above). Symmetry, imposed or expanded, is always the user's
choice: it is never applied unless the user states it.

**Relaxed symmetry** (`relax_sym`, for example D2). For a symmetric particle whose state is asymmetric - one bound
partner, one changed subunit - when the poses put that state at an arbitrary copy (a refinement with the symmetry
imposed, or a C1 refinement that cannot tell the copies apart). Each particle is compared with every class at each of
its symmetry-related poses, and the copy is marginalised: the class's log-likelihood is the log of the mean of the
copies' likelihoods, each copy equally likely before the data,
$$\ell_{ik} = \log \frac{1}{|G|} \sum_{S \in G} p(x_i \mid k, A_i S),$$
not the likelihood of the best copy. The class maps are reconstructed in C1 (`sym` must be C1), each particle at its
most likely copy of its class, and the job's poses are those copies (a LocalRefine anchor is turned with them); the
iterations stop when one measure falls under the convergence share (for each particle the larger of a class change,
counted as 1, and the reconstruction weight whose copy changed; the mean over particles) with the temperature at 1
after at least three iterations, or at `n_iter`. The start is the variability start at the poses as given. Unlike `sym_expand`, which gives each
copy its own class (which subunits are in which state), `relax_sym` gives one class per particle (which state the
particle is in); the two do not go together. `relax_sym` assumes one row per particle and images centred on the
particle. It is refused with helical classes and with `sym` other than C1. (`sym_expand` on poses that are already
expanded is refused as well: such copies are classified as they are, in C1.) What `relax_sym` checks:

- *Refused* (the particles or poses the job uses): rows that are symmetry copies - a SymExpand or SubParticles job, a
  symmetry-expanding Subtract or a classification with `sym_expand`, a copy column, particles imported from a file
  with a copy column (`celCopy`, any copy number), and, when the job runs, a copy column or a particle repeated in the
  rows it loads; images re-centred on a region (a re-centring Subtract, SubParticles); poses in a re-centred region's
  frame.
- *Warned about* (the job runs; summary, run log and job page): any such job further up the chain of the particles or
  the poses - through refinements, selections, 2D classifications, joins, map jobs and imports - as "an ancestor was
  re-centred / symmetry-expanded". A revert of a subtraction restores the original images and frame and is not
  counted, unless it keeps more than one copy per particle.
- *Not detected*: copies or re-centred images that left the project and came back without their record - an export
  to another program or a file edited so that the copy column is gone, then imported.

With `relax_sym` the half-set check is not run: each half set's classification can hold a state at another symmetry
copy, and each class in a frame of its own, so a comparison of the half sets' class maps is no test (the job says
"half-set reproducibility not assessed with relax_sym", whatever `check_halves` and the number of classes).

### Small classes, empty classes and junk

A rare state is the hardest thing a classification is asked for, and several parts of the algorithm exist for it: the
band of the start (`var_res_a`), the later components and their skewness screen, the mixture that lets a class be
small, and the refill of starting classes. The class priors then keep a small class small. On EMPIAR-10076 the class
of 1.8 % of the particles is recovered in every seed (numbers below).

The opposite case is a class that the data do not support. On particles without discrete states (one state, or a
continuous motion) the start finds no second group, and a classification with $K = 2$ can end with one populated
class. On its defaults Class3D does not merge, refill or remove classes after the start (the optional `split_merge`
moves above are the exception). It reports them: every class that ends empty, with fewer than 40 rows (two half
maps of 20), or under 1 % of the rows ($R$ rows: particles, or copies with symmetry expansion) without 40 rows of
posterior $\geq 0.9$ gets a warning of its own (*class 2 ended empty: no second state found in these particles*); a
small class whose rows are held consistently is a state found, whatever the size of the set. The half-set record,
when there is one, lists those classes, and, with more than one class asked for, when fewer than two classes keep a
state of their own the job states
that no heterogeneity was found at this resolution with these settings. A continuous motion is better described by [[modes3d]].

Class3D has no model of junk. Particles that are not the protein are sorted like any others: they may gather in a
class of their own, spread over the classes, or stay with the good particles. On picks that never went through a 2D
classification, 3D classification alone is not a reliable way to remove them; the route for cleaning picks is 2D
classification ([[class2d]]) and a selection. A class that consists of one view direction, or whose map shows no
protein features, is a class to drop.

### The half-set check: do the classes come back?

A classification returns $K$ classes whatever the particles hold, and a split of one population by noise looks
convincing: stable classes, confident probabilities. The test that the classes are in the data uses the two
gold-standard half sets ([[fsc]]), which share no particle (`check_halves`, on by default):

1. Each half set is classified again on its own, with the same settings: its own start, its own references, its own
   noise estimate. No labels, class maps or references of the main classification are used. What the two runs can
   share is what both are given: the consensus map of an `init` consensus start, the consensus that is subtracted
   with a focus mask (unless each half has its own, see "Reading the results"), and the particle sphere.
2. In each half, every class map (in the particle sphere) has that half's mean map subtracted, the mean taken over
   the classes that count in the comparison (below) and weighted by their sizes. What is left is the **class
   difference**: what distinguishes the class from the average particle.
3. Each class of a half run is tied to the job's class that holds most of its particles, when that class also gets
   most of the half class's particles (a one-to-one assignment on the table of shared particles, the Hungarian
   assignment, Kuhn 1955). Each class of the job then has at most one class in each half set, and the class
   differences of these two are correlated over the frequencies to `res_a`: that $r$ is the class's. A class of the
   job with no class in a half set (the half set on its own merged it with another, for example) keeps its row and
   reads "no pair in half set 2", and the job warns that it is not confirmed by independent particles.
4. The job's own null: each half set's particles are split at random into groups of the sizes of its classes, the
   groups' maps are made at the same poses, and their differences are compared as the classes' are. A class
   difference reads **reproduced** at $r \geq 0.3$, **weak** when $r$ is at least 0.1 and at least three times the
   root mean square of the random splits' $r$, and **like the null** otherwise. When fewer than two classes are
   reproduced, the job warns, gives every class's reading and the random splits' level. With two classes the two
   class differences are one map up to sign and scale: the job reports one class difference, not "2 of 2". The null
   is not measured for symmetry copies or helical classes; there a class difference reads reproduced or not
   reproduced. The random splits
   are a correlation for the reading, a diagnostic only: no class, map or filter is chosen by them.

{{figure class3d-halves "The half-set check on the simulated particles of Figure 1 (a) and on 3,000 particles of the first state alone, classified into three classes all the same (b). Each half set of 1,500 particles is classified on its own from a random start. Shown are the class differences (each class map less its half's mean map, low-passed to 16 Å and projected along one axis; blue below, red above the mean), the matched classes of the two halves one above the other, with their correlation $r$ and the class's share of each half set. The classification is the simplified one of Figure 1 (each class's own map as its reference). Three real states come back in both halves; three classes of one state do not."}}

In Figure 3a (computed by scripts/wiki_figures/hetero.py) the three states return in both halves with the same sizes (50 / 50, 29 / 30 and 21 / 20 %) and $r$ of
0.71, 0.51 and 0.64. In Figure 3b the particles are of one state, and each half is still cut into three classes; their
sizes do not agree between the halves (43 / 23, 35 / 50 and 22 / 27 %), their differences are noise, and $r$ is 0.014
or less. In these examples a real difference between particles comes back from separate particles and a split by
noise does not; the limit of 0.3 is empirical, and a weak real state can read below it ("Reading the results").

The check has nothing to compare with one class ($K = 1$). Otherwise it is not run in three cases, and the job says so instead of giving a verdict. It is skipped when the smaller
half set has fewer rows than classes were asked for, or fewer than 40 rows (two classes of at least 20 rows each):
the record then reads that reproducibility was not measured. It is not run with `relax_sym` (above). And it is off
when `check_halves` is off. A class of a half run counts in the comparison only if it holds at least 20 rows. With symmetry copies, every copy of a particle is classified in the half set of its particle.
What the values mean on data with a known answer, and the limits of the check with a focus mask, are under "Reading
the results".

## Which tool for which difference

The tools were compared on cases with a known answer (simulated; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/hetero-testbed.md)) and on a public data set with published classes.
The simulated particles carry the views, defocus values and per-frequency signal-to-noise ratio of a refinement of
EMPIAR-10204 (beta-galactosidase, 4,452 particles); their states are built from the deposited model PDB 6CVM and
differ only inside a mask; 50,000 particles per case; every method starts from one C1 Refine3D consensus of the
particles, so the poses carry realistic errors. Scores are the ARI against the true states, mean of two seeds:

| States (50 / 50 unless noted) | Class3D, no mask | Class3D, mask (subtract on) | Class3D, mask, `sym_expand` D2 | Bayes classifier with the true maps, at the consensus poses |
|---|---|---|---|---|
| a domain of 5 % of the mass absent | 0.193 | 0.405 | 0.536 | 0.449 |
| 10 % absent | 0.575 | 0.641 | 0.774 | 0.679 |
| 30 % absent | 0.917 | 0.921 | 0.953 | 0.941 |
| a 3 % partner, bound in 20 % | −0.001 | 0.248 | 0.230 | 0.281 |
| a 3 % partner, bound in 50 % | 0.014 | 0.214 | 0.302 | 0.258 |
| a 7 % domain turned by 10° | 0.001 | 0.240 | 0.569 | 0.241 |
| a 7 % domain turned by 15° | 0.382 | 0.496 | 0.765 | 0.493 |

Every column was measured with the same Celeris code (Celeris jobs on one RTX 4500 Ada
or RTX A5000 GPU; Class3D 33 - 128 s per run). The Class3D columns were measured with every particle inside its
class's reference and without the class-difference form (`loo_folds` 0, `diff_filter` off); with the held-out
references and the class-difference form, the defaults, the classification without a mask read 0.222 and 0.228 (5 % absent), 0.578 and 0.580 (10 % absent), 0.937 and 0.938
(30 % absent) and 0.437 and 0.436 (turned by 15°) on the same particles (two seeds). With a focus mask neither
applies. With `sym_expand` a particle is counted in the rarest class among the classes of its four copies. What the
comparison shows:

- **Masked Class3D with subtraction is the tool for a small, known region.** It is within 0.05 of the Bayes
  classifier given the true maps at the same poses on every case: what limits it is the precision of the consensus
  poses, not the classifier. With the true poses the same Bayes classifier reaches 0.78 to 0.92 on the 5 and 10 %
  absent-domain cases; a sub-degree pose error of the whole particle is large next to the difference of a 3 to 7 %
  region.
- **Subtraction matters.** With the mask but `subtract` off, the partner bound in 20 % of the particles was not found
  (ARI 0.007 and −0.011 against 0.248; in one seed a class of 1.6 % of the particles), and the domain turned by 10°
  in one seed of two (0.000 and 0.226 against 0.240).
- **A particle of higher symmetry refined in C1** may have its odd region aligned at another symmetry copy (8 to 62 %
  of the asymmetric state's particles here); classifying the copies (`sym_expand`) is meant for this case.
  It raised the ARI on the absent and turned domains and on the partner bound in 50 % of the particles, and lowered it
  on the partner bound in 20 % (0.230 against 0.248).
- **HeteroRefine is for different structures.** It starts from $K$ different maps and searches every particle's
  pose against each of them, so it sorts different folds, complexes and contaminants, and removes junk with decoy
  references; for differences within one fold, use Class3D at the consensus poses, masked for a region.
- **RELION 4.0's masked classification without alignment** (Kimanius et al. 2021) on the same particles, mask and
  consensus reached 0.601 on the 10 % domain, 0.941 on the 30 % domain and 0.477 on the 15° turn, and emptied one
  class to 0.6 to 2.6 % of the particles on the 5 % domain, both partner cases, the 5° turn and a one-state control
  (K 2). On that control masked Class3D put 2.1 % and 2.7 % of the particles in a second class (two seeds); its
  half-set check read r 0.02 in both seeds, no class reproduced, and each half set classified from its own
  consensus agreed with the full run at ARI 0.02 and −0.01.

On public data ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/heterogeneity.md)):

- **EMPIAR-10076** (bacterial ribosome assembly intermediates; 80,509 particles with five published classes of 1.8 to
  37 %, published consensus poses, K 5): Class3D without a mask agreed with the published classes with an ARI of 0.830
  (0.829 - 0.830 over three seeds; 180 - 181 s per run with its half-set check on one RTX A6000 GPU); on the same particles
  and poses RELION 4.0 without alignment reached 0.779 (0.727 - 0.824, three seeds). Class3D keeps the 1.8 % class
  (1,449 particles) as a class of its own in every seed (1,363 - 1,403 particles; recall 0.915 at precision 0.956,
  mean of the three seeds).

## The algorithm

Class3D, in the order in which the job runs:

1. Read the consensus poses and half sets and load the particles (the images of every 3D job: [[refine3d]]); the
   alignment reads them through a soft circle 1.5 times the particle radius. The poses of a re-centring Subtract job
   are moved into its region's frame, as LocalRefine does ([[localrefine]]).
2. Iterate on a small box whose Nyquist frequency is just beyond `res_a`: the E-step uses nothing finer.
3. Start: variability labels (twelve components on the band to `var_res_a`, the first $\min(K - 1, 4)$ and the skewed
   later ones clustered by the mixture, small classes refilled; for symmetry copies the first components only),
   random subsets, or the consensus map low-passed to `res_a` with independent noise per class. A start from labels
   begins with one M-step; a start from maps begins with a first noise estimate.
4. Iterate up to `n_iter` times: E-step (log-likelihoods against the references without each particle's fold, fold by
   fold; with helical classes per filament or window, the evidence of the unit's segments combined before a class is chosen, and a filament's segments kept in one fold; posteriors, noise spectrum, class priors $\pi_k$ = the mean assignment, or held equal with `class_priors`
   off, which its default auto chooses for symmetry copies), M-step (two half maps per class, a few classes per pass so the GPU holds one or two classes at a time,
   references filtered with $T_{reg}$ and masked). Stop when fewer than 1 % of the particles change class (0.5 % without `loo_folds`), the
   temperature is 1 and at least 3 iterations ran.
5. Final half maps of every class whose reconstruction weights sum to at least 2 (an empty class has no map) at the working box; the corrected FSC in a sphere, the map FSC-weighted; per class a
   solvent mask, the set of FSC curves, the directional FSC and, with `sharpen`, sharpening and local resolution.
6. `split_merge`: merge / split moves, each a new EM from the moved labels, kept when the held-out log-likelihood
   rises.
7. `check_halves`: classify each half set again on its own, correlate and match their class differences (Figure 3);
   skipped, with a note, when a half set is too small, and not run with `relax_sym`.
8. Warnings: a class that ended empty or nearly so, fewer than two populated classes, classes not reproduced by the
   half sets, a median largest probability below 0.6.

## In the code

The reference filter: look for the factor 2 of the full set's SSNR (a half-set reference would use 1).

{{code celeris.class3d._ssnr_filter}}

How many components the start computes and how many it always clusters:

{{code celeris.class3d.variability_components}}

The mixture that cuts the variability coordinates: `fit` is the EM of extreme deconvolution, `Sv` is $V + N_i$, `b`
the posterior mean of a row's true coordinate, `V` the shared spread. The first start is k-means' best partition;
another replaces it only when it is better by `TIE_NATS` (10) in log-likelihood, so near-tied optima of a cloud
without groups do not flip with GPU rounding.

{{code celeris.class3d.mixture_starts}}

Starting classes that are too small, or empty in one half set, are filled from the nearest rows:

{{code celeris.class3d.reseed_small}}

Whether the class populations are priors (`class_priors`):

{{code celeris.class3d.use_priors}}

A class's score from the scores of its symmetry copies (`relax_sym`: the log of the mean likelihood, not the best copy):

{{code celeris.class3d.copies_loglik}}

The warning for every class that ended empty or nearly so:

{{code celeris.class3d.classes_ended_empty}}

The comparison of the half sets' classifications: each half's class maps less its mean, correlated on the band to
`res_a`, with the $k_x = 0$ plane counted once:

{{code celeris.class3d.half_class_r}}

The test that the classes are in the data: each half set classified on its own, each half's class maps minus their
mean, correlated with the other half's and matched by the Hungarian assignment.

{{code celeris.class3d.half_reproducibility}}

The whole classification is one long function. Its nested functions carry the steps: `variability_labels` (the
residual store in half precision, the power iteration with `acc` the operator applied to the direction and `ci` the
coefficients on the finished direction), `estep` (the log-likelihood `-ll_scale * d2` per class with the half-plane
weight in `isig`), `mstep` and `backproject` (half maps per class, solved, `make_ref`), and the loop with the
temperature `T` and the stopping rule.

{{code celeris.class3d.classify}}

HeteroRefine's decoy reference: phases randomised beyond `decoy_res_a` (`res_a` in the code), the soft sphere, then each shell's amplitude put
back (without that step the decoy's core came out 1.7 times too strong and caught the strongest particles).

{{code celeris.jobs_hetero.decoy_map}}

## Settings

Class3D:

| Setting | Default | What it changes |
|---|---|---|
| `n_classes` | 4 | $K$. More classes than states gives classes split by noise; check them with `check_halves`. |
| `res_a` | 8 | E-step resolution (Å). Finer compares more detail but more noise per particle; the final maps are reconstructed to the loaded resolution (`max_res_a`), on the largest working box the GPU memory allows. |
| `init` | variability | variability (above), random (random subsets) or consensus (the consensus map plus independent noise per class). |
| `var_res_a` | 20 | The variability start finds its components from the frequencies to this resolution only (Å), so a state held by few particles is not lost among the noise's directions; the E-step stays at `res_a`. 0, or a value not coarser than `res_a`: the start over `res_a`. |
| `loo_folds` | 8 | Each particle compared with references made without its fold of the particles (0: with every particle). With the folds the classification stops when fewer than 1 % of the particles change class. Not with a focus mask. |
| `diff_filter` | on | Class references as the classes' mean plus each class's difference filtered by that difference's half-set FSC (above). Not with a focus mask. |
| `split_merge` | 0 | Up to this many merge / split moves after the EM (3 or more classes), each kept only when the particles fit better held out. Needs `loo_folds` and one row per particle; not with a focus mask, an `init` consensus start or helical classes. |
| `reg_t` | 4 | $T_{reg}$: larger keeps more detail in the references and overfits small classes more. |
| `n_iter` | 25 | At most this many iterations; a run usually stops earlier, when fewer than 1 % of the particles change class (0.5 % without `loo_folds`). |
| `soft` | off | Off: each particle in its best class; on: weighted by its posterior. Posteriors are written either way. |
| `mask` | (none) | Focus mask (a MaskCreate job or .mrc): only that region is compared. Empty: the whole particle in a soft sphere. |
| `subtract` | on | With a mask: the consensus outside the mask is removed from each particle first. Turn it off for particles that are already subtracted (a Subtract job). |
| `sym` | C1 | Point group imposed on every class map. |
| `sym_expand` | (none) | Classify every symmetry copy of every particle in C1 (then `sym` must be C1): one row per copy. |
| `relax_sym` | (none) | A pseudo-symmetry of the particle (the user's): each particle at all its symmetry copies, the copy marginalised; class maps in C1 (`sym` C1), one class per particle. Not with `sym_expand` or symmetry copies as input. |
| `class_priors` | auto | The classes' populations as priors $\pi_k$ in the E-step (on), or every class equally likely before the data (off). Auto: off for symmetry copies (`sym_expand`, the poses of a SymExpand job, images written as copies by a symmetry-expanding Subtract), on otherwise; a partner at one of $n$ sites is present in one copy in $n$, and population priors can pull those rare copies into the large class. |
| `check_halves` | on | Classify each half set alone too and test whether the class differences come back (about twice the time). Not run with `relax_sym`. |
| `halves_own_subtraction` | on | With `check_halves`, a focus mask and `subtract`: each half set's check subtracts its own half map of the consensus rather than the consensus of all particles, which holds the other half's noise. Applies when the reference job has half maps for these half sets. |
| `classes` | (all) | From a classification job: only the particles of these classes (1-based). |
| `reference_class` | 0 | When the reference job has several class maps: which is the consensus (1-based); 0: the class most particles are in. |
| `max_res_a` | 0 | Finest resolution loaded and of the final maps (Å; 0: Nyquist of the particles). |
| `diameter_a` | 0 | Particle diameter for the sphere mask (Å; 0: from the extraction). |
| `seed` | 0 | Random seed of the start, the noise and the half split when the poses have none. |
| `sharpen`, `local_res`, `mtf`, `mtf_apix` | on, on, (none), 0 | Sharpen each class's half maps with the job's own mask and compute their local resolution ([[sharpen]]); the detector MTF and its pixel size for the sharpening. |
| `keep_duplicates` | off | Keep particles picked twice. Pairs in different half sets inflate the FSC. |
| `helix`, `helical_rise_a`, `helical_twist_deg`, `helical_sym`, `helical_outer_a`, `helical_z_percentage`, `helical_classes`, `helical_class_window_a` | 0, 0, 0, C1, 0, 0.3, filament, 0 | Classification of filament segments with a helical symmetry imposed on every class (the user's, or that of a HelicalIndex or HelicalSearch job given as `helix`); `helical_classes` sets the unit that gets a class: a whole filament, a window along it, or a segment ([[helicalsearch]]). |
| `gpus`, `scratch` | auto | The GPUs used and whether the particle stacks are copied to the scratch disk. |

HeteroRefine (the refinement core's other settings are those of [[refine3d]]; the core settings that the engine runs
with one model only - density-modified references, local regularisation, several poses per particle, the soft final
iteration, noise per micrograph, particle weights - act only in the per-class refinement after the classification
(`class_refine_iters`) and are refused without it; the Ewald correction is not available with several classes):

| Setting | Default | What it changes |
|---|---|---|
| `references` | (none) | $K$ different maps, one per class (`25:1`, `25:2`); `decoy` adds a junk class; one map given twice is refused unless the classes are helical. |
| `global_search` | on | The first iteration searches all orientations and shifts per class; off only with helical classes. |
| `global_res_a` | 15 | Resolution of that search (Å); it runs at the coarser of this and 0.75 times `res_start_a`. |
| `res_start_a` | 20 | First alignment and comparison resolution (Å). |
| `n_iter` | 12 | Iterations. |
| `n_local` | 1 | Local search half-width: $(2n+1)^2$ tilts times $(2n+1)$ in-plane angles per iteration. |
| `min_step_deg` | auto | Finest angular step ([[refine3d]]). With several models the pose posterior is not measured, so auto keeps 0.5° in the classification; it can go finer only in the per-class refinement (`class_refine_iters`). |
| `soft` | off | Posterior-weighted classes, tempered: the final posteriors are proportional to $\exp(\ell / 2)$ of the log-likelihood $\ell$, softer than the full likelihood would make them. |
| `mask` | auto | auto (a dynamic solvent mask per class), static, none, or one mask job for all classes. This mask is also the alignment mask: a focus mask here makes the region align the particle. |
| `mask_tighten` | off | With `mask` auto: how each class's dynamic mask follows its resolution, as in [[refine3d]]. |
| `class_diff` | off | Each class's reference as the classes' mean plus its difference from the mean filtered by that difference's half-set FSC (Class3D's `diff_filter`); off: the classes' half maps. |
| `limit_tilt_deg` | 0 | View directions searched, as in [[refine3d]] (0: the whole sphere), in each class's frame. |
| `decoy_res_a` | 30 | The resolution beyond which a decoy's phases are randomised (Å). |
| `check_halves` | on | Half-set reproducibility of the class differences, from the job's own half maps. |
| `class_refine_iters` | 0 | After the classification, refine each class alone for this many iterations at its own resolution. 0: off. |
| `search_new` | off | Made on an InitialModel that drew some of its particles: every particle of its input, not only the drawn ones. |
| `sym`, `drop_frac`, `seed` | C1, 0, 0 | Point group; share of worst-fitting particles left out of each reconstruction; seed of the noise added to the references. |
| `particle_scale`, `subpixel` | off, off | Off here: with decoy classes a per-particle scale let the decoys take a real class's particles. |
| `helix`, `helical_*` | (none) | Helical classification: every class its own screw symmetry ([[helicalsearch]]). |

## Reading the results

- **The class table**: particles and share per class, `confident` (posterior above 0.9), the histogram of the largest
  posterior, and the corrected solvent-masked resolution. A small class reads worse simply because it has fewer
  particles: compare classes by their maps and by the resolution at equal particle numbers.
- **Reproducibility** (`check_halves`, Figure 3): for each class the correlation $r$ between the two half sets' own class
  differences, and its reading: reproduced, weak (above random splits of the same half sets into groups of the same
  sizes), like the null, or no pair in a half set. A real difference is expected to come back in both halves and a
  split of one population by noise is not. When fewer than two classes are reproduced, or when the job keeps two
  classes but a half set on its own keeps only one, the job warns. On the mixtures of the heterogeneity [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/heterogeneity.md) (40,000 simulated beta-galactosidase
  particles, SNR 0.01, three seeds) it read 0.36 to 0.49 for both classes of the two-state
  mixtures (50 / 50, 80 / 20 and 95 / 5) and 0.003 to 0.014 on the one-state control, where Class3D had put 8 to 15 %
  of the particles in a second class; it also read 0.24 for a real 10 % state that Class3D had found with a recall of
  0.63. The limit 0.3 is an empirical rule placed between these
  simulated one-state and two-state values, not a calibrated significance test, and weak real differences can read
  below it: such a class reads weak when it is clearly above the random splits of its own job.
  The independent classifications are skipped if either half has fewer rows than requested classes or fewer than
  40 rows, the minimum for two classes of at least 20 rows each. In this case the check reports that
  reproducibility was not measured.
- **The check and the mask.** With a focus mask and `subtract` on, each half run subtracts its own half map of the
  consensus (`halves_own_subtraction`), made from that half set alone, when the reference job has half maps for
  these half sets. Otherwise (a reference with classes, or half sets that are not the refinement's) both half runs
  subtract the same consensus, made from all particles, so their agreement is not fully independent and can read
  high for a split that a truly independent test rejects. The run log says which consensus was subtracted, and the
  reproducibility record holds it (`subtraction`: halves or shared). On the simulated focused one-state control the
  check read r 0.02 in both seeds (scripts/hetero_testbed.py;
  [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/hetero-testbed.md)); that is one control, not a bound. To test a masked result further, refine and classify
  each half set from its own consensus, or repeat the job with another seed and compare.
- **Empty classes.** A warning that a class ended empty, or that only one class kept particles, means that the
  classification found fewer groups than classes were asked for. This is the expected result for one state and for a
  continuous motion; ask for fewer classes, use a focus mask on the part that varies, or describe the motion with
  [[modes3d]].
- **Median largest posterior** below 0.6 means the classes are hardly distinguishable at this resolution or in this
  mask. High posteriors alone prove nothing: hard classification makes them high even for noise splits.
- **Figures**: map_views.png (projections and sections per class, not masked, with each class's mask outlined;
  map_views_masked.png the class maps multiplied by their masks), progress.png (populations per iteration, changes,
  posterior histogram), fsc.png (the largest classes), views_classes.png and classNN_angdist.bild (views per class: a
  class made of one view direction is a view, not a state).
- **Cleaning or splitting.** Keep good classes together and refine them; drop the bad ones.

## Pitfalls

- **Classes from noise**: every classification returns $K$ classes. Trust a class when it reproduces in the half sets,
  when its map shows a difference that makes sense, and when it is not one view direction.
- **The class FSC is selection-dependent**: both half sets were assigned against one reference per class, so a
  class's half maps are not fully independent of that choice. Refine the chosen particles again ([[refine3d]]) for
  the resolution to report.
- **A mask in HeteroRefine** (`mask`) is used for alignment too; for a small region, use Class3D with the mask instead.
- **A small region without a mask, or without subtraction**: the classification follows larger variability elsewhere
  (Figure 2) and can freeze on a split of the noise.

## HeteroRefine

HeteroRefine refines each particle's pose in every class while it classifies. It is the tool for particles of
different structures (folds, complexes, contaminants): it starts from $K$ different maps, never from a consensus,
and one map given $K$ times is refused. States of one fold are sorted by Class3D at the consensus poses (above).

**The model** ([[refine3d]] with $K$ models). Every particle has a pose in every class; each iteration searches the
pose locally in every class, and the particle goes to the class whose best pose scores best. All classes are compared
at the same resolution, that of the worst live class, so a class with more particles (a cleaner reconstruction) does
not win particles just for being less noisy. A class left with fewer than 40 particles (two half maps of 20), or
under 1 % of the particles without 40 assigned consistently (in the class before and after the iteration's search, or
posterior $\geq 0.9$ against the best other class), is
merged into the others (its particles go to the class that fits them best next), and the job warns when the class
still held particles. A rule in counts, not in shares: a floor of $\max(50, 1\,\%)$ merged away a 0.8 % second protein that the
global search had sorted 80 / 80 (10,000 simulated particles). The references come from the user: $K$
different maps (a job, or "job:class", for example the classes of an [[initialmodel]] with $K$ classes), or `decoy`:
the first map with its phases randomised beyond `decoy_res_a` and each shell's amplitude restored, which has the
map's size, its power and its shape coarser than `decoy_res_a` but no finer structure, a bin for particles that fit no structure. One map given $K$ times is refused
(helical classes, which differ by their symmetry, excepted). Every reference is scaled to the data at low resolution.

**No input poses.** The job is for particles of different structures (folds, complexes, contaminants), and a
consensus pose of one structure says nothing about another: on simulated mixtures of a 50S subunit with TRPV1, and of
50S, spike and TRPV1, the consensus refinement's poses of the smaller proteins were far from their true poses
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/hetero-folds.md)). Input poses are therefore not used (helical classes, whose segments start at their traced
directions, excepted). Every particle searches all orientations $R$ and, around its extraction centre, shifts $t$ up
to a tenth of the particle diameter (step `global_res_a` / 2) against every reference at the coarser of
`global_res_a` and 0.75 times `res_start_a`, and starts in
the class $k$ with the highest $\max_{R,t} \log p(x_i \mid V_k, R, t)$ - the start of heterogeneous
refinement (Punjani et al. 2017). On those simulated mixtures, started from the true maps, the classes matched
the true assignment closely, also for a small minority class, and better than when started at the consensus poses;
two states of one fold separated less well, and such differences are Class3D's, at the consensus poses. Started from
an [[initialmodel]] with $K$ classes instead of the true maps, the start was the weak point: InitialModels of a mixture
with a small minority often gave two maps of the large protein and none of the small one, and the refinement then lost
the minority class on some seeds; an InitialModel with $K + 1$ maps and the $K$ most different kept helped on the
two-protein set but not on the three-protein set. Both HeteroRefine and InitialModel therefore compare their starting
maps pair by pair (aligned, either hand; FSC mean over 20 - 8 Å in the two maps' mask) and warn when a pair reaches 0.9.
The warning changes nothing in the run (runs, starting maps and map pairs:
[record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/hetero-folds.md)).

The search scores each hypothesis at the reference's own scale, so the references' scales
decide which one a particle prefers. The first reference is scaled to the data from the poses that 2,000 particles
find in the same search (no poses to scale it by), the others to its amplitudes; then, twice, those 2,000 particles
search every reference, each goes to the reference it fits best, and each reference is scaled again on its own
particles at the poses they found (`scales_by_members`). A decoy takes the scale of the map it is made from (a map
repeated for helical classes, that of its first occurrence). Matching the amplitudes alone leaves the choice to the power
each object has in the search band: on a simulated set of 300 particles, an object and the same object with an extra
domain (60 / 40, `global_res_a` 16 Å, `res_start_a` 8 Å), it can empty the domain's class; with the scales fitted on
each class's particles both classes are kept, with a class accuracy above 0.95 and the domain's share within 0.05 of
the truth (measured by
tests/test_class3d_hetero_jobs.py::test_hetero_refine_without_poses_keeps_both_classes_from_a_fine_start). The half sets are split at random, as a
[[refine3d]] from a map alone, after duplicate picks are removed; both halves are searched against the same
references, so the half-set record lists that search's resolution as shared.
The search grid is the costly part. The shift step is `global_res_a` / 2. The search runs once.

**The algorithm.**

1. Read the particles (poses only for helical classes); build the references (maps resampled to the working box,
   decoys, amplitudes matched between 2 and 1 times `res_start_a`, then each scaled on the particles it wins), each
   low-passed to `res_start_a`.
2. `global_search` (on; off only with helical classes): every particle searches all orientations and shifts against
   every class at the coarser of `global_res_a` and 0.75 times `res_start_a` and starts in the class it fits best (the references may be in different frames:
   separate ab initio runs).
3. Refine with $K$ models for `n_iter` iterations: local search per class, class choice (hard; or soft, with a
   temperature that starts where the typical particle is about 60 / 40 and falls over the first half of the
   iterations to 2 against the full log-likelihood), merging of tiny classes, per-class solvent masks (`mask`).
4. Per class: half maps, the corrected FSC in its mask, the set of FSC curves, and the half-set reproducibility of the
   class differences. With `class_refine_iters`, each class is then refined alone at its own resolution.

## References

{{refs scheres2012a scheres2012b punjani2017 katsevich2015 anden_singer2018 bovy2011 kuhn1955 kimanius2021}}
