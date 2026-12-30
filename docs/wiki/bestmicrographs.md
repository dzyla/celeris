# Best micrographs: which micrographs gave the good particles

## In plain words

Not every picture taken at the microscope is worth the same. Some hold many good particles, some hold none, and it is
hard to tell beforehand which is which.

Once a map is finished, you can look back. This step counts how many of the particles that were kept to the end came
from each picture. It then tests whether the best pictures alone would have given an equally good map, and looks for
what the good ones have in common, such as thin ice. That tells you what to aim for in the next session, and which
pictures you could delete to save disk space.

## The problem

*Best micrographs* (BestMicrographs) looks back from a finished refinement (or one class of a classification, or a
Select of good particles) at the micrographs: how many of the good particles each one gave, how the resolution grows
as the best micrographs are added one by one, which micrograph features go with a high yield, and which micrographs
gave (almost) nothing. Its output is a micrograph set that picking jobs accept as they accept a [[curate]] job, plus a
dry-run plan to purge the micrographs that are not worth their disk space.

[[curate]] judges micrographs by their own statistics before any particle is seen. That is a guess: a micrograph with a
fine CTF fit can still hold aggregates, and one with mediocre numbers can give many good particles. Once a refinement
exists, the particles that survived 2D and 3D cleaning *are* the measurement of what each micrograph was worth. Two
questions follow: how many micrographs the map needs (whether the best 500 would do as well as all 2,000), and what made
the good micrographs good (whether a limit on ice, defocus or drift would have predicted it, for the next collection
or for a live session).

## The idea in simple terms

After a harvest you can count which fields gave the most fruit, and ask whether the soil, the slope or the order of
planting explains it. Here the fields are micrographs and the fruit is the particles that survived every cleaning
step. Ranking the micrographs by that count, and reconstructing maps from the best ones first and from random ones of
the same size, shows whether the good micrographs give better particles or only more of them. The picture leaves out
that a reconstruction from a small subset at fixed poses is optimistic; the comparison between best-first and random
at the same count is fair, the absolute number is not.

## The model

**Yield.** For each micrograph $m$, $G_m$ is the number of good particles on it (each particle once, by its uid) and
$Q_m = \sum_{i \in m} w_i$ their summed quality, where $w_i$ is P(real) of a [[mapscore]] job when one is given, else
the particle's fit to the map as a percentile within the set. Micrographs are ranked by $G_m$ (ties by $Q_m$, then by
the finer CTF fit) or by $Q_m$ (`rank`). The cumulative share of the good particles held by the first $n$ micrographs of
the ranking says how concentrated the yield is: the summary gives the numbers of micrographs holding 50, 80 and 90 %.

**Resolution against the number of particles.** Rosenthal and Henderson (2003) showed that with a B-factor $B$
describing how fast the signal falls with resolution, the number of particles $N$ needed for resolution $d$ grows as

$$\ln N = \frac{B}{2 d^2} + c^{\prime} \qquad \mathrm{so} \qquad \frac{1}{d^2} = m \ln N + c, \quad B = \frac{2}{m}$$

A straight line in $(\ln N, 1/d^2)$. Celeris fits it to points measured on this data set: random subsets of the
micrographs (random micrographs give random particles) reconstructed at the refinement's poses, plus the full set.
That line *predicts* $d$ for any particle count on the page's slider. Without such points it falls back to the B of a
[[particlecurve]] job on the same poses, else the map's Guinier B, anchored at the full set's resolution.

**Best first against random.** The *measured* ladder reconstructs the top-$n$ micrographs' particles for log-spaced
$n$, and beside each a random set of micrographs holding the same number of particles. If the best micrographs only
had more particles, both would read the same; if their particles are better, best-first reads finer at equal $N$.
The summary's `best_vs_random_a` is the median of that gain.

Every measured point is a reconstruction at the refinement's **fixed poses** with its half sets, in one mask (the
full set's), as [[reconstruct]] does. Fixed poses are optimistic for small subsets: a new refinement of a subset would
read worse (on beta-galactosidase, EMPIAR-10204, about 0.3 Å at 250 particles; on HCN1, EMPIAR-10081, about 1 Å at 400
to 10,000 particles). Comparing best-first and random at the same count is fair, since both carry the same optimism,
but an absolute number for a small set is not a promise.

**Features.** For each micrograph feature (ice, water ring, CTF fit, CTF fit score, defocus, astigmatism, CTF tilt, drift, drift in
the first four frames, local motion, mean pick score, P(ice) of the picks, acquisition order, and groups: exposure
group, grid square, shot position in the hole) the job measures how much of the yield the feature predicts on
*held-out* micrographs: quantile bins fitted on 4 of 5 folds, scored on the fifth, as

$$R^2_{cv} = 1 - \frac{\sum_m (G_m - \hat{G}_m)^2}{\sum_m (G_m - \bar{G}_{-m})^2}$$

where $\hat{G}_m$ is the mean yield of $m$'s bin and $\bar{G}_{-m}$ the plain mean, both from the other folds (0: no
better than the mean; a feature fitted to noise scores about 0 here, not its in-sample $R^2$). A depth-2
regression tree on the features together is cross-validated the same way. Limits are suggested only for features
with $R^2_{cv} \geq 0.05$, each side cut where it loses at most 5 % of the good particles and the micrographs it drops
yield under half as much as those it keeps; the number of picks is shown but never used (the good particles are
picks).

## A worked example

Figure 1 shows the line the job fits, for three B-factors through the same point (3.5 Å from 20,000 particles).
Halving $d^2$ from $3.5^2$ to about $2.5^2$ Å² costs $e^{B/(2 \cdot 2.5^2) - B/(2 \cdot 3.5^2)}$ times the particles:
4.8 times at $B$ = 40 Å², 23 times at 80 Å² and 530 times at 160 Å². With a large $B$ the line is flat: more particles buy little, the map is limited by something
else, and the best micrographs may give nearly the map of all of them. With a small $B$ every particle still counts.

{{figure rosenthal-henderson "Left: the Rosenthal-Henderson line $1/d^2 = (2/B) \ln N + c$ for B-factors of 40, 80 and 160 Å², through 3.5 Å at 20,000 particles. Right: the same lines as the number of particles needed for each resolution."}}

## The algorithm

1. Find the jobs behind the particles: the images job, its Extract, the picking job, the MotionCtf job (through any
   Curate / Starred / Best micrographs set).
2. The good particles: the poses job's rows (one class with `classes`, the Select's uids when the particles are a
   Select), one per uid, with their micrograph and weight.
3. One row per micrograph of the MotionCtf job: good particles, quality, picks, extracted particles, the features.
4. Rank, cumulative shares, the set: the first `n_best` micrographs with at least `min_good` good particles (all of
   those when `n_best` is 0).
5. With `measure`: reconstruct the full set (its map gives the mask); then, with nested running sums of the
   back-projections (each particle inserted once per ladder), the top-$n$ ladder and `random_draws` random ladders;
   fit the line through the random points.
6. The feature report and suggested limits.
7. The purge's dry run: micrographs with fewer than `purge_below` good particles (and, with `purge_outside`, every
   micrograph outside the set), the files and bytes a purge would move. The job itself never moves a file.
8. Write the ranking (`bestmics.csv`), the set (and a RELION micrographs .star), the figure.

## In the code

The good particles and their weights (a percentile of the fit, or P(real)):

{{code celeris.bestmics.good_particles}}

The ranking: `np.lexsort` sorts by its *last* key first, so "good" ranks by good particles, then quality, then CTF fit.

{{code celeris.bestmics.ranked}}

The micrograph counts of the measured ladder:

{{code celeris.bestmics.ladder}}

The prediction from the Rosenthal-Henderson line (the line itself is fitted as on the [[particlecurve]] page: a count
is used only when every draw crossed between 10 Å and 0.85 of Nyquist):

{{code celeris.bestmics.line_d}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `rank` | good | good: by good particles per micrograph; quality: by their summed weights (P(real) of a MapScore job, or fit to the map). |
| `n_best`, `min_good` | 0, 1 | The set: the best `n_best` (0: all with at least `min_good` good particles). Changeable on the page afterwards. |
| `classes` | none | Poses from a job with classes: only these classes' particles (1-based) count as good. |
| `measure` | on | Reconstruct the ladders (one GPU, about one pass over the particles per ladder); off: prediction only. |
| `n_counts`, `random_draws` | 6, 1 | Points on the measured ladder (log-spaced, plus the set's count) and random draws at each; the random draws are also the line's points. |
| `max_res_a` | 0 | The reconstructions' Nyquist (Å); 0: 0.75 times the poses job's resolution. |
| `mask`, `sym`, `pad` | auto, empty, 0 | The one mask of every measured FSC (auto: from the full set's map), the symmetry (empty: the poses job's) and the padding of the 3D spectra (0: automatic). |
| `diameter_a` | 0 | Particle diameter for the sphere and mask (Å); 0: from the extraction. |
| `pose_defocus` | on | Use the poses job's per-particle defocus (as Reconstruct does). |
| `purge_below`, `purge_outside` | 2, off | What the purge's dry run would move: micrographs with fewer good particles than this, and with `purge_outside` every micrograph outside the set. |
| `seed` | 0 | Random micrograph subsets and the folds of the feature analysis. |
| `gpus`, `scratch` | auto, auto | GPUs; copying the particle stacks to the scratch disk. |

## Reading the results

- **Left panel**: cumulative good particles over the ranked micrographs. A curve that rises steeply and flattens means
  a minority of micrographs carries most particles; a near-diagonal means the yield is even and a small set would lose
  particles in proportion.
- **Right panel**: resolution against micrographs - the predicted line, the measured best-first points and the random
  ones. Best-first clearly finer than random at the same particle count means micrograph quality matters for this
  sample; the same means only the count matters, and the cheapest set is the one with enough particles.
- **Features**: the verdict is none ($R^2_{cv}$ < 0.05: nothing measured predicts the yield), weak (< 0.2), moderate
  (< 0.5) or strong. "None" is a common and useful answer: the micrographs' statistics do not explain which ones gave
  good particles, and Curate limits would not help either. Suggested limits come with the micrographs and good
  particles they keep, and can be made into a Curate job or Live gate rules from the page.
- **Purge**: a plan, not an action. It lists the micrographs, the good particles they hold and the bytes; the page
  moves the files into a quarantine (restorable) only when you confirm.

## Pitfalls

- **Fixed poses flatter small subsets.** The measured ladder uses the refinement's poses; a new refinement of the best
  500 micrographs alone would read worse than the ladder says. Compare best-first with random, not with the full map.
- **The good particles define the answer.** A refinement of a selection that left out a view, or a class of a
  heterogeneous sample, ranks the micrographs by that selection's taste.
- **A feature that predicts the yield is not its cause**: acquisition order, grid square and ice thickness move
  together. Use the suggested limits for the next session, and check them there.

## References

{{refs rosenthal_henderson2003}}
