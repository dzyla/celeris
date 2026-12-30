# Micrograph subset: micrographs chosen by sets, statistics, picks and chance

## In plain words

A data set often holds thousands of pictures, and not every step should see all of them. You may want only the
pictures that passed a quality check and were also marked by hand, every picture except the marked ones, the pictures
where a picker found at least one particle, or a few hundred pictures chosen at random to try settings quickly.

This step builds such a choice from what the project already holds and keeps it as a **micrograph set** of its own.
Picking jobs take it exactly as they take a curation, so only those pictures are picked, and the particles cut from
those picks come only from them.

## The problem

Each micrograph set job answers one question: [[curate]] judges micrographs by limits on their CTF fit, defocus,
motion and ice; the starred micrographs are those a person marked; [[bestmicrographs]] ranks micrographs by the good
particles they gave. Combining these answers, or asking a question none of them asks (a statistic with a limit that no
curation used, the number of picks of a given picking job, a random sample), needs a step that takes sets and
selections as input and gives back one set that every picker accepts.

## The idea in simple terms

Think of the micrographs as cards in a box, each card carrying its statistics. The job first lays out the cards of the
chosen sets and keeps those in all of them, in any of them, or in the first and in none of the others. It then
removes the cards whose statistics fall outside the limits, then those with too few or too many picks, and finally
draws a number of the remaining cards at random. Each step sees only what the step before kept, so the order matters,
and the job records how many cards were left after each step.

## The model

Let $U$ be the micrographs of one Motion correction & CTF job and $S_1, \ldots, S_k \subseteq U$ the micrographs the
given sets accept. A Motion correction & CTF job given as a set stands for $U$ itself. The combined set is

$$A = S_1 \cap S_2 \cap \cdots \cap S_k \quad \mathrm{or} \quad A = S_1 \cup \cdots \cup S_k \quad \mathrm{or} \quad A = S_1 \setminus (S_2 \cup \cdots \cup S_k)$$

for intersection, union and difference. Each statistics limit is a pair of a statistic $x$ and a bound $b$ with a
comparison; the micrographs kept are

$$B = \{ m \in A : x_m \leq b \}$$

(or $\geq$, $<$, $>$), applied limit after limit; a micrograph whose $x_m$ is not known is not in $B$. With $n_m$ the
kept picks of the picks job on micrograph $m$ (the particles of an Extract or Select job), the picks limits keep

$$C = \{ m \in B : n_{\min} \leq n_m \leq n_{\max} \}$$

where a micrograph that job has no row for is not in $C$. Last, a uniform random sample without replacement of size
$r$ (or of size $\mathrm{round}(f |C|)$ for a fraction $f$) is drawn from $C$ in ascending order of the movie number
with a seeded generator, so that the same $C$ and seed give the same sample.

## The algorithm

1. Read the micrographs of the Motion correction & CTF job that every set belongs to, and the micrographs each set
   accepts now.
2. Combine the sets by intersection, union or difference.
3. Apply each statistics limit in the order given, on the statistics a curation judges (CTF fit resolution, defocus,
   astigmatism, CTF fit score, Thon rings, local-defocus tilt, phase shift, drift, local motion, ice thickness and
   water ring). The ice thickness is measured above the thinnest ice among the micrographs read in step 1, so
   micrographs written while the step runs change neither the set nor the thickness values.
4. Count the kept picks (or particles) of the picks job on each micrograph and apply the lower and upper limits.
5. Draw the random sample.
6. Write the movie numbers of the set, the count after each step, a table of every micrograph with its statistics and
   whether it is in the set, a figure and a RELION micrograph file of the set.

## In the code

The combination of the sets is one line per operation:

{{code celeris.micsubset.combine}}

Each statistics limit is applied in turn on what the limits before kept; a missing value fails the limit:

{{code celeris.micsubset.apply_limits}}

The random draw sorts the micrographs first, so that the sample depends only on the micrographs and the seed:

{{code celeris.micsubset.draw}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `sets` | none | The micrograph sets combined first, all of one Motion correction & CTF job. That job itself stands for all of its micrographs. |
| `operation` | intersection | Intersection: in every set. Union: in any set. Difference: in the first set and in none of the others. |
| `limits` | none | Statistics limits, each a statistic, a comparison and a value, for example `ctf_fit_a<=5`. |
| `min_picks` | 0 | Micrographs with at least this many kept picks of the picks job; 0 sets no lower limit. |
| `max_picks` | -1 | Micrographs with at most this many picks; 0 keeps those picked with none; -1 sets no upper limit. |
| `random_n` | 0 | The number of micrographs drawn at random from those left; 0 keeps all of them. |
| `random_fraction` | 0 | The share of them drawn at random instead; 0 keeps all of them. |
| `seed` | 1 | The seed of the random draw. |

## Reading the results

The summary gives the number of micrographs in the set (`set_micrographs`) out of all micrographs of the Motion
correction & CTF job, and `steps`: what each step did and how many micrographs it kept. The figure shows these counts
as bars, and for each statistics limit (at most three) and for the picks limits a histogram of the micrographs that
reached that step, split into those in the set and those not in it, with the limit as a dashed line. A warning names
how many micrographs failed a limit only because their value is missing.

## Pitfalls

- The set is a snapshot. Micrographs that are made after the job ran (a session still collecting) are not in it; for
  a gate that judges new micrographs as they come, use a [[curate]] job.
- The order of the steps is fixed. A random draw of 200 micrographs followed by a limit would give fewer than 200; the
  job always draws last, so the number drawn is the number in the set whenever enough micrographs are left.
- Limits on statistics a set of micrographs does not carry (a CTF fit score of micrographs imported without one, ice
  thickness without exposure counts) leave out every micrograph; the warning says so.
- The picks job is an input: the subset runs after it has finished (a picking job stopped with its picks kept counts
  as finished) and counts the picks it holds then.
