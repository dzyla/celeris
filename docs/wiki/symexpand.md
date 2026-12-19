# SymExpand: one pose per symmetry copy

## In plain words

Many proteins are built from identical parts arranged in a ring. Sometimes one of the parts is different, for example
because only that one holds a drug. An average over all parts hides this.

This step lists every picture several times, each time turned so that another part comes to the same place. You can
then look at that one place and sort what you see there, and every part of every particle takes its turn. No new
pictures are made and no new data are gained. It is a way of looking at the same data one part at a time.

## The problem

A refinement with symmetry averages the subunits ([[symmetry]]): if one of the $n$ subunits of a particle is in
another state, or binds a ligand, the symmetric map hides it. To classify or refine the subunits one at a time, each
image needs, for each subunit, the pose at which that subunit sits where subunit 1 sits in the map. The symmetry
gives those poses for free. **Symmetry expansion** turns each particle of a symmetric refinement into one row per
symmetry operator, each at the symmetry-related pose. No image is written: the copies are the same image, seen as a
view of each subunit in turn. It is the step before treating one subunit of a symmetric complex on its own, in a
focused 3D classification ([[class3d]]) or a local refinement ([[localrefine]]) in C1 that sees every subunit of every
particle (Scheres 2016; Ilca et al. 2015).

## The idea in simple terms

A clock face with four identical hands, one of them painted red, photographed from the front: rotating the photograph
by 90° four times gives four pictures, each with a different hand pointing at twelve. Someone who only ever looks at
twelve o'clock now sees every hand once, and can sort the hands into red and plain. Symmetry expansion does the
rotating; the mask on one subunit is the look at twelve o'clock.

The picture is exact only for a perfectly symmetric particle at a correct pose. If the particle is only nearly
symmetric, the refinement may have aligned some particles at a wrong copy, which expansion cannot detect by itself;
classifying all copies together with a mask handles both cases ([[class3d]], `sym_expand`).

## The model

A map with point-group symmetry is unchanged by each operator $S_k$ of the group: $V(S_k r) = V(r)$. An image is the
projection of the map at the particle's orientation $A_i$ ([[projection]]), and the same image is also the projection
at

$$A_{ik} = A_i\, S_k$$

for $k = 0, \ldots, n - 1$, with the same shift $t_i$. Each of these poses explains the image equally well against
the symmetric map. They differ in which part of the image a fixed region of the map lands on: with a mask on one
subunit, copy $k$ puts the mask over the subunit that sits at symmetry position $k$ in this particle. A C1 job over
all copies therefore looks at every subunit of every particle through the same mask.

Two rules keep the statistics honest:

- **One half set per particle.** All copies of a particle stay in its gold-standard half set. Copies in both halves
  would put the same image noise into both half maps and inflate the FSC ([[fsc]]).
- **One image, many rows.** Jobs that read a SymExpand job as poses (LocalRefine, Refine3D, Class3D, Subtract) load
  each image once and give every row its image index: $N$ images in memory for $nN$ rows.

The copies are not independent measurements of the map: they are the same pixels. Reconstructing all copies in the
point group's own symmetry adds nothing; their use is a C1 job in a mask, or a classification of subunits.

## A worked example

Figure 1 takes one top view of a C4 tetramer whose subunit 3 carries a small ligand, at an in-plane angle of 25°.
The four expanded poses, computed with the job's own function, put the image back into the map frame four ways. A
mask on subunit position 1 sees subunit 1 in copy 0 and, in turn, every other subunit in the other copies; copy 2
brings subunit 3 with its ligand under the mask. A focused classification of the $4N$ rows sorts subunits, not
particles.

{{figure symexpand-copies "One particle and its four expanded poses in C4. Left: the image of a C4 tetramer (top view, a ligand on subunit 3) at an in-plane angle of 25°. Right: the image put back into the map frame at each pose $A S_k$ of `celeris.symexpand.expand_poses`, with a focus mask on subunit position 1 (orange). Each copy brings another subunit under the mask; copy 2 brings the one with the ligand."}}

## The algorithm

1. Read the poses of the refinement (Refine3D, HeteroRefine, Class3D, LocalRefine, InitialModel, Reconstruct or
   Sieve; optionally only some classes) and match them to the particles by uid; particles closer than the duplicate
   distance are dropped. An already expanded poses table is refused, as is a group with a single operator.
2. Without gold-standard halves in the poses, split the particles at random (seeded); a particle's copies share its
   half.
3. Multiply every orientation by every operator of the group: row $in + k$ is particle $i$ at $A_i S_k$.
4. Write the table: uid, `copy`, the Euler angles of $A_i S_k$, the particle's shifts, half set, fit and, from a
   class job, the class.
5. Draw the viewing directions before and after (symexpand.png) and compute their sampling compensation factor.

## In the code

The expansion itself: one batched matrix product, the copies of a particle next to each other.

{{code celeris.symexpand.expand_poses}}

The job: poses, halves (a particle's copies together), the table and the before / after statistics.

{{code celeris.symexpand.run_symexpand}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `sym` | (none) | The point group to expand by: required, never applied unless the user states it, normally the group the refinement was run in. A group with one operator (C1) is refused. |
| `classes` | (all) | Poses from a HeteroRefine or Class3D: expand only the particles of these classes (1-based). |
| `seed` | 0 | The random half split for poses that carry no half sets. |

## Reading the results

- `particles`, `copies` and `rows`: rows = particles × copies, after duplicate removal.
- symexpand.png, `scf_before` and `scf_after`: the viewing directions before and after, and their sampling
  compensation factor (SCF, Baldwin and Lyumkis 2020) counted in C1. After expansion the directions fill the sphere
  as the point group's copies of the originals: that is the coverage the focused C1 job will see, not new
  information.
- Next: a MaskCreate mask on one subunit ([[maskcreate]]), then Class3D or LocalRefine on this job, with the whole
  images and the mask focusing them; or first Subtract with this job as poses: each copy then becomes an image of its
  own, the other subunits subtracted, re-centred and in a smaller box ([[subtract]]). LocalRefine's in-memory
  `subtract` is skipped for expanded rows, with a warning, because it would change the one stored image all copies
  share.
- A LocalRefine of the copies runs in C1 (any other `sym` is refused: it would average the region with its copies
  about the box centre). Where its prior widths keep their defaults (`prior_angle_deg` 1°, `prior_shift_a` 1 Å) it
  uses 0.5° and 0.5 Å and says so in a warning: a subunit re-aligned on its own signal drifts off the poses aligned on
  the whole particle ([[localrefine]], [[symmetry-relaxation]]).
- A particle's copies can land in different classes: that is the point of a subunit-level classification. Count
  particles by uid to answer "how many complexes have at least one subunit in state X".

## Pitfalls

- **A rigid subunit**: a local refinement of one subunit of the expanded particles scores below the symmetric
  consensus when the subunit does not move; [[symmetry-relaxation]] has the measurements and the other tools.
- **The wrong group**: expanding by a group the particle does not have puts unrelated density under the mask; the
  classes then sort copies by which part of the particle they show.
- **Pseudo-symmetric particles refined in C1**: if the odd subunit was aligned at a wrong copy, expansion does not
  fix it by itself. Classify all copies with a mask (Class3D, on this job or with `sym_expand`): a particle whose odd
  subunit sits at any copy then shows it in one of its rows, wherever the refinement put it.
- **Counting**: statistics over rows count subunits, not particles; resolution and FSC are unaffected because the
  copies of a particle share its half set.

## References

{{refs scheres2016 ilca2015 baldwin_lyumkis2020}}
