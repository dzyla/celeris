# Pick by hand in tomograms: particles on geometric models

## In plain words

Many proteins in cells sit on something with a simple shape, such as a round compartment, a membrane or a thread.
Clicking on every single protein would take days.

Here you mark only the shape. Click a few points on the edge of a round compartment, and the program finds the sphere
and spreads particles evenly over it, all pointing outwards. Along a thread you draw a line. Not every particle placed
this way is a real protein, and the empty ones are sorted out later. You can also go through what an automatic search
found, and accept or reject it piece by piece.

## The problem

*Pick by hand in tomograms* (TomoHandPick) turns clicks on the slices of a tomogram into particles with orientations.
The user describes where particles sit by a geometric model, in the manner of Dynamo's model catalogue (Castaño-Díez et
al. 2017): a point (with an optional second click for a direction), a sphere or an ellipsoid from points on its rim, a
filament from a path, or a surface from contours drawn in several slices. Each model is fitted when it is saved and
sampled into particles when the job is confirmed. The job can also go through the candidates of an automatic pick
([[tomopick]]) and accept or reject them. Its output is a picks table of the same form as TomoPick's, so every job that
reads 3D picks takes it. The tomograms are a Reconstruct tomograms job's, or a Denoise or TomoDewedge job's copies
of them, which the page shows when they lie on the tomograms' grid; the picks are positions in the tomograms either
way. The job is marked experimental in the dashboard.

Many particles in tomograms sit on structures whose shape is easy to see and tedious to click particle by particle:
proteins on the membrane of a vesicle, on a flattened membrane sheet, or along a filament. Clicking only the structure
gives the positions, and the structure also gives each particle's direction (the membrane normal, the filament axis),
which a subtomogram refinement uses as a prior on its orientation search ([[tomorefine]]). Two errors must be avoided:
particles sampled from one structure must not be split between the two half sets (they share background and, on a
membrane, density), and the particles of a sphere clicked by hand should be those an automatic sphere pick would give
for the same sphere, so that the two routes can be compared.

## The idea in simple terms

Instead of marking every protein on a vesicle, the user marks five points on its rim; the program fits the sphere
through them and spreads particles evenly over its surface, each pointing outwards. A filament is drawn as a path and cut
into segments that point along it. Because a whole vesicle or filament is one object, all its particles go into the same
half set. The fit, not the clicks, sets the geometry, so a few imprecise clicks still give a good sphere.

## The model

**Positions** are in Å in the tilt series' alignment frame, as in [[tomopick]]: a voxel $(i_z, i_y, i_x)$ of size $a$
lies at $((i_x - \lfloor n_x/2 \rfloor)a,\ (i_y - \lfloor n_y/2 \rfloor)a,\ (i_z - \lfloor n_z/2 \rfloor)a + z_0)$,
with $z_0$ the reconstruction's $z$ offset.

**Sphere.** From rim points $p_i$, the algebraic fit solves the linear least-squares problem

$$2\,c \cdot p_i + d = |p_i|^2 \qquad r^2 = d + |c|^2$$

for the centre $c$ and the radius $r$, then refines both by ten Gauss-Newton steps on the geometric residuals
$|p_i - c| - r$. It needs four points in different places (clicks closer than 1 Å count as one). When every point lies
in one plane, a circle is fitted in that plane and defines the sphere.

**Ellipsoid.** The quadric $x^T M x + 2 g \cdot x = 1$ is fitted by least squares to the rim points: six parameters
for an ellipsoid aligned with the tomogram's axes when there are six to eight distinct points, nine for a turned one
from nine points on. The centre is $-M^{-1} g$, the axes are the
eigenvectors of $M$, and the radii $\sqrt{s / w_k}$, with $s = 1 + g^T M^{-1} g$ and $w_k$ the eigenvalues of $M$, all of
which must be positive. Points closer than 1 Å count as one, and the fit is refused with fewer than six distinct points
or when the design matrix is nearly singular (a singular value below $10^{-6}$ of the largest, on coordinates scaled
to their extent): points in only two parallel slices lie on a whole family of quadrics.

**Sampling.** A sphere of radius $r$ at spacing $s$ gets the number of particles of RELION 5's sphere sampler (Burt et
al. 2024), $n = 1 / (A u^2) - B / A$ with $u = s / r$, $A$ = 0.0773 and $B$ = 0.0266, on a Fibonacci lattice: the
particles of [[tomopick]]'s spheres mode. An ellipsoid or a surface is a triangle mesh; points are drawn on it in
proportion to the triangles' areas (19 candidates per $s^2$) and thinned in random order so that no two are closer
than $0.84\,s$, about one point per $s^2$. An ellipsoid's mesh is a subdivided icosahedron mapped through the fit; a
surface's mesh joins contours drawn in parallel slices of one orientation, each resampled to 64 points and matched to
the previous one, with its normals turned towards a point clicked on the particles' side. A filament is a centripetal
Catmull-Rom spline through the clicks, with a segment every $s$ of arc length, the segments centred on the curve.

**Poses.** Each particle has a unit direction $z$: the outward normal of a sphere or ellipsoid, the normal of a surface
turned towards the side clicked, the tangent of a filament, or a point's direction click. Its subtomogram frame is
$O\,R_z(\alpha)\,R_y(90°)$, with $O$ having $z$ as its third column, and its angles are (0, 90, 0), so that the priors are
tilt 90° and psi 0° about that direction. The in-plane angle $\alpha$ is random (uniform over 360°), fixed, or for
filaments helical, $\alpha_k = \alpha_0 + k\,\tau$ with $\tau$ = `twist_deg`. On a filament, fixed and helical angles
are measured in a rotation-minimising frame along the curve (double reflection, Wang et al. 2008), so that the frame
does not twist with the curve; a job set to helical gives the other kinds random angles. A point without a direction
has no pose.

**Half sets.** Every model is one object, except that each point of a point model and each reviewed candidate is an
object of its own; a candidate that belongs to an object of its own job (a filament's segment, a sample of a
hand-picked model) stays with that object. Objects whose picks lie within the particle diameter of each other are
joined into a group, and each group goes into one half set, the larger groups first, each into the half with fewer
particles so far, counted over all tomograms of the job. When one group holds so many picks that the smaller half set
stays below half the larger, that group is cut in two across its long axis and the far part goes to the other half
set (at most eight cuts per job, none of a group under eight picks); the parts are contiguous, so only picks near the
cut have neighbours in the other half.

## A worked example

A vesicle of radius 300 Å, sampled at the default spacing of 60 Å: $u$ = 0.2, $n = 1/(0.0773 \cdot 0.04) - 0.0266/0.0773$
= 323 - 0.34, so 323 particles, about one per $(4 \pi \cdot 300^2) / 323$ = 3,500 Å², that is one per (59 Å)².

On the RELION 5 tutorial data (EMPIAR-10164, five tomograms at 10 Å, 47 annotated virus-like particles), spheres fitted
from five rim clicks in two slices at ±0.3 $r$ from the centre, each click moved by 10 Å at random, lay 15.2 Å from the
annotated centres (median; 90th percentile 26 Å), with radii within 0.5 % (90th percentile 1.4 %). Sampled at the
tutorial's spacing, they gave the same number of particles as [[tomopick]]'s annotations mode on every one of the 47
spheres (36,048 in all, 1,759 of them outside the tomograms).

## The algorithm

1. When a model is saved, check its kind, series and points, fit it, and keep it in the job's state with its fitted
   parameters. A model that cannot be fitted leaves the state unchanged.
2. On confirm (which needs a particle diameter), read the candidates, if any, with the review's decisions: a candidate
   accepted by hand is kept, one rejected by hand is written with keep false and `review` -1, the others follow the
   score threshold of their tomogram (or of all tomograms, or the candidates job's own picks). The spheres of a
   spheres or annotations TomoPick job enter as sphere models, kept or left by the same rules and sampled again.
3. Sample every model in the order of its id. Samples outside the tomogram are counted but kept, as in [[tomopick]]'s
   spheres mode ([[tomoextract]] decides which it can cut); with `min_distance_a`, samples closer than that to an
   earlier model's in the same tomogram are left out.
4. Assign the half sets over the kept rows, tomogram by tomogram with the job's running totals, cut a dominant group
   if the halves stay unbalanced, and write the picks table, the tilt series and a RELION 5 particles.star of the kept
   picks.

Rejected candidates can be used as `negatives` of a learned [[tomopick]] job (certain background in training), and the
job's surface, sphere and ellipsoid models as the `surfaces` of TomoPick's membrane mode, which samples them with the
surface normal as direction.

## In the code

The sphere fit:

{{code celeris.tomogeom.fit_sphere}}

The mesh sampler of ellipsoids and surfaces:

{{code celeris.tomogeom.sample_mesh}}

One model's particles:

{{code celeris.tomohandpick.sample_model}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `diameter_a` | 0 | The particle's diameter (Å): objects whose picks come this close share a half set. Required to confirm. |
| `spacing_a` | 60 | Distance between the particles placed on a model (Å); each model can have its own. |
| `inplane` | random | The angle about each particle's direction: random, fixed, or helical (filaments). |
| `twist_deg` | 0 | Helical in-plane angle: the step from one filament segment to the next (°). |
| `seed` | 0 | Seed of the random in-plane angles and of the surface sampler. |
| `min_distance_a` | 0 | A later model's particles closer than this to an earlier model's are left out (0: none). |
| `threshold` | (empty) | Candidates: the score threshold to start from (empty: the candidates job's picks). |

The subtomogram-averaging guide (docs/guide-sta.md) describes the page's tools and keys.

## Reading the results

- The key numbers: picks kept, models by kind, samples outside the tomograms (`outside`), samples left out by
  `min_distance_a` (`too_close`) and, for a review, the candidates kept and rejected by hand. `objects_cut_for_halves`
  lists the groups cut to balance the half sets; the log names each.
- The picks table holds, besides [[tomopick]]'s columns, `model` (the model's id, -1 for a candidate), `model_kind`
  (0 candidate, 1 point, 2 sphere, 3 ellipsoid, 4 filament, 5 surface) and `review` (1 accepted by hand or placed on a
  model, 0 left to the threshold, -1 rejected by hand). Rejected rows stay in the table with keep false. The `sphere`
  column holds each row's object and `subset` its half set.

## Pitfalls

- **Clicks in one slice.** Points in a single slice fix a circle, not an ellipsoid; click the rim in at least two
  slices, and for an ellipsoid in three or more.
- **Too few rejected candidates to learn from.** On EMPIAR-10988 (ribosomes in TS_026 and TS_027, the deposited
  tomograms), reviewing a learned pick's 300 best candidates rejected 9 to 16 of them; retraining with these as
  negatives changed F1 at the held-out threshold by -0.04 to +0.16 across the two directions and three seeds, and the
  best F1 over thresholds fell in one direction. On tomograms reconstructed from the same tilt series the changes
  ranged from -0.13 to +0.06. TomoPick therefore uses no negatives unless they are given.
- **No diameter.** Without `diameter_a` the half sets cannot be grouped, and the job refuses to confirm.

## References

{{refs castanodiez_catalogue2017 burt2024 wang2008}}
