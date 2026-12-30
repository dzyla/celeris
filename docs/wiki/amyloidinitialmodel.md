# AmyloidInitialModel: the first map of an amyloid from its 2D classes

## In plain words

The fibres found in diseases such as Alzheimer's are long ribbons that twist very slowly. To compute a map of such a
fibre, the program needs a first rough one, and the usual ways of making it fail, because the fibre looks almost the
same everywhere along its length.

The slow twist helps. As the ribbon turns, its side view shows it first from the flat side, then from the edge, then
flat again. Over half a turn you see it from every direction, as in a CT scanner. This step finds out where along the
twist each averaged picture belongs, and computes from them how the fibre looks when it is cut across.

## The problem

An amyloid filament stacks one cross-section every $\Delta z = 4.75$ Å, each turned by a twist $\Delta\phi$ of about
$-1°$. Its **crossover** $d$, the distance over which it turns by 180°, follows from the two:

$$d = \frac{180°\, \Delta z}{|\Delta\phi|}$$

about 700 to 1,000 Å (tau paired helical filaments: 4.75 Å and $-1.1°$ give 777 Å). Neither of the usual starts of a
3D refinement works on it:

- ab initio in C1 ([[initialmodel]]) aligns short segments of a nearly featureless rod: the azimuth of a segment is
  hardly defined, and no C1 map resolves the 4.75 Å rise;
- [[helicalsearch]] needs a map that shows the lattice;
- the layer lines of the segments' power spectra show the rise (the meridional line at 1/4.75 Å) but not the twist:
  the twist puts lines at multiples of $1 / (2 d)$, finer than the Fourier sampling of segments a few hundred Å long.
  On tau paired helical filaments (EMPIAR-10230) the index found the 4.77 Å line and listed rises of 4.75 to 4.79 Å
  with twists of 20 to 27°, never the $-1.1°$ of the deposited map ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/amyloidinitialmodel-tau-phf.md));
- a lattice or cylinder start of a helical refinement needs the twist, and a cylinder carries no cross-section.

**AmyloidInitialModel** (*Amyloid initial model from 2D classes*) builds the first 3D map from the 2D class averages of
the segments, following Scheres (2020). It fits one 2D cross-section of the filament, the position of every class
average along the crossover and the crossover distance, and writes the cross-section turned by the twist as a 3D map:
the start of a helical refinement ([[refine3d]]). Helical work is experimental in Celeris.

## The idea in simple terms

Seen from the side, a slowly twisting ribbon shows a different width at every height: wide where it faces the viewer,
narrow where it is edge-on. Each row of a side view is therefore the cross-section seen from one direction, and the
whole filament over one crossover shows the cross-section from every direction, the data a CT scanner collects. Each
class average is a short piece of that record; the job finds where along the crossover each piece belongs and then
reconstructs the cross-section from all the pieces, as tomography reconstructs a slice from its projections.

## The model

Below the resolution of the rise the filament has no structure along its axis: it is one cross-section $S(x, y)$
turned continuously,

$$V(x, y, z) = S\left(R_{-\theta(z)} (x, y)\right)$$

with $\theta(z) = \Omega z$ and $\Omega = \Delta\phi / \Delta z$ (degrees per Å; the crossover is $180° / |\Omega|$).

A side view (projection perpendicular to the axis) of the slice at height $z$ is the 1D projection of $S$ at the
angle $\theta(z)$,

$$I(u, z) = P_{\varphi + \Omega z}\,S\,(u)$$

$$P_\theta S\,(u) = \int S\left(R_{-\theta} (u, v)\right) dv$$

with $\varphi$ the azimuth of the view. Each row of a class average whose axis runs along $z$ is one such projection, so
a class average is a piece of a sinogram of $S$, and its position along the crossover is its $\varphi$. Two facts
limit what the classes can say: a projection cannot show the hand ($S$ with $\Omega$ and the mirrored $S$ with
$-\Omega$ give the same images), and the filament turned upside down is $S$ mirrored with the same $\Omega$. The
twist's sign is therefore the user's input (`hand`, left by default: $\Omega < 0$ in the convention where a positive
twist is right-handed, the hand of almost all amyloid folds determined so far), and the cross-section may come back mirrored, which is the same filament
seen from the other end.

## A worked example

On tau paired helical filaments (EMPIAR-10230, 150 micrographs; 24 classes of 31,170 segments in 883 Å boxes) the job
found a crossover of 780 Å, against 776 Å for the deposited map EMD-0259 (2.37 Å / 179.45° as a pseudo-2<sub>1</sub>
screw), in 7.5 minutes on one GPU. Its cross-section was an elongated two-lobed density whose correlation with
EMD-0259's central section was 0.39 at 12 Å and 0.57 at 20 Å (a phase-randomised control: 0.22 and 0.33). The class
averages fit the deposited cross-section's projections worse than this one's, so the classes themselves limit it
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/amyloidinitialmodel-tau-phf.md)).

A helical refinement of the same segments from this start, with the pseudo-2<sub>1</sub> screw fixed, reached 4.91 Å
(half-map FSC 0.143; against EMD-0259 the FSC fell to 0.5 at 19 Å), and its central section shows the two C-shaped
protofilaments of the deposited map ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/amyloidinitialmodel-tau-phf.md)).

## The algorithm

1. The class averages are turned with their axis along $z$ (the same turn as the gallery's "one way" view); rows
   outside the class mask (variance across the axis under 0.1 of the class's median row) are not used. Each row's
   own mean is removed, and so is each projection's in the model: the level of a row (background, contrast offset)
   carries no information about $S$, and fitting it lets $S$ fill the disc and ring at its edge. Each class weighs by its
   particles (`weight` particles; equal: every class alike). The classes: those chosen (`use_classes`, or the classes a Select of the 2D classification names), else
   every class holding at least `min_particles`; a Select that names no classes (a selection by values) contributes the
   classes its particles fall in, counted over its particles only (the class averages stay those of the whole
   classification: such a selection weighs the classes, it does not clean their images). The job checks this choice
   when it is made, as the run will make it.
2. Every class starts at a random azimuth and either way round.
3. Rounds of
   - reconstruction: the rows, binned by angle (step `step_deg`, linear in angle), give $S$ by weighted least
     squares, $\min_S \sum_b W_b \Vert P_b S - \bar{m}_b \Vert^2 + \lambda \Vert S \Vert^2$, inside a disc of
     `diameter_a`, by conjugate gradients on the normal equations (the projector is a rotation and a sum; its adjoint
     comes from automatic differentiation, so it is exact); $\lambda$ = `reg` times the summed weights times
     3.7 Å / pixel size, because the normal operator at a given frequency grows as the pixel shrinks;
   - alignment: the projections of $S$ at every angle bin give, for each class, the predicted crossover image at every
     azimuth; the class is scored against each by normalised correlation, either way round, at in-plane tilts within
     `tilt_deg` and shifts across the axis within `shift_a` (the shift by FFT along $u$).

   The resolution goes from `res_start_a` to `res_a` over the first half of the rounds.
4. `seeds` random starts; the one with the highest particle-weighted mean score is kept.
5. When the crossover is not given (`crossover_a` 0, `twist_deg` 0), every crossover of a grid from `crossover_min_a`
   to `crossover_max_a` in steps of `crossover_step_a` is scored held out: the classes in two halves, each half
   fitted alone (its own poses and $S$, `search_seeds` random starts of half the rounds, the start that fits it best
   kept), the other half then aligned afresh to that $S$. The starts are the same at every crossover (common random
   numbers), so the curve compares crossovers, not starts; the spread of the held-out score over the starts sets when
   another crossover counts as nearly as good (within two standard deviations: the job warns). The best is refined in
   steps of a fifth. The same score of the same classes with the Fourier phases of every class image randomised
   (each class keeps approximately its power spectrum, so its smoothness along and across the axis, and loses the turning) is the null
   model, the mean of three draws. The best crossover is scored again from other random starts and compared with it:
   when the difference is within eight times the spread of the two scores over random starts (a threshold calibrated on synthetic and real class sets, not a significance level), the job warns that the classes do not show
   the filament turning and gives the scores and the number of classes; the refinement of `then_refine` is queued
   all the same. Rows in a random order, the first null tried, also destroy the smoothness along the axis, which any
   model partly explains, so classes of smooth noise beat it. While the best lies at the edge of the range, the grid grows by a step past it. The fit's own (in-sample) score keeps rising past the true crossover, because a class then spans
   fewer angles and $S$ bends to fit it; this is why the crossover is scored on held-out classes.
6. The map: $S$ turned by $\theta(z)$ slice by slice on the grid of `map_box` / `map_apix`.

The objective used here (weighted least squares for the reconstruction, normalised correlation for the alignment) is
this implementation's own choice.

## In the code

{{code celeris.amyloid2d.reconstruct}}

{{code celeris.amyloid2d.fit_model}}

{{code celeris.amyloid2d.helix_map}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `rise_a` | 4.75 | Distance between cross-sections (Å; 4.75 for cross-β amyloids). |
| `crossover_a`, `twist_deg` | 0, 0 | The crossover (Å), or the twist (°) instead; 0 for both: the crossover is searched. |
| `hand` | left | The twist's sign: left ($\Omega < 0$) or right. |
| `crossover_min_a`, `crossover_max_a`, `crossover_step_a` | 150, 1600, 50 | The search's range and coarse step (Å); the range grows by one step at a time (down to 100 Å, up to 2,400 Å) while the best crossover lies at its edge. |
| `protofilaments` | 1 | The number of protofilaments the filament has, as the user states it. 2 reports the pseudo-2<sub>1</sub> screw (half the rise, 180° plus half the twist) for the second refinement. |
| `then_refine` | off | `helical`: the job queues the helical refinement of its `particles` input from this map, the pseudo-2<sub>1</sub> refinement when `protofilaments` is 2, and a Sharpen of the last, once the crossover is found. |
| `diameter_a` | 0 | The disc the cross-section lives in (Å; 0: 0.8 times the 2D classification's tube width, whose edge is a step in the class averages; without one, 0.75 times the box). |
| `res_start_a`, `res_a` | 20, 0 | The resolution schedule (Å), from the first to the last over the first half of the rounds; `res_a` 0: 2.5 times the class averages' pixel size, at least 8 Å. |
| `n_iter` | 30 | Rounds of reconstruction and alignment. |
| `seeds` | 8 | Random starts; the best is kept. |
| `search_seeds` | 3 | Random starts per half of the classes at each crossover of the search. |
| `reg` | 0.02 | Tikhonov weight, times the summed row weights, per 3.7 Å pixel (scaled with the pixel size). |
| `weight` | particles | Each class weighted by its particle count, or equal. |
| `step_deg`, `tilt_deg`, `shift_a` | 1, 3, 15 | Sampling of the azimuth (°), the largest in-plane tilt (°) and shift across the axis (Å). |
| `use_classes` | (all) | The classes used (1-based); empty: a Select's classes, else every class with at least `min_particles` (20). |
| `map_box`, `map_apix` | 0, 0 | The grid of the map written (0: the class averages' pixel size, and their length at the map's pixel size rounded to an even box). |
| `seed`, `gpus` | 0, auto | Random seed of the starts; the GPUs used. |

## Reading the results

The job page shows the largest classes beside the model's crossover image at the pose each was fitted to, the
cross-section, and (when searched) the score against the crossover. The summary has the crossover, the twist per
rise, the same helix as a pseudo-2<sub>1</sub> screw (half the rise, 180° plus half the twist: the symmetry deposited
for tau PHFs, EMD-0259, 2.37 Å and 179.45°) and the settings a helical Refine3D takes (`refine`).

A class whose predicted image does not resemble it, a flat score curve, or seeds that disagree mean the classes do
not constrain the cross-section: longer boxes (classes spanning more of the crossover), more classes of one kind of
filament (other polymorphs mixed in blur the cross-section), or the crossover read off a long class average and given.

## Pitfalls

- **The cross-section is a start, not a structure**: it is limited by the class averages; refine from it.
- **Refining the symmetry too early**: refine rise and twist (`helical_search` of [[refine3d]]) only once the map
  resolves the 4.75 Å layers. Before that the search follows the ridge of equal crossover (rise / twist constant) and
  drifts to a wrong rise.
- **Mixed polymorphs**: classes of other filament types blur the cross-section; use the classes of one kind.
- **Short boxes**: a class average that spans little of the crossover constrains its position weakly; longer boxes
  help.
- **The hand**: a projection cannot show it, so `hand` is an input, and the cross-section may come back mirrored (the
  same filament seen from the other end).

## References

{{refs scheres2020 he_scheres2017}}
