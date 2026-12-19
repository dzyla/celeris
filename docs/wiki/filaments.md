# Filaments: tracing, drawing and learning filaments

## In plain words

Some proteins do not float around as single particles but join into long threads, or **filaments**. Examples are the
fibres found in Alzheimer's disease, and many viruses.

A thread is not picked as one object. The program finds its line in the picture, follows it through bends and
crossings, and cuts it into many short, overlapping pieces. Each piece then serves as one particle. In a noisy picture
a thread is like a faint road on a grainy aerial photograph: a short stretch is invisible, but following it along its
length brings it out. You can let the program trace the threads, draw them by hand, or teach a neural network with
examples.

## The problem

Helical specimens (amyloid fibrils, tobacco mosaic virus, actin, microtubules) are picked as *filaments*, not as
particles: the filament's axis is traced on the micrograph and overlapping boxes, **segments**, are placed every
`filament_step_a` along it, each with the in-plane direction of the axis and the id of its filament. A filament is
long, thin and often bent; it crosses other filaments, lies beside them in bundles, ends inside the field of view and
runs out of the micrograph. Its contrast per unit length is low, but it is coherent along the axis: integrating along
the right direction raises the signal-to-noise ratio, integrating along the wrong one destroys it. Filament picking
therefore needs the *direction* at every point, and a way to follow a filament through a crossing without jumping
onto the other one. Two more things matter downstream: the in-plane angle of each segment is a prior for refinement,
and all segments of one filament must stay in one gold-standard half set, because neighbouring segments overlap and
share signal ([[fsc]]).

Celeris has three ways to the same segments: a **Pick** job with `filament_width_a` above 0 traces filaments with an
oriented bar; **FilamentPick** (*Pick filaments by hand*) places them along curves you click; **FilamentNet**
(*Learned filament picking*) trains a U-Net (Ronneberger et al. 2015) on filaments you trust and traces its probability
map with the same tracer. [[extract]], the helical [[refine3d]], the RELION export and the gold-standard halves read
all three alike. Established alternatives are RELION's helical auto-picking (He and Scheres 2017), crYOLO's filament
mode (Wagner et al. 2020) and general pickers trained on filament segments; no like-for-like comparison with them has
been made. Filament picking is experimental in Celeris.

## The idea in simple terms

A filament in a noisy micrograph is like a faint road on a grainy aerial photograph: any small patch of it is lost in
the grain, but a ruler laid along the road collects the faint signal over its whole length. The bar tracer lays a short
ruler at every position and angle, keeps the angle that collects most, and walks along the road one step at a time,
allowing gentle bends but refusing to turn onto a crossing road. FilamentNet learns what a filament looks like from
examples you trust and gives the tracer a cleaner map to walk on.

## The model

**The bar score** (Pick in filament mode). The micrograph's slow variation is removed first (a Gaussian of 4 widths
with mirrored edges: otherwise a carbon edge on one side wraps around in the Fourier filters into a strong straight
"filament" along the opposite border). It is then prepared as for particle picking ([[pick]]: binned to width / 10 per
pixel, phase-flipped, white protein, band-passed), weighted by the CTF's magnitude $|\sin \chi|$ once more (with the
flip, the CTF applied twice: the matched filter for white noise) and low-passed to the bar's scale. The template is an oriented bar: a solid cylinder's projected profile across,

$$b(u, v) = \frac{\sqrt{R^2 - v^2}}{R} \qquad (|v| \leq R = w/2)$$

flat along $u$ for a length of 4 widths, zero mean and unit norm in its window, at 36 angles over 180°. Each *half* of
the bar (ahead of and behind the centre) is correlated on its own and the position's score is

$$S_\theta(x) = \sqrt{2}\, \min\left( c^{+}_\theta(x),\ c^{-}_\theta(x) \right)$$

so a bar centred beside a filament that crosses it with one end does not score. Scores are normalised by the
micrograph's *typical* local variance (the median over the micrograph), not each position's own: a filament's
contrast raises its own variance, and per-position normalisation made the score peak on a halo beside it. Finally
the score is a robust $z$ over the micrograph (median and 1.4826 MAD of the best-angle score).

**Tracing** (shared by the bar tracer and FilamentNet). Seeds are local maxima of $S$ over
position *and* angle with $z \geq 5$: two filaments crossing at one pixel are two seeds, each at its own angle. From
each seed, strongest first, the trace steps a quarter width along its direction in both senses; at each step it scores
the angles within the allowed bend (20° per width) and offsets up to 0.4 width across, and goes straight on unless
turning scores better by more than 5 %. It stops where the score stays below 2.5 for more than a width, at the
micrograph's real area less half a width, or where it runs into an already traced filament *at a similar angle*
(within half a width and 15° of that filament's own direction). A filament crossing at 30° or more, or running beside
another a width away, is therefore free to be traced on its own. The ends are then continued to the filament's real
end: where the trace stopped, the half bar ahead still overlaps the filament, and its score is linear in that overlap.
Spurs within half a width of earlier traces are trimmed, traces shorter than the minimum length (3 widths, or 2
segment steps when that is longer) dropped, and so is a trace with less than half a width of its length outside the
filaments already traced (a seed across a filament's own width, which then turned along it: the same filament
again; a filament crossing a dense bundle keeps more than that and stays). Side lobes (traces
within 2 widths of a stronger one, parallel, at under 0.6 of its score: the CTF-filtered image rings beside a strong
filament) are dropped, and the rest smoothed along their length (Gaussian, sigma one width).

**Edges.** A carbon or ice edge scores like a filament on its bright side. On an image without CTF correction or
high-pass, a filament has the same background on both sides; at a step edge the two flanks (0.65 - 1.0 width either
side) differ by more than 1.5 times the axis contrast all along. Filaments with more than 70 % of their length like
that are not kept.

**Segments.** Centres every `filament_step_a` along the smoothed trace (equal leftovers at both ends), each with

$$\psi_{prior} = \mathrm{atan2}(d_y, -d_x)$$

for the trace direction $(d_x, d_y)$: the in-plane angle at which a side view (tilt 90°) of a map with its helical
axis along $z$ projects that axis along the filament (RELION's rlnAnglePsiPrior; He and Scheres 2017). The trace's
direction is arbitrary, so the polarity is unknown: refinement tries $\psi$ and $\psi + 180°$ and keeps one per
filament. Every segment of a filament carries the filament's score (the median of its segments' scores), so a
threshold keeps or drops whole filaments.

**Gold-standard halves.** Filaments are dealt to the two half sets in a random order, each to the half with fewer
segments so far, so every filament is in one half.

**FilamentPick.** Clicked points (start, bends, end) are joined by a centripetal Catmull-Rom spline, with knots spaced
by the square root of the distance between points, $t_{i+1} = t_i + |p_{i+1} - p_i|^{1/2}$. It passes through every
point, and the centripetal spacing guarantees no cusps or self-intersections within a stretch between two points, even
for unevenly spaced points (Yuksel et al. 2011). It can still overshoot a little: through $(0, 0)$, $(1, 0)$, $(2, 0)$
and $(3, 1)$ the curve dips to $y = -0.057$ between the middle two points. Segments are placed along it as along a trace. The job
can start from traced filaments, which you keep, delete or redraw (with a score threshold).

**FilamentNet.** A U-Net with three poolings (receptive field about 5 widths) on the micrograph binned to width / 16,
phase-flipped, gives $P$(filament axis) per pixel. Labels are drawn on the fly on random crops turned by any angle,
some with a second crop added (crossings, filaments side by side), from the filaments as line segments:

| Distance from a trusted axis | Label |
|---|---|
| up to 0.15 width | positive |
| 0.15 - 0.3 width | left out |
| 0.3 - 0.6 width (the filament's body, where the axis is not) | negative |
| within 0.6 width of another filament candidate on a training micrograph | left out |
| elsewhere | unlabelled |

The loss is the non-negative positive-unlabelled risk (Kiryo et al. 2017; [[deeppick]]) with the class prior
$\pi$ = 0.15 x the trusted share of pixels (0.05 x with `trace_positives` off), plus the logistic loss of the
negatives, in single precision on every device. Every other filament candidate on a training micrograph is left
out of the loss: the bar tracer's filaments, kept or not; the filaments of a second, generous tracing (seeds from
$z$ = 3.5, traces from 1.5 widths, up to the micrograph's edge), which also follows the short pieces and the pieces
at the edges that nobody marks; and the stored candidates of the picking job the trusted filaments come from. Left
unlabelled, they would teach the network that the filaments nobody marked are background. The loss fixes only a
relation between the background's level and the probability on the trusted axes, and one training can end with
the probability low on every filament. After training, the job therefore measures the network: the median
probability on the trusted axes of its training micrographs, and the share of the unlabelled area at or above the
threshold, on the training micrographs and on up to 10 micrographs it was not trained on (the larger of the two
counts). While the first is below 5/3 of the threshold (0.5 for the default 0.3), the training is repeated with
a prior 4, 16 and 64 times larger; when the first network marks more than 15 % of the unlabelled area, once with a
quarter of the prior; and up to twice between two priors when the smaller one is too low and the larger one marks
the background. The first network that passes is kept, else the low one with the highest probability on its axes,
else the one that marks the least background, and the job warns when the network kept is low or marks the
background. With `trace_positives`, the bar tracer's confident filaments
($z \geq$ `trace_score`, 8) on up to 20 other micrographs are positives too; without it, half of the training crops
come from up to 20 other micrographs that hold no trusted filament, with every candidate on them left out
(background that the marked micrographs do not show). For picking, $P$ is averaged along lines
(two widths, each half on its own, the smaller kept) at 36 angles and traced by the same `trace_stack` (seeds at 0.5,
followed while above 0.15), ends cut back where the trace's probability falls under half its median. A filament's
score is its median line-mean probability.

## The algorithm

Pick in filament mode, per micrograph:

1. Flatten, prepare (bin to width / 10, flip, invert, band-pass), weight by $|\mathrm{CTF}|$.
2. Bar score stack at 36 angles, each half bar separately; robust $z$.
3. Seeds over position and angle; trace each, strongest first, with the direction-aware occupancy; extend the ends;
   trim spurs; drop short traces and side lobes; smooth.
4. Edge test on the uncorrected image; segments every step with $\psi_{prior}$, filament id, track length, bend.
5. Kept: filaments scoring at least the threshold (`threshold`, default 4), not edges, not in extreme-mean regions.
   With `region_filter` (default on, off on negative stain) traces are cut where they lie on contamination of the
   micrograph's region map before scoring (checked every eighth of a map pixel along the trace), and pieces shorter
   than the minimum length are dropped (also FilamentNet). The pieces of one trace stay one filament: one filament
   number, track lengths along the trace with the gap in them, one score, so a gold-standard split keeps them in one
   half. A map that calls more than 75 % of its micrograph junk is not believed and leaves the traces whole.
   `max_std` is not applied (a filament raises its own local standard deviation).

FilamentNet: build the training set (trusted filaments, the other candidates to leave out, the tracer's confident
ones on other micrographs or background micrographs), train (1000 steps of 8 crops of 128 pixels), then per micrograph the probability map, line stack,
trace, segments; the probability and direction maps are saved for the page.

**A network used again.** With `network` set to an earlier FilamentNet job, training is skipped: the job loads the
`filamentnet.pt` of the job that trained that network (followed through jobs that themselves reuse one) and traces at
its filament width and contrast. The width is fixed because the network sees the micrograph binned to width / 16; the
segment distance may differ. A job run again (resumed, or started again by the Live session) loads its own saved
network and skips the micrographs it has already traced.

**Beside a running job, and in Live.** The traced Pick and FilamentNet can also run beside a running motion
correction job or as the pick stage of a Live session: they trace the micrographs made so far, then new ones as they
appear, and keep every filament's segments in one half set as segments join later rounds.

FilamentPick: waits for you; Finish writes the picks table (drawn segments marked manual) as a Pick job's.

## In the code

The bar template: the cylinder's profile across, the soft ends along, the half-bar windows.

{{code celeris.filament.bar_templates}}

The score stack: low-pass to the bar's scale, normalisation by the micrograph's median local variance, the smaller
half-bar score.

{{code celeris.filament._score_stack}}

The tracer driver: seeds, the occupancy test, trimming, extension, side lobes.

{{code celeris.filament.trace_stack}}

The psi prior and the hand-drawn curve:

{{code celeris.filament.psi_from_direction}}

{{code celeris.filament.curve}}

Filaments into half sets:

{{code celeris.filament.half_sets}}

FilamentNet's labels from line segments:

{{code celeris.filamentnet.label_maps}}

## Settings

Pick in filament mode (the other Pick settings are described in [[pick]]):

| Setting | Default | What it changes |
|---|---|---|
| `filament_width_a` | 0 | Above 0 turns a Pick job into filament tracing (Å); the filament's diameter sets the bar, the binning, the spacing and Extract's box. |
| `filament_step_a` | 0 | Distance between segment centres along a filament (Å), usually a whole number of helical rises; 0: half the width. |
| `threshold` | (empty: 4) | The filament score kept (robust $z$ of the bar score); empty: 4. Every traced filament is stored, so the Pick page's slider keeps more or fewer whole filaments without tracing again. |
| `max_mean` | 3.0 | Drops segments in very dark or bright regions (thick ice, carbon): the largest local mean, in micrograph standard deviations. |
| `region_filter` | on | Cuts traces where they lie on contamination of the micrograph's region map (step 5 below); off on negative stain. |

FilamentPick:

| Setting | Default | What it changes |
|---|---|---|
| `filament_width_a` | 0 | Filament diameter (Å); 0: the traces job's (needed without one). |
| `filament_step_a` | 0 | Distance between segment centres (Å); 0: the traces job's, or half the width. |
| `threshold` | (empty) | The traced filaments kept from this score on when you begin editing (each micrograph's own can be set on the page); empty: the traces job's own picks. |

FilamentNet:

| Setting | Default | What it changes |
|---|---|---|
| `filament_width_a`, `filament_step_a` | 0, 0 | Diameter and segment distance (Å); 0: the positives' picking job's (the step: or half the width). |
| `threshold` | 0.3 | Median line-mean probability kept. The probabilities are not calibrated: on TMV (the set under *Reading the results*), recall of the refined segments 0.90 at 0.2, 0.89 at 0.3, 0.88 at 0.4 and 0.84 at 0.5. |
| `network` | 0 | An earlier FilamentNet job whose network is used as it is: no training, its width and contrast. 0: train on the positives. |
| `trace_positives` | on | Also learn from the bar tracer's confident filaments on other micrographs ... |
| `trace_score` | 8 | ... those scoring at least this (robust $z$; the tracer keeps 4 and above) ... |
| `trace_micrographs` | 20 | ... on at most this many micrographs without positives. With `trace_positives` off: this many micrographs without positives give background crops, their traced filaments left out. |
| `train_micrographs` | 0 | Use at most this many micrographs with positives (0: all). |
| `steps` | 1000 | Training steps (8 crops of 128 pixels each). |
| `max_mean` | 3.0 | Contamination filter: the largest local mean, in micrograph standard deviations. |
| `region_filter` | on | Cuts traces where they lie on contamination of the micrograph's region map (the motion correction job's map, else one made by the job), as for Pick; off on negative stain. |
| `dark` | on | Protein darker than the background (cryo); off for negative stain. |
| `curate` | 0 | A Curate job: only the micrographs it accepts are picked. |
| `seed`, `gpus` | 0, auto | Random seed of the training (runs vary: recall 0.86 to 0.92 on TMV over ten seeds); the GPU used. |

## Reading the results

- On TMV (EMPIAR-13339, 236 micrographs of 2048 pixels at 0.91 Å), on 58 filaments checked by eye on 17
  micrographs with crossings and bundles, the bar tracer's recall was 0.92 and its precision 0.97, and all 7
  X-shaped crossings were traced through. The reference for the other numbers is the 12,284 segments of a helical
  refinement on these micrographs (a segment found when within half a 28 Å step); it was made from the bar
  tracer's own picks, so the tracer's recall against it is 1 by construction, and a third of the tracer's picks
  were not extracted, so "precision" against it is at most about 0.66. FilamentNet, trained on 21 filaments of
  that refinement on 6 micrographs outside the 236 (mean and range over ten random seeds, default settings),
  found 0.89 (0.86 to 0.92) of the refined segments with 0.58 of its segments on them, 0.91 (0.84 to 0.96) of the
  checked filaments with precision 0.94, and 6.2 of the 7 crossings (5 to 7), after 21 s of training on an RTX
  4500 Ada. With `trace_positives` off: 0.91 of the refined segments (0.90 to 0.92), 0.93 (0.89 to 0.97) of the
  checked filaments with precision 0.94, 6.5 crossings. With trusted filaments taken from 6 other micrographs of
  the same refinement (23 filaments) the prior ladder trained 1 to 6 times: with default settings 0.89 of the
  refined segments and 0.92 (0.88 to 0.94) of the checked filaments over eight seeds, 6.9 crossings; with
  `trace_positives` off 0.37 to 0.91 of the refined segments over ten runs. The job's warnings say when the network kept
  is of the weaker kind (low probability on its own filaments).
- The micrograph figure draws each filament in its own colour with its id: a crossing should show two ids passing
  through, a bundle one id per filament. One id jumping between filaments at a crossing is the failure the tracer is
  built against.
- Segments overlap by design (step < box): their images share pixels. Never split one filament's segments between
  half sets, and expect the plain average of a whole Extract's power spectra to show lines at the segment step, not
  only at the helical layer lines.
- Use FilamentPick to clean up a few micrographs, then FilamentNet trained on them, when the bar tracer follows edges
  or misses filaments in your data; otherwise the tracer alone is the faster route.

## Pitfalls

- **Edges and gradients traced as filaments**: carbon and ice edges score like filaments on their bright side; the
  edge test removes most. Draw a few filaments by hand and train FilamentNet when the tracer follows edges.
- **Splitting a filament between half sets**: neighbouring segments overlap and share pixels; Celeris keeps every
  filament in one half set, and so must any export or re-split.
- **Polarity**: the trace's direction is arbitrary; the refinement decides between $\psi$ and $\psi + 180°$ per
  filament.

## References

{{refs he_scheres2017 wagner2020 ronneberger2015 kiryo2017 yuksel2011}}
