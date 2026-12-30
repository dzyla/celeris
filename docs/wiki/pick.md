# Pick and ManualPick: finding particles on micrographs

## In plain words

A micrograph is a large, grainy picture with perhaps a few hundred copies of the protein in it, each hardly darker
than its surroundings. Before anything else can be done with them, the program has to find them. This is called
**picking**.

The picker looks for spots of about the right size. It finds most of the particles, and also some things that are not
particles: ice crystals, clumps of protein, the edge of the support film. That is expected. A few wrong picks do
little harm, because the next step, 2D classification, sorts them out ([[class2d]]). A particle that was never picked
is lost. So pick generously, and look at a few micrographs to check that the circles sit on particles.

{{demo pick "How a picker finds particles, on a simulated micrograph, 1,280 Å wide, with 21 copies of beta-galactosidase (PDB 5A1A) in random orientations and one ice crystal. Protein and ice are shown bright. The template is a disc inside a darker ring. It is laid on every place of the micrograph, and the score says how much brighter the disc is than the ring around it. All scores together are the correlation map. Its peaks above the threshold are the picks. Move over either picture to place the disc. The pickers of Celeris work with the same idea and several refinements, described below."}}

Five things to try:

1. **Press "Slide the disc over the micrograph".** The correlation map is filled in as the disc moves. The particles,
   hardly visible in the micrograph, become bright spots, because the disc averages the noise away.
2. **Move over a bright spot and over a dark place.** Below, you see what lies under the disc, and the scores along
   the yellow line. A pick is a peak that rises above the dashed line.
3. **Show the answers, and move the threshold.** At 2.0 all 21 particles are found, together with 14 false picks. At
   3.6 only one false pick is left, but two particles are missed.
4. **Find the ice crystal.** It has the highest score of all. A good score means "bright and of the right size", not
   "a particle". 2D classification removes such picks later ([[class2d]]).
5. **Change the size of the disc.** If it is much too small, it finds spots of noise. If it is much too large,
   neighbouring particles melt into one peak.

## The problem

A micrograph is mostly noise at the scale of one particle: a protein of a few hundred kDa changes the recorded
intensity by a few percent, while the shot noise in each pixel is of the same order. Before a particle can be aligned,
classified or reconstructed, its position must be known. *Pick particles (automatic)* (Pick) finds candidate positions
on every micrograph by correlating it with a simple shape, a **blob**, or with **templates** (2D class averages, or
projections of a 3D map). *Pick by hand, then train* (ManualPick) starts from particles you click on a few
micrographs. It either returns exactly those picks, or turns them into templates and picks the rest the same way,
keeping your picks where you made them. Both write a table of picks, the particle
centres in Å with a score and a few features each, which [[extract]] reads. The quantity estimated is the set of
particle centres; the hard part is the threshold, because nothing on a micrograph says where the particles end and the
noise begins.

## The idea in simple terms

A particle is a compact object of known size. Averaged over its area, its signal adds up while the noise averages
down, so a micrograph smoothed to the particle's scale shows particles as blobs. Picking slides a disk of the
particle's size over the smoothed micrograph and records how well each position matches; the local maxima of that
score are the candidates. To decide which candidates are particles, Celeris makes a copy of the micrograph with the
same power spectrum but random phases. The copy has the same graininess at every scale, but its "particles" are
accidents of noise. Where the real micrograph has many more high-scoring peaks than the copy, those peaks are
particles.

The picture leaves out three things the sections below add: the CTF inverts the contrast of some frequencies (the
micrograph is phase-flipped first), particles of different shapes match different blobs (the micrograph chooses among
six), and many things that are not particles also match a blob (ice crystals, aggregates, carbon edges). Celeris picks
generously and leaves those to the region filter, the contamination filters and 2D classification ([[class2d]]).

## The model

**Preparation.** The micrograph is Fourier-binned to a pixel of about $D/16$ ($D$ = `diameter_a`, the particle's short
dimension; $D/20$ for template picking), phase-flipped with its fitted CTF ([[ctf]]), inverted when the particles are
darker than the background (`dark`, cryo-EM), and band-passed. With $\chi(k)$ the CTF phase and $k$ the spatial
frequency in Å⁻¹,

$$\tilde{F}(k) = F(k)\; \mathrm{sign}(\sin \chi(k))\; \left(1 - e^{-k^2 (2D)^2}\right)\, e^{-k^2 (D/8)^2}$$

The first factor gives every frequency the same sign of contrast, the second removes gradients over more than about two
diameters, the third removes noise finer than about $D/8$. The result is scaled to unit standard deviation, so the
particles are white on a grey background. A micrograph whose CTF fit failed, or a job whose MotionCtf ran with `ctf`
none, is not flipped.

**Normalised cross-correlation** (Roseman 2003). A template $t$ with zero mean and unit norm inside a window $W$ of
$n$ pixels is correlated with the prepared image $f$; at each position $x$ the sum is divided by the image's standard
deviation in the window:

$$\mathrm{ncc}(x) = \frac{\sum_{u \in W} t(u)\, f(x + u)}{\sqrt{n\, \mathrm{var}_W f(x)}}$$

This is the Pearson correlation of the template with the patch at $x$, between -1 and 1: brightness or contrast alone
does not score. All the sums are FFT convolutions. The plain disk (`blob_shape` disk) is a soft-edged disk of
diameter $D$ in a window of radius $1.4 \cdot D/2$.

**The automatic blob** (`blob_shape` auto, the default). Dividing by the patch's own variance lowers a particle's
score, because the particle itself raises the variance. The automatic blob therefore scores the raw correlation $c(x)$
against the correlation map's own statistics in a disk of radius $3D$ around $x$:

$$z(x) = \frac{c(x) - \langle c \rangle_x}{\sqrt{\langle c^2 \rangle_x - \langle c \rangle_x^2}}$$

The best shape differs by particle. Picked with each shape alone and scored against the deposited particle positions
(recall within half a diameter), T20S proteasome (EMPIAR-10025) is found best with a ring of 0.5 of the radius
(recall 0.89, against 0.16 for a disk of 0.4), beta-galactosidase (EMPIAR-10204) with a disk of 0.6 (0.83, against 0.09
for a ring of 0.75) ([data](https://github.com/dzyla/celeris/blob/main/records/data/blob-shape-vote.json)).
Six shapes are tried (disks of 1.0, 0.8, 0.6 and 0.4 of the radius, rings of 0.75 and 0.5), and the micrographs choose.
For each shape, the peaks of the micrograph and of its random-phase copies are counted above every score level $t$:
$R(t)$ real peaks and $N(t)$ peaks per copy. The shape's evidence on that micrograph is the largest excess of real
peaks over the copies' in units of the Poisson spread of the two counts,

$$e = \max_t \frac{R(t) - N(t)}{\sqrt{R(t) + N(t) + 1}}$$

The evidence of the first 8 micrographs is summed per shape, and the shape with the largest sum stays for the job
(scores of different shapes are not comparable, so they are not mixed). The job's settings then name the shape. On 35
EMPIAR entries with deposited particle positions (up to 40 micrographs each, every shape picked alone with the
job's thresholds, scored on the micrographs that did not vote), the recall of the deposited particles within a
quarter of the diameter was on average 0.009 below that of each entry's best shape (largest loss 0.09). A majority
vote for the shape with the most peaks above the copies' at a ratio of 0.25 lost 0.026 on average and 0.27 on the
beta-galactosidase tutorial (EMPIAR-10204), where it chose the disk of 0.4: that disk sits on the lobes of the
particle, so its picks lay 24 Å from the deposited centres (median) against 10 Å for the disk of 0.6, and it recovered
0.62 of the deposited particles within half the diameter against 0.83.

Any of the six shapes can also be set for the job (`blob_shape`, for example "disk 0.6"); the micrographs then do not
vote. A shape of one's own is worth trying when the picks sit beside the particles' centres or on parts of them.

**The random-phase copies.** A random-phase copy keeps the micrograph's amplitudes and replaces its phases with those of
white noise: the same power spectrum, no particles. The picker makes 8 copies of each micrograph and pools their peaks;
every count $N(s)$ below is per copy. Each micrograph draws its own copies, from a seed taken from its name, so the same
micrograph gets the same copies on every run and on every GPU. With a single copy drawn from one seed for every
micrograph, the number of picks of a job depends on the draw, and because the same random phases give nearly the same
copy of every micrograph, one unlucky draw moves every micrograph's threshold the same way; 8 copies per micrograph and
a seed per micrograph make the counts and the shape vote reproducible. The copies add milliseconds per micrograph, and
the 8 voting micrographs, which try all six shapes, take longer than the others.

**Artefacts.** A small, very dark object such as an ice crystal or an ethane drop can carry a large share of a
micrograph's power in the picking band on a small share of its area. A random-phase copy spreads that power over the whole image, so the copies' peaks rose and with them the
automatic threshold and the noise floor of every particle on the micrograph. Before the copies are made, the picker
therefore sets such artefacts to the background of the prepared image, in the image it scores and in the one whose
spectrum the copies take: pixels at 16 robust standard deviations or more, or whose local rms over a disk of a quarter
diameter is 8 or more, together with the pixels of 3 or more connected to them. The reference particles of six
benchmark sets (EMPIAR-10204, the CryoPPP sets of EMPIAR-10005, 10017, 10081 and 10345, and a sixth set; up to 40
micrographs each) reach 11.3 and 6.1 at most. The contamination filters (`max_std`, `max_mean`) still measure the image
as it is, and a micrograph without such an artefact is picked as if there were no masking. No candidate is taken on
the masked pixels. With a dark disk of 30 Å radius (15 robust standard deviations of the micrograph) added at a random place to
each micrograph of those six sets (24 to 100 micrographs each), the share of picks more than two diameters from it that
changed fell from 0.15 to 0.33 to between 0.008 and 0.034 on five sets, and from 0.023 to 0.003 on the sixth. A
fainter, larger disk (150 Å, 6 standard deviations) is masked only in part: the changed share fell from 0.02 to 0.27 to
0.02 to 0.20. On the micrographs as they are, masking against not masking, the recall of the reference particles
within half a diameter was the same or higher on all six sets (EMPIAR-10204: 0.876 against 0.828), the precision the
same or up to 0.021 lower, and the F1 score differed by -0.002 to +0.005 (scripts/pick_artefact_eval.py;
[data](https://github.com/dzyla/celeris/blob/main/records/data/pick-artefact-2026-12-10.json)).

**The automatic threshold.** Let $R(s)$ be the number of the micrograph's peaks with score at least $s$ and $N(s)$ the
same count on the random-phase copies (per copy). The **ratio rule** takes the lowest score at which the copies'
peaks are at most a fraction $\alpha$ = 0.75 of the real ones:

$$s_{\alpha} = \min \{ s : N(s) \leq \alpha\, R(s) \}$$

The **excess rule** counts how far the real peaks outnumber the copies',

$$E = \max_s \{ R(s) - N(s) \}, \quad \mathrm{over}\ s\ \mathrm{where}\ R(s) - N(s) \geq 3 \sqrt{R(s) + N(s)}$$

and takes the score of the best $4E$ peaks. $E$ is a lower bound on the number of particles, because the copy keeps the
particles' power and so produces some particle-like peaks itself; the factor 4 scales it up. Each micrograph's
threshold is the lower of the two scores, raised to at least `min_score` (z = 1.75). On an empty or sparse micrograph
$E$ is nowhere significant and the ratio rule alone decides. A candidate must also pass `noise_floor`: its plain
correlation with the shape (before the local standardisation) must reach the 0.3 quantile of the copies' peaks. The
local standardisation lifts weak peaks of empty ice to particle scores; the floor removes those, and the `min_score`
floor stops a micrograph whose copy holds few peaks from keeping every candidate.

The threshold is generous on purpose: 2D classification removes extra junk well, but cannot recover particles that
were never picked. On beta-galactosidase (EMPIAR-10204, the 24 movies of the RELION tutorial) the map from the excess
rule's 5,100 picks reached 3.09 Å against 3.16 Å from the ratio rule's 3,980 picks
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/pick-measurements.md#the-automatic-threshold)).
$\alpha$ is a ratio of peak counts, not a false-discovery rate: the random-phase copy keeps the particles' power.

**Picks not told from noise** (a warning only). After the threshold, the candidates are compared with the highest peak
of each of the first 4 random-phase copies. A micrograph whose best candidate does not beat all four is flagged: with noise
alone that happens with probability 4/5 (the micrograph's own maximum is the largest of 5 equally likely maxima with
probability 1/5). The flag does not change the threshold; used as a threshold it removed real particles too (on
EMPIAR-10204 up to 358 of 2,845 true picks;
[record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/pick-measurements.md#the-automatic-threshold)).

**Laplacian of Gaussian** (`blob_shape` log). The scale-normalised operator $-\sigma^2 \nabla^2 G_\sigma$ in Fourier
space,

$$K_\sigma(k) = 4\pi^2 \sigma^2 k^2\, e^{-2\pi^2 \sigma^2 k^2}$$

responds most to a disk of diameter $d$ at $\sigma = d / (2\sqrt{2})$ (Lindeberg 1998). It is applied at diameters from
`diameter_a` to `diameter_max_a` (0: 1.25 times `diameter_a`) in steps of 8 %, the best scale is kept per pixel, and
the score is that response in robust standard deviations of the map (median and 1.4826 times the median absolute
deviation); the threshold is 2. This is the operator of RELION's Laplacian-of-Gaussian autopicker (Zivanov et al. 2018).
The random-phase copy does not work here: a linear filter's peaks on the copy are as tall as on the particles.

**Templates.** Class averages of a Class2D or Select job, or 40 projections of a map spread over the sphere (a
projection and its opposite are mirror images, which in-plane rotation cannot produce), are resampled to the working
pixel, filtered as the micrograph, masked to a circle of radius $0.6 D$ and rotated in steps of one working pixel at the
particle's edge (`angle_step` 0, about 6°). With `template_ctf` on, each template is multiplied by the micrograph's
$|\mathrm{CTF}|$, so that it carries the particles' CTF amplitudes (the micrograph is phase-flipped, which fixes the sign
only). A position's score is the best normalised correlation over templates and angles. The automatic threshold is the
mode of the candidates' score histogram: below it noise maxima dominate.

**Peaks and features.** Candidates are local maxima at least `min_dist_frac` $\times D$ apart (greedy, best first),
with sub-pixel positions from a parabola through the score map. On crowded micrographs a smaller `min_dist_frac`
recovers more of the particles at the cost of more picks. Each candidate keeps its score, its local standard deviation relative to the
micrograph's median (`max_std`: carbon edges and ice crystals vary strongly) and its mean over two diameters in
micrograph standard deviations (`max_mean`: thick ice, carbon). Rows and columns at the border that barely differ from
their neighbours are padding from another program's motion correction; nothing is picked there.

**Region filter.** A small U-Net (Ronneberger et al. 2015) segments each micrograph, binned to about 8.5 Å per pixel,
into five regions: ice, support film, thick ice, edge and contamination. It was trained without hand labels: "ice" is
a disk around every published particle of the training sets (among them EMPIAR-10005, -10017, -10025, -10075, -10077,
-10093 and -10240), the other regions are the strong tails of the local mean intensity and local variance where no
particle is near. A candidate is dropped when its probability of ice, the maximum over half a diameter around it, is
below `region_min` (0.05). This limit asks only for some ice near a pick, so it keeps nearly every pick that lies on
a crystal or an edge: on seven hand-masked test sets it removed 0.2 % of the automatic blob picks on marked junk
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/pick-measurements.md)).

**Picks on junk.** What lies under the pick itself is judged by a second small U-Net, the **junk network**, learned
from hand-drawn masks of ice crystals, contamination, aggregates, hole edges and carbon film (the MicrographCleaner
data set, Sanchez-Garcia et al. 2020) and from curated particles as places that are not junk. It gives $P(\mathrm{junk})$
at about 17 Å per pixel. A pick is left out when $P(\mathrm{junk})$ > 0.4 at its position (the region map names it
contamination or edge), and also when $P(\mathrm{junk})$ > 0.3 and its centre (within 0.35 $D$) is darker than the ring
around it (0.6 to 0.9 $D$) by more than two robust spreads of that difference over the micrograph's picks: a small dark
speck. A pick beyond a hole edge, on the carbon film, is left out too when the hole holds picks at least half as dense
as the carbon side and the carbon passes at most 0.95 of the hole's electrons. Guards keep the rule from removing
particles: nothing is junk on a micrograph where the network calls more than three quarters of the image junk, or where
more than half of the best-scoring quarter of the picks would lie on junk (particles of high contrast taken for
crystals); the carbon rule is off where the region map calls the bright side film rather than ice and the dense side
the better ice, and off with `pick_on_carbon` (for a sample that adsorbs to the film, junk then counts only where the
region map sees a crystal or an edge too). Such picks get the value 0 in the pick column of the region filter, so the
filter, the Pick page's slider and every re-threshold leave them out, and a limit of 0 brings them back without picking
again. On seven hand-masked data sets that were not used for training (EMPIAR-10061, -10081, -10090, -10175, -10203,
-10217 and one without an entry; automatic blob picks), the network's average precision per pixel against the masks
was 0.75, against 0.37 for the edge and contamination classes of the region map; the rule left out 35.9 % of the picks
on marked junk (0.2 % with the region limit alone) and 1.37 % of those on clean ice (most in EMPIAR-10203, about 380 Å
particles). Two thirds of the picks on marked junk remain, mostly on small specks. Of the curated particles of eight
picking sets not used for training, 1.10 % were left out on average, at most 3.8 % on EMPIAR-10669, where some
particles lie on the carbon film (docs/training.md; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/pick-measurements.md)). The filter is not a filter for junk particles in ice: 2D
classification removes those.

**Membranes and filaments.** With `membrane` set, membranes (vesicles, enveloped particles) are traced first and the
picks are placed relative to them: *trace* only records each pick's signed distance to the membrane, *avoid* drops
picks on the bilayer, *outside* / *inside* keep picks within a distance band on one side, and *along* places candidates
at a fixed step along each membrane, for side views of proteins standing on it. A round vesicle is traced as one closed
contour from the evidence of its whole rim, also where the rim is faint or crowded with protein; for proteins on vesicles
use *along*; `membrane_offset_a` (75 Å by default, the distance of the protein centres from the bilayer's middle for proteins
of about 150 Å) is set to the distance of the proteins in the data, and 0 puts the candidates on the bilayer. With `filament_width_a` > 0, filaments
are traced instead and cut into segments; [[filaments]] describes that route.

**ManualPick.** Your clicked picks are cut from the prepared micrographs, centred and aligned into a few reference-free
2D classes: these are the templates (`templates`, 4). Template picking then suggests picks on `suggest` (4) more
micrographs for you to check. Each pick is scored by templates made from the *other half* of the picks, because
in-sample scores are higher and would make the threshold too strict.

The job ends in one of two ways (`picks_from`). With *manual* the output is the list of your picks and nothing else:
no templates are made and no micrograph is read. With *both*, every micrograph is matched with the templates,
including the micrographs you picked by hand (`repick_mine`). There the two lists are merged by one rule. Your picks
are written at the positions you gave them. A candidate of the templates closer to one of your picks than
`min_dist_frac` × the diameter, and never less than half the diameter, is the same particle and is left out. Half the
diameter is the distance at which **Extract particles** and the 3D jobs treat two picks as one particle, so no
candidate is left that could later replace your pick as its duplicate; where a larger distance is set in **Extract
particles**, or two picks become one particle when re-centred on a refinement, a pick made by hand is kept in
preference to a learned one. A candidate within 0.3 × the diameter of a
suggestion you removed is left out as well. The remaining candidates above the threshold are the particles you did not click, and they are added,
within two limits taken from your own picks on that micrograph. The templates score your picks there as they score
every candidate, so those scores show what a particle of this micrograph looks like to the picker. A candidate is
added only if it scores at least the 10th percentile of them (and at least the job's threshold). At most twice as many
candidates as you picked are added, the best-scoring first; more are added only if they score at least the lower
quartile of your picks, that is, if they look as good as most of what you clicked. The scores are those of your
clicked picks when at least 5 of them have a candidate, otherwise those of all your picks there, otherwise those of
the training picks. The limits apply to every micrograph that holds picks of yours, whether or not you finished
reviewing it. The limit by number is the exception: it is not applied to a micrograph that you did not review and that
holds fewer than 5 of your picks, because one particle added beside suggestions that were not checked does not say how
many particles the micrograph holds (on the synthetic test micrograph of tests/test_manualpick.py, 81 particles and one
hand pick, the limit by number removed a quarter of the particles and the score limit none). A micrograph picked by
hand therefore cannot receive many times more picks than you made from a picker that scores its candidates lower than
your own particles.

{{code celeris.manualpick.own_limits}}

{{code celeris.manualpick.cap_additions}}

The `source` column of the picks table records the origin of each pick (0: templates, 1: clicked, 2: a suggestion you
accepted).

{{code celeris.manualpick.merge_picks}}

The suggestions you remove act in three ways. From 3 removals they set the threshold: the score with the best
$F_1 = 2\,\mathrm{TP} / (2\,\mathrm{TP} + \mathrm{FP} + \mathrm{FN})$ on the micrographs you checked, where picks and wrong
suggestions occur in the proportion the next micrographs will have. (With fewer than 10 picks there it is the best
$\mathrm{TPR} - \mathrm{FPR}$, and without removals the 10th percentile of your picks' scores.) From 6 removals and 20 picks
on the checked micrographs a regularised discriminant on template matches and local statistics re-scores the candidates
found by the templates; it is switched on only when grouped validation improves, and it multiplies a score by the
fourth root of its estimated probability. From 12 removals the removed suggestions also form templates of what is not a
particle. Picks on micrographs without removals train the templates but not the discriminant, which would otherwise
learn the difference between micrographs. The approach follows EMAN2's interactive boxer (Tang et al. 2007).

The template correlation is computed in two ways with the same values: on a GPU by FFTs of overlapping tiles, on a
processor as one matrix product of every pixel's window with every rotated template, which is the faster of the two
there. Training scores only the positions around the annotated picks, and
bins each micrograph once.

Nothing is suggested or picked in the zones shaded red on the micrograph: regions much denser than the ice around them
(contamination, carbon edges), the carbon beyond a hole edge and regions denser than the micrograph (thick ice), each
grown by one particle diameter, and the junk found by the junk network that the pickers use (ice crystals and other
contamination, edges; *Junk found by the network*, on), taken as the network outlines it. As in the pickers, the
network's junk is not used on a micrograph where it covers most of the image or where most of the best-scoring quarter
of the candidates lie on it. On 7 hand-masked test sets (blob picks), the zones covered 25.2 % of the picks on marked
junk and 1.29 % of those on clean ice without the network's junk, and 44.8 % and 2.46 % with it. On 8 picking sets
with curated particles, 1.61 % of the particles lay in the zones without it and 2.04 % with it (the largest, 4.00 to
5.73 %, on a sample that adsorbs to the carbon film; switch the option off for such a sample) ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/pick-measurements.md)). Painted zones (zone pen, `Z`) override both.

## A worked example

Figure 1 is a simulated micrograph: 150 different random particles of 160 Å (each six globular domains packed at
random, seen from a random direction) in a 4,096 Å field at
2 Å per pixel, imaged at 300 kV and 1.5 µm defocus, with white noise 100 times the particles' signal variance per
pixel. At this signal-to-noise ratio the particles are hard to see in the micrograph itself (left). Binning to 10 Å per pixel, flipping and band-passing (middle) bring them out, and the score map (right) shows
them as bright spots. The micrographs chose the disk of 0.4 of the radius.

{{figure pick-blob "The automatic blob picker on a simulated micrograph (150 different random particles of 160 Å, each six globular domains, 2 Å per pixel, 300 kV, 1.5 µm defocus, per-pixel signal-to-noise ratio 0.01). One quarter of the field is shown. Left: the micrograph, low-passed to about 30 Å for display. Middle: the prepared micrograph (binned to $D/16$, phase-flipped, band-passed, particles white). Right: the score $z$ with the kept picks, coloured by whether a true particle lies within half a diameter. Computed with `celeris.picking.blob_auto_candidates` at Pick's default settings."}}

Figure 2 shows how the threshold was set. The micrograph has 666 candidate peaks and its random-phase copies 703 each
on average; above $z \approx$ 2.4 the real peaks pull away. The ratio rule gives 2.53, which would keep 150 picks, 139
of them true (precision 0.93, recall 0.93). The excess is at most $E$ = 94.5, a lower bound on the 150 particles; the
best 378 peaks reach down to 1.46. The lower of the two is raised to the floor of 1.75. At that threshold 271 picks are kept:
147 of the 150 particles are found (recall 0.98) at a precision of 0.54. The right panel shows the trade-off: a
threshold of 2.5 would give a precision of 0.92 but lose 7 % of the particles, which cannot be recovered later, while
2D classification removes the background picks. The micrograph, the picks and these numbers are computed by
scripts/wiki_figures/movies.py (figures pick-blob and pick-threshold; the second shows the thresholds, $E$ and the
kept picks' precision and recall in the figure).

{{figure pick-threshold "Left: the number of peaks with a score of at least $s$ on the micrograph of Figure 1 and on its random-phase copies (per copy), their difference, and 0.75 times the micrograph's count. Dotted lines: the ratio rule's score, the score of the best $4E$ peaks, and the floor `min_score`; the automatic threshold is the lower of the first two, raised to the floor. Right: recall and precision of the kept picks against the simulated particle positions, as functions of the threshold."}}

## Choosing a picker

Each picker was run at its defaults, with the stated particle diameter, on 100 micrographs of seven public data sets,
and its kept picks were matched one to one to the deposited particle coordinates within half a diameter. The deposited
sets are the authors' final selections, so many "false" picks are real particles the authors did not keep: the
precision is a lower bound, most of all on EMPIAR-10444 and EMPIAR-10671. The region filter ran with its ice limit
alone, without the junk rule described above. The DeepPick column is the general model shipped before version 0.4.4
(threshold 0.3, four scales); the current model's average precision on held-out data sets is on the [[deeppick]] page.
Precision / recall (blob and DeepPick:
[data](https://github.com/dzyla/celeris/blob/main/records/data/deeppick-default-2026-11.json); LoG: [data](https://github.com/dzyla/celeris/blob/main/records/data/picking-precision-2026-11.json)):

| Data set | Blob (default) | LoG | DeepPick, general model |
|---|---|---|---|
| EMPIAR-10025, T20S proteasome | 0.37 / 0.79 | 0.42 / 0.45 | 0.37 / 0.97 |
| EMPIAR-10216, apoferritin | 0.65 / 0.91 | 0.95 / 0.39 | 0.95 / 0.98 |
| EMPIAR-10028, 80S ribosome | 0.78 / 0.99 | 0.80 / 0.99 | 0.82 / 1.00 |
| EMPIAR-10097, haemagglutinin, grids tilted 40° | 0.34 / 0.96 | 0.48 / 0.77 | 0.30 / 0.86 |
| EMPIAR-10671, CGRP receptor in a micelle | 0.12 / 0.90 | 0.15 / 0.73 | 0.10 / 0.99 |
| EMPIAR-10345, integrin with Fabs | 0.29 / 0.95 | 0.40 / 0.98 | 0.30 / 0.95 |
| EMPIAR-10444, CALHM1 | 0.10 / 0.99 | 0.20 / 0.85 | 0.15 / 1.00 |

No picker is best on every set. The blob picker has the highest recall or close to it everywhere, and is the only one
that keeps its recall on the tilted collection (EMPIAR-10097); its weakness is precision. At the automatic threshold
alone (without `noise_floor` and `min_score`) its false picks were mostly peaks on empty ice between particles (52 % of
them on EMPIAR-10345, 57 % on EMPIAR-10028) and, on crowded micrographs, picks in the gaps beside particles (92 % on
EMPIAR-10216, 48 % on EMPIAR-10025); the two floors remove much of the first kind (EMPIAR-10028: precision 0.33 to
0.78). The LoG picker is more precise on
EMPIAR-10345 and EMPIAR-10444 but loses half of the particles of the crowded sets (EMPIAR-10216, -10025). The trained
general model of [[deeppick]] is the most precise on large or symmetric particles (EMPIAR-10216, -10028) and finds more
of the crowded T20S, but under-calls the tilted collection. Template picking, as run with the classes a user would keep
from a first 2D classification, kept more picks than the blob at lower precision on EMPIAR-10345, -10671 and -10444.
After 2D classification (Extract, then Class2D with 50 classes) the share of particles in good classes followed the
pick precision: 0.65 (blob) against 0.99 (DeepPick) on EMPIAR-10216 (false picks and floors:
[data](https://github.com/dzyla/celeris/blob/main/records/data/picking-precision-2026-11.json)).

## Picking on denoised micrographs

With `pick_on` denoised, Pick and [[deeppick]] find the particles on the micrographs of the newest finished
[[denoise]] job of the input, fixed when the job is made, and Extract cuts the particles from the raw micrographs.
The Denoise job's copy is the micrograph Fourier-binned to 3 Å per pixel and denoised; its spectrum is padded back to
the raw micrograph's size, so the picker works on an image of the raw shape and pixel size and every position is in
the raw micrograph's frame. Each candidate's local standard deviation and mean, which the contamination filters
`max_std` and `max_mean` test, are measured on the raw micrograph: on a denoised micrograph empty ice has little
variance, and these filters, set on raw micrographs, removed most particles of EMPIAR-10345. A job is refused when the
Denoise job lacks a copy of a micrograph it would pick; it never falls back to the raw micrograph, which would mix two
score scales under one threshold.

Measured on five EMPIAR sets (a Denoise job trained from scratch on 48 micrographs for 300 s; scored on the 50
micrographs it did not train on), average precision raw /
denoised ([data](https://github.com/dzyla/celeris/blob/main/records/data/pick-on-denoised-2026-11.json)):

| Data set | Blob | DeepPick, general model |
|---|---|---|
| EMPIAR-10028, 80S ribosome | 0.90 / 0.89 | 0.91 / 0.89 |
| EMPIAR-10216, apoferritin | 0.89 / 0.95 | 0.97 / 0.93 |
| EMPIAR-10345, integrin with Fabs | 0.67 / 0.67 | 0.58 / 0.27 |
| EMPIAR-10444, CALHM1 | 0.29 / 0.29 | 0.30 / 0.23 |
| EMPIAR-10671, CGRP receptor | 0.15 / 0.18 | 0.18 / 0.22 |

The blob picker on denoised micrographs is better on two sets and within the run-to-run spread (0.01-0.02) on three,
and keeps far fewer false picks at its
automatic threshold where it gains (EMPIAR-10216: precision 0.65 to 0.95; after 2D classification the share of
particles in good classes 0.65 to 0.98), but it kept fewer of the deposited particles on EMPIAR-10028 (recall 0.99 to
0.96) and EMPIAR-10345 (0.93 to 0.82). DeepPick's general model, trained on raw micrographs, picks worse on denoised
ones on four of the five sets; a network trained on denoised micrographs from the same 2D selection gained on one set
and lost on two. The default stays raw. The table's DeepPick column is the general model shipped before version 0.4.4;
the current one is also worse on denoised micrographs, and DeepPick warns when it runs the general model on them
([[deeppick]], "On denoised micrographs").

## The algorithm

For each micrograph (on several GPUs at once when `gpus` gives several):

1. Load the dose-weighted micrograph and its CTF; prepare it (bin, phase-flip, invert, band-pass).
2. Score map: the blob shapes (auto: all six until the vote is in, then the chosen one), LoG, or the templates at
   every in-plane angle.
3. Candidates: local maxima at least `min_dist_frac` $\times D$ apart, sub-pixel positions, features; only inside the
   micrograph's real area.
4. Region map and each candidate's probability of ice, set to 0 where the junk network finds the pick on a crystal,
   an edge, a dark speck or the carbon film; the region map is saved for the page's overlay.
5. Kept: score at least the threshold (`threshold`, or the micrograph's automatic one with its `noise_floor`; with
   `learned_confirm` also the candidates below the automatic one that the general learned picker confirms) and at
   most `upper_threshold`, local standard deviation at most `max_std`, absolute local mean at most `max_mean`,
   probability of ice at least `region_min`.
6. Write every candidate with its columns and a keep flag. The Pick page's threshold slider and *Apply to all* change
   the flags of the stored candidates; nothing is picked again.

A Pick job made without a diameter waits until you measure one on a micrograph.

## In the code

The preparation every picker shares (bin, phase-flip, invert, band-pass); note the two Gaussian factors of the
band-pass:

{{code celeris.picking.prepare}}

The six blob shapes: a soft disk or a Gaussian ring at a fraction of the radius, zero mean in the window:

{{code celeris.picking.blob_shape}}

The two threshold rules on the sorted scores of the micrograph's peaks and of its random-phase copies' (pooled, counted
per copy):

{{code celeris.picking.fdr_threshold}}

{{code celeris.picking.excess_threshold}}

Peaks, minimum distance and features, shared by the blob, LoG, template and learned pickers:

{{code celeris.picking._candidates}}

Why a pick lies on junk: the junk network's limit, the dark-speck rule, the guard against particles taken for
junk, and the carbon rule, in that order:

{{code celeris.junkpicks.junk_reason}}

ManualPick's threshold from your picks and your rejections:

{{code celeris.manualpick.choose_threshold}}

## Settings

Pick:

| Setting | Default | What it changes |
|---|---|---|
| `diameter_a` | 0 | The particle's short dimension (Å): binning, blob size, window, spacing of picks, Extract's default box. 0: the job waits until you measure it on a micrograph. The setting that matters most. |
| `dark` | on | Particles darker than the background (cryo-EM); off for negative stain. |
| `blob_shape` | auto | auto: the micrographs choose among six disks and rings; one of the six by name (disk 1.0, disk 0.8, disk 0.6, disk 0.4, ring 0.75, ring 0.5): that shape, no vote; disk: the plain normalised disk (negative stain); log: Laplacian of Gaussian from `diameter_a` to `diameter_max_a`. |
| `diameter_max_a` | 0 | log: the largest diameter searched (Å); 0: 1.25 times `diameter_a`. |
| `threshold` | empty | Empty: the automatic threshold of each micrograph. A number: one threshold for all. Changed on the Pick page without picking again. |
| `upper_threshold` | empty | Picks scoring above this are dropped (very strong blobs: ice, aggregates). |
| `noise_floor` | 0.3 | Automatic threshold only: a candidate's plain correlation must reach this quantile of the random-phase copies' peaks. Chosen on the seven data sets above: precision rose on every set (EMPIAR-10028 0.33 to 0.74, EMPIAR-10216 0.53 to 0.64) for at most 0.9 points of recall. 0: off. |
| `min_score` | 1.75 | Automatic threshold only: its lowest value (z). Where the copy has few peaks (EMPIAR-10028, 280 Å ribosomes) the threshold otherwise fell to about 0. 0: off. |
| `learned_confirm` | off | Automatic threshold of the automatic blob only: a candidate below the threshold that scores at least `min_score` is also kept where the general network of [[deeppick]] picks the same place (within a quarter diameter). Preset **Crowded micrographs (learned confirmation)**. On six test sets it kept more real particles after 2D classification on crowded, high-contrast micrographs and fewer on a sparse, low-contrast set; three of the six were in the network's training data (measured with the network shipped before version 0.4.4; the current one confirms at a score of 0.2, chosen so that it keeps about as many candidates on five development data sets as the earlier one did at 0.5) ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/picking-crowded-threshold.md)). |
| `min_dist_frac` | 0.5 | The closest two picks may be, times `diameter_a` (crowded particles: 0.4). |
| `max_std`, `max_mean` | 2, 3 | Contamination filters: the largest local standard deviation (relative to the micrograph's median) and the largest absolute large-scale mean (in micrograph standard deviations). |
| `region_filter`, `region_min` | on, 0.05 | Drop candidates whose probability of ice is below `region_min`, and picks on junk (above). Off on negative stain. Filaments: no ice probability; traces are cut where they lie on contamination. |
| `pick_on_carbon` | off | Keep picks on the carbon film beyond a hole edge, for a sample that adsorbs to the film; junk then counts only where the region map also sees a crystal or an edge. |
| `templates` | 0 | Template picking: a Class2D, Select or ClassAverages job (its class averages), a Projections job (its projections), or a job with a map such as Refine3D, InitialModel, HeteroRefine, Class3D or Sharpen (projections of its map). |
| `template_classes` | none | 2D templates: only these classes (1-based); HeteroRefine / Class3D: the class whose map is projected. |
| `template_file` | empty | Templates from outside the project: an .mrcs of class averages (white protein) or an .mrc map. |
| `template_ctf` | on | Templates multiplied by the magnitude of each micrograph's CTF. |
| `n_projections` | 40 | Map templates: the number of directions over the sphere. |
| `angle_step` | 0 | In-plane step of the templates (degrees); 0: one working pixel at the particle's edge. |
| `membrane` | off | trace, avoid, outside, inside or along (above). |
| `membrane_bilayer_a` | 37 | Distance between the bilayer's head-group lines (Å). |
| `membrane_min_a`, `membrane_max_a` | 0, 0 | outside / inside: the band of distances from the membrane's middle (Å); 0: from half the bilayer plus half the particle diameter (a particle touching the membrane) to half the bilayer plus one diameter. |
| `membrane_offset_a`, `membrane_step_a`, `membrane_undecided` | 75, 0, drop | along: the pick's offset along the membrane's outward normal, the step between picks (0: `min_dist_frac` times the diameter), and what to do where the curvature does not decide which side is outside. |
| `membrane_threshold`, `membrane_min_length_a` | 1, 300 | Membranes kept: saliency relative to the automatic membrane threshold, and the shortest length (Å). |
| `filament_width_a`, `filament_step_a` | 0, 0 | Filament picking ([[filaments]]): the filament's diameter (Å) and the step between segments (0: half the width). |
| `curate` | 0 | Pick only the micrographs a Curate, Starred or BestMicrographs job accepts. |
| `pick_on` | raw | raw: the motion-corrected micrographs; denoised: the copies of the newest finished [[denoise]] job of these micrographs (blob and template picking), fixed when the job is made. Positions are placed on the raw micrographs and Extract cuts from them (below). |
| `figures` | sample | Control figures: sample (micrographs 1, 2, 5, 10, 20, 50, then every 100th, plus outliers), all, outliers, none, or a number. |
| `gpus` | auto | GPUs the queue runs the job on; several share the micrographs. |

ManualPick: `diameter_a` (0: measured in the picker first), `dark` (on), `templates` (4: the templates trained from the
picks), `suggest` (4: micrographs picked per *Suggest* for you to check), `min_dist_frac` (0.5) and `curate` (0), each
as above; `picks_from` (both: your picks and the picks of the picker trained on them; manual: exactly your picks, with
no training) and `repick_mine` (on: the trained picker also adds, on the micrographs you picked, the particles you did
not click; off: those micrographs keep exactly your picks).

## Reading the results

- **Picks per micrograph and the score histogram.** Expect more picks than particles: on the simulation of Figure 2,
  1.8 picks per particle; on the data sets above the blob kept 1.3 to 10 times the deposited count. 2D classification
  separates them.
- **The micrograph figure** draws the kept picks; picks along carbon edges or on contamination are what `max_std` and
  the region filter should remove. The region overlay on the Pick page shows the five regions and moves its limit
  live.
- **A region-filter warning** (more than half of the picks above the threshold removed) means the micrographs may be
  unlike those the network was trained on: lamellae, unusual supports. Check the overlay; switch `region_filter` off
  if it covers particles.
- **The noise flag** (`noise_pick_micrographs` in the summary, `pick_above` on the micrograph panel): micrographs whose
  best candidate does not beat the random-phase copies. Many flagged micrographs mean empty holes, or a diameter that
  does not match the particles.
- Next: [[extract]], then [[class2d]]. The particles of good 2D classes are the best training set for [[deeppick]].

## Pitfalls

- **A wrong diameter.** Too small, and the picker fires on domains or on the edge of each particle (two picks per
  particle); too large, and neighbouring particles merge into one pick. Measure the short dimension on a micrograph.
- **Crowded micrographs.** Blob picks fall into the gaps between close-packed particles (EMPIAR-10216 above). Lower
  `min_dist_frac` to 0.4, set `learned_confirm` on (preset **Crowded micrographs (learned confirmation)**), or use
  templates, [[deeppick]] or [[templatematch]].
- **Precision is not the goal of the first pick.** A strict threshold looks cleaner but loses particles that 2D
  classification could have kept; raise the threshold only after looking at the classes.
- **A sample on the carbon film.** Particles that adsorb to the support film are left out as picks on carbon. Look at
  the region overlay; set `pick_on_carbon` on, or lower `region_min` to 0 on the Pick page to bring them back.
- **Negative stain.** Set `dark` off, and prefer `blob_shape` disk; the region filter is off by default there.
- **Templates from a first 2D classification** carry its biases: a missing view is not picked. Keep the blob picks as
  the reference until the template picks are shown to classify as well.

## References

{{refs roseman2003 voss2009 lindeberg1998 zivanov2018 ronneberger2015 sanchezgarcia2020 tang2007 wagner2019 bepler2019}}
