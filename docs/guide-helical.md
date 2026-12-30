# Helical filaments: a step-by-step guide

This guide describes the processing of filaments and helical assemblies in the Celeris dashboard, from movies to a
symmetrised map. It uses the setting names shown in the forms; the corresponding names in the code are given in
`code style`. The wiki explains the methods behind each step: [filament picking](wiki/filaments.md),
[helical symmetry](wiki/helicalsymmetry.md) (with [layer-line indexing](wiki/helicalindex.md),
[symmetry scan](wiki/helicalscan.md) and [map search](wiki/helicalsearch.md)),
[amyloid initial model](wiki/amyloidinitialmodel.md) and [3D refinement](wiki/refine3d.md).

The worked example is tobacco mosaic virus (TMV; EMPIAR-13339, 242 micrographs at 0.91 Å/px). The helical map
(13,125 segments) agreed with PDB 6SAE, a model from another data set, to a map-model FSC 0.5 of 2.12 Å (measured in the mirrored
map, the hand that fitted the model); it reached
2.04 Å at 0.91 Å/px by the FSC 0.143 between its half maps (corrected, masked; the half sets were made by filament at
the poses of an earlier refinement, so this is not an independent check) and the mirrored map an FSC 0.5 against the
deposited map EMD-55006 (refined from the same images) at 2.07 Å ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-rerun.md)). The TMV examples come from
several runs of this route on the same micrographs, which differ in picking and class selection; each example states
its count.

The job types specific to filaments are experimental in the dashboard: **Pick filaments by hand**, **Learned filament
picking**, **Helical symmetry** and **Amyloid initial model from 2D classes**. They are tested on three data sets (TMV; MAVS filaments, EMPIAR-10031; tau filaments,
EMPIAR-10230), and an unknown symmetry is not always found. The helical settings of **Pick particles (automatic)**,
**2D classification**, **3D refinement**, **3D classification** and **Multi-model refinement** belong to job types at
the release's alpha level. Check a helical result against a deposited map or model whenever one exists.

The [helical tutorial](guide-tutorial.md#helical-filaments-tobacco-mosaic-virus) runs this route on 75 TMV
micrographs of EMPIAR-13339, with the symmetry stated from the deposited map.

All steps before picking are the same as for single particles; see [the single-particle guide](guide-spa.md). Masks,
sharpening and the 3D viewer are described in [the shared guide](guide-shared.md).

## The route at a glance

1. **Import movies** → **Motion correction & CTF** → **Curate micrographs** (optional), as for single particles.
2. **Pick particles (automatic)** with a filament width: filaments are traced, and segments are placed along them.
   Alternatively use **Pick filaments by hand**, or **Learned filament picking** trained on filaments you trust.
3. **Extract particles**, binned (TMV: 1.83 Å/px). Every segment keeps its filament number and its direction.
4. **2D classification** with the classes turned one way, then **Select classes**.
5. **Ab initio 3D** in C1, then a C1 **3D refinement**. At this stage the segments are treated as particles, without
   symmetry.
6. **Helical symmetry** on the 2D classes (optional, no map needed) and again on the C1 map: rise, twist and the point
   group about the axis, chosen on the job's page.
7. **3D refinement**, helical, from the C1 poses: the screw symmetry is imposed, and rise and twist are refined.
8. **Extract particles** again at full size, then cycles of **CTF refinement** and helical **3D refinement**.
9. Validation against a deposited map: **Map tools** (align) or **Map vs model validation**.
10. Several kinds of filament in one sample (polymorphs, decorated and bare filaments): **Multi-model refinement** with
    one rise and twist per class, or **3D classification** at the consensus poses (see Helical 3D classification).

Steps 5 and 6 can be skipped when the symmetry is known: a helical refinement from a lattice start requires no 3D map
(see From a lattice start).

When the symmetry is not known, steps 5 to 7 run in one go as the built-in workflow *Filament segments to helical
symmetry* (Workflows, applied to the 2D classification; see [Workflows](workflows.md)). A **Helical symmetry** job
indexes the layer lines of the 2D classes and scans their class averages, ab initio in C1 and a C1 refinement to 8 Å
follow, and a second **Helical symmetry** job searches the C1 map with the first job's candidates among its own. The
search queues the helical refinement itself (`then_refine` automatic). When the C1 map does
not resolve the rise, a coarse operator (k subunits taken as one, coarser than the map's resolution) is refined first;
a second search on that map chooses among its k fine candidates, and the fine refinement follows. On TMV (13,186
segments) the workflow took 82–87 s from the 2D classes and ended at 1.400 Å / 22.04° (see Search the map; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-guide-runs.md)).

## Pick filaments

### Automatic tracing (Pick)

Create a **Pick particles (automatic)** job on the motion-corrected micrographs and choose the preset **Filaments
(traced)**. It asks for two settings:

- **Filament width** (`filament_width_a`), in Å: the outer diameter of the filament (TMV: 180). Any value above 0
  replaces blob picking by filament tracing. The particle diameter (`diameter_a`) then defaults to the width.
- **Distance between segments** (`filament_step_a`), in Å: usually a whole number of helical rises, 10–30 % of the
  box. TMV used 28.16 Å, which is 20 rises. A value of 0 gives half the width.

Each segment receives a direction prior (`psi_prior_deg`), a filament number and its track length. The micrograph panel
draws the traced filaments; check a few micrographs before continuing. A filament is kept when its score (the median
robust z of the tracer's score along it) reaches `threshold`; empty means 4, the same for every micrograph. The Pick
page's threshold keeps or drops whole filaments. Segments in very dark or bright regions (thick ice, carbon) are dropped
by `max_mean`, and traces that look like the edge of a hole or of carbon are dropped. With `region_filter` on (the
default on cryo-EM, off on negative stain) each trace is cut where it lies on contamination in the micrograph's region
map (ice crystals, debris), and pieces shorter than the tracer's minimum are dropped. The pieces of one trace keep
one filament number, with the gap in their track lengths, so they stay in one half set. Filaments beside contamination
and on the map's edge class are kept, because on a type IVb pilus set (128 micrographs) those segments were kept by
2D selection and helical refinement nearly as often as others. The local-variation filter `max_std` is not applied to
filaments, because a filament raises the local variation itself.

### By hand, or learned (FilamentPick, FilamentNet)

- **Pick filaments by hand** (`FilamentPick`): click a filament's start, its end and intermediate points. Boxes are
  placed along the curve at the segment distance. Starting from a tracing job (input *traces*), you keep, delete or
  redraw its filaments. The job waits until you confirm on its page.
- **Learned filament picking** (`FilamentNet`): a network trained on filaments you trust (input *positives*: a
  FilamentPick job, a reviewed Pick job, or the segments kept by a Select or a refinement) picks the remaining
  filaments, including those at crossings. Its threshold (`threshold`, default 0.3) can be changed later on the Pick
  page. It also learns from the tracer's most confident filaments (`trace_positives`, on by default). On TMV
  (EMPIAR-13339, 236 micrographs; trained on 21 filaments drawn by hand on 6 other micrographs; mean of ten
  random seeds) it covered 91 % of the axes of the 58 filaments checked by eye, crossings and bundles among them
  (79 to 96 % over the seeds), at a precision of 0.94, and 89 % (84 to 91 %) of the 12,284 segments of a refined set;
  the bar tracer covered 92 % with 97 % of its picks on them ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-guide-runs.md)). Its
  page switches between the micrograph, the network's probability map, the probability map over the micrograph, and
  the filament direction, each with the traced filaments.
- **Review picks** works on any of these jobs. Click a pick to remove it, or reject a whole micrograph. Adding a box is
  refused on filament picks, because the box would have no filament or direction; draw such filaments with **Pick
  filaments by hand**.

## Extract segments

Create an **Extract particles** job on the picks. The preset **Filament segments (Nyquist ~3.7 Å)** saves 1.83 Å
pixels around the automatic box, which holds the filament width and its signal spread by the contrast transfer
function (CTF). For TMV this is a 329 Å box from 234 Å = 1.3 × the 180 Å width. Do not re-centre segments (leave
*Re-centre on aligned particles* empty), because re-centring moves them along their filament. Extract normalises each
segment on the background beside the tube, not in a ring.

For the final refinements, extract again without binning (no preset: **Nyquist ~2 Å (full)** saves 1.0 Å pixels and asks for a re-centring job, which segments should not
get).
The particles keep their uids, so the poses of a refinement carry over to them.

## 2D classification

Run **2D classification** with the preset **Filament segments (turned one way)**: 30 classes, written turned one way
(`one_way`). Each class is rotated in plane to match the largest class, with the filament along x, and the in-plane
angle of each particle is turned with its class. Classes of the same filament seen from opposite ends then look alike,
and later jobs remain consistent. The gallery shows the turned classes. Keep the classes that show the filament's
features, using **Select classes** (choose them in the gallery). The automatic Select (`mode` auto) was validated on
single particles, not on filaments, so choose by eye.

Filament segments are classified in helical mode by default (`helical` auto). The in-plane angle of each segment is
kept within a Gaussian prior (`helical_psi_sigma_deg`, default 5°, truncated at 3σ) of its filament's traced
direction, in either polarity, so that every class has its filament along x. On the same TMV segments the class axes
lay 0.8° from x (median) with the prior and 13° without it; the 23 Å layer line was at least as strong
with the prior, and the run took no longer ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-guide-runs.md)).

`helical_tube_a` masks the averages to a band of that width along the filament (off by default, 0). On TMV a 200 Å band
changed the strength of the layer lines little.

`filament_groups` sorts the filaments by the distribution of their segments over the classes (the class distribution
of each filament, as in Pothula et al. 2019). With a value of 2 or more, k-means clustering of these distributions
assigns every filament to a group, and each segment carries its group in a column of the classification's particles
table. Polymorphs that differ in crossover distance produce different 2D classes along their length, so the groups
are a first estimate of which filament belongs to which polymorph before **Multi-model refinement**. The log reports
how many classes each filament uses. Segments of one filament are different views, so each filament is expected to spread over
several classes.

## Find the helical symmetry

**Helical symmetry** (`HelicalSymmetry`) lists candidate helical symmetries (rise and twist per subunit, point group
about the axis) from whatever is given, and keeps the one the user chooses for a helical refinement. Its inputs:

- `segments`: filament segments, i.e. a 2D classification of them, a selection of its classes, or their extraction.
  The layer lines of the sum of their power spectra are indexed (Index the layer lines). When the segments are a 2D
  classification or a selection of its classes, their class averages are also scanned over the rise and twist window
  (`scan` automatic; Scan the class averages).
- `map` (or the file in `map_path`): a map of the filament. The layer lines of its side views are indexed
  (`map_layer_lines`), and its cylindrical autocorrelation is searched (`map_search`; Search the map). The map's
  layer lines are shown beside the search and do not enter it, so a search of a map alone gives the numbers of the
  search on its own. With segments given too, their layer-line candidates join the map search.
- `index`: an earlier **Helical symmetry** job, whose candidates (its chosen symmetry first) join the map search.

All methods share one window: the rise `rise_min_a` to `rise_max_a` (default 1–30 Å), the twist `twist_min_deg` to
`twist_max_deg` (default any) and `point_group`, the point group about the axis as you state it (default C1; it is
not searched). Layer lines and the scan do not see the hand; they
take the size of the twist over the window, and read a Dn group as its Cn.

On a filament 2D classification, the line *Layer lines and helical symmetry* under the class gallery opens the form
(*Index…*), or the job page's next steps suggest it. Once a job exists, the line links to it instead. The job page
starts with the chosen symmetry and a row of tabs: *All candidates* (one table of every method's candidates; the column
*from* names the method), then each method's own view: *Layer lines*, *Scan* and *Map search*.

Earlier projects have the job types **Helical symmetry from layer lines** (`HelicalIndex`), **Helical symmetry scan**
(`HelicalScan`) and **Helical symmetry search** (`HelicalSearch`), one per method. Their jobs keep their pages, and a
symmetry chosen on them still feeds a helical refinement; new jobs of these types are made through the Python API or MCP only.

### Index the layer lines

For segments the job shows, per class or for all segments together, three images of equal size with the filament axis
vertical:

- the class average;
- the sum of power spectra: the power spectra of all segments of the class, each rotated into the frame of the class,
  added together. This sum does not require the segments to be in register along the axis or at the same azimuth, so
  layer lines and their Bessel peaks are visible even where the class average blurs them. The index uses this image;
- the power spectrum of the sum, i.e. the power spectrum of the class average. It is coherent: it is cleaner where the
  segments are well aligned, and it loses the signal that averaging blurred.

A 2D classification of filament segments stores these spectra at the end of its run (computed from the particles it
already holds), and the job reuses them without reading an image. For a classification without stored
spectra, and for a filament extraction, they are computed from the particle images. `res_a` computes them on a finer
grid than the classification's working box, up to the particles' own Nyquist frequency. For an extraction, every
segment is rotated by its psi prior.

For a map, the axis is put on z (`axis` auto: the long axis of its density; z: the map's own z axis), and the map is
projected at `azimuths` angles about the axis (default 72). The mean of the power spectra of these side views
corresponds to the sum of power spectra of segments, and the power spectrum of their mean to the power spectrum of the
sum. Views are also shown in `azimuth_groups` groups of neighbouring angles. The page shows the map with its axis on z
in 3D beside the spectra.

Both spectra are displayed on a logarithmic scale. *background removed* divides each spectrum by its ring median,
which removes the Thon rings and the falling envelope. *Black* / *White* set the display levels, and 2× / 4× enlarge
the centre (low-order lines lie near the meridian on wide filaments). Pointing at a spectrum reads out the layer-line
height Z, its repeat 1 / Z (the pitch, for the first line of a one-start helix) and the resolution at that point.
*Predicted layer lines* draws the lines for a given rise and twist at the radius of the first maximum of each Bessel
order.

The index finds the layer lines, reads from where each line first peaks across the axis which Bessel orders it can
hold (with the filament radius `radius_a`: half the picking's filament width, the class average's edge, or the map's
radial density profile), and ranks the helical lattices (rise, twist, Cn) that explain the lines within the rise range
`rise_min_a` to `rise_max_a` (default 1–30 Å). For segments the ranking is a consensus of all segments and the largest
classes (`consensus`). The table gives for each candidate the share of the lines' weight it explains, the predicted
lines that were not observed, and its coarse operators: k subunits taken as one, coarser than `coarse_res_a`, each with
its k fine candidates. *Show* draws the candidate's lines on the spectra. With both inputs, the job reports whether the
best candidates of the segments and of the map agree.

The index has two limits. It gives |twist|, not the hand. And lattices of the same pitch whose Bessel orders differ
by one predict the same line positions; only the radius at which the lines peak tells them apart. The table marks such
lattices ("same lines as #k"). On TMV (about 13,200 segments in 30 classes) the index ranked 1.370 Å / 21.60° first
(50 subunits in three turns, the same 22.8 Å pitch) and the true 1.399 Å / 22.04° (49 in three turns) second. A
refinement started from the first lattice stays on it and reports the same half-map resolution (3.65 Å, the Nyquist
limit of those images), while its FSC against EMD-55006 is 0.10 at 8 Å ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-guide-runs.md)). Therefore score the first few candidates on a
map (*Search a map with this index…*: a **Helical symmetry** job on the map with this job as its `index` input), or let a
helical refinement decide among them by trials (`helical_candidates`, see From a lattice start). On MAVS (EMPIAR-10031)
5.02 Å / 101.3° ranked first on the classification's own spectra.

On TMV (about 14,100 segments) the 23 Å and 11.5 Å layer lines appear in both spectra of a class. Over all segments of
the 0.91 Å/px extraction they appear only in the sum of power spectra. The power spectrum of the plain average instead
shows lines at multiples of 1 / 28 Å, which arise from the 28 Å step between overlapping segments of one filament. The
meridional reflection at 1 / 1.4 Å lies beyond Nyquist at these pixel sizes.

### Choose the symmetry

The job proposes and never applies a symmetry. *Choose…* on a candidate row, or *Choose these values…* with a rise,
twist and point group typed, asks for confirmation and then stores the choice on the job; the job page shows it, with
earlier choices below. From then on the job is an input of a helical **3D refinement**: its input *Helical symmetry
from* takes the job, and the form fills the helical rise, twist and point group (`helical_rise_a`,
`helical_twist_deg`, `helical_sym`) and opens the Helical section. **Multi-model refinement** (one value for every
class) and **3D classification** have the same input. Values typed on the refinement form that differ from the chosen
ones are refused, except the sign of the twist: the hand is the user's choice. A refinement made on a job with nothing
chosen is refused with a pointer to its page. *Lattice start…* opens a helical refinement of the segments from a
cylinder carrying the row's lattice.

The choice can be changed while no job made with it exists. After that, a different choice asks whether to make a
copy of the job (same spectra and candidates, a different number) that carries it, so that the jobs already made keep
the symmetry they were made with. A job that searched a map holds a symmetry before any choice: its best family (see
Search the map).

### Scan the class averages

The scan (`scan`) scores helical symmetries over the window by how well each predicts the filament's 2D class
averages. It needs class averages: the `segments` input is then a 2D classification of filament segments, or a
selection of its classes (*Automatic* runs it for these and skips an extraction; *Yes* refuses an extraction). The
twist window is read as the size of the twist (any twist: 0–180°), and only lattices of the stated `point_group` are
scanned.

Under a candidate, one class average is a set of views of the helix: the image moved along the axis by k rises is the
view at k twists about the axis. The job predicts each such view from the others, at every row and spatial frequency,
with the Bessel orders that the filament's radius allows (`radius_a`), and scores the agreement of each view with its
prediction. A view never predicts itself, so the score measures agreement with data the candidate was not fitted to.
The score of a candidate is the mean over the largest classes (`max_classes`, default 16), with its standard error
over them. The class averages are Fourier-cropped to `res_a` (0: their own Nyquist frequency) and, with `whiten` (on
by default), divided by the square root of their mean amplitude spectrum, so that the weak layer lines of the subunits
count against the strong lines of the 1-start helix (`scan_res_a` is the scan's `res_a`; the job's `res_a` sets the
layer lines' grid). The layer lines of the segments' sum of power spectra act as a
filter: only lattices that explain at least 60 % of the best share of the observed lines are scored (`max_scored` caps
their number), and the best local maxima are refined on grids three times finer.

The scan proposes candidates and does not apply one. Its tab lists `n_keep` candidates (default 20) with their score,
its error, the share of the observed lines each explains, and the ambiguities that the class averages cannot resolve:

- the hand: twist and -twist give the same score;
- lattices of the same 1-start pitch, and Bessel order shifts of one lattice, which differ only in lines too weak to
  be seen at the scan's resolution;
- multiples of a screw (every second subunit of a true helix is also consistent with the class averages);
- ties: candidates within two standard errors of the best, the difference paired over the same classes.

A symmetry is chosen from the scan's rows as from any other (*Choose…*; Choose the symmetry). *Refine3D (lattice
start)* and *Other hand* open a helical refinement of the segments from a lattice start with a candidate's values, in
either hand.

On the class averages of a type IVb pilus (EMPIAR-13411, scanned at 8 Å
over rise 1–20 Å, twist 40–140° and C1–C6; the deposited map EMD-60902 has 8.014 Å / 94.553°, C1), the first
candidate was 7.97 Å / 94.0° in C1 (score 0.691 ± 0.010), followed by 7.97 Å / 86.0° (0.675 ± 0.009), its mirror
about 90°. On a second classification of the same data, 8.03 Å / 94.0° ranked first.
Each scan took about 1 s on one GPU after the layer-line filter ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helicalscan-pilus.md)).

## C1 map: ab initio and C1 refinement

1. **Ab initio 3D** from the Select job (or the Class2D job) with C1 symmetry. The hand of an
   ab initio map is arbitrary.
2. **3D refinement** of the ab initio map in C1, with Particles = the Ab initio 3D job (its poses and map are taken
   with it). Segments are refined as particles. The half sets are split by filament, so that no filament contributes
   to both halves (the log reports "gold-standard halves by filament").
3. Optional: a **CTF refinement** with the preset **Wide defocus search (micrograph CTF far off)**, followed by another
   C1 refinement.

A C1 map of a helix shows subunits blurred around the axis. This is expected, and the helical refinement resolves it.

## Search the map

On the page of the C1 refinement, *Next* suggests **Helical symmetry** on its map when the particles are filament
segments. The map search (`map_search`) covers a rise of 1–30 Å (`rise_min_a`, `rise_max_a`) and any twist under the
point group about the axis that you state (`point_group`, default C1). The axis is located and placed on
z (`axis` auto). Narrow the rise range if the rise is approximately known. A rise finer than the map's resolution
cannot be detected. For example, the 4.75 Å rise of amyloids requires a map better than ~4 Å; `lowpass_a` can help.
For a map from a helical refinement (or a deposited helical map, already on z), search the map without its solvent
mask (the job takes the refinement's unmasked map by default) and set `axis` to z. A masked map gives the
autocorrelation a sharp edge, and `axis` auto can tilt the axis of a helical refinement's map.

The *Map search* tab shows:

- **Score landscape**: the correlation of the map with its copy displaced by one screw step, over (twist, rise).
  Circles mark the candidate families.
- **Candidates**: families, each consisting of a generator and its multiples. They are ranked by the product of the
  score, the fraction of the map's strong correlation peaks that the family covers, and the fraction of its steps that
  are peaks. A screw along a continuous groove has few steps that are peaks. The first row is the generator of the best
  family.
- **Map**: the symmetrised map of the selected candidate (computed for the best few families: `maps`, default 3).
  Compare it with the C1 map in the 3D viewer. The correct symmetry sharpens the subunits.
- **Model scores** (`model_score`, on by default): a second opinion on every candidate, and on lattices indexed from
  the map's own layer lines. The *mock* column is the correlation of a model built from the map's subunit, placed at
  the candidate's lattice points, with the map (with half maps: fitted on one half, scored on the other); the *cv*
  column is each half map symmetrised with the candidate and compared with the other half. Both are given as z
  against `model_null` random screws of the same point group (default 24), each refined locally as the candidates
  are; z ranks a screw against them and is not a p-value. *model #* ranks first the candidates of one point group that
  symmetrise the half maps as well as the best one (a generator and its multiples alike), ordered by the mock model,
  which prefers the generator. The families are not reordered and nothing is imposed: when model # 1 is not family
  1's generator, a warning names both. Compare their symmetrised maps before choosing. A warning that the best screw
  "scores no better than its rise without twist" means that the map does not resolve the subunits around the axis:
  refine it further in C1 before searching.
  The half maps are read whenever the input has them; `halves` only decides whether they are symmetrised too.

On TMV the search finds the screw with the sign of the C1 map's hand, which ab initio chose at random; TMV is
right-handed (+22.04°).

Further settings:

- Layer-line candidates: those of the job's own segments (not of its map, whose layer lines are only shown), and
  those of the `index` input (an earlier
  **Helical symmetry** job: its chosen symmetry first, then its candidates). The best `index_candidates` of them
  (default 6, both hands) join the search, and a table on the tab scores each of them on the map.
- `then_refine` (default off): queue the helical refinement of the map's particles when the search ends. *Coarse
  first, then fine* refines a coarse operator first: the strongest correlation peak of the map whose rise is coarser
  than the map's resolution. Such a lattice point is a true symmetry even when the search's best is not. A second
  search on that map then scores the coarse operator's fine candidates and queues the fine refinement. *From the
  best layer-line lattice* refines the segments (the `index` input's, else the job's own) from a lattice start, without
  using the map.
  *Automatic* takes the best layer-line lattice when the map is coarser than 10 Å and layer-line candidates are given
  (segments, or the `index` input), the coarse route when
  the best rise is finer than half the map's resolution or the search was ambiguous, and the best candidate otherwise.
- `coarse_rise_a`, `coarse_twist_deg`, `coarse_k`: a coarse operator known from a lower-resolution map. Its fine
  candidates rise / k, (twist + 360 m) / k are scored, and the best of those that cover the map's strong peaks becomes
  family 1.

The workflow *Filament segments to helical symmetry* on TMV shows why the C1 map is refined to 8 Å only. On the 8 Å C1
map the search's own best was 1.856 Å / 29.18° (the right pitch, a wrong rise). The coarse operator taken from the
map's strongest peak was 22.41 Å / −7.56°, which is 16 × the true screw. After the coarse refinement the
second search chose 1.399 Å / 22.05° among 253 fine candidates, and the helical refinement refined it to
1.400 Å / 22.04°. That map agrees with EMD-55006 at FSC 0.77 / 0.75 / 0.76 at 8 / 6 / 4 Å, as well as a helical
refinement after three rounds of CTF refinement did (0.76 / 0.74 / 0.75; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-guide-runs.md)).

The helical refinement that `then_refine` queues takes the search's held symmetry through its *Helical symmetry from*
input when its values are those (a coarse operator is given as values). With layer-line candidates (the `index` input,
else the job's own segments) and `then_refine` automatic, the search's best or the coarse operator must lie on one of
their lattices (a symmetry chosen on the `index` job counts as one). When neither does, or when the map holds no poses,
the refinement starts from the layer-line lattice instead: the chosen symmetry with its twist's sign when one was
chosen, else the best. Because the index does not always rank the true lattice first (see Index the layer lines), the
refinement then receives the three leading distinct lattices as `helical_candidates` and decides among them by trials (see From a lattice
start). A correlation peak of the map that is turned by less than 1.5° is a translation along the axis, not a screw of
several subunits: it lies on every lattice of that repeat or on none, and it is never taken as the coarse operator.

In six repeats of the workflow on TMV, all six ended at the deposited symmetry ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-guide-runs.md)). The route through the C1
poses is tried first; the lattice route is the fallback.

When the C1 map is too coarse to show a lattice at all (coarser than 10 Å), `then_refine` automatic refines the
segments from a lattice start with the best layer-line candidate. On MAVS (EMPIAR-10031, 11,711
segments) the C1 map reached only 14.9 Å, and the search there found nothing helical. The lattice refinement
from the index's 5.02 Å / 101.3° refined to 5.04 Å / 101.25° (deposited 5.06 Å / 101.21°) at 5.2 Å; the whole
workflow took about 4 min. Its FSC against EMD-6428 was 0.86 / 0.61 at 8 / 6 Å, with the map in the other hand,
because the index cannot tell the hand ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-guide-runs.md)).

## Amyloids: an initial model from 2D classes

Amyloid filaments (tau, alpha-synuclein, amyloid-beta) stack one cross-section every 4.75 Å with a twist of about
−1°, so they turn by 180° only every 700–1,000 Å (the crossover). The C1 route above does not work on them: segments a
few hundred Å long of a slowly turning ribbon hardly define an azimuth, and a C1 map shows no 4.75 Å rise to search.
The layer lines show the rise but not the twist: the twist puts lines at multiples of 1 / (2 × crossover), finer than
the Fourier sampling of segments a few hundred Å long. **Amyloid initial model from 2D classes**
(`AmyloidInitialModel`, Scheres 2020) builds the start from the 2D classes instead: each row of a class average is a
projection of the filament's cross-section at the angle its place along the crossover gives, so the cross-section, the
place of every class and the crossover are fitted together.

The chain is two built-in workflows. **Amyloid movies to 2D classes** imports the movies, runs MotionCtf, picks the
filaments with **Filaments (traced)** (it asks for `filament_width_a`, the widest width of one cross-section in Å, and
the microscope values), extracts the segments twice from the same picks (long boxes for this job and the boxes of the
refinement) and classifies the long ones. **Amyloid 2D classes to a helical map**, applied after the classification has
finished, takes that Class2D and the refinement's segments and runs the initial model with `then_refine` helical.

1. Extract the segments twice from the same picks: with the Extract presets **Amyloid segments in long boxes** (1,300 Å
   boxes saved at 4 Å pixels: one and a half crossovers of up to 870 Å; a box over 1,024 px is allowed here) and
   **Amyloid segments to refine (Nyquist ~3.6 Å)** (360 Å boxes at 1.8 Å pixels).
2. **2D classification** of the long segments with the Class2D preset **Amyloid segments (long boxes, tube from the
   filament width)**: `helical_tube_a` -1 takes 1.3 times the `filament_width_a` the segments were picked with. A
   `filament_width_a` much larger than the filament leaves few segments (the filament Pick keeps the traces that fit
   the stated width), a smaller one picks the background along it: take the width from a 2D class or a micrograph.
3. **Amyloid initial model from 2D classes** on that Class2D (input `class2d`) with `use_classes` naming the classes
   that show the filament turning (two narrowest places along a long class; or a Select of them): the classes
   without a crossover (a filament lying flat, background, partial segments) carry no twist and, weighted by their
   segments, move the crossover away from the filament's own; left empty, every class of at least `min_particles`
   segments is used. Polymorphs side by side need a Select of one kind of filament. It takes the refinement's segments as `particles` and `then_refine` helical: `rise_a` 4.75 (the default),
   `protofilaments` as you state it (1 or 2), `hand` as you state it (left, the default, or right: the map's hand is
   not determined by the data), `crossover_a` only if a long class shows two narrowest places (else 0: searched from
   `crossover_min_a` to `crossover_max_a`, the range growing past either end while the best lies there). The page
   shows each class beside the model's crossover image, the cross-section and the score against the crossover.
   When the classes do not beat the same classes with their Fourier phases randomised by more than a threshold of the spread of the
   score over random starts, the job warns and gives both scores; the refinement is queued all the same. Give `crossover_a`, read from a
   long class, to replace the search.
4. The queued **3D refinement** takes the refinement's segments with Reference = this job, Poses none,
   `helical_rise_a` 4.75 and the job's twist, `helical_search` off; with `protofilaments` 2 a second refinement
   from it uses the pseudo-2<sub>1</sub> screw the job's summary gives (half the rise, 180° plus half the twist; tau
   PHF: 2.37 Å / 179.45°), again with `helical_search` off; **Sharpen** follows. While the map does not resolve the
   4.75 Å layers, refining the rise and twist only follows the ridge of equal crossover (rise / twist constant):
   without bounds, on tau PHF the rise went from 4.75 Å to 1.2 Å in six iterations, and from 2.375 Å to 1.41 Å in the
   pseudo-2<sub>1</sub> round ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/amyloidinitialmodel-tau-phf.md)). `helical_search` therefore stays within its bounds (3 % and 3° by default), and the
   log notes while the map does not resolve the layers.

Tau paired helical filaments (PHF; EMPIAR-10230, 150 of its 507 micrographs, one GPU): 77,111 segments traced at a
160 Å width, 31,170 of them within 30 Å of a deposited PHF segment. The 2D classification of the long segments
(24 classes, 883 Å boxes) gave a crossover of 780 Å and a twist of −1.096° per 4.75 Å (pseudo-2<sub>1</sub>:
2.375 Å / 179.45°; EMD-0259 deposits 2.37 Å / 179.45°, a crossover of 776 Å) in 7.5 min. The fit's own score is nearly
flat from 750 to 850 Å; the held-out score (each half of the classes fitted alone) peaks at 780 Å. The refinement
from this map, with the screw fixed, reached 5.35 Å (C1 screw) and 4.91 Å (pseudo-2<sub>1</sub>). Its
central section shows the two C-shaped protofilaments of EMD-0259 (correlation 0.43–0.47 at 8 Å, best over in-plane
turns, shifts and the mirror image). The C1 route of *Filament segments to helical symmetry* on the short segments of
the PHF-like classes (23,688) did not find the helix: the C1 map reached 10.9 Å, and neither the symmetry search nor the
refinement it queued from the index's best lattice gave an amyloid map ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/amyloidinitialmodel-tau-phf.md)).

## Helical refinement with pose refinement

The screw symmetry is imposed on each half map after every iteration. The pose of each segment is restricted by its
priors:

- tilt within 90° ± 15° (`helical_tilt_range_deg`);
- in-plane direction within 10° of the traced direction (`helical_psi_range_deg`);
- shift across the axis within 5 Å (`helical_shift_a`).

Along the axis, shifts are wrapped into ± rise / 2. With `helical_search` on, rise and twist are searched every
iteration (on the joined half maps first, then per half set) within the bounds `helical_rise_min_a` /
`helical_rise_max_a` and `helical_twist_min_deg` / `helical_twist_max_deg`. The z axis of the map is the helical
axis. While the job runs, its page plots the rise and twist of every iteration for each half set.

A wrong helical symmetry keeps a good half-map FSC, so the half-map resolution does not validate the symmetry. On the
type IVb pilus of EMPIAR-13411 (deposited EMD-60902: 8.014 Å / 94.553°, C1), refinements from a lattice start with
`helical_search` on and the default bounds gave these results ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-guide-runs.md)):

- started at 7.97 Å / 94.0° (the first scan candidate) or 7.97 Å / 93.6° (a layer-line index), they reached
  8.00 Å / 94.57° and 2.48 Å; aligned onto EMD-60902 they agree with it to FSC 0.5 at 2.59 Å. A second run of the
  start at 7.97 Å / 94.0° on a copy of these segments, with the same code and settings, stayed on another lattice
  (twist 92.15°, 2.86 Å), so this start is not a reliable route on this data set;
- on 1,000 of the movies (809,282 segments in the final map), a refinement started at the layer-line index's
  estimate reached 8.002 Å / 94.576°: 2.03 Å by its half maps, in the hand of EMD-60902. Its half sets were made by
  filament at the poses of an earlier refinement, and EMD-60902 was refined from the same images, so neither is an
  independent check; its FSC against EMD-60902 depends on the mask (0.5 at 2.09 Å in the refinement's own mask, not crossed without a mask), so it is not a measure
  of the map ([record](https://github.com/dzyla/celeris/blob/main/records/data/pilus-vs-emd60902-044.json));
- starts 2.5° off (8.10 Å / 92.0°) or on the second scan candidate (86.0°) stayed on their own lattice and still
  reported 2.80 Å, but their cFAR (the directional FSC area) was 0.22 and 0.35 against 0.70, and they agreed with
  EMD-60902 only to 43 Å and 25 Å;
- the symmetry held at 7.97 Å / 93.6° (`helical_search` off) reported 2.56 Å, yet agreed with EMD-60902 only to 13 Å.

Start within about 1° of the twist, refine each candidate that is further apart as a job of its own (or give them as
`helical_candidates`), and compare their resolution, cFAR, rise and twist trajectories (they should settle inside the
bounds, without a warning about a bound) and, where one exists, the FSC against a known map.

On the 3D refinement form the helical settings are grouped behind the switch **Helical refinement (filaments)** and
are hidden until needed. The switch turns on automatically when a helical value is set: by a helical preset
(such as **Helical refinement from C1 poses**), **Use in refinement**, or a rerun of a helical job. Choosing filament segments as the particles
also opens it, but with a rise of 0 the job remains an ordinary refinement, which is the C1 first step. Turning the
switch off clears the helical values, and turning it on again restores them. Helical values with a rise of 0 are
refused, because the job would otherwise run as a plain C1 refinement.

The presets **High resolution** and **Membrane or flexible** were validated on particles with point-group symmetry, not
on filaments. Helical refinement uses neither the automatic mask nor local regularisation, so use the helical
presets. Choosing another preset after the helical values are filled in leaves those values unchanged.

### From the symmetry search (recommended)

On the **Helical symmetry** page of the C1 map, click the candidate, then:

- **Use in refinement**: a 3D refinement form opens with *Particles* = the C1 refinement (its particles, its poses and
  its map as the reference). The switch **Helical refinement (filaments)** is on, and its settings are filled in: rise
  (`helical_rise_a`), twist (`helical_twist_deg`), point group about the axis (`helical_sym`), and refinement of rise
  and twist (`helical_search` on).
- **Other hand (…°)**: the same with the sign of the twist reversed. The start map is mirrored to that hand, and its
  poses are transformed with it. Use it when the hand of the filament is known. TMV is right-handed, so +22.04° matches
  EMD-55006.
- *Choose…*: the candidate becomes the symmetry the job holds (after a confirmation), for a refinement made later
  with the job as its *Helical symmetry from* input (see Choose the symmetry). Without a choice the job holds its best
  family.

Add a label and click *Add to the queue*. No further setup is required: the axis of the start map is placed on z by
symmetry correlation, and the poses are transformed with it.

### From an earlier helical refinement

A finished helical 3D refinement that refined its rise and twist (`helical_search` on) holds the symmetry it ended
with: the mean of the two half sets' final values, with its point group. Choose that refinement as the *Helical
symmetry from* input of the next 3D refinement, and `helical_rise_a`, `helical_twist_deg` and `helical_sym` are filled
with those values; other typed values are refused while the input is set. The refinement's page proposes this as a
next step (*refine again with the symmetry this job refined*). A refinement that kept the given values
(`helical_search` off) holds no symmetry and is not listed.

### From New job, with the preset

New job → **3D refinement** → Preset **Helical refinement from C1 poses**. The preset sets the map start
(`helical_start` map) and rise / twist refinement, and marks three settings *· set this*:

| setting | form label | what to give |
| --- | --- | --- |
| `helical_rise_a` | Helical rise (Å) | rise per subunit (TMV 1.40). 0 = not helical: the job refuses helical settings with a rise of 0 |
| `helical_twist_deg` | Helical twist (°) | twist per subunit, > 0 right-handed (RELION's sign convention; TMV +22.04). It fixes the hand: a start map of the other hand is mirrored |
| `helical_sym` | Symmetry about the axis | C1, or Cn / Dn about the axis. Leave *Symmetry* (`sym`) at C1 |

Then choose the inputs:

- **Particles**: the C1 refinement (its images and poses are taken with it; *Starting poses from* reads "from the
  particles"). For a later round, use the last helical refinement or the CTF refinement made from it.
- **Reference map**: leave empty, so that the map of the poses' job is used.

Poses from a job that did not impose the screw (a C1 refinement, ab initio) keep each segment's tilt, in-plane angle
and shift across the axis. Their rotation about the axis and shift along it are not in register with the stated
helix: a C1 map at 8 Å shows the filament's grooves, not its subunits. Both are therefore searched within the priors
in the first two iterations, the first of them at 30 Å, and the log and the job's summary say so. On the TMV tutorial
data (1.71 Å/px) the search reached 1.3993 Å / 22.036° and FSC 0.5 against the deposited map EMD-55006 at 3.4 Å in the
helical mask. From the same poses with local searches only, the refinement settles on the neighbouring lattice (50
subunits in three turns instead of 49: 1.374 Å / 21.60°), reports 2.43 Å, and agrees
with EMD-55006 only to 27 Å ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-guide-runs.md)). Poses of an earlier helical refinement, or of jobs that pass them on unchanged (a
selection, a CTF refinement, a 3D classification at fixed poses, symmetry expansion, a subtraction that does not
re-centre), are kept. Segments without psi priors cannot be searched within priors: their poses are kept and the job
warns. A helical heterogeneous refinement from such poses searches in the same way, its first iteration at 30 Å unless
`res_start_a` is changed from its default.

The other helical settings rarely need to be changed:

| setting | default | when to change it |
| --- | --- | --- |
| `helical_z_percentage` | 0.3 | central part of the box from which the symmetry is imposed, and the length of the Fourier shell correlation (FSC) mask (as in RELION); a fraction above 0 and below 1, and the central part with its soft edge of 8 pixels must fit the box |
| `helical_outer_a` | 0 | cylinder mask diameter; 0 = the Pick job's filament width (else the particle diameter) |
| `helical_tilt_range_deg` | 15 | segments that bend further out of the plane |
| `helical_psi_range_deg` | 10 | poorly traced directions (hand-picked curves) |
| `helical_shift_a` | 5 | segments far off the axis |
| `limit_tilt_deg` | 0 | a hard limit on the tilt in every search, e.g. 80 (tilt 80–100°), in addition to the tilt range above; see below |
| `helical_search` | off in a plain form; on in every helical preset and from the pages' Refine3D / Use in refinement / Lattice start | off: rise and twist stay as given. On: they are searched every iteration within 2 % and 1° of the last values, on the mean of the half maps while they are joined, then on each half map, never outside the bounds below; the log lists the values of each iteration and notes when the map does not yet resolve the nearest subunits of the helical lattice |
| `helical_candidates` | empty | several symmetries to decide among from a lattice or cylinder start, as `rise / twist; rise / twist`; filled by the symmetry search when it starts a refinement from the layer-line index. See From a lattice start |
| `helical_rise_min_a`, `helical_rise_max_a` | 0 (the rise given −3 % / +3 %) | a rough rise estimate: widen them; a result on a bound is warned about, because the best rise may lie beyond it. A scan candidate's Refine3D button fills them from the candidate's grid step |
| `helical_twist_min_deg`, `helical_twist_max_deg` | 0 (the twist given −3° / +3°) | as for the rise; the bounds have the sign of the twist. With one bound given and the other left at 0, the other is 3° from the twist but never beyond 0°, so that 0 can be stated as a bound (a twist of −1.2° with −3 and 0 stays left-handed). A competing lattice further away than the bounds (a near-tie of the scan) is not reached: refine it as a start of its own and compare the maps |

Choosing a preset after *Use in refinement* keeps the rise, twist and point group that the form already holds; the
preset fills in only the settings it defines.

The tilt range (`helical_tilt_range_deg`) and the limit on the views searched (`limit_tilt_deg`, under *Pose search*;
see *Limiting the views searched* under [Pose search](guide-spa.md#pose-search) in the single-particle guide) are both
hard; a segment's tilt has to satisfy both. The limit also applies to the search within the priors and to the polarity
flips, and it is drawn on the angular distribution figure. A Gaussian prior on the tilt (`helical_sigma_tilt_deg`) can
be used together with it: the prior pulls segments towards 90°, the limit sets the range they never leave. A limit that
leaves no tilt within the tilt range is refused. On TMV (about 11,600 segments after a CTF refinement) these settings
made no difference: a tilt range of 15°, a range of 30° with a 5° Gaussian prior, and either with a limit of 75 or 80
all gave 2.33 Å and FSC 0.75–0.76 at 4 Å against EMD-55006 ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-guide-runs.md)).

### From a lattice start (no 3D map yet)

Use this start when the symmetry is known (from the literature or a deposited map) but no C1 map exists: New job →
**3D refinement** → Preset **Helical refinement from a lattice start**.

- Particles = the Extract job of the filament segments. Poses and reference stay empty; the segments' direction priors
  are used.
- Set rise, twist and the point group about the axis.

The refinement starts from a cylinder carrying the helical lattice (`helical_start` lattice). The preset searches every
segment within its priors in the first 10 iterations and runs 22 iterations (`n_iter`), with the half sets aligned to
their joint map in the first 8 (`helical_lock_iters`).

TMV (19,058 segments at 1.83 Å/px): FSC 0.984 and 0.979 at 4 Å against EMD-55006 for the two hands (EMD-55006 aligned
to each map, in a soft cylinder; [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tierc-r74-helical-starts.md)). After a lattice start, run a
CTF refinement and then a helical refinement from its poses.

### From a featureless cylinder (no map, no lattice in the start)

New job → **3D refinement** → Preset **Helical refinement from a cylinder (no reference)**. No density enters the
start, so the map cannot be biased by a reference. Both half sets are aligned to their joint map for the first
`helical_lock_iters` iterations (8, at `helical_lock_res_a` 12 Å) and refined independently afterwards. Without this
joint phase the two halves settle in different frames of the lattice and remain at 16–33 Å (TMV). The rise,
twist and point group must still be given.

Measured:

- TMV (19,058 segments at 1.83 Å/px): from the featureless cylinder an FSC of 0.989 and 0.985 at 4 Å against
  EMD-55006 (the two hands), from the lattice start 0.984 and 0.979
  ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tierc-r74-helical-starts.md)).
- MAVS (EMPIAR-10031, 100 movies), 91,845 segments from a featureless cylinder: 3.88 Å; after a further refinement, a
  CTF refinement and a helical refinement 3.25 Å (91,724 segments), after a second CTF refinement 3.32 Å; map-model
  FSC 0.5 against PDB 3J6J 4.14 and 4.09 Å, and FSC 0.5 against EMD-6428 at 4.2 Å for both
  ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-rerun.md)).

A single cylinder start can converge to a wrong map that reports the same resolution. The job
therefore tries `helical_start_seeds` random starts (0 = 3 from a cylinder, 1 from the lattice; seeds
`helical_start_seed`, +1, …). Each start runs through the joined iterations alone, and only the start whose segments
fit their projections best continues to the end: a wrong start's segments fit their projections worse than a right
start's.

The **Helical symmetry** card lists each start's seed, its mean fit, the FSC of its map to the chosen start's map (to
the joined resolution, after a turn about the axis, a slide along it and a polarity flip) and which one was kept.
If the two best starts fit within 1 % of each
other but their maps disagree (FSC below 0.8), the job warns: the data do not decide the lattice.

On TMV (about 14,100 segments with the micrographs' CTF, one RTX PRO 4000), two runs of three starts each gave one map
from all three starts (FSC 0.99–1.00 to the chosen start's map): TMV was right from every start tried, so the extra
starts only confirm the map. Three starts took about three times as long as one (740–860 s against 282 s), because the
joined iterations are most of a run ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-guide-runs.md)).
On 19,058 TMV segments at 1.83 Å/px the three cylinder starts reached an FSC of 0.989 and 0.985 at 4 Å against
EMD-55006 for the two hands ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tierc-r74-helical-starts.md)). Set
`helical_start_seeds` to 1 to save this time when a map or model can check the result.

Several symmetries can be put to the test in one job. `helical_candidates` lists them as rise / twist pairs separated
by semicolons (for example `1.3696 / 21.604; 1.3985 / 22.040`; a third value gives the point group). Each candidate is
refined in a trial from its own lattice start, on whole filaments drawn at random until 5,000 segments are reached and
with the run's own iterations, and the run continues with the candidate whose segments fit their projections clearly
best. The **Helical symmetry** card lists each trial's mean fit, the cFAR of its half maps and the values it refined
to. When the fits lie within 2 % of the best, the trials do not decide: the first candidate given continues and the
job warns. On TMV (trials of at most 5,000 segments) the mean fits were 0.281, 0.309 and 0.281 for the index's three
lattices; the true lattice (0.309) continued and refined to 1.400 Å / 22.04° ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-guide-runs.md)).

A finished helical refinement also warns that its symmetry may be wrong when its half maps agree unevenly over
directions in a way the segments' views do not explain. Segments are side views of the filament, so a direction in
Fourier space is sampled more often the closer it lies to the helix axis, and a right map agrees best along the axis
and least across it. The plain cFAR (the smallest over the largest directional FSC area) is therefore below 1 for
right helical maps: 0.60 for the TMV map of 2.04 Å (EMPIAR-13339, 13,125 segments) and 0.33 for MAVS at 4.38 Å
(EMPIAR-10031, 6,060 segments). The warning uses the cFAR about the axis instead (0.94 for that TMV map): each
direction is compared only with the directions at the same angle to the axis or farther from it, and the warning is
given below 0.4 (with the directional FSC measured and beyond its noise). For the same reason a helical
refinement does not give the anisotropy and preferred-orientation warnings of a single-particle refinement; its
directional FSC is still measured and shown. Over the
helical refinements of TMV, MAVS and the type IVb pilus of EMPIAR-13411, wrong lattices read 0.00–0.29 (the 50 / 3
lattice of TMV 0.18, the pilus 92° lattice 0.09–0.29) and right lattices that refined 0.57–0.99 ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-guide-runs.md),
[record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-leftovers-044.md)). The warning can be
absent for a wrong symmetry: two pilus lattices held 1–2° from the deposited twist read 0.59 and 0.68 (the first was
warned by the plain cFAR, 0.47, the second by neither rule), a pilus lattice at 86° read 0.35 by the plain cFAR and was
not measured about the axis, and wrong lattices at 6–7 Å were missed by both rules, so its absence is no confirmation. Validate the result all the same: several starts
can share a wrong map. Compare the map with a deposited map or model.

### What the job page shows when it works

- The log (*Log* tab) reports, in order:
  - "gold-standard halves by filament";
  - "axis on z by symmetry correlation: … (the other hand; … with the twist's sign reversed, map mirrored)".
    This is the fit of the start map to the screw, and whether the map was mirrored to the hand of the twist;
  - the priors, and how many poses were moved into them;
  - "polarity: … segments against their filament's majority turned round". Each filament is assigned one direction;
  - in every iteration, "symmetry per half: rise … / … Å, twist … / … deg". The two halves should agree to ~0.001 Å
    and 0.001°.

  Local regularisation and the rescue searches are not used in helical refinement, and the log states this.
- Key numbers: the resolution (FSC 0.143 in the helical mask), then the refined rise and twist (and the hand), then the
  unmasked resolution, the sharpened resolution and the B-factor.
- The **Helical symmetry** card beside the map lists the rise and twist, the values of each half set (which should
  agree), the hand (and "start mirrored"), subunits per turn, pitch, the point group about the axis, the starting values,
  the number of filaments, and the hand check. It also plots rise and twist per half set over the iterations. "Rise and
  twist were held at the given values" means that `helical_search` was off.
- The FSC card (corrected, tight, loose, spherical, no mask, and the dashed secondary curve of the regularised half
  maps, which is not the resolution; see the single-particle guide) and the directional FSC. Filament maps are
  usually best resolved along the axis and worst across it (the segments are side views), so the plain cFAR of a right
  map can be well below 1 (0.33 on a right MAVS map and 0.60 on the right TMV map of 2.04 Å;
  [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-rerun.md)). Past the resolution the corrected curve should stay near 0 up to Nyquist:
  the last reconstruction holds data in every shell to one Fourier pixel below Nyquist, and the screw symmetry is imposed without adding content there.
  The "no mask" curve of a helical job tapers the top and bottom faces of the box over 10 Å, because the filament runs
  through them and the box is not periodic along the axis. If a curve rises again past its 0.143 crossing, the job
  warns, and the resolution is read from the curve before the rise.
- The half-set record under the FSC card ("Half sets kept apart, not a test of the map" when the evidence is
  there) lists what was checked: each filament in one half set, touching filaments
  together, whether a filament runs beside one of the other half, the iterations in which both halves aligned to their
  mean (`helical_lock_iters`: the halves are independent beyond that band), and CTF refinements fitted against each
  particle's own half map. Segments near a filament of the other half set at a crossing are listed but are not a leak:
  their shared pixels land at different 3D positions in the two half maps. A start from a featureless cylinder is a
  note, not a reason for doubt about the half sets: the FSC then shows that the halves agree, not that the lattice is
  right.
- The warning about a narrow range of views is not given for helical jobs, because segments are side views by nature.
  From a lattice start, "particles moved more than 10 degrees" is not reported either, because every segment starts at
  a random rotation about the axis.
- In the 3D viewer the subunits are sharp throughout the central part. Beyond the central `helical_z_percentage` the
  map is tapered.

TMV, from a C1 refinement (19,105 segments at 1.83 Å/px): two of three starts (1.399 Å / 22.01° and 1.408 Å /
22.03°, both hands) refined to 1.3995 Å / 22.036°, against 1.399 Å / 22.035° for the deposited map's own symmetry,
with an FSC against EMD-55006 of 0.986–0.988 at 4 Å; the third start (1.42 Å / 21.6°) stopped at the bound of its rise
search (1.3775 Å / 21.60°) ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/tierc-r74-helical-starts.md)).
The nominal rise of 1.408 Å was off by the error in the pixel size.

## Helical 3D classification

Two jobs classify filament segments in 3D. Both:

- keep each filament in one gold-standard half set;
- impose each class map's screw symmetry after every reconstruction;
- measure each class's FSC in the helical mask;
- test whether the class differences are reproducible.

Filaments that touch, such as one filament picked twice under two filament numbers or two crossing filaments, are also
assigned to the same half set, because their segments share pixels. The log of every 3D job reports how many such pairs
it joined.

- **Multi-model refinement** with `helical_rise_a` / `helical_twist_deg` (one value, or one per class in the order of
  the references, e.g. `4.75, 2.37`) and `helical_sym` per class: K references, each with its own rise and twist, and
  poses searched within the helical priors class by class. The references are maps (class maps of a helical refinement
  or of a **Helical symmetry** job that searched a map, with the axis on z) or "lattice": a cylinder carrying the lattice of that class.
  A lattice reference requires only the symmetry of a polymorph, not a map. With lattice references and no *Starting
  poses from*, every segment starts at its traced direction and is searched along the filament in the first
  iterations. Both half sets of a class are aligned to their joint map for `helical_lock_iters` iterations (8), as in a
  helical refinement from a lattice start. A lattice of round blobs defines no direction, and without the joint phase
  each half set chose its own: on the simulated two-twist mixture of the table below, every segment was in its correct
  class, but the two halves of each class were 27 Å apart.
- **3D classification** with `helical_rise_a` / `helical_twist_deg` (those of the consensus refinement) at its fixed
  poses: K maps with one screw symmetry, for differences that do not change the rise or twist (decoration, a bound
  partner, a conformation). It starts from the variability analysis (`init`, the default) or from random subsets.

`helical_classes` defines the unit that is assigned to a class:

- Filament (the default): a whole filament is one class. The evidence of its segments for each class is summed (divided
  by the number of segments overlapping each part of the filament), and the filament is assigned to the best class.
  RELION's helical classes are usually interpreted in this way afterwards, by a majority vote; here the vote is part of
  every iteration.
- Stretch of filament (`window`, with `helical_class_window_a`): each stretch of that length along the filament is
  assigned one class, so a filament may change state along its length.
- Segment: each segment is assigned independently.

Assessing the classes: the class table on the job page shows the rise, twist, crossover distance (180° × rise /
twist) and number of filaments of each class, and the summary counts the filaments with segments in more than one
class. `check_halves` (on) tests the class differences. The classes of each half set are computed from that half's
particles against that half's own references only. The difference between a class map and the mean of the class maps
of its half should then correlate with the corresponding difference in the other half: well above 0.3 for a real
difference, close to 0 when noise splits a single population. **Multi-model refinement** performs this test on the half
maps it already has (beyond the start resolution, or beyond the resolution to which the joint iterations aligned).
**3D classification** performs it by classifying each half set separately. A warning is issued when the differences are
not reproduced.

Simulated segments (40 filaments of 8 segments, 48 px at 4 Å; measured by tests/test_helical_classes.py) give these
checks. Two helices with the same rise and different twists (22 Å; 60° and 47°), from lattice references without poses,
classes per filament: at least 98 % of the segments in the right class, no filament split between classes, each class
map closer to its own screw than to the other (symmetry correlation above 0.9), and both class differences reproduced
by the half sets when the refinement is continued (::test_hetero_refine_helical_from_lattices). Decorated and bare
filaments with one screw, **3D classification** at the true poses: at least 98 % of the segments right, each filament
in one class, and both class differences reproduced (::test_class3d_helical_decorated); filaments of one state only
give class differences that the half sets do not reproduce (::test_class3d_helical_one_state). When the classes of a
filament sample stay in one, run the classification again with `init` random.

Measured on real filaments with two known polymorphs: tau filaments from the brain of a patient with Alzheimer's
disease (EMPIAR-10230, patient 2). The deposited lists assign each filament to the paired helical filaments (PHF) or the
straight filaments (SF). The data comprise 72,962 segments on 3,821 filaments, 77 % PHF, extracted at 1.725 Å/px.
References were the deposited maps EMD-0259 / EMD-0260, with rise and twist given per class; one RTX 4500 Ada. The
deposited lists were derived from a 2D classification, so they are a reference, not the ground truth ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-tau-polymorphs.md)).

| job | segments in their deposited class (balanced over PHF / SF) | maps / halves | time |
| --- | --- | --- | --- |
| **2D classification**, 50 classes, helical, `filament_groups` 2 | 92.9 % (filaments 90.1 %) | class purity 0.841 (not helical: 0.833) | 2.6 min |
| **Multi-model refinement**, the two maps, no poses, per filament | 68.7 % (75.9 %): SF 89 %, PHF 63 % | vs deposited, FSC 0.5: PHF class 8.9 Å, SF class 14.1 Å; halves r 0.71 | 35 min |
| the same, per segment | 60.0 % (63.9 %) | the same maps | |
| RELION 4 helical 3D classification, same particles and maps, one screw for both (SF's: RELION has one), 20 iterations, per segment | 72.3 % (69.2 %); a majority vote per filament afterwards 86.2 % (80.9 %) | 10.4 Å (SF's screw imposed on both classes) | 2.9 h |

On this data set the 2D route agrees best with the deposited lists, which were themselves derived from a 2D
classification. RELION's segment-wise classification followed by a majority vote separates them better than the
multi-model refinement of Celeris, whose SF class takes a third of the PHF filaments. Separate polymorphs by **2D
classification** with `filament_groups`, then refine each group separately.

## High resolution: re-extract, CTF refinement, refinement again

1. **Extract particles** from the same picks without binning (TMV: 0.91 Å/px, box 360).
2. **3D refinement**, preset **Helical refinement from C1 poses**: Particles = the full-size Extract job, *Starting
   poses from* = the binned helical refinement, and rise / twist = the refined values of that job (its Numbers card).
   The poses are matched by particle uid. TMV (13,125 segments): 2.27 Å.
3. **CTF refinement** of that refinement with the preset **Wide defocus search (micrograph CTF far off)**: ±6000 Å
   from 25 Å.
4. **3D refinement** again: Particles = the CTF refinement job, poses from the last helical refinement.
5. Repeat steps 3–4 with the default CTF refinement range while the resolution improves. TMV: 2.27 → 2.07 → 2.07 →
   2.07 Å (corrected masked FSC 0.143), 111–144 s per refinement on one RTX PRO 4500 Blackwell; with the Ewald sphere
   correction of step 6, 2.04 Å (1,195 s for the six refinements and four CTF refinements;
   [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/helical-rerun.md)).
6. Beyond ~2.5 Å on a wide filament (see [Ewald sphere correction](wiki/reconstruct.md) for when it matters):
   - set `ewald` in the refinement (Ewald sphere correction): auto takes the sign that the CTF refinement's
     `ewald_check` measured; otherwise set +1 or -1 by hand and try the other one too, because the wrong sign is worse
     than no correction (a helical refinement cannot try both signs itself: `ewald` both falls back to no correction);
   - run a CTF refinement with the even aberrations on (`fit_spherical`, `fit_astig4`, `fit_tetrafoil`). Its optics are
     applied when the held-out test passes (`optics_apply` heldout, the default);
   - refine again with `ewald`.

   TMV (13,125 segments, 300 kV; a map in the mirrored hand): the CTF refinement's check chose −1. In an earlier
   chain of the same route, from the same poses and settings, the three refinements reported resolutions within one
   Fourier shell of each other, while the map's FSC against the 6SAE model over 2.3–2.0 Å was 0.460 with −1, 0.425
   without correction and 0.310 with +1 ([record](https://github.com/dzyla/celeris/blob/main/records/figures/renders/NOTES_tmv.md)).

CTF refinement also fits beam tilt, trefoil and magnification (`fit_tilt`, `fit_trefoil`, `fit_mag`, on by default).
An isotropic magnification change is equivalent to a pixel-size change, and a
refined rise absorbs it. When the rise is to be reported in Å or compared with a deposited value, read it from a
refinement without the fitted magnification (turn `fit_mag` off), or calibrate the pixel size first; compare rises only between refinements on the same pixel scale.

**Particle polishing** and **Density modification** work on helical refinements as on any other refinement.

**Refinement rounds** on a helical refinement repeats steps 3–4 automatically. Each round's refinement keeps all
helical settings of the start, takes over the refined rise and twist, and continues from the previous map and poses.
Run it with `polish` off (or `ctf` off). With both on, the reconstruction between CTF refinement and polishing cannot
impose the helical symmetry, so the job is refused before it creates any stage job.

## Measure against a deposited map

- **Import a map** (an EMDB entry, e.g. 55006, with its half maps) or **Map tools** with `operation` fetch_emdb.
- **Map tools** with `operation` align: aligns your map onto the deposited one (rotation, shift and hand, with
  `check_hand`) and reports their FSC.
- **Helical symmetry** on the deposited map (`axis` z): TMV EMD-55006 gives 1.399 Å / 22.035°, the same as the values
  refined above.
- **Map vs model validation** with a deposited model: map-model FSC and per-residue Q-scores.

Assess a helical map against a deposited map or model, or by the FSC in the helical mask. The sharpening warning
about "density outside the mask" is caused by the z taper and is expected.

## Live processing of filaments

The **Live** page (see [the single-particle guide](guide-spa.md#live-mode)) runs filament picking while the microscope
collects. The Pick card's *new picker* row chooses the kind of picking job: blob, templates, traced filaments, or a
learned picker with a network trained before. For *traced filaments*, give the filament width (`filament_width_a`)
and, optionally, the distance between segments (`filament_step_a`; empty: half the width), then *Set up…*: the
**Pick particles (automatic)** form opens with these values and the Motion & CTF stage's micrographs, and the job it
makes becomes the stage's job. It traces each micrograph as it arrives.

A learned filament picker is trained once and then used for the rest of the session:

1. Draw some filaments by hand (**Pick filaments by hand**) on the first micrographs of the session, or take a traced
   Pick job you checked.
2. Train **Learned filament picking** on them (input *Filaments you trust*).
3. In the Pick card, choose the trained job in the list (group *Learned filament picker (FilamentNet)*), or choose
   *learned: filaments (FilamentNet)* in the *new picker* row: its form opens with the most recently trained network in
   *Trained network from* (`network`).

A FilamentNet job on the Motion & CTF stage's micrographs becomes the stage's job itself. One made on other micrographs
(an earlier session, another Motion & CTF job) gives a further FilamentNet job with its network on the stage's
micrographs: nothing is trained again, and that job takes the trained job's filament width, contrast and threshold.
The width cannot change, because the network sees the micrograph binned to the width / 16; the segment distance can. A
threshold changed on the picking job's page while it runs keeps or drops whole filaments, also on the micrographs
already picked.

When the pick stage's job changes, the Extract stage gets an Extract job on the changed picks at its next check. If
those picks are of another kind or size (filament segments instead of particles, another width), its box is made again
for them (particle size and raw box automatic, from the width) at the pixel size of the stage's previous Extract job.
Everything downstream then follows the filament rules described above: segments keep their filament number and
direction, traces are cut at contamination as in Pick, the continuous 2D classification runs in helical mode (`helical` auto, with
the filament mask), the duplicate distance is half the segment distance, and the continuous refinement keeps every
filament in one half set, also for segments that join in a later round. For a helical refinement without an ab initio
map, give the Refine stage a lattice or cylinder start in its settings (see From a lattice start).

When the symmetry is not known, the Refine stage refines the segments in C1. Once it has a map, its card says so and
offers *Find the helical symmetry…*: a **Helical symmetry** job on the stage's best map, with the 2D stage's
classification as its segments and `then_refine` automatic, so that the helical refinement (coarse first when needed)
follows by itself. Give the Refine stage the symmetry found (its settings, `helical_rise_a` and `helical_twist_deg`) to
refine the next rounds helically.

## When it goes wrong

| symptom | cause / fix |
| --- | --- |
| "helical settings are set but the helical rise is 0" | the preset was chosen but the rise was not filled in: set `helical_rise_a` and `helical_twist_deg` |
| "helical refinement without poses needs the segments' psi priors" | the particles do not come from a filament Pick (or from imported helical segments): pick with a filament width |
| "the point group about the helical axis is helical_sym" | `sym` must stay C1; put Cn / Dn into `helical_sym` |
| resolution stalls far from Nyquist | the CTF: run CTF refinement with the wide-range preset; TMV at 0.91 Å/px: 7.3 Å before it, 2.95 Å after the first round |
| map of the wrong hand | refine with the sign of the twist reversed (*Other hand*); the start map is mirrored |
| rise / twist differ between halves | compare the Helical row with the symmetry search; a wrong family (a multiple of the generator, or a groove screw) refines poorly: choose the generator |
| low signal-to-noise ratio (thin filaments, few segments): poses scatter along the filament | `helical_smooth` with `helical_sigma_tilt_deg` / `helical_sigma_psi_deg` / `helical_sigma_shift_a` 2 (and `helical_sigma_phase_deg`): soft priors centred on each segment's neighbours; `helical_register` also tests each segment at the lattice position its neighbours predict. Both neutral on TMV (high signal-to-noise ratio), beneficial on simulated noisy filaments |
| the symmetry search on a C1 map finds a long-pitch screw with a twist near 0 (TMV: 23.0 Å / 3.2°) | the map shows the 1-start groove, not the subunits: search a C1 refinement to 8 Å (`max_res_a` 8), with the coarse-first route |
| "holds N rise steps ... (fewer than 3)" | a coarse operator or a long rise in a short box: the screw is imposed from too few steps; a smaller k, a larger `helical_z_percentage` (the message states the value when one fits the box) or a longer box |
| lattice start remains blurred | the rise / twist are only approximate: start from a C1 map and the symmetry search instead; or the micrographs' CTF is inaccurate: run CTF refinement, then refine again from those poses |

## Python and MCP

The symmetry search reports the twist with the sign of the map it searched, and the hand of an ab initio map is
arbitrary. Give the refinement the twist with the filament's own hand when it is known (TMV is right-handed, twist > 0);
the refinement mirrors the start map to that hand.

```python
import celeris as cel
prj = cel.open("/path/to/project")
c1 = prj.job(15)                                         # the C1 refinement (15: an example job number)
hs = prj.helical_search(map=c1)                          # waits for the job; hs.summary: its best family
best = hs.summary                                        # rise_a, twist_deg, helical_sym, handedness
twist = abs(best["twist_deg"])                           # right-handed (TMV); -abs(...) for a left-handed filament
hel = prj.refine3d(particles=c1, preset="Helical refinement from C1 poses",
                   helical_rise_a=best["rise_a"], helical_twist_deg=twist,
                   helical_sym=best["helical_sym"], label="helical")
ctf = prj.ctf_refine(refine=hel, preset="Wide defocus search (micrograph CTF far off)")
```

MCP: `new_job("Refine3D", {"particles": 15}, preset="Helical refinement from C1 poses", settings={...})`.

The symmetry unknown, from a filament 2D classification (job 5 in this example; use your own job number):

```python
jobs = prj.apply_workflow("Filament segments to helical symmetry", class2d=5)   # index, C1, search, refinement
jobs["search"].wait()                                    # its summary "then": the refinement (and search) it queued
prj.job(jobs["search"].summary["then"]["refine"]).wait()

ix = prj.helical_index(segments=5)                       # or the layer-line index alone
ix.summary["candidates"]                                 # rows: rise_a, twist_deg, sym, ... (the hand is not determined)
hs = prj.helical_search(map=c1, index=ix, then_refine="auto")   # or the search alone on a C1 map
```
