# HelicalSearch: the helical symmetry of a map

## In plain words

In many filaments the same protein repeats like the steps of a spiral staircase. If you know how high each step is and
how far it turns, you can average all the steps, and the map becomes much clearer.

This job takes a first map of a filament and looks for the step that brings the map onto itself. The difficulty is
that several steps can seem right. Taking two stairs at a time also leads up the staircase, but it misses half of
them. The job therefore shows families of related answers. Check the one you choose: a wrong one gives a wrong map,
even if its quality number looks good.

## The problem

Many filaments (virus capsids, cytoskeletal polymers, amyloids, signalling filaments) are helices: identical subunits
related by one screw operation $S$, a turn by the **twist** $\Delta\phi$ (degrees per subunit) about the filament's axis
and a move by the **rise** $\Delta z$ (Å per subunit) along it, sometimes with a point group $C_n$ or $D_n$ about the
axis. A helical refinement imposes that symmetry and needs it as input; impose a wrong one and the map is wrong,
however good its FSC. **HelicalSearch** (*Helical symmetry search*) takes a 3D map of a filament (a C1 refinement, an
ab initio model, a class, a map from the EMDB) and finds its rise, twist and point group from the map alone. It lists
the candidates as *families* (a screw and its multiples), symmetrises the map with the best ones and hands rise and
twist to a helical refinement. Helical work is experimental in Celeris: it is tested on TMV, MAVS and tau filaments.
In the dashboard this search runs as the map search of [[helicalsymmetry]], with the same settings; the HelicalSearch
job type itself is not offered in the New job list and is made from the Python API or MCP.

The difficulty is that a helix has a whole lattice of symmetries. Every power $S^k$ is a symmetry too, and three kinds
of wrong answers fit a map almost as well as the true one:

- a **multiple** $k\,(\Delta z, \Delta\phi)$ of the true screw is a real symmetry, but an incomplete one: it maps
  every $k$-th subunit onto itself. On a blurred C1 map the multiples often correlate better than the generator,
  because the long-pitch helices through every $k$-th subunit are what the map resolves best;
- a **finer lattice** ($g / 2$, half the generator $g$) passes through every true subunit and through the gaps between
  them;
- a screw **along a continuous groove** (a 1-start ridge) passes near every subunit without stepping from one to the
  next.

Two more ambiguities belong to helices in general. Under $C_n$ symmetry the twist is defined only modulo $360° / n$.
And the hand: a map from ab initio has an arbitrary hand (a mirror image gives the same projections, [[symmetry]]), so
the search reports the twist of *this* map, and if the map is mirrored the twist's sign changes. Finally, the axis of a
map from ab initio or a C1 refinement lies at any angle in its box.

## The idea in simple terms

Cut a helical filament along one line and unroll its surface flat: the subunits form a regular two-dimensional
lattice, the **helical net** (Figure 1). Any one subunit can be reached from any other by repeating one step, the
generator: 10 Å up and 65.45° around in the figure. But the lattice also has other rows of points that are easy to
see, such as the steep rows of every fifth subunit or the vertical columns of every eleventh, and on a blurred map
those rows can be clearer than the generator's shallow row. The search slides the map against itself along every
combination of turn and shift, notes where it matches itself, and then asks which single step explains all the
matches at once.

{{figure helical-lattice "A helix with a rise of 10 Å and a twist of 65.45° (5.5 subunits per turn) on a cylinder of radius 40 Å. a: side view; the 1-start helix through every subunit, with its pitch of 55 Å. b: the helical net, the cylinder's surface unrolled. The generator (arrow) steps along the 1-start helix; five steps give a screw of 50 Å and $-32.7°$ along a steeper row; eleven give a pure translation of 110 Å, the repeat. All are symmetries of the same lattice."}}

## The model

The map's z axis is the helical axis ([[symmetry]] uses the same frame). In cylindrical coordinates
$(r, \phi, z)$ the screw is a translation: the map is helical when

$$V(r,\, \phi + k\Delta\phi,\, z + k\Delta z) = V(r, \phi, z)$$

for $k = 1, 2, \ldots$. So the correlation of the map with *every* screw-moved copy of itself is one two-dimensional
autocorrelation over $(\phi, z)$, computed with one FFT per radius (the inverse transform of the power spectrum). With
$\tilde V(r,\phi,z)$ the map minus its cylindrical average at each $(r, z)$ (the average would correlate at every lag),
weighted by the area element $r$:

$$C(\Delta\phi, \Delta z) = \frac{\sum_r r \sum_{\phi, z} \tilde V(r, \phi, z)\, \tilde V(r, \phi + \Delta\phi, z + \Delta z)}{\sqrt{E_1(\Delta z)\, E_2(\Delta z)}}$$

$\phi$ is circular; $z$ is zero-padded, and $E_1, E_2$ are the energies of the two overlapping $z$ ranges, so the
correlation at a long lag is not penalised for the shorter overlap. Lags beyond 75 % of the $z$ extent are not used.
The correlation is upsampled four times by zero-padding its spectrum (exact band-limited interpolation) and read
bilinearly between grid points.

**The score.** A candidate screw $(\Delta z, \Delta\phi)$ with $C_n$ about the axis is scored by the mean correlation
at all its steps $k = 1 \ldots K$ within the usable lags and all its point-group copies $m$:

$$s = \frac{1}{nK} \sum_{m=0}^{n-1} \sum_{k=1}^{K} C\left(k\Delta\phi + \frac{360°\, m}{n},\; k\Delta z\right)$$

One step pins the rise, but hardly the twist when it is small (amyloids: $\Delta\phi \approx -1°$); the long lags pin
the twist. The score alone cannot tell the generator from the wrong answers above, so two more numbers enter the
ranking:

- **coverage**: the strong peaks of $C$ (local maxima off the origin, at least half the highest) are the lattice points
  the map shows best. Coverage is the share of them, weighted by $C$, that are steps $k(\Delta\phi, \Delta z)$ of the
  candidate. The generator covers them all; $16 g$ covers only every 16th.
- **peaks**: the share of a candidate's steps where $C$ is higher than half a step either side,
  $C(k) > \frac{1}{2}\left[C(k - \frac{1}{2}) + C(k + \frac{1}{2})\right]$, along its own path. A true helix steps
  from subunit to subunit with gaps in between; a groove screw correlates as well half a step on, and so does $g / 2$.

$$\mathrm{rank} = s \times \mathrm{coverage} \times \mathrm{peaks}$$

**Point group.** $C_n$ about the axis shows as a high $C(360° / m, 0)$: the largest $m$ up to `cn_max` whose rotation,
and every divisor's, correlates above $\max(0.2,\, 0.5 \times$ the strongest lattice peak$)$. A $D_n$ two-fold
perpendicular to the axis at azimuth $\phi_0$ and height $z_0$ maps $(r, \phi, z)$ to $(r, 2\phi_0 - \phi, 2z_0 - z)$:
the same samples *convolved* instead of correlated give the correlation for every such axis at once; a two-fold counts
when it correlates at least $\max(0.3,\, 0.75 \times$ the strongest lattice peak$)$ (a helix of round blobs is nearly
dihedral).

**Layer lines.** A helix's Fourier transform is non-zero only on the layer lines (Klug, Crick and Wyckoff 1958;
Diaz et al. 2010 review their use). With
the repeat $c$ (the shortest length after which the lattice repeats without a turn), layer line $l$ lies at
$Z = l / c$ and carries Bessel functions $J_n$ of the orders $n$ allowed by the selection rule

$$Z = \frac{n\,\Delta\phi}{360°\,\Delta z} + \frac{m}{\Delta z}$$

for integers $n$ and $m$. A Bessel function of order $n$ stays near zero until $2\pi R r \approx |n|$, so a line's
first intensity moves away from the meridian as $|n|$ grows: a low-order line near the meridian marks a shallow
helix, and the meridian at $Z = 1/\Delta z$ ($n = 0$) gives the rise (Figure 2). The job projects the aligned map
across the axis, finds the strongest lines and scores every candidate by how many it explains. One projection cannot
tell a helix from its mirror ($J_n$ and $J_{-n}$ give the same amplitudes), so this ranks $|\Delta\phi|$ only; it is
reported beside each candidate, not used in the ranking. Indexing the layer lines of the segments' own power spectra,
before any map, is the job of [[helicalindex]].

{{figure helical-layerlines "The power spectrum of a side view of the helix of Figure 1 (subunits as Gaussian blobs of 3 Å, a projection 2,048 Å long at 2 Å per pixel; logarithmic scale). The intensity lies on layer lines at $Z = l / (110$ Å$)$, in Å⁻¹; on each, the lowest Bessel order $n$ allowed by $l = 2n + 11m$ is given. The meridian at $1 / 10$ Å⁻¹ is the rise; the line at $1 / 55$ Å⁻¹, of order 1, is the 1-start helix's pitch."}}

**Symmetrisation.** The symmetrised map is built in real space (He and Scheres 2017): each output voxel is the mean of
the map at its screw-equivalent positions that fall in the central `z_percentage` of the box,

$$\bar V(\mathbf{r}) = \frac{\sum_{k,m} w(S_{km}^{-1}\mathbf{r})\, V(S_{km}^{-1}\mathbf{r})}{\sum_{k,m} w(S_{km}^{-1}\mathbf{r})}$$

where $w$ is 1 in the central slab with a 2-pixel cosine edge. The ends of a box cut from a filament hold only
half-covered density, so the whole box is rebuilt from its reliable middle. A screw applied as a Fourier phase ramp
would be a circular shift that wraps the top of the filament onto its bottom, so it is not used. Each copy is exact
along $z$ (the sub-voxel part of $k\Delta z$ as a Fourier phase on the zero-padded slab) and bicubic in the plane.

**The second stage: model scores.** The first stage ranks screws by the map's autocorrelation. The second stage
(`model_score`) asks each candidate a different question: how well does a model of the helix built from that screw
explain the map, compared with screws chosen at random?

- *More candidates*: the map's layer lines are indexed with the selection rule, and the best `layer_line_candidates`
  lattices join the pool in both hands, each refined on $C$.
- *The mock model*: from the map's own subunit (its radial profile split into three bands, its width on the cylinder
  from the lag-0 lobe of $C$, all at 6 Å) and the candidate's lattice, a model of a blob at every lattice point
  $(\phi_0 + k\Delta\phi + 360° j/n,\ z_0 + k\Delta z)$ plus the continuous helices through them. The lattice's phase
  $(\phi_0, z_0)$ is found by an exhaustive search over its unit cell and the amplitudes by least squares; the score
  is the model's correlation with the map's non-cylindrical part. A multiple $kg$ leaves $k - 1$ of every $k$
  subunits empty, a finer lattice puts blobs in the gaps, and a groove screw puts its blobs between subunits. With
  half maps the phase and amplitudes are fitted on one half and scored on the other.
- *Cross-validated symmetrisation*: half map 1 symmetrised with the screw and correlated with half map 2, and the
  reverse. The halves' noise is independent, so a screw gains only by the signal its copies share. A true multiple
  $kg$ is a symmetry too and scores almost as well as $g$: this score separates symmetries from non-symmetries, not a
  generator from its multiples.
- *Nulls and rank*: `model_null` random screws per point group, each refined locally as the candidates are, are scored
  the same way; each candidate's z is its score minus the random screws' mean over their standard deviation. The z
  ranks a candidate against random screws; it is not a p-value. With half maps, the candidates whose cross-validated
  symmetrisation is within one null standard deviation of the best come first, ordered by the mock model's z; without
  half maps the mock model's z alone ranks them. The two scores fail in complementary ways, which is why both are
  used.

Two checks are reported as notes and warnings: the translation control (the best screw's rise without twist), which
symmetrises the halves as well as the best screw when the map changes little along its axis; and screws of one pitch
with different rises that symmetrise the halves equally well, when the helices are resolved but the subunits along
them are not. A C1 helix with close to $n$ subunits per turn and a rise below the map's resolution along the axis can
pass the $C_n$ test; when the point-group search detects $C_n$, the C1 search runs beside it, and a warning follows when
a C1 screw symmetrises the half maps clearly better than every $C_n$ screw.

## A worked example: tobacco mosaic virus

TMV (EMPIAR-13339) has 49 subunits in three turns: a rise of 1.399 Å and a twist of 22.036° (the deposited map EMD-55006:
1.3988 Å / 22.0351°), right-handed, so positive in the sign convention used here (twist > 0 right-handed).

- **A C1 map from ab initio** has an arbitrary hand; this one came out mirrored, so its twist is negative. Searched on
  the map with its axis 48.6° off z, the search returned 1.4025 Å / $-22.038°$. Two wrong answers ranked close: the
  16-fold multiple, $16 \times (1.40\,\mathrm{Å}, -22.04°) = (22.4\,\mathrm{Å}, 7.4°)$, with a one-step correlation of
  0.54 against the generator's 0.25; and the groove screw 1.60 Å / $-25.1°$, with a score of 0.22 against the
  generator's 0.20 but peaks 0.73 against 1.00. Coverage and peaks put the generator first.
- **A helical refinement's map** (right-handed) gave 1.3995 Å / 22.0363°, its own refined values. The nominal 1.408 Å
  differs by the pixel-size calibration: the map's pixel size sets the rise.
- **A C1 map at 7.65 Å** (3.74 Å per pixel) does not resolve the 1.4 Å rise: on ten such maps neither stage found the
  lattice, and the translation control warned on seven. The coarse-to-fine route below handles this case.

## The algorithm

1. **Axis** (`axis` auto): the map is put on z by its principal axis and, separately, taken as it is; with the best
   families of this first pass, the axis is refined by the correlation of the map with its own symmetrised copy (two
   tilts and two offsets, coordinate search from 2° and 1 pixel down to 0.25), in this hand only. The search is run
   again on that axis until it holds; up to three seeds are followed. A best screw with a twist under 15° is nearly a
   translation along the axis, so its symmetry correlation hardly depends on a tilt of the axis and fixes it only to
   about one degree, which is enough to hide a fine lattice. For such a screw the alignment is polished by a simplex
   search, its sub-multiples (rise / k, (twist + 360° j / n) / k) are scored, and the axis is aligned again with up
   to three of them; a sub-multiple that symmetrises the map on its own axis as well as the best screw does (at least
   0.9 of its symmetry correlation, with its steps on correlation peaks) is taken as the helix. If none does, the job
   warns that the best screw may be a multiple of a finer helix. With `axis` z, the map's z axis through the box
   centre is used.
2. **Correlation** $C(\Delta\phi, \Delta z)$ for radii `inner_radius_a` to `outer_radius_a` (outer 0: where the radial
   density profile falls below 10 % of its peak, plus 5 Å), over the central `z_fraction` of the box.
3. **Point group** from $C(360°/m, 0)$, unless `point_group` is given; the twist window is then cut to $\pm 180° / n$.
4. **Candidates**: the local maxima of the one-step score over the window, each refined by a continuation
   $K = 2, 4, 8, \ldots$; and the sub-multiples $(\Delta z / m,\, (\Delta\phi + 360° j / n) / m)$ of the best of those
   and of the strongest correlation peaks, because on a C1 map the one-step score peaks at lattice points, not at the
   generator. With an `index` input, its best `index_candidates` join in both hands.
5. **Rank** by score × coverage × peaks; the best 12 distinct lattice points are refined at their full number of steps
   on an exhaustive local grid.
6. **Families**: a candidate whose screw is $k$ times a better one's joins that family as "$k$ × generator"; a
   generator found after its own multiple takes the family over when it covers as well, scores at least 0.75 of it
   and has peaks of 0.8 or more; a finer lattice stays its own family with a note.
7. **$D_n$**: the best two-fold axis perpendicular to z, and the map turned so that it lies on x at $z = 0$.
8. **Layer lines** of the side view, and each candidate's layer-line score.
9. **Second stage** (`model_score`): the model scores and their nulls, shown beside the families; they never replace
   the first stage's family 1.
10. **Output**: the map with its axis on z (aligned.mrc), symmetrised with the best `maps` families' generators
    (map.mrc = family 1, familyNN_map.mrc), each with its correlation to the input in the central part; the half maps
    symmetrised with the best candidate (`halves`).
11. **Then** (`then_refine`): queue the helical refinement, directly, by the coarse-to-fine route or from a lattice
    start. A search that was itself given a coarse operator (`coarse_rise_a`) queues the fine refinement directly.

**Coarse to fine.** A map at resolution $d$ does not resolve a rise $p < d$, but it does resolve the lattice point
$kg$ for $kp \geq d$, which is a true symmetry whatever $g$ is. With `then_refine` coarse_first, or auto when the best
rise is finer than half the map's resolution or the search was ambiguous, three jobs are queued: a helical refinement
with a coarse operator (the map's strongest correlation peak whose rise lies between the map's resolution and a third
of the refinement's central part; a peak turned by less than 1.5° is a translation along the axis and is never taken);
a search of that map with the coarse operator (`coarse_rise_a`, `coarse_twist_deg`, `coarse_k`), which scores its $k$
fine candidates and keeps the best that covers the strong peaks; and the helical refinement with the chosen candidate.
With an index, auto reads the index first: for a C1 map coarser than 10 Å it refines the segments from a lattice start
with the index's three leading lattices as trials ([[refine3d]]); otherwise it refines the best screw directly when
that screw is one of the index's lattices, takes it as the coarse operator when it is $k > 1$ times one of them, and
takes the coarse operator from the map's strongest peak when it is on none. `then_refine` lattice always takes the
lattice start (it needs the index input). On TMV, from a C1 refinement to 7.65 Å, the coarse operator taken
from the map was 22.41 Å / $-7.56°$, $16 g$ within 0.04°; of 253 fine candidates the search chose 1.399 Å / 22.05°,
and the helical refinement ended at 1.3998 Å / 22.036°. MAVS (EMPIAR-10031, 11,711 segments, C1 maps at 14.9 Å, where
the search found nothing helical) went the lattice way: from the index's 5.02 Å / 101.3° the refinement reached
5.04 Å / 101.25° (deposited: 5.06 Å / 101.21°) at 5.2 Å.

## In the code

The correlation for all lags at once: the per-radius `rfft2`, the cylindrical average removed (`Vc - Vc.mean(1)`),
the $\sqrt{r}$ weight (so the product carries $r$), the power summed over radii and the zero-padded inverse that
upsamples it; `flip=True` keeps the convolution for the two-fold axes.

{{code celeris.helical.CylindricalCorrelation.__init__}}

The score of a screw: the mean of $C$ over the steps $k$ and the $C_n$ copies $m$, only at lags within `max_lag_a`.

{{code celeris.helical.CylindricalCorrelation.score}}

Coverage of the strong peaks, and the share of a candidate's steps that are peaks along its own path:

{{code celeris.helsearch.coverage}}

{{code celeris.helsearch.peak_fraction}}

Grouping into families:

{{code celeris.helsearch.families}}

The real-space symmetrisation: the weighted central slab, the sub-voxel $z$ shift as a Fourier phase shared by the
data and the weights, the bicubic in-plane rotation per copy.

{{code celeris.helical.symmetrize_helical}}

The second stage's mock model and cross-validated symmetrisation:

{{code celeris.helmodel.MockModel.fit}}

{{code celeris.helmodel.CVSymmetry.score}}

The coarse operator taken from the map, and the choice among its fine candidates:

{{code celeris.helsearch.coarse_operator}}

{{code celeris.helsearch.choose_coarse}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `map_path` | (none) | An .mrc file instead of the map input (absolute, or relative to the project). |
| `cls` | 0 | When the map input has classes: the class (1-based); 0: the class with most particles. |
| `rise_min_a`, `rise_max_a` | 1, 30 | The rise window (Å per subunit). Rises below half a pixel are not searched (resample the map finer); the top is capped at 75 % of the map's usable length. A window that excludes the generator returns a multiple, and the coverage warning says so. |
| `twist_min_deg`, `twist_max_deg` | $-180$, 180 | The twist window (°; > 0 right-handed). Under $C_n$ it is cut to $\pm 180/n$. |
| `point_group` | search | search: $C_n$ (up to `cn_max`) and $D_n$ from the map; or the known one (C1, Cn, Dn). |
| `cn_max` | 12 | The largest $C_n$ tried by the search. |
| `axis` | auto | auto: the axis is found and put on z (ab initio, C1 refinements); z: the map's z axis through the centre (helical refinements, EMDB maps). |
| `inner_radius_a`, `outer_radius_a` | 0, 0 | The radii used (Å); leave out an empty lumen or a decoration. Outer 0: from the radial density profile. |
| `z_fraction` | 0.9 | The central part of the box along the axis that the search uses. |
| `z_percentage` | 0.3 | The central part the symmetrised map is rebuilt from. |
| `lowpass_a` | 0 | Low-pass the map first (Å). A rise finer than the map's resolution cannot be seen (amyloids' 4.75 Å needs better than about 4 Å); a noisy high-resolution map can search better low-passed. |
| `n_candidates` | 10 | Rows of the candidate table. |
| `maps` | 3 | How many families get a symmetrised map to compare. |
| `halves` | on | Also symmetrise the input's half maps with the best candidate. |
| `model_score` | on | The second stage; off: the first stage only. |
| `model_null` | 24 | Random screws per point group in the second stage's null. |
| `layer_line_candidates` | 6 | Lattices indexed from the map's layer lines (both hands) that join the second stage. |
| `index_candidates` | 6 | With an index input (a HelicalIndex job, or a filament Class2D or Extract job): its best candidates, both hands, join the search. 0: the index is not used. |
| `coarse_rise_a`, `coarse_twist_deg`, `coarse_k` | 0, 0, 0 | A coarse operator from a lower-resolution map: its fine candidates are scored, and the chosen one becomes family 1. $k$ 0: every $k$ with a fine rise in the window. |
| `then_refine` | off | off, fine, coarse_first, lattice or auto: when the search ends, queue the helical refinement (and, for coarse first, the search on its map; for lattice, a refinement of the segments from the index's lattice, which needs the index input). |

## Reading the results

- **The table**: per family its generator and smallest multiples, with rise, twist, point group, hand, subunits per
  turn ($360° / |\Delta\phi|$), pitch (rise × subunits per turn), score, coverage, peaks, rank, the symmetrised map's
  correlation with the input, the layer-line score with its percentile (small is good) and the second stage's z.
  Trust a generator that covers 0.9 or more of the strong peaks with peaks near 1.
- **lags.png** plots $C$ at every step $k$ of the best two generators: a true helix correlates at every step, a
  multiple or a near-miss only at some. **landscape.png** is the one-step score with the families marked;
  **layer_lines.png** the side view's spectrum with the lines the best candidate predicts.
- **Warnings**: "explains only N % of the strongest peaks" (coverage below 0.6): the symmetry is outside the window,
  the map is not helical, or it is too blurred. "family 2 ranks nearly as high" (within 0.9): compare their
  symmetrised maps; the right one shows separate subunits with secondary structure, a wrong one smears or doubles
  them.
- **The hand.** The twist's sign is this map's hand. A refinement continues in the map's hand; if you know the
  biological hand (from a fitted model, [[fitmodel]]) and the map has the other one, use *Other hand* (the twist's
  sign changed) or flip the map ([[volumetools]]).
- `halves_fsc_unmasked_a` is the unmasked FSC of the symmetrised half maps: each half is symmetrised alone, so the
  halves stay independent, but the whole box is rebuilt from its central part and no mask is applied. It is an
  indication, not the refinement's resolution.

How often the right screw comes first:

| Maps | Right screw first |
|---|---|
| Simulated helices of Gaussian blobs (rise 22 Å, twist 60°; C1 and C3; with and without a groove; both hands; tilted axis; SNR ∞, 1, 0.3, 0.1; two noise seeds; 80 cases) | 73 (second stage), 67 (first stage). Both failed on every noisy C3 map with a tilted axis (6 cases) and on the tilted C1 map at SNR 0.1. |
| The same over three more lattices (16.5 Å / $-77.5°$; the MAVS lattice, 5.06 Å / $-101.2°$; C2 8.8 Å / 34.6°; 200 cases) | 186 (second stage), 175 (first stage) |
| MAVS helical refinements (EMPIAR-10031; four maps at box 160 and 288) and the deposited EMD-6428, with `axis` z | second stage: the generator first on all five (mock z 9.4 to 12.2 against 6.3 to 9.1 for $2g$) |
| TMV helical refinement (EMPIAR-13339) and the deposited EMD-55006, with `axis` z | second stage: the generator first on both (z 14.6 and 9.9 against 9.8 and 7.2) |
| TMV C1 maps at 7.65 Å (ten) | neither stage (the lattice is not resolved; use coarse to fine) |

## Pitfalls

- **A map too coarse for the rise**: below the rise's resolution the search finds multiples, translations or the
  1-start groove. Use coarse to fine, or index the segments' power spectra ([[helicalindex]]).
- **A C1 map refined to the images' Nyquist frequency**: on TMV (3.7 Å at 1.83 Å per pixel) the search found a screw
  along the 1-start groove (23.0 Å / 3.2°) instead of the generator; the helical workflow therefore refines in C1 to
  8 Å only.
- **The wrong hand**: the search is right for this map's hand; check the hand before building a model.
- **A window that excludes the generator**: the search returns a multiple. Read the coverage.

## References

{{refs klug1958 diaz2010 he_scheres2017}}
