# HelicalIndex: candidate helical symmetries from layer lines

## In plain words

In many filaments the same protein repeats like the steps of a spiral staircase. To compute a map you need to know the
staircase: how high each step is, and how far it turns.

A regular pattern leaves regular lines when a picture is split into waves, and the positions of these lines depend on
the steps. This job reads the lines and lists the staircases that could have made them. Often several fit, so the
result is a list of candidates and not an answer. Test the best ones; a wrong staircase gives a wrong map that can
still look convincing.

## The problem

Helical refinement needs the **rise** (Å per subunit along the axis), the **twist** (degrees per subunit about it)
and the point group $C_n$ about the axis before it starts, and a C1 map of filament segments may not resolve them: its
subunits are blurred about the axis, and a screw search on it ([[helicalsearch]]) can return a multiple of the true
screw or a screw along a groove. The power spectra of the segments carry the symmetry independently of any map.
**HelicalIndex** (*Helical symmetry from layer lines*) lists candidate symmetries from the layer lines of filament power
spectra. Its inputs are filament segments (a 2D classification of them, a selection of its classes, or their
extraction), a map of the filament, or both. The job proposes; the user chooses one candidate on its page, and from
then on the job is the `helix` input of a helical refinement. Several lattices explain the same lines (lattices of
the same pitch whose Bessel orders differ by one; the two hands), so the answer is a ranked list of candidates to
test, not a determination: on the data below, the true symmetry was not always ranked first, and sometimes not among
the first ten. Helical work is experimental in Celeris. In the dashboard this index runs as the layer-line method of
[[helicalsymmetry]], with the same settings; the HelicalIndex job type itself is not offered in the New job list and is
made from the Python API or MCP.

## The idea in simple terms

A helix scatters like a set of stacked diffraction gratings. Its Fourier transform is not spread over the plane but
concentrated on horizontal lines, the **layer lines**, whose heights are set by the helix's pitch and rise and whose
patterns across the axis are set by how many helices of subunits wind past each other (Figure 1). Reading the heights
and the first peaks of the lines and finding the lattice that predicts them is called **indexing**. It is the classical
way to determine a helical symmetry, and it works from the segments' images alone, before any map exists.

The picture leaves out the hand: a power spectrum is the same for a helix and its mirror image, so indexing gives
$|\Delta\phi|$ and the hand must come from a map.

{{figure helical-layerlines "The power spectrum of a side view of a simulated helix (rise 10 Å, twist 65.45°, radius 40 Å, 11 subunits in 2 turns): the intensity lies on layer lines at $Z = l / (110$ Å$)$, in Å⁻¹, each carrying a Bessel function of the order $n$ given beside it. Low orders peak close to the meridian, high orders far from it; the meridian at $1/10$ Å⁻¹ is the rise."}}

## The model

The index follows Klug, Crick and Wyckoff (1958) and Diaz et al. (2010). A helix with rise $p$ and twist
$\Delta\phi$ has layer lines at heights

$$Z(n, m) = \frac{n}{P} + \frac{m}{p}$$

$$P = \frac{360°\, p}{\Delta\phi}$$

where $P$ is the pitch of the 1-start helix and $n$ and $m$ are integers. A line carries the Bessel function
$J_n(2\pi r R)$ of the subunits at radius $r$. Its first maximum from the meridian lies at $2\pi r R_1 = x_n$
($x_1 = 1.84$, $x_{10} = 11.8$, about $n + 0.81 n^{1/3}$). With Cn symmetry, only orders that are multiples of $n$
occur. A power spectrum shows $|n|$ and $|\Delta\phi|$ but not their signs, so the hand is not determined.

Two pictures are made from a set of segments, each turned so that the axis is vertical ([[fourier]]):

- the **sum of power spectra** $\sum_i |F_i|^2$: independent of each segment's azimuth and of its register along the
  axis, so its layer lines survive where an average blurs them;
- the **power spectrum of the sum** $|\sum_i F_i|^2$: coherent, so it keeps only what the segments share in
  register.

For a map, the side views at azimuths $\phi$ about the axis take the place of the segments: by the projection
theorem each view's transform is the central plane of the map's 3D transform at angle $\phi$, so the mean of the
views' power spectra is the cylindrical average of the map's 3D power spectrum, and the power spectrum of their mean
is the coherent counterpart. A projection at $\phi + 180°$ is the mirror of the one at $\phi$, so views are grouped
over 180°.

## The algorithm

Segments: the 2D classification's stored spectra (written at the end of its run, from the particles it holds) are
used when their grid reaches `res_a`; else the spectra are computed from the particle images (each segment's power
spectrum turned by its class angle and in-plane angle, 2x padded). A selection of classes keeps those classes.

Map: the map is Fourier-cropped to the spectra's grid (at most 512 points with the padding), its density's long axis
is put on z (`axis` auto), it is projected along y after turning it about z by each of `azimuths` angles, and each
view is windowed (the whole length with a cosine taper at the ends, across the axis the filament's radius plus a
margin). White noise of 0.1 times the map's voxel standard deviation (projected, seeded) is added to the views: in a
noise-free map (a model's map, a masked one) the window's side lobes between the lines read as lines once the power
is on a log scale (a synthetic C3 helix: no line found without it, 7 lines and the truth first with it).
A symmetrised map shows every layer line of its repeat, so lines fill about a third of the rows: when the rule of
step 1 finds fewer than 4 lines in a map's views, the lines are found again with a running 20th percentile as the
background and the noise measured from the rows below the median only (TMV's helical map: 0 lines by the plain rule,
25 by this one; the synthetic C3 helix keeps the plain rule, which ranks its truth higher).

Indexing, the same for segments and maps:

1. **Lines.** The spectrum, divided by its ring median, is folded over $\pm Z$ and $\pm R$. Each row's mean of its
   strongest tenth, less a running median along $Z$, is expressed in robust standard deviations; the maxima at
   $z \geq 3.5$ are the lines. For each line, $R_1$ is the first maximum of its profile across the axis, measured
   against the rows beside it. With the outer radius $r_{\mathrm{out}}$ (half the picking's filament width, else the
   edge of the class average), the line's lowest order $n$ satisfies $x_n \leq 1.15 \cdot 2\pi r_{\mathrm{out}} R_1$
   plus one Fourier pixel, and $x_n$ is at least 0.5 of that value. A line that peaks on the meridian is $n = 0$: a
   meridional reflection at $m / p$.
2. **Lattices.** Each $(p, |\Delta\phi|, C_n)$ gains the weight $w_i$ (the line's $z$, at most 12) of every observed
   line whose lowest predicted order lies in that line's range. It loses 0.5 times the median weight for each
   predicted line of order $|n| \leq 2$ that is not observed, and 0.1 times it for each other unobserved predicted
   line. Candidates are generated from the three strongest lines, where every assignment $(n, m)$ gives $\Delta\phi$
   exactly at each rise, and from meridional lines, which give the rise $m / Z$. Each candidate is refined on finer
   local grids.
3. **Order shifts.** On lines with $m \ne 0$, the lattice $1/p' = 1/p + d/P$ (the same pitch) predicts the same line
   positions with every order changed to $n - m d$. Only $R_1$ separates such lattices, through the radius that their
   high orders imply. A candidate whose orders of 8 and above imply a radius other than 0.92 $r_{\mathrm{out}}$ loses
   the median weight per 5 % of difference, at most 1.5 times. Candidates of the same pitch are marked "same lines as
   #k, orders shifted by d".
4. **Consensus.** Lines are found in all segments and in the largest four classes (each holding at least 3 % of the
   segments). Candidates are generated on each
   set and ranked by the mean over the classes of score / line weight, each value clipped at 0. Summing classes that
   are turned slightly differently smears the near-meridian peaks across $R$: for MAVS (EMPIAR-10031), the 18 Å line
   read $|n|$ 3 to 8 in all segments and 1 in its individual classes.
5. **Coarse operators.** For each candidate $g = (p, \Delta\phi)$ and a resolution $d$, two coarse operators are
   listed. The first is $k g$ (twist wrapped to $(-180°, 180°]$) for the smallest $k$ with $k p \geq d$. The second is
   the $k$ with the smallest $|k \Delta\phi|$, which spans about an integer number of turns. Each operator comes with
   its $k$ fine candidates $\left(k p / k,\ (k\Delta\phi + 360° m)/k\right)$, $m = 0 \ldots k-1$. For TMV,
   $5 g$ = 7.04 Å / 110.15°, $16 g$ = 22.53 Å / -7.52° and $49 g$ = 69.0 Å / -0.53° (the axial repeat).

The choice: *Choose…* stores the rise, twist, point group and the candidate it came from in the job's summary. A
refinement's `helix` input reads it and fills the helical settings left at their defaults;
a value that differs is refused, except the twist's sign (the hand is not in a power spectrum). Once a job was made
with the choice, a new choice makes a copy of this job instead, so a refinement's input never changes under it.

## In the code

The map's side views and their spectra:

{{code celeris.helindexjob.map_spectra}}

The layer lines of one spectrum:

{{code celeris.helindex.observed_lines}}

The lattices scored against the observed lines:

{{code celeris.helindex.score_lattices}}

A chosen symmetry filling a refinement's helical settings:

{{code celeris.helindexjob.fill_settings}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `rise_min_a`, `rise_max_a` | 1, 30 | The rise window (Å per subunit) the lattices are generated in. |
| `point_group` | search | search: every $C_n$ up to `cn_max`, the best lattice of each listed; or one fixed group (C1 for a C1 refinement, C2, ...): only its lattices are indexed. |
| `cn_max` | 6 | The largest $C_n$ about the axis that the search tries. |
| `radius_a` | 0 | The filament's outer radius (Å), which sets each line's Bessel orders. 0: half the picking's filament width or the class average's edge (segments), the radial profile (map). |
| `consensus` | on | Segments: rank by all segments and the largest classes together; off: all segments only. |
| `coarse_res_a` | 0 | The coarse operators listed are coarser than this (Å). 0: the map's resolution, or the spectra's Nyquist. |
| `res_a` | 0 | Segments: the spectra's Nyquist (Å; computed from the images when the stored ones are coarser; 0: the stored spectra). Map: Fourier crop to it (0: the map's own Nyquist). |
| `axis` | auto | Map: auto (its density's long axis put on z) or z. |
| `azimuths` | 72 | Map: side views about the axis. |
| `azimuth_groups` | 4 | Map: groups of neighbouring views shown apart. |
| `lowpass_a` | 0 | Map: low-pass before projecting (Å). |
| `cls` | 0 | Map: the class of a job with several maps (0: the class with most particles). |

## Reading the results

- **The candidate table**: per candidate its rise, |twist|, point group, pitch, the share of the lines' weight it
  explains, the predicted lines not observed, its coarse operators, and "same lines as #k" for lattices that predict
  the same line positions. With both inputs the summary says whether the best candidates of the segments and of the
  map agree.
- **The spectra**: *Show* draws a candidate's predicted lines at the radius of each Bessel order's first maximum.
  Lines it predicts that are not there, or lines it leaves unexplained, speak against it.
- An index is a short list of candidates to score on a map, not an answer: the first few, both hands, belong in a
  [[helicalsearch]] or in helical refinements compared on the same particles.

How the true symmetry ranked on public data (2D classifications of the segments; their stored spectra at a Nyquist
of 5.8 Å unless noted):

| Data | Lines | True symmetry | Rank of the truth |
|---|---|---|---|
| TMV (EMPIAR-13339), 13,186 segments in 30 classes | | 1.40 Å / 22.04° | 2nd (first: 1.368 Å / 21.60°, the same 22.8 Å pitch), also on spectra recomputed at 3.65 Å |
| TMV, another classification, 14,078 segments | 1-start pitch 22.84 to 22.88 Å (true 22.87 Å) and the 68.5 Å repeat found | 1.3997 Å / 22.036° | 3rd (after 1.459 Å / 22.98° and 1.371 Å / 21.60°) |
| TMV, the helically refined map (2.33 Å, side views at 1.28 Å per pixel) | 25 | as above | 7th of nine lattices of the same pitch and repeat |
| TMV, the C1 map before helical refinement (3.96 Å at 1.83 Å per pixel, axis 48.7° from z, found) | 13 | as above | not among the first two; the same family |
| MAVS (EMPIAR-10031), 11,711 segments | 3 (40, 18 and 11.4 Å) | 5.06 Å / 101.21° | 1st (5.02 Å / 101.3°); on spectra recomputed at the stack's Nyquist, not among the first ten |

Every source finds the pitch and the repeat; what it cannot always tell is the number of subunits per turn, because
lattices of one pitch differ only in the orders they give the high-order lines. Ranking by the sum over all segments
alone put the TMV truth first on the 5.8 Å spectra but lost the MAVS lattice, which is why the consensus over classes
is the default. Such a family of candidates is what [[helicalsearch]] (*Search a map with this index*) or helical
refinements of the first few candidates, compared on the same particles, separate.

## Pitfalls

- **Taking the first candidate**: the first is often a lattice of the right pitch with the wrong number of subunits
  per turn. Score the first few on a map ([[helicalsearch]]) or refine them side by side.
- **The hand**: a power spectrum has none. A chosen twist's sign may be changed by the refinement's map; the `helix`
  input accepts the other sign.
- **A wrong radius**: the Bessel orders, and so the lattices, depend on `radius_a`; give the filament's outer radius
  when the picking's width is not it.
- **A noise-free or masked map**: its window's side lobes can read as lines; the job adds a little noise to the views
  for this reason.

## References

{{refs klug1958 diaz2010}}
